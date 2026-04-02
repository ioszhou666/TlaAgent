from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import re
import subprocess
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, TypedDict

from tools.file_io import write_json, write_text
from tools.llm_client import LLMClient, LLMConfig, LLMError
from tools.logger import RunLogger, classify_run_dir
from tools.tlc_runner import run_tlc, write_round_files
from tools.utils import utc_now

from .fixer import fix_spec
from .spec_writer import (
    _replace_definition,
    build_cfg,
    enforce_total_action_assignments,
    extract_constants_from_spec,
    extract_module_name,
    extract_variables_from_spec,
    generate_analysis_plan,
    generate_initial_spec,
    generate_semantic_check,
    guess_invariants,
    guess_properties,
    prepare_stage_spec_for_verification,
    repair_spec_from_parse_feedback,
    reorder_operator_definitions,
    resolve_checks,
    sanitize_contradictory_unchanged_assignments,
    sanitize_reachability_properties,
    sanitize_wrapper_unchanged_conflicts,
    strip_orphan_unchanged_lines,
    strip_goal_references_from_init,
    strip_named_invariants_from_transitions,
    structural_template_issues,
)
from .verifier import parse_tlc_output, summarize_text

try:
    from langgraph.graph import END, StateGraph

    LANGGRAPH_AVAILABLE = True
except Exception:  # pragma: no cover - optional dependency path
    END = "__END__"
    StateGraph = None
    LANGGRAPH_AVAILABLE = False


def is_langgraph_available() -> bool:
    return LANGGRAPH_AVAILABLE


def _compat_20260324_enabled() -> bool:
    raw = os.getenv("TLA_AGENT_COMPAT_20260324")
    if raw is None or str(raw).strip() == "":
        return False
    return str(raw).strip().lower() not in {"0", "false", "off", "no"}


@dataclass
class LangGraphRuntime:
    args: argparse.Namespace
    run_dir: str
    base_log_dir: str
    project_name: str
    logger: RunLogger
    llm_config: LLMConfig
    llm_initial: LLMClient
    llm_repair: LLMClient
    overrides: Dict[str, str]
    tlc_cmd: Optional[str]
    jar_path: Optional[str]
    meta: Dict[str, Any]
    memory_manager: Optional[Any] = None
    memory_case_id: Optional[str] = None


class WorkflowState(TypedDict, total=False):
    nl: str
    round_idx: int
    max_rounds: int
    analysis_plan: Dict[str, Any]
    final_analysis_plan: Dict[str, Any]
    repair_plan: Optional[Dict[str, Any]]
    structured_requirements: Dict[str, Any]
    assumptions: List[str]
    constants: Dict[str, str]
    properties_catalog: List[Dict[str, Any]]
    requirement_risks: List[Dict[str, Any]]
    spec_text: str
    source_spec: str
    source_language: str
    module_name: str
    cfg_text: str
    last_failure: Optional[Dict[str, Any]]
    verification_summary: Dict[str, Any]
    semantic_alignment: Optional[Dict[str, Any]]
    iteration_log: List[Dict[str, Any]]
    done: bool
    success: bool
    exit_code: int
    final_error_type: Optional[str]
    semantic_cycles_used: int
    prev_spec_hash: Optional[str]
    same_spec_streak: int
    last_tlc_stdout: str
    last_tlc_stderr: str
    candidate_selection_path: Optional[str]
    best_spec_text: str
    best_source_spec: str
    best_module_name: str
    best_outcome_score: int
    best_error_type: Optional[str]
    best_round_idx: int
    best_failure: Optional[Dict[str, Any]]


def _safe_dict(value: Any) -> Dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _safe_list_str(value: Any) -> List[str]:
    if not isinstance(value, list):
        return []
    out: List[str] = []
    for item in value:
        text = str(item).strip()
        if text:
            out.append(text)
    return out


def _safe_list_dict(value: Any) -> List[Dict[str, Any]]:
    if not isinstance(value, list):
        return []
    out: List[Dict[str, Any]] = []
    for item in value:
        if isinstance(item, dict):
            out.append(item)
    return out


def _env_int(name: str, default: int, minimum: int, maximum: int) -> int:
    raw = os.getenv(name)
    value = default
    if raw is not None and raw.strip():
        try:
            value = int(raw.strip())
        except ValueError:
            value = default
    return max(minimum, min(value, maximum))


def _is_usable_spec(spec_text: str) -> bool:
    text = spec_text or ""
    return "---- MODULE" in text and "==" in text and "====" in text


def _stage_progress_score(stages: Any) -> int:
    if not isinstance(stages, list):
        return 0
    score = 0
    for item in stages:
        if not isinstance(item, dict) or item.get("success") is not True:
            continue
        name = str(item.get("name") or "")
        if name == "safety":
            score = max(score, 100)
        elif name == "deadlock":
            score = max(score, 200)
        elif name in {"liveness", "reachability"}:
            score = max(score, 300)
        elif name in {"semantic_gate", "negative_progress"}:
            score = max(score, 400)
    return score


def _outcome_score(success: bool, error_type: Optional[str], stages: Any = None) -> int:
    if success:
        return 10_000
    base = {
        "Semantic Mismatch": 800,
        "Reachability Failure": 720,
        "Reachability Inconclusive": 700,
        "Deadlock": 680,
        "Invariant Violation": 660,
        "Temporal Property Violation": 640,
        "Quality Gate Failure": 420,
        "TLC Error": 260,
        "Parse/Type Error": 120,
        "LLM Error": 40,
        "TLC_NOT_FOUND": 0,
    }.get(str(error_type or ""), 200)
    return base + _stage_progress_score(stages)


def _maybe_promote_best_attempt(
    state: WorkflowState,
    *,
    spec_text: str,
    source_spec: str,
    module_name: str,
    success: bool,
    error_type: Optional[str],
    stages: Any,
    round_idx: int,
) -> Dict[str, Any]:
    if not _is_usable_spec(spec_text):
        return {}
    score = _outcome_score(success, error_type, stages)
    prev_score = int(state.get("best_outcome_score") or -1)
    if score < prev_score:
        return {}
    return {
        "best_spec_text": spec_text,
        "best_source_spec": source_spec or spec_text,
        "best_module_name": module_name or extract_module_name(spec_text),
        "best_outcome_score": score,
        "best_error_type": None if success else error_type,
        "best_round_idx": int(round_idx),
    }


def _prepare_modelcheck_spec(
    *,
    source_spec: str,
    module_name: str,
    round_dir: str,
    jar_path: Optional[str],
    candidate_tag: str,
) -> Dict[str, Any]:
    return {
        "source_language": "tla",
        "source_spec": source_spec,
        "modelcheck_spec": source_spec,
        "module_name": extract_module_name(source_spec, fallback=module_name),
        "success": True,
        "translation": {
            "source_path": "",
            "translated_path": "",
            "stdout": "",
            "stderr": "",
            "exit_code": 0,
            "cmd": [],
        },
        "syntax_attempts": [],
    }


def _looks_temporal(body: str) -> bool:
    return any(tok in (body or "") for tok in ("<>", "[]", "WF_", "SF_", "~>", "-+->"))


def _contains_primed_symbol(body: str) -> bool:
    return re.search(r"\b[A-Za-z_][A-Za-z0-9_]*\s*'", body or "") is not None


def _sany_has_errors(stdout: str, stderr: str) -> bool:
    text = ((stdout or "") + "\n" + (stderr or "")).lower()
    markers = [
        "***parse error***",
        "fatal errors while parsing tla+ spec",
        "could not parse module",
        "semantic errors:",
        "parsing or semantic analysis failed",
        "*** abort messages:",
    ]
    return any(marker in text for marker in markers)


def _is_parse_phase_failure(stdout: str, stderr: str) -> bool:
    text = ((stdout or "") + "\n" + (stderr or "")).lower()
    markers = [
        "fatal errors while parsing tla+ spec",
        "could not parse module",
        "parsing or semantic analysis failed",
        "***parse error***",
    ]
    return any(marker in text for marker in markers)


def _run_syntax_check(
    *,
    spec_text: str,
    module_name: str,
    check_dir: str,
    jar_path: Optional[str],
    tlc_cmd: Optional[str],
    timeout_s: int = 20,
) -> Dict[str, Any]:
    os.makedirs(check_dir, exist_ok=True)
    write_text(os.path.join(check_dir, f"{module_name}.tla"), spec_text)

    if jar_path:
        cmd = ["java", "-cp", jar_path, "tla2sany.SANY", f"{module_name}.tla"]
        try:
            completed = subprocess.run(
                cmd,
                cwd=check_dir,
                capture_output=True,
                text=True,
                timeout=max(5, int(timeout_s)),
            )
            stdout = completed.stdout or ""
            stderr = completed.stderr or ""
            parse_ok = completed.returncode == 0 and not _sany_has_errors(stdout, stderr)
            return {
                "tool": "sany",
                "parse_ok": parse_ok,
                "exit_code": completed.returncode,
                "stdout": stdout,
                "stderr": stderr,
                "stdout_summary": summarize_text(stdout),
                "stderr_summary": summarize_text(stderr),
                "cmd": cmd,
            }
        except subprocess.TimeoutExpired as e:
            stdout = str(e.stdout or "")
            stderr = str(e.stderr or "") + "\nSANY timed out"
            return {
                "tool": "sany",
                "parse_ok": False,
                "exit_code": 124,
                "stdout": stdout,
                "stderr": stderr,
                "stdout_summary": summarize_text(stdout),
                "stderr_summary": summarize_text(stderr),
                "cmd": cmd,
            }

    tlc_res = run_tlc(
        module_name=module_name,
        round_dir=check_dir,
        tlc_timeout=max(5, int(timeout_s)),
        cfg_exists=False,
        tlc_cmd=tlc_cmd,
        jar_path=jar_path,
        deadlock=False,
        extra_args=[],
    )
    stdout = tlc_res.stdout or ""
    stderr = tlc_res.stderr or ""
    return {
        "tool": "tlc_fallback",
        "parse_ok": not _is_parse_phase_failure(stdout, stderr),
        "exit_code": tlc_res.exit_code,
        "stdout": stdout,
        "stderr": stderr,
        "stdout_summary": summarize_text(stdout),
        "stderr_summary": summarize_text(stderr),
        "cmd": tlc_res.cmd,
    }


def _run_local_syntax_self_heal(
    *,
    spec_text: str,
    module_name: str,
    round_dir: str,
    jar_path: Optional[str],
    tlc_cmd: Optional[str],
    max_heal_passes: int,
    candidate_tag: str,
) -> tuple[str, str, bool, List[Dict[str, Any]]]:
    current = spec_text
    current_module = module_name
    attempts: List[Dict[str, Any]] = []
    max_passes = max(0, int(max_heal_passes))

    for pass_idx in range(0, max_passes + 1):
        check_dir = os.path.join(round_dir, "_syntax_check", f"{candidate_tag}_pass_{pass_idx}")
        check = _run_syntax_check(
            spec_text=current,
            module_name=current_module,
            check_dir=check_dir,
            jar_path=jar_path,
            tlc_cmd=tlc_cmd,
            timeout_s=20,
        )
        attempts.append(
            {
                "pass": pass_idx,
                "parse_ok": bool(check.get("parse_ok")),
                "tool": check.get("tool"),
                "exit_code": check.get("exit_code"),
                "stdout_summary": check.get("stdout_summary"),
                "stderr_summary": check.get("stderr_summary"),
                "cmd": check.get("cmd"),
            }
        )
        if check.get("parse_ok"):
            return current, current_module, True, attempts
        if pass_idx >= max_passes:
            break

        feedback = (check.get("stdout") or "") + "\n" + (check.get("stderr") or "")
        healed = repair_spec_from_parse_feedback(current, feedback)
        if not isinstance(healed, str) or not healed.strip():
            break
        if healed.strip() == current.strip():
            break
        current = healed
        current_module = extract_module_name(current)

    return current, current_module, False, attempts


def _suggestions(error_type: Optional[str]) -> List[str]:
    if error_type == "Parse/Type Error":
        return [
            "Check TLA+ syntax and operator dependencies.",
            "Ensure CONSTANT assignments in cfg match spec usage.",
        ]
    if error_type == "TLC Error":
        return [
            "Inspect cfg/spec module names and referenced operators.",
            "Check value domains and expression types in Init, Next, and helper operators.",
        ]
    if error_type == "Temporal Property Violation":
        return [
            "Add progress/fairness constraints only when required by NL semantics.",
            "Avoid scripted single-trace policies as primary Next relation.",
        ]
    if error_type == "Semantic Mismatch":
        return [
            "Regenerate analysis plan with mismatch reasons as hard constraints.",
            "Ensure actions and properties directly map to NL requirements.",
        ]
    if error_type == "Quality Gate Failure":
        return [
            "Avoid over-constraining state space to trivial size.",
            "Ensure liveness checks are meaningful for non-trivial behaviors.",
        ]
    if error_type == "LLM Error":
        return [
            "Validate model name/base URL/API key.",
            "Increase timeout or retry budget for unstable providers.",
        ]
    return [
        "Inspect round logs and traces under run_dir.",
        "Regenerate with stricter planning constraints.",
    ]


def _failure_attribution(error_type: Optional[str]) -> Dict[str, Any]:
    if error_type == "LLM Error":
        return {
            "category": "API/Infrastructure",
            "confidence": 0.9,
            "reason": "Model request failed before complete verification.",
            "evidence": "llm_request_error",
        }
    if error_type == "Semantic Mismatch":
        return {
            "category": "Spec bug",
            "confidence": 0.8,
            "reason": "TLC checks passed but semantic alignment with NL failed.",
            "evidence": "semantic_alignment_mismatch",
        }
    if error_type in {
        "Parse/Type Error",
        "TLC Error",
        "Temporal Property Violation",
        "Invariant Violation",
        "Deadlock",
        "Quality Gate Failure",
    }:
        return {
            "category": "Spec bug",
            "confidence": 0.8,
            "reason": "Generated specification does not satisfy verification goals.",
            "evidence": error_type,
        }
    if error_type == "TLC_NOT_FOUND":
        return {
            "category": "Tooling",
            "confidence": 0.95,
            "reason": "TLC command/jar is not available.",
            "evidence": "tlc_not_found",
        }
    return {
        "category": "Unknown",
        "confidence": 0.5,
        "reason": "Unable to classify failure cause precisely.",
        "evidence": error_type or "unknown",
    }


def _build_requirement_risks(assumptions: List[str], liveness_semantics: str) -> List[Dict[str, Any]]:
    risks: List[Dict[str, Any]] = []
    if liveness_semantics == "reachability":
        risks.append(
            {
                "id": "risk_liveness_reachability_only",
                "level": "medium",
                "category": "Verification scope",
                "message": "Liveness goals are checked as reachability only, not universal temporal guarantee.",
                "suggested_action": "Use --liveness-semantics universal when full liveness correctness is required.",
            }
        )
    for idx, item in enumerate(assumptions, start=1):
        risks.append(
            {
                "id": f"risk_assumption_{idx}",
                "level": "low",
                "category": "Modeling/Assumption mismatch",
                "message": f"Model relies on assumption: {item}",
                "suggested_action": "Confirm this assumption against source requirements.",
            }
        )
    return risks


def _build_properties_catalog(spec_text: str, check_properties: bool, liveness_semantics: str) -> List[Dict[str, Any]]:
    invariants = guess_invariants(spec_text)
    props = guess_properties(spec_text) if check_properties else []
    if check_properties and liveness_semantics == "reachability":
        props = sanitize_reachability_properties(spec_text, props)
    catalog: List[Dict[str, Any]] = []
    for name in invariants:
        catalog.append(
            {
                "id": f"invariant:{name}",
                "name": name,
                "class": "Safety",
                "check": "INVARIANT",
                "enabled": True,
                "priority": "high",
                "source": "auto-detected invariant",
                "assumption_refs": [],
            }
        )
    for name in props:
        catalog.append(
            {
                "id": f"property:{name}",
                "name": name,
                "class": "Liveness",
                "check": "PROPERTY" if liveness_semantics == "universal" else "REACHABILITY",
                "enabled": True,
                "priority": "high",
                "source": "auto-detected temporal property",
                "assumption_refs": [],
            }
        )
    if check_properties:
        catalog.append(
            {
                "id": "deadlock:freedom",
                "name": "DeadlockFreedom",
                "class": "Safety",
                "check": "TLC_DEADLOCK",
                "enabled": True,
                "priority": "high",
                "source": "default deadlock check",
                "assumption_refs": [],
            }
        )
    return catalog


def _catalog_from_selected_names(
    base_catalog: List[Dict[str, Any]],
    inv_names: List[str],
    prop_names: List[str],
    check_properties: bool,
    liveness_semantics: str,
) -> List[Dict[str, Any]]:
    indexed: Dict[tuple[str, str], Dict[str, Any]] = {}
    deadlock_items: List[Dict[str, Any]] = []
    for item in base_catalog or []:
        if not isinstance(item, dict):
            continue
        name = str(item.get("name") or "").strip()
        check = str(item.get("check") or "").strip()
        if check == "TLC_DEADLOCK":
            deadlock_items.append(dict(item))
            continue
        if name and check:
            indexed[(check, name)] = dict(item)

    catalog: List[Dict[str, Any]] = []
    prop_check = "PROPERTY" if liveness_semantics == "universal" else "REACHABILITY"

    for name in inv_names:
        item = indexed.get(("INVARIANT", name), {})
        catalog.append(
            {
                "id": str(item.get("id") or f"invariant:{name}"),
                "name": name,
                "class": str(item.get("class") or "Safety"),
                "check": "INVARIANT",
                "enabled": bool(item.get("enabled", True)),
                "priority": str(item.get("priority") or "high"),
                "source": str(item.get("source") or "selected invariant"),
                "assumption_refs": item.get("assumption_refs") if isinstance(item.get("assumption_refs"), list) else [],
            }
        )

    for name in prop_names:
        item = (
            indexed.get((prop_check, name))
            or indexed.get(("PROPERTY", name))
            or indexed.get(("REACHABILITY", name))
            or {}
        )
        catalog.append(
            {
                "id": str(item.get("id") or f"property:{name}"),
                "name": name,
                "class": "Liveness",
                "check": prop_check,
                "enabled": bool(item.get("enabled", check_properties)),
                "priority": str(item.get("priority") or ("high" if check_properties else "low")),
                "source": str(item.get("source") or "selected liveness property"),
                "assumption_refs": item.get("assumption_refs") if isinstance(item.get("assumption_refs"), list) else [],
            }
        )

    if deadlock_items:
        catalog.extend(deadlock_items)
    elif check_properties:
        catalog.append(
            {
                "id": "deadlock:freedom",
                "name": "DeadlockFreedom",
                "class": "Safety",
                "check": "TLC_DEADLOCK",
                "enabled": True,
                "priority": "high",
                "source": "default deadlock check",
                "assumption_refs": [],
            }
        )
    return catalog


def _verification_explanation(
    success: bool,
    error_type: Optional[str],
    timed_out: bool,
    timeout_s: int,
) -> str:
    if success:
        return "TLC completed without errors."
    if timed_out:
        return f"TLC timed out after {timeout_s}s."
    if error_type == "Semantic Mismatch":
        return "TLC checks passed, but semantic alignment with NL requirement failed."
    if error_type == "TLC Error":
        return (
            "TLC threw an unexpected runtime/configuration exception. "
            "This usually indicates malformed expressions, cfg/spec mismatch, "
            "or value-type/domain errors during evaluation."
        )
    if error_type == "LLM Error":
        return "LLM request failed before completing the verification workflow."
    if error_type:
        return f"TLC failed: {error_type}."
    return "TLC failed with unknown error."


def _quality_issues_from_stats(stats: Dict[str, Any], check_properties: bool) -> List[Dict[str, str]]:
    issues: List[Dict[str, str]] = []
    if not isinstance(stats, dict):
        return issues
    distinct_states = stats.get("distinct_states")
    try:
        distinct_states = int(distinct_states)
    except Exception:
        distinct_states = None
    if check_properties and distinct_states is not None and distinct_states <= 1:
        issues.append(
            {
                "id": "tiny_state_space_with_liveness",
                "message": (
                    f"Liveness passed with only {distinct_states} distinct states. "
                    "Model may be over-constrained or degenerate."
                ),
            }
        )
    return issues


def _write_round_trace_artifacts(
    run_dir: str,
    round_idx: int,
    error_type: Optional[str],
    stats: Dict[str, Any],
    trace: Optional[Dict[str, Any]],
    trace_summary: Optional[List[Dict[str, Any]]],
    delta_analysis: Optional[Dict[str, Any]] = None,
    reachability: Optional[Dict[str, Any]] = None,
    verification_stages: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Optional[str]]:
    out_dir = os.path.join(run_dir, "06_trace")
    os.makedirs(out_dir, exist_ok=True)
    trace_path: Optional[str] = None
    reach_trace_path: Optional[str] = None
    delta_path: Optional[str] = None
    if trace:
        trace_file = os.path.join(out_dir, f"round_{round_idx}_trace.json")
        write_json(trace_file, trace)
        trace_path = trace_file
    if isinstance(delta_analysis, dict):
        delta_file = os.path.join(out_dir, f"round_{round_idx}_delta_analysis.json")
        write_json(delta_file, delta_analysis)
        delta_path = delta_file
    if isinstance(reachability, dict):
        reach_trace = reachability.get("trace")
        if isinstance(reach_trace, dict):
            reach_file = os.path.join(out_dir, f"round_{round_idx}_reachability_trace.json")
            write_json(reach_file, reach_trace)
            reach_trace_path = reach_file

    summary_file = os.path.join(out_dir, f"round_{round_idx}_summary.json")
    write_json(
        summary_file,
        {
            "round": round_idx,
            "error_type": error_type,
            "stats": stats or {},
            "trace_summary": trace_summary,
            "has_counterexample_trace": bool(trace),
            "trace_path": os.path.relpath(trace_path, run_dir) if trace_path else None,
            "delta_analysis": delta_analysis if isinstance(delta_analysis, dict) else None,
            "delta_analysis_path": os.path.relpath(delta_path, run_dir) if delta_path else None,
            "reachability": {
                "attempted": bool(reachability.get("attempted")) if isinstance(reachability, dict) else False,
                "goal_expr": reachability.get("goal_expr") if isinstance(reachability, dict) else None,
                "goal_reachable": reachability.get("goal_reachable") if isinstance(reachability, dict) else None,
                "reason": reachability.get("reason") if isinstance(reachability, dict) else None,
                "trace_path": os.path.relpath(reach_trace_path, run_dir) if reach_trace_path else None,
            },
            "verification_stages": verification_stages or [],
        },
    )
    return {
        "trace_path": os.path.relpath(trace_path, run_dir) if trace_path else None,
        "delta_analysis_path": os.path.relpath(delta_path, run_dir) if delta_path else None,
        "reachability_trace_path": os.path.relpath(reach_trace_path, run_dir) if reach_trace_path else None,
        "summary_path": os.path.relpath(summary_file, run_dir),
    }


def _candidate_score(spec_text: str, semantic_check: Optional[Dict[str, Any]]) -> int:
    score = 0
    if _is_usable_spec(spec_text):
        score += 100
    if isinstance(semantic_check, dict):
        if semantic_check.get("is_match") is True:
            score += 60
        mismatches = semantic_check.get("mismatches")
        if isinstance(mismatches, list):
            score -= len(mismatches) * 8
    # Small stability tie-breaker to avoid unstable random picks.
    score += min(len(spec_text) // 250, 10)
    return score


def _hash16(text: str) -> str:
    return hashlib.sha256((text or "").encode("utf-8")).hexdigest()[:16]


def _summarize_trace(trace: Optional[Dict[str, Any]], max_states: int = 3) -> Optional[List[Dict[str, Any]]]:
    if not isinstance(trace, dict):
        return None
    states = trace.get("states")
    if not isinstance(states, list):
        return None
    out: List[Dict[str, Any]] = []
    for st in states[:max_states]:
        if isinstance(st, dict):
            out.append({"state": st.get("state"), "vars": st.get("vars")})
    return out or None


def _enabled_check_names(
    properties_catalog: List[Dict[str, Any]],
    *,
    checks: set[str],
    class_name: Optional[str] = None,
) -> List[str]:
    names: List[str] = []
    for item in _safe_list_dict(properties_catalog):
        if not item.get("enabled"):
            continue
        if item.get("check") not in checks:
            continue
        if class_name and item.get("class") != class_name:
            continue
        name = str(item.get("name") or "").strip()
        if name:
            names.append(name)
    return names


def _ensure_base_stage_spec(spec_text: str) -> tuple[str, Optional[str], List[str]]:
    vars_list = extract_variables_from_spec(spec_text)
    if not vars_list:
        return spec_text, None, []
    if not re.search(r"(?m)^\s*Init\s*==", spec_text) or not (
        re.search(r"(?m)^\s*SafeNext\s*==", spec_text) or re.search(r"(?m)^\s*Next\s*==", spec_text)
    ):
        return spec_text, None, vars_list
    spec_name = "__AgentBaseStageSpec"
    if re.search(rf"(?m)^\s*{re.escape(spec_name)}\s*==", spec_text):
        return spec_text, spec_name, vars_list
    vars_tuple = "<<{}>>".format(", ".join(vars_list))
    next_name = "SafeNext" if re.search(r"(?m)^\s*SafeNext\s*==", spec_text) else "Next"
    augmented = _append_before_module_end(spec_text, f"{spec_name} == Init /\\ [][{next_name}]_{vars_tuple}")
    return augmented, spec_name, vars_list


def _inject_aux_variable(spec_text: str, var_name: str) -> str:
    vars_list = extract_variables_from_spec(spec_text)
    if var_name in vars_list:
        return spec_text
    lines = spec_text.splitlines()
    for idx, line in enumerate(lines):
        m = re.match(r"^(\s*VARIABLES?\b)(.*)$", line)
        if not m:
            continue
        suffix = m.group(2).strip()
        if suffix:
            lines[idx] = line.rstrip() + f", {var_name}"
        else:
            lines[idx] = line.rstrip() + f" {var_name}"
        return "\n".join(lines)

    insert_idx = 0
    for idx, line in enumerate(lines):
        if re.match(r"^\s*(EXTENDS|CONSTANTS?)\b", line):
            insert_idx = idx + 1
            continue
        if re.match(r"^\s*[A-Za-z_][A-Za-z0-9_]*\s*(?:\([^)]*\))?\s*==", line):
            insert_idx = idx
            break
    lines.insert(insert_idx, f"VARIABLES {var_name}")
    return "\n".join(lines)


def _run_verification_stage(
    *,
    stage_name: str,
    module_name: str,
    spec_text: str,
    round_dir: str,
    constants: Dict[str, str],
    const_range: str,
    overrides: Dict[str, str],
    invariants: List[str],
    properties: List[str],
    tlc_timeout: int,
    tlc_cmd: Optional[str],
    jar_path: Optional[str],
    deadlock: bool,
    extra_args: Optional[List[str]] = None,
    spec_name_override: Optional[str] = None,
) -> Dict[str, Any]:
    stage_spec = spec_text
    stage_spec_name = spec_name_override
    stage_spec = prepare_stage_spec_for_verification(stage_spec)
    stage_spec = enforce_total_action_assignments(stage_spec)
    stage_spec = sanitize_wrapper_unchanged_conflicts(stage_spec)
    stage_spec = sanitize_contradictory_unchanged_assignments(stage_spec)
    stage_spec = strip_orphan_unchanged_lines(stage_spec)
    if stage_name in {"safety", "deadlock"}:
        stage_spec, base_spec_name, _ = _ensure_base_stage_spec(stage_spec)
        stage_spec_name = base_spec_name or stage_spec_name
        stage_spec = prepare_stage_spec_for_verification(stage_spec)
        stage_spec = enforce_total_action_assignments(stage_spec)
        stage_spec = sanitize_wrapper_unchanged_conflicts(stage_spec)
        stage_spec = sanitize_contradictory_unchanged_assignments(stage_spec)
        stage_spec = strip_orphan_unchanged_lines(stage_spec)

    stage_invariants, stage_properties = resolve_checks(
        stage_spec,
        invariants,
        properties,
        guess_if_empty=False,
    )
    cfg_properties = stage_properties if stage_name not in {"safety", "deadlock"} else []

    cfg_text = build_cfg(
        spec=stage_spec,
        constants=constants,
        const_range=const_range,
        overrides=overrides,
        invariants=stage_invariants,
        properties=cfg_properties,
        allow_properties=bool(cfg_properties),
        spec_name_override=stage_spec_name,
    )
    if cfg_text is None:
        return {
            "name": stage_name,
            "success": False,
            "error_type": "Parse/Type Error",
            "timed_out": False,
            "exit_code": 0,
            "stats": {},
            "stdout": "",
            "stderr": "Could not build stage cfg.",
            "stdout_summary": "",
            "stderr_summary": "Could not build stage cfg.",
            "trace": None,
            "trace_summary": None,
            "delta_analysis": None,
            "cmd": [],
            "cfg_text": None,
            "path": None,
        }

    stage_dir = os.path.join(round_dir, f"stage_{stage_name}")
    write_round_files(stage_dir, module_name, stage_spec, cfg_text)
    result = run_tlc(
        module_name=module_name,
        round_dir=stage_dir,
        tlc_timeout=tlc_timeout,
        cfg_exists=True,
        tlc_cmd=tlc_cmd,
        jar_path=jar_path,
        deadlock=deadlock,
        extra_args=extra_args or [],
    )
    parsed = parse_tlc_output(result.stdout, result.stderr, result.exit_code)
    error_type = parsed.get("error_type")
    if result.exit_code == 127 and "TLC command not found" in (result.stderr or ""):
        error_type = "TLC_NOT_FOUND"
    if result.timed_out:
        error_type = "Timeout"
    if result.exit_code != 0 and error_type is None and not result.timed_out:
        error_type = "Unknown Error"
    goal_deadlock_accepted = False
    if (
        stage_name == "deadlock"
        and error_type == "Deadlock"
        and _deadlock_is_acceptable_goal_state(
            spec_text=spec_text,
            properties=properties,
            parsed=parsed,
        )
    ):
        error_type = None
        goal_deadlock_accepted = True
    success = (
        bool(parsed.get("success")) and error_type is None and result.exit_code == 0
    ) or goal_deadlock_accepted
    return {
        "name": stage_name,
        "success": success,
        "error_type": error_type,
        "timed_out": bool(result.timed_out),
        "exit_code": result.exit_code,
        "stats": _safe_dict(parsed.get("stats")),
        "stdout": result.stdout or "",
        "stderr": result.stderr or "",
        "stdout_summary": summarize_text(result.stdout or ""),
        "stderr_summary": summarize_text(result.stderr or ""),
        "trace": parsed.get("trace"),
        "trace_summary": parsed.get("trace_summary"),
        "delta_analysis": parsed.get("delta_analysis"),
        "violated_check": parsed.get("violated_check"),
        "cmd": result.cmd,
        "cfg_text": cfg_text,
        "path": os.path.relpath(stage_dir, round_dir),
        "goal_deadlock_accepted": goal_deadlock_accepted,
    }


def _public_stage_result(stage_result: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "name": stage_result.get("name"),
        "success": bool(stage_result.get("success")),
        "error_type": stage_result.get("error_type"),
        "timed_out": bool(stage_result.get("timed_out")),
        "stats": _safe_dict(stage_result.get("stats")),
        "stdout_summary": stage_result.get("stdout_summary"),
        "stderr_summary": stage_result.get("stderr_summary"),
        "trace_summary": stage_result.get("trace_summary"),
        "delta_analysis": stage_result.get("delta_analysis"),
        "path": stage_result.get("path"),
    }


def _build_progress_probe_spec(spec_text: str) -> Optional[Dict[str, Any]]:
    original_vars = extract_variables_from_spec(spec_text)
    if not original_vars:
        return None
    if not re.search(r"(?m)^\s*Init\s*==", spec_text) or not re.search(r"(?m)^\s*Next\s*==", spec_text):
        return None

    progress_var = "__agent_progress"
    augmented = _inject_aux_variable(spec_text, progress_var)
    change_lines = [f"    \\/ {name}' # {name}" for name in original_vars]
    change_body = "\n".join(change_lines) if change_lines else "    FALSE"
    vars_tuple = "<<{}>>".format(", ".join(original_vars + [progress_var]))
    defs = "\n\n".join(
        [
            "__AgentAnyStateChange ==\n" + change_body,
            "__AgentProgressInit == /\\ Init /\\ " + progress_var + " = FALSE",
            "__AgentProgressNext ==\n"
            + "    /\\ Next\n"
            + f"    /\\ {progress_var}' = ({progress_var} \\/ (__AgentAnyStateChange))",
            "__AgentEventuallyProgress == <> " + progress_var,
            "__AgentProgressSpec == __AgentProgressInit /\\ [][__AgentProgressNext]_" + vars_tuple,
        ]
    )
    augmented = _append_before_module_end(augmented, defs)
    return {
        "spec": augmented,
        "progress_var": progress_var,
        "goal_property": "__AgentEventuallyProgress",
        "spec_name": "__AgentProgressSpec",
    }


def _run_negative_progress_test(
    *,
    module_name: str,
    spec_text: str,
    round_dir: str,
    constants: Dict[str, str],
    const_range: str,
    overrides: Dict[str, str],
    tlc_timeout: int,
    tlc_cmd: Optional[str],
    jar_path: Optional[str],
    extra_args: List[str],
) -> Dict[str, Any]:
    probe = _build_progress_probe_spec(spec_text)
    if not isinstance(probe, dict):
        return {
            "attempted": False,
            "passed": None,
            "reason": "could not build generic progress probe",
        }

    result = _run_goal_reachability_check(
        module_name=module_name,
        spec=str(probe.get("spec") or ""),
        properties=[str(probe.get("goal_property") or "")],
        round_dir=os.path.join(round_dir, "negative_progress"),
        constants=constants,
        const_range=const_range,
        overrides=overrides,
        tlc_timeout=tlc_timeout,
        tlc_cmd=tlc_cmd,
        jar_path=jar_path,
        deadlock=False,
        extra_args=extra_args,
        spec_name_override=str(probe.get("spec_name") or "") or None,
    )
    goal_reachable = result.get("goal_reachable")
    return {
        **result,
        "attempted": bool(result.get("attempted")),
        "passed": True if goal_reachable is True else False if goal_reachable is False else None,
        "reason": (
            "non-trivial progress is reachable"
            if goal_reachable is True
            else "no changed-state witness reachable; model may be over-constrained or pure stutter"
            if goal_reachable is False
            else str(result.get("reason") or "negative progress probe inconclusive")
        ),
    }


def _extract_operator_bodies(spec: str) -> Dict[str, str]:
    ops: Dict[str, str] = {}
    text = spec or ""
    for m in re.finditer(r"(?m)^([A-Za-z_][A-Za-z0-9_]*)\s*(?:\([^)]*\))?\s*==\s*", text):
        name = m.group(1)
        start = m.end()
        nxt = re.search(r"(?m)^[A-Za-z_][A-Za-z0-9_]*\s*(?:\([^)]*\))?\s*==\s*", text[start:])
        end = start + (nxt.start() if nxt else len(text[start:]))
        body = text[start:end].strip()
        ops[name] = body
    return ops


def _extract_eventual_expr(body: str) -> Optional[str]:
    text = (body or "").strip()
    if "<>" not in text:
        return None
    idx = text.find("<>")
    tail = text[idx + 2 :].lstrip()
    if not tail:
        return None
    if tail.startswith("("):
        depth = 0
        chars: List[str] = []
        for ch in tail:
            chars.append(ch)
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0:
                    break
        expr = "".join(chars).strip()
        if expr.startswith("(") and expr.endswith(")"):
            expr = expr[1:-1].strip()
        return expr or None
    chars = []
    depth = 0
    for ch in tail:
        if ch == "(":
            depth += 1
        elif ch == ")" and depth > 0:
            depth -= 1
        if ch == "\n" and depth == 0:
            break
        chars.append(ch)
    expr = "".join(chars).split("(*", 1)[0].strip()
    return expr or None


def _extract_leads_to_rhs(body: str) -> Optional[str]:
    text = (body or "").strip()
    for op in ("~>", "-+->"):
        if op in text:
            rhs = text.split(op, 1)[1].strip()
            while rhs.startswith("(") and rhs.endswith(")") and len(rhs) >= 2:
                rhs = rhs[1:-1].strip()
            return rhs or None
    return None


def _to_state_predicate(expr: str) -> Optional[str]:
    text = (expr or "").strip()
    if not text:
        return None
    text = re.split(r"\(\*", text, 1)[0].strip()
    text = re.split(r"(?m)^\s*$", text, 1)[0].strip()
    text = re.sub(r"^(?:Temporal|Reachability|Liveness|Goal)\s*:\s*", "", text, flags=re.I)
    prose_suffix = re.match(
        r"^([A-Za-z_][A-Za-z0-9_]*|.+(?:=|<=>|=>|/\\|\\/).+?)\s*:\s*([A-Za-z][A-Za-z0-9_ ,.'()/-]*)$",
        text,
    )
    if prose_suffix and not any(
        tok in prose_suffix.group(2) for tok in ("\\in", "/\\", "\\/", "=>", "<=>", "{", "[", "<<")
    ):
        text = prose_suffix.group(1).strip()
    m_bool = re.fullmatch(r"([A-Za-z_][A-Za-z0-9_]*)\s+becomes\s+(TRUE|FALSE)", text, flags=re.I)
    if m_bool:
        return m_bool.group(1) if m_bool.group(2).upper() == "TRUE" else f"{m_bool.group(1)} = FALSE"
    m_is = re.fullmatch(r"([A-Za-z_][A-Za-z0-9_]*)\s+is\s+(TRUE|FALSE)", text, flags=re.I)
    if m_is:
        return m_is.group(1) if m_is.group(2).upper() == "TRUE" else f"{m_is.group(1)} = FALSE"
    if text.count("(") > text.count(")"):
        text = re.sub(r"\s+\(([A-Za-z][A-Za-z0-9_ ,.'/-]*)$", "", text).rstrip()
    text = text.rstrip(".")
    text = re.sub(r"\s+\(([A-Za-z][A-Za-z0-9_ ,.'/-]*)\)\s*$", "", text).rstrip()
    while text.startswith("[]"):
        text = text[2:].strip()
        if text.startswith("(") and text.endswith(")"):
            text = text[1:-1].strip()
    if any(tok in text for tok in ("<>", "[]", "WF_", "SF_")):
        return None
    return text or None


def _append_before_module_end(spec: str, extra_defs: str) -> str:
    marker_pos = spec.rfind("====")
    payload = extra_defs.rstrip() + "\n\n"
    if marker_pos == -1:
        return spec.rstrip() + "\n\n" + payload
    return spec[:marker_pos] + payload + spec[marker_pos:]


def _coerce_tla_scalar(value: Any) -> Any:
    text = str(value or "").strip()
    if text.startswith('"') and text.endswith('"'):
        return text[1:-1]
    if re.fullmatch(r"-?\d+", text):
        return int(text)
    if text == "TRUE":
        return True
    if text == "FALSE":
        return False
    return text


def _eval_simple_state_expr(expr: str, vars_map: Dict[str, Any]) -> Optional[bool]:
    text = _to_state_predicate(expr or "")
    if not text:
        return None
    if any(tok in text for tok in ("\\in", "\\notin", "\\subset", "DOMAIN", "CHOOSE", "LET", "CASE", "{", "[", "<<", ">>")):
        return None
    py_expr = text
    py_expr = py_expr.replace("/=", "!=")
    py_expr = py_expr.replace("#", "!=")
    py_expr = py_expr.replace("/\\", " and ")
    py_expr = py_expr.replace("\\/", " or ")
    py_expr = re.sub(r"(?<![A-Za-z0-9_])~(?![>])", " not ", py_expr)
    py_expr = re.sub(r"(?<![<>=!/])=(?![=>])", "==", py_expr)

    env = {name: _coerce_tla_scalar(value) for name, value in (vars_map or {}).items()}

    def repl(match: re.Match[str]) -> str:
        token = match.group(0)
        if token in {"and", "or", "not", "True", "False"}:
            return token
        if token == "TRUE":
            return "True"
        if token == "FALSE":
            return "False"
        if token in env:
            return repr(env[token])
        return token

    py_expr = re.sub(r"\b[A-Za-z_][A-Za-z0-9_]*\b", repl, py_expr)
    try:
        result = eval(py_expr, {"__builtins__": {}}, {})
    except Exception:
        return None
    return bool(result) if isinstance(result, bool) else None


def _deadlock_is_acceptable_goal_state(
    *,
    spec_text: str,
    properties: List[str],
    parsed: Dict[str, Any],
) -> bool:
    expr = _extract_reachability_expression(spec_text, properties)
    if not expr:
        return False
    trace = parsed.get("trace")
    states = trace.get("states") if isinstance(trace, dict) else None
    if not isinstance(states, list) or not states:
        return False
    last = states[-1]
    if not isinstance(last, dict):
        return False
    vars_map = last.get("vars")
    if not isinstance(vars_map, dict):
        return False
    inlined = _inline_simple_state_helpers(spec_text, expr, vars_map)
    return _eval_simple_state_expr(inlined, vars_map) is True


def _inline_simple_state_helpers(spec_text: str, expr: str, vars_map: Dict[str, Any]) -> str:
    ops = _extract_operator_bodies(spec_text)
    if not ops:
        return expr
    result = expr
    var_names = set(vars_map.keys())
    for _ in range(6):
        changed = False
        for name, body in ops.items():
            if name in var_names:
                continue
            if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
                continue
            if re.search(rf"\b{re.escape(name)}\s*(?:\(|\[)", spec_text):
                continue
            body_text = body.strip()
            if not body_text or "\n" in body_text:
                continue
            replaced = re.sub(
                rf"\b{re.escape(name)}\b",
                lambda _m, body=body_text: f"({body})",
                result,
            )
            if replaced != result:
                result = replaced
                changed = True
        if not changed:
            break
    return result


def _auto_reachability_goal(
    spec: str,
    properties: List[str],
    analysis_plan: Dict[str, Any],
) -> tuple[str, List[str], Optional[str]]:
    props = [str(p).strip() for p in properties if str(p).strip()]
    ops = _extract_operator_bodies(spec)

    def _measurement_goal_expr() -> Optional[str]:
        if not isinstance(analysis_plan, dict):
            return None
        text_parts: List[str] = []
        success_texts: List[str] = []
        for key in ("summary",):
            text = str(analysis_plan.get(key) or "").strip()
            if text:
                text_parts.append(text)
        structured = analysis_plan.get("structured_requirements")
        if isinstance(structured, dict):
            for key in ("summary", "liveness", "constraints"):
                text = str(structured.get(key) or "").strip()
                if text:
                    text_parts.append(text)
        verification_plan = analysis_plan.get("verification_plan")
        if isinstance(verification_plan, dict):
            text = str(verification_plan.get("expected_goal_operator") or "").strip()
            if text:
                text_parts.append(text)
        for key in ("liveness_targets", "success_criteria"):
            for item in analysis_plan.get(key) or []:
                text = str(item or "").strip()
                if text:
                    text_parts.append(text)
                    if key == "success_criteria":
                        success_texts.append(text)
        haystack = " ".join(text_parts)
        m = re.search(r"exactly\s+(\d+)\s+(?:gallons?|liters?|litres?|units?)", haystack, flags=re.I)
        if not m:
            return None
        target = int(m.group(1))

        vars_list = extract_variables_from_spec(spec)
        container_vars = [
            var
            for var in vars_list
            if re.search(r"(jug|bucket|pail|flask|bottle|vessel|tank|container|cup|glass|barrel)", var, flags=re.I)
        ]
        if not container_vars:
            return None

        assignment_groups: List[List[str]] = []
        for text in success_texts:
            assignments: Dict[str, int] = {}
            inconsistent = False
            for var in container_vars:
                for match in re.finditer(rf"\b{re.escape(var)}\b\s*=\s*(-?\d+)\b", text):
                    prefix = text[: match.start()].rstrip()
                    if prefix and prefix[-1] in "+-*/%":
                        continue
                    value = int(match.group(1))
                    prev = assignments.get(var)
                    if prev is not None and prev != value:
                        inconsistent = True
                        break
                    assignments[var] = value
                if inconsistent:
                    break
            if inconsistent or not assignments:
                continue
            exprs = [f"{var} = {assignments[var]}" for var in container_vars if var in assignments]
            if any(expr.endswith(f"= {target}") for expr in exprs):
                assignment_groups.append(exprs)
        if assignment_groups:
            unique_groups: List[List[str]] = []
            seen_groups = set()
            for group in assignment_groups:
                key = tuple(group)
                if key in seen_groups:
                    continue
                seen_groups.add(key)
                unique_groups.append(group)
            if len(unique_groups) == 1:
                group = unique_groups[0]
                return group[0] if len(group) == 1 else "(" + " /\\ ".join(group) + ")"

        feasible: List[str] = []
        type_body = ops.get("TypeInvariant", "")
        for var in container_vars:
            digits = [int(x) for x in re.findall(r"\d+", var)]
            if any(n >= target for n in digits):
                feasible.append(var)
                continue
            bound = re.search(
                rf"\b{re.escape(var)}\b\s*\\in\s*0\.\.\s*([A-Za-z_][A-Za-z0-9_]*|\d+)",
                type_body,
            )
            if bound:
                token = str(bound.group(1) or "")
                nums = [int(x) for x in re.findall(r"\d+", token)]
                if any(n >= target for n in nums):
                    feasible.append(var)
        if not feasible and re.search(r"\btotal\b|\bsum\b|\bacross both\b|\bacross all\b", haystack, flags=re.I):
            return None
        if not feasible:
            feasible = container_vars
        if not feasible:
            return None
        exprs = [f"{var} = {target}" for var in feasible]
        return exprs[0] if len(exprs) == 1 else "(" + " \\/ ".join(exprs) + ")"

    measurement_expr = _measurement_goal_expr()
    if measurement_expr:
        for auto_name in [name for name in ops if name.startswith("__AgentReachabilityGoal")]:
            body = ops.get(auto_name, "")
            candidate_expr = extract_reachability_expression(spec, [auto_name]) or _to_state_predicate(body or "")
            if str(candidate_expr or "").strip() != measurement_expr:
                return _replace_definition(spec, auto_name, measurement_expr), [auto_name], "auto_from_measurement_goal"
        for name in props:
            body = ops.get(name, "")
            candidate_expr = _extract_reachability_expression(spec, [name]) or _to_state_predicate(body or "")
            if str(candidate_expr or "").strip() == measurement_expr:
                return spec, props, None
        auto_name = "__AgentReachabilityGoal"
        suffix = 1
        while auto_name in ops:
            auto_name = f"__AgentReachabilityGoal_{suffix}"
            suffix += 1
        return (
            _append_before_module_end(spec, f"{auto_name} == {measurement_expr}"),
            [auto_name],
            "auto_from_measurement_goal",
        )

    if props:
        return spec, props, None

    text_candidates: List[str] = []
    verification_plan = analysis_plan.get("verification_plan") if isinstance(analysis_plan, dict) else {}
    if isinstance(verification_plan, dict):
        expected = str(verification_plan.get("expected_goal_operator") or "").strip()
        if expected:
            text_candidates.append(expected)
    if isinstance(analysis_plan, dict):
        for item in analysis_plan.get("liveness_targets") or []:
            text = str(item or "").strip()
            if text:
                text_candidates.append(text)

    for text in text_candidates:
        match = re.search(r"<>\s*\(?\s*(.+?)\s*\)?(?:$|\.)", text)
        if not match:
            match = re.search(r"Eventually\s*\(?\s*(.+?)\s*\)?(?:$|\.)", text, flags=re.I)
        raw_expr = match.group(1).strip() if match else text
        expr = _to_state_predicate(raw_expr)
        if not expr:
            continue
        m_def = re.fullmatch(r"([A-Za-z_][A-Za-z0-9_]*)\s*==\s*(.+)", expr, flags=re.S)
        if m_def:
            goal_name = m_def.group(1).strip()
            goal_body = _to_state_predicate(m_def.group(2).strip()) or m_def.group(2).strip()
            if goal_name in ops:
                return spec, [goal_name], None
            if goal_body and not any(tok in goal_body for tok in ("<>", "[]", "WF_", "SF_")):
                return (
                    _append_before_module_end(spec, f"{goal_name} == {goal_body}"),
                    [goal_name],
                    "auto_from_analysis_goal_definition",
                )
        if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", expr) and expr not in ops:
            continue
        auto_name = "__AgentReachabilityGoal"
        suffix = 1
        while auto_name in ops:
            auto_name = f"__AgentReachabilityGoal_{suffix}"
            suffix += 1
        return _append_before_module_end(spec, f"{auto_name} == {expr}"), [auto_name], "auto_from_analysis_goal"

    return spec, props, None


def _extract_reachability_expression(spec: str, properties: List[str]) -> Optional[str]:
    ops = _extract_operator_bodies(spec)

    def _state_predicate_from_body(body: str) -> Optional[str]:
        text = _to_state_predicate(body or "")
        if not text:
            return None
        if _looks_temporal(text):
            return None
        if _contains_primed_symbol(text):
            return None
        return text

    for name in properties or []:
        body = ops.get(name, "")
        expr = _extract_eventual_expr(body)
        if expr:
            return expr
        rhs = _extract_leads_to_rhs(body)
        if rhs:
            return rhs
        state_expr = _state_predicate_from_body(body)
        if state_expr:
            return state_expr

    for name, body in ops.items():
        lowered = name.lower()
        if any(k in lowered for k in ("goal", "live", "liveness", "eventually", "reach", "crossed")):
            expr = _extract_eventual_expr(body)
            if expr:
                return expr
            rhs = _extract_leads_to_rhs(body)
            if rhs:
                return rhs
            state_expr = _state_predicate_from_body(body)
            if state_expr:
                return state_expr
    return None


def _run_goal_reachability_check(
    module_name: str,
    spec: str,
    properties: List[str],
    round_dir: str,
    constants: Dict[str, str],
    const_range: str,
    overrides: Dict[str, str],
    tlc_timeout: int,
    tlc_cmd: Optional[str],
    jar_path: Optional[str],
    deadlock: bool,
    extra_args: List[str],
    spec_name_override: Optional[str] = None,
) -> Dict[str, Any]:
    raw_expr = _extract_reachability_expression(spec, properties)
    expr = _to_state_predicate(raw_expr or "")
    if not expr:
        return {
            "attempted": False,
            "goal_expr": raw_expr,
            "goal_reachable": None,
            "reason": "no state-predicate goal expression found",
        }

    augmented_spec = _append_before_module_end(
        spec,
        "__AgentGoalExpr == " + expr + "\n\n__AgentNotGoal == ~(__AgentGoalExpr)",
    )
    cfg_text = build_cfg(
        augmented_spec,
        constants,
        const_range,
        overrides,
        invariants=["__AgentNotGoal"],
        properties=[],
        allow_properties=False,
        spec_name_override=spec_name_override,
    )
    if cfg_text is None:
        return {
            "attempted": False,
            "goal_expr": expr,
            "goal_reachable": None,
            "reason": "could not build cfg for reachability",
        }

    check_dir = os.path.join(round_dir, "reachability")
    write_round_files(check_dir, module_name, augmented_spec, cfg_text)
    reach_timeout = max(10, min(tlc_timeout, tlc_timeout // 2 if tlc_timeout > 20 else tlc_timeout))
    result = run_tlc(
        module_name=module_name,
        round_dir=check_dir,
        tlc_timeout=reach_timeout,
        cfg_exists=True,
        tlc_cmd=tlc_cmd,
        jar_path=jar_path,
        deadlock=deadlock,
        extra_args=extra_args,
    )
    parsed = parse_tlc_output(result.stdout, result.stderr, result.exit_code)
    error_type = parsed.get("error_type")
    if result.timed_out:
        error_type = "Timeout"
    if result.cmd == []:
        error_type = "TLC_NOT_FOUND"
    if result.exit_code != 0 and error_type is None and not result.timed_out:
        error_type = "Unknown Error"

    if error_type == "Invariant Violation":
        goal_reachable = True
        reason = "goal is reachable (violates __AgentNotGoal)"
    elif parsed.get("success") and error_type is None:
        goal_reachable = False
        reason = "goal not reached in explored state space"
    else:
        goal_reachable = None
        reason = f"reachability check inconclusive: {error_type}"

    return {
        "attempted": True,
        "goal_expr": expr,
        "goal_reachable": goal_reachable,
        "reason": reason,
        "error_type": error_type,
        "trace": parsed.get("trace"),
        "trace_summary": _summarize_trace(parsed.get("trace")),
        "delta_analysis": parsed.get("delta_analysis"),
        "stdout_summary": summarize_text(result.stdout or "", max_lines=20, max_chars=1200),
        "stderr_summary": summarize_text(result.stderr or "", max_lines=20, max_chars=1200),
        "path": os.path.relpath(check_dir, os.path.dirname(round_dir)),
    }


def _evaluate_reachability_quality_gate(reachability: Optional[Dict[str, Any]]) -> List[Dict[str, str]]:
    if not isinstance(reachability, dict):
        return []
    if not reachability.get("attempted"):
        return []
    if reachability.get("goal_reachable") is not True:
        return []
    stdout_summary = str(reachability.get("stdout_summary") or "").lower()
    reason = str(reachability.get("reason") or "").lower()
    explicit_initial_vacuous = (
        ("violated by the initial state" in stdout_summary)
        or ("initial state:" in stdout_summary and "__agentnotgoal" in stdout_summary)
        or ("violated by the initial state" in reason)
    )
    if explicit_initial_vacuous:
        return [
            {
                "id": "trivial_reachability_via_initial_goal",
                "message": (
                    "Reachability goal is already satisfied by an initial state. "
                    "This is a vacuous pass and does not demonstrate progress from non-goal states."
                ),
            }
        ]
    return []


def _detect_scripted_step_action_policy(spec_text: str) -> bool:
    if not spec_text or "step" not in spec_text.lower():
        return False
    ops = _extract_operator_bodies(spec_text)
    if "Next" not in ops:
        return False
    next_body = ops.get("Next", "")
    action_names = sorted(set(re.findall(r"\bAction\d+\b", next_body)))
    if len(action_names) < 3:
        return False
    scripted_count = 0
    for name in action_names:
        body = ops.get(name, "")
        if re.search(r"\bstep\s*=\s*\d+\b", body) and re.search(r"\bstep'\s*=\s*\d+\b", body):
            scripted_count += 1
    return scripted_count >= max(3, len(action_names) - 1)


def _parse_cfg_constants(cfg_text: str) -> Dict[str, str]:
    assigns: Dict[str, str] = {}
    if not cfg_text:
        return assigns
    in_constants = False
    for raw in cfg_text.splitlines():
        line = raw.rstrip()
        if line.strip() == "CONSTANTS":
            in_constants = True
            continue
        if in_constants and re.match(r"^[A-Z_]+$", line.strip()):
            in_constants = False
        if not in_constants:
            continue
        match = re.match(r"^\s*([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.+?)\s*$", line)
        if match:
            assigns[match.group(1)] = match.group(2)
    return assigns


def _parse_cfg_checks(cfg_text: str) -> Dict[str, List[str]]:
    out: Dict[str, List[str]] = {"INVARIANT": [], "PROPERTY": []}
    if not cfg_text:
        return out

    section: Optional[str] = None
    headers = {"SPECIFICATION", "INIT", "NEXT", "INVARIANT", "PROPERTY", "CONSTANTS", "CONSTRAINT", "VIEW"}
    ident = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")

    for raw in cfg_text.splitlines():
        line = raw.strip()
        if not line:
            continue
        if line in headers:
            section = line if line in {"INVARIANT", "PROPERTY"} else None
            continue
        if section not in {"INVARIANT", "PROPERTY"}:
            continue
        name = line.split("\*", 1)[0].strip()
        if ident.match(name):
            out[section].append(name)
    return out




def _normalize_token(text: str) -> str:
    return re.sub(r"[^a-z0-9_]", "", (text or "").lower())


_NUMBER_WORDS = {
    "zero": 0,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
}


def _parse_number_token(token: str) -> Optional[int]:
    raw = (token or "").strip().lower()
    if raw == "":
        return None
    if re.fullmatch(r"-?\d+", raw):
        return int(raw)
    return _NUMBER_WORDS.get(raw)


def _structured_text_blob(structured: Optional[Dict[str, Any]]) -> str:
    if not isinstance(structured, dict):
        return ""
    parts: List[str] = []
    for key in ("summary", "safety", "liveness", "constraints"):
        value = structured.get(key)
        if isinstance(value, str):
            parts.append(value)
        elif isinstance(value, list):
            parts.extend([str(item) for item in value if str(item).strip()])
    for key in ("state_vars", "actions"):
        value = structured.get(key)
        if isinstance(value, dict):
            for k, v in value.items():
                parts.append(str(k))
                parts.append(str(v))
    return "\n".join(parts)


def _extract_expected_target_numbers(structured: Optional[Dict[str, Any]]) -> List[int]:
    text = _structured_text_blob(structured)
    if not text:
        return []
    lowered = text.lower()
    exact_hits = set()
    goal_hits = set()
    fallback_hits = set()
    for match in re.finditer(r"exactly\s+([a-z]+|-?\d+)\b", lowered):
        value = _parse_number_token(match.group(1))
        if value is not None:
            exact_hits.add(value)
    for match in re.finditer(r"(?:target|goal)\w*\s*(?:amount)?\s*(?:is|=)?\s*([a-z]+|-?\d+)\b", lowered):
        value = _parse_number_token(match.group(1))
        if value is not None:
            goal_hits.add(value)
    for match in re.finditer(r"=\s*(-?\d+)\b", lowered):
        fallback_hits.add(int(match.group(1)))

    if exact_hits:
        return sorted(exact_hits)
    if goal_hits:
        return sorted(goal_hits)
    return sorted(fallback_hits)


def _resolve_var_token(token: str, variables: List[str]) -> Optional[str]:
    normalized = _normalize_token(token)
    if not normalized:
        return None
    exact = [var for var in variables if _normalize_token(var) == normalized]
    if exact:
        return exact[0]
    starts = [
        var
        for var in variables
        if _normalize_token(var).startswith(normalized) or normalized.startswith(_normalize_token(var))
    ]
    if starts:
        starts.sort(key=len)
        return starts[0]
    return None


def _with_action_guard_issues(spec_text: str) -> List[Dict[str, str]]:
    issues: List[Dict[str, str]] = []
    ops = _extract_operator_bodies(spec_text)
    variables = extract_variables_from_spec(spec_text)
    if not variables:
        return issues

    for op_name, body in ops.items():
        match = re.match(r"^([A-Za-z_][A-Za-z0-9_]*)With([A-Za-z_][A-Za-z0-9_]*)$", op_name)
        if not match:
            continue
        actor = _resolve_var_token(match.group(1), variables)
        item = _resolve_var_token(match.group(2), variables)
        if not actor or not item or actor == item:
            continue
        guard1 = re.search(rf"\b{re.escape(actor)}\b\s*=\s*\b{re.escape(item)}\b", body)
        guard2 = re.search(rf"\b{re.escape(item)}\b\s*=\s*\b{re.escape(actor)}\b", body)
        if not guard1 and not guard2:
            issues.append(
                {
                    "id": "with_action_missing_colocation_guard",
                    "message": (
                        f"Action {op_name} appears to carry {item} but lacks precondition {actor} = {item} in current state."
                    ),
                }
            )
    return issues


def _extract_parameterized_operator_names(spec_text: str) -> set[str]:
    names: set[str] = set()
    for line in (spec_text or "").splitlines():
        match = re.match(r"^\s*([A-Za-z_][A-Za-z0-9_]*)\s*\(([^)]*)\)\s*==", line)
        if not match:
            continue
        if match.group(2).strip():
            names.add(match.group(1))
    return names


def _extract_goal_like_operator_names(
    spec_text: str,
    properties_catalog: List[Dict[str, Any]],
) -> List[str]:
    ops = _extract_operator_bodies(spec_text)
    parameterized = _extract_parameterized_operator_names(spec_text)
    ident = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
    seen: set[str] = set()
    out: List[str] = []

    def add_name(name: str) -> None:
        if not name or name in seen or name in parameterized:
            return
        if not ident.match(name):
            return
        if name not in ops:
            return
        seen.add(name)
        out.append(name)

    for item in properties_catalog or []:
        if not item.get("enabled"):
            continue
        if item.get("class") != "Liveness":
            continue
        if item.get("check") not in {"PROPERTY", "REACHABILITY"}:
            continue
        prop_name = str(item.get("name") or "").strip()
        if prop_name:
            add_name(prop_name)
        prop_body = ops.get(prop_name, "")
        if not prop_body:
            continue
        for match in re.finditer(r"<>\s*\(?\s*([A-Za-z_][A-Za-z0-9_]*)\s*\)?", prop_body):
            add_name(match.group(1))
    return out


def _vacuous_goal_in_init_issues(
    spec_text: str,
    properties_catalog: List[Dict[str, Any]],
) -> List[Dict[str, str]]:
    issues: List[Dict[str, str]] = []
    ops = _extract_operator_bodies(spec_text)
    init_body = ops.get("Init", "")
    if not init_body:
        return issues

    offenders: List[str] = []
    for goal_name in _extract_goal_like_operator_names(spec_text, properties_catalog):
        if re.search(rf"\b{re.escape(goal_name)}\b", init_body):
            offenders.append(goal_name)
    if offenders:
        issues.append(
            {
                "id": "vacuous_goal_in_init",
                "message": (
                    "Init directly references goal/liveness operator(s): "
                    + ", ".join(offenders[:5])
                    + ". This risks vacuous reachability/liveness."
                ),
            }
        )
    return issues


def _invariant_transition_guard_issues(
    spec_text: str,
    properties_catalog: List[Dict[str, Any]],
) -> List[Dict[str, str]]:
    issues: List[Dict[str, str]] = []
    ops = _extract_operator_bodies(spec_text)
    if not ops:
        return issues

    invariant_names = [
        str(item.get("name") or "").strip()
        for item in properties_catalog or []
        if item.get("enabled")
        and item.get("check") == "INVARIANT"
        and str(item.get("name") or "").strip()
    ]
    if not invariant_names:
        return issues

    action_like = [
        name
        for name, body in ops.items()
        if body and _contains_primed_symbol(body) and not _looks_temporal(body)
    ]
    guard_contexts = [name for name in ["Next", "SafeNext"] if name in ops] + action_like
    offenders: List[str] = []
    for ctx in guard_contexts:
        body = ops.get(ctx, "")
        if not body:
            continue
        hit_names = [
            inv
            for inv in invariant_names
            if re.search(rf"\b{re.escape(inv)}\b\s*'?", body)
        ]
        if hit_names:
            offenders.append(f"{ctx}: {', '.join(hit_names[:4])}")
    if offenders:
        issues.append(
            {
                "id": "invariant_used_as_transition_guard",
                "message": (
                    "Safety/type invariants are referenced inside actions or Next/SafeNext: "
                    + "; ".join(offenders[:6])
                    + ". Keep Next pure and let TLC check invariants separately."
                ),
            }
        )
    return issues


def _missing_progress_structure_issues(
    spec_text: str,
    properties_catalog: List[Dict[str, Any]],
    structured: Dict[str, Any],
) -> List[Dict[str, str]]:
    issues: List[Dict[str, str]] = []
    liveness_enabled = [
        item
        for item in properties_catalog or []
        if item.get("enabled")
        and item.get("class") == "Liveness"
        and item.get("check") in {"PROPERTY", "REACHABILITY"}
    ]
    if not liveness_enabled:
        return issues
    has_universal_liveness = any(item.get("check") == "PROPERTY" for item in liveness_enabled)

    spec_lower = (spec_text or "").lower()
    has_fairness = ("wf_" in spec_lower) or ("sf_" in spec_lower)
    vars_list = extract_variables_from_spec(spec_text)
    ops = _extract_operator_bodies(spec_text)
    names = list(vars_list) + list(ops.keys())
    progress_tokens = ("phase", "step", "stage", "rank", "progress", "counter", "turn", "pc", "measure", "remaining", "fuel")
    has_progress_marker = any(any(tok in (name or "").lower() for tok in progress_tokens) for name in names)
    goal_names = _extract_goal_like_operator_names(spec_text, properties_catalog)
    liveness_text = " ".join(_safe_list_str(_safe_dict(structured).get("liveness")))
    termination_hint = any(tok in liveness_text.lower() for tok in ("eventually", "reach", "goal", "terminate", "finish", "complete"))

    if termination_hint and not goal_names:
        issues.append(
            {
                "id": "missing_explicit_goal_operator",
                "message": "Liveness/reachability intent exists, but spec does not expose a clear goal operator for checking.",
            }
        )
    if termination_hint and has_universal_liveness and not has_fairness and not has_progress_marker:
        issues.append(
            {
                "id": "missing_progress_structure",
                "message": (
                    "Liveness/reachability intent exists, but spec has no explicit fairness or progress/phase/rank structure. "
                    "Add a goal operator plus a progress measure or fairness only when required by semantics."
                ),
            }
        )
    return issues


def _is_state_predicate_body(body: str) -> bool:
    text = (body or "").strip()
    if not text:
        return False
    if _looks_temporal(text) or _contains_primed_symbol(text):
        return False
    if re.fullmatch(r"TRUE|FALSE", text):
        return True
    predicate_markers = (
        "/\\",
        "\\/",
        "=>",
        "<=>",
        "\\A",
        "\\E",
        "\\in",
        "\\notin",
        "\\subseteq",
        "=",
        "#",
        "<=",
        ">=",
        "<",
        ">",
        "~",
    )
    if any(tok in text for tok in predicate_markers):
        return True
    if text.startswith("IF ") or text.startswith("CASE "):
        return True
    if text.startswith("{") or text.startswith("[") or text.startswith("<<"):
        return False
    if re.fullmatch(r"-?\d+(?:\.\.-?\d+)?", text):
        return False
    if re.fullmatch(r'"[^"\n]*"', text):
        return False
    return False


def _reachability_target_issues(
    spec_text: str,
    properties_catalog: List[Dict[str, Any]],
) -> List[Dict[str, str]]:
    issues: List[Dict[str, str]] = []
    ops = _extract_operator_bodies(spec_text)
    parameterized = _extract_parameterized_operator_names(spec_text)
    reserved = {"Init", "Next", "SafeNext", "Spec", "CompleteSpec"}

    invalid: List[str] = []
    valid: List[str] = []
    for item in properties_catalog or []:
        if not item.get("enabled"):
            continue
        if item.get("check") != "REACHABILITY":
            continue
        name = str(item.get("name") or "").strip()
        if not name:
            continue
        body = ops.get(name, "")
        reason: Optional[str] = None
        if name in reserved:
            reason = "reserved system operator"
        elif name in parameterized:
            reason = "operator takes arguments"
        elif not body:
            reason = "definition missing"
        elif _looks_temporal(body):
            reason = "temporal formula instead of state predicate"
        elif _contains_primed_symbol(body):
            reason = "references primed state"
        elif not _is_state_predicate_body(body):
            reason = "not a nullary state predicate"
        if reason:
            invalid.append(f"{name} ({reason})")
        else:
            valid.append(name)

    if invalid:
        issues.append(
            {
                "id": "invalid_reachability_target",
                "message": (
                    "Reachability checks must target nullary state predicates. Invalid targets: "
                    + ", ".join(invalid[:8])
                    + "."
                ),
            }
        )
    if any(item.get("enabled") and item.get("check") == "REACHABILITY" for item in properties_catalog or []) and not valid:
        issues.append(
            {
                "id": "missing_reachability_goal_predicate",
                "message": (
                    "Reachability semantics is enabled, but no valid goal predicate remains. "
                    "Provide a nullary state predicate such as Goal or AllDone."
                ),
            }
        )
    return issues


def _strip_tla_strings_and_comments(text: str) -> str:
    if not text:
        return ""
    out = re.sub(r"\(\*.*?\*\)", " ", text, flags=re.S)
    out = re.sub(r'"(?:\\.|[^"\\])*"', " ", out)
    out_lines: List[str] = []
    for line in out.splitlines():
        if "\*" in line:
            line = line.split("\*", 1)[0]
        out_lines.append(line)
    return "\n".join(out_lines)


def _extract_declared_operator_names(spec_text: str) -> set[str]:
    names: set[str] = set()
    for match in re.finditer(
        r"(?m)^\s*([A-Za-z_][A-Za-z0-9_]*)\s*(?:\([^)]*\)|\[[^\]]+\])?\s*==",
        spec_text or "",
    ):
        names.add(match.group(1))
    return names


def _undefined_identifier_issues(spec_text: str) -> List[Dict[str, str]]:
    issues: List[Dict[str, str]] = []
    clean = _strip_tla_strings_and_comments(spec_text)
    if not clean:
        return issues

    declared = set(extract_constants_from_spec(spec_text))
    declared |= set(extract_variables_from_spec(spec_text))
    declared |= _extract_declared_operator_names(spec_text)
    for match in re.finditer(r"\bLET\s+([A-Za-z_][A-Za-z0-9_]*)\s*(?:\[[^\]]+\]|\([^)]*\))?\s*==", clean):
        declared.add(match.group(1))
    for match in re.finditer(r"\\[AE]\s+([^:]+):", clean):
        for name in re.findall(r"\b[A-Za-z_][A-Za-z0-9_]*\b", match.group(1)):
            declared.add(name)

    builtin_or_keyword = {
        "TRUE",
        "FALSE",
        "BOOLEAN",
        "Nat",
        "Int",
        "Integers",
        "Naturals",
        "Min",
        "Max",
        "Cardinality",
        "IsFiniteSet",
        "Seq",
        "Len",
        "Head",
        "Tail",
        "Append",
        "SubSeq",
        "DOMAIN",
        "SUBSET",
        "UNION",
        "CHOOSE",
        "EXCEPT",
        "CASE",
        "OTHER",
        "LET",
        "IN",
        "IF",
        "THEN",
        "ELSE",
        "UNCHANGED",
        "ENABLED",
        "WF_",
        "SF_",
        "ASSUME",
        "PROVE",
        "THEOREM",
        "LEMMA",
        "COROLLARY",
        "RECURSIVE",
        "PROOF",
        "QED",
        "EXTENDS",
        "MODULE",
        "VARIABLES",
        "VARIABLE",
        "CONSTANT",
        "CONSTANTS",
        "Init",
        "Next",
        "Spec",
    }

    body_lines: List[str] = []
    for raw in clean.splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith("----") and "MODULE" in line:
            continue
        if re.match(r"^(EXTENDS|VARIABLES?|CONSTANTS?)\b", line):
            continue
        if re.match(r"^RECURSIVE\b", line):
            continue
        body_lines.append(raw)
    body = "\n".join(body_lines)

    unknown: List[str] = []
    seen = set()
    for token in re.findall(r"\b[A-Z][A-Za-z0-9_]*\b", body):
        if token in seen:
            continue
        seen.add(token)
        if len(token) <= 1:
            continue
        if re.fullmatch(r"[WS]F_[A-Za-z0-9_]+", token):
            continue
        if token in declared or token in builtin_or_keyword:
            continue
        unknown.append(token)
    if unknown:
        issues.append(
            {
                "id": "undefined_identifier_reference",
                "message": (
                    "Spec references identifiers that are not declared as VARIABLES/CONSTANTS/operators: "
                    + ", ".join(unknown[:8])
                    + "."
                ),
            }
        )
    return issues


def _unbounded_counter_issues(spec_text: str) -> List[Dict[str, str]]:
    issues: List[Dict[str, str]] = []
    clean = _strip_tla_strings_and_comments(spec_text)
    if not clean:
        return issues

    flagged: List[str] = []
    for var in extract_variables_from_spec(spec_text):
        in_unbounded_nat = re.search(
            rf"\b{re.escape(var)}\b\s*\\in\s*(?:Nat|Int|Naturals|Integers)\b",
            clean,
        ) is not None
        if not in_unbounded_nat:
            continue
        has_arith_update = re.search(
            rf"\b{re.escape(var)}'\s*=\s*{re.escape(var)}\s*[+\-]",
            clean,
        ) is not None
        if not has_arith_update:
            continue
        has_explicit_bound = re.search(
            rf"\b{re.escape(var)}\b\s*\\in\s*-?\d+\s*\.\.\s*([A-Za-z_][A-Za-z0-9_]*|-?\d+)",
            clean,
        ) is not None or re.search(
            rf"\b{re.escape(var)}\b\s*(?:<|<=)\s*([A-Za-z_][A-Za-z0-9_]*|-?\d+)",
            clean,
        ) is not None
        if has_explicit_bound:
            continue
        flagged.append(var)

    if flagged:
        issues.append(
            {
                "id": "unbounded_counter_state_space",
                "message": (
                    "Potential unbounded counter(s) with arithmetic growth detected: "
                    + ", ".join(flagged[:5])
                    + ". Use finite bounds (for example 0..MaxSteps) to keep TLC state space finite."
                ),
            }
        )
    return issues


def _infinite_state_domain_issues(spec_text: str) -> List[Dict[str, str]]:
    issues: List[Dict[str, str]] = []
    clean = _strip_tla_strings_and_comments(spec_text)
    if not clean:
        return issues

    ops = _extract_operator_bodies(spec_text)
    infinite_atoms = {"Int", "Nat", "Integers", "Naturals"}
    infinite_aliases = {
        name
        for name, body in ops.items()
        if any(re.search(rf"\b{atom}\b", body.strip()) for atom in infinite_atoms)
    }

    flagged: List[str] = []
    for var in extract_variables_from_spec(spec_text):
        var_flagged = False
        for match in re.finditer(rf"\b{re.escape(var)}\b\s*\\in\s*\[\s*([^\]\n]+?)\s*->", clean):
            domain_expr = match.group(1).strip()
            if any(re.search(rf"\b{atom}\b", domain_expr) for atom in infinite_atoms):
                var_flagged = True
                break
            if any(re.search(rf"\b{re.escape(alias)}\b", domain_expr) for alias in infinite_aliases):
                var_flagged = True
                break
        if var_flagged:
            flagged.append(var)
            continue

        for match in re.finditer(rf"\b{re.escape(var)}\b\s*\\in\s*Seq\(([^)]+)\)", clean):
            elem_expr = match.group(1).strip()
            if any(re.search(rf"\b{atom}\b", elem_expr) for atom in infinite_atoms):
                var_flagged = True
                break
            if any(re.search(rf"\b{re.escape(alias)}\b", elem_expr) for alias in infinite_aliases):
                var_flagged = True
                break
        if var_flagged:
            flagged.append(var)
            continue

        alias_match = re.search(rf"\b{re.escape(var)}\b\s*\\in\s*([A-Za-z_][A-Za-z0-9_]*)\b", clean)
        if alias_match and alias_match.group(1) in infinite_aliases:
            flagged.append(var)

    if flagged:
        issues.append(
            {
                "id": "infinite_state_domain",
                "message": (
                    "Potential infinite state-domain variable(s): "
                    + ", ".join(sorted(set(flagged))[:6])
                    + ". Use finite domains/bounds for TLC (for example bounded coordinates or finite index sets)."
                ),
            }
        )
    return issues


def _pre_tlc_quality_issues(
    spec_text: str,
    cfg_text: str,
    structured: Dict[str, Any],
    properties_catalog: List[Dict[str, Any]],
    source_spec: Optional[str] = None,
    source_language: Optional[str] = None,
) -> List[Dict[str, str]]:
    issues: List[Dict[str, str]] = []
    const_assigns = _parse_cfg_constants(cfg_text or "")
    cfg_checks = _parse_cfg_checks(cfg_text or "")
    cfg_invariants = set(cfg_checks.get("INVARIANT") or [])
    cfg_properties = set(cfg_checks.get("PROPERTY") or [])

    reverse: Dict[str, List[str]] = {}
    for name, value in const_assigns.items():
        reverse.setdefault(value, []).append(name)
    for value, names in reverse.items():
        if len(names) >= 2:
            numeric_value = re.fullmatch(r"-?\d+(?:\.\d+)?", value.strip()) is not None
            if numeric_value:
                issues.append(
                    {
                        "id": "duplicate_numeric_constant_assignment",
                        "message": (
                            "Multiple constants share the same numeric cfg value "
                            f"{value}: {', '.join(sorted(names))}. This is often intentional for bounds or initial values; review if the constants are meant to differ."
                        ),
                    }
                )
                continue
            issues.append(
                {
                    "id": "duplicate_constant_assignment",
                    "message": (
                        "Multiple constants share the same cfg value "
                        f"{value}: {', '.join(sorted(names))}. This may collapse the model semantics."
                    ),
                }
            )

    ident = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
    malformed_declared_checks = [
        str(item.get("name") or "").strip()
        for item in properties_catalog
        if item.get("enabled")
        and item.get("check") in {"INVARIANT", "PROPERTY"}
        and not ident.match(str(item.get("name") or "").strip())
    ]
    if malformed_declared_checks:
        issues.append(
            {
                "id": "malformed_declared_check_name",
                "message": (
                    "Catalog contains malformed check names (likely unparsed multi-definition text): "
                    + ", ".join(malformed_declared_checks[:3])
                ),
            }
        )

    enabled_safety_invariants = [
        str(item.get("name") or "").strip()
        for item in properties_catalog
        if item.get("enabled") and item.get("check") == "INVARIANT" and item.get("class") == "Safety"
    ]
    enabled_temporal_properties = [
        str(item.get("name") or "").strip()
        for item in properties_catalog
        if item.get("enabled") and item.get("check") == "PROPERTY" and item.get("class") == "Liveness"
    ]

    if enabled_safety_invariants and not cfg_invariants:
        issues.append(
            {
                "id": "enabled_safety_invariant_missing_from_cfg",
                "message": "Safety invariants are enabled in catalog but cfg has no INVARIANT section.",
            }
        )
    if enabled_temporal_properties and not cfg_properties:
        issues.append(
            {
                "id": "enabled_temporal_property_missing_from_cfg",
                "message": "Temporal properties are enabled in catalog but cfg has no PROPERTY section.",
            }
        )

    missing_cfg_invs = sorted(
        [name for name in enabled_safety_invariants if ident.match(name) and name not in cfg_invariants]
    )
    if missing_cfg_invs:
        issues.append(
            {
                "id": "enabled_invariant_not_emitted_in_cfg",
                "message": "Enabled invariants were dropped from cfg: " + ", ".join(missing_cfg_invs[:5]),
            }
        )
    missing_cfg_props = sorted(
        [name for name in enabled_temporal_properties if ident.match(name) and name not in cfg_properties]
    )
    if missing_cfg_props:
        issues.append(
            {
                "id": "enabled_property_not_emitted_in_cfg",
                "message": "Enabled temporal properties were dropped from cfg: " + ", ".join(missing_cfg_props[:5]),
            }
        )

    expected_targets = _extract_expected_target_numbers(structured)
    if expected_targets:
        for const_name, const_value in const_assigns.items():
            if not re.search(r"(target|goal)", const_name, re.I):
                continue
            if not re.fullmatch(r"-?\d+", const_value.strip()):
                continue
            value_int = int(const_value.strip())
            if value_int not in expected_targets:
                issues.append(
                    {
                        "id": "target_constant_mismatch_requirements",
                        "message": (
                            f"CFG sets {const_name} = {value_int}, but requirement text suggests target values {expected_targets}."
                        ),
                    }
                )

    ops = _extract_operator_bodies(spec_text)
    for item in properties_catalog:
        if item.get("check") != "INVARIANT" or item.get("class") != "Safety":
            continue
        name = str(item.get("name") or "")
        body = ops.get(name, "")
        if not body:
            continue
        disj = body.count("\/")
        conj = body.count("/\\")
        neg = body.count("~")
        has_quant = ("\A" in body) or ("\E" in body)
        has_impl = "=>" in body
        if disj >= 2 and conj <= 1 and neg == 0 and not has_quant and not has_impl:
            issues.append(
                {
                    "id": "weak_safety_invariant_shape",
                    "message": f"Safety invariant {name} looks permissive (mostly disjunctions without negated bad-state clauses).",
                }
            )

    issues.extend(_with_action_guard_issues(spec_text))
    issues.extend(_invariant_transition_guard_issues(spec_text, properties_catalog))
    issues.extend(_vacuous_goal_in_init_issues(spec_text, properties_catalog))
    issues.extend(_missing_progress_structure_issues(spec_text, properties_catalog, structured))
    issues.extend(_reachability_target_issues(spec_text, properties_catalog))
    issues.extend(structural_template_issues(spec_text, structured))
    issues.extend(_unbounded_counter_issues(spec_text))
    issues.extend(_infinite_state_domain_issues(spec_text))
    issues.extend(_undefined_identifier_issues(spec_text))

    policy_steps = re.findall(r"(?m)^\s*__PolicyStep\d+\s*==", spec_text or "")
    next_policy = re.search(r"(?m)^\s*Next\s*==\s*__PolicyNext\b", spec_text or "") is not None
    if policy_steps and next_policy:
        issues.append(
            {
                "id": "scripted_witness_policy",
                "message": (
                    "Spec uses scripted witness policy steps as primary Next relation. "
                    "This proves a fixed trace rather than validating the general transition system."
                ),
            }
        )
    if _detect_scripted_step_action_policy(spec_text or ""):
        issues.append(
            {
                "id": "scripted_step_action_policy",
                "message": (
                    "Spec appears to encode a fixed witness script via step-indexed actions "
                    "(for example Action0..ActionN with step/step' guards)."
                ),
            }
        )

    safety_reqs = _safe_list_str(_safe_dict(structured).get("safety"))
    liveness_reqs = _safe_list_str(_safe_dict(structured).get("liveness"))
    has_safety_inv = any(
        item.get("class") == "Safety"
        and item.get("check") == "INVARIANT"
        and item.get("enabled")
        for item in properties_catalog
    )
    has_liveness_prop = any(
        item.get("class") == "Liveness"
        and item.get("check") in {"PROPERTY", "REACHABILITY"}
        and item.get("enabled")
        for item in properties_catalog
    )
    if safety_reqs and not has_safety_inv:
        issues.append(
            {
                "id": "missing_enabled_safety_invariant",
                "message": "Structured safety requirements exist, but no enabled safety invariant is configured.",
            }
        )
    if liveness_reqs and not has_liveness_prop:
        issues.append(
            {
                "id": "missing_enabled_liveness_property",
                "message": "Structured liveness requirements exist, but no enabled temporal property is configured.",
            }
        )
    return issues


def _should_block_pre_tlc(issues: List[Dict[str, str]]) -> bool:
    if _compat_20260324_enabled():
        blocking = {
            "duplicate_constant_assignment",
            "malformed_declared_check_name",
            "enabled_safety_invariant_missing_from_cfg",
            "enabled_temporal_property_missing_from_cfg",
            "enabled_invariant_not_emitted_in_cfg",
            "enabled_property_not_emitted_in_cfg",
            "template_fixed_search_uses_seq",
            "template_goal_is_conditional",
            "template_broken_sequence_literal",
            "template_set_quantifier_mix",
            "template_prose_goal_placeholder",
            "template_freeform_search_helper",
            "unbounded_counter_state_space",
            "infinite_state_domain",
            "undefined_identifier_reference",
        }
    else:
        blocking = {
            "duplicate_constant_assignment",
            "weak_safety_invariant_shape",
            "with_action_missing_colocation_guard",
            "malformed_declared_check_name",
            "enabled_safety_invariant_missing_from_cfg",
            "enabled_temporal_property_missing_from_cfg",
            "enabled_invariant_not_emitted_in_cfg",
            "enabled_property_not_emitted_in_cfg",
            "target_constant_mismatch_requirements",
            "scripted_witness_policy",
            "scripted_step_action_policy",
            "template_fixed_search_uses_seq",
            "template_goal_is_conditional",
            "template_broken_sequence_literal",
            "template_set_quantifier_mix",
            "template_prose_goal_placeholder",
            "template_freeform_search_helper",
            "unbounded_counter_state_space",
            "infinite_state_domain",
            "undefined_identifier_reference",
        }
    return any(item.get("id") in blocking for item in issues)


def _choose_repair_strategy(
    error_type: Optional[str],
    same_spec_streak: int,
    reachability: Optional[Dict[str, Any]],
) -> str:
    if error_type == "Parse/Type Error":
        return "rewrite_from_scratch" if same_spec_streak >= 1 else "semantic_rewrite"
    if error_type == "TLC Error":
        return "rewrite_from_scratch" if same_spec_streak >= 1 else "semantic_rewrite"
    if error_type == "Quality Gate Failure":
        return "rewrite_from_scratch" if same_spec_streak >= 1 else "semantic_rewrite"
    if error_type == "Semantic Mismatch":
        return "rewrite_from_scratch" if same_spec_streak >= 1 else "semantic_rewrite"
    if error_type == "Reachability Failure":
        return "reachability_rewrite"
    if error_type == "Reachability Inconclusive":
        return "semantic_rewrite"
    if error_type == "Temporal Property Violation":
        reachable = None if not isinstance(reachability, dict) else reachability.get("goal_reachable")
        if reachable is False:
            return "reachability_rewrite"
        if same_spec_streak >= 1:
            return "progress_rewrite"
        return "progress_rewrite"
    if same_spec_streak >= 1:
        return "rewrite_from_scratch"
    return "standard"


def _infer_move_name(prev_vars: Dict[str, str], cur_vars: Dict[str, str]) -> str:
    def is_control_var(name: str) -> bool:
        lowered = name.lower()
        return any(tok in lowered for tok in ("phase", "step", "stage", "rank", "progress", "counter", "turn", "pc"))

    changed = [k for k in sorted(prev_vars.keys()) if prev_vars.get(k) != cur_vars.get(k)]
    if not changed:
        return "stutter"
    actor = [k for k in changed if "farmer" in k.lower()]
    cargo = [k for k in changed if k not in actor and not is_control_var(k)]
    if actor and cargo:
        return f"{actor[0]}_with_{cargo[0]}"
    if actor:
        return f"{actor[0]}_alone"
    return "changed_" + "_".join(changed)


def _build_strategy_hint_from_reachability(reachability: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if not isinstance(reachability, dict):
        return None
    if reachability.get("goal_reachable") is not True:
        return None
    trace = reachability.get("trace")
    if not isinstance(trace, dict):
        return None
    states = trace.get("states")
    if not isinstance(states, list) or len(states) < 2:
        return None
    concrete = [s.get("vars") for s in states if isinstance(s, dict) and isinstance(s.get("vars"), dict)]
    if len(concrete) < 2:
        return None
    moves: List[str] = []
    for i in range(1, len(concrete)):
        moves.append(_infer_move_name(concrete[i - 1], concrete[i]))
    return {
        "source": "reachability_trace",
        "steps": moves,
        "state_count": len(concrete),
        "goal_expr": reachability.get("goal_expr"),
        "note": "Use this witness as a phase-guided policy to eliminate non-progress cycles.",
    }


def run_langgraph_workflow(rt: LangGraphRuntime) -> int:
    if not LANGGRAPH_AVAILABLE:
        raise RuntimeError("LangGraph is not installed. Install with: pip install langgraph")

    args = rt.args
    check_properties = bool(args.check_properties)
    check_temporal_properties = bool(check_properties and args.liveness_semantics == "universal")
    liveness_required = bool(check_properties and args.liveness_semantics == "universal")
    local_parse_heal_passes = _env_int("TLA_AGENT_LOCAL_PARSE_HEAL_PASSES", 1, 0, 3)
    generation_candidates = 1
    spec_parallelism = 1
    args.multi_agent = False
    args.critic_max_candidates = 1
    args.spec_agent_parallelism = 1

    def _memory_context() -> Optional[Dict[str, Any]]:
        if rt.memory_manager and rt.memory_case_id:
            return rt.memory_manager.build_prompt_context(rt.memory_case_id)
        return None

    def round_dir(state: WorkflowState) -> str:
        return os.path.join(rt.run_dir, f"round_{int(state['round_idx'])}")

    def analysis_plan_node(state: WorkflowState) -> WorkflowState:
        ridx = int(state["round_idx"])
        rdir = round_dir(state)
        os.makedirs(rdir, exist_ok=True)
        llm = rt.llm_repair if ridx > 1 else rt.llm_initial
        last_failure = state.get("last_failure")
        prev = _safe_dict(state.get("analysis_plan"))
        analysis = generate_analysis_plan(
            state["nl"],
            llm,
            prev_analysis=prev if prev else None,
            last_error=last_failure if isinstance(last_failure, dict) else None,
            liveness_required=liveness_required,
            memory_context=_memory_context(),
        )
        write_json(os.path.join(rdir, "analysis_plan.json"), analysis)
        return {"analysis_plan": analysis, "final_analysis_plan": analysis}

    def _generate_one_candidate(
        state: WorkflowState,
        llm: LLMClient,
        ridx: int,
        candidate_idx: int,
        rdir: str,
    ) -> Dict[str, Any]:
        try:
            if ridx == 1 or not str(state.get("spec_text") or "").strip():
                parsed = generate_initial_spec(
                    state["nl"],
                    llm,
                    liveness_required=liveness_required,
                    analysis_plan=_safe_dict(state.get("analysis_plan")),
                    memory_context=_memory_context(),
                )
            else:
                repair_seed_spec = str(
                    state.get("best_source_spec")
                    or state.get("source_spec")
                    or state.get("spec_text")
                    or ""
                )
                parsed = fix_spec(
                    state["nl"],
                    _safe_dict(state.get("structured_requirements")),
                    repair_seed_spec,
                    _safe_dict(state.get("last_failure")),
                    llm,
                    liveness_required=liveness_required,
                    analysis_plan=_safe_dict(state.get("analysis_plan")),
                    repair_plan=_safe_dict(state.get("repair_plan")),
                    memory_context=_memory_context(),
                    iteration_log=list(state.get("iteration_log") or []),
                )
        except LLMError as e:
            return {
                "candidate_index": candidate_idx,
                "error": f"LLM request failed: {e}",
                "score": -10_000,
            }

        source_spec = reorder_operator_definitions(
            str(parsed.get("source_spec") or parsed.get("tla_spec") or "")
        )
        source_language = "tla"
        module_name = extract_module_name(source_spec)
        translation_prep = _prepare_modelcheck_spec(
            source_spec=source_spec,
            module_name=module_name,
            round_dir=rdir,
            jar_path=rt.jar_path,
            candidate_tag=f"candidate_{candidate_idx}_translate",
        )
        syntax_attempts: List[Dict[str, Any]] = list(translation_prep.get("syntax_attempts") or [])
        parse_ok = bool(translation_prep.get("success"))
        spec_text = str(translation_prep.get("modelcheck_spec") or "")
        module_name = str(translation_prep.get("module_name") or module_name)
        if parse_ok and _is_usable_spec(spec_text):
            spec_text, module_name, parse_ok, syntax_attempts = _run_local_syntax_self_heal(
                spec_text=spec_text,
                module_name=module_name,
                round_dir=rdir,
                jar_path=rt.jar_path,
                tlc_cmd=rt.tlc_cmd,
                max_heal_passes=local_parse_heal_passes,
                candidate_tag=f"candidate_{candidate_idx}",
            )
        elif not parse_ok:
            pass
        else:
            parse_ok = False
            syntax_attempts = [
                {
                    "pass": 0,
                    "parse_ok": False,
                    "tool": "shape_guard",
                    "exit_code": None,
                    "stdout_summary": "",
                    "stderr_summary": "Spec is missing required TLA module skeleton.",
                    "cmd": None,
                }
            ]

        structured = _safe_dict(parsed.get("structured_requirements")) or _safe_dict(state.get("structured_requirements"))
        constants = _safe_dict(parsed.get("constants")) or _safe_dict(state.get("constants"))
        properties_catalog = _safe_list_dict(parsed.get("properties_catalog"))
        if not properties_catalog:
            properties_catalog = _build_properties_catalog(
                spec_text,
                check_properties=check_properties,
                liveness_semantics=args.liveness_semantics,
            )

        inv_names = [item.get("name") for item in properties_catalog if item.get("check") == "INVARIANT"]
        prop_names = [
            item.get("name")
            for item in properties_catalog
            if item.get("check") in {"PROPERTY", "REACHABILITY"}
        ]
        inv_names = [str(x) for x in inv_names if str(x).strip()]
        prop_names = [str(x) for x in prop_names if str(x).strip()]
        inv_names, prop_names = resolve_checks(
            spec_text,
            invariants=inv_names,
            properties=prop_names if check_properties else [],
            guess_if_empty=True,
        )
        if args.liveness_semantics == "reachability":
            prop_names = sanitize_reachability_properties(spec_text, prop_names)
            if check_properties and not prop_names:
                prop_names = sanitize_reachability_properties(spec_text, guess_properties(spec_text))
            spec_text, prop_names, auto_reachability_source = _auto_reachability_goal(
                spec_text,
                prop_names if check_properties else [],
                _safe_dict(state.get("analysis_plan")),
            )
            if auto_reachability_source:
                prop_names = sanitize_reachability_properties(spec_text, prop_names)
        cleaned_spec = strip_named_invariants_from_transitions(spec_text, inv_names)
        cleaned_spec = strip_goal_references_from_init(cleaned_spec, prop_names)
        if cleaned_spec != spec_text:
            spec_text = reorder_operator_definitions(cleaned_spec)
            inv_names, prop_names = resolve_checks(
                spec_text,
                invariants=inv_names,
                properties=prop_names if check_properties else [],
                guess_if_empty=True,
            )
            if args.liveness_semantics == "reachability":
                prop_names = sanitize_reachability_properties(spec_text, prop_names)
                if check_properties and not prop_names:
                    prop_names = sanitize_reachability_properties(spec_text, guess_properties(spec_text))
                spec_text, prop_names, auto_reachability_source = _auto_reachability_goal(
                    spec_text,
                    prop_names if check_properties else [],
                    _safe_dict(state.get("analysis_plan")),
                )
                if auto_reachability_source:
                    prop_names = sanitize_reachability_properties(spec_text, prop_names)
        properties_catalog = _catalog_from_selected_names(
            properties_catalog,
            inv_names,
            prop_names,
            check_properties=check_properties,
            liveness_semantics=args.liveness_semantics,
        )
        temporal_prop_names: List[str] = []
        if check_temporal_properties:
            op_bodies = _extract_operator_bodies(spec_text)
            temporal_prop_names = [
                name for name in prop_names if _looks_temporal(op_bodies.get(name, ""))
            ]
        cfg_text = build_cfg(
            spec=spec_text,
            constants=constants,
            const_range=str(args.const_range),
            overrides=rt.overrides,
            invariants=inv_names,
            properties=temporal_prop_names if check_temporal_properties else [],
            allow_properties=check_temporal_properties,
        )

        quality_issues: List[Dict[str, str]] = []
        precheck_blocked = False
        if parse_ok:
            quality_issues = _pre_tlc_quality_issues(
                spec_text,
                cfg_text or "",
                structured,
                properties_catalog,
                source_spec=source_spec,
                source_language=source_language,
            )
            precheck_blocked = _should_block_pre_tlc(quality_issues)

        semantic_check = None
        if (
            parse_ok
            and not precheck_blocked
            and bool(args.multi_agent)
            and generation_candidates > 1
            and _is_usable_spec(spec_text)
        ):
            semantic_check = generate_semantic_check(
                state["nl"],
                spec_text,
                structured,
                properties_catalog,
                llm,
                analysis_plan=_safe_dict(state.get("analysis_plan")),
                verification_context={
                    "stage": "candidate_selection",
                    "round": ridx,
                    "candidate_index": candidate_idx,
                    "liveness_semantics": args.liveness_semantics,
                },
                memory_context=_memory_context(),
            )

        score = _candidate_score(spec_text, semantic_check)
        if not parse_ok:
            score -= 5_000
        if precheck_blocked:
            score -= 2_000
        mismatch_count = 0
        if isinstance(semantic_check, dict):
            mismatches = semantic_check.get("mismatches")
            if isinstance(mismatches, list):
                mismatch_count = len(mismatches)

        error = None
        if not parse_ok:
            error = "local syntax gate failed"
        elif precheck_blocked:
            error = "pre-TLC structural gate failed"

        return {
            "candidate_index": candidate_idx,
            "parsed": parsed,
            "spec_text": spec_text,
            "source_spec": source_spec,
            "source_language": source_language,
            "semantic_check": semantic_check,
            "semantic_match": None if not isinstance(semantic_check, dict) else semantic_check.get("is_match"),
            "mismatch_count": mismatch_count,
            "score": score,
            "spec_hash": _hash16(spec_text),
            "module_name": module_name,
            "parse_ok": parse_ok,
            "syntax_attempts": syntax_attempts,
            "quality_issues": quality_issues,
            "precheck_blocked": precheck_blocked,
            "error": error,
        }


    def generation_node(state: WorkflowState) -> WorkflowState:
        ridx = int(state["round_idx"])
        rdir = round_dir(state)
        os.makedirs(rdir, exist_ok=True)
        llm = rt.llm_initial if ridx == 1 else rt.llm_repair
        candidate_total = 1
        if bool(args.multi_agent):
            candidate_total = max(1, min(generation_candidates, int(args.critic_max_candidates)))

        candidates: List[Dict[str, Any]] = []
        if candidate_total <= 1 or spec_parallelism <= 1:
            for i in range(1, candidate_total + 1):
                candidates.append(_generate_one_candidate(state, llm, ridx, i, rdir))
        else:
            workers = min(spec_parallelism, candidate_total)
            with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
                future_map = {
                    executor.submit(_generate_one_candidate, state, llm, ridx, i, rdir): i
                    for i in range(1, candidate_total + 1)
                }
                for future in concurrent.futures.as_completed(future_map):
                    try:
                        candidates.append(future.result())
                    except Exception as e:  # pragma: no cover - defensive
                        candidates.append(
                            {
                                "candidate_index": future_map[future],
                                "error": f"candidate execution failed: {e}",
                                "score": -10_000,
                            }
                        )
            candidates.sort(key=lambda x: int(x.get("candidate_index") or 0))

        selection_payload = {
            "round": ridx,
            "multi_agent": bool(args.multi_agent),
            "candidate_total": candidate_total,
            "spec_agent_parallelism": spec_parallelism,
            "candidates": [
                {
                    "candidate_index": item.get("candidate_index"),
                    "score": item.get("score"),
                    "semantic_match": item.get("semantic_match"),
                    "mismatch_count": item.get("mismatch_count"),
                    "spec_hash": item.get("spec_hash"),
                    "parse_ok": item.get("parse_ok"),
                    "precheck_blocked": item.get("precheck_blocked"),
                    "quality_issues": item.get("quality_issues"),
                    "syntax_attempts": item.get("syntax_attempts"),
                    "error": item.get("error"),
                }
                for item in candidates
            ],
            "selected_candidate_index": None,
            "selection_reason": "",
        }
        candidate_selection_path = os.path.join(rdir, "candidate_selection.json")

        parsed_candidates = [
            c for c in candidates if isinstance(c, dict) and isinstance(c.get("parsed"), dict)
        ]
        parse_ok_candidates = [c for c in parsed_candidates if bool(c.get("parse_ok"))]
        if not parse_ok_candidates:
            reasons = [str(c.get("error") or "empty candidate") for c in candidates]
            syntax_diagnostics: List[str] = []
            for cand in candidates:
                cid = cand.get("candidate_index")
                for attempt in cand.get("syntax_attempts") or []:
                    if not isinstance(attempt, dict):
                        continue
                    syntax_diagnostics.append(
                        f"candidate {cid} syntax pass {attempt.get('pass')}: "
                        f"{attempt.get('stderr_summary') or attempt.get('stdout_summary') or 'parse failed'}"
                    )
            error_type = "Parse/Type Error" if candidates else "LLM Error"
            failure = {
                "error_type": error_type,
                "stdout_summary": "",
                "stderr_summary": "; ".join(reasons) if reasons else "No candidate returned usable spec.",
                "trace": None,
                "trace_summary": None,
                "diagnostics": (
                    syntax_diagnostics
                    if syntax_diagnostics
                    else ([f"LLM request failed: {r}" for r in reasons] if reasons else ["No candidate returned usable spec."])
                ),
                "stats": {},
                "candidate_selection_path": os.path.relpath(candidate_selection_path, rt.run_dir),
            }
            write_json(candidate_selection_path, selection_payload)
            return {
                "last_failure": failure,
                "candidate_selection_path": failure["candidate_selection_path"],
                "done": ridx >= int(state["max_rounds"]),
                "success": False,
                "exit_code": 2 if error_type == "Parse/Type Error" else 3,
                "final_error_type": error_type,
            }

        shortlist = [c for c in parse_ok_candidates if not bool(c.get("precheck_blocked"))]
        selection_reason = "highest score from candidate quality after syntax+structure gates"
        if not shortlist:
            shortlist = parse_ok_candidates
            selection_reason = "all parseable candidates failed structural gate; selected best parseable fallback"

        selected = max(
            shortlist,
            key=lambda x: (
                1 if not bool(x.get("precheck_blocked")) else 0,
                int(x.get("score") or -10_000),
                1 if x.get("semantic_match") is True else 0,
                -int(x.get("mismatch_count") or 0),
            ),
        )
        selection_payload["selected_candidate_index"] = selected.get("candidate_index")
        selection_payload["selection_reason"] = selection_reason if candidate_total > 1 else "single candidate"
        write_json(candidate_selection_path, selection_payload)

        parsed = _safe_dict(selected.get("parsed"))
        spec_text = reorder_operator_definitions(str(selected.get("spec_text") or ""))
        source_spec = str(selected.get("source_spec") or parsed.get("source_spec") or parsed.get("tla_spec") or spec_text)
        source_language = "tla"
        module_name = str(selected.get("module_name") or extract_module_name(spec_text))
        structured = _safe_dict(parsed.get("structured_requirements")) or _safe_dict(
            state.get("structured_requirements")
        )
        assumptions = _safe_list_str(parsed.get("assumptions")) or _safe_list_str(state.get("assumptions"))
        constants = _safe_dict(parsed.get("constants")) or _safe_dict(state.get("constants"))
        properties_catalog = _safe_list_dict(parsed.get("properties_catalog"))
        if not properties_catalog:
            properties_catalog = _build_properties_catalog(
                spec_text,
                check_properties=check_properties,
                liveness_semantics=args.liveness_semantics,
            )

        inv_names = [item.get("name") for item in properties_catalog if item.get("check") == "INVARIANT"]
        prop_names = [
            item.get("name")
            for item in properties_catalog
            if item.get("check") in {"PROPERTY", "REACHABILITY"}
        ]
        inv_names = [str(x) for x in inv_names if str(x).strip()]
        prop_names = [str(x) for x in prop_names if str(x).strip()]
        inv_names, prop_names = resolve_checks(
            spec_text,
            invariants=inv_names,
            properties=prop_names if check_properties else [],
            guess_if_empty=True,
        )
        if args.liveness_semantics == "reachability":
            prop_names = sanitize_reachability_properties(spec_text, prop_names)
            if check_properties and not prop_names:
                prop_names = sanitize_reachability_properties(spec_text, guess_properties(spec_text))
        properties_catalog = _catalog_from_selected_names(
            properties_catalog,
            inv_names,
            prop_names,
            check_properties=check_properties,
            liveness_semantics=args.liveness_semantics,
        )
        temporal_prop_names: List[str] = []
        if check_temporal_properties:
            op_bodies = _extract_operator_bodies(spec_text)
            temporal_prop_names = [
                name for name in prop_names if _looks_temporal(op_bodies.get(name, ""))
            ]
        cfg_text = build_cfg(
            spec=spec_text,
            constants=constants,
            const_range=str(args.const_range),
            overrides=rt.overrides,
            invariants=inv_names,
            properties=temporal_prop_names if check_temporal_properties else [],
            allow_properties=check_temporal_properties,
        )

        write_round_files(rdir, module_name, spec_text, cfg_text)
        current_hash = _hash16(spec_text)
        prev_hash = str(state.get("prev_spec_hash") or "")
        same_streak = int(state.get("same_spec_streak") or 0) + 1 if prev_hash == current_hash else 0
        return {
            "module_name": module_name,
            "spec_text": spec_text,
            "source_spec": source_spec,
            "source_language": source_language,
            "cfg_text": cfg_text or "",
            "structured_requirements": structured,
            "assumptions": assumptions,
            "constants": constants,
            "properties_catalog": properties_catalog,
            "requirement_risks": _build_requirement_risks(assumptions, args.liveness_semantics),
            "candidate_selection_path": os.path.relpath(candidate_selection_path, rt.run_dir),
            "prev_spec_hash": current_hash,
            "same_spec_streak": same_streak,
        }

    def precheck_node(state: WorkflowState) -> WorkflowState:
        spec_text = str(state.get("spec_text") or "")
        module_name = str(state.get("module_name") or "")
        ridx = int(state["round_idx"])
        if spec_text.strip() and module_name and "---- MODULE" in spec_text and "==" in spec_text:
            quality_issues = _pre_tlc_quality_issues(
                spec_text,
                str(state.get("cfg_text") or ""),
                _safe_dict(state.get("structured_requirements")),
                _safe_list_dict(state.get("properties_catalog")),
                source_spec=str(state.get("source_spec") or spec_text),
                source_language="tla",
            )
            if not _should_block_pre_tlc(quality_issues):
                return {"last_failure": None}
            failure = {
                "error_type": "Quality Gate Failure",
                "stdout_summary": "",
                "stderr_summary": "Pre-TLC semantic quality gate failed.",
                "trace": None,
                "trace_summary": None,
                "diagnostics": [f"Quality gate: {item.get('message')}" for item in quality_issues],
                "stats": {},
                "quality_issues": quality_issues,
                "candidate_selection_path": state.get("candidate_selection_path"),
            }
            return {
                "last_failure": failure,
                "done": ridx >= int(state["max_rounds"]),
                "success": False,
                "exit_code": 0,
                "final_error_type": "Quality Gate Failure",
            }
        failure = {
            "error_type": "Parse/Type Error",
            "stdout_summary": "",
            "stderr_summary": "Precheck failed: incomplete TLA+ module text.",
            "trace": None,
            "trace_summary": None,
            "diagnostics": ["Generated spec is incomplete or malformed before TLC."],
            "stats": {},
            "candidate_selection_path": state.get("candidate_selection_path"),
        }
        return {
            "last_failure": failure,
            "done": ridx >= int(state["max_rounds"]),
            "success": False,
            "exit_code": 0,
            "final_error_type": "Parse/Type Error",
        }

    def verify_node(state: WorkflowState) -> WorkflowState:
        ridx = int(state["round_idx"])
        rdir = round_dir(state)
        module_name = str(state.get("module_name") or "")
        precheck_failure = _safe_dict(state.get("last_failure"))
        iteration_log = list(state.get("iteration_log") or [])
        candidate_selection_rel = state.get("candidate_selection_path")

        precheck_error = str(precheck_failure.get("error_type") or "")
        if precheck_failure and precheck_error in {"Parse/Type Error", "Quality Gate Failure"}:
            entry = {
                "round": ridx,
                "generation_source": "langgraph",
                "success": False,
                "error_type": precheck_error,
                "tlc_mode": "precheck",
                "spec_path": os.path.relpath(os.path.join(rdir, f"{module_name}.tla"), rt.run_dir)
                if module_name
                else None,
                "stdout_path": None,
                "stderr_path": None,
                "trace_path": None,
                "stdout_summary": "",
                "stderr_summary": precheck_failure.get("stderr_summary"),
                "trace_summary": None,
                "diagnostics": precheck_failure.get("diagnostics") or [],
                "spec_hash": _hash16(str(state.get("spec_text") or "")),
                "same_spec_as_prev": False,
                "same_spec_streak": 0,
                "reachability": None,
                "strategy_hint": None,
                "repair_strategy": "langgraph_repair",
                "analysis_plan": _safe_dict(state.get("analysis_plan")),
                "repair_plan": _safe_dict(state.get("repair_plan")) if isinstance(state.get("repair_plan"), dict) else None,
                "parse_phase_failed": precheck_error == "Parse/Type Error",
                "quality_issues": _safe_list_dict(precheck_failure.get("quality_issues")),
                "stats": {},
                "cmd": [],
                "fallback": None,
                "semantic_check": None,
                "liveness_required": liveness_required,
                "liveness_semantics": args.liveness_semantics,
                "trace_artifacts": _write_round_trace_artifacts(
                    run_dir=rt.run_dir,
                    round_idx=ridx,
                    error_type=precheck_error,
                    stats={},
                    trace=None,
                    trace_summary=None,
                ),
                "candidate_selection_path": candidate_selection_rel,
                "failure_attribution": _failure_attribution(precheck_error),
            }
            iteration_log.append(entry)
            if rt.memory_manager and rt.memory_case_id:
                rt.memory_manager.record_round(
                    rt.memory_case_id,
                    ridx,
                    precheck_error,
                    "langgraph_repair",
                    diagnostics=entry["diagnostics"],
                    quality_issues=entry["quality_issues"],
                    semantic_check=None,
                )
            done = ridx >= int(state["max_rounds"])
            current_score = _outcome_score(False, precheck_error, [])
            best_failure_update = (
                {"best_failure": precheck_failure}
                if current_score >= int(state.get("best_outcome_score") or -1)
                and precheck_error != "Parse/Type Error"
                else {}
            )
            best_updates = _maybe_promote_best_attempt(
                state,
                spec_text=str(state.get("spec_text") or ""),
                source_spec=str(state.get("source_spec") or state.get("spec_text") or ""),
                module_name=str(state.get("module_name") or ""),
                success=False,
                error_type=precheck_error,
                stages=[],
                round_idx=ridx,
            )
            return {
                "iteration_log": iteration_log,
                **best_updates,
                **best_failure_update,
                "done": done,
                "success": False,
                "exit_code": 0,
                "final_error_type": precheck_error,
            }

        extra_args = ["-dfid", str(args.dfid)] if args.dfid is not None else []
        spec_text = str(state.get("spec_text") or "")
        constants = _safe_dict(state.get("constants"))
        properties_catalog = _safe_list_dict(state.get("properties_catalog"))
        inv_names = _enabled_check_names(properties_catalog, checks={"INVARIANT"})
        prop_names = _enabled_check_names(
            properties_catalog,
            checks={"PROPERTY", "REACHABILITY"},
            class_name="Liveness",
        )
        inv_names, prop_names = resolve_checks(
            spec_text,
            invariants=inv_names,
            properties=prop_names if check_properties else [],
            guess_if_empty=True,
        )
        op_bodies = _extract_operator_bodies(spec_text)
        temporal_prop_names = [name for name in prop_names if _looks_temporal(op_bodies.get(name, ""))]

        semantic_check = None
        reachability = None
        negative_test = None
        diagnostics: List[str] = []
        quality_issues: List[Dict[str, str]] = []
        verification_stages: List[Dict[str, Any]] = []
        last_stage_result: Optional[Dict[str, Any]] = None
        trace = None
        trace_summary = None
        delta_analysis = None
        stats: Dict[str, Any] = {}
        error_type: Optional[str] = None
        success = True

        safety_stage = _run_verification_stage(
            stage_name="safety",
            module_name=module_name,
            spec_text=spec_text,
            round_dir=rdir,
            constants=constants,
            const_range=str(args.const_range),
            overrides=rt.overrides,
            invariants=inv_names,
            properties=[],
            tlc_timeout=int(args.tlc_timeout),
            tlc_cmd=rt.tlc_cmd,
            jar_path=rt.jar_path,
            deadlock=False,
            extra_args=extra_args,
        )
        verification_stages.append(_public_stage_result(safety_stage))
        last_stage_result = safety_stage
        success = bool(safety_stage.get("success"))
        error_type = safety_stage.get("error_type")
        stats = _safe_dict(safety_stage.get("stats"))
        trace = safety_stage.get("trace")
        trace_summary = safety_stage.get("trace_summary")
        delta_analysis = safety_stage.get("delta_analysis")

        if success and bool(args.deadlock):
            deadlock_stage = _run_verification_stage(
                stage_name="deadlock",
                module_name=module_name,
                spec_text=spec_text,
                round_dir=rdir,
                constants=constants,
                const_range=str(args.const_range),
                overrides=rt.overrides,
                invariants=inv_names,
                properties=prop_names,
                tlc_timeout=int(args.tlc_timeout),
                tlc_cmd=rt.tlc_cmd,
                jar_path=rt.jar_path,
                deadlock=True,
                extra_args=extra_args,
            )
            verification_stages.append(_public_stage_result(deadlock_stage))
            last_stage_result = deadlock_stage
            success = bool(deadlock_stage.get("success"))
            error_type = deadlock_stage.get("error_type")
            stats = _safe_dict(deadlock_stage.get("stats"))
            trace = deadlock_stage.get("trace")
            trace_summary = deadlock_stage.get("trace_summary")
            delta_analysis = deadlock_stage.get("delta_analysis")

        if success and check_temporal_properties:
            liveness_stage = _run_verification_stage(
                stage_name="liveness",
                module_name=module_name,
                spec_text=spec_text,
                round_dir=rdir,
                constants=constants,
                const_range=str(args.const_range),
                overrides=rt.overrides,
                invariants=inv_names,
                properties=temporal_prop_names,
                tlc_timeout=int(args.tlc_timeout),
                tlc_cmd=rt.tlc_cmd,
                jar_path=rt.jar_path,
                deadlock=False,
                extra_args=extra_args,
            )
            verification_stages.append(_public_stage_result(liveness_stage))
            last_stage_result = liveness_stage
            success = bool(liveness_stage.get("success"))
            error_type = liveness_stage.get("error_type")
            stats = _safe_dict(liveness_stage.get("stats"))
            trace = liveness_stage.get("trace")
            trace_summary = liveness_stage.get("trace_summary")
            delta_analysis = liveness_stage.get("delta_analysis")

        if success:
            quality_issues = _quality_issues_from_stats(stats, check_properties=check_properties)
            if quality_issues:
                success = False
                error_type = "Quality Gate Failure"
                diagnostics.extend([f"Quality gate: {item.get('message')}" for item in quality_issues])

        if success and check_properties and args.liveness_semantics == "reachability":
            reach_spec, reach_spec_name, _ = _ensure_base_stage_spec(spec_text)
            reachability = _run_goal_reachability_check(
                module_name=module_name,
                spec=reach_spec,
                properties=prop_names,
                round_dir=rdir,
                constants=constants,
                const_range=str(args.const_range),
                overrides=rt.overrides,
                tlc_timeout=int(args.tlc_timeout),
                tlc_cmd=rt.tlc_cmd,
                jar_path=rt.jar_path,
                deadlock=False,
                extra_args=extra_args,
                spec_name_override=reach_spec_name,
            )
            verification_stages.append(
                {
                    "name": "reachability",
                    "success": True if reachability.get("goal_reachable") is True else False,
                    "error_type": None if reachability.get("goal_reachable") is True else reachability.get("error_type"),
                    "timed_out": False,
                    "stats": {},
                    "stdout_summary": reachability.get("stdout_summary"),
                    "stderr_summary": reachability.get("stderr_summary"),
                    "trace_summary": reachability.get("trace_summary"),
                    "delta_analysis": reachability.get("delta_analysis"),
                    "path": reachability.get("path"),
                }
            )
            if not reachability.get("attempted"):
                success = False
                error_type = "Reachability Inconclusive"
                diagnostics.append("Reachability check was not attempted; missing or invalid goal expression.")
            else:
                goal_reachable = reachability.get("goal_reachable")
                if goal_reachable is False:
                    success = False
                    error_type = "Reachability Failure"
                    diagnostics.append("Goal is unreachable from Init under current Next relation.")
                elif goal_reachable is None:
                    success = False
                    error_type = "Reachability Inconclusive"
                    diagnostics.append("Goal reachability is inconclusive.")
                else:
                    vacuous = _evaluate_reachability_quality_gate(reachability)
                    if vacuous:
                        success = False
                        error_type = "Quality Gate Failure"
                        quality_issues.extend(vacuous)
                        diagnostics.extend([f"Quality gate: {item.get('message')}" for item in vacuous])

        if success:
            source_spec = str(state.get("source_spec") or spec_text)
            source_language = "tla"
            semantic_check = generate_semantic_check(
                state["nl"],
                spec_text,
                _safe_dict(state.get("structured_requirements")),
                properties_catalog,
                rt.llm_repair,
                analysis_plan=_safe_dict(state.get("analysis_plan")),
                verification_context={
                    "round": ridx,
                    "error_type": error_type,
                    "stats": stats,
                    "liveness_semantics": args.liveness_semantics,
                    "verification_stages": verification_stages,
                    "translated_tla_spec": None,
                    "source_language": source_language,
                },
                memory_context=_memory_context(),
            )
            if semantic_check.get("is_match") is False:
                success = False
                error_type = "Semantic Mismatch"
                diagnostics.append(str(semantic_check.get("summary") or "semantic mismatch"))

        if success and not _compat_20260324_enabled():
            negative_test = _run_negative_progress_test(
                module_name=module_name,
                spec_text=spec_text,
                round_dir=rdir,
                constants=constants,
                const_range=str(args.const_range),
                overrides=rt.overrides,
                tlc_timeout=int(args.tlc_timeout),
                tlc_cmd=rt.tlc_cmd,
                jar_path=rt.jar_path,
                extra_args=extra_args,
            )
            verification_stages.append(
                {
                    "name": "negative_progress",
                    "success": True if negative_test.get("passed") is True else False,
                    "error_type": None if negative_test.get("passed") is True else "Semantic Mismatch",
                    "timed_out": False,
                    "stats": {},
                    "stdout_summary": negative_test.get("stdout_summary"),
                    "stderr_summary": negative_test.get("stderr_summary"),
                    "trace_summary": negative_test.get("trace_summary"),
                    "delta_analysis": negative_test.get("delta_analysis"),
                    "path": negative_test.get("path"),
                }
            )
            if negative_test.get("attempted") and negative_test.get("passed") is False:
                success = False
                error_type = "Semantic Mismatch"
                diagnostics.append(
                    "Negative progress test failed: " + str(negative_test.get("reason") or "model may be over-constrained")
                )

        if last_stage_result is None:
            stdout_summary = ""
            stderr_summary = ""
        else:
            write_text(os.path.join(rdir, "stdout.txt"), str(last_stage_result.get("stdout") or ""))
            write_text(os.path.join(rdir, "stderr.txt"), str(last_stage_result.get("stderr") or ""))
            stdout_summary = str(last_stage_result.get("stdout_summary") or "")
            stderr_summary = str(last_stage_result.get("stderr_summary") or "")

        if error_type and not diagnostics:
            diagnostics.append(f"Detected failure: {error_type}")
        if error_type and isinstance(delta_analysis, dict):
            diagnostics.append("Trace delta: " + str(delta_analysis.get("explanation") or ""))
            changed_vars = _safe_list_str(delta_analysis.get("changed_vars"))
            if changed_vars:
                diagnostics.append("Changed variables on failing edge: " + ", ".join(changed_vars))

        same_spec_streak = int(state.get("same_spec_streak") or 0)
        strategy_hint = _build_strategy_hint_from_reachability(reachability)
        if strategy_hint and error_type == "Temporal Property Violation":
            diagnostics.append(
                "Witness strategy extracted from reachability trace: "
                + " -> ".join(_safe_list_str(strategy_hint.get("steps")))
            )
        repair_strategy = "standard" if success else _choose_repair_strategy(
            error_type,
            same_spec_streak=same_spec_streak,
            reachability=reachability,
        )

        trace_artifacts = _write_round_trace_artifacts(
            run_dir=rt.run_dir,
            round_idx=ridx,
            error_type=error_type,
            stats=stats,
            trace=trace if isinstance(trace, dict) else None,
            trace_summary=trace_summary if isinstance(trace_summary, list) else None,
            delta_analysis=delta_analysis if isinstance(delta_analysis, dict) else None,
            reachability=reachability if isinstance(reachability, dict) else None,
            verification_stages=verification_stages,
        )

        entry = {
            "round": ridx,
            "generation_source": "langgraph",
            "success": success,
            "error_type": error_type,
            "tlc_mode": "dfid" if args.dfid is not None else "bfs",
            "spec_path": os.path.relpath(os.path.join(rdir, f"{module_name}.tla"), rt.run_dir),
            "stdout_path": os.path.relpath(os.path.join(rdir, "stdout.txt"), rt.run_dir),
            "stderr_path": os.path.relpath(os.path.join(rdir, "stderr.txt"), rt.run_dir),
            "trace_path": trace_artifacts.get("trace_path"),
            "stdout_summary": stdout_summary,
            "stderr_summary": stderr_summary,
            "trace_summary": trace_summary,
            "delta_analysis": delta_analysis,
            "diagnostics": diagnostics,
            "spec_hash": _hash16(str(state.get("spec_text") or "")),
            "same_spec_as_prev": same_spec_streak > 0,
            "same_spec_streak": same_spec_streak,
            "reachability": reachability,
            "negative_test": negative_test,
            "verification_stages": verification_stages,
            "strategy_hint": strategy_hint,
            "repair_strategy": repair_strategy,
            "analysis_plan": _safe_dict(state.get("analysis_plan")),
            "repair_plan": _safe_dict(state.get("repair_plan")) if isinstance(state.get("repair_plan"), dict) else None,
            "parse_phase_failed": False,
            "quality_issues": quality_issues,
            "stats": stats,
            "cmd": [] if last_stage_result is None else (last_stage_result.get("cmd") or []),
            "fallback": None,
            "semantic_check": semantic_check,
            "liveness_required": liveness_required,
            "liveness_semantics": args.liveness_semantics,
            "trace_artifacts": trace_artifacts,
            "candidate_selection_path": candidate_selection_rel,
            "failure_attribution": None if success else _failure_attribution(error_type),
        }
        iteration_log.append(entry)
        if rt.memory_manager and rt.memory_case_id:
            rt.memory_manager.record_round(
                rt.memory_case_id,
                ridx,
                error_type,
                entry.get("repair_strategy"),
                diagnostics=diagnostics,
                quality_issues=quality_issues,
                semantic_check=semantic_check,
            )

        if success:
            best_updates = _maybe_promote_best_attempt(
                state,
                spec_text=str(state.get("spec_text") or ""),
                source_spec=str(state.get("source_spec") or state.get("spec_text") or ""),
                module_name=str(state.get("module_name") or ""),
                success=True,
                error_type=None,
                stages=verification_stages,
                round_idx=ridx,
            )
            summary = {
                "success": True,
                "error_type": None,
                "exit_code": 0,
                "timed_out": False,
                "stats": stats,
                "tlc_mode": "dfid" if args.dfid is not None else "bfs",
                "fallback": None,
                "explanation": _verification_explanation(True, None, False, int(args.tlc_timeout)),
                "rounds": len(iteration_log),
                "stages": verification_stages,
                "semantic_cycles_used": int(state.get("semantic_cycles_used") or 0),
                "semantic_max_cycles": int(args.semantic_max_cycles),
            }
            return {
                "iteration_log": iteration_log,
                "verification_summary": summary,
                "semantic_alignment": semantic_check,
                **best_updates,
                "done": True,
                "success": True,
                "exit_code": 0,
                "final_error_type": None,
                "last_tlc_stdout": "" if last_stage_result is None else str(last_stage_result.get("stdout") or ""),
                "last_tlc_stderr": "" if last_stage_result is None else str(last_stage_result.get("stderr") or ""),
            }

        failed_stage = next(
            (
                stage.get("name")
                for stage in verification_stages
                if isinstance(stage, dict) and stage.get("success") is False
            ),
            None,
        )
        if not failed_stage and error_type in {"Reachability Failure", "Reachability Inconclusive"}:
            failed_stage = "reachability"
        if not failed_stage and error_type == "Quality Gate Failure":
            failed_stage = "quality_gate"
        if not failed_stage and error_type == "Semantic Mismatch":
            if isinstance(negative_test, dict) and negative_test.get("attempted") and negative_test.get("passed") is False:
                failed_stage = "negative_progress"
            else:
                failed_stage = "semantic_gate"

        failure = {
            "error_type": error_type or "Unknown Error",
            "stdout_summary": stdout_summary,
            "stderr_summary": stderr_summary,
            "trace": trace if isinstance(trace, dict) else None,
            "trace_summary": trace_summary,
            "delta_analysis": delta_analysis,
            "diagnostics": diagnostics,
            "stats": stats,
            "reachability": reachability,
            "negative_test": negative_test,
            "verification_stages": verification_stages,
            "failed_stage": failed_stage,
            "strategy_hint": strategy_hint,
            "quality_issues": quality_issues,
            "candidate_selection_path": candidate_selection_rel,
            "failure_attribution": _failure_attribution(error_type),
        }

        semantic_cycles = int(state.get("semantic_cycles_used") or 0)
        if error_type == "Semantic Mismatch":
            semantic_cycles += 1

        done = ridx >= int(state["max_rounds"]) or (
            error_type == "Semantic Mismatch" and semantic_cycles > int(args.semantic_max_cycles)
        )
        if error_type == "TLC_NOT_FOUND":
            done = True

        process_exit_code = 0
        if error_type == "LLM Error":
            process_exit_code = 3
        elif error_type == "TLC_NOT_FOUND":
            process_exit_code = 2

        summary_exit_code = 0 if last_stage_result is None else int(last_stage_result.get("exit_code") or 0)
        summary_timed_out = False if last_stage_result is None else bool(last_stage_result.get("timed_out"))
        summary = {
            "success": False,
            "error_type": error_type,
            "exit_code": summary_exit_code,
            "timed_out": summary_timed_out,
            "stages": verification_stages,
            "stats": stats,
            "tlc_mode": "dfid" if args.dfid is not None else "bfs",
            "fallback": None,
            "explanation": _verification_explanation(False, error_type, summary_timed_out, int(args.tlc_timeout)),
            "rounds": len(iteration_log),
            "semantic_cycles_used": semantic_cycles,
            "semantic_max_cycles": int(args.semantic_max_cycles),
            "last_failure": failure,
            "suggestions": _suggestions(error_type),
            "failure_attribution": _failure_attribution(error_type),
        }
        best_updates = _maybe_promote_best_attempt(
            state,
            spec_text=str(state.get("spec_text") or ""),
            source_spec=str(state.get("source_spec") or state.get("spec_text") or ""),
            module_name=str(state.get("module_name") or ""),
            success=False,
            error_type=error_type,
            stages=verification_stages,
            round_idx=ridx,
        )
        best_failure_update = (
            {"best_failure": failure}
            if _outcome_score(False, error_type, verification_stages)
            >= int(state.get("best_outcome_score") or -1)
            else {}
        )
        return {
            "iteration_log": iteration_log,
            "verification_summary": summary,
            "last_failure": failure,
            "semantic_alignment": semantic_check,
            **best_updates,
            **best_failure_update,
            "done": done,
            "success": False,
            "exit_code": process_exit_code,
            "final_error_type": error_type,
            "semantic_cycles_used": semantic_cycles,
            "last_tlc_stdout": "" if last_stage_result is None else str(last_stage_result.get("stdout") or ""),
            "last_tlc_stderr": "" if last_stage_result is None else str(last_stage_result.get("stderr") or ""),
        }

    def failure_analysis_node(state: WorkflowState) -> WorkflowState:
        if bool(state.get("done")):
            return {}
        ridx = int(state["round_idx"]) + 1
        last_failure = _safe_dict(state.get("last_failure"))
        best_failure = _safe_dict(state.get("best_failure"))
        current_score = _outcome_score(
            False,
            last_failure.get("error_type"),
            _safe_list_dict(last_failure.get("verification_stages")),
        )
        best_score = int(state.get("best_outcome_score") or -1)
        repair_failure = last_failure
        if best_failure and best_score > current_score:
            repair_failure = best_failure

        repair_strategy = _choose_repair_strategy(
            repair_failure.get("error_type"),
            same_spec_streak=int(state.get("same_spec_streak") or 0),
            reachability=_safe_dict(repair_failure.get("reachability")),
        )
        focus = _safe_list_str(repair_failure.get("diagnostics"))
        if repair_failure is best_failure and best_failure:
            focus.append("Repair uses best prior failure context to avoid regression from the latest round.")
        delta_analysis = _safe_dict(repair_failure.get("delta_analysis"))
        if delta_analysis.get("explanation"):
            focus.append("Trace delta: " + str(delta_analysis.get("explanation")))
        failed_stage = str(repair_failure.get("failed_stage") or "").strip()
        if failed_stage:
            focus.append(f"Failed verification stage: {failed_stage}")
        repair_plan = {
            "summary": "Repair spec using last failure diagnostics.",
            "focus": focus,
            "error_type": repair_failure.get("error_type"),
            "repair_strategy": repair_strategy,
            "root_cause": _failure_attribution(repair_failure.get("error_type")),
            "delta_analysis": delta_analysis if delta_analysis else None,
            "verification_stages": _safe_list_dict(repair_failure.get("verification_stages")),
            "failed_stage": failed_stage or None,
            "source": "langgraph_failure_analysis",
        }
        return {"round_idx": ridx, "repair_plan": repair_plan}

    def route_after_verify(state: WorkflowState) -> str:
        return "finish" if bool(state.get("done")) else "repair"

    graph = StateGraph(WorkflowState)
    graph.add_node("analysis_plan", analysis_plan_node)
    graph.add_node("generation", generation_node)
    graph.add_node("precheck", precheck_node)
    graph.add_node("tlc_verification", verify_node)
    graph.add_node("failure_analysis", failure_analysis_node)
    graph.set_entry_point("analysis_plan")
    graph.add_edge("analysis_plan", "generation")
    graph.add_edge("generation", "precheck")
    graph.add_edge("precheck", "tlc_verification")
    graph.add_conditional_edges(
        "tlc_verification",
        route_after_verify,
        {"finish": END, "repair": "failure_analysis"},
    )
    graph.add_edge("failure_analysis", "analysis_plan")
    app = graph.compile()

    initial_state: WorkflowState = {
        "nl": args.nl,
        "round_idx": 1,
        "max_rounds": int(args.max_rounds),
        "analysis_plan": {},
        "final_analysis_plan": {},
        "repair_plan": None,
        "structured_requirements": {},
        "assumptions": [],
        "constants": {},
        "properties_catalog": [],
        "requirement_risks": [],
        "spec_text": "",
        "source_spec": "",
        "source_language": "tla",
        "module_name": "",
        "cfg_text": "",
        "last_failure": None,
        "verification_summary": {},
        "semantic_alignment": None,
        "iteration_log": [],
        "done": False,
        "success": False,
        "exit_code": 0,
        "final_error_type": None,
        "semantic_cycles_used": 0,
        "prev_spec_hash": None,
        "same_spec_streak": 0,
        "last_tlc_stdout": "",
        "last_tlc_stderr": "",
        "candidate_selection_path": None,
        "best_spec_text": "",
        "best_source_spec": "",
        "best_module_name": "",
        "best_outcome_score": -1,
        "best_error_type": None,
        "best_round_idx": 0,
        "best_failure": None,
    }

    state: WorkflowState = app.invoke(initial_state)

    assumptions = _safe_list_str(state.get("assumptions"))
    requirement_risks = _safe_list_dict(state.get("requirement_risks"))
    properties_catalog = _safe_list_dict(state.get("properties_catalog"))
    structured = _safe_dict(state.get("structured_requirements"))
    final_spec = str(state.get("spec_text") or "")
    final_source_spec = str(state.get("source_spec") or final_spec)
    final_source_language = "tla"
    verification_summary = _safe_dict(state.get("verification_summary"))
    iteration_log = list(state.get("iteration_log") or [])
    best_spec_text = str(state.get("best_spec_text") or "")
    best_source_spec = str(state.get("best_source_spec") or best_spec_text)
    best_round_idx = int(state.get("best_round_idx") or 0)
    best_error_type = state.get("best_error_type")

    if not requirement_risks:
        requirement_risks = _build_requirement_risks(assumptions, args.liveness_semantics)

    if not verification_summary:
        last_error = state.get("final_error_type") or "Unknown Error"
        verification_summary = {
            "success": bool(state.get("success")),
            "error_type": last_error,
            "exit_code": int(state.get("exit_code") or 0),
            "timed_out": False,
            "stats": {},
            "tlc_mode": "dfid" if args.dfid is not None else "bfs",
            "fallback": None,
            "explanation": _verification_explanation(False, last_error, False, int(args.tlc_timeout)),
            "rounds": len(iteration_log),
            "semantic_cycles_used": int(state.get("semantic_cycles_used") or 0),
            "semantic_max_cycles": int(args.semantic_max_cycles),
            "suggestions": _suggestions(last_error),
            "failure_attribution": _failure_attribution(last_error),
        }

    if not bool(verification_summary.get("success")) and best_spec_text:
        final_spec = best_spec_text
        final_source_spec = best_source_spec or best_spec_text
        verification_summary["best_attempt"] = {
            "round": best_round_idx or None,
            "error_type": best_error_type,
            "score": int(state.get("best_outcome_score") or 0),
        }

    memory_snapshot = None
    if rt.memory_manager and rt.memory_case_id:
        rt.memory_manager.finalize_case(
            case_id=rt.memory_case_id,
            success=bool(verification_summary.get("success")),
            final_error=verification_summary.get("error_type"),
            iteration_log=iteration_log,
        )
        memory_snapshot = rt.memory_manager.build_prompt_context(rt.memory_case_id)

    compat_20260324 = _compat_20260324_enabled()
    workflow_stages = (
        ["analysis_plan", "generation", "precheck", "tlc_verification", "failure_analysis"]
        if compat_20260324
        else [
            "analysis_plan",
            "generation",
            "precheck",
            "verify_safety",
            "verify_deadlock",
            "verify_liveness_or_reachability",
            "semantic_gate",
            "negative_progress_test",
            "failure_analysis",
        ]
    )

    final_report = {
        "workflow": {
            "engine": "langgraph",
            "stages": workflow_stages,
            "loop_rule": (
                "if tlc/precheck failure then return to generation with repair_plan; "
                "if semantic mismatch after TLC success then return to analysis_plan and regenerate"
            ),
            "max_rounds": int(args.max_rounds),
            "generation_candidates": generation_candidates,
            "spec_agent_parallelism": spec_parallelism,
            "multi_agent": bool(args.multi_agent),
            "critic_max_candidates": int(args.critic_max_candidates),
            "semantic_max_cycles": int(args.semantic_max_cycles),
            "semantic_cycles_used": int(state.get("semantic_cycles_used") or 0),
            "compat_20260324": compat_20260324,
        },
        "final_analysis_plan": _safe_dict(state.get("final_analysis_plan")),
        "last_repair_plan": _safe_dict(state.get("repair_plan")) if isinstance(state.get("repair_plan"), dict) else None,
        "assumptions": assumptions,
        "properties_catalog": properties_catalog,
        "requirement_risks": requirement_risks,
        "source_language": final_source_language,
        "final_source_spec": final_source_spec,
        "final_spec": final_spec,
        "semantic_alignment": state.get("semantic_alignment"),
        "memory": {
            "enabled": bool(rt.memory_manager is not None),
            "case_id": rt.memory_case_id if rt.memory_manager else None,
            "snapshot": memory_snapshot,
            "memory_dir": rt.meta.get("memory_dir") if rt.memory_manager else None,
        },
        "verification_summary": verification_summary,
        "iteration_log": iteration_log,
        "structured_requirements": structured,
    }

    write_json(os.path.join(rt.run_dir, "final_report.json"), final_report)
    rt.logger.write_properties(properties_catalog)
    rt.logger.write_requirement_risks(requirement_risks)
    rt.logger.write_spec(final_spec)
    if final_source_spec:
        rt.logger.write_source_spec(final_source_spec, language=final_source_language)
    rt.logger.write_tlc_output(str(state.get("last_tlc_stdout") or ""), str(state.get("last_tlc_stderr") or ""))
    rt.logger.write_tlc_summary(verification_summary)

    rt.meta["ended_at"] = utc_now()
    rt.meta["success"] = bool(verification_summary.get("success"))
    rt.meta["rounds"] = len(iteration_log)
    rt.meta["workflow_engine"] = "langgraph"
    rt.meta["generation_candidates"] = generation_candidates
    rt.meta["spec_agent_parallelism"] = spec_parallelism
    rt.logger.write_meta(rt.meta)

    run_dir_final = classify_run_dir(
        rt.run_dir,
        rt.base_log_dir,
        bool(verification_summary.get("success")),
    )

    print("Final TLA+ spec:\n")
    print(final_spec)
    print("Verification summary:\n")
    print(json.dumps(verification_summary, ensure_ascii=True, indent=2))
    print("Iteration log (max 5):")
    for entry in iteration_log:
        print(
            f"- Round {entry.get('round')}: success={entry.get('success')}, "
            f"error_type={entry.get('error_type')}"
        )
    print(f"\nRun artifacts:\n{run_dir_final}")

    return int(state.get("exit_code") or 0)
