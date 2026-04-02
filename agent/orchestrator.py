import argparse
import concurrent.futures
import hashlib
import json
import os
import re
import subprocess
import sys
from dataclasses import replace
from typing import Any, Dict, List, Optional, Tuple

from tools.file_io import load_dotenv, write_json, write_text
from tools.llm_client import LLMClient, LLMConfig, LLMError
from tools import prompt_store
from tools.logger import (
    RunLogger,
    base_meta,
    classify_run_dir,
    create_run_dir,
    default_project_name,
    relocate_legacy_root_run,
)
from tools.tlc_runner import TLCResult, run_tlc, write_round_files
from tools.utils import utc_now

from .planner import plan
from . import spec_writer as spec_writer_module
from .langgraph_workflow import (
    LangGraphRuntime,
    is_langgraph_available,
    run_langgraph_workflow,
)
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
    reorder_operator_definitions,
    repair_spec_from_parse_feedback,
    prepare_stage_spec_for_verification,
    resolve_checks,
    sanitize_contradictory_unchanged_assignments,
    sanitize_reachability_properties,
    sanitize_check_names,
    sanitize_wrapper_unchanged_conflicts,
    strip_orphan_unchanged_lines,
    strip_goal_references_from_init,
    strip_named_invariants_from_transitions,
    structural_template_issues,
    synthesize_policy_from_reachability,
)
from .fixer import fix_spec
from .memory import MemoryConfig, MemoryManager
from .verifier import parse_tlc_output, summarize_text


def _env_flag(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None or str(raw).strip() == "":
        return default
    return str(raw).strip().lower() not in {"0", "false", "off", "no"}


def _compat_20260324_enabled(args: Optional[argparse.Namespace] = None) -> bool:
    if args is not None and bool(getattr(args, "compat_20260324", False)):
        return True
    return _env_flag("TLA_AGENT_COMPAT_20260324", False)


def _apply_prompt_profile(compat_20260324: bool) -> None:
    if compat_20260324:
        spec_writer_module.MAIN_SYSTEM_PROMPT = prompt_store.get_prompt("main", "compat_20260324")
        spec_writer_module.REPAIR_SYSTEM_PROMPT = prompt_store.get_prompt("repair", "compat_20260324")
        spec_writer_module.SEMANTIC_CHECK_SYSTEM_PROMPT = prompt_store.get_prompt(
            "semantic_check", "compat_20260324"
        )
    else:
        spec_writer_module.MAIN_SYSTEM_PROMPT = prompt_store.get_prompt("main")
        spec_writer_module.REPAIR_SYSTEM_PROMPT = prompt_store.get_prompt("repair")
        spec_writer_module.SEMANTIC_CHECK_SYSTEM_PROMPT = prompt_store.get_prompt("semantic_check")


def parse_const_overrides(items: List[str]) -> Dict[str, str]:
    overrides: Dict[str, str] = {}
    for item in items or []:
        if "=" not in item:
            continue
        name, value = item.split("=", 1)
        name = name.strip()
        value = value.strip()
        if name:
            overrides[name] = value
    return overrides


def build_verification_explanation(
    success: bool,
    error_type: Optional[str],
    stats: Dict[str, Any],
    timed_out: bool,
    tlc_timeout: int,
) -> str:
    if success:
        parts = ["TLC completed without errors."]
        if stats:
            parts.append(f"Stats: {stats}")
        return " ".join(parts)

    if timed_out:
        return (
            f"TLC timed out after {tlc_timeout}s. "
            "Consider reducing constant ranges or simplifying the model."
        )

    if error_type == "Invariant Violation":
        return "TLC found an invariant violation. See trace for the counterexample."
    if error_type == "Temporal Property Violation":
        return (
            "TLC found a temporal property violation. This often means the liveness goal is "
            "not guaranteed for all behaviors. Consider removing the property or adding fairness/strategy."
        )
    if error_type == "Reachability Failure":
        return (
            "Safety/deadlock checks passed, but the goal state is not reachable from Init "
            "under the current transition relation."
        )
    if error_type == "Reachability Inconclusive":
        return (
            "Safety/deadlock checks passed, but reachability could not be evaluated "
            "(for example, goal expression missing or reachability check failed)."
        )
    if error_type == "Quality Gate Failure":
        return (
            "TLC ran successfully, but the resulting model failed semantic quality checks "
            "(for example, over-weak safety invariants or degenerate state space)."
        )
    if error_type == "Semantic Mismatch":
        return (
            "TLC checks passed, but semantic alignment check failed: the model does not faithfully "
            "match the original natural-language requirement."
        )
    if error_type == "Deadlock":
        return "TLC found a deadlock. See trace for the deadlocking state."
    if error_type == "Parse/Type Error":
        return "TLC reported a parse/type/configuration error. Review stderr/stdout for details."
    if error_type == "TLC Error":
        return (
            "TLC threw an unexpected runtime/configuration exception. "
            "This is usually caused by malformed expressions, bad cfg/spec references, "
            "or type/domain mismatches during state evaluation."
        )
    if error_type == "State Space Explosion":
        return (
            "TLC ran out of memory or explored too many states. "
            "Reduce constants or add constraints."
        )
    if error_type == "TLC_NOT_FOUND":
        return "TLC executable not found. Provide --tlc-cmd or --tla2tools-jar."
    if error_type == "LLM Error":
        return "LLM request failed before a complete verification round could run."
    return "TLC failed with an unknown error. Review stdout/stderr."


def summarize_trace(trace: Optional[Dict[str, Any]], max_states: int = 3) -> Optional[List[Dict[str, Any]]]:
    if not trace or "states" not in trace:
        return None
    states = trace.get("states") or []
    summary: List[Dict[str, Any]] = []
    for st in states[:max_states]:
        summary.append({"state": st.get("state"), "vars": st.get("vars")})
    return summary


def write_round_trace_artifacts(
    run_dir: str,
    round_idx: int,
    error_type: Optional[str],
    stats: Dict[str, Any],
    trace: Optional[Dict[str, Any]],
    trace_summary: Optional[List[Dict[str, Any]]],
    delta_analysis: Optional[Dict[str, Any]],
    reachability: Optional[Dict[str, Any]],
    verification_stages: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Optional[str]]:
    """
    Persist per-round trace artifacts under 06_trace so the directory is useful
    even when TLC does not emit a concrete counterexample trace.
    """
    out_dir = os.path.join(run_dir, "06_trace")
    os.makedirs(out_dir, exist_ok=True)

    trace_path: Optional[str] = None
    reach_trace_path: Optional[str] = None
    delta_path: Optional[str] = None

    if trace:
        trace_file = os.path.join(out_dir, f"round_{round_idx}_trace.json")
        write_json(trace_file, trace)
        trace_path = trace_file
    if delta_analysis:
        delta_file = os.path.join(out_dir, f"round_{round_idx}_delta_analysis.json")
        write_json(delta_file, delta_analysis)
        delta_path = delta_file

    reach_trace = None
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
            "delta_analysis": delta_analysis or None,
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


def build_failure_diagnostics(
    error_type: Optional[str],
    stdout_summary: str,
    trace: Optional[Dict[str, Any]],
    reachability: Optional[Dict[str, Any]] = None,
) -> List[str]:
    diagnostics: List[str] = []
    lowered = (stdout_summary or "").lower()

    if "specified as unchanged" in lowered and "was changed" in lowered:
        diagnostics.append(
            "TLC reported a variable changed while marked UNCHANGED. Remove contradictory UNCHANGED constraints."
        )
    m_unknown = re.search(r"unknown operator:\s*`([^`]+)'", stdout_summary, re.I)
    if m_unknown:
        diagnostics.append(
            f"Unknown operator {m_unknown.group(1)}. Ensure referenced operator names are defined and consistent."
        )

    if error_type == "Temporal Property Violation":
        if reachability and reachability.get("attempted"):
            diagnostics.append(
                "Reachability check: " + str(reachability.get("reason") or "no details")
            )
            if reachability.get("goal_reachable") is False:
                diagnostics.append("Goal appears unreachable under current Next relation.")
            elif reachability.get("goal_reachable") is True:
                diagnostics.append("Goal is reachable but not guaranteed on all behaviors.")
        concrete_states: List[Dict[str, Any]] = []
        if trace and isinstance(trace.get("states"), list):
            for st in trace.get("states") or []:
                vars_map = st.get("vars") or {}
                if isinstance(vars_map, dict) and vars_map:
                    concrete_states.append(vars_map)
        if concrete_states:
            last = concrete_states[-1]
            diagnostics.append(
                "Temporal counterexample reaches a non-goal state without guaranteed progress. "
                f"Last concrete state: {last}"
            )
            if "phase" in last:
                diagnostics.append(
                    f"Phase appears stuck at {last.get('phase')}; add an enabled transition for this phase."
                )
        if "stuttering" in lowered:
            diagnostics.append("Counterexample contains stuttering; enforce progress/fairness before goal.")
        if "states left on queue, 0" in lowered:
            diagnostics.append(
                "State graph may have dead-end non-goal states. Ensure at least one non-stuttering action is enabled."
            )
    if error_type in ("Reachability Failure", "Reachability Inconclusive"):
        if reachability and reachability.get("attempted"):
            diagnostics.append(
                "Reachability check: " + str(reachability.get("reason") or "no details")
            )
            if reachability.get("goal_reachable") is False:
                diagnostics.append("Goal is unreachable from Init under current Next relation.")
            elif reachability.get("goal_reachable") is None:
                diagnostics.append("Goal reachability is inconclusive; verify goal expression extraction.")
        else:
            diagnostics.append("Reachability check was not attempted; missing or invalid goal expression.")
    return diagnostics


def build_suggestions(error_type: Optional[str]) -> List[str]:
    if error_type == "Parse/Type Error":
        return [
            "Check TLA+ syntax and module structure.",
            "Ensure CONSTANTS and cfg assignments match usage.",
            "Ensure each action assigns every primed variable or marks it UNCHANGED.",
        ]
    if error_type == "Invariant Violation":
        return [
            "Inspect the counterexample trace and refine invariants or transitions.",
            "Add constraints to the Next action if needed.",
        ]
    if error_type == "Deadlock":
        return [
            "Check for missing enabled actions and allow stuttering where appropriate.",
            "Consider fairness if the model should always progress.",
        ]
    if error_type == "Semantic Mismatch":
        return [
            "Compare NL actions/constraints against the generated operators and guards.",
            "Rewrite transitions to model the general behavior, not a narrow or scripted subset.",
            "Feed semantic mismatch reasons into planning and regenerate with stricter constraints.",
        ]
    if error_type == "Temporal Property Violation":
        return [
            "Check whether fairness/environment assumptions needed by liveness are missing.",
            "Constrain Next with strategy/rank progress so non-progress cycles are excluded.",
        ]
    if error_type == "Reachability Failure":
        return [
            "Ensure there exists at least one legal action path from Init to Goal.",
            "Relax over-constrained guards and remove contradictory phase/step restrictions.",
            "Verify goal expression matches the intended target state.",
        ]
    if error_type == "Reachability Inconclusive":
        return [
            "Define an explicit goal operator (for example Goal == ...).",
            "Provide at least one temporal goal property (for example <>Goal) so reachability can be derived.",
        ]
    if error_type == "Quality Gate Failure":
        return [
            "Strengthen safety invariants to encode forbidden states, not permissive disjunctions.",
            "Avoid over-constraining control flow; preserve valid behaviors from the NL semantics.",
            "Check constant assignments in cfg to ensure symbolic constants are distinct concrete values.",
            "If TLC explored 0 states, relax Init/phase guards and ensure at least one action is enabled from Init.",
            "Avoid scripted witness-only Next relations (for example __PolicyStep* chains) unless explicitly requested.",
            "Keep state domains finite (avoid Int/Nat-based variable domains such as [Int \\X Int -> ...] without bounds).",
        ]
    if error_type == "State Space Explosion":
        return [
            "Reduce constant ranges or add symmetry constraints.",
            "Simplify the model or split the verification task.",
        ]
    if error_type == "Timeout":
        return [
            "Reduce constant ranges or add pruning constraints.",
            "Increase tlc_timeout if the model is expected to be large.",
        ]
    if error_type == "TLC_NOT_FOUND":
        return ["Install TLC or provide --tlc-cmd / --tla2tools-jar."]
    if error_type == "LLM Error":
        return [
            "Check LLM API/network stability and timeout settings.",
            "Bound retries/tokens to avoid long hangs (for example NONEMPTY_RETRIES and API_SEMANTIC_ATTEMPTS).",
            "Enable a fallback model for degraded runs.",
        ]
    return ["Review stdout/stderr and adjust the model accordingly."]


def is_rmi_failure(stdout: str, stderr: str) -> bool:
    def _as_text(value: Any) -> str:
        if value is None:
            return ""
        if isinstance(value, bytes):
            return value.decode("utf-8", errors="replace")
        return str(value)

    text = _as_text(stdout) + "\n" + _as_text(stderr)
    markers = [
        "java.rmi.server.exportexception",
        "listen failed on port",
        "java.net.socketexception: operation not permitted",
    ]
    lowered = text.lower()
    return any(m in lowered for m in markers)


def is_parse_phase_failure(stdout: str, stderr: str) -> bool:
    text = ((stdout or "") + "\n" + (stderr or "")).lower()
    markers = [
        "fatal errors while parsing tla+ spec",
        "could not parse module",
        "parsing or semantic analysis failed",
        "***parse error***",
    ]
    return any(marker in text for marker in markers)


def _env_int(name: str, default: int, lo: int, hi: int) -> int:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return max(lo, min(default, hi))
    try:
        val = int(raw.strip())
    except ValueError:
        val = default
    return max(lo, min(val, hi))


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
    return any(m in text for m in markers)


def _run_syntax_check(
    spec_text: str,
    module_name: str,
    check_dir: str,
    jar_path: Optional[str],
    tlc_cmd: Optional[str],
    timeout_s: int = 20,
) -> Dict[str, Any]:
    os.makedirs(check_dir, exist_ok=True)
    spec_path = os.path.join(check_dir, f"{module_name}.tla")
    write_text(spec_path, spec_text)

    # Prefer SANY parse/semantic check when jar is available.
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
            parse_ok = (completed.returncode == 0) and (not _sany_has_errors(stdout, stderr))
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
            return {
                "tool": "sany",
                "parse_ok": False,
                "exit_code": 124,
                "stdout": str(e.stdout or ""),
                "stderr": str(e.stderr or "") + "\nSANY timed out",
                "stdout_summary": summarize_text(e.stdout or ""),
                "stderr_summary": summarize_text((e.stderr or "") + "\nSANY timed out"),
                "cmd": cmd,
            }

    # Fallback: run TLC without cfg to at least catch parser errors.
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
    parse_ok = not is_parse_phase_failure(tlc_res.stdout or "", tlc_res.stderr or "")
    return {
        "tool": "tlc_fallback",
        "parse_ok": parse_ok,
        "exit_code": tlc_res.exit_code,
        "stdout": tlc_res.stdout or "",
        "stderr": tlc_res.stderr or "",
        "stdout_summary": summarize_text(tlc_res.stdout or ""),
        "stderr_summary": summarize_text(tlc_res.stderr or ""),
        "cmd": tlc_res.cmd,
    }


def _run_local_syntax_self_heal(
    spec_text: str,
    module_name: str,
    round_dir: str,
    jar_path: Optional[str],
    tlc_cmd: Optional[str],
    max_heal_passes: int,
    candidate_tag: str,
) -> Tuple[str, str, bool, List[Dict[str, Any]]]:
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


def _to_str_list(value: Any) -> List[str]:
    if isinstance(value, str):
        text = value.strip()
        return [text] if text else []
    if isinstance(value, dict):
        out: List[str] = []
        for key in value.keys():
            text = str(key).strip()
            if text:
                out.append(text)
        return out
    if isinstance(value, list):
        out: List[str] = []
        for item in value:
            text = str(item).strip()
            if text:
                out.append(text)
        return out
    return []


def _extract_operator_bodies(spec: str) -> Dict[str, str]:
    ops: Dict[str, str] = {}
    lines = spec.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i]
        m = re.match(r"\s*([A-Za-z_][A-Za-z0-9_]*)\s*(?:\([^)]*\))?\s*==\s*(.*)$", line)
        if not m:
            i += 1
            continue
        name = m.group(1)
        body_lines = [m.group(2)]
        i += 1
        while i < len(lines):
            nxt = lines[i]
            if re.match(r"\s*[A-Za-z_][A-Za-z0-9_]*\s*(?:\([^)]*\))?\s*==", nxt):
                break
            body_lines.append(nxt)
            i += 1
        ops[name] = "\n".join(body_lines).strip()
    return ops


def _extract_eventual_expr(body: str) -> Optional[str]:
    idx = body.find("<>")
    if idx < 0:
        return None
    tail = body[idx + 2 :].strip()
    if not tail:
        return None

    depth = 0
    chars: List[str] = []
    for ch in tail:
        if ch == "(":
            depth += 1
        elif ch == ")" and depth > 0:
            depth -= 1
        if ch == "\n" and depth == 0:
            break
        chars.append(ch)

    expr = "".join(chars).split("(*", 1)[0].strip()
    if expr == "":
        return None
    return expr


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
    # normalize formulas like <>[]Goal into state predicate Goal for reachability probing
    while text.startswith("[]"):
        text = text[2:].strip()
        if text.startswith("(") and text.endswith(")"):
            text = text[1:-1].strip()
    if any(tok in text for tok in ("<>", "[]", "WF_", "SF_")):
        return None
    return text or None


def _extract_leads_to_rhs(body: str) -> Optional[str]:
    text = (body or "").strip()
    if "~>" not in text and "-+->" not in text:
        return None
    for op in ("~>", "-+->"):
        if op in text:
            rhs = text.split(op, 1)[1].strip()
            while rhs.startswith("(") and rhs.endswith(")") and len(rhs) >= 2:
                rhs = rhs[1:-1].strip()
            return rhs or None
    return None


def _is_temporal_body(body: str) -> bool:
    return any(tok in body for tok in ("<>", "[]", "WF_", "SF_", "~>", "-+->"))


def _looks_temporal(body: str) -> bool:
    return _is_temporal_body(body or "")


def _contains_primed_symbol(body: str) -> bool:
    return re.search(r"\b[A-Za-z_][A-Za-z0-9_]*\s*'", body or "") is not None


def _enabled_check_names(
    properties_catalog: List[Dict[str, Any]],
    *,
    checks: set,
    class_name: Optional[str] = None,
) -> List[str]:
    names: List[str] = []
    for item in properties_catalog or []:
        if not isinstance(item, dict):
            continue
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


def _auto_liveness_properties(
    spec: str,
    properties: List[str],
    liveness_required: bool,
) -> tuple[str, List[str], Optional[str]]:
    if not liveness_required:
        return spec, properties, None

    props = [p for p in properties if p]
    if props:
        return spec, props, None

    ops = _extract_operator_bodies(spec)
    temporal_ops = [name for name, body in ops.items() if _is_temporal_body(body)]
    if temporal_ops:
        return spec, temporal_ops, "auto_from_temporal_operator"

    goal_like = []
    for name, body in ops.items():
        lowered = name.lower()
        if any(k in lowered for k in ("goal", "done", "complete", "success", "target", "finish")):
            if not _is_temporal_body(body):
                goal_like.append(name)

    if not goal_like:
        return spec, props, None

    auto_name = "__AgentEventuallyGoal"
    suffix = 1
    while auto_name in ops:
        auto_name = f"__AgentEventuallyGoal_{suffix}"
        suffix += 1
    auto_def = f"{auto_name} == <>({goal_like[0]})"
    return _append_before_module_end(spec, auto_def), [auto_name], "auto_from_goal_operator"


def extract_reachability_expression(spec: str, properties: List[str]) -> Optional[str]:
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
    expr = extract_reachability_expression(spec_text, properties)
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
            for key in ("expected_goal_operator",):
                text = str(verification_plan.get(key) or "").strip()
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
        for var in container_vars:
            digits = [int(x) for x in re.findall(r"\d+", var)]
            if any(n >= target for n in digits):
                feasible.append(var)
                continue
            body = ops.get("TypeInvariant", "")
            if re.search(rf"\b{re.escape(var)}\b\s*\\in\s*0\.\.\s*([A-Za-z_][A-Za-z0-9_]*|\d+)", body):
                bound = re.search(
                    rf"\b{re.escape(var)}\b\s*\\in\s*0\.\.\s*([A-Za-z_][A-Za-z0-9_]*|\d+)",
                    body,
                )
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
            candidate_expr = extract_reachability_expression(spec, [name]) or _to_state_predicate(body or "")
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


def _prepare_spec_for_cfg(
    spec_text: str,
    generation_source: str,
    check_properties: bool,
) -> Tuple[str, Optional[str]]:
    spec_for_cfg = spec_text
    spec_name_override = None
    if generation_source == "deterministic_witness_policy":
        spec_name_override = "Spec"
    elif check_properties:
        if re.search(r"^\s*CompleteSpec\s*==", spec_text, re.M):
            spec_name_override = "CompleteSpec"
        elif re.search(r"^\s*Spec\s*==", spec_text, re.M) and re.search(
            r"^\s*Fairness\s*==", spec_text, re.M
        ):
            spec_name_override = "CompleteSpec"
            if not re.search(r"^\s*CompleteSpec\s*==", spec_text, re.M):
                spec_for_cfg = _append_before_module_end(spec_text, "CompleteSpec == Spec /\\ Fairness")
        else:
            spec_name_override = "Spec"
    return spec_for_cfg, spec_name_override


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


def run_goal_reachability_check(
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
    spec_name_override: Optional[str],
    rmi_fallback: bool = True,
) -> Dict[str, Any]:
    raw_expr = extract_reachability_expression(spec, properties)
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
    if rmi_fallback and "-dfid" not in extra_args and is_rmi_failure(result.stdout, result.stderr):
        fallback_args = list(extra_args) + ["-dfid", "1"]
        result = run_tlc(
            module_name=module_name,
            round_dir=check_dir,
            tlc_timeout=reach_timeout,
            cfg_exists=True,
            tlc_cmd=tlc_cmd,
            jar_path=jar_path,
            deadlock=deadlock,
            extra_args=fallback_args,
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
        "trace_summary": summarize_trace(parsed.get("trace")),
        "delta_analysis": parsed.get("delta_analysis"),
        "stdout_summary": summarize_text(result.stdout or "", max_lines=20, max_chars=1200),
        "stderr_summary": summarize_text(result.stderr or "", max_lines=20, max_chars=1200),
        "path": os.path.relpath(check_dir, os.path.dirname(round_dir)),
    }


def run_verification_stage(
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
    extra_args: Optional[List[str]],
    spec_name_override: Optional[str],
    rmi_fallback: bool,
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
        stage_spec,
        constants,
        const_range,
        overrides,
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
    if rmi_fallback and "-dfid" not in (extra_args or []) and is_rmi_failure(result.stdout, result.stderr):
        fallback_args = list(extra_args or []) + ["-dfid", "1"]
        result = run_tlc(
            module_name=module_name,
            round_dir=stage_dir,
            tlc_timeout=tlc_timeout,
            cfg_exists=True,
            tlc_cmd=tlc_cmd,
            jar_path=jar_path,
            deadlock=deadlock,
            extra_args=fallback_args,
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
        "stats": parsed.get("stats") or {},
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
        "stats": stage_result.get("stats") or {},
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
        "goal_property": "__AgentEventuallyProgress",
        "spec_name": "__AgentProgressSpec",
    }


def run_negative_progress_test(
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
    rmi_fallback: bool,
) -> Dict[str, Any]:
    probe = _build_progress_probe_spec(spec_text)
    if not isinstance(probe, dict):
        return {
            "attempted": False,
            "passed": None,
            "reason": "could not build generic progress probe",
        }

    result = run_goal_reachability_check(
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
        rmi_fallback=rmi_fallback,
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


def choose_repair_strategy(
    error_type: Optional[str],
    same_spec_streak: int,
    reachability: Optional[Dict[str, Any]],
    diagnostics: Optional[List[str]] = None,
    allow_scripted_policy: bool = False,
) -> str:
    diagnostics = diagnostics or []
    phase_stuck = any("phase appears stuck" in str(d).lower() for d in diagnostics)
    vacuous_or_no_progress = any(
        ("vacuous pass" in str(d).lower()) or ("little or no transition progress" in str(d).lower())
        for d in diagnostics
    )

    if error_type == "Quality Gate Failure":
        if vacuous_or_no_progress:
            return "rewrite_from_scratch"
        # If quality-gate failures keep repeating on the same spec, escalate
        # instead of looping semantic rewrites with no material change.
        if same_spec_streak >= 1:
            return "rewrite_from_scratch"
        return "semantic_rewrite"
    if error_type == "Invariant Violation":
        if same_spec_streak >= 1:
            return "rewrite_from_scratch"
        return "semantic_rewrite"
    if error_type == "Parse/Type Error":
        if same_spec_streak >= 1:
            return "rewrite_from_scratch"
        return "semantic_rewrite"
    if error_type == "TLC Error":
        if same_spec_streak >= 1:
            return "rewrite_from_scratch"
        return "semantic_rewrite"
    if error_type == "Semantic Mismatch":
        if same_spec_streak >= 1:
            return "rewrite_from_scratch"
        return "semantic_rewrite"
    if error_type == "Reachability Failure":
        return "reachability_rewrite"
    if error_type == "Reachability Inconclusive":
        return "semantic_rewrite"
    if error_type == "Temporal Property Violation":
        reachable = None if not reachability else reachability.get("goal_reachable")
        if phase_stuck and reachable is True:
            if allow_scripted_policy:
                return "witness_policy_rewrite"
            return "progress_rewrite"
        if phase_stuck:
            return "progress_rewrite"
        if reachable is False:
            return "reachability_rewrite"
        if reachable is True:
            if allow_scripted_policy:
                return "witness_policy_rewrite"
            # In default mode we verify the general transition system, so avoid
            # witness-script synthesis unless explicitly requested.
            return "progress_rewrite"
        if same_spec_streak >= 1:
            return "progress_rewrite"
    if same_spec_streak >= 1:
        return "rewrite_from_scratch"
    return "standard"


def _infer_move_name(prev_vars: Dict[str, str], cur_vars: Dict[str, str]) -> str:
    def is_control_var(name: str) -> bool:
        lowered = name.lower()
        return any(
            token in lowered
            for token in ("phase", "step", "stage", "rank", "progress", "counter", "turn", "pc")
        )

    changed = [k for k in sorted(prev_vars.keys()) if prev_vars.get(k) != cur_vars.get(k)]
    if not changed:
        return "stutter"
    farmer_like = [k for k in changed if "farmer" in k.lower()]
    cargo = [k for k in changed if k not in farmer_like and not is_control_var(k)]
    if farmer_like and cargo:
        return f"{farmer_like[0]}_with_{cargo[0]}"
    if farmer_like:
        return f"{farmer_like[0]}_alone"
    control_only = [k for k in changed if is_control_var(k)]
    if control_only and len(control_only) == len(changed):
        return "changed_phase"
    return "changed_" + "_".join(changed)


def build_strategy_hint_from_reachability(reachability: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if not reachability or reachability.get("goal_reachable") is not True:
        return None
    trace = reachability.get("trace") or {}
    states = trace.get("states") if isinstance(trace, dict) else None
    if not isinstance(states, list) or len(states) < 2:
        return None

    concrete = [s.get("vars") for s in states if isinstance(s.get("vars"), dict) and s.get("vars")]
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


def build_properties_catalog(
    structured: Dict[str, Any],
    invariants: List[str],
    properties: List[str],
    check_properties: bool,
    deadlock_check: bool,
    liveness_semantics: str = "universal",
) -> List[Dict[str, Any]]:
    invariants = sanitize_check_names(invariants) or [str(item).strip() for item in invariants if str(item).strip()]
    properties = sanitize_check_names(properties) or [str(item).strip() for item in properties if str(item).strip()]

    safety_sources = _to_str_list(structured.get("safety"))
    liveness_sources = _to_str_list(structured.get("liveness"))
    summary = str(structured.get("summary") or "").strip()

    catalog: List[Dict[str, Any]] = []
    seen = set()

    for name in invariants:
        key = ("invariant", name)
        if key in seen:
            continue
        seen.add(key)
        lowered = name.lower()
        safety_like = any(
            tok in lowered
            for tok in (
                "safe",
                "safety",
                "bound",
                "constraint",
                "valid",
                "no",
                "mutex",
            )
        )
        cls = "Type" if ("type" in lowered and not safety_like) else "Safety"
        source = safety_sources[0] if safety_sources and cls == "Safety" else summary
        catalog.append(
            {
                "id": f"invariant:{name}",
                "name": name,
                "class": cls,
                "check": "INVARIANT",
                "enabled": True,
                "priority": "high" if cls == "Safety" else "medium",
                "source": source,
                "assumption_refs": [],
            }
        )

    has_enabled_safety_invariant = any(
        item.get("class") == "Safety" and item.get("check") == "INVARIANT" and item.get("enabled")
        for item in catalog
    )
    if safety_sources and not has_enabled_safety_invariant and invariants:
        fallback_name = invariants[0]
        catalog.append(
            {
                "id": f"invariant_safety_fallback:{fallback_name}",
                "name": fallback_name,
                "class": "Safety",
                "check": "INVARIANT",
                "enabled": True,
                "priority": "high",
                "source": safety_sources[0],
                "assumption_refs": [],
            }
        )

    for name in properties:
        key = ("property", name)
        if key in seen:
            continue
        seen.add(key)
        source = liveness_sources[0] if liveness_sources else summary
        prop_check = "PROPERTY" if liveness_semantics == "universal" else "REACHABILITY"
        catalog.append(
            {
                "id": f"property:{name}",
                "name": name,
                "class": "Liveness",
                "check": prop_check,
                "enabled": check_properties,
                "priority": "high" if check_properties else "low",
                "source": source,
                "assumption_refs": [],
            }
        )

    if deadlock_check:
        catalog.append(
            {
                "id": "deadlock:freedom",
                "name": "DeadlockFreedom",
                "class": "Safety",
                "check": "TLC_DEADLOCK",
                "enabled": True,
                "priority": "high",
                "source": summary,
                "assumption_refs": [],
            }
        )
    return catalog


def _infer_action_names_from_spec(spec_text: str) -> List[str]:
    if not spec_text:
        return []
    m = re.search(
        r"^\s*Next\s*==\s*(.*?)(?=^\s*[A-Za-z_][A-Za-z0-9_]*\s*==|\Z)",
        spec_text,
        flags=re.M | re.S,
    )
    if not m:
        return []
    body = m.group(1)
    names: List[str] = []
    seen = set()
    for token in re.findall(r"\b[A-Za-z_][A-Za-z0-9_]*\b", body):
        if token in {"Next", "UNCHANGED", "IF", "THEN", "ELSE", "TRUE", "FALSE"}:
            continue
        if token in seen:
            continue
        seen.add(token)
        names.append(token)
    return names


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
        m = re.match(r"^\s*([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.+?)\s*$", line)
        if m:
            assigns[m.group(1)] = m.group(2)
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
        name = line.split("\\*", 1)[0].strip()
        if ident.match(name):
            out[section].append(name)
    return out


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
    for m in re.finditer(r"exactly\s+([a-z]+|-?\d+)\b", lowered):
        value = _parse_number_token(m.group(1))
        if value is not None:
            exact_hits.add(value)
    for m in re.finditer(r"(?:target|goal)\w*\s*(?:amount)?\s*(?:is|=)?\s*([a-z]+|-?\d+)\b", lowered):
        value = _parse_number_token(m.group(1))
        if value is not None:
            goal_hits.add(value)
    # Capture liveness forms like jug5 = 4 or jug3 = 4.
    for m in re.finditer(r"=\s*(-?\d+)\b", lowered):
        fallback_hits.add(int(m.group(1)))

    if exact_hits:
        return sorted(exact_hits)
    if goal_hits:
        return sorted(goal_hits)
    return sorted(fallback_hits)


def _infer_requirement_constant_overrides(
    spec_text: str,
    structured: Optional[Dict[str, Any]],
    explicit_overrides: Dict[str, str],
    round_constants: Dict[str, str],
) -> Dict[str, str]:
    """Infer safe numeric overrides from requirement text for target/goal and progress-bound constants."""
    expected = _extract_expected_target_numbers(structured)
    inferred: Dict[str, str] = {}
    const_names = extract_constants_from_spec(spec_text)

    # 1) target/goal constants
    if len(expected) == 1:
        target_value = str(expected[0])
        for const_name in const_names:
            if not re.search(r"(target|goal)", const_name, re.I):
                continue
            if const_name in explicit_overrides:
                continue
            current = str((round_constants or {}).get(const_name, "")).strip()
            if re.fullmatch(r"-?\d+", current) and current == target_value:
                continue
            inferred[const_name] = target_value

    # 2) progress bound constants (avoid tiny default ranges causing artificial unreachable goals)
    progress_bound_names = [
        name
        for name in const_names
        if re.search(r"(max.?steps?|step.?bound|horizon|max.?moves?|move.?limit|max.?turns?|max.?rounds?|depth.?bound)", name, re.I)
    ]
    if progress_bound_names:
        # Conservative default for bounded search/planning models.
        bound_value = 8
        if expected:
            # If requirement text contains small numeric targets, give a little room for progression.
            bound_value = max(bound_value, min(50, max(expected) + 4))
        for const_name in progress_bound_names:
            if const_name in explicit_overrides:
                continue
            current = str((round_constants or {}).get(const_name, "")).strip()
            if re.fullmatch(r"-?\d+", current):
                try:
                    if int(current) >= bound_value:
                        continue
                except ValueError:
                    pass
            inferred[const_name] = str(bound_value)

    # 3) capacity-like constants with embedded numbers (for example Max5, Cap3)
    for const_name in const_names:
        if const_name in explicit_overrides:
            continue
        if const_name in inferred:
            continue
        if not re.search(r"(max|cap|capacity|limit|size)", const_name, re.I):
            continue
        m_num = re.search(r"(\d+)", const_name)
        if not m_num:
            continue
        embedded = int(m_num.group(1))
        if embedded <= 0:
            continue
        current = str((round_constants or {}).get(const_name, "")).strip()
        if re.fullmatch(r"-?\d+", current):
            try:
                if int(current) == embedded:
                    continue
            except ValueError:
                pass
        inferred[const_name] = str(embedded)

    return inferred


def _extract_operator_body(spec: str, op_name: str) -> str:
    ops = _extract_operator_bodies(spec)
    return ops.get(op_name, "")


def _normalize_token(text: str) -> str:
    return re.sub(r"[^a-z0-9_]", "", (text or "").lower())


def _resolve_var_token(token: str, variables: List[str]) -> Optional[str]:
    t = _normalize_token(token)
    if not t:
        return None
    exact = [v for v in variables if _normalize_token(v) == t]
    if exact:
        return exact[0]
    starts = [v for v in variables if _normalize_token(v).startswith(t) or t.startswith(_normalize_token(v))]
    if starts:
        starts.sort(key=lambda v: len(v))
        return starts[0]
    return None


def _with_action_guard_issues(spec_text: str) -> List[Dict[str, str]]:
    issues: List[Dict[str, str]] = []
    ops = _extract_operator_bodies(spec_text)
    variables = extract_variables_from_spec(spec_text)
    if not variables:
        return issues

    for op_name, body in ops.items():
        m = re.match(r"^([A-Za-z_][A-Za-z0-9_]*)With([A-Za-z_][A-Za-z0-9_]*)$", op_name)
        if not m:
            continue
        actor_raw, item_raw = m.group(1), m.group(2)
        actor = _resolve_var_token(actor_raw, variables)
        item = _resolve_var_token(item_raw, variables)
        if not actor or not item or actor == item:
            continue
        guard1 = re.search(rf"\b{re.escape(actor)}\b\s*=\s*\b{re.escape(item)}\b", body)
        guard2 = re.search(rf"\b{re.escape(item)}\b\s*=\s*\b{re.escape(actor)}\b", body)
        if not guard1 and not guard2:
            issues.append(
                {
                    "id": "with_action_missing_colocation_guard",
                    "message": (
                        f"Action {op_name} appears to carry {item} but lacks precondition "
                        f"{actor} = {item} in current state."
                    ),
                }
            )
    return issues


def _extract_parameterized_operator_names(spec_text: str) -> set:
    names = set()
    for line in (spec_text or "").splitlines():
        m = re.match(r"^\s*([A-Za-z_][A-Za-z0-9_]*)\s*\(([^)]*)\)\s*==", line)
        if not m:
            continue
        if m.group(2).strip():
            names.add(m.group(1))
    return names


def _extract_goal_like_operator_names(spec_text: str, properties_catalog: List[Dict[str, Any]]) -> List[str]:
    ops = _extract_operator_bodies(spec_text)
    parameterized = _extract_parameterized_operator_names(spec_text)
    ident = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
    out: List[str] = []
    seen = set()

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


def _vacuous_goal_in_init_issues(spec_text: str, properties_catalog: List[Dict[str, Any]]) -> List[Dict[str, str]]:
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
    structured: Optional[Dict[str, Any]],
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
    liveness_text = " ".join(_to_str_list((structured or {}).get("liveness")))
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
    out = re.sub(r'\"(?:\\.|[^\"\\])*\"', " ", out)
    out_lines: List[str] = []
    for line in out.splitlines():
        if "\\*" in line:
            line = line.split("\\*", 1)[0]
        out_lines.append(line)
    return "\n".join(out_lines)


def _extract_declared_operator_names(spec_text: str) -> set:
    names = set()
    for m in re.finditer(
        r"(?m)^\s*([A-Za-z_][A-Za-z0-9_]*)\s*(?:\([^)]*\)|\[[^\]]+\])?\s*==",
        spec_text or "",
    ):
        names.add(m.group(1))
    return names


def _undefined_identifier_issues(spec_text: str) -> List[Dict[str, str]]:
    issues: List[Dict[str, str]] = []
    if not spec_text:
        return issues

    clean = _strip_tla_strings_and_comments(spec_text)
    if not clean:
        return issues

    decl_constants = set(extract_constants_from_spec(spec_text))
    decl_variables = set(extract_variables_from_spec(spec_text))
    decl_operators = _extract_declared_operator_names(spec_text)
    declared = decl_constants | decl_variables | decl_operators
    for m in re.finditer(
        r"\bLET\s+([A-Za-z_][A-Za-z0-9_]*)\s*(?:\[[^\]]+\]|\([^)]*\))?\s*==",
        clean,
    ):
        declared.add(m.group(1))
    for m in re.finditer(r"\\[AE]\s+([^:]+):", clean):
        for name in re.findall(r"\b[A-Za-z_][A-Za-z0-9_]*\b", m.group(1)):
            declared.add(name)

    builtin_or_keyword = {
        "TRUE",
        "FALSE",
        "BOOLEAN",
        "Nat",
        "Int",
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

    # Ignore declaration/header lines to avoid false positives.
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
        # Fairness operator spellings like WF_grid / SF_vars are syntactic forms,
        # not standalone declared identifiers.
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
    if not spec_text:
        return issues

    clean = _strip_tla_strings_and_comments(spec_text)
    if not clean:
        return issues

    vars_list = extract_variables_from_spec(spec_text)
    flagged: List[str] = []
    for var in vars_list:
        # Unbounded numeric type declaration.
        in_unbounded_nat = re.search(
            rf"\b{re.escape(var)}\b\s*\\in\s*(?:Nat|Int|Naturals|Integers)\b",
            clean,
        ) is not None
        if not in_unbounded_nat:
            continue

        # Variable evolves with arithmetic updates.
        has_arith_update = re.search(
            rf"\b{re.escape(var)}'\s*=\s*{re.escape(var)}\s*[+\-]",
            clean,
        ) is not None
        if not has_arith_update:
            continue

        # If there is an explicit finite bound guard/type, do not flag.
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
    if not spec_text:
        return issues

    clean = _strip_tla_strings_and_comments(spec_text)
    if not clean:
        return issues

    ops = _extract_operator_bodies(spec_text)
    vars_list = extract_variables_from_spec(spec_text)

    infinite_atoms = {"Int", "Nat", "Integers", "Naturals"}
    infinite_aliases = set()
    for name, body in ops.items():
        body_text = body.strip()
        if any(re.search(rf"\b{atom}\b", body_text) for atom in infinite_atoms):
            infinite_aliases.add(name)

    flagged: List[str] = []
    for var in vars_list:
        var_flagged = False
        # Function set domain: var \in [Domain -> Range]
        for m in re.finditer(rf"\b{re.escape(var)}\b\s*\\in\s*\[\s*([^\]\n]+?)\s*->", clean):
            domain_expr = m.group(1).strip()
            if any(re.search(rf"\b{atom}\b", domain_expr) for atom in infinite_atoms):
                var_flagged = True
                break
            if any(re.search(rf"\b{re.escape(alias)}\b", domain_expr) for alias in infinite_aliases):
                var_flagged = True
                break
        if var_flagged:
            flagged.append(var)
            continue

        # Sequence domain: var \in Seq(S)
        for m in re.finditer(rf"\b{re.escape(var)}\b\s*\\in\s*Seq\(([^)]+)\)", clean):
            elem_expr = m.group(1).strip()
            if any(re.search(rf"\b{atom}\b", elem_expr) for atom in infinite_atoms):
                var_flagged = True
                break
            if any(re.search(rf"\b{re.escape(alias)}\b", elem_expr) for alias in infinite_aliases):
                var_flagged = True
                break
        if var_flagged:
            flagged.append(var)
            continue

        # Direct alias membership: var \in Coords
        m_alias = re.search(rf"\b{re.escape(var)}\b\s*\\in\s*([A-Za-z_][A-Za-z0-9_]*)\b", clean)
        if m_alias:
            alias = m_alias.group(1)
            if alias in infinite_aliases:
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


def evaluate_quality_gate(
    spec_text: str,
    cfg_text: Optional[str],
    properties_catalog: List[Dict[str, Any]],
    stats: Dict[str, Any],
    structured: Optional[Dict[str, Any]] = None,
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
        if item.get("enabled") and item.get("check") in {"INVARIANT", "PROPERTY"} and not ident.match(str(item.get("name") or "").strip())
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

    missing_cfg_invs = sorted([name for name in enabled_safety_invariants if ident.match(name) and name not in cfg_invariants])
    if missing_cfg_invs:
        issues.append(
            {
                "id": "enabled_invariant_not_emitted_in_cfg",
                "message": "Enabled invariants were dropped from cfg: " + ", ".join(missing_cfg_invs[:5]),
            }
        )
    missing_cfg_props = sorted([name for name in enabled_temporal_properties if ident.match(name) and name not in cfg_properties])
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
                            f"CFG sets {const_name} = {value_int}, but requirement text suggests target values "
                            f"{expected_targets}."
                        ),
                    }
                )

    has_liveness = any(
        item.get("class") == "Liveness"
        and item.get("check") in {"PROPERTY", "REACHABILITY"}
        and item.get("enabled")
        for item in properties_catalog
    )
    distinct_states = stats.get("distinct_states")
    states_generated = stats.get("states_generated")
    search_depth = stats.get("search_depth")
    if isinstance(distinct_states, int) and distinct_states == 0:
        issues.append(
            {
                "id": "no_initial_or_reachable_states",
                "message": "TLC found zero distinct states. Init/guards are over-constrained or inconsistent.",
            }
        )
    if isinstance(states_generated, int) and states_generated == 0 and not isinstance(distinct_states, int):
        issues.append(
            {
                "id": "no_initial_or_reachable_states",
                "message": "TLC generated zero states. Init/guards are over-constrained or inconsistent.",
            }
        )
    if has_liveness and isinstance(distinct_states, int) and distinct_states <= 3:
        issues.append(
            {
                "id": "tiny_state_space_with_liveness",
                "message": (
                    f"Liveness passed with only {distinct_states} distinct states. "
                    "Model may be over-constrained or degenerate."
                ),
            }
        )
    if (
        has_liveness
        and isinstance(search_depth, int)
        and search_depth <= 1
        and isinstance(distinct_states, int)
        and distinct_states >= 2
    ):
        issues.append(
            {
                "id": "shallow_state_graph_with_liveness",
                "message": (
                    f"Liveness-related checks completed with search depth {search_depth} and "
                    f"{distinct_states} distinct states. This suggests little or no transition progress."
                ),
            }
        )

    for item in properties_catalog:
        if item.get("check") != "INVARIANT":
            continue
        if item.get("class") != "Safety":
            continue
        name = str(item.get("name") or "")
        body = _extract_operator_body(spec_text, name)
        if not body:
            continue
        disj = body.count("\\/")
        conj = body.count("/\\")
        neg = body.count("~")
        has_quant = ("\\A" in body) or ("\\E" in body)
        has_impl = "=>" in body
        # Heuristic: only flag obviously weak propositional safety shapes.
        # Quantified/implicational constraints often contain disjunctions legitimately.
        if disj >= 2 and conj <= 1 and neg == 0 and not has_quant and not has_impl:
            issues.append(
                {
                    "id": "weak_safety_invariant_shape",
                    "message": (
                        f"Safety invariant {name} looks permissive (mostly disjunctions without negated bad-state clauses)."
                    ),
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
    scripted_step_actions = _detect_scripted_step_action_policy(spec_text or "")
    if scripted_step_actions:
        issues.append(
            {
                "id": "scripted_step_action_policy",
                "message": (
                    "Spec appears to encode a fixed witness script via step-indexed actions "
                    "(for example Action0..ActionN with step/step' guards). "
                    "This proves one path rather than validating the general transition relation."
                ),
            }
        )

    safety_reqs = _to_str_list((structured or {}).get("safety"))
    liveness_reqs = _to_str_list((structured or {}).get("liveness"))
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


def evaluate_reachability_quality_gate(reachability: Optional[Dict[str, Any]]) -> List[Dict[str, str]]:
    """
    Flag vacuous reachability wins such as immediate goal satisfaction in Init.
    """
    if not isinstance(reachability, dict):
        return []
    if not reachability.get("attempted"):
        return []
    if reachability.get("goal_reachable") is not True:
        return []

    stdout_summary = str(reachability.get("stdout_summary") or "").lower()
    reason = str(reachability.get("reason") or "").lower()
    # Only treat as vacuous if TLC explicitly reports violation in the initial state.
    # Avoid matching generic lines like "Finished computing initial states".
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


def semantic_check_to_quality_issues(semantic_check: Optional[Dict[str, Any]]) -> List[Dict[str, str]]:
    if not isinstance(semantic_check, dict):
        return []
    if semantic_check.get("is_match") is True:
        return []

    issues: List[Dict[str, str]] = []
    mismatches = semantic_check.get("mismatches")
    if isinstance(mismatches, list):
        for idx, item in enumerate(mismatches, start=1):
            if not isinstance(item, dict):
                message = str(item).strip()
                if not message:
                    continue
                issues.append(
                    {
                        "id": f"semantic_nl_mismatch_{idx}",
                        "message": message,
                    }
                )
                continue
            message = str(item.get("message") or "").strip()
            if not message:
                continue
            mismatch_id = str(item.get("id") or "").strip()
            issue_id = f"semantic_nl_mismatch_{mismatch_id}" if mismatch_id else f"semantic_nl_mismatch_{idx}"
            evidence = str(item.get("evidence") or "").strip()
            if evidence:
                message = f"{message} Evidence: {evidence}"
            issues.append({"id": issue_id, "message": message})

    if not issues:
        summary = str(semantic_check.get("summary") or "").strip()
        if summary:
            issues.append(
                {
                    "id": "semantic_nl_mismatch",
                    "message": summary,
                }
            )
    return issues


def should_block_pre_tlc(issues: List[Dict[str, str]]) -> bool:
    if not issues:
        return False
    if _compat_20260324_enabled():
        blocking_ids = {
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
        # Any semantic issue detectable before model checking should block TLC execution.
        blocking_ids = {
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
    for item in issues:
        if item.get("id") in blocking_ids:
            return True
    return False


def _detect_scripted_step_action_policy(spec_text: str) -> bool:
    if not spec_text:
        return False
    if "step" not in spec_text.lower():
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
        if not body:
            continue
        has_step_guard = re.search(r"\bstep\s*=\s*\d+\b", body) is not None
        has_step_update = re.search(r"\bstep'\s*=\s*\d+\b", body) is not None
        if has_step_guard and has_step_update:
            scripted_count += 1

    # High-confidence scripted policy pattern.
    return scripted_count >= max(3, len(action_names) - 1)


def build_requirement_risks(
    structured: Dict[str, Any],
    assumptions: List[str],
    properties_catalog: List[Dict[str, Any]],
    check_properties: bool,
    spec_text: str = "",
    liveness_semantics: str = "universal",
) -> List[Dict[str, Any]]:
    risks: List[Dict[str, Any]] = []
    safety = _to_str_list(structured.get("safety"))
    liveness = _to_str_list(structured.get("liveness"))
    actions = _to_str_list(structured.get("actions"))
    constraints = _to_str_list(structured.get("constraints"))
    inferred_actions = _infer_action_names_from_spec(spec_text)
    has_safety_invariant = any(
        item.get("class") == "Safety" and item.get("check") == "INVARIANT"
        for item in properties_catalog
    )
    constraints_imply_safety = any(
        any(tok in c.lower() for tok in ("safety", "cannot", "never", "forbidden", "without"))
        for c in constraints
    )

    if not safety and not has_safety_invariant and not constraints_imply_safety:
        risks.append(
            {
                "id": "risk_missing_safety",
                "level": "high",
                "category": "Requirement issue",
                "message": "No explicit safety requirement extracted from NL.",
                "suggested_action": "Add at least one bad-state prohibition in NL or assumptions.",
            }
        )
    if not actions and not inferred_actions:
        risks.append(
            {
                "id": "risk_missing_actions",
                "level": "medium",
                "category": "Requirement issue",
                "message": "No clear action semantics extracted from NL.",
                "suggested_action": "Clarify allowed transitions and environment actions.",
            }
        )

    target_check = "PROPERTY" if liveness_semantics == "universal" else "REACHABILITY"
    has_liveness_property = any(
        item.get("class") == "Liveness" and item.get("check") == target_check
        for item in properties_catalog
    )
    if check_properties and not has_liveness_property:
        risks.append(
            {
                "id": "risk_missing_liveness_property",
                "level": "high",
                "category": "Modeling/Assumption mismatch",
                "message": "Goal checking is enabled but no liveness/reachability target was produced.",
                "suggested_action": "Add explicit goal target (for example <>GoalState or GoalState).",
            }
        )
    if check_properties and liveness and liveness_semantics == "reachability":
        risks.append(
            {
                "id": "risk_liveness_reachability_only",
                "level": "medium",
                "category": "Verification scope",
                "message": "Liveness goals are checked as reachability only, not universal temporal guarantee.",
                "suggested_action": "Use --liveness-semantics universal when full liveness correctness is required.",
            }
        )

    assumptions_text = " ".join(_to_str_list(assumptions)).lower()
    spec_lower = (spec_text or "").lower()
    has_fairness_hint = any(tok in assumptions_text for tok in ("fair", "scheduler", "eventually reliable", "wf_", "sf_"))
    if not has_fairness_hint and any(tok in spec_lower for tok in ("wf_", "sf_")):
        has_fairness_hint = True
    if liveness_semantics == "universal" and check_properties and (liveness or has_liveness_property):
        if not has_fairness_hint:
            risks.append(
                {
                    "id": "risk_liveness_missing_fairness_precondition",
                    "level": "medium",
                    "category": "Requirement issue",
                    "message": "Liveness claim lacks explicit fairness/reliability preconditions.",
                    "suggested_action": "Add fairness or environment assumptions to make liveness meaningful.",
                }
            )

    for idx, assumption in enumerate(_to_str_list(assumptions)[:5], 1):
        risks.append(
            {
                "id": f"risk_assumption_{idx}",
                "level": "low",
                "category": "Modeling/Assumption mismatch",
                "message": f"Model relies on assumption: {assumption}",
                "suggested_action": "Confirm this assumption against source requirements.",
            }
        )
    return risks


def classify_failure_attribution(
    error_type: Optional[str],
    stdout_summary: str,
    stderr_summary: str,
    liveness_required: bool,
    quality_issues: Optional[List[Dict[str, str]]] = None,
) -> Dict[str, Any]:
    text = (stdout_summary or "") + "\n" + (stderr_summary or "")
    lowered = text.lower()

    if "specified as unchanged" in lowered and "was changed" in lowered:
        return {
            "category": "Spec bug",
            "confidence": 0.95,
            "reason": "The spec contains contradictory transition constraints (changed and UNCHANGED).",
            "evidence": "TLC reported a variable changed while marked UNCHANGED",
        }

    if "identifier" in lowered and ("undefined" in lowered or "not an operator" in lowered):
        return {
            "category": "Spec bug",
            "confidence": 0.95,
            "reason": "An action leaves primed variables unconstrained or references undefined symbols.",
            "evidence": "undefined identifier/operator in TLC evaluation",
        }

    if quality_issues and error_type in ("Temporal Property Violation", "Invariant Violation", "TLC Error", "Unknown Error"):
        if any(item.get("id") == "no_initial_or_reachable_states" for item in quality_issues):
            return {
                "category": "Spec bug",
                "confidence": 0.9,
                "reason": "Model has no reachable states due inconsistent Init or transition guards.",
                "evidence": "zero reachable states in TLC stats",
            }
        if any(item.get("id") == "scripted_witness_policy" for item in quality_issues):
            return {
                "category": "Modeling/Assumption mismatch",
                "confidence": 0.9,
                "reason": "Verification target was reduced to a fixed witness trace instead of general system behavior.",
                "evidence": "scripted_witness_policy quality issue",
            }
        if any(item.get("id") == "scripted_step_action_policy" for item in quality_issues):
            return {
                "category": "Modeling/Assumption mismatch",
                "confidence": 0.9,
                "reason": "Verification target was reduced to step-indexed scripted actions instead of general system behavior.",
                "evidence": "scripted_step_action_policy quality issue",
            }
        return {
            "category": "Spec bug",
            "confidence": 0.85,
            "reason": "Semantic quality issues indicate model/action constraints are inconsistent with intended behavior.",
            "evidence": "; ".join(item.get("id", "quality_issue") for item in quality_issues),
        }

    if error_type in ("Parse/Type Error", "TLC_NOT_FOUND"):
        return {
            "category": "Spec bug",
            "confidence": 0.95,
            "reason": "TLC failed before model checking due to syntax/type/tooling issues.",
            "evidence": "parse/type/tool-resolution error",
        }
    if "configfileexception" in lowered or ("configuration file" in lowered and "file not found" in lowered):
        return {
            "category": "Spec bug",
            "confidence": 0.95,
            "reason": "TLC could not load or match the generated cfg/spec artifacts.",
            "evidence": "configuration file exception",
        }
    if re.search(r"attempted to (?:check equality|compute the number of elements|apply|compare|evaluate)", lowered):
        return {
            "category": "Spec bug",
            "confidence": 0.9,
            "reason": "TLC failed while evaluating expressions because the model mixes incompatible value types or domains.",
            "evidence": "runtime expression/type evaluation error",
        }
    if error_type == "LLM Error":
        return {
            "category": "Environment/Infrastructure",
            "confidence": 0.9,
            "reason": "LLM API request failed before spec generation/repair completed.",
            "evidence": "LLM request timeout/network/API failure",
        }
    if error_type == "TLC Error":
        return {
            "category": "Spec bug",
            "confidence": 0.85,
            "reason": "TLC threw an unexpected exception during model evaluation; this usually indicates malformed expressions, cfg/spec mismatch, or runtime type/domain errors.",
            "evidence": "tlc unexpected exception",
        }
    if error_type == "Invariant Violation":
        return {
            "category": "Spec bug",
            "confidence": 0.8,
            "reason": "A bad state is reachable under current transition guards.",
            "evidence": "invariant counterexample",
        }
    if error_type == "Temporal Property Violation":
        if "states left on queue, 0" in lowered and "stuttering" in lowered:
            return {
                "category": "Spec bug",
                "confidence": 0.85,
                "reason": "Temporal failure is caused by dead-end or self-loop behaviors before the goal.",
                "evidence": "stuttering counterexample with exhausted queue",
            }
        if "stuttering" in lowered:
            return {
                "category": "Modeling/Assumption mismatch",
                "confidence": 0.9,
                "reason": "Liveness fails due to non-progress behavior; fairness/strategy is insufficient.",
                "evidence": "counterexample contains stuttering behavior",
            }
        return {
            "category": "Modeling/Assumption mismatch",
            "confidence": 0.75,
            "reason": "Liveness target is not guaranteed by current model assumptions.",
            "evidence": "temporal property violation",
        }
    if error_type == "Reachability Failure":
        return {
            "category": "Spec bug",
            "confidence": 0.8,
            "reason": "Goal state is unreachable from Init under current transitions.",
            "evidence": "reachability check returned goal_reachable=false",
        }
    if error_type == "Reachability Inconclusive":
        return {
            "category": "Requirement issue",
            "confidence": 0.7,
            "reason": "Goal target could not be extracted or reachability evaluation failed.",
            "evidence": "reachability check inconclusive",
        }
    if error_type in ("State Space Explosion", "Timeout"):
        return {
            "category": "Modeling/Assumption mismatch",
            "confidence": 0.9,
            "reason": "Model bounds/abstraction are not tractable for current checker settings.",
            "evidence": "resource/time failure during state exploration",
        }
    if error_type == "Quality Gate Failure":
        return {
            "category": "Spec bug",
            "confidence": 0.8,
            "reason": "Model passes TLC mechanically but fails semantic quality checks.",
            "evidence": "quality-gate diagnostics",
        }
    if error_type == "Semantic Mismatch":
        return {
            "category": "Modeling/Assumption mismatch",
            "confidence": 0.9,
            "reason": "Post-verification semantic review found mismatch between the spec and NL intent.",
            "evidence": "semantic alignment diagnostics",
        }
    if error_type == "Deadlock":
        return {
            "category": "Spec bug",
            "confidence": 0.75,
            "reason": "Transition relation allows dead-end states unexpectedly.",
            "evidence": "deadlock reached",
        }

    if liveness_required and ("contradiction" in lowered or "inconsistent" in lowered):
        return {
            "category": "Requirement issue",
            "confidence": 0.6,
            "reason": "Failure text indicates inconsistent requirement assumptions.",
            "evidence": "inconsistency markers in TLC/repair context",
        }

    return {
        "category": "Modeling/Assumption mismatch",
        "confidence": 0.5,
        "reason": "Failure type is inconclusive; model assumptions and spec should be reviewed together.",
        "evidence": "unknown error",
    }


def _merge_structured_requirements(
    current: Optional[Dict[str, Any]],
    update: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    base = dict(current or {})
    patch = dict(update or {})
    if not base:
        return patch
    if not patch:
        return base

    merged = dict(base)
    for key, value in patch.items():
        if key in {"state_vars", "actions"} and isinstance(value, dict):
            prev = merged.get(key)
            if isinstance(prev, dict):
                nxt = dict(prev)
                nxt.update(value)
                merged[key] = nxt
                continue
        if key in {"safety", "liveness", "constraints"} and isinstance(value, list):
            prev = merged.get(key)
            if isinstance(prev, list):
                seen = set()
                out: List[Any] = []
                for item in prev + value:
                    text = str(item)
                    if text in seen:
                        continue
                    seen.add(text)
                    out.append(item)
                merged[key] = out
                continue
        if value not in (None, "", [], {}):
            merged[key] = value
    return merged


def build_repair_plan(
    round_idx: int,
    error_type: Optional[str],
    repair_strategy: str,
    diagnostics: Optional[List[str]] = None,
    quality_issues: Optional[List[Dict[str, str]]] = None,
    reachability: Optional[Dict[str, Any]] = None,
    strategy_hint: Optional[Dict[str, Any]] = None,
    delta_analysis: Optional[Dict[str, Any]] = None,
    verification_stages: Optional[List[Dict[str, Any]]] = None,
    negative_test: Optional[Dict[str, Any]] = None,
    failed_stage: Optional[str] = None,
    same_spec_streak: int = 0,
    failure_attribution: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    diagnostics = diagnostics or []
    quality_issues = quality_issues or []
    must_fix: List[str] = []
    for msg in diagnostics[:8]:
        text = str(msg).strip()
        if text:
            must_fix.append(text)
    for issue in quality_issues[:8]:
        text = str(issue.get("message") or "").strip()
        if text:
            must_fix.append("Quality gate: " + text)
    if same_spec_streak > 0:
        must_fix.append(
            f"Spec has repeated with no material change for {same_spec_streak} failed round(s); perform structural rewrite."
        )
    if isinstance(delta_analysis, dict) and delta_analysis.get("explanation"):
        must_fix.append("Trace delta: " + str(delta_analysis.get("explanation")))
        violated = str(delta_analysis.get("violated_check") or "").strip()
        action_hint = str(delta_analysis.get("action_hint") or "").strip()
        if violated:
            must_fix.append(
                f"Do not add a bare {violated}' reference inside actions. Encode the post-state safety condition directly in the failing action."
            )
        if action_hint:
            must_fix.append(f"Repair the failing action first: {action_hint}")
        must_fix.append(
            "Generalize the fix to the whole failing action class; do not patch only the single counterexample valuation."
        )
        if violated and re.search(r"(safe|invariant|no[a-z])", violated, flags=re.I):
            must_fix.append(
                "For move/carry/transport-style actions, enforce the post-state safety predicate across the whole failing action family."
            )
    if failed_stage:
        must_fix.append(f"Failed verification stage: {failed_stage}")

    must_not_do = [
        "Do not remove required liveness checks when liveness is required.",
        "Do not hardcode witness-only scripted Next relations unless explicitly requested.",
        "Do not over-constrain Init/Next to collapse state space.",
    ]
    if repair_strategy == "progress_rewrite":
        must_not_do.append("Do not keep fallback non-goal self-loops such as phase' = phase.")

    return {
        "round": round_idx,
        "error_type": error_type,
        "repair_strategy": repair_strategy,
        "root_cause": failure_attribution or {},
        "must_fix": must_fix,
        "must_not_do": must_not_do,
        "reachability": reachability or {},
        "strategy_hint": strategy_hint or {},
        "delta_analysis": delta_analysis or {},
        "verification_stages": verification_stages or [],
        "negative_test": negative_test or {},
        "failed_stage": failed_stage,
        "exit_condition": "TLC success + quality gate clean",
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="TLA+ Agent")
    parser.add_argument("--nl", required=True, help="Natural language requirement")
    parser.add_argument(
        "--outdir",
        default=None,
        help="Base log directory (default: <repo>/log). Runs are created as YYYYMMDD/HHMMSS_<project>.",
    )
    parser.add_argument(
        "--run-dir",
        default=None,
        help="Explicit run directory (advanced). If set, bypasses automatic date/time naming.",
    )
    parser.add_argument("--project", default=None, help="Project name for log folder")
    parser.add_argument(
        "--testcase-name",
        default=None,
        help="Test case name for log folder naming (HHMMSS + testcase under YYYYMMDD)",
    )
    parser.add_argument("--max-rounds", type=int, default=5)
    parser.add_argument("--tlc-timeout", type=int, default=60)
    parser.add_argument("--const-range", default="0..2")
    parser.add_argument("--const", action="append", default=[], help="Override constant, e.g. N=3")
    parser.add_argument("--tlc-cmd", default=None, help="TLC command path")
    parser.add_argument("--tla2tools-jar", default=None, help="Path to tla2tools.jar")
    parser.add_argument("--dfid", type=int, default=None, help="Run TLC in DFID mode starting at depth N")
    parser.add_argument("--deadlock", dest="deadlock", action="store_true")
    parser.add_argument("--no-deadlock", dest="deadlock", action="store_false")
    parser.set_defaults(deadlock=True)
    parser.add_argument("--rmi-fallback", dest="rmi_fallback", action="store_true")
    parser.add_argument("--no-rmi-fallback", dest="rmi_fallback", action="store_false")
    parser.set_defaults(rmi_fallback=True)

    parser.add_argument("--llm-mode", choices=["api", "mock"], default=None)
    parser.add_argument("--llm-base-url", default=None)
    parser.add_argument("--llm-api-key", default=None)
    parser.add_argument("--llm-model", default=None)
    parser.add_argument("--llm-model-initial", default=None)
    parser.add_argument("--llm-model-repair", default=None)
    parser.add_argument("--llm-temperature", type=float, default=None)
    parser.add_argument("--llm-max-tokens", type=int, default=None)
    parser.add_argument("--llm-timeout", type=int, default=None)
    parser.add_argument("--check-properties", dest="check_properties", action="store_true")
    parser.add_argument("--no-check-properties", dest="check_properties", action="store_false")
    parser.set_defaults(check_properties=True)
    parser.add_argument(
        "--liveness-semantics",
        choices=["universal", "reachability"],
        default="reachability",
        help="How to interpret liveness goals: universal temporal guarantee vs existential reachability.",
    )
    parser.add_argument(
        "--allow-scripted-policy",
        action="store_true",
        help="Allow deterministic witness-policy rewrite (disabled by default for general verification).",
    )
    parser.add_argument(
        "--semantic-max-cycles",
        type=int,
        default=2,
        help=(
            "Maximum number of semantic re-analysis cycles after TLC success but NL/spec mismatch. "
            "Capped at 2."
        ),
    )
    parser.add_argument(
        "--enable-memory",
        dest="enable_memory",
        action="store_true",
        help="Enable hybrid memory (short/long/episodic/semantic) across runs.",
    )
    parser.add_argument(
        "--no-memory",
        dest="enable_memory",
        action="store_false",
        help="Disable memory module.",
    )
    parser.set_defaults(enable_memory=True)
    parser.add_argument(
        "--memory-dir",
        default=None,
        help="Memory storage directory (default: <repo>/memory).",
    )
    parser.add_argument(
        "--memory-short-window",
        type=int,
        default=6,
        help="Per-case short-term memory window size.",
    )
    parser.add_argument(
        "--multi-agent",
        dest="multi_agent",
        action="store_true",
        help="Enable multi-agent candidate selection (SpecAgent + CriticAgent).",
    )
    parser.add_argument(
        "--no-multi-agent",
        dest="multi_agent",
        action="store_false",
        help="Disable CriticAgent and use heuristic-only candidate selection.",
    )
    parser.set_defaults(multi_agent=False)
    parser.add_argument(
        "--critic-max-candidates",
        type=int,
        default=1,
        help="Maximum candidate specs reviewed per round. Single-candidate repair mode uses 1.",
    )
    parser.add_argument(
        "--spec-agent-parallelism",
        type=int,
        default=1,
        help="Parallel workers for candidate generation. Single-candidate repair mode uses 1.",
    )
    parser.add_argument(
        "--workflow-engine",
        choices=["legacy", "langgraph"],
        default="legacy",
        help="Workflow execution engine. legacy keeps current orchestrator; langgraph uses StateGraph stages.",
    )
    parser.add_argument(
        "--compat-20260324",
        action="store_true",
        help="Restore the lighter 20260324-style direct-TLA compatibility profile.",
    )

    root_dir = os.path.dirname(os.path.dirname(__file__))
    load_dotenv(os.path.join(root_dir, ".env"))
    args = parser.parse_args(argv)

    compat_20260324 = _compat_20260324_enabled(args)
    if compat_20260324:
        os.environ["TLA_AGENT_COMPAT_20260324"] = "1"
        if args.workflow_engine == "legacy":
            args.workflow_engine = "langgraph"
        args.multi_agent = False
        args.critic_max_candidates = 1
        args.spec_agent_parallelism = 1
    _apply_prompt_profile(compat_20260324)

    env_workflow_engine = os.getenv("TLA_AGENT_WORKFLOW_ENGINE")
    if env_workflow_engine and env_workflow_engine.strip():
        env_value = env_workflow_engine.strip().lower()
        if env_value in {"legacy", "langgraph"}:
            args.workflow_engine = env_value
        else:
            print(
                "Invalid TLA_AGENT_WORKFLOW_ENGINE. Use legacy or langgraph.",
                file=sys.stderr,
            )
            return 2
    # Keep round count bounded to the designed closed-loop budget.
    args.max_rounds = max(1, min(int(args.max_rounds), 5))
    args.semantic_max_cycles = max(0, min(int(args.semantic_max_cycles), 2))
    args.memory_short_window = max(1, min(int(args.memory_short_window), 20))
    args.critic_max_candidates = max(1, min(int(args.critic_max_candidates), 4))
    args.spec_agent_parallelism = max(1, min(int(args.spec_agent_parallelism), 4))
    check_temporal_properties = args.check_properties and args.liveness_semantics == "universal"
    # Only enforce universal liveness repair obligations when configured.
    # In reachability semantics, we should avoid forcing fairness/phase scaffolding.
    liveness_required = bool(args.check_properties and args.liveness_semantics == "universal")
    generation_candidates = 1
    local_parse_heal_passes = _env_int("TLA_AGENT_LOCAL_PARSE_HEAL_PASSES", 1, 0, 3)
    spec_agent_parallelism = 1
    args.multi_agent = False
    args.critic_max_candidates = 1
    args.spec_agent_parallelism = 1

    project_name = args.testcase_name or args.project or default_project_name(args.nl)
    base_log_dir = os.path.abspath(args.outdir) if args.outdir else os.path.join(root_dir, "log")
    os.makedirs(base_log_dir, exist_ok=True)

    # One-time compatibility migration for legacy runs that were written at log root.
    migrated = relocate_legacy_root_run(base_log_dir)
    if migrated:
        print(f"Relocated legacy root run artifacts to: {migrated}", file=sys.stderr)

    if args.run_dir:
        run_dir = os.path.abspath(args.run_dir)
        os.makedirs(run_dir, exist_ok=True)
    else:
        run_dir = create_run_dir(base_log_dir, project_name)

    logger = RunLogger(run_dir)

    overrides = parse_const_overrides(args.const)

    llm_config = LLMConfig.from_env(
        mode=args.llm_mode,
        base_url=args.llm_base_url,
        api_key=args.llm_api_key,
        model=args.llm_model,
        temperature=args.llm_temperature,
        max_tokens=args.llm_max_tokens,
        timeout=args.llm_timeout,
    )

    tlc_cmd = args.tlc_cmd
    if tlc_cmd and (os.sep in tlc_cmd or tlc_cmd.startswith(".")):
        tlc_cmd = os.path.abspath(tlc_cmd)

    jar_path = args.tla2tools_jar
    if jar_path and not os.path.isabs(jar_path):
        jar_path = os.path.abspath(jar_path)

    llm_warning = None
    if llm_config.mode == "api" and not llm_config.api_key:
        if args.llm_mode is None:
            llm_config.mode = "mock"
            llm_warning = "LLM API key missing; switched to mock mode"
        else:
            print("LLM API key missing; provide --llm-api-key or set TLA_AGENT_API_KEY", file=sys.stderr)
            return 2

    model_initial = (
        args.llm_model_initial
        or os.getenv("TLA_AGENT_MODEL_INITIAL")
        or llm_config.model
    )
    model_repair = (
        args.llm_model_repair
        or os.getenv("TLA_AGENT_MODEL_REPAIR")
        or llm_config.model
    )
    llm_config_initial = replace(llm_config, model=model_initial)
    llm_config_repair = replace(llm_config, model=model_repair)

    meta_model = llm_config_initial.model
    if llm_config_initial.model != llm_config_repair.model:
        meta_model = f"{llm_config_initial.model} -> {llm_config_repair.model}"

    meta = base_meta(project_name, meta_model, llm_config.base_url, args.max_rounds)
    meta["model_initial"] = llm_config_initial.model
    meta["model_repair"] = llm_config_repair.model
    meta["generation_candidates"] = generation_candidates
    meta["spec_agent_parallelism"] = spec_agent_parallelism
    meta["local_parse_heal_passes"] = local_parse_heal_passes
    meta["multi_agent"] = bool(args.multi_agent)
    meta["critic_max_candidates"] = args.critic_max_candidates
    meta["workflow_engine"] = args.workflow_engine
    meta["plan"] = plan(args.nl)

    llm_initial = LLMClient(llm_config_initial, logger=logger)
    llm_repair = (
        llm_initial
        if llm_config_initial.model == llm_config_repair.model
        else LLMClient(llm_config_repair, logger=logger)
    )

    memory_manager: Optional[MemoryManager] = None
    memory_case_id = f"{project_name}:{os.path.basename(run_dir)}"
    if args.enable_memory:
        memory_dir = os.path.abspath(args.memory_dir) if args.memory_dir else os.path.join(root_dir, "memory")
        memory_manager = MemoryManager(
            MemoryConfig(
                memory_dir=memory_dir,
                short_window=args.memory_short_window,
            )
        )
        memory_manager.start_case(
            case_id=memory_case_id,
            project=project_name,
            nl=args.nl,
            model_meta={
                "model_initial": llm_config_initial.model,
                "model_repair": llm_config_repair.model,
            },
        )
        meta["memory_enabled"] = True
        meta["memory_dir"] = memory_dir
        meta["memory_short_window"] = args.memory_short_window
    else:
        meta["memory_enabled"] = False

    if args.workflow_engine == "langgraph":
        if not is_langgraph_available():
            print(
                "LangGraph workflow selected but dependency is missing. Install with: pip install langgraph",
                file=sys.stderr,
            )
            return 2
        runtime = LangGraphRuntime(
            args=args,
            run_dir=run_dir,
            base_log_dir=base_log_dir,
            project_name=project_name,
            logger=logger,
            llm_config=llm_config,
            llm_initial=llm_initial,
            llm_repair=llm_repair,
            overrides=overrides,
            tlc_cmd=tlc_cmd,
            jar_path=jar_path,
            meta=meta,
            memory_manager=memory_manager,
            memory_case_id=memory_case_id,
        )
        logger.write_meta(meta)
        return run_langgraph_workflow(runtime)
    logger.write_meta(meta)

    iteration_log: List[Dict[str, Any]] = []
    structured: Dict[str, Any] = {}
    assumptions: List[str] = []
    constants: Dict[str, str] = {}
    current_analysis_plan: Dict[str, Any] = {}
    current_repair_plan: Optional[Dict[str, Any]] = None
    properties_catalog: List[Dict[str, Any]] = []
    requirement_risks: List[Dict[str, Any]] = []
    final_spec: str = ""
    final_source_spec: str = ""
    final_source_language: str = "tla"
    final_checked_spec: str = ""
    final_result: Dict[str, Any] = {}
    last_error_info: Dict[str, Any] = {}
    last_failure_attribution: Optional[Dict[str, Any]] = None
    last_tlc_result = None
    last_trace = None
    prev_spec_hash: Optional[str] = None
    same_spec_streak = 0
    repair_seed_spec: Optional[str] = None
    last_modelcheckable_spec: Optional[str] = None
    final_semantic_check: Optional[Dict[str, Any]] = None
    semantic_mismatch_cycles = 0
    force_fresh_generation = False
    analysis_refresh_required = True
    process_exit_code = 0

    for round_idx in range(1, args.max_rounds + 1):
        generation_source = "llm_initial"
        round_llm_model = llm_config_initial.model if round_idx == 1 else llm_config_repair.model
        llm_out: Dict[str, Any] = {}
        llm_error: Optional[str] = None
        round_dir = os.path.join(run_dir, f"round_{round_idx}")
        os.makedirs(round_dir, exist_ok=True)
        memory_context = memory_manager.build_prompt_context(memory_case_id) if memory_manager else None

        analysis_llm = llm_initial if round_idx == 1 else llm_repair
        if analysis_refresh_required or not current_analysis_plan:
            try:
                current_analysis_plan = generate_analysis_plan(
                    args.nl,
                    analysis_llm,
                    prev_analysis=current_analysis_plan or None,
                    last_error=last_error_info or None,
                    liveness_required=liveness_required,
                    memory_context=memory_context,
                )
            except LLMError as e:
                # Keep loop running with last known analysis if analysis call fails.
                if not current_analysis_plan:
                    current_analysis_plan = {
                        "summary": args.nl.strip()[:600],
                        "structured_requirements": {"summary": args.nl.strip()[:600]},
                        "assumptions": [],
                        "safety_targets": [],
                        "liveness_targets": [],
                        "generation_constraints": [],
                        "verification_plan": {},
                        "risk_hypotheses": [],
                        "success_criteria": [],
                    }
                llm_error = str(e)
            analysis_refresh_required = False
        write_json(os.path.join(round_dir, "analysis_plan.json"), current_analysis_plan)

        structured = _merge_structured_requirements(
            structured,
            current_analysis_plan.get("structured_requirements")
            if isinstance(current_analysis_plan, dict)
            else {},
        )
        if not assumptions:
            assumptions = _to_str_list((current_analysis_plan or {}).get("assumptions"))

        candidate_evals: List[Dict[str, Any]] = []
        candidate_records: List[Dict[str, Any]] = []
        candidate_errors: List[str] = []

        def _assess_candidate(
            candidate_idx: int,
            candidate_source: str,
            candidate_llm_out: Dict[str, Any],
        ) -> None:
            nonlocal candidate_evals, candidate_records
            candidate_source_spec = str(
                candidate_llm_out.get("source_spec") or candidate_llm_out.get("tla_spec") or ""
            ).strip()
            if not candidate_source_spec:
                candidate_records.append(
                    {
                        "index": candidate_idx,
                        "generation_source": candidate_source,
                        "llm_model": round_llm_model,
                        "error": "empty_tla_spec",
                    }
                )
                candidate_errors.append(f"candidate {candidate_idx}: empty_tla_spec")
                return

            candidate_module = extract_module_name(candidate_source_spec)
            source_language = "tla"
            translation_prep = _prepare_modelcheck_spec(
                source_spec=candidate_source_spec,
                module_name=candidate_module,
                round_dir=round_dir,
                jar_path=jar_path,
                candidate_tag=f"candidate_{candidate_idx}_translate",
            )
            syntax_attempts = list(translation_prep.get("syntax_attempts") or [])
            parse_ok = bool(translation_prep.get("success"))
            healed_spec = str(translation_prep.get("modelcheck_spec") or "")
            if parse_ok and _is_usable_spec(healed_spec):
                healed_spec, candidate_module, parse_ok, heal_attempts = _run_local_syntax_self_heal(
                    spec_text=healed_spec,
                    module_name=str(translation_prep.get("module_name") or candidate_module),
                    round_dir=round_dir,
                    jar_path=jar_path,
                    tlc_cmd=tlc_cmd,
                    max_heal_passes=local_parse_heal_passes,
                    candidate_tag=f"candidate_{candidate_idx}",
                )
                syntax_attempts.extend(heal_attempts)
            elif parse_ok:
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

            candidate_payload = dict(candidate_llm_out)
            candidate_payload["source_language"] = source_language
            candidate_payload["source_spec"] = candidate_source_spec
            candidate_payload["tla_spec"] = candidate_source_spec

            candidate_structured = _merge_structured_requirements(
                structured,
                candidate_payload.get("structured_requirements")
                if isinstance(candidate_payload.get("structured_requirements"), dict)
                else {},
            )
            candidate_constants = candidate_payload.get("constants") or constants
            cand_raw_invariants = _to_str_list(candidate_payload.get("invariants"))
            cand_raw_properties = _to_str_list(candidate_payload.get("properties"))
            if args.check_properties and not cand_raw_properties:
                guessed_props = guess_properties(healed_spec)
                if args.liveness_semantics == "reachability":
                    cand_raw_properties = guessed_props
                else:
                    temporal_guess: List[str] = []
                    for name in guessed_props:
                        if _is_temporal_body(_extract_operator_body(healed_spec, name)):
                            temporal_guess.append(name)
                    cand_raw_properties = temporal_guess
            cand_spec_with_liveness, cand_raw_properties, cand_auto_liveness_source = _auto_liveness_properties(
                healed_spec,
                cand_raw_properties,
                args.check_properties,
            )
            cand_invariants, cand_properties = resolve_checks(
                spec=cand_spec_with_liveness,
                invariants=cand_raw_invariants,
                properties=cand_raw_properties,
                guess_if_empty=True,
            )
            if args.liveness_semantics == "reachability":
                cand_properties = sanitize_reachability_properties(cand_spec_with_liveness, cand_properties)
                if args.check_properties and not cand_properties:
                    cand_properties = sanitize_reachability_properties(
                        cand_spec_with_liveness,
                        guess_properties(cand_spec_with_liveness),
                    )
                cand_spec_with_liveness, cand_properties, cand_auto_reachability_source = _auto_reachability_goal(
                    cand_spec_with_liveness,
                    cand_properties if args.check_properties else [],
                    current_analysis_plan,
                )
                if cand_auto_reachability_source:
                    cand_properties = sanitize_reachability_properties(
                        cand_spec_with_liveness,
                        cand_properties,
                    )
            cleaned_spec = strip_named_invariants_from_transitions(cand_spec_with_liveness, cand_invariants)
            cleaned_spec = strip_goal_references_from_init(cleaned_spec, cand_properties)
            if cleaned_spec != cand_spec_with_liveness:
                cand_spec_with_liveness = reorder_operator_definitions(cleaned_spec)
                cand_invariants, cand_properties = resolve_checks(
                    spec=cand_spec_with_liveness,
                    invariants=cand_invariants,
                    properties=cand_properties,
                    guess_if_empty=True,
                )
                if args.liveness_semantics == "reachability":
                    cand_properties = sanitize_reachability_properties(
                        cand_spec_with_liveness,
                        cand_properties,
                    )
                    if args.check_properties and not cand_properties:
                        cand_properties = sanitize_reachability_properties(
                            cand_spec_with_liveness,
                            guess_properties(cand_spec_with_liveness),
                        )
                    cand_spec_with_liveness, cand_properties, cand_auto_reachability_source = _auto_reachability_goal(
                        cand_spec_with_liveness,
                        cand_properties if args.check_properties else [],
                        current_analysis_plan,
                    )
                    if cand_auto_reachability_source:
                        cand_properties = sanitize_reachability_properties(
                            cand_spec_with_liveness,
                            cand_properties,
                        )
            cand_effective_overrides = dict(overrides)
            cand_effective_overrides.update(
                _infer_requirement_constant_overrides(
                    spec_text=cand_spec_with_liveness,
                    structured=candidate_structured,
                    explicit_overrides=overrides,
                    round_constants=candidate_constants,
                )
            )
            cand_catalog = build_properties_catalog(
                candidate_structured,
                cand_invariants,
                cand_properties,
                args.check_properties,
                args.deadlock,
                liveness_semantics=args.liveness_semantics,
            )
            cand_spec_for_cfg, cand_spec_name_override = _prepare_spec_for_cfg(
                cand_spec_with_liveness,
                candidate_source,
                args.check_properties,
            )
            cand_cfg_text = build_cfg(
                cand_spec_for_cfg,
                candidate_constants,
                args.const_range,
                cand_effective_overrides,
                invariants=cand_invariants,
                properties=cand_properties if check_temporal_properties else [],
                allow_properties=check_temporal_properties,
                spec_name_override=cand_spec_name_override,
            )
            cand_quality_issues = evaluate_quality_gate(
                cand_spec_for_cfg,
                cand_cfg_text,
                cand_catalog,
                {},
                candidate_structured,
                source_spec=candidate_source_spec,
                source_language=source_language,
            )
            cand_precheck_blocked = should_block_pre_tlc(cand_quality_issues)
            score = (
                1 if parse_ok else 0,
                1 if not cand_precheck_blocked else 0,
                -len(cand_quality_issues),
                len(cand_spec_for_cfg),
            )
            candidate_evals.append(
                {
                    "index": candidate_idx,
                    "generation_source": candidate_source,
                    "llm_model": round_llm_model,
                    "llm_out": candidate_payload,
                    "candidate_structured": candidate_structured,
                    "cand_spec_for_cfg": cand_spec_for_cfg,
                    "candidate_source_spec": candidate_source_spec,
                    "candidate_source_language": source_language,
                    "cand_catalog": cand_catalog,
                    "parse_ok": parse_ok,
                    "syntax_attempts": syntax_attempts,
                    "precheck_blocked": cand_precheck_blocked,
                    "quality_issues": cand_quality_issues,
                    "quality_issue_count": len(cand_quality_issues),
                    "score": score,
                    "spec_hash": hashlib.sha256(cand_spec_for_cfg.encode("utf-8")).hexdigest()[:16],
                    "auto_liveness_source": cand_auto_liveness_source,
                }
            )
            candidate_records.append(
                {
                    "index": candidate_idx,
                    "generation_source": candidate_source,
                    "llm_model": round_llm_model,
                    "parse_ok": parse_ok,
                    "precheck_blocked": cand_precheck_blocked,
                    "quality_issue_count": len(cand_quality_issues),
                    "quality_issue_ids": [item.get("id") for item in cand_quality_issues[:8]],
                    "spec_hash": hashlib.sha256(cand_spec_for_cfg.encode("utf-8")).hexdigest()[:16],
                    "score": list(score),
                    "auto_liveness_source": cand_auto_liveness_source,
                    "syntax_attempts": syntax_attempts,
                    "source_language": source_language,
                }
            )

        def _run_candidate_tasks(task_fn: Any, budget: int) -> List[Tuple[int, Optional[Dict[str, Any]], Optional[str]]]:
            outputs: List[Tuple[int, Optional[Dict[str, Any]], Optional[str]]] = []
            workers = max(1, min(spec_agent_parallelism, budget))
            if budget <= 1 or workers <= 1:
                for idx in range(1, budget + 1):
                    try:
                        out = task_fn(idx)
                        outputs.append((idx, out, None))
                    except Exception as e:  # keep loop robust; aggregate per-candidate failures
                        outputs.append((idx, None, str(e)))
                return outputs

            with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
                future_to_idx = {
                    pool.submit(task_fn, idx): idx for idx in range(1, budget + 1)
                }
                for fut in concurrent.futures.as_completed(future_to_idx):
                    idx = future_to_idx[fut]
                    try:
                        out = fut.result()
                        outputs.append((idx, out, None))
                    except Exception as e:
                        outputs.append((idx, None, str(e)))
            outputs.sort(key=lambda item: item[0])
            return outputs

        candidate_budget = generation_candidates
        if round_idx == 1 or force_fresh_generation:
            gen_config = llm_config_initial if round_idx == 1 else llm_config_repair
            if round_idx > 1 and force_fresh_generation:
                generation_source = "llm_regenerate_from_analysis"

            def _initial_task(_: int) -> Dict[str, Any]:
                task_llm = LLMClient(gen_config, logger=logger)
                return generate_initial_spec(
                    args.nl,
                    task_llm,
                    liveness_required=liveness_required,
                    analysis_plan=current_analysis_plan,
                    memory_context=memory_context,
                )

            for candidate_idx, candidate_out, err in _run_candidate_tasks(_initial_task, candidate_budget):
                if err is None and isinstance(candidate_out, dict):
                    _assess_candidate(candidate_idx, generation_source, candidate_out)
                    continue
                msg = err or "unknown generation error"
                candidate_errors.append(f"candidate {candidate_idx}: {msg}")
                candidate_records.append(
                    {
                        "index": candidate_idx,
                        "generation_source": generation_source,
                        "llm_model": round_llm_model,
                        "error": msg,
                    }
                )
                if llm_error is None:
                    llm_error = msg
            force_fresh_generation = False
        else:
            repair_input_spec = repair_seed_spec or final_source_spec or final_spec
            deterministic_spec = None
            if args.allow_scripted_policy and last_error_info.get("repair_strategy") == "witness_policy_rewrite":
                deterministic_spec = synthesize_policy_from_reachability(
                    repair_input_spec,
                    last_error_info.get("reachability") or {},
                )
            if deterministic_spec:
                deterministic_spec = reorder_operator_definitions(deterministic_spec)
                generation_source = "deterministic_witness_policy"
                prev_invariants = [
                    item.get("name")
                    for item in properties_catalog
                    if item.get("check") == "INVARIANT"
                ]
                prev_properties = [
                    item.get("name")
                    for item in properties_catalog
                    if item.get("check") == "PROPERTY"
                ]
                deterministic_out = {
                    "structured_requirements": _merge_structured_requirements(
                        structured,
                        current_analysis_plan.get("structured_requirements")
                        if isinstance(current_analysis_plan, dict)
                        else {},
                    ),
                    "assumptions": assumptions,
                    "module_name": extract_module_name(deterministic_spec),
                    "constants": constants,
                    "invariants": [n for n in prev_invariants if isinstance(n, str)],
                    "properties": [n for n in prev_properties if isinstance(n, str)],
                    "tla_spec": deterministic_spec,
                }
                _assess_candidate(1, generation_source, deterministic_out)
            else:
                generation_source = "llm_repair"
                def _repair_task(_: int) -> Dict[str, Any]:
                    task_llm = LLMClient(llm_config_repair, logger=logger)
                    return fix_spec(
                        args.nl,
                        structured,
                        repair_input_spec,
                        last_error_info,
                        task_llm,
                        liveness_required=liveness_required,
                        analysis_plan=current_analysis_plan,
                        repair_plan=current_repair_plan,
                        memory_context=memory_context,
                        iteration_log=iteration_log,
                    )

                for candidate_idx, candidate_out, err in _run_candidate_tasks(_repair_task, candidate_budget):
                    if err is None and isinstance(candidate_out, dict):
                        _assess_candidate(candidate_idx, generation_source, candidate_out)
                        continue
                    msg = err or "unknown repair error"
                    candidate_errors.append(f"candidate {candidate_idx}: {msg}")
                    candidate_records.append(
                        {
                            "index": candidate_idx,
                            "generation_source": generation_source,
                            "llm_model": round_llm_model,
                            "error": msg,
                        }
                    )
                    if llm_error is None:
                        llm_error = msg

        critic_shortlist_indices: List[int] = []
        critic_errors: List[str] = []
        if args.multi_agent and candidate_evals:
            ranked_by_heuristic = sorted(
                candidate_evals,
                key=lambda c: c.get("score", (0, 0, -9999, 0)),
                reverse=True,
            )
            shortlist = [c for c in ranked_by_heuristic if c.get("parse_ok") and not c.get("precheck_blocked")]
            if not shortlist:
                shortlist = [c for c in ranked_by_heuristic if c.get("parse_ok")]
            if not shortlist:
                shortlist = ranked_by_heuristic
            shortlist = shortlist[: args.critic_max_candidates]

            for cand in shortlist:
                cand_idx = int(cand.get("index"))
                critic_shortlist_indices.append(cand_idx)
                try:
                    critic_result = generate_semantic_check(
                        nl=args.nl,
                        spec=str(cand.get("cand_spec_for_cfg") or ""),
                        structured=cand.get("candidate_structured") or {},
                        properties_catalog=cand.get("cand_catalog") or [],
                        llm=analysis_llm,
                        analysis_plan=current_analysis_plan,
                        verification_context={
                            "stage": "candidate_selection",
                            "round": round_idx,
                            "candidate_index": cand_idx,
                            "score": list(cand.get("score") or ()),
                            "parse_ok": bool(cand.get("parse_ok")),
                            "precheck_blocked": bool(cand.get("precheck_blocked")),
                        },
                        memory_context=memory_context,
                    )
                    mismatches = critic_result.get("mismatches")
                    mismatch_count = len(mismatches) if isinstance(mismatches, list) else 0
                    is_match = bool(critic_result.get("is_match"))
                    conf_raw = critic_result.get("confidence")
                    try:
                        confidence = float(conf_raw)
                    except (TypeError, ValueError):
                        confidence = 0.5
                    confidence = max(0.0, min(1.0, confidence))
                    critic_rank = (1 if is_match else 0, confidence, -mismatch_count)
                    cand["critic_checked"] = True
                    cand["critic_rank"] = critic_rank
                    cand["critic_result"] = {
                        "is_match": is_match,
                        "confidence": confidence,
                        "mismatch_count": mismatch_count,
                        "summary": str(critic_result.get("summary") or ""),
                        "repair_focus": _to_str_list(critic_result.get("repair_focus"))[:6],
                    }
                    for rec in candidate_records:
                        if rec.get("index") == cand_idx:
                            rec["critic_checked"] = True
                            rec["critic_is_match"] = is_match
                            rec["critic_confidence"] = confidence
                            rec["critic_mismatch_count"] = mismatch_count
                            rec["critic_summary"] = str(critic_result.get("summary") or "")
                            break
                except Exception as e:
                    msg = f"candidate {cand_idx}: critic_error: {e}"
                    critic_errors.append(msg)
                    for rec in candidate_records:
                        if rec.get("index") == cand_idx:
                            rec["critic_checked"] = True
                            rec["critic_error"] = str(e)
                            break

        selected_candidate_index: Optional[int] = None
        if candidate_evals:
            critic_eligible = [
                c
                for c in candidate_evals
                if c.get("critic_checked") and bool(c.get("parse_ok")) and not bool(c.get("precheck_blocked"))
            ]
            if args.multi_agent and critic_eligible:
                selected = max(
                    critic_eligible,
                    key=lambda c: (
                        c.get("score", (0, 0, -9999, 0)),
                        c.get("critic_rank") if c.get("critic_checked") else (-1, -1.0, -999),
                    ),
                )
            else:
                selected = max(candidate_evals, key=lambda c: c.get("score", (0, 0, -9999, 0)))
            llm_out = selected.get("llm_out") or {}
            generation_source = str(selected.get("generation_source") or generation_source)
            round_llm_model = str(selected.get("llm_model") or round_llm_model)
            selected_candidate_index = int(selected.get("index"))
            for rec in candidate_records:
                rec["selected"] = rec.get("index") == selected_candidate_index
        else:
            all_errors = candidate_errors + critic_errors
            if all_errors:
                llm_error = "; ".join(all_errors[:4])

        if candidate_records:
            write_json(
                os.path.join(round_dir, "candidate_selection.json"),
                {
                    "round": round_idx,
                    "candidate_budget": candidate_budget,
                    "spec_agent_parallelism": spec_agent_parallelism,
                    "multi_agent": bool(args.multi_agent),
                    "critic_max_candidates": args.critic_max_candidates,
                    "critic_shortlist_indices": critic_shortlist_indices,
                    "critic_errors": critic_errors,
                    "selected_candidate_index": selected_candidate_index,
                    "candidates": candidate_records,
                },
            )
        candidate_selection_path = os.path.join(round_dir, "candidate_selection.json")
        candidate_selection_rel = (
            os.path.relpath(candidate_selection_path, run_dir)
            if os.path.exists(candidate_selection_path)
            else None
        )

        if candidate_evals and not any(bool(c.get("parse_ok")) for c in candidate_evals):
            syntax_diagnostics: List[str] = []
            for cand in candidate_evals:
                cand_idx = cand.get("index")
                for attempt in cand.get("syntax_attempts") or []:
                    if not isinstance(attempt, dict):
                        continue
                    syntax_diagnostics.append(
                        f"candidate {cand_idx} syntax pass {attempt.get('pass')}: "
                        f"{attempt.get('stderr_summary') or attempt.get('stdout_summary') or 'parse failed'}"
                    )
            diagnostics = syntax_diagnostics or [
                "All generated candidates failed local syntax validation before TLC."
            ]
            stderr_summary = "\n".join(diagnostics[:8])
            failure_attribution = classify_failure_attribution(
                "Parse/Type Error",
                "",
                stderr_summary,
                check_temporal_properties,
                quality_issues=[],
            )
            last_failure_attribution = failure_attribution
            round_trace_artifacts = write_round_trace_artifacts(
                run_dir=run_dir,
                round_idx=round_idx,
                error_type="Parse/Type Error",
                stats={},
                trace=None,
                trace_summary=None,
                delta_analysis=None,
                reachability=None,
                verification_stages=[],
            )
            iteration_log.append(
                {
                    "round": round_idx,
                    "generation_source": generation_source,
                    "llm_model": round_llm_model,
                    "success": False,
                    "error_type": "Parse/Type Error",
                    "tlc_mode": "syntax_gate",
                    "analysis_plan_path": os.path.relpath(
                        os.path.join(round_dir, "analysis_plan.json"),
                        run_dir,
                    ),
                    "repair_plan_path": None,
                    "spec_path": None,
                    "stdout_path": None,
                    "stderr_path": None,
                    "trace_path": None,
                    "trace_artifacts": round_trace_artifacts,
                    "candidate_selection_path": candidate_selection_rel,
                    "stdout_summary": "",
                    "stderr_summary": stderr_summary,
                    "trace_summary": None,
                    "diagnostics": diagnostics,
                    "spec_hash": None,
                    "same_spec_as_prev": False,
                    "same_spec_streak": same_spec_streak,
                    "reachability": None,
                    "strategy_hint": None,
                    "repair_strategy": "semantic_rewrite",
                    "parse_phase_failed": True,
                    "quality_issues": [],
                    "stats": {},
                    "cmd": [],
                    "fallback": None,
                    "failure_attribution": failure_attribution,
                }
            )
            final_result = {
                "success": False,
                "error_type": "Parse/Type Error",
                "stats": {},
                "timed_out": False,
                "exit_code": 2,
                "tlc_mode": "syntax_gate",
                "fallback": None,
            }
            last_error_info = {
                "error_type": "Parse/Type Error",
                "stdout_summary": "",
                "stderr_summary": stderr_summary,
                "trace": None,
                "trace_summary": None,
                "diagnostics": diagnostics,
                "spec_hash": None,
                "same_spec_as_prev": False,
                "same_spec_streak": same_spec_streak,
                "reachability": None,
                "strategy_hint": None,
                "repair_strategy": "semantic_rewrite",
                "analysis_plan": current_analysis_plan,
                "repair_plan": current_repair_plan,
                "parse_phase_failed": True,
                "repair_base_source": None,
                "quality_issues": [],
                "liveness_required": liveness_required,
                "liveness_semantics": args.liveness_semantics,
                "trace_artifacts": round_trace_artifacts,
                "candidate_selection_path": candidate_selection_rel,
                "failure_attribution": failure_attribution,
            }
            process_exit_code = 2
            break

        new_structured = llm_out.get("structured_requirements")
        if isinstance(new_structured, dict) and new_structured:
            structured = _merge_structured_requirements(structured, new_structured)

        if llm_error is not None:
            print(f"LLM error: {llm_error}", file=sys.stderr)
            diagnostics = [f"LLM request failed: {llm_error}"]
            failure_attribution = classify_failure_attribution(
                "LLM Error",
                "",
                llm_error,
                check_temporal_properties,
                quality_issues=[],
            )
            last_failure_attribution = failure_attribution
            round_trace_artifacts = write_round_trace_artifacts(
                run_dir=run_dir,
                round_idx=round_idx,
                error_type="LLM Error",
                stats={},
                trace=None,
                trace_summary=None,
                delta_analysis=None,
                reachability=None,
                verification_stages=[],
            )
            iteration_log.append(
                {
                    "round": round_idx,
                    "generation_source": generation_source,
                    "llm_model": round_llm_model,
                    "success": False,
                    "error_type": "LLM Error",
                    "tlc_mode": "llm",
                    "analysis_plan_path": os.path.relpath(
                        os.path.join(round_dir, "analysis_plan.json"),
                        run_dir,
                    ),
                    "repair_plan_path": None,
                    "spec_path": None,
                    "stdout_path": None,
                    "stderr_path": None,
                    "trace_path": None,
                    "trace_artifacts": round_trace_artifacts,
                    "candidate_selection_path": candidate_selection_rel,
                    "stdout_summary": "",
                    "stderr_summary": llm_error,
                    "trace_summary": None,
                    "diagnostics": diagnostics,
                    "spec_hash": None,
                    "same_spec_as_prev": False,
                    "same_spec_streak": same_spec_streak,
                    "reachability": None,
                    "strategy_hint": None,
                    "repair_strategy": "standard",
                    "parse_phase_failed": False,
                    "quality_issues": [],
                    "stats": {},
                    "cmd": [],
                    "fallback": None,
                    "failure_attribution": failure_attribution,
                }
            )
            final_result = {
                "success": False,
                "error_type": "LLM Error",
                "stats": {},
                "timed_out": False,
                "exit_code": 3,
                "tlc_mode": "llm",
                "fallback": None,
            }
            last_error_info = {
                "error_type": "LLM Error",
                "stdout_summary": "",
                "stderr_summary": llm_error,
                "trace": None,
                "trace_summary": None,
                "diagnostics": diagnostics,
                "spec_hash": None,
                "same_spec_as_prev": False,
                "same_spec_streak": same_spec_streak,
                "reachability": None,
                "strategy_hint": None,
                "repair_strategy": "standard",
                "analysis_plan": current_analysis_plan,
                "repair_plan": current_repair_plan,
                "parse_phase_failed": False,
                "repair_base_source": None,
                "quality_issues": [],
                "liveness_required": liveness_required,
                "liveness_semantics": args.liveness_semantics,
                "trace_artifacts": round_trace_artifacts,
                "candidate_selection_path": candidate_selection_rel,
                "failure_attribution": failure_attribution,
            }
            process_exit_code = 3
            break

        if "assumptions" in llm_out:
            merged_assumptions: List[str] = []
            seen_assumptions = set()
            for item in _to_str_list((current_analysis_plan or {}).get("assumptions")) + _to_str_list(
                llm_out.get("assumptions")
            ):
                if item in seen_assumptions:
                    continue
                seen_assumptions.add(item)
                merged_assumptions.append(item)
            assumptions = merged_assumptions or assumptions

        if "constants" in llm_out:
            constants = llm_out.get("constants") or {}

        final_source_spec = llm_out.get("source_spec") or llm_out.get("tla_spec") or final_source_spec or final_spec
        final_source_language = "tla"
        final_spec = final_source_spec
        raw_round_invariants = _to_str_list(llm_out.get("invariants"))
        raw_round_properties = _to_str_list(llm_out.get("properties"))

        modelcheck_prep = _prepare_modelcheck_spec(
            source_spec=final_source_spec,
            module_name=extract_module_name(final_source_spec),
            round_dir=round_dir,
            jar_path=jar_path,
            candidate_tag="modelcheck_source",
        )
        if not bool(modelcheck_prep.get("success")):
            result = TLCResult(
                stdout=str((modelcheck_prep.get("translation") or {}).get("stdout") or ""),
                stderr=str((modelcheck_prep.get("translation") or {}).get("stderr") or ""),
                exit_code=int((modelcheck_prep.get("translation") or {}).get("exit_code") or 1),
                timed_out=False,
                cmd=list((modelcheck_prep.get("translation") or {}).get("cmd") or []),
            )
            last_tlc_result = result
            parsed = {
                "success": False,
                "error_type": "Parse/Type Error",
                "trace": None,
                "trace_summary": None,
                "delta_analysis": None,
                "stats": {},
            }
            error_type = "Parse/Type Error"
            quality_issues = []
            module_name = extract_module_name(final_source_spec)
            spec_for_cfg = final_source_spec
            spec_name_override = None
            cfg_text = None
            final_checked_spec = ""
            auto_liveness_source = None
            round_invariants = []
            round_properties = []
            properties_catalog = []
            effective_overrides = dict(overrides)
            reachability = None
            trace = None
            trace_summary = None
            verification_stages = []
            delta_analysis = None
            negative_test_result = None
            semantic_check_result = None
            stage_stats = {}
            last_stage_result = None
            spec_hash = hashlib.sha256(final_source_spec.encode("utf-8")).hexdigest()
            same_spec_as_prev = prev_spec_hash == spec_hash if prev_spec_hash is not None else False
            if same_spec_as_prev:
                same_spec_streak += 1
            else:
                same_spec_streak = 0
            prev_spec_hash = spec_hash
            spec_path = write_round_files(round_dir, module_name, final_source_spec, None)
            goto_round_finalize = True
        else:
            goto_round_finalize = False
            modelcheck_spec = str(modelcheck_prep.get("modelcheck_spec") or final_source_spec)

        if not goto_round_finalize and args.check_properties and not raw_round_properties:
            guessed_props = guess_properties(modelcheck_spec)
            if args.liveness_semantics == "reachability":
                raw_round_properties = guessed_props
            else:
                temporal_guess = []
                for name in guessed_props:
                    if _is_temporal_body(_extract_operator_body(modelcheck_spec, name)):
                        temporal_guess.append(name)
                raw_round_properties = temporal_guess

        if not goto_round_finalize:
            modelcheck_spec, raw_round_properties, auto_liveness_source = _auto_liveness_properties(
                modelcheck_spec,
                raw_round_properties,
                args.check_properties,
            )

            round_invariants, round_properties = resolve_checks(
                spec=modelcheck_spec,
                invariants=raw_round_invariants,
                properties=raw_round_properties,
                guess_if_empty=True,
            )
            if args.liveness_semantics == "reachability":
                round_properties = sanitize_reachability_properties(modelcheck_spec, round_properties)
                if args.check_properties and not round_properties:
                    round_properties = sanitize_reachability_properties(
                        modelcheck_spec,
                        guess_properties(modelcheck_spec),
                    )

            inferred_overrides = _infer_requirement_constant_overrides(
                spec_text=modelcheck_spec,
                structured=structured,
                explicit_overrides=overrides,
                round_constants=constants,
            )
            effective_overrides = dict(overrides)
            effective_overrides.update(inferred_overrides)

            properties_catalog = build_properties_catalog(
                structured,
                round_invariants,
                round_properties,
                args.check_properties,
                args.deadlock,
                liveness_semantics=args.liveness_semantics,
            )

            module_name = extract_module_name(modelcheck_spec)
            spec_hash = hashlib.sha256(final_source_spec.encode("utf-8")).hexdigest()
            same_spec_as_prev = prev_spec_hash == spec_hash if prev_spec_hash is not None else False
            if same_spec_as_prev:
                same_spec_streak += 1
            else:
                same_spec_streak = 0
            prev_spec_hash = spec_hash

            spec_for_cfg, spec_name_override = _prepare_spec_for_cfg(
                modelcheck_spec,
                generation_source,
                args.check_properties,
            )
            final_checked_spec = spec_for_cfg
            cfg_text = build_cfg(
                spec_for_cfg,
                constants,
                args.const_range,
                effective_overrides,
                invariants=round_invariants,
                properties=round_properties if check_temporal_properties else [],
                allow_properties=check_temporal_properties,
                spec_name_override=spec_name_override,
            )

            spec_path = write_round_files(round_dir, module_name, spec_for_cfg, cfg_text)

        extra_args: List[str] = []
        tlc_mode = "bfs"
        if args.dfid is not None:
            extra_args.extend(["-dfid", str(args.dfid)])
            tlc_mode = "dfid"

        pre_quality_issues: List[Dict[str, str]] = []
        if not goto_round_finalize:
            pre_quality_issues = evaluate_quality_gate(
                spec_for_cfg,
                cfg_text,
                properties_catalog,
                {},
                structured,
                source_spec=final_source_spec,
                source_language=final_source_language,
            )
        auto_diagnostics: List[str] = []
        if auto_liveness_source:
            auto_diagnostics.append(
                "Liveness property auto-filled by agent: " + auto_liveness_source
            )
        if generation_source == "deterministic_witness_policy":
            auto_diagnostics.append(
                "Spec generated by deterministic witness-policy rewrite (LLM bypassed for this round)."
            )
        precheck_blocked = (not goto_round_finalize) and should_block_pre_tlc(pre_quality_issues)

        fallback_info = None
        verification_stages: List[Dict[str, Any]] = []
        delta_analysis: Optional[Dict[str, Any]] = None
        negative_test_result: Optional[Dict[str, Any]] = None
        semantic_check_result: Optional[Dict[str, Any]] = None
        reachability = None
        trace = None
        trace_summary = None
        stage_stats: Dict[str, Any] = {}
        last_stage_result: Optional[Dict[str, Any]] = None
        if goto_round_finalize:
            quality_issues = []
        elif precheck_blocked:
            tlc_mode = "precheck"
            result = TLCResult(
                stdout="",
                stderr="Pre-TLC semantic quality gate failed.",
                exit_code=65,
                timed_out=False,
                cmd=[],
            )
            last_tlc_result = result
            parsed: Dict[str, Any] = {
                "success": False,
                "error_type": "Quality Gate Failure",
                "trace": None,
                "stats": {},
            }
            error_type = "Quality Gate Failure"
            quality_issues = pre_quality_issues
        else:
            inv_names = _enabled_check_names(properties_catalog, checks={"INVARIANT"})
            prop_names = _enabled_check_names(
                properties_catalog,
                checks={"PROPERTY", "REACHABILITY"},
                class_name="Liveness",
            )
            inv_names, prop_names = resolve_checks(
                spec_for_cfg,
                invariants=inv_names or round_invariants,
                properties=prop_names or (round_properties if args.check_properties else []),
                guess_if_empty=True,
            )
            op_bodies = _extract_operator_bodies(spec_for_cfg)
            temporal_prop_names = [
                name for name in prop_names if _looks_temporal(op_bodies.get(name, ""))
            ]

            safety_stage = run_verification_stage(
                stage_name="safety",
                module_name=module_name,
                spec_text=spec_for_cfg,
                round_dir=round_dir,
                constants=constants,
                const_range=args.const_range,
                overrides=effective_overrides,
                invariants=inv_names,
                properties=[],
                tlc_timeout=args.tlc_timeout,
                tlc_cmd=tlc_cmd,
                jar_path=jar_path,
                deadlock=False,
                extra_args=extra_args,
                spec_name_override=spec_name_override,
                rmi_fallback=args.rmi_fallback,
            )
            verification_stages.append(_public_stage_result(safety_stage))
            last_stage_result = safety_stage
            result = TLCResult(
                stdout=safety_stage.get("stdout") or "",
                stderr=safety_stage.get("stderr") or "",
                exit_code=int(safety_stage.get("exit_code") or 0),
                timed_out=bool(safety_stage.get("timed_out")),
                cmd=safety_stage.get("cmd") or [],
            )
            last_tlc_result = result
            stage_stats = safety_stage.get("stats") or {}
            trace = safety_stage.get("trace")
            trace_summary = safety_stage.get("trace_summary")
            delta_analysis = safety_stage.get("delta_analysis")
            error_type = safety_stage.get("error_type")
            stage_success = bool(safety_stage.get("success"))

            if stage_success and args.deadlock:
                deadlock_stage = run_verification_stage(
                    stage_name="deadlock",
                    module_name=module_name,
                    spec_text=spec_for_cfg,
                    round_dir=round_dir,
                    constants=constants,
                    const_range=args.const_range,
                    overrides=effective_overrides,
                    invariants=inv_names,
                    properties=prop_names,
                    tlc_timeout=args.tlc_timeout,
                    tlc_cmd=tlc_cmd,
                    jar_path=jar_path,
                    deadlock=True,
                    extra_args=extra_args,
                    spec_name_override=spec_name_override,
                    rmi_fallback=args.rmi_fallback,
                )
                verification_stages.append(_public_stage_result(deadlock_stage))
                last_stage_result = deadlock_stage
                result = TLCResult(
                    stdout=deadlock_stage.get("stdout") or "",
                    stderr=deadlock_stage.get("stderr") or "",
                    exit_code=int(deadlock_stage.get("exit_code") or 0),
                    timed_out=bool(deadlock_stage.get("timed_out")),
                    cmd=deadlock_stage.get("cmd") or [],
                )
                last_tlc_result = result
                stage_stats = deadlock_stage.get("stats") or {}
                trace = deadlock_stage.get("trace")
                trace_summary = deadlock_stage.get("trace_summary")
                delta_analysis = deadlock_stage.get("delta_analysis")
                error_type = deadlock_stage.get("error_type")
                stage_success = bool(deadlock_stage.get("success"))

            if stage_success and check_temporal_properties:
                liveness_stage = run_verification_stage(
                    stage_name="liveness",
                    module_name=module_name,
                    spec_text=spec_for_cfg,
                    round_dir=round_dir,
                    constants=constants,
                    const_range=args.const_range,
                    overrides=effective_overrides,
                    invariants=inv_names,
                    properties=temporal_prop_names,
                    tlc_timeout=args.tlc_timeout,
                    tlc_cmd=tlc_cmd,
                    jar_path=jar_path,
                    deadlock=False,
                    extra_args=extra_args,
                    spec_name_override=spec_name_override,
                    rmi_fallback=args.rmi_fallback,
                )
                verification_stages.append(_public_stage_result(liveness_stage))
                last_stage_result = liveness_stage
                result = TLCResult(
                    stdout=liveness_stage.get("stdout") or "",
                    stderr=liveness_stage.get("stderr") or "",
                    exit_code=int(liveness_stage.get("exit_code") or 0),
                    timed_out=bool(liveness_stage.get("timed_out")),
                    cmd=liveness_stage.get("cmd") or [],
                )
                last_tlc_result = result
                stage_stats = liveness_stage.get("stats") or {}
                trace = liveness_stage.get("trace")
                trace_summary = liveness_stage.get("trace_summary")
                delta_analysis = liveness_stage.get("delta_analysis")
                error_type = liveness_stage.get("error_type")
                stage_success = bool(liveness_stage.get("success"))

            parsed = {
                "success": stage_success,
                "error_type": error_type,
                "trace": trace,
                "trace_summary": trace_summary,
                "delta_analysis": delta_analysis,
                "stats": stage_stats,
            }

            post_quality_issues: List[Dict[str, str]] = evaluate_quality_gate(
                spec_for_cfg,
                cfg_text,
                properties_catalog,
                stage_stats or {},
                structured,
                source_spec=final_source_spec,
                source_language=final_source_language,
            )
            quality_issues = pre_quality_issues + post_quality_issues
            seen_q = set()
            dedup_q: List[Dict[str, str]] = []
            for item in quality_issues:
                key = (item.get("id"), item.get("message"))
                if key in seen_q:
                    continue
                seen_q.add(key)
                dedup_q.append(item)
            quality_issues = dedup_q
            if stage_success and error_type is None and quality_issues:
                error_type = "Quality Gate Failure"

            if (
                stage_success
                and error_type is None
                and args.check_properties
                and args.liveness_semantics == "reachability"
            ):
                reach_spec, reach_spec_name, _ = _ensure_base_stage_spec(spec_for_cfg)
                reachability = run_goal_reachability_check(
                    module_name=module_name,
                    spec=reach_spec,
                    properties=prop_names,
                    round_dir=round_dir,
                    constants=constants,
                    const_range=args.const_range,
                    overrides=effective_overrides,
                    tlc_timeout=args.tlc_timeout,
                    tlc_cmd=tlc_cmd,
                    jar_path=jar_path,
                    deadlock=False,
                    extra_args=extra_args,
                    spec_name_override=reach_spec_name or spec_name_override,
                    rmi_fallback=args.rmi_fallback,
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
                    error_type = "Reachability Inconclusive"
                else:
                    goal_reachable = reachability.get("goal_reachable")
                    if goal_reachable is False:
                        error_type = "Reachability Failure"
                    elif goal_reachable is None:
                        error_type = "Reachability Inconclusive"
            elif error_type == "Temporal Property Violation":
                reachability = run_goal_reachability_check(
                    module_name=module_name,
                    spec=spec_for_cfg,
                    properties=round_properties,
                    round_dir=round_dir,
                    constants=constants,
                    const_range=args.const_range,
                    overrides=effective_overrides,
                    tlc_timeout=args.tlc_timeout,
                    tlc_cmd=tlc_cmd,
                    jar_path=jar_path,
                    deadlock=args.deadlock,
                    extra_args=extra_args,
                    spec_name_override=spec_name_override,
                    rmi_fallback=args.rmi_fallback,
                )
            reachability_quality_issues = evaluate_reachability_quality_gate(reachability)
            if reachability_quality_issues:
                seen_q = {(item.get("id"), item.get("message")) for item in quality_issues}
                for item in reachability_quality_issues:
                    key = (item.get("id"), item.get("message"))
                    if key in seen_q:
                        continue
                    quality_issues.append(item)
                    seen_q.add(key)
                if error_type is None:
                    error_type = "Quality Gate Failure"

            if error_type is None and stage_success:
                semantic_check_result = generate_semantic_check(
                    nl=args.nl,
                    spec=spec_for_cfg,
                    structured=structured,
                    properties_catalog=properties_catalog,
                    llm=analysis_llm,
                    analysis_plan=current_analysis_plan,
                    verification_context={
                        "stats": stage_stats or {},
                        "tlc_mode": tlc_mode,
                        "liveness_semantics": args.liveness_semantics,
                        "check_properties": args.check_properties,
                        "constant_assignments": _parse_cfg_constants(cfg_text or ""),
                        "verification_stages": verification_stages,
                        "translated_tla_spec": None,
                        "source_language": final_source_language,
                    },
                    memory_context=memory_context,
                )
                semantic_quality_issues = semantic_check_to_quality_issues(semantic_check_result)
                if semantic_quality_issues:
                    seen_q = {(item.get("id"), item.get("message")) for item in quality_issues}
                    for item in semantic_quality_issues:
                        key = (item.get("id"), item.get("message"))
                        if key in seen_q:
                            continue
                        quality_issues.append(item)
                        seen_q.add(key)
                    error_type = "Semantic Mismatch"
                    semantic_mismatch_cycles += 1
                    if semantic_mismatch_cycles <= args.semantic_max_cycles:
                        force_fresh_generation = True
                        analysis_refresh_required = True

            if error_type is None and stage_success and not _compat_20260324_enabled(args):
                negative_test_result = run_negative_progress_test(
                    module_name=module_name,
                    spec_text=spec_for_cfg,
                    round_dir=round_dir,
                    constants=constants,
                    const_range=args.const_range,
                    overrides=effective_overrides,
                    tlc_timeout=args.tlc_timeout,
                    tlc_cmd=tlc_cmd,
                    jar_path=jar_path,
                    extra_args=extra_args,
                    rmi_fallback=args.rmi_fallback,
                )
                verification_stages.append(
                    {
                        "name": "negative_progress",
                        "success": True if negative_test_result.get("passed") is True else False,
                        "error_type": None if negative_test_result.get("passed") is True else "Semantic Mismatch",
                        "timed_out": False,
                        "stats": {},
                        "stdout_summary": negative_test_result.get("stdout_summary"),
                        "stderr_summary": negative_test_result.get("stderr_summary"),
                        "trace_summary": negative_test_result.get("trace_summary"),
                        "delta_analysis": negative_test_result.get("delta_analysis"),
                        "path": negative_test_result.get("path"),
                    }
                )
                if negative_test_result.get("attempted") and negative_test_result.get("passed") is False:
                    error_type = "Semantic Mismatch"
                    semantic_mismatch_cycles += 1
                    if semantic_mismatch_cycles <= args.semantic_max_cycles:
                        force_fresh_generation = True
                        analysis_refresh_required = True

        stdout_path = os.path.join(round_dir, "stdout.txt")
        stderr_path = os.path.join(round_dir, "stderr.txt")
        stdout_to_write = result.stdout or ""
        stderr_to_write = result.stderr or ""
        if precheck_blocked and quality_issues:
            stderr_to_write = (
                "Pre-TLC semantic quality gate failed.\n"
                + "\n".join([item.get("message", "") for item in quality_issues])
            )
        write_text(stdout_path, stdout_to_write)
        write_text(stderr_path, stderr_to_write)

        last_trace = trace
        trace_path = None
        if trace:
            trace_path = os.path.join(round_dir, "trace.json")
            write_json(trace_path, trace)

        stdout_summary = summarize_text(result.stdout or "")
        stderr_summary = summarize_text(result.stderr or "")
        if semantic_check_result is not None:
            if error_type == "Semantic Mismatch":
                semantic_check_result["semantic_cycle"] = semantic_mismatch_cycles
            final_semantic_check = semantic_check_result
        strategy_hint = build_strategy_hint_from_reachability(reachability)
        diagnostics = build_failure_diagnostics(error_type, stdout_summary, trace, reachability)
        if auto_diagnostics:
            diagnostics = auto_diagnostics + diagnostics
        if delta_analysis and delta_analysis.get("explanation"):
            diagnostics.append("Trace delta: " + str(delta_analysis.get("explanation")))
            changed_vars = _to_str_list(delta_analysis.get("changed_vars"))
            if changed_vars:
                diagnostics.append("Changed variables on failing edge: " + ", ".join(changed_vars))
        if strategy_hint:
            diagnostics.append(
                "Witness strategy extracted from reachability trace: "
                + " -> ".join(strategy_hint.get("steps") or [])
            )
        if quality_issues:
            diagnostics.extend(["Quality gate: " + item.get("message", "") for item in quality_issues])
        if semantic_check_result and semantic_check_result.get("is_match") is False:
            diagnostics.append(
                "Semantic alignment check failed: "
                + str(semantic_check_result.get("summary") or "spec does not match NL intent")
            )
            diagnostics.append(
                f"Semantic re-analysis cycle: {semantic_mismatch_cycles}/{args.semantic_max_cycles}."
            )
            if semantic_mismatch_cycles > args.semantic_max_cycles:
                diagnostics.append(
                    "Semantic mismatch cycle budget exceeded; stop instead of continuing regeneration."
                )
            repair_focus = _to_str_list(semantic_check_result.get("repair_focus"))
            if repair_focus:
                diagnostics.append("Semantic repair focus: " + " | ".join(repair_focus[:5]))
        if negative_test_result and negative_test_result.get("attempted") and negative_test_result.get("passed") is False:
            diagnostics.append(
                "Negative progress test failed: "
                + str(negative_test_result.get("reason") or "model may be over-constrained")
            )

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
            if negative_test_result and negative_test_result.get("attempted") and negative_test_result.get("passed") is False:
                failed_stage = "negative_progress"
            else:
                failed_stage = "semantic_gate"

        repair_strategy = choose_repair_strategy(
            error_type,
            same_spec_streak,
            reachability,
            diagnostics=diagnostics,
            allow_scripted_policy=args.allow_scripted_policy,
        )
        if quality_issues and error_type in ("Temporal Property Violation", "Invariant Violation", "TLC Error", "Unknown Error"):
            repair_strategy = "semantic_rewrite"
        parse_phase_failed = is_parse_phase_failure(result.stdout or "", result.stderr or "")
        # Only treat a spec as "model-checkable" after an actual TLC run.
        # Precheck-blocked rounds (quality gate before TLC) must not update this base.
        if not precheck_blocked and not parse_phase_failed and error_type != "TLC_NOT_FOUND":
            last_modelcheckable_spec = final_spec
        failure_attribution = None
        if error_type is not None:
            failure_attribution = classify_failure_attribution(
                error_type,
                stdout_summary,
                stderr_summary,
                check_temporal_properties,
                quality_issues=quality_issues,
            )
            last_failure_attribution = failure_attribution
            current_repair_plan = build_repair_plan(
                round_idx=round_idx,
                error_type=error_type,
                repair_strategy=repair_strategy,
                diagnostics=diagnostics,
                quality_issues=quality_issues,
                reachability=reachability,
                strategy_hint=strategy_hint,
                delta_analysis=delta_analysis,
                verification_stages=verification_stages,
                negative_test=negative_test_result,
                failed_stage=failed_stage,
                same_spec_streak=same_spec_streak,
                failure_attribution=failure_attribution,
            )
            write_json(os.path.join(round_dir, "repair_plan.json"), current_repair_plan)
        else:
            current_repair_plan = None

        analysis_plan_path = os.path.join(round_dir, "analysis_plan.json")
        repair_plan_path = os.path.join(round_dir, "repair_plan.json")
        semantic_check_path = os.path.join(round_dir, "semantic_check.json")
        if semantic_check_result is not None:
            write_json(semantic_check_path, semantic_check_result)
        round_trace_artifacts = write_round_trace_artifacts(
            run_dir=run_dir,
            round_idx=round_idx,
            error_type=error_type,
            stats=parsed.get("stats") or {},
            trace=trace,
            trace_summary=trace_summary,
            delta_analysis=delta_analysis,
            reachability=reachability,
            verification_stages=verification_stages,
        )

        iteration_log.append(
            {
                "round": round_idx,
                "generation_source": generation_source,
                "llm_model": round_llm_model,
                "success": parsed.get("success") and error_type is None and result.exit_code == 0,
                "error_type": error_type,
                "tlc_mode": tlc_mode,
                "analysis_plan_path": os.path.relpath(analysis_plan_path, run_dir),
                "repair_plan_path": os.path.relpath(repair_plan_path, run_dir)
                if os.path.exists(repair_plan_path)
                else None,
                "semantic_check_path": os.path.relpath(semantic_check_path, run_dir)
                if semantic_check_result is not None
                else None,
                "candidate_selection_path": candidate_selection_rel,
                "spec_path": os.path.relpath(spec_path, run_dir),
                "stdout_path": os.path.relpath(stdout_path, run_dir),
                "stderr_path": os.path.relpath(stderr_path, run_dir),
                "trace_path": os.path.relpath(trace_path, run_dir) if trace_path else None,
                "trace_artifacts": round_trace_artifacts,
                "stdout_summary": stdout_summary,
                "stderr_summary": stderr_summary,
                "trace_summary": trace_summary,
                "delta_analysis": delta_analysis,
                "diagnostics": diagnostics,
                "spec_hash": spec_hash[:16],
                "same_spec_as_prev": same_spec_as_prev,
                "same_spec_streak": same_spec_streak,
                "reachability": reachability,
                "negative_test": negative_test_result,
                "verification_stages": verification_stages,
                "failed_stage": failed_stage,
                "strategy_hint": strategy_hint,
                "repair_strategy": repair_strategy,
                "analysis_plan": current_analysis_plan,
                "repair_plan": current_repair_plan,
                "parse_phase_failed": parse_phase_failed,
                "quality_issues": quality_issues,
                "semantic_check": semantic_check_result,
                "stats": parsed.get("stats"),
                "cmd": result.cmd,
                "fallback": fallback_info,
                "failure_attribution": failure_attribution,
            }
        )
        if memory_manager:
            memory_manager.record_round(
                case_id=memory_case_id,
                round_idx=round_idx,
                error_type=error_type,
                repair_strategy=repair_strategy,
                diagnostics=diagnostics,
                quality_issues=quality_issues,
                semantic_check=semantic_check_result,
            )

        final_result = {
            "success": parsed.get("success") and error_type is None and result.exit_code == 0,
            "error_type": error_type,
            "stats": parsed.get("stats"),
            "timed_out": result.timed_out,
            "exit_code": result.exit_code,
            "tlc_mode": tlc_mode,
            "fallback": fallback_info,
            "stages": verification_stages,
        }

        if final_result["success"]:
            break

        repair_base_source = "previous_round_spec"
        repair_seed_spec = final_source_spec or final_spec
        if parse_phase_failed and last_modelcheckable_spec:
            repair_seed_spec = last_modelcheckable_spec
            repair_base_source = "last_modelcheckable_spec"
            diagnostics = diagnostics + [
                "Using last model-checkable spec as repair base due to parse-phase failure."
            ]
            iteration_log[-1]["diagnostics"] = diagnostics

        last_error_info = {
            "error_type": error_type,
            "stdout_summary": stdout_summary,
            "stderr_summary": stderr_summary,
            "trace": trace,
            "trace_summary": trace_summary,
            "delta_analysis": delta_analysis,
            "diagnostics": diagnostics,
            "spec_hash": spec_hash[:16],
            "same_spec_as_prev": same_spec_as_prev,
            "same_spec_streak": same_spec_streak,
            "reachability": reachability,
            "negative_test": negative_test_result,
            "verification_stages": verification_stages,
            "failed_stage": failed_stage,
            "strategy_hint": strategy_hint,
            "repair_strategy": repair_strategy,
            "analysis_plan": current_analysis_plan,
            "repair_plan": current_repair_plan,
            "parse_phase_failed": parse_phase_failed,
            "repair_base_source": repair_base_source,
            "quality_issues": quality_issues,
            "semantic_check": semantic_check_result,
            "liveness_required": liveness_required,
            "liveness_semantics": args.liveness_semantics,
            "candidate_selection_path": candidate_selection_rel,
            "failure_attribution": failure_attribution,
        }

        if error_type == "Semantic Mismatch" and semantic_mismatch_cycles > args.semantic_max_cycles:
            break

        if error_type == "TLC_NOT_FOUND":
            break

    if llm_warning:
        assumptions = assumptions + [llm_warning]

    requirement_risks = build_requirement_risks(
        structured,
        assumptions,
        properties_catalog,
        args.check_properties,
        final_checked_spec or final_source_spec or final_spec,
        liveness_semantics=args.liveness_semantics,
    )

    verification_summary = {
        "success": final_result.get("success", False),
        "error_type": final_result.get("error_type"),
        "exit_code": final_result.get("exit_code"),
        "timed_out": final_result.get("timed_out"),
        "stats": final_result.get("stats"),
        "stages": final_result.get("stages") or [],
        "tlc_mode": final_result.get("tlc_mode"),
        "fallback": final_result.get("fallback"),
        "explanation": build_verification_explanation(
            final_result.get("success", False),
            final_result.get("error_type"),
            final_result.get("stats") or {},
            final_result.get("timed_out", False),
            args.tlc_timeout,
        ),
        "rounds": len(iteration_log),
        "semantic_cycles_used": semantic_mismatch_cycles,
        "semantic_max_cycles": args.semantic_max_cycles,
    }
    if not verification_summary["success"]:
        verification_summary["last_failure"] = last_error_info
        verification_summary["suggestions"] = build_suggestions(verification_summary.get("error_type"))
        if last_failure_attribution is not None:
            verification_summary["failure_attribution"] = last_failure_attribution

    reported_spec = final_checked_spec or final_spec
    if not verification_summary["success"] and last_modelcheckable_spec:
        reported_spec = last_modelcheckable_spec
        verification_summary["best_effort_spec_source"] = "last_modelcheckable_spec"

    memory_snapshot = None
    if memory_manager:
        memory_manager.finalize_case(
            case_id=memory_case_id,
            success=bool(verification_summary.get("success")),
            final_error=verification_summary.get("error_type"),
            iteration_log=iteration_log,
        )
        memory_snapshot = memory_manager.build_prompt_context(memory_case_id)

    compat_20260324 = _compat_20260324_enabled(args)
    workflow_stages = (
        ["analysis_plan", "generation", "precheck", "tlc_verification", "failure_analysis"]
        if compat_20260324
        else [
            "memory_retrieval",
            "analysis_plan",
            "spec_agent_generation",
            "critic_agent_selection",
            "candidate_selection",
            "local_syntax_self_heal",
            "precheck",
            "verify_safety",
            "verify_deadlock",
            "verify_liveness_or_reachability",
            "semantic_alignment_check",
            "negative_progress_test",
            "failure_analysis",
        ]
    )

    final_report = {
        "workflow": {
            "stages": workflow_stages,
            "loop_rule": (
                "if tlc/precheck failure then return to generation with repair_plan; "
                "if semantic mismatch after TLC success then return to analysis_plan and regenerate"
            ),
            "max_rounds": args.max_rounds,
            "generation_candidates": generation_candidates,
            "spec_agent_parallelism": spec_agent_parallelism,
            "multi_agent": bool(args.multi_agent),
            "critic_max_candidates": args.critic_max_candidates,
            "local_parse_heal_passes": local_parse_heal_passes,
            "semantic_max_cycles": args.semantic_max_cycles,
            "semantic_cycles_used": semantic_mismatch_cycles,
            "compat_20260324": compat_20260324,
        },
        "final_analysis_plan": current_analysis_plan,
        "last_repair_plan": current_repair_plan,
        "assumptions": assumptions,
        "properties_catalog": properties_catalog,
        "requirement_risks": requirement_risks,
        "source_language": final_source_language,
        "final_source_spec": final_source_spec or final_spec,
        "final_spec": reported_spec,
        "semantic_alignment": final_semantic_check,
        "memory": {
            "enabled": bool(memory_manager is not None),
            "case_id": memory_case_id if memory_manager else None,
            "snapshot": memory_snapshot,
            "memory_dir": meta.get("memory_dir") if memory_manager else None,
        },
        "verification_summary": verification_summary,
        "iteration_log": iteration_log,
        "structured_requirements": structured,
    }

    write_json(os.path.join(run_dir, "final_report.json"), final_report)
    logger.write_properties(properties_catalog)
    logger.write_requirement_risks(requirement_risks)
    logger.write_spec(reported_spec)
    if final_source_spec or final_spec:
        logger.write_source_spec(final_source_spec or final_spec, language=final_source_language)
    if last_tlc_result is not None:
        logger.write_tlc_output(last_tlc_result.stdout, last_tlc_result.stderr)
    logger.write_tlc_summary(verification_summary)
    if last_trace:
        logger.write_trace(last_trace)

    meta["ended_at"] = utc_now()
    meta["success"] = verification_summary.get("success")
    meta["rounds"] = len(iteration_log)
    logger.write_meta(meta)

    run_dir = classify_run_dir(
        run_dir,
        base_log_dir,
        bool(verification_summary.get("success")),
    )

    print("Final TLA+ spec:\n")
    print(final_spec)
    print("Verification summary:\n")
    print(json.dumps(verification_summary, ensure_ascii=True, indent=2))
    print("Iteration log (max 5):")
    for entry in iteration_log:
        print(
            f"- Round {entry['round']}: success={entry['success']}, "
            f"error_type={entry['error_type']}"
        )
    if not verification_summary.get("success"):
        print("\nLast failure analysis:\n")
        print(json.dumps(last_error_info, ensure_ascii=True, indent=2))
        print("\nSuggestions:\n")
        print(json.dumps(build_suggestions(verification_summary.get("error_type")), ensure_ascii=True, indent=2))
    print(f"\nRun artifacts:\n{run_dir}")

    return process_exit_code
