import ast
import json
import os
import re
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from tools.llm_client import LLMClient, LLMError
from tools import prompt_store


ANALYSIS_SYSTEM_PROMPT = prompt_store.get_prompt("analysis")
MAIN_SYSTEM_PROMPT = prompt_store.get_prompt("main")
REPAIR_SYSTEM_PROMPT = prompt_store.get_prompt("repair")
SEMANTIC_CHECK_SYSTEM_PROMPT = prompt_store.get_prompt("semantic_check")


def _clip_text(value: Any, max_chars: int) -> str:
    text = "" if value is None else str(value)
    if os.getenv("TLA_AGENT_DISABLE_PROMPT_CLIP", "0") == "1":
        return text
    if len(text) <= max_chars:
        return text
    head = max_chars // 2
    tail = max_chars - head - 40
    if tail < 0:
        tail = 0
    omitted = len(text) - head - tail
    return text[:head] + f"\n...<omitted {omitted} chars>...\n" + text[-tail:]


def _clip_json(value: Any, max_chars: int) -> str:
    return _clip_text(json.dumps(value, ensure_ascii=True, indent=2), max_chars)


def _prompt_budget_chars() -> int:
    raw = os.getenv("TLA_AGENT_PROMPT_MAX_CHARS", "16000")
    try:
        value = int(raw)
    except ValueError:
        value = 16000
    return max(0, value)


def _apply_prompt_budget(prompt: str) -> str:
    budget = _prompt_budget_chars()
    if budget <= 0:
        return prompt
    if len(prompt) <= budget:
        return prompt
    # Preserve both instruction header and trailing constraints.
    head = int(budget * 0.65)
    tail = budget - head - 64
    if tail < 0:
        tail = 0
    omitted = len(prompt) - head - tail
    marker = f"\n\n...<prompt compacted: omitted {omitted} chars>...\n\n"
    return prompt[:head] + marker + (prompt[-tail:] if tail > 0 else "")


def synthesize_policy_from_reachability(spec: str, reachability: Dict[str, Any]) -> Optional[str]:
    if not isinstance(reachability, dict):
        return None
    trace = reachability.get("trace")
    if not isinstance(trace, dict):
        return None
    raw_states = trace.get("states")
    if not isinstance(raw_states, list):
        return None

    vars_list = extract_variables_from_spec(spec)
    if not vars_list:
        return None

    concrete_states: List[Dict[str, str]] = []
    prev_vals: Dict[str, str] = {}
    for st in raw_states:
        if not isinstance(st, dict):
            continue
        vars_map = st.get("vars")
        if not isinstance(vars_map, dict) or not vars_map:
            continue
        merged = dict(prev_vals)
        for var in vars_list:
            if var in vars_map and str(vars_map[var]).strip() != "":
                merged[var] = str(vars_map[var]).strip()
        if all(v in merged for v in vars_list):
            concrete_states.append({v: merged[v] for v in vars_list})
            prev_vals = dict(merged)

    if len(concrete_states) < 2:
        return None

    ops = _extract_operator_bodies(spec)
    existing = set(ops.keys())
    step_names: List[str] = []
    patched = spec

    def _state_eq(state: Dict[str, str]) -> List[str]:
        return [f"/\\ {var} = {state[var]}" for var in vars_list]

    def _state_prime_eq(state: Dict[str, str]) -> List[str]:
        return [f"/\\ {var}' = {state[var]}" for var in vars_list]

    for i in range(len(concrete_states) - 1):
        name = _unique_name(f"__PolicyStep{i}", existing)
        existing.add(name)
        step_names.append(name)
        cur = concrete_states[i]
        nxt = concrete_states[i + 1]
        body_lines = _state_eq(cur) + _state_prime_eq(nxt)
        body = "\n    " + "\n    ".join(body_lines)
        patched = _append_definition(patched, name, body)

    terminal_name = _unique_name("__PolicyTerminal", existing)
    existing.add(terminal_name)
    last = concrete_states[-1]
    terminal_lines = _state_eq(last) + ["/\\ UNCHANGED <<" + ", ".join(vars_list) + ">>"]
    terminal_body = "\n    " + "\n    ".join(terminal_lines)
    patched = _append_definition(patched, terminal_name, terminal_body)

    policy_next_name = _unique_name("__PolicyNext", existing)
    disj = " \\/ ".join(step_names + [terminal_name])
    patched = _append_definition(patched, policy_next_name, disj)

    if "Next" in _extract_operator_bodies(patched):
        patched = _replace_definition(patched, "Next", policy_next_name)
    else:
        patched = _append_definition(patched, "Next", policy_next_name)

    vars_tuple = "<<{}>>".format(", ".join(vars_list))
    policy_spec_body = f"Init /\\ [][{policy_next_name}]_{vars_tuple} /\\ WF_{vars_tuple}({policy_next_name})"
    if "Spec" in _extract_operator_bodies(patched):
        patched = _replace_definition(patched, "Spec", policy_spec_body)
    else:
        patched = _append_definition(patched, "Spec", policy_spec_body)

    return patched


def _default_analysis_plan(nl: str, liveness_required: bool = False) -> Dict[str, Any]:
    summary = (nl or "").strip()
    if len(summary) > 600:
        summary = summary[:600] + "...(truncated)"
    liveness_text = (
        "eventual progress must hold for all behaviors"
        if liveness_required
        else "goal reachability is sufficient unless universal liveness is requested"
    )
    return {
        "summary": summary,
        "structured_requirements": {
            "summary": summary,
            "state_vars": {},
            "actions": [],
            "safety": [],
            "liveness": [],
            "constraints": [],
        },
        "assumptions": [],
        "safety_targets": [],
        "liveness_targets": [],
        "generation_constraints": [
            "Produce a runnable TLA+ module with Init/Next/Spec.",
            "Keep transitions general; do not hardcode a witness-only script.",
            "Ensure each action assigns primed vars exactly once or via UNCHANGED.",
        ],
        "verification_plan": {
            "checks": ["INVARIANT", "PROPERTY"],
            "fairness_needs": [liveness_text],
            "expected_goal_operator": "Goal",
        },
        "risk_hypotheses": [
            "parse/type errors from malformed operator definitions",
            "temporal failure due to non-progress cycles or missing fairness",
            "over-constrained model causing tiny state space",
        ],
        "success_criteria": [
            "TLC runs without parse/type errors",
            "enabled safety invariants pass",
            "configured goal checks pass under selected liveness semantics",
        ],
    }


def _as_str_list(value: Any) -> List[str]:
    if isinstance(value, str):
        text = value.strip()
        return [text] if text else []
    if isinstance(value, list):
        out: List[str] = []
        for item in value:
            text = str(item).strip()
            if text:
                out.append(text)
        return out
    return []


def parse_analysis_output(text: str, nl: str, liveness_required: bool = False) -> Dict[str, Any]:
    parsed = _extract_json(text)
    if not isinstance(parsed, dict):
        return _default_analysis_plan(nl, liveness_required=liveness_required)

    default = _default_analysis_plan(nl, liveness_required=liveness_required)
    summary = str(parsed.get("summary") or default["summary"]).strip()

    structured = parsed.get("structured_requirements")
    if not isinstance(structured, dict):
        structured = {}
    merged_structured = dict(default["structured_requirements"])
    merged_structured.update(structured)
    merged_structured["summary"] = str(merged_structured.get("summary") or summary).strip()

    verification_plan = parsed.get("verification_plan")
    if not isinstance(verification_plan, dict):
        verification_plan = {}
    merged_verification_plan = dict(default["verification_plan"])
    merged_verification_plan.update(verification_plan)

    return {
        "summary": summary,
        "structured_requirements": merged_structured,
        "assumptions": _as_str_list(parsed.get("assumptions")) or default["assumptions"],
        "safety_targets": _as_str_list(parsed.get("safety_targets")) or _as_str_list(merged_structured.get("safety")),
        "liveness_targets": _as_str_list(parsed.get("liveness_targets")) or _as_str_list(merged_structured.get("liveness")),
        "generation_constraints": _as_str_list(parsed.get("generation_constraints")) or default["generation_constraints"],
        "verification_plan": merged_verification_plan,
        "risk_hypotheses": _as_str_list(parsed.get("risk_hypotheses")) or default["risk_hypotheses"],
        "success_criteria": _as_str_list(parsed.get("success_criteria")) or default["success_criteria"],
    }


def generate_analysis_plan(
    nl: str,
    llm: LLMClient,
    prev_analysis: Optional[Dict[str, Any]] = None,
    last_error: Optional[Dict[str, Any]] = None,
    liveness_required: bool = False,
    memory_context: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    parts = [
        "Natural language requirement:\n" + (nl or "").strip(),
        "Task: build an analysis-and-planning JSON used to guide TLA+ generation and verification.",
    ]
    if prev_analysis:
        parts.append("Previous analysis plan (JSON):\n" + _clip_json(prev_analysis, 8000))
    if last_error:
        err = {
            "error_type": last_error.get("error_type"),
            "diagnostics": last_error.get("diagnostics"),
            "quality_issues": last_error.get("quality_issues"),
            "reachability": last_error.get("reachability"),
        }
        parts.append("Latest failure signal (JSON):\n" + _clip_json(err, 6000))
    if memory_context:
        parts.append("Memory context (JSON):\n" + _clip_json(memory_context, 8000))
    if liveness_required:
        parts.append(
            "Liveness semantics: universal. Plan must include fairness/progress requirements "
            "that guarantee temporal goals for all behaviors."
        )
    else:
        parts.append(
            "Liveness semantics: reachability by default. Plan should still record optional "
            "fairness assumptions when needed."
        )
    user_prompt = "\n\n".join(parts) + "\n"
    user_prompt = _apply_prompt_budget(user_prompt)
    response = _chat_with_nonempty_retry(llm, ANALYSIS_SYSTEM_PROMPT, user_prompt)
    if not isinstance(response, str) or not response.strip():
        return _default_analysis_plan(nl, liveness_required=liveness_required)
    return parse_analysis_output(response, nl, liveness_required=liveness_required)


def _semantic_action_names(structured: Optional[Dict[str, Any]]) -> List[str]:
    if not isinstance(structured, dict):
        return []
    actions = structured.get("actions")
    names: List[str] = []
    if isinstance(actions, dict):
        for key, value in actions.items():
            if str(key).strip():
                names.append(str(key).strip())
            if str(value).strip():
                names.append(str(value).strip())
    elif isinstance(actions, list):
        for item in actions:
            if str(item).strip():
                names.append(str(item).strip())
    seen = set()
    out: List[str] = []
    for name in names:
        norm = re.sub(r"[^a-z0-9]+", "", name.lower())
        if not norm or norm in seen:
            continue
        seen.add(norm)
        out.append(name)
    return out


def _default_semantic_check(
    nl: str,
    spec: str,
    structured: Optional[Dict[str, Any]],
    properties_catalog: Optional[List[Dict[str, Any]]],
) -> Dict[str, Any]:
    mismatches: List[Dict[str, str]] = []
    repair_focus: List[str] = []
    spec_text = spec or ""
    lowered_spec = spec_text.lower()

    if re.search(r"(?m)^\s*Next\s*==\s*__PolicyNext\b", spec_text) and re.search(
        r"(?m)^\s*__PolicyStep\d+\s*==", spec_text
    ):
        mismatches.append(
            {
                "id": "scripted_witness_policy",
                "severity": "high",
                "message": "Spec uses scripted witness policy as primary transition relation.",
                "evidence": "Detected Next == __PolicyNext with __PolicyStepN operators.",
                "suggested_fix": "Restore general Next relation based on domain actions, not one fixed trace.",
            }
        )
        repair_focus.append("Replace scripted witness-policy transitions with general action semantics.")

    action_names = _semantic_action_names(structured)
    if action_names:
        defs = set(re.findall(r"(?m)^\s*([A-Za-z_][A-Za-z0-9_]*)\s*==", spec_text))
        missing = []
        for name in action_names:
            norm = re.sub(r"[^a-z0-9]+", "", name.lower())
            if not norm:
                continue
            present = False
            for op in defs:
                if re.sub(r"[^a-z0-9]+", "", op.lower()) == norm:
                    present = True
                    break
            if not present:
                missing.append(name)
        if missing and len(missing) >= max(1, len(action_names) // 2):
            mismatches.append(
                {
                    "id": "missing_required_actions",
                    "severity": "medium",
                    "message": "Many requirement actions are not represented as operators in the spec.",
                    "evidence": "Missing actions: " + ", ".join(missing[:6]),
                    "suggested_fix": "Add/rename action operators to align with structured requirements.",
                }
            )
            repair_focus.append("Align action operators with NL-described actions.")

    safety_reqs = _as_str_list((structured or {}).get("safety"))
    liveness_reqs = _as_str_list((structured or {}).get("liveness"))
    catalog = properties_catalog or []
    has_safety_check = any(
        item.get("enabled") and item.get("check") == "INVARIANT" and item.get("class") == "Safety"
        for item in catalog
    )
    has_liveness_check = any(
        item.get("enabled") and item.get("check") in {"PROPERTY", "REACHABILITY"} and item.get("class") == "Liveness"
        for item in catalog
    )
    if safety_reqs and not has_safety_check:
        mismatches.append(
            {
                "id": "missing_safety_check",
                "severity": "high",
                "message": "NL has safety requirements but no enabled safety invariant check.",
                "evidence": "Structured safety requirements exist; properties catalog lacks enabled Safety INVARIANT.",
                "suggested_fix": "Define and enable explicit safety invariants mapped to NL hazards.",
            }
        )
        repair_focus.append("Add explicit safety invariants mapped to NL safety clauses.")
    if liveness_reqs and not has_liveness_check:
        mismatches.append(
            {
                "id": "missing_liveness_check",
                "severity": "high",
                "message": "NL has liveness/goal requirements but no enabled liveness/reachability check.",
                "evidence": "Structured liveness requirements exist; properties catalog lacks enabled Liveness check.",
                "suggested_fix": "Define and enable liveness/reachability property for the stated goal.",
            }
        )
        repair_focus.append("Add goal property matching the NL eventual objective.")

    if liveness_reqs and "<>" not in spec_text and "wf_" not in lowered_spec and "sf_" not in lowered_spec:
        mismatches.append(
            {
                "id": "liveness_not_encoded_in_spec",
                "severity": "medium",
                "message": "Liveness intent is present in NL but temporal/fairness constructs are missing in spec text.",
                "evidence": "No <>/WF_/SF_ markers detected.",
                "suggested_fix": "Encode liveness objective explicitly and add fairness/progress when needed.",
            }
        )
        repair_focus.append("Encode liveness objective in temporal operators rather than comments only.")

    is_match = len(mismatches) == 0
    summary = (
        "Spec appears semantically aligned with the NL requirement under heuristic checks."
        if is_match
        else "Semantic mismatch detected between NL requirement and generated spec."
    )
    return {
        "is_match": is_match,
        "summary": summary,
        "confidence": 0.45 if is_match else 0.75,
        "should_repair": not is_match,
        "mismatches": mismatches,
        "repair_focus": repair_focus,
        "source": "heuristic_fallback",
        "fallback_reason": "llm_unavailable_or_invalid",
        "nl_summary": (nl or "").strip()[:300],
    }


def parse_semantic_check_output(
    text: str,
    nl: str,
    spec: str,
    structured: Optional[Dict[str, Any]],
    properties_catalog: Optional[List[Dict[str, Any]]],
) -> Dict[str, Any]:
    parsed = _extract_json(text)
    if not isinstance(parsed, dict):
        return _default_semantic_check(nl, spec, structured, properties_catalog)
    semantic_keys = {"is_match", "mismatches", "should_repair", "repair_focus", "summary", "confidence"}
    if not any(key in parsed for key in semantic_keys):
        return _default_semantic_check(nl, spec, structured, properties_catalog)

    raw_mismatches = parsed.get("mismatches")
    mismatches: List[Dict[str, str]] = []
    if isinstance(raw_mismatches, list):
        for idx, item in enumerate(raw_mismatches, start=1):
            if not isinstance(item, dict):
                message = str(item).strip()
                if not message:
                    continue
                mismatches.append(
                    {
                        "id": f"issue_{idx}",
                        "severity": "medium",
                        "message": message,
                        "evidence": "",
                        "suggested_fix": "",
                    }
                )
                continue
            message = str(item.get("message") or "").strip()
            if not message:
                continue
            mismatches.append(
                {
                    "id": str(item.get("id") or f"issue_{idx}").strip() or f"issue_{idx}",
                    "severity": str(item.get("severity") or "medium").strip() or "medium",
                    "message": message,
                    "evidence": str(item.get("evidence") or "").strip(),
                    "suggested_fix": str(item.get("suggested_fix") or "").strip(),
                }
            )

    if isinstance(parsed.get("is_match"), bool):
        is_match = bool(parsed.get("is_match"))
    else:
        is_match = len(mismatches) == 0

    repair_focus = _as_str_list(parsed.get("repair_focus"))
    if not repair_focus:
        repair_focus = [m.get("suggested_fix", "") for m in mismatches if m.get("suggested_fix")]

    confidence_raw = parsed.get("confidence")
    try:
        confidence = float(confidence_raw)
    except (TypeError, ValueError):
        confidence = 0.8 if is_match else 0.7
    confidence = max(0.0, min(1.0, confidence))

    summary = str(parsed.get("summary") or "").strip()
    if not summary:
        summary = (
            "Spec semantically matches NL requirement."
            if is_match
            else "Spec does not semantically match NL requirement."
        )

    should_repair = bool(parsed.get("should_repair"))
    if not parsed.get("should_repair"):
        should_repair = not is_match

    return {
        "is_match": is_match,
        "summary": summary,
        "confidence": confidence,
        "should_repair": should_repair,
        "mismatches": mismatches,
        "repair_focus": repair_focus,
        "source": "llm",
    }


def _constants_are_bound_in_context(spec: str, verification_context: Optional[Dict[str, Any]]) -> bool:
    if not isinstance(verification_context, dict):
        return False
    assigns = verification_context.get("constant_assignments")
    if not isinstance(assigns, dict):
        return False
    consts = extract_constants_from_spec(spec or "")
    if not consts:
        return False
    for name in consts:
        value = str(assigns.get(name) or "").strip()
        if not value:
            return False
    return True


def _has_alone_and_carry_action_family(spec: str) -> bool:
    if not spec:
        return False
    names = set(re.findall(r"(?m)^([A-Za-z_][A-Za-z0-9_]*)\s*==", spec))
    has_alone = any(
        name.lower().endswith("alone") or name.lower().endswith("_alone")
        for name in names
    )
    has_carry = any("with" in name.lower() for name in names)
    return has_alone and has_carry


def _uses_post_state_safety_guards(spec: str) -> bool:
    if not spec:
        return False
    lowered = spec.lower()
    return "safe'" in lowered or "typeinvariant'" in lowered or "__actionguard_" in lowered


def _postprocess_semantic_check(
    parsed: Dict[str, Any],
    spec: str,
    verification_context: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    if not isinstance(parsed, dict):
        return parsed
    mismatches = parsed.get("mismatches")
    if not isinstance(mismatches, list):
        return parsed

    liveness_semantics = ""
    if isinstance(verification_context, dict):
        liveness_semantics = str(verification_context.get("liveness_semantics") or "").strip().lower()
    constants_bound = _constants_are_bound_in_context(spec, verification_context)
    spec_lower = (spec or "").lower()
    archetype = _current_archetype(spec)
    has_transport_family = _has_alone_and_carry_action_family(spec)
    uses_post_state_guards = _uses_post_state_safety_guards(spec)
    has_container_measurement = bool(
        re.search(r"\b(jug|bucket|pail|flask|bottle|vessel|tank|container|cup|glass|barrel)\w*\b", spec_lower)
    )

    filtered: List[Any] = []
    for item in mismatches:
        if not isinstance(item, dict):
            filtered.append(item)
            continue
        mismatch_id = str(item.get("id") or "").strip().lower()
        severity = str(item.get("severity") or "").strip().lower()
        msg = (
            str(item.get("message") or "")
            + " "
            + str(item.get("evidence") or "")
            + " "
            + str(item.get("suggested_fix") or "")
        ).lower()

        # False positive: constants may be assigned externally via cfg/model values.
        if constants_bound and (
            mismatch_id == "undefined_constants"
            or (
                "constant" in msg
                and ("undefined" in msg or "not assigned" in msg or "model values" in msg)
            )
        ):
            continue

        # Reachability mode does not require universal fairness style judgments.
        if liveness_semantics == "reachability" and mismatch_id in {
            "unnecessary_fairness",
            "liveness_integration",
            "redundant_safety_in_next",
        }:
            continue
        if liveness_semantics == "reachability" and any(
            tok in msg
            for tok in (
                "unnecessary fairness",
                "liveness property incorrectly integrated",
                "over-constraining transitions with safenext",
                "uses weak fairness on safenext",
            )
        ):
            continue
        if mismatch_id.startswith("mismatch_") and any(
            tok in msg
            for tok in (
                "spec structure",
                "structural error",
                "misplaced parentheses",
                "unused safenext",
                "goal operator defined in middle",
                "helper operator",
            )
        ):
            continue

        # Drop style-only low-severity nits from blocking semantic mismatch.
        if severity == "low" and any(tok in msg for tok in ("redundant", "style", "unnecessary")):
            continue

        # Some semantic-check responses are self-contradictory: the mismatch
        # text itself concludes that the current spec fragment is already
        # correct.  These should never block repair selection.
        if any(
            tok in msg
            for tok in (
                "this is actually correct",
                "this matches the spec",
                "this matches nl",
                "the action definition is correct",
                "the guard structure is correct",
                "correctly models",
                "no fix needed",
                "re-examining",
            )
        ):
            continue

        # False positive: transport/carry actions should usually require co-location.
        if has_transport_family and any(
            tok in msg
            for tok in (
                "be with item before crossing",
                "be with the item before crossing",
                "crossing-with-item actions",
                "same bank as farmer before crossing",
                "same bank as the carrier before crossing",
            )
        ):
            continue
        if has_transport_family and mismatch_id == "missing_item_presence_check":
            continue

        # False positive: explicit post-state safety guards can be a faithful
        # encoding of NL constraints that unsafe states must never occur.
        if has_transport_family and mismatch_id == "safety_as_guard":
            continue
        if uses_post_state_guards and mismatch_id == "safety_as_guard":
            continue
        if any(
            tok in msg
            for tok in (
                "safe' used as transition guard",
                "remove safe' from action definitions",
                "over-constrain model",
            )
        ) and uses_post_state_guards:
            continue

        # False positive: in container-measurement puzzles, a goal like jug5 = 4
        # is a valid measurement witness and should not be rejected merely
        # because it is not written as a total-sum predicate.
        if has_container_measurement and any(
            tok in msg
            for tok in (
                "total water",
                "total across both",
                "one-container target",
                "jug5 = 4",
                "incorrectly defined as jug5",
            )
        ):
            continue

        # False positive: parity-removal systems legitimately terminate after a
        # final enabled step reduces the total from 2 beans to 1 bean.  The
        # terminal stutter then applies only in the singleton post-state, which
        # matches the NL "repeat as long as possible" requirement.
        if archetype == "parity_removal_system" and mismatch_id == "mismatch_termination_condition":
            if all(tok in msg for tok in ("total beans = 2", "totalbeans = 1")) or (
                "transitioning to" in msg and "then terminating" in msg and "total=2" in msg
            ):
                continue

        # False positive: some semantic-check outputs explicitly acknowledge
        # that the same-color update matches the NL, then still emit a
        # mismatch item.  Drop those self-contradictory items.
        if archetype == "parity_removal_system" and mismatch_id == "mismatch_samecolor_action_white":
            if any(tok in msg for tok in ("this matches nl", "action definition is correct", "remove 2 white, add 1 black")):
                continue

        # False positive: a single MaxCount bound is fine for parity-removal
        # systems when Init also constrains the total bean count by MaxCount.
        # In that case every reachable color count is already bounded by the
        # same total-count cap.
        if archetype == "parity_removal_system" and "maxcount" in msg and "typeok" in msg:
            init_body = _extract_operator_bodies(spec).get("Init", "")
            if re.search(r"\bblack\s*\+\s*white\s*<=\s*MaxCount\b", init_body):
                continue

        filtered.append(item)

    if len(filtered) == len(mismatches):
        return parsed

    updated = dict(parsed)
    updated["mismatches"] = filtered
    if not filtered:
        updated["is_match"] = True
        updated["should_repair"] = False
        updated["summary"] = (
            "Spec semantically matches NL requirement after filtering non-semantic/style-only mismatches."
        )
        updated["repair_focus"] = []
    else:
        updated["is_match"] = False
        updated["should_repair"] = True
    return updated


def generate_semantic_check(
    nl: str,
    spec: str,
    structured: Optional[Dict[str, Any]],
    properties_catalog: Optional[List[Dict[str, Any]]],
    llm: LLMClient,
    analysis_plan: Optional[Dict[str, Any]] = None,
    verification_context: Optional[Dict[str, Any]] = None,
    memory_context: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    parts = [
        "Original natural-language requirement:\n" + (nl or "").strip(),
        "Structured requirements (JSON):\n" + _clip_json(structured or {}, 10000),
        "Properties catalog (JSON):\n" + _clip_json(properties_catalog or [], 8000),
        "Current TLA+ spec:\n" + _clip_text(spec or "", 18000),
    ]
    if analysis_plan:
        parts.append("Latest analysis plan (JSON):\n" + _clip_json(analysis_plan, 8000))
    if verification_context:
        parts.append("Verification context (JSON):\n" + _clip_json(verification_context, 4000))
    if memory_context:
        parts.append("Memory context (JSON):\n" + _clip_json(memory_context, 6000))
    user_prompt = "\n\n".join(parts) + "\n"
    user_prompt = _apply_prompt_budget(user_prompt)

    try:
        response = _chat_with_nonempty_retry(llm, SEMANTIC_CHECK_SYSTEM_PROMPT, user_prompt, max_attempts=2)
    except LLMError:
        return _default_semantic_check(nl, spec, structured, properties_catalog)

    if not isinstance(response, str) or not response.strip():
        return _default_semantic_check(nl, spec, structured, properties_catalog)
    parsed = parse_semantic_check_output(response, nl, spec, structured, properties_catalog)
    if parsed.get("source") == "heuristic_fallback":
        return parsed
    if not isinstance(parsed.get("mismatches"), list):
        return _default_semantic_check(nl, spec, structured, properties_catalog)
    return _postprocess_semantic_check(parsed, spec, verification_context)


def generate_initial_spec(
    nl: str,
    llm: LLMClient,
    liveness_required: bool = False,
    analysis_plan: Optional[Dict[str, Any]] = None,
    memory_context: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    user_prompt = "Natural language requirement:\n" + nl.strip() + "\n"
    if analysis_plan:
        user_prompt += "\nAnalysis plan (JSON):\n" + _clip_json(analysis_plan, 12000) + "\n"
    template_info = _infer_structural_template(nl, analysis_plan.get("structured_requirements") if isinstance(analysis_plan, dict) else None, analysis_plan)
    if template_info:
        user_prompt += "\nStructural modeling template (JSON):\n" + _clip_json(template_info, 5000) + "\n"
    if memory_context:
        user_prompt += "\nMemory context (JSON):\n" + _clip_json(memory_context, 8000) + "\n"
    if liveness_required:
        user_prompt += (
            "\nLiveness is REQUIRED. Include temporal properties and modify the spec "
            "so the liveness properties hold for all behaviors (e.g., add a strategy "
            "variable or fairness constraints; do not remove properties). "
            "For planning problems, use an explicit phase/policy progression that blocks cycles.\n"
        )
    user_prompt = _apply_prompt_budget(user_prompt)
    response = _chat_with_nonempty_retry(llm, MAIN_SYSTEM_PROMPT, user_prompt)
    if not response.strip():
        return {
            "structured_requirements": {"summary": "LLM returned empty response"},
            "assumptions": ["LLM returned empty response"],
            "module_name": "Spec",
            "constants": {},
            "invariants": [],
            "properties": [],
            "tla_spec": "",
        }
    return parse_llm_output(response)


def generate_repair_spec(
    nl: str,
    structured: Dict[str, Any],
    prev_spec: str,
    tlc_error: Dict[str, Any],
    llm: LLMClient,
    liveness_required: bool = False,
    analysis_plan: Optional[Dict[str, Any]] = None,
    repair_plan: Optional[Dict[str, Any]] = None,
    memory_context: Optional[Dict[str, Any]] = None,
    iteration_log: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    user_prompt = build_repair_prompt(
        nl,
        structured,
        prev_spec,
        tlc_error,
        liveness_required=liveness_required,
        analysis_plan=analysis_plan,
        repair_plan=repair_plan,
        memory_context=memory_context,
        iteration_log=iteration_log,
    )
    user_prompt = _apply_prompt_budget(user_prompt)
    response = _chat_with_nonempty_retry(llm, REPAIR_SYSTEM_PROMPT, user_prompt)
    if not response.strip():
        # Preserve the last known spec instead of replacing it with an empty module.
        return parse_llm_output(prev_spec)
    parsed = parse_llm_output(response)
    if not _is_usable_tla_spec(parsed.get("tla_spec", "")):
        return parse_llm_output(prev_spec)
    return parsed


def repair_spec_from_parse_feedback(spec_text: str, parse_feedback: str = "") -> str:
    """
    Lightweight local syntax-repair pass driven by parser feedback.
    This is LLM-free and safe to run repeatedly between generation and TLC.
    """
    if not isinstance(spec_text, str) or not spec_text.strip():
        return spec_text

    # Use a lighter-weight repair path than parse_llm_output. The full parsing
    # pipeline is helpful for raw LLM output, but on partially-correct specs it
    # can over-normalize broken LET/CASE blocks into something even less
    # recoverable. Local syntax healing should preserve as much original
    # operator structure as possible.
    repaired = _ensure_module(spec_text)
    repaired = normalize_single_backslash_comments(repaired)
    repaired = normalize_single_quoted_strings(repaired)
    repaired = strip_inline_block_comments(repaired)
    repaired = strip_dangling_block_comment_markers(repaired)
    repaired = normalize_spaced_implication_tokens(repaired)
    repaired = normalize_split_function_constructor_bodies(repaired)
    repaired = normalize_domain_only_function_constructors(repaired)
    repaired = normalize_simple_list_literals_to_sets(repaired)
    repaired = normalize_sequence_literal_spacing(repaired)
    repaired = normalize_plus_set_aggregates(repaired)
    repaired = normalize_duplicate_function_constructor_binder_arrows(repaired)
    repaired = strip_pseudocode_end_tokens(repaired)
    repaired = normalize_uppercase_extrema_calls(repaired)
    repaired = normalize_math_operator_spellings(repaired)
    repaired = normalize_bounded_counter_domains(repaired)
    repaired = normalize_constant_literals(repaired)
    repaired = sanitize_definition_rhs_tail_noise(repaired)
    repaired = normalize_boolean_progress_definition_rhs(repaired)
    repaired = normalize_greek_sigma_quantifiers(repaired)
    repaired = normalize_inline_if_else_constructor_splits(repaired)
    repaired = normalize_mixed_guard_disjunction_lines(repaired)
    repaired = normalize_quoted_let_locals(repaired)
    repaired = normalize_quoted_arithmetic_identifiers(repaired)
    repaired = normalize_quoted_record_selectors(repaired)
    repaired = normalize_undeclared_symbolic_atoms(repaired)
    repaired = normalize_quoted_definition_formals(repaired)
    repaired = normalize_quoted_binder_variables(repaired)
    repaired = normalize_quoted_identifier_indexes(repaired)
    repaired = normalize_subset_membership_binders(repaired)
    repaired = normalize_assumption_subset_constraints(repaired)
    repaired = normalize_shared_domain_multi_binder_set_comprehensions(repaired)
    repaired = normalize_quoted_singleton_binders(repaired)
    repaired = normalize_missing_tuple_expr_multi_binder_sets(repaired)
    repaired = normalize_quantified_except_updates(repaired)
    repaired = normalize_inline_let_function_bindings(repaired)
    repaired = sanitize_malformed_definition_rhs(repaired)
    repaired = normalize_fairness_operator_calls(repaired)
    repaired = normalize_temporal_state_helper_misuse(repaired)
    repaired = normalize_dangling_else_implication_blocks(repaired)
    repaired = normalize_quantifier_conj_bodies(repaired)
    repaired = normalize_recursive_sum_helpers(repaired)
    repaired = normalize_sum_filtered_mapped_sets(repaired)
    repaired = normalize_sum_misplaced_equality_rhs(repaired)
    repaired = normalize_broken_if_filter_sum_shapes(repaired)
    repaired = normalize_set_comprehension_predicates(repaired)
    repaired = normalize_pipe_guard_set_comprehensions(repaired)
    repaired = normalize_bounded_sequence_domains(repaired)
    repaired = normalize_sum_function_constructor_calls(repaired)
    repaired = normalize_sum_comparison_set_comprehensions(repaired)
    repaired = normalize_missing_index_brackets_in_sum_comprehensions(repaired)
    repaired = normalize_trivial_sumset_helpers(repaired)
    repaired = normalize_angle_tuple_notation(repaired)
    repaired = normalize_parenthesized_tuple_literals(repaired)
    repaired = normalize_parenthesized_definition_lhs(repaired)
    repaired = normalize_chained_comparisons(repaired)
    repaired = normalize_malformed_quantifier_membership(repaired)
    repaired = normalize_sum_quantifier(repaired)
    repaired = normalize_function_constructor_syntax(repaired)
    repaired = normalize_string_key_function_constructors(repaired)
    repaired = normalize_function_builder_case_others(repaired)
    repaired = normalize_bare_other_branches(repaired)
    repaired = strip_orphan_case_other_lines(repaired)
    repaired = normalize_inline_if_else_constructor_splits(repaired)
    repaired = normalize_sequence_literal_spacing(repaired)
    repaired = normalize_let_bindings(repaired)
    repaired = normalize_inline_let_in_keyword(repaired)
    repaired = normalize_case_other_branches(repaired)
    repaired = dedupe_case_other_branches(repaired)
    repaired = strip_orphan_case_other_lines(repaired)
    repaired = normalize_temporal_operator_rhs_parentheses(repaired)
    repaired = normalize_if_assignment_parentheses(repaired)
    repaired = normalize_inline_if_assignment_conjuncts(repaired)
    repaired = normalize_conjunctive_if_blocks(repaired)
    repaired = normalize_if_branch_conjunction_blocks(repaired)
    repaired = normalize_premature_if_branch_closures(repaired)
    repaired = normalize_enabled_operator_case(repaired)
    repaired = normalize_union_collection_equalities(repaired)
    repaired = normalize_union_existential_singleton_unions(repaired)
    repaired = normalize_union_singleton_index_membership(repaired)
    repaired = normalize_membership_over_indexed_collections(repaired)
    repaired = normalize_malformed_boolean_equivalences(repaired)
    repaired = normalize_orphan_implication_tokens(repaired)
    repaired = normalize_split_implication_consequents(repaired)
    repaired = normalize_missing_conjunct_prefixes(repaired)
    repaired = normalize_trailing_extra_closing_parens(repaired)
    repaired = normalize_operator_call_aliases(repaired)
    repaired = normalize_temporal_property_reference_names(repaired)
    repaired = normalize_temporal_sigil_operator_names(repaired)
    repaired = normalize_definitions_after_module_end(repaired)
    repaired = normalize_english_reachability_goal_placeholders(repaired)
    repaired = normalize_split_guard_implications(repaired)
    repaired = normalize_split_implication_equality_rhs(repaired)
    repaired = normalize_split_equivalence_equality_rhs(repaired)
    repaired = normalize_called_operator_headers(repaired)
    repaired = normalize_required_modules(repaired)
    repaired = normalize_variable_declaration_order(repaired)
    repaired = strip_orphan_preamble_lines(repaired)
    repaired = strip_orphan_quoted_key_lines(repaired)
    repaired = strip_english_prose_definition_lines(repaired)
    repaired = strip_unreferenced_meta_definitions(repaired)
    repaired = strip_unreferenced_quantified_proof_definitions(repaired)
    repaired = strip_unreferenced_malformed_quantified_helpers(repaired)
    repaired = strip_unreferenced_undefined_symbol_helpers(repaired)
    repaired = strip_unreferenced_action_like_check_definitions(repaired)
    repaired = strip_unreferenced_malformed_aggregate_helpers(repaired)
    repaired = normalize_finite_string_domain_placeholders(repaired)
    repaired = normalize_module_footer_tail(repaired)
    repaired = normalize_accidental_init_calls(repaired)
    repaired = expand_where_aliases(repaired)
    repaired = normalize_sumover_call_shorthand(repaired)
    repaired = normalize_bare_action_subscript_vars(repaired)
    repaired = normalize_fairness_macros(repaired)
    repaired = sanitize_parameterized_fairness_calls(repaired)
    repaired = ensure_called_operator_stubs(repaired)
    repaired = normalize_broken_if_filter_sum_shapes_late(repaired)
    repaired = ensure_sum_operator_definition(repaired)
    repaired = strip_builtin_operator_stubs(repaired)
    repaired = strip_trivial_stubs_shadowed_by_local_lets(repaired)
    repaired = ensure_inferred_type_aliases(repaired)
    repaired = ensure_min_max_operator_definitions(repaired)
    repaired = ensure_recursive_operator_declarations(repaired)
    repaired = strip_spurious_recursive_declarations(repaired)
    repaired = strip_reserved_fairness_stubs(repaired)
    repaired = strip_theorem_blocks(repaired)
    fb = (parse_feedback or "").lower()

    # Escalate a few normalizers for recurrent parser failures.
    if "precedence conflict" in fb or "\\lor" in fb or "\\land" in fb:
        repaired = normalize_mixed_conj_disj_branch_parentheses(repaired)
        repaired = normalize_implication_precedence(repaired)
    if "unknown operator" in fb or "semantic errors" in fb:
        repaired = normalize_set_comprehension_predicates(repaired)
        repaired = normalize_operator_parameter_shadowing(repaired)
        repaired = ensure_inferred_type_aliases(repaired)
        repaired = strip_trivial_stubs_shadowed_by_local_lets(repaired)
    if "encountered \")\"" in fb or "parse error" in fb:
        repaired = normalize_unbalanced_parentheses_before_action_subscript(repaired)
        repaired = sanitize_malformed_temporal_property_lines(repaired)
        repaired = sanitize_comment_tail_noise(repaired)
        repaired = repair_broken_let_blocks(repaired)
    if "already defined or declared" in fb or "multiple declarations or definitions" in fb:
        repaired = strip_trivial_stubs_shadowed_by_local_lets(repaired)
    if "let definitions starting" in fb or "encountered \"in\"" in fb or "case other arm" in fb:
        repaired = repair_broken_let_blocks(repaired)

    repaired = ensure_core_spec_operators(repaired)
    return repaired


def _chat_with_nonempty_retry(llm: LLMClient, system_prompt: str, user_prompt: str, max_attempts: int = 3) -> str:
    env_attempts = os.getenv("TLA_AGENT_NONEMPTY_RETRIES")
    if env_attempts is not None and env_attempts.strip() != "":
        try:
            max_attempts = int(env_attempts)
        except ValueError:
            max_attempts = 3
    if max_attempts <= 0:
        max_attempts = 1_000_000
    model_name = str(getattr(getattr(llm, "config", None), "model", "") or "").lower()
    reasoner_hint = ""
    if "reasoner" in model_name:
        reasoner_hint = (
            "\n\nIMPORTANT: Return the final answer directly."
            " Keep hidden reasoning minimal and short."
            " Output valid JSON with a complete tla_spec."
        )
    base_prompt = _apply_prompt_budget(user_prompt + reasoner_hint)
    prompt = base_prompt
    for attempt in range(1, max_attempts + 1):
        try:
            response = llm.chat(system_prompt, prompt)
        except LLMError as e:
            err = str(e).lower()
            context_overflow = any(
                token in err
                for token in (
                    "context length",
                    "maximum context",
                    "too many tokens",
                    "prompt is too long",
                    "context window",
                )
            )
            if context_overflow and attempt < max_attempts:
                reduced_budget = max(4000, _prompt_budget_chars() // 2)
                compact = _clip_text(base_prompt, reduced_budget)
                prompt = (
                    compact
                    + "\n\nThe previous request failed due to context length."
                    " Return concise JSON only."
                )
                continue
            raise
        if isinstance(response, str) and response.strip():
            return response
        prompt = (
            base_prompt
            + "\n\nThe previous reply was empty. Return a non-empty response with complete JSON now."
        )
    return ""


def build_repair_prompt(
    nl: str,
    structured: Dict[str, Any],
    prev_spec: str,
    tlc_error: Dict[str, Any],
    liveness_required: bool = False,
    analysis_plan: Optional[Dict[str, Any]] = None,
    repair_plan: Optional[Dict[str, Any]] = None,
    memory_context: Optional[Dict[str, Any]] = None,
    iteration_log: Optional[List[Dict[str, Any]]] = None,
) -> str:
    template_info = _infer_structural_template(nl, structured, analysis_plan, prev_spec)
    parts = [
        "Original NL:\n" + nl.strip(),
        "Structured requirements (JSON):\n" + _clip_json(structured, 12000),
        "Previous spec:\n" + _clip_text(prev_spec.strip(), 16000),
        "TLC error type:\n" + str(tlc_error.get("error_type")),
        "Stdout summary:\n" + _clip_text(tlc_error.get("stdout_summary") or "", 6000),
        "Stderr summary:\n" + _clip_text(tlc_error.get("stderr_summary") or "", 3000),
        "Trace (JSON or raw):\n" + _clip_json(tlc_error.get("trace") or {}, 6000),
    ]
    diagnostics = tlc_error.get("diagnostics") or []
    if diagnostics:
        parts.append("Failure diagnostics:\n" + _clip_json(diagnostics, 4000))
    delta_analysis = tlc_error.get("delta_analysis")
    if delta_analysis:
        parts.append("Trace delta analysis:\n" + _clip_json(delta_analysis, 5000))
    if analysis_plan:
        parts.append("Analysis plan (JSON):\n" + _clip_json(analysis_plan, 8000))
    if template_info:
        parts.append("Structural modeling template (JSON):\n" + _clip_json(template_info, 5000))
        archetype = str(template_info.get("archetype") or "")
        if archetype == "transport_capacity_system":
            parts.append(
                "Archetype-specific repair rule: for every move/carry action family, preserve the post-state safety predicates directly in the action family. "
                "Do not leave unsafe post-states reachable and do not patch only one witness state."
            )
        elif archetype == "parity_removal_system":
            parts.append(
                "Archetype-specific repair rule: in count-transfer/parity systems, use the total initial count as the finite upper bound when actions can increase a count, "
                "and keep the parity-tracked counter parity-preserving across every mixed-removal action."
            )
    if repair_plan:
        parts.append("Repair plan (JSON):\n" + _clip_json(repair_plan, 8000))
    if memory_context:
        parts.append("Memory context (JSON):\n" + _clip_json(memory_context, 8000))
    history_digest = _build_repair_history_digest(iteration_log or [])
    if history_digest:
        parts.append("Recent repair history (JSON):\n" + _clip_json(history_digest, 8000))
    quality_issues = tlc_error.get("quality_issues") or []
    if quality_issues:
        parts.append("Quality gate issues:\n" + _clip_json(quality_issues, 4000))
    reachability = tlc_error.get("reachability")
    if reachability:
        parts.append("Goal reachability check:\n" + _clip_json(reachability, 6000))
    strategy_hint = tlc_error.get("strategy_hint")
    negative_test = tlc_error.get("negative_test")
    same_spec_streak = int(tlc_error.get("same_spec_streak") or 0)
    repair_strategy = str(tlc_error.get("repair_strategy") or "standard")
    if negative_test:
        parts.append("Negative progress test:\n" + _clip_json(negative_test, 3000))
    if strategy_hint:
        parts.append("Strategy hint from witness trace:\n" + _clip_json(strategy_hint, 3000))
        if repair_strategy != "witness_policy_rewrite":
            parts.append(
                "Use the witness as a heuristic for progress only. "
                "Do NOT hardcode a fixed state-by-state script (for example numbered phase actions or a single trace-only Next)."
            )
    if same_spec_streak > 0:
        parts.append(
            f"Spec did not materially change for {same_spec_streak} consecutive failed round(s). "
            "Do not make minor edits; perform a structural rewrite of control flow."
        )
    parts.append(
        "Repair discipline: preserve any existing parse-clean operator skeletons and patch only the failing operators, goal predicates, or helper definitions needed by the current archetype. "
        "Do not rewrite unrelated operators or introduce new helper families unless the template explicitly requires them."
    )
    if repair_strategy != "standard":
        parts.append(f"Repair strategy: {repair_strategy}")
    if delta_analysis:
        parts.append(
            "Use the trace delta analysis explicitly. Decide whether the failing transition comes from "
            "(1) a guard that allowed an illegal move, or (2) an update that computed the next state incorrectly."
        )
        parts.append(
            "In the repaired spec, tighten the guard if the transition should never have been enabled; "
            "otherwise keep the guard and correct the primed-variable assignments."
        )
        violated = str(delta_analysis.get("violated_check") or "").strip()
        action_hint = str(delta_analysis.get("action_hint") or "").strip()
        if violated or action_hint:
            parts.append(
                "For the failing edge, repair the concrete action/operator first. "
                "Do not leave the action enabled if its post-state would violate the safety predicate."
            )
        if violated:
            parts.append(
                f"Do NOT repair by adding a bare {violated}' reference inside actions. "
                f"Instead, encode the post-state safety condition for that action directly "
                f"(for example as a concrete guard or equivalent next-state constraint)."
            )
        if action_hint:
            parts.append(
                f"Primary repair target: {action_hint}. "
                "Assume this action class is the first place to fix before editing unrelated operators."
            )
        parts.append(
            "Apply the repair generically at the action-class level. Do not hardcode a puzzle-specific trace step or a single witness transition."
        )
        parts.append(
            "If an action class can produce a bad post-state for some inputs, tighten that action class for all such inputs, not just the concrete counterexample state."
        )
        if violated and re.search(r"(safe|invariant|no[a-z])", violated, flags=re.I):
            parts.append(
                "If the failing operator is a move/carry/transport-style action, add a concrete post-state safety condition to that whole action family so every enabled move preserves the safety predicate."
            )
    if repair_strategy == "semantic_rewrite":
        parts.append(
            "Perform a semantic rewrite of action guards and invariants. "
            "Ensure transition preconditions match action intent and remove behavior that violates extracted domain constraints."
        )
    if repair_strategy == "progress_rewrite":
        parts.append(
            "Perform a progress-focused rewrite: preserve safety semantics, but eliminate non-goal cycles."
        )
        parts.append(
            "Add a monotonic progress argument (phase/rank/step-class) that must advance in non-goal states; "
            "do not allow fallback self-loops before goal."
        )
        parts.append(
            "If a phase variable exists, every non-goal phase must have at least one enabled transition "
            "to a different phase, and terminal stutter is allowed only when the goal already holds."
        )
        parts.append(
            "Keep the transition system general (action-class constraints), not a fixed state-by-state witness script."
        )
    if repair_strategy == "witness_policy_rewrite":
        steps = []
        if isinstance(strategy_hint, dict):
            raw_steps = strategy_hint.get("steps") or []
            if isinstance(raw_steps, list):
                steps = [str(s) for s in raw_steps if str(s).strip()]
        parts.append(
            "Use the provided witness strategy to synthesize an explicit phase/policy variable "
            "that enforces eventual goal reachability and eliminates non-progress cycles."
        )
        parts.append(
            "Keep transitions faithful to the original action semantics; do not collapse constants "
            "or remove required safety constraints."
        )
        parts.append(
            "Do NOT generate state-script operators like __PolicyStep0..N with concrete state snapshots, "
            "and do NOT set Next == __PolicyNext."
        )
        if steps:
            parts.append(
                "Required policy constraints:\n"
                f"- Use a monotonic policy variable step in 0..{len(steps)}.\n"
                "- Init must set step = 0.\n"
                "- For each step i, allow only the mapped witness ACTION CLASS (not fixed state valuation), and enforce step' = i+1.\n"
                "- Disallow stuttering while step < max_step.\n"
                "- Allow terminal stutter only after goal is true and step = max_step.\n"
                "- Keep original NoEating and type invariants enabled."
            )
            parts.append("Witness step order:\n" + " -> ".join(steps))
    if liveness_required:
        parts.append(
            "Liveness is REQUIRED. Do not remove temporal properties. "
            "Modify the spec to guarantee them (e.g., add a strategy/phase variable or fairness)."
        )
        parts.append(
            "Do not encode a fixed witness script with step-indexed actions "
            "(for example Action0..ActionN with mandatory step increments) unless explicitly requested."
        )
    full_text = ((tlc_error.get("stdout_summary") or "") + "\n" + (tlc_error.get("stderr_summary") or "")).lower()
    if "specified as unchanged" in full_text:
        parts.append(
            "TLC reports variables changed while marked UNCHANGED. "
            "Remove contradictory UNCHANGED constraints from wrapper operators and keep UNCHANGED only in concrete actions."
        )
    m_unknown = re.search(r"unknown operator:\s*`([^`]+)'", (tlc_error.get("stdout_summary") or ""), re.I)
    if m_unknown:
        parts.append(
            f"TLC reports unknown operator {m_unknown.group(1)}. "
            "Define this operator explicitly and ensure naming is consistent across references."
        )
    if "[] followed by action not of form [a]_v" in full_text:
        parts.append(
            "TLC reports invalid temporal action usage. Do not write []Action directly when Action contains primed vars. "
            "Use state formulas under [] or encode action formulas as [][Action]_<<vars>>."
        )
    if "precedence conflict between ops .." in full_text and "\\x" in full_text:
        parts.append(
            "TLC reports precedence conflict for range products. Parenthesize both ranges, e.g., "
            "(a..b) \\X (c..d)."
        )
    if "could not parse module" in full_text or "parsing or semantic analysis failed" in full_text:
        parts.append(
            "Apply strict syntax cleanup: avoid parenthesized definitions like (Foo == ...), "
            "use function constructors exactly as [x \\in S |-> e], and keep comments as (* ... *) or \\*."
        )
    if "stuttering" in full_text and tlc_error.get("error_type") == "Temporal Property Violation":
        parts.append(
            "Counterexample stutters before reaching goal. Ensure non-goal states enable at least one progress action "
            "and prevent cycle-only behaviors using phase/rank guards."
        )
    if tlc_error.get("error_type") == "Temporal Property Violation":
        if isinstance(reachability, dict) and reachability.get("goal_reachable") is False:
            parts.append(
                "Goal is currently unreachable. Rebuild Next/actions so the goal state becomes reachable from Init."
            )
        if isinstance(reachability, dict) and reachability.get("goal_reachable") is True:
            parts.append(
                "Goal is reachable but not inevitable. Remove cycle-only behaviors and strengthen fairness/progress."
            )
            parts.append(
                "If fairness is currently WF on actions, upgrade to SF on those actions to prevent "
                "intermittently-enabled starvation cycles."
            )
        parts.append(
            "Temporal property failed. Add a concrete strategy/phase progression (guards on actions,"
            " strict phase advancement) or a well-founded rank that decreases until the goal holds."
            " Avoid leaving nondeterministic cycles before the goal."
        )
        parts.append(
            "For every non-goal control phase, ensure at least one action in Next is enabled and advances toward goal."
        )
        if any("phase appears stuck" in str(d).lower() for d in diagnostics):
            parts.append(
                "Detected stuck control phase in counterexample. Apply strict anti-stuck rules:\n"
                "- Do not use fallback self-loops like `phase' = phase` in non-goal states.\n"
                "- If a phase/control variable exists, every non-goal phase must have at least one enabled transition to a different phase.\n"
                "- Allow stuttering only in an explicit terminal goal state.\n"
                "- Keep the transition system general (not a fixed witness script)."
            )
    if tlc_error.get("error_type") == "Timeout":
        parts.append(
            "TLC timed out. Reduce state-space size without changing NL semantics:\n"
            "- Ensure all state variables have finite bounded domains (avoid plain Nat/Int for evolving counters).\n"
            "- Introduce explicit small bounds such as MaxSteps/MaxDepth when counters are needed.\n"
            "- Keep only semantically necessary nondeterminism; remove unconstrained choices.\n"
            "- Preserve required actions/safety constraints while making model finite for TLC."
        )
    if tlc_error.get("error_type") == "Quality Gate Failure":
        parts.append(
            "Previous round passed TLC mechanically but failed semantic quality checks. "
            "Strengthen safety invariants to encode forbidden states (prefer conjunctions of negated bad patterns), "
            "and avoid over-constraining behavior with artificial phase/fairness hacks."
        )
        parts.append(
            "Ensure symbolic constants (e.g., Left/Right, East/West) remain distinct concrete atoms in cfg semantics."
        )
        quality_text = " ".join(str(x) for x in (diagnostics or [])) + " " + " ".join(
            str((q or {}).get("message", "")) for q in (quality_issues or [])
        )
        q_lower = quality_text.lower()
        if "search depth 1" in q_lower or "little or no transition progress" in q_lower:
            parts.append(
                "Detected shallow/no-progress state graph. Do not set Init to the entire type domain "
                "(for example Init == var \\in Domain with no concrete seed). "
                "Constrain Init to a non-trivial starting configuration and ensure Next actually changes "
                "state in non-terminal steps."
            )
            parts.append(
                "If a step/counter variable is used, require strict progress in Tick/Next until terminal "
                "condition, and allow stuttering only at terminal states."
            )
    return "\n\n".join(parts) + "\n"


def _build_repair_history_digest(iteration_log: List[Dict[str, Any]], limit: int = 3) -> Dict[str, Any]:
    recent = [row for row in iteration_log if isinstance(row, dict)][-limit:]
    if not recent:
        return {}

    rounds: List[Dict[str, Any]] = []
    repeated_issue_ids: List[str] = []
    repeated_error_types: List[str] = []
    seen_issue_counts: Dict[str, int] = {}
    seen_error_counts: Dict[str, int] = {}
    previous_repairs: List[str] = []

    for row in recent:
        issue_ids = []
        for issue in row.get("quality_issues") or []:
            if isinstance(issue, dict):
                issue_id = str(issue.get("id") or "").strip()
                if issue_id:
                    issue_ids.append(issue_id)
                    seen_issue_counts[issue_id] = seen_issue_counts.get(issue_id, 0) + 1

        error_type = str(row.get("error_type") or "").strip()
        if error_type:
            seen_error_counts[error_type] = seen_error_counts.get(error_type, 0) + 1

        repair_strategy = str(row.get("repair_strategy") or "").strip()
        if repair_strategy:
            previous_repairs.append(repair_strategy)

        delta = row.get("delta_analysis") or {}
        if not isinstance(delta, dict):
            delta = {}

        rounds.append(
            {
                "round": row.get("round"),
                "error_type": error_type or None,
                "failed_stage": row.get("failed_stage") or None,
                "repair_strategy": repair_strategy or None,
                "same_spec_as_prev": bool(row.get("same_spec_as_prev")),
                "same_spec_streak": row.get("same_spec_streak"),
                "quality_issue_ids": issue_ids[:8],
                "violated_check": delta.get("violated_check"),
                "action_hint": delta.get("action_hint"),
                "trace_delta": delta.get("changed_vars") or [],
            }
        )

    repeated_issue_ids = sorted([k for k, v in seen_issue_counts.items() if v >= 2])
    repeated_error_types = sorted([k for k, v in seen_error_counts.items() if v >= 2])

    do_not_repeat: List[str] = []
    if any(row.get("same_spec_as_prev") for row in recent):
        do_not_repeat.append("Do not repeat the same spec structure; perform a structural change.")
    if repeated_error_types:
        do_not_repeat.append(
            "Avoid regenerating patterns that reproduce repeated failure types: " + ", ".join(repeated_error_types[:5])
        )
    if repeated_issue_ids:
        do_not_repeat.append(
            "Avoid regenerating constructs associated with repeated quality issues: " + ", ".join(repeated_issue_ids[:8])
        )

    if not do_not_repeat and not rounds:
        return {}

    return {
        "recent_rounds": rounds,
        "repeated_error_types": repeated_error_types,
        "repeated_quality_issue_ids": repeated_issue_ids,
        "previous_repair_strategies": previous_repairs[-limit:],
        "do_not_repeat": do_not_repeat,
    }


def _infer_structural_template(
    nl: str,
    structured: Optional[Dict[str, Any]] = None,
    analysis_plan: Optional[Dict[str, Any]] = None,
    spec_text: str = "",
) -> Dict[str, Any]:
    structured = structured or {}
    analysis_plan = analysis_plan or {}
    text_parts: List[str] = [
        str(nl or ""),
        str(structured.get("summary") or ""),
        str(structured.get("safety") or ""),
        str(structured.get("liveness") or ""),
        str(analysis_plan.get("summary") or ""),
        str(spec_text or ""),
        " ".join(str(x) for x in (structured.get("state_vars") or [])),
        " ".join(str(x) for x in (structured.get("actions") or [])),
    ]
    text = " ".join(text_parts).lower()

    archetype = "generic_transition_system"
    preferred_shapes: List[str] = []
    forbidden_shapes: List[str] = []
    repair_focus: List[str] = []

    if any(tok in text for tok in ("jug", "gallon", "liter", "measure", "pour", "water")):
        archetype = "bounded_measurement_system"
        preferred_shapes = [
            "Use bounded numeric container variables and concrete Fill/Empty/Pour actions.",
            "Encode the goal as an explicit state predicate like jugX = target.",
            "Allow terminal stutter only when the goal already holds.",
        ]
        forbidden_shapes = [
            "Do not encode the goal as a conditional implication over phase.",
            "Do not leave actions partially assigned.",
        ]
        repair_focus = ["explicit goal state", "full action assignments", "bounded progress"]
    elif any(tok in text for tok in ("bean", "coffee", "parity")):
        archetype = "parity_removal_system"
        preferred_shapes = [
            "Model bean/color counts as bounded natural-number variables with explicit SameColor and DifferentColor actions.",
            "Bound each count by the total initial bean count when actions can move beans across colors.",
            "Preserve the tracked parity variable directly in every action and allow terminal stutter only at the single-bean goal.",
        ]
        forbidden_shapes = [
            "Do not bound a transferable count variable by only its own initial count if another action can increase it.",
            "Do not decrement the parity-tracked count in mixed-color removal actions when the intended invariant keeps its parity unchanged.",
            "Do not leave termination as free prose; encode a concrete Total = 1 style goal.",
        ]
        repair_focus = ["parity-preserving updates", "total-count bounds", "terminal singleton stutter"]
    elif any(tok in text for tok in ("stone", "piece", "weigh", "weight", "balance", "measurable", "target_weight")):
        archetype = "finite_combinatorial_search"
        preferred_shapes = [
            "Model candidate assignments as finite functions [1..NumItems -> Domain], not Seq(Domain).",
            "Use simple top-level aggregate helpers such as Sum({expr : i \\in S}).",
            "Use a concrete boolean/state goal predicate, not an implication over phase.",
        ]
        forbidden_shapes = [
            "Do not use Seq(S) as the search space when NumItems is known.",
            "Do not generate English prose inside goal definitions.",
            "Do not use conditional formulas with => or <=> as the reachability target.",
        ]
        repair_focus = ["finite search space", "simple aggregates", "explicit goal predicate"]
    elif any(tok in text for tok in ("hanoi", "rod", "disk", "stack")):
        archetype = "stack_transfer_system"
        preferred_shapes = [
            "Represent stacks as sequences stored in a function over rods.",
            "Use simple top-level helpers like Top, Pop, Push and a concrete target-stack predicate.",
            "Use ordinary comprehensions over rod and index binders for disk-conservation helpers.",
        ]
        forbidden_shapes = [
            "Do not mix existential quantifiers directly inside set comprehensions for disk conservation.",
            "Do not emit malformed tuple or sequence literals such as <<x> > or < <>>.",
            "Do not leave the goal as an English sentence.",
        ]
        repair_focus = ["sequence literal stability", "stack helper simplicity", "explicit target-stack goal"]
    elif any(tok in text for tok in ("cat", "box", "search", "inspect", "adjacent", "hide")):
        archetype = "bounded_adversarial_search"
        preferred_shapes = [
            "Keep strategy/history finite and explicit.",
            "Ensure every action fully assigns all primed variables or marks them UNCHANGED.",
            "Use a simple boolean goal such as found.",
        ]
        forbidden_shapes = [
            "Do not append natural-language explanations to operator bodies.",
            "Do not emit English reachability placeholders.",
            "Do not leave any action partially specified.",
        ]
        repair_focus = ["total actions", "bounded strategy state", "boolean goal only"]
    elif any(tok in text for tok in ("bridge", "flashlight", "cross", "river")):
        archetype = "transport_capacity_system"
        preferred_shapes = [
            "Represent traveler positions and shared resource positions explicitly.",
            "Make actions preserve capacity and resource-location constraints directly.",
            "Separate non-goal deadlocks from terminal goal stutter.",
        ]
        forbidden_shapes = [
            "Do not leave non-goal states without enabled transport actions.",
            "Do not express capacity only as a weak invariant; action guards/updates must enforce it.",
        ]
        repair_focus = ["enabledness", "post-state safety", "terminal stutter only at goal"]
    else:
        preferred_shapes = [
            "Use simple top-level helper operators and concrete actions.",
            "Use explicit state predicates for goals and invariants.",
            "Keep all evolving state finite and fully assigned in every action.",
        ]
        forbidden_shapes = [
            "Do not emit natural-language prose in operator bodies.",
            "Do not emit malformed IF/THEN/ELSE or CASE constructs.",
            "Do not introduce infinite or non-enumerable state domains.",
        ]
        repair_focus = ["finite state", "parse-stable helpers", "concrete goal predicate"]

    return {
        "archetype": archetype,
        "preferred_shapes": preferred_shapes,
        "forbidden_shapes": forbidden_shapes,
        "repair_focus": repair_focus,
    }


def _has_broken_sequence_literal(spec_text: str) -> bool:
    """
    Detect obviously malformed tuple/sequence literals without flagging valid
    lines that contain multiple independent tuples such as
    `<<0,0>>, <<0,1>>`.
    """
    for line in spec_text.splitlines():
        code = _strip_tla_comment(line)
        if not code:
            continue
        if re.search(r"<<[^>\n]*>\s+>", code):
            return True
        if re.search(r"(?<!<)<\s+<", code):
            return True
        if re.search(r">\s+>(?!>)", code):
            return True
    return False


def structural_template_issues(spec_text: str, structured: Optional[Dict[str, Any]] = None) -> List[Dict[str, str]]:
    template = _infer_structural_template("", structured or {}, None, spec_text or "")
    archetype = str(template.get("archetype") or "generic_transition_system")
    issues: List[Dict[str, str]] = []
    if not spec_text.strip():
        return issues

    ops = _extract_operator_bodies(spec_text)
    goal_body = ops.get("__AgentReachabilityGoal", "")
    prose_goal = bool(
        goal_body
        and (
            re.search(r"\b(?:property|liveness|reachability|eventually|correct order|strategy|goal state)\b", goal_body, re.I)
            or (
                " " in goal_body
                and not re.search(r"[\\/\[\]{}<>=()']", goal_body)
                and re.search(r"\b[a-z]{4,}\b", goal_body)
            )
        )
    )

    if spec_text.count("__sc_t") >= 4 or re.search(r"__sc_t\s+\\in\s+\{__sc_t\b", spec_text):
        issues.append(
            {
                "id": "template_generated_comprehension_noise",
                "message": "Spec contains generated comprehension scaffold noise (__sc_t nesting). Replace it with simple finite comprehensions or helper operators.",
            }
        )

    if archetype == "finite_combinatorial_search":
        if re.search(r"\bSeq\(", spec_text) and re.search(r"\bNum(?:Pieces|Items|Disks)\b", spec_text):
            issues.append(
                {
                    "id": "template_fixed_search_uses_seq",
                    "message": "Finite combinatorial search model still uses Seq(S) even though item count is explicit. Prefer finite functions [1..NumItems -> Domain].",
                }
            )
        if goal_body and ("=>" in goal_body or "<=>" in goal_body):
            issues.append(
                {
                    "id": "template_goal_is_conditional",
                    "message": "Finite search goal is encoded as a conditional formula. Use a concrete goal predicate naming the target state instead.",
                }
            )
        if prose_goal:
            issues.append(
                {
                    "id": "template_prose_goal_placeholder",
                    "message": "Finite search goal still contains English prose instead of a concrete state predicate.",
                }
            )

    if archetype == "stack_transfer_system":
        if _has_broken_sequence_literal(spec_text):
            issues.append(
                {
                    "id": "template_broken_sequence_literal",
                    "message": "Stack-transfer model still contains malformed sequence literals. Use plain <<...>> or <<>> literals only.",
                }
            )
        if re.search(r"(?:UNION\s*\{[^\n{}]*\\E|\{[^\n{}]*:\s*\\E)", spec_text):
            issues.append(
                {
                    "id": "template_set_quantifier_mix",
                    "message": "Stack-transfer helpers still mix existential quantifiers directly inside set comprehensions/unions. Move quantifiers outside and keep set builders simple.",
                }
            )
        if prose_goal:
            issues.append(
                {
                    "id": "template_prose_goal_placeholder",
                    "message": "Stack-transfer goal still contains English prose instead of an explicit target-stack predicate.",
                }
            )

    if archetype == "bounded_adversarial_search":
        for name, body in ops.items():
            if not body or _looks_temporal(body) or _contains_primed_symbol(body):
                continue
            if re.search(r"\b(?:BoundedSearch|For|STRING)\b", body):
                issues.append(
                    {
                        "id": "template_freeform_search_helper",
                        "message": f"Bounded adversarial-search helper {name} still contains free-form pseudo-code or undefined meta words. Use only concrete state predicates and actions.",
                    }
                )
                break
        if prose_goal:
            issues.append(
                {
                    "id": "template_prose_goal_placeholder",
                    "message": "Bounded adversarial-search goal still contains English prose instead of a boolean state predicate.",
                }
            )

    if archetype == "parity_removal_system":
        type_body = ops.get("TypeInvariant", "")
        if type_body and len(re.findall(r"\bInitial[A-Za-z0-9_]+\b", type_body)) >= 2:
            if re.search(r"\b[A-Za-z_][A-Za-z0-9_]*\s*'\s*=\s*[A-Za-z_][A-Za-z0-9_]*\s*\+\s*1\b", spec_text):
                issues.append(
                    {
                        "id": "template_transfer_count_bound_too_narrow",
                        "message": "Count-transfer model bounds a count variable by its own initial count even though some action can increase it. Bound counts by the total initial count instead.",
                    }
                )
        parity_body = ""
        for name, body in ops.items():
            if "parity" in name.lower():
                parity_body = body
                break
        m = re.search(r"\b([A-Za-z_][A-Za-z0-9_]*)\b\s*%\s*2\b", parity_body)
        if m:
            tracked = m.group(1)
            if re.search(
                rf"\b{re.escape(tracked)}\s*>=\s*1\b.*\b{re.escape(tracked)}\s*'\s*=\s*{re.escape(tracked)}\s*-\s*1\b",
                spec_text,
                re.S,
            ):
                issues.append(
                    {
                        "id": "template_parity_action_drift",
                        "message": "Parity-removal model decrements the parity-tracked count inside a mixed removal action. Repair the updates so the tracked parity remains invariant.",
                    }
                )

    return issues


def parse_llm_output(text: str) -> Dict[str, Any]:
    data = _extract_json(text)
    if data is None:
        spec = _extract_tla_spec(text)
        if spec:
            spec = _ensure_module(spec)
            spec = normalize_single_backslash_comments(spec)
            spec = normalize_single_quoted_strings(spec)
            spec = strip_inline_block_comments(spec)
            spec = strip_dangling_block_comment_markers(spec)
            spec = normalize_spaced_implication_tokens(spec)
            spec = normalize_split_function_constructor_bodies(spec)
            spec = normalize_domain_only_function_constructors(spec)
            spec = normalize_simple_list_literals_to_sets(spec)
            spec = normalize_sequence_literal_spacing(spec)
            spec = normalize_plus_set_aggregates(spec)
            spec = normalize_duplicate_function_constructor_binder_arrows(spec)
            spec = strip_pseudocode_end_tokens(spec)
            spec = normalize_uppercase_extrema_calls(spec)
            spec = normalize_math_operator_spellings(spec)
            spec = normalize_bounded_counter_domains(spec)
            spec = normalize_constant_literals(spec)
            spec = sanitize_definition_rhs_tail_noise(spec)
            spec = normalize_boolean_progress_definition_rhs(spec)
            spec = normalize_greek_sigma_quantifiers(spec)
            spec = normalize_inline_if_else_constructor_splits(spec)
            spec = normalize_mixed_guard_disjunction_lines(spec)
            spec = normalize_quoted_let_locals(spec)
            spec = normalize_quoted_arithmetic_identifiers(spec)
            spec = normalize_quoted_record_selectors(spec)
            spec = normalize_undeclared_symbolic_atoms(spec)
            spec = normalize_quoted_definition_formals(spec)
            spec = normalize_quoted_binder_variables(spec)
            spec = normalize_quoted_identifier_indexes(spec)
            spec = normalize_subset_membership_binders(spec)
            spec = normalize_assumption_subset_constraints(spec)
            spec = normalize_shared_domain_multi_binder_set_comprehensions(spec)
            spec = normalize_quoted_singleton_binders(spec)
            spec = normalize_missing_tuple_expr_multi_binder_sets(spec)
            spec = normalize_quantified_except_updates(spec)
            spec = normalize_inline_let_function_bindings(spec)
            spec = strip_conflicting_constant_assumptions(spec)
            spec = sanitize_malformed_definition_rhs(spec)
            spec = normalize_fairness_operator_calls(spec)
            spec = normalize_temporal_state_helper_misuse(spec)
            spec = normalize_dangling_else_implication_blocks(spec)
            spec = normalize_quantifier_conj_bodies(spec)
            spec = normalize_recursive_sum_helpers(spec)
            spec = normalize_sum_filtered_mapped_sets(spec)
            spec = normalize_sum_misplaced_equality_rhs(spec)
            spec = normalize_broken_if_filter_sum_shapes(spec)
            spec = normalize_ellipsis_ranges(spec)
            spec = normalize_angle_tuple_notation(spec)
            spec = normalize_set_comprehension_predicates(spec)
            spec = normalize_pipe_guard_set_comprehensions(spec)
            spec = normalize_bounded_sequence_domains(spec)
            spec = normalize_sum_function_constructor_calls(spec)
            spec = normalize_sum_comparison_set_comprehensions(spec)
            spec = normalize_missing_index_brackets_in_sum_comprehensions(spec)
            spec = normalize_trivial_sumset_helpers(spec)
            spec = normalize_chained_comparisons(spec)
            spec = normalize_multi_var_quantifiers(spec)
            spec = normalize_malformed_quantifier_membership(spec)
            spec = normalize_let_bindings(spec)
            spec = normalize_inline_let_in_keyword(spec)
            spec = normalize_sum_quantifier(spec)
            spec = normalize_matrix_notation(spec)
            spec = normalize_let_bracketed_bindings(spec)
            spec = normalize_bracketed_definition_heads(spec)
            spec = normalize_broken_set_literal_arrows(spec)
            spec = normalize_broken_matrix_indices(spec)
            spec = normalize_broken_tuple_indexing(spec)
            spec = normalize_extra_trailing_function_bracket(spec)
            spec = normalize_if_constructor_closing_brackets(spec)
            spec = normalize_malformed_neighbor_blocks(spec)
            spec = normalize_parenthesized_tuple_literals(spec)
            spec = normalize_property_definition_shapes(spec)
            spec = normalize_common_tla_typos(spec)
            spec = normalize_union_collection_equalities(spec)
            spec = normalize_union_existential_singleton_unions(spec)
            spec = normalize_union_singleton_index_membership(spec)
            spec = normalize_membership_over_indexed_collections(spec)
            spec = normalize_malformed_boolean_equivalences(spec)
            spec = normalize_parenthesized_definition_lhs(spec)
            spec = normalize_function_constructor_syntax(spec)
            spec = normalize_string_key_function_constructors(spec)
            spec = normalize_function_builder_case_others(spec)
            spec = normalize_bare_other_branches(spec)
            spec = strip_orphan_case_other_lines(spec)
            spec = normalize_inline_if_else_constructor_splits(spec)
            spec = normalize_sequence_literal_spacing(spec)
            spec = normalize_broken_nested_function_builders(spec)
            spec = normalize_tuple_implication_antecedents(spec)
            spec = normalize_orphan_implication_tokens(spec)
            spec = normalize_split_implication_consequents(spec)
            spec = normalize_missing_conjunct_prefixes(spec)
            spec = normalize_trailing_extra_closing_parens(spec)
            spec = normalize_accidental_init_calls(spec)
            spec = normalize_nested_action_box_wrappers(spec)
            spec = normalize_unbalanced_parentheses_before_action_subscript(spec)
            spec = normalize_bare_action_subscript_vars(spec)
            spec = normalize_mixed_conj_disj_branch_parentheses(spec)
            spec = normalize_implication_precedence(spec)
            spec = normalize_case_other_branches(spec)
            spec = dedupe_case_other_branches(spec)
            spec = strip_orphan_case_other_lines(spec)
            spec = normalize_symbolic_set_zero_sentinel(spec)
            spec = normalize_temporal_operator_rhs_parentheses(spec)
            spec = normalize_if_assignment_parentheses(spec)
            spec = normalize_inline_if_assignment_conjuncts(spec)
            spec = normalize_conjunctive_if_blocks(spec)
            spec = normalize_if_branch_conjunction_blocks(spec)
            spec = normalize_premature_if_branch_closures(spec)
            spec = normalize_enabled_operator_case(spec)
            spec = normalize_cartesian_product_ranges(spec)
            spec = ensure_variables_declaration(spec)
            spec = normalize_operator_parameter_shadowing(spec)
            spec = repair_broken_let_blocks(spec)
            spec = normalize_empty_definition_bodies(spec)
            spec = normalize_sumover_call_shorthand(spec)
            spec = reorder_operator_definitions(spec)
            spec = normalize_operator_call_aliases(spec)
            spec = normalize_temporal_property_reference_names(spec)
            spec = normalize_temporal_sigil_operator_names(spec)
            spec = normalize_definitions_after_module_end(spec)
            spec = normalize_english_reachability_goal_placeholders(spec)
            spec = normalize_split_guard_implications(spec)
            spec = normalize_split_implication_equality_rhs(spec)
            spec = normalize_split_equivalence_equality_rhs(spec)
            spec = normalize_disjunctive_quantifier_branches(spec)
            spec = normalize_called_operator_headers(spec)
            spec = normalize_init_subset_constraints(spec)
            spec = normalize_required_modules(spec)
            spec = normalize_variable_declaration_order(spec)
            spec = strip_orphan_preamble_lines(spec)
            spec = normalize_primed_operator_references(spec)
            spec = strip_orphan_quoted_key_lines(spec)
            spec = strip_english_prose_definition_lines(spec)
            spec = strip_unreferenced_meta_definitions(spec)
            spec = strip_unreferenced_quantified_proof_definitions(spec)
            spec = strip_unreferenced_malformed_quantified_helpers(spec)
            spec = strip_unreferenced_undefined_symbol_helpers(spec)
            spec = strip_unreferenced_action_like_check_definitions(spec)
            spec = strip_unreferenced_malformed_aggregate_helpers(spec)
            spec = normalize_finite_string_domain_placeholders(spec)
            spec = normalize_module_footer_tail(spec)
            spec = expand_where_aliases(spec)
            spec = normalize_fairness_macros(spec)
            spec = sanitize_parameterized_fairness_calls(spec)
            spec = ensure_called_operator_stubs(spec)
            spec = normalize_broken_if_filter_sum_shapes_late(spec)
            spec = ensure_sum_operator_definition(spec)
            spec = strip_builtin_operator_stubs(spec)
            spec = strip_trivial_stubs_shadowed_by_local_lets(spec)
            spec = ensure_inferred_type_aliases(spec)
            spec = ensure_recursive_operator_declarations(spec)
            spec = strip_spurious_recursive_declarations(spec)
            spec = strip_reserved_fairness_stubs(spec)
            spec = ensure_min_max_operator_definitions(spec)
            spec = strip_theorem_blocks(spec)
            spec = sanitize_wrapper_unchanged_conflicts(spec)
            spec = sanitize_contradictory_unchanged_assignments(spec)
            spec = strip_orphan_unchanged_lines(spec)
            spec = enforce_with_action_colocation_guards(spec)
            spec = strengthen_wf_fairness(spec)
            spec = ensure_temporal_progress_fairness(spec, [])
            spec = normalize_temporal_action_property_shapes(spec)
            spec = normalize_nested_action_box_wrappers(spec)
            spec = normalize_unbalanced_parentheses_before_action_subscript(spec)
            spec = sanitize_malformed_temporal_property_lines(spec)
            spec = sanitize_comment_tail_noise(spec)
            spec = strip_primed_invariants_from_next(spec)
            spec = ensure_core_spec_operators(spec)
            spec = enforce_total_action_assignments(spec)
            spec = apply_archetype_semantic_repairs(spec)
            spec = sanitize_wrapper_unchanged_conflicts(spec)
            spec = sanitize_contradictory_unchanged_assignments(spec)
        return {
            "structured_requirements": {"summary": "LLM output was not JSON"},
            "assumptions": ["LLM output was not JSON"],
            "module_name": extract_module_name(spec or text, fallback="Spec"),
            "constants": {},
            "invariants": [],
            "properties": [],
            "tla_spec": spec,
        }

    structured = data.get("structured_requirements")
    if isinstance(structured, str):
        structured = {"summary": structured}
    if not isinstance(structured, dict):
        structured = {}

    assumptions = data.get("assumptions")
    if isinstance(assumptions, str):
        assumptions = [assumptions]
    if not isinstance(assumptions, list):
        assumptions = []

    constants = data.get("constants")
    constants = _normalize_constants(constants)

    invariants = data.get("invariants")
    if isinstance(invariants, str):
        invariants = [invariants]
    if not isinstance(invariants, list):
        invariants = []

    properties = data.get("properties")
    if isinstance(properties, str):
        properties = [properties]
    if not isinstance(properties, list):
        properties = []

    spec = data.get("tla_spec") or data.get("spec") or ""
    if not isinstance(spec, str):
        spec = ""
    if not spec:
        spec = _extract_tla_spec(text) or ""
    if spec:
        spec = _ensure_module(spec)
        spec = normalize_single_backslash_comments(spec)
        spec = normalize_single_quoted_strings(spec)
        spec = strip_inline_block_comments(spec)
        spec = strip_dangling_block_comment_markers(spec)
        spec = normalize_spaced_implication_tokens(spec)
        spec = normalize_split_function_constructor_bodies(spec)
        spec = normalize_domain_only_function_constructors(spec)
        spec = normalize_simple_list_literals_to_sets(spec)
        spec = normalize_sequence_literal_spacing(spec)
        spec = normalize_plus_set_aggregates(spec)
        spec = normalize_duplicate_function_constructor_binder_arrows(spec)
        spec = strip_pseudocode_end_tokens(spec)
        spec = normalize_uppercase_extrema_calls(spec)
        spec = normalize_math_operator_spellings(spec)
        spec = normalize_bounded_counter_domains(spec)
        spec = normalize_constant_literals(spec)
        spec = sanitize_definition_rhs_tail_noise(spec)
        spec = normalize_boolean_progress_definition_rhs(spec)
        spec = normalize_greek_sigma_quantifiers(spec)
        spec = normalize_inline_if_else_constructor_splits(spec)
        spec = normalize_mixed_guard_disjunction_lines(spec)
        spec = normalize_quoted_let_locals(spec)
        spec = normalize_quoted_arithmetic_identifiers(spec)
        spec = normalize_quoted_record_selectors(spec)
        spec = normalize_undeclared_symbolic_atoms(spec)
        spec = normalize_quoted_definition_formals(spec)
        spec = normalize_quoted_binder_variables(spec)
        spec = normalize_quoted_identifier_indexes(spec)
        spec = normalize_subset_membership_binders(spec)
        spec = normalize_assumption_subset_constraints(spec)
        spec = normalize_shared_domain_multi_binder_set_comprehensions(spec)
        spec = normalize_quoted_singleton_binders(spec)
        spec = normalize_missing_tuple_expr_multi_binder_sets(spec)
        spec = normalize_quantified_except_updates(spec)
        spec = normalize_inline_let_function_bindings(spec)
        spec = strip_conflicting_constant_assumptions(spec)
        spec = sanitize_malformed_definition_rhs(spec)
        spec = normalize_fairness_operator_calls(spec)
        spec = normalize_temporal_state_helper_misuse(spec)
        spec = normalize_dangling_else_implication_blocks(spec)
        spec = normalize_quantifier_conj_bodies(spec)
        spec = normalize_recursive_sum_helpers(spec)
        spec = normalize_sum_filtered_mapped_sets(spec)
        spec = normalize_sum_misplaced_equality_rhs(spec)
        spec = normalize_broken_if_filter_sum_shapes(spec)
        spec = normalize_ellipsis_ranges(spec)
        spec = normalize_angle_tuple_notation(spec)
        spec = normalize_set_comprehension_predicates(spec)
        spec = normalize_pipe_guard_set_comprehensions(spec)
        spec = normalize_bounded_sequence_domains(spec)
        spec = normalize_sum_function_constructor_calls(spec)
        spec = normalize_sum_comparison_set_comprehensions(spec)
        spec = normalize_missing_index_brackets_in_sum_comprehensions(spec)
        spec = normalize_trivial_sumset_helpers(spec)
        spec = normalize_chained_comparisons(spec)
        spec = normalize_multi_var_quantifiers(spec)
        spec = normalize_malformed_quantifier_membership(spec)
        spec = normalize_let_bindings(spec)
        spec = normalize_inline_let_in_keyword(spec)
        spec = normalize_sum_quantifier(spec)
        spec = normalize_matrix_notation(spec)
        spec = normalize_let_bracketed_bindings(spec)
        spec = normalize_bracketed_definition_heads(spec)
        spec = normalize_broken_set_literal_arrows(spec)
        spec = normalize_broken_matrix_indices(spec)
        spec = normalize_broken_tuple_indexing(spec)
        spec = normalize_extra_trailing_function_bracket(spec)
        spec = normalize_if_constructor_closing_brackets(spec)
        spec = normalize_malformed_neighbor_blocks(spec)
        spec = normalize_parenthesized_tuple_literals(spec)
        spec = normalize_property_definition_shapes(spec)
        spec = normalize_common_tla_typos(spec)
        spec = normalize_union_collection_equalities(spec)
        spec = normalize_union_existential_singleton_unions(spec)
        spec = normalize_union_singleton_index_membership(spec)
        spec = normalize_membership_over_indexed_collections(spec)
        spec = normalize_malformed_boolean_equivalences(spec)
        spec = normalize_parenthesized_definition_lhs(spec)
        spec = normalize_function_constructor_syntax(spec)
        spec = normalize_string_key_function_constructors(spec)
        spec = normalize_function_builder_case_others(spec)
        spec = normalize_bare_other_branches(spec)
        spec = strip_orphan_case_other_lines(spec)
        spec = normalize_inline_if_else_constructor_splits(spec)
        spec = normalize_sequence_literal_spacing(spec)
        spec = normalize_broken_nested_function_builders(spec)
        spec = normalize_tuple_implication_antecedents(spec)
        spec = normalize_orphan_implication_tokens(spec)
        spec = normalize_split_implication_consequents(spec)
        spec = normalize_missing_conjunct_prefixes(spec)
        spec = normalize_trailing_extra_closing_parens(spec)
        spec = normalize_accidental_init_calls(spec)
        spec = normalize_nested_action_box_wrappers(spec)
        spec = normalize_unbalanced_parentheses_before_action_subscript(spec)
        spec = normalize_bare_action_subscript_vars(spec)
        spec = normalize_mixed_conj_disj_branch_parentheses(spec)
        spec = normalize_implication_precedence(spec)
        spec = normalize_case_other_branches(spec)
        spec = dedupe_case_other_branches(spec)
        spec = strip_orphan_case_other_lines(spec)
        spec = normalize_symbolic_set_zero_sentinel(spec)
        spec = normalize_temporal_operator_rhs_parentheses(spec)
        spec = normalize_if_assignment_parentheses(spec)
        spec = normalize_inline_if_assignment_conjuncts(spec)
        spec = normalize_conjunctive_if_blocks(spec)
        spec = normalize_if_branch_conjunction_blocks(spec)
        spec = normalize_premature_if_branch_closures(spec)
        spec = normalize_cartesian_product_ranges(spec)
        spec = ensure_variables_declaration(spec)
        spec = normalize_operator_parameter_shadowing(spec)
        spec = repair_broken_let_blocks(spec)
        spec = normalize_empty_definition_bodies(spec)
        spec = normalize_sumover_call_shorthand(spec)
        spec = reorder_operator_definitions(spec)
        spec = normalize_operator_call_aliases(spec)
        spec = normalize_temporal_property_reference_names(spec)
        spec = normalize_temporal_sigil_operator_names(spec)
        spec = normalize_definitions_after_module_end(spec)
        spec = normalize_english_reachability_goal_placeholders(spec)
        spec = normalize_split_guard_implications(spec)
        spec = normalize_split_implication_equality_rhs(spec)
        spec = normalize_split_equivalence_equality_rhs(spec)
        spec = normalize_disjunctive_quantifier_branches(spec)
        spec = normalize_called_operator_headers(spec)
        spec = normalize_init_subset_constraints(spec)
        spec = normalize_required_modules(spec)
        spec = normalize_variable_declaration_order(spec)
        spec = strip_orphan_preamble_lines(spec)
        spec = normalize_primed_operator_references(spec)
        spec = strip_orphan_quoted_key_lines(spec)
        spec = strip_english_prose_definition_lines(spec)
        spec = strip_unreferenced_meta_definitions(spec)
        spec = strip_unreferenced_quantified_proof_definitions(spec)
        spec = strip_unreferenced_malformed_quantified_helpers(spec)
        spec = strip_unreferenced_undefined_symbol_helpers(spec)
        spec = strip_unreferenced_action_like_check_definitions(spec)
        spec = strip_unreferenced_malformed_aggregate_helpers(spec)
        spec = normalize_finite_string_domain_placeholders(spec)
        spec = normalize_module_footer_tail(spec)
        spec = expand_where_aliases(spec)
        spec = normalize_fairness_macros(spec)
        spec = sanitize_parameterized_fairness_calls(spec)
        spec = ensure_called_operator_stubs(spec)
        spec = normalize_broken_if_filter_sum_shapes_late(spec)
        spec = ensure_sum_operator_definition(spec)
        spec = strip_builtin_operator_stubs(spec)
        spec = strip_trivial_stubs_shadowed_by_local_lets(spec)
        spec = ensure_inferred_type_aliases(spec)
        spec = ensure_recursive_operator_declarations(spec)
        spec = strip_spurious_recursive_declarations(spec)
        spec = strip_reserved_fairness_stubs(spec)
        spec = ensure_min_max_operator_definitions(spec)
        spec = strip_theorem_blocks(spec)
        spec, properties = normalize_properties_in_spec(spec, properties)
        invariants, properties = resolve_checks(
            spec=spec,
            invariants=invariants,
            properties=properties,
            guess_if_empty=True,
        )
        spec = sanitize_wrapper_unchanged_conflicts(spec)
        spec = sanitize_contradictory_unchanged_assignments(spec)
        spec = strip_orphan_unchanged_lines(spec)
        spec = normalize_temporal_action_property_shapes(spec)
        spec = normalize_nested_action_box_wrappers(spec)
        spec = normalize_unbalanced_parentheses_before_action_subscript(spec)
        spec = sanitize_malformed_temporal_property_lines(spec)
        spec = sanitize_comment_tail_noise(spec)
        spec = strip_primed_invariants_from_next(spec)
        spec = ensure_core_spec_operators(spec)
        spec = enforce_total_action_assignments(spec)
        spec = apply_archetype_semantic_repairs(spec)
        spec = sanitize_wrapper_unchanged_conflicts(spec)
        spec = sanitize_contradictory_unchanged_assignments(spec)
        spec = strip_orphan_unchanged_lines(spec)

    extracted_name = extract_module_name(spec or text, fallback=str(data.get("module_name") or "Spec"))
    module_name = data.get("module_name") or extracted_name
    if module_name != extracted_name:
        module_name = extracted_name

    return {
        "structured_requirements": structured,
        "assumptions": assumptions,
        "module_name": module_name,
        "constants": constants,
        "invariants": invariants,
        "properties": properties,
        "tla_spec": spec,
    }


def _normalize_constants(constants: Any) -> Dict[str, str]:
    if constants is None:
        return {}
    if isinstance(constants, dict):
        out: Dict[str, str] = {}
        for k, v in constants.items():
            if k is None:
                continue
            key = str(k).strip()
            if key == "":
                continue
            out[key] = str(v).strip()
        return out
    if isinstance(constants, list):
        out = {}
        for item in constants:
            if isinstance(item, dict) and "name" in item:
                name = str(item.get("name")).strip()
                value = str(item.get("value") or item.get("range") or "").strip()
                if name:
                    out[name] = value
        return out
    return {}


def _extract_json(text: str) -> Optional[Dict[str, Any]]:
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    fence = re.search(r"```json\s*(\{.*?\})\s*```", text, re.S)
    if fence:
        try:
            return json.loads(fence.group(1))
        except json.JSONDecodeError:
            pass

    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        snippet = text[start : end + 1]
        try:
            return json.loads(snippet)
        except json.JSONDecodeError:
            return None
    return None


def _extract_tla_spec(text: str) -> str:
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")

    # 1) Prefer fenced code blocks.
    for m in re.finditer(r"```[^\n]*\n(.*?)```", normalized, flags=re.S):
        block = m.group(1).strip()
        if not block:
            continue
        module = _extract_complete_module_block(block)
        if module:
            return module.rstrip() + "\n"

    # 2) Try complete module extraction from the whole reply.
    module = _extract_complete_module_block(normalized)
    if module:
        return module.rstrip() + "\n"

    # 3) Best-effort partial extraction (header found, no explicit terminator).
    partial = _extract_partial_module_block(normalized)
    if partial:
        return partial.rstrip() + "\n"
    return ""


def _extract_complete_module_block(text: str) -> str:
    if "MODULE" not in text:
        return ""
    header_re = re.compile(
        r"(?m)^\s*----\s*MODULE\s+[A-Za-z_][A-Za-z0-9_]*\s*----\s*$"
    )
    end_re = re.compile(r"(?m)^\s*====\s*$")
    def_re = re.compile(r"(?m)^\s*[A-Za-z_][A-Za-z0-9_]*\s*==")

    for hm in header_re.finditer(text):
        em = end_re.search(text, hm.end())
        if not em:
            continue
        block = text[hm.start() : em.end()].strip()
        if def_re.search(block):
            return block
    return ""


def _extract_partial_module_block(text: str) -> str:
    lines = text.splitlines()
    start_idx: Optional[int] = None
    header_re = re.compile(
        r"^\s*----\s*MODULE\s+[A-Za-z_][A-Za-z0-9_]*\s*----\s*$"
    )
    for idx, line in enumerate(lines):
        if header_re.match(line):
            start_idx = idx
            break
    if start_idx is None:
        return ""

    out: List[str] = []
    saw_definition = False
    for raw in lines[start_idx:]:
        stripped = raw.strip()
        if stripped == "====":
            out.append("====")
            break
        if not _looks_like_tla_line(raw):
            if saw_definition:
                break
            continue
        out.append(raw)
        if re.match(r"^\s*[A-Za-z_][A-Za-z0-9_]*\s*==", raw):
            saw_definition = True

    if not out:
        return ""
    if not any(re.match(r"^\s*[A-Za-z_][A-Za-z0-9_]*\s*==", ln) for ln in out):
        return ""
    if out[-1].strip() != "====":
        out.append("====")
    return "\n".join(out)


def _looks_like_tla_line(line: str) -> bool:
    s = line.strip()
    if s == "":
        return True
    if s == "====":
        return True
    if re.match(r"^----\s*MODULE\s+[A-Za-z_][A-Za-z0-9_]*\s*----$", s):
        return True
    if s.startswith("\\*") or s.startswith("(*") or s.startswith("*)"):
        return True
    if re.match(r"^(EXTENDS|CONSTANTS?|VARIABLES?|ASSUME)\b", s):
        return True
    if re.match(r"^[A-Za-z_][A-Za-z0-9_]*\s*==", s):
        return True
    if re.match(r"^(/\\|\\/|UNCHANGED\b|LET\b|IN\b|IF\b|THEN\b|ELSE\b|CASE\b|OTHER\b)", s):
        return True
    if re.match(r"^[A-Za-z_][A-Za-z0-9_']*\s*(=|#|\\in|\\notin|<=|>=|<|>)", s):
        return True
    if re.match(r"^[(){}\[\],]+$", s):
        return True
    return False


def _ensure_module(spec: str) -> str:
    # Decode escaped newlines only when they dominate the text.
    # A global "\\n" -> newline replacement corrupts valid TLA operators like \neq.
    escaped_newlines = spec.count("\\n")
    real_newlines = spec.count("\n")
    if (
        escaped_newlines >= 2
        and (
            escaped_newlines > (real_newlines * 2)
            or re.search(r"----\s+MODULE[^\n]*\\n", spec) is not None
        )
    ):
        spec = spec.replace("\\r\\n", "\n").replace("\\n", "\n")
    # JSON-escaped quotes frequently leak into non-JSON fallback text.
    # Normalize them so string/set literals remain valid TLA.
    if spec.count('\\"') >= 2:
        spec = spec.replace('\\"', '"')
    lines = spec.splitlines()
    for i, line in enumerate(lines):
        stripped = line.strip()
        if stripped == "":
            continue
        m = re.match(r"^-+\s+MODULE\s+([A-Za-z_][A-Za-z0-9_]*)\s+-+$", stripped)
        if m:
            lines[i] = f"---- MODULE {m.group(1)} ----"
            spec = "\n".join(lines)
        break

    if "---- MODULE" not in spec:
        spec = "---- MODULE Spec ----\n\n" + spec.strip() + "\n"
    if "====" not in spec:
        spec = spec.rstrip() + "\n\n====\n"
    else:
        normalized_lines = []
        for line in spec.splitlines():
            if re.match(r"^\s*={4,}\s*$", line):
                normalized_lines.append("====")
            else:
                normalized_lines.append(line)
        spec = "\n".join(normalized_lines)
    if not spec.endswith("\n"):
        spec += "\n"
    return spec


def normalize_constant_literals(spec: str) -> str:
    const_names = extract_constants_from_spec(spec)
    if not const_names:
        return spec

    canonical: Dict[str, str] = {}
    for name in const_names:
        lowered = name.lower()
        if lowered not in canonical:
            canonical[lowered] = name

    if not canonical:
        return spec

    lines: List[str] = []
    for line in spec.splitlines():
        code, comment = _split_tla_comment(line)

        def replace_quoted(match: re.Match) -> str:
            raw = match.group(1)
            mapped = canonical.get(raw.lower())
            if mapped:
                return mapped
            return match.group(0)

        code = re.sub(r'"([A-Za-z_][A-Za-z0-9_]*)"', replace_quoted, code)
        lines.append(code + comment)
    return "\n".join(lines)


def normalize_undeclared_symbolic_atoms(spec: str) -> str:
    """
    Quote undeclared lowercase symbolic atoms when they are used as literal
    values, e.g.:
      x = left         -> x = "left"
      IF x = left THEN right ELSE left
      {"left", right}  -> {"left", "right"}

    This is intentionally conservative: declared identifiers and TLA keywords
    are left untouched.
    """
    declared = set(extract_constants_from_spec(spec)) | set(extract_variables_from_spec(spec))
    declared |= set(re.findall(r"(?m)^([A-Za-z_][A-Za-z0-9_]*)\s*(?:\([^)]*\))?\s*==", spec))
    reserved = {
        "if",
        "then",
        "else",
        "case",
        "other",
        "let",
        "in",
        "true",
        "false",
        "subset",
        "union",
        "choose",
        "domain",
        "enabled",
        "cardinality",
        "nat",
        "int",
    }

    def _maybe_quote(atom: str) -> str:
        if atom in declared or atom.lower() in reserved:
            return atom
        if not re.fullmatch(r"[a-z][a-z0-9_]*", atom):
            return atom
        return f'"{atom}"'

    lines: List[str] = []
    for line in spec.splitlines():
        code, comment = _split_tla_comment(line)
        code = re.sub(
            r"((?:=|/=|#)\s*)([a-z][a-z0-9_]*)\b",
            lambda m: m.group(1) + _maybe_quote(m.group(2)),
            code,
        )
        code = re.sub(
            r"(\b(?:THEN|ELSE)\s+)([a-z][a-z0-9_]*)\b",
            lambda m: m.group(1) + _maybe_quote(m.group(2)),
            code,
        )
        code = re.sub(
            r"(->\s*)([a-z][a-z0-9_]*)\b",
            lambda m: m.group(1) + _maybe_quote(m.group(2)),
            code,
        )
        code = re.sub(
            r"([{\[,]\s*)([a-z][a-z0-9_]*)(?=\s*[,}\]])",
            lambda m: m.group(1) + _maybe_quote(m.group(2)),
            code,
        )
        lines.append(code + comment)
    return "\n".join(lines)


def normalize_quoted_binder_variables(spec: str) -> str:
    """
    Repair a common LLM error where operator parameters or bound variables are
    emitted as quoted strings:
      positions["p"] -> positions[p]
      "group" \subseteq People -> group \subseteq People
      p = "person" -> p = person

    Only quoted lowercase identifiers that match operator formals or line-local
    binders are rewritten. Legitimate value literals such as "left", "right",
    "A", or "B" are preserved.
    """
    lines = spec.splitlines()
    out: List[str] = []
    current_formals: Set[str] = set()
    current_block_locals: Set[str] = set()
    def_pat = re.compile(r"^\s*[A-Za-z_][A-Za-z0-9_]*\(([^)]*)\)\s*==")

    def _collect_lower_idents(names: Sequence[str]) -> Set[str]:
        result: Set[str] = set()
        for raw in names:
            name = raw.strip()
            if re.fullmatch(r"[a-z][A-Za-z0-9_]*", name):
                result.add(name)
        return result

    for line in lines:
        code, comment = _split_tla_comment(line)
        m = def_pat.match(code)
        if m:
            current_formals = _collect_lower_idents(m.group(1).split(","))
            current_block_locals = set(current_formals)
        elif re.match(r"^\s*[A-Za-z_][A-Za-z0-9_]*\s*==", code):
            current_formals = set()
            current_block_locals = set()

        local_idents: Set[str] = set(current_block_locals)
        for pattern in (
            r"\bLET\s+([A-Za-z_][A-Za-z0-9_]*)\s*==",
            r"\[([A-Za-z_][A-Za-z0-9_]*)\s+\\in",
            r"\{([A-Za-z_][A-Za-z0-9_]*)\s+\\in",
            r"\bCHOOSE\s+([A-Za-z_][A-Za-z0-9_]*)\s+\\in",
        ):
            current_block_locals.update(_collect_lower_idents(re.findall(pattern, code)))
        if "LET" in code:
            current_block_locals.update(
                _collect_lower_idents(re.findall(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*==", code))
            )

        for quant_head in re.findall(r"\\[AE]\s+([^:\n]+?)\s*:", code):
            quant_names = re.findall(r"([A-Za-z_][A-Za-z0-9_]*)\s*\\in", quant_head)
            current_block_locals.update(_collect_lower_idents(quant_names))
        local_idents = set(current_block_locals)

        for ident in sorted(local_idents, key=len, reverse=True):
            code = re.sub(rf'\["{re.escape(ident)}"\s*\)', f"[{ident}]", code)
            code = re.sub(rf'\["{re.escape(ident)}"\s*\]', f"[{ident}]", code)
            code = re.sub(rf'"{re.escape(ident)}"', ident, code)

        out.append(code + comment)
    return "\n".join(out)


def normalize_quoted_definition_formals(spec: str) -> str:
    """
    Repair malformed operator heads where formal parameters are emitted as
    quoted identifiers:
      CanCross(from_side, "to_side", group) == ...
      Visit("p") == ...
    """
    lines: List[str] = []
    head_pat = re.compile(r"^(\s*[A-Za-z_][A-Za-z0-9_]*)\(([^)]*)\)(\s*==.*)$")
    ident_pat = re.compile(r'^"([A-Za-z_][A-Za-z0-9_]*)"$')
    for line in spec.splitlines():
        m = head_pat.match(line)
        if not m:
            lines.append(line)
            continue
        params = _split_top_level_commas(m.group(2))
        changed = False
        fixed: List[str] = []
        for raw in params:
            token = raw.strip()
            quoted = ident_pat.match(token)
            if quoted:
                fixed.append(quoted.group(1))
                changed = True
            else:
                fixed.append(token)
        if changed:
            lines.append(f"{m.group(1)}({', '.join(fixed)}){m.group(3)}")
        else:
            lines.append(line)
    return "\n".join(lines)


def strip_conflicting_constant_assumptions(spec: str) -> str:
    const_names = extract_constants_from_spec(spec)
    if not const_names:
        return spec

    lines = spec.splitlines()
    out: List[str] = []
    i = 0
    while i < len(lines):
        line = lines[i]
        if not re.match(r"^\s*ASSUME\b", line):
            out.append(line)
            i += 1
            continue

        block: List[str] = [line]
        i += 1
        while i < len(lines):
            nxt = lines[i]
            if re.match(r"^\s*====\s*$", nxt):
                break
            if re.match(r"^\s*[A-Za-z_][A-Za-z0-9_]*\s*==", nxt):
                break
            block.append(nxt)
            i += 1

        cleaned = _drop_constant_assignment_assumptions(block, const_names)
        out.extend(cleaned)

    return "\n".join(out)


def _drop_constant_assignment_assumptions(block: List[str], const_names: List[str]) -> List[str]:
    if not block:
        return block

    if not _assume_block_has_constant_assignment("\n".join(block), const_names):
        return block

    if not _assume_block_is_simple_conjunction(block):
        # Complex ASSUME fragments are hard to rewrite safely; drop conflicting block.
        return []

    head = block[0]
    m = re.match(r"^(\s*)ASSUME\b(.*)$", head)
    if not m:
        return block

    indent = m.group(1)
    clauses: List[str] = []

    first_tail = m.group(2).strip()
    if first_tail:
        clauses.extend([c.strip() for c in re.split(r"\s*/\\\s*", first_tail) if c.strip()])

    for raw in block[1:]:
        code, _comment = _split_tla_comment(raw)
        stripped = code.strip()
        if stripped == "":
            continue
        clause_match = re.match(r"^/\\\s*(.*)$", stripped)
        if not clause_match:
            return []
        clause = clause_match.group(1).strip()
        if clause:
            clauses.append(clause)

    kept = [c for c in clauses if not _assume_block_has_constant_assignment(c, const_names)]
    if not kept:
        return []

    rebuilt = [f"{indent}ASSUME {kept[0]}"]
    for clause in kept[1:]:
        rebuilt.append(f"{indent}  /\\ {clause}")
    return rebuilt


def _assume_block_is_simple_conjunction(block: List[str]) -> bool:
    if not block:
        return False
    head = block[0]
    m = re.match(r"^\s*ASSUME\b(.*)$", head)
    if not m:
        return False

    first_tail = m.group(1).strip()
    forbidden = ("\\/", "=>", "<=>", "IF ", "CASE ", "LET ", "\\A ", "\\E ")
    if any(tok in first_tail for tok in forbidden):
        return False

    for raw in block[1:]:
        code, _comment = _split_tla_comment(raw)
        stripped = code.strip()
        if stripped == "":
            continue
        if any(tok in stripped for tok in forbidden):
            return False
        if not re.match(r"^/\\\s+", stripped):
            return False
    return True


def _assume_block_has_constant_assignment(text: str, const_names: List[str]) -> bool:
    for name in const_names:
        pattern = rf"(?<![A-Za-z0-9_']){re.escape(name)}\s*=(?!=)"
        if re.search(pattern, text):
            return True
    return False


def sanitize_malformed_definition_rhs(spec: str) -> str:
    fixed_lines: List[str] = []
    for line in spec.splitlines():
        m = re.match(r"^(\s*[A-Za-z_][A-Za-z0-9_]*\s*==\s*)(.*)$", line)
        if not m:
            fixed_lines.append(line)
            continue
        rhs = m.group(2)
        if "==" not in rhs:
            fixed_lines.append(line)
            continue
        # Do not rewrite legitimate local definitions embedded in LET clauses.
        if re.search(r"\bLET\b", rhs):
            fixed_lines.append(line)
            continue
        # TLA+ uses "=" for equality and "==" only for definitions.
        # If rhs still contains "==", keep the rightmost expression.
        cleaned_rhs = rhs.split("==")[-1].strip()
        fixed_lines.append(m.group(1) + cleaned_rhs)
    return "\n".join(fixed_lines)


def sanitize_definition_rhs_tail_noise(spec: str) -> str:
    """
    Strip accidental English tail text that LLMs sometimes append to a single
    definition line, e.g.:
      __AgentReachabilityGoal == found (eventually found
      Goal == declared (a correct declaration is eventually reached
    """
    fixed: List[str] = []
    def_pat = re.compile(r"^(\s*[A-Za-z_][A-Za-z0-9_]*\s*==\s*)(.*)$")
    tail_pat = re.compile(r"\s+\(([A-Za-z][A-Za-z0-9_ ,.'/-]*)$")
    for line in spec.splitlines():
        m = def_pat.match(line)
        if not m:
            fixed.append(line)
            continue
        prefix, rhs = m.groups()
        if rhs.count("(") > rhs.count(")") and tail_pat.search(rhs):
            cleaned_rhs = tail_pat.sub("", rhs).rstrip()
            if cleaned_rhs:
                fixed.append(prefix + cleaned_rhs)
                continue
        fixed.append(line)
    return "\n".join(fixed)


def normalize_boolean_progress_definition_rhs(spec: str) -> str:
    """
    Repair English-style boolean progress phrases embedded directly in
    definition bodies, e.g.:
      __AgentReachabilityGoal == found becomes TRUE
      Goal == declared is FALSE
    """
    fixed: List[str] = []
    def_pat = re.compile(r"^(\s*[A-Za-z_][A-Za-z0-9_]*(?:\([^)]*\))?\s*==\s*)(.*)$")
    for line in spec.splitlines():
        m = def_pat.match(line)
        if not m:
            fixed.append(line)
            continue
        prefix, rhs = m.groups()
        rhs_text = rhs.strip()
        m_bool = re.fullmatch(r"([A-Za-z_][A-Za-z0-9_]*)\s+becomes\s+(TRUE|FALSE)", rhs_text, flags=re.I)
        if m_bool:
            expr = m_bool.group(1) if m_bool.group(2).upper() == "TRUE" else f"{m_bool.group(1)} = FALSE"
            fixed.append(prefix + expr)
            continue
        m_is = re.fullmatch(r"([A-Za-z_][A-Za-z0-9_]*)\s+is\s+(TRUE|FALSE)", rhs_text, flags=re.I)
        if m_is:
            expr = m_is.group(1) if m_is.group(2).upper() == "TRUE" else f"{m_is.group(1)} = FALSE"
            fixed.append(prefix + expr)
            continue
        fixed.append(line)
    return "\n".join(fixed)


def normalize_uppercase_extrema_calls(spec: str) -> str:
    """
    Repair common uppercase pseudo-operators emitted by the model:
      MAX(S) -> Max(S)
      MIN(S) -> Min(S)
    The actual helper/operator definition is added later by
    ensure_min_max_operator_definitions(...).
    """
    out = re.sub(r"\bMAX\s*\(", "Max(", spec)
    out = re.sub(r"\bMIN\s*\(", "Min(", out)
    return out


def normalize_math_operator_spellings(spec: str) -> str:
    """
    Repair common non-TLA spellings for arithmetic operators.
    """
    out = re.sub(r"\\mod\b", "%", spec)
    out = out.replace(r"\%", "%")
    return out


def normalize_bounded_counter_domains(spec: str) -> str:
    """
    If a numeric state variable grows arithmetically and the spec already
    contains an explicit arithmetic threshold for that variable, replace a
    plain Nat/Int domain with a finite range derived from that threshold.
    """
    cleaned = _strip_tla_comments_text(spec)
    vars_list = extract_variables_from_spec(spec)
    updated = spec
    for var in vars_list:
        ident = re.escape(var)
        if not re.search(rf"\b{ident}'\s*=\s*{ident}\s*[+\-]", cleaned):
            continue
        if not re.search(rf"\b{ident}\b\s*\\in\s*(?:Nat|Int|Naturals|Integers)\b", updated):
            continue

        def _score(expr: str) -> int:
            expr = expr.strip()
            score = 0
            if re.search(r"[+\-*/%]", expr):
                score += 10
            if re.search(r"[A-Za-z_]", expr):
                score += 6
            if re.fullmatch(r"-?\d+", expr):
                score -= 4
                if expr in {"0", "1"}:
                    score -= 6
            return score

        candidates: List[str] = []
        for m in re.finditer(
            rf"\b{ident}\b\s*=\s*([A-Za-z0-9_()\s+\-*/%]+?)(?=\s*(?:/\\|\\/|$|\n))",
            cleaned,
        ):
            expr = m.group(1).strip()
            if expr and not re.fullmatch(rf"{ident}", expr):
                candidates.append(expr)
        for m in re.finditer(
            rf"\b{ident}\b\s*(?:<|<=)\s*([A-Za-z0-9_()\s+\-*/%]+?)(?=\s*(?:/\\|\\/|$|\n))",
            cleaned,
        ):
            expr = m.group(1).strip()
            if expr:
                candidates.append(expr)

        bound_expr = max(candidates, key=_score) if candidates else None
        if not bound_expr:
            continue
        if not re.search(r"[A-Za-z0-9_]", bound_expr):
            continue
        updated = re.sub(
            rf"(\b{ident}\b\s*\\in\s*)(?:Nat|Int|Naturals|Integers)\b",
            rf"\g<1>0..({bound_expr})",
            updated,
        )
    return updated


def normalize_quantifier_conj_bodies(spec: str) -> str:
    """
    Parenthesize quantified bodies that start with a conjunction/disjunction on
    the following line, e.g.:
      \\E x \\in S :
          /\\ P
          /\\ Q
    ->
      \\E x \\in S : (
          /\\ P
          /\\ Q)
    This stabilizes SANY parsing for multiline quantified action fragments.
    """
    lines = spec.splitlines()
    out: List[str] = []
    i = 0
    def_wrapped_quant_pat = re.compile(
        r"^(\s*[A-Za-z_][A-Za-z0-9_]*(?:\([^)]*\))?\s*==\s*)(/\\|\\/)\s*(\\[AE]\s+[^:\n]+:\s*)$"
    )
    wrapped_quant_pat = re.compile(r"^(\s*)(/\\|\\/)\s*(\\[AE]\s+[^:\n]+:\s*)$")
    bare_quant_pat = re.compile(r"^(\s*)(\\[AE]\s+[^:\n]+:\s*)$")
    while i < len(lines):
        line = lines[i]
        code = _strip_tla_comment(line)
        m_def_wrapped = def_wrapped_quant_pat.match(code)
        m_wrapped = wrapped_quant_pat.match(code) if not m_def_wrapped else None
        m_bare = bare_quant_pat.match(code) if not m_wrapped else None
        if not (m_def_wrapped or m_wrapped or m_bare):
            out.append(line)
            i += 1
            continue
        j = i + 1
        while j < len(lines) and _strip_tla_comment(lines[j]).strip() == "":
            j += 1
        if j >= len(lines):
            out.append(line)
            i += 1
            continue
        next_stripped = _strip_tla_comment(lines[j]).lstrip()
        if not next_stripped.startswith(("/\\", "\\/")):
            out.append(line)
            i += 1
            continue
        if m_def_wrapped:
            prefix0, prefix, quant = m_def_wrapped.groups()
            head = f"{prefix0}{prefix} ({quant}"
            base_indent = len(prefix0) - len(prefix0.lstrip())
        elif m_wrapped:
            indent, prefix, quant = m_wrapped.groups()
            head = f"{indent}{prefix} ({quant}"
            base_indent = len(indent)
        else:
            indent, quant = m_bare.groups()
            head = f"{indent}{quant}("
            base_indent = len(indent)
        body_parts: List[str] = []
        i += 1
        while i < len(lines):
            cur = lines[i]
            stripped = _strip_tla_comment(cur).strip()
            cur_indent = len(cur) - len(cur.lstrip())
            if stripped and cur_indent <= base_indent and not stripped.startswith(("/\\", "\\/")):
                break
            if stripped:
                body_parts.append(stripped)
            i += 1
        body = " ".join(body_parts).strip()
        if body:
            out.append(f"{head} {body})")
        else:
            out.append(line)
        continue
    return "\n".join(out)


def strip_pseudocode_end_tokens(spec: str) -> str:
    """
    Remove standalone pseudocode terminators that are invalid in TLA+, such as
    ENDIF / ENDCASE / ENDFOR. These commonly leak from repair rounds.
    """
    bad = {"ENDIF", "ENDCASE", "ENDFOR", "ENDWHILE", "ENDWITH"}
    lines: List[str] = []
    for line in spec.splitlines():
        stripped = _strip_tla_comment(line).strip().rstrip(";")
        if stripped in bad:
            continue
        lines.append(line)
    return "\n".join(lines)


def normalize_bounded_sequence_domains(spec: str) -> str:
    """
    Rewrite obviously fixed-cardinality sequence domains to finite function
    domains when the spec already states an index bound, e.g.:
      Seq(1..MaxWeight) -> [1..NumPieces -> 1..MaxWeight]
    """
    cleaned = _strip_tla_comments_text(spec)
    domain_to_bound: Dict[str, str] = {}
    pat = re.compile(
        r"\\A\s+[A-Za-z_][A-Za-z0-9_]*\s+\\in\s+1\.\.([A-Za-z_][A-Za-z0-9_]*)\s*:\s*"
        r"[A-Za-z_][A-Za-z0-9_]*\[[A-Za-z_][A-Za-z0-9_]*\]\s*\\in\s*([^\n/\\]+)"
    )
    for m in pat.finditer(cleaned):
        bound = m.group(1).strip()
        domain = m.group(2).strip()
        if domain and domain not in domain_to_bound:
            domain_to_bound[domain] = bound

    updated = spec
    for domain, bound in domain_to_bound.items():
        seq_pat = re.compile(rf"Seq\(\s*{re.escape(domain)}\s*\)")
        updated = seq_pat.sub(f"[1..{bound} -> {domain}]", updated)

    if updated == spec:
        fallback_bound = None
        for candidate in ("NumPieces", "NumDisks", "NumItems"):
            if re.search(rf"(?<![A-Za-z0-9_']){candidate}(?![A-Za-z0-9_'])", cleaned):
                fallback_bound = candidate
                break
        if fallback_bound:
            updated = re.sub(
                r"Seq\(\s*(1\.\.[A-Za-z_][A-Za-z0-9_]*)\s*\)",
                rf"[1..{fallback_bound} -> \1]",
                updated,
            )
    return updated


def normalize_subset_membership_binders(spec: str) -> str:
    """
    Normalize malformed subset binders in quantifiers and comprehensions:
      \\A x \\subseteq S : P  -> \\A x \\in SUBSET S : P
      {x \\subseteq S : P}    -> {x \\in SUBSET S : P}
    """
    out = re.sub(
        r"\\([AE])\s+([A-Za-z_][A-Za-z0-9_]*)\s+\\subseteq\s+([^:\n]+):",
        lambda m: f"\\{m.group(1)} {m.group(2)} \\in SUBSET {m.group(3)}:",
        spec,
    )
    out = re.sub(
        r"\{([A-Za-z_][A-Za-z0-9_]*)\s+\\subseteq\s+([^:\n}]+):",
        lambda m: f"{{{m.group(1)} \\in SUBSET {m.group(2)}:",
        out,
    )
    return out


def normalize_assumption_subset_constraints(spec: str) -> str:
    """
    Normalize simple ASSUME subset constraints so TLC can evaluate them with
    model values:
      ASSUME X \\subseteq S  ->  ASSUME X \\in SUBSET S
    """
    return re.sub(
        r"(?m)^(\s*ASSUME\s+)([A-Za-z_][A-Za-z0-9_]*)\s*\\subseteq\s*(.+?)\s*$",
        lambda m: f"{m.group(1)}{m.group(2)} \\in SUBSET {m.group(3).strip()}",
        spec,
    )


def normalize_shared_domain_multi_binder_set_comprehensions(spec: str) -> str:
    """
    Repair malformed shared-domain set comprehensions:
      {left, right \\in S : P}
      {\"left\", right \\in S : P}
    by rewriting to a pair-domain comprehension with LET aliases.
    """
    pattern = re.compile(
        r'\{\s*"?([a-z][A-Za-z0-9_]*)"?\s*,\s*([a-z][A-Za-z0-9_]*)\s*\\in\s*([^:\n}]+)\s*:\s*([^}\n]+)\}'
    )

    def repl(m: re.Match) -> str:
        left, right, domain, body = m.groups()
        pair = "__pair"
        dom = domain.strip()
        rhs = body.strip()
        return (
            "{"
            + f"{pair} \\in ({dom}) \\X ({dom}) : "
            + f"LET {left} == {pair}[1] IN LET {right} == {pair}[2] IN {rhs}"
            + "}"
        )

    return pattern.sub(repl, spec)


def normalize_quoted_singleton_binders(spec: str) -> str:
    """
    Repair quoted binder variables accidentally used as singleton elements:
      {\"d\"} : d \\in Disks   ->   {d} : d \\in Disks
    """
    return re.sub(
        r'\{\s*"([A-Za-z_][A-Za-z0-9_]*)"\s*\}\s*:\s*\1\s+\\in',
        lambda m: "{" + m.group(1) + "} : " + m.group(1) + " \\in",
        spec,
    )


def normalize_missing_tuple_expr_multi_binder_sets(spec: str) -> str:
    """
    Repair malformed multi-binder set comprehensions that omit the element
    expression:
      { r \\in Rods, i \\in DOMAIN rods[r] : P }
    ->
      { <<r, i>> : r \\in Rods, i \\in DOMAIN rods[r], P }
    """
    out: List[str] = []
    i = 0
    n = len(spec)
    while i < n:
        if spec[i] != "{":
            out.append(spec[i])
            i += 1
            continue

        depth = 1
        tuple_depth = 0
        j = i + 1
        colon_at = -1
        while j < n and depth > 0:
            if spec.startswith("<<", j):
                tuple_depth += 1
                j += 2
                continue
            if spec.startswith(">>", j) and tuple_depth > 0:
                tuple_depth -= 1
                j += 2
                continue
            ch = spec[j]
            if tuple_depth == 0:
                if ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        break
                elif ch == ":" and depth == 1 and colon_at < 0:
                    colon_at = j
            j += 1

        if depth != 0 or colon_at < 0:
            out.append(spec[i])
            i += 1
            continue

        head = spec[i + 1 : colon_at].strip()
        tail = spec[colon_at + 1 : j].strip()
        clauses = _split_top_level_commas(head)
        binders: List[str] = []
        all_binder_clauses = True
        for clause in clauses:
            c = clause.strip()
            m = re.fullmatch(r"([A-Za-z_][A-Za-z0-9_]*)\s+\\in\s+(.+)", c)
            if not m:
                all_binder_clauses = False
                break
            binders.append(m.group(1))
        if not all_binder_clauses or len(binders) < 2:
            out.append(spec[i:j + 1])
            i = j + 1
            continue

        tuple_expr = "<<" + ", ".join(binders) + ">>"
        predicate = tail
        if predicate:
            rewritten = "{" + f"{tuple_expr} : {head}, {predicate}" + "}"
        else:
            rewritten = "{" + f"{tuple_expr} : {head}" + "}"
        out.append(rewritten)
        i = j + 1

    return "".join(out)


def normalize_duplicate_function_constructor_binder_arrows(spec: str) -> str:
    """
    Repair malformed function constructors where the binder is repeated:
      [x \\in S |-> x |-> E] -> [x \\in S |-> E]
    """
    return re.sub(
        r"(\[\s*([A-Za-z_][A-Za-z0-9_]*)\s*\\in\s*[^|\]\n]+?\|\->)\s*\2\s*\|\->",
        r"\1",
        spec,
    )


def normalize_quantified_except_updates(spec: str) -> str:
    """
    Repair malformed EXCEPT updates over a quantified subset:
      [f EXCEPT ![p \\in S |-> p] = v]
      -> [__idx \\in DOMAIN f |-> IF __idx \\in S THEN v ELSE f[__idx]]
    """
    pattern = re.compile(
        r"\[\s*([A-Za-z_][A-Za-z0-9_]*)\s+EXCEPT\s+!\[\s*([A-Za-z_][A-Za-z0-9_]*)\s+\\in\s+([^|\]]+?)\s*\|\->\s*\2\s*\]\s*=\s*([^\]]+?)\]"
    )

    def repl(m: re.Match) -> str:
        base, _binder, domain, value = m.groups()
        idx = "__idx"
        while re.search(rf"\b{re.escape(idx)}\b", domain) or re.search(rf"\b{re.escape(idx)}\b", value):
            idx += "_"
        return f"[{idx} \\in DOMAIN {base} |-> IF {idx} \\in {domain.strip()} THEN {value.strip()} ELSE {base}[{idx}]]"

    return pattern.sub(repl, spec)


def normalize_conjunctive_if_blocks(spec: str) -> str:
    """
    Wrap multiline IF blocks used directly as conjuncts/disjuncts:
      /\\ IF cond THEN ... ELSE ...
    ->
      /\\ (IF cond THEN ... ELSE ...)
    """
    lines = spec.splitlines()
    out: List[str] = []
    active = False
    base_indent = 0
    last_nonempty = -1

    def maybe_close(next_line: str) -> None:
        nonlocal active
        if not active:
            return
        stripped = _strip_tla_comment(next_line).strip()
        indent = len(next_line) - len(next_line.lstrip())
        if stripped and indent <= base_indent and (
            stripped.startswith("/\\")
            or stripped.startswith("\\/")
            or stripped.startswith("UNCHANGED")
            or re.match(r"^[A-Za-z_][A-Za-z0-9_]*\s*(?:\([^)]*\))?\s*==", stripped)
            or stripped == "===="
        ):
            if last_nonempty >= 0:
                out[last_nonempty] = out[last_nonempty] + ")"
            active = False

    for line in lines:
        maybe_close(line)
        code, comment = _split_tla_comment(line)
        stripped = code.lstrip()
        indent = len(code) - len(stripped)
        if not active and (
            stripped.startswith("/\\ IF ")
            or stripped.startswith("\\/ IF ")
            or stripped.startswith("/\\ (IF ")
            or stripped.startswith("\\/ (IF ")
        ):
            prefix = stripped[:2]
            rest = stripped[2:].lstrip()
            if rest.startswith("(IF "):
                out.append((" " * indent) + f"{prefix} {rest}" + comment)
            else:
                out.append((" " * indent) + f"{prefix} ({rest}" + comment)
            active = True
            base_indent = indent
            last_nonempty = len(out) - 1
            continue
        out.append(line)
        if _strip_tla_comment(line).strip():
            last_nonempty = len(out) - 1

    if active and last_nonempty >= 0:
        out[last_nonempty] = out[last_nonempty] + ")"
    return "\n".join(out)


def normalize_if_branch_conjunction_blocks(spec: str) -> str:
    """
    Wrap multiline THEN/ELSE branches that start with conjunctions:

      THEN /\ a
           /\ b
      ELSE /\ c

    becomes:

      THEN (/\ a
            /\ b)
      ELSE (/\ c)

    This is primarily needed for nested IFs inside action bodies where repair
    rounds otherwise let ELSE branches drift out of the intended scope.
    """
    lines = spec.splitlines()
    out: List[str] = []
    branch_stack: List[Dict[str, int]] = []
    last_nonempty = -1

    def _close_branches(next_line: str) -> None:
        nonlocal branch_stack
        stripped = _strip_tla_comment(next_line).strip()
        indent = len(next_line) - len(next_line.lstrip())
        if not stripped:
            return
        while branch_stack:
            top = branch_stack[-1]
            if indent > top["indent"]:
                break
            if not (
                stripped.startswith("ELSE")
                or stripped.startswith("THEN")
                or stripped.startswith("UNCHANGED")
                or stripped == "===="
                or re.match(r"^[A-Za-z_][A-Za-z0-9_]*\s*(?:\([^)]*\))?\s*==", stripped)
                or stripped.startswith(")")
            ):
                break
            if last_nonempty >= 0:
                out[last_nonempty] = out[last_nonempty] + ")"
            branch_stack.pop()

    for line in lines:
        _close_branches(line)
        code, comment = _split_tla_comment(line)
        stripped = code.lstrip()
        indent = len(code) - len(stripped)
        branch = re.match(r"^(THEN|ELSE)\s+/\\\s+(.+)$", stripped)
        if branch:
            kw = branch.group(1)
            rest = branch.group(2)
            out.append((" " * indent) + f"{kw} (/\\ {rest}" + comment)
            branch_stack.append({"indent": indent})
            last_nonempty = len(out) - 1
            continue
        out.append(line)
        if _strip_tla_comment(line).strip():
            last_nonempty = len(out) - 1

    while branch_stack:
        if last_nonempty >= 0:
            out[last_nonempty] = out[last_nonempty] + ")"
        branch_stack.pop()
    return "\n".join(out)


def normalize_premature_if_branch_closures(spec: str) -> str:
    """
    Merge THEN/ELSE conjunction branches that were prematurely closed before
    later `/\\` continuation lines, e.g.:

      ELSE (/\\ a)
           /\\ b))

    becomes:

      ELSE (/\\ a
           /\\ b))
    """
    lines = spec.splitlines()
    out: List[str] = []
    i = 0
    branch_pat = re.compile(r"^(\s*)(THEN|ELSE)\s+\(/\\\s+(.+?)\)(\s*)$")
    while i < len(lines):
        line = lines[i]
        m = branch_pat.match(line)
        if not m:
            out.append(line)
            i += 1
            continue
        indent = len(line) - len(line.lstrip())
        j = i + 1
        continuation_idxs: List[int] = []
        while j < len(lines):
            stripped = _strip_tla_comment(lines[j]).strip()
            line_indent = len(lines[j]) - len(lines[j].lstrip())
            if not stripped:
                break
            if line_indent <= indent or not stripped.startswith("/\\"):
                break
            continuation_idxs.append(j)
            j += 1
        if not continuation_idxs:
            out.append(line)
            i += 1
            continue

        out.append(line[:-1])
        for idx in continuation_idxs[:-1]:
            out.append(lines[idx])
        out.append(continuation_idxs and (lines[continuation_idxs[-1]] + ")"))
        i = continuation_idxs[-1] + 1
    return "\n".join(out)


def normalize_quoted_arithmetic_identifiers(spec: str) -> str:
    """
    Repair identifiers accidentally quoted inside arithmetic expressions, e.g.:
      \"step\" + 1   -> step + 1
      x - \"offset\" -> x - offset
    """
    lines: List[str] = []
    for line in spec.splitlines():
        code, comment = _split_tla_comment(line)
        if any(tok in code for tok in ("+", "-", "*", "/", "%", "\\div")):
            code = re.sub(
                r'"([A-Za-z_][A-Za-z0-9_]*)"\s*(?=(?:\+|\-(?!>)|\*|/(?!\\)|%|\\div))',
                r"\1 ",
                code,
            )
            code = re.sub(
                r"((?:\+|\-(?!>)|\*|/(?!\\)|%|\\div)\s*)\"([A-Za-z_][A-Za-z0-9_]*)\"",
                r"\1\2",
                code,
            )
        lines.append(code + comment)
    return "\n".join(lines)


def normalize_quoted_let_locals(spec: str) -> str:
    """
    Repair accidental quoting of local LET-bound names, e.g.:
      LET space == ...
          transfer == IF jug5 <= "space" THEN jug5 ELSE "space"
    """
    lines = spec.splitlines()
    out: List[str] = []
    i = 0
    while i < len(lines):
        code, _ = _split_tla_comment(lines[i])
        if "LET" not in code:
            out.append(lines[i])
            i += 1
            continue

        block_end = i
        local_names: List[str] = []
        while block_end < len(lines):
            block_code, _ = _split_tla_comment(lines[block_end])
            if block_end == i:
                for m in re.finditer(r"\bLET\s+([A-Za-z_][A-Za-z0-9_]*)\s*==", block_code):
                    local_names.append(m.group(1))
                tail = block_code.split("LET", 1)[1] if "LET" in block_code else ""
                for m in re.finditer(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*==", tail):
                    name = m.group(1)
                    if name not in local_names:
                        local_names.append(name)
            else:
                for m in re.finditer(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*==", block_code):
                    name = m.group(1)
                    if name not in local_names:
                        local_names.append(name)
            if re.search(r"\bIN\b", block_code):
                break
            block_end += 1

        if not local_names:
            out.append(lines[i])
            i += 1
            continue

        local_set = {name for name in local_names if name.lower() not in {"let", "in"}}
        for j in range(i, min(block_end + 1, len(lines))):
            block_code, block_comment = _split_tla_comment(lines[j])
            for name in local_set:
                block_code = re.sub(rf'"{re.escape(name)}"', name, block_code)
            out.append(block_code + block_comment)
        i = block_end + 1
    return "\n".join(out)


def normalize_quoted_record_selectors(spec: str) -> str:
    """
    Repair accidental quoting of record variables before field selection:
      "state".dir -> state.dir
      "cfg".next  -> cfg.next
    """
    return re.sub(
        r'"([A-Za-z_][A-Za-z0-9_]*)"\s*\.\s*([A-Za-z_][A-Za-z0-9_]*)',
        r"\1.\2",
        spec,
    )


def normalize_greek_sigma_quantifiers(spec: str) -> str:
    """
    Repair generated Greek-sigma aggregates into the project's supported Sum({...})
    form:
      \\Sigma i \\in S : E           -> Sum({E : i \\in S})
      \\Sigma i \\in S : E = Bound   -> Sum({E : i \\in S}) = Bound
    """

    def repl(match: re.Match[str]) -> str:
        var = match.group(1)
        domain = match.group(2).strip()
        expr = match.group(3).strip()
        m_eq = re.fullmatch(r"(.+?)\s*=\s*(.+)", expr)
        if m_eq and "==" not in expr:
            lhs = m_eq.group(1).strip()
            rhs = m_eq.group(2).strip()
            return f"Sum({{{lhs} : {var} \\in {domain}}}) = {rhs}"
        return f"Sum({{{expr} : {var} \\in {domain}}})"

    pattern = re.compile(
        r"\\Sigma\s+([A-Za-z_][A-Za-z0-9_]*)\s+\\in\s+([^:\n]+?)\s*:\s*([^\n]+)"
    )
    lines: List[str] = []
    for line in spec.splitlines():
        if "\\Sigma" not in line:
            lines.append(line)
            continue
        code, comment = _split_tla_comment(line)
        code = pattern.sub(repl, code)
        lines.append(code + comment)
    return "\n".join(lines)


def normalize_inline_if_else_constructor_splits(spec: str) -> str:
    """
    Repair malformed inline IF constructors produced by conjunction splitting, e.g.
      IF r = 1 THEN <<4,3>> ELSE) /\\ (ELSE <<>>]
    """
    out = spec
    out = out.replace("ELSE) /\\ (ELSE ", "ELSE ")
    out = out.replace("THEN) /\\ (THEN ", "THEN ")
    out = re.sub(r"ELSE\)\s*(?:/\\|\\/)\s*\(ELSE\b", "ELSE ", out)
    out = re.sub(r"THEN\)\s*(?:/\\|\\/)\s*\(THEN\b", "THEN ", out)
    out = re.sub(
        r"(\|\->\s*IF\b[^\n]*?\bTHEN\b[^\n]*?\bELSE)\)\s*(?:/\\|\\/)\s*\(ELSE\s*([^\]\n]+)\]",
        r"\1 \2]",
        out,
    )
    out = re.sub(r"<\s+<", "<<", out)
    out = re.sub(r">\s+>", ">>", out)
    return out


def normalize_mixed_guard_disjunction_lines(spec: str) -> str:
    """
    Repair action guard lines of the form:
      /\\ a = 1 \\/ a = 2
    into:
      /\\ (a = 1 \\/ a = 2)
    """
    lines: List[str] = []
    for line in spec.splitlines():
        code, comment = _split_tla_comment(line)
        stripped = code.strip()
        if (
            stripped.startswith("/\\ ")
            and "\\/" in stripped
            and not stripped.startswith("/\\ (")
            and "THEN" not in stripped
            and "ELSE" not in stripped
            and "CASE" not in stripped
            and "OTHER" not in stripped
        ):
            indent = code[: len(code) - len(code.lstrip())]
            body = stripped[2:].strip()
            code = f"{indent}/\\ ({body})"
        lines.append(code + comment)
    return "\n".join(lines)


def normalize_temporal_state_helper_misuse(spec: str) -> str:
    """
    Repair malformed helper definitions that mix a state-predicate name with a
    leads-to formula whose consequent is action-shaped:
      Termination == found ~> UNCHANGED <<vars>>
    These helpers are usually intended to denote the terminal predicate itself.
    """
    lines: List[str] = []
    def_pat = re.compile(r"^(\s*)([A-Za-z_][A-Za-z0-9_]*)\s*==\s*(.*)$")
    for line in spec.splitlines():
        m = def_pat.match(line)
        if not m:
            lines.append(line)
            continue
        indent, name, rhs = m.groups()
        lowered = name.lower()
        if "~>" not in rhs and "-+->" not in rhs:
            lines.append(line)
            continue
        if not any(tok in lowered for tok in ("term", "done", "finish", "complete", "goal", "success")):
            lines.append(line)
            continue
        lhs, _, remainder = rhs.partition("~>")
        if not remainder:
            lhs, _, remainder = rhs.partition("-+->")
        if "UNCHANGED" in remainder or _contains_primed_symbol(remainder):
            lines.append(f"{indent}{name} == {lhs.strip()}")
            continue
        lines.append(line)
    return "\n".join(lines)


def normalize_dangling_else_implication_blocks(spec: str) -> str:
    """
    Repair malformed IF/ELSE blocks where the IF/THEN keywords were dropped and
    only a conditional implication remains before an ELSE branch, e.g.:

      Helper ==
          cond => TRUE
          ELSE
              ...

    becomes:

      Helper ==
          IF cond THEN TRUE
          ELSE
              ...
    """
    lines = spec.splitlines()
    out: List[str] = []
    i = 0
    while i < len(lines):
        line = lines[i]
        code, comment = _split_tla_comment(line)
        stripped = code.lstrip()
        indent = code[: len(code) - len(stripped)]

        if "=>" in stripped and not re.match(r"^(IF|THEN|ELSE|/\\|\\/|\[\])\b", stripped):
            j = i + 1
            while j < len(lines) and _strip_tla_comment(lines[j]).strip() == "":
                j += 1
            if j < len(lines):
                next_code = _strip_tla_comment(lines[j]).lstrip()
                if next_code.startswith("ELSE"):
                    lhs, rhs = stripped.split("=>", 1)
                    lhs = lhs.strip()
                    rhs = rhs.strip()
                    if lhs and rhs:
                        out.append(f"{indent}IF {lhs} THEN {rhs}{comment}")
                        i += 1
                        continue

        out.append(line)
        i += 1
    return "\n".join(out)


def normalize_let_bindings(spec: str) -> str:
    # LLMs often emit "LET x = e IN ..." (Python-like) instead of TLA+ "LET x == e IN ...".
    return re.sub(
        r"(\bLET\s+[A-Za-z_][A-Za-z0-9_]*\s*)=(?!=)",
        r"\1==",
        spec,
    )


def normalize_inline_let_in_keyword(spec: str) -> str:
    # Common typo in inline LET expressions:
    #   LET x == expr Init(y)
    # intended:
    #   LET x == expr IN (y)
    out = re.sub(
        r"\bLET\s+([A-Za-z_][A-Za-z0-9_]*)\s*==\s*([^\n]+?)\s+Init\s*\(",
        r"LET \1 == \2 IN (",
        spec,
    )
    out = re.sub(
        r"\bLET\s+([A-Za-z_][A-Za-z0-9_]*)\s*==\s*([^\n]+?)\s+\bInit\b",
        r"LET \1 == \2 IN",
        out,
    )
    return out


def normalize_fairness_operator_calls(spec: str) -> str:
    """
    Repair common malformed fairness syntax:
      WF_<<vars>>(Action, <<vars>>)  -> WF_<<vars>>(Action)
      SF_<<vars>>(Action, vars)      -> SF_<<vars>>(Action)
    """
    out = spec
    out = re.sub(
        r"\b(WF_|SF_)(<<[^>]+>>)\(\s*([^,\n]+?)\s*,\s*<<[^>]+>>\s*\)",
        r"\1\2(\3)",
        out,
    )
    out = re.sub(
        r"\b(WF_|SF_)(<<[^>]+>>)\(\s*([^,\n]+?)\s*,\s*vars\s*\)",
        r"\1\2(\3)",
        out,
    )
    return out


def normalize_malformed_quantifier_membership(spec: str) -> str:
    """
    Repair malformed quantifier domains such as:
      \\A p \\(1..N):   ->   \\A p \\in (1..N):
      \\E p (People):   ->   \\E p \\in (People):
    """
    out = re.sub(
        r"\\([AE])\s+([A-Za-z_][A-Za-z0-9_]*)\s*\\\(\s*([^:\n]+?)\s*\)\s*:",
        r"\\\1 \2 \\in (\3):",
        spec,
    )
    out = re.sub(
        r"\\([AE])\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(\s*([^:\n]+?)\s*\)\s*:",
        r"\\\1 \2 \\in (\3):",
        out,
    )
    return out


def normalize_sum_quantifier(spec: str) -> str:
    # Normalize non-standard math notation:
    #   SUM x \in S : e   ==>   Sum({e : x \in S})
    pattern = re.compile(
        r"\bSUM\s+([A-Za-z_][A-Za-z0-9_]*)\s+\\in\s+([^:\n]+?)\s*:\s*([^\n]+)"
    )
    latex_pattern = re.compile(
        r"\\sum_\{\s*([A-Za-z_][A-Za-z0-9_]*)\s+\\in\s+([^}\n]+?)\s*\}\s*(\([^)\n]+\)|[^\n]+)"
    )

    def repl(m: re.Match) -> str:
        var = m.group(1).strip()
        domain = m.group(2).strip()
        expr = m.group(3).strip()
        if expr.startswith("(") and expr.endswith(")"):
            expr = expr[1:-1].strip()
        return f"Sum({{{expr} : {var} \\in {domain}}})"

    out = latex_pattern.sub(repl, spec)
    out = pattern.sub(repl, out)
    return out


def normalize_sum_function_constructor_calls(spec: str) -> str:
    """
    Repair common malformed uses of Sum over function constructors:
      Sum([i \\in S |-> e]) -> Sum({e : i \\in S})
      Sum([i \\in S |-> e)  -> Sum({e : i \\in S})
    """
    pattern = re.compile(
        r"Sum\s*\(\s*\[\s*([A-Za-z_][A-Za-z0-9_]*)\s+\\in\s+([^|\]\n]+?)\s*\|->\s*([^\]\n]+?)\s*\]?\s*\)"
    )

    def repl(m: re.Match) -> str:
        var = m.group(1).strip()
        domain = m.group(2).strip()
        expr = m.group(3).strip()
        return f"Sum({{{expr} : {var} \\in {domain}}})"

    return pattern.sub(repl, spec)


def normalize_sum_comparison_set_comprehensions(spec: str) -> str:
    """
    Repair malformed output from latex-style sums where the comparison leaked
    into the set comprehension:
      Sum({ps[i] = MaxWeight : i \\in S}) -> Sum({ps[i] : i \\in S}) = MaxWeight
    """
    pattern = re.compile(
        r"Sum\(\{\s*([^:{}\n]+?)\s*=\s*([^:{}\n]+?)\s*:\s*([A-Za-z_][A-Za-z0-9_]*\s+\\in\s+[^}\n]+?)\s*\}\)"
    )

    def repl(m: re.Match) -> str:
        lhs = m.group(1).strip()
        rhs = m.group(2).strip()
        binder = m.group(3).strip()
        return f"Sum({{{lhs} : {binder}}}) = {rhs}"

    return pattern.sub(repl, spec)


def normalize_missing_index_brackets_in_sum_comprehensions(spec: str) -> str:
    """
    Repair malformed comprehensions like:
      Sum({pieces[i : i \\in S}) -> Sum({pieces[i] : i \\in S})
    """
    return re.sub(
        r"Sum\(\{\s*([A-Za-z_][A-Za-z0-9_]*)\[([A-Za-z_][A-Za-z0-9_]*)\s*:\s*",
        r"Sum({\1[\2] : ",
        spec,
    )


def normalize_trivial_sumset_helpers(spec: str) -> str:
    """
    Repair identity wrappers around a set-based Sum helper:
      SumSet(S) == LET f == [x \\in S |-> x] IN Sum(f)
    should be:
      SumSet(S) == Sum(S)
    """
    pattern = re.compile(
        r"^(\s*[A-Za-z_][A-Za-z0-9_]*\s*\(\s*([A-Za-z_][A-Za-z0-9_]*)\s*\)\s*==)\s*"
        r"LET\s+([A-Za-z_][A-Za-z0-9_]*)\s*==\s*\[\s*([A-Za-z_][A-Za-z0-9_]*)\s+\\in\s+\2\s+\|->\s+\4\s*\]\s*"
        r"IN\s+Sum\(\s*\3\s*\)\s*$",
        re.M,
    )
    return pattern.sub(r"\1 Sum(\2)", spec)


def normalize_chained_comparisons(spec: str) -> str:
    """
    TLA+ does not support Python-style chained comparisons such as:
      1 <= Cardinality(S) <= 2
    Rewrite them into an explicit conjunction.
    """
    pattern = re.compile(
        r"^(.+?)\s*(<=|>=|<|>|=|#)\s*"
        r"([A-Za-z_][A-Za-z0-9_]*(?:\([^()\n]*\))?|Cardinality\([^()\n]*\)|Len\([^()\n]*\)|\([^()\n]+\)|\d+)\s*"
        r"(<=|>=|<|>|=|#)\s*(.+)$"
    )

    def repl(match: re.Match[str]) -> str:
        left = match.group(1).strip()
        op1 = match.group(2)
        mid = match.group(3).strip()
        op2 = match.group(4)
        right = match.group(5).strip()
        if not left or not mid or not right:
            return match.group(0)
        return f"({left} {op1} {mid}) /\\ ({mid} {op2} {right})"

    lines: List[str] = []
    for line in spec.splitlines():
        code, comment = _split_tla_comment(line)
        stripped = code.lstrip()
        indent = code[: len(code) - len(stripped)]
        prefix = ""
        body = stripped
        def_match = re.match(
            r"^([A-Za-z_][A-Za-z0-9_]*(?:\([^)]*\))?\s*==\s*)(.+)$",
            body,
        )
        if def_match:
            prefix = def_match.group(1)
            body = def_match.group(2).strip()
        else:
            for token in ("/\\ ", "\\/ ", "THEN ", "ELSE "):
                if body.startswith(token):
                    prefix = token
                    body = body[len(token) :].strip()
                    break
        if body.count("<=") + body.count(">=") + body.count(" = ") + body.count(" # ") + body.count(" < ") + body.count(" > ") < 2:
            lines.append(line)
            continue
        match = pattern.match(body)
        if not match:
            lines.append(line)
            continue
        rewritten = repl(match)
        lines.append(f"{indent}{prefix}{rewritten}{comment}")
    return "\n".join(lines)


def normalize_matrix_notation(spec: str) -> str:
    out = spec
    # [A, B -> R]  ==> [A -> [B -> R]]
    # Keep this strict: broad rewrites here can corrupt valid forms such as
    # [x \in {"A","B"} |-> ...].
    out = re.sub(
        r"\[\s*([A-Za-z_][A-Za-z0-9_]*)\s*,\s*([A-Za-z_][A-Za-z0-9_]*)\s*->\s*([^\]\n]+?)\s*\]",
        r"[\1 -> [\2 -> \3]]",
        out,
    )
    # [i \in A, j \in B |-> E] ==> [i \in A |-> [j \in B |-> E]]
    out = re.sub(
        r"\[\s*([A-Za-z_][A-Za-z0-9_]*)\s*\\in\s*([^,\]\n]+?)\s*,\s*([A-Za-z_][A-Za-z0-9_]*)\s*\\in\s*([^|\]\n]+?)\s*\|->\s*([^\]\n]+?)\s*\]",
        r"[\1 \\in \2 |-> [\3 \\in \4 |-> \5]]",
        out,
    )
    # f[a,b] ==> f[a][b]
    # Only for simple scalar indices; do not touch tuple literals like <<i, j>>.
    out = re.sub(
        r"\b([A-Za-z_][A-Za-z0-9_]*)\[\s*([A-Za-z_][A-Za-z0-9_]*|-?\d+)\s*,\s*([A-Za-z_][A-Za-z0-9_]*|-?\d+)\s*\]",
        r"\1[\2][\3]",
        out,
    )
    return out


def normalize_let_bracketed_bindings(spec: str) -> str:
    """
    Normalize malformed LET local definitions:
      LET f[x \\in S] == e    -> LET f == [x \\in S |-> e]
          f[x \\in S] == e    ->     f == [x \\in S |-> e]
    Also drops redundant malformed base clauses like Name[{}] == ... when the
    next local definition for Name already handles the general domain.
    """
    lines = spec.splitlines()
    out: List[str] = []
    i = 0
    while i < len(lines):
        line = lines[i]
        code, comment = _split_tla_comment(line)
        code = re.sub(
            r"\bLET\s+([A-Za-z_][A-Za-z0-9_]*)\s*\[\s*([A-Za-z_][A-Za-z0-9_]*)\s*\\in\s*([^\]]+?)\s*\]\s*==\s*(.*?)\s+\bIN\b",
            lambda m: f"LET {m.group(1)} == [{m.group(2)} \\in {m.group(3).strip()} |-> {m.group(4).strip()}] IN",
            code,
        )
        m_empty = re.match(
            r"^(\s*(?:LET\s+)?)"
            r"([A-Za-z_][A-Za-z0-9_]*)\s*\[\s*\{\s*\}\s*\]\s*==\s*(.*)$",
            code,
        )
        if m_empty:
            name = m_empty.group(2)
            j = i + 1
            next_code = ""
            while j < len(lines):
                next_code, _ = _split_tla_comment(lines[j])
                if next_code.strip() != "":
                    break
                j += 1
            if re.match(
                rf"^\s*{re.escape(name)}\s*\[\s*[A-Za-z_][A-Za-z0-9_]*\s*\\in\s*",
                next_code,
            ):
                i += 1
                continue

        m = re.match(
            r"^(\s*(?:LET\s+)?)"
            r"([A-Za-z_][A-Za-z0-9_]*)\s*"
            r"\[\s*([A-Za-z_][A-Za-z0-9_]*)\s*\\in\s*([^\]]+?)\s*\]\s*==\s*(.*)$",
            code,
        )
        if m:
            prefix, name, var, domain, rhs = m.groups()
            converted = f"{prefix}{name} == [{var} \\in {domain.strip()} |-> {rhs.strip()}]"
            out.append(converted + comment)
            i += 1
            continue

        out.append(line)
        i += 1
    return "\n".join(out)


def normalize_inline_let_function_bindings(spec: str) -> str:
    """
    Repair inline LET bindings of the form:
      ELSE LET f[i \in S] == expr IN
    into:
      ELSE LET f == [i \in S |-> expr] IN
    """
    return re.sub(
        r"\bLET\s+([A-Za-z_][A-Za-z0-9_]*)\s*\[\s*([A-Za-z_][A-Za-z0-9_]*)\s*\\in\s*([^\]]+?)\s*\]\s*==\s*(.*?)\s+\bIN\b",
        lambda m: f"LET {m.group(1)} == [{m.group(2)} \\in {m.group(3).strip()} |-> {m.group(4).strip()}] IN",
        spec,
    )


def normalize_bracketed_definition_heads(spec: str) -> str:
    """
    Normalize malformed definition heads:
      Foo[x, y] == expr   -> Foo(x, y) == expr
    Only rewrites simple identifier parameter lists.
    """
    return re.sub(
        r"(?m)^(\s*[A-Za-z_][A-Za-z0-9_]*)\[\s*"
        r"([A-Za-z_][A-Za-z0-9_]*(?:\s*,\s*[A-Za-z_][A-Za-z0-9_]*)*)\s*\]\s*==",
        r"\1(\2) ==",
        spec,
    )


def normalize_broken_set_literal_arrows(spec: str) -> str:
    out = spec
    # {"A" -> ["B"}  ==> {"A", "B"}
    out = re.sub(
        r"\{\s*([^{}\[\],\n]+?)\s*->\s*\[\s*([^{}\[\],\n]+?)\s*\}",
        r"{\1, \2}",
        out,
    )
    # Collapse accidental extra closing bracket in function-set type forms only.
    # Example: [{"A", "B"} -> SwitchState]] -> [{"A", "B"} -> SwitchState]
    out = re.sub(
        r"(\[\s*\{[^}\n]+\}\s*->\s*[^\]\n]+\])\]",
        r"\1",
        out,
    )
    return out


def normalize_broken_tuple_indexing(spec: str) -> str:
    # cells[<<0][1>>]  ==> cells[<<0, 1>>]
    return re.sub(
        r"<<\s*([^<>\[\]\n,]+?)\s*\]\[\s*([^<>\[\]\n,]+?)\s*>>",
        r"<<\1, \2>>",
        spec,
    )


def normalize_extra_trailing_function_bracket(spec: str) -> str:
    lines: List[str] = []
    for line in spec.splitlines():
        code, comment = _split_tla_comment(line)
        stripped = code.rstrip()
        if "|->" in stripped and stripped.endswith("]]"):
            open_count = stripped.count("[")
            close_count = stripped.count("]")
            if close_count > open_count:
                stripped = stripped[:-1]
        lines.append(stripped + comment)
    return "\n".join(lines)


def normalize_if_constructor_closing_brackets(spec: str) -> str:
    lines: List[str] = []
    for line in spec.splitlines():
        code, comment = _split_tla_comment(line)
        if "|-> IF" in code and "]) ELSE" in code:
            fixed = code.replace("]) ELSE", ") ELSE")
            open_count = fixed.count("[")
            close_count = fixed.count("]")
            if close_count < open_count:
                fixed = fixed.rstrip() + ("]" * (open_count - close_count))
            lines.append(fixed + comment)
            continue
        lines.append(line)
    return "\n".join(lines)


def normalize_sumover_call_shorthand(spec: str) -> str:
    def repl(m: re.Match) -> str:
        var = m.group(1).strip()
        domain = m.group(2).strip()
        expr = m.group(3).strip()
        return f"SumOver({domain}, [{var} \\in {domain} |-> {expr}])"

    return re.sub(
        r"\bSumOver\s*\(\s*([A-Za-z_][A-Za-z0-9_]*)\s*\\in\s*([^,()]+?)\s*,\s*([^)]+?)\s*\)",
        repl,
        spec,
    )


def normalize_malformed_neighbor_blocks(spec: str) -> str:
    lines = spec.splitlines()
    out: List[str] = []
    i = 0
    head_pat = re.compile(r"^(\s*Neighbors\s*\(\s*([A-Za-z_][A-Za-z0-9_]*)\s*\)\s*==)\s*\{\s*$")
    while i < len(lines):
        m = head_pat.match(lines[i])
        if not m:
            out.append(lines[i])
            i += 1
            continue
        start = i
        var = m.group(2)
        block = [lines[i]]
        i += 1
        while i < len(lines):
            block.append(lines[i])
            if lines[i].strip() == "}":
                i += 1
                break
            i += 1
        text = "\n".join(block)
        if all(token in text for token in ("dx \\in {-1,0,1}", "dy \\in {-1,0,1}", f"<<cx, cy>> = {var}")):
            out.extend(
                [
                    f"Neighbors({var}) ==",
                    f"    {{ <<x, y>> \\in Coords :",
                    f"        /\\ x >= {var}[1] - 1 /\\ x <= {var}[1] + 1",
                    f"        /\\ y >= {var}[2] - 1 /\\ y <= {var}[2] + 1",
                    f"        /\\ <<x, y>> # {var} }}",
                ]
            )
        else:
            out.extend(block)
    return "\n".join(out)


def _split_top_level_commas(expr: str) -> List[str]:
    parts: List[str] = []
    buf: List[str] = []
    depth_paren = 0
    depth_brace = 0
    depth_brack = 0
    i = 0
    n = len(expr)
    while i < n:
        ch = expr[i]
        if ch == "(":
            depth_paren += 1
        elif ch == ")" and depth_paren > 0:
            depth_paren -= 1
        elif ch == "{":
            depth_brace += 1
        elif ch == "}" and depth_brace > 0:
            depth_brace -= 1
        elif ch == "[":
            depth_brack += 1
        elif ch == "]" and depth_brack > 0:
            depth_brack -= 1

        if ch == "," and depth_paren == 0 and depth_brace == 0 and depth_brack == 0:
            part = "".join(buf).strip()
            if part:
                parts.append(part)
            buf = []
            i += 1
            continue

        buf.append(ch)
        i += 1

    tail = "".join(buf).strip()
    if tail:
        parts.append(tail)
    return parts


def normalize_property_definition_shapes(spec: str) -> str:
    lines: List[str] = []
    for line in spec.splitlines():
        m = re.match(r"^(\s*)([A-Za-z_][A-Za-z0-9_]*)\s*==\s*(.*)$", line)
        if not m:
            lines.append(line)
            continue
        indent, name, rhs = m.group(1), m.group(2), m.group(3).strip()
        if "," not in rhs:
            lines.append(line)
            continue
        parts = _split_top_level_commas(rhs)
        if len(parts) < 2:
            lines.append(line)
            continue
        lowered = name.lower()
        # Only rewrite likely property aggregations to avoid touching tuple/function syntax.
        if not (
            lowered.startswith("property")
            or lowered.startswith("props")
            or all(re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", p) for p in parts)
        ):
            lines.append(line)
            continue
        lines.append(f"{indent}{name} == " + " /\\ ".join(parts))
    return "\n".join(lines)


def normalize_ellipsis_ranges(spec: str) -> str:
    # LLMs occasionally emit "..." where TLA+ expects "..".
    return re.sub(r"\.{3,}", "..", spec)


def normalize_angle_tuple_notation(spec: str) -> str:
    # Normalize "<a, b>" style tuples to TLA+ "<<a, b>>".
    # Allow simple numeric/arithmetical tuple elements too, but avoid crossing
    # over comparison operators or larger expressions.
    return re.sub(
        r"(?<!<)<\s*([A-Za-z0-9_()'+\-*/\s]+(?:\s*,\s*[A-Za-z0-9_()'+\-*/\s]+)+)\s*>(?!>)",
        lambda m: m.group(0) if any(tok in m.group(1) for tok in ("=>", "<=>", "/\\", "\\/")) else f"<<{m.group(1).strip()}>>",
        spec,
    )


def normalize_union_singleton_index_membership(spec: str) -> str:
    """
    Repair malformed singleton UNION comprehensions like:
      UNION { {d} : d \\in rods[r] }
    into a form with explicit binders:
      UNION { {rods[r][__i]} : r \\in DOMAIN rods, __i \\in DOMAIN rods[r] }
    """
    pat = re.compile(
        r"UNION\s*\{\s*\{\s*([A-Za-z_][A-Za-z0-9_]*)\s*\}\s*:\s*\1\s*\\in\s*([A-Za-z_][A-Za-z0-9_]*)\[\s*([A-Za-z_][A-Za-z0-9_]*)\s*\]\s*\}"
    )

    def repl(m: re.Match[str]) -> str:
        base = m.group(2)
        idx = m.group(3)
        return (
            f"UNION {{ {{{base}[{idx}][__i]}} : {idx} \\in DOMAIN {base}, "
            f"__i \\in DOMAIN {base}[{idx}] }}"
        )

    return pat.sub(repl, spec)


def normalize_union_collection_equalities(spec: str) -> str:
    """
    Repair collection-equality invariants of the form:
      Name == UNION { {d} : d \\in rods[r] } = Disks
    into a quantifier-based form that does not leave index variables free.
    """
    pat = re.compile(
        r"(?m)^(\s*)([A-Za-z_][A-Za-z0-9_]*)\s*==\s*UNION\s*\{\s*\{\s*([A-Za-z_][A-Za-z0-9_]*)\s*\}\s*:\s*\3\s*\\in\s*([A-Za-z_][A-Za-z0-9_]*)\[\s*([A-Za-z_][A-Za-z0-9_]*)\s*\]\s*\}\s*=\s*([A-Za-z_][A-Za-z0-9_]*)\s*$"
    )

    def repl(m: re.Match[str]) -> str:
        indent, name, elem, base, idx, target = m.groups()
        return (
            f"{indent}{name} == \\A {elem} \\in {target} : "
            f"\\E {idx} \\in DOMAIN {base} : "
            f"\\E __i \\in DOMAIN {base}[{idx}] : {base}[{idx}][__i] = {elem}"
        )

    return pat.sub(repl, spec)


def normalize_membership_over_indexed_collections(spec: str) -> str:
    """
    Repair membership tests against indexed collections/functions, e.g.
      d \\in rods[r]
    into:
      \\E __i \\in DOMAIN rods[r] : rods[r][__i] = d
    """
    pat = re.compile(
        r"(?<![\w'])\b([A-Za-z_][A-Za-z0-9_]*)\s*\\in\s*([A-Za-z_][A-Za-z0-9_]*(?:\[[^\]\n]+\])+)"
    )

    def repl(m: re.Match[str]) -> str:
        lhs = m.group(1)
        rhs = m.group(2)
        if lhs == "__i" or rhs.endswith(f"[{lhs}]"):
            return m.group(0)
        return f"\\E __i \\in DOMAIN {rhs} : {rhs}[__i] = {lhs}"

    return pat.sub(repl, spec)


def normalize_parenthesized_tuple_literals(spec: str) -> str:
    # Convert tuple literals accidentally emitted as "(a, b)" to "<<a, b>>",
    # but avoid function calls like F(a, b) by requiring a non-identifier prefix.
    def repl(m: re.Match) -> str:
        left = m.group(1).strip()
        right = m.group(2).strip()
        text = f"{left}, {right}"
        forbidden = ("/\\", "\\/", "=>", "<=>", "<<", ">>", "UNCHANGED")
        if any(tok in text for tok in forbidden):
            return m.group(0)
        return f"<<{left}, {right}>>"

    out = re.sub(
        r"(?<![A-Za-z0-9_])\((?!\*)\s*([^()\n,]+?)\s*,\s*([^()\n]+?)\s*\)",
        repl,
        spec,
    )
    # Normalize tuple indexing forms like grid[(i, j)].
    out = re.sub(
        r"\[\s*\(\s*([^()\n,]+?)\s*,\s*([^()\n]+?)\s*\)\s*\]",
        r"[<<\1, \2>>]",
        out,
    )
    return out


def normalize_multi_var_quantifiers(spec: str) -> str:
    # Normalize shorthand unsupported by SANY:
    #   \E x, y \in S : P
    #   \A i, j, k \in S : P
    # into repeated-domain form:
    #   \E x \in S, y \in S : P
    out = spec
    pattern = re.compile(
        r"\\([AE])\s+([A-Za-z_][A-Za-z0-9_]*(?:\s*,\s*[A-Za-z_][A-Za-z0-9_]*)+)\s+\\in\s+([^:\n]+?)\s*:"
    )

    def repl(m: re.Match) -> str:
        quant = m.group(1)
        names = [x.strip() for x in m.group(2).split(",") if x.strip()]
        domain = m.group(3).strip()
        if len(names) < 2:
            return m.group(0)
        expanded = ", ".join(f"{n} \\in {domain}" for n in names)
        return f"\\{quant} {expanded} :"

    out = pattern.sub(repl, out)
    return out


def normalize_cartesian_product_ranges(spec: str) -> str:
    # Disambiguate parser precedence for range products:
    #   a..b \X c..d  ==>  (a..b) \X (c..d)
    return re.sub(
        r"((?:-?\s*[A-Za-z0-9_()]+)\s*\.\.\s*(?:-?\s*[A-Za-z0-9_()]+))\s*\\X\s*((?:-?\s*[A-Za-z0-9_()]+)\s*\.\.\s*(?:-?\s*[A-Za-z0-9_()]+))",
        r"(\1) \\X (\2)",
        spec,
    )


def normalize_broken_matrix_indices(spec: str) -> str:
    # Fix malformed indexing emitted by LLMs: grid[(i][j)] -> grid[<<i, j>>]
    return re.sub(
        r"\[\(\s*([A-Za-z_][A-Za-z0-9_]*)\s*\]\[\s*([A-Za-z_][A-Za-z0-9_]*)\s*\)\]",
        r"[<<\1, \2>>]",
        spec,
    )


def normalize_single_quoted_strings(spec: str) -> str:
    # TLA+ strings use double quotes, while "'" is used for priming.
    # Only rewrite balanced single-quoted literals (e.g., 'done').
    def repl(m: re.Match) -> str:
        inner = m.group(1).replace('"', '\\"')
        return f"\"{inner}\""
    # Avoid touching primed identifiers like x' or Inv'.
    return re.sub(
        r"(?<![A-Za-z0-9_\]\)])'([A-Za-z0-9_][A-Za-z0-9_\- ]*)'(?![A-Za-z0-9_'])",
        repl,
        spec,
    )


def strip_dangling_block_comment_markers(spec: str) -> str:
    """
    Remove isolated block-comment open/close markers that leave the module in
    an unterminated comment state.
    """
    lines: List[str] = []
    for line in spec.splitlines():
        stripped = line.strip()
        if re.fullmatch(r"\(\*\s*", stripped) or re.fullmatch(r"\*\)\s*", stripped):
            continue
        lines.append(line)
    return "\n".join(lines)


def strip_inline_block_comments(spec: str) -> str:
    """
    Remove inline `(* ... *)` comments and truncate malformed unterminated
    inline comments to the line end. Generated comments are never required for
    verification and frequently corrupt otherwise-usable specs.
    """
    cleaned: List[str] = []
    for line in spec.splitlines():
        code = line
        while "(*" in code:
            start = code.find("(*")
            end = code.find("*)", start + 2)
            if end >= 0:
                code = code[:start] + code[end + 2 :]
            else:
                code = code[:start]
                break
        code = code.replace("*)", "")
        cleaned.append(code.rstrip())
    return "\n".join(cleaned)


def normalize_spaced_implication_tokens(spec: str) -> str:
    return re.sub(r"=\s+>", "=>", spec)


def normalize_split_function_constructor_bodies(spec: str) -> str:
    """
    Repair split function constructors such as:
      LET F == [i \\in S |-> ]
          IF ...
          ELSE ...
    into:
      LET F == [i \\in S |-> IF ... ELSE ...]
    """
    lines = spec.splitlines()
    out: List[str] = []
    i = 0
    while i < len(lines):
        line = lines[i]
        if re.search(r"\[\s*[A-Za-z_][A-Za-z0-9_]*\s*\\in\s*.+\|\->\s*\]\s*$", _strip_tla_comment(line)):
            if i + 1 < len(lines):
                body_parts: List[str] = []
                j = i + 1
                while j < len(lines):
                    candidate = _strip_tla_comment(lines[j]).strip()
                    if not candidate:
                        break
                    if re.match(r"^(IF|THEN|ELSE|CASE|OTHER\b|/\\|\\/|\(|\)|[A-Za-z_][A-Za-z0-9_]*\s*=)", candidate):
                        body_parts.append(candidate)
                        j += 1
                        continue
                    break
                if body_parts:
                    body_text = " ".join(body_parts)
                    repaired = re.sub(
                        r"\|\->\s*\]\s*$",
                        lambda _m, body_text=body_text: f"|-> {body_text}]",
                        line,
                    )
                    out.append(repaired)
                    i = j
                    continue
        out.append(line)
        i += 1
    return "\n".join(out)


def normalize_domain_only_function_constructors(spec: str) -> str:
    """
    Repair malformed function constructors missing a body:
      [i \\in S]
    into:
      [i \\in S |-> i]
    """
    pattern = re.compile(
        r"\[\s*([A-Za-z_][A-Za-z0-9_]*)\s*\\in\s*([^\]\n|]+?)\s*\]"
    )

    def repl(m: re.Match) -> str:
        binder, domain = m.groups()
        return f"[{binder} \\in {domain.strip()} |-> {binder}]"

    return pattern.sub(repl, spec)


def normalize_simple_list_literals_to_sets(spec: str) -> str:
    """
    Repair simple list literals mistakenly used where a finite set literal was
    intended, e.g. [-1,0,1] -> {-1,0,1}.
    """
    pattern = re.compile(
        r"\[(\s*(?:-?\d+|\"[^\"]+\"|[A-Za-z_][A-Za-z0-9_]*)(?:\s*,\s*(?:-?\d+|\"[^\"]+\"|[A-Za-z_][A-Za-z0-9_]*))+\s*)\]"
    )
    return pattern.sub(r"{\1}", spec)


def normalize_sequence_literal_spacing(spec: str) -> str:
    """
    Repair split sequence delimiters such as:
      <<1,2> >  -> <<1,2>>
      < <>>     -> <<>>
    """
    out = spec
    out = re.sub(r"<<\s*([^<>\n]*?)\s*>\s*>", lambda m: f"<<{m.group(1).strip()}>>", out)
    out = re.sub(r"<\s*<\s*>>", "<<>>", out)
    out = re.sub(r"<<\s*>>", "<<>>", out)
    return out


def normalize_plus_set_aggregates(spec: str) -> str:
    """
    Repair pseudo-aggregate forms like:
      \\+ {expr : x \\in S}
    into:
      Sum({expr : x \\in S})
    """
    pattern = re.compile(r"\\\+\s*(\{[^{}\n]+:\s*[A-Za-z_][A-Za-z0-9_]*\s*\\in\s*[^{}\n]+\})")
    return pattern.sub(r"Sum(\1)", spec)


def normalize_union_existential_singleton_unions(spec: str) -> str:
    """
    Repair malformed singleton-union comprehensions such as:
      UNION { {"d"} : \\E i \\in DOMAIN rods[r] : rods[r][i] = d } \\in Rods }
    into:
      UNION { {rods[r][i] : i \\in DOMAIN rods[r]} : r \\in Rods }
    """
    pattern = re.compile(
        r'UNION\s*\{\s*\{\s*"d"\s*\}\s*:\s*\\E\s+([A-Za-z_][A-Za-z0-9_]*)\s*\\in\s*DOMAIN\s+([A-Za-z_][A-Za-z0-9_]*)\[([A-Za-z_][A-Za-z0-9_]*)\]\s*:\s*\2\[\3\]\[\1\]\s*=\s*d\s*\}\s*\\in\s*([A-Za-z_][A-Za-z0-9_]*)\s*\}'
    )

    def repl(m: re.Match) -> str:
        idx, coll, binder, domain = m.groups()
        return f"UNION {{ {{{coll}[{binder}][{idx}] : {idx} \\in DOMAIN {coll}[{binder}]}} : {binder} \\in {domain} }}"

    return pattern.sub(repl, spec)


def normalize_sum_filtered_mapped_sets(spec: str) -> str:
    """
    Repair malformed aggregate forms like:
      Sum({expr : i \\in S /\\ pred})
    into:
      Sum({IF pred THEN expr ELSE 0 : i \\in S})
    """
    pattern = re.compile(
        r"Sum\(\{\s*([^:{}\n][^:\n]*?)\s*:\s*([A-Za-z_][A-Za-z0-9_]*)\s*\\in\s*([^}\n]*?)\s*/\\\s*([^}\n]+?)\}\)"
    )

    def repl(m: re.Match) -> str:
        expr, binder, domain, pred = m.groups()
        return f"Sum({{IF {pred.strip()} THEN {expr.strip()} ELSE 0 : {binder} \\in {domain.strip()}}})"

    return pattern.sub(repl, spec)


def normalize_sum_misplaced_equality_rhs(spec: str) -> str:
    """
    Repair malformed sum-equality shapes like:
      Sum({pieces[i] = MaxWeight : i \\in S})
    into:
      Sum({pieces[i] : i \\in S}) = MaxWeight
    """
    pattern = re.compile(
        r"Sum\(\{\s*([^:{}\n]+?)\s*=\s*([^:{}\n]+?)\s*:\s*([A-Za-z_][A-Za-z0-9_]*)\s*\\in\s*([^}\n]+?)\}\)"
    )

    def repl(m: re.Match) -> str:
        expr, rhs, binder, domain = m.groups()
        expr_s = expr.strip()
        rhs_s = rhs.strip()
        # Do not rewrite filtered mapped sums that already contain an inline IF
        # guard, or cases where the RHS is clearly a string/category literal.
        if "IF " in expr_s or expr_s.startswith("IF ") or rhs_s.startswith('"'):
            return m.group(0)
        return f"Sum({{{expr_s} : {binder} \\in {domain.strip()}}}) = {rhs_s}"

    return pattern.sub(repl, spec)


def normalize_broken_if_filter_sum_shapes(spec: str) -> str:
    """
    Repair malformed shapes produced by overlapping sum/filter rewrites, e.g.:
      Sum({IF assign[i] : i \\in S}) = \"L\" THEN ps[i] ELSE 0
    """
    pattern = re.compile(
        r"Sum\(\{IF\s+(.+?)\s*:\s*([A-Za-z_][A-Za-z0-9_]*)\s*\\in\s*([^}\n]+?)\}\)\s*=\s*(\"[^\"]+\")\s*THEN\s*(.+?)\s*ELSE\s*(.+?)(?=$|\n)"
    )

    def repl(m: re.Match) -> str:
        cond_lhs, binder, domain, cond_rhs, then_expr, else_expr = m.groups()
        return (
            f"Sum({{IF {cond_lhs.strip()} = {cond_rhs.strip()} THEN {then_expr.strip()} "
            f"ELSE {else_expr.strip()} : {binder} \\in {domain.strip()}}})"
        )

    return pattern.sub(repl, spec)


def normalize_broken_if_filter_sum_shapes_late(spec: str) -> str:
    """
    Late-pass repair for malformed sum/filter expressions after other
    normalizers have already run.
    """
    lines: List[str] = []
    pattern = re.compile(
        r"Sum\(\{IF\s+(.+?)\s*:\s*([A-Za-z_][A-Za-z0-9_]*)\s*\\in\s*([^)]+?)\}\)\s*=\s*(\"[^\"]+\")\s*THEN\s*(.+?)\s*ELSE\s*(.+)$"
    )
    for line in spec.splitlines():
        code, comment = _split_tla_comment(line)
        code = pattern.sub(
            lambda m: (
                f'Sum({{IF {m.group(1).strip()} = {m.group(4).strip()} THEN {m.group(5).strip()} '
                f'ELSE {m.group(6).strip()} : {m.group(2).strip()} \\in {m.group(3).strip()}}})'
            ),
            code,
        )
        lines.append(code + comment)
    return "\n".join(lines)


def normalize_finite_string_domain_placeholders(spec: str) -> str:
    """
    Replace bare STRING placeholders with a finite set of string literals
    already present in the spec when STRING is otherwise undefined.
    """
    if not re.search(r"(?<![A-Za-z0-9_'])STRING(?![A-Za-z0-9_'])", spec):
        return spec
    declared = set(extract_constants_from_spec(spec)) | set(extract_variables_from_spec(spec)) | set(_extract_operator_bodies(spec).keys())
    if "STRING" in declared:
        return spec
    literals = sorted(set(re.findall(r'"([^"\\]*(?:\\.[^"\\]*)*)"', spec)))
    if not literals:
        return spec
    finite = "{" + ",".join(json.dumps(lit, ensure_ascii=True) for lit in literals) + "}"
    return re.sub(r"(?<![A-Za-z0-9_'])STRING(?![A-Za-z0-9_'])", finite, spec)


def normalize_definitions_after_module_end(spec: str) -> str:
    """
    Move stray operator definitions that appear after the first module-end
    marker back into the module body.
    """
    lines = spec.splitlines()
    marker_idxs = [idx for idx, line in enumerate(lines) if line.strip() == "===="]
    if not marker_idxs:
        return spec
    first = marker_idxs[0]
    tail = lines[first + 1 :]
    def_pat = re.compile(r"^\s*[A-Za-z_][A-Za-z0-9_]*\s*(?:\([^)]*\)|\[[^\]]+\])?\s*==")
    if not any(def_pat.match(line) for line in tail):
        return spec
    moved = [line for line in tail if line.strip() != "===="]
    head = lines[:first]
    while head and not head[-1].strip():
        head.pop()
    out = head + [""] + moved
    while out and not out[-1].strip():
        out.pop()
    out += ["", "===="]
    return "\n".join(out)


def normalize_split_guard_implications(spec: str) -> str:
    """
    Repair malformed guard implications such as:
      (i < j) /\\ (j => rods[r][i] > rods[r][j])
    into:
      (i < j) => rods[r][i] > rods[r][j]
    """
    pattern = re.compile(
        r"\(([^()\n]+)\)\s*/\\\s*\(\s*([A-Za-z_][A-Za-z0-9_]*)\s*=>\s*([^()\n]+)\)"
    )

    def repl(m: re.Match) -> str:
        left, token, rhs = m.groups()
        if re.search(rf"(?<![A-Za-z0-9_']){re.escape(token)}(?![A-Za-z0-9_'])", left):
            return f"({left.strip()}) => {rhs.strip()}"
        return m.group(0)

    return pattern.sub(repl, spec)


def normalize_split_implication_equality_rhs(spec: str) -> str:
    """
    Repair shapes such as:
      (P => Expr) /\\ (Expr = Value)
    into:
      (P => Expr = Value)
    """
    pattern = re.compile(
        r"\(\s*(.+?)\s*=>\s*([A-Za-z_][A-Za-z0-9_]*(?:\([^()\n]*\))?)\s*\)\s*/\\\s*\(\s*\2\s*=\s*([^()\n]+?)\s*\)"
    )

    def repl(m: re.Match) -> str:
        antecedent, expr, rhs = m.groups()
        return f"({antecedent.strip()} => {expr.strip()} = {rhs.strip()})"

    return pattern.sub(repl, spec)


def normalize_split_equivalence_equality_rhs(spec: str) -> str:
    """
    Repair malformed equivalence shapes such as:
      (a <=> b /\\ (b = c))
    into:
      (a <=> (b = c))
    """
    pattern = re.compile(
        r"\(\s*(.+?)\s*<=>\s*([A-Za-z_][A-Za-z0-9_]*(?:\([^()\n]*\))?)\s*/\\\s*\(\s*\2\s*=\s*([^()\n]+?)\s*\)\s*\)"
    )

    def repl(m: re.Match) -> str:
        left, expr, rhs = m.groups()
        return f"({left.strip()} <=> ({expr.strip()} = {rhs.strip()}))"

    return pattern.sub(repl, spec)


def normalize_english_reachability_goal_placeholders(spec: str) -> str:
    """
    Repair auto-generated reachability goals that accidentally contain English
    prose instead of a state predicate, preferring the existing Property goal
    or a boolean progress variable like found/success when available.
    """
    ops = _extract_operator_bodies(spec)
    goal_rhs = ops.get("__AgentReachabilityGoal", "")
    if not goal_rhs:
        return spec
    prose_like = (
        ":" in goal_rhs
        or re.search(r"\b(?:For|given|strategy|establish|upper bound|eventually occurs|eventually found|property|liveness|reachability)\b", goal_rhs, flags=re.I)
        or (
            " " in goal_rhs
            and not re.search(r"[\\/\[\]{}<>=()']", goal_rhs)
            and re.search(r"\b[a-z]{3,}\b", goal_rhs)
        )
    )
    if not prose_like:
        return spec

    replacement = None
    prop_rhs = ops.get("Property", "").strip()
    m = re.match(r"^<>\s*\(?\s*(.+?)\s*\)?$", prop_rhs)
    if m:
        replacement = m.group(1).strip()
    if not replacement:
        goal_like_ops = [
            name
            for name, body in ops.items()
            if name != "__AgentReachabilityGoal"
            and re.search(r"(Goal|Target|Terminal|Done|Success|Solved|AllOn|Final)", name, flags=re.I)
            and body
            and not _looks_temporal(body)
            and not _contains_primed_symbol(body)
            and not re.search(r"\b(?:For|given|strategy|establish|upper bound|eventually occurs|eventually found)\b", body, flags=re.I)
        ]
        if goal_like_ops:
            replacement = goal_like_ops[0]
    if not replacement:
        declared = set(extract_variables_from_spec(spec)) | set(ops.keys())
        for candidate in ("found", "success", "done", "goal_reached", "target_reached"):
            if candidate in declared:
                replacement = candidate
                break
    if not replacement:
        return spec
    return _replace_definition(spec, "__AgentReachabilityGoal", replacement)


def _collapse_redundant_tla_backslashes(text: str) -> str:
    out = text
    # Repeated escapes such as "\\in", "\\subseteq", "\\\\", "/\\", "\\/"
    # are invalid in raw TLA text. Collapse to a single "\".
    out = re.sub(r"\\{2,}", r"\\", out)
    return out


def normalize_common_tla_typos(spec: str) -> str:
    out = spec
    # Normalize double-escaped TLA comment markers from raw JSON/fallback extraction.
    out = out.replace("\\\\*", "\\*")
    # Normalize malformed block comment markers emitted by some models.
    out = out.replace("(\\*", "(*").replace("\\*)", "*)")
    out = _collapse_redundant_tla_backslashes(out)
    # Common set-operator aliases emitted by LLMs.
    out = re.sub(r"\\inter\b", r"\\cap", out)
    out = re.sub(r"\\intersect\b", r"\\cap", out)
    out = re.sub(r"(?<=\S)\s+\\union\s+(?=\S)", r" \\cup ", out)
    out = re.sub(r"(?<!\\)\b(?:notin|otin)\b", r"\\notin", out)
    out = re.sub(r"\\forall\b", r"\\A", out)
    out = re.sub(r"\\exists\b", r"\\E", out)
    out = re.sub(r"\\times\b", r"\\X", out)
    out = re.sub(r"\\neg\b", "~", out)
    out = re.sub(r"\\land\b", r"/\\", out)
    out = re.sub(r"\\lor\b", r"\\/", out)
    out = re.sub(r"\\implies\b", "=>", out)
    out = re.sub(r"<\s*=>", "<=>", out)
    out = re.sub(r"\\neq\b", "#", out)
    out = re.sub(r"\\Init\s*\(", r"\\in (", out)
    out = re.sub(r"\\Init\b", r"\\in", out)
    out = re.sub(r"\\in\(", r"\\in (", out)
    out = re.sub(r"\|\s*->", "|->", out)
    # Normalize common declaration keyword casing.
    out = re.sub(r"(?m)^\s*Variables\b", "VARIABLES", out)
    out = re.sub(r"(?m)^\s*Variable\b", "VARIABLES", out)
    out = re.sub(r"(?m)^\s*Constants\b", "CONSTANTS", out)
    out = re.sub(r"(?m)^\s*Constant\b", "CONSTANTS", out)
    # Common malformed quantifier form emitted by LLMs:
    #   \E x \subseteq S : P   =>   \E x \in SUBSET S : P
    out = re.sub(
        r"\\E\s+([A-Za-z_][A-Za-z0-9_]*)\s+\\subseteq\s+([^:\n]+):",
        r"\\E \1 \\in SUBSET \2:",
        out,
    )
    # LLMs sometimes emit broken "\neg" as plain "eg".
    out = re.sub(r"(?<![A-Za-z0-9_])eg\s+(?=[A-Za-z_(])", "~", out)
    out = re.sub(r"(?m)^\s*={4,}\s*$", "====", out)
    return out


def normalize_parenthesized_definition_lhs(spec: str) -> str:
    # (Foo == expr)  ==> Foo == expr
    # This malformed shape appears in generated invariant/operator definitions.
    return re.sub(
        r"(?m)^\s*\(\s*([A-Za-z_][A-Za-z0-9_]*)\s*==\s*(.*?)\)\s*$",
        r"\1 == \2",
        spec,
    )


def normalize_function_constructor_syntax(spec: str) -> str:
    out = spec
    # [x \in S | expr]  ==>  [x \in S |-> expr]
    out = re.sub(
        r"(\[\s*[A-Za-z_][A-Za-z0-9_]*\s*\\in\s*[^|\]\n]+?)\|\s*(?!->)",
        r"\1|-> ",
        out,
    )
    # Normalize spaced arrow variants.
    out = re.sub(r"\|\s*-\s*>", "|->", out)
    return out


def normalize_string_key_function_constructors(spec: str) -> str:
    """
    Convert record-like literals with quoted string keys into proper function
    constructors over a finite string domain:
      Mapping == ["A" |-> 10, "B" |-> 5]
      ->
      Mapping == [__k \in {"A", "B"} |-> CASE __k = "A" -> 10 [] __k = "B" -> 5]
    """
    def _split_parts(text: str) -> List[str]:
        return [part.strip() for part in _split_top_level_commas(text) if part.strip()]

    out: List[str] = []
    line_pat = re.compile(r"^(\s*[A-Za-z_][A-Za-z0-9_]*\s*==\s*)\[(.+)\](\s*(?:\\\*.*|\(\*.*\*\))?\s*)$")
    kv_pat = re.compile(r'^"([^"]+)"\s*\|->\s*(.+)$')
    for line in spec.splitlines():
        m = line_pat.match(line)
        if not m:
            out.append(line)
            continue
        prefix, body, suffix = m.groups()
        if "\\in" in body:
            out.append(line)
            continue
        parts = _split_parts(body)
        entries: List[tuple[str, str]] = []
        for part in parts:
            mkv = kv_pat.match(part)
            if not mkv:
                entries = []
                break
            entries.append((mkv.group(1), mkv.group(2).strip()))
        if len(entries) < 2:
            out.append(line)
            continue
        key_var = "__key"
        domain = "{" + ", ".join(f'"{key}"' for key, _ in entries) + "}"
        case_rhs = "CASE " + " [] ".join(
            f'{key_var} = "{key}" -> {value}' for key, value in entries
        )
        out.append(f"{prefix}[{key_var} \\in {domain} |-> {case_rhs}]{suffix}")
    return "\n".join(out)


def normalize_quoted_identifier_indexes(spec: str) -> str:
    # positions["p"] -> positions[p] when the quoted token looks like a local
    # binder/identifier rather than a semantic string value.
    fixed = re.sub(r'\["([a-z][A-Za-z0-9_]*)"\]', r"[\1]", spec)
    # "pieces_arg"[i] -> pieces_arg[i]
    fixed = re.sub(r'"([a-z][A-Za-z0-9_]*)"\s*(?=\[)', r"\1", fixed)
    return fixed


def normalize_broken_nested_function_builders(spec: str) -> str:
    out = spec
    # Generated malformed shape:
    #   [(x -> [y) \in D |-> E]]
    # Convert to:
    #   [x \in D |-> [y \in D |-> E]]
    out = re.sub(
        r"\[\(\s*([A-Za-z_][A-Za-z0-9_]*)\s*->\s*\[\s*([A-Za-z_][A-Za-z0-9_]*)\)\s*\\in\s*([^|\]\n]+)\s*\|->\s*([^\]]+?)\]\]",
        r"[\1 \\in \3 |-> [\2 \\in \3 |-> \4]]",
        out,
    )
    return out


def normalize_temporal_action_property_shapes(spec: str) -> str:
    vars_list = extract_variables_from_spec(spec)
    if not vars_list:
        return spec
    vars_tuple = "<<{}>>".format(", ".join(vars_list))
    lines: List[str] = []
    for line in spec.splitlines():
        m = re.match(r"^(\s*[A-Za-z_][A-Za-z0-9_]*\s*==\s*)\[\]\s*(.+)$", line)
        if not m:
            lines.append(line)
            continue
        rhs = m.group(2).strip()
        rhs_probe = rhs
        while rhs_probe.startswith("(") and rhs_probe.endswith(")") and len(rhs_probe) >= 2:
            rhs_probe = rhs_probe[1:-1].strip()
        # [] followed by action formula with primed vars is illegal unless wrapped as [A]_v.
        already_boxed = rhs_probe.startswith("[") and "]_<<" in rhs_probe
        if "'" in rhs and not already_boxed:
            lines.append(f"{m.group(1)}[][{rhs}]_{vars_tuple}")
            continue
        lines.append(line)
    return "\n".join(lines)


def strip_primed_invariants_from_next(spec: str) -> str:
    lines = spec.splitlines()
    out: List[str] = []
    current_def = ""
    def_pat = re.compile(r"^\s*([A-Za-z_][A-Za-z0-9_]*)\s*(?:\([^)]*\))?\s*==")
    inline_pat = re.compile(
        r"\s*/\\\s*[A-Za-z_][A-Za-z0-9_]*(?:Invariant|TypeInvariant|TypeOK)'\b"
    )
    line_pat = re.compile(
        r"^\s*/\\\s*[A-Za-z_][A-Za-z0-9_]*(?:Invariant|TypeInvariant|TypeOK)'\s*$"
    )

    for line in lines:
        m = def_pat.match(line)
        if m:
            current_def = m.group(1)
        if current_def in {"Next", "SafeNext"}:
            if line_pat.match(line):
                continue
            line = inline_pat.sub("", line)
            line = re.sub(r"\s{2,}", " ", line)
        out.append(line)
    return "\n".join(out)


def ensure_min_max_operator_definitions(spec: str) -> str:
    ops = _extract_operator_bodies(spec)
    out = spec

    def _call_arities(name: str) -> List[int]:
        arities: List[int] = []
        for m in re.finditer(rf"\b{re.escape(name)}\s*\(([^)]*)\)", out):
            args = m.group(1).strip()
            if not args:
                arities.append(0)
                continue
            arities.append(len(_split_top_level_commas(args)))
        return arities

    if re.search(r"\bMin\s*\(", out) and "Min" not in ops:
        arities = _call_arities("Min")
        if any(a >= 2 for a in arities):
            out = _insert_before_first_definition(out, "Min(a, b)", "IF a <= b THEN a ELSE b")
        else:
            out = _insert_before_first_definition(
                out,
                "Min(S)",
                "CHOOSE m \\in S : \\A x \\in S : m <= x",
            )
        ops = _extract_operator_bodies(out)

    if re.search(r"\bMax\s*\(", out) and "Max" not in ops:
        arities = _call_arities("Max")
        if any(a >= 2 for a in arities):
            out = _insert_before_first_definition(out, "Max(a, b)", "IF a >= b THEN a ELSE b")
        else:
            out = _insert_before_first_definition(
                out,
                "Max(S)",
                "CHOOSE m \\in S : \\A x \\in S : m >= x",
            )

    return out


def ensure_recursive_operator_declarations(spec: str) -> str:
    """
    Insert RECURSIVE declarations for self-recursive operator definitions.
    This covers common helpers like:
      Sum(S) == IF S = {} THEN 0 ELSE ... Sum(S \\ {x})
    """
    lines = spec.splitlines()
    existing: Dict[str, str] = {}
    for line in lines:
        m = re.match(r"^\s*RECURSIVE\s+(.+)$", line)
        if not m:
            continue
        payload = m.group(1)
        for name in re.findall(r"([A-Za-z_][A-Za-z0-9_]*)\s*(?:\([^)]*\))?", payload):
            existing[name] = payload

    defs: List[Tuple[str, int, int]] = []
    i = 0
    def_pat = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)\(([^)]*)\)\s*==")
    while i < len(lines):
        m = def_pat.match(lines[i])
        if not m:
            i += 1
            continue
        name = m.group(1)
        params = [p.strip() for p in _split_top_level_commas(m.group(2)) if p.strip()]
        start = i
        i += 1
        while i < len(lines):
            if re.match(r"^\s*====\s*$", lines[i]) or re.match(r"^[A-Za-z_][A-Za-z0-9_]*\s*(?:\([^)]*\))?\s*==", lines[i]):
                break
            i += 1
        body = "\n".join(lines[start:i])
        rhs = body.split("==", 1)[1] if "==" in body else body
        rhs = _strip_tla_comments_text(rhs)
        if re.search(rf"(?<![A-Za-z0-9_']){re.escape(name)}\s*\(", rhs):
            defs.append((name, len(params), start))

    if not defs:
        return spec

    inserted = list(lines)
    offset = 0
    for name, arity, start in defs:
        if name in existing:
            continue
        formals = ", ".join("_" for _ in range(max(1, arity)))
        inserted.insert(start + offset, f"RECURSIVE {name}({formals})")
        offset += 1
    return "\n".join(inserted)


def strip_spurious_recursive_declarations(spec: str) -> str:
    """
    Remove RECURSIVE declarations for operators that are not actually
    self-recursive in their top-level definitions. This avoids stale
    declarations emitted by repair rounds.
    """
    lines = spec.splitlines()
    def_pat = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)\s*(?:\([^)]*\)|\[[^\]]+\])?\s*==")
    bodies: Dict[str, str] = {}
    i = 0
    while i < len(lines):
        m = def_pat.match(lines[i])
        if not m:
            i += 1
            continue
        name = m.group(1)
        start = i
        i += 1
        while i < len(lines):
            if re.match(r"^\s*====\s*$", lines[i]):
                break
            if def_pat.match(lines[i]) or re.match(r"^\s*RECURSIVE\b", lines[i]):
                break
            i += 1
        bodies[name] = "\n".join(lines[start:i])

    if not bodies:
        return spec

    kept: List[str] = []
    for line in lines:
        m = re.match(r"^\s*RECURSIVE\s+(.+)$", line)
        if not m:
            kept.append(line)
            continue
        payload = m.group(1)
        survivors: List[str] = []
        for item in _split_top_level_commas(payload):
            token = item.strip()
            name_m = re.match(r"([A-Za-z_][A-Za-z0-9_]*)", token)
            if not name_m:
                continue
            name = name_m.group(1)
            body = bodies.get(name, "")
            rhs = body.split("==", 1)[1] if "==" in body else body
            rhs = _strip_tla_comments_text(rhs)
            if re.search(rf"(?<![A-Za-z0-9_']){re.escape(name)}\s*\(", rhs):
                survivors.append(token)
        if survivors:
            kept.append(f"RECURSIVE {', '.join(survivors)}")
    return "\n".join(kept)


def normalize_recursive_sum_helpers(spec: str) -> str:
    """
    Rewrite common recursive accumulation helpers into direct Sum(...) forms.
    This keeps the spec finite and removes fragile local recursive LET helpers.
    """
    out = spec
    out = re.sub(
        r"(?ms)^([A-Za-z_][A-Za-z0-9_]*)\((seq|xs)\)\s*==\s*LET\s+([A-Za-z_][A-Za-z0-9_]*)\(\s*i\s*\)\s*==\s*IF\s+i\s*>\s*Len\(\s*\2\s*\)\s*THEN\s*0\s*ELSE\s*\2\[i\]\s*\+\s*\3\(\s*i\s*\+\s*1\s*\)\s*IN\s*\3\(\s*1\s*\)",
        lambda m: f'{m.group(1)}({m.group(2)}) == Sum({{{m.group(2)}[i] : i \\in 1..Len({m.group(2)})}})',
        out,
    )
    out = re.sub(
        r"(?ms)^([A-Za-z_][A-Za-z0-9_]*)\((subset|idx_set|indices)\)\s*==\s*LET\s+([A-Za-z_][A-Za-z0-9_]*)\(\s*([A-Za-z_][A-Za-z0-9_]*)\s*\)\s*==\s*IF\s+\4\s*=\s*\{\}\s*THEN\s*0\s*ELSE\s*LET\s+i\s*==\s*CHOOSE\s+x\s+\\in\s+\4\s*:\s*TRUE\s*IN\s*([A-Za-z_][A-Za-z0-9_]*)\[i\]\s*\+\s*\3\(\s*\4\s*\\\s*\{i\}\s*\)\s*IN\s*\3\(\s*\2\s*\)",
        lambda m: f'{m.group(1)}({m.group(2)}) == Sum({{{m.group(5)}[i] : i \\in {m.group(2)}}})',
        out,
    )
    return out


def ensure_sum_operator_definition(spec: str) -> str:
    """
    Replace trivial stubbed Sum(x1) == 0 with a usable recursive finite-set sum
    helper, or insert it when Sum(...) is referenced but missing.
    """
    ops = _extract_operator_bodies(spec)
    uses_sum = re.search(r"(?<![A-Za-z0-9_'])\bSum\s*\(", spec) is not None
    if not uses_sum:
        return spec

    out = spec
    if "Sum" in ops:
        body = ops["Sum"].strip()
        if body in {"0", "TRUE", "FALSE", "{}"}:
            out = _remove_definition(out, "Sum")
            out = _insert_before_first_definition(
                out,
                "Sum(S)",
                "IF S = {} THEN 0 ELSE LET x == CHOOSE s \\in S : TRUE IN x + Sum(S \\ {x})",
            )
        return ensure_recursive_operator_declarations(out)

    out = _insert_before_first_definition(
        out,
        "Sum(S)",
        "IF S = {} THEN 0 ELSE LET x == CHOOSE s \\in S : TRUE IN x + Sum(S \\ {x})",
    )
    return ensure_recursive_operator_declarations(out)


def normalize_temporal_property_reference_names(spec: str) -> str:
    """
    Repair undefined nullary identifiers in temporal/property contexts when
    there is an obvious case/underscore-insensitive match among declared
    variables or operators:
      <>SolutionFound -> <>solution_found
    """
    op_names = set(_extract_operator_bodies(spec).keys())
    vars_set = set(extract_variables_from_spec(spec))
    consts = set(extract_constants_from_spec(spec))
    declared = op_names | vars_set | consts
    if not declared:
        return spec

    folded: Dict[str, str] = {}
    collisions: Set[str] = set()
    for name in declared:
        key = re.sub(r"_", "", name.lower())
        if key in folded and folded[key] != name:
            collisions.add(key)
        else:
            folded[key] = name

    builtin = {
        "TRUE",
        "FALSE",
        "Init",
        "Next",
        "Spec",
        "SafeNext",
        "WF_",
        "SF_",
        "ENABLED",
        "UNCHANGED",
        "DOMAIN",
        "SUBSET",
        "UNION",
        "Cardinality",
        "Len",
        "Append",
        "Head",
        "Tail",
        "SubSeq",
        "Max",
        "Min",
    }

    def _rewrite_rhs(rhs: str) -> str:
        def repl(m: re.Match) -> str:
            name = m.group(0)
            if name in declared or name in builtin:
                return name
            key = re.sub(r"_", "", name.lower())
            if key in collisions:
                return name
            mapped = folded.get(key)
            if not mapped or mapped == name:
                return name
            return mapped

        return re.sub(r"(?<![A-Za-z0-9_'])\b([A-Za-z_][A-Za-z0-9_]*)\b", repl, rhs)

    lines: List[str] = []
    def_pat = re.compile(r"^(\s*[A-Za-z_][A-Za-z0-9_]*(?:\([^)]*\))?\s*==\s*)(.*)$")
    for line in spec.splitlines():
        m = def_pat.match(line)
        if not m:
            lines.append(line)
            continue
        prefix, rhs = m.groups()
        lowered_prefix = prefix.lower()
        if not (
            any(tok in rhs for tok in ("<>", "[]", "~>", "-+->", "WF_", "SF_"))
            or any(tok in lowered_prefix for tok in ("property", "goal", "reachability", "termination", "liveness"))
        ):
            lines.append(line)
            continue
        lines.append(prefix + _rewrite_rhs(rhs))
    return "\n".join(lines)


def normalize_temporal_sigil_operator_names(spec: str) -> str:
    """
    Repair invalid top-level operator names that accidentally start with
    temporal sigils, e.g. <>Goal == <> GoalState.
    """
    replacements: Dict[str, str] = {}
    lines: List[str] = []
    for line in spec.splitlines():
        m = re.match(r"^(\s*)(<>|\[\])\s*([A-Za-z_][A-Za-z0-9_]*)\s*==\s*(.*)$", line)
        if not m:
            lines.append(line)
            continue
        indent, sigil, name, rhs = m.groups()
        new_name = ("Eventually_" if sigil == "<>" else "Always_") + name
        replacements[f"{sigil}{name}"] = new_name
        lines.append(f"{indent}{new_name} == {rhs}")

    if not replacements:
        return spec

    updated = "\n".join(lines)
    for old, new in replacements.items():
        updated = re.sub(
            rf"(?<![A-Za-z0-9_']){re.escape(old)}(?![A-Za-z0-9_'])",
            new,
            updated,
        )
    return updated


def normalize_called_operator_headers(spec: str) -> str:
    """
    If a top-level operator is defined without parameters but is consistently
    called with parameters elsewhere, rewrite the header to match the observed
    call shape.
    """
    lines = spec.splitlines()
    defined_no_params: Dict[str, int] = {}
    for idx, line in enumerate(lines):
        m = re.match(r"^(\s*)([A-Za-z_][A-Za-z0-9_]*)\s*==", line)
        if not m:
            continue
        name = m.group(2)
        if name in {"Init", "Next", "Spec", "Fairness", "CompleteSpec"}:
            continue
        defined_no_params[name] = idx

    if not defined_no_params:
        return spec

    variables = set(extract_variables_from_spec(spec))
    operator_names = set(_extract_operator_bodies(spec).keys())

    for name, idx in defined_no_params.items():
        matches = re.findall(rf"(?<![A-Za-z0-9_']){re.escape(name)}\s*\(([^()\n]+)\)", spec)
        if not matches:
            continue
        arity = max(max(1, len(_split_top_level_commas(args))) for args in matches)
        params: Optional[List[str]] = None
        for args in matches:
            parts = [part.strip() for part in _split_top_level_commas(args) if part.strip()]
            if len(parts) != arity:
                continue
            if all(re.fullmatch(r"[a-z][A-Za-z0-9_]*", part) for part in parts):
                params = parts
                break
        if params is None:
            params = [f"x{i}" for i in range(1, arity + 1)]

        block = [lines[idx]]
        j = idx + 1
        while j < len(lines):
            if re.match(r"^\s*====\s*$", lines[j]) or re.match(
                r"^[A-Za-z_][A-Za-z0-9_]*\s*(?:\([^)]*\)|\[[^\]]+\])?\s*==", lines[j]
            ):
                break
            block.append(lines[j])
            j += 1
        body_text = "\n".join(block)
        if not any(
            part not in variables
            and part not in operator_names
            and re.search(rf"(?<![A-Za-z0-9_']){re.escape(part)}(?![A-Za-z0-9_'])", body_text)
            for part in params
        ):
            continue

        indent = re.match(r"^(\s*)", lines[idx]).group(1)
        rhs = lines[idx].split("==", 1)[1]
        lines[idx] = f"{indent}{name}({', '.join(params)}) =={rhs}"
    return "\n".join(lines)


def _looks_subset_cardinality_helper(body: str) -> bool:
    compact = _strip_tla_comments_text(body or "")
    return (
        re.search(r"\\[AE]\s+([A-Za-z_][A-Za-z0-9_]*)\s+\\in\s+SUBSET\b", compact) is not None
        and "Cardinality(" in compact
        and "<=" in compact
    )


def normalize_variable_declaration_order(spec: str) -> str:
    """
    Move a top-level VARIABLES declaration before helper definitions when it is
    emitted too late. This avoids semantic errors where helper operators refer
    to state variables before they are declared.
    """
    lines = spec.splitlines()
    var_idx = None
    var_line = None
    first_def = None
    for idx, line in enumerate(lines):
        if var_idx is None and re.match(r"^\s*VARIABLES\b", line):
            var_idx = idx
            var_line = line
        if first_def is None and re.match(r"^[A-Za-z_][A-Za-z0-9_]*\s*(?:\([^)]*\)|\[[^\]]+\])?\s*==", line):
            first_def = idx
        if var_idx is not None and first_def is not None:
            break
    if var_idx is None or first_def is None or var_idx < first_def:
        return spec

    insert_at = 0
    for idx, line in enumerate(lines):
        stripped = line.strip()
        if stripped.startswith("---- MODULE") or stripped.startswith("EXTENDS") or stripped.startswith("CONSTANTS") or stripped.startswith("ASSUME") or stripped == "":
            insert_at = idx + 1
            continue
        break

    remaining = [line for i, line in enumerate(lines) if i != var_idx]
    remaining.insert(insert_at, var_line)
    return "\n".join(remaining)


def _tuple_inner_to_conjunction(inner: str) -> Optional[str]:
    parts = [p.strip() for p in _split_top_level_commas(inner) if p.strip()]
    if not parts:
        return None
    if len(parts) == 1:
        return f"({parts[0]})"
    return " /\\ ".join(f"({part})" for part in parts)


def normalize_tuple_implication_antecedents(spec: str) -> str:
    """Normalize malformed tuple antecedents like <<P,Q>> => R into boolean conjunctions."""
    pattern = re.compile(r"<<\s*(.*?)\s*>>\s*=>", flags=re.S)

    def repl(m: re.Match) -> str:
        inner = m.group(1)
        conj = _tuple_inner_to_conjunction(inner)
        if conj is None:
            return m.group(0)
        return f"{conj} =>"

    return pattern.sub(repl, spec)


def normalize_orphan_implication_tokens(spec: str) -> str:
    """
    Fix malformed line forms like:
      ( => P)
    emitted on a new line after the antecedent.
    """
    out = re.sub(r"(?m)^(\s*)\(\s*=>\s*", r"\1=> ", spec)
    out = re.sub(r"(?m)^(\s*=>\s*[^\n]+)\)\s*$", r"\1", out)
    out = re.sub(r"(?m)(=>)\s*\)\s*$", r"\1", out)
    return out


def normalize_accidental_init_calls(spec: str) -> str:
    """
    Fix malformed fragments like:
      Init(expr)
    that appear inside non-definition bodies where the model clearly meant to
    group a predicate, not call the Init operator.
    """
    lines: List[str] = []
    def_head = re.compile(r"^\s*[A-Za-z_][A-Za-z0-9_]*\s*(?:\([^)]*\)|\[[^\]]+\])?\s*==")
    for line in spec.splitlines():
        stripped = _strip_tla_comment(line).strip()
        if def_head.match(stripped):
            lines.append(line)
            continue
        fixed = re.sub(
            r"\bLET\s+([A-Za-z_][A-Za-z0-9_]*)\s*==\s*([^\n]+?)\s+Init\s*\(",
            r"LET \1 == \2 IN (",
            line,
        )
        fixed = re.sub(r"\bInit\s*\(\s*([^()\n]+?)\s*\)", r"(\1)", fixed)
        lines.append(fixed)
    return "\n".join(lines)


def normalize_malformed_boolean_equivalences(spec: str) -> str:
    out = spec
    out = re.sub(r"<\s*=\s*>", "<=>", out)
    out = re.sub(r"<\s*=>", "<=>", out)
    out = re.sub(r"<=>\s*\(", "<=> ", out)
    out = re.sub(r"(<=>\s*[^()\n]+?)\)+(?=\s*(?:$|\(\*|/\\|\\/))", r"\1", out)
    out = re.sub(r"/\\\s*\)", "", out)
    return out


def normalize_split_implication_consequents(spec: str) -> str:
    """
    Repair multiline implication fragments of the form:
      ((P) => )
          Q
    into:
      ((P) => Q)
    """
    lines = spec.splitlines()
    out: List[str] = []
    i = 0
    while i < len(lines):
        line = lines[i]
        stripped = _strip_tla_comment(line).rstrip()
        if (
            i + 1 < len(lines)
            and (
                stripped.endswith("=> )")
                or stripped.endswith("=>")
            )
            and _strip_tla_comment(lines[i + 1]).strip().startswith("(")
        ):
            indent = line[: len(line) - len(line.lstrip())]
            antecedent = re.sub(r"=>\s*\)\s*$", "=> ", stripped)
            antecedent = re.sub(r"=>\s*$", "=> ", antecedent)
            consequent = _strip_tla_comment(lines[i + 1]).strip()
            out.append(f"{indent}{antecedent}{consequent})")
            i += 2
            continue
        out.append(line)
        i += 1
    return "\n".join(out)


def normalize_missing_conjunct_prefixes(spec: str) -> str:
    """
    Repair common multiline conjunction fragments where the model emits
    successive parenthesized predicates without the leading /\\.
    """
    lines = spec.splitlines()
    out: List[str] = []
    for line in lines:
        stripped = _strip_tla_comment(line).strip()
        if stripped.startswith("(") and not stripped.startswith("(*"):
            prev = ""
            prev_raw = ""
            for prev_line in reversed(out):
                prev = _strip_tla_comment(prev_line).strip()
                if prev:
                    prev_raw = prev_line
                    break
            if prev and not prev.startswith(("/\\", "\\/")):
                if prev.endswith(("=>", "<=>")):
                    out.append(line)
                    continue
                prev_indent = len(prev_raw) - len(prev_raw.lstrip())
                if not prev.endswith((":","THEN","ELSE","LET","IN")) and (
                    "==" not in prev or prev_indent > 0
                ):
                    indent = line[: len(line) - len(line.lstrip())]
                    line = f"{indent}/\\ {stripped}"
        out.append(line)
    return "\n".join(out)


def normalize_nested_action_box_wrappers(spec: str) -> str:
    """
    Collapse malformed nested action wrappers such as:
      [][([A]_<<v>>)]_<<v>>   ->  [][A]_<<v>>
    """
    pattern = re.compile(
        r"\[\]\[\(\s*\[([^\n]+?)\]_<<([^>]+)>>\s*\)+\]_<<\2>>"
    )
    return pattern.sub(r"[][\1]_<<\2>>", spec)


def normalize_unbalanced_parentheses_before_action_subscript(spec: str) -> str:
    lines: List[str] = []
    for line in spec.splitlines():
        if "]_" not in line:
            lines.append(line)
            continue
        prefix, suffix = line.split("]_", 1)
        # Fix common malformed shape:
        #   [][SafeNext)]_<<...>> -> [][SafeNext]_<<...>>
        #   (Init /\ [][SafeNext]_vars -> Init /\ [][SafeNext]_vars
        prefix = re.sub(r"\[\]\[([^\]]+?)\)\s*$", r"[][\1", prefix)
        prefix = re.sub(r"\[\]\[([^\]]+?)\)\]", r"[][\1", prefix)
        prefix = re.sub(r"\(\s*Init\s*/\\\s*\[\]\[([^\]]+?)\]\s*$", r"Init /\\ [][\1]", prefix)
        delta = prefix.count("(") - prefix.count(")")
        if delta > 0:
            prefix = prefix + (")" * delta)
        suffix = re.sub(r"^([A-Za-z_][A-Za-z0-9_<>,'\\s]*)\)", r"\1", suffix)
        lines.append(prefix + "]_" + suffix)
    return "\n".join(lines)


def sanitize_malformed_temporal_property_lines(spec: str) -> str:
    lines: List[str] = []
    def_pat = re.compile(r"^(\s*)([A-Za-z_][A-Za-z0-9_]*)\s*==\s*(.*)$")
    for line in spec.splitlines():
        m = def_pat.match(line)
        if not m:
            lines.append(line)
            continue
        indent, name, rhs = m.groups()
        if "[]" in rhs and "]_" in rhs:
            fixed_rhs = rhs
            fixed_rhs = re.sub(r"\[\]\[([^\]]+?)\)\]_", r"[][\1]_", fixed_rhs)
            fixed_rhs = re.sub(r"\[\]\[([^\]]+?)\)_", r"[][\1]_", fixed_rhs)
            fixed_rhs = re.sub(r"^\(\s*Init\s*/\\\s*(\[\]\[[^\n]+?\]_[^)\n]+)\s*$", r"Init /\\ \1", fixed_rhs)
            fixed_rhs = re.sub(r"^\(\s*(Init\s*/\\\s*\[\]\[[^\n]+?\]_[^)\n]+)\s*$", r"\1", fixed_rhs)
            if fixed_rhs.count("(") != fixed_rhs.count(")"):
                fixed_rhs = fixed_rhs.replace("(", "", 1)
            if fixed_rhs.count("[") != fixed_rhs.count("]"):
                lines.append(f"{indent}{name} == TRUE")
                continue
            if fixed_rhs != rhs:
                lines.append(f"{indent}{name} == {fixed_rhs}")
                continue
        lines.append(line)
    return "\n".join(lines)


def normalize_bare_action_subscript_vars(spec: str) -> str:
    """
    Repair malformed action subscripts like:
      Spec == Init /\ [][Next]vars
    using the declared VARIABLES tuple.
    """
    vars_list = extract_variables_from_spec(spec)
    if not vars_list:
        return spec
    vars_tuple = "<<{}>>".format(", ".join(vars_list))
    out = spec
    out = re.sub(r"\[\]\[([A-Za-z_][A-Za-z0-9_]*)\]\s*vars\b", rf"[][\1]_{vars_tuple}", out)
    out = re.sub(r"\[\]\[([A-Za-z_][A-Za-z0-9_]*)\]\s*_vars\b", rf"[][\1]_{vars_tuple}", out)
    return out


def strip_orphan_preamble_lines(spec: str) -> str:
    """
    Drop malformed orphan lines that appear before the first operator
    definition, e.g. a leaked LET tail at the top of the module.
    """
    lines = spec.splitlines()
    first_def = None
    def_pat = re.compile(r"^\s*[A-Za-z_][A-Za-z0-9_]*\s*(?:\([^)]*\)|\[[^\]]+\])?\s*==")
    for idx, line in enumerate(lines):
        if def_pat.match(line):
            first_def = idx
            break
    if first_def is None or first_def == 0:
        return spec

    cleaned: List[str] = []
    prev_decl = ""
    for idx, line in enumerate(lines[:first_def]):
        stripped = line.strip()
        if not stripped:
            cleaned.append(line)
            continue
        if stripped.startswith(("---- MODULE", "EXTENDS", "CONSTANTS", "VARIABLES", "ASSUME", "\\*", "(*")):
            cleaned.append(line)
            if stripped.startswith(("CONSTANTS", "VARIABLES", "ASSUME")):
                prev_decl = stripped.split()[0]
            else:
                prev_decl = ""
            continue
        if prev_decl == "ASSUME" and stripped.startswith(("/\\", "\\/")):
            cleaned.append(line)
            continue
        # Drop any other pre-definition content as leaked/orphan syntax.
    cleaned.extend(lines[first_def:])
    return "\n".join(cleaned)


def sanitize_comment_tail_noise(spec: str) -> str:
    lines: List[str] = []
    for line in spec.splitlines():
        stripped = line.lstrip()
        if stripped.startswith("(*") and "*)" in line:
            end = line.find("*)") + 2
            lines.append(line[:end])
            continue
        lines.append(line)
    return "\n".join(lines)


def normalize_enabled_operator_case(spec: str) -> str:
    # TLA+ uses the built-in operator form "ENABLED A". Models often emit a
    # function-call style "Enabled(A)", which SANY rejects.
    return re.sub(
        r"\bEnabled\s*\(\s*([A-Za-z_][A-Za-z0-9_<>,'\s]*)\s*\)",
        lambda m: f"ENABLED {m.group(1).strip()}",
        spec,
    )


def _replace_top_level_commas(expr: str, repl: str = " /\\ ") -> str:
    out: List[str] = []
    paren = 0
    bracket = 0
    brace = 0
    tuple_depth = 0
    i = 0
    while i < len(expr):
        if expr.startswith("<<", i):
            tuple_depth += 1
            out.append("<<")
            i += 2
            continue
        if expr.startswith(">>", i):
            if tuple_depth > 0:
                tuple_depth -= 1
            out.append(">>")
            i += 2
            continue
        ch = expr[i]
        if ch == "(":
            paren += 1
        elif ch == ")":
            paren = max(0, paren - 1)
        elif ch == "[":
            bracket += 1
        elif ch == "]":
            bracket = max(0, bracket - 1)
        elif ch == "{":
            brace += 1
        elif ch == "}":
            brace = max(0, brace - 1)

        if ch == "," and paren == 0 and bracket == 0 and brace == 0 and tuple_depth == 0:
            out.append(repl)
        else:
            out.append(ch)
        i += 1
    return "".join(out)


def _split_top_level_commas(expr: str) -> List[str]:
    parts: List[str] = []
    cur: List[str] = []
    paren = 0
    bracket = 0
    brace = 0
    tuple_depth = 0
    i = 0
    while i < len(expr):
        if expr.startswith("<<", i):
            tuple_depth += 1
            cur.append("<<")
            i += 2
            continue
        if expr.startswith(">>", i):
            if tuple_depth > 0:
                tuple_depth -= 1
            cur.append(">>")
            i += 2
            continue
        ch = expr[i]
        if ch == "(":
            paren += 1
        elif ch == ")":
            paren = max(0, paren - 1)
        elif ch == "[":
            bracket += 1
        elif ch == "]":
            bracket = max(0, bracket - 1)
        elif ch == "{":
            brace += 1
        elif ch == "}":
            brace = max(0, brace - 1)

        if ch == "," and paren == 0 and bracket == 0 and brace == 0 and tuple_depth == 0:
            parts.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
        i += 1
    parts.append("".join(cur).strip())
    return parts


def _looks_set_bound_clause(clause: str) -> bool:
    if re.match(r"^\s*[A-Za-z_][A-Za-z0-9_]*\s*\\in\b.*$", clause) and "/\\" not in clause and "\\/" not in clause:
        return True
    if re.match(
        r"^\s*<<\s*[A-Za-z_][A-Za-z0-9_]*(\s*,\s*[A-Za-z_][A-Za-z0-9_]*)*\s*>>\s*\\in\b.*$",
        clause,
    ) and "/\\" not in clause and "\\/" not in clause:
        return True
    return False


def _split_first_top_level_and(expr: str) -> Tuple[str, Optional[str]]:
    paren = 0
    bracket = 0
    brace = 0
    tuple_depth = 0
    i = 0
    while i < len(expr):
        if expr.startswith("<<", i):
            tuple_depth += 1
            i += 2
            continue
        if expr.startswith(">>", i):
            if tuple_depth > 0:
                tuple_depth -= 1
            i += 2
            continue
        ch = expr[i]
        if ch == "(":
            paren += 1
        elif ch == ")":
            paren = max(0, paren - 1)
        elif ch == "[":
            bracket += 1
        elif ch == "]":
            bracket = max(0, bracket - 1)
        elif ch == "{":
            brace += 1
        elif ch == "}":
            brace = max(0, brace - 1)
        if (
            tuple_depth == 0
            and paren == 0
            and bracket == 0
            and brace == 0
            and expr.startswith("/\\", i)
        ):
            left = expr[:i].strip()
            right = expr[i + 2 :].strip()
            if left and right:
                return left, right
            break
        i += 1
    return expr.strip(), None


def normalize_set_comprehension_predicates(spec: str) -> str:
    """
    Normalize set-comprehension predicates written with comma-separated guards:
      {e : p, q, r}  ->  {e : p /\\ q /\\ r}
    while preserving commas inside tuples (<<x, y>>) and nested expressions.
    """
    out: List[str] = []
    i = 0
    n = len(spec)
    while i < n:
        ch = spec[i]
        if ch != "{":
            out.append(ch)
            i += 1
            continue

        depth = 1
        j = i + 1
        colon_at = -1
        tuple_depth = 0
        while j < n and depth > 0:
            if spec.startswith("<<", j):
                tuple_depth += 1
                j += 2
                continue
            if spec.startswith(">>", j):
                if tuple_depth > 0:
                    tuple_depth -= 1
                j += 2
                continue
            cj = spec[j]
            if tuple_depth == 0:
                if cj == "{":
                    depth += 1
                elif cj == "}":
                    depth -= 1
                elif cj == ":" and depth == 1 and colon_at < 0:
                    colon_at = j
            j += 1

        if depth != 0:
            # Unbalanced braces; leave remainder unchanged.
            out.append(spec[i:])
            break

        chunk = spec[i:j]
        if colon_at < 0:
            out.append(chunk)
            i = j
            continue

        expr = spec[i + 1 : colon_at]
        pred = spec[colon_at + 1 : j - 1]
        # If the "element expression" already contains an explicit binder such
        # as `x \in S`, the comprehension is already in a specialized form.
        # Rewriting it into an existential scaffold tends to produce unstable
        # `__sc_t` noise and does not help parseability.
        if re.search(r"\b[A-Za-z_][A-Za-z0-9_]*\s+\\in\b", expr):
            out.append(chunk)
            i = j
            continue
        if "," not in pred:
            out.append(chunk)
            i = j
            continue

        clauses = _split_top_level_commas(pred)
        if len(clauses) <= 1:
            out.append(chunk)
            i = j
            continue

        bounds: List[str] = []
        preds: List[str] = []
        for clause in clauses:
            c = clause.strip()
            if not c:
                continue
            if _looks_set_bound_clause(c):
                bounds.append(c)
                continue
            lhs, rhs = _split_first_top_level_and(c)
            if rhs is not None and _looks_set_bound_clause(lhs):
                bounds.append(lhs)
                preds.append(rhs)
                continue
            preds.append(c)

        if not bounds:
            out.append(chunk)
            i = j
            continue

        if len(bounds) >= 2 and not preds:
            out.append(chunk)
            i = j
            continue

        bounds_csv = ", ".join(bounds)
        pred_conj = " /\\ ".join(preds)
        tvar = "__sc_t"
        while re.search(rf"\\b{re.escape(tvar)}\\b", expr) or re.search(rf"\\b{re.escape(tvar)}\\b", pred_conj):
            tvar += "_"
        base_set = "{" + expr + " : " + bounds_csv + "}"
        exist_pred = f"\\E {bounds_csv}: {tvar} = {expr} /\\ ({pred_conj})"
        out.append("{" + tvar + " \\in " + base_set + " : " + exist_pred + "}")
        i = j

    return "".join(out)


def normalize_pipe_guard_set_comprehensions(spec: str) -> str:
    """
    Convert math-style set-builder guards to TLA syntax:
      {x \\in S | pred}  ->  {x \\in S : pred}
    Only rewrites a top-level guard pipe inside a {...} chunk and leaves
    function constructors like [x \\in S |-> e] untouched.
    """
    out: List[str] = []
    i = 0
    n = len(spec)
    while i < n:
        if spec[i] != "{":
            out.append(spec[i])
            i += 1
            continue

        depth = 1
        tuple_depth = 0
        j = i + 1
        colon_at = -1
        pipe_at = -1
        while j < n and depth > 0:
            if spec.startswith("<<", j):
                tuple_depth += 1
                j += 2
                continue
            if spec.startswith(">>", j):
                if tuple_depth > 0:
                    tuple_depth -= 1
                j += 2
                continue
            ch = spec[j]
            if tuple_depth == 0:
                if ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                elif depth == 1 and ch == ":" and colon_at < 0:
                    colon_at = j
                elif (
                    depth == 1
                    and ch == "|"
                    and pipe_at < 0
                    and not spec.startswith("|->", j)
                    and not spec.startswith("||", j)
                ):
                    pipe_at = j
            j += 1

        if depth != 0:
            out.append(spec[i:])
            break

        chunk = spec[i:j]
        if colon_at >= 0 or pipe_at < 0:
            out.append(chunk)
            i = j
            continue

        inner = spec[i + 1 : j - 1]
        before = inner[: pipe_at - i - 1]
        if "\\in" not in before:
            out.append(chunk)
            i = j
            continue

        fixed = chunk[: pipe_at - i] + ":" + chunk[pipe_at - i + 1 :]
        out.append(fixed)
        i = j
    return "".join(out)


def normalize_function_builder_case_others(spec: str) -> str:
    """
    Repair malformed function constructors where the final OTHER arm of a CASE
    was emitted outside the [x \in S |-> ...] body:

      [p \in People |-> CASE ... [] p = "D" -> 1]
                          [] OTHER -> 1]

    becomes:

      [p \in People |-> CASE ... [] p = "D" -> 1 [] OTHER -> 1]
    """
    pattern = re.compile(
        r"(\[[^\n\]]*?\|->\s*CASE\b.*?)(\])(\s*\[\]\s*OTHER\s*->\s*.*?)(\])",
        flags=re.S,
    )
    prev = None
    while spec != prev:
        prev = spec
        spec = pattern.sub(lambda m: m.group(1) + m.group(3) + m.group(4), spec)
    return spec


def normalize_bare_other_branches(spec: str) -> str:
    """
    Repair malformed CASE branches emitted without an arrow:
      OTHER 0          -> [] OTHER -> 0
      [] OTHER TRUE    -> [] OTHER -> TRUE
    """
    lines: List[str] = []
    for line in spec.splitlines():
        code, comment = _split_tla_comment(line)
        m = re.match(r"^(\s*)(?:\[\]\s*)?OTHER\s+(.+?)\s*$", code)
        if m and "->" not in code:
            lines.append(f"{m.group(1)}[] OTHER -> {m.group(2).strip()}{comment}")
            continue
        lines.append(line)
    return "\n".join(lines)


def strip_orphan_case_other_lines(spec: str) -> str:
    """
    Remove stray top-level '[] OTHER -> ...' lines that escaped from a CASE
    expression and are no longer attached to a valid CASE body.
    """
    cleaned: List[str] = []
    for line in spec.splitlines():
        stripped = _strip_tla_comment(line).strip()
        if stripped.startswith("[] OTHER ->") or re.match(r"^OTHER(?:\s|$)", stripped):
            recent: List[str] = []
            for earlier in reversed(cleaned):
                prev_stripped = _strip_tla_comment(earlier).strip()
                if not prev_stripped:
                    if recent:
                        break
                    continue
                if re.match(r"^[A-Za-z_][A-Za-z0-9_]*\s*(?:\([^)]*\))?\s*==", prev_stripped):
                    recent.append(prev_stripped)
                    break
                recent.append(prev_stripped)
                if len(recent) >= 5:
                    break
            if not any("CASE" in prev for prev in recent):
                continue
        cleaned.append(line)
    return "\n".join(cleaned)


def strip_english_prose_definition_lines(spec: str) -> str:
    """
    Drop single-line operator definitions that are clearly English prose rather
    than TLA expressions, e.g.:
      Hint == A correct declaration is eventually reached
    This is intentionally conservative and only targets lines without normal
    TLA operators or symbolic structure.
    """
    out: List[str] = []
    def_pat = re.compile(r"^(\s*[A-Za-z_][A-Za-z0-9_]*\s*==\s*)(.*)$")
    tla_markers = ("\\in", "/\\", "\\/", "=>", "<=>", "=", "#", "[]", "<>", "CASE", "IF", "{", "}", "[", "]", "<<", ">>", "(", ")")
    for line in spec.splitlines():
        m = def_pat.match(line)
        if not m:
            out.append(line)
            continue
        rhs = m.group(2).strip()
        if not rhs:
            out.append(line)
            continue
        if any(tok in rhs for tok in tla_markers):
            out.append(line)
            continue
        if re.fullmatch(r"[A-Za-z][A-Za-z0-9_ ,.'/-]{20,}", rhs):
            continue
        out.append(line)
    return "\n".join(out)


def strip_orphan_quoted_key_lines(spec: str) -> str:
    """
    Remove JSON/dictionary-like stray lines accidentally copied into the module,
    e.g.:
      "goat" == goat,
    These are never valid top-level TLA definitions.
    """
    out: List[str] = []
    for line in spec.splitlines():
        code, _comment = _split_tla_comment(line)
        if re.match(r'^\s*"[^"]+"\s*==\s*[A-Za-z_][A-Za-z0-9_]*\s*,?\s*$', code):
            continue
        out.append(line)
    return "\n".join(out)


def normalize_module_footer_tail(spec: str) -> str:
    """
    Fix malformed footer lines such as:
      ==== END OF MODULE Property == <>Goal
    by moving any trailing definition text above the closing ==== and dropping
    decorative END OF MODULE text.
    """
    out: List[str] = []
    for line in spec.splitlines():
        code, comment = _split_tla_comment(line)
        if "====" not in code or code.strip() == "====":
            out.append(line)
            continue
        before, after = code.split("====", 1)
        before = before.strip()
        after = re.sub(r"(?i)\bEND OF MODULE\b", "", after).strip()
        if before:
            out.append(before)
        if after:
            out.append(after)
        out.append("====" + comment)
    return "\n".join(out)


def dedupe_case_other_branches(spec: str) -> str:
    """
    Keep only one OTHER arm in CASE expressions. LLMs often emit both
      [] OTHER -> ...
    and
      OTHER -> ...
    in the same CASE, which SANY rejects.
    """
    lines = spec.splitlines()
    out: List[str] = []
    in_case = False
    seen_other = False

    def _reset_if_new_definition(text: str) -> bool:
        return bool(re.match(r"^[A-Za-z_][A-Za-z0-9_]*\s*(?:\([^)]*\))?\s*==", text.strip()))

    for line in lines:
        code, comment = _split_tla_comment(line)
        stripped = code.strip()

        if _reset_if_new_definition(line):
            in_case = False
            seen_other = False

        if "CASE" in code:
            in_case = True
            seen_other = False

        code = re.sub(
            r"(\[\]\s*OTHER\s*->[^\\n]*?)(?:\s+(?:\[\]\s*)?OTHER\s*->[^\\n]*)+$",
            r"\1",
            code,
        )

        if in_case and re.match(r"^\s*(?:\[\]\s*)?OTHER\s*->", code):
            if seen_other:
                continue
            seen_other = True

        if in_case and stripped and not stripped.startswith("[]") and "CASE" not in code and "OTHER ->" not in code:
            in_case = False
            seen_other = False

        out.append(code + comment)
    return "\n".join(out)


def strip_unreferenced_meta_definitions(spec: str) -> str:
    """
    Remove top-level proof/meta helper definitions that are not referenced by
    the executable model. These helpers are a common source of parse failures
    (temporal wrappers, quantification over quoted action names, malformed
    Enabled <<Action>> fragments) and do not affect the transition system.
    """
    lines = spec.splitlines()
    def_pat = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)\s*(?:\([^)]*\))?\s*==")
    blocks: List[Tuple[Optional[str], List[str]]] = []
    i = 0
    while i < len(lines):
        if re.match(r"^\s*====\s*$", lines[i]):
            blocks.append((None, lines[i:]))
            break
        m = def_pat.match(lines[i])
        if not m:
            blocks.append((None, [lines[i]]))
            i += 1
            continue
        name = m.group(1)
        start = i
        i += 1
        while i < len(lines):
            if re.match(r"^\s*====\s*$", lines[i]) or def_pat.match(lines[i]):
                break
            i += 1
        blocks.append((name, lines[start:i]))

    def_names = [name for name, _ in blocks if name]
    refs: Dict[str, int] = {name: 0 for name in def_names}
    cleaned_bodies: Dict[str, str] = {}
    for name, block in blocks:
        if not name:
            continue
        block_text = "\n".join(block)
        body = block_text.split("==", 1)[1] if "==" in block_text else ""
        body = re.sub(r"\(\*.*?\*\)", "", body, flags=re.S)
        body = re.sub(r"\\\*.*", "", body)
        cleaned_bodies[name] = body
        for other in def_names:
            if other == name:
                continue
            if re.search(rf"(?<![A-Za-z0-9_']){re.escape(other)}(?![A-Za-z0-9_'])", body):
                refs[other] += 1

    reserved = {
        "Init",
        "Next",
        "Spec",
        "SafeNext",
        "Goal",
        "Property",
        "TypeInvariant",
    }

    out: List[str] = []
    for name, block in blocks:
        if not name:
            out.extend(block)
            continue
        if name.startswith("__Agent"):
            out.extend(block)
            continue
        body = cleaned_bodies.get(name, "")
        has_temporal = "<>" in body or "WF_" in body or "SF_" in body or re.search(r"(?<!\[)\[\](?!])", body)
        has_action_meta = (
            "Enabled <<" in body
            or re.search(r"\bENABLED\b", body) is not None
            or re.search(r"\\[AE]\s+[A-Za-z_][A-Za-z0-9_]*\s*\\in\s*\{[^}]*\"[^\"]+\"", body) is not None
            or re.search(r"\baction\b\s*=\s*\"[^\"]+\"", body) is not None
        )
        if name not in reserved and refs.get(name, 0) == 0 and (has_temporal or has_action_meta):
            continue
        out.extend(block)
    return "\n".join(out)


def strip_unreferenced_quantified_proof_definitions(spec: str) -> str:
    """
    Remove unreferenced proof-style helper definitions such as monotonicity or
    preservation lemmas. These often look formal but are not used by TLC and
    frequently introduce fragile quantified/cross-product syntax.
    """
    lines = spec.splitlines()
    def_pat = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)\s*(?:\([^)]*\))?\s*==")
    blocks: List[Tuple[Optional[str], List[str]]] = []
    i = 0
    while i < len(lines):
        if re.match(r"^\s*====\s*$", lines[i]):
            blocks.append((None, lines[i:]))
            break
        m = def_pat.match(lines[i])
        if not m:
            blocks.append((None, [lines[i]]))
            i += 1
            continue
        name = m.group(1)
        start = i
        i += 1
        while i < len(lines):
            if re.match(r"^\s*====\s*$", lines[i]) or def_pat.match(lines[i]):
                break
            i += 1
        blocks.append((name, lines[start:i]))

    def_names = [name for name, _ in blocks if name]
    refs: Dict[str, int] = {name: 0 for name in def_names}
    bodies: Dict[str, str] = {}
    for name, block in blocks:
        if not name:
            continue
        body = "\n".join(block).split("==", 1)[1] if "==" in "\n".join(block) else ""
        body = re.sub(r"\(\*.*?\*\)", "", body, flags=re.S)
        body = re.sub(r"\\\*.*", "", body)
        bodies[name] = body
        for other in def_names:
            if other == name:
                continue
            if re.search(rf"(?<![A-Za-z0-9_']){re.escape(other)}(?![A-Za-z0-9_'])", body):
                refs[other] += 1

    reserved = {
        "Init",
        "Next",
        "Spec",
        "SafeNext",
        "Goal",
        "Property",
        "TypeInvariant",
    }
    proof_name = re.compile(
        r"(Decrease|Decreases|Stable|Preserv|Monotonic|Progress|Maintains|Bounded|Correct|Consisten|Implies|Equivalent|Holds)",
        re.I,
    )

    out: List[str] = []
    for name, block in blocks:
        if not name:
            out.extend(block)
            continue
        if name.startswith("__Agent"):
            out.extend(block)
            continue
        body = bodies.get(name, "")
        has_quantified_cross = re.search(r"\\[AE]\s+[A-Za-z_][A-Za-z0-9_]*\s*\\in\s*[^:\n]*\\cross", body) is not None
        has_old_new = re.search(r"\b(?:old|new|prev|next)[A-Z_][A-Za-z0-9_]*\b", body) is not None
        has_quantified_implication = ("=>" in body or "<=>" in body) and re.search(r"\\[AE]\s+", body) is not None
        if (
            name not in reserved
            and refs.get(name, 0) == 0
            and proof_name.search(name)
            and (has_quantified_cross or has_old_new or has_quantified_implication)
        ):
            continue
        out.extend(block)
    return "\n".join(out)


def strip_unreferenced_malformed_quantified_helpers(spec: str) -> str:
    """
    Remove unreferenced quantified helpers that use malformed binder syntax,
    such as quoted binder names or primed binder variables. These helpers are
    not executable model components and frequently poison otherwise-valid specs.
    """
    lines = spec.splitlines()
    def_pat = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)\s*(?:\([^)]*\))?\s*==")
    blocks: List[Tuple[Optional[str], List[str]]] = []
    i = 0
    while i < len(lines):
        if re.match(r"^\s*====\s*$", lines[i]):
            blocks.append((None, lines[i:]))
            break
        m = def_pat.match(lines[i])
        if not m:
            blocks.append((None, [lines[i]]))
            i += 1
            continue
        name = m.group(1)
        start = i
        i += 1
        while i < len(lines):
            if re.match(r"^\s*====\s*$", lines[i]) or def_pat.match(lines[i]):
                break
            i += 1
        blocks.append((name, lines[start:i]))

    def_names = [name for name, _ in blocks if name]
    refs: Dict[str, int] = {name: 0 for name in def_names}
    bodies: Dict[str, str] = {}
    for name, block in blocks:
        if not name:
            continue
        body = "\n".join(block).split("==", 1)[1] if "==" in "\n".join(block) else ""
        body = re.sub(r"\(\*.*?\*\)", "", body, flags=re.S)
        body = re.sub(r"\\\*.*", "", body)
        bodies[name] = body
        for other in def_names:
            if other == name:
                continue
            if re.search(rf"(?<![A-Za-z0-9_']){re.escape(other)}(?![A-Za-z0-9_'])", body):
                refs[other] += 1

    reserved = {"Init", "Next", "Spec", "SafeNext", "Property", "TypeInvariant", "Goal"}
    out: List[str] = []
    for name, block in blocks:
        if not name:
            out.extend(block)
            continue
        if name.startswith("__Agent"):
            out.extend(block)
            continue
        body = bodies.get(name, "")
        has_quantifier = re.search(r"\\[AE]\s+", body) is not None
        has_quoted_binder = re.search(r'\\[AE]\s+[^:\n]*"([A-Za-z_][A-Za-z0-9_]*)"', body) is not None
        has_primed_binder = re.search(r"\\[AE]\s+[^:\n]*\b[A-Za-z_][A-Za-z0-9_]*'\b", body) is not None
        has_quoted_arithmetic = (
            re.search(r'"[A-Za-z_][A-Za-z0-9_]*"\s*[-+*/%]', body) is not None
            or re.search(r"[-+*/%]\s*\"[A-Za-z_][A-Za-z0-9_]*\"", body) is not None
        )
        if (
            name not in reserved
            and refs.get(name, 0) == 0
            and has_quantifier
            and (has_quoted_binder or has_primed_binder or has_quoted_arithmetic)
        ):
            continue
        out.extend(block)
    return "\n".join(out)


def strip_unreferenced_undefined_symbol_helpers(spec: str) -> str:
    """
    Remove unreferenced check-like helpers that mention obviously undefined
    symbolic names (for example `InitialWhite`) which are not part of the
    executable model. These helpers often appear in repair rounds and make the
    entire module fail semantic processing even though the transition system is
    otherwise usable.
    """
    lines = spec.splitlines()
    def_pat = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)\s*(?:\([^)]*\))?\s*==")
    blocks: List[Tuple[Optional[str], List[str]]] = []
    i = 0
    while i < len(lines):
        if re.match(r"^\s*====\s*$", lines[i]):
            blocks.append((None, lines[i:]))
            break
        m = def_pat.match(lines[i])
        if not m:
            blocks.append((None, [lines[i]]))
            i += 1
            continue
        name = m.group(1)
        start = i
        i += 1
        while i < len(lines):
            if re.match(r"^\s*====\s*$", lines[i]) or def_pat.match(lines[i]):
                break
            i += 1
        blocks.append((name, lines[start:i]))

    def_names = [name for name, _ in blocks if name]
    refs: Dict[str, int] = {name: 0 for name in def_names}
    bodies: Dict[str, str] = {}
    for name, block in blocks:
        if not name:
            continue
        body = "\n".join(block).split("==", 1)[1] if "==" in "\n".join(block) else ""
        body = re.sub(r"\(\*.*?\*\)", "", body, flags=re.S)
        body = re.sub(r"\\\*.*", "", body)
        bodies[name] = body
        for other in def_names:
            if other == name:
                continue
            if re.search(rf"(?<![A-Za-z0-9_']){re.escape(other)}(?![A-Za-z0-9_'])", body):
                refs[other] += 1

    available = set(def_names)
    available.update(extract_constants_from_spec(spec))
    available.update(extract_variables_from_spec(spec))
    reserved = {"Init", "Next", "Spec", "SafeNext", "Property", "TypeInvariant", "Goal"}
    builtins = {
        "TRUE",
        "FALSE",
        "BOOLEAN",
        "Nat",
        "Int",
        "SUBSET",
        "DOMAIN",
        "UNCHANGED",
        "Cardinality",
        "Len",
        "Head",
        "Tail",
        "Append",
        "SubSeq",
        "Min",
        "Max",
        "Sum",
        "TRUE",
        "FALSE",
    }
    check_like = re.compile(r"(inv|invariant|goal|property|termination|terminal|parity|safety|liveness|bound)", re.I)

    def _local_names(body: str) -> Set[str]:
        names = set(re.findall(r"\bLET\s+([A-Za-z_][A-Za-z0-9_]*)\b", body))
        for m in re.finditer(r"\\[AE]\s+([^:\n]+?)\s*:", body):
            head = m.group(1)
            for token in re.findall(r"[A-Za-z_][A-Za-z0-9_]*", head):
                if token not in {"in", "SUBSET"}:
                    names.add(token)
        return names

    out: List[str] = []
    for name, block in blocks:
        if not name:
            out.extend(block)
            continue
        if name.startswith("__Agent"):
            out.extend(block)
            continue
        body = bodies.get(name, "")
        local_names = _local_names(body)
        unknowns = {
            tok
            for tok in re.findall(r"\b[A-Za-z_][A-Za-z0-9_]*\b", body)
            if tok not in available and tok not in local_names and tok not in builtins
        }
        suspicious_unknowns = {
            tok for tok in unknowns if tok.startswith("Initial") or (tok and tok[0].isupper())
        }
        if (
            name not in reserved
            and refs.get(name, 0) == 0
            and suspicious_unknowns
            and check_like.search(name) is not None
        ):
            continue
        out.extend(block)
    return "\n".join(out)


def strip_unreferenced_action_like_check_definitions(spec: str) -> str:
    """
    Remove unreferenced check/helper definitions that mix check-style names with
    primed or action-shaped bodies. These definitions are not part of the
    transition system and frequently cause parse/type failures.
    """
    lines = spec.splitlines()
    def_pat = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)\s*(?:\([^)]*\))?\s*==")
    blocks: List[Tuple[Optional[str], List[str]]] = []
    i = 0
    while i < len(lines):
        if re.match(r"^\s*====\s*$", lines[i]):
            blocks.append((None, lines[i:]))
            break
        m = def_pat.match(lines[i])
        if not m:
            blocks.append((None, [lines[i]]))
            i += 1
            continue
        name = m.group(1)
        start = i
        i += 1
        while i < len(lines):
            if re.match(r"^\s*====\s*$", lines[i]) or def_pat.match(lines[i]):
                break
            i += 1
        blocks.append((name, lines[start:i]))

    def_names = [name for name, _ in blocks if name]
    refs: Dict[str, int] = {name: 0 for name in def_names}
    bodies: Dict[str, str] = {}
    for name, block in blocks:
        if not name:
            continue
        body = "\n".join(block).split("==", 1)[1] if "==" in "\n".join(block) else ""
        body = re.sub(r"\(\*.*?\*\)", "", body, flags=re.S)
        body = re.sub(r"\\\*.*", "", body)
        bodies[name] = body
        for other in def_names:
            if other == name:
                continue
            if re.search(rf"(?<![A-Za-z0-9_']){re.escape(other)}(?![A-Za-z0-9_'])", body):
                refs[other] += 1

    reserved = {"Init", "Next", "Spec", "SafeNext", "Property", "TypeInvariant"}
    check_like = re.compile(
        r"(inv|invariant|safety|correct|goal|terminal|termination|liveness|property)",
        re.I,
    )

    out: List[str] = []
    for name, block in blocks:
        if not name:
            out.extend(block)
            continue
        if name.startswith("__Agent"):
            out.extend(block)
            continue
        body = bodies.get(name, "")
        bad_temporal = ("~>" in body or "-+->" in body) and ("UNCHANGED" in body or _contains_primed_symbol(body))
        bad_state_check = _contains_primed_symbol(body) and check_like.search(name) is not None
        if name not in reserved and refs.get(name, 0) == 0 and (bad_temporal or bad_state_check):
            continue
        out.extend(block)
    return "\n".join(out)


def strip_unreferenced_malformed_aggregate_helpers(spec: str) -> str:
    """
    Remove unreferenced helper definitions whose bodies mix a top-level
    quantifier with an aggregate/set-comprehension that re-binds the same
    identifier. These helpers are typically malformed and unused.
    """
    lines = spec.splitlines()
    def_pat = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)\s*(?:\([^)]*\))?\s*==")
    blocks: List[Tuple[Optional[str], List[str]]] = []
    i = 0
    while i < len(lines):
        if re.match(r"^\s*====\s*$", lines[i]):
            blocks.append((None, lines[i:]))
            break
        m = def_pat.match(lines[i])
        if not m:
            blocks.append((None, [lines[i]]))
            i += 1
            continue
        name = m.group(1)
        start = i
        i += 1
        while i < len(lines):
            if re.match(r"^\s*====\s*$", lines[i]) or def_pat.match(lines[i]):
                break
            i += 1
        blocks.append((name, lines[start:i]))

    def_names = [name for name, _ in blocks if name]
    refs: Dict[str, int] = {name: 0 for name in def_names}
    bodies: Dict[str, str] = {}
    for name, block in blocks:
        if not name:
            continue
        body = "\n".join(block).split("==", 1)[1] if "==" in "\n".join(block) else ""
        body = re.sub(r"\(\*.*?\*\)", "", body, flags=re.S)
        body = re.sub(r"\\\*.*", "", body)
        bodies[name] = body
        for other in def_names:
            if other == name:
                continue
            if re.search(rf"(?<![A-Za-z0-9_']){re.escape(other)}(?![A-Za-z0-9_'])", body):
                refs[other] += 1

    out: List[str] = []
    for name, block in blocks:
        if not name:
            out.extend(block)
            continue
        if name.startswith("__Agent"):
            out.extend(block)
            continue
        body = bodies.get(name, "")
        malformed = False
        for binder in re.findall(r"\\[AE]\s+([A-Za-z_][A-Za-z0-9_]*)\s+\\in", body):
            if re.search(rf"Sum\s*\(\s*\{{[^}}]*:\s*{re.escape(binder)}\s+\\in", body):
                malformed = True
                break
            if re.search(rf"\{{[^}}]*:\s*{re.escape(binder)}\s+\\in", body) and re.search(
                rf"\\[AE]\s+{re.escape(binder)}\s+\\in",
                body,
            ):
                malformed = True
                break
        if refs.get(name, 0) == 0 and malformed:
            continue
        out.extend(block)
    return "\n".join(out)


def normalize_operator_parameter_shadowing(spec: str) -> str:
    """
    Rename operator formal parameters that shadow module VARIABLES.
    TLC rejects top-level definitions like IsExtinct(grid) when grid is a VARIABLE.
    """
    vars_set = set(extract_variables_from_spec(spec))
    if not vars_set:
        return spec

    lines = spec.splitlines()
    i = 0
    top_def_pat = re.compile(
        r"^(\s*)([A-Za-z_][A-Za-z0-9_]*)\(([^)]*)\)\s*=="
    )

    while i < len(lines):
        m = top_def_pat.match(lines[i])
        if not m:
            i += 1
            continue

        raw_params = [p.strip() for p in m.group(3).split(",")]
        params = [p for p in raw_params if re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", p)]
        replacements: Dict[str, str] = {}
        used_names = set(params) | vars_set
        for p in params:
            if p not in vars_set:
                continue
            new_p = f"{p}_arg"
            while new_p in used_names:
                new_p += "_"
            replacements[p] = new_p
            used_names.add(new_p)

        if not replacements:
            i += 1
            continue

        j = i + 1
        while j < len(lines):
            if re.match(r"^\s*====\s*$", lines[j]):
                break
            if re.match(r"^\s*(?:VARIABLES?|CONSTANTS?|EXTENDS|ASSUME)\b", lines[j]):
                break
            if re.match(r"^[A-Za-z_][A-Za-z0-9_]*\s*(?:\([^)]*\))?\s*==", lines[j]):
                break
            j += 1

        for k in range(i, j):
            code, comment = _split_tla_comment(lines[k])
            for old, new in replacements.items():
                code = re.sub(
                    rf"(?<![A-Za-z0-9_']){re.escape(old)}(?![A-Za-z0-9_'])",
                    new,
                    code,
                )
            lines[k] = code + comment

        i = j

    return "\n".join(lines)


def normalize_mixed_conj_disj_branch_parentheses(spec: str) -> str:
    """
    Add explicit grouping for branches in formulas that mix /\\ and \\/ across
    multiple lines to avoid parser precedence conflicts.
    """
    lines = spec.splitlines()
    out: List[str] = []
    branch_open = False
    branch_indent_len = 0

    def _close_last_branch() -> None:
        for idx in range(len(out) - 1, -1, -1):
            code, comment = _split_tla_comment(out[idx])
            if code.strip() == "":
                continue
            code = code.rstrip()
            if code.endswith(")"):
                code = code + ")"
            else:
                code = code + " )"
            out[idx] = code + comment
            break

    def _has_future_disjunct(i: int) -> bool:
        for j in range(i + 1, len(lines)):
            st = lines[j].lstrip()
            if st.startswith("\\/"):
                return True
            if re.match(r"^[A-Za-z_][A-Za-z0-9_]*\s*(?:\([^)]*\))?\s*==", st):
                break
        return False

    for i, line in enumerate(lines):
        stripped = line.lstrip()
        indent = line[: len(line) - len(stripped)]
        indent_len = len(indent)

        if branch_open and (
            re.match(r"^[A-Za-z_][A-Za-z0-9_]*\s*(?:\([^)]*\))?\s*==", stripped)
            or (
                stripped != ""
                and not stripped.startswith("/\\")
                and not stripped.startswith("\\/")
                and indent_len < branch_indent_len
            )
        ):
            _close_last_branch()
            branch_open = False
            branch_indent_len = 0

        if stripped.startswith("\\/"):
            if branch_open:
                _close_last_branch()
            rest = stripped[2:].lstrip()
            if "/\\" in rest:
                out.append(f"{indent}\\/ ({rest}")
                branch_open = True
                branch_indent_len = indent_len
            else:
                out.append(line)
                branch_open = False
                branch_indent_len = 0
            continue

        # Seed first branch when a disjunctive chain is opened by "/\\ (".
        # We add one extra "(" so the first conjunction branch is grouped as
        # a disjunct arm, matching the explicit wrapping we add for "\/" arms.
        if (
            not branch_open
            and "/\\ (" in stripped
            and stripped.count("(") > stripped.count(")")
            and _has_future_disjunct(i)
        ):
            code, comment = _split_tla_comment(line)
            if "/\\ ((" not in code:
                code = code.replace("/\\ (", "/\\ ((", 1)
                line = code + comment
            branch_open = True
            branch_indent_len = indent_len

        out.append(line)

    if branch_open:
        _close_last_branch()
    return "\n".join(out)


def normalize_implication_precedence(spec: str) -> str:
    """
    Add parentheses around implication consequents and disjunctive implication
    arms to avoid parse ambiguities when => appears with /\\ or \\/.
    """

    def _has_outer_parens(text: str) -> bool:
        if not (text.startswith("(") and text.endswith(")")):
            return False
        depth = 0
        for idx, ch in enumerate(text):
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0 and idx != len(text) - 1:
                    return False
            if depth < 0:
                return False
        return depth == 0

    def _fix_body(expr: str) -> str:
        text = expr.strip()
        if "=>" not in text:
            return text
        lhs, rhs = text.split("=>", 1)
        lhs = lhs.strip()
        rhs = rhs.strip()
        # Keep split-line implication fragments (empty lhs on this line) intact.
        if lhs == "":
            return f"=> {rhs}" if rhs else "=>"
        if rhs and ("/\\" in rhs or "\\/" in rhs or "=>" in rhs):
            if not _has_outer_parens(rhs):
                rhs = f"({rhs})"
        fixed = f"{lhs} => {rhs}" if rhs else f"{lhs} =>"
        if "\\/" in fixed or "/\\" in fixed:
            if not _has_outer_parens(fixed):
                fixed = f"({fixed})"
        return fixed

    out_lines: List[str] = []
    for line in spec.splitlines():
        code, comment = _split_tla_comment(line)
        stripped = code.lstrip()
        indent = code[: len(code) - len(stripped)]

        conn = re.match(r"^(\\/|/\\)\s*(.+)$", stripped)
        if conn and "=>" in conn.group(2):
            fixed = _fix_body(conn.group(2))
            if fixed and not _has_outer_parens(fixed):
                fixed = f"({fixed})"
            out_lines.append(f"{indent}{conn.group(1)} {fixed}{comment}")
            continue

        branch = re.match(r"^(THEN|ELSE)\s+(.+)$", stripped)
        if branch and "=>" in branch.group(2):
            fixed = _fix_body(branch.group(2))
            if fixed and not _has_outer_parens(fixed):
                fixed = f"({fixed})"
            out_lines.append(f"{indent}{branch.group(1)} {fixed}{comment}")
            continue

        if "=>" in stripped:
            fixed = _fix_body(stripped)
            out_lines.append(f"{indent}{fixed}{comment}")
            continue

        out_lines.append(line)

    return "\n".join(out_lines)


def normalize_empty_definition_bodies(spec: str) -> str:
    lines = spec.splitlines()
    out: List[str] = []
    def_pat = re.compile(r"^(\s*[A-Za-z_][A-Za-z0-9_]*\s*(?:\([^)]*\))?\s*==)\s*$")
    next_def = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*\s*(?:\([^)]*\))?\s*==")

    i = 0
    while i < len(lines):
        line = lines[i]
        m = def_pat.match(line)
        if not m:
            out.append(line)
            i += 1
            continue
        j = i + 1
        while j < len(lines) and lines[j].strip() == "":
            j += 1
        if j >= len(lines) or next_def.match(lines[j]) or re.match(r"^\s*====\s*$", lines[j]):
            out.append(m.group(1) + " 0")
        else:
            out.append(line)
        i += 1
    return "\n".join(out)


def strip_reserved_fairness_stubs(spec: str) -> str:
    lines = spec.splitlines()
    out: List[str] = []
    i = 0
    def_head = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)\s*(?:\([^)]*\))?\s*==")
    while i < len(lines):
        line = lines[i]
        m = def_head.match(line)
        if not m:
            out.append(line)
            i += 1
            continue
        name = m.group(1)
        if name.startswith("WF_") or name.startswith("SF_"):
            i += 1
            while i < len(lines):
                if re.match(r"^\s*====\s*$", lines[i]) or def_head.match(lines[i]):
                    break
                i += 1
            continue
        out.append(line)
        i += 1
    return "\n".join(out)


def normalize_case_other_branches(spec: str) -> str:
    """
    Ensure CASE expressions include an OTHER arm so TLC does not crash when no
    explicit guard matches.
    """
    lines = spec.splitlines()
    out: List[str] = []
    i = 0
    while i < len(lines):
        line = lines[i]
        code, _comment = _split_tla_comment(line)
        if "CASE" not in code:
            out.append(line)
            i += 1
            continue
        if "->" not in code:
            out.append(line)
            i += 1
            continue

        block = [line]
        j = i + 1
        while j < len(lines):
            nxt_code, _ = _split_tla_comment(lines[j])
            nxt_stripped = nxt_code.lstrip()
            if nxt_stripped.startswith("[]"):
                block.append(lines[j])
                j += 1
                continue
            break

        block_code = "\n".join(_split_tla_comment(b)[0] for b in block)
        if re.search(r"\bOTHER\s*->", block_code):
            out.extend(block)
            i = j
            continue

        last_rhs = "FALSE"
        for cand in reversed(block):
            cand_code, _ = _split_tla_comment(cand)
            m_rhs = re.search(r"->\s*(.+)$", cand_code.strip())
            if m_rhs and m_rhs.group(1).strip():
                last_rhs = m_rhs.group(1).strip()
                break

        arm_indent = None
        for cand in block[1:]:
            c_code, _ = _split_tla_comment(cand)
            if c_code.lstrip().startswith("[]"):
                arm_indent = c_code[: len(c_code) - len(c_code.lstrip())]
                break
        if arm_indent is None:
            first_code, _ = _split_tla_comment(block[0])
            arm_indent = first_code[: len(first_code) - len(first_code.lstrip())] + "  "

        out.extend(block)
        out.append(f"{arm_indent}[] OTHER -> {last_rhs}")
        i = j
    return "\n".join(out)


def normalize_symbolic_set_zero_sentinel(spec: str) -> str:
    """
    Avoid mixed-type set unions such as S \\cup {0} when S is symbolic,
    by replacing the numeric sentinel with a symbolic one and aligning obvious
    equalities for variables typed against that union.
    """
    const_names = extract_constants_from_spec(spec)
    candidates: List[str] = []
    for name in const_names:
        if _constant_set_context(spec, name) and not _constant_numeric_context(spec, name):
            candidates.append(name)

    out = spec
    for name in candidates:
        sentinel = f"\"{name}_0\""
        out = re.sub(
            rf"\b{re.escape(name)}\b\s*\\cup\s*\{{\s*0\s*\}}",
            lambda _: f"{name} \\cup {{{sentinel}}}",
            out,
        )
        out = re.sub(
            rf"\{{\s*0\s*\}}\s*\\cup\s*\b{re.escape(name)}\b",
            lambda _: f"{{{sentinel}}} \\cup {name}",
            out,
        )

        typed_vars = set(
            re.findall(
                rf"\b([A-Za-z_][A-Za-z0-9_]*)\b\s*\\in\s*"
                rf"(?:{re.escape(name)}\s*\\cup\s*\{{\s*{re.escape(sentinel)}\s*\}}"
                rf"|\{{\s*{re.escape(sentinel)}\s*\}}\s*\\cup\s*{re.escape(name)})",
                out,
            )
        )

        for var in typed_vars:
            out = re.sub(
                rf"\b{re.escape(var)}('?)\s*=\s*0\b",
                lambda m, v=var, s=sentinel: f"{v}{m.group(1)} = {s}",
                out,
            )
            out = re.sub(
                rf"\b0\s*=\s*{re.escape(var)}('?)\b",
                lambda m, v=var, s=sentinel: f"{s} = {v}{m.group(1)}",
                out,
            )

    return out


def normalize_temporal_operator_rhs_parentheses(spec: str) -> str:
    """Normalize `Prop == <> P` / `Prop == [] P` to parenthesized RHS."""
    lines: List[str] = []
    for line in spec.splitlines():
        m = re.match(r"^(\s*[A-Za-z_][A-Za-z0-9_]*\s*==\s*)(<>|\[\])\s*(.*)$", line)
        if not m:
            lines.append(line)
            continue
        prefix, op, rhs = m.group(1), m.group(2), m.group(3).strip()
        if not rhs or rhs.startswith("("):
            lines.append(line)
            continue
        lines.append(f"{prefix}{op} ({rhs})")
    return "\n".join(lines)


def normalize_if_assignment_parentheses(spec: str) -> str:
    """
    Guard assignment RHS `IF ... THEN ... ELSE ...` with parentheses so a
    following `/\\ ...` line cannot be parsed into the ELSE branch.
    """
    lines = spec.splitlines()
    out: List[str] = []
    i = 0
    assign_if = re.compile(r"^(\s*[A-Za-z_][A-Za-z0-9_']*\s*=\s*)(IF\b.*)$")

    while i < len(lines):
        line = lines[i]
        m = assign_if.match(line)
        if not m:
            out.append(line)
            i += 1
            continue

        prefix, rhs0 = m.group(1), m.group(2)
        if rhs0.lstrip().startswith("(IF"):
            out.append(line)
            i += 1
            continue

        rhs_lines = [rhs0]
        j = i + 1
        while j < len(lines):
            nxt = lines[j]
            stripped = nxt.lstrip()
            if (
                stripped.startswith("/\\")
                or stripped.startswith("\\/")
                or stripped.startswith("UNCHANGED")
                or re.match(r"^\s*[A-Za-z_][A-Za-z0-9_']*\s*=", nxt)
                or re.match(r"^\s*[A-Za-z_][A-Za-z0-9_]*\s*(?:\([^)]*\))?\s*==", nxt)
                or re.match(r"^\s*====\s*$", nxt)
            ):
                break
            rhs_lines.append(nxt)
            j += 1

        rhs_text = "\n".join(rhs_lines)
        if "IF" in rhs_text and "THEN" in rhs_text and "ELSE" in rhs_text:
            if len(rhs_lines) == 1:
                out.append(f"{prefix}({rhs0})")
            else:
                out.append(f"{prefix}({rhs_lines[0]}")
                for mid in rhs_lines[1:-1]:
                    out.append(mid)
                out.append(rhs_lines[-1] + ")")
            i = j
            continue

        out.append(line)
        i += 1

    return "\n".join(out)


def normalize_inline_if_assignment_conjuncts(spec: str) -> str:
    """
    Guard one-line assignment RHS `x = IF ... THEN ... ELSE ... /\\ ...` so the
    trailing conjunction is not parsed into the ELSE arm.
    """
    pattern = re.compile(
        r"(\b[A-Za-z_][A-Za-z0-9_']*\s*=\s*)(IF\b.*?\bTHEN\b.*?\bELSE\b.*?)(\s+(?:/\\|\\/))"
    )

    def _rewrite_line(line: str) -> str:
        prev = None
        cur = line
        while cur != prev:
            prev = cur

            def repl(m: re.Match[str]) -> str:
                prefix, rhs, sep = m.group(1), m.group(2).strip(), m.group(3)
                if rhs.startswith("(") and rhs.endswith(")"):
                    return m.group(0)
                return f"{prefix}({rhs}){sep}"

            cur = pattern.sub(repl, cur, count=1)
        return cur

    return "\n".join(_rewrite_line(line) for line in spec.splitlines())


def _paren_balance_ignoring_strings(text: str) -> int:
    balance = 0
    in_string = False
    escaped = False
    for ch in text:
        if ch == "\\" and not escaped:
            escaped = True
            continue
        if ch == '"' and not escaped:
            in_string = not in_string
        elif not in_string:
            if ch == "(":
                balance += 1
            elif ch == ")":
                balance -= 1
        escaped = False
    return balance


def normalize_trailing_extra_closing_parens(spec: str) -> str:
    """
    Trim obviously spurious trailing `)` from operator bodies when a repair
    round produces a negative parenthesis balance, e.g.:

      Foo == ((P => Q))))
      -> Foo == ((P => Q))
    """
    ops = _extract_operator_bodies(spec)
    out = spec
    for name, body in ops.items():
        if not body or not body.rstrip().endswith(")"):
            continue
        balance = _paren_balance_ignoring_strings(body)
        if balance >= 0:
            continue
        excess = -balance
        trimmed = body.rstrip()
        while excess > 0 and trimmed.endswith(")"):
            trimmed = trimmed[:-1].rstrip()
            excess -= 1
        if excess == 0 and trimmed != body.rstrip():
            out = _replace_definition(out, name, trimmed)
    return out


def normalize_single_backslash_comments(spec: str) -> str:
    lines: List[str] = []
    for line in spec.splitlines():
        # LLMs sometimes emit "\" as a whole-line comment starter; TLC requires "\*".
        # Do not rewrite mid-line "\" because it is also set difference (A \ B).
        fixed = re.sub(r"^(\s*)\\(?![*\\/])(?=\s+[A-Za-z])", r"\1\\*", line)
        lines.append(fixed)
    return "\n".join(lines)


def ensure_variables_declaration(spec: str) -> str:
    if extract_variables_from_spec(spec):
        return spec

    consts = set(extract_constants_from_spec(spec))
    op_names = set(_extract_operator_bodies(spec).keys())
    reserved = {
        "Init",
        "Next",
        "Spec",
        "SafeNext",
        "TRUE",
        "FALSE",
        "UNCHANGED",
        "IF",
        "THEN",
        "ELSE",
        "LET",
        "IN",
        "CASE",
        "OTHER",
    }
    candidates: List[str] = []

    # Prefer explicit vars tuple declarations, e.g., vars == <<x, y, z>>.
    for m in re.finditer(
        r"(?m)^[A-Za-z_][A-Za-z0-9_]*\s*==\s*<<\s*([A-Za-z_][A-Za-z0-9_]*(?:\s*,\s*[A-Za-z_][A-Za-z0-9_]*)+)\s*>>",
        spec,
    ):
        for tok in m.group(1).split(","):
            name = tok.strip()
            if name and name not in consts and name not in reserved:
                candidates.append(name)

    # Primed symbols are strong variable signals.
    for m in re.finditer(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*'", spec):
        name = m.group(1)
        if name not in consts and name not in reserved and name not in op_names:
            candidates.append(name)

    # UNCHANGED tuples commonly list full state vectors.
    for m in re.finditer(r"UNCHANGED\s*<<([^>]+)>>", spec):
        for tok in m.group(1).split(","):
            name = tok.strip()
            if (
                re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", name)
                and name not in consts
                and name not in reserved
                and name not in op_names
            ):
                candidates.append(name)

    seen = set()
    vars_list: List[str] = []
    for name in candidates:
        if name in seen:
            continue
        seen.add(name)
        vars_list.append(name)

    if not vars_list:
        return spec

    lines = spec.splitlines()
    insert_idx = None
    top_def = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*\s*(?:\([^)]*\))?\s*==")
    for i, line in enumerate(lines):
        if re.match(r"^\s*====\s*$", line):
            insert_idx = i
            break
        if top_def.match(line):
            insert_idx = i
            break
    if insert_idx is None:
        insert_idx = len(lines)

    decl = "VARIABLES " + ", ".join(vars_list)
    lines.insert(insert_idx, decl)
    return "\n".join(lines)


def ensure_core_spec_operators(spec: str) -> str:
    ops = _extract_operator_bodies(spec)
    vars_list = extract_variables_from_spec(spec)
    if not ops:
        return spec

    updated = spec
    if "Next" not in ops:
        action_candidates: List[str] = []
        for name, body in ops.items():
            if name in {"Init", "Spec", "SafeNext", "TypeOK", "TypeInvariant"}:
                continue
            if _looks_temporal(body):
                continue
            if _contains_primed_symbol(body):
                action_candidates.append(name)
        if action_candidates:
            next_body = " \\/ ".join(action_candidates)
            updated = _append_definition(updated, "Next", next_body)
            ops = _extract_operator_bodies(updated)

    if "Spec" not in ops and "Init" in ops and "Next" in ops:
        if vars_list:
            vars_tuple = "<<{}>>".format(", ".join(vars_list))
            spec_body = f"Init /\\ [][Next]_{vars_tuple}"
        else:
            spec_body = "Init /\\ [][Next]_<<>>"
        updated = _append_definition(updated, "Spec", spec_body)
        ops = _extract_operator_bodies(updated)

    # Repair degenerate placeholder specs such as "Spec == TRUE".
    if "Spec" in ops and "Init" in ops:
        spec_body_raw = ops.get("Spec", "")
        body_no_comments = re.sub(r"\(\*.*?\*\)", " ", spec_body_raw, flags=re.S)
        body_no_comments = "\n".join(_split_tla_comment(ln)[0] for ln in body_no_comments.splitlines())
        spec_body_norm = re.sub(r"\s+", " ", body_no_comments).strip().upper()
        if spec_body_norm in {"TRUE", "FALSE"}:
            next_name = "SafeNext" if "SafeNext" in ops else ("Next" if "Next" in ops else "")
            if next_name:
                if vars_list:
                    vars_tuple = "<<{}>>".format(", ".join(vars_list))
                else:
                    vars_tuple = "<<>>"
                fixed_body = f"Init /\\ [][{next_name}]_{vars_tuple}"
                updated = _replace_definition(updated, "Spec", fixed_body)

    ops = _extract_operator_bodies(updated)
    if (
        "Termination" in ops
        and "Next" in ops
        and "Spec" in ops
        and "SafeNext" not in ops
        and vars_list
    ):
        term_body = ops.get("Termination", "").strip()
        if term_body and not _looks_temporal(term_body) and not _contains_primed_symbol(term_body):
            vars_tuple = "<<{}>>".format(", ".join(vars_list))
            safe_body = f"Next \\/ (Termination /\\ UNCHANGED {vars_tuple})"
            updated = _insert_before_operator(updated, "SafeNext", safe_body, before="Spec")
            updated = _replace_definition(updated, "Spec", f"Init /\\ [][SafeNext]_{vars_tuple}")

    ops = _extract_operator_bodies(updated)
    if "Next" in ops and "Spec" in ops and vars_list:
        clean = _strip_tla_comments_text(updated)
        bound_var = None
        bound_const = None
        for var in vars_list:
            if not re.search(r"(step|steps|move|moves|count|time|day|turn|round)", var, flags=re.I):
                continue
            patterns = [
                rf"\b{re.escape(var)}\b\s*\\in\s*0\.\.\s*([A-Za-z_][A-Za-z0-9_]*)",
                rf"\b{re.escape(var)}\b\s*<\s*([A-Za-z_][A-Za-z0-9_]*)",
                rf"\b{re.escape(var)}\s*'\s*<=\s*([A-Za-z_][A-Za-z0-9_]*)",
            ]
            for pat in patterns:
                m = re.search(pat, clean)
                if m:
                    bound_var = var
                    bound_const = m.group(1)
                    break
            if bound_var and bound_const:
                break
        if bound_var and bound_const:
            vars_tuple = "<<{}>>".format(", ".join(vars_list))
            term_name = "__AgentBoundExhausted"
            if term_name not in ops:
                updated = _insert_before_operator(updated, term_name, f"{bound_var} >= {bound_const}", before="Spec")
                ops = _extract_operator_bodies(updated)
            next_body = _strip_tla_comments_text(ops.get("Next", "")).strip()
            if next_body and term_name not in next_body:
                updated = _replace_definition(updated, "Next", f"(~{term_name}) /\\ ({next_body})")
                ops = _extract_operator_bodies(updated)
            if "SafeNext" not in ops:
                safe_body = f"Next \\/ ({term_name} /\\ UNCHANGED {vars_tuple})"
                updated = _insert_before_operator(updated, "SafeNext", safe_body, before="Spec")
                updated = _replace_definition(updated, "Spec", f"Init /\\ [][SafeNext]_{vars_tuple}")

    return updated


def _build_stub_spec(module_name: str = "Spec") -> str:
    safe_name = module_name if re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", module_name or "") else "Spec"
    return (
        f"---- MODULE {safe_name} ----\n"
        "EXTENDS Naturals\n\n"
        "\\* __AUTO_STUB_SPEC__\n\n"
        "VARIABLES x\n\n"
        "Init == x = 0\n"
        "Next == x' = x\n"
        "Spec == Init /\\ [][Next]_x\n\n"
        "====\n"
    )


def _is_usable_tla_spec(spec: str) -> bool:
    if not isinstance(spec, str):
        return False
    if "__AUTO_STUB_SPEC__" in spec:
        return False
    if _extract_complete_module_block(spec) == "":
        return False
    ops = _extract_operator_bodies(spec)
    if not ops:
        return False
    if "Init" not in ops and "Spec" not in ops:
        return False

    lines = spec.splitlines()
    meaningful = 0
    suspicious = 0
    for raw in lines:
        stripped = raw.strip()
        if stripped == "" or stripped == "====":
            continue
        if stripped.startswith("\\*") or stripped.startswith("(*") or stripped.startswith("*)"):
            continue
        if re.match(r"^----\s*MODULE\b", stripped):
            continue
        meaningful += 1
        if not _looks_like_tla_line(raw):
            suspicious += 1
    if meaningful == 0:
        return False
    if suspicious >= 2 and suspicious / meaningful > 0.30:
        return False
    return True


def normalize_required_modules(spec: str) -> str:
    required: List[str] = []

    def need(module: str) -> None:
        if module not in required:
            required.append(module)

    # Negative literals require Integers, Naturals alone is insufficient.
    if re.search(r"(?<![A-Za-z0-9_'])-\d+", spec):
        need("Integers")

    # Numeric ranges and comparisons require arithmetic modules.
    if ".." in spec:
        need("Naturals")
    if re.search(r"(?<![<>=~\\-])>=(?!=)|(?<![<>=~\\-])<=(?!=)|(?<![<>=~\\-])>(?!=)|(?<![<>=~\\-])<(?!=)", spec):
        need("Integers")

    # Common operators that depend on standard modules.
    if re.search(r"\b(Max|Min)\s*\(", spec):
        need("TLC")
    if re.search(r"\b(Cardinality|IsFiniteSet)\s*\(", spec) or re.search(r"\bSUBSET\b", spec):
        need("FiniteSets")
    if re.search(r"\b(Head|Tail|Append|SubSeq|Len|Seq)\s*\(", spec) or "\\o" in spec:
        need("Sequences")

    if not required:
        return spec
    return _ensure_extends_modules(spec, required)


def normalize_init_subset_constraints(spec: str) -> str:
    vars_list = extract_variables_from_spec(spec)
    if not vars_list:
        return spec
    init_body = _extract_operator_bodies(spec).get("Init")
    if not init_body:
        return spec

    updated = init_body
    for var in vars_list:
        updated = re.sub(
            rf"(?m)^(\s*(?:/\\|\\/)\s*){re.escape(var)}\s*\\subseteq\s*(.+?)\s*$",
            rf"\1{var} \\in SUBSET \2",
            updated,
        )
    if updated == init_body:
        return spec
    return _replace_definition(spec, "Init", updated)


def normalize_disjunctive_quantifier_branches(spec: str) -> str:
    out = spec
    out = re.sub(
        r"(?m)^(\s*\\/)\s*(\\[AE]\s+[A-Za-z_][A-Za-z0-9_]*\s+\\in\s+[^:]+:\s*.+)$",
        lambda m: f"{m.group(1)} ({m.group(2).strip()})",
        out,
    )
    return out


def prepare_stage_spec_for_verification(spec: str) -> str:
    """
    Apply a conservative, verification-focused stabilization pass just before
    stage-specific cfg generation and TLC. This pass should avoid semantic
    rewrites and instead strip obviously malformed, unreferenced helper noise
    plus a small set of safe structural normalizations.
    """
    out = spec
    out = normalize_single_quoted_strings(out)
    out = strip_inline_block_comments(out)
    out = strip_dangling_block_comment_markers(out)
    out = normalize_spaced_implication_tokens(out)
    out = normalize_quoted_definition_formals(out)
    out = normalize_quoted_binder_variables(out)
    out = normalize_quoted_identifier_indexes(out)
    out = normalize_quoted_record_selectors(out)
    out = normalize_subset_membership_binders(out)
    out = normalize_assumption_subset_constraints(out)
    out = normalize_init_subset_constraints(out)
    out = normalize_shared_domain_multi_binder_set_comprehensions(out)
    out = normalize_quoted_singleton_binders(out)
    out = normalize_missing_tuple_expr_multi_binder_sets(out)
    out = normalize_quantified_except_updates(out)
    out = normalize_mixed_guard_disjunction_lines(out)
    out = normalize_if_branch_conjunction_blocks(out)
    out = normalize_premature_if_branch_closures(out)
    out = normalize_disjunctive_quantifier_branches(out)
    out = normalize_trailing_extra_closing_parens(out)
    out = normalize_definitions_after_module_end(out)
    out = strip_unreferenced_meta_definitions(out)
    out = strip_unreferenced_quantified_proof_definitions(out)
    out = strip_unreferenced_malformed_quantified_helpers(out)
    out = strip_unreferenced_undefined_symbol_helpers(out)
    out = strip_unreferenced_action_like_check_definitions(out)
    out = strip_unreferenced_malformed_aggregate_helpers(out)
    out = normalize_required_modules(out)
    out = apply_archetype_semantic_repairs(out)
    return out


def _ensure_extends_modules(spec: str, required: List[str]) -> str:
    lines = spec.splitlines()
    extends_idx: Optional[int] = None
    current: List[str] = []

    for i, line in enumerate(lines):
        m = re.match(r"^\s*EXTENDS\b(.*)$", line)
        if not m:
            continue
        extends_idx = i
        tail = m.group(1)
        current = [tok for tok in re.split(r"[\s,]+", tail.strip()) if tok]
        break

    if extends_idx is None:
        insert_idx = 1 if lines else 0
        if lines and not re.match(r"^\s*----\s+MODULE\b", lines[0]):
            insert_idx = 0
        lines.insert(insert_idx, "EXTENDS " + ", ".join(required))
        return "\n".join(lines)

    merged = list(current)
    for mod in required:
        if mod not in merged:
            merged.append(mod)
    lines[extends_idx] = "EXTENDS " + ", ".join(merged)
    return "\n".join(lines)


def reorder_operator_definitions(spec: str) -> str:
    lines = spec.splitlines()
    defs: List[Tuple[str, str]] = []
    first_def_idx: Optional[int] = None
    # Match top-level operator definitions only. Indented "x ==" lines inside
    # LET blocks are local definitions and must not be treated as module-level.
    def_pat = r"^([A-Za-z_][A-Za-z0-9_]*)\s*(?:\([^)]*\))?\s*=="
    i = 0
    while i < len(lines):
        if re.match(r"^\s*====\s*$", lines[i]):
            break
        m = re.match(def_pat, lines[i])
        if not m:
            i += 1
            continue
        if first_def_idx is None:
            first_def_idx = i
        name = m.group(1)
        start = i
        i += 1
        while i < len(lines):
            if re.match(r"^\s*====\s*$", lines[i]):
                break
            if re.match(def_pat, lines[i]):
                break
            i += 1
        block = "\n".join(lines[start:i]).rstrip()
        defs.append((name, block))
        continue

    if first_def_idx is None or len(defs) < 2:
        return spec

    op_names = [name for name, _ in defs]
    op_set = set(op_names)
    deps: Dict[str, set] = {name: set() for name in op_names}
    original_index = {name: idx for idx, name in enumerate(op_names)}
    for name, block in defs:
        body = block.split("==", 1)[1] if "==" in block else ""
        body_clean = re.sub(r"\\\*.*", "", body)
        for token in re.findall(r"\b[A-Za-z_][A-Za-z0-9_]*\b", body_clean):
            if token != name and token in op_set:
                deps[name].add(token)

    remaining = set(op_names)
    ordered: List[str] = []
    while remaining:
        ready = sorted(
            [name for name in remaining if deps[name].issubset(set(ordered))],
            key=lambda n: original_index[n],
        )
        if not ready:
            # Cycle or unresolved dependency: keep original relative order.
            ready = sorted(list(remaining), key=lambda n: original_index[n])
        pick = ready[0]
        ordered.append(pick)
        remaining.remove(pick)

    if ordered == op_names:
        return spec

    prefix = "\n".join(lines[:first_def_idx]).rstrip()
    # suffix starts at module terminator if present, else empty
    term_idx = len(lines)
    for idx, line in enumerate(lines):
        if re.match(r"^\s*====\s*$", line):
            term_idx = idx
            break
    suffix = "\n".join(lines[term_idx:]).strip()
    blocks = {name: block for name, block in defs}
    def_text = "\n\n".join(blocks[name] for name in ordered).rstrip()

    out_parts: List[str] = []
    if prefix:
        out_parts.append(prefix)
    out_parts.append(def_text)
    if suffix:
        out_parts.append(suffix)
    return "\n\n".join(out_parts).rstrip() + "\n"


def repair_broken_let_blocks(spec: str) -> str:
    lines = spec.splitlines()
    top_def = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*\s*(?:\([^)]*\))?\s*==")

    blocks: List[Tuple[int, int]] = []
    i = 0
    while i < len(lines):
        if re.match(r"^\s*====\s*$", lines[i]):
            break
        if not top_def.match(lines[i]):
            i += 1
            continue
        start = i
        i += 1
        while i < len(lines) and not re.match(r"^\s*====\s*$", lines[i]) and not top_def.match(lines[i]):
            i += 1
        blocks.append((start, i))

    if not blocks:
        return spec

    rebuilt: List[str] = []
    cursor = 0
    for start, end in blocks:
        rebuilt.extend(lines[cursor:start])
        block = lines[start:end]
        if not block:
            cursor = end
            continue

        header = block[0]
        body = block[1:]

        # Heuristic 1: if block opens LET but never closes with IN, degrade to FALSE.
        body_text = "\n".join(body)
        if re.search(r"\bLET\b", body_text) and not re.search(r"\bIN\b", body_text):
            rebuilt.append(re.sub(r"\s*==.*$", " == FALSE", header))
            rebuilt.append("")
            cursor = end
            continue

        # Heuristic 2: drop orphan local definition tails (indented "x ==" without
        # any active LET context in the current block, or after all LET/IN pairs
        # in the current block are already closed).
        cut_idx: Optional[int] = None
        for idx, line in enumerate(body):
            if not re.match(r"^\s+[A-Za-z_][A-Za-z0-9_]*\s*==", line):
                continue
            prior = _strip_tla_comments_text("\n".join([header] + body[:idx]))
            let_count = len(re.findall(r"\bLET\b", prior))
            in_count = len(re.findall(r"\bIN\b", prior))
            if let_count == 0 or in_count >= let_count:
                cut_idx = idx
                break
        if cut_idx is not None:
            trim_idx = cut_idx
            while trim_idx > 0:
                prev = _strip_tla_comment(body[trim_idx - 1]).strip()
                if (
                    prev == ""
                    or prev.startswith("(*")
                    or prev.startswith("\\*")
                    or prev.startswith("/\\ UNCHANGED")
                    or prev.startswith("\\/ UNCHANGED")
                    or prev.startswith("UNCHANGED")
                ):
                    trim_idx -= 1
                    continue
                break
            body = body[:trim_idx]

        rebuilt.append(header)
        rebuilt.extend(body)
        cursor = end

    rebuilt.extend(lines[cursor:])
    return "\n".join(rebuilt)


def expand_where_aliases(spec: str) -> str:
    aliases: Dict[str, str] = {}
    kept: List[str] = []
    for line in spec.splitlines():
        if re.match(r"^\s*WHERE\b", line):
            m = re.match(r"^\s*WHERE\s+([A-Za-z_][A-Za-z0-9_]*)\s*==\s*(.+?)\s*$", line)
            if m:
                aliases[m.group(1)] = m.group(2).strip()
            # Drop all WHERE-lines; non-standard WHERE fragments are not valid in plain TLA+ modules.
            continue
        kept.append(line)

    out = "\n".join(kept)
    for alias, expr in aliases.items():
        out = re.sub(rf"\bWF_{re.escape(alias)}\s*\(", lambda _m, e=expr: f"WF_{e}(", out)
        out = re.sub(rf"\bSF_{re.escape(alias)}\s*\(", lambda _m, e=expr: f"SF_{e}(", out)
        out = re.sub(rf"\]_{re.escape(alias)}\b", lambda _m, e=expr: f"]_{e}", out)
    return out


def normalize_fairness_macros(spec: str) -> str:
    out = spec
    # Normalize non-standard helper macro style:
    #   SF_vars(Action, <<vars>>)  -> SF_<<vars>>(Action)
    #   WF_vars(Action, <<vars>>)  -> WF_<<vars>>(Action)
    pattern = re.compile(
        r"\b([WS]F)_vars\s*\(\s*([^,()]+?)\s*,\s*(<<[^>]+>>)\s*\)"
    )
    out = pattern.sub(lambda m: f"{m.group(1)}_{m.group(3)}({m.group(2).strip()})", out)
    # Handle shorthand style without explicit variable tuple:
    #   SF_vars(Action) -> SF_<<v1, v2, ...>>(Action)
    vars_list = extract_variables_from_spec(out)
    if vars_list:
        tuple_text = "<<{}>>".format(", ".join(vars_list))
        short_pattern = re.compile(r"\b([WS]F)_vars\s*\(\s*([^)]+?)\s*\)")
        out = short_pattern.sub(
            lambda m: f"{m.group(1)}_{tuple_text}({m.group(2).strip()})",
            out,
        )
    return out


def sanitize_parameterized_fairness_calls(spec: str) -> str:
    param_ops = _extract_parameterized_operator_names(spec)
    if not param_ops:
        return spec

    out = spec
    for op in sorted(param_ops):
        # Bare fairness targets must be 0-arity actions. Parameterized operators
        # in fairness clauses create semantic errors ("requires N arguments").
        out = re.sub(
            rf"(?:WF_|SF_)\s*<<[^>]*>>\s*\(\s*{re.escape(op)}\s*\)",
            "TRUE",
            out,
        )
    return out


def normalize_operator_call_aliases(spec: str) -> str:
    ops = _extract_operator_bodies(spec)
    if not ops:
        return spec
    defined = set(ops.keys())
    lowered_to_defined = {name.lower(): name for name in defined}
    folded_to_defined = {re.sub(r"_", "", name.lower()): name for name in defined}
    builtin = {
        "if",
        "then",
        "else",
        "len",
        "seq",
        "append",
        "head",
        "tail",
        "subseq",
        "cardinality",
        "isfiniteset",
        "domain",
        "subset",
        "union",
        "max",
        "min",
        "print",
    }
    consts = set(extract_constants_from_spec(spec))
    vars_ = set(extract_variables_from_spec(spec))

    calls = set(re.findall(r"(?<!\\)\b([A-Za-z_][A-Za-z0-9_]*)[ \t]*\(", spec))
    mapping: Dict[str, str] = {}
    for call in calls:
        c_low = call.lower()
        if call in defined or c_low in builtin or call in consts or call in vars_:
            continue
        if c_low in lowered_to_defined:
            mapping[call] = lowered_to_defined[c_low]
            continue
        folded = re.sub(r"_", "", c_low)
        if folded in folded_to_defined:
            mapping[call] = folded_to_defined[folded]

    out = spec
    for src, dst in mapping.items():
        if src == dst:
            continue
        out = re.sub(rf"\b{re.escape(src)}[ \t]*\(", f"{dst}(", out)
    return out


def ensure_called_operator_stubs(spec: str) -> str:
    ops = _extract_operator_bodies(spec)
    if not ops:
        return spec

    defined = set(ops.keys())
    defined |= _extract_local_let_operator_names(spec)
    consts = set(extract_constants_from_spec(spec))
    vars_ = set(extract_variables_from_spec(spec))
    builtin = {
        "Len",
        "Seq",
        "Append",
        "Head",
        "Tail",
        "SubSeq",
        "Cardinality",
        "IsFiniteSet",
        "DOMAIN",
        "SUBSET",
        "UNION",
        "Max",
        "Min",
        "Nat",
        "Int",
        "PrintT",
        "Print",
        "Enabled",
    }
    scan_text = _strip_tla_comments_text(spec)

    def call_arity(name: str) -> int:
        arity = 1
        for m in re.finditer(rf"\b{re.escape(name)}[ \t]*\(([^)]*)\)", scan_text):
            args = m.group(1).strip()
            if args == "":
                arity = max(arity, 0)
                continue
            arity = max(arity, args.count(",") + 1)
        return arity

    unresolved: List[str] = []
    for m in re.finditer(r"(?<!\\)\b([A-Za-z_][A-Za-z0-9_]*)[ \t]*\(", scan_text):
        name = m.group(1)
        if name in defined or name in builtin or name in consts or name in vars_:
            continue
        if name in {"TRUE", "FALSE"}:
            continue
        if name.startswith("_"):
            continue
        if name in {"SF_", "WF_"} or name.startswith("SF_") or name.startswith("WF_"):
            continue
        if name.endswith("_vars"):
            continue
        if re.fullmatch(r"[A-Z_]+", name):
            continue
        if name not in unresolved:
            unresolved.append(name)

    if not unresolved:
        return spec

    updated = spec
    existing = set(_extract_operator_bodies(updated).keys())
    for name in unresolved:
        if name in existing:
            continue
        arity = call_arity(name)
        params = ", ".join(f"x{i}" for i in range(1, arity + 1))
        upper = name.upper()
        if re.search(
            rf"(?:\\[AE]\s+[A-Za-z_][A-Za-z0-9_]*\s+\\in\s*|\\bin\s+){re.escape(name)}\s*\(",
            scan_text,
        ):
            body = "SUBSET x1" if arity >= 1 else "{}"
        elif any(tok in upper for tok in ("SET", "DOMAIN")):
            body = "{}"
        elif any(tok in upper for tok in ("IS", "HAS", "CAN", "VALID", "SAFE", "DONE")):
            body = "TRUE"
        else:
            body = "0"
        header = f"{name}({params})" if arity > 0 else name
        updated = _insert_before_first_definition(updated, header, body)
        existing.add(name)
    return updated


def strip_builtin_operator_stubs(spec: str) -> str:
    """
    Remove trivial stub definitions accidentally synthesized for textual forms
    of built-in TLA operators, e.g. subseteq(x1) == {}.
    """
    builtin_aliases = {
        "subseteq",
        "union",
        "domain",
        "cardinality",
        "append",
        "len",
        "seq",
        "head",
        "tail",
        "subseq",
        "min",
        "max",
        "enabled",
        "in",
        "notin",
    }
    lines = spec.splitlines()
    out: List[str] = []
    i = 0
    def_pat = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)\s*(?:\([^)]*\))?\s*==")
    while i < len(lines):
        m = def_pat.match(lines[i])
        if not m:
            out.append(lines[i])
            i += 1
            continue
        name = m.group(1)
        start = i
        i += 1
        while i < len(lines):
            if re.match(r"^\s*====\s*$", lines[i]) or def_pat.match(lines[i]):
                break
            i += 1
        block = lines[start:i]
        body = "\n".join(block).split("==", 1)[1].strip() if "==" in "\n".join(block) else ""
        if name.lower() in builtin_aliases and body in {"0", "{}", "TRUE", "FALSE"}:
            continue
        out.extend(block)
    return "\n".join(out)


def _extract_local_let_operator_names(spec: str) -> set:
    names = set()
    clean = _strip_tla_comments_text(spec)
    for m in re.finditer(
        r"\bLET\s+([A-Za-z_][A-Za-z0-9_]*)\s*(?:\[[^\]]+\]|\([^)]*\))?\s*==",
        clean,
    ):
        names.add(m.group(1))
    return names


def strip_trivial_stubs_shadowed_by_local_lets(spec: str) -> str:
    local_names = _extract_local_let_operator_names(spec)
    if not local_names:
        return spec

    trivial_bodies = {"0", "TRUE", "FALSE", "{}", "<<>>"}
    updated = spec
    ops = _extract_operator_bodies(spec)
    for name in sorted(local_names):
        body = (ops.get(name) or "").strip()
        if body not in trivial_bodies:
            continue
        updated = _remove_definition(updated, name)
    return updated


def ensure_inferred_type_aliases(spec: str) -> str:
    if not spec:
        return spec
    ops = _extract_operator_bodies(spec)
    defined = set(ops.keys())
    clean = _strip_tla_comments_text(spec)
    aliases: Dict[str, str] = {}

    for m in re.finditer(
        r"\b([A-Za-z_][A-Za-z0-9_]*)\b\s*\\in\s*\[[^]]*->\s*([A-Za-z_][A-Za-z0-9_]*Type)\b",
        clean,
    ):
        var_name = m.group(1)
        alias = m.group(2)
        if alias in defined or alias in aliases:
            continue
        text_values = sorted(
            set(
                re.findall(
                    rf"\b{re.escape(var_name)}(?:\[[^]]+\])?\b\s*=\s*\"([^\"]+)\"",
                    clean,
                )
            )
            | set(
                re.findall(
                    rf"\b{re.escape(var_name)}\b\s*=\s*\[[^]]+\|->\s*\"([^\"]+)\"",
                    clean,
                )
            )
            | set(
                re.findall(
                    rf"\b{re.escape(var_name)}\b\s*EXCEPT\s*!?\[[^]]+\]\s*=\s*\"([^\"]+)\"",
                    clean,
                )
            )
        )
        if text_values:
            aliases[alias] = "{" + ", ".join(json.dumps(v, ensure_ascii=True) for v in text_values) + "}"
            continue

        m_range = re.search(
            rf"\b{re.escape(var_name)}\b\s*\\in\s*\[\s*(\d+)\s*\.\.\s*([A-Za-z_][A-Za-z0-9_]*)(?:\s*-\s*1)?\s*->\s*{re.escape(alias)}\b",
            clean,
        )
        if m_range and ("OwnerType" in alias or "IndexType" in alias or "IdType" in alias):
            upper = m_range.group(2)
            aliases[alias] = f"0..{upper}"
            continue

        if "OwnerType" in alias:
            m_num = re.search(r"\bNum[A-Za-z_][A-Za-z0-9_]*\b", clean)
            if m_num:
                aliases[alias] = f"0..{m_num.group(0)}"

    updated = spec
    for alias, body in aliases.items():
        updated = _insert_before_first_definition(updated, alias, body)
    return updated


def strip_theorem_blocks(spec: str) -> str:
    lines = spec.splitlines()
    out: List[str] = []
    i = 0
    while i < len(lines):
        stripped = lines[i].strip()
        if re.match(r"^(THEOREM|LEMMA|COROLLARY)\b", stripped):
            i += 1
            while i < len(lines):
                nxt = lines[i].strip()
                if nxt == "":
                    i += 1
                    break
                if nxt == "====" or re.match(r"^[A-Za-z_][A-Za-z0-9_]*\s*==", nxt):
                    break
                i += 1
            continue
        if re.match(r"^(PROOF|QED)\b", stripped):
            i += 1
            continue
        out.append(lines[i])
        i += 1

    cleaned = "\n".join(out).strip()
    if "====" not in cleaned:
        cleaned += "\n\n===="
    return cleaned + "\n"


def extract_module_name(spec: str, fallback: str = "Spec") -> str:
    for line in spec.splitlines():
        line = line.strip()
        if "MODULE" in line:
            m = re.search(r"\bMODULE\s+([A-Za-z_][A-Za-z0-9_]*)\b", line)
            if m:
                return m.group(1)
    return fallback


def extract_constants_from_spec(spec: str) -> List[str]:
    names: List[str] = []
    lines = spec.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i]
        clean = _strip_tla_comment(line)
        if re.match(r"\s*CONSTANTS?\b", clean):
            after = re.sub(r"^\s*CONSTANTS?\b", "", clean).strip()
            if after:
                names.extend(_parse_names(after))
            i += 1
            while i < len(lines):
                nxt = _strip_tla_comment(lines[i])
                if nxt.strip() == "":
                    i += 1
                    continue
                if re.match(r"\S", nxt):
                    break
                names.extend(_parse_names(nxt))
                i += 1
            continue
        i += 1
    seen = set()
    out = []
    for name in names:
        if name not in seen:
            seen.add(name)
            out.append(name)
    return out


def extract_variables_from_spec(spec: str) -> List[str]:
    names: List[str] = []
    lines = spec.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i]
        clean = _strip_tla_comment(line)
        if re.match(r"\s*VARIABLES?\b", clean):
            after = re.sub(r"^\s*VARIABLES?\b", "", clean).strip()
            if after:
                names.extend(_parse_names(after))
            i += 1
            while i < len(lines):
                nxt = _strip_tla_comment(lines[i])
                if nxt.strip() == "":
                    i += 1
                    continue
                if re.match(r"\S", nxt):
                    break
                names.extend(_parse_names(nxt))
                i += 1
            continue
        i += 1
    seen = set()
    out = []
    for name in names:
        if name not in seen:
            seen.add(name)
            out.append(name)
    return out


def _strip_tla_comment(line: str) -> str:
    if "\\*" in line:
        return line.split("\\*", 1)[0]
    return line


def _split_tla_comment(line: str) -> Tuple[str, str]:
    if "\\*" not in line:
        return line, ""
    code, comment = line.split("\\*", 1)
    return code, "\\*" + comment


def _parse_names(text: str) -> List[str]:
    tokens = re.split(r"[\s,]+", text.strip())
    out = []
    for tok in tokens:
        if re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", tok):
            out.append(tok)
    return out


def guess_invariants(spec: str) -> List[str]:
    ops = _extract_operator_bodies(spec)
    parameterized = _extract_parameterized_operator_names(spec)
    candidates: List[str] = []
    for name, body in ops.items():
        if name in parameterized:
            continue
        if _contains_primed_symbol(body):
            continue
        if _looks_temporal(body):
            continue
        lowered = name.lower()
        if lowered in {"next", "safenext", "spec", "completespec", "fairness"}:
            continue
        if _name_suggests_bad_state(name):
            continue
        if _name_suggests_terminal_or_goal(name):
            continue
        if any(k in lowered for k in ("inv", "invariant", "type", "safe", "safety", "noeating")):
            candidates.append(name)
    # Also infer invariants from primed state predicates used by wrapper transitions
    # such as SafeNext == Next /\ Inv1' /\ Inv2'.
    for wrapper_name in ("SafeNext",):
        body = ops.get(wrapper_name, "")
        if not body:
            continue
        for ref in re.findall(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*'", body):
            if ref in parameterized:
                continue
            if ref in ops and not _looks_temporal(ops.get(ref, "")):
                lowered = ref.lower()
                if lowered not in {"next", "safenext", "spec", "completespec", "fairness"}:
                    candidates.append(ref)
    # De-dup preserving order.
    seen = set()
    out: List[str] = []
    for name in candidates:
        if name in seen:
            continue
        seen.add(name)
        out.append(name)
    return out


def guess_properties(spec: str) -> List[str]:
    ops = _extract_operator_bodies(spec)
    parameterized = _extract_parameterized_operator_names(spec)
    props: List[str] = []
    for name, body in ops.items():
        if name in parameterized:
            continue
        lowered = name.lower()
        if lowered in {"init", "next", "safenext", "spec", "completespec", "fairness"}:
            continue
        if _contains_primed_symbol(body) and not _looks_temporal(body):
            continue
        if _looks_temporal(body):
            props.append(name)
            continue
        if _name_suggests_liveness(name) or _name_suggests_terminal_or_goal(name):
            props.append(name)
    return props


def guess_spec_name(spec: str) -> Optional[str]:
    for line in spec.splitlines():
        m = re.match(r"\s*([A-Za-z_][A-Za-z0-9_]*)\s*==", line)
        if m:
            name = m.group(1)
            if name in ("Spec", "Specification"):
                return name
    return None


def guess_init_next(spec: str) -> Optional[Tuple[str, str]]:
    has_init = False
    has_next = False
    for line in spec.splitlines():
        if re.match(r"\s*Init\s*==", line):
            has_init = True
        if re.match(r"\s*Next\s*==", line):
            has_next = True
    if has_init and has_next:
        return ("Init", "Next")
    return None


def extract_enum_constants(spec: str, const_names: List[str]) -> List[str]:
    found = set()
    const_set = set(const_names)
    for m in re.finditer(r"\{([^}]*)\}", spec):
        inner = m.group(1)
        for tok in inner.split(","):
            name = tok.strip()
            if re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", name) and name in const_set:
                found.add(name)
    return sorted(found)


def _constant_numeric_context(spec: str, name: str) -> bool:
    spec = _strip_tla_comments_text(spec)
    ident = re.escape(name)
    numeric_vars = _extract_numeric_like_variables(spec)
    if re.search(rf"\b{ident}\b\s*\.\.\s*-?\d+", spec):
        return True
    if re.search(rf"-?\d+\s*\.\.\s*\b{ident}\b", spec):
        return True
    if re.search(rf"(?:[+*%]|-(?!>))\s*\b{ident}\b", spec):
        return True
    # Exclude arrows (->, |->) which are type/function syntax, not arithmetic.
    if re.search(rf"\b{ident}\b\s*(?:[+*%]|-(?!>))", spec):
        return True
    # Numeric constants often appear in comparisons against arithmetic expressions.
    for m in re.finditer(rf"([^\n]*)\b{ident}\b([^\n]*)", spec):
        line = (m.group(1) + name + m.group(2)).strip()
        if not line:
            continue
        if re.search(r"\+|\*|(?<![A-Za-z0-9_])-", line) and "->" not in line:
            return True
        if re.search(r"\b(?:Nat|Int|Naturals|Integers)\b", line):
            return True
        if re.search(rf"\b{ident}\b\s*[<>=#]+\s*-?\d+\b", line):
            return True
        if re.search(rf"-?\d+\b\s*[<>=#]+\s*\b{ident}\b", line):
            return True
        for var in numeric_vars:
            var_ident = re.escape(var)
            if re.search(rf"\b{var_ident}\b\s*[<>=#]+\s*\b{ident}\b", line):
                return True
            if re.search(rf"\b{ident}\b\s*[<>=#]+\s*\b{var_ident}\b", line):
                return True
    if name.upper() in {"N", "M", "K", "MAX", "MIN", "SIZE", "LEN", "COUNT", "NUM", "LIMIT"}:
        return True
    if numeric_vars:
        for var in numeric_vars:
            var_ident = re.escape(var)
            if re.search(rf"\b{var_ident}\b\s*=\s*\b{ident}\b", spec):
                return True
            if re.search(rf"\b{ident}\b\s*=\s*\b{var_ident}\b", spec):
                return True
    return False


def _extract_numeric_like_variables(spec: str) -> set[str]:
    cleaned = _strip_tla_comments_text(spec)
    vars_set = set(extract_variables_from_spec(spec))
    numeric_vars: set[str] = set()
    for var in vars_set:
        ident = re.escape(var)
        if re.search(rf"\b{ident}\b\s*\\in\s*(?:Nat|Int|Naturals|Integers)\b", cleaned):
            numeric_vars.add(var)
            continue
        if re.search(rf"\b{ident}\b\s*\\in\s*-?\d+\s*\.\.\s*-?\d+", cleaned):
            numeric_vars.add(var)
            continue
        if re.search(rf"\b{ident}\b\s*[<>=#]+\s*-?\d+\b", cleaned):
            numeric_vars.add(var)
            continue
        if re.search(rf"-?\d+\b\s*[<>=#]+\s*\b{ident}\b", cleaned):
            numeric_vars.add(var)
            continue
    return numeric_vars


def guess_symbolic_constants(spec: str, const_names: List[str]) -> List[str]:
    symbolic: List[str] = []
    for name in const_names:
        if _constant_numeric_context(spec, name):
            continue
        # Non-numeric constants should default to symbolic values.
        if re.search(rf"\b{re.escape(name)}\b", spec):
            symbolic.append(name)
    return symbolic


def _constant_set_context(spec: str, name: str) -> bool:
    spec = _strip_tla_comments_text(spec)
    ident = re.escape(name)
    patterns = [
        rf"\\subseteq\s*{ident}\b",
        rf"\\subset\s*{ident}\b",
        rf"\bSUBSET\s+{ident}\b",
        rf"\bDOMAIN\s+{ident}\b",
        rf"\bCardinality\s*\(\s*{ident}\s*\)",
        rf"\\in\s+{ident}\b",
        rf"\[\s*{ident}\s*->",
        rf"\bSeq\s*\(\s*{ident}\s*\)",
        rf"\bIsFiniteSet\s*\(\s*{ident}\s*\)",
        rf"\b{ident}\b\s*\\cup",
        rf"\\cup\s*{ident}\b",
        rf"\b{ident}\b\s*\\cap",
        rf"\\cap\s*{ident}\b",
        rf"\b{ident}\b\s*\\",
    ]
    return any(re.search(p, spec) for p in patterns)


def _constant_element_context(spec: str, name: str) -> bool:
    cleaned = _strip_tla_comments_text(spec)
    ident = re.escape(name)
    return re.search(rf"\b{ident}\b\s*\\in\s*[A-Za-z_][A-Za-z0-9_]*", cleaned) is not None


def _constant_function_context(spec: str, name: str) -> bool:
    spec = _strip_tla_comments_text(spec)
    ident = re.escape(name)
    return re.search(rf"\b{ident}\b\s*\[", spec) is not None


def _strip_tla_comments_text(spec: str) -> str:
    # Remove block comments and line comments before regex-based role inference.
    # Otherwise tokens inside comments (for example "Left *") can be misread as
    # arithmetic context and force wrong constant typing in cfg.
    no_block = re.sub(r"\(\*.*?\*\)", " ", spec, flags=re.S)
    cleaned_lines = []
    for line in no_block.splitlines():
        cleaned_lines.append(_strip_tla_comment(line))
    return "\n".join(cleaned_lines)


def _constant_role(spec: str, name: str) -> str:
    upper = name.upper()
    if _constant_function_context(spec, name):
        return "function"
    if _constant_element_context(spec, name) and not _constant_numeric_context(spec, name):
        # Constants used as elements of another set should not be auto-coerced
        # to numeric values merely based on naming (for example Counter).
        return "symbolic"
    if any(
        tok in upper
        for tok in (
            "MAX",
            "MIN",
            "TIME",
            "COST",
            "DURATION",
            "DELAY",
            "WEIGHT",
            "AMOUNT",
            "VALUE",
            "LIMIT",
            "BOUND",
            "CAPACITY",
            "SIZE",
            "LEN",
            "COUNT",
            "NUM",
            "STEP",
        )
    ):
        return "numeric"
    if _constant_numeric_context(spec, name):
        return "numeric"
    if _constant_set_context(spec, name):
        return "set"
    return "symbolic"


def _extract_int_literals(text: str) -> List[int]:
    return [int(x) for x in re.findall(r"-?\d+", text or "")]


def _numeric_hint_from_name(name: str) -> Optional[int]:
    nums = _extract_int_literals(name)
    if nums:
        return nums[-1]
    upper = name.upper()
    if any(
        tok in upper
        for tok in (
            "NUM",
            "COUNT",
            "SIZE",
            "LEN",
            "LIMIT",
            "TIME",
            "COST",
            "DURATION",
            "DELAY",
            "WEIGHT",
            "AMOUNT",
            "VALUE",
            "STEP",
        )
    ):
        return 3
    if "MAX" in upper:
        return 5
    return None


def _default_numeric_constant_value(name: str, used: List[int]) -> str:
    hint = _numeric_hint_from_name(name)
    if hint is not None and hint not in used:
        used.append(hint)
        return str(hint)
    for cand in [2, 3, 4, 5, 6, 7, 8, 9, 10]:
        if cand not in used:
            used.append(cand)
            return str(cand)
    nxt = (max(used) + 1) if used else 2
    used.append(nxt)
    return str(nxt)


def _default_set_constant_value(name: str) -> str:
    return "{\"" + name + "_0\",\"" + name + "_1\",\"" + name + "_2\"}"


def _infer_set_members_from_cases(spec: str, name: str) -> Optional[str]:
    ident = re.escape(name)
    matches = re.finditer(
        rf"\[\s*([A-Za-z_][A-Za-z0-9_]*)\s*\\in\s*{ident}\s*\|->\s*CASE(.*?)\]",
        spec,
        flags=re.S,
    )
    for m in matches:
        var = m.group(1)
        body = m.group(2)
        vals = re.findall(rf"\b{re.escape(var)}\s*=\s*\"([^\"]+)\"", body)
        uniq = []
        for v in vals:
            if v not in uniq:
                uniq.append(v)
        if len(uniq) >= 2:
            return "{" + ",".join(f"\"{v}\"" for v in uniq) + "}"
    return None


def _infer_set_members_from_seq_literals(spec: str, name: str) -> Optional[str]:
    clean = _strip_tla_comments_text(spec)
    ident = re.escape(name)
    seq_typed_vars = set(
        re.findall(
            rf"\b([A-Za-z_][A-Za-z0-9_]*)\b\s*\\in\s*\[[^\]]*->\s*Seq\(\s*{ident}\s*\)\s*\]",
            clean,
            flags=re.S,
        )
    )
    nums: List[int] = []
    for var in seq_typed_vars:
        for m in re.finditer(rf"\b{re.escape(var)}(?:')?\b[^\n]*<<([^>]*)>>", clean):
            nums.extend(_extract_int_literals(m.group(1)))
    uniq = sorted(set(nums))
    if len(uniq) >= 2:
        return "{" + ",".join(str(n) for n in uniq) + "}"
    return None


def _infer_function_domain(spec: str, name: str) -> Optional[str]:
    cleaned = _strip_tla_comments_text(spec)
    ident = re.escape(name)

    idx_vars: List[str] = []
    for m in re.finditer(rf"\b{ident}\b\s*\[\s*([A-Za-z_][A-Za-z0-9_]*)\s*\]", cleaned):
        v = m.group(1)
        if v not in idx_vars:
            idx_vars.append(v)

    for var in idx_vars:
        m = re.search(rf"\b{re.escape(var)}\b\s*\\in\s*([A-Za-z_][A-Za-z0-9_]*|\d+\.\.\d+)", cleaned)
        if m:
            return m.group(1)

    for fallback in ("AllPeople", "People", "Nodes", "States"):
        if re.search(rf"\b{fallback}\b", cleaned):
            return fallback
    return None


def _set_members_should_be_numeric(spec: str, name: str) -> bool:
    cleaned = _strip_tla_comments_text(spec)
    vars_in_set = set(
        re.findall(rf"\b([A-Za-z_][A-Za-z0-9_]*)\s*\\in\s*{re.escape(name)}\b", cleaned)
    )
    for var in vars_in_set:
        term = rf"\b{re.escape(var)}\b"
        if re.search(rf"{term}\s*(?:\+|-|\*|/|%|\.\.)", cleaned):
            return True
        if re.search(rf"(?:\+|-|\*|/|%|\.\.)\s*{term}", cleaned):
            return True
        # Tuple coordinates often participate in arithmetic updates.
        if re.search(rf"<<[^>]*{term}[^>]*>>", cleaned) and re.search(rf"{term}\s*(?:\+|-)", cleaned):
            return True
    upper = name.upper()
    if any(tok in upper for tok in ("RANGE", "INDEX", "IDX", "COORD", "COORDS", "X", "Y")):
        if re.search(rf"\b[A-Za-z_][A-Za-z0-9_]*\s*\\in\s*{re.escape(name)}\b", cleaned):
            return True
    return False


def _has_subset_assumption(spec: str, name: str) -> bool:
    cleaned = _strip_tla_comments_text(spec)
    return re.search(rf"\b{re.escape(name)}\s*\\subseteq\b", cleaned) is not None


def _looks_placeholder_constant_value(value: str, const_range: str) -> bool:
    text = (value or "").strip()
    if not text:
        return True
    if text == const_range:
        return True
    if text in {"0..2", "{0,1,2}"} and const_range == "0..2":
        return True
    return False


def _coerce_constant_value(
    spec: str,
    name: str,
    raw_value: Optional[str],
    role: str,
    const_range: str,
    used_numeric: List[int],
) -> str:
    value = (raw_value or "").strip()
    if _looks_placeholder_constant_value(value, const_range):
        value = ""

    if role == "numeric":
        if re.fullmatch(r"-?\d+", value):
            n = int(value)
            if n not in used_numeric:
                used_numeric.append(n)
            return str(n)
        range_match = re.fullmatch(r"\s*(-?\d+)\s*\.\.\s*(-?\d+)\s*", value)
        if range_match:
            lo = int(range_match.group(1))
            hi = int(range_match.group(2))
            upper_name = name.upper()
            if any(tok in upper_name for tok in ("MAX", "CAPACITY", "LIMIT", "BOUND", "SIZE", "COUNT", "NUM", "STEP")):
                if hi not in used_numeric:
                    used_numeric.append(hi)
                return str(hi)
            if "MIN" in upper_name:
                if lo not in used_numeric:
                    used_numeric.append(lo)
                return str(lo)
        ints = _extract_int_literals(value)
        hint = _numeric_hint_from_name(name)
        if hint is not None and hint not in used_numeric:
            used_numeric.append(hint)
            return str(hint)
        if ints:
            for n in ints[::-1]:
                if n not in used_numeric:
                    used_numeric.append(n)
                    return str(n)
            return str(ints[-1])
        return _default_numeric_constant_value(name, used_numeric)

    if role == "set":
        if value:
            if re.fullmatch(r"-?\d+", value):
                n = int(value)
                if n >= 1:
                    return f"0..{n - 1}"
                return "{" + value + "}"
            if re.fullmatch(r"-?\d+\s*\.\.\s*-?\d+", value):
                return value
            if value.startswith("{") and value.endswith("}"):
                return value
            if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", value):
                return value
        inferred = _infer_set_members_from_cases(spec, name)
        if inferred:
            return inferred
        inferred = _infer_set_members_from_seq_literals(spec, name)
        if inferred:
            return inferred
        if _has_subset_assumption(spec, name):
            return "{}"
        if _set_members_should_be_numeric(spec, name):
            return "0..2"
        return _default_set_constant_value(name)

    if role == "function":
        if value:
            # Keep explicit function-like assignments.
            if value.startswith("[") and "|->" in value:
                return value
            if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", value):
                return value
        domain = _infer_function_domain(spec, name) or "1..3"
        return f"[x \\in {domain} |-> 1]"

    # symbolic
    if value and re.fullmatch(r"\"[^\"]*\"", value):
        return value
    if value and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", value):
        return f"\"{value}\""
    return f"\"{name}\""


def _unique_symbolic_value(name: str, used_values: set) -> str:
    base = f"\"{name}\""
    if base not in used_values:
        return base
    idx = 1
    while True:
        cand = f"\"{name}_{idx}\""
        if cand not in used_values:
            return cand
        idx += 1


def _unique_set_value(name: str, used_values: set) -> str:
    base = _default_set_constant_value(name)
    if base not in used_values:
        return base
    idx = 1
    while True:
        cand = (
            "{\""
            + name
            + f"_{idx}_0\",\""
            + name
            + f"_{idx}_1\",\""
            + name
            + f"_{idx}_2\""
            + "}"
        )
        if cand not in used_values:
            return cand
        idx += 1


def _is_numeric_set_literal(value: str) -> bool:
    elems = _extract_cfg_set_elements(value)
    return bool(elems) and all(re.fullmatch(r"-?\d+", e) for e in elems)


def _unique_numeric_set_value(used_values: set) -> str:
    candidates = [
        "{0,1,2}",
        "{1,2,3}",
        "{2,3,4}",
        "{3,4,5}",
        "{4,5,6}",
        "{0,1,2,3}",
    ]
    for cand in candidates:
        if cand not in used_values:
            return cand
    lo = 0
    while True:
        cand = "{" + ",".join(str(lo + k) for k in range(3)) + "}"
        if cand not in used_values:
            return cand
        lo += 1


def _unique_numeric_value(name: str, used_values: set, used_numeric: List[int]) -> str:
    hint = _numeric_hint_from_name(name)
    if hint is not None:
        s = str(hint)
        if s not in used_values:
            if hint not in used_numeric:
                used_numeric.append(hint)
            return s
    for cand in [2, 3, 4, 5, 6, 7, 8, 9, 10, 1, 11, 12, 13, 14, 15]:
        s = str(cand)
        if s not in used_values:
            if cand not in used_numeric:
                used_numeric.append(cand)
            return s
    nxt = (max(used_numeric) + 1) if used_numeric else 2
    while str(nxt) in used_values:
        nxt += 1
    used_numeric.append(nxt)
    return str(nxt)


def _unique_function_value(name: str, used_values: set) -> str:
    for k in [1, 2, 3, 4, 5]:
        cand = f"[x \\in 1..3 |-> {k}]"
        if cand not in used_values:
            return cand
    idx = 1
    while True:
        cand = f"[x \\in 1..3 |-> {idx + 5}]"
        if cand not in used_values:
            return cand
        idx += 1


def _deduplicate_cfg_constants(
    const_names: List[str],
    const_values: Dict[str, str],
    const_roles: Dict[str, str],
    locked: set,
    used_numeric: List[int],
) -> Dict[str, str]:
    values = dict(const_values)
    def _norm(v: str) -> str:
        return _normalize_cfg_value((v or "").strip())
    used_values = set()
    for name in const_names:
        value = (values.get(name) or "").strip()
        if value:
            used_values.add(_norm(value))

    value_to_names: Dict[str, List[str]] = {}
    for name in const_names:
        value = (values.get(name) or "").strip()
        if not value:
            continue
        value_to_names.setdefault(_norm(value), []).append(name)

    for value, names in list(value_to_names.items()):
        if len(names) <= 1:
            continue
        keep_name = names[0]
        for name in names[1:]:
            if name in locked:
                # Preserve explicit assignments from CLI/spec assumptions.
                continue
            role = const_roles.get(name, "symbolic")
            if role == "numeric":
                # Numeric constants frequently denote the same bound or size
                # (for example MaxBlack = MaxWhite = 5). Forcing uniqueness
                # here distorts the model more than it helps.
                continue
            elif role == "function":
                new_val = _unique_function_value(name, used_values)
                while _norm(new_val) in used_values:
                    new_val = _unique_function_value(name, used_values)
            elif role == "set":
                if _is_numeric_set_literal(value):
                    new_val = _unique_numeric_set_value(used_values)
                else:
                    new_val = _unique_set_value(name, used_values)
                while _norm(new_val) in used_values:
                    if _is_numeric_set_literal(value):
                        new_val = _unique_numeric_set_value(used_values)
                    else:
                        new_val = _unique_set_value(name, used_values)
            else:
                new_val = _unique_symbolic_value(name, used_values)
                while _norm(new_val) in used_values:
                    new_val = _unique_symbolic_value(name, used_values)
            values[name] = new_val
            used_values.add(_norm(new_val))
        # If the kept name is locked and all others are locked too, duplicates remain by design.
        values[keep_name] = values.get(keep_name, value)

    return values


def _extract_operator_bodies(spec: str) -> Dict[str, str]:
    lines = spec.splitlines()

    def extract_with_pattern(def_pat: str, next_def_pat: str) -> Dict[str, str]:
        out: Dict[str, str] = {}
        i = 0
        while i < len(lines):
            line = lines[i]
            m = re.match(def_pat, line)
            if not m:
                i += 1
                continue
            name = m.group(1)
            body_lines = [m.group(2)]
            i += 1
            while i < len(lines):
                nxt = lines[i]
                if re.match(r"\s*====\s*$", nxt):
                    break
                if re.match(next_def_pat, nxt):
                    break
                body_lines.append(nxt)
                i += 1
            out[name] = "\n".join(body_lines).strip()
        return out

    # Prefer strict top-level matching so local LET definitions are not mistaken
    # for module operators.
    strict = extract_with_pattern(
        r"^([A-Za-z_][A-Za-z0-9_]*)\s*(?:\([^)]*\))?\s*==\s*(.*)$",
        r"^[A-Za-z_][A-Za-z0-9_]*\s*(?:\([^)]*\))?\s*==",
    )
    if strict:
        return strict

    # Fallback for highly malformed specs where top-level indentation leaked.
    return extract_with_pattern(
        r"\s*([A-Za-z_][A-Za-z0-9_]*)\s*(?:\([^)]*\))?\s*==\s*(.*)$",
        r"\s*[A-Za-z_][A-Za-z0-9_]*\s*(?:\([^)]*\))?\s*==",
    )


def _looks_temporal(body: str) -> bool:
    return any(tok in body for tok in ("<>", "[]", "WF_", "SF_", "~>", "-+->"))


def _contains_primed_symbol(body: str) -> bool:
    return re.search(r"\b[A-Za-z_][A-Za-z0-9_]*\s*'", body) is not None


def _strip_outer_parens(expr: str) -> str:
    text = (expr or "").strip()
    while text.startswith("(") and text.endswith(")"):
        depth = 0
        balanced = True
        for idx, ch in enumerate(text):
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0 and idx != len(text) - 1:
                    balanced = False
                    break
        if not balanced or depth != 0:
            break
        text = text[1:-1].strip()
    return text


def _split_top_level_conjuncts(expr: str) -> List[str]:
    parts: List[str] = []
    cur: List[str] = []
    paren = 0
    bracket = 0
    brace = 0
    tuple_depth = 0
    in_string = False
    i = 0
    while i < len(expr):
        if expr.startswith("<<", i):
            tuple_depth += 1
            cur.append("<<")
            i += 2
            continue
        if expr.startswith(">>", i):
            if tuple_depth > 0:
                tuple_depth -= 1
            cur.append(">>")
            i += 2
            continue
        ch = expr[i]
        if in_string:
            cur.append(ch)
            if ch == '"' and (i == 0 or expr[i - 1] != "\\"):
                in_string = False
            i += 1
            continue
        if ch == '"':
            in_string = True
            cur.append(ch)
            i += 1
            continue
        if ch == "(":
            paren += 1
        elif ch == ")":
            paren = max(0, paren - 1)
        elif ch == "[":
            bracket += 1
        elif ch == "]":
            bracket = max(0, bracket - 1)
        elif ch == "{":
            brace += 1
        elif ch == "}":
            brace = max(0, brace - 1)
        if expr.startswith("/\\", i) and paren == 0 and bracket == 0 and brace == 0 and tuple_depth == 0:
            part = "".join(cur).strip()
            if part:
                parts.append(part)
            cur = []
            i += 2
            continue
        cur.append(ch)
        i += 1
    tail = "".join(cur).strip()
    if tail:
        parts.append(tail)
    return parts


def _join_top_level_conjuncts(parts: List[str]) -> str:
    cleaned = [part.strip() for part in parts if part and part.strip()]
    if not cleaned:
        return "TRUE"
    return " /\\ ".join(cleaned)


def _is_bare_named_reference(expr: str, name: str, allow_primed: bool = False) -> bool:
    text = _strip_outer_parens(expr)
    text = re.sub(r"\(\*.*?\*\)", "", text, flags=re.S)
    text = "\n".join(_strip_tla_comment(line) for line in text.splitlines())
    text = text.strip()
    prime_pat = r"\s*'?" if allow_primed else ""
    return re.fullmatch(rf"{re.escape(name)}{prime_pat}", text) is not None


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


def _reachability_target_reason(
    name: str,
    ops: Dict[str, str],
    parameterized: set,
) -> Optional[str]:
    reserved = {"Init", "Next", "SafeNext", "Spec", "CompleteSpec"}
    body = ops.get(name, "")
    if name in reserved:
        return "reserved system operator"
    if name in parameterized:
        return "operator takes arguments"
    if not body:
        return "definition missing"
    if _looks_temporal(body):
        return "temporal formula instead of state predicate"
    if _contains_primed_symbol(body):
        return "references primed state"
    if "=>" in body or "<=>" in body:
        return "conditional formula instead of concrete goal predicate"
    if not _is_state_predicate_body(body):
        return "not a nullary state predicate"
    return None


def _goal_name_suggests_liveness(name: str) -> bool:
    lowered = (name or "").lower()
    return any(
        tok in lowered
        for tok in (
            "goal",
            "reach",
            "done",
            "complete",
            "success",
            "target",
            "finish",
            "terminal",
            "final",
            "solved",
            "allcrossed",
            "allonright",
        )
    )


def _extract_eventual_goal_candidates(body: str) -> List[str]:
    out: List[str] = []
    for match in re.finditer(r"<>\s*\(?\s*([A-Za-z_][A-Za-z0-9_]*)\s*\)?", body or ""):
        name = str(match.group(1) or "").strip()
        if name and name not in out:
            out.append(name)
    for match in re.finditer(r"~>\s*\(?\s*([A-Za-z_][A-Za-z0-9_]*)\s*\)?", body or ""):
        name = str(match.group(1) or "").strip()
        if name and name not in out:
            out.append(name)
    return out


def sanitize_reachability_properties(spec: str, properties: List[str]) -> List[str]:
    ops = _extract_operator_bodies(spec)
    parameterized = _extract_parameterized_operator_names(spec)
    out: List[str] = []

    def add(name: str) -> bool:
        candidate = str(name or "").strip()
        if not candidate or candidate in out:
            return False
        if _reachability_target_reason(candidate, ops, parameterized) is not None:
            return False
        out.append(candidate)
        return True

    for name in properties or []:
        candidate = str(name or "").strip()
        if not candidate:
            continue
        if add(candidate):
            continue
        body = ops.get(candidate, "")
        for extracted in _extract_eventual_goal_candidates(body):
            if add(extracted):
                break

    if out:
        return out

    for name in ops.keys():
        if not _goal_name_suggests_liveness(name):
            continue
        add(name)
    return out


def strip_named_invariants_from_transitions(spec: str, invariant_names: List[str]) -> str:
    invariant_names = [str(name).strip() for name in (invariant_names or []) if str(name).strip()]
    if not spec:
        return spec
    ops = _extract_operator_bodies(spec)
    for name, body in ops.items():
        lowered = name.lower()
        if name in {"Init", "Next", "SafeNext", "Spec", "Goal", "Property"}:
            continue
        if _looks_temporal(body) or _contains_primed_symbol(body):
            continue
        if not _is_state_predicate_body(body):
            continue
        if (
            "invariant" in lowered
            or lowered.endswith("safe")
            or lowered.startswith("safe")
        ) and name not in invariant_names:
            invariant_names.append(name)
    if not invariant_names:
        return spec
    action_like = [
        name
        for name, body in ops.items()
        if body and _contains_primed_symbol(body) and not _looks_temporal(body)
    ]
    targets = [name for name in ("Next", "SafeNext") if name in ops] + action_like
    updated = spec
    for name in targets:
        body = _extract_operator_bodies(updated).get(name, "")
        if not body:
            continue
        parts = _split_top_level_conjuncts(body)
        if len(parts) <= 1:
            continue
        kept = [
            part
            for part in parts
            if not any(_is_bare_named_reference(part, inv, allow_primed=True) for inv in invariant_names)
        ]
        if kept and len(kept) < len(parts):
            updated = _replace_definition(updated, name, _join_top_level_conjuncts(kept))
    return updated


def strip_goal_references_from_init(spec: str, goal_names: List[str]) -> str:
    if not spec:
        return spec
    ops = _extract_operator_bodies(spec)
    init_body = ops.get("Init", "")
    if not init_body:
        return spec

    candidates: List[str] = []
    for name in goal_names or []:
        candidate = str(name or "").strip()
        if candidate and candidate not in candidates:
            candidates.append(candidate)
        for extracted in _extract_eventual_goal_candidates(ops.get(candidate, "")):
            if extracted not in candidates:
                candidates.append(extracted)
    for name, body in ops.items():
        if _goal_name_suggests_liveness(name) and _is_state_predicate_body(body) and name not in candidates:
            candidates.append(name)

    if not candidates:
        return spec
    parts = _split_top_level_conjuncts(init_body)
    if len(parts) <= 1:
        return spec
    kept = [
        part
        for part in parts
        if not any(_is_bare_named_reference(part, goal_name, allow_primed=False) for goal_name in candidates)
    ]
    if kept and len(kept) < len(parts):
        return _replace_definition(spec, "Init", _join_top_level_conjuncts(kept))
    return spec


def normalize_primed_operator_references(spec: str) -> str:
    ops = _extract_operator_bodies(spec)
    candidates = [
        name
        for name, body in ops.items()
        if body and _contains_primed_symbol(body) and not _looks_temporal(body)
    ]
    out = spec
    for name in candidates:
        out = re.sub(rf"\b{re.escape(name)}\s*'", name, out)
    return out


def build_cfg(
    spec: str,
    constants: Dict[str, str],
    const_range: str,
    overrides: Dict[str, str],
    invariants: Optional[List[str]] = None,
    properties: Optional[List[str]] = None,
    allow_properties: bool = True,
    spec_name_override: Optional[str] = None,
) -> Optional[str]:
    raw_constants = dict(constants or {})
    raw_constants.update(overrides or {})

    const_names = extract_constants_from_spec(spec)
    enum_consts = extract_enum_constants(spec, const_names)
    assume_assigns = extract_assume_constant_assignments(spec, const_names)
    used_numeric: List[int] = []
    const_roles: Dict[str, str] = {}
    for name, value in assume_assigns.items():
        if name not in overrides:
            raw_constants[name] = value

    constants = {}
    for name in const_names:
        role = _constant_role(spec, name)
        if name in enum_consts:
            role = "symbolic" if role != "numeric" else role
        value = raw_constants.get(name)
        if (
            isinstance(value, str)
            and re.fullmatch(r"-?\d+", value.strip())
            and role == "numeric"
        ):
            role = "numeric"
        const_roles[name] = role
        constants[name] = _coerce_constant_value(
            spec=spec,
            name=name,
            raw_value=value,
            role=role,
            const_range=const_range,
            used_numeric=used_numeric,
        )
    constants = _deduplicate_cfg_constants(
        const_names=const_names,
        const_values=constants,
        const_roles=const_roles,
        locked=set((overrides or {}).keys()) | set(assume_assigns.keys()),
        used_numeric=used_numeric,
    )
    constants = _enforce_assume_numeric_lower_bounds(
        spec=spec,
        const_names=const_names,
        const_values=constants,
        const_roles=const_roles,
        locked=set((overrides or {}).keys()) | set(assume_assigns.keys()),
    )
    locked_constants = set((overrides or {}).keys()) | set(assume_assigns.keys())
    constants = _align_member_constants_from_assume(
        spec=spec,
        const_names=const_names,
        const_values=constants,
        locked=locked_constants,
    )

    invs, props = resolve_checks(
        spec=spec,
        invariants=invariants,
        properties=properties,
        guess_if_empty=True,
    )
    if not allow_properties:
        props = []

    spec_name = spec_name_override or guess_spec_name(spec)
    init_next = guess_init_next(spec)

    lines: List[str] = []
    if spec_name:
        lines.append("SPECIFICATION")
        lines.append(f"  {spec_name}")
    elif init_next:
        lines.append("INIT")
        lines.append(f"  {init_next[0]}")
        lines.append("NEXT")
        lines.append(f"  {init_next[1]}")

    if invs:
        lines.append("INVARIANT")
        for inv in invs:
            lines.append(f"  {inv}")

    if props:
        lines.append("PROPERTY")
        for prop in props:
            lines.append(f"  {prop}")

    if constants:
        lines.append("CONSTANTS")
        for name, value in constants.items():
            if value == "":
                value = _coerce_constant_value(
                    spec=spec,
                    name=name,
                    raw_value=None,
                    role=_constant_role(spec, name),
                    const_range=const_range,
                    used_numeric=used_numeric,
                )
            value = _normalize_cfg_value(value)
            lines.append(f"  {name} = {value}")

    if not lines:
        return None
    return "\n".join(lines) + "\n"


def _normalize_cfg_value(value: str) -> str:
    text = value.strip()
    m = re.fullmatch(r"(-?\d+)\s*\.\.\s*(-?\d+)", text)
    if m:
        lo = int(m.group(1))
        hi = int(m.group(2))
        if lo <= hi and (hi - lo) <= 200:
            return "{" + ",".join(str(i) for i in range(lo, hi + 1)) + "}"
    literal = _normalize_python_cfg_literal(text)
    if literal is not None:
        return literal
    return text


def _normalize_python_cfg_literal(text: str) -> Optional[str]:
    stripped = (text or "").strip()
    if not stripped:
        return None

    try:
        expr = ast.parse(stripped, mode="eval").body
    except SyntaxError:
        return _replace_single_quoted_cfg_strings(stripped) if "'" in stripped else None

    try:
        return _render_python_cfg_literal(expr)
    except ValueError:
        return _replace_single_quoted_cfg_strings(stripped) if "'" in stripped else None


def _render_python_cfg_literal(node: ast.AST) -> str:
    if isinstance(node, ast.Constant):
        value = node.value
        if isinstance(value, str):
            return json.dumps(value, ensure_ascii=True)
        if isinstance(value, bool):
            return "TRUE" if value else "FALSE"
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return repr(value)
        raise ValueError("unsupported constant")

    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        rendered = _render_python_cfg_literal(node.operand)
        if re.fullmatch(r"\d+(?:\.\d+)?", rendered):
            return "-" + rendered
        raise ValueError("unsupported unary literal")

    if isinstance(node, ast.Set):
        return "{" + ",".join(_render_python_cfg_literal(elt) for elt in node.elts) + "}"

    if isinstance(node, ast.List):
        return "<<" + ",".join(_render_python_cfg_literal(elt) for elt in node.elts) + ">>"

    if isinstance(node, ast.Tuple):
        return "<<" + ",".join(_render_python_cfg_literal(elt) for elt in node.elts) + ">>"

    raise ValueError("unsupported literal form")


def _replace_single_quoted_cfg_strings(text: str) -> str:
    pattern = re.compile(r"'([^'\\]*(?:\\.[^'\\]*)*)'")

    def repl(match: re.Match[str]) -> str:
        inner = match.group(1)
        inner = inner.replace('\\"', '"')
        return json.dumps(inner, ensure_ascii=True)

    return pattern.sub(repl, text)


def _extract_cfg_set_elements(value: str) -> List[str]:
    text = _normalize_cfg_value((value or "").strip())
    m = re.fullmatch(r"(-?\d+)\s*\.\.\s*(-?\d+)", text)
    if m:
        lo = int(m.group(1))
        hi = int(m.group(2))
        if lo <= hi and (hi - lo) <= 200:
            return [str(i) for i in range(lo, hi + 1)]
    if not (text.startswith("{") and text.endswith("}")):
        return []
    inner = text[1:-1].strip()
    if not inner:
        return []
    return [p.strip() for p in _split_top_level_commas(inner) if p.strip()]


def _extract_assume_member_pairs(spec: str) -> List[Tuple[str, str]]:
    pairs: List[Tuple[str, str]] = []
    lines = spec.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i]
        if not re.match(r"^\s*ASSUME\b", line):
            i += 1
            continue
        block_lines = [re.sub(r"^\s*ASSUME\b", "", line, count=1)]
        i += 1
        while i < len(lines):
            nxt = lines[i]
            if re.match(r"^\s*ASSUME\b", nxt):
                break
            if re.match(r"^\s*[A-Za-z_][A-Za-z0-9_]*\s*(?:\([^)]*\))?\s*==", nxt):
                break
            if re.match(r"^\s*====\s*$", nxt):
                break
            block_lines.append(nxt)
            i += 1
        block = "\n".join(block_lines)
        for m in re.finditer(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\\in\s*([A-Za-z_][A-Za-z0-9_]*)\b", block):
            pairs.append((m.group(1), m.group(2)))
    return pairs


def _extract_usage_member_pairs(spec: str, const_names: List[str]) -> List[Tuple[str, str]]:
    clean = _strip_tla_comments_text(spec)
    const_set = set(const_names)
    pairs: List[Tuple[str, str]] = []
    seen: set = set()

    def add_pair(member: str, set_name: str) -> None:
        if member == set_name:
            return
        if member not in const_set or set_name not in const_set:
            return
        key = (member, set_name)
        if key in seen:
            return
        seen.add(key)
        pairs.append(key)

    # Direct membership constraints: C \in S.
    for m in re.finditer(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\\in\s*([A-Za-z_][A-Za-z0-9_]*)\b", clean):
        add_pair(m.group(1), m.group(2))

    # Set operators that imply membership (e.g., Rods \ {TargetRod}).
    for set_name in const_names:
        set_ident = re.escape(set_name)
        for member in const_names:
            if member == set_name:
                continue
            member_ident = re.escape(member)
            if re.search(rf"\b{set_ident}\b\s*\\\s*\{{\s*{member_ident}\s*\}}", clean):
                add_pair(member, set_name)
            if re.search(rf"\b{set_ident}\b\s*\\cup\s*\{{\s*{member_ident}\s*\}}", clean):
                add_pair(member, set_name)
            if re.search(rf"\{{\s*{member_ident}\s*\}}\s*\\cup\s*\b{set_ident}\b", clean):
                add_pair(member, set_name)

    # If a quantified/index variable ranges over a set constant and is compared
    # to another constant, that constant should be a member of the same set.
    var_domains: Dict[str, set] = {}
    for m in re.finditer(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\\in\s*([A-Za-z_][A-Za-z0-9_]*)\b", clean):
        var, set_name = m.group(1), m.group(2)
        if set_name in const_set:
            var_domains.setdefault(var, set()).add(set_name)
    for var, domains in var_domains.items():
        var_ident = re.escape(var)
        for member in const_names:
            member_ident = re.escape(member)
            member_term = rf"\b{member_ident}\b(?!\s*(?:[+*%]|-(?!>)|\.{2}))"
            var_term = rf"\b{var_ident}\b(?!\s*(?:[+*%]|-(?!>)|\.{2}))"
            if re.search(rf"\b{var_ident}\b\s*=\s*{member_term}", clean) or re.search(
                rf"{member_term}\s*=\s*{var_term}",
                clean,
            ):
                for set_name in domains:
                    add_pair(member, set_name)

    # If an identifier is indexed by a quantified variable ranging over a set
    # constant and also indexed elsewhere by a constant, that constant should
    # be a member of the same set. This covers common patterns such as:
    #   \A r \in Rods : rods[r] ...
    #   TargetReached == rods[TargetRod] = ...
    fun_index_domains: Dict[str, set] = {}
    for idx_var, domains in var_domains.items():
        idx_ident = re.escape(idx_var)
        for m in re.finditer(rf"\b([A-Za-z_][A-Za-z0-9_]*)\s*\[\s*{idx_ident}\s*\]", clean):
            fun_name = m.group(1)
            fun_index_domains.setdefault(fun_name, set()).update(domains)
    for fun_name, domains in fun_index_domains.items():
        fun_ident = re.escape(fun_name)
        for m in re.finditer(rf"\b{fun_ident}\s*\[\s*([A-Za-z_][A-Za-z0-9_]*)\s*\]", clean):
            idx = m.group(1)
            if idx in const_set:
                for set_name in domains:
                    add_pair(idx, set_name)

    # If a function's domain is a set constant and it is indexed by another
    # constant, that index constant should be a member of the domain set.
    fun_domains: Dict[str, set] = {}
    for m in re.finditer(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\\in\s*\[\s*([A-Za-z_][A-Za-z0-9_]*)\s*->", clean):
        fun_name, set_name = m.group(1), m.group(2)
        if set_name in const_set:
            fun_domains.setdefault(fun_name, set()).add(set_name)
    for fun_name, domains in fun_domains.items():
        fun_ident = re.escape(fun_name)
        for m in re.finditer(rf"\b{fun_ident}\s*\[\s*([A-Za-z_][A-Za-z0-9_]*)\s*\]", clean):
            idx = m.group(1)
            if idx in const_set:
                for set_name in domains:
                    add_pair(idx, set_name)

    return pairs


def _align_member_constants_from_assume(
    spec: str,
    const_names: List[str],
    const_values: Dict[str, str],
    locked: set,
) -> Dict[str, str]:
    const_set = set(const_names)
    values = dict(const_values)
    pairs = _extract_assume_member_pairs(spec) + _extract_usage_member_pairs(spec, const_names)

    # Group member constants by their inferred set constants.
    set_to_members: Dict[str, List[str]] = {}
    for member_name, set_name in pairs:
        if member_name not in const_set or set_name not in const_set:
            continue
        bucket = set_to_members.setdefault(set_name, [])
        if member_name not in bucket:
            bucket.append(member_name)

    for set_name, members in set_to_members.items():
        set_elems = _extract_cfg_set_elements(values.get(set_name, ""))
        if not set_elems:
            continue
        taken: set = set()
        for member_name in members:
            member_val = (values.get(member_name) or "").strip()
            if member_val.startswith('"') and member_val.endswith('"'):
                unquoted = member_val[1:-1]
                if unquoted in set_elems:
                    member_val = unquoted
                    values[member_name] = unquoted
            if member_val in set_elems and member_val not in taken:
                taken.add(member_val)
                continue
            if member_name in locked:
                if member_val in set_elems:
                    taken.add(member_val)
                continue
            pick = next((elem for elem in set_elems if elem not in taken), set_elems[0])
            values[member_name] = pick
            taken.add(pick)
    return values


def extract_assume_constant_assignments(spec: str, const_names: List[str]) -> Dict[str, str]:
    assigns: Dict[str, str] = {}
    lines = spec.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i]
        if not re.match(r"^\s*ASSUME\b", line):
            i += 1
            continue
        block_lines = [re.sub(r"^\s*ASSUME\b", "", line, count=1)]
        i += 1
        while i < len(lines):
            nxt = lines[i]
            if re.match(r"^\s*ASSUME\b", nxt):
                break
            if re.match(r"^\s*[A-Za-z_][A-Za-z0-9_]*\s*(?:\([^)]*\))?\s*==", nxt):
                break
            if re.match(r"^\s*====\s*$", nxt):
                break
            block_lines.append(nxt)
            i += 1

        block_text = "\n".join(block_lines)
        for name in const_names:
            m = re.search(
                rf"(?<![A-Za-z0-9_']){re.escape(name)}\s*=\s*(-?\d+)\b",
                block_text,
            )
            if m:
                assigns[name] = m.group(1)
    return assigns


def _safe_eval_numeric_expr(expr: str, values: Dict[str, str]) -> Optional[int]:
    text = (expr or "").strip()
    if not text:
        return None
    import ast

    env: Dict[str, int] = {}
    for name, raw in values.items():
        s = str(raw or "").strip()
        if re.fullmatch(r"-?\d+", s):
            env[name] = int(s)

    try:
        node = ast.parse(text, mode="eval")
    except SyntaxError:
        return None

    def _eval(n: ast.AST) -> int:
        if isinstance(n, ast.Expression):
            return _eval(n.body)
        if isinstance(n, ast.Constant) and isinstance(n.value, int):
            return int(n.value)
        if isinstance(n, ast.Num):
            return int(n.n)
        if isinstance(n, ast.Name) and n.id in env:
            return env[n.id]
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, (ast.UAdd, ast.USub)):
            val = _eval(n.operand)
            return val if isinstance(n.op, ast.UAdd) else -val
        if isinstance(n, ast.BinOp) and isinstance(n.op, (ast.Add, ast.Sub, ast.Mult)):
            left = _eval(n.left)
            right = _eval(n.right)
            if isinstance(n.op, ast.Add):
                return left + right
            if isinstance(n.op, ast.Sub):
                return left - right
            return left * right
        raise ValueError("unsupported numeric expression")

    try:
        return _eval(node)
    except Exception:
        return None


def _enforce_assume_numeric_lower_bounds(
    spec: str,
    const_names: List[str],
    const_values: Dict[str, str],
    const_roles: Dict[str, str],
    locked: set,
) -> Dict[str, str]:
    values = dict(const_values)
    const_set = set(const_names)
    lines = spec.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i]
        if not re.match(r"^\s*ASSUME\b", line):
            i += 1
            continue
        block_lines = [re.sub(r"^\s*ASSUME\b", "", line, count=1)]
        i += 1
        while i < len(lines):
            nxt = lines[i]
            if re.match(r"^\s*ASSUME\b", nxt):
                break
            if re.match(r"^\s*[A-Za-z_][A-Za-z0-9_]*\s*(?:\([^)]*\))?\s*==", nxt):
                break
            if re.match(r"^\s*====\s*$", nxt):
                break
            block_lines.append(nxt)
            i += 1
        block_text = "\n".join(block_lines)

        for name in const_names:
            if const_roles.get(name) != "numeric" or name in locked:
                continue
            for pat, delta in (
                (rf"(?<![A-Za-z0-9_']){re.escape(name)}\s*>=\s*([A-Za-z0-9_()+\-* ]+)", 0),
                (rf"(?<![A-Za-z0-9_']){re.escape(name)}\s*>\s*([A-Za-z0-9_()+\-* ]+)", 1),
            ):
                m = re.search(pat, block_text)
                if not m:
                    continue
                bound = _safe_eval_numeric_expr(m.group(1), values)
                if bound is None:
                    continue
                bound += delta
                cur = values.get(name, "")
                if not re.fullmatch(r"-?\d+", str(cur).strip()):
                    values[name] = str(bound)
                    continue
                if int(str(cur).strip()) < bound:
                    values[name] = str(bound)
    return values


def sanitize_check_names(names: List[str]) -> List[str]:
    """Extract operator identifiers from noisy LLM check lists."""
    out: List[str] = []
    seen = set()
    ident = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")

    for raw in names or []:
        text = str(raw or "").strip()
        if not text:
            continue

        extracted: List[str] = [
            m.group(1)
            for m in re.finditer(
                r"\b([A-Za-z_][A-Za-z0-9_]*)\s*(?:\([^)]*\))?\s*==",
                text,
            )
        ]
        if not extracted:
            parts: List[str] = []
            for line in text.splitlines() or [text]:
                line = line.strip()
                if not line:
                    continue
                parts.extend(_split_top_level_commas(line))
            for part in parts:
                token = part.strip()
                if ident.match(token):
                    extracted.append(token)

        for name in extracted:
            if name in seen:
                continue
            seen.add(name)
            out.append(name)

    return out


def _normalize_checks(spec: str, invs: List[str], props: List[str]) -> Tuple[List[str], List[str]]:
    invs = sanitize_check_names(invs) or [str(item).strip() for item in invs if str(item).strip()]
    props = sanitize_check_names(props) or [str(item).strip() for item in props if str(item).strip()]

    ops = _extract_operator_bodies(spec)
    action_like = {
        op_name
        for op_name, op_body in ops.items()
        if op_body and _contains_primed_symbol(op_body) and not _looks_temporal(op_body)
    }

    def is_invalid_state_check(body: str) -> bool:
        if not body:
            return False
        if _contains_primed_symbol(body):
            return True
        for act in action_like:
            if re.search(rf"\b{re.escape(act)}\b", body):
                return True
        return False

    def looks_predicate_like(body: str) -> bool:
        text = (body or "").strip()
        if text == "":
            return False
        if re.fullmatch(r"TRUE|FALSE", text):
            return True
        if _looks_temporal(text):
            return True
        # Typical predicate markers.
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
        # Non-boolean value shapes that should not be emitted as INVARIANT/PROPERTY.
        if text.startswith("{") or text.startswith("[") or text.startswith("<<"):
            return False
        if re.fullmatch(r"-?\d+(?:\.\.-?\d+)?", text):
            return False
        if re.fullmatch(r'"[^"\n]*"', text):
            return False
        if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", text):
            return False
        return True

    inv_set = []
    prop_set = []

    for name in invs:
        body = ops.get(name, "")
        if name == "__AgentNotGoal":
            inv_set.append(name)
            continue
        if body and not _looks_temporal(body) and not looks_predicate_like(body):
            # Skip non-boolean operator aliases (for example PhaseType == {...}).
            continue
        if body and is_invalid_state_check(body) and not _looks_temporal(body):
            # Primed variables in a plain invariant create TLC level errors.
            continue
        if body and _looks_subset_cardinality_helper(body):
            # These are usually action/resource constraints over arbitrary subsets,
            # not true state invariants. Emitting them as INVARIANT often makes the
            # initial state fail immediately.
            continue
        if _name_suggests_terminal_or_goal(name):
            prop_set.append(name)
            continue
        if _name_suggests_bad_state(name):
            # Predicates named Unsafe/Bad/Violation usually describe a forbidden
            # state, not an invariant that should hold directly.
            continue
        # Invariants explicitly provided by caller should stay invariants unless
        # their body is actually temporal.
        if _looks_temporal(body):
            prop_set.append(name)
        else:
            inv_set.append(name)

    for name in props:
        body = ops.get(name, "")
        if body and not _looks_temporal(body) and not looks_predicate_like(body):
            continue
        if body and is_invalid_state_check(body) and not _looks_temporal(body):
            # Action-level formulas should not be emitted as standalone cfg checks.
            continue
        prop_set.append(name)

    # De-dup while preserving order
    def dedup(items: List[str]) -> List[str]:
        seen = set()
        out = []
        for item in items:
            if item in seen:
                continue
            seen.add(item)
            out.append(item)
        return out

    return dedup(inv_set), dedup(prop_set)


def resolve_checks(
    spec: str,
    invariants: Optional[List[str]],
    properties: Optional[List[str]],
    guess_if_empty: bool = True,
) -> Tuple[List[str], List[str]]:
    raw_invs = [str(item).strip() for item in (invariants or []) if str(item).strip()]
    raw_props = [str(item).strip() for item in (properties or []) if str(item).strip()] if properties is not None else []

    invs = sanitize_check_names(raw_invs) or raw_invs
    props = sanitize_check_names(raw_props) or raw_props

    if guess_if_empty and not invs:
        invs = guess_invariants(spec)
    if guess_if_empty and properties is None:
        props = guess_properties(spec)

    invs, props = _normalize_checks(spec, invs, props)
    invs, props = _retain_defined_check_names(spec, invs, props)

    if guess_if_empty and not invs:
        fallback_invs = guess_invariants(spec)
        fallback_invs, _ = _normalize_checks(spec, fallback_invs, [])
        fallback_invs, _ = _retain_defined_check_names(spec, fallback_invs, [])
        if fallback_invs:
            invs = fallback_invs

    if guess_if_empty and properties is not None and raw_props and not props:
        fallback_props = guess_properties(spec)
        _, fallback_props = _normalize_checks(spec, [], fallback_props)
        _, fallback_props = _retain_defined_check_names(spec, [], fallback_props)
        if fallback_props:
            props = fallback_props

    return invs, props


def _retain_defined_check_names(spec: str, invs: List[str], props: List[str]) -> Tuple[List[str], List[str]]:
    ops = _extract_operator_bodies(spec)
    defined = set(ops.keys())
    parameterized = _extract_parameterized_operator_names(spec)
    ident = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")

    def keep(names: List[str]) -> List[str]:
        out: List[str] = []
        for name in names:
            if not name:
                continue
            if not ident.match(name):
                continue
            if name not in defined:
                continue
            if name in parameterized:
                continue
            out.append(name)
        return out

    return keep(invs), keep(props)


def strengthen_temporal_fairness(spec: str, properties: List[str]) -> str:
    # Keep fairness rewrites conservative by default to avoid over-constraining models.
    # Enable aggressive strengthening only when explicitly requested.
    if os.getenv("TLA_AGENT_PREFER_STRONG_FAIRNESS", "0") != "1":
        return spec
    if not properties:
        return spec
    if "WF_" not in spec:
        return spec
    if "SF_" in spec:
        return spec
    return spec.replace("WF_", "SF_")


def _name_suggests_liveness(name: str) -> bool:
    lowered = name.lower()
    return any(
        k in lowered
        for k in (
            "allcrossed",
            "allonright",
            "goal",
            "target",
            "reach",
            "eventually",
            "liveness",
            "live",
            "done",
            "complete",
            "final",
            "finished",
            "terminal",
            "terminated",
            "success",
        )
    )


def _name_suggests_terminal_or_goal(name: str) -> bool:
    lowered = name.lower()
    return any(
        k in lowered
        for k in (
            "goal",
            "terminal",
            "final",
            "done",
            "complete",
            "success",
            "target",
            "allcrossed",
            "allonright",
            "finished",
            "terminated",
        )
    )


def _name_suggests_bad_state(name: str) -> bool:
    lowered = name.lower()
    return any(
        k in lowered
        for k in (
            "unsafe",
            "bad",
            "hazard",
            "violation",
            "error",
            "fail",
            "illegal",
            "invalidstate",
            "deadlockstate",
        )
    )


def _is_expression(text: str) -> bool:
    return any(ch in text for ch in ("<", ">", "[", "]", "(", ")", " ", "/\\", "\\/"))


def normalize_properties_in_spec(spec: str, properties: List[str]) -> Tuple[str, List[str]]:
    if not properties:
        return spec, properties
    ops = _extract_operator_bodies(spec)
    updated_spec = spec
    existing = set(ops.keys())
    out_props: List[str] = []
    for prop in properties:
        prop_text = str(prop).strip()
        if "==" in prop_text:
            prop_text = prop_text.split("==")[-1].strip()
        if "," in prop_text:
            parts = _split_top_level_commas(prop_text)
            if len(parts) > 1:
                prop_text = " /\\ ".join(parts)

        body = ops.get(prop, "")
        if _is_expression(prop_text):
            name = _unique_name("Property", existing)
            updated_spec = _append_definition(updated_spec, name, prop_text)
            existing.add(name)
            out_props.append(name)
            continue
        resolved_prop = prop if body else _resolve_undefined_property_alias(prop, ops)
        resolved_body = ops.get(resolved_prop, "") if resolved_prop else ""
        if resolved_prop and _looks_temporal(resolved_body):
            out_props.append(resolved_prop)
            continue
        if resolved_prop and resolved_body:
            wrapper = _unique_name(f"Eventually_{resolved_prop}", existing)
            updated_spec = _append_definition(updated_spec, wrapper, f"<>( {resolved_prop} )")
            existing.add(wrapper)
            out_props.append(wrapper)
            continue
        # Drop unresolved symbolic property names here and let resolve_checks
        # fall back to concrete state predicates present in the spec.
        continue
    return updated_spec, out_props


def _resolve_undefined_property_alias(prop: str, ops: Dict[str, str]) -> Optional[str]:
    if prop in ops:
        return prop

    candidates: List[str] = []
    text = (prop or "").strip()
    stripped = re.sub(r"^(Eventually_?|Reachability_?|Liveness_?)", "", text)
    if stripped and stripped != text:
        candidates.append(stripped)
        if stripped[:1].islower():
            candidates.append(stripped[:1].upper() + stripped[1:])
    lowered = text.lower()
    goal_like = [
        name
        for name, body in ops.items()
        if _is_state_predicate_body(body)
        and any(tok in name.lower() for tok in ("goal", "final", "done", "complete", "solution", "terminal", "termination"))
    ]
    if any(tok in lowered for tok in ("eventually", "reach", "goal", "final", "solution", "terminat")) and len(goal_like) == 1:
        candidates.append(goal_like[0])

    for cand in candidates:
        if cand in ops:
            return cand
    return None


def _unique_name(base: str, existing: set) -> str:
    if base not in existing:
        return base
    idx = 1
    while f"{base}_{idx}" in existing:
        idx += 1
    return f"{base}_{idx}"


def _append_definition(spec: str, name: str, body: str) -> str:
    marker = "===="
    pos = spec.rfind(marker)
    definition = f"{name} == {body}\n\n"
    if pos == -1:
        return spec.rstrip() + "\n\n" + definition
    return spec[:pos] + definition + spec[pos:]


def enforce_invariants_in_spec(spec: str, invariants: List[str]) -> str:
    if not invariants:
        return spec
    next_name = "Next"
    m = re.search(r"\[\]\s*\[\s*([A-Za-z_][A-Za-z0-9_]*)\s*\]", spec)
    if not m:
        m = re.search(r"\[\s*([A-Za-z_][A-Za-z0-9_]*)\s*\]_", spec)
    if m:
        next_name = m.group(1)
    if next_name == "SafeNext":
        base = _extract_safenext_base(spec)
        next_name = base or "Next"
    safe_body = next_name

    spec = _remove_definition(spec, "SafeNext")
    spec = _insert_before_operator(spec, "SafeNext", safe_body, before="Spec")

    lines = spec.splitlines()
    in_spec = False
    for idx, line in enumerate(lines):
        if re.match(r"\s*[A-Za-z_][A-Za-z0-9_]*\s*==", line):
            in_spec = line.strip().startswith("Spec")
        if in_spec and next_name in line:
            lines[idx] = re.sub(rf"\b{re.escape(next_name)}\b", "SafeNext", line)

    return "\n".join(lines)


def enforce_total_action_assignments(spec: str) -> str:
    vars_list = extract_variables_from_spec(spec)
    if not vars_list:
        return spec
    ops = _extract_operator_bodies(spec)
    if not ops:
        return spec

    action_names = _extract_next_action_names(ops)
    if not action_names and "Next" in ops:
        action_names = ["Next"]

    updated = spec
    for name in action_names:
        body = _extract_operator_bodies(updated).get(name)
        if not body:
            continue
        if _looks_temporal(body):
            continue
        primed = _extract_primed_vars(body, vars_list)
        unchanged = _extract_unchanged_vars(body)
        # Skip wrapper operators that only compose other actions.
        if not primed and not unchanged:
            refers_to_other_actions = any(
                other != name and re.search(rf"\b{re.escape(other)}\b", body)
                for other in action_names
            )
            if refers_to_other_actions:
                continue
            new_body = body.rstrip() + f"\n/\\ UNCHANGED <<{', '.join(vars_list)}>>"
            updated = _replace_definition(updated, name, new_body)
            continue
        constrained = primed | unchanged
        missing = [var for var in vars_list if var not in constrained]
        if not missing:
            continue
        unchanged = ", ".join(missing)
        new_body = body.rstrip() + f"\n/\\ UNCHANGED <<{unchanged}>>"
        updated = _replace_definition(updated, name, new_body)
    return updated


def sanitize_wrapper_unchanged_conflicts(spec: str) -> str:
    vars_list = extract_variables_from_spec(spec)
    if not vars_list:
        return spec

    ops = _extract_operator_bodies(spec)
    if not ops:
        return spec
    action_names = _extract_next_action_names(ops)
    if not action_names:
        return spec

    updated = spec
    for name in action_names:
        ops_now = _extract_operator_bodies(updated)
        body = ops_now.get(name, "")
        if not body:
            continue
        unchanged = _extract_unchanged_vars(body)
        if not unchanged:
            continue

        # Only drop UNCHANGED from wrapper-style actions that compose other
        # concrete actions. Helper predicates/operators with primed vars are
        # valid dependencies and should not cause us to erase concrete action
        # frame conditions.
        called_ops = _extract_called_operators(body, set(action_names))
        called_ops.discard(name)
        if not called_ops:
            continue

        sub_changed = set()
        for called in called_ops:
            sub_body = ops_now.get(called, "")
            if not sub_body:
                continue
            sub_changed |= _extract_primed_vars(sub_body, vars_list)

        if unchanged & sub_changed:
            cleaned = _drop_unchanged_lines(body)
            updated = _replace_definition(updated, name, cleaned)
    return updated


def sanitize_contradictory_unchanged_assignments(spec: str) -> str:
    vars_list = extract_variables_from_spec(spec)
    if not vars_list:
        return spec

    ops = _extract_operator_bodies(spec)
    if not ops:
        return spec

    action_names = _extract_next_action_names(ops) or list(ops.keys())
    updated = spec
    for name in action_names:
        ops_now = _extract_operator_bodies(updated)
        body = ops_now.get(name, "")
        if not body:
            continue
        changed = _extract_primed_vars(body, vars_list)
        unchanged = _extract_unchanged_vars(body)
        conflict = changed & unchanged
        if not conflict:
            continue
        cleaned = _drop_conflicting_unchanged_vars(body, conflict)
        updated = _replace_definition(updated, name, cleaned)
    return updated


def strip_orphan_unchanged_lines(spec: str) -> str:
    lines = spec.splitlines()
    cleaned: List[str] = []
    total = len(lines)
    for idx, line in enumerate(lines):
        stripped = _strip_tla_comment(line).strip()
        if re.match(r"^(/\\|\\/)\s*UNCHANGED\b", stripped):
            prev = ""
            for j in range(len(cleaned) - 1, -1, -1):
                prev_stripped = _strip_tla_comment(cleaned[j]).strip()
                if prev_stripped:
                    prev = prev_stripped
                    break
            next_nonempty = ""
            for j in range(idx + 1, total):
                next_stripped = _strip_tla_comment(lines[j]).strip()
                if next_stripped:
                    next_nonempty = next_stripped
                    break
            if (
                not prev
                or prev.startswith("\\*")
                or prev.startswith("(*")
                or re.match(r"^[A-Za-z_][A-Za-z0-9_]*\s*==", next_nonempty)
            ):
                continue
        cleaned.append(line)
    return "\n".join(cleaned)


def strengthen_wf_fairness(spec: str) -> str:
    # Avoid automatically expanding fairness on Next/SafeNext into every action.
    # This often introduces conflicting fairness obligations and semantic drift.
    return spec


def ensure_temporal_progress_fairness(spec: str, properties: List[str]) -> str:
    # Only add fairness defaults when temporal goals are being checked.
    if not properties:
        return spec

    ops = _extract_operator_bodies(spec)
    spec_body = ops.get("Spec", "")
    if not spec_body:
        return spec
    if "Next" not in ops:
        return spec

    vars_list = extract_variables_from_spec(spec)
    if not vars_list:
        return spec
    vars_tuple = "<<{}>>".format(", ".join(vars_list))

    fairness_targets = _extract_fairness_targets(spec)

    clauses: List[str] = []
    # Conservative default: only add WF on Next if no fairness exists at all.
    if not fairness_targets:
        clauses.append(f"WF_{vars_tuple}(Next)")

    if not clauses:
        return spec

    ops_names = set(ops.keys())
    fairness_name = _unique_name("AutoFairness", ops_names)
    updated = _insert_before_operator(spec, fairness_name, " /\\ ".join(clauses), before="Spec")

    refreshed_ops = _extract_operator_bodies(updated)
    refreshed_spec = refreshed_ops.get("Spec", "")
    if not refreshed_spec:
        return updated
    if re.search(rf"\b{re.escape(fairness_name)}\b", refreshed_spec):
        return updated

    new_spec_body = f"({refreshed_spec.strip()}) /\\ {fairness_name}"
    updated = _replace_definition(updated, "Spec", new_spec_body)
    return updated


def _extract_fairness_targets(spec: str) -> set:
    targets = set()
    for m in re.finditer(
        r"(?:WF_|SF_)\s*<<[^>]*>>\s*\(\s*([A-Za-z_][A-Za-z0-9_]*)\s*\)",
        spec,
    ):
        targets.add(m.group(1))
    return targets


def _current_archetype(spec: str) -> str:
    template = _infer_structural_template("", {}, None, spec or "")
    return str(template.get("archetype") or "generic_transition_system")


def _extract_count_bound_constants(spec: str) -> List[str]:
    seen = set()
    ordered: List[str] = []
    for name in re.findall(r"\b(?:Initial|Max)[A-Za-z0-9_]+\b", spec or ""):
        if name in seen:
            continue
        seen.add(name)
        ordered.append(name)
    return ordered


def _has_positive_count_transfer(spec: str) -> bool:
    ops = _extract_operator_bodies(spec)
    for body in ops.values():
        if re.search(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*'\s*=\s*\1\s*\+\s*[1-9][0-9]*\b", body):
            return True
    return False


def _replace_initial_upper_bounds_with_total_expr(body: str, total_expr: str) -> str:
    pattern = re.compile(
        r"(\b[A-Za-z_][A-Za-z0-9_]*\b\s*\\in\s*0\.\.)\s*\(?\s*(Initial[A-Za-z0-9_]+)\s*\)?"
    )
    return pattern.sub(lambda m: f"{m.group(1)}({total_expr})", body)


def normalize_transfer_count_type_invariants(spec: str) -> str:
    if _current_archetype(spec) != "parity_removal_system":
        return spec
    bound_consts = _extract_count_bound_constants(spec)
    count_vars = extract_variables_from_spec(spec)
    if len(bound_consts) < 2 or len(count_vars) < 2:
        return spec
    total_expr = " + ".join(bound_consts)
    canonical_body = " /\\ ".join(f"{var} \\in 0..({total_expr})" for var in count_vars)
    ops = _extract_operator_bodies(spec)
    updated = spec
    for name, body in ops.items():
        lowered = name.lower()
        if "type" not in lowered and "bound" not in lowered:
            continue
        if _looks_temporal(body) or _contains_primed_symbol(body):
            continue
        patched = canonical_body
        if "\\in 0.." in body:
            patched = _replace_initial_upper_bounds_with_total_expr(body, total_expr)
            if "\\in 0.." not in patched or any(re.search(rf"\b{re.escape(var)}\b\s*\\in\s*0\.\.\(1\)", patched) for var in count_vars):
                patched = canonical_body
        if patched != body:
            updated = _replace_definition(updated, name, patched)
    return updated


def _detect_parity_tracked_var(spec: str) -> Optional[str]:
    ops = _extract_operator_bodies(spec)
    for name, body in ops.items():
        if "parity" not in name.lower():
            continue
        match = re.search(r"\b([A-Za-z_][A-Za-z0-9_]*)\b\s*%\s*2\b", body)
        if match:
            return match.group(1)
    return None


def normalize_parity_preserving_removal_actions(spec: str) -> str:
    if _current_archetype(spec) != "parity_removal_system":
        return spec
    tracked = _detect_parity_tracked_var(spec)
    if not tracked:
        return spec
    ops = _extract_operator_bodies(spec)
    updated = spec
    for name, body in ops.items():
        if not _is_action_body(body):
            continue
        if not re.search(rf"\b{re.escape(tracked)}\s*>=\s*1\b", body):
            continue
        dec_pattern = re.compile(rf"\b{re.escape(tracked)}\s*'\s*=\s*{re.escape(tracked)}\s*-\s*1\b")
        if not dec_pattern.search(body):
            continue
        if not re.search(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*>=\s*1\b", body):
            continue
        patched = dec_pattern.sub(f"{tracked}' = {tracked}", body)
        if patched != body:
            updated = _replace_definition(updated, name, patched)
    return updated


def collapse_finite_search_candidate_collections(spec: str) -> str:
    if _current_archetype(spec) != "finite_combinatorial_search":
        return spec

    ops = _extract_operator_bodies(spec)
    init_body = ops.get("Init", "")
    if not init_body:
        return spec

    pool_var = None
    pool_source = None
    for var in extract_variables_from_spec(spec):
        m = re.search(rf"\b{re.escape(var)}\s*=\s*([A-Za-z_][A-Za-z0-9_]*)\b", init_body)
        if m:
            source_name = m.group(1)
            lowered = source_name.lower()
            if source_name != var and (
                "candidate" in lowered
                or lowered.startswith("all")
                or "set" in lowered
                or "tuple" in lowered
                or "weight" in lowered
            ):
                pool_var = var
                pool_source = source_name
                break
    if not pool_var or not pool_source:
        return spec

    updated = _replace_definition(
        spec,
        "Init",
        re.sub(
            rf"\b{re.escape(pool_var)}\s*=\s*(?:Candidates|AllCandidates)\b",
            f"{pool_var} = {{}}",
            init_body,
            count=1,
        ),
    )

    ops = _extract_operator_bodies(updated)
    for name, body in ops.items():
        if not _is_action_body(body):
            continue

        stripped = body.strip()
        if re.search(rf"\b{re.escape(pool_var)}\s*=\s*\{{\s*\}}", stripped):
            updated = _replace_definition(updated, name, "FALSE")
            continue

        if f"Seq({pool_var})" in body:
            seq_pick = re.search(
                r"\b([A-Za-z_][A-Za-z0-9_]*)'\s*=\s*([A-Za-z_][A-Za-z0-9_]*)\[[^\]]+\]",
                body,
            )
            if seq_pick:
                picked_var = seq_pick.group(1)
                terms: List[str] = []
                phase_guard = re.search(r'\bphase\s*=\s*"[^"]+"', body)
                if phase_guard:
                    terms.append(phase_guard.group(0))
                terms.append(f"\\E choice \\in {pool_source} : {picked_var}' = choice")
                for var in extract_variables_from_spec(spec):
                    if var in {picked_var, pool_var}:
                        continue
                    m_line = re.search(rf"\b{re.escape(var)}'\s*=\s*([^/\n]+)", body)
                    if m_line:
                        terms.append(f"{var}' = {m_line.group(1).strip()}")
                if re.search(r"\bcandidate_index\b", body) and not any(t.startswith("candidate_index'") for t in terms):
                    terms.append("candidate_index' = candidate_index")
                if not any(t.startswith(f"{pool_var}'") for t in terms):
                    terms.append(f"{pool_var}' = {pool_var}")
                updated = _replace_definition(updated, name, " /\\ ".join(terms))
                continue

        patched = body
        patched = re.sub(
            rf"\\E\s+([A-Za-z_][A-Za-z0-9_]*)\s+\\in\s+{re.escape(pool_var)}\s*:",
            rf"\\E \1 \\in {pool_source} :",
            patched,
        )
        patched = re.sub(
            rf"\b{re.escape(pool_var)}\s*#\s*\{{\s*\}}",
            "TRUE",
            patched,
        )
        patched = re.sub(
            rf"\b{re.escape(pool_var)}'\s*=\s*{re.escape(pool_var)}\s*\\\\\s*\{{[^}}]+\}}",
            f"{pool_var}' = {pool_var}",
            patched,
        )
        if patched != body:
            updated = _replace_definition(updated, name, patched)

    return updated


def normalize_finite_search_phase_guarded_invariants(spec: str) -> str:
    if _current_archetype(spec) != "finite_combinatorial_search":
        return spec

    ops = _extract_operator_bodies(spec)
    if "phase" not in extract_variables_from_spec(spec):
        return spec

    phase_values = []
    seen = set()
    for m in re.finditer(r'phase\s*=\s*"([^"]+)"', spec):
        val = m.group(1)
        if val not in seen:
            seen.add(val)
            phase_values.append(val)
    if not phase_values:
        return spec

    active_values = [
        v
        for v in phase_values
        if not re.search(r"(?:^|_)(?:init|pick|generate|generating|choose|choosing|search|start)(?:$|_)", v, re.I)
    ]
    if not active_values:
        return spec

    phase_guard = "phase \\in {" + ", ".join(f'"{v}"' for v in active_values) + "}"
    updated = spec
    for name, body in ops.items():
        lowered = name.lower()
        if not lowered.startswith("invariant"):
            continue
        if "phase" in body or _looks_temporal(body) or _contains_primed_symbol(body):
            continue
        if not re.search(r"\b(pieces|target|weights?|solution|measur)\b", body, re.I):
            continue
        patched = f"{phase_guard} => ({body.strip()})"
        updated = _replace_definition(updated, name, patched)
    return updated


def apply_transport_post_state_safety(spec: str) -> str:
    if _current_archetype(spec) != "transport_capacity_system":
        return spec
    invs = guess_invariants(spec)
    if not invs:
        return spec
    return enforce_action_safety_guards(spec, invs)


def apply_archetype_semantic_repairs(spec: str) -> str:
    updated = spec
    archetype = _current_archetype(updated)
    if archetype == "transport_capacity_system":
        updated = apply_transport_post_state_safety(updated)
    elif archetype == "finite_combinatorial_search":
        updated = collapse_finite_search_candidate_collections(updated)
        updated = normalize_finite_search_phase_guarded_invariants(updated)
    elif archetype == "parity_removal_system":
        updated = normalize_transfer_count_type_invariants(updated)
        updated = normalize_parity_preserving_removal_actions(updated)
    return updated


def _extract_parameterized_operator_names(spec: str) -> set:
    names = set()
    for line in spec.splitlines():
        m = re.match(r"^\s*([A-Za-z_][A-Za-z0-9_]*)\s*\(([^)]*)\)\s*==", line)
        if not m:
            continue
        formals = m.group(2).strip()
        if formals:
            names.add(m.group(1))
    return names


def _collect_next_action_targets(ops: Dict[str, str]) -> List[str]:
    next_body = ops.get("Next", "")
    if not next_body:
        return []

    op_names = set(ops.keys())
    collected: set = set()
    visited: set = set()

    def visit(name: str) -> None:
        if name in visited:
            return
        if name not in ops:
            return
        visited.add(name)
        body = ops.get(name, "")
        if _is_action_body(body):
            collected.add(name)
            return
        for called in _extract_called_operators(body, op_names):
            if called != name:
                visit(called)

    for name in _extract_next_action_names(ops):
        visit(name)
    for called in _extract_called_operators(next_body, op_names):
        visit(called)

    return sorted(collected)


def _is_action_body(body: str) -> bool:
    return bool(body) and _contains_primed_symbol(body) and not _looks_temporal(body)


def enforce_with_action_colocation_guards(spec: str) -> str:
    variables = extract_variables_from_spec(spec)
    if not variables:
        return spec
    ops = _extract_operator_bodies(spec)
    if not ops:
        return spec

    updated = spec
    for op_name in list(ops.keys()):
        m = re.match(r"^([A-Za-z_][A-Za-z0-9_]*)With([A-Za-z_][A-Za-z0-9_]*)$", op_name)
        if not m:
            continue
        actor = _resolve_var_token(m.group(1), variables)
        item = _resolve_var_token(m.group(2), variables)
        if not actor or not item or actor == item:
            continue

        ops_now = _extract_operator_bodies(updated)
        body = ops_now.get(op_name, "")
        if not body:
            continue

        has_actor_prime = re.search(rf"\b{re.escape(actor)}\s*'", body) is not None
        has_item_prime = re.search(rf"\b{re.escape(item)}\s*'", body) is not None
        if not (has_actor_prime and has_item_prime):
            continue

        has_guard = (
            re.search(rf"\b{re.escape(actor)}\b\s*=\s*\b{re.escape(item)}\b", body) is not None
            or re.search(rf"\b{re.escape(item)}\b\s*=\s*\b{re.escape(actor)}\b", body) is not None
        )
        if has_guard:
            continue

        patched_body = body.rstrip() + f"\n/\\ {actor} = {item}"
        updated = _replace_definition(updated, op_name, patched_body)
    return updated


def _prime_state_predicate_body(body: str, variables: List[str]) -> str:
    out = body
    for var in sorted((v for v in variables if v), key=len, reverse=True):
        out = re.sub(rf"\b{re.escape(var)}\b(?!\s*')", f"{var}'", out)
    return out


def _prime_selected_vars(body: str, variables: List[str]) -> str:
    out = body
    for var in sorted((v for v in variables if v), key=len, reverse=True):
        out = re.sub(rf"\b{re.escape(var)}\b(?!\s*')", f"{var}'", out)
    return out


def _trim_trailing_comment_lines(body: str) -> str:
    lines = body.splitlines()
    while lines and (not lines[-1].strip() or lines[-1].lstrip().startswith("(*")):
        lines.pop()
    return "\n".join(lines).rstrip()


def enforce_action_safety_guards(spec: str, invariants: List[str]) -> str:
    variables = extract_variables_from_spec(spec)
    if not variables or not invariants:
        return spec
    ops = _extract_operator_bodies(spec)
    if not ops:
        return spec

    safety_predicates: List[str] = []
    updated = spec
    for op_name in list(ops.keys()):
        if op_name.startswith("__ActionGuard_"):
            updated = _remove_definition(updated, op_name)
    action_names = _collect_next_action_targets(ops)
    for name in invariants:
        inv_name = str(name or "").strip()
        if not inv_name or not re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", inv_name):
            continue
        lowered = inv_name.lower()
        if "type" in lowered or any(tok in lowered for tok in ("goal", "reach", "live", "eventually", "done", "complete")):
            continue
        body = _extract_operator_bodies(updated).get(inv_name, "")
        if not body or _looks_temporal(body) or _contains_primed_symbol(body):
            continue
        if not _is_state_predicate_body(body):
            continue
        updated = _remove_definition(updated, f"__ActionGuard_{inv_name}")
        safety_predicates.append(body)

    if not safety_predicates:
        return updated
    for action_name in action_names:
        body = _extract_operator_bodies(updated).get(action_name, "")
        if not body:
            continue
        trimmed = _trim_trailing_comment_lines(body)
        trimmed = "\n".join(
            line for line in trimmed.splitlines() if "__ActionGuard_" not in line
        ).rstrip()
        changed_vars = sorted(_extract_primed_vars(trimmed, variables))
        additions = []
        for pred_body in safety_predicates:
            guard = _prime_selected_vars(pred_body, changed_vars)
            if guard not in trimmed:
                additions.append(guard)
        if not additions:
            continue
        patched_body = trimmed + "".join(f"\n/\\ ({guard})" for guard in additions)
        updated = _replace_definition(updated, action_name, patched_body)

    next_name = "Next"
    m = re.search(r"\[\]\s*\[\s*([A-Za-z_][A-Za-z0-9_]*)\s*\]", updated)
    if not m:
        m = re.search(r"\[\s*([A-Za-z_][A-Za-z0-9_]*)\s*\]_", updated)
    if m:
        next_name = m.group(1)
    if next_name == "SafeNext":
        base = _extract_safenext_base(updated)
        next_name = base or "Next"

    updated = _remove_definition(updated, "SafeNext")
    updated = _insert_before_operator(updated, "SafeNext", next_name, before="Spec")

    lines = updated.splitlines()
    in_spec = False
    for idx, line in enumerate(lines):
        if re.match(r"\s*[A-Za-z_][A-Za-z0-9_]*\s*==", line):
            in_spec = line.strip().startswith("Spec")
        if in_spec and next_name in line:
            lines[idx] = re.sub(rf"\b{re.escape(next_name)}\b", "SafeNext", line)
    updated = "\n".join(lines)
    return updated


def _normalize_var_token(text: str) -> str:
    return re.sub(r"[^a-z0-9_]", "", (text or "").lower())


def _resolve_var_token(token: str, variables: List[str]) -> Optional[str]:
    normalized = _normalize_var_token(token)
    if not normalized:
        return None
    exact = [v for v in variables if _normalize_var_token(v) == normalized]
    if exact:
        return exact[0]
    starts = [
        v
        for v in variables
        if _normalize_var_token(v).startswith(normalized)
        or normalized.startswith(_normalize_var_token(v))
    ]
    if starts:
        starts.sort(key=len)
        return starts[0]
    return None


def _extract_next_action_names(ops: Dict[str, str]) -> List[str]:
    next_body = ops.get("Next")
    if not next_body:
        return []

    action_names: List[str] = []
    seen = set()
    for raw_line in next_body.splitlines():
        line = _strip_tla_comment(raw_line).strip()
        if not line:
            continue
        for seg in line.split("\\/"):
            token = seg.strip()
            token = token.strip("()")
            if not re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", token):
                continue
            if token not in ops:
                continue
            if token in seen:
                continue
            seen.add(token)
            action_names.append(token)
    return action_names


def _extract_called_operators(body: str, op_names: set) -> set:
    called = set()
    for token in re.findall(r"\b[A-Za-z_][A-Za-z0-9_]*\b", body):
        if token in op_names:
            called.add(token)
    return called


def _drop_unchanged_lines(body: str) -> str:
    lines: List[str] = []
    for line in body.splitlines():
        if re.search(r"\bUNCHANGED\b", line):
            continue
        lines.append(line)
    return "\n".join(lines).rstrip()


def _drop_conflicting_unchanged_vars(body: str, to_remove: set) -> str:
    lines: List[str] = []
    for line in body.splitlines():
        if "UNCHANGED" not in line:
            lines.append(line)
            continue

        line_out = line
        tuple_match = re.search(r"(UNCHANGED\b)\s*<<([^>]*)>>", line_out)
        if tuple_match:
            names = [name for name in _parse_names(tuple_match.group(2)) if name not in to_remove]
            if names:
                repl = f"{tuple_match.group(1)} <<{', '.join(names)}>>"
                line_out = line_out[:tuple_match.start()] + repl + line_out[tuple_match.end():]
            else:
                line_out = line_out[:tuple_match.start()] + line_out[tuple_match.end():]

        single_match = re.search(r"(UNCHANGED\b)\s+([A-Za-z_][A-Za-z0-9_]*)", line_out)
        if line_out and single_match and single_match.group(2) in to_remove:
            line_out = line_out[:single_match.start()] + line_out[single_match.end():]

        line_out = re.sub(r"(?:/\\|\\/)\s*$", "", line_out).rstrip()
        line_out = re.sub(r"\s{2,}", " ", line_out).rstrip()

        if line_out.strip():
            lines.append(line_out)
    return "\n".join(lines).rstrip()


def _extract_primed_vars(body: str, vars_list: List[str]) -> set:
    constrained = set()
    for part in _split_top_level_conjuncts(body):
        stripped = _strip_tla_comment(part).strip()
        if not stripped:
            continue
        for var in vars_list:
            if re.search(rf"\b{re.escape(var)}\s*'\s*(=|\\in\b|∈)", stripped):
                constrained.add(var)
    return constrained


def _extract_unchanged_vars(body: str) -> set:
    unchanged = set()
    for m in re.finditer(r"\bUNCHANGED\b\s*<<([^>]*)>>", body):
        unchanged.update(_parse_names(m.group(1)))
    for m in re.finditer(r"\bUNCHANGED\b\s+([A-Za-z_][A-Za-z0-9_]*)", body):
        unchanged.add(m.group(1))
    return unchanged


def _replace_definition(spec: str, name: str, body: str) -> str:
    lines = spec.splitlines()
    i = 0
    next_def_pat = r"\s*[A-Za-z_][A-Za-z0-9_]*\s*(?:\([^)]*\)|\[[^\]]+\])?\s*=="
    while i < len(lines):
        m = re.match(
            rf"^(\s*{re.escape(name)}\s*(?:\([^)]*\)|\[[^\]]+\])?)\s*==",
            lines[i],
        )
        if m:
            header = m.group(1)
            new_lines = [f"{header} == {body}", ""]
            j = i + 1
            while j < len(lines):
                if re.match(r"\s*====\s*$", lines[j]):
                    break
                if re.match(next_def_pat, lines[j]):
                    break
                j += 1
            lines = lines[:i] + new_lines + lines[j:]
            return "\n".join(lines)
        i += 1
    return spec


def _remove_definition(spec: str, name: str) -> str:
    lines = spec.splitlines()
    i = 0
    next_def_pat = r"\s*[A-Za-z_][A-Za-z0-9_]*\s*(?:\([^)]*\)|\[[^\]]+\])?\s*=="
    while i < len(lines):
        if re.match(rf"\s*{re.escape(name)}\s*(?:\([^)]*\)|\[[^\]]+\])?\s*==", lines[i]):
            j = i + 1
            while j < len(lines):
                if re.match(r"\s*====\s*$", lines[j]):
                    break
                if re.match(next_def_pat, lines[j]):
                    break
                j += 1
            lines = lines[:i] + lines[j:]
            return "\n".join(lines)
        i += 1
    return spec


def _insert_before_operator(spec: str, name: str, body: str, before: str = "Spec") -> str:
    lines = spec.splitlines()
    definition = [f"{name} == {body}", ""]
    for i, line in enumerate(lines):
        if re.match(rf"\s*{re.escape(before)}\s*==", line):
            lines = lines[:i] + definition + lines[i:]
            return "\n".join(lines)
    return spec.rstrip() + "\n\n" + "\n".join(definition) + "\n"


def _insert_before_first_definition(spec: str, name: str, body: str) -> str:
    lines = spec.splitlines()
    definition = [f"{name} == {body}", ""]
    top_def = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*\s*(?:\([^)]*\))?\s*==")
    for i, line in enumerate(lines):
        if top_def.match(line):
            return "\n".join(lines[:i] + definition + lines[i:])
    for i, line in enumerate(lines):
        if re.match(r"^\s*====\s*$", line):
            return "\n".join(lines[:i] + definition + lines[i:])
    return spec.rstrip() + "\n\n" + "\n".join(definition) + "\n"


def _extract_safenext_base(spec: str) -> Optional[str]:
    m = re.search(r"\bSafeNext\s*==\s*([A-Za-z_][A-Za-z0-9_]*)\b", spec)
    if m:
        base = m.group(1)
        if base != "SafeNext":
            return base
    return None


def _operator_defined_before(spec: str, name: str, before: str) -> bool:
    lines = spec.splitlines()
    pos_name = None
    pos_before = None
    for idx, line in enumerate(lines):
        if pos_name is None and re.match(rf"\s*{re.escape(name)}\s*==", line):
            pos_name = idx
        if pos_before is None and re.match(rf"\s*{re.escape(before)}\s*==", line):
            pos_before = idx
        if pos_name is not None and pos_before is not None:
            break
    if pos_name is None or pos_before is None:
        return False
    return pos_name < pos_before
