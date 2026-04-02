import re
from typing import Any, Dict, List, Optional


def _as_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return str(value)


def summarize_text(text: Any, max_lines: int = 40, max_chars: int = 4000) -> str:
    text_str = _as_text(text)
    lines = text_str.splitlines()
    if len(lines) > max_lines:
        lines = lines[:max_lines] + ["... (truncated)"]
    summary = "\n".join(lines)
    if len(summary) > max_chars:
        summary = summary[:max_chars] + "... (truncated)"
    return summary


def parse_tlc_output(stdout: Any, stderr: Any, exit_code: int) -> Dict[str, Any]:
    stdout_str = _as_text(stdout)
    stderr_str = _as_text(stderr)
    combined = (stdout_str or "") + "\n" + (stderr_str or "")

    error_type = detect_error_type(combined)
    success = False
    if error_type is None:
        if re.search(r"no error has been found", combined, re.I):
            success = True
        elif exit_code == 0:
            success = True

    trace = extract_trace(combined)
    violated_check = extract_violated_check(combined)
    trace_summary = summarize_trace_states(trace)
    delta_analysis = build_trace_delta(trace, violated_check=violated_check)
    summary = extract_stats(combined)

    return {
        "success": success,
        "error_type": error_type,
        "trace": trace,
        "trace_summary": trace_summary,
        "violated_check": violated_check,
        "delta_analysis": delta_analysis,
        "stats": summary,
    }


def detect_error_type(text: Any) -> Optional[str]:
    t = _as_text(text).lower()

    if "outofmemoryerror" in t or "out of memory" in t or "java heap" in t:
        return "State Space Explosion"
    if "too many states" in t or "state space" in t and "too large" in t:
        return "State Space Explosion"

    if "invariant" in t and "violat" in t:
        return "Invariant Violation"

    if "specified as unchanged" in t and "was changed" in t:
        return "Parse/Type Error"

    if "temporal properties were violated" in t or "temporal property was violated" in t:
        return "Temporal Property Violation"

    if "deadlock reached" in t or "deadlock" in t and "reached" in t:
        return "Deadlock"

    if re.search(r"parse error|parsing error|syntax error|semantic error|type error", t):
        return "Parse/Type Error"
    if "specified in the configuration file" in t and "is not defined in the specification" in t:
        return "Parse/Type Error"
    if "configfileexception" in t or ("configuration file" in t and "file not found" in t):
        return "Parse/Type Error"
    if re.search(r"error:.*parsing", t):
        return "Parse/Type Error"
    if re.search(r"identifier .* (undefined|not an operator)", t):
        return "Parse/Type Error"
    if "unknown operator:" in t:
        return "Parse/Type Error"
    if re.search(r"attempted to (?:check equality|compute the number of elements|apply|compare|evaluate)", t):
        return "Parse/Type Error"
    if "while working on the initial state" in t and "error:" in t:
        return "Parse/Type Error"

    if "tlc threw" in t or ("error:" in t and "tlc" in t):
        return "TLC Error"

    if "error:" in t:
        return "Unknown Error"

    return None


def extract_trace(text: Any) -> Optional[Dict[str, Any]]:
    lines = _as_text(text).splitlines()
    states: List[Dict[str, Any]] = []

    i = 0
    while i < len(lines):
        line = lines[i]
        m = re.match(r"\s*State\s+(\d+):\s*(.*)$", line)
        if not m:
            i += 1
            continue
        state_num = int(m.group(1))
        label = (m.group(2) or "").strip() or None
        i += 1
        state_lines: List[str] = []
        while i < len(lines):
            nxt = lines[i]
            if re.match(r"\s*State\s+\d+:", nxt):
                break
            if nxt.strip().startswith("Back to state"):
                break
            state_lines.append(nxt)
            i += 1
        parsed = _parse_state_lines(state_lines)
        states.append(
            {
                "state": state_num,
                "label": label,
                "vars": parsed.get("vars"),
                "raw": parsed.get("raw"),
            }
        )
    if not states:
        return None
    return {"states": states}


def extract_violated_check(text: Any) -> Optional[str]:
    text_str = _as_text(text)
    patterns = [
        r"(?:Invariant|The invariant)\s+([A-Za-z_][A-Za-z0-9_]*)\s+(?:is\s+)?violated",
        r"(?:Property|The property)\s+([A-Za-z_][A-Za-z0-9_]*)\s+(?:is\s+)?violated",
    ]
    for pattern in patterns:
        m = re.search(pattern, text_str, re.I)
        if m:
            return m.group(1)
    return None


def summarize_trace_states(trace: Optional[Dict[str, Any]], max_states: int = 3) -> Optional[List[Dict[str, Any]]]:
    if not isinstance(trace, dict):
        return None
    states = trace.get("states")
    if not isinstance(states, list):
        return None
    summary: List[Dict[str, Any]] = []
    for st in states[:max_states]:
        if not isinstance(st, dict):
            continue
        summary.append(
            {
                "state": st.get("state"),
                "label": st.get("label"),
                "vars": st.get("vars"),
            }
        )
    return summary or None


def _concrete_trace_states(trace: Optional[Dict[str, Any]]) -> List[Dict[str, Any]]:
    if not isinstance(trace, dict):
        return []
    states = trace.get("states")
    if not isinstance(states, list):
        return []
    concrete: List[Dict[str, Any]] = []
    for st in states:
        if not isinstance(st, dict):
            continue
        vars_map = st.get("vars")
        if isinstance(vars_map, dict) and vars_map:
            concrete.append(st)
    return concrete


def build_trace_delta(
    trace: Optional[Dict[str, Any]],
    violated_check: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    concrete_states = _concrete_trace_states(trace)
    if len(concrete_states) < 2:
        return None

    pre_state = concrete_states[-2]
    post_state = concrete_states[-1]
    pre_vars = pre_state.get("vars") if isinstance(pre_state.get("vars"), dict) else {}
    post_vars = post_state.get("vars") if isinstance(post_state.get("vars"), dict) else {}

    delta: List[Dict[str, str]] = []
    for name in sorted(set(pre_vars.keys()) | set(post_vars.keys())):
        before = str(pre_vars.get(name, ""))
        after = str(post_vars.get(name, ""))
        if before != after:
            delta.append({"var": name, "from": before, "to": after})

    action_hint = post_state.get("label") or pre_state.get("label")
    changed_vars = [item["var"] for item in delta]
    if delta:
        delta_text = ", ".join(f"{item['var']}: {item['from']} -> {item['to']}" for item in delta[:6])
    else:
        delta_text = "no concrete variable change detected"

    explanation = (
        "Violation is exposed on the transition into the last counterexample state. "
        f"Action hint: {action_hint or 'unknown action'}. Delta: {delta_text}."
    )
    if violated_check:
        explanation = (
            f"{violated_check} is violated after the transition into the last counterexample state. "
            f"Action hint: {action_hint or 'unknown action'}. Delta: {delta_text}."
        )

    return {
        "state_count": len(concrete_states),
        "violated_check": violated_check,
        "action_hint": action_hint,
        "changed_vars": changed_vars,
        "delta": delta,
        "pre_state": {
            "state": pre_state.get("state"),
            "label": pre_state.get("label"),
            "vars": pre_vars,
        },
        "post_state": {
            "state": post_state.get("state"),
            "label": post_state.get("label"),
            "vars": post_vars,
        },
        "explanation": explanation,
    }


def _parse_state_lines(lines: List[str]) -> Dict[str, Any]:
    vars_map: Dict[str, str] = {}
    raw_lines: List[str] = []
    current_var: Optional[str] = None
    current_val: List[str] = []

    def flush() -> None:
        nonlocal current_var, current_val
        if current_var is not None:
            vars_map[current_var] = " ".join([v.strip() for v in current_val]).strip()
        current_var = None
        current_val = []

    for line in lines:
        m = re.match(r"\s*(?:/\\\s*)?([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*)$", line)
        if m:
            flush()
            current_var = m.group(1)
            current_val = [m.group(2)]
        elif current_var is not None and (line.startswith(" ") or line.startswith("\t")):
            current_val.append(line.strip())
        else:
            if current_var is not None:
                flush()
            raw_lines.append(line)
    flush()

    if vars_map:
        return {"vars": vars_map, "raw": raw_lines}
    if raw_lines:
        return {"vars": {}, "raw": raw_lines}
    return {"vars": {}, "raw": []}


def extract_stats(text: Any) -> Dict[str, Any]:
    stats: Dict[str, Any] = {}
    for line in _as_text(text).splitlines():
        m = re.search(
            r"(\d+)\s+states generated,\s+(\d+)\s+distinct states found,\s+(\d+)\s+states left on queue",
            line,
            re.I,
        )
        if m:
            stats["states_generated"] = int(m.group(1))
            stats["distinct_states"] = int(m.group(2))
            stats["queue_size"] = int(m.group(3))
        m = re.search(r"States\s+generated:\s*(\d+)", line, re.I)
        if m:
            stats["states_generated"] = int(m.group(1))
        m = re.search(r"Distinct\s+states:\s*(\d+)", line, re.I)
        if m:
            stats["distinct_states"] = int(m.group(1))
        m = re.search(r"States\s+found:\s*(\d+)", line, re.I)
        if m:
            stats["states_found"] = int(m.group(1))
        m = re.search(r"Queue\s+size:\s*(\d+)", line, re.I)
        if m:
            stats["queue_size"] = int(m.group(1))
        m = re.search(r"Total\s+elapsed\s+time:\s*(.+)$", line, re.I)
        if m:
            stats["elapsed_time"] = m.group(1).strip()
        m = re.search(r"depth of the complete state graph search is\s*(\d+)", line, re.I)
        if m:
            stats["search_depth"] = int(m.group(1))
    return stats
