import json
import os
from collections import Counter, deque
from dataclasses import dataclass
from typing import Any, Deque, Dict, List, Optional

from tools.file_io import ensure_dir, write_json
from tools.utils import utc_now


@dataclass
class MemoryConfig:
    memory_dir: str
    short_window: int = 6
    episodic_tail: int = 80


class MemoryManager:
    """
    Hybrid memory manager for agent runs:
    - short-term memory: recent rounds in current case
    - episodic memory: per-case historical episodes (jsonl)
    - long-term memory: global aggregate stats
    - semantic memory: reusable rule frequencies from recurring issue IDs
    """

    def __init__(self, config: MemoryConfig):
        self.config = config
        ensure_dir(self.config.memory_dir)
        self.long_term_path = os.path.join(self.config.memory_dir, "long_term_memory.json")
        self.semantic_path = os.path.join(self.config.memory_dir, "semantic_memory.json")
        self.episodic_path = os.path.join(self.config.memory_dir, "episodic_memory.jsonl")
        self._short_term: Dict[str, Deque[Dict[str, Any]]] = {}

        self.long_term = self._load_json(
            self.long_term_path,
            {
                "totals": {"cases": 0, "success": 0, "failure": 0},
                "error_stats": {},
                "repair_strategy_stats": {},
                "updated_at": utc_now(),
            },
        )
        self.semantic = self._load_json(
            self.semantic_path,
            {
                "rules": {},
                "updated_at": utc_now(),
            },
        )
        self._case_meta: Dict[str, Dict[str, Any]] = {}

    @staticmethod
    def _load_json(path: str, default: Dict[str, Any]) -> Dict[str, Any]:
        if not os.path.exists(path):
            return dict(default)
        try:
            data = json.load(open(path, "r", encoding="utf-8"))
            if isinstance(data, dict):
                return data
        except Exception:
            pass
        return dict(default)

    @staticmethod
    def _tail_jsonl(path: str, limit: int) -> List[Dict[str, Any]]:
        if limit <= 0 or not os.path.exists(path):
            return []
        lines = deque(maxlen=limit)
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                lines.append(line)
        out: List[Dict[str, Any]] = []
        for line in lines:
            try:
                row = json.loads(line)
            except Exception:
                continue
            if isinstance(row, dict):
                out.append(row)
        return out

    @staticmethod
    def _rule_text_from_issue(issue_id: str) -> str:
        mapping = {
            "scripted_witness_policy": "Do not replace Next with fixed witness policy operators.",
            "scripted_step_action_policy": "Avoid step-indexed action scripts that prove only one trace.",
            "weak_safety_invariant_shape": "Encode safety as explicit bad-state exclusions, not weak disjunctions.",
            "tiny_state_space_with_liveness": "Avoid over-constraining the model to a tiny state space.",
            "trivial_reachability_via_initial_goal": "Avoid vacuous reachability where goal already holds in Init.",
            "vacuous_goal_in_init": "Do not reference the goal directly in Init; keep initial states non-goal for progress tasks.",
            "shallow_state_graph_with_liveness": "Ensure non-goal states have progress transitions.",
            "invariant_used_as_transition_guard": "Keep Next/actions pure; do not use invariants as transition guards.",
            "missing_explicit_goal_operator": "Expose a clear Goal operator for reachability or termination checks.",
            "missing_progress_structure": "Add a phase/rank/progress measure or fairness only when the NL semantics require progress reasoning.",
            "invalid_reachability_target": "Reachability checks must target nullary state predicates, not Init/Spec/helpers or temporal formulas.",
            "missing_reachability_goal_predicate": "When reachability semantics is used, keep at least one explicit goal predicate such as Goal or AllDone.",
            "duplicate_constant_assignment": "Keep symbolic constants distinct in cfg assignments.",
            "with_action_missing_colocation_guard": "Carry actions must require actor and carried item co-location.",
            "undefined_identifier_reference": "Every referenced identifier must be declared or defined.",
        }
        if issue_id in mapping:
            return mapping[issue_id]
        return f"Review recurring issue: {issue_id}"

    def start_case(self, case_id: str, project: str, nl: str, model_meta: Optional[Dict[str, Any]] = None) -> None:
        self._short_term[case_id] = deque(maxlen=max(1, self.config.short_window))
        self._case_meta[case_id] = {
            "project": project,
            "nl_summary": (nl or "").strip()[:400],
            "model_meta": model_meta or {},
            "started_at": utc_now(),
        }

    def record_round(
        self,
        case_id: str,
        round_idx: int,
        error_type: Optional[str],
        repair_strategy: Optional[str],
        diagnostics: Optional[List[str]] = None,
        quality_issues: Optional[List[Dict[str, str]]] = None,
        semantic_check: Optional[Dict[str, Any]] = None,
    ) -> None:
        if case_id not in self._short_term:
            self._short_term[case_id] = deque(maxlen=max(1, self.config.short_window))
        diag = [str(x) for x in (diagnostics or []) if str(x).strip()]
        issue_ids = []
        for item in quality_issues or []:
            issue_id = str(item.get("id") or "").strip()
            if issue_id:
                issue_ids.append(issue_id)
        record = {
            "round": round_idx,
            "error_type": error_type,
            "repair_strategy": repair_strategy,
            "diagnostics": diag[:6],
            "quality_issue_ids": issue_ids[:12],
            "semantic_match": None if not isinstance(semantic_check, dict) else semantic_check.get("is_match"),
            "ts": utc_now(),
        }
        self._short_term[case_id].append(record)

    def build_prompt_context(self, case_id: str) -> Dict[str, Any]:
        short_term = list(self._short_term.get(case_id, []))

        episodic_rows = self._tail_jsonl(self.episodic_path, self.config.episodic_tail)
        case_meta = self._case_meta.get(case_id, {})
        project = str(case_meta.get("project") or "")
        if project:
            episodic_rows = [row for row in episodic_rows if str(row.get("project") or "") == project][-6:]
        else:
            episodic_rows = episodic_rows[-6:]
        episodic_brief = [
            {
                "case_id": row.get("case_id"),
                "success": row.get("success"),
                "final_error": row.get("final_error"),
                "round_count": row.get("round_count"),
                "key_issue_ids": row.get("key_issue_ids") or [],
            }
            for row in episodic_rows
        ]

        error_stats = self.long_term.get("error_stats") or {}
        top_errors = sorted(
            (
                {"error_type": k, "count": int(v.get("count", 0))}
                for k, v in error_stats.items()
                if isinstance(v, dict)
            ),
            key=lambda x: x["count"],
            reverse=True,
        )[:8]

        semantic_rules = self.semantic.get("rules") or {}
        top_rules = sorted(
            (
                {
                    "issue_id": key,
                    "hint": val.get("hint"),
                    "hits": int(val.get("hits", 0)),
                    "success_hits": int(val.get("success_hits", 0)),
                }
                for key, val in semantic_rules.items()
                if isinstance(val, dict)
            ),
            key=lambda x: x["hits"],
            reverse=True,
        )[:12]

        return {
            "short_term_memory": short_term,
            "episodic_memory": episodic_brief,
            "long_term_memory": {
                "totals": self.long_term.get("totals") or {},
                "top_errors": top_errors,
            },
            "semantic_memory": top_rules,
        }

    def finalize_case(
        self,
        case_id: str,
        success: bool,
        final_error: Optional[str],
        iteration_log: Optional[List[Dict[str, Any]]] = None,
    ) -> None:
        meta = self._case_meta.get(case_id, {})
        model_meta = meta.get("model_meta") if isinstance(meta.get("model_meta"), dict) else {}
        rounds = iteration_log or []

        issue_ids: List[str] = []
        repair_counter = Counter()
        for row in rounds:
            repair = str(row.get("repair_strategy") or "").strip()
            if repair:
                repair_counter[repair] += 1
            for issue in row.get("quality_issues") or []:
                issue_id = str(issue.get("id") or "").strip()
                if issue_id:
                    issue_ids.append(issue_id)

        # episodic memory append
        episode = {
            "case_id": case_id,
            "project": meta.get("project"),
            "nl_summary": meta.get("nl_summary"),
            "started_at": meta.get("started_at"),
            "ended_at": utc_now(),
            "success": bool(success),
            "final_error": final_error,
            "round_count": len(rounds),
            "key_issue_ids": sorted(set(issue_ids))[:20],
            "model_initial": model_meta.get("model_initial"),
            "model_repair": model_meta.get("model_repair"),
            "round_digest": list(self._short_term.get(case_id, [])),
        }
        ensure_dir(os.path.dirname(self.episodic_path))
        with open(self.episodic_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(episode, ensure_ascii=True) + "\n")

        # long-term memory update
        totals = self.long_term.setdefault("totals", {})
        totals["cases"] = int(totals.get("cases", 0)) + 1
        if success:
            totals["success"] = int(totals.get("success", 0)) + 1
        else:
            totals["failure"] = int(totals.get("failure", 0)) + 1

        if final_error:
            stats = self.long_term.setdefault("error_stats", {})
            entry = stats.setdefault(final_error, {"count": 0})
            entry["count"] = int(entry.get("count", 0)) + 1

        strategy_stats = self.long_term.setdefault("repair_strategy_stats", {})
        for strategy, cnt in repair_counter.items():
            entry = strategy_stats.setdefault(strategy, {"count": 0, "success": 0})
            entry["count"] = int(entry.get("count", 0)) + int(cnt)
            if success:
                entry["success"] = int(entry.get("success", 0)) + int(cnt)
        self.long_term["updated_at"] = utc_now()

        # semantic memory update
        rules = self.semantic.setdefault("rules", {})
        for issue_id in sorted(set(issue_ids)):
            entry = rules.setdefault(
                issue_id,
                {
                    "hint": self._rule_text_from_issue(issue_id),
                    "hits": 0,
                    "success_hits": 0,
                    "last_seen": None,
                },
            )
            entry["hits"] = int(entry.get("hits", 0)) + 1
            if success:
                entry["success_hits"] = int(entry.get("success_hits", 0)) + 1
            entry["last_seen"] = utc_now()
        self.semantic["updated_at"] = utc_now()

        write_json(self.long_term_path, self.long_term)
        write_json(self.semantic_path, self.semantic)
