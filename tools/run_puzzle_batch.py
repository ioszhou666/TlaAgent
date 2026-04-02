#!/usr/bin/env python3
"""
Sequential batch runner for puzzle markdown files.

Behavior:
- Runs one puzzle at a time.
- Each puzzle run is a full agent run with its own max-round budget (default 5).
- Starts the next puzzle only after the current one exits.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import signal
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Set, Tuple
import urllib.request
import urllib.error


def slugify(name: str) -> str:
    value = re.sub(r"[^a-zA-Z0-9]+", "", name).lower()
    return value or "case"


def list_known_run_dirs(base_log_dir: Path) -> Set[str]:
    """Return absolute run dirs under YYYYMMDD/{success|failure}/* and active top-level runs."""
    found: Set[str] = set()
    if not base_log_dir.exists():
        return found

    for day_dir in base_log_dir.iterdir():
        if not day_dir.is_dir() or not re.fullmatch(r"\d{8}", day_dir.name):
            continue
        for run_dir in day_dir.iterdir():
            if run_dir.is_dir() and re.fullmatch(r"\d{6}_.+", run_dir.name):
                found.add(str(run_dir.resolve()))
        for bucket in ("success", "failure"):
            bucket_dir = day_dir / bucket
            if not bucket_dir.is_dir():
                continue
            for run_dir in bucket_dir.iterdir():
                if run_dir.is_dir():
                    found.add(str(run_dir.resolve()))
    return found


def list_successful_projects(base_log_dir: Path) -> Dict[str, Path]:
    """
    Return latest successful run dir by project slug.
    """
    found: Dict[str, Tuple[float, Path]] = {}
    if not base_log_dir.exists():
        return {}

    for day_dir in base_log_dir.iterdir():
        if not day_dir.is_dir() or not re.fullmatch(r"\d{8}", day_dir.name):
            continue
        bucket_dir = day_dir / "success"
        if not bucket_dir.is_dir():
            continue
        for run_dir in bucket_dir.iterdir():
            if not run_dir.is_dir():
                continue
            project = ""
            meta_path = run_dir / "00_meta.json"
            if meta_path.exists():
                try:
                    meta = json.loads(meta_path.read_text(encoding="utf-8"))
                    if isinstance(meta, dict):
                        project = slugify(str(meta.get("project") or ""))
                except Exception:
                    project = ""
            if not project:
                project = slugify(run_dir.name)
            if not project:
                continue
            mtime = run_dir.stat().st_mtime
            current = found.get(project)
            if current is None or mtime >= current[0]:
                found[project] = (mtime, run_dir.resolve())
    return {k: v for k, (_, v) in found.items()}


def compute_case_timeout_seconds(args: argparse.Namespace) -> int:
    if getattr(args, "case_timeout", None) is not None:
        return int(args.case_timeout)
    llm_timeout = args.llm_timeout if args.llm_timeout is not None else 60
    rounds = max(1, int(args.max_rounds))
    return max(600, rounds * max(60, int(llm_timeout)) * 6)


def run_case_command(cmd: List[str], cwd: str, timeout_seconds: int) -> Dict[str, object]:
    proc = subprocess.Popen(
        cmd,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        cwd=cwd,
        start_new_session=True,
    )
    try:
        stdout, stderr = proc.communicate(timeout=timeout_seconds)
        return {
            "returncode": proc.returncode,
            "stdout": stdout,
            "stderr": stderr,
            "timed_out": False,
        }
    except subprocess.TimeoutExpired as exc:
        stdout = exc.stdout or ""
        stderr = exc.stderr or ""
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            tail_out, tail_err = proc.communicate(timeout=5)
            stdout += tail_out or ""
            stderr += tail_err or ""
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            tail_out, tail_err = proc.communicate()
            stdout += tail_out or ""
            stderr += tail_err or ""
        return {
            "returncode": None,
            "stdout": stdout,
            "stderr": stderr,
            "timed_out": True,
        }


def read_verification_summary(run_dir: Optional[Path]) -> Dict[str, object]:
    if run_dir is None:
        return {"success": None, "error_type": "run_dir_not_found", "rounds": None}

    report_path = run_dir / "final_report.json"
    if not report_path.exists():
        return {"success": None, "error_type": "final_report_missing", "rounds": None}

    try:
        data = json.loads(report_path.read_text(encoding="utf-8"))
        summary = data.get("verification_summary", {}) if isinstance(data, dict) else {}
        return {
            "success": summary.get("success"),
            "error_type": summary.get("error_type"),
            "rounds": summary.get("rounds"),
        }
    except Exception as exc:  # pragma: no cover - defensive
        return {
            "success": None,
            "error_type": f"final_report_parse_error: {exc}",
            "rounds": None,
        }


def _read_json_file(path: Path) -> Dict[str, object]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _count_json_array(path: Path) -> int:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, list):
            return len(data)
        return 0
    except Exception:
        return 0


def read_model_test_record(run_dir: Optional[Path]) -> Dict[str, object]:
    if run_dir is None or not run_dir.exists():
        return {}

    meta = _read_json_file(run_dir / "00_meta.json")
    report = _read_json_file(run_dir / "final_report.json")
    semantic_alignment = report.get("semantic_alignment") if isinstance(report, dict) else None
    if not isinstance(semantic_alignment, dict):
        semantic_alignment = {}

    mismatch_ids: List[str] = []
    mismatches = semantic_alignment.get("mismatches")
    if isinstance(mismatches, list):
        for item in mismatches:
            if isinstance(item, dict):
                mid = str(item.get("id") or "").strip()
                if mid:
                    mismatch_ids.append(mid)

    return {
        "model": meta.get("model"),
        "model_initial": meta.get("model_initial"),
        "model_repair": meta.get("model_repair"),
        "base_url": meta.get("base_url"),
        "started_at": meta.get("started_at"),
        "ended_at": meta.get("ended_at"),
        "llm_prompt_count": _count_json_array(run_dir / "01_llm_prompt.json"),
        "llm_reply_count": _count_json_array(run_dir / "02_llm_reply.json"),
        "semantic_match": semantic_alignment.get("is_match"),
        "semantic_confidence": semantic_alignment.get("confidence"),
        "semantic_mismatch_ids": mismatch_ids,
        "semantic_source": semantic_alignment.get("source"),
    }


def push_payload(
    endpoint: str,
    payload: Dict[str, object],
    timeout: int = 20,
    token: Optional[str] = None,
) -> Dict[str, object]:
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(endpoint, data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            resp_body = resp.read().decode("utf-8", errors="replace")
            return {"ok": True, "status": getattr(resp, "status", 200), "body": resp_body[:2000]}
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace") if exc.fp else ""
        return {"ok": False, "status": exc.code, "error": detail[:2000]}
    except Exception as exc:
        return {"ok": False, "status": None, "error": str(exc)}


def append_if_set(cmd: List[str], flag: str, value: Optional[object]) -> None:
    if value is None:
        return
    text = str(value).strip()
    if text:
        cmd.extend([flag, text])


def iter_puzzles(puzzles_dir: Path, only: Optional[Iterable[str]]) -> List[Path]:
    files = sorted(puzzles_dir.glob("*.md"))
    if not only:
        return files
    wanted = {slugify(item) for item in only}
    return [p for p in files if slugify(p.stem) in wanted]


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run all puzzle files sequentially.")
    parser.add_argument("--puzzles-dir", default="data/puzzles", help="Directory with *.md puzzle files.")
    parser.add_argument("--outdir", default="log", help="Base log directory passed to agent --outdir.")
    parser.add_argument("--max-rounds", type=int, default=5, help="Per-puzzle max rounds (agent clamps to <=5).")
    parser.add_argument("--tla2tools-jar", default="tools/tla2tools.jar", help="Path to tla2tools.jar.")
    parser.add_argument("--const-range", default=None, help="Optional --const-range override for agent.")
    parser.add_argument("--const", action="append", default=[], help="Optional repeated constant override, e.g. N=3")
    parser.add_argument(
        "--only",
        nargs="*",
        default=None,
        help="Optional subset by puzzle stem (case-insensitive, punctuation ignored).",
    )

    parser.add_argument("--llm-mode", choices=["api", "mock"], default=None)
    parser.add_argument("--llm-base-url", default=None)
    parser.add_argument("--llm-api-key", default=None)
    parser.add_argument("--llm-model", default=None)
    parser.add_argument("--llm-model-initial", default=None)
    parser.add_argument("--llm-model-repair", default=None)
    parser.add_argument("--llm-temperature", type=float, default=None)
    parser.add_argument("--llm-max-tokens", type=int, default=None)
    parser.add_argument("--llm-timeout", type=int, default=None)
    parser.add_argument(
        "--case-timeout",
        type=int,
        default=None,
        help="Per-puzzle subprocess timeout in seconds. Default: derived from max-rounds and llm-timeout.",
    )

    parser.add_argument("--deadlock", dest="deadlock", action="store_true")
    parser.add_argument("--no-deadlock", dest="deadlock", action="store_false")
    parser.set_defaults(deadlock=True)
    parser.add_argument("--check-properties", dest="check_properties", action="store_true")
    parser.add_argument("--no-check-properties", dest="check_properties", action="store_false")
    parser.set_defaults(check_properties=True)
    parser.add_argument(
        "--liveness-semantics",
        choices=["universal", "reachability"],
        default=None,
        help="Optional pass-through to agent.",
    )
    parser.add_argument("--multi-agent", dest="multi_agent", action="store_true", help="Pass-through to agent.")
    parser.add_argument("--no-multi-agent", dest="multi_agent", action="store_false", help="Pass-through to agent.")
    parser.set_defaults(multi_agent=None)
    parser.add_argument("--enable-memory", dest="enable_memory", action="store_true", help="Pass-through to agent.")
    parser.add_argument("--no-memory", dest="enable_memory", action="store_false", help="Pass-through to agent.")
    parser.set_defaults(enable_memory=None)
    parser.add_argument("--critic-max-candidates", type=int, default=None, help="Pass-through to agent.")
    parser.add_argument("--spec-agent-parallelism", type=int, default=None, help="Pass-through to agent.")
    parser.add_argument(
        "--workflow-engine",
        choices=["legacy", "langgraph"],
        default=None,
        help="Optional pass-through to agent workflow backend.",
    )
    parser.add_argument(
        "--summary-file",
        default=None,
        help="Optional explicit summary output path. Default: <outdir>/<YYYYMMDD>/batch_<HHMMSS>_summary.json",
    )
    parser.add_argument(
        "--fail-on-case-failure",
        action="store_true",
        help="Exit non-zero if any puzzle verification fails.",
    )
    parser.add_argument(
        "--skip-existing-success",
        action="store_true",
        help="Skip puzzles that already have a successful run under the current outdir.",
    )
    parser.add_argument(
        "--light-verify-existing-success",
        action="store_true",
        help="For puzzles with an existing successful run, clamp per-case rounds to --light-verify-rounds.",
    )
    parser.add_argument(
        "--light-verify-rounds",
        type=int,
        default=1,
        help="Rounds used with --light-verify-existing-success. Must be >=1.",
    )
    parser.add_argument(
        "--push-endpoint",
        default=None,
        help="Optional HTTP endpoint to push batch payload JSON after completion.",
    )
    parser.add_argument(
        "--push-token",
        default=None,
        help="Optional bearer token used with --push-endpoint.",
    )
    parser.add_argument(
        "--push-timeout",
        type=int,
        default=20,
        help="HTTP timeout seconds for --push-endpoint.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    if args.case_timeout is not None and args.case_timeout <= 0:
        print("--case-timeout must be a positive integer", file=sys.stderr)
        return 2
    if args.light_verify_rounds <= 0:
        print("--light-verify-rounds must be a positive integer", file=sys.stderr)
        return 2
    root_dir = Path(__file__).resolve().parents[1]

    puzzles_dir = (root_dir / args.puzzles_dir).resolve()
    base_log_dir = (root_dir / args.outdir).resolve()
    base_log_dir.mkdir(parents=True, exist_ok=True)

    puzzles = iter_puzzles(puzzles_dir, args.only)
    if not puzzles:
        print(f"No puzzle files found in {puzzles_dir}", file=sys.stderr)
        return 2

    start = datetime.now()
    case_timeout_seconds = compute_case_timeout_seconds(args)
    print(f"Batch start: {start.isoformat(timespec='seconds')}")
    print(f"Puzzles: {len(puzzles)}")
    print("Execution mode: sequential (next starts only after current exits).")
    print(f"Per-case timeout: {case_timeout_seconds}s")

    summary: List[Dict[str, object]] = []
    existing_successes = list_successful_projects(base_log_dir)

    for idx, puzzle in enumerate(puzzles, start=1):
        testcase = slugify(puzzle.stem)
        nl = puzzle.read_text(encoding="utf-8")
        prior_success_run = existing_successes.get(testcase)

        if prior_success_run is not None and args.skip_existing_success:
            item = {
                "index": idx,
                "puzzle": puzzle.stem,
                "testcase": testcase,
                "exit_code": None,
                "run_dir": str(prior_success_run),
                "success": True,
                "error_type": None,
                "rounds": 0,
                "timed_out": False,
                "timeout_seconds": case_timeout_seconds,
                "skipped": True,
                "skip_reason": "existing_success",
                "prior_success_run": str(prior_success_run),
                "model_test_record": read_model_test_record(prior_success_run),
            }
            summary.append(item)
            print(f"[{idx}/{len(puzzles)}] {puzzle.stem}")
            print(f"  -> skipped existing success: {prior_success_run}")
            continue

        effective_max_rounds = args.max_rounds
        if prior_success_run is not None and args.light_verify_existing_success:
            effective_max_rounds = min(args.max_rounds, args.light_verify_rounds)

        before = list_known_run_dirs(base_log_dir)

        cmd = [
            sys.executable,
            "-m",
            "agent",
            "--nl",
            nl,
            "--outdir",
            str(base_log_dir),
            "--testcase-name",
            testcase,
            "--project",
            testcase,
            "--max-rounds",
            str(effective_max_rounds),
            "--tla2tools-jar",
            str((root_dir / args.tla2tools_jar).resolve()),
        ]

        if args.deadlock:
            cmd.append("--deadlock")
        else:
            cmd.append("--no-deadlock")
        if args.check_properties:
            cmd.append("--check-properties")
        else:
            cmd.append("--no-check-properties")

        append_if_set(cmd, "--const-range", args.const_range)
        for const_item in args.const:
            cmd.extend(["--const", const_item])

        append_if_set(cmd, "--llm-mode", args.llm_mode)
        append_if_set(cmd, "--llm-base-url", args.llm_base_url)
        append_if_set(cmd, "--llm-api-key", args.llm_api_key)
        append_if_set(cmd, "--llm-model", args.llm_model)
        append_if_set(cmd, "--llm-model-initial", args.llm_model_initial)
        append_if_set(cmd, "--llm-model-repair", args.llm_model_repair)
        append_if_set(cmd, "--llm-temperature", args.llm_temperature)
        append_if_set(cmd, "--llm-max-tokens", args.llm_max_tokens)
        append_if_set(cmd, "--llm-timeout", args.llm_timeout)
        append_if_set(cmd, "--liveness-semantics", args.liveness_semantics)
        append_if_set(cmd, "--workflow-engine", args.workflow_engine)
        if args.multi_agent is True:
            cmd.append("--multi-agent")
        elif args.multi_agent is False:
            cmd.append("--no-multi-agent")
        if args.enable_memory is True:
            cmd.append("--enable-memory")
        elif args.enable_memory is False:
            cmd.append("--no-memory")
        append_if_set(cmd, "--critic-max-candidates", args.critic_max_candidates)
        append_if_set(cmd, "--spec-agent-parallelism", args.spec_agent_parallelism)

        print(f"[{idx}/{len(puzzles)}] {puzzle.stem}")
        proc = run_case_command(cmd, cwd=str(root_dir), timeout_seconds=case_timeout_seconds)

        after = list_known_run_dirs(base_log_dir)
        created = sorted(after - before, key=os.path.getmtime)
        run_dir = Path(created[-1]) if created else None

        ver = read_verification_summary(run_dir)
        model_record = read_model_test_record(run_dir)
        error_type = ver.get("error_type")
        if proc["timed_out"] and error_type in {"run_dir_not_found", "final_report_missing", None}:
            error_type = "case_timeout"
        item = {
            "index": idx,
            "puzzle": puzzle.stem,
            "testcase": testcase,
            "exit_code": proc["returncode"],
            "run_dir": str(run_dir) if run_dir else None,
            "success": ver.get("success"),
            "error_type": error_type,
            "rounds": ver.get("rounds"),
            "timed_out": proc["timed_out"],
            "timeout_seconds": case_timeout_seconds,
            "requested_max_rounds": args.max_rounds,
            "effective_max_rounds": effective_max_rounds,
            "prior_success_run": str(prior_success_run) if prior_success_run else None,
            "model_test_record": model_record,
        }
        summary.append(item)

        if run_dir is not None:
            (run_dir / "99_batch_driver.log").write_text(
                "=== CMD ===\n"
                + " ".join(cmd[:3])
                + " ...\n"
                + f"=== TIMED OUT ===\n{proc['timed_out']}\n"
                + "=== STDOUT ===\n"
                + (proc["stdout"] or "")
                + "\n=== STDERR ===\n"
                + (proc["stderr"] or ""),
                encoding="utf-8",
            )

        print(
            f"  -> exit={proc['returncode']}, timeout={proc['timed_out']}, success={item['success']}, "
            f"error={item['error_type']}, rounds={item['rounds']}, run={item['run_dir']}"
        )

    ok = sum(1 for row in summary if row.get("success") is True)
    failed = len(summary) - ok

    end = datetime.now()
    day_dir = base_log_dir / end.strftime("%Y%m%d")
    day_dir.mkdir(parents=True, exist_ok=True)
    summary_path = Path(args.summary_file) if args.summary_file else (day_dir / f"batch_{end.strftime('%H%M%S')}_summary.json")
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    payload = {
        "started_at": start.isoformat(timespec="seconds"),
        "ended_at": end.isoformat(timespec="seconds"),
        "duration_seconds": int((end - start).total_seconds()),
        "config": {
            "max_rounds": args.max_rounds,
            "deadlock": args.deadlock,
            "check_properties": args.check_properties,
            "liveness_semantics": args.liveness_semantics,
            "llm_mode": args.llm_mode,
            "llm_model": args.llm_model,
            "llm_model_initial": args.llm_model_initial,
            "llm_model_repair": args.llm_model_repair,
            "llm_timeout": args.llm_timeout,
            "case_timeout": case_timeout_seconds,
            "llm_max_tokens": args.llm_max_tokens,
            "multi_agent": args.multi_agent,
            "critic_max_candidates": args.critic_max_candidates,
            "spec_agent_parallelism": args.spec_agent_parallelism,
        },
        "total": len(summary),
        "success": ok,
        "failure": failed,
        "summary_path": str(summary_path),
        "cases": summary,
    }
    payload_path = day_dir / f"batch_{end.strftime('%H%M%S')}_push_payload.json"
    payload_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    push_result: Optional[Dict[str, object]] = None
    if args.push_endpoint:
        push_result = push_payload(
            endpoint=args.push_endpoint,
            payload=payload,
            timeout=args.push_timeout,
            token=args.push_token,
        )

    print(
        "DONE "
        f"total={len(summary)} success={ok} fail={failed} "
        f"summary={summary_path} payload={payload_path}"
    )
    if push_result is not None:
        print(f"Push endpoint: {args.push_endpoint}")
        print("Push result: " + json.dumps(push_result, ensure_ascii=False))
    print(f"Duration: {end - start}")

    if args.fail_on_case_failure and failed > 0:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
