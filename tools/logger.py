import os
import re
import shutil
import json
from datetime import datetime
from typing import Any, Dict, Optional, List

from .file_io import append_json_array, ensure_dir, write_json, write_text
from .utils import slugify, utc_now


class RunLogger:
    def __init__(self, run_dir: str):
        self.run_dir = run_dir
        ensure_dir(self.run_dir)
        self.trace_dir = os.path.join(self.run_dir, "06_trace")
        ensure_dir(self.trace_dir)

    def path(self, name: str) -> str:
        return os.path.join(self.run_dir, name)

    def write_meta(self, meta: Dict[str, Any]) -> None:
        write_json(self.path("00_meta.json"), meta)

    def log_llm_prompt(self, record: Dict[str, Any]) -> None:
        append_json_array(self.path("01_llm_prompt.json"), record)

    def log_llm_reply(self, record: Dict[str, Any]) -> None:
        append_json_array(self.path("02_llm_reply.json"), record)

    def write_properties(self, properties: Any) -> None:
        write_json(self.path("02b_properties.json"), properties)

    def write_requirement_risks(self, risks: Any) -> None:
        write_json(self.path("02c_requirement_risks.json"), risks)

    def write_spec(self, spec: str) -> None:
        write_text(self.path("03_spec.tla"), spec)

    def write_source_spec(self, spec: str, language: str = "tla") -> None:
        write_text(self.path("03_source.tla"), spec)

    def write_tlc_output(self, stdout: str, stderr: str) -> None:
        combined = (stdout or "") + ("\n" if stdout and stderr else "") + (stderr or "")
        write_text(self.path("04_tlc_output.txt"), combined)

    def write_tlc_summary(self, summary: Dict[str, Any]) -> None:
        write_json(self.path("05_tlc_summary.json"), summary)

    def write_trace(self, trace: Any, name: str = "trace.json") -> Optional[str]:
        if trace is None:
            return None
        path = os.path.join(self.trace_dir, name)
        write_json(path, trace)
        return path


def create_run_dir(base_dir: str, project: str) -> str:
    ensure_dir(base_dir)
    day_dir = os.path.join(base_dir, datetime.now().strftime("%Y%m%d"))
    ensure_dir(day_dir)
    slug = slugify(project)
    time_part = datetime.now().strftime("%H%M%S")
    base_name = f"{time_part}_{slug}"
    run_dir = os.path.join(day_dir, base_name)
    suffix = 1
    while os.path.exists(run_dir):
        run_dir = os.path.join(day_dir, f"{base_name}_{suffix}")
        suffix += 1
    ensure_dir(run_dir)
    return run_dir


def relocate_legacy_root_run(base_dir: str) -> Optional[str]:
    """
    Legacy compatibility:
    Older code could write run artifacts directly into `base_dir` (for example `log/`)
    when --outdir was set to that path. This function moves those root-level run
    artifacts into the standard daily layout:
      base_dir/YYYYMMDD/{success|failure}/HHMMSS_<slug>
    """
    base_dir = os.path.abspath(base_dir)
    if not os.path.isdir(base_dir):
        return None

    legacy_files = {
        "00_meta.json",
        "01_llm_prompt.json",
        "02_llm_reply.json",
        "02b_properties.json",
        "02c_requirement_risks.json",
        "03_source.tla",
        "03_spec.tla",
        "04_tlc_output.txt",
        "05_tlc_summary.json",
        "final_report.json",
    }

    to_move: List[str] = []
    for name in os.listdir(base_dir):
        path = os.path.join(base_dir, name)
        if os.path.isfile(path) and name in legacy_files:
            to_move.append(name)
        elif os.path.isdir(path) and (name == "06_trace" or re.fullmatch(r"round_\d+", name)):
            to_move.append(name)

    if not to_move:
        return None

    # Prefer metadata timestamp/project if present.
    project = "legacy_run"
    success = False
    stamp = None
    meta_path = os.path.join(base_dir, "00_meta.json")
    if os.path.isfile(meta_path):
        try:
            meta = json.load(open(meta_path, "r", encoding="utf-8"))
            if isinstance(meta, dict):
                project = str(meta.get("project") or project)
                if "success" in meta:
                    success = bool(meta.get("success"))
                started = meta.get("started_at")
                if isinstance(started, str) and started.strip():
                    ts = started.strip()
                    if ts.endswith("Z"):
                        ts = ts[:-1] + "+00:00"
                    stamp = datetime.fromisoformat(ts).astimezone()
        except Exception:
            pass

    if stamp is None:
        # Fall back to mtime of root meta or now.
        try:
            probe = os.path.join(base_dir, "final_report.json")
            if not os.path.exists(probe):
                probe = meta_path if os.path.exists(meta_path) else os.path.join(base_dir, to_move[0])
            stamp = datetime.fromtimestamp(os.path.getmtime(probe))
        except Exception:
            stamp = datetime.now()

    day_dir = os.path.join(base_dir, stamp.strftime("%Y%m%d"))
    ensure_dir(day_dir)
    run_name_base = f"{stamp.strftime('%H%M%S')}_{slugify(project)}"
    run_dir = os.path.join(day_dir, run_name_base)
    suffix = 1
    while os.path.exists(run_dir):
        run_dir = os.path.join(day_dir, f"{run_name_base}_{suffix}")
        suffix += 1
    ensure_dir(run_dir)

    for name in to_move:
        shutil.move(os.path.join(base_dir, name), os.path.join(run_dir, name))

    return classify_run_dir(run_dir, base_dir, success)


def classify_run_dir(run_dir: str, base_log_dir: str, success: bool) -> str:
    """
    Move completed run directory into:
      log/YYYYMMDD/success/<run_name>  or  log/YYYYMMDD/failure/<run_name>
    when the run currently lives at log/YYYYMMDD/<run_name>.
    """
    if not run_dir:
        return run_dir
    if not os.path.isdir(run_dir):
        return run_dir

    run_abs = os.path.abspath(run_dir)
    base_abs = os.path.abspath(base_log_dir)
    day_dir = os.path.dirname(run_abs)
    day_name = os.path.basename(day_dir)
    parent = os.path.dirname(day_dir)

    # Only classify default daily runs under log/YYYYMMDD/<run>.
    if parent != base_abs:
        return run_dir
    if not re.fullmatch(r"\d{8}", day_name):
        return run_dir

    bucket = "success" if success else "failure"
    bucket_dir = os.path.join(day_dir, bucket)
    ensure_dir(bucket_dir)

    base_name = os.path.basename(run_abs)
    target = os.path.join(bucket_dir, base_name)
    if target == run_abs:
        return run_dir
    suffix = 1
    while os.path.exists(target):
        target = os.path.join(bucket_dir, f"{base_name}_{suffix}")
        suffix += 1

    shutil.move(run_abs, target)
    return target


def default_project_name(nl: str) -> str:
    text = nl.strip().split("\n", 1)[0]
    if len(text) > 60:
        text = text[:60]
    return text or "run"


def base_meta(project: str, model: str, base_url: str, max_rounds: int) -> Dict[str, Any]:
    return {
        "project": project,
        "model": model,
        "base_url": base_url,
        "max_rounds": max_rounds,
        "started_at": utc_now(),
    }
