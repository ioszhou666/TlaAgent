import os
import shutil
import subprocess
from dataclasses import dataclass
from typing import List, Optional


@dataclass
class TLCResult:
    stdout: str
    stderr: str
    exit_code: int
    timed_out: bool
    cmd: List[str]


def _to_text(value: Optional[object]) -> str:
    if value is None:
        return ""
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return str(value)


def select_tlc_command(tlc_cmd: Optional[str], jar_path: Optional[str]) -> Optional[List[str]]:
    if tlc_cmd:
        return [tlc_cmd]
    if jar_path:
        return ["java", "-cp", jar_path, "tlc2.TLC"]
    for candidate in ("tlc", "tlc2"):
        path = shutil.which(candidate)
        if path:
            return [path]
    return None


def write_round_files(round_dir: str, module_name: str, spec_text: str, cfg_text: Optional[str]) -> str:
    os.makedirs(round_dir, exist_ok=True)
    spec_path = os.path.join(round_dir, f"{module_name}.tla")
    with open(spec_path, "w", encoding="utf-8") as f:
        f.write(spec_text)
    if cfg_text:
        cfg_path = os.path.join(round_dir, f"{module_name}.cfg")
        with open(cfg_path, "w", encoding="utf-8") as f:
            f.write(cfg_text)
    return spec_path


def run_tlc(
    module_name: str,
    round_dir: str,
    tlc_timeout: int,
    cfg_exists: bool,
    tlc_cmd: Optional[str] = None,
    jar_path: Optional[str] = None,
    deadlock: bool = True,
    extra_args: Optional[List[str]] = None,
) -> TLCResult:
    cmd_base = select_tlc_command(tlc_cmd, jar_path)
    if not cmd_base:
        return TLCResult(
            stdout="",
            stderr="TLC command not found. Provide --tlc-cmd or --tla2tools-jar.",
            exit_code=127,
            timed_out=False,
            cmd=[],
        )

    cmd: List[str] = list(cmd_base)
    # TLC checks deadlocks by default. The `-deadlock` flag disables that
    # check, so only pass it when the caller explicitly does not want
    # deadlock checking for this stage.
    if not deadlock:
        cmd.append("-deadlock")
    if extra_args:
        cmd.extend(extra_args)
    if cfg_exists:
        cmd.extend(["-config", f"{module_name}.cfg"])
    cmd.append(module_name)

    try:
        completed = subprocess.run(
            cmd,
            cwd=round_dir,
            capture_output=True,
            text=True,
            timeout=tlc_timeout,
        )
        return TLCResult(
            stdout=completed.stdout,
            stderr=completed.stderr,
            exit_code=completed.returncode,
            timed_out=False,
            cmd=cmd,
        )
    except subprocess.TimeoutExpired as e:
        return TLCResult(
            stdout=_to_text(e.stdout),
            stderr=_to_text(e.stderr) + "\nTLC timed out",
            exit_code=124,
            timed_out=True,
            cmd=cmd,
        )
