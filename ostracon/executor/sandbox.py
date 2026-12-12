"""Run the frozen acceptance suite against generated code in the Docker sandbox, or on the host
when the caller opts in (force_local, e.g. --local-sandbox).

Two independent jobs:

1. Containment. We are executing code a language model wrote, on our own machines.
   No network, read-only source where possible, non-root, memory cap, and a
   wall-clock kill.
2. Integrity. Test files are restored from the frozen copy before *every* run.
   This is defence layer 2 of 4 against the system gaming its own metric: even
   if a patch reaches a test file, the change never survives to the run that
   scores it.

Docker is required unless the caller explicitly requests local execution.
"""
from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
import tempfile
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path

from ..state import FailureCase, FailureReport
from .parser import parse

IMAGE = os.getenv("OSTRACON_SANDBOX_IMAGE", "ostracon-sandbox:latest")
RUNNER_PROTOCOL = "isolated-frozen-files-v2"
log = logging.getLogger("ostracon.sandbox")

# Files that change how pytest behaves or what Python runs at start-up. A model that can
# write one can make a failing test report as passed (a conftest.py hook is enough), so
# they are never written to the sandbox, wherever they sit in the tree. Generated tools
# run as `python -m tool` and need none of them.
PYTEST_CONTROL_FILES = frozenset({
    "conftest.py", "pytest.ini", "tox.ini", "setup.cfg", "pyproject.toml",
    "sitecustomize.py", "usercustomize.py",
})


def is_reserved(path: str) -> bool:
    """True for a pytest-control file at any depth (either path separator)."""
    name = os.path.basename(path.replace(chr(92), "/"))
    return name in PYTEST_CONTROL_FILES or name.endswith(".pth")


def escapes_work_dir(path: str) -> bool:
    """True for a path that would be written outside the work directory.

    The files come from a model, and `root / path` follows `..` and replaces `root` altogether
    for an absolute path. Absolute paths (either separator, or with a drive letter), any `..`
    component, an empty path and a NUL byte are all refused, wherever they appear in the path.
    """
    normal = path.replace(chr(92), "/")
    parts = normal.split("/")
    return (not normal.strip() or "\x00" in path or normal.startswith("/")
            or (len(normal) > 1 and normal[1] == ":") or ".." in parts)


@dataclass
class RunOutcome:
    report: FailureReport
    contained: bool          # True = ran in Docker
    workdir: str
    ignored: list[str] = field(default_factory=list)   # files that were not written: pytest-control
                                                       # files and paths that leave the work directory


class SandboxUnavailable(RuntimeError):
    """Generated code was not run because the required Docker sandbox is unavailable."""

    kind = "sandbox_unavailable"


def docker_available() -> bool:
    if shutil.which("docker") is None:
        return False
    try:
        return subprocess.run(
            ["docker", "info"], capture_output=True, timeout=8
        ).returncode == 0
    except Exception:
        return False


def _docker_state(container: str) -> dict:
    try:
        inspected = subprocess.run(
            ["docker", "inspect", "--format", "{{json .State}}", container],
            capture_output=True, encoding="utf-8", errors="replace", timeout=15)
        state = json.loads(inspected.stdout) if inspected.returncode == 0 else None
        if (not isinstance(state, dict) or state.get("Error") or not state.get("StartedAt")
                or state["StartedAt"].startswith("0001-")):
            raise SandboxUnavailable("Docker did not confirm a started container")
        return state
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        raise SandboxUnavailable("Docker could not confirm sandbox execution") from exc


def _find_entry(files: dict[str, str]) -> str | None:
    """Best-effort: which file the model intended as the CLI entry point."""
    named_main = [p for p in files if p.endswith("__main__.py")]
    if named_main:
        return named_main[0]
    for path, source in files.items():
        if "__main__" in source and "sys.argv" in source:
            return path
    return None


def normalize_package(files: dict[str, str]) -> dict[str, str]:
    """Make sure `python -m tool` has something to run.

    The Developer reliably writes internally-consistent code but unreliably
    names its package `tool`, even when the Planner's system prompt states the
    rule directly (see PLANNER_SYS in nodes.py) — a small model following its
    own file plan is not the same as it obeying a structural naming rule every
    time. Rewriting the model's own import statements to relocate its files
    under tool/ is fragile and can introduce a bug of our own. Instead every
    file is left exactly where the model put it — its own imports keep
    resolving exactly as it wrote them — and one small tool/__main__.py is
    added that re-executes whichever file looks like the model's entry point.
    """
    if "tool/__main__.py" in files:
        return files                      # already correct, nothing to do
    entry = _find_entry(files)
    if entry is None:
        return files                      # can't tell; let the Executor report it plainly
    shim = f"import runpy\nrunpy.run_path({entry!r}, run_name='__main__')\n"
    return {**files, "tool/__main__.py": shim}


def _materialise(files: dict[str, str], tests: dict[str, str], root: Path) -> None:
    """Write the generated tool and restore pristine tests over the top."""
    for path, source in files.items():
        p = root / path
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(source, encoding="utf-8")
    # tests written LAST and unconditionally: pristine restoration
    for path, source in tests.items():
        p = root / path
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(source, encoding="utf-8")


def run_tests(
    files: dict[str, str],
    tests: dict[str, str],
    timeout_s: int = 60,
    memory: str = "512m",
    force_local: bool = False,
) -> RunOutcome:
    if not force_local and not docker_available():
        raise SandboxUnavailable(
            "Docker sandbox unavailable; start Docker and build the sandbox image, "
            "or explicitly opt into --local-sandbox for development"
        )
    with tempfile.TemporaryDirectory(prefix="ostracon-run-") as directory:
        return _run_in_directory(Path(directory), files, tests, timeout_s, memory, force_local)


def _run_in_directory(root: Path, files: dict[str, str], tests: dict[str, str],
                      timeout_s: int, memory: str, force_local: bool) -> RunOutcome:
    # mkdtemp defaults to 0700 (owner-only). The container runs as a fixed
    # non-root uid (1000:1000) that is rarely the host uid (e.g. on CI
    # runners), so without this the container can't even enter /work.
    os.chmod(root, 0o755)
    escaping = sorted(p for p in [*files, *tests] if escapes_work_dir(p))
    if escaping:
        log.warning("refusing to write outside the work directory: %s", escaping)
    ignored = sorted({p for p in files if is_reserved(p)} | set(escaping))
    _materialise(normalize_package({k: v for k, v in files.items()
                                    if not is_reserved(k) and not escapes_work_dir(k)}),
                 {k: v for k, v in tests.items() if not escapes_work_dir(k)}, root)
    use_docker = not force_local

    targets = ["./" + path.replace("\\", "/") for path in tests
               if not escapes_work_dir(path) and path.endswith(".py")]
    if not targets:
        report = FailureReport(failed=1, total=1, cases=[FailureCase(
            test_id="<suite>", kind="collection", message="no frozen Python test files supplied")])
        # Nothing was executed, so nothing ran outside Docker: report the mode that was asked for.
        # This is a failed run of the model, not an infrastructure fault.
        return RunOutcome(report=report, contained=use_docker, workdir=str(root), ignored=ignored)
    pytest_command = ["python", "-I", "-m", "pytest", "-q", "--tb=short",
                      "-p", "no:cacheprovider", "--import-mode=importlib", "--", *targets]

    container = f"ostracon-{uuid.uuid4().hex[:12]}"
    if use_docker:
        cmd = [
            "docker", "run", "--name", container,
            "--network", "none",
            "--memory", memory,
            "--cpus", "1",
            "--pids-limit", "128",
            "--user", "1000:1000",
            "--cap-drop", "ALL",                       # no Linux capabilities at all
            "--security-opt", "no-new-privileges",     # no setuid escalation either
            "--read-only",
            "--tmpfs", "/tmp:rw,size=64m",
            "--tmpfs", "/work-data:rw,size=64m",
            "-e", "OSTRACON_DATA_DIR=/work-data",
            "-e", "PYTEST_DISABLE_PLUGIN_AUTOLOAD=1",
            "-v", f"{root}:/work:ro",
            "-w", "/work",
            IMAGE,
            *pytest_command,
        ]
    else:
        cmd = pytest_command

    t0 = time.time()
    timed_out = False
    try:
        proc = subprocess.run(
            cmd,
            cwd=None if use_docker else root,
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_s,
            env={**{key: value for key, value in os.environ.items()
                    if key not in ("PYTEST_ADDOPTS", "PYTEST_PLUGINS")},
                 "PYTHONDONTWRITEBYTECODE": "1", "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1"},
        )
        raw, code = proc.stdout + proc.stderr, proc.returncode
        if use_docker:
            state = _docker_state(container)
            if state.get("Running") or state.get("ExitCode") != code:
                raise SandboxUnavailable("Docker did not confirm a completed container run")
    except subprocess.TimeoutExpired as e:
        timed_out = True
        if use_docker:
            if not _docker_state(container).get("Running"):
                raise SandboxUnavailable("Docker client timed out after the container stopped") from e
        raw = (e.stdout or b"").decode(errors="replace") if isinstance(e.stdout, bytes) else (e.stdout or "")
        code = 124
    except OSError as e:
        if use_docker:
            raise SandboxUnavailable("Docker could not launch the sandbox") from e
        raise
    finally:
        if use_docker:
            try:
                subprocess.run(["docker", "rm", "-f", container], capture_output=True, timeout=30)
            except (OSError, subprocess.SubprocessError):
                log.warning("could not remove sandbox container %s", container)

    report = parse(raw, exit_code=code, duration_s=time.time() - t0, timed_out=timed_out)
    if timed_out:
        log.warning("suite exceeded the %ss wall-clock limit (contained=%s)", timeout_s, use_docker)
    log.info("pytest %s contained=%s %.1fs", report.summary(), use_docker, report.duration_s)
    return RunOutcome(report=report, contained=use_docker, workdir=str(root), ignored=ignored)
