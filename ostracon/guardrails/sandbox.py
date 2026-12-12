"""Run the frozen acceptance suite against generated code in the Docker sandbox, or on the host
when the caller opts in (force_local, e.g. --local-sandbox).

Two independent jobs:

1. Containment. We are executing code a language model wrote, on our own machines.
   No network, read-only source where possible, non-root, memory cap, and a
   wall-clock kill. The policy lives in guardrails/containment.py; this module
   applies it through Docker.
2. Integrity. Test files are restored from the frozen copy before *every* run.
   This is defence layer 2 of 4 against the system gaming its own metric: even
   if a patch reaches a test file, the change never survives to the run that
   scores it. A model's file is written only if it is Python source under tool/,
   and pytest reads only the runner's own config file, so no file a model writes
   can change how the tests run.

Docker is required unless the caller explicitly requests local execution. This is the
only module in ostracon/guardrails that does I/O.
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

from ..executor.package import normalize_package
from ..executor.parser import parse
from ..state import FailureCase, FailureReport
from .containment import (
    CONTAINER_WORK_DIR,
    RUNNER_INI,
    RUNNER_INI_TEXT,
    DockerLimits,
    confirm_completed,
    docker_argv,
    pytest_argv,
    runner_env,
)
from .paths import escapes_work_dir, is_reserved, is_tool_file

IMAGE = os.getenv("OSTRACON_SANDBOX_IMAGE", "ostracon-sandbox:latest")
log = logging.getLogger("ostracon.sandbox")

@dataclass
class RunOutcome:
    report: FailureReport
    contained: bool          # True = ran in Docker
    workdir: str
    # Files that were not written: model files outside the tool/ allowlist, and test files
    # that are reserved or would leave the work directory.
    ignored: list[str] = field(default_factory=list)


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
    # A model's file is written only under tool/. Anything else could sit next to the frozen
    # tests, configure pytest, or be read as another name by the host's file system.
    tool_files = {path: source for path, source in files.items() if is_tool_file(path)}
    frozen = {path: source for path, source in tests.items()
              if not escapes_work_dir(path) and not is_reserved(path)}
    ignored = sorted((files.keys() - tool_files.keys()) | (tests.keys() - frozen.keys()))
    if ignored:
        log.warning("not writing these files to the sandbox: %s", ignored)
    _materialise(normalize_package(tool_files), frozen, root)
    # Written last, so that no other file can replace it.
    (root / RUNNER_INI).write_text(RUNNER_INI_TEXT, encoding="utf-8")
    use_docker = not force_local

    targets = ["./" + path.replace("\\", "/") for path in frozen if path.endswith(".py")]
    if not targets:
        report = FailureReport(failed=1, total=1, cases=[FailureCase(
            test_id="<suite>", kind="collection", message="no frozen Python test files supplied")])
        # Nothing was executed, so nothing ran outside Docker: report the mode that was asked for.
        # This is a failed run of the model, not an infrastructure fault.
        return RunOutcome(report=report, contained=use_docker, workdir=str(root), ignored=ignored)
    if use_docker:
        rootdir, inifile = CONTAINER_WORK_DIR, f"{CONTAINER_WORK_DIR}/{RUNNER_INI}"
    else:
        rootdir, inifile = str(root), str(root / RUNNER_INI)
    pytest_command = pytest_argv(targets, rootdir=rootdir, inifile=inifile)

    container = f"ostracon-{uuid.uuid4().hex[:12]}"
    if use_docker:
        cmd = docker_argv(container, root, IMAGE, DockerLimits(memory=memory), pytest_command)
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
            env=runner_env(os.environ),
        )
        raw, code = proc.stdout + proc.stderr, proc.returncode
        if use_docker:
            state = _docker_state(container)
            if not confirm_completed(state, code):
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
