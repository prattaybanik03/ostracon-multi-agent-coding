"""Golden test: the exact commands and environment the sandbox gives Docker and pytest.

These lists are the measuring instrument of every recorded run. They were copied from
the runner before it was split into a pure policy and a Docker adapter. They change only
through a reviewed decision, never as a side effect of a refactor.

The test drives the Executor node with subprocess faked, so it pins the real call path
and does not depend on which module holds the sandbox.
"""
import json
import os
import shutil
import subprocess
import tempfile
import uuid
from pathlib import Path

import pytest

from eval import harness
from ostracon.guardrails.budget import Budget
from ostracon.llm import MockLLM
from ostracon.nodes import Context, executor
from ostracon.telemetry import Trace

FIXED_UUID = uuid.UUID("0123456789abcdef0123456789abcdef")
CONTAINER = "ostracon-0123456789ab"
TIMEOUT_S = 37
DEFAULT_IMAGE = "ostracon-sandbox:latest"

TESTS = {
    "tests/test_a.py": "def test_a(): assert True\n",
    "tests\\sub\\test_b.py": "def test_b(): assert True\n",
    "tests/data.txt": "not a test module\n",
    "../outside.py": "def test_out(): assert True\n",
}
FILES = {"tool/__init__.py": "", "tool/__main__.py": "print('hi')\n"}

def golden_pytest(rootdir: str, inifile: str) -> list[str]:
    return [
        "python", "-I", "-m", "pytest", "-q", "--tb=short",
        "-p", "no:cacheprovider", "--import-mode=importlib",
        "--noconftest", "-c", inifile, "--rootdir", rootdir, "--",
        "./tests/test_a.py", "./tests/sub/test_b.py",
    ]


def golden_docker(root: Path) -> list[str]:
    return [
        "docker", "run", "--name", CONTAINER,
        "--network", "none",
        "--memory", "512m",
        "--cpus", "1",
        "--pids-limit", "128",
        "--user", "1000:1000",
        "--cap-drop", "ALL",
        "--security-opt", "no-new-privileges",
        "--read-only",
        "--tmpfs", "/tmp:rw,size=64m",
        "--tmpfs", "/work-data:rw,size=64m",
        "-e", "OSTRACON_DATA_DIR=/work-data",
        "-e", "PYTEST_DISABLE_PLUGIN_AUTOLOAD=1",
        "-v", f"{root}:/work:ro",
        "-w", "/work",
        os.environ.get("OSTRACON_SANDBOX_IMAGE", DEFAULT_IMAGE),
        *golden_pytest("/work", "/work/.ostracon-pytest.ini"),
    ]


def golden_env() -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if k not in ("PYTEST_ADDOPTS", "PYTEST_PLUGINS")}
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"
    return env


class FakeDocker:
    """Records every subprocess.run call and answers like a working Docker daemon."""

    def __init__(self, tmp_path: Path, *, time_out: bool = False) -> None:
        self.tmp_path = tmp_path
        self.time_out = time_out
        self.calls: list[tuple[list[str], dict]] = []
        self.root: Path | None = None
        self.env: dict[str, str] | None = None
        self.runner_ini: str | None = None

    def __call__(self, cmd, **kwargs):
        self.calls.append((list(cmd), kwargs))
        if cmd[:2] == ["docker", "info"] or cmd[:2] == ["docker", "rm"]:
            return subprocess.CompletedProcess(cmd, 0, b"", b"")
        if cmd[:2] == ["docker", "inspect"]:
            state = {"Running": self.time_out, "Error": "", "ExitCode": 0,
                     "StartedAt": "2026-01-01T00:00:00Z"}
            return subprocess.CompletedProcess(cmd, 0, json.dumps(state), "")
        roots = list(self.tmp_path.glob("ostracon-run-*"))
        assert len(roots) == 1
        self.root, self.env = roots[0], kwargs["env"]
        self.runner_ini = (self.root / ".ostracon-pytest.ini").read_text(encoding="utf-8")
        if self.time_out:
            raise subprocess.TimeoutExpired(cmd, kwargs["timeout"], output=b"partial")
        return subprocess.CompletedProcess(cmd, 0, "2 passed in 0.01s\n", "")


@pytest.fixture
def fake(tmp_path, monkeypatch):
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    monkeypatch.setattr(uuid, "uuid4", lambda: FIXED_UUID)
    monkeypatch.setattr(shutil, "which", lambda name: "/usr/bin/" + name)
    monkeypatch.setenv("PYTEST_ADDOPTS", "-p evil")
    monkeypatch.setenv("PYTEST_PLUGINS", "evil")
    monkeypatch.setenv("PYTEST_DISABLE_PLUGIN_AUTOLOAD", "0")
    monkeypatch.setenv("OSTRACON_GOLDEN_SENTINEL", "kept")

    def install(**options):
        docker = FakeDocker(tmp_path, **options)
        monkeypatch.setattr(subprocess, "run", docker)
        return docker
    return install


def run_executor(force_local: bool = False) -> dict:
    ctx = Context(llm=MockLLM(), trace=Trace(), budget=Budget(test_timeout_s=TIMEOUT_S),
                  mode="ollama", force_local_sandbox=force_local)
    return executor(ctx)({"files": FILES, "tests": TESTS, "nodes": 0})["result"]


def test_the_runner_protocol_and_image_name_are_unchanged():
    assert harness.RUNNER_PROTOCOL == "isolated-frozen-files-v3"
    assert harness.IMAGE == os.environ.get("OSTRACON_SANDBOX_IMAGE", DEFAULT_IMAGE)


def test_docker_run_uses_the_exact_golden_command_and_environment(fake):
    docker = fake()
    result = run_executor()
    assert result["green"] and result["contained"] is True
    assert docker.root is not None
    run_cmd, run_kwargs = docker.calls[1]
    assert run_cmd == golden_docker(docker.root)
    assert docker.runner_ini == "[pytest]\n"
    assert run_kwargs == {"cwd": None, "capture_output": True, "encoding": "utf-8",
                          "errors": "replace", "timeout": TIMEOUT_S, "env": golden_env()}
    assert docker.env is not None
    assert "PYTEST_ADDOPTS" not in docker.env and "PYTEST_PLUGINS" not in docker.env
    assert docker.env["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] == "1"
    assert docker.env["PYTHONDONTWRITEBYTECODE"] == "1"
    assert docker.env["OSTRACON_GOLDEN_SENTINEL"] == "kept"


def test_docker_calls_come_in_the_golden_order_with_their_timeouts(fake):
    docker = fake()
    run_executor()
    assert [(cmd[:2], kwargs.get("timeout")) for cmd, kwargs in docker.calls] == [
        (["docker", "info"], 8),
        (["docker", "run"], TIMEOUT_S),
        (["docker", "inspect"], 15),
        (["docker", "rm"], 30),
    ]
    assert docker.calls[2][0] == ["docker", "inspect", "--format", "{{json .State}}", CONTAINER]
    assert docker.calls[3][0] == ["docker", "rm", "-f", CONTAINER]


def test_a_timeout_still_removes_the_container_and_reports_a_timeout(fake):
    docker = fake(time_out=True)
    result = run_executor()
    assert [cmd[:2] for cmd, _ in docker.calls] == [
        ["docker", "info"], ["docker", "run"], ["docker", "inspect"], ["docker", "rm"]]
    assert docker.calls[3][0] == ["docker", "rm", "-f", CONTAINER]
    assert result["contained"] is True and not result["green"]
    assert [case["kind"] for case in result["cases"]] == ["timeout"]
    assert result["raw"] == "partial"


def test_local_run_uses_the_golden_pytest_command_in_the_work_directory(fake):
    docker = fake()
    result = run_executor(force_local=True)
    assert result["contained"] is False and result["local_execution_requested"] is True
    assert len(docker.calls) == 1
    run_cmd, run_kwargs = docker.calls[0]
    assert run_cmd == golden_pytest(str(docker.root), str(docker.root / ".ostracon-pytest.ini"))
    assert docker.runner_ini == "[pytest]\n"
    assert run_kwargs == {"cwd": docker.root, "capture_output": True, "encoding": "utf-8",
                          "errors": "replace", "timeout": TIMEOUT_S, "env": golden_env()}
