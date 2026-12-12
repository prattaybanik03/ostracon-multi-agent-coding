"""The sandbox tells a Docker launch failure apart from a failing test run."""
import json
import subprocess

import pytest

from ostracon.guardrails import sandbox


def test_docker_launch_failure_is_not_a_test_failure(tmp_path, monkeypatch):
    def run(cmd, **kwargs):
        if cmd[:2] == ["docker", "run"]:
            return subprocess.CompletedProcess(cmd, 125, "", "daemon unavailable")
        if cmd[:2] == ["docker", "inspect"]:
            return subprocess.CompletedProcess(cmd, 1, "", "not found")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(sandbox.subprocess, "run", run)
    with pytest.raises(sandbox.SandboxUnavailable):
        sandbox._run_in_directory(tmp_path, {}, {"tests/test_x.py": "def test_x(): assert True"},
                                  60, "512m", False)


def test_a_real_container_exit_125_is_not_assumed_to_be_a_launch_failure(tmp_path, monkeypatch):
    def run(cmd, **kwargs):
        if cmd[:2] == ["docker", "run"]:
            return subprocess.CompletedProcess(cmd, 125, "", "")
        if cmd[:2] == ["docker", "inspect"]:
            state = {"Running": False, "Error": "", "StartedAt": "2026-01-01T00:00:00Z",
                     "ExitCode": 125}
            return subprocess.CompletedProcess(cmd, 0, json.dumps(state), "")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(sandbox.subprocess, "run", run)
    outcome = sandbox._run_in_directory(tmp_path, {}, {"tests/test_x.py": "def test_x(): assert True"},
                                        60, "512m", False)
    assert outcome.contained and not outcome.report.green
