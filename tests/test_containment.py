"""Unit tests for the pure containment policy in ostracon/guardrails/containment.py.

tests/test_containment_policy.py pins the same commands end to end through the
Executor. These tests check each policy function on its own.
"""
import ast
import dataclasses
import sys
from pathlib import Path

import pytest

from ostracon.guardrails import containment
from ostracon.guardrails.containment import (
    RUNNER_PROTOCOL,
    DockerLimits,
    confirm_completed,
    docker_argv,
    pytest_argv,
    runner_env,
    unexpected_uncontained,
)

PYTEST = ["python", "-I", "-m", "pytest", "-q", "--tb=short",
          "-p", "no:cacheprovider", "--import-mode=importlib",
          "--noconftest", "-c", "/w/runner.ini", "--rootdir", "/w", "--"]


def test_the_runner_protocol_is_part_of_the_run_identity_and_unchanged():
    assert RUNNER_PROTOCOL == "isolated-frozen-files-v3"


def test_pytest_argv_puts_every_target_after_the_separator():
    argv = pytest_argv(["./tests/test_a.py", "./-k.py"], rootdir="/w", inifile="/w/runner.ini")
    assert argv == [*PYTEST, "./tests/test_a.py", "./-k.py"]
    assert pytest_argv([], rootdir="/w", inifile="/w/runner.ini") == PYTEST


def test_pytest_takes_its_config_only_from_the_runner_file():
    argv = pytest_argv(["./tests/test_a.py"], rootdir="/w", inifile="/w/runner.ini")
    options = argv[:argv.index("--")]
    assert "--noconftest" in options
    assert options[options.index("-c") + 1] == "/w/runner.ini"
    assert options[options.index("--rootdir") + 1] == "/w"


def test_docker_argv_with_default_limits_is_the_golden_command():
    argv = docker_argv("ostracon-abc", Path("/tmp/run"), "img:1", DockerLimits(), ["python", "x"])
    assert argv == [
        "docker", "run", "--name", "ostracon-abc",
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
        "-v", f"{Path('/tmp/run')}:/work:ro",
        "-w", "/work",
        "img:1",
        "python", "x",
    ]


def test_docker_argv_applies_each_limit_it_is_given():
    limits = DockerLimits(network="bridge", memory="1g", cpus="2", pids=64, user="2000:2000",
                          cap_drop="NET_RAW", no_new_privileges=False, read_only=False,
                          tmp_size="8m", data_size="16m")
    argv = docker_argv("n", "/r", "img", limits, [])
    assert argv[argv.index("--network") + 1] == "bridge"
    assert argv[argv.index("--memory") + 1] == "1g"
    assert argv[argv.index("--cpus") + 1] == "2"
    assert argv[argv.index("--pids-limit") + 1] == "64"
    assert argv[argv.index("--user") + 1] == "2000:2000"
    assert argv[argv.index("--cap-drop") + 1] == "NET_RAW"
    assert "--security-opt" not in argv and "--read-only" not in argv
    assert "/tmp:rw,size=8m" in argv and "/work-data:rw,size=16m" in argv
    assert argv[-1] == "img"


def test_docker_limits_cannot_be_changed_after_creation():
    limits = DockerLimits()
    with pytest.raises(dataclasses.FrozenInstanceError):
        limits.network = "host"  # type: ignore[misc]


def test_runner_env_strips_plugin_hooks_and_forces_the_safety_switches():
    environ = {"PATH": "/bin", "PYTEST_ADDOPTS": "-p evil", "PYTEST_PLUGINS": "evil",
               "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "0", "PYTHONDONTWRITEBYTECODE": ""}
    before = dict(environ)
    assert runner_env(environ) == {"PATH": "/bin", "PYTHONDONTWRITEBYTECODE": "1",
                                   "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1"}
    assert environ == before


@pytest.mark.parametrize("state,code,expected", [
    ({"Running": False, "ExitCode": 0}, 0, True),
    ({"Running": False, "ExitCode": 125}, 125, True),
    ({"Running": True, "ExitCode": 0}, 0, False),
    ({"Running": False, "ExitCode": 1}, 0, False),
    ({"Running": False}, 0, False),
    ({}, 0, False),
])
def test_confirm_completed_needs_a_stopped_container_with_the_same_exit_code(state, code, expected):
    assert confirm_completed(state, code) is expected


@pytest.mark.parametrize("result,local_requested,expected", [
    ({"contained": False, "local_execution_requested": False}, None, True),
    ({"contained": False}, None, True),
    ({"contained": False, "local_execution_requested": True}, None, False),
    ({"contained": True, "local_execution_requested": False}, None, False),
    ({"contained": None}, None, False),
    ({}, None, False),
    ({"contained": False, "local_execution_requested": False}, True, False),
    ({"contained": False, "local_execution_requested": True}, False, True),
])
def test_unexpected_uncontained_flags_only_unrequested_host_execution(result, local_requested,
                                                                       expected):
    assert unexpected_uncontained(result, local_requested) is expected


def test_the_containment_policy_imports_only_the_standard_library():
    tree = ast.parse(Path(containment.__file__).read_text(encoding="utf-8"))
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0, "the policy must not import other ostracon modules"
            imported.add((node.module or "").split(".")[0])
    assert imported <= set(sys.stdlib_module_names) | {"__future__"}
