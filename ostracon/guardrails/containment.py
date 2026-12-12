"""Containment policy for running model-written code.

The code under test was written by a language model and runs on our own machines. This
module decides how it runs: the Docker limits, the exact pytest command, the environment
passed to the runner, and when a Docker report counts as a completed run. It builds
lists and checks values only. guardrails/sandbox.py applies the policy through Docker.

The commands built here are part of the measuring instrument of every recorded run.
tests/test_containment_policy.py pins them word for word.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from os import PathLike

# Part of the run identity recorded with every result. Change it only when the runner's
# behaviour changes on purpose.
RUNNER_PROTOCOL = "isolated-frozen-files-v2"

# Variables that would let the environment load pytest plugins or add options.
STRIPPED_ENV = ("PYTEST_ADDOPTS", "PYTEST_PLUGINS")


@dataclass(frozen=True)
class DockerLimits:
    """The limits one sandbox container runs under."""

    network: str = "none"
    memory: str = "512m"
    cpus: str = "1"
    pids: int = 128
    user: str = "1000:1000"            # fixed non-root uid and gid
    cap_drop: str = "ALL"              # no Linux capabilities at all
    no_new_privileges: bool = True     # no setuid escalation either
    read_only: bool = True             # read-only root filesystem
    tmp_size: str = "64m"
    data_size: str = "64m"


def pytest_argv(targets: Sequence[str]) -> list[str]:
    """The pytest command for the given test files.

    -I runs Python in isolated mode, importlib import mode leaves sys.path alone,
    and `--` stops a file name being read as an option.
    """
    return ["python", "-I", "-m", "pytest", "-q", "--tb=short",
            "-p", "no:cacheprovider", "--import-mode=importlib", "--", *targets]


def docker_argv(name: str, root: str | PathLike[str], image: str, limits: DockerLimits,
                argv: Sequence[str]) -> list[str]:
    """The `docker run` command that runs argv in a container named name.

    root is mounted read-only at /work. Only two tmpfs mounts are writable.
    """
    security = ["--security-opt", "no-new-privileges"] if limits.no_new_privileges else []
    read_only = ["--read-only"] if limits.read_only else []
    return [
        "docker", "run", "--name", name,
        "--network", limits.network,
        "--memory", limits.memory,
        "--cpus", limits.cpus,
        "--pids-limit", str(limits.pids),
        "--user", limits.user,
        "--cap-drop", limits.cap_drop,
        *security,
        *read_only,
        "--tmpfs", f"/tmp:rw,size={limits.tmp_size}",
        "--tmpfs", f"/work-data:rw,size={limits.data_size}",
        "-e", "OSTRACON_DATA_DIR=/work-data",
        "-e", "PYTEST_DISABLE_PLUGIN_AUTOLOAD=1",
        "-v", f"{root}:/work:ro",
        "-w", "/work",
        image,
        *argv,
    ]


def runner_env(environ: Mapping[str, str]) -> dict[str, str]:
    """The environment for the runner process: environ without plugin hooks.

    Bytecode writing and plugin autoloading are always turned off, whatever environ says.
    """
    return {**{key: value for key, value in environ.items() if key not in STRIPPED_ENV},
            "PYTHONDONTWRITEBYTECODE": "1", "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1"}


def confirm_completed(state: Mapping[str, object], exit_code: int) -> bool:
    """True when Docker reports a stopped container with the exit code the client saw.

    state is the container's `.State` from `docker inspect`. A container still running,
    or one whose exit code differs, means the client's result cannot be trusted.
    """
    return not state.get("Running") and state.get("ExitCode") == exit_code


def unexpected_uncontained(result: Mapping[str, object],
                           local_requested: bool | None = None) -> bool:
    """True when generated code ran outside Docker and nobody asked for that.

    result is the Executor's result. Its own record of whether local execution was
    requested is used, unless the caller passes local_requested from the run settings.
    """
    if local_requested is None:
        local_requested = bool(result.get("local_execution_requested", False))
    return result.get("contained") is False and not local_requested
