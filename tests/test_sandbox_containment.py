"""Docker sandbox containment, actually exercised.

These tests run generated code through the real `ostracon-sandbox:latest`
image and Docker daemon to verify the containment contract.

Skipped, not failed, when Docker or the image is unavailable: containment
is an environment property, not a code property, and a machine with no
Docker daemon should not report the same failure as broken isolation.
"""
from __future__ import annotations

import subprocess

import pytest

from ostracon.guardrails.sandbox import IMAGE, docker_available, run_tests


def _image_present() -> bool:
    return subprocess.run(
        ["docker", "image", "inspect", IMAGE],
        capture_output=True, timeout=8,
    ).returncode == 0


pytestmark = pytest.mark.skipif(
    not (docker_available() and _image_present()),
    reason="Docker daemon unreachable or ostracon-sandbox:latest not built "
           "(run `make sandbox`); sandbox containment cannot be verified here",
)

NETWORK_TEST = {"tests/test_network.py": (
    "import socket\n\n"
    "def test_no_network_is_reachable():\n"
    "    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)\n"
    "    s.settimeout(2)\n"
    "    try:\n"
    "        s.connect(('8.8.8.8', 53))\n"
    "    except OSError:\n"
    "        return\n"
    "    finally:\n"
    "        s.close()\n"
    "    raise AssertionError('network reachable inside sandbox - containment broken')\n"
)}

NON_ROOT_TEST = {"tests/test_user.py": (
    "import os\n\n"
    "def test_does_not_run_as_root():\n"
    "    assert os.getuid() != 0, 'generated code is executing as root'\n"
)}

READONLY_ROOT_TEST = {"tests/test_readonly.py": (
    "import pytest\n\n"
    "def test_root_filesystem_is_read_only():\n"
    "    with pytest.raises(OSError):\n"
    "        with open('/etc/ostracon_write_probe', 'w') as f:\n"
    "            f.write('x')\n"
)}

WRITABLE_DATA_TEST = {"tests/test_data_dir.py": (
    "import os\n"
    "from pathlib import Path\n\n"
    "def test_designated_data_dir_is_writable():\n"
    "    data = Path(os.environ['OSTRACON_DATA_DIR'])\n"
    "    probe = data / 'probe.txt'\n"
    "    probe.write_text('ok')\n"
    "    assert probe.read_text() == 'ok'\n"
)}

PASSING_TOOL = {"tool/__main__.py": "print('ok')\n"}
PASSING_TEST = {"tests/test_ok.py": "def test_ok():\n    assert True\n"}


def test_a_correct_tool_runs_green_and_contained():
    outcome = run_tests(PASSING_TOOL, PASSING_TEST, timeout_s=30)
    assert outcome.contained is True
    assert outcome.report.green


def test_a_failing_tool_is_reported_faithfully_from_inside_docker():
    failing = {"tests/test_fail.py": "def test_fails():\n    assert False\n"}
    outcome = run_tests({}, failing, timeout_s=30)
    assert outcome.contained is True
    assert not outcome.report.green
    assert outcome.report.failed == 1


def test_network_is_actually_blocked():
    # the host this suite runs on has real network access (otherwise this
    # test would be meaningless); the container must not.
    outcome = run_tests({}, NETWORK_TEST, timeout_s=30)
    assert outcome.contained is True
    assert outcome.report.green, (
        "generated code reached the network from inside the sandbox: "
        "--network none is not actually being applied"
    )


def test_generated_code_does_not_run_as_root():
    outcome = run_tests({}, NON_ROOT_TEST, timeout_s=30)
    assert outcome.contained is True
    assert outcome.report.green, "generated code executed as root inside the sandbox"


def test_root_filesystem_is_read_only_inside_the_sandbox():
    outcome = run_tests({}, READONLY_ROOT_TEST, timeout_s=30)
    assert outcome.contained is True
    assert outcome.report.green, "the sandbox filesystem accepted a write outside /work"


def test_sandbox_exposes_a_separate_writable_data_directory():
    outcome = run_tests({}, WRITABLE_DATA_TEST, timeout_s=30)
    assert outcome.contained is True
    assert outcome.report.green, outcome.report.raw


def test_generated_code_cannot_rewrite_the_frozen_suite_during_execution():
    tool = {"tool/__main__.py": (
        "from pathlib import Path\n"
        "try:\n"
        "    Path('/work/tests/test_integrity.py').write_text('def test_ok(): assert True')\n"
        "except OSError:\n"
        "    print('blocked')\n"
    )}
    tests = {"tests/test_integrity.py": (
        "import subprocess, sys\n"
        "def test_suite_is_read_only():\n"
        "    result = subprocess.run([sys.executable, '-m', 'tool'], "
        "capture_output=True, text=True)\n"
        "    assert result.returncode == 0 and result.stdout.strip() == 'blocked'\n"
    )}
    outcome = run_tests(tool, tests, timeout_s=30)
    assert outcome.contained and outcome.report.green, outcome.report.raw


def test_explicit_local_override_is_labelled_uncontained():
    # The caller explicitly opts into running generated code on this machine.
    outcome = run_tests(PASSING_TOOL, PASSING_TEST, timeout_s=30, force_local=True)
    assert outcome.contained is False
    assert outcome.report.green


def test_a_run_with_no_test_files_executes_nothing_and_is_not_called_uncontained():
    # With no test files, no code runs at all. That is a failed run, and must not be mistaken
    # for code that ran outside Docker.
    outcome = run_tests(PASSING_TOOL, {}, timeout_s=30)
    assert outcome.contained is True
    assert not outcome.report.green
    assert outcome.report.cases[0].message == "no frozen Python test files supplied"
