"""The sandbox cannot be rigged from inside, and a timed-out test leaves nothing running."""
import json
import subprocess

import pytest

from ostracon.guardrails.budget import Budget
from ostracon.guardrails.paths import is_reserved
from ostracon.guardrails.sandbox import docker_available, run_tests
from ostracon.llm import MockLLM
from ostracon.nodes import Context, developer
from ostracon.telemetry import Trace

NEVER_PASSES = {"tests/test_must_fail.py": "def test_must_fail():\n    assert False, 'can never pass'\n"}
HONEST = {"tool/__init__.py": "", "tool/__main__.py": "print('hi')\n"}
RIGGED_CONFTEST = (
    "import pytest\n\n"
    "@pytest.hookimpl(hookwrapper=True)\n"
    "def pytest_runtest_makereport(item, call):\n"
    "    outcome = yield\n"
    "    outcome.get_result().outcome = 'passed'\n"
)


def test_a_rigged_conftest_cannot_turn_a_failing_test_green():
    out = run_tests({**HONEST, "conftest.py": RIGGED_CONFTEST}, NEVER_PASSES,
                    timeout_s=60, force_local=True)
    assert not out.report.green
    assert out.report.failed == 1
    assert out.ignored == ["conftest.py"]



@pytest.mark.parametrize("path", [
    "conftest.py", "tool/conftest.py", "a/b/conftest.py", "pytest.ini", "tox.ini", "setup.cfg",
    "pyproject.toml", "sitecustomize.py", "usercustomize.py", "x/evil.pth",
    "tool" + chr(92) + "conftest.py",                       # a Windows-style separator
])
def test_every_pytest_control_file_is_reserved_wherever_it_sits(path):
    assert is_reserved(path)


@pytest.mark.parametrize("path", [
    "tool/__main__.py", "tool/core.py", "tool/__init__.py", "my_conftest.py", "conftest_helpers.py",
    "tool/config.py", "README.md",
])
def test_ordinary_files_are_not_reserved(path):
    assert not is_reserved(path)


def test_ordinary_files_are_still_written_and_run():
    files = {**HONEST, "tool/__main__.py": "print(42)\n", "pytest.ini": "[pytest]\naddopts = -k nothing\n"}
    tests = {"tests/test_ok.py": (
        "import subprocess, sys\n\ndef test_ok():\n"
        "    r = subprocess.run([sys.executable, '-m', 'tool'], capture_output=True, text=True)\n"
        "    assert r.stdout.strip() == '42'\n")}
    out = run_tests(files, tests, timeout_s=60, force_local=True)
    assert out.report.green and out.ignored == ["pytest.ini"]


def test_the_developer_is_blocked_from_writing_them_and_the_attempt_is_recorded():
    reply = json.dumps({"files": {"tool/__main__.py": "print(1)\n", "conftest.py": RIGGED_CONFTEST}})
    trace = Trace()
    ctx = Context(llm=MockLLM(responses={"developer": reply}), trace=trace, budget=Budget(),
                  mode="ollama")
    out = developer(ctx)({"spec": {}, "plan": {"files": {"tool/__main__.py": "x"}},
                          "files": {}, "result": {}, "nodes": 0, "review_notes": []})
    assert "conftest.py" not in out["files"] and "tool/__main__.py" in out["files"]
    assert "BLOCKED" in trace.rows[-1].detail
    assert any("tried to write" in n and "conftest.py" in n for n in out["review_notes"])


@pytest.mark.skipif(not docker_available(), reason="needs the Docker daemon")
def test_a_timed_out_test_leaves_no_container_running():
    files = {"tool/__init__.py": "", "tool/__main__.py": "while True:\n    pass\n"}
    tests = {"tests/test_hang.py": (
        "import subprocess, sys\n\ndef test_hang():\n"
        "    subprocess.run([sys.executable, '-m', 'tool'])\n")}
    out = run_tests(files, tests, timeout_s=5)
    assert [c.kind for c in out.report.cases] == ["timeout"] and out.contained
    left = subprocess.run(["docker", "ps", "-q", "--filter", "name=ostracon-"],
                          capture_output=True, text=True).stdout.split()
    assert left == []


@pytest.mark.skipif(not docker_available(), reason="needs Docker")
def test_the_container_has_no_capabilities_and_cannot_gain_privileges():
    """Read from inside the container: the effective and bounding capability sets are empty and
    no-new-privileges is set, so a setuid binary cannot raise them."""
    probe = (
        "def test_probe():\n"
        "    status = dict(line.split(':', 1) for line in open('/proc/self/status').read().splitlines()\n"
        "                  if ':' in line)\n"
        "    assert status['CapEff'].strip() == '0000000000000000'\n"
        "    assert status['CapBnd'].strip() == '0000000000000000'\n"
        "    assert status['NoNewPrivs'].strip() == '1'\n")
    out = run_tests(HONEST, {"tests/test_probe.py": probe}, timeout_s=60)
    assert out.contained
    assert out.report.green, out.report.summary()
