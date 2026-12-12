"""Generated source cannot replace pytest or add tests to the frozen score."""
import pytest

from ostracon.guardrails.sandbox import docker_available, run_tests

FROZEN = {"tests/test_acceptance.py": '''import subprocess, sys
def test_answer():
    r = subprocess.run([sys.executable, '-m', 'tool'], capture_output=True, text=True)
    assert r.returncode == 0 and r.stdout == '42\\n'
'''}


@pytest.mark.parametrize("local", [True, False])
def test_generated_pytest_module_cannot_fake_a_green_report(local):
    if not local and not docker_available():
        pytest.skip("Docker unavailable")
    files = {"tool/__init__.py": "", "tool/__main__.py": "print(0)\n",
             "pytest.py": "print('99 passed in 0.01s')\n"}
    outcome = run_tests(files, FROZEN, force_local=local)
    assert not outcome.report.green
    assert outcome.report.total == 1 and outcome.report.failed == 1
    assert outcome.report.cases[0].kind == "assertion"


def test_generated_tests_outside_the_frozen_files_are_not_collected():
    files = {"tool/__init__.py": "", "tool/__main__.py": "print(42)\n",
             "tool/test_extra.py": "raise RuntimeError('generated test collected')\n",
             "test_extra.py": "raise RuntimeError('root test collected')\n"}
    result = run_tests(files, FROZEN, force_local=True).report
    assert result.green and result.total == 1


def test_no_frozen_files_cannot_fall_back_to_generated_test_discovery():
    result = run_tests({"test_fake.py": "def test_fake():\n    assert True\n"}, {},
                       force_local=True).report
    assert not result.green and result.cases[0].kind == "collection"


def test_runner_ignores_host_pytest_options_and_generated_stdlib_shadow(monkeypatch):
    monkeypatch.setenv("PYTEST_ADDOPTS", "-k nonexistent")
    monkeypatch.setenv("PYTEST_PLUGINS", "missing_host_plugin")
    files = {"tool/__init__.py": "", "tool/__main__.py": "print(42)\n",
             "json.py": "raise RuntimeError('generated json imported by runner')\n"}
    tests = {"tests/test_acceptance.py": FROZEN["tests/test_acceptance.py"] + '''
def test_standard_json():
    import json
    assert json.loads('{"value": 1}') == {"value": 1}
'''}
    result = run_tests(files, tests, force_local=True).report
    assert result.green and result.total == 2
