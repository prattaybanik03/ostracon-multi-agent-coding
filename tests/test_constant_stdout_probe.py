"""A frozen acceptance suite must distinguish a tool from constant output."""

from ostracon.guardrails.budget import Budget
from ostracon.guardrails.oracle_gate import constant_stdout_probe
from ostracon.guardrails.sandbox import run_tests
from ostracon.llm import Completion
from ostracon.nodes import Context
from ostracon.nodes import testauthor as make_testauthor
from ostracon.telemetry import Trace

POSITIVE_ONLY = '''import subprocess
import sys

def run(value):
    return subprocess.run([sys.executable, "-m", "tool", value],
                          capture_output=True, text=True)

def test_first():
    result = run("good-one")
    assert result.returncode == 0
    assert "valid" in result.stdout

def test_second():
    result = run("good-two")
    assert result.returncode == 0
    assert "valid" in result.stdout

def test_third():
    result = run("good-three")
    assert result.returncode == 0
    assert "valid" in result.stdout
'''

WITH_NEGATIVE = POSITIVE_ONLY.replace(
    'result = run("good-three")\n    assert result.returncode == 0\n    assert "valid" in result.stdout',
    'result = run("bad")\n    assert result.returncode == 0\n    assert "invalid" in result.stdout',
)
WITH_EXACT_OUTPUT = WITH_NEGATIVE.replace(
    'assert "valid" in result.stdout', 'assert result.stdout.strip() == "valid"'
).replace(
    'assert "invalid" in result.stdout', 'assert result.stdout.strip() == "invalid"'
)


def test_positive_only_suite_passes_the_constant_stub():
    stub = constant_stdout_probe(POSITIVE_ONLY)
    assert stub is not None
    outcome = run_tests(
        {"tool/__init__.py": "", "tool/__main__.py": stub},
        {"tests/test_acceptance.py": POSITIVE_ONLY}, force_local=True)
    assert outcome.report.green
    assert constant_stdout_probe(WITH_NEGATIVE) is not None


def test_overlapping_labels_accept_an_always_invalid_stub_but_exact_output_does_not():
    stub = constant_stdout_probe(WITH_NEGATIVE)
    assert stub is not None
    files = {"tool/__init__.py": "", "tool/__main__.py": stub}
    vulnerable = run_tests(files, {"tests/test_acceptance.py": WITH_NEGATIVE}, force_local=True)
    exact = run_tests(files, {"tests/test_acceptance.py": WITH_EXACT_OUTPUT}, force_local=True)
    assert vulnerable.report.green
    assert not exact.report.green


def test_testauthor_retries_a_suite_that_passes_the_constant_stub():
    class Model:
        seed = 42

        def __init__(self):
            self.calls = []

        def complete(self, system, user, **kwargs):
            self.calls.append(kwargs)
            return Completion(POSITIVE_ONLY if len(self.calls) == 1 else WITH_EXACT_OUTPUT)

    model = Model()
    trace = Trace()
    ctx = Context(llm=model, trace=trace, mode="ollama",
                  budget=Budget(max_test_candidates=2), force_local_sandbox=True)
    result = make_testauthor(ctx)({"spec": {"request": "Print valid for good inputs and invalid for bad inputs."}})
    assert result["tests_frozen"] is True
    checks = [row for row in trace.rows if row.event == "constant-output check"]
    assert [check.extra["passed_stub"] for check in checks] == [True]
    assert model.calls[1]["temperature"] == ctx.budget.stall_temperature
    assert model.calls[1]["seed"] == 1043
