"""The Test Author's empty-tool check prunes vacuous tests instead of discarding the suite.

Why: a suite used to be rejected when one or two tests passed on an empty tool (for example
"prints nothing on error"), or when the stdout-only rule flagged `assert r.stdout == ""`, which
is a correct test of a stated behaviour.
A test that passes on an empty tool is weak, not wrong; a correct tool passes it too.
"""
from ostracon.guardrails.oracle_gate import (
    assess_empty_tool_run,
    prune_tests,
    stdout_only_error_tests,
    suite_test_names,
)
from ostracon.state import FailureCase, FailureReport

SUITE = '''import subprocess, sys

def run(*a):
    return subprocess.run([sys.executable, "-m", "tool", *a], capture_output=True, text=True)

def test_counts():
    assert run("a").stdout.strip() == "3"

def test_blank():
    assert run("b").stdout.strip() == "0"

def test_sorted():
    assert run("c").stdout.strip() == "x"

def test_nothing_on_error():
    r = run("nope")
    assert r.stdout == ""
'''


def report(failing, total, passed=None, kind="assertion"):
    cases = [FailureCase(test_id=f"tests/test_acceptance.py::{n}", kind=kind, message="m")
             for n in failing]
    return FailureReport(passed=total - len(failing) if passed is None else passed,
                         failed=len(failing), total=total, cases=cases)


def test_a_suite_where_every_test_fails_is_valid_and_untouched():
    names = suite_test_names(SUITE)
    verdict, src, dropped, _ = assess_empty_tool_run(SUITE, report(names, len(names)))
    assert (verdict, src, dropped) == ("valid", SUITE, {})


def test_a_vacuous_test_is_pruned_and_the_rest_survive():
    verdict, src, dropped, _ = assess_empty_tool_run(
        SUITE, report(["test_counts", "test_blank", "test_sorted"], 4))
    assert verdict == "pruned"
    assert dropped == {"test_nothing_on_error": "passes on an empty tool"}
    assert suite_test_names(src) == ["test_counts", "test_blank", "test_sorted"]
    compile(src, "suite", "exec")                      # still valid Python
    assert "def run(" in src                           # helpers are kept


def test_too_little_discriminating_is_invalid_not_pruned():
    verdict, _, dropped, why = assess_empty_tool_run(SUITE, report(["test_counts"], 4))
    assert verdict == "invalid" and "1 of 4" in why and len(dropped) == 3


def test_tests_that_error_out_make_the_suite_invalid():
    verdict, _, _, why = assess_empty_tool_run(
        SUITE, report(["test_counts", "test_blank"], 4, kind="error"))
    assert verdict == "invalid" and "error out" in why


def test_an_empty_run_is_invalid():
    verdict, _, _, why = assess_empty_tool_run("x = 1\n", FailureReport())
    assert verdict == "invalid" and "no tests" in why


def test_asserting_empty_stdout_for_an_error_is_no_longer_flagged():
    src = '''
def test_missing_file():
    r = run("nope")
    assert r.returncode == 2 and r.stdout == ""

def test_missing_file_again():
    r = run("nope")
    assert r.returncode != 0
    assert not r.stdout
'''
    assert stdout_only_error_tests(src) == []


def test_expecting_an_error_message_on_stdout_is_still_flagged():
    src = '''
def test_missing_file():
    r = run("nope")
    assert r.returncode == 1
    assert "not found" in r.stdout
'''
    assert stdout_only_error_tests(src) == ["test_missing_file"]


def test_a_flagged_test_is_pruned_with_its_reason():
    suite = SUITE + '''
def test_error_text():
    r = run("nope")
    assert r.returncode == 2
    assert "missing" in r.stdout
'''
    names = suite_test_names(suite)
    verdict, src, dropped, _ = assess_empty_tool_run(suite, report(names, len(names)))
    assert verdict == "pruned"
    assert dropped == {"test_error_text": "expects text on stdout for an error case"}
    assert "test_error_text" not in suite_test_names(src)


def test_pruning_removes_decorators_with_the_function():
    src = ("import pytest\n\n@pytest.mark.slow\ndef test_a():\n    assert 1\n\n"
           "def test_b():\n    assert 1\n")
    out = prune_tests(src, {"test_b"})
    assert "slow" not in out and suite_test_names(out) == ["test_b"]


def test_unparseable_source_has_no_tests():
    assert suite_test_names("def (") == []


def test_error_stream_heuristic_keeps_different_cli_calls_separate():
    src = '''def test_preserved_state():
    r = run("remove")
    assert r.returncode == 5
    assert r.stdout == ""
    r = run("report")
    assert r.returncode == 0
    assert r.stdout == "widget 5"
'''
    assert stdout_only_error_tests(src) == []


def test_explicit_stdout_requirement_overrides_error_stream_convention():
    src = '''def test_cycle():
    r = run("cycle")
    assert r.returncode == 2
    assert r.stdout == "CYCLE"
'''
    assert stdout_only_error_tests(src) == ["test_cycle"]
    assert stdout_only_error_tests(src, "For a cycle, print CYCLE on standard output and exit 2.") == []


def _node_run(monkeypatch, suite_text, reports, finish=""):
    import json as _json
    from types import SimpleNamespace

    from ostracon.guardrails import sandbox
    from ostracon.guardrails.budget import Budget
    from ostracon.llm import Completion
    from ostracon.nodes import Context
    from ostracon.nodes import testauthor as make_testauthor
    from ostracon.telemetry import Trace

    class Model:
        def __init__(self):
            self.n = 0

        def complete(self, system, user, **kw):
            self.n += 1
            return Completion(suite_text, finish=finish)

    seen = []

    def run_tests(**kw):
        seen.append(kw["tests"]["tests/test_acceptance.py"])
        return SimpleNamespace(report=reports.pop(0), contained=True)

    monkeypatch.setattr(sandbox, "run_tests", run_tests)
    ctx = Context(llm=Model(), trace=Trace(), mode="ollama",
                  budget=Budget(max_test_candidates=2))
    return make_testauthor(ctx)({"spec": {"summary": "x"}}), ctx, seen, _json


def test_the_node_freezes_the_pruned_suite_after_rechecking_it(monkeypatch):
    three = ["test_counts", "test_blank", "test_sorted"]
    final, ctx, seen, _ = _node_run(monkeypatch, SUITE, [report(three, 4), report(three, 3)])
    assert final["tests_frozen"] is True
    assert suite_test_names(final["tests"]["tests/test_acceptance.py"]) == three
    assert len(seen) == 2 and seen[0] == SUITE.strip()   # as written, then as pruned
    assert ctx.llm.n == 1                                  # one candidate was enough
    check = [r for r in ctx.trace.rows if r.event == "empty-tool check"][0]
    assert check.extra["valid"] is True
    assert check.extra["pruned"] == {"test_nothing_on_error": "passes on an empty tool"}


def test_testauthor_records_provider_and_preview_truncation_separately(monkeypatch):
    padded = SUITE + "\n# " + "x" * 2100
    names = ["test_counts", "test_blank", "test_sorted", "test_nothing_on_error"]
    _, ctx, _, _ = _node_run(monkeypatch, padded, [report(names, 4)], finish="length")
    written = next(row for row in ctx.trace.rows if row.event == "suite written")
    assert written.extra["finish_reason"] == "length"
    assert written.extra["model_output_truncated"] is True
    assert written.extra["model_output_chars"] == len(padded)
    assert len(written.extra["model_output"]) == 2000


def test_a_pruned_suite_that_still_passes_on_an_empty_tool_is_not_frozen(monkeypatch):
    three = ["test_counts", "test_blank", "test_sorted"]
    bad_again = report(["test_counts", "test_blank"], 3)       # one more passes after pruning
    final, ctx, _, _ = _node_run(monkeypatch, SUITE,
                                 [report(three, 4), bad_again, report(three, 4), bad_again])
    assert final["tests_frozen"] is False
    assert "test validation" in final["halt_reason"]


# The 30 Oct live run: a one-line request, a suite of three, one test (exit 1 on a missing
# directory) grounded in nothing the request says.
SHORT_REQUEST = "A tool that gives me the name of all the files starting with a in a folder"
SHORT_SUITE = '''import subprocess, sys

def run(*a):
    return subprocess.run([sys.executable, "-m", "tool", *a], capture_output=True, text=True)

def test_lists_a_files(tmp_path):
    (tmp_path / "afile.txt").touch()
    (tmp_path / "bfile.txt").touch()
    r = run(str(tmp_path))
    assert r.returncode == 0
    assert "afile.txt" in r.stdout

def test_lists_another_a_file(tmp_path):
    (tmp_path / "anotherfile.txt").touch()
    r = run(str(tmp_path))
    assert r.returncode == 0
    assert "anotherfile.txt" in r.stdout

def test_exits_with_code_1_if_directory_does_not_exist():
    r = run("/nonexistent/directory")
    assert r.returncode == 1
    assert "directory does not exist" in r.stderr
'''


def test_a_short_request_can_keep_two_tests():
    from ostracon.guardrails.oracle_gate import min_kept_tests
    names = suite_test_names(SHORT_SUITE)
    verdict, src, dropped, _ = assess_empty_tool_run(SHORT_SUITE, report(names, 3), SHORT_REQUEST)
    assert verdict == "pruned"
    assert list(dropped) == ["test_exits_with_code_1_if_directory_does_not_exist"]
    assert suite_test_names(src) == ["test_lists_a_files", "test_lists_another_a_file"]
    assert min_kept_tests(SHORT_REQUEST) == 2


def test_a_detailed_request_still_needs_three():
    from ostracon.guardrails.oracle_gate import min_kept_tests
    long_request = SHORT_REQUEST + " " + "and print each name on its own line, " * 6
    assert min_kept_tests(long_request) == 3
    names = suite_test_names(SHORT_SUITE)
    verdict, *_ = assess_empty_tool_run(SHORT_SUITE, report(names, 3), long_request)
    assert verdict == "invalid"
    assert min_kept_tests(None) == 3 and min_kept_tests("") == 3


def test_a_short_request_still_cannot_keep_one_test():
    names = suite_test_names(SHORT_SUITE)
    verdict, *_ = assess_empty_tool_run(SHORT_SUITE, report(names[:1], 3), SHORT_REQUEST)
    assert verdict == "invalid"
