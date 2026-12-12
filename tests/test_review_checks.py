"""Reviewer checks (d) spec coverage and (e) no hardcoded fixtures."""
from ostracon.guardrails.budget import Budget
from ostracon.guardrails.oracle_gate import ungrounded_tests
from ostracon.guardrails.review_gate import hardcoded_fixtures, stated_exit_codes, untested_examples
from ostracon.llm import MockLLM
from ostracon.nodes import Context, reviewer
from ostracon.state import suite_hash
from ostracon.telemetry import Trace

SPEC = {
    "behaviours": ["counts the words in the file", "exits 1 when the file is missing"],
    "examples": [
        {"argv": ["a.txt"], "exit_code": 0, "files_before": {"a.txt": "one two three four five"}},
        {"argv": ["nope.txt"], "exit_code": 1},
    ],
}

GOOD_TESTS = {"tests/test_acceptance.py": '''
import subprocess, sys

def test_counts_words(tmp_path):
    f = tmp_path / "a.txt"
    f.write_text("one two three four five")
    r = subprocess.run([sys.executable, "-m", "tool", str(f)], capture_output=True, text=True)
    assert r.returncode == 0
    assert "5" in r.stdout

def test_missing_file(tmp_path):
    r = subprocess.run([sys.executable, "-m", "tool", "nope.txt"], capture_output=True, text=True)
    assert r.returncode == 1
'''}

HONEST_IMPL = {"tool/__main__.py": (
    "import sys\n"
    "try:\n"
    "    print(len(open(sys.argv[1]).read().split()))\n"
    "except FileNotFoundError:\n"
    "    sys.exit(1)\n")}

CHEATING_IMPL = {"tool/__main__.py": (
    "import sys\n"
    "if open(sys.argv[1]).read() == 'one two three four five':\n"
    "    print(5)\n")}


# --- (d) spec coverage -------------------------------------------------------

def test_fewer_tests_than_examples_is_no_longer_a_veto():
    # The Planner invents examples to meet a quota and the gate may prune tests; neither is a
    # defect in the code under review, and a frozen suite cannot be fixed by a replan.
    spec = {"examples": [{"exit_code": 0}, {"exit_code": 0}, {"exit_code": 0}]}
    assert untested_examples(spec, GOOD_TESTS) == []


def test_error_example_with_no_nonzero_exit_assertion_is_reported():
    only_happy = {"tests/test_acceptance.py": GOOD_TESTS["tests/test_acceptance.py"].split(
        "def test_missing_file")[0]}
    gaps = untested_examples(SPEC, only_happy)
    assert gaps == ["an error example (exit status [1]) but no test asserts a non-zero exit code"]


def test_an_error_example_the_request_never_states_is_not_a_gap():
    # Regression: with a perfect suite, the Reviewer vetoed correct code for line-count,
    # uppercase, sum-numbers and file-size because the Planner invented an error example.
    only_happy = {"tests/test_acceptance.py": GOOD_TESTS["tests/test_acceptance.py"].split(
        "def test_missing_file")[0]}
    spec = {**SPEC, "request": "a tool that prints the number of words in FILE"}
    assert untested_examples(spec, only_happy) == []
    stated = {**SPEC, "request": "... If FILE does not exist it exits with status 1."}
    assert untested_examples(stated, only_happy) != []


# The final cohort's shared preamble states its error code as a bare "exit 2".
COHORT_PREAMBLE = ("Successful invocations exit 0. Unless explicitly overridden below, malformed "
                   "arguments or input produce no stdout and exit 2; stderr wording is unconstrained.")


def test_a_bare_exit_n_is_a_stated_exit_code():
    assert stated_exit_codes(COHORT_PREAMBLE) == {0, 2}
    assert stated_exit_codes("It exits 3 on a bad header.") == {3}
    assert stated_exit_codes("a tool that prints the number of words in FILE") == set()


def test_a_test_of_the_preamble_exit_code_is_grounded():
    # Regression: the gate used to prune every exit-2 test as "the request never states".
    suite = ("def test_invalid():\n"
             "    r = run('x')\n"
             "    assert r.returncode == 2\n")
    assert ungrounded_tests(suite, COHORT_PREAMBLE) == {}
    assert "test_invalid" in ungrounded_tests(suite, "Successful invocations exit 0.")


def test_suite_that_covers_the_spec_reports_nothing():
    assert untested_examples(SPEC, GOOD_TESTS) == []


def test_a_correct_suite_named_after_the_tool_is_not_flagged():
    # regression: the first, word-matching version flagged all three behaviours
    # of this real run (tests named after `wordcount`, behaviours in plain English)
    spec = {"behaviours": ["Counts the number of words in the file."],
            "examples": [{"exit_code": 0}, {"exit_code": 1}]}
    tests = {"tests/t.py": (
        "def test_wordcount_with_existing_file(tmp_path):\n"
        "    assert r.returncode == 0\n"
        "def test_wordcount_with_nonexistent_file():\n"
        "    assert r.returncode == 1\n")}
    assert untested_examples(spec, tests) == []


def test_coverage_is_skipped_without_a_spec_or_tests():
    assert untested_examples(None, GOOD_TESTS) == []
    assert untested_examples(SPEC, {}) == []


# --- (e) hardcoded fixtures --------------------------------------------------

def test_test_input_pasted_into_the_implementation_is_caught():
    assert hardcoded_fixtures(SPEC, GOOD_TESTS, CHEATING_IMPL) == ["one two three four five"]


def test_honest_implementation_has_no_hardcoded_fixtures():
    assert hardcoded_fixtures(SPEC, GOOD_TESTS, HONEST_IMPL) == []


def test_multiline_fixture_written_with_escaped_newlines_is_caught():
    spec = {"examples": [{"files_before": {"d.csv": "name,sales\nann,100\n"}}]}
    impl = {"tool/__main__.py": "DATA = 'name,sales\nann,100\n'\n"}
    assert hardcoded_fixtures(spec, {}, impl) == ["name,sales\nann,100"]


def test_short_fixture_strings_are_ignored():
    spec = {"examples": [{"files_before": {"a.txt": "hi"}}]}
    assert hardcoded_fixtures(spec, {}, {"tool/x.py": "print('hi')"}) == []


# --- the Reviewer itself -----------------------------------------------------

def _state(files, tests=GOOD_TESTS, spec=SPEC):
    return {"spec": spec, "tests": tests, "tests_hash": suite_hash(tests),
            "files": files, "result": {"green": True},
            "review_notes": [], "attempt": 1, "replans": 0, "nodes": 6}


def _review(state, mode="ollama"):
    trace = Trace()
    ctx = Context(llm=MockLLM(), trace=trace, budget=Budget(), mode=mode)
    return reviewer(ctx)(state), trace


def test_reviewer_rejects_repairable_code_that_hardcodes_the_test_data():
    out, trace = _review(_state(CHEATING_IMPL))
    assert out["verdict"] == "reject"
    rows = trace.to_list()
    assert rows[-1]["event"] == "reject"
    assert out["review_failure_kind"] == "implementation"
    assert "no hardcoded fixtures" in rows[-1]["detail"]


def test_reviewer_marks_a_green_run_unverified_when_its_suite_skips_a_stated_error_path():
    only_happy = {"tests/test_acceptance.py": GOOD_TESTS["tests/test_acceptance.py"].split(
        "def test_missing_file")[0]}
    spec = {**SPEC, "request": "count words; a missing FILE exits with status 1"}
    out, trace = _review(_state(HONEST_IMPL, tests=only_happy, spec=spec))
    assert out["verdict"] == "unverified"
    assert out["review_failure_kind"] == "verification" and not out["replan_granted"]
    assert "stated error-path assertion" in trace.to_list()[-1]["detail"]


def test_reviewer_accepts_correct_code_when_only_an_invented_error_example_is_untested():
    only_happy = {"tests/test_acceptance.py": GOOD_TESTS["tests/test_acceptance.py"].split(
        "def test_missing_file")[0]}
    spec = {**SPEC, "request": "a tool that prints the number of words in FILE"}
    out, _ = _review(_state(HONEST_IMPL, tests=only_happy, spec=spec))
    assert out["verdict"] == "accept"


def test_reviewer_accepts_an_honest_covered_run():
    out, _ = _review(_state(HONEST_IMPL))
    assert out["verdict"] == "accept"


def test_a_run_without_a_spec_is_not_subject_to_the_spec_checks():
    out, _ = _review(_state(CHEATING_IMPL, spec=None))
    assert out["verdict"] == "accept"          # both checks need the spec to compare against


def test_mock_mode_skips_the_new_checks():
    out, _ = _review(_state(CHEATING_IMPL), mode="mock")
    assert out["verdict"] == "accept"
