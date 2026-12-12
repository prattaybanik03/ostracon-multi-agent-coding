"""Executor parser: raw pytest text in, structured FailureReport out.

Every fixture is real pytest output shape.
A timeout and a crash are results, not exceptions.
"""
from ostracon.executor.parser import parse

FAILING = """\
..F..F...                                                                [100%]
=================================== FAILURES ===================================
tests/test_acceptance.py:41: AssertionError
=========================== short test summary info ============================
FAILED tests/test_acceptance.py::test_renames_by_glob - AssertionError: assert 'a.txt' == 'a.doc'
FAILED tests/test_acceptance.py::test_exit_code_on_bad_pattern - AssertionError: assert 0 == 2
2 failed, 7 passed in 0.42s
"""

GREEN = "......... [100%]\n9 passed in 0.31s\n"

IMPORT_ERROR = """\
==================================== ERRORS ====================================
ERROR tests/test_acceptance.py - ModuleNotFoundError: No module named 'tool'
!!!!!!!!!!!!!!!!!!! Interrupted: 1 error during collection !!!!!!!!!!!!!!!!!!!!!!
1 error in 0.08s
"""

NO_TESTS = "no tests ran in 0.01s\n"


def test_green():
    r = parse(GREEN, exit_code=0)
    assert r.green and r.passed == 9 and r.failed == 0


def test_passing_text_cannot_override_a_failed_runner_exit():
    for code in (1, 2, 4, 137, -9):
        result = parse(GREEN, exit_code=code)
        assert not result.green and result.passed == 0
        assert result.cases[0].kind == "crash"


def test_failures_are_itemised():
    r = parse(FAILING, exit_code=1)
    assert (r.passed, r.failed, r.total) == (7, 2, 9)
    assert not r.green
    assert r.cases[0].test_id == "tests/test_acceptance.py::test_renames_by_glob"
    assert r.cases[0].kind == "assertion"


def test_collection_error_is_a_result_not_a_crash():
    r = parse(IMPORT_ERROR, exit_code=2)
    assert r.failed == 1
    assert r.cases[0].kind == "collection"


def test_no_tests_collected_is_not_a_pass():
    r = parse(NO_TESTS, exit_code=5)
    assert not r.green
    assert r.cases[0].kind == "collection"


def test_timeout_is_reported_not_raised():
    r = parse("", exit_code=124, duration_s=60.0, timed_out=True)
    assert r.cases[0].kind == "timeout"
    assert not r.green


def test_crash_with_no_summary_line():
    r = parse("Segmentation fault (core dumped)\n", exit_code=139)
    assert r.cases[0].kind == "crash"


def test_two_runs_of_the_same_failure_share_a_fingerprint():
    assert parse(FAILING, 1).fingerprint() == parse(FAILING, 1).fingerprint()


UNHANDLED_NAME_ERROR = """\
Traceback (most recent call last):
  File "/work/tool/__main__.py", line 2, in <module>
    from tool.rename import rename_files
  File "/work/tool/rename.py", line 8, in rename_files
    sys.exit(1)
NameError: name 'sys' is not defined
"""

UNHANDLED_SYNTAX_ERROR = """\
  File "/work/tool/rename.py", line 12
    print(f'Renamed '{file}' to '{new_file}'')
                       ^
SyntaxError: invalid syntax
"""


def test_crash_message_captures_the_real_exception():
    """Regression test: a crash used to always say 'pytest exited N with no
    summary line', no matter what actually broke. The Developer could never
    learn the real reason, and every crash looked alike."""
    r = parse(UNHANDLED_NAME_ERROR, exit_code=1)
    assert r.cases[0].kind == "crash"
    assert r.cases[0].message == "NameError: name 'sys' is not defined"


def test_different_crashes_no_longer_share_a_fingerprint():
    """The actual property this fix exists for: two DIFFERENT real-model
    crashes (a missing import, then a broken f-string) used to hash to the
    exact same fingerprint, so the oscillation detector treated a genuinely
    different second attempt as 'no progress' and gave up on a fixable run."""
    a = parse(UNHANDLED_NAME_ERROR, exit_code=1)
    b = parse(UNHANDLED_SYNTAX_ERROR, exit_code=1)
    assert a.fingerprint() != b.fingerprint()


def test_unrecognisable_crash_falls_back_to_a_generic_message():
    r = parse("some output pytest does not normally produce\n", exit_code=3)
    assert r.cases[0].kind == "crash"
    assert "3" in r.cases[0].message


TRUNCATED = """FFF                                                                      [100%]
=================================== FAILURES ===================================
______________________ test_wordcount_with_nonexistent_file _____________________
tests/test_acceptance.py:14: in test_wordcount_with_nonexistent_file
    assert result.returncode == 1
E   AssertionError: assert 0 == 1
________________________ test_wordcount_with_empty_file ________________________
tests/test_acceptance.py:22: in test_wordcount_with_empty_file
    assert "0" in result.stdout
E   AssertionError: assert '0' in ''
=========================== short test summary info ============================
FAILED tests/test_acceptance.py::test_wordcount_with_nonexistent_file - Asser...
FAILED tests/test_acceptance.py::test_wordcount_with_empty_file
2 failed in 0.24s
"""


def test_truncated_summary_message_is_still_classified_as_assertion():
    report = parse(TRUNCATED, exit_code=1)
    assert [c.kind for c in report.cases] == ["assertion", "assertion"]
    assert report.cases[0].message == "AssertionError: assert 0 == 1"
    assert report.cases[1].message == "AssertionError: assert '0' in ''"


def test_a_deselected_test_means_the_suite_is_not_green():
    # A model-written pytest config with `-k` drops the failing test and leaves only passes.
    report = parse("1 passed, 1 deselected in 0.01s\n", exit_code=0)
    assert not report.green
    assert (report.passed, report.failed, report.total) == (1, 1, 2)
    assert report.cases[0].test_id == "<suite>" and "deselected" in report.cases[0].message


def test_a_count_word_the_parser_does_not_know_means_not_green():
    report = parse("1 passed, 1 rerun in 0.01s\n", exit_code=0)
    assert not report.green
    assert (report.passed, report.failed, report.total) == (1, 1, 2)
    assert "rerun" in report.cases[0].message


def test_warnings_do_not_change_a_green_result():
    assert parse("1 passed, 1 warning in 0.01s\n", exit_code=0).green
    assert parse("2 passed, 3 warnings in 0.01s\n", exit_code=0).green
