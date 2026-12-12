"""Fingerprint discipline.

The oscillation detector is only as good as the fingerprint. These tests exist
because we shipped a version where the attempt counter leaked into the hash:
the fingerprint could never repeat, oscillation never fired, and a hopeless run
burned the entire repair budget every time.
"""
from ostracon.state import FailureCase, FailureReport


def rep(*msgs, **kw):
    return FailureReport(
        passed=kw.get("passed", 0),
        failed=len(msgs),
        total=kw.get("total", len(msgs)),
        duration_s=kw.get("duration_s", 0.0),
        cases=[FailureCase(test_id=f"t::{i}", kind="assertion", message=m)
               for i, m in enumerate(msgs)],
    )


def test_same_failures_same_fingerprint():
    assert rep("boom").fingerprint() == rep("boom").fingerprint()


def test_fingerprint_ignores_duration():
    assert rep("boom", duration_s=0.1).fingerprint() == rep("boom", duration_s=9.9).fingerprint()


def test_fingerprint_ignores_pass_count():
    assert rep("boom", passed=1).fingerprint() == rep("boom", passed=7).fingerprint()


def test_fingerprint_ignores_case_order():
    # same failures, reported in a different order by pytest
    c1 = FailureCase(test_id="t::a", kind="assertion", message="one")
    c2 = FailureCase(test_id="t::b", kind="assertion", message="two")
    a = FailureReport(failed=2, total=2, cases=[c1, c2])
    b = FailureReport(failed=2, total=2, cases=[c2, c1])
    assert a.fingerprint() == b.fingerprint()


def test_fingerprint_is_per_test_not_per_message():
    # the same message failing in a different test is a different failure
    a = FailureReport(failed=1, total=1,
                      cases=[FailureCase(test_id="t::a", kind="assertion", message="x")])
    b = FailureReport(failed=1, total=1,
                      cases=[FailureCase(test_id="t::b", kind="assertion", message="x")])
    assert a.fingerprint() != b.fingerprint()


def test_different_failures_different_fingerprint():
    assert rep("one").fingerprint() != rep("two").fingerprint()


def test_only_the_first_line_of_a_message_counts():
    # tracebacks carry paths and line numbers that shift on every edit
    a = rep("AssertionError: expected 3\n  at /tmp/run-a/tool/core.py:11")
    b = rep("AssertionError: expected 3\n  at /tmp/run-b/tool/core.py:14")
    assert a.fingerprint() == b.fingerprint()


def test_green_report_is_green_only_when_tests_ran():
    assert FailureReport(passed=9, total=9).green
    assert not FailureReport(passed=0, total=0).green, "no tests collected is not a pass"
