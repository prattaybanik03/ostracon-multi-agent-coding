"""Raw pytest output -> structured FailureReport.

It needs no model and no Docker: everything here is testable
against saved pytest output stored in tests/fixtures/.

Design rule: a timeout and a crash are *results*, not exceptions. A run that
raises loses the data about why it failed, and failure analysis needs that
data.
"""
from __future__ import annotations

import re

from ..state import FailureCase, FailureReport

# The final summary line only: "3 failed, 6 passed in 0.42s" / "1 error in 0.08s".
# Anchoring on "in <n>s" matters: "Interrupted: 1 error during collection" also
# contains "1 error" and double-counted it before this was pinned down.
_SUMMARY_LINE = re.compile(
    r"^.*?\b\d+ (?:passed|failed|errors?|skipped|xfailed|xpassed)\b.*?\bin \d+(?:\.\d+)?s.*$", re.M
)
_COUNTS = re.compile(r"(\d+) (passed|failed|errors|error|skipped|xfailed|xpassed)")
# Every "<n> <word>" count on the summary line. A count that is not a known outcome or a
# warning (`deselected`, or a word some plugin adds) means not every frozen test ran and
# passed, so it counts as a failure.
_ANY_COUNT = re.compile(r"(\d+) ([A-Za-z]+)")
_KNOWN_WORDS = frozenset({"passed", "failed", "error", "errors", "skipped", "xfailed", "xpassed",
                          "warning", "warnings"})
# "FAILED tests/test_acceptance.py::test_renames_by_glob - AssertionError: ..."
_SHORT = re.compile(r"^(FAILED|ERROR)\s+(\S+?)(?:\s+-\s+(.*))?$", re.M)
# "tests/test_acceptance.py:41: AssertionError"
_LOC = re.compile(r"^(\S+\.py):(\d+): (\w+)", re.M)
# The actual reason for a crash that produced no pytest summary line at all:
# a bare exception line from an unhandled traceback, or a segfault/fatal-error
# banner. Deliberately no capturing group, so findall returns whole matches.
_CRASH_REASON = re.compile(
    r"^\w+(?:Error|Exception): .*$|^Segmentation fault.*$|^Fatal Python error: .*$",
    re.M,
)


# "_____ test_name _____" header of a section in pytest's FAILURES block
_SECTION = re.compile(r"^_{2,} (.+?) _{2,}$", re.M)
# the first "E   AssertionError: ..." line inside that section
_E_LINE = re.compile(r"^E\s+(\S.*)$", re.M)


def _failure_details(raw: str) -> dict[str, str]:
    """Map test name -> first ``E`` line of its failure section.

    pytest cuts the one-line summary to the terminal width, and a long test
    name leaves almost no room for the message: ``Asser...``. Classifying from
    that text mislabels an assertion failure as an error, so the full reason is
    read from the test's own section instead.
    """
    marks = list(_SECTION.finditer(raw))
    details: dict[str, str] = {}
    for i, m in enumerate(marks):
        end = marks[i + 1].start() if i + 1 < len(marks) else len(raw)
        e = _E_LINE.search(raw[m.end():end])
        if e:
            details[m.group(1).strip()] = e.group(1).strip()
    return details


def _kind(message: str) -> str:
    m = message.lower()
    if "assert" in m:
        return "assertion"
    if "timeout" in m:
        return "timeout"
    if "collection" in m or "importerror" in m or "modulenotfounderror" in m:
        return "collection"
    return "error"


def parse(
    raw: str,
    exit_code: int = 1,
    duration_s: float = 0.0,
    timed_out: bool = False,
) -> FailureReport:
    """Parse `pytest -q --tb=short` output.

    exit_code follows pytest's convention: 0 all passed, 1 tests failed,
    2 interrupted, 4 usage error, 5 no tests collected.
    """
    if timed_out:
        return FailureReport(
            passed=0,
            failed=1,
            total=1,
            duration_s=duration_s,
            raw=raw,
            cases=[FailureCase(
                test_id="<suite>",
                kind="timeout",
                message=f"suite exceeded the wall-clock limit after {duration_s:.1f}s",
            )],
        )

    summary_lines = _SUMMARY_LINE.findall(raw)
    summary = summary_lines[-1] if summary_lines else ""
    counts = {k: 0 for k in ("passed", "failed", "error", "errors", "skipped", "xfailed", "xpassed")}
    for n, word in _COUNTS.findall(summary):
        counts[word] += int(n)
    errors = counts["error"] + counts["errors"]
    unknown = [(int(n), word) for n, word in _ANY_COUNT.findall(summary)
               if word not in _KNOWN_WORDS and int(n) > 0]

    cases: list[FailureCase] = []
    details = _failure_details(raw)
    for outcome, test_id, message in _SHORT.findall(raw):
        message = (message or "").strip()
        if not message or message.endswith("..."):
            message = details.get(test_id.split("::")[-1], message)
        cases.append(FailureCase(
            test_id=test_id,
            kind="error" if outcome == "ERROR" and _kind(message) == "assertion" else _kind(message),
            message=message or "no message captured",
        ))

    # attach the first file:line we can find to each case, best effort
    locs = _LOC.findall(raw)
    for case, loc in zip(cases, locs, strict=False):
        case.file, case.line = loc[0], int(loc[1])
    cases += [FailureCase(test_id="<suite>", kind="collection",
                          message=f"pytest reported {n} {word}: every frozen test must run and pass")
              for n, word in unknown]

    not_run = sum(n for n, _ in unknown)
    failed = counts["failed"] + errors + not_run
    total = counts["passed"] + failed + counts["skipped"] + counts["xfailed"] + counts["xpassed"]

    # a crash produces no summary line at all. Two different crashes must not
    # collapse into the same fingerprint: the Developer can never learn what
    # broke, and the oscillation detector can't tell a fixed bug from a new
    # one, so a genuinely different second attempt looks identical to the
    # first and gets discarded as "no progress" when it might not be.
    if total == 0 and exit_code not in (0, 5):
        reasons = _CRASH_REASON.findall(raw)
        detail = reasons[-1].strip() if reasons else f"exited {exit_code} with no summary line"
        return FailureReport(
            passed=0, failed=1, total=1, duration_s=duration_s, raw=raw,
            cases=[FailureCase(
                test_id="<suite>",
                kind="crash",
                message=detail,
            )],
        )

    if exit_code == 5:
        return FailureReport(
            passed=0, failed=1, total=1, duration_s=duration_s, raw=raw,
            cases=[FailureCase(
                test_id="<suite>",
                kind="collection",
                message="no tests collected",
            )],
        )

    if failed and not cases:
        cases = [FailureCase(
            test_id="<unparsed>", kind="error",
            message="failures reported but no FAILED lines found; run with -q --tb=short",
        )]

    if exit_code != 0 and failed == 0:
        return FailureReport(
            passed=0, failed=1, total=1, duration_s=duration_s, raw=raw,
            cases=[FailureCase(test_id="<suite>", kind="crash",
                               message=f"pytest exited {exit_code} despite a passing summary")],
        )

    return FailureReport(
        passed=counts["passed"],
        failed=failed,
        total=total,
        duration_s=duration_s,
        cases=cases,
        raw=raw,
    )
