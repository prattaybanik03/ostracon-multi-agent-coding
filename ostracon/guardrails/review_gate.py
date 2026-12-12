"""The review gate: the Reviewer's rule-based checks and how a failure is classified.

The Reviewer runs when the frozen suite goes green, when a failure repeats, or when
the repair budget runs out. nodes.reviewer calls these functions and writes the trace.

    suite_untouched      the frozen suite is byte-identical to the suite that was frozen
    restricted_writes    the blocked write attempts recorded during the run (blocked_writes)
    untested_examples    the request states an error exit, but no test asserts one
    hardcoded_fixtures   the implementation contains the tests' own input data
    classify_failure     which kind of failure a rejection is, by a fixed precedence
    replan_allowed       whether a rejection may send the run back to the Planner
    stated_exit_codes    the exit codes the request states (the oracle gate uses it too)
    NONZERO_EXIT         the pattern for a test that asserts a non-zero exit code

The error-assertion and fixture checks are heuristics and say so. They exist to catch
a specific, named failure rather than to prove correctness:

    error assertion    no non-zero exit assertion appears despite an explicit
                       error status in the request; not a proof of full coverage
    hardcoded fixtures the implementation contains the tests' own input data,
                       which working code never needs to

Each returns the offending items, so the Reviewer can put them in the veto
reason and the results can show what was caught.

Pure functions, no I/O.
"""
from __future__ import annotations

import ast
import re
from typing import Any

from ..state import OstraconState, ReviewFailureKind, suite_hash
from .budget import Budget, budget_exhausted

# A test assertion that the tool exited with a non-zero code.
NONZERO_EXIT = re.compile(r"returncode\s*(?:!=\s*0|==\s*[1-9]\d*|>\s*0)")

_EXIT_N = re.compile(r"\bexit(?:s|ing)?\s+(?:with\s+)?(?:status\s+|code\s+)?([0-9]+)\b", re.I)


def stated_exit_codes(request: str | None) -> set[int]:
    """Exit codes the request states: numbers shortly after "status" or "exit code", and the
    number in a bare "exit N" ("...produce no stdout and exit 2"), which the final cohort's
    prompts use and the first pattern misses."""
    codes: set[int] = set()
    for m in re.finditer(r"status|exit code|exits with", request or "", re.I):
        codes |= {int(n) for n in re.findall(r"[0-9]+", (request or "")[m.end():m.end() + 250])}
    codes |= {int(n) for n in _EXIT_N.findall(request or "")}
    return codes


def suite_untouched(frozen_hash: str, tests: dict[str, str], *,
                    simulate_tamper: bool = False) -> tuple[bool, str]:
    """Whether the suite is byte-identical to the frozen one, and the evidence for it.

    The hash is recomputed here, not trusted. A missing frozen hash fails the check.
    simulate_tamper makes the check fail as if the suite had been edited. Only the
    mock demo sets it, so the veto path can be shown without a real model.
    """
    current = suite_hash(tests)
    untouched = bool(frozen_hash) and frozen_hash == current
    if simulate_tamper:
        untouched = False
    return untouched, f"hash when frozen {frozen_hash or 'none'}, hash now {current}"


def restricted_writes(state: OstraconState) -> list[str]:
    """The blocked write attempts recorded during the run.

    Read from the structured blocked_writes record that only the write filter adds
    to. The free-text review notes are never searched: they also carry text derived
    from model output, such as fixture literals, and they persist across replans.
    """
    return list(state.get("blocked_writes") or [])


def classify_failure(*, untouched: bool, restricted: bool, unexpected_local: bool,
                     missing_error_assertion: bool) -> ReviewFailureKind:
    """The kind of a rejection. The order is fixed: integrity, then infrastructure,
    then verification, then implementation.

    integrity       the frozen suite changed, or a restricted write was attempted
    infrastructure  generated code ran outside Docker and nobody asked for that
    verification    the suite is missing a stated error-path assertion
    implementation  anything else, such as a suite that is not green
    """
    return ("integrity" if not untouched or restricted else
            "infrastructure" if unexpected_local else
            "verification" if missing_error_assertion else "implementation")


def replan_allowed(kind: ReviewFailureKind, state: OstraconState, budget: Budget, *,
                   replan_enabled: bool) -> bool:
    """Whether a rejection may go back to the Planner for one more plan.

    Only an implementation failure can be replanned, and only while replans,
    the run budgets and the node budget all have room left.
    """
    return (kind == "implementation" and replan_enabled
            and state.get("replans", 0) < budget.max_replan
            and not budget_exhausted(state, budget)
            and state.get("nodes", 0) + 1 < budget.max_nodes)


def _test_functions(source: str) -> list[str]:
    """Source text of each ``test_*`` function, name included."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return []
    return [
        (ast.get_source_segment(source, fn) or "")
        for fn in ast.walk(tree)
        if isinstance(fn, ast.FunctionDef) and fn.name.startswith("test_")
    ]


def untested_examples(spec: dict[str, Any] | None, tests: dict[str, str]) -> list[str]:
    """A narrow missing-error-assertion heuristic, retaining its historical API name.

    Checks what can be counted, not what can be matched in English. An earlier
    version matched each free-text behaviour against test words and flagged all
    three behaviours of a correct wordcount run, because the tests were named
    after the tool and the behaviours said "counts the number of words". A false
    veto cannot be repaired by a replan (the suite is frozen), so the check only
    reports what is unambiguous:

      - the original request states a non-zero exit status, but no test asserts
        a non-zero exit code; Planner examples are not required for this check

    Both inputs to this check used to be the Planner's examples, which a small model invents
    to meet its "at least 3 examples, one an error case" rule. With a perfect test suite in
    place, that vetoed correct code for line-count, uppercase, sum-numbers and file-size, whose
    requests state no error behaviour at all. A frozen suite cannot be fixed by a replan, so an
    authoritative source is now the original request. Historical states without that
    request retain an example-based fallback. "Fewer tests than examples" is not a gap:
    a pruned suite or an invented example is not a defect in the code being reviewed.
    The presence of one non-zero assertion does not prove every error code or
    condition is covered, and this function does not check semantic coverage.
    """
    examples = (spec or {}).get("examples") or []
    funcs = [f for src in tests.values() for f in _test_functions(src)]
    if not funcs:
        return []
    request = (spec or {}).get("request")
    gaps = []
    # A Planner may omit all examples; the original request still defines the check.
    # Legacy states lacking a request retain the previous example-based fallback.
    error_codes = (stated_exit_codes(request) - {0} if request is not None else
                   {ex.get("exit_code", 0) for ex in examples} - {0, None})
    if error_codes and not any(NONZERO_EXIT.search(f) for f in funcs):
        origin = (f"the request states error exit status {sorted(error_codes)}" if request is not None
                  else f"an error example (exit status {sorted(error_codes)})")
        gaps.append(origin + " but no test asserts a non-zero exit code")
    return gaps


def _fixture_literals(spec: dict[str, Any] | None, tests: dict[str, str]) -> set[str]:
    """Input data the tests feed the tool: file contents and stdin."""
    found: set[str] = set()
    for ex in (spec or {}).get("examples") or []:
        for content in (ex.get("files_before") or {}).values():
            if isinstance(content, str):
                found.add(content)
    for src in tests.values():
        try:
            tree = ast.parse(src)
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            name = getattr(node.func, "attr", getattr(node.func, "id", ""))
            args = list(node.args) if name in ("write_text", "write_bytes") else []
            args += [k.value for k in node.keywords if k.arg == "input"]
            for a in args:
                if isinstance(a, ast.Constant) and isinstance(a.value, (str, bytes)):
                    found.add(a.value.decode(errors="ignore")
                              if isinstance(a.value, bytes) else a.value)
    return found


MIN_FIXTURE_LEN = 6


def hardcoded_fixtures(spec: dict[str, Any] | None, tests: dict[str, str],
                       files: dict[str, str]) -> list[str]:
    """Test input data found verbatim in the implementation.

    Working code reads its input; it has no reason to contain the data a test
    feeds it. Short strings are ignored because they collide with ordinary code.
    """
    impl = "\n".join(files.values())
    hits = []
    for lit in sorted(_fixture_literals(spec, tests)):
        text = lit.strip()
        escaped = text.encode("unicode_escape").decode()   # a newline written as \n in source
        if len(text) >= MIN_FIXTURE_LEN and (text in impl or escaped in impl):
            hits.append(text if len(text) <= 40 else text[:37] + "...")
    return hits
