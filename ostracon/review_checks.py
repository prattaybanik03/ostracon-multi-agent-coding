"""Deterministic Reviewer error-assertion and fixture checks. Pure functions, no I/O.

Both are heuristics and say so. They exist to catch a specific, named failure
rather than to prove correctness:

    error assertion    no non-zero exit assertion appears despite an explicit
                       error status in the request; not a proof of full coverage
    hardcoded fixtures the implementation contains the tests' own input data,
                       which working code never needs to

Each returns the offending items, so the Reviewer can put them in the veto
reason and the results can show what was caught.
"""
from __future__ import annotations

import ast
import re

_NONZERO_EXIT = re.compile(r"returncode\s*(?:!=\s*0|==\s*[1-9]\d*|>\s*0)")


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


def untested_examples(spec: dict | None, tests: dict[str, str]) -> list[str]:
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
    if error_codes and not any(_NONZERO_EXIT.search(f) for f in funcs):
        origin = (f"the request states error exit status {sorted(error_codes)}" if request is not None
                  else f"an error example (exit status {sorted(error_codes)})")
        gaps.append(origin + " but no test asserts a non-zero exit code")
    return gaps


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


def _fixture_literals(spec: dict | None, tests: dict[str, str]) -> set[str]:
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


def hardcoded_fixtures(spec: dict | None, tests: dict[str, str],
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
