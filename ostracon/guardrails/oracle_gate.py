"""The oracle gate: is a candidate test suite fit to freeze?

The Test Author's suite is the only judge of the Developer's code, so it is checked
before it is frozen. The suite is run against an empty tool, and every test must fail
there on an assertion. This module judges that run. The I/O (running the suite in the
sandbox) stays in nodes.testauthor, which calls these functions with the results.

    assess_empty_tool_run   keep, prune or reject a suite from its run on an empty tool
    ungrounded_tests        tests that expect an exit code or text the request never states
    stdout_only_error_tests error-case tests that expect text on stdout, never on stderr
    constant_stdout_probe   a constant-output tool the suite must not pass
    stated_exit_codes       the exit codes the request states (the Reviewer uses it too)

All are heuristics. They miss some bad tests and can flag a good one.
Pure functions, no I/O.
"""
from __future__ import annotations

import ast
import re
from typing import TypedDict

from ..state import FailureReport

# A runnable no-op tool. The suite runs against it before it is frozen, so a missing
# module cannot make an error test pass.
EMPTY_TOOL: dict[str, str] = {"tool/__init__.py": "", "tool/__main__.py": ""}


class _AssertGroup(TypedDict):
    """The assertions on one result variable, between two assignments to it."""
    error: bool
    stderr: bool
    stdout: list[ast.expr]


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


def ungrounded_tests(source: str, request: str | None) -> dict[str, str]:
    """Tests that expect something the request never states: {name: reason}.

    A test is ungrounded if it asserts a non-zero exit code the request does not mention, or
    expects a string (3+ characters) that appears neither in the request nor anywhere else in the
    suite (for example in the input data the test writes). It is a heuristic: it misses some
    ungrounded tests and can flag a good one.
    """
    if not request:
        return {}
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return {}
    stated = stated_exit_codes(request)
    flat_request = " ".join(request.split())
    out: dict[str, str] = {}
    for fn in tree.body:
        if not (isinstance(fn, ast.FunctionDef) and fn.name.startswith("test_")):
            continue
        for node in ast.walk(fn):
            if not isinstance(node, ast.Compare):
                continue
            parts = [node.left, *node.comparators]
            for a, op, b in zip(parts, node.ops, parts[1:], strict=False):
                for x, y in ((a, b), (b, a)):
                    if (isinstance(op, ast.Eq) and isinstance(y, ast.Constant)
                            and isinstance(y.value, int) and not isinstance(y.value, bool)
                            and y.value != 0
                            and "returncode" in (ast.get_source_segment(source, x) or "")
                            and y.value not in stated):
                        out.setdefault(fn.name, f"expects exit status {y.value}, which the "
                                                "request never states")
                if isinstance(op, (ast.Eq, ast.In)):
                    for x in (a, b):
                        if not (isinstance(x, ast.Constant) and isinstance(x.value, str)):
                            continue
                        for piece in x.value.replace(chr(9), chr(10)).split(chr(10)):
                            text = " ".join(piece.split())
                            if (len(text) >= 3 and text not in flat_request
                                    and source.count(piece.strip()) < 2):
                                out.setdefault(fn.name, f"expects {text[:40]!r}, which the "
                                                        "request never states")
    return out


_NONZERO_EXIT = re.compile(r"returncode\s*(?:!=\s*0|==\s*[1-9]\d*|>\s*0)")
# Checking that stdout is EMPTY is correct for an error case ("prints nothing to standard
# output and exits with status 2" is a common stated behaviour). Only a test that expects
# something ON stdout for an error is wrong, because a correct tool reports errors on stderr.
_EMPTY_STDOUT = re.compile(
    r"""\.stdout(?:\.strip\(\))?\s*==\s*(?:""|'')"""
    r"""|\bnot\s+\w+\.stdout\b"""
    r"""|len\(\s*\w+\.stdout\s*\)\s*==\s*0""")


def stdout_only_error_tests(source: str, request: str | None = None) -> list[str]:
    """Names of tests that check an error exit code and expect text on stdout, never stderr.

    A well-behaved CLI reports errors on stderr, so a test that wants an error message on
    stdout fails a correct implementation. Tests that only assert stdout is empty are fine and
    are not flagged. Unparseable source returns []: the empty-tool check rejects it anyway.
    """
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return []
    bad: list[str] = []
    # This heuristic handles straight-line assertions and result reassignment.
    # Do not combine an error from one call with output from a later success.
    for fn in tree.body:
        if not isinstance(fn, ast.FunctionDef) or not fn.name.startswith("test_"):
            continue
        versions: dict[str, int] = {}
        groups: dict[tuple[str, int], _AssertGroup] = {}
        for statement in fn.body:
            if isinstance(statement, (ast.Assign, ast.AnnAssign)):
                targets = statement.targets if isinstance(statement, ast.Assign) else [statement.target]
                for target in targets:
                    if isinstance(target, ast.Name):
                        versions[target.id] = versions.get(target.id, 0) + 1
            if not isinstance(statement, ast.Assert):
                continue
            text = ast.unparse(statement.test)
            variables = {n.value.id for n in ast.walk(statement.test)
                         if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name)
                         and n.attr in ("returncode", "stdout", "stderr")}
            for variable in variables:
                group = groups.setdefault((variable, versions.get(variable, 0)),
                                          {"error": False, "stderr": False, "stdout": []})
                prefix = rf"\b{re.escape(variable)}\."
                if re.search(prefix + _NONZERO_EXIT.pattern, text):
                    group["error"] = True
                if re.search(prefix + "stderr", text):
                    group["stderr"] = True
                if re.search(prefix + "stdout", _EMPTY_STDOUT.sub("", text)):
                    group["stdout"].append(statement.test)
        for group in groups.values():
            if not group["error"] or group["stderr"]:
                continue
            for assertion in group["stdout"]:
                literals = [n.value.strip() for n in ast.walk(assertion)
                            if isinstance(n, ast.Constant) and isinstance(n.value, str)
                            and n.value.strip()]
                sentences = re.split(r"[.!?;\n]", request or "")
                explicit_stdout = any(
                    re.search(r"\bstdout\b|standard output", sentence, re.I)
                    and any(literal in sentence for literal in literals)
                    for sentence in sentences)
                if not explicit_stdout:
                    bad.append(fn.name)
                    break
            if fn.name in bad:
                break
    return bad


# A suite is kept after pruning only if enough of it still discriminates.
MIN_KEPT_TESTS = 3
# A one-line request states one or two behaviours. Demanding three tests from it forces the
# Test Author to invent one, and an invented test is exactly what the gate removes. So a short
# request needs fewer tests, never a looser check on each test. Every benchmark prompt is far longer.
SHORT_REQUEST_WORDS = 30
MIN_KEPT_TESTS_SHORT = 2


def min_kept_tests(request: str | None) -> int:
    """How many tests must survive pruning, given how much the request actually states."""
    if not request:
        return MIN_KEPT_TESTS           # no request to measure: keep the strict default
    return MIN_KEPT_TESTS_SHORT if len(request.split()) < SHORT_REQUEST_WORDS else MIN_KEPT_TESTS


def suite_test_names(source: str) -> list[str]:
    """Top-level test functions of a suite, in file order. Unparseable source gives []."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return []
    return [n.name for n in tree.body
            if isinstance(n, ast.FunctionDef) and n.name.startswith("test_")]


def prune_tests(source: str, keep: set[str]) -> str:
    """The suite with every top-level test function not in `keep` removed (decorators too)."""
    tree = ast.parse(source)
    lines = source.split(chr(10))
    drop: set[int] = set()
    for n in tree.body:
        if isinstance(n, ast.FunctionDef) and n.name.startswith("test_") and n.name not in keep:
            first = min([n.lineno] + [d.lineno for d in n.decorator_list])
            # ast.parse always sets end_lineno; the fallback only satisfies the type.
            last = n.end_lineno if n.end_lineno is not None else n.lineno
            drop.update(range(first, last + 1))
    return chr(10).join(ln for i, ln in enumerate(lines, 1) if i not in drop)


def assess_empty_tool_run(source: str, report: FailureReport,
                          request: str | None = None) -> tuple[str, str, dict[str, str], str]:
    """Judge a candidate suite from its run against an empty tool.

    Returns (verdict, suite_source, dropped, why). `verdict` is:
      "valid"   every test fails on an assertion; the suite is kept as written.
      "pruned"  some tests pass vacuously on an empty tool (or expect text on stdout for an
                error case); they are removed and the rest must be checked again.
      "invalid" the suite is broken (no tests, collection or runtime errors) or too little of
                it discriminates.
    A test that passes on an empty tool is weak, not wrong, and a correct tool passes it too,
    so one such test should not throw away a whole good suite.
    """
    if report.total == 0:
        return "invalid", source, {}, "no tests were collected"
    if any(c.kind != "assertion" for c in report.cases):
        return "invalid", source, {}, "some tests error out instead of failing on an assertion"
    flagged = set(stdout_only_error_tests(source, request))
    ungrounded = ungrounded_tests(source, request)
    if (report.passed == 0 and report.failed == report.total
            and len(report.cases) == report.failed and not flagged and not ungrounded):
        return "valid", source, {}, ""
    names = suite_test_names(source)
    if not names:
        return "invalid", source, {}, "no tests were collected"
    failing = {c.test_id.split("::")[-1].split("[")[0] for c in report.cases}
    dropped = {n: "passes on an empty tool" for n in names if n not in failing}
    dropped.update({n: "expects text on stdout for an error case" for n in flagged})
    dropped.update({n: why for n, why in ungrounded.items() if n not in dropped})
    keep = [n for n in names if n not in dropped]
    needed = min_kept_tests(request)
    if len(keep) < needed or 2 * len(keep) < len(names):
        removed = "; ".join(f"{n} ({r})" for n, r in dropped.items())
        return "invalid", source, dropped, (
            f"only {len(keep)} of {len(names)} tests can be kept (at least {needed} are needed)"
            + (f". Removed: {removed}" if removed else ""))
    return "pruned", prune_tests(source, set(keep)), dropped, ""


def constant_stdout_probe(source: str) -> str | None:
    """Return a constant-output implementation when literals have a shared candidate.

    Passing this probe means the suite cannot distinguish the tool from a
    constant-output stub. Overlapping substring assertions are also worth
    checking: e.g. ``invalid`` contains ``valid``. This is only
    a sensitivity check, not proof of coverage. Unsupported shapes are skipped.
    """
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return None
    literals: set[str] = set()
    substrings: set[str] = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Compare):
            continue
        operands = [node.left, *node.comparators]
        for left, right, op in zip(operands, operands[1:], node.ops, strict=False):
            for stdout_side, literal_side in ((left, right), (right, left)):
                if (any(isinstance(child, ast.Attribute) and child.attr == "stdout"
                        for child in ast.walk(stdout_side))
                        and isinstance(literal_side, ast.Constant)
                        and isinstance(literal_side.value, str)
                        and literal_side.value):
                    literals.add(literal_side.value)
                    if (isinstance(op, ast.In) and literal_side is left
                            and stdout_side is right):
                        substrings.add(literal_side.value)
    if len(literals) != 1 and len(substrings) < 2:
        return None
    candidates = [value for value in literals if all(other in value for other in literals)]
    if not candidates:
        return None
    candidate = min(candidates, key=lambda value: (len(value), value))
    return "import sys\nsys.stdout.write(" + repr(candidate) + ")\n"
