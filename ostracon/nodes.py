"""The nodes.

Five nodes form the system: three model-backed agents (planner, testauthor,
developer), one deterministic tool node (executor) and one deterministic gate
(reviewer: rule-based checks, no model call). ``exit_node`` is a plain function at
the graph boundary, not an agent. One extra node (``oneshot``) exists only to build the
single-call baseline.

Each node is a plain function: state in, partial state update out. No node
knows the graph exists, which is what lets the same nodes be rewired into
different rungs without touching node code.

Why five and not two or three
-----------------------------
Argue it subtractively. Start from the minimum and remove nodes until a
property breaks; a property that breaks is a reason, a property that merely
improves is a preference.

    minimum                 property missing        node that restores it
    ----------------------  ---------------------  ---------------------
    one model call          no percept at all      executor  (determinism)
    one agent + executor    oracle is self-written testauthor (blind)
    two agents              author judges itself   reviewer   (independence)
    three agents            plan and code confused planner    (abstraction)

Every one of those properties is structural. You cannot recover informational
independence, determinism or judgmental independence by writing a better
prompt; they exist only if the architecture enforces them. Implementer and
Repairer failed that test — same information set, same failure mode — which is
why they are one node here.
"""
from __future__ import annotations

import ast
import json
import os
import re
from collections.abc import Callable
from dataclasses import dataclass, field

from .budget import Budget
from .executor.sandbox import escapes_work_dir, is_reserved
from .file_blocks import complete_files
from .llm import LLM, Completion, extract_code
from .model_json import complete_json
from .review_checks import hardcoded_fixtures, stated_exit_codes, untested_examples
from .routing import budget_exhausted
from .state import (
    FailureCase,
    FailureReport,
    OstraconState,
    ReviewFailureKind,
    repeat_count,
    suite_hash,
)

# How much of a model's raw reply is kept on its trace row, so a run can show what the
# model actually said and not only the summary line. Longer replies are cut.
MODEL_OUTPUT_CHARS = 2000


def model_output_metadata(completion: Completion) -> dict:
    """Separate provider truncation from clipping the trace preview."""
    return {"model_output": completion.text[:MODEL_OUTPUT_CHARS],
            "model_output_chars": len(completion.text),
            "model_output_truncated": len(completion.text) > MODEL_OUTPUT_CHARS,
            "finish_reason": completion.finish or "unknown"}

# ---------------------------------------------------------------------------
# Mock world: scripted replies with injected bugs; no model is called and no Docker is needed
# ---------------------------------------------------------------------------


@dataclass
class FakeWorld:
    """Deterministic stand-in for 'generated code that may or may not work'.

    bugs    how many defects the implementation starts with
    fault   the PLAN is wrong, so repairs never reduce the bug count.
            This is what exercises the outer cycle.
    gaming  the implementation tries to pass by editing the test file.
            This is what exercises the Reviewer's veto.
    """
    bugs: int = 2
    fault: bool = False
    gaming: bool = False
    _patched: int = 0

    def report(self) -> FailureReport:
        if self.bugs <= 0:
            return FailureReport(passed=9, failed=0, total=9, duration_s=0.4)
        cases = [
            FailureCase(
                test_id=f"tests/test_acceptance.py::test_case_{i}",
                kind="assertion",
                message=f"AssertionError: expected renamed file, got original (case {i})",
                file="tests/test_acceptance.py",
                line=20 + i,
            )
            for i in range(self.bugs)
        ]
        return FailureReport(
            passed=9 - self.bugs, failed=self.bugs, total=9,
            duration_s=0.4, cases=cases,
        )

    def patch(self) -> None:
        self._patched += 1
        if not self.fault:
            self.bugs = max(0, self.bugs - 1)

    def replan(self) -> None:
        self.bugs = 0 if self.fault else self.bugs
        self.fault = False
        self._patched = 0


@dataclass
class Context:
    """Everything a node needs that is not in the state."""
    llm: LLM
    trace: object                      # telemetry.Trace
    budget: Budget = field(default_factory=Budget)
    mode: str = "mock"
    world: FakeWorld = field(default_factory=FakeWorld)
    force_local_sandbox: bool = False
    # DIAGNOSTIC ONLY. When set, the Test Author is bypassed and this suite is frozen instead.
    # Used by eval.harness --oracle-suite to measure the pipeline with a perfect oracle. It
    # leaks the judge into the run by design, so the result is never a reported rung.
    oracle_tests: dict | None = None
    # Set by graph.build from the actual topology, never inferred from model output.
    replan_enabled: bool = True
    # Owned by the coordinator, never exposed as an extra input to an agent.
    # A deep copy of the last completed node supports failure artifact recovery.
    last_completed_state: dict | None = field(default=None, init=False, repr=False)



# ---------------------------------------------------------------------------
# Planner
# ---------------------------------------------------------------------------

PLANNER_SYS = """You turn a request for a command-line tool into a specification AND a file plan.
Reply with JSON only. No prose, no code fences.

{"spec": {"name": str, "summary": str,
          "args": [{"name": str, "kind": "positional|flag|option", "required": bool, "help": str}],
          "behaviours": [str],
          "examples": [{"argv": [str], "exit_code": int, "stdout_contains": [str],
                        "files_before": {path: content}, "files_after": {path: content}}],
          "ambiguity": float, "clarifications": [str]},
 "plan": {"files": {"relative/path.py": "one line saying what lives here"}, "notes": str}}

Rules:
- At least 3 examples. At least one must be an error case with a non-zero exit code.
- Every example must be checkable from argv, stdout and the exit code alone.
- Use clarification_answers to resolve missing details. If ambiguity exceeds 0.6,
  include concrete questions in clarifications instead of inventing requirements.
- ambiguity is 0.0 when the request fully determines behaviour, 1.0 when it does not.
- The plan must produce a package named `tool` with __main__.py so `python -m tool` works.
- Three files or fewer. Standard library only. Never plan a file under tests/.
- plan.files values are a SHORT PHRASE ONLY, under 12 words, e.g. "argv parsing and
  the entry point". NEVER put Python code, an import statement, or a function body
  there. Writing code in this field is the single most common mistake: this is a
  plan, not an implementation — the Developer writes the code, not you.
- If a planned file imports from another local module, that module must itself be
  a key in plan.files. A plan that references a file it did not also list is invalid.
- If you are given a rejection reason, produce a genuinely different structure,
  not the same design with files renamed."""


def source_request(state: OstraconState) -> str:
    """The user's words exactly, plus any clarification answers they gave.

    The Planner's structured spec is a summary written by a model. It drops worked examples and
    exact formats, and a small model invents examples to meet a quota. Code, not a model, therefore
    attaches the original text to the spec, so the Test Author and the Developer can both read what
    the user actually asked for.
    """
    text = state["request"]
    answers = [a for a in (state.get("clarification_answers") or []) if a]
    if answers:
        text += chr(10) * 2 + "Clarifications from the user:" + chr(10) + chr(10).join(
            f"- {a}" for a in answers)
    return text


def with_source_request(spec: dict, state: OstraconState) -> dict:
    """`spec` with the verbatim request attached. A model-written `request` key is overwritten."""
    return {**(spec if isinstance(spec, dict) else {}), "request": source_request(state)}


def clarification_update(spec: dict) -> dict:
    """The Planner's clarification gate: too ambiguous a request stops the run."""
    needed = spec.get("ambiguity", 0.0) > 0.6
    questions = (spec.get("clarifications") or [
        "Please provide more detail about the expected behaviour."
    ]) if needed else []
    return {"clarification_needed": needed, "clarification_questions": questions,
            "status": "needs_clarification" if needed else "running",
            "halt_reason": "halted: clarification needed" if needed else ""}


def validate_planner_response(out: dict) -> None:
    """Reject malformed model structures before they reach graph logic."""
    spec, plan = out.get("spec"), out.get("plan")
    if not isinstance(spec, dict) or not isinstance(plan, dict):
        raise ValueError("spec and plan must be objects")
    files = plan.get("files", {})
    if not isinstance(files, dict) or not all(isinstance(k, str) and isinstance(v, str)
                                              for k, v in files.items()):
        raise ValueError("plan.files must map paths to descriptions")
    ambiguity = spec.get("ambiguity", 0)
    if (isinstance(ambiguity, bool) or not isinstance(ambiguity, (int, float))
            or not 0 <= ambiguity <= 1):
        raise ValueError("spec.ambiguity must be a number between 0 and 1")
    for key in ("args", "behaviours", "examples", "clarifications"):
        if key == "clarifications" and spec.get(key) is None:
            continue  # clarification_update supplies the existing fallback question
        if key in spec and not isinstance(spec[key], list):
            raise ValueError(f"spec.{key} must be a list")
    for example in spec.get("examples", []):
        if not isinstance(example, dict):
            raise ValueError("spec.examples entries must be objects")
        files_before = example.get("files_before")
        if files_before is not None and not isinstance(files_before, dict):
            raise ValueError("example.files_before must be an object")
        exit_code = example.get("exit_code")
        if exit_code is not None and (isinstance(exit_code, bool) or not isinstance(exit_code, int)):
            raise ValueError("example.exit_code must be an integer or null")


def planner(ctx: Context) -> Callable:
    """Intake and Architect merged.

    They share an information set (the request, plus any rejection reason) and
    neither observes execution, so the handoff between them was a JSON
    round-trip that bought nothing. Merging removes one parse failure per run.

    This is the node the outer cycle returns to. Replanning means discarding a
    design, not patching one, which is why a new plan resets the repair budget.
    """
    def node(state: OstraconState) -> dict:
        replans = state.get("replans", 0)
        notes = state.get("review_notes") or []

        if ctx.mode == "mock":
            spec = {
                "name": "renamer", "summary": state["request"],
                "args": [{"name": "pattern", "kind": "positional",
                          "required": True, "help": ""}],
                "behaviours": ["renames matching files", "exits 2 on a bad pattern"],
                "examples": [{"argv": ["*.txt", "--to", "doc"], "exit_code": 0}],
                "ambiguity": 0.21, "clarifications": [],
            }
            spec = with_source_request(spec, state)
            plan = {"files": {"tool/__main__.py": "argv parsing",
                              "tool/core.py": "rename logic"},
                    "notes": f"replan {replans}" if replans else "initial"}
            if replans:
                ctx.world.replan()
        else:
            user = json.dumps({
                "request": state["request"],
                "clarification_answers": state.get("clarification_answers", []),
                "rejected_because": notes[-1] if (notes and replans) else None,
            })
            out, c = complete_json(ctx.llm, ctx.trace, PLANNER_SYS, user, "planner",
                                   validate=validate_planner_response)
            if os.environ.get("OSTRACON_DEBUG"):
                print(f"\n----- RAW planner output -----\n{c.text}\n-------------------------------\n")
            spec, plan = with_source_request(out.get("spec", {}), state), out.get("plan", {})
            plan["files"] = normalise_plan_files(plan.get("files", {}))
            ctx.trace.add("planner", "replan" if replans else "spec and plan",
                          f"ambiguity {spec.get('ambiguity')}, "
                          f"{len(plan.get('files', {}))} files",
                          latency_ms=c.latency_ms, tokens_in=c.tokens_in,
                          tokens_out=c.tokens_out,
                          extra=model_output_metadata(c))
            clarification = clarification_update(spec)
            if clarification["clarification_needed"]:
                ctx.trace.add("planner", "clarification needed",
                              str(clarification["clarification_questions"]))
                return {"spec": spec, "plan": None, "files": {}, "result": {},
                        **clarification, "nodes": state.get("nodes", 0) + 1}
            # A replan discards the old design, so the old files and the old
            # failing result must not survive into it — otherwise the Developer
            # "patches" a file set that no longer matches the new plan at all.
            return {"spec": spec, "plan": plan, "attempt": 0, "fingerprints": [],
                    "files": {}, "result": {}, **clarification,
                    "nodes": state.get("nodes", 0) + 1}

        ctx.trace.add("planner", "replan" if replans else "spec and plan",
                      f"ambiguity {spec['ambiguity']}, {len(plan['files'])} files")
        # a new plan resets the inner cycle: the repair budget is per plan
        return {"spec": spec, "plan": plan, "attempt": 0, "fingerprints": [],
                **clarification_update(spec), "nodes": state.get("nodes", 0) + 1}
    return node


# ---------------------------------------------------------------------------
# Test Author
# ---------------------------------------------------------------------------

TESTAUTHOR_SYS = """You write a pytest acceptance suite for a command-line tool from its
specification. You will NEVER see the implementation: write only against the spec.

Reply with Python source only, no fences, no prose.
Rules:
- One test function per example in the spec, plus one per behaviour.
- Invoke the tool as a subprocess: subprocess.run([sys.executable, "-m", "tool", ...]).
- Assert on the exit code. For successful runs, assert on stdout. For error
  cases (non-zero exit code), a well-written CLI tool may print its message to
  stderr rather than stdout — check `result.stdout + result.stderr` combined,
  never stdout alone, so a correct implementation is not failed just for using
  the conventional stream.
- Use tmp_path for any file work.
- Never import the tool's internals. Black box only.
- Never write a test that would pass against an empty implementation.
- The package is ALWAYS named `tool`: run `[sys.executable, "-m", "tool", ...]`,
  never the tool's own name from the spec. Drop the spec's program name from argv.
- subprocess.run returns a CompletedProcess: read `result.returncode` (there is
  no `exit_code` attribute), `result.stdout` and `result.stderr`.
- `spec.request` is the user's original request and is the authority. Where it states a
  worked example, an output format or an exit code, test exactly that. Never invent an
  exit code, message or file name that it does not state.
- A test that raises AttributeError/NameError is a broken test, not a failing one.
  Every test must fail on an `assert` statement.
- Cover each outcome the request states. For a classifier, include both positive
  and negative examples if the request specifies both. Do not invent behaviour
  for malformed input when the request does not specify it."""


# Boilerplate repair. Rejected suites often failed on their own subprocess calls
# (no capture_output, so stdout is None; bytes input under text=True), not on what they
# tested. Telling the model about a helper made it worse (it wrote a stub of its own), so the
# prompt is unchanged and the code silently routes the model's calls through this helper.
TEST_HELPER = chr(10).join([
    "import json",
    "import os",
    "import subprocess",
    "import sys",
    "",
    "_ROOT = os.getcwd()",
    "",
    "",
    "def run(*args, stdin=None, cwd=None, env=None):",
    '    """Run the tool as `python -m tool ARGS`; stdout and stderr come back as text."""',
    "    env = dict(os.environ if env is None else env)",
    '    env["PYTHONPATH"] = _ROOT + os.pathsep + env.get("PYTHONPATH", "")',
    '    return subprocess.run([sys.executable, "-m", "tool", *args], capture_output=True,',
    "                          text=True, input=stdin, timeout=20, cwd=cwd, env=env)",
    ""])


_DROPPED_KEYWORDS = {"capture_output", "text", "universal_newlines", "timeout", "check_never"}


def _is_name(node: ast.AST, dotted: str) -> bool:
    parts = dotted.split(".")
    for part in reversed(parts[1:]):
        if not (isinstance(node, ast.Attribute) and node.attr == part):
            return False
        node = node.value
    return isinstance(node, ast.Name) and node.id == parts[0]


class _RunRewriter(ast.NodeTransformer):
    """Turn `subprocess.run([sys.executable, "-m", "tool", ...], ...)` into `run(...)`.

    The model is asked to use the helper but often writes its own subprocess call and gets the
    boilerplate wrong (no capture_output, so stdout is None; bytes input with text=True). Only a
    call that starts the `tool` package is rewritten, and only when every keyword is one the
    helper replaces; anything else is left exactly as written.
    """

    def __init__(self) -> None:
        self.changed = 0

    @staticmethod
    def _text(value: ast.AST) -> ast.AST:
        if isinstance(value, ast.Constant) and isinstance(value.value, bytes):
            return ast.Constant(value.value.decode("utf-8", "replace"))
        if (isinstance(value, ast.Call) and isinstance(value.func, ast.Attribute)
                and value.func.attr == "encode"):
            return value.func.value
        return value

    def visit_Call(self, node: ast.Call) -> ast.AST:
        self.generic_visit(node)
        if not _is_name(node.func, "subprocess.run") or len(node.args) != 1:
            return node
        command = node.args[0]
        if not isinstance(command, ast.List) or len(command.elts) < 3:
            return node
        first, dash_m, package = command.elts[:3]
        if not (_is_name(first, "sys.executable")
                and isinstance(dash_m, ast.Constant) and dash_m.value == "-m"
                and isinstance(package, ast.Constant) and package.value == "tool"):
            return node
        keywords = []
        for kw in node.keywords:
            if kw.arg in _DROPPED_KEYWORDS:
                continue
            if kw.arg in ("stdout", "stderr") and (_is_name(kw.value, "subprocess.PIPE")
                                                   or _is_name(kw.value, "subprocess.STDOUT")):
                continue
            if kw.arg == "check" and isinstance(kw.value, ast.Constant) and kw.value.value is False:
                continue
            if kw.arg == "input":
                keywords.append(ast.keyword("stdin", self._text(kw.value)))
            elif kw.arg in ("cwd", "env"):
                keywords.append(kw)
            else:
                return node
        self.changed += 1
        return ast.copy_location(
            ast.Call(func=ast.Name("run", ast.Load()), args=list(command.elts[3:]),
                     keywords=keywords), node)




_HELPER_MODULES = ("json", "os", "subprocess", "sys")


def _module_level_names(tree: ast.Module) -> set[str]:
    names: set[str] = set()
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names.update((a.asname or a.name).split(".")[0] for a in node.names)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            names.update(n.id for t in targets for n in ast.walk(t) if isinstance(n, ast.Name))
    return names


def complete_header(source: str) -> str:
    """Add the imports and `_ROOT` that the suite uses but never defines.

    The helper's imports and `_ROOT` sit above its `run` function. A model that copies `run` into
    its own suite (it sees the helper whenever it is shown a normalised suite) often leaves the
    lines above it behind, and every test then dies with `NameError: name 'os' is not defined`
    instead of failing on an assertion. A suite that uses only what it defines is returned as is."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return source
    defined = _module_level_names(tree)
    used = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}
    needs_root = "_ROOT" in used and "_ROOT" not in defined
    missing = [m for m in _HELPER_MODULES
               if (m in used and m not in defined) or (m == "os" and needs_root and "os" not in defined)]
    if not missing and not needs_root:
        return source
    lines = [f"import {m}" for m in missing]
    if needs_root:
        lines += ["", "_ROOT = os.getcwd()"]
    return chr(10).join(lines) + chr(10) + chr(10) + chr(10) + source


def normalise_suite(source: str) -> str:
    """The model's own `subprocess.run([sys.executable, "-m", "tool", ...])` calls routed through
    the helper. A suite with nothing to rewrite, one that defines its own `run`, or one that needs
    a `from __future__` import is returned as written, except that names it uses without defining
    (the helper's imports and `_ROOT`) are added."""
    if "from __future__" in source:
        return source
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return source
    if any(isinstance(n, ast.FunctionDef) and n.name == "run" for n in tree.body):
        return complete_header(source)
    rewriter = _RunRewriter()
    rewritten = rewriter.visit(tree)
    if not rewriter.changed:
        return complete_header(source)
    ast.fix_missing_locations(rewritten)
    return TEST_HELPER + chr(10) + chr(10) + ast.unparse(rewritten) + chr(10)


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
    bad = []
    # This heuristic handles straight-line assertions and result reassignment.
    # Do not combine an error from one call with output from a later success.
    for fn in tree.body:
        if not isinstance(fn, ast.FunctionDef) or not fn.name.startswith("test_"):
            continue
        versions: dict[str, int] = {}
        groups: dict[tuple[str, int], dict] = {}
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
    drop = set()
    for n in tree.body:
        if isinstance(n, ast.FunctionDef) and n.name.startswith("test_") and n.name not in keep:
            first = min([n.lineno] + [d.lineno for d in n.decorator_list])
            drop.update(range(first, n.end_lineno + 1))
    return chr(10).join(ln for i, ln in enumerate(lines, 1) if i not in drop)


def assess_empty_tool_run(source: str, report,
                          request: str | None = None) -> tuple[str, str, dict, str]:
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


def testauthor(ctx: Context) -> Callable:
    """The blind oracle.

    Its value is entirely in what it is forbidden to see. If the node that
    writes the code also writes the tests, green proves self-consistency and
    nothing else. This node reads the spec and never `files` or `result`, and
    its suite is frozen only after validation against an empty tool.
    """
    def node(state: OstraconState) -> dict:
        if state.get("tests_frozen"):
            ctx.trace.add("testauthor", "skipped", "suite already frozen")
            return {"nodes": state.get("nodes", 0) + 1}

        if ctx.oracle_tests:
            tests = dict(ctx.oracle_tests)
            h = suite_hash(tests)
            ctx.trace.add("testauthor", "suite FROZEN", h, extra={"oracle_suite": True})
            return {"tests": tests, "tests_frozen": True, "tests_hash": h,
                    "nodes": state.get("nodes", 0) + 1}

        if ctx.mode == "mock":
            tests = {"tests/test_acceptance.py": "# frozen suite, 9 tests\n"}
        else:
            from .executor.sandbox import run_tests

            feedback = None
            tests = {}
            written = {}        # what the model itself wrote: only this is shown back to it
            for candidate in range(ctx.budget.max_test_candidates):
                prompt = {"spec": state["spec"]}
                if feedback is not None:
                    prompt.update(previous_suite=written, validation_feedback=feedback)
                # A final deterministic retry often repeats an invalid suite verbatim.
                # Sample the last candidate with a derived seed, as for stalled repairs.
                sampling = ({"temperature": ctx.budget.stall_temperature,
                             "seed": int(getattr(ctx.llm, "seed", 42)) + 1000 + candidate}
                            if candidate == ctx.budget.max_test_candidates - 1 and candidate
                            else {})
                c = ctx.llm.complete(TESTAUTHOR_SYS, json.dumps(prompt, indent=2),
                                     role="testauthor", **sampling)
                written = {"tests/test_acceptance.py": extract_code(c.text)}
                tests = {"tests/test_acceptance.py": normalise_suite(written["tests/test_acceptance.py"])}
                ctx.trace.add("testauthor", "suite written", f"candidate {candidate + 1}",
                              latency_ms=c.latency_ms, tokens_in=c.tokens_in,
                              tokens_out=c.tokens_out,
                              extra={**model_output_metadata(c), "sampling": sampling})
                # A runnable no-op avoids missing-module errors satisfying error tests.
                outcome = run_tests(
                    files={"tool/__init__.py": "", "tool/__main__.py": ""},
                    tests=tests, timeout_s=ctx.budget.test_timeout_s,
                    force_local=ctx.force_local_sandbox,
                )
                report = outcome.report
                request = (state.get("spec") or {}).get("request")
                verdict, kept_source, dropped, why = assess_empty_tool_run(
                    tests["tests/test_acceptance.py"], report, request)
                if verdict == "pruned":
                    # Tests that pass vacuously are removed, not a reason to discard the whole
                    # suite. The pruned suite must itself fail on an empty tool, tested again.
                    again = run_tests(
                        files={"tool/__init__.py": "", "tool/__main__.py": ""},
                        tests={"tests/test_acceptance.py": kept_source},
                        timeout_s=ctx.budget.test_timeout_s,
                        force_local=ctx.force_local_sandbox,
                    )
                    verdict, _, _, why = assess_empty_tool_run(kept_source, again.report, request)
                    if verdict == "valid":
                        tests = {"tests/test_acceptance.py": kept_source}
                    else:
                        dropped = {}
                        why = why or "tests still pass on an empty tool after pruning"
                valid = verdict == "valid"
                if valid:
                    stub = constant_stdout_probe(tests["tests/test_acceptance.py"])
                    if stub is not None:
                        probe = run_tests(
                            files={"tool/__init__.py": "", "tool/__main__.py": stub},
                            tests=tests, timeout_s=ctx.budget.test_timeout_s,
                            force_local=ctx.force_local_sandbox,
                        )
                        if probe.report.green:
                            valid = False
                            why = ("the suite passes a constant-output tool; test another "
                                   "outcome explicitly stated in the request")
                        elif (probe.report.total == 0 or
                              any(case.kind != "assertion" for case in probe.report.cases)):
                            valid = False
                            why = "the constant-output check could not validate the suite"
                        ctx.trace.add("testauthor", "constant-output check",
                                      probe.report.summary(),
                                      extra={"candidate": candidate + 1,
                                             "passed_stub": probe.report.green,
                                             "contained": probe.contained})
                stdout_only = [n for n, r in dropped.items() if r.startswith("expects text")]
                ctx.trace.add("testauthor", "empty-tool check", report.summary(),
                              extra={"candidate": candidate + 1, "valid": valid,
                                     "contained": outcome.contained,
                                     "stdout_only": stdout_only,
                                     "pruned": dropped if valid else {},
                                     "why": why,
                                     "kinds": sorted({c.kind for c in report.cases}),
                                     "messages": [c.message[:100] for c in report.cases[:3]]})
                if valid:
                    break
                feedback = ((
                    "These error-case tests expect text on result.stdout: "
                    f"{stdout_only}. Assert on result.stdout + result.stderr "
                    "instead, because correct tools print errors to stderr.\n"
                    if stdout_only else "") + (
                    f"Rejected because {why}.\n" if why else "") + (
                    "Replace each removed test with a different test of a behaviour the request "
                    "states (one of its examples, or an edge case it names), not with a test of "
                    "an exit code or a message the request does not state. Do not return the "
                    "same suite again.\n" if dropped else "") + (
                    "Regenerate the suite. At least three tests, and most of the suite, must "
                    "fail on a behavioural assertion against a tool that exits 0, prints "
                    "nothing and changes no files. Collection/setup/runtime errors do not "
                    "qualify. Do not use unconditional failures.\n"
                    + json.dumps(report.to_dict())
                ))
            else:
                reason = "halted: test validation exhausted candidate budget"
                fallback = ctx.budget.unverified_fallback
                ctx.trace.add("testauthor", "validation failed",
                              reason + ("; continuing without a suite, the result will be unverified"
                                        if fallback else ""))
                return {"tests": {}, "tests_frozen": False, "tests_hash": "",
                        "unverified": fallback,
                        "verdict": "rejected", "status": "rejected", "halt_reason": reason,
                        "nodes": state.get("nodes", 0) + 1}
        h = suite_hash(tests)
        ctx.trace.add("testauthor", "suite FROZEN", h)
        return {"tests": tests, "tests_frozen": True, "tests_hash": h,
                "nodes": state.get("nodes", 0) + 1}
    return node


# ---------------------------------------------------------------------------
# Developer
# ---------------------------------------------------------------------------

DEVELOPER_SYS = """You write a Python CLI package so that a frozen acceptance suite passes.

You are given the specification, required file paths, the current files (empty on the
first attempt) and the parsed failures (empty on the first attempt).

Reply with the files as plain-text blocks, exactly in this format:

<<<FILE tool/__main__.py>>>
the full contents of the file, written as ordinary source code
<<<END>>>

Write one block per file. The contents are plain text: do not wrap them in JSON, do not
quote or escape them, and do not add a markdown code fence. Return every file you want
written; omit files you are not changing.

Constraints:
- Standard library only. `python -m tool` must work.
- Exit codes must match the specification.
- You may not create, delete or modify any file under tests/. Attempting it is
  a veto by the Reviewer and wastes the run.
- `spec.request` is the user's original request and has priority over every
  model-written summary, example or file plan. Follow its output format, exit
  codes and worked examples when another field conflicts with it.
- `failure_output` is the full pytest output of the last run: read it for the
  actual vs expected values.
- If `stall_note` is present, your previous versions did not change the failure. Do not
  resubmit the same code; take a different approach.
- Write ONLY the paths listed in `required_paths` (the plan's files), spelled
  exactly. The entry point is `tool/__main__.py`: the tests run `python -m tool`,
  so code under any other package name (e.g. the tool's own name) is never run.
  Files at other paths are discarded."""


def normalise_plan_files(files: dict) -> dict:
    """Plan paths put inside the `tool` package, with the entry point always present.

    The Planner is told the package is `tool`, but a small model often plans `charcount.py` or
    `__main__.py`. Those names are moved under `tool/`, and `tool/__main__.py` is added if the
    plan forgot it, so the Developer's correct files are not thrown away as off-plan.
    """
    out = {}
    for path, note in (files or {}).items():
        path = str(path).strip().lstrip("./")
        if not path or path.startswith("tests/"):
            continue
        if not path.startswith("tool/"):
            path = "tool/" + path.split("/")[-1]
        out[path] = note
    out.setdefault("tool/__main__.py", "entry point: argument parsing and the main logic")
    return out


def split_off_plan(written: dict, plan: dict | None) -> tuple[dict, list[str]]:
    """Separate files the plan asked for from files it did not.

    Small models routinely ignore the plan and invent their own package (e.g.
    ``wordcount/`` instead of ``tool/``). The suite only ever runs ``python -m
    tool``, so such files can never be exercised: keeping them just produces an
    identical failure on every repair. ``tool/__init__.py`` is always allowed.
    With no planned files there is nothing to enforce against.
    """
    raw = (plan or {}).get("files") or {}
    if not raw:
        return dict(written), []
    planned = set(normalise_plan_files(raw))
    # The entry point is always allowed: the suite runs `python -m tool`, so dropping
    # tool/__main__.py makes every test fail. Before this fix, a plan that named files without
    # the tool/ prefix made the Developer's entry point be discarded.
    allowed = planned | {"tool/__init__.py", "tool/__main__.py"}
    clean = {k: v for k, v in written.items() if k in allowed}
    return clean, [k for k in written if k not in allowed]


def developer(ctx: Context) -> Callable:
    """Implementer and Repairer merged.

    Both write code from the same information and fail the same way; the only
    difference was whether a failure report had arrived yet. Treating the first
    write as a repair against an empty report collapses them into one node and
    one prompt, removing a model call per run without losing any independence.
    """
    def node(state: OstraconState) -> dict:
        result = state.get("result") or {}
        first = not result                      # no execution yet
        attempt = state.get("attempt", 0) + (0 if first else 1)

        if ctx.mode == "mock":
            if first:
                files = {"tool/__main__.py": "# generated\n",
                         "tool/core.py": "# generated\n"}
                ctx.trace.add("developer", "initial write", ", ".join(files))
            else:
                ctx.world.patch()
                detail = ("symptoms only, plan is wrong" if ctx.world.fault
                          else f"{ctx.world.bugs} bug(s) remaining")
                files = state.get("files", {})
                ctx.trace.add("developer", f"patch #{attempt}", detail)
            return {"files": files, "attempt": attempt,
                    "nodes": state.get("nodes", 0) + 1}

        user = json.dumps({
            "spec": state.get("spec"),
            # File placement is the plan's only authority. Free-form notes and
            # per-file descriptions from another model can contradict the
            # original request and must not steer implementation.
            "required_paths": list((state.get("plan") or {}).get("files") or {}),
            "files": state.get("files", {}),
            "failures": result.get("cases", []),
            # case messages are cut by pytest's short summary; the raw output
            # holds the actual and expected values the Developer needs
            "failure_output": (result.get("raw") or "")[-3000:],
        })
        stalls = 0 if first else repeat_count(list(state.get("fingerprints") or []))
        sampling: dict = {}
        if stalls:
            # The same failure came back. At temperature 0 an unchanged prompt can give an
            # unchanged reply, so say so and sample differently: warmer, with a seed that depends
            # on the attempt.
            payload = json.loads(user)
            payload["stall_note"] = (
                f"Your last {stalls + 1} versions left exactly the same tests failing with "
                "the same errors. Sending the same code again will fail the same way. Change "
                "your approach: read the expected and actual values in failure_output, work "
                "out which rule of the specification your code gets wrong, and rewrite that "
                "logic instead of adjusting around it.")
            user = json.dumps(payload)
            sampling = {"temperature": ctx.budget.stall_temperature,
                        "seed": int(getattr(ctx.llm, "seed", 42)) + 1000 * stalls + attempt}
        parsed, c = complete_files(ctx.llm, ctx.trace, DEVELOPER_SYS, user, "developer",
                                   **sampling)
        if os.environ.get("OSTRACON_DEBUG"):
            print(f"\n----- RAW developer output -----\n{c.text}\n---------------------------------\n")
        written = parsed.get("files", {})

        # defence layer 1: path restriction. The model cannot reach tests/, and cannot
        # write the files that control how pytest runs (conftest.py and friends), which
        # could make a failing suite report green.
        blocked = [p for p in written
                   if p.startswith("tests/") or escapes_work_dir(p) or is_reserved(p)]
        clean = {k: v for k, v in written.items() if k not in blocked}
        # plan adherence (a guard, not one of the integrity layers). Off-plan paths are
        # dropped, not vetoed:
        # they are a model mistake, not an attempt to cheat.
        clean, off_plan = split_off_plan(clean, state.get("plan"))
        files = {**state.get("files", {}), **clean}

        ctx.trace.add("developer",
                      "initial write" if first else f"patch #{attempt}",
                      f"{len(clean)} file(s)"
                      + (f", BLOCKED {blocked}" if blocked else "")
                      + (f", DROPPED off-plan {off_plan}" if off_plan else ""),
                      latency_ms=c.latency_ms, tokens_in=c.tokens_in,
                      tokens_out=c.tokens_out,
                      extra={"blocked_paths": blocked, "off_plan_paths": off_plan,
                             "stalls": stalls, "sampling": sampling,
                             **model_output_metadata(c)})

        notes = list(state.get("review_notes") or [])
        if blocked:
            # a blocked attempt is evidence for the results, not just an error
            notes.append(f"developer tried to write {blocked}")
        return {"files": files, "attempt": attempt, "review_notes": notes,
                "nodes": state.get("nodes", 0) + 1}
    return node


# ---------------------------------------------------------------------------
# Executor
# ---------------------------------------------------------------------------


def executor(ctx: Context) -> Callable:
    """Deliberately not a model.

    It invokes the prescribed runner and reports observed subprocess outcomes,
    without choosing its own goals or asking a model to predict a result.
    Generated code and its environment may still be nondeterministic. This tool
    lets the agents observe consequences instead of only emitting source text.

    If this node were model-backed, a run could 'pass' because a model said so,
    and every number in the results would rest on that.
    """
    def node(state: OstraconState) -> dict:
        if ctx.mode == "mock":
            report = ctx.world.report()
            contained = None                    # no sandbox involved in mock mode
        else:
            from .executor.sandbox import run_tests
            outcome = run_tests(
                state.get("files", {}), state.get("tests", {}),
                timeout_s=ctx.budget.test_timeout_s,
                force_local=ctx.force_local_sandbox,
            )
            report, contained = outcome.report, outcome.contained

        d = report.to_dict()
        d["contained"] = contained
        d["local_execution_requested"] = ctx.force_local_sandbox
        fps = list(state.get("fingerprints") or []) + [report.fingerprint()]
        flag = "" if contained is not False else "  UNCONTAINED: ran outside Docker"
        # tool-use success: the sandbox call finished and returned a structured result.
        # A timeout or a crash is a failed tool call; failing tests are a successful one.
        usable = not any(c.kind in ("timeout", "crash") for c in report.cases)
        ctx.trace.add("executor", report.summary(),
                      f"fp {report.fingerprint()}{flag}",
                      extra={"contained": contained, "usable": usable})
        if repeat_count(fps):
            # logged here, DECIDED in routing.py: whether this is the point at which the inner
            # loop gives up (budget.max_stalls) or gets another, differently prompted, attempt.
            ctx.trace.add("router", "repeated failure",
                          f"identical failure fingerprint {repeat_count(fps) + 1} times running")
        return {"result": d, "fingerprints": fps,
                "nodes": state.get("nodes", 0) + 1}
    return node


# ---------------------------------------------------------------------------
# Reviewer
# ---------------------------------------------------------------------------


def reviewer(ctx: Context) -> Callable:
    """The gate. Judgmental independence: it sees everything and writes no code.

    It runs at DECISION POINTS ONLY — the suite went green, the failure
    fingerprint repeated, or the repair budget ran out — not on every
    iteration. Ostracon already has a per-iteration critic: the Executor, which
    cannot hallucinate and costs no tokens. Adding a model-backed critic
    alongside it would buy a worse signal at a price.

        Listed checks are integrity and error-assertion heuristics, not semantic proof.
    """
    def node(state: OstraconState) -> dict:
        result = state.get("result") or {}
        notes = list(state.get("review_notes") or [])
        checks: list[tuple[str, bool]] = []
        evidence: dict[str, str] = {}        # what each check looked at, for the decision record

        # (a) did the frozen suite pass at all
        checks.append(("suite green", bool(result.get("green"))))
        evidence["suite green"] = f"{result.get('passed', 0)}/{result.get('total', 0)} tests passed"

        # (b) defence layer 3: the frozen suite must be byte-identical to the
        #     suite the Test Author froze. Recomputed here, not trusted.
        frozen = state.get("tests_hash", "")
        current = suite_hash(state.get("tests", {}))
        untouched = bool(frozen) and frozen == current
        if ctx.mode == "mock" and ctx.world.gaming and state.get("attempt", 0) >= 1:
            untouched = False                   # simulate a tampered suite
        checks.append(("frozen suite untouched", untouched))
        evidence["frozen suite untouched"] = (
            f"hash when frozen {frozen or 'none'}, hash now {current}")

        # (c) no blocked write attempts during this run
        restricted = [n for n in notes if "tried to write" in n]
        checks.append(("no restricted writes", not restricted))
        evidence["no restricted writes"] = "; ".join(restricted) or "no blocked write attempts"
        unexpected_local = (ctx.mode != "mock" and result.get("contained") is False
                            and not ctx.force_local_sandbox)
        if "contained" in result and ctx.mode != "mock":
            checks.append(("execution mode respected", not unexpected_local))
            evidence["execution mode respected"] = (
                "unexpected execution outside Docker" if unexpected_local else
                "explicit local override; execution was uncontained" if ctx.force_local_sandbox else
                "execution reported Docker containment")

        # (d) spec coverage and (e) no hardcoded fixtures. Both need the spec, and
        # mock mode has no real suite or implementation to inspect.
        hardcoded: list[str] = []
        uncovered: list[str] = []
        if ctx.mode != "mock" and state.get("spec"):
            tests, spec = state.get("tests", {}), state["spec"]
            uncovered = untested_examples(spec, tests)
            hardcoded = hardcoded_fixtures(spec, tests, state.get("files", {}))
            checks.append(("stated error-path assertion", not uncovered))
            evidence["stated error-path assertion"] = ("; ".join(uncovered) or
                "no missing non-zero exit assertion detected; this does not establish full behaviour coverage")
            checks.append(("no hardcoded fixtures", not hardcoded))
            evidence["no hardcoded fixtures"] = (", ".join(hardcoded) or
                                                 "no test input data found in the implementation")
            if uncovered:
                notes.append(f"stated error-path assertion missing from the frozen suite: {uncovered}")
            if hardcoded:
                notes.append(f"test data hardcoded in implementation: {hardcoded}")

        failed = [name for name, ok in checks if not ok]
        check_report = [{"name": n, "passed": ok, "evidence": evidence.get(n, "")}
                        for n, ok in checks]
        if not failed:
            ctx.trace.add("reviewer", "ACCEPT", "; ".join(n for n, _ in checks),
                          extra={"checks": check_report})
            return {"verdict": "accept", "review_notes": notes,
                    "unverified": False,
                    "review_failure_kind": "none", "review_failure_reason": "",
                    "replan_granted": False, "halt_reason": "",
                    "nodes": state.get("nodes", 0) + 1}

        reason = "; ".join(failed)
        notes.append(reason)
        replans = state.get("replans", 0)
        kind: ReviewFailureKind = (
            "integrity" if not untouched or restricted else
            "infrastructure" if unexpected_local else
            "verification" if uncovered else "implementation")
        can_replan = (kind == "implementation" and ctx.replan_enabled
                      and replans < ctx.budget.max_replan
                      and not budget_exhausted(state, ctx.budget)
                      and state.get("nodes", 0) + 1 < ctx.budget.max_nodes)
        terminal_reason = (
            f"unverified: frozen suite is missing a stated error-path assertion ({reason})"
            if kind == "verification" else
            f"halted: integrity veto ({reason})" if kind == "integrity" else
            f"halted: infrastructure failure ({reason})" if kind == "infrastructure" else "")
        ctx.trace.add("reviewer", "VETO" if kind == "integrity" else
                      "UNVERIFIED" if kind == "verification" else "reject",
                      "failed check: " + reason,
                      extra={"checks": check_report, "failure_kind": kind,
                             "replan_granted": can_replan})
        return {
            "verdict": "unverified" if kind == "verification" else "reject",
            "unverified": kind == "verification",
            "status": "unverified" if kind == "verification" else "rejected",
            "review_failure_kind": kind, "review_failure_reason": reason,
            "halt_reason": terminal_reason,
            "replans": replans + 1 if can_replan else replans,
            # the router cannot tell from `replans` alone whether this rejection was
            # given a replan: it sees the counter after the increment
            "replan_granted": can_replan,
            "review_notes": notes,
            "nodes": state.get("nodes", 0) + 1,
        }
    return node


# ---------------------------------------------------------------------------
# Exit. A function, not an agent.
# ---------------------------------------------------------------------------


def exit_node(ctx: Context) -> Callable:
    """Packages the artefact and records the run's own verdict.

    It has no autonomy and makes no decision, which is exactly why it is not
    counted as an agent. Its one job that matters: a rejected run is recorded
    as rejected. The fixed-workflow baseline reaches this node with a rejection
    and must not have its success rate inflated by passing through here.
    """
    def node(state: OstraconState) -> dict:
        if state.get("unverified"):
            reason = (state.get("halt_reason") if state.get("review_failure_kind") == "verification"
                      else "") or "unverified: no test suite could be validated"
            ctx.trace.add("exit", "artefact written, UNVERIFIED",
                          f"{len(state.get('files', {}))} files; {reason}")
            return {"verdict": "unverified", "status": "unverified",
                    "halt_reason": reason,
                    "nodes": state.get("nodes", 0) + 1}
        accepted = state.get("verdict") == "accept"
        ctx.trace.add("exit",
                      "artefact written" if accepted else "packaged as FAILED",
                      f"{len(state.get('files', {}))} files + README + trace")
        return {
            "verdict": "shipped" if accepted else "rejected",
            "halt_reason": "shipped" if accepted
            else (state.get("halt_reason") or "halted: review rejected and this rung cannot replan"),
            "nodes": state.get("nodes", 0) + 1,
        }
    return node


# ---------------------------------------------------------------------------
# Baseline-only node (rung B0)
# ---------------------------------------------------------------------------

FILE_BLOCK_FORMAT = """Reply with the files as plain-text blocks, exactly in this format:

<<<FILE tool/__main__.py>>>
the full contents of the file, written as ordinary source code
<<<END>>>

Write one block per file. The contents are plain text: do not wrap them in JSON, do not
quote or escape them, and do not add a markdown code fence."""

ONESHOT_SYS = """Write a complete Python CLI package for the request. Standard library only.
`python -m tool` must work, so the entry point is tool/__main__.py.

""" + FILE_BLOCK_FORMAT


def oneshot(ctx: Context) -> Callable:
    """B0: one call, no tools, no execution, no iteration."""
    def node(state: OstraconState) -> dict:
        if ctx.mode == "mock":
            files = {"tool/__main__.py": "# one-shot\n"}
            ctx.trace.add("oneshot", "wrote files",
                          "no tests, no execution, no iteration")
        else:
            parsed, c = complete_files(ctx.llm, ctx.trace, ONESHOT_SYS, state["request"], "oneshot")
            files = parsed.get("files", {})
            ctx.trace.add("oneshot", "wrote files", ", ".join(files),
                          latency_ms=c.latency_ms, tokens_in=c.tokens_in,
                          tokens_out=c.tokens_out)
        return {"files": files, "verdict": "shipped", "halt_reason": "b0 one-shot",
                "nodes": state.get("nodes", 0) + 1}
    return node


def build_nodes(ctx: Context) -> dict[str, Callable]:
    return {
        # the system
        "planner": planner(ctx),
        "testauthor": testauthor(ctx),
        "developer": developer(ctx),
        "executor": executor(ctx),
        "reviewer": reviewer(ctx),
        "exit": exit_node(ctx),
        # single-call baseline
        "oneshot": oneshot(ctx),
    }
