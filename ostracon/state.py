"""The contract every node reads and writes.

Every other module depends on these shapes, so change them with care.

Who may write what
------------------
The separation below is what makes this a multi-agent system rather than five
prompts. Each node's code reads and writes only what its row lists; the graph itself
does not stop a node from touching other keys, so the Test Author's blindness to the
code holds because that node never reads `files`, not because the state hides it.

    node          reads                                   writes
    ------------  --------------------------------------  --------------------------
    planner       request, review_notes, verdict           spec, plan
                                                           resets attempt, fingerprints
    testauthor    spec ONLY                                tests, tests_frozen,
                                                           tests_hash   (write-once);
                                                           unverified, verdict, status,
                                                           halt_reason when no suite validates
    developer     spec, plan, result                       files, attempt,
                                                           blocked_writes (append only)
    executor      files, tests                             result, fingerprints
    reviewer      spec, tests, files, result,              verdict, review_notes,
                  attempt, replans, blocked_writes         replans, replan_granted
                  (rule-based checks, no model call)
    exit          files, verdict, unverified               verdict, halt_reason

Rules that are easy to break by accident:

* ``tests`` is write-once. The Test Author returns early when ``tests_frozen``
  is set, so a replan never regenerates the suite the run is scored against.
* ``blocked_writes`` is the only evidence for the restricted-write veto. The
  write filter appends to it and nothing resets it. ``review_notes`` is free
  text for people and also quotes model output, so no guardrail decides on it.
* ``attempt`` is per PLAN, not per run. The Planner resets it, because a fresh
  design deserves a fresh repair budget. ``replans`` is per run and is never
  reset.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from typing import Any, Literal, TypedDict

# ---------------------------------------------------------------------------
# What the user asked for, made checkable
# ---------------------------------------------------------------------------


@dataclass
class ArgSpec:
    """One command-line argument."""
    name: str
    kind: Literal["positional", "flag", "option"] = "positional"
    required: bool = True
    help: str = ""


@dataclass
class Example:
    """One black-box observation the finished tool must satisfy.

    This is the whole reason we restricted scope to CLI tools: argv in, stdout
    plus an exit code out is a contract a machine can check.
    """
    argv: list[str]
    exit_code: int = 0
    stdout_contains: list[str] = field(default_factory=list)
    stderr_contains: list[str] = field(default_factory=list)
    files_before: dict[str, str] = field(default_factory=dict)
    files_after: dict[str, str] = field(default_factory=dict)


@dataclass
class ToolSpec:
    """Structured, testable form of the user's sentence. Written by the Planner."""
    name: str
    summary: str
    args: list[ArgSpec] = field(default_factory=list)
    behaviours: list[str] = field(default_factory=list)
    examples: list[Example] = field(default_factory=list)
    ambiguity: float = 0.0
    clarifications: list[str] = field(default_factory=list)
    # The user's words exactly, attached by code (never by the model);
    # see guardrails.plan_gate.source_request.
    request: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# What happened when we ran it
# ---------------------------------------------------------------------------

FailureKind = Literal["assertion", "error", "collection", "timeout", "crash", "none"]


def repeat_count(fingerprints: list[str]) -> int:
    """How many times in a row the latest failure repeated the one before it.

    ["a", "b", "b", "b"] is 2: the failure "b" came back twice after first appearing.
    """
    n = 0
    for i in range(len(fingerprints) - 1, 0, -1):
        if fingerprints[i] != fingerprints[i - 1]:
            break
        n += 1
    return n


@dataclass
class FailureCase:
    test_id: str
    kind: FailureKind
    message: str
    file: str = ""
    line: int = 0


@dataclass
class FailureReport:
    """Structured result of one Executor run. Deterministic, never generated."""
    passed: int = 0
    failed: int = 0
    total: int = 0
    duration_s: float = 0.0
    cases: list[FailureCase] = field(default_factory=list)
    raw: str = ""

    @property
    def green(self) -> bool:
        # every collected test passed: a skipped, xfailed or xpassed test is not a pass, so a
        # suite that reports "1 skipped" is not green
        return self.total > 0 and self.failed == 0 and self.passed == self.total

    @property
    def empty(self) -> bool:
        """True when no failures were recorded at all.

        The Developer's first call is a repair against an empty report. That is
        not a special case in the code, it is the same code path with nothing
        to fix yet.
        """
        return not self.cases

    def fingerprint(self) -> str:
        """Identity of *this failure*, used to detect oscillation.

        Deliberately excludes the attempt counter, timestamps, durations and
        pass counts. If any run-varying value leaks in here the fingerprint can
        never repeat, the oscillation detector never fires, and a stuck run
        burns the whole repair budget. tests/test_state.py exists to stop that
        coming back.
        """
        parts = sorted(
            "{}|{}|{}".format(
                c.test_id,
                c.kind,
                c.message.strip().splitlines()[0] if c.message.strip() else "",
            )
            for c in self.cases
        )
        return hashlib.sha1("\n".join(parts).encode()).hexdigest()[:12]

    def summary(self) -> str:
        return f"{self.passed}/{self.total} passed, {self.failed} failing"

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["green"] = self.green
        d["fingerprint"] = self.fingerprint()
        return d


def suite_hash(tests: dict[str, str]) -> str:
    """Identity of a test suite, used to prove it was never tampered with.

    The Test Author records this when it freezes the suite; the Reviewer
    recomputes it and compares. An earlier version compared ``tests`` against a
    key nothing ever set, so the comparison always succeeded and the frozen-suite
    veto was a no-op outside mock mode.
    """
    return hashlib.sha1(json.dumps(tests, sort_keys=True).encode()).hexdigest()[:12]


# ---------------------------------------------------------------------------
# The shared state carried through the graph
# ---------------------------------------------------------------------------


ReviewFailureKind = Literal["none", "implementation", "verification", "integrity", "infrastructure"]


class OstraconState(TypedDict, total=False):
    # inputs
    request: str
    rung: str                       # b0 | b2 | b3
    task_id: str

    # produced by nodes
    spec: dict | None            # ToolSpec.to_dict()
    plan: dict | None            # {"files": {path: responsibility}, "notes": str}
    files: dict[str, str]           # path -> source
    tests: dict[str, str]           # path -> frozen test source (WRITE ONCE)
    tests_frozen: bool
    tests_hash: str                 # suite_hash(tests) at freeze time

    # produced by the executor
    result: dict | None          # FailureReport.to_dict() + contained
    fingerprints: list[str]         # one per execute, newest last

    # control
    attempt: int                    # repairs used ON THE CURRENT PLAN
    replans: int                    # replans granted so far, whole run
    replan_granted: bool            # the last review rejected AND had a replan left to give
    nodes: int                      # total node executions
    elapsed_s: float                # wall-clock since the graph was built, updated after every node
    tokens_used: int                # model tokens so far, updated after every node
    verdict: str                    # accept | reject | shipped | rejected | unverified
    unverified: bool                # internal verification incomplete: no valid suite or a known immutable-suite gap
    halt_reason: str
    review_notes: list[str]         # free text for people; no guardrail decides on it
    blocked_writes: list[str]       # restricted paths a model tried to write, whole run
    review_failure_kind: ReviewFailureKind
    review_failure_reason: str

    # evidence
    trace: list[dict]
    started_at: float

    # clarification
    clarification_needed: bool
    clarification_questions: list[str]
    clarification_answers: list[str]
    status: str                 # running | needs_clarification | shipped | rejected
