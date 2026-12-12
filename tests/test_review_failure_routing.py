"""Different failure causes must not spend the same repair/replan budgets."""
import json

import pytest

from ostracon.artifacts import emit
from ostracon.guardrails.budget import Budget
from ostracon.llm import MockLLM
from ostracon.nodes import Context, exit_node, reviewer
from ostracon.routing import (
    decide_after_execute,
    decide_after_review,
    halt_reason,
)
from ostracon.state import suite_hash
from ostracon.telemetry import Trace

TESTS = {"tests/t.py": "def test_ok():\n    assert run().returncode == 0\n"}


def state(**updates):
    return {"tests": TESTS, "tests_hash": suite_hash(TESTS), "tests_frozen": True,
            "spec": {"request": "Print a value. Invalid input exits with status 2.", "examples": []},
            "files": {"tool/__main__.py": "pass\n"}, "result": {"green": True, "contained": True},
            "nodes": 5, "replans": 0, "attempt": 0, "review_notes": [], **updates}


def context(**options):
    return Context(llm=MockLLM(), trace=Trace(), mode="ollama", **options)


def test_request_error_gap_survives_an_empty_planner_example_list():
    ctx = context()
    original = state()
    result = reviewer(ctx)(original)
    final = {**original, **result}
    assert result["review_failure_kind"] == "verification"
    assert result["verdict"] == "unverified" and result["unverified"]
    assert result["replans"] == 0 and not result["replan_granted"]
    assert decide_after_review(final, ctx.budget)[0:2] == ("exit", "verification-incomplete")
    packaged = exit_node(ctx)(final)
    assert packaged["verdict"] == "unverified"
    assert "frozen suite" in packaged["halt_reason"]
    assert "frozen suite" in halt_reason(final, ctx.budget)
    assert final["tests"] == original["tests"] and final["tests_hash"] == original["tests_hash"]


@pytest.mark.parametrize("updates", [
    {"tests_hash": "wrong"},
    {"blocked_writes": ["tests/t.py"]},
])
def test_integrity_veto_takes_precedence_over_verification_and_never_replans(updates):
    ctx = context()
    original = state(**updates)
    result = reviewer(ctx)(original)
    final = {**original, **result}
    assert result["review_failure_kind"] == "integrity"
    assert result["verdict"] == "reject" and not result["unverified"]
    assert result["replans"] == 0 and not result["replan_granted"]
    assert decide_after_review(final, ctx.budget)[0:2] == ("end", "integrity-failure")
    assert "integrity" in exit_node(ctx)(final)["halt_reason"]
    assert ctx.trace.rows[-2].event == "VETO"


@pytest.mark.parametrize("notes", [
    # a fixture literal from the Test Author's suite, quoted back by an earlier review
    ["test data hardcoded in implementation: ['I tried to write it']"],
    # free text that only looks like the Developer's own note
    ["developer tried to write ['tests/t.py']"],
])
def test_review_notes_alone_never_trigger_the_integrity_veto(notes):
    # The veto reads the structured record of blocked writes. Notes carry text derived from
    # model output and persist across replans, so honest code must not be vetoed for them.
    ctx = context()
    original = state(spec={"request": "Print a value.", "examples": []}, review_notes=notes)
    result = reviewer(ctx)(original)
    assert result["verdict"] == "accept"
    assert result["review_failure_kind"] == "none"


def test_a_blocked_write_is_vetoed_even_when_the_notes_do_not_mention_it():
    ctx = context()
    original = state(spec={"request": "Print a value.", "examples": []},
                     blocked_writes=["Tests/t.py"], review_notes=[])
    result = reviewer(ctx)(original)
    assert result["review_failure_kind"] == "integrity"
    check = next(c for c in ctx.trace.rows[-1].extra["checks"] if c["name"] == "no restricted writes")
    assert not check["passed"] and "Tests/t.py" in check["evidence"]


def test_unexpected_uncontained_execution_does_not_trigger_code_repairs():
    ctx = context()
    original = state(result={"green": False, "contained": False, "local_execution_requested": False})
    assert decide_after_execute(original, ctx.budget)[0:2] == ("reviewer", "unexpected-uncontained-execution")
    result = reviewer(ctx)(original)
    assert result["review_failure_kind"] == "infrastructure" and result["replans"] == 0
    assert decide_after_review({**original, **result}, ctx.budget)[0] == "end"


def test_explicit_local_debug_execution_retains_ordinary_repair_routing():
    ctx = context(force_local_sandbox=True)
    original = state(spec={"request": "Print a value."},
                     result={"green": False, "contained": False, "local_execution_requested": True})
    assert decide_after_execute(original, ctx.budget)[0] == "developer"
    assert reviewer(ctx)(original)["review_failure_kind"] == "implementation"


@pytest.mark.parametrize("options,updates", [
    ({"replan_enabled": False}, {}),
    ({"budget": Budget(max_replan=0)}, {}),
    ({"budget": Budget(wall_clock_s=10)}, {"elapsed_s": 10}),
    ({"budget": Budget(max_tokens=10)}, {"tokens_used": 10}),
    ({"budget": Budget(max_nodes=6)}, {}),
])
def test_implementation_does_not_grant_unavailable_replan_budget(options, updates):
    ctx = context(**options)
    result = reviewer(ctx)(state(spec=None, result={"green": False}, **updates))
    assert result["review_failure_kind"] == "implementation"
    assert not result["replan_granted"] and result["replans"] == 0


def test_repairable_implementation_can_still_receive_a_replan():
    ctx = context()
    original = state(spec=None, result={"green": False})
    result = reviewer(ctx)(original)
    assert result["review_failure_kind"] == "implementation"
    assert result["replan_granted"] and result["replans"] == 1
    assert decide_after_review({**original, **result}, ctx.budget)[0] == "planner"


def test_an_ordinary_tool_timeout_is_not_guessed_to_be_an_environment_fault():
    ctx = context()
    result = reviewer(ctx)(state(spec=None, result={"green": False, "contained": True,
        "cases": [{"kind": "timeout", "message": "tool may be looping"}]}))
    assert result["review_failure_kind"] == "implementation"


def test_success_clears_stale_review_classification_and_limits_coverage_claims():
    ctx = context()
    result = reviewer(ctx)(state(spec={"request": "Print a value."},
        review_failure_kind="implementation", review_failure_reason="old", unverified=True))
    assert result["verdict"] == "accept" and result["review_failure_kind"] == "none"
    assert not result["unverified"] and result["review_failure_reason"] == ""
    checks = ctx.trace.rows[-1].extra["checks"]
    error_check = next(c for c in checks if c["name"] == "stated error-path assertion")
    assert "does not establish full behaviour coverage" in error_check["evidence"]


def test_export_preserves_a_verification_gap_without_claiming_no_tests_ran(tmp_path):
    ctx = context()
    original = state()
    final = {**original, **reviewer(ctx)(original)}
    final.update(exit_node(ctx)(final))
    destination = tmp_path / "export"
    emit(final, final["halt_reason"], destination)
    note = (destination / "OSTRACON_RESULT.md").read_text(encoding="utf-8")
    manifest = json.loads((destination / "OSTRACON_MANIFEST.json").read_text(encoding="utf-8"))
    assert "UNVERIFIED" in note and "frozen suite" in note
    assert "nothing has checked" not in note
    assert manifest["review"]["failure_kind"] == "verification"
    assert manifest["verification"]["suite_hash_matches"]


@pytest.mark.parametrize("kind", ["verification", "integrity", "infrastructure"])
def test_fallback_node_ceiling_keeps_the_more_specific_terminal_review_reason(kind):
    from ostracon.graph import MiniGraph

    ctx = context(budget=Budget(max_nodes=1))
    original = state(nodes=1)
    if kind == "integrity":
        original["tests_hash"] = "mismatch"
    if kind == "infrastructure":
        original["result"] = {"green": False, "contained": False}
    final = MiniGraph({"reviewer": reviewer(ctx)}, "reviewer", {"reviewer": "end"}, ctx.budget).invoke(original)
    assert final["review_failure_kind"] == kind
    assert "node ceiling" not in final["halt_reason"]
    assert kind in final["halt_reason"] or (kind == "verification" and "unverified" in final["halt_reason"])
