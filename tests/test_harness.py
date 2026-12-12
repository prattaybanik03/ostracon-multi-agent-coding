"""eval/harness.py: a finished row must always say why the run stopped."""
from eval.harness import run_one
from ostracon.guardrails.budget import Budget

TASK = {"id": "t", "tier": "simple", "prompt": "a tool",
        "reference_tests": "def test_ok():\n    assert True\n"}


def test_run_ending_on_a_reviewer_reject_still_records_a_halt_reason():
    # mock world starts with 2 bugs; one repair leaves one, so the budget runs
    # out, the Reviewer rejects, and with no replan budget the run just ends
    row = run_one(TASK, "b3", "mock", Budget(max_repair=1, max_replan=0), local_sandbox=True)
    assert row["self_reported_verdict"] == "reject"
    assert row["halt_reason"] == "halted: repair budget exhausted"


def test_a_row_keeps_the_frozen_suite_and_generated_files_for_later_analysis():
    row = run_one(TASK, "b3", "mock", Budget(), local_sandbox=True)
    assert row["frozen_suite"].startswith("# frozen suite")
    assert "tool/__main__.py" in row["generated_files"]
