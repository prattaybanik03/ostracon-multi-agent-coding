"""The metrics the spec names: success, output quality, tool-use success, failure rate, cost, latency."""
import json

from eval.harness import main as harness_main
from eval.harness import markdown_detail, quality, summarise, trace_stats
from ostracon.guardrails.budget import Budget
from ostracon.guardrails.sandbox import RunOutcome
from ostracon.llm import MockLLM
from ostracon.nodes import Context, executor
from ostracon.state import FailureCase, FailureReport
from ostracon.telemetry import Trace


def row(rung="b3", tier="simple", solved=True, passed=3, total=3, trace=None, wall_s=60,
        verdict="shipped", halt="shipped", **kw):
    base = {"rung": rung, "tier": tier, "solved": solved, "ref_passed": passed, "ref_total": total,
            "self_reported_verdict": verdict, "halt_reason": halt, "iterations": 0, "replans": 0,
            "wall_s": wall_s, "tokens": 150, "contained": True, "trace": trace or []}
    base.update(kw)
    return base


def trace(*steps):
    """steps: ("executor", usable) or ("model", latency_ms, tokens_in, tokens_out)."""
    out = []
    for s in steps:
        if s[0] == "executor":
            out.append({"node": "executor", "latency_ms": 0, "tokens_in": 0, "tokens_out": 0,
                        "extra": {"usable": s[1]}})
        else:
            out.append({"node": "developer", "latency_ms": s[1], "tokens_in": s[2],
                        "tokens_out": s[3], "extra": {}})
    return out


# --- per-run counts -----------------------------------------------------------------

def test_tool_calls_count_executor_steps_and_failed_calls_are_the_unusable_ones():
    t = trace(("executor", True), ("executor", False), ("model", 100, 10, 5))
    s = trace_stats(t)
    assert (s["tool_calls"], s["tool_ok"]) == (2, 1)
    assert (s["model_calls"], s["model_latency_ms"], s["tokens_in"], s["tokens_out"]) == (1, 100, 10, 5)


def test_old_traces_without_the_usable_flag_count_as_successful_calls():
    assert trace_stats([{"node": "executor", "extra": {}}])["tool_ok"] == 1


def test_quality_is_the_share_of_reference_tests_that_pass():
    assert quality(row(passed=2, total=3)) == 2 / 3
    assert quality(row(passed=0, total=0)) == 0.0


# --- the summary ---------------------------------------------------------------------

ROWS = [
    row(tier="simple", solved=True, passed=3, total=3,
        trace=trace(("executor", True), ("model", 200, 100, 50))),
    row(tier="simple", solved=False, passed=1, total=3, verdict="shipped", halt="shipped",
        trace=trace(("executor", True), ("executor", False), ("model", 400, 300, 150))),
    row(tier="difficult", solved=False, passed=0, total=0, verdict="rejected",
        halt="halted: oscillation", trace=trace(("model", 0, 0, 0))),
]


def test_outcome_metrics():
    s = summarise(ROWS)["b3"]
    assert s["n"] == 3
    assert s["success_rate"] == 0.333 and s["failure_rate"] == 0.667
    assert s["output_quality"] == round((1 + 1 / 3 + 0) / 3, 3)
    assert s["tool_use_success_rate"] == round(2 / 3, 3)         # 3 tool calls, one failed
    assert s["overclaimed"] == 1                                 # shipped but not solved


def test_unverified_is_counted_separately_in_the_report():
    s = summarise([row(verdict="unverified", solved=True), row(verdict="shipped")])["b3"]
    assert s["unverified_runs"] == 1 and s["overclaimed"] == 0
    assert "unverified" in markdown_detail({"b3": s})


def test_cost_latency_and_token_metrics():
    s = summarise(ROWS)["b3"]
    assert (s["tokens_in"], s["tokens_out"]) == (400, 200)
    assert s["mean_model_latency_ms"] == 300.0                   # (200 + 400) / 2 model calls
    assert s["cpu_hours"] == round(180 / 3600, 2)
    assert s["cost_usd"] is None                                  # no prices given: local model


def test_api_equivalent_cost_uses_the_prices_given():
    s = summarise(ROWS, price_in=3.0, price_out=15.0)["b3"]
    assert s["cost_usd"] == round(400 / 1e6 * 3.0 + 200 / 1e6 * 15.0, 4)


def test_a_rung_with_no_executor_has_no_tool_use_rate():
    assert summarise([row(rung="b0", trace=trace(("model", 50, 5, 5)))])["b0"]["tool_use_success_rate"] is None


def test_tier_breakdown_and_stop_reasons():
    s = summarise(ROWS)["b3"]
    assert s["by_tier_detail"]["simple"] == {"n": 2, "success_rate": 0.5,
                                             "output_quality": round((1 + 1 / 3) / 2, 3)}
    assert s["by_tier_detail"]["difficult"]["success_rate"] == 0.0
    assert s["by_tier"] == {"difficult": 0.0, "simple": 0.5}      # the original key is unchanged
    assert s["halt_reasons"] == {"shipped": 2, "halted: oscillation": 1}


def test_the_detail_tables_name_every_metric_the_spec_asks_for():
    md = markdown_detail(summarise(ROWS, price_in=3.0, price_out=15.0))
    for heading in ("### Outcome", "### Cost and latency", "### By difficulty tier",
                    "### Why runs stopped"):
        assert heading in md
    for column in ("output quality", "failure rate", "tool-use success", "recovery rate",
                   "tokens per solved", "mean model latency (ms)", "API-equivalent cost (USD)"):
        assert column in md
    assert "2 x shipped" in md


# --- the Executor records whether the tool call worked ----------------------------------

def run_executor(monkeypatch, cases):
    report = FailureReport(passed=0, failed=len(cases) or 1, total=len(cases) or 1, cases=cases)
    monkeypatch.setattr("ostracon.guardrails.sandbox.run_tests",
                        lambda *a, **k: RunOutcome(report=report, contained=True, workdir="/x"))
    trace_ = Trace()
    ctx = Context(llm=MockLLM(), trace=trace_, budget=Budget(), mode="ollama")
    executor(ctx)({"files": {}, "tests": {}, "nodes": 0})
    return next(r for r in trace_.rows if r.node == "executor")


def test_failing_tests_are_a_successful_tool_call(monkeypatch):
    r = run_executor(monkeypatch, [FailureCase("t", "assertion", "x")])
    assert r.extra["usable"] is True


def test_a_timeout_or_crash_is_a_failed_tool_call(monkeypatch):
    assert run_executor(monkeypatch, [FailureCase("t", "timeout", "x")]).extra["usable"] is False
    assert run_executor(monkeypatch, [FailureCase("t", "crash", "x")]).extra["usable"] is False


# --- end to end ----------------------------------------------------------------------------

def test_results_file_carries_the_new_metrics_and_prices(tmp_path):
    tasks = tmp_path / "tasks.json"
    tasks.write_text(json.dumps({"tasks": [
        {"id": "t", "tier": "simple", "prompt": "a tool",
         "reference_tests": "def test_ok():\n    assert True\n"}]}))
    rc = harness_main(["--tasks", str(tasks), "--rungs", "b3", "--mode", "mock", "--allow-mock",
                       "--local-sandbox", "--out", str(tmp_path / "res"),
                       "--price-in", "3", "--price-out", "15"])
    assert rc == 0
    data = json.loads((tmp_path / "res.json").read_text())
    s = data["summary"]["b3"]
    assert s["tool_use_success_rate"] == 1.0 and s["output_quality"] == 1.0
    assert s["cost_usd"] == 0.0                                  # the mock world used no tokens
    assert data["meta"]["prices_usd_per_mtok"] == {"in": 3.0, "out": 15.0}
    assert "### Outcome" in (tmp_path / "res.md").read_text()
