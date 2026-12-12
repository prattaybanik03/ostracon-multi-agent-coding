"""A repeated failure no longer ends the repair loop at once; the Developer is re-prompted.

Why: the guard used to fire at the first repeated failure, leaving the remaining repair attempts
unused. At
temperature 0 an unchanged prompt gives an unchanged reply, so simply allowing more attempts would
change nothing; the retry has to be prompted and sampled differently.
"""
import json

from ostracon.guardrails.budget import Budget
from ostracon.guardrails.oscillation import oscillating
from ostracon.llm import Completion
from ostracon.nodes import Context, build_nodes
from ostracon.routing import decide_after_execute, halt_reason
from ostracon.state import repeat_count
from ostracon.telemetry import Trace

RESULT = {"green": False, "passed": 3, "failed": 2, "total": 5, "cases": [], "raw": "E assert 1 == 2"}


def st(**kw):
    base = {"attempt": 1, "replans": 0, "nodes": 6, "fingerprints": [], "result": RESULT}
    base.update(kw)
    return base


def test_repeat_count_counts_the_trailing_run_only():
    assert repeat_count([]) == 0 and repeat_count(["a"]) == 0
    assert repeat_count(["a", "b"]) == 0
    assert repeat_count(["a", "a"]) == 1
    assert repeat_count(["a", "b", "b", "b"]) == 2
    assert repeat_count(["a", "a", "b"]) == 0


def test_the_default_budget_tolerates_one_repeat_and_stops_at_the_second():
    b = Budget()
    assert b.max_stalls == 2 and b.stall_temperature == 0.5
    once = decide_after_execute(st(fingerprints=["a", "a"]), b)
    assert once[:2] == ("developer", "repair")
    assert "2 times running" in once[2] and once[3]["stalls"] == 1
    twice = decide_after_execute(st(fingerprints=["a", "a", "a"]), b)
    assert twice[:2] == ("reviewer", "oscillation") and "3 times running" in twice[2]


def test_the_original_rule_is_still_available_as_max_stalls_1():
    assert oscillating(st(fingerprints=["a", "a"]), 1) and not oscillating(st(fingerprints=["a", "b"]), 1)
    assert decide_after_execute(st(fingerprints=["a", "a"]), Budget(max_stalls=1))[1] == "oscillation"


def test_a_failure_that_changes_resets_the_count():
    b = Budget()
    assert decide_after_execute(st(fingerprints=["a", "a", "b", "b"]), b)[:2] == ("developer", "repair")


def test_the_repair_budget_still_ends_a_run_that_keeps_changing_failures():
    s = st(fingerprints=["a", "b", "c", "d"], attempt=4)
    assert decide_after_execute(s, Budget())[:2] == ("reviewer", "repair-budget")


def test_the_halt_reason_is_reported_once_the_patience_is_used_up():
    assert "oscillation" in halt_reason(st(fingerprints=["a", "a", "a"], attempt=2), Budget())
    assert "oscillation" not in halt_reason(st(fingerprints=["a", "a"], attempt=2), Budget())


class Recorder:
    seed = 42

    def __init__(self):
        self.calls = []

    def complete(self, system, user, **kw):
        self.calls.append({"user": json.loads(user), "kw": kw})
        return Completion(json.dumps({"files": {"tool/__main__.py": "print(1)"}}))


def developer_call(fps, attempt):
    llm = Recorder()
    ctx = Context(llm=llm, trace=Trace(task_id="t", rung="b3"), budget=Budget(), mode="ollama")
    state = {"spec": {"name": "x"}, "plan": {"files": {"tool/__main__.py": "x"}},
             "files": {"tool/__main__.py": "print(0)"}, "result": RESULT, "fingerprints": fps,
             "attempt": attempt, "nodes": 5}
    build_nodes(ctx)["developer"](state)
    return llm.calls[0], ctx


def test_a_normal_repair_is_prompted_exactly_as_before():
    call, _ = developer_call(["a", "b"], attempt=1)
    assert "stall_note" not in call["user"] and call["kw"] == {"role": "developer"}


def test_after_a_repeated_failure_the_developer_is_told_and_sampled_differently():
    call, ctx = developer_call(["a", "a"], attempt=1)
    assert "same tests failing" in call["user"]["stall_note"] and "2 versions" in call["user"]["stall_note"]
    assert call["kw"]["temperature"] == 0.5
    assert call["kw"]["seed"] == 42 + 1000 * 1 + 2           # reproducible: derived, not random
    row = [r for r in ctx.trace.rows if r.node == "developer"][-1]
    assert row.extra["stalls"] == 1 and row.extra["sampling"]["temperature"] == 0.5


def test_a_second_repeat_changes_the_seed_again():
    first, _ = developer_call(["a", "a"], attempt=1)
    second, _ = developer_call(["a", "a", "a"], attempt=2)
    assert first["kw"]["seed"] != second["kw"]["seed"]
    assert "3 versions" in second["user"]["stall_note"]


def test_the_first_write_is_never_treated_as_a_stall():
    llm = Recorder()
    ctx = Context(llm=llm, trace=Trace(task_id="t", rung="b3"), budget=Budget(), mode="ollama")
    build_nodes(ctx)["developer"]({"spec": {}, "plan": {"files": {}}, "files": {}, "result": {},
                                   "fingerprints": ["a", "a"], "attempt": 0, "nodes": 1})
    assert "stall_note" not in llm.calls[0]["user"]


def test_the_ollama_seed_override_reaches_the_request(monkeypatch):
    import ostracon.llm as llm_mod

    sent = {}

    class Reply:
        def read(self):
            return json.dumps({"message": {"content": "x"}}).encode()

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def fake_urlopen(req, timeout=None):
        sent.update(json.loads(req.data))
        return Reply()

    monkeypatch.setattr(llm_mod.urllib.request, "urlopen", fake_urlopen)
    model = llm_mod.OllamaLLM(model="m", host="http://x", seed=42)
    model.complete("s", "u", role="r", temperature=0.5, seed=1234)
    assert (sent["options"]["temperature"], sent["options"]["seed"]) == (0.5, 1234)
    model.complete("s", "u", role="r")
    assert (sent["options"]["temperature"], sent["options"]["seed"]) == (0.0, 42)
