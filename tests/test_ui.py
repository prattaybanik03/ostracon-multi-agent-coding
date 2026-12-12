"""The Streamlit console, actually run, not just imported.

These tests run the real `ui/app.py` script through Streamlit's own AppTest harness
(streamlit.testing.v1), which executes the script exactly as `streamlit run` would and lets us
type into the real chat box and press the real buttons: no mocked Streamlit and no manual
click-through needed to catch a broken page.

The console lets a user submit a task, watch progress, inspect agent actions, see the final result, and
tell when a run failed. Only Ostracon's mock mode is exercised here: these tests must run in CI
with no model and no Docker, same as everything else.
"""
from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

APP_PATH = Path(__file__).resolve().parents[1] / "ui" / "app.py"
REQUEST = "a tool that renames files by pattern, with a --dry-run flag"


def _load() -> AppTest:
    at = AppTest.from_file(str(APP_PATH), default_timeout=60)
    at.run()
    return at


def _ask(at: AppTest, text: str = REQUEST) -> AppTest:
    at.toggle(key="docker").set_value(False)          # CI has no Docker
    at.chat_input(key="prompt").set_value(text).run()
    assert not at.exception
    return at


def _text(at: AppTest) -> str:
    return "\n".join(m.value for m in at.get("markdown"))


def test_the_page_loads_with_a_greeting_and_examples():
    at = _load()
    assert not at.exception
    assert "What should we build?" in _text(at)
    assert any("renames files" in b.label for b in at.button)


def test_the_rung_selector_offers_the_three_configurations_and_defaults_to_the_system():
    at = _load()
    rung = at.selectbox(key="rung")
    assert list(rung.options) == [
        "b0 — single model call, no tools, no execution",
        "b2 — five nodes, independent frozen tests, no back-edges",
        "b3 — the system: inner repair cycle and outer replan edge",
    ]
    assert rung.value == "b3"


def test_a_run_ships_and_shows_progress_actions_and_the_result():
    at = _ask(_load())
    text = _text(at)
    assert "<b>Shipped</b>" in text                           # the outcome card
    assert at.status and "steps" in at.status[0].label        # the live panel, collapsed when done
    assert [t.label for t in at.tabs] == ["Timeline", "Thinking", "Decision log", "Result", "Logs"]
    assert at.get("expander"), "the step-by-step timeline did not render"
    assert "tool/__main__.py" in text                         # the code is shown


def test_a_rejected_run_renders_an_obvious_failure_not_a_silent_one():
    # the fixed-workflow baseline (b2, no back-edges) with defects present cannot repair itself
    at = _load()
    at.selectbox(key="rung").select("b2")
    at = _ask(at)
    assert "Run did not produce a working tool" in _text(at)
    assert "ost-card bad" in _text(at)


def test_the_decision_log_explains_each_routing_choice():
    at = _ask(_load())
    text = _text(at)
    assert "`spec-ready`" in text and "`green`" in text and "`accepted`" in text
    assert "after step" in text
    assert "How it decided" in " ".join(e.label for e in at.expander)


def test_a_veto_shows_which_reviewer_check_failed_and_what_it_looked_at():
    at = _load()
    at.toggle(key="gaming").set_value(True)
    at.slider(key="defects").set_value(3)
    at = _ask(at)
    text = _text(at)
    assert "FAIL — **frozen suite untouched**" in text
    assert "hash when frozen" in text


def test_the_single_call_baseline_says_it_has_no_routing_to_show():
    at = _load()
    at.selectbox(key="rung").select("b0")
    at = _ask(at)
    assert any("no routing" in i.value for i in at.get("info"))
