"""The console: the five views, saved runs, toggles."""
from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

from ui.events import Event, RunSummary, list_runs, load_run, save_run
from ui.systems.ostracon_system import run_ostracon

APP = Path(__file__).resolve().parents[1] / "ui" / "app.py"
VIEWS = ["Timeline", "Thinking", "Decision log", "Result", "Logs"]


def _app() -> AppTest:
    at = AppTest.from_file(str(APP), default_timeout=90)
    at.run()
    return at


def _ask(at: AppTest, text: str = "How many words are in 'one two three'?") -> AppTest:
    at.toggle(key="docker").set_value(False)
    at.chat_input(key="prompt").set_value(text).run()
    assert not at.exception
    return at


def _text(at) -> str:
    return "\n".join(m.value for m in at.get("markdown"))


# --- the shared record format ------------------------------------------------------------------

def test_a_run_survives_saving_and_loading(tmp_path):
    s = RunSummary(system="ostracon", label="x", request="r", status="shipped", reason="ok",
                   events=[Event(step=1, actor="planner", kind="thinking", title="t", detail="d")],
                   logs=[{"ts": "1", "level": "INFO", "logger": "a", "message": "m"}])
    path = save_run(s, tmp_path)
    back = load_run(path)
    assert back == s and back.by_kind("thinking")[0].detail == "d"
    assert list_runs(tmp_path) == [path]


def test_ostracon_runs_become_actions_decisions_and_reviewer_verdicts():
    s = run_ostracon("a tool that renames files by pattern", rung="b3", mode="mock",
                     local_sandbox=True)
    assert s.status == "shipped" and s.system == "ostracon"
    rules = [e.data.get("rule") for e in s.by_kind("decision")]
    assert "spec-ready" in rules and "green" in rules and "review" in rules
    review = [e for e in s.by_kind("decision") if e.data.get("rule") == "review"][0]
    assert review.data["checks"] and review.detail == "every check passed"
    assert any(line["message"].startswith("run end") for line in s.logs)
    assert all(e.t >= 0 for e in s.events)


# --- the console --------------------------------------------------------------------------------

def test_an_example_prompt_starts_a_run():
    at = _app()
    at.toggle(key="docker").set_value(False)
    next(b for b in at.button if "renames files" in b.label).click().run()
    assert not at.exception
    assert "<b>Shipped</b>" in _text(at)


def test_the_conversation_keeps_earlier_turns_and_new_run_clears_it():
    at = _ask(_app(), "a tool that renames files by pattern")
    at.chat_input(key="prompt").set_value("a tool that counts words").run()
    assert not at.exception
    assert len(at.chat_message) == 4              # two requests, two replies
    at.button(key="new").click().run()
    assert not at.exception and len(at.chat_message) == 0
    assert "What should we build?" in _text(at)


def test_a_saved_run_reopens_from_the_sidebar():
    at = _ask(_app(), "a tool that renames files by pattern")
    at = _app()
    saved = [b for b in at.sidebar.button if b.key and b.key.startswith("open-")]
    assert saved
    saved[0].click().run()
    assert not at.exception
    assert any("saved run from" in c.value for c in at.get("caption"))
    assert [t.label for t in at.tabs] == VIEWS


def test_a_saved_run_opens_from_a_link():
    at = _ask(_app(), "a tool that renames files by pattern")
    name = list_runs(Path(__import__("os").environ["OSTRACON_UI_RUNS"]))[0].name
    at = AppTest.from_file(str(APP), default_timeout=60)
    at.query_params["run"] = name
    at.run()
    assert not at.exception and len(at.chat_message) == 2


def test_the_display_toggles_change_what_a_reply_shows():
    at = _app()
    at.toggle(key="show_trail").set_value(False)
    at = _ask(at, "a tool that renames files by pattern")
    trail = next(e for e in at.expander if e.label.startswith("How it decided"))
    assert trail.proto.expanded is False


def test_with_a_password_set_real_models_are_locked_until_it_is_entered(monkeypatch):
    monkeypatch.setattr("ui.capabilities.ollama_up", lambda timeout=1.5: True)
    monkeypatch.setenv("OSTRACON_UI_PASSWORD", "s3cret")
    at = _app()
    assert at.toggle(key="ost_real").disabled
    at.text_input(key="pw").set_value("wrong").run()
    assert any("Wrong password" in e.value for e in at.get("error"))
    at.text_input(key="pw").set_value("s3cret").run()
    assert not at.exception
    assert not at.toggle(key="ost_real").disabled
    assert "s3cret" not in _text(at)


def test_a_non_ascii_password_unlocks_and_a_wrong_one_does_not_crash(monkeypatch):
    # The comparison is constant-time on UTF-8 bytes; hmac.compare_digest rejects non-ASCII str.
    monkeypatch.setattr("ui.capabilities.ollama_up", lambda timeout=1.5: True)
    monkeypatch.setenv("OSTRACON_UI_PASSWORD", "p" + chr(228) + "ss")
    at = _app()
    at.text_input(key="pw").set_value(chr(0x2192) + "x").run()
    assert not at.exception
    assert any("Wrong password" in e.value for e in at.get("error"))
    at.text_input(key="pw").set_value("p" + chr(228) + "ss").run()
    assert not at.exception
    assert not at.toggle(key="ost_real").disabled


def _shared(monkeypatch, docker=True):
    monkeypatch.setattr("ui.capabilities.ollama_up", lambda timeout=1.5: True)
    monkeypatch.setenv("OSTRACON_UI_PASSWORD", "s3cret")
    monkeypatch.setattr("shutil.which", lambda name, *a, **k: "/usr/bin/docker" if docker and name == "docker" else None)
    monkeypatch.setattr("ostracon.guardrails.sandbox.docker_available", lambda: docker)
    at = _app()
    at.text_input(key="pw").set_value("s3cret").run()
    assert not at.exception
    return at


def test_a_visitor_cannot_switch_the_docker_sandbox_off_on_a_shared_console(monkeypatch):
    at = _shared(monkeypatch)
    assert at.toggle(key="docker").disabled and at.toggle(key="docker").value is True
    assert not at.toggle(key="ost_real").disabled


def test_with_no_docker_a_shared_console_does_not_offer_real_model_runs_of_ostracon(monkeypatch):
    at = _shared(monkeypatch, docker=False)
    assert at.toggle(key="ost_real").disabled
    assert any("Docker is not running here" in w.value for w in at.get("warning"))


def test_a_real_run_is_not_started_if_docker_stops_answering_after_the_page_loaded(monkeypatch):
    at = _shared(monkeypatch)
    at.toggle(key="ost_real").set_value(True).run()
    monkeypatch.setattr("ostracon.guardrails.sandbox.docker_available", lambda: False)
    at.chat_input(key="prompt").set_value("a tool that renames files").run()
    assert not at.exception
    assert any("Docker is not answering" in e.value for e in at.get("error"))
    assert not any(s.label.startswith("Ostracon") for s in at.get("status"))


def test_without_a_password_real_models_are_available(monkeypatch):
    monkeypatch.setattr("ui.capabilities.ollama_up", lambda timeout=1.5: True)
    at = _app()
    assert not at.toggle(key="ost_real").disabled


def test_with_no_model_server_the_console_says_so_and_offers_only_mock_mode(monkeypatch):
    monkeypatch.setattr("ui.capabilities.ollama_up", lambda timeout=1.5: False)
    at = _app()
    assert not at.exception
    assert at.toggle(key="ost_real").disabled
    assert any("No model server is reachable" in i.value for i in at.get("info"))


def test_the_recorded_real_runs_ship_with_the_code_and_open_from_the_sidebar():
    at = _app()
    examples = [b for b in at.sidebar.button if b.key and b.key.startswith("example-")]
    assert len(examples) >= 2
    examples[0].click().run()
    assert not at.exception
    assert [t.label for t in at.tabs] == VIEWS
    assert any("saved run from" in c.value for c in at.get("caption"))


def test_the_recorded_final_run_examples_carry_the_systems_verdict_and_the_sealed_result():
    from ui.app import EXAMPLES_DIR
    from ui.events import load_run
    files = sorted(EXAMPLES_DIR.glob("final14b-*.json"))
    assert len(files) == 8
    assert sorted(EXAMPLES_DIR.glob("*.json")) == files      # only runs from the final run
    for path in files:
        run = load_run(path)
        assert run.settings["mode"] == "recorded" and run.settings["model"] == "qwen2.5-coder:14b"
        assert run.events and run.files and "Sealed tests passed" in run.metrics
        assert run.status in ("shipped", "unverified", "failed")
    # the recorded run that "shipped" but fails the sealed tests is kept, on purpose
    wrong = load_run(EXAMPLES_DIR / "final14b-05-free-slots-b3.json")
    assert wrong.status == "shipped" and "not solved" in wrong.metrics["Sealed tests passed"]


def test_a_recorded_final_run_opens_from_the_sidebar_and_shows_the_sealed_result():
    at = _app()
    assert any(c.value == "Recorded runs from the final run (qwen2.5-coder:14b)"
               for c in at.sidebar.caption)
    button = next(b for b in at.sidebar.button if b.key and b.key.startswith("example-final14b-03"))
    button.click().run()
    assert not at.exception
    assert any("Sealed reference tests" in m.value for m in at.get("markdown"))
