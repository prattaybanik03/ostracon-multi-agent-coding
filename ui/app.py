"""Ostracon console: the multi-agent system in one conversational interface.

    streamlit run ui/app.py

The console lets a user submit a task, watch progress, inspect what each agent did, see the
final result, and tell when a run failed. It shows a log of the system's thinking and of how
each decision was reached.

The console reads like a chat: the request is a message and the system answers it. While the
system works, a live panel shows each step; when it finishes the panel collapses and the reply
shows its thought process, the trail of decisions it made, an outcome card and the code. Under
"Details" every run has the same five views (ui/events.py): Timeline, Thinking, Decision log,
Result and Logs. Past runs are listed in the sidebar like conversations and reopen exactly as
they were shown. Mock mode (scripted replies with injected bugs; no model is called) needs no
model server.
"""
from __future__ import annotations

import hmac
import html
import json
import os
import shutil
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ostracon.graph import RUNGS  # noqa: E402
from ostracon.guardrails.budget import Budget  # noqa: E402
from ostracon.guardrails.sandbox import docker_available  # noqa: E402
from ostracon.nodes import FakeWorld  # noqa: E402
from ui.capabilities import ollama_up  # noqa: E402
from ui.events import Event, RunSummary, list_runs, load_run, save_run  # noqa: E402
from ui.style import CSS  # noqa: E402
from ui.systems.ostracon_system import run_ostracon  # noqa: E402

# where runs are saved; OSTRACON_UI_RUNS moves it (the tests use a temporary folder)
RUNS = Path(os.getenv("OSTRACON_UI_RUNS", str(ROOT / "results" / "ui_runs")))
# real runs recorded with real models, shipped with the code so the console can always show them
EXAMPLES_DIR = ROOT / "ui" / "examples"
# models offered for real runs; OSTRACON_UI_MODELS sets them (first one is the default)
MODELS = [m.strip() for m in os.getenv("OSTRACON_UI_MODELS", "qwen2.5-coder:7b").split(",")
          if m.strip()]
# with no Docker engine, tests run on the host (local sandbox)
HAS_DOCKER = shutil.which("docker") is not None
EXAMPLES = [
    "a tool that renames files by pattern, with a --dry-run flag",
    "a tool that counts the words in a text file",
    "a tool that prints the lines of a CSV file where a column matches a value",
    "a tool that converts a CSV file to JSON",
]
AVATAR = {"ostracon": ":material/hub:", "user": ":material/person:"}
KIND_VERB = {"thinking": "thinks", "action": "does", "observation": "sees",
             "decision": "decides", "log": "logs"}

st.set_page_config(page_title="Ostracon", page_icon="⚒", layout="centered",
                   initial_sidebar_state="auto")      # collapsed on phones
st.markdown(CSS, unsafe_allow_html=True)

ss = st.session_state
ss.setdefault("turns", [])          # the conversation shown in the main column
ss.setdefault("awaiting", None)     # an Ostracon request waiting for clarification answers

# If others can reach the console, set OSTRACON_UI_PASSWORD: anyone can use mock mode, but runs that use
# a real model (and so execute generated code) need the password.
PASSWORD = os.getenv("OSTRACON_UI_PASSWORD", "")
# A password means other people can reach this console, and they must not be able to reach this
# computer through it. Ostracon's code runs in a Docker container; a visitor cannot switch that
# off, and with no Docker its real-model runs are off.
# Published beyond this computer without a password, nobody may start a real-model run.
EXPOSED = os.getenv("OSTRACON_BIND", "127.0.0.1") not in ("127.0.0.1", "localhost", "::1")
SHARED = bool(PASSWORD) or EXPOSED


def check_password() -> None:
    entered = ss.get("pw") or ""
    # constant-time, on bytes: compare_digest rejects non-ASCII str
    ss.unlocked = bool(PASSWORD) and hmac.compare_digest(entered.encode("utf-8"),
                                                         PASSWORD.encode("utf-8"))
    ss.pw_wrong = bool(ss.get("pw")) and not ss.unlocked


def esc(text: str) -> str:
    return html.escape(str(text or ""))


def new_conversation() -> None:
    ss.turns, ss.awaiting = [], None


def open_saved(path: str) -> None:
    run = load_run(Path(path))
    ss.turns = [{"role": "user", "text": run.request, "saved": run.started},
                {"role": "assistant", "runs": [run.to_dict()]}]
    ss.awaiting = None


def queue(prompt: str) -> None:
    ss.queued = prompt


# a saved run can be linked to directly: ?run=<file name in results/ui_runs>
linked = st.query_params.get("run")
if linked and ss.get("linked") != linked and (RUNS / Path(linked).name).exists():
    ss.linked = linked
    open_saved(str(RUNS / Path(linked).name))


# ------------------------------------------------------------------------------- sidebar
with st.sidebar:
    st.markdown("<div style='font-family:Georgia,serif;font-size:1.35rem;margin-bottom:.6rem'>"
                "⚒ Ostracon</div>", unsafe_allow_html=True)
    st.button("＋  New run", width="stretch", on_click=new_conversation, key="new")
    def run_buttons(paths, prefix: str) -> None:
        for path in paths:
            try:
                run = load_run(path)
            except (ValueError, OSError, TypeError):
                continue
            dot = {"shipped": "🟢", "failed": "🔴", "clarify": "🔵", "error": "🔴", "unverified": "🟡"}.get(run.status, "⚪")
            if run.settings.get("mode") == "recorded":      # the prompts of one task set all look alike
                label = f"{dot} {run.settings['rung']} · {run.settings['task']}"
            else:
                label = f"{dot} {run.request[:42]}{'…' if len(run.request) > 42 else ''}"
            st.button(label, key=f"{prefix}-{path.name}", width="stretch",
                      help=f"{run.label} · {run.started}", on_click=open_saved, args=(str(path),))

    examples = sorted(list_runs(EXAMPLES_DIR), key=lambda p: (not p.name.startswith("final14b"), p.name))
    if examples:
        st.caption("Recorded runs from the final run (qwen2.5-coder:14b)")
        run_buttons(examples, "example")
    st.caption("Recent runs")
    saved = list_runs(RUNS)[:20]
    if not saved:
        st.caption("Runs you start appear here, and reopen exactly as they were shown.")
    run_buttons(saved, "open")
    st.divider()
    st.caption("Saved in results/ui_runs.")

# ------------------------------------------------------------------------------- top bar
_, bar_right = st.columns([4, 1], vertical_alignment="center")
with bar_right, st.popover("⚙ Settings", width="stretch"):
    model_server = ollama_up()
    if not model_server:
        st.info("No model server is reachable here, so the console offers mock mode and the "
                "recorded real runs (sidebar). Run it locally with Ollama to use real models.")
    unlocked = model_server and (ss.get("unlocked", False) if PASSWORD else not EXPOSED)
    if model_server and EXPOSED and not PASSWORD:
        st.warning("This console is published beyond this computer with no password, so real-model "
                   "runs are off. Set OSTRACON_UI_PASSWORD to turn them on.")
    elif model_server and not unlocked:
        st.text_input("Password for real-model runs", type="password", key="pw",
                      on_change=check_password,
                      help="mock mode is open to everyone; a real model needs this")
        if ss.get("pw_wrong"):
            st.error("Wrong password.")
        st.divider()
    st.markdown("**Ostracon (multi-agent)**")
    rung = st.selectbox("Rung", list(RUNGS), index=list(RUNGS).index("b3"), key="rung",
                        format_func=lambda r: f"{r} — {RUNGS[r]}")
    sandbox_ok = HAS_DOCKER or not SHARED
    if unlocked and not sandbox_ok:
        st.warning("Docker is not running here, so real-model runs of Ostracon are off on a "
                   "shared console: the code a model writes would run on this computer.")
    ost_real = st.toggle("Use the real model (Ollama)", value=False, key="ost_real",
                         disabled=not unlocked or not sandbox_ok,
                         help="off: mock mode, scripted replies with injected bugs; no model is called"
                         ) and unlocked and sandbox_ok
    max_repair = st.slider("Repair budget (inner cycle)", 0, 8, 4, key="max_repair")
    max_replan = st.slider("Replan budget (outer cycle)", 0, 4, 2, key="max_replan")
    ost_model = st.selectbox("Model", MODELS, key="ost_model", disabled=not ost_real or len(MODELS) < 2)
    docker = st.toggle("Run tests in Docker", value=HAS_DOCKER, key="docker",
                       disabled=not HAS_DOCKER or SHARED,
                       help=("always on while the console is shared" if SHARED else
                             "off: generated code runs on this machine, uncontained") if HAS_DOCKER else
                       "no Docker engine here: tests run on this machine (local sandbox)")
    if SHARED and HAS_DOCKER:
        docker = True
    with st.expander("Simulation (mock mode only)"):
        defects = st.slider("Initial defects", 0, 8, 2, key="defects")
        fault = st.toggle("Plan is wrong (exercises the outer cycle)", key="fault")
        gaming = st.toggle("Implementation edits the tests (exercises the veto)", key="gaming")
    st.divider()
    st.markdown("**Display**")
    live = st.toggle("Show live progress", value=True, key="live")
    expand_thinking = st.toggle("Expand the thought process", value=False, key="expand_thinking")
    show_trail = st.toggle("Expand how the system decided", value=True, key="show_trail")


# ------------------------------------------------------------------------------- rendering
def chips(s: RunSummary) -> str:
    tone = {"shipped": "ok", "failed": "bad", "error": "bad", "clarify": "info",
            "unverified": "warn"}.get(s.status, "")
    word = {"shipped": "shipped" if s.system == "ostracon" else "answered",
            "failed": "failed", "error": "error", "clarify": "needs detail",
            "unverified": "unverified"}.get(s.status, s.status)
    meta = " · ".join(f"{k.lower()} {v}" for k, v in s.metrics.items())
    return (f"<span class='ost-chip sys'>{esc(s.label)}</span>"
            f"<span class='ost-chip {tone}'>{esc(word)}</span>"
            f"<div class='ost-meta'>{esc(meta)}</div>")


def step_line(e: Event) -> str:
    detail = esc((e.detail or "").replace(chr(10), " ")[:140])
    if e.kind == "decision":
        return (f"<div class='ost-step'>&#8627; <b>{esc(e.title)}</b> "
                f"<code>{esc(e.data.get('rule', ''))}</code> <span class='what'>{detail}</span></div>")
    return (f"<div class='ost-step'><span class='who'>{esc(e.actor)}</span>"
            f"<span class='what'>{KIND_VERB.get(e.kind, e.kind)}</span> <b>{esc(e.title)}</b> "
            f"<span class='what'>{detail}</span></div>")


def outcome_card(s: RunSummary) -> str:
    ostracon = s.system == "ostracon"
    if s.status == "clarify":
        qs = "".join(f"<li>{esc(q)}</li>" for q in s.clarification_questions)
        return (f"<div class='ost-card ask'><b>More detail is needed before building the tool.</b>"
                f"<ul style='margin:.4rem 0 .2rem 1rem'>{qs}</ul>"
                f"Reply below with your answers and the run starts again with them.</div>")
    if s.status == "shipped":
        head = "Shipped" if ostracon else "Answered"
        why = "" if s.reason.strip().lower() == "shipped" else f" — {esc(s.reason)}"
        return (f"<div class='ost-card ok'><b>{head}</b>{why or ' — every check passed'}</div>")
    if s.status == "unverified":
        return ("<div class='ost-card warn'><b>Written, but not tested</b> — no test suite could be validated, "
                "so the code was produced without one. It may well work; nothing has checked it.</div>")
    head = ("Run did not produce a working tool" if ostracon
            else "Run did not finish successfully")
    return f"<div class='ost-card bad'><b>{head}</b> — {esc(s.reason)}</div>"


def decision_trail(s: RunSummary) -> str:
    lines = []
    for e in s.by_kind("decision"):
        if e.data.get("rule") == "review":
            checks = e.data.get("checks") or []
            marks = " ".join(f"{'✓' if c['passed'] else '✗'} {esc(c['name'])}" for c in checks)
            lines.append(f"<div>step {e.step:02d} · <b>{esc(e.title)}</b> "
                         f"<span class='arrow'>{marks}</span></div>")
        else:
            lines.append(f"<div>step {e.step:02d} · <b>{esc(e.title)}</b> "
                         f"<code>{esc(e.data.get('rule', ''))}</code> "
                         f"<span class='arrow'>{esc(e.detail)[:150]}</span></div>")
    if not lines:
        return ""
    return "<div class='ost-trail'>" + "".join(lines) + "</div>"


def details_tabs(s: RunSummary, key: str) -> None:
    """The five views of a run."""
    tab_time, tab_think, tab_dec, tab_result, tab_logs = st.tabs(
        ["Timeline", "Thinking", "Decision log", "Result", "Logs"])

    with tab_time:
        st.caption("Everything the system did, in order. Expand a step for its details.")
        for e in s.events:
            head = f"[{e.step:02d}] {e.actor} {KIND_VERB.get(e.kind, e.kind)}: {e.title}"
            with st.expander(head, expanded=e.title.startswith(("VETO", "oscillation"))):
                if e.kind in ("thinking", "action"):
                    st.code(e.detail or "—", language=None)
                else:
                    st.write(e.detail or "—")
                if e.data:
                    st.json({k: v for k, v in e.data.items() if k != "checks"}, expanded=False)
                for c in e.data.get("checks") or []:
                    st.markdown(f"{'PASS' if c['passed'] else 'FAIL'} — **{c['name']}**: "
                                f"{c['evidence']}")

    with tab_think:
        thoughts = s.by_kind("thinking")
        if not thoughts:
            st.info("No model output was recorded: in mock mode no model is called (scripted replies "
                    "with injected bugs). "
                    "Run with a model to see what each agent said.")
        for e in thoughts:
            st.markdown(f"**step {e.step:02d} · {e.actor}: {e.title}**")
            st.code(e.detail, language=None)

    with tab_dec:
        st.caption("Every choice the system made: where the run went next, which rule fired, "
                   "why, and the evidence. Each follows the numbered step shown.")
        decisions = [e for e in s.by_kind("decision") if e.data.get("rule") != "review"]
        reviews = [e for e in s.by_kind("decision") if e.data.get("rule") == "review"]
        if not decisions and not reviews:
            st.info("No routing decisions were recorded: this system has no routing "
                    "(a single model call).")
        for e in decisions:
            st.markdown(f"**after step {e.step:02d}: {e.title}**  ·  `{e.data.get('rule', '')}`")
            st.write(e.detail)
            if e.data.get("evidence"):
                st.json(e.data["evidence"], expanded=False)
        if reviews:
            st.markdown("#### Reviewer verdicts")
            for e in reviews:
                st.markdown(f"**step {e.step:02d}: {e.title}**")
                for c in e.data.get("checks") or []:
                    st.markdown(f"{'PASS' if c['passed'] else 'FAIL'} — **{c['name']}**: "
                                f"{c['evidence']}")

    with tab_result:
        if s.answer:
            st.markdown("**Run summary**")
            st.write(s.answer)
        if not s.files:
            st.info("No files were produced.")
        for path, src in s.files.items():
            st.markdown(f"`{path}`")
            st.code(src, language="python")
        if s.files:
            st.download_button("Download the code (JSON)", json.dumps(s.files, indent=2),
                               f"{s.system}_code.json", key=f"dl-code-{key}")
        if s.tests:
            st.markdown("#### Frozen test suite")
            st.caption("Written by the blind Test Author before any implementation existed, "
                       "then frozen. The Reviewer vetoes any diff that touches these.")
            for path, src in s.tests.items():
                st.markdown(f"`{path}`")
                st.code(src, language="python")

    with tab_logs:
        st.caption("The system's own log lines for this run. The download is the complete run: "
                   "settings, every event, every log line and the result.")
        if s.logs:
            st.dataframe(s.logs, width="stretch", hide_index=True)
        else:
            st.info("This run wrote no log lines.")
        st.download_button("Download the full run log (JSON)",
                           json.dumps(s.to_dict(), indent=2, default=str),
                           f"run_{s.system}_{s.started.replace(':', '').replace(' ', '_')}.json",
                           key=f"dl-log-{key}")
        with st.expander("Settings and raw trace"):
            st.json({"settings": s.settings, "raw": s.raw}, expanded=False)


def render_reply(s: RunSummary, key: str) -> None:
    """One system's answer, in reading order: who and how it went, how it thought, what it
    decided, the outcome, the code, then everything else under Details."""
    st.markdown(chips(s), unsafe_allow_html=True)
    thoughts = s.by_kind("thinking")
    if thoughts:
        with st.expander(f"Thought process · {len(thoughts)} steps", expanded=expand_thinking):
            for e in thoughts:
                st.markdown(f"**{e.actor}** · {e.title}")
                st.code(e.detail, language=None)
    trail = decision_trail(s)
    if trail:
        n = len(s.by_kind("decision"))
        with st.expander(f"How it decided · {n} decision{'s' if n != 1 else ''}",
                         expanded=show_trail):
            st.markdown(trail, unsafe_allow_html=True)
    st.markdown(outcome_card(s), unsafe_allow_html=True)
    if s.answer:
        st.markdown(s.answer)
    main_file = next((p for p in s.files if p.endswith("__main__.py")), next(iter(s.files), None))
    if main_file:
        st.markdown(f"`{main_file}`")
        st.code(s.files[main_file], language="python")
    if s.system == "ostracon" and s.raw.get("contained") is False and \
            s.settings.get("mode") != "mock":
        st.warning("These tests ran outside Docker. The result is still valid as a "
                   "measurement but must be labelled uncontained.")
    with st.expander("Details · timeline, thinking, decisions, result, logs"):
        details_tabs(s, key)


def run_live(label: str, start) -> RunSummary:
    """Run the system inside a collapsing status panel that shows each step as it happens."""
    with st.status(f"{label} is working…", expanded=live) as panel:
        box = st.empty()
        lines: list[str] = []

        def on_event(e: Event) -> None:
            lines.append(step_line(e))
            box.markdown("".join(lines[-40:]), unsafe_allow_html=True)

        s = start(on_event)
        steps = len(s.events)
        panel.update(label=f"{label} · {steps} steps · {s.metrics.get('Wall time', '')}",
                     state="complete" if s.status in ("shipped", "clarify", "unverified") else "error",
                     expanded=False)
    return s


# ------------------------------------------------------------------------------- conversation
if not ss.turns:
    st.markdown("<div class='ost-hero'><div class='ost-logo'>⚒</div>"
                "<h1>What should we build?</h1>"
                "<p>Describe a command-line tool. Ostracon's three agents plan it, write blind tests "
                "and build it; a test runner and a rule-based reviewer check it.</p></div>", unsafe_allow_html=True)
    cols = st.columns(2)
    for i, example in enumerate(EXAMPLES):
        cols[i % 2].button(example, key=f"example-{i}", width="stretch",
                           on_click=queue, args=(example,))

for t, turn in enumerate(ss.turns):
    if turn["role"] == "user":
        with st.chat_message("user", avatar=AVATAR["user"]):
            st.markdown(turn["text"])
            if turn.get("saved"):
                st.caption(f"saved run from {turn['saved']}")
    else:
        runs = [RunSummary.from_dict(r) for r in turn["runs"]]
        for i, s in enumerate(runs):
            with st.chat_message("assistant", avatar=AVATAR.get(s.system, AVATAR["ostracon"])):
                render_reply(s, key=f"{t}-{i}")

placeholder = ("Answer the questions above…" if ss.awaiting
               else "Describe a command-line tool to build…")
prompt = st.chat_input(placeholder, key="prompt") or ss.pop("queued", None)

if prompt:
    awaiting, ss.awaiting = ss.awaiting, None
    request, clarification = (awaiting, prompt) if awaiting else (prompt, "")
    ss.turns.append({"role": "user", "text": prompt})
    with st.chat_message("user", avatar=AVATAR["user"]):
        st.markdown(prompt)

    results: list[RunSummary] = []
    with st.chat_message("assistant", avatar=AVATAR["ostracon"]):
        s = None
        if ost_real and SHARED and not docker_available():
            # the sandbox would fall back to running the model's code on this computer
            st.error("Docker is not answering, so this real-model run was not started: on a "
                     "shared console the code a model writes only runs in a container.")
        else:
            s = run_live("Ostracon", lambda on_event: run_ostracon(
                request, rung=rung, mode="ollama" if ost_real else "mock",
                budget=Budget(max_repair=max_repair, max_replan=max_replan),
                world=FakeWorld(bugs=defects, fault=fault, gaming=gaming),
                local_sandbox=not docker, clarification=clarification, on_event=on_event,
                model=ost_model))
        if s:
            render_reply(s, key=f"new-{len(ss.turns)}-o")
            results.append(s)
    for s in results:
        s.raw["saved_as"] = save_run(s, RUNS).name
    if results:
        ss.turns.append({"role": "assistant", "runs": [s.to_dict() for s in results]})
    if any(s.system == "ostracon" and s.status == "clarify" for s in results):
        ss.awaiting = request
