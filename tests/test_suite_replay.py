"""Replays of real Test Author replies through the real gate.

B2 and B3 runs could die at the Test Author gate of
`NameError: name 'os' is not defined`: after a rejection the model was shown its own suite with the
helper inserted, copied the helper's `run` function and left the imports above it behind. Nothing
in the mock-model tests could show it, because it needs the model's actual text. These tests use
that text (tests/fixtures/recorded_replies/) and run the suite against an empty tool the way the
gate does.
"""
import json
from pathlib import Path

import pytest

from ostracon import nodes
from ostracon.guardrails.budget import Budget
from ostracon.guardrails.sandbox import run_tests
from ostracon.llm import LLM, Completion, extract_code
from ostracon.nodes import TEST_HELPER, Context, complete_header, normalise_suite
from ostracon.telemetry import Trace

FIXTURES = sorted((Path(__file__).parent / "fixtures" / "recorded_replies").glob("*_candidate*.txt"))
EMPTY_TOOL = {"tool/__init__.py": "", "tool/__main__.py": ""}


def on_an_empty_tool(source: str):
    return run_tests(EMPTY_TOOL, {"tests/test_acceptance.py": source}, force_local=True).report


def test_there_are_recorded_replies_to_replay():
    assert len(FIXTURES) >= 8


@pytest.mark.parametrize("path", FIXTURES, ids=lambda p: p.stem)
def test_a_recorded_reply_no_longer_dies_of_the_missing_names(path):
    raw = extract_code(path.read_text(encoding="utf-8"))
    # the reply as recorded really did crash: this keeps the test honest about what it replays
    before = on_an_empty_tool(raw)
    assert any("NameError" in c.message for c in before.cases)

    after = on_an_empty_tool(normalise_suite(raw))
    assert not any("NameError" in c.message for c in after.cases), [c.message for c in after.cases]
    assert after.total >= 2


def test_most_recorded_replies_now_pass_the_gate_outright():
    """Some replies carry a separate mistake of the model's own (for example writing bytes with
    `write_text`); the gate still rejects those and the model is told. The rest become valid."""
    clean = 0
    for path in FIXTURES:
        after = on_an_empty_tool(normalise_suite(extract_code(path.read_text(encoding="utf-8"))))
        clean += {c.kind for c in after.cases} == {"assertion"} and after.failed == after.total
    assert clean >= len(FIXTURES) // 2


def test_a_suite_that_uses_only_what_it_defines_is_not_touched():
    src = "import os\n\n_ROOT = os.getcwd()\n\n\ndef test_x():\n    assert _ROOT\n"
    assert complete_header(src) == src


def test_missing_imports_and_root_are_added_once_and_the_result_parses():
    src = "def run():\n    return os.environ, sys.argv, _ROOT\n\n\ndef test_x():\n    assert run()\n"
    fixed = complete_header(src)
    assert fixed.endswith(src)
    head = fixed[:-len(src)]
    assert head.count("import os") == 1 and "import sys" in head and "_ROOT = os.getcwd()" in head
    compile(fixed, "<suite>", "exec")


def test_the_helper_is_complete_by_itself():
    assert complete_header(TEST_HELPER) == TEST_HELPER


# --- the model is shown what it wrote, not what the system made of it -------------------------

class Scripted(LLM):
    name = "scripted"

    def __init__(self, *replies):
        self.replies, self.calls = list(replies), []

    def complete(self, system, user, **kw):
        self.calls.append(user)
        text = self.replies[min(len(self.calls), len(self.replies)) - 1]
        return Completion(text=text, latency_ms=1, tokens_in=1, tokens_out=1)


PASSES_ON_AN_EMPTY_TOOL = ("```python\nimport subprocess, sys\n\n"
                           "def test_exits_cleanly():\n"
                           "    r = subprocess.run([sys.executable, '-m', 'tool'], capture_output=True, text=True)\n"
                           "    assert r.returncode == 0\n```")
GOOD = ("```python\nimport subprocess, sys\n\n"
        "def test_prints_three():\n"
        "    r = subprocess.run([sys.executable, '-m', 'tool'], capture_output=True, text=True)\n"
        "    assert r.stdout.strip() == '3'\n\n"
        "def test_prints_it_with_a_newline():\n"
        "    r = subprocess.run([sys.executable, '-m', 'tool'], capture_output=True, text=True)\n"
        "    assert r.stdout == '3\\n'\n\n"
        "def test_exit_code_zero_and_output():\n"
        "    r = subprocess.run([sys.executable, '-m', 'tool'], capture_output=True, text=True)\n"
        "    assert r.returncode == 0 and r.stdout\n```")


def test_after_a_rejection_the_model_sees_its_own_suite_not_the_helper():
    llm = Scripted(PASSES_ON_AN_EMPTY_TOOL, GOOD)
    ctx = Context(llm=llm, trace=Trace(), budget=Budget(), mode="ollama", force_local_sandbox=True)
    out = nodes.testauthor(ctx)({"spec": {"request": "print 3"}, "nodes": 0})
    assert len(llm.calls) == 2
    previous = json.loads(llm.calls[1])["previous_suite"]["tests/test_acceptance.py"]
    assert "def test_exits_cleanly" in previous
    assert "_ROOT" not in previous and "def run(" not in previous       # no helper shown to the model
    assert out["tests_frozen"] and TEST_HELPER.split(chr(10))[0] in out["tests"]["tests/test_acceptance.py"]


# --- a rejection says what was wrong, so the model can fix it -----------------------------------

LINE_COUNT_REQUEST = ("a command-line tool, run as `python -m tool FILE`, that prints the number of lines in the "
                      "text file FILE followed by a newline. A last line without a trailing newline still "
                      "counts, and an empty file has 0 lines. Example: if FILE holds the three lines `a`, "
                      "`b` and `c`, the output is `3`.")


def test_a_real_rejection_names_the_removed_test_and_the_reason_not_a_false_count():
    """The recorded first candidate for `line-count`: all three tests fail on an empty tool, but one
    asserts an exit status the request never states. The old message said "only 2 of 3 tests fail on
    an empty tool", which is false and which the model could not act on: it sent the same suite back
    three times."""
    from ostracon.guardrails.oracle_gate import assess_empty_tool_run
    path = Path(__file__).parent / "fixtures" / "recorded_replies" / "gate_line-count_first.txt"
    suite = normalise_suite(extract_code(path.read_text(encoding="utf-8")))
    verdict, _, dropped, why = assess_empty_tool_run(suite, on_an_empty_tool(suite), LINE_COUNT_REQUEST)
    assert verdict == "invalid"
    assert list(dropped) == ["test_count_lines_in_missing_file"]
    assert "test_count_lines_in_missing_file" in why and "exit status 1" in why
    assert "fail on an empty tool" not in why


def test_the_model_is_told_to_replace_the_removed_test_and_not_to_repeat_itself():
    one_bad = ("import subprocess, sys\n\n"
               "def test_counts(tmp_path):\n    f = tmp_path / 'a.txt'\n    f.write_text('a' + chr(10) + 'b' + chr(10) + 'c')\n"
               "    r = subprocess.run([sys.executable, '-m', 'tool', str(f)], capture_output=True, text=True)\n"
               "    assert r.stdout.strip() == '3'\n\n"
               "def test_empty(tmp_path):\n    f = tmp_path / 'e.txt'\n    f.write_text('')\n"
               "    r = subprocess.run([sys.executable, '-m', 'tool', str(f)], capture_output=True, text=True)\n"
               "    assert r.stdout.strip() == '0'\n\n"
               "def test_missing(tmp_path):\n"
               "    r = subprocess.run([sys.executable, '-m', 'tool', str(tmp_path / 'no.txt')], capture_output=True, text=True)\n"
               "    assert r.returncode == 1\n")
    llm = Scripted("```python\n" + one_bad + "```", "```python\n" + one_bad + "```")
    ctx = Context(llm=llm, trace=Trace(), budget=Budget(max_test_candidates=2), mode="ollama",
                  force_local_sandbox=True)
    out = nodes.testauthor(ctx)({"spec": {"request": LINE_COUNT_REQUEST}, "nodes": 0})
    assert not out["tests_frozen"]
    second = json.loads(llm.calls[1])["validation_feedback"]
    assert "test_missing" in second and "exit status 1" in second
    assert "Replace each removed test" in second and "Do not return the same suite again" in second
