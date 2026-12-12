"""A chatty Markdown reply with good code in it is a reply, not a failure.

In an earlier development run, one configuration lost 23 of its 48 runs to "unreadable reply": the
model answered like a chat assistant (prose and a fenced code block per file), the parser wanted
`<<<FILE>>>` blocks or JSON, and the retry was answered the same way. The replies in
tests/fixtures/recorded_replies/chat_* are real ones.
"""
import ast
from pathlib import Path

import pytest

from ostracon.file_blocks import RETRY_NOTE, complete_files, parse_markdown_files, parse_reply
from ostracon.llm import LLM, Completion
from ostracon.telemetry import Trace

FENCE = chr(96) * 3
FIXTURES = sorted((Path(__file__).parent / "fixtures" / "recorded_replies").glob("chat_*.txt"))


def fenced(body, language="python"):
    return f"{FENCE}{language}\n{body}\n{FENCE}"


def test_there_are_recorded_replies_to_read():
    assert len(FIXTURES) >= 6


@pytest.mark.parametrize("path", FIXTURES, ids=lambda p: p.stem)
def test_every_recorded_unreadable_reply_now_yields_the_tool(path):
    files = parse_reply(path.read_text(encoding="utf-8"))["files"]
    assert "tool/__main__.py" in files
    for source in files.values():
        ast.parse(source)                               # real, compilable Python
    if "def test_" in path.read_text(encoding="utf-8"):
        assert "tests/test_tool.py" in files and "def test_" in files["tests/test_tool.py"]
        assert "def test_" not in files["tool/__main__.py"]


def test_a_heading_names_the_file():
    text = f"### tool/__main__.py\n{fenced('print(1)')}\n\n### tests/test_tool.py\n{fenced('def test_a():' + chr(10) + '    pass')}"
    assert parse_markdown_files(text) == {"tool/__main__.py": "print(1)\n",
                                          "tests/test_tool.py": "def test_a():\n    pass\n"}


def test_the_last_file_mentioned_before_a_block_names_it():
    text = f"We will create `tool/cli.py` and then wire it into `tool/__main__.py`:\n{fenced('x = 1')}"
    assert list(parse_markdown_files(text)) == ["tool/__main__.py"]


def test_a_first_line_comment_names_the_file_and_is_dropped():
    text = fenced("# tool/helpers.py\ndef f():\n    return 1\n\n") + "\n" + fenced("# tool/__main__.py\nimport sys")
    files = parse_markdown_files(text)
    assert files == {"tool/helpers.py": "def f():\n    return 1\n", "tool/__main__.py": "import sys\n"}


def test_with_no_name_a_test_block_is_the_tests_and_any_other_is_the_tool():
    text = "Here it is:\n" + fenced("import sys") + "\nand the tests:\n" + fenced("def test_x():\n    assert True")
    assert set(parse_markdown_files(text)) == {"tool/__main__.py", "tests/test_tool.py"}


def test_fences_in_other_languages_are_not_files():
    text = fenced("pip install x", "bash") + "\n" + fenced('{"a": 1}', "json") + "\n" + fenced("import sys")
    assert list(parse_markdown_files(text)) == ["tool/__main__.py"]


def test_a_reply_with_tests_but_no_tool_is_refused():
    with pytest.raises(ValueError):
        parse_markdown_files(f"### tests/test_tool.py\n{fenced('def test_a():' + chr(10) + '    pass')}")


def test_prose_with_no_code_is_still_an_error():
    with pytest.raises(ValueError):
        parse_reply("Let's start by creating the basic structure of the tool.")


def test_a_reply_that_was_readable_before_is_read_exactly_as_before():
    blocks = "<<<FILE tool/__main__.py>>>\nprint(1)\n<<<END>>>"
    assert parse_reply(blocks) == {"files": {"tool/__main__.py": "print(1)\n"}}
    assert parse_reply('{"files": {"tool/__main__.py": "print(2)\\n"}}') == {"files": {"tool/__main__.py": "print(2)\n"}}
    assert parse_reply("{'tool/__main__.py': 'print(3)'}")["files"] == {"tool/__main__.py": "print(3)"}
    # Markdown around real blocks is still ignored, and the blocks win over a fenced snippet
    mixed = f"Sure!\n{fenced('ignored = True')}\n<<<FILE tool/__main__.py>>>\nprint(4)\n<<<END>>>"
    assert parse_reply(mixed) == {"files": {"tool/__main__.py": "print(4)\n"}}


def test_a_json_fragment_inside_prose_does_not_hide_the_code():
    text = f'We keep the counts in a dict like {{"a": 1}}.\n### tool/__main__.py\n{fenced("print(5)")}'
    assert parse_reply(text)["files"] == {"tool/__main__.py": "print(5)\n"}


def test_windows_line_endings_are_read():
    text = f"### tool/__main__.py\r\n{FENCE}python\r\nprint(6)\r\n{FENCE}\r\n"
    assert parse_markdown_files(text) == {"tool/__main__.py": "print(6)\n"}


# --- the retry --------------------------------------------------------------------------------

class Scripted(LLM):
    name = "scripted"

    def __init__(self, *replies):
        self.replies, self.prompts = list(replies), []

    def complete(self, system, user, **kw):
        self.prompts.append(user)
        return Completion(text=self.replies[min(len(self.prompts), len(self.replies)) - 1])


def test_a_markdown_reply_is_accepted_on_the_first_try_without_a_retry():
    llm = Scripted(f"Let's start.\n### tool/__main__.py\n{fenced('print(7)')}")
    files, _ = complete_files(llm, Trace(), "sys", "user", "developer")
    assert files["files"] == {"tool/__main__.py": "print(7)\n"} and len(llm.prompts) == 1


def test_the_retry_names_the_problem_in_plain_words_and_not_the_json_parsers_message():
    llm = Scripted("I will think about it.", "<<<FILE tool/__main__.py>>>\nprint(8)\n<<<END>>>")
    files, _ = complete_files(llm, Trace(), "sys", "user", "developer")
    retry = llm.prompts[1]
    assert "could not be read" in retry and "<<<FILE" in retry and "ONLY the files" in retry
    assert "Expecting" not in retry and "JSON object" not in retry
    assert RETRY_NOTE.split("{error}")[0].strip() in retry
    assert files["files"] == {"tool/__main__.py": "print(8)\n"}


def test_a_block_that_was_never_closed_is_still_reported_as_such():
    llm = Scripted("<<<FILE tool/__main__.py>>>\nprint(9)", "<<<FILE tool/__main__.py>>>\nprint(9)\n<<<END>>>")
    complete_files(llm, Trace(), "sys", "user", "developer")
    assert "was not closed" in llm.prompts[1]
