"""The Developer writes source files as plain text blocks instead of JSON strings.

Why: source code inside a JSON string must have every quote, backslash and newline escaped
correctly, and small models often get that wrong. Plain blocks need no escaping.
"""
import pytest

from ostracon.file_blocks import complete_files, parse_file_blocks, parse_reply
from ostracon.guardrails.budget import Budget
from ostracon.llm import Completion
from ostracon.model_json import ModelOutputError
from ostracon.nodes import Context, developer
from ostracon.telemetry import Trace

FENCE = chr(96) * 3


def test_both_unreadable_completions_are_counted():
    class InvalidLLM:
        def complete(self, *args, **kwargs):
            return Completion(text="not a file reply", tokens_in=10, tokens_out=5,
                              latency_ms=7, model="scripted")

    trace = Trace()
    with pytest.raises(ModelOutputError):
        complete_files(InvalidLLM(), trace, "system", "user", "developer")
    assert trace.tokens == 30
    assert len(trace.rows) == 2


def block(path, body):
    return f"<<<FILE {path}>>>\n{body}\n<<<END>>>\n"


def test_one_file_is_read_with_a_trailing_newline():
    out = parse_file_blocks(block("tool/__main__.py", "print(1)"))
    assert out == {"tool/__main__.py": "print(1)\n"}


def test_several_files_and_surrounding_prose():
    reply = ("Here you go.\n" + block("tool/__init__.py", "") + "some words\n"
             + block("tool/__main__.py", "import sys\nprint(sys.argv)") + "Done.")
    assert parse_file_blocks(reply) == {"tool/__init__.py": "",
                                        "tool/__main__.py": "import sys\nprint(sys.argv)\n"}


def test_source_with_quotes_backslashes_and_braces_arrives_unchanged():
    code = ('import re\n'
            'PATTERN = re.compile(r"\\s+(\\d+)\\b")\n'
            'DOC = """a "quoted" doc with \\n and {braces}"""\n'
            'print(f"{PATTERN.pattern!r}")')
    out = parse_file_blocks(block("tool/__main__.py", code))
    assert out["tool/__main__.py"] == code + "\n"


def test_text_that_only_looks_like_a_marker_is_just_content():
    code = 'MARK = "<<<FILE x>>>"\nprint("<<<END>>> not at line start")'
    out = parse_file_blocks(block("tool/__main__.py", code))
    assert out["tool/__main__.py"] == code + "\n"


def test_a_code_fence_around_a_whole_file_is_removed():
    body = f"{FENCE}python\nprint(1)\n{FENCE}"
    assert parse_file_blocks(block("tool/__main__.py", body)) == {"tool/__main__.py": "print(1)\n"}


def test_windows_line_endings_are_tolerated():
    reply = "<<<FILE tool/__main__.py>>>\r\nprint(1)\r\n<<<END>>>\r\n"
    assert parse_file_blocks(reply) == {"tool/__main__.py": "print(1)\n"}


def test_a_path_wrapped_in_quotes_or_backticks_is_cleaned():
    assert list(parse_file_blocks(block(f"{chr(96)}tool/a.py{chr(96)}", "x = 1"))) == ["tool/a.py"]


def test_a_block_that_is_never_closed_is_an_error_not_a_half_written_file():
    with pytest.raises(ValueError, match="cut off"):
        parse_file_blocks("<<<FILE tool/__main__.py>>>\nprint(1)\n")


def test_a_new_file_starting_inside_an_unclosed_one_is_an_error():
    with pytest.raises(ValueError, match="not closed"):
        parse_file_blocks("<<<FILE a.py>>>\nx\n<<<FILE b.py>>>\ny\n<<<END>>>\n")


def test_the_old_json_shape_is_still_accepted():
    assert parse_reply('{"files": {"tool/__main__.py": "print(1)\\n"}}') == {
        "files": {"tool/__main__.py": "print(1)\n"}}


def test_blocks_win_over_json_in_the_same_reply():
    reply = block("tool/a.py", "x = 1") + '{"files": {"tool/b.py": "y"}}'
    assert parse_reply(reply) == {"files": {"tool/a.py": "x = 1\n"}}


@pytest.mark.parametrize("text", ["I could not do it.", '{"files": ["a"]}', '{"files": {"a": 1}}',
                                  "<<<FILE>>>\nx\n<<<END>>>"])
def test_unreadable_replies_are_errors(text):
    with pytest.raises(ValueError):
        parse_reply(text)


class Scripted:
    """Replies one scripted text per call."""

    def __init__(self, *texts):
        self.texts, self.prompts = list(texts), []

    def complete(self, system, user, **kw):
        self.prompts.append(user)
        return Completion(self.texts.pop(0), tokens_in=10, tokens_out=5, latency_ms=1)


def test_an_unreadable_first_reply_is_retried_once_with_a_note():
    llm, trace = Scripted("no files here", block("tool/a.py", "x = 1")), Trace(task_id="t", rung="b3")
    parsed, c = complete_files(llm, trace, "sys", "user", "developer")
    assert parsed == {"files": {"tool/a.py": "x = 1\n"}} and c.tokens_out == 5
    assert "could not be read" in llm.prompts[1] and "<<<FILE" in llm.prompts[1]
    assert any(r.event == "unreadable reply, retrying" for r in trace.rows)


def test_two_unreadable_replies_fail_with_the_named_error():
    with pytest.raises(ModelOutputError) as err:
        complete_files(Scripted("nope", "still nope"), Trace(task_id="t", rung="b3"),
                       "s", "u", "developer")
    assert err.value.kind == "model_output_invalid" and err.value.role == "developer"
    assert "developer returned invalid file blocks twice" in str(err.value)


def test_the_developer_node_writes_files_from_blocks_and_still_enforces_the_path_rules():
    reply = (block("tool/__init__.py", "") + block("tool/__main__.py", "print('hi')")
             + block("tests/test_x.py", "assert False") + block("conftest.py", "x")
             + block("tool/extra.py", "y = 1"))
    ctx = Context(llm=Scripted(reply), trace=Trace(task_id="t", rung="b3"), budget=Budget(),
                  mode="ollama")
    state = {"spec": {"name": "x"}, "plan": {"files": {"tool/__init__.py": "", "tool/__main__.py": ""}},
             "files": {}, "result": {}, "nodes": 0, "attempt": 0}
    out = developer(ctx)(state)
    assert sorted(out["files"]) == ["tool/__init__.py", "tool/__main__.py"]
    assert out["files"]["tool/__main__.py"] == "print('hi')\n"
    assert any("tests/test_x.py" in n for n in out["review_notes"])    # the attempt is evidence
