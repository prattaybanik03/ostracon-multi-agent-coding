"""Ask the Developer for source files as plain text blocks, not as JSON.

Putting Python source inside a JSON string forces the model to escape every quote, backslash and
newline correctly in one unbroken pass. Small models get it wrong often. Plain blocks need no
escaping:

    <<<FILE tool/__main__.py>>>
    import sys
    print(sys.argv)
    <<<END>>>

The reply is parsed here. A reply in the old JSON shape ({"files": {...}}) is still accepted, so a
model that ignores the instruction costs nothing. Anything else is retried once with a note saying
what was wrong, then fails with the same named error (model_output_invalid) as the JSON path.

The Developer and the one-shot baseline (B0) both answer in this format.
"""
from __future__ import annotations

import re

from .llm import LLM, Completion, extract_json
from .model_json import ModelOutputError

END = "<<<END>>>"
_START = re.compile(r"^<<<FILE\s+(\S.*?)\s*>>>\s*$")
_FENCE = chr(96) * 3

RETRY_NOTE = (
    chr(10) + chr(10) + "Your previous reply could not be read ({error}). Reply again with ONLY the "
    "files, no explanation before or after, each as a block exactly like this, with the file's "
    "contents as plain text (no JSON, no quoting, no code fence):" + chr(10)
    + "<<<FILE tool/__main__.py>>>" + chr(10) + "...contents..." + chr(10) + "<<<END>>>"
)


def _reason(err: Exception) -> str:
    """What was wrong, said so the model can act on it. A block error is already plain; the JSON
    parser's own message (for a reply that was never JSON) is not."""
    message = str(err)
    return message if message.startswith("file ") else "the files were not written as <<<FILE>>> blocks"


def _unfence(body: str) -> str:
    """Drop one code fence wrapped around a whole file, which models add out of habit."""
    lines = body.strip(chr(10)).split(chr(10))
    if len(lines) >= 2 and lines[0].lstrip().startswith(_FENCE) and lines[-1].strip() == _FENCE:
        return chr(10).join(lines[1:-1])
    return body


def parse_file_blocks(text: str) -> dict[str, str]:
    """{path: contents} from <<<FILE path>>> ... <<<END>>> blocks; prose around them is ignored.

    Raises ValueError for a block that is never closed (a truncated reply must not become a
    half-written file) or for a block that starts before the previous one ended.
    """
    files: dict[str, str] = {}
    path: str | None = None
    buf: list[str] = []
    for raw in text.split(chr(10)):
        line = raw.rstrip(chr(13))
        start = _START.match(line)
        if start:
            if path is not None:
                raise ValueError(f"file {path!r} was not closed before the next file started")
            path, buf = start.group(1).strip("`'\" "), []
        elif path is not None and line.strip() == END:
            body = _unfence(chr(10).join(buf))
            files[path] = (body.strip(chr(10)) + chr(10)) if body.strip() else ""
            path = None
        elif path is not None:
            buf.append(line)
    if path is not None:
        raise ValueError(f"file {path!r} was not closed (the reply may have been cut off)")
    return files


def _python_dict(text: str) -> dict | None:
    """A Python-style dict literal ({'path': 'code'}), which models write when shown JSON."""
    import ast
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start:
        return None
    try:
        value = ast.literal_eval(text[start:end + 1])
    except (ValueError, SyntaxError, MemoryError, RecursionError):
        return None
    return value if isinstance(value, dict) else None


_MD_BLOCK = re.compile(r"^" + _FENCE + r"[ ]*([A-Za-z0-9_+-]*)[ ]*" + chr(10) + r"(.*?)^" + _FENCE + r"[ ]*$",
                       re.DOTALL | re.MULTILINE)
_MD_PATH = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_./-]*\.py")
_MD_PYTHON = {"", "python", "py", "python3"}
TOOL_ENTRY = "tool/__main__.py"
TEST_FILE = "tests/test_tool.py"


def _clean_path(raw: str) -> str:
    path = raw.strip().strip("`'\"*#: ").replace(chr(92), "/")
    while path.startswith("./"):
        path = path[2:]
    return path


def parse_markdown_files(text: str) -> dict[str, str]:
    """{path: contents} from a chatty Markdown reply: prose with a fenced Python block per file.

    A small model often ignores the block format and answers like a chat assistant, with perfectly
    good code. The file name for each fenced block comes from, in order: a first-line comment
    (`# tool/__main__.py`), the last `*.py` name mentioned in the prose or heading just before the
    block, then a default (a block that defines tests is the test file, any other is the tool).
    Fences in another language (json, bash, text, ...) are not files and are skipped. Used only
    after every stricter format has failed, so it cannot change how a readable reply is read.
    """
    text = text.replace(chr(13), "")
    files: dict[str, str] = {}
    previous_end = 0
    for block in _MD_BLOCK.finditer(text):
        language, body = block.group(1).lower(), block.group(2)
        prose, previous_end = text[previous_end:block.start()], block.end()
        if language not in _MD_PYTHON or not body.strip():
            continue
        lines = body.split(chr(10))
        first = lines[0].strip()
        header = re.match(r"#\s*(?:file(?:name)?\s*:\s*)?(\S+\.py)\s*$", first, re.IGNORECASE)
        if header:
            path, body = _clean_path(header.group(1)), chr(10).join(lines[1:])
        else:
            mentioned = _MD_PATH.findall(prose)
            if mentioned:
                path = _clean_path(mentioned[-1])
            else:
                path = TEST_FILE if re.search(r"^\s*def test_", body, re.MULTILINE) else TOOL_ENTRY
        files[path] = body.strip(chr(10)) + chr(10)
    if files and not any(p.startswith("tool/") or p.endswith("__main__.py") for p in files):
        raise ValueError("no file for the tool itself in the reply")
    return files


def parse_reply(text: str) -> dict:
    """{"files": {...}} from a block reply, falling back to JSON, then to a Python dict literal."""
    if "<<<FILE" in text:
        files = parse_file_blocks(text)
        if files:
            return {"files": files}
    try:
        parsed = extract_json(text)
    except ValueError:
        parsed = _python_dict(text)
        if parsed is None:
            markdown = parse_markdown_files(text)
            if markdown:
                return {"files": markdown}
            raise
    if "files" not in parsed and parsed and all(
            isinstance(k, str) and ("/" in k or k.endswith(".py")) for k in parsed):
        parsed = {"files": parsed}               # a bare {path: contents} mapping
    files = parsed.get("files", {})
    if not isinstance(files, dict) or not all(
            isinstance(k, str) and isinstance(v, str) for k, v in files.items()):
        raise ValueError("'files' must map file paths to file contents")
    if not files:                                # a JSON fragment inside prose is not a reply
        markdown = parse_markdown_files(text)
        if markdown:
            return {"files": markdown}
    return {"files": files}


def complete_files(llm: LLM, trace, system: str, user: str, role: str,
                   **sampling) -> tuple[dict, Completion]:
    """Return ({"files": {path: contents}}, the completion), retrying once on an unreadable reply."""
    first = llm.complete(system, user, role=role, **sampling)
    try:
        return parse_reply(first.text), first
    except ValueError as err:
        trace.add(role, "unreadable reply, retrying", str(err)[:120],
                  latency_ms=first.latency_ms, tokens_in=first.tokens_in,
                  tokens_out=first.tokens_out,
                  extra={"finish_reason": first.finish or "unknown"})
        second = llm.complete(system, user + RETRY_NOTE.format(error=_reason(err)), role=role,
                              **sampling)
        try:
            return parse_reply(second.text), second
        except ValueError as err2:
            trace.add(role, "unreadable reply, retry failed", str(err2)[:120],
                      latency_ms=second.latency_ms, tokens_in=second.tokens_in,
                      tokens_out=second.tokens_out,
                      extra={"finish_reason": second.finish or "unknown"})
            raise ModelOutputError(role, str(err2)[:160], raw=second.text,
                                   what="file blocks") from err2
