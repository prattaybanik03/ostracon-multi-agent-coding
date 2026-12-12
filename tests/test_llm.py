"""Ollama/model output cleanup: mistakes the model makes despite being told not to."""
from ostracon.llm import extract_code, extract_json

FENCED = '```python\ndef f():\n    return 1\n```'
PLAIN = 'def f():\n    return 1'


def test_strips_a_python_fence():
    assert extract_code(FENCED) == "def f():\n    return 1"


def test_leaves_unfenced_source_untouched():
    assert extract_code(PLAIN) == PLAIN


def test_tolerates_a_python_style_escaped_quote_inside_json():
    """Regression test for a real crash: the Developer wrote a Python string
    literal like 'it\\'s ok' straight into a JSON string value. \\' is a valid
    Python escape but not valid JSON, so json.loads raised JSONDecodeError and
    killed the whole run with a bare traceback instead of a recorded halt
    reason. A bare ' never needs escaping in JSON, so stripping the backslash
    is always safe."""
    raw = r'''{"greeting": "it\'s ok"}'''
    assert extract_json(raw) == {"greeting": "it's ok"}


def test_extract_json_accepts_raw_newline_inside_a_string():
    from ostracon.llm import extract_json
    raw = '{"files": {"a.py": "def f():\n    return 1\n"}}'
    assert extract_json(raw)["files"]["a.py"] == "def f():\n    return 1\n"
