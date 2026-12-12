"""normalize_package: the model won't reliably name its package `tool`.

Regression tests for a real failure found running against qwen2.5-coder:7b: on
every attempt across several runs, the Developer wrote internally-consistent
code (a flat script, or a package under some other name) but never once put
it at tool/__main__.py, even though the Planner's system prompt states that
requirement directly. Since every reference test invokes
`python -m tool ...`, a plan that doesn't produce that exact path can never
pass, no matter how correct the underlying logic is.

The sandbox writes a model's file only under tool/, so in a scored run the shim
helps an entry file under tool/ with another name. A flat script outside tool/
is not written at all.
"""
from ostracon.executor.package import normalize_package
from ostracon.guardrails.sandbox import run_tests

FLAT_TOOL = '''import sys

def count_words(path):
    with open(path) as f:
        return len(f.read().split())

if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("usage: wordcount FILE", file=sys.stderr)
        sys.exit(1)
    try:
        print(count_words(sys.argv[1]))
    except FileNotFoundError:
        print("File not found", file=sys.stderr)
        sys.exit(1)
'''

TEST_SUITE = '''import subprocess, sys

def test_counts_words(tmp_path):
    p = tmp_path / "a.txt"
    p.write_text("one two three")
    r = subprocess.run([sys.executable, "-m", "tool", str(p)],
                        capture_output=True, text=True)
    assert r.returncode == 0
    assert r.stdout.strip() == "3"
'''


def test_adds_a_shim_for_a_flat_entry_file():
    files = {"wordcount.py": FLAT_TOOL}
    out = normalize_package(files)
    assert out["tool/__main__.py"] == (
        "import runpy\nrunpy.run_path('wordcount.py', run_name='__main__')\n"
    )
    assert out["wordcount.py"] == FLAT_TOOL      # original file untouched


def test_leaves_an_existing_tool_main_alone():
    files = {"tool/__main__.py": "print('already correct')"}
    assert normalize_package(files) == files


def test_leaves_files_unchanged_when_no_entry_point_is_recognisable():
    files = {"helpers.py": "def add(a, b):\n    return a + b\n"}
    assert normalize_package(files) == files


def test_an_entry_file_under_tool_runs_via_python_dash_m_tool():
    """The end-to-end proof: an entry file under tool/ that is not __main__.py
    must still pass the reference suite's `python -m tool` invocation, with no
    Docker and no model involved."""
    outcome = run_tests(
        files={"tool/wordcount.py": FLAT_TOOL},
        tests={"tests/test_acceptance.py": TEST_SUITE},
        force_local=True,
    )
    assert outcome.report.green, outcome.report.raw
    assert outcome.ignored == []


def test_a_flat_entry_file_outside_tool_is_not_written():
    outcome = run_tests(
        files={"wordcount.py": FLAT_TOOL},
        tests={"tests/test_acceptance.py": TEST_SUITE},
        force_local=True,
    )
    assert not outcome.report.green
    assert outcome.ignored == ["wordcount.py"]
