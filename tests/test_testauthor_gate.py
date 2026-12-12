"""Test Author gate: route the model's subprocess boilerplate through a helper, prune ungrounded tests.

Cases are taken from recorded Test Author suites whose tests were checked against a correct tool.
"""
import subprocess
import sys

from ostracon.guardrails.oracle_gate import assess_empty_tool_run, ungrounded_tests
from ostracon.nodes import TEST_HELPER, normalise_suite
from ostracon.state import FailureCase, FailureReport

REQUEST = ("a command-line tool, run as `python -m tool FILE COLUMN VALUE`, that prints the header "
           "line followed by every data row whose COLUMN field equals VALUE. If FILE does not "
           "exist the tool prints nothing to standard output and exits with status 2. Example: "
           "the arguments `city paris` print `name,city`, `ann,paris` and `cy,paris`.")


# --- normalise_suite --------------------------------------------------------------------------

def test_a_suite_with_broken_boilerplate_is_rewritten_and_then_works(tmp_path):
    (tmp_path / "tool").mkdir()
    (tmp_path / "tool" / "__init__.py").write_text("")
    (tmp_path / "tool" / "__main__.py").write_text("import sys\nprint(sys.stdin.read()[::-1], end='')\n")
    broken = ("import subprocess, sys\n"
              "def test_reverse():\n"
              "    r = subprocess.run([sys.executable, '-m', 'tool'], input=b'abc', text=True)\n"
              "    assert r.stdout == 'cba'\n")
    fixed = normalise_suite(broken)
    assert fixed.startswith(TEST_HELPER) and "run(stdin='abc')" in fixed
    for name, src, want in (("test_fixed.py", fixed, 0), ("test_raw.py", broken, 1)):
        (tmp_path / name).write_text(src)
        done = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", name],
                              cwd=tmp_path, capture_output=True, text=True)
        assert (done.returncode == 0) == (want == 0), done.stdout


def test_a_suite_with_nothing_to_rewrite_is_returned_byte_for_byte():
    src = ("# a comment\nimport subprocess, sys\ndef test_x():\n"
           "    r = subprocess.run([sys.executable, '-m', 'tool'], check=True)\n")
    assert normalise_suite(src) == src


def test_a_suite_that_defines_its_own_run_or_needs_future_is_left_alone():
    own = "def run(*a):\n    return 1\n\ndef test_x():\n    assert run().returncode == 0\n"
    assert normalise_suite(own) == own
    fut = ("from __future__ import annotations\nimport subprocess, sys\ndef test_x():\n"
           "    subprocess.run([sys.executable, '-m', 'tool'], capture_output=True)\n")
    assert normalise_suite(fut) == fut


def test_unparseable_source_is_returned_unchanged():
    assert normalise_suite("def (") == "def ("


# --- ungrounded_tests --------------------------------------------------------------------------

def test_an_invented_error_message_is_ungrounded():
    src = ("def test_missing(tmp_path):\n"
           "    r = run('nope.csv', 'city', 'paris')\n"
           "    assert r.returncode == 2\n"
           "    assert 'File does not exist' in r.stderr\n")
    assert "File does not exist" in ungrounded_tests(src, REQUEST)["test_missing"]


def test_an_exit_code_the_request_never_states_is_ungrounded():
    src = "def test_bad_column():\n    assert run('f', 'x', 'y').returncode == 3\n"
    assert "exit status 3" in ungrounded_tests(src, REQUEST)["test_bad_column"]


def test_expectations_taken_from_the_request_or_the_tests_own_data_are_grounded():
    src = ("def test_example(tmp_path):\n"
           "    (tmp_path / 'd.csv').write_text('name,city\\nann,paris\\nzed,oslo\\n')\n"
           "    r = run(str(tmp_path / 'd.csv'), 'city', 'oslo')\n"
           "    assert r.returncode == 0\n"
           "    assert 'name,city' in r.stdout\n"
           "    assert 'zed,oslo' in r.stdout\n"
           "def test_missing():\n"
           "    r = run('nope.csv', 'city', 'paris')\n"
           "    assert r.returncode == 2 and r.stdout == ''\n")
    assert ungrounded_tests(src, REQUEST) == {}


def test_without_a_request_nothing_is_flagged():
    src = "def test_x():\n    assert run().returncode == 7\n"
    assert ungrounded_tests(src, None) == {}


def test_the_gate_prunes_ungrounded_tests_like_vacuous_ones():
    src = ("def test_a():\n    assert run('x').stdout == 'ann,paris'\n"
           "def test_b():\n    assert run('y').stdout == 'cy,paris'\n"
           "def test_c():\n    assert run('z').stdout == 'name,city'\n"
           "def test_d():\n    assert 'File does not exist' in run('q').stderr\n")
    cases = [FailureCase(test_id=f"tests/test_acceptance.py::test_{n}", kind="assertion", message="m")
             for n in "abcd"]
    report = FailureReport(passed=0, failed=4, total=4, cases=cases)
    verdict, pruned, dropped, _ = assess_empty_tool_run(src, report, REQUEST)
    assert verdict == "pruned" and list(dropped) == ["test_d"] and "test_d" not in pruned
    assert assess_empty_tool_run(src, report)[0] == "valid"     # no request: as before
