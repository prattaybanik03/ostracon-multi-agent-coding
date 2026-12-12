"""The command line can keep the tool it generated."""
from ostracon.run import emit, main


def test_emit_writes_the_tool_the_frozen_tests_and_a_note(tmp_path):
    final = {"files": {"tool/__main__.py": "print(1)\n", "tool/core.py": "x = 1\n"},
             "tests": {"tests/test_acceptance.py": "def test_a():\n    assert True\n"},
             "verdict": "shipped"}
    written = emit(final, "shipped", tmp_path)
    assert (tmp_path / "tool/__main__.py").read_text() == "print(1)\n"
    assert (tmp_path / "tests/test_acceptance.py").exists() and len(written) == 5
    assert "SHIPPED" in (tmp_path / "OSTRACON_RESULT.md").read_text()


def test_an_unverified_or_rejected_result_is_labelled_as_such(tmp_path):
    emit({"files": {"tool/__main__.py": "x\n"}, "verdict": "unverified"}, "r", tmp_path / "a")
    emit({"files": {"tool/__main__.py": "x\n"}, "verdict": "rejected"}, "reviewer rejected", tmp_path / "b")
    assert "UNVERIFIED" in (tmp_path / "a/OSTRACON_RESULT.md").read_text()
    assert "NOT SHIPPED: reviewer rejected" in (tmp_path / "b/OSTRACON_RESULT.md").read_text()


def test_a_path_that_would_leave_the_folder_is_not_written(tmp_path):
    out = tmp_path / "out"
    emit({"files": {"tool/__main__.py": "ok\n", "../escape.py": "x", "tool/../../escape2.py": "x",
                    str(tmp_path / "abs.py"): "x"}}, "r", out)
    assert (out / "tool/__main__.py").exists()
    assert not (tmp_path / "escape.py").exists() and not (tmp_path / "escape2.py").exists()
    assert not (tmp_path / "abs.py").exists()


def test_the_cli_flag_writes_into_the_folder_in_mock_mode(tmp_path, capsys):
    code = main(["a tool that renames files", "--quiet", "--emit", str(tmp_path / "keep")])
    assert code == 0 and (tmp_path / "keep/tool/__main__.py").exists()
    assert "tool ->" in capsys.readouterr().out


def test_the_cli_uses_a_distinct_exit_code_for_unverified_code(monkeypatch):
    from ostracon import run

    class UnverifiedGraph:
        def invoke(self, state, config=None):
            return {**state, "files": {"tool/__main__.py": "print(1)\n"},
                    "verdict": "unverified", "halt_reason": "unverified: no test suite"}

    monkeypatch.setattr(run, "build", lambda *args: UnverifiedGraph())
    assert run.main(["a small tool", "--quiet"]) == 3

