"""Exports are complete, verifiable, and preserve existing user files."""
import hashlib
import json
from pathlib import Path

import pytest

from ostracon.artifacts import MANIFEST, NOTE, emit
from ostracon.run import main
from ostracon.state import suite_hash


def final_state():
    tests = {"tests/test_acceptance.py": "def test_answer():\n    assert True\n"}
    return {"files": {"tool/__main__.py": "print('café')\n"}, "tests": tests,
            "tests_hash": suite_hash(tests), "tests_frozen": True, "verdict": "shipped"}


def test_manifest_hashes_match_published_utf8_files(tmp_path):
    root = tmp_path / "artifact"
    emit(final_state(), "shipped", root, metadata={"model": "pinned-model"})
    manifest = json.loads((root / MANIFEST).read_text(encoding="utf-8"))
    assert manifest["schema_version"] == 1
    assert manifest["verification"]["suite_hash_matches"] is True
    assert manifest["metadata"]["model"] == "pinned-model"
    for name, expected in manifest["sha256"].items():
        assert hashlib.sha256((root / name).read_bytes()).hexdigest() == expected


def test_existing_artifact_is_never_overwritten(tmp_path):
    root = tmp_path / "artifact"
    emit(final_state(), "shipped", root)
    before = {str(p.relative_to(root)): p.read_bytes() for p in root.rglob("*") if p.is_file()}
    with pytest.raises(FileExistsError):
        emit(final_state(), "another run", root)
    assert before == {str(p.relative_to(root)): p.read_bytes() for p in root.rglob("*") if p.is_file()}


def test_failure_during_staging_publishes_no_partial_artifact(tmp_path, monkeypatch):
    original = Path.write_text

    def fail_note(path, *args, **kwargs):
        if path.name == NOTE:
            raise OSError("simulated disk failure")
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "write_text", fail_note)
    destination = tmp_path / "artifact"
    with pytest.raises(OSError, match="disk failure"):
        emit(final_state(), "shipped", destination)
    assert not destination.exists()
    assert list(tmp_path.glob(".ostracon-export-*")) == []


def test_implementation_cannot_replace_or_add_acceptance_tests(tmp_path):
    state = final_state()
    state["files"].update({"tests/test_acceptance.py": "raise RuntimeError()",
                            "tests/test_extra.py": "assert False", MANIFEST: "fake"})
    emit(state, "shipped", tmp_path)
    assert (tmp_path / "tests/test_acceptance.py").read_text() == state["tests"]["tests/test_acceptance.py"]
    assert not (tmp_path / "tests/test_extra.py").exists()
    assert json.loads((tmp_path / MANIFEST).read_text())["schema_version"] == 1


def test_cli_refuses_existing_output_before_starting_a_model(tmp_path, monkeypatch, capsys):
    from ostracon import run
    (tmp_path / "keep.txt").write_text("user data")
    monkeypatch.setattr(run, "get_llm", lambda *args: pytest.fail("model should not start"))
    assert main(["a tool", "--emit", str(tmp_path), "--quiet"]) == 1
    assert "unavailable" in capsys.readouterr().err
    assert (tmp_path / "keep.txt").read_text() == "user data"


def test_symlink_output_directory_is_not_followed(tmp_path):
    target = tmp_path / "target"
    target.mkdir()
    link = tmp_path / "link"
    try:
        link.symlink_to(target, target_is_directory=True)
    except OSError:
        pytest.skip("creating symlinks is unavailable")
    with pytest.raises(FileExistsError):
        emit(final_state(), "shipped", link)
    assert list(target.iterdir()) == []
