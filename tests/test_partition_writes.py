"""partition_writes: which of a model's files may be written, and which are blocked."""
import pytest

from ostracon.guardrails.paths import partition_writes


def test_plain_source_files_are_kept():
    written = {"tool/__init__.py": "", "tool/__main__.py": "print(1)\n", "README.md": "x"}
    clean, blocked = partition_writes(written)
    assert clean == written
    assert blocked == []


@pytest.mark.parametrize("path", [
    "tests/test_tool.py",          # the frozen suite
    "tests/helpers/data.json",     # anything under tests/
    "conftest.py",                 # pytest control file at the root
    "tool/conftest.py",            # and at any depth
    "pytest.ini", "tox.ini", "setup.cfg", "pyproject.toml",
    "sitecustomize.py", "tool/usercustomize.py",
    "evil.pth", "tool/hook.pth",
    "../outside.py",               # escapes the work directory
    "tool/../../outside.py",
    "/etc/passwd",
    "C:/Windows/x.py",
    "..\\outside.py",
    "",                            # empty path
    "tool/a\x00.py",               # NUL byte
])
def test_unsafe_paths_are_blocked(path):
    clean, blocked = partition_writes({path: "x", "tool/main.py": "ok"})
    assert blocked == [path]
    assert clean == {"tool/main.py": "ok"}


@pytest.mark.parametrize("path", ["testsuite/x.py", "tool/tests/test_x.py", "mytests/x.py"])
def test_only_the_top_level_tests_directory_is_blocked(path):
    clean, blocked = partition_writes({path: "x"})
    assert clean == {path: "x"}
    assert blocked == []


def test_blocked_paths_keep_the_order_they_came_in():
    written = {"z.pth": "", "tool/x.py": "", "tests/a.py": "", "conftest.py": "", "../b.py": ""}
    clean, blocked = partition_writes(written)
    assert blocked == ["z.pth", "tests/a.py", "conftest.py", "../b.py"]
    assert clean == {"tool/x.py": ""}


def test_allow_tests_lets_test_files_through_but_not_reserved_or_escaping_paths():
    written = {"tests/test_tool.py": "t", "tests/conftest.py": "c", "tests/../../x.py": "e",
               "tool/x.py": "s"}
    clean, blocked = partition_writes(written, allow_tests=True)
    assert clean == {"tests/test_tool.py": "t", "tool/x.py": "s"}
    assert blocked == ["tests/conftest.py", "tests/../../x.py"]


def test_input_is_not_changed_and_the_result_is_a_new_dict():
    written = {"tool/x.py": "s", "conftest.py": "c"}
    before = dict(written)
    clean, _ = partition_writes(written)
    assert written == before
    clean["tool/y.py"] = "added"
    assert "tool/y.py" not in written


def test_allow_tests_must_be_passed_by_keyword():
    with pytest.raises(TypeError):
        partition_writes({}, True)  # type: ignore[misc]
