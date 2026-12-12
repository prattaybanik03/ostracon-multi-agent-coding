"""Path rules for files a model writes.

A model chooses the paths of the files it writes. These rules decide which paths
are refused: files that control how pytest or Python starts, paths that would
land outside the work directory, and, for the Developer, the test directory.
The sandbox goes further and writes a model's file only if is_tool_file accepts it.
"""
from __future__ import annotations

import os
import re

# Files that change how pytest behaves or what Python runs at start-up. A model that can
# write one can make a failing test report as passed (a conftest.py hook is enough), so
# they are never written to the sandbox, wherever they sit in the tree. Generated tools
# run as `python -m tool` and need none of them.
PYTEST_CONTROL_FILES = frozenset({
    "conftest.py", "pytest.ini", ".pytest.ini", "pytest.toml", ".pytest.toml", "tox.ini",
    "setup.cfg", "pyproject.toml", "sitecustomize.py", "usercustomize.py",
})

# Python source under tool/: lower-case ASCII names, joined by single forward slashes.
# Such a name means the same file on every host. A Windows or macOS host cannot read it
# as another file, as it would `Conftest.py`, `conftest.py.` or `tests\__init__.py`.
_TOOL_FILE = re.compile(r"tool/(?:[a-z_][a-z0-9_]*/)*[a-z_][a-z0-9_]*\.py")


def is_reserved(path: str) -> bool:
    """True for a pytest-control file at any depth (either path separator)."""
    name = os.path.basename(path.replace(chr(92), "/"))
    return name in PYTEST_CONTROL_FILES or name.endswith(".pth")


def is_tool_file(path: str) -> bool:
    """True for a path the sandbox may write a model's file to.

    The tests run the code as `python -m tool`, so honest output needs only Python
    source under tool/. Every file in the recorded run fits. Anything else could sit
    next to the frozen tests or configure pytest, so it is refused. Reserved names
    are refused under tool/ too.
    """
    return _TOOL_FILE.fullmatch(path) is not None and not is_reserved(path)


def escapes_work_dir(path: str) -> bool:
    """True for a path that would be written outside the work directory.

    The files come from a model, and `root / path` follows `..` and replaces `root` altogether
    for an absolute path. Absolute paths (either separator, or with a drive letter), any `..`
    component, an empty path and a NUL byte are all refused, wherever they appear in the path.
    """
    normal = path.replace(chr(92), "/")
    parts = normal.split("/")
    return (not normal.strip() or "\x00" in path or normal.startswith("/")
            or (len(normal) > 1 and normal[1] == ":") or ".." in parts)


def partition_writes(written: dict[str, str], *,
                     allow_tests: bool = False) -> tuple[dict[str, str], list[str]]:
    """Split a model's files into those it may write and the paths it may not.

    A path is blocked when it sits under tests/ (unless allow_tests is set), would
    escape the work directory, or is a reserved pytest-control file. Returns the
    allowed files as a new dict and the blocked paths in the order they came.
    The input is not changed.
    """
    blocked = [p for p in written
               if (not allow_tests and p.startswith("tests/"))
               or escapes_work_dir(p) or is_reserved(p)]
    clean = {k: v for k, v in written.items() if k not in blocked}
    return clean, blocked
