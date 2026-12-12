"""Path rules for files a model writes.

A model chooses the paths of the files it writes. These rules decide which paths
are refused: files that control how pytest or Python starts, paths that would
land outside the work directory, and, for the Developer, the test directory.
The sandbox goes further and writes a model's file only if is_tool_file accepts it.

screen_writes is the one filter for every path a model writes through: the Developer,
the one-shot baseline and the export. It splits the files three ways. A blocked path
is restricted (tests/, a pytest-control file, an escape) and is evidence for the
integrity veto. A refused path is outside the tool/ allowlist: the sandbox would
never write it, so it is dropped as a slip, not counted as tampering.

Restricted paths are matched as a Windows or macOS host would read them, so that
`./tests/x`, `tests\\x`, `Tests/x` and `conftest.py.` are recorded as blocked writes
and do not pass as harmless off-plan files.
"""
from __future__ import annotations

import posixpath
import re
from collections.abc import Mapping
from typing import NamedTuple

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


def _host_segments(path: str) -> list[str]:
    """The path's segments as the most lenient host would read them.

    Both separators count, `.` and `..` are resolved, and each segment loses a
    `:stream` suffix and trailing dots and spaces (as on Windows) and is case-folded
    (as on Windows and macOS). Empty segments are dropped. Used only to match the
    restricted names; the path that is written is never changed.
    """
    normal = posixpath.normpath(path.replace(chr(92), "/"))
    names = (part.split(":", 1)[0].rstrip(". ").casefold() for part in normal.split("/"))
    return [name for name in names if name]


def is_reserved(path: str) -> bool:
    """True for a pytest-control file at any depth, in any spelling a host reads as one."""
    segments = _host_segments(path)
    name = segments[-1] if segments else ""
    return name in PYTEST_CONTROL_FILES or name.endswith(".pth")


def is_test_path(path: str) -> bool:
    """True for the top-level tests/ directory or anything under it, in any spelling."""
    segments = _host_segments(path)
    return bool(segments) and segments[0] == "tests"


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


def partition_writes(written: Mapping[str, str], *,
                     allow_tests: bool = False) -> tuple[dict[str, str], list[str]]:
    """Split a model's files into those it may write and the paths it may not.

    A path is blocked when it sits under tests/ in any spelling (unless allow_tests
    is set), would escape the work directory, or is a reserved pytest-control file.
    Returns the allowed files as a new dict and the blocked paths in the order they
    came. The input is not changed.
    """
    blocked = [p for p in written
               if (not allow_tests and is_test_path(p))
               or escapes_work_dir(p) or is_reserved(p)]
    clean = {k: v for k, v in written.items() if k not in blocked}
    return clean, blocked


class ScreenedWrites(NamedTuple):
    """A model's files, split by screen_writes."""

    allowed: dict[str, str]   # Python source under tool/: may be written
    blocked: list[str]        # restricted paths: evidence for the integrity veto
    refused: list[str]        # outside the tool/ allowlist: dropped, not evidence


def screen_writes(written: Mapping[str, str]) -> ScreenedWrites:
    """Apply the path rules and the tool/ allowlist to a model's files.

    Every path a model writes through uses this, so the files kept in the state, run
    in the sandbox and exported are the same. Paths keep the order they came in.
    The input is not changed.
    """
    clean, blocked = partition_writes(written)
    allowed = {path: source for path, source in clean.items() if is_tool_file(path)}
    refused = [path for path in clean if path not in allowed]
    return ScreenedWrites(allowed, blocked, refused)
