"""Non-blocking operating-system lock for a single evaluation journal."""
from __future__ import annotations

import os
from contextlib import contextmanager
from pathlib import Path


class JournalBusy(RuntimeError):
    """Another process currently owns this evaluation journal."""


@contextmanager
def journal_lock(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    # Keep the lock file in place: unlinking it permits two processes to lock
    # different file objects at the same path. OS locks release on process exit.
    with path.open("a+b") as stream:
        if os.name == "nt":
            import msvcrt
            if stream.seek(0, os.SEEK_END) == 0:
                stream.write(b"\0")
                stream.flush()
            stream.seek(0)
            try:
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as exc:
                raise JournalBusy(f"evaluation journal is already in use: {path}") from exc
            try:
                yield
            finally:
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            try:
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise JournalBusy(f"evaluation journal is already in use: {path}") from exc
            try:
                yield
            finally:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)
