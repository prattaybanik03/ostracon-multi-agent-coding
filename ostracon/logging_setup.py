"""Standard-library logging for Ostracon.

``telemetry.Trace`` records what the *agents* did, one row per node. This
module records what the *system around them* did, which the trace cannot:
the sandbox refusing to run without Docker, the model
server being unreachable, a run crashing, a task starting and finishing.

Console shows warnings and above on stderr, so normal output (the trace) is not
interleaved with log lines. The file keeps everything from INFO up and rotates.

    OSTRACON_LOG_FILE           path of the log file (default logs/ostracon.log);
                                set to an empty string to disable the file
    OSTRACON_LOG_LEVEL          file level (default INFO)
    OSTRACON_LOG_CONSOLE_LEVEL  console level (default WARNING)

Modules log through ``logging.getLogger("ostracon.<name>")``; call
:func:`setup_logging` once from an entry point.
"""
from __future__ import annotations

import logging
import os
from logging.handlers import RotatingFileHandler
from pathlib import Path

LOGGER_NAME = "ostracon"
DEFAULT_LOG_FILE = "logs/ostracon.log"
FORMAT = "%(asctime)s %(levelname)-7s %(name)s: %(message)s"


def _level(value: str | int | None, default: int) -> int:
    if value is None or value == "":
        return default
    if isinstance(value, int):
        return value
    return getattr(logging, str(value).upper(), default)


def shutdown_logging() -> None:
    """Remove and close the handlers :func:`setup_logging` added."""
    logger = logging.getLogger(LOGGER_NAME)
    for h in list(logger.handlers):
        if getattr(h, "_ostracon", False):
            logger.removeHandler(h)
            h.close()


def setup_logging(
    log_file: str | os.PathLike | None = None,
    file_level: str | int | None = None,
    console_level: str | int | None = None,
) -> logging.Logger:
    """Configure the ``ostracon`` logger. Can be called more than once."""
    shutdown_logging()                       # idempotent: never stack duplicate handlers
    logger = logging.getLogger(LOGGER_NAME)
    logger.setLevel(logging.DEBUG)           # the handlers do the filtering
    logger.propagate = False

    formatter = logging.Formatter(FORMAT)

    console = logging.StreamHandler()        # stderr
    console.setLevel(_level(console_level or os.getenv("OSTRACON_LOG_CONSOLE_LEVEL"),
                            logging.WARNING))
    console.setFormatter(formatter)
    console._ostracon = True                 # type: ignore[attr-defined]
    logger.addHandler(console)

    path = log_file if log_file is not None else os.getenv("OSTRACON_LOG_FILE", DEFAULT_LOG_FILE)
    if path:
        try:
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            fh = RotatingFileHandler(path, maxBytes=1_000_000, backupCount=3, encoding="utf-8")
        except OSError as e:                 # logging must never stop a run
            logger.warning("log file %s unavailable (%s); logging to console only", path, e)
        else:
            fh.setLevel(_level(file_level or os.getenv("OSTRACON_LOG_LEVEL"), logging.INFO))
            fh.setFormatter(formatter)
            fh._ostracon = True              # type: ignore[attr-defined]
            logger.addHandler(fh)
    return logger
