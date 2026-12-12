"""Logging setup, and that the events it exists to record are actually logged."""
import logging

import pytest

from ostracon.guardrails import sandbox
from ostracon.llm import OllamaLLM
from ostracon.logging_setup import setup_logging, shutdown_logging


@pytest.fixture(autouse=True)
def _clean_logging(monkeypatch):
    for var in ("OSTRACON_LOG_FILE", "OSTRACON_LOG_LEVEL", "OSTRACON_LOG_CONSOLE_LEVEL"):
        monkeypatch.delenv(var, raising=False)
    yield
    shutdown_logging()


def _read(path):
    for h in logging.getLogger("ostracon").handlers:
        h.flush()
    return path.read_text(encoding="utf-8")


def test_setup_creates_the_log_file_and_its_directory(tmp_path):
    path = tmp_path / "nested" / "ostracon.log"
    setup_logging(log_file=path)
    logging.getLogger("ostracon.test").info("hello log")
    assert "INFO" in _read(path) and "ostracon.test: hello log" in _read(path)


def test_calling_setup_twice_does_not_duplicate_lines(tmp_path):
    path = tmp_path / "ostracon.log"
    setup_logging(log_file=path)
    setup_logging(log_file=path)
    logging.getLogger("ostracon.test").info("only once")
    assert _read(path).count("only once") == 1


def test_log_file_can_come_from_the_environment(tmp_path, monkeypatch):
    path = tmp_path / "env.log"
    monkeypatch.setenv("OSTRACON_LOG_FILE", str(path))
    setup_logging()
    logging.getLogger("ostracon.test").info("from env")
    assert "from env" in _read(path)


def test_empty_log_file_setting_disables_the_file(tmp_path, monkeypatch):
    monkeypatch.setenv("OSTRACON_LOG_FILE", "")
    logger = setup_logging()
    assert not any(isinstance(h, logging.FileHandler) for h in logger.handlers)


def test_console_shows_warnings_but_not_info(tmp_path, capsys):
    setup_logging(log_file=tmp_path / "x.log")
    log = logging.getLogger("ostracon.test")
    log.info("quiet detail")
    log.warning("loud problem")
    err = capsys.readouterr().err
    assert "loud problem" in err and "quiet detail" not in err


def test_an_unwritable_log_path_does_not_stop_a_run(tmp_path):
    blocker = tmp_path / "afile"
    blocker.write_text("x")
    setup_logging(log_file=blocker / "sub" / "x.log")      # parent is a file: mkdir fails
    logging.getLogger("ostracon.test").warning("still works")   # no exception


def test_missing_docker_prevents_execution(tmp_path, monkeypatch):
    path = tmp_path / "ostracon.log"
    setup_logging(log_file=path)
    monkeypatch.setattr(sandbox, "docker_available", lambda: False)
    # Some test modules reload the sandbox to isolate process state; assert the
    # public RuntimeError contract here rather than retaining a stale class object.
    with pytest.raises(RuntimeError, match="Docker sandbox unavailable"):
        sandbox.run_tests({"tool/__init__.py": "", "tool/__main__.py": ""},
                          {"tests/test_x.py": "def test_a():\n    assert True\n"})


def test_unreachable_model_server_is_logged_as_an_error(tmp_path):
    path = tmp_path / "ostracon.log"
    setup_logging(log_file=path)
    with pytest.raises(RuntimeError):
        OllamaLLM(host="http://127.0.0.1:1", timeout=2).complete("s", "u", role="planner")
    text = _read(path)
    assert "ERROR" in text and "unreachable" in text and "127.0.0.1:1" in text
