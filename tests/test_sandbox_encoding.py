"""Source with non-ASCII characters must reach the sandbox, and come back, intact.

On Windows the default text encoding is not UTF-8, while the sandbox container (and pytest
inside it) reads UTF-8. Writing files with the platform default corrupted any non-ASCII
character, and a character outside the code page (an arrow, an emoji) crashed the write.
Characters are built with chr() so this file stays ASCII.
"""
import subprocess

import pytest

from ostracon.guardrails.sandbox import IMAGE, docker_available, run_tests


def _image_present() -> bool:
    return subprocess.run(
        ["docker", "image", "inspect", IMAGE],
        capture_output=True, timeout=8,
    ).returncode == 0


pytestmark = pytest.mark.skipif(
    not (docker_available() and _image_present()),
    reason="Docker daemon unreachable or ostracon-sandbox:latest not built "
           "(run `make sandbox`); these tests run inside the sandbox",
)

ARROW, E_ACUTE = chr(0x2192), chr(233)


def test_non_ascii_in_the_tool_and_in_the_tests_survives_the_trip():
    files = {
        "tool/__init__.py": "",
        "tool/__main__.py": ("import sys\n"
                             f"s = '{ARROW}{E_ACUTE}'\n"
                             "sys.stdout.buffer.write((s + chr(10)).encode('utf-8'))\n"),
    }
    tests = {"tests/test_unicode.py": (
        "import subprocess, sys\n\n"
        "def test_round_trip():\n"
        "    r = subprocess.run([sys.executable, '-m', 'tool'], capture_output=True)\n"
        f"    assert r.stdout.decode('utf-8').strip() == '{ARROW}{E_ACUTE}'\n"
        f"    assert len('{ARROW}{E_ACUTE}') == 2\n")}
    out = run_tests(files, tests, timeout_s=60)
    assert out.report.green, out.report.raw[-600:]


def test_a_failure_message_with_non_ascii_text_is_read_back_without_crashing():
    tests = {"tests/test_msg.py": (
        "def test_fails_with_unicode():\n"
        f"    assert 1 == 2, '{ARROW}{E_ACUTE}'\n")}
    out = run_tests({"tool/__init__.py": "", "tool/__main__.py": ""}, tests, timeout_s=60)
    assert not out.report.green and out.report.failed == 1
    assert ARROW in out.report.raw or "?" in out.report.raw or "�" in out.report.raw
