import subprocess
import sys

import pytest

from eval.harness import main
from eval.journal_lock import JournalBusy, journal_lock


def test_second_process_cannot_lock_and_termination_releases(tmp_path):
    path = tmp_path / "run.lock"
    code = ("import sys,time; from pathlib import Path; from eval.journal_lock import journal_lock; "
            "lock=journal_lock(Path(sys.argv[1])); lock.__enter__(); "
            "print('ready', flush=True); time.sleep(60)")
    process = subprocess.Popen([sys.executable, "-u", "-c", code, str(path)],
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        assert process.stdout.readline().strip() == "ready"
        with pytest.raises(JournalBusy):
            with journal_lock(path):
                pass
    finally:
        process.kill()
        process.communicate(timeout=10)
    with journal_lock(path):
        pass


def test_resume_stops_before_opening_a_locked_journal(tmp_path):
    out = tmp_path / "run"
    with journal_lock(tmp_path / "run.lock"):
        assert main(["--out", str(out), "--resume"]) == 2
    assert not out.with_suffix(".jsonl").exists()
