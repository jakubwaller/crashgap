"""deploy/refresh.sh against a stub `python`: the live DB changes only when every
step worked."""
from __future__ import annotations

import fcntl
import os
import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parent.parent / "deploy" / "refresh.sh"

# Real python for the inline MAX(year) query, a log line for every CLI step.
STUB = """#!/usr/bin/env bash
if [ "$1" = "-c" ]; then exec "{python}" "$@"; fi
if [ "$5" = "ingest" ] && [ -e "$4-journal" ]; then exit 1; fi
echo "$*" >> calls.log
if [ "$5" = "$FAIL_ON" ]; then exit 1; fi
"{python}" -c 'import sqlite3, sys
c = sqlite3.connect(sys.argv[1]); c.execute("INSERT INTO steps VALUES (?)", (sys.argv[2],)); c.commit()' "$4" "$5"
"""


def _refresh(tmp_path: Path, fail_on: str = "") -> subprocess.CompletedProcess:
    (tmp_path / "deploy").mkdir()
    (tmp_path / "data").mkdir(exist_ok=True)
    (tmp_path / "bin").mkdir()
    shutil.copy(SCRIPT, tmp_path / "deploy" / "refresh.sh")
    stub = tmp_path / "bin" / "python"
    stub.write_text(STUB.format(python=sys.executable))
    stub.chmod(0o755)
    db = sqlite3.connect(tmp_path / "data" / "crashgap.db")
    db.execute("CREATE TABLE person (source TEXT, year INTEGER)")
    db.execute("CREATE TABLE steps (name TEXT)")
    db.execute("INSERT INTO person VALUES ('fars', 2024)")
    db.commit()
    db.close()
    env = {**os.environ, "PATH": f"{tmp_path / 'bin'}:{os.environ['PATH']}", "FAIL_ON": fail_on}
    return subprocess.run(["bash", str(tmp_path / "deploy" / "refresh.sh")], env=env,
                          capture_output=True, text=True, timeout=60)


def _files(tmp_path: Path) -> list[str]:
    return sorted(p.name for p in (tmp_path / "data").iterdir())


def _steps(tmp_path: Path) -> list[str]:
    db = sqlite3.connect(tmp_path / "data" / "crashgap.db")
    try:
        return [r[0] for r in db.execute("SELECT name FROM steps")]
    finally:
        db.close()


def test_refresh_swaps_in_the_new_db(tmp_path):
    done = _refresh(tmp_path)
    assert done.returncode == 0, done.stderr
    assert _steps(tmp_path) == ["ingest", "analyze", "analyze-v1", "analyze", "analyze-v1",
                                "ingest-severity", "analyze-v2"]
    calls = (tmp_path / "calls.log").read_text()
    assert "analyze --years 2015-2024" in calls and "analyze --years 2000-2024" in calls
    assert _files(tmp_path) == ["crashgap.db", "refresh.lock"]


@pytest.mark.parametrize("step", ["ingest", "analyze-v1", "ingest-severity", "analyze-v2"])
def test_a_failed_step_leaves_the_live_db_alone(tmp_path, step):
    failed = _refresh(tmp_path, fail_on=step)
    assert failed.returncode != 0
    assert _steps(tmp_path) == []
    assert _files(tmp_path) == ["crashgap.db", "refresh.lock"]


def test_a_leftover_journal_is_removed_before_the_copy(tmp_path):
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "crashgap.refresh.db-journal").write_text("left by a killed run")
    done = _refresh(tmp_path)
    assert done.returncode == 0, done.stderr


def test_a_second_run_is_refused_and_touches_nothing(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    first = [data / "crashgap.refresh.db", data / "crashgap.refresh.db-journal"]
    for f in first:
        f.write_text("first run")
    with open(data / "refresh.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        second = _refresh(tmp_path)
    assert second.returncode != 0
    assert "Another refresh is running" in second.stderr
    assert [f.read_text() for f in first] == ["first run", "first run"]
    assert not (tmp_path / "calls.log").exists()
