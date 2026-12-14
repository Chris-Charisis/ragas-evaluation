"""core/lock.py — the lock that lets one stage run at a time.

Offline: everything lives under pytest's `tmp_path`. Two opens of the same file conflict even within one
process (a lock belongs to the open file, not to the process), so most tests need no second process; the
one that proves the OS frees the lock of a killed process uses a real one.
"""
import fcntl
import json
import os
import select
import signal
import subprocess
import sys
from datetime import datetime
from types import SimpleNamespace

import pytest

from chunkeval.core import lock
from chunkeval.core.lock import LOCK_NAME, RETRY_DELAY, StageRunning, probe, stage_lock


@pytest.fixture
def lock_file(cfg):
    return cfg.paths.runs_dir / LOCK_NAME


@pytest.fixture
def foreign_lock(lock_file):
    """Hold the lock the way a running stage does, with any content in the file: a function
    `hold(content: bytes)`. Whatever is held is released when the test ends."""
    fds = []

    def hold(content: bytes) -> None:
        lock_file.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(lock_file, os.O_RDWR | os.O_CREAT, 0o644)
        fds.append(fd)
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        os.write(fd, content)

    yield hold
    for fd in fds:
        os.close(fd)


# --------------------------------------------------------------------------------------
# What it holds, and when
# --------------------------------------------------------------------------------------

def test_the_lock_file_is_made_with_its_folder_and_holds_the_details_only_while_a_stage_runs(cfg, lock_file):
    assert not cfg.paths.runs_dir.exists()
    before = datetime.now().replace(microsecond=0)
    with stage_lock(cfg, "gen-qa"):
        details = json.loads(lock_file.read_text(encoding="utf-8"))
    assert details["stage"] == "gen-qa" and details["run_id"] == cfg.run_id and details["pid"] == os.getpid()
    started = datetime.fromisoformat(details["started"])
    assert started.microsecond == 0 and before <= started <= datetime.now()     # local time, to the second
    assert set(details) == {"stage", "run_id", "pid", "started"}
    assert lock_file.exists() and lock_file.read_bytes() == b""                  # emptied, never deleted


def test_a_second_stage_is_refused_at_once_and_named_the_running_one(cfg, lock_file):
    with stage_lock(cfg, "gen-qa"):
        started = json.loads(lock_file.read_text(encoding="utf-8"))["started"]
        with pytest.raises(StageRunning) as e:
            with stage_lock(cfg, "parse"):
                pytest.fail("the lock was given to a second stage")
    message = str(e.value)
    assert "stage parse" in message and "stage gen-qa of run " + cfg.run_id in message
    assert started in message and f"process {os.getpid()}" in message
    assert "Ctrl+C" in message and "Wait" in message


def test_the_refusal_names_a_stage_of_another_run_id(cfg, lock_file):
    """The lock is the runs folder's, not the run's. The message names the run that runs, not the refused one."""
    running = cfg.run_id
    with stage_lock(cfg, "gen-qa"):
        cfg.run_id = "another-v1.0"
        with pytest.raises(StageRunning) as e:
            with stage_lock(cfg, "parse"):
                pass
    assert f"stage gen-qa of run {running} is running" in str(e.value)
    assert "another-v1.0" not in str(e.value)


def test_a_refusal_leaves_the_details_of_the_running_stage_alone(cfg, lock_file):
    with stage_lock(cfg, "gen-qa"):
        before = lock_file.read_bytes()
        for _ in range(2):
            with pytest.raises(StageRunning) as e:
                with stage_lock(cfg, "parse"):
                    pass
            assert "stage gen-qa of run" in str(e.value)
            assert lock_file.read_bytes() == before


@pytest.mark.parametrize("error", [None, RuntimeError, KeyboardInterrupt, SystemExit])
def test_the_lock_is_free_again_however_the_block_ends(cfg, lock_file, error):
    if error is None:
        with stage_lock(cfg, "chunk"):
            pass
    else:
        with pytest.raises(error):
            with stage_lock(cfg, "chunk"):
                raise error
    assert lock_file.read_bytes() == b""
    with stage_lock(cfg, "embed"):                                               # taken again at once
        assert json.loads(lock_file.read_text(encoding="utf-8"))["stage"] == "embed"


# --------------------------------------------------------------------------------------
# The flock decides, never the content
# --------------------------------------------------------------------------------------

@pytest.mark.parametrize("left", [
    b'{"stage": "answer", "run_id": "old", "pid": 1, "started": "2026-01-01T00:00:00"}',   # a killed stage
    b'{"stage": "answer", "run_id": "old", "pid": 1, "started": "2026-01-01T00:00:00", "x": "' + b"y" * 500 + b'"}',
    b"garbage",
])
def test_what_a_killed_stage_left_is_ignored_and_overwritten_completely(cfg, lock_file, left):
    lock_file.parent.mkdir(parents=True)
    lock_file.write_bytes(left)
    with stage_lock(cfg, "chunk"):
        details = json.loads(lock_file.read_text(encoding="utf-8"))               # no tail of the old content
    assert details["stage"] == "chunk" and details["run_id"] == cfg.run_id


@pytest.mark.parametrize("content", [
    b"",
    b'{"stage": "gen-qa", "run_id": "full_da',                                    # half written
    b"not json at all",
    b"\xff\xfe\x00",                                                              # not even text
    b"[" * 4000,                                                                  # opened, never closed
    b"[1, 2]",
    b'"gen-qa"',
    b'{"stage": "gen-qa"}',                                                       # a field missing
    b'{"stage": "gen-qa", "run_id": "r", "pid": "12", "started": "2026-12-10T10:00:00"}',   # pid isn't a number
    b'{"stage": "gen-qa", "run_id": "r", "pid": true, "started": "2026-12-10T10:00:00"}',
    b'{"stage": 5, "run_id": "r", "pid": 12, "started": "2026-12-10T10:00:00"}',
])
def test_a_held_lock_with_unreadable_details_is_still_a_clean_refusal(cfg, lock_file, foreign_lock, content):
    foreign_lock(content)
    with pytest.raises(StageRunning) as e:
        with stage_lock(cfg, "parse"):
            pytest.fail("the lock was given to a second stage")
    message = str(e.value)
    assert "can't start stage parse: another stage is running" in message and "Ctrl+C" in message
    assert "process" not in message and "started" not in message
    assert lock_file.read_bytes() == content                                      # a refused stage erases nothing


# --------------------------------------------------------------------------------------
# The probe: who holds the lock, read-only
# --------------------------------------------------------------------------------------

def test_probe_without_a_lock_file_says_not_held_and_creates_nothing(cfg, lock_file):
    assert probe(cfg) == (False, None)
    assert not cfg.paths.runs_dir.exists()                                        # not even the folder


def test_probe_of_a_free_lock_says_not_held_and_leaves_the_file_alone(cfg, lock_file):
    with stage_lock(cfg, "gen-qa"):
        pass
    assert probe(cfg) == (False, None) and lock_file.read_bytes() == b""

    left = b'{"stage": "answer", "run_id": "old", "pid": 1, "started": "2026-01-01T00:00:00"}'   # a killed stage's
    lock_file.write_bytes(left)
    assert probe(cfg) == (False, None)                                            # the lock decides, not the content
    assert lock_file.read_bytes() == left


def test_probe_names_the_stage_that_holds_the_lock(cfg, lock_file):
    with stage_lock(cfg, "gen-qa"):
        held, details = probe(cfg)
        content = lock_file.read_bytes()
        assert probe(cfg) == (held, details) and lock_file.read_bytes() == content     # reading changes nothing
    assert held is True
    assert details == {"stage": "gen-qa", "run_id": cfg.run_id, "pid": os.getpid(), "started": details["started"]}
    assert probe(cfg) == (False, None)                                            # and the lock is free again


@pytest.mark.parametrize("content", [b"", b'{"stage": "gen-qa", "run_id": "full_da', b"garbage", b"\xff\xfe\x00",
                                     b'{"stage": "gen-qa"}', b"[1, 2]"])
def test_probe_of_a_held_lock_with_unreadable_details_says_held_without_them(cfg, lock_file, foreign_lock, content):
    foreign_lock(content)
    assert probe(cfg) == (True, None)
    assert lock_file.read_bytes() == content


@pytest.fixture
def pauses(monkeypatch):
    """Replace the `time` of lock.py: `sleep` records its argument and runs `pauses.during()` (what happens
    while the stage waits). No test sleeps."""
    seen = SimpleNamespace(delays=[], during=lambda: None)

    def sleep(seconds):
        seen.delays.append(seconds)
        seen.during()
    monkeypatch.setattr(lock, "time", SimpleNamespace(sleep=sleep))
    return seen


def probe_that_lets_go_during_the_pause(lock_file, pauses):
    """A reader holding a shared lock on the lock file, as `probe` does for an instant, that lets go when the stage
    pauses. Returns what to call to let go in a `finally`, should the pause never come."""
    lock_file.parent.mkdir(parents=True, exist_ok=True)
    reader = os.open(lock_file, os.O_RDONLY | os.O_CREAT, 0o644)
    fcntl.flock(reader, fcntl.LOCK_SH | fcntl.LOCK_NB)
    released = []

    def release():
        os.close(reader)                                                          # the probe is done a moment later
        released.append(True)
    pauses.during = release
    return lambda: None if released else os.close(reader)


def test_a_stage_that_meets_a_probe_tries_once_more_before_refusing(cfg, lock_file, pauses):
    """`probe` holds a shared lock for an instant, and a stage starting then would be refused by mistake."""
    clean_up = probe_that_lets_go_during_the_pause(lock_file, pauses)
    try:
        with stage_lock(cfg, "parse"):
            assert json.loads(lock_file.read_text(encoding="utf-8"))["stage"] == "parse"
    finally:
        clean_up()
    assert pauses.delays == [RETRY_DELAY] and 0 < RETRY_DELAY <= 0.1
    assert lock_file.read_bytes() == b""


@pytest.mark.parametrize("left", [
    b'{"stage": "answer", "run_id": "old", "pid": 1, "started": "2026-01-01T00:00:00"}',      # a killed stage's details
    b'{"stage": "gen-', b"garbage", b""])
def test_a_probe_is_waited_out_whatever_the_lock_file_holds(cfg, lock_file, pauses, left):
    """After a SIGKILL the file keeps the dead stage's details (and its stage file says "running", so every `read` probes):
    the retry doesn't depend on the file being empty. Without it the stage would be refused, naming a dead process."""
    lock_file.parent.mkdir(parents=True)
    lock_file.write_bytes(left)
    clean_up = probe_that_lets_go_during_the_pause(lock_file, pauses)
    try:
        with stage_lock(cfg, "parse"):
            assert json.loads(lock_file.read_text(encoding="utf-8"))["stage"] == "parse"      # ours, nothing of the old
    finally:
        clean_up()
    assert pauses.delays == [RETRY_DELAY]


def test_a_probe_is_waited_out_after_a_real_stage_was_killed(cfg, lock_file, holder, pauses):
    holder.send_signal(signal.SIGKILL)
    holder.wait()
    assert json.loads(lock_file.read_text(encoding="utf-8"))["pid"] == holder.pid        # its details are still there
    clean_up = probe_that_lets_go_during_the_pause(lock_file, pauses)
    try:
        with stage_lock(cfg, "parse"):
            assert json.loads(lock_file.read_text(encoding="utf-8"))["pid"] == os.getpid()
    finally:
        clean_up()


@pytest.mark.parametrize("content", [b"", b'{"stage": "gen-qa", "run_id": "r", "pid": 1, "started": "x"}', b"garbage",
                                     b'{"stage": "gen-'])
def test_a_stage_still_meets_a_held_lock_after_one_retry_whatever_its_file_holds(cfg, lock_file, foreign_lock, pauses,
                                                                                  content):
    foreign_lock(content)
    with pytest.raises(StageRunning) as e:
        with stage_lock(cfg, "parse"):
            pytest.fail("the lock was given to a second stage")
    assert "can't start stage parse" in str(e.value)
    assert pauses.delays == [RETRY_DELAY]                                         # one try more, not a wait
    assert lock_file.read_bytes() == content                                      # and a refused stage erases nothing


def test_the_retry_names_a_stage_whose_details_arrived_meanwhile(cfg, lock_file, foreign_lock, pauses):
    """A stage that has just taken the lock writes its details a moment later: the refusal can then name it."""
    foreign_lock(b"")
    details = {"stage": "gen-qa", "run_id": "other-run", "pid": 4242, "started": "2026-12-14T10:00:00"}
    pauses.during = lambda: lock_file.write_text(json.dumps(details), encoding="utf-8")
    with pytest.raises(StageRunning) as e:
        with stage_lock(cfg, "parse"):
            pass
    assert "stage gen-qa of run other-run is running" in str(e.value) and "process 4242" in str(e.value)


def test_a_free_lock_is_taken_without_a_pause(cfg, pauses):
    with stage_lock(cfg, "parse"):
        pass
    assert pauses.delays == []


# --------------------------------------------------------------------------------------
# A real second process: the OS frees the lock when it dies
# --------------------------------------------------------------------------------------

HOLDER = """
import sys, time
from pathlib import Path
from types import SimpleNamespace
from chunkeval.core.lock import stage_lock

cfg = SimpleNamespace(paths=SimpleNamespace(runs_dir=Path(sys.argv[1])), run_id="other-run")
with stage_lock(cfg, "gen-qa"):
    print("locked", flush=True)
    time.sleep(120)
"""


@pytest.fixture
def holder(cfg):
    """A process that holds the lock on cfg's runs folder, once it printed "locked". Killed at the end of
    the test, so a failing test can't leave it behind for two minutes."""
    proc = subprocess.Popen([sys.executable, "-c", HOLDER, str(cfg.paths.runs_dir)],
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        ready, _, _ = select.select([proc.stdout], [], [], 60)              # waits for its line, not a fixed time
        line = proc.stdout.readline() if ready else ""
        if line.strip() != "locked":
            proc.kill()
            pytest.fail(f"the holder process didn't take the lock: {line!r} {proc.communicate()[1]}")
        yield proc
    finally:
        proc.kill()
        proc.wait()
        proc.stdout.close()
        proc.stderr.close()


def test_a_process_that_holds_the_lock_blocks_us_until_it_is_killed(cfg, lock_file, holder):
    with pytest.raises(StageRunning) as e:
        with stage_lock(cfg, "parse"):
            pytest.fail("the lock was given to a second stage")
    assert "stage gen-qa of run other-run is running" in str(e.value) and f"process {holder.pid}" in str(e.value)

    holder.send_signal(signal.SIGKILL)
    holder.wait()
    left = json.loads(lock_file.read_text(encoding="utf-8"))                    # it couldn't empty the file
    assert left["pid"] == holder.pid and left["stage"] == "gen-qa"

    with stage_lock(cfg, "parse"):                                              # the lock is free anyway
        assert json.loads(lock_file.read_text(encoding="utf-8"))["stage"] == "parse"
