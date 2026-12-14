"""core/progress.py — what a running stage reports: runs/<run_id>/stages/<stage>.json and the progress log line.

Offline: everything lives under `cfg`'s tmp_path (the `cfg` fixture redirects runs_dir). The throttles and the time
left run on a fake clock (`Clock`) with no writer thread (`tracked`: the test calls `flush` itself, as the thread
would), so they are deterministic and no test sleeps. The writer thread has tests of its own, on the real clock with
a tenth of a second in place of WRITE_EVERY. The stages' own reporting through `cli.main` is in test_cli.py; what the
stage loops and `chat_many` count is in their test files. Two tests start a real second process, to see what `read`
makes of a stage that was killed.
"""
import json
import logging
import os
import select
import signal
import subprocess
import sys
import threading
import time
from datetime import datetime

import pytest

from chunkeval import cli
from chunkeval.core import progress
from chunkeval.core.lock import stage_lock
from chunkeval.core.progress import STOPPED_ERROR, Tracker, read, stage_file, track
from test_lock import foreign_lock, lock_file  # noqa: F401  (fixtures used below)

FIELDS = {"stage", "run_id", "pid", "status", "started", "updated", "ended", "log", "step", "done", "skipped", "total",
          "step_started", "error"}


def tracked(cfg, stage, log_path, clock):
    """`track` on a fake clock, without the writer thread."""
    return track(cfg, stage, log_path, clock, background=False)


def writers():
    """The writer threads of trackers that are still alive."""
    return [t for t in threading.enumerate() if t.name == progress.WRITER_NAME and t.is_alive()]


class Clock:
    """A monotonic clock that moves only when the test says so."""

    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now

    def tick(self, seconds: float) -> None:
        self.now += seconds


@pytest.fixture
def clock():
    return Clock()


@pytest.fixture
def log_path(tmp_path):
    return tmp_path / "answer_20261214-120000.log"


@pytest.fixture
def writes(monkeypatch):
    """How often the file is written: a list with one entry per `write_json` call."""
    calls = []
    real = progress.write_json

    def counting(path, record):
        calls.append(dict(record))
        return real(path, record)
    monkeypatch.setattr(progress, "write_json", counting)
    return calls


def on_disk(cfg, stage="answer"):
    return json.loads(stage_file(cfg, stage).read_text(encoding="utf-8"))


# --------------------------------------------------------------------------------------
# The file
# --------------------------------------------------------------------------------------

def test_the_file_is_written_when_the_stage_starts(cfg, log_path, clock):
    before = datetime.now().replace(microsecond=0)
    with tracked(cfg, "answer", log_path, clock) as tracker:
        record = on_disk(cfg)
    assert stage_file(cfg, "answer") == cfg.paths.runs_dir / cfg.run_id / "stages" / "answer.json"
    assert set(record) == FIELDS
    assert (record["stage"], record["run_id"], record["pid"]) == ("answer", cfg.run_id, os.getpid())
    assert (record["status"], record["ended"], record["error"]) == ("running", None, None)
    assert record["log"] == str(log_path)
    assert (record["step"], record["done"], record["skipped"], record["total"], record["step_started"]) == (
        None, 0, 0, 0, None)
    for field in ("started", "updated"):
        stamp = datetime.fromisoformat(record[field])
        assert stamp.microsecond == 0 and before <= stamp <= datetime.now()       # local time, to the second
    assert tracker.record["status"] == "done"                                        # the block ended it


def test_the_file_is_replaced_atomically_and_leaves_nothing_else(cfg, log_path, clock):
    with tracked(cfg, "answer", log_path, clock):
        progress.step("answers", 5)
        progress.advance(5)
    assert sorted(p.name for p in stage_file(cfg, "answer").parent.iterdir()) == ["answer.json"]


def test_a_stage_that_ends_normally_is_done_with_its_final_counts(cfg, log_path, clock):
    with tracked(cfg, "answer", log_path, clock):
        progress.step("answers", 3)
        for _ in range(3):
            progress.advance()                       # all within one second: only the end writes the final counts
    record = on_disk(cfg)
    assert (record["status"], record["step"], record["done"], record["total"]) == ("done", "answers", 3, 3)
    assert record["error"] is None and datetime.fromisoformat(record["ended"]) >= datetime.fromisoformat(record["started"])
    assert datetime.fromisoformat(record["step_started"]).microsecond == 0


def test_a_way_out_nobody_marked_is_failed_stopped_or_done(cfg, log_path, clock):
    with pytest.raises(ValueError):
        with tracked(cfg, "answer", log_path, clock):
            raise ValueError("boom")
    assert (on_disk(cfg)["status"], on_disk(cfg)["error"]) == ("failed", "ValueError: boom")

    with pytest.raises(KeyboardInterrupt):
        with tracked(cfg, "answer", log_path, clock):
            raise KeyboardInterrupt
    assert (on_disk(cfg)["status"], on_disk(cfg)["error"]) == ("stopped", None)

    with pytest.raises(SystemExit):
        with tracked(cfg, "answer", log_path, clock):
            raise SystemExit(1)
    assert on_disk(cfg)["status"] == "failed"


def test_the_first_way_out_counts(cfg, log_path, clock):
    """`cli.run_stage` marks why it ends before it raises SystemExit: that one stays."""
    with pytest.raises(SystemExit):
        with tracked(cfg, "answer", log_path, clock) as tracker:
            tracker.end("refused", "retrieval.k_max: 20 -> 10")
            tracker.end("failed", "no")
            raise SystemExit(1)
    record = on_disk(cfg)
    assert (record["status"], record["error"]) == ("refused", "retrieval.k_max: 20 -> 10")
    assert record["ended"] is not None


def test_a_file_that_cannot_be_written_warns_once_and_never_stops_the_stage(cfg, log_path, clock, monkeypatch, caplog):
    def broken(path, record):
        raise OSError(28, "No space left on device")
    monkeypatch.setattr(progress, "write_json", broken)
    with caplog.at_level(logging.WARNING):
        with tracked(cfg, "answer", log_path, clock) as tracker:
            progress.step("answers", 10)
            for _ in range(5):
                clock.tick(2)
                progress.advance()
    assert tracker.record["done"] == 5 and tracker.record["status"] == "done"
    assert len([r for r in caplog.records if "could not write" in r.getMessage()]) == 1
    assert "No space left" in caplog.text


@pytest.mark.parametrize("background", [False, True])
def test_a_stages_folder_that_cannot_be_made_is_one_warning_and_the_stage_goes_on(cfg, log_path, clock, caplog,
                                                                                  background):
    """A file named `stages` where the folder should be (permissions fail the same way): the tracker is made, counts, ends,
    and warns once. The stage's own work is untouched."""
    folder = stage_file(cfg, "answer").parent
    folder.parent.mkdir(parents=True)
    folder.write_text("in the way", encoding="utf-8")
    with caplog.at_level(logging.WARNING):
        with track(cfg, "answer", log_path, clock, background=background) as tracker:
            progress.step("answers", 3)
            clock.tick(2)
            progress.advance(3)
    assert (tracker.record["status"], tracker.record["done"]) == ("done", 3)
    assert len([r for r in caplog.records if "could not write" in r.getMessage()]) == 1
    assert folder.read_text(encoding="utf-8") == "in the way" and read(cfg, "answer") is None
    assert writers() == []


# --------------------------------------------------------------------------------------
# step and advance
# --------------------------------------------------------------------------------------

def test_step_and_advance_do_nothing_when_no_stage_is_tracked(cfg):
    """Stage functions called directly (the stages' own tests, a notebook) report to nobody."""
    assert progress._current is None
    progress.step("answers", 10)
    progress.advance()
    progress.advance(5)
    assert not cfg.paths.runs_dir.exists()


def test_the_tracker_is_current_only_inside_the_block(cfg, log_path, clock):
    with tracked(cfg, "answer", log_path, clock) as outer:
        assert progress._current is outer
        with pytest.raises(RuntimeError):
            with tracked(cfg, "eval", log_path, clock) as inner:
                assert progress._current is inner
                raise RuntimeError
        assert progress._current is outer
    assert progress._current is None
    progress.advance()                                         # no longer counted anywhere
    assert outer.record["done"] == 0


def test_a_count_reaches_the_file_within_a_second_even_when_no_advance_follows(cfg, log_path, clock, writes):
    """Many advances within a second write once; the counts the throttle held back are written when the second is up,
    by `flush` (what the writer thread does), and the file never lags behind for more than that."""
    with tracked(cfg, "answer", log_path, clock) as tracker:
        progress.step("answers", 1000)
        written = len(writes)
        for _ in range(100):
            clock.tick(0.003)
            progress.advance()                                 # 0.3 s in: nothing is due
        assert len(writes) == written and on_disk(cfg)["done"] == 0
        tracker.flush()
        assert len(writes) == written                          # flushing before the time is up writes nothing

        clock.tick(0.69)
        tracker.flush()
        assert len(writes) == written                          # 0.99 s since the step's write
        clock.tick(0.011)
        tracker.flush()                                        # 1.001 s: the held-back count, with no new advance
        assert len(writes) == written + 1 and on_disk(cfg)["done"] == 100

        tracker.flush()
        assert len(writes) == written + 1                      # nothing new to write
        for _ in range(50):
            progress.advance()                                 # the same instant as the write: held back again
        assert len(writes) == written + 1 and on_disk(cfg)["done"] == 100
        clock.tick(0.5)
        tracker.flush()
        assert len(writes) == written + 1                      # at most one write a second
        clock.tick(0.5)
        progress.advance()                                     # an advance that finds the time up writes itself
        assert len(writes) == written + 2 and on_disk(cfg)["done"] == 151
        tracker.flush()
        assert len(writes) == written + 2                      # and leaves nothing to flush
    assert len(writes) == written + 3                          # the end
    assert on_disk(cfg)["done"] == 151 and on_disk(cfg)["status"] == "done"


def test_the_last_counts_of_a_step_are_written_while_the_stage_goes_on_to_something_else(cfg, log_path, clock):
    """eval's cosines after the judge, filter-qa's dedup after the critic: no advance follows, the file still has the
    final count within the second."""
    with tracked(cfg, "eval", log_path, clock) as tracker:
        progress.step("judge calls", 50)
        clock.tick(30)
        progress.advance(49)                                   # written: the last write is old
        clock.tick(0.2)
        progress.advance()                                     # the step's last unit, held back
        assert on_disk(cfg, "eval")["done"] == 49 and tracker.record["done"] == 50
        clock.tick(0.9)                                        # ... the scoring goes on, no advance comes
        tracker.flush()
        assert on_disk(cfg, "eval")["done"] == 50 and on_disk(cfg, "eval")["status"] == "running"


def test_a_resumed_stage_that_gets_through_its_finished_units_at_once_shows_them(cfg, log_path, clock):
    """100 finished documents advanced in 0.3 s, then a real one that takes minutes: the file doesn't say 0/150 until
    that one ends."""
    with tracked(cfg, "gen-qa", log_path, clock) as tracker:
        progress.step("documents", 150)
        for _ in range(100):
            clock.tick(0.003)
            progress.advance(skipped=True)
        clock.tick(0.8)
        tracker.flush()                                        # nothing else is going to call
        record = on_disk(cfg, "gen-qa")
        assert (record["done"], record["skipped"], record["total"]) == (100, 100, 150)


def test_the_writer_thread_writes_a_held_back_count_by_itself_and_ends_with_the_tracker(cfg, log_path, monkeypatch):
    """The real thread, on the real clock with a tenth of a second for the second: the held-back count arrives with no
    further advance, and the thread is gone when the block is."""
    monkeypatch.setattr(progress, "WRITE_EVERY", 0.1)
    with track(cfg, "answer", log_path) as tracker:
        assert len(writers()) == 1
        progress.step("answers", 1000)
        for _ in range(500):
            progress.advance()
        deadline = time.monotonic() + 10
        while on_disk(cfg)["done"] != 500 and time.monotonic() < deadline:
            time.sleep(0.01)
        assert on_disk(cfg)["done"] == 500 and on_disk(cfg)["status"] == "running"
        assert tracker.record["done"] == 500
    assert writers() == [] and on_disk(cfg)["status"] == "done"


@pytest.mark.parametrize("way_out", [None, RuntimeError, KeyboardInterrupt])
def test_the_writer_thread_ends_with_the_tracker_however_the_block_ends_and_never_waits_for_its_timer(
        cfg, log_path, monkeypatch, way_out):
    """A thread that counts down a long second (here a million of them) is woken and joined at the end of the
    block, which therefore doesn't wait for it."""
    monkeypatch.setattr(progress, "WRITE_EVERY", 1e6)
    monkeypatch.setattr(progress, "JOIN_TIMEOUT", 3.0)         # so a thread that isn't woken fails the test in 3 s, not 5
    started = time.monotonic()
    try:
        with track(cfg, "answer", log_path):
            progress.step("answers", 10)
            progress.advance()                                 # held back: the thread now waits a million seconds
            time.sleep(0.1)                                    # until it does (its first wake-up is not the end's)
            if way_out:
                raise way_out
    except BaseException:
        pass
    assert time.monotonic() - started < 1.5                    # the end woke the thread: it didn't wait for its timer
    assert writers() == []
    assert on_disk(cfg)["done"] == 1 and on_disk(cfg)["status"] != "running"      # the end wrote the held-back count


def test_close_stops_the_writer_of_a_tracker_that_was_never_ended_and_leaves_its_record(cfg, log_path):
    tracker = Tracker(cfg, "answer", log_path)
    assert len(writers()) == 1
    tracker.close()
    assert writers() == [] and on_disk(cfg)["status"] == "running"
    tracker.advance()                                          # a closed tracker counts nothing and starts nothing
    assert tracker.record["done"] == 0 and writers() == []


def test_the_writer_thread_never_stops_the_stage_when_the_file_cannot_be_written(cfg, log_path, monkeypatch, caplog):
    monkeypatch.setattr(progress, "WRITE_EVERY", 0.05)

    def broken(path, record):
        raise OSError(28, "No space left on device")
    monkeypatch.setattr(progress, "write_json", broken)
    with caplog.at_level(logging.WARNING):
        with track(cfg, "answer", log_path) as tracker:
            progress.step("answers", 100)
            for _ in range(20):
                progress.advance()
                time.sleep(0.02)                               # past the second: the thread tries too
    assert tracker.record["done"] == 20 and tracker.record["status"] == "done" and writers() == []
    assert len([r for r in caplog.records if "could not write" in r.getMessage()]) == 1


def test_a_new_step_writes_at_once_and_resets_done(cfg, log_path, clock, writes):
    with tracked(cfg, "filter-qa", log_path, clock):
        progress.step("critic requests", 10)
        clock.tick(5)
        progress.advance(4, skipped=True)
        first = on_disk(cfg, "filter-qa")
        assert (first["step"], first["done"], first["skipped"], first["total"]) == ("critic requests", 4, 4, 10)
        written = len(writes)
        progress.step("questions", 7)                          # the same instant: still written
        assert len(writes) == written + 1
        second = on_disk(cfg, "filter-qa")
        assert (second["step"], second["done"], second["total"]) == ("questions", 0, 7)
        assert second["skipped"] == 0
        assert second["step_started"] is not None and second["status"] == "running"


def test_a_count_past_its_total_raises_the_total(cfg, log_path, clock):
    """The total can be an estimate (the judge's calls)."""
    with tracked(cfg, "eval", log_path, clock) as tracker:
        progress.step("judge calls", 2)
        progress.advance(2)
        assert tracker.record["total"] == 2
        progress.advance()
        progress.advance()
        assert (tracker.record["done"], tracker.record["total"]) == (4, 4)
    assert (on_disk(cfg, "eval")["done"], on_disk(cfg, "eval")["total"]) == (4, 4)


def test_a_step_with_nothing_to_do_is_zero_of_zero(cfg, log_path, clock):
    with tracked(cfg, "embed", log_path, clock):
        progress.step("chunk files", 0)
    record = on_disk(cfg, "embed")
    assert (record["step"], record["done"], record["total"], record["status"]) == ("chunk files", 0, 0, "done")


# --------------------------------------------------------------------------------------
# The log line
# --------------------------------------------------------------------------------------

def lines(caplog):
    return [r.getMessage() for r in caplog.records if r.name == progress.__name__]


def test_the_log_line_comes_every_five_minutes_with_the_time_left(cfg, log_path, clock, caplog):
    assert progress.LOG_EVERY == 300
    with caplog.at_level(logging.INFO):
        with tracked(cfg, "answer", log_path, clock):
            progress.step("answers", 1000)
            clock.tick(299)
            progress.advance(100)
            assert lines(caplog) == []                         # not yet
            clock.tick(1)
            progress.advance(100)                              # 300 s in: 200 done, 800 to go at 1.5 s each
            assert lines(caplog) == ["answer: answers 200/1000 (20%), 5m00s in this step, ~20m00s left"]
            clock.tick(100)
            progress.advance(100)
            assert len(lines(caplog)) == 1                     # the next one a full interval later
            clock.tick(200)
            progress.advance(100)
    assert lines(caplog) == ["answer: answers 200/1000 (20%), 5m00s in this step, ~20m00s left",
                             "answer: answers 400/1000 (40%), 10m00s in this step, ~15m00s left"]
    assert all(r.levelno == logging.INFO for r in caplog.records if r.name == progress.__name__)


def test_a_new_step_restarts_the_clock_of_the_log_line(cfg, log_path, clock, caplog):
    with caplog.at_level(logging.INFO):
        with tracked(cfg, "filter-qa", log_path, clock):
            progress.step("critic requests", 10)
            clock.tick(250)
            progress.step("questions", 10)
            clock.tick(250)
            progress.advance()                                 # 500 s into the stage, 250 into the step
            assert lines(caplog) == []
            clock.tick(51)
            progress.advance()
    assert lines(caplog) == ["filter-qa: questions 2/10 (20%), 5m01s in this step, ~20m04s left"]


def test_time_left_leaves_out_the_units_that_needed_no_work(cfg, log_path, clock, caplog):
    """A resumed gen-qa: 100 of 150 documents were done already and took no time. The rate is that of the 1 document that
    was worked on in 5 minutes (49 more to go: 4h05m), not of 101 documents in 5 minutes (2m25s)."""
    with caplog.at_level(logging.INFO):
        with tracked(cfg, "gen-qa", log_path, clock) as tracker:
            progress.step("documents", 150)
            progress.advance(100, skipped=True)
            clock.tick(300)
            progress.advance()
            assert lines(caplog) == ["gen-qa: documents 101/150 (67%), 5m00s in this step, ~4h05m00s left"]
            assert (tracker.record["done"], tracker.record["skipped"]) == (101, 100)
    assert on_disk(cfg, "gen-qa")["skipped"] == 100


def test_the_log_line_says_the_time_left_is_not_known_until_a_unit_with_work_is_done(cfg, log_path, clock, caplog):
    with caplog.at_level(logging.INFO):
        with tracked(cfg, "parse", log_path, clock):
            progress.step("documents", 150)
            clock.tick(300)
            progress.advance(100, skipped=True)                # 100 cached PDFs: nothing to base a rate on
            clock.tick(300)
            progress.advance(1, skipped=True)
            clock.tick(300)
            progress.advance()                                 # the first one Docling had to read
    assert lines(caplog) == ["parse: documents 100/150 (67%), 5m00s in this step, time left not known yet",
                             "parse: documents 101/150 (67%), 10m00s in this step, time left not known yet",
                             "parse: documents 102/150 (68%), 15m00s in this step, ~12h00m00s left"]


def test_skipped_units_count_in_done_and_are_reset_by_a_new_step(cfg, log_path, clock):
    with tracked(cfg, "index", log_path, clock) as tracker:
        progress.step("collections", 12)
        progress.advance(skipped=True)
        progress.advance()
        progress.advance(3, skipped=True)
        assert (tracker.record["done"], tracker.record["skipped"]) == (5, 4)
        progress.step("collections", 2)
        assert (tracker.record["done"], tracker.record["skipped"]) == (0, 0)


@pytest.mark.parametrize("seconds, text", [(0, "0.0s"), (7.3, "7.3s"), (59, "59.0s"), (60, "1m00s"), (125, "2m05s"),
                                          (3599, "59m59s"), (3600, "1h00m00s"), (9370, "2h36m10s")])
def test_format_duration(seconds, text):
    assert progress.format_duration(seconds) == text


def test_the_command_line_formats_its_durations_the_same_way():
    assert cli._elapsed(time.monotonic() - 9370.2) == "2h36m10s"
    assert cli._elapsed(time.monotonic() - 125.1) == "2m05s"
    assert cli._elapsed(time.monotonic()) == "0.0s"


# --------------------------------------------------------------------------------------
# read: a "running" record is believed only while its process holds the lock
# --------------------------------------------------------------------------------------

def test_read_gives_none_without_a_file_and_creates_nothing(cfg):
    assert read(cfg, "answer") is None
    assert not cfg.paths.runs_dir.exists()                     # no run folder, no stages folder, no lock file


def test_read_gives_none_for_a_file_that_is_no_record(cfg):
    path = stage_file(cfg, "answer")
    path.parent.mkdir(parents=True)
    for content in ("", "{half", "[1, 2]", "\"running\""):
        path.write_text(content, encoding="utf-8")
        assert read(cfg, "answer") is None


def test_read_creates_no_lock_file_and_changes_nothing(cfg, log_path, clock):
    with tracked(cfg, "answer", log_path, clock) as tracker:
        pass
    tracker.record.update(status="running", ended=None)
    progress.write_json(stage_file(cfg, "answer"), tracker.record)           # a record of a stage that was killed
    before = stage_file(cfg, "answer").read_bytes()
    assert read(cfg, "answer")["status"] == "stopped"
    assert stage_file(cfg, "answer").read_bytes() == before                    # the file still says "running"
    assert not (cfg.paths.runs_dir / ".lock").exists()


@pytest.mark.parametrize("status, error", [("done", None), ("failed", "ValueError: boom"), ("stopped", None),
                                           ("refused", "retrieval.k_max: 20 -> 10")])
def test_read_returns_a_record_that_ended_as_it_is(cfg, log_path, clock, status, error):
    with tracked(cfg, "answer", log_path, clock) as tracker:
        progress.step("answers", 4)
        tracker.end(status, error)
    assert read(cfg, "answer") == on_disk(cfg)
    assert (read(cfg, "answer")["status"], read(cfg, "answer")["error"]) == (status, error)


def test_a_running_record_while_this_process_holds_the_lock_is_running(cfg, log_path, clock):
    with stage_lock(cfg, "answer"):
        with tracked(cfg, "answer", log_path, clock):
            progress.step("answers", 10)
            record = read(cfg, "answer")
            assert (record["status"], record["error"], record["pid"]) == ("running", None, os.getpid())
            assert (record["step"], record["total"]) == ("answers", 10)


def test_a_running_record_with_nobody_holding_the_lock_is_stopped(cfg, log_path, clock):
    """The stage crashed (or was killed): its file says running, the lock is free."""
    with tracked(cfg, "answer", log_path, clock):
        progress.step("answers", 10)
        progress.advance(3)
        record = read(cfg, "answer")                           # no stage_lock around it: nobody holds the lock
    assert (record["status"], record["error"]) == ("stopped", STOPPED_ERROR)
    assert "killed, out of memory, or the machine stopped" in STOPPED_ERROR
    assert (record["step"], record["total"], record["ended"]) == ("answers", 10, None)   # the rest as the file has it


def test_a_running_record_after_the_lock_was_released_is_stopped(cfg, log_path, clock):
    with tracked(cfg, "answer", log_path, clock) as tracker:
        with stage_lock(cfg, "answer"):
            assert read(cfg, "answer")["status"] == "running"
        assert (cfg.paths.runs_dir / ".lock").exists()                              # the file stays, emptied
        assert read(cfg, "answer")["status"] == "stopped"
    assert tracker.record["status"] == "done"


def test_a_running_record_while_another_process_holds_the_lock_is_stopped(cfg, log_path, clock):
    """Another stage runs now (another pid): the old file is a leftover of a stage that died."""
    with tracked(cfg, "answer", log_path, clock) as tracker:
        tracker.record["pid"] = os.getpid() + 1
        progress.write_json(stage_file(cfg, "answer"), tracker.record)
        with stage_lock(cfg, "chunk"):                                              # this process, a different pid
            record = read(cfg, "answer")
    assert (record["status"], record["error"]) == ("stopped", STOPPED_ERROR)
    assert record["pid"] == os.getpid() + 1


def test_a_stage_that_ends_between_the_read_and_the_lock_test_is_not_reported_as_stopped(cfg, log_path, clock, monkeypatch):
    """`read` sees "running"; the stage then writes "done" and lets the lock go; the test finds the lock free. The file
    is read once more, and what it says now is returned: done, not "ended without recording why"."""
    with tracked(cfg, "answer", log_path, clock) as tracker:
        progress.step("answers", 4)
        running = dict(tracker.record)
    ended = {**running, "status": "done", "ended": "2026-12-14T12:00:00"}
    progress.write_json(stage_file(cfg, "answer"), running)
    probes = []

    def probe_during_the_end(cfg):
        probes.append(1)
        progress.write_json(stage_file(cfg, "answer"), ended)           # the stage's last write comes first
        return False, None                                              # then the lock is free
    monkeypatch.setattr(progress, "probe", probe_during_the_end)
    record = read(cfg, "answer")
    assert record == ended and record["error"] is None and len(probes) == 1


def test_a_new_invocation_that_starts_between_the_read_and_the_lock_test_is_judged_on_its_own(cfg, log_path, clock,
                                                                                              monkeypatch):
    """The file says "running" for a dead stage; its lock test finds the lock free; meanwhile another stage has taken the
    lock and written its own "running" record. That one is believed, as it holds the lock."""
    dead = {"stage": "answer", "run_id": cfg.run_id, "pid": 111, "status": "running", "step": "answers", "done": 2}
    new = {**dead, "pid": 222, "done": 0}
    progress.write_json(stage_file(cfg, "answer"), dead)
    answers = iter([(False, None), (True, {"stage": "answer", "run_id": cfg.run_id, "pid": 222, "started": "x"})])

    def probe_with_a_new_stage(cfg):
        result = next(answers)
        if result == (False, None):
            progress.write_json(stage_file(cfg, "answer"), new)
        return result
    monkeypatch.setattr(progress, "probe", probe_with_a_new_stage)
    assert read(cfg, "answer") == new


def test_a_record_that_is_still_running_when_read_again_and_not_held_is_stopped(cfg, log_path, clock, monkeypatch):
    dead = {"stage": "answer", "run_id": cfg.run_id, "pid": 111, "status": "running", "step": "answers", "done": 2}
    progress.write_json(stage_file(cfg, "answer"), dead)
    monkeypatch.setattr(progress, "probe", lambda cfg: (False, None))
    assert read(cfg, "answer") == {**dead, "status": "stopped", "error": STOPPED_ERROR}


@pytest.mark.parametrize("content", [b"", b'{"stage": "answ', b"garbage", b"[1, 2]"])
def test_a_held_lock_with_unreadable_details_counts_as_running(cfg, log_path, clock, foreign_lock, content):
    foreign_lock(content)
    with tracked(cfg, "answer", log_path, clock):
        assert read(cfg, "answer")["status"] == "running"


HOLDER = """
import sys, time
from pathlib import Path
from types import SimpleNamespace
from chunkeval.core import progress
from chunkeval.core.lock import stage_lock

cfg = SimpleNamespace(paths=SimpleNamespace(runs_dir=Path(sys.argv[1])), run_id=sys.argv[2])
progress.WRITE_EVERY = 0.1                  # a tenth of a second, so the test doesn't wait a whole one
with stage_lock(cfg, "answer"):
    with progress.track(cfg, "answer", sys.argv[3]):
        progress.step("answers", 10)
        progress.advance(3)
        print("running", flush=True)
        time.sleep(120)
"""


@pytest.fixture
def stage_process(cfg, tmp_path):
    """A process that takes the lock and tracks an `answer` stage, once it printed "running". Killed at the
    end of the test, so a failing test can't leave it behind for two minutes."""
    proc = subprocess.Popen([sys.executable, "-c", HOLDER, str(cfg.paths.runs_dir), cfg.run_id, str(tmp_path / "x.log")],
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        ready, _, _ = select.select([proc.stdout], [], [], 60)
        line = proc.stdout.readline() if ready else ""
        if line.strip() != "running":
            proc.kill()
            pytest.fail(f"the stage process didn't start: {line!r} {proc.communicate()[1]}")
        yield proc
    finally:
        proc.kill()
        proc.wait()
        proc.stdout.close()
        proc.stderr.close()


def test_a_stage_that_was_killed_reads_as_stopped(cfg, stage_process):
    record = read(cfg, "answer")
    assert (record["status"], record["pid"], record["step"], record["total"]) == ("running", stage_process.pid,
                                                                                  "answers", 10)

    deadline = time.monotonic() + 10                           # its 3 advances came right after the step's write
    while on_disk(cfg)["done"] != 3 and time.monotonic() < deadline:
        time.sleep(0.05)                                       # the process's writer thread brings them, nobody calls
    assert on_disk(cfg)["done"] == 3

    stage_process.send_signal(signal.SIGKILL)
    stage_process.wait()
    assert on_disk(cfg)["status"] == "running"                 # it couldn't say otherwise
    record = read(cfg, "answer")
    assert (record["status"], record["error"]) == ("stopped", STOPPED_ERROR)
    assert (record["pid"], record["step"], record["done"], record["total"]) == (stage_process.pid, "answers", 3, 10)


def test_a_killed_stage_is_stopped_also_when_another_stage_runs_now(cfg, stage_process):
    stage_process.send_signal(signal.SIGKILL)
    stage_process.wait()
    with stage_lock(cfg, "chunk"):                              # taken over the killed stage's leftover details
        assert read(cfg, "answer")["status"] == "stopped"


def test_the_tracker_runs_on_the_monotonic_clock_unless_given_another(cfg, log_path):
    tracker = Tracker(cfg, "answer", log_path)
    tracker.step("answers", 1)
    tracker.advance()
    tracker.end("done")
    assert on_disk(cfg)["done"] == 1
