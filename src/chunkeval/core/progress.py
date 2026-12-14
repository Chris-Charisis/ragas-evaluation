"""What a running stage reports: runs/<run_id>/stages/<stage>.json, and a log line every few minutes.

Why: long stages were silent (`answer` logged nothing for 2h36m, the critic of `filter-qa` for up to 46 minutes),
so nothing showed whether they were alive, how far they were or when they would end. The file is what the UI
(and `chunkeval status`) reads; the log line is for the command line.

Stage code reports with two functions and needs nothing else:
    progress.step("answers", total)     # a new step of `total` units, done = 0
    progress.advance()                  # one unit more (`advance(n)`: n units)
    progress.advance(skipped=True)      # one unit that needed no work (cached, up to date, nothing left to ask)
Both do nothing when no stage is tracked, so stage functions called directly (tests, a notebook) are unchanged.
Only `cli.run_stage` tracks a stage, with `track`, which keeps one module-level current `Tracker`. The stage code
calls them from the stage's own thread only: `ChatLLM.chat_many` calls `advance` from its calling thread, and the
judge's asyncio loop runs in the stage's thread too. A step name is a short plural noun for what is counted
("answers"), so a reader can show "answers 1,234 / 5,000".

The file is one JSON object, written atomically (`store.write_json`), with these fields:
    stage, run_id, pid
    status          running | done | failed | stopped | refused. `failed`: an exception, with `error` as
                    "<ExceptionType>: <message>" (the traceback stays in the log). `stopped`: Ctrl+C.
                    `refused`: a guard refused the stage without --accept-config; `error` is its text.
    started, updated, ended      ISO local time to the second, as the lock's `started`; `ended` is null while running
    log             the absolute path of this invocation's log file
    step, done, skipped, total, step_started
                    the current step (null, 0, 0, 0, null before the first one). `skipped` is how many of the
                    `done` units needed no work. A reader estimates the time left from the others:
                    (now - step_started) / (done - skipped) * (total - done), and only once done > skipped.
                    Counting them in `done` keeps the bar true; leaving them out of the rate keeps the time honest,
                    since a resumed stage gets through its finished units in almost no time.
    error           null, or the text above
A count that passes its total raises the total, since a total can be an estimate (the judge's calls).

When it is written. The stage's start, a new step and the end are written at once; a new step replaces the counts
of the one before. A count reaches the file within WRITE_EVERY seconds, with at most one write in that time: `advance`
writes at once when the last write is that old, and otherwise leaves the count for a small background thread of the
tracker, which writes it when the time is up, also when no further `advance` comes (a stage that goes on to something
else after its last unit, or gets through a hundred cached units in a third of a second). The stage never waits
for it: the thread only waits for the time, and the stage at most for the write in progress, a few hundred bytes.
It is a daemon, ended and joined with the tracker, and a file that can't be written (the folder can't be made, the
disk is full) is one warning in the log, never a stopped stage. About every LOG_EVERY seconds `advance` also logs
`answer: answers 1234/5000 (25%), 12m34s in this step, ~37m42s left` (the time left is not known until a unit with
work is done).

A stage that is killed can't say so: its file says "running" for ever. `read` is what a reader calls, and it
checks the lock (core/lock.py): a "running" record counts only while that process holds the lock.

Reads:  runs/<run_id>/stages/<stage>.json (`read`)
Writes: the same file, and one log line about every LOG_EVERY seconds of a step
Used by: cli.py (`track`, `format_duration`); the stage loops and `ChatLLM.chat_many` (`step`, `advance`).
"""
from __future__ import annotations

import json
import logging
import os
import threading
import time
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Iterator

from chunkeval.core.lock import probe
from chunkeval.core.schema import Config
from chunkeval.core.store import write_json

log = logging.getLogger(__name__)

WRITE_EVERY = 1.0        # seconds: the file is written at most this often, and a count reaches it within this time
LOG_EVERY = 300.0        # seconds: about how often `advance` logs the progress line
JOIN_TIMEOUT = 5.0       # seconds the end of a tracker waits for its writer thread (it only ever waits for a write)
WRITER_NAME = "progress-writer"

# What `read` says of a "running" record whose process is gone.
STOPPED_ERROR = "the process ended without recording why (killed, out of memory, or the machine stopped)"


def format_duration(seconds: float) -> str:
    """"7.3s", "4m05s" or "2h36m10s"."""
    if seconds < 60:
        return f"{seconds:.1f}s"
    minutes, seconds = divmod(round(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours}h{minutes:02d}m{seconds:02d}s" if hours else f"{minutes}m{seconds:02d}s"


def error_text(error: BaseException) -> str:
    """The `error` of a failed stage: "<ExceptionType>: <message>"."""
    return f"{type(error).__name__}: {error}"


def stage_file(cfg: Config, stage: str) -> Path:
    """runs/<run_id>/stages/<stage>.json (not created)."""
    return cfg.paths.runs_dir / cfg.run_id / "stages" / f"{stage}.json"


def _stamp() -> str:
    return datetime.now().isoformat(timespec="seconds")


class Tracker:
    """The record of one stage invocation, kept in `record` (the file's content) and written to its file.

    `clock`: seconds on a monotonic clock, for the throttle and the time left; a test passes its own.
    `background`: whether a thread writes a count that the throttle held back, when its time is up (see the module
    docstring). A test with a fake clock turns it off and calls `flush` itself.

    Everything that touches `record` runs under one lock, so the stage's thread and the writer's never see it half
    changed. The lock is held for no more than a write."""

    def __init__(self, cfg: Config, stage: str, log_path: str | Path,
                 clock: Callable[[], float] = time.monotonic, background: bool = True) -> None:
        self.stage = stage
        self._clock = clock
        # Not `store.run_dir`: it makes the folder, and a folder that can't be made must be a warning, as a failed
        # write is. `write_json` makes it, inside `_write`.
        self._path = stage_file(cfg, stage)
        now = _stamp()
        self.record: dict[str, Any] = {
            "stage": stage, "run_id": cfg.run_id, "pid": os.getpid(), "status": "running", "started": now,
            "updated": now, "ended": None, "log": str(log_path), "step": None, "done": 0, "skipped": 0, "total": 0,
            "step_started": None, "error": None}
        self._step_start = self._last_log = self._last_write = clock()
        self._warned = False
        self._dirty = False                          # a count the file doesn't have yet
        self._closed = False
        self._cond = threading.Condition()           # the lock, and what the writer sleeps on
        self._writer: threading.Thread | None = None
        with self._cond:
            self._write(self._last_write)
        if background:
            self._writer = threading.Thread(target=self._run_writer, name=WRITER_NAME, daemon=True)
            self._writer.start()

    # -- writing: the caller holds `_cond` ----------------------------------------------------------

    def _write(self, now: float) -> None:
        """Write the record. A file that can't be written is a warning, once: reporting never stops a stage
        that may have been running for hours."""
        self.record["updated"] = _stamp()
        self._last_write = now
        self._dirty = False
        try:
            write_json(self._path, self.record)
        except Exception as e:                       # an OSError, but nothing here may stop the stage
            if not self._warned:
                self._warned = True
                log.warning("%s: could not write %s: %s", self.stage, self._path, e)

    def _wait(self) -> float | None:
        """None when the file has every count, else the seconds until it may be written again (0: now)."""
        if not self._dirty:
            return None
        return max(0.0, WRITE_EVERY - (self._clock() - self._last_write))

    def flush(self) -> None:
        """Write a held-back count if its time is up. What the writer thread does; a test calls it itself."""
        with self._cond:
            if not self._closed and self._wait() == 0.0:
                self._write(self._clock())

    def _run_writer(self) -> None:
        try:
            with self._cond:
                while not self._closed:
                    wait = self._wait()
                    if wait == 0.0:
                        self._write(self._clock())
                    else:
                        self._cond.wait(wait)        # None: until `advance` has a count to hold back
        except Exception as e:                       # never stops the stage: the counts then wait for the next write
            log.warning("%s: the progress writer stopped: %s", self.stage, e)

    # -- reporting: the stage's thread ----------------------------------------------------------------

    def step(self, name: str, total: int) -> None:
        """Start a new step: done = 0, written at once."""
        with self._cond:
            if self._closed:
                return
            now = self._clock()
            self.record.update(step=name, done=0, skipped=0, total=total, step_started=_stamp())
            self._step_start = self._last_log = now
            self._write(now)

    def advance(self, n: int = 1, skipped: bool = False) -> None:
        """Count `n` more units, `skipped` when they needed no work. Writes the file when the last write is
        WRITE_EVERY old, else leaves the count to the writer thread; logs about every LOG_EVERY."""
        with self._cond:
            if self._closed:
                return
            now = self._clock()
            r = self.record
            r["done"] += n
            if skipped:
                r["skipped"] += n
            r["total"] = max(r["total"], r["done"])
            if r["done"] and now - self._last_log >= LOG_EVERY:
                self._last_log = now
                self._log_progress(now - self._step_start)
            held_back = self._dirty
            self._dirty = True
            if self._wait() == 0.0:
                self._write(now)
            elif not held_back:
                self._cond.notify()                  # the writer starts counting down; later counts join this one

    def _log_progress(self, elapsed: float) -> None:
        r = self.record
        worked = r["done"] - r["skipped"]
        left = (f"~{format_duration(elapsed / worked * (r['total'] - r['done']))} left" if worked
                else "time left not known yet")
        log.info("%s: %s %d/%d (%.0f%%), %s in this step, %s", self.stage, r["step"], r["done"], r["total"],
                 100 * r["done"] / r["total"], format_duration(elapsed), left)

    def end(self, status: str, error: str | None = None) -> None:
        """Record how the stage ended, written at once, and stop the writer. Only the first way out counts."""
        with self._cond:
            if self._closed:
                return
            self._closed = True
            self.record.update(status=status, error=error, ended=_stamp())
            self._write(self._clock())
            self._cond.notify_all()
        self._join()

    def close(self) -> None:
        """Stop the writer, however the tracker's block ended; a record `end` hasn't closed is left as it is."""
        with self._cond:
            self._closed = True
            self._cond.notify_all()
        self._join()

    def _join(self) -> None:
        if self._writer is not None and self._writer is not threading.current_thread():
            self._writer.join(JOIN_TIMEOUT)


_current: Tracker | None = None


def step(name: str, total: int) -> None:
    """Start a new step of the tracked stage: `name` is what is counted (a plural noun), `total` how many.
    Does nothing when no stage is tracked."""
    if _current is not None:
        _current.step(name, total)


def advance(n: int = 1, skipped: bool = False) -> None:
    """Count `n` more units in the current step; `skipped`: they needed no work (already cached, up to date,
    nothing left to ask), which keeps them out of the time left. Does nothing when no stage is tracked."""
    if _current is not None:
        _current.advance(n, skipped)


@contextmanager
def track(cfg: Config, stage: str, log_path: str | Path, clock: Callable[[], float] = time.monotonic,
          background: bool = True) -> Iterator[Tracker]:
    """Track a stage for the `with` block: write its file (status running) and make it the current one that
    `step` and `advance` report to. The caller ends it with `Tracker.end` where it knows why (a refusal, an
    error); a way out it didn't mark is ended here: `stopped` for Ctrl+C, `failed` for any other exception,
    `done` when the block returns. The tracker's writer thread is stopped on every way out."""
    global _current
    tracker = Tracker(cfg, stage, log_path, clock, background)
    previous, _current = _current, tracker
    try:
        yield tracker
    except KeyboardInterrupt:
        tracker.end("stopped")
        raise
    except BaseException as e:
        tracker.end("failed", error_text(e))
        raise
    else:
        tracker.end("done")
    finally:
        _current = previous
        tracker.close()


def _load(cfg: Config, stage: str) -> dict[str, Any] | None:
    try:
        record = json.loads(stage_file(cfg, stage).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return record if isinstance(record, dict) else None


def read(cfg: Config, stage: str) -> dict[str, Any] | None:
    """The record of `stage` under cfg's run_id, or None when there is none (or it isn't a JSON object).

    A record that says "running" is believed only while that stage holds the lock: the lock is held and
    its details name the record's pid (a held lock whose details can't be read counts as held). Otherwise
    the stage was killed, or another stage holds the lock now, and the record is returned as `stopped`,
    with STOPPED_ERROR. But a stage that ended normally between the read of its file and the test of the
    lock has written its end before it let the lock go: when the lock isn't the record's, the file is read
    once more, and a record that no longer says "running", or is another stage's already, is judged on its own.
    Only reads: creates and writes nothing."""
    record = _load(cfg, stage)
    for _ in range(2):
        if record is None or record.get("status") != "running":
            return record
        held, holder = probe(cfg)
        if held and (holder is None or holder["pid"] == record.get("pid")):
            return record
        latest = _load(cfg, stage)
        if latest is None or (latest.get("status") == "running" and latest.get("pid") == record.get("pid")):
            break                                    # still the same stage's "running": it died
        record = latest
    if record is not None and record.get("status") == "running":
        record = {**record, "status": "stopped", "error": STOPPED_ERROR}
    return record
