"""One stage at a time: a lock on <runs_dir>/.lock, held by `cli.main` for as long as a stage runs.

Why: two stages at once would compete for the one GPU and write to the same files. The lock is an
`fcntl.flock` on an open file, so the OS releases it when the process ends, also when it is killed:
there is no stale lock to clean up. It covers every run_id under the same runs folder, and it never
waits: a second stage is refused at once, with the name of the one that holds it.

The file is never deleted (a deleted file that is still locked lets two processes each lock a
different file of the same name). While a stage runs it holds one JSON object, so a refusal can name
the stage: {"stage", "run_id", "pid", "started"}. The content is only for the message. The lock
decides: what a killed stage left behind is overwritten by the next one, and a content that is empty,
cut off or not that object still gives a refusal, just without the name.

Typical use (see cli.py):
    with stage_lock(cfg, "parse"):      # raises StageRunning when another stage holds it
        ...                             # the stage

Used by: cli.py.
"""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime
import fcntl
import json
import logging
import os
from typing import Any, Iterator

from chunkeval.core.schema import Config

log = logging.getLogger("chunkeval")

LOCK_NAME = ".lock"
_READ_BYTES = 4096                  # far more than the details take; a longer content isn't ours


class StageRunning(RuntimeError):
    """Another stage holds the lock (`stage_lock` refuses)."""


def _holder(fd: int) -> dict[str, Any] | None:
    """The details the running stage wrote, or None when the content isn't exactly that object.
    Reads without moving the file offset, and never changes the file."""
    try:
        info = json.loads(os.pread(fd, _READ_BYTES, 0))
    except ValueError:                          # empty, cut off, or not JSON (nor even UTF-8)
        return None
    if (isinstance(info, dict) and all(isinstance(info.get(k), str) for k in ("stage", "run_id", "started"))
            and type(info.get("pid")) is int):
        return info
    return None


def _refusal(stage: str, holder: dict[str, Any] | None) -> str:
    if holder is None:
        running = "another stage is running (its details can't be read from the lock file)"
    else:
        running = (f"stage {holder['stage']} of run {holder['run_id']} is running "
                   f"(started {holder['started']}, process {holder['pid']})")
    return (f"can't start stage {stage}: {running}. Only one stage runs at a time, since they would compete "
            "for the GPU and write to the same files. Wait for it to end, or stop it with Ctrl+C in its own terminal")


@contextmanager
def stage_lock(cfg: Config, stage: str) -> Iterator[None]:
    """Hold the lock for the `with` block, or raise StageRunning at once when another stage holds it.

    The details go into the file right after the lock is taken and out of it before the lock is
    released, on every way out of the block. A refused stage doesn't touch the file."""
    path = cfg.paths.runs_dir / LOCK_NAME
    path.parent.mkdir(parents=True, exist_ok=True)
    # No O_TRUNC: opening must not empty the file before we hold the lock, or a refused stage would
    # erase the details of the one that runs. The fd is not inherited by child processes.
    fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o644)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise StageRunning(_refusal(stage, _holder(fd))) from None
        details = {"stage": stage, "run_id": cfg.run_id, "pid": os.getpid(),
                   "started": datetime.now().isoformat(timespec="seconds")}
        os.ftruncate(fd, 0)                     # whatever a killed stage left behind
        os.pwrite(fd, json.dumps(details).encode("utf-8"), 0)
        try:
            yield
        finally:
            try:
                os.ftruncate(fd, 0)
            except OSError as e:                # harmless (the lock decides), and never hides the stage's error
                log.warning("could not empty %s: %s", path, e)
    finally:
        os.close(fd)                            # releases the lock
