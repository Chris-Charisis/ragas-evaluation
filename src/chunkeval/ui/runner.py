"""What the Run screen does, without Streamlit: list the experiments, start a stage in a process of its own, stop
it, say what is running and why a button is off, find the log to show, and write the config of a new experiment.

Why a module of its own: everything here is testable with plain pytest (a real child process included), and
`run_page.py` only draws. It never imports streamlit, and it never imports `chunkeval.evaluation.ragas_eval` (that
imports ragas): the estimate's path is `config.estimate_path`.

How a stage is started (`launch`): `python -m chunkeval.cli <stage> --config <file> <options>` in a session of its
own (`start_new_session`), so closing the browser, the UI or its terminal doesn't stop it; stdin from /dev/null,
and stdout and stderr to a file, never a pipe, which would break the stage when the UI is gone. Two files per stage
under `<runs_dir>/<run_id>/ui/`: `<stage>.console.log`, replaced at each launch, and `<stage>.json`, the launch
record (argv, options, pid, time). The stage's own log and progress file are the stage's, as ever; the console
file is what shows a refusal that comes before them (a taken lock, a config or secrets error).

One stage at a time, and the GPU. Every start button is off while the lock is held by anyone (`lock.probe`) or while
a process this UI started hasn't exited (`Registry`). The second rule is the decision of plan item 2.1: after SIGINT
the lock can be free while a request to Ollama still uses the GPU (`ChatLLM.chat_many` doesn't wait for requests
already sent, and the unload waits 60 s and then only warns), so the UI waits for the process, not only for the lock.
A stage started in a terminal and stopped from here is waited for the same way (its pid), though it isn't our child.

Stop (`stop`) sends SIGINT, only SIGINT, to the pid in the lock's details after a fresh `lock.probe` says that pid
still holds the lock, for this run. It never signals anything else.

Reads:  configs/*.yaml, runs/<run_id>/stages/<stage>.json (core/progress.py), the lock, runs/<run_id>/ragas/estimate.json,
        the stages' log files, `chunkeval status --json` (a subprocess: `status.collect` loads torch)
Writes: runs/<run_id>/ui/<stage>.console.log and <stage>.json (not for a read-only run), configs/<name>.yaml (a new
        experiment, never over an existing file)
Used by: ui/run_page.py
"""
from __future__ import annotations

import json
import os
import re
import signal
import subprocess
import sys
import threading
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

from chunkeval import cli, status
from chunkeval.core import config, lock
from chunkeval.core.schema import REPO_ROOT, Config
from chunkeval.core.store import write_json

# Runs the UI only reads: the finished study. No button of the Run screen starts, stops or changes anything for
# them, and nothing is written under their folder (not even ui/). Decided by the user, 2026-12-19: `--accept-config`
# would replace the finished study's config.yaml.
READ_ONLY_RUNS = ("full_data-v1.0",)

CONFIGS_DIR = REPO_ROOT / "configs"
COMMAND = [sys.executable, "-m", "chunkeval.cli"]      # what a stage's argv starts with; tests replace it
STATUS_TIMEOUT = 300                                    # seconds: Weaviate that never answers costs 30 s per read

# Where each option of `cli.OPTIONS` goes on the screen. tests/test_ui_runner.py fails when an option is in none of
# these (a new option has to be decided here) or in two.
WIDGET_OPTIONS = ("corpora", "embedders", "limit", "recreate")   # a widget in the stage's options
BUTTON_OPTIONS = ("dry_run",)                                    # not a widget: `eval`'s "Estimate cost" button
NOT_OFFERED = ("pilot",                    # paid: item 2.2
               "corpus", "yes")            # remove-corpus stays command-line only

NAME_RULE = "starts with a letter and holds only letters, digits, - _ and ."
_NAME = re.compile(r"[A-Za-z][A-Za-z0-9._-]*")
LOG_LINES = 200                                         # how much of a log file the screen shows
LOG_BYTES = 64 * 1024


def config_from_argv(argv: list[str]) -> Path | None:
    """The `--config` that `chunkeval ui` passed on to the app (after `--`), as an absolute path, or None."""
    import argparse
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--config")
    given, _ = parser.parse_known_args(argv)
    if not given.config:
        return None
    path = Path(given.config)
    return path if path.is_absolute() else REPO_ROOT / path


def stages_shown() -> list[str]:
    """The rows of the screen, in pipeline order: the stages `chunkeval status` checks (so not `export-ragas` nor
    `remove-corpus`)."""
    return list(status.CHECKS)


def offered_options(stage: str) -> list[str]:
    """The options of the stage that get a widget on the screen."""
    return [o for o in cli.STAGES[stage].options if o in WIDGET_OPTIONS]


def option_help(option: str) -> str:
    """The CLI's own help text for an option."""
    import argparse
    return cli.OPTIONS[option](argparse.ArgumentParser(add_help=False)).help or ""


# --------------------------------------------------------------------------------------
# The experiments: configs/*.yaml
# --------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Experiment:
    key: str                  # what the URL holds: the file name in configs/, else the whole path
    path: Path
    run_id: str | None        # None when the config can't be loaded
    error: str | None = None

    @property
    def label(self) -> str:
        return f"{self.run_id} ({self.path.name})" if self.run_id else f"{self.path.name} (can't be loaded)"


def experiment_key(path: Path, configs_dir: Path) -> str:
    return path.name if path.parent == configs_dir else str(path)


def list_experiments(configs_dir: Path, extra: Path | None = None) -> list[Experiment]:
    """Every `*.yaml` of `configs_dir`, by file name, plus `extra` (the `--config` of `chunkeval ui`) when it is
    somewhere else. A config that fails to load keeps its error."""
    paths = sorted(configs_dir.glob("*.yaml"))
    if extra is not None and extra not in paths:
        paths.append(extra)
    found = []
    for path in paths:
        try:
            found.append(Experiment(experiment_key(path, configs_dir), path, config.load_config(path).run_id))
        except Exception as e:                      # a pydantic error, a YAML error, a missing file, a cycle
            found.append(Experiment(experiment_key(path, configs_dir), path, None, f"{type(e).__name__}: {e}"))
    return found


def first_experiment(experiments: list[Experiment], wanted: str | None, preferred: Path | None) -> int:
    """The index of the experiment to show first: the one named in the URL, else the `--config` of `chunkeval ui`,
    else `default.yaml`, else the first."""
    for index, e in enumerate(experiments):
        if wanted is not None and e.key == wanted:
            return index
    for index, e in enumerate(experiments):
        if preferred is not None and e.path == preferred:
            return index
    for index, e in enumerate(experiments):
        if e.path.name == "default.yaml":
            return index
    return 0


def _run_id_of(path: Path) -> Any:
    """The run_id a config file gives, also when it doesn't validate (then from its plain YAML)."""
    try:
        return config.load_config(path).run_id
    except Exception:
        try:
            return config.read_config(path.resolve()).get("run_id")
        except Exception:
            return None


class ExperimentError(ValueError):
    """A new experiment that can't be made; the text says why."""


def new_experiment(configs_dir: Path, base: Path, base_cfg: Config, name: str, own_data: bool,
                   data_root: Path | None = None) -> Path:
    """Write `configs_dir/<name>.yaml`: it extends `base`, has the run_id `name` and, with `own_data`, the data folder
    `data/<name>`. Returns its path.

    Refused when the name is bad, or `configs/<name>.yaml`, `<runs_dir>/<name>`, a config with that run_id or (with
    `own_data`) `data/<name>` exists. It never overwrites a file (it is opened for creation only), and a file that
    doesn't pass `config.load_config` is removed again. `data_root` is where `data/<name>` is looked for (tests)."""
    if not _NAME.fullmatch(name):
        raise ExperimentError(f"the name {name!r} isn't allowed: it {NAME_RULE}")
    target = configs_dir / f"{name}.yaml"
    if target.exists():
        raise ExperimentError(f"{config.shown_path(target)} exists already")
    run_folder = base_cfg.paths.runs_dir / name
    if run_folder.exists():
        raise ExperimentError(f"the run folder {config.shown_path(run_folder)} exists already")
    for path in sorted(configs_dir.glob("*.yaml")):
        if _run_id_of(path) == name:
            raise ExperimentError(f"{config.shown_path(path)} has the run_id {name} already")
    data_folder = (data_root or REPO_ROOT / "data") / name
    if own_data and data_folder.exists():
        raise ExperimentError(f"the data folder {config.shown_path(data_folder)} exists already")

    extends = os.path.relpath(base, configs_dir)        # the file name, for a config in configs/
    text = f"# Made by the UI from {extends}.\nextends: {extends}\nrun_id: \"{name}\"\n"
    if own_data:
        text += f"paths:\n  data_dir: \"data/{name}\"\n"
    try:
        with open(target, "x", encoding="utf-8") as f:     # "x": never over an existing file
            f.write(text)
    except FileExistsError:
        raise ExperimentError(f"{config.shown_path(target)} exists already") from None
    try:
        config.load_config(target)
    except Exception as e:
        target.unlink()
        raise ExperimentError(f"the new config doesn't pass the checks, so it was removed: {e}") from e
    return target


# --------------------------------------------------------------------------------------
# What runs: the processes this UI started, and the lock
# --------------------------------------------------------------------------------------

@dataclass
class Launched:
    """A stage this UI started."""
    process: subprocess.Popen
    stage: str
    run_id: str
    pid: int
    started: str
    argv: list[str]
    record_error: str | None = None       # why the launch record couldn't be written; the process runs all the same


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)                     # signal 0 only tests that the process exists
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


@dataclass
class Registry:
    """The processes this UI started, and the pids it asked to stop (with the stage and run they belong to, which the
    lock's details gave, so a stage started in a terminal keeps its row's "stopping …" until its process has exited).
    One for the whole server: `REGISTRY`, a module global, so it outlives reruns and closed tabs, and also
    Streamlit's "Clear cache", which empties `st.cache_resource` and would otherwise turn every start button on while
    a stopped process still uses the GPU."""
    _launched: list[Launched] = field(default_factory=list)
    _stopping: dict[int, tuple[str | None, str | None]] = field(default_factory=dict)
    _guard: threading.Lock = field(default_factory=threading.Lock)

    def add(self, launched: Launched) -> None:
        with self._guard:
            self._launched.append(launched)

    def alive(self) -> list[Launched]:
        """The started processes that haven't exited. `poll` reaps the ones that have, so none stays a zombie."""
        with self._guard:
            self._launched = [item for item in self._launched if item.process.poll() is None]
            return list(self._launched)

    def mark_stopping(self, pid: int, stage: str | None = None, run_id: str | None = None) -> None:
        with self._guard:
            self._stopping[pid] = (stage, run_id)

    def stopping(self, pid: int) -> bool:
        with self._guard:
            return pid in self._stopping

    def waiting_for(self) -> dict[int, tuple[str | None, str | None]]:
        """The pids asked to stop that still exist (not ours too: a stage started in a terminal and stopped here),
        with their (stage, run_id) when known."""
        with self._guard:
            self._stopping = {pid: who for pid, who in self._stopping.items() if _pid_alive(pid)}
            return dict(self._stopping)


REGISTRY = Registry()


@dataclass(frozen=True)
class Activity:
    """Who is running now, for the selected config's runs folder."""
    held: bool                          # the lock is held by someone
    holder: dict[str, Any] | None       # its details; None when the lock is held and they can't be read
    reason: str | None                  # why the start buttons are off, None when they may be on
    stopping: bool                      # a stop was asked, and the process hasn't exited
    stage: str | None = None            # the stage that runs (or is stopping), when known
    run_id: str | None = None           # and its run


def activity(cfg: Config, registry: Registry) -> Activity:
    """The busy rule of plan item 2.1: the start buttons are off while the lock is held, or while a process this UI
    started (or asked to stop) hasn't exited, since the lock can be free while the process still uses the GPU."""
    try:
        held, holder = lock.probe(cfg)
    except OSError as e:                    # the lock file can't be opened: not known to be free, so the buttons stay off
        return Activity(True, None, f"the lock can't be read ({type(e).__name__}: {e})", False)
    waiting = registry.waiting_for()
    live = registry.alive()
    if held:
        if holder is None:
            return Activity(True, None, "a stage is running (its details can't be read from the lock file)", False)
        what = f"stage {holder['stage']} of run {holder['run_id']}"
        if registry.stopping(holder["pid"]):
            return Activity(True, holder, f"stopping: waiting for {what} to end and its process to exit", True,
                            holder["stage"], holder["run_id"])
        return Activity(True, holder, f"{what} is running", False, holder["stage"], holder["run_id"])
    if waiting:
        stage, run_id = next(iter(waiting.values()))
        return Activity(False, None, "stopping: waiting for the process to exit", True, stage, run_id)
    if live:
        item = live[0]
        return Activity(False, None, f"stage {item.stage} of run {item.run_id} is running (started here, the process "
                                     "hasn't exited yet)", False, item.stage, item.run_id)
    return Activity(False, None, None, False)


@dataclass(frozen=True)
class StopResult:
    sent: bool
    message: str


def stop(cfg: Config, pid: int, registry: Registry) -> StopResult:
    """Send SIGINT to `pid`, the stage the screen showed with a Stop button, after a fresh `lock.probe` confirms
    that this pid holds the lock for this run. Nothing else is ever signalled."""
    held, holder = lock.probe(cfg)
    if not held:
        return StopResult(False, "no stage holds the lock now, so there is nothing to stop")
    if holder is None:
        return StopResult(False, "the lock's details can't be read, so it isn't known which process to stop")
    if holder["pid"] != pid:
        return StopResult(False, f"process {pid} doesn't hold the lock now ({holder['stage']} of run "
                                 f"{holder['run_id']}, process {holder['pid']} does)")
    if holder["run_id"] != cfg.run_id:
        return StopResult(False, f"the stage that holds the lock belongs to run {holder['run_id']}, not {cfg.run_id}")
    try:
        os.kill(pid, signal.SIGINT)
    except ProcessLookupError:
        return StopResult(False, f"process {pid} has ended already")
    registry.mark_stopping(pid, holder["stage"], holder["run_id"])
    return StopResult(True, f"stopping stage {holder['stage']}: SIGINT sent to process {pid}")


# --------------------------------------------------------------------------------------
# Starting a stage
# --------------------------------------------------------------------------------------

class ReadOnlyRun(RuntimeError):
    """Something tried to start a stage of a read-only run."""


class StageBusy(RuntimeError):
    """A stage can't start now: the busy rule (`activity`) says why."""


def build_argv(stage: str, config_file: Path, options: dict[str, Any] | None = None,
               prefix: list[str] | None = None) -> list[str]:
    """`python -m chunkeval.cli <stage> --config <file> <options>`. `options` are `cli.OPTIONS` names; empty ones
    (None, [], False) leave the option out, so the stage uses its default."""
    options = options or {}
    unknown = [o for o in options if o not in cli.STAGES[stage].options]
    if unknown:
        raise ValueError(f"stage {stage} has no option {unknown}")
    argv = [*(prefix if prefix is not None else COMMAND), stage, "--config", str(config_file)]
    for name in cli.STAGES[stage].options:
        value = options.get(name)
        if name == "corpora":
            argv += [arg for c in value or [] for arg in ("--corpus", c)]
        elif name == "embedders":
            argv += [arg for e in value or [] for arg in ("--embedder", e)]
        elif name == "limit" and value:
            argv += ["--limit", str(int(value))]
        elif name == "recreate" and value:
            argv.append("--recreate")
        elif name == "dry_run" and value:
            argv.append("--dry-run")
        elif value:
            raise ValueError(f"the screen offers no option {name}")
    return argv


def accepted_argv(record: dict[str, Any]) -> list[str]:
    """The argv of a refused launch, exactly, plus `--accept-config`."""
    return [*record["argv"], "--accept-config"]


def ui_dir(cfg: Config) -> Path:
    return cfg.paths.runs_dir / cfg.run_id / "ui"


def console_path(cfg: Config, stage: str) -> Path:
    return ui_dir(cfg) / f"{stage}.console.log"


def launch_path(cfg: Config, stage: str) -> Path:
    return ui_dir(cfg) / f"{stage}.json"


# Held from the busy check to the registered process, so two sessions (two threads of the server) can't both pass the
# check and start a stage: the second finds the first's process in the registry.
_LAUNCH_GUARD = threading.Lock()


def launch(cfg: Config, stage: str, argv: list[str], options: dict[str, Any] | None,
           registry: Registry) -> Launched:
    """Start `argv` in a session of its own, its output in the stage's console file, and write the launch record.

    Raises ReadOnlyRun for a read-only run, StageBusy when the busy rule holds *now* (checked again here, under a
    lock, not trusting what the page drew), both before anything is written, and OSError when the process can't
    start. The process is in the registry before the record is written, so a record that can't be written
    (`Launched.record_error`) never leaves a running stage unwatched."""
    if cfg.run_id in READ_ONLY_RUNS:
        raise ReadOnlyRun(f"run {cfg.run_id} is read-only: the UI starts nothing for it")
    with _LAUNCH_GUARD:
        busy = activity(cfg, registry).reason
        if busy:
            raise StageBusy(f"can't start {stage}: {busy}")
        folder = ui_dir(cfg)
        folder.mkdir(parents=True, exist_ok=True)
        with open(console_path(cfg, stage), "wb") as console:    # replaced at each launch; the child keeps its own fd
            process = subprocess.Popen(argv, cwd=REPO_ROOT, start_new_session=True, stdin=subprocess.DEVNULL,
                                       stdout=console, stderr=subprocess.STDOUT,
                                       env={**os.environ, "PYTHONUNBUFFERED": "1"})
        started = datetime.now().isoformat(timespec="seconds")
        launched = Launched(process, stage, cfg.run_id, process.pid, started, argv)
        registry.add(launched)
    try:
        write_json(launch_path(cfg, stage), {"stage": stage, "run_id": cfg.run_id, "argv": argv,
                                             "options": options or {}, "pid": process.pid, "started": started})
    except OSError as e:
        launched.record_error = f"{type(e).__name__}: {e}"
    return launched


def read_launch(cfg: Config, stage: str) -> dict[str, Any] | None:
    """The stage's launch record, or None when there is none or it can't be read."""
    try:
        record = json.loads(launch_path(cfg, stage).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return record if isinstance(record, dict) and isinstance(record.get("argv"), list) else None


# --------------------------------------------------------------------------------------
# What a row shows
# --------------------------------------------------------------------------------------

def own_record(record: dict[str, Any] | None, launched: dict[str, Any] | None) -> bool:
    """Whether the progress record is the one the last launch from here wrote: the record's pid is the launch's.
    Without a launch record (a stage started in a terminal) every record is its own."""
    return record is not None and (launched is None or record.get("pid") == launched.get("pid"))


def launch_without_record(record: dict[str, Any] | None, launched: dict[str, Any] | None) -> bool:
    """Whether the last launch from here ended (or hasn't started) without a progress record of its own: it left none,
    or only an older run's. A record that started after the launch is another run's, started in a terminal since, and
    is the stage's now."""
    if launched is None or own_record(record, launched):
        return False
    if record is None:
        return True
    try:
        return datetime.fromisoformat(record["started"]) < datetime.fromisoformat(launched["started"])
    except (KeyError, TypeError, ValueError):
        return True


def log_to_show(cfg: Config, stage: str, record: dict[str, Any] | None,
                launched: dict[str, Any] | None) -> tuple[str, Path] | None:
    """("console", file) or ("log", file): the console file when the last launch from here ended without a progress
    record of its own (a taken lock, a config or secrets error go only to the console), else the stage's own log."""
    console = console_path(cfg, stage)
    if launch_without_record(record, launched):
        return ("console", console) if console.exists() else None
    if record is not None and isinstance(record.get("log"), str):
        return "log", Path(record["log"])
    return None


def tail(path: Path, lines: int = LOG_LINES) -> str:
    """The last `lines` lines of a text file (its last LOG_BYTES at most); a file that can't be read gives the reason."""
    try:
        with open(path, "rb") as f:
            size = f.seek(0, os.SEEK_END)
            f.seek(max(0, size - LOG_BYTES))
            data = f.read()
    except OSError as e:
        return f"can't read {config.shown_path(path)}: {e}"
    return "\n".join(data.decode("utf-8", errors="replace").splitlines()[-lines:])


def dry_run_estimate(cfg: Config, record: dict[str, Any] | None) -> dict[str, Any] | None:
    """The estimate an `eval --dry-run` made, when `record` is that run: `eval`'s last record ended `done` and
    estimate.json says `"dry_run": true` with `written` between the record's `started` and `ended`. A dry run ends
    `done` like a real one, so this is how the screen tells them apart. An estimate written outside that window
    (an earlier dry run, or a later one the record doesn't cover) doesn't relabel the record."""
    if record is None or record.get("stage") != "eval" or record.get("status") != "done":
        return None
    try:
        estimate = json.loads(config.estimate_path(cfg).read_text(encoding="utf-8"))
        written = datetime.fromisoformat(estimate["written"])
        started = datetime.fromisoformat(record["started"])
        ended = datetime.fromisoformat(record["ended"])
    except (OSError, ValueError, KeyError, TypeError):
        return None
    if not isinstance(estimate, dict) or estimate.get("dry_run") is not True:
        return None
    return estimate if started <= written <= ended else None


# --------------------------------------------------------------------------------------
# `chunkeval status`, as a subprocess
# --------------------------------------------------------------------------------------

@dataclass(frozen=True)
class StatusResult:
    report: dict[str, Any] | None       # `chunkeval status --json`
    error: str | None                   # why there is none: its stderr
    taken: datetime = field(default_factory=datetime.now)


def fetch_status(config_file: Path, prefix: list[str] | None = None) -> StatusResult:
    """Run `chunkeval status --json --config <file>` and parse its output. Never `status.collect` in this process:
    it loads torch, about 7 s on the finished study."""
    argv = [*(prefix if prefix is not None else COMMAND), "status", "--json", "--config", str(config_file)]
    try:
        done = subprocess.run(argv, cwd=REPO_ROOT, capture_output=True, text=True, timeout=STATUS_TIMEOUT,
                              stdin=subprocess.DEVNULL)
    except (OSError, subprocess.TimeoutExpired) as e:
        return StatusResult(None, f"chunkeval status couldn't run: {type(e).__name__}: {e}")
    if done.returncode != 0:
        return StatusResult(None, done.stderr.strip() or f"chunkeval status exited with code {done.returncode}")
    try:
        report = json.loads(done.stdout)
    except ValueError:
        return StatusResult(None, "chunkeval status printed no JSON" + (f":\n{done.stderr.strip()}" if done.stderr.strip() else ""))
    if not isinstance(report, dict) or not isinstance(report.get("stages"), list):
        return StatusResult(None, "chunkeval status printed JSON of another shape")
    return StatusResult(report, None)


# --------------------------------------------------------------------------------------
# What the page is given
# --------------------------------------------------------------------------------------

@dataclass
class Services:
    """Everything the page reaches outside itself, so a test can replace it: the configs folder, the processes, the
    command prefix, the status subprocess, the launcher and where new experiments check for a data folder."""
    registry: Registry
    configs_dir: Path = CONFIGS_DIR
    default_config: Path | None = None                 # the `--config` of `chunkeval ui`
    prefix: list[str] | None = None                    # None: COMMAND
    status_fetcher: Callable[[Path], StatusResult] | None = None
    launcher: Callable[..., Launched] | None = None
    data_root: Path | None = None                      # None: <repo>/data

    def fetch_status(self, config_file: Path) -> StatusResult:
        return (self.status_fetcher or (lambda path: fetch_status(path, self.prefix)))(config_file)

    def start(self, cfg: Config, stage: str, argv: list[str], options: dict[str, Any] | None) -> Launched:
        return (self.launcher or launch)(cfg, stage, argv, options, self.registry)
