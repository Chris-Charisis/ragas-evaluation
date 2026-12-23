"""ui/runner.py — what the Run screen does, without Streamlit: the argv of each option, which options get a widget,
starting a stage in a process of its own (a real child, a small Python stand-in for the stage), Stop, the busy rule,
what log to show, an estimate told from a finished run, when an estimate is current and what a paid `eval` needs to
start (item 2.2), the lock on the stages that would write into the finished study's data, the refusal of another
config's command, the config of a new experiment and the status subprocess.

All offline, under tmp_path: the configs folder, runs and data are temp dirs (`ui_configs`), and nothing signals a
process but the stand-in child the test started itself.
"""
import fcntl
import json
import os
import signal
import subprocess
import sys
import time
from dataclasses import asdict
from datetime import datetime, timedelta
from pathlib import Path

import pytest
import yaml

from chunkeval import cli, status
from chunkeval.core import config, lock, progress
from chunkeval.core.lock import stage_lock
from chunkeval.core.schema import REPO_ROOT
from chunkeval.core.store import write_jsonl
from chunkeval.corpus.embedding import load_specs
from chunkeval.evaluation import retrieval
from chunkeval.qa.generation import EvidenceSpan, QAPair
from chunkeval.ui import reuse, runner
from chunkeval.ui.runner import Registry
from test_ui_reuse import Source

# What a stage does in these tests. `chunk` holds the lock until it gets Ctrl+C, `embed` runs without the lock
# and never ends by itself, the others print and end.
STAND_IN = '''
import os, sys, time
from chunkeval.core import config
from chunkeval.core.lock import stage_lock

stage = sys.argv[1]
cfg = config.load_config(sys.argv[sys.argv.index("--config") + 1])
print("argv", sys.argv[1:], flush=True)
print("session", os.getsid(0), "pid", os.getpid(), flush=True)
if stage == "chunk":
    with stage_lock(cfg, stage):
        print("holding the lock", flush=True)
        try:
            time.sleep(120)
        except KeyboardInterrupt:
            print("KeyboardInterrupt", flush=True)
            sys.exit(130)
elif stage == "embed":
    time.sleep(120)
print("done", flush=True)
'''


@pytest.fixture
def stand_in(tmp_path) -> list[str]:
    """The command prefix that replaces `python -m chunkeval.cli`."""
    script = tmp_path / "stage_stand_in.py"
    script.write_text(STAND_IN, encoding="utf-8")
    return [sys.executable, str(script)]


@pytest.fixture
def registry():
    """A registry whose processes are killed at the end, so no test leaves a child behind."""
    registry = Registry()
    yield registry
    for item in registry.alive():
        item.process.kill()
        item.process.wait()


def wait_until(condition, timeout=30.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if condition():
            return
        time.sleep(0.05)
    raise AssertionError("timed out")


def start(ui_configs, registry, prefix, stage, **options):
    cfg = ui_configs.load()
    path = ui_configs.configs_dir / "default.yaml"
    return cfg, runner.launch(cfg, stage, runner.build_argv(stage, path, options, prefix), options, registry)


# --------------------------------------------------------------------------------------
# argv and options
# --------------------------------------------------------------------------------------

@pytest.mark.parametrize("stage, options, expected", [
    ("parse", {}, []),
    ("parse", {"corpora": ["papers", "reports"], "limit": 3}, ["--corpus", "papers", "--corpus", "reports", "--limit", "3"]),
    ("parse", {"corpora": [], "limit": None}, []),
    ("embed", {"embedders": ["bge_m3", "qwen3_06b"]}, ["--embedder", "bge_m3", "--embedder", "qwen3_06b"]),
    ("index", {"recreate": True, "limit": 2}, ["--limit", "2", "--recreate"]),
    ("index", {"recreate": False}, []),
    ("eval", {"corpora": ["papers"], "dry_run": True}, ["--corpus", "papers", "--dry-run"]),
    ("eval", {"corpora": ["papers"], "pilot": 5, "dry_run": True}, ["--corpus", "papers", "--pilot", "5", "--dry-run"]),
    ("eval", {"pilot": 20}, ["--pilot", "20"]),
    ("eval", {"pilot": None, "dry_run": False}, []),
])
def test_build_argv(stage, options, expected):
    argv = runner.build_argv(stage, Path("/x/c.yaml"), options, ["python", "-m", "chunkeval.cli"])
    assert argv == ["python", "-m", "chunkeval.cli", stage, "--config", "/x/c.yaml", *expected]


def test_build_argv_default_prefix_and_rejects_an_option_the_stage_lacks():
    assert runner.build_argv("report", Path("c.yaml"))[:3] == [sys.executable, "-m", "chunkeval.cli"]
    with pytest.raises(ValueError, match="no option"):
        runner.build_argv("report", Path("c.yaml"), {"limit": 2})
    with pytest.raises(ValueError, match="no option"):
        runner.build_argv("parse", Path("c.yaml"), {"pilot": 2})            # only `eval` has --pilot


def test_built_argv_is_what_the_cli_parses():
    """The argv the screen builds is accepted by the CLI's own parser, for every option and stage."""
    options = {"corpora": ["papers"], "embedders": ["bge_m3"], "limit": 2, "recreate": True, "dry_run": True,
               "pilot": 3}
    for stage, spec in cli.STAGES.items():
        if stage in ("remove-corpus",):
            continue
        argv = runner.build_argv(stage, Path("c.yaml"), {o: options[o] for o in spec.options if o in options}, [])
        args = cli.build_parser().parse_args(argv)
        assert args.command == stage


def test_accepted_argv_adds_the_flag_to_the_refused_argv():
    record = {"argv": ["py", "-m", "chunkeval.cli", "parse", "--config", "c.yaml", "--limit", "2"]}
    assert runner.accepted_argv(record) == record["argv"] + ["--accept-config"]
    assert record["argv"][-1] == "2"                  # the record isn't changed


def test_accepted_argv_of_a_refused_eval_is_a_dry_run():
    """Accepting a change never starts a paid run: `--dry-run` is added when it is missing."""
    paid = {"argv": ["py", "eval", "--config", "c.yaml", "--corpus", "papers", "--pilot", "5"]}
    assert runner.accepted_argv(paid, "eval") == paid["argv"] + ["--dry-run", "--accept-config"]
    dry = {"argv": [*paid["argv"], "--dry-run"]}
    assert runner.accepted_argv(dry, "eval") == dry["argv"] + ["--accept-config"]          # not added twice
    assert runner.accepted_argv(paid, "parse") == paid["argv"] + ["--accept-config"]       # other stages unchanged
    assert "--dry-run" not in paid["argv"]


def test_every_option_has_a_widget_a_button_or_is_not_offered():
    """A new option in `cli.OPTIONS` must be decided for the screen: a widget, a button, or not offered."""
    places = [runner.WIDGET_OPTIONS, runner.BUTTON_OPTIONS, runner.NOT_OFFERED]
    assert sorted(o for place in places for o in place) == sorted(cli.OPTIONS)      # in exactly one place
    for stage in runner.stages_shown():
        for option in cli.STAGES[stage].options:
            assert option in runner.WIDGET_OPTIONS + runner.BUTTON_OPTIONS + runner.NOT_OFFERED, (stage, option)
    assert {"corpus", "yes"} == set(runner.NOT_OFFERED)
    assert "pilot" in runner.WIDGET_OPTIONS


def test_offered_options_are_the_stage_own():
    assert runner.offered_options("parse") == ["corpora", "limit"]
    assert runner.offered_options("embed") == ["corpora", "embedders"]
    assert runner.offered_options("eval") == ["corpora", "pilot"]     # `dry_run` is a button
    assert runner.offered_options("report") == []
    for stage in runner.stages_shown():
        assert set(runner.offered_options(stage)) <= set(cli.STAGES[stage].options)


def test_the_rows_are_the_stages_status_checks():
    assert runner.stages_shown() == list(status.CHECKS)
    assert "export-ragas" not in runner.stages_shown() and "remove-corpus" not in runner.stages_shown()


def test_option_help_is_the_clis():
    assert "delete what this stage built before" in runner.option_help("recreate")
    assert "a later full run reuses what the pilot paid for" in runner.option_help("pilot")


# --------------------------------------------------------------------------------------
# Launch, with a real child
# --------------------------------------------------------------------------------------

def test_launch_runs_in_a_session_of_its_own_and_writes_the_console_and_the_record(ui_configs, registry, stand_in):
    ui_configs.write()
    cfg, launched = start(ui_configs, registry, stand_in, "audit", corpora=["papers"])
    assert launched.process.wait(timeout=30) == 0
    console = runner.console_path(cfg, "audit").read_text(encoding="utf-8")
    assert "done" in console and "--corpus" in console              # stdout of the child, in the file
    session, pid = [int(x) for x in next(l for l in console.splitlines() if l.startswith("session")).split()[1::2]]
    assert session == pid == launched.pid                           # its own session: it is the leader
    assert session != os.getsid(0)                                  # not ours: closing the UI doesn't stop it
    record = runner.read_launch(cfg, "audit")
    assert record["pid"] == launched.pid and record["stage"] == "audit" and record["run_id"] == cfg.run_id
    assert record["argv"] == launched.argv and record["options"] == {"corpora": ["papers"]}
    assert datetime.fromisoformat(record["started"])
    assert runner.launch_path(cfg, "audit").parent == cfg.paths.runs_dir / cfg.run_id / "ui"


def test_launch_replaces_the_console_file_and_stderr_goes_there_too(ui_configs, registry, tmp_path):
    ui_configs.write()
    cfg = ui_configs.load()
    runner.ui_dir(cfg).mkdir(parents=True)
    runner.console_path(cfg, "audit").write_text("an earlier launch\n", encoding="utf-8")
    script = tmp_path / "noisy.py"
    script.write_text("import sys\nprint('out')\nprint('err', file=sys.stderr)\n", encoding="utf-8")
    launched = runner.launch(cfg, "audit", [sys.executable, str(script)], {}, registry)
    launched.process.wait(timeout=30)
    text = runner.console_path(cfg, "audit").read_text(encoding="utf-8")
    assert "earlier" not in text and "out" in text and "err" in text


def test_launch_is_refused_for_a_read_only_run_and_writes_nothing(ui_configs, registry, stand_in):
    ui_configs.write(run_id=runner.READ_ONLY_RUNS[0])
    cfg = ui_configs.load()
    with pytest.raises(runner.ReadOnlyRun):
        runner.launch(cfg, "audit", runner.build_argv("audit", Path("c.yaml"), None, stand_in), {}, registry)
    assert not (cfg.paths.runs_dir / cfg.run_id).exists()
    assert registry.alive() == []


# --------------------------------------------------------------------------------------
# Stop, with a real child
# --------------------------------------------------------------------------------------

def test_stop_sends_sigint_that_ends_the_stage_as_ctrl_c(ui_configs, registry, stand_in):
    ui_configs.write()
    cfg, launched = start(ui_configs, registry, stand_in, "chunk")
    wait_until(lambda: (lock.probe(cfg)[1] or {}).get("pid") == launched.pid)       # the child holds the lock
    result = runner.stop(cfg, launched.pid, registry)
    assert result.sent
    assert runner.activity(cfg, registry).stopping or launched.process.poll() is not None
    assert launched.process.wait(timeout=30) == 130                  # KeyboardInterrupt in the stage
    assert "KeyboardInterrupt" in runner.console_path(cfg, "chunk").read_text(encoding="utf-8")
    assert lock.probe(cfg) == (False, None)
    assert registry.alive() == [] and registry.waiting_for() == {}


class Kills:
    """Replaces `os.kill` in runner, so a test of a refusal can't signal anything."""

    def __init__(self):
        self.calls = []

    def __call__(self, pid, sig):
        self.calls.append((pid, sig))


@pytest.fixture
def kills(monkeypatch):
    kills = Kills()
    monkeypatch.setattr(runner.os, "kill", kills)
    return kills


def test_stop_signals_only_the_pid_that_holds_the_lock_for_this_run(ui_configs, kills):
    ui_configs.write()
    cfg = ui_configs.load()
    with stage_lock(cfg, "answer"):
        result = runner.stop(cfg, os.getpid(), Registry())
    assert result.sent and kills.calls == [(os.getpid(), signal.SIGINT)]


def test_stop_refuses_when_the_lock_is_free(ui_configs, kills):
    ui_configs.write()
    cfg = ui_configs.load()
    assert not runner.stop(cfg, os.getpid(), Registry()).sent
    with stage_lock(cfg, "answer"):
        pass
    assert not runner.stop(cfg, os.getpid(), Registry()).sent        # the details a stage left are no lock
    assert kills.calls == []


def test_stop_refuses_when_another_pid_holds_the_lock(ui_configs, kills):
    ui_configs.write()
    cfg = ui_configs.load()
    with stage_lock(cfg, "answer"):
        result = runner.stop(cfg, os.getpid() + 1, Registry())
    assert not result.sent and "doesn't hold the lock" in result.message
    assert kills.calls == []


def test_stop_refuses_a_stage_of_another_run(ui_configs, kills):
    ui_configs.write(run_id="exp-a")
    ui_configs.write("other", run_id="exp-b")
    mine, other = ui_configs.load(), ui_configs.load("other")
    with stage_lock(other, "answer"):                                # same runs folder, so the same lock
        result = runner.stop(mine, os.getpid(), Registry())
    assert not result.sent and "run exp-b" in result.message
    assert kills.calls == []


def test_stop_refuses_when_the_locks_details_cant_be_read(ui_configs, kills):
    ui_configs.write()
    cfg = ui_configs.load()
    cfg.paths.runs_dir.mkdir(parents=True)
    fd = os.open(cfg.paths.runs_dir / lock.LOCK_NAME, os.O_RDWR | os.O_CREAT)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)                               # held, with an empty file
        result = runner.stop(cfg, os.getpid(), Registry())
    finally:
        os.close(fd)
    assert not result.sent and "can't be read" in result.message
    assert kills.calls == []


def test_stop_does_not_mark_a_process_that_ended_already(ui_configs, monkeypatch):
    ui_configs.write()
    cfg = ui_configs.load()
    registry = Registry()

    def gone(pid, sig):
        raise ProcessLookupError

    monkeypatch.setattr(runner.os, "kill", gone)
    with stage_lock(cfg, "answer"):
        assert not runner.stop(cfg, os.getpid(), registry).sent
    assert not registry.stopping(os.getpid())


# --------------------------------------------------------------------------------------
# The busy rule
# --------------------------------------------------------------------------------------

def test_buttons_are_on_when_nothing_runs(ui_configs):
    ui_configs.write()
    act = runner.activity(ui_configs.load(), Registry())
    assert act.reason is None and not act.held and not act.stopping


def test_buttons_are_off_while_the_lock_is_held_by_anyone(ui_configs):
    ui_configs.write(run_id="exp-a")
    ui_configs.write("other", run_id="exp-b")
    cfg = ui_configs.load()
    with stage_lock(ui_configs.load("other"), "answer"):
        act = runner.activity(cfg, Registry())
    assert act.held and act.holder["run_id"] == "exp-b"
    assert act.reason == "stage answer of run exp-b is running"


def test_buttons_are_off_while_the_locks_details_cant_be_read(ui_configs):
    ui_configs.write()
    cfg = ui_configs.load()
    cfg.paths.runs_dir.mkdir(parents=True)
    fd = os.open(cfg.paths.runs_dir / lock.LOCK_NAME, os.O_RDWR | os.O_CREAT)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        act = runner.activity(cfg, Registry())
    finally:
        os.close(fd)
    assert act.held and act.holder is None and "can't be read" in act.reason


def test_buttons_stay_off_after_the_lock_is_free_while_the_process_lives(ui_configs, registry, stand_in):
    """The decision of item 2.1: wait for the process to exit, not only for the lock."""
    ui_configs.write()
    cfg, launched = start(ui_configs, registry, stand_in, "embed")   # never takes the lock, never ends by itself
    assert lock.probe(cfg) == (False, None)
    act = runner.activity(cfg, registry)
    assert act.reason == "stage embed of run exp-a is running (started here, the process hasn't exited yet)"
    registry.mark_stopping(launched.pid)
    assert runner.activity(cfg, registry).reason == "stopping: waiting for the process to exit"
    assert runner.activity(cfg, registry).stopping
    launched.process.kill()
    launched.process.wait(timeout=30)
    after = runner.activity(cfg, registry)
    assert after.reason is None and not after.stopping              # on again once it has exited
    assert registry.alive() == [] and registry.waiting_for() == {}


def test_a_stopping_stage_that_has_emptied_the_lock_but_not_released_it_is_still_stopping(ui_configs):
    """`stage_lock` empties the file just before it lets go of the lock: a look in between finds a holder without
    details, which must not read as another stage."""
    ui_configs.write()
    cfg = ui_configs.load()
    cfg.paths.runs_dir.mkdir(parents=True)
    registry = Registry()
    registry.mark_stopping(os.getpid(), "answer", "exp-a")          # asked to stop, and not gone yet (us)
    fd = os.open(cfg.paths.runs_dir / lock.LOCK_NAME, os.O_RDWR | os.O_CREAT)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        act = runner.activity(cfg, registry)
    finally:
        os.close(fd)
    assert (act.held, act.holder, act.stopping, act.stage, act.run_id) == (True, None, True, "answer", "exp-a")
    assert act.reason == "stopping: waiting for the process to exit"


def test_a_stage_stopped_from_here_but_started_elsewhere_is_waited_for_by_its_pid(ui_configs, tmp_path):
    ui_configs.write()
    cfg = ui_configs.load()
    other = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"], start_new_session=True)
    registry = Registry()
    try:
        registry.mark_stopping(other.pid)                           # not a child of the registry, no lock
        assert runner.activity(cfg, registry).reason == "stopping: waiting for the process to exit"
        other.kill()
        other.wait(timeout=30)
        assert runner.activity(cfg, registry).reason is None
    finally:
        other.kill()
        other.wait()


def test_a_second_launch_is_refused_while_the_first_lives_and_leaves_its_files_alone(ui_configs, registry, stand_in):
    ui_configs.write()
    cfg, first = start(ui_configs, registry, stand_in, "embed")
    wait_until(lambda: "argv" in runner.console_path(cfg, "embed").read_text(encoding="utf-8"))
    console = runner.console_path(cfg, "embed").read_text(encoding="utf-8")
    record = runner.launch_path(cfg, "embed").read_text(encoding="utf-8")
    with pytest.raises(runner.StageBusy, match="stage embed of run exp-a is running"):
        runner.launch(cfg, "embed", first.argv, {}, registry)
    assert runner.console_path(cfg, "embed").read_text(encoding="utf-8") == console      # not emptied
    assert runner.launch_path(cfg, "embed").read_text(encoding="utf-8") == record        # still the first's pid
    assert runner.read_launch(cfg, "embed")["pid"] == first.pid and len(registry.alive()) == 1


def test_a_launch_is_refused_while_the_lock_is_held_and_writes_nothing(ui_configs, registry, stand_in):
    ui_configs.write()
    cfg = ui_configs.load()
    with stage_lock(cfg, "answer"):
        with pytest.raises(runner.StageBusy, match="stage answer of run exp-a is running"):
            runner.launch(cfg, "parse", runner.build_argv("parse", Path("c.yaml"), {}, stand_in), {}, registry)
    assert not runner.ui_dir(cfg).exists() and registry.alive() == []


def test_two_sessions_cannot_both_pass_the_busy_check(ui_configs, registry, stand_in, monkeypatch):
    """Two threads launch the same stage at once. Popen is slowed down, so without the lock around check and start
    both would pass the check before either process is in the registry."""
    import threading
    ui_configs.write()
    cfg = ui_configs.load()
    real_popen = subprocess.Popen

    def slow_popen(*args, **kwargs):
        time.sleep(0.4)
        return real_popen(*args, **kwargs)

    monkeypatch.setattr(runner.subprocess, "Popen", slow_popen)
    argv = runner.build_argv("embed", ui_configs.configs_dir / "default.yaml", {}, stand_in)
    barrier, outcomes = threading.Barrier(2), []

    def session():
        barrier.wait()
        try:
            outcomes.append(runner.launch(cfg, "embed", argv, {}, registry))
        except runner.StageBusy as e:
            outcomes.append(e)

    threads = [threading.Thread(target=session) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(30)
    assert sorted(type(o).__name__ for o in outcomes) == ["Launched", "StageBusy"]
    assert len(registry.alive()) == 1 and runner.read_launch(cfg, "embed")["pid"] == registry.alive()[0].pid


def test_a_launch_record_that_cannot_be_written_still_leaves_the_process_in_the_registry(ui_configs, registry,
                                                                                         stand_in, monkeypatch):
    ui_configs.write()

    def full_disk(path, record):
        raise OSError("no space left")

    monkeypatch.setattr(runner, "write_json", full_disk)
    cfg, launched = start(ui_configs, registry, stand_in, "embed")
    assert launched.record_error == "OSError: no space left"
    assert registry.alive() == [launched]                           # so the busy rule still waits for its process
    assert runner.activity(cfg, registry).reason is not None
    assert runner.read_launch(cfg, "embed") is None


ENV_PROBE = '''
import os, sys, time
print("cwd", os.getcwd())
print("stdin", os.path.realpath("/proc/self/fd/0"))
print("unbuffered", os.environ.get("PYTHONUNBUFFERED"))
print("marker", os.environ.get("CHUNKEVAL_TEST_MARKER"))
print("early output, never flushed by the child")          # block-buffered into a file without PYTHONUNBUFFERED
time.sleep(120)
'''


def test_the_child_gets_the_repo_as_cwd_no_stdin_unbuffered_output_and_our_environment(ui_configs, registry, tmp_path,
                                                                                       monkeypatch):
    ui_configs.write()
    cfg = ui_configs.load()
    monkeypatch.setenv("CHUNKEVAL_TEST_MARKER", "kept")
    monkeypatch.delenv("PYTHONUNBUFFERED", raising=False)           # set in some images: the launch must set it itself
    script = tmp_path / "env_probe.py"
    script.write_text(ENV_PROBE, encoding="utf-8")
    monkeypatch.chdir(tmp_path)                                    # not the repo root, so only cwd= can put it there
    saved, (reader, writer) = os.dup(0), os.pipe()
    os.dup2(reader, 0)                                             # our stdin is a pipe, so only stdin= can replace it
    try:
        launched = runner.launch(cfg, "embed", [sys.executable, str(script)], {}, registry)
    finally:
        os.dup2(saved, 0)
        for fd in (saved, reader, writer):
            os.close(fd)
    # The output is there while the child still lives: only an unbuffered child writes it to the file by then.
    wait_until(lambda: "early output" in runner.console_path(cfg, "embed").read_text(encoding="utf-8"), timeout=15)
    assert launched.process.poll() is None
    lines = dict(l.split(" ", 1) for l in runner.console_path(cfg, "embed").read_text(encoding="utf-8").splitlines()[:4])
    assert lines["cwd"] == str(REPO_ROOT)
    assert lines["stdin"] == os.devnull
    assert lines["unbuffered"] == "1" and lines["marker"] == "kept"


def test_a_terminal_stage_stopped_from_here_keeps_its_stage_and_run_until_its_process_exits(ui_configs, kills):
    """The registry has no entry for it: the stage and run come from the lock's details at the time of the stop."""
    ui_configs.write()
    cfg = ui_configs.load()
    registry = Registry()
    with stage_lock(cfg, "answer"):
        assert runner.stop(cfg, os.getpid(), registry).sent
    act = runner.activity(cfg, registry)                            # the lock is free, the process (us) is not gone
    assert (act.held, act.stopping, act.stage, act.run_id) == (False, True, "answer", "exp-a")
    assert act.reason == "stopping: waiting for the process to exit"


# --------------------------------------------------------------------------------------
# What a row shows
# --------------------------------------------------------------------------------------

def write_record(cfg, stage, **fields):
    record = {"stage": stage, "run_id": cfg.run_id, "pid": 1234, "status": "done", "started": "2026-12-19T10:00:00",
              "updated": "2026-12-19T10:00:05", "ended": "2026-12-19T10:00:05", "log": "", "step": None, "done": 0,
              "skipped": 0, "total": 0, "step_started": None, "error": None, **fields}
    path = progress.stage_file(cfg, stage)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record), encoding="utf-8")
    return record


def test_console_is_shown_when_the_process_ended_without_a_record_of_its_own(ui_configs, tmp_path):
    ui_configs.write()
    cfg = ui_configs.load()
    own_log = tmp_path / "own.log"
    own_log.write_text("the stage's log\n", encoding="utf-8")
    runner.ui_dir(cfg).mkdir(parents=True)
    runner.console_path(cfg, "parse").write_text("can't start stage parse: another stage is running\n", encoding="utf-8")
    launched = {"pid": 500, "argv": ["x"], "started": "2026-12-19T10:00:00"}
    older = write_record(cfg, "parse", pid=499, log=str(own_log), started="2026-12-19T09:00:00")
    assert runner.log_to_show(cfg, "parse", older, launched) == ("console", runner.console_path(cfg, "parse"))
    assert runner.log_to_show(cfg, "parse", None, launched) == ("console", runner.console_path(cfg, "parse"))
    own = write_record(cfg, "parse", pid=500, log=str(own_log))
    assert runner.log_to_show(cfg, "parse", own, launched) == ("log", own_log)
    assert runner.log_to_show(cfg, "parse", own, None) == ("log", own_log)     # started in a terminal
    assert runner.log_to_show(cfg, "parse", None, None) is None


def test_a_run_started_in_a_terminal_after_a_launch_from_here_shows_its_own_log(ui_configs, tmp_path):
    """The launch ended without a record, and a terminal run came later: its record (another pid, started after the
    launch) is the stage's now, and so is every later one. The old console file is not."""
    ui_configs.write()
    cfg = ui_configs.load()
    own_log = tmp_path / "terminal.log"
    own_log.write_text("run in a terminal\n", encoding="utf-8")
    runner.ui_dir(cfg).mkdir(parents=True)
    runner.console_path(cfg, "parse").write_text("the old refusal\n", encoding="utf-8")
    launched = {"pid": 500, "argv": ["x"], "started": "2026-12-19T10:00:00"}
    for pid, started in ((600, "2026-12-19T10:05:00"), (601, "2026-12-19T11:00:00")):
        record = write_record(cfg, "parse", pid=pid, log=str(own_log), started=started)
        assert runner.log_to_show(cfg, "parse", record, launched) == ("log", own_log)


def test_the_registry_is_a_module_global_so_clearing_streamlits_cache_cannot_empty_it():
    import streamlit as st
    from chunkeval.ui import run_page
    registry = run_page.default_services().registry
    assert registry is runner.REGISTRY
    registry.mark_stopping(2 ** 22 + 7)
    try:
        st.cache_resource.clear()
        assert run_page.default_services().registry is registry
        assert registry.stopping(2 ** 22 + 7)
    finally:
        registry._stopping.clear()


def test_tail_gives_the_last_lines(tmp_path):
    path = tmp_path / "x.log"
    path.write_text("\n".join(f"line {i}" for i in range(500)) + "\n", encoding="utf-8")
    lines = runner.tail(path, 3).splitlines()
    assert lines == ["line 497", "line 498", "line 499"]
    assert "can't read" in runner.tail(tmp_path / "missing.log")


def write_estimate(cfg, written, dry_run=True):
    path = config.estimate_path(cfg)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"written": written, "run_id": cfg.run_id, "dry_run": dry_run, "cost_usd": 9.14,
                                "calls": 1000, "max_cost_usd": 20.0, "over_cap": False}), encoding="utf-8")


def test_a_done_record_with_a_dry_run_estimate_inside_its_window_is_an_estimate(ui_configs):
    ui_configs.write()
    cfg = ui_configs.load()
    record = write_record(cfg, "eval", started="2026-12-19T10:00:00", ended="2026-12-19T10:00:30")
    write_estimate(cfg, "2026-12-19T10:00:20")
    assert runner.dry_run_estimate(cfg, record)["cost_usd"] == 9.14
    for edge in ("2026-12-19T10:00:00", "2026-12-19T10:00:30"):      # to the second, so the edges count
        write_estimate(cfg, edge)
        assert runner.dry_run_estimate(cfg, record) is not None


def test_a_real_runs_done_record_stays_done(ui_configs):
    ui_configs.write()
    cfg = ui_configs.load()
    record = write_record(cfg, "eval", started="2026-12-19T10:00:00", ended="2026-12-19T10:30:00")
    write_estimate(cfg, "2026-12-19T10:00:20", dry_run=False)        # a real run writes it too
    assert runner.dry_run_estimate(cfg, record) is None


def test_an_estimate_outside_the_records_window_does_not_relabel_it(ui_configs):
    ui_configs.write()
    cfg = ui_configs.load()
    record = write_record(cfg, "eval", started="2026-12-19T10:00:00", ended="2026-12-19T10:30:00")
    write_estimate(cfg, "2026-12-19T09:59:59")                       # an earlier dry run
    assert runner.dry_run_estimate(cfg, record) is None
    write_estimate(cfg, "2026-12-19T10:30:01")                       # a later one
    assert runner.dry_run_estimate(cfg, record) is None


def test_only_a_done_eval_record_can_be_an_estimate(ui_configs):
    ui_configs.write()
    cfg = ui_configs.load()
    write_estimate(cfg, "2026-12-19T10:00:20")
    assert runner.dry_run_estimate(cfg, None) is None
    assert runner.dry_run_estimate(cfg, write_record(cfg, "eval", status="failed")) is None
    assert runner.dry_run_estimate(cfg, write_record(cfg, "answer", ended="2026-12-19T10:00:30")) is None
    config.estimate_path(cfg).write_text("not json", encoding="utf-8")
    assert runner.dry_run_estimate(cfg, write_record(cfg, "eval", ended="2026-12-19T10:00:30")) is None


def test_the_estimate_path_is_one_for_ui_and_stage():
    from chunkeval.evaluation import ragas_eval
    assert ragas_eval.estimate_path is config.estimate_path


def test_the_price_rule_is_one_for_ui_and_stage(ui_configs):
    from chunkeval.evaluation import ragas_eval
    from chunkeval.core.schema import Price
    assert ragas_eval.judge_price is config.judge_price
    ui_configs.write()
    cfg = ui_configs.load()
    assert config.judge_price(cfg) == cfg.ragas.prices[cfg.llm.judge.model] and isinstance(config.judge_price(cfg), Price)
    cfg.llm.judge.provider = "ollama"                                # not on OpenAI: no price, whatever the model's name
    assert config.judge_price(cfg) is None


def test_the_runner_never_imports_ragas():
    """The price rule and the estimate's path live in core/config.py for this: ragas is slow to import."""
    code = ("import sys; import chunkeval.ui.runner; "
            "bad = [m for m in sys.modules if m.split('.')[0] == 'ragas' or m == 'chunkeval.evaluation.ragas_eval']; "
            "assert not bad, bad")
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=REPO_ROOT)
    assert done.returncode == 0, done.stderr


# --------------------------------------------------------------------------------------
# The paid run: when an estimate is current, and what `launch` demands of a real `eval`
# --------------------------------------------------------------------------------------

STARTED, WRITTEN, ENDED = "2026-12-19T10:00:00", "2026-12-19T10:00:20", "2026-12-19T10:00:30"


def estimate_fields(cfg, **fields):
    """estimate.json as `ragas_eval.run` writes it, for the config's judge, price and cap."""
    price = config.judge_price(cfg)
    return {"written": WRITTEN, "run_id": cfg.run_id, "dry_run": True, "corpora": ["papers"], "pilot": None,
            "rows": 100, "judge": cfg.llm.judge.model, "price_per_mtok": price.model_dump() if price else None,
            "max_cost_usd": cfg.ragas.max_cost_usd, "over_cap": False, "cached_calls": 5, "calls": 1000,
            "input_tokens": 1, "output_tokens": 1, "cost_usd": 9.1432, **fields}


def make_current(ui_configs, prefix, pid=1234, **estimate):
    """A dry run of `eval` that was started from the screen and is current: its done record, its estimate.json and its
    launch record (the argv the screen built, with `prefix` as the command). Returns (cfg, the dry run's argv)."""
    ui_configs.write()
    cfg = ui_configs.load()
    argv = runner.build_argv("eval", ui_configs.configs_dir / "default.yaml",
                             {"corpora": ["papers"], "pilot": 5, "dry_run": True}, prefix)
    write_record(cfg, "eval", pid=pid, started=STARTED, ended=ENDED)
    path = config.estimate_path(cfg)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(estimate_fields(cfg, **estimate)), encoding="utf-8")
    runner.ui_dir(cfg).mkdir(parents=True, exist_ok=True)
    runner.launch_path(cfg, "eval").write_text(json.dumps({
        "stage": "eval", "run_id": cfg.run_id, "argv": argv, "pid": pid, "started": STARTED,
        "options": {"corpora": ["papers"], "pilot": 5, "dry_run": True}}), encoding="utf-8")
    return cfg, argv


def test_an_estimate_is_current_when_everything_holds(ui_configs, stand_in):
    cfg, argv = make_current(ui_configs, stand_in)
    check = runner.current_estimate(cfg)
    assert check.current and check.reason is None
    assert check.estimate["written"] == WRITTEN and check.estimate["calls"] == 1000
    assert check.argv == [*stand_in, "eval", "--config", str(ui_configs.configs_dir / "default.yaml"),
                          "--corpus", "papers", "--pilot", "5", "--confirmed-usd", "9.1432"]    # what the button shows
    assert check.options == {"corpora": ["papers"], "pilot": 5, "confirmed_usd": 9.1432}   # the dry run's, without dry_run
    assert argv[-1] == "--dry-run"                                        # the launch record's own argv isn't changed


def test_a_stage_that_started_before_the_dry_run_ended_does_not_count(ui_configs, stand_in):
    cfg, _ = make_current(ui_configs, stand_in)
    write_record(cfg, "answer", started="2026-12-19T10:00:29", ended="2026-12-19T10:00:29")     # before ended
    write_record(cfg, "eval", pid=1234, started=STARTED, ended=ENDED)                          # eval's own: skipped
    other = ui_configs.runs_dir / "other-run" / "stages"
    other.mkdir(parents=True)
    (other / "parse.json").write_text(json.dumps({"started": "2026-12-19T09:00:00"}), encoding="utf-8")
    assert runner.current_estimate(cfg).current


def test_a_dry_run_that_took_under_a_second_is_not_made_stale_by_its_own_record(ui_configs, stand_in):
    """started == ended to the second: only the skipping of eval's own record keeps it from counting."""
    cfg, _ = make_current(ui_configs, stand_in, written=STARTED)
    write_record(cfg, "eval", pid=1234, started=STARTED, ended=STARTED)
    assert runner.current_estimate(cfg).current


def not_current(cfg, text, again=True):
    """`again`: an estimate exists but can't be run from, so the reason says to estimate again; without one (none yet,
    or the last run was a real one) it must not nudge toward another estimate."""
    check = runner.current_estimate(cfg)
    assert not check.current and check.argv is None and check.estimate is None
    assert text in check.reason, check.reason
    assert ("estimate the cost again" in check.reason) is again, check.reason


def test_no_eval_record_is_not_current(ui_configs, stand_in):
    cfg, _ = make_current(ui_configs, stand_in)
    progress.stage_file(cfg, "eval").unlink()
    not_current(cfg, "there is no estimate yet", again=False)


@pytest.mark.parametrize("status", ["failed", "stopped", "refused", "running"])
def test_a_record_that_is_not_done_is_not_current(ui_configs, stand_in, status):
    cfg, _ = make_current(ui_configs, stand_in)
    write_record(cfg, "eval", pid=1234, status=status, started=STARTED, ended=ENDED if status != "running" else None)
    # "running" without the lock reads as stopped
    not_current(cfg, f"eval's last run {'stopped' if status == 'running' else status}; estimate the cost before running "
                     "eval again", again=False)


def test_a_real_run_or_an_estimate_that_is_not_the_records_is_not_current(ui_configs, stand_in):
    cfg, _ = make_current(ui_configs, stand_in, dry_run=False)             # a real run writes estimate.json too
    not_current(cfg, "eval's last run was a real run, so there is no estimate to run from; estimating is only "
                     "needed to run eval again", again=False)
    cfg, _ = make_current(ui_configs, stand_in, written="2026-12-19T10:30:00")      # a later dry run's, outside the window
    not_current(cfg, "the estimate on disk isn't that of eval's last run")


def test_a_dry_run_whose_estimate_is_gone_is_not_called_a_real_run(ui_configs, stand_in):
    """The files say "real run" only when estimate.json is readable and says `"dry_run": false`. After a done dry run
    whose estimate.json is missing or can't be read, the reason says that, and to estimate again."""
    cfg, _ = make_current(ui_configs, stand_in)
    path = config.estimate_path(cfg)
    path.unlink()
    not_current(cfg, "eval's last run is done, but its estimate.json is missing")
    assert "real run" not in runner.current_estimate(cfg).reason
    good = json.dumps(estimate_fields(cfg))
    no_written = {k: v for k, v in estimate_fields(cfg).items() if k != "written"}
    for body in ("not json", "", "[1, 2]", "{}", '{"dry_run": "yes"}', json.dumps(no_written),
                 json.dumps({**estimate_fields(cfg), "written": "yesterday"})):
        path.write_text(body, encoding="utf-8")
        not_current(cfg, "eval's last run is done, but its estimate.json is unreadable (it can't be read in full)")
        assert "real run" not in runner.current_estimate(cfg).reason
    path.write_text(good, encoding="utf-8")
    assert runner.current_estimate(cfg).current                                       # nothing else was changed
    path.write_text(json.dumps({k: v for k, v in estimate_fields(cfg, dry_run=False).items() if k != "written"}),
                    encoding="utf-8")                                                  # a real run, readable
    not_current(cfg, "was a real run", again=False)


def test_an_estimate_made_in_a_terminal_is_not_current(ui_configs, stand_in):
    cfg, _ = make_current(ui_configs, stand_in)
    runner.launch_path(cfg, "eval").unlink()
    not_current(cfg, "wasn't started from this screen (no launch record)")


def test_a_launch_record_of_another_process_is_not_current(ui_configs, stand_in):
    cfg, _ = make_current(ui_configs, stand_in)
    record = json.loads(runner.launch_path(cfg, "eval").read_text(encoding="utf-8"))
    runner.launch_path(cfg, "eval").write_text(json.dumps({**record, "pid": 999}), encoding="utf-8")
    not_current(cfg, "the launch record is another run's")


def test_a_launch_record_without_dry_run_is_not_current(ui_configs, stand_in):
    cfg, argv = make_current(ui_configs, stand_in)
    record = json.loads(runner.launch_path(cfg, "eval").read_text(encoding="utf-8"))
    paid = [a for a in argv if a != "--dry-run"]
    runner.launch_path(cfg, "eval").write_text(json.dumps({**record, "argv": paid}), encoding="utf-8")
    not_current(cfg, "isn't a dry run's")


@pytest.mark.parametrize("run, stage, started", [
    ("exp-a", "answer", "2026-12-19T10:05:00"),            # this run, a stage ran after the dry run
    ("exp-a", "report", "2026-12-19T10:00:30"),            # the same second the dry run ended
    ("other-run", "parse", "2026-12-19T11:00:00"),         # another run in the same runs folder
    ("other-run", "eval", "2026-12-19T10:00:31"),          # another run's eval
])
def test_a_stage_that_started_since_the_dry_run_ended_makes_it_stale(ui_configs, stand_in, run, stage, started):
    cfg, _ = make_current(ui_configs, stand_in)
    folder = ui_configs.runs_dir / run / "stages"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{stage}.json").write_text(json.dumps({"stage": stage, "status": "refused", "started": started}),
                                          encoding="utf-8")                  # a refused stage counts too
    not_current(cfg, f"a stage ran since the estimate ({run}/{stage}")


@pytest.mark.parametrize("body", ["not json", "[1, 2]", "{}", '{"started": "yesterday"}', '{"started": null}', ""])
def test_a_record_that_cannot_be_read_counts_as_cant_tell(ui_configs, stand_in, body):
    cfg, _ = make_current(ui_configs, stand_in)
    folder = ui_configs.runs_dir / "other-run" / "stages"
    folder.mkdir(parents=True)
    (folder / "chunk.json").write_text(body, encoding="utf-8")
    not_current(cfg, "the record of other-run/chunk can't be read")


def test_a_changed_judge_price_or_cap_is_not_current(ui_configs, stand_in):
    """`ragas.prices` and `ragas.max_cost_usd` are unguarded, so the run guard wouldn't refuse the paid run."""
    from chunkeval.core.schema import Price
    cfg, _ = make_current(ui_configs, stand_in)
    cfg.llm.judge.model = "gpt-4.1-mini-2025-04-14"                       # another model, which has a price too
    not_current(cfg, "the judge changed")
    cfg = ui_configs.load()
    cfg.ragas.prices[cfg.llm.judge.model] = Price(input=1.0, output=2.0)
    not_current(cfg, "the judge's price (ragas.prices) changed")
    cfg = ui_configs.load()
    cfg.ragas.max_cost_usd = cfg.ragas.max_cost_usd + 1
    not_current(cfg, "the cost cap changed")
    cfg = ui_configs.load()
    cfg.llm.judge.provider = "ollama"                                     # no price now, the estimate had one
    not_current(cfg, "the judge's price")
    assert runner.current_estimate(ui_configs.load()).current              # nothing changed in the files


def test_an_estimate_without_a_price_matches_a_judge_not_on_openai(ui_configs, stand_in):
    cfg, _ = make_current(ui_configs, stand_in)
    estimate = json.loads(config.estimate_path(cfg).read_text(encoding="utf-8"))
    cfg.llm.judge.provider = "ollama"
    config.estimate_path(cfg).write_text(json.dumps({**estimate, "price_per_mtok": None, "cost_usd": 0}), encoding="utf-8")
    assert runner.current_estimate(cfg).current


@pytest.mark.parametrize("drop", ["judge", "price_per_mtok", "max_cost_usd", "calls", "cost_usd", "over_cap", "corpora",
                                  "rows"])
def test_an_estimate_missing_a_field_is_not_current(ui_configs, stand_in, drop):
    cfg, _ = make_current(ui_configs, stand_in)
    estimate = json.loads(config.estimate_path(cfg).read_text(encoding="utf-8"))
    del estimate[drop]
    config.estimate_path(cfg).write_text(json.dumps(estimate), encoding="utf-8")
    not_current(cfg, "estimate.json can't be read in full")


@pytest.mark.parametrize("started", ["2026-12-19T11:00:00+00:00", "2026-12-19T11:00:00Z", "2026-12-19T09:00:00-02:00"])
def test_a_record_with_a_time_zone_counts_as_cant_tell_and_breaks_nothing(ui_configs, stand_in, registry, started):
    """A time with an offset can't be compared with the dry run's: it is "can't tell", not a crash of the page or of
    `launch`."""
    cfg, _ = make_current(ui_configs, stand_in)
    folder = ui_configs.runs_dir / "other-run" / "stages"
    folder.mkdir(parents=True)
    (folder / "chunk.json").write_text(json.dumps({"started": started}), encoding="utf-8")
    not_current(cfg, "the record of other-run/chunk can't be read")
    with pytest.raises(runner.EvalNotConfirmed, match="can't be read"):
        runner.launch(cfg, "eval", [*stand_in, "eval"], {}, registry, estimate_written=WRITTEN)


@pytest.mark.parametrize("record_times, written", [
    ({"started": "2026-12-19T10:00:00+00:00", "ended": "2026-12-19T10:00:30+00:00"}, "2026-12-19T10:00:20"),
    ({"started": "2026-12-19T10:00:00", "ended": "2026-12-19T10:00:30"}, "2026-12-19T10:00:20+00:00"),
    ({"started": "2026-12-19T10:00:00", "ended": "2026-12-19T10:00:30+01:00"}, "2026-12-19T10:00:20"),
])
def test_an_estimate_and_a_record_that_cant_be_compared_are_not_an_estimate(ui_configs, record_times, written):
    ui_configs.write()
    cfg = ui_configs.load()
    record = write_record(cfg, "eval", **record_times)
    write_estimate(cfg, written)
    assert runner.dry_run_estimate(cfg, record) is None                 # no TypeError


def test_zero_calls_mean_a_complete_table_only_for_the_whole_table(ui_configs, stand_in):
    """A pilot covers its questions only, `--corpus` its corpora only (the others come from the cache and are left out
    of the table when a call is missing), and 0 rows covers nothing."""
    cfg, argv = make_current(ui_configs, stand_in, calls=0, cost_usd=0.0, pilot=None)
    record = json.loads(runner.launch_path(cfg, "eval").read_text(encoding="utf-8"))

    def with_argv(args, **estimate):
        runner.launch_path(cfg, "eval").write_text(json.dumps({**record, "argv": args}), encoding="utf-8")
        path = config.estimate_path(cfg)
        path.write_text(json.dumps({**estimate_fields(cfg, calls=0, cost_usd=0.0, pilot=None), **estimate}),
                        encoding="utf-8")
        return runner.current_estimate(cfg)

    base = argv[:argv.index("--corpus")]                                   # python -m ... eval --config <file>
    whole = with_argv([*base, "--dry-run"])
    assert whole.current and whole.whole_table and not whole.nothing_to_evaluate
    pilot = with_argv([*base, "--pilot", "5", "--dry-run"], pilot=5)
    assert pilot.current and not pilot.whole_table and not pilot.nothing_to_evaluate
    subset = with_argv([*base, "--corpus", "papers", "--dry-run"])
    assert subset.current and not subset.whole_table
    empty = with_argv([*base, "--dry-run"], rows=0, corpora=[])
    assert empty.current and empty.nothing_to_evaluate and not empty.whole_table
    stale = runner.EstimateCheck(False, "x")
    assert not stale.whole_table and not stale.nothing_to_evaluate


def test_the_paid_argv_carries_the_amount_the_button_shows(ui_configs, stand_in):
    cfg, _ = make_current(ui_configs, stand_in, cost_usd=0.0, calls=0)
    check = runner.current_estimate(cfg)
    assert check.argv[-2:] == ["--confirmed-usd", "0.0"] and check.options["confirmed_usd"] == 0.0     # 0 is an amount
    assert runner.run_label(check.estimate) == "Run: every judge call is cached"
    cfg, _ = make_current(ui_configs, stand_in, cost_usd=0.0042)
    assert runner.current_estimate(cfg).argv[-2:] == ["--confirmed-usd", "0.0042"]
    assert cli.build_parser().parse_args(runner.current_estimate(cfg).argv[1 + len(stand_in) - 1:]).confirmed_usd == 0.0042


@pytest.mark.parametrize("cost", [float("nan"), float("inf"), -1.0])
def test_an_estimate_whose_cost_is_no_amount_is_not_current(ui_configs, stand_in, cost):
    cfg, _ = make_current(ui_configs, stand_in)
    estimate = json.loads(config.estimate_path(cfg).read_text(encoding="utf-8"))
    config.estimate_path(cfg).write_text(json.dumps({**estimate, "cost_usd": cost}), encoding="utf-8")   # NaN, Infinity
    not_current(cfg, "estimate.json can't be read in full")


def test_run_argv_and_accepted_argv_drop_any_confirmed_amount():
    dry = ["py", "eval", "--config", "c.yaml", "--confirmed-usd", "3.0", "--pilot", "5", "--dry-run", "--accept-config"]
    assert runner.run_argv(dry) == ["py", "eval", "--config", "c.yaml", "--pilot", "5"]
    assert runner.run_argv(dry, 0.0) == ["py", "eval", "--config", "c.yaml", "--pilot", "5", "--confirmed-usd", "0.0"]
    assert runner.run_argv(["py", "eval", "--confirmed-usd=3"], 1.5) == ["py", "eval", "--confirmed-usd", "1.5"]
    paid = {"argv": ["py", "eval", "--config", "c.yaml", "--corpus", "papers", "--confirmed-usd", "9.14"]}
    assert runner.accepted_argv(paid, "eval") == ["py", "eval", "--config", "c.yaml", "--corpus", "papers",
                                                  "--dry-run", "--accept-config"]          # a dry run, no amount
    assert paid["argv"][-1] == "9.14"                                                       # the record isn't changed
    assert runner.accepted_argv(paid, "parse") == [*paid["argv"], "--accept-config"]        # other stages unchanged


def test_build_argv_maps_the_confirmed_amount():
    argv = runner.build_argv("eval", Path("c.yaml"), {"pilot": 2, "confirmed_usd": 9.1432}, [])
    assert argv == ["eval", "--config", "c.yaml", "--pilot", "2", "--confirmed-usd", "9.1432"]
    assert runner.build_argv("eval", Path("c.yaml"), {"confirmed_usd": 0}, [])[-2:] == ["--confirmed-usd", "0.0"]
    assert "--confirmed-usd" not in runner.build_argv("eval", Path("c.yaml"), {"confirmed_usd": None}, [])
    assert cli.build_parser().parse_args(argv).confirmed_usd == 9.1432
    assert "confirmed_usd" in runner.BUTTON_OPTIONS and runner.offered_options("eval") == ["corpora", "pilot"]


def test_the_run_argv_drops_dry_run_and_accept_config_and_keeps_the_corpora_and_the_pilot():
    dry = ["py", "-m", "chunkeval.cli", "eval", "--config", "c.yaml", "--corpus", "papers", "--corpus", "reports",
           "--pilot", "5", "--dry-run", "--accept-config"]
    assert runner.run_argv(dry) == ["py", "-m", "chunkeval.cli", "eval", "--config", "c.yaml", "--corpus", "papers",
                                    "--corpus", "reports", "--pilot", "5"]
    assert runner.run_argv(["a", "--accept-config", "--dry-run", "b"]) == ["a", "b"]


def test_an_accepted_dry_run_gives_a_run_argv_without_accept_config(ui_configs, stand_in):
    cfg, argv = make_current(ui_configs, stand_in)
    record = json.loads(runner.launch_path(cfg, "eval").read_text(encoding="utf-8"))
    runner.launch_path(cfg, "eval").write_text(json.dumps({**record, "argv": [*argv, "--accept-config"]}), encoding="utf-8")
    assert "--accept-config" not in runner.current_estimate(cfg).argv


@pytest.mark.parametrize("cost, calls, price, label", [
    (9.1432, 1000, {"input": 0.1, "output": 0.5}, "Pay about $9.14 and run"),
    (0.01, 5, {"input": 0.1, "output": 0.5}, "Pay about $0.01 and run"),
    (0.0049, 5, {"input": 0.1, "output": 0.5}, "Pay less than $0.01 and run"),         # never "$0.00"
    (0.0, 5, {"input": 0.1, "output": 0.5}, "Pay less than $0.01 and run"),
    (0.0, 0, {"input": 0.1, "output": 0.5}, "Run: every judge call is cached"),
    (0.0, 0, None, "Run: every judge call is cached"),
    (0.0, 300, None, "Run: local judge, nothing to pay"),
])
def test_the_run_button_carries_the_amount(cost, calls, price, label):
    assert runner.run_label({"cost_usd": cost, "calls": calls, "price_per_mtok": price}) == label
    assert "$0.00" not in label


def run_paid(cfg, check, registry, **kwargs):
    return runner.launch(cfg, "eval", kwargs.pop("argv", check.argv), check.options, registry,
                         estimate_written=kwargs.pop("written", check.estimate["written"]), **kwargs)


def untouched(cfg, registry, record_before):
    """A refused launch wrote no console file and no launch record and started no process."""
    assert not runner.console_path(cfg, "eval").exists()
    assert runner.launch_path(cfg, "eval").read_text(encoding="utf-8") == record_before
    assert registry.alive() == []


def test_launch_starts_a_real_eval_with_the_estimated_argv_and_the_stamp_it_was_shown(ui_configs, registry, stand_in):
    cfg, _ = make_current(ui_configs, stand_in)
    check = runner.current_estimate(cfg)
    launched = run_paid(cfg, check, registry)
    assert launched.process.wait(timeout=30) == 0
    assert launched.argv == check.argv and "--dry-run" not in launched.argv
    assert "'--pilot', '5'" in runner.console_path(cfg, "eval").read_text(encoding="utf-8")
    record = runner.read_launch(cfg, "eval")
    assert record["argv"] == check.argv and record["options"] == {"corpora": ["papers"], "pilot": 5,
                                                                      "confirmed_usd": 9.1432}   # without dry_run


def test_launch_refuses_a_real_eval_without_a_current_estimate_and_writes_nothing(ui_configs, registry, stand_in):
    cfg, _ = make_current(ui_configs, stand_in)
    check = runner.current_estimate(cfg)
    before = runner.launch_path(cfg, "eval").read_text(encoding="utf-8")
    runner.launch_path(cfg, "eval").unlink()                              # not current any more: no launch record
    runner.launch_path(cfg, "eval").write_text(before.replace('"pid": 1234', '"pid": 1'), encoding="utf-8")
    before = runner.launch_path(cfg, "eval").read_text(encoding="utf-8")
    with pytest.raises(runner.EvalNotConfirmed, match="no current estimate: .*estimate the cost again"):
        run_paid(cfg, check, registry)
    untouched(cfg, registry, before)


def test_launch_refuses_an_argv_other_than_the_estimated_one(ui_configs, registry, stand_in):
    cfg, _ = make_current(ui_configs, stand_in)
    check = runner.current_estimate(cfg)
    before = runner.launch_path(cfg, "eval").read_text(encoding="utf-8")
    for argv in ([*check.argv, "--accept-config"],                         # an acceptance nobody clicked for this run
                 [*check.argv, "--corpus", "reports"],                     # more than was estimated
                 [a for a in check.argv if a not in ("--pilot", "5")],      # the whole sample instead of the pilot
                 check.argv[:check.argv.index("--pilot") + 1] + ["6"] + check.argv[check.argv.index("--pilot") + 2:],
                 check.argv[:-1] + ["0.5"],                                # another amount than the one shown
                 check.argv[:-1],                                          # the amount's flag without its value
                 check.argv[:-2],                                          # no amount at all
                 [*check.argv, "--confirmed-usd", "9.1432"],               # the amount twice
                 [*check.argv[:-2], "--confirmed-usd=9.1432"],            # the flag in another form
                 [*stand_in, "eval", "--config", "other.yaml"]):
        with pytest.raises(runner.EvalNotConfirmed, match="isn't the one that was estimated"):
            run_paid(cfg, check, registry, argv=argv)
    untouched(cfg, registry, before)


@pytest.mark.parametrize("written", [None, "", "2026-12-19T10:00:21", "2026-12-18T10:00:20"])
def test_launch_refuses_an_estimate_other_than_the_one_the_user_saw(ui_configs, registry, stand_in, written):
    cfg, _ = make_current(ui_configs, stand_in)
    check = runner.current_estimate(cfg)
    before = runner.launch_path(cfg, "eval").read_text(encoding="utf-8")
    with pytest.raises(runner.EvalNotConfirmed, match="isn't the current one"):
        run_paid(cfg, check, registry, written=written)
    untouched(cfg, registry, before)


def test_launch_refuses_when_a_stage_ran_after_the_page_was_drawn(ui_configs, registry, stand_in):
    """The page drew the button for a current estimate; the check is made again at launch."""
    cfg, _ = make_current(ui_configs, stand_in)
    check = runner.current_estimate(cfg)
    before = runner.launch_path(cfg, "eval").read_text(encoding="utf-8")
    write_record(cfg, "answer", started="2026-12-19T10:05:00", ended="2026-12-19T10:06:00")
    with pytest.raises(runner.EvalNotConfirmed, match="a stage ran since the estimate"):
        run_paid(cfg, check, registry)
    untouched(cfg, registry, before)


def test_the_refusal_is_a_stage_busy_so_the_page_shows_it_like_one():
    assert issubclass(runner.EvalNotConfirmed, runner.StageBusy)


def test_the_busy_rule_still_comes_first_for_a_real_eval(ui_configs, registry, stand_in):
    cfg, _ = make_current(ui_configs, stand_in)
    check = runner.current_estimate(cfg)
    with stage_lock(cfg, "answer"):
        with pytest.raises(runner.StageBusy, match="stage answer of run exp-a is running") as e:
            run_paid(cfg, check, registry)
    assert not isinstance(e.value, runner.EvalNotConfirmed)


def test_a_dry_run_eval_and_other_stages_start_without_an_estimate(ui_configs, registry, stand_in):
    ui_configs.write()
    cfg, dry = start(ui_configs, registry, stand_in, "eval", corpora=["papers"], pilot=3, dry_run=True)
    assert dry.process.wait(timeout=30) == 0 and "--dry-run" in dry.argv
    _, other = start(ui_configs, registry, stand_in, "audit")
    assert other.process.wait(timeout=30) == 0
    assert runner.read_launch(cfg, "eval")["options"] == {"corpora": ["papers"], "pilot": 3, "dry_run": True}


def test_services_start_passes_the_stamp_only_when_given(ui_configs):
    ui_configs.write()
    cfg = ui_configs.load()
    seen = []
    svc = runner.Services(Registry(), launcher=lambda *args, **kwargs: seen.append((args[1:4], kwargs)))
    svc.start(cfg, "parse", ["x"], {})
    svc.start(cfg, "eval", ["y"], {"pilot": 2}, "2026-12-19T10:00:20")
    assert seen == [(("parse", ["x"], {}), {}), (("eval", ["y"], {"pilot": 2}),
                                                  {"estimate_written": "2026-12-19T10:00:20"})]


# --------------------------------------------------------------------------------------
# A new experiment
# --------------------------------------------------------------------------------------

def make(ui_configs, name, own_data, tmp_path, base="default"):
    cfg = ui_configs.load(base)
    return runner.new_experiment(ui_configs.configs_dir, ui_configs.configs_dir / f"{base}.yaml", cfg, name,
                                 own_data, tmp_path / "data_root")


def test_a_new_experiment_extends_the_selected_config_and_gets_a_data_folder_of_its_own(ui_configs, tmp_path):
    ui_configs.write("smoke", run_id="smoke")
    path = make(ui_configs, "size512-v1.0", True, tmp_path, base="smoke")
    assert path == ui_configs.configs_dir / "size512-v1.0.yaml"
    text = path.read_text(encoding="utf-8")
    assert text.splitlines()[0] == "# Made by the UI from smoke.yaml."
    assert yaml.safe_load(text) == {"extends": "smoke.yaml", "run_id": "size512-v1.0",
                                    "paths": {"data_dir": "data/size512-v1.0"}}
    cfg = config.load_config(path)
    assert cfg.run_id == "size512-v1.0" and cfg.paths.data_dir == REPO_ROOT / "data" / "size512-v1.0"
    assert cfg.paths.runs_dir == ui_configs.runs_dir                 # the rest comes from the base


def test_a_new_experiment_without_its_own_data_folder_keeps_the_bases(ui_configs, tmp_path):
    ui_configs.write("smoke", run_id="smoke")
    path = make(ui_configs, "hybrid", False, tmp_path, base="smoke")
    assert yaml.safe_load(path.read_text(encoding="utf-8")) == {"extends": "smoke.yaml", "run_id": "hybrid"}
    assert config.load_config(path).paths.data_dir == ui_configs.load("smoke").paths.data_dir


def copy_new(ui_configs, made, name="apart", own_data=True, **kwargs):
    got: list = []
    base = ui_configs.configs_dir / "default.yaml"
    path = runner.new_experiment(ui_configs.configs_dir, base, ui_configs.load(), name, own_data, made.root,
                                 on_copy=got.append, **kwargs)
    return path, got


def test_a_new_experiment_copies_what_is_valid_in_the_bases_data_folder(ui_configs, tmp_path):
    made = Source(ui_configs, tmp_path)
    cache = tmp_path / "vectors"
    (made.data / "embeddings").rename(cache)                  # the base's own vector cache, which the new one drops
    made.edit(lambda raw: raw["embedding"].update(cache_dir=str(cache)))
    path, (copied,) = copy_new(ui_configs, made)
    assert yaml.safe_load(path.read_text(encoding="utf-8"))["paths"] == {"data_dir": "data/apart"}
    assert copied.folder == made.root / "apart"
    assert [(c.name, c.documents, c.generated, c.kept) for c in copied.collections] == [("papers", 2, 4, 2),
                                                                                        ("reports", 2, 4, 2)]
    assert (copied.folder / "embeddings" / "dedup" / "bge_m3" / "papers.npy").exists()
    record = yaml.safe_load((copied.folder / "parsed" / "papers" / "_settings.yaml").read_text(encoding="utf-8"))
    assert record["run_id"] == "apart" and record["embedding"]["cache_dir"] is None
    assert record["paths"]["data_dir"] == "data/apart"


def test_a_new_experiment_copies_only_when_asked_and_only_into_a_folder_of_its_own(ui_configs, tmp_path):
    made = Source(ui_configs, tmp_path)
    runner.new_experiment(ui_configs.configs_dir, ui_configs.configs_dir / "default.yaml", ui_configs.load(),
                          "not-asked", True, made.root)
    _, got = copy_new(ui_configs, made, "shared", own_data=False)
    assert got == [] and not made.root.exists()


def test_a_new_experiments_name_is_refused_before_anything_is_copied(ui_configs, tmp_path, monkeypatch):
    made = Source(ui_configs, tmp_path)
    monkeypatch.setattr(reuse, "save_with_copy", lambda *args: pytest.fail("copied"))
    (ui_configs.runs_dir / "apart").mkdir(parents=True)
    with pytest.raises(runner.ExperimentError, match="run folder"):
        copy_new(ui_configs, made)
    assert not made.root.exists()


def test_a_new_experiment_is_not_copied_while_a_stage_writes_the_base(ui_configs, tmp_path):
    made = Source(ui_configs, tmp_path)
    with stage_lock(made.cfg, "filter-qa"):
        with pytest.raises(runner.ExperimentError, match="stage filter-qa of run exp-a is running"):
            copy_new(ui_configs, made)
    assert [p.name for p in ui_configs.configs_dir.iterdir()] == ["default.yaml"] and not made.root.exists()


@pytest.mark.parametrize("name", ["", "1abc", "_a", "a b", "a/b", "../x", "ä", "a:b", "-a", ".a"])
def test_a_bad_name_is_refused_and_nothing_is_written(ui_configs, tmp_path, name):
    ui_configs.write()
    before = sorted(ui_configs.configs_dir.iterdir())
    with pytest.raises(runner.ExperimentError, match="isn't allowed"):
        make(ui_configs, name, True, tmp_path)
    assert sorted(ui_configs.configs_dir.iterdir()) == before


@pytest.mark.parametrize("name", ["a", "A1", "a-b_c.d", "size512-v1.0"])
def test_good_names_pass(ui_configs, tmp_path, name):
    ui_configs.write()
    assert make(ui_configs, name, False, tmp_path).name == f"{name}.yaml"


def test_an_existing_config_is_never_overwritten(ui_configs, tmp_path):
    ui_configs.write()
    ui_configs.write("taken", run_id="something-else")
    before = (ui_configs.configs_dir / "taken.yaml").read_bytes()
    with pytest.raises(runner.ExperimentError, match="taken.yaml exists"):
        make(ui_configs, "taken", True, tmp_path)
    assert (ui_configs.configs_dir / "taken.yaml").read_bytes() == before


def test_an_existing_run_folder_is_refused(ui_configs, tmp_path):
    ui_configs.write()
    (ui_configs.runs_dir / "old-run").mkdir(parents=True)
    with pytest.raises(runner.ExperimentError, match="run folder"):
        make(ui_configs, "old-run", False, tmp_path)
    assert not (ui_configs.configs_dir / "old-run.yaml").exists()


def test_a_run_id_another_config_uses_is_refused(ui_configs, tmp_path):
    ui_configs.write()
    ui_configs.write("smoke", run_id="smoke-test")
    with pytest.raises(runner.ExperimentError, match="smoke.yaml has the run_id smoke-test"):
        make(ui_configs, "smoke-test", False, tmp_path)
    (ui_configs.configs_dir / "broken.yaml").write_text("run_id: 'x-id'\nnot_a_setting: 1\n", encoding="utf-8")
    with pytest.raises(runner.ExperimentError, match="broken.yaml has the run_id x-id"):   # one that doesn't load too
        make(ui_configs, "x-id", False, tmp_path)


def test_an_existing_data_folder_is_refused_only_with_the_checkbox(ui_configs, tmp_path):
    ui_configs.write()
    (tmp_path / "data_root" / "has-data").mkdir(parents=True)
    with pytest.raises(runner.ExperimentError, match="data folder"):
        make(ui_configs, "has-data", True, tmp_path)
    assert not (ui_configs.configs_dir / "has-data.yaml").exists()
    assert make(ui_configs, "has-data", False, tmp_path).exists()


def test_a_config_that_fails_validation_is_removed(ui_configs, tmp_path):
    """A base on `data/` without {namespace} in its collection template can't get a data folder of its own."""
    raw = yaml.safe_load(yaml.safe_dump(ui_configs.raw))
    raw["run_id"] = "base"
    raw["paths"].update(data_dir="data", runs_dir=str(ui_configs.runs_dir), llm_cache_dir=str(tmp_path / "c"))
    raw["weaviate"]["collection_template"] = "{corpus}_{method}_{overlap}_v2"
    (ui_configs.configs_dir / "default.yaml").write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(runner.ExperimentError, match="doesn't pass the checks, so it was removed"):
        make(ui_configs, "own-data", True, tmp_path)
    assert not (ui_configs.configs_dir / "own-data.yaml").exists()
    assert make(ui_configs, "same-data", False, tmp_path).exists()   # without the checkbox it is valid


def test_the_name_of_the_finished_studys_run_is_refused(ui_configs, tmp_path):
    ui_configs.write()                                        # no config has that run_id here: the name alone
    for own in (True, False):
        with pytest.raises(runner.ExperimentError, match="run_id of the finished study"):
            make(ui_configs, runner.READ_ONLY_RUNS[0], own, tmp_path)
    assert not (ui_configs.configs_dir / f"{runner.READ_ONLY_RUNS[0]}.yaml").exists()


@pytest.mark.parametrize("name", ["corpora", "parsed", "chunks", "embeddings", "qa", "llm_cache"])
def test_a_folder_of_the_data_layout_is_refused_as_an_own_data_folder(ui_configs, tmp_path, name):
    ui_configs.write()
    with pytest.raises(runner.ExperimentError, match="data/'s own layout"):
        make(ui_configs, name, True, tmp_path)
    assert not (ui_configs.configs_dir / f"{name}.yaml").exists()
    assert make(ui_configs, name, False, tmp_path).exists()             # without a data folder it is only a name


def set_data_dir(ui_configs, config_name, data_dir, namespace=None):
    path = ui_configs.configs_dir / f"{config_name}.yaml"
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    raw["paths"]["data_dir"] = data_dir
    if namespace is not None:
        raw["weaviate"]["namespace"] = namespace
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")


@pytest.mark.parametrize("data_dir, namespace, name", [
    ("data/a.b", None, "a-b"),                    # both give a_b
    ("data/thesis", None, "Thesis"),              # Weaviate capitalises the first letter
    ("data/elsewhere", "theses", "theses"),       # a namespace written out
])
def test_a_name_whose_collections_another_data_folder_has_is_refused(ui_configs, tmp_path, data_dir, namespace, name):
    ui_configs.write()
    ui_configs.write("other", run_id="exp-b")
    set_data_dir(ui_configs, "other", data_dir, namespace)
    with pytest.raises(runner.ExperimentError, match="other.yaml has another data folder whose Weaviate collections"):
        make(ui_configs, name, True, tmp_path)
    assert not (ui_configs.configs_dir / f"{name}.yaml").exists()
    assert make(ui_configs, name, False, tmp_path).exists()             # it shares the base's folder and collections


def test_a_namespace_that_is_not_text_in_another_config_does_not_stop_a_new_experiment(ui_configs, tmp_path):
    ui_configs.write()
    ui_configs.write("other", run_id="exp-b")
    set_data_dir(ui_configs, "other", "data/elsewhere", 2024)
    with pytest.raises(ValueError):
        ui_configs.load("other")
    assert make(ui_configs, "thesis", True, tmp_path).exists()


def test_the_collections_of_a_config_that_does_not_load_count_too(ui_configs, tmp_path):
    ui_configs.write()
    (ui_configs.configs_dir / "broken.yaml").write_text("run_id: x\nnot_a_setting: 1\npaths: {data_dir: data/a.b}\n",
                                                        encoding="utf-8")
    with pytest.raises(runner.ExperimentError, match="broken.yaml has another data folder"):
        make(ui_configs, "a-b", True, tmp_path)


@pytest.mark.parametrize("data_dir", ["data/a-b", "data/x/../a-b", "data/a-b/inner"])
def test_a_data_folder_another_config_uses_is_not_its_own_also_before_anything_is_in_it(ui_configs, tmp_path,
                                                                                      data_dir):
    ui_configs.write()
    ui_configs.write("other", run_id="exp-b")
    set_data_dir(ui_configs, "other", data_dir)
    with pytest.raises(runner.ExperimentError, match="other.yaml uses data/a-b already"):
        make(ui_configs, "a-b", True, tmp_path)
    assert not (ui_configs.configs_dir / "a-b.yaml").exists()
    assert make(ui_configs, "a-b", False, tmp_path).exists()             # without a data folder it is only a name


def edit_config(ui_configs, name, change):
    path = ui_configs.configs_dir / f"{name}.yaml"
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    change(raw)
    path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")


def test_a_data_folder_another_config_keeps_its_vectors_in_is_not_its_own(ui_configs, tmp_path):
    ui_configs.write()
    ui_configs.write("other", run_id="exp-b")
    edit_config(ui_configs, "other", lambda raw: raw["embedding"].update(cache_dir="data/a-b/embeddings"))
    with pytest.raises(runner.ExperimentError, match="other.yaml uses data/a-b already"):
        make(ui_configs, "a-b", True, tmp_path)


def test_the_base_counts_wherever_it_is(ui_configs, tmp_path):
    """A `--config` of `chunkeval ui` outside configs/."""
    ui_configs.write()
    base = tmp_path / "elsewhere.yaml"
    base.write_text((ui_configs.configs_dir / "default.yaml").read_text(encoding="utf-8"), encoding="utf-8")
    raw = yaml.safe_load(base.read_text(encoding="utf-8"))
    raw["paths"]["data_dir"] = "data/a-b"
    base.write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(runner.ExperimentError, match="elsewhere.yaml uses data/a-b already"):
        runner.new_experiment(ui_configs.configs_dir, base, config.load_config(base), "a-b", True,
                              tmp_path / "data_root")


def test_a_data_folder_of_its_own_comes_with_vectors_and_collections_of_its_own(ui_configs, tmp_path):
    ui_configs.write()
    edit_config(ui_configs, "default", lambda raw: (raw["embedding"].update(cache_dir="data/base/vectors"),
                                                    raw["weaviate"].update(namespace="shared")))
    cfg = config.load_config(make(ui_configs, "own-one", True, tmp_path))
    assert cfg.embedding_cache_dir == REPO_ROOT / "data" / "own-one" / "embeddings"
    assert cfg.collection_namespace == "own_one"
    shared = config.load_config(make(ui_configs, "same-data", False, tmp_path))
    assert shared.embedding_cache_dir == REPO_ROOT / "data" / "base" / "vectors"
    assert shared.collection_namespace == "shared"


def collections_of(ui_configs, name, data_dir, *corpora):
    """The config `name` with these collections of documents (no body rules) on `data_dir`."""
    def change(raw):
        raw["paths"].update(data_dir=data_dir, corpora={c: str(ui_configs.tmp_path / c) for c in corpora})
        raw["parsing"]["body"] = {}
    edit_config(ui_configs, name, change)


@pytest.mark.parametrize("broken", [False, True])
def test_a_collection_name_another_config_has_is_refused(ui_configs, tmp_path, broken):
    """`size` with `hard_papers` and `size_hard` with `papers` give the same names from two namespaces."""
    ui_configs.write()
    collections_of(ui_configs, "default", str(tmp_path / "data" / "default"), "hard_papers")
    ui_configs.write("other", run_id="exp-b")
    collections_of(ui_configs, "other", "data/size_hard", "papers")
    if broken:
        edit_config(ui_configs, "other", lambda raw: raw.update(not_a_setting=1))
    with pytest.raises(runner.ExperimentError, match="other.yaml has another data folder whose Weaviate collections"):
        make(ui_configs, "size", True, tmp_path)
    assert not (ui_configs.configs_dir / "size.yaml").exists()
    assert make(ui_configs, "sizes", True, tmp_path).exists()


def test_capitals_dont_make_another_collection_name_and_names_that_only_start_alike_are_fine(ui_configs, tmp_path):
    ui_configs.write()
    ui_configs.write("other", run_id="exp-b")
    set_data_dir(ui_configs, "other", "data/size512")
    with pytest.raises(runner.ExperimentError, match="other.yaml has another data folder whose Weaviate collections"):
        make(ui_configs, "SIZE512", True, tmp_path)
    assert make(ui_configs, "size512-v2", True, tmp_path).exists()
    assert make(ui_configs, "size", True, tmp_path).exists()
    # The namespace alone counts too: collections of a corpus its config no longer lists may still be there.
    collections_of(ui_configs, "other", "data/thesis2", "left_over")
    with pytest.raises(runner.ExperimentError, match="other.yaml has another data folder whose Weaviate collections"):
        make(ui_configs, "THESIS2", True, tmp_path)


class FullDisk:
    """A file whose write fails, as when the disk is full."""

    def __init__(self, file):
        self.file = file

    def __enter__(self):
        return self

    def __exit__(self, *error):
        self.file.close()

    def write(self, text):
        raise OSError(28, "No space left on device")


def test_a_config_that_cant_be_written_is_removed(ui_configs, tmp_path, monkeypatch):
    ui_configs.write()
    monkeypatch.setattr(runner, "open", lambda *args, **kwargs: FullDisk(open(*args, **kwargs)), raising=False)
    with pytest.raises(runner.ExperimentError, match="couldn't be written, so it was removed: .*No space left"):
        make(ui_configs, "half", True, tmp_path)
    assert [p.name for p in ui_configs.configs_dir.iterdir()] == ["default.yaml"]


def test_a_failed_write_leaves_a_file_that_was_there_alone(ui_configs, monkeypatch):
    target = ui_configs.configs_dir / "mine.yaml"
    target.write_text("kept\n", encoding="utf-8")
    monkeypatch.setattr(runner, "open", lambda *args, **kwargs: FullDisk(open(*args, **kwargs)), raising=False)
    with pytest.raises(runner.ExperimentError, match="exists already"):
        runner.write_experiment(target, "new")
    assert target.read_text(encoding="utf-8") == "kept\n"


def test_a_file_that_cant_be_made_says_why(ui_configs):
    with pytest.raises(runner.ExperimentError, match="can't be made: .*File name too long"):
        runner.write_experiment(ui_configs.configs_dir / f"{'a' * 300}.yaml", "new")
    assert list(ui_configs.configs_dir.iterdir()) == []


# --------------------------------------------------------------------------------------
# The lock on the stages that would write into the finished study's data
# --------------------------------------------------------------------------------------

LOCKED = ["parse", "chunk", "embed", "index", "gen-qa", "filter-qa"]


@pytest.mark.parametrize("name, own_data, why", [
    ("thesis", True, "mine.yaml uses data/thesis already"),
    ("THESIS", True, "mine.yaml has another data folder whose Weaviate collections"),
    ("thesis-run", True, "mine.yaml has the run_id thesis-run already"),
    ("thesis-run", False, "mine.yaml has the run_id thesis-run already"),
])
def test_the_config_of_chunkeval_ui_counts_wherever_it_is(ui_configs, tmp_path, name, own_data, why):
    """The selector lists it, so a new experiment must not take its name, folder or collections."""
    mine = outside_config(ui_configs, tmp_path)
    cfg = ui_configs.load()
    with pytest.raises(runner.ExperimentError, match=why):
        runner.new_experiment(ui_configs.configs_dir, ui_configs.configs_dir / "default.yaml", cfg, name, own_data,
                              tmp_path / "data_root", extra=mine)
    assert [p.name for p in ui_configs.configs_dir.iterdir()] == ["default.yaml"]


def outside_config(ui_configs, tmp_path) -> Path:
    """A config outside configs/, run `thesis-run` on data/thesis (nothing in it yet), and default.yaml to start from."""
    ui_configs.write()
    raw = yaml.safe_load((ui_configs.configs_dir / "default.yaml").read_text(encoding="utf-8"))
    raw["run_id"] = "thesis-run"
    raw["paths"]["data_dir"] = "data/thesis"
    path = tmp_path / "mine.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    return path


@pytest.fixture
def study(tmp_path, monkeypatch) -> Path:
    """The finished study's data folder, as these tests know it: a temp path."""
    folder = tmp_path / "study_data"
    monkeypatch.setattr(runner, "STUDY_DATA_DIR", folder)
    return folder


def locked_stages(cfg) -> list[str]:
    return [stage for stage in runner.stages_shown() if runner.locked_reason(cfg, stage)]


def test_the_studys_data_folder_is_the_repos_data_folder(tmp_path):
    assert runner.STUDY_DATA_DIR == REPO_ROOT / "data"
    cfg = config.load_config(REPO_ROOT / "configs" / "default.yaml")
    assert locked_stages(cfg) == []                    # the finished study itself is read-only, not locked
    cfg.run_id = "another"
    cfg.embedding.cache_dir = tmp_path / "vectors"      # else `retrieve`'s check reads the study's files, if there are any
    assert locked_stages(cfg) == LOCKED


def test_the_stages_that_write_into_the_studys_data_folder_are_locked(ui_configs, study):
    ui_configs.write()
    cfg = ui_configs.load()
    assert locked_stages(cfg) == []                                                     # a folder of its own
    cfg.paths.data_dir = study
    assert locked_stages(cfg) == LOCKED
    assert all("data folder is the finished study's" in runner.locked_reason(cfg, s) for s in LOCKED)
    cfg.run_id = runner.READ_ONLY_RUNS[0]                                # read-only already: it has no buttons
    assert locked_stages(cfg) == []


def test_the_same_folder_written_differently_is_locked_too(ui_configs, study, tmp_path):
    ui_configs.write()
    cfg = ui_configs.load()
    cfg.paths.data_dir = study / ".." / study.name
    assert locked_stages(cfg) == LOCKED
    study.mkdir()
    (tmp_path / "link").symlink_to(study)
    cfg.paths.data_dir = tmp_path / "link"
    assert locked_stages(cfg) == LOCKED
    cfg.paths.data_dir = study / "size512"                                # a folder under it is its own
    assert locked_stages(cfg) == []


def test_the_studys_vector_cache_locks_what_writes_vectors(ui_configs, study):
    ui_configs.write()
    cfg = ui_configs.load()
    cfg.embedding.cache_dir = study / "embeddings"
    assert locked_stages(cfg) == ["embed", "filter-qa"]
    cfg.embedding.cache_dir = study / ".." / study.name / "embeddings"
    assert locked_stages(cfg) == ["embed", "filter-qa"]


def test_an_empty_namespace_locks_index(ui_configs, study):
    """Its collections would be the finished study's, whatever its data folder is."""
    ui_configs.write()
    cfg = ui_configs.load()
    cfg.weaviate.namespace = ""
    assert locked_stages(cfg) == ["index"]


@pytest.mark.parametrize("stage", LOCKED)
def test_launch_refuses_a_locked_stage_and_writes_and_starts_nothing(ui_configs, registry, stand_in, study, stage):
    path = ui_configs.write()
    set_data_dir(ui_configs, "default", str(study))
    cfg = ui_configs.load()
    argv = runner.build_argv(stage, path, {}, stand_in)
    with pytest.raises(runner.StageLocked, match=f"stage {stage} is locked for run exp-a: .*finished study's"):
        runner.launch(cfg, stage, argv, {}, registry)
    assert not ui_configs.runs_dir.exists() and not study.exists() and registry.alive() == []


def test_the_later_stages_still_start_on_the_studys_data_folder(ui_configs, registry, stand_in, study):
    ui_configs.write()
    set_data_dir(ui_configs, "default", str(study))
    for stage in ("audit", "retrieve", "answer", "report"):
        _, launched = start(ui_configs, registry, stand_in, stage)
        assert launched.process.wait(timeout=30) == 0


def study_questions(corpus, texts=("What is A?",)) -> list[QAPair]:
    return [QAPair(f"{corpus}:{i}", "d", corpus, str(i), text, "A.", "factoid", [EvidenceSpan(0, 1, "A", "exact")])
            for i, text in enumerate(texts)]


def cache_entry(study, embedder, corpus, pairs=None, settings=None) -> Path:
    """The study's cached question vectors of `embedder` for `corpus`, recorded as `retrieval` records them: by
    default for the corpus's `study_questions` and with default.yaml's query settings."""
    spec = load_specs(config.load_config(REPO_ROOT / "configs" / "default.yaml"))[embedder]
    path = study / "embeddings" / "queries" / embedder / f"{corpus}.npy"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"vectors")
    path.with_suffix(".json").write_text(json.dumps(
        {"settings": settings or retrieval.query_settings(spec),
         "questions_sha256": retrieval.questions_sha256(pairs or study_questions(corpus))}), encoding="utf-8")
    return path


def study_cache(ui_configs, study, settings=None, questions=("What is A?",), **change):
    """default.yaml on the study's data folder, with a question of `papers` and the study's cached question vectors of
    bge_m3 for it (with `settings` or other `questions` in the record)."""
    ui_configs.write()
    set_data_dir(ui_configs, "default", str(study))
    if change:
        edit_config(ui_configs, "default", lambda raw: raw["embedding"]["models"]["bge_m3"].update(change))
    cfg = ui_configs.load()
    write_jsonl(study / "qa" / "filtered.jsonl", [asdict(qa) for qa in study_questions("papers")])
    path = cache_entry(study, "bge_m3", "papers", study_questions("papers", questions), settings)
    assert retrieval.query_cache_path(cfg, "bge_m3", "papers") == path           # the file the stage would write
    return cfg, path


def test_retrieve_stays_open_on_the_studys_data_with_the_studys_query_settings(ui_configs, study):
    cfg, _ = study_cache(ui_configs, study)
    cfg.retrieval.mode, cfg.retrieval.top_k = "hybrid", 3
    assert runner.locked_reason(cfg, "retrieve") is None


def test_retrieve_is_locked_when_it_would_replace_the_studys_question_vectors(ui_configs, study):
    cfg, path = study_cache(ui_configs, study, query_prompt="Find: ")
    reason = runner.locked_reason(cfg, "retrieve")
    assert reason == "it would replace the finished study's cached question vectors (`data/embeddings/queries/`)"
    cfg.run_id = runner.READ_ONLY_RUNS[0]
    assert runner.locked_reason(cfg, "retrieve") is None


def test_other_questions_would_replace_them_too(ui_configs, study):
    cfg, _ = study_cache(ui_configs, study, questions=("What is B?",))
    assert "would replace" in runner.locked_reason(cfg, "retrieve")


def test_a_data_folder_of_its_own_with_the_studys_vector_cache_is_locked_too(ui_configs, study, tmp_path):
    cfg, _ = study_cache(ui_configs, study, settings={"model_id": "another"})
    cfg.paths.data_dir, cfg.embedding.cache_dir = tmp_path / "mine", study / "embeddings"
    write_jsonl(cfg.paths.data_dir / "qa" / "filtered.jsonl",
                [asdict(QAPair("d:0", "d", "papers", "0", "Mine?", "A.", "factoid"))])
    assert "would replace" in runner.locked_reason(cfg, "retrieve")
    cfg.embedding.cache_dir = None                                  # its own cache: nothing of the study's
    assert runner.locked_reason(cfg, "retrieve") is None


@pytest.mark.parametrize("used", [True, False])
def test_every_embedder_of_the_config_counts_not_only_the_primary(ui_configs, study, used):
    """The screen's option can choose any, also one that isn't in retrieval.embedders."""
    study_cache(ui_configs, study)
    cache_entry(study, "qwen3_06b", "papers")
    assert runner.locked_reason(ui_configs.load(), "retrieve") is None

    def change(raw):
        raw["embedding"]["models"]["qwen3_06b"]["query_prompt"] = "Find: "
        if not used:
            raw["retrieval"]["embedders"] = ["bge_m3"]
    edit_config(ui_configs, "default", change)
    assert runner.locked_reason(ui_configs.load(), "retrieve") == runner.REPLACES_QUERIES


def test_every_collection_counts_not_only_the_first(ui_configs, study):
    cfg, _ = study_cache(ui_configs, study)
    assert list(cfg.paths.corpora)[0] == "papers"
    write_jsonl(study / "qa" / "filtered.jsonl",
                [asdict(qa) for corpus in ("papers", "reports") for qa in study_questions(corpus)])
    cache_entry(study, "bge_m3", "reports")
    assert runner.locked_reason(cfg, "retrieve") is None
    cache_entry(study, "bge_m3", "reports", study_questions("reports", ("Another?",)))
    assert runner.locked_reason(cfg, "retrieve") == runner.REPLACES_QUERIES


def test_a_cached_collection_without_questions_is_not_in_the_way(ui_configs, study):
    """The stage encodes nothing for it, so its file stays."""
    cfg, _ = study_cache(ui_configs, study)                              # questions of papers only
    cache_entry(study, "bge_m3", "reports", settings={"model_id": "another"})
    assert runner.locked_reason(cfg, "retrieve") is None


@pytest.mark.parametrize("missing", [".npy", ".json"])
def test_half_a_cached_entry_of_the_study_would_be_replaced(ui_configs, study, missing):
    cfg, path = study_cache(ui_configs, study)
    path.with_suffix(missing).unlink()
    assert "would replace" in runner.locked_reason(cfg, "retrieve")


def test_retrieve_is_open_when_there_is_nothing_of_the_studys_to_replace(ui_configs, study):
    cfg, path = study_cache(ui_configs, study, settings={"model_id": "another"})
    (study / "qa" / "filtered.jsonl").rename(study / "qa" / "away.jsonl")
    assert runner.locked_reason(cfg, "retrieve") is None             # the stage fails before it writes
    (study / "qa" / "away.jsonl").rename(study / "qa" / "filtered.jsonl")
    path.unlink()
    path.with_suffix(".json").unlink()
    assert runner.locked_reason(cfg, "retrieve") is None             # it would add a file, not replace one


@pytest.mark.parametrize("broken", ["record", "questions", "a list"])
def test_retrieve_is_locked_when_it_cant_be_told(ui_configs, study, broken):
    cfg, path = study_cache(ui_configs, study)
    if broken == "questions":
        (study / "qa" / "filtered.jsonl").write_text("not json\n", encoding="utf-8")
    else:
        path.with_suffix(".json").write_text("[1]" if broken == "a list" else "{half", encoding="utf-8")
    assert runner.locked_reason(cfg, "retrieve").startswith("it can't be told whether it would replace")


def test_launch_refuses_a_retrieve_that_would_replace_them(ui_configs, registry, stand_in, study):
    cfg, path = study_cache(ui_configs, study, query_prompt="Find: ")
    before = path.with_suffix(".json").read_bytes()
    argv = runner.build_argv("retrieve", ui_configs.configs_dir / "default.yaml", {}, stand_in)
    with pytest.raises(runner.StageLocked, match="stage retrieve is locked"):
        runner.launch(cfg, "retrieve", argv, {}, registry)
    assert not ui_configs.runs_dir.exists() and path.with_suffix(".json").read_bytes() == before


def test_checking_retrieve_loads_no_torch_and_no_weaviate(ui_configs, study):
    study_cache(ui_configs, study)
    code = ("import sys; from pathlib import Path; from chunkeval.core import config; from chunkeval.ui import runner\n"
            f"runner.STUDY_DATA_DIR = Path({str(study)!r})\n"
            f"cfg = config.load_config({str(ui_configs.configs_dir / 'default.yaml')!r})\n"
            "assert runner.locked_reason(cfg, 'retrieve') is None\n"
            "print([m for m in ('torch', 'weaviate', 'sentence_transformers') if m in sys.modules])")
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120, cwd=REPO_ROOT)
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "[]"


# --------------------------------------------------------------------------------------
# One experiment's command
# --------------------------------------------------------------------------------------

def test_launch_refuses_the_command_of_another_config_and_writes_nothing(ui_configs, registry, stand_in, study):
    """Two configs with one run_id share launch records; here the other's `parse` is locked and this one's isn't."""
    ui_configs.write()
    other = ui_configs.write("other")
    set_data_dir(ui_configs, "other", str(study))
    argv = runner.build_argv("parse", other, {}, stand_in)
    for command in (argv, runner.accepted_argv({"argv": argv})):
        with pytest.raises(runner.OtherConfig, match="other.yaml, which isn't the config of the experiment shown"):
            runner.launch(ui_configs.load(), "parse", command, {}, registry)
    assert not ui_configs.runs_dir.exists() and registry.alive() == []


def test_an_argv_is_for_a_config_only_when_it_names_that_file(tmp_path):
    shown = tmp_path / "a.yaml"
    assert runner.config_of(["py", "parse", "--config", str(shown)], shown)
    assert runner.config_of(["py", "parse", f"--config={shown}", "--limit", "2"], shown)
    assert not runner.config_of(["py", "parse", "--config", str(tmp_path / "b.yaml")], shown)
    assert not runner.config_of(["py", "parse"], shown)


# --------------------------------------------------------------------------------------
# The experiments
# --------------------------------------------------------------------------------------

def test_experiments_are_the_configs_with_their_errors(ui_configs):
    ui_configs.write("default", run_id="exp-a")
    ui_configs.write("smoke", run_id="smoke")
    (ui_configs.configs_dir / "broken.yaml").write_text("run_id: x\nnot_a_setting: 1\n", encoding="utf-8")
    (ui_configs.configs_dir / "titles.csv").write_text("corpus,doc_id,title\n", encoding="utf-8")
    found = runner.list_experiments(ui_configs.configs_dir)
    assert [e.key for e in found] == ["broken.yaml", "default.yaml", "smoke.yaml"]
    assert [e.label for e in found] == ["broken.yaml (can't be loaded)", "exp-a (default.yaml)", "smoke (smoke.yaml)"]
    assert "not_a_setting" in found[0].error and found[1].error is None


def test_the_first_experiment_is_the_url_then_the_option_then_default(ui_configs, tmp_path):
    ui_configs.write("default", run_id="exp-a")
    ui_configs.write("smoke", run_id="smoke")
    elsewhere = tmp_path / "elsewhere.yaml"
    elsewhere.write_text((ui_configs.configs_dir / "smoke.yaml").read_text(encoding="utf-8"), encoding="utf-8")
    found = runner.list_experiments(ui_configs.configs_dir, elsewhere)
    assert [e.key for e in found] == ["default.yaml", "smoke.yaml", str(elsewhere)]
    first = lambda wanted, preferred: found[runner.first_experiment(found, wanted, preferred)].key
    assert first("smoke.yaml", None) == "smoke.yaml"
    assert first("nope.yaml", elsewhere) == str(elsewhere)
    assert first(None, None) == "default.yaml"


def test_config_from_argv():
    assert runner.config_from_argv(["--config", "configs/smoke.yaml"]) == REPO_ROOT / "configs" / "smoke.yaml"
    assert runner.config_from_argv(["--config", "/x/y.yaml"]) == Path("/x/y.yaml")
    assert runner.config_from_argv(["-m", "unrelated"]) is None


# --------------------------------------------------------------------------------------
# `chunkeval status`, as a subprocess
# --------------------------------------------------------------------------------------

def fake_status(tmp_path, body):
    script = tmp_path / "fake_status.py"
    script.write_text(body, encoding="utf-8")
    return [sys.executable, str(script)]


def test_status_json_is_used(tmp_path):
    prefix = fake_status(tmp_path, "import json, sys\n"
                                   "print(json.dumps({'stages': [], 'argv': sys.argv[1:]}))\n")
    result = runner.fetch_status(Path("/x/c.yaml"), prefix)
    assert result.error is None
    assert result.report["argv"] == ["status", "--json", "--config", "/x/c.yaml"]


def test_a_status_failure_gives_its_stderr(tmp_path):
    prefix = fake_status(tmp_path, "import sys\nprint('boom: no such config', file=sys.stderr)\nsys.exit(1)\n")
    result = runner.fetch_status(Path("c.yaml"), prefix)
    assert result.report is None and result.error == "boom: no such config"


@pytest.mark.parametrize("body", ["print('not json')", "print('[1, 2]')", "print('{\"no\": \"stages\"}')"])
def test_status_output_that_is_no_report_is_an_error(tmp_path, body):
    result = runner.fetch_status(Path("c.yaml"), fake_status(tmp_path, body))
    assert result.report is None and result.error


def test_status_that_cant_start_is_an_error(tmp_path):
    result = runner.fetch_status(Path("c.yaml"), [str(tmp_path / "no-such-python")])
    assert result.report is None and "couldn't run" in result.error


def test_the_real_status_subprocess_gives_the_json_the_page_reads(ui_configs):
    path = ui_configs.write()
    result = runner.fetch_status(path)
    assert result.error is None, result.error
    assert result.report["run_id"] == "exp-a"
    assert [s["stage"] for s in result.report["stages"]] == list(status.CHECKS)
    assert not ui_configs.runs_dir.exists()                          # status writes nothing, not even the lock
