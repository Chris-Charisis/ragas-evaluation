"""ui/runner.py — what the Run screen does, without Streamlit: the argv of each option, which options get a widget,
starting a stage in a process of its own (a real child, a small Python stand-in for the stage), Stop, the busy rule,
what log to show, an estimate told from a finished run, the config of a new experiment and the status subprocess.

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
from datetime import datetime, timedelta
from pathlib import Path

import pytest
import yaml

from chunkeval import cli, status
from chunkeval.core import config, lock, progress
from chunkeval.core.lock import stage_lock
from chunkeval.core.schema import REPO_ROOT
from chunkeval.ui import runner
from chunkeval.ui.runner import Registry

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
])
def test_build_argv(stage, options, expected):
    argv = runner.build_argv(stage, Path("/x/c.yaml"), options, ["python", "-m", "chunkeval.cli"])
    assert argv == ["python", "-m", "chunkeval.cli", stage, "--config", "/x/c.yaml", *expected]


def test_build_argv_default_prefix_and_rejects_an_option_the_stage_lacks():
    assert runner.build_argv("report", Path("c.yaml"))[:3] == [sys.executable, "-m", "chunkeval.cli"]
    with pytest.raises(ValueError, match="no option"):
        runner.build_argv("report", Path("c.yaml"), {"limit": 2})


def test_built_argv_is_what_the_cli_parses():
    """The argv the screen builds is accepted by the CLI's own parser, for every option and stage."""
    options = {"corpora": ["papers"], "embedders": ["bge_m3"], "limit": 2, "recreate": True, "dry_run": True}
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


def test_every_option_has_a_widget_a_button_or_is_not_offered():
    """A new option in `cli.OPTIONS` must be decided for the screen: a widget, a button, or not offered."""
    places = [runner.WIDGET_OPTIONS, runner.BUTTON_OPTIONS, runner.NOT_OFFERED]
    assert sorted(o for place in places for o in place) == sorted(cli.OPTIONS)      # in exactly one place
    for stage in runner.stages_shown():
        for option in cli.STAGES[stage].options:
            assert option in runner.WIDGET_OPTIONS + runner.BUTTON_OPTIONS + runner.NOT_OFFERED, (stage, option)
    assert {"pilot", "corpus", "yes"} == set(runner.NOT_OFFERED)


def test_offered_options_are_the_stage_own():
    assert runner.offered_options("parse") == ["corpora", "limit"]
    assert runner.offered_options("embed") == ["corpora", "embedders"]
    assert runner.offered_options("eval") == ["corpora"]              # `pilot` is not offered, `dry_run` is a button
    assert runner.offered_options("report") == []
    for stage in runner.stages_shown():
        assert set(runner.offered_options(stage)) <= set(cli.STAGES[stage].options)


def test_the_rows_are_the_stages_status_checks():
    assert runner.stages_shown() == list(status.CHECKS)
    assert "export-ragas" not in runner.stages_shown() and "remove-corpus" not in runner.stages_shown()


def test_option_help_is_the_clis():
    assert "delete what this stage built before" in runner.option_help("recreate")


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
