"""ui/run_page.py — the Run screen, with Streamlit's AppTest: the experiment selector, a row per stage, the busy rule
on the buttons, Stop, a refused stage with its two choices, a new experiment, an estimate told from a finished
evaluation, the paid run of `eval` (its button carries the amount, and only a current estimate has one) and the warning
before it for a new subject, the finished study as read-only, and the locked stages of another experiment on its data
folder.

Offline, under tmp_path (`ui_configs`: the configs folder, runs and data are temp dirs). `chunkeval status` and the
launcher are replaced by fakes, and `os.kill` by a recorder, so no test starts a stage or signals a process.
"""
import fcntl
import json
import os
import re
import signal
from pathlib import Path
from contextlib import contextmanager
from datetime import datetime, timedelta
from urllib.parse import parse_qs

import pytest
import yaml
from streamlit.testing.v1 import AppTest

from chunkeval import cli
from chunkeval.core import config, progress
from chunkeval.core.lock import LOCK_NAME, stage_lock
from chunkeval.ui import labelling, reuse, run_page, runner, saving, system_panel
from test_ui_labelling import new_subject, sample_of
from test_ui_reuse import Source
from test_ui_setup_page import (app, auto_reruns, copy_said, go_to, polls, quick_saves,  # noqa: F401
                                sidebar_says, slow_copy, tick)
from test_ui_system import make_world, net, procs, world  # noqa: F401  (fixtures: the system check's outside world)


def page_script(services):
    from chunkeval.ui import run_page
    run_page.render(services)


class Fakes:
    """Stands in for the status subprocess and the launcher, and keeps what the page asked of them."""

    def __init__(self, report=None, error=None):
        self.report, self.error = report, error
        self.fetched = []
        self.started = []
        self.fail_start = None
        self.record_error = None

    def fetch(self, path):
        self.fetched.append(path)
        return runner.StatusResult(self.report, self.error)

    def launch(self, cfg, stage, argv, options, registry, estimate_written=None):
        if self.fail_start:
            raise self.fail_start
        self.started.append({"stage": stage, "argv": argv, "options": options, "run_id": cfg.run_id,
                             **({"estimate_written": estimate_written} if estimate_written else {})})
        return runner.Launched(None, stage, cfg.run_id, 1, "t", argv, self.record_error)


def report(run_id="exp-a", config_changes=None, warnings=(), **by_stage):
    """A `chunkeval status --json` report: every stage missing, but for the ones given as (state, summary, details)."""
    stages = []
    for stage in runner.stages_shown():
        state, summary, details = by_stage.get(stage.replace("-", "_"), ("missing", "nothing yet", []))
        stages.append({"stage": stage, "state": state, "summary": summary, "details": details, "last_run": None})
    return {"run_id": run_id, "config": "configs/default.yaml", "data_dir": "data", "checked": "2026-12-19T10:00:00",
            "running": None, "config_changes": config_changes, "warnings": list(warnings), "stages": stages}


@pytest.fixture
def fakes():
    return Fakes(report())


@pytest.fixture
def services(ui_configs, fakes, tmp_path):
    ui_configs.write()
    return runner.Services(runner.Registry(), configs_dir=ui_configs.configs_dir, prefix=["py", "-m", "chunkeval.cli"],
                           status_fetcher=fakes.fetch, launcher=fakes.launch, data_root=tmp_path / "data_root")


def open_page(services, **kwargs):
    return AppTest.from_function(page_script, args=(services,), default_timeout=30).run()


def shown(at):
    """Every text of the page, one string: texts, markdown, captions, code, errors, warnings and infos."""
    parts = [e.value for kind in (at.text, at.markdown, at.caption, at.code, at.error, at.warning, at.info) for e in kind]
    return "\n".join(str(p) for p in parts)


def run_buttons(at):
    return [b for b in at.button if b.key.startswith(("run:", "estimate:"))]


def write_record(cfg, stage, **fields):
    record = {"stage": stage, "run_id": cfg.run_id, "pid": os.getpid(), "status": "done",
              "started": "2026-12-19T10:00:00", "updated": "2026-12-19T10:00:05", "ended": "2026-12-19T10:00:05",
              "log": "", "step": None, "done": 0, "skipped": 0, "total": 0, "step_started": None, "error": None,
              **fields}
    path = progress.stage_file(cfg, stage)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record), encoding="utf-8")
    return record


def config_file(cfg) -> str:
    """The config of the experiment shown (`services`: configs/default.yaml of the temp folder), as a launch from the
    screen names it."""
    return str(cfg.paths.runs_dir.parent / "configs" / "default.yaml")


def write_launch(cfg, stage, pid, argv=None, options=None):
    path = runner.launch_path(cfg, stage)
    path.parent.mkdir(parents=True, exist_ok=True)
    argv = argv or ["py", "-m", "chunkeval.cli", stage, "--config", config_file(cfg), "--limit", "2"]
    path.write_text(json.dumps({"stage": stage, "run_id": cfg.run_id, "argv": argv, "options": options or {"limit": 2},
                                "pid": pid, "started": "2026-12-19T10:00:00"}), encoding="utf-8")
    return argv


@contextmanager
def locked(cfg, stage):
    """This process holds the lock, as a stage would: the record's pid is ours, so a `running` record is believed."""
    with stage_lock(cfg, stage):
        yield


class AliveProcess:
    """A process that never ends, for the registry."""

    def poll(self):
        return None


def live(registry, stage, run_id, pid, seconds_ago=1):
    """A process this UI started `seconds_ago` seconds ago and that hasn't exited."""
    started = (datetime.now() - timedelta(seconds=seconds_ago)).isoformat(timespec="seconds")
    registry.add(runner.Launched(AliveProcess(), stage, run_id, pid, started, ["x"]))


@pytest.fixture
def kills(monkeypatch):
    """Replaces `os.kill`: records the signals sent (the existence test, signal 0, is answered and not recorded)."""
    calls = []
    monkeypatch.setattr(runner.os, "kill", lambda pid, sig: calls.append((pid, sig)) if sig else None)
    return calls


# --------------------------------------------------------------------------------------
# The selector and the rows
# --------------------------------------------------------------------------------------

def test_the_selector_lists_every_config_by_run_id_and_file_and_keeps_the_choice_in_the_url(services, ui_configs):
    ui_configs.write("smoke", run_id="smoke")
    at = open_page(services)
    assert not at.exception
    box = at.selectbox(key="experiment")
    assert box.options == ["exp-a (default.yaml)", "smoke (smoke.yaml)"] and box.value == "default.yaml"
    assert at.query_params["config"] == "default.yaml"
    at.selectbox(key="experiment").select("smoke.yaml").run()
    assert at.query_params["config"] == "smoke.yaml"
    assert "run:smoke.yaml:parse" in [b.key for b in at.button]


def test_a_reload_keeps_the_experiment_named_in_the_url(services, ui_configs):
    ui_configs.write("smoke", run_id="smoke")
    at = AppTest.from_function(page_script, args=(services,), default_timeout=30)
    at.query_params["config"] = "smoke.yaml"
    at.run()
    assert at.selectbox(key="experiment").value == "smoke.yaml"


def test_a_config_that_fails_to_load_shows_its_error_and_nothing_else(services, ui_configs, fakes):
    (ui_configs.configs_dir / "default.yaml").write_text("run_id: x\nnot_a_setting: 1\n", encoding="utf-8")
    at = open_page(services)
    assert any("not_a_setting" in e.value for e in at.code)
    assert any("can't be loaded" in e.value for e in at.error)
    assert at.button == [] and fakes.fetched == []


def test_there_is_a_row_for_every_stage_with_state_summary_and_details(services, fakes):
    fakes.report = report(chunk=("unknown", "not checked", ["papers: nothing recorded how its chunks were made"]),
                          parse=("up_to_date", "300 of 300 documents", []))
    at = open_page(services)
    assert [b.key for b in at.button if b.key.startswith("run:")] == [
        f"run:default.yaml:{s}" for s in runner.stages_shown() if s != "eval"]
    text = shown(at)
    assert ":green[up to date]" in text and "300 of 300 documents" in text
    assert ":violet[unknown]" in text                               # `unknown` comes with its reason:
    assert "papers: nothing recorded how its chunks were made" in [t.value for t in at.text]
    for stage in runner.stages_shown():
        assert f"**{stage}**" in [m.value for m in at.markdown]


def test_the_config_changes_and_warnings_are_at_the_top(services, fakes):
    fakes.report = report(config_changes=["qa.critic_min_score: 4 -> 3"], warnings=["can't read the lock: nope"])
    at = open_page(services)
    warnings = [w.value for w in at.warning]
    assert any("qa.critic_min_score: 4 -> 3" in w for w in warnings)
    assert "can't read the lock: nope" in warnings


def test_a_status_failure_shows_its_stderr_and_the_page_still_renders(services, ui_configs, fakes):
    fakes.report, fakes.error = None, "Traceback: the config can't be loaded"
    cfg = ui_configs.load()
    write_record(cfg, "parse", status="failed", error="RuntimeError: boom")
    at = open_page(services)
    assert not at.exception
    assert any("Traceback: the config can't be loaded" in c.value for c in at.code)
    assert any("`chunkeval status` failed" in e.value for e in at.error)
    assert "last run: failed 2026-12-19 10:00: RuntimeError: boom" in [t.value for t in at.text]   # from the progress file
    assert ":gray[not checked]" in shown(at)
    assert len(run_buttons(at)) == len(runner.stages_shown())       # the buttons are still there


def test_status_is_fetched_when_first_shown_and_on_check_again_only(services, fakes):
    at = open_page(services)
    assert len(fakes.fetched) == 1
    at.run()                                                         # the fragment's own refresh
    assert len(fakes.fetched) == 1
    at.button(key="again:default.yaml").click().run()
    assert len(fakes.fetched) == 2


def test_status_is_fetched_again_when_a_stage_that_was_running_ends(services, ui_configs, fakes):
    cfg = ui_configs.load()
    at = AppTest.from_function(page_script, args=(services,), default_timeout=30)
    with locked(cfg, "answer"):
        at.run()
        assert len(fakes.fetched) == 1
        at.run()
        assert len(fakes.fetched) == 1                               # still running: not again
    at.run()
    assert len(fakes.fetched) == 2


def test_the_status_of_an_experiment_off_screen_is_fetched_again_when_its_stage_ends(services, ui_configs, fakes):
    """A stage of A runs, the user switches to B, it ends there, and A is shown again: A's status is fetched again."""
    other = ui_configs.write("other", run_id="exp-b")
    cfg_a = ui_configs.load()
    default, smoke = ui_configs.configs_dir / "default.yaml", other
    at = AppTest.from_function(page_script, args=(services,), default_timeout=30)
    with locked(cfg_a, "answer"):
        at.run()                                                    # A shown while its stage runs: fetched once
        at.selectbox(key="experiment").select("other.yaml").run()   # B shown, A's stage still runs
        assert fakes.fetched == [default, smoke]
    at.run()                                                        # the stage has ended; B is on screen
    assert fakes.fetched == [default, smoke]                        # B's own status is still good
    at.selectbox(key="experiment").select("default.yaml").run()     # back to A: its status is from before the stage
    assert fakes.fetched == [default, smoke, default]


def test_the_wording_of_the_ui_uses_the_report_names():
    """The chunking methods are fixed-size, sentence and section in what the UI writes; `character` and `recursive`
    stay in the config, code and data."""
    for module in (run_page, runner):
        source = Path(module.__file__).read_text(encoding="utf-8").lower()
        assert "recursive" not in source and "character" not in source


def test_a_lock_that_cant_be_read_keeps_the_buttons_off_and_the_page_up(services, monkeypatch):
    def refuse(cfg):
        raise PermissionError("no access")

    monkeypatch.setattr(runner.lock, "probe", refuse)
    monkeypatch.setattr(progress, "probe", refuse)
    at = open_page(services)
    assert not at.exception
    assert all(b.disabled for b in run_buttons(at))
    assert any("the lock can't be read" in w.value for w in at.warning)


# --------------------------------------------------------------------------------------
# Running, progress and logs
# --------------------------------------------------------------------------------------

def test_a_running_stage_shows_its_progress_and_time_left(services, ui_configs):
    cfg = ui_configs.load()
    started = (datetime.now() - timedelta(minutes=10)).isoformat(timespec="seconds")
    write_record(cfg, "answer", status="running", ended=None, started=started, step="answers", done=30, skipped=0,
                 total=100, step_started=started)
    with locked(cfg, "answer"):
        at = open_page(services)
    bar = at.get("progress")[0]
    assert bar.value == 30
    assert bar.text.startswith("answers 30/100, ~") and "left" in bar.text    # 10 min for 30: about 23 min left
    assert ":blue[running]" in shown(at)
    assert any(t.value.startswith("last run: running since") for t in at.text)


def test_a_running_stage_without_a_step_yet_and_without_a_time_left(services, ui_configs):
    cfg = ui_configs.load()
    now = datetime.now().isoformat(timespec="seconds")
    write_record(cfg, "answer", status="running", ended=None, started=now, step="answers", done=0, total=10,
                 step_started=now)
    with locked(cfg, "answer"):
        at = open_page(services)
    assert at.get("progress")[0].text == "answers 0/10, time left not known yet"
    write_record(cfg, "answer", status="running", ended=None, started=now)
    with locked(cfg, "answer"):
        at = open_page(services)
    assert at.get("progress")[0].text == "starting …"


def test_a_killed_stage_shows_as_stopped_not_running(services, ui_configs):
    cfg = ui_configs.load()
    write_record(cfg, "answer", status="running", ended=None, pid=2 ** 22 + 1)
    at = open_page(services)
    assert at.get("progress") == []
    assert any(t.value.startswith("last run: stopped") for t in at.text)


def test_the_stages_own_log_is_shown_in_the_log_expander(services, ui_configs, tmp_path):
    cfg = ui_configs.load()
    log = tmp_path / "parse.log"
    log.write_text("12:00:01 INFO parsed 2 documents\n", encoding="utf-8")
    write_record(cfg, "parse", log=str(log))
    at = open_page(services)
    assert any("parsed 2 documents" in c.value for c in at.code)


def test_the_console_is_shown_when_the_launch_has_no_progress_record_of_its_own(services, ui_configs):
    cfg = ui_configs.load()
    write_launch(cfg, "parse", pid=4242)
    runner.console_path(cfg, "parse").write_text("can't start stage parse: another stage is running\n", encoding="utf-8")
    write_record(cfg, "parse", pid=4000, log="", started="2026-12-19T09:00:00")   # an older run's: not this launch's
    at = open_page(services)
    assert any("can't start stage parse: another stage is running" in c.value for c in at.code)
    assert any("ended without a log or progress file of its own" in c.value for c in at.caption)


def test_a_run_from_a_terminal_after_a_launch_shows_its_own_log_not_the_old_console(services, ui_configs, tmp_path):
    cfg = ui_configs.load()
    write_launch(cfg, "parse", pid=4242)                            # started 10:00, ended without a record
    runner.console_path(cfg, "parse").write_text("the old refusal\n", encoding="utf-8")
    log = tmp_path / "terminal.log"
    log.write_text("12:30:00 INFO parsed in a terminal\n", encoding="utf-8")
    write_record(cfg, "parse", pid=5555, started="2026-12-19T12:00:00", log=str(log))
    at = open_page(services)
    assert any("parsed in a terminal" in c.value for c in at.code)
    assert not any("the old refusal" in c.value for c in at.code)


def test_a_row_follows_the_live_process_when_the_launch_record_is_an_older_ones(services, ui_configs):
    """The new launch's record couldn't be written, so the disk holds the previous launch's (another pid). Once the
    process has its own progress record the row says running, not starting."""
    cfg = ui_configs.load()

    class Alive:
        def poll(self):
            return None

    services.registry.add(runner.Launched(Alive(), "answer", cfg.run_id, os.getpid(), "t", ["x"], "OSError: full"))
    write_launch(cfg, "answer", pid=9999)                           # the previous launch's record
    now = datetime.now().isoformat(timespec="seconds")
    write_record(cfg, "answer", status="running", ended=None, started=now, step="answers", done=1, total=10,
                 step_started=now)                                  # pid: ours, the live process
    with locked(cfg, "answer"):
        at = open_page(services)
    assert ":blue[running]" in shown(at) and ":blue[starting]" not in shown(at)


def test_a_launch_that_has_not_written_its_record_yet_shows_as_starting(services, ui_configs):
    cfg = ui_configs.load()
    live(services.registry, "parse", cfg.run_id, 4242)
    write_launch(cfg, "parse", pid=4242)
    at = open_page(services)
    assert ":blue[starting]" in shown(at)
    assert all(b.disabled for b in run_buttons(at))


def test_another_runs_process_of_the_same_stage_does_not_make_this_row_starting(services, ui_configs):
    cfg = ui_configs.load()
    live(services.registry, "parse", "exp-b", 4242)                 # the same stage name, another experiment
    at = open_page(services)
    assert ":blue[starting]" not in shown(at) and ":blue[running]" not in shown(at)
    assert any("stage parse of run exp-b is running" in w.value for w in at.warning)    # the busy rule still holds


def test_the_old_refusal_is_not_shown_while_the_new_launch_is_starting(services, ui_configs):
    """After Accept: the new launch's record has another pid than the refused record, which is not current any more."""
    cfg = ui_configs.load()
    refuse(cfg)                                                     # pid 4242
    write_launch(cfg, "parse", pid=5555)
    live(services.registry, "parse", cfg.run_id, 5555)
    at = open_page(services)
    assert ":blue[starting]" in shown(at)
    assert REFUSAL not in [c.value for c in at.code]
    assert not any("doesn't come from a start on this screen" in c.value for c in at.caption)
    assert not [b for b in at.button if b.key.startswith("accept:")] and not at.text_input


def test_a_process_that_outlives_the_start_window_without_a_record_is_running_not_starting(services, ui_configs):
    cfg = ui_configs.load()
    refuse(cfg)
    live(services.registry, "parse", cfg.run_id, 5555, seconds_ago=run_page.START_WINDOW + 60)
    at = open_page(services)
    text = shown(at)
    assert ":blue[running]" in text and ":blue[starting]" not in text
    assert run_page.NO_RECORD_NOTE in [t.value for t in at.text]
    assert REFUSAL not in [c.value for c in at.code]                # still the old record: not current
    live(services.registry, "audit", cfg.run_id, 5556, seconds_ago=run_page.START_WINDOW - 20)
    assert ":blue[starting]" in shown(open_page(services))          # within the window it is starting


def test_an_unreadable_record_gets_a_note_that_does_not_claim_it_was_not_written(services, ui_configs, monkeypatch):
    """`progress.read` raises when a record says running and the lock file can't be opened: the record exists, and
    the row, past the start window, must not say that none was written."""
    cfg = ui_configs.load()
    live(services.registry, "parse", cfg.run_id, 5555, seconds_ago=run_page.START_WINDOW + 60)

    def unreadable(cfg, stage):
        raise PermissionError("no access to the lock file")

    monkeypatch.setattr(progress, "read", unreadable)
    at = open_page(services)
    texts = [t.value for t in at.text]
    assert any(t.startswith("can't read the last run: PermissionError") for t in texts)
    assert ":blue[running]" in shown(at)
    note = next(t for t in texts if t.startswith("No progress record"))
    assert note == run_page.NO_RECORD_NOTE
    assert "wasn't written" in note and "can't be read" in note and "has written no progress record" not in note


def test_stopping_wins_over_starting(services, ui_configs, kills):
    cfg = ui_configs.load()
    live(services.registry, "parse", cfg.run_id, os.getpid())       # our own pid, so it "exists" for the stop wait
    services.registry.mark_stopping(os.getpid(), "parse", cfg.run_id)
    try:
        at = open_page(services)
        text = shown(at)
        assert ":orange[stopping…]" in text and ":blue[starting]" not in text
    finally:
        services.registry._stopping.clear()


# --------------------------------------------------------------------------------------
# Starting a stage
# --------------------------------------------------------------------------------------

def test_run_starts_the_stage_with_the_options_set(services, fakes, ui_configs):
    at = open_page(services)
    at.multiselect(key="default.yaml:parse:corpora").select("papers")
    at.number_input(key="default.yaml:parse:limit").set_value(2)
    at.button(key="run:default.yaml:parse").click().run()
    config_file = ui_configs.configs_dir / "default.yaml"
    assert fakes.started == [{"stage": "parse", "run_id": "exp-a", "options": {"corpora": ["papers"], "limit": 2},
                              "argv": ["py", "-m", "chunkeval.cli", "parse", "--config", str(config_file),
                                       "--corpus", "papers", "--limit", "2"]}]
    assert not at.exception


def test_each_stage_offers_only_its_own_options(services):
    at = open_page(services)
    keys = {w.key for kind in (at.multiselect, at.number_input, at.checkbox) for w in kind}
    expected = {f"default.yaml:{stage}:{option}" for stage in runner.stages_shown()
                for option in runner.offered_options(stage)}
    assert keys == expected
    assert not any(k.endswith((":corpus", ":yes", ":dry_run")) for k in keys)
    assert "default.yaml:eval:pilot" in keys


def test_recreate_and_embedders_widgets_reach_the_argv(services, fakes, ui_configs):
    at = open_page(services)
    at.checkbox(key="default.yaml:index:recreate").check()
    at.button(key="run:default.yaml:index").click().run()
    at.multiselect(key="default.yaml:embed:embedders").select("bge_m3")
    at.button(key="run:default.yaml:embed").click().run()
    assert fakes.started[0]["argv"][-1] == "--recreate"
    assert fakes.started[1]["argv"][-2:] == ["--embedder", "bge_m3"]


def test_eval_has_only_estimate_cost_without_an_estimate(services, fakes):
    at = open_page(services)
    assert "run:default.yaml:eval" not in [b.key for b in at.button]
    assert not [b for b in at.button if b.key.startswith("pay:")]
    at.multiselect(key="default.yaml:eval:corpora").select("reports")
    at.button(key="estimate:default.yaml:eval").click().run()
    assert fakes.started[0]["stage"] == "eval"
    assert fakes.started[0]["argv"][-3:] == ["--corpus", "reports", "--dry-run"]
    assert fakes.started[0]["options"] == {"corpora": ["reports"], "dry_run": True}


def test_a_start_that_fails_is_shown(services, fakes):
    fakes.fail_start = OSError("no such interpreter")
    at = open_page(services)
    at.button(key="run:default.yaml:report").click().run()
    assert any("Could not start report: OSError: no such interpreter" in e.value for e in at.error)


# --------------------------------------------------------------------------------------
# The busy rule and Stop
# --------------------------------------------------------------------------------------

def test_every_start_button_is_off_while_the_lock_is_held_and_the_page_says_why(services, ui_configs):
    other = ui_configs.write("other", run_id="exp-b")
    with locked(config.load_config(other), "answer"):
        at = open_page(services)
    assert len(run_buttons(at)) == len(runner.stages_shown())
    assert all(b.disabled for b in run_buttons(at))
    assert "The start buttons are off: stage answer of run exp-b is running." in [w.value for w in at.warning]
    assert not [b for b in at.button if b.key.startswith("stop:")]    # another experiment's stage: no Stop here


def test_the_buttons_are_off_while_a_started_process_lives_and_the_lock_is_free(services, ui_configs):
    cfg = ui_configs.load()

    class Alive:
        def poll(self):
            return None

    services.registry.add(runner.Launched(Alive(), "embed", cfg.run_id, 4242, "t", ["x"]))
    at = open_page(services)
    assert all(b.disabled for b in run_buttons(at))
    assert any("stage embed of run exp-a is running" in w.value for w in at.warning)


def test_a_stop_button_is_in_the_row_of_the_stage_that_holds_the_lock(services, ui_configs, kills):
    cfg = ui_configs.load()
    with locked(cfg, "answer"):
        at = open_page(services)
        stops = [b.key for b in at.button if b.key.startswith("stop:")]
        assert stops == ["stop:default.yaml:answer"]
        assert "run:default.yaml:answer" not in [b.key for b in at.button]      # the row has Stop instead of Run
        at.button(key="stop:default.yaml:answer").click().run()
        assert kills == [(os.getpid(), signal.SIGINT)]                          # SIGINT, and nothing else
        assert any("stopping" in m.value and "orange" in m.value for m in at.markdown)
        assert "stop:default.yaml:answer" not in [b.key for b in at.button]
        assert all(b.disabled for b in run_buttons(at))
        assert any("stopping: waiting for stage answer of run exp-a to end" in w.value for w in at.warning)


def test_a_terminal_stage_shows_stopping_until_its_process_has_exited(services, ui_configs, kills):
    """After Stop the lock is free but the process (here: us, as the lock's holder) hasn't exited: the row says so."""
    cfg = ui_configs.load()
    with locked(cfg, "answer"):
        at = open_page(services)
        at.button(key="stop:default.yaml:answer").click().run()
    at.run()                                                        # lock free, process still there
    assert any("stopping" in m.value and "orange" in m.value for m in at.markdown)
    assert not any(m.value == ":orange[stopped]" for m in at.markdown)
    assert all(b.disabled for b in run_buttons(at))
    assert any("stopping: waiting for the process to exit" in w.value for w in at.warning)


def test_the_moment_a_stopping_stage_empties_the_lock_reads_as_stopping(services, ui_configs):
    """The lock is held and has no details, just before it is released: not "can't be read", and no word on Stop."""
    cfg = ui_configs.load()
    services.registry.mark_stopping(os.getpid(), "answer", cfg.run_id)
    cfg.paths.runs_dir.mkdir(parents=True, exist_ok=True)
    fd = os.open(cfg.paths.runs_dir / LOCK_NAME, os.O_RDWR | os.O_CREAT)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        at = open_page(services)
    finally:
        os.close(fd)
        services.registry._stopping.clear()
    assert not at.exception, at.exception
    assert ":orange[stopping…]" in [m.value for m in at.markdown]
    assert all(b.disabled for b in run_buttons(at))
    assert any("stopping: waiting for the process to exit" in w.value for w in at.warning)
    assert not any("no Stop button" in c.value for c in at.caption)


def test_a_start_the_busy_rule_refuses_at_launch_time_is_said(services, fakes):
    fakes.fail_start = runner.StageBusy("can't start report: stage answer of run exp-b is running")
    at = open_page(services)
    at.button(key="run:default.yaml:report").click().run()
    assert any(e.value == "can't start report: stage answer of run exp-b is running" for e in at.error)


def test_a_started_stage_whose_launch_record_failed_says_so(services, fakes):
    fakes.record_error = "OSError: no space left"
    at = open_page(services)
    at.button(key="run:default.yaml:report").click().run()
    assert any("launch record couldn't be written (OSError: no space left)" in w.value for w in at.warning)


def test_the_page_uses_the_servers_registry_not_a_cache(monkeypatch):
    import sys
    monkeypatch.setattr(sys, "argv", ["app.py", "--config", "configs/smoke.yaml"])
    svc = run_page.default_services()
    assert svc.registry is runner.REGISTRY and svc.default_config.name == "smoke.yaml"


def test_stop_is_not_offered_when_the_locks_details_cant_be_read(services, ui_configs):
    import fcntl
    cfg = ui_configs.load()
    cfg.paths.runs_dir.mkdir(parents=True)
    fd = os.open(cfg.paths.runs_dir / ".lock", os.O_RDWR | os.O_CREAT)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        at = open_page(services)
    finally:
        os.close(fd)
    assert not [b for b in at.button if b.key.startswith("stop:")]
    assert any("details can't be read from the lock file" in w.value for w in at.warning)
    assert any("no Stop button" in c.value for c in at.caption)
    assert all(b.disabled for b in run_buttons(at))


def test_stop_that_the_lock_refuses_is_said(services, ui_configs, kills, monkeypatch):
    cfg = ui_configs.load()
    with locked(cfg, "answer"):
        at = open_page(services)
        monkeypatch.setattr(runner, "stop", lambda cfg, pid, registry: runner.StopResult(False, "process 1 doesn't "
                                                                                              "hold the lock now"))
        at.button(key="stop:default.yaml:answer").click().run()
    assert any("doesn't hold the lock now" in w.value for w in at.warning)
    assert kills == []


# --------------------------------------------------------------------------------------
# An estimate is not a finished evaluation
# --------------------------------------------------------------------------------------

def write_estimate(cfg, written, dry_run=True, over_cap=False):
    path = config.estimate_path(cfg)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"written": written, "run_id": cfg.run_id, "dry_run": dry_run, "cost_usd": 9.1432,
                                "calls": 12345, "max_cost_usd": 20.0, "over_cap": over_cap}), encoding="utf-8")


def test_a_dry_run_shows_as_an_estimate_not_as_done(services, ui_configs):
    cfg = ui_configs.load()
    write_record(cfg, "eval", started="2026-12-19T10:00:00", ended="2026-12-19T10:00:30")
    write_estimate(cfg, "2026-12-19T10:00:20", over_cap=True)
    at = open_page(services)
    texts = [t.value for t in at.text]
    assert "Estimate, nothing was judged: about $9.14 for 12,345 judge calls (cap $20.00), made 2026-12-19 10:00" in texts
    assert "last run: estimate only (dry run), nothing was judged, 2026-12-19 10:00" in texts
    assert not any(t.startswith("last run: done") for t in texts)
    assert any("over the cost cap" in w.value for w in at.warning)


def test_a_real_runs_done_record_stays_done(services, ui_configs):
    cfg = ui_configs.load()
    write_record(cfg, "eval", started="2026-12-19T10:00:00", ended="2026-12-19T10:30:00")
    write_estimate(cfg, "2026-12-19T10:00:20", dry_run=False)
    at = open_page(services)
    texts = [t.value for t in at.text]
    assert any(t.startswith("last run: done 2026-12-19 10:30") for t in texts)
    assert not any("Estimate" in t for t in texts)


def test_an_estimate_written_before_the_record_started_does_not_relabel_it(services, ui_configs):
    cfg = ui_configs.load()
    write_record(cfg, "eval", started="2026-12-19T10:00:00", ended="2026-12-19T10:30:00")
    write_estimate(cfg, "2026-12-19T09:00:00")
    at = open_page(services)
    texts = [t.value for t in at.text]
    assert any(t.startswith("last run: done") for t in texts) and not any("Estimate" in t for t in texts)


# --------------------------------------------------------------------------------------
# The paid run of `eval`: a button that carries the amount, for a current estimate only
# --------------------------------------------------------------------------------------

WRITTEN = "2026-12-19T10:00:20"


def current_eval(ui_configs, whole=False, **estimate):
    """A dry run of `eval` started from this screen, and current: its done record, estimate.json for the config's judge,
    price and cap, and its launch record. By default it covers `papers` with a pilot of 5; `whole`: every corpus, the
    whole sample. Returns (cfg, the paid run's argv)."""
    cfg = ui_configs.load()
    if whole:
        estimate = {"pilot": None, "corpora": ["papers", "reports"], **estimate}
    price = config.judge_price(cfg)
    write_record(cfg, "eval", started="2026-12-19T10:00:00", ended="2026-12-19T10:00:30")
    path = config.estimate_path(cfg)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({
        "written": WRITTEN, "run_id": cfg.run_id, "dry_run": True, "corpora": ["papers"], "pilot": 5, "rows": 10,
        "judge": cfg.llm.judge.model, "price_per_mtok": price.model_dump() if price else None,
        "max_cost_usd": cfg.ragas.max_cost_usd, "over_cap": False, "cached_calls": 0, "calls": 12345,
        "cost_usd": 9.1432, **estimate}), encoding="utf-8")
    paid = ["py", "-m", "chunkeval.cli", "eval", "--config", str(ui_configs.configs_dir / "default.yaml")]
    if not whole:
        paid += ["--corpus", "papers", "--pilot", "5"]
    write_launch(cfg, "eval", pid=os.getpid(), argv=[*paid, "--dry-run"],
                 options={"dry_run": True} if whole else {"corpora": ["papers"], "pilot": 5, "dry_run": True})
    cost = estimate.get("cost_usd", 9.1432)
    return cfg, [*paid, "--confirmed-usd", repr(float(cost))]       # the amount the button shows, which the stage holds to


def pay_buttons(at):
    return [b for b in at.button if b.key.startswith("pay:")]


def test_after_a_current_estimate_the_run_button_carries_the_amount_and_starts_what_was_estimated(services, fakes,
                                                                                                ui_configs):
    cfg, paid = current_eval(ui_configs)
    at = open_page(services)
    (button,) = pay_buttons(at)
    assert button.key == f"pay:default.yaml:eval:{WRITTEN}" and button.label == "Pay about $9.14 and run"
    assert not button.disabled
    texts = [t.value for t in at.text]
    assert "Estimate, nothing was judged: about $9.14 for 12,345 judge calls (cap $100.00), made 2026-12-19 10:00" in texts
    assert any(t.startswith("The estimate covers papers, the first 5 questions of each corpus's sample (pilot)")
               for t in texts)
    bill = next(t for t in texts if t.startswith("The bill can differ from the estimate"))
    assert "ragas.max_cost_usd, $100.00" in bill and "keeps what it paid for" in bill
    assert fakes.started == []                                               # nothing starts without the click
    button.click().run()
    assert fakes.started == [{"stage": "eval", "run_id": "exp-a", "argv": paid, "estimate_written": WRITTEN,
                              "options": {"corpora": ["papers"], "pilot": 5, "confirmed_usd": 9.1432}}]
    assert paid[-2:] == ["--confirmed-usd", "9.1432"]
    assert "--dry-run" not in fakes.started[0]["argv"] and "--accept-config" not in fakes.started[0]["argv"]


def test_the_amount_is_never_cut_off_in_a_narrow_window(services, ui_configs):
    """The row's buttons are in a narrow column, where Streamlit cuts a long label off with "…" unless told to wrap."""
    current_eval(ui_configs)
    at = open_page(services)
    assert pay_buttons(at)[0].proto.wrap and at.button(key="estimate:default.yaml:eval").proto.wrap


def test_the_run_covers_the_estimate_not_the_options_set_after_it(services, fakes, ui_configs):
    cfg, paid = current_eval(ui_configs)
    at = open_page(services)
    at.multiselect(key="default.yaml:eval:corpora").select("reports")
    at.number_input(key="default.yaml:eval:pilot").set_value(50)
    at.run()
    pay_buttons(at)[0].click().run()
    assert fakes.started[0]["argv"] == paid


def test_a_whole_sample_estimate_says_so(services, ui_configs):
    current_eval(ui_configs, pilot=None, corpora=["papers", "reports"])
    at = open_page(services)
    assert "The estimate covers papers, reports, the whole sample; the run covers exactly that, whatever the options " \
           "say now." in [t.value for t in at.text]


@pytest.mark.parametrize("cost, label", [(0.004, "Pay less than $0.01 and run"), (0.0, "Pay less than $0.01 and run"),
                                         (19.5, "Pay about $19.50 and run")])
def test_the_amount_on_the_button(services, ui_configs, cost, label):
    current_eval(ui_configs, cost_usd=cost)
    assert pay_buttons(open_page(services))[0].label == label


def test_zero_calls_for_the_whole_table_say_it_is_complete_and_nothing_is_paid(services, fakes, ui_configs):
    cfg, paid = current_eval(ui_configs, whole=True, calls=0, cost_usd=0.0)
    at = open_page(services)
    (button,) = pay_buttons(at)
    assert button.label == "Run: every judge call is cached"
    text = next(t.value for t in at.text if t.value.startswith("Every judge call of that sample is cached"))
    assert "table is complete" in text and "pays nothing" in text and "one row per setup" in text
    assert not any(t.value.startswith("The bill can differ") for t in at.text)
    button.click().run()
    assert fakes.started[0]["argv"] == paid and fakes.started[0]["estimate_written"] == WRITTEN
    assert paid[-2:] == ["--confirmed-usd", "0.0"] and fakes.started[0]["options"]["confirmed_usd"] == 0.0   # 0 is kept


@pytest.mark.parametrize("what", ["a pilot", "a corpus subset"])
def test_zero_calls_of_part_of_the_table_do_not_claim_it_is_complete(services, fakes, ui_configs, what):
    """A pilot covers its questions only; `--corpus` its corpora, the others come from the cache and are left out of
    the table when a call is missing: `chunkeval status` shows `eval` as partial afterwards."""
    cfg, paid = current_eval(ui_configs, calls=0, cost_usd=0.0)                     # papers, pilot 5
    if what == "a corpus subset":
        current_eval(ui_configs, calls=0, cost_usd=0.0, pilot=None)                 # the estimate has no pilot ...
        write_launch(cfg, "eval", pid=os.getpid(), argv=[*paid[:-2], "--dry-run"],     # ... nor has the dry run's argv
                     options={"corpora": ["papers"], "dry_run": True})
    at = open_page(services)
    texts = [t.value for t in at.text]
    assert not any("table is complete" in t or "full check" in t for t in texts)
    note = next(t for t in texts if t.startswith("Every judge call of what was estimated is cached"))
    assert "pays nothing" in note and "only that part of the table" in note
    (button,) = pay_buttons(at)
    assert button.label == "Run: every judge call is cached"                        # still true of what was estimated


def test_zero_rows_have_nothing_to_evaluate_and_no_run_button(services, ui_configs):
    current_eval(ui_configs, whole=True, calls=0, cost_usd=0.0, rows=0, corpora=[])
    at = open_page(services)
    texts = [t.value for t in at.text]
    assert pay_buttons(at) == []
    assert any(t.startswith("No run button: the estimate covers no row") and "nothing to evaluate" in t for t in texts)
    assert not any("table is complete" in t or "covers no corpus" in t for t in texts)
    assert not at.button(key="estimate:default.yaml:eval").disabled


def test_a_record_with_a_time_zone_does_not_break_the_page(services, ui_configs):
    cfg, _ = current_eval(ui_configs)
    folder = ui_configs.runs_dir / "other-run" / "stages"
    folder.mkdir(parents=True)
    (folder / "chunk.json").write_text(json.dumps({"started": "2026-12-19T11:00:00+00:00"}), encoding="utf-8")
    at = open_page(services)
    assert not at.exception
    assert pay_buttons(at) == []
    assert any("the record of other-run/chunk can't be read" in t.value for t in at.text)


def test_the_reason_fits_the_case_and_nudges_toward_an_estimate_only_where_one_exists(services, ui_configs):
    at = open_page(services)                                                          # a new experiment
    note = next(t.value for t in at.text if t.value.startswith("No run button:"))
    assert "there is no estimate yet" in note and "estimate the cost again" not in note
    cfg = ui_configs.load()
    write_record(cfg, "eval", started="2026-12-19T10:00:00", ended="2026-12-19T10:30:00")      # a real run, done
    write_estimate(cfg, "2026-12-19T10:00:20", dry_run=False)
    note = next(t.value for t in open_page(services).text if t.value.startswith("No run button:"))
    assert "was a real run" in note and "estimating is only needed to run eval again" in note
    assert "estimate the cost again" not in note


def test_a_judge_without_a_price_runs_for_nothing(services, fakes, ui_configs):
    raw_file = ui_configs.configs_dir / "default.yaml"
    raw = yaml.safe_load(raw_file.read_text(encoding="utf-8"))
    raw["llm"]["judge"]["provider"] = "ollama"
    raw_file.write_text(yaml.safe_dump(raw), encoding="utf-8")
    current_eval(ui_configs, price_per_mtok=None, cost_usd=0.0)
    at = open_page(services)
    assert pay_buttons(at)[0].label == "Run: local judge, nothing to pay"
    assert any(t.value == "The judge isn't on OpenAI, so its calls cost nothing." for t in at.text)


def test_no_run_button_over_the_cap(services, ui_configs):
    current_eval(ui_configs, over_cap=True, cost_usd=250.0)
    at = open_page(services)
    assert pay_buttons(at) == []
    assert any("over the cost cap" in w.value for w in at.warning)            # the existing warning stays
    assert any(t.value.startswith("No run button: the estimate is over the cost cap") for t in at.text)
    assert not at.button(key="estimate:default.yaml:eval").disabled           # "Estimate cost" is still there


def test_no_run_button_for_a_stale_estimate_and_the_reason_is_shown(services, ui_configs):
    cfg, _ = current_eval(ui_configs)
    write_record(cfg, "answer", started="2026-12-19T10:05:00", ended="2026-12-19T10:06:00")     # a stage ran since
    at = open_page(services)
    assert pay_buttons(at) == []
    note = next(t.value for t in at.text if t.value.startswith("No run button:"))
    assert "a stage ran since the estimate (exp-a/answer" in note and "estimate the cost again" in note


def test_no_run_button_for_an_estimate_made_in_a_terminal(services, ui_configs):
    cfg, _ = current_eval(ui_configs)
    runner.launch_path(cfg, "eval").unlink()
    at = open_page(services)
    assert pay_buttons(at) == []
    assert any("wasn't started from this screen" in t.value for t in at.text)


def test_no_run_button_while_a_stage_runs(services, ui_configs):
    cfg, _ = current_eval(ui_configs)
    other = ui_configs.write("other", run_id="exp-b")
    with locked(config.load_config(other), "answer"):
        at = open_page(services)
    assert pay_buttons(at) == []
    assert at.button(key="estimate:default.yaml:eval").disabled              # drawn, disabled while busy


def test_no_run_button_while_a_process_started_here_has_no_record_of_its_own_yet(services, ui_configs):
    """The dry run's record isn't current once a new eval was started and has written none."""
    cfg, _ = current_eval(ui_configs)
    live(services.registry, "eval", cfg.run_id, 5555)                       # not the record's pid
    at = open_page(services)
    assert pay_buttons(at) == []
    assert at.button(key="estimate:default.yaml:eval").disabled


def test_no_run_button_for_the_finished_study(services, ui_configs):
    ui_configs.write("study", run_id=runner.READ_ONLY_RUNS[0])
    study = ui_configs.load("study")
    write_record(study, "eval", started="2026-12-19T10:00:00", ended="2026-12-19T10:00:30")
    write_estimate(study, WRITTEN)
    write_launch(study, "eval", pid=os.getpid(), argv=["py", "eval", "--dry-run"])
    at = AppTest.from_function(page_script, args=(services,), default_timeout=30)
    at.query_params["config"] = "study.yaml"
    at.run()
    assert [b.key for b in at.button] == ["again:study.yaml"] and not at.number_input


def test_a_launch_refusal_of_a_paid_eval_is_shown_like_a_busy_one(services, fakes, ui_configs):
    current_eval(ui_configs)
    fakes.fail_start = runner.EvalNotConfirmed("can't start eval: no current estimate: a stage ran since")
    at = open_page(services)
    pay_buttons(at)[0].click().run()
    assert any(e.value == "can't start eval: no current estimate: a stage ran since" for e in at.error)


def test_the_pilot_widget_reaches_the_dry_runs_argv(services, fakes, ui_configs):
    at = open_page(services)
    pilot = at.number_input(key="default.yaml:eval:pilot")
    assert pilot.label == "Pilot: questions per corpus (none: the whole sample)" and pilot.value is None
    assert "a later full run reuses what the pilot paid for" in pilot.help
    pilot.set_value(7)
    at.multiselect(key="default.yaml:eval:corpora").select("reports")
    at.button(key="estimate:default.yaml:eval").click().run()
    config_file = ui_configs.configs_dir / "default.yaml"
    assert fakes.started == [{"stage": "eval", "run_id": "exp-a", "options": {"corpora": ["reports"], "pilot": 7, "dry_run": True},
                              "argv": ["py", "-m", "chunkeval.cli", "eval", "--config", str(config_file),
                                       "--corpus", "reports", "--pilot", "7", "--dry-run"]}]


def test_a_paid_eval_that_was_refused_offers_an_estimate_not_a_paid_run(services, fakes, ui_configs):
    cfg = ui_configs.load()
    refuse(cfg, "eval")
    paid = write_launch(cfg, "eval", pid=4242, argv=["py", "-m", "chunkeval.cli", "eval", "--config", config_file(cfg),
                                                      "--corpus", "papers", "--pilot", "5"],
                        options={"corpora": ["papers"], "pilot": 5})
    at = open_page(services)
    accept = at.button(key="accept:default.yaml:eval")
    assert accept.label == "Accept the change and estimate again"
    assert not [b for b in at.button if b.label == "Accept the change and run again"]
    accept.click().run()
    assert fakes.started == [{"stage": "eval", "run_id": "exp-a", "argv": [*paid, "--dry-run", "--accept-config"],
                              "options": {"corpora": ["papers"], "pilot": 5, "dry_run": True}}]
    assert "estimate_written" not in fakes.started[0]                        # no paid run was asked for


def test_accept_after_a_refused_paid_eval_records_no_amount(services, fakes, ui_configs):
    """The refused paid run had `--confirmed-usd`; the dry run that accepts has no amount in its argv, so its launch
    record's options must not claim one either."""
    cfg = ui_configs.load()
    refuse(cfg, "eval")
    write_launch(cfg, "eval", pid=4242, argv=["py", "eval", "--config", config_file(cfg), "--corpus", "papers",
                                              "--confirmed-usd", "9.1432"],
                 options={"corpora": ["papers"], "confirmed_usd": 9.1432})
    open_page(services).button(key="accept:default.yaml:eval").click().run()
    (started,) = fakes.started
    assert started["argv"] == ["py", "eval", "--config", config_file(cfg), "--corpus", "papers", "--dry-run", "--accept-config"]
    assert started["options"] == {"corpora": ["papers"], "dry_run": True}             # no confirmed_usd


def test_a_refused_dry_run_is_not_asked_for_twice(services, fakes, ui_configs):
    cfg = ui_configs.load()
    refuse(cfg, "eval")
    argv = write_launch(cfg, "eval", pid=4242, argv=["py", "eval", "--config", config_file(cfg), "--dry-run"],
                        options={"dry_run": True})
    open_page(services).button(key="accept:default.yaml:eval").click().run()
    assert fakes.started[0]["argv"] == [*argv, "--accept-config"]


def test_other_stages_keep_accept_and_run_again(services, ui_configs):
    cfg = ui_configs.load()
    refuse(cfg)
    write_launch(cfg, "parse", pid=4242)
    assert open_page(services).button(key="accept:default.yaml:parse").label == "Accept the change and run again"


# --------------------------------------------------------------------------------------
# A refused stage
# --------------------------------------------------------------------------------------

REFUSAL = ("parse refused: the config differs from the one run exp-a recorded:\n"
           "    embedding.cache_dir: 'data/embeddings' -> null\n"
           "The folder data/parsed was built by run full_data-v1.0\n    parsing.heading_levels: 'font_size' -> 'flat'")


def refuse(cfg, stage="parse", pid=4242):
    write_record(cfg, stage, status="refused", pid=pid, error=REFUSAL)


def test_a_refused_stage_shows_the_guards_text_and_both_choices(services, ui_configs):
    cfg = ui_configs.load()
    refuse(cfg)
    write_launch(cfg, "parse", pid=4242)
    at = open_page(services)
    assert REFUSAL in [c.value for c in at.code]                      # as it is, in monospace
    assert "accept:default.yaml:parse" in [b.key for b in at.button]
    assert [b.label for b in at.button if b.label == "Start a new experiment"]
    assert at.text_input(key="name:default.yaml:parse")
    assert any("A new data folder starts empty, so every stage runs again from parse, unless what is still valid is "
               "copied into it." in c.value for c in at.caption)


def test_accept_runs_the_refused_launch_again_with_accept_config(services, fakes, ui_configs):
    cfg = ui_configs.load()
    refuse(cfg)
    argv = write_launch(cfg, "parse", pid=4242)
    at = open_page(services)
    at.button(key="accept:default.yaml:parse").click().run()
    assert fakes.started == [{"stage": "parse", "run_id": "exp-a", "argv": argv + ["--accept-config"],
                              "options": {"limit": 2}}]


def test_accept_is_not_offered_when_the_refusal_is_not_the_launch_on_record(services, ui_configs):
    cfg = ui_configs.load()
    refuse(cfg, pid=4242)
    write_launch(cfg, "parse", pid=9999)                              # another launch since
    at = open_page(services)
    assert "accept:default.yaml:parse" not in [b.key for b in at.button]
    assert any("Run the stage from here once more to get the choice" in c.value for c in at.caption)
    assert REFUSAL in [c.value for c in at.code]
    assert at.text_input(key="name:default.yaml:parse")               # a new experiment is still possible


def test_accept_is_not_offered_for_a_refusal_from_a_terminal(services, ui_configs):
    cfg = ui_configs.load()
    refuse(cfg)                                                       # no launch record at all
    at = open_page(services)
    assert "accept:default.yaml:parse" not in [b.key for b in at.button]


def test_accept_is_off_while_a_stage_runs(services, ui_configs):
    cfg = ui_configs.load()
    other = ui_configs.write("other", run_id="exp-b")
    refuse(cfg)
    write_launch(cfg, "parse", pid=4242)
    with locked(config.load_config(other), "answer"):
        at = open_page(services)
    assert at.button(key="accept:default.yaml:parse").disabled


@pytest.mark.parametrize("stage, own", [("parse", True), ("chunk", True), ("embed", True), ("filter-qa", True),
                                        ("index", False), ("retrieve", False), ("answer", False), ("eval", False)])
def test_the_data_folder_checkbox_is_on_for_the_stages_with_a_data_guard(services, ui_configs, stage, own):
    cfg = ui_configs.load()
    refuse(cfg, stage)
    at = open_page(services)
    assert at.checkbox(key=f"own:default.yaml:{stage}").value is own
    assert (cli.STAGES[stage].data_guard is not None) is own


def submit(at, stage, name, own=None):
    at.text_input(key=f"name:default.yaml:{stage}").set_value(name)
    if own is not None:
        at.checkbox(key=f"own:default.yaml:{stage}").set_value(own)
    at.button(key="save:default.yaml:" + stage).click().run()


def test_a_new_experiment_is_written_and_selected(services, ui_configs):
    cfg = ui_configs.load()
    refuse(cfg)
    at = open_page(services)
    submit(at, "parse", "size512-v1.0")
    assert not at.exception, at.exception
    made = ui_configs.configs_dir / "size512-v1.0.yaml"
    assert yaml.safe_load(made.read_text(encoding="utf-8")) == {
        "extends": "default.yaml", "run_id": "size512-v1.0", "paths": {"data_dir": "data/size512-v1.0"}}
    assert at.selectbox(key="experiment").value == "size512-v1.0.yaml"       # the selector switched to it
    assert at.query_params["config"] == "size512-v1.0.yaml"
    assert "run:size512-v1.0.yaml:parse" in [b.key for b in at.button]


def test_a_new_experiment_without_the_checkbox_has_no_data_dir(services, ui_configs):
    refuse(ui_configs.load(), "retrieve")
    at = open_page(services)
    submit(at, "retrieve", "hybrid")
    assert yaml.safe_load((ui_configs.configs_dir / "hybrid.yaml").read_text(encoding="utf-8")) == {
        "extends": "default.yaml", "run_id": "hybrid"}


@pytest.mark.parametrize("name, message", [("1bad", "isn't allowed"), ("exp a", "isn't allowed"),
                                           ("default", "default.yaml exists"), ("smoke-id", "smoke.yaml has the run_id smoke-id"),
                                           ("exp-a", "run folder")])
def test_a_new_experiment_that_is_refused_says_why_and_writes_nothing(services, ui_configs, name, message):
    refuse(ui_configs.load())
    ui_configs.write("smoke", run_id="smoke-id")
    before = sorted(p.name for p in ui_configs.configs_dir.iterdir())
    at = open_page(services)
    submit(at, "parse", name)
    assert any(message in plain(e.value) for e in at.error)
    assert sorted(p.name for p in ui_configs.configs_dir.iterdir()) == before
    assert at.selectbox(key="experiment").value == "default.yaml"


def test_a_new_experiment_is_refused_for_an_existing_run_folder_or_data_folder(services, ui_configs, tmp_path):
    refuse(ui_configs.load())
    (ui_configs.runs_dir / "has-runs").mkdir(parents=True)
    (tmp_path / "data_root" / "has-data").mkdir(parents=True)
    at = open_page(services)
    submit(at, "parse", "has-runs")
    assert any("run folder" in e.value for e in at.error)
    submit(at, "parse", "has-data")
    assert any("data folder" in e.value for e in at.error)
    assert sorted(p.name for p in ui_configs.configs_dir.iterdir()) == ["default.yaml"]


@pytest.fixture
def study_data(services, ui_configs, tmp_path) -> Source:
    """default.yaml with PDFs and, in its data folder, parsed documents and questions to copy, and a refused parse."""
    made = Source(ui_configs, tmp_path)
    refuse(made.cfg)
    return made


def test_the_new_experiment_form_copies_by_default_and_says_what_on_the_new_experiment(services, study_data, fakes):
    at = open_page(services)
    box = at.checkbox(key="copy:default.yaml:parse")
    assert box.label == reuse.LABEL and box.value and "Counts only with a data folder of its own" in box.help
    submit(at, "parse", "apart")
    assert not at.exception, at.exception
    assert at.selectbox(key="experiment").value == "apart.yaml"
    (success,) = at.success
    assert success.value.startswith("Wrote `") and "apart.yaml`." in success.value
    (said,) = copy_said(at)
    assert "\n- papers: 2 of 2 documents, 4 generated and 2 kept questions" in said
    assert not any("apart" in w.value or "Copied" in w.value for w in at.warning)           # not a warning
    assert (study_data.root / "apart" / "qa" / "filtered.jsonl").exists()
    at.run()
    assert copy_said(at) == [said]                                             # the 2 s refresh keeps it
    at.selectbox(key="experiment").set_value("default.yaml")
    at.run()
    assert not at.success and copy_said(at) == []
    at.selectbox(key="experiment").set_value("apart.yaml")
    at.run()
    assert not at.success and copy_said(at) == []                              # it doesn't come back


def test_the_message_of_a_new_experiment_goes_when_a_stage_is_started(services, study_data, fakes):
    at = open_page(services)
    submit(at, "parse", "apart")
    assert copy_said(at)
    at.button(key="run:apart.yaml:parse").click().run()
    assert [s["stage"] for s in fakes.started] == ["parse"]
    at.run()
    assert not at.success and copy_said(at) == []


@pytest.mark.parametrize("own, copy", [(True, False), (False, True)])
def test_the_new_experiment_form_copies_nothing_without_the_tick_or_a_folder(services, study_data, own, copy):
    at = open_page(services)
    at.checkbox(key="copy:default.yaml:parse").set_value(copy)
    submit(at, "parse", "apart", own=own)
    assert at.selectbox(key="experiment").value == "apart.yaml" and not study_data.root.exists()
    assert not at.success and copy_said(at) == []


def test_the_new_experiment_form_is_refused_while_a_stage_writes_the_source(services, study_data):
    at = open_page(services)
    with stage_lock(study_data.cfg, "parse"):
        submit(at, "parse", "apart")
    assert any("stage parse of run exp-a is running" in e.value for e in at.error)
    assert sorted(p.name for p in services.configs_dir.iterdir()) == ["default.yaml"]
    assert at.selectbox(key="experiment").value == "default.yaml" and not study_data.root.exists()


@pytest.mark.parametrize("error", [None, OSError("No space left on device")])
def test_a_click_elsewhere_while_the_form_copies_shows_the_running_save_and_then_how_it_ended(
        services, study_data, app, slow_copy, error):
    copy = slow_copy(error)
    submit(app, "parse", "apart")                                   # app.py starts on the Run screen
    at = go_to(app, "Setup")                                        # while the save is still running
    head, said = sidebar_says(at)
    assert head == "Saving" and "apart: copying what is still valid" in said
    (poll,) = polls(at)
    copy.end()
    tick(at, poll)                                                  # no click
    head, said = sidebar_says(at)
    assert polls(at) == []
    if error is None:
        assert head == "Saved" and "apart.yaml" in said and "It is selected now." in said
        assert at.selectbox(key="experiment").value == "apart.yaml"
        go_to(at, "Run")
        assert at.success[0].value.endswith("apart.yaml`.") and copy_said(at)
    else:
        assert head == "Not saved" and "No space left on device" in said
        assert at.selectbox(key="experiment").value == "default.yaml"
        assert sorted(p.name for p in services.configs_dir.iterdir()) == ["default.yaml"]
        go_to(at, "Run")
        assert any("No space left on device" in e.value for e in at.error)


def plain(value: str) -> str:
    """A text of the page without Markdown's escapes."""
    return re.sub(r"\\(.)", r"\1", value)


def refused_save(at) -> list[str]:
    return [e.value for e in at.error if "so nothing was saved" in e.value or "is running, and it writes" in e.value]


def test_why_the_form_didnt_save_stays_until_something_else_is_asked(services, study_data, ui_configs, fakes):
    ui_configs.write("other", run_id="exp-b")
    at = open_page(services)
    with stage_lock(study_data.cfg, "parse"):
        submit(at, "parse", "apart")
    (why,) = refused_save(at)
    assert "stage parse of run exp-a is running" in why
    (live,) = [f for f, every in auto_reruns(at).items() if every == run_page.REFRESH_SECONDS]
    for _ in range(2):
        tick(at, live)                                              # the refresh, which redraws the live part
        assert refused_save(at) == [why]
    at.run()
    assert refused_save(at) == [why]

    at.selectbox(key="experiment").set_value("other.yaml")          # another experiment is shown
    at.run()
    assert refused_save(at) == []
    at.selectbox(key="experiment").set_value("default.yaml")
    at.run()
    assert refused_save(at) == []

    with stage_lock(study_data.cfg, "parse"):
        submit(at, "parse", "apart")
    assert refused_save(at) == [why]
    at.run()                                                        # the stage is over: its Run button is back
    assert refused_save(at) == [why]
    at.button(key="run:default.yaml:parse").click().run()           # a stage is started
    assert [s["stage"] for s in fakes.started] == ["parse"]
    at.run()
    assert refused_save(at) == []

    with stage_lock(study_data.cfg, "parse"):
        submit(at, "parse", "apart")
    assert refused_save(at) == [why]
    submit(at, "parse", "apart")                                    # submitted again, and now it can be saved
    assert refused_save(at) == [] and at.selectbox(key="experiment").value == "apart.yaml"


def in_order(node):
    """Every element of the page, top to bottom."""
    for child in getattr(node, "children", {}).values():
        yield child
        yield from in_order(child)


def critic_warnings(at):
    return [w.value for w in at.warning if "critic's minimum score" in w.value]



@pytest.mark.parametrize("stage", ["parse", "chunk"])
def test_why_a_form_didnt_save_is_under_that_form_only(services, ui_configs, stage):
    cfg = ui_configs.load()
    refuse(cfg, "parse")
    refuse(cfg, "chunk", pid=4243)
    at = open_page(services)
    submit(at, stage, "bad name")
    elements = list(in_order(at._tree))
    (why,) = [i for i, e in enumerate(elements) if e.type == "error" and "'bad name' isn't allowed" in e.value]
    names = {e.key.rsplit(":", 1)[1]: i for i, e in enumerate(elements)
             if e.type == "text_input" and e.key.startswith("name:")}
    assert names["parse"] < names["chunk"]
    assert (names["parse"] < why < names["chunk"]) if stage == "parse" else (names["chunk"] < why)


def test_why_a_form_didnt_save_reads_no_markdown(services, ui_configs):
    refuse(ui_configs.load())
    at = open_page(services)
    submit(at, "parse", "a_b*c")
    assert any("the name 'a\\_b\\*c' isn't allowed" in e.value for e in at.error)


def test_a_submit_drops_the_last_saves_message_before_it_is_drawn(services, study_data, slow_copy):
    at = open_page(services)
    submit(at, "parse", "apart")
    assert at.success and copy_said(at)
    refuse(config.load_config(services.configs_dir / "apart.yaml"))
    at.run()
    assert at.success                                               # still there, above the new experiment's form
    copy = slow_copy()                                              # the next save's copy is still running
    at.text_input(key="name:apart.yaml:parse").set_value("second")
    at.button(key="save:apart.yaml:parse").click().run()
    assert not at.exception, at.exception
    assert not at.success and copy_said(at) == []
    copy.end()


# --------------------------------------------------------------------------------------
# The warning before `eval` for a collection the critic wasn't tried on
# --------------------------------------------------------------------------------------

def test_a_new_collection_is_warned_of_in_the_eval_row_above_the_estimate(services, ui_configs):
    current_eval(ui_configs)
    new_subject(ui_configs)
    at = open_page(services)
    assert not at.exception, at.exception
    elements = list(in_order(at._tree))
    (warned,) = [i for i, e in enumerate(elements) if e.type == "warning" and "critic's minimum score" in e.value]
    rows = [i for i, e in enumerate(elements) if e.type == "markdown" and re.fullmatch(r"\*\*[a-z-]+\*\*", e.value)]
    assert elements[max(i for i in rows if i < warned)].value == "**eval**"
    below = [e.value for e in elements[warned:] if e.type == "text"]
    assert below[0].startswith("Estimate, nothing was judged")
    assert below[1].startswith("The estimate covers ")
    assert "0 of 2 questions labelled" in elements[warned].value


def test_the_warning_goes_on_the_next_draw_after_the_last_label(services, ui_configs):
    cfg = new_subject(ui_configs)
    first, second = sample_of(cfg).items
    labelling.save(labelling.labels_path(cfg), first.key, labelling.GOOD, "")
    at = open_page(services)
    (warning,) = critic_warnings(at)
    assert "1 of 2 questions labelled" in warning and at.main.get("page_link")
    labelling.save(labelling.labels_path(cfg), second.key, labelling.BAD, "")
    at.run()
    assert not at.exception and critic_warnings(at) == [] and not at.main.get("page_link")


def test_the_warning_changes_neither_button_nor_what_it_starts(services, fakes, ui_configs):
    current_eval(ui_configs)

    def estimate_and_pay():
        at = open_page(services)
        buttons = [(b.key, b.label, b.disabled) for b in at.button if b.key.startswith(("estimate:", "pay:"))]
        warned = bool(critic_warnings(at))
        fakes.started.clear()
        at.button(key="estimate:default.yaml:eval").click().run()
        pay_buttons(at)[0].click().run()
        return warned, buttons, list(fakes.started)

    warned, buttons, started = estimate_and_pay()
    assert not warned and [disabled for _, _, disabled in buttons] == [False, False] and len(started) == 2
    new_subject(ui_configs)
    assert estimate_and_pay() == (True, buttons, started)


def test_the_warning_shows_while_a_stage_runs(services, ui_configs):
    cfg = new_subject(ui_configs)
    with locked(cfg, "answer"):
        at = open_page(services)
    assert at.button(key="estimate:default.yaml:eval").disabled and len(critic_warnings(at)) == 1


def test_only_the_experiment_of_a_new_collection_is_warned(services, ui_configs):
    ui_configs.write("other", run_id="exp-b")
    new_subject(ui_configs, "other")
    at = open_page(services)                                # default.yaml has the shipped prompts, and no sample
    assert critic_warnings(at) == [] and not at.main.get("page_link")
    at.selectbox(key="experiment").select("other.yaml").run()
    assert len(critic_warnings(at)) == 1


def test_a_read_only_run_is_not_warned(services, ui_configs):
    ui_configs.write("study", run_id=runner.READ_ONLY_RUNS[0])
    new_subject(ui_configs, "study")
    new_subject(ui_configs)
    at = open_page(services)
    assert len(critic_warnings(at)) == 1
    at.selectbox(key="experiment").select("study.yaml").run()
    assert not at.exception and critic_warnings(at) == [] and not at.main.get("page_link")


def test_the_warning_links_to_the_labelling_of_the_experiment_when_there_is_something_to_label(services, ui_configs):
    ui_configs.write("other", run_id="exp-b")
    cfg = new_subject(ui_configs, "other")
    at = AppTest.from_function(page_script, args=(services,), default_timeout=30)
    at.query_params["config"] = "other.yaml"
    at.run()
    [link] = at.main.get("page_link")
    assert (link.proto.label, link.proto.page, link.proto.external) == ("Label the sample", "questions", False)
    assert link.proto.icon == ":material/arrow_forward:"            # else nobody sees that it is a link
    assert parse_qs(link.proto.query_string) == {"config": ["other.yaml"], "view": ["label"]}
    kinds = [e.type for e in in_order(at._tree)]
    assert kinds[kinds.index("page_link") - 1] == "warning"
    labelling.sample_path(cfg).unlink()
    at.run()
    (warning,) = critic_warnings(at)
    assert "No sample to label" in warning and not at.main.get("page_link")


# --------------------------------------------------------------------------------------
# The finished study is read-only
# --------------------------------------------------------------------------------------

def test_the_finished_study_has_no_buttons_no_widgets_and_gets_nothing_written(services, ui_configs, fakes, kills):
    ui_configs.write("study", run_id=runner.READ_ONLY_RUNS[0])
    study = ui_configs.load("study")
    refuse(study)
    write_launch(study, "parse", pid=4242)
    write_record(study, "eval", started="2026-12-19T10:00:00", ended="2026-12-19T10:00:30")
    write_estimate(study, "2026-12-19T10:00:20")
    fakes.report = report(run_id=study.run_id, chunk=("unknown", "not checked", ["nothing recorded how it was made"]))
    ui_dir_before = sorted(p for p in (ui_configs.runs_dir / study.run_id).rglob("*"))
    at = AppTest.from_function(page_script, args=(services,), default_timeout=30)
    at.query_params["config"] = "study.yaml"
    with locked(study, "answer"):
        at.run()
    assert not at.exception
    assert [b.key for b in at.button] == ["again:study.yaml"]          # no Run, Estimate, Stop, Accept or Start
    assert not at.multiselect and not at.number_input and not at.checkbox and not at.text_input
    text = shown(at)
    assert "finished study and is read-only" in text and "docs/ui.md" in text
    assert "a new experiment on the Setup screen" in text
    assert "nothing recorded how it was made" in [t.value for t in at.text]    # state, details, last runs still show
    assert REFUSAL in [c.value for c in at.code]
    assert any(t.startswith("Estimate, nothing was judged") for t in [t.value for t in at.text])
    assert not at.warning or not any("start buttons are off" in w.value for w in at.warning)
    assert sorted((ui_configs.runs_dir / study.run_id).rglob("*")) == ui_dir_before
    assert not (ui_configs.runs_dir / study.run_id / "ui" / "x").exists()
    assert fakes.started == [] and kills == []


def test_the_finished_study_never_gets_a_ui_folder(services, ui_configs):
    ui_configs.write("study", run_id=runner.READ_ONLY_RUNS[0])
    at = AppTest.from_function(page_script, args=(services,), default_timeout=30)
    at.query_params["config"] = "study.yaml"
    at.run()
    at.button(key="again:study.yaml").click().run()
    assert not (ui_configs.runs_dir / runner.READ_ONLY_RUNS[0]).exists()


# --------------------------------------------------------------------------------------
# The stages that would write into the finished study's data are locked
# --------------------------------------------------------------------------------------

LOCKED = ["parse", "chunk", "embed", "index", "gen-qa", "filter-qa"]


@pytest.fixture
def study(tmp_path, monkeypatch) -> Path:
    folder = tmp_path / "study_data"
    monkeypatch.setattr(runner, "STUDY_DATA_DIR", folder)
    return folder


def on_study_data(ui_configs, study=None, **weaviate):
    """default.yaml rewritten: on the study's data folder (`study`), and/or with these weaviate settings."""
    path = ui_configs.configs_dir / "default.yaml"
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if study:
        raw["paths"]["data_dir"] = str(study)
    raw["weaviate"].update(weaviate)
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    return ui_configs.load()


def stage_widgets(at, stage):
    """The keys of the start buttons, Accept and option widgets of a stage's row."""
    found = [b.key for b in at.button] + [w.key for kind in (at.multiselect, at.number_input, at.checkbox)
                                          for w in kind]
    return [k for k in found if k in (f"run:default.yaml:{stage}", f"accept:default.yaml:{stage}",
                                      f"estimate:default.yaml:{stage}") or k.startswith(f"default.yaml:{stage}:")]


def test_the_locked_stages_have_no_run_option_or_accept_and_the_page_says_why(services, ui_configs, study, fakes):
    on_study_data(ui_configs, study)
    at = open_page(services)
    assert not at.exception, at.exception
    for stage in LOCKED:
        assert stage_widgets(at, stage) == [], stage
    for stage in ("audit", "retrieve", "answer", "report"):
        assert f"run:default.yaml:{stage}" in stage_widgets(at, stage)
    assert "estimate:default.yaml:eval" in stage_widgets(at, "eval")
    assert "default.yaml:retrieve:corpora" in stage_widgets(at, "retrieve")
    assert "default.yaml:answer:corpora" in stage_widgets(at, "answer")
    assert [t.value for t in at.text].count("locked") == len(LOCKED)
    (note,) = [w.value for w in at.warning if "Locked here" in w.value]
    assert "**parse, chunk, embed, index, gen-qa, filter-qa**: the data folder is the finished study's (`data/`)." in note
    assert "The stages with a Run button work on the study's data as it is." in note
    assert "To build other data, make an experiment with a data folder of its own on the Setup screen." in note
    assert len(fakes.fetched) == 1 and ":gray[missing]" in shown(at)        # states, details and logs as ever


def test_an_experiment_with_its_own_data_folder_has_no_lock(services, study):
    at = open_page(services)
    assert not any("Locked here" in w.value for w in at.warning) and "locked" not in [t.value for t in at.text]
    for stage in LOCKED:
        assert f"run:default.yaml:{stage}" in stage_widgets(at, stage)


def test_an_empty_namespace_locks_only_index(services, ui_configs, study):
    on_study_data(ui_configs, namespace="")
    at = open_page(services)
    assert stage_widgets(at, "index") == [] and "run:default.yaml:parse" in stage_widgets(at, "parse")
    (note,) = [w.value for w in at.warning if "Locked here" in w.value]
    assert "**index**: with an empty `weaviate.namespace`" in note and "parse" not in note


@pytest.mark.parametrize("stage", ["parse", "filter-qa"])
def test_a_refused_locked_stage_offers_a_new_experiment_but_no_accept(services, ui_configs, study, fakes, stage):
    cfg = on_study_data(ui_configs, study)
    refuse(cfg, stage)
    write_launch(cfg, stage, pid=4242)
    at = open_page(services)
    assert REFUSAL in [c.value for c in at.code]
    assert stage_widgets(at, stage) == []
    assert not any("Run the stage from here once more" in c.value for c in at.caption)
    assert at.text_input(key=f"name:default.yaml:{stage}")
    assert [b.label for b in at.button if b.label == "Start a new experiment"]
    assert fakes.started == []


def test_a_refused_stage_that_is_not_locked_keeps_accept_on_the_studys_data(services, ui_configs, study, fakes):
    cfg = on_study_data(ui_configs, study)
    for stage in ("retrieve", "eval"):
        refuse(cfg, stage)
        write_launch(cfg, stage, pid=4242)
    at = open_page(services)
    assert at.button(key="accept:default.yaml:retrieve").label == "Accept the change and run again"
    assert at.button(key="accept:default.yaml:eval").label == "Accept the change and estimate again"


def test_stop_is_still_offered_when_a_locked_stage_runs(services, ui_configs, study, kills):
    cfg = on_study_data(ui_configs, study)
    write_record(cfg, "index", status="running", ended=None)
    with locked(cfg, "index"):
        at = open_page(services)
    assert at.button(key="stop:default.yaml:index")
    assert [t.value for t in at.text].count("locked") == len(LOCKED) - 1
    assert stage_widgets(at, "index") == []


# --------------------------------------------------------------------------------------
# The entry point
# --------------------------------------------------------------------------------------

def test_the_app_registers_the_run_page(services, world, monkeypatch):
    monkeypatch.setattr(run_page, "default_services", lambda: services)
    monkeypatch.setattr(system_panel, "default_world", lambda: world)       # the sidebar's system check: no real service
    at = AppTest.from_file(str(Path(run_page.__file__).with_name("app.py")), default_timeout=30).run()
    assert not at.exception, at.exception
    assert [t.value for t in at.title] == ["Run"]
    assert at.selectbox(key="experiment").value == "default.yaml"


def test_a_retrieve_that_would_replace_the_studys_question_vectors_has_no_run_button(services, ui_configs, study):
    cfg = on_study_data(ui_configs, study)
    (study / "qa").mkdir(parents=True)
    (study / "qa" / "filtered.jsonl").write_text(json.dumps({
        "id": "d:0", "doc_id": "d", "corpus": "papers", "unit_id": "0", "question": "Q?", "answer": "A.",
        "question_type": "factoid", "evidence": []}) + "\n", encoding="utf-8")
    path = cfg.embedding_cache_dir / "queries" / "bge_m3" / "papers.npy"
    path.parent.mkdir(parents=True)
    path.write_bytes(b"vectors")
    path.with_suffix(".json").write_text('{"settings": {}, "questions_sha256": ""}', encoding="utf-8")
    at = open_page(services)
    assert not at.exception, at.exception
    assert stage_widgets(at, "retrieve") == [] and "run:default.yaml:answer" in stage_widgets(at, "answer")
    (note,) = [w.value for w in at.warning if "Locked here" in w.value]
    assert "**retrieve**: it would replace the finished study's cached question vectors" in note


# --------------------------------------------------------------------------------------
# Another config with the same run_id
# --------------------------------------------------------------------------------------

def other_config(ui_configs) -> str:
    """A second config of run exp-a, which shares its launch records."""
    return str(ui_configs.write("other"))


def test_the_refused_command_of_another_config_is_not_offered(services, fakes, ui_configs):
    cfg = ui_configs.load()
    other = other_config(ui_configs)
    refuse(cfg)
    write_launch(cfg, "parse", pid=4242, argv=["py", "-m", "chunkeval.cli", "parse", "--config", other])
    at = open_page(services)
    assert "accept:default.yaml:parse" not in [b.key for b in at.button]
    (caption,) = [c.value for c in at.caption if "another config with the same run_id" in c.value]
    assert "other.yaml" in caption
    assert at.text_input(key="name:default.yaml:parse") and fakes.started == []


def test_no_paid_run_from_an_estimate_of_another_config(services, fakes, ui_configs):
    cfg, _ = current_eval(ui_configs)
    assert pay_buttons(open_page(services))                             # the estimate is this config's: offered
    write_launch(cfg, "eval", pid=os.getpid(), options={"dry_run": True},
                 argv=["py", "-m", "chunkeval.cli", "eval", "--config", other_config(ui_configs), "--dry-run"])
    at = open_page(services)
    assert pay_buttons(at) == []
    assert any("No run button: the estimate was made with" in t.value and "other.yaml" in t.value for t in at.text)


# --------------------------------------------------------------------------------------
# A new experiment that can't be written
# --------------------------------------------------------------------------------------

@pytest.mark.parametrize("name, text", [("a" * 300, "File name too long"), ("full-disk", "No space left")])
def test_a_new_experiment_that_cant_be_written_shows_an_error(services, ui_configs, monkeypatch, name, text):
    cfg = ui_configs.load()
    refuse(cfg)

    def open_full(*args, **kwargs):
        if str(args[0]).endswith("full-disk.yaml"):
            raise OSError(28, "No space left on device")
        return open(*args, **kwargs)

    monkeypatch.setattr(runner, "open", open_full, raising=False)
    at = open_page(services)
    submit(at, "parse", name)
    assert not at.exception, at.exception
    assert any(text in e.value for e in at.error)
    assert [p.name for p in ui_configs.configs_dir.iterdir()] == ["default.yaml"]


# --------------------------------------------------------------------------------------
# What the note says to do, for each reason
# --------------------------------------------------------------------------------------

STUDY_DATA_WAY = ("The stages with a Run button work on the study's data as it is. To build other data, make an "
                  "experiment with a data folder of its own on the Setup screen.")


def locked_note(services, ui_configs, study, data_dir=None, namespace=None, cache=False, record=None) -> str:
    """The note of default.yaml: on the study's data folder or `data_dir` of its own, with `namespace`, with the
    study's vector `cache`, and with `record` as the study's record of the cached question vectors."""
    path = ui_configs.configs_dir / "default.yaml"
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    raw["paths"]["data_dir"] = str(data_dir or study)
    if namespace is not None:
        raw["weaviate"]["namespace"] = namespace
    if cache:
        raw["embedding"]["cache_dir"] = str(study / "embeddings")
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    if record is not None:
        questions = ui_configs.load().paths.data_dir / "qa" / "filtered.jsonl"
        questions.parent.mkdir(parents=True, exist_ok=True)
        questions.write_text(json.dumps({"id": "d:0", "doc_id": "d", "corpus": "papers", "unit_id": "0",
                                         "question": "Q?", "answer": "A.", "question_type": "factoid",
                                         "evidence": []}) + "\n", encoding="utf-8")
        cached = study / "embeddings" / "queries" / "bge_m3" / "papers.npy"
        cached.parent.mkdir(parents=True)
        cached.write_bytes(b"vectors")
        cached.with_suffix(".json").write_text(record, encoding="utf-8")
    at = open_page(services)
    assert not at.exception, at.exception
    (note,) = [w.value for w in at.warning if "Locked here" in w.value]
    return note.split("\n\n")[-1]                         # what follows the reasons


OTHER_SETTINGS = '{"settings": {}, "questions_sha256": ""}'
CACHE_OF_ITS_OWN = ("give the experiment a vector cache of its own (`embedding.cache_dir`); a new experiment with a data "
                    "folder of its own has one.")


def test_on_the_studys_data_the_note_says_that_the_open_stages_work_on_it(services, ui_configs, study):
    assert locked_note(services, ui_configs, study) == STUDY_DATA_WAY


def test_on_the_studys_data_with_other_collections_the_note_says_that_retrieve_needs_them(services, ui_configs,
                                                                                          study):
    """`index` is locked there, so the collections its namespace names can't be made from here."""
    way = locked_note(services, ui_configs, study, namespace="mine")
    assert way == (f"{STUDY_DATA_WAY} But `retrieve` looks for collections of this experiment's own "
                   "(`weaviate.namespace`), which `index` can't make here; without that setting it uses the study's.")
    locked = locked_note(services, ui_configs, study, namespace="mine", record=OTHER_SETTINGS)
    assert locked == f"{STUDY_DATA_WAY} To unlock `retrieve`, {CACHE_OF_ITS_OWN}"


def test_on_the_studys_data_a_locked_retrieve_needs_a_vector_cache_of_its_own(services, ui_configs, study):
    way = locked_note(services, ui_configs, study, record=OTHER_SETTINGS)
    assert way == f"{STUDY_DATA_WAY} To unlock `retrieve`, {CACHE_OF_ITS_OWN}"


def test_an_own_data_folder_with_the_studys_vector_cache_is_told_about_the_cache(services, ui_configs, study,
                                                                                 tmp_path):
    way = locked_note(services, ui_configs, study, data_dir=tmp_path / "mine", cache=True)
    assert way == f"To unlock `embed` and `filter-qa`, {CACHE_OF_ITS_OWN}"


def test_every_stage_the_cache_locks_is_named(services, ui_configs, study, tmp_path):
    way = locked_note(services, ui_configs, study, data_dir=tmp_path / "mine", cache=True, record=OTHER_SETTINGS)
    assert way == f"To unlock `embed`, `filter-qa` and `retrieve`, {CACHE_OF_ITS_OWN}"


def test_an_own_data_folder_with_an_empty_namespace_is_told_about_the_namespace(services, ui_configs, study,
                                                                                tmp_path):
    way = locked_note(services, ui_configs, study, data_dir=tmp_path / "mine", namespace="")
    assert way == "To unlock `index`, give the experiment collections of its own (`weaviate.namespace`)."


def test_two_settings_in_the_way_are_both_named(services, ui_configs, study, tmp_path):
    way = locked_note(services, ui_configs, study, data_dir=tmp_path / "mine", namespace="", cache=True)
    assert way == (f"To unlock `embed` and `filter-qa`, {CACHE_OF_ITS_OWN} To unlock `index`, give the experiment "
                   "collections of its own (`weaviate.namespace`).")


def test_when_it_cant_be_told_the_note_claims_no_more(services, ui_configs, study):
    way = locked_note(services, ui_configs, study, record="{half")
    assert way == (f"{STUDY_DATA_WAY} `retrieve` stays locked while that can't be told; with a vector cache of its own "
                   "(`embedding.cache_dir`) there is nothing to tell.")


# --------------------------------------------------------------------------------------
# The config of `chunkeval ui` counts for a new experiment's name
# --------------------------------------------------------------------------------------

def test_a_new_experiment_cant_take_the_name_of_the_config_of_chunkeval_ui(services, ui_configs, tmp_path):
    raw = yaml.safe_load((ui_configs.configs_dir / "default.yaml").read_text(encoding="utf-8"))
    raw["run_id"] = "thesis-run"
    (tmp_path / "mine.yaml").write_text(yaml.safe_dump(raw), encoding="utf-8")
    services.default_config = tmp_path / "mine.yaml"
    cfg = ui_configs.load()
    refuse(cfg)
    at = open_page(services)
    at.selectbox(key="experiment").set_value("default.yaml").run()
    submit(at, "parse", "thesis-run")
    assert not at.exception, at.exception
    assert any("mine.yaml has the run_id thesis-run already" in plain(e.value) for e in at.error)
    assert [p.name for p in ui_configs.configs_dir.iterdir()] == ["default.yaml"]
