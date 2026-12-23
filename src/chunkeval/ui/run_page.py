"""The Run screen: every stage of the selected experiment with its state, progress, time left and log, and the
buttons to run or stop it (docs/ui.md). It only draws; what it does is in `runner.py`, which has no Streamlit in it,
and what it warns of before `eval` in `labelling.py`.

Two rhythms. The page itself reruns on a click that is not inside the live part, such as the experiment selector.
The live part is a fragment that reruns every REFRESH_SECONDS: it reads the progress records and the lock, which are
cheap, and for `eval`'s warning the experiment's prompt files (not for a read-only run); for a new subject also its
sample, its labels and the state of the question files, which are parsed again only after they changed (one that
can't be read, every time).
`chunkeval status` is not cheap: it is a subprocess of about 7 s on the finished study, run when an experiment is first
shown, after a stage ends (one started here or one that was seen running) and on "Check again"; its result is kept per
experiment in the session.

Which buttons exist: none for a read-only run (`runner.READ_ONLY_RUNS`). A locked stage (`runner.locked_reason`: it
would write into the finished study's data) has no Run button, no options and no Accept; its row says "locked", and a
note above the rows says why. Otherwise every start button is off while a
stage runs or a process started here hasn't exited (`runner.activity`), and a Stop button is in the row of the stage
that holds the lock when the lock is this experiment's. `eval` has "Estimate cost" (`eval --dry-run`), and, only
while `runner.current_estimate` holds, a run button that carries the dollar amount: clicking it is the confirmation
(plan item 2.2). Its key holds the estimate's `written` stamp, which is passed on to `launch`, so a click on a button
drawn for one estimate can never start a run for another; it isn't drawn while the start buttons are off.

For a collection the critic's minimum score wasn't tried on, `eval`'s row warns until the experiment's sample is
labelled, and links to the labelling (`labelling.eval_warning`, plan item 4.3). It blocks nothing, and a read-only run
has no such warning.

Configs with the same run_id share the launch records, so neither Accept nor the paid run is offered when the record
on which it rests is of a command for another config file than the experiment shown (`runner.config_of`).

"Start a new experiment" can copy what is still valid into the new data folder (`reuse`); what was copied is said at
the top, on that experiment, and why a save failed under the form, each until another experiment is shown, a stage is
started or the form is submitted again. The button is off while a save of the session is under way (`saving.py`).

Reads:  everything `runner` reads; for `eval`'s warning, what `labelling` reads
Writes: through `runner` only
Used by: ui/app.py
"""
from __future__ import annotations

import sys
from datetime import datetime
from typing import Any, Callable

import streamlit as st

from chunkeval import cli, status
from chunkeval.core import config, progress
from chunkeval.core.schema import Config
from chunkeval.ui import labelling, reuse, runner, saving, selector

REFRESH_SECONDS = 2
STATE_COLOR = {"up_to_date": "green", "partial": "orange", "stale": "red", "missing": "gray", "unknown": "violet"}
RECORD_COLOR = {"running": "blue", "done": "green", "failed": "red", "stopped": "orange", "refused": "red"}
READ_ONLY_NOTE = ("This is the finished study and is read-only here: nothing on this screen starts, stops or changes a "
                  "stage of it, and the only thing the UI writes under its folder is the hand labels of the Questions "
                  "screen (`qa_labels.csv`). To work on something of your own, make a "
                  "new experiment on the Setup screen; see `docs/ui.md`, section \"The finished study is "
                  "read-only\".")
START_WINDOW = 30           # seconds a process started here may take to write its progress record (it writes it right
                            # after its log file opens); longer, and "starting" would be false
NO_RECORD_NOTE = ("No progress record of this process could be read here (it wasn't written: the stage's progress "
                  "file can't be written, or it hasn't got that far; or it can't be read, see the last run), so no "
                  "progress or time left is shown.")
NEW_DATA_NOTE = "A new data folder starts empty, so every stage runs again from parse."
OWN_FOLDER_NOTE = ("A new data folder starts empty, so every stage runs again from parse, unless what is still valid "
                   "is copied into it.")


def default_services() -> runner.Services:
    # `runner.REGISTRY`, not `st.cache_resource`: "Clear cache" would empty that and turn the start buttons on again.
    return runner.Services(runner.REGISTRY, default_config=runner.config_from_argv(sys.argv[1:]))


def page() -> None:
    """The page `app.py` registers."""
    render(default_services())


def render(svc: runner.Services) -> None:
    """The whole screen: the experiment selector, then the live part."""
    st.title("Run")
    experiments = runner.list_experiments(svc.configs_dir, svc.default_config)
    if not experiments:
        st.error(f"No config in {config.shown_path(svc.configs_dir)}.")
        return
    experiment = selector.select(svc, experiments)
    if experiment.error:
        st.error(f"{config.shown_path(experiment.path)} can't be loaded:")
        st.code(experiment.error, language=None, wrap_lines=True)
        return
    _live(svc, experiment)


# --------------------------------------------------------------------------------------
# The live part
# --------------------------------------------------------------------------------------

@st.fragment(run_every=REFRESH_SECONDS)
def _live(svc: runner.Services, experiment: runner.Experiment) -> None:
    try:
        cfg = config.load_config(experiment.path)
    except Exception as e:
        st.error(f"{config.shown_path(experiment.path)} can't be loaded:")
        st.code(f"{type(e).__name__}: {e}", language=None, wrap_lines=True)
        return
    read_only = cfg.run_id in runner.READ_ONLY_RUNS
    act = runner.activity(cfg, svc.registry)
    if read_only:
        st.info(READ_ONLY_NOTE)

    again = st.button("Check again", key=f"again:{experiment.key}",
                      help="Run `chunkeval status` again: what is up to date, stale or missing")
    result = _status(svc, experiment, act, again)
    _made(experiment)
    _notices(cfg, result, act, read_only)
    locked = {s: reason for s in runner.stages_shown() if (reason := runner.locked_reason(cfg, s))}
    if locked:
        st.warning(_locked_note(locked, cfg))

    now = datetime.now()
    report = result.report
    by_stage = {s["stage"]: s for s in report["stages"] if isinstance(s, dict)} if report else {}
    for stage in runner.stages_shown():
        _row(svc, experiment, cfg, stage, by_stage.get(stage), act, read_only, stage in locked, now)


def _status(svc: runner.Services, experiment: runner.Experiment, act: runner.Activity,
            again: bool) -> runner.StatusResult:
    """The experiment's `chunkeval status` result, kept in the session per experiment. Fetched when the experiment is
    first shown, on "Check again", and again after a stage of its run has ended: the runs seen running (or started
    here) are remembered, and when nothing runs any more every kept result of those runs is dropped, also one of an
    experiment that isn't on screen now (it is fetched when it is shown again)."""
    kept: dict[str, runner.StatusResult] = st.session_state.setdefault("status", {})
    runs: dict[str, str | None] = st.session_state.setdefault("status_runs", {})     # experiment key -> its run_id
    seen: set[str | None] = st.session_state.setdefault("seen_running", set())
    if act.reason is not None:
        seen.add(act.run_id)                    # None: it isn't known whose stage this is, so all are checked again
    elif seen:
        for key in list(kept):
            if None in seen or runs.get(key) in seen:
                del kept[key]
        seen.clear()
    if again or experiment.key not in kept:
        with st.spinner("Checking what is up to date (about 10 s on a full run) …"):
            kept[experiment.key] = svc.fetch_status(experiment.path)
        runs[experiment.key] = experiment.run_id
    return kept[experiment.key]


def _made(experiment: runner.Experiment) -> None:
    """What "Start a new experiment" wrote and copied, on the new experiment. Forgotten once another is shown."""
    said = saving.said("run", experiment.key)
    if said and said["made"] and said["made"]["copied"] is not None:
        st.success(f"Wrote `{said['made']['file']}`.")
        saving.draw_copied(said["made"]["copied"])


def _notices(cfg: Config, result: runner.StatusResult, act: runner.Activity, read_only: bool) -> None:
    """What sits above the rows: a failed status, the config's changes and warnings, a failed start, why the start
    buttons are off."""
    if result.error:
        st.error("`chunkeval status` failed, so the states below come from the progress files only:")
        st.code(result.error, language=None, wrap_lines=True)
    elif result.report:
        report = result.report
        st.caption(f"Checked {str(report.get('checked', ''))[:16].replace('T', ' ')}")
        if report.get("config_changes"):
            st.warning(f"The config differs from the one run {cfg.run_id} recorded:\n\n"
                       + "\n".join(f"- `{change}`" for change in report["config_changes"]))
        for warning in report.get("warnings") or []:
            st.warning(str(warning))
    failure = st.session_state.get("start_error")
    if failure and failure[0] == cfg.run_id:
        st.error(failure[1])
    if st.session_state.get("notice"):
        st.warning(st.session_state["notice"])
    if act.reason and not read_only:
        st.warning(f"The start buttons are off: {act.reason}.")
        if act.held and act.holder is None and not act.stopping:
            st.caption("There is no Stop button, since the lock doesn't say which process to stop.")


def _locked_note(locked: dict[str, str], cfg: Config) -> str:
    """Which stages are locked and why (one line for each reason), and what to do about each."""
    reasons: dict[str, list[str]] = {}
    for stage, reason in locked.items():
        reasons.setdefault(reason, []).append(stage)
    lines = "\n".join(f"- **{', '.join(stages)}**: {reason}." for reason, stages in reasons.items())
    return ("Locked here, so that the finished study's data can't be replaced:\n\n" + lines + "\n\n"
            + " ".join(_ways_on(locked, cfg)))


def _ways_on(locked: dict[str, str], cfg: Config) -> list[str]:
    """What to do about the reasons shown, one sentence or two for each kind. Only an experiment on the study's data
    folder has its open stages work on the study's data; the others have a folder of their own already, and a setting
    is what is in the way."""
    def stages(wanted: Callable[[str], bool]) -> str:
        """Those locked for a wanted reason, as "`a`, `b` and `c`"; "" for none."""
        *first, last = [f"`{stage}`" for stage, reason in locked.items() if wanted(reason)] or [""]
        return f"{', '.join(first)} and {last}" if first else last

    ways = []
    if stages(lambda r: r == runner.IN_STUDY_DATA):
        ways.append("The stages with a Run button work on the study's data as it is. To build other data, make an "
                    "experiment with a data folder of its own on the Setup screen.")
        if cfg.weaviate.namespace and "retrieve" not in locked:
            ways.append("But `retrieve` looks for collections of this experiment's own (`weaviate.namespace`), which "
                        "`index` can't make here; without that setting it uses the study's.")
    if names := stages(lambda r: r in (runner.IN_STUDY_VECTORS, runner.REPLACES_QUERIES)):
        ways.append(f"To unlock {names}, give the experiment a vector cache of its own (`embedding.cache_dir`); a new "
                    "experiment with a data folder of its own has one.")
    if names := stages(lambda r: r == runner.IN_STUDY_COLLECTIONS):
        ways.append(f"To unlock {names}, give the experiment collections of its own (`weaviate.namespace`).")
    if names := stages(lambda r: r.startswith(runner.CANT_TELL_QUERIES)):
        ways.append(f"{names} stays locked while that can't be told; with a vector cache of its own "
                    "(`embedding.cache_dir`) there is nothing to tell.")
    return ways


def _config_name(argv: list[str]) -> str:
    """The config a command is for, as a message names it."""
    named = runner.config_from_argv(argv)
    return config.shown_path(named) if named else "no config"


def _color(text: str, color: str) -> str:
    return f":{color}[{text}]"


def _row(svc: runner.Services, experiment: runner.Experiment, cfg: Config, stage: str, info: dict[str, Any] | None,
         act: runner.Activity, read_only: bool, locked: bool, now: datetime) -> None:
    try:
        record, unreadable = progress.read(cfg, stage), None
    except OSError as e:                    # only when the lock file can't be opened (progress.read)
        record, unreadable = None, f"can't read the last run: {type(e).__name__}: {e}"
    launched = runner.read_launch(cfg, stage)
    estimate = runner.dry_run_estimate(cfg, record)
    mine = act.run_id == cfg.run_id and act.stage == stage        # the stage that runs now is this row's
    # Follows the live process, not the launch record on disk, which may be an older launch's (when the new one's
    # couldn't be written): a process started here that has no progress record of its own. It is "starting" for
    # START_WINDOW seconds, then it runs without a record. The old record is no longer current while it lives.
    unrecorded = [item for item in svc.registry.alive() if item.stage == stage and item.run_id == cfg.run_id
                  and (record is None or record.get("pid") != item.pid)]
    starting = bool(unrecorded) and _age(unrecorded[0], now) <= START_WINDOW
    # The paid run is offered only when nothing is running and the row's record is the stage's own: while a process
    # started here has no record yet, the old dry run's record is not current.
    check = (runner.current_estimate(cfg) if stage == "eval" and not read_only and act.reason is None and not unrecorded
             else None)
    if check is not None and check.current and not runner.config_of(check.argv, experiment.path):
        check = runner.EstimateCheck(False, f"the estimate was made with {_config_name(check.argv)}, another config "
                                            "with this run_id; estimate the cost again")

    with st.container(border=True):
        head = st.container()
        options: dict[str, Any] = {}
        if info is not None:
            for line in info.get("details") or []:
                st.text(str(line))
        if unreadable:
            st.text(unreadable)
        else:
            _last_run(record, estimate, now)
        if record and record.get("status") == "running":
            _progress(record, now)
        if stage == "eval" and not read_only:       # above the estimate: to be read before the amount
            _critic_warning(experiment, cfg)
        if estimate:
            _estimate(estimate)
        if check is not None:
            _confirmation(check)
        if unrecorded and not starting:
            st.text(NO_RECORD_NOTE)
        if record and record.get("status") == "refused" and not unrecorded:
            _refusal(svc, experiment, cfg, stage, record, launched, act, read_only, locked)
        if not read_only and not locked and runner.offered_options(stage):
            options = _options(cfg, experiment, stage)
        _log(cfg, stage, record, launched)

        with head:
            name, state, summary, action = st.columns([2, 2, 5, 3])
            name.markdown(f"**{stage}**", help=cli.STAGES[stage].help)
            if mine and act.stopping:                       # a stop wins over everything below
                state.markdown(_color("stopping…", "orange"))
            elif starting:
                state.markdown(_color("starting", "blue"))
            elif unrecorded:
                state.markdown(_color("running", "blue"))
            elif record and record.get("status") == "running":
                state.markdown(_color("running", "blue"))
            elif info is not None:
                state.markdown(_color(status.STATE_TEXT.get(info.get("state"), str(info.get("state"))),
                                      STATE_COLOR.get(info.get("state"), "gray")))
            else:
                state.markdown(_color("not checked", "gray"))
            summary.text(str(info.get("summary", "")) if info else "")
            with action:
                _buttons(svc, experiment, cfg, stage, options, act, mine, read_only, locked, check)


def _age(item: runner.Launched, now: datetime) -> float:
    """Seconds since the process was started; 0 when its start time can't be read."""
    try:
        return (now - datetime.fromisoformat(item.started)).total_seconds()
    except (TypeError, ValueError):
        return 0.0


def _last_run(record: dict[str, Any] | None, estimate: dict[str, Any] | None, now: datetime) -> None:
    if record is None:
        st.text("last run: none recorded")
    elif estimate:
        # A dry run ends `done` like a real run: it must not read as a finished evaluation.
        st.text(f"last run: estimate only (dry run), nothing was judged, {status._minute(record.get('ended'))}")
    else:
        st.text("last run: " + status.last_run_text(record, now))


def _progress(record: dict[str, Any], now: datetime) -> None:
    done, total = record.get("done"), record.get("total")
    done = done if isinstance(done, int) else 0
    total = total if isinstance(total, int) else 0
    step = record.get("step")
    if not step:
        st.progress(0.0, text="starting …")
        return
    left = status.time_left(record, now)
    text = (f"{step} {done}/{total}, "
            + (f"~{progress.format_duration(left)} left" if left is not None else "time left not known yet"))
    st.progress(min(1.0, done / total) if total > 0 else 0.0, text=text)


def _critic_warning(experiment: runner.Experiment, cfg: Config) -> None:
    """That the critic wasn't tried on this collection, until the sample is labelled, with the way to the labelling."""
    warning = labelling.eval_warning(cfg)
    if warning is None:
        return
    st.warning(warning.text)
    if warning.to_label:
        from chunkeval.ui import questions_page             # it imports this module

        # The icon: without one the link looks like a line of text under the warning.
        st.page_link(st.Page(questions_page.page, title="Questions", url_path="questions"), label="Label the sample",
                     icon=":material/arrow_forward:",
                     query_params={"config": experiment.key, questions_page.VIEW_PARAM: questions_page.LABEL})


def _estimate(estimate: dict[str, Any]) -> None:
    """What `eval --dry-run` found, shown as an estimate and never as a finished evaluation."""
    try:
        text = (f"Estimate, nothing was judged: about ${float(estimate['cost_usd']):.2f} for {int(estimate['calls']):,} "
                f"judge calls (cap ${float(estimate['max_cost_usd']):.2f}), made {str(estimate['written'])[:16].replace('T', ' ')}")
    except (KeyError, TypeError, ValueError):
        text = "Estimate, nothing was judged (estimate.json can't be read in full)"
    st.text(text)
    if estimate.get("over_cap") is True:
        st.warning("The estimate is over the cost cap: a paid run would be refused.")


def _pilot_text(pilot: Any) -> str:
    return (f"the first {pilot} questions of each corpus's sample (pilot)" if isinstance(pilot, int) and pilot > 0
            else "the whole sample")


def _confirmation(check: runner.EstimateCheck) -> None:
    """What the paid run would be, next to its button; or why there is no button. The amount on the button and these
    lines are the confirmation: nothing else is asked."""
    if not check.current:
        st.text(f"No run button: {check.reason}.")
        return
    estimate = check.estimate
    corpora = ", ".join(str(c) for c in estimate["corpora"]) or "no corpus"
    if not check.nothing_to_evaluate:
        st.text(f"The estimate covers {corpora}, {_pilot_text(estimate.get('pilot'))}; the run covers exactly that, "
                "whatever the options say now.")
    if check.nothing_to_evaluate:
        st.text("No run button: the estimate covers no row (no chosen corpus has questions), so there is nothing to "
                "evaluate.")
    elif estimate["over_cap"] is True:
        st.text("No run button: the estimate is over the cost cap, and the stage would refuse to run.")
    elif estimate["calls"] == 0 and check.whole_table:
        st.text("Every judge call of that sample is cached, so the table is complete and running eval pays nothing. "
                "This is a full check, which `chunkeval status` doesn't make: it probes one row per setup.")
    elif estimate["calls"] == 0:
        st.text("Every judge call of what was estimated is cached, so running eval pays nothing. This covers only "
                "that part of the table, not the whole of it.")
    elif estimate["price_per_mtok"] is None:
        st.text("The judge isn't on OpenAI, so its calls cost nothing.")
    else:
        st.text(f"The bill can differ from the estimate. The stage stops asking at the cap "
                f"(ragas.max_cost_usd, ${float(estimate['max_cost_usd']):.2f}) and keeps what it paid for.")
    if not check.nothing_to_evaluate and estimate["over_cap"] is not True:
        st.text(f"The run passes the amount of its button (${float(estimate['cost_usd']):.4f}) to the stage, which "
                "refuses before any judge call if its own fresh estimate is higher by more than one cent: a code "
                "update or a lost judge cache can change the cost.")


def _log(cfg: Config, stage: str, record: dict[str, Any] | None, launched: dict[str, Any] | None) -> None:
    with st.expander("Show log"):
        shown = runner.log_to_show(cfg, stage, record, launched)
        if shown is None:
            st.text("no log yet")
            return
        kind, path = shown
        st.caption(("What the process printed (it ended without a log or progress file of its own): "
                    if kind == "console" else "The stage's log: ") + config.shown_path(path))
        st.code(runner.tail(path), language=None, wrap_lines=True)


# --------------------------------------------------------------------------------------
# Options and buttons
# --------------------------------------------------------------------------------------

def _options(cfg: Config, experiment: runner.Experiment, stage: str) -> dict[str, Any]:
    """The widgets of the options this stage offers; returns what they hold, as `runner.build_argv` takes it."""
    options: dict[str, Any] = {}
    with st.expander("Options"):
        for option in runner.offered_options(stage):
            key, help_text = f"{experiment.key}:{stage}:{option}", runner.option_help(option)
            if option == "corpora":
                options[option] = st.multiselect("Corpora (none: all)", list(cfg.paths.corpora), key=key, help=help_text)
            elif option == "embedders":
                options[option] = st.multiselect("Embedders (none: the stage's default)", list(cfg.embedding.models),
                                                 key=key, help=help_text)
            elif option == "limit":
                options[option] = st.number_input("Limit", min_value=1, value=None, step=1, key=key, help=help_text)
            elif option == "pilot":
                options[option] = st.number_input("Pilot: questions per corpus (none: the whole sample)", min_value=1,
                                                  value=None, step=1, key=key, help=help_text)
            elif option == "recreate":
                options[option] = st.checkbox("Recreate", key=key, help=help_text)
    return options


def _buttons(svc: runner.Services, experiment: runner.Experiment, cfg: Config, stage: str, options: dict[str, Any],
             act: runner.Activity, mine: bool, read_only: bool, locked: bool,
             check: runner.EstimateCheck | None = None) -> None:
    if read_only:
        return
    key = f"{experiment.key}:{stage}"
    if mine and act.held and act.holder is not None:
        if act.stopping:
            st.text("stopping …")
        elif st.button("Stop", key=f"stop:{key}", help="Send Ctrl+C: the stage unloads its models and keeps what it "
                                                       "finished"):
            result = runner.stop(cfg, act.holder["pid"], svc.registry)
            st.session_state["notice"] = None if result.sent else result.message
            st.rerun(scope="fragment")
        return
    if locked:
        st.text("locked")
        return
    off = act.reason is not None
    if stage == "eval":
        # wrap: in this narrow column a long label is cut off with "…" otherwise, and the amount has to be readable.
        if st.button("Estimate cost", key=f"estimate:{key}", disabled=off, wrap=True,
                     help="Run `eval --dry-run` with these options: estimates the judge's cost, asks and pays nothing. "
                          "The run button appears after it, with the amount"):
            _start(svc, experiment, cfg, stage, {"corpora": options.get("corpora"), "pilot": options.get("pilot"),
                                                 "dry_run": True})
        # Only for a current estimate, and not over the cap, which the stage would refuse. The key holds the
        # estimate's stamp: a click on a button drawn for one estimate can't start a run for another.
        if (check is not None and check.current and check.estimate["over_cap"] is not True
                and not check.nothing_to_evaluate):
            written = check.estimate["written"]
            if st.button(runner.run_label(check.estimate), key=f"pay:{key}:{written}", wrap=True,
                         help="Runs eval with exactly the corpora and pilot that were estimated. Clicking this is the "
                              "confirmation"):
                _start(svc, experiment, cfg, stage, check.options or {}, check.argv, estimate_written=written)
    elif st.button("Run", key=f"run:{key}", disabled=off):
        _start(svc, experiment, cfg, stage, options)


def _start(svc: runner.Services, experiment: runner.Experiment, cfg: Config, stage: str, options: dict[str, Any],
           argv: list[str] | None = None, estimate_written: str | None = None) -> None:
    """Launch the stage, then redraw the live part at once, so the buttons show the busy state."""
    argv = argv or runner.build_argv(stage, experiment.path, options, svc.prefix)
    st.session_state["notice"] = None
    st.session_state["start_error"] = None
    saving.forget("run")
    try:
        # An empty option is left out, but the confirmed amount 0 is an amount.
        kept = {k: v for k, v in options.items() if v or (k == "confirmed_usd" and v is not None)}
        launched = svc.start(cfg, stage, argv, kept, estimate_written)
    except runner.StageBusy as e:               # another session, or a terminal, got there first
        st.session_state["start_error"] = (cfg.run_id, str(e))
    except Exception as e:
        st.session_state["start_error"] = (cfg.run_id, f"Could not start {stage}: {type(e).__name__}: {e}")
    else:
        st.session_state.setdefault("seen_running", set()).add(cfg.run_id)     # so its end is noticed
        if getattr(launched, "record_error", None):
            st.session_state["notice"] = (f"{stage} was started, but its launch record couldn't be written "
                                          f"({launched.record_error}): Accept won't be offered if it is refused.")
    st.rerun(scope="fragment")


# --------------------------------------------------------------------------------------
# A refused stage
# --------------------------------------------------------------------------------------

def _refusal(svc: runner.Services, experiment: runner.Experiment, cfg: Config, stage: str, record: dict[str, Any],
             launched: dict[str, Any] | None, act: runner.Activity, read_only: bool, locked: bool) -> None:
    """The guards' text as it is, and the two ways on: accept the change, or start a new experiment. A locked stage has
    the second one only."""
    st.error("The stage was refused, nothing was written:")
    st.code(str(record.get("error") or ""), language=None, wrap_lines=True)
    if read_only:
        return
    key = f"{experiment.key}:{stage}"
    ours = launched is not None and runner.own_record(record, launched)
    if locked:
        pass                                # accepting would start the locked stage
    elif ours and not runner.config_of(launched["argv"], experiment.path):
        st.caption(f"The refused command was for `{_config_name(launched['argv'])}`, another config with the same "
                   "run_id, so it isn't offered here. Run the stage from here once more to get the choice.")
    elif ours:
        if stage == "eval":                 # never a paid run: it estimates again, and the amount is confirmed after
            if st.button("Accept the change and estimate again", key=f"accept:{key}", disabled=act.reason is not None,
                         help="The same command as the refused one, as a dry run (nothing is paid), with "
                              "--accept-config: it replaces the recorded config. The run button comes after the "
                              "estimate"):
                # The options recorded must match the argv, which has no amount: it is a dry run.
                options = {k: v for k, v in (launched.get("options") or {}).items() if k != "confirmed_usd"}
                _start(svc, experiment, cfg, stage, {**options, "dry_run": True},
                       runner.accepted_argv(launched, stage))
        elif st.button("Accept the change and run again", key=f"accept:{key}", disabled=act.reason is not None,
                       help="The same command as the refused one, with --accept-config: it replaces the recorded "
                            "config and, for parse, chunk, embed and filter-qa, the output in the data folder"):
            _start(svc, experiment, cfg, stage, launched.get("options") or {}, runner.accepted_argv(launched))
    else:
        st.caption("This refusal doesn't come from a start on this screen, so what was refused isn't known here. "
                   "Run the stage from here once more to get the choice.")
    with st.form(f"new:{key}"):
        st.markdown("**Or start a new experiment**")
        name = st.text_input("Name", key=f"name:{key}", help=f"The name {runner.NAME_RULE}")
        own = st.checkbox("A data folder of its own", value=cli.STAGES[stage].data_guard is not None,
                          key=f"own:{key}", help=OWN_FOLDER_NOTE)
        copy = st.checkbox(reuse.LABEL, value=True, key=f"copy:{key}",
                           help="Counts only with a data folder of its own: the parsed documents and questions of "
                                "this experiment's data folder that are still valid are copied into it.")
        st.caption(OWN_FOLDER_NOTE)
        waiting = saving.waiting(name, f"save:{key}")
        submitted = st.form_submit_button("Start a new experiment", key=f"save:{key}", on_click=saving.forget,
                                          args=("run",), disabled=waiting is not None)
        if waiting:
            st.caption(waiting)
    if submitted:
        copied: list[reuse.Copied] = []

        def work() -> dict[str, Any]:
            made = runner.new_experiment(svc.configs_dir, experiment.path, cfg, name, own, svc.data_root,
                                         svc.default_config, on_copy=copied.append if copy else None)
            return {"key": runner.experiment_key(made, svc.configs_dir), "file": config.shown_path(made),
                    "copied": copied[0] if copied else None}

        saving.save("run", name, experiment.key, work, own and copy, stage)
    said = saving.said("run", experiment.key)
    if said and said["why"] and said["stage"] == stage:     # kept: this part is redrawn every REFRESH_SECONDS
        for why in said["why"]:
            st.error(saving.md(why))
