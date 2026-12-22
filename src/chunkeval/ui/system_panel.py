"""The system check in the sidebar, on every screen: Weaviate (with a start button when it is down), Ollama and the
models the config uses, the GPU's memory, and which keys are set, never their values (plan item 2.3, docs/ui.md). It
only draws; what it checks is in `system.py`, which has no Streamlit in it.

Which config it checks against: the experiment selected on the Run or Results screen (the two keys of `selector.py`:
the selector's own, else the kept one, since a page change drops the former), else the one the page would show first
(the `?config=` of the URL, the `--config` of `chunkeval ui`, `default.yaml`). A caption says which. When that config
can't be loaded the panel says so and still shows the GPU and which keys are set; the lines that need the config say
they can't be checked.

The panel is a fragment that reruns every REFRESH_SECONDS, plus a "Check again" button. A fragment can't call
`st.sidebar` itself, so `app.py` calls `render` inside `with st.sidebar:`. The Run screen's 2 s fragment is another one.

It is drawn before the page, so it shows at once also while the Run screen waits for `chunkeval status`; its checks
take milliseconds on localhost.

Reads:  everything `system` reads
Writes: nothing; the start button starts the Weaviate container (`system.start_weaviate`), which is no stage: no lock,
        and it is offered also for the finished study
Used by: ui/app.py
"""
from __future__ import annotations

import time

import streamlit as st

from chunkeval.core import config
from chunkeval.ui import runner, selector, system

REFRESH_SECONDS = 15
ICONS = {system.OK: ":green[✓]", system.PROBLEM: ":orange[!]", system.DOWN: ":red[✗]", system.NOT_NEEDED: ":gray[–]"}
START_KEY = "system_start"          # session state: (the result of the last click on "Start Weaviate", when it was)
START_GRACE = 60                    # seconds Weaviate may need to answer after a start that succeeded; later the
                                    # panel stops saying it is about to (the container may have died again)
LOGS_HINT = "`docker compose logs weaviate` (in the repo root) says why."


def _now() -> float:
    return time.time()


def default_world() -> system.World:
    return system.World()


def render(svc: runner.Services, world: system.World) -> None:
    """Draws the panel where it is called: inside `with st.sidebar:`."""
    st.subheader("System")
    _panel(svc, world)


def _selected(svc: runner.Services) -> runner.Experiment | None:
    """The experiment the panel checks against: the one selected on a screen, else the one it would show first."""
    experiments = runner.list_experiments(svc.configs_dir, svc.default_config)
    if not experiments:
        return None
    by_key = {e.key: e for e in experiments}
    # The panel is drawn before the page. The selector pops `switch_to` (a new experiment was just made) and sets
    # its own key from it later in the same run, so it counts first; then that key; then the kept choice.
    for key in ("switch_to", selector.KEY, selector.KEPT):
        chosen = st.session_state.get(key)
        if chosen in by_key:
            return by_key[chosen]
    return experiments[runner.first_experiment(experiments, st.query_params.get("config"), svc.default_config)]


@st.fragment(run_every=REFRESH_SECONDS)
def _panel(svc: runner.Services, world: system.World) -> None:
    experiment, cfg, error = _selected(svc), None, None
    if experiment is None:
        error = f"No config in {config.shown_path(svc.configs_dir)}."
    elif experiment.error:
        error = f"{config.shown_path(experiment.path)} can't be loaded: {experiment.error}"
    else:
        try:
            cfg = config.load_config(experiment.path)
        except Exception as e:
            error = f"{config.shown_path(experiment.path)} can't be loaded: {type(e).__name__}: {e}"
    if cfg is not None:
        st.caption(f"Checked against run {cfg.run_id} ({experiment.path.name}).")
    else:
        st.caption("The config can't be loaded, so what needs it can't be checked.")
        st.code(error, language=None, wrap_lines=True)

    report = system.run_checks(cfg, world, error)
    for check in report.checks:
        _line(check)
        if check.can_start:
            _start_button(world)
    _start_result(report)
    st.button("Check again", key="system:again", help="Check everything now; the panel does it every "
                                                      f"{REFRESH_SECONDS} s by itself")


def _line(check: system.Check) -> None:
    st.markdown(f"{ICONS[check.state]} **{check.name}**: {check.summary}")
    for line in check.details:
        st.caption(line)


def _start_button(world: system.World) -> None:
    if st.button("Start Weaviate", key="system:start_weaviate",
                 help="Runs `docker compose up -d weaviate` in the repo root: starts the container and changes no data"):
        with st.spinner("Starting Weaviate (docker compose up -d weaviate) …"):
            st.session_state[START_KEY] = (system.start_weaviate(world), _now())


def _start_result(report: system.SystemReport) -> None:
    """What the last click on the start button did, for as long as Weaviate still doesn't answer. A start that
    succeeded is only believed for START_GRACE seconds: after that Weaviate has stopped again or never came up."""
    kept = st.session_state.get(START_KEY)
    weaviate = next((c for c in report.checks if c.name == "Weaviate"), None)
    if kept is None or weaviate is None:
        return
    result, when = kept
    if weaviate.state != system.DOWN:
        st.session_state.pop(START_KEY, None)               # it answers now: the message has done its job
        return
    if not result.ok:
        st.error(result.message)
        if result.output:
            st.code(result.output, language=None, wrap_lines=True)
    elif _now() - when <= START_GRACE:
        st.caption(result.message)
    else:
        st.warning(f"Weaviate was started {int((_now() - when) // 60)} min ago and still doesn't answer: it may have "
                   f"stopped again. {LOGS_HINT}")

