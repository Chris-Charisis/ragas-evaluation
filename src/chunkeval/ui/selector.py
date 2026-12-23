"""The experiment selector of the Setup, Run, Questions and Results screens: one choice for all of them, kept in the URL
(`?config=<file>`), so a reload keeps it.

Streamlit drops a widget's state when a run doesn't draw it, and clears the query parameters on a page change, so the
choice is also kept in a plain session key (KEPT), which the widget is set from when its own state is gone.

A new experiment just saved (`saving.take`) is selected here, whichever screen is drawn next, unless the user has
picked one since clicking Save (`saving.picked`).

Until the browser has drawn that switch, what it sends still carries the old choice, which `_changed` doesn't count as a
pick. It has drawn it once its URL names the new experiment: the URL is written after the selector.

`select_config` is the beginning of the screens that read an experiment's files (Questions and Results), and
`keep_choice` keeps a choice whose options change.

Reads:  the chosen experiment's config, in `select_config` (the experiments come from `runner.list_experiments`)
Writes: nothing
Used by: ui/setup_page.py, ui/run_page.py, ui/questions_page.py, ui/results_page.py; ui/system_panel.py reads the two
         keys
"""
from __future__ import annotations

import streamlit as st

from chunkeval.core import config
from chunkeval.core.schema import Config
from chunkeval.ui import runner, saving

KEY = "experiment"                  # the selectbox's own session state
KEPT = "experiment_kept"            # the same choice, which outlives the widget
SWITCHED = "experiment_switched"    # (shown before, selected): a save's switch the browser may not have drawn yet


def select(svc: runner.Services, experiments: list[runner.Experiment]) -> runner.Experiment:
    """Draw the selector and return the chosen experiment. First of: a new experiment just made (`saving.SWITCH`), the
    widget's choice, the kept one, then the one the URL or `chunkeval ui` names."""
    saving.take()
    keys = [e.key for e in experiments]
    shown = st.session_state.get(KEPT)
    switched = st.session_state.get(SWITCHED)
    if switched and st.query_params.get("config") == switched[1]:       # the browser has drawn it
        st.session_state.pop(SWITCHED)
    value = st.session_state.get(saving.SWITCH)
    if value in keys and shown is not None and value != shown:
        st.session_state[SWITCHED] = (shown, value)
    if value not in keys:
        value = st.session_state.get(KEY)
    if value not in keys:
        value = st.session_state.get(KEPT)
    if value not in keys:
        value = keys[runner.first_experiment(experiments, st.query_params.get("config"), svc.default_config)]
    st.session_state[KEY] = value
    by_key = {e.key: e for e in experiments}
    chosen = st.selectbox("Experiment", keys, key=KEY, format_func=lambda k: by_key[k].label, on_change=_changed)
    st.session_state[KEPT] = chosen
    st.session_state.pop(saving.SWITCH, None)      # only now: a run stopped before this applies it again
    if st.query_params.get("config") != chosen:
        st.query_params["config"] = chosen
    return by_key[chosen]


def select_config(svc: runner.Services) -> tuple[runner.Experiment, Config] | None:
    """Draw the selector and return the chosen experiment with its config; None after the line that says why there is
    none: no config at all, or one that can't be loaded."""
    experiments = runner.list_experiments(svc.configs_dir, svc.default_config)
    if not experiments:
        st.error(f"No config in {config.shown_path(svc.configs_dir)}.")
        return None
    experiment = select(svc, experiments)
    cfg, error = None, experiment.error
    if not error:
        try:
            cfg = config.load_config(experiment.path)
        except Exception as e:
            error = f"{type(e).__name__}: {e}"
    if cfg is None:
        st.error(f"{config.shown_path(experiment.path)} can't be loaded:")
        st.code(error, language=None, wrap_lines=True)
        return None
    return experiment, cfg


def keep_choice(key: str, options: list[str], default: str) -> None:
    """Keep a widget's choice while it is among the options, else set the default: before the widget is drawn."""
    kept = st.session_state.get(key)
    st.session_state[key] = kept if kept in options else default


def _changed() -> None:
    """The selector's `on_change`. A message the browser sent before it had drawn a save's new experiment carries the old
    choice, which Streamlit takes for a change: nobody picked that, so the new one stays. Another choice in such a
    message is a pick, made without having seen the new experiment."""
    before, after = st.session_state.get(SWITCHED, (None, None))
    unseen = after if st.query_params.get("config") != after else None
    if unseen and st.session_state[KEY] == before:
        st.session_state[KEY] = unseen
        return
    saving.picked(unseen)
    st.session_state.pop(SWITCHED, None)
