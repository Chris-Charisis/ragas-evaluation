"""The experiment selector of the Setup, Run and Results screens: one choice for all of them, kept in the URL
(`?config=<file>`), so a reload keeps it.

Streamlit drops a widget's state when a run doesn't draw it, and clears the query parameters on a page change, so the
choice is also kept in a plain session key (KEPT), which the widget is set from when its own state is gone.

Reads:  nothing (the experiments come from `runner.list_experiments`)
Writes: nothing
Used by: ui/setup_page.py, ui/run_page.py, ui/results_page.py; ui/system_panel.py reads the two keys
"""
from __future__ import annotations

import streamlit as st

from chunkeval.ui import runner

KEY = "experiment"                  # the selectbox's own session state
KEPT = "experiment_kept"            # the same choice, which outlives the widget


def select(svc: runner.Services, experiments: list[runner.Experiment]) -> runner.Experiment:
    """Draw the selector and return the chosen experiment. First of: a new experiment just made (`switch_to`), the
    widget's choice, the kept one, then the one the URL or `chunkeval ui` names."""
    keys = [e.key for e in experiments]
    value = st.session_state.pop("switch_to", None)
    if value not in keys:
        value = st.session_state.get(KEY)
    if value not in keys:
        value = st.session_state.get(KEPT)
    if value not in keys:
        value = keys[runner.first_experiment(experiments, st.query_params.get("config"), svc.default_config)]
    st.session_state[KEY] = value
    by_key = {e.key: e for e in experiments}
    chosen = st.selectbox("Experiment", keys, key=KEY, format_func=lambda k: by_key[k].label)
    st.session_state[KEPT] = chosen
    if st.query_params.get("config") != chosen:
        st.query_params["config"] = chosen
    return by_key[chosen]
