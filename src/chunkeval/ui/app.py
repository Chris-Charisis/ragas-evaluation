"""The Streamlit entry point of `chunkeval ui`: page config, the navigation and, below it in the sidebar, the saves of
new experiments (`saving.py`) and the system check of every screen. Each screen is a module of its own (`setup_page.py`,
`run_page.py`, `questions_page.py`, `results_page.py`).
A label click of the Questions screen that saved nothing is reported on the next draw, so on another screen it is said
here.

Run by `chunkeval ui` as `python -m streamlit run <this file> -- --config <file>`; not meant to be imported.
"""
import streamlit as st

from chunkeval.ui import questions_page, results_page, run_page, saving, setup_page, system_panel

st.set_page_config(page_title="chunkeval", layout="wide")
pages = [st.Page(setup_page.page, title="Setup", url_path="setup"),
         st.Page(run_page.page, title="Run", url_path="run", default=True),
         st.Page(questions_page.page, title="Questions", url_path="questions"),
         st.Page(results_page.page, title="Results", url_path="results")]
page = st.navigation(pages)
saving.take()           # before the sidebar, which checks against the experiment a save has just made
# Before the page: the Run screen's first draw of an experiment waits for `chunkeval status` (seconds), and nobody
# should wait that long to see that Weaviate is down. The panel finds the experiment itself (system_panel._selected).
with st.sidebar:
    saving.status()     # a save under way, from whichever screen, and how those before it ended
    system_panel.render(run_page.default_services(), system_panel.default_world())
if page.title != "Questions":           # a label click sent along with the change of screen saved nothing: say so here
    questions_page.report_not_saved()
page.run()
