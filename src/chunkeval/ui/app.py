"""The Streamlit entry point of `chunkeval ui`: page config and the navigation. Each screen is a module of its own
(`run_page.py`); a later item adds its page to `pages` here.

Run by `chunkeval ui` as `python -m streamlit run <this file> -- --config <file>`; not meant to be imported.
"""
import streamlit as st

from chunkeval.ui import run_page

st.set_page_config(page_title="chunkeval", layout="wide")
pages = [st.Page(run_page.page, title="Run", url_path="run", default=True)]
st.navigation(pages).run()
