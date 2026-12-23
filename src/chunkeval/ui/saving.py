"""What the Setup and the Run screen do when they save a new experiment: start the save, which may copy files for some
seconds, keep the Save buttons off until it has ended, hand its outcome to the screens, and say what was copied.

The save runs in a thread of its own, held in the session as a `Job`: a click on Save starts it and redraws the page at
once, and nothing the user does then stops it. Until a run has taken its outcome, every Save button of the session is
off (`waiting`), so there is one save at a time. Meanwhile and afterwards:

- `status` draws the sidebar's block about it, which looks every second whether the thread has ended and then redraws
  the page, and a line for every save that has ended;
- `take` makes the record of the outcome, for the screen that saved (`said`) and for the sidebar's line, and has the new
  experiment selected (SWITCH, applied by `selector.select`) unless the user has picked one since the click;
- a line goes with the next save and with a pick (`picked`), once it was drawn.

Nothing reruns by itself when no save runs.

Reads:  nothing
Writes: nothing (what is saved, the caller's `work` writes)
Used by: ui/setup_page.py, ui/run_page.py, ui/selector.py, ui/app.py
"""
from __future__ import annotations

import logging
import re
import threading
from dataclasses import dataclass, field
from typing import Any, Callable

import streamlit as st

from chunkeval.core import config
from chunkeval.ui import runner

JOB = "save_job"                # the save that runs, or has ended and no run of a page has taken it
SAID = "said:"                  # + the screen that saved ("setup", "run"): the record of its last save
LINES = "save_lines"            # the records the sidebar says
SWITCH = "switch_to"            # a new experiment the selector has yet to select
PICKS = "experiment_picks"      # how often the user has picked an experiment in the selector
SAVES = "setup_saves"           # how often the Setup form was saved in this session
POLL_SECONDS = 1                # how often a page looks whether the save has ended
# What the sidebar says after "Wrote <file>.": whether the new experiment is the selected one.
THEN = {"selected": "It is selected now.", "picked": "The experiment you picked stays selected."}

# Characters Markdown reads as more than themselves.
_MARKDOWN = re.compile(r"([\\`*_{}\[\]<>#|~$])")
_NAMED = re.compile(r":(?=[A-Za-z0-9_+\-]+[:\[{])")          # `:smile:` and `:name[…]`, which no backslash stops

log = logging.getLogger(__name__)


def md(text: object) -> str:
    """Text the project didn't write, to show as it is where Markdown is read: on one line, its special characters
    escaped."""
    return _NAMED.sub(":\u200b", _MARKDOWN.sub(r"\\\1", " ".join(str(text).split())))


@dataclass
class Job:
    """One save of a session. Its thread sets `made` or `why` as the last thing it does."""
    screen: str                             # the screen that saved
    name: str                               # the new experiment, as typed
    source: str                             # the key of the experiment it is made from
    stage: str | None                       # Run screen: the stage whose form was submitted
    copying: bool
    picks: int                              # PICKS when Save was clicked
    thread: threading.Thread | None = None
    made: dict[str, Any] | None = None      # {"key", "file", "copied"} of the new experiment
    why: list[str] | None = None            # or why there is none
    refused: dict[str, None] = field(default_factory=dict)     # other names Save was clicked with meanwhile, in order

    def running(self) -> bool:
        """Its thread is about to start or alive. A thread that died, however it did, runs no more."""
        return self.thread is not None and (self.thread.ident is None or self.thread.is_alive())

    def run(self, work: Callable[[], dict[str, Any]]) -> None:
        """What the thread does. It has no page, so `work` must not call `st.*` or read `st.session_state`."""
        try:
            self.made = work()
        except (runner.ExperimentError, OSError) as e:      # OSError: such as a name too long for a file
            self.why = list(getattr(e, "problems", None) or [str(e)])
        except Exception as e:
            log.exception("saving %s failed", self.name)
            self.why = [f"{type(e).__name__}: {e}"]


def save(screen: str, name: str, source: str, work: Callable[[], dict[str, Any]], copying: bool,
         stage: str | None = None) -> None:
    """Start `work`, which makes the experiment `name` from `source` and returns {"key", "file", "copied"}, in a thread
    and rerun the app. For a click on a Save button, which is off while a save of the session is under way (`waiting`):
    there is never a second one."""
    st.session_state[LINES] = [line for line in st.session_state.get(LINES, []) if not line["drawn"]]
    job = Job(screen, name, source, stage, copying, st.session_state.get(PICKS, 0))
    job.thread = threading.Thread(target=job.run, args=(work,), name="chunkeval-save", daemon=True)
    st.session_state[JOB] = job             # nothing below can stop the run before the thread has started
    try:
        job.thread.start()
    except RuntimeError as e:               # no thread could be started
        job.thread, job.why = None, [f"The save couldn't be started: {e}"]
    st.rerun(scope="app")


def waiting(name: str, button: str) -> str | None:
    """The text next to a Save button while a save of this session runs or hasn't been taken, when the button is off;
    else None. `name` is what its form holds, `button` its key.

    A click the browser sent before it had the button off reads True under that key: nothing is saved for it, and a
    name other than the running save's is kept, for this text and the sidebar's line."""
    job = st.session_state.get(JOB)
    if job is None:
        return None
    name = name.strip()
    if name and name != job.name.strip() and st.session_state.get(button):
        job.refused[name] = None
    text = (f"Saving {md(job.name)}. The screen goes to it once it is saved, unless you pick another experiment. This "
            "button is off until then.")
    return f"{text}\n\n{md(_refused(job))}" if job.refused else text


def _refused(job: Job) -> str:
    return (f"Not saved: {', '.join(job.refused)}, clicked while {job.name} was being saved. Save it again if you still "
            "want it.")


def take() -> None:
    """Take the outcome of a save that has ended: keep its record and, unless the user has picked an experiment in the
    selector since Save was clicked, select the new one. The job is dropped last, so a run that is stopped in the middle
    leaves it to the next."""
    job = st.session_state.get(JOB)
    if job is None or job.running():
        return
    made = job.made
    why = None if made else job.why or [f"The save of {job.name} ended without saying how it went. See whether "
                                        f"configs/{job.name}.yaml exists before you save again."]
    picked = st.session_state.get(PICKS, 0) != job.picks
    record = {"job": job, "key": made["key"] if made else job.source, "stage": job.stage, "made": made, "why": why,
              "then": "picked" if picked else "selected",
              "seen": False,            # drawn on its screen
              "drawn": False}           # drawn in the sidebar
    if made and not picked:
        st.session_state[SWITCH] = made["key"]
        st.session_state["notice"] = None
        if job.screen == "setup":       # the form starts fresh; else what is on screen is left as it is
            st.session_state[SAVES] = st.session_state.get(SAVES, 0) + 1
    st.session_state[SAID + job.screen] = record
    st.session_state[LINES] = [*(line for line in st.session_state.get(LINES, []) if line["job"] is not job), record]
    del st.session_state[JOB]


def said(screen: str, key: str) -> dict[str, Any] | None:
    """What `screen` says on the experiment `key` about its last save: {"made", "why", "stage", ...}, or None. A
    failure and the Run screen's message are forgotten once another experiment has been shown after them."""
    record = st.session_state.get(SAID + screen)
    if record is None:
        return None
    if record["key"] != key:
        if record["seen"] and (screen == "run" or record["why"]):
            del st.session_state[SAID + screen]
        return None
    record["seen"] = True
    return record


def forget(screen: str) -> None:
    """Drop what `screen` says: something new was asked of it."""
    st.session_state.pop(SAID + screen, None)


def picked(unseen: str | None = None) -> None:
    """The user picked an experiment in the selector. A save's new experiment that isn't selected yet won't be, and one
    that ends later won't either (`take`). The sidebar's lines that were drawn go; one that wasn't is kept and says
    that the pick stays. So does the line of a new experiment the user hasn't seen selected: one the selector has yet
    to select, or `unseen`, which the browser hadn't drawn when the pick was made."""
    st.session_state[PICKS] = st.session_state.get(PICKS, 0) + 1
    pending = st.session_state.pop(SWITCH, None) or unseen
    keep = [line for line in st.session_state.get(LINES, [])
            if not line["drawn"] or (line["made"] and line["made"]["key"] == pending)]
    for line in keep:
        line["then"], line["drawn"] = "picked", False
    st.session_state[LINES] = keep


def status() -> None:
    """The sidebar's block of every screen: the save that is under way, and a line for each one that has ended."""
    if st.session_state.get(JOB) is not None:       # also one that has just ended: `_watch` has it taken
        _watch()
    for line in st.session_state.get(LINES, []):
        job = line["job"]
        with st.container(border=True):
            if line["made"]:
                head, text = ":green[**Saved**]", [f"Wrote {line['made']['file']}. {THEN[line['then']]}"]
            else:
                head, text = ":red[**Not saved**]", [f"{job.name}:", *line["why"]]
            if job.refused:
                text.append(_refused(job))
            st.markdown(head)
            st.text("\n".join(text))
        line["drawn"] = True


@st.fragment(run_every=POLL_SECONDS)
def _watch() -> None:
    """Drawn only while a save is under way: it is what makes the page notice the end without a click."""
    job = st.session_state.get(JOB)
    if job is None or not job.running():
        st.rerun(scope="app")
    with st.container(border=True):
        st.markdown(":blue[**Saving**]")
        doing = "copying what is still valid" if job.copying else "writing the config"
        st.text(f"{job.name}: {doing}. This says when it is done.")


def draw_copied(copied: Any) -> None:
    """What was copied into the new data folder (`reuse.Copied`), per collection, and what was left out and why. As
    lists, so that a wrapped line keeps its indent; names, paths and reasons are escaped."""
    if copied is None:
        return
    if copied.folder is None:
        head = "Nothing could be copied, so there is no data folder yet: the stages make it."
    else:
        head = f"Copied into {config.shown_path(copied.folder)}:"
    parts = [md(head), _list(f"{c.name}: {c.documents} of {c.pdfs} documents, {c.generated} generated and {c.kept} "
                             "kept questions" for c in copied.collections)]
    if copied.also:
        parts += ["Also copied:", _list(copied.also)]
    if copied.left_out:
        parts += ["Left out:", _list(copied.left_out)]
    st.markdown("\n\n".join(parts))


def _list(items) -> str:
    return "\n".join(f"- {md(item)}" for item in items)
