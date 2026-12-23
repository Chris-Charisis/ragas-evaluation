"""The Questions screen: the kept and the rejected questions of the selected experiment, each with its passage and, for
a rejected one, why (docs/ui.md). It only draws; what it reads and works out is in `questions.py`, which has no
Streamlit in it.

Top to bottom: the experiment selector, the counts and their folder, the corpus, kept or rejected, the filters (reason,
question type, search), the passages toggle, and ten questions with their page buttons. A change of the experiment or of
a filter goes back to page 1.

One function draws a question, its answer and its passage, and another the filter's decision, so that hand labelling
(plan item 4.2) can show the first without the second.

A question file that is missing or can't be read costs its own side one line that names it. So does one with a line that
doesn't fit `QAPair` (a field missing or too many, evidence that is no list), since it can't be trusted to be complete.
A value of an unexpected shape inside a record that fits costs its own part of a card. Never the page.

Reads:  everything `questions` reads
Writes: nothing
Used by: ui/app.py; ui/results_page.py links to `page`
"""
from __future__ import annotations

import math
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Iterator

import streamlit as st
from streamlit.delta_generator import DeltaGenerator

from chunkeval.core import config
from chunkeval.core.schema import Config
from chunkeval.ui import questions, run_page, runner, selector

if TYPE_CHECKING:
    from chunkeval.qa.generation import QAPair

CORPUS_KEY, SIDE_KEY, REASON_KEY = "questions:corpus", "questions:show", "questions:reason"
TYPE_KEY, SEARCH_KEY, PASSAGES_KEY = "questions:type", "questions:search", "questions:passages"
# Pixels of the filters: side by side in a window 1280 px wide, scrollbar included, with room to spare; on two lines in
# a narrow one; none squeezed. The longest reason with its count needs the first.
REASON_WIDTH, TYPE_WIDTH, SEARCH_WIDTH = 400, 140, 180
PAGE_KEY = "questions:page"                 # the page buttons' key starts with it
SHOWING_KEY = "questions:showing"           # (what the page number counts in, how often that has changed)
ALL = ""                                    # "All", "Every reason", "Every type": no corpus or code is empty


def page() -> None:
    """The page `app.py` registers."""
    render(run_page.default_services())


def render(svc: runner.Services) -> None:
    st.title("Questions")
    chosen = selector.select_config(svc)
    if chosen is None:
        return
    experiment, cfg = chosen
    with st.spinner("Reading the questions …"):         # the first time also loads the stage's modules
        files = questions.question_files(cfg)
    folder = files["kept"].path.parent
    if all(file.missing for file in files.values()):
        st.info(questions.no_questions(cfg, folder))
        return
    for file in files.values():
        if file.problem:
            st.warning(questions.plain(file.problem))
    sides = {side: file for side, file in files.items() if file.pairs is not None}
    if sides:
        _browse(experiment, cfg, folder, sides)


def _browse(experiment: runner.Experiment, cfg: Config, folder: Path,
            files: dict[str, questions.QuestionFile]) -> None:
    """`files`: the sides that could be read."""
    corpora = list(cfg.paths.corpora)
    pairs = {side: questions.in_corpora(file.pairs, corpora) for side, file in files.items()}
    counted = " and ".join(f"{len(found):,} {side}" for side, found in pairs.items())
    last = len(list(pairs.values())[-1])
    st.caption(f"{counted} question{'' if last == 1 else 's'} in this experiment's corpora, in "
               f"`{config.shown_path(folder)}`")
    if line := questions.left_out(files, corpora):
        st.caption(questions.plain(line))

    corpus = ALL
    if len(corpora) > 1:
        options = [ALL, *corpora]
        selector.keep_choice(CORPUS_KEY, options, ALL)
        corpus = st.radio("Corpus", options, key=CORPUS_KEY, horizontal=True, persist_state="session",
                          format_func=lambda c: c.capitalize() if c else "All")
    if corpus:
        pairs = {side: questions.in_corpora(files[side].pairs, [corpus]) for side in pairs}

    sides = list(pairs)
    selector.keep_choice(SIDE_KEY, sides, sides[0])
    side = st.radio("Show", sides, key=SIDE_KEY, horizontal=True, persist_state="session",
                    format_func=lambda s: f"{s.capitalize()} ({len(pairs[s]):,})")

    minimums: dict[str, int] = {}
    reason = ALL
    if side == "rejected":
        minimums, problem = questions.recorded_minimums(cfg)
        if problem:
            st.warning(questions.plain(problem))
    with st.container(horizontal=True):
        if side == "rejected":
            reasons = {ALL: "Every reason", **questions.reason_options(pairs[side])}
            selector.keep_choice(REASON_KEY, list(reasons), ALL)
            reason = st.selectbox("Reason", list(reasons), key=REASON_KEY, persist_state="session",
                                  format_func=reasons.get, width=REASON_WIDTH)
        # The types of both sides, so that the choice stays when the other side is shown.
        types = [ALL, *questions.question_types(cfg, [pair for found in pairs.values() for pair in found])]
        selector.keep_choice(TYPE_KEY, types, ALL)
        kind = st.selectbox("Question type", types, key=TYPE_KEY, persist_state="session", width=TYPE_WIDTH,
                            format_func=lambda t: t or "Every type")
        search = st.text_input("Search", key=SEARCH_KEY, persist_state="session", width=SEARCH_WIDTH,
                               placeholder="question, answer or id")
    passages = st.toggle("Show the passages", value=True, key=PASSAGES_KEY, persist_state="session")

    matching = questions.select(pairs[side], kind, reason, search)
    page_key = _page_key((experiment.key, corpus, side, reason, kind, search.casefold().split()))
    if not matching:
        st.text("No question matches these filters." if pairs[side] else f"No {side} questions here.")
        return
    with st.container(horizontal=True, vertical_alignment="center"):
        line = st.empty()                                   # left of the buttons, which give the page
        # A page that no longer exists, after a file was replaced by a shorter one, is page 1 to Streamlit.
        number = st.pagination(math.ceil(len(matching) / questions.PER_PAGE), key=page_key, persist_state="session")
        line.markdown(questions.shown_text(number, len(matching)), width="content")

    documents = questions.Documents(cfg)
    kept = {str(pair.id): pair for pair in files["kept"].pairs} if "kept" in files else {}
    first = (number - 1) * questions.PER_PAGE
    for at, pair in enumerate(matching[first:first + questions.PER_PAGE], start=first):
        with st.container(border=True):
            after_answer = _question(documents, pair, files[side].path, passages)
            if side == "rejected":
                with after_answer, _part():
                    _rejection(pair, minimums, kept)
            with _part():
                _scores(pair, key=f"{page_key}:scores:{at}")


def _page_key(showing: tuple) -> str:
    """The key of the page buttons. Another experiment or filter makes it another widget, which starts at page 1."""
    before, changes = st.session_state.get(SHOWING_KEY, (None, 0))
    if before != showing:
        changes += 1
        st.session_state[SHOWING_KEY] = (showing, changes)
    return f"{PAGE_KEY}:{changes}"


@contextmanager
def _part() -> Iterator[None]:
    """A part of a card: an unexpected value inside a record costs one line."""
    try:
        yield
    except Exception as e:
        st.warning(questions.plain(f"This part of the record can't be shown: {type(e).__name__}: {e}"))


# --------------------------------------------------------------------------------------
# A question, without the filter's decision
# --------------------------------------------------------------------------------------

def _question(documents: questions.Documents, pair: QAPair, record_file: Path, passages: bool) -> DeltaGenerator:
    """The caption, the question, the answer and the passage; never the filter's decision. Returns the empty place
    between the answer and the passage, for what the caller wants to say there."""
    excerpt = None
    with _part():
        excerpt = documents.excerpt(pair, record_file, passages)
    with _part():
        meta = pair.meta if isinstance(pair.meta, dict) else {}
        about = [excerpt.title if excerpt else pair.doc_id, questions.section_text(meta.get("section_path")),
                 pair.question_type, "two paragraphs" if pair.kind == "two_span" else "", pair.id]
        st.caption(" · ".join(questions.plain(text) for text in about if text))
    with _part():
        st.markdown(f"**{questions.plain(pair.question) or '(no question)'}**")
        st.markdown(f"Answer: {questions.plain(pair.answer)}")
    after_answer = st.container()
    if excerpt:
        with _part():
            _passage(excerpt)
    return after_answer


def _passage(excerpt: questions.Excerpt) -> None:
    for passage in excerpt.passages:
        st.caption(" · ".join(filter(None, [passage.label or "Passage", questions.plain(passage.section)])))
        st.markdown(questions.highlighted(passage.paragraphs))
    if excerpt.outside:
        st.caption("Evidence outside the passage")
        st.markdown(questions.highlighted(excerpt.outside))
    if excerpt.problem:
        st.warning(questions.plain(excerpt.problem))
        if excerpt.quotes:
            st.markdown("Evidence as recorded:\n\n" + "\n".join(f"- {questions.plain(q)}" for q in excerpt.quotes))


# --------------------------------------------------------------------------------------
# The filter's decision
# --------------------------------------------------------------------------------------

def _rejection(pair: QAPair, minimums: dict[str, int], kept: dict[str, QAPair]) -> None:
    lines = questions.why_rejected(pair, minimums, kept)
    st.markdown("Why it was rejected:\n\n" + "\n".join(f"- {questions.plain(line)}" for line in lines))


def _scores(pair: QAPair, key: str) -> None:
    """The critic's scores and notes, closed; nothing for a pair it didn't score. `key`: of this question's place among
    those that match, or an opened one would stay open for the question that takes its place on another page."""
    found = questions.critic_scores(pair)
    if found:
        with st.expander("The critic's scores", key=key):
            st.markdown("\n".join(f"- {questions.plain(name)}: {questions.plain(text)}" for name, text in found))
