"""The Questions screen: the kept and the rejected questions of the selected experiment, each with its passage and, for
a rejected one, why, and hand labelling of the sample `filter-qa` draws (docs/ui.md). It only draws; what it reads,
writes and works out is in `questions.py` and `labelling.py`, which have no Streamlit in them.

Under the experiment selector, a switch between two views. A link may name the one to open (`?view=`, as the Run
screen's to the labelling does): it is taken once and leaves the URL.

Browse, top to bottom: the counts and their folder, the corpus, kept or rejected, the filters (reason, question type,
search), the passages toggle, and ten questions with their page buttons. A change of the experiment or of a filter goes
back to page 1.

Label the sample: one question at a time with a note and the buttons "Good" and "Bad", and, once every question has a
label, how often the critic and the checks agree with them, the same form in a closed expander, and the questions where
they disagree. A click that saved nothing (the write failed, or it was the end of a double click) is reported by the
next draw: under the question's buttons, else under the title, and by `app.py` on another screen.

One function draws a question, its answer and its passage, and another the filter's decision, so that hand labelling
shows the first without the second: until all are labelled, nothing in that view may tell whether a question was kept.
So it gives the passage raw.jsonl as the record's file, not filtered.jsonl or rejected.jsonl.

A question file that is missing or can't be read costs its own side one line that names it. So does one with a line that
doesn't fit `QAPair` (a field missing or too many, evidence that is no list), since it can't be trusted to be complete.
A value of an unexpected shape inside a record that fits costs its own part of a card. Never the page.

Reads:  everything `questions` and `labelling` read
Writes: runs/<run_id>/qa_labels.csv, through `labelling.save` when a label button is clicked
Used by: ui/app.py (`page` and `report_not_saved`); ui/results_page.py and ui/run_page.py link to `page`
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
from chunkeval.ui import labelling, questions, run_page, runner, selector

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
VIEW_KEY = "questions:view"
VIEW_PARAM = "view"                         # in the URL of a link: the view to open
BROWSE, LABEL = "browse", "label"
VIEWS = {BROWSE: "Browse", LABEL: "Label the sample"}
# Session state of hand labelling. The first two are each followed by the experiment's key and the sample's token, so
# that another sample starts without them.
TURN_KEY = "labelling:turn"                 # the page buttons: the number of the question shown
SAVED_KEY = "labelling:saved"               # the line on what was last saved
CHANGE_KEY = "labelling:change"             # the expander for changing a label, followed by the experiment's key
LAST_KEY = "labelling:last"                 # what `labelling.double_click` takes
NOTICE_KEY = "labelling:notice"             # (question, whether the write failed, line) of a click that saved nothing
IGNORED = "Click ignored, nothing saved: it came right after the last save. Read this question, then click again."
WHAT_IS_GOOD = ("Label it **good** when the question makes sense on its own and has one clear answer, and the passage "
                "fully supports the answer given; otherwise **bad**.")


def page() -> None:
    """The page `app.py` registers."""
    render(run_page.default_services())


def render(svc: runner.Services) -> None:
    st.title("Questions")
    unshown = st.empty()        # for a click that saved nothing, when no question drawn below takes it
    chosen = selector.select_config(svc)
    if chosen is not None:
        _views(*chosen)
    with unshown:
        report_not_saved()


def report_not_saved(of_question: str | None = None) -> None:
    """Say, once, why the last label click saved nothing, if it did. With `of_question`, only if it was on that question:
    the call under its buttons. Every draw ends up in a call without it, so the line can't turn up later."""
    notice = st.session_state.get(NOTICE_KEY)
    if notice is None or of_question not in (None, notice[0]):
        return
    del st.session_state[NOTICE_KEY]
    _, failed, text = notice
    (st.error if failed else st.warning)(questions.plain(text))


def _views(experiment: runner.Experiment, cfg: Config) -> None:
    linked = st.query_params.get(VIEW_PARAM)
    if linked is not None:
        if linked in VIEWS:
            st.session_state[VIEW_KEY] = linked
        del st.query_params[VIEW_PARAM]         # once: left there, it would undo a later switch
    selector.keep_choice(VIEW_KEY, list(VIEWS), BROWSE)
    view = st.segmented_control("View", list(VIEWS), key=VIEW_KEY, required=True, persist_state="session",
                                format_func=VIEWS.get)
    with st.spinner("Reading the questions …"):         # the first time also loads the stage's modules
        files = questions.question_files(cfg)
    if view == LABEL:
        _label_view(experiment, cfg, files)
    else:
        _browse_view(experiment, cfg, files)


def _browse_view(experiment: runner.Experiment, cfg: Config, files: dict[str, questions.QuestionFile]) -> None:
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
# Hand labelling
# --------------------------------------------------------------------------------------

def _label_view(experiment: runner.Experiment, cfg: Config, files: dict[str, questions.QuestionFile]) -> None:
    sample = labelling.read_sample(cfg, files)
    if sample.problem:
        st.info(sample.problem)
        return
    if sample.unmatched:
        st.caption(sample.unmatched)
    path = labelling.labels_path(cfg)
    try:
        labels = labelling.read_labels(path)
    except labelling.LabelsError as e:
        st.warning(labelling.untrusted_line(e))
        return
    documents = questions.Documents(cfg)
    of_sample = f"{experiment.key}:{sample.token}"
    if sample.labelled(labels) < len(sample.items):
        st.caption("The filter's decisions are shown once all are labelled.")
        _one_question(experiment, of_sample, path, documents, sample.items, labels)
        _saved_line(of_sample)
    else:
        _results(experiment, of_sample, cfg, files, path, documents, sample.items, labels)


def _one_question(experiment: runner.Experiment, of_sample: str, path: Path, documents: questions.Documents,
                  items: tuple[labelling.Item, ...], labels: dict[labelling.Key, labelling.Label],
                  in_sight: bool = True) -> None:
    """One question of the sample without the filter's decision, the page buttons and the form. It opens at the first
    question without a label. The keys of the form and its widgets hold the question, not its place. `in_sight`: false in
    a closed expander, where a line on a click that saved nothing wouldn't be seen."""
    keys = [item.key for item in items]
    turn_key = f"{TURN_KEY}:{of_sample}"
    done = sum(key in labels for key in keys)
    with st.container(horizontal=True, vertical_alignment="center"):
        line = st.empty()                                   # left of the buttons, which give the question
        first = (labelling.next_unlabelled(keys, labels, -1) or 0) + 1      # where it opens, until something is chosen
        number = st.pagination(len(items), default=first, key=turn_key, persist_state="session")
        line.markdown(f"Question {number:,} of {len(items):,} · {done:,} labelled", width="content")
    item = items[number - 1]
    with st.container(border=True):
        _question(documents, item.pair, documents.raw, True)
    st.markdown(WHAT_IS_GOOD)
    saved = labels.get(item.key)
    if saved:
        st.markdown(f"Your label: **{labelling.SAID[saved.label]}**")
    token = labelling.token(item.key)
    of_question = f"{experiment.key}:{token}"
    note_key = f"labelling:note:{of_question}"
    seen_key = f"labelling:seen:{of_question}"              # the saved note the box was last drawn with
    note = saved.notes if saved else ""
    notice = st.session_state.get(NOTICE_KEY)
    unsaved = notice is not None and notice[0] == of_question
    typed = note_key in st.session_state and st.session_state[note_key] != st.session_state.get(seen_key)
    # The box takes the saved note, also one that another tab has saved since it was drawn: under the same key Streamlit
    # ignores a changed `value=`. After a click that saved nothing, what was typed stays.
    if note_key not in st.session_state or (st.session_state.get(seen_key) != note and not (unsaved and typed)):
        st.session_state[note_key] = note
    st.session_state[seen_key] = note
    # Enter in the note must not label the question.
    with st.form(f"labelling:form:{of_question}", enter_to_submit=False, border=False):
        st.text_area("Note (optional)", key=note_key)
        with st.container(horizontal=True):
            for label, name in labelling.SAID.items():
                st.form_submit_button(name.capitalize(), key=f"labelling:{name}:{of_question}", on_click=_save,
                                      args=(of_sample, of_question, path, keys, item.key, label, note_key))
    if in_sight:
        report_not_saved(of_question)


def _save(of_sample: str, of_question: str, path: Path, keys: list[labelling.Key], key: labelling.Key, label: int,
          note_key: str) -> None:
    """A label button's `on_click`. `key` is the question the button was drawn under, never "the current one": a click
    the browser sent before it had drawn the next question must not label the next one."""
    at = keys.index(key)
    turn_key = f"{TURN_KEY}:{of_sample}"
    st.session_state[turn_key] = at + 1                         # where it stays when nothing is saved
    if labelling.double_click(st.session_state.get(LAST_KEY), path, key):
        st.session_state[NOTICE_KEY] = (of_question, False, IGNORED)
        return
    try:
        labels = labelling.save(path, key, label, st.session_state.get(note_key) or "")
    except (OSError, ValueError, labelling.LabelsError) as e:
        st.session_state[NOTICE_KEY] = (of_question, True, f"The label wasn't saved: {type(e).__name__}: {e}")
        return
    st.session_state.pop(NOTICE_KEY, None)          # of an earlier click whose draw this one cut off: no longer so
    st.session_state[LAST_KEY] = (path, key, labelling.clock())
    st.session_state[f"{SAVED_KEY}:{of_sample}"] = (
        f"Saved: question {at + 1:,} of {len(keys):,} labelled {labelling.SAID[label]}.")
    following = labelling.next_unlabelled(keys, labels, at)
    if following is not None:
        st.session_state[turn_key] = following + 1


def _saved_line(of_sample: str) -> None:
    line = st.session_state.get(f"{SAVED_KEY}:{of_sample}")
    if line:
        st.caption(line)


def _results(experiment: runner.Experiment, of_sample: str, cfg: Config, files: dict[str, questions.QuestionFile],
             path: Path, documents: questions.Documents, items: tuple[labelling.Item, ...],
             labels: dict[labelling.Key, labelling.Label]) -> None:
    """Every question has a label: the agreement, the form to change one, and the disagreements."""
    found = labelling.agreement(items, labels)
    sentence = labelling.critic_sentence(found)
    if sentence:
        st.markdown(sentence)
    agreeing = [labelling.share(right, total) for _, total, right in found.rows]
    st.table({"What the filter did": [name for name, _, _ in found.rows],
              "Questions": [total for _, total, _ in found.rows],
              "Your labels agree": agreeing},
             hide_index=True,
             alt="Questions your labels agree with, by what the filter did: "
                 + "; ".join(f"{name}, {text}" for (name, _, _), text in zip(found.rows, agreeing)))
    st.caption("Half of the sample was drawn from the kept and half from the rejected questions, so the share over the "
               "whole sample isn't the share over all questions.")
    change_key = f"{CHANGE_KEY}:{experiment.key}"
    if not st.session_state.get(change_key):            # else it is under the expander's buttons
        _saved_line(of_sample)
    # Stateful, so that what is drawn above it can't close it.
    with st.expander("Change a label", key=change_key, on_change="rerun"):
        is_open = bool(st.session_state.get(change_key))
        _one_question(experiment, of_sample, path, documents, items, labels, in_sight=is_open)
        if is_open:
            _saved_line(of_sample)

    st.subheader("Where your labels and the filter disagree")
    if not found.disagreements:
        st.markdown("Your labels and the filter agree on every question.")
        return
    minimums, problem = questions.recorded_minimums(cfg)
    if problem:
        st.warning(questions.plain(problem))
    kept = {str(pair.id): pair for pair in files["kept"].pairs}
    for title, group in found.disagreements:
        st.markdown(f"#### {title} ({len(group):,})")
        for item in group:
            with st.container(border=True):
                after_answer = _question(documents, item.pair, files[item.side].path, True)
                with after_answer, _part():
                    note = labels[item.key].notes
                    if note:
                        st.markdown(f"Your note: {questions.plain(note)}")
                    if item.side == "rejected":
                        _rejection(item.pair, minimums, kept)
                with _part():
                    _scores(item.pair, key=f"labelling:scores:{experiment.key}:{labelling.token(item.key)}")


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
