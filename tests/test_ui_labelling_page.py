"""ui/questions_page.py, the view "Label the sample", with Streamlit's AppTest: that nothing on it tells a kept question
from a rejected one, labelling through the buttons up to the agreement, late and double clicks, going back and changing a
label, a save that fails, another tab's note, another sample, the finished study, and the choices kept across views,
experiments and screens.

Offline, under tmp_path, on the made-up workspace of test_ui_questions.py. The logic is test_ui_labelling.py's.
"""
import re
import shutil
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from chunkeval.qa import filtering
from chunkeval.ui import labelling, questions_page, run_page, runner, system_panel
from test_ui_labelling import full_disk, sample_of, write_sample
from test_ui_questions import make_doc, pair, rejected, write_workspace
from test_ui_questions_page import (asked, captions, choose, highlights, line, open_page, read, run, side, texts, turn,
                                    warnings)
from test_ui_results_page import go_to, make_services, snapshot
from test_ui_system import make_world, net, procs, world  # noqa: F401  (fixtures: the system check's outside world)

CRITIC = {"specificity": {"score": 2, "reason": "too broad"}}


class Clock:
    """The page's clock: at every look it is `step` seconds later."""
    now, step = 1000.0, 10.0

    def __call__(self):
        self.now += self.step
        return self.now


@pytest.fixture(autouse=True)
def clock(monkeypatch):
    """The tests click faster than a person, which the page would take for double clicks: its own clock instead."""
    clock = Clock()
    monkeypatch.setattr(labelling, "clock", clock)
    return clock


@pytest.fixture
def made(ui_configs, tmp_path):
    """A config on an empty data folder. Returns (its config, services)."""
    ui_configs.write()
    return ui_configs.load(), make_services(ui_configs.configs_dir, tmp_path)


def mixed(cfg):
    """A sample of four, in this order: kept, rejected by the critic, kept, rejected by the checks."""
    doc = make_doc()
    records = [pair(doc, 1, question="The first one?", decision={"critic": {"usefulness": {"score": 5}}}),
               rejected(doc, 2, ["critic_specificity: 2"], "critic", question="The second one?",
                        extra={"critic": CRITIC}),
               pair(doc, 3, question="The third one?"),
               rejected(doc, 4, question="The fourth one?")]
    write_workspace(cfg, [doc], kept=[records[0], records[2]], rejects=[records[1], records[3]])
    write_sample(cfg, records)
    return records


def open_labelling(services):
    at = open_page(services)
    return choose_view(at, "label")


def choose_view(at, view):
    at.segmented_control(key="questions:view").set_value(view)
    return run(at)


def button(at, name):
    return next(b for b in at.button if b.label == name)


def click(at, name, note=None):
    if note is not None:
        at.text_area[0].set_value(note)
    button(at, name).click()
    return run(at)


def place(at):
    """(the question shown, of how many, how many are labelled)."""
    found = next(m for m in (re.match(r"Question (\d+) of (\d+) · (\d+) labelled", x.value) for x in at.main.markdown) if m)
    return tuple(map(int, found.groups()))


def question(at):
    return asked(at)[0]


def label_of(at):
    return next((read(m.value) for m in at.main.markdown if m.value.startswith("Your label")), None)


def saved_lines(at):
    return [c for c in captions(at) if c.startswith("Saved")]


def errors(at):
    return [read(e.value) for e in at.error]


def ignored(at):
    """Whether the page says that it ignored the last click."""
    return [read(w.value) for w in at.warning] == [questions_page.IGNORED]


def labelled(cfg):
    """Question -> (label, note), as the file holds them."""
    return {key[2]: (found.label, found.notes)
            for key, found in labelling.read_labels(labelling.labels_path(cfg)).items()}


def nodes(node):
    yield node
    for child in getattr(node, "children", {}).values():
        yield from nodes(child)


def everything(at):
    """All that the page holds, widgets and their labels included, without the widgets' ids and with every number as N,
    so that two questions that differ only in their number give the same."""
    found = []
    for node in nodes(at.main):
        proto = getattr(node, "proto", None)
        if proto is not None:
            kept = [text for text in str(proto).splitlines() if not re.match(r"\s*(id|form_id):", text)]
            found.append((node.type, re.sub(r"\d+", "N", "\n".join(kept))))
    return found


# --------------------------------------------------------------------------------------
# The view
# --------------------------------------------------------------------------------------

def test_browse_is_the_default_and_the_switch_cant_be_emptied(made):
    cfg, services = made
    mixed(cfg)
    at = open_page(services)
    view = at.segmented_control(key="questions:view")
    assert view.value == "browse" and view.options == ["Browse", "Label the sample"] and view.proto.required
    assert side(at).options == ["Kept (2)", "Rejected (2)"] and len(asked(at)) == 2
    assert captions(at)[0].startswith("2 kept and 2 rejected questions")
    choose_view(at, "label")
    assert [r.key for r in at.radio] == [] and len(asked(at)) == 1 and place(at) == (1, 4, 0)


@pytest.mark.parametrize("offsets", ["good", "outside the text"])
def test_nothing_gives_the_decision_away(made, offsets):
    cfg, services = made
    doc = make_doc()
    decisions = [{"critic": CRITIC},
                 {"stage": "checks", "reasons": ["not_a_question"]},
                 {"stage": "critic", "reasons": ["critic_specificity: 2"], "critic": CRITIC}]
    records = [pair(doc, n, question=f"Question number {n}?", decision=decision)
               for n, decision in enumerate(decisions, start=1)]
    if offsets != "good":
        for record in records:
            record.meta["unit_spans"] = [[0, 100000]]
    write_workspace(cfg, [doc], kept=records[:1], rejects=records[1:])
    write_sample(cfg, records)
    at = open_labelling(services)

    def walk():
        found = []
        for number in (2, 3, 1):
            turn(at, number)
            assert question(at) == f"Question number {number}?"
            found.append(everything(at))
        return found

    second, third, first = walk()
    assert first == second == third
    if offsets == "good":
        assert highlights(at)
    else:
        assert "offsets of this question" in warnings(at)[0] and "raw.jsonl" in warnings(at)[0]
    said = " ".join(text for _, text in first).lower()
    for word in ("kept", "reject", "critic", "filtered.jsonl", "rejected.jsonl", "filtered\\\\.jsonl",
                 "rejected\\\\.jsonl", "score", "too broad", "agree", "question mark"):
        assert word not in said, word
    assert "The filter's decisions are shown once all are labelled." in captions(at)
    assert not at.expander and not at.table and not at.subheader

    turn(at, 1)
    click(at, "Good")                                  # two labelled: the labelled ones look alike too
    click(at, "Good")
    second, third, first = walk()
    assert first == second and third != first
    said = " ".join(text for _, text in first + third).lower()
    assert not at.expander and not at.table and "reject" not in said and "agree" not in said


# --------------------------------------------------------------------------------------
# Labelling
# --------------------------------------------------------------------------------------

def test_labelling_all_of_them_up_to_the_agreement(made):
    cfg, services = made
    mixed(cfg)
    at = open_labelling(services)
    assert place(at) == (1, 4, 0) and question(at) == "The first one?" and label_of(at) is None
    assert at.pagination[0].num_pages == 4 and highlights(at) and not saved_lines(at)
    assert [b.label for b in at.button] == ["Good", "Bad"] and at.text_area[0].label == "Note (optional)"
    assert not at.main.get("form")[0].proto.form.enter_to_submit
    assert "makes sense on its own and has one clear answer" in texts(at)

    click(at, "Good")
    assert place(at) == (2, 4, 1) and question(at) == "The second one?"
    assert saved_lines(at) == ["Saved: question 1 of 4 labelled good."]
    click(at, "Good", "it is fine")
    assert at.text_area[0].value == ""                          # the next question's own, empty
    note = 'Too vague, "which site"?\nSee ≥ 2 :smile: http://x.org'
    click(at, "Bad", note)
    assert place(at) == (4, 4, 3) and saved_lines(at) == ["Saved: question 3 of 4 labelled bad."]
    assert not at.table and not at.expander
    click(at, "Bad")
    assert labelled(cfg) == {"The first one?": (1, ""), "The second one?": (1, "it is fine"),
                             "The third one?": (0, note), "The fourth one?": (0, "")}

    assert "The critic agrees with your labels on 1 of 3 questions it gave a verdict on (33%)." in texts(at)
    table = at.table[0].value
    assert list(table.columns) == ["What the filter did", "Questions", "Your labels agree"]
    assert table.values.tolist() == [["Kept", 2, "1 of 2 (50%)"], ["Rejected by the critic", 1, "0 of 1 (0%)"],
                                     ["Rejected by the checks", 1, "1 of 1 (100%)"]]
    assert "Kept, 1 of 2 (50%)" in at.table[0].proto.alt
    assert any(c.startswith("Half of the sample was drawn from the kept") for c in captions(at))
    assert [e.label for e in at.expander if e.label == "Change a label"] == ["Change a label"]
    assert not at.expander[0].proto.expanded
    assert saved_lines(at) == ["Saved: question 4 of 4 labelled bad."]      # seen while the expander is closed

    order = [node.type if node.type != "markdown" else node.value for node in nodes(at.main)]
    order = [next(n for n, text in enumerate(order) if str(text).startswith(start))
             for start in ("The critic agrees", "table", "expander", "#### Kept, but")]
    assert order == sorted(order)
    assert [read(s.value) for s in at.subheader] == ["Where your labels and the filter disagree"]
    assert [m.value for m in at.main.markdown if m.value.startswith("####")] == [
        "#### Kept, but labelled bad (1)", "#### Rejected, but labelled good (1)"]
    assert asked(at)[1:] == ["The third one?", "The second one?"]           # [0] is the expander's
    assert f"Your note: {' '.join(note.split())}" in texts(at)
    assert "Your note: it is fine" in texts(at)
    reasons = [read(m.value) for m in at.main.markdown if m.value.startswith("Why it was rejected:")]
    assert reasons == ["Why it was rejected:\n\n- Low specificity: 2 of 5. too broad"]
    assert [e.label for e in at.expander] == ["Change a label", "The critic's scores"]


def test_the_card_of_a_disagreement_has_the_scores_of_the_browsing_view(made):
    cfg, services = made
    doc = make_doc()
    record = pair(doc, decision={"critic": CRITIC})
    write_workspace(cfg, [doc], kept=[record])
    write_sample(cfg, [record])
    at = open_labelling(services)
    click(at, "Bad")
    assert [e.label for e in at.expander] == ["Change a label", "The critic's scores"]
    assert "specificity: 2 of 5. too broad" in read(at.expander[1].markdown[0].value)
    assert "Why it was rejected" not in texts(at) and "Your note" not in texts(at)


def test_no_disagreement_and_no_verdict_are_said_and_left_out(made):
    cfg, services = made
    doc = make_doc()
    record = rejected(doc, 1)
    write_workspace(cfg, [doc], rejects=[record])
    write_sample(cfg, [record])
    at = open_labelling(services)
    click(at, "Bad")
    assert "Your labels and the filter agree on every question." in texts(at)
    assert "The critic agrees" not in texts(at) and len(at.table) == 1
    assert not [m for m in at.main.markdown if m.value.startswith("####")]


def test_another_threshold_run_changes_what_is_compared(made):
    cfg, services = made
    records = mixed(cfg)
    at = open_labelling(services)
    for _ in records:
        click(at, "Good")
    assert "on 2 of 3 questions" in texts(at)
    records[1].meta.pop("filter")                                   # filter-qa ran again and kept it
    records[1].meta["filter"] = {"critic": CRITIC}
    write_workspace(cfg, [make_doc()], kept=records[:3], rejects=records[3:])
    run(at)
    assert "on 3 of 3 questions" in texts(at) and at.table[0].value.values.tolist()[0] == ["Kept", 3, "3 of 3 (100%)"]


def test_it_opens_at_the_first_question_without_a_label(made):
    cfg, services = made
    mixed(cfg)
    items = sample_of(cfg).items
    for item in items[:2]:
        labelling.save(labelling.labels_path(cfg), item.key, labelling.GOOD, "")
    at = open_labelling(services)
    assert place(at) == (3, 4, 2) and question(at) == "The third one?"


def test_after_a_save_the_next_one_without_a_label_going_round(made):
    cfg, services = made
    mixed(cfg)
    at = open_labelling(services)
    turn(at, 3)
    click(at, "Good")
    assert place(at) == (4, 4, 1)
    click(at, "Good")
    assert place(at) == (1, 4, 2)                                   # round to the start
    turn(at, 2)
    click(at, "Good")
    assert place(at) == (1, 4, 3)


def test_going_back_shows_the_label_and_the_note(made):
    cfg, services = made
    mixed(cfg)
    at = open_labelling(services)
    click(at, "Bad", "two\nlines")
    click(at, "Good")
    turn(at, 1)
    assert question(at) == "The first one?" and label_of(at) == "Your label: **bad**"
    assert at.text_area[0].value == "two\nlines"
    click(at, "Good", "changed my mind")
    assert labelled(cfg)["The first one?"] == (1, "changed my mind")
    assert place(at) == (3, 4, 2)                                   # the next one without a label
    turn(at, 1)
    assert label_of(at) == "Your label: **good**" and at.text_area[0].value == "changed my mind"


def test_changing_a_label_in_the_expander_after_completion(made):
    cfg, services = made
    records = mixed(cfg)
    at = open_labelling(services)
    for _ in records:
        click(at, "Good")
    key = at.expander[0].key
    at.session_state[key] = True                                    # opened
    run(at)
    assert at.expander[0].proto.expanded
    turn(at, 2)
    assert question(at) == "The second one?" and label_of(at) == "Your label: **good**"
    assert at.expander[0].proto.expanded
    click(at, "Bad", "no")
    assert at.expander[0].key == key and at.expander[0].proto.expanded       # open, at the same question
    assert place(at) == (2, 4, 4) and label_of(at) == "Your label: **bad**" and at.text_area[0].value == "no"
    assert labelled(cfg)["The second one?"] == (0, "no")
    assert "on 3 of 3 questions" in texts(at)
    assert saved_lines(at) == ["Saved: question 2 of 4 labelled bad."]
    assert [c.value for c in at.expander[0].caption if c.value.startswith("Saved")]      # under its buttons


def test_a_late_click_saves_the_same_question_again_and_labels_no_other(made, clock):
    cfg, services = made
    mixed(cfg)
    at = open_labelling(services)
    clock.step = 0                                      # at once: the same question, so no double click
    at.text_area[0].set_value("noted")
    button(at, "Good").click()
    other = button(at, "Bad").id
    sent = at._tree.get_widget_states()
    # A browser sends the clicked button only. AppTest also sends "Bad" as False, which Streamlit takes for a change.
    browser = type(sent)(widgets=[widget for widget in sent.widgets if widget.id != other])
    run(at)
    assert place(at) == (2, 4, 1) and labelled(cfg) == {"The first one?": (1, "noted")}
    labelling.save(labelling.labels_path(cfg), sample_of(cfg).items[0].key, labelling.BAD, "")  # to see what saves
    at._run(browser)                                    # the click again, sent before the next question was drawn
    assert not at.exception and not at.warning
    assert labelled(cfg) == {"The first one?": (1, "noted")} and place(at) == (2, 4, 1)


def test_a_click_on_the_next_question_right_after_a_save_is_ignored(made, clock):
    cfg, services = made
    mixed(cfg)
    at = open_labelling(services)
    clock.step = 0
    click(at, "Good")
    clock.now += labelling.DOUBLE_CLICK_SECONDS - 0.01
    click(at, "Good", "typed")                          # the second half of a slow double click
    assert labelled(cfg) == {"The first one?": (1, "")}
    assert place(at) == (2, 4, 1) and question(at) == "The second one?" and label_of(at) is None
    assert ignored(at) and at.text_area[0].value == "typed"
    clock.now += 0.02                                   # counted from the save, not from the ignored click
    click(at, "Good")
    assert labelled(cfg)["The second one?"] == (1, "typed") and place(at) == (3, 4, 2) and not at.warning


def test_right_after_a_save_the_same_question_can_be_saved_again_and_no_other(made, clock):
    cfg, services = made
    records = mixed(cfg)
    at = open_labelling(services)
    for _ in records:
        click(at, "Good")
    at.session_state[at.expander[0].key] = True
    run(at)
    turn(at, 2)
    clock.step = 0
    clock.now += 10                                     # long after the last save
    click(at, "Bad")
    assert labelled(cfg)["The second one?"] == (0, "")
    click(at, "Good")                                   # at once, on the same question
    assert labelled(cfg)["The second one?"] == (1, "") and not at.warning
    turn(at, 3)
    click(at, "Bad")                                    # at once, on another one
    assert labelled(cfg)["The third one?"] == (1, "") and ignored(at) and ignored(at.expander[0])
    run(at)
    assert not at.warning


def test_a_save_that_fails_keeps_the_question_and_the_note(made, monkeypatch):
    cfg, services = made
    mixed(cfg)
    at = open_labelling(services)
    turn(at, 2)
    with monkeypatch.context() as broken:
        broken.setattr(labelling.os, "replace", full_disk)
        click(at, "Good", "keep me")
    assert [read(e.value) for e in at.error] == ["The label wasn't saved: OSError: [Errno 28] No space left on device"]
    assert place(at) == (2, 4, 0) and at.text_area[0].value == "keep me" and not saved_lines(at)
    assert not labelling.labels_path(cfg).exists()
    click(at, "Good")
    assert not at.error and labelled(cfg) == {"The second one?": (1, "keep me")} and place(at) == (3, 4, 1)


def test_after_a_save_no_line_is_left_on_an_earlier_click(made):
    cfg, services = made
    mixed(cfg)
    at = open_labelling(services)
    # What a click leaves whose draw the next one cuts off before the line is shown.
    at.session_state[questions_page.NOTICE_KEY] = ("its question", True, "The label wasn't saved: OSError")
    click(at, "Good")
    assert list(labelled(cfg)) == ["The first one?"] and saved_lines(at)
    assert not at.error and not at.warning


def test_a_failed_save_is_said_when_the_run_folder_is_gone_by_then(made):
    cfg, services = made
    records = mixed(cfg)
    at = open_labelling(services)
    button(at, "Good").click()
    shutil.rmtree(cfg.paths.runs_dir / cfg.run_id)
    run(at)
    assert len(at.info) == 1 and "No sample to label" in at.info[0].value
    assert len(at.error) == 1 and errors(at)[0].startswith("The label wasn't saved: FileNotFoundError")
    labelling.sample_path(cfg).parent.mkdir()
    write_sample(cfg, records)
    run(at)
    assert place(at) == (1, 4, 0) and not at.error


def test_a_failed_save_is_said_when_its_question_is_no_longer_offered(made, monkeypatch):
    cfg, services = made
    records = mixed(cfg)
    at = open_labelling(services)
    turn(at, 2)
    button(at, "Good").click()
    write_workspace(cfg, [make_doc()], kept=[records[0], records[2]], rejects=[records[3]])
    monkeypatch.setattr(labelling.os, "replace", full_disk)         # after that: it is the `os` of every module
    run(at)
    assert question(at) == "The first one?" and len(at.error) == 1 and "wasn't saved" in errors(at)[0]
    run(at)
    assert not at.error


@pytest.mark.parametrize("shown", ["browsing", "a closed expander"])
def test_a_failed_save_is_said_on_a_draw_without_its_buttons_in_sight(made, monkeypatch, shown):
    cfg, services = made
    records = mixed(cfg)
    at = open_labelling(services)
    if shown == "a closed expander":
        for _ in records:
            click(at, "Good")
        key = at.expander[0].key
        at.session_state[key] = True
        run(at)
    monkeypatch.setattr(labelling.os, "replace", full_disk)
    button(at, "Bad").click()
    if shown == "browsing":                             # one request with the click
        at.segmented_control(key="questions:view").set_value("browse")
    else:
        at.session_state[key] = False
    run(at)
    assert len(at.error) == 1 and "wasn't saved" in errors(at)[0]
    assert not [e for e in at.expander if len(e.error)]
    if shown == "browsing":
        choose_view(at, "label")
    else:
        run(at)
    assert not at.error


def test_a_failed_save_is_said_on_another_screen(ui_configs, tmp_path, world, monkeypatch):
    ui_configs.write()
    mixed(ui_configs.load())
    services = make_services(ui_configs.configs_dir, tmp_path)
    monkeypatch.setattr(run_page, "default_services", lambda: services)
    monkeypatch.setattr(system_panel, "default_world", lambda: world)
    at = run(AppTest.from_file(str(Path(run_page.__file__).with_name("app.py")), default_timeout=30))
    go_to(at, "Questions")
    choose_view(at, "label")
    monkeypatch.setattr(labelling.os, "replace", full_disk)
    button(at, "Good").click()
    go_to(at, "Run")                                    # one request with the click
    assert [e for e in errors(at) if e.startswith("The label wasn't saved")]
    go_to(at, "Questions")
    assert not at.error


def test_another_tabs_note_is_shown_and_not_erased(made, monkeypatch):
    cfg, services = made
    mixed(cfg)
    first, second = open_labelling(services), open_labelling(services)
    turn(first, 2)
    turn(second, 2)
    click(first, "Bad", "from the first tab")
    run(second)
    assert question(second) == "The second one?" and label_of(second) == "Your label: **bad**"
    assert second.text_area[0].value == "from the first tab"
    click(second, "Good")
    assert labelled(cfg)["The second one?"] == (1, "from the first tab")

    turn(second, 2)
    turn(first, 2)
    click(first, "Bad", "newer")
    with monkeypatch.context() as broken:               # the second tab clicks before it was drawn again, and in vain
        broken.setattr(labelling.os, "replace", full_disk)
        click(second, "Good", "mine")
    run(second)
    assert second.text_area[0].value == "mine"          # what was typed stays


@pytest.mark.parametrize("typed", ["", "mine"])
@pytest.mark.parametrize("how", ["failed", "ignored"])
def test_another_tabs_note_after_a_click_that_saved_nothing(made, monkeypatch, clock, how, typed):
    cfg, services = made
    mixed(cfg)
    first, second = open_labelling(services), open_labelling(services)
    clock.step = 0
    click(second, "Good")                               # its last save, which a click right after it counts from
    turn(first, 2)
    click(first, "Bad", "from the first tab")
    with monkeypatch.context() as broken:               # the second tab clicks before it was drawn again
        if how == "failed":
            broken.setattr(labelling.os, "replace", full_disk)
            clock.now += 10
        click(second, "Good", typed or None)
    assert len(second.error) == 1 if how == "failed" else ignored(second)
    shown = typed or "from the first tab"
    assert label_of(second) == "Your label: **bad**" and second.text_area[0].value == shown
    run(second)
    assert second.text_area[0].value == shown
    clock.now += 10
    click(second, "Good")
    assert labelled(cfg)["The second one?"] == (1, shown)


def test_a_labels_file_that_cant_be_trusted_offers_no_labelling(made):
    cfg, services = made
    mixed(cfg)
    at = open_labelling(services)
    path = labelling.labels_path(cfg)
    path.write_text("mine\n1\n", encoding="utf-8")
    run(at)
    assert len(at.warning) == 1 and "qa_labels.csv" in warnings(at)[0] and "columns" in warnings(at)[0]
    assert "left as it is" in warnings(at)[0] and not at.button and not asked(at)
    assert path.read_text(encoding="utf-8") == "mine\n1\n"


def test_a_labels_file_changed_before_the_click_is_not_overwritten(made):
    cfg, services = made
    mixed(cfg)
    at = open_labelling(services)
    path = labelling.labels_path(cfg)
    path.write_text("mine\n1\n", encoding="utf-8")
    click(at, "Good")
    assert "The label wasn't saved: LabelsError" in read(at.error[0].value) and len(at.warning) == 1
    assert path.read_text(encoding="utf-8") == "mine\n1\n"


def test_no_labelling_is_one_line(made):
    cfg, services = made
    at = open_labelling(services)
    assert len(at.info) == 1 and "No sample to label" in at.info[0].value and not at.button and not at.warning
    assert not cfg.paths.runs_dir.exists()


def test_rows_that_no_longer_match_are_counted_and_not_offered(made):
    cfg, services = made
    records = mixed(cfg)
    write_workspace(cfg, [make_doc()], kept=records[:1])
    at = open_labelling(services)
    assert place(at) == (1, 1, 0) and ("3 of the sample's 4 questions aren't offered: they were deleted or made again "
                                       "since the sample was drawn.") in captions(at)


def test_text_in_the_view_is_escaped(made):
    cfg, services = made
    nasty = "See http://x.org, $5 and :smile: -- [a](b)"
    doc = make_doc(title=nasty)
    record = pair(doc, question=nasty, answer=nasty)
    write_workspace(cfg, [doc], kept=[record])
    write_sample(cfg, [record])
    at = open_labelling(services)
    click(at, "Bad", nasty)
    shown = [e.value for kind in (at.main.markdown, at.main.caption) for e in kind]
    assert any(value.startswith("Your note: ") for value in shown)
    assert not [value for value in shown if "http://" in value or ":smile:" in value or "[a](b)" in value
                or re.search(r"(?<!\\)\$", value)]


# --------------------------------------------------------------------------------------
# What is written
# --------------------------------------------------------------------------------------

def test_the_finished_study_gets_the_labels_file_and_nothing_else(ui_configs, tmp_path):
    ui_configs.write(run_id=runner.READ_ONLY_RUNS[0])
    cfg = ui_configs.load()
    records = mixed(cfg)
    (cfg.paths.runs_dir / cfg.run_id / "config.yaml").write_text("run_id: full_data-v1.0\n", encoding="utf-8")
    services = make_services(ui_configs.configs_dir, tmp_path)
    before = snapshot(tmp_path)
    at = open_labelling(services)
    turn(at, 2)
    turn(at, 1)
    assert snapshot(tmp_path) == before                             # looking writes nothing
    for _ in records:
        click(at, "Good")
    turn(at, 2)
    click(at, "Bad", "changed")
    after = snapshot(tmp_path)
    path = labelling.labels_path(cfg)
    assert path.parent == tmp_path / "runs" / "full_data-v1.0" and len(labelled(cfg)) == 4
    assert set(after) - set(before) == {str(path)} and not set(before) - set(after)
    assert [name for name in before if before[name] != after[name]] == [str(path.parent)]    # its new entry only


def test_browsing_still_writes_nothing_and_filtered_files_are_only_read(made, tmp_path):
    cfg, services = made
    mixed(cfg)
    before = snapshot(tmp_path)
    at = open_labelling(services)
    choose_view(at, "browse")
    choose(at, "questions:show", "rejected")
    assert snapshot(tmp_path) == before
    choose_view(at, "label")
    data = snapshot(cfg.paths.data_dir)
    sample = labelling.sample_path(cfg).read_bytes()
    click(at, "Good")
    assert snapshot(cfg.paths.data_dir) == data and labelling.sample_path(cfg).read_bytes() == sample
    assert not (cfg.paths.runs_dir / ".lock").exists() and filtering.filter_paths(cfg)["filtered"].exists()


# --------------------------------------------------------------------------------------
# The choices that are kept
# --------------------------------------------------------------------------------------

def test_another_sample_starts_without_the_place_and_the_line_of_the_last(made):
    cfg, services = made
    records = mixed(cfg)
    at = open_labelling(services)
    for _ in records:
        click(at, "Good")
    assert saved_lines(at) == ["Saved: question 4 of 4 labelled good."]
    doc = make_doc()                                    # `filter-qa` drew another one
    drawn = [pair(doc, n, question=f"New question {n}?") for n in range(5, 10)]
    write_workspace(cfg, [doc], kept=drawn)
    write_sample(cfg, drawn)
    run(at)
    assert place(at) == (1, 5, 0) and question(at) == "New question 5?" and not saved_lines(at)


def test_the_view_and_the_experiment_keep_each_others_state(ui_configs, tmp_path):
    ui_configs.write()
    ui_configs.write("other", run_id="exp-b")
    mixed(ui_configs.load())
    mixed(ui_configs.load("other"))
    at = open_page(make_services(ui_configs.configs_dir, tmp_path))
    choose(at, "questions:show", "rejected")
    choose(at, "questions:search", "fourth")
    choose_view(at, "label")
    click(at, "Good", "of exp-a")
    turn(at, 3)

    at.selectbox(key="experiment").select("other.yaml")
    run(at)
    assert at.segmented_control(key="questions:view").value == "label"
    assert place(at) == (1, 4, 0) and not saved_lines(at)           # its own place, labels and saved line
    turn(at, 2)
    at.selectbox(key="experiment").select("default.yaml")
    run(at)
    assert place(at) == (3, 4, 1) and saved_lines(at) == ["Saved: question 1 of 4 labelled good."]

    choose_view(at, "browse")
    assert at.selectbox(key="experiment").value == "default.yaml"
    assert side(at).value == "rejected" and at.text_input(key="questions:search").value == "fourth"
    assert asked(at) == ["The fourth one?"] and line(at) == "Question 1 of 1"
    choose_view(at, "label")
    assert place(at) == (3, 4, 1)


def test_the_note_of_one_experiment_is_not_shown_for_another(ui_configs, tmp_path):
    """Two experiments on the same questions: their widgets must not be the same ones."""
    ui_configs.write()
    ui_configs.write("other", run_id="exp-b")
    first, second = ui_configs.load(), ui_configs.load("other")
    second.paths.data_dir = first.paths.data_dir
    path = ui_configs.configs_dir / "other.yaml"
    path.write_text(path.read_text(encoding="utf-8").replace("data/other", "data/default"), encoding="utf-8")
    records = mixed(first)
    write_sample(ui_configs.load("other"), records)
    at = open_labelling(make_services(ui_configs.configs_dir, tmp_path))
    click(at, "Good", "noted for exp-a")
    turn(at, 1)
    assert at.text_area[0].value == "noted for exp-a"
    at.selectbox(key="experiment").select("other.yaml")
    run(at)
    assert question(at) == "The first one?" and label_of(at) is None and at.text_area[0].value == ""


def test_the_view_and_the_place_outlive_a_change_of_screen(ui_configs, tmp_path, world, monkeypatch):
    ui_configs.write()
    mixed(ui_configs.load())
    services = make_services(ui_configs.configs_dir, tmp_path)
    monkeypatch.setattr(run_page, "default_services", lambda: services)
    monkeypatch.setattr(system_panel, "default_world", lambda: world)
    at = run(AppTest.from_file(str(Path(run_page.__file__).with_name("app.py")), default_timeout=30))
    go_to(at, "Questions")
    choose_view(at, "label")
    turn(at, 3)
    go_to(at, "Run")
    go_to(at, "Questions")
    assert at.segmented_control(key="questions:view").value == "label" and place(at) == (3, 4, 0)
