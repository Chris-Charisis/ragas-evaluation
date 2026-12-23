"""ui/questions_page.py — the Questions screen, with Streamlit's AppTest: on the output of a real `filter-qa` (fake
critic) and on made-up workspaces (test_ui_questions.py): the counts, the corpora, kept and rejected, the filters and
the page buttons, the passages and their toggle, a question file or a document that is missing, broken or out of date,
questions made again since they were filtered, unexpected values in a record, the view a link names, the choices through
app.py, and that nothing is written.

Offline, under tmp_path. The system panel's outside world is replaced by the fakes of test_ui_system.py.
"""
import re
from pathlib import Path
from urllib.parse import parse_qs

import pytest
import yaml
from streamlit.testing.v1 import AppTest

from chunkeval.core.store import write_json, write_jsonl
from chunkeval.qa import filtering
from chunkeval.ui import questions, run_page, runner, system_panel
from test_filtering import GOOD_Q, stage, two_corpora  # noqa: F401  (`stage`, `two_corpora`: fixtures)
from test_ui_labelling import made as sampled, new_subject
from test_ui_questions import duplicate, make_doc, pair, parsed, recreate, rejected, reparsed, write_workspace
from test_ui_results_page import go_to, make_services, snapshot
from test_ui_system import make_world, net, procs, world  # noqa: F401  (fixtures: the system check's outside world)


def page_script(services):
    from chunkeval.ui import questions_page
    questions_page.render(services)


def open_page(services):
    at = AppTest.from_function(page_script, args=(services,), default_timeout=30).run()
    assert not at.exception, at.exception
    return at


def run(at):
    at.run()
    assert not at.exception, at.exception
    return at


def read(markdown):
    """A Markdown string of the page as the reader sees it."""
    return re.sub(r"\\(.)", r"\1", markdown).replace("\u200b", "").replace("\u2060", "")


def asked(at):
    """The questions on the page, in order."""
    return [read(m.value)[2:-2] for m in at.main.markdown if m.value.startswith("**")]


def captions(at):
    return [read(c.value) for c in at.main.caption]


def texts(at):
    return "\n".join(read(str(e.value)) for kind in (at.main.title, at.main.text, at.main.markdown, at.main.caption,
                                                     at.main.error, at.main.warning, at.main.info) for e in kind)


def warnings(at):
    return [read(w.value) for w in at.main.warning]


def highlights(at):
    return [m.value for m in at.main.markdown if ":yellow-background[**" in m.value]


def side(at):
    return at.radio(key="questions:show")


def line(at):
    return next((m.value for m in at.main.markdown if re.match(r"Questions? [\d,]", m.value)), None)


def turn(at, number):
    at.pagination[0].set_value(number)
    return run(at)


def choose(at, key, value):
    widget = next(w for kind in (at.radio, at.selectbox, at.text_input, at.toggle) for w in kind if w.key == key)
    widget.set_value(value)
    return run(at)


@pytest.fixture
def real(stage, tmp_path):
    """The files of a real `filter-qa` (papers: 2 kept, 3 rejected), and services whose default.yaml is that run's
    config. Returns (cfg, pairs by name, services)."""
    cfg, critic, pairs = stage
    cfg.run_id = "exp-a"
    papers_only(cfg)
    filtering.run(cfg, None, corpora=["papers"])
    return cfg, pairs, services_for(cfg, tmp_path)


def papers_only(cfg):
    cfg.paths.corpora = {"papers": cfg.paths.corpora["papers"]}
    cfg.parsing.body.pop("reports", None)


def services_for(cfg, tmp_path, name="default"):
    """Services whose configs folder holds `cfg`."""
    configs = tmp_path / "configs"
    configs.mkdir(exist_ok=True)
    settings = cfg.model_dump(mode="json")
    settings["weaviate"]["namespace"] = ""
    (configs / f"{name}.yaml").write_text(yaml.safe_dump(settings), encoding="utf-8")
    return make_services(configs, tmp_path)


@pytest.fixture
def made(ui_configs, tmp_path):
    """A config of both corpora on an empty data folder. Returns (its config, services)."""
    ui_configs.write()
    return ui_configs.load(), make_services(ui_configs.configs_dir, tmp_path)


def many(cfg, kept=25, rejects=4):
    """`kept` kept questions and `rejects` rejected ones of papers, and three kept and two rejected of reports."""
    paper, report = make_doc(), make_doc("d2", "reports", "A report")
    return write_workspace(
        cfg, [paper, report],
        kept=[pair(paper, n, question=f"Paper question number {n}?") for n in range(1, kept + 1)]
        + [pair(report, n, question=f"Report question number {n}?", qtype="why") for n in range(1, 4)],
        rejects=[rejected(paper, 100 + n, question=f"Rejected paper question {n}?") for n in range(1, rejects + 1)]
        + [rejected(report, 201, ["abstention"], question="Rejected report question 1?"),
           rejected(report, 202, ["abstention", "not_a_question"], question="Rejected report question 2?")])


# --------------------------------------------------------------------------------------
# A real `filter-qa` output
# --------------------------------------------------------------------------------------

def test_the_questions_of_a_real_run(real):
    cfg, pairs, services = real
    at = open_page(services)
    assert [t.value for t in at.title] == ["Questions"]
    assert captions(at)[0].startswith("2 kept and 3 rejected questions in this experiment's corpora, in `")
    assert captions(at)[0].endswith("data/qa`")
    assert side(at).value == "kept" and side(at).options == ["Kept (2)", "Rejected (3)"]
    assert [r.key for r in at.radio] == ["questions:show"]             # one corpus: no corpus to choose
    assert [s.key for s in at.selectbox] == ["experiment", "questions:type"]
    assert line(at) == "Questions 1–2 of 2"
    assert asked(at) == [pairs["two_span"].question, pairs["good"].question]
    text = texts(at)
    assert f"Answer: {pairs['good'].answer}" in text and "Why it was rejected" not in text
    assert f"A tiny paper · 2. Methods > 2.1 Sites · factoid · {pairs['good'].id}" in captions(at)
    assert f"A tiny paper · 1. Introduction · factoid · two paragraphs · {pairs['two_span'].id}" in captions(at)
    assert "Passage A · 1. Introduction" in captions(at) and "Passage B · 2. Methods > 2.1 Sites" in captions(at)
    assert "Passage" in captions(at) and len(highlights(at)) == 3
    evidence = ":yellow-background[**Each site had four replicates of every treatment.**]"
    assert read(highlights(at)[-1]).count(evidence) == 1
    assert [e.label for e in at.expander] == ["The critic's scores"] * 2
    assert not any(e.proto.expanded for e in at.expander)                  # closed
    assert "specificity: 5 of 5. no problem" in read(at.expander[1].markdown[0].value)

    choose(at, "questions:show", "rejected")
    assert asked(at) == [pairs[name].question for name in ("checks", "duplicate", "critic")]   # document order
    reasons = [read(m.value) for m in at.main.markdown if m.value.startswith("Why it was rejected:")]
    assert reasons == [
        "Why it was rejected:\n\n- Refers to its source: 'this study', 'according to this study'",
        f"Why it was rejected:\n\n- Duplicate of a kept question: “{GOOD_Q}” (similarity 1.0)",
        "Why it was rejected:\n\n- Low specificity: 2 of 5, minimum 4. no problem"]
    assert len(at.expander) == 2                        # the checks' reject was never scored
    assert at.selectbox(key="questions:reason").options == [
        "Every reason", "Checks: Refers to its source (1)", "Critic: Low specificity (1)",
        "Duplicates: Duplicate of a kept question (1)"]
    # The reason stands between the answer and the passage.
    order = [read(m.value)[:12] for m in at.main.markdown]
    first = order.index("Why it was r")
    assert order[first - 1].startswith("Answer: ") and ":yellow-back" in at.main.markdown[first + 1].value


def test_two_corpora_one_radio_and_their_counts(two_corpora, tmp_path):
    cfg, _, pairs, reports = two_corpora
    cfg.run_id = "exp-a"
    filtering.run(cfg, None, corpora=["papers", "reports"])
    at = open_page(services_for(cfg, tmp_path))
    corpus = at.radio(key="questions:corpus")
    assert corpus.value == "" and corpus.options == ["All", "Papers", "Reports"]
    assert side(at).options == ["Kept (4)", "Rejected (6)"]
    choose(at, "questions:corpus", "reports")
    assert side(at).options == ["Kept (2)", "Rejected (3)"] and line(at) == "Questions 1–2 of 2"
    assert all(c.startswith("A tiny paper") and "tinyr:" in c for c in captions(at) if " · factoid · " in c)
    choose(at, "questions:show", "rejected")
    assert side(at).value == "rejected" and at.radio(key="questions:corpus").value == "reports"
    choose(at, "questions:corpus", "papers")
    assert side(at).value == "rejected" and side(at).options == ["Kept (2)", "Rejected (3)"]

    papers_only(cfg)
    at = open_page(services_for(cfg, tmp_path))
    assert side(at).options == ["Kept (2)", "Rejected (3)"] and [r.key for r in at.radio] == ["questions:show"]
    assert captions(at)[0].startswith("2 kept and 3 rejected questions")
    assert "Not shown, since this experiment leaves the corpus out: reports (2 kept, 3 rejected)." in captions(at)


# --------------------------------------------------------------------------------------
# The filters and the pages
# --------------------------------------------------------------------------------------

def test_the_filters(made):
    cfg, services = made
    many(cfg)
    at = open_page(services)
    assert side(at).options == ["Kept (28)", "Rejected (6)"]
    assert at.selectbox(key="questions:type").options == ["Every type", "factoid", "why"]
    choose(at, "questions:type", "why")
    assert asked(at) == [f"Report question number {n}?" for n in (1, 2, 3)] and line(at) == "Questions 1–3 of 3"
    choose(at, "questions:show", "rejected")                            # the type stays, and matches nothing here
    assert at.selectbox(key="questions:type").value == "why" and not asked(at)
    assert "No question matches these filters." in texts(at) and line(at) is None and not at.pagination
    choose(at, "questions:type", "")
    reason = at.selectbox(key="questions:reason")
    assert reason.options == ["Every reason", "Checks: Doesn't end with a question mark (5)",
                              "Checks: The answer says it can't be answered (2)"]
    choose(at, "questions:reason", "not_a_question")
    assert asked(at) == [f"Rejected paper question {n}?" for n in range(1, 5)] + ["Rejected report question 2?"]
    choose(at, "questions:reason", "abstention")
    assert asked(at) == ["Rejected report question 1?", "Rejected report question 2?"]
    choose(at, "questions:search", "REPORT question 2?")
    assert asked(at) == ["Rejected report question 2?"]
    choose(at, "questions:search", "nothing like this")
    assert "No question matches these filters." in texts(at)


def test_the_page_buttons(made):
    cfg, services = made
    many(cfg, rejects=25)                                               # several pages on both sides
    at = open_page(services)
    choose(at, "questions:corpus", "papers")
    assert line(at) == "Questions 1–10 of 25" and len(asked(at)) == 10 and at.pagination[0].num_pages == 3
    turn(at, 3)
    assert line(at) == "Questions 21–25 of 25"                              # the last, short page
    assert asked(at) == [f"Paper question number {n}?" for n in range(21, 26)]
    choose(at, "questions:passages", False)                                 # not a filter: the page stays
    assert line(at) == "Questions 21–25 of 25"
    for key, value in [("questions:search", "paper"), ("questions:type", "factoid"), ("questions:corpus", ""),
                       ("questions:corpus", "papers"), ("questions:show", "rejected"), ("questions:show", "kept")]:
        if at.pagination and at.pagination[0].num_pages > 1:
            turn(at, 2)
        choose(at, key, value)
        assert line(at).startswith(("Questions 1–", "Question 1 ")), (key, value)
    choose(at, "questions:search", "")
    turn(at, 2)
    choose(at, "questions:search", "  ")                                    # the same search
    assert line(at) == "Questions 11–20 of 25"


def test_the_reason_goes_back_to_page_1_too(made):
    cfg, services = made
    many(cfg, rejects=25)
    at = open_page(services)
    choose(at, "questions:show", "rejected")
    turn(at, 2)
    choose(at, "questions:reason", "not_a_question")
    assert line(at) == "Questions 1–10 of 26"


def test_a_page_that_no_longer_exists_is_no_error(made):
    cfg, services = made
    paths = many(cfg)
    at = open_page(services)
    turn(at, 3)
    write_jsonl(paths["filtered"], [pair(make_doc(), n) for n in range(1, 13)])          # filter-qa ran meanwhile
    run(at)
    assert line(at) == "Questions 1–10 of 12" and side(at).options[0] == "Kept (12)"  # there is no page 3 now
    write_jsonl(paths["filtered"], [pair(make_doc())])
    run(at)
    assert line(at) == "Question 1 of 1"
    at.session_state[at.pagination[0].key] = 99
    assert line(run(at)) == "Question 1 of 1"
    write_jsonl(paths["filtered"], [])
    run(at)
    assert side(at).options[0] == "Kept (0)" and "No kept questions here." in texts(at)


def test_a_file_replaced_while_the_page_is_open_is_read_again(made):
    cfg, services = made
    paths = many(cfg)
    at = open_page(services)
    write_jsonl(paths["filtered"], [pair(make_doc(), question="A question written meanwhile?")])
    run(at)
    assert asked(at) == ["A question written meanwhile?"] and captions(at)[0].startswith("1 kept and 6 rejected")


def test_a_choice_that_is_no_longer_offered_falls_back_to_the_first(made):
    cfg, services = made
    paths = many(cfg)
    at = open_page(services)
    choose(at, "questions:show", "rejected")
    choose(at, "questions:reason", "abstention")
    choose(at, "questions:corpus", "papers")                              # no paper was rejected for it
    assert at.selectbox(key="questions:reason").value == "" and line(at) == "Questions 1–4 of 4"
    choose(at, "questions:corpus", "")
    choose(at, "questions:type", "why")
    choose(at, "questions:corpus", "papers")
    assert at.selectbox(key="questions:type").value == ""
    choose(at, "questions:show", "rejected")
    paths["rejected"].unlink()
    run(at)
    assert side(at).value == "kept" and side(at).options == ["Kept (25)"]


def test_another_experiment_starts_at_page_1(ui_configs, tmp_path):
    ui_configs.write()
    ui_configs.write("other", run_id="exp-b")
    many(ui_configs.load())
    many(ui_configs.load("other"), kept=35)                             # more pages, so page 3 is there too
    at = open_page(make_services(ui_configs.configs_dir, tmp_path))
    turn(at, 3)
    at.selectbox(key="experiment").select("other.yaml")
    run(at)
    assert line(at) == "Questions 1–10 of 38" and side(at).options[0] == "Kept (38)"


def test_the_scores_of_another_page_are_other_expanders(made):
    """An expander known only by its place on the screen would stay open for the next page's question."""
    cfg, services = made
    doc = make_doc()
    critic = {"specificity": {"score": 2, "reason": "too broad"}}
    write_workspace(cfg, [doc], rejects=[rejected(doc, n, ["critic_specificity: 2"], "critic", extra={"critic": critic})
                                         for n in range(1, 13)])
    at = open_page(services)
    choose(at, "questions:show", "rejected")
    first = [e.key for e in at.expander]
    turn(at, 2)
    second = [e.key for e in at.expander]
    assert len(first) == 10 and len(second) == 2 and not set(first) & set(second)
    turn(at, 1)
    assert [e.key for e in at.expander] == first


def question_alone(cfg, record, record_file):
    from chunkeval.ui import questions, questions_page
    questions_page._question(questions.Documents(cfg), record, record_file, True)


def test_a_question_alone_says_nothing_of_the_filters_decision(made):
    """What hand labelling (item 4.2) draws."""
    cfg, _ = made
    doc = make_doc()
    critic = {"specificity": {"score": 2, "reason": "too broad"}}
    record = rejected(doc, reasons=["critic_specificity: 2"], stage_name="critic", extra={"critic": critic})
    paths = write_workspace(cfg, [doc], rejects=[record])
    at = run(AppTest.from_function(question_alone, args=(cfg, record, paths["rejected"]), default_timeout=30))
    assert asked(at) == [record.question] and highlights(at)
    assert "too broad" not in texts(at) and "Low specificity" not in texts(at) and not at.expander


# --------------------------------------------------------------------------------------
# When something is wrong
# --------------------------------------------------------------------------------------

def test_neither_file(made):
    cfg, services = made
    at = open_page(services)
    assert len(at.info) == 1 and read(at.info[0].value).endswith("data/default/qa`. Run `filter-qa` on the Run screen.")
    assert [s.key for s in at.selectbox] == ["experiment"] and not at.radio and not at.toggle and not at.warning
    assert not cfg.paths.data_dir.exists() and not cfg.paths.runs_dir.exists()


def test_neither_file_of_the_finished_study_promises_no_button(ui_configs, tmp_path):
    ui_configs.write(run_id=runner.READ_ONLY_RUNS[0])
    at = open_page(make_services(ui_configs.configs_dir, tmp_path))
    assert "aren't on this computer" in at.info[0].value and "Run screen" not in at.info[0].value


def test_a_config_that_cannot_be_loaded_shows_its_error(made, ui_configs):
    (ui_configs.configs_dir / "default.yaml").write_text("run_id: [", encoding="utf-8")
    at = open_page(made[1])
    assert "can't be loaded" in at.error[0].value and at.code and not at.radio and not at.info


def test_no_config(tmp_path):
    (tmp_path / "configs").mkdir()
    at = open_page(make_services(tmp_path / "configs", tmp_path))
    assert "No config in" in at.error[0].value and not at.selectbox


@pytest.mark.parametrize("damaged, other", [("filtered", "rejected"), ("rejected", "kept")])
@pytest.mark.parametrize("damage, why", [(lambda path: path.unlink(), "is missing"),
                                         (lambda path: path.write_text("{x\n{}\n"), "can't be read")],
                         ids=["missing", "broken"])
def test_one_file_missing_or_broken_leaves_the_other(made, damaged, other, damage, why):
    cfg, services = made
    paths = many(cfg)
    damage(paths[damaged])
    at = open_page(services)
    assert len(at.warning) == 1 and f"{damaged}.jsonl" in warnings(at)[0] and why in warnings(at)[0]
    other = "rejected" if damaged == "filtered" else "kept"
    count = 6 if other == "rejected" else 28
    assert side(at).options == [f"{other.capitalize()} ({count})"]
    assert captions(at)[0].startswith(f"{count} {other} questions in")      # no count of what wasn't read
    assert len(asked(at)) == min(count, 10) and not at.info


def test_both_files_broken(made):
    cfg, services = made
    paths = many(cfg)
    for name in ("filtered", "rejected"):
        paths[name].write_text("{x\n{}\n", encoding="utf-8")
    at = open_page(services)
    assert len(at.warning) == 2 and not at.radio and not at.info and not asked(at)


def test_a_duplicate_whose_kept_file_cannot_be_read_shows_the_id(made):
    cfg, services = made
    doc = make_doc()
    paths = write_workspace(cfg, [doc], rejects=[duplicate(doc, duplicate_of="d1:u9", cosine=0.95)])
    paths["filtered"].unlink()
    assert "Duplicate of a kept question: d1:u9 (similarity 0.95)" in texts(open_page(services))


def test_a_document_that_cant_be_trusted_costs_its_own_questions_their_passage(made):
    cfg, services = made
    many(cfg, kept=2)
    reparsed(cfg, make_doc())
    at = open_page(services)
    assert len(at.warning) == 2 and all("d1.json was parsed again" in w for w in warnings(at))
    assert len(asked(at)) == 5 and len(highlights(at)) == 3                 # the report's questions keep theirs
    assert texts(at).count("Evidence as recorded:\n\n- three sites") == 2
    assert [c for c in captions(at) if c == "Passage"] == ["Passage"] * 3
    assert texts(at).count("Answer: Three sites.") == 5
    choose(at, "questions:show", "rejected")
    assert "Why it was rejected" in texts(at) and len(highlights(at)) == 2


def test_evidence_outside_the_passage_is_drawn_after_it(made):
    cfg, services = made
    doc = make_doc()
    write_workspace(cfg, [doc], kept=[pair(doc, evidence=("Water management",))])
    at = open_page(services)
    assert captions(at)[-2:] == ["Passage", "Evidence outside the passage"]
    assert highlights(at) == [":yellow-background[**Water management**]"]


def test_a_document_parsed_again_while_the_page_is_open_loses_its_passage(made):
    cfg, services = made
    many(cfg, kept=2)
    at = open_page(services)
    assert len(highlights(at)) == 5 and not at.warning
    reparsed(cfg, make_doc())
    run(at)
    assert len(at.warning) == 2 and all("d1.json was parsed again" in w for w in warnings(at))
    assert len(highlights(at)) == 3


def test_questions_made_again_while_the_page_is_open_lose_their_passage(made):
    cfg, services = made
    many(cfg, kept=2)
    at = open_page(services)
    recreate(cfg, make_doc())                                           # papers only
    run(at)
    assert len(at.warning) == 2 and all("made again since they were filtered" in w for w in warnings(at))
    assert len(highlights(at)) == 3 and len(asked(at)) == 5             # the report's questions keep theirs
    assert texts(at).count("Evidence as recorded:\n\n- three sites") == 2


def test_the_passages_toggle(made):
    cfg, services = made
    many(cfg, kept=2)
    parsed(cfg, make_doc()).unlink()
    at = open_page(services)
    assert at.toggle(key="questions:passages").value and highlights(at) and at.warning
    choose(at, "questions:passages", False)
    assert not highlights(at) and not at.warning and "Passage" not in captions(at)
    assert "Evidence as recorded" not in texts(at) and len(asked(at)) == 5
    assert any(c.startswith("A report · 1. Sites") for c in captions(at))  # the title is still the document's
    assert any(c.startswith("d1 · 1. Sites") for c in captions(at))        # else its id
    choose(at, "questions:passages", True)
    assert highlights(at)


@pytest.mark.parametrize("meta", [
    {}, {"filter": {}}, {"filter": {"stage": "critic"}},
    {"filter": {"stage": "critic", "reasons": ["critic_usefulness: 1"]}},
    {"filter": {"stage": "critic", "reasons": ["critic_usefulness: 1"], "critic": {"usefulness": {"score": 1}}}},
    {"filter": {"stage": "dedup", "reasons": ["duplicate_of"], "duplicate_of": ["?"], "cosine": {}}},
    {"filter": {"stage": {}, "reasons": {}, "critic": []}}, {"unit_spans": "x", "section_path": 3, "filter": 1}, None,
])
def test_an_unexpected_value_in_a_record_costs_at_most_its_part(made, meta):
    cfg, services = made
    doc = make_doc()
    odd = rejected(doc, 1, question="The odd one?")
    odd.meta = meta if meta is None or "unit_spans" in meta else {"unit_spans": odd.meta["unit_spans"], **meta}
    other = rejected(doc, 2, question="The other one?")
    write_workspace(cfg, [doc], rejects=[odd, other])
    at = open_page(services)
    choose(at, "questions:show", "rejected")
    assert asked(at) == ["The odd one?", "The other one?"]
    assert "Why it was rejected:\n\n- Doesn't end with a question mark" in texts(at)       # the other card is whole
    assert texts(at).count("Answer: Three sites.") == 2 and texts(at).count("Why it was rejected") == 2
    assert highlights(at)


@pytest.mark.parametrize("owner, name, pair_at", [
    (questions, "why_rejected", 0), (questions, "critic_scores", 0), (questions.Documents, "excerpt", 1)])
def test_a_part_that_fails_costs_one_line(made, monkeypatch, owner, name, pair_at):
    """What nothing foresaw in a record: the rest of its card and the other cards are shown."""
    cfg, services = made
    doc = make_doc()
    critic = {"specificity": {"score": 2, "reason": "too broad"}}
    write_workspace(cfg, [doc], rejects=[
        rejected(doc, n, ["critic_specificity: 2"], "critic", question=question, extra={"critic": critic})
        for n, question in ((1, "The odd one?"), (2, "The other one?"))])
    working = getattr(owner, name)

    def failing(*args):
        if args[pair_at].question == "The odd one?":
            raise ValueError("odd")
        return working(*args)

    monkeypatch.setattr(owner, name, failing)
    at = open_page(services)
    choose(at, "questions:show", "rejected")
    assert asked(at) == ["The odd one?", "The other one?"]
    assert warnings(at) == ["This part of the record can't be shown: ValueError: odd"]
    assert texts(at).count("Answer: Three sites.") == 2 and "Low specificity" in texts(at)


def test_a_provenance_that_cannot_be_read_is_one_line(made):
    cfg, services = made
    many(cfg)
    filtering.filter_paths(cfg)["provenance"].write_text("{", encoding="utf-8")
    at = open_page(services)
    assert not at.warning                                               # kept questions show no minimum
    choose(at, "questions:show", "rejected")
    assert len(at.warning) == 1 and "filtered.provenance.json can't be read" in warnings(at)[0] and asked(at)


@pytest.mark.parametrize("recorded, expected", [
    (None, "Low specificity: 2 of 5. too broad"), (3, "Low specificity: 2 of 5, minimum 3. too broad")])
def test_the_minimum_is_the_recorded_one_not_the_configs(made, recorded, expected):
    cfg, services = made
    assert cfg.qa.critic_min_score == 4
    doc = make_doc()
    write_workspace(cfg, [doc], rejects=[rejected(doc, reasons=["critic_specificity: 2"], stage_name="critic",
                                                  extra={"critic": {"specificity": {"score": 2,
                                                                                     "reason": "too broad"}}})])
    if recorded:
        write_json(filtering.filter_paths(cfg)["provenance"],
                   {"settings_by_corpus": {"papers": {"critic_min_score": recorded}}})
    at = open_page(services)
    choose(at, "questions:show", "rejected")
    assert f"Why it was rejected:\n\n- {expected}" in texts(at)


def test_text_of_the_documents_and_the_models_is_escaped_everywhere(made):
    cfg, services = made
    nasty = "See http://x.org, $5 and :smile: -- [a](b)"
    doc = make_doc(title=nasty)
    record = rejected(doc, reasons=["critic_specificity: 2", "new_code: " + nasty], stage_name="critic",
                      question=nasty, answer=nasty, qtype=nasty, section=(nasty,),
                      extra={"critic": {"specificity": {"score": 2, "reason": nasty}, "question_asks_for": nasty}})
    write_workspace(cfg, [doc], rejects=[record])
    at = open_page(services)
    choose(at, "questions:show", "rejected")
    shown = [e.value for kind in (at.main.markdown, at.main.caption) for e in kind]
    assert sum(value.count(r"\$5") for value in shown) == 9
    assert not [value for value in shown if "http://" in value or ":smile:" in value or "[a](b)" in value
                or re.search(r"(?<!\\)\$", value)]


# --------------------------------------------------------------------------------------
# The view a link names
# --------------------------------------------------------------------------------------

def view(at):
    return at.segmented_control(key="questions:view")


def switch(at, name):
    view(at).set_value(name)
    return run(at)


def follow(at, name):
    """The next run is that of a link to `?view=<name>`."""
    at.query_params["view"] = name
    run(at)
    assert "view" not in at.query_params and at.query_params["config"] == "default.yaml"
    return at


def test_a_link_opens_the_labelling_view_once(made):
    cfg, services = made
    sampled(cfg)
    at = AppTest.from_function(page_script, args=(services,), default_timeout=30)
    follow(at, "label")
    assert view(at).value == "label" and "Question 1 of 2 · 0 labelled" in texts(at)
    switch(at, "browse")
    assert view(at).value == "browse" and view(run(at)).value == "browse"     # the link doesn't undo the switch
    assert view(follow(at, "label")).value == "label"                         # also when Browse was chosen before
    assert view(follow(at, "browse")).value == "browse"


@pytest.mark.parametrize("name", ["labelling", "Label"])
def test_a_link_to_no_view_is_ignored(made, name):
    cfg, services = made
    sampled(cfg)
    at = AppTest.from_function(page_script, args=(services,), default_timeout=30)
    assert view(follow(at, name)).value == "browse"
    switch(at, "label")
    assert view(follow(at, name)).value == "label"


# --------------------------------------------------------------------------------------
# The page writes nothing
# --------------------------------------------------------------------------------------

@pytest.mark.parametrize("run_id", ["exp-a", runner.READ_ONLY_RUNS[0]])
def test_nothing_is_written(ui_configs, tmp_path, run_id):
    ui_configs.write(run_id=run_id)
    ui_configs.write("other", run_id="exp-other")
    many(ui_configs.load())
    services = make_services(ui_configs.configs_dir, tmp_path)
    before = snapshot(tmp_path)
    at = open_page(services)
    turn(at, 2)
    for key, value in [("questions:corpus", "reports"), ("questions:corpus", ""), ("questions:show", "rejected"),
                       ("questions:reason", "abstention"), ("questions:type", "factoid"),
                       ("questions:search", "report"), ("questions:passages", False), ("questions:passages", True)]:
        choose(at, key, value)
    at.selectbox(key="experiment").select("other.yaml")
    run(at)
    assert at.info
    assert snapshot(tmp_path) == before and not (tmp_path / "runs").exists()


# --------------------------------------------------------------------------------------
# app.py
# --------------------------------------------------------------------------------------

def test_the_choices_outlive_a_change_of_screen(ui_configs, tmp_path, world, monkeypatch):
    ui_configs.write()
    many(ui_configs.load(), rejects=25)
    services = make_services(ui_configs.configs_dir, tmp_path)
    monkeypatch.setattr(run_page, "default_services", lambda: services)
    monkeypatch.setattr(system_panel, "default_world", lambda: world)
    at = run(AppTest.from_file(str(Path(run_page.__file__).with_name("app.py")), default_timeout=30))
    assert [page["page_name"] for page in at._registered_pages.values()] == ["Setup", "Run", "Questions", "Results"]
    go_to(at, "Questions")
    for key, value in [("questions:corpus", "papers"), ("questions:show", "rejected"),
                       ("questions:reason", "not_a_question"), ("questions:type", "factoid"),
                       ("questions:search", "rejected"), ("questions:passages", False)]:
        choose(at, key, value)
    turn(at, 2)
    go_to(at, "Run")
    go_to(at, "Questions")
    assert at.radio(key="questions:corpus").value == "papers" and side(at).value == "rejected"
    assert at.selectbox(key="questions:reason").value == "not_a_question"
    assert at.selectbox(key="questions:type").value == "factoid"
    assert at.text_input(key="questions:search").value == "rejected"
    assert at.toggle(key="questions:passages").value is False
    assert line(at) == "Questions 11–20 of 25"


def test_the_run_screens_link_lands_on_the_labelling_of_the_same_experiment(ui_configs, tmp_path, world, monkeypatch):
    ui_configs.write()
    ui_configs.write("other", run_id="exp-b")
    new_subject(ui_configs, "other")
    services = make_services(ui_configs.configs_dir, tmp_path)
    monkeypatch.setattr(run_page, "default_services", lambda: services)
    monkeypatch.setattr(system_panel, "default_world", lambda: world)
    at = run(AppTest.from_file(str(Path(run_page.__file__).with_name("app.py")), default_timeout=30))
    at.selectbox(key="experiment").select("other.yaml")
    run(at)
    go_to(at, "Questions")
    switch(switch(at, "label"), "browse")                   # Browse was chosen before
    go_to(at, "Run")
    [link] = at.main.get("page_link")
    at._page_hash = link.proto.page_script_hash             # what a click does
    at.query_params = {name: values[0] for name, values in parse_qs(link.proto.query_string).items()}
    run(at)
    assert [t.value for t in at.title] == ["Questions"]
    assert at.selectbox(key="experiment").value == "other.yaml" and view(at).value == "label"
    assert "view" not in at.query_params and "Question 1 of 2 · 0 labelled" in texts(at)
    switch(at, "browse")
    go_to(at, "Run")
    assert view(go_to(at, "Questions")).value == "browse"
