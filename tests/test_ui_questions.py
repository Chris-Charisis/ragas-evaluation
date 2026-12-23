"""ui/questions.py — what the Questions screen reads and works out: the reasons in plain words, on a real `filter-qa`
output and on made-up records; the marked evidence; text made safe for Markdown; the lines for a document that can't be
trusted; reading the question files; and the filters.

Offline, under tmp_path. The made-up workspace (`write_workspace`, also used by test_ui_questions_page.py) has what the
stages write: parsed documents, raw.provenance.json with their text hashes, filtered.jsonl and rejected.jsonl.
"""
import ast
import copy
import inspect
import json
import os
import re
import string
import subprocess
import sys
from dataclasses import asdict, replace
from pathlib import Path

import pytest

from chunkeval.core.llm import LLMOutputError
from chunkeval.core.store import append_jsonl, write_json, write_jsonl
from chunkeval.corpus.parsing import Piece, assemble_doc, load_doc
from chunkeval.qa import filtering
from chunkeval.qa.generation import (EvidenceSpan, QAPair, delete_records, qa_paths, read_provenance, text_sha256,
                                     write_provenance)
from chunkeval.ui import questions, questions_page, runner
from test_filtering import GOOD_Q, stage, strict_on_generic, two_corpora  # noqa: F401  (the fixtures)

ZWSP, JOINER = "\u200b", "\u2060"                  # both can't be seen


# --------------------------------------------------------------------------------------
# A made-up workspace
# --------------------------------------------------------------------------------------

def make_doc(doc_id="d1", corpus="papers", title="Rice in the Sahel"):
    """Two sections of running text; the blocks: a heading, two paragraphs, a heading, one paragraph."""
    return assemble_doc(doc_id, corpus, title, [
        Piece("heading", "1. Sites", level=1),
        Piece("paragraph", "Trials ran at three sites. Each site had four replicates."),
        Piece("paragraph", "Soils were sampled before planting. Yields rose at every site."),
        Piece("heading", "2. Results", level=1),
        Piece("paragraph", "Water management matters most. Further trials are planned."),
    ])


def span(doc, quote):
    start = doc.text.index(quote)
    return start, start + len(quote)


def pair(doc, number=1, *, question=None, answer="Three sites.", evidence=("three sites",),
         units=("Trials ran at three sites. Each site had four replicates.",), qtype="factoid", kind="single",
         section=("1. Sites",), decision=None):
    """A QAPair on `doc`: `units` and `evidence` are quotes of its text, `decision` its meta["filter"]."""
    meta = {"unit_spans": [list(span(doc, unit)) for unit in units], "section_path": list(section)}
    if decision is not None:
        meta["filter"] = decision
    return QAPair(id=f"{doc.doc_id}:u{number}", doc_id=doc.doc_id, corpus=doc.corpus, unit_id=f"u{number}",
                  question=question or f"How many sites did trial {number} of {doc.doc_id} run at?", answer=answer,
                  question_type=qtype, evidence=[EvidenceSpan(*span(doc, q), q, "exact") for q in evidence], kind=kind,
                  generator_model="fake", meta=meta)


def rejected(doc, number=1, reasons=("not_a_question",), stage_name="checks", extra=None, **kwargs):
    return pair(doc, number, decision={"stage": stage_name, "reasons": list(reasons), **(extra or {})}, **kwargs)


def write_docs(cfg, docs):
    """The parsed documents and raw.provenance.json with their text hashes."""
    for doc in docs:
        write_json(cfg.paths.data_dir / "parsed" / doc.corpus / f"{doc.doc_id}.json", doc)
    write_json(qa_paths(cfg)["provenance"], {"settings_by_corpus": {},
                                             "docs": {f"{d.corpus}/{d.doc_id}": text_sha256(d) for d in docs}})


def as_generated(record):
    """`record` as raw.jsonl holds it: without the filter's decision."""
    meta = record.meta
    if isinstance(meta, dict):
        meta = {key: value for key, value in meta.items() if key != "filter"}
    return replace(record, meta=meta)


def write_raw(cfg, *records):
    write_jsonl(qa_paths(cfg)["raw"], [as_generated(record) for record in records])


def write_workspace(cfg, docs, kept=(), rejects=()):
    write_docs(cfg, docs)
    write_raw(cfg, *kept, *rejects)
    paths = filtering.filter_paths(cfg)
    write_jsonl(paths["filtered"], list(kept))
    write_jsonl(paths["rejected"], list(rejects))
    return paths


def excerpt(cfg, record, passages=True):
    """With raw.jsonl holding the question as it is."""
    write_raw(cfg, record)
    questions._load.cache_clear()       # two writes within one tick of the clock can't be told apart
    return questions.Documents(cfg).excerpt(record, filtering.filter_paths(cfg)["filtered"], passages)


def marks(found):
    """The marked pieces of an excerpt's passages, per passage."""
    return [[piece for paragraph in passage.paragraphs for piece, mark in paragraph if mark]
            for passage in found.passages]


def whole(paragraphs):
    return ["".join(piece for piece, _ in paragraph) for paragraph in paragraphs]


def unescape(markdown):
    """What the Markdown parser's text holds: every "\\x" as x. What can't be seen stays."""
    return re.sub(r"\\(.)", r"\1", markdown)


# --------------------------------------------------------------------------------------
# A real `filter-qa` output
# --------------------------------------------------------------------------------------

def test_the_kept_and_rejected_questions_of_a_real_run_and_why(stage, tiny_doc):
    cfg, critic, pairs = stage

    def respond(call, user, schema):
        out = strict_on_generic(call, user, schema)
        if "generic" in user and "specificity" in out:
            out["specificity"]["reason"] = "names no crop and no place"
        return out

    critic.respond = respond
    filtering.run(cfg, None, corpora=["papers"])
    files = questions.question_files(cfg)
    assert [p.id for p in files["kept"].pairs] == [pairs["two_span"].id, pairs["good"].id]
    assert files["kept"].problem is None and files["rejected"].problem is None
    kept = {p.id: p for p in files["kept"].pairs}
    minimums, problem = questions.recorded_minimums(cfg)
    assert minimums == {"papers": 4} and problem is None
    why = {p.id: questions.why_rejected(p, minimums, kept) for p in files["rejected"].pairs}
    assert why == {
        pairs["checks"].id: ["Refers to its source: 'this study', 'according to this study'"],
        pairs["critic"].id: ["Low specificity: 2 of 5, minimum 4. names no crop and no place"],
        pairs["duplicate"].id: [f"Duplicate of a kept question: “{GOOD_Q}” (similarity 1.0)"]}

    rejects = {p.id: p for p in files["rejected"].pairs}
    scores = dict(questions.critic_scores(rejects[pairs["critic"].id]))
    assert scores["specificity"] == "2 of 5. names no crop and no place"
    assert scores["groundedness"] == "5 of 5. no problem"
    assert scores["What the question asks for"] == "a fact" and scores["Unresolved references"] == "none"
    assert "needs both" not in scores and "needs both" in dict(questions.critic_scores(kept[pairs["two_span"].id]))
    assert questions.critic_scores(rejects[pairs["checks"].id]) == []       # the critic never saw it

    documents = questions.Documents(cfg)
    for record in [*files["kept"].pairs, *files["rejected"].pairs]:
        found = documents.excerpt(record, files["kept"].path)
        assert found.problem is None and found.title == "A tiny paper" and not found.outside
        assert [piece for passage in marks(found) for piece in passage] == \
            [tiny_doc.text[ev.start:ev.end] for ev in record.evidence]
    two = documents.excerpt(kept[pairs["two_span"].id], files["kept"].path)
    assert [(p.label, p.section) for p in two.passages] == [("Passage A", "1. Introduction"),
                                                            ("Passage B", "2. Methods > 2.1 Sites")]


def test_an_unusable_answer_of_the_critic_in_a_real_run(stage):
    cfg, critic, pairs = stage
    critic.respond = lambda call, user, schema: (LLMOutputError("[qa_critic] answer cut off") if "generic" in user
                                                 and call == "question" else strict_on_generic(call, user, schema))
    filtering.run(cfg, None, corpora=["papers"])
    record = next(p for p in questions.question_files(cfg)["rejected"].pairs if p.id == pairs["critic"].id)
    assert questions.why_rejected(record, {}, {}) == \
        ["The critic's answer couldn't be used: question call: [qa_critic] answer cut off"]


# --------------------------------------------------------------------------------------
# Names for every reason
# --------------------------------------------------------------------------------------

def _leading_code(node):
    """The code of a reason written as a string, an f-string, a concatenation or either branch of a condition."""
    if isinstance(node, ast.IfExp):
        return [*_leading_code(node.body), *_leading_code(node.orelse)]
    if isinstance(node, ast.BinOp):
        return _leading_code(node.left)
    if isinstance(node, ast.JoinedStr):
        node = node.values[0]
    assert isinstance(node, ast.Constant) and isinstance(node.value, str), ast.dump(node)
    return [node.value.split(":")[0]]


def test_every_code_of_the_checks_has_a_name():
    """Read off the source, so that a check someone adds fails here until it has a name. `reasons` is only ever
    appended to; a new way of adding one fails too."""
    tree = ast.parse(inspect.getsource(filtering.deterministic_checks))
    appends = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
               and isinstance(n.func.value, ast.Name) and n.func.value.id == "reasons"]
    assert {a.func.attr for a in appends} == {"append"}
    uses = [n for n in ast.walk(tree) if isinstance(n, ast.Name) and n.id == "reasons"]
    assert len(uses) == len(appends) + 2                                # `reasons = []` and `return reasons`
    codes = {code for a in appends for code in _leading_code(a.args[0])}
    assert len(codes) >= 9 and codes <= set(questions.REASON_NAMES)


def test_every_criterion_and_every_code_of_the_run_has_a_name(cfg):
    scores = {name: {"reason": "r", "score": 1} for name in filtering.CRITERIA}
    codes = {reason.split(":")[0] for reason in filtering.decide(scores, cfg)}
    assert len(codes) == len(filtering.CRITERIA) and codes <= set(questions.REASON_NAMES)
    assert set(filtering.CRITERIA) == set(questions.CRITERION_NAMES)
    assert {note for note, _ in filtering.CALL_NOTES.values()} == set(questions.NOTE_NAMES)
    tree = ast.parse(inspect.getsource(filtering.run))
    written = {n.values[0].value.split(":")[0] for n in ast.walk(tree) if isinstance(n, ast.JoinedStr)
               and isinstance(n.values[0], ast.Constant) and re.match(r"[a-z_]+: ", n.values[0].value)}
    assert written == {"critic_bad_output", "duplicate_of"} and written <= set(questions.REASON_NAMES)


@pytest.mark.parametrize("reason, line", [
    ("source_reference: 'this study'", "Refers to its source: 'this study'"),
    ("pronoun_opening: 'They'", "Opens with a pronoun: 'They'"),
    ("figure_reference: 'Table 2'", "Refers to a figure, table or section number: 'Table 2'"),
    ("not_a_question", "Doesn't end with a question mark"),
    ("compound_question: two '?'", "Two questions in one: two '?'"),
    ("question_too_short: 3 words", "Too short: 3 words"),
    ("question_too_long: 45 words", "Too long: 45 words"),
    ("abstention", "The answer says it can't be answered"),
    ("number_not_in_evidence: 12, 2019", "A number in the answer isn't in the evidence: 12, 2019"),
    ("a_new_code", "a_new_code"),
    ("a_new_code: with: two colons", "a_new_code: with: two colons"),
    ("critic_clarity: 2", "critic_clarity: 2"),             # a criterion this screen doesn't know
])
def test_a_reason_in_plain_words(reason, line):
    assert questions.why_rejected(rejected(make_doc(), reasons=[reason]), {}, {}) == [line]


@pytest.mark.parametrize("meta", [
    {}, {"filter": None}, {"filter": "no"}, {"filter": {}}, {"filter": {"reasons": []}},
    {"filter": {"reasons": None}}, {"filter": {"reasons": 3}}, {"filter": {"reasons": [""]}}, None, ["a list"],
])
def test_a_rejected_question_without_a_reason_says_so(meta):
    record = pair(make_doc())
    record.meta = meta
    assert questions.why_rejected(record, {}, {}) == ["No reason is recorded."]
    assert questions.critic_scores(record) == [] and questions.reason_codes(record) == []


# --------------------------------------------------------------------------------------
# The critic's scores and the minimum
# --------------------------------------------------------------------------------------

def low(doc, critic, reasons=("critic_specificity: 2",)):
    return rejected(doc, reasons=reasons, stage_name="critic", extra={"critic": critic} if critic is not None else {})


def test_the_minimum_is_shown_only_when_it_is_recorded_for_the_corpus():
    record = low(make_doc(), {"specificity": {"score": 2, "reason": "too broad"}})
    assert questions.why_rejected(record, {"papers": 3}, {}) == ["Low specificity: 2 of 5, minimum 3. too broad"]
    assert questions.why_rejected(record, {"reports": 3}, {}) == ["Low specificity: 2 of 5. too broad"]


@pytest.mark.parametrize("critic, line", [
    (None, "Low specificity: 2 of 5"),
    ({}, "Low specificity: 2 of 5"),
    ({"specificity": {"score": 2}}, "Low specificity: 2 of 5"),
    ({"specificity": "bad"}, "Low specificity: 2 of 5"),
    ("bad", "Low specificity: 2 of 5"),
])
def test_a_low_score_without_the_critics_reason(critic, line):
    assert questions.why_rejected(low(make_doc(), critic), {}, {}) == [line]


def test_the_score_comes_from_the_critic_when_the_reason_holds_none():
    record = low(make_doc(), {"needs_both": {"score": 1, "reason": "one is enough"}}, reasons=["critic_needs_both"])
    assert questions.why_rejected(record, {}, {}) == ["Low needs both: 1 of 5. one is enough"]


def test_the_critics_scores_of_an_odd_record():
    record = low(make_doc(), {"specificity": {"score": 2}, "usefulness": "?", "unresolved_references": ["they", 3]})
    assert questions.critic_scores(record) == [("specificity", "2 of 5"), ("usefulness", "no score"),
                                               ("Unresolved references", "they, 3")]


def test_the_recorded_minimum_is_not_the_configs(cfg):
    path = filtering.filter_paths(cfg)["provenance"]
    assert questions.recorded_minimums(cfg) == ({}, None)           # no file: the finished study has none
    write_json(path, {"settings_by_corpus": {"papers": {"critic_min_score": 2}, "reports": {}, "other": "x",
                                             "more": {"critic_min_score": "4"}}})
    assert cfg.qa.critic_min_score == 4 and questions.recorded_minimums(cfg) == ({"papers": 2}, None)


@pytest.mark.parametrize("text", ["{", "[]", "{}", '{"settings_by_corpus": 3}'])
def test_a_provenance_that_cannot_be_read_gives_no_minimum_and_a_line(cfg, text):
    path = filtering.filter_paths(cfg)["provenance"]
    path.parent.mkdir(parents=True)
    path.write_text(text, encoding="utf-8")
    minimums, problem = questions.recorded_minimums(cfg)
    assert minimums == {} and "filtered.provenance.json can't be read" in problem


# --------------------------------------------------------------------------------------
# A duplicate
# --------------------------------------------------------------------------------------

def duplicate(doc, reason="duplicate_of: d1:u9 (0.9512)", **extra):
    return rejected(doc, reasons=[reason], stage_name="dedup", extra=extra)


def test_a_duplicate_names_the_kept_question_or_its_id():
    doc = make_doc()
    original = pair(doc, 9, question="Where did the trials run?")
    record = duplicate(doc, duplicate_of="d1:u9", cosine=0.9512)
    assert questions.why_rejected(record, {}, {original.id: original}) == \
        ["Duplicate of a kept question: “Where did the trials run?” (similarity 0.9512)"]
    assert questions.why_rejected(record, {}, {}) == ["Duplicate of a kept question: d1:u9 (similarity 0.9512)"]
    # Without the record's own fields, the reason says both.
    assert questions.why_rejected(duplicate(doc), {}, {original.id: original}) == \
        ["Duplicate of a kept question: “Where did the trials run?” (similarity 0.9512)"]
    assert questions.why_rejected(duplicate(doc, "duplicate_of"), {}, {}) == ["Duplicate of a kept question"]
    assert questions.why_rejected(duplicate(doc, "duplicate_of: my doc (2):u1 (0.93)"), {}, {}) == \
        ["Duplicate of a kept question: my doc (2):u1 (similarity 0.93)"]


# --------------------------------------------------------------------------------------
# The marked evidence
# --------------------------------------------------------------------------------------

TEXT = "Alpha beta gamma. Delta epsilon zeta.\n\nEta theta iota. Kappa lambda mu."


def at(*quotes):
    return [(TEXT.index(q), TEXT.index(q) + len(q)) for q in quotes]


@pytest.mark.parametrize("spans, expected", [
    (at("beta gamma"), ["beta gamma"]),
    (at("beta", "epsilon"), ["beta", "epsilon"]),
    (at("zeta.\n\nEta theta"), ["zeta.", "Eta theta"]),                     # across a paragraph break
    (at("Alpha"), ["Alpha"]),                                               # at the very start
    (at("lambda mu."), ["lambda mu."]),                                     # at the very end
    (at(TEXT), ["Alpha beta gamma. Delta epsilon zeta.", "Eta theta iota. Kappa lambda mu."]),
    (at("beta gamma. Delta", "Delta epsilon"), ["beta gamma. Delta epsilon"]),      # overlapping
    (at("beta gamma. Delta epsilon", "gamma"), ["beta gamma. Delta epsilon"]),      # one inside the other
    ([(6, 10), (10, 16)], ["beta gamma"]),                                  # touching
    (at(" beta ", "\n\nEta "), ["beta", "Eta"]),                           # no space inside a mark
    (at("\n\n"), []),
    ([], []),
])
def test_the_marked_pieces_are_exactly_the_evidence(spans, expected):
    paragraphs = questions.marked(TEXT, 0, len(TEXT), questions.merged(spans))
    assert [piece for p in paragraphs for piece, mark in p if mark] == expected
    assert whole(paragraphs) == TEXT.split("\n\n")                          # nothing lost, nothing added
    markdown = questions.highlighted(paragraphs)
    assert markdown.count(":yellow-background[**") == markdown.count("**]") == len(expected)
    assert markdown.count("\n\n") == 1


def test_a_passage_inside_the_text_and_evidence_from_outside_it():
    start, end = at("Delta epsilon zeta.\n\nEta")[0]
    paragraphs = questions.marked(TEXT, start, end, at("Alpha", "epsilon", "Kappa"))
    assert whole(paragraphs) == ["Delta epsilon zeta.", "Eta"]
    assert [piece for p in paragraphs for piece, mark in p if mark] == ["epsilon"]


def test_the_markdown_of_a_marked_passage():
    paragraphs = questions.marked("Costs $5: (a) [b].", 0, 18, [(6, 18)])
    assert questions.highlighted(paragraphs) == r"Costs :yellow-background[**\$5\: \(a\) \[b\]\.**]"


def test_the_excerpt_of_a_two_span_pair_has_both_passages(cfg):
    doc = make_doc()
    record = pair(doc, kind="two_span", evidence=("four replicates", "Water management matters"),
                  units=("Trials ran at three sites. Each site had four replicates.",
                         "Water management matters most. Further trials are planned."))
    write_docs(cfg, [doc])
    found = excerpt(cfg, record)
    assert [(p.label, p.section) for p in found.passages] == [("Passage A", "1. Sites"), ("Passage B", "2. Results")]
    assert marks(found) == [["four replicates"], ["Water management matters"]]
    assert found.title == "Rice in the Sahel" and not found.outside and found.problem is None


def test_a_single_passage_has_no_label_and_keeps_its_paragraphs(cfg):
    doc = make_doc()
    unit = "Each site had four replicates.\n\nSoils were sampled before planting."
    record = pair(doc, units=(unit,), evidence=("replicates.\n\nSoils",))
    write_docs(cfg, [doc])
    found = excerpt(cfg, record)
    assert [(p.label, p.section) for p in found.passages] == [("", "")]
    assert whole(found.passages[0].paragraphs) == ["Each site had four replicates.",
                                                   "Soils were sampled before planting."]
    assert marks(found) == [["replicates.", "Soils"]] and not found.outside


def outside(found):
    return [(piece, mark) for paragraph in found.outside for piece, mark in paragraph]


def test_evidence_outside_the_passages_is_shown_after_them(cfg):
    doc = make_doc()
    write_docs(cfg, [doc])
    whole_quote = excerpt(cfg, pair(doc, evidence=("Water management",)))
    assert marks(whole_quote) == [[]] and outside(whole_quote) == [("Water management", True)]
    # Partly outside: the part inside is marked in the passage, the rest comes after it.
    partly = excerpt(cfg, pair(doc, evidence=("four replicates.\n\nSoils were",)))
    assert marks(partly) == [["four replicates."]] and outside(partly) == [("Soils were", True)]
    both = excerpt(cfg, pair(doc, evidence=(doc.text,), units=("Each site had four replicates.",
                                                             "Soils were sampled before planting.")))
    assert [piece for piece, _ in outside(both)] == ["1. Sites", "Trials ran at three sites.",
                                                     "Yields rose at every site.", "2. Results",
                                                     "Water management matters most. Further trials are planned."]


def test_evidence_over_both_passages_leaves_nothing_outside(cfg):
    """The blank line between two adjacent paragraphs belongs to no passage and is no evidence to report."""
    doc = make_doc()
    write_docs(cfg, [doc])
    found = excerpt(cfg, pair(doc, kind="two_span", evidence=("four replicates.\n\nSoils were",),
                              units=("Trials ran at three sites. Each site had four replicates.",
                                     "Soils were sampled before planting. Yields rose at every site.")))
    assert marks(found) == [["four replicates."], ["Soils were"]] and not found.outside


# --------------------------------------------------------------------------------------
# Text in Markdown
# --------------------------------------------------------------------------------------

AWKWARD = [
    string.punctuation, "# heading", "- item", "+ item", "* item", "1. one", "1) one", "> quote", "---", "===",
    "    indented code", "$x^2$ and $5", ":smile:", ":+1:", ":red[x]", ":material/home:", ":material_home:",
    ":streamlit:", ":help", "<b>bold</b>", "&amp; &lt;", "http://example.com/a?b=1", "HTTPS://EXAMPLE.COM",
    "see www.example.org now", "WWW.Example.org", "user.name+tag@example.co.uk", "mailto:a@b.org", "x >= 5", "x <= 5",
    "a ~= b", "a -- b", "a -> b", "a <- b", "a <-> b", "-- start", "end --", "a --> b", "trailing backslash \\",
    "[link](http://x.org)", "| a | b |", "`code`", "~~struck~~", "a\n\nb", "  padded  ", "“quoted” — ≤ α",
]


@pytest.mark.parametrize("text", AWKWARD)
def test_nothing_in_a_text_stays_active(text):
    shown = questions.plain(text)
    # Every punctuation mark is escaped, the backslash included, so that none is read as Markdown.
    assert not [t for t in re.findall(r"\\.|.", shown, re.DOTALL) if len(t) == 1 and t in string.punctuation]
    # What is left once the escapes are read is the text, on one line, with what can't be seen.
    read = unescape(shown)
    assert read.replace(ZWSP, "").replace(JOINER, "") == " ".join(text.split())
    # The page's Markdown looks into that text for these (Streamlit 1.68's own patterns).
    assert not re.search(r"(?i)https?://|www\.", read)
    assert not re.search(r"(?<![^\s\W])[-.\w+]+@[-\w]+\.[-\w]+", read)
    assert not re.search(r"(^|\s)(<->|->|<-|--|>=|<=|~=)(\s|$)", read)
    assert not re.search(r":[\w+-]+:", read) and ":material/" not in shown


def test_no_line_can_break_inside_an_address_or_a_sign():
    """A zero-width space there would let a narrow window wrap "http" from "://"."""
    shown = unescape(questions.plain("see http://x.org/a, www.x.org, a@b.org -> c"))
    assert ZWSP not in shown and shown.count(JOINER) == 4


def test_a_colon_that_starts_no_name_gets_no_zero_width_space():
    assert questions.plain("Note: see 3:2 (a: b)") == r"Note\: see 3\:2 \(a\: b\)"


def test_brackets_inside_the_evidence_are_escaped():
    paragraphs = questions.marked("see [12] and ]x[", 0, 16, [(0, 16)])
    assert questions.highlighted(paragraphs) == r":yellow-background[**see \[12\] and \]x\[**]"


# --------------------------------------------------------------------------------------
# A document that can't be trusted
# --------------------------------------------------------------------------------------

def parsed(cfg, doc):
    return cfg.paths.data_dir / "parsed" / doc.corpus / f"{doc.doc_id}.json"


def reparsed(cfg, doc):
    other = make_doc(doc.doc_id, doc.corpus)
    other.text = other.text.replace("three", "seven")
    write_json(parsed(cfg, doc), other)


def no_hash(cfg, doc):
    path = qa_paths(cfg)["provenance"]
    record = json.loads(path.read_text(encoding="utf-8"))
    del record["docs"][f"{doc.corpus}/{doc.doc_id}"]
    write_json(path, record)


DAMAGE = {
    "parsed again": (reparsed, "d1.json was parsed again since its questions were made"),
    "missing": (lambda cfg, doc: parsed(cfg, doc).unlink(), "d1.json is missing"),
    "corrupt": (lambda cfg, doc: parsed(cfg, doc).write_text("{", encoding="utf-8"), "d1.json can't be read"),
    "not a document": (lambda cfg, doc: parsed(cfg, doc).write_text("[1]", encoding="utf-8"), "d1.json can't be read"),
    "no hash": (no_hash, "raw.provenance.json records no text hash for papers/d1"),
    "no provenance": (lambda cfg, doc: qa_paths(cfg)["provenance"].unlink(), "raw.provenance.json is missing"),
    "broken provenance": (lambda cfg, doc: qa_paths(cfg)["provenance"].write_text("{", encoding="utf-8"),
                          "raw.provenance.json can't be read"),
    "provenance without docs": (lambda cfg, doc: write_json(qa_paths(cfg)["provenance"], {}),
                                "raw.provenance.json can't be read"),
}


@pytest.mark.parametrize("damage, why", DAMAGE.values(), ids=DAMAGE)
def test_a_document_that_cant_be_trusted_gives_a_line_and_the_quote(cfg, damage, why):
    doc, other = make_doc(), make_doc("d2", "reports")
    write_docs(cfg, [doc, other])
    record = pair(doc, evidence=("three sites", "four replicates"))
    damage(cfg, doc)
    found = excerpt(cfg, record)
    assert not found.passages and not found.outside
    assert found.problem.startswith("No passage: ") and why in found.problem and "d1.json" in found.problem
    assert found.quotes == ("three sites", "four replicates")
    assert found.title == ("d1" if why.endswith(("is missing", "can't be read")) and "d1.json" in why
                           else "Rice in the Sahel")
    if "provenance" not in why or "no text hash" in why:            # the other document is unaffected
        assert excerpt(cfg, pair(other)).problem is None


@pytest.mark.parametrize("change", [
    lambda record: record.meta.pop("unit_spans"),
    lambda record: record.meta.update(unit_spans=[]),
    lambda record: record.meta.update(unit_spans=[[0, 100000]]),
    lambda record: record.meta.update(unit_spans=[[-1, 5]]),
    lambda record: record.meta.update(unit_spans=[[5, 5]]),
    lambda record: record.meta.update(unit_spans=[["0", "5"]]),
    lambda record: record.meta.update(unit_spans=[[1, 2, 3]]),
    lambda record: record.meta.update(unit_spans=7),
    lambda record: setattr(record.evidence[0], "end", 100000),
    lambda record: setattr(record.evidence[0], "start", None),
])
def test_offsets_outside_the_text_give_a_line_and_the_quote(cfg, change):
    doc = make_doc()
    write_docs(cfg, [doc])
    record = pair(doc)
    change(record)
    found = excerpt(cfg, record)
    assert not found.passages and found.quotes == ("three sites",)
    assert "filtered.jsonl are missing or outside the text of" in found.problem and "d1.json" in found.problem


def test_without_passages_only_the_title_is_read(cfg):
    doc = make_doc()
    write_docs(cfg, [doc])
    reparsed(cfg, doc)
    found = excerpt(cfg, pair(doc), passages=False)
    assert found == questions.Excerpt("Rice in the Sahel")


def test_each_document_is_read_once_per_draw(cfg, monkeypatch):
    from chunkeval.corpus import parsing

    doc = make_doc()
    write_docs(cfg, [doc])
    load, read = parsing.load_doc, []
    monkeypatch.setattr(parsing, "load_doc", lambda path: read.append(path) or load(path))
    write_raw(cfg, *(pair(doc, number) for number in range(3)))
    documents = questions.Documents(cfg)
    for number in range(3):
        documents.excerpt(pair(doc, number), Path("x.jsonl"))
    assert len(read) == 1


def test_a_document_without_blocks_costs_the_section_paths_only(cfg):
    doc = make_doc()
    record = pair(doc, kind="two_span", evidence=("four replicates", "Water management matters"),
                  units=("Trials ran at three sites. Each site had four replicates.",
                         "Water management matters most. Further trials are planned."))
    doc.blocks = []                     # a parsed file that loads, and has no block to take a path from
    write_docs(cfg, [doc])
    found = excerpt(cfg, record)
    assert [(p.label, p.section) for p in found.passages] == [("Passage A", ""), ("Passage B", "")]
    assert marks(found) == [["four replicates"], ["Water management matters"]] and found.problem is None


# --------------------------------------------------------------------------------------
# Questions made again since they were filtered
# --------------------------------------------------------------------------------------

MADE_AGAIN = "the questions were deleted or made again since they were filtered"


def recreate(cfg, doc):
    """What `gen-qa --recreate` does for a document parsed into another text, before it has a new question of it: the
    corpus's records are deleted and the new text's hash is recorded. Here "three" became "seven", of the same length,
    so the old offsets still fit and would mark the new words."""
    paths = qa_paths(cfg)
    delete_records(paths, [doc.corpus])
    reparsed(cfg, doc)
    settings, hashes = read_provenance(paths["provenance"])
    hashes[f"{doc.corpus}/{doc.doc_id}"] = text_sha256(load_doc(parsed(cfg, doc)))
    write_provenance(paths["provenance"], settings, hashes)


def test_no_passage_once_the_questions_were_made_again(cfg):
    """The screen still shows what filter-qa made of the old text, and the recorded hash is already the new one's."""
    cfg.run_id = "exp-a"                                        # not the finished study, whose line differs
    doc, report = make_doc(), make_doc("d2", "reports")
    old, other = pair(doc), pair(report)
    paths = write_workspace(cfg, [doc, report], kept=[old, other])

    def shown(record):
        return questions.Documents(cfg).excerpt(record, paths["filtered"])

    assert marks(shown(old)) == [["three sites"]]
    recreate(cfg, doc)                                          # the records are deleted and not made again yet
    found = shown(old)
    assert not found.passages and not found.outside and found.quotes == ("three sites",)
    assert found.problem.startswith("No passage: ") and "raw.jsonl" in found.problem and MADE_AGAIN in found.problem
    assert found.problem.endswith(f"{MADE_AGAIN}. Once gen-qa has run to the end, run filter-qa on the Run screen "
                                  "to bring this screen up to date.")
    assert shown(other).problem is None                         # another corpus, as it was

    new = load_doc(parsed(cfg, doc))                            # gen-qa asks again: the same id, other offsets
    append_jsonl(qa_paths(cfg)["raw"], pair(new, question=old.question, evidence=("seven sites.",),
                                            units=("Trials ran at seven sites.",)))
    found = shown(old)
    assert not found.passages and MADE_AGAIN in found.problem


@pytest.mark.parametrize("change", [
    lambda record: setattr(record, "question", "Another question?"),
    lambda record: setattr(record.evidence[0], "start", record.evidence[0].start + 1),
    lambda record: record.meta.update(unit_spans=[[0, 20]]),
], ids=["question", "evidence", "passage"])
def test_another_question_of_the_same_id_is_not_the_one_shown(cfg, change):
    doc = make_doc()
    paths = write_workspace(cfg, [doc], kept=[pair(doc)])
    new = pair(doc)
    change(new)
    write_raw(cfg, new)
    found = questions.Documents(cfg).excerpt(pair(doc), paths["filtered"])
    assert not found.passages and MADE_AGAIN in found.problem


@pytest.mark.parametrize("damage, why", [
    (recreate, "raw.jsonl is missing"),                         # one corpus: nothing is left of the file
    (lambda cfg, doc: qa_paths(cfg)["raw"].unlink(), "raw.jsonl is missing"),
    (lambda cfg, doc: qa_paths(cfg)["raw"].write_text("{x\n{}\n", encoding="utf-8"), "raw.jsonl can't be read"),
], ids=["made again, none yet", "missing", "broken"])
def test_without_raw_jsonl_there_is_no_passage_and_no_claim(cfg, damage, why):
    doc = make_doc()
    paths = write_workspace(cfg, [doc], kept=[pair(doc)])
    damage(cfg, doc)
    found = questions.Documents(cfg).excerpt(pair(doc), paths["filtered"])
    assert not found.passages and found.quotes == ("three sites",)
    assert why in found.problem and "made again" not in found.problem


def test_the_finished_study_is_told_no_stage_to_run(cfg):
    cfg.run_id = runner.READ_ONLY_RUNS[0]
    doc = make_doc()
    paths = write_workspace(cfg, [doc], kept=[pair(doc)])
    write_raw(cfg, pair(doc, question="Another question?"))
    found = questions.Documents(cfg).excerpt(pair(doc), paths["filtered"])
    assert found.problem.endswith(f"{MADE_AGAIN}.") and "Run screen" not in found.problem


@pytest.mark.parametrize("in_the_way", ["data folder", "vector cache"])
def test_a_locked_experiment_is_told_why_and_no_stage_to_run(cfg, tmp_path, monkeypatch, in_the_way):
    """An experiment of its own run_id on the finished study's data: the Run screen has no button for `filter-qa`."""
    study = tmp_path / "study_data"
    monkeypatch.setattr(runner, "STUDY_DATA_DIR", study)
    cfg.run_id = "exp-a"
    if in_the_way == "data folder":
        cfg.paths.data_dir, reason = study, runner.IN_STUDY_DATA
    else:
        cfg.embedding.cache_dir, reason = study / "embeddings", runner.IN_STUDY_VECTORS
    folder = cfg.paths.data_dir / "qa"
    assert questions.no_questions(cfg, folder).endswith(
        f"data/qa`. The Run screen can't run `filter-qa` for this experiment: {reason}.")
    doc = make_doc()
    paths = write_workspace(cfg, [doc], kept=[pair(doc)])
    write_raw(cfg, pair(doc, question="Another question?"))
    found = questions.Documents(cfg).excerpt(pair(doc), paths["filtered"])
    assert found.problem.endswith(f"{MADE_AGAIN}.") and "Run screen" not in found.problem


def test_every_question_of_a_real_filter_qa_has_its_passage(two_corpora):
    cfg = two_corpora[0]
    filtering.run(cfg, None, corpora=["papers", "reports"])
    files = questions.question_files(cfg)
    documents = questions.Documents(cfg)
    every = [(pair_, file.path) for file in files.values() for pair_ in file.pairs]
    assert len(every) == 10
    for record, path in every:
        found = documents.excerpt(record, path)
        assert found.problem is None and found.passages, record.id


def test_raw_jsonl_is_parsed_once_and_two_data_folders_fit(cfg, tmp_path, monkeypatch):
    from chunkeval.qa import generation

    doc = make_doc()
    second = cfg.model_copy(deep=True)
    second.paths.data_dir = tmp_path / "second"
    for one in (cfg, second):
        write_workspace(one, [doc], kept=[pair(doc), pair(doc, 2)])
    questions._load.cache_clear()
    load, read = generation.load_pairs, []
    monkeypatch.setattr(generation, "load_pairs", lambda path: read.append(path) or load(path))
    for one in (cfg, second, cfg, second):                      # four draws
        kept = questions.question_files(one)["kept"]
        documents = questions.Documents(one)
        assert all(documents.excerpt(record, kept.path).passages for record in kept.pairs)
    assert sorted(path.name for path in read) == sorted(["filtered.jsonl", "rejected.jsonl", "raw.jsonl"] * 2)


def test_raw_jsonl_is_looked_up_once_per_draw(cfg, monkeypatch):
    """Not once per card: every look builds the lookup by id over all its records again."""
    doc = make_doc()
    paths = write_workspace(cfg, [doc], kept=[pair(doc, number) for number in range(3)])
    read, looked = questions._read, []
    monkeypatch.setattr(questions, "_read", lambda path: looked.append(path.name) or read(path))
    for draws in (1, 2):
        documents = questions.Documents(cfg)
        assert all(documents.excerpt(pair(doc, number), paths["filtered"]).passages for number in range(3))
        assert looked == ["raw.jsonl"] * draws


# --------------------------------------------------------------------------------------
# A byte order mark
# --------------------------------------------------------------------------------------

def test_a_byte_order_mark_at_the_edge_of_the_evidence_is_no_part_of_it():
    """The browser takes it for a space, at which bold text can't begin or end."""
    text = "Rice \ufeffyields rose.\ufeff Next."
    paragraphs = questions.marked(text, 0, len(text), [(5, 19)])
    assert questions.highlighted(paragraphs) == r"Rice :yellow-background[**yields rose\.**] Next\."


def test_a_byte_order_mark_at_the_edge_of_a_question_is_no_part_of_it():
    assert questions.plain("\ufeffWhy?\ufeff") == r"Why\?"


# --------------------------------------------------------------------------------------
# Reading the question files
# --------------------------------------------------------------------------------------

def test_a_missing_file_and_a_broken_one(cfg):
    paths = write_workspace(cfg, [make_doc()], kept=[pair(make_doc())], rejects=[rejected(make_doc(), 2)])
    paths["rejected"].unlink()
    files = questions.question_files(cfg)
    assert len(files["kept"].pairs) == 1 and files["kept"].problem is None
    assert files["rejected"].pairs is None and files["rejected"].missing
    assert files["rejected"].problem.endswith("rejected.jsonl is missing")
    paths["rejected"].write_text("{broken\n{}\n", encoding="utf-8")
    files = questions.question_files(cfg)
    assert files["rejected"].pairs is None and not files["rejected"].missing
    assert "rejected.jsonl can't be read" in files["rejected"].problem
    paths["rejected"].write_text('{"id": "only"}\n', encoding="utf-8")
    assert "rejected.jsonl can't be read" in questions.question_files(cfg)["rejected"].problem


def test_a_file_is_parsed_once_and_again_after_it_was_replaced(cfg):
    doc = make_doc()
    paths = write_workspace(cfg, [doc], kept=[pair(doc)])
    first = questions.question_files(cfg)["kept"].pairs
    assert questions.question_files(cfg)["kept"].pairs is first
    info = paths["filtered"].stat()
    write_jsonl(paths["filtered"], [pair(doc), pair(doc, 2)])
    os.utime(paths["filtered"], ns=(info.st_atime_ns, info.st_mtime_ns))     # another size at the same time
    assert [p.id for p in questions.question_files(cfg)["kept"].pairs] == ["d1:u1", "d1:u2"]
    # The same size at another time is another file too.
    second = questions.question_files(cfg)["kept"].pairs
    info = paths["filtered"].stat()
    os.utime(paths["filtered"], ns=(info.st_atime_ns, info.st_mtime_ns + 10**9))
    assert questions.question_files(cfg)["kept"].pairs is not second


def test_what_is_kept_in_memory_is_bounded_and_never_changed(stage):
    cfg, _, _ = stage
    filtering.run(cfg, None, corpora=["papers"])
    files = questions.question_files(cfg)
    every = [*files["kept"].pairs, *files["rejected"].pairs]
    before = copy.deepcopy([asdict(p) for p in every])
    documents = questions.Documents(cfg)
    kept = {p.id: p for p in files["kept"].pairs}
    for record in every:
        documents.excerpt(record, files["kept"].path)
        questions.why_rejected(record, {}, kept)
        questions.critic_scores(record)
    questions.reason_options(every)
    questions.select(every, search="sahel")
    assert [asdict(p) for p in every] == before and isinstance(files["kept"].pairs, tuple)
    assert questions._load.cache_info().maxsize == 6


def test_no_questions_says_what_to_do(cfg):
    folder = cfg.paths.data_dir / "qa"
    cfg.run_id = "exp-a"
    assert questions.no_questions(cfg, folder).endswith("data/qa`. Run `filter-qa` on the Run screen.")
    cfg.run_id = runner.READ_ONLY_RUNS[0]
    line = questions.no_questions(cfg, folder)
    assert "aren't on this computer" in line and "Run screen" not in line


def test_corpora_outside_the_config_are_counted():
    papers, reports, other = make_doc(), make_doc("d2", "reports"), make_doc("d3", "theses")
    files = {"kept": questions.QuestionFile(Path("a"), (pair(papers), pair(reports), pair(other), pair(reports, 2))),
             "rejected": questions.QuestionFile(Path("b"), (rejected(reports),))}
    assert [p.id for p in questions.in_corpora(files["kept"].pairs, ["papers"])] == ["d1:u1"]
    assert questions.left_out(files, ["papers"]) == \
        "Not shown, since this experiment leaves the corpus out: reports (2 kept, 1 rejected), theses (1 kept)."
    assert questions.left_out(files, ["papers", "reports", "theses"]) is None
    files["rejected"] = questions.QuestionFile(Path("b"), problem="broken")
    assert "rejected" not in questions.left_out(files, ["papers"])


# --------------------------------------------------------------------------------------
# The filters
# --------------------------------------------------------------------------------------

def test_the_reasons_of_the_filter_are_grouped_by_stage_and_counted():
    doc = make_doc()
    pairs = [duplicate(doc), low(doc, None, ["critic_usefulness: 1", "critic_groundedness: 2"]),
             rejected(doc, 2, ["question_too_short: 3 words", "not_a_question"]), rejected(doc, 3, ["not_a_question"]),
             low(doc, None, ["critic_bad_output: passage call: x", "critic_bad_output: question call: y"]),
             rejected(doc, 4, ["zzz_new"], stage_name="new stage")]
    options = questions.reason_options(pairs)
    assert list(options.values()) == [
        "Checks: Doesn't end with a question mark (2)", "Checks: Too short (1)", "Critic: Low groundedness (1)",
        "Critic: Low usefulness (1)", "Critic: The critic's answer couldn't be used (1)",
        "Duplicates: Duplicate of a kept question (1)", "zzz_new (1)"]
    assert list(options)[:2] == ["not_a_question", "question_too_short"]


def test_a_question_with_several_reasons_is_found_under_each():
    doc = make_doc()
    both = rejected(doc, 1, ["not_a_question", "abstention"])
    one = rejected(doc, 2, ["abstention"])
    assert questions.select([both, one], reason="not_a_question") == [both]
    assert questions.select([both, one], reason="abstention") == [both, one]


def test_the_search_wants_every_word_in_question_answer_or_ids():
    doc = make_doc()
    records = [pair(doc, 1, question="Where did the Sahel TRIALS run?", answer="At three sites."),
               pair(make_doc("zz9"), 2, question="How did yields change?", answer="They rose.")]
    found = lambda words: [p.unit_id for p in questions.select(records, search=words)]
    assert found("") == ["u1", "u2"] and found("   ") == ["u1", "u2"]
    assert found("sahel trials") == ["u1"] and found("THREE trials") == ["u1"]
    assert found("sahel yields") == [] and found("zz9") == ["u2"] and found("zz9:u2") == ["u2"]
    assert found("d1:u1") == ["u1"] and found("they rose") == ["u2"]


def test_the_question_types(cfg):
    doc = make_doc()
    records = [pair(doc, 1, qtype="why"), pair(doc, 2, qtype="odd"), pair(doc, 3, qtype="factoid")]
    cfg.qa.question_types = ["factoid", "comparison", "why"]
    assert questions.question_types(cfg, records) == ["factoid", "why", "odd"]
    assert questions.select(records, question_type="why") == [records[0]]


@pytest.mark.parametrize("page, total, line", [
    (1, 345, "Questions 1–10 of 345"), (2, 345, "Questions 11–20 of 345"), (35, 345, "Questions 341–345 of 345"),
    (1, 1, "Question 1 of 1"), (3, 21, "Question 21 of 21"), (1, 1756, "Questions 1–10 of 1,756"),
])
def test_the_line_of_the_shown_questions(page, total, line):
    assert questions.shown_text(page, total) == line


# --------------------------------------------------------------------------------------
# Imports and wording
# --------------------------------------------------------------------------------------

def test_importing_the_page_loads_no_stage_torch_or_pandas():
    """(`corpus.parsing` is loaded by the Run screen already.)"""
    code = ("import sys, chunkeval.ui.questions_page, chunkeval.ui.labelling; "
            "print([m for m in ('chunkeval.qa.filtering', 'chunkeval.qa.generation', 'torch', 'pandas') "
            "if m in sys.modules])")
    env = {**os.environ, "PYTHONPATH": str(Path(questions.__file__).parents[2])}
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, check=True)
    assert done.stdout.strip() == "[]"


def test_the_wording_of_the_screen_uses_the_report_names():
    from chunkeval.ui import labelling

    for module in (questions, questions_page, labelling):
        source = Path(module.__file__).read_text(encoding="utf-8").lower()
        assert "recursive" not in source and "character" not in source
