"""ui/labelling.py — hand labelling without Streamlit: the sample of a real `filter-qa` and made-up ones matched with the
question files, saving and reading the labels, the agreement of the critic and the checks with them, each case in
which nothing can be labelled, and the warning before `eval` for a new subject.

Offline, under tmp_path, on the made-up workspace of test_ui_questions.py.
"""
import csv
import re
import threading
import time

import pytest
import yaml

from chunkeval.core.store import write_jsonl
from chunkeval.qa import filtering
from chunkeval.ui import labelling, questions, runner, subject
from test_filtering import stage  # noqa: F401  (the fixture)
from test_ui_questions import duplicate, make_doc, pair, rejected, write_workspace
from test_ui_results_page import snapshot
from test_ui_subject import HOSPITAL, write


def write_sample(cfg, records):
    """The sample as `filter-qa` writes it, with `records` in this order; the columns nothing here reads are empty."""
    path = labelling.sample_path(cfg)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=filtering.LABELLING_COLUMNS, restval="")
        writer.writeheader()
        writer.writerows({"id": r.id, "corpus": r.corpus, "question": r.question, "answer": r.answer}
                         for r in records)
    return path


def sample_of(cfg):
    return labelling.read_sample(cfg, questions.question_files(cfg))


def made(cfg, records=2):
    """`records` kept questions of one document, all in the sample."""
    doc = make_doc()
    kept = [pair(doc, n) for n in range(1, records + 1)]
    write_workspace(cfg, [doc], kept=kept)
    write_sample(cfg, kept)
    return kept


def label_all(cfg, labels_by_id):
    """Save `labels_by_id` (question id -> label) for the current sample, and return the agreement."""
    items = sample_of(cfg).items
    for item in items:
        labelling.save(labelling.labels_path(cfg), item.key, labels_by_id[item.pair.id], "")
    return labelling.agreement(items, labelling.read_labels(labelling.labels_path(cfg)))


def subject_prompts(cfg, folder, **changes):
    """Give `cfg` prompt files of its own in `folder`, filled for HOSPITAL with `changes`."""
    own = write(folder, subject.prompt_files({**HOSPITAL, **changes}))
    for name in subject.NAMES:
        setattr(cfg.prompts, name, getattr(own, name))


def new_subject(ui_configs, name="default"):
    """Give the config `name` of `ui_configs` the prompts of another subject, and a sample of two questions."""
    cfg = ui_configs.load(name)
    subject_prompts(cfg, ui_configs.tmp_path / "prompts" / name)
    path = ui_configs.configs_dir / f"{name}.yaml"
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    raw["prompts"] = {key: str(getattr(cfg.prompts, key)) for key in subject.NAMES}
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    made(cfg)
    return ui_configs.load(name)


# --------------------------------------------------------------------------------------
# The sample
# --------------------------------------------------------------------------------------

def test_the_sample_of_a_real_filter_qa_is_matched_completely(stage):
    cfg, _, pairs = stage
    filtering.run(cfg, None, corpora=["papers"])
    with open(labelling.sample_path(cfg), encoding="utf-8", newline="") as f:
        ids = [row["id"] for row in csv.DictReader(f)]
    found = sample_of(cfg)
    assert found.problem is None and found.unmatched is None
    assert [item.pair.id for item in found.items] == ids and len(ids) == 4          # the sample's own order
    assert {item.pair.id: item.side for item in found.items} == {
        pairs["good"].id: "kept", pairs["two_span"].id: "kept", pairs["checks"].id: "rejected",
        pairs["critic"].id: "rejected"}


def test_every_matched_row_whatever_the_config_lists_now(cfg):
    doc, report = make_doc(), make_doc("d2", "reports")
    kept, gone = [pair(doc), pair(report)], pair(doc, 3)
    write_workspace(cfg, [doc, report], kept=kept, rejects=[rejected(doc, 2)])
    write_sample(cfg, [kept[1], gone, rejected(doc, 2), kept[0]])
    cfg.paths.corpora = {"papers": cfg.paths.corpora["papers"]}
    found = sample_of(cfg)
    assert [(item.side, item.pair.id) for item in found.items] == [("kept", "d2:u1"), ("rejected", "d1:u2"),
                                                                   ("kept", "d1:u1")]
    assert found.unmatched == ("1 of the sample's 4 questions isn't offered: it was deleted or made again since the "
                               "sample was drawn.")


@pytest.mark.parametrize("field", ["question", "answer", "id", "corpus"])
def test_a_row_counts_only_with_the_same_corpus_id_question_and_answer(cfg, field):
    kept = made(cfg, 3)
    changed = pair(make_doc(), 1)
    setattr(changed, field, "reports" if field == "corpus" else "Another one?")
    changed_too = pair(make_doc(), 2, answer="Four.")
    write_sample(cfg, [changed, changed_too, kept[2]])
    found = sample_of(cfg)
    assert [item.pair.id for item in found.items] == ["d1:u3"]
    assert found.unmatched.startswith("2 of the sample's 3 questions aren't offered: they were ")


def test_text_the_csv_has_to_quote_is_matched(cfg):
    doc = make_doc()
    record = pair(doc, question='Why, "really",\r\nthree — ≥ α?', answer="Line one\nline two\rthree")
    write_workspace(cfg, [doc], kept=[record])
    write_sample(cfg, [record])
    assert [item.pair.question for item in sample_of(cfg).items] == [record.question]


def test_a_sample_saved_with_a_byte_order_mark_is_read(cfg):
    made(cfg)
    path = labelling.sample_path(cfg)
    path.write_bytes(b"\xef\xbb\xbf" + path.read_bytes())
    assert len(sample_of(cfg).items) == 2


def test_after_the_last_question_comes_the_first_without_a_label(cfg):
    keys = [(str(n), "", "", "") for n in range(4)]
    labels = {keys[n]: labelling.Label(1, "") for n in (0, 2)}
    assert labelling.next_unlabelled(keys, labels, -1) == 1
    assert labelling.next_unlabelled(keys, labels, 1) == 3
    assert labelling.next_unlabelled(keys, labels, 3) == 1                         # round to the start
    labels |= {keys[1]: labelling.Label(0, "")}
    assert labelling.next_unlabelled(keys, labels, 3) == 3                         # itself, when it is the only one
    labels |= {keys[3]: labelling.Label(0, "")}
    assert labelling.next_unlabelled(keys, labels, 0) is None


# --------------------------------------------------------------------------------------
# When nothing can be labelled
# --------------------------------------------------------------------------------------

def test_without_a_sample_the_line_says_who_writes_it(cfg):
    cfg.run_id = "exp-a"
    made(cfg)
    labelling.sample_path(cfg).unlink()
    found = sample_of(cfg)
    assert not found.items and "`filter-qa` writes it" in found.problem and "filter_qa_labelling.csv`" in found.problem
    assert found.problem.endswith("Run `filter-qa` on the Run screen.")


def test_the_finished_study_without_a_sample_is_told_no_stage_to_run(cfg):
    cfg.run_id = runner.READ_ONLY_RUNS[0]
    made(cfg)                                           # its questions are here, only the sample isn't
    labelling.sample_path(cfg).unlink()
    line = sample_of(cfg).problem
    assert line.endswith("is missing.") and "Run screen" not in line and "aren't on this computer" not in line


def test_a_locked_experiment_is_told_why_and_no_stage_to_run(cfg, tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "STUDY_DATA_DIR", tmp_path / "study_data")
    cfg.run_id, cfg.paths.data_dir = "exp-a", tmp_path / "study_data"
    doc = make_doc()
    write_workspace(cfg, [doc], kept=[pair(doc)])
    line = sample_of(cfg).problem
    assert line.endswith(f"The Run screen can't run `filter-qa` for this experiment: {runner.IN_STUDY_DATA}.")
    write_sample(cfg, [pair(doc, 2)])                   # nothing matches: no advice to draw another either
    line = sample_of(cfg).problem
    assert "none of the sample's questions" in line and "Run screen" not in line and "delete `" not in line


@pytest.mark.parametrize("damage, why", [
    (lambda path: path.write_bytes(b"\xff\xfe\x00"), "UnicodeDecodeError"),
    (lambda path: path.write_text("id;corpus;question;answer\n1;papers;q;a\n"), "no column id, corpus"),
    (lambda path: path.write_text("id,corpus,question\n1,papers,q\n"), "no column answer"),
    (lambda path: path.write_text("id,corpus,question,answer\n1,papers\n"), "line 2 has too few fields"),
    (lambda path: path.write_text('id,corpus,question,answer\n1,papers,"q,a\n'), "Error"),
    (lambda path: (path.unlink(), path.mkdir()), "IsADirectoryError"),
], ids=["encoding", "delimiter", "column", "short row", "quote", "folder"])
def test_a_sample_that_cant_be_read_is_one_line(cfg, damage, why):
    made(cfg)
    damage(labelling.sample_path(cfg))
    found = sample_of(cfg)
    assert not found.items and found.problem.startswith("The sample can't be read: ")
    assert why in found.problem.replace("\\", "") and "labelling.csv" in found.problem.replace("\\", "")


@pytest.mark.parametrize("text", ["", "id,corpus,question,answer\n"], ids=["empty", "header only"])
def test_a_sample_without_questions(cfg, text):
    made(cfg)
    labelling.sample_path(cfg).write_text(text)
    found = sample_of(cfg)
    assert not found.items and found.problem                    # "no column" for the empty file
    assert ("holds no question" in found.problem) == bool(text)


@pytest.mark.parametrize("name", ["filtered", "rejected"])
@pytest.mark.parametrize("damage, why", [(lambda path: path.unlink(), "is missing"),
                                         (lambda path: path.write_text("{x\n{}\n"), "can't be read")],
                         ids=["missing", "broken"])
def test_without_both_question_files_nothing_is_labelled(cfg, name, damage, why):
    made(cfg)
    damage(filtering.filter_paths(cfg)[name])
    found = sample_of(cfg)
    assert not found.items and found.problem.startswith("The sample can't be compared with the filter's decisions")
    shown = found.problem.replace("\\", "")
    assert f"{name}.jsonl" in shown and why in shown


@pytest.mark.parametrize("run_id, allowed", [("exp-a", True), (runner.READ_ONLY_RUNS[0], False)])
def test_no_row_matches(cfg, run_id, allowed):
    cfg.run_id = run_id
    made(cfg)
    write_sample(cfg, [pair(make_doc(), 7)])
    found = sample_of(cfg)
    assert not found.items and "none of the sample's questions" in found.problem
    assert "deleted or made again" in found.problem
    assert ("delete `" in found.problem) == allowed and ("run `filter-qa`" in found.problem) == allowed


def test_reading_creates_nothing(cfg, tmp_path):
    before = snapshot(tmp_path)
    assert sample_of(cfg).problem and labelling.read_labels(labelling.labels_path(cfg)) == {}
    assert snapshot(tmp_path) == before and not cfg.paths.runs_dir.exists()
    made(cfg)
    before = snapshot(tmp_path)
    assert len(sample_of(cfg).items) == 2 and labelling.read_labels(labelling.labels_path(cfg)) == {}
    assert snapshot(tmp_path) == before


# --------------------------------------------------------------------------------------
# The labels
# --------------------------------------------------------------------------------------

NOTE = 'Too broad, "which sites"?\nSecond line — Côte d\'Ivoire, ≥ α;\r\nthird'


def rows_of(path):
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def test_save_change_and_reload(cfg):
    kept = made(cfg)
    path = labelling.labels_path(cfg)
    first, second = map(labelling.key_of, kept)
    sample = labelling.sample_path(cfg).read_bytes()
    assert labelling.save(path, first, labelling.GOOD, NOTE) == {first: labelling.Label(1, NOTE)}
    assert labelling.read_labels(path) == {first: labelling.Label(1, NOTE)}
    labelling.save(path, second, labelling.BAD, "")
    labelling.save(path, first, labelling.BAD, NOTE + " changed")
    assert labelling.read_labels(path) == {first: labelling.Label(0, NOTE + " changed"),
                                           second: labelling.Label(0, "")}
    assert [list(row) for row in rows_of(path)] == [list(labelling.LABEL_COLUMNS)] * 2      # one row a question
    assert [(row["id"], row["corpus"], row["label"]) for row in rows_of(path)] == [("d1:u1", "papers", "0"),
                                                                                  ("d1:u2", "papers", "0")]
    assert labelling.sample_path(cfg).read_bytes() == sample                                # never changed
    assert sorted(p.name for p in path.parent.iterdir()) == ["filter_qa_labelling.csv", "qa_labels.csv"]


def test_a_file_saved_by_a_spreadsheet_is_read(cfg):
    made(cfg)
    path = labelling.labels_path(cfg)
    path.write_bytes("\ufeffnotes,label,answer,question,corpus,id\r\nx,1,a,q,papers,1\r\n\r\n".encode())
    key = ("papers", "1", "q", "a")
    assert labelling.read_labels(path) == {key: labelling.Label(1, "x")}
    labelling.save(path, ("papers", "2", "q", "a"), labelling.BAD, "")
    assert labelling.read_labels(path)[key] == labelling.Label(1, "x") and len(rows_of(path)) == 2


def test_rows_outside_the_sample_are_kept(cfg):
    kept = made(cfg)
    path = labelling.labels_path(cfg)
    old = ("reports", "gone:u1", "A question of another sample?", "Yes.")
    labelling.save(path, old, labelling.GOOD, "hand work")
    labelling.save(path, labelling.key_of(kept[0]), labelling.BAD, "")
    labelling.save(path, labelling.key_of(kept[0]), labelling.GOOD, "")
    assert labelling.read_labels(path)[old] == labelling.Label(1, "hand work") and len(rows_of(path)) == 2


def test_a_label_of_a_second_session_is_not_lost(cfg):
    kept = made(cfg)
    path = labelling.labels_path(cfg)
    first, second = map(labelling.key_of, kept)
    assert labelling.read_labels(path) == {}                    # what this session's page has drawn
    labelling.save(path, second, labelling.BAD, "from the other tab")
    labelling.save(path, first, labelling.GOOD, "")
    assert set(labelling.read_labels(path)) == {first, second}


def test_two_saves_at_the_same_time_keep_both(cfg, monkeypatch):
    """Two tabs are two threads: without the lock both read the file before either writes it."""
    made(cfg)
    path = labelling.labels_path(cfg)
    read = labelling._rows

    def slow(where):
        rows = read(where)
        time.sleep(0.2)
        return rows

    monkeypatch.setattr(labelling, "_rows", slow)
    threads = [threading.Thread(target=labelling.save, args=(path, ("papers", str(n), "q", "a"), 1, ""))
               for n in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert sorted(row["id"] for row in rows_of(path)) == ["0", "1"]


def test_a_question_made_again_under_its_id_has_no_label(cfg):
    kept = made(cfg)
    path = labelling.labels_path(cfg)
    labelling.save(path, labelling.key_of(kept[0]), labelling.GOOD, "old one")
    new = pair(make_doc(), 1, question="Made again under the same id?")
    write_workspace(cfg, [make_doc()], kept=[new, kept[1]])
    write_sample(cfg, [new])
    item = sample_of(cfg).items[0]
    assert item.pair.id == kept[0].id and item.key not in labelling.read_labels(path)
    labelling.save(path, item.key, labelling.BAD, "")
    assert [(row["question"], row["notes"]) for row in rows_of(path)] == [(kept[0].question, "old one"),
                                                                         (new.question, "")]


HEADER = "id,corpus,question,answer,label,notes\n"
UNTRUSTED = {
    "encoding": (HEADER.encode() + b"1,papers,q,a,1,\xff\n", "can't be read"),
    "a column missing": (b"id,corpus,question,answer,label\n1,papers,q,a,1\n", "doesn't have the columns"),
    "a column more": (b"id,corpus,question,answer,label,notes,mine\n1,papers,q,a,1,,x\n", "doesn't have the columns"),
    "a column twice": (b"id,corpus,question,answer,label,notes,notes\n1,papers,q,a,1,x,y\n",
                       "doesn't have the columns"),
    "semicolons": (b"id;corpus;question;answer;label;notes\n", "doesn't have the columns"),
    "empty": (b"", "doesn't have the columns"),
    "label 2": (HEADER.encode() + b"1,papers,q,a,2,\n", "row 2 of"),
    "no label": (HEADER.encode() + b"1,papers,q,a,1,\n2,papers,q,a,,a note\n", "row 3 of"),
    "label good": (HEADER.encode() + b"1,papers,q,a,good,\n", "has the label 'good', not 1 or 0"),
    "a field more": (HEADER.encode() + b"1,papers,q,a,1,a note, with a comma\n", "has 7 fields, not 6"),
    "a field less": (HEADER.encode() + b"1,papers,q,a,1\n", "has 5 fields, not 6"),
    "an open quote": (HEADER.encode() + b'1,papers,q,a,1,"a note\n2,papers,q,a,1,\n', "can't be read"),
}


@pytest.mark.parametrize("content, why", UNTRUSTED.values(), ids=UNTRUSTED)
def test_a_labels_file_that_cant_be_trusted_is_never_written(cfg, content, why):
    made(cfg)
    path = labelling.labels_path(cfg)
    path.write_bytes(content)
    before = sorted(path.parent.iterdir())
    with pytest.raises(labelling.LabelsError, match=why) as error:
        labelling.read_labels(path)
    assert "qa_labels.csv" in str(error.value)
    with pytest.raises(labelling.LabelsError, match=why):
        labelling.save(path, ("papers", "3", "q", "a"), labelling.GOOD, "")
    assert path.read_bytes() == content and sorted(path.parent.iterdir()) == before


def test_a_folder_in_the_place_of_the_labels_file(cfg):
    made(cfg)
    labelling.labels_path(cfg).mkdir()
    with pytest.raises(labelling.LabelsError, match="can't be read"):
        labelling.read_labels(labelling.labels_path(cfg))


def full_disk(*args):
    raise OSError(28, "No space left on device")


@pytest.mark.parametrize("notes, error, replace", [
    ("fine", OSError, full_disk),
    ("half a character: \ud800", UnicodeError, None),           # fails while the temp file is written
    ("x" * (csv.field_size_limit() + 1), ValueError, None),     # would be written, and never read again
], ids=["replace", "write", "too long"])
def test_a_failing_write_leaves_the_old_file_and_no_temp_file(cfg, monkeypatch, notes, error, replace):
    kept = made(cfg)
    path = labelling.labels_path(cfg)
    labelling.save(path, labelling.key_of(kept[0]), labelling.GOOD, "first")
    before, files = path.read_bytes(), sorted(path.parent.iterdir())
    if replace:
        monkeypatch.setattr(labelling.os, "replace", replace)
    with pytest.raises(error):
        labelling.save(path, labelling.key_of(kept[1]), labelling.BAD, notes)
    assert path.read_bytes() == before and sorted(path.parent.iterdir()) == files


def test_saving_makes_no_folder(cfg):
    with pytest.raises(FileNotFoundError):
        labelling.save(labelling.labels_path(cfg), ("papers", "1", "q", "a"), labelling.GOOD, "")
    assert not cfg.paths.runs_dir.exists()


# --------------------------------------------------------------------------------------
# A double click
# --------------------------------------------------------------------------------------

def test_a_double_click_is_a_click_on_another_question_within_a_second(tmp_path, monkeypatch):
    assert labelling.clock is time.monotonic and labelling.DOUBLE_CLICK_SECONDS == 1
    monkeypatch.setattr(labelling, "clock", lambda: 100.0)
    one, other = ("alpha", "1", "One?", "yes"), ("alpha", "2", "Two?", "no")
    path, elsewhere = tmp_path / "qa_labels.csv", tmp_path / "other" / "qa_labels.csv"
    assert not labelling.double_click(None, path, one)
    assert labelling.double_click((path, one, 99.01), path, other)
    assert labelling.double_click((path, one, 99.99), elsewhere, one)          # another experiment's labels
    assert not labelling.double_click((path, one, 99.0), path, other)
    assert not labelling.double_click((path, one, 99.99), path, one)


# --------------------------------------------------------------------------------------
# The agreement
# --------------------------------------------------------------------------------------

def test_the_agreement_with_every_outcome(cfg):
    """Kept 3 (2 labelled good), rejected by the critic 2 (1 bad), by the checks 2 (both bad), a bad answer of the
    critic 1 (good), duplicates 2 (1 good). The critic gave a verdict on kept, its own rejections and the duplicates:
    7, of which it agrees with 2 + 1 + 1."""
    doc = make_doc()
    kept = [pair(doc, n) for n in (1, 2, 3)]
    rejects = [rejected(doc, 4, ["critic_specificity: 2"], "critic"),
               rejected(doc, 5, ["critic_usefulness: 1"], "critic"),
               rejected(doc, 6), rejected(doc, 7, ["abstention"]),
               rejected(doc, 8, ["critic_bad_output: passage call: x", "critic_bad_output: question call: y"], "critic"),
               duplicate(doc, "duplicate_of: d1:u1 (0.95)"), duplicate(doc, "duplicate_of: d1:u2 (0.99)")]
    rejects[-2].id, rejects[-1].id = "d1:u9", "d1:u10"
    write_workspace(cfg, [doc], kept=kept, rejects=rejects)
    write_sample(cfg, [*kept, *rejects])
    good = {"d1:u1", "d1:u2", "d1:u5", "d1:u8", "d1:u9"}
    found = label_all(cfg, {record.id: int(record.id in good) for record in [*kept, *rejects]})
    assert (found.agree, found.verdicts) == (4, 7)
    assert labelling.critic_sentence(found) == \
        "The critic agrees with your labels on 4 of 7 questions it gave a verdict on (57%)."
    assert found.rows == (("Kept", 3, 2), ("Rejected by the critic", 2, 1), ("Rejected by the checks", 2, 2),
                          ("The critic's answer couldn't be used", 1, 0), ("Removed as a duplicate", 2, 1))
    assert [(title, [item.pair.id for item in group]) for title, group in found.disagreements] == [
        ("Kept or removed as a duplicate, but labelled bad", ["d1:u3", "d1:u10"]),
        ("Rejected, but labelled good", ["d1:u5", "d1:u8"])]


def test_no_verdict_gives_no_share(cfg):
    doc = make_doc()
    rejects = [rejected(doc, 1), rejected(doc, 2, ["critic_bad_output: passage call: x"], "critic")]
    write_workspace(cfg, [doc], rejects=rejects)
    write_sample(cfg, rejects)
    found = label_all(cfg, {"d1:u1": 0, "d1:u2": 0})
    assert found.verdicts == 0 and labelling.critic_sentence(found) is None and not found.disagreements
    assert found.rows == (("Rejected by the checks", 1, 1), ("The critic's answer couldn't be used", 1, 1))


def test_one_group_of_disagreements_and_a_record_without_a_stage(cfg):
    doc = make_doc()
    kept, odd = pair(doc, 1), rejected(doc, 2, stage_name="something new")
    write_workspace(cfg, [doc], kept=[kept], rejects=[odd])
    write_sample(cfg, [kept, odd])
    found = label_all(cfg, {"d1:u1": 0, "d1:u2": 0})
    assert [title for title, _ in found.disagreements] == ["Kept, but labelled bad"]
    assert found.rows == (("Kept", 1, 0), ("Rejected, at no known stage", 1, 1))
    assert labelling.critic_sentence(found) == \
        "The critic agrees with your labels on 0 of 1 question it gave a verdict on (0%)."


def test_another_threshold_changes_the_outcome_with_the_same_labels(stage):
    cfg, _, pairs = stage
    filtering.run(cfg, None, corpora=["papers"])
    labels = {record.id: labelling.GOOD for record in pairs.values()} | {pairs["checks"].id: labelling.BAD}
    found = label_all(cfg, labels)
    assert (found.agree, found.verdicts) == (2, 3)
    assert dict((name, (n, right)) for name, n, right in found.rows) == {
        "Kept": (2, 2), "Rejected by the critic": (1, 0), "Rejected by the checks": (1, 1)}
    cfg.qa.critic_min_score = 2                             # the question the critic rejected is kept now
    filtering.run(cfg, None, corpora=["papers"])
    items = sample_of(cfg).items                            # the sample is the one drawn before
    found = labelling.agreement(items, labelling.read_labels(labelling.labels_path(cfg)))
    assert (found.agree, found.verdicts) == (3, 3) and not found.disagreements
    assert dict((name, (n, right)) for name, n, right in found.rows) == {"Kept": (3, 3),
                                                                          "Rejected by the checks": (1, 1)}


def test_the_share():
    assert labelling.share(21, 25) == "21 of 25 (84%)" and labelling.share(0, 1) == "0 of 1 (0%)"


# --------------------------------------------------------------------------------------
# The warning before `eval`
# --------------------------------------------------------------------------------------

def as_read(text):
    """A Markdown string as the reader sees it."""
    return re.sub(r"\\(.)", r"\1", text).replace("\u200b", "").replace("\u2060", "")


@pytest.fixture
def hospital(cfg, tmp_path):
    """An experiment of another subject, on an empty data folder."""
    cfg.run_id = "exp-a"
    subject_prompts(cfg, tmp_path / "prompts")
    return cfg


def reason(about):
    """The first part of a warning, as read."""
    return ("The critic's minimum score was only tried on agricultural research papers and reports, and " + about
            + ". It may keep bad questions here or reject good ones, and the evaluation rests on the kept ones.")


OF_HOSPITAL = reason("this experiment's collection is “contracts and policies of a hospital”")


@pytest.mark.parametrize("values", [None, {}, {"subject_asker": "a nurse", "subject_details": "a ward"}],
                         ids=["shipped files", "filled with the shipped values", "another asker and details"])
def test_the_shipped_collection_has_no_warning_and_reads_no_questions(cfg, tmp_path, monkeypatch, values):
    cfg.run_id = "exp-a"
    if values is not None:
        subject_prompts(cfg, tmp_path / "prompts", **{**subject.SHIPPED, **values})
    monkeypatch.setattr(questions, "question_files", lambda cfg: pytest.fail("the question files were read"))
    assert labelling.eval_warning(cfg) is None


def test_another_collection_is_warned_of_until_every_question_of_the_sample_is_labelled(hospital):
    cfg = hospital
    first, second, third = map(labelling.key_of, made(cfg, 3))
    path = labelling.labels_path(cfg)

    def counted(text):
        warning = labelling.eval_warning(cfg)
        assert warning.to_label
        assert as_read(warning.text) == f"{OF_HOSPITAL}\n\nLabel the sample before you evaluate: {text} labelled."

    counted("0 of 3 questions")
    labelling.save(path, first, labelling.GOOD, "")
    labelling.save(path, second, labelling.BAD, "")
    counted("2 of 3 questions")
    labelling.save(path, third, labelling.BAD, "")
    assert labelling.eval_warning(cfg) is None


def test_a_sample_of_one_question(hospital):
    made(hospital, 1)
    assert labelling.eval_warning(hospital).text.endswith("0 of 1 question labelled.")


def test_without_a_sample_the_warning_says_who_writes_it(hospital):
    made(hospital)
    labelling.sample_path(hospital).unlink()
    warning = labelling.eval_warning(hospital)
    assert not warning.to_label and as_read(warning.text).startswith(OF_HOSPITAL + "\n\nNo sample to label: ")
    assert warning.text.endswith("Run `filter-qa` on the Run screen.")


@pytest.mark.parametrize("damage", [
    lambda cfg: write_sample(cfg, [pair(make_doc(), 7)]),
    lambda cfg: labelling.sample_path(cfg).write_bytes(b"\xff\xfe\x00"),
    lambda cfg: filtering.filter_paths(cfg)["rejected"].unlink(),
], ids=["all made again", "unreadable sample", "missing question file"])
def test_the_warning_gives_the_samples_own_line_when_nothing_can_be_labelled(hospital, damage):
    made(hospital)
    damage(hospital)
    warning = labelling.eval_warning(hospital)
    problem = sample_of(hospital).problem
    assert problem and not warning.to_label and warning.text.endswith("\n\n" + problem)
    assert as_read(warning.text).startswith(OF_HOSPITAL)


def test_a_labels_file_that_cant_be_trusted_is_named_and_left_as_it_is(hospital):
    made(hospital)
    path = labelling.labels_path(hospital)
    path.write_text("id,label\n1,2\n", encoding="utf-8")
    warning = labelling.eval_warning(hospital)
    assert not warning.to_label and path.read_text(encoding="utf-8") == "id,label\n1,2\n"
    said = as_read(warning.text).split("\n\n")[1]
    assert "qa_labels.csv doesn't have the columns" in said
    assert said.endswith("The file is left as it is, and nothing can be labelled until it is fixed.")


def test_the_warning_is_the_same_for_kept_and_rejected_questions(hospital):
    doc = make_doc()
    records = [pair(doc, 1), pair(doc, 2)]
    write_sample(hospital, records)
    write_workspace(hospital, [doc], kept=records)
    of_kept = labelling.eval_warning(hospital)
    questions._load.cache_clear()           # two writes within one tick of the clock can't be told apart
    write_workspace(hospital, [doc], rejects=[rejected(doc, 1), rejected(doc, 2)])
    assert labelling.eval_warning(hospital) == of_kept


@pytest.mark.parametrize("edit", [lambda text: "## system\nMy own.\n",
                                  lambda text: text.replace("a hospital administrator", "a nurse")],
                         ids=["no header", "headers that disagree"])
def test_prompts_that_dont_say_the_subject_are_warned_of(hospital, edit):
    path = hospital.prompts.qa_critic
    path.write_text(edit(path.read_text(encoding="utf-8")), encoding="utf-8")
    made(hospital)
    warning = labelling.eval_warning(hospital)
    said = reason("this experiment's prompts don't say what its documents are about")
    assert warning.to_label and as_read(warning.text).startswith(said + "\n\n")


def test_the_warning_names_a_prompt_file_that_cant_be_read(hospital, tmp_path):
    hospital.prompts.qa_critic = tmp_path / "a_*gone*.md"
    warning = labelling.eval_warning(hospital)
    said = as_read(warning.text)
    assert said.startswith("The critic's minimum score was only tried on agricultural research papers and reports, and "
                           "it can't be told what this experiment's collection is: ")
    assert "a_*gone*.md can't be read (FileNotFoundError). It may keep bad" in said and "*gone*" not in warning.text


def test_a_collection_with_markdown_characters_is_shown_as_written(cfg, tmp_path):
    cfg.run_id = "exp-a"
    collection = "*deeds* of [land](x) :smile: for $5 -> `lots` at www.example.org"
    subject_prompts(cfg, tmp_path / "prompts", subject_collection=collection)
    text = labelling.eval_warning(cfg).text
    assert f"“{questions.plain(collection)}”" in text and f"“{collection}”" in as_read(text)


def test_labels_in_another_experiments_folder_dont_count(hospital):
    cfg = hospital
    records = made(cfg)
    cfg.run_id = "exp-b"
    write_sample(cfg, records)
    label_all(cfg, {record.id: labelling.GOOD for record in records})
    assert labelling.eval_warning(cfg) is None
    cfg.run_id = "exp-a"                                    # the same questions, its own sample
    assert labelling.eval_warning(cfg).text.endswith("0 of 2 questions labelled.")


def test_the_warning_creates_nothing(hospital, tmp_path):
    before = snapshot(tmp_path)
    assert labelling.eval_warning(hospital) and snapshot(tmp_path) == before
    assert not hospital.paths.runs_dir.exists() and not hospital.paths.data_dir.exists()
    made(hospital)
    before = snapshot(tmp_path)
    assert labelling.eval_warning(hospital).to_label and snapshot(tmp_path) == before
