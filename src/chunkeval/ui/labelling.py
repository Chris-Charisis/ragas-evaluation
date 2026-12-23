"""Hand labelling of the sample `filter-qa` draws, without Streamlit: read the sample, match it with the question files,
read and save the labels, and work out how often the critic and the checks agree with them (docs/ui.md, plan item 4.2).
Also the warning the Run screen shows before `eval` until the sample of a new subject is labelled (plan item 4.3).
`questions_page.py` and `run_page.py` only draw.

The sample is runs/<run_id>/filter_qa_labelling.csv, which nothing here changes. The labels go into qa_labels.csv next
to it, for every run: also for a read-only one (`runner.READ_ONLY_RUNS`), where it is the one file the UI writes under
the run's folder (decided by the user, 2026-12-23).

A label counts only for a question with the same corpus, id, question text and answer text (`key_of`): ids are used
again when `gen-qa` makes the questions again.

The labels are hand work, so nothing here drops one. A save reads the file again and changes only its own row, under a
lock (two browser tabs are two threads of one process), and writes a temp file that then replaces the old one. A labels
file that can't be trusted (`LabelsError`) is never written.

The next question's buttons stand where the last one's did, so a slow double click on "Good" would label a question
nobody has read: `double_click` tells such a click, and the page saves nothing for it.

Reading creates no file and no folder. A `problem` or a line returned here is Markdown, ready to show, with what comes
from an error escaped; a `LabelsError`'s text is plain.

Reads:  runs/<run_id>/filter_qa_labelling.csv and qa_labels.csv; the question files through `questions`; the config's
        prompt files through `subject`
Writes: runs/<run_id>/qa_labels.csv
Used by: ui/questions_page.py, ui/run_page.py
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from chunkeval.core import config
from chunkeval.core.schema import Config
from chunkeval.ui import questions, runner, subject

if TYPE_CHECKING:
    from chunkeval.qa.generation import QAPair

SAMPLE_FILE, LABELS_FILE = "filter_qa_labelling.csv", "qa_labels.csv"
LABEL_COLUMNS = ("id", "corpus", "question", "answer", "label", "notes")
GOOD, BAD = 1, 0                                    # the `label` column, as docs/qa.md defines it
SAID = {GOOD: "good", BAD: "bad"}
_LOCK = threading.Lock()                            # around read, change, write of a labels file
DOUBLE_CLICK_SECONDS = 1.0      # a click on another question this soon after a save isn't a decision on that question
clock = time.monotonic          # seconds, never set back; a name of its own, so that tests can replace it

Key = tuple[str, str, str, str]                     # (corpus, id, question, answer)

# What the filter did with a question -> (the table's row, the label that agrees with it, the critic's verdict).
# A removed duplicate had passed the critic. The critic never saw what the checks rejected, and gave no verdict where
# its answer couldn't be used. The last one is for a record that names no stage `filter-qa` writes.
OUTCOMES: dict[str, tuple[str, int, int | None]] = {
    "kept": ("Kept", GOOD, GOOD),
    "critic": ("Rejected by the critic", BAD, BAD),
    "checks": ("Rejected by the checks", BAD, None),
    "bad_output": ("The critic's answer couldn't be used", BAD, None),
    "duplicate": ("Removed as a duplicate", GOOD, GOOD),
    "unknown": ("Rejected, at no known stage", BAD, None),
}


def sample_path(cfg: Config) -> Path:
    return cfg.paths.runs_dir / cfg.run_id / SAMPLE_FILE       # never store.run_dir: it creates the folder


def labels_path(cfg: Config) -> Path:
    return cfg.paths.runs_dir / cfg.run_id / LABELS_FILE


def key_of(pair: QAPair) -> Key:
    return str(pair.corpus), str(pair.id), str(pair.question), str(pair.answer)


def _short(value: object) -> str:
    return hashlib.sha256(json.dumps(value).encode("ascii")).hexdigest()[:16]


def token(key: Key) -> str:
    """A short name of a question, for widget keys: another question, another widget."""
    return _short(key)


def double_click(last: tuple[Path, Key, float] | None, path: Path, key: Key) -> bool:
    """Whether a label click on `key` is the second half of a double click. `last`: the labels file, the question and
    the `clock()` of the last save that worked. A click on that same question again is never one."""
    if last is None:
        return False
    saved_path, saved_key, when = last
    return (saved_path, saved_key) != (path, key) and clock() - when < DOUBLE_CLICK_SECONDS


# --------------------------------------------------------------------------------------
# The sample
# --------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Item:
    """A question of the sample as the question files hold it now. `side`: "kept" or "rejected"."""
    side: str
    pair: QAPair

    @property
    def key(self) -> Key:
        return key_of(self.pair)


@dataclass(frozen=True)
class Sample:
    """The questions to label, in the sample's order, or why there are none."""
    items: tuple[Item, ...] = ()
    unmatched: str | None = None            # a line on the rows that aren't offered
    problem: str | None = None              # why nothing can be labelled

    @property
    def token(self) -> str:
        """A short name of these questions in this order: what the page keeps of a place in them goes under it."""
        return _short([item.key for item in self.items])

    def labelled(self, labels: dict[Key, Label]) -> int:
        """How many of the questions have a label. All of them: the sample is labelled."""
        return sum(item.key in labels for item in self.items)


def _sample_keys(path: Path) -> list[Key]:
    with open(path, encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f, strict=True)
        missing = [name for name in ("id", "corpus", "question", "answer") if name not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(f"no column {', '.join(missing)}")
        keys = []
        for row in reader:
            key = row["corpus"], row["id"], row["question"], row["answer"]
            if None in key:
                raise ValueError(f"line {reader.line_num} has too few fields")
            keys.append(key)
    return list(dict.fromkeys(keys))


def read_sample(cfg: Config, files: dict[str, questions.QuestionFile]) -> Sample:
    """`files`: `questions.question_files`. Every row that both the sample and a question file hold, whatever corpora
    the config lists now."""
    path = sample_path(cfg)
    shown = f"`{config.shown_path(path)}`"
    allowed = questions.no_filter_qa(cfg) is None       # whether a line may say to run `filter-qa`
    # For a line that says the sample isn't there: what to do, or why the Run screen can't. Nothing for a read-only run,
    # whose sentence in `no_filter_qa` says that its questions aren't on this computer, which may be untrue here.
    advice = "" if cfg.run_id in runner.READ_ONLY_RUNS \
        else " " + (questions.no_filter_qa(cfg) or "Run `filter-qa` on the Run screen.")
    try:
        keys = _sample_keys(path)
    except FileNotFoundError:
        return Sample(problem=f"No sample to label: `filter-qa` writes it, and {shown} is missing.{advice}")
    except Exception as e:                              # a file changed by hand costs this view, never the page
        return Sample(problem="The sample can't be read: "
                      + questions.plain(f"{config.shown_path(path)}: {type(e).__name__}: {e}"))
    if not keys:
        return Sample(problem=f"No sample to label: {shown} holds no question.")
    problems = [file.problem for file in files.values() if file.pairs is None]
    if problems:
        return Sample(problem="The sample can't be compared with the filter's decisions, so there is nothing to label: "
                      + questions.plain("; ".join(problems)))
    found: dict[Key, Item] = {}
    for side, file in files.items():
        for pair in file.pairs:
            found.setdefault(key_of(pair), Item(side, pair))
    items = tuple(found[key] for key in keys if key in found)
    gone = len(keys) - len(items)
    why = "deleted or made again since the sample was drawn"
    if not items:
        anew = f" To draw a new sample, delete {shown} and run `filter-qa` on the Run screen." if allowed else ""
        return Sample(problem=f"Nothing to label: none of the sample's questions is in the question files as the sample "
                              f"holds it. They were {why}.{anew}")
    if not gone:
        return Sample(items)
    verb, they = ("isn't", "it was") if gone == 1 else ("aren't", "they were")
    return Sample(items, unmatched=f"{gone:,} of the sample's {len(keys):,} questions {verb} offered: {they} {why}.")


def next_unlabelled(keys: list[Key], labels: dict[Key, Label], after: int) -> int | None:
    """The place of the first question without a label after `after` (-1: from the start), going round to the start;
    None when all have one."""
    for step in range(1, len(keys) + 1):
        at = (after + step) % len(keys)
        if keys[at] not in labels:
            return at
    return None


# --------------------------------------------------------------------------------------
# The labels
# --------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Label:
    label: int                  # GOOD or BAD
    notes: str


class LabelsError(Exception):
    """qa_labels.csv can't be read or isn't what this module writes: it is never overwritten."""


def untrusted_line(error: LabelsError) -> str:
    """The line for a labels file that can't be trusted."""
    return questions.plain(f"{error}. The file is left as it is, and nothing can be labelled until it is fixed.")


def _key_of_row(row: dict[str, str]) -> Key:
    return row["corpus"], row["id"], row["question"], row["answer"]


def _rows(path: Path) -> list[dict[str, str]]:
    """The rows of a labels file, none without one; LabelsError when it can't be trusted."""
    shown = config.shown_path(path)
    try:
        with open(path, encoding="utf-8-sig", newline="") as f:         # a spreadsheet may add a byte order mark
            read = list(csv.reader(f, strict=True))
    except FileNotFoundError:
        return []
    except (OSError, UnicodeError, csv.Error) as e:
        raise LabelsError(f"{shown} can't be read: {type(e).__name__}: {e}") from e
    if not read or sorted(read[0]) != sorted(LABEL_COLUMNS):
        raise LabelsError(f"{shown} doesn't have the columns {', '.join(LABEL_COLUMNS)}")
    rows = []
    for number, fields in enumerate(read[1:], start=2):
        if not fields:
            continue
        if len(fields) != len(LABEL_COLUMNS):
            raise LabelsError(f"row {number} of {shown} has {len(fields)} fields, not {len(LABEL_COLUMNS)}")
        row = dict(zip(read[0], fields))
        if row["label"] not in (str(GOOD), str(BAD)):
            raise LabelsError(f"row {number} of {shown} has the label {row['label']!r}, not {GOOD} or {BAD}")
        rows.append(row)
    return rows


def _labels(rows: list[dict[str, str]]) -> dict[Key, Label]:
    return {_key_of_row(row): Label(int(row["label"]), row["notes"]) for row in rows}


def read_labels(path: Path) -> dict[Key, Label]:
    """Every label in the file, also of questions outside the current sample."""
    return _labels(_rows(path))


def save(path: Path, key: Key, label: int, notes: str) -> dict[Key, Label]:
    """Replace or add the row of one question and return every label then in the file. Raises LabelsError for a file
    that can't be trusted, and OSError or ValueError when the new one can't be written; the old one stays then."""
    if len(notes) >= csv.field_size_limit():             # it would be written, and the file no longer read
        raise ValueError("the note is too long")
    corpus, id_, question, answer = key
    new = {"id": id_, "corpus": corpus, "question": question, "answer": answer, "label": str(label), "notes": notes}
    with _LOCK:
        rows = _rows(path)
        same = [at for at, row in enumerate(rows) if _key_of_row(row) == key]
        if same:
            rows[same[0]] = new
            rows = [row for at, row in enumerate(rows) if at not in same[1:]]
        else:
            rows.append(new)
        _write(path, rows)
    return _labels(rows)


def _write(path: Path, rows: list[dict[str, str]]) -> None:
    """`store.write_jsonl`'s way, for CSV: a temp file in the same folder, which then replaces the old one. The folder
    isn't made: it holds the sample."""
    tmp = tempfile.NamedTemporaryFile("w", dir=path.parent, suffix=".tmp", delete=False, encoding="utf-8", newline="")
    try:
        with tmp:
            writer = csv.DictWriter(tmp, fieldnames=LABEL_COLUMNS)
            writer.writeheader()
            writer.writerows(rows)
        os.replace(tmp.name, path)
    except BaseException:
        Path(tmp.name).unlink(missing_ok=True)
        raise


# --------------------------------------------------------------------------------------
# The agreement
# --------------------------------------------------------------------------------------

def outcome(item: Item) -> str:
    """What the filter did with the question: a key of OUTCOMES."""
    if item.side == "kept":
        return "kept"
    stage = questions.decision(item.pair).get("stage")
    if stage == "dedup":
        return "duplicate"
    if stage == "checks":
        return "checks"
    if stage == "critic":
        return "bad_output" if questions.reason_codes(item.pair) == ["critic_bad_output"] else "critic"
    return "unknown"


@dataclass(frozen=True)
class Agreement:
    agree: int                                          # of the questions the critic gave a verdict on
    verdicts: int
    rows: tuple[tuple[str, int, int], ...]              # (what the filter did, questions, labels that agree)
    disagreements: tuple[tuple[str, tuple[Item, ...]], ...]     # (title, questions), no empty group


def agreement(items: tuple[Item, ...], labels: dict[Key, Label]) -> Agreement:
    """For questions that all have a label."""
    counts = {name: [0, 0] for name in OUTCOMES}        # questions, agreeing
    agree = verdicts = 0
    passed: list[Item] = []                             # kept or a duplicate, labelled bad
    rejected: list[Item] = []                           # rejected, labelled good
    for item in items:
        name = outcome(item)
        _, expected, verdict = OUTCOMES[name]
        label = labels[item.key].label
        counts[name][0] += 1
        counts[name][1] += label == expected
        if verdict is not None:
            verdicts += 1
            agree += label == verdict
        if label != expected:
            (passed if expected == GOOD else rejected).append(item)
    first = "Kept, but labelled bad"
    if any(item.side == "rejected" for item in passed):
        first = "Kept or removed as a duplicate, but labelled bad"
    groups = ((first, tuple(passed)), ("Rejected, but labelled good", tuple(rejected)))
    return Agreement(agree, verdicts,
                     tuple((OUTCOMES[name][0], total, right) for name, (total, right) in counts.items() if total),
                     tuple((title, group) for title, group in groups if group))


def share(part: int, whole: int) -> str:
    """"21 of 25 (84%)"; `whole` is above 0."""
    return f"{part:,} of {whole:,} ({100 * part / whole:.0f}%)"


def critic_sentence(found: Agreement) -> str | None:
    """None when the critic gave no verdict on any of the questions."""
    if not found.verdicts:
        return None
    noun = "question" if found.verdicts == 1 else "questions"
    return (f"The critic agrees with your labels on {found.agree:,} of {found.verdicts:,} {noun} it gave a verdict on "
            f"({100 * found.agree / found.verdicts:.0f}%).")


# --------------------------------------------------------------------------------------
# The warning before `eval`
# --------------------------------------------------------------------------------------

@dataclass(frozen=True)
class EvalWarning:
    text: str                   # Markdown, ready to show
    to_label: bool              # there are questions to label


def _why_untried(found: subject.Found) -> str:
    """`found`: `subject.untried_collection`."""
    if found.unreadable:
        about = f"it can't be told what this experiment's collection is: {questions.plain(found.unreadable)}"
    elif found.values is None:
        about = "this experiment's prompts don't say what its documents are about"
    else:
        about = f"this experiment's collection is “{questions.plain(found.values['subject_collection'])}”"
    return (f"The critic's minimum score was only tried on {subject.SHIPPED['subject_collection']}, and {about}. It may "
            "keep bad questions here or reject good ones, and the evaluation rests on the kept ones.")


def eval_warning(cfg: Config) -> EvalWarning | None:
    """What the Run screen says before `eval`; None when the collection is the shipped one or every question of this
    experiment's sample has a label. The sample and the question files are read only for another subject, since the
    screen asks every few seconds. It says nothing of what the filter decided: labelling is blind."""
    found = subject.untried_collection(cfg.prompts)
    if found is None:
        return None
    sample = read_sample(cfg, questions.question_files(cfg))
    to_label = False
    if sample.problem:
        todo = sample.problem
    else:
        try:
            done, total = sample.labelled(read_labels(labels_path(cfg))), len(sample.items)
        except LabelsError as e:
            todo = untrusted_line(e)
        else:
            if done == total:
                return None
            noun = "question" if total == 1 else "questions"
            todo = f"Label the sample before you evaluate: {done:,} of {total:,} {noun} labelled."
            to_label = True
    return EvalWarning(f"{_why_untried(found)}\n\n{todo}", to_label)
