"""What the Questions screen reads and works out, without Streamlit: the kept and the rejected questions of an
experiment, why each was rejected in plain words, the critic's scores, the passage of a question with its evidence
marked, the filters, and text made safe for Markdown (docs/ui.md, plan item 4.1). `questions_page.py` only draws.

It only reads: nothing here writes a file, creates a folder, takes the lock or starts a stage. The one thing the screen
writes, the hand labels, is `labelling.py`'s.

The two question files and raw.jsonl are read with `generation.load_pairs` and kept by path, modification time and
size, so a rerun doesn't parse them again and a file a stage replaces or appends to is read again. What is kept is
shared between reruns: nothing here changes a pair.

The offsets of another text would mark the wrong words, so a passage is shown only when both hold: the document's text
has the hash `gen-qa` recorded (`generation.load_docs`' rule), and raw.jsonl still holds the question with the same
evidence and passage offsets. The second is needed because the hash is of the text raw.jsonl was made from, while the
screen shows what `filter-qa` wrote, which is older after `gen-qa --recreate`. Otherwise the question gets one line
that says why, and its evidence as recorded (`EvidenceSpan.quote`).

What draws a question (`Documents.excerpt`) knows nothing of the filter's decision, which `why_rejected` and
`critic_scores` give: hand labelling (`labelling.py`) shows the first without the second.

Imports: `chunkeval.qa.*` and `corpus.parsing` are imported inside the functions, so that starting the UI doesn't pay
for this screen.

Reads:  data/qa/filtered.jsonl, rejected.jsonl, raw.jsonl, filtered.provenance.json and raw.provenance.json,
        data/parsed/<corpus>/<doc_id>.json
Writes: nothing
Used by: ui/questions_page.py, ui/labelling.py
"""
from __future__ import annotations

import functools
import re
import string
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from chunkeval.core import config
from chunkeval.core.schema import Config
from chunkeval.ui import runner

if TYPE_CHECKING:
    from chunkeval.corpus.parsing import CanonicalDoc
    from chunkeval.qa.generation import QAPair

PER_PAGE = 10
# The screen's two sides -> their file in `filtering.filter_paths`.
SIDES = {"kept": "filtered", "rejected": "rejected"}

# How the critic's criteria (`filtering.CRITERIA`) are named.
CRITERION_NAMES = {name: name.replace("_", " ") for name in
                   ("groundedness", "answerability", "needs_both", "standalone", "specificity", "usefulness")}
# Reason code -> its short name, in the order the stage gives them: the checks, the critic, the de-duplication.
REASON_NAMES = {
    "source_reference": "Refers to its source",
    "pronoun_opening": "Opens with a pronoun",
    "figure_reference": "Refers to a figure, table or section number",
    "not_a_question": "Doesn't end with a question mark",
    "compound_question": "Two questions in one",
    "question_too_short": "Too short",
    "question_too_long": "Too long",
    "abstention": "The answer says it can't be answered",
    "number_not_in_evidence": "A number in the answer isn't in the evidence",
    **{f"critic_{criterion}": f"Low {name}" for criterion, name in CRITERION_NAMES.items()},
    "critic_bad_output": "The critic's answer couldn't be used",
    "duplicate_of": "Duplicate of a kept question",
}
# A rejected pair's meta["filter"]["stage"] -> what the reason filter calls it, in the order it lists them.
STAGE_NAMES = {"checks": "Checks", "critic": "Critic", "dedup": "Duplicates"}
# The critic's notes (`filtering.CALL_NOTES`) -> their names.
NOTE_NAMES = {"question_asks_for": "What the question asks for", "unresolved_references": "Unresolved references"}


# --------------------------------------------------------------------------------------
# Text in Markdown
# --------------------------------------------------------------------------------------

# A colon that starts `:smile:` or `:name[…]`, which no backslash stops.
_NAMED = re.compile(r":(?=[A-Za-z0-9_+\-]+[:\[{])")
# The page's Markdown also looks into the text it has read: " -- ", " -> " and ">=" become typographic signs, and a
# web or e-mail address becomes a link, whatever was escaped. A word joiner stops each: it can't be seen either, and
# unlike a zero-width space no line breaks at it.
_SIGNS = re.compile(r"<->|->|<-|--|>=|<=|~=")
_ADDRESS = re.compile(r"(?=://|@)|(?<=[Ww][Ww][Ww])(?=\.)")
_PUNCTUATION = re.compile(f"([{re.escape(string.punctuation)}])")


def _spaced(text: str) -> str:
    """U+FEFF, a space to the browser's Markdown but not to Python's `split` and `strip`, as a space of the same length:
    left at the edge of bold text it would show the asterisks."""
    return text.replace("\ufeff", " ")


def _escape(text: str) -> str:
    text = _NAMED.sub(":\u200b", text)
    text = _SIGNS.sub("\u2060\\g<0>", text)
    text = _ADDRESS.sub("\u2060", text)
    return _PUNCTUATION.sub(r"\\\1", text)


def plain(text: object) -> str:
    """Text from a document, the generator or the critic, as Markdown that shows it as it is, with nothing in it
    active: on one line, every punctuation mark escaped."""
    return _escape(" ".join(_spaced(str(text)).split()))


# --------------------------------------------------------------------------------------
# The question files
# --------------------------------------------------------------------------------------

@functools.lru_cache(maxsize=6)         # the two question files and raw.jsonl of two data folders
def _load(path: str, modified: int, size: int) -> tuple[QAPair, ...]:
    from chunkeval.qa.generation import load_pairs

    return tuple(load_pairs(Path(path)))


@dataclass(frozen=True)
class QuestionFile:
    """filtered.jsonl, rejected.jsonl or raw.jsonl: its pairs in file order, or why there are none."""
    path: Path
    pairs: tuple[QAPair, ...] | None = None             # None: missing, or it can't be read
    problem: str | None = None
    missing: bool = False


def _read(path: Path) -> QuestionFile:
    try:
        info = path.stat()                  # before the read: a file replaced meanwhile is read again next time
        return QuestionFile(path, _load(str(path), info.st_mtime_ns, info.st_size))
    except FileNotFoundError:
        return QuestionFile(path, problem=f"{config.shown_path(path)} is missing", missing=True)
    except Exception as e:                  # a half-written or changed file costs its side, never the page
        return QuestionFile(path, problem=f"{config.shown_path(path)} can't be read: {type(e).__name__}: {e}")


def question_files(cfg: Config) -> dict[str, QuestionFile]:
    """Side ("kept", "rejected") -> its file."""
    from chunkeval.qa.filtering import filter_paths

    paths = filter_paths(cfg)
    return {side: _read(paths[name]) for side, name in SIDES.items()}


def no_filter_qa(cfg: Config) -> str | None:
    """Why no line may send the user to run `filter-qa` on the Run screen, or None: the screen has no button for a
    read-only run, and locks the stage for an experiment that would write into the finished study's data."""
    if cfg.run_id in runner.READ_ONLY_RUNS:
        return f"The questions of `{cfg.run_id}` aren't on this computer."
    if reason := runner.locked_reason(cfg, "filter-qa"):     # None for a read-only run too
        return f"The Run screen can't run `filter-qa` for this experiment: {reason}."
    return None


def no_questions(cfg: Config, folder: Path) -> str:
    """The line for a data folder with neither file."""
    advice = no_filter_qa(cfg) or "Run `filter-qa` on the Run screen."
    return f"No filtered questions in `{config.shown_path(folder)}`. {advice}"


def in_corpora(pairs: tuple[QAPair, ...], corpora: list[str]) -> list[QAPair]:
    return [pair for pair in pairs if str(pair.corpus) in corpora]


def left_out(files: dict[str, QuestionFile], corpora: list[str]) -> str | None:
    """How many questions of which other corpora the files hold, per side that was read; None when they hold none."""
    counts: dict[str, Counter] = {}
    for side, file in files.items():
        for pair in file.pairs or ():
            if str(pair.corpus) not in corpora:
                counts.setdefault(str(pair.corpus), Counter())[side] += 1
    if not counts:
        return None
    parts = [f"{corpus} ({', '.join(f'{found[side]:,} {side}' for side in SIDES if side in found)})"
             for corpus, found in sorted(counts.items())]
    return f"Not shown, since this experiment leaves the corpus out: {', '.join(parts)}."


def recorded_minimums(cfg: Config) -> tuple[dict[str, int], str | None]:
    """corpus -> the critic_min_score that filtered it, as filtered.provenance.json records it (never the config's
    value, which may differ from what decided); empty without the file, and a line when it can't be read."""
    from chunkeval.qa.filtering import filter_paths, read_filter_provenance

    try:
        recorded = read_filter_provenance(cfg)
        found = {corpus: settings.get("critic_min_score") for corpus, settings in recorded.items()
                 if isinstance(settings, dict)}
    except Exception as e:
        path = config.shown_path(filter_paths(cfg)["provenance"])
        return {}, f"{path} can't be read, so no minimum score is shown: {type(e).__name__}: {e}"
    return {corpus: score for corpus, score in found.items() if type(score) is int}, None


# --------------------------------------------------------------------------------------
# The filter's decision
# --------------------------------------------------------------------------------------

def _mapping(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def decision(pair: QAPair) -> dict[str, Any]:
    """meta["filter"] of a pair; empty when the record has none."""
    return _mapping(_mapping(pair.meta).get("filter"))


def _reasons(pair: QAPair) -> list[tuple[str, str]]:
    """(code, detail) of each reason of a rejected pair."""
    reasons = decision(pair).get("reasons")
    reasons = [reasons] if isinstance(reasons, str) else reasons if isinstance(reasons, list) else []
    found = []
    for reason in reasons:
        code, _, detail = str(reason).partition(":")
        if code.strip():
            found.append((code.strip(), detail.strip()))
    return found


def reason_codes(pair: QAPair) -> list[str]:
    return list(dict.fromkeys(code for code, _ in _reasons(pair)))


def reason_options(pairs: list[QAPair]) -> dict[str, str]:
    """code -> "<stage>: <name> (<questions>)" of every reason among `pairs`, by stage, then in REASON_NAMES' order."""
    counts: Counter = Counter()
    stages: dict[str, str] = {}
    for pair in pairs:
        for code in reason_codes(pair):
            counts[code] += 1
            stages.setdefault(code, str(decision(pair).get("stage")))
    stage_order, code_order = list(STAGE_NAMES), list(REASON_NAMES)

    def position(code: str) -> tuple[int, int, str]:
        stage = stages[code]
        return (stage_order.index(stage) if stage in stage_order else len(stage_order),
                code_order.index(code) if code in code_order else len(code_order), code)

    return {code: (f"{STAGE_NAMES[stages[code]]}: " if stages[code] in STAGE_NAMES else "")
                  + f"{REASON_NAMES.get(code, code)} ({counts[code]:,})"
            for code in sorted(counts, key=position)}


def why_rejected(pair: QAPair, minimums: dict[str, int], kept: dict[str, QAPair]) -> list[str]:
    """One sentence per reason, not yet escaped. `minimums`: `recorded_minimums`; `kept`: the kept pairs by id, for
    the question a duplicate repeats."""
    lines = []
    for code, detail in _reasons(pair):
        name = REASON_NAMES.get(code, code)         # an unknown code as it is written
        criterion = code.removeprefix("critic_")
        if code == "duplicate_of":
            lines.append(_duplicate(pair, detail, kept))
        elif code.startswith("critic_") and criterion in CRITERION_NAMES:
            lines.append(_low_score(pair, criterion, detail, minimums))
        else:
            lines.append(f"{name}: {detail}" if detail else name)
    return lines or ["No reason is recorded."]


def _low_score(pair: QAPair, criterion: str, detail: str, minimums: dict[str, int]) -> str:
    entry = _mapping(_mapping(decision(pair).get("critic")).get(criterion))
    score = detail or entry.get("score")
    line = REASON_NAMES[f"critic_{criterion}"]
    if score is not None and score != "":
        line += f": {score} of 5"
        if str(pair.corpus) in minimums:
            line += f", minimum {minimums[str(pair.corpus)]}"
    reason = entry.get("reason")            # the real explanation
    return f"{line}. {reason}" if reason else line


def _duplicate(pair: QAPair, detail: str, kept: dict[str, QAPair]) -> str:
    """The kept question a duplicate repeats (its id when it isn't in the kept file) and the similarity. `detail`
    ("<id> (<cosine>)") says both when the record's own fields don't."""
    named, _, cosine = detail.rpartition(" (")
    if not named:
        named, cosine = detail, ""
    original = str(decision(pair).get("duplicate_of") or named)
    similarity = decision(pair).get("cosine", cosine.removesuffix(")"))
    line = REASON_NAMES["duplicate_of"]
    if original:
        line += f": “{kept[original].question}”" if original in kept else f": {original}"
    return line if similarity is None or similarity == "" else f"{line} (similarity {similarity})"


def critic_scores(pair: QAPair) -> list[tuple[str, str]]:
    """(name, what the critic gave) per criterion it scored, then its notes; empty when it didn't score the pair."""
    from chunkeval.qa.filtering import CALL_NOTES, CRITERIA

    critic = _mapping(decision(pair).get("critic"))
    found = []
    for criterion in CRITERIA:
        if criterion in critic:
            entry = _mapping(critic[criterion])
            score, reason = entry.get("score"), entry.get("reason")
            text = "no score" if score is None else f"{score} of 5"
            found.append((CRITERION_NAMES.get(criterion, criterion), f"{text}. {reason}" if reason else text))
    for note, _ in CALL_NOTES.values():
        if note in critic:
            value = critic[note]
            if isinstance(value, list):
                value = ", ".join(map(str, value)) or "none"
            found.append((NOTE_NAMES.get(note, note), str(value)))
    return found


# --------------------------------------------------------------------------------------
# The filters
# --------------------------------------------------------------------------------------

def question_types(cfg: Config, pairs: list[QAPair]) -> list[str]:
    """The question types among `pairs`: the config's first, in its order, then any other."""
    found = {str(pair.question_type) for pair in pairs}
    known = [kind for kind in cfg.qa.question_types if kind in found]
    return known + sorted(found - set(known))


def select(pairs: list[QAPair], question_type: str = "", reason: str = "", search: str = "") -> list[QAPair]:
    """The pairs that pass every filter that is set, in their order. `reason`: a code, which a pair with several
    reasons passes for each. `search`: every word must occur in the question, the answer, the document's id or the
    question's id, capitals aside."""
    words = search.casefold().split()

    def passes(pair: QAPair) -> bool:
        if question_type and str(pair.question_type) != question_type:
            return False
        if reason and reason not in reason_codes(pair):
            return False
        text = "\n".join(map(str, (pair.question, pair.answer, pair.doc_id, pair.id))).casefold()
        return all(word in text for word in words)

    return [pair for pair in pairs if passes(pair)]


def shown_text(page: int, total: int) -> str:
    """"Questions 11–20 of 345" for page 2 of 345."""
    first, last = (page - 1) * PER_PAGE + 1, min(page * PER_PAGE, total)
    return f"Question {first:,} of {total:,}" if first == last else f"Questions {first:,}–{last:,} of {total:,}"


# --------------------------------------------------------------------------------------
# The passage and its highlight
# --------------------------------------------------------------------------------------

Paragraph = tuple[tuple[str, bool], ...]        # pieces of one paragraph: (text, whether it is evidence)
_BLANK_LINE = re.compile(r"\n[ \t\r]*\n\s*")    # between two paragraphs
_SPACE = re.compile(r"\s+")


def merged(spans: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """The spans in order, overlapping and touching ones as one."""
    found: list[tuple[int, int]] = []
    for start, end in sorted(spans):
        if found and start <= found[-1][1]:
            found[-1] = (found[-1][0], max(end, found[-1][1]))
        else:
            found.append((start, end))
    return found


def _outside(spans: list[tuple[int, int]], passages: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """What of `spans` (merged) no passage holds."""
    found = []
    for start, end in spans:
        for first, last in merged(passages):
            if last <= start or first >= end:
                continue
            if first > start:
                found.append((start, first))
            start = last
        if start < end:
            found.append((start, end))
    return found


def marked(text: str, start: int, end: int, spans: list[tuple[int, int]]) -> tuple[Paragraph, ...]:
    """text[start:end] by paragraph, each cut into pieces that are inside `spans` (merged) or not. A marked piece never
    begins or ends with a space, which would stop its Markdown."""
    text = _spaced(text)
    breaks = [(m.start() + start, m.end() + start) for m in _BLANK_LINE.finditer(text[start:end])]
    paragraphs = zip([start, *(after for _, after in breaks)], [*(before for before, _ in breaks), end])
    found = []
    for first, last in paragraphs:
        pieces: list[tuple[str, bool]] = []
        at = first
        for low, high in spans:
            low, high = max(low, first), min(high, last)
            if low >= high:
                continue
            piece = text[low:high]
            inner = piece.strip()
            if not inner:
                continue
            low += len(piece) - len(piece.lstrip())
            pieces += [(text[at:low], False), (inner, True)]
            at = low + len(inner)
        pieces.append((text[at:last], False))
        pieces = [(_SPACE.sub(" ", piece), mark) for piece, mark in pieces if piece]
        if pieces:
            pieces[0] = (pieces[0][0].lstrip(), pieces[0][1])
            pieces[-1] = (pieces[-1][0].rstrip(), pieces[-1][1])
        pieces = [(piece, mark) for piece, mark in pieces if piece]
        if pieces:
            found.append(tuple(pieces))
    return tuple(found)


def highlighted(paragraphs: tuple[Paragraph, ...]) -> str:
    """Markdown of `marked`: the evidence on a yellow background and bold, since a colour must not be the only
    signal."""
    return "\n\n".join(
        "".join(f":yellow-background[**{_escape(piece)}**]" if mark else _escape(piece) for piece, mark in paragraph)
        for paragraph in paragraphs)


@dataclass(frozen=True)
class Passage:
    label: str                      # "Passage A" of a two-span pair, else ""
    section: str                    # its section path, for a two-span pair
    paragraphs: tuple[Paragraph, ...]


@dataclass(frozen=True)
class Excerpt:
    """What a question's card takes from its document: the title, and the passage with the evidence marked, or why it
    can't be shown and the evidence as recorded."""
    title: str
    passages: tuple[Passage, ...] = ()
    outside: tuple[Paragraph, ...] = ()         # evidence that no passage holds, marked
    problem: str | None = None
    quotes: tuple[str, ...] = ()


def section_text(path: Any) -> str:
    return " > ".join(map(str, path)) if isinstance(path, list) else ""


def _checked(spans: list, length: int) -> list[tuple[int, int]]:
    """The offsets as pairs within a text of `length`; ValueError otherwise."""
    for start, end in spans:
        if not (type(start) is int and type(end) is int and 0 <= start < end <= length):
            raise ValueError(f"{start}-{end} of {length}")
    return [(start, end) for start, end in spans]


def _as_generated(record: QAPair | None, pair: QAPair) -> bool:
    """Whether `record`, of raw.jsonl, is the question `pair` shows, with the same offsets."""
    return (record is not None and record.question == pair.question and record.evidence == pair.evidence
            and _mapping(record.meta).get("unit_spans") == _mapping(pair.meta).get("unit_spans"))


class Documents:
    """The parsed documents of one draw of the page, each read once, and what `gen-qa` recorded of their questions: the
    text hashes and raw.jsonl. Every draw makes its own, so a document parsed again is seen at once."""

    def __init__(self, cfg: Config) -> None:
        from chunkeval.qa.generation import qa_paths, read_provenance

        self.folder = cfg.paths.data_dir / "parsed"
        self.raw = qa_paths(cfg)["raw"]
        self.advise = no_filter_qa(cfg) is None             # whether a line may say to run `filter-qa`
        self._read: dict[tuple[str, str], tuple[CanonicalDoc | None, str | None]] = {}
        self.provenance = config.shown_path(qa_paths(cfg)["provenance"])
        self.hashes: dict[str, str] = {}
        self.problem = None                     # why no document can be checked
        try:
            if not qa_paths(cfg)["provenance"].exists():
                self.problem = f"{self.provenance} is missing"
            else:
                self.hashes = read_provenance(qa_paths(cfg)["provenance"])[1]
                if not isinstance(self.hashes, dict):
                    raise TypeError("docs is not a mapping")
        except Exception as e:
            self.problem = f"{self.provenance} can't be read ({type(e).__name__}: {e})"

    @functools.cached_property
    def _generated(self) -> tuple[dict[str, QAPair], str | None]:
        """raw.jsonl's pairs by id, or why it can't be read; looked up when the first passage needs it."""
        file = _read(self.raw)
        return {str(pair.id): pair for pair in file.pairs or ()}, file.problem

    def _document(self, corpus: str, doc_id: str) -> tuple[CanonicalDoc | None, str | None]:
        """(the document, None), or (None, why it can't be read)."""
        from chunkeval.corpus.parsing import load_doc

        if (corpus, doc_id) not in self._read:
            path = self.folder / corpus / f"{doc_id}.json"
            try:
                self._read[(corpus, doc_id)] = load_doc(path), None
            except FileNotFoundError:
                self._read[(corpus, doc_id)] = None, f"{config.shown_path(path)} is missing"
            except Exception as e:
                self._read[(corpus, doc_id)] = None, (f"{config.shown_path(path)} can't be read "
                                                      f"({type(e).__name__}: {e})")
        return self._read[(corpus, doc_id)]

    def excerpt(self, pair: QAPair, record_file: Path, passages: bool = True) -> Excerpt:
        """The title (the document's id when it can't be read) and, with `passages`, the passage of `pair`, a record
        of `record_file`."""
        from chunkeval.qa.generation import section_path_at, text_sha256

        corpus, doc_id = str(pair.corpus), str(pair.doc_id)
        doc, problem = self._document(corpus, doc_id)
        title = str(doc.title) if doc is not None else doc_id
        if not passages:
            return Excerpt(title)

        def without(why: str) -> Excerpt:
            return Excerpt(title, problem=f"No passage: {why}.", quotes=tuple(str(ev.quote) for ev in pair.evidence))

        if doc is None:
            return without(problem)
        document = config.shown_path(self.folder / corpus / f"{doc_id}.json")
        if self.problem:
            return without(f"{self.problem}, so the text of {document} can't be checked against the one this question "
                           f"was made from")
        recorded = self.hashes.get(f"{corpus}/{doc_id}")
        if recorded is None:
            return without(f"{self.provenance} records no text hash for {corpus}/{doc_id}, so {document} can't be "
                           f"checked against the text this question was made from")
        if recorded != text_sha256(doc):
            return without(f"{document} was parsed again since its questions were made, so their offsets point into "
                           f"another text")
        records, problem = self._generated
        if problem:
            return without(f"{problem}, so this question can't be checked against the ones gen-qa holds")
        if not _as_generated(records.get(str(pair.id)), pair):
            # Not before gen-qa has run to the end, which raw.jsonl doesn't tell: filter-qa takes the file as it is,
            # and would drop the questions of the documents not reached yet.
            advice = ". Once gen-qa has run to the end, run filter-qa on the Run screen to bring this screen up to date"
            if not self.advise:
                advice = ""
            return without(f"{config.shown_path(self.raw)} no longer holds this question as it is shown here: the "
                           f"questions were deleted or made again since they were filtered{advice}")
        units = _mapping(pair.meta).get("unit_spans")
        try:
            units = _checked(units, len(doc.text))
            if not units:
                raise ValueError("no spans")
            evidence = merged(_checked([(ev.start, ev.end) for ev in pair.evidence], len(doc.text)))
        except (TypeError, ValueError):
            return without(f"the offsets of this question in {config.shown_path(record_file)} are missing or outside "
                           f"the text of {document}")
        two = str(pair.kind) == "two_span"
        found = []
        for index, (start, end) in enumerate(units):
            section = ""
            if two:
                try:
                    section = section_text(section_path_at(doc, start))
                except Exception:           # a document without the block or its section: no path, the text still
                    pass
            found.append(Passage(f"Passage {string.ascii_uppercase[index % 26]}" if two else "", section,
                                 marked(doc.text, start, end, evidence)))
        outside = tuple(paragraph for start, end in _outside(evidence, units)
                        for paragraph in marked(doc.text, start, end, [(start, end)]))
        return Excerpt(title, tuple(found), outside)
