"""The subject of an experiment: what the collection of documents is, who asks the questions and what makes a question
specific. The question generator, the critic and the answer generator are told it in their prompts; an embedder that
takes an instruction is told only what the collection is, in its query prompt. Without Streamlit; `setup.py` decides
when new prompts and query prompts are made.

The prompts. `prompts/templates/` holds the three shipped prompts with the markers {{collection}}, {{asker}} and
{{details}} where the shipped ones speak of agriculture. Filling them gives an experiment prompt files of its own: a
short header that names the three values, then the template from its first section on. The header doesn't name the
experiment: the stages hash the whole file, so the same subject has to give the same bytes, for a later experiment to
reuse the questions.

Reading the subject back (`read`): the shipped files mean the shipped subject, files with that header the subject it
names, anything else no known subject. `untried_collection` is what the Run screen's warning before `eval` goes by.

Reads:  prompts/templates/*.md, prompts/*.md, the config's prompt files
Writes: nothing (`setup.save` writes the files)
Used by: ui/setup.py, ui/reuse.py, ui/setup_page.py, ui/labelling.py
"""
from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from chunkeval.core import config
from chunkeval.core.schema import REPO_ROOT, Prompts

PROMPTS_DIR = REPO_ROOT / "prompts"             # the shipped files, and where an experiment's own folder goes
TEMPLATES_DIR = PROMPTS_DIR / "templates"
NAMES = ("qa_generation", "qa_critic", "rag_answer")           # the keys of `prompts:`, and the file names
TITLES = {"qa_generation": "Q-A generation prompt", "qa_critic": "Q-A critic prompt", "rag_answer": "RAG answer prompt"}
MARKERS = {"subject_collection": "collection", "subject_asker": "asker", "subject_details": "details"}
FIELDS = tuple(MARKERS)                         # the Setup form's fields, as `setup.defaults` names them
MAX_CHARS = 300
# What the shipped prompts say.
SHIPPED = {"subject_collection": "agricultural research papers and reports",
           "subject_asker": "a researcher or practitioner in agriculture",
           "subject_details": "a crop or variety, a place, an organisation or programme, a method, a year or period"}

_MARKER = re.compile(r"\{\{([^{}\n]*)\}\}")
_SECTION = re.compile(r"^## ", re.MULTILINE)
_HEADER = re.compile("^The subject it was filled with:\n" + "\n".join(f"- {m}: (.+)" for m in MARKERS.values()) + "$",
                     re.MULTILINE)


class SubjectError(RuntimeError):
    """The new prompts can't be made from the templates; the text names the file."""


@dataclass(frozen=True)
class Found:
    """The subject of a config's prompt files."""
    values: dict[str, str] | None = None        # field -> value; None: no subject is known
    edited: bool = False                        # the files aren't what the templates give for `values`
    unreadable: str | None = None               # why a prompt file couldn't be read


def clean(text: object) -> str:
    """A value as it goes into a prompt and is compared: on one line, without trailing spaces and punctuation."""
    return " ".join(str(text or "").split()).rstrip(" .,;")


def query_prompt(collection: str) -> str:
    """The instruction for an embedder that takes one (Qwen's format)."""
    return (f"Instruct: Given a question about {collection}, retrieve the passages that contain the evidence "
            "answering the question\nQuery:")


def takes_instruction(prompt: str) -> bool:
    """Whether a model's query_prompt has the format `query_prompt` gives."""
    return prompt.startswith("Instruct: ") and prompt.endswith("\nQuery:")


def _fill(template: Path, values: Mapping[str, str]) -> str:
    """The template from its first section on, every marker replaced in one pass, so a value that holds a marker or a
    `$` stays as it is."""
    try:
        text = template.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as e:
        raise SubjectError(f"Subject: {config.shown_path(template)} can't be read ({type(e).__name__}).") from e
    first = _SECTION.search(text)
    if first is None:
        raise SubjectError(f"Subject: {config.shown_path(template)} has no `## <name>` section.")
    by_marker = {marker: values[field] for field, marker in MARKERS.items()}

    def value(found: re.Match) -> str:
        if found[1] not in by_marker:
            raise SubjectError(f"Subject: {config.shown_path(template)} has an unknown marker, {found[0]}.")
        return by_marker[found[1]]

    return _MARKER.sub(value, text[first.start():])


def prompt_files(values: Mapping[str, str]) -> dict[str, str]:
    """The texts of the three prompt files for a subject (cleaned values by field), by their key in `prompts:`."""
    subject = "".join(f"- {marker}: {values[field]}\n" for field, marker in MARKERS.items())
    return {name: (f"# {TITLES[name]}\n\n"
                   f"Made by the UI's Setup screen from prompts/templates/{name}.md. Everything above the first "
                   f"section line is notes and is never sent. The reasons for the rules are in prompts/{name}.md.\n\n"
                   f"The subject it was filled with:\n{subject}\n"
                   + _fill(TEMPLATES_DIR / f"{name}.md", values))
            for name in NAMES}


def _header_values(text: str) -> dict[str, str] | None:
    """The three values the header of a filled file names, or None."""
    first = _SECTION.search(text)
    found = _HEADER.search(text[:first.start()] if first else text)
    if found is None:
        return None
    values = {field: clean(value) for field, value in zip(FIELDS, found.groups())}
    return values if all(value and len(value) <= MAX_CHARS for value in values.values()) else None


def read(prompts: Prompts) -> Found:
    """The subject of a config's three prompt files. Never raises for a file that can't be read."""
    paths = {name: getattr(prompts, name) for name in NAMES}
    data: dict[str, bytes] = {}
    texts: dict[str, str] = {}
    for name, path in paths.items():
        try:
            data[name] = path.read_bytes()
            texts[name] = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as e:
            return Found(unreadable=f"{config.shown_path(path)} can't be read ({type(e).__name__})")
    try:
        if all(data[name] == (PROMPTS_DIR / f"{name}.md").read_bytes() for name in NAMES):
            return Found(dict(SHIPPED))
    except OSError:                             # no shipped file to compare with: the header decides
        pass
    headers = [_header_values(texts[name]) for name in NAMES]
    values = headers[0]
    if values is None or any(header != values for header in headers):
        return Found()
    try:
        made = prompt_files(values)
    except SubjectError:                        # can't be told; making new prompts says which template is wrong
        return Found(values)
    return Found(values, edited=any(data[name] != made[name].encode("utf-8") for name in NAMES))


def untried_collection(prompts: Prompts) -> Found | None:
    """None when the prompt files say that the collection is the shipped one, whoever asks and whatever makes a question
    specific: the critic's minimum score (`qa.critic_min_score`) was only tried on those documents. Else what `read`
    found: another collection, no known subject, or why a file can't be read. It goes by the prompts alone, so other
    documents under unchanged shipped prompts count as the shipped ones."""
    found = read(prompts)
    if found.values and found.values["subject_collection"] == SHIPPED["subject_collection"]:
        return None
    return found
