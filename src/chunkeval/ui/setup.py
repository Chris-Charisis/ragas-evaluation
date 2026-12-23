"""What the Setup screen does, without Streamlit: what the form's fields hold for an experiment, what the changed
fields make of its settings, whether those pass, whether the new experiment needs a data folder of its own, and the
config file that is saved for it. `setup_page.py` only draws.

How the file is made. Everything works on the plain dicts of the configs (`config.read_config`: the `extends` chain
applied, paths as written). The new settings are those of the experiment the form starts from, with only the fields
whose value the user changed set in them, so an untouched setting, one the form doesn't show included, stays as it
is. The file holds their difference to `configs/default.yaml` (`overlay`, the inverse of `config.merge_config`) and
`extends: default.yaml`. It is only ever a new file: no config is edited or overwritten.

The subject. Three fields say what the documents are about (`subject.py`). While they are as the source's prompts have
them, the new experiment keeps the source's prompt files and query prompts. A changed one gives it prompt files of its
own, `prompts/<name>/`, made from the templates. An embedder that takes an instruction is told only what the collection
is, so only a changed collection gives it a new query prompt.

The data folder. A new experiment whose changes decide what is in the data folder (`building_changes`) gets
`data/<name>`, so it never replaces what another experiment built; otherwise it keeps the folder of the experiment it
starts from, unless the user asks for one of its own.

Reads:  configs/*.yaml, the folders of the documents (their PDFs are counted), the source's prompt files and the
        templates (ui/subject.py)
Writes: configs/<name>.yaml (`save`), never over an existing file; for a changed subject prompts/<name>/, a folder
        that wasn't there; and, when asked to copy into it, the new experiment's data folder (ui/reuse.py)
Used by: ui/setup_page.py
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import re
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, get_args

import yaml
from pydantic import ValidationError

from chunkeval.core import config
from chunkeval.core.schema import REPO_ROOT, Config, QuestionType
from chunkeval.corpus import parsing
from chunkeval.ui import runner, subject

if TYPE_CHECKING:
    from chunkeval.ui.reuse import Copied            # reuse imports this module

BASE_NAME = "default.yaml"                  # every saved file extends it
STAND_IN = "new_experiment"                 # the name the settings are checked with while there is no usable one
NAME_PLACEHOLDER = "<name>"

METHODS = ("character", "sentence", "recursive")
# As `results.setup_name` words them (tests keep the two the same). Not imported from there: it loads the analysis
# modules (weaviate, matplotlib, scipy), over a second the first time.
METHOD_NAMES = {"character": "Fixed-size", "sentence": "Sentence", "recursive": "Section"}
OVERLAPS = (False, True)
OVERLAP_NAMES = {False: "Without overlap", True: "With overlap"}
QUESTION_TYPES = get_args(QuestionType)
K_CHOICES = (1, 3, 5, 10, 20)               # offered next to the source's k values; another number can be typed
MODES = {"dense": "Dense", "hybrid": "Hybrid"}
LOCAL_ROLES = {"qa_generator": "Question generator", "qa_critic": "Critic", "rag_generator": "Answer generator"}
NOT_SENT = "not sent"                       # reasoning_effort left out of the request
EFFORTS = (NOT_SENT, "none", "low", "medium", "high")
PROVIDERS = {"openai": "OpenAI (paid)", "ollama": "Ollama (local)"}
DOCUMENTS_NAME = re.compile(r"[A-Za-z][A-Za-z0-9_]*")       # a collection's name: in file and Weaviate names

# The settings that build nothing in the data folder. Listed like `config.UNGUARDED`: what is not here counts, so a new
# setting counts by default.
NOT_BUILDING = ("run_id", "paths.data_dir", "paths.runs_dir", "paths.llm_cache_dir", "retrieval", "ragas", "analysis",
                "ollama", "llm.rag_generator", "llm.judge", "prompts.rag_answer")

# The fields that are one setting each: field -> (its key in a config, its label).
FIELDS: dict[str, tuple[str, str]] = {
    "methods": ("chunking.methods", "Chunking methods"),
    "overlap": ("chunking.overlap", "Overlap"),
    "target_tokens": ("chunking.target_tokens", "Target tokens"),
    "max_tokens": ("chunking.max_tokens", "Maximum tokens"),
    "overlap_ratio": ("chunking.overlap_ratio", "Overlap ratio"),
    "min_section_tokens": ("chunking.min_section_tokens", "Minimum section tokens"),
    "baseline": ("analysis.baseline", "Setup everything is compared with"),
    "primary": ("embedding.primary", "Primary embedder"),
    "secondary": ("embedding.secondary", "Embedders to compare with"),
    **{f"{role}_{key}": (f"llm.{role}.{setting}", f"{name}: {key_name}")
       for role, name in LOCAL_ROLES.items()
       for key, setting, key_name in (("model", "model", "model"), ("temperature", "temperature", "temperature"),
                                      ("max_tokens", "max_tokens", "maximum tokens"),
                                      ("effort", "reasoning_effort", "reasoning effort"))},
    "judge_provider": ("llm.judge.provider", "Judge: where it runs"),
    "judge_model": ("llm.judge.model", "Judge: model"),
    "judge_temperature": ("llm.judge.temperature", "Judge: temperature"),
    "judge_effort": ("llm.judge.reasoning_effort", "Judge: reasoning effort"),
    "docs_per_corpus": ("qa.docs_per_corpus", "Documents per collection"),
    "max_questions_per_doc": ("qa.max_questions_per_doc", "Questions per document"),
    "unit_min_tokens": ("qa.unit_min_tokens", "Passage minimum tokens"),
    "unit_max_tokens": ("qa.unit_max_tokens", "Passage maximum tokens"),
    "two_span_ratio": ("qa.two_span_ratio", "Share of two-paragraph questions"),
    "question_types": ("qa.question_types", "Question types"),
    "critic_min_score": ("qa.critic_min_score", "Critic's minimum score"),
    "dedup_cosine_threshold": ("qa.dedup_cosine_threshold", "Duplicate threshold"),
    "mode": ("retrieval.mode", "Search"),
    "hybrid_alpha": ("retrieval.hybrid_alpha", "Alpha"),
    "top_k": ("retrieval.top_k", "Top k"),
    "k_max": ("retrieval.k_max", "k max"),
    "k_values": ("retrieval.k_values", "k values reported"),
    "budget_tokens": ("retrieval.budget_tokens", "Token budget"),
    "sample_per_corpus": ("ragas.sample_per_corpus", "Judged questions per collection"),
    "max_cost_usd": ("ragas.max_cost_usd", "Cost cap (USD)"),
}
SUBJECT = "Subject"                         # what the form calls the prompts and query prompts its fields change
SUBJECT_MISSING = {"subject_collection": "say what the collection is", "subject_asker": "say who asks the questions",
                   "subject_details": "say what makes a question specific"}
SUBJECT_LABELS = {"subject_collection": "What the collection is", "subject_asker": "Who asks the questions",
                  "subject_details": "What makes a question specific"}
LABELS = {
    **dict(FIELDS.values()), "prompts": SUBJECT,
    "paths.corpora": "Documents", "parsing.body": "Documents (part kept)", "ragas.prices": "Judge price",
    "paths": "Paths", "parsing": "Parsing", "embedding": "Embedders", "chunking": "Chunking", "llm": "Models",
    "qa": "Questions", "retrieval": "Retrieval", "ragas": "Judge budget", "analysis": "Analysis",
}
MAY_BE_EMPTY = tuple(f"{role}_{key}" for role in LOCAL_ROLES for key in ("max_tokens", "effort")) + ("judge_effort",)


class SetupError(RuntimeError):
    """The form can't be drawn: a config it needs can't be loaded."""


class Refused(runner.ExperimentError):
    """A new experiment that isn't saved; `problems` says why, one sentence each."""

    def __init__(self, problems: list[str]) -> None:
        super().__init__("; ".join(problems))
        self.problems = problems


# --------------------------------------------------------------------------------------
# The experiment the form starts from
# --------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Source:
    path: Path
    name: str                   # the file as the page and the saved file's comment name it
    settings: dict[str, Any]    # the config as a plain dict, `extends` applied, without its nulls
    cfg: Config                 # the same, validated: defaults filled in, paths absolute
    base: dict[str, Any]        # configs/default.yaml as a plain dict
    digest: str                 # of `settings` and the subject: it changes when what the file says changes
    subject: subject.Found      # what its prompt files say the documents are about


def _without_nulls(value: Any) -> Any:
    """Mappings without their null entries: in a config a null and a missing key both mean the field's default."""
    if isinstance(value, dict):
        return {k: _without_nulls(v) for k, v in value.items() if v is not None}
    return value


def load_source(configs_dir: Path, path: Path) -> Source:
    """The experiment in `path`, to start the form from. Raises SetupError when `configs_dir/default.yaml` is missing
    or can't be loaded (every saved file extends it), or `path` can't be."""
    base_path = configs_dir / BASE_NAME
    if not base_path.is_file():
        raise SetupError(f"{config.shown_path(base_path)} is missing. A new experiment's file extends it, so none can "
                         "be made without it.")
    try:
        config.load_config(base_path)
        base = config.read_config(base_path.resolve())
    except Exception as e:
        raise SetupError(f"{config.shown_path(base_path)} can't be loaded: {type(e).__name__}: {e}") from e
    try:
        settings = _without_nulls(config.read_config(path.resolve()))
        cfg = config.load_config(path)
    except Exception as e:
        raise SetupError(f"{config.shown_path(path)} can't be loaded: {type(e).__name__}: {e}") from e
    found = subject.read(cfg.prompts)
    digest = hashlib.sha1(json.dumps([settings, found.values], sort_keys=True, default=str).encode("utf-8"))
    name = path.name if path.parent == configs_dir else config.shown_path(path)
    return Source(path, name, settings, cfg, base, digest.hexdigest()[:10], found)


# --------------------------------------------------------------------------------------
# What the fields hold
# --------------------------------------------------------------------------------------

def defaults(source: Source) -> dict[str, Any]:
    """Every field's value as the source has it: what the form starts with. The judge's price isn't one of them, it
    goes by the judge chosen (`price_of`). The subject's fields are empty when the source's prompts don't tell it."""
    dumped = source.cfg.model_dump(mode="json")
    values: dict[str, Any] = {}
    for field, (key, _) in FIELDS.items():
        value: Any = dumped
        for part in key.split("."):
            value = value[part]
        values[field] = NOT_SENT if field.endswith("effort") and value is None else value
    values.update(corpora=list(source.cfg.paths.corpora), add_name="", add_folder="", add_rule=None)
    values.update(source.subject.values or dict.fromkeys(subject.FIELDS, ""))
    return values


def price_of(source: Source, model: str) -> tuple[float | None, float | None]:
    """The source's ragas.prices of a judge model, (input, output), or (None, None)."""
    price = source.cfg.ragas.prices.get(model)
    return (price.input, price.output) if price else (None, None)


def baseline_options(methods: list[str], overlap: list[bool]) -> list[str]:
    """The setups analysis.baseline can name: the chosen methods × overlaps, as the config keys them."""
    return [f"{m}_{'overlap' if o else 'no_overlap'}" for m in METHODS if m in methods
            for o in OVERLAPS if o in overlap]


def keep_baseline(current: str | None, original: str, options: list[str]) -> str:
    """The chosen baseline while it is still an option, else the source's, else the first option."""
    for choice in (current, original):
        if choice in options:
            return choice
    return options[0] if options else original


def setup_label(setup: str) -> str:
    """section_no_overlap's key -> "Section, no overlap", as the Results screen words it."""
    method, _, overlap = setup.partition("_")
    return f"{METHOD_NAMES.get(method, method)}, {overlap.replace('_', ' ')}"


def keep_order(chosen: list, original: list, order: tuple = ()) -> list:
    """`chosen` as the config should list it: the source's list when it is the same set; else the source's order for
    what stays, then what is new, in `order`'s order (a value `order` lacks goes last, as chosen). Repeated values are
    left for the checks."""
    chosen = list(chosen)
    if any(chosen.count(value) > 1 for value in chosen):
        return chosen
    kept = [value for value in original if value in chosen]
    new = [value for value in chosen if value not in original]
    new.sort(key=lambda value: order.index(value) if value in order else len(order))
    return kept + new


def model_options(configs: list[Config], provider: str, current: str | None = None) -> list[str]:
    """The models the configs use for that provider, by name, and `current`."""
    found = {role.model for cfg in configs for role in (cfg.llm.qa_generator, cfg.llm.qa_critic,
                                                        cfg.llm.rag_generator, cfg.llm.judge)
             if role.provider == provider}
    if current:
        found.add(current)
    return sorted(found)


def body_rules(source: Source) -> dict[str, str]:
    """default.yaml's parsing.body rules a new collection can take: name -> what it keeps."""
    rules = {}
    for name, rule in ((source.base.get("parsing") or {}).get("body") or {}).items():
        rule = rule or {}
        cut = rule.get("start_titles") or rule.get("end_titles")
        dropped = rule.get("drop_titles") or rule.get("drop_title_prefixes")
        rules[name] = " and ".join(part for part, there in (("from the introduction to the references", cut),
                                                            ("without front and back matter", dropped)) if there
                                   ) or "everything"
    return rules


# --------------------------------------------------------------------------------------
# The documents
# --------------------------------------------------------------------------------------

def pdf_count(folder: Path) -> int | None:
    """How many PDFs `parse` would take from the folder (the files right in it that end in .pdf, as
    `parsing.parse_corpus` picks them), or None when there is no folder to read."""
    try:
        if not folder.is_dir():
            return None
        return sum(p.suffix.lower() == ".pdf" for p in folder.iterdir())
    except (OSError, ValueError):
        return None


def document_folder(text: str) -> Path:
    """The folder a user typed: relative to the repo, absolute, or with `~`."""
    path = Path(os.path.expanduser(text))
    path = path if path.is_absolute() else REPO_ROOT / path
    plain = Path(os.path.normpath(path))
    try:
        # normpath takes `..` out as text, which is another folder when the part before it is a link
        same = not path.exists() or (plain.exists() and os.path.samefile(plain, path))
        return plain if same else path.resolve()
    except (OSError, ValueError):
        return path


def _add_collection(source: Source, settings: dict, values: dict) -> list[str]:
    """Adds the new collection of documents to `settings`, when one was entered. Returns why it can't be."""
    name, typed = str(values["add_name"] or "").strip(), str(values["add_folder"] or "").strip()
    if not name and not typed:
        return []
    problems = []
    taken = {c.lower() for c in source.cfg.paths.corpora}
    if not DOCUMENTS_NAME.fullmatch(name):
        problems.append(f"New collection: the name {name!r} isn't allowed. It starts with a letter and holds only "
                        "letters, digits and _.")
    elif name.lower() in taken:
        problems.append(f"New collection: {source.name} has a collection called {name} already (capital letters "
                        "don't make another name).")
    folder, count = None, None
    if typed:
        folder = document_folder(typed)
        count = pdf_count(folder)
    if folder is None:
        problems.append("New collection: give the folder that holds its PDFs.")
    elif count is None:
        problems.append(f"New collection: there is no folder {config.shown_path(folder)} on this computer that can "
                        "be read.")
    elif count == 0:
        problems.append(f"New collection: {config.shown_path(folder)} holds no PDF.")
    rule = values["add_rule"]
    if rule is not None and rule not in body_rules(source):
        problems.append(f"New collection: {BASE_NAME} has no rule {rule!r}.")
    if problems:
        return problems
    settings["paths"].setdefault("corpora", {})[name] = config.shown_path(folder)
    if rule is not None:
        kept = copy.deepcopy(source.base["parsing"]["body"][rule]) or {}
        settings.setdefault("parsing", {}).setdefault("body", {})[name] = kept
    return []


# --------------------------------------------------------------------------------------
# The subject
# --------------------------------------------------------------------------------------

def _typed_subject(source: Source, values: dict[str, Any]) -> tuple[dict[str, str], dict[str, str]]:
    """The subject's fields as typed and as the source has them, both cleaned; a field left out is unchanged."""
    start = source.subject.values or dict.fromkeys(subject.FIELDS, "")
    return {field: subject.clean(values.get(field, start[field])) for field in subject.FIELDS}, start


def subject_changed(source: Source, values: dict[str, Any]) -> bool:
    """Whether a field of the subject differs from what the source's prompts say."""
    typed, start = _typed_subject(source, values)
    return typed != start


def changed_subject(source: Source, values: dict[str, Any]) -> tuple[dict[str, str] | None, list[str]]:
    """The subject to make new prompts for, and what is wrong with the fields. (None, []) while they are as the source
    has them; a changed subject needs all three."""
    typed, start = _typed_subject(source, values)
    if typed == start:
        return None, []
    problems = []
    for field, value in typed.items():
        if not value:
            problems.append(f"{SUBJECT}: {SUBJECT_MISSING[field]}.")
        elif len(value) > subject.MAX_CHARS:
            problems.append(f"{SUBJECT}: \"{SUBJECT_LABELS[field]}\" takes at most {subject.MAX_CHARS} characters.")
    return (None if problems else typed), problems


# --------------------------------------------------------------------------------------
# The new settings
# --------------------------------------------------------------------------------------

def _set(settings: dict, key: str, value: Any) -> None:
    """Sets "a.b.c" in nested dicts, or removes it when `value` is None."""
    *sections, last = key.split(".")
    node = settings
    for part in sections:
        node = node.setdefault(part, {})
    if value is None:
        node.pop(last, None)
    else:
        node[last] = value


def _numbers(field: str, value: Any) -> tuple[Any, str | None]:
    """A changed value that the schema wouldn't check as the form does: an emptied field, or a number that isn't
    finite. Returns the value and the problem."""
    label = FIELDS[field][1]
    if value is None and field not in MAY_BE_EMPTY:
        return value, f"{label}: enter a value."
    if isinstance(value, float) and not math.isfinite(value):
        return value, f"{label}: {value} isn't a number that can be used."
    return value, None


def _k_values(chosen: list) -> tuple[list, list[str]]:
    """The k values as numbers: the form's widget gives a typed one as text."""
    numbers, problems = [], []
    for value in chosen:
        if isinstance(value, str):
            text = value.strip()
            if not re.fullmatch(r"[0-9]+", text):
                problems.append(f"k values reported: {value!r} isn't a whole number.")
                continue
            value = int(text)
        numbers.append(value)
    return numbers, problems


def new_settings(source: Source, values: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """The source's settings with the changed fields set, and what is wrong with them that the schema doesn't say (or
    doesn't say readably). `values`: field -> value, as `defaults` names them; a field left out is unchanged. The
    judge's price (price_input, price_output) is the source's for the chosen judge when left out. A changed collection,
    with all three fields of the subject in order, sets the query prompts. The data folder, the run_id and the prompt
    files aren't set here (`plan`)."""
    start = defaults(source)
    values = {**start, **values}
    problems: list[str] = []
    settings = copy.deepcopy(source.settings)

    values["k_values"], wrong = _k_values(values["k_values"])
    problems += wrong
    for role in ("judge", *LOCAL_ROLES):
        values[f"{role}_model"] = str(values[f"{role}_model"] or "").strip()

    # The documents
    left_out = [c for c in start["corpora"] if c not in values["corpora"]]
    for name in left_out:
        settings["paths"]["corpora"].pop(name, None)
        (settings.get("parsing") or {}).get("body", {}).pop(name, None)
    problems += _add_collection(source, settings, values)
    if not settings["paths"].get("corpora"):
        problems.append("Documents: include at least one collection.")

    # Lists: the source's order while the set is the same
    for field, order in (("methods", METHODS), ("overlap", OVERLAPS), ("question_types", QUESTION_TYPES),
                         ("secondary", tuple(source.cfg.embedding.models)), ("k_values", ())):
        values[field] = keep_order(values[field], start[field], order)
    if values["k_values"] != start["k_values"]:
        values["k_values"] = sorted(values["k_values"])
    if values["baseline"] == start["baseline"]:         # left as it was, but it may not be a setup any more
        values["baseline"] = keep_baseline(None, start["baseline"],
                                           baseline_options(values["methods"], values["overlap"]))

    # One field, one setting
    for field, (key, label) in FIELDS.items():
        value = values[field]
        if value == start[field]:
            continue
        value = None if field.endswith("effort") and value == NOT_SENT else value
        value, problem = _numbers(field, value)
        if problem:
            problems.append(problem)
        _set(settings, key, value)
    if values["primary"] != start["primary"] or values["secondary"] != start["secondary"]:
        _set(settings, "retrieval.embedders", [values["primary"], *values["secondary"]])

    chosen, wrong = changed_subject(source, values)
    problems += wrong
    typed, known = _typed_subject(source, values)
    if chosen and typed["subject_collection"] != known["subject_collection"]:
        for model in settings["embedding"]["models"].values():
            if subject.takes_instruction(model["query_prompt"]):
                model["query_prompt"] = subject.query_prompt(chosen["subject_collection"])

    # Checks of the lists and of the fields that depend on each other
    for field in ("methods", "overlap", "question_types", "k_values"):
        if not values[field]:
            problems.append(f"{FIELDS[field][1]}: choose at least one.")
    for field in ("methods", "overlap", "question_types"):
        if any(values[field].count(v) > 1 for v in values[field]):
            problems.append(f"{FIELDS[field][1]}: a value is listed twice.")
    for low, high, text in (
            ("target_tokens", "max_tokens", "Chunking: the maximum ({high} tokens) is below the target ({low})."),
            ("unit_min_tokens", "unit_max_tokens", "Questions: the passage's maximum ({high} tokens) is below its "
                                                   "minimum ({low})."),
            ("top_k", "k_max", "Retrieval: top k ({low}) is above k max ({high})."),):
        a, b = values[low], values[high]
        if isinstance(a, (int, float)) and isinstance(b, (int, float)) and a > b:
            problems.append(text.format(low=a, high=b))
    if isinstance(values["k_max"], int):
        above = [k for k in values["k_values"] if isinstance(k, int) and k > values["k_max"]]
        if above:
            problems.append(f"Retrieval: the k values {', '.join(map(str, above))} are above k max "
                            f"({values['k_max']}).")

    # The models: only the judge may be paid, since only `eval` asks before it pays
    for role, name in LOCAL_ROLES.items():
        provider = getattr(source.cfg.llm, role).provider
        if provider != "ollama":
            problems.append(f"{name}: {source.name} runs it on {provider}, which may be paid. Only the judge may be "
                            "paid, so no experiment is made from this one here.")
    for role, name in (*LOCAL_ROLES.items(), ("judge", "Judge")):
        if not values[f"{role}_model"]:
            problems.append(f"{name}: choose or type a model.")

    # The judge's price
    model = values["judge_model"]
    if values["judge_provider"] == "openai" and model:
        recorded = price_of(source, model)
        given = (values.get("price_input", recorded[0]), values.get("price_output", recorded[1]))
        if any(p is None or not math.isfinite(p) for p in given):
            problems.append(f"Judge budget: give the price of {model} for 1 million input and output tokens, so that "
                            "`eval` can estimate and cap its cost.")
        elif any(p <= 0 for p in given):
            problems.append(f"Judge price: the price of {model} must be above 0, for input and output tokens. At 0 "
                            "`eval` would estimate $0 and the cost cap would never stop a paid run.")
        elif given != recorded:
            settings["ragas"].setdefault("prices", {})[model] = {"input": given[0], "output": given[1]}
    return settings, problems


def _label(key: str) -> str:
    """The label of a dotted key: the longest one of LABELS that it starts with, else the key."""
    parts = key.split(".")
    if parts[:2] == ["embedding", "models"] and parts[-1] == "query_prompt":
        return SUBJECT
    for end in range(len(parts), 0, -1):
        found = LABELS.get(".".join(parts[:end]))
        if found:
            return found
    return key


def check(settings: dict[str, Any]) -> tuple[Config | None, list[str]]:
    """The validated config, or None and the schema's findings as sentences (field and message)."""
    try:
        return Config.model_validate(copy.deepcopy(settings)), []
    except ValidationError as e:
        problems = []
        for error in e.errors():
            key = ".".join(str(part) for part in error["loc"])
            message = error["msg"].removeprefix("Value error, ")
            problems.append(f"{_label(key)}: {message}" if key else message)
        return None, problems


# --------------------------------------------------------------------------------------
# The data folder, and the file
# --------------------------------------------------------------------------------------

def _same_file_names(new: Config, source: Config) -> list[str]:
    """A problem when a new collection's PDFs have the file names of another collection's: `parse` refuses them
    (`parsing.doc_id_clashes`). A folder that isn't on this computer counts as empty, as it does there."""
    added = [name for name in new.paths.corpora if name not in source.paths.corpora]
    if not added:
        return []
    probe = new.model_copy(deep=True)
    probe.paths.data_dir = REPO_ROOT / "data" / NAME_PLACEHOLDER        # never there: the new folder starts empty
    try:
        clashes = parsing.doc_id_clashes(probe, added)
        if not clashes:
            return []
        files = sorted(pdf.name for name in added for pdf in probe.paths.corpora[name].iterdir()
                       if any(clash.startswith(f"{pdf} and ") for clash in clashes))
    except OSError as e:
        return [f"Documents: a collection's folder can't be read: {e}"]
    shown = ", ".join(files[:3]) + (", …" if len(files) > 3 else "")
    return [f"New collection: PDFs with the file names of PDFs in another included collection ({len(files)}: {shown}). "
            "`parse` refuses that, so rename them or leave one of the collections out."]


def building_changes(new: Config, source: Config) -> list[str]:
    """The keys of the changed settings that decide what is in the data folder. A collection of documents only left
    out builds nothing."""
    left_out = set(source.paths.corpora) - set(new.paths.corpora)

    def counts(key: tuple[str, ...]) -> bool:
        dotted = ".".join(key)
        if any(dotted == part or dotted.startswith(f"{part}.") for part in NOT_BUILDING):
            return False
        return not (key[:2] in (("paths", "corpora"), ("parsing", "body")) and len(key) > 2 and key[2] in left_out)

    diff = config.run_config_changes(new, source.model_dump(mode="json"), only=counts)
    return [line.split(": ", 1)[0] for line in diff.changed]


def setting_names(keys: list[str]) -> list[str]:
    """The keys as the form names them, each once; a collection of documents by its name."""
    names = []
    for key in keys:
        parts = key.split(".")
        collection = parts[:2] in (["paths", "corpora"], ["parsing", "body"]) and len(parts) > 2
        name = f"Documents ({parts[2]})" if collection else _label(key)
        if name not in names:
            names.append(name)
    return names


def overlay(base: dict, new: dict) -> dict:
    """What `config.merge_config(base, …)` needs to give `new`: the inverse of it, for a `new` without null entries
    (a null in a config file means "removed"). Mappings are compared key by key, a list or a value is replaced as a
    whole, a key of `base` that `new` lacks becomes None, and equal parts are left out."""
    found: dict = {key: None for key in base if key not in new}
    for key, value in new.items():
        if key in base and base[key] == value:
            continue
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            found[key] = overlay(base[key], value)
        else:
            found[key] = value
    return found


def file_text(source: Source, settings: dict[str, Any]) -> str:
    """The new config: a comment, `extends: default.yaml`, the run_id, then what differs from default.yaml."""
    rest = overlay(source.base, settings)
    rest.pop("run_id", None)
    name = " ".join(source.name.split())            # a comment is one line
    text = (f"# Made by the UI's Setup screen, starting from {name}.\n"
            f"extends: {BASE_NAME}\n"
            f"run_id: {json.dumps(settings['run_id'])}\n")
    return text + (yaml.safe_dump(rest, sort_keys=False, allow_unicode=True) if rest else "")


def _shown(flat: dict, key: tuple[str, ...]) -> str:
    text = config.shown_value(flat, key)
    if key in flat and isinstance(flat[key], list) and len(text) > 60:
        return f"{len(flat[key])} entries"
    return text


def changed_settings(source: Source, settings: dict[str, Any]) -> list[tuple[str, str, str]]:
    """(setting, now, new) for every setting that differs from the source's, the run_id aside."""
    old, new = config.flatten(source.settings), config.flatten(settings)
    return [(".".join(key), _shown(old, key), _shown(new, key)) for key in sorted(old.keys() | new.keys())
            if key != ("run_id",) and (key not in old or key not in new or old[key] != new[key])]


@dataclass(frozen=True)
class Plan:
    """What saving the form would give."""
    settings: dict[str, Any]            # the new experiment's settings
    cfg: Config | None                  # validated; None when they don't pass
    problems: list[str]                 # why they can't be saved (the name aside); empty when they can
    builds: list[str] | None            # changed settings that force a data folder of its own; None: not known yet
    own_data: bool                      # the data folder is data/<name>
    changes: list[tuple[str, str, str]]
    text: str                           # the file, with <name> while there is no usable name
    prompts: dict[str, str] | None      # the texts of its own prompt files (`subject.prompt_files`); None: the source's


def plan(source: Source, values: dict[str, Any], name: str = "", own_data: bool = False,
         prompts_root: Path | None = None) -> Plan:
    """What the form's `values` make, under `name`; `own_data`: the user asked for a data folder of its own.
    `prompts_root`: where the folder of its own prompt files goes (tests; None: the repo's prompts/). Reads only."""
    settings, problems = new_settings(source, values)
    usable = runner.name_allowed(name)
    run_id = name if usable else STAND_IN
    settings["run_id"] = run_id

    prompts, files = None, {}           # the new experiment's own prompt files: their texts and where they go
    chosen, _ = changed_subject(source, values)
    if chosen:
        try:
            prompts = subject.prompt_files(chosen)
        except subject.SubjectError as e:
            problems.append(str(e))
        else:
            folder = (prompts_root or subject.PROMPTS_DIR) / (name if usable else NAME_PLACEHOLDER)
            files = {key: folder / f"{key}.md" for key in prompts}

    def checked() -> tuple[Config | None, list[str]]:
        """`check`, with the source's prompt files, since a config's must exist; the new ones are put in after."""
        found, wrong = check(settings)
        if found is not None:
            for key, path in files.items():
                setattr(found.prompts, key, path)
        return found, wrong

    cfg, builds = None, None
    if not problems:
        cfg, problems = checked()
    if cfg is not None:
        builds = building_changes(cfg, source.cfg)
    own = bool(builds) or own_data
    if own:
        settings["paths"]["data_dir"] = f"data/{run_id}"
        # Either would replace the source's vectors or collections from the new folder.
        (settings.get("embedding") or {}).pop("cache_dir", None)
        (settings.get("weaviate") or {}).pop("namespace", None)
        if cfg is not None:
            cfg, problems = checked()
    if cfg is not None:
        problems = _same_file_names(cfg, source.cfg)
    for key, path in files.items():
        settings["prompts"][key] = config.shown_path(path)

    shown = copy.deepcopy(settings)
    if not usable:
        shown["run_id"] = NAME_PLACEHOLDER
        if own:
            shown["paths"]["data_dir"] = f"data/{NAME_PLACEHOLDER}"
    return Plan(settings, cfg, problems, builds, own, changed_settings(source, shown), file_text(source, shown),
                prompts)


def name_problem(configs_dir: Path, source: Source, name: str, own_data: bool, data_root: Path | None = None,
                 cfg: Config | None = None, extra: Path | None = None, prompts_root: Path | None = None,
                 new_prompts: bool = False) -> str | None:
    """Why `name` can't be the new experiment's, or None (`runner.check_new_name`). `cfg`: the new experiment's
    config, when the settings pass (`Plan.cfg`). `extra`: the `--config` of `chunkeval ui`. `new_prompts`: it gets
    prompt files of its own (`Plan.prompts`), so nothing may be where their folder goes, under `prompts_root`."""
    if not name:
        return "Name: give the new experiment a name."
    try:
        runner.check_new_name(configs_dir, cfg or source.cfg, name, own_data, data_root, source.path, extra)
    except (runner.ExperimentError, OSError) as e:          # OSError: such as a name too long for a file
        return f"Name: {e}"
    folder = (prompts_root or subject.PROMPTS_DIR) / name
    if new_prompts and os.path.lexists(folder):
        return f"Name: {config.shown_path(folder)} exists already, and the new experiment's prompts would go there"
    return None


def _write_prompts(folder: Path, texts: dict[str, str]) -> None:
    """Make `folder`, never over an existing one, with the experiment's prompt files. All of them, or no folder."""
    shown = config.shown_path(folder)
    nothing = f"the prompt files couldn't be written to {shown}, so nothing was saved"
    try:
        folder.parent.mkdir(parents=True, exist_ok=True)
    except OSError as e:
        raise runner.ExperimentError(f"{nothing}: {e}") from e
    try:
        folder.mkdir()
    except FileExistsError:
        raise runner.ExperimentError(f"{shown} exists already") from None
    except OSError as e:
        raise runner.ExperimentError(f"{nothing}: {e}") from e
    try:                                            # from here on the folder is one this call made
        for key, text in texts.items():
            (folder / f"{key}.md").write_bytes(text.encode("utf-8"))
    except BaseException as e:
        shutil.rmtree(folder, ignore_errors=True)
        if isinstance(e, OSError):
            raise runner.ExperimentError(f"{nothing}: {e}") from e
        raise


def save(configs_dir: Path, source: Source, values: dict[str, Any], name: str, own_data: bool = False,
         data_root: Path | None = None, extra: Path | None = None,
         on_copy: Callable[[Copied], None] | None = None, prompts_root: Path | None = None) -> Path:
    """Write `configs_dir/<name>.yaml` from the form and return it. Raises Refused when the settings or the name don't
    pass, and runner.ExperimentError when a file can't be made; nothing is written then. Never over an existing
    file.

    For a changed subject, `<prompts_root>/<name>/` is made first, since the config and the copy read the prompts; when
    anything after that fails, it is removed again.

    `on_copy`: when the new experiment gets a data folder of its own, copy into it what is still valid in the source's
    (`reuse`), and call `on_copy` with what was copied once the experiment is saved."""
    planned = plan(source, values, name, own_data, prompts_root)
    wrong_name = name_problem(configs_dir, source, name, planned.own_data, data_root, planned.cfg, extra, prompts_root,
                              planned.prompts is not None)
    problems = [*planned.problems, *([wrong_name] if wrong_name else [])]
    if problems:
        raise Refused(problems)
    target = configs_dir / f"{name}.yaml"
    folder = None
    if planned.prompts is not None:
        folder = (prompts_root or subject.PROMPTS_DIR) / name
        _write_prompts(folder, planned.prompts)
    try:
        if not (planned.own_data and on_copy):
            return runner.write_experiment(target, planned.text)

        from chunkeval.ui import reuse

        copied = reuse.save_with_copy(target, planned.text, name, planned.cfg, source.cfg, data_root)
    except BaseException:
        if folder is not None:
            shutil.rmtree(folder, ignore_errors=True)
        raise
    on_copy(copied)
    return target
