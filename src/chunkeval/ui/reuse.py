"""What a new experiment with a data folder of its own takes over from the folder of the experiment it is made from, so
that nobody parses, generates or asks the critic twice: the parsed documents, the generated and the kept questions, and
two caches (the critic's answers, the vectors of the duplicate check). Chunks, their vectors and the collections are
made again.

Validity is judged from the files in the source folder, not by comparing two configs: each part is copied only when its
own record says it is what the new config would make. What has no record is left out (the kept questions of the finished
study), and so is what can't be read; neither stops the save. The source is only ever read, and the copies are real
files, never links: the new folder's files are appended to.

All or nothing: the new folder is filled under a hidden name next to where it goes, renamed, and then the config is
written (`save_with_copy`); when anything fails, what this call made is removed. It is refused while a stage runs that
writes what is copied.

`preview` says what a save would copy, from the settings, the records, the titles file and the names of the files
alone, so it is cheap enough for every draw of the Setup screen. Prompt files the save has yet to write are given to it
as texts.

No Streamlit here, and `chunkeval.qa` is imported inside the functions that need it.

Reads:  the source's data folder (parsed/, qa/) and vector cache (dedup/), the PDFs, the prompts (the preview, for new
        ones, the templates in their place), the lock
Writes: <data root>/<name>/ (parsed/, qa/, embeddings/dedup/) and configs/<name>.yaml
Used by: ui/setup.py, ui/runner.py (`new_experiment`), ui/setup_page.py
"""
from __future__ import annotations

import hashlib
import json
import os
import secrets
import shutil
import zlib
from collections import Counter
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path
from typing import Any, Callable

from chunkeval import status
from chunkeval.core import config, data_record, lock
from chunkeval.core.schema import REPO_ROOT, Config
from chunkeval.core.store import filter_jsonl, read_jsonl, write_json
from chunkeval.corpus import embedding, parsing
from chunkeval.ui import runner, setup, subject

LABEL = "Copy the documents and questions that are still valid"      # the checkbox of both screens
WRITERS = ("parse", "gen-qa", "filter-qa", "remove-corpus")         # the stages that write what is copied
CRITIC_ANSWERS = "the critic's saved answers, so filter-qa asks it only about what differs"
DEDUP_VECTORS = "the vectors of the duplicate check"


@dataclass(frozen=True)
class Collection:
    """What was copied for one collection of documents."""
    name: str
    pdfs: int               # the PDFs in its folder
    documents: int          # parsed documents copied
    generated: int          # questions of raw.jsonl copied
    kept: int               # questions of filtered.jsonl copied


@dataclass(frozen=True)
class Copied:
    folder: Path | None                     # the new data folder; None: nothing was copied, so it wasn't made
    collections: tuple[Collection, ...]
    left_out: tuple[str, ...]               # what wasn't copied and why, a sentence each
    also: tuple[str, ...]                   # the caches that were copied


@dataclass(frozen=True)
class Part:
    """One of the three parts of the preview."""
    label: str
    copied: tuple[str, ...]                         # the collections it will be copied for
    not_copied: tuple[tuple[str, str], ...]         # (collection, why not)


# --------------------------------------------------------------------------------------
# Are the recorded settings the new ones?
# --------------------------------------------------------------------------------------

_OWN_WORDS = {
    ("prompt_sha256",): "the generation prompt",
    ("critic_prompt_sha256",): "the critic's prompt",
    ("seed",): "the seed",
    ("critic", "seed"): "the seed",
    ("size_tokenizer",): "the size tokenizer",
    ("skip_section_titles",): "the sections no questions are made from",
    ("version",): "the version of the generating code",
    ("critic", "version"): "the version of the critic's code",
}


def _setting_name(key: tuple[str, ...]) -> str:
    """A key of a questions record, as the Setup form names the setting where it has a name for it."""
    if key in _OWN_WORDS:
        return _OWN_WORDS[key]
    if key[0] == "generator":
        dotted = ".".join(("llm", "qa_generator", *key[1:]))
    elif key[0] == "critic":
        dotted = ".".join(("llm", "qa_critic", *key[1:]))
    elif key[0] == "dedup_embedder":
        dotted = "embedding.primary"
    elif key[0] in ("critic_min_score", "dedup_cosine_threshold"):
        dotted = f"qa.{key[0]}"
    else:
        dotted = ".".join(key)
    return setup.setting_names([dotted])[0]


def _differing(recorded: dict, current: dict) -> str | None:
    """The names of the settings in which a record differs from what would be recorded now, or None."""
    current = json.loads(json.dumps(current))           # as a record holds it
    if recorded == current:
        return None
    old, new = config.flatten(recorded), config.flatten(current)
    keys = [key for key in sorted(old.keys() | new.keys()) if key not in old or key not in new or old[key] != new[key]]
    return "; ".join(dict.fromkeys(map(_setting_name, keys))) or "other settings"


def _generated_change(cfg: Config, settings: dict, prompt_sha256: str | None = None) -> str | None:
    """What of `gen-qa`'s recorded settings differs under `cfg`. The generator's Ollama digest is taken as recorded:
    Ollama isn't asked here, `gen-qa` and `chunkeval status` compare it later. `prompt_sha256`: of a prompt that isn't
    written yet, in place of the hash of the file `cfg` names."""
    from chunkeval.qa import generation

    current = generation.provenance(cfg, settings["generator"]["digest"])
    if prompt_sha256:
        current["prompt_sha256"] = prompt_sha256
    return _differing(settings, current)


def _kept_change(cfg: Config, settings: dict, prompt_sha256: str | None = None) -> str | None:
    """What of `filter-qa`'s recorded settings differs under `cfg`, the critic's digest taken as recorded.
    `prompt_sha256` as for `_generated_change`, of the critic's prompt."""
    from chunkeval.qa import filtering

    digest = settings["critic"]["digest"]
    critic = filtering.critic_settings(cfg, None, ask=lambda *_: digest)
    current = filtering.filter_settings(cfg, critic)
    if prompt_sha256:
        current["critic_prompt_sha256"] = prompt_sha256
    return _differing(settings, current)


def _compare(change: Callable[[Config, dict], str | None], cfg: Config, settings: Any,
             record: Path) -> tuple[bool, str]:
    """(the record's settings are those of `cfg`, "") or (False, why not)."""
    try:
        differs = change(cfg, settings)
    except OSError as e:                                # a prompt of the new experiment: the error names it
        return False, f"it can't be checked ({e})"
    except Exception as e:                              # a record of another shape
        return False, _damaged(record, e)
    return (True, "") if differs is None else (False, f"made with other settings: {differs}")


def _damaged(path: Path, error: Exception) -> str:
    return f"{config.shown_path(path)} can't be read ({type(error).__name__})"


def _generated_record(path: Path) -> tuple[dict, dict]:
    """raw.provenance.json as (settings by corpus, text hashes); raises when it can't be read."""
    from chunkeval.qa import generation

    recorded, hashes = generation.read_provenance(path)
    if not isinstance(recorded, dict) or not isinstance(hashes, dict):
        raise TypeError("the settings or the docs are not a mapping")
    return recorded, hashes


def _kept_record(cfg: Config) -> dict:
    """filtered.provenance.json's settings by corpus, empty without the file; raises when it can't be read."""
    from chunkeval.qa import filtering

    recorded = filtering.read_filter_provenance(cfg)
    if not isinstance(recorded, dict):
        raise TypeError("settings_by_corpus is not a mapping")
    return recorded


# --------------------------------------------------------------------------------------
# The preview
# --------------------------------------------------------------------------------------

def preview(source_cfg: Config, new_cfg: Config, new_prompts: dict[str, str] | None = None) -> list[Part]:
    """What a save would copy, as far as the settings, the records and the file names tell: the parsed documents, the
    generated and the kept questions, each with the collections it will be copied for, or why not. Reads the two
    records, the prompts and the titles file (parsing.title_overrides) and lists the folders, but opens no PDF, parsed
    document or .jsonl: a save checks each document and question.

    `new_prompts`: the texts of the new experiment's own prompt files (`setup.Plan.prompts`). The save writes them
    first; here the files `new_cfg` names aren't there, so the records are compared with the texts' hashes."""
    generated_change, kept_change = _generated_change, _kept_change
    if new_prompts is not None:
        new_cfg = new_cfg.model_copy(deep=True)         # the templates stand in, so that the records can be made
        for name in subject.NAMES:
            setattr(new_cfg.prompts, name, subject.TEMPLATES_DIR / f"{name}.md")
        sha = {name: hashlib.sha256(text.encode("utf-8")).hexdigest() for name, text in new_prompts.items()}
        generated_change = partial(_generated_change, prompt_sha256=sha["qa_generation"])
        kept_change = partial(_kept_change, prompt_sha256=sha["qa_critic"])
    documents, found = _preview_documents(source_cfg, new_cfg)
    generated, partly = _preview_generated(source_cfg, new_cfg, found, generated_change)
    kept = _preview_kept(source_cfg, new_cfg, generated[0], partly, kept_change)
    return [Part(label, tuple(name for name, _ in copied), tuple(refused.items()))
            for label, (copied, refused) in (("Parsed documents", documents), ("Generated questions", generated),
                                             ("Kept questions", kept))]


# Each part is (the collections it will be copied for, as (name shown, corpus); why not, by corpus).
_Previewed = tuple[list[tuple[str, str]], dict[str, str]]
# By corpus whose documents will be copied: (the PDFs in its folder, the doc ids of those that are parsed).
_Found = dict[str, tuple[int, list[str]]]


def _preview_documents(source_cfg: Config, new_cfg: Config) -> tuple[_Previewed, _Found]:
    copied, refused, found = [], {}, {}
    if unreadable := _titles_problem(new_cfg):
        return ([], dict.fromkeys(new_cfg.paths.corpora, f"no document can be checked: {unreadable}")), found
    for corpus, pdf_dir in new_cfg.paths.corpora.items():
        folder = source_cfg.paths.data_dir / "parsed" / corpus
        if not any(folder.glob("*.json")):
            refused[corpus] = f"no parsed documents in {config.shown_path(folder)}"
            continue
        try:
            pdfs = _pdfs(pdf_dir)
        except OSError as e:
            refused[corpus] = f"its folder of PDFs can't be read ({type(e).__name__}: {config.shown_path(pdf_dir)})"
            continue
        if not pdfs:
            refused[corpus] = f"no PDFs in {config.shown_path(pdf_dir)}"
            continue
        parsed = [pdf.stem for pdf in pdfs if os.path.exists(folder / f"{pdf.stem}.json")]
        if not parsed:
            refused[corpus] = f"no parsed documents of its PDFs in {config.shown_path(folder)}"
            continue
        diff = config.run_config_changes(new_cfg, source_cfg.model_dump(mode="json"),
                                         only=parsing.decides_documents(corpus))
        keys = [line.split(": ", 1)[0] for line in diff.changed]
        folder_key = f"paths.corpora.{corpus}"
        others = [key for key in keys if key != folder_key]
        if others:
            refused[corpus] = f"the settings that decide them differ: {'; '.join(setup.setting_names(others))}"
            continue
        found[corpus] = (len(pdfs), parsed)        # another folder of PDFs: the same PDF still gives the same document
        copied.append((f"{corpus} (another folder of PDFs: only documents of the same PDFs)"
                       if folder_key in keys else corpus, corpus))
    return (copied, refused), found


def _preview_generated(source_cfg: Config, new_cfg: Config, found: _Found,
                       change: Callable[[Config, dict], str | None]) -> tuple[_Previewed, set[str]]:
    """The generated questions, and the corpora of which only a part is copied."""
    from chunkeval.qa import generation

    paths = generation.qa_paths(source_cfg)
    recorded, hashes, problem = {}, {}, None
    if not os.path.exists(paths["raw"]):
        problem = f"no generated questions in {config.shown_path(paths['raw'].parent)}"
    elif not os.path.exists(paths["provenance"]):
        problem = f"nothing recorded how they were made ({config.shown_path(paths['provenance'])} is missing)"
    else:
        try:
            recorded, hashes = _generated_record(paths["provenance"])
        except Exception as e:
            problem = _damaged(paths["provenance"], e)
    copied, refused, partial = [], {}, set()
    for corpus in new_cfg.paths.corpora:
        made = {key.split("/", 1)[1] for key in hashes if key.startswith(f"{corpus}/")}
        if corpus not in found:
            refused[corpus] = "its parsed documents aren't copied"
        elif problem:
            refused[corpus] = problem
        elif corpus not in recorded or not made:
            refused[corpus] = f"none recorded in {config.shown_path(paths['provenance'])}"
        else:
            same, why = _compare(change, new_cfg, recorded[corpus], paths["provenance"])
            pdfs, parsed = found[corpus]
            limit = new_cfg.qa.docs_per_corpus
            if not same:
                refused[corpus] = why
            elif pdfs > limit and len(parsed) < pdfs:
                refused[corpus] = (f"not all of its {pdfs} documents are parsed, and with more than {limit} it can't "
                                   "be told which of them questions are made from")
            elif not (used := made & _asked(new_cfg, corpus, parsed)):
                refused[corpus] = "none of the documents they were made from is one they would be made from here"
            elif used != made:
                partial.add(corpus)
                copied.append((f"{corpus} (only the questions of {len(used)} of the {len(made)} documents they were "
                               "made from)", corpus))
            else:
                copied.append((corpus, corpus))
    return (copied, refused), partial


def _asked(cfg: Config, corpus: str, parsed: list[str]) -> set[str]:
    """The documents `gen-qa` would ask when `parsed` (doc ids, which are the file names) are there:
    `generation.select_docs`' choice, which a test holds this to. That function reads every document it chooses, which
    the preview must not."""
    import numpy as np

    names = sorted(parsed, key=lambda stem: f"{stem}.json")
    if len(names) > cfg.qa.docs_per_corpus:
        rng = np.random.default_rng([cfg.seed, zlib.crc32(corpus.encode())])
        names = [names[i] for i in rng.choice(len(names), cfg.qa.docs_per_corpus, replace=False)]
    return set(names)


def _preview_kept(source_cfg: Config, new_cfg: Config, generated: list[tuple[str, str]], partly: set[str],
                  change: Callable[[Config, dict], str | None]) -> _Previewed:
    from chunkeval.qa import filtering

    paths = filtering.filter_paths(source_cfg)
    recorded, problem = {}, None
    if not os.path.exists(paths["filtered"]):
        problem = f"no kept questions in {config.shown_path(paths['filtered'].parent)}"
    else:
        try:
            recorded = _kept_record(source_cfg)
        except Exception as e:
            problem = _damaged(paths["provenance"], e)
    copied, refused = [], {}
    with_questions = {corpus for _, corpus in generated}
    for corpus in new_cfg.paths.corpora:
        if corpus not in with_questions:
            refused[corpus] = "its generated questions aren't copied"
        elif problem:
            refused[corpus] = problem
        elif corpus not in recorded:
            refused[corpus] = f"nothing recorded how they were filtered ({config.shown_path(paths['provenance'])})"
        else:
            same, why = _compare(change, new_cfg, recorded[corpus], paths["provenance"])
            if not same:
                refused[corpus] = why
            elif corpus in partly:         # they have to be the questions of exactly the generated ones
                refused[corpus] = "only a part of its generated questions is copied"
            else:
                copied.append((corpus, corpus))
    return copied, refused


# --------------------------------------------------------------------------------------
# The save: copy, rename, write the config, clean up
# --------------------------------------------------------------------------------------

def save_with_copy(target: Path, text: str, name: str, new_cfg: Config, source_cfg: Config,
                   data_root: Path | None = None) -> Copied:
    """Make `<data root>/<name>` with what is still valid in the data folder of `source_cfg`, then write the config
    `text` to `target` (`runner.write_experiment`); without anything to copy, only the config is written. The caller
    has checked the name (`runner.check_new_name`). `new_cfg`: the new experiment's config, as `target` will load.

    Raises runner.ExperimentError while a stage writes the source, or when the folder or the config can't be made; on
    any exception in this thread, what this call made is removed. A process that ends meanwhile doesn't get there (the
    UI calls this in a daemon thread): it can leave the hidden folder, or `<data root>/<name>` without its config."""
    root = data_root or REPO_ROOT / "data"
    folder = root / name
    _check_free(source_cfg)
    missing = [path for path in (root, *root.parents) if not path.exists()]      # made here, removed again if unused
    part = root / f".{name}.{secrets.token_hex(4)}"
    mine: Path | None = None                                                     # the folder this call made
    try:
        root.mkdir(parents=True, exist_ok=True)
        part.mkdir()                                # not tempfile.mkdtemp, which makes it for the owner only
        mine = part
        copied = _copy_valid(source_cfg, new_cfg, part)
        _check_free(source_cfg)                     # a stage may have started meanwhile
        if any(c.documents for c in copied.collections):
            if os.path.lexists(folder):             # a rename would take the place of an empty folder
                raise runner.ExperimentError(f"the data folder {config.shown_path(folder)} exists already")
            os.rename(part, folder)
            mine = folder
            copied = replace(copied, folder=folder)
        else:
            shutil.rmtree(part)
            mine = None
            _remove_empty(missing)
        runner.write_experiment(target, text)
    except BaseException as e:
        if mine is not None:
            shutil.rmtree(mine, ignore_errors=True)
        _remove_empty(missing)
        if isinstance(e, OSError):
            raise runner.ExperimentError(f"the data folder couldn't be made, so nothing was saved: {e}") from e
        raise
    return copied


def _remove_empty(folders: list[Path]) -> None:
    """Remove these folders, deepest first, as long as they are empty."""
    for folder in folders:
        try:
            folder.rmdir()
        except OSError:
            return


def _check_free(cfg: Config) -> None:
    """Raise runner.ExperimentError when a stage runs that writes what would be copied, or that can't be told."""
    wait = f'wait for it to end, or untick "{LABEL}"'
    try:
        held, holder = lock.probe(cfg)
    except OSError as e:
        raise runner.ExperimentError(f"it can't be told whether a stage is running ({type(e).__name__}: {e}), so "
                                     f'nothing was saved. Try again, or untick "{LABEL}"') from e
    if not held:
        return
    if holder is None:
        raise runner.ExperimentError("a stage is running and its details can't be read, so it may be writing what "
                                     f"would be copied: {wait}")
    if holder["stage"] in WRITERS:
        raise runner.ExperimentError(f"stage {holder['stage']} of run {holder['run_id']} is running, and it writes "
                                     f"what would be copied: {wait}")


# --------------------------------------------------------------------------------------
# The parts
# --------------------------------------------------------------------------------------

def _copy_valid(source_cfg: Config, new_cfg: Config, folder: Path) -> Copied:
    """Copy into `folder` what is still valid of the source's data."""
    target_cfg = new_cfg.model_copy(deep=True)          # the new config, on the folder being filled
    target_cfg.paths.data_dir, target_cfg.embedding.cache_dir = folder, None
    left_out: list[str] = []
    pdfs, documents = _copy_documents(source_cfg, new_cfg, target_cfg, left_out)
    generated, kept, also = {}, {}, []
    if any(documents.values()):
        generated = _copy_generated(source_cfg, new_cfg, target_cfg, pdfs, documents, left_out)
        kept = _copy_kept(source_cfg, new_cfg, target_cfg, generated, left_out)
        with_questions = [corpus for corpus, count in generated.items() if count]
        if with_questions:
            also = _copy_caches(source_cfg, new_cfg, target_cfg, with_questions, left_out)
    for path in sorted(folder.rglob("*"), reverse=True):        # a part that was copied and then left out
        if path.is_dir() and not any(path.iterdir()):
            path.rmdir()
    collections = tuple(Collection(corpus, pdfs[corpus], len(documents[corpus]), generated.get(corpus, 0),
                                   kept.get(corpus, 0)) for corpus in new_cfg.paths.corpora)
    return Copied(None, collections, tuple(left_out), tuple(also))


def _copy(source: Path, target: Path) -> str | None:
    """A real copy of one file, never a link, which an append in the new folder would follow into the source. Returns
    why the source can't be read; an error of writing the target is raised."""
    try:
        with open(source, "rb") as f:
            while f.read(1 << 20):
                pass
    except FileNotFoundError:
        return f"{config.shown_path(source)} is missing"
    except OSError as e:
        return _damaged(source, e)
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, target)
    return None


def _pdfs(folder: Path) -> list[Path]:
    """The PDFs of a collection's folder, none when it isn't there; raises OSError when it can't be listed."""
    return sorted(p for p in folder.iterdir() if p.suffix.lower() == ".pdf") if folder.is_dir() else []


def _titles_problem(cfg: Config) -> str | None:
    """Why the titles file can't be used, or None: every document's check reads it."""
    try:
        parsing.title_overrides(cfg)
    except Exception as e:
        return _damaged(cfg.parsing.title_overrides, e)
    return None


def _copy_documents(source_cfg: Config, new_cfg: Config, target_cfg: Config,
                    left_out: list[str]) -> tuple[dict[str, int], dict[str, list[str]]]:
    """The parsed documents that `parse` would write the same under the new config, one by one, with the record of each
    collection that gets one. Returns, by corpus, the number of PDFs and the doc ids copied."""
    titles = _titles_problem(new_cfg)
    if titles:
        left_out.append(f"No document can be checked, so none is copied: {titles}.")
    counts: dict[str, int] = {}
    copied: dict[str, list[str]] = {}
    for corpus, pdf_dir in new_cfg.paths.corpora.items():
        source_dir = source_cfg.paths.data_dir / "parsed" / corpus
        target_dir = target_cfg.paths.data_dir / "parsed" / corpus
        counts[corpus], copied[corpus] = 0, []
        try:
            pdfs = _pdfs(pdf_dir)
        except OSError as e:
            left_out.append(f"{corpus}: its folder of PDFs can't be read ({type(e).__name__}: "
                            f"{config.shown_path(pdf_dir)}).")
            continue
        counts[corpus] = len(pdfs)
        if titles:
            continue
        if not pdfs:
            left_out.append(f"{corpus}: no PDFs in {config.shown_path(pdf_dir)}, so nothing is copied for it.")
            continue
        if not any(os.path.exists(source_dir / f"{pdf.stem}.json") for pdf in pdfs):
            left_out.append(f"{corpus}: no parsed documents of its PDFs in {config.shown_path(source_dir)}.")
            continue
        missing, changed = [], []
        for pdf in pdfs:
            source = source_dir / f"{pdf.stem}.json"
            target = target_dir / source.name
            if not os.path.exists(source):
                missing.append(pdf.stem)
                continue
            try:
                if not parsing._is_up_to_date(source, corpus, new_cfg, pdf):
                    parsing.load_doc(source)            # a damaged file is named as such, not as one that changed
                    changed.append(pdf.stem)
                    continue
            except Exception as e:
                left_out.append(f"{corpus}: {_damaged(source, e)}, so that document isn't copied.")
                continue
            problem = _copy(source, target)
            if problem is None:
                try:
                    parsing.load_doc(target)
                except Exception as e:
                    target.unlink()
                    problem = _damaged(source, e)
            if problem:
                left_out.append(f"{corpus}: {problem}, so that document isn't copied.")
            else:
                copied[corpus].append(pdf.stem)
        if missing:
            left_out.append(f"{corpus}: {len(missing)} of {len(pdfs)} documents aren't parsed in "
                            f"{config.shown_path(source_dir)}: {status._named(missing)}.")
        if changed:
            left_out.append(f"{corpus}: {len(changed)} of {len(pdfs)} documents aren't copied, since their PDF or the "
                            f"parse settings aren't what they were parsed with: {status._named(changed)}.")
        if copied[corpus]:      # true of every document in it, and `parse` then needs no --accept-config
            data_record.ensure_record(target_dir, new_cfg, parsing.decides_documents(corpus), parsing.RECORD_SECTIONS)
    return counts, copied


def _check_records(path: Path) -> None:
    """Raise unless every record of a Q-A file names its collection and document."""
    for record in read_jsonl(path):
        if not (isinstance(record["corpus"], str) and isinstance(record["doc_id"], str)):
            raise TypeError("a record's corpus or doc_id is not a text")


def _copy_generated(source_cfg: Config, new_cfg: Config, target_cfg: Config, pdfs: dict[str, int],
                    documents: dict[str, list[str]], left_out: list[str]) -> dict[str, int]:
    """raw.jsonl, gen_dropped.jsonl and raw.provenance.json, with the records of the documents that were copied with
    the text they were made from and that `gen-qa` would ask in the new folder. Returns the questions copied, by
    corpus, for the collections that have any record in the copy."""
    from chunkeval.qa import generation

    source, target = generation.qa_paths(source_cfg), generation.qa_paths(target_cfg)
    nothing = "No generated questions are copied"
    for name in ("raw", "provenance"):
        if not os.path.exists(source[name]):
            left_out.append(f"{nothing}: {config.shown_path(source[name])} is missing.")
            return {}
    try:
        recorded, hashes = _generated_record(source["provenance"])
    except Exception as e:
        left_out.append(f"{nothing}: {_damaged(source['provenance'], e)}.")
        return {}
    files = [name for name in ("raw", "dropped") if os.path.exists(source[name])]
    for name in files:
        problem = _copy(source[name], target[name])
        if problem is None:
            try:
                if name == "raw":
                    generation.load_pairs(target[name])
                _check_records(target[name])
            except Exception as e:
                problem = _damaged(source[name], e)
        if problem:
            for other in files:
                target[other].unlink(missing_ok=True)
            left_out.append(f"{nothing}: {problem}.")
            return {}

    allowed: set[tuple[str, str]] = set()
    for corpus in new_cfg.paths.corpora:
        no_questions = f"{corpus}: its generated questions aren't copied"
        made = {key.split("/", 1)[1]: sha for key, sha in hashes.items() if key.startswith(f"{corpus}/")}
        if corpus not in recorded or not made:
            left_out.append(f"{corpus}: no generated questions recorded in {config.shown_path(source['provenance'])}.")
            continue
        same, why = _compare(_generated_change, new_cfg, recorded[corpus], source["provenance"])
        if not same:
            left_out.append(f"{no_questions}: {why}.")
            continue
        parsed = set(documents[corpus])
        if not parsed:
            left_out.append(f"{no_questions}, since none of its documents is.")
            continue
        # With more PDFs than questions are made from, gen-qa takes a sample of all parsed documents, so it depends
        # on the ones that are missing here.
        if pdfs[corpus] > new_cfg.qa.docs_per_corpus and len(parsed) < pdfs[corpus]:
            left_out.append(f"{no_questions}: not all of its {pdfs[corpus]} documents are copied, and with more than "
                            f"{new_cfg.qa.docs_per_corpus} it can't be told which of them questions are made from.")
            continue
        selected = {doc.doc_id: doc for doc in generation.select_docs(target_cfg, corpus, None)}
        reasons: Counter = Counter()
        for doc_id, sha in made.items():
            if doc_id not in parsed:
                reasons["whose document isn't copied"] += 1
            elif doc_id not in selected:
                reasons["that questions aren't made from any more (documents per collection)"] += 1
            elif generation.text_sha256(selected[doc_id]) != sha:
                reasons["whose text has changed since"] += 1
            else:
                allowed.add((corpus, doc_id))
        for reason, count in reasons.items():
            left_out.append(f"{corpus}: the questions of {count} document(s) {reason} aren't copied.")

    if not allowed:
        for name in files:
            target[name].unlink(missing_ok=True)
        return {}
    for name in files:
        filter_jsonl(target[name], lambda record: (record["corpus"], record["doc_id"]) in allowed)
    corpora = {corpus for corpus, _ in allowed}
    documents_kept = {f"{corpus}/{doc_id}" for corpus, doc_id in allowed}
    generation.write_provenance(target["provenance"], {c: s for c, s in recorded.items() if c in corpora},
                                {key: sha for key, sha in hashes.items() if key in documents_kept})
    counts = Counter(qa.corpus for qa in generation.load_pairs(target["raw"])) if target["raw"].exists() else {}
    return {corpus: counts.get(corpus, 0) for corpus in new_cfg.paths.corpora if corpus in corpora}


def _copy_kept(source_cfg: Config, new_cfg: Config, target_cfg: Config, generated: dict[str, int],
               left_out: list[str]) -> dict[str, int]:
    """filtered.jsonl, rejected.jsonl and filtered.provenance.json, for each collection whose record holds the new
    config's settings and whose two files hold exactly the generated questions that were copied. Returns the kept
    questions copied, by corpus."""
    from chunkeval.qa import filtering, generation

    if not generated:
        return {}
    source, target = filtering.filter_paths(source_cfg), filtering.filter_paths(target_cfg)
    nothing = "No kept questions are copied"
    files = [name for name in ("filtered", "rejected") if os.path.exists(source[name])]
    if not files:
        left_out.append(f"{nothing}: {config.shown_path(source['filtered'])} is missing.")
        return {}
    held: dict[str, dict[str, str]] = {}            # corpus -> id -> what the filtered and rejected pairs hold
    for name in files:
        try:
            _check_records(source[name])
            for corpus, pairs in status._pair_prints(source[name]).items():
                held.setdefault(corpus, {}).update(pairs)
        except Exception as e:
            left_out.append(f"{nothing}: {_damaged(source[name], e)}.")
            return {}
    try:
        recorded = _kept_record(source_cfg)
    except Exception as e:
        left_out.append(f"{nothing}: {_damaged(source['provenance'], e)}.")
        return {}
    copied_raw = status._pair_prints(generation.qa_paths(target_cfg)["raw"])

    corpora = []
    for corpus in new_cfg.paths.corpora:
        no_questions = f"{corpus}: its kept questions aren't copied"
        done, raw = held.get(corpus, {}), copied_raw.get(corpus, {})
        if not done:
            if raw:
                left_out.append(f"{corpus}: no kept questions to copy, it wasn't filtered in "
                                f"{config.shown_path(source['filtered'].parent)}.")
            continue
        if corpus not in generated:
            left_out.append(f"{no_questions}, since its generated questions aren't.")
            continue
        if not isinstance(recorded.get(corpus), dict):
            left_out.append(f"{no_questions}: nothing recorded how they were filtered "
                            f"({config.shown_path(source['provenance'])}).")
            continue
        same, why = _compare(_kept_change, new_cfg, recorded[corpus], source["provenance"])
        if not same:
            left_out.append(f"{no_questions}: {why}.")
        elif raw != done:
            absent = [config.shown_path(source[name]) for name in ("filtered", "rejected") if name not in files]
            left_out.append(f"{no_questions}: filtered.jsonl and rejected.jsonl don't hold exactly the generated "
                            "questions that are copied" + (f" ({absent[0]} is missing)." if absent else "."))
        else:
            corpora.append(corpus)

    if not corpora:
        return {}
    for name in files:
        problem = _copy(source[name], target[name])
        if problem:
            for other in files:
                target[other].unlink(missing_ok=True)
            left_out.append(f"{nothing}: {problem}.")
            return {}
        filter_jsonl(target[name], lambda record: record["corpus"] in corpora)
    write_json(target["provenance"], {"settings_by_corpus": {c: s for c, s in recorded.items() if c in corpora}})
    counts = (Counter(r["corpus"] for r in read_jsonl(target["filtered"])) if target["filtered"].exists() else {})
    return {corpus: counts.get(corpus, 0) for corpus in corpora}


def _copy_caches(source_cfg: Config, new_cfg: Config, target_cfg: Config, corpora: list[str],
                 left_out: list[str]) -> list[str]:
    """Two caches that check themselves: the critic's answers (each under a key of everything that decides it), whole,
    and the vectors of the duplicate check of `corpora`, when the primary embedder's settings made them. Returns what
    was copied."""
    from chunkeval.qa import filtering

    also = []
    source = filtering.filter_paths(source_cfg)["critic"]
    target = filtering.filter_paths(target_cfg)["critic"]
    if os.path.exists(source) or os.path.exists(filtering.filter_paths(source_cfg)["filtered"]):
        problem = _copy(source, target)
        if problem is None:
            try:
                if not all(isinstance(record["key"], str) for record in read_jsonl(target)):
                    raise TypeError("a record's key is not a text")
            except Exception as e:
                target.unlink()
                problem = _damaged(source, e)
        if problem:
            left_out.append(f"The critic's saved answers aren't copied: {problem}.")
        else:
            also.append(CRITIC_ANSWERS)

    primary = new_cfg.embedding.primary
    settings = embedding.load_specs(new_cfg)[primary].settings
    view = source_cfg.model_copy(deep=True)             # the source's vector cache, the new primary embedder
    view.embedding.primary = primary
    vectors = 0
    for corpus in corpora:
        npy = filtering.dedup_cache_path(view, corpus)
        if not (os.path.exists(npy) and os.path.exists(npy.with_suffix(".json"))):
            continue
        copy = filtering.dedup_cache_path(target_cfg, corpus)
        problem = _copy(npy, copy) or _copy(npy.with_suffix(".json"), copy.with_suffix(".json"))
        usable = False
        if problem is None:
            try:
                json.loads(copy.with_suffix(".json").read_text(encoding="utf-8"))
            except Exception as e:
                problem = _damaged(npy.with_suffix(".json"), e)
        if problem is None:
            try:
                usable = bool(filtering.load_dedup_cache(target_cfg, corpus, settings))     # empty: other settings
            except Exception as e:
                problem = _damaged(npy, e)
        if usable:
            vectors += 1
            continue
        for path in (copy, copy.with_suffix(".json")):
            path.unlink(missing_ok=True)
        left_out.append(f"{corpus}: the vectors of the duplicate check aren't copied"
                        + (f": {problem}." if problem else ", since the embedder's settings have changed."))
    if vectors:
        also.append(DEDUP_VECTORS)
    return also
