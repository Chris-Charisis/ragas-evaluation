"""`chunkeval status`: for each stage, whether its output is missing, partial, up to date, stale or unknown.

Why: every stage checks whether its output is up to date only as it runs, so nothing showed which stages are done,
missing or stale. The command line gets the table in text, and the UI (docs/ui-addition-plan.md, Phase 2) reads
`chunkeval status --json`.

The states (STATES). A stage's state comes from its items (documents, files, collections):
  up_to_date  every item is
  stale       any item is: its output was made from other inputs or settings than the ones on disk now
  unknown     none is stale, and any item can't be judged (a service is down, nothing recorded how it was made)
  missing     none is up to date or partial: nothing is there
  partial     the rest: some of it is there (a mix of up to date and missing, or a collection built with --limit)
The summary of a stage's row counts the items that are up to date ("4 of 300 documents"). Each stage is judged
against the inputs on disk now, not against what they would be after an upstream stage re-runs: a stale `parse`
doesn't make `chunk` stale. A check that raises makes its stage `unknown` and nothing more: a file a running stage
is changing is a normal case, and the other stages are still checked.

Only reads: it creates and writes nothing, anywhere, and it doesn't take the lock (core/lock.py), so it works
while a stage runs, which is when it is most needed. It never calls `store.run_dir`, which creates the folder.
It doesn't require secrets either: a missing key only makes the check that needs it `unknown`.

Each check is a function (cfg, secrets) -> Check, registered in CHECKS in pipeline order; `collect` runs them, adds
what the run itself knows (who holds the lock, how the config differs from the run's config.yaml, each stage's last
invocation from core/progress.py) and returns one dict, which `render` turns into text and the CLI dumps as JSON.
A run-level read that fails (a lock or config.yaml that can't be read) leaves its field null, which is also what
"nothing there" looks like, so it adds a line to the report's `warnings` that says what couldn't be read and why.
The heavy stage modules (indexing, which imports weaviate; ragas_eval, which imports ragas) are imported inside the
check that needs them.

Where a stage module already decides something, the check calls its function and copies none of its rules (an
unreadable record or table is stale, with the reason). The checks of the stages that ask a local model (gen-qa,
filter-qa, answer, and eval when its judge is on Ollama) share one rule for the model's Ollama digest, which the
stage records and `answer` and the others compare:
  - Ollama is asked for it only for a role on Ollama, only when a record is there to compare with and nothing else
    in the record differs (that is stale whatever the digest is, and an unreachable host costs its timeout for each
    ask), at most once per model in one `collect`, and not again for any model once the server failed to answer;
  - when it can't be had (the server isn't reachable, or OLLAMA_BASE_URL isn't set, or the model isn't pulled), the
    digest is left out of both sides of the comparison: whatever else differs is stale, as it would be with Ollama
    up, and when nothing else differs the item is `unknown`, with the reason. A digest that is known and differs is
    stale.
What one `collect` shares between its checks (those digests, the hash of each chunk file) is a `_Session`, made
by `collect` and gone when it returns: nothing is remembered from one call to the next.

Reads:  data/ (parsed, chunks, embeddings, qa/), runs/<run_id>/ (audit.json, config.yaml, stages/*.json, .lock,
        retrieval/, answers/, metrics/, ragas/, reports/), data/llm_cache/ragas_cache.jsonl (the judge's calls), the
        PDFs of every corpus, Weaviate (the collections' descriptions only) and Ollama (the digests of its models)
Writes: nothing
Used by: cli.py
"""
from __future__ import annotations

import asyncio
import contextvars
import dataclasses
import hashlib
import json
import logging
import math
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Iterable, NamedTuple

from chunkeval.core import config, data_record, lock, progress
from chunkeval.core.config import Secrets
from chunkeval.core.schema import REPO_ROOT, Config
from chunkeval.core.store import read_jsonl
from chunkeval.corpus import chunking, embedding, parsing
from chunkeval.corpus.chunking.base import load_chunks

log = logging.getLogger(__name__)

STATES = ("missing", "partial", "up_to_date", "stale", "unknown")
STATE_TEXT = {"missing": "missing", "partial": "partial", "up_to_date": "up to date", "stale": "stale",
              "unknown": "unknown"}
SHOWN = 5                          # the most items a line of details names; the rest is "…"
LOCK_KEYS = ("stage", "run_id", "pid", "started")


class Check(NamedTuple):
    """What a stage's check found."""
    state: str                     # one of STATES
    summary: str                   # one short line for the stage's row: "4 of 300 documents"
    details: list[str]             # what isn't up to date, or why unknown: one line per corpus and kind of problem


def combine(states: Iterable[str]) -> str:
    """A stage's state from the states of its items (see the module docstring); no item at all is missing."""
    found = set(states)
    if found == {"up_to_date"}:
        return "up_to_date"
    if "stale" in found:
        return "stale"
    if "unknown" in found:
        return "unknown"
    return "partial" if found & {"up_to_date", "partial"} else "missing"


def _named(items: list[str], separator: str = ", ") -> str:
    """The first SHOWN items, then "…" when there are more."""
    return separator.join(items[:SHOWN]) + (f"{separator}…" if len(items) > SHOWN else "")


def _plural(n: int, noun: str) -> str:
    return f"{n} {noun}{'' if n == 1 else 's'}"


def _line(label: str, n: int, total: int, what: str, names: list[str], separator: str = ", ") -> str:
    """"papers: 148 of 150 PDFs not parsed: paper_1.pdf, paper_2.pdf, …"."""
    return f"{label}: {n} of {total} {what}: {_named(names, separator)}"


def _unchecked(reason: str) -> Check:
    return Check("unknown", "not checked", [reason])


# --------------------------------------------------------------------------------------
# The checks, one per stage
# --------------------------------------------------------------------------------------

def check_parse(cfg: Config, secrets: Secrets) -> Check:
    """Each PDF of each corpus against data/parsed/<corpus>/<doc_id>.json: missing without the JSON, up to date
    when `parsing._is_up_to_date` holds (the PDF's MD5, the parser and the settings that decide the document),
    stale otherwise. A JSON whose PDF is gone is stale (`parse` deletes it). A corpus folder that is missing or has
    no PDFs counts as missing. The data folder's record isn't used: the meta of each JSON is the stronger check."""
    states: set[str] = set()
    details: list[str] = []
    up = total = 0
    for corpus, pdf_dir in cfg.paths.corpora.items():
        out_dir = cfg.paths.data_dir / "parsed" / corpus
        pdfs = sorted(p for p in pdf_dir.iterdir() if p.suffix.lower() == ".pdf") if pdf_dir.is_dir() else []
        if not pdfs:
            states.add("missing")
            details.append(f"{corpus}: " + (f"no PDFs in {config.shown_path(pdf_dir)}" if pdf_dir.is_dir()
                                            else f"PDF folder {config.shown_path(pdf_dir)} not found"))
            continue
        not_parsed, stale = [], []
        for pdf in pdfs:
            out = out_dir / f"{pdf.stem}.json"
            if not out.exists():
                not_parsed.append(pdf.name)
            elif parsing._is_up_to_date(out, corpus, cfg, pdf):
                up += 1
                states.add("up_to_date")
            else:
                stale.append(pdf.name)
        stems = {p.stem for p in pdfs}
        orphans = [p.name for p in sorted(out_dir.glob("*.json")) if p.stem not in stems]
        total += len(pdfs) + len(orphans)
        if not_parsed:
            states.add("missing")
            details.append(_line(corpus, len(not_parsed), len(pdfs), "PDFs not parsed", not_parsed))
        if stale:
            states.add("stale")
            details.append(_line(corpus, len(stale), len(pdfs), "parsed documents out of date (the PDF or the "
                                                                 "parse settings changed)", stale))
        if orphans:
            states.add("stale")
            details.append(f"{corpus}: {_plural(len(orphans), 'parsed document')} without a PDF, which parse "
                           f"deletes: {_named(orphans)}")
        details += _failures(corpus, out_dir / "_failures.jsonl")
    return Check(combine(states), f"{up} of {total} documents", details)


def _failures(corpus: str, path: Path) -> list[str]:
    """The line about the PDFs that failed in the last parse (`_failures.jsonl`, rewritten by every parse); none
    when there are none."""
    if not path.exists():
        return []
    try:
        failed = [row["pdf"] for row in read_jsonl(path)]
    except (OSError, ValueError, KeyError, TypeError) as e:
        return [f"{corpus}: {config.shown_path(path)} can't be read ({type(e).__name__})"]
    if not failed:
        return []
    return [f"{corpus}: {_plural(len(failed), 'PDF')} failed in the last parse ({config.shown_path(path)}): "
            f"{_named(failed)}"]


def check_audit(cfg: Config, secrets: Secrets) -> Check:
    """runs/<run_id>/audit.json. The audit records nothing of what it read, so file times decide: stale when a parsed
    document or the `_failures.jsonl` of a configured corpus is newer than it, or when it doesn't cover every
    configured corpus. File times only show what is new or changed, so the documents it covers (`per_doc`) are
    also compared with the parsed ones: one that is audited and no longer parsed (removed since) is stale."""
    path = cfg.paths.runs_dir / cfg.run_id / "audit.json"
    if not path.exists():
        return Check("missing", "not run", [f"{config.shown_path(path)} doesn't exist"])
    try:
        audit = json.loads(path.read_text(encoding="utf-8"))
        covered, n_docs = audit["corpora"], len(audit["per_doc"])
        if not isinstance(covered, list) or not isinstance(audit["per_doc"], dict):
            raise TypeError("corpora is not a list, or per_doc not a mapping")
    except (OSError, ValueError, KeyError, TypeError) as e:
        return Check("stale", "can't be read", [f"{config.shown_path(path)} can't be read ({type(e).__name__})"])
    stale: list[str] = []
    audited = path.stat().st_mtime
    for corpus in cfg.paths.corpora:
        parsed_dir = cfg.paths.data_dir / "parsed" / corpus
        files = [*sorted(parsed_dir.glob("*.json")), parsed_dir / "_failures.jsonl"]
        newer = [p.name for p in files if p.exists() and p.stat().st_mtime > audited]
        if newer:
            stale.append(f"{corpus}: {_plural(len(newer), 'parsed file')} newer than {path.name}: {_named(newer)}")
    not_covered = [c for c in cfg.paths.corpora if c not in covered]
    if not_covered:
        stale.append(f"{path.name} doesn't cover {', '.join(not_covered)} (it audited {', '.join(map(str, covered))})")
    for corpus in cfg.paths.corpora:
        parsed = {p.stem for p in (cfg.paths.data_dir / "parsed" / corpus).glob("*.json")}
        removed = sorted(key.split("/", 1)[1] for key in audit["per_doc"] if key.startswith(f"{corpus}/")
                         and key.split("/", 1)[1] not in parsed)
        if removed:
            stale.append(f"{corpus}: {_plural(len(removed), 'audited document')} no longer parsed: {_named(removed)}")
    return Check("stale" if stale else "up_to_date", f"{n_docs} documents audited", stale)


def check_chunk(cfg: Config, secrets: Secrets) -> Check:
    """The chunk files data/chunks/<corpus>/<variant>.jsonl of every variant of the config. Missing when none exists,
    partial when some do. Those that exist are judged together, per corpus:
      - stale when the record next to them (`_settings.yaml`) differs from the config in a setting under `chunking`,
        when a parsed document is newer than the oldest chunk file (re-parsed since), or when their documents aren't
        the parsed ones (added or removed since: one chunk file is read, all variants are built from the same);
      - stale too when the last `chunk` run didn't finish, which the files above can't show once a first variant
        is rewritten. A finished run writes `_size_stats.json` after every variant, so a chunk file newer than it
        (or no such file) is the work of a run that stopped; and `chunk` writes the record before the first variant,
        and leaves an unchanged one alone, so a chunk file older than the record was made under the previous settings;
      - unknown when no record says how they were made (the finished study's chunks predate it), or it can't be read:
        what is stale is still stale."""
    states: set[str] = set()
    details: list[str] = []
    up = total = 0
    variants = embedding.variants(cfg)
    for corpus in cfg.paths.corpora:
        folder = cfg.paths.data_dir / "chunks" / corpus
        parsed_dir = cfg.paths.data_dir / "parsed" / corpus
        files = {variant: folder / f"{variant}.jsonl" for variant in variants}
        present = [path for path in files.values() if path.exists()]
        total += len(files)
        if len(present) < len(files):
            states.add("missing")
            absent = [path.name for path in files.values() if not path.exists()]
            details.append(_line(corpus, len(absent), len(files), "chunk files not made", absent))
        if not present:
            continue

        stale: list[str] = []
        recorded, problem = data_record.read_record(folder, chunking.RECORD_SECTIONS)
        if recorded is not None:
            changed = config.run_config_changes(cfg, recorded, chunking.decides_chunks).changed
            if changed:
                stale.append(f"{corpus}: made under other settings ({_named(changed, '; ')})")
        mtimes = {path: path.stat().st_mtime for path in present}
        stats = folder / "_size_stats.json"
        if not stats.exists():
            stale.append(f"{corpus}: no {stats.name}, which a finished chunk run writes last: the last chunk run "
                         "didn't finish")
        else:
            later = [path.name for path in present if mtimes[path] > stats.stat().st_mtime]
            if later:
                stale.append(_line(corpus, len(later), len(present), f"chunk files newer than {stats.name} (the last "
                                   "chunk run didn't finish)", later))
        record = data_record.record_path(folder)
        if recorded is not None:               # one that can't be read says nothing of when it was written
            before = [path.name for path in present if mtimes[path] < record.stat().st_mtime]
            if before:
                stale.append(_line(corpus, len(before), len(present), f"chunk files older than {record.name} (made "
                                   "under the previous settings: the last chunk run didn't finish)", before))
        parsed = {p.stem: p.stat().st_mtime for p in sorted(parsed_dir.glob("*.json"))}
        oldest = min(mtimes.values())
        newer = [stem for stem, mtime in parsed.items() if mtime > oldest]
        if newer:
            stale.append(_line(corpus, len(newer), len(parsed), "parsed documents newer than the chunk files", newer))
        chunked = {row["doc_id"] for row in read_jsonl(present[0])}
        not_chunked = sorted(parsed.keys() - chunked)
        gone = sorted(chunked - parsed.keys())
        if not_chunked:
            stale.append(f"{corpus}: {_plural(len(not_chunked), 'parsed document')} without chunks: "
                         f"{_named(not_chunked)}")
        if gone:
            stale.append(f"{corpus}: chunks of {_plural(len(gone), 'document')} no longer parsed: {_named(gone)}")
        details += stale
        if problem is not None:
            details.append(f"{corpus}: {problem}")
        state = "stale" if stale else "unknown" if problem is not None else "up_to_date"
        states.add(state)
        up += len(present) if state == "up_to_date" else 0
    return Check(combine(states), f"{up} of {total} chunk files", details)


def check_embed(cfg: Config, secrets: Secrets) -> Check:
    """The vectors data/embeddings/<embedder>/<corpus>/<variant>.npy and the .json next to it, for every embedder
    (primary and secondary), corpus and variant. Up to date when `embedding.is_cached` holds. Missing when the .npy
    or its .json is absent, or the chunk file is. Stale otherwise: other settings than the embedder's (listed as the
    guard on the data folder lists them), the chunk file changed since, or a .json that can't be read."""
    specs = embedding.load_specs(cfg)
    variants = embedding.variants(cfg)
    states: set[str] = set()
    details: list[str] = []
    up = total = 0
    for name in [cfg.embedding.primary, *cfg.embedding.secondary]:
        spec = specs[name]
        for corpus in cfg.paths.corpora:
            label = f"{name}/{corpus}"
            no_chunks: list[str] = []
            not_embedded: list[str] = []
            other_settings: list[str] = []
            setting_lines: dict[str, None] = {}
            chunks_changed: list[str] = []
            unreadable: list[str] = []
            for variant in variants:
                chunks_path = cfg.paths.data_dir / "chunks" / corpus / f"{variant}.jsonl"
                npy_path = embedding.cache_path(cfg, name, corpus, variant)
                meta_path = npy_path.with_suffix(".json")
                if not chunks_path.exists():
                    no_chunks.append(variant)
                elif not (npy_path.exists() and meta_path.exists()):
                    not_embedded.append(variant)
                else:
                    try:
                        recorded = json.loads(meta_path.read_text(encoding="utf-8")).get("settings")
                    except (OSError, ValueError, AttributeError) as e:     # AttributeError: not a mapping
                        unreadable.append(f"{variant} ({type(e).__name__})")
                        continue
                    if embedding.is_cached(npy_path, chunks_path, spec):
                        up += 1
                        states.add("up_to_date")
                    elif recorded != spec.settings:
                        other_settings.append(variant)
                        setting_lines |= dict.fromkeys(config.changed_lines(
                            recorded if isinstance(recorded, dict) else {}, spec.settings,
                            lambda key: embedding.settings_key(name, key[0])))
                    else:
                        chunks_changed.append(variant)
            total += len(variants)
            if no_chunks or not_embedded:
                states.add("missing")
            if other_settings or chunks_changed or unreadable:
                states.add("stale")
            for names, what in ((no_chunks, "chunk files missing, nothing to embed"),
                                (not_embedded, "chunk files not embedded yet"),
                                (chunks_changed, "vector files made from an older version of the chunk file")):
                if names:
                    details.append(_line(label, len(names), len(variants), what, names))
            if other_settings:
                details.append(_line(label, len(other_settings), len(variants), "vector files made with other "
                                     "settings", list(setting_lines), "; "))
            if unreadable:
                details.append(_line(label, len(unreadable), len(variants), "vector files whose .json can't be read",
                                     unreadable))
    return Check(combine(states), f"{up} of {total} vector files", details)


def check_index(cfg: Config, secrets: Secrets) -> Check:
    """The Weaviate collection of every (corpus, method, overlap), which needs the server: unknown when the key isn't
    set or the connection fails. No collection is missing. An existing one is judged by its stored provenance against
    the one `indexing.provenance` gives for the chunk file now, cut as `--limit` cut it (the stored limit), without
    loading any vector and without `verify_collection`:
      - equal, no limit: up to date;
      - equal, built with --limit N: partial;
      - different (the keys that differ), none stored, or no chunk file to compare with: stale;
      - equal, but with another number of objects than the provenance's `n`: stale, an interrupted build (`index`
        writes the provenance when it creates the collection, before it inserts anything). One count query; no vector
        is loaded."""
    from chunkeval.corpus import indexing        # here: it imports weaviate

    if secrets.weaviate_api_key is None:
        return _unchecked("WEAVIATE_API_KEY is not set, so Weaviate can't be asked")
    try:
        client = indexing.connect(cfg, secrets.weaviate_api_key.get_secret_value())
    except RuntimeError as e:                    # its own messages: not reachable, key rejected
        return _unchecked(str(e))
    states: set[str] = set()
    details: list[str] = []
    up = total = 0
    with client:
        for corpus in cfg.paths.corpora:
            absent: list[str] = []
            problems: dict[tuple[str, str], list[str]] = {}          # (state, what) -> collections
            n = 0
            for method in cfg.chunking.methods:
                for overlap in cfg.chunking.overlap:
                    n += 1
                    name = config.collection_name(cfg, corpus, method, overlap)
                    if not client.collections.exists(name):
                        absent.append(name)
                        continue
                    variant = f"{method}_{'overlap' if overlap else 'no_overlap'}"
                    state, what, item = _judge_collection(cfg, client, corpus, variant, name)
                    states.add(state)
                    if state == "up_to_date":
                        up += 1
                    else:
                        problems.setdefault((state, what), []).append(item)
            total += n
            if absent:
                states.add("missing")
                details.append(_line(corpus, len(absent), n, "collections not built", absent))
            for (state, what), names in problems.items():
                details.append(_line(corpus, len(names), n, f"collections {what}", names))
    return Check(combine(states), f"{up} of {total} collections", details)


def _judge_collection(cfg: Config, client: Any, corpus: str, variant: str, name: str) -> tuple[str, str, str]:
    """(state, what is wrong, the collection as the detail names it) of an existing collection."""
    from chunkeval.corpus import indexing        # here: it imports weaviate

    collection = client.collections.get(name)
    stored = indexing.stored_provenance(collection)
    if stored is None:
        return "stale", "not built by this stage (no provenance in the description)", name
    path = cfg.paths.data_dir / "chunks" / corpus / f"{variant}.jsonl"
    if not path.exists():
        return "stale", "whose chunk file is missing", name
    limit = stored.get("limit")
    limit = limit if type(limit) is int else None
    chunks = load_chunks(path)
    chunks = [chunks[i] for i in indexing.limit_rows(chunks, limit)]
    expected = indexing.provenance(cfg, corpus, variant, chunks, limit)
    if stored != expected:
        differs = [key for key in expected if stored.get(key) != expected[key]]
        differs += [key for key in stored if key not in expected]
        return "stale", "built from other inputs", f"{name} ({', '.join(differs)} differ)"
    count = collection.aggregate.over_all(total_count=True).total_count
    if count != expected["n"]:
        return ("stale", "left half built by an interrupted index (`index --recreate` rebuilds them)",
                f"{name} ({count} of {expected['n']} objects)")
    if limit:
        return "partial", f"built with --limit {limit}", name
    return "up_to_date", "", name


# --------------------------------------------------------------------------------------
# What the checks of the later stages share
# --------------------------------------------------------------------------------------

class _Session:
    """What the checks of one `collect` share, so that what is slow or remote is asked once: Ollama's digests (once
    per model, and no model again once the server failed to answer) and the hash of each chunk file (the retrieval
    and the answer checks both compare it). `collect` makes a new one, so nothing is remembered from one call to the
    next; a check called on its own makes its own."""

    def __init__(self) -> None:
        self.digests: dict[tuple[str, str], tuple[str | None, str | None]] = {}     # (url, model) -> (digest, why not)
        self.down: dict[str, str] = {}                  # url -> why the server didn't answer
        self.chunk_shas: dict[tuple[Path, str, str], str] = {}

    def digest(self, base_url: str | None, model: str) -> tuple[str | None, str | None]:
        """(the Ollama digest of `model`, None) or (None, why there is none): no URL, a server that can't be reached,
        a model that isn't pulled. Never raises for those."""
        import requests
        from chunkeval.core import llm

        if not base_url:
            return None, "OLLAMA_BASE_URL is not set, so Ollama can't be asked"
        if base_url in self.down:
            return None, self.down[base_url]
        if (base_url, model) not in self.digests:
            try:
                self.digests[(base_url, model)] = (llm.ollama_model_digest(base_url, model), None)
            except requests.RequestException as e:
                self.down[base_url] = f"Ollama not reachable at {base_url} ({type(e).__name__})"
                return None, self.down[base_url]
            except RuntimeError as e:                   # its own message: the model isn't pulled
                self.digests[(base_url, model)] = (None, str(e))
        return self.digests[(base_url, model)]

    def chunks_sha256(self, cfg: Config, corpus: str, variant: str) -> str:
        """The hash `retrieval.variant_chunks` gives for one chunk file (what retrieval and answer files record),
        read once; FileNotFoundError without the file."""
        from chunkeval.evaluation import retrieval

        key = (cfg.paths.data_dir, corpus, variant)
        if key not in self.chunk_shas:
            self.chunk_shas[key] = retrieval.variant_chunks(cfg, corpus, variant)[1]["chunks_sha256"]
        return self.chunk_shas[key]


_SESSION: contextvars.ContextVar[_Session | None] = contextvars.ContextVar("status_session", default=None)


def _session() -> _Session:
    """The session of the running `collect`; a fresh one for a check called on its own."""
    return _SESSION.get() or _Session()


def _digest(session: _Session, role: Any, secrets: Secrets) -> tuple[str | None, str | None]:
    """(the Ollama digest of an LLM role's model, why it can't be had): (None, None) for a role on OpenAI, where the
    dated model name is the pin and the stages record None."""
    if role.provider != "ollama":
        return None, None
    return session.digest(secrets.ollama_base_url, role.model)


def _differences(recorded: dict[str, Any], current: dict[str, Any], leave_out_digest: str | None) -> list[str]:
    """"key: old -> new" for each setting of a stage's record that differs from the current ones (JSON round-tripped
    as the record is), none when they agree. `leave_out_digest`: the key of the role ("generator", "critic") whose
    Ollama digest is left out of both sides, when it can't be had now."""
    recorded, current = json.loads(json.dumps(recorded)), json.loads(json.dumps(current))
    if leave_out_digest is not None:
        for tree in (recorded, current):
            if isinstance(tree.get(leave_out_digest), dict):
                tree[leave_out_digest].pop("digest", None)
    return config.changed_lines(recorded, current)


class _Findings:
    """What a check found, item by item: the states, how many items are up to date, and the problems grouped for the
    details as "label: 2 of 6 <what>: name, name" (items under one label share its total)."""

    def __init__(self) -> None:
        self.states: set[str] = set()
        self.up = self.total = 0
        self._groups: dict[tuple[str, str], list[str]] = {}
        self._totals: dict[str, int] = {}

    def add(self, label: str, name: str, state: str, what: str = "") -> None:
        """One item `name` under `label` in `state`; `what` says what is wrong when it isn't up to date."""
        self.states.add(state)
        self.total += 1
        self._totals[label] = self._totals.get(label, 0) + 1
        if state == "up_to_date":
            self.up += 1
        else:
            self._groups.setdefault((label, what), []).append(name)

    def lines(self) -> list[str]:
        return [_line(label, len(names), self._totals[label], what, names) for (label, what), names in self._groups.items()]


def _table_path(parquet: Path) -> Path | None:
    """The table `store.write_table` wrote for `parquet`: that file, or the .csv beside it (no pyarrow), or None."""
    return next((p for p in (parquet, parquet.with_suffix(".csv")) if p.exists()), None)


def _question_set(cfg: Config, to_do: str) -> tuple[dict[str, list[Any]], Check | None]:
    """The questions of data/qa/filtered.jsonl, by corpus, for the corpora of the config that have any, in config
    order; or the Check that ends the stage's check: missing without the file or any question (`to_do`: what there is
    nothing of to do), stale when the file can't be read."""
    from chunkeval.evaluation import retrieval
    from chunkeval.qa import filtering

    path = filtering.filter_paths(cfg)["filtered"]
    try:
        by_corpus = retrieval.load_questions(cfg)
    except FileNotFoundError:
        return {}, Check("missing", "no questions", [f"{config.shown_path(path)} doesn't exist, so there is nothing to "
                                                     f"{to_do}: run `chunkeval filter-qa` first"])
    except (OSError, ValueError, KeyError, TypeError) as e:
        return {}, Check("stale", "can't be read", [f"{config.shown_path(path)} can't be read ({type(e).__name__})"])
    questions = {corpus: by_corpus[corpus] for corpus in cfg.paths.corpora if by_corpus.get(corpus)}
    if not questions:
        return {}, Check("missing", "no questions", [f"{config.shown_path(path)} has no question of "
                                                     f"{', '.join(cfg.paths.corpora)}, so there is nothing to {to_do}"])
    return questions, None


# --------------------------------------------------------------------------------------
# The checks of gen-qa and filter-qa
# --------------------------------------------------------------------------------------

def _record_counts(path: Path) -> Counter:
    """The number of lines per corpus in a JSONL file that may be absent."""
    return Counter(record["corpus"] for record in read_jsonl(path)) if path.exists() else Counter()


def check_gen_qa(cfg: Config, secrets: Secrets) -> Check:
    """Per corpus, against data/qa/raw.provenance.json (`generation.read_provenance`) and the documents
    `generation.select_docs` picks (an item is a document). A corpus is stale when
      - it has records (raw.jsonl, gen_dropped.jsonl) without the provenance file ("not made by this stage") or
        without settings recorded for it;
      - its recorded settings differ from `generation.provenance` (the changed lines are named; `--recreate`
        starts over, as `check_provenance` says); the generator's Ollama digest is part of them, asked for only when
        nothing else differs (see the module docstring);
      - a document it recorded (its text hash is written when the document starts) has another text now
        (`text_sha256`: re-parsed since) or no parsed file: also a recorded document that isn't selected now
        (docs_per_corpus lowered), which `filter-qa` would refuse; such a document is one more item.
    A selected document with no recorded hash is not asked yet: missing, or partial next to done ones. A corpus
    with no records, no hashes and no parsed document is missing.
    Limit: a run stopped in the middle of a document, or units lost to API errors, show nothing here: the
    hash is recorded when a document starts, and the units a document should give need the tokenizer. The stage's
    last-run line shows the stop."""
    from chunkeval.qa import generation

    paths = generation.qa_paths(cfg)
    shown = config.shown_path(paths["provenance"])
    try:
        recorded, hashes = generation.read_provenance(paths["provenance"])
        if not isinstance(recorded, dict) or not isinstance(hashes, dict):
            raise TypeError("the settings or the docs are not a mapping")
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as e:
        return Check("stale", "can't be read", [f"{shown} can't be read ({type(e).__name__})"])
    records: Counter = Counter()
    for name in ("raw", "dropped"):
        try:
            records += _record_counts(paths[name])
        except (OSError, ValueError, KeyError, TypeError) as e:
            return Check("stale", "can't be read", [f"{config.shown_path(paths[name])} can't be read ({type(e).__name__})"])
    session = _session()
    states: set[str] = set()
    details: list[str] = []
    up = total = 0
    for corpus in cfg.paths.corpora:
        parsed_dir = cfg.paths.data_dir / "parsed" / corpus
        done_hashes = {key.split("/", 1)[1]: sha for key, sha in hashes.items() if key.startswith(f"{corpus}/")}
        try:
            docs = {doc.doc_id: doc for doc in generation.select_docs(cfg, corpus, None)}
        except FileNotFoundError:
            docs = {}
        if not (docs or done_hashes or records[corpus]):
            states.add("missing")
            details.append(f"{corpus}: no parsed documents in {config.shown_path(parsed_dir)}: run `chunkeval parse` first")
            continue

        redo = f"start over with `chunkeval gen-qa --corpus {corpus} --recreate`"
        stale: list[str] = []
        unknown: list[str] = []
        settings = recorded.get(corpus)
        if records[corpus] and not paths["provenance"].exists():
            stale.append(f"{corpus}: {_plural(records[corpus], 'Q-A record')} without {paths['provenance'].name} (not "
                         f"made by this stage): {redo}")
        elif records[corpus] and settings is None:
            stale.append(f"{corpus}: {_plural(records[corpus], 'Q-A record')} but no settings recorded for them in "
                         f"{paths['provenance'].name}: {redo}")
        elif settings is not None and not isinstance(settings, dict):
            stale.append(f"{corpus}: its settings in {paths['provenance'].name} can't be read (not a mapping): {redo}")
        elif settings is not None:
            changed = _differences(settings, generation.provenance(cfg, None), "generator")      # all but the digest
            why = None
            if not changed:                  # Ollama is asked only now: a changed setting is stale whatever the digest is
                digest, why = _digest(session, cfg.llm.qa_generator, secrets)
                changed = [] if why else _differences(settings, generation.provenance(cfg, digest), None)
            if changed:
                stale.append(f"{corpus}: records made with other settings ({_named(changed, '; ')}): {redo}")
            elif why:
                unknown.append(f"{corpus}: can't tell whether the generator is the one that made the records: {why}")
        right_settings = not (stale or unknown)            # else none of its documents is up to date

        changed_docs, gone_docs = [], []
        for doc_id, sha in done_hashes.items():
            doc = docs.get(doc_id)
            if doc is None and (parsed_dir / f"{doc_id}.json").exists():
                doc = parsing.load_doc(parsed_dir / f"{doc_id}.json")      # recorded, but not selected now
            if doc is None:
                gone_docs.append(doc_id)
            elif generation.text_sha256(doc) != sha:
                changed_docs.append(doc_id)
        outside = len([d for d in (*changed_docs, *gone_docs) if d not in docs])
        not_asked = [doc_id for doc_id in docs if doc_id not in done_hashes]
        n_docs = len(docs) + outside
        if changed_docs:
            stale.append(_line(corpus, len(changed_docs), n_docs, f"documents re-parsed since their Q-A pairs were made "
                                                                  f"({redo})", changed_docs))
        if gone_docs:
            stale.append(_line(corpus, len(gone_docs), n_docs, f"documents with Q-A records whose parsed file is gone "
                                                               f"({redo})", gone_docs))
        if not_asked:
            details.append(_line(corpus, len(not_asked), n_docs, "documents not asked yet", not_asked))
        details += stale + unknown
        total += n_docs
        states.add("stale" if stale else "unknown" if unknown else
                   "up_to_date" if not not_asked and docs else "partial" if len(not_asked) < len(docs) else "missing")
        if right_settings:
            up += len(docs) - len(not_asked) - len([doc_id for doc_id in changed_docs if doc_id in docs])
    return Check(combine(states), f"{up} of {total} documents", details)


def _pair_prints(path: Path) -> dict[str, dict[str, str]]:
    """corpus -> pair id -> a hash of what the pair holds, for a JSONL file of pairs that may be absent: every field of
    the `QAPair` but `meta["filter"]`, the one thing `filter-qa` adds. The pairs are read through
    `generation.pair_from_record`, as `filter-qa` reads them, so a field an older record lacks counts as its default."""
    from chunkeval.qa import generation

    prints: dict[str, dict[str, str]] = {}
    if path.exists():
        for record in read_jsonl(path):
            pair = dataclasses.asdict(generation.pair_from_record(record))
            pair["meta"].pop("filter", None)
            blob = json.dumps(pair, sort_keys=True, ensure_ascii=False)
            prints.setdefault(pair["corpus"], {})[pair["id"]] = hashlib.sha256(blob.encode("utf-8")).hexdigest()
    return prints


def _filter_settings(cfg: Config, digest: str | None) -> dict[str, Any]:
    """What `filter-qa` would record for a corpus now, with `digest` as the critic's Ollama digest (None for OpenAI)."""
    from chunkeval.qa import filtering

    return filtering.filter_settings(cfg, filtering.critic_settings(cfg, None, ask=lambda base_url, model: digest))


def check_filter_qa(cfg: Config, secrets: Secrets) -> Check:
    """Per corpus, against data/qa/filtered.jsonl, rejected.jsonl and filtered.provenance.json:
      - no line in either file: missing;
      - the record next to them can't be read: stale; no settings recorded for the corpus (true of the finished
        study, which predates the record): unknown, as for `chunk`; otherwise the recorded settings against
        `filtering.filter_settings` now (the changed lines are named): stale when they differ. The critic's Ollama
        digest is part of them, asked for only when nothing else differs (see the module docstring);
      - the pairs of the corpus in raw.jsonl against those in filtered.jsonl and rejected.jsonl: stale when their ids
        differ (`filtering.unfiltered_pairs`, as `carry_over` compares them: `gen-qa` ran since) and also when a pair
        of the same id holds something else (`_pair_prints`: `gen-qa --recreate` with another prompt or model gives
        the same ids, since a unit's id comes from its document, and filtered.jsonl would keep the old questions).
    Stale wins over unknown, as for `chunk`."""
    from chunkeval.qa import filtering, generation

    paths, raw_path = filtering.filter_paths(cfg), generation.qa_paths(cfg)["raw"]
    prints: dict[str, dict[str, dict[str, str]]] = {}
    for name, path in (("raw", raw_path), ("filtered", paths["filtered"]), ("rejected", paths["rejected"])):
        try:
            prints[name] = _pair_prints(path)
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as e:
            return Check("stale", "can't be read", [f"{config.shown_path(path)} can't be read ({type(e).__name__})"])
    done = {corpus: {**prints["filtered"].get(corpus, {}), **prints["rejected"].get(corpus, {})}
            for corpus in prints["filtered"].keys() | prints["rejected"].keys()}
    unfiltered = filtering.unfiltered_pairs({corpus: set(held) for corpus, held in prints["raw"].items()},
                                            {corpus: set(held) for corpus, held in done.items()})
    try:
        recorded = filtering.read_filter_provenance(cfg)
        if not isinstance(recorded, dict):
            raise TypeError("settings_by_corpus is not a mapping")
        unreadable = None
    except (OSError, ValueError, KeyError, TypeError) as e:
        recorded, unreadable = {}, f"{config.shown_path(paths['provenance'])} can't be read ({type(e).__name__})"

    session = _session()
    without_digest = _filter_settings(cfg, None)      # the settings now but for the critic's digest, which Ollama gives
    states: set[str] = set()
    details: list[str] = []
    up = kept = 0
    for corpus in cfg.paths.corpora:
        kept += len(prints["filtered"].get(corpus, ()))
        if not done.get(corpus):
            states.add("missing")
            details.append(f"{corpus}: not filtered yet (no line in {paths['filtered'].name} or {paths['rejected'].name})")
            continue
        stale: list[str] = []
        unknown: list[str] = []
        if unreadable is not None:
            stale.append(f"{corpus}: {unreadable}")
        elif not isinstance(recorded.get(corpus), dict):
            unknown.append(f"{corpus}: nothing recorded how its output was built")
        else:
            changed = _differences(recorded[corpus], without_digest, "critic")
            why = None
            if not changed:                  # Ollama is asked only now: a changed setting is stale whatever the digest is
                digest, why = _digest(session, cfg.llm.qa_critic, secrets)
                changed = [] if why else _differences(recorded[corpus], _filter_settings(cfg, digest), None)
            if changed:
                stale.append(f"{corpus}: made with other settings ({_named(changed, '; ')})")
            elif why:
                unknown.append(f"{corpus}: can't tell whether the critic is the one that filtered it: {why}")
        raw_prints = prints["raw"].get(corpus, {})
        other = sorted(pair_id for pair_id in raw_prints.keys() & done[corpus].keys()
                       if raw_prints[pair_id] != done[corpus][pair_id])
        if corpus in unfiltered or other:
            new, gone = unfiltered.get(corpus, (set(), set()))
            what = []
            if new or gone:
                what.append(f"{_plural(len(new), 'pair')} not filtered and lacks {len(gone)} filtered one(s)")
            if other:
                what.append(f"{len(other)} pair(s) that differ from the filtered one(s) ({_named(other)})")
            stale.append(f"{corpus}: raw.jsonl has {' and '.join(what)}: run `chunkeval filter-qa --corpus {corpus}`")
        details += stale + unknown
        state = "stale" if stale else "unknown" if unknown else "up_to_date"
        states.add(state)
        up += state == "up_to_date"
    return Check(combine(states), f"{up} of {len(cfg.paths.corpora)} corpora, {kept} questions kept", details)


# --------------------------------------------------------------------------------------
# The checks of retrieve, answer and eval
# --------------------------------------------------------------------------------------

def check_retrieve(cfg: Config, secrets: Secrets) -> Check:
    """The retrieval files runs/<run_id>/retrieval/<retriever>/<corpus>_<variant>.jsonl, one per retriever (the
    config's embedders and the two baselines), corpus with questions and variant; and the metrics table
    metrics/retrieval_per_question.parquet (or its .csv), one more item. Weaviate isn't needed.
      - a file: missing without its stored provenance (`retrieval.stored_provenance`); stale when that differs from
        `retrieval.file_provenance` for the chunk file and questions now (the keys that differ are named), can't be
        read, or its chunk file is gone; up to date otherwise;
      - the table: missing when absent; stale when it is strictly older than a retrieval file or provenance file,
        since `retrieve` writes those first and the table last, in one process (the last retrieve didn't finish),
        or when there is no retrieval file behind it."""
    from chunkeval.evaluation import retrieval

    questions, early = _question_set(cfg, "retrieve")
    if early is not None:
        return early
    session = _session()
    retrievers = [*cfg.retrieval.embedders, *retrieval.BASELINES]
    found = _Findings()
    files: list[Path] = []                                       # every retrieval and provenance file there is
    for corpus, pairs in questions.items():
        for _, _, variant in retrieval.variants(cfg):
            try:
                sha, no_chunks = session.chunks_sha256(cfg, corpus, variant), ""
            except (OSError, ValueError, KeyError, TypeError) as e:
                sha, no_chunks = None, ("chunk file is gone" if isinstance(e, FileNotFoundError)
                                        else f"chunk file can't be read ({type(e).__name__})")
            for retriever in retrievers:
                label, path = f"{retriever}/{corpus}", retrieval.retrieval_path(cfg, retriever, corpus, variant)
                files += [p for p in (path, retrieval.provenance_path(path)) if p.exists()]
                try:
                    stored = retrieval.stored_provenance(path)
                except (OSError, ValueError) as e:
                    found.add(label, variant, "stale", f"retrieval files whose provenance can't be read ({type(e).__name__})")
                    continue
                if stored is None:
                    found.add(label, variant, "missing", "retrieval files not made")
                elif not isinstance(stored, dict):
                    found.add(label, variant, "stale", "retrieval files whose provenance can't be read (not a mapping)")
                elif sha is None:
                    found.add(label, variant, "stale", f"retrieval files whose {no_chunks}")
                else:
                    expected = retrieval.file_provenance(cfg, retriever, corpus, variant, sha, pairs)
                    if stored == expected:
                        found.add(label, variant, "up_to_date")
                    else:
                        differs = [key for key in expected if stored.get(key) != expected[key]]
                        differs += [key for key in stored if key not in expected]
                        found.add(label, f"{variant} ({', '.join(differs)} differ)", "stale",
                                  "retrieval files made from other inputs (`retrieve` redoes them)")
    details = found.lines()
    states = found.states
    metrics = cfg.paths.runs_dir / cfg.run_id / "metrics" / "retrieval_per_question.parquet"
    table = _table_path(metrics)
    if table is None:
        states.add("missing")
        details.append(f"{config.shown_path(metrics)} doesn't exist: run `chunkeval retrieve`")
    elif not files:
        states.add("stale")
        details.append(f"{config.shown_path(table)} has no retrieval file behind it: run `chunkeval retrieve`")
    else:
        newer = [f"{p.parent.name}/{p.name}" for p in files if p.stat().st_mtime > table.stat().st_mtime]
        if newer:
            states.add("stale")
            details.append(_line(table.name, len(newer), len(files), "retrieval files newer than it (the last retrieve "
                                 "didn't finish: it writes the table last)", newer))
        else:
            states.add("up_to_date")
    return Check(combine(states), f"{found.up} of {found.total} retrieval files", details)


def check_answer(cfg: Config, secrets: Secrets) -> Check:
    """The answer files runs/<run_id>/answers/<corpus>_<setup>.jsonl, one per corpus with questions and setup
    (`ragas_eval.setups`: the variants and the gold passage). Missing without the file or its provenance. Otherwise
    the rule `eval` applies to it, `ragas_eval.answer_file_problem` (other questions, retrieval, top_k, document
    titles or answer prompt, or another generator: stale, with its reason); then the generator's Ollama digest,
    which `eval` ignores (it needs no Ollama) but `answer` doesn't: a digest that differs is stale, one that can't
    be had is unknown (see the module docstring)."""
    from chunkeval.evaluation import answering, ragas_eval, retrieval

    questions, early = _question_set(cfg, "answer")
    if early is not None:
        return early
    session = _session()
    found = _Findings()
    for corpus, pairs in questions.items():
        current = None                                           # read when a file is there: it reads the parsed titles
        for _, _, setup in ragas_eval.setups(cfg):
            path = answering.answer_path(cfg, corpus, setup)
            try:
                stored = retrieval.stored_provenance(path)
                if stored is None:
                    found.add(corpus, setup, "missing", "answer files not made")
                    continue
                current = current or ragas_eval.answer_inputs(cfg, corpus, pairs)
                sha = None if setup == answering.GOLD_PASSAGE else session.chunks_sha256(cfg, corpus, setup)
                problem = ragas_eval.answer_file_problem(cfg, corpus, setup, stored, current, sha)
            except FileNotFoundError:
                found.add(corpus, setup, "stale", "answer files whose chunk file is gone")
                continue
            except (OSError, ValueError, KeyError, TypeError, AttributeError) as e:
                found.add(corpus, setup, "stale", f"answer files whose provenance, chunk file or parsed titles can't be read ({type(e).__name__})")
                continue
            if problem:
                found.add(corpus, setup, "stale", f"answer files out of date ({problem}: `chunkeval answer` redoes them)")
                continue
            digest, why = _digest(session, cfg.llm.rag_generator, secrets)
            if why:
                found.add(corpus, setup, "unknown", f"answer files whose generator's digest can't be checked ({why})")
            elif stored["generator"].get("digest") != digest:
                found.add(corpus, setup, "stale", "answer files made by another build of the generator model (its Ollama "
                          "digest differs: `chunkeval answer` asks again)")
            else:
                found.add(corpus, setup, "up_to_date")
    return Check(combine(found.states), f"{found.up} of {found.total} answer files", found.lines())


def _scored_rows(path: Path) -> dict[str, set[tuple[str, str]]]:
    """The (question_id, setup) of each corpus's rows in the Ragas table, reading only the columns of its key."""
    import pandas as pd
    from chunkeval.evaluation.ragas_eval import ROW_KEY

    table = pd.read_parquet(path, columns=ROW_KEY) if path.suffix == ".parquet" else pd.read_csv(path, usecols=ROW_KEY)
    rows: dict[str, set[tuple[str, str]]] = {}
    for question_id, corpus, setup in table[ROW_KEY].itertuples(index=False):
        rows.setdefault(corpus, set()).add((question_id, setup))
    return rows


def _read_details(path: Path) -> dict[tuple[str, str, str], dict[str, Any]] | str:
    """details.jsonl by (question_id, corpus, setup), or why it can't be used."""
    if not path.exists():
        return f"{config.shown_path(path)} doesn't exist"
    try:
        return {(d["question_id"], d["corpus"], d["setup"]): d for d in read_jsonl(path)}
    except (OSError, ValueError, KeyError, TypeError) as e:
        return f"{config.shown_path(path)} can't be read ({type(e).__name__})"


class _Unjudged(Exception):
    """The judge probe can't be made: the state of the corpora that need it (stale or unknown), and why."""

    def __init__(self, state: str, why: str) -> None:
        super().__init__(why)
        self.state, self.why = state, why


def _judge_cache(cfg: Config, secrets: Secrets, session: _Session) -> tuple[dict[str, Any], dict[str, Any]]:
    """(the judge's settings, the judge cache by key) for the probe, the way `ragas_eval.run` reads them: the cache
    is read once, whole. `_Unjudged` when an Ollama judge's digest can't be had (unknown) or the cache can't be read
    (stale). Never builds a `Judge` or a client."""
    from chunkeval.evaluation import ragas_eval

    digest, why = _digest(session, cfg.llm.judge, secrets)
    if why:
        raise _Unjudged("unknown", f"the judge's digest can't be had, so its calls can't be looked up: {why}")
    settings = ragas_eval.judge_settings(cfg, secrets, ask=lambda base_url, model: digest)
    path = ragas_eval.ragas_cache_path(cfg)
    try:
        return settings, ({r["key"]: r for r in read_jsonl(path)} if path.exists() else {})
    except (OSError, ValueError, KeyError, TypeError) as e:
        raise _Unjudged("stale", f"the judge cache {config.shown_path(path)} can't be read ({type(e).__name__})") from e


def _canonical(line: Any) -> str:
    return json.dumps(line, sort_keys=True, ensure_ascii=False)


def check_eval(cfg: Config, secrets: Secrets) -> Check:
    """The Ragas table runs/<run_id>/ragas/per_question.parquet (or .csv), per corpus with questions, reading only the
    columns of its key. It never judges the rows: the finished study's 7000 rows take 12 s even from the cache, and a
    table left by an `eval` that paid and crashed before writing would still not show. Per corpus:
      - no table, or no rows of the corpus in it: missing;
      - `ragas_eval.load_corpus_answers` raises (the answer files are stale) while the table has rows: stale;
      - the rows against `ragas_eval.sample_rows` for ragas.sample_per_corpus: equal, go on; exactly the sample of
        N questions when ragas_summary.json records `eval --pilot N` (which applies only to the corpora given to
        `--corpus`, so another corpus can still hold the full sample): partial; anything else is stale, also a
        table of a smaller sample size that no pilot made, which `chunkeval report` refuses (`check_ragas` reads
        the same record). A ragas_summary.json that can't be read makes the stage stale; one that is missing
        records no pilot;
      - ragas/details.jsonl must be there, readable, and hold for every row of the corpus a line with the question,
        reference, response and chunk ids of the question and answer now (else rows were scored on other ones: stale);
      - the judge probe: for the first row of each setup the line of details.jsonl is made again from the judge cache
        alone (`CachedJudge`, with `ragas_eval.judge_settings`, which are part of every call's key, so one row per
        setup shows a changed setting) and compared with the stored one: a call the cache lacks, or another line, is
        stale (`eval` would pay for it). A judge on Ollama needs its digest: unknown without it (the module
        docstring).
    Never constructs a `Judge` or a judge client: no network."""
    from chunkeval.evaluation import ragas_eval

    questions, early = _question_set(cfg, "evaluate")
    if early is not None:
        return early
    session = _session()
    all_setups = ragas_eval.setups(cfg)
    n = cfg.ragas.sample_per_corpus
    total = sum(len(all_setups) * min(n, len(pairs)) for pairs in questions.values())
    ragas_dir = cfg.paths.runs_dir / cfg.run_id / "ragas"
    table = _table_path(ragas_dir / "per_question.parquet")
    if table is None:
        return Check("missing", f"0 of {total} rows", [f"{config.shown_path(ragas_dir / 'per_question.parquet')} doesn't "
                                                       "exist: run `chunkeval eval`"])
    try:
        scored = _scored_rows(table)
    except (OSError, ValueError, KeyError, TypeError) as e:
        return Check("stale", f"0 of {total} rows", [f"{config.shown_path(table)} can't be read ({type(e).__name__})"])

    states: set[str] = set()
    details: list[str] = []
    up = 0
    summary_path = cfg.paths.runs_dir / cfg.run_id / "ragas_summary.json"
    recorded_pilot = None                         # the N of the `eval --pilot N` that wrote the table, if one did
    if summary_path.exists():
        try:
            recorded_pilot = json.loads(summary_path.read_text(encoding="utf-8")).get("pilot")
            if recorded_pilot is not None and (not isinstance(recorded_pilot, int) or isinstance(recorded_pilot, bool)):
                raise TypeError("pilot is not a number")
        # Bad JSON or a non-mapping stops `analysis.inputs` too; it takes a `pilot` that is no number as a pilot and
        # goes on, which status deliberately doesn't.
        except (OSError, ValueError, AttributeError, TypeError) as e:
            recorded_pilot = None
            states.add("stale")
            details.append(f"{config.shown_path(summary_path)} can't be read ({type(e).__name__}): run `chunkeval eval`")
    lines = judge_cache = None                    # details.jsonl and the judge's cache, read at the first corpus that needs them
    for corpus, pairs in questions.items():
        rows = scored.get(corpus)
        if not rows:
            states.add("missing")
            details.append(f"{corpus}: no rows in {table.name}: run `chunkeval eval`")
            continue
        try:
            answers = ragas_eval.load_corpus_answers(cfg, corpus, pairs)
            sample = ragas_eval.sample_rows(cfg, pairs, answers, n)
            pilot = None
            if rows != {(qa.id, a.setup) for qa, a in sample}:
                if recorded_pilot and recorded_pilot < n:
                    pilot_sample = ragas_eval.sample_rows(cfg, pairs, answers, recorded_pilot)
                    if rows == {(qa.id, a.setup) for qa, a in pilot_sample}:
                        pilot, sample = recorded_pilot, pilot_sample
                if pilot is None:
                    states.add("stale")
                    details.append(f"{corpus}: the {len(rows)} rows in {table.name} aren't the current Ragas sample "
                                   f"(ragas.sample_per_corpus {n}): run `chunkeval eval`")
                    continue
        except (RuntimeError, OSError, ValueError, KeyError, TypeError, AttributeError) as e:
            states.add("stale")
            details.append(f"{corpus}: the table has rows, but " + (str(e) if isinstance(e, (RuntimeError, FileNotFoundError))
                                                                    else progress.error_text(e)))
            continue

        if lines is None:
            lines = _read_details(ragas_dir / "details.jsonl")
        if isinstance(lines, str):
            states.add("stale")
            details.append(f"{corpus}: {lines}: run `chunkeval eval`")
            continue
        other = 0
        for qa, a in sample:
            line = lines.get((qa.id, corpus, a.setup))
            current = {"question": qa.question, "reference": qa.answer, "response": a.response, "chunk_ids": a.chunk_ids}
            other += line is None or any(line.get(key) != value for key, value in current.items())
        if other:
            states.add("stale")
            details.append(f"{corpus}: {_plural(other, 'row')} scored on other answers or questions, or missing from "
                           f"details.jsonl: run `chunkeval eval`")
            continue

        first: dict[str, tuple[Any, Any]] = {}
        for qa, a in sample:
            first.setdefault(a.setup, (qa, a))
        if judge_cache is None:
            try:
                judge_cache = _judge_cache(cfg, secrets, session)
            except _Unjudged as e:
                judge_cache = e
        if isinstance(judge_cache, _Unjudged):
            states.add(judge_cache.state)
            details.append(f"{corpus}: {judge_cache.why}")
            continue
        settings, cache = judge_cache
        changed = []
        for setup, (qa, a) in first.items():
            judge = ragas_eval.CachedJudge(cache, settings)
            judged = asyncio.run(ragas_eval.judge_rows(judge, [(qa, a)]))[0]
            if judge.missing or _canonical(ragas_eval.details(qa, a, judged)) != _canonical(lines[(qa.id, corpus, setup)]):
                changed.append(setup)
        if changed:
            states.add("stale")
            details.append(_line(corpus, len(changed), len(first), "setups scored with other judge settings or calls than "
                                 "the cache holds now (`chunkeval eval` would re-score: check `eval --dry-run` first)",
                                 changed))
            continue
        if pilot is None:
            states.add("up_to_date")
            up += len(sample)
        else:
            states.add("partial")
            details.append(f"{corpus}: a pilot of {pilot} questions (`eval --pilot {pilot}`): run `chunkeval eval` without "
                           f"--pilot for the sample of {min(n, len(pairs))}")
    return Check(combine(states), f"{up} of {total} rows", details)


# --------------------------------------------------------------------------------------
# The check of report
# --------------------------------------------------------------------------------------

def _report_inputs(cfg: Config) -> tuple[list[Path], list[Path]]:
    """(the files the report reads and needs, the files it reads when they are there), as `analysis.run` reads
    them: analysis/__init__.py's docstring, and `inputs.load_inputs`, `views.question_set`, `views.chunk_sizes`,
    `views.costs` and `report.question_settings` / `report.run_record`. Not the parsed documents, which the report
    only counts, and not an upstream stage's own outputs it doesn't read."""
    from chunkeval.evaluation import answering, retrieval
    from chunkeval.qa import filtering, generation

    run = cfg.paths.runs_dir / cfg.run_id
    qa, filtered = generation.qa_paths(cfg), filtering.filter_paths(cfg)
    try:
        corpora = list(retrieval.load_questions(cfg))
        corpora = [c for c in cfg.paths.corpora if c in corpora]
    except (OSError, ValueError, KeyError, TypeError):
        corpora = []                               # no question set: filtered.jsonl itself is the missing input
    needed = [filtered["filtered"]]
    metrics = run / "metrics" / "retrieval_per_question.parquet"
    needed.append(_table_path(metrics) or metrics)
    for corpus in corpora:
        for _, _, variant in retrieval.variants(cfg):
            needed.append(cfg.paths.data_dir / "chunks" / corpus / f"{variant}.jsonl")
            path = retrieval.retrieval_path(cfg, cfg.embedding.primary, corpus, variant)
            needed += [path, retrieval.provenance_path(path)]
    ragas = _table_path(run / "ragas" / "per_question.parquet")
    if ragas is not None:
        needed.append(run / "ragas" / "details.jsonl")
    optional = [qa["provenance"], filtered["provenance"], run / "ragas_summary.json", run / "ragas" / "cost.json",
                run / "answer_summary.json", run / "gen_qa_summary.json", run / "filter_qa_summary.json"]
    if ragas is not None:
        optional.append(ragas)
    optional += [cfg.paths.data_dir / "chunks" / corpus / "_size_stats.json" for corpus in corpora]
    if corpora:
        optional.append(retrieval.provenance_path(answering.answer_path(cfg, corpora[0], answering.GOLD_PASSAGE)))
    return needed, optional


def check_report(cfg: Config, secrets: Secrets) -> Check:
    """The newest report, runs/<run_id>/reports/latest (a link to a folder named by the time; the `.tmp` folder of a
    report being written is never looked at). Missing when the link is absent or points to a folder that is gone.
    Its time is that of `latest/report.md`, the last file `report` writes before it renames the folder into place:
    stale without it, when a file the report needs is gone (the retrieval table, filtered.jsonl, ...), or when any
    input is strictly newer than it (named, at most SHOWN). The inputs are `_report_inputs`: the optional ones, such
    as the Ragas files before `eval`, count only when they are there. It doesn't judge the upstream stages: each has
    its own line."""
    latest = cfg.paths.runs_dir / cfg.run_id / "reports" / "latest"
    if not latest.exists():                                      # `exists` follows the link: a dangling one is absent
        why = "points to a folder that is gone" if latest.is_symlink() else "doesn't exist"
        return Check("missing", "no report", [f"{config.shown_path(latest)} {why}: run `chunkeval report`"])
    summary = f"latest: {latest.resolve().name}"
    report = latest / "report.md"
    if not report.exists():
        return Check("stale", summary, [f"{config.shown_path(report)} doesn't exist, which the report writes last: "
                                        "run `chunkeval report`"])
    needed, optional = _report_inputs(cfg)
    gone = [config.shown_path(p) for p in needed if not p.exists()]
    made = report.stat().st_mtime
    newer = [config.shown_path(p) for p in (*needed, *optional) if p.exists() and p.stat().st_mtime > made]
    details = []
    if gone:
        details.append(f"{_plural(len(gone), 'input')} the report needs gone: {_named(gone)}: run `chunkeval report` "
                       "after the stage that makes them")
    if newer:
        details.append(f"{_plural(len(newer), 'input')} newer than {report.name}: {_named(newer)}: run `chunkeval report`")
    return Check("stale" if details else "up_to_date", summary, details)


# Every stage's check, in pipeline order (the order of cli.STAGES). A stage gets its entry here when its check exists.
CHECKS: dict[str, Callable[[Config, Secrets], Check]] = {
    "parse": check_parse,
    "audit": check_audit,
    "chunk": check_chunk,
    "embed": check_embed,
    "index": check_index,
    "gen-qa": check_gen_qa,
    "filter-qa": check_filter_qa,
    "retrieve": check_retrieve,
    "answer": check_answer,
    "eval": check_eval,
    "report": check_report,
}


# --------------------------------------------------------------------------------------
# The report
# --------------------------------------------------------------------------------------

def run_check(stage: str, check: Callable[[Config, Secrets], Check], cfg: Config, secrets: Secrets) -> Check:
    """One stage's check. One that raises makes the stage `unknown`, with "<ExceptionType>: <message>" as its
    detail, and the traceback goes to the log at debug level: status never stops for one stage."""
    try:
        return check(cfg, secrets)
    except Exception as e:
        log.debug("status: the check of %s failed", stage, exc_info=True)
        return _unchecked(progress.error_text(e))


def _read(warnings: list[str], what: str, default: Any, function: Callable[..., Any], *args: Any) -> Any:
    """`function(*args)`, or `default` with a line in `warnings` when it fails: a file a running stage is writing
    can't be read now, and the rest of the report is still worth having. The field then keeps its default, which is
    also what "nothing there" looks like, so the warning is what tells the two apart."""
    try:
        return function(*args)
    except Exception as e:
        warnings.append(f"can't read {what}: {progress.error_text(e)}")
        log.debug("status: reading %s failed", what, exc_info=True)
        return default


def _running(cfg: Config) -> dict[str, Any] | None:
    """Who holds the lock now, under any run_id: the lock's details, `{}` when it is held and the details can't be
    read, None when nobody holds it."""
    held, details = lock.probe(cfg)
    if not held:
        return None
    return {key: details[key] for key in LOCK_KEYS} if details is not None else {}


def _unreadable_record(cfg: Config, stage: str) -> str | None:
    """Why the stage's progress file can't be used, or None when there is no such file. `progress.read` gives None
    both for a stage that never ran and for a file that is there but can't be read (cut off, not a JSON object, no
    permission), and never raises for its own file: so when it gives None, the file is looked at here. Reads only."""
    path = progress.stage_file(cfg, stage)
    shown = config.shown_path(path)
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, NotADirectoryError):          # no file, or no stages/ folder: it never ran
        return None
    except OSError as e:
        return f"{shown} can't be read ({progress.error_text(e)})"
    except ValueError as e:                                  # not JSON, or not UTF-8
        return f"{shown} can't be parsed ({progress.error_text(e)})"
    if not isinstance(record, dict):
        return f"{shown} isn't a JSON object (it holds a {type(record).__name__})"
    return None


def _last_run(warnings: list[str], cfg: Config, stage: str) -> dict[str, Any] | None:
    """`progress.read`, with a line in `warnings` when the stage's file is there and it still gives None."""
    record = _read(warnings, f"the last run of {stage}", None, progress.read, cfg, stage)
    if record is None:
        why = _read(warnings, f"the last run of {stage}", None, _unreadable_record, cfg, stage)
        if why:
            warnings.append(f"can't read the last run of {stage}: {why}")
    return record


def _config_changes(cfg: Config) -> list[str] | None:
    """How the config differs from the run's config.yaml ("key: old -> new"), None when the run has none."""
    diff = config.check_config(cfg)
    return None if diff is None else diff.changed


def collect(cfg: Config, secrets: Secrets, config_file: str | Path, now: datetime | None = None) -> dict[str, Any]:
    """The whole report, ready for `json.dumps` (the field names are the UI's: keep them). `config_file`: the
    `--config` as given, shown relative to the repo root when it is under it. `warnings`: one line for each
    run-level read that failed (the lock, the run's config.yaml, a stage's last run: a progress file that is there
    and can't be read, or `progress.read` failing on the lock), whose field is then null."""
    path = Path(config_file)
    warnings: list[str] = []
    stages = []
    token = _SESSION.set(_Session())                    # what the checks share, gone when this returns
    try:
        for stage, check in CHECKS.items():
            found = run_check(stage, check, cfg, secrets)
            stages.append({"stage": stage, "state": found.state, "summary": found.summary, "details": found.details,
                           "last_run": _last_run(warnings, cfg, stage)})
    finally:
        _SESSION.reset(token)
    return {
        "run_id": cfg.run_id,
        "config": config.shown_path(path if path.is_absolute() else REPO_ROOT / path),
        "data_dir": config.shown_path(cfg.paths.data_dir),
        "checked": (now or datetime.now()).isoformat(timespec="seconds"),
        "running": _read(warnings, "the lock", None, _running, cfg),
        "config_changes": _read(warnings, "the run's config.yaml", None, _config_changes, cfg),
        "warnings": warnings,
        "stages": stages,
    }


# --------------------------------------------------------------------------------------
# The text
# --------------------------------------------------------------------------------------

def _minute(stamp: Any) -> str:
    """"2026-12-14T10:02:03" as "2026-12-14 10:02"."""
    return str(stamp)[:16].replace("T", " ")


def time_left(record: dict[str, Any], now: datetime) -> float | None:
    """Seconds left in the record's step, as core/progress.py defines it: (now - step_started) / (done - skipped) *
    (total - done), and only once a unit with work is done (done > skipped). None while that isn't known."""
    try:
        done, skipped, total = record["done"], record["skipped"], record["total"]
        elapsed = (now - datetime.fromisoformat(record["step_started"])).total_seconds()
        if not done > skipped:
            return None
        left = max(0.0, elapsed) / (done - skipped) * max(0, total - done)
    except (KeyError, TypeError, ValueError, OverflowError, ZeroDivisionError):    # a record of the wrong types
        return None
    return left if math.isfinite(left) else None


def last_run_text(record: dict[str, Any], now: datetime) -> str:
    """The stage's last invocation, from its progress record, on one line."""
    status = record.get("status")
    if status == "running":
        text = f"running since {_minute(record.get('started'))}"
        if record.get("step"):
            done, total = record.get("done", 0), record.get("total", 0)
            left = time_left(record, now)
            text += (f", {record['step']} {done}/{total}, "
                     + (f"~{progress.format_duration(left)} left" if left is not None else "time left not known yet"))
        return text
    ended = record.get("ended")             # None for a stage that was killed: its file was never closed
    text = f"{status} {_minute(ended)}" if ended else f"{status}, last written {_minute(record.get('updated'))}"
    if status == "done":
        try:
            took = datetime.fromisoformat(record["ended"]) - datetime.fromisoformat(record["started"])
            text += f", took {progress.format_duration(took.total_seconds())}"
        except (KeyError, TypeError, ValueError):
            pass
    elif record.get("error"):
        first, *more = str(record["error"]).splitlines() or [""]
        text += f": {first[:150]}{'…' if more or len(first) > 150 else ''}"
    return text


def render(report: dict[str, Any], now: datetime | None = None) -> str:
    """The report as plain text: the run, who is running, the config changes, then a line per stage with its
    details and last run indented under it."""
    now = now or datetime.now()
    lines = [f"run {report['run_id']}, config {report['config']}, data {report['data_dir']}, "
             f"checked {_minute(report['checked'])}"]
    running = report["running"]
    if running:
        lines.append(f"running now: stage {running['stage']} of run {running['run_id']} "
                     f"(started {running['started']}, process {running['pid']})")
    elif running is not None:
        lines.append("running now: a stage (its details can't be read from the lock file)")
    if report["config_changes"]:
        lines.append(f"the config differs from the one run {report['run_id']} recorded:")
        lines += [f"    {change}" for change in report["config_changes"]]
    lines += [f"warning: {warning}" for warning in report["warnings"]]
    width = max((len(s["stage"]) for s in report["stages"]), default=0)
    for s in report["stages"]:
        lines.append(f"{s['stage']:<{width}}  {STATE_TEXT[s['state']]:<10}  {s['summary']}")
        lines += [f"    {detail}" for detail in s["details"]]
        last = s["last_run"]
        lines.append("    last run: " + (last_run_text(last, now) if last else "none recorded"))
    return "\n".join(lines)
