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
The heavy stage modules (indexing, which imports weaviate) are imported inside the check that needs them.

Reads:  data/ (parsed, chunks, embeddings), runs/<run_id>/ (audit.json, config.yaml, stages/*.json, .lock),
        the PDFs of every corpus, and Weaviate (the collections' descriptions only)
Writes: nothing
Used by: cli.py
"""
from __future__ import annotations

import json
import logging
import math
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


# Every stage's check, in pipeline order (the order of cli.STAGES). A stage gets its entry here when its check exists.
CHECKS: dict[str, Callable[[Config, Secrets], Check]] = {
    "parse": check_parse,
    "audit": check_audit,
    "chunk": check_chunk,
    "embed": check_embed,
    "index": check_index,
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
    for stage, check in CHECKS.items():
        found = run_check(stage, check, cfg, secrets)
        stages.append({"stage": stage, "state": found.state, "summary": found.summary, "details": found.details,
                       "last_run": _last_run(warnings, cfg, stage)})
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
