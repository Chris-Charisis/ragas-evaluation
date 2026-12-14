"""status.py and `chunkeval status`: which stages are missing, partial, up to date, stale or unknown.

Offline, everything in `tmp_path`: the PDFs, the data and runs folders and the config file are built there, and the
checks read only those. Stages aren't run: the files they would write are built directly (the parsed JSONs with the
meta `parsing._is_up_to_date` checks, chunk files with their record, vectors from a fake embedder, a `audit.json`).
File times are set with `os.utime`, never with a sleep. Weaviate is a fake client, or a `connect` that fails.
"""
import json
import os
import subprocess
import sys
import zlib
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml
from pydantic import ValidationError

from chunkeval import cli, status
from chunkeval.core import config as config_module
from chunkeval.core import data_record, progress
from chunkeval.core.config import Secrets, load_config
from chunkeval.core.lock import stage_lock
from chunkeval.core.store import write_json, write_jsonl
from chunkeval.corpus import embedding, indexing, parsing
from chunkeval.corpus.chunking.base import Chunk, load_chunks

BASE = 1_700_000_000               # an arbitrary time in the past: files are placed at BASE + an offset in seconds
KEY = Secrets(weaviate_api_key="key")


def at(path: Path, offset: float) -> Path:
    os.utime(path, (BASE + offset, BASE + offset))
    return path


def doc_ids(corpus: str) -> list[str]:
    return [f"{corpus}_1", f"{corpus}_2"]


# --- a workspace in tmp_path --------------------------------------------------------------------------

@pytest.fixture
def config_file(tmp_path, raw_config) -> Path:
    """The default config as a file for `--config`, with everything it reads in tmp_path: the data and runs
    folders, the shared caches and the PDF folders (two fake PDFs per corpus), and a small grid of two chunk
    variants (the fixed-size method, with and without overlap)."""
    pdfs = {corpus: tmp_path / "pdfs" / corpus for corpus in raw_config["paths"]["corpora"]}
    raw_config["chunking"]["methods"] = ["character"]          # two variants: character_no_overlap, character_overlap
    raw_config["paths"].update(data_dir=str(tmp_path / "data"), runs_dir=str(tmp_path / "runs"),
                               llm_cache_dir=str(tmp_path / "llm_cache"), corpora={c: str(p) for c, p in pdfs.items()})
    for corpus, folder in pdfs.items():
        folder.mkdir(parents=True)
        for doc in doc_ids(corpus):
            (folder / f"{doc}.pdf").write_bytes(f"%PDF {doc}".encode())
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(raw_config), encoding="utf-8")
    return path


@pytest.fixture
def ws(config_file):
    """The config of `config_file`."""
    return load_config(config_file)


@pytest.fixture(autouse=True)
def weaviate_down(monkeypatch):
    """No test reaches a real Weaviate: with a key set (a made-up one, so a .env isn't read for it), `connect` fails
    as it does when the container is stopped. A test that wants a server replaces `indexing.connect`."""
    monkeypatch.setenv("WEAVIATE_API_KEY", "key")

    def refuse(cfg, api_key):
        raise RuntimeError("Weaviate not reachable at localhost:8080 (gRPC 50051); start it with `docker compose up -d`")
    monkeypatch.setattr(indexing, "connect", refuse)


def pdf_of(cfg, corpus: str, doc: str) -> Path:
    return cfg.paths.corpora[corpus] / f"{doc}.pdf"


def parsed_meta(cfg, corpus: str, doc: str) -> dict:
    """The meta `parsing._is_up_to_date` compares: what `parse_pdf` would record for this PDF under this config."""
    rule = cfg.parsing.body.get(corpus)
    return {"pdf_md5": parsing._md5(pdf_of(cfg, corpus, doc)),
            "text_layer": {"auto": {"replacement_char_ratio": 0.0, "repeated_paragraph_ratio": 0.0}},
            "parser_version": parsing.PARSER_VERSION, "parser": parsing._parser_name(),
            "include_labels": sorted(cfg.parsing.include_labels), "heading_levels": cfg.parsing.heading_levels,
            "body_rule": rule.model_dump() if rule else None,
            "title_override": parsing.title_overrides(cfg).get((corpus, doc)), "ocr": "auto"}


def parsed_path(cfg, corpus: str, doc: str) -> Path:
    return cfg.paths.data_dir / "parsed" / corpus / f"{doc}.json"


def parse_doc(cfg, corpus: str, doc: str, offset: float = 0) -> Path:
    path = write_json(parsed_path(cfg, corpus, doc), {"meta": parsed_meta(cfg, corpus, doc)})
    assert parsing._is_up_to_date(path, corpus, cfg, pdf_of(cfg, corpus, doc))       # the helper stays honest
    return at(path, offset)


def chunk_path(cfg, corpus: str, variant: str) -> Path:
    return cfg.paths.data_dir / "chunks" / corpus / f"{variant}.jsonl"


def chunk_docs(cfg, corpus: str, variant: str, docs: list[str], offset: float = 0) -> Path:
    method, _, overlap = variant.partition("_")
    write_jsonl(chunk_path(cfg, corpus, variant),
                [Chunk(chunk_id=f"{doc}:{variant}:0", doc_id=doc, corpus=corpus, method=method,
                       overlap=overlap == "overlap", start=0, end=20, text=f"The text of {doc}.", n_tokens=5)
                 for doc in docs])
    return at(chunk_path(cfg, corpus, variant), offset)


def record_chunks(cfg, corpus: str, offset: float = 90) -> None:
    """The record `chunk` writes before its first variant: a little before the chunk files (time 100)."""
    at(data_record.write_record(cfg.paths.data_dir / "chunks" / corpus, cfg), offset)


def chunk_stats(cfg, corpus: str, offset: float = 100) -> None:
    """`_size_stats.json`, which a finished `chunk` run writes after every variant."""
    at(write_json(cfg.paths.data_dir / "chunks" / corpus / "_size_stats.json", {}), offset)


class FakeEmbedder:
    """What `embed_chunk_file` needs from an Embedder: a unit vector per text from its hash, no GPU."""

    def __init__(self, spec):
        self.spec = spec

    def encode_documents(self, texts, batch_size):
        rows = [np.random.default_rng(zlib.crc32(f"{self.spec.name}|{t}".encode())).standard_normal(self.spec.dim)
                for t in texts]
        vectors = np.array(rows, dtype=np.float32).reshape(len(texts), self.spec.dim)
        return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


def embed(cfg, embedder: str, corpus: str, variant: str) -> Path:
    npy = embedding.cache_path(cfg, embedder, corpus, variant)
    embedding.embed_chunk_file(chunk_path(cfg, corpus, variant), FakeEmbedder(embedding.load_specs(cfg)[embedder]),
                               npy, 8)
    return npy


def audit_path(cfg) -> Path:
    return cfg.paths.runs_dir / cfg.run_id / "audit.json"


def write_audit(cfg, corpora: list[str] | None = None, offset: float = 100) -> Path:
    corpora = list(cfg.paths.corpora) if corpora is None else corpora
    path = write_json(audit_path(cfg), {"corpora": corpora, "per_doc": {f"{c}/{d}": {} for c in corpora
                                                                          for d in doc_ids(c)}})
    return at(path, offset)


def healthy(cfg) -> None:
    """Everything the first five stages leave, up to date: parsed documents (time 0), the chunks of a finished run
    (the record at 90, the files and `_size_stats.json` at 100), vectors from both embedders, the audit (time 200)."""
    for corpus in cfg.paths.corpora:
        for doc in doc_ids(corpus):
            parse_doc(cfg, corpus, doc)
        for variant in embedding.variants(cfg):
            chunk_docs(cfg, corpus, variant, doc_ids(corpus), offset=100)
            for name in [cfg.embedding.primary, *cfg.embedding.secondary]:
                embed(cfg, name, corpus, variant)
        record_chunks(cfg, corpus)
        chunk_stats(cfg, corpus)
    write_audit(cfg, offset=200)


def check(cfg, stage: str, secrets: Secrets = KEY) -> status.Check:
    return status.CHECKS[stage](cfg, secrets)


# --- the states of a stage ---------------------------------------------------------------------------

@pytest.mark.parametrize("states, expected", [
    ([], "missing"),
    (["up_to_date"], "up_to_date"), (["up_to_date", "up_to_date"], "up_to_date"),
    (["missing"], "missing"), (["missing", "missing"], "missing"),
    (["up_to_date", "missing"], "partial"), (["partial"], "partial"), (["partial", "missing"], "partial"),
    (["stale"], "stale"), (["up_to_date", "stale", "missing", "unknown"], "stale"),
    (["unknown"], "unknown"), (["up_to_date", "unknown"], "unknown"), (["missing", "unknown"], "unknown"),
])
def test_a_stage_state_comes_from_the_states_of_its_items(states, expected):
    assert status.combine(states) == expected


def test_the_checks_are_registered_in_pipeline_order():
    """Part 2 adds entries: they must stay in the order of `cli.STAGES`, which is the pipeline's. `status` is no
    stage."""
    assert list(status.CHECKS) == [name for name in cli.STAGES if name in status.CHECKS]
    assert "status" not in cli.STAGES and list(status.CHECKS)[:5] == ["parse", "audit", "chunk", "embed", "index"]


# --- parse -------------------------------------------------------------------------------------------

def test_parse_is_missing_without_parsed_documents(ws):
    found = check(ws, "parse")
    assert (found.state, found.summary) == ("missing", "0 of 4 documents")
    assert found.details == ["papers: 2 of 2 PDFs not parsed: papers_1.pdf, papers_2.pdf",
                             "reports: 2 of 2 PDFs not parsed: reports_1.pdf, reports_2.pdf"]


def test_parse_is_up_to_date_when_every_document_is(ws):
    for corpus in ws.paths.corpora:
        for doc in doc_ids(corpus):
            parse_doc(ws, corpus, doc)
    assert check(ws, "parse") == ("up_to_date", "4 of 4 documents", [])


def test_parse_is_partial_when_some_documents_are_missing(ws):
    parse_doc(ws, "papers", "papers_1")
    found = check(ws, "parse")
    assert (found.state, found.summary) == ("partial", "1 of 4 documents")
    assert found.details[0] == "papers: 1 of 2 PDFs not parsed: papers_2.pdf"


def test_parse_names_at_most_five_documents(ws):
    folder = ws.paths.corpora["papers"]
    for n in range(3, 11):
        (folder / f"papers_{n}.pdf").write_bytes(b"%PDF")
    line = check(ws, "parse").details[0]
    assert line == ("papers: 10 of 10 PDFs not parsed: papers_1.pdf, papers_10.pdf, papers_2.pdf, papers_3.pdf, "
                    "papers_4.pdf, …")


def test_parse_is_stale_when_the_pdf_changed(ws):
    """The document was parsed from another file: its MD5 differs."""
    for doc in doc_ids("papers"):
        parse_doc(ws, "papers", doc)
    pdf_of(ws, "papers", "papers_2").write_bytes(b"%PDF a new version")
    found = check(ws, "parse")
    assert (found.state, found.summary) == ("stale", "1 of 4 documents")
    assert found.details[0].startswith("papers: 1 of 2 parsed documents out of date") and "papers_2.pdf" in found.details[0]


def test_parse_is_stale_when_a_setting_that_decides_the_document_changed(ws):
    for doc in doc_ids("papers"):
        parse_doc(ws, "papers", doc)
    ws.parsing.heading_levels = "flat" if ws.parsing.heading_levels != "flat" else "numbering"
    assert check(ws, "parse").state == "stale"


def test_parse_is_stale_rather_than_partial_when_something_is_stale_and_something_missing(ws):
    parse_doc(ws, "papers", "papers_1")
    pdf_of(ws, "papers", "papers_1").write_bytes(b"%PDF changed")
    assert check(ws, "parse").state == "stale"


def test_parse_is_stale_for_a_document_whose_pdf_is_gone(ws):
    """`parse` deletes such a JSON, so it isn't up to date: it is one more document, counted and named."""
    for corpus in ws.paths.corpora:
        for doc in doc_ids(corpus):
            parse_doc(ws, corpus, doc)
    write_json(parsed_path(ws, "papers", "papers_9"), {"meta": {}})
    found = check(ws, "parse")
    assert (found.state, found.summary) == ("stale", "4 of 5 documents")
    assert found.details == ["papers: 1 parsed document without a PDF, which parse deletes: papers_9.json"]


@pytest.mark.parametrize("how, line", [("no folder", "PDF folder {} not found"), ("no PDFs", "no PDFs in {}")])
def test_parse_counts_a_corpus_without_pdfs_as_missing(ws, how, line):
    for doc in doc_ids("papers"):
        parse_doc(ws, "papers", doc)
    folder = ws.paths.corpora["reports"]
    for pdf in folder.iterdir():
        pdf.unlink()
    if how == "no folder":
        folder.rmdir()
    found = check(ws, "parse")
    assert (found.state, found.summary) == ("partial", "2 of 2 documents")
    assert found.details == [f"reports: {line.format(config_module.shown_path(folder))}"]


def test_parse_names_the_pdfs_that_failed_in_the_last_run(ws):
    for doc in doc_ids("papers"):
        parse_doc(ws, "papers", doc)
    failures = ws.paths.data_dir / "parsed" / "papers" / "_failures.jsonl"
    write_jsonl(failures, [{"pdf": "papers_3.pdf", "error": "ValueError: no text extracted"}])
    line = f"papers: 1 PDF failed in the last parse ({config_module.shown_path(failures)}): papers_3.pdf"
    assert check(ws, "parse").details[0] == line and check(ws, "parse").state == "partial"
    write_jsonl(failures, [])
    assert not any("failed" in line for line in check(ws, "parse").details)


def test_parse_ignores_the_data_folders_record(ws):
    """The meta in each JSON is the stronger check: a record that says other settings built the folder changes
    nothing."""
    for doc in doc_ids("papers"):
        parse_doc(ws, "papers", doc)
    (ws.paths.data_dir / "parsed" / "papers" / data_record.RECORD_NAME).write_text("not: a config", encoding="utf-8")
    assert check(ws, "parse").state == "partial"             # papers up to date, reports missing


# --- audit -------------------------------------------------------------------------------------------

def test_audit_is_missing_without_audit_json(ws):
    found = check(ws, "audit")
    assert (found.state, found.summary) == ("missing", "not run")
    assert found.details == [f"{config_module.shown_path(audit_path(ws))} doesn't exist"]


def test_audit_is_up_to_date_when_nothing_it_read_is_newer(ws):
    healthy(ws)
    write_jsonl(ws.paths.data_dir / "parsed" / "papers" / "_failures.jsonl", [])
    at(ws.paths.data_dir / "parsed" / "papers" / "_failures.jsonl", 150)
    assert check(ws, "audit") == ("up_to_date", "4 documents audited", [])


def test_audit_is_stale_when_a_parsed_document_is_newer(ws):
    healthy(ws)
    at(parsed_path(ws, "reports", "reports_2"), 300)
    found = check(ws, "audit")
    assert found.state == "stale" and found.details == ["reports: 1 parsed file newer than audit.json: reports_2.json"]


def test_audit_is_stale_when_the_parse_failures_were_rewritten(ws):
    """`parse` rewrites `_failures.jsonl` on every run, also when it parsed nothing."""
    healthy(ws)
    failures = ws.paths.data_dir / "parsed" / "papers" / "_failures.jsonl"
    write_jsonl(failures, [])
    at(failures, 300)
    found = check(ws, "audit")
    assert found.state == "stale" and found.details == ["papers: 1 parsed file newer than audit.json: _failures.jsonl"]


def test_audit_is_stale_when_a_corpus_is_not_covered(ws):
    healthy(ws)
    write_audit(ws, corpora=["papers"], offset=200)
    found = check(ws, "audit")
    assert found.state == "stale" and found.details == ["audit.json doesn't cover reports (it audited papers)"]


def test_audit_is_stale_when_an_audited_document_is_no_longer_parsed(ws):
    """File times only show what is new or changed: a document that `parse` removed since leaves nothing newer."""
    healthy(ws)
    parsed_path(ws, "reports", "reports_2").unlink()
    found = check(ws, "audit")
    assert found.state == "stale" and found.details == ["reports: 1 audited document no longer parsed: reports_2"]
    assert found.summary == "4 documents audited"


def test_audit_ignores_audited_documents_of_a_corpus_the_config_no_longer_has(ws):
    healthy(ws)
    write_json(audit_path(ws), {"corpora": ["papers", "reports", "theses"],
                                "per_doc": {f"{c}/{d}": {} for c in ("papers", "reports", "theses")
                                            for d in doc_ids(c)}})
    at(audit_path(ws), 200)
    assert check(ws, "audit").state == "up_to_date"


def test_audit_is_stale_when_audit_json_cannot_be_read(ws):
    healthy(ws)
    audit_path(ws).write_text('{"corpora": "papers", "per_doc": {}}', encoding="utf-8")
    found = check(ws, "audit")
    assert found.state == "stale" and "can't be read (TypeError)" in found.details[0]


# --- chunk -------------------------------------------------------------------------------------------

def test_chunk_is_missing_without_chunk_files(ws):
    found = check(ws, "chunk")
    assert (found.state, found.summary) == ("missing", "0 of 4 chunk files")
    assert found.details == ["papers: 2 of 2 chunk files not made: character_no_overlap.jsonl, character_overlap.jsonl",
                             "reports: 2 of 2 chunk files not made: character_no_overlap.jsonl, character_overlap.jsonl"]


def test_chunk_is_partial_when_some_files_exist(ws):
    chunk_docs(ws, "papers", "character_overlap", doc_ids("papers"), offset=100)
    record_chunks(ws, "papers")
    chunk_stats(ws, "papers")
    for doc in doc_ids("papers"):
        parse_doc(ws, "papers", doc, offset=-100)
    found = check(ws, "chunk")
    assert (found.state, found.summary) == ("partial", "1 of 4 chunk files")
    assert "papers: 1 of 2 chunk files not made: character_no_overlap.jsonl" in found.details


def test_chunk_is_up_to_date_with_a_matching_record(ws):
    healthy(ws)
    assert check(ws, "chunk") == ("up_to_date", "4 of 4 chunk files", [])


def test_chunk_is_stale_when_a_chunking_setting_changed_and_names_it(ws):
    healthy(ws)
    ws.chunking.target_tokens += 100
    found = check(ws, "chunk")
    assert (found.state, found.summary) == ("stale", "0 of 4 chunk files")
    assert len(found.details) == 2 and all("made under other settings (chunking.target_tokens: " in d
                                           for d in found.details)


def test_chunk_ignores_a_setting_outside_chunking(ws):
    healthy(ws)
    ws.retrieval.k_values = [*ws.retrieval.k_values, 99]
    assert check(ws, "chunk").state == "up_to_date"


def test_chunk_is_unknown_without_a_record(ws):
    """The finished study's chunks predate the record: nothing says how they were made, and that isn't a guess."""
    healthy(ws)
    for corpus in ws.paths.corpora:
        (ws.paths.data_dir / "chunks" / corpus / data_record.RECORD_NAME).unlink()
    found = check(ws, "chunk")
    assert (found.state, found.summary) == ("unknown", "0 of 4 chunk files")
    assert found.details == ["papers: nothing recorded how its output was built",
                             "reports: nothing recorded how its output was built"]


def test_chunk_is_unknown_when_the_record_cannot_be_read_and_says_why(ws):
    healthy(ws)
    (ws.paths.data_dir / "chunks" / "papers" / data_record.RECORD_NAME).write_text("[1, 2", encoding="utf-8")
    found = check(ws, "chunk")
    assert found.state == "unknown"
    assert found.details == [f"papers: its record {data_record.RECORD_NAME} can't be read (ParserError)"]
    assert found.summary == "2 of 4 chunk files"


def test_chunk_is_stale_when_a_parsed_document_is_newer_than_the_oldest_chunk_file(ws):
    healthy(ws)
    chunk_docs(ws, "papers", "character_overlap", doc_ids("papers"), offset=500)      # one file is recent
    chunk_stats(ws, "papers", offset=500)
    at(parsed_path(ws, "papers", "papers_1"), 300)                                   # newer than the other, not this one
    found = check(ws, "chunk")
    assert found.state == "stale"
    assert found.details == ["papers: 1 of 2 parsed documents newer than the chunk files: papers_1"]


def test_chunk_is_not_stale_when_the_parsed_documents_are_older_or_only_the_failures_file_is_newer(ws):
    """`parse` rewrites `_failures.jsonl` on every run, which changes the folder's own time: only the documents'
    times count."""
    healthy(ws)
    failures = ws.paths.data_dir / "parsed" / "papers" / "_failures.jsonl"
    write_jsonl(failures, [])
    at(failures, 900)
    at(ws.paths.data_dir / "parsed" / "papers", 900)
    assert check(ws, "chunk").state == "up_to_date"


def test_stale_wins_over_unknown_and_both_are_listed(ws):
    healthy(ws)
    (ws.paths.data_dir / "chunks" / "papers" / data_record.RECORD_NAME).unlink()
    at(parsed_path(ws, "papers", "papers_2"), 300)
    found = check(ws, "chunk")
    assert found.state == "stale"
    assert found.details[0].startswith("papers: 1 of 2 parsed documents newer than the chunk files: papers_2")
    assert found.details[1] == "papers: nothing recorded how its output was built"


def test_chunk_is_stale_when_the_documents_differ_from_the_parsed_ones(ws):
    healthy(ws)
    (ws.paths.corpora["papers"] / "papers_3.pdf").write_bytes(b"%PDF 3")
    parse_doc(ws, "papers", "papers_3", offset=-500)                                  # parsed, never chunked
    parsed_path(ws, "reports", "reports_2").unlink()                                  # chunked, parse removed it
    found = check(ws, "chunk")
    assert found.state == "stale"
    assert found.details == ["papers: 1 parsed document without chunks: papers_3",
                             "reports: chunks of 1 document no longer parsed: reports_2"]


def test_chunk_is_stale_after_a_run_that_stopped_with_other_settings(ws):
    """`chunk --accept-config` under a new `target_tokens`, stopped by Ctrl+C after its first variant: the record
    names the new settings (written first) and matches the config, the first variant is rewritten and the other
    one is still the old chunks. Neither the record, nor the documents' times, nor the doc ids show it; the
    chunk file older than the record, and the one newer than `_size_stats.json`, do."""
    healthy(ws)
    ws.chunking.target_tokens += 100
    record_chunks(ws, "papers", offset=300)
    chunk_docs(ws, "papers", "character_no_overlap", doc_ids("papers"), offset=310)
    found = check(ws, "chunk")
    assert found.state == "stale"
    assert found.details == [
        "papers: 1 of 2 chunk files newer than _size_stats.json (the last chunk run didn't finish): "
        "character_no_overlap.jsonl",
        "papers: 1 of 2 chunk files older than _settings.yaml (made under the previous settings: the last chunk run "
        "didn't finish): character_overlap.jsonl",
        f"reports: made under other settings (chunking.target_tokens: {ws.chunking.target_tokens - 100} -> "
        f"{ws.chunking.target_tokens})"]                                              # not run yet: its record is old


def test_chunk_is_stale_after_a_run_that_stopped_with_a_document_removed(ws):
    """A parse removed a document, then `chunk` stopped after its first variant: the settings are the same (the
    record is left alone), the rewritten first variant has the documents that are parsed, and the second still
    holds the removed one. Only `_size_stats.json`, older than the first variant, shows it."""
    healthy(ws)
    parsed_path(ws, "reports", "reports_2").unlink()
    chunk_docs(ws, "reports", "character_no_overlap", ["reports_1"], offset=400)
    found = check(ws, "chunk")
    assert found.state == "stale"
    assert found.details == ["reports: 1 of 2 chunk files newer than _size_stats.json (the last chunk run didn't "
                             "finish): character_no_overlap.jsonl"]


def test_chunk_is_stale_when_the_first_run_stopped_before_it_wrote_the_stats(ws):
    """No `_size_stats.json` yet: the run never reached its end."""
    chunk_docs(ws, "papers", "character_no_overlap", doc_ids("papers"), offset=100)
    for doc in doc_ids("papers"):
        parse_doc(ws, "papers", doc, offset=-100)
    record_chunks(ws, "papers")
    found = check(ws, "chunk")
    assert found.state == "stale"
    assert ("papers: no _size_stats.json, which a finished chunk run writes last: the last chunk run didn't finish"
            in found.details)


def test_chunk_is_not_stale_when_a_finished_run_wrote_its_files_in_the_same_instant(ws):
    """A finished run whose record, chunk files and `_size_stats.json` share one time (a coarse file system, or a
    fast run) is not an interrupted one: only strictly newer or older files count."""
    healthy(ws)
    for corpus in ws.paths.corpora:
        record_chunks(ws, corpus, offset=100)
        for variant in embedding.variants(ws):
            at(chunk_path(ws, corpus, variant), 100)
        chunk_stats(ws, corpus, offset=100)
    assert check(ws, "chunk") == ("up_to_date", "4 of 4 chunk files", [])


def test_chunk_without_a_record_still_shows_an_interrupted_run_and_a_finished_one_stays_unknown(ws):
    """The finished study and the smoke data have `_size_stats.json` (newer than every variant) and no record."""
    healthy(ws)
    for corpus in ws.paths.corpora:
        (ws.paths.data_dir / "chunks" / corpus / data_record.RECORD_NAME).unlink()
    assert check(ws, "chunk").state == "unknown"
    chunk_docs(ws, "papers", "character_overlap", doc_ids("papers"), offset=400)
    found = check(ws, "chunk")
    assert found.state == "stale" and "newer than _size_stats.json" in found.details[0]
    assert "papers: nothing recorded how its output was built" in found.details


# --- embed -------------------------------------------------------------------------------------------

def test_embed_is_missing_without_vectors(ws):
    for corpus in ws.paths.corpora:
        for variant in embedding.variants(ws):
            chunk_docs(ws, corpus, variant, doc_ids(corpus))
    found = check(ws, "embed")
    assert (found.state, found.summary) == ("missing", "0 of 8 vector files")
    assert found.details[0] == "bge_m3/papers: 2 of 2 chunk files not embedded yet: character_no_overlap, character_overlap"
    assert len(found.details) == 4                                                   # 2 embedders x 2 corpora


def test_embed_is_missing_for_a_chunk_file_that_is_missing_and_for_a_npy_without_its_json(ws):
    chunk_docs(ws, "papers", "character_overlap", doc_ids("papers"))
    npy = embed(ws, "bge_m3", "papers", "character_overlap")
    npy.with_suffix(".json").unlink()                                                # an embed that was interrupted
    found = check(ws, "embed")
    assert found.state == "missing"
    assert "bge_m3/papers: 1 of 2 chunk files not embedded yet: character_overlap" in found.details
    assert "bge_m3/papers: 1 of 2 chunk files missing, nothing to embed: character_no_overlap" in found.details


def test_embed_is_partial_when_one_embedder_is_done(ws):
    for corpus in ws.paths.corpora:
        for variant in embedding.variants(ws):
            chunk_docs(ws, corpus, variant, doc_ids(corpus))
            embed(ws, ws.embedding.primary, corpus, variant)
    found = check(ws, "embed")
    assert (found.state, found.summary) == ("partial", "4 of 8 vector files")
    assert all(line.startswith("qwen3_06b/") for line in found.details)


def test_embed_is_up_to_date(ws):
    healthy(ws)
    assert check(ws, "embed") == ("up_to_date", "8 of 8 vector files", [])


def test_embed_is_stale_when_the_chunk_file_changed_since(ws):
    healthy(ws)
    chunk_docs(ws, "papers", "character_overlap", [*doc_ids("papers"), "papers_3"])
    found = check(ws, "embed")
    assert (found.state, found.summary) == ("stale", "6 of 8 vector files")
    assert found.details == [f"{name}/papers: 1 of 2 vector files made from an older version of the chunk file: "
                             "character_overlap" for name in ("bge_m3", "qwen3_06b")]


def test_embed_is_stale_with_other_settings_and_names_the_setting(ws):
    healthy(ws)
    ws.embedding.models["bge_m3"].revision = "0" * 40
    found = check(ws, "embed")
    assert found.state == "stale"
    assert len(found.details) == 2 and all(d.startswith("bge_m3/") for d in found.details)
    assert found.details[0].startswith("bge_m3/papers: 2 of 2 vector files made with other settings: "
                                       'embedding.models.bge_m3.revision: "')
    assert found.details[0].endswith(f'-> "{"0" * 40}"')
    assert found.summary == "4 of 8 vector files"                                    # qwen3_06b is unchanged


def test_embed_is_stale_when_a_json_cannot_be_read(ws):
    healthy(ws)
    embedding.cache_path(ws, "qwen3_06b", "reports", "character_overlap").with_suffix(".json").write_text(
        "{cut off", encoding="utf-8")
    found = check(ws, "embed")
    assert found.state == "stale"
    assert found.details == ["qwen3_06b/reports: 1 of 2 vector files whose .json can't be read: "
                             "character_overlap (JSONDecodeError)"]


# --- index -------------------------------------------------------------------------------------------

class FakeCollections:
    """`client.collections`: a collection exists when `descriptions` has its name; its object count is
    `counts[name]`, or the `n` of the provenance in its description (a complete build)."""

    def __init__(self, descriptions: dict[str, str | None], counts: dict[str, int]):
        self.descriptions, self.counts = descriptions, counts

    def exists(self, name):
        return name in self.descriptions

    def get(self, name):
        description = self.descriptions[name]
        try:
            count = self.counts.get(name, json.loads(description)["n"])
        except (TypeError, ValueError, KeyError):
            count = self.counts.get(name, 0)
        config = SimpleNamespace(get=lambda: SimpleNamespace(description=description))
        aggregate = SimpleNamespace(over_all=lambda total_count: SimpleNamespace(total_count=count))
        return SimpleNamespace(config=config, aggregate=aggregate)


class FakeClient:
    def __init__(self, descriptions: dict[str, str | None], counts: dict[str, int]):
        self.collections = FakeCollections(descriptions, counts)
        self.closed = False

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        self.closed = True


@pytest.fixture
def server(monkeypatch):
    """A Weaviate with the collections `server.descriptions` holds (name -> description) and `server.counts` objects
    (name -> count, when not the provenance's `n`); `server.clients` are the connections `status` opened."""
    descriptions: dict[str, str | None] = {}
    counts: dict[str, int] = {}
    clients: list[FakeClient] = []

    def connect(cfg, api_key):
        clients.append(FakeClient(descriptions, counts))
        return clients[-1]
    monkeypatch.setattr(indexing, "connect", connect)
    return SimpleNamespace(descriptions=descriptions, counts=counts, clients=clients)


def collection(cfg, corpus: str, variant: str) -> str:
    method, _, overlap = variant.partition("_")
    return config_module.collection_name(cfg, corpus, method, overlap == "overlap")


def stored(cfg, corpus: str, variant: str, limit: int | None = None, **changes) -> str:
    """The description `index` writes for a collection built from the chunk file as it is now."""
    chunks = load_chunks(chunk_path(cfg, corpus, variant))
    chunks = [chunks[i] for i in indexing.limit_rows(chunks, limit)]
    return json.dumps({**indexing.provenance(cfg, corpus, variant, chunks, limit), **changes}, sort_keys=True)


@pytest.fixture
def indexed(ws, server):
    """`healthy` data, and every collection built from it (the 4 of the small grid)."""
    healthy(ws)
    for corpus in ws.paths.corpora:
        for variant in embedding.variants(ws):
            server.descriptions[collection(ws, corpus, variant)] = stored(ws, corpus, variant)
    return ws


def test_index_is_unknown_when_weaviate_cannot_be_reached(ws):
    """The autouse `connect` fails as the real one does: the message is the detail, and no check after it runs."""
    healthy(ws)
    found = check(ws, "index")
    assert (found.state, found.summary) == ("unknown", "not checked")
    assert found.details == ["Weaviate not reachable at localhost:8080 (gRPC 50051); start it with `docker compose up -d`"]


def test_index_is_unknown_without_the_key_and_never_connects(ws, server):
    found = check(ws, "index", Secrets())
    assert (found.state, found.summary) == ("unknown", "not checked")
    assert found.details == ["WEAVIATE_API_KEY is not set, so Weaviate can't be asked"]
    assert server.clients == []


def test_index_is_missing_without_collections(ws, server):
    healthy(ws)
    found = check(ws, "index")
    assert (found.state, found.summary) == ("missing", "0 of 4 collections")
    assert found.details[0] == (f"papers: 2 of 2 collections not built: "
                                f"{collection(ws, 'papers', 'character_no_overlap')}, "
                                f"{collection(ws, 'papers', 'character_overlap')}")
    assert server.clients[0].closed


def test_index_is_up_to_date_when_the_stored_provenance_is_the_chunk_files(indexed):
    assert check(indexed, "index") == ("up_to_date", "4 of 4 collections", [])


def test_index_is_partial_for_a_collection_built_with_a_limit(indexed, server):
    """Its provenance is the first document's chunks: only the cut the stored limit names makes them equal."""
    name = collection(indexed, "papers", "character_overlap")
    server.descriptions[name] = stored(indexed, "papers", "character_overlap", limit=1)
    assert json.loads(server.descriptions[name])["n"] == 1
    found = check(indexed, "index")
    assert (found.state, found.summary) == ("partial", "3 of 4 collections")
    assert found.details == [f"papers: 1 of 2 collections built with --limit 1: {name}"]


def test_index_is_stale_when_the_chunk_file_changed(indexed):
    chunk_docs(indexed, "papers", "character_no_overlap", [*doc_ids("papers"), "papers_3"], offset=100)
    found = check(indexed, "index")
    assert (found.state, found.summary) == ("stale", "3 of 4 collections")
    name = collection(indexed, "papers", "character_no_overlap")
    assert found.details == [f"papers: 1 of 2 collections built from other inputs: {name} (n, chunks_sha256 differ)"]


def test_index_is_stale_when_the_vectors_were_made_with_other_settings(indexed):
    indexed.embedding.models["qwen3_06b"].revision = "0" * 40
    found = check(indexed, "index")
    assert found.state == "stale" and found.summary == "0 of 4 collections"
    assert len(found.details) == 2
    assert found.details[0].startswith("papers: 2 of 2 collections built from other inputs: ")
    assert found.details[0].count("(vectors differ)") == 2


@pytest.mark.parametrize("description", [None, "", "not json", "[1, 2]"])
def test_index_is_stale_for_a_collection_with_no_provenance(indexed, server, description):
    name = collection(indexed, "reports", "character_overlap")
    server.descriptions[name] = description
    found = check(indexed, "index")
    assert found.state == "stale"
    assert found.details == [f"reports: 1 of 2 collections not built by this stage (no provenance in the description): "
                             f"{name}"]


def test_index_is_stale_when_the_chunk_file_is_missing(indexed):
    chunk_path(indexed, "papers", "character_overlap").unlink()
    found = check(indexed, "index")
    assert found.state == "stale"
    assert found.details == [f"papers: 1 of 2 collections whose chunk file is missing: "
                             f"{collection(indexed, 'papers', 'character_overlap')}"]


def test_index_is_stale_for_a_collection_left_half_built(indexed, server):
    """`index` writes the provenance when it creates the collection, before it inserts: a build stopped midway has
    the right provenance and too few objects, which a re-run refuses until `--recreate`."""
    name = collection(indexed, "reports", "character_no_overlap")
    server.counts[name] = 1                                      # the provenance says 2 chunks
    found = check(indexed, "index")
    assert (found.state, found.summary) == ("stale", "3 of 4 collections")
    assert found.details == ["reports: 1 of 2 collections left half built by an interrupted index "
                             f"(`index --recreate` rebuilds them): {name} (1 of 2 objects)"]


def test_index_counts_the_objects_of_a_collection_built_with_a_limit_against_its_cut(indexed, server):
    name = collection(indexed, "papers", "character_overlap")
    server.descriptions[name] = stored(indexed, "papers", "character_overlap", limit=1)
    assert check(indexed, "index").state == "partial"            # one object for one chunk: complete
    server.counts[name] = 2
    assert check(indexed, "index").state == "stale"


def test_index_is_partial_with_a_missing_collection_among_up_to_date_ones(indexed, server):
    del server.descriptions[collection(indexed, "reports", "character_no_overlap")]
    assert check(indexed, "index").state == "partial"


def test_index_loads_no_vectors_and_verifies_nothing(indexed, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("status compares the provenance only")
    for name in ("load_variant", "verify_collection", "load_embeddings"):
        monkeypatch.setattr(indexing, name, forbidden)
    assert check(indexed, "index").state == "up_to_date"


# --- the report --------------------------------------------------------------------------------------

def run_json(config_file, capsys, *extra) -> dict:
    cli.main(["status", "--config", str(config_file), "--json", *extra])
    out = capsys.readouterr().out
    return json.loads(out)                                   # stdout holds that one object and nothing else


def test_json_is_one_object_with_the_fields_the_ui_reads(ws, config_file, capsys):
    healthy(ws)
    report = run_json(config_file, capsys)
    assert list(report) == ["run_id", "config", "data_dir", "checked", "running", "config_changes", "warnings",
                            "stages"]
    assert report["run_id"] == ws.run_id and report["config"] == str(config_file)    # outside the repo: as given
    assert report["data_dir"] == str(ws.paths.data_dir)
    assert datetime.fromisoformat(report["checked"]).microsecond == 0
    assert report["running"] is None and report["config_changes"] is None and report["warnings"] == []
    assert [s["stage"] for s in report["stages"]] == list(status.CHECKS)
    for s in report["stages"]:
        assert list(s) == ["stage", "state", "summary", "details", "last_run"]
        assert s["state"] in status.STATES and isinstance(s["summary"], str) and isinstance(s["details"], list)
        assert s["last_run"] is None
    states = {s["stage"]: s["state"] for s in report["stages"]}
    assert states == {"parse": "up_to_date", "audit": "up_to_date", "chunk": "up_to_date", "embed": "up_to_date",
                      "index": "unknown"}                  # Weaviate is down


def test_the_config_is_shown_relative_to_the_repo_as_the_stages_show_paths(ws, monkeypatch):
    monkeypatch.setattr(status, "CHECKS", {})
    for given in ("configs/smoke.yaml", str(config_module.REPO_ROOT / "configs" / "smoke.yaml")):
        assert status.collect(ws, Secrets(), given)["config"] == "configs/smoke.yaml"


def test_text_names_every_stage_with_its_state_and_summary(ws, config_file, capsys):
    healthy(ws)
    cli.main(["status", "--config", str(config_file)])
    out = capsys.readouterr().out
    assert out.startswith(f"run {ws.run_id}, config {config_file}, data {ws.paths.data_dir}, checked ")
    rows = {line.split()[0]: line for line in out.splitlines() if line.split() and line.split()[0] in status.CHECKS}
    assert set(rows) == set(status.CHECKS)
    assert "up to date" in rows["parse"] and rows["parse"].endswith("4 of 4 documents")
    assert "up to date" in rows["chunk"] and rows["chunk"].endswith("4 of 4 chunk files")
    assert "unknown" in rows["index"] and rows["index"].endswith("not checked")
    assert "    Weaviate not reachable at localhost:8080" in out         # the details sit indented under their stage
    assert out.count("last run: none recorded") == len(status.CHECKS)


def test_the_exit_code_is_0_whatever_the_states_and_the_log_goes_to_stderr(config_file):
    """In a real process: nothing is built, so every stage is missing or unknown; stdout is the JSON alone."""
    env = {**os.environ, "WEAVIATE_API_KEY": ""}              # an empty key counts as unset: no network, whatever .env holds
    done = subprocess.run([sys.executable, "-m", "chunkeval.cli", "status", "--config", str(config_file), "--json"],
                          capture_output=True, text=True, env=env, timeout=120)
    assert done.returncode == 0, done.stderr
    report = json.loads(done.stdout)
    assert {s["state"] for s in report["stages"]} <= {"missing", "unknown"}
    assert report["stages"][-1]["details"] == ["WEAVIATE_API_KEY is not set, so Weaviate can't be asked"]


def snapshot(root: Path) -> dict[str, tuple]:
    """Every path under `root` with its time and size: a new, removed or touched file or folder shows."""
    return {str(p): (p.stat().st_mtime_ns, p.stat().st_size) for p in [root, *root.rglob("*")]}


def test_status_writes_nothing_on_a_fresh_workspace(ws, config_file, tmp_path, capsys):
    before = snapshot(tmp_path)
    run_json(config_file, capsys)
    cli.main(["status", "--config", str(config_file), "-v"])
    assert snapshot(tmp_path) == before
    assert not (tmp_path / "data").exists() and not (tmp_path / "runs").exists()     # no run folder, log or .lock


def test_status_writes_nothing_on_a_workspace_with_everything(ws, config_file, tmp_path, capsys, server):
    """Data, an audit, a run's config.yaml, a lock file, progress files: every path and time is as it was, and no
    `runs/<run_id>` folder, logs, stages folder, config.yaml, data record or cache appears or changes."""
    healthy(ws)
    config_module.write_config(ws, None)
    stages = ws.paths.runs_dir / ws.run_id / "stages"
    write_json(stages / "parse.json", {"stage": "parse", "status": "done", "started": "2026-12-14T10:00:00",
                                       "ended": "2026-12-14T10:01:04", "error": None})
    with stage_lock(ws, "gen-qa"):
        pass
    before = snapshot(tmp_path)
    run_json(config_file, capsys)
    assert snapshot(tmp_path) == before
    assert sorted(p.name for p in (ws.paths.runs_dir / ws.run_id).iterdir()) == ["audit.json", "config.yaml", "stages"]


def test_status_runs_and_names_the_stage_while_another_holds_the_lock(ws, config_file, capsys):
    """It isn't refused, whatever the run_id of the stage that runs, and it leaves the lock's details as they were."""
    healthy(ws)
    with stage_lock(ws, "gen-qa"):
        held = (ws.paths.runs_dir / ".lock").read_bytes()
        report = run_json(config_file, capsys)
        assert (ws.paths.runs_dir / ".lock").read_bytes() == held
    details = json.loads(held)
    assert report["running"] == {"stage": "gen-qa", "run_id": ws.run_id, "pid": os.getpid(),
                                 "started": details["started"]}
    assert report["stages"][0]["state"] == "up_to_date"      # the checks ran as usual
    with stage_lock(ws, "parse"):                                            # status didn't keep the lock either
        pass


def test_text_says_who_runs_now(ws, config_file, capsys):
    with stage_lock(ws, "embed"):
        cli.main(["status", "--config", str(config_file)])
    line = capsys.readouterr().out.splitlines()[1]
    assert line.startswith(f"running now: stage embed of run {ws.run_id} (started ") and f"process {os.getpid()})" in line


def test_a_held_lock_whose_details_cannot_be_read_is_an_empty_running_object(ws, config_file, capsys):
    import fcntl
    ws.paths.runs_dir.mkdir(parents=True)
    fd = os.open(ws.paths.runs_dir / ".lock", os.O_RDWR | os.O_CREAT, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        os.write(fd, b'{"stage": "par')
        assert run_json(config_file, capsys)["running"] == {}
        cli.main(["status", "--config", str(config_file)])
        assert "running now: a stage (its details can't be read" in capsys.readouterr().out
    finally:
        os.close(fd)


def progress_record(cfg, stage: str, **fields) -> dict:
    record = {"stage": stage, "run_id": cfg.run_id, "pid": 424242, "status": "done", "started": "2026-12-14T10:00:00",
              "updated": "2026-12-14T10:01:04", "ended": "2026-12-14T10:01:04", "log": "/x.log", "step": "documents",
              "done": 4, "skipped": 0, "total": 4, "step_started": "2026-12-14T10:00:00", "error": None, **fields}
    write_json(progress.stage_file(cfg, stage), record)
    return record


def test_last_run_is_the_progress_record_and_a_dead_running_one_is_stopped(ws, config_file, capsys):
    done = progress_record(ws, "parse")
    progress_record(ws, "chunk", status="running", ended=None, pid=424242)         # nobody holds the lock
    report = {s["stage"]: s for s in run_json(config_file, capsys)["stages"]}
    assert report["parse"]["last_run"] == done
    stopped = report["chunk"]["last_run"]
    assert stopped["status"] == "stopped" and stopped["error"] == progress.STOPPED_ERROR
    assert report["audit"]["last_run"] is None


def test_last_run_of_a_stage_that_holds_the_lock_is_running(ws, config_file, capsys):
    progress_record(ws, "embed", status="running", ended=None, pid=os.getpid(), step="chunk files", done=3, total=8)
    with stage_lock(ws, "embed"):
        report = {s["stage"]: s for s in run_json(config_file, capsys)["stages"]}
    assert report["embed"]["last_run"]["status"] == "running"


def test_last_run_text(ws):
    now = datetime(2026, 12, 14, 10, 2, 0)
    text = status.last_run_text
    assert text(progress_record(ws, "parse"), now) == "done 2026-12-14 10:01, took 1m04s"
    assert text(progress_record(ws, "parse", status="failed", error="ValueError: no text\ntraceback"), now) == \
        "failed 2026-12-14 10:01: ValueError: no text…"
    assert text(progress_record(ws, "parse", status="stopped", error=None), now) == "stopped 2026-12-14 10:01"
    assert text(progress_record(ws, "parse", status="refused", error="the config differs"), now) == \
        "refused 2026-12-14 10:01: the config differs"
    assert text(progress_record(ws, "parse", status="stopped", ended=None, error=progress.STOPPED_ERROR), now) == \
        f"stopped, last written 2026-12-14 10:01: {progress.STOPPED_ERROR}"


def test_last_run_text_of_a_running_stage_gives_the_time_left_as_progress_defines_it(ws):
    """(now - step_started) / (done - skipped) * (total - done): 120 s over 2 units with work, 7 left."""
    now = datetime(2026, 12, 14, 10, 2, 0)
    running = progress_record(ws, "answer", status="running", ended=None, step="answers", done=3, skipped=1, total=10)
    assert status.time_left(running, now) == 420
    assert status.last_run_text(running, now) == "running since 2026-12-14 10:00, answers 3/10, ~7m00s left"
    cached_only = {**running, "done": 3, "skipped": 3}
    assert status.time_left(cached_only, now) is None
    assert status.last_run_text(cached_only, now).endswith("answers 3/10, time left not known yet")
    assert status.last_run_text({**running, "step": None}, now) == "running since 2026-12-14 10:00"


WRONG = ["x", None, [], {}, 1.5, -3, True, float("inf"), float("nan"), 10**400, "2026-12-14T10:00:00+02:00"]


@pytest.mark.parametrize("field", ["done", "skipped", "total", "step", "step_started", "started", "updated", "ended",
                                   "error", "status"])
@pytest.mark.parametrize("status_name", ["running", "done", "failed", "stopped"])
def test_a_progress_record_of_the_wrong_types_never_crashes_the_text(ws, field, status_name):
    """Status reads files a stage writes (or that someone edited): `last_run_text` and `time_left` answer with a
    line, or none, for any value of any field."""
    now = datetime(2026, 12, 14, 10, 2, 0)
    record = progress_record(ws, "answer", status=status_name, ended=None if status_name == "running" else "2026-12-14T10:01:04",
                             step="answers", done=3, skipped=1, total=10)
    for value in WRONG:
        broken = {**record, field: value}
        assert isinstance(status.last_run_text(broken, now), str)
        left = status.time_left(broken, now)
        assert left is None or left >= 0
    del record[field]
    assert isinstance(status.last_run_text(record, now), str)


def test_render_of_a_running_record_with_a_text_where_a_number_belongs_does_not_crash(ws, config_file, capsys):
    progress_record(ws, "embed", status="running", ended=None, pid=os.getpid(), step="chunk files", done="three",
                    skipped=None, total=8)
    with stage_lock(ws, "embed"):
        cli.main(["status", "--config", str(config_file)])
    out = capsys.readouterr().out
    assert "chunk files three/8, time left not known yet" in out


def test_config_changes_lists_what_differs_from_the_runs_config_yaml(ws, config_file, capsys):
    assert run_json(config_file, capsys)["config_changes"] is None                   # the run has no config.yaml
    config_module.write_config(ws, None)
    assert run_json(config_file, capsys)["config_changes"] == []                     # recorded, and the same
    raw = yaml.safe_load(config_file.read_text(encoding="utf-8"))
    raw["chunking"]["target_tokens"] = ws.chunking.target_tokens + 1
    config_file.write_text(yaml.safe_dump(raw), encoding="utf-8")
    changes = run_json(config_file, capsys)["config_changes"]
    assert changes == [f"chunking.target_tokens: {ws.chunking.target_tokens} -> {ws.chunking.target_tokens + 1}"]
    cli.main(["status", "--config", str(config_file)])
    assert f"    {changes[0]}" in capsys.readouterr().out


def test_a_run_level_read_that_fails_is_a_warning_and_its_field_stays_null(ws, config_file, capsys, monkeypatch):
    """`null` is also "no config.yaml" and "the lock is free": the warning tells it from a read that failed."""
    healthy(ws)
    config_module.config_path(ws).parent.mkdir(parents=True, exist_ok=True)
    config_module.config_path(ws).write_text("chunking: [unclosed", encoding="utf-8")
    report = run_json(config_file, capsys)
    assert report["config_changes"] is None and report["running"] is None
    assert len(report["warnings"]) == 1
    assert report["warnings"][0].startswith("can't read the run's config.yaml: ParserError: ")
    cli.main(["status", "--config", str(config_file)])
    assert f"warning: {report['warnings'][0][:60]}" in capsys.readouterr().out

    config_module.config_path(ws).unlink()

    def denied(cfg):
        raise PermissionError("[Errno 13] Permission denied: '.lock'")
    monkeypatch.setattr(status.lock, "probe", denied)
    report = run_json(config_file, capsys)
    assert report["running"] is None and report["config_changes"] is None
    assert report["warnings"] == ["can't read the lock: PermissionError: [Errno 13] Permission denied: '.lock'"]


def stage_json(cfg, stage: str) -> Path:
    path = progress.stage_file(cfg, stage)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


@pytest.mark.parametrize("content, reason", [
    (b'{"status": "do', "can't be parsed (JSONDecodeError: "),
    (b"\xff\xfe not text", "can't be parsed (UnicodeDecodeError: "),
    (b'[{"status": "done"}]', "isn't a JSON object (it holds a list)"),
    (b"null", "isn't a JSON object (it holds a NoneType)"),
])
def test_a_progress_file_that_is_there_and_cannot_be_used_is_a_warning_not_a_stage_that_never_ran(
        ws, config_file, capsys, content, reason):
    """`progress.read` gives None for such a file, as for no file: only the file itself tells them apart."""
    stage_json(ws, "parse").write_bytes(content)
    assert progress.read(ws, "parse") is None
    report = run_json(config_file, capsys)
    shown = config_module.shown_path(progress.stage_file(ws, "parse"))
    assert len(report["warnings"]) == 1
    assert report["warnings"][0].startswith(f"can't read the last run of parse: {shown} {reason}")
    assert [s["last_run"] for s in report["stages"]] == [None] * len(status.CHECKS)
    assert report["stages"][0]["state"] == "missing"                       # the stage itself is still checked
    cli.main(["status", "--config", str(config_file)])
    assert f"warning: {report['warnings'][0]}" in capsys.readouterr().out


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads a file without permission")
def test_a_progress_file_without_read_permission_is_a_warning(ws, config_file, capsys):
    path = stage_json(ws, "chunk")
    path.write_text(json.dumps({"stage": "chunk", "status": "done"}), encoding="utf-8")
    path.chmod(0)
    try:
        report = run_json(config_file, capsys)
    finally:
        path.chmod(0o644)
    shown = config_module.shown_path(path)
    assert len(report["warnings"]) == 1
    assert report["warnings"][0].startswith(f"can't read the last run of chunk: {shown} can't be read "
                                            "(PermissionError: ")
    assert report["stages"][2]["last_run"] is None


@pytest.mark.skipif(os.geteuid() == 0, reason="root opens a lock file without permission")
def test_a_running_record_with_a_lock_file_that_cannot_be_opened_warns_for_the_lock_and_the_stage(
        ws, config_file, capsys):
    """The one way `progress.read` raises: it asks the lock whether a "running" record is alive."""
    progress_record(ws, "embed", status="running", ended=None)
    lock_file = ws.paths.runs_dir / ".lock"
    lock_file.write_bytes(b"")
    lock_file.chmod(0)
    try:
        report = run_json(config_file, capsys)
    finally:
        lock_file.chmod(0o644)
    assert report["running"] is None
    assert [w.split(":")[0] for w in report["warnings"]] == ["can't read the last run of embed", "can't read the lock"]
    assert all("PermissionError" in w for w in report["warnings"])


def test_a_stage_that_never_ran_is_no_warning(ws, config_file, capsys):
    """No file, or a `stages` that is a file (nothing can be there): the null `last_run` is the whole answer."""
    assert run_json(config_file, capsys)["warnings"] == []
    stages = progress.stage_file(ws, "parse").parent
    stages.parent.mkdir(parents=True, exist_ok=True)
    stages.write_text("not a folder", encoding="utf-8")
    assert run_json(config_file, capsys)["warnings"] == []


def test_a_check_that_raises_makes_only_its_stage_unknown(ws, config_file, capsys, monkeypatch, caplog):
    healthy(ws)

    def boom(cfg, secrets):
        raise ValueError("the file was cut off")
    monkeypatch.setitem(status.CHECKS, "chunk", boom)
    with caplog.at_level("DEBUG"):
        report = {s["stage"]: s for s in run_json(config_file, capsys, "-v")["stages"]}
    assert (report["chunk"]["state"], report["chunk"]["details"]) == ("unknown", ["ValueError: the file was cut off"])
    assert report["parse"]["state"] == "up_to_date" and report["embed"]["state"] == "up_to_date"     # still checked
    assert any(r.levelname == "DEBUG" and r.exc_info and "chunk failed" in r.getMessage() for r in caplog.records)


def test_a_chunk_file_that_cannot_be_read_makes_only_the_chunk_stage_unknown(ws):
    """A file a running stage is changing is a normal case: the check that meets it raises, and status goes on."""
    healthy(ws)
    chunk_path(ws, "papers", "character_no_overlap").write_text('{"doc_id": "papers_1"}\n{not json}\n', encoding="utf-8")
    report = {s["stage"]: s for s in status.collect(ws, KEY, "configs/default.yaml")["stages"]}
    assert report["chunk"]["state"] == "unknown" and report["chunk"]["summary"] == "not checked"
    assert report["chunk"]["details"][0].startswith("ValueError: ") and "invalid JSON line" in report["chunk"]["details"][0]
    assert report["parse"]["state"] == "up_to_date" and report["audit"]["state"] == "up_to_date"


def test_secrets_are_not_required(config_file, capsys, monkeypatch):
    """`status` doesn't run `require_secrets`, which would stop `index` for a missing Weaviate key: the key only
    makes the check that needs it unknown."""
    monkeypatch.setenv("WEAVIATE_API_KEY", "")
    report = {s["stage"]: s for s in run_json(config_file, capsys)["stages"]}
    assert (report["index"]["state"], report["index"]["details"]) == (
        "unknown", ["WEAVIATE_API_KEY is not set, so Weaviate can't be asked"])
    assert report["parse"]["state"] == "missing"


def test_status_is_a_command_of_its_own_and_no_stage():
    parser = cli.build_parser()
    args = parser.parse_args(["status", "--json", "-v", "--config", "configs/smoke.yaml"])
    assert (args.command, args.json, args.verbose, args.config) == ("status", True, True, "configs/smoke.yaml")
    assert parser.parse_args(["status"]).json is False
    for option in (["--corpus", "papers"], ["--accept-config"], ["--limit", "2"]):
        with pytest.raises(SystemExit):
            parser.parse_args(["status", *option])


def test_status_fails_on_a_config_that_cannot_be_loaded_as_a_stage_does(config_file, tmp_path):
    raw = yaml.safe_load(config_file.read_text(encoding="utf-8"))
    raw["chunking"]["no_such_setting"] = 1
    bad = tmp_path / "bad.yaml"
    bad.write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(ValidationError):
        cli.main(["parse", "--config", str(bad)])
    with pytest.raises(ValidationError):
        cli.main(["status", "--config", str(bad)])
    assert not (tmp_path / "runs").exists()
