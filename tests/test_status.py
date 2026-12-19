"""status.py and `chunkeval status`: which stages are missing, partial, up to date, stale or unknown.

Offline, everything in `tmp_path`: the PDFs, the data and runs folders and the config file are built there, and the
checks read only those. The first stages aren't run: the files they would write are built directly (the parsed JSONs
with the meta `parsing._is_up_to_date` checks, chunk files with their record, vectors from a fake embedder, a
`audit.json`), and so are those of `gen-qa` and `filter-qa`, with the stage's own writers. The checks of `retrieve`,
`answer`, `eval` and `report` run on what the real stages write offline (the pipeline of test_retrieval.py,
test_answering.py and test_ragas_eval.py, with fake retriever, generator and judge). File times are set with
`os.utime`, never with a sleep. Weaviate is a fake client, or a `connect` that fails; Ollama is `FakeOllama`.
"""
import io
import json
import os
import socket
import subprocess
import sys
import time
import zlib
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import requests
import yaml
from pydantic import ValidationError

from chunkeval import analysis, cli, status
from chunkeval.analysis.inputs import load_inputs
from chunkeval.core import config as config_module
from chunkeval.core import data_record, llm, progress
from chunkeval.core.config import Secrets, load_config
from chunkeval.core.lock import stage_lock
from chunkeval.core.store import append_jsonl, read_jsonl, run_dir, write_json, write_jsonl
from chunkeval.corpus import embedding, indexing, parsing
from chunkeval.corpus.chunking.base import Chunk, load_chunks
from chunkeval.corpus.parsing import Piece, assemble_doc
from chunkeval.evaluation import answering, ragas_eval, retrieval
from chunkeval.qa import filtering, generation
from chunkeval.qa.generation import QAPair
from test_analysis import reported  # noqa: F401  (a fixture used below)
from test_answering import answer, answers  # noqa: F401  (fixtures used below)
from test_filtering import stage as filter_stage  # noqa: F401  (a fixture used below)
from test_ragas_eval import evaluate, evaluated  # noqa: F401
from test_retrieval import offline, retrieve, score, stage  # noqa: F401

BASE = 1_700_000_000               # an arbitrary time in the past: files are placed at BASE + an offset in seconds
OLLAMA = "http://ollama.test:11434/v1"
KEY = Secrets(weaviate_api_key="key", ollama_base_url=OLLAMA)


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


class FakeOllama:
    """Stands in for `core.llm.ollama_model_digest`, which is the only thing `status` asks Ollama: a model has the
    digest in `digests` (the three models of the default config, by default) or isn't pulled; `up` False refuses
    the connection. `asked` lists the models it was asked about, in order."""

    def __init__(self, models):
        self.digests = {model: f"sha256:{model}" for model in models}
        self.up = True
        self.asked: list[str] = []

    def __call__(self, base_url, model):
        self.asked.append(model)
        if not self.up:
            raise requests.ConnectionError("connection refused")
        if model not in self.digests:
            raise RuntimeError(f"Ollama model {model} is not pulled (ollama pull {model})")
        return self.digests[model]


@pytest.fixture(autouse=True)
def ollama(monkeypatch):
    """No test reaches a real Ollama: the digest of a model is what `ollama.digests` holds."""
    llm_roles = load_config(config_module.REPO_ROOT / "configs" / "default.yaml").llm
    fake = FakeOllama([llm_roles.qa_generator.model, llm_roles.qa_critic.model, llm_roles.rag_generator.model])
    monkeypatch.setattr(llm, "ollama_model_digest", fake)
    return fake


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
    """Every stage up to `report` has its check, in the order of `cli.STAGES`, which is the pipeline's. `status` is no
    stage."""
    assert list(status.CHECKS) == [name for name in cli.STAGES if name in status.CHECKS]
    assert "status" not in cli.STAGES and list(status.CHECKS)[:5] == ["parse", "audit", "chunk", "embed", "index"]
    assert list(status.CHECKS) == ["parse", "audit", "chunk", "embed", "index", "gen-qa", "filter-qa", "retrieve",
                                   "answer", "eval", "report"]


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


# --- gen-qa ------------------------------------------------------------------------------------------

def digest_of(cfg, role: str) -> str | None:
    """What a stage records for the role's model: its Ollama digest (the fake's), None on OpenAI."""
    llm_role = getattr(cfg.llm, role)
    return f"sha256:{llm_role.model}" if llm_role.provider == "ollama" else None


def parsed_doc(cfg, corpus: str, doc: str, sentence: str = "Rice yields rose in the Sahel.") -> "parsing.CanonicalDoc":
    """A real parsed document (the stage reads its text), under the name of the workspace's PDFs."""
    document = assemble_doc(doc, corpus, f"Paper {doc}", [Piece("heading", "1. Results", level=1),
                                                          Piece("paragraph", sentence)])
    write_json(parsed_path(cfg, corpus, doc), document)
    return document


def generated(cfg, corpus: str, docs: list, settings: dict | None = None, records: bool = True) -> None:
    """What `gen-qa` leaves for `docs` of `corpus` (the settings of the generator now, unless given; each document's
    text hash, written when it starts, and a pair): raw.provenance.json is merged with the other corpora's."""
    paths = generation.qa_paths(cfg)
    recorded, hashes = generation.read_provenance(paths["provenance"])
    recorded[corpus] = settings or generation.provenance(cfg, digest_of(cfg, "qa_generator"))
    hashes |= {f"{corpus}/{doc.doc_id}": generation.text_sha256(doc) for doc in docs}
    generation.write_provenance(paths["provenance"], recorded, hashes)
    for doc in docs if records else []:
        append_jsonl(paths["raw"], QAPair(id=f"{doc.doc_id}:u0", doc_id=doc.doc_id, corpus=corpus, unit_id="u0",
                                          question="Which crop?", answer="Rice.", question_type="factoid"))


@pytest.fixture
def parsed(ws):
    """Two parsed documents in each corpus: {corpus: [documents]}."""
    return {corpus: [parsed_doc(ws, corpus, doc) for doc in doc_ids(corpus)] for corpus in ws.paths.corpora}


@pytest.fixture
def generated_all(ws, parsed):
    """Every document asked, with its records: the state of a finished `gen-qa`."""
    for corpus, docs in parsed.items():
        generated(ws, corpus, docs)
    return ws


def test_gen_qa_is_missing_without_parsed_documents_and_asks_ollama_nothing(ws, ollama):
    found = check(ws, "gen-qa")
    assert (found.state, found.summary) == ("missing", "0 of 0 documents")
    assert found.details == [f"{corpus}: no parsed documents in {config_module.shown_path(ws.paths.data_dir / 'parsed' / corpus)}"
                             ": run `chunkeval parse` first" for corpus in ws.paths.corpora]
    assert ollama.asked == []


def test_gen_qa_is_missing_before_any_document_is_asked(ws, parsed, ollama):
    found = check(ws, "gen-qa")
    assert (found.state, found.summary) == ("missing", "0 of 4 documents")
    assert found.details[0] == "papers: 2 of 2 documents not asked yet: papers_1, papers_2"
    assert ollama.asked == []                       # nothing recorded, nothing to compare


def test_gen_qa_is_partial_when_some_documents_are_asked(ws, parsed):
    generated(ws, "papers", parsed["papers"])
    generated(ws, "reports", parsed["reports"][:1])
    found = check(ws, "gen-qa")
    assert (found.state, found.summary) == ("partial", "3 of 4 documents")
    assert found.details == ["reports: 1 of 2 documents not asked yet: reports_2"]


def test_gen_qa_is_up_to_date_and_asks_ollama_once(generated_all, ollama):
    assert check(generated_all, "gen-qa") == ("up_to_date", "4 of 4 documents", [])
    assert ollama.asked == [generated_all.llm.qa_generator.model]


def test_gen_qa_is_stale_when_the_settings_changed_and_names_them(generated_all, ollama):
    generated_all.qa.max_questions_per_doc = 10
    found = check(generated_all, "gen-qa")
    assert (found.state, found.summary) == ("stale", "0 of 4 documents")      # no document is up to date under other settings
    assert found.details[0] == ("papers: records made with other settings (qa.max_questions_per_doc: 15 -> 10): "
                                "start over with `chunkeval gen-qa --corpus papers --recreate`")
    assert ollama.asked == []                          # another setting is stale whatever the digest is


def test_gen_qa_names_at_most_five_changed_settings(generated_all):
    generated_all.seed = 7
    generated_all.qa.max_questions_per_doc, generated_all.qa.unit_min_tokens = 10, 50
    generated_all.qa.unit_max_tokens, generated_all.qa.two_span_ratio = 300, 0.5
    generated_all.qa.fuzzy_match_threshold, generated_all.chunking.size_tokenizer = 80, "other/tokenizer"
    line = check(generated_all, "gen-qa").details[0]
    assert line.count(" -> ") == 5 and "…" in line


def test_gen_qa_is_stale_for_records_without_the_provenance_file(generated_all):
    generation.qa_paths(generated_all)["provenance"].unlink()
    found = check(generated_all, "gen-qa")
    assert found.state == "stale"
    assert ("papers: 2 Q-A records without raw.provenance.json (not made by this stage): "
            "start over with `chunkeval gen-qa --corpus papers --recreate`") in found.details


def test_gen_qa_is_stale_for_records_without_settings_recorded_for_their_corpus(ws, parsed):
    generated(ws, "papers", parsed["papers"])
    generated(ws, "reports", parsed["reports"])
    paths = generation.qa_paths(ws)
    recorded, hashes = generation.read_provenance(paths["provenance"])
    generation.write_provenance(paths["provenance"], {"papers": recorded["papers"]}, hashes)       # reports': gone
    found = check(ws, "gen-qa")
    assert found.state == "stale" and found.details == [
        "reports: 2 Q-A records but no settings recorded for them in raw.provenance.json: "
        "start over with `chunkeval gen-qa --corpus reports --recreate`"]


def test_gen_qa_counts_dropped_units_as_records(ws, parsed):
    """A document whose units were all dropped has lines in gen_dropped.jsonl only: still records."""
    generated(ws, "papers", parsed["papers"], records=False)
    write_jsonl(generation.qa_paths(ws)["dropped"], [{"id": "papers_1:u0", "corpus": "papers"}])
    generation.qa_paths(ws)["provenance"].unlink()
    found = check(ws, "gen-qa")
    assert found.state == "stale"
    assert any("papers: 1 Q-A record without raw.provenance.json" in line for line in found.details)


def test_gen_qa_is_stale_when_a_document_was_parsed_again(generated_all):
    parsed_doc(generated_all, "reports", "reports_2", "A new text, as another parse gives it.")
    found = check(generated_all, "gen-qa")
    assert (found.state, found.summary) == ("stale", "3 of 4 documents")
    assert found.details == ["reports: 1 of 2 documents re-parsed since their Q-A pairs were made (start over with "
                             "`chunkeval gen-qa --corpus reports --recreate`): reports_2"]


def test_gen_qa_is_stale_when_a_recorded_document_is_gone(generated_all):
    parsed_path(generated_all, "papers", "papers_1").unlink()
    found = check(generated_all, "gen-qa")
    assert (found.state, found.summary) == ("stale", "3 of 4 documents")
    assert found.details == ["papers: 1 of 2 documents with Q-A records whose parsed file is gone (start over with "
                             "`chunkeval gen-qa --corpus papers --recreate`): papers_1"]


def test_gen_qa_is_stale_when_every_parsed_document_is_gone_but_hashes_remain(generated_all):
    for doc in doc_ids("papers"):
        parsed_path(generated_all, "papers", doc).unlink()
    found = check(generated_all, "gen-qa")
    assert (found.state, found.summary) == ("stale", "2 of 4 documents")
    assert found.details[0].startswith("papers: 2 of 2 documents with Q-A records whose parsed file is gone")


def test_gen_qa_checks_the_recorded_documents_that_are_not_selected_now(ws, parsed):
    """docs_per_corpus lowered: one document per corpus is selected. A recorded document outside it doesn't count, unless
    it changed or is gone (`filter-qa` reads every pair in raw.jsonl, and refuses the document then)."""
    for corpus, docs in parsed.items():
        generated(ws, corpus, docs)
    ws.qa.docs_per_corpus = 1
    assert check(ws, "gen-qa") == ("up_to_date", "2 of 2 documents", [])
    outside = next(d.doc_id for d in parsed["papers"] if d.doc_id not in
                   {x.doc_id for x in generation.select_docs(ws, "papers", None)})
    parsed_doc(ws, "papers", outside, "Another text.")
    found = check(ws, "gen-qa")
    assert (found.state, found.summary) == ("stale", "2 of 3 documents")
    assert found.details == [f"papers: 1 of 2 documents re-parsed since their Q-A pairs were made (start over with "
                             f"`chunkeval gen-qa --corpus papers --recreate`): {outside}"]
    parsed_path(ws, "papers", outside).unlink()
    assert "whose parsed file is gone" in check(ws, "gen-qa").details[0]


@pytest.mark.parametrize("damage, error", [("provenance", "JSONDecodeError"), ("raw", "ValueError"),
                                          ("dropped", "ValueError")])
def test_gen_qa_is_stale_when_a_record_cannot_be_read(generated_all, damage, error):
    """A cut-off last line is a crashed append, which the readers skip; a bad line in the middle is corruption."""
    paths = generation.qa_paths(generated_all)
    paths[damage].write_text("{cut off\n{}\n", encoding="utf-8")
    found = check(generated_all, "gen-qa")
    assert (found.state, found.summary) == ("stale", "can't be read")
    assert found.details == [f"{config_module.shown_path(paths[damage])} can't be read ({error})"]


def test_gen_qa_is_stale_when_the_provenance_is_not_the_expected_mapping(generated_all):
    generation.qa_paths(generated_all)["provenance"].write_text('{"settings_by_corpus": [], "docs": {}}', encoding="utf-8")
    assert check(generated_all, "gen-qa").state == "stale"


def test_gen_qa_never_asks_ollama_for_a_generator_on_openai(ws, parsed, ollama):
    ws.llm.qa_generator.provider, ws.llm.qa_generator.model = "openai", "gpt-4.1-2025-04-14"
    for corpus, docs in parsed.items():
        generated(ws, corpus, docs)
    assert check(ws, "gen-qa") == ("up_to_date", "4 of 4 documents", [])
    assert ollama.asked == []


# The digest of the generator's model: the module docstring's rule, on gen-qa.

def test_gen_qa_is_unknown_when_ollama_cannot_be_reached_and_nothing_else_differs(generated_all, ollama):
    ollama.up = False
    found = check(generated_all, "gen-qa")
    assert (found.state, found.summary) == ("unknown", "0 of 4 documents")
    why = f"Ollama not reachable at {OLLAMA} (ConnectionError)"
    assert found.details == [f"{corpus}: can't tell whether the generator is the one that made the records: {why}"
                             for corpus in generated_all.paths.corpora]
    assert ollama.asked == [generated_all.llm.qa_generator.model]               # not asked again for the second corpus


def test_gen_qa_is_stale_when_something_else_differs_and_ollama_is_down(generated_all, ollama):
    ollama.up = False
    generated_all.qa.max_questions_per_doc = 10
    found = check(generated_all, "gen-qa")
    assert found.state == "stale"
    assert "qa.max_questions_per_doc: 15 -> 10" in found.details[0] and "digest" not in found.details[0]
    assert "can't tell" not in " ".join(found.details)
    assert ollama.asked == []                          # so the host's timeout isn't paid for nothing


def test_gen_qa_asks_ollama_for_the_corpora_where_nothing_else_differs(ws, parsed, ollama):
    other = generation.provenance(ws, digest_of(ws, "qa_generator")) | {"seed": 7}
    generated(ws, "papers", parsed["papers"], settings=other)
    generated(ws, "reports", parsed["reports"])
    found = check(ws, "gen-qa")
    assert (found.state, found.summary) == ("stale", "2 of 4 documents")
    assert found.details == ["papers: records made with other settings (seed: 7 -> 42): start over with "
                             "`chunkeval gen-qa --corpus papers --recreate`"]
    assert ollama.asked == [ws.llm.qa_generator.model]            # for `reports`, once


def test_gen_qa_is_unknown_when_the_model_is_not_pulled(generated_all, ollama):
    model = generated_all.llm.qa_generator.model
    del ollama.digests[model]
    found = check(generated_all, "gen-qa")
    assert found.state == "unknown"
    assert found.details[0] == ("papers: can't tell whether the generator is the one that made the records: "
                                f"Ollama model {model} is not pulled (ollama pull {model})")


def test_gen_qa_is_unknown_without_ollama_base_url(generated_all, ollama):
    found = check(generated_all, "gen-qa", Secrets(weaviate_api_key="key"))
    assert found.state == "unknown" and "OLLAMA_BASE_URL is not set, so Ollama can't be asked" in found.details[0]
    assert ollama.asked == []


def test_gen_qa_is_stale_when_the_digest_is_known_and_differs(generated_all, ollama):
    model = generated_all.llm.qa_generator.model
    ollama.digests[model] = "sha256:re-pulled"
    found = check(generated_all, "gen-qa")
    assert found.state == "stale"
    assert f'generator.digest: "sha256:{model}" -> "sha256:re-pulled"' in found.details[0]


# --- filter-qa ---------------------------------------------------------------------------------------

def filter_settings_now(cfg) -> dict:
    """The settings `filter-qa` records for a corpus, with the critic's digest of the fake Ollama."""
    critic = filtering.critic_settings(cfg, OLLAMA, ask=lambda base_url, model: f"sha256:{model}")
    return json.loads(json.dumps(filtering.filter_settings(cfg, critic)))


def pair(corpus: str, n: int) -> QAPair:
    return QAPair(id=f"{corpus}_1:u{n}", doc_id=f"{corpus}_1", corpus=corpus, unit_id=f"u{n}", question="Which crop?",
                  answer="Rice.", question_type="factoid")


def filtered(cfg, corpus: str, kept: int = 2, rejected: int = 1, settings: dict | None = None, raw: bool = True) -> None:
    """What `gen-qa` and `filter-qa` leave for a corpus: `kept` + `rejected` pairs in raw.jsonl, split into the two
    files, and the settings of the critic now in filtered.provenance.json (merged with the other corpora's)."""
    paths, gen = filtering.filter_paths(cfg), generation.qa_paths(cfg)
    for n in range(kept + rejected):
        if raw:
            append_jsonl(gen["raw"], pair(corpus, n))
        append_jsonl(paths["filtered"] if n < kept else paths["rejected"], pair(corpus, n))
    recorded = json.loads(paths["provenance"].read_text(encoding="utf-8"))["settings_by_corpus"] \
        if paths["provenance"].exists() else {}
    write_json(paths["provenance"], {"settings_by_corpus": {**recorded, corpus: settings or filter_settings_now(cfg)}})


@pytest.fixture
def filtered_all(ws):
    for corpus in ws.paths.corpora:
        filtered(ws, corpus)
    return ws


@pytest.fixture
def both_stages(ws, parsed):
    """`gen-qa` and `filter-qa` both done: the generator's records are the pairs `filter-qa` split."""
    for corpus, docs in parsed.items():
        generated(ws, corpus, docs, records=False)
        filtered(ws, corpus)
    return ws


def test_filter_qa_is_missing_without_lines_and_asks_ollama_nothing(ws, ollama):
    found = check(ws, "filter-qa")
    assert (found.state, found.summary) == ("missing", "0 of 2 corpora, 0 questions kept")
    assert found.details == [f"{corpus}: not filtered yet (no line in filtered.jsonl or rejected.jsonl)"
                             for corpus in ws.paths.corpora]
    assert ollama.asked == []


def test_filter_qa_is_partial_when_one_corpus_is_filtered(ws):
    filtered(ws, "papers")
    found = check(ws, "filter-qa")
    assert (found.state, found.summary) == ("partial", "1 of 2 corpora, 2 questions kept")
    assert found.details == ["reports: not filtered yet (no line in filtered.jsonl or rejected.jsonl)"]


def test_filter_qa_is_up_to_date_and_asks_ollama_once(filtered_all, ollama):
    assert check(filtered_all, "filter-qa") == ("up_to_date", "2 of 2 corpora, 4 questions kept", [])
    assert ollama.asked == [filtered_all.llm.qa_critic.model]


def test_filter_qa_counts_a_corpus_with_only_rejected_lines_as_filtered(ws):
    filtered(ws, "papers", kept=0, rejected=2)
    found = check(ws, "filter-qa")
    assert (found.state, found.summary) == ("partial", "1 of 2 corpora, 0 questions kept")


def test_filter_qa_is_unknown_when_nothing_recorded_how_the_output_was_built(filtered_all, ollama):
    """The finished study's question set predates the record."""
    filtering.filter_paths(filtered_all)["provenance"].unlink()
    found = check(filtered_all, "filter-qa")
    assert (found.state, found.summary) == ("unknown", "0 of 2 corpora, 4 questions kept")
    assert found.details == [f"{corpus}: nothing recorded how its output was built" for corpus in filtered_all.paths.corpora]
    assert ollama.asked == []


def test_filter_qa_is_stale_when_a_setting_changed_and_names_it(filtered_all, ollama):
    filtered_all.qa.critic_min_score = 3
    found = check(filtered_all, "filter-qa")
    assert (found.state, found.summary) == ("stale", "0 of 2 corpora, 4 questions kept")
    assert found.details[0] == "papers: made with other settings (critic_min_score: 4 -> 3)"
    assert ollama.asked == []                          # another setting is stale whatever the digest is


def test_filter_qa_asks_ollama_for_the_corpora_where_nothing_else_differs(ws, ollama):
    filtered(ws, "papers", settings=filter_settings_now(ws) | {"critic_min_score": 3})
    filtered(ws, "reports")
    found = check(ws, "filter-qa")
    assert (found.state, found.summary) == ("stale", "1 of 2 corpora, 4 questions kept")
    assert found.details == ["papers: made with other settings (critic_min_score: 3 -> 4)"]
    assert ollama.asked == [ws.llm.qa_critic.model]              # for `reports`, once


def test_filter_qa_is_stale_when_the_critic_prompt_changed(filtered_all, tmp_path):
    prompt = tmp_path / "qa_critic.md"
    prompt.write_bytes(filtered_all.prompts.qa_critic.read_bytes() + b"\n")
    filtered_all.prompts.qa_critic = prompt
    assert "critic_prompt_sha256" in check(filtered_all, "filter-qa").details[0]


@pytest.mark.parametrize("content", ["{cut off", '{"settings_by_corpus": []}', '{"other": {}}', "[]"])
def test_filter_qa_is_stale_when_the_provenance_cannot_be_read(filtered_all, content):
    path = filtering.filter_paths(filtered_all)["provenance"]
    path.write_text(content, encoding="utf-8")
    found = check(filtered_all, "filter-qa")
    assert found.state == "stale"
    assert found.details[0].startswith(f"papers: {config_module.shown_path(path)} can't be read (")


def test_filter_qa_is_stale_when_raw_jsonl_has_pairs_that_were_not_filtered(filtered_all):
    """`gen-qa` ran for the corpus since: the filter's carry-over warns about exactly this."""
    append_jsonl(generation.qa_paths(filtered_all)["raw"], pair("papers", 9))
    found = check(filtered_all, "filter-qa")
    assert (found.state, found.summary) == ("stale", "1 of 2 corpora, 4 questions kept")
    assert found.details == ["papers: raw.jsonl has 1 pair not filtered and lacks 0 filtered one(s): "
                             "run `chunkeval filter-qa --corpus papers`"]


def test_filter_qa_is_stale_when_raw_jsonl_lacks_filtered_pairs(ws):
    filtered(ws, "papers", raw=False)
    found = check(ws, "filter-qa")
    assert found.state == "stale"                       # stale wins over the other corpus, not filtered yet
    assert found.details[0] == ("papers: raw.jsonl has 0 pairs not filtered and lacks 3 filtered one(s): "
                                "run `chunkeval filter-qa --corpus papers`")


def edit_raw(cfg, change) -> None:
    """raw.jsonl as `gen-qa --recreate` would leave it for the pairs `change` edits (record by record)."""
    path = generation.qa_paths(cfg)["raw"]
    records = list(read_jsonl(path))
    for record in records:
        change(record)
    write_jsonl(path, records)


@pytest.mark.parametrize("field, value", [
    ("question", "A question the new prompt asked instead?"), ("answer", "Another answer."),
    ("question_type", "numeric"), ("kind", "two_span"), ("generator_model", "another-model"),
    ("evidence", [{"start": 0, "end": 4, "quote": "Rice", "match": "exact", "score": 100.0}]),
    ("meta", {"section_path": ["2. Methods"]}),
])
def test_filter_qa_is_stale_when_gen_qa_made_the_same_ids_again_with_other_content(filtered_all, field, value):
    """`gen-qa --corpus papers --recreate` with another prompt or model: a unit's id comes from its document, so the
    new pairs usually keep the ids of the old ones, and filtered.jsonl would keep the old questions."""
    assert check(filtered_all, "filter-qa").state == "up_to_date"
    edit_raw(filtered_all, lambda record: record.update({field: value}) if record["corpus"] == "papers" else None)
    found = check(filtered_all, "filter-qa")
    assert (found.state, found.summary) == ("stale", "1 of 2 corpora, 4 questions kept")
    assert found.details == ["papers: raw.jsonl has 3 pair(s) that differ from the filtered one(s) (papers_1:u0, "
                             "papers_1:u1, papers_1:u2): run `chunkeval filter-qa --corpus papers`"]


def test_filter_qa_names_what_differs_besides_the_ids(filtered_all):
    append_jsonl(generation.qa_paths(filtered_all)["raw"], pair("papers", 9))
    edit_raw(filtered_all, lambda record: record.update({"answer": "Changed."}) if record["id"] == "papers_1:u0" else None)
    assert check(filtered_all, "filter-qa").details == [
        "papers: raw.jsonl has 1 pair not filtered and lacks 0 filtered one(s) and 1 pair(s) that differ from the "
        "filtered one(s) (papers_1:u0): run `chunkeval filter-qa --corpus papers`"]


def test_filter_qa_names_at_most_five_pairs_that_differ(ws):
    filtered(ws, "papers", kept=8, rejected=0)
    edit_raw(ws, lambda record: record.update({"answer": "Changed."}))
    line = check(ws, "filter-qa").details[0]
    assert line.startswith("papers: raw.jsonl has 8 pair(s) that differ from the filtered one(s) (papers_1:u0, ")
    assert line.endswith(", …): run `chunkeval filter-qa --corpus papers`") and line.count(":u") == 5


def test_filter_qa_ignores_what_the_filter_adds_to_a_pair(filtered_all):
    """meta["filter"] is the critic's scores or the reasons of a rejection: it is in filtered.jsonl and rejected.jsonl
    only. A field an older raw.jsonl lacks counts as its default, as `filter-qa` loads it."""
    paths = filtering.filter_paths(filtered_all)
    for name, note in (("filtered", {"critic": {"groundedness": {"score": 5, "reason": "ok"}}}),
                       ("rejected", {"stage": "checks", "reasons": ["too short"]})):
        records = list(read_jsonl(paths[name]))
        for record in records:
            record["meta"] = {**record["meta"], "filter": note}
        write_jsonl(paths[name], records)
    edit_raw(filtered_all, lambda record: [record.pop("kind"), record.pop("generator_model")])
    assert check(filtered_all, "filter-qa") == ("up_to_date", "2 of 2 corpora, 4 questions kept", [])


def test_filter_qa_is_stale_when_a_pair_cannot_be_read(filtered_all):
    path = generation.qa_paths(filtered_all)["raw"]
    edit_raw(filtered_all, lambda record: record.update({"surprise": 1}))
    found = check(filtered_all, "filter-qa")
    assert (found.state, found.summary) == ("stale", "can't be read")
    assert found.details == [f"{config_module.shown_path(path)} can't be read (TypeError)"]


def test_filter_qa_is_up_to_date_after_the_real_stage_and_stale_when_a_pair_is_made_again(filter_stage, ollama):
    """On what `filtering.run` writes (a critic and an embedder replaced by fakes): the kept and the rejected pairs
    hold the critic's notes in meta["filter"], and still equal their raw pairs."""
    cfg, critic, pairs = filter_stage
    filtering.run(cfg, None, corpora=["papers"])
    ollama.digests[cfg.llm.qa_critic.model] = "sha256:fake"             # the digest `filter_stage` records
    found = check(cfg, "filter-qa")
    assert found.state == "partial" and found.details == [                      # the config's other corpus has none
        f"{corpus}: not filtered yet (no line in filtered.jsonl or rejected.jsonl)" for corpus in cfg.paths.corpora
        if corpus != "papers"]
    assert any(r["meta"].get("filter", {}).get("stage") for r in read_jsonl(filtering.filter_paths(cfg)["rejected"]))
    edit_raw(cfg, lambda record: record.update({"question": record["question"] + " (made again)"}))
    found = check(cfg, "filter-qa")
    assert found.state == "stale" and found.details[0].startswith("papers: raw.jsonl has 5 pair(s) that differ")


def test_filter_qa_stale_wins_over_unknown_and_both_are_listed(filtered_all):
    filtering.filter_paths(filtered_all)["provenance"].unlink()
    append_jsonl(generation.qa_paths(filtered_all)["raw"], pair("reports", 9))
    found = check(filtered_all, "filter-qa")
    assert found.state == "stale"
    assert found.details[0] == "papers: nothing recorded how its output was built"
    assert any(line.startswith("reports: raw.jsonl has 1 pair not filtered") for line in found.details)


def test_filter_qa_is_stale_when_a_file_cannot_be_read(filtered_all):
    path = filtering.filter_paths(filtered_all)["rejected"]
    path.write_text("{cut off\n[1]\n", encoding="utf-8")
    found = check(filtered_all, "filter-qa")
    assert (found.state, found.summary) == ("stale", "can't be read")
    assert found.details == [f"{config_module.shown_path(path)} can't be read (ValueError)"]


def test_filter_qa_never_asks_ollama_for_a_critic_on_openai(ws, ollama):
    ws.llm.qa_critic.provider, ws.llm.qa_critic.model = "openai", "gpt-4.1-2025-04-14"
    for corpus in ws.paths.corpora:
        filtered(ws, corpus, settings=json.loads(json.dumps(filtering.filter_settings(
            ws, filtering.critic_settings(ws, OLLAMA)))))
    assert check(ws, "filter-qa").state == "up_to_date"
    assert ollama.asked == []


def test_filter_qa_is_unknown_when_ollama_is_down_and_nothing_else_differs(filtered_all, ollama):
    ollama.up = False
    found = check(filtered_all, "filter-qa")
    assert (found.state, found.summary) == ("unknown", "0 of 2 corpora, 4 questions kept")
    why = f"Ollama not reachable at {OLLAMA} (ConnectionError)"
    assert found.details == [f"{corpus}: can't tell whether the critic is the one that filtered it: {why}"
                             for corpus in filtered_all.paths.corpora]
    assert ollama.asked == [filtered_all.llm.qa_critic.model]


def test_filter_qa_is_stale_when_something_else_differs_and_ollama_is_down(filtered_all, ollama):
    ollama.up = False
    filtered_all.qa.dedup_cosine_threshold = 0.9
    found = check(filtered_all, "filter-qa")
    assert found.state == "stale"
    assert found.details[0] == "papers: made with other settings (dedup_cosine_threshold: 0.92 -> 0.9)"
    assert ollama.asked == []                          # so the host's timeout isn't paid for nothing


def test_filter_qa_is_unknown_when_the_critic_is_not_pulled(filtered_all, ollama):
    model = filtered_all.llm.qa_critic.model
    del ollama.digests[model]
    found = check(filtered_all, "filter-qa")
    assert found.state == "unknown"
    assert found.details[0].endswith(f"Ollama model {model} is not pulled (ollama pull {model})")


def test_filter_qa_is_stale_when_the_critics_digest_is_known_and_differs(filtered_all, ollama):
    model = filtered_all.llm.qa_critic.model
    ollama.digests[model] = "sha256:re-pulled"
    found = check(filtered_all, "filter-qa")
    assert found.state == "stale"
    assert f'critic.digest: "sha256:{model}" -> "sha256:re-pulled"' in found.details[0]


# --- Ollama, asked once per `collect` ----------------------------------------------------------------

def test_ollama_is_asked_once_per_model_in_a_collect_and_nothing_is_kept_for_the_next(both_stages, ollama):
    """gen-qa and filter-qa each have records for two corpora: the generator and the critic are asked once each. A
    second `collect` asks again: nothing leaks from one to the next."""
    models = [both_stages.llm.qa_generator.model, both_stages.llm.qa_critic.model]
    first = status.collect(both_stages, KEY, "configs/default.yaml")
    assert ollama.asked == models
    states = {s["stage"]: s["state"] for s in first["stages"]}
    assert states["gen-qa"] == states["filter-qa"] == "up_to_date"
    status.collect(both_stages, KEY, "configs/default.yaml")
    assert ollama.asked == models * 2
    assert status._SESSION.get() is None


def test_a_model_two_roles_share_is_asked_once(both_stages, ollama):
    both_stages.llm.qa_critic.model = both_stages.llm.qa_generator.model
    status.collect(both_stages, KEY, "configs/default.yaml")
    assert ollama.asked == [both_stages.llm.qa_generator.model]


def test_no_model_is_asked_again_once_ollama_failed_to_answer_and_the_next_collect_tries_again(both_stages, ollama):
    ollama.up = False
    down = status.collect(both_stages, KEY, "configs/default.yaml")
    assert ollama.asked == [both_stages.llm.qa_generator.model]       # the critic isn't asked once the server failed
    stages = {s["stage"]: s for s in down["stages"]}
    assert stages["gen-qa"]["state"] == stages["filter-qa"]["state"] == "unknown"
    assert f"Ollama not reachable at {OLLAMA} (ConnectionError)" in stages["filter-qa"]["details"][0]
    ollama.up = True
    again = status.collect(both_stages, KEY, "configs/default.yaml")
    assert {s["stage"]: s["state"] for s in again["stages"]}["filter-qa"] == "up_to_date"


def test_a_model_that_is_not_pulled_does_not_stop_the_others_being_asked(both_stages, ollama):
    del ollama.digests[both_stages.llm.qa_generator.model]
    report = status.collect(both_stages, KEY, "configs/default.yaml")
    assert ollama.asked == [both_stages.llm.qa_generator.model, both_stages.llm.qa_critic.model]
    assert {s["stage"]: s["state"] for s in report["stages"]}["filter-qa"] == "up_to_date"


# --- retrieve ----------------------------------------------------------------------------------------

def retrieval_files(cfg, retriever: str | None = None) -> list[Path]:
    """The retrieval files of the stage's one corpus and variant: one retriever's, or all."""
    return [retrieval.retrieval_path(cfg, r, "papers", "sentence_overlap")
            for r in ([retriever] if retriever else [*cfg.retrieval.embedders, *retrieval.BASELINES])]


def metrics_table(cfg) -> Path:
    return cfg.paths.runs_dir / cfg.run_id / "metrics" / "retrieval_per_question.parquet"


def stamp(paths, offset: float) -> None:
    """Set the time of each file and, for a retrieval file, of its provenance file too."""
    for path in paths:
        at(path, offset)
        if path.name.endswith(".jsonl"):
            at(retrieval.provenance_path(path), offset)


@pytest.fixture
def retrieved(offline):
    """The `offline` workspace (one corpus, one variant, three questions) after `retrieve`: four retrieval files (two
    embedders and the two baselines) and the metrics table."""
    retrieve(offline)
    score(offline)
    return offline


def test_retrieve_is_missing_without_questions(ws):
    found = check(ws, "retrieve")
    assert (found.state, found.summary) == ("missing", "no questions")
    assert found.details == [f"{config_module.shown_path(filtering.filter_paths(ws)['filtered'])} doesn't exist, so "
                             "there is nothing to retrieve: run `chunkeval filter-qa` first"]


def test_retrieve_is_missing_when_the_question_file_has_no_question_of_the_corpora(offline):
    write_jsonl(filtering.filter_paths(offline)["filtered"], [pair("elsewhere", 0)])
    found = check(offline, "retrieve")
    assert (found.state, found.summary) == ("missing", "no questions")
    assert "has no question of" in found.details[0]


def test_retrieve_is_stale_when_the_question_file_cannot_be_read(offline):
    path = filtering.filter_paths(offline)["filtered"]
    path.write_text("{cut off\n{}\n", encoding="utf-8")
    found = check(offline, "retrieve")
    assert (found.state, found.summary) == ("stale", "can't be read")
    assert found.details == [f"{config_module.shown_path(path)} can't be read (ValueError)"]


def test_retrieve_is_missing_before_it_ran(offline):
    found = check(offline, "retrieve")
    assert (found.state, found.summary) == ("missing", "0 of 4 retrieval files")
    assert found.details[:2] == ["bge_m3/papers: 1 of 1 retrieval files not made: sentence_overlap",
                                 "qwen3_06b/papers: 1 of 1 retrieval files not made: sentence_overlap"]
    assert found.details[-1] == f"{config_module.shown_path(metrics_table(offline))} doesn't exist: run `chunkeval retrieve`"


def test_retrieve_is_up_to_date_after_retrieve(retrieved):
    assert check(retrieved, "retrieve") == ("up_to_date", "4 of 4 retrieval files", [])


def test_retrieve_is_up_to_date_with_the_table_as_a_csv(retrieved):
    table = metrics_table(retrieved)
    pd.read_parquet(table).to_csv(table.with_suffix(".csv"), index=False)
    table.unlink()
    assert check(retrieved, "retrieve") == ("up_to_date", "4 of 4 retrieval files", [])


def test_retrieve_needs_no_weaviate_and_no_embedder(retrieved, monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("status must not use this")
    monkeypatch.setattr(indexing, "connect", refuse)
    monkeypatch.setattr(retrieval, "WeaviateRetriever", refuse)
    monkeypatch.setattr(retrieval, "Embedder", refuse)
    assert check(retrieved, "retrieve").state == "up_to_date"


def test_retrieve_is_partial_when_some_files_are_missing(retrieved):
    retrieval.provenance_path(retrieval_files(retrieved, "qwen3_06b")[0]).unlink()
    found = check(retrieved, "retrieve")
    assert (found.state, found.summary) == ("partial", "3 of 4 retrieval files")
    assert found.details == ["qwen3_06b/papers: 1 of 1 retrieval files not made: sentence_overlap"]


def test_retrieve_is_partial_without_the_table_when_the_files_are_there(retrieved):
    metrics_table(retrieved).unlink()
    found = check(retrieved, "retrieve")
    assert (found.state, found.summary) == ("partial", "4 of 4 retrieval files")
    assert found.details == [f"{config_module.shown_path(metrics_table(retrieved))} doesn't exist: run `chunkeval retrieve`"]


def test_retrieve_is_stale_when_a_file_is_newer_than_the_table(retrieved):
    stamp([metrics_table(retrieved)], 100)
    stamp(retrieval_files(retrieved), 50)
    assert check(retrieved, "retrieve").state == "up_to_date"            # older, or as old: fine
    stamp(retrieval_files(retrieved, "oracle"), 100)
    assert check(retrieved, "retrieve").state == "up_to_date"
    at(retrieval.provenance_path(retrieval_files(retrieved, "oracle")[0]), 101)
    found = check(retrieved, "retrieve")
    assert (found.state, found.summary) == ("stale", "4 of 4 retrieval files")
    assert found.details == ["retrieval_per_question.parquet: 1 of 8 retrieval files newer than it (the last retrieve "
                             "didn't finish: it writes the table last): oracle/papers_sentence_overlap.provenance.json"]


def test_retrieve_names_at_most_five_files_newer_than_the_table(retrieved):
    stamp([metrics_table(retrieved)], 10)
    stamp(retrieval_files(retrieved), 20)
    line = check(retrieved, "retrieve").details[0]
    assert line.startswith("retrieval_per_question.parquet: 8 of 8 retrieval files newer") and line.endswith("…")


def test_retrieve_is_stale_when_no_retrieval_file_is_behind_the_table(retrieved):
    for path in retrieval_files(retrieved):
        retrieval.provenance_path(path).unlink()
        path.unlink()
    found = check(retrieved, "retrieve")
    assert (found.state, found.summary) == ("stale", "0 of 4 retrieval files")
    assert found.details[-1] == (f"{config_module.shown_path(metrics_table(retrieved))} has no retrieval file behind "
                                 "it: run `chunkeval retrieve`")


def test_retrieve_is_stale_when_the_chunks_changed_and_names_the_key(retrieved):
    path = retrieved.paths.data_dir / "chunks" / "papers" / "sentence_overlap.jsonl"
    chunks = load_chunks(path)
    write_jsonl(path, chunks[:-1])
    found = check(retrieved, "retrieve")
    assert (found.state, found.summary) == ("stale", "0 of 4 retrieval files")
    assert found.details[0] == ("bge_m3/papers: 1 of 1 retrieval files made from other inputs (`retrieve` redoes "
                                "them): sentence_overlap (chunks_sha256 differ)")


def test_retrieve_is_stale_when_the_questions_changed(retrieved):
    questions = list(read_jsonl(filtering.filter_paths(retrieved)["filtered"]))
    questions[0]["question"] += " (reworded)"
    write_jsonl(filtering.filter_paths(retrieved)["filtered"], questions)
    found = check(retrieved, "retrieve")
    assert found.state == "stale" and "(questions_sha256 differ)" in found.details[0]


def test_retrieve_is_stale_when_the_query_prompt_or_the_mode_changed(retrieved):
    retrieved.retrieval.mode = "hybrid"
    found = check(retrieved, "retrieve")
    assert found.state == "stale"
    assert "sentence_overlap (mode, hybrid_alpha differ)" in found.details[0]
    assert "oracle" not in " ".join(found.details)                         # the baselines don't read the mode


def test_retrieve_is_stale_when_k_max_changed_for_every_retriever(retrieved):
    retrieved.retrieval.k_max = 4
    found = check(retrieved, "retrieve")
    assert (found.state, found.summary) == ("stale", "0 of 4 retrieval files")
    assert len(found.details) == 4 and all("(k_max differ)" in line for line in found.details)


def test_retrieve_is_stale_when_the_chunk_file_is_gone(retrieved):
    (retrieved.paths.data_dir / "chunks" / "papers" / "sentence_overlap.jsonl").unlink()
    found = check(retrieved, "retrieve")
    assert (found.state, found.summary) == ("stale", "0 of 4 retrieval files")
    assert found.details[0] == ("bge_m3/papers: 1 of 1 retrieval files whose chunk file is gone: sentence_overlap")


def test_retrieve_is_missing_when_the_chunk_file_is_gone_and_nothing_was_retrieved(offline):
    (offline.paths.data_dir / "chunks" / "papers" / "sentence_overlap.jsonl").unlink()
    assert check(offline, "retrieve").state == "missing"


def test_retrieve_is_stale_when_a_provenance_cannot_be_read(retrieved):
    retrieval.provenance_path(retrieval_files(retrieved, "oracle")[0]).write_text("{cut off", encoding="utf-8")
    found = check(retrieved, "retrieve")
    assert (found.state, found.summary) == ("stale", "3 of 4 retrieval files")
    assert found.details[0] == ("oracle/papers: 1 of 1 retrieval files whose provenance can't be read (JSONDecodeError): "
                                "sentence_overlap")


def test_retrieve_is_stale_when_a_provenance_is_not_a_mapping(retrieved):
    retrieval.provenance_path(retrieval_files(retrieved, "oracle")[0]).write_text("[1]", encoding="utf-8")
    found = check(retrieved, "retrieve")
    assert found.state == "stale" and "whose provenance can't be read (not a mapping)" in found.details[0]


def test_retrieve_is_stale_when_the_chunk_file_cannot_be_read(retrieved):
    (retrieved.paths.data_dir / "chunks" / "papers" / "sentence_overlap.jsonl").write_text("{cut off\n{}\n", encoding="utf-8")
    found = check(retrieved, "retrieve")
    assert found.state == "stale"
    assert found.details[0] == ("bge_m3/papers: 1 of 1 retrieval files whose chunk file can't be read (ValueError): "
                                "sentence_overlap")


def test_retrieve_reads_each_chunk_file_once_for_all_its_retrievers(retrieved, monkeypatch):
    calls = []
    real = retrieval.variant_chunks
    monkeypatch.setattr(retrieval, "variant_chunks", lambda *args: calls.append(args) or real(*args))
    assert check(retrieved, "retrieve").state == "up_to_date"
    assert len(calls) == 1


def test_retrieve_writes_nothing(retrieved):
    folders = (retrieved.paths.data_dir, retrieved.paths.runs_dir)
    before = [snapshot(folder) for folder in folders]
    check(retrieved, "retrieve")
    assert [snapshot(folder) for folder in folders] == before


# --- answer ------------------------------------------------------------------------------------------

def answer_files(cfg) -> list[Path]:
    return [answering.answer_path(cfg, "papers", setup) for _, _, setup in ragas_eval.setups(cfg)]


@pytest.fixture
def answered(answers, ollama):
    """The `answers` workspace after `answer` with its fake generator, whose Ollama digest is "sha256:fake"; the
    fake Ollama of the status tests agrees. Returns the config."""
    cfg, generator, pairs = answers
    ollama.digests[cfg.llm.rag_generator.model] = "sha256:fake"
    answer(cfg)
    return cfg


def test_answer_is_missing_without_questions(ws):
    found = check(ws, "answer")
    assert (found.state, found.summary) == ("missing", "no questions")
    assert found.details[0].endswith("so there is nothing to answer: run `chunkeval filter-qa` first")


def test_answer_is_missing_before_it_ran(answers, ollama):
    cfg = answers[0]
    found = check(cfg, "answer")
    assert (found.state, found.summary) == ("missing", "0 of 2 answer files")
    assert found.details == ["papers: 2 of 2 answer files not made: sentence_overlap, gold_passage"]
    assert ollama.asked == []


def test_answer_is_up_to_date_after_answer(answered, ollama):
    assert check(answered, "answer") == ("up_to_date", "2 of 2 answer files", [])
    assert ollama.asked == [answered.llm.rag_generator.model]


def test_answer_asks_nothing_of_weaviate_or_the_generator(answered, answers, monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("status must not use this")
    monkeypatch.setattr(indexing, "connect", refuse)
    monkeypatch.setattr(answering, "ChatLLM", refuse)
    assert check(answered, "answer").state == "up_to_date"


def test_answer_is_partial_when_a_file_is_missing(answered):
    answering.provenance_path(answer_files(answered)[1]).unlink()
    found = check(answered, "answer")
    assert (found.state, found.summary) == ("partial", "1 of 2 answer files")
    assert found.details == ["papers: 1 of 2 answer files not made: gold_passage"]


def test_answer_is_stale_when_the_questions_changed(answered):
    path = filtering.filter_paths(answered)["filtered"]
    records = list(read_jsonl(path))
    records[0]["question"] += " (reworded)"
    write_jsonl(path, records)
    found = check(answered, "answer")
    assert (found.state, found.summary) == ("stale", "0 of 2 answer files")
    assert found.details == ["papers: 2 of 2 answer files out of date (is missing or older than the current questions, "
                             "retrieval, document titles or answer prompt: `chunkeval answer` redoes them): "
                             "sentence_overlap, gold_passage"]


def test_answer_is_stale_when_a_document_was_retitled(answered):
    path = answered.paths.data_dir / "parsed" / "papers" / "tiny.json"
    record = json.loads(path.read_text(encoding="utf-8"))
    write_json(path, {**record, "title": "Another title"})
    found = check(answered, "answer")
    assert (found.state, found.summary) == ("stale", "0 of 2 answer files")
    assert "document titles or answer prompt" in found.details[0]


def test_answer_is_stale_when_the_prompt_changed(answered, tmp_path):
    prompt = tmp_path / "rag_answer.md"                  # a copy: prompts/*.md are never edited
    prompt.write_bytes(answered.prompts.rag_answer.read_bytes() + b"\n")
    answered.prompts.rag_answer = prompt
    assert check(answered, "answer").state == "stale"


def test_answer_is_stale_when_top_k_changed_but_not_for_the_gold_passage(answered):
    answered.retrieval.top_k = 2
    found = check(answered, "answer")
    assert (found.state, found.summary) == ("stale", "1 of 2 answer files")           # no retrieval behind the gold passage
    assert found.details == ["papers: 1 of 2 answer files out of date (is missing or older than the current questions, "
                             "retrieval, document titles or answer prompt: `chunkeval answer` redoes them): "
                             "sentence_overlap"]


def test_answer_is_stale_when_the_retrieval_changed(answered):
    retrieved_files = retrieval.retrieval_path(answered, answered.embedding.primary, "papers", "sentence_overlap")
    answered.retrieval.k_max = 4                         # the retrieval behind the answers is not the one now
    found = check(answered, "answer")
    assert found.state == "stale" and retrieved_files.exists()
    assert "sentence_overlap" in found.details[0]


def test_answer_is_stale_when_the_generator_is_another_one_and_names_what_differs(answered, ollama):
    answered.llm.rag_generator.temperature = 0.5
    answered.llm.rag_generator.max_tokens = 256
    found = check(answered, "answer")
    assert (found.state, found.summary) == ("stale", "0 of 2 answer files")
    assert found.details == ["papers: 2 of 2 answer files out of date (was answered by another generator (max_tokens, "
                             "temperature differ from the config's): `chunkeval answer` redoes them): "
                             "sentence_overlap, gold_passage"]
    assert ollama.asked == []                              # something else differs: Ollama isn't asked


def test_answer_is_stale_when_the_chunk_file_is_gone_but_not_for_the_gold_passage(answered):
    (answered.paths.data_dir / "chunks" / "papers" / "sentence_overlap.jsonl").unlink()
    found = check(answered, "answer")
    assert (found.state, found.summary) == ("stale", "1 of 2 answer files")
    assert found.details == ["papers: 1 of 2 answer files whose chunk file is gone: sentence_overlap"]


@pytest.mark.parametrize("content, error", [("{cut off", "JSONDecodeError"), ("[1]", "AttributeError")])
def test_answer_is_stale_when_a_provenance_cannot_be_read(answered, content, error):
    answering.provenance_path(answer_files(answered)[0]).write_text(content, encoding="utf-8")
    found = check(answered, "answer")
    assert (found.state, found.summary) == ("stale", "1 of 2 answer files")
    assert found.details == ["papers: 1 of 2 answer files whose provenance, chunk file or parsed titles can't be read "
                             f"({error}): sentence_overlap"]


def test_answer_is_stale_when_the_generators_digest_differs(answered, ollama):
    ollama.digests[answered.llm.rag_generator.model] = "sha256:re-pulled"
    found = check(answered, "answer")
    assert (found.state, found.summary) == ("stale", "0 of 2 answer files")
    assert found.details == ["papers: 2 of 2 answer files made by another build of the generator model (its Ollama "
                             "digest differs: `chunkeval answer` asks again): sentence_overlap, gold_passage"]


def test_answer_is_unknown_when_ollama_is_down_and_asked_once(answered, ollama):
    ollama.up = False
    found = check(answered, "answer")
    assert (found.state, found.summary) == ("unknown", "0 of 2 answer files")
    assert found.details == [f"papers: 2 of 2 answer files whose generator's digest can't be checked (Ollama not "
                             f"reachable at {OLLAMA} (ConnectionError)): sentence_overlap, gold_passage"]
    assert ollama.asked == [answered.llm.rag_generator.model]


def test_answer_is_unknown_when_the_model_is_not_pulled(answered, ollama):
    model = answered.llm.rag_generator.model
    del ollama.digests[model]
    found = check(answered, "answer")
    assert found.state == "unknown"
    assert f"Ollama model {model} is not pulled (ollama pull {model})" in found.details[0]


def test_answer_is_unknown_without_ollama_base_url(answered, ollama):
    found = check(answered, "answer", Secrets(weaviate_api_key="key"))
    assert found.state == "unknown" and "OLLAMA_BASE_URL is not set" in found.details[0]
    assert ollama.asked == []


def test_answer_is_stale_when_one_file_is_out_of_date_and_ollama_is_down(answered, ollama):
    ollama.up = False
    answering.provenance_path(answer_files(answered)[1]).write_text(
        json.dumps({**json.loads(answering.provenance_path(answer_files(answered)[1]).read_text(encoding="utf-8")),
                    "titles_sha256": "0" * 64}), encoding="utf-8")
    found = check(answered, "answer")
    assert found.state == "stale"                                   # stale wins over unknown
    assert any(line.startswith("papers: 1 of 2 answer files out of date") for line in found.details)
    assert any(line.startswith("papers: 1 of 2 answer files whose generator's digest can't be checked")
               for line in found.details)


def test_answer_needs_no_ollama_for_a_generator_on_openai(answers, ollama):
    """The digest is recorded as None for an OpenAI generator, and it is never asked."""
    cfg, generator, _ = answers
    cfg.llm.rag_generator.provider, cfg.llm.rag_generator.model = "openai", "gpt-4.1-2025-04-14"
    generator.provider = "openai"                            # what the stage's `ChatLLM` (here a fake) reports
    answer(cfg)
    assert check(cfg, "answer") == ("up_to_date", "2 of 2 answer files", [])
    assert ollama.asked == []


def test_answer_writes_nothing(answered):
    folders = (answered.paths.data_dir, answered.paths.runs_dir, answered.paths.llm_cache_dir)
    before = [snapshot(folder) for folder in folders]
    check(answered, "answer")
    assert [snapshot(folder) for folder in folders] == before


# --- eval --------------------------------------------------------------------------------------------

def ragas_table(cfg) -> Path:
    return cfg.paths.runs_dir / cfg.run_id / "ragas" / "per_question.parquet"


def details_file(cfg) -> Path:
    return ragas_table(cfg).with_name("details.jsonl")


@pytest.fixture
def scored(evaluated):
    """The `evaluated` workspace after `eval` with its fake judge (three questions in two setups: six rows)."""
    cfg, client = evaluated
    evaluate(cfg)
    return cfg


def test_eval_is_missing_without_questions(ws):
    found = check(ws, "eval")
    assert (found.state, found.summary) == ("missing", "no questions")
    assert found.details[0].endswith("so there is nothing to evaluate: run `chunkeval filter-qa` first")


def test_eval_is_missing_before_it_ran(evaluated):
    cfg, client = evaluated
    found = check(cfg, "eval")
    assert (found.state, found.summary) == ("missing", "0 of 6 rows")
    assert found.details == [f"{config_module.shown_path(ragas_table(cfg))} doesn't exist: run `chunkeval eval`"]


def test_eval_is_up_to_date_after_eval_and_judges_nothing(scored, monkeypatch):
    """The probe makes one row per setup again from the judge cache, and never builds a judge or a client or touches
    the network."""
    def refuse(*args, **kwargs):
        raise AssertionError("status must not use this")
    monkeypatch.setattr(ragas_eval, "judge_client", refuse)
    monkeypatch.setattr(ragas_eval, "Judge", refuse)
    monkeypatch.setattr(ragas_eval, "Embedder", refuse)
    monkeypatch.setattr(socket.socket, "connect", refuse)
    assert check(scored, "eval") == ("up_to_date", "6 of 6 rows", [])


def test_eval_asks_the_judge_cache_once_for_every_corpus(scored, monkeypatch):
    reads = []
    real = status.read_jsonl
    monkeypatch.setattr(status, "read_jsonl", lambda path: reads.append(Path(path).name) or real(path))
    assert check(scored, "eval").state == "up_to_date"
    assert reads.count("ragas_cache.jsonl") == 1 and reads.count("details.jsonl") == 1


def test_eval_is_up_to_date_with_the_table_as_a_csv(scored):
    table = ragas_table(scored)
    pd.read_parquet(table).to_csv(table.with_suffix(".csv"), index=False)
    table.unlink()
    assert check(scored, "eval") == ("up_to_date", "6 of 6 rows", [])


def test_eval_is_stale_when_the_table_cannot_be_read(scored):
    ragas_table(scored).write_bytes(b"not a parquet file")
    found = check(scored, "eval")
    assert (found.state, found.summary) == ("stale", "0 of 6 rows")
    assert found.details[0].startswith(f"{config_module.shown_path(ragas_table(scored))} can't be read (")


def test_eval_is_missing_for_a_corpus_without_rows_in_the_table(scored):
    table = pd.read_parquet(ragas_table(scored))
    table.assign(corpus="elsewhere").to_parquet(ragas_table(scored), index=False)
    found = check(scored, "eval")
    assert (found.state, found.summary) == ("missing", "0 of 6 rows")
    assert found.details == ["papers: no rows in per_question.parquet: run `chunkeval eval`"]


def test_eval_is_partial_after_a_pilot(evaluated):
    cfg, client = evaluated
    evaluate(cfg, pilot=2)
    found = check(cfg, "eval")
    assert (found.state, found.summary) == ("partial", "0 of 6 rows")
    assert found.details == ["papers: a pilot of 2 questions (`eval --pilot 2`): run `chunkeval eval` without --pilot "
                             "for the sample of 3"]


def summary_file(cfg) -> Path:
    return cfg.paths.runs_dir / cfg.run_id / "ragas_summary.json"


def test_eval_is_stale_for_a_smaller_sample_size_that_no_pilot_made(evaluated):
    """Scored with ragas.sample_per_corpus 2, the config now says 3: the table's questions are the start of the
    sample (`ragas_sample` is a prefix ranking), but `eval` recorded no pilot, so it is another sample size."""
    cfg, client = evaluated
    cfg.ragas.sample_per_corpus = 2
    evaluate(cfg)
    assert check(cfg, "eval").state == "up_to_date"
    cfg.ragas.sample_per_corpus = 3
    found = check(cfg, "eval")
    assert (found.state, found.summary) == ("stale", "0 of 6 rows")
    assert found.details == ["papers: the 4 rows in per_question.parquet aren't the current Ragas sample "
                             "(ragas.sample_per_corpus 3): run `chunkeval eval`"]


def test_eval_agrees_with_the_report_on_a_table_of_a_smaller_sample_size(reported):
    """The report refuses that table; status must not call it a pilot to run `eval --pilot` for."""
    reported.ragas.sample_per_corpus = 2
    evaluate(reported)
    reported.ragas.sample_per_corpus = 3
    with pytest.raises(RuntimeError, match="aren't the current Ragas sample"):
        load_inputs(reported)
    assert check(reported, "eval").state == "stale"


def test_eval_is_partial_only_for_the_pilot_the_summary_records(evaluated):
    cfg, client = evaluated
    evaluate(cfg, pilot=2)
    assert json.loads(summary_file(cfg).read_text(encoding="utf-8"))["pilot"] == 2
    assert check(cfg, "eval").state == "partial"
    summary_file(cfg).unlink()                                    # no record: no pilot, so another sample
    found = check(cfg, "eval")
    assert (found.state, found.summary) == ("stale", "0 of 6 rows")
    assert "aren't the current Ragas sample" in found.details[0]
    write_json(summary_file(cfg), {"pilot": None, "by_corpus": {}})
    assert check(cfg, "eval").state == "stale"
    write_json(summary_file(cfg), {"pilot": 1, "by_corpus": {}})  # a pilot of 1 question didn't make these rows
    assert check(cfg, "eval").state == "stale"
    write_json(summary_file(cfg), {"pilot": 2, "by_corpus": {}})
    assert check(cfg, "eval").state == "partial"


def test_eval_leaves_a_corpus_the_pilot_was_not_given_to_at_the_full_sample(scored):
    """`eval --pilot 2 --corpus other` records pilot 2, and applies it to `other` only: a corpus outside `--corpus`
    keeps the full sample, which is what the table holds for `papers` here."""
    write_json(summary_file(scored), {"pilot": 2, "by_corpus": {}})
    assert check(scored, "eval") == ("up_to_date", "6 of 6 rows", [])


@pytest.mark.parametrize("content, error", [("{cut off", "JSONDecodeError"), ("[1]", "AttributeError"),
                                           ('{"pilot": "two"}', "TypeError"), ('{"pilot": true}', "TypeError")])
def test_eval_is_stale_when_the_summary_cannot_be_read(scored, content, error):
    """Bad JSON or a summary that isn't a mapping stops `chunkeval report` too; a `pilot` that is no number (`"two"`,
    `true`) it takes as a pilot and goes on, and status is stricter there. Status names the file and goes on with the
    rows."""
    summary_file(scored).write_text(content, encoding="utf-8")
    found = check(scored, "eval")
    assert (found.state, found.summary) == ("stale", "6 of 6 rows")
    assert found.details == [f"{config_module.shown_path(summary_file(scored))} can't be read ({error}): "
                             "run `chunkeval eval`"]


def test_eval_without_a_summary_has_no_pilot_and_does_not_crash(scored):
    summary_file(scored).unlink()
    assert check(scored, "eval") == ("up_to_date", "6 of 6 rows", [])


def test_eval_is_stale_when_the_sample_size_changed(scored):
    scored.ragas.sample_per_corpus = 2
    found = check(scored, "eval")
    assert (found.state, found.summary) == ("stale", "0 of 4 rows")
    assert found.details == ["papers: the 6 rows in per_question.parquet aren't the current Ragas sample "
                             "(ragas.sample_per_corpus 2): run `chunkeval eval`"]


def test_eval_is_stale_when_the_table_has_rows_the_sample_does_not(scored):
    table = pd.read_parquet(ragas_table(scored))
    table.iloc[:-1].to_parquet(ragas_table(scored), index=False)          # one row short of the sample, not a pilot
    found = check(scored, "eval")
    assert found.state == "stale" and "aren't the current Ragas sample" in found.details[0]


def test_eval_is_stale_when_an_answer_changed_but_its_provenance_did_not(scored):
    path = answering.answer_path(scored, "papers", "sentence_overlap")
    lines = list(read_jsonl(path))
    lines[0]["response"] += " (edited)"
    write_jsonl(path, lines)
    found = check(scored, "eval")
    assert (found.state, found.summary) == ("stale", "0 of 6 rows")
    assert found.details == ["papers: 1 row scored on other answers or questions, or missing from details.jsonl: run "
                             "`chunkeval eval`"]


def test_eval_is_stale_when_the_answers_are_older_than_the_questions(scored):
    path = filtering.filter_paths(scored)["filtered"]
    records = list(read_jsonl(path))
    records[0]["question"] += " (reworded)"
    write_jsonl(path, records)
    found = check(scored, "eval")
    assert (found.state, found.summary) == ("stale", "0 of 6 rows")
    assert found.details[0].startswith("papers: the table has rows, but ")
    assert found.details[0].endswith(": run `chunkeval answer` first")
    assert "is missing or older than the current questions" in found.details[0]


def test_eval_is_stale_when_the_answers_are_by_another_generator(scored):
    scored.llm.rag_generator.temperature = 0.5
    found = check(scored, "eval")
    assert found.state == "stale" and "was answered by another generator (temperature differ" in found.details[0]


def test_eval_is_stale_without_details_jsonl_or_with_it_unreadable(scored):
    path = details_file(scored)
    shown = config_module.shown_path(path)
    saved = path.read_bytes()
    path.unlink()
    assert check(scored, "eval").details == [f"papers: {shown} doesn't exist: run `chunkeval eval`"]
    path.write_bytes(b"{cut off\n" + saved)
    found = check(scored, "eval")
    assert (found.state, found.details) == ("stale", [f"papers: {shown} can't be read (ValueError): run `chunkeval eval`"])


def test_eval_is_stale_when_a_details_line_is_missing_or_differs(scored):
    path = details_file(scored)
    lines = list(read_jsonl(path))
    write_jsonl(path, lines[:-1])
    found = check(scored, "eval")
    assert found.state == "stale"
    assert found.details == ["papers: 1 row scored on other answers or questions, or missing from details.jsonl: run "
                             "`chunkeval eval`"]
    lines[0]["question"] = "Another question?"
    write_jsonl(path, lines)
    assert check(scored, "eval").state == "stale"


def test_eval_is_stale_when_the_judge_settings_changed_and_names_the_setups(scored):
    scored.llm.judge.temperature = 0.3                      # part of every call's key: no call is in the cache now
    found = check(scored, "eval")
    assert (found.state, found.summary) == ("stale", "0 of 6 rows")
    assert found.details == ["papers: 2 of 2 setups scored with other judge settings or calls than the cache holds now "
                             "(`chunkeval eval` would re-score: check `eval --dry-run` first): sentence_overlap, "
                             "gold_passage"]


@pytest.fixture
def probed_calls(monkeypatch):
    """The judge calls of the probe's rows: the keys a `CachedJudge` found, filled by each `check` of `eval`."""
    judges = []

    class Spy(ragas_eval.CachedJudge):
        def __init__(self, *args):
            super().__init__(*args)
            judges.append(self)

    monkeypatch.setattr(ragas_eval, "CachedJudge", Spy)
    return lambda: set().union(*(judge.cached for judge in judges))


def test_eval_is_stale_when_a_call_of_the_probe_is_missing_from_the_judge_cache(scored, probed_calls):
    assert check(scored, "eval").state == "up_to_date"
    path = ragas_eval.ragas_cache_path(scored)
    one = sorted(probed_calls())[0]
    write_jsonl(path, [r for r in read_jsonl(path) if r["key"] != one])
    found = check(scored, "eval")
    assert (found.state, found.summary) == ("stale", "0 of 6 rows")
    assert found.details[0].startswith("papers: ") and "setups scored with other judge settings or calls than the " \
                                                       "cache holds now" in found.details[0]


def test_eval_looks_at_one_row_per_setup_so_a_call_of_another_row_can_be_missing(scored, probed_calls):
    """The limit of the probe, which `eval --dry-run` closes: it names every call `eval` would pay for."""
    assert check(scored, "eval").state == "up_to_date"
    path = ragas_eval.ragas_cache_path(scored)
    needed = probed_calls()
    records = list(read_jsonl(path))
    others = [r for r in records if r["key"] not in needed]
    assert others                                                    # the rows the probe doesn't look at
    write_jsonl(path, [r for r in records if r["key"] in needed])
    assert check(scored, "eval").state == "up_to_date"


def test_eval_is_stale_when_the_judge_cache_cannot_be_read(scored):
    path = ragas_eval.ragas_cache_path(scored)
    path.write_text("{cut off\n{}\n", encoding="utf-8")
    found = check(scored, "eval")
    assert (found.state, found.summary) == ("stale", "0 of 6 rows")
    assert found.details == [f"papers: the judge cache {config_module.shown_path(path)} can't be read (ValueError)"]


def test_eval_is_stale_without_the_judge_cache(scored):
    ragas_eval.ragas_cache_path(scored).unlink()
    assert check(scored, "eval").state == "stale"


def test_eval_probes_one_row_per_setup_and_not_every_row(scored, monkeypatch):
    rows = []
    real = ragas_eval.judge_rows
    monkeypatch.setattr(ragas_eval, "judge_rows", lambda judge, items: rows.append(len(items)) or real(judge, items))
    assert check(scored, "eval").state == "up_to_date"
    assert rows == [1, 1]


# A judge on Ollama: its digest is part of every call's key.

@pytest.fixture
def ollama_judged(evaluated, ollama, monkeypatch):
    """The `evaluated` workspace with the judge on Ollama (digest "sha256:judge", which `eval` asks for through
    `ragas_eval.ollama_model_digest`), scored."""
    cfg, client = evaluated
    cfg.llm.judge.provider, cfg.llm.judge.model = "ollama", "judge-model"
    ollama.digests["judge-model"] = "sha256:judge"
    monkeypatch.setattr(ragas_eval, "ollama_model_digest", lambda base_url, model: "sha256:judge")
    monkeypatch.setattr(ragas_eval, "unload_ollama_model", lambda base_url, model: None)
    evaluate(cfg)
    ollama.asked.clear()
    return cfg


def test_eval_with_an_ollama_judge_is_up_to_date_when_its_digest_is_the_same(ollama_judged, ollama):
    assert check(ollama_judged, "eval") == ("up_to_date", "6 of 6 rows", [])
    assert ollama.asked == ["judge-model"]


def test_eval_with_an_ollama_judge_is_stale_when_its_digest_differs(ollama_judged, ollama):
    ollama.digests["judge-model"] = "sha256:re-pulled"
    found = check(ollama_judged, "eval")
    assert found.state == "stale" and "setups scored with other judge settings" in found.details[0]


def test_eval_with_an_ollama_judge_is_unknown_when_ollama_is_down_and_asked_once(ollama_judged, ollama):
    ollama.up = False
    found = check(ollama_judged, "eval")
    assert (found.state, found.summary) == ("unknown", "0 of 6 rows")
    assert found.details == [f"papers: the judge's digest can't be had, so its calls can't be looked up: Ollama not "
                             f"reachable at {OLLAMA} (ConnectionError)"]
    assert ollama.asked == ["judge-model"]


def test_eval_with_an_ollama_judge_is_unknown_when_the_model_is_not_pulled(ollama_judged, ollama):
    del ollama.digests["judge-model"]
    found = check(ollama_judged, "eval")
    assert found.state == "unknown" and "Ollama model judge-model is not pulled" in found.details[0]


def test_eval_asks_ollama_nothing_for_a_judge_on_openai(scored, ollama):
    assert check(scored, "eval").state == "up_to_date"
    assert ollama.asked == []


def test_eval_writes_nothing(scored):
    folders = (scored.paths.data_dir, scored.paths.runs_dir, scored.paths.llm_cache_dir)
    before = [snapshot(folder) for folder in folders]
    check(scored, "eval")
    assert [snapshot(folder) for folder in folders] == before


# --- report ------------------------------------------------------------------------------------------

def reports_dir(cfg) -> Path:
    return cfg.paths.runs_dir / cfg.run_id / "reports"


def inputs_of_report(cfg, offset: float = 0) -> list[Path]:
    """What the report of `ws` needs, there at `offset`: filtered.jsonl with one question, and the files
    `_report_inputs` lists (the retrieval table, the chunk and primary-embedder retrieval files and provenance of
    each variant): empty files. Returns them."""
    write_jsonl(filtering.filter_paths(cfg)["filtered"], [pair("papers", 0)])
    needed, _ = status._report_inputs(cfg)
    for path in needed:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
        at(path, offset)
    return needed


def put(path: Path, offset: float, text: str = "{}\n") -> Path:
    """A file with a little text, at `offset`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return at(path, offset)


def report_written(cfg, offset: float = 10, name: str = "20261214-100000") -> Path:
    """A report folder with `report.md` at `offset`, and `latest` pointing to it as `analysis.point_latest` does.
    Returns the path of `report.md` through `latest`."""
    put(reports_dir(cfg) / name / "report.md", offset, "# Report\n")
    (reports_dir(cfg) / "latest").symlink_to(name, target_is_directory=True)
    return reports_dir(cfg) / "latest" / "report.md"


def test_report_is_missing_without_latest(ws):
    found = check(ws, "report")
    assert (found.state, found.summary) == ("missing", "no report")
    assert found.details == [f"{config_module.shown_path(reports_dir(ws) / 'latest')} doesn't exist: run "
                             "`chunkeval report`"]


def test_report_is_missing_when_latest_points_to_a_folder_that_is_gone(ws):
    reports_dir(ws).mkdir(parents=True)
    (reports_dir(ws) / "latest").symlink_to("20261214-100000", target_is_directory=True)
    found = check(ws, "report")
    assert (found.state, found.summary) == ("missing", "no report")
    assert found.details[0].endswith("points to a folder that is gone: run `chunkeval report`")


def test_report_is_missing_when_only_the_folder_of_a_report_being_written_is_there(ws):
    (reports_dir(ws) / "20261214-100000.tmp").mkdir(parents=True)
    assert check(ws, "report").state == "missing"


def test_report_is_up_to_date_when_no_input_is_newer(ws):
    inputs_of_report(ws, offset=0)
    report_written(ws, offset=10)
    assert check(ws, "report") == ("up_to_date", "latest: 20261214-100000", [])


def test_report_is_up_to_date_when_an_input_is_as_old_as_it(ws):
    inputs = inputs_of_report(ws, offset=10)
    report_written(ws, offset=10)
    assert check(ws, "report").state == "up_to_date"
    at(inputs[0], 11)
    assert check(ws, "report").state == "stale"


def test_report_ignores_files_it_does_not_read_and_optional_inputs_that_are_absent(ws):
    """The parsed documents, the raw questions and the audit are newer than the report and don't matter; nor does
    a missing Ragas file: the report is made before `eval` too."""
    inputs_of_report(ws, offset=0)
    report_written(ws, offset=10)
    parse_doc(ws, "papers", "papers_1", offset=100)
    for path in (generation.qa_paths(ws)["raw"], ws.paths.runs_dir / ws.run_id / "audit.json",
                 ws.paths.data_dir / "chunks" / "papers" / "other.jsonl"):
        put(path, 100)
    assert check(ws, "report") == ("up_to_date", "latest: 20261214-100000", [])


def test_report_is_stale_without_report_md(ws):
    inputs_of_report(ws)
    report_written(ws).unlink()
    found = check(ws, "report")
    assert (found.state, found.summary) == ("stale", "latest: 20261214-100000")
    assert found.details == [f"{config_module.shown_path(reports_dir(ws) / 'latest' / 'report.md')} doesn't exist, "
                             "which the report writes last: run `chunkeval report`"]


def test_report_is_stale_when_an_input_is_newer_and_names_it(ws):
    inputs_of_report(ws, offset=0)
    report_written(ws, offset=10)
    table = metrics_table(ws)
    at(table, 20)
    found = check(ws, "report")
    assert (found.state, found.summary) == ("stale", "latest: 20261214-100000")
    assert found.details == [f"1 input newer than report.md: {config_module.shown_path(table)}: run `chunkeval report`"]


def test_report_is_stale_when_an_optional_input_is_there_and_newer(ws):
    inputs_of_report(ws, offset=0)
    report_written(ws, offset=10)
    put(ws.paths.runs_dir / ws.run_id / "answer_summary.json", 20)
    found = check(ws, "report")
    assert found.state == "stale" and "answer_summary.json" in found.details[0]


def test_report_names_at_most_five_inputs(ws):
    inputs = inputs_of_report(ws, offset=0)
    report_written(ws, offset=10)
    for path in inputs:
        at(path, 20)
    line = check(ws, "report").details[0]
    assert line.startswith(f"{len(inputs)} inputs newer than report.md: ") and len(inputs) > 5
    assert line.endswith(", …: run `chunkeval report`") and line.count(", ") == 5       # five names, then the ellipsis


@pytest.mark.parametrize("gone", ["table", "filtered", "chunks", "retrieval"])
def test_report_is_stale_when_an_input_it_needs_is_gone(ws, gone):
    inputs = inputs_of_report(ws, offset=0)
    report_written(ws, offset=10)
    path = {"table": metrics_table(ws), "filtered": filtering.filter_paths(ws)["filtered"],
            "chunks": next(p for p in inputs if p.parent.parent.name == "chunks"),
            "retrieval": next(p for p in inputs if p.parent.parent.name == "retrieval")}[gone]
    path.unlink()
    found = check(ws, "report")
    assert found.state == "stale"
    assert found.details == [f"1 input the report needs gone: {config_module.shown_path(path)}: run `chunkeval report` "
                             "after the stage that makes them"]


def test_report_needs_details_jsonl_when_the_ragas_table_is_there(ws):
    inputs_of_report(ws, offset=0)
    put(ragas_table(ws), 0, "")
    report_written(ws, offset=10)
    found = check(ws, "report")
    assert found.state == "stale"
    assert found.details == [f"1 input the report needs gone: {config_module.shown_path(details_file(ws))}: run "
                             "`chunkeval report` after the stage that makes them"]
    put(details_file(ws), 0)
    assert check(ws, "report").state == "up_to_date"


def test_report_needs_the_retrieval_table_as_parquet_or_csv(ws):
    inputs_of_report(ws, offset=0)
    report_written(ws, offset=10)
    table = metrics_table(ws)
    table.rename(table.with_suffix(".csv"))
    assert check(ws, "report").state == "up_to_date"


def test_report_is_up_to_date_after_the_real_report_and_stale_after_a_new_answer(reported, ollama):
    analysis.run(reported, KEY)
    found = check(reported, "report")
    assert found.state == "up_to_date" and found.summary.startswith("latest: ")
    gold = answering.provenance_path(answering.answer_path(reported, "papers", "gold_passage"))
    assert gold in status._report_inputs(reported)[1]                       # the report reads it
    os.utime(gold, (time.time() + 60, time.time() + 60))                  # answered again after the report
    found = check(reported, "report")
    assert found.state == "stale" and "1 input newer than report.md" in found.details[0]


def test_report_reads_no_file_status_does_not_follow(reported, monkeypatch, tmp_path):
    """The inputs of `status.check_report` are all the files the real report reads under data/ and runs/ (apart from
    its own folder): one the report reads and status doesn't follow would leave a stale report looking current."""
    opened: list[Path] = []
    real_open, real_io_open = open, io.open

    def record(path, mode):
        if isinstance(path, (str, os.PathLike)) and not set(str(mode)) & set("wax+"):
            opened.append(Path(path))

    def spy_open(file, mode="r", *args, **kwargs):
        record(file, mode)
        return real_open(file, mode, *args, **kwargs)

    def spy_io_open(file, mode="r", *args, **kwargs):
        record(file, mode)
        return real_io_open(file, mode, *args, **kwargs)

    read_parquet, read_csv = pd.read_parquet, pd.read_csv
    monkeypatch.setattr("builtins.open", spy_open)
    monkeypatch.setattr(io, "open", spy_io_open)
    monkeypatch.setattr(pd, "read_parquet", lambda path, *a, **k: record(path, "r") or read_parquet(path, *a, **k))
    monkeypatch.setattr(pd, "read_csv", lambda path, *a, **k: record(path, "r") or read_csv(path, *a, **k))
    analysis.run(reported, KEY)
    monkeypatch.undo()
    needed, optional = status._report_inputs(reported)
    mine = reports_dir(reported)
    read = {p.resolve() for p in opened if p.exists() and tmp_path in p.resolve().parents and mine not in p.resolve().parents}
    assert {metrics_table(reported).resolve(), details_file(reported).resolve()} <= read, "the spy is broken"
    assert {p for p in read if p not in {x.resolve() for x in (*needed, *optional)}} == set()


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
    assert [s["stage"] for s in report["stages"]] == list(status.CHECKS) == [
        "parse", "audit", "chunk", "embed", "index", "gen-qa", "filter-qa", "retrieve", "answer", "eval", "report"]
    for s in report["stages"]:
        assert list(s) == ["stage", "state", "summary", "details", "last_run"]
        assert s["state"] in status.STATES and isinstance(s["summary"], str) and isinstance(s["details"], list)
        assert s["last_run"] is None
    states = {s["stage"]: s["state"] for s in report["stages"]}
    assert states == {"parse": "up_to_date", "audit": "up_to_date", "chunk": "up_to_date", "embed": "up_to_date",
                      "index": "unknown",                  # Weaviate is down
                      "gen-qa": "unknown",                 # the parsed documents here are stubs `select_docs` can't load
                      "filter-qa": "missing", "retrieve": "missing", "answer": "missing", "eval": "missing",
                      "report": "missing"}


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
    index = next(s for s in report["stages"] if s["stage"] == "index")
    assert index["details"] == ["WEAVIATE_API_KEY is not set, so Weaviate can't be asked"]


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


def test_status_writes_nothing_after_every_stage_and_the_later_six_are_up_to_date(reported, ollama, tmp_path):
    """The offline pipeline through `report`, with the records of `gen-qa` and `filter-qa` (made before the report,
    which reads them): `collect` changes no path or time under tmp_path, creates no folder, and finds the six
    stages from gen-qa on up to date."""
    cfg = reported
    ollama.digests[cfg.llm.rag_generator.model] = "sha256:fake"
    cfg.paths.corpora = {"papers": tmp_path / "pdfs" / "papers"}               # the corpus the stages ran on
    generated(cfg, "papers", generation.select_docs(cfg, "papers", None), records=False)
    write_jsonl(generation.qa_paths(cfg)["raw"], retrieval.load_questions(cfg)["papers"])
    write_json(filtering.filter_paths(cfg)["provenance"], {"settings_by_corpus": {"papers": filter_settings_now(cfg)}})
    analysis.run(cfg, KEY)
    before = snapshot(tmp_path)
    report = status.collect(cfg, KEY, "configs/default.yaml")
    status.render(report)
    assert snapshot(tmp_path) == before
    states = {s["stage"]: s["state"] for s in report["stages"]}
    assert [name for name, state in states.items() if state == "up_to_date" and name in
            ("gen-qa", "filter-qa", "retrieve", "answer", "eval", "report")] == \
           ["gen-qa", "filter-qa", "retrieve", "answer", "eval", "report"]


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
