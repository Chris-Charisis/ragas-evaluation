"""The finished study `full_data-v1.0` must stay valid (CLAUDE.md, "The finished study must stay valid").

Its saved answers and judge calls are found again by their cache keys, and its files are trusted by the
record next to each of them. A change to either leaves the files in place but makes them useless: the
stages run again, and the judge is paid again.

The values below were computed on 2026-12-10, by code that found every answer and judge call of the study
in the caches. If a test here fails, undo the change that broke it. Don't update the value.

Everything is built from made-up inputs, so the real data/ and runs/ are never read.
"""
import asyncio
import hashlib
import json

import pytest

from chunkeval.core.config import Secrets
from chunkeval.corpus import indexing, parsing
from chunkeval.corpus.chunking.base import Chunk
from chunkeval.evaluation.answering import (Answer, answer_key, answer_path, build_messages, context,
                                            generator_settings)
from chunkeval.evaluation.ragas_eval import CachedJudge, judge_rows, judge_settings
from chunkeval.evaluation.retrieval import file_provenance, stored_provenance
from chunkeval.qa import filtering, generation
from chunkeval.qa.generation import EvidenceSpan, QAPair
from test_answering import answer, answers  # noqa: F401  (fixtures used below)
from test_retrieval import VARIANT, offline, stage  # noqa: F401

STUDY = "full_data-v1.0"
STALE = f"this change makes the finished study {STUDY} stale: undo it, don't update the value in this test"

PASSAGES = [("Rice in the Sahel", "Irrigation doubled the harvest to 3.5 t/ha."),
            ("Le riz à Cotonou", "Farmers paid $5 per bag.")]
QA = QAPair(id="doc:q1", doc_id="doc", corpus="papers", unit_id="q1", question="How high was the irrigated harvest?",
            answer="It was 3.5 t/ha.", question_type="numeric",
            evidence=[EvidenceSpan(10, 53, "Irrigation doubled the harvest to 3.5 t/ha.", "exact")])
ANSWER = Answer(question_id=QA.id, corpus="papers", setup="sentence_overlap", response="The harvest reached 3.5 t/ha.",
                contexts=[context(title, text) for title, text in PASSAGES], chunk_ids=["doc:0", "doc:1"],
                evidence_shown=True, abstained=False, error=None, model="m", prompt_tokens=1, completion_tokens=1)
CHUNK = Chunk(chunk_id="doc:sentence_overlap:0", doc_id="doc", corpus="papers", method="sentence", overlap=True,
              start=10, end=53, text="Irrigation doubled the harvest to 3.5 t/ha.", n_tokens=14,
              section_path=["3. Results"], meta={"overlap_tokens": 0})


@pytest.fixture
def study(cfg):
    """The study's own config. Skips once configs/default.yaml describes another run: its settings may then
    differ on purpose."""
    if cfg.run_id != STUDY:
        pytest.skip(f"configs/default.yaml is no longer {STUDY}")
    return cfg


def sha256(record) -> str:
    """Of the record as JSON, in its own order: a renamed, added or moved field changes it."""
    return hashlib.sha256(json.dumps(record, ensure_ascii=False).encode("utf-8")).hexdigest()


# --- the prompt files -----------------------------------------------------------------------------

@pytest.mark.parametrize("name, expected", [
    ("qa_generation", "8bf618c7623b49d2fc86ffc69093a240f137fff40cd7c0c01572ae16fef841b6"),
    ("qa_critic", "b3bc816f0423d5cb7382e1d4bd3432b61e4b57036104e8e0f476581c763e8840"),
    ("rag_answer", "2960cbcf9bff536abe491a9a0cf5001b8987b68c2b55f4f6bc2bf0f39fa2423c"),
])
def test_prompt_files(study, name, expected):
    """Even a blank line counts: the hash of the whole file is recorded."""
    path = getattr(study.prompts, name)
    assert hashlib.sha256(path.read_bytes()).hexdigest() == expected, STALE


# --- the cache keys -------------------------------------------------------------------------------

def test_answer_key(study):
    """One answer's key, from the prompt file, the passages and the generator's settings."""
    messages = build_messages(QA.question, PASSAGES, study.prompts.rag_answer)
    key = answer_key(messages, generator_settings(study, "digest"))
    assert key == "b49129749630f66182f6a44d516ae642ac5470ab40a04a3a176a6ae21d6aa514", STALE


class RecordingJudge(CachedJudge):
    """Has nothing cached, so it notes the key of every call. The calls that check statements or claims
    need some to check: always the same ones."""

    async def on_missing(self, kind, data, key):
        if kind not in ("statements", "claims"):
            return None
        return {"key": key, "output": {kind: ["The harvest was 3.5 t/ha.", "It was irrigated."]}, "error": None}


JUDGE_KEYS = {
    "b4a0039cde82cce5d82f1294018e14efa3ca14d561c32add19e67756dfe24493": "context_precision",
    "d3ccb49c0a7c970fddceb75e66c4435e2e942231c455f08b32ade45ede771130": "context_precision",
    "275e397d5704265abc1899669a87aea55decf4b847476195a0c438e1a799e798": "context_recall",
    "fbeba757a247f17462fcbc85944a8a15dacc3a06fe50e7c041f64bc95a413b7c": "statements",
    "1a286cb7f8c0a4aaccb9b99d0b2e76374eaec8d872ee84e56d59ccc3b4e8c3ef": "question",
    "0c63631b2f7bac418e52053f98cec24cd3a0ab47da72d2843fd74e6eb922b493": "claims",
    "97104e5ac308e4778f963bfe344a1de794a441a4e9d3ac152ba1e1dc33792114": "claims",
    "7b6553e4875006e58387405cbc9bb266051a3751f56ab7cc79b32b33a0448639": "nli",
    "7be842014f7c353356c7c83b9120d570e524c1b5fd78dfd3b5cf90d132b2d0fc": "nli",
    "9c8fe06c3f903bfd1cb836ec83c57c19c8593302907422245e1e270655f352e8": "nli",
}


def test_judge_keys(study):
    """The key of every judge call one answer needs: how each input is put together, Ragas' prompts and
    version, and the judge's settings."""
    judge = RecordingJudge({}, judge_settings(study, Secrets(openai_api_key="sk-test")))
    asyncio.run(judge_rows(judge, [(QA, ANSWER)]))
    assert {key: kind for key, (kind, _) in judge.missing.items()} == JUDGE_KEYS, STALE


# --- the records next to the files ----------------------------------------------------------------

def test_gen_qa_record(study):
    record = generation.provenance(study, "digest")
    assert sha256(record) == "127dce176f028a2fb9d2d855a4e72335837edc360c57736d4e878ff9cec41b95", STALE


def test_filter_qa_record(study):
    record = filtering.filter_settings(study, {"model": "critic"})
    assert sha256(record) == "dd475e30f90fec5c62e8e593ca59d03dec70367a9b16dd5122ecb79827adb708", STALE


def test_index_record(study):
    """Also every field of a chunk, and what `embed` checks its cached vectors against."""
    record = indexing.provenance(study, "papers", "sentence_overlap", [CHUNK], None)
    assert sha256(record) == "82edc8277f8bcde5ae9b587414fbb7d1cff5d44c247fb0068e996f62d0fb2981", STALE


@pytest.mark.parametrize("retriever, expected", [
    ("bge_m3", "ae3eb57c0f00b6ae3f5d3ada490c4e44f92f01f02e87811788b2e4342bef1955"),
    ("qwen3_06b", "f43fa59e270c78dcdda1a7c225b4fca922caf60d7da6b3166dca178fdf9fdc7a"),
    ("oracle", "235422c81e37569c84fc13e79066424155ffbc91e9255bceaad9c9a2e81b33a7"),
    ("random", "da6dc6471244a7a389a3e16d7118826fc2f165726fd8a877bab051bf192f6b29"),
])
def test_retrieval_record(study, retriever, expected):
    record = file_provenance(study, retriever, "papers", "sentence_overlap", "chunks", [QA])
    assert sha256(record) == expected, STALE


def test_answer_record(answers):  # noqa: F811
    """Its fields and their order; their values are covered above, or depend on the test's documents."""
    cfg, _, _ = answers
    answer(cfg)
    record = stored_provenance(answer_path(cfg, "papers", VARIANT))
    assert list(record) == ["version", "corpus", "questions_sha256", "titles_sha256", "setup", "top_k", "retrieval",
                            "generator", "prompt_sha256"], STALE
    assert list(record["generator"]) == ["provider", "model", "temperature", "max_tokens", "reasoning_effort", "seed",
                                         "version", "digest"], STALE


def test_versions():
    """The two version numbers that no record above holds."""
    assert (parsing.PARSER_VERSION, filtering.CRITIC_VERSION) == (4, 1), STALE
