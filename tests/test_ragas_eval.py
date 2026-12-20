"""The `eval` stage: Ragas' scores reproduced call by call, the judge cache, the cost guard, the table.

Offline throughout: the judge is a fake `openai` client (`FakeJudge`) that recognises each Ragas prompt by
its instruction, reads the input from the rendered prompt and answers in valid JSON, deterministically: a
statement is "supported" when all its words occur in the premise. The stage tests reuse the offline
`answer` setup of test_answering.py (tiny_doc, 3 questions, one variant + the gold passage), with gold
answers and a fake generator that answers from what it is shown; the embedder is FakeEmbedder (hash vectors).
"""
import asyncio
import json
import logging
from datetime import datetime
from types import SimpleNamespace

import httpx
import numpy as np
import openai
import pandas as pd
import pytest
from ragas import EvaluationDataset, SingleTurnSample
from ragas.metrics import (FactualCorrectness, Faithfulness, LLMContextPrecisionWithReference, LLMContextRecall,
                           ResponseRelevancy)
from ragas.metrics._faithfulness import NLIStatementInput
from ragas.run_config import RunConfig

from chunkeval.core.config import Secrets
from chunkeval.core.progress import step, track
from chunkeval.core.store import read_jsonl, run_dir, write_jsonl
from chunkeval.evaluation import ragas_eval
from chunkeval.evaluation.answering import ABSTENTION_PHRASE, GOLD_PASSAGE, Answer, answer_path
from chunkeval.evaluation.ragas_eval import (INPUT_FIELDS, METRICS, PROMPTS, ROW_KEY, CachedJudge, Judge, JudgeLLM,
                                            estimate_path, judge_row, judge_rows, judge_settings, judged_scores, ragas_cache_path,
                                            ragas_sample, rouge_l, sentences, token_f1)
from chunkeval.evaluation.retrieval import stored_provenance, variant_chunks
from chunkeval.qa.filtering import filter_paths
from chunkeval.qa.generation import QAPair, load_pairs
from test_answering import REPLICATES, answer, answers  # noqa: F401  (fixtures used below)
from test_retrieval import VARIANT, FakeEmbedder, hash_vectors, offline, retrieve, stage, words  # noqa: F401

SECRETS = Secrets(openai_api_key="sk-test")
GOLD = ["Each site had four replicates of every treatment.",
        "Irrigation doubled the harvest in the Sahel.",
        "Weeds were the main constraint in rainfed plots. Seed supply remained a bottleneck in remote villages."]
TWO_CLAIMS = "Each site had four replicates of every treatment. The trials ran for two seasons."


# --- the fake judge -------------------------------------------------------------------------------

def supported(premise: str, statement: str) -> int:
    return int(words(statement) <= words(premise))


def fake_judge(prompt: str) -> str:
    """A valid answer to each Ragas prompt; Ragas' fix-up prompt (for an unreadable output) gets garbage."""
    kind = next((k for k, p in PROMPTS.items() if p.instruction in prompt), None)
    if kind is None:
        return "still not JSON"
    data = json.loads(prompt.rsplit("input: ", 1)[1].rsplit("\nOutput:", 1)[0])
    if kind == "context_precision":
        out = {"reason": "r", "verdict": supported(data["context"], data["answer"])}
    elif kind == "context_recall":
        out = {"classifications": [{"statement": s, "reason": "r", "attributed": supported(data["context"], s)}
                                   for s in sentences(data["answer"])]}
    elif kind == "statements":
        out = {"statements": sentences(data["answer"])}
    elif kind == "nli":
        out = {"statements": [{"statement": s, "reason": "r", "verdict": supported(data["context"], s)}
                              for s in data["statements"]]}
    elif kind == "question":
        out = {"question": f"What about {data['response'][:40]}?", "noncommittal": 0}
    else:   # claims
        out = {"claims": sentences(data["response"])}
    return json.dumps(out)


def kind_of(prompt: str) -> str | None:
    return next((k for k, p in PROMPTS.items() if p.instruction in prompt), None)


class FakeJudge:
    """Stands in for the judge's AsyncOpenAI client: answers each prompt with `respond(prompt)`, a string
    or an exception. `prompts` records every prompt sent, `params` every request's parameters."""

    def __init__(self, respond=fake_judge, prompt_tokens=None):
        self.respond, self.prompt_tokens = respond, prompt_tokens
        self.prompts: list[str] = []
        self.params: list[dict] = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    async def create(self, **params):
        prompt = params["messages"][0]["content"]
        self.prompts.append(prompt)
        self.params.append(params)
        out = self.respond(prompt)
        if isinstance(out, Exception):
            raise out
        usage = SimpleNamespace(prompt_tokens=self.prompt_tokens or len(prompt) // 4, completion_tokens=len(out) // 4,
                                prompt_tokens_details=SimpleNamespace(cached_tokens=0))
        choice = SimpleNamespace(message=SimpleNamespace(content=out), finish_reason="stop")
        return SimpleNamespace(model=params["model"], choices=[choice], usage=usage)

    async def close(self):
        pass

    def asked(self, kind: str) -> list[str]:
        return [p for p in self.prompts if kind_of(p) == kind]


def cosine(x: str, y: str) -> float:
    a, b = hash_vectors("bge_m3", [x, y], 1024)
    return float(np.dot(a, b))


class FakeRagasEmbeddings:
    """What ResponseRelevancy needs, with the vectors FakeEmbedder gives bge_m3 (no prompt)."""

    def embed_query(self, text):
        return hash_vectors("bge_m3", [text], 1024)[0].tolist()

    def embed_documents(self, texts):
        return hash_vectors("bge_m3", texts, 1024).tolist()


# --- Ragas' scores, call by call ------------------------------------------------------------------

def test_fc_checks_claims_with_the_faithfulness_prompt():
    """One `nli` prompt serves both metrics, so its calls can be shared: FactualCorrectness' NLI prompt
    renders exactly like Faithfulness'."""
    data = NLIStatementInput(context="Seeds were sown in May.", statements=["Seeds were sown.", "It rained."])
    assert FactualCorrectness().nli_prompt.to_string(data) == PROMPTS["nli"].to_string(data)


def test_scores_equal_ragas_own_metrics(cfg, monkeypatch):
    """Each of the 5 metrics, run by Ragas itself (`single_turn_ascore`) and by the stage's per-call
    pipeline on the same judge, sends the same prompts and gives the same score."""
    question = "How many replicates of every treatment did each Sahel trial site have?"
    contexts = ["Weeds were the main constraint in rainfed plots.", GOLD[0],
                "Seed supply remained a bottleneck.", f"{GOLD[0]} Soils were sampled."]    # verdicts 0 1 0 1
    sample = SingleTurnSample(user_input=question, retrieved_contexts=contexts, response=TWO_CLAIMS,
                              reference=GOLD[0])
    ragas_judge = FakeJudge()
    llm = JudgeLLM(run_config=RunConfig(max_retries=1), client=ragas_judge, model="judge", seed=1)
    metrics = {"context_precision": LLMContextPrecisionWithReference(), "context_recall": LLMContextRecall(),
               "faithfulness": Faithfulness(), "answer_relevancy": ResponseRelevancy(strictness=1),
               "factual_correctness": FactualCorrectness()}
    metrics["answer_relevancy"].embeddings = FakeRagasEmbeddings()
    expected = {}
    for name, metric in metrics.items():
        metric.llm = llm
        expected[name] = asyncio.run(metric.single_turn_ascore(sample))

    ours = FakeJudge()
    monkeypatch.setattr(ragas_eval, "judge_client", lambda cfg, secrets: ours)
    qa = QAPair(id="d:q0", doc_id="d", corpus="papers", unit_id="q0", question=question, answer=GOLD[0],
                question_type="factoid", evidence=[], meta={})
    a = Answer(question_id=qa.id, corpus="papers", setup=VARIANT, response=TWO_CLAIMS, contexts=contexts,
               chunk_ids=[], evidence_shown=True, abstained=False, error=None, model="g", prompt_tokens=1,
               completion_tokens=1)
    judge = Judge(cfg, SECRETS, {}, judge_settings(cfg, SECRETS), on_record=lambda r: None)
    judged = asyncio.run(judge_row(judge, qa, a))
    scores = judged_scores(a, judged, cosine, question)

    assert sorted(ours.prompts) == sorted(ragas_judge.prompts)               # 4 + 1 + 2 + 1 + 4 prompts
    for name, value in expected.items():
        assert scores[name] == pytest.approx(value, abs=1e-6), name
    assert expected["context_precision"] == pytest.approx((1 / 2 + 2 / 4) / 2)
    assert expected["faithfulness"] == 0.5 and expected["factual_correctness"] == 0.67
    assert (scores["fc_precision"], scores["fc_recall"], scores["fc_recall_ragas"]) == (0.5, 1.0, 1.0)
    assert scores["fc_f1"] == pytest.approx(2 / 3) and scores["cp_verdicts"] == "0101"


def test_judge_sends_the_config_settings_and_counts_usage(cfg, monkeypatch):
    client = FakeJudge()
    monkeypatch.setattr(ragas_eval, "judge_client", lambda cfg, secrets: client)
    records = []
    judge = Judge(cfg, SECRETS, {}, judge_settings(cfg, SECRETS), on_record=records.append)
    data = NLIStatementInput(context="Seeds were sown in May.", statements=["Seeds were sown."])
    record = asyncio.run(judge.ask("nli", data))
    params = client.params[0]
    assert params["model"] == cfg.llm.judge.model and params["temperature"] == cfg.llm.judge.temperature
    assert params["seed"] == cfg.seed and "n" not in params and [m["role"] for m in params["messages"]] == ["user"]
    assert params.get("reasoning_effort") == cfg.llm.judge.reasoning_effort
    assert record["output"]["statements"][0]["verdict"] == 1 and records == [record]
    assert record["input_tokens"] == len(client.prompts[0]) // 4 and record["requests"] == 1
    price = cfg.ragas.prices[cfg.llm.judge.model]
    assert record["cost_usd"] == pytest.approx((record["input_tokens"] * price.input
                                                + record["output_tokens"] * price.output) / 1e6)


def test_judge_reports_each_call_that_ends_and_none_the_cap_refused(cfg, monkeypatch, tmp_path):
    """An answered call, an unusable output and an API error each count once in the stage's progress (the result
    of an API error is None, as before); a call that the cap refused before asking doesn't."""
    client = FakeJudge()
    monkeypatch.setattr(ragas_eval, "judge_client", lambda cfg, secrets: client)
    error = openai.APIConnectionError(request=httpx.Request("POST", "https://api.openai.com/v1"))
    client.respond = lambda p: (error if "unreachable" in p else "not JSON" if "unusable" in p else fake_judge(p))

    def ask(judge, statement):
        data = NLIStatementInput(context="Seeds were sown in May.", statements=[statement])
        return asyncio.run(judge.ask("nli", data))

    judge = Judge(cfg, SECRETS, {}, judge_settings(cfg, SECRETS), on_record=lambda r: None)
    with track(cfg, "eval", tmp_path / "eval.log") as tracker:
        step("judge calls", 10)
        assert ask(judge, "Seeds were sown.")["error"] is None
        assert tracker.record["done"] == 1
        assert ask(judge, "unusable output")["error"] is not None                 # cached with its error, after the fix-ups
        assert tracker.record["done"] == 2
        assert ask(judge, "unreachable server") is None and judge.api_errors == 1
        assert tracker.record["done"] == 3
        ask(judge, "Seeds were sown.")                                            # answered by the cache of this run
        assert tracker.record["done"] == 3

        judge.spent = judge.cap                                                   # the cap is reached
        assert ask(judge, "Another statement.") is None and judge.over_budget == 1
        assert tracker.record["done"] == 3                                        # refused: not a call that ended
        assert (tracker.record["step"], tracker.record["total"]) == ("judge calls", 10)


def test_ragas_sample_is_nested_and_in_file_order():
    pairs = [QAPair(id=f"d:q{i}", doc_id="d", corpus="papers", unit_id=f"q{i}", question="?", answer="-",
                    question_type="factoid", evidence=[], meta={}) for i in range(30)]
    small, large = ragas_sample(pairs, 10, seed=42), ragas_sample(pairs, 11, seed=42)
    assert len(small) == 10 and set(q.id for q in small) < set(q.id for q in large)
    assert small == sorted(small, key=pairs.index) and ragas_sample(pairs, 99, seed=42) == pairs
    assert ragas_sample(pairs, 10, seed=7) != small


def test_text_metrics():
    assert token_f1("The yield was 3.4 t/ha.", "yield was 3.4 t/ha") == 1.0     # articles, punctuation, case
    assert token_f1("four replicates", "two seasons") == 0.0
    assert token_f1("rice maize millet sorghum", "rice maize") == pytest.approx(2 * 0.5 * 1 / 1.5)
    assert token_f1("a rice", "the rice") == 1.0                                  # articles don't count
    assert rouge_l(GOLD[0], GOLD[0]) == 1.0 and rouge_l("Weeds.", GOLD[0]) == 0.0


def test_ragas_telemetry_is_off():
    from ragas._analytics import do_not_track
    assert do_not_track()


# --- the stage ------------------------------------------------------------------------------------

def generator_answer(user: str) -> str:
    """The fake generator: answers from the passages it is shown, or abstains."""
    if REPLICATES in user:
        return TWO_CLAIMS
    if "irrigation doubled the harvest" in user:
        return GOLD[1]
    return ABSTENTION_PHRASE


@pytest.fixture
def evaluated(answers, monkeypatch):
    """The offline `answer` setup with gold answers, answered; the fake judge, embedder and token count.
    Returns (cfg, judge client)."""
    cfg, generator, pairs = answers
    for qa, gold in zip(pairs, GOLD):
        qa.answer = gold
    write_jsonl(filter_paths(cfg)["filtered"], pairs)           # the answer isn't part of the questions' hash
    generator.respond = generator_answer
    answer(cfg)
    client = FakeJudge()
    monkeypatch.setattr(ragas_eval, "judge_client", lambda cfg, secrets: client)
    monkeypatch.setattr(ragas_eval, "Embedder", FakeEmbedder)
    monkeypatch.setattr(ragas_eval, "check_gpu_free", lambda secrets: None)
    monkeypatch.setattr(ragas_eval, "count_tokens", lambda text: len(text) // 4)
    return cfg, client


def evaluate(cfg, **options) -> pd.DataFrame | None:
    ragas_eval.run(cfg, SECRETS, corpora=["papers"], **options)
    path = run_dir(cfg, "ragas") / "per_question.parquet"
    return pd.read_parquet(path) if path.exists() else None


def test_run_scores_every_question_in_every_setup(evaluated):
    cfg, client = evaluated
    table = evaluate(cfg)
    assert len(table) == 3 * 2 and not table.duplicated(["question_id", "corpus", "setup"]).any()
    assert set(table["setup"]) == {VARIANT, GOLD_PASSAGE} and set(METRICS) <= set(table.columns)
    gold = table[table["setup"] == GOLD_PASSAGE].set_index("question_id")
    assert gold["method"].isna().all() and table.loc[table["setup"] == VARIANT, "overlap"].all()

    # the replicates question from its own passage: two claims, one in the gold answer
    row = gold.loc["tiny:q0"]
    assert row["context_precision"] == pytest.approx(1.0) and (row["cp_verdicts"], row["context_recall"]) == ("1", 1.0)
    assert (row["faithfulness"], row["faith_statements"], row["faith_supported"]) == (0.5, 2, 1)
    assert (row["fc_precision"], row["fc_recall"], row["fc_recall_ragas"], row["factual_correctness"]) == \
           (0.5, 1.0, 1.0, 0.67)
    assert row["answer_relevancy"] == row["rr_cosine"] and not row["rr_noncommittal"]
    assert 0 < row["token_f1"] < 1 and 0 < row["rouge_l"] < 1 and row["response_words"] == len(TWO_CLAIMS.split())

    # abstentions: no response metric asked, scored as Ragas would (faithfulness left out)
    abstained = table[table["abstained"]]
    assert len(abstained) > 0
    assert (abstained[["answer_relevancy", "factual_correctness", "fc_recall", "token_f1"]] == 0).all().all()
    assert abstained["faithfulness"].isna().all() and abstained["context_precision"].notna().all()
    assert not any(ABSTENTION_PHRASE in p for p in client.asked("question") + client.asked("statements"))

    details = list(read_jsonl(run_dir(cfg, "ragas") / "details.jsonl"))
    assert len(details) == 6 and details[0].keys() >= {"question", "reference", "response", "context_precision"}
    cache = list(read_jsonl(ragas_cache_path(cfg)))
    assert len(cache) == len(client.prompts)                        # one line per call, no fix-ups needed
    cost = json.loads((run_dir(cfg, "ragas") / "cost.json").read_text(encoding="utf-8"))
    assert cost["this_run"]["calls"] == cost["table"]["calls"] == len(cache)
    assert cost["this_run"]["cost_usd"] == pytest.approx(sum(r["cost_usd"] for r in cache), abs=1e-4)
    summary = json.loads((run_dir(cfg) / "ragas_summary.json").read_text(encoding="utf-8"))["by_corpus"]["papers"]
    assert summary[GOLD_PASSAGE]["faithfulness"]["nan"] == summary[GOLD_PASSAGE]["abstained"]


def test_identical_calls_are_asked_once(evaluated):
    """No prompt is sent twice: the same answer in both setups has its claims and its question asked
    once, and a gold answer's claims are asked once per question, not once per setup."""
    cfg, client = evaluated
    table = evaluate(cfg)
    assert len(client.prompts) == len(set(client.prompts))
    scored = table[~table["abstained"]]
    responses = {d["response"] for d in read_jsonl(run_dir(cfg, "ragas") / "details.jsonl") if "question_generated" in d}
    assert len(client.asked("question")) == len(responses) < len(scored)
    assert len(client.asked("claims")) < 2 * len(scored)               # per row: the response's and the reference's


def test_rerun_asks_only_what_changed(evaluated, answers):
    cfg, client = evaluated
    evaluate(cfg)
    first = len(client.prompts)
    evaluate(cfg)
    assert len(client.prompts) == first                              # everything cached

    _, generator, _ = answers
    generator.respond = lambda user: GOLD[0] if REPLICATES in user else generator_answer(user)
    cfg.llm.rag_generator.max_tokens = 256                           # another generator: every answer asked again,
    answer(cfg)                                                      # only the replicates one changes
    table = evaluate(cfg)
    new = client.prompts[first:]
    assert new and not any(kind_of(p) in ("context_precision", "context_recall") for p in new)
    q0 = table[(table["question_id"] == "tiny:q0") & ~table["abstained"]]
    assert len(q0) and (q0["fc_precision"] == 1.0).all()


def test_api_error_writes_nothing_and_the_rerun_asks_only_it(evaluated):
    cfg, client = evaluated
    error = openai.APIConnectionError(request=httpx.Request("POST", "https://api.openai.com/v1"))
    client.respond = lambda p: error if kind_of(p) == "context_recall" else fake_judge(p)
    with pytest.raises(RuntimeError, match=r"call\(s\) failed .* re-run"):
        evaluate(cfg)
    assert not (run_dir(cfg, "ragas") / "per_question.parquet").exists()
    paid = list(read_jsonl(ragas_cache_path(cfg)))
    assert paid and not any(r["prompt"] == "context_recall" for r in paid)

    client.respond = fake_judge
    before = len(client.prompts)
    table = evaluate(cfg)
    assert {kind_of(p) for p in client.prompts[before:]} == {"context_recall"}
    assert table["context_recall"].notna().all()


def test_unreadable_output_is_cached_and_scores_nan(evaluated):
    """Ragas tries to fix an unreadable output (3 fix-up requests), then gives up: the call is cached
    with its error, only its metric is NaN, and a re-run doesn't pay for it again."""
    cfg, client = evaluated
    client.respond = lambda p: "not JSON" if kind_of(p) == "question" else fake_judge(p)
    table = evaluate(cfg)
    scored = table[~table["abstained"]]
    assert scored["answer_relevancy"].isna().all() and scored["factual_correctness"].notna().all()
    failed = [r for r in read_jsonl(ragas_cache_path(cfg)) if r["prompt"] == "question"]
    assert failed and all(r["error"] and r["requests"] == 4 for r in failed)
    before = len(client.prompts)
    evaluate(cfg)
    assert len(client.prompts) == before
    summary = json.loads((run_dir(cfg) / "ragas_summary.json").read_text(encoding="utf-8"))["by_corpus"]["papers"]
    assert summary[GOLD_PASSAGE]["answer_relevancy"]["nan"] == (~table[table["setup"] == GOLD_PASSAGE]["abstained"]).sum()


def test_eval_reports_the_estimates_calls_as_its_total(evaluated, steps, tmp_path):
    """The step starts after the cap check with the estimate's call count, and each call that ends counts. A run with
    everything cached has no step; a dry run neither."""
    cfg, client = evaluated
    with track(cfg, "eval", tmp_path / "dry.log"):
        evaluate(cfg, dry_run=True)
    assert steps == []                                                           # asked nothing, no step

    with track(cfg, "eval", tmp_path / "eval.log") as tracker:
        evaluate(cfg)
    assert tracker.record["done"] == len(client.prompts)
    assert steps == [("judge calls", len(client.prompts))]                       # the fake's NLI calls match the estimate

    with track(cfg, "eval", tmp_path / "again.log"):
        evaluate(cfg)                                                            # all cached
    assert len(steps) == 1                                                       # no new step


def test_the_cap_that_stops_a_run_leaves_its_refused_calls_uncounted(evaluated, steps, monkeypatch, tmp_path):
    cfg, client = evaluated
    cfg.ragas.max_cost_usd = 5
    monkeypatch.setattr(ragas_eval, "count_tokens", lambda text: 0)               # estimate: $0
    client.prompt_tokens = int(4 / cfg.ragas.prices[cfg.llm.judge.model].input * 1e6)    # each call: $4
    with track(cfg, "eval", tmp_path / "eval.log") as tracker:
        with pytest.raises(RuntimeError, match="the cap ragas.max_cost_usd .* was reached"):
            evaluate(cfg)
    assert tracker.record["done"] == len(client.prompts) < steps[0][1]           # the refused calls never ended


def test_dry_run_and_the_cost_cap_ask_nothing(evaluated):
    cfg, client = evaluated
    assert evaluate(cfg, dry_run=True) is None and client.prompts == []
    assert not ragas_cache_path(cfg).exists()

    cfg.ragas.max_cost_usd = 1e-6
    with pytest.raises(RuntimeError, match="above ragas.max_cost_usd"):
        evaluate(cfg)
    assert client.prompts == [] and not (run_dir(cfg, "ragas") / "per_question.parquet").exists()


ESTIMATE_FIELDS = ["written", "run_id", "dry_run", "corpora", "pilot", "rows", "judge", "price_per_mtok",
                   "max_cost_usd", "over_cap", "cached_calls", "calls", "input_tokens", "output_tokens", "cost_usd",
                   "by_prompt"]


def saved_estimate(cfg) -> dict:
    return json.loads(estimate_path(cfg).read_text(encoding="utf-8"))


@pytest.fixture
def estimates(monkeypatch):
    """What `estimate()` returned in each call of the stage, unrounded."""
    seen = []
    original = ragas_eval.estimate

    def spy(*args, **kwargs):
        seen.append(original(*args, **kwargs))
        return seen[-1]
    monkeypatch.setattr(ragas_eval, "estimate", spy)
    return seen


def test_dry_run_saves_its_estimate_and_writes_no_scores(evaluated, estimates):
    cfg, client = evaluated
    assert evaluate(cfg, dry_run=True) is None and client.prompts == []
    ragas_dir = run_dir(cfg, "ragas")
    assert sorted(p.name for p in ragas_dir.iterdir()) == ["estimate.json"]       # no table, details or cost
    assert not ragas_cache_path(cfg).exists() and not (run_dir(cfg) / "ragas_summary.json").exists()

    saved, [cost] = saved_estimate(cfg), estimates
    assert list(saved) == ESTIMATE_FIELDS
    assert saved["dry_run"] is True and saved["run_id"] == cfg.run_id and saved["judge"] == cfg.llm.judge.model
    assert saved["corpora"] == ["papers"] and saved["pilot"] is None and saved["rows"] == 3 * 2
    assert saved["price_per_mtok"] == cfg.ragas.prices[cfg.llm.judge.model].model_dump()
    assert saved["max_cost_usd"] == cfg.ragas.max_cost_usd and saved["over_cap"] is False
    assert saved["cached_calls"] == 0 and saved["calls"] == cost["calls"] > 0
    assert (saved["input_tokens"], saved["output_tokens"]) == (cost["input_tokens"], cost["output_tokens"])
    assert saved["cost_usd"] == round(cost["cost_usd"], 4) > 0
    assert saved["by_prompt"] == {k: {**b, "cost_usd": round(b["cost_usd"], 4)} for k, b in cost["by_prompt"].items()}
    assert sum(b["calls"] for b in saved["by_prompt"].values()) == saved["calls"]
    assert datetime.fromisoformat(saved["written"]).microsecond == 0


def test_dry_run_with_everything_cached_estimates_nothing(evaluated):
    cfg, client = evaluated
    evaluate(cfg)
    asked = len(client.prompts)
    before = saved_estimate(cfg)
    assert before["dry_run"] is False                                              # the full run's own estimate
    evaluate(cfg, dry_run=True)
    saved = saved_estimate(cfg)
    assert saved["dry_run"] is True and saved["calls"] == 0 and saved["cost_usd"] == 0
    assert saved["cached_calls"] == asked > 0 and saved["over_cap"] is False and saved["by_prompt"] == {}
    assert len(client.prompts) == asked


@pytest.fixture
def dear(evaluated, monkeypatch):
    """`evaluated`, with every call's input at 10,000 tokens, so the fresh estimate is a few cents: more than the
    margin of `confirmed_usd`. Returns (cfg, judge client, the fresh estimate in USD)."""
    cfg, client = evaluated
    monkeypatch.setattr(ragas_eval, "count_tokens", lambda text: 10_000)
    evaluate(cfg, dry_run=True)
    fresh = saved_estimate(cfg)["cost_usd"]
    assert fresh > 2 * ragas_eval.CONFIRM_MARGIN_USD
    return cfg, client, fresh


def test_a_run_above_the_confirmed_amount_is_refused_before_any_judge_call(dear):
    cfg, client, fresh = dear
    margin = ragas_eval.CONFIRM_MARGIN_USD
    assert margin == 0.01
    for confirmed in (0.0, fresh - margin - 0.001):                         # more than a cent below the estimate
        with pytest.raises(RuntimeError, match=r"would now cost ~\$.* above the \$.* that was confirmed.*estimate again"):
            evaluate(cfg, confirmed_usd=confirmed)
        assert client.prompts == [] and not ragas_cache_path(cfg).exists()          # nothing asked, no cache line
        assert not (run_dir(cfg, "ragas") / "per_question.parquet").exists()
        saved = saved_estimate(cfg)                                                  # the estimate is written first
        assert saved["dry_run"] is False and saved["cost_usd"] == fresh
        assert sorted(p.name for p in run_dir(cfg, "ragas").iterdir()) == ["estimate.json"]


def test_the_refusal_names_both_amounts(dear):
    cfg, client, fresh = dear
    with pytest.raises(RuntimeError) as e:
        evaluate(cfg, confirmed_usd=0.5 * fresh)
    assert f"~${fresh:.2f}" in str(e.value) and f"${0.5 * fresh:.2f}" in str(e.value)
    assert "nothing was asked or paid" in str(e.value)


def test_a_run_within_a_cent_of_the_confirmed_amount_goes_on(dear):
    cfg, client, fresh = dear
    table = evaluate(cfg, confirmed_usd=fresh - ragas_eval.CONFIRM_MARGIN_USD + 0.001)    # a cent below, within the margin
    assert table is not None and client.prompts                                         # it asked the judge


def test_a_run_at_or_above_the_confirmed_amount_goes_on_and_zero_confirms_a_cached_table(dear):
    cfg, client, fresh = dear
    assert evaluate(cfg, confirmed_usd=fresh + 5) is not None and client.prompts
    asked = len(client.prompts)
    evaluate(cfg, confirmed_usd=0.0)                       # everything is cached now: the fresh estimate is 0
    assert len(client.prompts) == asked and saved_estimate(cfg)["calls"] == 0


def test_without_a_confirmed_amount_nothing_is_checked(dear):
    cfg, client, fresh = dear
    assert evaluate(cfg, confirmed_usd=None) is not None and client.prompts           # as before: only the cap counts


def test_a_dry_run_with_a_confirmed_amount_only_estimates(dear):
    cfg, client, fresh = dear
    assert evaluate(cfg, dry_run=True, confirmed_usd=0.0) is None and client.prompts == []
    assert saved_estimate(cfg)["dry_run"] is True and not ragas_cache_path(cfg).exists()


def test_the_cap_still_refuses_first(dear):
    cfg, client, fresh = dear
    cfg.ragas.max_cost_usd = 1e-6
    with pytest.raises(RuntimeError, match="above ragas.max_cost_usd"):
        evaluate(cfg, confirmed_usd=1000.0)
    assert client.prompts == []


def test_the_judge_price_is_one_rule_for_the_stage_and_the_ui():
    from chunkeval.core import config as core_config
    assert ragas_eval.judge_price is core_config.judge_price


def test_a_run_refused_above_the_cap_leaves_its_estimate(evaluated):
    cfg, client = evaluated
    cfg.ragas.max_cost_usd = 1e-6
    with pytest.raises(RuntimeError, match="above ragas.max_cost_usd"):
        evaluate(cfg)
    saved = saved_estimate(cfg)
    assert saved["dry_run"] is False and saved["over_cap"] is True and saved["max_cost_usd"] == 1e-6
    assert saved["cost_usd"] > 0
    assert client.prompts == [] and not ragas_cache_path(cfg).exists()
    assert sorted(p.name for p in run_dir(cfg, "ragas").iterdir()) == ["estimate.json"]

    evaluate(cfg, dry_run=True)                                                    # a dry run says the same, as such
    assert saved_estimate(cfg)["dry_run"] is True and saved_estimate(cfg)["over_cap"] is True


def test_a_real_run_saves_its_estimate_and_cost_json_repeats_it(evaluated):
    cfg, client = evaluated
    evaluate(cfg)
    saved = saved_estimate(cfg)
    cost = json.loads((run_dir(cfg, "ragas") / "cost.json").read_text(encoding="utf-8"))
    assert saved["dry_run"] is False and list(saved) == ESTIMATE_FIELDS
    assert saved["cost_usd"] == cost["this_run"]["estimate_usd"] > 0
    assert saved["price_per_mtok"] == cost["price_per_mtok"]
    assert saved["calls"] > 0 and saved["cached_calls"] == 0 and saved["over_cap"] is False


def test_the_estimate_records_pilot_and_corpora_as_given(evaluated):
    cfg, client = evaluated
    evaluate(cfg, pilot=1, dry_run=True)
    saved = saved_estimate(cfg)
    assert saved["pilot"] == 1 and saved["corpora"] == ["papers"] and saved["rows"] == 1 * 2

    ragas_eval.run(cfg, SECRETS, corpora=["papers", "reports"], dry_run=True)       # reports has no questions: left out
    saved = saved_estimate(cfg)
    assert saved["corpora"] == ["papers"] and saved["pilot"] is None and saved["rows"] == 3 * 2

    ragas_eval.run(cfg, SECRETS, corpora=["reports"], dry_run=True)                 # nothing in scope
    saved = saved_estimate(cfg)
    assert saved["corpora"] == [] and saved["rows"] == 0 and saved["calls"] == 0 and saved["cost_usd"] == 0
    assert client.prompts == []


def test_a_judge_that_is_not_on_openai_has_no_price_and_costs_nothing(evaluated, monkeypatch):
    """The model keeps its entry in `ragas.prices`: `estimate()` still uses no price for a judge on Ollama, so the
    file must not record one."""
    cfg, client = evaluated
    cfg.llm.judge.provider = "ollama"
    assert cfg.llm.judge.model in cfg.ragas.prices
    monkeypatch.setattr(ragas_eval, "ollama_model_digest", lambda base_url, model: "sha256:judge")
    evaluate(cfg, dry_run=True)
    saved = saved_estimate(cfg)
    assert saved["price_per_mtok"] is None and saved["judge"] == cfg.llm.judge.model
    assert saved["cost_usd"] == 0 and saved["calls"] > 0


def test_cost_json_records_no_price_for_a_judge_not_on_openai(evaluated, monkeypatch):
    """`judge_price` is the one rule: a judge on Ollama is charged nothing although its model name has a price, and
    cost.json says so, as estimate.json does."""
    cfg, client = evaluated
    cfg.llm.judge.provider = "ollama"
    assert cfg.llm.judge.model in cfg.ragas.prices
    monkeypatch.setattr(ragas_eval, "ollama_model_digest", lambda base_url, model: "sha256:judge")
    monkeypatch.setattr(ragas_eval, "unload_ollama_model", lambda base_url, model: None)
    evaluate(cfg)
    assert client.prompts                                                      # the judge was asked
    cost = json.loads((run_dir(cfg, "ragas") / "cost.json").read_text(encoding="utf-8"))
    assert cost["price_per_mtok"] is None and saved_estimate(cfg)["price_per_mtok"] is None
    assert cost["this_run"]["calls"] > 0 and cost["this_run"]["cost_usd"] == 0 and cost["table"]["cost_usd"] == 0


def test_a_run_that_fails_before_the_estimate_saves_none_and_keeps_an_earlier_one(evaluated):
    cfg, client = evaluated
    pairs = load_pairs(filter_paths(cfg)["filtered"])
    pairs[0].question = "How many replicates did each Sahel site have?"
    write_jsonl(filter_paths(cfg)["filtered"], pairs)
    retrieve(cfg)                                                    # retrieved again, not answered again
    with pytest.raises(RuntimeError, match="run `chunkeval answer` first"):
        evaluate(cfg)
    assert not estimate_path(cfg).exists()

    estimate_path(cfg).parent.mkdir(parents=True, exist_ok=True)
    estimate_path(cfg).write_text("an earlier estimate", encoding="utf-8")
    with pytest.raises(RuntimeError, match="run `chunkeval answer` first"):
        evaluate(cfg, dry_run=True)
    assert estimate_path(cfg).read_text(encoding="utf-8") == "an earlier estimate"


def test_estimate_path_creates_nothing(cfg):
    path = estimate_path(cfg)
    assert path == cfg.paths.runs_dir / cfg.run_id / "ragas" / "estimate.json" and path.is_relative_to(cfg.paths.runs_dir)
    assert not path.parent.exists() and not (cfg.paths.runs_dir / cfg.run_id).exists()


def test_the_cap_stops_a_run_whose_estimate_was_too_low(evaluated, monkeypatch):
    """The spend is checked before every call: once it reaches the cap, nothing more is asked; what was
    paid is cached and no scores are written."""
    cfg, client = evaluated
    cfg.ragas.max_cost_usd = 5                                            # whatever the config's cap is now
    monkeypatch.setattr(ragas_eval, "count_tokens", lambda text: 0)        # estimate: $0
    price = cfg.ragas.prices[cfg.llm.judge.model].input
    client.prompt_tokens = int(4 / price * 1e6)                           # each call: $4 at the judge's price
    with pytest.raises(RuntimeError, match="the cap ragas.max_cost_usd .* was reached"):
        evaluate(cfg)
    assert 1 <= len(client.prompts) <= cfg.ragas.max_workers + 1
    assert len(list(read_jsonl(ragas_cache_path(cfg)))) == len(client.prompts)
    assert not (run_dir(cfg, "ragas") / "per_question.parquet").exists()


def test_pilot_scores_a_prefix_of_the_sample_and_the_full_run_reuses_it(evaluated):
    cfg, client = evaluated
    table = evaluate(cfg, pilot=1)
    assert table["question_id"].nunique() == 1
    pilot_prompts = len(client.prompts)
    table = evaluate(cfg)
    assert table["question_id"].nunique() == 3
    assert not set(client.prompts[:pilot_prompts]) & set(client.prompts[pilot_prompts:])


def test_a_corpus_outside_corpus_comes_from_the_cache(evaluated, caplog):
    """`eval --corpus reports` keeps the papers rows in the table, from the cache alone (nothing asked).
    With a papers call missing from the cache, papers is left out with a warning, still asking nothing."""
    cfg, client = evaluated
    full = evaluate(cfg)                                             # papers scored and cached
    asked = len(client.prompts)
    ragas_eval.run(cfg, SECRETS, corpora=["reports"])                # reports has no questions here
    assert len(client.prompts) == asked
    pd.testing.assert_frame_equal(pd.read_parquet(run_dir(cfg, "ragas") / "per_question.parquet"), full)

    write_jsonl(ragas_cache_path(cfg), list(read_jsonl(ragas_cache_path(cfg)))[1:])   # one papers call lost
    with caplog.at_level(logging.WARNING):
        ragas_eval.run(cfg, SECRETS, corpora=["reports"])
    assert len(client.prompts) == asked
    assert "left out of the table: papers (not every judge call is cached" in caplog.text
    assert "no scores written" in caplog.text


def test_a_local_judge_is_unloaded_before_the_cosines(evaluated, monkeypatch):
    """The cosines load bge-m3, and `check_gpu_free` refuses while Ollama holds a model: a judge on
    Ollama is unloaded first, as filter-qa unloads its critic. An OpenAI judge holds no local GPU."""
    cfg, client = evaluated
    events = []
    monkeypatch.setattr(ragas_eval, "unload_ollama_model", lambda base_url, model: events.append(("unload", model)))
    monkeypatch.setattr(ragas_eval, "check_gpu_free", lambda secrets: events.append(("gpu check",)))
    evaluate(cfg)
    assert events == [("gpu check",)]

    events.clear()
    cfg.llm.judge.provider, cfg.llm.judge.model = "ollama", "gpt-oss:20b"
    monkeypatch.setattr(ragas_eval, "ollama_model_digest", lambda base_url, model: "sha256:judge")
    assert evaluate(cfg) is not None
    assert events == [("unload", "gpt-oss:20b"), ("gpu check",)]


def test_stale_answers_are_refused(evaluated):
    cfg, client = evaluated
    pairs = load_pairs(filter_paths(cfg)["filtered"])
    pairs[0].question = "How many replicates did each Sahel site have?"
    write_jsonl(filter_paths(cfg)["filtered"], pairs)
    retrieve(cfg)                                                    # retrieved again, not answered again
    with pytest.raises(RuntimeError, match="run `chunkeval answer` first"):
        evaluate(cfg)
    with pytest.raises(RuntimeError, match="run `chunkeval answer` first"):
        ragas_eval.export_inputs(cfg, SECRETS, ["papers"])
    assert client.prompts == []


def test_answers_of_another_generator_are_refused(evaluated):
    """A generator setting changed (with --accept-config) but `answer` not re-run: the answer files are
    the old generator's, so the judge is asked nothing. Its Ollama digest isn't compared (`eval` needs no
    Ollama), so the fake digest the answers were made with passes."""
    cfg, client = evaluated
    cfg.llm.rag_generator.temperature = 0.7
    with pytest.raises(RuntimeError, match=r"another generator \(temperature differ.*run `chunkeval answer` first"):
        evaluate(cfg)
    assert client.prompts == []


def test_answers_shown_another_title_are_refused(evaluated):
    """A retitled document leaves the chunks and the retrieval as they were, but not what the answers
    were made from."""
    cfg, client = evaluated
    path = cfg.paths.data_dir / "parsed" / "papers" / "tiny.json"
    path.write_text(json.dumps({**json.loads(path.read_text(encoding="utf-8")), "title": "A retitled paper"}),
                    encoding="utf-8")
    with pytest.raises(RuntimeError, match="document titles .* run `chunkeval answer` first"):
        evaluate(cfg)
    assert client.prompts == []


def answer_problem(cfg, setup, stored=..., pairs=None, **options):
    """`answer_file_problem` of the answer file of `setup` (its stored provenance, unless given) against the current
    inputs, made from `pairs` (the questions as they are, unless given)."""
    pairs = pairs or load_pairs(filter_paths(cfg)["filtered"])
    stored = stored_provenance(answer_path(cfg, "papers", setup)) if stored is ... else stored
    return ragas_eval.answer_file_problem(cfg, "papers", setup, stored, ragas_eval.answer_inputs(cfg, "papers", pairs),
                                          **options)


STALE_ANSWERS = "is missing or older than the current questions, retrieval, document titles or answer prompt"


def test_answer_file_problem_is_none_for_answers_made_from_the_current_inputs(evaluated):
    cfg, _ = evaluated
    for _, _, setup in ragas_eval.setups(cfg):
        assert answer_problem(cfg, setup) is None
    sha = variant_chunks(cfg, "papers", VARIANT)[1]["chunks_sha256"]
    assert answer_problem(cfg, VARIANT, chunks_sha256=sha) is None


@pytest.mark.parametrize("setup, change", [
    (VARIANT, lambda stored: None),                                                    # no file, or no provenance
    (VARIANT, lambda stored: stored | {"version": 0}),
    (VARIANT, lambda stored: stored | {"questions_sha256": "0" * 64}),
    (VARIANT, lambda stored: stored | {"prompt_sha256": "0" * 64}),
    (VARIANT, lambda stored: stored | {"titles_sha256": "0" * 64}),
    (VARIANT, lambda stored: stored | {"top_k": stored["top_k"] + 1}),
    (VARIANT, lambda stored: stored | {"retrieval": stored["retrieval"] | {"chunks_sha256": "0" * 64}}),
    (GOLD_PASSAGE, lambda stored: stored | {"prompt_sha256": "0" * 64}),
])
def test_answer_file_problem_says_the_answers_are_out_of_date(evaluated, setup, change):
    cfg, _ = evaluated
    stored = change(stored_provenance(answer_path(cfg, "papers", setup)))
    assert answer_problem(cfg, setup, stored) == STALE_ANSWERS


def test_answer_file_problem_compares_the_questions_the_titles_and_the_top_k_now(evaluated):
    cfg, _ = evaluated
    pairs = load_pairs(filter_paths(cfg)["filtered"])
    pairs[0].question = "How many replicates did each Sahel site have?"
    assert answer_problem(cfg, VARIANT, pairs=pairs) == answer_problem(cfg, GOLD_PASSAGE, pairs=pairs) == STALE_ANSWERS
    cfg.retrieval.top_k += 1
    assert answer_problem(cfg, VARIANT) == STALE_ANSWERS
    assert answer_problem(cfg, GOLD_PASSAGE) is None                                  # no retrieval behind the gold passage


def test_answer_file_problem_names_the_generator_settings_that_differ_and_not_the_digest(evaluated):
    cfg, _ = evaluated
    stored = stored_provenance(answer_path(cfg, "papers", VARIANT))
    assert answer_problem(cfg, VARIANT, stored | {"generator": stored["generator"] | {"digest": "sha256:other"}}) is None
    cfg.llm.rag_generator.temperature, cfg.llm.rag_generator.max_tokens = 0.7, 99
    assert answer_problem(cfg, VARIANT) == ("was answered by another generator (max_tokens, temperature differ from "
                                            "the config's)")


def test_answer_file_problem_reads_the_chunk_file_only_when_it_is_not_given(evaluated):
    cfg, _ = evaluated
    sha = variant_chunks(cfg, "papers", VARIANT)[1]["chunks_sha256"]
    (cfg.paths.data_dir / "chunks" / "papers" / f"{VARIANT}.jsonl").unlink()
    assert answer_problem(cfg, VARIANT, chunks_sha256=sha) is None
    with pytest.raises(FileNotFoundError):
        answer_problem(cfg, VARIANT)
    assert answer_problem(cfg, VARIANT, chunks_sha256="0" * 64) == STALE_ANSWERS
    assert answer_problem(cfg, GOLD_PASSAGE) is None


def test_judge_settings_ask_for_the_digest_of_an_ollama_judge_only(cfg):
    """`ask` is what gets the digest (`chunkeval status` gives its own); a judge on OpenAI is never asked."""
    asked = []
    cfg.llm.judge.provider, cfg.llm.judge.model = "ollama", "gpt-oss:20b"
    secrets = Secrets(ollama_base_url="http://ollama/v1")
    settings = judge_settings(cfg, secrets, ask=lambda url, model: asked.append((url, model)) or "sha256:x")
    assert asked == [("http://ollama/v1", "gpt-oss:20b")] and settings["digest"] == "sha256:x"
    cfg.llm.judge.provider = "openai"
    asked.clear()
    assert "digest" not in judge_settings(cfg, secrets, ask=lambda url, model: asked.append(model))
    assert asked == []


# --- the inputs as a file -------------------------------------------------------------------------

def exported(cfg) -> tuple[list[dict], dict]:
    ragas_eval.export_inputs(cfg, SECRETS, ["papers"])
    out = run_dir(cfg, "ragas")
    return (list(read_jsonl(out / "inputs.jsonl")),
            json.loads((out / "inputs.provenance.json").read_text(encoding="utf-8")))


def test_export_holds_exactly_what_the_judge_was_asked(evaluated):
    """inputs.jsonl has the table's rows in its order, and its four Ragas fields alone rebuild every judge
    prompt of the run: a cache-only judge fed from the file finds all of them, and needs every cached call.
    Ragas loads the file as it is."""
    cfg, client = evaluated
    table = evaluate(cfg)
    rows, provenance = exported(cfg)
    assert [(r["question_id"], r["corpus"], r["setup"]) for r in rows] == \
           list(table[ROW_KEY].itertuples(index=False, name=None))
    assert all(list(r) == list(INPUT_FIELDS) for r in rows)
    assert provenance["matches_table"] is True and provenance["corpora"]["papers"]["rows"] == len(rows)

    cache = {r["key"]: r for r in read_jsonl(ragas_cache_path(cfg))}
    judge = CachedJudge(cache, judge_settings(cfg, SECRETS))
    items = [(SimpleNamespace(question=r["user_input"], answer=r["reference"]),
              SimpleNamespace(contexts=r["retrieved_contexts"], response=r["response"], error=r["answer_error"],
                              abstained=r["abstained"])) for r in rows]
    asyncio.run(judge_rows(judge, items))
    assert not judge.missing and judge.cached == set(cache)
    assert [r["response_judged"] for r in rows] == [not a for a in table["abstained"]]

    dataset = EvaluationDataset.from_jsonl(run_dir(cfg, "ragas") / "inputs.jsonl")
    sample = dataset.samples[0]
    assert (sample.user_input, sample.retrieved_contexts, sample.response, sample.reference) == \
           (rows[0]["user_input"], rows[0]["retrieved_contexts"], rows[0]["response"], rows[0]["reference"])


def test_export_reports_a_table_scored_on_other_rows(evaluated, caplog):
    """Before `eval`: the rows it would score, nothing asked. After `eval --pilot`: the table holds fewer
    rows than the sample, which the log and the provenance say."""
    cfg, client = evaluated
    rows, provenance = exported(cfg)
    assert len(rows) == 3 * 2 and provenance["matches_table"] is None and client.prompts == []
    evaluate(cfg, pilot=1)
    with caplog.at_level(logging.WARNING):
        rows, provenance = exported(cfg)
    assert len(rows) == 3 * 2 and provenance["matches_table"] is False
    assert "per_question.parquet holds other rows (2, here 6)" in caplog.text
