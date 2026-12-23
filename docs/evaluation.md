# Evaluation: retrieval, answers, Ragas

Stages 6–8 (`src/chunkeval/evaluation/`): every question of `data/qa/filtered.jsonl` is retrieved
against every collection (free), answered from each setup's top chunks by a local LLM (free), and a
seeded sample of the questions is scored by the Ragas judge (paid).

What the stages gave, and the trials behind their settings, are in [findings/evaluation.md](findings/evaluation.md); what the study concludes is in [findings/results.md](findings/results.md). "Dev docs" are [the 10 PDFs the settings were developed on](findings/corpus.md#the-dev-docs-and-the-full-corpus).

## Retrieval and span metrics (`retrieve`)

```bash
uv run chunkeval retrieve                          # every corpus, retrieval.embedders, both baselines; then the metrics
uv run chunkeval retrieve --embedder qwen3_06b     # only Qwen's files (e.g. after changing its query prompt)
```

No LLM and no API cost. The GPU is used only to encode questions that aren't cached, and the stage stops (`check_gpu_free`) while Ollama holds a model. On the 10 dev docs the whole stage takes 8 s, and a re-run with nothing changed takes 0.3 s.

**What it does** (`evaluation/retrieval.py`). Every question of `filtered.jsonl` gets its `retrieval.k_max` (20) best chunks from each of the 6 collections of its own corpus, for each retriever:
- **Each embedder** searches its own named vector (`target_vector`) with the question encoded by `Embedder.encode_queries`: bge-m3 without an instruction, Qwen3 with its `query_prompt`. The query vectors are cached in `data/embeddings/queries/<embedder>/<corpus>.npy`, keyed by the questions and the query settings (model, revision, prompt).
  - **`retrieval.mode: dense`** scores by cosine similarity.
  - **`hybrid`** fuses it with BM25 on `text`, weighted by `hybrid_alpha`: 1 is pure vector, 0 pure BM25.
- **Oracle**, per (corpus, method, overlap): the chunks of the question's own document that cover its evidence, chosen greedily by how many evidence characters each adds that aren't covered yet. It stops once all of the evidence is covered, so it usually has 1–2 hits. This is the ceiling a chunker allows, which separates "the chunker can't" from "the retriever didn't". Its `context_tokens` is how much text that chunker needs to hand over the whole evidence.
- **Random**: `k_max` chunks drawn from the variant's chunks of the whole corpus, seeded per question and variant. This is the chance level.

**Checks before anything is retrieved,** so no metric compares offsets into two different texts:
- The questions' documents still have the text `gen-qa` saw (the hashes in `raw.provenance.json`).
- Every one of those documents has chunks, and each of its chunks is `doc.text[start:end]`. This catches documents that were parsed after `chunk` ran, which happened on the dev docs on 2026-10-11.
- Each collection was built from exactly the current chunk file: its `index` provenance and object count are checked.

**What it writes:**
- **`runs/<run_id>/retrieval/<retriever>/<corpus>_<method>_<ovl>.jsonl`:** one line per question, `{"question_id", "hits": [...]}`, with each hit's rank, chunk_id, doc_id, offsets, n_tokens and score. The chunk text isn't stored: at 20 hits it would repeat each corpus many times over, and the chunk file has it by chunk_id. `<retriever>` is an embedder name, `oracle` or `random`.
- **A `.provenance.json` next to each file:** the chunk file's hash, a hash of the questions (ids, text, evidence spans), `k_max`, plus the query settings and mode for an embedder, or the seed for random.
  - **On a re-run,** an up-to-date file is skipped and a stale one is retrieved again.
  - **A different `mode` or `hybrid_alpha` is refused** instead: that is another experiment, so bump `run_id`.
- **`runs/<run_id>/metrics/retrieval_per_question.parquet`** (`evaluation/retrieval_metrics.py`): the long table, one row per (question_id, embedder, corpus, method, overlap, k_label).
  - `k_label` is each of `retrieval.k_values` (1, 3, 5, 10), plus `budget`: the largest k whose chunks fit in `retrieval.budget_tokens`.
  - The baselines are rows with `embedder` `oracle` or `random`.
  - Each row also carries the question's doc_id, type, kind, section, number of evidence intervals and evidence length, for the breakdowns.
  - It covers the whole configured grid. A file outside this run's `--corpus` / `--embedder` that is missing or stale is left out, with a warning naming it.
- **`runs/<run_id>/retrieval_summary.json`:** the means per corpus, retriever, variant and k. They are also logged at `top_k` and at the budget.

**The metrics, in characters** (decided 2026-10-11). The spans are character offsets into the same text, so the overlaps are exact and need no tokenizer; only `context_tokens` counts bge-m3 tokens. E is the evidence quotes merged into intervals, and R is the merged union of the top-k chunks: overlapping chunks count once, and other documents' text counts in |R|.

| Metric | Definition |
|---|---|
| `doc_hit` | some top-k chunk is from the question's document |
| `span_hit` | some top-k chunk of that document overlaps E |
| `all_evidence` | every interval of E is touched. Defined for every pair, not only two-span ones: 22 of the 35 dev pairs have 2–3 quotes. With one interval it equals `span_hit`. |
| `span_recall` | \|E ∩ R\| / \|E\| |
| `precision` | \|E ∩ R\| / \|R\| |
| `iou` | \|E ∩ R\| / \|E ∪ R\| |
| `mrr` | 1 / rank of the first chunk overlapping E, 0 if none in the top k (the mean is MRR@k) |
| `context_tokens` | sum of n_tokens of the top k; overlapping chunks count fully, since the generator reads both |

**The budget view.** `retrieve` warns when a question fits all `k_max` hits into `budget_tokens`, because its budget k is then capped. Raise `retrieval.k_max` if it does. On the full corpus none did ([all retrieval results](findings/evaluation.md#retrieval-the-full-corpus)).

## RAG answers (`answer`)

```bash
uv run chunkeval answer                       # every corpus; asks the generator only what isn't cached
uv run chunkeval answer --corpus papers
```

**What it does** (`evaluation/answering.py`). Every question of `filtered.jsonl` is answered by `llm.rag_generator` (qwen3.5:9b-q8_0, temperature 0, thinking off), with the prompt `prompts.rag_answer` ([prompts/rag_answer.md](../prompts/rag_answer.md)):
- **In each of the 6 setups of its corpus,** from the top `retrieval.top_k` (5) chunks that bge-m3 (`embedding.primary`) retrieved, in rank order. Qwen3-Embedding stays a retrieval-only check. There is no budget-matched variant: the 1,300-token budget fits 4.2–5.0 chunks on average, so it would nearly repeat the k=5 run.
- **From its gold passage** (setup `gold_passage`): the passage the question was generated from, which holds all its evidence. This is perfect retrieval, one answer per question for all setups. Stage 8 scores it like a setup, as the **ceiling** of the generation metrics:
  - setup − gold passage is what retrieval with that chunker costs, and 1 − gold passage is the generator's and the judge's own error;
  - a metric on which the gold passage doesn't beat the setups doesn't respond to retrieval (the previous round's relevancy was ~0.54 everywhere);
  - its context recall should be ~1 by construction, so the shortfall measures the judge's error rate;
  - a question answered wrongly even from its own passage points to a bad gold answer: list those for the audit.

  It is generous: one clean passage without distractors, the one the question was written from. On the dev docs the same Qwen model also wrote the question; on the full corpus Gemma 4 does, so the gold passage's misses are less likely to be one model agreeing with itself. Not to be confused with the retrieval `oracle` (each setup's chunks that cover the evidence), whose ceiling stage 6 already measures for free.

**The prompt** (decided 2026-10-11, the title and the setting rule 2026-10-21; its notes explain each rule):
- **Chunk text with its document's title, no section path.** Section paths would favour the section chunker; a title belongs to the document, so every chunker gets the same help. Ragas reads the same title line, so it judges faithfulness against exactly what the generator read. Until 2026-10-21 the passages were chunk text only. The generator then couldn't confirm the setting a question names, and abstained even on its own gold passage (see [the trial](#the-title-and-the-setting-rule-2026-10-21)).
- **The setting rule.** A question may name the study's setting (place, crop or organism, organisation or project, period) that the passages don't repeat, and that isn't missing information. A passage whose text or title names a different setting is another study and is not used.
- **Complete first, then concise:** every detail asked, with numbers and units as given, and nothing else. No reference to "the context" or passage numbers in the answer.
- **No citations** (see [Future work](future-work.md#citations-in-the-rag-answers)).

**Abstentions.** Only when no passage holds any of the information asked for, the generator must reply exactly "The context does not contain the answer." When the passages hold part of it, it gives that part and says nothing about what is missing (a first version that named the missing part backfired on the dev docs; see the prompt's notes). `is_abstention` marks an answer that starts with the phrase, or that is one sentence paraphrasing it ("The provided context does not mention…"); a paraphrase followed by facts counts as an answer. Why this matters:
- **Ragas 0.2.15 scores an abstention like a wrong answer:** answer relevancy 0 (noncommittal) and factual correctness 0. Its faithfulness comes out at random (NaN, 0 or 1, depending on what the judge extracts). Context precision and recall don't read the answer.
- **So stage 8 handles them in code** (see [Ragas evaluation](#ragas-evaluation-eval)): relevancy and factual correctness 0 without asking the judge; faithfulness left out for abstentions and reported next to the abstention rate, plus a view with abstentions = 1. Abstentions are never dropped from every metric, because the paired comparison needs the same questions in every setup.
- **The summary separates the two kinds of miss** with `evidence_shown` (some passage overlaps the gold evidence, i.e. span_hit at top_k): `abstained_with_evidence` (an over-cautious generator, or evidence split so it looked incomplete) and `answered_without_evidence` (a hallucination risk, unless another document holds the same fact). On the gold passage the abstention rate should be about 0.

**What it writes:**
- **`runs/<run_id>/answers/<corpus>_<setup>.jsonl`:** one `Answer` per question, in question order. `<setup>` is a variant's key (`character_no_overlap` for fixed-size without overlap, …) or `gold_passage`. Each answer holds the `response` and the `contexts` it was shown, in rank order, which are Ragas' `response` and `retrieved_contexts`, plus the chunk ids, `evidence_shown`, `abstained`, `error`, the model and the token counts. Each context is the passage as the generator read it: `Document: <title>`, a line break, then the text. A `.provenance.json` next to each file records the questions hash, a hash of every document title of the corpus, the retrieval file's provenance, `top_k`, the generator (with its Ollama digest) and the prompt file's hash. The titles hash is there because a retitled document (`parsing.title_overrides`) keeps its chunks and retrieval, yet changes what the generator is shown; `eval` refuses answers made with other titles. It also refuses answers of another generator: one whose settings differ from `llm.rag_generator` (model, temperature, `max_tokens`, reasoning effort), the seed or `ANSWER_VERSION`, say after a change accepted with `--accept-config` but no new `answer`. Not the digest, so `eval` needs no Ollama.
- **`data/llm_cache/answer_cache.jsonl`** (`paths.llm_cache_dir`): the generator's answers, one line per request, appended as they arrive. It is keyed by a hash of the messages and the generator (model, settings, digest, seed, `ANSWER_VERSION`), so a re-run asks only what is new: a new question, a question shown other chunks or another title, or everything after a prompt or generator change. Identical requests (two setups showing the same chunks) are asked once. The cache is shared by every `run_id` and data dir, so a new run asks only the requests no run has made. An answer the generator couldn't finish (cut off at `max_tokens`) is cached with its `error` and has an empty response. API errors and prompts over the context window stop the stage before any answer file is written; a re-run asks exactly those. An overflow isn't cached because it depends on the server's window, which no key holds ([setup](setup.md)).
- **`runs/<run_id>/answer_summary.json`:** per corpus and setup: answered, abstained, errors, the abstention rate, the two miss counts above, and mean answer words and token counts.

**Checks before any call:** the questions' documents still have the text `gen-qa` saw, and each bge-m3 retrieval file is up to date with the current questions, chunk file and query settings. A stale one stops the stage with "run `chunkeval retrieve` first", because its chunk ids could point to other text than it ranked.

### The title and the setting rule (2026-10-21)

The first prompt showed the generator chunk text only. It then abstained on 201 of 1,756 questions even when given the gold passage: the questions name the study's setting ("in Northern Borneo"), and the passage often doesn't repeat it. In a trial of three prompts, the setting rule cut those 201 abstentions to 118, and to 29 together with each passage's document title. Shown random passages from other documents, it still abstained on all 250 questions; shown the closest passages from other documents, it answered 17 of 250, against 14 before. So the prompt has both. With it, the gold passage abstains on 0.6% of the papers questions and 3.1% of the reports questions ([the trial](findings/evaluation.md#the-title-and-the-setting-rule-2026-10-21)).

## Ragas evaluation (`eval`)

```bash
uv run chunkeval eval --dry-run          # the cost of every judge call not cached yet: no API call, no scores; saves runs/<run_id>/ragas/estimate.json
uv run chunkeval eval --pilot 20         # the first 20 questions of each corpus's sample: the real cost per question
uv run chunkeval eval                    # the whole sample; asks the judge only what isn't cached
uv run chunkeval eval --confirmed-usd 9.14   # refuses before any call when the fresh estimate is above $9.14 + $0.01 (the UI passes the amount it showed)
```

The judge is OpenAI's `gpt-6-luna` (`llm.judge`, with `reasoning_effort: "none"`), so this is the only stage that costs money. It replaced `gpt-4.1-mini-2025-04-14` on 2026-10-21, after both judged the same pilot ([the comparison](findings/evaluation.md#the-judge-gpt-6-luna-instead-of-gpt-41-mini-2026-10-21)): its verdicts on the chunks follow the evidence more closely, it costs a quarter as much, and OpenAI shuts the old one down on 2027-01-14. In exchange, it can't be pinned to a dated version, and it is harsher on factual correctness. There is no second run with gpt-4o to compare with the previous round (decided 2026-10-11: the evaluation focuses on v2 only). The previous round's Ragas run reportedly cost almost $900, so the stage is built to never pay for a call twice and never to spend more than `ragas.max_cost_usd`.

**What it scores** (`evaluation/ragas_eval.py`): for each corpus, `ragas.sample_per_corpus` questions of `filtered.jsonl` (all of them when there are fewer), in each of its 7 answer files: the 6 setups and the gold passage. Every setup is scored on the same questions, so the comparisons are paired.
- **The sample** is a seeded hash rank, not a shuffle: a smaller sample is the start of a larger one. The pilot's questions are part of the full run, and raising `sample_per_corpus` only adds questions.
- **`sample_per_corpus` is a cost guardrail** (decided 2026-10-12, at 300; 500 since, confirmed by the 2026-10-21 pilot), at ~$0.009 per question across its 7 setups with `gpt-6-luna` (~$0.037 with `gpt-4.1-mini`). The dev docs (15 and 20 questions) are scored in full. The full corpus has more questions than that in both corpora, so `eval` samples them, without stratification (see [Future work](future-work.md#a-stratified-ragas-sample)).
- **The Ragas columns:** `user_input` = the question, `retrieved_contexts` = the passages the generator read, `response` = the RAG answer, `reference` = the gold answer. The old script used the gold answer as `response` and the source chunk as `reference`.

**The metrics.** Ragas returns more than the score on the way, and everything is kept, since it costs nothing extra (decided 2026-10-11):

| Column | What it is |
|---|---|
| `context_precision` | Per retrieved chunk, the judge says whether it helps reach the gold answer; average precision over the ranks. `cp_verdicts` keeps the verdicts by rank (e.g. `10010`), `cp_useful` their sum. |
| `context_recall` | The gold answer's sentences the judge attributes to the contexts (`cr_sentences`, `cr_attributed`). |
| `faithfulness` | The response's statements the contexts support (`faith_statements`, `faith_supported`). |
| `answer_relevancy` | Cosine (bge-m3) between the question and a question the judge generates back from the response; 0 when the judge calls the response noncommittal (`rr_cosine`, `rr_noncommittal`). |
| `factual_correctness` | Ragas' f1, rounded to 2 decimals as Ragas does: the response's claims checked against the gold answer, and the gold answer's against the response. Ragas' defaults: mode f1, atomicity and coverage "low". |
| `fc_precision`, `fc_recall`, `fc_f1` | From the same verdicts: the response's claims the gold answer supports; the gold answer's claims the response covers; their F1. With the claim counts (`fc_response_claims`, …). |
| `fc_recall_ragas` | The recall inside Ragas' f1. It divides supported *response* claims by those plus uncovered *gold* claims, so it is inflated when the response has more claims than the gold answer, as RAG answers do (35–43 words against 22 on the dev docs). Compare it with `fc_recall`. |
| `rouge_l`, `token_f1`, `answer_similarity` | Judge-free, response against the gold answer: ROUGE-L F, SQuAD token F1, bge-m3 cosine. A sanity check on factual correctness. |

Each row also carries `abstained`, `answer_error`, `evidence_shown`, `response_words`, `n_contexts` and the question's attributes (`doc_id`, `question_type`, `kind`, `section`, evidence size) for the breakdowns.

**Factual correctness is reported both ways** (decided 2026-10-12), each with what it measures:
- **`factual_correctness`** is Ragas' standard score, comparable with other Ragas reports. It counts as wrong any true claim the gold answer doesn't state, such as the question's own wording, the source's name or an extra correct detail.
- **`fc_recall`** asks "is the right answer in it?": the share of the gold answer's claims the answer contains. `fc_precision` asks "does it say only that?", and `fc_f1` combines the two.

**For stage 9:** what the report does with this table is in [the report doc](report.md) and in [analysis/\_\_init\_\_.py](../src/chunkeval/analysis/__init__.py): the abstention views, the gold passage as the ceiling and as a check on the judge, the join with the retrieval table, and the questions to read by hand.

**Abstentions** (decided 2026-10-11, see [RAG answers](#rag-answers-answer)): the response metrics don't ask the judge. Relevancy, every factual-correctness score and the three text metrics are 0, which is what Ragas would give; faithfulness is NaN, to be reported next to the abstention rate, with a view where abstentions count as 1. Context precision and recall don't read the response, so they are scored as usual. An answer with an `error` has its response metrics NaN.

**How Ragas is called.** With Ragas' own prompts, output parsers and scoring code, but one prompt at a time instead of through `ragas.evaluate`:
- **Every judge call is cached** in `data/llm_cache/ragas_cache.jsonl` as soon as it returns, keyed by its rendered prompt and the judge settings. A re-run asks only what is new, a crash loses only the calls in flight, and identical calls are asked once: the same chunk judged for the same question in several setups, the same answer in several setups, the gold answer's claims (once per question, not once per setup). The cache is shared by every `run_id` and data dir, so another run pays only for the calls no run has made, e.g. a hybrid-retrieval run pays nothing for the gold-passage setup.
- **API errors are not unusable outputs.** `ragas.evaluate` turns both into NaN. Here an API error caches nothing and stops the stage before any score is written; the re-run asks only it. An output Ragas can't parse, even after its 3 fix-up requests, is cached with its error (at temperature 0 it would fail again) and makes that metric NaN.
- **The judge client** sends the config's model, temperature and seed. It replaces Ragas' LangchainLLMWrapper, which sets the temperature and `n` on a shared client before each call, so concurrent calls could go out with each other's settings.
- **Checked against Ragas:** a test runs each of the 5 metrics through Ragas itself and through the stage on the same fake judge, and gets the same prompts and the same scores.
- **Two departures from Ragas' defaults,** both because they would only cost money: relevancy generates 1 question, not 3 (in 0.2.15 those are 3 separate calls at temperature ~0, i.e. the same question three times), and a claim check with no claims isn't sent.

**The cost guard:**
- **Before any call,** the stage counts the input tokens of every call it doesn't have cached (the prompts exactly as they will be sent) and estimates the output tokens: from the cache's mean per prompt once it has 5 calls of a kind, else a fixed guess. It logs the estimate per prompt, saves it to `estimate.json` (see below) and **refuses to start above `ragas.max_cost_usd`** ($100). `--dry-run` stops after the estimate: no API call, no scores written, only `estimate.json`. **`--confirmed-usd USD`** (a finite amount, 0 or more; the UI passes the amount it showed) makes the stage refuse, after `estimate.json` and before any call, when the fresh estimate is above that amount by more than one cent (`CONFIRM_MARGIN_USD`): it fails naming both amounts and nothing is paid. The estimate can change after it was shown, by a Ragas upgrade, `RAGAS_EVAL_VERSION` or a judge prompt (all in every call's cache key) or a lost cache file. Without the option only the cap applies.
- **While running,** it stops asking once the new spend reaches the cap. What was paid is cached, no scores are written, and the re-run continues.
- **Prices** are in `ragas.prices`, per judge model; a config whose OpenAI judge has no price fails at load.
- **The bill is at most what is reported:** prompt-cache hits are priced as full input. In practice there are none: every Ragas prompt's fixed part is under OpenAI's 1,024-token caching minimum.

**What it writes:**
- **`runs/<run_id>/ragas/per_question.parquet`:** one row per (question_id, corpus, setup). `method` and `overlap` are empty for the gold passage.
- **`runs/<run_id>/ragas/details.jsonl`:** per row, the texts and everything the judge returned: each chunk's verdict and reason, the attributed sentences, the statements and claims with their verdicts, the generated question. This is where to read why a score is what it is.
- **`runs/<run_id>/ragas/cost.json`:** calls, tokens and USD of this run (with its estimate) and of all the calls the table rests on, by prompt, plus the cost per question across all setups, to size `sample_per_corpus`, and the judge's price (`price_per_mtok`: null for a judge not on OpenAI, which costs nothing even when its model name has a price).
- **`runs/<run_id>/ragas/estimate.json`:** the estimate of the last `eval` that got as far as estimating, a dry run or not (`dry_run` says which), written before the cap check and before any call, so a run refused above the cap leaves it too. A run that fails earlier (stale answers) leaves an earlier file as it was. It holds what the log lines show, for a program to read (the UI shows it before asking for confirmation): `written`, `run_id`, `dry_run`, `corpora`, `pilot`, `rows`, `judge`, `price_per_mtok` (null when the judge isn't on OpenAI or has no price: the cost is then 0), `max_cost_usd`, `over_cap`, `cached_calls`, then `calls`, `input_tokens`, `output_tokens`, `cost_usd` and `by_prompt` with each prompt's calls, tokens and USD (every USD rounded to 4 decimals, as in `cost.json`).
- **`data/llm_cache/ragas_cache.jsonl`:** every judge call of every run, with its output or error, model, tokens and cost.
- **`runs/<run_id>/ragas_summary.json`:** per corpus and setup, each metric's mean and NaN count; the summary lines are also logged.
- **A pilot** writes the same files, covering only its questions; the full run rewrites them. The table covers every corpus with questions: a corpus outside `--corpus` comes from the cache only, and is left out with a warning if a call is missing.

**The Ragas inputs as a file** (`uv run chunkeval export-ragas`, added 2026-12-10), to read them or to give them to Ragas again:
- **`runs/<run_id>/ragas/inputs.jsonl`:** one line per row `eval` scores, with the row's key (`question_id`, `corpus`, `setup`), the four Ragas fields (`user_input`, `retrieved_contexts`, `response`, `reference`), then `doc_id`, `chunk_ids`, `abstained`, `answer_error` and `response_judged` (false where the response metrics were set in code, not judged). Ragas ignores the extra fields: `EvaluationDataset.from_jsonl(path)` loads it as it is. The gold passage is the `retrieved_contexts` of the `gold_passage` rows.
- **`runs/<run_id>/ragas/inputs.provenance.json`:** the counts, what each field holds and which fields each metric reads.
- **Built by the same code as `eval`'s rows** (the answer-file checks, the sample, the fields `judge_row` sends), so it asks nothing and needs no API key. It is checked against `per_question.parquet` when there is one: a table scored on other rows (`--pilot`) is logged and recorded as `matches_table: false`.
- **It leaves the run's `config.yaml` alone,** as `remove-corpus` does: it changes no result. That also lets it run on `full_data-v1.0`, whose record the guard would refuse under the current code: `embedding.cache_dir` and `weaviate.collection_template` were reworded on 2026-10-28 with the same effect.

**Cost and time on the full corpus** (2026-10-21/22): 54,652 calls in 14 h 06 min for $8.77; with the pilot's calls $9.13, about $0.009 per question across its 7 setups ([details](findings/evaluation.md#ragas-cost-on-the-full-corpus)).
