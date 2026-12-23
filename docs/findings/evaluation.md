# Findings: retrieval, answers, Ragas

Dated results of the three evaluation stages, the trials behind their settings, and what the judge cost. How the stages work: [evaluation.md](../evaluation.md). What the study concludes: [results.md](results.md). "Dev docs" are [the 10 PDFs the settings were developed on](corpus.md#the-dev-docs-and-the-full-corpus).

## Retrieval: the full corpus

**On the full corpus** (852 papers and 904 reports questions, 2026-10-20; 1 min 2 s). Means at k = 5, bge-m3 (`span_hit` / `span_recall`):

| Variant | papers | reports |
|---|---|---|
| `fixed-size_no_overlap` | 0.86 / 0.83 | 0.83 / 0.78 |
| `fixed-size_overlap` | 0.89 / 0.86 | 0.83 / 0.80 |
| `sentence_no_overlap` | 0.86 / 0.85 | 0.81 / 0.79 |
| `sentence_overlap` | 0.88 / 0.87 | 0.83 / 0.81 |
| `section_no_overlap` | 0.90 / 0.89 | 0.85 / 0.84 |
| `section_overlap` | 0.89 / 0.89 | 0.85 / 0.84 |

- **Qwen3-Embedding** is 1–6 points lower everywhere (`span_hit@5` 0.84–0.87 papers, 0.78–0.80 reports). On papers it also puts section first; on reports its six variants are within 0.78–0.80.
- **The baselines:** random is 0; the oracle needs 1.0–1.2 chunks on average.
- **The budget view:** no question fits all `k_max` hits into `budget_tokens`; the budget k is 4.5–5.7.
- These are means: which differences hold is for the paired comparisons of `report` (`runs/full_data-v1.0/reports/latest/report.md`, retrieval only until `eval` has run).

## Retrieval: the dev docs

**On the dev docs** (35 questions, 2026-10-11):
- **The embedders:** at k=5, `span_hit` is 0.89 (papers) and 0.88 (reports) for bge-m3, and 0.90 and 0.91 for Qwen3. `span_recall` is 0.85–0.89.
- **The baselines:** random is about 0, and the oracle needs 1.1–1.2 chunks on average (at most 2).
- **Overlap in the oracle:** it shows the expected effect. The share of questions whose evidence needs two chunks drops with overlap: sentence, papers from 27% to 0%; fixed-size, reports from 25% to 10%.
- **Too few questions to rank chunkers:** only 4 of the 35 questions change their `span_hit@5` across the 6 configurations, so the dev set can't separate the methods. That needs the full question set and the paired CIs of `report`.

## Retrieval: checks on the full corpus

- **Very long documents.** On the dev docs, dev report_123 (326k characters) holds 279 of the 420 reports chunks (66%), so most distractors in the reports collections come from one document. Check the chunks per document on the final corpus. If a few documents dominate, decide whether to cap them or to report `doc_hit` next to `span_hit`.
  - **Full corpus (2026-10-20):** no document dominates. The largest holds 1.4–1.5% of a papers collection's chunks (paper_18, paper_20) and 2.2–2.4% of a reports collection's (report_55); the five largest together 6.5% and 10%.

## RAG answers: the full corpus, first run

**On the full corpus, first run** (chunk text only, before the title and the setting rule; 1,756 questions × 7 answer files, 2026-10-20; 12,059 calls in 2 h 25 min at 54 tokens/s, concurrency 2; no errors, nothing cut off):
- **Abstentions per setup:** papers 10.9–17.6%, reports 15.0–21.9%, highest for `fixed-size_no_overlap` and lowest for section in both corpora. `answered_without_evidence` is 22–45 per setup.
- **The gold passage abstains on 78 of 852 papers questions (9.1%) and 123 of 904 reports questions (13.6%),** where about 0 was expected. 16 and 34 of them abstain in every setup.
  - **Most of them are good pairs** (a reading of 10, 2026-10-21): in 9, the passage states the answer almost word for word ("Only 23% of Cx. tritaeniorhynchus had taken a blood meal…"), yet the generator replies with the abstention phrase.
  - **The likely cause:** the question names the document's context, as the critic's `standalone` criterion requires ("in the Senegal River Delta during 2008-2009", "in Northern Borneo", "in Cameroon"), but the passage doesn't repeat it: in the 5 papers questions checked, the place or organism named in the question is absent from the passage while the answer is there. The generator sees chunk text only (no title), so it can't confirm the question's premise and treats it as missing information.
  - **It affects every setup:** 26–81 answers per setup abstained although the retrieved chunks hold the evidence (`abstained_with_evidence`).
  - **Changed before `eval` (2026-10-21):** the prompt now shows each passage's document title and has the setting rule, chosen in [a trial](#the-title-and-the-setting-rule-2026-10-21); every answer was asked again.

## RAG answers: the dev docs

**On the dev docs** (35 questions, 2026-10-11; 244 calls, as two setups showed the same chunks once; 3.5 min at 48 tokens/s, concurrency 2):
- **Size:** about 1,850 prompt tokens per answer from 5 chunks and 830 from the gold passage. Nothing was cut off at `max_tokens` 512. Answers from the chunks average 35–43 words per setup, from the gold passage 27–33; the gold answers average 22.
- **Abstentions:** 2–5 per setup, 55 of 245 in all, and all but one are the bare phrase. 3 questions abstain everywhere, gold passage included, so their abstentions say nothing about the chunkers. `answered_without_evidence` is 0–1 per setup.
- **The gold passage abstains on 7 of 35,** where about 0 was expected. Reading the passages:
  - **5 are weak pairs:** the question asks for something the passage doesn't state in that form: a "definition" whose answer is a percentage, a circular "why", a "how" the passage doesn't explain, a premise about the SDGs the passage never mentions, and a garbled question (paper_93:s19729, report_140:s27355, report_15:s17844, report_123:s73707, paper_4:s48236). The critic passed all of them.
  - **2 are an over-cautious generator:** paper_4:s24654 (the passage gives the reasons, hedged as "may be attributable to") and paper_74:s36976 ("threshold value" in the question, "more than 100 kg" in the passage).

  Three of the seven are in the labelling sample (paper_74, paper_93, report_123); check the rest when labelling. On the full corpus, list every question the gold passage abstains on for the audit.
- **The first version of the prompt** asked partial answers to name what was missing. It abstained less (42 in all, 5 on the gold passage), but 20 answers carried "the context does not say…" sentences, and several abstentions opened with the phrase, then gave the facts anyway. The prompt's notes have the details.

## The title and the setting rule (2026-10-21)

**The cause, measured on all 201 gold-passage abstentions of the first run.** In 158 of them (79%), the question has a capitalised name or a year that the passage lacks. That holds for only 426 of the 1,555 gold-passage questions it answered (27%). Many of the other 43 lack a lowercase crop or organism ("chickpea", "oil palm", "mango"). The document title holds every missing name in 134 of the 158, some of them in 10, none in 14. The Q-A generator sees the title and is asked for questions that stand alone, so the questions name the study's setting; the RAG generator saw chunk text only.

**The trial** (local, free: 1,899 calls in 15 min, plus the first-run prompt's 201 gold-passage answers from the answer cache). Three prompts on three sets:
- **Prompts:**
  - the first-run prompt;
  - the setting rule (rules 2, 6 and 7) on chunk text only;
  - the setting rule with each passage's document title: the prompt now in use.
- **Sets:**
  - **gold:** the 201 gold-passage abstentions, from the same passages. They should be answered.
  - **random:** 250 questions (125 per corpus), the top 5 of the `random` retrieval file from other documents than the question's. They should abstain.
  - **other documents:** 250 questions, the top 5 bge-m3 chunks from other documents only. These are on-topic chunks of other studies, the case the setting rule could get wrong. They should abstain, unless another document holds the same fact. Only questions whose top 20 hold at least 5 chunks of other documents were drawn: for 113 of the 363 drawn, bge-m3 ranks their own document so high that no other study competes for the top 5.
  - In random and other documents, the setup rotates over the 6 chunkers.

| | first-run prompt | setting rule | rule + title |
|---|---|---|---|
| Gold: abstained, of 201 | 201 | 118 | **29** |
| Random: answered, of 250 | 0 | 0 | 0 |
| Other documents: real answers, of 250 | 14 | 17 | 17 |
| … of which new, with another study's facts | — | 3 | 2 |
| Other documents: long refusals counted as answers | 2 | 6 | 3 |
| Prompt tokens, 5 chunks / gold passage | 1,863 / 802 | 1,961 / 900 | 2,144 / 992 |

**Reading the answers:**
- **Gold, rule + title:**
  - **The new answers are right.** The answers furthest from the gold answer by word overlap are correct, only shorter ("300 ml", "three to seven", "trypanosomosis"). The furthest, paper_109:t6504 (quinoa), gives a different reason that the passage also holds.
  - **Over-caution remains.** Of the 29 still refused, about 6 are weak pairs (paper_45:s14, paper_74:s22062, report_52:s1473, report_143:s3627, report_86:s8196, report_25:t19692). The rest hold the answer.
- **Other documents:**
  - **About 15 answers are the same under all three prompts and mostly right,** because another document holds the fact: near-duplicate reports (report_84/86, report_89/90, report_111/112), sister papers (paper_87/97), common facts (Vietnam's renovation began in 1986, El Niño in Zambia in 2023/24).
  - **New with the setting rule:**
    - paper_102:s25224 (rule only): contig counts of another transcriptome study;
    - paper_86:s10457 (both): another document's FAO growth rate of camel milk, 5.2% against the gold 6.72%;
    - report_57:s9305 (both): the Africa RISING programme's general objective, given as the Tanzania study's.
- **Long refusals** ("The provided context does not contain… It mentions…") count as answers under `is_abstention`, because more text follows the paraphrase. They are rare: 8 of the first run's 10,437 answers.
- **Titles barely leak into the answers:** once ("the period described in the document").

**Decision:** rule + title. Prompts grow by about 15%: about 100 tokens come from the longer rules, 180 from the titles. Ragas reads the titles too, so the judge's input grows as well. The trial ran from a scratch script, not kept in the repo. It built the messages with `answering.build_messages` and the stage's generator settings, so the first-run prompt's answers to the 201 came straight from the answer cache.

**The re-run with this prompt** (2026-10-21; 12,060 calls in 2 h 36 min at 51 tokens/s, concurrency 2; no errors, nothing cut off). First-run figures in brackets:
- **The gold passage abstains on 5 of 852 papers questions (0.6%) and 28 of 904 reports questions (3.1%)** [78 and 123].
  - 29 of the 33 are the ones the trial left.
  - 3 that the first run answered abstain now (report_78:s29362, report_8:s71569, report_8:s7702); the last two passages hold the answer. 171 went the other way.
- **Abstentions per setup:** papers 8.3–12.1% [10.9–17.6%], reports 12.5–16.9% [15.0–21.9%]. Still highest for `fixed-size_no_overlap` and lowest for section in both corpora.
- **Abstained with the evidence shown:** papers 8–26 per setup [26–62], reports 14–48 [28–81].
- **Answered without the evidence shown:** papers 29–48 per setup [22–37], reports 37–56 [27–45]. Almost all of them were shown chunks of the question's own document that miss the evidence span; only 0–3 per setup were answered from other documents alone.
- **Long refusals counted as answers:** 14 of 10,995 answers.
- **Titles in the answers:** 39 answers to 13 questions say "titled …" or "the title". Nearly all name a project, work package or workshop the question asks about; one hedge says "The document identifies…".
- **Size:** 2,018–2,148 prompt tokens per answer from 5 chunks, 996–1,031 from the gold passage. Answers average 28–35 words from the chunks, 25–30 from the gold passage.

## Ragas: cost on the full corpus

**On the full corpus, the dry run with `gpt-4.1-mini`** (2026-10-21, with the answers of [the title and the setting rule](#the-title-and-the-setting-rule-2026-10-21); 500 of 852 papers and 500 of 904 reports questions × 7 setups = 7,000 rows): 57,002 judge calls, none cached, ~66.4M input and ~5.3M output tokens, **~$35.03** (cap $100). By prompt: context precision $14.65 (25,777 calls, one per chunk), NLI checks $10.65, context recall $6.72, claims $1.13, statements $1.09, generated questions $0.80. At ~1.6 calls/s, about 10 hours.
- **Against the first answers** (2026-10-20: 55,732 calls, ~$33.61): +$1.42. The contexts now carry the document titles, and about 180 more rows are answered rather than abstained, so they get the response metrics.
- **With `gpt-6-luna`** (2026-10-21, after its pilot): 54,744 calls to ask and 2,256 cached from the pilot, ~63.7M input and ~5.6M output tokens, **~$9.14**. At the pilot's ~1.05 calls/s (`max_workers: 2`), about 14.5 hours.

**On the full corpus, the full run** (2026-10-21/22, `gpt-6-luna`, `max_workers: 2`): 54,652 calls in 14 h 06 min (~1.08 calls/s) for **$8.77**, against the $9.14 estimate. Identical calls were asked once, so 92 fewer than estimated.
- **The table** rests on 56,908 calls, the pilot's included: **$9.13**, $0.0091 per question across its 7 setups. Context precision is 41% of it ($3.72), the NLI checks 32% ($2.94).
- **Every output parsed,** with no fix-up requests and no API errors. The only NaNs are the abstentions' faithfulness.
- **The results are in [results.md](results.md#the-full-corpus-2026-10-22)**.

## Ragas: the dev docs

These were judged by `gpt-4.1-mini`, the judge until 2026-10-21.

**On the dev docs** (35 questions, 2026-10-11):
- **Calls and cost:** 245 rows need 2,064 judge calls, against 2,660 if identical calls were asked again (22% fewer). Context precision is about 40% of the cost (909 calls, one per chunk).
- **The pilot** (`--pilot 2`: 2 questions per corpus, 28 rows): 252 calls in 2 min 55 s for **$0.165**, 10% above its $0.149 estimate. Every output parsed, with no fix-up requests and no prompt-cache hits.
  - **Output tokens per call,** now used by the estimate: context precision 66, context recall 108, statements 118, claims 100, NLI checks 312, question 30.
- **The full dev run** (2026-10-12): the rest was 1,809 calls in 20 min for $1.124, against a $1.177 estimate. The table's 2,061 calls cost **$1.29** in all: $0.037 per question across its 7 setups. Every output parsed again.
  - **The full corpus,** at 300 questions per corpus, would be ~$22 and ~35,000 calls, about 6 h at `max_workers: 2` (~1.6 calls/s); at the current 500, ~$37 and ~10 h. `eval --dry-run` gives the exact estimate.
- **Ragas' factual correctness scores correct answers 0** when they restate the question or add a true detail, because the judge checks the answer's claims against the gold answer alone. On 2 of the pilot's reports questions, every retrieved setup scored 0:
  - an answer listing exactly the gold answer's six partners had every claim phrased "…provided climate change resources to CABEI's member countries", wording from the question that the gold answer lacks;
  - an answer correctly attributed a figure to António Guterres, whom the gold answer doesn't name.

  `fc_recall` was 1.0 for both, since every gold claim was in the answer. Ragas' f1 is 0 because its recall counts answer claims, of which none were "supported".
- **On the whole dev set,** 143 of the 190 answered rows contain every gold claim (`fc_recall` 1), yet their mean Ragas f1 is only 0.60, and 18 of them (6 questions) score 0. The answers hold 4.2 claims on average, the gold answers 2.7. Over the answered rows: Ragas f1 0.54, `fc_precision` 0.47, `fc_recall` 0.83. Hence both versions are reported ([what each measures](../evaluation.md#ragas-evaluation-eval)).
- **The judge is consistent with the spans:**
  - The gold passage scores exactly 1.000 on context precision and recall in both corpora: no attribution error.
  - On the retrieved setups, "some chunk useful" agrees with stage 6's `span_hit@5` in 91% of the rows.
  - Most disagreements are retrievals that do hold the answer: in 15 rows (4 questions) the judge found a useful chunk although none overlaps the gold evidence (context recall 0.54 there). The fact also appears elsewhere: 20 such chunks from the same document, 8 from report_16, the near-duplicate of report_15. The span metrics count those as misses.
- **Which metrics respond to retrieval** (answered rows, gold passage vs the setups):
  - **Factual correctness does:** `fc_recall` 0.90 vs 0.82, and 0.86 with the evidence shown vs 0.06 without.
  - **Faithfulness and relevancy don't:** faithfulness 0.96 vs 0.94, near its ceiling; relevancy 0.79 vs 0.81, as flat as in the previous round.
- **No chunker ranking:** the setups differ by a few questions, as in retrieval (the paired CIs are stage 9's).

## The judge: gpt-6-luna instead of gpt-4.1-mini (2026-10-21)

**Why it came up.** On 2026-10-14 OpenAI announced that `gpt-4.1-mini-2025-04-14` shuts down on 2027-01-14, and named `gpt-6-luna` as its replacement. `gpt-6-luna` costs a quarter as much: $0.10 / $0.50 per 1M input / output tokens, against $0.40 / $1.60. But it is a reasoning model without a dated snapshot, and the judge had been a dated, non-reasoning snapshot for exactly those two reasons.

**Its parameters,** from one test call:
- it accepts temperature 0 and the seed only with `reasoning_effort: "none"`, and then uses no reasoning tokens; without it, the API answers "'temperature' does not support 0.0 with this model";
- its responses report the model as plain `gpt-6-luna`, with no system fingerprint, so an update behind the name can't be seen.

**The comparison.** Both judges scored the 20-question pilot: 280 rows and 2,256 calls each, cached under each judge's own keys. Each also answered 60 context-precision calls a second time.

| | `gpt-4.1-mini` | `gpt-6-luna` |
|---|---|---|
| Pilot cost (estimate) | $1.48 ($1.40) | $0.36 ($0.40) |
| Pilot time at `max_workers: 2` | 27 min | 36 min |
| Unusable outputs, fix-up requests | 0, 0 | 0, 0 |
| Same verdict when asked again (of 60) | 58 | 59 |
| Gold passage: context precision, context recall | 0.975, 1.000 | 0.987, 1.000 |
| Gold-passage answers marked partly unfaithful (of 40) | 4 | 5 |
| Chunks judged useful: overlapping the evidence (225) / same document, no evidence (720) / other documents (255) | 96.0% / 33.5% / 5.5% | 93.8% / 11.2% / 0.4% |
| Means: context precision, context recall, faithfulness, answer relevancy, factual correctness | 0.785, 0.915, 0.979, 0.838, 0.698 | 0.736, 0.886, 0.950, 0.836, 0.650 |

The two judges agree on 83.5% of the 1,200 chunk verdicts (Cohen's kappa 0.63). Row by row, their scores correlate at 0.81 for context precision, 0.86 for context recall, 0.88 for answer relevancy, 0.79 for factual correctness, and only 0.24 for faithfulness, which sits near 1 for both.

**Reading the disagreements:**
- **Context precision: `gpt-4.1-mini` rewards chunks for being on-topic.**
  - The judges disagree on 167 same-document chunks without evidence, which `gpt-4.1-mini` judges useful and `gpt-6-luna` doesn't. In a random sample of 12, `gpt-6-luna` was right every time: the chunk is about the topic but doesn't hold the answer.
  - `gpt-4.1-mini` accepts a title page with the author list (report_91:s37475), and gives reasons like "although the exact sequence Xmv42 is not explicitly mentioned…" (paper_64:s26876).
  - Every chunker retrieves on-topic chunks, so this lifts every setup and narrows the differences between them.
- **The 8 evidence chunks `gpt-6-luna` rejected** each hold only part of the evidence (2–73%), and its reasons are accurate: the chunk ends before the formula, or lacks one of two figures. That is defensible, but a chunker that splits the evidence across two chunks loses a little context precision under it.
- **Faithfulness: neither is clearly better.**
  - On the gold passage, they mark mostly the same answers. Each judge also makes errors of its own:
    - `gpt-6-luna` on paper_96:s30009: its statement adds "across all affected areas";
    - `gpt-4.1-mini` on report_91:s37475: it reads a stated goal as a claim that the goal was reached.
  - Over all rows, `gpt-6-luna` extracts fewer statements and rejects more of them: 33 of 674, against 22 of 857. Only 1 of those 33 rejects a name the statement took from the question.
- **Factual correctness: `gpt-6-luna` is harsher.** 27 rows differ by 0.5 or more, and `gpt-4.1-mini` scores higher in 18 of them.
  - When an answer adds a true detail (a project's name, "in fish eggs"), `gpt-6-luna` keeps the claim whole and rejects all of it; `gpt-4.1-mini` splits off the extra part and rejects only that.
  - This deepens the factual-correctness weakness found on the dev docs (above). Read it together with `fc_precision`, `fc_recall` and the judge-free metrics.
- **Setup rankings:** the rank correlation between the judges' setup means ranges from 0.00 to 0.96 across corpora and metrics. Twenty questions per corpus are too few to separate the setups.

**Decision: `gpt-6-luna`, with `max_workers` kept at 2.**
- **For:** its context-precision verdicts follow the evidence; it costs a quarter as much (~$9 instead of ~$37 for the full sample); it has no announced shutdown.
- **Against:**
  - it isn't pinned, though every call is cached, so a finished run stays as it was;
  - it is slower: ~1.05 against ~1.38 calls/s at 2 workers;
  - its factual correctness is harsher.
- **What remains of `gpt-4.1-mini`:** its pilot calls stay in the cache and its price stays in `ragas.prices`.
- **Cost of the comparison:** about $1.90.

## The caches and the exported inputs

- **Until 2026-10-28 each run kept its own caches** (`runs/<run_id>/answer_cache.jsonl` and `ragas_cache.jsonl`). Those of `v2-pilot` and `full_data-v1.0` were merged into `data/llm_cache/` (24,607 answers, 61,225 judge calls, no key in two runs); the old files are left in place, unused. A dry run of `eval` on `full_data-v1.0` then found every call cached ($0.00).
- **`export-ragas` on `full_data-v1.0`** (2026-12-10): 7,000 rows (500 questions × 7 setups × 2 corpora, 43 MB), exactly the table's. Their four Ragas fields rebuild all 56,908 judge calls the table rests on, none missing from the run's cache, and every row's question, gold answer, response and chunk ids equal `details.jsonl`'s. 799 rows are abstentions, none has an answer error. The retrieved setups have 5 contexts each; the gold passage has 1, or 2 for the 62 two-span questions.
