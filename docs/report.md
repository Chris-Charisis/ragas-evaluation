# Report

Stage 9 (`src/chunkeval/analysis/`): the two per-question tables (retrieval, and Ragas when it has
run) → the report, with paired comparisons, bootstrap intervals and the questions to read by hand.

What the study's report shows is in [findings/results.md](findings/results.md). "Dev docs" are [the 10 PDFs the settings were developed on](findings/corpus.md#the-dev-docs-and-the-full-corpus).

```bash
uv run chunkeval report          # no LLM and no API call: free, and safe to re-run (~10 s on the dev docs)
```

## What it writes

A new folder on every run (`analysis/`), `runs/<run_id>/reports/<YYYYMMDD-HHMMSS>/`. The name uses the logs' timestamp format, with `-2` added when two runs fall in the same second. Earlier reports are kept: delete old folders by hand when they're no longer needed (~2.6 MB each on the dev docs). `reports/latest` is a symlink to the newest report, so one path always opens it. A folder appears only once it is complete: it is written as `<name>.tmp` and renamed at the end.
- **`report.md`:** the report, in reading order. It opens with how to read it and the run record, then covers the question set, retrieval, generation, breakdowns, chunk sizes, cost, planning and the questions to read by hand, and ends with the secondary views.
- **`cases.md`:** a card per question worth reading by hand (see below).
- **`run_record.json`:** what was measured: questions and documents per corpus, the Ragas sample, chunking settings, model and embedder pins, the answer prompt's hash, the analysis settings and the judge's cost.
- **`tables/*.csv`:** every table, with every metric. The Markdown shows only the headline ones.
- **`figures/*.png`:** the figures. Each one also has a table with the same numbers.
- **`secondary/`:** the secondary views' tables and figures.

## Checks before anything is computed

The two long tables carry no provenance of their own, so the stage checks that they belong together (`analysis/inputs.py`) and names the stage to re-run:
- the retrieval table holds exactly the questions of `filtered.jsonl` (else `retrieve`);
- the bge-m3 retrieval files are up to date (else `retrieve`);
- the Ragas table has every setup on the same questions and on the Ragas sample, and every retrieved row's `evidence_shown` equals the retrieval table's `span_hit` at `top_k` (else `answer`, then `eval`);
- `details.jsonl` has exactly the table's rows (else `eval`).

Without a Ragas table, the report covers retrieval only.

## Method names

Decided 2026-10-22 (`analysis/inputs.py`). The report calls the chunkers fixed-size, sentence and section, so its setups are `fixed-size_no_overlap`, …, `section_overlap`. Everything is loaded and checked under the config's keys (`character`, `recursive`), then renamed: the stored tables, file names and `run_record.json` keep the keys, and the run record's table in `report.md` maps the two. Why the new names: [corpus](corpus.md#chunk-chunk).

## The ranking rule

Decided 2026-10-12 (`analysis/stats.py`). Every comparison is paired: the difference is taken per question, then averaged. A setup is called higher or lower than the baseline only when both of these hold:
1. its paired bootstrap CI excludes 0;
2. its Wilcoxon signed-rank p-value, Holm-adjusted within its family, is below `1 − analysis.ci`. A family is one corpus, one metric and one k: the 5 setups compared with the baseline.

The reasoning:
- **Many comparisons.** The report makes well over 100 comparisons (6 setups, ~10 metrics, 2 corpora, two k views). A 95% CI excludes 0 by chance about 1 time in 20, so even if every chunker were identical, ~5 "winners" would appear.
- **The two tests answer different questions.** The CI says how big the difference is. The Wilcoxon test says whether the per-question differences lean one way more than chance would give; it uses only the questions that changed.
- **Holm** keeps the chance of even one false winner per family below alpha. It sorts the family's p-values, multiplies the smallest by 5, the next by 4, and so on, keeping them non-decreasing. It is less strict than multiplying them all by 5 (Bonferroni).
- **Dev example:** on reports, `fc_recall` of `sentence_overlap` − baseline is +0.16 with CI [0.03, 0.32], so the CI alone would rank it. But only 4 of the 20 questions change, and its p of 0.066 becomes 0.33 after Holm: no difference shown.

Each comparison also lists how many questions are better, equal or worse (`+ / = / −`), with the number of questions behind it and how many pairs were dropped for NaN.

## Intervals by document

Decided 2026-10-12. The bootstrap redraws questions, as if each were independent. But questions of one document fail or succeed together: a garbled OCR layer, or a near-duplicate document, affects them all.
- **What is added:** every paired comparison also gets a CI that redraws whole documents with all their questions.
- **The flag:** "few documents" marks a difference whose question-level CI excludes 0 but whose document-level CI doesn't. Such a difference rests on a few documents. Dev example: 4 of the 7 papers questions behind `section_no_overlap`'s +0.17 `fc_recall` are from paper_4.
- **Its limit:** the document-level CI needs many documents. Below 20 (`stats.MIN_CLUSTER_DOCS`) it is computed but marked unreliable, as on the dev docs (5 per corpus).

## What the report shows

Decided 2026-10-12.

- **Retrieval:**
  - the span metrics at `top_k` and at the token budget, with the oracle (chunks and tokens needed) and random as references;
  - the paired comparisons with the baseline;
  - the span metrics as k grows;
  - the questions whose result changes between setups: the chunker differences come only from these;
  - per document: hit rates and the share of the corpus's chunks;
  - distractors: which documents' chunks take the top-k slots of other documents' questions;
  - the embedder check: both rankings side by side, Kendall's tau, the chunker's gain against the embedder's, and the spread between setups under each embedder.
- **Generation:**
  - **where the answers end up:** each row by whether retrieval showed the evidence, then by what the answer did with it (all gold claims, some, none, abstained). Without the evidence, an answer with gold claims was found elsewhere (or guessed), and one without is a hallucination risk;
  - the means with the gold passage as the ceiling, and the paired comparisons with the baseline;
  - which metrics respond to retrieval: per question, gold passage − mean of the setups;
  - the judge's check on the gold passage;
  - the abstention views;
  - the judge against the spans: agreement, and where the judge's useful chunks come from;
  - the text metrics against `fc_recall`, the scores split by `evidence_shown`, and score distributions.
- **Breakdowns:** by question type, by number of evidence quotes (1 vs 2+: where chunk boundaries should matter most), by evidence length (terciles per corpus) and by kind (only when two-span pairs exist: single vs two-span, on again since 2026-10-19). There is no breakdown by section: on the dev docs, 35 questions have 33 sections.
- **The rest:**
  - chunk sizes and cost (the judge's and the generator's tokens);
  - **the smallest detectable difference** per metric, now and at `ragas.sample_per_corpus` questions, to size the final run before paying for the judge. It uses the spread of the per-question differences, at the level Holm requires of a family's smallest p-value, with 80% power;
  - the run record.
- **The case file** (`cases.md`). A question gets a card when:
  - the gold passage abstains or misses gold claims;
  - the judge scores the gold passage's context below 1;
  - Ragas' factual correctness scores a correct answer 0;
  - the setups differ on `span_hit` or `fc_recall`;
  - no setup retrieves the evidence;
  - or the judge and the spans disagree.

  Each card has the question, gold answer and evidence quotes. Per setup, it shows the top-k chunks (✓ overlaps the evidence, · same document, else the other document's id), the judge's verdicts by rank, the scores and the outcome. Then come the answers, with identical ones grouped.
- **Secondary views** (diagnostics, not results; in `secondary/` and at the end of `report.md`):
  - context tokens handed over against span recall;
  - answer quality by the rank of the first chunk holding the evidence;
  - metric correlations;
  - scores by answer length.
- **A small set is flagged, never skipped.** Every output is produced on the dev set too. Cells under 10 questions are marked †, and `report.md` opens with a warning below 100 questions per corpus.

## Figures

The colours were checked with a colour-blind-safety validator.

- A chunking method keeps its hue in every figure (blue, orange, aqua), and overlap is the marker fill: filled with overlap, hollow without.
- The gold passage and the oracle are ink diamonds.
- The outcome bars use a blue ramp for "evidence shown" and an orange one for "not shown".
