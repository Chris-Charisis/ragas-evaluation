# The results of the study

What the report shows, read by hand. How the report is made, and its ranking rule: [report.md](../report.md). The report itself is in `runs/full_data-v1.0/reports/latest/`, which is not in the repository.

## The full corpus (2026-10-22)

**On the full corpus** (2026-10-22, `reports/20261022-200259`; 20 s; 31 tables, 13 figures, 964 cards). Retrieval covers every question (852 papers, 904 reports); generation covers the Ragas sample (500 per corpus × 7 setups), judged by `gpt-6-luna`. The baseline is `fixed-size_no_overlap`.

- **The result:**
  - **Section chunking is the best choice in both corpora, with or without overlap.** It has the highest span recall at k = 5 (+0.060 papers, +0.056 reports over the baseline) and the highest or near-highest `fc_recall` (+0.061 to +0.065 papers, +0.054 to +0.062 reports). All four pass the ranking rule.
  - **Overlap helps fixed-size and sentence a little and section not at all.** `section_overlap` and `section_no_overlap` are within 0.01 of each other on every headline metric.
  - **`fixed-size_no_overlap` is the weakest setup.** `sentence_no_overlap` is no better on reports (`fc_recall` −0.001).
  - **The differences are small: 3–7 points at best.** Among the better setups (`sentence_overlap`, `fixed-size_overlap` and both section ones), they are below what 500 questions can detect.
- **Retrieval** (68 comparisons pass: 32 of them are the mechanical precision/IoU gain of overlap, and 7 are on context tokens):
  - **span_hit@5:** papers 0.86–0.90, reports 0.81–0.85. On papers, section passes on span_hit (+0.033 / +0.028) and MRR (+0.043 / +0.045), and every setup passes on span recall. On reports only span recall and `all_evidence` separate the setups: span recall `sentence_overlap` +0.028, section +0.056 / +0.054.
  - **At equal context** (1,300 tokens), the same ranking holds. On reports, section even hands over fewer tokens at k = 5: 1,199–1,236 against ~1,287, because its chunks are smaller (mean 213–219 tokens, p5 53–54).
  - **Fewer chunks hold the evidence:** section covers all of it with 1.02–1.05 chunks (248–265 tokens), fixed-size with 1.24–1.25 (318).
  - **Only a minority of questions separate the setups:** span_hit differs between setups on 181 of 852 papers questions (21%) and 246 of 904 reports questions (27%). No setup retrieves the evidence for 33 papers and 53 reports questions.
  - **Distractors are mostly near-duplicate documents:** report_84/86, report_89/90, report_111/112, paper_79/109, paper_18/20.
  - **The embedder is as big a lever as the chunker.** Qwen3-Embedding-0.6B is below bge-m3 in every setup (span recall −0.016 to −0.054), about as much as the best chunker gains over the baseline. Section stays in the top two under Qwen3 too (span recall Kendall tau 0.60 papers, 0.87 reports).
- **Generation** (35 comparisons pass):
  - **The gold passage is the ceiling:** `fc_recall` 0.84 papers, 0.79 reports; the setups reach 0.63–0.74.
  - **Every metric responds to retrieval except faithfulness.** The gold passage beats the setups by 0.12–0.13 on `fc_recall`, 0.24–0.28 on context precision, 0.13–0.19 on context recall and 0.08–0.09 on answer relevancy. That last one was flat (~0.54) in the previous round. Faithfulness stays at 0.92–0.95 everywhere, gold passage included.
  - **Papers:** every setup is above the baseline on `fc_recall` (+0.051 to +0.068). `sentence_overlap` and section also pass on context precision (+0.044) and context recall. Only `sentence_overlap` passes on Ragas' factual correctness (+0.040) and answer relevancy (+0.035).
  - **Reports:** `sentence_overlap` and section pass on `fc_recall` (+0.048 to +0.062). `fixed-size_overlap` and `section_overlap` pass on factual correctness (+0.048 / +0.050), section on context recall. Nothing passes on context precision.
  - **No setup passes on faithfulness or abstention.**
  - **Whether retrieval shows the evidence decides the answer.** With the evidence shown, `fc_recall` is 0.75–0.84; without it, 0.06–0.13, and 52–74% of those rows abstain. Evidence at ranks 2–5 is still used: `fc_recall` 0.74–0.82, against 0.80–0.83 at rank 1.
  - **Abstentions:** 9.6–13% per setup on papers, 14–19% on reports. The gold passage abstains on 3 and 18 of 500.
  - **Hallucination risk:** 12–24 rows per setup in 500 answer without the evidence shown and without a gold claim.
- **The judge:**
  - **It passes the check on the gold passage.** Context recall is 1 on 100% and 99% of the gold rows, context precision on 99% and 97%. Its chunk verdicts agree with span_hit in 92–96% of the rows (kappa 0.71–0.85).
  - **Where it finds a useful chunk the spans don't,** the chunk comes from the same document (209 papers, 230 reports) or from a near-duplicate (report_84, report_82, report_118).
  - **The ceiling understates the answers.** In a sample of the 267 gold-passage answers that miss a gold claim:
    - about half are real omissions by the generator ("subspecies", "instead of direct land acquisition");
    - about a third are the judge being strict ("only at 80%" read into "at 80%");
    - one is its own claim-splitting error (paper_95:s5612).

    The comparisons are paired, so this strictness affects every setup alike.
- **Read `fc_recall`, not Ragas' factual correctness.** 927 of the 4,300 answered rows that contain every gold claim score 0 on factual correctness.
  - In the sampled rows, the answer names a setting the gold answer leaves out ("in Europe", "of Kanjanaburi province", "in tsetse flies"). The judge then counts the whole claim as unsupported by the gold answer.
  - The answer prompt asks for the setting since 2026-10-21, and `gpt-6-luna` rejects whole claims (see [the judge comparison](evaluation.md#the-judge-gpt-6-luna-instead-of-gpt-41-mini-2026-10-21)).
  - Longer answers score lower on factual correctness (Spearman −0.24 / −0.31) and on faithfulness (−0.33 / −0.31), and less so on `fc_recall` (−0.15 / −0.26).
- **Breakdowns:**
  - **Two or more evidence quotes:** `fc_recall` is lower everywhere, gold passage included (0.74 against 0.86 on papers). On reports, section and `sentence_overlap` lead there (0.61–0.62 against 0.54).
  - **Long evidence** (upper tercile) lowers `fc_recall` by 0.06–0.17 against the short tercile.
  - **Definitions on reports** are the hardest type (0.50–0.61).
  - **Two-span pairs** (22 and 40 in the sample) are too few to read.
- **Smallest detectable difference at 500 questions per corpus:** `fc_recall` 0.062, factual correctness 0.053–0.054, context precision 0.048–0.050, answer relevancy 0.045–0.048, faithfulness 0.032–0.034. Detecting 0.05 on `fc_recall` would take ~770 questions per corpus, about all of them: papers has 852 and reports 904.

## The dev docs (2026-10-12)

[The 10 PDFs the settings were developed on](corpus.md#the-dev-docs-and-the-full-corpus).

**On the dev docs** (35 questions, 2026-10-12; 8 s; 31 tables, 13 figures, 24 cards):
- **Generation comparisons:** none of 130 passes the ranking rule.
- **Retrieval comparisons:** 6 of 160 pass, all on `precision` and `iou`, for setups with overlap. That is mechanical: precision and IoU count text that overlapping chunks repeat once, while `context_tokens` (what the generator reads) counts it every time. The report says so next to the table.
- **The judge checked on the gold passage:** context precision and recall are 1 on all 35 gold rows.
  - Where the judge and the spans disagree, its useful chunks come from the same document outside the evidence (20) or from report_16 (8).
  - Ragas' factual correctness follows claim precision almost exactly (Spearman 0.99). Both fall with answer length (−0.3 to −0.46), while `fc_recall` hardly does (−0.13 to −0.23).
- **Which metrics respond to retrieval** (gold passage − setups):
  - shown for context precision in both corpora, and for factual correctness, `fc_precision`, ROUGE-L and token F1 on reports;
  - `fc_recall`'s gap (+0.07 papers, +0.10 reports) isn't shown with 15–20 questions.
- **Smallest detectable difference at 300 questions per corpus** (the sample size then), from the dev spread (recompute on the final corpus): `span_recall` 0.04–0.05, `factual_correctness` 0.05–0.07, `fc_recall` 0.07–0.10.
