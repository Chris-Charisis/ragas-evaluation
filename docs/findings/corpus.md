# Findings: the corpus

Dated results and decisions about the documents and their chunks. How the stages work: [corpus.md](../corpus.md).

## The dev docs and the full corpus

- **The final corpus** (fixed 2026-10-20): 150 papers (`paper_1` … `paper_150`) and 150 reports
  (`report_1` … `report_150`) in `data/corpora/`. The files were renamed on 2026-10-19;
  `data/corpora/rename_map.csv` maps the original names to the new ones, with each PDF's MD5.
- **The dev docs.** Before the final corpus existed, every setting was developed on 10 dev PDFs:
  first paper_4, paper_8, report_15 and report_16, then (2026-10-11, to develop the Q-A stages)
  paper_42, paper_74, paper_93, report_119, report_123 and report_140. The chunking numbers marked
  "dev docs" are from the first 4.
- **None of the dev docs is in the final corpus,** and their ids are the dev set's own: dev report_15
  ("Toward rice-based food systems transformation in Africa") is not today's report_15. Every
  finding marked "dev docs" in these docs refers to those 10 documents. Their outputs are archived
  in `data/_dev_archive/` and `runs/v2-pilot/`.

## The full-corpus audit (2026-10-20)

**The full-corpus audit (2026-10-20).** 150 papers and 150 reports were parsed (32 min, no failure; report_102 only partly converted, 24 pages kept). What was found and decided:
- **Parser fixes** (`PARSER_VERSION` 4; each with a test in `tests/test_parsing.py`):
  - Papers in Results-first order (no Introduction heading, Methods last) started at "Methods" and lost their Results and Discussion: 68–83% of paper_99, 111, 117 and 141. `start_titles` now include "results" and "results and discussion".
  - A paragraph opening with "(Additional file 1: Table S1)" counted as back matter and cut paper_64 and paper_71 in their Results. A lead label must now start with a letter.
  - PLOS ONE's first-page "Competing Interests:" footnote, placed after the Introduction heading, cut paper_75 to 921 characters. Lead labels in the first quarter of the body are ignored (`FRONT_LABEL_SHARE`).
  - A "Contents" or "Acknowledgments" heading in a larger font than the chapters after it dropped them all as its subsections: 50–99% of report_112, 127, 5, 103 and 114. A dropped section now takes its subsections only while they stay under 20% of the document (`DROP_MAX_SHARE`), else only its own text (`meta.body.dropped_own_text_only`).
  - Full-page OCR is kept only if it brings each triggering ratio under its threshold or at least halves it (`ocr_helps`). 24 of the 37 documents sent through OCR keep their text layer: their repeats are on the page (a form template printed 5 times, herbarium entries in an annex), not a duplicated layer, and the parser's de-duplication removes them anyway. They keep their exact text, without OCR noise.
  - The PDF's MD5 is part of the parse cache key, so a new file under an old name is parsed again, and a JSON whose PDF is gone from the corpus folder is deleted.
- **Reports' drop list,** extended from the section titles of the whole corpus: contents and list variants ("table of content", "content", lists of figures and tables), front and back matter (disclaimer, citation, about the authors, contact, copyright, credits, keywords, glossary, index, board of trustees, singular acknowledgment), abstracts in other languages (résumé, resumen, mots clés), and annexes and appendices by their first word (`drop_title_prefixes`: "Annex 2: Workshop agenda"), mostly agendas, participant lists and questionnaires.
- **Titles:** 51 documents had no title (8 fell back to the file name), a banner ("RTB Working Paper", "SPOTLIGHT", "1"), an author list, manuscript line numbers ("CAN 1 CARBOHYDRATE…"), a footnote marker ("1[C][W][OPEN]"), letter-spaced text or a French title on an English paper. [configs/titles.csv](../../configs/titles.csv) replaces them with the title on the first page (`parsing.title_overrides`).
- **Not changed:** no near-duplicates (no pair reaches a containment of 0.2; report_103 and report_114, two RTB working papers, shared 49% only while the parser had cut both down to their front matter), no byte-identical PDFs, and no document dominates its corpus (largest 2.1% of the text, unlike dev report_123 on the dev docs). The garbled-text check flags mostly author lists and affiliations, which stay. paper_77 has words split by spaces ("fami ly Bartonel laceae", ~20% of its blocks) and keeps them.

## What the dev docs raised, and where it stands

- **What each document lost:** check `meta.body` in every parsed JSON (`start`, `end`, `dropped_sections`, `chars_dropped`) and the warnings in the parse log.
  - **Now:** the `audit` stage reports it (BODY SELECTION); the parser fixes it led to are listed under [the audit](#the-full-corpus-audit-2026-10-20).
- **OCR thresholds:** recalibrate `parsing.ocr_max_*_ratio` from the `meta.text_layer.auto` ratios every parsed JSON keeps. Changing them re-parses only the PDFs whose OCR decision flips.
  - **Now:** kept at 0.01 (replacement characters) and 0.05 (repeated paragraphs). Instead, OCR output is kept only when it helps (`ocr_helps`, 2026-10-20): 13 documents keep full-page OCR, 24 more were converted again and kept their text layer.
- **Reports' drop list:** `parsing.body.reports.drop_titles` was built from two AfricaRice annual reports. Extend it from the full corpus (candidates are noted in the config).
  - **Now:** extended from the whole corpus (see [the audit](#the-full-corpus-audit-2026-10-20)).
- **OCR retried without need (dev report_140).** Its first conversion had 12.3% repeated paragraphs, so it was converted again with full-page OCR; afterwards the parser still reported 9.2%, yet only one block (a table footnote) actually repeats. Check what `repeated_paragraph_ratio` counts there before recalibrating its threshold: if repeated short items trigger it, it sends PDFs with a good text layer through OCR, which is slower and can garble text (see paper_4 below).
  - **Now:** a document whose ratio OCR doesn't fix keeps its text layer (`ocr_helps`).
- **Document titles.** Dev report_119 (a book chapter) got the publisher's banner as its title: "We are IntechOpen, the world's leading publisher of Open Access books…". The title is shown to the Q-A generator and to the critic, so check the titles of the full corpus (`parsing.doc_title`).
  - **Now:** 51 titles are replaced by `configs/titles.csv`, and the `audit` stage flags suspicious titles that have no override.
- **Garbled OCR text (dev paper_4).** Dev paper_4 is converted with full-page OCR because its text layer is duplicated (`repeated_paragraph_ratio` 0.12). In 7 paragraphs of sections 2, 3.1, 3.2 and 4.1, the OCR output is nonsense, e.g. "The GanbanlPlatondastenegtls initiadedbovemgonicatienebaitks…". That is about 2,100 of its 16,700 tokens (13%). Dev report_16, also OCR'd (for unreadable fonts), came out clean.
  - **Why it matters:** garbled chunks get indexed and compete in retrieval as noise. A Q-A unit drawn from them gives nonsense questions, and since the quote locator matches verbatim text, it can still "locate" a garbled quote. It also distorts the size stats (one garbled "sentence" alone is 529 tokens).
  - **A second kind, inside clean paragraphs:** dev paper_4 also has fragments of single letters mixed into otherwise normal paragraphs, e.g. "…potentially unique ar s s o e e o es ,sers s u ton Cryopreserved back-up collections…" or a paragraph opening "a re rs h n nd h- nae rnd s s u uun…". Their tokens per word is normal (1.36), and at block level neither tokens per word nor mean word length separates them from clean text (4.64 letters per word vs. 3.52 for a clean formula paragraph in dev paper_8). `sample_units` picked one such paragraph on the dev docs; the generation prompt tells the model to skip garbled text, and the critic sees the passage.
  - **Detecting it:** tokens per word is a good first signal: 3.4–17 in the garbled paragraphs vs. about 1.6 in normal text. But email contact lines in the reports also reach 3–4.5, so a second signal is needed, e.g. the share of words found in an English word list. Every generation unit stores its `tokens_per_word` in `meta`. `sample_units` already drops a single "sentence" longer than `unit_max_tokens`: on the dev docs only two, both garbled in dev paper_4 (529 and 401 tokens). The rest of the 669-token garbled paragraph splits into normal-sized sentences, which can still end up in a unit.
  - **Options considered:** (a) measure it as a third `meta.text_layer` ratio and flag or drop garbled blocks; (b) retry OCR with another engine or a higher image resolution; (c) OCR only the pages with the duplicated layer and keep the text layer elsewhere; (d) exclude the document.
  - **Now:** the `audit` stage measures both signals per block (tokens per word above 3, or under 60% English words). On the full corpus the only real OCR garbling is paper_8's (6.4% of its text; it keeps OCR because its duplicated layer drops from 12% to 1% repeated paragraphs); the other flagged blocks are mostly author lists and affiliations. Not changed (2026-10-20): none of the options was needed.

## The dev docs' checks of the chunks on the full corpus (2026-10-20)

- **Words per chunk (`words_mean`):** about 160 words at 256 tokens on the dev docs. On the full corpus: 158–159 for papers and 172 for reports (fixed-size and sentence), so the note on `target_tokens` in `configs/default.yaml` still holds.
- **Small section chunks on reports:** on the dev docs, section chunks average 192 tokens (vs. 256 for the other methods), and 5% are 40 tokens or less. Reports have many tiny sections (office addresses, "ISBN:", "Writing:"). On the full corpus: 213 tokens on average and 2% at 40 tokens or less (papers: 244 and 0.2%). The setting is `chunking.min_section_tokens` (40), which merges small sibling sections under the same parent only; raising it trades section purity for size.
- **Fixed-size window:** it is calibrated per corpus on every run: 1,027 chars for papers and 1,133 for reports on the full corpus (dev docs: 1,073 and 1,101). The chunk log has 9 "window … > max_tokens" warnings (dense tables in paper_21, paper_48, paper_89, report_26 and report_143); those windows are split into token windows.
- **Sentence overlap:** it averages 44 tokens on papers and 40 on reports vs. 31 for the fixed-size windows (dev docs: 42–47 vs. 31), because it repeats at least one whole sentence. That rule is deliberate (the docx suggests a 1-sentence overlap). Report the measured `overlap_tokens_mean` next to the results.

## The index

- **On the full corpus** (2026-10-20): 84,447 objects in the 12 collections, indexed and verified in 38 s.
