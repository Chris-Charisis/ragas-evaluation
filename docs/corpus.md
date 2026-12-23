# Corpus: parse, audit, chunk, embed, index

Stages 1–3 (`src/chunkeval/corpus/`): PDFs → one canonical text per document → chunks → vectors →
12 Weaviate collections. Weaviate itself is set up as described in [setup.md](setup.md#weaviate-docker).

**The study's corpus** is 150 papers (`paper_1` … `paper_150`) and 150 reports (`report_1` … `report_150`) in
`data/corpora/`, fixed on 2026-10-20. What was found in it, and on the 10 "dev docs" the settings were developed
on, is in [findings/corpus.md](findings/corpus.md).

## Parse (`parse`)

```bash
uv run chunkeval parse --corpus papers --limit 2    # smoke test
uv run chunkeval parse                              # every corpus; only new or changed PDFs are parsed
```

**What it does** (`corpus/parsing.py`), per PDF, with Docling:
1. Converts the PDF and keeps the body items in reading order (`parsing.include_labels`); page
   headers, footers and page numbers (Docling's furniture layer) never reach the text. Docling misses
   a few: report_7's running header is in its text 12 times as a heading (see
   [future work](future-work.md#running-headers-docling-leaves-in-the-text)).
2. If the text layer is broken (unreadable characters, or a duplicated hidden layer:
   `parsing.ocr_max_*_ratio`), converts it again with full-page OCR, and keeps the OCR output only
   if it helps (`ocr_helps`, see [the audit](findings/corpus.md#the-full-corpus-audit-2026-10-20)). Its warnings
   ("converting again with full-page OCR", "OCR doesn't fix it") are normal and need nothing from you.
3. Infers heading levels (`parsing.heading_levels`: font size, numbering, or flat).
4. Keeps the body only (`parsing.body[corpus]`): papers from the Introduction to the references,
   reports without contents, front and back matter. What went is in `meta.body`.
5. Joins the pieces into `CanonicalDoc.text`, with the offsets of every block and section. Every
   chunker and the Q-A generator work on this one string, so all character offsets are comparable.

The title comes from Docling, or from [configs/titles.csv](../configs/titles.csv)
(`parsing.title_overrides`) where Docling's is wrong.

**Doc ids are unique across corpora.** Before parsing anything, the stage refuses a PDF whose name
(without `.pdf`) another corpus already has, and names both files (`doc_id_clashes`). It checks the
PDFs of every configured corpus, the parsed documents of every corpus in `data/parsed/` (also one left
out of the config), and the documents with Q-A records (`raw.provenance.json`). Question ids are
`<doc_id>:<unit_id>`, without the corpus, so a shared id would make `gen-qa` skip the new document's
units as done and the report merge two corpora's questions.

**What it writes:** `data/parsed/<corpus>/<doc_id>.json` (doc_id = the file name without `.pdf`),
`data/parsed/<corpus>/_failures.jsonl` (the PDFs that failed in the last run, with the error; one
failure doesn't stop the corpus) and `data/parsed/<corpus>/_settings.yaml`, the config that built the
folder, written before anything in it changes. The parsed documents are shared by every `run_id` with this
data dir, so `parse` under other settings than that record (`parsing`, except `skip_section_titles` and
another corpus's body rule, and the corpus's PDF folder), or with documents and no record, is refused until
`--accept-config` ([the guard](development.md#the-guard-on-the-data-folder)).

**Cache.** A JSON is reused while the PDF's MD5, `PARSER_VERSION`, the Docling version, the parsing
settings and its title override are unchanged; otherwise the PDF is parsed again. So changing an OCR
threshold re-parses only the PDFs whose OCR decision flips, and a new title override only that
document. A JSON whose PDF is gone from the corpus folder is deleted. The full corpus takes 32 min.

**Why it works this way:** several of these rules answer something a real document raised, such as garbled OCR text, a wrong
title or a lost section ([what was raised, and where it stands](findings/corpus.md#what-the-dev-docs-raised-and-where-it-stands)).

## Audit (`audit`)

```bash
uv run chunkeval audit           # after parse, before chunk (~7 s)
```

**What it does** (`corpus/audit.py`). It checks the parsed corpus and flags; it never fixes or drops
anything. The checks: conversion failures, OCR, what each document lost to `parsing.body`, drop-list
candidates, suspicious titles (except those already in `configs/titles.csv`), garbled text and other
languages per text block, byte-identical PDFs and near-duplicates (8-word shingles), and size.

**What it writes:** `runs/<run_id>/audit.txt` (the summary, one part per check) and `audit.json` (the
numbers per document). What needs a decision is also logged as a warning:

| Warning | What to do |
|---|---|
| `not fully converted` | Open the PDF. Usually acceptable: report_102 of the study kept 24 pages. |
| `broken text layer?` (garbled text in most of a document) | Replace or remove the PDF. |
| `not in English` | Replace or remove the PDF: its questions would mix languages with the English prompts. |
| `byte-identical PDFs`, `near-duplicate pairs` | Remove one copy. A pair that shares only front matter can stay. |
| `suspicious titles without an override` | Add `corpus,doc_id,title` rows to the file `parsing.title_overrides` names, with the title on the PDF's first page. |

Also read the BODY SELECTION part of `audit.txt`: a document that lost most of its text to `parsing.body` points to a
missing start heading, or to a drop rule that went too far.

After a change, run `parse` and `audit` again until only warnings you accept are left. Only changed or retitled PDFs are
parsed again. **The corpus must be final before `chunk`:** adding or removing a document later changes the top-k of every
question, so everything from `chunk` on would have to be redone.

The garbled-text check needs the English word lists in `/usr/share/dict` (`sudo apt install wamerican wbritish`).

**On the full corpus** (2026-10-20) the audit led to several parser fixes, a longer drop list for the reports and 51
title overrides ([what was found and decided](findings/corpus.md#the-full-corpus-audit-2026-10-20)).

## Chunk (`chunk`)

```bash
uv run chunkeval chunk           # every corpus, all 6 variants (~1 min)
```

**What it does** (`corpus/chunking/`). Every document is cut by 3 methods, each with and without
overlap (`chunking.methods`, `chunking.overlap`), to `chunking.target_tokens` (256) with a cap of
`max_tokens` (512). 256 comes from the previous round and isn't tuned; it is no limit of the model, since bge-m3
reads up to 8,192 tokens:
- **fixed-size** (`character.py`): the baseline. Windows of a fixed number of characters, calibrated per
  corpus so the mean chunk is the target, each cut moved to the nearest whitespace.
- **sentence** (`sentence.py`): whole sentences (pysbd) packed towards the target.
- **section** (`recursive.py`): the same packing, but never across a section boundary; tiny sibling
  sections under one parent are merged (`chunking.min_section_tokens`).

**Names** (decided 2026-10-22): the report and these docs say fixed-size and section. The config, the
file names, chunk ids, Weaviate collections and stored tables keep the keys `character` and `recursive`
(`chunking.methods`, `analysis.baseline`), so nothing had to be recomputed. Why: "character" named the
unit, not the rule, and with "recursive" it read as LangChain's `CharacterTextSplitter` and
`RecursiveCharacterTextSplitter`, which cut differently.

Overlap is about `overlap_ratio` (12%) of the target: characters for the fixed-size windows, at least
one whole sentence for the other two. Sizes are measured in bge-m3 tokens, with the tokenizer pinned
to the same Hub commit as the bge-m3 embedder (`chunking.size_tokenizer_revision`; the config refuses
two different pins). Every chunk satisfies `text == doc.text[start:end]`.

**What it writes:** `data/chunks/<corpus>/<method>_<overlap|no_overlap>.jsonl`,
`data/chunks/<corpus>/_size_stats.json` (size distribution per variant, for the report) and
`data/chunks/<corpus>/_settings.yaml`, the config that built them. `chunk` under other `chunking` settings
than that record, or with chunk files and no record, is refused until `--accept-config`: the chunks are
shared by every `run_id` with this data dir ([the guard](development.md#the-guard-on-the-data-folder)).

**On the full corpus,** a fixed-size or sentence chunk is about 160 words in papers and 172 in reports. Section chunks
are smaller, above all in reports (213 tokens on average), which have many tiny sections; raising `min_section_tokens`
makes them larger, but mixes sections. Sentence overlap averages 40–44 tokens against 31 for fixed-size, because it
repeats at least one whole sentence ([the checks](findings/corpus.md#the-dev-docs-checks-of-the-chunks-on-the-full-corpus-2026-10-20)).

## Embed (`embed`)

```bash
ollama ps                        # must be empty: the embedders need the GPU
uv run chunkeval embed           # both models, every chunk file (~15 min on the full corpus)
```

**What it does** (`corpus/embedding.py`). It embeds every chunk file with both models, in fp16 on the
GPU (identical top-5 neighbours to fp32 on the dev chunks, at half the memory):
- **Primary: `BAAI/bge-m3`.** Used for everything: span metrics, RAG answers, Ragas. It needs no query instruction.
- **Secondary: `Qwen/Qwen3-Embedding-0.6B`.** Only the free span metrics are computed with it. Its job is to check whether the chunker ranking holds under a different embedder, and whether the embedder or the chunker is the bigger lever. Its queries need an `Instruct: …\nQuery:` prompt (set in the config).
- Both models produce 1024-dim vectors, so a mix-up never raises an error. Always pass vectors together with their embedder name.
- **Both are pinned to a Hub commit** (`revision` in `configs/default.yaml`, a full 40-character hash; a branch like `main` is rejected). Otherwise an upstream push could change the vectors mid-experiment, and queries would be embedded by a different model than the documents. The config comment shows how to look up the latest commit.

**What it writes:** per model, corpus and variant, `data/embeddings/<embedder>/<corpus>/<variant>.npy`
(the vectors, in chunk-file order) and a `.json` with the chunk ids and the settings that made them.

**Cache.** A re-run embeds only the chunk files whose content changed (content hashes, not file
times), or all of a model's files after its `revision` changes; that last one, and any other change to
the settings in a `.json`, is refused until `--accept-config`, because the vectors are shared by every
`run_id` with this data dir ([the guard](development.md#the-guard-on-the-data-folder)). Before loading each model the stage
asks Ollama what is loaded, and stops with the `ollama stop` command to run if a model holds the GPU;
it never unloads one itself.

## Index (`index`)

```bash
uv run chunkeval index --corpus papers --limit 1    # smoke test: the chunks of one paper
uv run chunkeval index --recreate                   # all 12 collections, replacing the smoke test
```

- **One object per chunk.** Its properties are the chunk's fields (all but `meta`), and its uuid is derived from `chunk_id`. It carries both named vectors, read from the `embed` cache; `index` never loads a model, so it can run while Ollama holds the GPU.
- **Exact search.** Both named vectors use a flat (brute-force) index with cosine distance, not HNSW. An approximate index can miss a true neighbour, and which one depends on insertion order, so a rebuild could move the retrieval metrics. On the full corpus a collection holds 5,170–9,097 objects (35–61 chunks per document), where brute force still takes milliseconds per query.
- **BM25 sees only `text`.** The ids and `section_path` are filterable (matched whole, so `paper_4` doesn't match `paper_4_suppl`) but not searchable, so the hybrid follow-up scores only the text the generator reads.
- **Provenance and re-runs.** Each collection's description holds a JSON record of what it was built from: a hash of the chunks, `--limit`, and the settings of both embedders (model id, revision, …). On a re-run:
  - a collection with the same provenance that passes verification is **skipped**;
  - any other existing collection is **refused**, with the inputs that differ named (e.g. after `chunk` or `embed` changed something, after a `--limit` smoke test, or with collections from another corpus). `--recreate` rebuilds it.
- **Verification after every build.** The object count must equal the chunk count. For 8 objects spread over the collection, the properties and both stored vectors must equal the chunk file and the cache. Both models give 1024-dim unit vectors, so this is what catches swapped names or rows shifted by one. Any failure stops the stage.
