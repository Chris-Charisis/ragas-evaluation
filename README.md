# Ragas evaluation pipeline

Which way of chunking documents gives the best retrieval and the best answers in our agricultural RAG
system? The chunkeval module compares 3 chunking methods (fixed-size character windows, whole sentences, and whole sentences
within one section), each with and without overlap, on two corpora:
- **papers**: 150 structured scientific papers
- **reports**: 150 free-format reports

It generates a question set from the documents themselves, with the evidence of each answer located in
the text. Then every question is retrieved against every chunker with two embedders and answered by a
local LLM. Retrieval is scored with exact span metrics and the answers with Ragas, and every comparison
is paired by question, with bootstrap intervals.

**The result:** section chunking came out best in both corpora: its top 5 chunks hold about 6 percentage points more of
the evidence than those of the baseline, fixed-size windows without overlap. The differences are small, 3 to 7 points at
best, and too small to rank the better setups (section, and the other two with overlap) against each other
([all results](docs/findings/results.md)).

It replaces the pipeline of a previous round, which isn't in this repository.

## Quick start

**New here? Follow [Getting started](docs/getting-started.md):** from an empty machine to a first report on your own PDFs,
through the local web page.

If the machine already has everything (Linux, an NVIDIA GPU with 16 GB, Docker, [uv](https://docs.astral.sh/uv/) and
Ollama with the project's models):

```bash
uv sync                            # installs the package and its dependencies (uv.lock)
cp .env.example .env               # then fill in OPENAI_API_KEY and a new WEAVIATE_API_KEY
docker compose up -d               # Weaviate
uv run pytest -m "not ollama and not openai and not gpu and not weaviate"   # offline tests
uv run chunkeval --help            # the stages
uv run chunkeval status            # which stages are up to date, stale or missing
uv run --group ui chunkeval ui     # the local web page (docs/ui.md)
```

## Stages

Run them in this order. Each writes its own files, so a stage can be run again without repeating the earlier ones, and it redoes only what is missing or out of date.

| # | Command | What it does | Details |
|---|---|---|---|
| 1 | `parse` | reads each PDF into one text with its sections (Docling) | [corpus](docs/corpus.md#parse-parse) |
| 1b | `audit` | flags documents to fix or replace: garbled, not in English, duplicates, wrong titles | [corpus](docs/corpus.md#audit-audit) |
| 2 | `chunk` | cuts the texts in 6 ways: fixed-size, sentence and section, each with and without overlap | [corpus](docs/corpus.md#chunk-chunk) |
| 2b | `embed` | turns the chunks into vectors with bge-m3 and Qwen3-Embedding | [corpus](docs/corpus.md#embed-embed) |
| 3 | `index` | loads chunks and vectors into 12 Weaviate collections | [corpus](docs/corpus.md#index-index) |
| 4 | `gen-qa` | writes questions with answers, and locates the evidence in the text (local LLM) | [questions](docs/qa.md#q-a-generation-gen-qa) |
| 5 | `filter-qa` | keeps the good questions: checks, a local critic, no duplicates | [questions](docs/qa.md#q-a-filtering-filter-qa) |
| 6 | `retrieve` | searches every collection with every question, and scores what was found | [evaluation](docs/evaluation.md#retrieval-and-span-metrics-retrieve) |
| 7 | `answer` | answers each question from the chunks found, and from the right passage (local LLM) | [evaluation](docs/evaluation.md#rag-answers-answer) |
| 8 | `eval` | has the answers judged with Ragas and an OpenAI model. **The only paid stage,** with a cost cap | [evaluation](docs/evaluation.md#ragas-evaluation-eval) |
| 9 | `report` | tables, figures and paired comparisons, in `runs/<run_id>/reports/latest/` | [report](docs/report.md) |

```bash
uv run chunkeval parse --help                          # the options of a stage
uv run chunkeval parse                                 # run it on configs/default.yaml
uv run chunkeval parse --config configs/other.yaml     # on another experiment
```

- **The default config is the finished study.** A new experiment gets a small config of its own, with its own `run_id` and data folder, from the UI's [Setup screen](docs/ui.md#the-setup-screen) or [by hand](docs/development.md#configs-for-other-experiments).
- **Nothing is replaced unnoticed.** A stage refuses to run when a setting differs from the one its earlier results were made with, unless you pass `--accept-config` ([the guard](docs/development.md#the-guard-on-a-runs-config)).
- **To try the whole chain on a few documents,** use `--config configs/smoke.yaml` ([the commands](docs/development.md#configs-for-other-experiments)).
- **Two more commands:** `export-ragas` writes exactly what Ragas scored to a file ([details](docs/evaluation.md#ragas-evaluation-eval)), and `remove-corpus` takes a corpus out for good ([details](docs/development.md#removing-a-corpus-for-good)).

## Key decisions

- **The questions favour no chunking method.** They are made from the documents' own paragraphs, not from chunks. Each answer quotes its evidence word for word, and a question whose quote can't be found in the text is dropped.
- **All methods cut the same text,** so what was found can be compared with the evidence character by character, without a judge.
- **Real answers are judged.** Ragas reads what a fixed local model answered from the chunks found. The previous round gave it the question generator's own answer.
- **Two embedders.** bge-m3 is used for everything. Qwen3-Embedding only checks that the ranking of the methods doesn't depend on the embedder.
- **No model judges its own text.** Gemma writes the questions, gpt-oss checks them, Qwen answers them, and OpenAI's `gpt-6-luna` judges the answers.
- **Nothing is paid for twice.** Every answer and judge call is saved, and shared by all experiments.

## Documentation

| File | Contents |
|---|---|
| **To use it** | |
| [getting-started.md](docs/getting-started.md) | Install, then a first experiment on your own PDFs in the UI |
| [ui.md](docs/ui.md) | The UI, screen by screen |
| [setup.md](docs/setup.md) | The settings of Ollama and Weaviate, Ollama in Docker, and [problems with their fixes](docs/setup.md#problems) |
| [rerun.md](docs/rerun.md) | Repeating the study on another machine |
| **How the stages work** | |
| [corpus.md](docs/corpus.md) | Parse, audit, chunk, embed, index |
| [qa.md](docs/qa.md) | Making and filtering the questions, hand labelling |
| [evaluation.md](docs/evaluation.md) | Retrieval and its metrics, the answers, Ragas and its cost guard |
| [report.md](docs/report.md) | What the report shows, and when it calls a method better |
| **What was found** | |
| [results.md](docs/findings/results.md) | The study's results |
| [corpus](docs/findings/corpus.md), [questions](docs/findings/questions.md), [evaluation](docs/findings/evaluation.md) | The dated trials behind each stage's settings |
| **To change it** | |
| [development.md](docs/development.md) | Package layout, the CLI, configs for other experiments, dependencies |
| [ui-internals.md](docs/ui-internals.md) | How the UI works inside |
| [testing.md](docs/testing.md) | Running the tests, and what each file covers |
| [future-work.md](docs/future-work.md) | Extensions left out for now |
