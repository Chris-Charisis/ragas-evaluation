# chunkeval

A pipeline that compares chunking methods for retrieval: PDFs are parsed, chunked, embedded and indexed, questions are generated, and the answers are scored. One CLI command per stage (`src/chunkeval/cli.py`).

Read [docs/development.md](docs/development.md) before changing code: package layout, import rules and how to add a stage option. Read [docs/testing.md](docs/testing.md) before writing or changing tests: what each test file covers and how to write new ones. The UI is built; [docs/ui-addition-plan.md](docs/ui-addition-plan.md#still-to-do) lists what to check before `UI-dev` is merged.

## The finished study must stay valid

The run `full_data-v1.0` took about 7 hours and paid API calls, and it is the project's result. Its saved files are reused only while these stay the same:

- **The prompt files** `prompts/*.md`. Any edit makes the results stale, even a blank line.
- **The cache keys** of answers and judge calls, and **the provenance records** each stage writes next to its output. Don't change their fields, names or order.
- **The files** in `data/` and `runs/`. Never write there by hand or from a test.

If a task seems to need a change to one of these, stop and say so.

## Money and shared machines

- **Never make a paid call without the user's OK for that run.** `chunkeval eval` is the only paid stage; `.env` holds a working key that it loads by itself.
- **Don't start pipeline stages** unless the task says to, and then only with `--config configs/smoke.yaml`. A stage on the default config writes into the finished run, and there is one GPU.

## Tests

```bash
uv run pytest -m "not ollama and not openai and not gpu and not weaviate"    # offline, about 115 s: after every change
```

- **A test must never touch the real `data/` or `runs/`.** Use `tmp_path`. The shared `cfg` fixture in `tests/conftest.py`, and `config_file` in `tests/test_cli.py`, redirect both `data_dir` and `runs_dir`. A test that loads a config of its own must redirect both too.
- The tests marked `ollama`, `openai`, `gpu` and `weaviate` need local services. Run them only when asked.

## Git

- **Commit only when the user asks.** One short lowercase line, past tense, no body and no co-author trailer: `fixed X, added Y`.
- **Add files by name, never `git add -A` or `git add .`:** the user sometimes keeps files of their own in the repo root, untracked on purpose.

## Writing

- **Docs:** `README.md` stays a short front page. Details go into `docs/`, one file per pipeline phase.
  - **Dated results** (what a run gave, trials, comparisons) go into `docs/findings/`. A stage's doc keeps a short reason with a link.
  - **`docs/testing.md`** has one line per test file. The details go into the test file's docstring.
  - **How one module works** goes into its docstring only. `docs/development.md` and `docs/ui-internals.md` have what several modules share, and the decisions behind it.
  - **`docs/ui.md`** is for people who use the UI, `docs/ui-internals.md` for people who change it.
- **Helper code** goes into `src/chunkeval/` as a stage or module, never into a `scripts/` folder.
- **Chunking methods** are called fixed-size, sentence and section in prose and in the UI. The keys `character` and `recursive` stay in the config, code and data.
