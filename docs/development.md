# Development

## Package layout

Module paths in these docs are relative to `src/chunkeval/`. The folders follow the pipeline order:

```
src/chunkeval/
├── cli.py              entry point, one subcommand per stage (`uv run chunkeval …`)
├── core/               shared by every stage, no pipeline logic
│   ├── schema.py       pydantic models of configs/*.yaml (`Config`) and REPO_ROOT
│   ├── config.py       load_config (with `extends`) / save_config (guarded), secrets from .env, collection_name
│   ├── data_record.py  what built a stage's output in the data folder, and the guard on it (`parse`, `chunk`, `embed`, `filter-qa`)
│   ├── store.py        JSONL / Parquet persistence, resumable appends, run folders
│   ├── lock.py         the file lock on runs/.lock: one stage at a time
│   ├── llm.py          one chat client for every LLM role (Ollama or OpenAI)
│   └── prompts.py      prompts/*.md split into checked `## <name>` sections
├── corpus/             stages 1–3: PDFs → indexed chunks
│   ├── parsing.py
│   ├── audit.py        the corpus checks between parse and chunk
│   ├── chunking/       base.py, character.py, sentence.py, recursive.py
│   ├── embedding.py
│   ├── indexing.py
│   └── removal.py      `remove-corpus`: everything of one corpus out of data/ and Weaviate
├── qa/                 stages 4–5: the ground-truth questions
│   ├── generation.py
│   └── filtering.py
├── evaluation/         stages 6–8
│   ├── retrieval.py
│   ├── retrieval_metrics.py
│   ├── answering.py
│   └── ragas_eval.py
└── analysis/           stage 9: the report
    ├── inputs.py       loads both tables and checks they belong together
    ├── stats.py        bootstrap, paired comparisons, the ranking rule
    ├── views.py        every table
    ├── plots.py, cases.py, report.py   figures, the case file, report.md
```

**Conventions:**
- **Always import with the full path,** for example `from chunkeval.core.store import write_jsonl` or `from chunkeval.qa.generation import QAPair`. Never use a bare `import config`, which only works by accident from inside the folder.
- **The package is installed in editable mode** by `uv sync`, through `[build-system]` in `pyproject.toml`. That's why no `PYTHONPATH=src` is needed anywhere, and why code changes take effect without reinstalling. After a fresh clone, or if `import chunkeval` fails, run `uv sync` once.
- **Relative paths** (configs, `data/`, `runs/`, `.env`) resolve against `REPO_ROOT`, the folder that holds `pyproject.toml`. It is searched upward from `core/schema.py`, so moving modules between folders can't break it.
- **`core/` is imported by every stage.** After changing anything there, run the whole test suite.
- **A new module** goes into the folder of its pipeline phase. A new subfolder needs an `__init__.py`.

## The CLI

**What the CLI does around every stage,** so stage code doesn't have to:
1. It validates the config and checks this stage's secrets, so a problem stops the run in the first second.
2. **It takes the lock,** so only one stage runs at a time. A second stage is refused at once, before it writes anything ([details](#one-stage-at-a-time)).
3. It logs to the console and to `runs/<run_id>/logs/<stage>_<timestamp>.log`.
4. **It checks two guards, writing nothing:** [the guard on a run's config](#the-guard-on-a-runs-config) and, for `parse`, `chunk`, `embed` and `filter-qa`, [the guard on the data folder](#the-guard-on-the-data-folder). When either objects, the stage is refused with one message that names both, and one `--accept-config` clears both.
5. Only then it saves the resolved config to `runs/<run_id>/config.yaml`, the record of what the run used, so a refused stage leaves no record behind. Paths under the repo are written relative to it, so the record still holds after the repo moves.
6. **For stages with local LLM roles** (`gen-qa`, `filter-qa`, `answer`): it runs `check_ollama` on the stage's own models first (another stage's model is neither loaded nor needed), then unloads them afterwards, even if the stage fails. `runs/<run_id>/ollama_models.jsonl` keeps the latest check of every model the run's stages used.
7. It calls the stage's `run(cfg, secrets, **options)` and logs how long it took. A failure is logged with its traceback and exits with code 1; Ctrl+C exits with 130.

**Adding a stage option:**
1. Register it in `cli.OPTIONS`.
2. List it in the stage's entry in `cli.STAGES`.
3. Add a keyword argument with the same name to that stage's `run`.

`tests/test_cli.py` fails if these three steps don't match.

**Guarding a stage's output in the data folder:** give the stage's `cli.Stage` a `data_guard="module:function"`, a function called like `run` that returns the `data_record.DataChange`s the call would make and writes nothing. The same test checks that it accepts the stage's options. The stage itself writes its record, if it has none yet ([the guard](#the-guard-on-the-data-folder)).

### One stage at a time

Two stages at once would compete for the one GPU and write to the same files, so `cli.main` takes a file lock (`core/lock.py`) and holds it until everything it does for the stage is over, the unloading of the Ollama models included: the GPU is free only after that.
- **One lock for the runs folder:** `<runs_dir>/.lock`, so it covers every `run_id` under it. Every command takes it, also `report`, `export-ragas`, `remove-corpus` and `eval --dry-run`: each reads or writes files another stage may be changing. There is no option to skip it.
- **It never waits.** A second stage exits at once with code 1, no traceback, and names the stage that runs, its `run_id`, its start time and its process number. Wait for that stage to end, or stop it with Ctrl+C in its own terminal.
- **A refused stage writes nothing:** no run folder, no log file, no change to the run's `config.yaml` or `config_history/`, also with `--accept-config`. The refusal goes to the console only. The lock comes after the config, the secrets and the options are checked, and before anything is written.
- **The OS releases it** (`fcntl.flock`) when the process ends, on a kill too, so there's never a stale lock to delete. Success, failure, Ctrl+C and the config guard's refusal all release it.
- **The file is for the message only.** While a stage runs it holds one JSON object, `{"stage", "run_id", "pid", "started"}`, and it is emptied before the lock is released. It is never deleted: a locked file that is deleted lets two processes each lock a different file of the same name. The lock alone decides: what a killed stage left behind is overwritten, and a file that is empty, half written or not that object while the lock is held gives the same refusal, only without the name.

### The guard on a run's config

A stage under a `run_id` that already recorded a config compares the two before any work (`config.check_config`, the first half of `config.save_config`). When a setting that can change a result differs, the stage **refuses**: it exits with code 1, names each changed key (`qa.critic_min_score: 4 -> 3`), and writes the refusal to the log. Otherwise the stages would replace the run's results with ones made under the new settings, without asking: `filter-qa` rewrites the question set, `retrieve` redoes stale files, `answer` and `eval` rewrite their tables. Two ways on:
- **A new experiment:** bump `run_id`. The old run stays as it was.
- **A change to this run:** re-run with `--accept-config`. The old record moves to `runs/<run_id>/config_history/config_<when it was replaced>.yaml`, so the run folder keeps every config its results were made under.

What doesn't count as a change, and is only logged:
- **Settings that can't change a result** (`config.UNGUARDED`): `paths.runs_dir`, `ollama.concurrency`, `ollama.context_length`, `ragas.max_workers`, `timeout`, `max_retries`, `max_cost_usd` and `prices`. The context length only decides whether a prompt fits, and a prompt that doesn't is never stored. A setting not on this list is guarded, so a new one is safe by default.
- **A setting the code added or removed** since the record was written: a key one side doesn't have, in a section. A new setting keeps the old behaviour. The exception is a setting added with a default and set to something else (`title_overrides`), which is a change.

A key added to a map the config fills in is a change like any other: a corpus in `paths.corpora`, a model in `embedding.models`. `--corpus` and `--limit` aren't part of the config, so a smoke test never trips the guard. Neither does `remove-corpus`: it isn't part of a run, so it neither saves nor checks a record.

`full_data-v1.0` was recorded before `extends` and the data-dir namespaces. Its first stage under this code refuses on two keys whose form changed but whose effect didn't: `embedding.cache_dir` (now derived) and `weaviate.collection_template` (now `{namespace}…`, empty for `data/`). One `--accept-config` clears both.

Its data folder was built before [the data folder's guard](#the-guard-on-the-data-folder), so it has no record either: `parse`, `chunk` and `filter-qa` each refuse once, with "nothing recorded how its output was built", and one `--accept-config` takes the output as built by the config in hand and records it. `embed` doesn't ask, because its vectors already record their settings, which match. Take that one `--accept-config` only with the config that built the data, `configs/default.yaml` as it is.

### The guard on the data folder

The guard on a run's config protects one `run_id`. But the parsed documents, chunks, vectors and questions live in `paths.data_dir`, which every `run_id` with that data dir shares: a config with a new `run_id` and 512-token chunks passes that guard, and `chunk` would silently replace the finished study's chunks. So `parse`, `chunk`, `embed` and `filter-qa` also compare, before any work (`cli.run_stage`, `core/data_record.py`), the settings that built the output they would replace with the config's, and **refuse** when they differ: exit code 1, no traceback, the folder, the run that built it (when the record names it) and each changed key (`chunking.target_tokens: 256 -> 512`), in the console and the log. `index` and `gen-qa` already refuse until `--recreate`; the later stages write under `runs/<run_id>/` only. Two ways on:
- **A new experiment:** give it a data folder of its own, `paths.data_dir` ([configs for other experiments](#configs-for-other-experiments)).
- **A change to this data folder:** re-run with `--accept-config`, which replaces the output. It is the same flag as the run's guard and clears both, so when both differ, one refusal names both changes: nobody accepts a replacement they weren't shown. A refused stage writes no `runs/<run_id>/config.yaml` either, which would make the run's guard refuse the corrected config, the one with its own `paths.data_dir`.

**What each stage records and compares:**

| Stage | Record | Compared | Protects |
|---|---|---|---|
| `parse` | `data/parsed/<corpus>/_settings.yaml` | everything under `parsing` except `skip_section_titles` (only `gen-qa` reads it) and another corpus's `body` rule; plus `paths.corpora.<corpus>`, because `parse` deletes the parsed JSON of every document whose PDF isn't in that folder | any `*.json` in the folder |
| `chunk` | `data/chunks/<corpus>/_settings.yaml` | everything under `chunking` | any `*.jsonl` in the folder |
| `embed` | the `.json` next to each `.npy`, which records its `settings` already | those `settings` against the embedder's, for each file this call would write (selected corpora × the config's variants × selected embedders) | the `.npy` |
| `filter-qa` | `data/qa/filtered.provenance.json`, by corpus (`filter_settings`) | the whole record, the critic's Ollama digest included | each selected corpus with a line in `filtered.jsonl` or `rejected.jsonl` |

- **The record of `parse` and `chunk`** is the whole resolved config, as `config.yaml` holds it, so a refusal can name the run that built the data. It sits inside the corpus's folder, so `cp -a data/parsed data/size512/` carries it and `remove-corpus` removes it; it isn't a `*.json`, which the stages read as documents. The stage writes it itself, per corpus, after its own early checks and right before it changes anything in that folder: a first run stopped by Ctrl+C resumes without `--accept-config`.
- **A setting under those sections that isn't listed as an exception counts,** so a new one is guarded by default. A setting the code added or removed since the record was written is only logged, as in the run's guard. Only settings are compared, not inputs: new PDFs, an edited `titles.csv` or a Docling upgrade pass.
- **Outputs without a record,** or with one that can't be read, are refused the same way, once: the message says nothing recorded how they were built, and that if this config built them, one `--accept-config` is enough. The stage then writes the record. A folder without such output has nothing to protect, whatever its record says.
- **A record that already holds the config's settings is left as it is,** so it keeps naming the run whose settings built the folder. A run that shares the data folder under the same settings (a new `run_id` with another retrieval mode, say) leaves it alone, and a later refusal names the run the data belongs to, not the last one that passed.
- **`embed` re-embeds without asking** a chunk file that changed under the same settings (`chunk` guarded that change) and a `.npy` without its `.json` (an embed that was interrupted: the `.json` is removed first and written last). The refusal has one line per corpus and setting (`embedding.models.qwen3_06b.revision: "97b0…" -> "0000…"`), not one per variant.
- **`filter-qa` asks Ollama** for the critic's digest, which is part of the settings, but only when a corpus has a record to compare. If Ollama can't be reached, or the critic model isn't pulled, the stage exits with code 1 and says so before anything is written, also with `--accept-config`: it never goes on unchecked.
- **A `filtered.provenance.json` that can't be read** (bad JSON, or not the expected mapping) stops `filter-qa` the same way, for every `--corpus` and also with `--accept-config`: the stage reads it only after it has replaced `filtered.jsonl` and `rejected.jsonl`, and would stop there. The message names the file. Fix it, or remove it: the corpora with lines are then refused once as having nothing recorded, and one `--accept-config` records them (the settings recorded for the corpora it carries over are lost with the file).
- **Called from Python, a stage is unguarded,** as before: the guard is the CLI's (`cli.Stage.data_guard`, a function called like `run` that returns the changes).

## Configs for other experiments

A config can start with `extends: <file>` (relative to its own folder) and hold only what differs. `load_config` reads the base first and puts the file on top:
- mappings merge key by key, at any depth;
- a list or a value replaces the base's;
- `null` removes the key, so the field's default applies (`title_overrides: null`), or leaves an entry out (`reports: null` under `paths.corpora`).

A base can extend another one. `runs/<run_id>/config.yaml` holds the merged result.

**What two configs share:**

| What | Where | Shared by |
|---|---|---|
| Parsed docs, chunks, the question set (`data/qa/`) | `paths.data_dir` | every config with that data dir, so `parse`, `chunk`, `embed` and `filter-qa` refuse to replace them under other settings |
| Chunk, query and de-duplication vectors | `embedding.cache_dir`; when unset, `<data_dir>/embeddings` | the same |
| Weaviate collections | `weaviate.collection_template`: `{namespace}` is empty for `data/`, and the data dir's name elsewhere (`data/size512` gives `Size512_papers_sentence_overlap_v2`), or `weaviate.namespace` | the same |
| Answer and judge caches | `paths.llm_cache_dir` (`data/llm_cache/`) | every config: a call is keyed by everything that decides it, so a hit is always the same call |
| Retrieval files, answers, Ragas table, reports | `runs/<run_id>/` | one run |
| Prompts | `prompts.*` | every config pointing at the file; the records hold its text's hash, not its path |

A data dir other than `data/` without `{namespace}` in the template is refused when the config loads: its `index --recreate` would replace the collections of `data/`. `weaviate.namespace: ""` shares them on purpose.

**1. Same documents, another setting.**
- **A setting used after the question set** (retrieval mode, k, the RAG generator or its prompt, the judge, the Ragas sample, the analysis): a new `run_id` is enough.
  ```yaml
  extends: default.yaml
  run_id: "full_data-hybrid-v1.0"
  retrieval: {mode: "hybrid"}
  ```
  Then `retrieve`, `answer`, `eval --dry-run`, `eval`, `report`, each with `--config`. The shared caches serve every call both runs make, for example the gold-passage answers and their judge calls.
- **A setting that builds `data/`** (parsing, chunk sizes, embedders, `gen-qa` or `filter-qa` settings): also give it its own data dir, so `data/` stays as the finished run used it. `parse`, `chunk`, `embed` and `filter-qa` refuse otherwise ([the guard on the data folder](#the-guard-on-the-data-folder)).
  ```yaml
  extends: default.yaml
  run_id: "size512-v1.0"
  paths: {data_dir: "data/size512"}
  chunking: {target_tokens: 512, max_tokens: 1024}
  ```
  Copy in what doesn't change: `cp -a data/parsed data/size512/` skips Docling, and `cp -a data/qa data/size512/` keeps the same questions. The vectors and collections are its own. A copy carries the records of its source, and the finished study's folders have none, so `parse` or `filter-qa` run on a copy of them asks once for `--accept-config`; `chunk` and `embed` start from nothing in the new folder.
- **A new chunking method** needs code: a `chunking.base.Chunker` subclass, its key in `schema.Chunking.methods` and in `chunking.CHUNKERS`, its arguments in `build_chunker`, and its report name in `analysis/inputs.py`. Then add it to `chunking.methods`. That is a setting under `chunking`, so `chunk` refuses until `--accept-config` ([the guard on the data folder](#the-guard-on-the-data-folder); under the same `run_id` the run's guard objects too, and the one flag clears both). The existing variants come out unchanged, so `embed` and `index` skip them and `eval` pays only for the new setup's rows.

**2. A new corpus on its own.** Give it its own data dir, so nothing of `papers` and `reports` is read or written:
```yaml
extends: default.yaml
run_id: "theses-v1.0"
paths:
  data_dir: "data/theses"
  corpora: {papers: null, reports: null, theses: "data/corpora/theses"}
parsing: {body: {papers: null, reports: null}, title_overrides: null}
```
Run every stage with `--config` on it. It gets its own question set (its own generator, critic and thresholds if wanted), its own labelling sample and its own report. It shares the Weaviate server (under its own collection names), Ollama, the GPU and the LLM caches.

**3. A new corpus with some or all of the existing ones.** Keep `data/`, so the corpora share one question set, made the same way:
1. Add the corpus to `paths.corpora` (a `parsing.body` rule is optional). Give its files their own prefix: question ids are `<doc_id>:<unit_id>`, so `parse` refuses a document id another corpus already has.
2. Run `parse` through `gen-qa` with `--corpus <new>`, then `filter-qa --corpus <new>`. The other corpora's lines in `filtered.jsonl` and `rejected.jsonl` are carried over unchanged.
3. Use a new `run_id`, then run `retrieve`, `answer`, `eval` and `report`. The shared caches serve papers and reports, so the judge pays only for the new corpus (check with `eval --dry-run`).

For only some of the existing corpora, an overlay leaves the others out (`paths.corpora: {reports: null}` and `parsing.body: {reports: null}`), with its own `run_id`: under the old one, `retrieve` and `eval` would rewrite that run's tables without them. `gen-qa` and `filter-qa` record their settings per corpus, and the report warns when the corpora of a run were made with different ones.

A corpus left out of a config is still in `data/`: `filter-qa` carries its lines over, its collections stay, and `parse` keeps its doc ids reserved. Adding it back costs nothing.

**4. A smoke test of the whole chain on a few documents.** `configs/smoke.yaml` gives it a workspace of its own: `data/smoke/`, `runs/smoke/` and the collections `Smoke_*`. Nothing of `data/` or of another run is touched; only the answer and judge caches (`data/llm_cache/`) are shared. The questions and the critic's scores belong to the workspace, so `gen-qa` and `filter-qa` ask the local models again. `parse --limit` picks the documents, and every later stage takes all of them:
```bash
C="--config configs/smoke.yaml"
uv run chunkeval parse $C --limit 2      # the first 2 PDFs of each corpus
uv run chunkeval chunk $C                # from here on: every document parsed above
uv run chunkeval embed $C
uv run chunkeval index $C
uv run chunkeval gen-qa $C
uv run chunkeval filter-qa $C
uv run chunkeval retrieve $C
uv run chunkeval answer $C
uv run chunkeval eval $C --dry-run       # then without --dry-run: paid, capped at $1 (ragas.max_cost_usd)
uv run chunkeval report $C
```
The character window is calibrated on these few documents, so their chunks differ a little from the full corpus's.

**A `data/smoke/` made before [the data folder's guard](#the-guard-on-the-data-folder)** (the one of 2026-10-28) has no record for `parse` and `chunk`: `parse $C --limit 2` and `chunk $C` each ask once, with "nothing recorded how its output was built", and one `--accept-config` takes the output as built by `configs/smoke.yaml` as it is and records it (both corpora, in `data/smoke/parsed/` and `data/smoke/chunks/`). `embed $C` and `filter-qa $C` ask nothing: the vectors' settings and `filtered.provenance.json` match the config, `filter-qa` unless Ollama's digest of the critic model changed since (a re-pulled tag), which it names. The run's own `runs/smoke/config.yaml` has nothing to object to. A smoke folder made by this code asks nothing.

To start over, delete `data/smoke/` and `runs/smoke/`. The next `index` then refuses the old `Smoke_*` collections, which were built from other chunks, until you run it with `--recreate`.

### Removing a corpus for good

```bash
uv run chunkeval remove-corpus reports         # lists what it would remove; removes nothing
uv run chunkeval remove-corpus reports --yes   # removes it
```

**What goes** (`corpus/removal.py`), from the config's data dir and Weaviate:
- `data/parsed/<corpus>/` and `data/chunks/<corpus>/`;
- its vectors: `data/embeddings/<embedder>/<corpus>/`, `queries/<embedder>/<corpus>.*` and `dedup/<embedder>/<corpus>.*`;
- its lines in `raw.jsonl`, `gen_dropped.jsonl`, `filtered.jsonl` and `rejected.jsonl`, and its entries in both provenance files of `data/qa/`. The other corpora's lines stay as they are;
- its Weaviate collections, for every chunking method and overlap under the data dir's namespace, but only those whose provenance says `index` built them from its chunks.

Its doc ids are then free again.

**What stays, on purpose:**
- **The inputs:** its PDFs, the configs and `configs/titles.csv`. The command edits no input, so everything it removes can be rebuilt from them. Delete `data/corpora/<corpus>/` and its rows in `rename_map.csv` and `titles.csv` yourself if you want them gone too.
- **`runs/`:** the results of finished runs, the record of what was measured.
- **The caches keyed by content** (`data/llm_cache/`, `data/qa/critic_scores.jsonl`): an entry only ever serves the identical call, so a leftover can't affect another corpus. If the corpus comes back, nothing is asked or paid for again.

**Refused** while any config with the same data dir still lists the corpus (the one given, or any of `configs/*.yaml`): the next `parse` would bring it back, or another experiment still needs it. Take it out of `paths.corpora` and `parsing.body` of each first. A name with nothing to remove is refused too (a typo). Weaviate must be running, so the list is complete before anything is removed. The command doesn't overwrite the run's `config.yaml`, and it can be run again after a crash.

## Testing

How to run the tests, what each test file covers, and how to write new ones: [testing.md](testing.md).

## Dependencies

- **Declared directly** (2026-10-12): `numpy`, `pandas`, `pyarrow`, `scipy` and `tabulate`, which `analysis/` imports and which came only through other packages before. They were added with `uv add --no-sync` and installed with `uv sync --inexact`, which kept the extra CUDA libraries.
- **Installed with uv:** all the pipeline libraries, plus pytest in the dev group, plus `chunkeval` itself in editable mode.
  - **On a fresh clone,** run `uv sync`.
  - **On the existing `.venv`,** use `uv sync --inexact`. It also holds packages that aren't in the lockfile (CUDA 12 libraries left over from the torch upgrade), and a plain `uv sync` would uninstall them.
- **ragas** is still 0.2.15. Upgrading changes its API, so read the migration notes first. `eval` uses its prompts, parsers and scoring code directly, and caches every judge call under the Ragas version, so an upgrade re-asks (and re-pays) every call; `tests/test_ragas_eval.py` checks the stage still matches Ragas' own metrics. Ragas 0.2.x sends usage data to its developers unless `RAGAS_DO_NOT_TRACK` is set: `ragas_eval.py` sets it before importing ragas.
- **Ollama** serves the local LLMs. It's a system service, not a Python package; the code reaches it with the `openai` client.
