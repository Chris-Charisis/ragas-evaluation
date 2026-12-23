# Development

## Package layout

Module paths in these docs are relative to `src/chunkeval/`. The folders follow the pipeline order:

```
src/chunkeval/
├── cli.py              entry point, one subcommand per stage, and `status` and `ui` (`uv run chunkeval …`)
├── status.py           `chunkeval status`: which stages are missing, partial, up to date, stale or unknown; reads only
├── ui/                 `chunkeval ui`: the local web UI; needs the `ui` dependency group. Its modules: docs/ui-internals.md
├── core/               shared by every stage, no pipeline logic
│   ├── schema.py       pydantic models of configs/*.yaml (`Config`) and REPO_ROOT
│   ├── config.py       load_config (with `extends`) / save_config (guarded), secrets from .env (`load_secrets`; `read_secrets` without touching the environment, for the UI), collection_name
│   ├── data_record.py  what built a stage's output in the data folder, and the guard on it (`parse`, `chunk`, `embed`, `filter-qa`)
│   ├── store.py        JSONL / Parquet persistence, resumable appends, run folders
│   ├── lock.py         the file lock on runs/.lock: one stage at a time
│   ├── progress.py     what a running stage reports: runs/<run_id>/stages/<stage>.json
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

**The prompts** are outside the package, in `prompts/` at the repo root: the three shipped files, `prompts/templates/`, the same three with `{{markers}}` for the subject, and `prompts/<experiment>/`, what the Setup screen made from the templates ([prompts on another subject](#configs-for-other-experiments)).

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
3. It logs to the console and to `runs/<run_id>/logs/<stage>_<timestamp>.log`, and from right after the log file opens it keeps the stage's [progress file](#progress), `runs/<run_id>/stages/<stage>.json`, with how the stage ended (also when a guard refuses it).
4. **It checks two guards, writing nothing:** [the guard on a run's config](#the-guard-on-a-runs-config) and, for `parse`, `chunk`, `embed` and `filter-qa`, [the guard on the data folder](#the-guard-on-the-data-folder). When either objects, the stage is refused with one message that names both, and one `--accept-config` clears both.
5. Only then it saves the resolved config to `runs/<run_id>/config.yaml`, the record of what the run used, so a refused stage leaves no record behind. Paths under the repo are written relative to it, so the record still holds after the repo moves.
6. **For stages with local LLM roles** (`gen-qa`, `filter-qa`, `answer`): it runs `check_ollama` on the stage's own models first (another stage's model is neither loaded nor needed), then unloads them afterwards, even if the stage fails. `runs/<run_id>/ollama_models.jsonl` keeps the latest check of every model the run's stages used.
7. It calls the stage's `run(cfg, secrets, **options)` and logs how long it took. A failure is logged with its traceback and exits with code 1; Ctrl+C exits with 130.

**Adding a stage option:**
1. Register it in `cli.OPTIONS`.
2. List it in the stage's entry in `cli.STAGES`.
3. Add a keyword argument with the same name to that stage's `run`.

`tests/test_cli.py` fails if these three steps don't match. The UI offers each option on its Run screen only when `ui/runner.py` says where it goes (`WIDGET_OPTIONS`, `BUTTON_OPTIONS` or `NOT_OFFERED`), and `tests/test_ui_runner.py` fails for an option in none of them: decide it there too.

**`chunkeval ui`** is no stage, like `status`: it replaces the process with the Streamlit server running `ui/app.py` on 127.0.0.1, without its Deploy button and developer menu ([why](ui-internals.md#starting-the-page)), and takes no lock, writes no log file or run folder and needs no secrets.

**Guarding a stage's output in the data folder:** give the stage's `cli.Stage` a `data_guard="module:function"`, a function called like `run` that returns the `data_record.DataChange`s the call would make and writes nothing. The same test checks that it accepts the stage's options. The stage itself writes its record, if it has none yet ([the guard](#the-guard-on-the-data-folder)).

### One stage at a time

Two stages at once would compete for the one GPU and write to the same files. So `cli.main` takes a file lock and holds it until the stage and the unloading of its models are over (`core/lock.py`; its docstring has the details).
- **One lock for the runs folder,** `<runs_dir>/.lock`, so it covers every `run_id` under it. Every command takes it, also `report`, `export-ragas`, `remove-corpus` and `eval --dry-run`: each reads or writes files another stage may be changing. **The one exception is [`chunkeval status`](#status),** which writes nothing and only looks at who holds the lock (`lock.probe`).
- **A second stage is refused at once** (exit code 1), and the message names the stage that runs, its `run_id`, its start time and its process number. The refused stage writes nothing: no run folder, log or progress file, and no change to `config.yaml`, also with `--accept-config`. Wait for the other stage, or stop it with Ctrl+C in its own terminal.
- **There is never a stale lock to delete:** the OS releases it when the process ends, on a kill too. Don't delete the file: two processes could then each lock a different file of the same name.

### Progress

A stage reports how far it is, so that the UI, `chunkeval status` and the log can show it and the time left. Two calls do it, in the stage's own thread:
```python
from chunkeval.core import progress

progress.step("answers", len(todo))     # a new step: what is counted (a short plural noun), and how many
for item in todo:
    ...
    progress.advance()                  # one more; advance(n) for n
    progress.advance(skipped=True)      # one that needed no work: cached, up to date, nothing left to ask
```
Both do nothing when no stage is tracked, so a stage function called directly (a test, a notebook) is unchanged. Only `cli.run_stage` tracks a stage.

**The file** is `runs/<run_id>/stages/<stage>.json`: the stage's status (`running`, `done`, `failed`, `stopped` or `refused`), its times, log, step, counts and error. Its fields, when it is written and how the time left is worked out are in the docstring of `core/progress.py`. **Read it only with `progress.read(cfg, stage)`:** a killed stage can't write that it died, and `read` tells by the lock.

**What each stage counts:**

| Stage | Step | Total | One unit |
|---|---|---|---|
| `parse` | documents | the PDFs of the selected corpora, after `--limit` | a PDF; cached ones are `skipped`, a failed one is work |
| `gen-qa` | documents | the documents of the selected corpora | a document; one where nothing was asked is `skipped` |
| `embed` | chunk files | the files that need embedding, over every selected embedder | a file |
| `index` | collections | corpora × methods × overlaps | a collection; up to date ones are `skipped` |
| `retrieve` | collections | the embedders' searches (the baselines are quick and not counted) | a search |
| `filter-qa` | critic requests | the critic requests to ask, over all its batches | a finished request |
| `answer` | answers | the generator requests to ask | a finished request |
| `eval` | judge calls | the estimate's call count (an estimate: the NLI calls depend on the answers) | a call that ended, with a result, an unusable output or an API error; a call the cap refused doesn't count |

**Adding it to a new loop:**
1. Call `progress.step(name, total)` once the total is known and before the first unit of work, after the stage's early checks, so a refused stage doesn't start a step. Compute the total from what the stage will really do (the todo list), not from what exists.
2. Call `progress.advance()` once per unit, after the unit's work, on every path through the loop (a `continue` that skips the unit still counts it, when the total includes it). A unit that needed no work is `progress.advance(skipped=True)`: it counts as done, but stays out of the time left. A unit that failed was work.
3. For LLM requests, don't call it yourself: pass `progress=True` to `ChatLLM.chat_many`, which counts each finished request (failed ones too) after `on_result`. The default is `False`, so a batch that is only a part of a step (`gen-qa` asks one per document) doesn't count.
4. Don't split or re-batch a call to get finer progress when its batch composition can change the result: the embeddings of the finished study must stay identical.

### Status

`uv run chunkeval status [--config configs/default.yaml] [--json] [-v]` says, for each stage from `parse` to `report`, whether its output is up to date, judged against the files on disk now. The UI's Run screen reads its JSON.

| State | When |
|---|---|
| `up_to_date` | every item (document, file or collection) is |
| `stale` | an item was made from other inputs or settings than the ones on disk now |
| `unknown` | none is stale, and an item can't be judged: Weaviate or Ollama is down, nothing recorded how it was made, or the check itself failed |
| `missing` | nothing is there |
| `partial` | the rest: a mix of up to date and missing, or a collection built with `--limit` |

- **It only reads.** It creates and writes nothing anywhere, takes no lock and needs no secrets, so it works while a stage runs. The exit code is 0 whatever the states.
- **Each stage is judged against its inputs as they are,** not as they would be after an earlier stage ran again: a stale `parse` doesn't make `chunk` stale.
- **What a check compares** is in the docstring of its function, `check_<stage>` in `status.py`. The module's docstring has the rules they share, such as when Ollama is asked for a model's digest.
- **Two limits:** a `gen-qa` that stopped in the middle of a document shows only in its last-run line, and `eval` is checked on one row per setup. `chunkeval eval --dry-run` names every call it would pay for.
- **`index`** can take up to 30 s when Weaviate accepts the connection but never answers, the client's own timeout.

**The JSON** is the only thing on stdout with `--json`; the log goes to stderr:
```
{"run_id", "config", "data_dir",           # paths as `config.shown_path` gives them
 "checked": "2026-12-14T10:00:00",         # local time, to the second
 "running": {"stage", "run_id", "pid", "started"} | {} | null,    # who holds the lock now, under any run_id; {}: held, details unreadable
 "config_changes": ["key: old -> new", …] | null,                 # `config.check_config`; null when the run has no config.yaml
 "warnings": ["can't read the lock: …", …],                       # [] normally; one line for each run-level read that failed
 "stages": [{"stage", "state", "summary", "details", "last_run"}, …]}
```
A read that failed leaves its field null, which is also what "nothing there" looks like: only `warnings` tells the two apart.

**Adding a check:** write `check_<stage>(cfg, secrets) -> status.Check` and add it to `status.CHECKS`, in pipeline order (`tests/test_status.py` checks the order against `cli.STAGES`). Import a heavy stage module (one that imports weaviate or ragas) inside the check, so a check that isn't reached doesn't pay for it. A check applies the stage's own rule, not a copy of it: where the rule sits inside a function that also does work, make it a function of the stage's module that the stage calls too, as `ragas_eval.answer_file_problem` and `filtering.unfiltered_pairs` are.

### The guard on a run's config

A stage under a `run_id` that already recorded a config compares the two before any work (`config.check_config`, the first half of `config.save_config`). When a setting that can change a result differs, the stage **refuses**: it exits with code 1, names each changed key (`qa.critic_min_score: 4 -> 3`), and writes the refusal to the log. Otherwise the stages would replace the run's results with ones made under the new settings, without asking: `filter-qa` rewrites the question set, `retrieve` redoes stale files, `answer` and `eval` rewrite their tables. Two ways on:
- **A new experiment:** give it [a config of its own](#configs-for-other-experiments) with another `run_id`. The old run stays as it was.
- **A change to this run:** re-run with `--accept-config`. The old record moves to `runs/<run_id>/config_history/config_<when it was replaced>.yaml`, so the run folder keeps every config its results were made under.

What doesn't count as a change, and is only logged:
- **Settings that can't change a result** (`config.UNGUARDED`): `paths.runs_dir`, `ollama.concurrency`, `ollama.context_length`, `ragas.max_workers`, `timeout`, `max_retries`, `max_cost_usd` and `prices`. The context length only decides whether a prompt fits, and a prompt that doesn't is never stored. A setting not on this list is guarded, so a new one is safe by default.
- **A setting the code added or removed** since the record was written: a key one side doesn't have, in a section. A new setting keeps the old behaviour. The exception is a setting added with a default and set to something else (`title_overrides`), which is a change.

A key added to a map the config fills in is a change like any other: a corpus in `paths.corpora`, a model in `embedding.models`. `--corpus` and `--limit` aren't part of the config, so a smoke test never trips the guard. Neither does `remove-corpus`: it isn't part of a run, so it neither saves nor checks a record.

`full_data-v1.0` was recorded before `extends` and the data-dir namespaces. Its first stage under this code refuses on two keys whose form changed but whose effect didn't: `embedding.cache_dir` (now derived) and `weaviate.collection_template` (now `{namespace}…`, empty for `data/`). One `--accept-config` clears both.

Its data folder was built before [the data folder's guard](#the-guard-on-the-data-folder), so it has no record either: `parse`, `chunk` and `filter-qa` each refuse once, with "nothing recorded how its output was built", and one `--accept-config` takes the output as built by the config in hand and records it. `embed` doesn't ask, because its vectors already record their settings, which match. Take that one `--accept-config` only with the config that built the data, `configs/default.yaml` as it is.

### The guard on the data folder

The guard on a run's config protects one `run_id`. But the parsed documents, chunks, vectors and questions live in `paths.data_dir`, which every `run_id` with that data dir shares: without a second guard, a new `run_id` with 512-token chunks would silently replace the finished study's chunks. So before any work, `parse`, `chunk`, `embed` and `filter-qa` also compare the settings that built the output they would replace with the config's. They **refuse** when these differ: exit code 1, with the folder, the run that built it and each changed key (`chunking.target_tokens: 256 -> 512`). `index` and `gen-qa` have a check of their own and refuse until `--recreate`; the later stages write under `runs/<run_id>/` only. Two ways on:
- **A new experiment:** give it a data folder of its own, `paths.data_dir` ([configs for other experiments](#configs-for-other-experiments)).
- **A change to this data folder:** re-run with `--accept-config`, which replaces the output. It is the same flag as the run's guard, and one refusal names the changes of both, so nobody accepts a replacement they weren't shown.

**What each stage records and compares:**

| Stage | Record | Compared | Protects |
|---|---|---|---|
| `parse` | `data/parsed/<corpus>/_settings.yaml` | everything under `parsing` except `skip_section_titles` (only `gen-qa` reads it) and another corpus's `body` rule; plus `paths.corpora.<corpus>`, because `parse` deletes the parsed JSON of every document whose PDF isn't in that folder | any `*.json` in the folder |
| `chunk` | `data/chunks/<corpus>/_settings.yaml` | everything under `chunking` | any `*.jsonl` in the folder |
| `embed` | the `.json` next to each `.npy`, which records its `settings` already | those `settings` against the embedder's, for each file this call would write (selected corpora × the config's variants × selected embedders) | the `.npy` |
| `filter-qa` | `data/qa/filtered.provenance.json`, by corpus | the whole record, the critic's Ollama digest included | each selected corpus with a line in `filtered.jsonl` or `rejected.jsonl` |

- **Only settings are compared, not inputs:** new PDFs, an edited `titles.csv` or a Docling upgrade pass. A new setting under those sections is guarded by default.
- **Output without a record,** or with one that can't be read, is refused once: "nothing recorded how its output was built". If this config built it, one `--accept-config` is enough, and the stage writes the record.
- **`filter-qa` needs Ollama for this check,** when a corpus has a record to compare. If it can't be reached, or `filtered.provenance.json` can't be read, the stage stops before it writes anything, also with `--accept-config`. Fix the file or remove it; without it, each corpus is refused once as above.
- **Called from Python, a stage is unguarded:** the guard is the CLI's (`cli.Stage.data_guard`).

How the records are written and compared is in the docstring of `core/data_record.py` and in each stage's `data_changes`.

## Configs for other experiments

A config can start with `extends: <file>` (relative to its own folder) and hold only what differs. `load_config` reads the base first and puts the file on top:
- mappings merge key by key, at any depth;
- a list or a value replaces the base's;
- `null` removes the key, so the field's default applies (`title_overrides: null`), or leaves an entry out (`reports: null` under `paths.corpora`).

A base can extend another one. `runs/<run_id>/config.yaml` holds the merged result. The UI's [Setup screen](ui.md#the-setup-screen) writes such files, extending `default.yaml`, from a form.

**What two configs share:**

| What | Where | Shared by |
|---|---|---|
| Parsed docs, chunks, the question set (`data/qa/`) | `paths.data_dir` | every config with that data dir, so `parse`, `chunk`, `embed` and `filter-qa` refuse to replace them under other settings |
| Chunk, query and de-duplication vectors | `embedding.cache_dir`; when unset, `<data_dir>/embeddings` | the same |
| Weaviate collections | `weaviate.collection_template`: `{namespace}` is empty for `data/`, and the data dir's name elsewhere (`data/size512` gives `Size512_papers_sentence_overlap_v2`), or `weaviate.namespace` | the same |
| Answer and judge caches | `paths.llm_cache_dir` (`data/llm_cache/`) | every config: a call is keyed by everything that decides it, so a hit is always the same call |
| Retrieval files, answers, Ragas table, reports | `runs/<run_id>/` | one run |
| Prompts | `prompts.*` | every config pointing at the file; the records hold its text's hash, not its path. So two files with the same bytes count as the same prompt |

One exception to the refusals: `retrieve` makes cached query vectors anew, without asking, when the query settings or the questions differ from those they were made with. The UI [locks it](ui.md#the-finished-study-is-read-only) where that would replace the finished study's.

A data dir other than `data/` without `{namespace}` in the template is refused when the config loads: its `index --recreate` would replace the collections of `data/`. `weaviate.namespace: ""` shares them on purpose.

**Prompts on another subject.** The Setup screen's [three subject fields](ui.md#the-subject) fill `prompts/templates/*.md` into `prompts/<experiment>/`; by hand it is the same as any prompt change: copy a file and point `prompts.*` at it. A template is the shipped prompt with these changes only: its own note above the first section, markers where the shipped one names the subject, and examples that aren't agricultural. `tests/test_ui_subject.py` holds every section line to the shipped one or to its list of reworded lines. A changed template gives other bytes for the same subject, so earlier experiments' questions aren't copied into new ones, and their files are shown as from older templates.

**Adding a marker:**
1. Give the field its marker in `subject.MARKERS` and the value the shipped prompts stand for in `subject.SHIPPED`.
2. Write `{{marker}}` into the templates, in sections sent as is only (`system`, `system_passage`, `system_question`), never in a `string.Template` section, where a `$` in a value would break the stage.
3. Add its label and the sentence for an empty field (`setup.SUBJECT_LABELS`, `SUBJECT_MISSING`), and its help on the form (`setup_page.SUBJECT_HELP`).

A file's header names every marker, and reading it back needs all of them: files saved before the new marker then have no known subject (empty fields keep them).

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
  Copy in what doesn't change: `cp -a data/parsed data/size512/` skips Docling, and `cp -a data/qa data/size512/` keeps the same questions. The vectors and collections are its own. A copy carries the records of its source, and the finished study's folders have none, so `parse` or `filter-qa` run on a copy of them asks once for `--accept-config`; `chunk` and `embed` start from nothing in the new folder. The UI does this copy itself when it makes an experiment with a data folder of its own, document by document and collection by collection: only what its file or record says the new config would make, and not while `parse`, `gen-qa`, `filter-qa` or `remove-corpus` runs ([what a new data folder takes over](ui.md#what-a-new-data-folder-takes-over)).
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
With more than 150 PDFs, also raise `qa.docs_per_corpus`, or `gen-qa` uses a seeded sample of them. Run every stage with `--config` on it. It gets its own question set (its own generator, critic and thresholds if wanted), its own labelling sample and its own report. It shares the Weaviate server (under its own collection names), Ollama, the GPU and the LLM caches.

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

- **Installed with uv:** the pipeline's libraries, `chunkeval` itself in editable mode, and pytest in the `dev` group. **Streamlit** is in a group of its own, `ui`, which `dev` includes, so `uv sync` installs it and the offline tests run the UI's tests instead of skipping them.
- **On a `.venv` with packages that aren't in the lockfile** (the desktop's still has CUDA 12 libraries from the torch upgrade), use `uv sync --inexact`: a plain `uv sync` would uninstall them.
- **ragas** stays at 0.2.15. Upgrading changes its API, so read the migration notes first. `eval` uses its prompts, parsers and scoring code directly, and caches every judge call under the Ragas version, so an upgrade asks and pays for every call again; `tests/test_ragas_eval.py` checks that the stage still matches Ragas' own metrics. Ragas 0.2.x sends usage data to its developers unless `RAGAS_DO_NOT_TRACK` is set: `ragas_eval.py` sets it before importing ragas.
- **Ollama** serves the local LLMs. It's a system service (or [a container](setup.md#moving-ollama-to-docker-optional)), not a Python package; the code reaches it with the `openai` client.
