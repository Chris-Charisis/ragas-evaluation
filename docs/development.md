# Development

## Package layout

Module paths in these docs are relative to `src/chunkeval/`. The folders follow the pipeline order:

```
src/chunkeval/
├── cli.py              entry point, one subcommand per stage, and `status` and `ui` (`uv run chunkeval …`)
├── status.py           `chunkeval status`: which stages are missing, partial, up to date, stale or unknown; reads only
├── ui/                 `chunkeval ui`: the local web UI ([docs/ui.md](ui.md), [inside](ui-internals.md)); needs the `ui` dependency group
│   ├── app.py          the Streamlit entry: page config, `st.navigation` and the sidebar's system panel
│   ├── setup.py        the Setup screen's fields, what they make of a config, the data folder rule and the save; never imports streamlit
│   ├── subject.py      an experiment's subject: its prompt files made from prompts/templates/, its query prompt, and the subject read back; never imports streamlit
│   ├── reuse.py        what a new data folder takes over from the experiment it is made from, its preview, and the all-or-nothing save; never imports streamlit
│   ├── saving.py       a save of both screens in a thread of its own: the buttons off meanwhile, its sidebar lines and outcome
│   ├── setup_page.py   the Setup screen: draws only
│   ├── run_page.py     the Run screen: draws only
│   ├── questions.py    what the Questions screen reads of the kept and rejected questions and works out; only reads, never imports streamlit
│   ├── labelling.py    hand labelling on the Questions screen: the sample matched with the question files, the labels read and saved (runs/<run_id>/qa_labels.csv), the agreement, the Run screen's warning before `eval`; never imports streamlit
│   ├── questions_page.py the Questions screen: draws only
│   ├── results.py      what the Results screen reads from the newest report and works out; only reads, never imports streamlit
│   ├── results_page.py the Results screen: draws only
│   ├── selector.py     the experiment selector of the screens
│   ├── system.py       the system check (Weaviate and its start, Ollama, GPU, keys): read-only, never imports streamlit, weaviate, torch or ragas
│   ├── system_panel.py the system check in the sidebar: draws only
│   └── runner.py       launching and stopping stages, what is running, the launch records, the locked stages, new experiments, when a paid `eval` may start; never imports streamlit or ragas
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

Two stages at once would compete for the one GPU and write to the same files, so `cli.main` takes a file lock (`core/lock.py`) and holds it until everything it does for the stage is over, the unloading of the Ollama models included: the GPU is free only after that.
- **One lock for the runs folder:** `<runs_dir>/.lock`, so it covers every `run_id` under it. Every command takes it, also `report`, `export-ragas`, `remove-corpus` and `eval --dry-run`: each reads or writes files another stage may be changing. There is no option to skip it. **The one exception is [`chunkeval status`](#status)**: it is no stage, it writes nothing, and it is most needed while a stage runs, so it only looks at the lock (`lock.probe`) to say who holds it.
- **It doesn't wait for a stage to end.** A second stage exits at once with code 1, no traceback, and names the stage that runs, its `run_id`, its start time and its process number. Wait for that stage to end, or stop it with Ctrl+C in its own terminal. The one pause: when the lock is taken, `stage_lock` tries once more after 0.05 s before it refuses, whatever the file holds. A reader's `lock.probe` holds the lock for an instant, and the file can't tell that from a stage: after a kill it still holds the dead stage's details, and a stage that has just taken the lock hasn't written its own yet. A real refusal therefore takes 0.05 s longer.
- **A refused stage writes nothing:** no run folder, no log file, no progress file (the running stage's stays as it is), no change to the run's `config.yaml` or `config_history/`, also with `--accept-config`. The refusal goes to the console only. The lock comes after the config, the secrets and the options are checked, and before anything is written.
- **The OS releases it** (`fcntl.flock`) when the process ends, on a kill too, so there's never a stale lock to delete. Success, failure, Ctrl+C and the config guard's refusal all release it.
- **The file is for the message only.** While a stage runs it holds one JSON object, `{"stage", "run_id", "pid", "started"}`, and it is emptied before the lock is released. It is never deleted: a locked file that is deleted lets two processes each lock a different file of the same name. The lock alone decides: what a killed stage left behind is overwritten, and a file that is empty, half written or not that object while the lock is held gives the same refusal, only without the name.
- **Reading who holds it:** `lock.probe(cfg)` returns `(held, details)`: `(False, None)` when nobody holds it (also without a lock file, which it never creates), `(True, details)` for a stage that wrote its details, `(True, None)` for a held lock whose details can't be read. It opens the file read-only and takes a shared lock for an instant. [`progress.read`](#progress) uses it.

### Progress

A stage reports how far it is, so the UI and `chunkeval status` can show it and the time left, and so the command line isn't silent for hours (`answer` once logged nothing for 2h36m). `core/progress.py` does it with two calls, in the stage's own thread:
```python
from chunkeval.core import progress

progress.step("answers", len(todo))     # a new step: what is counted (a short plural noun), and how many
for item in todo:
    ...
    progress.advance()                  # one more; advance(n) for n
    progress.advance(skipped=True)      # one that needed no work: cached, up to date, nothing left to ask
```
Both do nothing when no stage is tracked, so a stage function called directly (a test, a notebook) is unchanged, and no stage's `run` takes a parameter for it. Only `cli.run_stage` tracks a stage (`progress.track`), from right after the log file opens, for every command.

**The file** `runs/<run_id>/stages/<stage>.json`, one JSON object, written atomically, replaced by each new invocation of the stage:
- `stage`, `run_id`, `pid`;
- `status`: `running`, `done`, `failed` (an exception, or `CheckFailed`; `error` is `"<ExceptionType>: <message>"` and the traceback stays in the log), `stopped` (Ctrl+C, also during the guard check) or `refused` (a guard objected and there was no `--accept-config`; `error` is the refusal text);
- `started`, `updated`, `ended`: local time to the second, like the lock's `started`; `ended` is null while running;
- `log`: the absolute path of this invocation's log file;
- `step`, `done`, `skipped`, `total`, `step_started`: the current step (`null`, 0, 0, 0, `null` before the first one). A count past its total raises the total, since a total can be an estimate. **`skipped` is how many of the `done` units needed no work** (a PDF already parsed, a document with nothing left to ask, a collection already up to date). They count in `done`, so the bar is true, but a resumed stage gets through them in almost no time, so they must stay out of the rate. **A reader that estimates the time left uses** `(now - step_started) / (done - skipped) * (total - done)`, and says it isn't known yet while `done == skipped`. Without it a resumed `gen-qa` with 100 of 150 documents done would announce 2 minutes where about 96 remain;
- `error`: null, or the text above.

**How often:** the start, a new step (which replaces the counts of the one before) and the end are written at once. A count reaches the file within a second (`progress.WRITE_EVERY`), and the file is written at most once in that time: `advance` writes when the last write is that old, and otherwise a small daemon thread of the tracker writes the held-back count when the second is up, also when no further `advance` comes (a stage that goes on to eval's cosines or filter-qa's de-duplication after its last unit, or a resumed one that advances 100 finished documents in a third of a second). The stage never waits for it: the thread only counts down, and the stage at most waits for a write in progress, a few hundred bytes. The thread is woken and joined when the stage ends, however it ends. About every 5 minutes (`progress.LOG_EVERY`) `advance` also logs `answer: answers 1234/5000 (25%), 12m34s in this step, ~37m42s left`, with the same time left as above, or `time left not known yet` until a unit with work is done. A file that can't be written, because the disk is full or the `stages/` folder can't be made, is one warning in the log, and the stage goes on.

**Reading it:** `progress.read(cfg, stage)` returns the record, or `None` when there is none. It only reads, and it doesn't believe `running` on its own: a killed stage can't write that it died, so a `running` record counts only while the lock is held and its details name the record's pid (a held lock with unreadable details counts as held). Otherwise it returns the record as `stopped`, with the error "the process ended without recording why (killed, out of memory, or the machine stopped)". That also covers a `running` file left behind while another stage holds the lock now. A stage that ends normally between the read of its file and the test of the lock has written its end first, so when the lock isn't the record's, `read` reads the file once more and judges what it finds now (a stage that ended is `done`, not `stopped`).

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
2. Call `progress.advance()` once per unit, in the stage's own thread, after the unit's work, on every path through the loop (a `continue` that skips the unit still counts it, when the total includes it). A unit that needed no work (it was cached or up to date) is `progress.advance(skipped=True)`: it counts as done, but stays out of the time left. A unit that failed was work.
3. For LLM requests, don't call it yourself: pass `progress=True` to `ChatLLM.chat_many`, which counts each finished request (failed ones too) after `on_result`. The default is `False`, so a batch that is only a part of a step (`gen-qa` asks one per document) doesn't count.
4. Don't split or re-batch a call to get finer progress when its batch composition can change the result: the embeddings of the finished study must stay identical.

### Status

`uv run chunkeval status [--config configs/default.yaml] [--json] [-v]` says, for each stage, whether its output is **missing, partial, up to date, stale or unknown**, judged against the files on disk now (`status.py`; the JSON is what the UI's Run screen reads). It checks every stage from `parse` to `report`, and lists them in pipeline order (`status.CHECKS`).

**What it never does:** it is no `cli.Stage` (not in `cli.STAGES`), so none of [what the CLI does around every stage](#the-cli) happens for it. It creates and writes nothing, anywhere: no lock file, run folder, log file, progress file, `config.yaml`, data record or cache. It doesn't take the lock ([why](#one-stage-at-a-time)), so it works while a stage runs, and it reads files that stage may be changing. It doesn't check secrets: a missing key only makes the check that needs it `unknown`. Logging goes to stderr; with `--json`, stdout holds one JSON object and nothing else. The exit code is 0 whatever the states, and a config that can't be loaded fails as it does for a stage. It checks every corpus of the config (no `--corpus`).

**A stage's state comes from its items** (documents, files, collections):

| State | When |
|---|---|
| `up_to_date` | every item is |
| `stale` | any item is: it was made from other inputs or settings than the ones on disk now |
| `unknown` | none is stale, and any item can't be judged: Weaviate is down, nothing recorded how it was made, or the check itself failed |
| `missing` | nothing is there |
| `partial` | the rest: a mix of up to date and missing, or a collection built with `--limit` |

Each stage is judged against its inputs as they are, not as they would be after an upstream stage re-runs: a stale `parse` doesn't make `chunk` stale. A check that raises makes only its stage `unknown`, with `"<ExceptionType>: <message>"` as the detail (the traceback is in the log with `-v`), and the others are still checked.

**What each check compares:**

| Stage | Items | Up to date when | Stale when |
|---|---|---|---|
| `parse` | each PDF of each corpus | `parsing._is_up_to_date` holds for its JSON | the PDF or a setting that decides the document changed; a JSON whose PDF is gone (`parse` deletes it). A corpus folder that is missing or has no PDFs is missing. The PDFs that failed in the last parse (`_failures.jsonl`) are a detail only |
| `audit` | `runs/<run_id>/audit.json` | nothing it read is newer | a parsed document or `_failures.jsonl` is newer than it, it doesn't cover every configured corpus, or a document it covers is no longer parsed (file times only show what is new). It records nothing of what it read, so file times decide |
| `chunk` | each chunk file of each corpus | the record next to the files (`_settings.yaml`) matches `chunking`, and the documents are the parsed ones | a `chunking` setting differs (named), a parsed document is newer than the oldest chunk file, the documents in the chunk files aren't the parsed ones, or **the last `chunk` run didn't finish**: a finished run writes `_size_stats.json` after every variant, so a chunk file newer than it (or no such file) is the work of a stopped run, and a chunk file older than the record was made under the previous settings (`chunk` writes the record before its first variant and leaves an unchanged one alone). Only strictly newer or older counts, so files that share a time are fine. `unknown` when no record says how they were made (the finished study's chunks predate it) or it can't be read |
| `embed` | each (embedder, corpus, variant) | `embedding.is_cached` holds | other settings than the embedder's (named), or the chunk file changed since, or its `.json` can't be read. Missing when the `.npy`, its `.json` or the chunk file is absent |
| `index` | each (corpus, method, overlap) collection | its stored provenance equals `indexing.provenance` of the chunk file | the provenance differs (the keys that differ are named), none is stored, the chunk file is gone, or the collection has another number of objects than the provenance's `n` (an interrupted `index`: it writes the provenance when it creates the collection, before it inserts, and a re-run refuses until `--recreate`). Built with `--limit N` is `partial`. No vectors are loaded and `verify_collection` isn't called: the provenance and one count query |
| `gen-qa` | each document `generation.select_docs` picks, per corpus | `raw.provenance.json` holds the document's text hash, and its corpus's settings equal `generation.provenance` now | its corpus has Q-A records (`raw.jsonl`, `gen_dropped.jsonl`) without the provenance file or without settings recorded for it, its recorded settings differ (the changed lines are named, with the `--recreate` command that starts over), a document was re-parsed since (its text hash differs) or its parsed file is gone. A recorded document the selection no longer picks (`qa.docs_per_corpus` lowered) counts as one more item when it changed or is gone, since `filter-qa` refuses it. A selected document with no hash is not asked yet: `missing`, or `partial` next to done ones. A corpus with no parsed document and no record is `missing` |
| `filter-qa` | each corpus | it has lines in `filtered.jsonl` or `rejected.jsonl`, its recorded settings (`filtered.provenance.json`) equal `filtering.filter_settings` now, and its pairs in `raw.jsonl` are the ones filtered | the recorded settings differ (named), the record can't be read, or `raw.jsonl` has pairs that weren't filtered or lacks filtered ones (`gen-qa` ran since, as `carry_over` warns; `filtering.unfiltered_pairs`), **or a pair of the same id holds something else** (`gen-qa --recreate` with another prompt or model gives the same ids, since a unit's id comes from its document, and `filtered.jsonl` would keep the old questions; every field of the pair is compared but `meta["filter"]`, which `filter-qa` adds, and the first ones named). No settings recorded for the corpus (the finished study predates the record) is `unknown`, and stale wins over unknown, as for `chunk`. A corpus with no line is `missing`. The summary also counts the questions kept. The three files are read and hashed pair by pair (0.16 s for the finished study's 7420 lines, whose `raw.jsonl` equals what was filtered) |
| `retrieve` | each retrieval file (retriever, corpus, variant: the config's embedders and the two baselines), and the metrics table | its stored provenance equals `retrieval.file_provenance` for the chunk file and the questions now, and the table is not older than the files | the provenance differs (the keys that differ are named: chunk file, questions, `k_max`, query prompt, mode), can't be read, or the chunk file is gone. The table is stale when it is strictly older than a retrieval or provenance file (`retrieve` writes the table last, so the last run didn't finish) or has no retrieval file behind it, and missing when absent (parquet or its .csv). Weaviate and the embedders aren't touched. No question set (`filtered.jsonl`) is `missing`: nothing to retrieve |
| `answer` | each answer file (corpus with questions, setup: the variants and the gold passage) | `ragas_eval.answer_file_problem` finds none (the rule `eval` applies, written once), and the generator's Ollama digest is the recorded one | other questions, retrieval, `top_k`, document titles or answer prompt, another generator (its differing settings are named), or another digest. Missing without the file or its provenance |
| `eval` | each corpus's rows in `ragas/per_question.parquet` (or .csv) | the rows are the current Ragas sample, `details.jsonl` has a line for each with the question, reference, response and chunk ids now, and the judge probe agrees | the answer files are stale (`load_corpus_answers` refuses them), the rows aren't the sample (another `ragas.sample_per_corpus`), `details.jsonl` is absent, unreadable or differs, or the probe finds other judge settings or a call the cache lacks. A table `eval --pilot N` wrote (`ragas_summary.json` records `pilot`) whose rows are the sample of N questions is `partial`: the pilot applies only to the corpora given to `--corpus`, so another corpus must hold the full sample. A table of a smaller `ragas.sample_per_corpus` that no pilot made is `stale`, as `chunkeval report` refuses it; so is a `ragas_summary.json` that can't be read (a missing one records no pilot). No table, or no rows of the corpus: `missing`. Only the key columns of the table are read |
| `report` | `runs/<run_id>/reports/latest` | `latest/report.md` (the last file `report` writes) is not older than any input | the report is missing a file it needs (the retrieval table, `filtered.jsonl`, the primary embedder's retrieval files and the chunk files, `details.jsonl` once the Ragas table exists), or an input is strictly newer (named, at most 5). The optional inputs (the provenance files, the summaries, the Ragas table and cost, `_size_stats.json`) count only when they are there. The parsed documents and the other stages' own outputs are not inputs: each stage has its own line. A dangling `latest` or only a `.tmp` folder is `missing` |

`index` needs Weaviate: without the key, or when the connection fails, it is `unknown`. The weaviate client's own timeouts apply, unchanged: a stopped server refuses the connection at once (0.02 s measured), one that can't be reached waits for the 5 s connect timeout, and one that accepts the connection but never answers for the 30 s read timeout of a GET.

**Ollama.** What `gen-qa`, `filter-qa`, `answer` and an Ollama judge record includes the pulled model's digest (`ollama_model_digest`), so the checks ask Ollama for it, and only then:
- for a role whose provider is `ollama` (a role on OpenAI records no digest, and Ollama is never asked);
- once per model in one `status` call (`status._Session`, which `collect` makes and drops, so nothing is remembered between calls), and for no model again once the server failed to answer;
- only while nothing else in the record differs: a `gen-qa` or `filter-qa` corpus whose recorded settings differ, or an `answer` file that `answer_file_problem` finds out of date, is `stale` without asking (the differences are named), so an unreachable host costs no timeout for it. This is decided item by item and covers the settings only: `gen-qa` still asks for a corpus whose settings match but whose documents were re-parsed or are gone, and `filter-qa` for one whose settings match but whose `raw.jsonl` pairs differ.

When the digest can't be had (no `OLLAMA_BASE_URL`, the server unreachable, the model not pulled), that digest is left out of the comparison on both sides. If everything else agrees, the item is `unknown` and the detail says why (`Ollama not reachable at <url> (ConnectionError)`, or the not-pulled message); if something else differs it is `stale` as above. A known digest that differs is `stale` (the model was pulled again). The model on the server is not otherwise changed or loaded.

**The eval probe.** `eval` would pay to judge a row whose calls aren't cached, and judging every row of the finished study takes 12 s even from the cache, so the check never judges every row, and never builds a `Judge` or a client (no network): it makes the line of `details.jsonl` again for the **first row of each setup**, per corpus, from the judge cache alone (`CachedJudge`, with `ragas_eval.judge_settings`, which are part of every call's key, so one row per setup shows a changed judge setting or digest), and compares it with the stored line. The cache is read once for all corpora. **Limit:** a call missing from the cache for a row the probe doesn't look at is not seen; `chunkeval eval --dry-run` names every call it would pay for, and a table left by an `eval` that paid and crashed before writing doesn't show either.

**The `gen-qa` limit.** A run stopped in the middle of a document, or units lost to API errors, show nothing: the text hash of a document is recorded when it starts, and how many units a document should give needs the tokenizer. The stage's last-run line shows the stop.

**The JSON:**
```
{"run_id", "config", "data_dir",           # paths as `config.shown_path` gives them
 "checked": "2026-12-14T10:00:00",         # local time, to the second
 "running": {"stage", "run_id", "pid", "started"} | {} | null,    # who holds the lock now, under any run_id; {}: held, details unreadable
 "config_changes": ["key: old -> new", …] | null,                 # `config.check_config`; null when the run has no config.yaml
 "warnings": ["can't read the lock: …", …],                       # [] normally; one line for each run-level read that failed
 "stages": [{"stage", "state", "summary", "details", "last_run"}, …]}
```
`summary` counts the items that are up to date (`"4 of 300 documents"`). `details` has one line per corpus and kind of problem, naming at most 5 items and "…" for the rest; it is empty when the stage is up to date. `last_run` is `progress.read(cfg, stage)`: the stage's last invocation, a dead "running" one as `stopped` ([progress](#progress)), or null. **`warnings`** is what tells a read that failed from "nothing there": `running` and `config_changes` are also null when the lock is free or the run has no `config.yaml`, so when `lock.probe` or `config.check_config` can't read their file, the field stays null and a line says what couldn't be read and why. The same for a stage's `last_run`, which `progress.read` also gives as null for a progress file that is there and can't be read (cut off, not a JSON object, no permission; it never raises for its own file), so when it gives null status looks at the file itself; the line names the stage, and a stage that never ran gets none. `progress.read` raises only when it needs the lock for a "running" record and the lock file can't be opened, which is a warning too. The text output has the same, one line per stage with its details and its last run indented under it:
```
run smoke, config configs/smoke.yaml, data data/smoke, checked 2026-12-14 18:29
parse  partial     4 of 300 documents
    papers: 148 of 150 PDFs not parsed: paper_100.pdf, paper_101.pdf, paper_102.pdf, paper_103.pdf, paper_104.pdf, …
    last run: done 2026-12-14 10:02, took 1m04s
```
A running stage shows its step and the time left, as [progress](#progress) defines it, and each warning is a `warning:` line under the run line. A record of the wrong types never crashes the text.

**Adding a check:** write `check_<stage>(cfg, secrets) -> status.Check` and add it to `status.CHECKS`, in pipeline order (`tests/test_status.py` checks the order against `cli.STAGES`). Import a heavy stage module (one that imports weaviate or ragas) inside the check, so a check that isn't reached doesn't pay for it. A check applies the stage's own rule, not a copy of it: where the rule sat inside a function that also does work, the rule became a function of the stage's module that the stage calls too (`ragas_eval.answer_file_problem` and `answer_inputs`, `filtering.unfiltered_pairs`, and the `ask` argument of `filtering.critic_settings` and `ragas_eval.judge_settings`), with no change to what the stage writes or says.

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
- **Installed with uv:** all the pipeline libraries, plus pytest in the dev group, plus `chunkeval` itself in editable mode. **Streamlit** is in its own group, `ui` (`uv run --group ui chunkeval ui`), which the `dev` group includes, so `uv sync` installs it and the offline tests run the UI's tests instead of skipping them. Adding it (2026-12-19) added 9 packages to `uv.lock` and changed none of the installed ones.
  - **On a fresh clone,** run `uv sync`.
  - **On the existing `.venv`,** use `uv sync --inexact`. It also holds packages that aren't in the lockfile (CUDA 12 libraries left over from the torch upgrade), and a plain `uv sync` would uninstall them.
- **ragas** is still 0.2.15. Upgrading changes its API, so read the migration notes first. `eval` uses its prompts, parsers and scoring code directly, and caches every judge call under the Ragas version, so an upgrade re-asks (and re-pays) every call; `tests/test_ragas_eval.py` checks the stage still matches Ragas' own metrics. Ragas 0.2.x sends usage data to its developers unless `RAGAS_DO_NOT_TRACK` is set: `ragas_eval.py` sets it before importing ragas.
- **Ollama** serves the local LLMs. It's a system service, not a Python package; the code reaches it with the `openai` client.
