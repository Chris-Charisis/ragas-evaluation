# Plan: a local UI for the pipeline

**Status:** agreed on 2026-12-10. Every item is built; what is still to check is [at the end](#still-to-do). Built: 1.1, 1.2, 1.3, 1.4, 1.5, 2.1 (the Run screen, [ui.md](ui.md)), 2.2 (the paid evaluation, [ui.md](ui.md#evaluating-eval)), 2.3 (the system check, [ui.md](ui.md#system-check)), 2.4 (the Results screen, [ui.md](ui.md#the-results-screen)), 3.1 (the Setup screen, [ui.md](ui.md#the-setup-screen)), 3.2 (a data folder of its own, with what is still valid copied into it, [ui.md](ui.md#what-a-new-data-folder-takes-over)), 3.3 (the subject, [ui.md](ui.md#the-subject)), 4.1 (browsing the questions, [ui.md](ui.md#the-questions-screen)), 4.2 (hand labelling, [ui.md](ui.md#labelling-the-sample)), 4.3 (the warning before Evaluate for a new subject, [ui.md](ui.md#evaluating-eval)).

Running the pipeline today means knowing 11 commands, their order, the YAML config, and the folder each result lands in. The UI is a web page on this computer for setting up an experiment, running its stages and reading its results.

**It extends this project; no rewrite is needed.** The stages share one registry and one call signature (`cli.STAGES`), Pydantic validates the settings, and everything is saved to disk and can be resumed. A new project would only make sense for a hosted tool with many users.

## Decisions

Decided by the user:
- **Layout:** a pipeline dashboard as the opening screen, with four screens: Setup, Run, Questions and Results.
- **Users:** one person, on this computer. No login and no job queue.
- **Documents:** any subject, not only agriculture.

Chosen during the analysis:
- **Streamlit** as the library. In a dry run (2026-12-10) it added 9 packages and changed none of the installed ones; NiceGUI would change 6.
- **Each stage runs as its own `chunkeval <stage>` process,** and the UI reads the files it writes. A stage keeps running when the browser closes, its GPU memory is freed when it ends, and Stop works like Ctrl+C.
- **English documents only.** Sentence splitting, the audit's word lists and the ROUGE score assume English.

**Hard constraint: the finished study, `full_data-v1.0`, must stay valid.** The shipped `prompts/*.md`, the provenance formats and the cache keys must not change. Otherwise about 7 hours of local work and the paid judge calls ($8.77) become stale.

## How it looks

**Run** (progress numbers made up):

```
┌───────────────┬────────────────────────────────────────────────────────────┐
│ chunkeval     │  Experiment: [ size512-v1.0 ▾ ]        [ + New experiment ]│
│               │                                                            │
│   Setup       │  ✓ Parse       300 documents                               │
│ ▸ Run         │  ✓ Audit       2 documents to check                        │
│   Questions   │  ✓ Chunk       12 chunk sets                               │
│   Results     │  ✓ Embed       2 models                                    │
│               │  ✓ Index       12 collections                              │
│               │  ✓ Questions   3,710 written, 1,756 kept                   │
│ System        │  ✓ Retrieve    done                                        │
│ ✓ Weaviate    │  ● Answer      ██████████░░░░░░ 62%  ~59 min left  [ Stop ]│
│ ✓ Ollama      │  ○ Evaluate    paid, about $9.14      [ Review cost & run ]│
│ ✓ GPU         │  ○ Report      waiting for Evaluate                        │
│ ✓ OpenAI key  │                                                            │
│               │  ▸ Show log                                                │
└───────────────┴────────────────────────────────────────────────────────────┘
```

**Results** (`full_data-v1.0`, papers):

```
┌───────────────┬────────────────────────────────────────────────────────────┐
│ chunkeval     │  Experiment: [ full_data-v1.0 ▾ ]     [ Papers ]  Reports  │
│               │                                                            │
│   Setup       │  Metric: [ Span recall, top 5 ▾ ]            852 questions │
│   Run         │                                                            │
│   Questions   │  Difference from fixed-size, no overlap                    │
│ ▸ Results     │  Section               ████████████  +0.060  higher        │
│               │  Section, overlap      ████████████  +0.059  higher        │
│               │  Sentence, overlap     ████████      +0.042  higher        │
│ System        │  Fixed-size, overlap   ███████       +0.035  higher        │
│ ✓ Weaviate    │  Sentence              █████         +0.024  higher        │
│ ✓ Ollama      │                                                            │
│ ✓ GPU         │  [ See the questions ]  [ Full report ]  [ Download CSV ]  │
│ ✓ OpenAI key  │                                                            │
└───────────────┴────────────────────────────────────────────────────────────┘
```

## What the pipeline lacks today

| Gap | Why it matters in a UI |
|---|---|
| **Experiments can overwrite each other.** The config guard protects a `run_id`, but chunks and questions live in the shared `data/`. | A new run with another chunk size would replace the finished study's chunks with no warning. Found by reading the code, not tested. |
| **Long stages show no progress.** In the full run, `answer` logged nothing for 2h36m, and the critic in `filter-qa` was silent for up to 46 minutes. | The UI would look frozen. |
| **Nothing says what is up to date.** Each stage checks this only as it runs. | The UI can't show which stages are done, missing or stale. |
| **Two stages can run at once.** | They would compete for the GPU and write to the same files. |
| **No overall system check.** | Nobody sees that Weaviate is stopped until a stage fails. |
| **The judge's cost estimate is only in the log.** | The UI can't show it before asking for confirmation. |

## Phase 1: make the pipeline safe to drive

No UI yet. It improves the command line too, and everything else depends on it.

1. **One stage at a time.** `cli.main` takes a file lock (`runs/.lock`, with `fcntl.flock`, which the OS releases if the process dies). A second stage is refused and told which one is running.
2. **Protect finished experiments.** `parse`, `chunk`, `embed` and `filter-qa` overwrite the shared data folder unchecked; `index` and `gen-qa` already refuse until `--recreate`.
   - Record in the data folder the settings that built each stage's output, and refuse when they differ, unless `--accept-config`. Reuse `config.run_config_changes`, and `filtered.provenance.json` for `filter-qa`.
   - Outputs without a record, which is today's `data/`, are refused the same way, once.
3. **Progress.** A new `core/progress.py` writes each stage's done/total to `runs/<run_id>/stages/<stage>.json`, at most once a second, with its status, times, log path and error. Every few minutes it also writes a log line.
   - Where to report from: the loops of `parse`, `gen-qa`, `embed`, `index` and `retrieve`; `ChatLLM.chat_many`, for the critic and `answer`; `Judge._call` in [ragas_eval.py](../src/chunkeval/evaluation/ragas_eval.py).
   - A file that says "running" while nobody holds the lock means the stage crashed.
4. **`chunkeval status`,** with `--json`: for each stage, missing, partial, up to date, stale or unknown. This is the largest piece.
   - It only reads, using checks that exist: `parsing._is_up_to_date`, `embedding.is_cached`, `indexing.provenance`, `retrieval.file_provenance` and `ragas_eval.load_corpus_answers`.
   - `chunk` records nothing today, so it relies on the record from item 2.
   - "Unknown" covers a service that is down, such as `index` without Weaviate.
5. **The cost as data.** `eval --dry-run` also saves its estimate to a file. Its help text and messages say it writes nothing, so they change too.

## Phase 2: the Run and Results screens

A new package, `src/chunkeval/ui/`, with its own dependency group, `ui`. Started with `uv run --group ui chunkeval ui`, reachable from this computer only (127.0.0.1), with Streamlit's telemetry off.

1. **Run:** every stage with its status, progress, time left and log, and buttons to run or stop it. When the config guard refuses, it shows the changed settings and two choices: start a new experiment, or accept the change.
  - Start each stage in a session of its own, so closing the UI doesn't stop it. Stop sends SIGINT, which already unloads the model and keeps what was finished.
  - **Stop and the GPU** (found in the review of 1.1, traced in the code, not reproduced): after SIGINT, `ChatLLM.chat_many` doesn't wait for the Ollama requests already sent, and the unload waits 60 s, then only warns. So the lock can be free while a request still uses the GPU. Decide whether the UI waits for the process to exit, not only for the lock, before it lets another stage start.
  - **A dry run ends as `done`:** `eval --dry-run` writes its progress file like a real run, so the screen must not show `eval` as finished after an estimate.
  - **`unknown` comes with its reason:** show the detail `chunkeval status` gives next to the state. On `full_data-v1.0`, `chunk` and `filter-qa` stay `unknown`: their outputs predate the records that say how they were made.
2. **Evaluate:** unlocked only after an estimate, and confirmed with the dollar amount on screen. `ragas.max_cost_usd` stays the hard cap.
  - The estimate is `runs/<run_id>/ragas/estimate.json` (1.5). It doesn't say whether it is still current, so run a fresh `eval --dry-run` just before asking for confirmation.
  - 0 calls to ask means the table is complete. That is the full check `chunkeval status` doesn't make: it probes one row per setup.
3. **System check:** Weaviate, with a start button; Ollama and its models; GPU memory; which keys are set, never their values.
4. **Results:** reads `reports/latest/tables/*.csv` as they are and recomputes nothing. Differences with their intervals per corpus and metric, the failure funnel, the full report and CSV downloads, under the report's names (fixed-size, section).

**The finished study, `full_data-v1.0`.** Every stage run on it is refused once, `eval --dry-run` included. The run's guard objects to two settings that changed form but not effect ([the guard](development.md#the-guard-on-a-runs-config)), and for `parse`, `chunk`, `embed` and `filter-qa` the data folder's guard objects too, since nothing recorded how their outputs were made. `--accept-config` clears both, but it replaces the run's `config.yaml` (the old one moves to `config_history/`), which changes the finished study's files. Decide in 2.1 how the UI treats that run, for example as read-only. Reading its results isn't affected.

## Phase 3: the Setup screen, for any subject

1. **Forms** for the documents, chunking, models, questions, retrieval and judge budget. They save a small `configs/<name>.yaml` that starts with `extends: default.yaml`; `default.yaml` itself is never rewritten. Keep these files directly in `configs/`, because `remove-corpus` only checks the configs there.
2. **A data folder of its own when needed.** When a changed setting affects `data/`, the form sets `paths.data_dir: data/<name>`. It copies over the parsed documents and the question set when they are still valid, which saves up to about 4 hours.
3. **The subject.** The agricultural wording is in the three prompt files and in Qwen's query prompt.
  - New templates in `prompts/templates/` are filled from a few fields: what the collection is, who asks the questions, and what makes a question specific. The result is saved as the experiment's own prompt files, which the config already supports (`prompts.*`), so no stage changes.
  - The templates need their own marker syntax, such as `{{subject}}`: `prompts.load_sections` checks the `$name` placeholders, and some sections are sent as they are.

## Phase 4: the Questions screen

1. **Browse** the kept and rejected questions, with the evidence highlighted in its passage and the reason for each rejection. Reuses `load_pairs` and `load_doc`.
2. **Hand labelling** of the 50-pair sample that `filter-qa` already writes (`filter_qa_labelling.csv`, not labelled yet for `full_data-v1.0`), then how often the critic agrees with the labels.
3. **For a new subject,** Run warns before Evaluate until its sample is labelled. The critic's threshold was only tried on agricultural documents.

## Left out

- Other languages.
- Several users, or hosting.
- Models on our own servers ([future work](future-work.md#models-on-our-own-servers)).
- Adding a chunking method from the UI: it needs code ([configs for other experiments](development.md#configs-for-other-experiments)).
- **`remove-corpus`,** which stays command-line only:
  - It is permanent. Regenerated questions differ from the deleted ones, so evaluating them means paying the judge again.
  - It is rarely needed. To leave a corpus out of an experiment, don't select it.
  - It refuses to run while any config with the same data folder still lists the corpus.
  - If it is ever added: show what will be deleted, and ask for the corpus name as confirmation.

## Files

| Change | Files |
|---|---|
| Modified | `cli.py`, `core/config.py`, `core/llm.py`; progress calls in `corpus/`, `qa/` and `evaluation/` |
| New | `core/progress.py`, `status.py`, `ui/`, `prompts/templates/`, tests |
| Docs | a new `docs/ui.md`; `docs/development.md`; one line in `README.md` |

## How to check it

1. **Nothing broke:** the offline tests pass after each phase.
2. **The finished study is untouched:** checksums of `data/` and `runs/full_data-v1.0/` are the same before and after, and [tests/test_finished_study.py](../tests/test_finished_study.py) shows that its answer and judge cache keys didn't change.
3. **The protection works** (offline tests): a new `run_id` with 512-token chunks on `data/` is refused; a second stage is refused while one runs; a killed stage shows as stopped, not running.
4. **End to end, free:** in the UI, run `configs/smoke.yaml` up to the cost estimate. Stop `answer` midway, run it again, and check that it continues where it stopped.
5. **The screens:** Streamlit's `AppTest`, plus a look at each one in the browser.
6. **Any subject:** a few PDFs on another subject through `filter-qa`, then read the questions it keeps.

No paid call in any of this without asking first.

## Still to do

Items 2.4 to 4.3 were built on a computer without the study's data and without the 16 GB GPU, on made-up data only. On the one that has them, in this order:

1. **The finished study is untouched:** compare it with the backup, before anything else. The commands are in step 2 of [the build-item skill](../.claude/skills/build-item/SKILL.md) and end with `unchanged`.
2. **The offline tests:** 11 of them were skipped for lack of data. Measure the time too: the ones in `CLAUDE.md` and [testing.md](testing.md) are out of date.
3. **Label the 50 questions** of `full_data-v1.0` ([how](ui.md#labelling-the-sample)), before browsing any question, since Browse shows the filter's decisions. The critic's threshold waits for these labels ([qa.md](qa.md#q-a-filtering-filter-qa)).
4. **Each screen on the real study:** Run has no buttons for it; for another experiment that shares `data/`, only the stages that would write into it are locked; Questions shows every question with its passage; Results shows its report.
5. **A copy of the real data:** on the Setup screen, make an experiment with a data folder of its own from the study. Its documents and generated questions are copied, its kept questions are not ([why](ui.md#what-a-new-data-folder-takes-over)).
6. **End to end and another subject:** checks 4 and 6 above. The prompt templates were never tried with a model.
7. **Follow [getting-started.md](getting-started.md)** once with a few PDFs on another subject, up to the report; this also does check 6 above. Then remove its "Not tested end to end yet" note.
8. **Merge `UI-dev` into `main`.** Then delete this file, the `build-item` skill and its two agents, `coder` and `reviewer` (decided 2026-12-24), and take the plan out of the comments in `src/` and out of `CLAUDE.md`. Two things move first: the backup check in step 2 of the skill, and [Left out](#left-out).
