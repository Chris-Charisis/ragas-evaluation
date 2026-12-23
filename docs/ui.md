# The UI

A web page on this computer to make experiments, run the pipeline's stages, check the questions and read the results. It is for one person on one computer: no login and no queue. **First time here? Follow [Getting started](getting-started.md).** How it works inside: [ui-internals.md](ui-internals.md).

```bash
uv run --group ui chunkeval ui [--config configs/default.yaml] [--port 8501]
```

It opens in your browser and can be reached from this computer only. `--config` is the experiment shown first. Ctrl+C in the terminal stops the page, not a stage that is running.

| Screen | For |
|---|---|
| [Setup](#the-setup-screen) | making a new experiment |
| [Run](#the-run-screen) | running and stopping the stages, and seeing what is done |
| [Questions](#the-questions-screen) | reading what was kept and rejected, and labelling a sample by hand |
| [Results](#the-results-screen) | the newest report |
| [System](#system-check), in the sidebar | whether Weaviate, Ollama, the GPU and the keys are ready |

Every screen has the same **Experiment** selector, with every `configs/*.yaml`. It keeps your choice when you change screens or reload the page.

## The Setup screen

A form for a new experiment, in place of writing its YAML by hand. It starts from the settings of the selected experiment; the finished study is a normal starting point. **It only ever makes something new,** so no config, prompt or data file is edited or overwritten, and it starts no stage.

| Group | What you choose |
|---|---|
| Documents | Which collections of PDFs to include, at least one. You can add one per save: its name, its folder, and which part of each document to keep. The documents must be in English, and a file name can occur only once across the collections. |
| Subject | What the collection is, who asks the questions and what makes a question specific ([the subject](#the-subject)) |
| Chunking | Methods, overlap, chunk sizes, and the setup everything is compared with |
| Models | The embedders; the models that write the questions, check them and answer them; the judge |
| Questions | Documents per collection, questions per document, passage sizes, question types, the critic's minimum score, the duplicate threshold |
| Retrieval | Dense or hybrid search, how many chunks are retrieved and shown, the token budget |
| Judge budget | Questions to judge per collection, the cost cap, and the price of an OpenAI judge |

**Only the judge can cost money.** The other three models always run on Ollama here. Not on the form: the seed, parsing details, the fuzzy match threshold, the wording of the prompts, new embedding models and server settings. Add those to the saved file by hand ([configs](development.md#configs-for-other-experiments)).

**Review,** at the bottom, lists every setting that differs from the source, now and new, with the file and any prompts that would be saved. Problems are shown next to the button, and nothing is saved until they are solved.

**The name** starts with a letter and holds only letters, digits, `-`, `_` and `.`. One that is in use is refused, and so is one whose data folder or collections another experiment would share.

**The data folder.** A change to the documents, the subject, the chunking, the embedders or the questions decides what is in the data folder, so the new experiment gets one of its own, `data/<name>`, and the page names the settings. A change to retrieval, the answers or the judge doesn't: that experiment keeps using the source's folder, unless you tick "A data folder of its own". One that keeps the finished study's folder has [locked stages](#the-finished-study-is-read-only).

**After a save,** the new experiment is selected, and you start its stages on the Run screen. A half-filled form survives a visit to another screen. It starts afresh when you select another experiment or the source file changes.

### The subject

The shipped prompts say that the documents are about agricultural research. Three fields replace that for another subject:

| Field | In the shipped prompts |
|---|---|
| What the collection is | agricultural research papers and reports |
| Who asks the questions | a researcher or practitioner in agriculture |
| What makes a question specific | a crop or variety, a place, an organisation or programme, a method, a year or period |

- **Unchanged,** the experiment keeps the prompts of its source.
- **Changed,** it gets prompts of its own in `prompts/<name>/`, made from `prompts/templates/`, and a data folder of its own. Fill in all three fields, each in at most 300 characters.
- **Empty fields** mean that the source's subject can't be told, because its prompts were written or edited by hand. Leave them empty to keep those prompts; the line below them says why.

The templates haven't been tried with a model yet, and the critic's minimum score only on agricultural documents. So for a new subject, [label the sample](#labelling-the-sample) before you trust the questions that were kept.

### What a new data folder takes over

With "Copy the documents and questions that are still valid" ticked, as it is by default, a new data folder starts with what can be reused from the source's. That saves up to about 4 hours of parsing, question generation and filtering.

| Part | Copied when |
|---|---|
| Parsed documents, one by one | the PDF, the parser and the parsing settings are the same |
| Generated questions, per collection | they were made under the same settings, and their documents were copied unchanged |
| Kept and rejected questions, per collection | they were filtered under the same settings, and all of their generated questions were copied |
| The critic's saved answers | some questions were copied; they are used only for a question that would get exactly the same call |

Chunks, their vectors and the collections are always made again. On Setup, a preview under the checkbox says what will be copied, or why not.

- **From the finished study,** the documents and the generated questions are copied, but not the kept ones, because nothing recorded how they were filtered. `filter-qa` runs once more and keeps the same questions under unchanged settings, mostly from the critic's saved answers.
- **Wait for a running stage.** While `parse`, `gen-qa`, `filter-qa` or `remove-corpus` runs, a save that copies is refused.
- **If you stop the UI during a save,** delete what it left behind: `data/.<name>.<random>`, and `data/<name>` or `prompts/<name>` when there is no `configs/<name>.yaml`. They hold only copies and new prompts, and until then the name can count as taken.

## The Run screen

A row per stage, from `parse` to `report`, in the order to run them. Each row has the stage's state, what is behind it, the last run and, while it runs, a progress bar with the time left.

| State | Meaning |
|---|---|
| up to date | nothing to do |
| partial | some of the output is there: run the stage again for the rest |
| missing | not run yet |
| stale | made from other inputs or settings than the ones there now |
| unknown | it can't be judged, for example because Weaviate is down; the line below says why |

The details are those of [`chunkeval status`](development.md#status). They are worked out when an experiment is first shown, after a stage ends, and when you click **Check again**; on a large experiment that takes several seconds. The progress updates by itself.

- **Options** has what the stage accepts, such as some collections only, a limit on the number of documents, or "Recreate".
- **Show log** is the end of the stage's log file.
- At the top are the warnings, and how the config differs from the one this run recorded.

`export-ragas` and `remove-corpus` are on the command line only.

### Starting a stage

**Run** starts the stage as a process of its own, so you can close the page, the UI or its terminal and it goes on. A stage you run again does only what is missing or out of date.

### Evaluating (`eval`)

`eval` is the only stage that costs money, so its row has no plain Run button:

1. **Estimate cost** works out the price for the collections and the pilot set under "Options". It asks the judge nothing and pays nothing.
2. **The run button then carries the amount,** and clicking it is your confirmation:

| Button | When |
|---|---|
| Pay about $9.14 and run | a paid judge, with calls to make |
| Run: every judge call is cached | everything was paid for before, so this run is free |
| Run: local judge, nothing to pay | the judge isn't on OpenAI |
| no button | no questions to judge, or the estimate is above the cost cap (`ragas.max_cost_usd`) |

- **What runs** is exactly what was estimated, even if you change the options afterwards. The final bill can differ a little. The stage stops asking at the cap, and keeps everything it paid for.
- **An estimate counts only while nothing has changed.** Estimate again after any stage has run, after a change to the judge, its price or the cap, or when the estimate was made in a terminal. The row says which it is. If the cost has gone up by more than a cent when the run starts, the stage refuses before it pays.
- **"Estimate, nothing was judged"** marks a last run that was only an estimate.

**For a new subject the row warns you** until its sample is [labelled](#labelling-the-sample): the evaluation rests on questions chosen by a score that was only tried on agricultural documents. It is only a warning. It goes by the subject in the prompts, so it can't notice new documents under unchanged prompts.

### One stage at a time, and the GPU

There is one GPU, so only one stage runs at a time, also when it was started in a terminal. Meanwhile every start button is off, and the page says what it is waiting for. After a stop, that can be a last request to the model.

### Stop

**Stop** is in the row of the running stage and works like Ctrl+C: the stage unloads its models and keeps what it finished. The row says "stopping …" until it has ended. Run the stage again to continue.

### A refused stage

A stage refuses to replace results that were made under other settings. The row then names every change and gives two choices:

- **Accept the change and run again:** replaces the old results. For `eval` it only estimates again, so it never starts a paid run. The button is there only for the command that was refused; if it is missing, run the stage from this screen once more.
- **Start a new experiment:** keeps the old results, and saves the changed settings under a new name. "A data folder of its own" is ticked when the stage would replace something in the data folder, and [what is still valid](#what-a-new-data-folder-takes-over) can be copied into it.

### The finished study is read-only

`full_data-v1.0` is the project's result, so the UI starts, stops and changes nothing of it. Its states, logs, questions and results are shown as usual. The one file the UI writes there is your [hand labels](#labelling-the-sample), a new file that no stage reads. To work on something of your own, make a new experiment on the [Setup screen](#the-setup-screen).

**Locked stages.** An experiment that shares the study's data folder could still write into it. So its row says "locked", without a Run button, for these stages:

| Stage | Locked when |
|---|---|
| `parse`, `chunk`, `embed`, `index`, `gen-qa`, `filter-qa` | the data folder is the study's, `data/` |
| `embed`, `filter-qa` | also when the vectors would go into the study's (`embedding.cache_dir`) |
| `index` | also when the collections would be the study's (an empty `weaviate.namespace`) |
| `retrieve` | only when it would replace the study's saved question vectors |

A note above the rows says why and what to do. The stages that aren't locked work on the study's data as it is, which is enough to try hybrid search or another number of chunks. For anything else, make an experiment with a data folder of its own. The command line has no such lock.

## The Questions screen

What `filter-qa` kept and what it rejected, question by question ([how it decides](qa.md#q-a-filtering-filter-qa)). **View** switches between **Browse** and **Label the sample**. If you plan to label, do it before you browse: Browse shows what the filter decided.

**Browse** has filters for the collection, kept or rejected, the reason, the question type and a text search, and shows ten questions per page. Each one has:

- the question, its answer and the document it comes from;
- for a rejected one, why, in plain words;
- the passage it was made from, with the evidence marked. Switch "Show the passages" off for a list you can skim;
- the critic's scores and notes, closed.

**When a passage is missing,** a line says why. Usually the document was parsed again, or the questions were made again since they were filtered, so the marked words could be the wrong ones.

### Labelling the sample

The critic's minimum score decides which questions are kept, and only a person can say whether it decides well. `filter-qa` draws a sample of 50 questions for that, half of them kept and half rejected.

**Label each one Good or Bad,** with a note if you like. The screen says [what counts as good](qa.md#q-a-filtering-filter-qa), and until all are labelled, nothing in this view tells you what the filter decided. It opens at the first question without a label and moves on after each click. To correct a label, go back to its question. A click on another question within a second of the last one is ignored, so a double click can't label the next question by accident.

The labels are saved at once, in `runs/<run_id>/qa_labels.csv`. A label typed into the sample file itself isn't read.

**When all are labelled,** the view shows:

1. **how often the critic agrees with you;**
2. **a table per outcome:** kept, rejected by the critic, rejected by the checks, and so on, each with how many of its questions you agree with. "Kept" is the row that matters most: the share of kept questions that really are good;
3. **the questions where you and the filter disagree,** with its reasons.

If the critic rejects too many good questions, [lower the threshold](qa.md#q-a-filtering-filter-qa) and run `filter-qa` again. The same labels are then compared with the new decisions.

**When nothing can be labelled,** a line says why: mostly there is no sample yet, or the questions were made again since it was drawn. For a new sample, delete `runs/<run_id>/filter_qa_labelling.csv` and run `filter-qa`.

## The Results screen

The newest report of the experiment ([how it is made](report.md)). The screen only reads: every number is the report's own. The first time, it takes a few seconds to load.

- **Warnings** come first: the report's own, such as too few questions, and one when the report is out of date.
- **Differences:** choose a metric and a collection. Each bar is the difference between a way of chunking and the baseline, with its interval. **"higher" and "lower"** follow the report's [ranking rule](report.md#the-ranking-rule); anything else is **"no difference shown"**, which doesn't mean that they are equal. "(few documents)" marks a difference that rests on a few documents. "Download CSV" gives the exact numbers.
- **Where the answers end up** (after `eval`): for each way of chunking, how many answers hold all of the facts, some or none, and how many times the model gave no answer, split by whether the evidence was found.
- **Full report:** switch on "Show the full report" to read it here with its figures, or download it.
- **All tables:** any table of the report, as a CSV.

After `eval --pilot`, the parts that rest on the judge say on how few questions.

## System check

The sidebar shows on every screen whether the stages have what they need, for the selected experiment. It checks again every 15 seconds.

```
System
Checked against run exp-a (default.yaml).
✓ Weaviate: version 1.39.8 at localhost:8080, key accepted
✓ Ollama: version 0.40.6 at http://localhost:11434, 3 model(s) pulled
✓ GPU: 14.6 of 16.0 GiB free
✓ Keys: every key this config needs is set
[Check again]
```

| Mark | Meaning |
|---|---|
| ✓ green | ready |
| ! orange | needs attention: Weaviate is starting, a model isn't pulled, a key is missing or rejected |
| ✗ red | down |
| – gray | not needed by this experiment |

- **Weaviate** has a **Start Weaviate** button when it is down and runs on this computer. The page waits until Docker answers, which takes longer the first time. After that, click "Check again" on the Run screen.
- **Ollama** can't be started from here, because it needs `sudo`: `sudo systemctl start ollama`. A line names each model that isn't pulled, with the command.
- **Keys** are only ever shown as set or not set. `OPENAI_API_KEY` is needed for `eval` alone, and `HF_TOKEN` is optional. After changing the Weaviate key in `.env`, run `docker compose up -d`.
