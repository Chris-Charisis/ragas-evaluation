# The UI

A web page on this computer to run the pipeline's stages, stop them and read the results. One person, one computer: no login and no queue. Built so far: the Setup screen, the Run screen, with the paid evaluation, the Questions screen, with hand labelling, the Results screen, and the system check in the sidebar ([ui-addition-plan.md](ui-addition-plan.md)).

```bash
uv run --group ui chunkeval ui [--config configs/default.yaml] [--port 8501]
```
It starts Streamlit on `127.0.0.1` only, with its telemetry and the email prompt off, its file watcher off (restart the UI after changing its code: a re-import would empty the registry of started processes) and in `minimal` toolbar mode (no Deploy button and no developer menu: this tool stays on this computer, and the menu's "Clear cache" has no business here), and opens the page in the browser. `--config` is the experiment shown first. Without Streamlit installed it says so in one line and exits with code 1; `uv sync` installs it, since the `dev` group includes the `ui` group. `chunkeval ui` is no stage: it takes no lock, writes no log, run folder or progress file, and needs no secrets.

## The Setup screen

A form for a new experiment, in place of writing its YAML by hand. It starts from the settings of the experiment chosen in the selector (the finished study's config is a normal starting point) and saves what was changed as a new `configs/<name>.yaml`. **It only ever makes something new:** that file, for a changed [subject](#the-subject) the folder `prompts/<name>/` and, for an experiment with a data folder of its own, the folder with copies of [what is still valid](#what-a-new-data-folder-takes-over). No config, prompt or data file is edited or overwritten. It starts nothing, takes no lock and makes no network request. There is no form without `configs/default.yaml`, or when it can't be loaded, since every saved file extends it; a selected config that can't be loaded shows its error and nothing else.

**The fields,** each starting with the source's value:

| Group | Fields |
|---|---|
| Documents | which of the source's collections to include (at least one), each with its folder and number of PDFs; one new collection per save: its name, its folder (relative to the repo, absolute or with `~`; it must hold at least one PDF, and none with the file name of a PDF in another included collection, which `parse` would refuse) and which part of each document to keep: everything, or one of `default.yaml`'s `parsing.body` rules. The documents must be in English |
| Subject | what the collection is, who asks the questions, what makes a question specific ([the subject](#the-subject)) |
| Chunking | methods, overlap, target and maximum tokens, overlap ratio, minimum section tokens, the setup everything is compared with (`analysis.baseline`) |
| Models | the primary embedder and the ones to compare with (`retrieval.embedders` follows); for the question generator, the critic and the answer generator: model (a name can be typed), temperature, maximum tokens (empty: no limit), reasoning effort ("not sent" leaves it out); for the judge: where it runs, model, temperature, reasoning effort |
| Questions | documents per collection, questions per document, passage sizes, share of two-paragraph questions, question types, the critic's minimum score, duplicate threshold |
| Retrieval | dense or hybrid, alpha (hybrid only), top k, k max, the k values reported, token budget |
| Judge budget | judged questions per collection, cost cap, and for an OpenAI judge its price per 1M tokens (filled from `ragas.prices`, else required; above 0, since at 0 `eval` would estimate $0 and the cost cap would never stop a paid run) |

The primary embedder can't be compared with itself, and the baseline must be a setup of the chosen methods and overlaps. So changing the primary, a method or an overlap can hide what was chosen in those two fields. It stays chosen, and comes back when the change is undone.

**Only the judge may be paid,** since the UI asks to confirm a price only for `eval`: the three local roles are always on Ollama here, and a source that has one on another provider can't be saved from. Not on the form: the seed, parsing details, the fuzzy match threshold, the wording of the prompts, new embedding models and server settings. They can be added to the saved file by hand.

**How the file is made** (`ui/setup.py`). The source is read as a plain dict with its `extends` chain applied, and only the fields whose value the user changed are set in it, so a setting the form doesn't show stays as the source has it. The file holds the difference to `default.yaml`, whatever the source is (`setup.overlay`, the inverse of `config.merge_config`):
```yaml
# Made by the UI's Setup screen, starting from default.yaml.
extends: default.yaml
run_id: "size300-v1.0"
paths:
  data_dir: data/size300-v1.0
chunking:
  target_tokens: 300
```
It is opened for creation only, then loaded as any config is; one that can't be written in full or doesn't pass is removed again.

**At the bottom** are a review of every setting that differs from the source (now and new), the text of the file that would be saved, for a changed subject the texts of the prompts that would be saved (a tab each for the question generator, the critic and the answer generator), the data folder, the name and "Save as a new experiment". The settings are checked as they are filled in, by the schema and by the form's own rules, and each problem is a sentence by the button. A click with a problem saves nothing and says why. A name is refused as in [a refused stage](#a-refused-stage)'s new experiment and, when new prompts are to be written, when `prompts/<name>` exists already, file or folder (so `templates` can't be the name).

**The data folder.** When a change decides what is in the data folder, the new experiment gets one of its own, `data/<name>`, and the page names the settings. Every setting counts but these: `run_id`, `paths.data_dir`, `runs_dir` and `llm_cache_dir`, `retrieval`, `ragas`, `analysis`, `ollama`, the answer generator, the judge and the answer prompt. A changed subject changes the generator's and the critic's prompts, so it always gets a folder of its own; the page calls those settings and the query prompts "Subject". A collection only left out builds nothing either. What is still valid is [copied into it](#what-a-new-data-folder-takes-over); without that it starts empty, so every stage runs again from parse. Without such a change the experiment keeps the source's data folder, unless "A data folder of its own" is ticked. With a folder of its own, `embedding.cache_dir` and `weaviate.namespace` are left out, so it has its own vectors and collections; a name whose folder or collections another config has is refused, so nothing is shared. An experiment that keeps the finished study's folder has [locked stages](#the-finished-study-is-read-only), which the page says.

**After a save** the new experiment is selected, the page says which file it wrote, the prompt folder when it made one, and [what it copied](#what-a-new-data-folder-takes-over), and the Run screen starts its stages. A half-filled form survives a visit to another screen. It starts fresh after a save, when another experiment is selected, and when the source file changed on disk (the page says so).

### The subject

The shipped prompts say that the collection is agricultural research, and Qwen's query prompt that it is scientific papers and reports. Three fields replace that for documents on another subject (`ui/subject.py`):

| Field | Marker | For the shipped prompts |
|---|---|---|
| What the collection is | `{{collection}}` | agricultural research papers and reports |
| Who asks the questions | `{{asker}}` | a researcher or practitioner in agriculture |
| What makes a question specific | `{{details}}` | a crop or variety, a place, an organisation or programme, a method, a year or period |

Each value is put on one line and loses its trailing spaces and `.,;`, everywhere the same way, so an added full stop is no change. A changed subject needs all three, each at most 300 characters.

**Unchanged fields change nothing:** the new experiment keeps the source's prompt files and query prompts.

**A changed field** gives the experiment prompts of its own: `prompts/<name>/qa_generation.md`, `qa_critic.md` and `rag_answer.md`, and `prompts.*` in its config pointing at them. Each is a short header, which names the three values, and the template from `prompts/templates/` filled with them. The templates are the shipped prompts without the agriculture: the same rules, with the markers where the shipped ones name the subject, and examples from a made-up collection on another one.

**A changed collection** also gives a new `query_prompt` to every embedder of the source whose query prompt has the form `Instruct: …\nQuery:` (Qwen's): `Instruct: Given a question about {{collection}}, retrieve the passages that contain the evidence answering the question\nQuery:`. Others, such as bge-m3's empty one, stay. The asker and the details aren't part of it, so changing only those leaves the query prompts as the source has them. Where the source has no known subject, a filled-in collection counts as changed.

**The same subject gives the same files,** byte for byte: the header doesn't name the experiment. The stages record a hash of each prompt file, so a later experiment on the same subject can copy the questions.

**What the fields show** for the source: the shipped values when its three prompt files are the shipped ones; the values its headers name when the templates made them (and then a line says so when the files aren't what the templates give for those values: edited by hand since, or from older templates, and changing a field makes new ones without the edits); else they are empty, with a line that says why, and empty fields keep the source's prompts. When a collection of documents is added and the subject is unchanged, the page asks whether the new documents are about the same one.

A template that is missing, can't be read or has an unknown marker is a problem of the form that names it; an experiment with an unchanged subject can still be saved.

The templates were not tried with a model yet, and the critic's minimum score only on the shipped subject: before trusting the questions `filter-qa` keeps for a new one, [label its sample](#labelling-the-sample). The Run screen [warns before `eval`](#evaluating-eval) until that is done.

### What a new data folder takes over

A new experiment with a data folder of its own can start with what is still valid in the data folder of the experiment it is made from, which saves up to about 4 hours of parsing, question generation and the critic. This form and [the Run screen's](#a-refused-stage) have the checkbox "Copy the documents and questions that are still valid", ticked by default (`ui/reuse.py`).

**Validity is judged from the files,** not by comparing two configs:

| Part | Copied when |
|---|---|
| Parsed documents, one by one | `parsed/<corpus>/<stem>.json` of a PDF in the collection's folder is what `parse` would write under the new settings (the same PDF by its MD5, parser and parse settings, as `parse` itself decides) and can be read. A collection with a copied document gets a record of its own (`_settings.yaml`), so `parse` there doesn't ask for `--accept-config` |
| Generated questions (`qa/raw.jsonl`, `gen_dropped.jsonl`, `raw.provenance.json`), by collection | the settings recorded for it are the new experiment's (the generator's Ollama digest is taken as recorded: `gen-qa` and `chunkeval status` compare it later). Of it, only the records of the documents that were copied with the text they were made from and that `gen-qa` would ask in the new folder. With more PDFs than `qa.docs_per_corpus` and not all of them copied, it can't be told which documents that is, so none of the collection's questions are copied |
| Kept questions (`qa/filtered.jsonl`, `rejected.jsonl`, `filtered.provenance.json`), by collection | the settings recorded for it are the new experiment's (the critic's digest as recorded), and the two files hold exactly the generated questions copied, same ids and same content. With nothing recorded they are not copied |
| The critic's answers (`qa/critic_scores.jsonl`, whole) and the vectors of the duplicate check (`embeddings/dedup/<primary embedder>/<corpus>.npy` and `.json`) | some generated question was copied; the vectors also need the embedder's current settings. Both check themselves: an answer is used only under a key of everything that decides the critic's call |

Nothing else is copied: no chunks, no vectors of chunks or queries, no collections.

**With the finished study as the source,** its documents and generated questions are copied, but not its kept questions, since nothing recorded how they were filtered. So `filter-qa` runs once more in the new folder. The critic's saved answers are copied, so it asks the critic only about calls that differ, and under unchanged settings it keeps the same questions.

**Known limit:** a `gen-qa` that stopped in the middle of a document can't be told from the copied files (as in `chunkeval status`). Running `gen-qa` once in the new folder resumes it.

**The source is only read,** and the copies are real files, never links: `raw.jsonl` and `critic_scores.jsonl` are appended to in the new folder. A source file that is missing, unreadable or damaged costs its own part, with a sentence that names it, never the save.

**All or nothing.** The folder is filled under a hidden name, `data/.<name>.<random>`, renamed to `data/<name>`, and only then is the config written. When the save fails (a full disk, the rename, the config, a stage that started meanwhile), what it made is removed. With nothing to copy, no folder is made.

**Stopping the UI during a save is not such a failure.** The save runs in a background thread, which ends with the process (Ctrl+C on `chunkeval ui` too), and nothing is cleaned up. Delete by hand what is left; it holds only copies and the new prompts:

- `data/.<name>.<random>`, the hidden folder, when it stopped during the copy;
- `data/<name>` without a `configs/<name>.yaml`, when it stopped between the rename and the config. That name is refused as "exists already" until the folder is deleted;
- `prompts/<name>/` without a `configs/<name>.yaml`. It is made before the copy, and keeps that name from a changed subject until deleted.

**Not while a stage writes the source.** While `parse`, `gen-qa`, `filter-qa` or `remove-corpus` runs, a stage runs whose details can't be read, or the lock can't be read, the save is refused: wait for it to end, or untick the copy. It is checked before the copy and again before the rename. Other stages, such as `answer`, don't block, and without the copy there is no check.

**The preview** (on this form only), under the checkbox: for the parsed documents, the generated and the kept questions, the collections each will be copied for, or why not. It is drawn with every change, so it reads the two records, the prompts and the titles file (`parsing.title_overrides`) and lists the folders of PDFs and parsed documents, but opens no PDF, parsed document or `.jsonl`; each document and question is checked when saving. The new prompts of a changed subject aren't written yet, so the records are compared with the hashes of their texts. With a titles file that can't be used no document can be checked, so nothing is promised. For documents it compares the parse settings of the source's config and the new one. For questions it also works out from the file names which documents `gen-qa` would ask (`qa.docs_per_corpus`): when some recorded ones drop out, only part of the generated questions is copied, and no kept ones.

**A click on Save** starts the save in a thread of its own (`ui/saving.py`) and redraws the page at once, so nothing done during the copy stops it. Until it has ended:

- "Save as a new experiment" here and every "Start a new experiment" on the Run screen are off, so there is one save at a time. A text next to each says which experiment is being saved. A click the browser sent before it had the button off saves nothing; if it carried another name, the text and the sidebar say that this one wasn't saved;
- the sidebar says that the save is running, and only then does the page rerun a part of itself every second. That is how it notices the end, within about a second.

**When it ends,** the new experiment is selected, unless one was picked in the selector after the click, which stays (what the browser sent before it had drawn the new one is no pick). The Setup form of the new experiment starts fresh; after a failure the form keeps every value. **The sidebar has a line** for every save: the file written and whether the experiment is selected, or the name and why not. It goes with the next save and with a pick, once it has been there.

**The screen that saved says more:** what was copied, by collection, and what was left out and why (here below the "Wrote" line, on the Run screen at the top of the new experiment until another one is shown or a stage is started), or why the save failed (above the button here, under the form on the Run screen, until the form is submitted again, another experiment is shown or, on the Run screen, a stage is started).

This holds for one browser session: a reloaded page or another tab starts a new one, which knows nothing of the running save. A click that follows the one on Save before the script has reached the save cancels it, as with any button in Streamlit.

## The Run screen

**The experiment.** The selector lists every `configs/*.yaml` as `<run_id> (<file>)`, and keeps the choice in the URL (`?config=<file>`), so a reload keeps it. The Setup, Run and Results screens share it (`ui/selector.py`): Run → Results → Run keeps the experiment. A change of page clears the URL's parameters, and Streamlit drops a widget's state when a run doesn't draw it, so the choice is also kept in a plain session key that the selector is set from. A config that fails to load shows its error and nothing else.

**A row per stage** of `chunkeval status` (`parse` to `report`; `export-ragas` and `remove-corpus` stay on the command line):
- its state and summary, and under them the detail lines `chunkeval status` gives, which is where an `unknown` says why (on `full_data-v1.0`, `chunk` and `filter-qa` are `unknown`: their outputs predate the records that say how they were made);
- the last run, as `chunkeval status` words it;
- a stage started here shows "starting" until its process has a progress record of its own (at most 30 s). The stage's older record, and a refusal in it, are not current while the process lives without one, so the refusal's text and choices are hidden for as long as it does. After 30 s without a record the row says "running" with a line that none could be read: it wasn't written (the stage's progress file can't be written) or it can't be read (then the last-run line says so). "stopping …" wins over both;
- while it runs: a progress bar of done/total, the step's name and the time left, worked out as [progress](development.md#progress) defines it;
- "Show log": the tail of a log file. It is the stage's own log, except when the last start from this screen ended without a progress record of its own (the stage's record is an older one: another pid, started before the launch; a run from a terminal since the launch has a record that started after it, and is the stage's own again): a taken lock, a config error or a missing secret go only to the console, so then the screen shows the console file, and says so;
- "Options": only the options the stage has (`cli.STAGES[stage].options`) that the screen offers. `corpora` and `embedders` are multiselects (none: all, or the stage's default), `limit` and `pilot` (`eval` only) are optional numbers, `recreate` is a checkbox, each with the CLI's help. Not offered: `corpus` and `yes` (`remove-corpus` stays on the command line).

At the top: how the config differs from the one the run recorded, and `chunkeval status`'s warnings.

**Refreshing.** The progress files and the lock are read every 2 seconds, and so, except for a read-only run, are the experiment's prompt files, for [`eval`'s warning](#evaluating-eval); for a new subject also its sample, its labels and the state of the question files, which are parsed again only after they changed (one that can't be read, every time). `chunkeval status` is slower (about 7 s on the finished study, since it loads torch), so it runs, as a subprocess, when an experiment is first shown, after a stage ends (one started here or one seen running: the kept result of every experiment of that run is dropped, also one that isn't on screen, and fetched when it is shown again), and on "Check again". When it fails, its stderr is shown and the rows still show what the progress files say.

### Starting a stage

"Run" starts `python -m chunkeval.cli <stage> --config <file> <options>`:
- in a **session of its own** (`start_new_session`), so closing the browser, the UI or its terminal doesn't stop it;
- with stdin from `/dev/null` and stdout and stderr in a file, never a pipe, which would break the stage when the UI is gone;
- from the repo root, with `PYTHONUNBUFFERED=1`.

Two files per stage under `runs/<run_id>/ui/`: `<stage>.console.log`, replaced at each start, and `<stage>.json`, the launch record (`argv`, `options`, `pid`, `started`).

Two configs with the same run_id share these records, so `launch` also refuses a command whose `--config` doesn't say what the shown experiment's config says.

### Evaluating (`eval`)

`eval` is the only paid stage (the OpenAI judge), and the CLI never asks before it pays: `ragas_eval.run` pays whenever its own estimate is under `ragas.max_cost_usd`. So the confirmation is the UI's, and `ragas.max_cost_usd` stays the hard cap. The row has no plain "Run". It has:

1. **"Estimate cost"**, which runs `eval --dry-run` with the corpora and the pilot (`--pilot N`: "Pilot: questions per corpus (none: the whole sample)") set in "Options". It asks and pays nothing.
2. **A run button that carries the amount**, once there is a *current* estimate. Clicking it is the confirmation; there is no checkbox or dialog:

   | The estimate | The button |
   |---|---|
   | a paid judge, calls > 0 | "Pay about $9.14 and run" ("Pay less than $0.01 and run" below one cent, never "$0.00") |
   | calls == 0 | "Run: every judge call is cached" (nothing is paid; what that means for the table is below) |
   | no row (no chosen corpus has questions) | no button: nothing to evaluate |
   | a judge with no price (not on OpenAI), calls > 0 | "Run: local judge, nothing to pay" |

   A label too long for the row's narrow column goes onto more lines, so the amount can be read in a narrow window too. Below it: what the estimate covers (its corpora, and the pilot or "the whole sample"), that the run covers exactly that whatever the options say now, the number of calls, the cap and when it was made, and that the bill can differ from the estimate while the stage stops asking at the cap and keeps what it paid for. **Over the cap** (`over_cap`): no run button, as the stage would refuse; the warning stays. **0 calls to ask** means every judge call of what was estimated is cached and running `eval` pays nothing. Only when the estimate covers the whole table (no `--corpus` in the dry run, no pilot, at least one row) does the screen add that the table is complete: that is the full check `chunkeval status` doesn't make, since it probes one row per setup. A pilot covers its questions only, and with `--corpus` the other corpora come from the cache alone and are left out of the table when a call is missing, so then the screen says only that this part is cached.

**A dry run ends `done` like a real one**, so the screen tells them apart: `eval`'s last record counts as an estimate when `runs/<run_id>/ragas/estimate.json` says `"dry_run": true` and its `written` lies between the record's `started` and `ended`. It is shown as "Estimate, nothing was judged", with the cost, the calls and the cap, and the last-run line says "estimate only (dry run)". An estimate written outside that window (an earlier dry run) doesn't relabel the record, and a real run's `done` stays `done`.

**When an estimate is current** (`runner.current_estimate`, one function for the page and for `launch`): all of these hold, and when one doesn't there is no run button and the row says which failed. It says to estimate again only where an estimate exists but can't be run from; with none yet ("there is no estimate yet") or after a real run ("estimating is only needed to run eval again") it doesn't push toward one. A real run is claimed only when estimate.json is readable and says `"dry_run": false`; after a done dry run whose estimate.json is missing or can't be read, the row says that and to estimate again:
- a. `eval`'s last progress record is a dry run's (the window above);
- b. that dry run was started from this screen: the launch record exists, its pid is the record's, and its argv has `--dry-run`. An estimate made in a terminal gets no run button, since the command it covered isn't known here;
- c. no stage of any run has started since the dry run ended: no progress record under `<runs_dir>/*/stages/`, but `eval`'s own of this run, has a `started` at or after the dry run's `ended` (to the second, so the same second counts; a refused stage counts too). A record that can't be read, or has no readable `started`, counts as "can't tell", so the estimate isn't current;
- d. the estimate's `judge`, `price_per_mtok` and `max_cost_usd` are the config's now (`config.judge_price`, the one price rule, which lives in `core/config.py` so the UI needn't import ragas). `ragas.prices` and `ragas.max_cost_usd` are in `config.UNGUARDED`, so the stage's run guard wouldn't refuse a paid run after they change;
- A record whose time can't be compared with the dry run's (one with a time zone offset, next to the screen's local times) is "can't tell" too, and so is an estimate whose times can't be compared with its record's: that is "not an estimate", never an error of the page.
- there is **no age limit**: the above cover what the screen can see (a config setting, a stage that ran), any other changed setting is refused by the stage's own run guard, and what it can't see (a code update, a lost judge cache) is caught by the stage itself, which compares its fresh estimate with the confirmed amount (above). The judge cache only grows otherwise, which lowers the cost.

The estimate must also have been made with the config file of the experiment shown: with another config of the same run_id the row says so and has no run button.

**What the run is.** The dry run's launch argv without `--dry-run` and without `--accept-config`: exactly the corpora and pilot that were estimated, and never an `--accept-config` the user didn't click for this run. It ends with `--confirmed-usd <the estimate's cost_usd>`, the amount on the button (0 for the "nothing to pay" ones, which are launched the same way), and the launch record's options hold it too. The widgets are not read for it.

**The stage holds itself to that amount.** `eval --confirmed-usd USD` (a finite amount, 0 or more) makes `ragas_eval.run` refuse, after it has written `estimate.json` and before any judge call, when its own fresh estimate is above the amount by more than one cent (`ragas_eval.CONFIRM_MARGIN_USD`). It fails with a text naming both amounts and saying to estimate again, and nothing is paid. This catches what no file the screen reads shows: a code update that changes the Ragas version, `RAGAS_EVAL_VERSION` or a judge prompt (all part of every call's cache key), or a judge cache file that was lost. `ragas.max_cost_usd` stays the hard cap and is checked first. The button's key holds the estimate's `written` stamp, so a click on a button drawn for one estimate can't start a run for another, and the stamp is passed to `launch`. The button isn't drawn while the start buttons are off, or while a process started here has no progress record of its own yet (the old dry run isn't current then).

**`launch` checks it again** for any `eval` without `--dry-run`, under the same lock as the busy rule and before anything is written: it raises `EvalNotConfirmed` (a `StageBusy`, shown like one) unless the estimate is current, the argv is exactly the one above (so one with another amount than the button's, with none, or with two is refused too) and the stamp is the current estimate's. A refusal writes no console file or launch record and starts no process. This holds for the "nothing to pay" buttons too: every real `eval` started from the UI needs a current estimate.

**For a new subject the row warns** until its sample is [labelled](#labelling-the-sample), since `filter-qa` keeps a question by the critic's minimum score (`qa.critic_min_score`), which was only tried on agricultural documents, and the evaluation rests on the kept questions (`labelling.eval_warning`). It only warns: the buttons are the same.
- **A new subject** is judged by the collection the experiment's prompt files name ([the subject](#the-subject)); who asks and what makes a question specific don't count. A subject also counts as new when the files name none, or one of them can't be read, and the warning says which. It goes by the prompts, so it can't see new documents under unchanged shipped prompts: they count as the shipped subject.
- **Labelled** means what it means [there](#labelling-the-sample): every question of this experiment's sample that can be offered has a label in its own `qa_labels.csv`.
- **It says** how many are labelled and links to the labelling, or why nothing can be labelled: the line the Questions screen gives for the sample, or for a labels file that can't be trusted.

It stands above the estimate, whatever the state of `eval`. A read-only run has none.

### One stage at a time, and the GPU

Every start button is off while:
1. the lock (`runs/.lock`) is held by anyone, or
2. a process this UI started hasn't exited.

The page says which: "stage X of run Y is running", or "stopping: waiting for the process to exit".

**Why the second rule** (the decision of plan item 2.1): after SIGINT, `ChatLLM.chat_many` doesn't wait for the Ollama requests already sent, and the unload waits 60 s and then only warns. So the lock can be free while a request still uses the GPU, and the next stage would compete with it. The UI therefore waits for the process to exit, not only for the lock. The processes are kept in one registry for the whole server, a module global (`runner.REGISTRY`: it outlives reruns, closed tabs and Streamlit's "Clear cache", which would empty a `st.cache_resource`), and reaped as they end. A stage started in a terminal and stopped from here is waited for by its pid too, and its row keeps "stopping …" until then (the stage and run come from the lock's details at the Stop).

**The rule is checked again at launch**, under a lock around the check and the start (`runner.launch` raises `StageBusy`), not only when the page was drawn: two tabs, or a click before the buttons were disabled, can't start two stages, and the second can't empty the first's console file or replace its launch record. The process is in the registry before its launch record is written, so a record that can't be written (the page says so) never leaves a stage unwatched. A lock whose file can't be opened counts as held.

### Stop

A Stop button is in the row of the stage that holds the lock, when the lock's `run_id` is the selected experiment's; that includes a stage started in a terminal. It sends **SIGINT, and only SIGINT**, to the pid in the lock's details, after a fresh `lock.probe` confirms that this pid still holds the lock for this run. It never signals another pid, there is no confirmation and no force-kill. The stage handles it as Ctrl+C: it unloads its models and keeps what it finished. The row shows "stopping …" until the lock is free and the process has exited. When the lock's details can't be read, there is no Stop button, and the page says why. A stage that ends empties the lock file just before it lets go of the lock, so a stage asked to stop from here still reads as stopping in that moment.

### A refused stage

When a stage's last record is `refused`, its `error` (the guards' text, naming every change) is shown as it is, with two choices:
- **Accept the change and run again:** the same command as the refused start, with `--accept-config`. For `eval` it reads **"Accept the change and estimate again"** and never starts a paid run: the argv loses any `--confirmed-usd` and gets `--dry-run` when it lacks it (the new launch record's options lose the amount too, so they match the argv), and the amount is confirmed afterwards as above. It is offered only when the refused record's pid is the one in the stage's launch record, so nobody accepts a replacement for options other than the ones they were shown; otherwise the screen says to run the stage from here once more to get the choice. Nor is it offered when the launch on record was for another config file: configs with the same run_id share the records. A [locked stage](#the-finished-study-is-read-only) has no Accept.
- **Start a new experiment:** a name, a checkbox "a data folder of its own", on by default when the refused stage has a data guard (`parse`, `chunk`, `embed`, `filter-qa`), and one to [copy what is still valid](#what-a-new-data-folder-takes-over) from this experiment's data folder into it, ticked by default (it counts only with a folder of its own; there is no preview here). A new data folder starts empty, so every stage runs again from parse, except for what is copied. It writes `configs/<name>.yaml`:
  ```yaml
  # Made by the UI from default.yaml.
  extends: default.yaml
  run_id: "<name>"
  paths:
    data_dir: "data/<name>"      # only with the checkbox
  embedding:
    cache_dir: null              # only with the checkbox, when the base sets one
  weaviate:
    namespace: null              # only with the checkbox, when the base sets one
  ```
  With the checkbox the new experiment so has vectors and collections of its own, whatever the base writes out.
  The name starts with a letter and holds only letters, digits, `-`, `_` and `.`. It is refused when `configs/<name>.yaml`, `runs/<name>`, any config with that run_id, or (with the checkbox) `data/<name>` exists. "Any config", here and below, is every one the selector lists, so also the `--config` of `chunkeval ui` wherever it is, and the one the new experiment is made from. It is also refused when it is the finished study's `run_id`. With the checkbox the folder must be the experiment's own, so the name is refused too when:
  - `data/<name>` is a folder of `data/`'s own layout (`corpora`, `parsed`, `chunks`, `embeddings`, `qa`, `llm_cache`);
  - a config already uses `data/<name>`, as data folder or vector cache, also while nothing is in it;
  - another config has the same Weaviate namespace (`a-b` and `a.b` both give `a_b`) or one of the same collection names (`size` with a collection `hard_papers` and `size_hard` with `papers` both give `Size_hard_papers_…`). Capitals don't make another name. Names that only start alike (`size512`, `size512-v2`) are fine.

  A file is never overwritten. One that can't be written in full, or doesn't pass `config.load_config`, is removed again and its error shown. The selector then switches to the new experiment.

### The finished study is read-only

`full_data-v1.0` (`runner.READ_ONLY_RUNS`) is read-only, as decided by the user: every stage run on it is refused once, and `--accept-config` would replace its `config.yaml`, which changes the finished study's files. For a config with that `run_id` the screen has no Run, Estimate, Stop, Accept or New-experiment button and no option widgets, and says so at the top. Its states, details, last runs, progress and logs show as for any run, and the UI writes nothing under its folder (not even `ui/`; `launch` refuses it too), with one exception, decided by the user on 2026-12-23: [hand labelling](#labelling-the-sample) on the Questions screen saves its labels to `runs/full_data-v1.0/qa_labels.csv`. That is a new file, which no stage reads or writes; no file the study has is changed. To work on something of your own, make a new experiment on the [Setup screen](#the-setup-screen), or write a config by hand ([configs for other experiments](development.md#configs-for-other-experiments)). Reading its results isn't affected. That rule goes by `run_id`, so it isn't the only one.

**Locked stages.** A config with another `run_id` can still write into the finished study's data: one that only changes a later setting shares its data folder `data/`. The UI locks the stages that would (`runner.locked_reason`, decided 2026-12-22):

| Stage | Locked when |
|---|---|
| `parse`, `chunk`, `embed`, `index`, `gen-qa`, `filter-qa` | `paths.data_dir` is the repo's `data/`; paths are compared resolved, so another spelling or a link is the same folder |
| `embed`, `filter-qa` | also when the vector cache (`embedding.cache_dir`) is `data/embeddings` |
| `index` | also when the collection namespace is empty (`weaviate.namespace: ""`), which is the finished study's collections |
| `retrieve` | only when it would replace the study's cached question vectors (`data/embeddings/queries/`) |

**`retrieve`** keeps the question vectors of each embedder and collection in the vector cache, and makes them anew when the query settings (model, revision, query prompt) or the questions differ from those they were made with. No data guard asks first. So it is locked for a config whose cache is the study's and where the settings or questions of *any* of its embedders differ, also one that isn't in `retrieval.embedders`, since the screen's option can choose it; and when that can't be told (a record or the questions can't be read). A config that shares `data/` with the study's embedding settings, such as one for hybrid search or another k, can run it: that is what sharing is for. The check reads the records and `qa/filtered.jsonl`, and loads no model, torch or weaviate.

`audit`, `answer`, `eval` and `report` are never locked. A locked stage's row has no Run button, no option widgets and no Accept (so no Recreate either); it says "locked", and a note above the rows says which stages are locked and why. Its state, details, last run, progress, log, the Stop button while it runs, and after a refusal the text and the "Start a new experiment" form stay. `launch` refuses a locked stage too, before anything is written. The command line is unchanged.

**What the note says to do** depends on the reason:

| Locked because | The note |
|---|---|
| the data folder is the study's | the stages with a Run button work on the study's data as it is; to build other data, make an experiment with a data folder of its own on the [Setup screen](#the-setup-screen). With a `weaviate.namespace` written out, also that `retrieve` looks for collections of that name, which `index` can't make here |
| the vector cache is the study's, or `retrieve` would replace its question vectors | give the experiment a vector cache of its own (`embedding.cache_dir`); a new experiment with a data folder of its own has one |
| the collection namespace is empty | give the experiment collections of its own (`weaviate.namespace`) |
| it can't be told what `retrieve` would replace | it stays locked while that can't be told; with a vector cache of its own there is nothing to tell |

## The Questions screen

What `filter-qa` kept and what it rejected, question by question, so the filter can be checked without reading two JSONL files ([qa.md](qa.md#q-a-filtering-filter-qa)). It reads `data/qa/filtered.jsonl`, `rejected.jsonl` and `raw.jsonl`, the records of what made and filtered them, the parsed documents, and for labelling the sample and the labels in `runs/<run_id>/`. The one file it writes is `runs/<run_id>/qa_labels.csv`, when a question is [labelled](#labelling-the-sample). It takes no lock and starts nothing, and works the same for the finished study.

**The experiment** is the same selector as on the other screens. Under it, **View** switches between **Browse** (the default) and **Label the sample**; the choice is kept for the session. A link may name the view to open with `?view=browse` or `?view=label`, as the [Run screen's](#evaluating-eval) does for the labelling; it is taken once and then leaves the URL, and another value is ignored.

**Browsing,** from the top:
- **Counts** of kept and rejected questions in the corpora of the experiment's config, and their folder. Questions of other corpora in the files aren't shown; a line says how many.
- **Corpus** (when the config has more than one): all, or one.
- **Show:** kept or rejected, with their counts.
- **Filters:** the reason (rejected only; grouped by stage, each with its count; a question with several reasons is found under each), the question type, and a search in the question, the answer, the document's id and the question's id (every word must occur, capitals aside).
- **Show the passages**, on by default. Off, the list is short enough to skim.
- **The questions,** ten per page, in the order of the files. Another experiment or filter goes back to page 1.

A question has its document's title, section path, question type, "two paragraphs" for a two-span pair and its id; the question and the answer; for a rejected one, why; the passage it was made from, with the evidence on a yellow background and bold (a two-span pair: both passages); and the critic's scores and notes, closed, when the critic scored it.

**Reasons** are named in plain words ("Refers to its source", "Low specificity", "Duplicate of a kept question"), followed by their detail. A low score comes with the critic's own reason, and with the minimum it needed only when `filtered.provenance.json` records it: the config may have changed since. A duplicate shows the kept question it repeats and the similarity. A code the screen doesn't know is shown as it is written.

**A passage is shown only from the text the question was made from.** The offsets of a question point into its parsed document, and another text has other words there, so the highlight would mark the wrong ones. Two things must hold:
- The document's text has the hash `gen-qa` recorded in `qa/raw.provenance.json`.
- `qa/raw.jsonl` still holds the question with the same text, evidence and passage offsets. The hash is of the text `raw.jsonl` was made from, and the screen shows what `filter-qa` wrote, which is older after `gen-qa --recreate`. The line then says that the questions were deleted or made again since they were filtered, and to run `filter-qa` once `gen-qa` has run to the end: until then `raw.jsonl` holds only part of the questions, and `filter-qa` would drop the others. The screen can't tell whether it has. It says to run nothing for the finished study, or for an experiment whose `filter-qa` is [locked](#the-finished-study-is-read-only).

Otherwise, or when the document, the record or `raw.jsonl` is missing or can't be read, that question shows one line that says why, and its evidence as recorded.

**Text is shown as it is written.** Titles, questions, answers and the critic's words are escaped: nothing in them is read as Markdown, a formula or an emoji, no address becomes a link and no `>=` a typographic sign. Besides backslashes this takes characters that can't be seen (a zero-width space, a word joiner), so text copied from the page may hold some.

**When something is wrong.** When browsing, with neither question file, one line says so and to run `filter-qa` on the Run screen. For the finished study it says that its questions aren't on this computer, and for an experiment whose `filter-qa` is [locked](#the-finished-study-is-read-only) (another `run_id` on the study's data folder or vector cache) why the Run screen can't run it. With one of them missing or unreadable, a line names it and the other is shown; a file with a line that doesn't have a question's fields counts as unreadable, since it can't be trusted to be complete. An unexpected value inside a record costs only its part of the card. The question files and `raw.jsonl` are parsed once, and again after they changed on disk.

### Labelling the sample

The threshold `qa.critic_min_score` was never checked against a person's judgement. This view does that with the 50 questions `filter-qa` draws into `runs/<run_id>/filter_qa_labelling.csv`, half of them kept and half rejected ([qa.md](qa.md#q-a-filtering-filter-qa)). For a new subject the Run screen [warns before `eval`](#evaluating-eval) until every one of them is labelled.

**Matching the sample.** A row counts when `filtered.jsonl` or `rejected.jsonl` holds a question with the same corpus, id, question and answer. Those are labelled, in the sample's order, whatever corpora the config lists now. The others were deleted or made again since the sample was drawn, can't be compared and aren't offered; one line says how many.

**Blind.** Until every one of them has a label, nothing in this view tells whether the filter kept or rejected a question: no scores, reasons, counts per side or agreement, and a passage that can't be shown names `raw.jsonl`, not the question file it came from. Switching to Browse shows the decisions; don't, before you are done.

**One question at a time:** its place in the sample, how many are labelled and page buttons; the card as when browsing, with its passage; what counts as good; a note (optional) and the buttons **Good** and **Bad**. Enter in the note labels nothing. It opens at the first question without a label, keeps its place for each experiment, and after a save goes to the next one without a label, going round to the start. Another sample starts at its own first question without a label. A line says what was last saved. A question that has a label shows it and its note, and can be labelled again.

**Two clicks.** A button saves the question it was drawn under, and Streamlit runs a click also when its button is no longer drawn. So a second click sent before the next question was drawn saves the same question again, with what was clicked. One sent after it was drawn lands on that question's button, in the same place: a click on another question within a second of the last save saves nothing, and a line says that it was ignored. The same question can be saved again at once.

**The labels** are in `runs/<run_id>/qa_labels.csv`: `id, corpus, question, answer, label, notes`, with `label` 1 for good and 0 for bad. The sample itself is never changed, and a label typed into it isn't read. A label counts only for a question with the same corpus, id, question and answer, since ids are used again when `gen-qa` makes the questions again. A save reads the file again, changes its own row only and writes the file whole, so rows of questions outside the sample stay, and so does what another tab saved. A file that can't be decoded, has other columns or has a label that isn't 0 or 1 is left as it is: one line names it and the reason, and nothing can be labelled until it is fixed. When a save fails, the page says that the label wasn't saved and stays on the question, with the note. The next draw says so, also when it shows something else: another question, view or screen.

**Two tabs.** A tab that is drawn again shows the note another one has saved since, in place of anything typed there and not saved. The exception is a click that saved nothing (the write failed, or it was ignored): text typed in the box stays then, while a box nothing was typed in takes the other tab's note. The typed text stays until you leave the question, or until the page is drawn for something else than such a click and finds that a further note has been saved. **Good** or **Bad** with it replaces the other tab's note. A tab that clicks without having been drawn again still has its old box: the last save wins, its note included.

**When all are labelled,** from the top:
1. **How often the critic agrees** with the labels, over the questions it gave a verdict on: good for a kept one and for one removed as a duplicate (it had passed the critic), bad for one the critic rejected. It has none for what the checks rejected (it never saw them) or where its answer couldn't be used.
2. **A table** with a row per outcome that occurs: kept, rejected by the critic, rejected by the checks, the critic's answer couldn't be used, removed as a duplicate. Each has its questions and how many the labels agree with: labelled good for kept and duplicate, bad for the others.
3. That the sample is half kept and half rejected, so a share over the whole sample isn't the share over all questions.
4. **Change a label:** the same question, page buttons and form, in a closed expander.
5. **Where the labels and the filter disagree:** kept but labelled bad, and rejected but labelled good, every such question with its note, reasons and scores.

The decisions are read from the question files each time: after `filter-qa` ran with another threshold, the same labels are compared with the new ones.

**When nothing can be labelled,** one line says why: there is no sample (`filter-qa` writes it), it can't be read, one of the two question files is missing or can't be read, or no row matches. It says to run `filter-qa` (for a new sample: after deleting the old one) only where the Run screen can, so never for the finished study or a [locked](#the-finished-study-is-read-only) experiment.

## The Results screen

The selected experiment's newest report, `runs/<run_id>/reports/latest`, without opening the files. It **only reads**: it writes nothing, creates no folder, starts no stage and recomputes nothing, so every number is one of the report's ([report.md](report.md)). It works the same for the finished study.

**One report per draw.** `reports/latest` is a link that `chunkeval report` swaps. The page resolves it once per run of the script and reads everything from that folder, so it never mixes two reports. A file that is missing or can't be read costs its own section one line that names it, never the page.

The first time, the screen takes a few seconds: it loads the analysis modules (weaviate, matplotlib, scipy), which are imported only then, so that starting the UI and opening the Run screen don't pay for them.

From the top:
- **The experiment**, the same selector as on the Run screen.
- **No report:** one line says so (the link doesn't exist, or points to a folder that is gone) and to run `report` on the Run screen. For a run the UI only reads (the finished study, `full_data-v1.0`, which the default config names), where the Run screen has no button, it says instead that the report isn't on this computer.
- **The report:** its folder's name, when it was generated (`run_record.json`) and its path.
- **See the questions:** a link to the [Questions screen](#the-questions-screen), with the same experiment.
- **Warnings:** the report's own opening warnings, the block quotes of `report.md` before "How to read this report", as they are; and, when `chunkeval status` calls the report stale, why.
- **Differences:** a metric and a corpus.
  - The metrics are those of `tables/retrieval_vs_baseline.csv`, at top k and then at equal context (the token budget the report was made with), and of `tables/generation_vs_baseline.csv` (absent before `eval`). A line under the box says what the metric measures, and for `abstention` and `context_tokens` that higher isn't better. The default is span recall at top k.
  - The number of questions of the rows shown, then "Difference from <the baseline>": a bar per setup, largest first, with its interval, and next to it the difference and the verdict. "higher" and "lower" are the report's [ranking rule](report.md); anything else is "no difference shown". A setup whose difference can't be computed (every pair dropped) has no bar. A bar's tooltip has the exact numbers.
  - The hue is the chunking method, the same for every metric and corpus; a full fill is with overlap, a lighter one without.
  - The same numbers as a table, worded as in `report.md` (but context tokens without decimals, as next to the bars), with "(few documents)" and `*` explained, and "Download CSV": the file behind the chart, byte for byte. The CSVs hold 5 significant digits and the screen rounds them again, so a third decimal can very rarely differ by 0.001 from `report.md`, which rounds the full value.
- **Where the answers end up** (`tables/failure_funnel.csv`), for the same corpus: a stacked bar per setup (the baseline first, the setups in the order of the retrieval comparisons, the gold passage last), with a share written inside a segment from 7% up, then the counts and its own "Download CSV". Without the file it says that it needs `eval`. The colours on a dark theme differ from the report's figure, whose darkest blues can't be seen there.
- When the report's Ragas table is a pilot's (`eval --pilot`), the generation metrics and the funnel say so, and on how many questions.
- Both charts have a text alternative that says what they show (the metric, the corpus, the baseline and every difference; every setup's shares per outcome), and each figure of the full report the one `report.md` gives it.
- **Full report:** a toggle, off by default. On, it shows `report.md` with its figures (only files inside the report's folder) and offers it for download. While it is off, nothing of the report is read but its head, for the warnings. Since Streamlit's Markdown reads `$…$` as a formula, `:name[…]` as a directive and `~…~` as struck through, those are escaped outside code. A link to another file of the report, such as `cases.md`, could lead nowhere there, so a relative link is shown as its text.
- **All tables:** choose any of `tables/*.csv` and `secondary/*.csv` and download it; only that file is read.

The setups are named "Fixed-size, overlap", "Sentence, no overlap", "Gold passage" and so on, also for a report written under the config keys before the rename. A download doesn't rerun the page.

## System check

The sidebar shows, under the screen links and on every screen, whether what the stages need is there. `app.py` draws it before the page: the Run screen's first draw of an experiment waits for `chunkeval status` (seconds), and the panel's own checks take milliseconds on localhost, so nobody waits for the slow check to see that Weaviate is down. It finds its experiment itself (the selector's, or the new experiment the Run screen is about to select, or what the Run screen would show first). It is read-only and writes nothing anywhere (no file, no log, no folder); it takes no lock.

```
System
Checked against run exp-a (default.yaml).
✓ Weaviate: version 1.39.8 at localhost:8080, key accepted
✓ Ollama: version 0.40.6 at http://localhost:11434, 3 model(s) pulled
✓ GPU: 14.6 of 16.0 GiB free
✓ Keys: every key this config needs is set
[Check again]
```
Each line has a state: **✓ green** is ok, **! orange** is a problem that needs attention (Weaviate starting, a key missing or rejected, a model not pulled), **✗ red** is down, **– gray** is not needed by this config. The panel reruns every 15 s by itself, and "Check again" does it now. It is a fragment of its own: the Run screen's 2 s refresh is untouched.

**Which config.** The experiment selected on the Setup, Run, Questions or Results screen (the selector's `st.session_state["experiment"]`, else the kept choice), else the one the page shows first (the `?config=` of the URL, the `--config` of `chunkeval ui`, `default.yaml`). A caption names it with its run_id. When it can't be loaded the panel says so, and still shows the GPU and which keys are set; the lines that need the config (Weaviate's host and port, the Ollama models, which keys are needed) say they can't be checked.

**What each check does.** All are read-only, with about 2 s per request (a service that is down on this machine refuses at once), and a service's further requests are skipped once its first one fails. A check that raises is shown as that check's problem, never as an error of the page.
- **Weaviate**, plain HTTP to the config's `weaviate.host` and `port`, without importing the client: `GET /v1/.well-known/ready` (no key needed) says whether it answers, and 503 means it is starting. Then, when `WEAVIATE_API_KEY` is set, `GET /v1/meta` with the key in the `Authorization` header gives the version and whether the key is accepted. A 401 says the container started with another key: restart it with `docker compose up -d` after changing `.env` (as `indexing.connect` does). No key is a problem that names the stages that need it (`index`, `retrieve`).
- **Start Weaviate.** A button, shown only when Weaviate doesn't answer, the config's host is this machine (`localhost`, `127.0.0.1`, `::1`) and `docker` is on PATH; otherwise the line says how to start it (`docker compose up -d` in the repo root, or that it runs on another machine). It runs `docker compose up -d weaviate` in the repo root, with a 120 s timeout and its output captured. On a failure (non-zero exit, timeout, docker can't run) the panel shows the last lines of the output (Compose itself says "set WEAVIATE_API_KEY in .env" when the key is missing). On success it says Weaviate takes a few seconds to answer and that the Run screen's `index` and `retrieve` states update on its "Check again": nothing reruns `chunkeval status` by itself. That message is believed for 60 s: if Weaviate still doesn't answer after that (the container started and died again), the panel says so and points to `docker compose logs weaviate`, and the button is there to try again. **The click blocks the session** until docker returns (about 2 s with the image pulled, up to the 120 s timeout on a first pull), because it runs in the script's own thread: the Run screen's live part and a click on Stop wait until then. Docker's output is scrubbed of the keys' values like every other text here. Starting Weaviate is not a stage: no lock, no busy rule, and it is offered also while a stage runs and for the finished study (it changes none of its files). There is no stop button, and Ollama has no start button (it is a systemd service that needs sudo).
- **Ollama**, from `OLLAMA_BASE_URL` (shown: it is not a secret): `GET /api/version`, `/api/tags` (pulled) and `/api/ps` (loaded now). For each LLM role of the config on Ollama it says whether the model is pulled (an untagged name is matched as `:latest`) and, if not, `ollama pull <model>`. The models loaded now are listed with the share on the GPU (`size_vram` of `size`). A URL that isn't set, or a server that doesn't answer, is down when a role of this config uses Ollama and not needed otherwise. A server that answers with another status than 200 (something else on the port, or a failing Ollama) is not called unreachable: the line says it answered HTTP <status> to that request (a problem when a role uses Ollama). URLs are shown as code, so the page doesn't turn them into links. **It never loads a model and never POSTs**: `llm.check_ollama` loads each model into the GPU, which a running stage may be using.
- **GPU**, from `nvidia-smi --query-gpu=name,memory.used,memory.total` (5 s timeout): one line per GPU with used, total and free. A missing, failing or unreadable `nvidia-smi` is down, with the reason. The UI never imports torch: a CUDA context would itself take GPU memory.
- **Keys**: one line each for `OPENAI_API_KEY`, `WEAVIATE_API_KEY` and `HF_TOKEN`, set or not set; for one that isn't, the stages of this config that need it (`config.needed_secrets`, which `require_secrets` uses too). The state is ok when every needed key is set; `HF_TOKEN` is optional (the models are public). **Never a value, a prefix, a length or a hash of a key**: not on the page, not in an error text (which is scrubbed of the values), not in a repr. The Weaviate key is used only in the request's header. No call is made to OpenAI to validate its key.

**The UI's environment stays as it was.** The keys come from `config.read_secrets`, which returns what `load_secrets` would (the same file, a variable already in the environment, even an empty one, wins over `.env`, and a `${VAR}` inside `.env` refers to the environment's value first, as `load_dotenv(override=False)` resolves it) without copying `.env` into `os.environ`. `load_secrets` does copy it, so every stage the UI started afterwards would inherit those keys, and a key edited in `.env` later would lose against the copy in their environment (a variable already set wins over `.env`). The UI process loads no `.env`, as before.

## Code

`ui/runner.py` has the logic and never imports Streamlit (nor ragas: the estimate's path is `config.estimate_path`); `ui/run_page.py` draws; `ui/selector.py` is the experiment selector of the screens, and what the Questions and Results screens do before they read anything; `ui/app.py` is the Streamlit entry (`st.navigation`, where a later screen adds its page, and below it in the sidebar the saves and the system panel). The Setup screen is the same split: `ui/setup.py` has the form's logic, the difference to `default.yaml`, the data folder rule and the save, without Streamlit (the name checks and the creation-only write are `runner`'s); `ui/setup_page.py` draws the form in a fragment, with the experiment, a digest of its settings and a count of saves in the widget keys. What a new data folder takes over, its preview and the "copy, rename, write the config, clean up" sequence are in `ui/reuse.py`, without Streamlit, which both forms use (`setup.save` and `runner.new_experiment` copy only when given `on_copy`). `ui/saving.py` runs a save for both screens in a thread of its own, keeps the Save buttons off meanwhile, shows the save and its end in the sidebar, hands its outcome to the screens and says what was copied. The Results screen is the same split: `ui/results.py` reads the report and works out names, order, colours and the charts' data without Streamlit; `ui/results_page.py` draws it, with Altair (which Streamlit ships). Neither imports `chunkeval.analysis`, pandas or Altair at the top, since `app.py` loads both pages at the start. The Questions screen is the same split: `ui/questions.py` reads the question files and the documents and works out the reasons, the filters and the highlight, and `ui/labelling.py` reads the sample, matches it with them, reads and saves the labels and works out the agreement and the Run screen's warning before `eval`, both without Streamlit; `ui/questions_page.py` draws, one function for a question with its passage and another for the filter's decision, so that labelling can show the first without the second. None of them imports `chunkeval.qa` at the top. The page reaches everything outside itself through `runner.Services` (the configs folder, the registry, the command prefix, the status subprocess, the launcher; `start` passes the estimate's `written` stamp to `launch` for a real `eval` only), which is how the tests replace them. The system check is the same split: `ui/system.py` has the checks and the Weaviate start and never imports Streamlit, weaviate, torch or ragas; `ui/system_panel.py` draws them in `with st.sidebar:` (a fragment can't call `st.sidebar` itself). It reaches HTTP, subprocesses (nvidia-smi, docker), the secrets and `shutil.which` through `system.World`, which a test replaces. Tests: [testing.md](testing.md).
