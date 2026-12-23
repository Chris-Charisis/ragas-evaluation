# How the UI works inside

For people who change the code in `src/chunkeval/ui/`. This file has what no single module shows: which module does what, the rules that several of them keep together, and the decisions behind them. How one module works is in its docstring. What a screen does for its user is in [ui.md](ui.md), and the rules for writing Streamlit code here are in [the Streamlit skill](../.claude/skills/developing-with-streamlit/SKILL.md).

1. [The modules](#the-modules)
2. [Starting the page](#starting-the-page)
3. [Rules for every screen](#rules-for-every-screen)
4. [Making an experiment](#making-an-experiment)
5. [Running stages](#running-stages)
6. [The paid run](#the-paid-run)
7. [The finished study and locked stages](#the-finished-study-and-locked-stages)
8. [Questions and labels](#questions-and-labels)
9. [Results](#results)
10. [System check](#system-check)
11. [Known limits](#known-limits)

## The modules

Each screen has a module with the logic, which never imports Streamlit, and one that only draws. The first is tested with plain pytest, the second with `AppTest` ([testing.md](testing.md)).

| Screen | Logic | Drawing |
|---|---|---|
| The whole page | | `app.py`: the Streamlit entry, where a new screen adds its page; the saves and the system panel in the sidebar. `selector.py`: the experiment selector |
| Setup | `setup.py`: what the fields make of a config, the checks, the data folder rule, the save. `subject.py`: the subject and its prompt files | `setup_page.py` |
| Setup and Run | `reuse.py`: what a new data folder takes over, its preview, and the all-or-nothing copy | `saving.py`: a save in a thread of its own, and what the screens and the sidebar say about it |
| Run | `runner.py`: starting and stopping stages, what is running, locked stages, when a paid run may start, new experiments and their names (Setup uses that part too) | `run_page.py` |
| Questions | `questions.py`: the question files, the reasons, the filters, the marked passage. `labelling.py`: the sample, its labels, the agreement, and the Run screen's warning before `eval` | `questions_page.py` |
| Results | `results.py`: the report, names, order, colours, the charts' data | `results_page.py`, with Altair |
| System check | `system.py`: the checks and the Weaviate start | `system_panel.py` |

## Starting the page

`chunkeval ui` replaces its process with a Streamlit server on `127.0.0.1` (`cli.ui_command`). It is no stage: no lock, no log, no run folder, no secrets. Two choices are easy to undo by accident:

- **No Deploy button and no developer menu:** the tool stays on this computer, and "Clear cache" in that menu has no business here.
- **The file watcher is off.** Importing the modules again would empty the registry of started processes. So restart the UI after changing its code.

## Rules for every screen

- **No heavy imports at the top.** `app.py` loads every page at the start. pandas, Altair, `chunkeval.analysis` and `chunkeval.qa` are imported inside the functions that need them, and the UI process never imports torch, ragas or weaviate for the Run screen or the system check. That is why `chunkeval status`, which loads torch, runs as a subprocess, and why the estimate's path is in `core/config.py`.
- **Everything outside a page goes through `runner.Services`** (the configs folder, the processes, the command, the status subprocess, the launcher), and in the system check through `system.World` (HTTP, subprocesses, secrets). Tests replace these two.
- **A problem costs its own section one line that names the file,** never the page, and never a false statement about another file.
- **Text the project didn't write is escaped** wherever Markdown is read: `questions.plain`, `saving.md`, `results.escape_markdown`.
- **The experiment is one choice for all screens** (`selector.py`), kept in the URL and in a session key of its own, because Streamlit drops a widget's state when a page doesn't draw it.

## Making an experiment

Two forms make one: Setup, and "Start a new experiment" after a refusal on the Run screen. Both go through `runner.check_new_name`, `runner.write_experiment` and, when they copy, `reuse.save_with_copy`.

- **Only new files.** A config is opened for creation only, and removed again when it can't be written in full or doesn't load. Nothing existing is edited.
- **The file holds the difference to `default.yaml`,** whatever experiment the form started from (`setup.overlay`). Only the fields the user changed are set, so a setting the form doesn't show stays as the source has it.
- **The data folder rule.** An experiment gets a folder of its own when a changed setting decides what is in it. `setup.NOT_BUILDING` lists the settings that don't, so a new setting counts by default. An own folder also means own vectors and collections, so a name that would share either with another config is refused.
- **Only the judge may be paid.** The UI asks to confirm a price only for `eval`, so the form refuses an experiment whose other models aren't on Ollama. An OpenAI judge needs a price above 0: at 0, `eval` would estimate $0 and the cap would never stop it.
- **The same subject gives the same prompt files, byte for byte.** The stages record a hash of each prompt file, so a later experiment on the same subject can reuse the questions. That is why the header of a filled template doesn't name the experiment.
- **What is copied is judged from the files, not from two configs.** Each part is taken only when its own record says it is what the new config would make, so what has no record, such as the study's kept questions, is left out. Copies are real files, never links, because stages append to them.
- **All or nothing.** The folder is filled under a hidden name, renamed, and only then is the config written. It is refused while a stage runs that writes what is copied, checked before the copy and again before the rename.
- **The save runs in a thread,** so that no click interrupts it, and every Save button of the session is off until it has ended.

## Running stages

- **A stage is a process of its own,** `python -m chunkeval.cli <stage> …` in its own session, with its output in a file and never a pipe. So it survives the browser, the UI and the terminal. Its launch record and console file are in `runs/<run_id>/ui/`.
- **When the buttons are off** (`runner.activity`): while anyone holds the lock, or while a process this UI started or stopped hasn't exited. The second rule is there because the lock can be free while the GPU isn't: after a stop, a request already sent to Ollama goes on, and the unload waits 60 s and then only warns.
- **The rule is checked again in `runner.launch`,** under a lock of its own, since two tabs can both have drawn an active button.
- **The registry of processes is a module global,** not `st.cache_resource`: "Clear cache" would empty that and turn the buttons on again.
- **Stop sends SIGINT and nothing else,** to the pid in the lock's details, after checking that it still holds the lock for this run. There is no force-kill.
- **"Accept the change and run again"** is offered only when the refusal is of the command this screen started, so nobody accepts a replacement for options they weren't shown. For `eval` it only estimates.
- **Configs can share a `run_id`,** and then share the launch records too. So `launch`, Accept and the paid run each check that the command is for the config on screen.

**Two rhythms.** The progress files and the lock are read every 2 seconds. `chunkeval status` takes about 7 s on the study, so it runs when an experiment is first shown, after a stage ends and on "Check again".

## The paid run

`chunkeval eval` never asks before it pays: it only refuses above `ragas.max_cost_usd`. So the confirmation is the UI's. These parts hold it together, and a change to one has to keep the others true:

1. **An estimate** is an `eval --dry-run` started from this screen. It ends `done` like a real run, so the screen tells them apart by `estimate.json`: `dry_run` is true, and `written` lies within the run's times (`runner.dry_run_estimate`).
2. **It is current** only while no other stage has started since, and the judge, its price and the cap are still the config's (`runner.current_estimate`, used by the page and by `launch`). The price and the cap need this check because the run's guard ignores them (`config.UNGUARDED`). What can't be told counts as not current. There is no age limit: the judge cache only grows, which lowers the cost.
3. **The button carries the amount,** and clicking it is the confirmation. It runs exactly the command that was estimated, whatever the options say now. Its key holds the estimate's `written` stamp, so a click on an old button can't start a run for a newer estimate.
4. **`launch` checks all of this again** and refuses any real `eval` that differs, also one with nothing to pay.
5. **The stage holds itself to the amount.** The command ends with `--confirmed-usd <amount>`, and `eval` refuses before any call when its own fresh estimate is more than a cent higher. This catches what the screen can't see: a Ragas upgrade, a changed judge prompt or a lost cache.

"0 calls to ask" means that the table is complete only when the estimate covered the whole table: no `--corpus`, no pilot (`runner.whole_table`).

**The warning for a new subject** (`labelling.eval_warning`) stands above the estimate and blocks nothing. It goes by the collection the prompt files name, so new documents under unchanged prompts count as the shipped subject.

## The finished study and locked stages

Decided by the user:

- **`full_data-v1.0` is read-only** (`runner.READ_ONLY_RUNS`, 2026-12-19). Every stage run on it is refused once, and `--accept-config` would replace its `config.yaml`, so the UI has no button for it, and writes nothing under its folder, not even `ui/`.
- **One exception** (2026-12-23): the hand labels, `qa_labels.csv`, a new file that no stage reads.
- **Another experiment can't write into the study's data** (2026-12-22). `runner.locked_reason` locks the stages that would, by the data folder, the vector cache or the collections, with paths resolved. [ui.md](ui.md#the-finished-study-is-read-only) has the table.
- **`retrieve` is the special case.** It replaces cached question vectors without asking when the query settings or the questions differ, and no data guard covers that. So it is locked only when it would replace the study's, for *any* embedder of the config, since the screen can choose each one.

The lock is the UI's alone; the command line is unchanged.

## Questions and labels

- **A passage is shown only from the text its question was made from.** Offsets into another text would mark the wrong words. So the document must have the hash `gen-qa` recorded, and `raw.jsonl` must still hold the question with the same offsets (`questions.Documents`).
- **Labelling is blind.** Until every question has a label, nothing in that view may tell whether the filter kept it: no scores, counts or agreement, and no file name that gives it away. That is why one function draws a question and another the filter's decision.
- **A label belongs to a question's corpus, id, question and answer,** not to its id alone: ids are used again when `gen-qa` makes the questions again.
- **Labels are hand work, so none is ever dropped.** A save reads the file again, changes its own row and replaces the file whole. A file that can't be trusted is never written.
- **A click counts for the question its button was drawn under,** and a click on another question within a second of a save is ignored: it is the second half of a double click.

## Results

- **Nothing is recomputed.** Every number is the report's own.
- **One report per draw.** `reports/latest` is a link that `chunkeval report` swaps, so it is resolved once, and everything is read from that folder.
- **A chunking method keeps its colour** for every metric and corpus. The dark theme has colours of its own, because the darkest blues of the report's figure can't be seen there.

## System check

- **It only reads,** never loads a model and never imports torch, which would take GPU memory itself. Starting the Weaviate container is the one thing it does, and that is no stage.
- **No key is ever shown,** nor a part, length or hash of one, and error texts are scrubbed of them.
- **The UI never puts `.env` into its environment** (`config.read_secrets`). The stages it starts would inherit the keys, and a key edited later in `.env` would lose against the inherited one.
- **It is drawn before the page,** so that a stopped Weaviate shows at once, also while the Run screen waits for `chunkeval status`.

## Known limits

- **A save belongs to one browser session.** After a reload, or in another tab, the page knows nothing of a running save. A second click that arrives before the script has reached the save cancels it, as with any button in Streamlit.
- **A `gen-qa` that stopped in the middle of a document** can't be told from its files, so the copy takes that document's questions as they are. Running `gen-qa` once in the new folder completes them.
- **Two tabs on one question:** the last label wins, its note included. A tab that is drawn again takes over the note the other one saved, unless its last click saved nothing.
- **"Start Weaviate" blocks its session** until Docker returns: about 2 s, up to 120 s when it has to download the image.
- **A number can differ by 0.001 from `report.md`,** very rarely: the tables hold 5 significant digits, and the screen rounds them again.
