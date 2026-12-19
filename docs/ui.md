# The UI

A web page on this computer to run the pipeline's stages and stop them. One person, one computer: no login, no queue, no other screens yet (the plan: [ui-addition-plan.md](ui-addition-plan.md)). Built so far: the Run screen.

```bash
uv run --group ui chunkeval ui [--config configs/default.yaml] [--port 8501]
```
It starts Streamlit on `127.0.0.1` only, with its telemetry and the email prompt off, its file watcher off (restart the UI after changing its code: a re-import would empty the registry of started processes) and in `minimal` toolbar mode (no Deploy button and no developer menu: this tool stays on this computer, and the menu's "Clear cache" has no business here), and opens the page in the browser. `--config` is the experiment shown first. Without Streamlit installed it says so in one line and exits with code 1; `uv sync` installs it, since the `dev` group includes the `ui` group. `chunkeval ui` is no stage: it takes no lock, writes no log, run folder or progress file, and needs no secrets.

## The Run screen

**The experiment.** The selector lists every `configs/*.yaml` as `<run_id> (<file>)`, and keeps the choice in the URL (`?config=<file>`), so a reload keeps it. A config that fails to load shows its error and nothing else.

**A row per stage** of `chunkeval status` (`parse` to `report`; `export-ragas` and `remove-corpus` stay on the command line):
- its state and summary, and under them the detail lines `chunkeval status` gives, which is where an `unknown` says why (on `full_data-v1.0`, `chunk` and `filter-qa` are `unknown`: their outputs predate the records that say how they were made);
- the last run, as `chunkeval status` words it;
- a stage started here shows "starting" until its process has a progress record of its own (at most 30 s). The stage's older record, and a refusal in it, are not current while the process lives without one, so the refusal's text and choices are hidden for as long as it does. After 30 s without a record the row says "running" with a line that none could be read: it wasn't written (the stage's progress file can't be written) or it can't be read (then the last-run line says so). "stopping …" wins over both;
- while it runs: a progress bar of done/total, the step's name and the time left, worked out as [progress](development.md#progress) defines it;
- "Show log": the tail of a log file. It is the stage's own log, except when the last start from this screen ended without a progress record of its own (the stage's record is an older one: another pid, started before the launch; a run from a terminal since the launch has a record that started after it, and is the stage's own again): a taken lock, a config error or a missing secret go only to the console, so then the screen shows the console file, and says so;
- "Options": only the options the stage has (`cli.STAGES[stage].options`) that the screen offers. `corpora` and `embedders` are multiselects (none: all, or the stage's default), `limit` is an optional number, `recreate` is a checkbox with the CLI's help. Not offered: `pilot` (paid, a later item), and `corpus` and `yes` (`remove-corpus` stays on the command line).

At the top: how the config differs from the one the run recorded, and `chunkeval status`'s warnings.

**Refreshing.** The progress files and the lock are read every 2 seconds. `chunkeval status` is slower (about 7 s on the finished study, since it loads torch), so it runs, as a subprocess, when an experiment is first shown, after a stage ends (one started here or one seen running: the kept result of every experiment of that run is dropped, also one that isn't on screen, and fetched when it is shown again), and on "Check again". When it fails, its stderr is shown and the rows still show what the progress files say.

### Starting a stage

"Run" starts `python -m chunkeval.cli <stage> --config <file> <options>`:
- in a **session of its own** (`start_new_session`), so closing the browser, the UI or its terminal doesn't stop it;
- with stdin from `/dev/null` and stdout and stderr in a file, never a pipe, which would break the stage when the UI is gone;
- from the repo root, with `PYTHONUNBUFFERED=1`.

Two files per stage under `runs/<run_id>/ui/`: `<stage>.console.log`, replaced at each start, and `<stage>.json`, the launch record (`argv`, `options`, `pid`, `started`).

**`eval` has no Run button.** "Estimate cost" runs `eval --dry-run` (with the corpora chosen), which asks and pays nothing. The paid run is a later item. A dry run ends `done` like a real one, so the screen tells them apart: `eval`'s last record counts as an estimate when `runs/<run_id>/ragas/estimate.json` says `"dry_run": true` and its `written` lies between the record's `started` and `ended`. It is then shown as "Estimate, nothing was judged", with the cost, the number of calls, the cap and a warning when it is over the cap, and the last-run line says "estimate only (dry run)". An estimate written outside that window (an earlier dry run) doesn't relabel the record, and a real run's `done` stays `done`.

### One stage at a time, and the GPU

Every start button is off while:
1. the lock (`runs/.lock`) is held by anyone, or
2. a process this UI started hasn't exited.

The page says which: "stage X of run Y is running", or "stopping: waiting for the process to exit".

**Why the second rule** (the decision of plan item 2.1): after SIGINT, `ChatLLM.chat_many` doesn't wait for the Ollama requests already sent, and the unload waits 60 s and then only warns. So the lock can be free while a request still uses the GPU, and the next stage would compete with it. The UI therefore waits for the process to exit, not only for the lock. The processes are kept in one registry for the whole server, a module global (`runner.REGISTRY`: it outlives reruns, closed tabs and Streamlit's "Clear cache", which would empty a `st.cache_resource`), and reaped as they end. A stage started in a terminal and stopped from here is waited for by its pid too, and its row keeps "stopping …" until then (the stage and run come from the lock's details at the Stop).

**The rule is checked again at launch**, under a lock around the check and the start (`runner.launch` raises `StageBusy`), not only when the page was drawn: two tabs, or a click before the buttons were disabled, can't start two stages, and the second can't empty the first's console file or replace its launch record. The process is in the registry before its launch record is written, so a record that can't be written (the page says so) never leaves a stage unwatched. A lock whose file can't be opened counts as held.

### Stop

A Stop button is in the row of the stage that holds the lock, when the lock's `run_id` is the selected experiment's; that includes a stage started in a terminal. It sends **SIGINT, and only SIGINT**, to the pid in the lock's details, after a fresh `lock.probe` confirms that this pid still holds the lock for this run. It never signals another pid, there is no confirmation and no force-kill. The stage handles it as Ctrl+C: it unloads its models and keeps what it finished. The row shows "stopping …" until the lock is free and the process has exited. When the lock's details can't be read, there is no Stop button, and the page says why.

### A refused stage

When a stage's last record is `refused`, its `error` (the guards' text, naming every change) is shown as it is, with two choices:
- **Accept the change and run again:** the same command as the refused start, with `--accept-config`. It is offered only when the refused record's pid is the one in the stage's launch record, so nobody accepts a replacement for options other than the ones they were shown; otherwise the screen says to run the stage from here once more to get the choice.
- **Start a new experiment:** a name and a checkbox, "a data folder of its own", on by default when the refused stage has a data guard (`parse`, `chunk`, `embed`, `filter-qa`). A new data folder starts empty, so every stage runs again from parse. It writes `configs/<name>.yaml`:
  ```yaml
  # Made by the UI from default.yaml.
  extends: default.yaml
  run_id: "<name>"
  paths:
    data_dir: "data/<name>"      # only with the checkbox
  ```
  The name starts with a letter and holds only letters, digits, `-`, `_` and `.`. It is refused when `configs/<name>.yaml`, `runs/<name>`, any config with that run_id, or (with the checkbox) `data/<name>` exists. A file is never overwritten, and one that doesn't pass `config.load_config` is removed again and its error shown. The selector then switches to the new experiment. Copying valid data into the new folder is a later item.

### The finished study is read-only

`full_data-v1.0` (`runner.READ_ONLY_RUNS`) is read-only, as decided by the user: every stage run on it is refused once, and `--accept-config` would replace its `config.yaml`, which changes the finished study's files. For a config with that `run_id` the screen has no Run, Estimate, Stop, Accept or New-experiment button and no option widgets, and says so at the top. Its states, details, last runs, progress and logs show as for any run, and the UI writes nothing under its folder (not even `ui/`; `launch` refuses it too). To work on something of your own, make a config in `configs/` with a new `run_id` and a data folder of its own ([configs for other experiments](development.md#configs-for-other-experiments)). Reading its results isn't affected. The rule goes by `run_id` only: a config written by hand with another `run_id` and `paths.data_dir: data` still gets the Run button, and Accept after a refusal or the Recreate option, for the stages that write into the study's data folder (the guards refuse first for `parse`, `chunk`, `embed` and `filter-qa`); see [future work](future-work.md#locking-the-stages-that-write-into-the-finished-studys-data-folder-ui).

## Code

`ui/runner.py` has the logic and never imports Streamlit (nor ragas: the estimate's path is `config.estimate_path`); `ui/run_page.py` draws; `ui/app.py` is the Streamlit entry (`st.navigation`, where a later screen adds its page). The page reaches everything outside itself through `runner.Services` (the configs folder, the registry, the command prefix, the status subprocess, the launcher), which is how the tests replace them. Tests: [testing.md](testing.md).
