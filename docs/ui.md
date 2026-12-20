# The UI

A web page on this computer to run the pipeline's stages and stop them. One person, one computer: no login, no queue, no other screens yet (the plan: [ui-addition-plan.md](ui-addition-plan.md)). Built so far: the Run screen, with the paid evaluation.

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
- "Options": only the options the stage has (`cli.STAGES[stage].options`) that the screen offers. `corpora` and `embedders` are multiselects (none: all, or the stage's default), `limit` and `pilot` (`eval` only) are optional numbers, `recreate` is a checkbox, each with the CLI's help. Not offered: `corpus` and `yes` (`remove-corpus` stays on the command line).

At the top: how the config differs from the one the run recorded, and `chunkeval status`'s warnings.

**Refreshing.** The progress files and the lock are read every 2 seconds. `chunkeval status` is slower (about 7 s on the finished study, since it loads torch), so it runs, as a subprocess, when an experiment is first shown, after a stage ends (one started here or one seen running: the kept result of every experiment of that run is dropped, also one that isn't on screen, and fetched when it is shown again), and on "Check again". When it fails, its stderr is shown and the rows still show what the progress files say.

### Starting a stage

"Run" starts `python -m chunkeval.cli <stage> --config <file> <options>`:
- in a **session of its own** (`start_new_session`), so closing the browser, the UI or its terminal doesn't stop it;
- with stdin from `/dev/null` and stdout and stderr in a file, never a pipe, which would break the stage when the UI is gone;
- from the repo root, with `PYTHONUNBUFFERED=1`.

Two files per stage under `runs/<run_id>/ui/`: `<stage>.console.log`, replaced at each start, and `<stage>.json`, the launch record (`argv`, `options`, `pid`, `started`).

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

   Next to it: what the estimate covers (its corpora, and the pilot or "the whole sample"), that the run covers exactly that whatever the options say now, the number of calls, the cap and when it was made, and that the bill can differ from the estimate while the stage stops asking at the cap and keeps what it paid for. **Over the cap** (`over_cap`): no run button, as the stage would refuse; the warning stays. **0 calls to ask** means every judge call of what was estimated is cached and running `eval` pays nothing. Only when the estimate covers the whole table (no `--corpus` in the dry run, no pilot, at least one row) does the screen add that the table is complete: that is the full check `chunkeval status` doesn't make, since it probes one row per setup. A pilot covers its questions only, and with `--corpus` the other corpora come from the cache alone and are left out of the table when a call is missing, so then the screen says only that this part is cached.

**A dry run ends `done` like a real one**, so the screen tells them apart: `eval`'s last record counts as an estimate when `runs/<run_id>/ragas/estimate.json` says `"dry_run": true` and its `written` lies between the record's `started` and `ended`. It is shown as "Estimate, nothing was judged", with the cost, the calls and the cap, and the last-run line says "estimate only (dry run)". An estimate written outside that window (an earlier dry run) doesn't relabel the record, and a real run's `done` stays `done`.

**When an estimate is current** (`runner.current_estimate`, one function for the page and for `launch`): all of these hold, and when one doesn't there is no run button and the row says which failed. It says to estimate again only where an estimate exists but can't be run from; with none yet ("there is no estimate yet") or after a real run ("estimating is only needed to run eval again") it doesn't push toward one. A real run is claimed only when estimate.json is readable and says `"dry_run": false`; after a done dry run whose estimate.json is missing or can't be read, the row says that and to estimate again:
- a. `eval`'s last progress record is a dry run's (the window above);
- b. that dry run was started from this screen: the launch record exists, its pid is the record's, and its argv has `--dry-run`. An estimate made in a terminal gets no run button, since the command it covered isn't known here;
- c. no stage of any run has started since the dry run ended: no progress record under `<runs_dir>/*/stages/`, but `eval`'s own of this run, has a `started` at or after the dry run's `ended` (to the second, so the same second counts; a refused stage counts too). A record that can't be read, or has no readable `started`, counts as "can't tell", so the estimate isn't current;
- d. the estimate's `judge`, `price_per_mtok` and `max_cost_usd` are the config's now (`config.judge_price`, the one price rule, which lives in `core/config.py` so the UI needn't import ragas). `ragas.prices` and `ragas.max_cost_usd` are in `config.UNGUARDED`, so the stage's run guard wouldn't refuse a paid run after they change;
- A record whose time can't be compared with the dry run's (one with a time zone offset, next to the screen's local times) is "can't tell" too, and so is an estimate whose times can't be compared with its record's: that is "not an estimate", never an error of the page.
- there is **no age limit**: the above cover what the screen can see (a config setting, a stage that ran), any other changed setting is refused by the stage's own run guard, and what it can't see (a code update, a lost judge cache) is caught by the stage itself, which compares its fresh estimate with the confirmed amount (above). The judge cache only grows otherwise, which lowers the cost.

**What the run is.** The dry run's launch argv without `--dry-run` and without `--accept-config`: exactly the corpora and pilot that were estimated, and never an `--accept-config` the user didn't click for this run. It ends with `--confirmed-usd <the estimate's cost_usd>`, the amount on the button (0 for the "nothing to pay" ones, which are launched the same way), and the launch record's options hold it too. The widgets are not read for it.

**The stage holds itself to that amount.** `eval --confirmed-usd USD` (a finite amount, 0 or more) makes `ragas_eval.run` refuse, after it has written `estimate.json` and before any judge call, when its own fresh estimate is above the amount by more than one cent (`ragas_eval.CONFIRM_MARGIN_USD`). It fails with a text naming both amounts and saying to estimate again, and nothing is paid. This catches what no file the screen reads shows: a code update that changes the Ragas version, `RAGAS_EVAL_VERSION` or a judge prompt (all part of every call's cache key), or a judge cache file that was lost. `ragas.max_cost_usd` stays the hard cap and is checked first. The button's key holds the estimate's `written` stamp, so a click on a button drawn for one estimate can't start a run for another, and the stamp is passed to `launch`. The button isn't drawn while the start buttons are off, or while a process started here has no progress record of its own yet (the old dry run isn't current then).

**`launch` checks it again** for any `eval` without `--dry-run`, under the same lock as the busy rule and before anything is written: it raises `EvalNotConfirmed` (a `StageBusy`, shown like one) unless the estimate is current, the argv is exactly the one above (so one with another amount than the button's, with none, or with two is refused too) and the stamp is the current estimate's. A refusal writes no console file or launch record and starts no process. This holds for the "nothing to pay" buttons too: every real `eval` started from the UI needs a current estimate.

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
- **Accept the change and run again:** the same command as the refused start, with `--accept-config`. For `eval` it reads **"Accept the change and estimate again"** and never starts a paid run: the argv loses any `--confirmed-usd` and gets `--dry-run` when it lacks it (the new launch record's options lose the amount too, so they match the argv), and the amount is confirmed afterwards as above. It is offered only when the refused record's pid is the one in the stage's launch record, so nobody accepts a replacement for options other than the ones they were shown; otherwise the screen says to run the stage from here once more to get the choice.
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

`ui/runner.py` has the logic and never imports Streamlit (nor ragas: the estimate's path is `config.estimate_path`); `ui/run_page.py` draws; `ui/app.py` is the Streamlit entry (`st.navigation`, where a later screen adds its page). The page reaches everything outside itself through `runner.Services` (the configs folder, the registry, the command prefix, the status subprocess, the launcher; `start` passes the estimate's `written` stamp to `launch` for a real `eval` only), which is how the tests replace them. Tests: [testing.md](testing.md).
