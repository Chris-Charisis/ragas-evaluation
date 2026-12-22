# The UI

A web page on this computer to run the pipeline's stages, stop them and read the results. One person, one computer: no login and no queue. Built so far: the Run screen, with the paid evaluation, the Results screen, and the system check in the sidebar; the plan's other screens (Setup, Questions) aren't built yet ([ui-addition-plan.md](ui-addition-plan.md)).

```bash
uv run --group ui chunkeval ui [--config configs/default.yaml] [--port 8501]
```
It starts Streamlit on `127.0.0.1` only, with its telemetry and the email prompt off, its file watcher off (restart the UI after changing its code: a re-import would empty the registry of started processes) and in `minimal` toolbar mode (no Deploy button and no developer menu: this tool stays on this computer, and the menu's "Clear cache" has no business here), and opens the page in the browser. `--config` is the experiment shown first. Without Streamlit installed it says so in one line and exits with code 1; `uv sync` installs it, since the `dev` group includes the `ui` group. `chunkeval ui` is no stage: it takes no lock, writes no log, run folder or progress file, and needs no secrets.

## The Run screen

**The experiment.** The selector lists every `configs/*.yaml` as `<run_id> (<file>)`, and keeps the choice in the URL (`?config=<file>`), so a reload keeps it. The Run and Results screens share it (`ui/selector.py`): Run → Results → Run keeps the experiment. A change of page clears the URL's parameters, and Streamlit drops a widget's state when a run doesn't draw it, so the choice is also kept in a plain session key that the selector is set from. A config that fails to load shows its error and nothing else.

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

## The Results screen

The selected experiment's newest report, `runs/<run_id>/reports/latest`, without opening the files. It **only reads**: it writes nothing, creates no folder, starts no stage and recomputes nothing, so every number is one of the report's ([report.md](report.md)). It works the same for the finished study.

**One report per draw.** `reports/latest` is a link that `chunkeval report` swaps. The page resolves it once per run of the script and reads everything from that folder, so it never mixes two reports. A file that is missing or can't be read costs its own section one line that names it, never the page.

The first time, the screen takes a few seconds: it loads the analysis modules (weaviate, matplotlib, scipy), which are imported only then, so that starting the UI and opening the Run screen don't pay for them.

From the top:
- **The experiment**, the same selector as on the Run screen.
- **No report:** one line says so (the link doesn't exist, or points to a folder that is gone) and to run `report` on the Run screen. For a run the UI only reads (the finished study, `full_data-v1.0`, which the default config names), where the Run screen has no button, it says instead that the report isn't on this computer.
- **The report:** its folder's name, when it was generated (`run_record.json`) and its path.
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

**Which config.** The experiment selected on the Run or Results screen (the selector's `st.session_state["experiment"]`, else the kept choice), else the one the page shows first (the `?config=` of the URL, the `--config` of `chunkeval ui`, `default.yaml`). A caption names it with its run_id. When it can't be loaded the panel says so, and still shows the GPU and which keys are set; the lines that need the config (Weaviate's host and port, the Ollama models, which keys are needed) say they can't be checked.

**What each check does.** All are read-only, with about 2 s per request (a service that is down on this machine refuses at once), and a service's further requests are skipped once its first one fails. A check that raises is shown as that check's problem, never as an error of the page.
- **Weaviate**, plain HTTP to the config's `weaviate.host` and `port`, without importing the client: `GET /v1/.well-known/ready` (no key needed) says whether it answers, and 503 means it is starting. Then, when `WEAVIATE_API_KEY` is set, `GET /v1/meta` with the key in the `Authorization` header gives the version and whether the key is accepted. A 401 says the container started with another key: restart it with `docker compose up -d` after changing `.env` (as `indexing.connect` does). No key is a problem that names the stages that need it (`index`, `retrieve`).
- **Start Weaviate.** A button, shown only when Weaviate doesn't answer, the config's host is this machine (`localhost`, `127.0.0.1`, `::1`) and `docker` is on PATH; otherwise the line says how to start it (`docker compose up -d` in the repo root, or that it runs on another machine). It runs `docker compose up -d weaviate` in the repo root, with a 120 s timeout and its output captured. On a failure (non-zero exit, timeout, docker can't run) the panel shows the last lines of the output (Compose itself says "set WEAVIATE_API_KEY in .env" when the key is missing). On success it says Weaviate takes a few seconds to answer and that the Run screen's `index` and `retrieve` states update on its "Check again": nothing reruns `chunkeval status` by itself. That message is believed for 60 s: if Weaviate still doesn't answer after that (the container started and died again), the panel says so and points to `docker compose logs weaviate`, and the button is there to try again. **The click blocks the session** until docker returns (about 2 s with the image pulled, up to the 120 s timeout on a first pull), because it runs in the script's own thread: the Run screen's live part and a click on Stop wait until then. Docker's output is scrubbed of the keys' values like every other text here. Starting Weaviate is not a stage: no lock, no busy rule, and it is offered also while a stage runs and for the finished study (it changes none of its files). There is no stop button, and Ollama has no start button (it is a systemd service that needs sudo).
- **Ollama**, from `OLLAMA_BASE_URL` (shown: it is not a secret): `GET /api/version`, `/api/tags` (pulled) and `/api/ps` (loaded now). For each LLM role of the config on Ollama it says whether the model is pulled (an untagged name is matched as `:latest`) and, if not, `ollama pull <model>`. The models loaded now are listed with the share on the GPU (`size_vram` of `size`). A URL that isn't set, or a server that doesn't answer, is down when a role of this config uses Ollama and not needed otherwise. A server that answers with another status than 200 (something else on the port, or a failing Ollama) is not called unreachable: the line says it answered HTTP <status> to that request (a problem when a role uses Ollama). URLs are shown as code, so the page doesn't turn them into links. **It never loads a model and never POSTs**: `llm.check_ollama` loads each model into the GPU, which a running stage may be using.
- **GPU**, from `nvidia-smi --query-gpu=name,memory.used,memory.total` (5 s timeout): one line per GPU with used, total and free. A missing, failing or unreadable `nvidia-smi` is down, with the reason. The UI never imports torch: a CUDA context would itself take GPU memory.
- **Keys**: one line each for `OPENAI_API_KEY`, `WEAVIATE_API_KEY` and `HF_TOKEN`, set or not set; for one that isn't, the stages of this config that need it (`config.needed_secrets`, which `require_secrets` uses too). The state is ok when every needed key is set; `HF_TOKEN` is optional (the models are public). **Never a value, a prefix, a length or a hash of a key**: not on the page, not in an error text (which is scrubbed of the values), not in a repr. The Weaviate key is used only in the request's header. No call is made to OpenAI to validate its key.

**The UI's environment stays as it was.** The keys come from `config.read_secrets`, which returns what `load_secrets` would (the same file, a variable already in the environment, even an empty one, wins over `.env`, and a `${VAR}` inside `.env` refers to the environment's value first, as `load_dotenv(override=False)` resolves it) without copying `.env` into `os.environ`. `load_secrets` does copy it, so every stage the UI started afterwards would inherit those keys, and a key edited in `.env` later would lose against the copy in their environment (a variable already set wins over `.env`). The UI process loads no `.env`, as before.

## Code

`ui/runner.py` has the logic and never imports Streamlit (nor ragas: the estimate's path is `config.estimate_path`); `ui/run_page.py` draws; `ui/selector.py` is the experiment selector of both screens; `ui/app.py` is the Streamlit entry (`st.navigation`, where a later screen adds its page, and below it in the sidebar the system panel). The Results screen is the same split: `ui/results.py` reads the report and works out names, order, colours and the charts' data without Streamlit; `ui/results_page.py` draws it, with Altair (which Streamlit ships). Neither imports `chunkeval.analysis`, pandas or Altair at the top, since `app.py` loads both pages at the start. The page reaches everything outside itself through `runner.Services` (the configs folder, the registry, the command prefix, the status subprocess, the launcher; `start` passes the estimate's `written` stamp to `launch` for a real `eval` only), which is how the tests replace them. The system check is the same split: `ui/system.py` has the checks and the Weaviate start and never imports Streamlit, weaviate, torch or ragas; `ui/system_panel.py` draws them in `with st.sidebar:` (a fragment can't call `st.sidebar` itself). It reaches HTTP, subprocesses (nvidia-smi, docker), the secrets and `shutil.which` through `system.World`, which a test replaces. Tests: [testing.md](testing.md).
