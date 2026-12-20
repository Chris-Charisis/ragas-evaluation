"""Command-line entry point: one subcommand per stage, and `status` and `ui`.

Usage:  uv run chunkeval <command> [options] [--config configs/default.yaml] [-v]
   or:  uv run python -m chunkeval.cli <command> …
(`chunkeval` is the console script declared in pyproject.toml's [project.scripts].)
Examples:
        uv run chunkeval parse --corpus papers --limit 2      # smoke test on 2 PDFs
        uv run chunkeval parse                                # every corpus in the config
        uv run chunkeval status [--json]                      # which stages are done, stale or missing
        uv run --group ui chunkeval ui [--port 8501]          # the local web UI (docs/ui.md)

`status` is no stage and is not in STAGES: it only reads (status.py), so none of what follows happens for it.
`ui` is no stage either: it replaces this process with the Streamlit server (ui/app.py), reachable from this computer
only, and takes no lock, writes no log file, run folder or progress file and needs no secrets.

What every stage gets from here, so stage code doesn't repeat it:
  1. config validated, secrets checked for this stage (fail in the first second);
  2. the lock on <runs_dir>/.lock (core/lock.py), so only one stage runs at a time: a second one is
     refused at once, with the name of the one that runs, before it writes anything. Held until the
     stage and the unloading of its models are over, for every command;
  3. logging to the console and to runs/<run_id>/logs/<stage>_<timestamp>.log, and the stage's progress and how it
     ended in runs/<run_id>/stages/<stage>.json (core/progress.py), from right after the log file opens;
  4. two guards, both checked before anything is written, and cleared together by --accept-config. One refusal
     names every change, so nobody accepts a replacement they weren't shown (exit code 1, no traceback):
       - the run's: a setting that can change a result differs from what the run recorded before
         (config.check_config; not for remove-corpus, which is no part of a run, nor export-ragas, which only
         reads one);
       - the data folder's, for the stages whose output every run_id with this data dir shares (`parse`,
         `chunk`, `embed`, `filter-qa`: `Stage.data_guard`, core/data_record.py): the settings that built
         the output there differ from this config's, or nothing recorded them;
  5. the resolved config saved to runs/<run_id>/config.yaml (what this run actually used), only when
     both guards let the stage go on;
  6. for stages with local LLM roles: `check_ollama` on the stage's own models before, and those
     models unloaded after (even when the stage fails), so the GPU is free for the next stage;
  7. the stage's `run(cfg, secrets, **options)`, timed.

Adding a stage option: register it in OPTIONS, list it in the stage's `options`, and add the
keyword argument (same name) to that stage's `run`. tests/test_cli.py checks that they match.

Uses stdlib argparse so it works before any new dependency is installed.
"""
from __future__ import annotations

import argparse
import importlib
import json
import importlib.util
import logging
import math
import os
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Callable

from chunkeval.core import config, data_record, progress
from chunkeval.core.lock import StageRunning, stage_lock
from chunkeval.core.schema import REPO_ROOT, Config
from chunkeval.core.store import run_dir

log = logging.getLogger("chunkeval")


@dataclass(frozen=True)
class Stage:
    help: str
    targets: tuple[str, ...]          # "module:function", called in this order
    options: tuple[str, ...] = ()     # keys of OPTIONS this stage accepts
    # False for a command that is no part of a run (remove-corpus) or only reads its results
    # (export-ragas): it must not overwrite the config.yaml a finished run recorded.
    saves_config: bool = True
    # "module:function" of the guard on what this stage replaces in the data folder (core/data_record.py): called
    # like `run`, with (cfg, secrets, **options), it returns the `DataChange`s this call would make, writing
    # nothing. None for a stage that writes nothing there that another run_id's settings could have decided.
    data_guard: str | None = None


STAGES: dict[str, Stage] = {
    "parse": Stage("Stage 1: PDFs -> CanonicalDoc JSON (Docling)",
                   ("chunkeval.corpus.parsing:run",), ("corpora", "limit"),
                   data_guard="chunkeval.corpus.parsing:data_changes"),
    "audit": Stage("Stage 1b: audit the parsed corpus before chunking (OCR, body, titles, garbled text, "
                   "languages, duplicates, size); flags only, changes nothing",
                   ("chunkeval.corpus.audit:run",), ("corpora",)),
    # No --limit: its chunk files are the ones a full run writes, so a limited run would replace them.
    # A smoke test on a few documents uses configs/smoke.yaml, a data dir of its own.
    "chunk": Stage("Stage 2: CanonicalDoc -> chunks for every (method, overlap) + size stats",
                   ("chunkeval.corpus.chunking:run",), ("corpora",),
                   data_guard="chunkeval.corpus.chunking:data_changes"),
    "embed": Stage("Stage 2b: embed chunks with bge-m3 (primary) and Qwen3-Embedding (secondary), cached (GPU)",
                   ("chunkeval.corpus.embedding:run",), ("corpora", "embedders"),
                   data_guard="chunkeval.corpus.embedding:data_changes"),
    "index": Stage("Stage 3: load chunks + both named vectors into the v2 Weaviate collections",
                   ("chunkeval.corpus.indexing:run",), ("corpora", "limit", "recreate")),
    "gen-qa": Stage("Stage 4: generate Q-A pairs with located evidence spans",
                    ("chunkeval.qa.generation:run",), ("corpora", "limit", "recreate")),
    "filter-qa": Stage("Stage 5: deterministic checks + critic + dedup + final sample",
                       ("chunkeval.qa.filtering:run",), ("corpora",),
                       data_guard="chunkeval.qa.filtering:data_changes"),
    "retrieve": Stage("Stage 6: top-k retrieval per question, collection and embedder + span metrics",
                      ("chunkeval.evaluation.retrieval:run", "chunkeval.evaluation.retrieval_metrics:run"),
                      ("corpora", "embedders")),
    "answer": Stage("Stage 7: RAG answers from the retrieved chunks and the gold passage (fixed generator)",
                    ("chunkeval.evaluation.answering:run",), ("corpora",)),
    "eval": Stage("Stage 8: Ragas metrics (OpenAI judge, cost-capped) + judge-free text metrics per question and setup",
                  ("chunkeval.evaluation.ragas_eval:run",), ("corpora", "pilot", "dry_run", "confirmed_usd")),
    "report": Stage("Stage 9: tables with bootstrap CIs, paired diffs, breakdowns",
                    ("chunkeval.analysis:run",)),
    # Reads a run's answers and writes a file next to its Ragas table: it changes no result, so it leaves
    # the config.yaml the run recorded alone, also for a finished run that newer code's config differs from.
    "export-ragas": Stage("Write what `eval` hands Ragas per row (question, retrieved contexts, RAG answer, gold "
                          "answer) to runs/<run_id>/ragas/inputs.jsonl; asks nothing",
                          ("chunkeval.evaluation.ragas_eval:export_inputs",), ("corpora",), saves_config=False),
    "remove-corpus": Stage("Remove a corpus for good: everything the stages made from it in the data dir and "
                           "Weaviate (not its PDFs, the configs, runs/ or the shared caches). Lists it; removes "
                           "with --yes", ("chunkeval.corpus.removal:run",), ("corpus", "yes"), saves_config=False),
}


def _usd(text: str) -> float:
    """An amount in USD: finite and >= 0. NaN and inf are refused here, since `cost > nan` is False and would pass."""
    try:
        value = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"not a number: {text!r}") from None
    if not math.isfinite(value) or value < 0:
        raise argparse.ArgumentTypeError(f"must be a finite amount >= 0, got {text}")
    return value


def _positive_int(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be >= 1, got {value}")
    return value


# Option name = keyword argument of the stage's `run`.
OPTIONS: dict[str, Callable[[argparse.ArgumentParser], Any]] = {
    "corpora": lambda p: p.add_argument(
        "--corpus", dest="corpora", action="append", metavar="NAME",
        help="only this corpus (repeatable); default: every corpus in the config"),
    "limit": lambda p: p.add_argument(
        "--limit", type=_positive_int, metavar="N",
        help="smoke test: only the first N documents per corpus"),
    "embedders": lambda p: p.add_argument(
        "--embedder", dest="embedders", action="append", metavar="NAME",
        help="only this embedder (repeatable); default: embed: embedding.primary, then embedding.secondary; "
             "retrieve: retrieval.embedders"),
    "recreate": lambda p: p.add_argument(
        "--recreate", action="store_true",
        help="delete what this stage built before and build it again; default: reuse what is up to "
             "date, refuse what is stale (index: the selected collections; gen-qa: the Q-A records of "
             "the selected corpora)"),
    "pilot": lambda p: p.add_argument(
        "--pilot", type=_positive_int, metavar="N",
        help="only the first N questions of each corpus's Ragas sample, to measure the cost per question; "
             "a later full run reuses what the pilot paid for"),
    "dry_run": lambda p: p.add_argument(
        "--dry-run", action="store_true",
        help="estimate the judge's cost of everything not cached yet, save the estimate to "
             "runs/<run_id>/ragas/estimate.json, then stop: no API call, no scores written"),
    "confirmed_usd": lambda p: p.add_argument(
        "--confirmed-usd", type=_usd, metavar="USD",
        help="the amount the user confirmed: refuse before any judge call when the fresh estimate is above it by "
             "more than $0.01 (the UI passes the amount it showed); default: no check besides ragas.max_cost_usd"),
    "corpus": lambda p: p.add_argument(
        "corpus", metavar="CORPUS", help="the corpus to remove; it must be out of every config's paths.corpora"),
    "yes": lambda p: p.add_argument(
        "--yes", action="store_true", help="remove; without it, only list what would be removed"),
}


STATUS_HELP = ("Whether each stage's output is missing, partial, up to date, stale or unknown, judged against the "
               "files on disk now. Only reads: it writes nothing, takes no lock (so it works while a stage runs) "
               "and needs no secrets")

UI_HELP = ("The local web UI: run and stop the stages from the browser. Serves 127.0.0.1 only, with Streamlit's "
           "telemetry off. Needs the `ui` dependency group: uv run --group ui chunkeval ui. No stage: it takes no "
           "lock and writes nothing")
UI_NEEDS = "the UI needs streamlit: start it with `uv run --group ui chunkeval ui`"
UI_ADDRESS = "127.0.0.1"


def build_parser() -> argparse.ArgumentParser:
    # Options every stage has; `parents=` puts them after the subcommand: `chunkeval parse -v`.
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--config", default="configs/default.yaml",
                        help="experiment config, relative to the repo root (default: %(default)s)")
    common.add_argument("-v", "--verbose", action="store_true", help="debug logging")

    parser = argparse.ArgumentParser(prog="chunkeval", description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True, metavar="command")
    for name, stage in STAGES.items():
        p = sub.add_parser(name, help=stage.help, description=stage.help, parents=[common])
        for option in stage.options:
            OPTIONS[option](p)
        if stage.saves_config:
            p.add_argument("--accept-config", action="store_true",
                           help="go ahead although the config differs from the one this run_id recorded "
                                "(runs/<run_id>/config.yaml; the old one is kept in config_history/), or, for "
                                "parse, chunk, embed and filter-qa, from the settings that built the output in "
                                "the data folder (or nothing recorded them): that output is replaced. Default: "
                                "refuse, so no stage replaces results under other settings unnoticed. "
                                "For a new experiment, bump run_id and give it a data folder of its own "
                                "(paths.data_dir) instead")
    p = sub.add_parser("status", help=STATUS_HELP, description=STATUS_HELP, parents=[common])
    p.add_argument("--json", action="store_true",
                   help="print one JSON object (what the UI reads) instead of the text")
    p = sub.add_parser("ui", help=UI_HELP, description=UI_HELP, parents=[common])
    p.add_argument("--port", type=int, default=8501, help="the port to listen on (default: %(default)s)")
    return parser


def stage_options(stage: Stage, args: argparse.Namespace, cfg: Config) -> dict[str, Any]:
    """The keyword arguments for the stage's `run`, with defaults filled from the config."""
    options = {name: getattr(args, name) for name in stage.options}
    if "corpora" in options:
        # dict.fromkeys: drop repeats, keep the order given.
        corpora = list(dict.fromkeys(options["corpora"] or cfg.paths.corpora))
        unknown = [c for c in corpora if c not in cfg.paths.corpora]
        if unknown:
            raise SystemExit(f"unknown corpus {unknown}; configured: {list(cfg.paths.corpora)}")
        options["corpora"] = corpora
    if "embedders" in options:
        # embed: every model; retrieve: the named vectors the config queries
        default = (cfg.retrieval.embedders if args.command == "retrieve"
                   else [cfg.embedding.primary, *cfg.embedding.secondary])
        embedders = list(dict.fromkeys(options["embedders"] or default))
        unknown = [e for e in embedders if e not in cfg.embedding.models]
        if unknown:
            raise SystemExit(f"unknown embedder {unknown}; configured: {list(cfg.embedding.models)}")
        options["embedders"] = embedders
    return options


def _import(target: str) -> Callable[..., Any]:
    module, _, function = target.partition(":")
    return getattr(importlib.import_module(module), function)


def resolve(target: str) -> Callable[..., None]:
    """Import "package.module:function" now — not at start-up, so e.g. `chunk` never loads
    docling, openai or ragas."""
    return _import(target)


def load_data_guard(stage: Stage) -> Callable[..., list[data_record.DataChange]] | None:
    """The stage's guard on the data folder (`Stage.data_guard`), or None. Imported on its own, not through
    `resolve`: the tests replace `resolve` with fakes of the stage functions, and the guard must stay the real one."""
    return _import(stage.data_guard) if stage.data_guard else None


def ollama_models(command: str, cfg: Config) -> list[str]:
    """Local models this stage's LLM roles use (deduplicated; empty for non-LLM stages)."""
    roles = config.STAGE_LLM_ROLES.get(command, [])
    return list(dict.fromkeys(getattr(cfg.llm, r).model for r in roles if getattr(cfg.llm, r).provider == "ollama"))


LOG_FORMAT = "%(asctime)s %(levelname)-7s %(name)s: %(message)s"


def setup_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(format=LOG_FORMAT, datefmt="%H:%M:%S")
    logging.getLogger().setLevel(level)        # also when basicConfig was a no-op (handlers existed)
    # The HTTP clients log every request at INFO: thousands of lines in an LLM stage.
    for noisy in ("httpx", "httpcore", "openai", "urllib3"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def add_log_file(cfg: Config, command: str) -> logging.FileHandler:
    path = run_dir(cfg, "logs") / f"{command}_{datetime.now():%Y%m%d-%H%M%S}.log"
    handler = logging.FileHandler(path, encoding="utf-8")
    handler.setFormatter(logging.Formatter(LOG_FORMAT, datefmt="%Y-%m-%d %H:%M:%S"))
    logging.getLogger().addHandler(handler)
    return handler


def close_log_file(handler: logging.FileHandler) -> None:
    logging.getLogger().removeHandler(handler)
    handler.close()


def _elapsed(start: float) -> str:
    return progress.format_duration(time.monotonic() - start)


def status_command(args: argparse.Namespace) -> None:
    """`chunkeval status`: print the report (status.py), as JSON with --json. It only reads: no lock, no
    secrets required, no run folder, log file, progress file or config.yaml. Exit code 0 whatever the states;
    a config that can't be loaded fails as it does for a stage. `status` is imported here, not at start-up: it
    imports the stage modules."""
    from chunkeval import status

    cfg = config.load_config(args.config)
    secrets = config.load_secrets()
    try:
        report = status.collect(cfg, secrets, args.config)
    except KeyboardInterrupt:
        raise SystemExit(130) from None
    print(json.dumps(report, indent=2) if args.json else status.render(report))


def ui_command(args: argparse.Namespace) -> None:
    """`chunkeval ui`: replace this process with the Streamlit server running ui/app.py, on 127.0.0.1 only, with
    telemetry (and the email prompt, which would wait for a keyboard) off, and without Streamlit's Deploy button and
    developer menu (a local tool: "Clear cache" there would also empty what the UI keeps) and with the file watcher
    off (an edit under ui/ would make Streamlit import the modules again, with an empty registry of the processes the
    UI started: restart `chunkeval ui` after changing its code). The config goes to the app after `--`.
    No stage: no lock, secrets, log file, run folder or progress file. Without streamlit it says how to start it
    and exits with code 1."""
    if importlib.util.find_spec("streamlit") is None:
        print(UI_NEEDS, file=sys.stderr)
        raise SystemExit(1)
    app = REPO_ROOT / "src" / "chunkeval" / "ui" / "app.py"
    command = [sys.executable, "-m", "streamlit", "run", str(app),
               "--server.address", UI_ADDRESS, "--server.port", str(args.port),
               "--browser.gatherUsageStats", "false", "--server.showEmailPrompt", "false",
               "--client.toolbarMode", "minimal", "--server.fileWatcherType", "none",
               "--", "--config", args.config]
    os.execv(command[0], command)


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    setup_logging(args.verbose)
    if args.command == "status":
        status_command(args)
        return
    if args.command == "ui":
        ui_command(args)
        return
    stage = STAGES[args.command]

    # 1. Everything that can fail fast, before any work.
    cfg = config.load_config(args.config)
    secrets = config.load_secrets()
    config.require_secrets(args.command, cfg, secrets)
    options = stage_options(stage, args, cfg)
    functions = [resolve(target) for target in stage.targets]
    guard = load_data_guard(stage)

    # 2. One stage at a time, from here until the stage and the unloading of its models are over.
    # A refusal goes to the console only: nothing has been written yet, and it must stay so (it
    # would leave a run folder, a log file or, with --accept-config, a changed record behind).
    try:
        with stage_lock(cfg, args.command):
            run_stage(args, stage, cfg, secrets, options, functions, guard)
    except StageRunning as e:
        log.error("%s", e)
        raise SystemExit(1) from None


def refusal_text(cfg: Config, command: str, run_diff: config.ConfigDiff | None,
                 data: list[data_record.DataChange]) -> str | None:
    """Why the stage can't go on without --accept-config, or None. One text for both guards, so that the
    one --accept-config that clears them never accepts a replacement the user wasn't shown."""
    run_changed = run_diff is not None and bool(run_diff.changed)
    if not run_changed and not data:
        return None
    if not data:
        return config.run_changes_text(cfg, run_diff) + config.RUN_WAYS_ON
    text = config.run_changes_text(cfg, run_diff) if run_changed else ""
    return text + data_record.changes_text(data) + data_record.ways_on(command, data, run_changed)


def run_stage(args: argparse.Namespace, stage: Stage, cfg: Config, secrets: config.Secrets,
              options: dict[str, Any], functions: list[Callable[..., None]],
              guard: Callable[..., list[data_record.DataChange]] | None = None) -> None:
    """Steps 3.–7.: what `main` does for a stage once it holds the lock."""
    # 3.–5. Keep a log file, and track the stage from here on (runs/<run_id>/stages/<stage>.json): every way
    # out below says how it ended. Check both guards, writing nothing else: what the run recorded, and what built the
    # output in the data folder. Refused, before any work, when either differs and there is no
    # --accept-config (the refusal is in the log too, and names both). Only then record what this run used,
    # so a refused new experiment leaves no config.yaml behind, which would make the run's guard refuse the
    # corrected config, the one with a data folder of its own.
    file_handler = add_log_file(cfg, args.command)
    with progress.track(cfg, args.command, file_handler.baseFilename) as tracker:
        try:
            run_diff = config.check_config(cfg) if stage.saves_config else None
            data = guard(cfg, secrets, **options) if guard else []
            refusal = refusal_text(cfg, args.command, run_diff, data)
        except data_record.CheckFailed as e:
            log.error("%s", e)
            tracker.end("failed", progress.error_text(e))
            close_log_file(file_handler)
            raise SystemExit(1) from None
        except KeyboardInterrupt:
            log.warning("stage %s interrupted while checking the settings", args.command)
            tracker.end("stopped")
            close_log_file(file_handler)
            raise SystemExit(130) from None
        except Exception as e:
            log.exception("stage %s: the check of the settings failed", args.command)
            tracker.end("failed", progress.error_text(e))
            close_log_file(file_handler)
            raise SystemExit(1) from None
        if refusal and not args.accept_config:
            log.error("%s", refusal)
            tracker.end("refused", refusal)
            close_log_file(file_handler)
            raise SystemExit(1)
        data_record.warn_accepted(data)
        saved = (config.write_config(cfg, run_diff) if stage.saves_config
                 else "(not saved: no part of a run)")
        log.info("stage %s | run_id %s | options %s | config saved to %s",
                 args.command, cfg.run_id, options, saved)

        # 6.–7. Preflight, run, always free the GPU.
        models = ollama_models(args.command, cfg)
        start = time.monotonic()
        try:
            if models:
                from chunkeval.core.llm import check_ollama
                check_ollama(cfg, secrets.ollama_base_url, config.STAGE_LLM_ROLES[args.command])
            for function in functions:
                function(cfg, secrets, **options)
        except KeyboardInterrupt:
            log.warning("stage %s interrupted after %s", args.command, _elapsed(start))
            tracker.end("stopped")
            raise SystemExit(130) from None        # the usual exit code for Ctrl+C
        except Exception as e:
            # The traceback goes to the console AND the log file, once; then a plain exit code 1.
            log.exception("stage %s failed after %s", args.command, _elapsed(start))
            tracker.end("failed", progress.error_text(e))
            raise SystemExit(1) from None
        else:
            log.info("stage %s done in %s", args.command, _elapsed(start))
            tracker.end("done")
        finally:
            if models:
                from chunkeval.core.llm import unload_ollama_model
                for model in models:
                    try:
                        unload_ollama_model(secrets.ollama_base_url, model)
                    except Exception as e:         # never hide the stage's own error behind this one
                        log.warning("could not unload %s: %s", model, e)
            close_log_file(file_handler)


if __name__ == "__main__":
    main()
