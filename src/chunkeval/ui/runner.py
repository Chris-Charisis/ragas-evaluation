"""What the Run screen does, without Streamlit: list the experiments, start a stage in a process of its own, stop
it, say what is running, why a button is off and which stages are locked, find the log to show, and write the config
of a new experiment (the parts of that the Setup screen uses too).

Why a module of its own: everything here is testable with plain pytest (a real child process included), and
`run_page.py` only draws. It never imports streamlit, and it never imports `chunkeval.evaluation.ragas_eval` (that
imports ragas): the estimate's path is `config.estimate_path`.

How a stage is started (`launch`): `python -m chunkeval.cli <stage> --config <file> <options>` in a session of its
own (`start_new_session`), so closing the browser, the UI or its terminal doesn't stop it; stdin from /dev/null,
and stdout and stderr to a file, never a pipe, which would break the stage when the UI is gone. Two files per stage
under `<runs_dir>/<run_id>/ui/`: `<stage>.console.log`, replaced at each launch, and `<stage>.json`, the launch
record (argv, options, pid, time). The stage's own log and progress file are the stage's, as ever; the console
file is what shows a refusal that comes before them (a taken lock, a config or secrets error).

One stage at a time, and the GPU. Every start button is off while the lock is held by anyone (`lock.probe`) or while
a process this UI started hasn't exited (`Registry`). The second rule is the decision of plan item 2.1: after SIGINT
the lock can be free while a request to Ollama still uses the GPU (`ChatLLM.chat_many` doesn't wait for requests
already sent, and the unload waits 60 s and then only warns), so the UI waits for the process, not only for the lock.
A stage started in a terminal and stopped from here is waited for the same way (its pid), though it isn't our child.

Stop (`stop`) sends SIGINT, only SIGINT, to the pid in the lock's details after a fresh `lock.probe` says that pid
still holds the lock, for this run. It never signals anything else.

The finished study. A config with its `run_id` is read-only (`READ_ONLY_RUNS`): the UI writes nothing under its folder
but the hand labels of the Questions screen (`labelling.py`, qa_labels.csv). Another config can still write into
its data folder, its vector cache or its Weaviate collections, so those stages are locked for it (`locked_reason`):
the screen offers no button for them, and `launch` refuses them. `retrieve` writes there too, into the cached
question vectors, and is locked only when it would replace the study's.

One experiment's command. Configs can share a run_id, and with it the launch records, so `launch` refuses an argv
whose `--config` isn't the config it was asked to start a stage of.

The paid stage, `eval` (plan item 2.2). The CLI never asks before it pays: `ragas_eval.run` pays whenever its own
estimate is under `ragas.max_cost_usd`. So the confirmation is the UI's, and `launch` enforces it: a real `eval` starts
only when `current_estimate` says that the last `eval` is an `eval --dry-run` started from this screen, that nothing
else has run and no cost-deciding setting has changed since, that the argv is exactly that dry run's without
`--dry-run` and `--accept-config` plus `--confirmed-usd <the amount shown>`, and that the estimate is the one the user
saw (its `written` stamp). The stage itself then holds its own fresh estimate to that amount and refuses above it
(plus a cent) before any judge call, which catches what no file here shows: a Ragas upgrade, a changed judge prompt
or RAGAS_EVAL_VERSION, or a lost judge cache.

Reads:  configs/*.yaml, runs/<run_id>/stages/<stage>.json (core/progress.py) and every other run's, the lock,
        runs/<run_id>/ragas/estimate.json, the stages' log files, `chunkeval status --json` (a subprocess:
        `status.collect` loads torch), and, for a config on the finished study's vector cache, its questions
        (qa/filtered.jsonl) and the records of the study's cached question vectors
Writes: runs/<run_id>/ui/<stage>.console.log and <stage>.json (not for a read-only run), configs/<name>.yaml (a new
        experiment, never over an existing file) and, when asked to copy into it, its data folder (ui/reuse.py)
Used by: ui/run_page.py, ui/setup.py, ui/setup_page.py
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import signal
import subprocess
import sys
import threading
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Callable

import yaml

from chunkeval import cli, status
from chunkeval.core import config, lock, progress
from chunkeval.core.schema import REPO_ROOT, Config, template_fields, workspace_namespace
from chunkeval.core.store import write_json
from chunkeval.corpus import embedding

if TYPE_CHECKING:
    from chunkeval.ui.reuse import Copied            # reuse imports this module

# Runs the UI only reads: the finished study. No button of the Run screen starts, stops or changes anything for
# them, and nothing is written under their folder (not even ui/). Decided by the user, 2026-12-19: `--accept-config`
# would replace the finished study's config.yaml. The one exception, decided by the user, 2026-12-23: hand labelling on
# the Questions screen writes qa_labels.csv there (ui/labelling.py), a new file that no stage reads or replaces.
READ_ONLY_RUNS = ("full_data-v1.0",)

# The finished study's data folder. Other experiments may read it, but the stages that write into it are locked in the
# UI for every config that uses it (`locked_reason`). Decided by the user, 2026-12-22. Tests replace it.
STUDY_DATA_DIR = REPO_ROOT / "data"
WRITES_DATA = ("parse", "chunk", "embed", "index", "gen-qa", "filter-qa")    # their output is in the data folder
WRITES_VECTORS = ("embed", "filter-qa")                                      # these write vectors (embedding.cache_dir)
# The folders data/ has itself: none of them can be an experiment's own data folder.
DATA_LAYOUT = ("corpora", "parsed", "chunks", "embeddings", "qa", "llm_cache")
# Why a stage is locked (`locked_reason`). The page says what to do about each.
IN_STUDY_DATA = "the data folder is the finished study's (`data/`)"
IN_STUDY_VECTORS = "the vectors would go into the finished study's (`data/embeddings/`)"
IN_STUDY_COLLECTIONS = "with an empty `weaviate.namespace` the collections are the finished study's"
_STUDY_QUERIES = "the finished study's cached question vectors (`data/embeddings/queries/`)"
REPLACES_QUERIES = f"it would replace {_STUDY_QUERIES}"
CANT_TELL_QUERIES = f"it can't be told whether it would replace {_STUDY_QUERIES}"     # then ": <error>"

CONFIGS_DIR = REPO_ROOT / "configs"
COMMAND = [sys.executable, "-m", "chunkeval.cli"]      # what a stage's argv starts with; tests replace it
STATUS_TIMEOUT = 300                                    # seconds: Weaviate that never answers costs 30 s per read

# Where each option of `cli.OPTIONS` goes on the screen. tests/test_ui_runner.py fails when an option is in none of
# these (a new option has to be decided here) or in two.
WIDGET_OPTIONS = ("corpora", "embedders", "limit", "recreate", "pilot")   # a widget in the stage's options
BUTTON_OPTIONS = ("dry_run", "confirmed_usd")                    # not widgets: `eval`'s "Estimate cost" button, and the
                                                                 # amount the run button passes (what it showed)
NOT_OFFERED = ("corpus", "yes")            # remove-corpus stays command-line only

NAME_RULE = "starts with a letter and holds only letters, digits, - _ and ."
_NAME = re.compile(r"[A-Za-z][A-Za-z0-9._-]*")
LOG_LINES = 200                                         # how much of a log file the screen shows
LOG_BYTES = 64 * 1024


def config_from_argv(argv: list[str]) -> Path | None:
    """The `--config` that `chunkeval ui` passed on to the app (after `--`), as an absolute path, or None."""
    import argparse
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--config")
    given, _ = parser.parse_known_args(argv)
    if not given.config:
        return None
    path = Path(given.config)
    return path if path.is_absolute() else REPO_ROOT / path


def stages_shown() -> list[str]:
    """The rows of the screen, in pipeline order: the stages `chunkeval status` checks (so not `export-ragas` nor
    `remove-corpus`)."""
    return list(status.CHECKS)


def offered_options(stage: str) -> list[str]:
    """The options of the stage that get a widget on the screen."""
    return [o for o in cli.STAGES[stage].options if o in WIDGET_OPTIONS]


def option_help(option: str) -> str:
    """The CLI's own help text for an option."""
    import argparse
    return cli.OPTIONS[option](argparse.ArgumentParser(add_help=False)).help or ""


def _questions_sha256(pairs: list) -> str:
    """`evaluation.retrieval.questions_sha256` (tests keep the two the same): that module loads weaviate, which
    drawing a screen must not."""
    key = [[qa.id, qa.doc_id, qa.question, [[e.start, e.end] for e in qa.evidence]] for qa in pairs]
    return hashlib.sha256(json.dumps(key, ensure_ascii=False).encode("utf-8")).hexdigest()


def _replaced_query_vectors(cfg: Config) -> str | None:
    """Why `retrieve` under `cfg` would replace the finished study's cached question vectors, or None.

    The stage writes <vector cache>/queries/<embedder>/<corpus>.npy and .json anew when they were made with other
    settings or for other questions (`evaluation.retrieval.encode_questions`), and no guard asks first. Every
    embedder of the config counts, not only retrieval.embedders: the screen can choose any. When it can't be told (a
    record or the questions can't be read), that is a reason too."""
    try:
        found = []                                  # (embedder, corpus, the study's files that the stage would use)
        for name in cfg.embedding.models:
            for corpus in cfg.paths.corpora:
                path = cfg.embedding_cache_dir / "queries" / name / f"{corpus}.npy"
                study = STUDY_DATA_DIR / "embeddings" / "queries" / name / f"{corpus}.npy"
                files = (path, path.with_suffix(".json"))
                if path.resolve() == study.resolve() and any(f.exists() for f in files):
                    found.append((name, corpus, files))
        if not found:
            return None                             # none of the study's files is in the way

        from chunkeval.qa.filtering import filter_paths             # here: only this check needs the two
        from chunkeval.qa.generation import load_pairs
        path = filter_paths(cfg)["filtered"]
        if not path.exists():
            return None                             # `retrieve` fails before it writes anything
        questions: dict[str, list] = {}
        for qa in load_pairs(path):
            questions.setdefault(qa.corpus, []).append(qa)
        specs = embedding.load_specs(cfg)
        for name, corpus, files in found:
            if corpus not in questions:
                continue                            # the stage encodes nothing for it
            if not all(f.exists() for f in files):
                return REPLACES_QUERIES
            record = json.loads(files[1].read_text(encoding="utf-8"))
            settings = {**specs[name].settings, "query_prompt": specs[name].query_prompt}   # retrieval.query_settings
            if (record.get("settings") != settings
                    or record.get("questions_sha256") != _questions_sha256(questions[corpus])):
                return REPLACES_QUERIES
    except Exception as e:
        return f"{CANT_TELL_QUERIES}: {type(e).__name__}"
    return None


def locked_reason(cfg: Config, stage: str) -> str | None:
    """Why the UI must not run `stage` under `cfg`, or None: it would write into the finished study's data folder,
    vector cache or Weaviate collections. None too for a read-only run, which has no buttons anyway. Paths are compared
    resolved, so another way of writing the folder, or a link to it, is the same folder."""
    if cfg.run_id in READ_ONLY_RUNS:
        return None
    study = STUDY_DATA_DIR.resolve()
    if stage in WRITES_DATA and cfg.paths.data_dir.resolve() == study:
        return IN_STUDY_DATA
    if stage in WRITES_VECTORS and cfg.embedding_cache_dir.resolve() == (STUDY_DATA_DIR / "embeddings").resolve():
        return IN_STUDY_VECTORS
    if stage == "index" and cfg.collection_namespace == "":
        return IN_STUDY_COLLECTIONS
    if stage == "retrieve":
        return _replaced_query_vectors(cfg)
    return None


# --------------------------------------------------------------------------------------
# The experiments: configs/*.yaml
# --------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Experiment:
    key: str                  # what the URL holds: the file name in configs/, else the whole path
    path: Path
    run_id: str | None        # None when the config can't be loaded
    error: str | None = None

    @property
    def label(self) -> str:
        return f"{self.run_id} ({self.path.name})" if self.run_id else f"{self.path.name} (can't be loaded)"


def experiment_key(path: Path, configs_dir: Path) -> str:
    return path.name if path.parent == configs_dir else str(path)


def _config_paths(configs_dir: Path, *extra: Path | None) -> list[Path]:
    """Every `*.yaml` of `configs_dir`, by file name, plus each of `extra` that is somewhere else."""
    paths = sorted(configs_dir.glob("*.yaml"))
    for path in extra:
        if path is not None and path not in paths:
            paths.append(path)
    return paths


def list_experiments(configs_dir: Path, extra: Path | None = None) -> list[Experiment]:
    """The configs the screens offer: every `*.yaml` of `configs_dir`, by file name, plus `extra` (the `--config` of
    `chunkeval ui`) when it is somewhere else. A config that fails to load keeps its error."""
    found = []
    for path in _config_paths(configs_dir, extra):
        try:
            found.append(Experiment(experiment_key(path, configs_dir), path, config.load_config(path).run_id))
        except Exception as e:                      # a pydantic error, a YAML error, a missing file, a cycle
            found.append(Experiment(experiment_key(path, configs_dir), path, None, f"{type(e).__name__}: {e}"))
    return found


def first_experiment(experiments: list[Experiment], wanted: str | None, preferred: Path | None) -> int:
    """The index of the experiment to show first: the one named in the URL, else the `--config` of `chunkeval ui`,
    else `default.yaml`, else the first."""
    for index, e in enumerate(experiments):
        if wanted is not None and e.key == wanted:
            return index
    for index, e in enumerate(experiments):
        if preferred is not None and e.path == preferred:
            return index
    for index, e in enumerate(experiments):
        if e.path.name == "default.yaml":
            return index
    return 0


def _run_id_of(path: Path) -> Any:
    """The run_id a config file gives, also when it doesn't validate (then from its plain YAML)."""
    try:
        return config.load_config(path).run_id
    except Exception:
        try:
            return config.read_config(path.resolve()).get("run_id")
        except Exception:
            return None


class ExperimentError(ValueError):
    """A new experiment that can't be made; the text says why."""


def name_allowed(name: str) -> bool:
    """Whether `name` can be an experiment's name at all (not whether it is taken)."""
    return _NAME.fullmatch(name) is not None and name not in READ_ONLY_RUNS


def _collection_names(cfg: Config, corpora, methods, overlaps) -> set[str]:
    """The Weaviate collections of these settings, in lower case: Weaviate refuses a name that differs from another
    only in capitals. Of `cfg` only the namespace and the collection template are read."""
    return {config.format_collection_name(cfg, c, m, o).lower() for c in corpora for m in methods for o in overlaps}


@dataclass(frozen=True)
class _Claims:
    """What a config file uses, which a new experiment with a data folder of its own must not."""
    folders: tuple[Path, ...]           # its data folder and its vector cache
    namespace: str                      # of its Weaviate collections
    collections: set[str]               # their names, in lower case


def _claims_of(path: Path) -> _Claims | None:
    """What a config file uses, also when it doesn't validate (then from its plain YAML, as far as that goes), or None
    when not even its data folder can be had."""
    try:
        cfg = config.load_config(path)
        return _Claims((cfg.paths.data_dir, cfg.embedding_cache_dir), cfg.collection_namespace,
                       _collection_names(cfg, cfg.paths.corpora, cfg.chunking.methods, cfg.chunking.overlap))
    except Exception:
        try:
            raw = config.read_config(path.resolve())
            data_dir = REPO_ROOT / raw["paths"]["data_dir"]
            namespace = (raw.get("weaviate") or {}).get("namespace")
            # As text: `namespace: 2024` is a number, which is why that config doesn't validate.
            namespace = workspace_namespace(data_dir) if namespace is None else str(namespace)
        except Exception:
            return None
        folders, names = [data_dir], set()
        try:
            folders.append(REPO_ROOT / raw["embedding"]["cache_dir"])
        except Exception:                   # not set (the usual case): the cache is in the data folder
            pass
        try:
            view = SimpleNamespace(collection_namespace=namespace,
                                   weaviate=SimpleNamespace(collection_template=raw["weaviate"]["collection_template"]))
            names = _collection_names(view, raw["paths"]["corpora"], raw["chunking"]["methods"],
                                      raw["chunking"]["overlap"])
        except Exception:
            pass
        return _Claims(tuple(folders), namespace, names)


def check_new_name(configs_dir: Path, cfg: Config, name: str, own_data: bool, data_root: Path | None = None,
                   base: Path | None = None, extra: Path | None = None) -> Path:
    """The file a new experiment `name` would be, `configs_dir/<name>.yaml`; raises ExperimentError when the name
    can't be used. Writes nothing. `cfg`: the new experiment's config, or the one it is made from (its runs folder,
    collections of documents, chunking and collection template). `own_data`: the experiment gets the data folder
    `data/<name>`; `data_root` is where that folder is looked for (tests). The configs it is checked against are those
    the screens list (`list_experiments`: `configs_dir` and `extra`, the `--config` of `chunkeval ui`) and `base`, the
    one it is made from, wherever they are.

    Refused: a bad name; a read-only run's; a config file, a run folder or a config's run_id of that name. With
    `own_data` also, so that the folder is its own: a folder of data/'s own layout, an existing data folder, and a
    config that uses data/<name> (as data folder or vector cache) before anything is in it; and Weaviate collections
    that another config has: the same namespace (`a-b` and `a.b` both give `a_b`) or one same collection name
    (`size` with a collection `hard_papers`, `size_hard` with `papers`), capitals aside."""
    if not _NAME.fullmatch(name):
        raise ExperimentError(f"the name {name!r} isn't allowed: it {NAME_RULE}")
    if name in READ_ONLY_RUNS:
        raise ExperimentError(f"{name} is the run_id of the finished study")
    target = configs_dir / f"{name}.yaml"
    if target.exists():
        raise ExperimentError(f"{config.shown_path(target)} exists already")
    run_folder = cfg.paths.runs_dir / name
    if run_folder.exists():
        raise ExperimentError(f"the run folder {config.shown_path(run_folder)} exists already")
    others = _config_paths(configs_dir, extra, base)
    for path in others:
        if _run_id_of(path) == name:
            raise ExperimentError(f"{config.shown_path(path)} has the run_id {name} already")
    if not own_data:
        return target
    if name in DATA_LAYOUT:
        raise ExperimentError(f"data/{name} is a folder of data/'s own layout, so it can't be an experiment's data "
                              "folder")
    data_folder = (data_root or REPO_ROOT / "data") / name
    if data_folder.exists():
        raise ExperimentError(f"the data folder {config.shown_path(data_folder)} exists already")

    mine = cfg.model_copy(deep=True)                        # as the new experiment has it
    mine.paths.data_dir, mine.weaviate.namespace = REPO_ROOT / "data" / name, None
    own_dir = mine.paths.data_dir.resolve()
    names = _collection_names(mine, mine.paths.corpora, mine.chunking.methods, mine.chunking.overlap)
    namespaced = "namespace" in template_fields(mine.weaviate.collection_template)
    for path in others:
        other = _claims_of(path)
        if other is None:
            continue
        if any(folder.resolve().is_relative_to(own_dir) for folder in other.folders):
            raise ExperimentError(f"{config.shown_path(path)} uses data/{name} already, so it wouldn't be a data "
                                  "folder of its own: choose another name")
        # Without {namespace} in the template the new config doesn't pass the checks, so it has no collections.
        if namespaced and (other.namespace.lower() == mine.collection_namespace.lower() or names & other.collections):
            raise ExperimentError(f"{config.shown_path(path)} has another data folder whose Weaviate collections "
                                  f"would have the same names as those of data/{name}: choose another name")
    return target


def write_experiment(target: Path, text: str) -> Path:
    """Write a new config and check it. It never overwrites a file (it is opened for creation only), and a file that
    can't be written in full or doesn't pass `config.load_config` is removed again."""
    try:
        f = open(target, "x", encoding="utf-8")            # "x": never over an existing file
    except FileExistsError:
        raise ExperimentError(f"{config.shown_path(target)} exists already") from None
    except OSError as e:
        raise ExperimentError(f"{config.shown_path(target)} can't be made: {e}") from e
    try:                                                    # from here on the file is one this call made
        try:
            with f:
                f.write(text)
        except Exception as e:
            raise ExperimentError(f"the new config couldn't be written, so it was removed: {e}") from e
        try:
            config.load_config(target)
        except Exception as e:
            raise ExperimentError(f"the new config doesn't pass the checks, so it was removed: {e}") from e
    except BaseException:
        target.unlink(missing_ok=True)
        raise
    return target


def new_experiment(configs_dir: Path, base: Path, base_cfg: Config, name: str, own_data: bool,
                   data_root: Path | None = None, extra: Path | None = None,
                   on_copy: Callable[[Copied], None] | None = None) -> Path:
    """Write `configs_dir/<name>.yaml`: it extends `base`, has the run_id `name` and, with `own_data`, the data folder
    `data/<name>`, with its own vectors and collections. Returns its path. Refused as `check_new_name` says; written as
    `write_experiment` does. `data_root` is where `data/<name>` is looked for (tests); `extra` is the `--config` of
    `chunkeval ui`.

    `on_copy`: with `own_data`, copy into the new data folder what is still valid in the base's (`reuse`), and call it
    with what was copied once the experiment is saved."""
    target = check_new_name(configs_dir, base_cfg, name, own_data, data_root, base, extra)
    extends = os.path.relpath(base, configs_dir)        # the file name, for a config in configs/
    text = f"# Made by the UI from {extends}.\nextends: {extends}\nrun_id: \"{name}\"\n"
    if own_data:
        text += f"paths:\n  data_dir: \"data/{name}\"\n"
        # Inherited, a vector cache or a namespace written out would still be the base's: null removes it.
        if base_cfg.embedding.cache_dir is not None:
            text += "embedding:\n  cache_dir: null\n"
        if base_cfg.weaviate.namespace is not None:
            text += "weaviate:\n  namespace: null\n"
    if not (own_data and on_copy):
        return write_experiment(target, text)

    from chunkeval.ui import reuse

    try:                        # what `target` will load: the copy is made before the file is
        overrides = {key: value for key, value in yaml.safe_load(text).items() if key != "extends"}
        cfg = Config.model_validate(config.merge_config(config.read_config(base.resolve()), overrides))
    except Exception as e:
        raise ExperimentError(f"the new config doesn't pass the checks, so nothing was saved: {e}") from e
    on_copy(reuse.save_with_copy(target, text, name, cfg, base_cfg, data_root))
    return target


# --------------------------------------------------------------------------------------
# What runs: the processes this UI started, and the lock
# --------------------------------------------------------------------------------------

@dataclass
class Launched:
    """A stage this UI started."""
    process: subprocess.Popen
    stage: str
    run_id: str
    pid: int
    started: str
    argv: list[str]
    record_error: str | None = None       # why the launch record couldn't be written; the process runs all the same


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)                     # signal 0 only tests that the process exists
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


@dataclass
class Registry:
    """The processes this UI started, and the pids it asked to stop (with the stage and run they belong to, which the
    lock's details gave, so a stage started in a terminal keeps its row's "stopping …" until its process has exited).
    One for the whole server: `REGISTRY`, a module global, so it outlives reruns and closed tabs, and also
    Streamlit's "Clear cache", which empties `st.cache_resource` and would otherwise turn every start button on while
    a stopped process still uses the GPU."""
    _launched: list[Launched] = field(default_factory=list)
    _stopping: dict[int, tuple[str | None, str | None]] = field(default_factory=dict)
    _guard: threading.Lock = field(default_factory=threading.Lock)

    def add(self, launched: Launched) -> None:
        with self._guard:
            self._launched.append(launched)

    def alive(self) -> list[Launched]:
        """The started processes that haven't exited. `poll` reaps the ones that have, so none stays a zombie."""
        with self._guard:
            self._launched = [item for item in self._launched if item.process.poll() is None]
            return list(self._launched)

    def mark_stopping(self, pid: int, stage: str | None = None, run_id: str | None = None) -> None:
        with self._guard:
            self._stopping[pid] = (stage, run_id)

    def stopping(self, pid: int) -> bool:
        with self._guard:
            return pid in self._stopping

    def waiting_for(self) -> dict[int, tuple[str | None, str | None]]:
        """The pids asked to stop that still exist (not ours too: a stage started in a terminal and stopped here),
        with their (stage, run_id) when known."""
        with self._guard:
            self._stopping = {pid: who for pid, who in self._stopping.items() if _pid_alive(pid)}
            return dict(self._stopping)


REGISTRY = Registry()


@dataclass(frozen=True)
class Activity:
    """Who is running now, for the selected config's runs folder."""
    held: bool                          # the lock is held by someone
    holder: dict[str, Any] | None       # its details; None when the lock is held and they can't be read
    reason: str | None                  # why the start buttons are off, None when they may be on
    stopping: bool                      # a stop was asked, and the process hasn't exited
    stage: str | None = None            # the stage that runs (or is stopping), when known
    run_id: str | None = None           # and its run


def activity(cfg: Config, registry: Registry) -> Activity:
    """The busy rule of plan item 2.1: the start buttons are off while the lock is held, or while a process this UI
    started (or asked to stop) hasn't exited, since the lock can be free while the process still uses the GPU."""
    try:
        held, holder = lock.probe(cfg)
    except OSError as e:                    # the lock file can't be opened: not known to be free, so the buttons stay off
        return Activity(True, None, f"the lock can't be read ({type(e).__name__}: {e})", False)
    waiting = registry.waiting_for()
    live = registry.alive()
    stopping = "stopping: waiting for the process to exit"
    if held:
        if holder is None and waiting:      # a stage empties the lock file just before it releases the lock
            return Activity(True, None, stopping, True, *next(iter(waiting.values())))
        if holder is None:
            return Activity(True, None, "a stage is running (its details can't be read from the lock file)", False)
        what = f"stage {holder['stage']} of run {holder['run_id']}"
        if registry.stopping(holder["pid"]):
            return Activity(True, holder, f"stopping: waiting for {what} to end and its process to exit", True,
                            holder["stage"], holder["run_id"])
        return Activity(True, holder, f"{what} is running", False, holder["stage"], holder["run_id"])
    if waiting:
        return Activity(False, None, stopping, True, *next(iter(waiting.values())))
    if live:
        item = live[0]
        return Activity(False, None, f"stage {item.stage} of run {item.run_id} is running (started here, the process "
                                     "hasn't exited yet)", False, item.stage, item.run_id)
    return Activity(False, None, None, False)


@dataclass(frozen=True)
class StopResult:
    sent: bool
    message: str


def stop(cfg: Config, pid: int, registry: Registry) -> StopResult:
    """Send SIGINT to `pid`, the stage the screen showed with a Stop button, after a fresh `lock.probe` confirms
    that this pid holds the lock for this run. Nothing else is ever signalled."""
    held, holder = lock.probe(cfg)
    if not held:
        return StopResult(False, "no stage holds the lock now, so there is nothing to stop")
    if holder is None:
        return StopResult(False, "the lock's details can't be read, so it isn't known which process to stop")
    if holder["pid"] != pid:
        return StopResult(False, f"process {pid} doesn't hold the lock now ({holder['stage']} of run "
                                 f"{holder['run_id']}, process {holder['pid']} does)")
    if holder["run_id"] != cfg.run_id:
        return StopResult(False, f"the stage that holds the lock belongs to run {holder['run_id']}, not {cfg.run_id}")
    try:
        os.kill(pid, signal.SIGINT)
    except ProcessLookupError:
        return StopResult(False, f"process {pid} has ended already")
    registry.mark_stopping(pid, holder["stage"], holder["run_id"])
    return StopResult(True, f"stopping stage {holder['stage']}: SIGINT sent to process {pid}")


# --------------------------------------------------------------------------------------
# Starting a stage
# --------------------------------------------------------------------------------------

class ReadOnlyRun(RuntimeError):
    """Something tried to start a stage of a read-only run."""


class StageLocked(RuntimeError):
    """Something tried to start a stage that would write into the finished study's data (`locked_reason`)."""


class StageBusy(RuntimeError):
    """A stage can't start now: the busy rule (`activity`) says why."""


class OtherConfig(StageBusy):
    """The command is for another config than the one whose stage was to start. A `StageBusy`, so the page shows it
    like one."""


class EvalNotConfirmed(StageBusy):
    """A paid `eval` can't start: there is no current estimate of the amount the user saw (`current_estimate`).
    A `StageBusy`, so the page shows it like one."""


def build_argv(stage: str, config_file: Path, options: dict[str, Any] | None = None,
               prefix: list[str] | None = None) -> list[str]:
    """`python -m chunkeval.cli <stage> --config <file> <options>`. `options` are `cli.OPTIONS` names; empty ones
    (None, [], False) leave the option out, so the stage uses its default."""
    options = options or {}
    unknown = [o for o in options if o not in cli.STAGES[stage].options]
    if unknown:
        raise ValueError(f"stage {stage} has no option {unknown}")
    argv = [*(prefix if prefix is not None else COMMAND), stage, "--config", str(config_file)]
    for name in cli.STAGES[stage].options:
        value = options.get(name)
        if name == "corpora":
            argv += [arg for c in value or [] for arg in ("--corpus", c)]
        elif name == "embedders":
            argv += [arg for e in value or [] for arg in ("--embedder", e)]
        elif name == "limit" and value:
            argv += ["--limit", str(int(value))]
        elif name == "pilot" and value:
            argv += ["--pilot", str(int(value))]
        elif name == "recreate" and value:
            argv.append("--recreate")
        elif name == "dry_run" and value:
            argv.append("--dry-run")
        elif name == "confirmed_usd" and value is not None:     # 0 is an amount: the "nothing to pay" buttons
            argv += ["--confirmed-usd", repr(float(value))]
        elif value:
            raise ValueError(f"the screen offers no option {name}")
    return argv


def accepted_argv(record: dict[str, Any], stage: str | None = None) -> list[str]:
    """The argv of a refused launch, exactly, plus `--accept-config`. For `eval` (`stage`) it is a dry run: `--dry-run`
    is added when missing, so accepting a change never starts a paid run; the estimate it makes is what the user
    confirms next."""
    argv = list(record["argv"])
    if stage == "eval":
        argv = _without_confirmed(argv)
        if "--dry-run" not in argv:
            argv.append("--dry-run")
    return [*argv, "--accept-config"]


def config_of(argv: list[str], config_file: Path) -> bool:
    """Whether `argv`'s `--config` is `config_file`."""
    named = config_from_argv(argv)
    return named is not None and named.resolve() == config_file.resolve()


def _check_argv_config(cfg: Config, stage: str, argv: list[str]) -> None:
    """Raises OtherConfig unless the config `argv` names says what `cfg` says: what was checked here (the lock, the
    estimate) is `cfg`, and the process reads the file. An argv that names no file is left to the stage."""
    named = config_from_argv(argv)
    if named is None or not named.is_file():
        return
    try:
        same = config.load_config(named).model_dump() == cfg.model_dump()
    except Exception:
        same = False
    if not same:
        raise OtherConfig(f"can't start {stage}: its command is for {config.shown_path(named)}, which isn't the "
                          f"config of the experiment shown (run {cfg.run_id})")


def ui_dir(cfg: Config) -> Path:
    return cfg.paths.runs_dir / cfg.run_id / "ui"


def console_path(cfg: Config, stage: str) -> Path:
    return ui_dir(cfg) / f"{stage}.console.log"


def launch_path(cfg: Config, stage: str) -> Path:
    return ui_dir(cfg) / f"{stage}.json"


# Held from the busy check to the registered process, so two sessions (two threads of the server) can't both pass the
# check and start a stage: the second finds the first's process in the registry.
_LAUNCH_GUARD = threading.Lock()


def launch(cfg: Config, stage: str, argv: list[str], options: dict[str, Any] | None,
           registry: Registry, *, estimate_written: str | None = None) -> Launched:
    """Start `argv` in a session of its own, its output in the stage's console file, and write the launch record.

    Raises, before anything is written: ReadOnlyRun for a read-only run, StageLocked for a locked stage
    (`locked_reason`), OtherConfig (a `StageBusy`) when `argv` is for another config, and StageBusy when the busy rule
    holds *now* (checked again here, under a lock, not trusting what the page drew). Raises OSError when the process
    can't start. The process is in the registry before the record is written, so a record that can't be written
    (`Launched.record_error`) never leaves a running stage unwatched.

    A real `eval` (no `--dry-run` in `argv`) pays, so it is checked here as well, next to the busy rule and before
    anything is written: `EvalNotConfirmed` (a `StageBusy`) unless `current_estimate` holds, `argv` is exactly the
    one it gives and `estimate_written` is the `written` of the estimate the user was shown."""
    if cfg.run_id in READ_ONLY_RUNS:
        raise ReadOnlyRun(f"run {cfg.run_id} is read-only: the UI starts nothing for it")
    locked = locked_reason(cfg, stage)
    if locked:
        raise StageLocked(f"stage {stage} is locked for run {cfg.run_id}: {locked}")
    _check_argv_config(cfg, stage, argv)
    with _LAUNCH_GUARD:
        busy = activity(cfg, registry).reason
        if busy:
            raise StageBusy(f"can't start {stage}: {busy}")
        if stage == "eval" and "--dry-run" not in argv:
            _confirmed(cfg, argv, estimate_written)
        folder = ui_dir(cfg)
        folder.mkdir(parents=True, exist_ok=True)
        with open(console_path(cfg, stage), "wb") as console:    # replaced at each launch; the child keeps its own fd
            process = subprocess.Popen(argv, cwd=REPO_ROOT, start_new_session=True, stdin=subprocess.DEVNULL,
                                       stdout=console, stderr=subprocess.STDOUT,
                                       env={**os.environ, "PYTHONUNBUFFERED": "1"})
        started = datetime.now().isoformat(timespec="seconds")
        launched = Launched(process, stage, cfg.run_id, process.pid, started, argv)
        registry.add(launched)
    try:
        write_json(launch_path(cfg, stage), {"stage": stage, "run_id": cfg.run_id, "argv": argv,
                                             "options": options or {}, "pid": process.pid, "started": started})
    except OSError as e:
        launched.record_error = f"{type(e).__name__}: {e}"
    return launched


def read_launch(cfg: Config, stage: str) -> dict[str, Any] | None:
    """The stage's launch record, or None when there is none or it can't be read."""
    try:
        record = json.loads(launch_path(cfg, stage).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return record if isinstance(record, dict) and isinstance(record.get("argv"), list) else None


# --------------------------------------------------------------------------------------
# What a row shows
# --------------------------------------------------------------------------------------

def own_record(record: dict[str, Any] | None, launched: dict[str, Any] | None) -> bool:
    """Whether the progress record is the one the last launch from here wrote: the record's pid is the launch's.
    Without a launch record (a stage started in a terminal) every record is its own."""
    return record is not None and (launched is None or record.get("pid") == launched.get("pid"))


def launch_without_record(record: dict[str, Any] | None, launched: dict[str, Any] | None) -> bool:
    """Whether the last launch from here ended (or hasn't started) without a progress record of its own: it left none,
    or only an older run's. A record that started after the launch is another run's, started in a terminal since, and
    is the stage's now."""
    if launched is None or own_record(record, launched):
        return False
    if record is None:
        return True
    try:
        return datetime.fromisoformat(record["started"]) < datetime.fromisoformat(launched["started"])
    except (KeyError, TypeError, ValueError):
        return True


def log_to_show(cfg: Config, stage: str, record: dict[str, Any] | None,
                launched: dict[str, Any] | None) -> tuple[str, Path] | None:
    """("console", file) or ("log", file): the console file when the last launch from here ended without a progress
    record of its own (a taken lock, a config or secrets error go only to the console), else the stage's own log."""
    console = console_path(cfg, stage)
    if launch_without_record(record, launched):
        return ("console", console) if console.exists() else None
    if record is not None and isinstance(record.get("log"), str):
        return "log", Path(record["log"])
    return None


def tail(path: Path, lines: int = LOG_LINES) -> str:
    """The last `lines` lines of a text file (its last LOG_BYTES at most); a file that can't be read gives the reason."""
    try:
        with open(path, "rb") as f:
            size = f.seek(0, os.SEEK_END)
            f.seek(max(0, size - LOG_BYTES))
            data = f.read()
    except OSError as e:
        return f"can't read {config.shown_path(path)}: {e}"
    return "\n".join(data.decode("utf-8", errors="replace").splitlines()[-lines:])


def dry_run_estimate(cfg: Config, record: dict[str, Any] | None) -> dict[str, Any] | None:
    """The estimate an `eval --dry-run` made, when `record` is that run: `eval`'s last record ended `done` and
    estimate.json says `"dry_run": true` with `written` between the record's `started` and `ended`. A dry run ends
    `done` like a real one, so this is how the screen tells them apart. An estimate written outside that window
    (an earlier dry run, or a later one the record doesn't cover) doesn't relabel the record."""
    if record is None or record.get("stage") != "eval" or record.get("status") != "done":
        return None
    try:
        estimate = json.loads(config.estimate_path(cfg).read_text(encoding="utf-8"))
        written = datetime.fromisoformat(estimate["written"])
        started = datetime.fromisoformat(record["started"])
        ended = datetime.fromisoformat(record["ended"])
    except (OSError, ValueError, KeyError, TypeError):
        return None
    if not isinstance(estimate, dict) or estimate.get("dry_run") is not True:
        return None
    try:
        return estimate if started <= written <= ended else None
    except TypeError:                       # a time with an offset next to one without: can't be compared, so not an estimate
        return None


# --------------------------------------------------------------------------------------
# The paid run: when an estimate is current
# --------------------------------------------------------------------------------------

@dataclass(frozen=True)
class EstimateCheck:
    """Whether a paid `eval` may be offered, and what it would be."""
    current: bool
    reason: str | None = None               # why not, when `current` is False; says that a new estimate is needed
    estimate: dict[str, Any] | None = None  # estimate.json, when `current`
    argv: list[str] | None = None           # the paid run's argv, when `current`: the dry run's without --dry-run, --accept-config
    options: dict[str, Any] | None = None   # its options: the dry run's without `dry_run`

    @property
    def nothing_to_evaluate(self) -> bool:
        """The estimate covers no row (no chosen corpus has questions): there is nothing to run."""
        return self.current and self.estimate["rows"] == 0

    @property
    def whole_table(self) -> bool:
        """The estimate covers the whole table: no `--corpus` in the dry run (every corpus, the others would come from
        the cache alone), no pilot (the whole sample), and at least one row. Only then does 0 calls to ask mean that
        the table is complete."""
        return (self.current and "--corpus" not in self.argv and "--pilot" not in self.argv
                and self.estimate.get("pilot") is None and self.estimate["rows"] > 0)


def _without_confirmed(argv: list[str]) -> list[str]:
    """`argv` without `--confirmed-usd` and its value (also in the `--confirmed-usd=X` form)."""
    out, skip = [], False
    for a in argv:
        if skip:
            skip = False
        elif a == "--confirmed-usd":
            skip = True
        elif not a.startswith("--confirmed-usd="):
            out.append(a)
    return out


def run_argv(argv: list[str], confirmed_usd: float | None = None) -> list[str]:
    """The paid run's argv: the dry run's, without `--dry-run` (the point) and without `--accept-config` (the user
    didn't click it for this run), so exactly the corpora and the pilot that were estimated; and, when
    `confirmed_usd` is given, with `--confirmed-usd <that amount>`, the amount the button showed, which the stage
    holds its own fresh estimate to. Any `--confirmed-usd` already in `argv` is dropped first."""
    kept = [a for a in _without_confirmed(argv) if a not in ("--dry-run", "--accept-config")]
    return kept if confirmed_usd is None else [*kept, "--confirmed-usd", repr(float(confirmed_usd))]


def _stage_records_since(cfg: Config, ended: datetime) -> str | None:
    """Why the estimate is not current because another stage has run since the dry run ended, or None. Every progress
    record of every run under the runs folder counts but `eval`'s own of this run (the dry run itself): one that
    started at or after `ended` (to the second, so the same second counts), one that can't be read, and one without
    a readable `started` (also one whose time can't be compared with `ended`, as one with an offset), which is
    "can't tell". A refused stage counts too."""
    own = progress.stage_file(cfg, "eval")
    for path in sorted(cfg.paths.runs_dir.glob("*/stages/*.json")):
        if path == own:
            continue
        where = f"{path.parent.parent.name}/{path.stem}"
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
            since = datetime.fromisoformat(record["started"]) >= ended
        except (OSError, ValueError, KeyError, TypeError):      # TypeError: a time with an offset can't be compared
            return f"the record of {where} can't be read, so it isn't known whether a stage ran since the estimate"
        if since:
            return f"a stage ran since the estimate ({where}, started {record['started']})"
    return None


def _estimate_problem(cfg: Config, estimate: dict[str, Any]) -> str | None:
    """Why estimate.json can't be used, or None: its fields are readable, and the judge, its price and the cap are the
    config's now. `ragas.prices` and `ragas.max_cost_usd` are in `config.UNGUARDED`, so the stage's own guard doesn't
    refuse a run after they change."""
    try:
        if (isinstance(estimate["calls"], bool) or not isinstance(estimate["calls"], int)
                or isinstance(estimate["cost_usd"], bool) or not isinstance(estimate["cost_usd"], (int, float))
                or not isinstance(estimate["written"], str) or not isinstance(estimate["over_cap"], bool)
                or not isinstance(estimate["corpora"], list) or "price_per_mtok" not in estimate
                or isinstance(estimate["rows"], bool) or not isinstance(estimate["rows"], int)
                or not math.isfinite(estimate["cost_usd"]) or estimate["cost_usd"] < 0):
            raise TypeError
        judge, price, cap = estimate["judge"], estimate["price_per_mtok"], estimate["max_cost_usd"]
    except (KeyError, TypeError):
        return "estimate.json can't be read in full"
    if judge != cfg.llm.judge.model:
        return f"the judge changed since the estimate ({judge} -> {cfg.llm.judge.model})"
    now = config.judge_price(cfg)
    if price != (now.model_dump() if now else None):
        return "the judge's price (ragas.prices) changed since the estimate"
    if cap != cfg.ragas.max_cost_usd:
        return f"the cost cap changed since the estimate (${cap} -> ${cfg.ragas.max_cost_usd})"
    return None


def _estimate_on_disk(cfg: Config) -> str:
    """What estimate.json is, for the words of a reason: "missing", "unreadable" (not JSON, not an object, no
    `dry_run` true or false, or a dry run's without a readable `written`), "dry run" (an estimate that isn't that of
    eval's last run) or "real run" (readable, and it says `"dry_run": false`). Only the last is known to be a real
    run: the files say nothing else about it."""
    try:
        estimate = json.loads(config.estimate_path(cfg).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return "missing"
    except (OSError, ValueError):
        return "unreadable"
    if not isinstance(estimate, dict) or not isinstance(estimate.get("dry_run"), bool):
        return "unreadable"
    if estimate["dry_run"] is False:
        return "real run"
    try:
        datetime.fromisoformat(estimate["written"])
    except (KeyError, TypeError, ValueError):
        return "unreadable"
    return "dry run"


def current_estimate(cfg: Config) -> EstimateCheck:
    """Whether the paid `eval` may be offered (plan item 2.2), judged from the files now. All of these must hold:

    a. `eval`'s last progress record is a dry run's (`dry_run_estimate`);
    b. that record was started from this screen: the launch record exists, its pid is the record's, and its argv has
       `--dry-run`. An estimate made in a terminal gets no run button: the command it covered isn't known here;
    c. no stage of any run has started since the dry run ended (`_stage_records_since`);
    d. the estimate's judge, price and cap are the config's now (`_estimate_problem`).

    No age limit: these cover what changes the cost (the judge cache only grows, which lowers it), and another
    changed setting is refused by the stage's own run guard before anything is paid. The one function the page and
    `launch` both use. Reads only."""
    def no(reason: str) -> EstimateCheck:
        return EstimateCheck(False, reason)

    def again(reason: str) -> EstimateCheck:         # an estimate exists, but it can't be run from
        return EstimateCheck(False, f"{reason}; estimate the cost again")

    try:
        record = progress.read(cfg, "eval")
    except OSError as e:
        return no(f"eval's last run can't be read ({type(e).__name__}: {e})")
    if record is None:
        return no("there is no estimate yet (eval has no run on record)")
    if record.get("status") != "done":
        return no(f"there is no estimate to run from: eval's last run {record.get('status')}; estimate the cost "
                  "before running eval again")
    estimate = dry_run_estimate(cfg, record)
    if estimate is None:
        on_disk = _estimate_on_disk(cfg)
        if on_disk == "dry run":
            return again("the estimate on disk isn't that of eval's last run")
        if on_disk == "real run":
            return no("eval's last run was a real run, so there is no estimate to run from; estimating is only "
                      "needed to run eval again")
        return again(f"eval's last run is done, but its estimate.json is {on_disk}" +
                     (" (it can't be read in full)" if on_disk == "unreadable" else ""))
    launched = read_launch(cfg, "eval")
    if launched is None:
        return again("this estimate wasn't started from this screen (no launch record), so what it covered isn't known")
    if launched.get("pid") != record.get("pid"):
        return again("this estimate wasn't started from this screen (the launch record is another run's), so what it "
                     "covered isn't known")
    if "--dry-run" not in launched["argv"]:
        return again("the launch record isn't a dry run's")
    problem = _estimate_problem(cfg, estimate)
    if problem:
        return again(problem)
    try:
        ended = datetime.fromisoformat(record["ended"])
    except (KeyError, TypeError, ValueError):
        return again("when the dry run ended can't be read")
    since = _stage_records_since(cfg, ended)
    if since:
        return again(since)
    options = launched.get("options")
    options = options if isinstance(options, dict) else {}
    options = {k: v for k, v in options.items() if k not in ("dry_run", "confirmed_usd")}
    options = {**options, "confirmed_usd": float(estimate["cost_usd"])}       # what the button shows, and the stage holds to
    return EstimateCheck(True, None, estimate, run_argv(launched["argv"], estimate["cost_usd"]), options)


def _confirmed(cfg: Config, argv: list[str], estimate_written: str | None) -> None:
    """`launch`'s check for a paid `eval`: raises EvalNotConfirmed unless the estimate is current, `argv` is the one
    it gives and `estimate_written` is the estimate the user saw. Called under `_LAUNCH_GUARD`."""
    check = current_estimate(cfg)
    if not check.current:
        raise EvalNotConfirmed(f"can't start eval: no current estimate: {check.reason}")
    if argv != check.argv:
        raise EvalNotConfirmed("can't start eval: its command isn't the one that was estimated")
    if estimate_written != check.estimate["written"]:
        raise EvalNotConfirmed("can't start eval: the estimate on screen isn't the current one; it was made again "
                               "or replaced since the page was drawn")


def amount_text(cost_usd: float) -> str:
    """The amount to pay, as the run button says it: "about $9.14", and "less than $0.01" below one cent."""
    return "less than $0.01" if cost_usd < 0.01 else f"about ${cost_usd:.2f}"


def run_label(estimate: dict[str, Any]) -> str:
    """The text of the paid run's button, which carries the amount (clicking it is the confirmation):
    calls 0: every judge call is cached, nothing is paid; a judge with no price (not on OpenAI): nothing to pay;
    else "Pay about $9.14 and run"."""
    if estimate["calls"] == 0:
        return "Run: every judge call is cached"
    if estimate["price_per_mtok"] is None:
        return "Run: local judge, nothing to pay"
    return f"Pay {amount_text(estimate['cost_usd'])} and run"


# --------------------------------------------------------------------------------------
# `chunkeval status`, as a subprocess
# --------------------------------------------------------------------------------------

@dataclass(frozen=True)
class StatusResult:
    report: dict[str, Any] | None       # `chunkeval status --json`
    error: str | None                   # why there is none: its stderr
    taken: datetime = field(default_factory=datetime.now)


def fetch_status(config_file: Path, prefix: list[str] | None = None) -> StatusResult:
    """Run `chunkeval status --json --config <file>` and parse its output. Never `status.collect` in this process:
    it loads torch, about 7 s on the finished study."""
    argv = [*(prefix if prefix is not None else COMMAND), "status", "--json", "--config", str(config_file)]
    try:
        done = subprocess.run(argv, cwd=REPO_ROOT, capture_output=True, text=True, timeout=STATUS_TIMEOUT,
                              stdin=subprocess.DEVNULL)
    except (OSError, subprocess.TimeoutExpired) as e:
        return StatusResult(None, f"chunkeval status couldn't run: {type(e).__name__}: {e}")
    if done.returncode != 0:
        return StatusResult(None, done.stderr.strip() or f"chunkeval status exited with code {done.returncode}")
    try:
        report = json.loads(done.stdout)
    except ValueError:
        return StatusResult(None, "chunkeval status printed no JSON" + (f":\n{done.stderr.strip()}" if done.stderr.strip() else ""))
    if not isinstance(report, dict) or not isinstance(report.get("stages"), list):
        return StatusResult(None, "chunkeval status printed JSON of another shape")
    return StatusResult(report, None)


# --------------------------------------------------------------------------------------
# What the page is given
# --------------------------------------------------------------------------------------

@dataclass
class Services:
    """Everything the page reaches outside itself, so a test can replace it: the configs folder, the processes, the
    command prefix, the status subprocess, the launcher, where new experiments check for a data folder and where one's
    own prompt files go."""
    registry: Registry
    configs_dir: Path = CONFIGS_DIR
    default_config: Path | None = None                 # the `--config` of `chunkeval ui`
    prefix: list[str] | None = None                    # None: COMMAND
    status_fetcher: Callable[[Path], StatusResult] | None = None
    launcher: Callable[..., Launched] | None = None
    data_root: Path | None = None                      # None: <repo>/data
    prompts_root: Path | None = None                   # None: <repo>/prompts

    def fetch_status(self, config_file: Path) -> StatusResult:
        return (self.status_fetcher or (lambda path: fetch_status(path, self.prefix)))(config_file)

    def start(self, cfg: Config, stage: str, argv: list[str], options: dict[str, Any] | None,
              estimate_written: str | None = None) -> Launched:
        """Start a stage. `estimate_written` is for a paid `eval` only (`launch` checks it); the launcher gets it
        only then."""
        extra = {} if estimate_written is None else {"estimate_written": estimate_written}
        return (self.launcher or launch)(cfg, stage, argv, options, self.registry, **extra)
