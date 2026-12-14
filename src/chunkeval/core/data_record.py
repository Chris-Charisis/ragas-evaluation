"""The guard on the data folder: what built a stage's output there, and the refusal when a run would replace it.

Why: `config.save_config` guards one run_id's config, but the parsed documents, chunks, vectors and questions
live in `paths.data_dir`, which every run_id with that data dir shares. A config with a new run_id and another
chunk size passed that guard and silently replaced the chunks of a finished study. This is the second guard,
on the data folder, checked by the CLI next to the run's (cli.run_stage), and cleared by the same --accept-config.

What each stage compares is its own business, in its own module (`data_changes`): which files are its output
and which settings decide them. Three of them have a record already: `embed` in the .json next to each .npy,
`filter-qa` in filtered.provenance.json. `parse` and `chunk` have none, so each writes one per corpus, inside
the corpus's folder (data/parsed/<corpus>/_settings.yaml, data/chunks/<corpus>/_settings.yaml): the folder
then carries its record when it is copied (`cp -a data/parsed data/size512/`) and loses it with
`remove-corpus`. It isn't a *.json, which the stages read as documents.

The record is the whole resolved config, as `save_config` dumps it, so a refusal can name the run that built
the data. Only the settings that decide the stage's output are compared (`config.run_config_changes`, limited
to those keys); a setting the code added or removed since doesn't count, as in the run's guard.

The stage writes its record itself (`ensure_record`), per corpus, after its own early checks and right before it
changes anything in that corpus's folder: so a first run stopped by Ctrl+C resumes without --accept-config. A
record whose compared settings are the config's is left alone, so it keeps naming the run whose settings built
the folder, not the last run that shared it. A stage called from Python is unguarded, as before: the guard is
the CLI's.

Outputs without a record (the data folder of a study made before this guard) are refused the same way, once:
`--accept-config` takes them as built by the config in hand, and the stage then writes the record.
"""
from __future__ import annotations

import logging
import os
import tempfile
from pathlib import Path
from typing import Callable, NamedTuple

import yaml

from chunkeval.core import config
from chunkeval.core.schema import Config

log = logging.getLogger(__name__)

RECORD_NAME = "_settings.yaml"
OWN_FOLDER_DOC = "docs/development.md#configs-for-other-experiments"


class DataChange(NamedTuple):
    """Output in the data folder that a stage would replace, with a reason to ask first."""
    where: str                            # the folder (or file) as shown: "data/chunks/papers"
    changed: tuple[str, ...] = ()         # "key: old -> new", one line per corpus and key; empty with `problem`
    built_by: str | None = None           # the run_id the record names, when it names one
    problem: str | None = None            # why there is no record to compare with (none, or unreadable)


class CheckFailed(RuntimeError):
    """A guard couldn't compare, or the stage couldn't go on whatever is accepted (filter-qa: Ollama can't be
    reached for the critic's digest, or filtered.provenance.json can't be read). The stage ends before
    anything is written, also with --accept-config: never go on unchecked."""


def record_path(folder: Path) -> Path:
    return folder / RECORD_NAME


def write_record(folder: Path, cfg: Config) -> Path:
    """Write the record of what builds the output in `folder`: the whole resolved config, dumped as
    `save_config` does. Atomic (a temp file in the folder, then os.replace, as `store.write_json`), so a
    record is never half written, and no temp file is left when the write fails or is interrupted; the
    folder is created."""
    path = record_path(folder)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = tempfile.NamedTemporaryFile("w", dir=path.parent, suffix=".tmp", delete=False, encoding="utf-8")
    try:
        with tmp:
            yaml.safe_dump(config.portable(cfg.model_dump(mode="json")), tmp, sort_keys=False, allow_unicode=True)
        os.replace(tmp.name, path)
    except BaseException:                      # a failure, or Ctrl+C: the old record stays, the temp file goes
        Path(tmp.name).unlink(missing_ok=True)
        raise
    return path


def read_record(folder: Path, sections: tuple[str, ...]) -> tuple[dict | None, str | None]:
    """The record in `folder` as (record, None), or (None, why there is none to compare with): not written,
    or one that can't be read. `sections`: the top-level sections of the record that the stage's settings are
    in: a record without them is as good as none (a comparison would take them for settings the code added)."""
    path = record_path(folder)
    try:
        recorded = yaml.safe_load(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None, "nothing recorded how its output was built"
    except (OSError, ValueError, yaml.YAMLError) as e:        # ValueError: not UTF-8
        return None, f"its record {RECORD_NAME} can't be read ({type(e).__name__})"
    if not isinstance(recorded, dict) or not all(isinstance(recorded.get(s), dict) for s in sections):
        return None, f"its record {RECORD_NAME} can't be read (it is not a config)"
    return recorded, None


def ensure_record(folder: Path, cfg: Config, only: Callable[[tuple[str, ...]], bool],
                  sections: tuple[str, ...]) -> Path:
    """What a stage calls right before it first changes anything in `folder`: make sure the record names the
    config that builds it. A record whose compared settings (`only`, as in `check_folder`) are those of `cfg`
    is left as it is, so it keeps naming the run whose settings built the folder, not the last run that passed
    through (a run that shares the data dir under the same settings). Otherwise (no record, one that can't be
    read, or a change the CLI let through, accepted or with nothing to protect) it is written."""
    recorded, _ = read_record(folder, sections)
    if recorded is not None and not config.run_config_changes(cfg, recorded, only).changed:
        return record_path(folder)
    return write_record(folder, cfg)


def check_folder(folder: Path, pattern: str, cfg: Config, only: Callable[[tuple[str, ...]], bool],
                 sections: tuple[str, ...]) -> DataChange | None:
    """What `cfg` would change in `folder`, or None. Nothing is written.

    `pattern`: the files that are the stage's output there (`*.json`, `*.jsonl`): without any, there is
    nothing to protect, whatever the record says. With some and no record, or one that can't be read, it is
    a change without a comparison (`problem`). `only`: the keys of the settings that decide the output
    (`config.run_config_changes`). `sections`: see `read_record`."""
    if not any(folder.glob(pattern)):
        return None
    where = config.shown_path(folder)
    recorded, problem = read_record(folder, sections)
    if recorded is None:
        return DataChange(where, problem=problem)
    diff = config.run_config_changes(cfg, recorded, only)
    if diff.code:
        log.info("settings the code added or removed since %s was written, not a change: %s",
                 config.shown_path(record_path(folder)), "; ".join(diff.code))
    if not diff.changed:
        return None
    run = recorded.get("run_id")
    return DataChange(where, tuple(diff.changed), run if isinstance(run, str) else None)


def changes_text(changes: list[DataChange]) -> str:
    """The refusal's lines for the data folder: for each folder, the run that built it when known and
    each changed key, or that nothing recorded how it was built."""
    text = ""
    for c in changes:
        if c.problem:
            text += f"{c.where}: {c.problem}\n"
        else:
            built = f" was built by run {c.built_by} under other settings" if c.built_by else \
                " was built under other settings"
            text += f"{c.where}{built}:\n" + "".join(f"    {line}\n" for line in c.changed)
    return text


def ways_on(command: str, changes: list[DataChange], with_run: bool) -> str:
    """The closing of the refusal: the ways on. `with_run`: the run's own guard objects too, and one
    --accept-config clears both."""
    if with_run:
        text = (f"The stages would replace this run's results, and `{command}` the output above, with ones made "
                f"under these settings. Bump run_id and give this experiment a data folder of its own "
                f"(paths.data_dir; see {OWN_FOLDER_DOC}), or re-run with --accept-config to change this run (its "
                f"old config.yaml is then kept in config_history/) and replace that output")
    else:
        text = (f"`{command}` would replace the output above with one made under these settings. Give this "
                f"experiment a data folder of its own (paths.data_dir; see {OWN_FOLDER_DOC}), or re-run with "
                f"--accept-config to replace the output")
    if any(c.problem for c in changes):
        text += (". Where nothing was recorded, one --accept-config is enough if this config built the output: "
                 "the stage then records it")
    return text


def warn_accepted(changes: list[DataChange]) -> None:
    """--accept-config went ahead: log what it accepted, as `write_config` does for the run's record."""
    for c in changes:
        if c.problem:
            log.warning("%s: %s; --accept-config takes it as built by this config", c.where, c.problem)
        else:
            log.warning("%s now takes output built under changed settings (--accept-config): %s%s", c.where,
                        "; ".join(c.changed), f"; it was built by run {c.built_by}" if c.built_by else "")
