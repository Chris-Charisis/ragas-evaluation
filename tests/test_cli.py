"""cli.py — argument parsing, the stage table, and what `main` does around every stage.

Offline: stage functions are replaced by fakes, Ollama calls by stubs.
"""
import fcntl
import inspect
import json
import os
from contextlib import nullcontext
from datetime import datetime
from pathlib import Path

import pytest
import yaml

from chunkeval import cli
from chunkeval.core import data_record, progress
from chunkeval.core.config import Secrets
from chunkeval.core.lock import StageRunning, stage_lock
from chunkeval.core.schema import Config


@pytest.fixture
def config_file(tmp_path, raw_config) -> Path:
    """The default config with data_dir and runs_dir in a temp dir, as a file for `--config`."""
    raw_config["paths"]["data_dir"] = str(tmp_path / "data")
    raw_config["paths"]["runs_dir"] = str(tmp_path / "runs")
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(raw_config), encoding="utf-8")
    return path


@pytest.fixture
def calls(monkeypatch):
    """Replace every stage function with a fake that records its arguments. With a made-up Weaviate key,
    so that `retrieve` gets past the check for secrets without a .env (a fresh clone or worktree)."""
    recorded: list[dict] = []
    monkeypatch.setenv("WEAVIATE_API_KEY", "key")

    def fake_resolve(target):
        def fake_run(cfg, secrets, **options):
            recorded.append({"target": target, "cfg": cfg, "secrets": secrets, "options": options})
        return fake_run
    monkeypatch.setattr(cli, "resolve", fake_resolve)
    return recorded


@pytest.fixture
def ollama(monkeypatch):
    """Stub out the Ollama preflight and unload; record what was called."""
    from chunkeval.core import llm
    events: list[tuple] = []
    monkeypatch.setattr(llm, "check_ollama", lambda cfg, url, roles: events.append(("check", tuple(roles))))
    monkeypatch.setattr(llm, "unload_ollama_model", lambda url, model: events.append(("unload", model)))
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://localhost:11434/v1")
    return events


# --------------------------------------------------------------------------------------
# The stage table must match the stage code
# --------------------------------------------------------------------------------------

@pytest.mark.parametrize("command", cli.STAGES)
def test_stage_targets_accept_the_cli_options(command, cfg):
    """Every target imports, and its `run` accepts (cfg, secrets, **declared options).

    Fails when an option is added to the CLI but not to the stage's `run` (or the reverse
    for required parameters) — before anyone runs the stage for real.
    """
    stage = cli.STAGES[command]
    options = {"corpora": ["papers"], "limit": 1, "embedders": ["bge_m3"], "recreate": True, "pilot": 2,
               "dry_run": True, "confirmed_usd": 1.0, "corpus": "reports", "yes": True}
    for target in stage.targets:
        function = cli.resolve(target)
        inspect.signature(function).bind(cfg, Secrets(), **{o: options[o] for o in stage.options})


@pytest.mark.parametrize("command", [name for name, stage in cli.STAGES.items() if stage.data_guard])
def test_data_guards_accept_the_cli_options(command, cfg):
    """A stage's guard on the data folder is called like its `run`: (cfg, secrets, **the stage's options)."""
    stage = cli.STAGES[command]
    options = {"corpora": ["papers"], "limit": 1, "embedders": ["bge_m3"], "recreate": True, "pilot": 2,
               "dry_run": True, "confirmed_usd": 1.0, "corpus": "reports", "yes": True}
    inspect.signature(cli.load_data_guard(stage)).bind(cfg, Secrets(), **{o: options[o] for o in stage.options})


def test_the_data_guards_are_on_the_stages_that_replace_shared_output():
    """parse, chunk, embed and filter-qa overwrite the data folder; index and gen-qa already refuse until
    --recreate, and the later stages write to runs/<run_id>/ only."""
    assert {name for name, stage in cli.STAGES.items() if stage.data_guard} == {"parse", "chunk", "embed", "filter-qa"}


def test_every_stage_option_is_registered():
    assert {o for s in cli.STAGES.values() for o in s.options} <= set(cli.OPTIONS)


def test_llm_stages_match_config_roles():
    """Stages with LLM roles (config.STAGE_LLM_ROLES) must exist in the CLI."""
    from chunkeval.core.config import STAGE_LLM_ROLES
    assert set(STAGE_LLM_ROLES) <= set(cli.STAGES)


# --------------------------------------------------------------------------------------
# Argument parsing
# --------------------------------------------------------------------------------------

def test_options_only_where_declared():
    args = cli.build_parser().parse_args(["parse", "--corpus", "papers", "--limit", "2", "-v"])
    assert (args.corpora, args.limit, args.verbose) == (["papers"], 2, True)
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args(["report", "--corpus", "papers"])    # report has no --corpus
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args(["chunk", "--limit", "2"])           # it would replace the corpus's chunk files


@pytest.mark.parametrize("value", ["0", "-1", "two"])
def test_limit_must_be_positive_int(value):
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args(["parse", "--limit", value])


@pytest.mark.parametrize("value, expected", [("0", 0.0), ("9.14", 9.14), ("0.004", 0.004), ("1e2", 100.0)])
def test_confirmed_usd_is_an_amount(value, expected):
    args = cli.build_parser().parse_args(["eval", "--confirmed-usd", value])
    assert args.confirmed_usd == expected
    assert cli.build_parser().parse_args(["eval"]).confirmed_usd is None


@pytest.mark.parametrize("value", ["-1", "-0.01", "nan", "NaN", "inf", "-inf", "Infinity", "ten", ""])
def test_confirmed_usd_refuses_what_is_no_finite_amount(value):
    """NaN would pass every check (`cost > nan` is False), and inf every amount."""
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args(["eval", "--confirmed-usd", value])


def test_confirmed_usd_is_an_option_of_eval_only():
    assert "confirmed_usd" in cli.STAGES["eval"].options
    assert [name for name, stage in cli.STAGES.items() if "confirmed_usd" in stage.options] == ["eval"]
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args(["report", "--confirmed-usd", "1"])


def test_default_corpora_are_all_configured(cfg):
    args = cli.build_parser().parse_args(["parse"])
    assert cli.stage_options(cli.STAGES["parse"], args, cfg) == {"corpora": list(cfg.paths.corpora), "limit": None}


@pytest.mark.parametrize("stage", ["index", "gen-qa"])
def test_recreate_is_off_unless_given(cfg, stage):
    for argv, recreate in (([stage], False), ([stage, "--recreate"], True)):
        args = cli.build_parser().parse_args(argv)
        assert cli.stage_options(cli.STAGES[stage], args, cfg)["recreate"] is recreate


def test_repeated_corpus_deduplicated_in_order(cfg):
    args = cli.build_parser().parse_args(["chunk", "--corpus", "reports", "--corpus", "papers", "--corpus", "reports"])
    assert cli.stage_options(cli.STAGES["chunk"], args, cfg)["corpora"] == ["reports", "papers"]


def test_unknown_corpus_rejected(cfg):
    args = cli.build_parser().parse_args(["parse", "--corpus", "books"])
    with pytest.raises(SystemExit, match="unknown corpus"):
        cli.stage_options(cli.STAGES["parse"], args, cfg)


def test_default_embedders_primary_first(cfg):
    args = cli.build_parser().parse_args(["embed"])
    assert cli.stage_options(cli.STAGES["embed"], args, cfg)["embedders"] == [cfg.embedding.primary, *cfg.embedding.secondary]
    args = cli.build_parser().parse_args(["embed", "--embedder", "qwen3_06b", "--embedder", "qwen3_06b"])
    assert cli.stage_options(cli.STAGES["embed"], args, cfg)["embedders"] == ["qwen3_06b"]


def test_unknown_embedder_rejected(cfg):
    args = cli.build_parser().parse_args(["embed", "--embedder", "bge-m3"])
    with pytest.raises(SystemExit, match="unknown embedder"):
        cli.stage_options(cli.STAGES["embed"], args, cfg)


def test_ollama_models_per_stage(cfg):
    assert cli.ollama_models("parse", cfg) == []
    assert cli.ollama_models("gen-qa", cfg) == [cfg.llm.qa_generator.model]
    assert cli.ollama_models("eval", cfg) == []              # judges are OpenAI
    cfg.llm.judge.provider = "ollama"
    assert cli.ollama_models("eval", cfg) == [cfg.llm.judge.model]


# --------------------------------------------------------------------------------------
# main: what happens around every stage
# --------------------------------------------------------------------------------------

def test_main_runs_stage_saves_config_and_logs(config_file, calls, tmp_path):
    cli.main(["parse", "--config", str(config_file), "--limit", "2"])

    assert len(calls) == 1
    call = calls[0]
    assert call["target"] == "chunkeval.corpus.parsing:run"
    assert isinstance(call["cfg"], Config) and isinstance(call["secrets"], Secrets)
    assert call["options"] == {"corpora": ["papers", "reports"], "limit": 2}

    run = tmp_path / "runs" / call["cfg"].run_id
    assert (run / "config.yaml").exists()
    logs = list((run / "logs").glob("parse_*.log"))
    assert len(logs) == 1 and "stage parse done" in logs[0].read_text(encoding="utf-8")


def test_main_runs_all_targets_in_order(config_file, calls):
    cli.main(["retrieve", "--config", str(config_file)])
    assert [c["target"] for c in calls] == list(cli.STAGES["retrieve"].targets)
    cfg = calls[0]["cfg"]
    assert all(c["options"] == {"corpora": list(cfg.paths.corpora), "embedders": cfg.retrieval.embedders}
               for c in calls)                                   # the same options for both targets


def test_retrieve_embedders_default_to_the_retrieval_config(cfg):
    cfg.retrieval.embedders = ["bge_m3"]
    args = cli.build_parser().parse_args(["retrieve"])
    assert cli.stage_options(cli.STAGES["retrieve"], args, cfg)["embedders"] == ["bge_m3"]
    args = cli.build_parser().parse_args(["embed"])                # embed still embeds every model
    assert cli.stage_options(cli.STAGES["embed"], args, cfg)["embedders"] == ["bge_m3", "qwen3_06b"]


def test_main_stage_failure_exits_1_and_logs_traceback(config_file, monkeypatch, tmp_path):
    def broken(cfg, secrets, **options):
        raise ValueError("boom")
    monkeypatch.setattr(cli, "resolve", lambda target: broken)
    with pytest.raises(SystemExit) as e:
        cli.main(["parse", "--config", str(config_file)])
    assert e.value.code == 1
    log = next((tmp_path / "runs").rglob("parse_*.log")).read_text(encoding="utf-8")
    assert "stage parse failed" in log and "ValueError: boom" in log


def test_main_ctrl_c_exits_130(config_file, monkeypatch):
    def interrupted(cfg, secrets, **options):
        raise KeyboardInterrupt
    monkeypatch.setattr(cli, "resolve", lambda target: interrupted)
    with pytest.raises(SystemExit) as e:
        cli.main(["parse", "--config", str(config_file)])
    assert e.value.code == 130


def test_main_missing_secret_stops_before_any_work(config_file, calls, monkeypatch):
    monkeypatch.setattr(cli.config, "load_secrets", lambda: Secrets())
    with pytest.raises(SystemExit, match="OLLAMA_BASE_URL"):
        cli.main(["gen-qa", "--config", str(config_file)])
    assert calls == []


def test_main_llm_stage_preflight_and_unload(config_file, calls, ollama):
    cli.main(["gen-qa", "--config", str(config_file), "--corpus", "papers"])
    assert ollama[0] == ("check", ("qa_generator",))         # preflight before the stage, on its own model only
    assert calls and calls[0]["options"] == {"corpora": ["papers"], "limit": None, "recreate": False}
    assert ollama[-1][0] == "unload"                         # GPU freed after it


def test_main_unloads_even_when_stage_fails(config_file, monkeypatch, ollama):
    def broken(cfg, secrets, **options):
        raise RuntimeError("generation crashed")
    monkeypatch.setattr(cli, "resolve", lambda target: broken)
    with pytest.raises(SystemExit):
        cli.main(["gen-qa", "--config", str(config_file)])
    assert any(event == "unload" for event, _ in ollama)


def test_main_refuses_a_changed_config_before_any_work(config_file, calls, tmp_path):
    """Exit code 1, the stage not called, the refusal in the log; --accept-config goes ahead."""
    cli.main(["chunk", "--config", str(config_file)])
    raw = yaml.safe_load(config_file.read_text(encoding="utf-8"))
    raw["retrieval"]["k_max"] = 10
    config_file.write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(SystemExit) as e:
        cli.main(["retrieve", "--config", str(config_file)])
    assert e.value.code == 1 and len(calls) == 1
    run = tmp_path / "runs" / raw["run_id"]
    log = next((run / "logs").glob("retrieve_*.log")).read_text(encoding="utf-8")
    assert "retrieval.k_max: 20 -> 10" in log and "stage retrieve" not in log

    cli.main(["retrieve", "--config", str(config_file), "--accept-config"])
    assert len(calls) == 3 and len(list((run / "config_history").glob("config_*.yaml"))) == 1
    with pytest.raises(SystemExit):                                      # no run record to guard
        cli.build_parser().parse_args(["remove-corpus", "reports", "--accept-config"])


def test_remove_corpus_needs_its_name_and_leaves_the_run_record_alone(config_file, calls, monkeypatch, tmp_path):
    """remove-corpus takes the corpus as an argument (no default: it never means "every corpus"),
    previews unless --yes, and doesn't overwrite a run's config.yaml."""
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args(["remove-corpus"])
    monkeypatch.setattr(cli.config, "load_secrets", lambda: Secrets(weaviate_api_key="w"))
    cli.main(["remove-corpus", "reports", "--config", str(config_file)])
    assert calls[0]["options"] == {"corpus": "reports", "yes": False}
    run = tmp_path / "runs" / calls[0]["cfg"].run_id
    assert not (run / "config.yaml").exists() and list((run / "logs").glob("remove-corpus_*.log"))


def test_export_ragas_leaves_the_run_record_alone(config_file, calls, tmp_path):
    """export-ragas only reads a run: it runs under a config the run's record differs from, and neither
    guards nor rewrites that record."""
    run = tmp_path / "runs" / yaml.safe_load(config_file.read_text(encoding="utf-8"))["run_id"]
    run.mkdir(parents=True)
    (run / "config.yaml").write_text("retrieval:\n  k_max: 10\n", encoding="utf-8")
    with pytest.raises(SystemExit):                                      # no run record to guard
        cli.build_parser().parse_args(["export-ragas", "--accept-config"])
    cli.main(["export-ragas", "--config", str(config_file)])
    assert [c["target"] for c in calls] == list(cli.STAGES["export-ragas"].targets)
    assert (run / "config.yaml").read_text(encoding="utf-8") == "retrieval:\n  k_max: 10\n"


def test_main_non_llm_stage_never_touches_ollama(config_file, calls, ollama):
    cli.main(["chunk", "--config", str(config_file)])
    assert ollama == []


# --------------------------------------------------------------------------------------
# One stage at a time: the lock on <runs_dir>/.lock
# --------------------------------------------------------------------------------------

def make_config(config_file: Path, name: str, run_id: str | None = None, k_max: int | None = None) -> Path:
    """A copy of `config_file` named `name`, with its own run_id and retrieval.k_max when given. Its data_dir is
    in tmp_path too (these stages are fakes, but a test must never point at the real data/)."""
    raw = yaml.safe_load(config_file.read_text(encoding="utf-8"))
    raw["paths"]["data_dir"] = str(config_file.parent / "data")
    raw["run_id"] = run_id or raw["run_id"]
    raw["retrieval"]["k_max"] = k_max or raw["retrieval"]["k_max"]
    path = config_file.with_name(name)
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    return path


@pytest.fixture
def during_a_stage(monkeypatch, ollama):
    """`during(outer_argv, inside)`: run `outer_argv` through cli.main with fake stage functions, one of which
    calls `inside()` while it runs, so the lock is held by `outer_argv`'s stage. Returns the (target, run_id) of
    every stage function called. What `inside` raises is raised again after the outer stage is over: the
    stage itself would turn it into exit code 1. With the `ollama` stubs, so that a test that fails because
    the lock let an LLM stage through never reaches the real Ollama (nor unloads a model a real stage uses)."""
    def during(outer_argv: list[str], inside) -> list[tuple[str, str]]:
        called: list[tuple[str, str]] = []
        problem: list[BaseException] = []

        def fake_resolve(target):
            def fake_run(cfg, secrets, **options):
                called.append((target, cfg.run_id))
                if len(called) == 1:
                    try:
                        inside()
                    except BaseException as e:
                        problem.append(e)
            return fake_run
        monkeypatch.setattr(cli, "resolve", fake_resolve)
        cli.main(outer_argv)
        if problem:
            raise problem[0]
        return called
    return during


def test_a_second_stage_is_refused_while_one_runs(config_file, tmp_path, during_a_stage, caplog):
    outer = make_config(config_file, "outer.yaml", run_id="outer-v1.0")
    other = make_config(config_file, "other.yaml", run_id="other-v1.0")

    def inside():
        with pytest.raises(SystemExit) as e:
            cli.main(["chunk", "--config", str(other)])
        assert e.value.code == 1

    called = during_a_stage(["parse", "--config", str(outer)], inside)
    assert called == [("chunkeval.corpus.parsing:run", "outer-v1.0")]            # chunk's function never ran
    refusal = [r for r in caplog.records if "can't start stage chunk" in r.getMessage()]
    assert len(refusal) == 1 and refusal[0].exc_info is None                     # no traceback
    assert "stage parse of run outer-v1.0 is running" in refusal[0].getMessage()
    assert not (tmp_path / "runs" / "other-v1.0").exists()                      # no run folder, no log file
    assert (tmp_path / "runs" / "outer-v1.0" / "config.yaml").exists()


REFUSED = [[name, "reports"] if name == "remove-corpus" else [name] for name in cli.STAGES] + [["eval", "--dry-run"]]


@pytest.mark.parametrize("argv", REFUSED, ids=[" ".join(a) for a in REFUSED])
def test_every_command_is_refused_while_a_stage_runs(argv, config_file, tmp_path, during_a_stage, ollama, monkeypatch,
                                                      caplog):
    """Also the commands that only read or remove (`report`, `export-ragas`, `remove-corpus`, `eval --dry-run`):
    each touches files the running stage may be changing."""
    monkeypatch.setattr(cli.config, "load_secrets", lambda: Secrets(
        openai_api_key="k", weaviate_api_key="k", ollama_base_url="http://localhost:11434/v1"))
    outer = make_config(config_file, "outer.yaml", run_id="outer-v1.0")
    other = make_config(config_file, "other.yaml", run_id="other-v1.0")

    def inside():
        with pytest.raises(SystemExit) as e:
            cli.main([*argv, "--config", str(other)])
        assert e.value.code == 1

    called = during_a_stage(["parse", "--config", str(outer)], inside)
    assert called == [("chunkeval.corpus.parsing:run", "outer-v1.0")]
    assert f"can't start stage {argv[0]}: stage parse of run outer-v1.0 is running" in caplog.text
    assert not (tmp_path / "runs" / "other-v1.0").exists()
    assert ollama == []                                                          # no preflight, no unload


FAILS_ITS_CHECKS = [pytest.param(["gen-qa"], "OLLAMA_BASE_URL", id="missing secret"),
                    pytest.param(["parse", "--corpus", "books"], "unknown corpus", id="unknown corpus")]


@pytest.mark.parametrize("argv, problem", FAILS_ITS_CHECKS)
def test_a_call_that_fails_its_checks_names_that_problem_also_while_a_stage_runs(
        argv, problem, config_file, during_a_stage, monkeypatch, caplog):
    """The lock comes after the checks of the config, the secrets and the options: such a call has nothing to
    do with the stage that runs, and says what is wrong with it, not "can't start"."""
    monkeypatch.setattr(cli.config, "load_secrets", lambda: Secrets())          # no key at all: `parse` needs none
    outer = make_config(config_file, "outer.yaml", run_id="outer-v1.0")
    other = make_config(config_file, "other.yaml", run_id="other-v1.0")

    def inside():
        with pytest.raises(SystemExit, match=problem):
            cli.main([*argv, "--config", str(other)])
        assert "can't start" not in caplog.text

    during_a_stage(["parse", "--config", str(outer)], inside)


@pytest.mark.parametrize("argv, problem", FAILS_ITS_CHECKS)
def test_a_call_that_fails_its_checks_makes_no_lock_file(argv, problem, config_file, calls, ollama, monkeypatch,
                                                         tmp_path):
    monkeypatch.setattr(cli.config, "load_secrets", lambda: Secrets())
    with pytest.raises(SystemExit, match=problem):
        cli.main([*argv, "--config", str(make_config(config_file, "first.yaml"))])
    assert calls == [] and ollama == []
    assert not (tmp_path / "runs").exists()                                      # not even the folder of the lock


def test_a_refused_stage_leaves_the_recorded_config_alone_also_with_accept_config(
        config_file, tmp_path, during_a_stage, calls):
    cli.main(["chunk", "--config", str(make_config(config_file, "first.yaml"))])
    record = tmp_path / "runs" / yaml.safe_load(config_file.read_text(encoding="utf-8"))["run_id"]
    recorded = (record / "config.yaml").read_bytes()
    logs = sorted(p.name for p in (record / "logs").iterdir())
    changed = make_config(config_file, "changed.yaml", k_max=10)
    outer = make_config(config_file, "outer.yaml", run_id="outer-v1.0")

    def inside():
        for flags in ([], ["--accept-config"]):
            with pytest.raises(SystemExit) as e:
                cli.main(["retrieve", "--config", str(changed), *flags])
            assert e.value.code == 1

    during_a_stage(["parse", "--config", str(outer)], inside)
    assert (record / "config.yaml").read_bytes() == recorded
    assert not (record / "config_history").exists()
    assert sorted(p.name for p in (record / "logs").iterdir()) == logs           # not even a log file


def test_a_refusal_does_not_damage_the_details_of_the_running_stage(config_file, tmp_path, during_a_stage, caplog):
    outer = make_config(config_file, "outer.yaml", run_id="outer-v1.0")
    other = make_config(config_file, "other.yaml", run_id="other-v1.0")
    lock_file = tmp_path / "runs" / ".lock"
    seen = []

    def inside():
        before = lock_file.read_bytes()
        for _ in range(2):
            caplog.clear()
            with pytest.raises(SystemExit):
                cli.main(["chunk", "--config", str(other)])
            seen.append("stage parse of run outer-v1.0 is running" in caplog.text)
        assert lock_file.read_bytes() == before and before

    during_a_stage(["parse", "--config", str(outer)], inside)
    assert seen == [True, True]


@pytest.mark.parametrize("ending, code", [("done", None), ("fails", 1), ("ctrl-c", 130)])
def test_the_lock_is_free_after_a_stage_however_it_ends(ending, code, config_file, calls, monkeypatch, tmp_path):
    recording = cli.resolve                                                      # the fake of `calls`

    def ends(cfg, secrets, **options):
        raise {"fails": RuntimeError("boom"), "ctrl-c": KeyboardInterrupt()}[ending]
    if code:
        monkeypatch.setattr(cli, "resolve", lambda target: ends)
    with pytest.raises(SystemExit) if code else nullcontext() as e:
        cli.main(["parse", "--config", str(make_config(config_file, "first.yaml"))])
    assert code is None or e.value.code == code
    assert (tmp_path / "runs" / ".lock").read_bytes() == b""

    monkeypatch.setattr(cli, "resolve", recording)
    cli.main(["chunk", "--config", str(make_config(config_file, "other.yaml", run_id="other-v1.0"))])
    assert calls[-1]["target"] == "chunkeval.corpus.chunking:run"               # the next stage ran


def test_the_lock_is_free_after_the_config_guard_refuses(config_file, calls, tmp_path):
    first = make_config(config_file, "first.yaml")
    cli.main(["chunk", "--config", str(first)])
    with pytest.raises(SystemExit) as e:
        cli.main(["retrieve", "--config", str(make_config(config_file, "changed.yaml", k_max=10))])
    assert e.value.code == 1 and len(calls) == 1                                 # refused by the guard, not the lock
    assert (tmp_path / "runs" / ".lock").read_bytes() == b""
    cli.main(["embed", "--config", str(first)])
    assert len(calls) == 2


@pytest.mark.parametrize("fails", [False, True])
def test_the_lock_is_still_held_while_the_models_are_unloaded(fails, config_file, calls, ollama, monkeypatch, tmp_path):
    """The GPU is free only after the unload, so a next stage must not start before it."""
    from chunkeval.core import llm
    first = make_config(config_file, "first.yaml")
    cfg = cli.config.load_config(first)
    during_unload = []

    def unload(url, model):
        try:
            with stage_lock(cfg, "other"):
                during_unload.append("free")
        except StageRunning:
            during_unload.append("held")
    monkeypatch.setattr(llm, "unload_ollama_model", unload)
    if fails:
        def broken(cfg, secrets, **options):
            raise RuntimeError("generation crashed")
        monkeypatch.setattr(cli, "resolve", lambda target: broken)
    with pytest.raises(SystemExit) if fails else nullcontext():
        cli.main(["gen-qa", "--config", str(first)])
    assert during_unload == ["held"]
    assert (tmp_path / "runs" / ".lock").read_bytes() == b""


def test_a_held_lock_with_unreadable_details_is_a_clean_refusal_from_main(config_file, calls, caplog, tmp_path):
    lock_file = tmp_path / "runs" / ".lock"
    lock_file.parent.mkdir()
    fd = os.open(lock_file, os.O_RDWR | os.O_CREAT)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        os.write(fd, b'{"stage": "gen-')                                          # half written
        with pytest.raises(SystemExit) as e:
            cli.main(["parse", "--config", str(make_config(config_file, "first.yaml"))])
    finally:
        os.close(fd)
    assert e.value.code == 1 and calls == []
    assert "can't start stage parse: another stage is running" in caplog.text
    assert all(r.exc_info is None for r in caplog.records)
    assert lock_file.read_bytes() == b'{"stage": "gen-'


# --------------------------------------------------------------------------------------
# Progress: runs/<run_id>/stages/<stage>.json (core/progress.py)
# --------------------------------------------------------------------------------------

def stage_record(config_file: Path, command: str) -> Path:
    """Where `command`'s progress file is, under config_file's run_id and runs_dir."""
    raw = yaml.safe_load(config_file.read_text(encoding="utf-8"))
    return Path(raw["paths"]["runs_dir"]) / raw["run_id"] / "stages" / f"{command}.json"


def record_of(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def reports_things(monkeypatch, command: str, then=None) -> dict:
    """Every stage function becomes one that reports 3 things (`step("things", 3)`, three `advance`s), then does
    `then()`. `seen["start"]`: `command`'s file as the function found it, before it reported anything."""
    seen: dict = {}

    def fake_run(cfg, secrets, **options):
        seen["start"] = record_of(progress.stage_file(cfg, command))
        progress.step("things", 3)
        for _ in range(3):
            progress.advance()
        if then:
            then()
    monkeypatch.setattr(cli, "resolve", lambda target: fake_run)
    return seen


def test_a_stage_that_finishes_leaves_a_done_file_with_its_counts(config_file, monkeypatch, tmp_path):
    seen = reports_things(monkeypatch, "parse")
    before = datetime.now().replace(microsecond=0)
    cli.main(["parse", "--config", str(config_file)])

    record = record_of(stage_record(config_file, "parse"))
    assert (record["stage"], record["status"], record["error"], record["ended"] is None) == ("parse", "done", None, False)
    assert (record["step"], record["done"], record["total"]) == ("things", 3, 3)
    assert record["pid"] == os.getpid() and record["run_id"] == yaml.safe_load(config_file.read_text())["run_id"]
    for field in ("started", "updated", "ended", "step_started"):
        stamp = datetime.fromisoformat(record[field])
        assert stamp.microsecond == 0 and before <= stamp <= datetime.now()
    log_file = Path(record["log"])
    assert log_file.is_absolute() and log_file.exists()
    assert [log_file] == list((tmp_path / "runs" / record["run_id"] / "logs").glob("parse_*.log"))
    assert "stage parse done" in log_file.read_text(encoding="utf-8")

    start = seen["start"]                                       # what the stage found when it began
    assert (start["status"], start["ended"], start["step"], start["done"], start["pid"]) == (
        "running", None, None, 0, os.getpid())
    assert start["log"] == record["log"]


@pytest.mark.parametrize("command", [name for name in cli.STAGES])
def test_every_command_leaves_a_progress_file(command, config_file, calls, ollama, monkeypatch):
    """Not only the long stages: the file is written for every command that reaches `run_stage`."""
    monkeypatch.setattr(cli.config, "load_secrets", lambda: Secrets(
        openai_api_key="k", weaviate_api_key="k", ollama_base_url="http://localhost:11434/v1"))
    argv = [command, "reports"] if command == "remove-corpus" else [command]
    cli.main([*argv, "--config", str(config_file)])
    record = record_of(stage_record(config_file, command))
    assert (record["stage"], record["status"], record["error"]) == (command, "done", None)


def test_a_failing_stage_leaves_a_failed_file_with_the_error_and_no_traceback(config_file, monkeypatch):
    def fails():
        raise ValueError("boom")
    reports_things(monkeypatch, "parse", then=fails)
    with pytest.raises(SystemExit) as e:
        cli.main(["parse", "--config", str(config_file)])
    assert e.value.code == 1
    path = stage_record(config_file, "parse")
    record = record_of(path)
    assert (record["status"], record["error"]) == ("failed", "ValueError: boom")
    assert (record["done"], record["total"]) == (3, 3) and record["ended"] is not None       # the counts reached the disk
    assert "Traceback" not in path.read_text(encoding="utf-8")
    assert "Traceback" in Path(record["log"]).read_text(encoding="utf-8")                    # it stays in the log


def test_a_stage_stopped_by_ctrl_c_leaves_a_stopped_file(config_file, monkeypatch):
    def stops():
        raise KeyboardInterrupt
    reports_things(monkeypatch, "parse", then=stops)
    with pytest.raises(SystemExit) as e:
        cli.main(["parse", "--config", str(config_file)])
    assert e.value.code == 130
    record = record_of(stage_record(config_file, "parse"))
    assert (record["status"], record["error"], record["done"]) == ("stopped", None, 3)
    assert record["ended"] is not None


def test_the_file_is_final_before_the_models_are_unloaded_and_the_lock_released(config_file, monkeypatch, ollama):
    """The UI reads "done" while the lock is still held for the unload: never "running" after the stage's end."""
    from chunkeval.core import llm
    seen = []
    monkeypatch.setattr(llm, "unload_ollama_model",
                        lambda url, model: seen.append(record_of(stage_record(config_file, "gen-qa"))["status"]))
    reports_things(monkeypatch, "gen-qa")
    cli.main(["gen-qa", "--config", str(config_file)])
    assert seen == ["done"]


@pytest.mark.parametrize("raised, code, status, error", [
    (data_record.CheckFailed("filtered.provenance.json can't be read"), 1, "failed",
     "CheckFailed: filtered.provenance.json can't be read"),
    (RuntimeError("bad chunk file"), 1, "failed", "RuntimeError: bad chunk file"),
    (KeyboardInterrupt(), 130, "stopped", None),
])
def test_a_check_of_the_settings_that_cannot_finish_is_recorded(raised, code, status, error, config_file, calls,
                                                                 monkeypatch):
    """Failed or stopped, also during the guard check, and no stage function called."""
    def guard(*args, **kwargs):
        raise raised
    monkeypatch.setattr(cli, "load_data_guard", lambda stage: guard)
    with pytest.raises(SystemExit) as e:
        cli.main(["chunk", "--config", str(config_file), "--accept-config"])
    assert e.value.code == code and calls == []
    record = record_of(stage_record(config_file, "chunk"))
    assert (record["status"], record["error"]) == (status, error)
    assert record["ended"] is not None and record["step"] is None


def test_a_refused_stage_leaves_a_refused_file_with_the_refusal(config_file, calls, caplog):
    cli.main(["chunk", "--config", str(config_file)])
    raw = yaml.safe_load(config_file.read_text(encoding="utf-8"))
    raw["retrieval"]["k_max"] = 10
    config_file.write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(SystemExit) as e:
        cli.main(["retrieve", "--config", str(config_file)])
    assert e.value.code == 1 and len(calls) == 1

    record = record_of(stage_record(config_file, "retrieve"))
    assert record["status"] == "refused" and record["ended"] is not None
    assert "retrieval.k_max: 20 -> 10" in record["error"] and "--accept-config" in record["error"]
    assert [r.getMessage() for r in caplog.records if r.levelname == "ERROR"] == [record["error"]]   # what the console showed
    assert record["step"] is None and (record["done"], record["total"]) == (0, 0)

    cli.main(["retrieve", "--config", str(config_file), "--accept-config"])            # the next invocation replaces it
    assert (record_of(stage_record(config_file, "retrieve"))["status"],
            record_of(stage_record(config_file, "retrieve"))["error"]) == ("done", None)


def test_a_data_guard_refusal_is_recorded_as_refused_too(config_file, calls, monkeypatch):
    change = data_record.DataChange("data/chunks/papers", ("chunking.target_tokens: 256 -> 512",), built_by="base-v1.0")
    monkeypatch.setattr(cli, "load_data_guard", lambda stage: (lambda *args, **kwargs: [change]))
    with pytest.raises(SystemExit) as e:
        cli.main(["chunk", "--config", str(config_file)])
    assert e.value.code == 1 and calls == []
    record = record_of(stage_record(config_file, "chunk"))
    assert record["status"] == "refused" and "chunking.target_tokens: 256 -> 512" in record["error"]


def test_a_lock_refusal_writes_no_file_and_leaves_the_running_stages_file_alone(config_file, tmp_path, during_a_stage,
                                                                                monkeypatch):
    """The second stage is refused before it opens a log or a progress file: it can't overwrite the file of the
    stage that runs, not even a file of the same name (`parse` again), and makes none of its own (`chunk`)."""
    monkeypatch.setattr(progress, "WRITE_EVERY", 1e6)           # the running stage's own writer stays out of the comparison
    outer = make_config(config_file, "outer.yaml")
    same_run = make_config(config_file, "same_run.yaml")
    running = stage_record(config_file, "parse")
    seen = {}

    def inside():
        progress.step("things", 3)
        progress.advance()
        seen["before"] = running.read_bytes()
        assert record_of(running)["status"] == "running"
        for argv in (["parse"], ["chunk"], ["parse", "--accept-config"]):
            with pytest.raises(SystemExit) as e:
                cli.main([*argv, "--config", str(same_run)])
            assert e.value.code == 1
        assert running.read_bytes() == seen["before"]                      # byte for byte
        assert sorted(p.name for p in running.parent.iterdir()) == ["parse.json"]     # no chunk.json, no temp file

    during_a_stage(["parse", "--config", str(outer)], inside)
    assert record_of(running)["status"] == "done"                          # the stage's own end is what is on disk
    assert (record_of(running)["step"], record_of(running)["done"]) == ("things", 1)
    logs = list((tmp_path / "runs" / record_of(running)["run_id"] / "logs").iterdir())
    assert len(logs) == 1 and logs[0].name.startswith("parse_")            # the refused stages opened no log either


@pytest.mark.parametrize("how", ["done", "fails", "ctrl-c", "refused"])
def test_a_stages_folder_that_cannot_be_made_does_not_stop_the_stage(how, config_file, calls, monkeypatch, caplog,
                                                                     tmp_path):
    """A file named `stages` in the run folder: the stage runs and ends as it would without progress, with its exit code,
    its log messages and its log file closed; only a warning says the progress file couldn't be written."""
    import logging
    run = tmp_path / "runs" / yaml.safe_load(config_file.read_text(encoding="utf-8"))["run_id"]
    run.mkdir(parents=True)
    (run / "stages").write_text("in the way", encoding="utf-8")
    if how == "refused":
        cli.main(["chunk", "--config", str(config_file)])
        raw = yaml.safe_load(config_file.read_text(encoding="utf-8"))
        raw["retrieval"]["k_max"] = 10
        config_file.write_text(yaml.safe_dump(raw), encoding="utf-8")
        argv, code = ["retrieve", "--config", str(config_file)], 1
    else:
        argv, code = ["parse", "--config", str(config_file)], {"done": None, "fails": 1, "ctrl-c": 130}[how]
        if code:
            def ends(cfg, secrets, **options):
                raise RuntimeError("boom") if how == "fails" else KeyboardInterrupt()
            monkeypatch.setattr(cli, "resolve", lambda target: ends)
    caplog.clear()
    with pytest.raises(SystemExit) if code else nullcontext() as e:
        cli.main(argv)
    assert code is None or e.value.code == code
    warnings = [r for r in caplog.records if "could not write" in r.getMessage()]
    assert len(warnings) == 1 and "stages" in warnings[0].getMessage()
    assert (run / "stages").read_text(encoding="utf-8") == "in the way"
    logs = run / "logs"
    assert not any(isinstance(h, logging.FileHandler) and Path(h.baseFilename).parent == logs
                   for h in logging.getLogger().handlers)                       # the log file is closed
    text = "".join(p.read_text(encoding="utf-8") for p in logs.glob(f"{argv[0]}_*.log"))
    assert {"done": "stage parse done", "fails": "stage parse failed", "ctrl-c": "stage parse interrupted",
            "refused": "retrieval.k_max: 20 -> 10"}[how] in text
    assert progress._current is None


# --------------------------------------------------------------------------------------
# `chunkeval ui`
# --------------------------------------------------------------------------------------

@pytest.fixture
def exec_calls(monkeypatch):
    """Replace the exec of the Streamlit server: records (path, argv) and returns."""
    calls = []
    monkeypatch.setattr(cli.os, "execv", lambda path, argv: calls.append((path, argv)))
    return calls


def test_ui_starts_streamlit_on_this_computer_only_with_telemetry_off(exec_calls):
    import sys
    cli.main(["ui", "--config", "configs/smoke.yaml", "--port", "8600"])
    (path, argv), = exec_calls
    assert path == sys.executable and argv[:4] == [sys.executable, "-m", "streamlit", "run"]
    assert Path(argv[4]).name == "app.py" and Path(argv[4]).parent.name == "ui" and Path(argv[4]).exists()
    flags = dict(zip(argv[5:], argv[6:]))
    assert flags["--server.address"] == "127.0.0.1"
    assert flags["--server.port"] == "8600"
    assert flags["--browser.gatherUsageStats"] == "false"            # telemetry off
    assert flags["--server.showEmailPrompt"] == "false"              # nothing waits for a keyboard
    assert flags["--server.fileWatcherType"] == "none"               # no re-import of ui/ that empties the registry
    assert flags["--client.toolbarMode"] == "minimal"                # no Deploy button, no developer menu (Clear cache)
    assert argv[-3:] == ["--", "--config", "configs/smoke.yaml"]     # the app's own arguments


def test_ui_defaults_are_port_8501_and_the_default_config(exec_calls):
    cli.main(["ui"])
    argv = exec_calls[0][1]
    assert argv[argv.index("--server.port") + 1] == "8501"
    assert argv[-2:] == ["--config", "configs/default.yaml"]


def test_ui_without_streamlit_says_how_to_start_it_and_exits_1(exec_calls, monkeypatch, capsys):
    import importlib.util
    real = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec", lambda name, *a: None if name == "streamlit" else real(name, *a))
    with pytest.raises(SystemExit) as e:
        cli.main(["ui"])
    assert e.value.code == 1 and exec_calls == []
    err = capsys.readouterr().err
    assert err.count("\n") == 1 and "uv run --group ui chunkeval ui" in err


def test_ui_is_no_stage_it_takes_no_lock_reads_no_config_and_writes_nothing(exec_calls, monkeypatch, tmp_path):
    def not_called(*args, **kwargs):
        raise AssertionError("a stage's step was taken")

    monkeypatch.setattr(cli, "stage_lock", not_called)
    monkeypatch.setattr(cli.config, "load_config", not_called)
    monkeypatch.setattr(cli.config, "load_secrets", not_called)
    monkeypatch.setattr(cli, "add_log_file", not_called)
    monkeypatch.chdir(tmp_path)
    cli.main(["ui", "--config", str(tmp_path / "missing.yaml")])    # not even looked at: the app does that
    assert "ui" not in cli.STAGES
    assert len(exec_calls) == 1 and list(tmp_path.iterdir()) == []
