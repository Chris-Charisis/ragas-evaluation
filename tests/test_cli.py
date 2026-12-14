"""cli.py — argument parsing, the stage table, and what `main` does around every stage.

Offline: stage functions are replaced by fakes, Ollama calls by stubs.
"""
import fcntl
import inspect
import os
from contextlib import nullcontext
from pathlib import Path

import pytest
import yaml

from chunkeval import cli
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
               "dry_run": True, "corpus": "reports", "yes": True}
    for target in stage.targets:
        function = cli.resolve(target)
        inspect.signature(function).bind(cfg, Secrets(), **{o: options[o] for o in stage.options})


@pytest.mark.parametrize("command", [name for name, stage in cli.STAGES.items() if stage.data_guard])
def test_data_guards_accept_the_cli_options(command, cfg):
    """A stage's guard on the data folder is called like its `run`: (cfg, secrets, **the stage's options)."""
    stage = cli.STAGES[command]
    options = {"corpora": ["papers"], "limit": 1, "embedders": ["bge_m3"], "recreate": True, "pilot": 2,
               "dry_run": True, "corpus": "reports", "yes": True}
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
