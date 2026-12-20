"""ui/system.py — the system check without Streamlit, and the two functions of core/config.py it relies on
(`read_secrets`, `needed_secrets`): Weaviate (up, starting, down, key not set or rejected, the start), Ollama (models
pulled, loaded, not needed), the GPU, the keys, and that no key's value is ever shown.

Offline, under tmp_path: HTTP, subprocesses (docker, nvidia-smi), the secrets and `shutil.which` are replaced through
`system.World`, so no test reaches a service or starts a program, and none reads the real .env.
"""
import os
import subprocess
from types import SimpleNamespace

import pytest
import requests

from chunkeval.core import config
from chunkeval.core.config import Secrets, needed_secrets, read_secrets, require_secrets
from chunkeval.ui import system

SENTINEL = "sk-SENTINEL-0123456789abcdef"
WEAVIATE = "http://localhost:8080"
OLLAMA = "http://localhost:11434"
ALL_KEYS = Secrets(openai_api_key=SENTINEL + "-openai", weaviate_api_key=SENTINEL + "-weaviate",
                   hf_token=SENTINEL + "-hf", ollama_base_url=f"{OLLAMA}/v1")


class Resp:
    def __init__(self, status_code=200, body=None):
        self.status_code, self.body = status_code, body

    def json(self):
        return self.body


class Net:
    """Stands in for HTTP: the answers by URL (an exception is raised, a missing URL refuses the connection), and
    every request it got, as (url, headers)."""

    def __init__(self, routes=None):
        self.routes = routes or {}
        self.requests = []

    def get(self, url, headers=None, timeout=None):
        assert timeout is not None and timeout <= 5, "a request without a short timeout"
        self.requests.append((url, headers))
        answer = self.routes.get(url, requests.ConnectionError("refused"))
        if isinstance(answer, Exception):
            raise answer
        return answer


class Procs:
    """Stands in for subprocess.run: the answers by program name, and every call, as (argv, cwd, timeout)."""

    def __init__(self, **answers):
        self.answers = answers
        self.calls = []

    def run(self, argv, cwd=None, timeout=None):
        self.calls.append((argv, cwd, timeout))
        answer = self.answers[argv[0]]
        if isinstance(answer, Exception):
            raise answer
        return answer


def done(stdout="", stderr="", code=0):
    return SimpleNamespace(stdout=stdout, stderr=stderr, returncode=code)


WEAVIATE_UP = {f"{WEAVIATE}/v1/.well-known/ready": Resp(200), f"{WEAVIATE}/v1/meta": Resp(200, {"version": "1.39.8"})}
OLLAMA_UP = {f"{OLLAMA}/api/version": Resp(200, {"version": "0.40.6"}),
             f"{OLLAMA}/api/tags": Resp(200, {"models": [{"name": n} for n in (
                 "gemma4-allgpu:12b-it-q8_0", "gpt-oss:20b", "qwen3.5:9b-q8_0")]}),
             f"{OLLAMA}/api/ps": Resp(200, {"models": []})}
SMI = f"{'NVIDIA GeForce RTX 5070 Ti'}, 1024, 16384\n"


@pytest.fixture
def net():
    return Net({**WEAVIATE_UP, **OLLAMA_UP})


@pytest.fixture
def procs():
    return Procs(**{"nvidia-smi": done(SMI), "docker": done()})


@pytest.fixture
def make_world(tmp_path):
    def make(net, procs, secrets=ALL_KEYS, docker=True):
        return system.World(get=net.get, run=procs.run, secrets=lambda: secrets,
                            which=lambda name: f"/usr/bin/{name}" if name != "docker" or docker else None,
                            repo_root=tmp_path / "repo")
    return make


@pytest.fixture
def world(net, procs, make_world):
    return make_world(net, procs)


def by_name(report):
    return {c.name: c for c in report.checks}


def text_of(check):
    return " | ".join([check.name, check.state, check.summary, *check.details])


# --------------------------------------------------------------------------------------
# Weaviate
# --------------------------------------------------------------------------------------

def test_weaviate_up_with_the_key_accepted(cfg, net, world):
    check = by_name(system.run_checks(cfg, world))["Weaviate"]
    assert check.state == system.OK and "1.39.8" in check.summary and "key accepted" in check.summary
    assert not check.can_start
    # The key goes into the header of /v1/meta only; the readiness probe needs none.
    assert net.requests[0] == (f"{WEAVIATE}/v1/.well-known/ready", None)
    assert net.requests[1] == (f"{WEAVIATE}/v1/meta", {"Authorization": f"Bearer {SENTINEL}-weaviate"})


def test_weaviate_starting_is_a_problem_that_is_no_start_button(cfg, net, world):
    net.routes[f"{WEAVIATE}/v1/.well-known/ready"] = Resp(503)
    check = by_name(system.run_checks(cfg, world))["Weaviate"]
    assert check.state == system.PROBLEM and "starting" in check.summary and "503" in check.summary
    assert not check.can_start
    assert [url for url, _ in net.requests if "8080" in url] == [f"{WEAVIATE}/v1/.well-known/ready"]   # no /v1/meta


def test_weaviate_not_reachable_is_down_and_offers_the_start(cfg, net, world):
    net.routes.pop(f"{WEAVIATE}/v1/.well-known/ready")
    check = by_name(system.run_checks(cfg, world))["Weaviate"]
    assert check.state == system.DOWN and "not reachable at localhost:8080" in check.summary
    assert check.can_start
    assert [url for url, _ in net.requests if "8080" in url] == [f"{WEAVIATE}/v1/.well-known/ready"]


def test_weaviate_key_not_set_is_a_problem_and_names_the_stages(cfg, net, make_world, procs):
    world = make_world(net, procs, secrets=Secrets(ollama_base_url=f"{OLLAMA}/v1"))
    check = by_name(system.run_checks(cfg, world))["Weaviate"]
    assert check.state == system.PROBLEM and "WEAVIATE_API_KEY is not set" in check.summary
    assert "index" in text_of(check) and "retrieve" in text_of(check)
    assert [url for url, _ in net.requests if "8080" in url] == [f"{WEAVIATE}/v1/.well-known/ready"]   # no /v1/meta


def test_weaviate_key_rejected(cfg, net, world):
    net.routes[f"{WEAVIATE}/v1/meta"] = Resp(401)
    check = by_name(system.run_checks(cfg, world))["Weaviate"]
    assert check.state == system.PROBLEM and "rejected WEAVIATE_API_KEY" in check.summary
    assert "restart it with `docker compose up -d`" in text_of(check)


def test_weaviate_url_of_an_ipv6_host(cfg, net, world):
    cfg.weaviate.host = "::1"
    system.run_checks(cfg, world)
    assert net.requests[0][0] == "http://[::1]:8080/v1/.well-known/ready"


@pytest.mark.parametrize("host, docker, offered", [
    ("localhost", True, True), ("127.0.0.1", True, True), ("::1", True, True),
    ("localhost", False, False),                       # docker is not on PATH
    ("weaviate.example.org", True, False),             # another machine
])
def test_the_start_button_needs_down_a_local_host_and_docker(cfg, net, procs, make_world, host, docker, offered):
    cfg.weaviate.host = host
    net.routes.clear()
    check = by_name(system.run_checks(cfg, make_world(net, procs, docker=docker)))["Weaviate"]
    assert check.state == system.DOWN and check.can_start is offered
    if not offered:                                    # then the line says how to start it
        assert "docker compose up -d" in text_of(check) or "another machine" in text_of(check)


@pytest.mark.parametrize("ready", [Resp(200), Resp(503)])
def test_no_start_button_when_it_answers(cfg, net, world, ready):
    net.routes[f"{WEAVIATE}/v1/.well-known/ready"] = ready
    assert not by_name(system.run_checks(cfg, world))["Weaviate"].can_start


def test_start_runs_docker_compose_once_in_the_repo_root(procs, make_world, net, tmp_path):
    result = system.start_weaviate(make_world(net, procs))
    assert result.ok and "few seconds" in result.message and "Check again" in result.message
    assert procs.calls == [(["docker", "compose", "up", "-d", "weaviate"], tmp_path / "repo", system.START_TIMEOUT)]
    assert system.START_TIMEOUT >= 60


def test_start_failing_shows_the_output(net, make_world):
    lines = "\n".join(f"line {i}" for i in range(30)) + "\nerror: set WEAVIATE_API_KEY in .env"
    procs = Procs(docker=done(stderr=lines, code=1))
    result = system.start_weaviate(make_world(net, procs))
    assert not result.ok and "exit code 1" in result.message
    assert "set WEAVIATE_API_KEY in .env" in result.output and "line 0\n" not in result.output   # the last lines


def test_start_timing_out_shows_what_it_printed(net, make_world):
    procs = Procs(docker=subprocess.TimeoutExpired(["docker"], 120, output=b"pulling image\n", stderr=b"slow\n"))
    result = system.start_weaviate(make_world(net, procs))
    assert not result.ok and "did not finish in 120 s" in result.message
    assert "pulling image" in result.output and "slow" in result.output


def test_start_without_docker_runs_nothing(net, procs, make_world):
    result = system.start_weaviate(make_world(net, procs, docker=False))
    assert not result.ok and "docker is not on PATH" in result.message and procs.calls == []


def test_start_when_docker_cannot_run(net, make_world):
    result = system.start_weaviate(make_world(net, Procs(docker=PermissionError("denied"))))
    assert not result.ok and "PermissionError" in result.message


# --------------------------------------------------------------------------------------
# Ollama
# --------------------------------------------------------------------------------------

def test_ollama_up_with_every_model_pulled(cfg, net, world):
    check = by_name(system.run_checks(cfg, world))["Ollama"]
    assert check.state == system.OK and "0.40.6" in check.summary
    text = text_of(check)
    for role, model in [("qa_generator", "gemma4-allgpu:12b-it-q8_0"), ("qa_critic", "gpt-oss:20b"),
                        ("rag_generator", "qwen3.5:9b-q8_0")]:
        assert f"{role}: {model} is pulled" in text
    assert "judge" not in text                         # the judge is on OpenAI
    assert "no model is loaded now" in text
    assert [url for url, _ in net.requests if "11434" in url] == [f"{OLLAMA}/api/version", f"{OLLAMA}/api/tags",
                                                                  f"{OLLAMA}/api/ps"]


def test_ollama_model_not_pulled_is_named_with_the_command(cfg, net, world):
    net.routes[f"{OLLAMA}/api/tags"] = Resp(200, {"models": [{"name": "gpt-oss:20b"}, {"name": "qwen3.5:9b-q8_0"}]})
    check = by_name(system.run_checks(cfg, world))["Ollama"]
    assert check.state == system.PROBLEM and "1 model(s) not pulled" in check.summary
    assert ("qa_generator: gemma4-allgpu:12b-it-q8_0 is NOT pulled: `ollama pull gemma4-allgpu:12b-it-q8_0`"
            in check.details)


def test_an_untagged_model_name_is_matched_as_latest(cfg, net, world):
    cfg.llm.qa_generator.model = "llama3.2"
    net.routes[f"{OLLAMA}/api/tags"] = Resp(200, {"models": [{"name": "llama3.2:latest"}, {"name": "gpt-oss:20b"},
                                                             {"name": "qwen3.5:9b-q8_0"}]})
    assert by_name(system.run_checks(cfg, world))["Ollama"].state == system.OK
    net.routes[f"{OLLAMA}/api/tags"] = Resp(200, {"models": [{"name": "llama3.2:1b"}, {"name": "gpt-oss:20b"},
                                                             {"name": "qwen3.5:9b-q8_0"}]})
    check = by_name(system.run_checks(cfg, world))["Ollama"]
    assert check.state == system.PROBLEM and "`ollama pull llama3.2:latest`" in text_of(check)


def test_ollama_loaded_models_with_their_gpu_share(cfg, net, world):
    gib = 2 ** 30
    net.routes[f"{OLLAMA}/api/ps"] = Resp(200, {"models": [
        {"name": "qwen3.5:9b-q8_0", "size": 10 * gib, "size_vram": 10 * gib},
        {"name": "gpt-oss:20b", "size": 20 * gib, "size_vram": 15 * gib}]})
    details = by_name(system.run_checks(cfg, world))["Ollama"].details
    assert "loaded now: qwen3.5:9b-q8_0, 100% on the GPU (10.0 of 10.0 GiB)" in details
    assert "loaded now: gpt-oss:20b, 75% on the GPU (15.0 of 20.0 GiB)" in details


@pytest.mark.parametrize("secrets, why", [(Secrets(), "OLLAMA_BASE_URL is not set"),
                                          (Secrets(ollama_base_url=f"{OLLAMA}/v1"), "not reachable at")])
def test_ollama_down_when_a_role_uses_it(cfg, make_world, procs, secrets, why):
    check = by_name(system.run_checks(cfg, make_world(Net(), procs, secrets=secrets)))["Ollama"]
    assert check.state == system.DOWN and why in check.summary


@pytest.mark.parametrize("secrets", [Secrets(), Secrets(ollama_base_url=f"{OLLAMA}/v1")])
def test_ollama_not_needed_when_no_role_uses_it(cfg, make_world, procs, secrets):
    for role in ("qa_generator", "qa_critic", "rag_generator"):
        getattr(cfg.llm, role).provider = "openai"
    check = by_name(system.run_checks(cfg, make_world(Net(), procs, secrets=secrets)))["Ollama"]
    assert check.state == system.NOT_NEEDED


def test_ollama_stops_asking_after_the_first_failure(cfg, make_world, procs):
    net = Net({f"{OLLAMA}/api/version": requests.ConnectTimeout("slow")})
    system.run_checks(cfg, make_world(net, procs))
    assert [url for url, _ in net.requests if "11434" in url] == [f"{OLLAMA}/api/version"]


def test_ollama_is_only_ever_asked_with_get_for_three_read_urls(cfg, net, world):
    assert not hasattr(system.World(), "post")         # there is nothing to POST with
    system.run_checks(cfg, world)
    urls = {url for url, _ in net.requests if "11434" in url}
    assert urls <= {f"{OLLAMA}/api/version", f"{OLLAMA}/api/tags", f"{OLLAMA}/api/ps"}   # never /api/generate, /api/chat


def test_the_default_world_asks_with_a_get_and_a_timeout(monkeypatch):
    seen = []
    monkeypatch.setattr(system.requests, "get", lambda url, **kw: seen.append((url, kw)) or "answer")
    assert system.World().get("http://x", headers={"a": "b"}) == "answer"
    assert seen == [("http://x", {"headers": {"a": "b"}, "timeout": system.HTTP_TIMEOUT})]


# --------------------------------------------------------------------------------------
# The GPU
# --------------------------------------------------------------------------------------

def test_gpu_one_line_per_gpu(cfg, net, make_world):
    out = "NVIDIA GeForce RTX 5070 Ti, 1024, 16384\nNVIDIA A100, 40960, 40960\n"
    check = by_name(system.run_checks(cfg, make_world(net, Procs(**{"nvidia-smi": done(out)}))))["GPU"]
    assert check.state == system.OK
    assert check.details == ("NVIDIA GeForce RTX 5070 Ti: 1.0 of 16.0 GiB used, 15.0 GiB free",
                             "NVIDIA A100: 40.0 of 40.0 GiB used, 0.0 GiB free")
    assert "2 GPUs" in check.summary


def test_gpu_one_gpu(cfg, world, procs):
    check = by_name(system.run_checks(cfg, world))["GPU"]
    assert check.state == system.OK and check.summary == "15.0 of 16.0 GiB free"
    assert procs.calls[0][0] == system.SMI_COMMAND


@pytest.mark.parametrize("answer, why", [
    (FileNotFoundError("nvidia-smi"), "not installed"),
    (subprocess.TimeoutExpired(["nvidia-smi"], 5), "did not answer"),
    (done(stderr="NVIDIA-SMI has failed because it couldn't communicate with the driver\n", code=9), "exit code 9"),
    (done("not a table\n"), "could not be read"),
    (done("GPU, [N/A], 16384\n"), "could not be read"),
    (done(""), "lists no GPU"),
])
def test_gpu_down(cfg, net, make_world, answer, why):
    check = by_name(system.run_checks(cfg, make_world(net, Procs(**{"nvidia-smi": answer}))))["GPU"]
    assert check.state == system.DOWN and why in check.summary


def test_gpu_failure_gives_the_reason(cfg, net, make_world):
    out = done(stderr="couldn't communicate with the driver\n", code=9)
    check = by_name(system.run_checks(cfg, make_world(net, Procs(**{"nvidia-smi": out}))))["GPU"]
    assert "couldn't communicate with the driver" in check.details


def test_the_checks_never_import_torch_weaviate_or_streamlit():
    import ast
    import inspect
    imported = {n.names[0].name.split(".")[0] if isinstance(n, ast.Import) else (n.module or "").split(".")[0]
                for n in ast.walk(ast.parse(inspect.getsource(system))) if isinstance(n, (ast.Import, ast.ImportFrom))}
    assert not imported & {"torch", "weaviate", "streamlit", "ragas"}


# --------------------------------------------------------------------------------------
# The keys
# --------------------------------------------------------------------------------------

def test_every_needed_key_set(cfg, world):
    check = by_name(system.run_checks(cfg, world))["Keys"]
    assert check.state == system.OK
    assert check.details == ("OPENAI_API_KEY: set", "HF_TOKEN: set", "WEAVIATE_API_KEY: set")


def test_a_missing_needed_key_names_its_stages(cfg, net, procs, make_world):
    secrets = Secrets(ollama_base_url=f"{OLLAMA}/v1", hf_token="x")
    check = by_name(system.run_checks(cfg, make_world(net, procs, secrets=secrets)))["Keys"]
    assert check.state == system.PROBLEM and check.summary == "missing: OPENAI_API_KEY, WEAVIATE_API_KEY"
    assert "OPENAI_API_KEY: NOT SET, and eval needs it" in check.details
    assert "WEAVIATE_API_KEY: NOT SET, and index, retrieve need it" in check.details


def test_hf_token_is_optional(cfg, net, procs, make_world):
    secrets = Secrets(ollama_base_url=f"{OLLAMA}/v1", openai_api_key="a", weaviate_api_key="b")
    check = by_name(system.run_checks(cfg, make_world(net, procs, secrets=secrets)))["Keys"]
    assert check.state == system.OK
    assert "HF_TOKEN: not set (optional: the models are public)" in check.details


def test_a_key_the_config_does_not_need_is_not_a_problem(cfg, net, procs, make_world):
    cfg.llm.judge.provider = "ollama"                  # eval then needs OLLAMA_BASE_URL, not OPENAI_API_KEY
    secrets = Secrets(ollama_base_url=f"{OLLAMA}/v1", weaviate_api_key="b")
    check = by_name(system.run_checks(cfg, make_world(net, procs, secrets=secrets)))["Keys"]
    assert check.state == system.OK and "OPENAI_API_KEY: not set (this config doesn't need it)" in check.details


def test_empty_counts_as_missing_in_the_panel(cfg, net, procs, make_world):
    secrets = Secrets(openai_api_key="", weaviate_api_key="", ollama_base_url=f"{OLLAMA}/v1")   # `KEY=` in .env
    check = by_name(system.run_checks(cfg, make_world(net, procs, secrets=secrets)))["Keys"]
    assert check.state == system.PROBLEM and "OPENAI_API_KEY: NOT SET, and eval needs it" in check.details


def test_the_ollama_url_is_not_a_key_line(cfg, world):
    assert not any("OLLAMA" in line for line in by_name(system.run_checks(cfg, world))["Keys"].details)


def test_without_a_config_the_gpu_and_the_keys_set_still_show(net, world):
    report = system.run_checks(None, world, "default.yaml can't be loaded: ValueError: bad")
    checks = by_name(report)
    assert report.config_error and checks["GPU"].state == system.OK
    for name in ("Weaviate", "Ollama"):
        assert checks[name].state == system.PROBLEM and "can't be checked" in checks[name].summary
    assert checks["Keys"].state == system.PROBLEM and "OPENAI_API_KEY: set" in checks["Keys"].details
    assert net.requests == []                          # nothing was asked without a config


def test_a_check_that_raises_is_that_checks_problem(cfg, net, procs, make_world):
    net.routes[f"{OLLAMA}/api/tags"] = Resp(200, {"unexpected": "shape"})
    checks = by_name(system.run_checks(cfg, make_world(net, procs)))
    assert checks["Ollama"].state == system.PROBLEM and "the check itself failed" in checks["Ollama"].summary
    assert "KeyError" in text_of(checks["Ollama"])
    assert checks["Weaviate"].state == system.OK and checks["GPU"].state == system.OK    # the others went on


def test_secrets_that_cannot_be_read_are_the_keys_problem(cfg, net, procs):
    def broken():
        raise PermissionError("denied")
    world = system.World(get=net.get, run=procs.run, secrets=broken, which=lambda n: "/x")
    checks = by_name(system.run_checks(cfg, world))
    assert checks["Keys"].state == system.PROBLEM and "PermissionError" in text_of(checks["Keys"])
    assert checks["GPU"].state == system.OK


# --------------------------------------------------------------------------------------
# A key's value is never shown
# --------------------------------------------------------------------------------------

def test_no_key_value_in_any_check_or_repr(cfg, net, procs, make_world):
    cases = [
        make_world(net, procs),                                                        # everything fine
        make_world(Net({**WEAVIATE_UP, f"{WEAVIATE}/v1/meta": Resp(401)}), procs),    # key rejected
        make_world(Net({**WEAVIATE_UP, f"{WEAVIATE}/v1/meta": requests.ConnectionError(f"Bearer {SENTINEL}-weaviate")}),
                   procs),                                                             # an error text with the key
        make_world(Net({f"{WEAVIATE}/v1/.well-known/ready": RuntimeError(f"boom {SENTINEL}-openai")}), procs),
        make_world(Net(), procs),                                                      # all down
    ]
    for world in cases:
        report = system.run_checks(cfg, world)
        everything = repr(report) + "".join(text_of(c) + repr(c) for c in report.checks)
        assert "SENTINEL" not in everything
        assert "sk-" not in everything


def test_start_result_holds_no_key(net, make_world):
    result = system.start_weaviate(make_world(net, Procs(docker=done(stderr="bad", code=1))))
    assert "SENTINEL" not in repr(result)


# --------------------------------------------------------------------------------------
# core/config.py: read_secrets, needed_secrets
# --------------------------------------------------------------------------------------

VARS = ("OPENAI_API_KEY", "HF_TOKEN", "WEAVIATE_API_KEY", "OLLAMA_BASE_URL")


@pytest.fixture
def clean_env(monkeypatch):
    for var in VARS:
        monkeypatch.delenv(var, raising=False)


def write_env(tmp_path, text):
    path = tmp_path / "env"
    path.write_text(text, encoding="utf-8")
    return path


def test_read_secrets_gives_what_load_secrets_gives(tmp_path, monkeypatch, clean_env):
    path = write_env(tmp_path, "OPENAI_API_KEY=sk-a\nWEAVIATE_API_KEY=w\nHF_TOKEN=\nOLLAMA_BASE_URL=http://h:1/v1\n")
    read = read_secrets(path)
    assert read.openai_api_key.get_secret_value() == "sk-a" and read.hf_token is None     # empty is missing
    # load_secrets copies .env into os.environ: give it a copy of its own, so nothing leaks into other tests
    monkeypatch.setattr(os, "environ", dict(os.environ))
    assert config.load_secrets(path) == read


def test_read_secrets_leaves_the_environment_alone(tmp_path, monkeypatch, clean_env):
    monkeypatch.setenv("UNRELATED", "1")
    before = dict(os.environ)
    read_secrets(write_env(tmp_path, "OPENAI_API_KEY=sk-a\nWEAVIATE_API_KEY=w\n"))
    assert dict(os.environ) == before and "OPENAI_API_KEY" not in os.environ


def test_a_shell_variable_wins_over_env_even_when_empty(tmp_path, monkeypatch, clean_env):
    path = write_env(tmp_path, "OPENAI_API_KEY=from-file\nWEAVIATE_API_KEY=from-file\n")
    monkeypatch.setenv("OPENAI_API_KEY", "from-shell")
    monkeypatch.setenv("WEAVIATE_API_KEY", "")
    read = read_secrets(path)
    assert read.openai_api_key.get_secret_value() == "from-shell"
    assert read.weaviate_api_key is None                  # empty in the shell wins, and empty is missing


def test_a_missing_env_file_is_not_an_error_for_read_secrets(clean_env):
    assert read_secrets("/nonexistent/.env") == Secrets()


def test_a_relative_env_file_is_resolved_against_the_repo_root(monkeypatch, clean_env, tmp_path):
    monkeypatch.setattr(config, "REPO_ROOT", tmp_path)       # never the repo's .env, wherever DotEnv is imported from
    seen = []
    monkeypatch.setattr("dotenv.main.DotEnv", lambda path, **kw: seen.append(path) or SimpleNamespace(dict=lambda: {}))
    read_secrets()
    assert seen == [tmp_path / ".env"]


def test_needed_secrets(cfg):
    assert needed_secrets("index", cfg) == {"weaviate_api_key"}
    assert needed_secrets("retrieve", cfg) == {"weaviate_api_key"}
    assert needed_secrets("eval", cfg) == {"openai_api_key"}
    assert needed_secrets("gen-qa", cfg) == {"ollama_base_url"}
    assert needed_secrets("parse", cfg) == set()
    cfg.llm.judge.provider = "ollama"
    assert needed_secrets("eval", cfg) == {"ollama_base_url"}


def test_require_secrets_still_says_what_it_said(cfg):
    with pytest.raises(SystemExit) as e:
        require_secrets("eval", cfg, Secrets())
    assert str(e.value) == "Stage 'eval' needs OPENAI_API_KEY in .env"
    cfg.llm.judge.provider = "ollama"
    with pytest.raises(SystemExit) as e:
        require_secrets("index", cfg, Secrets())
    assert str(e.value) == "Stage 'index' needs WEAVIATE_API_KEY in .env"
    require_secrets("index", cfg, Secrets(weaviate_api_key="w"))


def test_a_reference_in_env_resolves_as_load_secrets_resolves_it(tmp_path, monkeypatch, clean_env):
    """`${WKEY}`: with override=False, as `load_dotenv` has it, the shell's value comes first, then the file's. Another
    key than the stages use would make the panel test the wrong one."""
    path = write_env(tmp_path, "WKEY=from-file\nWEAVIATE_API_KEY=${WKEY}\nOPENAI_API_KEY=${ONLY_IN_FILE}-x\n"
                               "ONLY_IN_FILE=file\n")
    monkeypatch.setattr(os, "environ", {**os.environ, "WKEY": "from-shell"})
    read = read_secrets(path)
    assert read.weaviate_api_key.get_secret_value() == "from-shell"
    assert config.load_secrets(path) == read
    monkeypatch.setattr(os, "environ", {k: v for k, v in os.environ.items() if k not in VARS + ("WKEY",)})
    read = read_secrets(path)                           # no shell value: the file's
    assert read.weaviate_api_key.get_secret_value() == "from-file"
    assert config.load_secrets(path) == read


def test_the_panels_default_reader_is_read_secrets_and_leaves_the_environment_alone(tmp_path, monkeypatch, clean_env):
    """If the default became `load_secrets`, the UI would copy .env into its own environment, and every stage it
    starts would inherit the keys (and a key edited in .env later would lose against that copy)."""
    assert system.World().secrets is config.read_secrets
    (tmp_path / ".env").write_text("WEAVIATE_API_KEY=from-tmp-env\n", encoding="utf-8")
    monkeypatch.setattr(config, "REPO_ROOT", tmp_path)                 # the .env of this test, never the repo's
    monkeypatch.setattr(os, "environ", dict(os.environ))
    before = dict(os.environ)
    assert system.World().secrets().weaviate_api_key.get_secret_value() == "from-tmp-env"
    assert dict(os.environ) == before and "WEAVIATE_API_KEY" not in os.environ


def test_start_output_is_scrubbed_of_key_values(net, make_world):
    out = done(stderr=f"error: bad key {SENTINEL}-weaviate and {SENTINEL}-openai", code=1)
    result = system.start_weaviate(make_world(net, Procs(docker=out)))
    assert "SENTINEL" not in repr(result) and "bad key" in result.output
    timeout = subprocess.TimeoutExpired(["docker"], 120, output=f"x {SENTINEL}-hf".encode())
    assert "SENTINEL" not in repr(system.start_weaviate(make_world(net, Procs(docker=timeout))))


@pytest.mark.parametrize("broken, summary", [("version", "answers HTTP 404 to /api/version"),
                                              ("ps", "answers HTTP 500 to /api/ps")])
def test_ollama_that_answers_with_another_status_says_so(cfg, net, world, broken, summary):
    net.routes[f"{OLLAMA}/api/{broken}"] = Resp(404 if broken == "version" else 500)
    check = by_name(system.run_checks(cfg, world))["Ollama"]
    assert check.state == system.PROBLEM and summary in check.summary and "not reachable" not in text_of(check)
    assert "systemctl" not in text_of(check)


def test_ollama_that_answers_badly_is_not_needed_when_no_role_uses_it(cfg, net, world):
    for role in ("qa_generator", "qa_critic", "rag_generator"):
        getattr(cfg.llm, role).provider = "openai"
    net.routes[f"{OLLAMA}/api/version"] = Resp(404)
    check = by_name(system.run_checks(cfg, world))["Ollama"]
    assert check.state == system.NOT_NEEDED and "answers HTTP 404" in check.summary


def test_the_ollama_url_is_code_so_markdown_does_not_link_it(cfg, world):
    assert f"at `{OLLAMA}`" in by_name(system.run_checks(cfg, world))["Ollama"].summary


def test_dotenv_class_is_imported_inside_read_secrets_only():
    """`DotEnv` is not python-dotenv's public API and every command imports core.config: a python-dotenv that moves it
    must break `read_secrets` (the UI shows that as the keys' problem), not every stage at import."""
    assert not hasattr(config, "DotEnv")
    assert "from dotenv.main import DotEnv" in __import__("inspect").getsource(read_secrets)


def test_a_dotenv_that_lost_its_class_is_the_keys_problem_not_a_crash(cfg, net, procs, monkeypatch, tmp_path):
    monkeypatch.setattr(config, "REPO_ROOT", tmp_path)                 # never the repo's .env, whatever happens
    monkeypatch.delattr("dotenv.main.DotEnv")
    world = system.World(get=net.get, run=procs.run, which=lambda n: "/x")          # the default reader
    checks = by_name(system.run_checks(cfg, world))
    assert checks["Keys"].state == system.PROBLEM and "ImportError" in text_of(checks["Keys"])
    assert checks["GPU"].state == system.OK
