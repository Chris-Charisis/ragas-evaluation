"""The system check of the UI, without Streamlit: is Weaviate answering, are Ollama and the models the config's LLM
roles use there, how much GPU memory is free, and which keys are set (plan item 2.3; docs/ui.md, "System check").

Why a module of its own: like `runner.py`, everything here is testable with plain pytest, and `system_panel.py` only
draws. It never imports streamlit, weaviate, torch or ragas.

What every check does: it only reads. One short request at a time (`HTTP_TIMEOUT`), and once a service's first request
fails its further ones are skipped. It writes nothing anywhere: no file, no log, no folder, and it needs no lock. A check
that raises is that check's problem (`guarded`), never the page's.
- Weaviate: plain HTTP to the config's host and port (`/v1/.well-known/ready`, then `/v1/meta` with the key when one is
  set). `start_weaviate` is the one thing here that does something: `docker compose up -d weaviate`, offered only when
  Weaviate doesn't answer and it is on this machine.
- Ollama: `/api/version`, `/api/tags` and `/api/ps`, all GET. It never loads a model (`llm.check_ollama` does, and a
  stage may be running) and never POSTs.
- The GPU: `nvidia-smi`. Never torch: a CUDA context would itself take GPU memory.
- The keys: set or not, never a value, a prefix, a length or a hash of one. The Weaviate key goes only into the
  request's header, and the text of an error is scrubbed of every key's value.

The outside world (`World`: HTTP, subprocesses, the secrets, `shutil.which`) is one object a test replaces, so no test
reaches a service, starts docker or runs nvidia-smi. The default secrets come from `config.read_secrets`, which, unlike
`config.load_secrets`, leaves `os.environ` alone: the stages the UI starts must not inherit .env, or a key edited in
.env later would lose against the copy in their environment.

Reads:  the config given, .env (through `config.read_secrets`), the services above
Writes: nothing (`start_weaviate` starts a container, which changes none of the pipeline's files)
Used by: ui/system_panel.py
"""
from __future__ import annotations

import shutil
import subprocess
from dataclasses import dataclass
from typing import Any, Callable

import requests

from chunkeval import status
from chunkeval.core import config, llm
from chunkeval.core.schema import REPO_ROOT, Config

HTTP_TIMEOUT = 2             # seconds per request: localhost refuses at once when the service is down
SMI_TIMEOUT = 5              # seconds for nvidia-smi
START_TIMEOUT = 120          # seconds for `docker compose up -d weaviate` (it may pull the image)
START_COMMAND = ["docker", "compose", "up", "-d", "weaviate"]
SMI_COMMAND = ["nvidia-smi", "--query-gpu=name,memory.used,memory.total", "--format=csv,noheader,nounits"]
LOCAL_HOSTS = ("localhost", "127.0.0.1", "::1")
START_HINT = "To start it: `docker compose up -d` in the repo root."
OUTPUT_LINES = 12            # how much of a failed start's output is shown

# The states of a check, from the best to the worst; the panel colours them green, orange, red and gray.
OK = "ok"
PROBLEM = "problem"          # a problem that needs attention
DOWN = "down"
NOT_NEEDED = "not_needed"    # the config doesn't use it

KEY_LABELS = {"openai_api_key": "OPENAI_API_KEY", "weaviate_api_key": "WEAVIATE_API_KEY", "hf_token": "HF_TOKEN"}
OPTIONAL_KEYS = ("hf_token",)       # the models are public


@dataclass(frozen=True)
class Check:
    """One line of the panel: a state, a one-line summary and detail lines. Never holds a key's value."""
    name: str
    state: str
    summary: str
    details: tuple[str, ...] = ()
    can_start: bool = False             # Weaviate only: the start button is offered


@dataclass(frozen=True)
class StartResult:
    ok: bool
    message: str                        # one line
    output: str = ""                    # the last lines of what docker printed, when it failed


def _http_get(url: str, headers: dict[str, str] | None = None, timeout: float = HTTP_TIMEOUT) -> Any:
    return requests.get(url, headers=headers, timeout=timeout)


def _run(argv: list[str], cwd: Any = None, timeout: float = SMI_TIMEOUT) -> subprocess.CompletedProcess:
    return subprocess.run(argv, cwd=cwd, capture_output=True, text=True, timeout=timeout, stdin=subprocess.DEVNULL)


@dataclass
class World:
    """Everything the checks reach outside this module, so a test can replace it. There is a `get` and no `post`:
    nothing here ever sends anything to a service."""
    get: Callable[..., Any] = _http_get         # (url, headers=None, timeout=...) -> something with status_code, json()
    run: Callable[..., Any] = _run              # (argv, cwd=None, timeout=...) -> CompletedProcess; may raise
    secrets: Callable[[], config.Secrets] = config.read_secrets
    which: Callable[[str], str | None] = shutil.which
    repo_root: Any = REPO_ROOT


@dataclass(frozen=True)
class SystemReport:
    checks: list[Check]
    config_error: str | None = None     # why the config could not be loaded, when it couldn't


def _first_line(text: str) -> str:
    lines = [line for line in str(text).splitlines() if line.strip()]
    return lines[0].strip() if lines else ""


def _scrub(text: str, secrets: config.Secrets) -> str:
    """`text` without any key's value (an error text could carry one)."""
    for name in KEY_LABELS:
        secret = getattr(secrets, name)
        value = secret.get_secret_value() if secret is not None else ""
        if value:
            text = text.replace(value, "…")
    return text


def _stages_needing(cfg: Config, name: str) -> list[str]:
    """The stages of the Run screen that need the secret `name` under this config, in pipeline order."""
    return [stage for stage in status.CHECKS if name in config.needed_secrets(stage, cfg)]


def _need_text(cfg: Config, name: str) -> str:
    stages = _stages_needing(cfg, name)
    return f"{', '.join(stages)} need{'s' if len(stages) == 1 else ''} it" if stages else "this config needs it nowhere"


def guarded(name: str, secrets: config.Secrets, check: Callable[[], Check]) -> Check:
    """`check()`, or its failure as that check's problem: the panel must never fail on a check."""
    try:
        return check()
    except Exception as e:
        return Check(name, PROBLEM, "the check itself failed",
                     (_scrub(f"{type(e).__name__}: {e}", secrets),))


# --------------------------------------------------------------------------------------
# Weaviate
# --------------------------------------------------------------------------------------

def weaviate_url(host: str, port: int) -> str:
    return f"http://[{host}]:{port}" if ":" in host and not host.startswith("[") else f"http://{host}:{port}"


def is_local(host: str) -> bool:
    return host.strip("[]").lower() in LOCAL_HOSTS


def check_weaviate(cfg: Config | None, secrets: config.Secrets, world: World) -> Check:
    if cfg is None:
        return Check("Weaviate", PROBLEM, "can't be checked: the config can't be loaded")
    w = cfg.weaviate
    base, where = weaviate_url(w.host, w.port), f"{w.host}:{w.port}"
    try:
        ready = world.get(f"{base}/v1/.well-known/ready", timeout=HTTP_TIMEOUT)
    except requests.RequestException as e:
        can_start = is_local(w.host) and world.which("docker") is not None
        details = (f"{type(e).__name__}",) + (() if can_start else (
            START_HINT if is_local(w.host) else f"It runs on another machine ({w.host}): start it there.",))
        return Check("Weaviate", DOWN, f"not reachable at {where}", details, can_start=can_start)
    if ready.status_code == 503:
        return Check("Weaviate", PROBLEM, f"starting at {where}: it answers 503, not ready yet")
    if ready.status_code != 200:
        return Check("Weaviate", PROBLEM, f"answers HTTP {ready.status_code} at {where}, not ready")
    key = secrets.weaviate_api_key
    if key is None:
        return Check("Weaviate", PROBLEM, f"up at {where}, but WEAVIATE_API_KEY is not set",
                     (f"{_need_text(cfg, 'weaviate_api_key')} (set it in .env).",))
    try:
        meta = world.get(f"{base}/v1/meta", headers={"Authorization": f"Bearer {key.get_secret_value()}"},
                         timeout=HTTP_TIMEOUT)
    except requests.RequestException as e:
        return Check("Weaviate", PROBLEM, f"up at {where}, but its version and the key could not be checked",
                     (type(e).__name__,))
    if meta.status_code == 401:
        return Check("Weaviate", PROBLEM, f"up at {where}, but it rejected WEAVIATE_API_KEY",
                     ("The container started with another key. After changing .env, restart it with "
                      "`docker compose up -d`.",))
    if meta.status_code != 200:
        return Check("Weaviate", PROBLEM, f"up at {where}, but /v1/meta answers HTTP {meta.status_code}")
    return Check("Weaviate", OK, f"version {meta.json()['version']} at {where}, key accepted")


def start_weaviate(world: World) -> StartResult:
    """`docker compose up -d weaviate` in the repo root: starts the container and changes no data. It is no stage:
    no lock, and it is also offered while a stage runs or for the finished study (none of its files change).

    It blocks the caller until docker returns (about 2 s with the image pulled, up to START_TIMEOUT on a first pull).
    Docker's output is scrubbed of the keys' values like every other text here."""
    try:
        secrets = world.secrets()
    except Exception:
        secrets = config.Secrets()
    result = _start(world)
    return StartResult(result.ok, _scrub(result.message, secrets), _scrub(result.output, secrets))


def _start(world: World) -> StartResult:
    if world.which("docker") is None:
        return StartResult(False, "docker is not on PATH")
    try:
        done = world.run(START_COMMAND, cwd=world.repo_root, timeout=START_TIMEOUT)
    except subprocess.TimeoutExpired as e:
        return StartResult(False, f"`docker compose up -d weaviate` did not finish in {START_TIMEOUT} s",
                           _tail(_text(e.stdout) + _text(e.stderr)))
    except OSError as e:
        return StartResult(False, f"`docker compose up -d weaviate` could not run: {type(e).__name__}: {e}")
    output = _tail(_text(done.stdout) + _text(done.stderr))
    if done.returncode != 0:
        return StartResult(False, f"`docker compose up -d weaviate` failed (exit code {done.returncode})", output)
    return StartResult(True, "Weaviate was started: it takes a few seconds to answer. The Run screen's `index` and "
                             "`retrieve` states update on its \"Check again\".")


def _text(value: Any) -> str:
    return value.decode("utf-8", "replace") if isinstance(value, bytes) else (value or "")


def _tail(text: str) -> str:
    return "\n".join(text.strip().splitlines()[-OUTPUT_LINES:])


# --------------------------------------------------------------------------------------
# Ollama
# --------------------------------------------------------------------------------------

def ollama_roles(cfg: Config) -> list[tuple[str, str]]:
    """(role, model) of every LLM role the config runs on Ollama."""
    return [(role, getattr(cfg.llm, role).model) for role in type(cfg.llm).model_fields
            if getattr(cfg.llm, role).provider == "ollama"]


def _gib(n: float) -> str:
    return f"{n / 2**30:.1f}"


class _Answered(Exception):
    """A service answered, but not with 200: what it said, not a connection problem."""

    def __init__(self, status_code: int, url: str) -> None:
        super().__init__(f"HTTP {status_code} at {url}")
        self.status_code, self.url = status_code, url


def _answer(response: Any, url: str) -> Any:
    """`response`, or `_Answered` for a status that isn't 200."""
    if response.status_code != 200:
        raise _Answered(response.status_code, url)
    return response


def _code(text: str) -> str:
    """`text` as code in the panel's Markdown, which would turn a URL into a link."""
    return f"`{text}`"


def check_ollama(cfg: Config | None, secrets: config.Secrets, world: World) -> Check:
    if cfg is None:
        return Check("Ollama", PROBLEM, "can't be checked: the config can't be loaded")
    roles = ollama_roles(cfg)
    url = secrets.ollama_base_url
    no_role = "not needed: no LLM role of this config uses it"
    if not url:
        return (Check("Ollama", DOWN, "OLLAMA_BASE_URL is not set", (f"{len(roles)} LLM role(s) of this config use it.",))
                if roles else Check("Ollama", NOT_NEEDED, no_role))
    native = llm._native_url(url)
    try:
        version = _answer(world.get(f"{native}/api/version", timeout=HTTP_TIMEOUT), "/api/version")
        tags = _answer(world.get(f"{native}/api/tags", timeout=HTTP_TIMEOUT), "/api/tags")
        loaded = _answer(world.get(f"{native}/api/ps", timeout=HTTP_TIMEOUT), "/api/ps")
    except requests.RequestException as e:
        if roles:
            return Check("Ollama", DOWN, f"not reachable at {_code(native)}",
                         (type(e).__name__, "Check `systemctl status ollama`."))
        return Check("Ollama", NOT_NEEDED, no_role)
    except _Answered as e:
        said = f"answers HTTP {e.status_code} to {e.url} at {_code(native)}"
        if roles:
            return Check("Ollama", PROBLEM, said, ("It is reachable, but this is not what Ollama answers: is something "
                                                   "else on that port, or is Ollama failing?",))
        return Check("Ollama", NOT_NEEDED, f"{no_role} (it {said})")
    pulled = {m["name"] for m in tags.json()["models"]}
    details, missing = [], []
    for role, model in roles:
        if llm._ollama_tag(model) in pulled:
            details.append(f"{role}: {model} is pulled")
        else:
            missing.append(model)
            details.append(f"{role}: {model} is NOT pulled: `ollama pull {llm._ollama_tag(model)}`")
    for m in loaded.json()["models"]:
        size, on_gpu = m.get("size") or 0, m.get("size_vram") or 0
        share = f"{on_gpu / size:.0%} on the GPU" if size else "size unknown"
        details.append(f"loaded now: {m['name']}, {share} ({_gib(on_gpu)} of {_gib(size)} GiB)")
    if not loaded.json()["models"]:
        details.append("no model is loaded now")
    version_text = f"version {version.json()['version']} at {_code(native)}"
    if missing:
        return Check("Ollama", PROBLEM, f"{version_text}, {len(missing)} model(s) not pulled", tuple(details))
    return Check("Ollama", OK, version_text + (f", {len(roles)} model(s) pulled" if roles else ""), tuple(details))


# --------------------------------------------------------------------------------------
# The GPU
# --------------------------------------------------------------------------------------

def check_gpu(world: World) -> Check:
    try:
        done = world.run(SMI_COMMAND, timeout=SMI_TIMEOUT)
    except FileNotFoundError:
        return Check("GPU", DOWN, "nvidia-smi is not installed or not on PATH")
    except subprocess.TimeoutExpired:
        return Check("GPU", DOWN, f"nvidia-smi did not answer in {SMI_TIMEOUT} s")
    except OSError as e:
        return Check("GPU", DOWN, f"nvidia-smi could not run: {type(e).__name__}: {e}")
    if done.returncode != 0:
        why = _first_line(_text(done.stderr) or _text(done.stdout)) or "no message"
        return Check("GPU", DOWN, f"nvidia-smi failed (exit code {done.returncode})", (why,))
    gpus = []
    for line in _text(done.stdout).splitlines():
        if not line.strip():
            continue
        try:
            name, used, total = (part.strip() for part in line.rsplit(",", 2))
            gpus.append((name, int(used), int(total)))
        except ValueError:
            return Check("GPU", DOWN, "nvidia-smi gave output that could not be read", (_first_line(line)[:120],))
    if not gpus:
        return Check("GPU", DOWN, "nvidia-smi lists no GPU")
    details = tuple(f"{name}: {used / 1024:.1f} of {total / 1024:.1f} GiB used, {(total - used) / 1024:.1f} GiB free"
                    for name, used, total in gpus)
    free, total = sum(t - u for _, u, t in gpus), sum(t for _, _, t in gpus)
    return Check("GPU", OK, f"{free / 1024:.1f} of {total / 1024:.1f} GiB free"
                 + (f" on {len(gpus)} GPUs" if len(gpus) > 1 else ""), details)


# --------------------------------------------------------------------------------------
# The keys
# --------------------------------------------------------------------------------------

def check_keys(cfg: Config | None, secrets: config.Secrets, error: str | None = None) -> Check:
    """Which keys are set, never what they are. Ok when every key this config needs is set."""
    names = [n for n in config.Secrets.model_fields if n != "ollama_base_url"]
    if error:
        return Check("Keys", PROBLEM, "the keys could not be read", (error,))
    details, missing = [], []
    for name in names:
        label = KEY_LABELS.get(name, name.upper())
        if getattr(secrets, name):
            details.append(f"{label}: set")
            continue
        if cfg is None:
            details.append(f"{label}: not set")
        elif name in OPTIONAL_KEYS:
            details.append(f"{label}: not set (optional: the models are public)")
        elif _stages_needing(cfg, name):
            missing.append(label)
            details.append(f"{label}: NOT SET, and {_need_text(cfg, name)}")
        else:
            details.append(f"{label}: not set (this config doesn't need it)")
    if cfg is None:
        return Check("Keys", PROBLEM, "which keys are needed can't be told: the config can't be loaded", tuple(details))
    if missing:
        return Check("Keys", PROBLEM, f"missing: {', '.join(missing)}", tuple(details))
    return Check("Keys", OK, "every key this config needs is set", tuple(details))


# --------------------------------------------------------------------------------------
# All of it
# --------------------------------------------------------------------------------------

def run_checks(cfg: Config | None, world: World, config_error: str | None = None) -> SystemReport:
    """Every check, in the order of the panel. `cfg` None: the config could not be loaded, and the lines that need it
    say so; the GPU and the keys that are set need none."""
    keys_error = None
    try:
        secrets = world.secrets()
    except Exception as e:
        secrets, keys_error = config.Secrets(), f"{type(e).__name__}: {e}"
    checks = [
        guarded("Weaviate", secrets, lambda: check_weaviate(cfg, secrets, world)),
        guarded("Ollama", secrets, lambda: check_ollama(cfg, secrets, world)),
        guarded("GPU", secrets, lambda: check_gpu(world)),
        guarded("Keys", secrets, lambda: check_keys(cfg, secrets, keys_error)),
    ]
    return SystemReport(checks, config_error)
