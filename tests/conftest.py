"""Shared test setup.

`chunkeval` is imported as the installed (editable) package: run `uv sync` once, then
`uv run pytest`. pytest itself is in the dev dependency group.
"""
import pytest
import yaml

from chunkeval.core import progress
from chunkeval.core.config import load_config
from chunkeval.core.schema import REPO_ROOT
from chunkeval.corpus.parsing import Piece, assemble_doc

DEFAULT_CONFIG = REPO_ROOT / "configs" / "default.yaml"


@pytest.fixture(scope="session")
def counter():
    """TokenCounter on the size tokenizer (bge-m3): tokenizer files only, ~20 MB, downloaded on
    first use. Session-scoped, since loading takes a few seconds; skips the test when the
    tokenizer can't be loaded (offline before the first download)."""
    from chunkeval.corpus.chunking.base import load_counter

    try:
        chunking = load_config(DEFAULT_CONFIG).chunking
        return load_counter(chunking.size_tokenizer, chunking.size_tokenizer_revision)
    except OSError as e:
        pytest.skip(f"size tokenizer unavailable: {e}")


@pytest.fixture(scope="module")
def embedders():
    """Every configured embedder (bge-m3, Qwen3-Embedding) on the GPU, by name. Mark the tests
    that use it `@pytest.mark.gpu`.

    Loaded once per test MODULE (~10 s) and unloaded at its end — not per session, because the
    live Ollama tests in test_llm.py need that GPU memory later in the same run. Skips when there
    is no CUDA GPU, when Ollama holds the GPU (`ollama ps` not empty), or when a model can't be
    loaded (offline before the first download: ~4.5 GB for bge-m3, ~1.2 GB for Qwen3).
    """
    import torch
    from chunkeval.core.config import load_secrets
    from chunkeval.corpus.embedding import Embedder, check_gpu_free, load_specs

    if not torch.cuda.is_available():
        pytest.skip("no CUDA GPU")
    try:
        check_gpu_free(load_secrets())
    except RuntimeError as e:
        pytest.skip(str(e))
    loaded = {}
    try:
        for name, spec in load_specs(load_config(DEFAULT_CONFIG)).items():
            loaded[name] = Embedder(spec)
    except OSError as e:
        for embedder in loaded.values():
            embedder.unload()
        pytest.skip(f"embedding model unavailable: {e}")
    yield loaded
    for embedder in loaded.values():
        embedder.unload()


@pytest.fixture
def steps(monkeypatch):
    """The progress steps a stage starts, as (name, total), in order: what the stage said it would count, as it said
    it. The total in a tracker's record isn't that: it rises when the count passes it."""
    started: list[tuple[str, int]] = []
    start = progress.step

    def recording(name, total):
        started.append((name, total))
        start(name, total)
    monkeypatch.setattr(progress, "step", recording)
    return started


@pytest.fixture
def tiny_doc():
    """A hand-built CanonicalDoc, small enough to reason about by hand: nested sections, a
    heading-only parent ("2. Methods"), tiny sibling sections ("2.2", "2.3"), list items, the
    abbreviations that broke the old regex sentence splitter, and a run-on sentence of ~400
    tokens with no full stop (longer than any max_tokens the tests use)."""
    def H(text, level=1):
        return Piece("heading", text, level=level)

    def P(text, type="paragraph"):
        return Piece(type, text)

    pieces = [
        H("1. Introduction"),
        P("Rice is grown in ca. 40 countries in Africa, e.g. in Côte d'Ivoire and Nigeria. "
          "Smith et al. (2020) reported yields of 3.5 t/ha for O. sativa. Fig. 3 shows the trend since 2010."),
        P("Yields depend on water, see Eq. (1) and Table 2. Irrigated vs. rainfed systems differ by "
          "approx. 2 t/ha. The gap has widened over the last decade."),
        H("2. Methods"),
        H("2.1 Sites", level=2),
        P("Trials ran at three sites in the Sahel and the humid forest zone. Each site had four "
          "replicates of every treatment. Soils were sampled before planting and after harvest."),
        H("2.2 Data", level=2),
        P("Weather data were daily."),
        H("2.3 Models", level=2),
        P("We fitted a mixed model."),
        H("3. Results"),
        P("Yields rose at every site. The largest gain was in the Sahel, where irrigation doubled "
          "the harvest. In the forest zone the gain was smaller but steady. Weeds were the main "
          "constraint in rainfed plots. Farmers adopted the new varieties quickly. Seed supply "
          "remained a bottleneck in remote villages. Prices for paddy were stable during the trial."),
        P("· Yield rose by 12% on average.", type="list_item"),
        P("· Labour costs fell.", type="list_item"),
        P("Stations recorded rainfall as follows: " + ", ".join(f"site {i} had {i * 7} mm" for i in range(60)) + "."),
        H("4. Conclusions"),
        P("Water management matters most. Further trials are planned for 2025."),
    ]
    return assemble_doc("tiny", "papers", "A tiny paper", pieces)


@pytest.fixture
def raw_config() -> dict:
    """configs/default.yaml as a plain dict — mutate it to build invalid configs."""
    return yaml.safe_load(DEFAULT_CONFIG.read_text(encoding="utf-8"))


def _prompts_now() -> dict:
    """Everything under the repo's prompts/, the folders too."""
    return {str(p): p.read_bytes() if p.is_file() else None for p in (REPO_ROOT / "prompts").rglob("*")}


@pytest.fixture
def repo_prompts_untouched():
    """Fails a test that wrote into the repo's prompts/: the UI's saves must go to a temporary `prompts_root`."""
    before = _prompts_now()
    yield
    assert _prompts_now() == before


@pytest.fixture
def cfg(tmp_path):
    """The validated default config, with data_dir, runs_dir and the shared LLM caches redirected to a temp dir.

    Fresh per test (tests may mutate it), and nothing a test writes via `run_dir` /
    `save_config` / `check_ollama` ends up in the real runs/ folder, nor any answer or judge call
    in the real data/llm_cache/, and a stage or a guard that reads or writes the data folder (the vector
    cache follows it) never sees the real one. A data_dir other than data/ changes `collection_namespace`
    to a name made from the temp path, which is what keeps a Weaviate name of a test off the real ones;
    a test that needs the default's own data_dir loads the config itself (`load_config(DEFAULT_CONFIG)`).
    """
    config = load_config(DEFAULT_CONFIG)
    config.paths.data_dir = tmp_path / "data"
    config.paths.runs_dir = tmp_path / "runs"
    config.paths.llm_cache_dir = tmp_path / "llm_cache"
    return config


class UIConfigs:
    """A `configs/` folder in a temp dir for the UI's tests, with full configs whose data_dir, runs_dir and LLM caches
    are temp dirs too (every one shares `runs_dir`, as the real ones do)."""

    def __init__(self, tmp_path, raw_config: dict) -> None:
        self.tmp_path = tmp_path
        self.raw = raw_config
        self.configs_dir = tmp_path / "configs"
        self.configs_dir.mkdir()
        self.runs_dir = tmp_path / "runs"

    def write(self, name: str = "default", run_id: str = "exp-a", **paths) -> "Path":
        raw = yaml.safe_load(yaml.safe_dump(self.raw))
        raw["run_id"] = run_id
        raw["paths"].update(data_dir=str(self.tmp_path / "data" / name), runs_dir=str(self.runs_dir),
                            llm_cache_dir=str(self.tmp_path / "llm_cache"), **paths)
        path = self.configs_dir / f"{name}.yaml"
        path.write_text(yaml.safe_dump(raw), encoding="utf-8")
        return path

    def load(self, name: str = "default"):
        return load_config(self.configs_dir / f"{name}.yaml")


@pytest.fixture
def ui_configs(tmp_path, raw_config) -> UIConfigs:
    """The configs folder the UI lists, in a temp dir: `ui_configs.write(name, run_id)` makes a config there."""
    return UIConfigs(tmp_path, raw_config)
