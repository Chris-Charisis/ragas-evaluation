# Testing

The tests import `chunkeval` as the installed package, so run `uv sync` once (see [Package layout](development.md#package-layout)). pytest and Streamlit (the `ui` group, which `dev` includes, so the UI's tests never skip silently) are in the dev dependency group, which `uv sync` installs too.

```bash
uv run pytest                                   # everything (needs Ollama, a free GPU, Weaviate and the OpenAI key)
uv run pytest -m "not ollama and not openai and not gpu and not weaviate"   # offline tests only (~115 s): run after every change
uv run pytest -m gpu                            # embedding models on the GPU (~10 s): run after changing embedding.py or the models
uv run pytest -m weaviate                       # the local Weaviate (~15 s): run after changing indexing.py or the Weaviate version
uv run pytest -m ollama                         # live Ollama tests only: run after upgrading Ollama or changing models
uv run pytest -m openai                         # OpenAI key + judge model (free): run before an eval run
uv run pytest tests/test_store.py -v            # one file, one line per test
uv run pytest -k crash                          # tests whose name contains "crash"
```

`.venv/bin/python -m pytest …` works the same way, without uv.

## What each file covers

One line per file: the details are in the file's docstring and in the names of its tests. A file with nothing under "Needs" runs anywhere, offline, and writes only to temporary folders.

**Shared code and the CLI**

| File | Covers | Needs |
|---|---|---|
| [test_config.py](../tests/test_config.py) | Loading and validating a config, `extends`, secrets, saving it with a run |  |
| [test_store.py](../tests/test_store.py) | Atomic writes, appends that survive a crash, tables, run folders |  |
| [test_llm.py](../tests/test_llm.py) | The LLM client: requests, unusable outputs, the checks before a stage | live tests: `ollama`, `openai` |
| [test_cli.py](../tests/test_cli.py) | Arguments, the stage table, and what the CLI does around every stage |  |
| [test_lock.py](../tests/test_lock.py) | One stage at a time, also after a killed process |  |
| [test_progress.py](../tests/test_progress.py) | What a running stage reports, and the time left |  |
| [test_status.py](../tests/test_status.py) | `chunkeval status`: each stage's state, and that it writes nothing |  |
| [test_data_guard.py](../tests/test_data_guard.py) | The refusal to replace output that other settings made in the data folder |  |
| [test_removal.py](../tests/test_removal.py) | `remove-corpus`: one corpus gone, the others untouched |  |
| [test_finished_study.py](../tests/test_finished_study.py) | **The finished study stays valid:** prompt hashes, cache keys, provenance records. If one fails, undo the change that caused it |  |

**The stages**

| File | Covers | Needs |
|---|---|---|
| [test_parsing.py](../tests/test_parsing.py) | `parse`: which part of a document is kept, OCR, titles, the offsets | one test: two PDFs of the study and Docling's models |
| [test_audit.py](../tests/test_audit.py) | `audit`: each check on hand-made text |  |
| [test_chunking.py](../tests/test_chunking.py) | `chunk`: what must hold for every chunk, for all 6 configurations | the bge-m3 tokenizer |
| [test_embedding.py](../tests/test_embedding.py) | `embed`: the vector cache; the real models' prompts and vectors | live tests: `gpu` |
| [test_indexing.py](../tests/test_indexing.py) | `index`: schema, provenance, when a collection is rebuilt or refused | live tests: `weaviate` |
| [test_generation.py](../tests/test_generation.py) | `gen-qa`: units, the prompt and output format, resuming | the bge-m3 tokenizer |
| [test_quote_locator.py](../tests/test_quote_locator.py) | Finding an evidence quote in the text, on which every span depends |  |
| [test_filtering.py](../tests/test_filtering.py) | `filter-qa`: the checks, the critic, removing duplicates |  |
| [test_retrieval.py](../tests/test_retrieval.py) | `retrieve`: query vectors, the oracle and random baselines, input checks | live tests: `weaviate` |
| [test_retrieval_metrics.py](../tests/test_retrieval_metrics.py) | The span metrics, on cases worked out by hand |  |
| [test_answering.py](../tests/test_answering.py) | `answer`: the prompt, abstentions, the answer cache |  |
| [test_ragas_eval.py](../tests/test_ragas_eval.py) | `eval`: the same scores as Ragas itself, the judge cache, the cost guard |  |
| [test_analysis.py](../tests/test_analysis.py) | `report`: the statistics on hand-computed cases, the ranking rule, the whole report |  |

**The UI**

| File | Covers | Needs |
|---|---|---|
| [test_ui_runner.py](../tests/test_ui_runner.py) | Starting and stopping a stage, current estimates, locked stages, new experiments |  |
| [test_ui_page.py](../tests/test_ui_page.py) | The Run screen |  |
| [test_ui_setup.py](../tests/test_ui_setup.py) | The Setup form's rules: the file it writes, when a data folder is new |  |
| [test_ui_setup_page.py](../tests/test_ui_setup_page.py) | The Setup screen |  |
| [test_ui_subject.py](../tests/test_ui_subject.py) | The prompt templates, and reading a subject back from its files |  |
| [test_ui_reuse.py](../tests/test_ui_reuse.py) | What a new data folder takes over, whole or not at all |  |
| [test_ui_questions.py](../tests/test_ui_questions.py) | The Questions screen's data: reasons, marked evidence, filters |  |
| [test_ui_questions_page.py](../tests/test_ui_questions_page.py) | The Questions screen, browsing |  |
| [test_ui_labelling.py](../tests/test_ui_labelling.py) | Hand labels: matching the sample, saving, agreement, the warning before `eval` |  |
| [test_ui_labelling_page.py](../tests/test_ui_labelling_page.py) | Labelling on screen, and that it gives no decision away |  |
| [test_ui_results.py](../tests/test_ui_results.py) | The Results screen's data: the report folder, labels, colours |  |
| [test_ui_results_page.py](../tests/test_ui_results_page.py) | The Results screen |  |
| [test_ui_system.py](../tests/test_ui_system.py) | The system check, and that no key is ever shown |  |
| [test_ui_system_panel.py](../tests/test_ui_system_panel.py) | The System panel in the sidebar |  |

**What the live tests need:**
- **`ollama`:** Ollama running with the models pulled, and `OLLAMA_BASE_URL`.
- **`openai`:** `OPENAI_API_KEY`. They only call a free metadata endpoint, so there's no cost.
- **`gpu`:** a CUDA GPU with no Ollama model loaded; the models (~4.5 GB and ~1.2 GB) are downloaded on first use.
- **`weaviate`:** Weaviate running (`docker compose up -d`) and `WEAVIATE_API_KEY`. They touch only collections named `*_pytest`.

## Good to know

- **Live tests skip themselves** when their service isn't available. If Ollama isn't running, `uv run pytest` still passes, and the live tests show as skipped instead of failing.
- **Tests never touch real data.** The `cfg` fixture, and `config_file` in `tests/test_cli.py`, point `data_dir` and `runs_dir` to a temporary folder (the vector caches and the collection namespace follow `data_dir`; `cfg` also redirects `llm_cache_dir`), so nothing is written to `runs/` or `data/`, and a guard on the data folder never reads them. A test of something that follows the repo's own `data/` (the paths a record saves relative to the repo, the collection names without a namespace) loads the default config itself with only `runs_dir` redirected (`repo_cfg` in `tests/test_config.py`).
- **The `ollama` tests load the models onto the GPU** (about 20 s) and unload them at the end, even when a test fails. Don't run them while embedding is using the GPU.
- **The `gpu` tests load both embedders once per test module** and unload them at its end, so they're gone before the `ollama` tests run. They skip when there's no CUDA GPU or when Ollama holds a model.
- **A generator must be 100% on the GPU.** `test_live_check_ollama` fails if `qa_generator` or `rag_generator` is partly offloaded to the CPU. If you switch to one of the MoE generators, which offload by design, relax that assertion.
- **Writing new tests:**
  - A test that saves from the Setup screen with a changed subject passes a temporary `prompts_root` (`setup.save`, `runner.Services`); `conftest.py`'s `repo_prompts_untouched` fails one that writes into the repo's `prompts/`.
  - Use the fixtures from `conftest.py`: `cfg` (a validated config), `raw_config` (the YAML as a dict, for building invalid configs) and `steps` (the progress steps a stage starts, as `(name, total)`, as it said them: a tracker's own total rises when its count passes it, so assert the step's total here, and the count on `track(...)`'s tracker, as the stage tests do).
  - Mark tests that need a service: `@pytest.mark.ollama`, `@pytest.mark.openai`, `@pytest.mark.weaviate`, or `@pytest.mark.gpu` for embedding models.
  - The markers are registered in `pyproject.toml`.
