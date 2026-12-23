"""ui/setup.py — what the Setup screen does, without Streamlit: the difference of a config to default.yaml, the fields
of the form and what the changed ones make of the settings, the documents, the models and the judge's price, when a new
experiment gets a data folder of its own, and saving, which only ever makes a new file.

All offline, under tmp_path: the configs folder, runs and data are temp dirs (`ui_configs`), and the finished study's
data folder is one too (`study`), so nothing here depends on what this computer has.
"""
import copy
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from chunkeval.core import config
from chunkeval.core.schema import REPO_ROOT
from chunkeval.evaluation import answering
from chunkeval.qa import filtering, generation
from chunkeval.ui import reuse, results, runner, setup, subject
from conftest import DEFAULT_CONFIG
from test_ui_reuse import Source


@pytest.fixture(autouse=True)
def study(tmp_path, monkeypatch) -> Path:
    """The finished study's data folder, as these tests know it: an empty temp path."""
    folder = tmp_path / "study_data"
    monkeypatch.setattr(runner, "STUDY_DATA_DIR", folder)
    return folder


pytestmark = pytest.mark.usefixtures("repo_prompts_untouched")


@pytest.fixture
def configs(ui_configs):
    ui_configs.write()
    return ui_configs


def source(configs, name="default") -> setup.Source:
    return setup.load_source(configs.configs_dir, configs.configs_dir / f"{name}.yaml")


def prompts_root(configs) -> Path:
    """Where the saves of these tests put an experiment's own prompts."""
    return configs.tmp_path / "prompts_root"


def save(configs, values, name="new-exp", own=False, base="default") -> Path:
    return setup.save(configs.configs_dir, source(configs, base), values, name, own, configs.tmp_path / "data_root",
                      prompts_root=prompts_root(configs))


def files(configs) -> dict:
    return {p.name: p.read_bytes() for p in configs.configs_dir.iterdir()}


def rewrite(path: Path, change) -> None:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    change(raw)
    path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")


def saved(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def pdf_folder(tmp_path: Path, name="pdfs", files=("a.pdf",)) -> Path:
    folder = tmp_path / name
    folder.mkdir(parents=True, exist_ok=True)
    for file in files:
        (folder / file).write_bytes(b"%PDF-1.4")
    return folder


def refused(configs, values, text, **kwargs):
    """Saving is refused with `text` among its problems, and no file changes or appears."""
    before = files(configs)
    with pytest.raises(runner.ExperimentError, match=text):
        save(configs, values, **kwargs)
    assert files(configs) == before


# --------------------------------------------------------------------------------------
# The difference to default.yaml
# --------------------------------------------------------------------------------------

@pytest.mark.parametrize("base, new", [
    ({"a": {"b": {"c": 1, "d": 2}}, "e": 3}, {"a": {"b": {"c": 5, "d": 2}}, "e": 3}),       # nested change
    ({"a": [1, 2, 3], "b": {"c": ["x"]}}, {"a": [3, 1], "b": {"c": []}}),                   # lists, as a whole
    ({"a": 1, "b": {"c": 2, "d": 3}}, {"b": {"d": 3}}),                                      # removed keys
    ({"m": {"x": {"p": 1}}}, {"m": {"x": {"p": 1}, "y": {"p": 2, "q": []}}}),               # added map entry
    ({"m": {"x": {"p": 1}, "y": 2}, "n": 1}, {"m": {}, "n": 1}),                             # emptied mapping
    ({"m": {}}, {"m": {"x": 1}}),
    ({"m": {"x": 1}}, {"m": 5}),                                                             # a mapping becomes a value
    ({"m": 5}, {"m": {"x": 1}}),                                                             # and the other way round
    ({}, {"a": {"b": 1}}),
    ({"a": {"b": 1}}, {}),
    ({"a": {"b": 1}, "c": [1]}, {"a": {"b": 1}, "c": [1]}),                                  # equal
])
def test_overlay_is_the_inverse_of_merge_config(base, new):
    before = copy.deepcopy((base, new))
    assert config.merge_config(base, setup.overlay(base, new)) == new
    assert (base, new) == before                                                    # neither is changed


def test_overlay_of_equal_configs_is_empty_and_holds_only_what_differs():
    base = {"a": {"b": 1, "c": [1, 2]}, "d": "x"}
    assert setup.overlay(base, copy.deepcopy(base)) == {}
    assert setup.overlay(base, {"a": {"b": 2, "c": [1, 2]}}) == {"d": None, "a": {"b": 2}}


def test_an_untouched_form_changes_nothing(configs):
    src = source(configs)
    for values in ({}, setup.defaults(src)):
        planned = setup.plan(src, values, "same")
        assert planned.problems == [] and planned.changes == [] and planned.builds == [] and not planned.own_data
        assert yaml.safe_load(planned.text) == {"extends": "default.yaml", "run_id": "same"}
        assert planned.settings == {**src.settings, "run_id": "same"}


def test_an_untouched_field_is_not_added_to_a_source_that_leaves_it_to_its_default(configs):
    """The form shows the default of a setting the source doesn't write; only a change writes it."""
    def leave_out(raw):
        for role in ("rag_generator", "judge"):
            for setting in ("temperature", "max_tokens", "reasoning_effort"):
                raw["llm"][role].pop(setting, None)
        del raw["ragas"]["prices"]["gpt-4.1-mini-2025-04-14"]

    rewrite(configs.configs_dir / "default.yaml", leave_out)
    src = source(configs)
    planned = setup.plan(src, setup.defaults(src), "same")
    assert planned.changes == [] and planned.settings == {**src.settings, "run_id": "same"}


def test_the_real_default_config_with_form_changes_loads_as_expected(tmp_path):
    """The real default.yaml (its relative paths, its comments), several fields changed: the saved file loads as
    default.yaml with exactly those changes."""
    configs_dir = tmp_path / "configs"
    configs_dir.mkdir()
    (configs_dir / "default.yaml").write_bytes(DEFAULT_CONFIG.read_bytes())
    src = setup.load_source(configs_dir, configs_dir / "default.yaml")
    name = "setup-test-of-the-default"
    path = setup.save(configs_dir, src, {
        "methods": ["sentence", "recursive"], "overlap": [True], "baseline": "sentence_overlap", "target_tokens": 300,
        "qa_generator_max_tokens": None, "qa_critic_effort": setup.NOT_SENT, "mode": "hybrid", "hybrid_alpha": 0.7,
        "k_values": [1, 3, "7"], "max_cost_usd": 20.0, "price_output": 0.6, "corpora": ["papers"],
    }, name, data_root=tmp_path / "data_root", prompts_root=tmp_path / "prompts_root")

    expected = config.load_config(DEFAULT_CONFIG)
    expected.run_id = name
    expected.paths.data_dir = REPO_ROOT / "data" / name
    del expected.paths.corpora["reports"], expected.parsing.body["reports"]
    expected.chunking.methods, expected.chunking.overlap = ["sentence", "recursive"], [True]
    expected.chunking.target_tokens = 300
    expected.analysis.baseline = "sentence_overlap"
    expected.llm.qa_generator.max_tokens = None
    expected.llm.qa_critic.reasoning_effort = None
    expected.retrieval.mode, expected.retrieval.hybrid_alpha = "hybrid", 0.7
    expected.retrieval.k_values = [1, 3, 7]
    expected.ragas.max_cost_usd = 20.0
    expected.ragas.prices["gpt-6-luna"].output = 0.6
    assert config.load_config(path) == expected
    assert (configs_dir / "default.yaml").read_bytes() == DEFAULT_CONFIG.read_bytes()
    text = path.read_text(encoding="utf-8")
    assert text.splitlines()[:3] == ["# Made by the UI's Setup screen, starting from default.yaml.",
                                     "extends: default.yaml", f'run_id: "{name}"']
    assert set(saved(path)) == {"extends", "run_id", "paths", "parsing", "chunking", "llm", "retrieval", "ragas",
                                "analysis"}                                                 # only what differs
    assert saved(path)["paths"] == {"data_dir": f"data/{name}", "corpora": {"reports": None}}


def test_a_source_with_settings_the_form_does_not_show_keeps_them(configs):
    configs.write("other", run_id="exp-b")

    def hand_written(raw):
        raw["seed"] = 7
        raw["qa"]["fuzzy_match_threshold"] = 80
        raw["ollama"]["concurrency"] = 4
        raw["analysis"]["ci"] = 0.9
        raw["embedding"]["batch_size"] = 8
        raw["parsing"]["title_overrides"] = None

    rewrite(configs.configs_dir / "other.yaml", hand_written)
    before = files(configs)
    path = save(configs, {}, base="other")
    expected = config.load_config(configs.configs_dir / "other.yaml")
    expected.run_id = "new-exp"
    assert config.load_config(path) == expected
    assert saved(path)["extends"] == "default.yaml" and saved(path)["seed"] == 7
    assert path.read_text(encoding="utf-8").startswith("# Made by the UI's Setup screen, starting from other.yaml.\n")
    assert {name: files(configs)[name] for name in before} == before     # neither default.yaml nor the source


def test_only_the_changed_field_is_set_in_a_source_that_extends_another(configs):
    (configs.configs_dir / "small.yaml").write_text(
        "extends: default.yaml\nrun_id: exp-small\nchunking: {min_section_tokens: 10}\n", encoding="utf-8")
    path = save(configs, {"top_k": 7}, base="small")
    assert saved(path) == {"extends": "default.yaml", "run_id": "new-exp", "chunking": {"min_section_tokens": 10},
                           "retrieval": {"top_k": 7}}


def test_the_same_set_keeps_the_configs_order_and_is_no_change(configs):
    src = source(configs)
    planned = setup.plan(src, {"methods": ["recursive", "character", "sentence"], "overlap": [True, False],
                               "question_types": ["reasoning", "definition", "numeric", "factoid"],
                               "k_values": [10, 5, 3, 1]}, "same")
    assert planned.changes == [] and planned.problems == []


def test_keep_order():
    assert setup.keep_order(["c", "a", "b"], ["b", "c", "a"]) == ["b", "c", "a"]
    assert setup.keep_order(["d", "c", "a"], ["c", "b", "a"], ("a", "b", "c", "d")) == ["c", "a", "d"]
    assert setup.keep_order(["b", "a"], [], ("a", "b")) == ["a", "b"]
    assert setup.keep_order(["a", "a"], ["a"]) == ["a", "a"]                    # left for the checks to refuse


# --------------------------------------------------------------------------------------
# The baseline and the names of the setups
# --------------------------------------------------------------------------------------

def test_the_setups_are_named_as_on_the_results_screen():
    for setup_key in setup.baseline_options(list(setup.METHODS), [False, True]):
        assert setup.setup_label(setup_key) == results.setup_name(setup_key)


def test_the_baseline_stays_while_it_is_an_option(configs):
    options = setup.baseline_options(["recursive", "sentence"], [True])
    assert options == ["sentence_overlap", "recursive_overlap"]
    assert setup.keep_baseline("recursive_overlap", "character_overlap", options) == "recursive_overlap"
    assert setup.keep_baseline("gone", "recursive_overlap", options) == "recursive_overlap"       # the source's
    assert setup.keep_baseline(None, "character_no_overlap", options) == "sentence_overlap"       # the first
    assert setup.keep_baseline("x", "y", []) == "y"
    # Left as the source has it, but no setup any more: another one is chosen, and saved.
    path = save(configs, {"methods": ["sentence"]})
    assert saved(path)["analysis"] == {"baseline": "sentence_no_overlap"}


def test_neither_the_logic_nor_the_page_loads_the_analysis_modules():
    """`app.py` imports every page at the start, and naming the setups mustn't load weaviate, matplotlib and scipy."""
    code = ("import sys\nfrom chunkeval.ui import setup\n"
            "setup.setup_label('character_overlap')\n"
            "assert 'streamlit' not in sys.modules\n"
            "import chunkeval.ui.setup_page\n"
            "heavy = [m for m in ('chunkeval.analysis', 'matplotlib', 'weaviate', 'torch', 'ragas') if m in sys.modules]\n"
            "assert not heavy, heavy\n")
    subprocess.run([sys.executable, "-c", code], check=True, cwd=REPO_ROOT)


# --------------------------------------------------------------------------------------
# The data folder
# --------------------------------------------------------------------------------------

@pytest.mark.parametrize("values, own", [
    ({"methods": ["sentence"]}, True),                      # also a shorter list of methods
    ({"overlap": [False]}, True),
    ({"target_tokens": 300}, True),
    ({"max_tokens": 600}, True),
    ({"overlap_ratio": 0.2}, True),
    ({"min_section_tokens": 10}, True),
    ({"primary": "qwen3_06b", "secondary": ["bge_m3"]}, True),
    ({"secondary": []}, True),
    ({"qa_generator_model": "another:7b"}, True),
    ({"qa_generator_temperature": 0.2}, True),
    ({"qa_generator_max_tokens": 700}, True),
    ({"qa_generator_effort": "low"}, True),
    ({"qa_critic_model": "another:7b"}, True),
    ({"qa_critic_temperature": 0.2}, True),
    ({"qa_critic_max_tokens": None}, True),
    ({"qa_critic_effort": setup.NOT_SENT}, True),
    ({"docs_per_corpus": 10}, True),
    ({"max_questions_per_doc": 5}, True),
    ({"unit_min_tokens": 120}, True),
    ({"unit_max_tokens": 500}, True),
    ({"two_span_ratio": 0.0}, True),
    ({"question_types": ["factoid"]}, True),
    ({"critic_min_score": 3}, True),
    ({"dedup_cosine_threshold": 0.9}, True),
    ({"add": True}, True),                                  # a new collection of documents
    ({"baseline": "recursive_overlap"}, False),
    ({"rag_generator_model": "another:7b"}, False),
    ({"rag_generator_temperature": 0.2}, False),
    ({"rag_generator_max_tokens": None}, False),
    ({"rag_generator_effort": "low"}, False),
    ({"judge_provider": "ollama", "judge_model": "gpt-oss:20b"}, False),
    ({"judge_model": "gpt-4.1-mini-2025-04-14"}, False),
    ({"judge_temperature": 0.2}, False),
    ({"judge_effort": "low"}, False),
    ({"mode": "hybrid"}, False),
    ({"mode": "hybrid", "hybrid_alpha": 0.2}, False),
    ({"top_k": 7}, False),
    ({"k_max": 30}, False),
    ({"k_values": [1, 5]}, False),
    ({"budget_tokens": 999}, False),
    ({"sample_per_corpus": 10}, False),
    ({"max_cost_usd": 3.0}, False),
    ({"price_input": 0.2}, False),
    ({"corpora": ["papers"]}, False),                       # a collection only left out builds nothing
])
def test_which_changes_need_a_data_folder_of_their_own(configs, values, own):
    values = dict(values)
    if values.pop("add", False):
        values.update(add_name="theses", add_folder=str(pdf_folder(configs.tmp_path)))
    planned = setup.plan(source(configs), values, "new-exp")
    assert planned.problems == []
    assert planned.changes                                              # the change is one
    assert bool(planned.builds) is own and planned.own_data is own, planned.builds
    expected = "data/new-exp" if own else str(configs.tmp_path / "data" / "default")
    assert planned.settings["paths"]["data_dir"] == expected


@pytest.mark.parametrize("change, counts", [
    (lambda c: setattr(c, "seed", 1), True),
    (lambda c: c.parsing.include_labels.pop(), True),
    (lambda c: setattr(c.parsing, "title_overrides", None), True),
    (lambda c: setattr(c.embedding, "batch_size", 4), True),
    (lambda c: setattr(c.qa, "fuzzy_match_threshold", 50), True),
    (lambda c: setattr(c.weaviate, "host", "elsewhere"), True),        # not listed as building nothing: it counts
    (lambda c: setattr(c.prompts, "qa_generation", Path("/x.md")), True),
    (lambda c: c.paths.corpora.update(papers=Path("/elsewhere")), True),
    (lambda c: setattr(c.prompts, "rag_answer", Path("/x.md")), False),
    (lambda c: setattr(c.paths, "runs_dir", Path("/x")), False),
    (lambda c: setattr(c.paths, "llm_cache_dir", Path("/x")), False),
    (lambda c: setattr(c.ollama, "context_length", 1), False),
    (lambda c: setattr(c.analysis, "ci", 0.5), False),
    (lambda c: (c.paths.corpora.pop("reports"), c.parsing.body.pop("reports")), False),
])
def test_which_settings_the_form_does_not_show_build_data(configs, change, counts):
    src = source(configs)
    new = src.cfg.model_copy(deep=True)
    change(new)
    assert bool(setup.building_changes(new, src.cfg)) is counts


def test_the_settings_that_force_a_data_folder_are_named(configs):
    assert setup.setting_names(["chunking.target_tokens", "paths.corpora.theses", "parsing.body.theses.start_titles",
                                "llm.qa_generator.model", "seed"]) == [
        "Target tokens", "Documents (theses)", "Question generator: model", "seed"]


def test_a_data_folder_of_its_own_can_be_asked_for(configs):
    planned = setup.plan(source(configs), {}, "new-exp", own_data=True)
    assert planned.own_data and planned.builds == []
    path = save(configs, {}, own=True)
    assert saved(path) == {"extends": "default.yaml", "run_id": "new-exp", "paths": {"data_dir": "data/new-exp"}}
    assert config.load_config(path).paths.data_dir == REPO_ROOT / "data" / "new-exp"


def test_without_a_change_that_builds_the_sources_data_folder_is_kept_as_written(configs):
    rewrite(configs.configs_dir / "default.yaml", lambda raw: raw["paths"].update(data_dir="data/shared"))
    path = save(configs, {"mode": "hybrid"})
    assert "paths" not in saved(path)
    assert config.load_config(path).paths.data_dir == REPO_ROOT / "data" / "shared"


def test_the_vector_cache_and_namespace_go_only_with_a_data_folder_of_its_own(configs):
    """With either kept, the new experiment would replace the source's vectors or collections."""
    configs.write("other", run_id="exp-b")

    def shared(raw):
        raw["embedding"]["cache_dir"] = str(configs.tmp_path / "vectors")
        raw["weaviate"]["namespace"] = "mine"

    rewrite(configs.configs_dir / "other.yaml", shared)
    kept = config.load_config(save(configs, {"mode": "hybrid"}, "kept", base="other"))
    assert kept.embedding.cache_dir == configs.tmp_path / "vectors" and kept.weaviate.namespace == "mine"
    assert kept.paths.data_dir == configs.tmp_path / "data" / "other"
    for name, values, own in (("asked", {}, True), ("forced", {"target_tokens": 300}, False)):
        made = config.load_config(save(configs, values, name, own=own, base="other"))
        assert made.embedding.cache_dir is None and made.weaviate.namespace is None
        assert made.embedding_cache_dir == REPO_ROOT / "data" / name / "embeddings"
        assert made.collection_namespace == name


def test_the_finished_studys_config_is_a_normal_starting_point(configs, study):
    configs.write("study", run_id=runner.READ_ONLY_RUNS[0])
    rewrite(configs.configs_dir / "study.yaml", lambda raw: raw["paths"].update(data_dir=str(study)))
    before = files(configs)
    shared = setup.plan(source(configs, "study"), {"mode": "hybrid"}, "full-hybrid")
    assert shared.problems == [] and not shared.own_data
    assert runner.locked_reason(shared.cfg, "chunk") and not runner.locked_reason(shared.cfg, "retrieve")
    own = config.load_config(save(configs, {"target_tokens": 300}, base="study"))
    assert own.paths.data_dir != study and not any(runner.locked_reason(own, s) for s in runner.stages_shown())
    assert {name: files(configs)[name] for name in before} == before


# --------------------------------------------------------------------------------------
# The documents
# --------------------------------------------------------------------------------------

@pytest.mark.parametrize("rule", [None, "papers", "reports"])
def test_adding_a_collection_of_documents(configs, rule):
    folder = pdf_folder(configs.tmp_path, files=("a.pdf", "b.PDF", "notes.txt"))
    path = save(configs, {"add_name": "Theses_2", "add_folder": f" {folder} ", "add_rule": rule})
    cfg = config.load_config(path)
    assert list(cfg.paths.corpora) == ["papers", "reports", "Theses_2"]
    assert cfg.paths.corpora["Theses_2"] == folder
    base = source(configs).cfg
    if rule is None:
        assert "Theses_2" not in cfg.parsing.body
    else:
        assert cfg.parsing.body["Theses_2"] == base.parsing.body[rule]
    assert cfg.parsing.body["papers"] == base.parsing.body["papers"]
    assert saved(path)["paths"]["corpora"] == {"Theses_2": str(folder)}             # outside the repo: absolute
    assert saved(path)["paths"]["data_dir"] == "data/new-exp"
    assert cfg.parsing.title_overrides == base.parsing.title_overrides


def test_the_rules_are_described_by_what_they_keep(configs):
    assert setup.body_rules(source(configs)) == {"papers": "from the introduction to the references",
                                                 "reports": "without front and back matter"}


def test_a_folder_may_be_relative_to_the_repo_or_start_with_a_tilde(configs, monkeypatch):
    monkeypatch.setenv("HOME", str(configs.tmp_path))
    folder = pdf_folder(configs.tmp_path)
    assert setup.document_folder("~/pdfs") == folder
    assert setup.document_folder("a/../docs") == REPO_ROOT / "docs"
    assert setup.document_folder(str(folder)) == folder
    path = save(configs, {"add_name": "theses", "add_folder": "~/pdfs"})
    assert saved(path)["paths"]["corpora"] == {"theses": str(folder)}
    # Under the repo it is stored relative to it (no folder of the repo holds a PDF: the count is faked).
    monkeypatch.setattr(setup, "pdf_count", lambda where: 3 if where == REPO_ROOT / "docs" else None)
    planned = setup.plan(source(configs), {"add_name": "theses", "add_folder": str(REPO_ROOT / "docs")}, "x")
    assert planned.settings["paths"]["corpora"]["theses"] == "docs"


def test_dot_dot_after_a_link_is_followed_as_the_system_does(configs):
    pdf_folder(configs.tmp_path / "real", "pdfs")
    (configs.tmp_path / "real" / "sub").mkdir()
    (configs.tmp_path / "link").symlink_to(configs.tmp_path / "real" / "sub")
    found = setup.document_folder(str(configs.tmp_path / "link" / ".." / "pdfs"))
    assert found == (configs.tmp_path / "real" / "pdfs").resolve() and setup.pdf_count(found) == 1


def test_the_pdfs_are_counted_as_parse_takes_them(tmp_path):
    folder = pdf_folder(tmp_path, files=("a.pdf", "b.PDF", "c.txt", "d.pdf.bak"))
    pdf_folder(folder, "sub", files=("e.pdf",))                             # not right in the folder
    assert setup.pdf_count(folder) == 2
    assert setup.pdf_count(tmp_path / "nowhere") is None and setup.pdf_count(folder / "c.txt") is None


def test_leaving_out_both_default_collections(configs):
    folder = pdf_folder(configs.tmp_path)
    path = save(configs, {"corpora": [], "add_name": "theses", "add_folder": str(folder), "add_rule": "papers"})
    cfg = config.load_config(path)
    assert list(cfg.paths.corpora) == ["theses"] and list(cfg.parsing.body) == ["theses"]
    assert saved(path)["paths"]["corpora"] == {"papers": None, "reports": None, "theses": str(folder)}


def test_a_collection_left_out_of_the_source_can_be_added_again(configs):
    folder = pdf_folder(configs.tmp_path)
    configs.write("few", run_id="exp-few")

    def papers_only(raw):
        del raw["paths"]["corpora"]["reports"], raw["parsing"]["body"]["reports"]

    rewrite(configs.configs_dir / "few.yaml", papers_only)
    path = save(configs, {"add_name": "reports", "add_folder": str(folder)}, base="few")
    cfg = config.load_config(path)
    assert cfg.paths.corpora["reports"] == folder and "reports" not in cfg.parsing.body   # "everything"


@pytest.mark.parametrize("name", ["1theses", "a-b", "a b", "_x", "ä", ""])
def test_a_bad_collection_name_is_refused(configs, name):
    folder = pdf_folder(configs.tmp_path)
    refused(configs, {"add_name": name, "add_folder": str(folder)}, "New collection: the name .* isn't allowed")


@pytest.mark.parametrize("name, left_out", [("Papers", False), ("papers", False), ("REPORTS", True)])
def test_a_collection_name_the_source_has_is_refused(configs, name, left_out):
    values = {"add_name": name, "add_folder": str(pdf_folder(configs.tmp_path))}
    if left_out:
        values["corpora"] = ["papers"]                  # still a name the source has
    refused(configs, values, "has a collection called")


def test_a_name_that_differs_only_in_capitals_from_a_collection_with_capitals_is_refused(configs):
    def capitals(raw):
        raw["paths"]["corpora"]["Theses"] = str(configs.tmp_path / "elsewhere")

    rewrite(configs.configs_dir / "default.yaml", capitals)
    for name in ("theses", "Theses", "THESES"):
        refused(configs, {"add_name": name, "add_folder": str(pdf_folder(configs.tmp_path))},
                "has a collection called")


def test_a_folder_that_is_missing_empty_or_not_given_is_refused(configs):
    empty = pdf_folder(configs.tmp_path, "empty", files=("notes.txt",))
    pdf_folder(empty, "sub")
    for folder, text in ((str(configs.tmp_path / "nowhere"), "there is no folder"),
                         (str(empty), "holds no PDF"), ("", "give the folder that holds its PDFs"),
                         (str(empty / "notes.txt"), "there is no folder")):
        refused(configs, {"add_name": "theses", "add_folder": folder}, text)
    refused(configs, {"add_name": "theses", "add_folder": str(pdf_folder(configs.tmp_path)), "add_rule": "gone"},
            "default.yaml has no rule")


def test_no_collection_at_all_is_refused(configs):
    refused(configs, {"corpora": []}, "include at least one collection")


def test_a_rule_alone_adds_nothing(configs):
    assert setup.plan(source(configs), {"add_rule": "papers"}, "x").changes == []


# --------------------------------------------------------------------------------------
# The models and the judge's price
# --------------------------------------------------------------------------------------

def test_not_sent_and_an_empty_maximum_remove_the_key(configs):
    path = save(configs, {"qa_critic_effort": setup.NOT_SENT, "qa_critic_max_tokens": None,
                          "judge_effort": setup.NOT_SENT})
    assert saved(path)["llm"] == {"qa_critic": {"max_tokens": None, "reasoning_effort": None},
                                  "judge": {"reasoning_effort": None}}
    cfg = config.load_config(path)
    assert cfg.llm.qa_critic.max_tokens is None and cfg.llm.qa_critic.reasoning_effort is None
    assert cfg.llm.judge.reasoning_effort is None
    planned = setup.plan(source(configs), {"qa_critic_effort": setup.NOT_SENT, "qa_critic_max_tokens": None}, "x")
    assert not {"max_tokens", "reasoning_effort"} & set(planned.settings["llm"]["qa_critic"])


def test_the_judge_on_ollama_needs_no_price(configs):
    path = save(configs, {"judge_provider": "ollama", "judge_model": " gpt-oss:20b "})
    cfg = config.load_config(path)
    assert cfg.llm.judge.provider == "ollama" and cfg.llm.judge.model == "gpt-oss:20b"
    assert "ragas" not in saved(path)


def test_an_openai_judge_without_a_price_is_refused_and_with_one_accepted(configs):
    values = {"judge_model": "gpt-9"}
    refused(configs, values, "give the price of gpt-9")
    refused(configs, {**values, "price_input": 1.0, "price_output": None}, "give the price of gpt-9")
    path = save(configs, {**values, "price_input": 1.0, "price_output": 4.0})
    assert saved(path)["ragas"] == {"prices": {"gpt-9": {"input": 1.0, "output": 4.0}}}
    assert config.judge_price(config.load_config(path)).output == 4.0


def test_a_known_judges_price_is_written_only_when_changed(configs):
    known = setup.price_of(source(configs), "gpt-6-luna")
    assert known == (0.1, 0.5) and setup.price_of(source(configs), "gpt-9") == (None, None)
    path = save(configs, {"price_input": 0.1, "price_output": 0.5}, "same")
    assert saved(path) == {"extends": "default.yaml", "run_id": "same"}
    path = save(configs, {"price_input": 0.2}, "dearer")
    assert saved(path)["ragas"] == {"prices": {"gpt-6-luna": {"input": 0.2}}}
    refused(configs, {"price_input": None}, "give the price of gpt-6-luna")


def test_a_change_of_embedders_sets_what_retrieval_queries(configs):
    planned = setup.plan(source(configs), {"primary": "qwen3_06b", "secondary": []}, "x")
    assert planned.settings["retrieval"]["embedders"] == ["qwen3_06b"]
    path = save(configs, {"primary": "qwen3_06b", "secondary": ["bge_m3"]})
    cfg = config.load_config(path)
    assert cfg.embedding.primary == "qwen3_06b" and cfg.retrieval.embedders == ["qwen3_06b", "bge_m3"]
    refused(configs, {"primary": "qwen3_06b"}, "listed twice", name="twice")


@pytest.mark.parametrize("role", list(setup.LOCAL_ROLES))
def test_a_source_with_a_paid_local_role_is_refused(configs, role):
    """The UI asks for confirmation of a price only for `eval`, so only the judge may be paid."""
    rewrite(configs.configs_dir / "default.yaml", lambda raw: raw["llm"][role].update(provider="openai"))
    refused(configs, {}, f"{setup.LOCAL_ROLES[role]}: default.yaml runs it on openai")


def test_model_options_are_the_models_the_configs_use_for_the_provider(configs):
    cfg = configs.load()
    assert setup.model_options([cfg], "openai") == ["gpt-6-luna"]
    assert setup.model_options([cfg], "ollama", "typed:1b") == sorted(
        ["gemma4-allgpu:12b-it-q8_0", "gpt-oss:20b", "qwen3.5:9b-q8_0", "typed:1b"])


@pytest.mark.parametrize("role", [*setup.LOCAL_ROLES, "judge"])
def test_an_empty_model_name_is_refused(configs, role):
    refused(configs, {f"{role}_model": "  "}, "choose or type a model")


# --------------------------------------------------------------------------------------
# Refusals of a save
# --------------------------------------------------------------------------------------

@pytest.mark.parametrize("name, message", [("", "give the new experiment a name"), ("1x", "isn't allowed"),
                                           ("a b", "isn't allowed"), ("../x", "isn't allowed"),
                                           ("full_data-v1.0", "run_id of the finished study"),
                                           ("default", "default.yaml exists"), ("smoke-id", "has the run_id smoke-id"),
                                           ("old-run", "run folder"), ("has-data", "data folder"),
                                           ("x" * 300, "Name: ")])
def test_a_name_that_cant_be_used_is_refused(configs, name, message):
    configs.write("smoke", run_id="smoke-id")
    (configs.runs_dir / "old-run").mkdir(parents=True)
    (configs.tmp_path / "data_root" / "has-data").mkdir(parents=True)
    refused(configs, {}, message, name=name, own=True)


@pytest.mark.parametrize("name", runner.DATA_LAYOUT)
def test_a_folder_of_the_data_layout_cant_be_an_own_data_folder(configs, name):
    refused(configs, {"target_tokens": 300}, "data/'s own layout", name=name)


def test_the_data_folder_refusals_apply_only_when_the_experiment_gets_one(configs):
    """A change that builds nothing keeps the source's folder, whatever folder has the name."""
    (configs.tmp_path / "data_root" / "has-data").mkdir(parents=True)
    (configs.tmp_path / "data_root" / "more-data").mkdir(parents=True)
    assert save(configs, {"mode": "hybrid"}, "has-data").exists()
    assert save(configs, {"mode": "hybrid"}, "parsed").exists()
    refused(configs, {"target_tokens": 300}, "the data folder .*more-data exists", name="more-data")


def test_a_name_whose_collections_another_config_has_is_refused(configs):
    configs.write("other", run_id="exp-b")
    rewrite(configs.configs_dir / "other.yaml", lambda raw: raw["paths"].update(data_dir="data/a.b"))
    refused(configs, {"target_tokens": 300}, "other.yaml has another data folder", name="a-b")
    assert save(configs, {"mode": "hybrid"}, "a-b").exists()                  # without a folder of its own


@pytest.mark.parametrize("change", [
    lambda max_tokens, target: ({"max_tokens": 200}, "the maximum \\(200 tokens\\) is below the target \\(256\\)"),
    lambda *_: ({"unit_max_tokens": 50}, "maximum \\(50 tokens\\) is below its minimum \\(100\\)"),
    lambda *_: ({"top_k": 21, "k_values": [1]}, "top k \\(21\\) is above k max \\(20\\)"),
    lambda *_: ({"k_max": 8}, "the k values 10 are above k max \\(8\\)"),
])
def test_fields_that_dont_fit_each_other_are_refused(configs, change):
    values, message = change(None, None)
    refused(configs, values, message)


@pytest.mark.parametrize("values, message", [
    ({"overlap_ratio": 1.0}, "Overlap ratio: Input should be less than 1"),
    ({"overlap_ratio": -0.1}, "Overlap ratio"),
    ({"target_tokens": 0}, "Target tokens: Input should be greater than 0"),
    ({"target_tokens": 2.5}, "Target tokens: Input should be a valid integer"),
    ({"target_tokens": None}, "Target tokens: enter a value"),
    ({"min_section_tokens": -1}, "Minimum section tokens"),
    ({"qa_generator_temperature": 3.0}, "Question generator: temperature: Input should be less than or equal to 2"),
    ({"qa_generator_max_tokens": 0}, "Question generator: maximum tokens"),
    ({"judge_effort": "huge"}, "Judge: reasoning effort"),
    ({"judge_provider": "azure"}, "Judge: where it runs"),
    ({"critic_min_score": 6}, "Critic's minimum score"),
    ({"two_span_ratio": 1.5}, "Share of two-paragraph questions"),
    ({"dedup_cosine_threshold": 0.0}, "Duplicate threshold"),
    ({"mode": "hybrid", "hybrid_alpha": 2.0}, "Alpha"),
    ({"mode": "sparse"}, "Search"),
    ({"budget_tokens": 0}, "Token budget"),
    ({"k_values": ["x"]}, "'x' isn't a whole number"),
    ({"k_values": ["1.5"]}, "isn't a whole number"),
    ({"k_values": [0]}, "k values reported"),
    ({"k_values": [5, "5"]}, "repeated value"),
    ({"k_values": []}, "k values reported: choose at least one"),
    ({"methods": []}, "Chunking methods: choose at least one"),
    ({"methods": ["sentence", "sentence"]}, "listed twice"),
    ({"methods": ["semantic"]}, "Chunking methods"),
    ({"overlap": []}, "Overlap: choose at least one"),
    ({"question_types": []}, "Question types: choose at least one"),
    ({"sample_per_corpus": None}, "Judged questions per collection: enter a value"),
    ({"max_cost_usd": 0.0}, "Cost cap"),
    ({"max_cost_usd": float("inf")}, "Cost cap \\(USD\\): inf isn't a number"),
    ({"price_input": -1.0}, "Judge price"),
    ({"price_input": float("nan")}, "give the price"),
    ({"primary": "nope"}, "unknown embedder"),
    ({"qa_generator_model": "TODO"}, "TODO"),
])
def test_an_invalid_value_is_refused_whatever_the_widgets_allow(configs, values, message):
    refused(configs, values, message)


def test_the_problems_are_sentences_not_a_dump(configs):
    planned = setup.plan(source(configs), {"overlap_ratio": 1.0, "critic_min_score": 9}, "x")
    assert planned.cfg is None and planned.builds is None
    assert planned.problems == ["Overlap ratio: Input should be less than 1",
                                "Critic's minimum score: Input should be less than or equal to 5"]


def test_a_config_is_never_overwritten(configs):
    path = save(configs, {"top_k": 7})
    before = path.read_bytes()
    refused(configs, {"top_k": 9}, "new-exp.yaml exists already")
    assert path.read_bytes() == before


def test_the_preview_is_the_saved_file_and_has_a_placeholder_without_a_name(configs):
    src = source(configs)
    unnamed = setup.plan(src, {"target_tokens": 300}, "")
    assert 'run_id: "<name>"\n' in unnamed.text and "data_dir: data/<name>\n" in unnamed.text
    assert ("paths.data_dir", f'"{configs.tmp_path / "data" / "default"}"', '"data/<name>"') in unnamed.changes
    planned = setup.plan(src, {"target_tokens": 300}, "size-300")
    assert save(configs, {"target_tokens": 300}, "size-300").read_text(encoding="utf-8") == planned.text


def test_a_long_list_is_shown_as_its_length(configs):
    planned = setup.plan(source(configs), {"add_name": "theses", "add_folder": str(pdf_folder(configs.tmp_path)),
                                           "add_rule": "reports"}, "x")
    changes = {setting: (now, new) for setting, now, new in planned.changes}
    entries = len(source(configs).cfg.parsing.body["reports"].drop_titles)
    assert changes["parsing.body.theses.drop_titles"] == ("(not set)", f"{entries} entries")
    assert changes["parsing.body.theses.drop_title_prefixes"][1] == '["annex", "annexes", "appendix", "appendices"]'


@pytest.mark.parametrize("break_it, message", [
    (lambda path: path.unlink(), "is missing"),
    (lambda path: path.write_text("run_id: x\nnot_a_setting: 1\n", encoding="utf-8"), "can't be loaded"),
    (lambda path: path.write_text("{", encoding="utf-8"), "can't be loaded"),
])
def test_without_a_default_config_there_is_no_form(configs, break_it, message):
    configs.write("other", run_id="exp-b")
    break_it(configs.configs_dir / "default.yaml")
    with pytest.raises(setup.SetupError, match=f"default.yaml {message}"):
        source(configs, "other")


def test_the_digest_follows_what_the_source_says(configs):
    first = source(configs).digest
    path = configs.configs_dir / "default.yaml"
    path.write_text("# a comment\n" + path.read_text(encoding="utf-8"), encoding="utf-8")
    assert source(configs).digest == first
    rewrite(path, lambda raw: raw["retrieval"].update(top_k=9))
    assert source(configs).digest != first


def test_saving_writes_only_the_new_config(configs):
    def tree():
        return {str(p.relative_to(configs.tmp_path)) for p in configs.tmp_path.rglob("*")}

    before = tree()
    save(configs, {"target_tokens": 300})
    assert tree() - before == {os.path.join("configs", "new-exp.yaml")}


# --------------------------------------------------------------------------------------
# What a new experiment must not lose or pay
# --------------------------------------------------------------------------------------

def test_a_data_folder_the_source_has_already_is_not_the_new_experiments_own(configs):
    rewrite(configs.configs_dir / "default.yaml", lambda raw: raw["paths"].update(data_dir="data/size512"))
    refused(configs, {}, "uses data/size512 already", name="size512", own=True)
    assert save(configs, {}, "size512-v2", own=True).exists()


def test_a_new_collection_whose_collection_names_another_config_has_is_refused(configs):
    """`size` + `hard_papers` and `size_hard` + `papers`."""
    configs.write("other", run_id="exp-b")
    rewrite(configs.configs_dir / "other.yaml", lambda raw: raw["paths"].update(data_dir="data/size_hard"))
    values = {"add_name": "hard_papers", "add_folder": str(pdf_folder(configs.tmp_path))}
    refused(configs, values, "other.yaml has another data folder whose Weaviate collections", name="size")
    assert save(configs, values, "sizes").exists()


@pytest.mark.parametrize("values", [{"price_input": 0.0}, {"price_output": 0.0},
                                    {"price_input": 0.0, "price_output": 0.0},
                                    {"judge_model": "gpt-9", "price_input": 0.0, "price_output": 4.0}])
def test_a_price_of_0_is_refused_for_an_openai_judge(configs, values):
    refused(configs, values, "must be above 0.*would never stop a paid run")


def test_a_price_of_0_in_the_sources_own_prices_is_refused_too(configs):
    rewrite(configs.configs_dir / "default.yaml",
            lambda raw: raw["ragas"]["prices"].update({"gpt-6-luna": {"input": 0, "output": 0}}))
    refused(configs, {}, "the price of gpt-6-luna must be above 0")
    refused(configs, {"max_cost_usd": 1.0}, "the price of gpt-6-luna must be above 0")
    # the form's way out: give the price, or judge locally, where nothing is paid
    assert save(configs, {"price_input": 0.1, "price_output": 0.5}, "priced").exists()
    assert save(configs, {"judge_provider": "ollama", "judge_model": "qwen3:8b"}, "local").exists()


def own_pdfs(configs, **folders):
    """default.yaml's collections in temp folders with these PDFs."""
    paths = {name: str(pdf_folder(configs.tmp_path, f"own_{name}", files)) for name, files in folders.items()}
    rewrite(configs.configs_dir / "default.yaml", lambda raw: raw["paths"].update(corpora=paths))


def test_new_pdfs_with_the_file_names_of_an_included_collections_are_refused(configs):
    own_pdfs(configs, papers=("a.pdf", "b.pdf", "c.pdf", "d.pdf", "e.pdf"), reports=("r.pdf",))
    new = pdf_folder(configs.tmp_path, "new", ("a.pdf", "b.pdf", "c.pdf", "d.pdf", "x.pdf"))
    values = {"add_name": "theses", "add_folder": str(new)}
    refused(configs, values, r"another included collection \(4: a.pdf, b.pdf, c.pdf, …\). `parse` refuses that")
    planned = setup.plan(source(configs), values, "new-exp")
    assert len(planned.problems) == 1 and "x.pdf" not in planned.problems[0]
    # without the collection that has them there is nothing to clash with
    assert save(configs, {**values, "corpora": ["reports"]}, "without-papers").exists()


def test_a_collection_folder_that_isnt_on_this_computer_has_no_file_names(configs):
    rewrite(configs.configs_dir / "default.yaml", lambda raw: raw["paths"].update(
        corpora={"papers": str(configs.tmp_path / "gone"), "reports": str(configs.tmp_path / "gone2")}))
    assert save(configs, {"add_name": "theses", "add_folder": str(pdf_folder(configs.tmp_path))}).exists()


def test_clashes_between_the_sources_own_collections_dont_block_an_unrelated_change(configs):
    own_pdfs(configs, papers=("a.pdf",), reports=("a.pdf",))
    assert save(configs, {"target_tokens": 300}).exists()


@pytest.mark.parametrize("name, own, why", [
    ("thesis", True, "mine.yaml uses data/thesis already"),
    ("THESIS", True, "mine.yaml has another data folder whose Weaviate collections"),
    ("thesis-run", False, "mine.yaml has the run_id thesis-run already"),
])
def test_saving_checks_the_config_of_chunkeval_ui_wherever_it_is(configs, name, own, why):
    mine = configs.tmp_path / "mine.yaml"
    raw = yaml.safe_load((configs.configs_dir / "default.yaml").read_text(encoding="utf-8"))
    raw["run_id"] = "thesis-run"
    raw["paths"]["data_dir"] = "data/thesis"
    mine.write_text(yaml.safe_dump(raw), encoding="utf-8")
    before = files(configs)
    with pytest.raises(runner.ExperimentError, match=why):
        setup.save(configs.configs_dir, source(configs), {}, name, own, configs.tmp_path / "data_root", mine,
                   prompts_root=prompts_root(configs))
    assert files(configs) == before
    assert why.split(" ", 1)[1] in setup.name_problem(configs.configs_dir, source(configs), name, own,
                                                      configs.tmp_path / "data_root", extra=mine)


# --------------------------------------------------------------------------------------
# Copying into the new data folder (ui/reuse.py, tests/test_ui_reuse.py)
# --------------------------------------------------------------------------------------

def test_saving_copies_only_when_asked(ui_configs, tmp_path):
    """`on_copy` is what asks: a caller without it gets the config and no folder, as before."""
    made = Source(ui_configs, tmp_path)
    loaded = setup.load_source(ui_configs.configs_dir, ui_configs.configs_dir / "default.yaml")
    args = (ui_configs.configs_dir, loaded, {"target_tokens": 300})
    path = setup.save(*args, "not-asked", False, made.root, prompts_root=made.prompts_root)
    assert path == ui_configs.configs_dir / "not-asked.yaml" and path.exists() and not made.root.exists()
    got: list = []
    path = setup.save(*args, "asked", False, made.root, on_copy=got.append, prompts_root=made.prompts_root)
    assert path == ui_configs.configs_dir / "asked.yaml" and path.exists()
    (copied,) = got
    assert copied.folder == made.root / "asked" and (copied.folder / "qa" / "filtered.jsonl").exists()
    assert path.read_text(encoding="utf-8") == setup.plan(loaded, args[2], "asked").text      # the file as previewed


def test_a_refused_save_copies_nothing(ui_configs, tmp_path):
    made = Source(ui_configs, tmp_path)
    loaded = setup.load_source(ui_configs.configs_dir, ui_configs.configs_dir / "default.yaml")
    got: list = []
    with pytest.raises(setup.Refused, match="below the target"):
        setup.save(ui_configs.configs_dir, loaded, {"max_tokens": 1}, "new-exp", False, made.root, on_copy=got.append,
                   prompts_root=made.prompts_root)
    assert got == [] and not made.root.exists()


def test_the_copy_logic_loads_no_heavy_module(ui_configs, tmp_path):
    """The UI process copies and previews: no torch (a CUDA context takes GPU memory), no weaviate, no ragas."""
    Source(ui_configs, tmp_path)
    code = ("import sys\nfrom pathlib import Path\n"
            "from chunkeval.ui import reuse, setup\n"
            "configs, root = Path(sys.argv[1]), Path(sys.argv[2])\n"
            "source = setup.load_source(configs, configs / 'default.yaml')\n"
            "planned = setup.plan(source, {}, 'new-exp', True)\n"
            "reuse.preview(source.cfg, planned.cfg)\n"
            "got = []\n"
            "setup.save(configs, source, {}, 'new-exp', True, root, on_copy=got.append, "
            "prompts_root=root.parent / 'prompts_root')\n"
            "assert got[0].collections[0].kept and len(got[0].also) == 2, got\n"
            "heavy = [m for m in ('streamlit', 'torch', 'weaviate', 'ragas', 'matplotlib', 'scipy') "
            "if m in sys.modules]\n"
            "assert not heavy, heavy\n")
    subprocess.run([sys.executable, "-c", code, str(ui_configs.configs_dir), str(tmp_path / "data_root")], check=True,
                   cwd=REPO_ROOT)


# --------------------------------------------------------------------------------------
# The subject (ui/subject.py, tests/test_ui_subject.py)
# --------------------------------------------------------------------------------------

HOSPITAL = {"subject_collection": "contracts and policies of a hospital",
            "subject_asker": "a hospital administrator",
            "subject_details": "a department, a supplier, a contract, a year"}
PROMPT_KEYS = ("qa_generation", "qa_critic", "rag_answer")


def hand_written_prompts(configs) -> None:
    """default.yaml with prompts that no template made, so no subject is known."""
    folder = configs.tmp_path / "hand"
    folder.mkdir()
    for key in PROMPT_KEYS:
        (folder / f"{key}.md").write_bytes((REPO_ROOT / "prompts" / f"{key}.md").read_bytes() + b"\nMine.\n")
    rewrite(configs.configs_dir / "default.yaml",
            lambda raw: raw["prompts"].update({key: str(folder / f"{key}.md") for key in PROMPT_KEYS}))


def files_pass_the_stages_loaders(cfg) -> None:
    generation.load_prompt(cfg.prompts.qa_generation)
    filtering.load_critic_prompt(cfg.prompts.qa_critic)
    answering.load_prompt(cfg.prompts.rag_answer)


def test_the_form_starts_with_the_sources_subject(configs):
    assert {f: setup.defaults(source(configs))[f] for f in subject.FIELDS} == subject.SHIPPED
    save(configs, HOSPITAL, "hospital")
    own = source(configs, "hospital")
    assert {f: setup.defaults(own)[f] for f in subject.FIELDS} == HOSPITAL and not own.subject.edited
    hand_written_prompts(configs)
    assert [setup.defaults(source(configs))[f] for f in subject.FIELDS] == ["", "", ""]


@pytest.mark.parametrize("kind", ["shipped", "its own", "none known"])
def test_an_unchanged_subject_keeps_the_sources_prompts_and_query_prompts(configs, kind):
    base = "default"
    if kind == "its own":
        save(configs, HOSPITAL, "hospital")
        base = "hospital"
    elif kind == "none known":
        hand_written_prompts(configs)
    src = source(configs, base)
    made_before = sorted(p.name for p in prompts_root(configs).glob("*"))
    # an added space or full stop isn't a change, and neither is what is no value at all
    spaced = {f: f"  {value} . " if value else " . " for f, value in setup.defaults(src).items() if f in subject.FIELDS}
    for n, values in enumerate(({}, spaced)):
        planned = setup.plan(src, values, "new-exp", prompts_root=prompts_root(configs))
        assert planned.problems == [] and planned.prompts is None and planned.changes == []
        cfg = config.load_config(save(configs, values, f"same-{n}", base=base))
        assert cfg.prompts == src.cfg.prompts and cfg.embedding.models == src.cfg.embedding.models
    assert sorted(p.name for p in prompts_root(configs).glob("*")) == made_before


@pytest.mark.parametrize("field", subject.FIELDS)
def test_one_changed_field_gives_prompts_and_a_data_folder_of_its_own(configs, field):
    values = {field: HOSPITAL[field] + "."}
    src = source(configs)
    planned = setup.plan(src, values, "new-exp", prompts_root=prompts_root(configs))
    assert planned.problems == [] and planned.own_data and not prompts_root(configs).exists()     # plan writes nothing
    assert list(planned.prompts) == list(PROMPT_KEYS)
    assert setup.setting_names(planned.builds) == ["Subject"]
    assert {"prompts.qa_generation", "prompts.qa_critic"} <= set(planned.builds)

    path = save(configs, values)
    assert path.read_text(encoding="utf-8") == planned.text
    folder = prompts_root(configs) / "new-exp"
    assert sorted(p.name for p in folder.iterdir()) == sorted(f"{key}.md" for key in PROMPT_KEYS)
    cfg = config.load_config(path)
    for key in PROMPT_KEYS:
        assert getattr(cfg.prompts, key) == folder / f"{key}.md"
        assert (folder / f"{key}.md").read_bytes() == planned.prompts[key].encode("utf-8")
        assert f"- {subject.MARKERS[field]}: {HOSPITAL[field]}\n" in planned.prompts[key]
    files_pass_the_stages_loaders(cfg)
    assert cfg.paths.data_dir == REPO_ROOT / "data" / "new-exp"
    assert set(saved(path)["prompts"]) == set(PROMPT_KEYS)
    assert config.load_config(configs.configs_dir / "default.yaml").prompts == src.cfg.prompts

    # The embedder's instruction names only the collection, so only that field replaces it.
    collection = field == "subject_collection"
    assert ("embedding.models.qwen3_06b.query_prompt" in planned.builds) is collection
    assert cfg.embedding.models["qwen3_06b"].query_prompt == (
        subject.query_prompt(HOSPITAL[field]) if collection else src.cfg.embedding.models["qwen3_06b"].query_prompt)
    assert cfg.embedding.models["bge_m3"].query_prompt == ""


def test_without_a_known_subject_a_filled_in_collection_is_a_changed_one(configs):
    hand_written_prompts(configs)
    values = subject.SHIPPED                            # the shipped wording too: nothing says the source has it
    cfg = config.load_config(save(configs, values))
    assert cfg.embedding.models["qwen3_06b"].query_prompt == subject.query_prompt(values["subject_collection"])


def test_the_same_subject_gives_the_same_files_under_any_name(configs):
    save(configs, HOSPITAL, "one")
    save(configs, HOSPITAL, "two")
    for key in PROMPT_KEYS:
        assert (prompts_root(configs) / "one" / f"{key}.md").read_bytes() == (
            prompts_root(configs) / "two" / f"{key}.md").read_bytes()


def test_a_query_prompt_of_another_format_stays(configs):
    rewrite(configs.configs_dir / "default.yaml",
            lambda raw: raw["embedding"]["models"]["qwen3_06b"].update(query_prompt="Find the passages: "))
    cfg = config.load_config(save(configs, HOSPITAL))
    assert cfg.embedding.models["qwen3_06b"].query_prompt == "Find the passages: "


def test_without_a_name_the_new_prompts_are_shown_under_a_placeholder(configs):
    src = source(configs)
    planned = setup.plan(src, HOSPITAL)                    # the repo's prompts/: nothing is written by a plan
    assert "  qa_generation: prompts/<name>/qa_generation.md\n" in planned.text
    assert ("prompts.qa_critic", '"prompts/qa_critic.md"', '"prompts/<name>/qa_critic.md"') in planned.changes
    assert planned.own_data and "data_dir: data/<name>\n" in planned.text
    named = setup.plan(src, HOSPITAL, "hospital")
    assert "  rag_answer: prompts/hospital/rag_answer.md\n" in named.text


def test_the_settings_of_the_subject_have_one_name():
    keys = ["prompts.qa_critic", "prompts.qa_generation", "prompts.rag_answer",
            "embedding.models.qwen3_06b.query_prompt"]
    assert setup.setting_names(keys) == ["Subject"]
    assert setup.setting_names(["embedding.models.qwen3_06b.revision", *keys]) == ["Embedders", "Subject"]


@pytest.mark.parametrize("values, message", [
    ({"subject_collection": ""}, r"Subject: say what the collection is\."),
    ({"subject_asker": " . ; "}, r"Subject: say who asks the questions\."),
    ({"subject_details": "\n"}, r"Subject: say what makes a question specific\."),
    ({"subject_collection": "x" * 301}, 'Subject: "What the collection is" takes at most 300 characters'),
    ({**HOSPITAL, "subject_details": "y " * 200}, 'Subject: "What makes a question specific" takes at most 300'),
])
def test_an_empty_or_too_long_field_of_a_changed_subject_is_refused(configs, values, message):
    refused(configs, values, message)
    assert not prompts_root(configs).exists()


def test_a_field_of_300_characters_is_accepted(configs):
    assert save(configs, {"subject_asker": "x" * 300 + " ."}).exists()


def test_without_a_known_subject_all_three_are_needed(configs):
    hand_written_prompts(configs)
    refused(configs, {"subject_collection": "contracts"}, "say who asks the questions.*say what makes")
    assert not prompts_root(configs).exists()
    cfg = config.load_config(save(configs, HOSPITAL))
    assert cfg.prompts.qa_critic == prompts_root(configs) / "new-exp" / "qa_critic.md"


@pytest.mark.parametrize("taken", ["folder", "file", "templates"])
def test_a_name_whose_prompt_folder_exists_is_refused(configs, taken):
    name = "templates" if taken == "templates" else "taken"
    there = prompts_root(configs) / name
    there.parent.mkdir()
    if taken == "file":
        there.write_text("mine", encoding="utf-8")
    else:
        there.mkdir()
        (there / "qa_critic.md").write_text("mine", encoding="utf-8")
    before = sorted(prompts_root(configs).rglob("*"))
    refused(configs, HOSPITAL, f"Name: .*{name} exists already, and the new experiment's prompts", name=name)
    assert sorted(prompts_root(configs).rglob("*")) == before
    args = (configs.configs_dir, source(configs), name, False, configs.tmp_path / "data_root")
    assert setup.name_problem(*args, prompts_root=prompts_root(configs), new_prompts=True)
    # only when new prompts are to be written
    assert setup.name_problem(*args, prompts_root=prompts_root(configs)) is None
    assert save(configs, {"top_k": 7}, name).exists()
    assert sorted(prompts_root(configs).rglob("*")) == before


@pytest.mark.parametrize("name", ["templates", "qa_generation.md"])
def test_in_the_repo_the_templates_and_the_shipped_files_take_their_names(configs, name):
    args = (configs.configs_dir, source(configs), name, False, configs.tmp_path / "data_root")
    assert setup.name_problem(*args, new_prompts=True) == (
        f"Name: prompts/{name} exists already, and the new experiment's prompts would go there")


def test_a_prompt_folder_that_appears_after_the_checks_is_not_written_into(configs, monkeypatch):
    there = prompts_root(configs) / "new-exp"
    there.mkdir(parents=True)
    monkeypatch.setattr(setup, "name_problem", lambda *args, **kwargs: None)
    refused(configs, HOSPITAL, "new-exp exists already")
    assert there.is_dir() and list(there.iterdir()) == []


def disk_full(error):
    def fail(*args, **kwargs):
        raise error
    return fail


def second_prompt_file(monkeypatch):
    real, written = Path.write_bytes, []

    def write_bytes(path, data):
        if path.suffix == ".md":
            written.append(path)
            if len(written) == 2:
                raise OSError("No space left")
        return real(path, data)

    monkeypatch.setattr(Path, "write_bytes", write_bytes)


@pytest.mark.parametrize("break_it, error, message", [
    (second_prompt_file, runner.ExperimentError, "nothing was saved: No space left"),
    (lambda m: m.setattr(runner, "write_experiment", disk_full(runner.ExperimentError("the config failed"))),
     runner.ExperimentError, "the config failed"),
    (lambda m: m.setattr(runner, "write_experiment", disk_full(ValueError("odd"))), ValueError, "odd"),
    (lambda m: m.setattr(runner, "write_experiment", disk_full(KeyboardInterrupt())), KeyboardInterrupt, None),
    (lambda m: m.setattr(reuse, "_copy_valid", disk_full(OSError("No space left"))), runner.ExperimentError,
     "nothing was saved.*No space left"),
    (lambda m: m.setattr(reuse, "_copy_valid", disk_full(RuntimeError("odd"))), RuntimeError, "odd"),
], ids=["a prompt file", "the config", "the config, another error", "Ctrl+C", "a copy", "a copy, another error"])
def test_a_save_that_fails_leaves_no_prompt_folder(ui_configs, tmp_path, monkeypatch, break_it, error, message):
    made = Source(ui_configs, tmp_path)
    other = made.prompts_root / "other"
    other.mkdir(parents=True)
    (other / "qa_critic.md").write_text("another experiment's", encoding="utf-8")
    loaded = setup.load_source(ui_configs.configs_dir, ui_configs.configs_dir / "default.yaml")
    before = made.configs_now()
    break_it(monkeypatch)
    with pytest.raises(error, match=message):
        setup.save(ui_configs.configs_dir, loaded, HOSPITAL, "new-exp", False, made.root, on_copy=lambda copied: None,
                   prompts_root=made.prompts_root)
    assert made.configs_now() == before and not (made.root / "new-exp").exists()
    assert [p.name for p in made.prompts_root.iterdir()] == ["other"]
    assert (other / "qa_critic.md").read_text(encoding="utf-8") == "another experiment's"


def test_the_prompts_are_there_when_the_questions_are_compared(ui_configs, tmp_path):
    """The copy reads the new experiment's prompts, so it says what differs and not that it can't be checked."""
    made = Source(ui_configs, tmp_path)
    _, copied = made.save(HOSPITAL)
    assert [c.documents for c in copied.collections] == [2, 2] and [c.generated for c in copied.collections] == [0, 0]
    assert copied.left_out == tuple(f"{c}: its generated questions aren't copied: made with other settings: the "
                                    "generation prompt." for c in ("papers", "reports"))


def test_from_an_experiment_with_a_subject_the_files_are_kept_and_the_questions_copied(ui_configs, tmp_path):
    made = Source(ui_configs, tmp_path)
    own = tmp_path / "made_earlier"
    own.mkdir()
    for key, text in subject.prompt_files(HOSPITAL).items():
        (own / f"{key}.md").write_text(text, encoding="utf-8")
    made.edit(lambda raw: raw["prompts"].update({key: str(own / f"{key}.md") for key in PROMPT_KEYS}))
    shutil.rmtree(made.data)
    made.build()                                            # its questions were made with these prompts
    loaded = setup.load_source(ui_configs.configs_dir, ui_configs.configs_dir / "default.yaml")
    assert loaded.subject == subject.Found(HOSPITAL)
    path, copied = made.save({"target_tokens": 300})
    assert [(c.documents, c.generated, c.kept) for c in copied.collections] == [(2, 4, 2), (2, 4, 2)]
    assert config.load_config(path).prompts == loaded.cfg.prompts and not made.prompts_root.exists()


def test_a_broken_template_is_a_problem_only_of_a_changed_subject(configs, monkeypatch):
    folder = configs.tmp_path / "templates"
    shutil.copytree(REPO_ROOT / "prompts" / "templates", folder)
    (folder / "qa_critic.md").unlink()
    monkeypatch.setattr(subject, "TEMPLATES_DIR", folder)
    planned = setup.plan(source(configs), HOSPITAL, "new-exp", prompts_root=prompts_root(configs))
    assert planned.prompts is None
    (problem,) = planned.problems
    assert problem == f"Subject: {folder / 'qa_critic.md'} can't be read (FileNotFoundError)."
    refused(configs, HOSPITAL, "qa_critic.md can't be read")
    assert not prompts_root(configs).exists()
    assert save(configs, {"top_k": 7}).exists()


def test_the_digest_follows_the_subject_of_the_prompt_files(configs):
    save(configs, HOSPITAL, "hospital")
    first = source(configs, "hospital").digest
    for key in PROMPT_KEYS:
        path = prompts_root(configs) / "hospital" / f"{key}.md"
        path.write_text(path.read_text(encoding="utf-8").replace("- asker: a hospital administrator",
                                                                 "- asker: a nurse"), encoding="utf-8")
    assert source(configs, "hospital").digest != first
