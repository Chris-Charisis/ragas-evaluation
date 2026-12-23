"""ui/setup_page.py — the Setup screen, with Streamlit's AppTest: every field with the source's value, the review and
the file preview, the data folder and its checkbox, saving and what the form does afterwards, when the form starts
fresh and when it keeps its values, and what it says when nothing can be saved.

Offline, under tmp_path (`ui_configs`: the configs folder, runs and data are temp dirs; the finished study's data folder
is one too). The launcher fails the test: the screen starts nothing.
"""
import contextlib
import re
import shutil
import threading
import types
from pathlib import Path

import pytest
import streamlit
import yaml
from streamlit.runtime.scriptrunner import RerunData, get_script_run_ctx
from streamlit.testing.v1 import AppTest

from chunkeval.core.lock import stage_lock
from chunkeval.core.schema import REPO_ROOT
from chunkeval.ui import reuse, run_page, runner, saving, selector, setup, setup_page, subject, system_panel
from test_ui_reuse import Source, heavy, opened_files
from test_ui_system import make_world, net, procs, world  # noqa: F401  (fixtures: the system check's outside world)


pytestmark = pytest.mark.usefixtures("repo_prompts_untouched")


def page_script(services):
    from chunkeval.ui import setup_page
    setup_page.render(services)


def never_launch(*args, **kwargs):
    raise AssertionError("the Setup screen started a stage")


@pytest.fixture(autouse=True)
def study(tmp_path, monkeypatch) -> Path:
    folder = tmp_path / "study_data"
    monkeypatch.setattr(runner, "STUDY_DATA_DIR", folder)
    return folder


@pytest.fixture
def services(ui_configs, tmp_path):
    ui_configs.write()
    return runner.Services(runner.Registry(), configs_dir=ui_configs.configs_dir, prefix=["py", "-m", "chunkeval.cli"],
                           status_fetcher=lambda path: runner.StatusResult(None, "no status here"),
                           launcher=never_launch, data_root=tmp_path / "data_root",
                           prompts_root=tmp_path / "prompts_root")


def open_page(services):
    at = AppTest.from_function(page_script, args=(services,), default_timeout=30).run()
    assert not at.exception, at.exception
    return at


def key(at, name: str) -> str:
    """A widget's key on the form that is drawn now."""
    (prefix,) = {t.key[:-len("name")] for t in at.text_input if t.key.startswith("setup:") and t.key.endswith(":name")}
    return prefix + name


def rewrite(path: Path, change) -> None:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    change(raw)
    path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")


def configs_now(services) -> dict:
    return {p.name: p.read_bytes() for p in services.configs_dir.iterdir()}


def errors(at) -> list[str]:
    return [e.value for e in at.error]


def texts(at) -> str:
    parts = [e.value for kind in (at.text, at.markdown, at.caption, at.info, at.success, at.error) for e in kind]
    return "\n".join(str(p) for p in parts)


def changes(at) -> list[str]:
    """The review's entries: "setting\\n    now: …\\n    new: …"."""
    return [t.value for t in at.text if re.match(r"[\w.\-]+\n    now: ", t.value)]


def preview(at) -> str:
    (code,) = [c.value for c in at.code if c.value.startswith("# Made by")]
    return code


def data_note(at) -> str:
    (note,) = [i.value for i in at.info if "data folder" in i.value]
    return note


def save_button(at):
    return at.button(key=key(at, "save"))


def set_name(at, name: str):
    at.text_input(key=key(at, "name")).set_value(name)
    return at.run()


# --------------------------------------------------------------------------------------
# The fields
# --------------------------------------------------------------------------------------

def distinctive(raw):
    """Every field with a value of its own, so a widget that showed default.yaml's or a fixed one would be seen."""
    raw["chunking"].update(methods=["recursive", "sentence"], overlap=[True], target_tokens=300, max_tokens=600,
                           overlap_ratio=0.2, min_section_tokens=33)
    raw["analysis"]["baseline"] = "recursive_overlap"
    raw["embedding"].update(primary="qwen3_06b", secondary=["bge_m3"])
    raw["llm"].update(
        qa_generator={"provider": "ollama", "model": "gen:1b", "temperature": 0.3, "max_tokens": 111,
                      "reasoning_effort": "low"},
        qa_critic={"provider": "ollama", "model": "critic:1b", "temperature": 0.4},
        rag_generator={"provider": "ollama", "model": "rag:1b", "temperature": 0.5, "max_tokens": 222,
                       "reasoning_effort": "high"},
        judge={"provider": "openai", "model": "judge-x", "temperature": 0.6, "reasoning_effort": "medium"})
    raw["qa"].update(docs_per_corpus=11, max_questions_per_doc=12, unit_min_tokens=130, unit_max_tokens=430,
                     two_span_ratio=0.35, question_types=["numeric", "reasoning"], critic_min_score=3,
                     dedup_cosine_threshold=0.83)
    raw["retrieval"].update(mode="hybrid", hybrid_alpha=0.65, top_k=6, k_max=30, k_values=[2, 8], budget_tokens=999)
    raw["ragas"].update(sample_per_corpus=44, max_cost_usd=7.5, prices={"judge-x": {"input": 1.5, "output": 2.5}})


def test_every_field_shows_the_sources_value(services, ui_configs, tmp_path):
    rewrite(ui_configs.configs_dir / "default.yaml", distinctive)
    (tmp_path / "papers").mkdir()
    for name in ("a.pdf", "b.pdf"):
        (tmp_path / "papers" / name).write_bytes(b"%PDF")
    rewrite(ui_configs.configs_dir / "default.yaml",
            lambda raw: raw["paths"]["corpora"].update(papers=str(tmp_path / "papers"),
                                                       reports=str(tmp_path / "gone")))
    at = open_page(services)

    def value(widget, name):
        return widget(key=key(at, name)).value

    assert [c.value for c in at.checkbox if c.key.endswith((":corpus:papers", ":corpus:reports"))] == [True, True]
    assert f"{tmp_path / 'papers'}: 2 PDFs" in [t.value for t in at.text]
    assert f"{tmp_path / 'gone'}: there is no such folder on this computer" in [t.value for t in at.text]
    assert value(at.text_input, "add_name") == "" and value(at.text_input, "add_folder") == ""
    assert value(at.selectbox, "add_rule") == ""
    assert value(at.pills, "methods") == ["recursive", "sentence"] and value(at.pills, "overlap") == [True]
    assert value(at.pills, "question_types") == ["numeric", "reasoning"]
    assert value(at.selectbox, "baseline") == "recursive_overlap"
    assert value(at.selectbox, "primary") == "qwen3_06b" and value(at.multiselect, "secondary") == ["bge_m3"]
    assert value(at.multiselect, "k_values") == [2, 8]
    selects = {"qa_generator_model": "gen:1b", "qa_critic_model": "critic:1b", "rag_generator_model": "rag:1b",
               "judge_provider": "openai", "judge_model:openai": "judge-x", "qa_generator_effort": "low",
               "qa_critic_effort": setup.NOT_SENT, "rag_generator_effort": "high", "judge_effort": "medium",
               "mode": "hybrid"}
    assert {name: value(at.selectbox, name) for name in selects} == selects
    numbers = {"target_tokens": 300, "max_tokens": 600, "overlap_ratio": 0.2, "min_section_tokens": 33,
               "qa_generator_temperature": 0.3, "qa_generator_max_tokens": 111, "qa_critic_temperature": 0.4,
               "qa_critic_max_tokens": None, "rag_generator_temperature": 0.5, "rag_generator_max_tokens": 222,
               "judge_temperature": 0.6, "docs_per_corpus": 11, "max_questions_per_doc": 12, "unit_min_tokens": 130,
               "unit_max_tokens": 430, "two_span_ratio": 0.35, "critic_min_score": 3, "dedup_cosine_threshold": 0.83,
               "hybrid_alpha": 0.65, "top_k": 6, "k_max": 30, "budget_tokens": 999, "sample_per_corpus": 44,
               "max_cost_usd": 7.5, "price_input:judge-x": 1.5, "price_output:judge-x": 2.5}
    assert {name: value(at.number_input, name) for name in numbers} == numbers
    assert len(at.number_input) == len(numbers)                                   # no field is missing above
    assert changes(at) == [] and errors(at) == []


def test_the_names_of_the_choices_are_the_reports(services):
    at = open_page(services)
    assert at.pills(key=key(at, "methods")).options == ["Fixed-size", "Sentence", "Section"]
    assert at.pills(key=key(at, "overlap")).options == ["Without overlap", "With overlap"]
    assert at.selectbox(key=key(at, "baseline")).options == [
        "Fixed-size, no overlap", "Fixed-size, overlap", "Sentence, no overlap", "Sentence, overlap",
        "Section, no overlap", "Section, overlap"]
    assert at.selectbox(key=key(at, "primary")).options == ["bge_m3 (BAAI/bge-m3)",
                                                            "qwen3_06b (Qwen/Qwen3-Embedding-0.6B)"]
    assert at.multiselect(key=key(at, "secondary")).options == ["qwen3_06b (Qwen/Qwen3-Embedding-0.6B)"]


def test_no_config_key_is_in_the_pages_own_text(services):
    """The review and the preview show the keys and values of the config; nothing else on the page does."""
    at = open_page(services)
    at.pills(key=key(at, "methods")).set_value([])
    at.run()
    at.pills(key=key(at, "methods")).set_value(["character"])
    at.pills(key=key(at, "overlap")).set_value([False])
    at.number_input(key=key(at, "target_tokens")).set_value(300)
    at.run()
    save_button(at).click().run()
    assert any("character" in c for c in changes(at)) and "character" in preview(at)        # the two exceptions
    own = [e.value for kind in (at.markdown, at.caption, at.info, at.error, at.subheader, at.title) for e in kind]
    own += [t.value for t in at.text if t.value not in changes(at)]
    for kind in (at.selectbox, at.multiselect, at.number_input, at.text_input, at.checkbox, at.button, at.pills):
        for widget in kind:
            if widget.key == "experiment":
                continue
            own += [widget.label, getattr(widget, "help", "") or ""]
            own += list(getattr(widget, "options", []))
    found = [text for text in own if re.search("character|recursive", str(text), re.IGNORECASE)]
    assert found == [] and len(own) > 100


def test_the_alpha_can_be_edited_only_for_hybrid_and_counts_only_then(services):
    at = open_page(services)
    assert at.number_input(key=key(at, "hybrid_alpha")).disabled
    at.selectbox(key=key(at, "mode")).set_value("hybrid")
    at.run()
    assert not at.number_input(key=key(at, "hybrid_alpha")).disabled
    at.number_input(key=key(at, "hybrid_alpha")).set_value(0.9)
    at.run()
    assert [c.split("\n")[0] for c in changes(at)] == ["retrieval.hybrid_alpha", "retrieval.mode"]
    at.selectbox(key=key(at, "mode")).set_value("dense")
    at.run()
    assert changes(at) == []                                 # the value can't be edited, so it isn't a change


def test_the_baseline_follows_the_methods(services):
    at = open_page(services)
    box = lambda: at.selectbox(key=key(at, "baseline"))
    at.pills(key=key(at, "methods")).set_value(["sentence", "recursive"])
    at.run()
    assert box().value == "sentence_no_overlap"                  # the source's is gone: the first option
    assert box().options == ["Sentence, no overlap", "Sentence, overlap", "Section, no overlap", "Section, overlap"]
    box().set_value("recursive_overlap")
    at.run()
    at.pills(key=key(at, "methods")).set_value(["character", "recursive"])
    at.run()
    assert box().value == "recursive_overlap"                    # kept while it is an option
    at.pills(key=key(at, "methods")).set_value(["character", "sentence"])
    at.run()
    assert box().value == "character_no_overlap"                 # the source's, an option again
    at.pills(key=key(at, "methods")).set_value([])
    at.run()
    assert not [b for b in at.selectbox if b.key.endswith(":baseline")]
    assert any("Chunking methods: choose at least one." in e for e in errors(at))


def test_the_primary_embedder_is_not_offered_to_compare_with(services):
    at = open_page(services)
    at.selectbox(key=key(at, "primary")).set_value("qwen3_06b")
    at.run()
    assert at.multiselect(key=key(at, "secondary")).value == []
    assert at.multiselect(key=key(at, "secondary")).options == ["bge_m3 (BAAI/bge-m3)"]
    at.multiselect(key=key(at, "secondary")).set_value(["bge_m3"])
    at.run()
    assert errors(at) == [] and any(c.startswith("embedding.primary\n") for c in changes(at))


def test_emptied_fields_and_typed_names_reach_the_review(services):
    at = open_page(services)
    at.number_input(key=key(at, "qa_generator_max_tokens")).set_value(None)
    at.selectbox(key=key(at, "qa_critic_effort")).set_value(setup.NOT_SENT)
    model = at.selectbox(key=key(at, "rag_generator_model"))
    model.options.append("typed:7b")                    # what typing a new name does in the browser
    model.set_value("typed:7b")
    at.multiselect(key=key(at, "k_values")).set_value([1, 3, 5, 10, "7"])
    at.run()
    assert not at.exception, at.exception
    assert changes(at) == ['llm.qa_critic.reasoning_effort\n    now: "low"\n    new: (not set)',
                           'llm.qa_generator.max_tokens\n    now: 512\n    new: (not set)',
                           'llm.rag_generator.model\n    now: "qwen3.5:9b-q8_0"\n    new: "typed:7b"',
                           "paths.data_dir\n    now: " + changes(at)[3].split("now: ")[1],
                           "retrieval.k_values\n    now: [1, 3, 5, 10]\n    new: [1, 3, 5, 7, 10]"]
    at.run()                                                                        # they stay
    assert at.selectbox(key=key(at, "rag_generator_model")).value == "typed:7b"
    assert at.number_input(key=key(at, "qa_generator_max_tokens")).value is None


def test_the_judge_on_another_provider_has_its_own_model_and_no_price(services):
    at = open_page(services)
    at.selectbox(key=key(at, "judge_provider")).set_value("ollama")
    at.run()
    box = at.selectbox(key=key(at, "judge_model:ollama"))
    assert box.value is None and "gpt-oss:20b" in box.options and "gpt-6-luna" not in box.options
    assert not [n for n in at.number_input if ":price_" in n.key]
    assert "Judge: choose or type a model." in errors(at)
    box.set_value("gpt-oss:20b")
    at.run()
    assert errors(at) == [] and [c.split("\n")[0] for c in changes(at)] == ["llm.judge.model", "llm.judge.provider"]
    at.selectbox(key=key(at, "judge_provider")).set_value("openai")
    at.run()
    assert at.selectbox(key=key(at, "judge_model:openai")).value == "gpt-6-luna" and changes(at) == []


def test_an_openai_judge_without_a_price_asks_for_one(services, ui_configs):
    at = open_page(services)
    box = at.selectbox(key=key(at, "judge_model:openai"))
    box.options.append("gpt-9")
    box.set_value("gpt-9")
    at.run()
    assert at.number_input(key=key(at, "price_input:gpt-9")).value is None
    assert any("give the price of gpt-9" in e for e in errors(at))
    at.number_input(key=key(at, "price_input:gpt-9")).set_value(1.0)
    at.number_input(key=key(at, "price_output:gpt-9")).set_value(4.0)
    at.run()
    assert errors(at) == []
    set_name(at, "judged")
    save_button(at).click().run()
    assert yaml.safe_load((ui_configs.configs_dir / "judged.yaml").read_text(encoding="utf-8"))["ragas"] == {
        "prices": {"gpt-9": {"input": 1.0, "output": 4.0}}}


def test_a_source_with_a_paid_local_role_says_so_and_saves_nothing(services, ui_configs):
    rewrite(ui_configs.configs_dir / "default.yaml", lambda raw: raw["llm"]["qa_critic"].update(provider="openai"))
    before = configs_now(services)
    at = open_page(services)
    assert any("runs it on openai" in e and "Only the judge may be paid" in e for e in errors(at))
    set_name(at, "new-exp")
    save_button(at).click().run()
    assert configs_now(services) == before and any(e.startswith("Critic: ") for e in errors(at))


# --------------------------------------------------------------------------------------
# The review, the data folder and saving
# --------------------------------------------------------------------------------------

def test_a_change_appears_in_the_review_and_the_saved_file_has_only_it(services, ui_configs):
    at = open_page(services)
    assert "Nothing differs from `default.yaml` but the name." in [m.value for m in at.markdown]
    at.number_input(key=key(at, "top_k")).set_value(7)
    at.run()
    assert changes(at) == ["retrieval.top_k\n    now: 5\n    new: 7"]
    assert not any("Nothing differs" in m.value for m in at.markdown)
    set_name(at, "more-context")
    shown = preview(at)
    assert not (ui_configs.configs_dir / "more-context.yaml").exists()          # nothing before the click
    save_button(at).click().run()
    assert not at.exception, at.exception
    made = ui_configs.configs_dir / "more-context.yaml"
    assert made.read_text(encoding="utf-8").rstrip("\n") == shown.rstrip("\n")   # st.code drops the last newline
    assert yaml.safe_load(shown) == {"extends": "default.yaml", "run_id": "more-context", "retrieval": {"top_k": 7}}


def test_after_a_save_the_new_experiment_is_selected_and_the_form_is_fresh(services):
    at = open_page(services)
    at.number_input(key=key(at, "top_k")).set_value(7)
    at.run()
    set_name(at, "more-context")
    old_prefix = key(at, "")
    save_button(at).click().run()
    assert at.selectbox(key="experiment").value == "more-context.yaml"
    assert at.query_params["config"] == "more-context.yaml"
    (success,) = at.success
    assert success.value.startswith("Wrote `") and "more-context.yaml`. The Run screen starts its stages." in success.value
    assert old_prefix.endswith(":0:") and key(at, "").endswith(":1:")       # the count of saves is in the keys
    assert at.text_input(key=key(at, "name")).value == "" and at.number_input(key=key(at, "top_k")).value == 7
    assert changes(at) == [] and errors(at) == []
    # Back on the source, nothing of the old form is left, and no message.
    at.selectbox(key="experiment").set_value("default.yaml")
    at.run()
    assert at.number_input(key=key(at, "top_k")).value == 5 and at.text_input(key=key(at, "name")).value == ""
    assert not at.success


def test_switching_the_experiment_changes_the_values_and_coming_back_is_fresh(services, ui_configs):
    ui_configs.write("other", run_id="exp-b")
    rewrite(ui_configs.configs_dir / "other.yaml", lambda raw: raw["retrieval"].update(top_k=9))
    at = open_page(services)
    at.number_input(key=key(at, "budget_tokens")).set_value(5)
    at.run()
    at.selectbox(key="experiment").set_value("other.yaml")
    at.run()
    assert at.number_input(key=key(at, "top_k")).value == 9
    assert at.number_input(key=key(at, "budget_tokens")).value == 1300
    at.selectbox(key="experiment").set_value("default.yaml")
    at.run()
    assert at.number_input(key=key(at, "top_k")).value == 5
    assert at.number_input(key=key(at, "budget_tokens")).value == 1300 and changes(at) == []


def test_a_source_that_changes_on_disk_starts_the_form_again(services, ui_configs):
    at = open_page(services)
    at.number_input(key=key(at, "budget_tokens")).set_value(5)
    at.run()
    assert not at.info or not any("changed on disk" in i.value for i in at.info)
    rewrite(ui_configs.configs_dir / "default.yaml", lambda raw: raw["retrieval"].update(top_k=9))
    at.run()
    assert at.number_input(key=key(at, "top_k")).value == 9
    assert at.number_input(key=key(at, "budget_tokens")).value == 1300
    assert any("default.yaml changed on disk" in i.value for i in at.info)


def test_the_data_folder_note_names_what_makes_an_own_folder_necessary(services):
    at = open_page(services)
    assert "It keeps the data folder of `default.yaml`" in data_note(at)
    assert "doesn't exist on this computer" in data_note(at)
    assert [c.label for c in at.checkbox if c.key.endswith(":own_data")] == ["A data folder of its own"]
    assert not at.checkbox(key=key(at, "own_data")).value
    at.number_input(key=key(at, "target_tokens")).set_value(300)
    at.number_input(key=key(at, "critic_min_score")).set_value(3)
    at.run()
    note = data_note(at)
    assert "a data folder of its own, `data/<name>`" in note
    assert "these settings decide what is in the data folder: Target tokens; Critic's minimum score." in note
    assert run_page.NEW_DATA_NOTE not in note                                   # the copy is ticked
    at.checkbox(key=key(at, "copy")).uncheck()
    at.run()
    assert run_page.NEW_DATA_NOTE in data_note(at)
    assert not [c for c in at.checkbox if c.key.endswith(":own_data")]           # no choice to make
    set_name(at, "size-300")
    assert "`data/size-300`" in data_note(at) and "data_dir: data/size-300\n" in preview(at)


def test_a_data_folder_that_exists_is_not_called_missing(services, ui_configs):
    (ui_configs.tmp_path / "data" / "default").mkdir(parents=True)
    assert "doesn't exist" not in data_note(open_page(services))


def test_the_checkbox_asks_for_a_data_folder_of_its_own(services, ui_configs):
    at = open_page(services)
    at.checkbox(key=key(at, "own_data")).check()
    at.run()
    assert "a data folder of its own, `data/<name>`" in data_note(at) and run_page.NEW_DATA_NOTE not in data_note(at)
    at.checkbox(key=key(at, "copy")).uncheck()
    at.run()
    assert run_page.NEW_DATA_NOTE in data_note(at)
    set_name(at, "apart")
    save_button(at).click().run()
    assert yaml.safe_load((ui_configs.configs_dir / "apart.yaml").read_text(encoding="utf-8"))["paths"] == {
        "data_dir": "data/apart"}


def test_the_finished_studys_data_folder_is_said_to_lock_stages(services, ui_configs, study):
    rewrite(ui_configs.configs_dir / "default.yaml",
            lambda raw: (raw.update(run_id=runner.READ_ONLY_RUNS[0]), raw["paths"].update(data_dir=str(study))))
    at = open_page(services)                                        # the finished study's config, as a start
    assert ("On the Run screen parse, chunk, embed, index, gen-qa, filter-qa will be locked for it: the data folder "
            "is the finished study's (`data/`).") in data_note(at)
    at.number_input(key=key(at, "target_tokens")).set_value(300)
    at.run()
    assert "locked" not in data_note(at)


@pytest.mark.parametrize("name, message", [("", "give the new experiment a name"), ("default", "exists already"),
                                           ("1x", "isn't allowed")])
def test_a_click_with_a_problem_saves_nothing_and_says_why(services, name, message):
    before = configs_now(services)
    at = open_page(services)
    assert errors(at) == [] and not save_button(at).disabled            # nothing to say before a click or a name
    if name:
        set_name(at, name)
        assert any(message.replace("_", r"\_") in e for e in errors(at))           # live, once a name is typed
    save_button(at).click().run()
    assert any(message in e for e in errors(at)) and configs_now(services) == before
    assert at.selectbox(key="experiment").value == "default.yaml" and not at.success


def test_an_invalid_form_saves_nothing(services):
    before = configs_now(services)
    at = open_page(services)
    at.number_input(key=key(at, "max_tokens")).set_value(100)
    at.run()
    assert any("below the target" in e for e in errors(at))                  # live
    assert "decided once the problems below are fixed" in data_note(at)
    set_name(at, "too-small")
    save_button(at).click().run()
    assert configs_now(services) == before and any("below the target" in e for e in errors(at))


def test_a_file_that_appears_before_the_click_is_not_overwritten(services, ui_configs):
    at = open_page(services)
    set_name(at, "taken")
    assert errors(at) == []
    (ui_configs.configs_dir / "taken.yaml").write_text("extends: default.yaml\nrun_id: other\n", encoding="utf-8")
    save_button(at).click().run()
    assert any("exists already" in e for e in errors(at))
    assert (ui_configs.configs_dir / "taken.yaml").read_text(encoding="utf-8").endswith("run_id: other\n")


def test_text_the_user_typed_is_not_read_as_markdown(services, tmp_path):
    at = open_page(services)
    at.text_input(key=key(at, "add_name")).set_value("theses")
    at.text_input(key=key(at, "add_folder")).set_value(str(tmp_path / "a_*b*_$c$ :red[d]"))
    at.run()
    (message,) = errors(at)
    assert r"a\_\*b\*\_\$c\$ " in message and ":red[" not in message


def test_a_collection_can_be_added_on_the_page(services, ui_configs, tmp_path):
    (tmp_path / "theses").mkdir()
    (tmp_path / "theses" / "a.pdf").write_bytes(b"%PDF")
    at = open_page(services)
    at.checkbox(key=key(at, "corpus:reports")).uncheck()
    at.text_input(key=key(at, "add_name")).set_value("theses")
    at.text_input(key=key(at, "add_folder")).set_value(str(tmp_path / "theses"))
    assert at.selectbox(key=key(at, "add_rule")).options == [
        "Everything", "As papers: from the introduction to the references",
        "As reports: without front and back matter"]
    at.selectbox(key=key(at, "add_rule")).set_value("papers")
    at.run()
    set_name(at, "theses-v1")
    save_button(at).click().run()
    assert not at.exception, at.exception
    cfg = ui_configs.load("theses-v1")
    assert list(cfg.paths.corpora) == ["papers", "theses"] and "theses" in cfg.parsing.body
    assert [c.label for c in at.checkbox if ":corpus:" in c.key] == ["papers", "theses"]


# --------------------------------------------------------------------------------------
# No form
# --------------------------------------------------------------------------------------

def test_a_config_that_fails_to_load_shows_its_error_and_nothing_else(services, ui_configs):
    (ui_configs.configs_dir / "broken.yaml").write_text("run_id: x\nnot_a_setting: 1\n", encoding="utf-8")
    at = AppTest.from_function(page_script, args=(services,), default_timeout=30)
    at.query_params["config"] = "broken.yaml"
    at.run()
    assert not at.exception
    assert any("not_a_setting" in c.value for c in at.code) and any("can't be loaded" in e for e in errors(at))
    assert not at.button and not at.number_input and not at.text_input


@pytest.mark.parametrize("break_it, message", [
    (lambda path: path.unlink(), "is missing"),
    (lambda path: path.write_text("run_id: x\nnot_a_setting: 1\n", encoding="utf-8"), "can't be loaded"),
])
def test_without_a_default_config_the_page_says_so_and_draws_no_form(services, ui_configs, break_it, message):
    ui_configs.write("other", run_id="exp-b")
    break_it(ui_configs.configs_dir / "default.yaml")
    at = AppTest.from_function(page_script, args=(services,), default_timeout=30)
    at.query_params["config"] = "other.yaml"
    at.run()
    assert not at.exception, at.exception
    assert "The form can't be drawn:" in errors(at)
    assert any("default.yaml" in c.value and message in c.value for c in at.code)
    assert not at.button and not at.number_input and not at.text_input


# --------------------------------------------------------------------------------------
# In app.py
# --------------------------------------------------------------------------------------

@pytest.fixture
def app(services, world, monkeypatch):
    monkeypatch.setattr(run_page, "default_services", lambda: services)
    monkeypatch.setattr(system_panel, "default_world", lambda: world)
    at = AppTest.from_file(str(Path(run_page.__file__).with_name("app.py")), default_timeout=30).run()
    assert not at.exception, at.exception
    return at


def go_to(at, title):
    """What a click in the navigation does (as in test_ui_results_page): the other page's run, with the query
    parameters cleared. AppTest's `switch_page` takes files only, and these pages are functions."""
    at._page_hash = next(h for h, page in at._registered_pages.items() if page["page_name"] == title)
    at.query_params = {}
    at.run()
    assert not at.exception, at.exception
    assert [t.value for t in at.title] == [title]
    return at


def test_app_py_has_setup_first_and_starts_on_run(app):
    assert [page["page_name"] for page in app._registered_pages.values()] == ["Setup", "Run", "Questions", "Results"]
    assert [page["url_pathname"] for page in app._registered_pages.values()][0] == "setup"
    assert [t.value for t in app.title] == ["Run"]


def test_a_half_filled_form_survives_a_visit_to_another_screen(app):
    go_to(app, "Setup")
    app.number_input(key=key(app, "top_k")).set_value(7)
    app.pills(key=key(app, "methods")).set_value(["sentence"])
    app.multiselect(key=key(app, "secondary")).set_value([])
    app.text_input(key=key(app, "name")).set_value("half-done")
    app.checkbox(key=key(app, "corpus:reports")).uncheck()
    app.number_input(key=key(app, "qa_critic_max_tokens")).set_value(None)
    app.run()
    before = changes(app)
    go_to(app, "Run")
    go_to(app, "Setup")
    assert app.number_input(key=key(app, "top_k")).value == 7
    assert app.pills(key=key(app, "methods")).value == ["sentence"]
    assert app.multiselect(key=key(app, "secondary")).value == []
    assert app.text_input(key=key(app, "name")).value == "half-done"
    assert app.checkbox(key=key(app, "corpus:reports")).value is False
    assert app.number_input(key=key(app, "qa_critic_max_tokens")).value is None
    assert changes(app) == before


def test_the_saved_experiment_is_the_one_the_run_screen_shows(app):
    go_to(app, "Setup")
    set_name(app, "to-run")
    save_button(app).click().run()
    assert not app.exception, app.exception
    go_to(app, "Run")
    assert app.selectbox(key="experiment").value == "to-run.yaml"
    assert "run:to-run.yaml:parse" in [b.key for b in app.button]


# --------------------------------------------------------------------------------------
# A field changed and changed back
# --------------------------------------------------------------------------------------

def choose(at, widget, name, value):
    getattr(at, widget)(key=key(at, name)).set_value(value)
    at.run()
    assert not at.exception, at.exception


def test_the_primary_embedder_changed_and_back_leaves_the_others_as_they_were(services):
    at = open_page(services)
    choose(at, "selectbox", "primary", "qwen3_06b")
    choose(at, "selectbox", "primary", "bge_m3")
    assert at.multiselect(key=key(at, "secondary")).value == ["qwen3_06b"]
    assert changes(at) == [] and "keeps the data folder" in data_note(at)


def test_the_embedders_the_user_chose_are_kept_through_the_primary(services):
    at = open_page(services)
    choose(at, "multiselect", "secondary", [])                     # chosen: none
    choose(at, "selectbox", "primary", "qwen3_06b")
    choose(at, "selectbox", "primary", "bge_m3")
    assert at.multiselect(key=key(at, "secondary")).value == []
    choose(at, "multiselect", "secondary", ["qwen3_06b"])          # chosen again
    choose(at, "selectbox", "primary", "qwen3_06b")
    choose(at, "multiselect", "secondary", ["bge_m3"])             # chosen while qwen3 is the primary, hidden
    choose(at, "selectbox", "primary", "bge_m3")
    assert at.multiselect(key=key(at, "secondary")).value == ["qwen3_06b"]
    choose(at, "selectbox", "primary", "qwen3_06b")
    assert at.multiselect(key=key(at, "secondary")).value == ["bge_m3"]


def test_a_method_deselected_and_selected_again_leaves_the_sources_baseline(services):
    at = open_page(services)
    methods = ["character", "sentence", "recursive"]
    choose(at, "pills", "methods", methods[1:])
    assert at.selectbox(key=key(at, "baseline")).value == "sentence_no_overlap"
    choose(at, "pills", "methods", methods)
    assert at.selectbox(key=key(at, "baseline")).value == "character_no_overlap"
    assert changes(at) == []


def test_the_baseline_the_user_chose_comes_back_with_its_method(services):
    at = open_page(services)
    choose(at, "selectbox", "baseline", "recursive_overlap")
    choose(at, "pills", "methods", ["sentence"])
    assert at.selectbox(key=key(at, "baseline")).value == "sentence_no_overlap"
    choose(at, "pills", "methods", ["sentence", "recursive"])
    assert at.selectbox(key=key(at, "baseline")).value == "recursive_overlap"


def test_the_chosen_embedders_and_baseline_survive_a_visit_to_another_screen(app):
    go_to(app, "Setup")
    choose(app, "selectbox", "baseline", "recursive_overlap")
    choose(app, "pills", "methods", ["sentence"])                        # hides the chosen baseline
    choose(app, "selectbox", "primary", "qwen3_06b")                     # hides the chosen secondary
    go_to(app, "Run")
    go_to(app, "Setup")
    choose(app, "selectbox", "primary", "bge_m3")
    choose(app, "pills", "methods", ["sentence", "recursive"])
    assert app.multiselect(key=key(app, "secondary")).value == ["qwen3_06b"]
    assert app.selectbox(key=key(app, "baseline")).value == "recursive_overlap"


# --------------------------------------------------------------------------------------
# Problems the form names before saving
# --------------------------------------------------------------------------------------

def test_a_price_of_0_shows_an_error_and_saves_nothing(services):
    at = open_page(services)
    before = configs_now(services)
    at.number_input(key=key(at, "price_input:gpt-6-luna")).set_value(0.0)
    at.run()
    assert any("must be above 0" in e for e in errors(at))
    set_name(at, "free")
    save_button(at).click().run()
    assert configs_now(services) == before


def test_the_name_of_the_config_of_chunkeval_ui_is_refused_before_and_on_saving(services, tmp_path):
    raw = yaml.safe_load((services.configs_dir / "default.yaml").read_text(encoding="utf-8"))
    raw["run_id"] = "thesis-run"
    (tmp_path / "mine.yaml").write_text(yaml.safe_dump(raw), encoding="utf-8")
    services.default_config = tmp_path / "mine.yaml"
    at = open_page(services)
    at.selectbox(key="experiment").set_value("default.yaml").run()
    before = configs_now(services)
    set_name(at, "thesis-run")
    assert any(r"mine.yaml has the run\_id thesis-run already" in e for e in errors(at))
    save_button(at).click().run()
    assert any(r"mine.yaml has the run\_id thesis-run already" in e for e in errors(at))
    assert configs_now(services) == before


# --------------------------------------------------------------------------------------
# What a new data folder takes over
# --------------------------------------------------------------------------------------

@pytest.fixture
def study_data(services, ui_configs, tmp_path) -> Source:
    """default.yaml with PDFs and, in its data folder, parsed documents and questions to copy."""
    return Source(ui_configs, tmp_path)


class Joined(threading.Thread):
    """A save's thread that has ended when the click's run goes on: AppTest doesn't poll, so it would not see the
    outcome otherwise."""

    def start(self):
        super().start()
        self.join(30)


@pytest.fixture(autouse=True)
def quick_saves(monkeypatch):
    monkeypatch.setattr(saving, "threading", types.SimpleNamespace(Thread=Joined))


def copy_boxes(at):
    return [c for c in at.checkbox if c.key.endswith(":copy")]


def preview_lines(at) -> list[str]:
    (lines,) = [m.value for m in at.markdown if "**Parsed documents:**" in m.value]
    return lines.split("\n")


def copy_said(at) -> list[str]:
    """What `saving.draw_copied` drew, without Markdown's escapes."""
    return [re.sub(r"\\(.)", r"\1", m.value) for m in at.markdown
            if m.value.startswith(("Copied into ", "Nothing could be copied"))]


# --------------------------------------------------------------------------------------
# A save that goes on while the page does something else
# --------------------------------------------------------------------------------------

class SlowCopy:
    """The first copy of the test waits in its save's thread until `end`, which lets it copy, or raise `error`. Until
    then saves run on their own, as they do for a user."""

    def __init__(self, monkeypatch, error=None):
        self.started, self.go, self.thread, self.copies = threading.Event(), threading.Event(), None, 0
        self.monkeypatch, copy_valid = monkeypatch, reuse._copy_valid

        def held(*args):
            self.copies += 1
            if self.copies == 1:
                self.thread = threading.current_thread()
                self.started.set()
                assert self.go.wait(30)
                if error:
                    raise error
            return copy_valid(*args)

        monkeypatch.setattr(reuse, "_copy_valid", held)
        monkeypatch.setattr(saving, "threading", threading)

    def running(self) -> threading.Thread:
        assert self.started.wait(30)
        return self.thread

    def end(self):
        self.go.set()
        self.running().join(30)
        assert not self.thread.is_alive()
        self.monkeypatch.setattr(saving, "threading", types.SimpleNamespace(Thread=Joined))


@pytest.fixture
def slow_copy(monkeypatch):
    made: list[SlowCopy] = []

    def make(error=None) -> SlowCopy:
        made.append(SlowCopy(monkeypatch, error))
        return made[-1]

    yield make
    for copy in made:                       # no thread is left waiting after a failed test
        copy.go.set()


def auto_reruns(at) -> dict[str, float]:
    """What the last run asked the browser to rerun on its own: fragment id -> every how many seconds."""
    return {m.auto_rerun.fragment_id: m.auto_rerun.interval for m in at._last_run_msgs
            if m.WhichOneof("type") == "auto_rerun"}


def polls(at) -> list[str]:
    return [fragment for fragment, seconds in auto_reruns(at).items() if seconds == saving.POLL_SECONDS]


def tick(at, fragment):
    """No click: what the browser does by itself when a fragment's timer comes up. The timers are those of the last full
    run (`auto_reruns`), and go with the next one."""
    at._run(fragment_id=fragment)
    assert not at.exception, at.exception
    return at


def sidebar_lines(at) -> list[tuple[str, str]]:
    """The sidebar's blocks about saves, top to bottom: (heading, text), the heading "Saving", "Saved" or "Not
    saved"."""
    heads = [m.group(1) for e in at.sidebar.markdown if (m := re.match(r":\w+\[\*\*(Sav\w+|Not saved)\*\*\]$", e.value))]
    texts = [t.value for t in at.sidebar.text][:len(heads)]     # above the system check
    return list(zip(heads, texts))


def sidebar_says(at) -> tuple[str | None, str]:
    """The one block the sidebar has about a save, or (None, "")."""
    lines = sidebar_lines(at)
    assert len(lines) <= 1, lines
    return lines[0] if lines else (None, "")


def test_the_copy_is_offered_only_with_a_data_folder_of_its_own(services, study_data):
    at = open_page(services)
    assert copy_boxes(at) == [] and not any("Parsed documents" in m.value for m in at.markdown)
    at.checkbox(key=key(at, "own_data")).check()
    at.run()
    (box,) = copy_boxes(at)
    assert box.label == reuse.LABEL and box.value
    assert preview_lines(at) == [f"- **{part}:** copied for papers, reports."
                                 for part in ("Parsed documents", "Generated questions", "Kept questions")]
    assert any("checked when saving" in c.value for c in at.caption)
    assert run_page.NEW_DATA_NOTE not in data_note(at)
    at.checkbox(key=key(at, "copy")).uncheck()
    at.run()
    assert run_page.NEW_DATA_NOTE in data_note(at) and not any("Parsed documents" in m.value for m in at.markdown)


def test_the_preview_names_what_a_changed_setting_leaves_out(services, study_data):
    at = open_page(services)
    at.number_input(key=key(at, "critic_min_score")).set_value(3)
    at.run()
    assert preview_lines(at)[2] == ("- **Kept questions:** not copied: made with other settings: Critic's minimum "
                                    "score.")                                  # once, not "not copied. Not for …"
    assert preview_lines(at)[1] == "- **Generated questions:** copied for papers, reports."


def test_the_preview_names_the_collections_of_each_reason_when_nothing_is_copied(services, study_data, tmp_path):
    (tmp_path / "theses").mkdir()
    (tmp_path / "theses" / "t1.pdf").write_bytes(b"%PDF t1")
    at = open_page(services)
    at.number_input(key=key(at, "critic_min_score")).set_value(3)
    at.text_input(key=key(at, "add_name")).set_value("theses")
    at.text_input(key=key(at, "add_folder")).set_value(str(tmp_path / "theses"))
    at.run()
    assert preview_lines(at)[2] == (
        "- **Kept questions:** not copied. papers, reports: made with other settings: Critic's minimum score. theses: "
        "its generated questions aren't copied.")


def test_what_was_copied_is_a_list_that_reads_no_markdown_in_names():
    def script():
        from pathlib import Path
        from chunkeval.ui import reuse, saving
        saving.draw_copied(reuse.Copied(Path("/x/_new_"), (reuse.Collection("a*b_c", 2, 1, 0, 0),),
                                        ("a*b_c: /x/__init__/y.json is missing.",), (reuse.DEDUP_VECTORS,)))

    at = AppTest.from_function(script).run()
    (said,) = [m.value for m in at.markdown]
    assert said.split("\n\n") == [r"Copied into /x/\_new\_:",
                                   r"- a\*b\_c: 1 of 2 documents, 0 generated and 0 kept questions", "Also copied:",
                                   f"- {reuse.DEDUP_VECTORS}", "Left out:",
                                   r"- a\*b\_c: /x/\_\_init\_\_/y.json is missing."]


def test_the_preview_reads_no_pdf_parsed_document_or_jsonl(services, study_data):
    at = open_page(services)
    at.checkbox(key=key(at, "own_data")).check()
    with opened_files() as opened:
        at.run()
    assert preview_lines(at) and heavy(opened) == []
    assert any(p.endswith("filtered.provenance.json") for p in opened)


def test_a_preview_that_fails_costs_one_line(services, study_data, monkeypatch):
    def broken(*args):
        raise RuntimeError("no preview today")

    monkeypatch.setattr(reuse, "preview", broken)
    at = open_page(services)
    at.checkbox(key=key(at, "own_data")).check()
    at.run()
    assert not at.exception
    assert "What can be copied can't be shown: RuntimeError: no preview today" in [t.value for t in at.text]
    assert save_button(at) and copy_boxes(at)


def make_own(services, at, name="apart"):
    at.checkbox(key=key(at, "own_data")).check()
    at.run()
    set_name(at, name)


def test_after_saving_the_page_says_what_was_copied_and_what_not(services, study_data):
    (study_data.data / "qa" / "filtered.provenance.json").unlink()
    at = open_page(services)
    make_own(services, at)
    save_button(at).click().run()
    assert not at.exception, at.exception
    assert at.selectbox(key="experiment").value == "apart.yaml"
    (success,) = at.success
    assert success.value.startswith("Wrote `") and "apart.yaml`." in success.value
    (said,) = copy_said(at)
    assert f"Copied into {study_data.root / 'apart'}:" in said
    assert "\n- papers: 2 of 2 documents, 4 generated and 0 kept questions" in said
    assert "\n- reports: 2 of 2 documents, 4 generated and 0 kept questions" in said
    assert f"\n- {reuse.CRITIC_ANSWERS}" in said and "\n\nLeft out:\n\n- " in said
    assert "papers: its kept questions aren't copied: nothing recorded how they were filtered" in said
    assert (study_data.root / "apart" / "qa" / "raw.jsonl").exists() and not at.warning
    at.run()
    assert at.success and copy_said(at) == [said]                             # still there on the next draw
    at.selectbox(key="experiment").set_value("default.yaml")
    at.run()
    assert not at.success and copy_said(at) == []


def test_unticked_nothing_is_copied(services, study_data):
    at = open_page(services)
    make_own(services, at)
    at.checkbox(key=key(at, "copy")).uncheck()
    at.run()
    save_button(at).click().run()
    assert at.selectbox(key="experiment").value == "apart.yaml" and not study_data.root.exists()
    assert at.success and copy_said(at) == []


def test_a_save_during_a_stage_that_writes_the_source_says_to_wait(services, study_data):
    at = open_page(services)
    make_own(services, at)
    with stage_lock(study_data.cfg, "gen-qa"):
        save_button(at).click().run()
    assert any("stage gen-qa of run exp-a is running" in e and "wait for it to end" in e for e in errors(at))
    assert sorted(configs_now(services)) == ["default.yaml"] and not study_data.root.exists()


# --------------------------------------------------------------------------------------
# A click elsewhere while the copy runs
# --------------------------------------------------------------------------------------

def save_and_leave(services, at, name="apart"):
    """Save on the Setup screen of app.py. The page is redrawn at once; with `slow_copy`, the copy still runs."""
    go_to(at, "Setup")
    make_own(services, at, name)
    save_button(at).click().run()
    assert not at.exception, at.exception


@pytest.mark.parametrize("error", [None, OSError("No space left on device")])
def test_another_screen_shows_the_running_save_and_then_how_it_ended(services, study_data, app, slow_copy, error):
    copy = slow_copy(error)
    save_and_leave(services, app)
    at = go_to(app, "Run")                                          # while the save is still running
    head, said = sidebar_says(at)
    assert head == "Saving" and "apart: copying what is still valid" in said
    assert at.selectbox(key="experiment").value == "default.yaml"
    (poll,) = polls(at)                                             # it will look again by itself, soon
    assert auto_reruns(at)[poll] <= 3
    assert copy.running().daemon                                    # Ctrl+C on `chunkeval ui` doesn't wait for it
    tick(at, poll)
    assert sidebar_says(at)[0] == "Saving"

    copy.end()
    tick(at, poll)                                                  # no click
    head, said = sidebar_says(at)
    assert polls(at) == []                                          # nothing left to look for
    if error is None:
        assert head == "Saved" and "apart.yaml" in said and "It is selected now." in said
        assert at.selectbox(key="experiment").value == "apart.yaml"
        go_to(at, "Setup")
        assert at.success[0].value.endswith("The Run screen starts its stages.") and copy_said(at)
    else:
        assert head == "Not saved" and "apart:" in said and "No space left on device" in said
        assert at.selectbox(key="experiment").value == "default.yaml"
        assert sorted(configs_now(services)) == ["default.yaml"] and list(study_data.root.glob("*")) == []
        go_to(at, "Setup")
        assert any("No space left on device" in e for e in errors(at)) and not at.success
        at.run()
        assert any("No space left on device" in e for e in errors(at))


@pytest.mark.parametrize("leaves", [False, True])
def test_after_a_failed_save_the_form_keeps_every_value(services, study_data, app, slow_copy, leaves):
    copy = slow_copy(OSError("No space left on device"))
    at = go_to(app, "Setup")
    change_the_form(at)
    at.number_input(key=key(at, "target_tokens")).set_value(333)
    set_name(at, "apart")                                           # the changes give it a data folder of its own
    save_button(at).click().run()
    if leaves:
        go_to(at, "Run")
    (poll,) = polls(at)
    copy.end()
    tick(at, poll)                                                  # no click
    if leaves:
        go_to(at, "Setup")
    assert any("No space left on device" in e for e in errors(at)) and not save_button(at).disabled
    assert at.text_input(key=key(at, "name")).value == "apart"
    assert at.number_input(key=key(at, "target_tokens")).value == 333
    assert at.selectbox(key=key(at, "baseline")).value == "recursive_no_overlap"
    assert at.multiselect(key=key(at, "secondary")).value == []


@pytest.mark.parametrize("when", ["during the copy", "after it, before the page has noticed"])
def test_an_experiment_picked_after_save_is_not_replaced(services, study_data, app, ui_configs, slow_copy, when):
    ui_configs.write("other", run_id="exp-b")
    copy = slow_copy()
    save_and_leave(services, app)
    at = go_to(app, "Run")
    if when != "during the copy":
        copy.end()
    at.selectbox(key="experiment").set_value("other.yaml")
    at.run()
    if when == "during the copy":
        (poll,) = polls(at)
        copy.end()
        tick(at, poll)
    assert at.selectbox(key="experiment").value == "other.yaml"
    head, said = sidebar_says(at)
    assert head == "Saved" and "apart.yaml. The experiment you picked stays selected." in said
    go_to(at, "Setup")
    assert at.selectbox(key="experiment").value == "other.yaml" and not at.success
    at.selectbox(key="experiment").set_value("apart.yaml")          # what was copied waits there
    at.run()
    assert at.success and copy_said(at) and sidebar_says(at)[0] is None


def test_nothing_reruns_by_itself_without_a_save(services, study_data, app):
    for title in ("Setup", "Run", "Setup"):
        assert polls(go_to(app, title)) == [] and sidebar_says(app)[0] is None
    make_own(services, app)
    save_button(app).click().run()
    assert app.success and polls(app) == []
    head, said = sidebar_says(app)                                  # also when its own screen says it
    assert head == "Saved" and "apart.yaml. It is selected now." in said


@pytest.mark.filterwarnings("ignore::pytest.PytestUnhandledThreadExceptionWarning")
def test_a_save_whose_thread_died_without_a_word_is_not_running_for_ever(services, study_data, app, slow_copy):
    copy = slow_copy(SystemExit())                                  # a thread ends on it without a word
    save_and_leave(services, app)
    at = go_to(app, "Run")
    assert sidebar_says(at)[0] == "Saving"
    (poll,) = polls(at)
    copy.end()
    tick(at, poll)
    head, said = sidebar_says(at)
    assert head == "Not saved" and "ended without saying how" in said and "configs/apart.yaml" in said
    assert polls(at) == []
    save_and_leave(services, at)                                    # and the next save is not refused
    assert at.selectbox(key="experiment").value == "apart.yaml" and copy_said(at)


def test_a_save_that_ends_before_the_sidebar_is_drawn_is_still_noticed(services, study_data, app, slow_copy,
                                                                       monkeypatch):
    copy = slow_copy()
    save_and_leave(services, app)
    copy.end()
    take, missed = saving.take, [True]
    monkeypatch.setattr(saving, "take", lambda: missed.pop() if missed else take())     # it ends just after
    go_to(app, "Run")
    assert sidebar_says(app)[0] == "Saved" and app.selectbox(key="experiment").value == "apart.yaml"


# --------------------------------------------------------------------------------------
# Save is off while a save runs
# --------------------------------------------------------------------------------------

def run_button(at, stage="parse", experiment="default.yaml"):
    return at.button(key=f"save:{experiment}:{stage}")


def said_at_the_button(at) -> list[str]:
    return [c.value for c in at.caption if c.value.startswith("Saving ")]


def save_errors(at) -> list[str]:
    """The page's errors but for those of the Run screen's rows: a refused stage, a status that can't be read."""
    return [e for e in errors(at) if not e.startswith(("`chunkeval status` failed", "The stage was refused"))]


def submit_run_form(at, name, stage="parse"):
    at.text_input(key=f"name:default.yaml:{stage}").set_value(name)
    run_button(at, stage).click().run()
    assert not at.exception, at.exception


def refused_stages(cfg):
    """Two forms "Start a new experiment" on the Run screen of this experiment."""
    from test_ui_page import refuse         # that file imports from this one, so not at the top
    refuse(cfg, "parse")
    refuse(cfg, "chunk", pid=4243)


@pytest.mark.parametrize("error", [None, OSError("No space left on device")])
@pytest.mark.parametrize("screen", ["Setup", "Run"])
def test_every_save_button_is_off_while_a_save_runs(services, study_data, app, slow_copy, screen, error):
    refused_stages(study_data.cfg)
    go_to(app, "Run")
    assert not run_button(app).disabled and not run_button(app, "chunk").disabled and said_at_the_button(app) == []
    copy = slow_copy(error)
    if screen == "Run":
        submit_run_form(app, "apart")
    else:
        save_and_leave(services, app)
    expected = ("Saving apart. The screen goes to it once it is saved, unless you pick another experiment. This "
                "button is off until then.")
    go_to(app, "Setup")
    assert save_button(app).disabled and said_at_the_button(app) == [expected]
    go_to(app, "Run")
    assert run_button(app).disabled and run_button(app, "chunk").disabled
    assert said_at_the_button(app) == [expected, expected]
    (poll,) = polls(app)
    copy.end()
    tick(app, poll)                                                 # no click
    assert said_at_the_button(app) == []
    if error is None:
        assert app.selectbox(key="experiment").value == "apart.yaml"
        go_to(app, "Setup")
        assert not save_button(app).disabled
        app.selectbox(key="experiment").set_value("default.yaml")
        app.run()
        go_to(app, "Run")
    assert not run_button(app).disabled and not run_button(app, "chunk").disabled and said_at_the_button(app) == []
    go_to(app, "Setup")
    assert not save_button(app).disabled


def fragment_of(at, element_id: str) -> str:
    """The fragment that drew the widget in the last full run."""
    return next(m.delta.fragment_id for m in at._last_run_msgs
                if m.WhichOneof("type") == "delta" and element_id in str(m.delta))


def test_the_buttons_stay_off_until_the_outcome_is_taken(services, study_data, app, slow_copy):
    copy = slow_copy()
    save_and_leave(services, app)
    form = fragment_of(app, save_button(app).proto.id)
    copy.end()
    app._run(app._tree.get_widget_states(), fragment_id=form)      # the form's own run: it takes no outcome
    assert not app.exception, app.exception
    assert save_button(app).disabled and said_at_the_button(app)
    assert errors(app) == []                                        # not "apart.yaml exists already"


def test_a_save_without_a_copy_turns_the_buttons_off_too(services, study_data, app, monkeypatch):
    started, go = threading.Event(), threading.Event()
    write = runner.write_experiment

    def held(*args):
        started.set()
        assert go.wait(30)
        return write(*args)

    monkeypatch.setattr(runner, "write_experiment", held)
    monkeypatch.setattr(saving, "threading", threading)
    go_to(app, "Setup")
    set_name(app, "plain")
    save_button(app).click().run()
    assert started.wait(30) and save_button(app).disabled and said_at_the_button(app)
    head, said = sidebar_says(app)
    assert head == "Saving" and "plain: writing the config" in said
    (poll,) = polls(app)
    thread = app.session_state[saving.JOB].thread
    go.set()
    thread.join(30)
    tick(app, poll)
    assert app.selectbox(key="experiment").value == "plain.yaml" and not save_button(app).disabled
    head, said = sidebar_says(app)
    assert head == "Saved" and "plain.yaml. It is selected now." in said


def second_click(at, button, box, name: str):
    """What the browser sends for a second click, made before it had the button off: taken while it is still on."""
    box.set_value(name)
    button.click()
    states = at._tree.get_widget_states()
    button.set_value(False)
    return states


@pytest.mark.parametrize("name", ["apart", "second"])
@pytest.mark.parametrize("arrives", ["during the first click's run", "after the button was drawn off"])
@pytest.mark.parametrize("screen", ["Setup", "Run"])
def test_a_click_that_got_through_saves_nothing_and_loses_no_name(services, study_data, app, slow_copy, monkeypatch,
                                                                  screen, arrives, name):
    refused_stages(study_data.cfg)
    go_to(app, screen)
    if screen == "Setup":
        app.checkbox(key=key(app, "own_data")).check()
        app.run()
        box, button = app.text_input(key=key(app, "name")), save_button(app)
    else:
        box, button = app.text_input(key="name:default.yaml:parse"), run_button(app)
    second = second_click(app, button, box, name)
    form = fragment_of(app, button.proto.id)
    copy = slow_copy()
    if arrives == "during the first click's run":                   # it waits there, and Streamlit keeps it
        save = saving.save

        def save_after_the_second_click(*args, **kwargs):
            monkeypatch.setattr(saving, "save", save)
            ctx = get_script_run_ctx()
            assert ctx.script_requests.request_rerun(RerunData(query_string=ctx.query_string, widget_states=second,
                                                              page_script_hash=ctx.page_script_hash,
                                                              fragment_id=form))
            save(*args, **kwargs)

        monkeypatch.setattr(saving, "save", save_after_the_second_click)
    box.set_value("apart")
    button.click().run()
    assert not app.exception, app.exception
    (poll,) = polls(app)
    if arrives == "after the button was drawn off":
        app._run(second)
    assert not app.exception, app.exception
    other = name != "apart"
    said = said_at_the_button(app)[0]
    assert save_errors(app) == [] and ("Not saved:" in said) == other and ("Not saved: second," in said) == other
    copy.end()
    app.run()
    assert copy.copies == 1 and sorted(configs_now(services)) == ["apart.yaml", "default.yaml"]
    assert app.selectbox(key="experiment").value == "apart.yaml" and save_errors(app) == []
    head, said = sidebar_says(app)
    assert head == "Saved" and ("Not saved:" in said) == other
    assert ("Not saved: second, clicked while apart was being saved." in said) == other


# --------------------------------------------------------------------------------------
# The browser's messages from before it drew what a save changed
# --------------------------------------------------------------------------------------

def send_while_the_form_is_replaced(monkeypatch, states, query: str, becomes: str) -> list:
    """The browser's next message `states`, sent from a page whose URL had `query`, arrives while the run that replaces
    the Setup form with that of `becomes` has only got as far as dropping the old form's keys."""
    fresh, waiting = setup_page._fresh, [states]

    def interrupted(experiment, source):
        prefix = fresh(experiment, source)
        if waiting and experiment.key == becomes:
            ctx = get_script_run_ctx()
            assert ctx.script_requests.request_rerun(RerunData(query_string=query, widget_states=waiting.pop(),
                                                              page_script_hash=ctx.page_script_hash))
        return prefix

    monkeypatch.setattr(setup_page, "_fresh", interrupted)
    return waiting


def change_the_form(at):
    """The baseline and the embedders to compare with, both of which have an `on_change`, set to other than default."""
    at.selectbox(key=key(at, "baseline")).set_value("recursive_no_overlap")
    at.multiselect(key=key(at, "secondary")).set_value([])
    at.run()
    assert at.selectbox(key=key(at, "baseline")).value == "recursive_no_overlap"


def form_is_the_default(at) -> bool:
    return (at.selectbox(key=key(at, "baseline")).value == "character_no_overlap"
            and at.multiselect(key=key(at, "secondary")).value == ["qwen3_06b"])


def test_a_second_pick_while_the_form_is_replaced_does_not_crash_the_page(services, study_data, app, ui_configs,
                                                                          monkeypatch):
    ui_configs.write("other", run_id="exp-b")
    ui_configs.write("third", run_id="exp-c")
    at = go_to(app, "Setup")
    change_the_form(at)
    at.selectbox(key="experiment").set_value("third.yaml")          # picked before "other" was drawn
    states = at._tree.get_widget_states()
    at.selectbox(key="experiment").set_value("other.yaml")
    waiting = send_while_the_form_is_replaced(monkeypatch, states, "config=default.yaml", "other.yaml")
    at.run()
    assert not at.exception, at.exception
    assert not waiting and at.selectbox(key="experiment").value == "third.yaml" and form_is_the_default(at)


@pytest.mark.parametrize("pick", [None, "other.yaml"])
def test_a_click_while_the_form_is_replaced_after_a_save(services, study_data, app, ui_configs, slow_copy,
                                                         monkeypatch, pick):
    ui_configs.write("other", run_id="exp-b")
    copy = slow_copy()
    at = go_to(app, "Setup")
    change_the_form(at)
    set_name(at, "apart")                                           # the changes give it a data folder of its own
    save_button(at).click().run()
    saved = (at.selectbox(key=key(at, "baseline")).value, at.multiselect(key=key(at, "secondary")).value)
    at.selectbox(key=key(at, "baseline")).set_value("character_overlap")        # clicked in the old form
    if pick:                                                        # made on the page as it was before the switch
        at.selectbox(key="experiment").set_value(pick)
    states = at._tree.get_widget_states()                           # the old form, as the browser still has it
    at.selectbox(key="experiment").set_value("default.yaml")
    at.selectbox(key=key(at, "baseline")).set_value(saved[0])
    waiting = send_while_the_form_is_replaced(monkeypatch, states, "config=default.yaml", "apart.yaml")
    copy.end()
    at.run()                                                        # takes the outcome and replaces the form
    assert not at.exception, at.exception
    assert not waiting and at.selectbox(key="experiment").value == (pick or "apart.yaml")
    shown = (at.selectbox(key=key(at, "baseline")).value, at.multiselect(key=key(at, "secondary")).value)
    assert shown == (("character_no_overlap", ["qwen3_06b"]) if pick else saved)      # that experiment's own settings
    head, said = sidebar_says(at)
    assert head == "Saved" and ("The experiment you picked stays selected." in said) == bool(pick)


def saved_and_selected(services, app, slow_copy):
    """A save that has just selected its experiment, and what the browser sends until it has drawn that: the widgets as
    they were, from a URL that names the old experiment."""
    copy = slow_copy()
    save_and_leave(services, app)
    (poll,) = polls(go_to(app, "Run"))
    old = app._tree.get_widget_states()
    copy.end()
    tick(app, poll)
    assert app.selectbox(key="experiment").value == "apart.yaml"
    return old


@pytest.mark.parametrize("query", ["default.yaml", None])           # None: with a click on another screen's link
@pytest.mark.parametrize("run", ["a timer's", "a full one"])
def test_what_the_browser_sent_before_it_drew_the_new_experiment_is_no_pick(services, study_data, app, slow_copy,
                                                                            run, query):
    old = saved_and_selected(services, app, slow_copy)
    live = next(f for f, every in auto_reruns(app).items() if every == run_page.REFRESH_SECONDS)
    app.query_params = {"config": query} if query else {}
    app._run(old, fragment_id=live if run == "a timer's" else None)
    assert not app.exception, app.exception
    app.run()
    assert app.selectbox(key="experiment").value == "apart.yaml"
    head, said = sidebar_says(app)
    assert head == "Saved" and "It is selected now." in said


def test_the_old_experiment_can_be_picked_again_once_the_new_one_is_drawn(services, study_data, app, slow_copy):
    saved_and_selected(services, app, slow_copy)                    # the URL names apart.yaml now
    app.selectbox(key="experiment").set_value("default.yaml")
    app.run()
    assert app.selectbox(key="experiment").value == "default.yaml" and sidebar_says(app)[0] is None


def test_the_old_experiment_can_be_picked_after_a_change_of_screen(services, study_data, app, slow_copy):
    saved_and_selected(services, app, slow_copy)
    app.run()                                                       # a run of a browser that has drawn it
    app.query_params = {}                                           # picked before a new screen's URL was written
    app.selectbox(key="experiment").set_value("default.yaml")
    app.run()
    assert app.selectbox(key="experiment").value == "default.yaml"


def test_another_experiment_picked_before_the_new_one_was_drawn_is_a_pick(services, study_data, app, ui_configs,
                                                                          slow_copy):
    ui_configs.write("other", run_id="exp-b")
    saved_and_selected(services, app, slow_copy)
    app.query_params = {"config": "default.yaml"}
    app.selectbox(key="experiment").set_value("other.yaml")
    app.run()
    assert app.selectbox(key="experiment").value == "other.yaml"
    app.query_params = {"config": "default.yaml"}                   # and a pick back, still before any of it was drawn
    app.selectbox(key="experiment").set_value("default.yaml")
    app.run()
    assert app.selectbox(key="experiment").value == "default.yaml"


# --------------------------------------------------------------------------------------
# A click between the parts of taking an outcome, and the sidebar's lines
# --------------------------------------------------------------------------------------

def stop_the_next_run(monkeypatch, where):
    """The next full run of app.py stops at `where`, as when a click comes just then."""
    left = [True]

    def once(do, when=lambda: True):
        def run(*args, **kwargs):
            if left and when():
                left.clear()
                streamlit.stop()
            return do(*args, **kwargs)
        return run

    def ended():
        job = streamlit.session_state.get(saving.JOB)
        return job is not None and not job.running()

    if where == "before the outcome is taken":
        monkeypatch.setattr(saving, "take", once(saving.take, ended))
    elif where == "before the sidebar says it":
        monkeypatch.setattr(saving, "status", once(saving.status))
    elif where == "after the sidebar has said it":
        monkeypatch.setattr(system_panel, "render", once(system_panel.render))
    else:                                                           # as the selector is drawn
        proxy = types.SimpleNamespace(**{name: getattr(streamlit, name) for name in ("session_state", "query_params")},
                                      selectbox=once(streamlit.selectbox))
        monkeypatch.setattr(selector, "st", proxy)


STOPS = ["before the outcome is taken", "before the sidebar says it", "after the sidebar has said it",
         "as the selector is drawn"]


@pytest.mark.parametrize("where", STOPS)
def test_a_pick_made_before_the_saved_experiment_was_selected_stays(services, study_data, app, ui_configs, slow_copy,
                                                                    monkeypatch, where):
    ui_configs.write("other", run_id="exp-b")
    copy = slow_copy()
    save_and_leave(services, app)
    (poll,) = polls(go_to(app, "Run"))
    shown = app._tree                           # what the browser shows until the next run draws
    copy.end()
    stop_the_next_run(monkeypatch, where)
    tick(app, poll)
    shown.selectbox(key="experiment").set_value("other.yaml")
    app._run(shown.get_widget_states())
    assert not app.exception, app.exception
    assert app.selectbox(key="experiment").value == "other.yaml"
    head, said = sidebar_says(app)
    assert head == "Saved" and "apart.yaml. The experiment you picked stays selected." in said
    go_to(app, "Setup")
    assert app.selectbox(key="experiment").value == "other.yaml"


@pytest.mark.parametrize("where", STOPS)
def test_a_click_that_is_no_pick_leaves_the_saved_experiment_to_be_selected(services, study_data, app, slow_copy,
                                                                            monkeypatch, where):
    copy = slow_copy()
    save_and_leave(services, app)
    (poll,) = polls(go_to(app, "Run"))
    copy.end()
    stop_the_next_run(monkeypatch, where)
    tick(app, poll)
    go_to(app, "Setup")
    assert app.selectbox(key="experiment").value == "apart.yaml"
    head, said = sidebar_says(app)
    assert head == "Saved" and "It is selected now." in said


class Stopped(Exception):
    pass


class State(dict):
    """A session state whose `stop_at`-th write stops the script, as any access can."""

    def __init__(self):
        super().__init__()
        self.writes, self.stop_at = 0, 0

    def _write(self):
        self.writes += 1
        if self.writes == self.stop_at:
            raise Stopped

    def __setitem__(self, key, value):
        self._write()
        super().__setitem__(key, value)

    def __delitem__(self, key):
        self._write()
        super().__delitem__(key)

    def pop(self, key, *default):
        if key in self:
            self._write()
        return super().pop(key, *default)


def ended_job(state, **outcome):
    """A save whose thread has ended and that no run has taken."""
    thread = threading.Thread(target=lambda: None)
    thread.start()
    thread.join()
    return saving.Job("setup", "a", "default.yaml", None, True, state.get(saving.PICKS, 0), thread=thread, **outcome)


def made(name="a") -> dict:
    return {"key": f"{name}.yaml", "file": f"configs/{name}.yaml", "copied": None}


def lines(state) -> list[tuple[str, str]]:
    return [(line["job"].name, line["then"]) for line in state.get(saving.LINES, [])]


@pytest.mark.parametrize("pick", [True, False])
def test_taking_an_outcome_can_be_stopped_at_any_write(monkeypatch, pick):
    stops = 0
    for stop_at in range(1, 20):
        state = State()
        monkeypatch.setattr(saving, "st", types.SimpleNamespace(session_state=state))
        state[saving.JOB] = ended_job(state, made=made())
        state.writes, state.stop_at = 0, stop_at
        try:
            saving.take()
            break                               # it takes fewer writes than that
        except Stopped:
            stops += 1
        state.stop_at = 0
        if pick:
            saving.picked()
        saving.take()                           # the next run
        assert saving.JOB not in state
        assert state.get(saving.SWITCH) == (None if pick else "a.yaml"), stop_at
        assert lines(state) == [("a", "picked" if pick else "selected")]
    assert stops >= 5                           # the writes of `take` were really gone through


def test_the_selector_can_be_stopped_at_any_write_before_it_shows_the_saved_experiment(monkeypatch):
    experiments = [types.SimpleNamespace(key=name, label=name) for name in ("default.yaml", "a.yaml")]
    stops = 0
    for stop_at in range(1, 10):
        state = State()
        state.update({saving.SWITCH: "a.yaml", selector.KEY: "default.yaml", selector.KEPT: "default.yaml"})
        page = types.SimpleNamespace(session_state=state, query_params={},
                                     selectbox=lambda label, keys, key, **kwargs: state[key])
        monkeypatch.setattr(selector, "st", page)
        monkeypatch.setattr(saving, "st", page)
        state.writes, state.stop_at = 0, stop_at
        try:
            selector.select(None, experiments)
            break
        except Stopped:
            stops += 1
        state.stop_at = 0
        assert selector.select(None, experiments).key == "a.yaml", stop_at      # the next run, after no pick
    assert stops >= 4


@pytest.mark.parametrize("by", ["a pick", "the next save"])
def test_a_line_goes_only_once_it_was_drawn(monkeypatch, by):
    state = State()
    monkeypatch.setattr(saving, "st", types.SimpleNamespace(session_state=state, rerun=lambda scope: None))

    def next_thing():
        if by == "a pick":
            saving.picked()
        else:
            saving.save("setup", "b", "default.yaml", lambda: made("b"), False)
            state.pop(saving.JOB).thread.join(30)

    state[saving.JOB] = ended_job(state, made=made())
    saving.take()
    state.pop(saving.SWITCH)                            # the selector has shown it
    next_thing()
    assert [name for name, _ in lines(state)] == ["a"]
    for line in state[saving.LINES]:
        line["drawn"] = True
    next_thing()
    assert lines(state) == []


def test_a_line_whose_words_a_pick_changed_goes_only_once_it_was_drawn_again(monkeypatch):
    state = State()
    monkeypatch.setattr(saving, "st", types.SimpleNamespace(session_state=state))
    state[saving.JOB] = ended_job(state, made=made())
    saving.take()
    state[saving.LINES][0]["drawn"] = True              # "It is selected now.", and the selector hasn't shown it yet
    for _ in range(2):                                  # the second pick comes before the new words were drawn
        saving.picked()
        assert lines(state) == [("a", "picked")]
    state[saving.LINES][0]["drawn"] = True
    saving.picked()
    assert lines(state) == []


@pytest.mark.parametrize("outcome", [{"made": made()}, {"why": ["No space left on device"]}])
def test_a_line_counts_as_drawn_only_when_all_of_it_was(monkeypatch, outcome):
    state, drawn = State(), []

    def stopped(text):
        raise Stopped

    page = types.SimpleNamespace(session_state=state, markdown=drawn.append, text=stopped,
                                 container=lambda border: contextlib.nullcontext())
    monkeypatch.setattr(saving, "st", page)
    state[saving.JOB] = ended_job(state, **outcome)
    saving.take()
    with pytest.raises(Stopped):                        # a click stops the run between the line's head and its text
        saving.status()
    (line,) = state[saving.LINES]
    assert len(drawn) == 1 and not line["drawn"]
    page.text = drawn.append
    saving.status()
    assert len(drawn) == 3 and line["drawn"]


def test_the_text_next_to_an_off_button_reads_no_markdown_in_names(monkeypatch):
    state = State()
    monkeypatch.setattr(saving, "st", types.SimpleNamespace(session_state=state))
    job = state[saving.JOB] = ended_job(state)
    job.name = "a*b*"                                   # the Run screen's form hands a name over before it is checked
    state["the button"] = True                          # a click that got through, with another such name
    text = saving.waiting("_c_", "the button")
    assert text.startswith("Saving a\\*b\\*. The screen goes to it")
    assert "Not saved: \\_c\\_, clicked while a\\*b\\* was being saved" in text


@pytest.mark.parametrize("outcome, pick, kept", [({"made": made()}, False, False), ({"made": made()}, True, True),
                                                 ({"why": ["No space left on device"]}, False, True)])
def test_the_run_screens_warning_goes_only_when_the_save_changes_the_experiment(monkeypatch, outcome, pick, kept):
    state = State()
    monkeypatch.setattr(saving, "st", types.SimpleNamespace(session_state=state))
    state["notice"] = "chunk wasn't started"            # of the experiment on screen
    state[saving.JOB] = ended_job(state, **outcome)
    if pick:
        saving.picked()
    saving.take()
    assert state["notice"] == ("chunk wasn't started" if kept else None)


@pytest.mark.parametrize("fails", [False, True])
def test_a_new_save_drops_the_line_of_the_last_one_once_it_was_seen(services, study_data, app, slow_copy, monkeypatch,
                                                                    fails):
    copy = slow_copy(OSError("No space left on device"))
    save_and_leave(services, app)
    (poll,) = polls(go_to(app, "Run"))
    copy.end()
    tick(app, poll)
    assert sidebar_says(app)[0] == "Not saved"
    if fails:
        def full(*args):
            raise OSError("No space left on device")

        monkeypatch.setattr(reuse, "_copy_valid", full)
    save_and_leave(services, app, "next")
    head, said = sidebar_says(app)                                  # one line: the new save's
    assert head == ("Not saved" if fails else "Saved") and "apart" not in said and "next" in said


def test_a_click_on_save_drops_what_was_said_of_the_last_one_also_when_the_form_refuses_it(services, study_data):
    at = open_page(services)
    make_own(services, at)
    save_button(at).click().run()
    assert at.success and copy_said(at)
    save_button(at).click().run()                                   # no name: refused before anything is saved
    assert any("name" in e for e in errors(at))
    assert not at.success and copy_said(at) == []


# --------------------------------------------------------------------------------------
# The subject
# --------------------------------------------------------------------------------------

HOSPITAL = {"subject_collection": "contracts and policies of a hospital",
            "subject_asker": "a hospital administrator",
            "subject_details": "a department, a supplier, a contract, a year"}
PROMPT_KEYS = ("qa_generation", "qa_critic", "rag_answer")
ASK = "Are the new documents about the same subject? The prompts still describe the old one."
NO_ONE_SUBJECT = ("No single subject can be read from the prompts of `default.yaml`. Empty fields keep them; filling "
                  "in all three replaces them with new ones.")


def subject_values(at) -> dict[str, str]:
    return {field: at.text_input(key=key(at, field)).value for field in subject.FIELDS}


def fill_subject(at, values=HOSPITAL):
    for field, value in values.items():
        at.text_input(key=key(at, field)).set_value(value)
    at.run()
    assert not at.exception, at.exception
    return at


def prompts_expander(at):
    return [e for e in at.expander if e.label == "The prompts that would be saved"]


def subject_captions(at) -> list[str]:
    return [c.value for c in at.caption if re.search("[Tt]he prompts of|The subject can't be read", c.value)]


def asked(at) -> bool:
    return ASK in [i.value for i in at.info]


def hand_written(services, tmp_path, change=lambda text: text + "\nMine.\n"):
    """default.yaml with prompt files of its own, changed from the shipped ones."""
    folder = tmp_path / "hand"
    folder.mkdir()
    for name in PROMPT_KEYS:
        (folder / f"{name}.md").write_text(change((REPO_ROOT / "prompts" / f"{name}.md").read_text(encoding="utf-8")),
                                           encoding="utf-8")
    rewrite(services.configs_dir / "default.yaml",
            lambda raw: raw["prompts"].update({name: str(folder / f"{name}.md") for name in PROMPT_KEYS}))
    return folder


def test_the_subject_comes_after_the_documents_with_the_sources_values(services):
    at = open_page(services)
    assert [s.value for s in at.subheader][:3] == ["Documents", "Subject", "Chunking"]
    assert subject_values(at) == subject.SHIPPED
    fields = [at.text_input(key=key(at, field)) for field in subject.FIELDS]
    assert [f.label for f in fields] == ["What the collection is", "Who asks the questions",
                                         "What makes a question specific"]
    assert [f.proto.max_chars for f in fields] == [300, 300, 300]
    assert all(f.help.startswith('Completes "') and "Example: " in f.help for f in fields)
    assert any("to the question generator, the critic and the answer generator" in c.value for c in at.caption)
    assert any("the wording of the prompts" in c.value for c in at.caption)
    assert subject_captions(at) == [] and not asked(at) and prompts_expander(at) == []


def test_without_a_known_subject_the_fields_are_empty_and_a_line_says_so(services, tmp_path):
    hand_written(services, tmp_path)
    at = open_page(services)
    assert subject_values(at) == dict.fromkeys(subject.FIELDS, "")
    assert subject_captions(at) == [NO_ONE_SUBJECT]
    assert errors(at) == [] and changes(at) == [] and prompts_expander(at) == []
    at.text_input(key=key(at, "subject_asker")).set_value("a nurse")
    at.run()
    assert "Subject: say what the collection is." in errors(at) and prompts_expander(at) == []
    fill_subject(at)
    assert errors(at) == [] and prompts_expander(at)


@pytest.mark.parametrize("third", ["shipped", "another subject"])
def test_made_prompts_that_dont_agree_get_the_same_line(services, tmp_path, third):
    folder = tmp_path / "made"
    folder.mkdir()
    for name, text in subject.prompt_files(HOSPITAL).items():
        (folder / f"{name}.md").write_text(text, encoding="utf-8")
    paths = {name: str(folder / f"{name}.md") for name in PROMPT_KEYS}
    if third == "shipped":
        paths["rag_answer"] = str(REPO_ROOT / "prompts" / "rag_answer.md")
    else:
        other = subject.prompt_files({**HOSPITAL, "subject_asker": "a nurse"})
        (folder / "rag_answer.md").write_text(other["rag_answer"], encoding="utf-8")
    rewrite(services.configs_dir / "default.yaml", lambda raw: raw["prompts"].update(paths))
    at = open_page(services)
    assert subject_values(at) == dict.fromkeys(subject.FIELDS, "")
    assert subject_captions(at) == [NO_ONE_SUBJECT]
    assert errors(at) == [] and changes(at) == []


def test_a_prompt_file_that_cant_be_read_is_named(services, tmp_path):
    folder = hand_written(services, tmp_path)
    (folder / "qa_critic.md").write_bytes(b"\xff\xfe")
    at = open_page(services)
    (line,) = subject_captions(at)
    assert "qa\\_critic.md can't be read (UnicodeDecodeError)" in line and "No single subject" not in line


def test_prompts_edited_since_they_were_made_are_said_to_lose_the_edits(services, tmp_path):
    folder = tmp_path / "made"
    folder.mkdir()
    for name, text in subject.prompt_files(HOSPITAL).items():
        (folder / f"{name}.md").write_text(text, encoding="utf-8")
    rewrite(services.configs_dir / "default.yaml",
            lambda raw: raw["prompts"].update({name: str(folder / f"{name}.md") for name in PROMPT_KEYS}))
    at = open_page(services)
    assert subject_values(at) == HOSPITAL and subject_captions(at) == []
    path = folder / "rag_answer.md"
    path.write_text(path.read_text(encoding="utf-8") + "\nBe brief.\n", encoding="utf-8")
    at.run()
    assert subject_values(at) == HOSPITAL
    assert subject_captions(at) == ["The prompts of `default.yaml` were edited by hand or come from older templates. "
                                    "Changing a field makes new prompts from the templates, without the edits."]


def test_a_new_collection_with_an_unchanged_subject_asks_whether_it_is_the_same(services, tmp_path):
    at = open_page(services)
    at.text_input(key=key(at, "add_name")).set_value("theses")
    at.run()
    assert asked(at)
    at.text_input(key=key(at, "subject_asker")).set_value(subject.SHIPPED["subject_asker"] + ".")
    at.run()
    assert asked(at)                                            # a full stop is no change
    at.text_input(key=key(at, "subject_asker")).set_value("a nurse")
    at.run()
    assert not asked(at)
    at.text_input(key=key(at, "subject_asker")).set_value(subject.SHIPPED["subject_asker"])
    at.text_input(key=key(at, "add_name")).set_value("")
    at.run()
    assert not asked(at)
    at.text_input(key=key(at, "add_folder")).set_value(str(tmp_path))
    at.run()
    assert asked(at)


def test_the_new_prompts_are_shown_only_when_there_are_some(services):
    at = open_page(services)
    at.number_input(key=key(at, "target_tokens")).set_value(300)
    at.run()
    assert prompts_expander(at) == [] and not at.tabs
    fill_subject(at)
    assert prompts_expander(at)
    assert [t.label for t in at.tabs] == ["Question generator", "Critic", "Answer generator"]
    made = subject.prompt_files(HOSPITAL)
    assert [t.code[0].value for t in at.tabs] == [made[name].rstrip("\n") for name in PROMPT_KEYS]
    assert all(t.code[0].language in ("", None, "plaintext") for t in at.tabs)
    assert "these settings decide what is in the data folder: Target tokens; Subject." in data_note(at) or (
        "these settings decide what is in the data folder: Subject; Target tokens." in data_note(at))
    assert not services.prompts_root.exists()                                   # nothing is written by drawing
    fill_subject(at, subject.SHIPPED)
    assert prompts_expander(at) == []


def test_saving_a_subject_writes_the_prompts_and_names_their_folder(services, ui_configs):
    at = fill_subject(open_page(services))
    set_name(at, "hospital")
    save_button(at).click().run()
    assert not at.exception, at.exception
    folder = services.prompts_root / "hospital"
    assert sorted(p.name for p in folder.iterdir()) == sorted(f"{name}.md" for name in PROMPT_KEYS)
    assert ui_configs.load("hospital").prompts.qa_critic == folder / "qa_critic.md"
    (success,) = at.success
    assert success.value.startswith("Wrote `") and success.value.endswith(
        f"hospital.yaml` and its prompts in `{folder}`. The Run screen starts its stages.")
    # The new experiment's form starts from its own subject, and unchanged it needs no new prompts.
    assert at.selectbox(key="experiment").value == "hospital.yaml"
    assert subject_values(at) == HOSPITAL and subject_captions(at) == [] and prompts_expander(at) == []


def test_a_save_without_new_prompts_names_no_folder(services):
    at = open_page(services)
    set_name(at, "plain")
    save_button(at).click().run()
    (success,) = at.success
    assert "prompts" not in success.value and not services.prompts_root.exists()


def test_a_name_whose_prompt_folder_exists_is_refused_only_with_new_prompts(services):
    (services.prompts_root / "taken").mkdir(parents=True)
    before = configs_now(services)
    at = open_page(services)
    set_name(at, "taken")
    assert errors(at) == []
    fill_subject(at)
    assert any("prompts_root/taken exists already".replace("_", r"\_") in e for e in errors(at))
    save_button(at).click().run()
    assert configs_now(services) == before and list((services.prompts_root / "taken").iterdir()) == []


def test_a_broken_template_is_a_problem_of_the_form(services, tmp_path, monkeypatch):
    shutil.copytree(REPO_ROOT / "prompts" / "templates", tmp_path / "templates")
    (tmp_path / "templates" / "qa_critic.md").write_text("## system_passage\n{{subject}}\n", encoding="utf-8")
    monkeypatch.setattr(subject, "TEMPLATES_DIR", tmp_path / "templates")
    before = configs_now(services)
    at = open_page(services)
    assert errors(at) == []                                     # nothing of an unchanged subject needs them
    fill_subject(at)
    (problem,) = errors(at)
    assert "qa\\_critic.md has an unknown marker" in problem and prompts_expander(at) == []
    set_name(at, "hospital")
    save_button(at).click().run()
    assert not at.exception, at.exception
    assert configs_now(services) == before and not services.prompts_root.exists()


def test_the_preview_of_a_changed_subject_says_the_prompt_differs(services, study_data):
    at = fill_subject(open_page(services))
    assert preview_lines(at)[:2] == [
        "- **Parsed documents:** copied for papers, reports.",
        "- **Generated questions:** not copied: made with other settings: the generation prompt."]
    set_name(at, "hospital")
    save_button(at).click().run()
    assert not at.exception, at.exception
    (said,) = copy_said(at)
    assert "its generated questions aren't copied: made with other settings: the generation prompt." in said
