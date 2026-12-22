"""ui/setup_page.py — the Setup screen, with Streamlit's AppTest: every field with the source's value, the review and
the file preview, the data folder and its checkbox, saving and what the form does afterwards, when the form starts
fresh and when it keeps its values, and what it says when nothing can be saved.

Offline, under tmp_path (`ui_configs`: the configs folder, runs and data are temp dirs; the finished study's data folder
is one too). The launcher fails the test: the screen starts nothing.
"""
import re
from pathlib import Path

import pytest
import yaml
from streamlit.testing.v1 import AppTest

from chunkeval.ui import run_page, runner, setup, system_panel
from test_ui_system import make_world, net, procs, world  # noqa: F401  (fixtures: the system check's outside world)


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
                           launcher=never_launch, data_root=tmp_path / "data_root")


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
    assert run_page.NEW_DATA_NOTE in note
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
    assert "a data folder of its own, `data/<name>`" in data_note(at) and run_page.NEW_DATA_NOTE in data_note(at)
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
    assert [page["page_name"] for page in app._registered_pages.values()] == ["Setup", "Run", "Results"]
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
