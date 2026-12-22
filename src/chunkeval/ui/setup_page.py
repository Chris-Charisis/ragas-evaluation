"""The Setup screen: a form that starts from the selected experiment's settings and saves the changes as a new config,
`configs/<name>.yaml` (docs/ui.md). It only draws; what the fields make of the settings, what is checked and what is
written is in `setup.py`, which has no Streamlit in it. It starts nothing and takes no lock.

The form is a fragment, not an `st.form`: fields depend on each other and the review below follows every change. Its
widget keys carry what the form was made from (the experiment, a digest of its settings, a count of saves), so it
starts fresh after a save, on another experiment or when the file changed; the values are kept for the session, so a
half-filled form survives a visit to another screen.

Reads:  everything `setup` reads
Writes: through `setup.save` only
Used by: ui/app.py
"""
from __future__ import annotations

import math
import re
from typing import Any, Callable

import streamlit as st

from chunkeval.core import config
from chunkeval.ui import run_page, runner, selector, setup

PREFIX = "setup:"               # every widget key of the form starts with it
COUNTER = "setup_saves"         # how often the form was saved in this session
SAVED = "setup_saved"           # (experiment key, file) of the config just saved
DRAWN = "setup_drawn"           # (experiment key, digest of its settings) the form was last drawn for
# Characters Markdown reads as more than themselves.
_MARKDOWN = re.compile(r"([\\`*_{}\[\]<>#|~$])")
_NAMED = re.compile(r":(?=[A-Za-z0-9_+\-]+[:\[{])")          # `:smile:` and `:name[…]`, which no backslash stops


def page() -> None:
    """The page `app.py` registers."""
    render(run_page.default_services())


def render(svc: runner.Services) -> None:
    """The whole screen: the experiment selector, then the form."""
    st.title("Setup")
    experiments = runner.list_experiments(svc.configs_dir, svc.default_config)
    if not experiments:
        st.error(_md(f"No config in {config.shown_path(svc.configs_dir)}."))
        return
    experiment = selector.select(svc, experiments)
    if experiment.error:
        st.error(_md(f"{config.shown_path(experiment.path)} can't be loaded:"))
        st.code(experiment.error, language=None, wrap_lines=True)
        return
    _form(svc, experiment)


def _md(text: object) -> str:
    """Text the project didn't write, to show as it is where Markdown is read: on one line, its special characters
    escaped."""
    return _NAMED.sub(":\u200b", _MARKDOWN.sub(r"\\\1", " ".join(str(text).split())))


def _code(text: object) -> str:
    """The text as a code span, which shows everything in it literally."""
    text = " ".join(str(text).split())
    fence = "`" * (max((len(run) for run in re.findall("`+", text)), default=0) + 1)
    pad = " " if text.startswith("`") or text.endswith("`") else ""
    return f"{fence}{pad}{text}{pad}{fence}"


# --------------------------------------------------------------------------------------
# The fields
# --------------------------------------------------------------------------------------

class _Fields:
    """Draws the form's widgets, each starting with the source's value, and collects what they hold in `values`."""

    def __init__(self, source: setup.Source, prefix: str) -> None:
        self.source, self.prefix = source, prefix
        self.start = setup.defaults(source)
        self.values: dict[str, Any] = {}

    def key(self, name: str) -> str:
        return self.prefix + name

    def select(self, field: str, label: str, options: list, help: str,
               format_func: Callable[[Any], str] = str) -> Any:
        self.values[field] = st.selectbox(label, options, index=options.index(self.start[field]),
                                          format_func=format_func, key=self.key(field), help=help,
                                          persist_state="session")
        return self.values[field]

    def pills(self, field: str, label: str, options: list, help: str,
              format_func: Callable[[Any], str] = str) -> list:
        self.values[field] = st.pills(label, options, selection_mode="multi", default=self.start[field],
                                      format_func=format_func, key=self.key(field), help=help, wrap=True,
                                      persist_state="session")
        return self.values[field]

    def count(self, field: str, label: str, help: str, min_value: int = 1, max_value: int | None = None) -> None:
        self.values[field] = st.number_input(label, min_value=min_value, max_value=max_value,
                                             value=self.start[field], step=1, key=self.key(field), help=help,
                                             persist_state="session")

    def number(self, field: str, label: str, help: str, step: float, max_value: float | None = None,
               disabled: bool = False) -> None:
        start = float(self.start[field])
        self.values[field] = st.number_input(label, min_value=0.0, max_value=max_value,
                                             value=start if math.isfinite(start) else None, step=step, format="%g",
                                             key=self.key(field), help=help, disabled=disabled,
                                             persist_state="session")

    def model(self, field: str, label: str, options: list[str], current: str | None, help: str,
              key: str | None = None) -> None:
        """A model by name: one of `options`, or one that is typed."""
        typed = st.session_state.get(self.key(key or field))
        if typed and typed not in options:          # a typed name stays in the list
            options = [*options, typed]
        value = st.selectbox(label, options, index=options.index(current) if current in options else None,
                             accept_new_options=True, placeholder="Choose or type a model",
                             key=self.key(key or field), help=help, persist_state="session")
        self.values[field] = value or ""


def _documents(f: _Fields) -> None:
    st.subheader("Documents")
    st.caption("The documents must be in English.")
    included = []
    columns = st.columns(2)
    for index, (name, folder) in enumerate(f.source.cfg.paths.corpora.items()):
        with columns[index % 2]:
            if st.checkbox(_md(name), value=True, key=f.key(f"corpus:{name}"), persist_state="session",
                           help="Ticked: this collection is part of the new experiment."):
                included.append(name)
            count = setup.pdf_count(folder)
            found = "there is no such folder on this computer" if count is None else f"{count} PDFs"
            st.text(f"{config.shown_path(folder)}: {found}")
    f.values["corpora"] = included

    st.markdown("**Add a collection of documents** (leave empty to add none)")
    rules = setup.body_rules(f.source)
    name, folder, rule = st.columns(3, vertical_alignment="bottom")
    with name:
        f.values["add_name"] = st.text_input("Name of the collection", key=f.key("add_name"), persist_state="session",
                                             help="Starts with a letter; letters, digits and _ only. It becomes part "
                                                  "of file and collection names.")
    with folder:
        f.values["add_folder"] = st.text_input("Folder with its PDFs", key=f.key("add_folder"),
                                               persist_state="session",
                                               help="On this computer: relative to the repo, absolute, or with ~. "
                                                    "The PDFs right in it are taken.")
    with rule:
        chosen = st.selectbox("Part of each document to keep", ["", *rules], key=f.key("add_rule"),
                              format_func=lambda r: f"As {r}: {rules[r]}" if r else "Everything",
                              persist_state="session",
                              help="The rules of default.yaml. Everything keeps the whole text.")
    f.values["add_rule"] = chosen or None


def _chunking(f: _Fields) -> None:
    st.subheader("Chunking")
    methods_column, overlap_column = st.columns(2)
    with methods_column:
        methods = f.pills("methods", "Chunking methods", list(setup.METHODS), format_func=setup.METHOD_NAMES.get,
                          help="Fixed-size: windows of about the target length. Sentence: whole sentences. Section: "
                               "along the document's headings. Each runs with every overlap chosen.")
    with overlap_column:
        overlap = f.pills("overlap", "Overlap", list(setup.OVERLAPS), format_func=setup.OVERLAP_NAMES.get,
                          help="Whether neighbouring chunks share text.")
    first, second = st.columns(2)
    with first:
        f.count("target_tokens", "Target tokens", "The size a chunk aims for, counted by the size tokenizer.")
        f.number("overlap_ratio", "Overlap ratio", "The share of the target that neighbouring chunks share, with "
                                                   "overlap.", step=0.01, max_value=1.0)
    with second:
        f.count("max_tokens", "Maximum tokens", "No chunk is longer than this.")
        f.count("min_section_tokens", "Minimum section tokens", "Section chunking merges smaller sibling sections.",
                min_value=0)
    options = setup.baseline_options(methods, overlap)
    if options:
        # Kept apart from the widget, which shows another setup while the chosen one isn't an option.
        shown, chosen = f.key("baseline"), f.key("baseline_chosen")
        st.session_state[shown] = setup.keep_baseline(st.session_state.get(chosen), f.start["baseline"], options)

        def remember() -> None:
            st.session_state[chosen] = st.session_state[shown]

        f.values["baseline"] = st.selectbox("Setup everything is compared with", options, key=shown,
                                            format_func=setup.setup_label, persist_state="session",
                                            on_change=remember,
                                            help="The report shows every setup's difference from this one.")
    else:
        f.values["baseline"] = f.start["baseline"]
        st.caption("Choose a chunking method and an overlap setting to pick the setup everything is compared with.")


def _models(f: _Fields, configs: list) -> None:
    st.subheader("Models")
    models = f.source.cfg.embedding.models

    def embedder(name: str) -> str:
        return f"{name} ({models[name].model_id})"

    primary = f.select("primary", "Primary embedder", list(models), format_func=embedder,
                       help="Its results are answered and judged.")
    others = [m for m in models if m != primary]
    # Kept apart from the widget, which can't show the primary: a choice the primary hides is still chosen.
    shown, chosen = f.key("secondary"), f.key("secondary_chosen")
    st.session_state[shown] = [m for m in st.session_state.get(chosen, f.start["secondary"]) if m in others]

    def remember() -> None:
        hidden = [m for m in st.session_state.get(chosen, f.start["secondary"]) if m == primary]
        st.session_state[chosen] = [*st.session_state[shown], *hidden]

    f.values["secondary"] = st.multiselect("Embedders to compare with", others, key=shown, format_func=embedder,
                                           wrap=True, persist_state="session", on_change=remember,
                                           help="Used for the retrieval metrics only.")

    helps = {"qa_generator": "Writes the questions and their reference answers.",
             "qa_critic": "Scores each question. A model of another family than the generator's is better.",
             "rag_generator": "Answers each question from the retrieved chunks."}
    for role, name in setup.LOCAL_ROLES.items():
        model = getattr(f.source.cfg.llm, role)
        st.markdown(f"**{name}**")
        if model.provider != "ollama":
            st.error(_md(f"{f.source.name} runs it on {model.provider}, which may be paid. Only the judge may be "
                         "paid, so nothing can be saved from this experiment."))
        f.model(f"{role}_model", "Model", setup.model_options(configs, "ollama", model.model), model.model,
                f"{helps[role]} Runs on Ollama.")
        temperature, maximum, effort = st.columns(3, vertical_alignment="bottom")
        with temperature:
            f.number(f"{role}_temperature", "Temperature", "0 gives the most repeatable output.", step=0.1,
                     max_value=2.0)
        with maximum:
            key = f.key(f"{role}_max_tokens")
            st.session_state.setdefault(key, model.max_tokens)          # no `value`, so that it can be emptied
            f.values[f"{role}_max_tokens"] = st.number_input("Maximum tokens", min_value=1, value=None, step=1,
                                                             key=key, persist_state="session",
                                                             help="The longest reply. Empty: no limit.")
        with effort:
            f.select(f"{role}_effort", "Reasoning effort", list(setup.EFFORTS),
                     help="'not sent' leaves the setting out. 'none' turns thinking off in models such as Qwen and "
                          "Gemma.")

    st.markdown("**Judge**")
    first, second = st.columns(2)
    judge = f.source.cfg.llm.judge
    with first:
        provider = f.select("judge_provider", "Where it runs", list(setup.PROVIDERS),
                            format_func=setup.PROVIDERS.get,
                            help="OpenAI is paid for each call that isn't cached; a run asks you to confirm the price "
                                 "first.")
        f.number("judge_temperature", "Temperature", "0 gives the most repeatable scores.", step=0.1, max_value=2.0)
    with second:
        current = judge.model if provider == judge.provider else None
        f.model("judge_model", "Model", setup.model_options(configs, provider, current), current,
                "Scores the answers.", key=f"judge_model:{provider}")       # each provider its own choice
        f.select("judge_effort", "Reasoning effort", list(setup.EFFORTS),
                 help="A model that doesn't reason must have 'not sent': OpenAI rejects it otherwise.")


def _questions(f: _Fields) -> None:
    st.subheader("Questions")

    def row() -> list:
        return st.columns(3, vertical_alignment="bottom")

    first, second, third = row()
    with first:
        f.count("docs_per_corpus", "Documents per collection", "How many documents questions are made from.")
    with second:
        f.count("max_questions_per_doc", "Questions per document", "Passages asked per document, before filtering "
                                                                   "drops some.")
    with third:
        f.number("two_span_ratio", "Share of two-paragraph questions", "The share of passages that are two "
                                                                       "neighbouring paragraphs, and need both.",
                 step=0.05, max_value=1.0)
    first, second, third = row()
    with first:
        f.count("unit_min_tokens", "Passage minimum tokens", "Questions are written from passages of one section, at "
                                                             "least this long.")
    with second:
        f.count("unit_max_tokens", "Passage maximum tokens", "And at most this long.")
    with third:
        f.count("critic_min_score", "Critic's minimum score", "Every criterion of the critic must reach it, from 1 to "
                                                              "5.", max_value=5)
    first, second = st.columns([1, 2])
    with first:
        f.number("dedup_cosine_threshold", "Duplicate threshold", "Two questions more similar than this (cosine) "
                                                                  "count as duplicates.", step=0.01, max_value=1.0)
    with second:
        f.pills("question_types", "Question types", list(setup.QUESTION_TYPES), format_func=str.capitalize,
                help="The kinds of question the generator is asked for.")


def _retrieval(f: _Fields) -> None:
    st.subheader("Retrieval")
    first, second, third = st.columns(3)
    with first:
        mode = f.select("mode", "Search", list(setup.MODES), format_func=setup.MODES.get,
                        help="Dense: vectors only. Hybrid: keyword search (BM25) and vectors.")
        f.count("k_max", "k max", "Chunks retrieved once for each question; every k is cut from them.")
    with second:
        f.number("hybrid_alpha", "Alpha", "Hybrid only: 1 is vectors only, 0 keywords only.", step=0.05,
                 max_value=1.0, disabled=mode != "hybrid")
        if mode != "hybrid":                    # a value that can't be edited isn't a change
            f.values["hybrid_alpha"] = f.start["hybrid_alpha"]
        f.count("budget_tokens", "Token budget", "The setups are also compared at this much context.")
    with third:
        f.count("top_k", "Top k", "Chunks handed to the answer generator.")
        start = f.start["k_values"]
        f.values["k_values"] = st.multiselect("k values reported", sorted({*start, *setup.K_CHOICES}), default=start,
                                              accept_new_options=True, key=f.key("k_values"), format_func=str,
                                              wrap=True, persist_state="session",
                                              help="The retrieval metrics are reported at each. Type another number "
                                                   "to add it.")


def _budget(f: _Fields) -> None:
    st.subheader("Judge budget")
    first, second = st.columns(2)
    with first:
        f.count("sample_per_corpus", "Judged questions per collection", "How many questions of each collection the "
                                                                       "judge scores.")
    with second:
        f.number("max_cost_usd", "Cost cap (USD)", "`eval` refuses to start above this and stops asking once it is "
                                                   "spent.", step=1.0)
    model = f.values["judge_model"].strip()
    if f.values["judge_provider"] != "openai" or not model:
        return
    for column, field, recorded, kind in zip(st.columns(2), ("price_input", "price_output"),
                                             setup.price_of(f.source, model), ("input", "output")):
        with column:
            f.values[field] = st.number_input(
                f"Price per 1M {kind} tokens (USD)", min_value=0.0, value=recorded, step=0.1, format="%g",
                key=f.key(f"{field}:{model}"), persist_state="session",
                help=f"OpenAI's price of the judge model's {kind} tokens, for the estimate and the cap.")


# --------------------------------------------------------------------------------------
# The form, the review and the save button
# --------------------------------------------------------------------------------------

def _fresh(experiment: runner.Experiment, source: setup.Source) -> str:
    """The prefix of this form's widget keys. The values of any other form are dropped."""
    prefix = f"{PREFIX}{experiment.key}:{source.digest}:{st.session_state.get(COUNTER, 0)}:"
    for key in [k for k in st.session_state if str(k).startswith(PREFIX) and not str(k).startswith(prefix)]:
        del st.session_state[key]
    drawn = st.session_state.get(DRAWN)
    if drawn and drawn[0] == experiment.key and drawn[1] != source.digest:
        st.info(_md(f"{source.name} changed on disk, so the form starts again from it."))
    st.session_state[DRAWN] = (experiment.key, source.digest)
    return prefix


def _configs(svc: runner.Services) -> list:
    """Every config that loads, for the models they use."""
    found = []
    for experiment in runner.list_experiments(svc.configs_dir, svc.default_config):
        if not experiment.error:
            try:
                found.append(config.load_config(experiment.path))
            except Exception:           # changed since it was listed: it only offers model names
                pass
    return found


@st.fragment
def _form(svc: runner.Services, experiment: runner.Experiment) -> None:
    try:
        source = setup.load_source(svc.configs_dir, experiment.path)
    except setup.SetupError as e:
        st.error("The form can't be drawn:")
        st.code(str(e), language=None, wrap_lines=True)
        return
    f = _Fields(source, _fresh(experiment, source))
    st.caption(f"The form starts from the settings of {_code(source.name)}. Saving makes a new config in "
               f"{_code(config.shown_path(svc.configs_dir))}; no existing file is changed.")
    _documents(f)
    _chunking(f)
    _models(f, _configs(svc))
    _questions(f)
    _retrieval(f)
    _budget(f)
    _save(svc, experiment, f)


def _locked(planned: setup.Plan) -> str:
    """What the Run screen will lock for the new experiment, as sentences."""
    reasons: dict[str, list[str]] = {}
    for stage in runner.stages_shown():
        reason = runner.locked_reason(planned.cfg, stage)
        if reason:
            reasons.setdefault(reason, []).append(stage)
    return "".join(f" On the Run screen {', '.join(stages)} will be locked for it: {reason}."
                   for reason, stages in reasons.items())


def _data_folder(source: setup.Source, planned: setup.Plan, name: str) -> None:
    own = f"data/{name if runner.name_allowed(name) else setup.NAME_PLACEHOLDER}"
    if planned.builds:
        st.info(f"The new experiment gets a data folder of its own, {_code(own)}, because these settings decide what "
                f"is in the data folder: {_md('; '.join(setup.setting_names(planned.builds)))}. "
                f"{run_page.NEW_DATA_NOTE}")
    elif planned.own_data:
        st.info(f"The new experiment gets a data folder of its own, {_code(own)}. {run_page.NEW_DATA_NOTE}")
    elif planned.cfg is None:
        st.info("Which data folder it gets is decided once the problems below are fixed.")
    else:
        folder = planned.cfg.paths.data_dir
        missing = "" if folder.is_dir() else " That folder doesn't exist on this computer."
        st.info(f"It keeps the data folder of {_code(source.name)}: {_code(config.shown_path(folder))}."
                f"{missing}{_locked(planned)}")


def _changes(source: setup.Source, planned: setup.Plan) -> None:
    """Every setting that differs, with its value now and in the new experiment. As plain text, which wraps: a table
    cuts a long path or model name off at the right edge, and reads Markdown."""
    if not planned.changes:
        st.markdown(f"Nothing differs from {_code(source.name)} but the name.")
        return
    st.markdown(f"Settings that differ from {_code(source.name)}:")
    with st.container(border=True):
        for setting, now, new in planned.changes:
            st.text(f"{setting}\n    now: {now}\n    new: {new}")


def _save(svc: runner.Services, experiment: runner.Experiment, f: _Fields) -> None:
    source = f.source
    st.caption("Not on this form: the seed, parsing details, the fuzzy match threshold, the prompts, new embedding "
               "models and server settings. Anything else can be added to the saved file by hand: "
               + _code(f"{config.shown_path(svc.configs_dir)}/{_typed_name(f) or setup.NAME_PLACEHOLDER}.yaml"))
    st.subheader("Review")
    review, folder = st.container(), st.container()
    st.text_input("Name of the new experiment", key=f.key("name"), persist_state="session",
                  help=f"The run_id and the file name. It {runner.NAME_RULE}")
    name = _typed_name(f)
    own = False
    with folder:
        st.markdown("**Data folder**")
        if setup.plan(source, f.values).builds == []:          # nothing forces one: the user's choice
            own = st.checkbox("A data folder of its own", key=f.key("own_data"), persist_state="session",
                              help=run_page.NEW_DATA_NOTE)
    planned = setup.plan(source, f.values, name, own)
    with folder:
        _data_folder(source, planned, name)

    with review:
        _changes(source, planned)
        with st.expander("The file that would be saved"):
            st.code(planned.text, language="yaml", wrap_lines=True)

    saved = st.session_state.get(SAVED)
    if saved and saved[0] == experiment.key:
        st.success(f"Wrote {_code(saved[1])}. The Run screen starts its stages.")
    errors = st.container()
    clicked = st.button("Save as a new experiment", key=f.key("save"), type="primary")
    problems = list(planned.problems)
    if name or clicked:
        wrong = setup.name_problem(svc.configs_dir, source, name, planned.own_data, svc.data_root, planned.cfg,
                                   svc.default_config)
        if wrong:
            problems.append(wrong)
    if clicked and not problems:
        try:
            made = setup.save(svc.configs_dir, source, f.values, name, own, svc.data_root, svc.default_config)
        except setup.Refused as e:
            problems = e.problems
        except (runner.ExperimentError, OSError) as e:
            problems = [str(e)]
        else:
            key = runner.experiment_key(made, svc.configs_dir)
            st.session_state[COUNTER] = st.session_state.get(COUNTER, 0) + 1
            st.session_state[SAVED] = (key, config.shown_path(made))
            st.session_state["switch_to"] = key
            st.session_state["notice"] = None
            st.rerun(scope="app")
    with errors:
        for problem in problems:
            st.error(_md(problem))


def _typed_name(f: _Fields) -> str:
    return str(st.session_state.get(f.key("name")) or "").strip()
