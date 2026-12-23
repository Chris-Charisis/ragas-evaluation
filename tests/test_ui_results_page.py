"""ui/results_page.py — the Results screen, with Streamlit's AppTest: on a report that `analysis.run` wrote and on
hand-written ones (test_ui_results.py): no report, a config or a file that can't be read, a stale report, the metric and
the corpus, the two charts, the downloads, the full report behind its toggle, the experiment shared with the Run screen
through app.py, and that nothing under runs/ changes.

Offline, under tmp_path. `chunkeval status` is replaced by a fake, and the system panel's outside world by the fakes of
test_ui_system.py, so nothing starts a stage, a program or a request.
"""
import json
import os
from pathlib import Path

import pyarrow as pa
import pytest
import streamlit
import yaml
from streamlit.testing.v1 import AppTest

from chunkeval.analysis import plots, views
from chunkeval.ui import results, results_page, run_page, runner, system_panel
from test_analysis import report, reported  # noqa: F401  (a report of the real `analysis.run`, and its fixtures)
from test_answering import answers  # noqa: F401
from test_ragas_eval import evaluated  # noqa: F401
from test_retrieval import VARIANT, offline, stage  # noqa: F401
from test_ui_results import (BASE, OTHERS, RECORD, comparison, funnel_rows, generation_rows, point_latest,
                             retrieval_rows, write_report)
from test_ui_system import make_world, net, procs, world  # noqa: F401  (fixtures: the system check's outside world)


def page_script(services):
    from chunkeval.ui import results_page
    results_page.render(services)


def make_services(configs_dir, tmp_path):
    return runner.Services(runner.Registry(), configs_dir=configs_dir, prefix=["py", "-m", "chunkeval.cli"],
                           status_fetcher=lambda path: runner.StatusResult(None, "no status here"),
                           data_root=tmp_path / "data_root")


@pytest.fixture
def services(ui_configs, tmp_path):
    ui_configs.write()
    return make_services(ui_configs.configs_dir, tmp_path)


@pytest.fixture
def real(reported, tmp_path):
    """The report `analysis.run` wrote on the offline pipeline (run full_data-v1.0, 3 questions, one setup, which is
    the baseline), and services whose default.yaml is that run's config. Returns (cfg, report folder, services)."""
    out = report(reported)
    configs = tmp_path / "configs"
    configs.mkdir()
    settings = reported.model_dump(mode="json")
    settings["weaviate"]["namespace"] = ""          # the offline pipeline's collection names have none
    (configs / "default.yaml").write_text(yaml.safe_dump(settings), encoding="utf-8")
    return reported, out, make_services(configs, tmp_path)


def open_page(services):
    at = AppTest.from_function(page_script, args=(services,), default_timeout=30).run()
    assert not at.exception, at.exception
    return at


def shown(at):
    """Every text of the page, one string."""
    kinds = (at.title, at.subheader, at.text, at.markdown, at.caption, at.code, at.error, at.warning, at.info)
    return "\n".join(str(e.value) for kind in kinds for e in kind)


def warnings(at):
    return [w.value for w in at.main.warning]


def charts(at):
    """[(spec, data)] of the page's charts, in order: the differences', then the funnel's."""
    return [(json.loads(e.proto.spec), pa.ipc.open_stream(e.proto.datasets[0].data.data).read_pandas())
            for e in at.get("vega_lite_chart")]


def differences_table(at):
    """The static table; None when the page has none."""
    return next((t.value for t in at.table if "difference [CI]" in t.value.columns), None)


def funnel_table(at):
    return next(t.value for t in at.table if "answered unfaithful" in t.value.columns)


def drawn(spec):
    """What every mark of a chart takes, layer by layer: (mark, its own colour, its filter, {channel: what}). A field
    with a sort or a scale of its own has it next to it, but for x, whose scale the tests check apart."""
    def takes(name, channel):
        if name == "tooltip":
            return [(t["title"], t["field"], t.get("format")) for t in channel]
        what = next(channel[key] for key in ("field", "datum", "value") if key in channel)
        more = [channel[key] for key in ("sort", "scale") if key in channel and name != "x"]
        return (what, *more) if more else what

    return [(layer["mark"]["type"], layer["mark"].get("color"),
             [step["filter"] for step in layer.get("transform", [])],
             {name: takes(name, channel) for name, channel in layer["encoding"].items()}) for layer in spec["layer"]]


@pytest.fixture
def downloads(monkeypatch):
    """Records every download button: label -> (data, keyword arguments), the latest draw's."""
    drawn = {}
    button = streamlit.download_button

    def record(label, data=None, **kwargs):
        drawn[label if label != "Download CSV" else f"{label}:{kwargs['key']}"] = (data, kwargs)
        return button(label, data=data, **kwargs)

    monkeypatch.setattr(streamlit, "download_button", record)
    return drawn


def snapshot(root):
    """Names, contents, times and modes of everything under `root`, itself included."""
    if not root.exists():
        return {}
    found = {}
    for path in [root, *sorted(root.rglob("*"))]:
        info = path.lstat()
        content = os.readlink(path) if path.is_symlink() else path.read_bytes() if path.is_file() else None
        found[str(path)] = (content, info.st_mtime_ns, info.st_mode)
    return found


# --------------------------------------------------------------------------------------
# A report of the real stage
# --------------------------------------------------------------------------------------

def test_the_report_of_the_real_stage_is_read_without_a_complaint(real, downloads):
    """Every column the screen reads is in the tables `analysis.run` writes; its one setup gives no comparison."""
    cfg, out, services = real
    before = snapshot(cfg.paths.runs_dir), snapshot(cfg.paths.data_dir)
    at = open_page(services)
    text = shown(at)
    assert not at.error and "can't be" not in text and "is missing" not in text and "stale" not in text
    assert f"Report `{out.name}`, generated " in text
    assert any("Small question set" in w for w in warnings(at))
    assert "No comparisons: the report has no setup next to the baseline." in [t.value for t in at.text]
    corpus = at.radio(key="results:corpus")
    assert corpus.value == "papers" and corpus.options == ["Papers"]
    table = funnel_table(at)
    assert table["setup"].tolist() == [results.setup_name(VARIANT), "Gold passage"] and (table["rows"] == 3).all()
    assert len(charts(at)) == 1
    assert downloads["Download CSV:results:download:funnel"][0] == (out / "tables" / "failure_funnel.csv").read_bytes()

    at.toggle(key="results:full_report").set_value(True).run()
    assert not at.exception
    assert len(at.get("image")) == (out / "report.md").read_text(encoding="utf-8").count("\n![") > 0
    assert "image not shown" not in "\n".join(shown(at).split("## Files")[0].splitlines())
    assert any("## How to read this report" in m.value for m in at.markdown)
    assert downloads["Download report.md"][0] == (out / "report.md").read_bytes()
    assert (snapshot(cfg.paths.runs_dir), snapshot(cfg.paths.data_dir)) == before


def test_a_stale_report_says_why_and_an_up_to_date_one_says_nothing(real):
    cfg, out, services = real
    assert not any("stale" in w for w in warnings(open_page(services)))
    later = (out / "report.md").stat().st_mtime + 60
    os.utime(cfg.paths.data_dir / "qa" / "filtered.jsonl", (later, later))
    at = open_page(services)
    stale = next(w for w in warnings(at) if w.startswith("The report is stale:"))
    assert "filtered.jsonl" in stale and "run `chunkeval report`" in stale


# --------------------------------------------------------------------------------------
# No report, no config
# --------------------------------------------------------------------------------------

def test_without_a_report_one_line_says_to_run_it(services, ui_configs):
    at = open_page(services)
    assert [t.value for t in at.title] == ["Results"]
    assert len(at.info) == 1 and "doesn't exist. Run `report` on the Run screen." in at.info[0].value
    assert [s.key for s in at.selectbox] == ["experiment"] and not at.radio and not at.toggle and not at.dataframe
    assert not ui_configs.runs_dir.exists()


def test_without_a_report_of_the_finished_study_no_button_is_promised(services, ui_configs):
    ui_configs.write(run_id=runner.READ_ONLY_RUNS[0])
    at = open_page(services)
    assert len(at.info) == 1 and "isn't on this computer" in at.info[0].value
    assert "Run screen" not in at.info[0].value and not at.radio
    assert not ui_configs.runs_dir.exists()


def test_a_dangling_latest_says_the_folder_is_gone(services, ui_configs):
    reports = ui_configs.runs_dir / "exp-a" / "reports"
    reports.mkdir(parents=True)
    point_latest(reports, "20261012-000000")
    at = open_page(services)
    assert "points to a folder that is gone" in at.info[0].value and not at.radio


def test_a_config_that_cannot_be_loaded_shows_its_error(services, ui_configs):
    (ui_configs.configs_dir / "default.yaml").write_text("run_id: x\nnot_a_setting: 1\n", encoding="utf-8")
    at = open_page(services)
    assert any("can't be loaded" in e.value for e in at.error)
    assert any("not_a_setting" in c.value for c in at.code)
    assert not at.info and not at.radio and not at.subheader


# --------------------------------------------------------------------------------------
# The differences
# --------------------------------------------------------------------------------------

def test_the_differences_of_the_default_metric(services, ui_configs):
    write_report(ui_configs.runs_dir)
    at = open_page(services)
    text = shown(at)
    assert "generated 2026-10-12 23:38" in text and "852 questions" in [t.value for t in at.text]
    assert "**Difference from fixed-size, no overlap**" in [m.value for m in at.markdown]
    assert "95% bootstrap interval" in text and "below 0.05" in text and "(few documents)" in text
    metric = at.selectbox(key="results:metric")
    assert metric.value == "retrieval:span_recall:5"
    assert "Span recall, equal context (1,300 tokens)" in metric.options
    corpus = at.radio(key="results:corpus")
    assert corpus.options == ["Papers", "Reports"] and corpus.value == "papers"
    table = differences_table(at)
    assert r"\+ / = / −" in table.columns                       # st.table reads Markdown: "+ " would be a bullet
    assert table["setup"].tolist() == ["Section, no overlap", "Section, overlap", "Sentence, overlap",
                                       "Fixed-size, overlap", "Sentence, no overlap"]
    assert table["difference [CI]"].tolist()[0] == "+0.060 [+0.040, +0.080]"
    spec, data = charts(at)[0]
    assert data["setup"].tolist() == table["setup"].tolist()
    assert data["label"].tolist()[0] == "+0.060  higher"
    assert data["label"].tolist()[-1] == "+0.024  no difference shown"
    assert spec["height"] == {"step": results_page.ROW_HEIGHT}
    assert dict(zip(data["setup"], data["colour"]))["Fixed-size, overlap"] == plots.METHOD_HUES[0]
    assert spec["layer"][0]["encoding"]["tooltip"]
    assert not at.info                                              # not a pilot


def test_every_channel_of_the_differences_chart_takes_its_column(services, ui_configs):
    """What the chart is given, and which column of it each channel and tooltip field of each mark takes."""
    write_report(ui_configs.runs_dir, retrieval=[
        {**comparison("fixed-size_overlap", 0.01, n=600), "p_holm": 0.6},
        {**comparison("sentence_no_overlap", -0.05, low=-0.09, high=-0.02, verdict="lower", n=700), "p_holm": 0.02},
        comparison("section_overlap", 0.1, low=0.07, high=0.15, verdict="higher", few_docs=True, n=800)])
    spec, data = charts(open_page(services))[0]

    hues = plots.METHOD_HUES
    assert data.to_dict("records") == [
        {"setup": "Section, overlap", "diff": 0.1, "low": 0.07, "high": 0.15, "colour": hues[2], "opacity": 1.0,
         "label": "+0.100  higher (few documents)", "n": 800, "p_holm": 0.004, "verdict": "higher"},
        {"setup": "Fixed-size, overlap", "diff": 0.01, "low": -0.01, "high": 0.03, "colour": hues[0], "opacity": 1.0,
         "label": "+0.010  no difference shown", "n": 600, "p_holm": 0.6, "verdict": "no difference shown"},
        {"setup": "Sentence, no overlap", "diff": -0.05, "low": -0.09, "high": -0.02, "colour": hues[1],
         "opacity": results.LIGHTER, "label": "-0.050  lower", "n": 700, "p_holm": 0.02, "verdict": "lower"}]

    ink = results_page.TEXT[False]
    y = ("setup", ["Section, overlap", "Fixed-size, overlap", "Sentence, no overlap"])
    tooltip = [("setup", "setup", None), ("difference", "diff", "+.5~g"), ("interval, low", "low", "+.5~g"),
               ("interval, high", "high", "+.5~g"), ("questions", "n", None), ("p (Holm)", "p_holm", ".5~g"),
               ("verdict", "verdict", None)]
    text_at = spec["layer"][-1]["encoding"]["x"]["value"]
    assert drawn(spec) == [
        ("bar", None, [], {"y": y, "x": "diff", "x2": 0, "color": ("colour", None), "opacity": ("opacity", None),
                           "tooltip": tooltip}),
        ("rule", ink, [], {"y": y, "x": "low", "x2": "high", "tooltip": tooltip}),
        ("tick", ink, [], {"y": y, "x": "low", "tooltip": tooltip}),
        ("tick", ink, [], {"y": y, "x": "high", "tooltip": tooltip}),
        ("rule", ink, [], {"x": 0}),
        ("text", ink, [], {"y": y, "x": text_at, "text": "label"})]
    # one scale for every mark: it holds 0 and both ends of every interval, and the values stand right of its end
    scale = spec["layer"][0]["encoding"]["x"]["scale"]
    assert scale["domain"][0] < -0.09 and scale["domain"][1] > 0.15
    end = int(scale["range"][1]["expr"].removeprefix("width - "))
    assert scale["range"][0] == 0 and text_at == {"expr": f"width - {end - 12}"}


def test_both_charts_say_in_words_what_they_show(services, ui_configs):
    write_report(ui_configs.runs_dir)
    at = open_page(services)
    differences, funnel = [e.proto.alt for e in at.get("vega_lite_chart")]
    assert differences.startswith("Span recall, top 5, papers corpus: difference from fixed-size, no overlap. "
                                  "Section, no overlap: +0.060 higher; Section, overlap: +0.059 higher; ")
    assert funnel.startswith("Where the answers end up, papers corpus: the share of each setup's answers per outcome. "
                             f"Fixed-size, no overlap: {views.OUTCOMES['correct']} 60.0%; ")
    assert "Gold passage: " in funnel and "98.0%" in funnel
    at.radio(key="results:corpus").set_value("reports").run()
    differences, funnel = [e.proto.alt for e in at.get("vega_lite_chart")]
    assert "reports corpus" in differences and "+0.030 higher" in differences and "reports corpus" in funnel


def test_context_tokens_have_no_decimals_in_the_table_either(services, ui_configs):
    write_report(ui_configs.runs_dir)
    at = open_page(services)
    at.selectbox(key="results:metric").select("retrieval:context_tokens:5").run()
    assert differences_table(at)["difference [CI]"].tolist()[0] == "+60 [+60, +60]"


@pytest.mark.parametrize("broken", ["difference_bars", "difference_table", "corpora"])
def test_a_differences_section_that_fails_leaves_the_funnel_and_says_nothing_false(services, ui_configs, monkeypatch,
                                                                                   broken):
    """After the corpus is chosen (the first two) and before there is a corpus radio (the last)."""
    write_report(ui_configs.runs_dir)

    def fail(*args, **kwargs):
        raise KeyError("boom")

    monkeypatch.setattr(results, broken, fail)
    at = open_page(services)
    assert [w for w in warnings(at) if "can't be shown" in w and "boom" in w] != []
    assert sum("can't be shown" in w for w in warnings(at)) == 1
    assert "has no rows" not in shown(at)
    assert len(funnel_table(at)) == 7
    assert at.radio(key="results:corpus").value == "papers"
    at.radio(key="results:corpus").set_value("reports").run()
    assert not at.exception and "has no rows" not in shown(at)
    assert "reports corpus" in at.get("vega_lite_chart")[-1].proto.alt


def test_the_first_corpus_is_the_files_first_not_the_one_with_the_largest_difference(services, ui_configs):
    write_report(ui_configs.runs_dir, retrieval=[comparison("section_overlap", 0.01, corpus="papers"),
                                                 comparison("section_overlap", 0.9, corpus="reports")])
    at = open_page(services)
    assert at.radio(key="results:corpus").options == ["Papers", "Reports"]
    assert at.radio(key="results:corpus").value == "papers"


def test_changing_the_metric_and_the_corpus_changes_the_numbers(services, ui_configs, downloads):
    folder = write_report(ui_configs.runs_dir)
    at = open_page(services)
    at.radio(key="results:corpus").set_value("reports").run()
    assert differences_table(at)["difference [CI]"].tolist()[0] == "+0.030 [+0.010, +0.050]"
    assert "904 questions" in [t.value for t in at.text]

    at.selectbox(key="results:metric").select("generation:fc_recall:").run()
    assert not at.exception
    assert at.radio(key="results:corpus").value == "reports"        # the corpus is kept
    assert differences_table(at)["setup"].tolist()[0] == "Sentence, no overlap"
    assert differences_table(at)["difference [CI]"].tolist()[0] == "-0.024 [-0.044, -0.004]"
    assert charts(at)[0][1]["diff"].tolist()[0] == pytest.approx(-0.024)
    assert "500 questions" in [t.value for t in at.text]
    data, kwargs = downloads["Download CSV:results:download:differences"]
    assert data == (folder / "tables" / "generation_vs_baseline.csv").read_bytes()
    assert kwargs["on_click"] == "ignore" and kwargs["file_name"] == "generation_vs_baseline.csv"

    at.selectbox(key="results:metric").select("retrieval:context_tokens:5").run()
    assert charts(at)[0][1]["label"].tolist()[0] == "+30  higher"
    assert "Higher isn't better" in shown(at)
    assert downloads["Download CSV:results:download:differences"][0] == (
        folder / "tables" / "retrieval_vs_baseline.csv").read_bytes()


def test_a_setup_with_every_pair_dropped_has_no_bar_and_is_in_the_table(services, ui_configs):
    nan = float("nan")
    write_report(ui_configs.runs_dir, retrieval=[comparison("sentence_overlap", nan, low=nan, high=nan, n=0),
                                                 comparison("section_overlap", 0.1)])
    at = open_page(services)
    assert charts(at)[0][1]["setup"].tolist() == ["Section, overlap"]
    assert differences_table(at)["setup"].tolist() == ["Section, overlap", "Sentence, overlap"]
    assert "0–852 questions" in [t.value for t in at.text]


def test_a_report_without_the_generation_tables(services, ui_configs):
    write_report(ui_configs.runs_dir, generation=False, funnel=False)
    at = open_page(services)
    assert all(key.startswith("retrieval:") for key in [at.selectbox(key="results:metric").value])
    assert not any("fc_recall" in option for option in at.selectbox(key="results:metric").options)
    text = shown(at)
    assert any(c.value.startswith("No generation metrics:") and "generation_vs_baseline.csv" in c.value
               for c in at.caption)
    assert "tables/failure_funnel.csv isn't in this report: it needs `eval`." in [c.value for c in at.caption]
    assert not any("generation" in w or "funnel" in w for w in warnings(at))       # an absence, not a problem
    assert len(charts(at)) == 1 and "Full report" in text


def test_a_missing_table_costs_its_own_section_one_line(services, ui_configs):
    folder = write_report(ui_configs.runs_dir)
    (folder / "tables" / "retrieval_vs_baseline.csv").unlink()
    at = open_page(services)
    assert sum("retrieval_vs_baseline.csv is missing" in w for w in warnings(at)) == 1
    assert at.selectbox(key="results:metric").value == "generation:fc_recall:"
    assert len(charts(at)) == 2 and len(funnel_table(at)) == 7 and at.selectbox(key="results:table")


def test_broken_files_cost_their_sections_one_line_each(services, ui_configs):
    folder = write_report(ui_configs.runs_dir)
    (folder / "tables" / "failure_funnel.csv").write_text("corpus,setup\npapers,x\n", encoding="utf-8")
    (folder / "run_record.json").write_text("{half", encoding="utf-8")
    at = open_page(services)
    assert sum("failure_funnel.csv can't be read" in w for w in warnings(at)) == 1
    assert sum("run_record.json can't be read" in w for w in warnings(at)) == 1
    assert len(charts(at)) == 1 and differences_table(at) is not None
    assert "Span recall, equal context" in at.selectbox(key="results:metric").options
    assert f"Report `{folder.name}`, in " in shown(at)


def test_a_report_with_the_baseline_alone_still_shows_the_funnel_by_corpus(services, ui_configs):
    write_report(ui_configs.runs_dir, retrieval=[], generation=[])
    at = open_page(services)
    assert [s.key for s in at.selectbox] == ["experiment", "results:table"]
    assert at.radio(key="results:corpus").options == ["Papers", "Reports"]
    at.radio(key="results:corpus").set_value("reports").run()
    assert not at.exception and len(funnel_table(at)) == 7


# --------------------------------------------------------------------------------------
# Where the answers end up
# --------------------------------------------------------------------------------------

def test_the_funnel_is_in_the_setups_order_with_its_counts_and_download(services, ui_configs, downloads):
    rows = funnel_rows()
    for row in rows:
        if row["corpus"] == "reports":
            row.update(correct=55, unsupported=5, correct_share=0.55, unsupported_share=0.05)
    folder = write_report(ui_configs.runs_dir, funnel=rows)
    at = open_page(services)
    names = [results.setup_name(s) for s in [BASE, *OTHERS, "gold_passage"]]
    table = funnel_table(at)
    assert table["setup"].tolist() == names and "unsupported" not in table and "error" not in table
    assert "abstained shown" in table and "abstained_shown" not in table
    spec, data = charts(at)[1]
    assert list(dict.fromkeys(data["setup"])) == names and spec["layer"][0]["encoding"]["y"]["sort"] == names
    assert spec["layer"][0]["encoding"]["color"]["scale"]["domain"] == list(views.OUTCOMES.values())[:6]
    assert spec["layer"][0]["encoding"]["color"]["scale"]["range"][0] == plots.OUTCOME_COLOURS["correct"]
    assert spec["layer"][0]["mark"]["strokeWidth"] == 2
    data_bytes, kwargs = downloads["Download CSV:results:download:funnel"]
    assert data_bytes == (folder / "tables" / "failure_funnel.csv").read_bytes() and kwargs["on_click"] == "ignore"
    at.radio(key="results:corpus").set_value("reports").run()
    assert funnel_table(at)["unsupported"].tolist()[:2] == [5, 5]


def test_every_channel_of_the_funnel_chart_takes_its_column(services, ui_configs):
    """What the chart is given, and which column of it each channel and tooltip field of each mark takes."""
    def row(setup, rows, **counts):
        counts = {**{outcome: 0 for outcome in views.OUTCOMES}, **counts}
        return {"corpus": "papers", "setup": setup, "rows": rows, **counts,
                **{f"{o}_share": c / rows for o, c in counts.items()}, "answered_unfaithful": 1}

    write_report(ui_configs.runs_dir, funnel=[row("section_overlap", 50, correct=40, abstained_shown=9, error=1),
                                              row(BASE, 200, correct=100, partial=60, wrong=40)])
    spec, data = charts(open_page(services))[1]

    colours = plots.OUTCOME_COLOURS
    def segment(setup, outcome, start, end, count, rows, label):
        position = list(views.OUTCOMES).index(outcome)
        return {"setup": setup, "outcome": views.OUTCOMES[outcome], "position": position,
                "start": pytest.approx(start), "end": pytest.approx(end), "middle": pytest.approx((start + end) / 2),
                "share": pytest.approx(end - start), "count": count, "rows": rows, "colour": colours[outcome],
                "ink": results.text_on(colours[outcome]), "label": label}

    base, section = "Fixed-size, no overlap", "Section, overlap"
    assert data.to_dict("records") == [
        segment(base, "correct", 0.0, 0.5, 100, 200, "50%"), segment(base, "partial", 0.5, 0.8, 60, 200, "30%"),
        segment(base, "wrong", 0.8, 1.0, 40, 200, "20%"), segment(section, "correct", 0.0, 0.8, 40, 50, "80%"),
        segment(section, "abstained_shown", 0.8, 0.98, 9, 50, "18%"), segment(section, "error", 0.98, 1.0, 1, 50, "")]

    y = ("setup", [base, section])
    occurring = ["correct", "partial", "wrong", "abstained_shown", "error"]
    colour = ("outcome", {"domain": [views.OUTCOMES[o] for o in occurring], "range": [colours[o] for o in occurring]})
    tooltip = [("setup", "setup", None), ("outcome", "outcome", None), ("questions", "count", None),
               ("of", "rows", None), ("share", "share", ".2%")]
    inks = list(dict.fromkeys(data["ink"]))
    assert len(inks) == 2
    assert drawn(spec) == [("bar", None, [], {"y": y, "x": "start", "x2": "end", "color": colour, "tooltip": tooltip}),
                           *[("text", ink, [f"(datum.ink === '{ink}')"],
                              {"y": y, "x": "middle", "text": "label", "tooltip": tooltip}) for ink in inks]]
    assert spec["layer"][0]["encoding"]["x"]["scale"] == {"domain": [0, 1]}
    lines = {views.OUTCOMES[o]: results_page.legend_lines(views.OUTCOMES[o]) for o in occurring}
    assert spec["layer"][0]["encoding"]["color"]["legend"]["labelExpr"] == f"{json.dumps(lines)}[datum.label]"


def test_the_funnels_counts_are_all_in_a_static_table_and_each_column_is_explained(services, ui_configs):
    rows = funnel_rows()
    for row in rows:
        row.update({outcome: 1 for outcome in views.OUTCOMES})          # every outcome occurs
    write_report(ui_configs.runs_dir, funnel=rows)
    at = open_page(services)
    table = funnel_table(at)
    assert list(table.columns) == ["setup", "rows", *[o.replace("_", " ") for o in views.OUTCOMES],
                                   "answered unfaithful"]
    assert not at.dataframe                                             # it would scroll columns out of sight
    holds = next(c.value for c in at.caption if "**answered unfaithful**" in c.value).splitlines()
    assert holds == [f"- **{o.replace('_', ' ')}**: {text}" for o, text in views.OUTCOMES.items()] + [
        "- **answered unfaithful**: answered questions with a statement the passages don't support"]


def test_setups_that_cannot_be_ordered_are_all_shown_and_nothing_false_is_said(services, ui_configs, monkeypatch):
    write_report(ui_configs.runs_dir)

    def fail(*args, **kwargs):
        raise KeyError("boom")

    monkeypatch.setattr(results, "setup_order", fail)
    at = open_page(services)
    [line] = [w for w in warnings(at) if "boom" in w]
    assert line.startswith("The setups are in the order of the files")
    assert "has no rows" not in shown(at) and not any("can't be shown" in w for w in warnings(at))
    assert len(funnel_table(at)) == 7 and len(differences_table(at)) == 5 and len(charts(at)) == 2


def test_dark_theme_takes_the_dark_colours(services, ui_configs, monkeypatch):
    write_report(ui_configs.runs_dir)
    monkeypatch.setattr(results_page, "_dark", lambda: True)
    (_, bars), (spec, _) = charts(open_page(services))
    assert dict(zip(bars["setup"], bars["colour"]))["Section, overlap"] == results.DARK_HUES[2]
    assert spec["layer"][0]["encoding"]["color"]["scale"]["range"][0] == "#b7d3f6"
    assert spec["layer"][0]["mark"]["stroke"] == results_page.SURFACE[True]


def test_a_pilot_is_said_next_to_the_generation_metrics_and_the_funnel(services, ui_configs):
    record = {**RECORD, "ragas_sample": "eval --pilot 5", "corpora": {"papers": {"ragas_questions": 5}}}
    write_report(ui_configs.runs_dir, record=record)
    at = open_page(services)
    note = "These scores come from a pilot (`eval --pilot 5`): 5 questions of the papers corpus."
    assert [i.value for i in at.info] == [note]                     # span recall: only the funnel's
    at.selectbox(key="results:metric").select("generation:fc_recall:").run()
    assert [i.value for i in at.info] == [note, note]


# --------------------------------------------------------------------------------------
# One report per draw, the full report, the tables
# --------------------------------------------------------------------------------------

def test_a_latest_swapped_while_the_page_draws_changes_nothing_on_it(services, ui_configs, monkeypatch, downloads):
    first = write_report(ui_configs.runs_dir)
    other = write_report(ui_configs.runs_dir, name="20261013-000000", link=False, text="> the second report\n",
                         retrieval=[comparison("section_overlap", 0.9)], generation=False, funnel=False)
    (other / "tables" / "only_in_the_second.csv").write_text("a\n1\n", encoding="utf-8")
    differences = results.Report.differences

    def swap_then_read(self, side):
        table = differences(self, side)
        point_latest(ui_configs.runs_dir / "exp-a" / "reports", other.name)
        return table

    monkeypatch.setattr(results.Report, "differences", swap_then_read)
    at = open_page(services)
    text = shown(at)
    assert f"Report `{first.name}`" in text and "the second report" not in text
    assert any("Small question set" in w for w in warnings(at))
    assert differences_table(at)["difference [CI]"].tolist()[0] == "+0.060 [+0.040, +0.080]"
    assert at.selectbox(key="results:metric").value == "retrieval:span_recall:5"
    assert len(funnel_table(at)) == 7
    assert "tables/only_in_the_second.csv" not in at.selectbox(key="results:table").options
    assert downloads["Download CSV:results:download:differences"][0] == (
        first / "tables" / "retrieval_vs_baseline.csv").read_bytes()


def test_the_full_report_is_not_read_while_the_toggle_is_off(services, ui_configs, monkeypatch, downloads):
    folder = write_report(ui_configs.runs_dir)
    reads, parts = [], []
    text, split = results.Report.text, results.report_parts
    monkeypatch.setattr(results.Report, "text", lambda self: reads.append(1) or text(self))
    monkeypatch.setattr(results, "report_parts", lambda *a: parts.append(1) or split(*a))
    at = open_page(services)
    toggle = at.toggle(key="results:full_report")
    assert toggle.value is False and reads == [] and parts == [] and not at.get("image")
    assert "Download report.md" not in downloads and "The judge costs" not in shown(at)
    toggle.set_value(True).run()
    assert not at.exception and reads == [1] and len(at.get("image")) == 1
    assert any(r"The judge costs \$8.77, about \~5 winners, and the `tables/x.csv` file." in m.value
               for m in at.markdown)
    data, kwargs = downloads["Download report.md"]
    assert data == (folder / "report.md").read_bytes() and kwargs["on_click"] == "ignore"


def test_a_figure_has_the_alt_text_of_report_md_and_a_relative_link_is_its_text(services, ui_configs):
    write_report(ui_configs.runs_dir, text="> Small: see [cases.md](cases.md).\n\n## How to read this report\n\n"
                                           "![span metrics per setup](figures/retrieval_top_k.png)\n\n"
                                           "Read [cases.md](cases.md) and [Ragas](https://docs.ragas.io).\n")
    at = open_page(services)
    assert "Small: see cases.md." in warnings(at)[0]
    at.toggle(key="results:full_report").set_value(True).run()
    [image] = at.get("image")
    assert [i.alt for i in image.proto.imgs] == ["span metrics per setup"]
    assert "Read cases.md and [Ragas](https://docs.ragas.io)." in [m.value.strip() for m in at.markdown][-1]


def test_an_image_that_cannot_be_drawn_is_its_alt_text_with_a_note(services, ui_configs):
    folder = write_report(ui_configs.runs_dir, text="![gone](figures/no.png)\n\n![broken](figures/broken.png)\n")
    (folder / "figures" / "broken.png").write_text("not a png", encoding="utf-8")
    at = open_page(services)
    at.toggle(key="results:full_report").set_value(True).run()
    assert not at.exception and not at.get("image")
    captions = [c.value for c in at.caption]
    assert "gone (image figures/no.png not shown: the file is missing)" in captions
    assert any(c.startswith("broken (image not shown:") for c in captions)


def test_any_table_can_be_downloaded_and_only_the_chosen_one_is_read(services, ui_configs, monkeypatch, downloads):
    folder = write_report(ui_configs.runs_dir)
    (folder / "tables" / "audit.csv").write_bytes(b"question_id\r\nq1\r\n")
    read = []
    data = results.Report.data
    monkeypatch.setattr(results.Report, "data", lambda self, name: read.append(name) or data(self, name))
    at = open_page(services)
    box = at.selectbox(key="results:table")
    assert box.value == "tables/audit.csv" and "secondary/evidence_rank.csv" in box.options
    assert "tables/generation_vs_baseline.csv" not in read
    assert downloads["Download the table"][0] == b"question_id\r\nq1\r\n"
    read.clear()
    box.select("secondary/evidence_rank.csv").run()
    assert "tables/audit.csv" not in read and "secondary/evidence_rank.csv" in read
    bytes_, kwargs = downloads["Download the table"]
    assert bytes_ == (folder / "secondary" / "evidence_rank.csv").read_bytes()
    assert kwargs["on_click"] == "ignore" and kwargs["file_name"] == "evidence_rank.csv"


@pytest.mark.parametrize("run_id", ["exp-a", runner.READ_ONLY_RUNS[0]])
def test_nothing_under_runs_or_data_changes(ui_configs, tmp_path, run_id):
    ui_configs.write(run_id=run_id)
    ui_configs.write("other", run_id="exp-other")
    services = make_services(ui_configs.configs_dir, tmp_path)
    write_report(ui_configs.runs_dir, run_id)
    before = snapshot(ui_configs.runs_dir)
    at = open_page(services)
    for option in at.selectbox(key="results:metric").options:
        ids = {results.metric_label(m, RECORD): m.id for m in
               results.metrics({"retrieval": _frame(retrieval_rows()), "generation": _frame(generation_rows())})}
        at.selectbox(key="results:metric").select(ids[option]).run()
        assert not at.exception
    at.radio(key="results:corpus").set_value("reports").run()
    at.toggle(key="results:full_report").set_value(True).run()
    for name in at.selectbox(key="results:table").options:
        at.selectbox(key="results:table").select(name).run()
    at.selectbox(key="experiment").select("other.yaml").run()
    at.selectbox(key="experiment").select("default.yaml").run()
    assert not at.exception
    assert snapshot(ui_configs.runs_dir) == before and not (tmp_path / "data").exists()


def _frame(rows):
    import pandas as pd
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------
# app.py: two pages, one experiment
# --------------------------------------------------------------------------------------

@pytest.fixture
def app(ui_configs, services, world, monkeypatch):
    """app.py with its two pages, on a config that has a report (default.yaml) and one that has another (other.yaml)."""
    ui_configs.write("other", run_id="exp-b")
    write_report(ui_configs.runs_dir)
    write_report(ui_configs.runs_dir, "exp-b", name="20261014-000000")
    monkeypatch.setattr(run_page, "default_services", lambda: services)
    monkeypatch.setattr(system_panel, "default_world", lambda: world)
    at = AppTest.from_file(str(Path(run_page.__file__).with_name("app.py")), default_timeout=30).run()
    assert not at.exception, at.exception
    return at


def go_to(at, title):
    """What a click in the navigation does: the other page's run, with the query parameters cleared. AppTest's
    `switch_page` takes files only, and these pages are functions."""
    at._page_hash = next(h for h, page in at._registered_pages.items() if page["page_name"] == title)
    at.query_params = {}
    at.run()
    assert not at.exception, at.exception
    assert [t.value for t in at.title] == [title]
    return at


def checked_against(at):
    return next(c.value for c in at.sidebar.caption if c.value.startswith("Checked against"))


def test_app_py_registers_the_pages_and_starts_on_run(app):
    assert [page["page_name"] for page in app._registered_pages.values()] == ["Setup", "Run", "Questions", "Results"]
    assert [t.value for t in app.title] == ["Run"]


def test_results_links_to_the_questions_of_the_same_experiment(app):
    app.selectbox(key="experiment").select("other.yaml").run()
    go_to(app, "Results")
    [link] = app.main.get("page_link")
    questions = next(h for h, page in app._registered_pages.items() if page["page_name"] == "Questions")
    assert (link.proto.label, link.proto.page, link.proto.page_script_hash) == \
        ("See the questions", "questions", questions)
    assert link.proto.query_string == "config=other.yaml" and not link.proto.external
    # Below the caption that names the report.
    kinds = [e.type for e in app.main]
    assert kinds.index("page_link") == kinds.index("caption") + 1
    assert app.main.caption[0].value.startswith("Report `20261014-000000`")
    app._page_hash = link.proto.page_script_hash                    # what a click does
    app.run()
    assert not app.exception and [t.value for t in app.title] == ["Questions"]
    assert app.selectbox(key="experiment").value == "other.yaml"


def test_the_experiment_is_shared_between_the_screens_in_both_directions(app):
    app.selectbox(key="experiment").select("other.yaml").run()
    go_to(app, "Results")
    assert app.selectbox(key="experiment").value == "other.yaml"
    assert app.query_params["config"] == "other.yaml" and "20261014-000000" in shown(app)
    assert checked_against(app) == "Checked against run exp-b (other.yaml)."

    app.selectbox(key="experiment").select("default.yaml").run()      # chosen on Results
    assert checked_against(app) == "Checked against run exp-a (default.yaml)."
    go_to(app, "Run")
    assert app.selectbox(key="experiment").value == "default.yaml"
    assert checked_against(app) == "Checked against run exp-a (default.yaml)."
    assert "run:default.yaml:parse" in [b.key for b in app.button]

    app.selectbox(key="experiment").select("other.yaml").run()
    go_to(app, "Results")
    go_to(app, "Run")
    assert app.selectbox(key="experiment").value == "other.yaml"


def test_the_panel_follows_the_kept_choice_when_a_page_change_dropped_the_selectors(ui_configs, services, world):
    """The panel is drawn before the page, so it can't wait for the selector to take the kept choice back."""
    def panel(services, world):
        import streamlit as st
        from chunkeval.ui import system_panel
        with st.sidebar:
            system_panel.render(services, world)

    ui_configs.write("other", run_id="exp-b")
    at = AppTest.from_function(panel, args=(services, world), default_timeout=30)
    at.session_state["experiment_kept"] = "other.yaml"
    at.run()
    assert checked_against(at) == "Checked against run exp-b (other.yaml)."
    at.session_state["experiment"] = "default.yaml"                     # the selector's own key counts first
    at.run()
    assert checked_against(at) == "Checked against run exp-a (default.yaml)."


def test_the_choice_outlives_a_run_that_does_not_draw_the_selector(ui_configs, services):
    """Streamlit drops a widget's state at the end of a run that doesn't draw it: only the kept key holds it then."""
    def screens(services):
        import streamlit as st
        from chunkeval.ui import results_page, run_page
        screen = st.session_state.get("screen", "run")
        if screen != "none":
            {"run": run_page, "results": results_page}[screen].render(services)

    ui_configs.write("other", run_id="exp-b")
    at = AppTest.from_function(screens, args=(services,), default_timeout=30).run()
    for screen in ("results", "run"):
        at.selectbox(key="experiment").select("other.yaml").run()
        at.session_state["screen"] = "none"
        at.run()
        assert not at.selectbox
        at.session_state["screen"] = screen
        at.query_params = {}
        at.run()
        assert not at.exception and at.selectbox(key="experiment").value == "other.yaml"
