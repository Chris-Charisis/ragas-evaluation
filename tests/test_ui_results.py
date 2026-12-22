"""ui/results.py — what the Results screen reads and works out: the report's resolved folder, its CSVs with their traps,
the metric list and labels, the setups' names, order and colours, the funnel's segments, the opening warnings, and
report.md prepared for st.markdown.

Offline, under tmp_path: the reports are written by hand (`write_report`, also used by test_ui_results_page.py), with
the columns `analysis.views` gives them.
"""
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from chunkeval.analysis import plots, views
from chunkeval.core import config
from chunkeval.ui import results, results_page, runner

BASE = "fixed-size_no_overlap"
OTHERS = ["fixed-size_overlap", "sentence_no_overlap", "sentence_overlap", "section_no_overlap", "section_overlap"]
DIFFS = {"fixed-size_overlap": 0.035, "sentence_no_overlap": 0.024, "sentence_overlap": 0.042,
         "section_no_overlap": 0.060, "section_overlap": 0.059}
REPORT_MD = """# Evaluation report: exp-a

Generated 2026-10-12T23:38:58 from `runs/exp-a/` by `chunkeval report`

> **Small question set** (papers 3 questions from 1 documents). Read this report as a test.

> **The corpora's questions were made with different settings** (gen-qa: seed).

## How to read this report

> a quote further down, which is not an opening warning

![span metrics per setup at top_k](figures/retrieval_top_k.png)

The judge costs $8.77, about ~5 winners, and the `tables/x.csv` file.
"""
RECORD = {"run_id": "exp-a", "report": "20261012-233858", "generated": "2026-10-12T23:38:58",
          "corpora": {"papers": {"questions": 852, "ragas_questions": 500},
                      "reports": {"questions": 904, "ragas_questions": 500}},
          "ragas_sample": "ragas.sample_per_corpus 500", "retrieval": {"top_k": 5, "budget_tokens": 1300},
          "analysis": {"baseline": "character_no_overlap", "ci": 0.95, "alpha": 0.05}}
PNG = bytes.fromhex("89504e470d0a1a0a0000000d4948445200000001000000010806000000"
                    "1f15c4890000000d4944415478da63fcffff3f030005fe02fea72d7c4e0000000049454e44ae426082")


def comparison(setup, diff, *, metric="span_recall", corpus="papers", k="5", low=None, high=None, verdict="",
               few_docs=False, n=852, against=BASE):
    low = diff - 0.02 if low is None else low
    high = diff + 0.02 if high is None else high
    return {"corpus": corpus, "k_label": k, "metric": metric, "setup": setup, "against": against, "n": n,
            "dropped": 0, "diff": diff, "low": low, "high": high, "better": 30, "equal": n - 40, "worse": 10,
            "p": 0.001, "doc_low": low - 0.01, "doc_high": high + 0.01, "docs": 140, "p_holm": 0.004,
            "verdict": verdict,
            "doc_ci_reliable": True, "few_docs": few_docs}


def retrieval_rows():
    """span_recall (top 5 and budget) and context_tokens, for two corpora; reports' differences are papers' halved."""
    rows = []
    for corpus, factor, n in (("papers", 1.0, 852), ("reports", 0.5, 904)):
        for k, metric, scale in (("5", "span_hit", 0.5), ("5", "span_recall", 1.0), ("5", "context_tokens", 1000),
                                 ("budget", "span_recall", 0.25)):
            rows += [comparison(s, DIFFS[s] * factor * scale, metric=metric, corpus=corpus, k=k, n=n,
                                verdict="higher" if DIFFS[s] > 0.03 else "") for s in OTHERS]
    return rows


def generation_rows():
    return [{key: value for key, value in comparison(s, -DIFFS[s], metric=metric, corpus=corpus, n=500).items()
             if key != "k_label"}
            for corpus in ("papers", "reports") for metric in ("fc_recall", "abstention") for s in OTHERS]


def funnel_rows():
    """Alphabetical, as `views.failure_funnel` writes it: gold passage first, section before sentence."""
    rows = []
    for corpus in ("papers", "reports"):
        for setup in sorted([BASE, *OTHERS, "gold_passage"]):
            counts = {outcome: 0 for outcome in views.OUTCOMES}
            counts.update(correct=60, partial=20, wrong=10, abstained_shown=5, abstained_missed=3, elsewhere=2)
            if setup == "gold_passage":
                counts.update(correct=98, partial=2, wrong=0, abstained_shown=0, abstained_missed=0, elsewhere=0)
            rows.append({"corpus": corpus, "setup": setup, "rows": 100, **counts,
                         **{f"{o}_share": c / 100 for o, c in counts.items()}, "answered_unfaithful": 4})
    return rows


def write_csv(path, rows, columns=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(rows, columns=columns)
    frame.to_csv(path, index=False, float_format="%.5g")


def write_report(runs_dir, run_id="exp-a", name="20261012-233858", retrieval=None, generation=None, funnel=None,
                 text=REPORT_MD, record=None, link=True):
    """A report folder as `chunkeval report` lays it out, and `latest` pointing at it. Returns the folder. `False` for
    a table leaves the file out."""
    reports = runs_dir / run_id / "reports"
    folder = reports / name
    (folder / "figures").mkdir(parents=True)
    (folder / "figures" / "retrieval_top_k.png").write_bytes(PNG)
    keys = ["corpus", "k_label", "metric", *views.COMPARISON_COLUMNS]
    if retrieval is not False:
        write_csv(folder / "tables" / "retrieval_vs_baseline.csv",
                  retrieval_rows() if retrieval is None else retrieval, keys)
    if generation is not False:
        write_csv(folder / "tables" / "generation_vs_baseline.csv",
                  generation_rows() if generation is None else generation, [k for k in keys if k != "k_label"])
    if funnel is not False:
        write_csv(folder / "tables" / "failure_funnel.csv", funnel_rows() if funnel is None else funnel)
    write_csv(folder / "secondary" / "evidence_rank.csv", [{"corpus": "papers", "evidence_rank": 1}])
    (folder / "report.md").write_text(text, encoding="utf-8")
    (folder / "run_record.json").write_text(json.dumps(RECORD if record is None else record), encoding="utf-8")
    if link:
        point_latest(reports, name)
    return folder


def point_latest(reports, name):
    (reports / "latest").unlink(missing_ok=True)
    (reports / "latest").symlink_to(name, target_is_directory=True)


@pytest.fixture
def run_cfg(cfg):
    cfg.run_id = "exp-a"
    return cfg


def find(cfg):
    report, why = results.find_report(cfg)
    assert report is not None, why
    return report


# --------------------------------------------------------------------------------------
# The report's folder
# --------------------------------------------------------------------------------------

def test_no_latest_and_a_dangling_latest_are_told_apart_and_nothing_is_created(run_cfg):
    report, why = results.find_report(run_cfg)
    assert report is None and "latest` doesn't exist" in why and "Run `report` on the Run screen" in why
    assert not run_cfg.paths.runs_dir.exists()                      # `store.run_dir` would have made folders
    reports = run_cfg.paths.runs_dir / "exp-a" / "reports"
    reports.mkdir(parents=True)
    point_latest(reports, "20261012-000000")
    report, why = results.find_report(run_cfg)
    assert report is None and "points to a folder that is gone" in why
    assert [p.name for p in reports.iterdir()] == ["latest"]


@pytest.mark.parametrize("dangling", [False, True])
def test_a_read_only_run_is_not_sent_to_a_button_the_run_screen_has_not(cfg, dangling):
    cfg.run_id = runner.READ_ONLY_RUNS[0]
    if dangling:
        reports = cfg.paths.runs_dir / cfg.run_id / "reports"
        reports.mkdir(parents=True)
        point_latest(reports, "20261012-000000")
    report, why = results.find_report(cfg)
    assert report is None
    assert why.endswith(f"The report of `{cfg.run_id}` isn't on this computer.") and "Run screen" not in why
    assert ("points to a folder that is gone" if dangling else "doesn't exist") in why


def test_everything_comes_from_the_report_that_latest_named_first(run_cfg):
    first = write_report(run_cfg.paths.runs_dir, record={**RECORD, "generated": "first"})
    report = find(run_cfg)
    before = report.differences("retrieval")
    second = write_report(run_cfg.paths.runs_dir, name="20261013-000000", text="> second\n",
                          retrieval=[comparison("section_overlap", 0.9)], generation=False, funnel=False,
                          record={**RECORD, "generated": "second"})
    assert find(run_cfg).folder == second.resolve()                 # the link really moved
    assert report.folder == first.resolve()
    pd.testing.assert_frame_equal(report.differences("retrieval"), before)
    assert report.record()["generated"] == "first" and len(report.warnings()) == 2
    assert len(report.funnel()) and len(report.differences("generation"))


def test_stale_details_come_only_from_a_stale_check(run_cfg, monkeypatch):
    from chunkeval import status
    for state, expected in (("stale", ["an input is newer"]), ("up_to_date", []), ("unknown", []), ("missing", [])):
        monkeypatch.setattr(status, "check_report",
                            lambda cfg, secrets: status.Check(state, "x", ["an input is newer"]))
        assert results.stale_details(run_cfg) == expected

    def broken(cfg, secrets):
        raise RuntimeError("no")

    monkeypatch.setattr(status, "check_report", broken)
    assert results.stale_details(run_cfg) == []


# --------------------------------------------------------------------------------------
# The reading traps
# --------------------------------------------------------------------------------------

def test_an_empty_verdict_is_text_not_nan_and_the_table_shows_a_dash(run_cfg):
    write_report(run_cfg.paths.runs_dir, retrieval=[comparison("section_overlap", 0.012)])
    table = find(run_cfg).differences("retrieval")
    assert table["verdict"].tolist() == [""]
    assert results.difference_table(table, "span_recall")["verdict"].tolist() == ["–"]
    bar = results.difference_bars(table, [BASE, "section_overlap"], "span_recall", False)[0]
    assert bar["label"] == "+0.012  no difference shown" and bar["verdict"] == "no difference shown"


def test_a_table_written_as_a_blank_line_is_an_empty_table(run_cfg):
    folder = write_report(run_cfg.paths.runs_dir)
    pd.DataFrame().to_csv(folder / "tables" / "retrieval_vs_baseline.csv", index=False)     # what `report` writes
    assert (folder / "tables" / "retrieval_vs_baseline.csv").read_text() == "\n"
    table = find(run_cfg).differences("retrieval")
    assert len(table) == 0 and {"metric", "corpus", "k_label", "diff", "against"} <= set(table.columns)
    assert results.metrics({"retrieval": table}) == []


def test_a_row_with_every_pair_dropped_has_no_bar_and_stays_in_the_table_last(run_cfg):
    nan = comparison("sentence_overlap", math.nan, low=math.nan, high=math.nan, n=0)
    write_report(run_cfg.paths.runs_dir,
                 retrieval=[nan, comparison("section_overlap", -0.1), comparison("fixed-size_overlap", 0.2)])
    table = find(run_cfg).differences("retrieval")
    metric = results.Metric("retrieval", "span_recall", "5")
    rows = results.comparisons(table, metric, "papers")
    assert rows["setup"].tolist() == ["fixed-size_overlap", "section_overlap", "sentence_overlap"]
    order = results.setup_order({"retrieval": table})
    assert [b["setup"] for b in results.difference_bars(rows, order, "span_recall", False)] == [
        "Fixed-size, overlap", "Section, overlap"]
    shown = results.difference_table(rows, "span_recall")
    assert shown["setup"].tolist()[-1] == "Sentence, overlap" and shown["difference [CI]"].tolist()[-1] == "–"


def test_k_label_is_read_as_text_also_when_it_holds_numbers_only(run_cfg):
    write_report(run_cfg.paths.runs_dir, retrieval=[comparison("section_overlap", 0.1, k="5")])
    assert find(run_cfg).differences("retrieval")["k_label"].tolist() == ["5"]
    write_report(run_cfg.paths.runs_dir, name="b", retrieval=[comparison("section_overlap", 0.1, k="5"),
                                                              comparison("section_overlap", 0.1, k="budget")])
    assert find(run_cfg).differences("retrieval")["k_label"].tolist() == ["5", "budget"]


def test_columns_without_rows(run_cfg):
    write_report(run_cfg.paths.runs_dir, retrieval=[], generation=[])
    report = find(run_cfg)
    tables = {side: report.differences(side) for side in results.DIFFERENCES}
    assert [len(t) for t in tables.values()] == [0, 0] and results.metrics(tables) == []
    assert results.setup_order(tables, report.funnel())[-1] == "gold_passage"


@pytest.mark.parametrize("damage, expected", [
    (None, "is missing"),
    (b"\xff\xfe\x00 not text", "can't be read"),
    (b"corpus,metric\npapers,span_recall\n", "no column"),                 # a column is gone or renamed
])
def test_a_missing_or_broken_table_is_unreadable_and_named(run_cfg, damage, expected):
    folder = write_report(run_cfg.paths.runs_dir)
    path = folder / "tables" / "retrieval_vs_baseline.csv"
    if damage is None:
        path.unlink()
    else:
        path.write_bytes(damage)
    with pytest.raises(results.Unreadable, match="retrieval_vs_baseline.csv.*" + expected):
        find(run_cfg).differences("retrieval")


def test_a_cut_off_table_is_unreadable(run_cfg):
    folder = write_report(run_cfg.paths.runs_dir, retrieval=[comparison("section_overlap", 0.1)])
    path = folder / "tables" / "retrieval_vs_baseline.csv"
    text = path.read_text()
    path.write_text(text + "papers,5,span_recall,sentence_overlap,fixed-size_no_overlap,85\n")
    with pytest.raises(results.Unreadable, match="retrieval_vs_baseline.csv"):
        find(run_cfg).differences("retrieval")


def test_a_broken_run_record_and_a_missing_report_md_are_unreadable(run_cfg):
    folder = write_report(run_cfg.paths.runs_dir)
    (folder / "run_record.json").write_text("[1]", encoding="utf-8")
    (folder / "report.md").unlink()
    report = find(run_cfg)
    with pytest.raises(results.Unreadable, match="run_record.json"):
        report.record()
    for read in (report.warnings, report.text):
        with pytest.raises(results.Unreadable, match="report.md is missing"):
            read()


def test_the_data_of_a_download_is_the_file_byte_for_byte(run_cfg):
    folder = write_report(run_cfg.paths.runs_dir)
    (folder / "tables" / "odd.csv").write_bytes(b"a;b\r\n\xef\xbb\xbf1\r\n")
    report = find(run_cfg)
    assert report.data("tables/odd.csv") == b"a;b\r\n\xef\xbb\xbf1\r\n"
    assert report.table_names() == ["tables/failure_funnel.csv", "tables/generation_vs_baseline.csv", "tables/odd.csv",
                                    "tables/retrieval_vs_baseline.csv", "secondary/evidence_rank.csv"]


# --------------------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------------------

def tables_of(run_cfg, **kwargs):
    write_report(run_cfg.paths.runs_dir, name=kwargs.pop("name", "a"), **kwargs)
    report = find(run_cfg)
    return {side: report.differences(side) for side in results.DIFFERENCES
            if report.path(f"tables/{results.DIFFERENCES[side]}.csv").exists()}


def test_the_metrics_are_top_k_then_equal_context_then_generation(run_cfg):
    found = results.metrics(tables_of(run_cfg))
    assert [results.metric_label(m, RECORD) for m in found] == [
        "Span hit, top 5", "Span recall, top 5", "Context tokens, top 5", "Span recall, equal context (1,300 tokens)",
        "Answer contains the gold claims (fc_recall)", "Abstention rate (abstention)"]
    assert results.default_metric(found).id == "retrieval:span_recall:5"


def test_before_eval_only_retrieval_metrics_and_without_span_recall_the_first(run_cfg):
    found = results.metrics(tables_of(run_cfg, generation=False))
    assert {m.side for m in found} == {"retrieval"} and len(found) == 4
    only = results.metrics(tables_of(run_cfg, name="b", generation=False,
                                     retrieval=[comparison("section_overlap", 0.1, k="budget"),
                                                comparison("section_overlap", 0.1, metric="iou", k="3")]))
    assert results.default_metric(only).id == "retrieval:iou:3"


def test_the_budget_comes_from_the_run_record():
    metric = results.Metric("retrieval", "span_recall", "budget")
    assert results.metric_label(metric, {"retrieval": {"budget_tokens": 2048}}) == (
        "Span recall, equal context (2,048 tokens)")
    assert results.metric_label(metric, {}) == "Span recall, equal context"


def test_an_unknown_metric_shows_its_key():
    assert results.metric_label(results.Metric("generation", "new_score"), RECORD) == "new_score"
    assert results.metric_label(results.Metric("retrieval", "new_score", "5"), RECORD) == "new_score, top 5"
    assert results.metric_description(results.Metric("generation", "new_score")) == ""


def test_every_metric_of_the_report_is_described_and_the_two_where_more_is_not_better_say_so():
    from chunkeval.evaluation.retrieval_metrics import METRICS
    assert set(results.METRICS) == set(METRICS) | set(views.GEN_METRICS)
    said = [key for key, (_, text) in results.METRICS.items() if "Higher isn't better" in text]
    assert sorted(said) == ["abstention", "context_tokens"]


def test_the_value_has_three_decimals_and_context_tokens_none():
    assert results.difference_text(0.06, "higher", False, "span_recall") == "+0.060  higher"
    assert results.difference_text(-0.5, "lower", True, "fc_recall") == "-0.500  lower (few documents)"
    assert results.difference_text(1234.4, "", False, "context_tokens") == "+1234  no difference shown"


def test_the_number_of_questions_and_the_ranking_rule():
    assert results.questions_text(pd.DataFrame({"n": [852, 852]})) == "852 questions"
    assert results.questions_text(pd.DataFrame({"n": [852, 840]})) == "840–852 questions"
    rule = results.ranking_rule({"analysis": {"ci": 0.9, "alpha": 0.1}})
    assert "90% bootstrap interval" in rule and "below 0.1;" in rule and "no difference shown" in rule


# --------------------------------------------------------------------------------------
# Names, order and colours
# --------------------------------------------------------------------------------------

@pytest.mark.parametrize("setup, name", [
    ("section_no_overlap", "Section, no overlap"), ("section_overlap", "Section, overlap"),
    ("gold_passage", "Gold passage"), ("fixed-size_overlap", "Fixed-size, overlap"),
    ("character_no_overlap", "Fixed-size, no overlap"), ("recursive_overlap", "Section, overlap"),
])
def test_setup_names(setup, name):
    assert results.setup_name(setup) == name


def test_a_report_from_before_the_rename_reads_under_the_report_names(run_cfg):
    write_report(run_cfg.paths.runs_dir,
                 retrieval=[comparison("recursive_overlap", 0.1, against="character_no_overlap")])
    table = find(run_cfg).differences("retrieval")
    assert table["setup"].tolist() == ["section_overlap"] and table["against"].tolist() == [BASE]


def test_a_method_keeps_its_hue_when_the_order_of_the_differences_changes(run_cfg):
    tables = tables_of(run_cfg)
    order = results.setup_order(tables)
    colours = {}
    for metric, corpus in (("retrieval:span_recall:5", "papers"), ("generation:fc_recall:", "reports")):
        side, key, k = metric.split(":")
        rows = results.comparisons(tables[side], results.Metric(side, key, k or None), corpus)
        bars = results.difference_bars(rows, order, key, False)
        colours[side] = ({b["setup"]: b["colour"] for b in bars}, [b["setup"] for b in bars])
    assert colours["retrieval"][1] != colours["generation"][1]              # sorted the other way round
    assert colours["retrieval"][0] == colours["generation"][0]
    by_name = colours["retrieval"][0]
    assert by_name["Fixed-size, overlap"] == plots.METHOD_HUES[0]
    assert by_name["Sentence, overlap"] == by_name["Sentence, no overlap"] == plots.METHOD_HUES[1]
    assert by_name["Section, overlap"] == plots.METHOD_HUES[2]
    dark = results.setup_colours(order, True)
    assert [dark[s] for s in ("fixed-size_overlap", "sentence_overlap", "section_overlap")] == results.DARK_HUES


def test_the_corpora_keep_the_files_order_whatever_their_differences_are(run_cfg):
    write_report(run_cfg.paths.runs_dir, retrieval=[comparison("section_overlap", 0.01, corpus="papers"),
                                                    comparison("section_overlap", 0.9, corpus="reports")])
    table = find(run_cfg).differences("retrieval")
    assert results.corpora(table, results.Metric("retrieval", "span_recall", "5")) == ["papers", "reports"]


def test_overlap_is_a_full_fill_and_no_overlap_a_lighter_one(run_cfg):
    rows = results.comparisons(tables_of(run_cfg)["retrieval"], results.Metric("retrieval", "span_recall", "5"),
                               "papers")
    bars = results.difference_bars(rows, results.setup_order({"retrieval": rows}), "span_recall", False)
    assert {b["setup"]: b["opacity"] < 1 for b in bars} == {
        results.setup_name(s): s.endswith("no_overlap") for s in OTHERS}


def test_the_funnel_is_in_the_setups_order_although_the_file_is_alphabetical(run_cfg):
    write_report(run_cfg.paths.runs_dir)
    report = find(run_cfg)
    funnel = report.funnel()
    assert funnel["setup"].tolist()[:3] == [BASE, "fixed-size_overlap", "gold_passage"]
    order = results.setup_order({"retrieval": report.differences("retrieval")}, funnel)
    assert order == [BASE, *OTHERS, "gold_passage"]
    assert results.funnel_rows(funnel, "papers", order)["setup"].tolist() == order


def test_the_funnel_segments_follow_the_outcomes_and_label_only_from_seven_percent(run_cfg):
    write_report(run_cfg.paths.runs_dir)
    funnel = find(run_cfg).funnel()
    rows = results.funnel_rows(funnel, "papers", [BASE])
    segments = results.funnel_segments(rows, False)
    assert [s["outcome"] for s in segments] == [views.OUTCOMES[k] for k in
                                                ("correct", "partial", "wrong", "abstained_shown",
                                                 "abstained_missed", "elsewhere")]
    assert [s["label"] for s in segments] == ["60%", "20%", "10%", "", "", ""]
    assert segments[0]["start"] == 0 and segments[1]["start"] == pytest.approx(0.6)
    assert segments[-1]["end"] == pytest.approx(1.0)
    seven = rows.copy()
    seven["abstained_shown_share"] = 0.07
    assert results.funnel_segments(seven, False)[3]["label"] == "7%"
    counts = results.funnel_counts(rows)
    assert list(counts.columns) == ["setup", "rows", "correct", "partial", "wrong", "abstained_shown",
                                    "abstained_missed", "elsewhere", "answered_unfaithful"]
    assert counts["setup"].tolist() == ["Fixed-size, no overlap"]


def test_the_outcome_colours_and_the_text_on_them():
    assert results.outcome_colours(False) == plots.OUTCOME_COLOURS
    dark = results.outcome_colours(True)
    assert set(dark) == set(views.OUTCOMES) and dark["correct"] == "#b7d3f6"
    assert results.text_on("#0d366b") == "#ffffff" and results.text_on("#b7d3f6") == "#0b0b0b"
    assert results.text_on(dark["elsewhere"]) == "#0b0b0b" and results.text_on(dark["unsupported"]) == "#0b0b0b"


def test_the_pilot_note_says_so_and_of_how_many_questions():
    assert results.pilot_note(RECORD, "papers") is None
    record = {**RECORD, "ragas_sample": "eval --pilot 5", "corpora": {"papers": {"ragas_questions": 5}}}
    assert results.pilot_note(record, "papers") == (
        "These scores come from a pilot (`eval --pilot 5`): 5 questions of the papers corpus.")
    assert "eval --pilot 5" in results.pilot_note(record, "reports")


# --------------------------------------------------------------------------------------
# report.md
# --------------------------------------------------------------------------------------

def test_the_opening_warnings_are_the_block_quotes_before_how_to_read(run_cfg):
    write_report(run_cfg.paths.runs_dir)
    quotes = find(run_cfg).warnings()
    assert len(quotes) == 2
    assert quotes[0].startswith("**Small question set** (papers 3 questions")
    assert quotes[1].startswith("**The corpora's questions were made with different settings**")
    assert not any("further down" in q for q in quotes)


def test_a_bar_takes_the_interval_by_question_and_says_few_documents(run_cfg):
    write_report(run_cfg.paths.runs_dir,
                 retrieval=[comparison("section_overlap", 0.1, low=0.07, high=0.15, verdict="higher", few_docs=True),
                            comparison("sentence_overlap", 0.05, low=0.01, high=0.08, verdict="higher")])
    table = find(run_cfg).differences("retrieval")
    bars = results.difference_bars(table, [BASE, "sentence_overlap", "section_overlap"], "span_recall", False)
    assert [(b["diff"], b["low"], b["high"]) for b in bars] == [(0.1, 0.07, 0.15), (0.05, 0.01, 0.08)]
    assert [b["label"] for b in bars] == ["+0.100  higher (few documents)", "+0.050  higher"]


def test_a_funnel_segment_counts_its_outcome_and_the_rows_of_the_setup(run_cfg):
    write_report(run_cfg.paths.runs_dir)
    segments = results.funnel_segments(results.funnel_rows(find(run_cfg).funnel(), "papers", [BASE]), False)
    assert [s["count"] for s in segments] == [60, 20, 10, 5, 3, 2]
    assert [s["rows"] for s in segments] == [100] * 6


def test_context_tokens_have_no_decimals_in_the_table_and_the_other_metrics_three(run_cfg):
    row = {**comparison("section_overlap", 150.4, metric="context_tokens", low=-0.0, high=1300.6),
           "doc_low": -35.0, "doc_high": 1402.0}
    unreliable = {**comparison("sentence_overlap", -12.0, metric="context_tokens", low=-20.0, high=-4.0),
                  "doc_low": -29.0, "doc_high": 7.0, "doc_ci_reliable": False}
    write_report(run_cfg.paths.runs_dir, retrieval=[row, unreliable, comparison("section_overlap", 0.1)])
    table = find(run_cfg).differences("retrieval")
    tokens = results.difference_table(table[table["metric"] == "context_tokens"], "context_tokens")
    assert tokens["difference [CI]"].tolist() == ["+150 [-0, +1301]", "-12 [-20, -4]"]
    assert tokens["by document"].tolist() == ["+150 [-35, +1402]", "-12 [-29, +7]*"]
    recall = results.difference_table(table[table["metric"] == "span_recall"], "span_recall")
    assert recall["difference [CI]"].tolist() == ["+0.100 [+0.080, +0.120]"]
    assert recall["by document"].tolist() == ["+0.100 [+0.070, +0.130]"]


def test_a_large_number_of_tokens_is_written_the_same_next_to_the_bar_and_in_the_table(run_cfg):
    write_report(run_cfg.paths.runs_dir,
                 retrieval=[comparison("section_overlap", 1234.4, metric="context_tokens", verdict="higher")])
    table = find(run_cfg).differences("retrieval")
    bar = results.difference_bars(table, [BASE, "section_overlap"], "context_tokens", False)[0]
    cell = results.difference_table(table, "context_tokens")["difference [CI]"][0]
    assert bar["label"] == "+1234  higher" and cell.split()[0] == "+1234"


def test_without_an_order_every_setup_is_drawn_in_the_files_order(run_cfg):
    write_report(run_cfg.paths.runs_dir)
    report = find(run_cfg)
    funnel, table = report.funnel(), report.differences("retrieval")
    assert results.funnel_rows(funnel, "papers", [])["setup"].tolist() == sorted([BASE, *OTHERS, "gold_passage"])
    rows = results.comparisons(table, results.Metric("retrieval", "span_recall", "5"), "papers")
    assert len(results.difference_bars(rows, [], "span_recall", False)) == len(OTHERS)


def test_the_legend_of_the_funnel_is_in_lines_that_fit_a_narrow_window():
    for text in views.OUTCOMES.values():
        lines = results_page.legend_lines(text)
        assert " ".join(lines) == text and max(map(len, lines)) <= results_page.LEGEND_WIDTH
    assert results_page.legend_lines(views.OUTCOMES["correct"]) == [views.OUTCOMES["correct"]]
    assert results_page.legend_lines(views.OUTCOMES["unsupported"]) == [
        "evidence not shown:", "answered without a gold claim", "(hallucination risk)"]


def test_the_charts_in_words():
    bars = [{"setup": "Section, overlap", "label": "+0.060  higher"},
            {"setup": "Sentence, overlap", "label": "-0.010  no difference shown (few documents)"}]
    assert results.difference_alt(bars, "Span recall, top 5", "papers", "fixed-size, no overlap") == (
        "Span recall, top 5, papers corpus: difference from fixed-size, no overlap. Section, overlap: +0.060 higher; "
        "Sentence, overlap: -0.010 no difference shown (few documents).")
    segments = [{"setup": "Section, overlap", "outcome": "right", "share": 0.75},
                {"setup": "Section, overlap", "outcome": "wrong", "share": 0.25},
                {"setup": "Gold passage", "outcome": "right", "share": 0.004}]
    assert results.funnel_alt(segments, "papers") == (
        "Where the answers end up, papers corpus: the share of each setup's answers per outcome. "
        "Section, overlap: right 75.0%; wrong 25.0%. Gold passage: right 0.4%.")


@pytest.mark.parametrize("text, expected", [
    ("Read the cards in [cases.md](cases.md): all of them.", "Read the cards in cases.md: all of them."),
    ("[a table](tables/x.csv), [up](../config.yaml \"the config\") and [here](#how-to-read)",
     "a table, up and here"),
    ("[`cases.md`](cases.md) and [the [1] note](notes.md) cost [$2](cost.json)",
     r"`cases.md` and the [1] note cost \$2"),
    ("[the site](https://example.org/a.md), [plain](http://example.org) and [mail](mailto:a@example.org)",
     "[the site](https://example.org/a.md), [plain](http://example.org) and [mail](mailto:a@example.org)"),
    ("Write `[cases.md](cases.md)`, not [cases.md](cases.md).", "Write `[cases.md](cases.md)`, not cases.md."),
    ("```\n[cases.md](cases.md)\n```\n[cases.md](cases.md)\n", "```\n[cases.md](cases.md)\n```\ncases.md\n"),
    ("an inline ![image](figures/x.png) stays", "an inline ![image](figures/x.png) stays"),
])
def test_a_relative_link_is_its_text(text, expected):
    assert results.escape_markdown(text) == expected


@pytest.mark.parametrize("text, expected", [
    ("The judge ($8.77), $0.0176 per question", r"The judge (\$8.77), \$0.0176 per question"),
    (":red[not a directive] and :blue-background[nor this]",
     r"\:red[not a directive] and \:blue-background[nor this]"),
    ("about ~5 winners (~2.6 MB)", r"about \~5 winners (\~2.6 MB)"),
    ("costs `$x` or `a ~ b :red[c]`, then $1", r"costs `$x` or `a ~ b :red[c]`, then \$1"),
    ("``a ` $b`` and $c", r"``a ` $b`` and \$c"),
    ("```\n$a ~b :c:\n```\n$d", "```\n$a ~b :c:\n```\n" + r"\$d"),
    (r"already \$ escaped", r"already \$ escaped"),
    ("| a | b |\n|:-----|:----:|\n| rank 1: x | http://localhost:8080 |",
     "| a | b |\n|:-----|:----:|\n| rank 1: x | http://localhost:8080 |"),
])
def test_the_markdown_is_escaped_outside_code(text, expected):
    assert results.escape_markdown(text) == expected


def test_an_unclosed_backtick_does_not_protect_the_next_paragraph():
    assert results.escape_markdown("a ` mark\n\n$5 and `code`") == "a ` mark\n\n\\$5 and `code`"


def test_the_report_is_split_at_its_images_and_only_files_of_its_folder_are_drawn(tmp_path):
    folder = tmp_path / "report"
    (folder / "figures").mkdir(parents=True)
    (folder / "figures" / "a.png").write_bytes(PNG)
    (tmp_path / "outside.png").write_bytes(PNG)
    text = ("before\n\n![first](figures/a.png)\n\nbetween [a link](cases.md)\n\n![up](../outside.png)\n\n"
            f"![absolute]({tmp_path}/outside.png)\n\n![gone](figures/gone.png)\n\nafter\n")
    parts = results.report_parts(text, folder)
    assert [p.kind for p in parts] == ["text", "image", "text", "no_image", "no_image", "no_image", "text"]
    assert parts[0].text == "before" and parts[-1].text == "after"
    assert parts[1].path == (folder / "figures" / "a.png").resolve() and parts[1].text == "first"
    assert "up" in parts[3].text and "outside the report's folder" in parts[3].text
    assert "outside the report's folder" in parts[4].text
    assert "gone" in parts[5].text and "the file is missing" in parts[5].text
    assert all(p.path is None for p in parts if p.kind == "no_image")


# --------------------------------------------------------------------------------------
# Imports and wording
# --------------------------------------------------------------------------------------

def test_importing_the_page_loads_no_analysis_weaviate_or_matplotlib():
    code = ("import sys, chunkeval.ui.results_page; "
            "print([m for m in ('chunkeval.analysis', 'weaviate', 'matplotlib', 'scipy', 'pandas', 'altair', 'torch') "
            "if m in sys.modules])")
    env = {**os.environ, "PYTHONPATH": str(Path(results.__file__).parents[2])}
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, check=True)
    assert done.stdout.strip() == "[]"


def test_the_wording_of_the_screen_uses_the_report_names():
    for module in (results, results_page):
        source = Path(module.__file__).read_text(encoding="utf-8").lower()
        assert "recursive" not in source and "character" not in source
    assert config.shown_path(Path(results.__file__)).startswith("src/")
