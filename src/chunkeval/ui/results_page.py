"""The Results screen: the selected experiment's newest report, without running anything (docs/ui.md). It only draws;
what it reads and works out is in `results.py`, which has no Streamlit in it.

Top to bottom: the experiment selector, the report's folder and time, its warnings, the differences from the baseline
(a metric, a corpus, a chart and a table), where the answers end up, the full report behind a toggle, and a download
of any table.

Each run of the page resolves `reports/latest` once. A file that is missing or can't be read costs its own section one
line that names it, never the page. No download reruns the page. Altair and pandas are imported inside the functions,
so that starting the UI doesn't load them for a screen that isn't open.

Reads:  everything `results` reads
Writes: nothing
Used by: ui/app.py
"""
from __future__ import annotations

import json
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Iterator

import streamlit as st

from chunkeval.core import config
from chunkeval.core.schema import Config
from chunkeval.ui import results, run_page, runner, selector

if TYPE_CHECKING:
    import altair as alt
    import pandas as pd

ROW_HEIGHT = 32             # pixels per setup, so that two setups and seven look alike
LETTER_WIDTH = 6.4          # pixels, a generous mean for a letter or sign of the values and verdicts at 13 px
TEXT = {False: "#2f2d2b", True: "#edebe8"}          # Streamlit's default text and background, light and dark
SURFACE = {False: "#ffffff", True: "#171614"}
# The most letters a line of the funnel's legend has: lines this short aren't cut off in a window 900 px wide.
LEGEND_WIDTH = 40
METRIC_KEY, CORPUS_KEY, TABLE_KEY = "results:metric", "results:corpus", "results:table"


def page() -> None:
    """The page `app.py` registers."""
    render(run_page.default_services())


def render(svc: runner.Services) -> None:
    st.title("Results")
    experiments = runner.list_experiments(svc.configs_dir, svc.default_config)
    if not experiments:
        st.error(f"No config in {config.shown_path(svc.configs_dir)}.")
        return
    experiment = selector.select(svc, experiments)
    cfg, error = None, experiment.error
    if not error:
        try:
            cfg = config.load_config(experiment.path)
        except Exception as e:
            error = f"{type(e).__name__}: {e}"
    if cfg is None:
        st.error(f"{config.shown_path(experiment.path)} can't be loaded:")
        st.code(error, language=None, wrap_lines=True)
        return
    with st.spinner("Reading the report …"):            # the first time also loads the analysis modules
        report, why = results.find_report(cfg)
    if report is None:
        st.info(why)
        return
    _report(cfg, report)


def _dark() -> bool:
    return st.context.theme.type == "dark"              # not known yet: light


def _load(read: Callable[[], Any]) -> tuple[Any, str | None]:
    """(what `read` returns, None), or (None, the line that names the file it couldn't read)."""
    try:
        return read(), None
    except results.Unreadable as e:
        return None, str(e)


def _problem(line: str) -> None:
    st.warning(results.escape_markdown(line))


@contextmanager
def _section(path: Path) -> Iterator[None]:
    """A part of the page drawn from `path`: a file that reads but holds something unexpected costs one line."""
    try:
        yield
    except Exception as e:
        _problem(f"{config.shown_path(path)} can't be shown: {type(e).__name__}: {' '.join(str(e).split())}")


def _choice(key: str, options: list[str], default: str) -> None:
    """Keep a widget's choice while it is among the options, else set the default: before the widget is drawn."""
    kept = st.session_state.get(key)
    st.session_state[key] = kept if kept in options else default


def _report(cfg: Config, report: results.Report) -> None:
    record, problem = _load(report.record)
    record = record or {}
    generated = str(record.get("generated") or "")[:16].replace("T", " ")
    st.caption(f"Report `{report.folder.name}`" + (f", generated {generated}" if generated else "")
               + f", in `{config.shown_path(report.folder)}`")
    if problem:
        _problem(problem)
    _warnings(cfg, report)

    loaded = {side: _load(lambda side=side: report.differences(side)) for side in results.DIFFERENCES}
    tables = {side: table for side, (table, _) in loaded.items() if table is not None}
    funnel = _load(report.funnel)
    order: list[str] = []
    try:
        order = results.setup_order(tables, funnel[0])
    except Exception as e:              # everything below is still shown, so the line doesn't say it can't be
        _problem(f"The setups are in the order of the files: ordering them failed, {type(e).__name__}: {e}")

    st.subheader("Differences")
    corpus = None                       # kept when the section fails below its choice: the funnel shows it too
    with _section(report.path("tables")):
        metric = _metric(report, record, loaded, tables)
        if metric is not None:
            corpus = _corpus(results.corpora(tables[metric.side], metric))
        elif funnel[0] is not None:     # nothing to compare: the funnel's corpora
            corpus = _corpus(list(dict.fromkeys(funnel[0]["corpus"])))
        if metric is not None and corpus:
            _differences(report, record, metric, tables[metric.side], corpus, order)
    st.subheader("Where the answers end up")
    with _section(report.path(f"tables/{results.FUNNEL}.csv")):
        _funnel(report, record, *funnel, corpus, order)
    st.subheader("Full report")
    with _section(report.path("report.md")):
        _full_report(report)
    st.subheader("All tables")
    with _section(report.path("tables")):
        _all_tables(report)


def _warnings(cfg: Config, report: results.Report) -> None:
    """The report's own opening warnings, and why it is stale."""
    quotes, problem = _load(report.warnings)
    if problem:
        _problem(problem)
    for quote in quotes or []:
        st.warning(results.escape_markdown(quote))
    details = results.stale_details(cfg)
    if details:
        st.warning("The report is stale:\n\n" + "\n".join(f"- {results.escape_markdown(d)}" for d in details))


def _download(label: str, report: results.Report, name: str, key: str) -> None:
    data, problem = _load(lambda: report.data(name))
    if problem:
        _problem(problem)
        return
    st.download_button(label, data=data, file_name=Path(name).name, key=key, on_click="ignore",
                       mime="text/markdown" if name.endswith(".md") else "text/csv")


# --------------------------------------------------------------------------------------
# The differences
# --------------------------------------------------------------------------------------

def _metric(report: results.Report, record: dict[str, Any], loaded: dict[str, tuple[Any, str | None]],
            tables: dict[str, pd.DataFrame]) -> results.Metric | None:
    """The tables that can't be read, and the metric's select box; None when there is nothing to compare."""
    for side, (_, problem) in loaded.items():
        if problem and side == "generation" and not report.path(f"tables/{results.DIFFERENCES[side]}.csv").exists():
            st.caption(f"No generation metrics: {problem} (it needs `eval`).")     # as before `eval` has run
        elif problem:
            _problem(problem)

    found = results.metrics(tables)
    metric = None
    if found:
        by_id = {m.id: m for m in found}
        _choice(METRIC_KEY, list(by_id), results.default_metric(found).id)
        metric = by_id[st.selectbox("Metric", list(by_id), key=METRIC_KEY,
                                    format_func=lambda i: results.metric_label(by_id[i], record))]
        st.caption(results.metric_description(metric))
    elif tables:
        st.text("No comparisons: the report has no setup next to the baseline.")
    return metric


def _corpus(corpora: list[str]) -> str | None:
    """The corpus radio, one choice for both sections; None when there is no corpus to offer."""
    if not corpora:
        return None
    _choice(CORPUS_KEY, corpora, corpora[0])
    return st.radio("Corpus", corpora, key=CORPUS_KEY, horizontal=True, format_func=str.capitalize)


def _differences(report: results.Report, record: dict[str, Any], metric: results.Metric, table: pd.DataFrame,
                 corpus: str, order: list[str]) -> None:
    """The chart and the table of one metric and corpus."""
    name = f"tables/{results.DIFFERENCES[metric.side]}.csv"
    rows = results.comparisons(table, metric, corpus)
    st.text(results.questions_text(rows))
    if metric.side == "generation" and (note := results.pilot_note(record, corpus)):
        st.info(note)
    against = results.setup_name(rows["against"].iloc[0])
    against = against[0].lower() + against[1:]
    st.markdown(f"**Difference from {against}**")
    bars = results.difference_bars(rows, order, metric.key, _dark())
    if bars:
        alt_text = results.difference_alt(bars, results.metric_label(metric, record), corpus, against)
        st.altair_chart(_difference_chart(bars, _dark()), width="stretch", alt=alt_text)
    else:
        st.text("Nothing to draw: no setup has a difference (every pair was dropped).")
    st.caption(results.ranking_rule(record))
    # Not st.dataframe, whose columns cut long cells off: a static table wraps them. It reads Markdown, so the "+" a
    # header starts with is escaped, or it is a bullet.
    table = results.difference_table(rows, metric.key)
    st.table(table.rename(columns={"+ / = / −": "\\+ / = / −"}), hide_index=True)
    st.caption(results.table_note())
    _download("Download CSV", report, name, "results:download:differences")


def _difference_chart(bars: list[dict[str, Any]], dark: bool) -> alt.LayerChart:
    """A bar per setup from 0 with its interval and end caps on top, and the value and verdict in a column of their
    own: the plot ends before the chart does, by the room the longest of them needs, so a label can't cover an
    interval."""
    import altair as alt
    import pandas as pd

    data = pd.DataFrame(bars)
    low = min(0.0, data["low"].min(), data["diff"].min())
    high = max(0.0, data["high"].max(), data["diff"].max())
    pad = 0.04 * (high - low) or 0.01
    room = int(LETTER_WIDTH * data["label"].str.len().max()) + 24
    scale = alt.Scale(domain=[low - pad, high + pad], range=[0, alt.expr(f"width - {room}")], nice=False,
                      zero=False)
    ink = TEXT[dark]
    tooltip = [alt.Tooltip("setup:N", title="setup"), alt.Tooltip("diff:Q", title="difference", format="+.5~g"),
               alt.Tooltip("low:Q", title="interval, low", format="+.5~g"),
               alt.Tooltip("high:Q", title="interval, high", format="+.5~g"),
               alt.Tooltip("n:Q", title="questions"), alt.Tooltip("p_holm:Q", title="p (Holm)", format=".5~g"),
               alt.Tooltip("verdict:N", title="verdict")]
    base = alt.Chart(data).encode(y=alt.Y("setup:N", sort=list(data["setup"]), title=None,
                                          axis=alt.Axis(labelLimit=240)))
    difference = base.mark_bar(size=18).encode(
        x=alt.X("diff:Q", title=None, scale=scale), x2=alt.datum(0), color=alt.Color("colour:N", scale=None),
        opacity=alt.Opacity("opacity:Q", scale=None), tooltip=tooltip)
    interval = base.mark_rule(color=ink, strokeWidth=1.5).encode(x=alt.X("low:Q", title=None), x2="high:Q",
                                                                 tooltip=tooltip)
    caps = [base.mark_tick(color=ink, thickness=1.5, size=9).encode(x=alt.X(f"{end}:Q", title=None), tooltip=tooltip)
            for end in ("low", "high")]
    zero = alt.Chart(data).mark_rule(color=ink, strokeWidth=1).encode(x=alt.datum(0))
    labels = base.mark_text(align="left", baseline="middle", color=ink, fontSize=13).encode(
        x=alt.value(alt.expr(f"width - {room - 12}")), text="label:N")
    return alt.layer(difference, interval, *caps, zero, labels).properties(height=alt.Step(ROW_HEIGHT))


# --------------------------------------------------------------------------------------
# Where the answers end up
# --------------------------------------------------------------------------------------

def _funnel(report: results.Report, record: dict[str, Any], funnel: pd.DataFrame | None, problem: str | None,
            corpus: str | None, order: list[str]) -> None:
    name = f"tables/{results.FUNNEL}.csv"
    if funnel is None:
        if report.path(name).exists():
            _problem(problem)
        else:
            st.caption(f"{name} isn't in this report: it needs `eval`.")
        return
    if corpus is None:                  # the section above failed before it offered one
        corpus = _corpus(list(dict.fromkeys(funnel["corpus"])))
    rows = results.funnel_rows(funnel, corpus, order) if corpus else None
    if rows is None or rows.empty:
        st.text(f"{name} has no rows" + (f" for the {corpus} corpus." if corpus else "."))
        return
    if note := results.pilot_note(record, corpus):
        st.info(note)
    segments = results.funnel_segments(rows, _dark())
    st.altair_chart(_funnel_chart(segments, _dark()), width="stretch", alt=results.funnel_alt(segments, corpus))
    _funnel_table(results.funnel_counts(rows))
    _download("Download CSV", report, name, "results:download:funnel")


def _funnel_table(counts: pd.DataFrame) -> None:
    """The counts, and under them what each column holds."""
    from chunkeval.analysis.views import OUTCOMES

    holds = {**OUTCOMES, "answered_unfaithful": "answered questions with a statement the passages don't support"}
    names = {key: key.replace("_", " ") for key in counts.columns}
    # Not st.dataframe, which leaves its last columns beyond the right edge: a static table wraps its headers, at the
    # spaces.
    st.table(counts.rename(columns=names), hide_index=True)
    st.caption("\n".join(f"- **{names[key]}**: {holds[key]}" for key in counts.columns if key in holds))


def legend_lines(text: str) -> list[str]:
    """A legend text on the lines it is drawn on: a part in brackets on a line of its own, and the rest broken after
    its colon when it is longer than LEGEND_WIDTH."""
    lines = text.replace(" (", "\n(").split("\n")
    if len(lines[0]) > LEGEND_WIDTH and ": " in lines[0]:
        start, rest = lines[0].split(": ", 1)
        lines[:1] = [f"{start}:", rest]
    return lines


def _funnel_chart(segments: list[dict[str, Any]], dark: bool) -> alt.LayerChart:
    """A stacked bar per setup, the segments kept apart by a 2 px line in the background's colour."""
    import altair as alt
    import pandas as pd

    data = pd.DataFrame(segments)
    shown = data.sort_values("position").drop_duplicates("outcome")
    colours = alt.Scale(domain=list(shown["outcome"]), range=list(shown["colour"]))
    lines = json.dumps({text: legend_lines(text) for text in shown["outcome"]})     # an object of the Vega expression
    tooltip = [alt.Tooltip("setup:N", title="setup"), alt.Tooltip("outcome:N", title="outcome"),
               alt.Tooltip("count:Q", title="questions"), alt.Tooltip("rows:Q", title="of"),
               alt.Tooltip("share:Q", title="share", format=".2%")]
    base = alt.Chart(data).encode(y=alt.Y("setup:N", sort=list(dict.fromkeys(data["setup"])), title=None,
                                          axis=alt.Axis(labelLimit=240)))
    stacked = base.mark_bar(size=22, stroke=SURFACE[dark], strokeWidth=2).encode(
        x=alt.X("start:Q", title=None, scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%")), x2="end:Q",
        color=alt.Color("outcome:N", scale=colours,
                        legend=alt.Legend(title=None, orient="bottom", columns=1, labelLimit=1000,
                                          labelExpr=f"{lines}[datum.label]")),
        tooltip=tooltip)
    numbers = [base.transform_filter(alt.datum.ink == ink).mark_text(color=ink, fontSize=11)
               .encode(x=alt.X("middle:Q", title=None), text="label:N", tooltip=tooltip)
               for ink in dict.fromkeys(data["ink"])]
    return alt.layer(stacked, *numbers).properties(height=alt.Step(ROW_HEIGHT))


# --------------------------------------------------------------------------------------
# The full report and the tables
# --------------------------------------------------------------------------------------

def _full_report(report: results.Report) -> None:
    """report.md with its figures. Off by default: it is long, and nothing of this is read while it is off."""
    if not st.toggle("Show the full report", key="results:full_report"):
        return
    text, problem = _load(report.text)
    if problem:
        _problem(problem)
        return
    _download("Download report.md", report, "report.md", "results:download:report")
    for part in results.report_parts(text, report.folder):
        if part.kind == "text":
            st.markdown(results.escape_markdown(part.text))
        elif part.kind == "image":
            try:
                st.image(str(part.path), alt=part.text)
            except Exception as e:                  # a file that isn't an image
                st.caption(results.escape_markdown(f"{part.text} (image not shown: {type(e).__name__})"))
        else:
            st.caption(results.escape_markdown(part.text))


def _all_tables(report: results.Report) -> None:
    names = report.table_names()
    if not names:
        st.text("The report has no tables.")
        return
    _choice(TABLE_KEY, names, names[0])
    chosen = st.selectbox("Table", names, key=TABLE_KEY)
    _download("Download the table", report, chosen, "results:download:table")
