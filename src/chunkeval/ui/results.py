"""What the Results screen reads and works out, without Streamlit: the newest report of a run, its tables, run record,
warnings and report.md, the names, order and colours of the setups, and what the two charts and their tables hold
(docs/ui.md, plan item 2.4). `results_page.py` only draws.

It only reads: nothing here writes a file, creates a folder or starts a stage, and nothing is recomputed: every number
on the screen is one of the report's.

One report per draw: `find_report` resolves `reports/latest` once, and everything is then read from the resolved folder
(`Report.folder`), so a `report` that swaps the link meanwhile can't mix two reports on a page.

A file of the report that is missing or can't be read raises `Unreadable`, which names it.

Imports: `chunkeval.analysis.*` (weaviate, matplotlib, scipy: seconds the first time) and pandas are imported inside
the functions, so that starting the UI and opening the Run screen don't pay for this screen.

Reads:  runs/<run_id>/reports/latest/ (report.md, run_record.json, tables/, secondary/, figures/) and, through
        `status.check_report`, the report's inputs
Writes: nothing
Used by: ui/results_page.py
"""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable

from chunkeval import status
from chunkeval.core import config
from chunkeval.core.schema import Config
from chunkeval.ui import runner

if TYPE_CHECKING:
    import pandas as pd

# The table behind each side's differences, and the one behind the funnel.
DIFFERENCES = {"retrieval": "retrieval_vs_baseline", "generation": "generation_vs_baseline"}
FUNNEL = "failure_funnel"
TABLE_FOLDERS = ("tables", "secondary")
BUDGET = "budget"                       # k_label of the rows at equal context; the others hold the k itself

TEXT_COLUMNS = ("corpus", "k_label", "metric", "setup", "against", "verdict")
# The columns of a comparison table the screen reads (views.setup_comparisons): counts, numbers and flags.
COUNTS = ("n", "dropped", "better", "equal", "worse")
NUMBERS = ("diff", "low", "high", "p_holm", "doc_low", "doc_high")
FLAGS = ("doc_ci_reliable", "few_docs")

# Metric key -> (label, one line on what it measures). Both from docs/evaluation.md and the report's "How to read".
METRICS = {
    "doc_hit": ("Right document found", "Some retrieved chunk is from the question's document."),
    "span_hit": ("Span hit", "Some retrieved chunk of the question's document overlaps the gold evidence."),
    "all_evidence": ("All evidence found", "Every quote of the gold evidence is touched by a retrieved chunk."),
    "span_recall": ("Span recall", "The share of the gold evidence's text that the retrieved chunks hold."),
    "precision": ("Span precision", "The share of the retrieved text that is gold evidence; text that overlapping "
                                    "chunks repeat counts once."),
    "iou": ("Span IoU", "Evidence and retrieved text: their intersection over their union; text that overlapping "
                        "chunks repeat counts once."),
    "mrr": ("Mean reciprocal rank", "1 / the rank of the first chunk that overlaps the evidence, 0 if none does."),
    "context_tokens": ("Context tokens", "The tokens the generator is handed, overlapping chunks counted in full. "
                                         "Higher isn't better: it is what the context costs."),
    "fc_recall": ("Answer contains the gold claims", "The share of the gold answer's claims that the answer contains: "
                                                     "is the right answer in it?"),
    "factual_correctness": ("Factual correctness, Ragas' f1", "Ragas' standard score; it counts as wrong any true "
                                                              "claim that the gold answer doesn't state."),
    "fc_precision": ("Answer says only the gold claims", "The share of the answer's claims that the gold answer "
                                                         "supports: does it say only that?"),
    "fc_f1": ("Gold claims, F1", "The F1 of fc_precision and fc_recall."),
    "faithfulness": ("Faithfulness", "The share of the answer's statements that the passages support, over the "
                                     "answered questions."),
    "faithfulness_abst1": ("Faithfulness, abstentions as faithful", "Faithfulness with every abstention counted as 1: "
                                                                    "it makes no unsupported claim."),
    "abstention": ("Abstention rate", "The share of questions answered with \"The context does not contain the "
                                      "answer.\" Higher isn't better: with the evidence shown it is a miss, without it "
                                      "the right behaviour."),
    "answer_relevancy": ("Answer relevancy", "How close the question is to a question the judge makes from the answer; "
                                             "an abstention scores 0."),
    "context_precision": ("Context precision", "Whether the chunks the judge finds useful for the gold answer come "
                                               "first."),
    "context_recall": ("Context recall", "The share of the gold answer's sentences that the judge finds in the "
                                         "passages."),
    "rouge_l": ("ROUGE-L", "Word overlap of the answer with the gold answer (longest common subsequence), no judge."),
    "token_f1": ("Token F1", "Words the answer and the gold answer share, no judge."),
    "answer_similarity": ("Answer similarity", "Cosine of the answer's and the gold answer's embeddings, no judge."),
}
NOT_SHOWN = "no difference shown"

DARK_HUES = ["#3987e5", "#d95926", "#199e70"]          # plots.METHOD_HUES on a dark surface, in the same order
LIGHTER = 0.5                                           # opacity of a setup without overlap
# The outcomes on a dark surface: plots.OUTCOME_COLOURS' darkest blues can't be seen on it.
DARK_OUTCOME_COLOURS = {
    "correct": "#b7d3f6", "partial": "#6da7ec", "wrong": "#2a78d6", "abstained_shown": "#1c5cab",
    "abstained_missed": "#8c3511", "elsewhere": "#d95926", "unsupported": "#f5b295", "error": "#898781",
}
INK, WHITE = "#0b0b0b", "#ffffff"
SHARE_LABEL = 0.07                                      # a smaller segment of the funnel has no number inside


class Unreadable(RuntimeError):
    """A file of the report that is missing or can't be read; the text names it."""


def recorded(record: dict[str, Any], *keys: str) -> Any:
    """record[keys[0]][keys[1]]..., or None where the run record doesn't have it."""
    value: Any = record
    for key in keys:
        value = value.get(key) if isinstance(value, dict) else None
    return value


# --------------------------------------------------------------------------------------
# The report
# --------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Report:
    """One report folder, already resolved: everything here is read from it."""
    folder: Path

    def path(self, name: str) -> Path:
        return self.folder / name

    def _read(self, name: str, function: Callable[[Path], Any]) -> Any:
        path = self.path(name)
        if not path.is_file():
            raise Unreadable(f"{config.shown_path(path)} is missing")
        try:
            return function(path)
        except Exception as e:                  # a half-written or changed file costs its section, never the page
            raise Unreadable(f"{config.shown_path(path)} can't be read: {type(e).__name__}: "
                             f"{' '.join(str(e).split())}") from e

    def record(self) -> dict[str, Any]:
        def read(path: Path) -> dict[str, Any]:
            value = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(value, dict):
                raise ValueError("not a JSON object")
            return value
        return self._read("run_record.json", read)

    def warnings(self) -> list[str]:
        """The report's opening warnings: the `> ` block quotes of report.md before its first `## ` heading ("How to
        read this report"), without the markers. Only that head of the file is read."""
        def read(path: Path) -> list[str]:
            quotes, quote = [], []
            with open(path, encoding="utf-8") as f:
                for line in f:
                    if line.startswith("## "):
                        break
                    if line.startswith(">"):
                        quote.append(line[1:].removeprefix(" ").rstrip("\n"))
                    elif quote:
                        quotes.append("\n".join(quote))
                        quote = []
            return quotes + (["\n".join(quote)] if quote else [])
        return self._read("report.md", read)

    def text(self) -> str:
        """All of report.md."""
        return self._read("report.md", lambda path: path.read_text(encoding="utf-8"))

    def data(self, name: str) -> bytes:
        """A file of the report, byte for byte."""
        return self._read(name, Path.read_bytes)

    def table_names(self) -> list[str]:
        return [f"{folder}/{path.name}" for folder in TABLE_FOLDERS
                for path in sorted((self.folder / folder).glob("*.csv"))]

    def differences(self, side: str) -> pd.DataFrame:
        """The comparisons with the baseline of one side ("retrieval" or "generation")."""
        needed = ["corpus", *(["k_label"] if side == "retrieval" else []), "metric", "setup", "against", "verdict",
                  *COUNTS, *NUMBERS, *FLAGS]
        return self._table(DIFFERENCES[side], needed, COUNTS, NUMBERS, FLAGS)

    def funnel(self) -> pd.DataFrame:
        from chunkeval.analysis.views import OUTCOMES

        counts = ["rows", *OUTCOMES, "answered_unfaithful"]
        shares = [f"{outcome}_share" for outcome in OUTCOMES]
        return self._table(FUNNEL, ["corpus", "setup", *counts, *shares], counts, shares)

    def _table(self, name: str, needed: list[str], counts: Any, numbers: Any, flags: Any = ()) -> pd.DataFrame:
        """A table of the report under the report's names, with `needed` columns: `verdict` as text ("" for no
        difference shown), `k_label` as text, and no rows when the file holds nothing at all."""
        def read(path: Path) -> pd.DataFrame:
            import pandas as pd
            from chunkeval.analysis.inputs import label

            try:
                df = pd.read_csv(path, dtype={column: str for column in TEXT_COLUMNS})
            except pd.errors.EmptyDataError:            # a table with no columns is written as a blank line
                return pd.DataFrame(columns=needed)
            missing = [column for column in needed if column not in df.columns]
            if missing:
                raise ValueError(f"no column {', '.join(missing)}")
            if "verdict" in df:
                df["verdict"] = df["verdict"].fillna("")      # pandas reads "" back as NaN
            for column in counts:
                df[column] = pd.to_numeric(df[column]).astype(int)
            for column in numbers:
                df[column] = pd.to_numeric(df[column]).astype(float)
            for column in flags:
                df[column] = df[column].map({True: True, False: False, "True": True, "False": False})
                if df[column].isna().any():
                    raise ValueError(f"column {column} holds something else than True and False")
            for column in ("setup", "against"):
                if column in df:
                    df[column] = df[column].map(label)        # a report from before the rename holds the keys
            return df
        return self._read(f"tables/{name}.csv", read)


def find_report(cfg: Config) -> tuple[Report | None, str]:
    """The newest report of the run, resolved; or None and why there is none, the two cases `status.check_report`
    tells apart. The Run screen has no button for a read-only run, so the line doesn't send the user there."""
    from chunkeval.analysis.inputs import run_path          # never store.run_dir: it creates folders

    latest = run_path(cfg, "reports", "latest")
    if not latest.exists():                                 # `exists` follows the link
        why = "points to a folder that is gone" if latest.is_symlink() else "doesn't exist"
        advice = (f"The report of `{cfg.run_id}` isn't on this computer." if cfg.run_id in runner.READ_ONLY_RUNS
                  else "Run `report` on the Run screen.")
        return None, f"No report: `{config.shown_path(latest)}` {why}. {advice}"
    return Report(latest.resolve()), ""


def stale_details(cfg: Config) -> list[str]:
    """Why `chunkeval status` calls the report stale; nothing when it doesn't, or can't tell."""
    check = status.run_check("report", status.check_report, cfg, config.Secrets())      # the check needs no secret
    return list(check.details) if check.state == "stale" else []


# --------------------------------------------------------------------------------------
# Names, order and colours
# --------------------------------------------------------------------------------------

def setup_name(setup: str) -> str:
    """section_no_overlap -> "Section, no overlap"; gold_passage -> "Gold passage"."""
    from chunkeval.analysis.inputs import label
    from chunkeval.evaluation.answering import GOLD_PASSAGE

    setup = label(setup)
    if setup == GOLD_PASSAGE:
        return "Gold passage"
    method, _, overlap = setup.partition("_")
    return method.capitalize() + (f", {overlap.replace('_', ' ')}" if overlap else "")


def setup_order(tables: dict[str, pd.DataFrame], funnel: pd.DataFrame | None = None) -> list[str]:
    """The baseline (`against`), then the setups in the order of retrieval_vs_baseline.csv (else of the generation
    table), then whatever only the funnel has, and the gold passage last."""
    from chunkeval.evaluation.answering import GOLD_PASSAGE

    order: list[str] = []
    for side in DIFFERENCES:
        table = tables.get(side)
        if table is not None and len(table):
            order = list(dict.fromkeys([*table["against"], *table["setup"]]))
            break
    if funnel is not None:
        order += [s for s in dict.fromkeys(funnel["setup"]) if s not in order]
    return sorted(order, key=lambda s: s == GOLD_PASSAGE)           # stable: only the gold passage moves


def setup_colours(order: list[str], dark: bool) -> dict[str, str]:
    """A hue per chunking method, given out in the order of `order` (never of a sorted table), so a method keeps its
    hue for every metric and corpus. The gold passage has none."""
    from chunkeval.analysis import plots

    hues = plots.method_colours(order)
    if dark:
        to_dark = dict(zip(plots.METHOD_HUES, DARK_HUES))
        hues = {method: to_dark[hue] for method, hue in hues.items()}
    return {s: hues[plots.method_of(s)] for s in order if s not in plots.REFERENCES}


def outcome_colours(dark: bool) -> dict[str, str]:
    from chunkeval.analysis.plots import OUTCOME_COLOURS

    return DARK_OUTCOME_COLOURS if dark else OUTCOME_COLOURS


def _luminance(colour: str) -> float:
    """The relative luminance of "#rrggbb" (WCAG)."""
    parts = [int(colour[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    r, g, b = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in parts]
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def text_on(colour: str) -> str:
    """Near-black or white, whichever contrasts more with `colour`."""
    def contrast(a: str, b: str) -> float:
        low, high = sorted((_luminance(a), _luminance(b)))
        return (high + 0.05) / (low + 0.05)

    return max((INK, WHITE), key=lambda ink: contrast(ink, colour))


# --------------------------------------------------------------------------------------
# The differences
# --------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Metric:
    """One entry of the metric select box: a retrieval metric at one k, or a generation metric."""
    side: str
    key: str
    k_label: str | None = None

    @property
    def id(self) -> str:
        return f"{self.side}:{self.key}:{self.k_label or ''}"


def metrics(tables: dict[str, pd.DataFrame]) -> list[Metric]:
    """What the tables hold: retrieval at top k, then retrieval at equal context, then generation."""
    found: list[Metric] = []
    if "retrieval" in tables:
        table = tables["retrieval"]
        pairs = dict.fromkeys(zip(table["metric"], table["k_label"]))
        found += sorted((Metric("retrieval", key, k) for key, k in pairs), key=lambda m: m.k_label == BUDGET)
    if "generation" in tables:
        found += [Metric("generation", key) for key in dict.fromkeys(tables["generation"]["metric"])]
    return found


def default_metric(found: list[Metric]) -> Metric:
    """Span recall at top k when it is there, else the first."""
    return next((m for m in found if m.side == "retrieval" and m.key == "span_recall" and m.k_label != BUDGET),
                found[0])


def metric_label(metric: Metric, record: dict[str, Any]) -> str:
    """"Span recall, top 5", "Span recall, equal context (1,300 tokens)" (the budget the report was made with),
    "Answer contains the gold claims (fc_recall)". A metric that isn't in METRICS shows its key."""
    known = metric.key in METRICS
    name = METRICS[metric.key][0] if known else metric.key
    if metric.side == "generation":
        return f"{name} ({metric.key})" if known else name
    if metric.k_label != BUDGET:
        return f"{name}, top {metric.k_label}"
    tokens = recorded(record, "retrieval", "budget_tokens")
    return f"{name}, equal context" + (f" ({tokens:,} tokens)" if isinstance(tokens, int) else "")


def metric_description(metric: Metric) -> str:
    return METRICS[metric.key][1] if metric.key in METRICS else ""


def _of_metric(table: pd.DataFrame, metric: Metric) -> pd.DataFrame:
    rows = table[table["metric"] == metric.key]
    return rows if metric.k_label is None else rows[rows["k_label"] == metric.k_label]


def corpora(table: pd.DataFrame, metric: Metric) -> list[str]:
    """The corpora that have the metric, in the file's order (the config's), whatever their differences are."""
    return list(dict.fromkeys(_of_metric(table, metric)["corpus"]))


def comparisons(table: pd.DataFrame, metric: Metric, corpus: str) -> pd.DataFrame:
    """The rows of one metric and corpus, largest difference first; rows without a difference last."""
    rows = _of_metric(table, metric)
    rows = rows[rows["corpus"] == corpus]
    return rows.sort_values("diff", ascending=False, kind="stable", na_position="last").reset_index(drop=True)


def questions_text(rows: pd.DataFrame) -> str:
    low, high = int(rows["n"].min()), int(rows["n"].max())
    if low == high:
        return f"{low:,} question{'' if low == 1 else 's'}"
    return f"{low:,}–{high:,} questions"


def difference_text(diff: float, verdict: str, few_docs: bool, metric: str) -> str:
    """What stands next to a bar: "+0.060  higher", "+0.012  no difference shown (few documents)". The number is
    written as in the table under the chart, so without a thousands separator."""
    digits = 0 if metric == "context_tokens" else 3
    return f"{diff:+.{digits}f}  {verdict or NOT_SHOWN}" + (" (few documents)" if few_docs else "")


def difference_bars(rows: pd.DataFrame, order: list[str], metric: str, dark: bool) -> list[dict[str, Any]]:
    """One bar per row that has a difference, in the rows' order. Hue: the method; a lighter fill: no overlap."""
    colours = setup_colours(order or list(rows["setup"]), dark)     # no order, when working it out failed
    return [{"setup": setup_name(r.setup), "diff": r.diff, "low": r.low, "high": r.high,
             "label": difference_text(r.diff, r.verdict, r.few_docs, metric), "colour": colours[r.setup],
             "opacity": LIGHTER if r.setup.endswith("no_overlap") else 1.0, "n": r.n, "p_holm": r.p_holm,
             "verdict": r.verdict or NOT_SHOWN}
            for r in rows.itertuples() if not math.isnan(r.diff)]


def difference_table(rows: pd.DataFrame, metric: str) -> pd.DataFrame:
    """The same rows as report.md words them (`report.comparison_rows`), under the screen's names; context tokens
    without decimals, as next to the bars."""
    from chunkeval.analysis.report import comparison_rows, diff_cell

    table = comparison_rows(rows, [metric]).drop(columns="metric")
    if metric == "context_tokens":
        table["difference [CI]"] = [diff_cell(r, digits=0) for _, r in rows.iterrows()]
        table["by document"] = [diff_cell(r, digits=0, low="doc_low", high="doc_high")
                                + ("" if r["doc_ci_reliable"] else "*") for _, r in rows.iterrows()]
    table["setup"] = table["setup"].map(setup_name)
    return table


def difference_alt(bars: list[dict[str, Any]], metric: str, corpus: str, against: str) -> str:
    """The differences chart in words, for who can't see it: what is compared, then every bar's value and verdict."""
    values = "; ".join(f"{bar['setup']}: {' '.join(bar['label'].split())}" for bar in bars)
    return f"{metric}, {corpus} corpus: difference from {against}. {values}."


def ranking_rule(record: dict[str, Any]) -> str:
    ci, alpha = recorded(record, "analysis", "ci"), recorded(record, "analysis", "alpha")
    interval = f"the {ci:.0%} bootstrap interval" if isinstance(ci, float) else "the bootstrap interval"
    limit = f"{alpha:g}" if isinstance(alpha, float) else "alpha"
    return (f"\"higher\" and \"lower\" only where {interval} excludes 0 and the Holm-adjusted p is below {limit}; "
            f"anything else is \"{NOT_SHOWN}\".")


def table_note() -> str:
    """What the marks of the table mean, as the report's "How to read" says."""
    from chunkeval.analysis.stats import MIN_CLUSTER_DOCS

    return ("\"by document\" is the interval from redrawing whole documents. \"(few documents)\" flags a difference "
            "that holds by question but not by document: it rests on a few documents. Below "
            f"{MIN_CLUSTER_DOCS} documents the by-document interval is unreliable (marked \\*).")


# --------------------------------------------------------------------------------------
# Where the answers end up
# --------------------------------------------------------------------------------------

def funnel_rows(funnel: pd.DataFrame, corpus: str, order: list[str]) -> pd.DataFrame:
    """One corpus's rows of the funnel, in `order` (the file is sorted alphabetically); in the file's order when
    there is none, because working it out failed: an empty table would claim the file has no rows."""
    table = funnel[funnel["corpus"] == corpus].set_index("setup")
    return table.loc[[s for s in order or table.index if s in table.index]].reset_index()


def funnel_segments(rows: pd.DataFrame, dark: bool) -> list[dict[str, Any]]:
    """The stacked bars: per setup, a segment per outcome that has a share, in the order of OUTCOMES, with the share
    written inside only when it fits."""
    from chunkeval.analysis.views import OUTCOMES

    colours = outcome_colours(dark)
    segments = []
    for _, row in rows.iterrows():
        start = 0.0
        for position, (key, text) in enumerate(OUTCOMES.items()):
            share = float(row[f"{key}_share"])
            if not share > 0:
                continue
            segments.append({"setup": setup_name(row["setup"]), "outcome": text, "position": position,
                             "start": start, "end": start + share, "middle": start + share / 2, "share": share,
                             "count": int(row[key]), "rows": int(row["rows"]), "colour": colours[key],
                             "ink": text_on(colours[key]),
                             "label": f"{share:.0%}" if share >= SHARE_LABEL else ""})
            start += share
    return segments


def funnel_alt(segments: list[dict[str, Any]], corpus: str) -> str:
    """The funnel chart in words: every setup's share per outcome."""
    setups: dict[str, list[str]] = {}
    for segment in segments:
        setups.setdefault(segment["setup"], []).append(f"{segment['outcome']} {segment['share']:.1%}")
    shares = " ".join(f"{setup}: {'; '.join(outcomes)}." for setup, outcomes in setups.items())
    return f"Where the answers end up, {corpus} corpus: the share of each setup's answers per outcome. {shares}"


def funnel_counts(rows: pd.DataFrame) -> pd.DataFrame:
    """The counts: the outcomes that occur, and the answered rows with an unsupported statement."""
    from chunkeval.analysis.views import OUTCOMES

    present = [outcome for outcome in OUTCOMES if rows[outcome].sum() > 0]
    table = rows[["setup", "rows", *present, "answered_unfaithful"]].copy()
    table["setup"] = table["setup"].map(setup_name)
    return table


def pilot_note(record: dict[str, Any], corpus: str) -> str | None:
    """For a report whose Ragas table is a pilot's: that it is, and on how many questions."""
    sample = str(record.get("ragas_sample") or "")
    if not sample.startswith("eval --pilot"):
        return None
    n = recorded(record, "corpora", corpus, "ragas_questions")
    of = f"{n:,} questions of the {corpus} corpus" if isinstance(n, int) else "only some of the questions"
    return f"These scores come from a pilot (`{sample}`): {of}."


# --------------------------------------------------------------------------------------
# report.md in st.markdown
# --------------------------------------------------------------------------------------

_FENCE = re.compile(r"(^[ \t]*(?P<fence>```|~~~)[^\n]*\n.*?(?:^[ \t]*(?P=fence)[^\n]*(?:\n|\Z)|\Z))",
                    re.MULTILINE | re.DOTALL)
# A code span: a run of backticks up to the next run of the same length, within one paragraph.
_SPAN = re.compile(r"(?<![\\`])(?P<run>`+)(?!`)(?:(?!\n[ \t]*\n).)+?(?<!`)(?P=run)(?!`)", re.DOTALL)
# An escape already there, or what Streamlit's Markdown reads as more than text: `$…$` (a formula), `~…~` (struck
# through), and the colon that starts `:name[…]` (a directive).
_SPECIAL = re.compile(r"\\.|\$|~|:(?=[A-Za-z0-9_][\w\-]*[\[{])")
# A link, not an image, whose target has no scheme such as http: it names a file of the report, which the page can't
# open. `text` may hold one pair of brackets.
_LINK = re.compile(r"(?<![!\\])\[(?P<text>(?:[^\[\]\n]|\[[^\[\]\n]*\])*)\]"
                   r"(?P<target>\((?![A-Za-z][A-Za-z0-9+.\-]*:)[^()\n]*\))")
_IMAGE = re.compile(r"^[ \t]*!\[(?P<alt>[^\]]*)\]\((?P<target>[^)]*)\)[ \t]*$", re.MULTILINE)


def _escape(text: str) -> str:
    return _SPECIAL.sub(lambda m: m[0] if m[0].startswith("\\") else "\\" + m[0], text)


def _unlink(text: str) -> str:
    """A relative link as its text. What stands in a code span stays as it is."""
    spans = [span.span() for span in _SPAN.finditer(text)]

    def as_text(link: re.Match) -> str:
        in_code = any(start <= at < end for at in (link.start(), link.start("target")) for start, end in spans)
        return link[0] if in_code else link["text"]

    return _LINK.sub(as_text, text)


def escape_markdown(text: str) -> str:
    """Plain Markdown as `st.markdown` should show it: outside code, escaped and with relative links as their text;
    code spans and blocks as they are."""
    out = []
    for index, block in enumerate(_FENCE.split(text)):      # text, fenced block, its fence, text, ...
        if index % 3 == 1:
            out.append(block)
        elif index % 3 == 0:
            block, last = _unlink(block), 0
            for span in _SPAN.finditer(block):
                out += [_escape(block[last:span.start()]), span[0]]
                last = span.end()
            out.append(_escape(block[last:]))
    return "".join(out)


@dataclass(frozen=True)
class Part:
    """A piece of report.md: "text" (Markdown, not yet escaped), "image" (a figure to draw, `text` its alt text) or
    "no_image" (`text` says which and why)."""
    kind: str
    text: str
    path: Path | None = None


def report_parts(text: str, folder: Path) -> list[Part]:
    """report.md split at its image lines, since `st.markdown` can't show a local image. Only a file inside the
    report's folder is drawn."""
    parts: list[Part] = []
    last = 0

    def add_text(piece: str) -> None:
        if piece.strip():
            parts.append(Part("text", piece.strip("\n")))

    for image in _IMAGE.finditer(text):
        add_text(text[last:image.start()])
        last = image.end()
        alt, target = image["alt"], image["target"]
        try:
            path = (folder / target).resolve()
            inside, found = path.is_relative_to(folder.resolve()), path.is_file()
        except (OSError, ValueError):
            path, inside, found = None, True, False
        if inside and found:
            parts.append(Part("image", alt, path))
        else:
            why = "the file is missing" if inside else "it is outside the report's folder"
            parts.append(Part("no_image", f"{alt} (image {target} not shown: {why})"))
    add_text(text[last:])
    return parts
