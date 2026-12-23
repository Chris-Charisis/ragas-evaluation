"""Stage 1 — layout-aware parsing of PDFs into a CanonicalDoc.

Why:
  * Reports (free-format) had no recursive-chapter chunker because their section structure was
    not detectable with plain extracted text. Docling detects headings, tables, captions, lists
    and page furniture from the PDF layout, so ALL corpora get a section tree.
  * Page headers/footers/page numbers glued into the text were one reason report chunks were
    incoherent (docx, "Papers vs Reports"). Dropping them here helps every chunker equally.
  * Most importantly: every downstream component (all chunkers AND the Q-A generator) works on
    the SAME `CanonicalDoc.text`. That is what makes character offsets comparable across
    chunkers and enables the deterministic span metrics in evaluation/retrieval_metrics.py.
  * Only the body is kept (`select_body`, cfg.parsing.body): reference lists, author details and
    the abstract (a summary of the body, so a chunk of it that answers a question would score as
    a miss against evidence located in the body) are neither indexed nor asked about.

Doc ids: a document's id is its file name without `.pdf`, and it must be unique across the corpora
of a data dir (question ids hold no corpus): `run` refuses a clash before parsing (`doc_id_clashes`).

What decides a corpus's documents is recorded in data/parsed/<corpus>/_settings.yaml, written before the
folder is touched. The CLI refuses a `parse` under other settings (`data_changes`) until --accept-config: the
parsed documents are shared by every run_id with this data dir (core/data_record.py).

Reads:  PDFs from cfg.paths.corpora[<corpus>], data/parsed/*/ and data/qa/raw.provenance.json (doc ids)
Writes: data/parsed/<corpus>/<doc_id>.json, data/parsed/<corpus>/_settings.yaml (the record), _failures.jsonl
Next:   chunking/* and qa/generation.py
"""
from __future__ import annotations

import bisect
import csv
import functools
import hashlib
import json
import logging
import re
import statistics
from collections import Counter
from dataclasses import dataclass, field
from importlib.metadata import version
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Literal

from chunkeval.core import data_record, progress
from chunkeval.core.config import Secrets
from chunkeval.core.schema import REPO_ROOT, BodyRule, Config
from chunkeval.core.store import write_json, write_jsonl

if TYPE_CHECKING:
    # Docling is imported inside the functions that use it, so stages that only read parsed JSON
    # (chunk, gen-qa, ...) never pay its import time.
    from docling.document_converter import DocumentConverter
    from docling_core.types.doc import DocItem, DoclingDocument, TableItem

log = logging.getLogger(__name__)

BlockType = Literal["heading", "paragraph", "list_item", "table", "caption", "other"]

# Docling label -> Block type, for every label parse_pdf can turn into text. Which of them are
# kept is cfg.parsing.include_labels (v1: headings + running text). To support a new label, add
# it here AND to schema.DoclingLabel.
LABEL_BLOCK_TYPES: dict[str, BlockType] = {
    "title": "heading",
    "section_header": "heading",
    "text": "paragraph",
    "paragraph": "paragraph",
    "list_item": "list_item",
    # Plain-text items, ready for future versions: they only need adding to include_labels.
    # A caption comes right after its table/picture in reading order, so it stays adjacent.
    "caption": "caption",
    "footnote": "other",
    # Not supported yet:
    #   "table":             needs its own renderer, see `table_text`.
    #   "picture", "chart":  no text of their own; would need Docling's picture description
    #                        model (PdfPipelineOptions.do_picture_description).
    #   "formula":           text is empty unless PdfPipelineOptions.do_formula_enrichment=True.
}

SEPARATOR = "\n\n"               # between two blocks; never part of a block
FRONT_MATTER_ID = "s0"
FRONT_MATTER_TITLE = "(front matter)"

# Bump when a change in this module changes the parsed output: `parse_corpus` then parses the
# PDFs again instead of serving the stale cached JSONs.
# 4 (2026-10-20, full-corpus audit): lead labels start with a letter and not in the body's first
# quarter, DROP_MAX_SHARE, drop_title_prefixes, OCR kept only when it helps, title overrides,
# the PDF's MD5 in meta (cache key).
PARSER_VERSION = 4

# The simple case of a duplicated text layer: a paragraph contained in the paragraph right before
# it (or containing it) is a copy. The minimum length keeps short legitimate repeats.
DEDUP_MIN_CHARS = 50

# heading_levels="font_size" (see `font_size_levels`): heading sizes within 5% of each other are
# one level (19.8 vs 19.4 pt); at most 3 levels, deeper sizes are folded into level 3.
FONT_SIZE_TOLERANCE = 0.05
FONT_SIZE_MAX_LEVEL = 3


@dataclass
class Block:
    """A layout element with its position in `CanonicalDoc.text` (half-open [start, end))."""

    type: BlockType
    start: int
    end: int
    section_id: str          # id of the innermost Section that contains this block


@dataclass
class Section:
    """A node of the heading hierarchy, with the char range it covers (heading + body)."""

    id: str
    title: str
    level: int               # 1 = chapter, 2 = section, 3 = subsection, ...
    start: int
    end: int
    parent_id: str | None = None
    path: list[str] = field(default_factory=list)   # titles from root to this section


@dataclass
class CanonicalDoc:
    """The single text representation every stage shares.

    Invariants (checked by `validate_doc` on every parse; test them in tests/test_parsing.py):
      * every Block/Section satisfies 0 <= start < end <= len(text)
      * blocks are sorted and do not overlap
      * a section's range contains the ranges of all its children
    """

    doc_id: str
    corpus: str              # "papers" | "reports"
    title: str
    text: str
    sections: list[Section]
    blocks: list[Block]
    meta: dict[str, Any] = field(default_factory=dict)   # source path, page count, parser version...


@dataclass
class Piece:
    """One cleaned layout element before the text is assembled (see `assemble_doc`)."""

    type: BlockType
    text: str
    level: int | None = None     # headings only, set by `infer_heading_levels`
    font_size: float | None = None   # headings only, heading_levels="font_size" (meta.heading_font_sizes)
    source: Any = field(default=None, repr=False)   # the Docling item (page + bbox), if any


def parse_pdf(pdf_path: Path, corpus: str, cfg: Config) -> CanonicalDoc:
    """Convert one PDF to a CanonicalDoc (doc_id = file stem).

    1. Docling conversion + `collect_pieces`: body items in reading order, filtered by
       cfg.parsing.include_labels, each cleaned BEFORE it gets offsets (a later strip/collapse
       would shift every offset).
    2. `text_layer_problems`: if the PDF's text layer is broken (unreadable characters or a
       duplicated layer), step 1 is redone with full-page OCR.
    3. `infer_heading_levels`: Docling reports level 1 for every PDF heading, so levels come from
       cfg.parsing.heading_levels: numbering ("2." -> 1, "2.1" -> 2, "(a)" -> one below), plus the
       font size measured in the PDF for unnumbered headings, or simply 1 everywhere ("flat").
       Inferred on ALL headings, so cutting the front/back matter in step 4 changes no level.
    4. `select_body`: keep the body only, by cfg.parsing.body[corpus] (what went is in meta.body).
    5. `assemble_doc`: append the pieces with SEPARATOR, recording each block's offsets as it
       goes, then build the section tree and validate the invariants.

    Docling's own chunkers (HybridChunker) are deliberately not used: they would be a 4th
    chunking method with its own rules and break the "one canonical text" rule.
    """
    pdf_path = Path(pdf_path)
    include = set(cfg.parsing.include_labels)

    ocr = "auto"                 # Docling's default: OCR only for bitmap regions
    result, pieces, skipped, duplicates = _convert(pdf_path, include, full_page_ocr=False)
    # The first pass's ratios are kept for EVERY doc: they are the data to calibrate the thresholds on.
    text_layer = {"auto": text_layer_ratios(result.document, pieces)}
    if problems := text_layer_problems(text_layer["auto"], cfg):
        log.warning("%s: %s; converting again with full-page OCR", pdf_path.name, ", ".join(problems))
        ocr_result = _convert(pdf_path, include, full_page_ocr=True)
        text_layer["full_page"] = text_layer_ratios(ocr_result[0].document, ocr_result[1])
        if ocr_helps(text_layer["auto"], text_layer["full_page"], cfg):
            ocr = "full_page"
            result, pieces, skipped, duplicates = ocr_result
            if problems := text_layer_problems(text_layer["full_page"], cfg):
                log.warning("%s: still %s after OCR", pdf_path.name, ", ".join(problems))
        else:
            log.warning("%s: OCR doesn't fix it (%s), the text layer is kept", pdf_path.name,
                        ", ".join(text_layer_problems(text_layer["full_page"], cfg)) or "?")
    if result.status.value != "success":
        log.warning("%s: Docling status %s, some pages may be missing", pdf_path.name, result.status.value)

    ddoc = result.document
    if not pieces:
        raise ValueError(f"{pdf_path.name}: no text extracted")
    headings = [p for p in pieces if p.type == "heading"]
    mode = cfg.parsing.heading_levels
    sizes = heading_font_sizes(pdf_path, ddoc, [p.source for p in headings]) if mode == "font_size" else None
    levels = infer_heading_levels([p.text for p in headings], mode, sizes)
    for piece, level, size in zip(headings, levels, sizes or [None] * len(headings)):
        piece.level, piece.font_size = level, size

    rule = cfg.parsing.body.get(corpus)
    pieces, body = select_body(pieces, rule)
    if not pieces:
        raise ValueError(f"{pdf_path.name}: no text left after parsing.body.{corpus}")
    if rule and rule.start_titles and body["start"] is None:
        log.warning("%s: no start heading (%s), body kept from the beginning",
                    pdf_path.name, ", ".join(rule.start_titles))
    if rule and rule.end_titles and body["end"] is None:
        log.warning("%s: no back matter found, body kept to the end", pdf_path.name)
    if body["chars_dropped"] > sum(len(p.text) for p in pieces):     # most of a doc is never "back matter"
        log.warning("%s: parsing.body.%s dropped most of the text (%d chars; start=%r, end=%r)",
                    pdf_path.name, corpus, body["chars_dropped"], body["start"], body["end"])
    kept_headings = [p for p in pieces if p.type == "heading"]

    try:
        source = str(pdf_path.resolve().relative_to(REPO_ROOT))
    except ValueError:           # a PDF outside the repo: keep the path as given
        source = str(pdf_path)
    meta = {
        "source": source,
        "pdf_md5": _md5(pdf_path),      # cache key, see _is_up_to_date
        "pages": len(ddoc.pages),
        "parser": _parser_name(),
        "parser_version": PARSER_VERSION,
        "conversion_status": result.status.value,
        "ocr": ocr,              # "auto" | "full_page"
        "text_layer": text_layer,   # {"auto": ratios, "full_page": ratios (only if OCR ran)}
        "include_labels": sorted(include),
        "heading_levels": mode,
        # font_size mode: measured size per heading section ("s1", "s2"... = headings in order)
        **({"heading_font_sizes": {f"s{i}": p.font_size for i, p in enumerate(kept_headings, start=1)}}
           if sizes is not None else {}),
        "skipped_labels": dict(sorted(skipped.items())),   # body items not kept, by label
        "duplicates_dropped": duplicates,
        "body_rule": rule.model_dump() if rule else None,  # cache key, see _is_up_to_date
        "body": body,
    }
    title = doc_title(ddoc, fallback=pdf_path.stem)
    # cfg.parsing.title_overrides: Docling found no title, or a banner ("RTB Working Paper", "1").
    if override := title_overrides(cfg).get((corpus, pdf_path.stem)):
        meta["docling_title"], title = title, override
    meta["title_override"] = override            # cache key, see _is_up_to_date
    doc = assemble_doc(pdf_path.stem, corpus, title, pieces, meta)
    log.info("%s: %d pages, %d blocks, %d sections, %d chars (ocr=%s)",
             pdf_path.name, meta["pages"], len(doc.blocks), len(doc.sections), len(doc.text), ocr)
    return doc


@functools.cache
def _converter(full_page_ocr: bool = False) -> DocumentConverter:
    """One DocumentConverter per OCR mode, reused for every PDF: building one loads the layout,
    table and OCR models (the slow part); each conversion after that takes seconds on the GPU."""
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import OcrMode, PdfPipelineOptions
    from docling.document_converter import DocumentConverter, PdfFormatOption

    options = PdfPipelineOptions()
    if full_page_ocr:
        options.ocr_options.mode = OcrMode.FULL_PAGE
    return DocumentConverter(format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=options)})


def _convert(pdf_path: Path, include: set[str], full_page_ocr: bool):
    """Docling conversion followed by `collect_pieces`: (result, pieces, skipped, duplicates)."""
    result = _converter(full_page_ocr).convert(pdf_path)
    return result, *collect_pieces(result.document, include)


def _parser_name() -> str:
    return f"docling {version('docling')}"


def text_layer_ratios(ddoc: DoclingDocument, pieces: list[Piece]) -> dict[str, float]:
    """Health ratios of a conversion's text layer (stored in meta.text_layer)."""
    return {"replacement_char_ratio": round(replacement_char_ratio(ddoc), 5),
            "repeated_paragraph_ratio": round(repeated_paragraph_ratio(pieces), 5)}


def text_layer_problems(ratios: dict[str, float], cfg: Config) -> list[str]:
    """Why the text layer counts as broken (empty list = healthy, no OCR needed).

    Full-page OCR reads the rendered page instead of the PDF's text layer, which fixes:
      - unreadable characters (U+FFFD, "�"): fonts without a Unicode mapping. Lost ligatures alone
        stay far below the threshold ("a�ecting" in paper_4: 0.05%);
      - a duplicated hidden text layer (MDPI papers), which Docling turns into overlapping copies
        of paragraphs no dedup rule can untangle; it also glues page headers into paragraphs and
        swallows headings.
    The price is OCR noise (e.g. "3,1," for "3.1."), so it stays a fallback.
    """
    problems = []
    if ratios["replacement_char_ratio"] > cfg.parsing.ocr_max_replacement_char_ratio:
        problems.append(f"{ratios['replacement_char_ratio']:.1%} of the characters unreadable (U+FFFD)")
    if ratios["repeated_paragraph_ratio"] > cfg.parsing.ocr_max_repeated_paragraph_ratio:
        problems.append(f"{ratios['repeated_paragraph_ratio']:.1%} of the paragraphs repeated (duplicated text layer)")
    return problems


def _thresholds(cfg: Config) -> dict[str, float]:
    return {"replacement_char_ratio": cfg.parsing.ocr_max_replacement_char_ratio,
            "repeated_paragraph_ratio": cfg.parsing.ocr_max_repeated_paragraph_ratio}


def ocr_helps(auto: dict[str, float], full_page: dict[str, float], cfg: Config) -> bool:
    """Whether the full-page OCR conversion replaces the text layer: every ratio over its threshold
    in `auto` must come under the threshold or at least halve with OCR.

    When it doesn't, the "problem" is in the page itself, not in a broken layer: on the full corpus
    (2026-10-20) 25 of 38 OCR'd documents kept the same repeated-paragraph ratio after OCR (a form
    template printed 5 times, herbarium entries in an annex, ...). The text layer is exact, while
    OCR adds noise (garbled blocks in paper_8), so it is kept.
    """
    return all(full_page[k] <= max(limit, auto[k] / 2)
               for k, limit in _thresholds(cfg).items() if auto[k] > limit)


def replacement_char_ratio(ddoc: DoclingDocument) -> float:
    """Share of U+FFFD among the characters of all body text items."""
    texts = [item.text for item, _ in ddoc.iterate_items() if getattr(item, "text", "")]
    total = sum(map(len, texts))
    return sum(t.count("�") for t in texts) / total if total else 0.0


def repeated_paragraph_ratio(pieces: list[Piece]) -> float:
    """Share of long paragraphs (>= 100 chars) whose first 80 chars also occur in another one."""
    paragraphs = [p.text for p in pieces if p.type == "paragraph" and len(p.text) >= 100]
    joined = "\n".join(paragraphs)
    return sum(joined.count(p[:80]) > 1 for p in paragraphs) / len(paragraphs) if paragraphs else 0.0


def collect_pieces(ddoc: DoclingDocument, include: set[str]) -> tuple[list[Piece], Counter[str], int]:
    """Cleaned pieces in reading order, plus the labels skipped and the number of duplicates dropped.

    `iterate_items()` yields Docling's BODY layer only, so page headers, footers and page numbers
    (its FURNITURE layer) never show up here. Children of pictures (text inside figures) are not
    traversed either.
    """
    pieces: list[Piece] = []
    skipped: Counter[str] = Counter()
    duplicates = 0
    for item, _ in ddoc.iterate_items():
        label = item.label.value
        if label not in include:
            skipped[label] += 1
            continue
        text = clean_text(item_text(item, ddoc))
        if not text:                 # e.g. a text box that held only a bullet glyph
            skipped["(empty)"] += 1
            continue
        block_type = LABEL_BLOCK_TYPES[label]

        prev = pieces[-1] if pieces else None
        if (block_type == "paragraph" and prev is not None and prev.type == "paragraph"
                and min(len(text), len(prev.text)) >= DEDUP_MIN_CHARS):
            if text in prev.text:
                duplicates += 1
                continue
            if prev.text in text:    # the longer copy wins
                pieces[-1] = Piece(block_type, text, source=item)
                duplicates += 1
                continue

        pieces.append(Piece(block_type, text, source=item))
    return pieces, skipped, duplicates


def item_text(item: DocItem, ddoc: DoclingDocument) -> str:
    """Raw text of one Docling item; `clean_text` normalises it afterwards."""
    if item.label.value == "table":
        return table_text(item, ddoc)
    text = item.text
    marker = getattr(item, "marker", "")   # list items: "1.", "·" — Docling keeps them apart from the text
    if marker and not text.startswith(marker):
        text = f"{marker} {text}"
    return text


def table_text(item: TableItem, ddoc: DoclingDocument) -> str:
    """Linearise a table for CanonicalDoc.text — placeholder for a future version.

    TODO(future), notes from Docling 2.133 / docling-core 2.99:
      - `item.export_to_markdown(ddoc)` gives a GitHub-style markdown table, but PREPENDS the
        caption text, while `iterate_items` also yields the caption as its own item right after
        the table. Either skip "caption" items whose parent is a table, or render the cell grid
        (`item.data.grid`) without the caption.
      - Tables split across pages arrive as several TableItems ("Table 1. Cont."); consider
        merging them.
      - Then add "table": "table" to LABEL_BLOCK_TYPES and "table" to schema.DoclingLabel.
    """
    raise NotImplementedError("tables are not part of CanonicalDoc.text yet, see parsing.table_text")


_CONTROL_CHARS = re.compile(r"[\x00-\x1f\x7f-\x9f]")


def clean_text(text: str) -> str:
    """Normalise one item's text, BEFORE it gets offsets.

    - control characters become spaces (paper_8 extracts its bullet glyph as "\\x0f"), whitespace
      runs collapse to one space, the ends are stripped;
    - doubled text is collapsed: PDFs with a duplicated text layer give "3. Findings 3. Findings".
    """
    text = " ".join(_CONTROL_CHARS.sub(" ", text).split())
    words = text.split(" ")
    half = len(words) // 2
    if len(words) % 2 == 0 and words[:half] == words[half:]:
        text = " ".join(words[:half])
    return text


# "2 ", "2. ", "2.1 ", "2.1.3. " followed by a letter; also the OCR variants "3.Findings", "3,1, ".
_NUMBERED = re.compile(r"(\d{1,2}(?:[.,]\d{1,2}){0,4})[.,]?\s*(?=[^\W\d_])")
_APPENDIX_NUMBERED = re.compile(r"[A-Z]((?:\.\d{1,2}){1,4})\.?\s")   # "A.1 ", "B.2.3. "
_LETTERED = re.compile(r"\(?[a-z]\)\s")                         # "(a) ", "a) "


def infer_heading_levels(titles: list[str], mode: str = "numbering",
                         sizes: list[float | None] | None = None) -> list[int]:
    """Levels of the headings given in reading order, by cfg.parsing.heading_levels (`mode`).

    Docling gives level 1 to every heading of a PDF, so the level has to come from elsewhere:
      "flat":      1 for every heading.
      "numbering": "2. Methods" -> 1, "2.1 Data" -> 2, "2.1.3 Soils" -> 3, "A.1 Survey" -> 2,
                   "(a) All Centers" -> one below the last numbered heading ("2030 Vision" is
                   not numbering). Unnumbered headings ("Abstract", "References", every heading
                   of most reports) get 1.
      "font_size": numbering where present (the most reliable signal: "1." and "3.1." headings
                   can share one font size), `font_size_levels(sizes)` for the other headings.
    TODO: the PDF's bookmark outline, when present, would be another signal.
    """
    if mode == "flat":
        return [1] * len(titles)
    unnumbered = font_size_levels(sizes) if mode == "font_size" and sizes is not None else [1] * len(titles)
    levels: list[int] = []
    last_numbered: int | None = None
    for title, fallback in zip(titles, unnumbered):
        if m := _NUMBERED.match(title):
            level = last_numbered = len(re.split(r"[.,]", m.group(1)))
        elif m := _APPENDIX_NUMBERED.match(title):
            level = last_numbered = m.group(1).count(".") + 1
        elif last_numbered is not None and _LETTERED.match(title):
            level = last_numbered + 1
        else:
            level = fallback
        levels.append(level)
    return levels


def font_size_levels(sizes: list[float | None]) -> list[int]:
    """Heading levels from font sizes (bigger = higher), one per size given (None = unknown).

    - Clusters: distinct sizes sorted from big to small; a size within FONT_SIZE_TOLERANCE of
      the current cluster's centre (mean size, weighted by number of headings) joins it. The
      weighted centre stops a chain of close sizes from drifting (paper_4: 9.7 -> 9.3 -> 8.9
      would merge two levels if each size were only compared with its neighbour), and stops a
      one-off size at the top of a cluster (a title) from pulling it.
    - Only clusters shared by >= 2 headings define levels: the largest is level 1, the next 2,
      ..., capped at FONT_SIZE_MAX_LEVEL.
    - A one-off size (the document title, a journal banner like "ORIGINAL ARTICLE") gets the
      level of the first level-defining cluster at or below it, so a title bigger than every
      section heading is level 1 next to them, not a root above the whole document.
    - Unknown sizes (nothing measurable in the bbox) get the most common level.
    No level-defining cluster at all (e.g. every heading the same size) -> all 1.
    """
    counts = Counter(s for s in sizes if s is not None)
    clusters: list[list[float]] = []
    for size in sorted(counts, reverse=True):
        if clusters:
            members = clusters[-1]
            centre = sum(s * counts[s] for s in members) / sum(counts[s] for s in members)
            if centre - size <= FONT_SIZE_TOLERANCE * centre:
                members.append(size)
                continue
        clusters.append([size])
    defining = [i for i, cluster in enumerate(clusters) if sum(counts[s] for s in cluster) >= 2]
    if not defining:
        return [1] * len(sizes)

    level_of: dict[float, int] = {}
    for i, cluster in enumerate(clusters):
        # Clusters are sorted big -> small: the first defining cluster at or below cluster i,
        # or the smallest defining one if cluster i is smaller than all of them.
        rank = next((k for k, d in enumerate(defining) if d >= i), len(defining) - 1) + 1
        level_of.update(dict.fromkeys(cluster, min(rank, FONT_SIZE_MAX_LEVEL)))
    known = [level_of[s] for s in sizes if s is not None]
    most_common = Counter(known).most_common(1)[0][0]
    return [level_of[s] if s is not None else most_common for s in sizes]


def heading_font_sizes(pdf_path: Path, ddoc: DoclingDocument, items: list[DocItem]) -> list[float | None]:
    """Visual font size of each heading item, read from the PDF with pypdfium2 (None = unknown).

    Docling's document keeps no font information, but gives each item's page and bbox. The size
    is the median height of the "loose" character boxes (font ascent to descent, as rendered)
    whose centre lies in that bbox. pdfium's FPDFText_GetFontSize is useless here: most of these
    PDFs set size 1 and scale through the text matrix. Works for OCR'd docs too: a broken text
    layer (mojibake, duplicated) still has correctly sized glyphs; a scanned page has none -> None.
    """
    import pypdfium2 as pdfium

    pdf = pdfium.PdfDocument(pdf_path)
    try:
        page_chars: dict[int, list[tuple[float, float, float]]] = {}
        sizes: list[float | None] = []
        for item in items:
            heights: list[float] = []
            for prov in getattr(item, "prov", None) or []:
                if prov.page_no not in page_chars:
                    page_chars[prov.page_no] = _char_boxes(pdf[prov.page_no - 1])
                box = prov.bbox.to_bottom_left_origin(ddoc.pages[prov.page_no].size.height)
                heights += [h for x, y, h in page_chars[prov.page_no]
                            if box.l <= x <= box.r and box.b <= y <= box.t]
            sizes.append(round(statistics.median(heights), 1) if heights else None)
        return sizes
    finally:
        pdf.close()


def _char_boxes(page: Any) -> list[tuple[float, float, float]]:
    """(x centre, y centre, height) of the loose box of every visible character on a pdfium page."""
    textpage = page.get_textpage()
    try:
        boxes = []
        for i in range(textpage.count_chars()):
            if textpage.get_text_range(i, 1).isspace():
                continue
            left, bottom, right, top = textpage.get_charbox(i, loose=True)
            boxes.append(((left + right) / 2, (bottom + top) / 2, top - bottom))
        return boxes
    finally:
        textpage.close()


def title_overrides(cfg: Config) -> dict[tuple[str, str], str]:
    """cfg.parsing.title_overrides as {(corpus, doc_id): title}; empty without the file setting.
    Read on every call (a small CSV), so an edit is picked up by the next parse."""
    path = cfg.parsing.title_overrides
    if path is None:
        return {}
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return {(r["corpus"], r["doc_id"]): r["title"].strip() for r in rows if r["title"].strip()}


def doc_title(ddoc: DoclingDocument, fallback: str) -> str:
    """Docling's TITLE item if there is one, else the longest heading on page 1 (a journal banner
    like "ORIGINAL ARTICLE" often precedes the real title), else `fallback`."""
    first_page: list[str] = []
    for item, _ in ddoc.iterate_items():
        label = item.label.value
        if label == "title" and (title := clean_text(item.text)):
            return title
        if label == "section_header" and item.prov and item.prov[0].page_no == 1:
            first_page.append(clean_text(item.text))
    return max(first_page, key=len, default="") or fallback


# The label of a paragraph that opens with one: "Funding: This research was funded by ...". It must
# start with a letter: "(Additional file 1: Table S1) shows ..." is a sentence, not back matter
# (it cut paper_64 and paper_71 in the middle of their Results, 2026-10-20).
_LEAD_LABEL = re.compile(r"([^\W\d_][^:]{0,49}):\s")

# A lead label in the first quarter of the body is front matter that Docling placed after the start
# heading, e.g. PLOS ONE's first-page "Competing Interests: ..." footnote, which cut paper_75 to its
# first 921 chars. Real back-matter paragraphs come after the conclusions.
FRONT_LABEL_SHARE = 0.25

# A dropped section takes its subsections only while they stay under this share of the document.
# Above it the heading levels are wrong (a "Contents" or "Acknowledgments" heading set in a larger
# font than the chapters after it swallowed 50-99% of report_112, 127, 5, 103 and 114), so only
# its own text is dropped, up to the next heading.
DROP_MAX_SHARE = 0.2


def select_body(pieces: list[Piece], rule: BodyRule | None) -> tuple[list[Piece], dict[str, Any]]:
    """The pieces worth indexing and asking about, by one corpus's rule (cfg.parsing.body).

    Three steps, each off while its title list is empty (titles match as in `title_matches`):
      1. start_titles: drop everything before the first such heading. Papers: the sections that
         can open a paper (Introduction, Background, Methods...), so the title, authors,
         affiliations and abstract go. None -> no cut.
      2. end_titles: drop everything from the first such heading after the start, or the first
         paragraph whose lead label is one ("Funding: ...": MDPI prints its back matter as
         paragraphs inside the Conclusions section), outside the first FRONT_LABEL_SHARE of the
         body. None -> no cut. A cut and not a per-section drop, because a paper's back matter
         runs to the end and its headings are often unlisted ("Downloads", "Submit your
         manuscript...") or wrongly nested (paper_8).
      3. drop_titles / drop_title_prefixes: drop each such section with its subsections (up to the
         next heading of the same or a higher level, as in `build_section_tree`), wherever it is;
         only its own text when the subsections would exceed DROP_MAX_SHARE of the document.
         Reports have no fixed order (acronyms before the introduction, references after each
         chapter), so a cut there could lose real content.
    Returns the kept pieces and what was cut (stored as meta.body, to audit a rule on a corpus).
    """
    body: dict[str, Any] = {"start": None, "end": None, "dropped_sections": [], "dropped_own_text_only": [],
                            "chars_dropped": 0}
    if rule is None:
        return pieces, body
    chars = sum(len(p.text) for p in pieces)

    if rule.start_titles:
        start = next((i for i, p in enumerate(pieces)
                      if p.type == "heading" and title_matches(p.text, rule.start_titles)), None)
        if start is not None:
            body["start"] = pieces[start].text
            pieces = pieces[start:]

    if rule.end_titles:
        front = FRONT_LABEL_SHARE * sum(len(p.text) for p in pieces)
        seen = 0                             # chars of the body before piece i
        for i, p in enumerate(pieces):
            if p.type == "heading":
                marker = p.text
            elif p.type == "paragraph" and seen >= front and (m := _LEAD_LABEL.match(p.text)):
                marker = m.group(1)
            else:
                marker = None
            if marker is not None and title_matches(marker, rule.end_titles):
                body["end"] = marker
                pieces = pieces[:i]
                break
            seen += len(p.text)

    if rule.drop_titles or rule.drop_title_prefixes:
        total = sum(len(p.text) for p in pieces)
        kept: list[Piece] = []
        drop_level: int | None = None        # level of the section being dropped, if any
        own_text_only = False                # dropping only up to the next heading
        for i, p in enumerate(pieces):
            if p.type == "heading" and (drop_level is None or own_text_only or (p.level or 1) <= drop_level):
                drop_level, own_text_only = None, False
                if title_matches(p.text, rule.drop_titles) or title_has_prefix(p.text, rule.drop_title_prefixes):
                    drop_level = p.level or 1
                    body["dropped_sections"].append(p.text)
                    if _subtree_chars(pieces, i) > DROP_MAX_SHARE * total:
                        own_text_only = True
                        body["dropped_own_text_only"].append(p.text)
            if drop_level is None:
                kept.append(p)
        pieces = kept

    body["chars_dropped"] = chars - sum(len(p.text) for p in pieces)
    return pieces, body


def _subtree_chars(pieces: list[Piece], i: int) -> int:
    """Chars of the section that heading pieces[i] opens, subsections included: up to the next
    heading of the same or a higher level."""
    level = pieces[i].level or 1
    j = next((k for k in range(i + 1, len(pieces))
              if pieces[k].type == "heading" and (pieces[k].level or 1) <= level), len(pieces))
    return sum(len(p.text) for p in pieces[i:j])


def assemble_doc(doc_id: str, corpus: str, title: str, pieces: list[Piece],
                 meta: dict[str, Any] | None = None) -> CanonicalDoc:
    """Join the pieces into the canonical text, recording each block's offsets while appending.

    No Docling here, so tests can build a CanonicalDoc from hand-written pieces. A heading piece
    without a level counts as level 1.
    """
    parts: list[str] = []
    spans: list[tuple[BlockType, int, int]] = []
    headings: list[tuple[str, int, int]] = []
    pos = 0
    for piece in pieces:
        if parts:
            parts.append(SEPARATOR)
            pos += len(SEPARATOR)
        start, pos = pos, pos + len(piece.text)
        parts.append(piece.text)
        spans.append((piece.type, start, pos))
        if piece.type == "heading":
            headings.append((piece.text, piece.level or 1, start))
    text = "".join(parts)

    sections = build_section_tree(headings, text)
    # Sections are sorted by start, and a block belongs to the last section that starts at or
    # before it: a section only closes when the next heading opens a new one.
    starts = [s.start for s in sections]
    blocks = [Block(block_type, start, end, sections[bisect.bisect_right(starts, start) - 1].id)
              for block_type, start, end in spans]

    doc = CanonicalDoc(doc_id, corpus, title, text, sections, blocks, meta or {})
    validate_doc(doc)
    return doc


def build_section_tree(headings: list[tuple[str, int, int]], text: str) -> list[Section]:
    """Turn (title, level, start_offset) headings into Sections with end offsets and parents.

    A section runs from its heading to the next heading of the same or a higher level (smaller
    number), with trailing whitespace trimmed, so `text[start:end]` is heading + body.
    Text before the first heading gets a synthetic FRONT_MATTER section at level 1: a sibling of
    the top-level sections rather than a root above them, so it is a leaf like any other.
    Ids: "s0" = front matter, "s1", "s2", ... = the headings in reading order.
    """
    def trimmed(end: int) -> int:
        while end > 0 and text[end - 1].isspace():
            end -= 1
        return end

    sections: list[Section] = []
    front_end = trimmed(headings[0][2] if headings else len(text))
    if front_end > 0:
        sections.append(Section(FRONT_MATTER_ID, FRONT_MATTER_TITLE, 1, 0, front_end,
                                path=[FRONT_MATTER_TITLE]))

    open_sections: list[Section] = []        # the current heading path; levels strictly increase
    for i, (title, level, start) in enumerate(headings, start=1):
        while open_sections and open_sections[-1].level >= level:
            open_sections.pop().end = trimmed(start)
        parent = open_sections[-1] if open_sections else None
        section = Section(f"s{i}", title, level, start, end=len(text),
                          parent_id=parent.id if parent else None,
                          path=[*(parent.path if parent else []), title])
        sections.append(section)
        open_sections.append(section)
    for section in open_sections:
        section.end = trimmed(len(text))
    return sections


def validate_doc(doc: CanonicalDoc) -> None:
    """Raise ValueError if a CanonicalDoc invariant is broken (cheap, so run on every parse)."""
    n = len(doc.text)
    for x in [*doc.sections, *doc.blocks]:
        if not 0 <= x.start < x.end <= n:
            raise ValueError(f"{doc.doc_id}: empty or outside 0..{n}: {x}")
    for a, b in zip(doc.blocks, doc.blocks[1:]):
        if a.end > b.start:
            raise ValueError(f"{doc.doc_id}: blocks out of order or overlapping: {a} / {b}")
    sections = {s.id: s for s in doc.sections}
    for s in doc.sections:
        parent = sections.get(s.parent_id) if s.parent_id else None
        if s.parent_id and (parent is None or not parent.start <= s.start < s.end <= parent.end):
            raise ValueError(f"{doc.doc_id}: section {s.id} not inside its parent {s.parent_id}")
    for b in doc.blocks:
        s = sections.get(b.section_id)
        if s is None or not s.start <= b.start < b.end <= s.end:
            raise ValueError(f"{doc.doc_id}: block {b} not inside its section")


# Numbering in front of a heading, for title matching: "5. ", "3.1 ", "A.2 ", "(a) ".
_TITLE_NUMBERING = re.compile(r"^(?:\d{1,2}(?:[.,]\d{1,2})*|[A-Z](?:\.\d{1,2})+|\(?[a-z]\))[.,]?\s+")


def normalise_title(title: str) -> str:
    """"5. References:" -> "references": numbering, case and punctuation removed."""
    title = _TITLE_NUMBERING.sub("", title.strip(), count=1)
    return " ".join(re.sub(r"[^\w\s]", " ", title.lower()).split())


def title_matches(title: str, titles: list[str]) -> bool:
    """Whether `title` is one of `titles`, both sides through `normalise_title`.

    Whole titles, not prefixes ("contents" must not match "Contents of soil nitrogen"), but one
    short trailing identifier is allowed: "Appendix A", "Annex 2" and "Publications 2019" match
    "appendix", "annex" and "publications".
    """
    wanted = {normalise_title(t) for t in titles}
    title = normalise_title(title)
    head, _, last = title.rpartition(" ")
    return title in wanted or (head in wanted and len(last) <= 4)


def title_has_prefix(title: str, prefixes: list[str]) -> bool:
    """Whether the first word of `title` (through `normalise_title`) is one of `prefixes`:
    "Annex 2: Workshop agenda" and "Appendix A Consumer questionnaire" start with "annex" and
    "appendix", which `title_matches` misses because of the description after the identifier."""
    first = normalise_title(title).partition(" ")[0]
    return bool(first) and first in {normalise_title(p) for p in prefixes}


def is_skippable_section(section: Section, cfg: Config) -> bool:
    """True for References / Acknowledgements / TOC etc. (used by Q-A unit sampling, NOT chunking).

    For the sections cfg.parsing.body leaves in the text: chunkers still index them, we only
    avoid generating questions from them. Titles match as in `title_matches`; the whole path is
    checked, so the subsections of a skipped section are skipped too.
    """
    return any(title_matches(title, cfg.parsing.skip_section_titles) for title in section.path)


def parse_corpus(corpus: str, cfg: Config, limit: int | None = None) -> list[Path]:
    """Parse every PDF of a corpus, write data/parsed/<corpus>/<doc_id>.json, return the paths.

    `limit`: only the first N PDFs, sorted by file name, so a smoke test always picks the same ones.

    - doc_id = file stem: stable across runs (unlike the old loop index `research_Paper_{i}`,
      which shifted when a download failed) and readable in every later artefact.
    - Cache: a JSON is reused while `_is_up_to_date` holds; otherwise the PDF is parsed again.
    - One failing PDF does not stop the corpus: its traceback goes to the stage log and it is
      listed in data/parsed/<corpus>/_failures.jsonl (rewritten every run, so it lists the
      failures of the LAST run; `.jsonl` keeps it out of the `*.json` glob of later stages).
    - A JSON whose PDF is no longer in the corpus folder is deleted: later stages read every
      `*.json` there, so a document taken out of the corpus would otherwise stay in it.
    - The settings that decide the documents go to _settings.yaml first, before anything in the folder
      changes, so a run stopped by Ctrl+C resumes under the same record (`data_changes`). A record that
      already holds these settings stays as it is: it names the run that built the folder.
    """
    pdf_dir = cfg.paths.corpora[corpus]
    if not pdf_dir.is_dir():
        raise FileNotFoundError(f"corpus '{corpus}': folder {pdf_dir} not found")
    all_pdfs = sorted(p for p in pdf_dir.iterdir() if p.suffix.lower() == ".pdf")
    pdfs = all_pdfs[:limit]
    if not pdfs:
        raise FileNotFoundError(f"corpus '{corpus}': no PDFs in {pdf_dir}")
    out_dir = cfg.paths.data_dir / "parsed" / corpus
    data_record.ensure_record(out_dir, cfg, decides_documents(corpus), RECORD_SECTIONS)
    stems = {p.stem for p in all_pdfs}
    for orphan in sorted(out_dir.glob("*.json")):
        if orphan.stem not in stems:
            log.warning("%s: its PDF is no longer in %s, deleting the parsed JSON", orphan.name, pdf_dir)
            orphan.unlink()

    paths: list[Path] = []
    failures: list[dict[str, str]] = []
    cached = 0
    for i, pdf in enumerate(pdfs, start=1):
        out = out_dir / f"{pdf.stem}.json"
        if _is_up_to_date(out, corpus, cfg, pdf):
            paths.append(out)
            cached += 1
            progress.advance(skipped=True)           # no work: the time left is judged on the PDFs Docling reads
            continue
        log.info("[%d/%d] parsing %s", i, len(pdfs), pdf.name)
        try:
            write_json(out, parse_pdf(pdf, corpus, cfg))
        except Exception as e:       # Ctrl+C (KeyboardInterrupt) still stops the loop
            log.exception("%s: parsing failed", pdf.name)
            failures.append({"pdf": pdf.name, "error": f"{type(e).__name__}: {e}"})
            progress.advance()
            continue
        paths.append(out)
        progress.advance()

    write_jsonl(out_dir / "_failures.jsonl", failures)
    log.info("%s: %d parsed, %d up to date, %d failed", corpus, len(paths) - cached, cached, len(failures))
    if failures:
        log.warning("%s: %d PDF(s) failed, see %s", corpus, len(failures), out_dir / "_failures.jsonl")
    return paths


def _md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def _is_up_to_date(path: Path, corpus: str, cfg: Config, pdf: Path) -> bool:
    """Whether a cached JSON is what `parse_pdf` would produce now: the same PDF (its MD5, so a new
    file under an old name, or one parsed while still being copied, is parsed again), parser code
    (PARSER_VERSION), Docling version, include_labels, heading_levels, body rule and title
    override, and the same OCR decision under the current thresholds. Both passes' ratios are
    stored, so a threshold change only re-parses the PDFs whose decision flips (or that never had
    the OCR pass the new thresholds ask for). A missing or unreadable file is never up to date."""
    try:
        meta = json.loads(path.read_text(encoding="utf-8"))["meta"]
        if meta.get("pdf_md5") != _md5(pdf):
            return False
        text_layer = meta["text_layer"]
        if text_layer_problems(text_layer["auto"], cfg):
            if "full_page" not in text_layer:
                return False
            ocr = "full_page" if ocr_helps(text_layer["auto"], text_layer["full_page"], cfg) else "auto"
        else:
            ocr = "auto"
    except (OSError, ValueError, KeyError, TypeError):
        return False
    rule = cfg.parsing.body.get(corpus)
    return (meta.get("parser_version") == PARSER_VERSION
            and meta.get("parser") == _parser_name()
            and meta.get("include_labels") == sorted(cfg.parsing.include_labels)
            and meta.get("heading_levels") == cfg.parsing.heading_levels
            and meta.get("body_rule") == (rule.model_dump() if rule else None)
            and meta.get("title_override") == title_overrides(cfg).get((corpus, path.stem))
            and meta.get("ocr") == ocr)


def doc_id_clashes(cfg: Config, corpora: list[str]) -> list[str]:
    """The doc ids of `corpora`'s PDFs that another corpus of this data dir already has, each as
    "<this file> and <the other one>". Another corpus has an id when it is the name of one of its
    PDFs (configured corpora), of one of its parsed documents (every corpus in data/parsed/, also one
    left out of the config) or of a document with Q-A records (raw.provenance.json).

    Why: question ids are "<doc_id>:<unit_id>", without the corpus, so a shared id makes `gen-qa`
    skip the new document's units as done and the report merge two corpora's questions."""
    from chunkeval.qa.generation import qa_paths, read_provenance     # here: generation imports this module

    def pdfs(corpus: str) -> list[Path]:
        folder = cfg.paths.corpora[corpus]
        return sorted(p for p in folder.iterdir() if p.suffix.lower() == ".pdf") if folder.is_dir() else []

    owners: dict[str, list[tuple[str, str]]] = {}          # doc id -> (corpus, where it is), all corpora
    for corpus in cfg.paths.corpora:
        for pdf in pdfs(corpus):
            owners.setdefault(pdf.stem, []).append((corpus, str(pdf)))
    parsed = cfg.paths.data_dir / "parsed"
    for folder in sorted(parsed.iterdir()) if parsed.is_dir() else []:
        for doc in sorted(folder.glob("*.json")):
            if not doc.name.startswith("_"):
                owners.setdefault(doc.stem, []).append((folder.name, str(doc)))
    provenance = qa_paths(cfg)["provenance"]
    for key in read_provenance(provenance)[1]:
        corpus, doc_id = key.split("/", 1)
        owners.setdefault(doc_id, []).append((corpus, f"{provenance} ({key})"))

    clashes = []
    for corpus in corpora:
        for pdf in pdfs(corpus):
            other = next((where for c, where in owners[pdf.stem] if c != corpus), None)
            if other is not None:
                clashes.append(f"{pdf} and {other}")
    return clashes


# The sections of the record that `decides_documents` looks at.
RECORD_SECTIONS = ("parsing", "paths")


def decides_documents(corpus: str) -> Callable[[tuple[str, ...]], bool]:
    """Whether a config key (its parts) decides the parsed documents of `corpus`: everything under `parsing`
    but skip_section_titles (only gen-qa reads it) and another corpus's body rule; and the corpus's own PDF
    folder, because `parse_corpus` deletes the JSON of every document whose PDF isn't in it. A setting not
    listed as an exception counts, so a new one is guarded by default."""
    def decides(key: tuple[str, ...]) -> bool:
        if key[0] == "parsing":
            if key[1:2] == ("skip_section_titles",):
                return False
            return not (key[1:2] == ("body",) and len(key) > 2 and key[2] != corpus)
        return key[:3] == ("paths", "corpora", corpus)
    return decides


def data_changes(cfg: Config, secrets: Secrets, corpora: list[str],
                 limit: int | None = None) -> list[data_record.DataChange]:
    """The CLI's guard on the data folder (`cli.Stage.data_guard`, same arguments as `run`): for each corpus
    whose folder holds parsed documents, what a `parse` under this config would change against the record
    that folder keeps. Writes nothing; a folder without a record, or with one that can't be read, is a
    change without a comparison. A corpus without documents has nothing to protect."""
    changes = (data_record.check_folder(cfg.paths.data_dir / "parsed" / corpus, "*.json", cfg,
                                        decides_documents(corpus), RECORD_SECTIONS)
               for corpus in corpora)
    return [c for c in changes if c is not None]


def run(cfg: Config, secrets: Secrets, corpora: list[str], limit: int | None = None) -> None:
    """CLI entry (`chunkeval parse`): parse each corpus in `corpora`; `limit` PDFs per corpus.
    Refused before any PDF is parsed when one would share its doc id with another corpus
    (`doc_id_clashes`)."""
    clashes = doc_id_clashes(cfg, corpora)
    if clashes:
        raise RuntimeError(f"{len(clashes)} doc id(s) already used by another corpus: {'; '.join(clashes[:5])}"
                           f"{'; ...' if len(clashes) > 5 else ''}. Question ids are <doc_id>:<unit_id>, without "
                           f"the corpus, so give the new corpus's files their own prefix (docs/development.md, "
                           f"\"Configs for other experiments\")")
    total = 0                                  # the PDFs `parse_corpus` will go through (a missing folder fails there)
    for corpus in corpora:
        folder = cfg.paths.corpora[corpus]
        found = sum(p.suffix.lower() == ".pdf" for p in folder.iterdir()) if folder.is_dir() else 0
        total += found if limit is None else min(found, limit)
    progress.step("documents", total)
    for corpus in corpora:
        paths = parse_corpus(corpus, cfg, limit=limit)
        log.info("%s: %d documents parsed into %s", corpus, len(paths), cfg.paths.data_dir / "parsed" / corpus)


def load_doc(path: str | Path) -> CanonicalDoc:
    """Read a parsed JSON back into dataclasses (relative paths resolve against the repo root).

    Validated on load: every later stage trusts the offsets, so a hand-edited or corrupt file
    should fail here, not as a silently wrong chunk.
    """
    data = json.loads((REPO_ROOT / path).read_text(encoding="utf-8"))
    doc = CanonicalDoc(**{**data,
                          "sections": [Section(**s) for s in data["sections"]],
                          "blocks": [Block(**b) for b in data["blocks"]]})
    validate_doc(doc)
    return doc
