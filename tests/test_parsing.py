"""Invariants of CanonicalDoc (see parsing.CanonicalDoc docstring)."""
import random
import re
from dataclasses import replace

import pytest

from chunkeval.core.progress import track
from chunkeval.core.schema import BodyRule
from chunkeval.core.store import write_json
from chunkeval.corpus import parsing
from chunkeval.corpus.parsing import (FRONT_MATTER_ID, SEPARATOR, Piece, assemble_doc, doc_id_clashes, ocr_helps,
                                      run, select_body, title_has_prefix, title_matches, validate_doc)
from chunkeval.qa.generation import qa_paths


def H(text, level=1):
    return Piece("heading", text, level=level)


def P(text):
    return Piece("paragraph", text)


@pytest.mark.parametrize("title, matches", [
    ("5. References", True), ("REFERENCES:", True), ("Appendix A", True), ("Appendix 1", True),
    ("Publications 2019", True), ("Contents of soil nitrogen", False), ("Funding mechanisms", False),
])
def test_title_matches(title, matches):
    assert title_matches(title, ["references", "appendix", "publications", "contents", "funding"]) is matches


PAPERS = BodyRule(start_titles=["introduction", "background"],
                  end_titles=["references", "appendix", "funding", "author contributions"])


def test_paper_body_is_introduction_to_conclusions():
    pieces = [H("A title"), P("Authors"), H("Abstract"), P("We study X."),
              H("1. Introduction"), P("Intro."), H("2. Conclusions"), P("Done."),
              P("Author Contributions: A.B. wrote it."), P("Funding: None."),
              H("Appendix A"), P("Survey."), H("References"), P("Smith 2020.")]
    kept, body = select_body(pieces, PAPERS)
    assert [p.text for p in kept] == ["1. Introduction", "Intro.", "2. Conclusions", "Done."]
    assert (body["start"], body["end"]) == ("1. Introduction", "Author Contributions")
    assert body["chars_dropped"] == sum(len(p.text) for p in pieces) - sum(len(p.text) for p in kept)


def test_paper_body_starts_at_background():
    kept, body = select_body([H("Abstract"), P("x"), H("Background"), P("y")], PAPERS)
    assert body["start"] == "Background" and [p.text for p in kept] == ["Background", "y"]


def test_paper_without_anchors_is_kept_whole():
    pieces = [P("Untitled text"), H("Results"), P("Numbers.")]
    kept, body = select_body(pieces, PAPERS)
    assert kept == pieces and body["start"] is None and body["end"] is None


def test_end_marker_before_the_start_is_ignored():
    """A "Funding:" line on the title page must not cut the paper."""
    pieces = [P("Funding: on page 1."), H("Introduction"), P("Intro."), H("References"), P("Smith.")]
    kept, _ = select_body(pieces, PAPERS)
    assert [p.text for p in kept] == ["Introduction", "Intro."]


def test_report_drops_sections_with_their_subsections():
    m = "m" * 500                               # the report's text, so the dropped sections stay small
    pieces = [H("Contents", 2), P("toc"), H("Message", 1), P(m),
              H("Publications 2019", 1), H("Selected titles", 3), P("Smith 2019."),
              H("Finance", 1), P("$")]
    kept, body = select_body(pieces, BodyRule(drop_titles=["contents", "publications"]))
    assert [p.text for p in kept] == ["Message", m, "Finance", "$"]
    assert body["dropped_sections"] == ["Contents", "Publications 2019"]
    assert body["dropped_own_text_only"] == []


def test_a_dropped_section_never_swallows_the_document():
    """report_112: "Table of contents" in a larger font than the chapters after it, so they all look
    like its subsections; over DROP_MAX_SHARE only its own text goes."""
    pieces = [H("Table of contents", 1), P("Introduction ... 3"), H("Introduction", 2), P("x" * 300),
              H("Results", 2), P("y" * 300), H("References", 2), P("Smith 2020.")]
    kept, body = select_body(pieces, BodyRule(drop_titles=["table of contents", "references"]))
    assert [p.text for p in kept] == ["Introduction", "x" * 300, "Results", "y" * 300]
    assert body["dropped_own_text_only"] == ["Table of contents"]


def test_drop_title_prefixes():
    pieces = [H("Results", 1), P("r" * 500), H("Annex 2: Workshop agenda", 1), P("8:30 Opening"),
              H("Appendix A Consumer questionnaire", 1), P("Q1"), H("Annexed land", 1), P("kept")]
    kept, body = select_body(pieces, BodyRule(drop_title_prefixes=["annex", "appendix"]))
    assert [p.text for p in kept] == ["Results", "r" * 500, "Annexed land", "kept"]
    assert body["dropped_sections"] == ["Annex 2: Workshop agenda", "Appendix A Consumer questionnaire"]


@pytest.mark.parametrize("title, matches", [
    ("Annex 2: Workshop agenda", True), ("ANNEX", True), ("Appendix A Consumer questionnaire", True),
    ("Annexed land", False), ("The annex", False), ("", False),
])
def test_title_has_prefix(title, matches):
    assert title_has_prefix(title, ["annex", "appendix"]) is matches


def test_a_parenthesis_is_not_a_lead_label():
    """paper_64: "(Additional file 1: Table S1) ..." opens a Results paragraph, it is not back matter."""
    pieces = [H("Background"), P("b" * 200), H("Results"), P("(Additional file 1: Table S1) shows it."),
              P("r" * 200), P("Additional file 1: Table S1."), H("References"), P("Smith.")]
    kept, body = select_body(pieces, BodyRule(start_titles=["background"], end_titles=["additional file", "references"]))
    assert body["end"] == "Additional file 1" and kept[-1].text == "r" * 200


def test_a_lead_label_in_the_first_quarter_is_front_matter():
    """paper_75: PLOS ONE's "Competing Interests: ..." footnote lands right after the Introduction heading."""
    pieces = [H("Introduction"), P("Competing Interests: The authors declare none."), P("i" * 400),
              H("Results"), P("r" * 400), P("Funding: Agency X."), H("References"), P("Smith.")]
    rule = BodyRule(start_titles=["introduction"], end_titles=["competing interests", "funding", "references"])
    kept, body = select_body(pieces, rule)
    assert body["end"] == "Funding" and [p.text for p in kept][-1] == "r" * 400


@pytest.mark.parametrize("auto, full_page, helps", [
    ({"replacement_char_ratio": 0.05, "repeated_paragraph_ratio": 0.01},
     {"replacement_char_ratio": 0.0, "repeated_paragraph_ratio": 0.015}, True),     # report_2: fixed
    ({"replacement_char_ratio": 0.0, "repeated_paragraph_ratio": 0.58},
     {"replacement_char_ratio": 0.0, "repeated_paragraph_ratio": 0.11}, True),      # report_77: more than halved
    ({"replacement_char_ratio": 0.0, "repeated_paragraph_ratio": 0.07},
     {"replacement_char_ratio": 0.0, "repeated_paragraph_ratio": 0.042}, True),     # paper_52: under the threshold
    ({"replacement_char_ratio": 0.0, "repeated_paragraph_ratio": 0.43},
     {"replacement_char_ratio": 0.0, "repeated_paragraph_ratio": 0.43}, False),     # report_133: repeats are real
    ({"replacement_char_ratio": 0.0, "repeated_paragraph_ratio": 0.067},
     {"replacement_char_ratio": 0.0, "repeated_paragraph_ratio": 0.054}, False),    # report_140
])
def test_ocr_helps(cfg, auto, full_page, helps):
    assert ocr_helps(auto, full_page, cfg) is helps


def test_selected_body_assembles_into_a_valid_doc():
    """The cut happens before offsets exist, so the invariants hold on the trimmed text."""
    kept, _ = select_body([P("Abstract"), H("Introduction"), P("Intro."), H("References"), P("x")], PAPERS)
    doc = assemble_doc("d", "papers", "t", kept)       # validate_doc runs inside
    assert doc.text == "Introduction\n\nIntro." and doc.sections[0].title == "Introduction"


# --- doc ids, unique across corpora ---------------------------------------------------------------

@pytest.fixture
def corpora(cfg, tmp_path):
    """cfg with data/ and both corpora's PDF folders in tmp_path: papers/paper_1.pdf, reports/report_1.pdf
    (empty files: the check never opens them)."""
    cfg.paths.data_dir = tmp_path / "data"
    cfg.paths.corpora = {corpus: tmp_path / "pdfs" / corpus for corpus in cfg.paths.corpora}
    for corpus, name in (("papers", "paper_1"), ("reports", "report_1")):
        cfg.paths.corpora[corpus].mkdir(parents=True)
        (cfg.paths.corpora[corpus] / f"{name}.pdf").write_bytes(b"")
    return cfg


def test_distinct_doc_ids_pass(corpora):
    write_json(corpora.paths.data_dir / "parsed" / "papers" / "paper_1.json", {})     # the corpus's own document
    assert doc_id_clashes(corpora, ["papers", "reports"]) == []


@pytest.mark.parametrize("other, named", [
    ("pdf", "pdfs/reports/x.pdf"), ("parsed", "data/parsed/theses/x.json"),
    ("records", "data/qa/raw.provenance.json (theses/x)")])
def test_doc_id_of_another_corpus_is_refused(corpora, other, named):
    """A PDF named like another corpus's document is refused before anything is parsed: a PDF of a
    configured corpus, a parsed document of a corpus left out of the config, or a document with
    Q-A records."""
    cfg = corpora
    (cfg.paths.corpora["papers"] / "x.pdf").write_bytes(b"")
    if other == "pdf":
        (cfg.paths.corpora["reports"] / "x.pdf").write_bytes(b"")
    elif other == "parsed":
        write_json(cfg.paths.data_dir / "parsed" / "theses" / "x.json", {})
    else:
        write_json(qa_paths(cfg)["provenance"], {"settings_by_corpus": {}, "docs": {"theses/x": "sha"}})
    with pytest.raises(RuntimeError, match=r"1 doc id\(s\) already used by another corpus: \S*/pdfs/papers/x\.pdf and "
                                           rf"\S*/{re.escape(named)}\. Question ids"):
        run(cfg, None, corpora=["papers"])
    assert not (cfg.paths.data_dir / "parsed" / "papers").exists()


def test_parse_reports_every_pdf_of_the_selected_corpora_after_the_limit(corpora, steps, tiny_doc, monkeypatch, tmp_path):
    """The step counts the PDFs `run` will go through (`--limit` applied per corpus), each when it is cached, parsed
    or failed; only the cached ones are `skipped` (no work, so no rate), a failed PDF was work. Docling is replaced;
    paper_1 counts as cached, paper_2 fails."""
    (corpora.paths.corpora["papers"] / "paper_2.pdf").write_bytes(b"")
    (corpora.paths.corpora["reports"] / "report_2.pdf").write_bytes(b"")

    def parse_pdf(pdf, corpus, cfg):
        if pdf.stem == "paper_2":
            raise ValueError("unreadable")
        return replace(tiny_doc, doc_id=pdf.stem, corpus=corpus)
    monkeypatch.setattr(parsing, "parse_pdf", parse_pdf)
    monkeypatch.setattr(parsing, "_is_up_to_date", lambda out, corpus, cfg, pdf: pdf.stem == "paper_1")

    with track(corpora, "parse", tmp_path / "parse.log") as tracker:
        run(corpora, None, corpora=["papers", "reports"], limit=1)               # paper_1 (cached) and report_1
        assert (tracker.record["done"], tracker.record["skipped"]) == (2, 1)
        run(corpora, None, corpora=["papers", "reports"])                        # all 4: cached, failed, 2 parsed
        assert (tracker.record["done"], tracker.record["skipped"]) == (4, 1)     # the failed PDF was work
        run(corpora, None, corpora=["reports"])
        assert (tracker.record["done"], tracker.record["skipped"]) == (2, 0)     # only the selected corpus
    assert steps == [("documents", 2), ("documents", 4), ("documents", 2)]


# --- CanonicalDoc invariants ----------------------------------------------------------------------
# `validate_doc` enforces them on every parse and load. Each test checks its invariant directly on
# assembled documents, then that `validate_doc` refuses a document that breaks it.

INVARIANT_CASES = {
    "front matter before the first heading": [P("Title page"), P("Authors"), H("1. Introduction"), P("i")],
    "no heading": [P("a"), P("b")],
    "one block": [P("x")],
    "headings only": [H("A"), H("A.1 B", 2), H("C")],
    "a skipped level": [H("1. A"), H("1.1.1 Deep", 3), P("d"), H("1.2 B", 2), P("b"), H("2. C"), P("c")],
    "a deep first heading": [H("Sub", 3), P("s"), H("Top"), P("t")],
    "a heading last": [P("x"), H("1. Intro"), P("i"), H("Annex")],
    "a heading without level": [Piece("heading", "No level"), P("x"), H("Sub", 2), P("y")],
}


def _random_pieces(rng: random.Random) -> list[Piece]:
    """1-25 pieces as `clean_text` leaves them (single spaces, no blank ends); headings at random levels."""
    pieces = []
    for _ in range(rng.randint(1, 25)):
        text = " ".join(rng.choice(["rice", "yield", "a", "2.1", "Sahel", "(a)"]) for _ in range(rng.randint(1, 8)))
        if rng.random() < 0.35:
            pieces.append(Piece("heading", text, level=rng.choice([None, 1, 2, 3, 4])))
        else:
            pieces.append(Piece(rng.choice(["paragraph", "list_item"]), text))
    return pieces


def _built_docs():
    """(name, pieces, doc) for the cases above and 200 seeded random documents."""
    rng = random.Random(0)
    cases = [*INVARIANT_CASES.items(), *((f"random {i}", _random_pieces(rng)) for i in range(200))]
    return [(name, pieces, assemble_doc("d", "papers", "t", pieces)) for name, pieces in cases]


def _refused(doc, match, **changes):
    """`validate_doc` raises on `doc` with `changes` (new blocks/sections lists) applied."""
    with pytest.raises(ValueError, match=match):
        validate_doc(replace(doc, **changes))


def test_block_and_section_offsets_within_text():
    """Every Block/Section has 0 <= start < end <= len(text), and the offsets point at the right text:
    a block at its piece, a section at its heading."""
    for name, pieces, doc in _built_docs():
        for x in [*doc.sections, *doc.blocks]:
            assert 0 <= x.start < x.end <= len(doc.text), (name, x)
        assert [doc.text[b.start:b.end] for b in doc.blocks] == [p.text for p in pieces], name
        for s in doc.sections:
            assert s.id == FRONT_MATTER_ID or doc.text.startswith(s.title, s.start), (name, s)

    doc = assemble_doc("d", "papers", "t", INVARIANT_CASES["a skipped level"])
    b, s = doc.blocks, doc.sections
    _refused(doc, "empty or outside", blocks=[replace(b[0], end=b[0].start), *b[1:]])
    _refused(doc, "empty or outside", blocks=[*b[:-1], replace(b[-1], end=len(doc.text) + 1)])
    _refused(doc, "empty or outside", sections=[replace(s[0], start=-1), *s[1:]])


def test_blocks_sorted_and_disjoint():
    """Blocks are in reading order and never overlap: they cover the text in piece order, with exactly one
    SEPARATOR between two blocks and nothing else outside them."""
    for name, _, doc in _built_docs():
        assert doc.blocks[0].start == 0 and doc.blocks[-1].end == len(doc.text), name
        for a, b in zip(doc.blocks, doc.blocks[1:]):
            assert doc.text[a.end:b.start] == SEPARATOR, (name, a, b)

    doc = assemble_doc("d", "papers", "t", INVARIANT_CASES["a skipped level"])
    b = doc.blocks
    _refused(doc, "out of order or overlapping", blocks=[b[1], b[0], *b[2:]])
    _refused(doc, "out of order or overlapping", blocks=[b[0], replace(b[1], start=b[0].end - 1), *b[2:]])


def test_section_contains_children():
    """A section's range contains all of its child sections and blocks, also those of its subsections,
    and a block belongs to the innermost section around it."""
    def outward(section, by_id):            # the section, its parent, ... up to the root
        while section is not None:
            yield section
            section = by_id.get(section.parent_id)

    for name, _, doc in _built_docs():
        by_id = {s.id: s for s in doc.sections}
        for child in doc.sections:
            for s in outward(by_id.get(child.parent_id), by_id):
                assert s.level < child.level and s.start <= child.start < child.end <= s.end, (name, s, child)
        for b in doc.blocks:
            for s in outward(by_id[b.section_id], by_id):
                assert s.start <= b.start < b.end <= s.end, (name, s, b)
            assert not any(c.parent_id == b.section_id and c.start <= b.start < c.end for c in doc.sections), (name, b)

    doc = assemble_doc("d", "papers", "t", INVARIANT_CASES["a skipped level"])
    s, b = doc.sections, doc.blocks                   # s1 "1. A" holds s2 "1.1.1 Deep" and s3 "1.2 B"
    assert [x.parent_id for x in s] == [None, "s1", "s1", None]
    _refused(doc, "section s3 not inside its parent s1", sections=[*s[:2], replace(s[2], end=s[3].end), s[3]])
    _refused(doc, "not inside its section", blocks=[*b[:-1], replace(b[-1], section_id="s1")])
    _refused(doc, "not inside its section", blocks=[*b[:-1], replace(b[-1], section_id="s9")])


# Two pages (0-based) of a corpus report, and its page furniture there as patterns, "{page}" = the printed page
# number. Docling's layout model misses some furniture in other reports: it labels the first half of report_7's
# running header a section_header on some pages, so the parsed report_7 (28 pages) has it 12 times as a heading.
FURNITURE = {
    "report_34": ([4, 5], [r"AgriSpin Deliverable 1\.4", r"(?m)^{page}$"]),         # header; page number alone
    "report_112": ([4, 5], [r"Report of CIRAD mission", r"Land field mission, June 2019 {page}"]),   # footer + number
}


@pytest.fixture(scope="module")
def docling_on_cpu():
    """`parse_pdf`'s converter on the CPU (DOCLING_DEVICE), so the offline tests never take the GPU: built once per
    module and dropped at its end. Skips when Docling's models can't be loaded (offline before the first download)."""
    from docling.datamodel.base_models import InputFormat

    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("DOCLING_DEVICE", "cpu")
        parsing._converter.cache_clear()
        try:
            try:
                parsing._converter(False).initialize_pipeline(InputFormat.PDF)    # positional: parse_pdf's cache key
            except OSError as e:
                pytest.skip(f"Docling's models unavailable: {e}")
            yield
        finally:
            parsing._converter.cache_clear()


@pytest.mark.parametrize("stem", FURNITURE)
def test_page_furniture_dropped(stem, docling_on_cpu, cfg, tmp_path):
    """Page headers/footers/page numbers from a real report PDF do not appear in text: two pages of a corpus report,
    copied to tmp_path and parsed by `parse_pdf`. Each pattern must be on each page of the copy first, or the test
    would prove nothing. Skips without the corpus PDF."""
    import pypdfium2 as pdfium

    source = cfg.paths.corpora["reports"] / f"{stem}.pdf"
    if not source.is_file():
        pytest.skip(f"{source} not found: the corpus isn't on this machine")
    pages, furniture = FURNITURE[stem]
    excerpt = tmp_path / source.name
    src, pdf = pdfium.PdfDocument(source), pdfium.PdfDocument.new()
    try:
        pdf.import_pages(src, pages)
        pdf.save(excerpt)
        layer = ["\n".join(" ".join(line.split()) for line in pdf[i].get_textpage().get_text_range().splitlines())
                 for i in range(len(pdf))]
    finally:
        pdf.close()
        src.close()

    doc = parsing.parse_pdf(excerpt, "reports", cfg)
    for page, page_text in zip(pages, layer):
        for pattern in (p.replace("{page}", str(page + 1)) for p in furniture):
            assert re.search(pattern, page_text), f"{pattern!r} not on page {page + 1} of {stem}: other pages needed"
            assert not re.search(pattern, doc.text), f"{pattern!r} is in the text"
