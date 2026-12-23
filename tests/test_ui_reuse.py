"""ui/reuse.py — what a new experiment's data folder takes over from the folder of the experiment it is made from: the
parsed documents, the generated and kept questions and the two caches, each only when it is still valid; the source
that is only read; the folder that is made whole or not at all; the refusal while a stage writes the source; and the
preview.

All offline, under tmp_path: the source's PDFs, data folder, configs and lock are built there (`Source`, with the
stages' own writers where they have one), and the new data folders are made in a temp data root. No test here or in the
files that use `Source` asks Ollama: the digests are what `digest` says.
"""
import errno
import hashlib
import json
import os
import shutil
import sys
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pytest
import yaml

from chunkeval import status
from chunkeval.core import config, llm
from chunkeval.core.config import Secrets
from chunkeval.core.lock import LOCK_NAME, stage_lock
from chunkeval.core.schema import REPO_ROOT
from chunkeval.core.store import append_jsonl, read_jsonl, write_json, write_jsonl
from chunkeval.corpus import embedding, parsing
from chunkeval.corpus.parsing import Piece, assemble_doc
from chunkeval.qa import filtering, generation
from chunkeval.qa.generation import DroppedUnit, QAPair
from chunkeval.ui import reuse, runner, setup
from test_filtering import FakeCritic, fake_embed, stage_pairs, strict_on_generic
from test_status import parsed_meta

pytestmark = pytest.mark.usefixtures("repo_prompts_untouched")

CORPORA = ("papers", "reports")


def digest(base_url, model) -> str:
    return f"sha256:{model}"


def tree(folder: Path) -> dict[str, bytes]:
    """Every file under `folder`, by its path in it."""
    return {str(p.relative_to(folder)): p.read_bytes() for p in sorted(folder.rglob("*")) if p.is_file()}


class Source:
    """An experiment (`default.yaml`, run `exp-a`) with two PDFs in each collection and, in its data folder, what
    `parse`, `gen-qa` and `filter-qa` leave for them: per document two generated questions and a dropped unit, the
    first question kept and the second rejected; the critic's answers and the vectors of the duplicate check."""

    def __init__(self, ui_configs, tmp_path: Path, docs: int = 2) -> None:
        self.configs = ui_configs
        self.root = tmp_path / "data_root"
        self.prompts_root = tmp_path / "prompts_root"           # where a save puts an experiment's own prompts
        pdfs = {corpus: tmp_path / "pdfs" / corpus for corpus in CORPORA}
        for corpus, folder in pdfs.items():
            folder.mkdir(parents=True)
            for n in range(1, docs + 1):
                (folder / f"{corpus}_{n}.pdf").write_bytes(f"%PDF {corpus}_{n}".encode())
        # Prompts and titles of its own, which a test can change.
        self.titles = tmp_path / "titles.csv"
        self.titles.write_text("corpus,doc_id,title\n", encoding="utf-8")
        ui_configs.write(corpora={c: str(p) for c, p in pdfs.items()})
        self.prompts = {}
        for name in ("qa_generation", "qa_critic"):
            self.prompts[name] = tmp_path / f"{name}.md"
            self.prompts[name].write_bytes((REPO_ROOT / "prompts" / f"{name}.md").read_bytes())
        self.edit(lambda raw: (raw["parsing"].update(title_overrides=str(self.titles)),
                               raw["prompts"].update({name: str(p) for name, p in self.prompts.items()})))
        self.build()

    @property
    def cfg(self):
        return self.configs.load()

    @property
    def data(self) -> Path:
        return self.cfg.paths.data_dir

    def edit(self, change) -> None:
        path = self.configs.configs_dir / "default.yaml"
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        change(raw)
        path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")

    def pdf(self, corpus: str, n: int) -> Path:
        return self.cfg.paths.corpora[corpus] / f"{corpus}_{n}.pdf"

    def build(self) -> None:
        cfg = self.cfg
        gen, kept = generation.qa_paths(cfg), filtering.filter_paths(cfg)
        settings = generation.provenance(cfg, digest(None, cfg.llm.qa_generator.model))
        critic = filtering.critic_settings(cfg, None, ask=digest)
        hashes, filtered, rejected, vectors = {}, [], [], {}
        for corpus, folder in cfg.paths.corpora.items():
            for pdf in sorted(folder.glob("*.pdf")):
                doc_id = pdf.stem
                doc = assemble_doc(doc_id, corpus, f"Title of {doc_id}", [Piece("heading", "1. Results", level=1),
                                                                          Piece("paragraph", f"Rice in {doc_id}.")])
                doc.meta = parsed_meta(cfg, corpus, doc_id)
                write_json(self.data / "parsed" / corpus / f"{doc_id}.json", doc)
                hashes[f"{corpus}/{doc_id}"] = generation.text_sha256(doc)
                for n, outcome in enumerate((filtered, rejected)):
                    pair = QAPair(id=f"{doc_id}:u{n}", doc_id=doc_id, corpus=corpus, unit_id=f"u{n}",
                                  question=f"Which crop, {doc_id} {n}?", answer="Rice.", question_type="factoid")
                    append_jsonl(gen["raw"], pair)
                    pair.meta["filter"] = {"critic": {"score": 5 - n}}
                    outcome.append(pair)
                    if n == 0:
                        vectors.setdefault(corpus, {})[filtering.question_key(pair.question)] = np.eye(
                            4, dtype=np.float32)[0]
                append_jsonl(gen["dropped"], DroppedUnit(id=f"{doc_id}:u9", doc_id=doc_id, corpus=corpus,
                                                         unit_id="u9", kind="single", reason="skip", detail=""))
            write_json(self.data / "parsed" / corpus / "_settings.yaml", {"not": "to be copied"})
            write_jsonl(self.data / "parsed" / corpus / "_failures.jsonl", [])
        generation.write_provenance(gen["provenance"], {c: settings for c in cfg.paths.corpora}, hashes)
        write_jsonl(kept["filtered"], filtered)
        write_jsonl(kept["rejected"], rejected)
        write_json(kept["provenance"], {"settings_by_corpus": {c: filtering.filter_settings(cfg, critic)
                                                               for c in cfg.paths.corpora}})
        write_jsonl(kept["critic"], [{"key": f"key-{n}", "output": {}} for n in range(3)])
        for corpus, found in vectors.items():
            filtering.save_dedup_cache(cfg, corpus, embedding.load_specs(cfg)[cfg.embedding.primary].settings, found)
        # What the other stages leave, which is never copied.
        write_jsonl(self.data / "chunks" / "papers" / "character_overlap.jsonl", [{"text": "x"}])
        write_json(self.data / "embeddings" / "queries" / "bge_m3" / "papers.json", {})

    def save(self, values=None, name="new-run", copy=True) -> tuple[Path, "reuse.Copied | None"]:
        """Save from the Setup form, with a data folder of its own; returns the config and what was copied."""
        source = setup.load_source(self.configs.configs_dir, self.configs.configs_dir / "default.yaml")
        got: list = []
        path = setup.save(self.configs.configs_dir, source, values or {}, name, True, self.root,
                          on_copy=got.append if copy else None, prompts_root=self.prompts_root)
        return path, (got[0] if got else None)

    def new_cfg(self, name="new-run"):
        """The new experiment's config on the folder that was made (it names `data/<name>` under the repo)."""
        cfg = config.load_config(self.configs.configs_dir / f"{name}.yaml")
        cfg.paths.data_dir = self.root / name
        return cfg

    def configs_now(self) -> list[str]:
        return sorted(p.name for p in self.configs.configs_dir.iterdir())


@pytest.fixture
def source(ui_configs, tmp_path) -> Source:
    return Source(ui_configs, tmp_path)


@pytest.fixture(autouse=True)
def no_ollama(monkeypatch):
    monkeypatch.setattr(llm, "ollama_model_digest", digest)
    monkeypatch.setattr(filtering, "ollama_model_digest", digest)


def counts(copied) -> dict[str, tuple[int, int, int]]:
    return {c.name: (c.documents, c.generated, c.kept) for c in copied.collections}


def left_out(copied) -> str:
    return "\n".join(copied.left_out)


def ids(path: Path) -> list[str]:
    return [r["id"] for r in read_jsonl(path)] if path.exists() else []


ALL = {"papers": (2, 4, 2), "reports": (2, 4, 2)}


# --------------------------------------------------------------------------------------
# What is copied
# --------------------------------------------------------------------------------------

def test_a_changed_chunk_size_copies_everything_and_the_stages_say_up_to_date(source):
    path, copied = source.save({"target_tokens": 300})
    assert path.name == "new-run.yaml" and path.exists()
    assert copied.folder == source.root / "new-run" and counts(copied) == ALL and copied.left_out == ()
    assert [c.pdfs for c in copied.collections] == [2, 2]
    assert copied.also == (reuse.CRITIC_ANSWERS, reuse.DEDUP_VECTORS)

    cfg = source.new_cfg()
    secrets = Secrets(ollama_base_url="http://ollama.test/v1")
    for check in (status.check_parse, status.check_gen_qa, status.check_filter_qa):
        assert check(cfg, secrets).state == "up_to_date", check(cfg, secrets)
    assert parsing.data_changes(cfg, secrets, list(CORPORA)) == []           # parse needs no --accept-config
    assert filtering.data_changes(cfg, secrets, list(CORPORA)) == []
    for corpus in CORPORA:
        record = yaml.safe_load((cfg.paths.data_dir / "parsed" / corpus / "_settings.yaml").read_text("utf-8"))
        assert record["run_id"] == "new-run" and record["chunking"]["target_tokens"] == 300
        vectors = filtering.load_dedup_cache(cfg, corpus, embedding.load_specs(cfg)["bge_m3"].settings)
        assert len(vectors) == 2

    old = tree(source.data)
    new = tree(copied.folder)
    assert set(new) == {                                                      # and nothing else
        *(f"parsed/{c}/{c}_{n}.json" for c in CORPORA for n in (1, 2)), *(f"parsed/{c}/_settings.yaml"
                                                                          for c in CORPORA),
        "qa/raw.jsonl", "qa/gen_dropped.jsonl", "qa/raw.provenance.json", "qa/filtered.jsonl", "qa/rejected.jsonl",
        "qa/filtered.provenance.json", "qa/critic_scores.jsonl",
        *(f"embeddings/dedup/bge_m3/{c}.{e}" for c in CORPORA for e in ("npy", "json"))}
    for name in new:
        if not name.endswith("_settings.yaml"):
            assert new[name] == old[name], name                               # the records keep their format


def test_the_source_is_only_read_and_the_copies_are_files_of_their_own(source):
    before = tree(source.data)
    times = {p: p.stat().st_mtime_ns for p in source.data.rglob("*")}
    _, copied = source.save()
    assert tree(source.data) == before and {p: p.stat().st_mtime_ns for p in source.data.rglob("*")} == times
    inodes = {p.stat().st_ino for p in source.data.rglob("*") if p.is_file()}
    files = [p for p in copied.folder.rglob("*") if p.is_file()]
    assert files and not [p for p in files if p.is_symlink() or p.stat().st_ino in inodes]
    for name in ("raw.jsonl", "critic_scores.jsonl"):                       # the stages append to these
        append_jsonl(copied.folder / "qa" / name, {"id": "more", "key": "more"})
    assert tree(source.data) == before


def test_the_new_folder_has_the_permissions_of_any_folder(source):
    _, copied = source.save()
    plain = source.root / "plain"
    plain.mkdir()
    assert copied.folder.stat().st_mode == plain.stat().st_mode
    assert sorted(p.name for p in source.root.iterdir()) == ["new-run", "plain"]        # nothing hidden is left


def test_without_on_copy_or_without_a_folder_of_its_own_nothing_is_copied(source):
    path, copied = source.save(copy=False)
    assert path.exists() and copied is None and not source.root.exists()
    got: list = []
    loaded = setup.load_source(source.configs.configs_dir, source.configs.configs_dir / "default.yaml")
    setup.save(source.configs.configs_dir, loaded, {"top_k": 7}, "shared", False, source.root, on_copy=got.append,
               prompts_root=source.prompts_root)
    assert got == [] and not source.root.exists()


def test_a_source_without_records_like_the_finished_study_gives_documents_and_generated_questions(source):
    qa = source.data / "qa"
    (qa / "filtered.provenance.json").unlink()
    for corpus in CORPORA:
        (source.data / "parsed" / corpus / "_settings.yaml").unlink()
    _, copied = source.save()
    assert counts(copied) == {"papers": (2, 4, 0), "reports": (2, 4, 0)}
    for corpus in CORPORA:
        assert (f"{corpus}: its kept questions aren't copied: nothing recorded how they were filtered "
                f"({config.shown_path(qa / 'filtered.provenance.json')}).") in copied.left_out
        assert (copied.folder / "parsed" / corpus / "_settings.yaml").exists()      # a record of its own
    assert not [p.name for p in (copied.folder / "qa").glob("filtered*")] + list(
        (copied.folder / "qa").glob("rejected*"))
    assert copied.also == (reuse.CRITIC_ANSWERS, reuse.DEDUP_VECTORS)
    assert (copied.folder / "qa" / "critic_scores.jsonl").read_bytes() == (qa / "critic_scores.jsonl").read_bytes()
    assert (copied.folder / "embeddings" / "dedup" / "bge_m3" / "papers.npy").exists()


def set_title(source):
    source.titles.write_text("corpus,doc_id,title\npapers,papers_2,Another title\n", encoding="utf-8")


@pytest.mark.parametrize("change", [
    lambda source: source.pdf("papers", 2).write_bytes(b"%PDF a new version"),
    set_title,
], ids=["pdf", "title override"])
def test_only_the_document_that_changed_is_left_out_with_its_questions(source, change):
    change(source)
    _, copied = source.save()
    assert counts(copied) == {"papers": (1, 2, 0), "reports": (2, 4, 2)}
    assert not (copied.folder / "parsed" / "papers" / "papers_2.json").exists()
    assert ids(copied.folder / "qa" / "raw.jsonl") == ["papers_1:u0", "papers_1:u1", "reports_1:u0", "reports_1:u1",
                                                       "reports_2:u0", "reports_2:u1"]
    assert ids(copied.folder / "qa" / "gen_dropped.jsonl") == ["papers_1:u9", "reports_1:u9", "reports_2:u9"]
    assert ids(copied.folder / "qa" / "filtered.jsonl") == ["reports_1:u0", "reports_2:u0"]
    stored, hashes = generation.read_provenance(copied.folder / "qa" / "raw.provenance.json")
    assert list(stored) == list(CORPORA) and list(hashes) == ["papers/papers_1", "reports/reports_1",
                                                              "reports/reports_2"]
    record = json.loads((copied.folder / "qa" / "filtered.provenance.json").read_text(encoding="utf-8"))
    assert list(record["settings_by_corpus"]) == ["reports"]
    assert "papers: 1 of 2 documents aren't copied" in left_out(copied) and "papers_2" in left_out(copied)
    assert "papers: the questions of 1 document(s) whose document isn't copied aren't copied." in copied.left_out
    assert "papers: its kept questions aren't copied: filtered.jsonl and rejected.jsonl don't hold" in left_out(copied)


def test_a_changed_body_rule_leaves_out_its_collection(source):
    source.edit(lambda raw: raw["parsing"]["body"]["reports"]["drop_titles"].append("preface"))
    _, copied = source.save()
    assert counts(copied) == {"papers": (2, 4, 2), "reports": (0, 0, 0)}
    assert not (copied.folder / "parsed" / "reports").exists()                  # no record without a document
    assert "reports: 2 of 2 documents aren't copied" in left_out(copied)
    assert list(generation.read_provenance(copied.folder / "qa" / "raw.provenance.json")[0]) == ["papers"]


@pytest.mark.parametrize("text, documents", [("A new text.", "1"), (None, "2")])
def test_questions_need_the_text_they_were_made_from(source, text, documents):
    """Parsed again with another text, and under the settings recorded: the questions' offsets don't fit."""
    path = source.data / "parsed" / "papers" / "papers_2.json"
    if text:
        doc = assemble_doc("papers_2", "papers", "Title", [Piece("paragraph", text)])
        doc.meta = json.loads(path.read_text(encoding="utf-8"))["meta"]
        write_json(path, doc)
    _, copied = source.save()
    assert str(counts(copied)["papers"][1] // 2) == documents
    assert ("papers: the questions of 1 document(s) whose text has changed since aren't copied."
            in copied.left_out) is bool(text)


@pytest.mark.parametrize("values, edit, named", [
    ({"qa_generator_model": "another:7b"}, None, "Question generator: model"),
    ({"max_questions_per_doc": 3}, None, "Questions per document"),
    ({}, lambda source: source.prompts["qa_generation"].write_bytes(
        source.prompts["qa_generation"].read_bytes() + b"\n"), "the generation prompt"),
    ({}, lambda source: source.edit(lambda raw: raw.update(seed=7)), "the seed"),
], ids=["generator", "a qa setting", "prompt", "seed"])
def test_questions_made_with_other_settings_are_not_copied(source, values, edit, named):
    if edit:
        edit(source)
    _, copied = source.save(values)
    assert counts(copied) == {"papers": (2, 0, 0), "reports": (2, 0, 0)}
    assert not (copied.folder / "qa").exists() and copied.also == ()
    for corpus in CORPORA:
        assert (f"{corpus}: its generated questions aren't copied: made with other settings: {named}."
                in copied.left_out)


@pytest.mark.parametrize("values, edit, named", [
    ({"qa_critic_model": "another:7b"}, None, "Critic: model"),
    ({"critic_min_score": 3}, None, "Critic's minimum score"),
    ({"dedup_cosine_threshold": 0.5}, None, "Duplicate threshold"),
    ({}, lambda source: source.prompts["qa_critic"].write_bytes(
        source.prompts["qa_critic"].read_bytes() + b"\n"), "the critic's prompt"),
], ids=["critic", "score", "dedup", "prompt"])
def test_questions_filtered_with_other_settings_are_generated_questions_only(source, values, edit, named):
    if edit:
        edit(source)
    _, copied = source.save(values)
    assert counts(copied) == {"papers": (2, 4, 0), "reports": (2, 4, 0)}
    assert not (copied.folder / "qa" / "filtered.jsonl").exists()
    assert not (copied.folder / "qa" / "filtered.provenance.json").exists()
    assert f"papers: its kept questions aren't copied: made with other settings: {named}." in copied.left_out
    assert reuse.CRITIC_ANSWERS in copied.also                  # keyed by everything that decides a call


def test_vectors_of_the_duplicate_check_made_by_other_embedder_settings_are_left_out(source):
    source.edit(lambda raw: raw["embedding"]["models"]["bge_m3"].update(max_seq_length=1000))
    _, copied = source.save()
    assert copied.also == (reuse.CRITIC_ANSWERS,)
    assert not list(copied.folder.rglob("*.npy")) and not list((copied.folder / "embeddings").rglob("*.json"))
    assert "papers: the vectors of the duplicate check aren't copied, since the embedder's settings have changed." \
        in copied.left_out


def test_the_vectors_are_the_new_primary_embedders_from_the_sources_cache(source, tmp_path):
    """A source with a vector cache of its own, and vectors of both embedders in it."""
    cache = tmp_path / "vectors"
    shutil.move(source.data / "embeddings", cache)
    source.edit(lambda raw: raw["embedding"].update(cache_dir=str(cache)))
    cfg = source.cfg
    cfg.embedding.primary = "qwen3_06b"
    filtering.save_dedup_cache(cfg, "papers", embedding.load_specs(cfg)["qwen3_06b"].settings,
                               {"q": np.eye(4, dtype=np.float32)[1]})
    _, copied = source.save({"primary": "qwen3_06b", "secondary": ["bge_m3"]})
    assert [p.name for p in sorted((copied.folder / "embeddings" / "dedup").rglob("*.npy"))] == ["papers.npy"]
    assert (copied.folder / "embeddings" / "dedup" / "qwen3_06b" / "papers.npy").exists()


def test_fewer_documents_per_collection_copies_the_selected_ones_questions_only(source):
    _, copied = source.save({"docs_per_corpus": 1})
    assert counts(copied) == {"papers": (2, 2, 0), "reports": (2, 2, 0)}          # every document, half the questions
    for corpus in CORPORA:
        selected = generation.select_docs(source.new_cfg(), corpus, None)
        assert [f"{selected[0].doc_id}:u0", f"{selected[0].doc_id}:u1"] == [
            i for i in ids(copied.folder / "qa" / "raw.jsonl") if i.startswith(corpus)]
    assert ("papers: the questions of 1 document(s) that questions aren't made from any more (documents per "
            "collection) aren't copied.") in copied.left_out
    assert "papers: its kept questions aren't copied: filtered.jsonl" in left_out(copied)


def test_no_questions_when_it_cant_be_told_which_documents_are_selected(source):
    source.pdf("papers", 2).write_bytes(b"%PDF a new version")
    _, copied = source.save({"docs_per_corpus": 1})
    assert counts(copied) == {"papers": (1, 0, 0), "reports": (2, 2, 0)}
    assert ("papers: its generated questions aren't copied: not all of its 2 documents are copied, and with more "
            "than 1 it can't be told which of them questions are made from.") in copied.left_out


def test_a_collection_left_out_leaves_no_record_and_a_new_one_has_nothing_to_copy(source, tmp_path):
    theses = tmp_path / "theses"
    theses.mkdir()
    (theses / "t1.pdf").write_bytes(b"%PDF t1")
    _, copied = source.save({"corpora": ["papers"], "add_name": "theses", "add_folder": str(theses)})
    assert counts(copied) == {"papers": (2, 4, 2), "theses": (0, 0, 0)}
    for name, data in tree(copied.folder).items():
        assert "reports" not in name and b"reports_1" not in data, name
    for name in ("raw", "filtered"):
        record = json.loads((copied.folder / "qa" / f"{name}.provenance.json").read_text(encoding="utf-8"))
        assert list(record["settings_by_corpus"]) == ["papers"], name
    assert any(line.startswith("theses: no parsed documents of its PDFs in ") for line in copied.left_out)


@pytest.mark.parametrize("how", ["an id raw.jsonl lacks", "an id that isn't filtered", "another content"])
def test_kept_questions_that_dont_match_the_generated_ones_are_not_copied(source, how):
    path = source.data / "qa" / "filtered.jsonl"
    records = list(read_jsonl(path))
    mine = next(r for r in records if r["corpus"] == "papers")
    if how == "an id raw.jsonl lacks":
        records.append({**mine, "id": "papers_1:u7"})
    elif how == "an id that isn't filtered":
        records.remove(mine)
    else:
        mine["question"] = "Another question?"
    write_jsonl(path, records)
    _, copied = source.save()
    assert counts(copied) == {"papers": (2, 4, 0), "reports": (2, 4, 2)}
    assert ids(copied.folder / "qa" / "filtered.jsonl") == ["reports_1:u0", "reports_2:u0"]
    assert ids(copied.folder / "qa" / "rejected.jsonl") == ["reports_1:u1", "reports_2:u1"]
    assert any(line.startswith("papers: its kept questions aren't copied: filtered.jsonl and rejected.jsonl don't")
               for line in copied.left_out)


@pytest.mark.parametrize("recorded", [True, False], ids=["with a record", "without, like the finished study"])
def test_filter_qa_in_the_new_folder_asks_the_critic_nothing_and_keeps_the_same(cfg, tiny_doc, tmp_path, monkeypatch,
                                                                               recorded):
    """The real stage, with a fake critic and embedder, in the source and then in the copy."""
    pdfs = tmp_path / "pdfs"
    pdfs.mkdir()
    (pdfs / "tiny.pdf").write_bytes(b"%PDF tiny")
    cfg.paths.corpora = {"papers": pdfs}
    tiny_doc.meta = parsed_meta(cfg, "papers", "tiny")
    write_json(cfg.paths.data_dir / "parsed" / "papers" / "tiny.json", tiny_doc)
    pairs = generation.qa_paths(cfg)
    write_jsonl(pairs["raw"], stage_pairs(tiny_doc).values())
    generation.write_provenance(pairs["provenance"],
                                {"papers": generation.provenance(cfg, digest(None, cfg.llm.qa_generator.model))},
                                {"papers/tiny": generation.text_sha256(tiny_doc)})
    critics = []

    def chat(role, cfg, secrets):
        critics.append(FakeCritic(strict_on_generic))
        return critics[-1]

    monkeypatch.setattr(filtering, "ChatLLM", chat)
    monkeypatch.setattr(filtering, "unload_ollama_model", lambda base_url, model: None)
    monkeypatch.setattr(filtering, "embed_questions", fake_embed)
    filtering.run(cfg, None, ["papers"])
    assert critics[0].calls
    source = filtering.filter_paths(cfg)
    if not recorded:
        source["provenance"].unlink()

    new = cfg.model_copy(deep=True)
    new.run_id, new.paths.data_dir = "new-run", tmp_path / "new"
    new.paths.data_dir.mkdir()
    copied = reuse._copy_valid(cfg, new, new.paths.data_dir)
    assert counts(copied)["papers"][2] == (2 if recorded else 0)

    monkeypatch.setattr(filtering, "embed_questions", lambda *args: pytest.fail("a question was encoded again"))
    filtering.run(new, None, ["papers"])
    assert critics[1].calls == []
    for name in ("filtered", "rejected"):
        assert filtering.filter_paths(new)[name].read_bytes() == source[name].read_bytes()


# --------------------------------------------------------------------------------------
# A source that is missing or damaged
# --------------------------------------------------------------------------------------

def cut(path: Path) -> None:
    path.write_bytes(path.read_bytes()[:len(path.read_bytes()) // 2])


def bad_line(path: Path) -> None:
    lines = path.read_bytes().split(b"\n")
    lines[0] = lines[0][:10]                         # not the last line, which an interrupted append may cut
    path.write_bytes(b"\n".join(lines))


def a_folder(path: Path) -> None:
    """There, but not readable as a file."""
    path.unlink()
    path.mkdir()


ONE_DOCUMENT = {"papers": (1, 2, 0), "reports": (2, 4, 2)}
NO_QUESTIONS = {"papers": (2, 0, 0), "reports": (2, 0, 0)}
NOTHING_KEPT = {"papers": (2, 4, 0), "reports": (2, 4, 0)}


@pytest.mark.parametrize("name, damage, expected", [
    ("parsed/papers/papers_2.json", cut, ONE_DOCUMENT),
    ("parsed/papers/papers_2.json", a_folder, ONE_DOCUMENT),
    ("qa/raw.jsonl", Path.unlink, NO_QUESTIONS),
    ("qa/raw.jsonl", bad_line, NO_QUESTIONS),
    ("qa/raw.jsonl", a_folder, NO_QUESTIONS),
    ("qa/gen_dropped.jsonl", bad_line, NO_QUESTIONS),
    ("qa/raw.provenance.json", Path.unlink, NO_QUESTIONS),
    ("qa/raw.provenance.json", cut, NO_QUESTIONS),
    ("qa/filtered.jsonl", bad_line, NOTHING_KEPT),
    ("qa/filtered.jsonl", a_folder, NOTHING_KEPT),
    ("qa/rejected.jsonl", Path.unlink, NOTHING_KEPT),
    ("qa/rejected.jsonl", bad_line, NOTHING_KEPT),
    ("qa/filtered.provenance.json", cut, NOTHING_KEPT),
    ("qa/critic_scores.jsonl", Path.unlink, ALL),
    ("qa/critic_scores.jsonl", bad_line, ALL),
    ("embeddings/dedup/bge_m3/papers.npy", cut, ALL),
    ("embeddings/dedup/bge_m3/papers.json", cut, ALL),
])
def test_a_missing_or_damaged_source_file_costs_its_part_and_never_the_save(source, name, damage, expected):
    path = source.data / name
    damage(path)
    before = tree(source.data)
    made, copied = source.save()
    assert made.exists() and tree(source.data) == before
    assert counts(copied) == expected
    assert any(config.shown_path(path) in line or path.name in line for line in copied.left_out), copied.left_out
    if name.startswith("qa/critic") or name.startswith("embeddings"):
        assert not (copied.folder / name).exists()                    # a damaged cache would stop filter-qa


def test_a_cut_off_last_line_is_read_as_the_stages_read_it(source):
    """An interrupted append: the item counts as not done."""
    path = source.data / "qa" / "critic_scores.jsonl"
    path.write_bytes(path.read_bytes() + b'{"key": "half')
    _, copied = source.save()
    assert reuse.CRITIC_ANSWERS in copied.also and len(list(read_jsonl(copied.folder / "qa" / path.name))) == 3


def test_an_unreadable_title_file_costs_the_documents_and_is_named(source):
    source.titles.unlink()
    made, copied = source.save()
    assert made.exists() and copied.folder is None
    assert any("titles.csv can't be read" in line for line in copied.left_out)


def test_a_source_folder_that_does_not_exist_makes_no_folder(source):
    shutil.rmtree(source.data)
    made, copied = source.save()
    assert made.exists() and copied.folder is None and counts(copied) == {c: (0, 0, 0) for c in CORPORA}
    assert not source.root.exists()                                   # it wasn't there before either
    assert any(line.startswith("papers: no parsed documents of its PDFs in ") for line in copied.left_out)


# --------------------------------------------------------------------------------------
# All or nothing
# --------------------------------------------------------------------------------------

def disk_full(monkeypatch, error=None, after=5):
    """shutil.copyfile writes `after` files, then fails."""
    real, done = shutil.copyfile, []

    def copyfile(src, dst):
        if len(done) == after:
            raise error or OSError(errno.ENOSPC, "No space left on device")
        done.append(dst)
        return real(src, dst)

    monkeypatch.setattr(shutil, "copyfile", copyfile)
    return done


def the_rename(monkeypatch):
    def rename(src, dst):
        raise OSError(errno.EIO, "the rename failed")
    monkeypatch.setattr(os, "rename", rename)


def the_config(monkeypatch):
    def write_experiment(target, text):
        assert (target.parent.parent / "data_root" / "new-run" / "qa").is_dir()        # the folder is in place
        raise runner.ExperimentError("the config failed")
    monkeypatch.setattr(runner, "write_experiment", write_experiment)


@pytest.mark.parametrize("break_it, error, message", [
    (disk_full, runner.ExperimentError, "nothing was saved.*No space left"),
    (the_rename, runner.ExperimentError, "nothing was saved.*the rename failed"),
    (the_config, runner.ExperimentError, "the config failed"),
    (lambda monkeypatch: disk_full(monkeypatch, KeyboardInterrupt()), KeyboardInterrupt, None),
], ids=["a copy", "the rename", "the config", "Ctrl+C"])
@pytest.mark.parametrize("root_exists", [True, False])
def test_a_failure_leaves_no_folder_no_config_and_nothing_hidden(source, monkeypatch, break_it, error, message,
                                                                 root_exists):
    if root_exists:
        (source.root / "other").mkdir(parents=True)
    before, configs = tree(source.data), source.configs_now()
    break_it(monkeypatch)
    with pytest.raises(error, match=message):
        source.save()
    assert source.configs_now() == configs and tree(source.data) == before
    assert [p.name for p in source.root.iterdir()] == ["other"] if root_exists else not source.root.exists()


def test_a_folder_that_appears_during_the_copy_is_not_replaced_or_removed(source, monkeypatch):
    real = reuse._copy_valid

    def copy_valid(*args):
        (source.root / "new-run").mkdir()               # empty, so a rename would take its place
        return real(*args)

    monkeypatch.setattr(reuse, "_copy_valid", copy_valid)
    with pytest.raises(runner.ExperimentError, match="exists already"):
        source.save()
    assert [p.name for p in source.root.iterdir()] == ["new-run"] and not list((source.root / "new-run").iterdir())
    assert source.configs_now() == ["default.yaml"]


def test_a_name_that_is_refused_is_refused_before_anything_is_copied(source, monkeypatch):
    (source.root / "new-run").mkdir(parents=True)
    monkeypatch.setattr(reuse, "save_with_copy", lambda *args: pytest.fail("copied"))
    with pytest.raises(runner.ExperimentError, match="exists already"):
        source.save()


# --------------------------------------------------------------------------------------
# Not while a stage changes the source
# --------------------------------------------------------------------------------------

@pytest.mark.parametrize("stage", reuse.WRITERS)
def test_refused_while_a_stage_that_writes_what_is_copied_runs(source, monkeypatch, stage):
    monkeypatch.setattr(reuse, "_copy_valid", lambda *args: pytest.fail("copied"))
    with stage_lock(source.cfg, stage):
        with pytest.raises(runner.ExperimentError, match=f"stage {stage} of run exp-a is running.*untick"):
            source.save()
    assert source.configs_now() == ["default.yaml"] and not source.root.exists()


@pytest.mark.parametrize("stage", reuse.WRITERS)
def test_refused_when_such_a_stage_starts_during_the_copy(source, monkeypatch, stage):
    real, held = reuse._copy_valid, []

    def copy_valid(*args):
        copied = real(*args)
        held.append(stage_lock(source.cfg, stage))
        held[0].__enter__()
        return copied

    monkeypatch.setattr(reuse, "_copy_valid", copy_valid)
    try:
        with pytest.raises(runner.ExperimentError, match=f"stage {stage} of run exp-a is running"):
            source.save()
    finally:
        held[0].__exit__(None, None, None)
    assert source.configs_now() == ["default.yaml"] and not source.root.exists()


@pytest.mark.parametrize("stage", ["answer", "chunk", "embed", "eval"])
def test_allowed_while_another_stage_runs(source, stage):
    with stage_lock(source.cfg, stage):
        _, copied = source.save()
    assert counts(copied) == ALL


@contextmanager
def unreadable_details(cfg):
    """The lock held by a stage that wrote nothing into it."""
    with stage_lock(cfg, "answer"):
        (cfg.paths.runs_dir / LOCK_NAME).write_bytes(b"")
        yield


def test_refused_when_what_runs_cant_be_told(source, monkeypatch):
    with unreadable_details(source.cfg):
        with pytest.raises(runner.ExperimentError, match="its details can't be read"):
            source.save()
    from chunkeval.core import lock

    def probe(cfg):
        raise PermissionError("the lock can't be opened")

    monkeypatch.setattr(lock, "probe", probe)
    with pytest.raises(runner.ExperimentError, match="can't be told whether a stage is running.*untick"):
        source.save()
    assert source.configs_now() == ["default.yaml"]


def test_without_the_copy_there_is_no_check(source):
    with stage_lock(source.cfg, "parse"):
        path, _ = source.save(copy=False)
    assert path.exists()


# --------------------------------------------------------------------------------------
# The preview
# --------------------------------------------------------------------------------------

def preview(source, values=None) -> dict[str, tuple[tuple[str, ...], dict[str, str]]]:
    loaded = setup.load_source(source.configs.configs_dir, source.configs.configs_dir / "default.yaml")
    planned = setup.plan(loaded, values or {}, "new-run", True, source.prompts_root)
    return {part.label: (part.copied, dict(part.not_copied))
            for part in reuse.preview(loaded.cfg, planned.cfg, planned.prompts)}


def test_the_preview_says_all_three_parts_are_copied_for_every_collection(source):
    assert preview(source, {"target_tokens": 300}) == {
        label: (CORPORA, {}) for label in ("Parsed documents", "Generated questions", "Kept questions")}


@pytest.mark.parametrize("values, part, why", [
    ({"qa_generator_model": "another:7b"}, "Generated questions",
     "made with other settings: Question generator: model"),
    ({"qa_critic_model": "another:7b"}, "Kept questions", "made with other settings: Critic: model"),
    ({"critic_min_score": 3}, "Kept questions", "made with other settings: Critic's minimum score"),
])
def test_the_preview_names_the_changed_setting(source, values, part, why):
    found = preview(source, values)
    assert found[part] == ((), {c: why for c in CORPORA})
    assert found["Parsed documents"] == (CORPORA, {})


HOSPITAL = {"subject_collection": "contracts and policies of a hospital",
            "subject_asker": "a hospital administrator",
            "subject_details": "a department, a supplier, a contract, a year"}


@pytest.mark.parametrize("values, why", [
    (HOSPITAL, "made with other settings: the generation prompt"),
    ({**HOSPITAL, "qa_generator_model": "another:7b"},
     "made with other settings: Question generator: model; the generation prompt"),
])
def test_the_preview_of_a_changed_subject_names_the_prompt_that_isnt_written_yet(source, values, why):
    found = preview(source, values)
    assert found["Parsed documents"] == (CORPORA, {})
    assert found["Generated questions"] == ((), {c: why for c in CORPORA})
    assert found["Kept questions"] == ((), {c: "its generated questions aren't copied" for c in CORPORA})
    assert not source.prompts_root.exists()


@pytest.mark.parametrize("critic_too", [True, False], ids=["both prompts", "the generation prompt only"])
def test_the_preview_compares_the_records_with_the_texts_of_the_new_prompts(source, critic_too):
    """Records that hold what the new files will hold: the preview promises them, and the save copies them."""
    loaded = setup.load_source(source.configs.configs_dir, source.configs.configs_dir / "default.yaml")
    planned = setup.plan(loaded, HOSPITAL, "new-run", True, source.prompts_root)
    sha = {key: hashlib.sha256(text.encode("utf-8")).hexdigest() for key, text in planned.prompts.items()}
    # The kept questions' record: with the new dedup and critic settings only the prompt's hash can differ.
    for file, key, name, rewrite_it in (("raw.provenance.json", "prompt_sha256", "qa_generation", True),
                                        ("filtered.provenance.json", "critic_prompt_sha256", "qa_critic", critic_too)):
        path = source.data / "qa" / file
        record = json.loads(path.read_text(encoding="utf-8"))
        for settings in record["settings" if "settings" in record else "settings_by_corpus"].values():
            if rewrite_it:
                settings[key] = sha[name]
        path.write_text(json.dumps(record), encoding="utf-8")
    found = preview(source, HOSPITAL)
    assert found["Generated questions"] == (CORPORA, {})
    expected = (CORPORA, {}) if critic_too else (
        (), {c: "made with other settings: the critic's prompt" for c in CORPORA})
    assert found["Kept questions"] == expected
    _, copied = source.save(HOSPITAL)
    assert counts(copied) == {c: (2, 4, 2 if critic_too else 0) for c in CORPORA}


def test_the_preview_compares_the_settings_of_the_parsed_documents_and_questions_follow_them(source, tmp_path):
    theses = tmp_path / "theses"
    theses.mkdir()
    (theses / "t1.pdf").write_bytes(b"%PDF t1")
    found = preview(source, {"add_name": "theses", "add_folder": str(theses)})
    assert found["Parsed documents"] == (CORPORA, {
        "theses": f"no parsed documents in {config.shown_path(source.data / 'parsed' / 'theses')}"})
    assert found["Generated questions"] == (CORPORA, {"theses": "its parsed documents aren't copied"})
    assert found["Kept questions"] == (CORPORA, {"theses": "its generated questions aren't copied"})


def test_the_preview_of_other_parse_settings(source):
    base = setup.load_source(source.configs.configs_dir, source.configs.configs_dir / "default.yaml").cfg
    new = base.model_copy(deep=True)
    new.parsing.include_labels = ["text"]
    new.parsing.body["reports"].drop_titles = []
    parts = {p.label: dict(p.not_copied) for p in reuse.preview(base, new)}
    assert parts["Parsed documents"]["papers"] == "the settings that decide them differ: Parsing"
    assert parts["Parsed documents"]["reports"] == ("the settings that decide them differ: Documents (reports); "
                                                    "Parsing")
    new = base.model_copy(deep=True)                  # the same PDFs may be elsewhere: each is checked when saving
    new.paths.corpora["papers"] = source.data.parent / "elsewhere"
    new.paths.corpora["papers"].mkdir()
    shutil.copy(source.pdf("papers", 1), new.paths.corpora["papers"])
    documents = reuse.preview(base, new)[0]
    assert documents.copied == ("papers (another folder of PDFs: only documents of the same PDFs)", "reports")


@pytest.mark.parametrize("name, part, why", [
    ("qa/raw.jsonl", "Generated questions", "no generated questions in "),
    ("qa/raw.provenance.json", "Generated questions", "nothing recorded how they were made"),
    ("qa/filtered.jsonl", "Kept questions", "no kept questions in "),
    ("qa/filtered.provenance.json", "Kept questions", "nothing recorded how they were filtered"),
])
def test_the_preview_says_what_is_missing(source, name, part, why):
    (source.data / name).unlink()
    copied, refused = preview(source)[part]
    assert copied == () and all(refused[c].startswith(why) for c in CORPORA)


@pytest.mark.parametrize("name, part", [("qa/raw.provenance.json", "Generated questions"),
                                        ("qa/filtered.provenance.json", "Kept questions")])
def test_the_preview_of_a_record_that_cant_be_read_names_it(source, name, part):
    cut(source.data / name)
    copied, refused = preview(source)[part]
    assert copied == () and refused["papers"].startswith(f"{config.shown_path(source.data / name)} can't be read")


# Cases where the records alone would promise too much: the preview against what the save then copies.

def _drop(path):
    path.unlink()


def _nothing(source):
    pass


def _no_pdf_folders(source):
    shutil.rmtree(source.cfg.paths.corpora["papers"])               # gone on this computer
    for pdf in source.cfg.paths.corpora["reports"].glob("*.pdf"):   # there, and empty
        _drop(pdf)


FEWER = "(only the questions of 1 of the 2 documents they were made from)"
PART = "only a part of its generated questions is copied"


@pytest.mark.parametrize("prepare, values, generated, kept", [
    pytest.param(_nothing, {"docs_per_corpus": 1}, ((f"papers {FEWER}", f"reports {FEWER}"), {}),
                 ((), {"papers": PART, "reports": PART}), id="fewer documents per collection"),
    pytest.param(lambda s: _drop(s.pdf("papers", 2)), {}, ((f"papers {FEWER}", "reports"), {}),
                 (("reports",), {"papers": PART}), id="a PDF of recorded questions is gone"),
    pytest.param(lambda s: _drop(s.data / "parsed" / "papers" / "papers_2.json"), {"docs_per_corpus": 1},
                 ((f"reports {FEWER}",), {"papers": "not all of its 2 documents are parsed, and with more than 1 it "
                                                    "can't be told which of them questions are made from"}),
                 ((), {"papers": "its generated questions aren't copied", "reports": PART}),
                 id="more documents than asked, not all parsed"),
])
def test_the_preview_doesnt_promise_more_than_the_save_copies(source, prepare, values, generated, kept):
    prepare(source)
    found = preview(source, values)
    assert (found["Generated questions"], found["Kept questions"]) == (generated, kept)
    agrees(source, values, found)


def test_the_preview_of_a_missing_or_empty_pdf_folder_promises_nothing(source):
    _no_pdf_folders(source)
    folders = {c: config.shown_path(f) for c, f in source.cfg.paths.corpora.items()}
    found = preview(source)
    assert found["Parsed documents"] == ((), {c: f"no PDFs in {folders[c]}" for c in CORPORA})
    assert found["Generated questions"] == ((), {c: "its parsed documents aren't copied" for c in CORPORA})
    agrees(source, {}, found)


def test_the_preview_of_parsed_documents_that_belong_to_no_pdf_promises_nothing(source):
    for pdf in source.cfg.paths.corpora["papers"].glob("*.pdf"):    # other names than the parsed documents'
        pdf.rename(pdf.with_name(f"new_{pdf.name}"))
    found = preview(source)
    assert found["Parsed documents"] == (("reports",), {
        "papers": f"no parsed documents of its PDFs in {config.shown_path(source.data / 'parsed' / 'papers')}"})
    agrees(source, {}, found)


@pytest.mark.parametrize("damage, error", [
    pytest.param(lambda path: path.unlink(), "FileNotFoundError", id="missing"),
    pytest.param(lambda path: path.write_text("corpus,doc_id\npapers,papers_1\n"), "KeyError", id="another shape"),
    pytest.param(lambda path: path.write_bytes(b"\xff\xfe\x00"), "UnicodeDecodeError", id="not text"),
])
def test_the_preview_promises_nothing_when_the_titles_file_cant_be_used(source, damage, error):
    damage(source.titles)
    why = f"no document can be checked: {config.shown_path(source.titles)} can't be read ({error})"
    found = preview(source)
    assert found["Parsed documents"] == ((), {c: why for c in CORPORA})
    assert found["Generated questions"] == ((), {c: "its parsed documents aren't copied" for c in CORPORA})
    agrees(source, {}, found)


def agrees(source, values, found) -> None:
    """A collection is promised in a part exactly when a save copies something of it."""
    _, copied = source.save(values)
    for part, count in (("Parsed documents", "documents"), ("Generated questions", "generated"),
                        ("Kept questions", "kept")):
        promised = {name.split()[0] for name in found[part][0]}
        assert promised == {c.name for c in copied.collections if getattr(c, count)}, (part, left_out(copied))


@pytest.mark.parametrize("limit", [1, 3, 5, 7, 20])
def test_the_previews_choice_of_documents_is_gen_qas(tmp_path, ui_configs, limit):
    ui_configs.write()
    cfg = ui_configs.load()
    cfg.qa.docs_per_corpus = limit
    names = ["a", "a-1", "a 2", "b", "c", "d.v2", "e"]              # by file name, "a-1" comes before "a"
    for name in names:
        doc = assemble_doc(name, "papers", name, [Piece("paragraph", "Rice.")])
        write_json(cfg.paths.data_dir / "parsed" / "papers" / f"{name}.json", doc)
    asked = {doc.doc_id for doc in generation.select_docs(cfg, "papers", None)}
    assert reuse._asked(cfg, "papers", names[::-1]) == asked and len(asked) == min(limit, len(names))


OPENED: list[str] | None = None


def _audit(event, args):
    if OPENED is not None and event == "open" and isinstance(args[0], (str, bytes)):
        OPENED.append(os.fsdecode(args[0]))


@contextmanager
def opened_files():
    """The paths of every file opened in the block, by any thread of the process."""
    global OPENED
    if not getattr(sys, "_chunkeval_audit", False):
        sys.addaudithook(_audit)
        sys._chunkeval_audit = True
    OPENED = found = []
    try:
        yield found
    finally:
        OPENED = None


def heavy(paths: list[str]) -> list[str]:
    """What a preview must not read: PDFs, parsed documents and .jsonl files."""
    return [p for p in paths if p.endswith((".pdf", ".jsonl")) or (p.endswith(".json") and "/parsed/" in p)]


def test_the_preview_reads_no_pdf_parsed_document_or_jsonl(source):
    with opened_files() as opened:
        preview(source)
    assert heavy(opened) == []
    assert any(p.endswith("raw.provenance.json") for p in opened)           # the recording works
    assert any(p.endswith("filtered.provenance.json") for p in opened)
