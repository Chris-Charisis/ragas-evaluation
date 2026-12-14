"""The guard on the data folder: `parse`, `chunk`, `embed` and `filter-qa` refuse to replace output that was built
under other settings (or by nobody who recorded it), unless --accept-config. See core/data_record.py.

Everything runs through `cli.main`, because the guard is the CLI's: the stage functions called from Python stay
unguarded. Each test has its own data_dir, runs_dir and PDF folders in tmp_path (the `config_file` of test_cli,
with its paths redirected): nothing here reads or writes the real data/ or runs/, and nothing reaches Ollama. The
stages are the real ones (Docling replaced by a fake `parse_pdf`, the embedder and the critic by fakes), so the
records the guard compares are the ones the stages write. `spy` records which stage functions `cli.main` calls,
and calls them.
"""
import logging
import os
import shutil
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import requests
import yaml

from chunkeval import cli
from chunkeval.core import config, data_record
from chunkeval.core.config import load_config, merge_config
from chunkeval.core.store import read_jsonl, write_json, write_jsonl
from chunkeval.corpus import chunking, parsing
from chunkeval.corpus.embedding import variants
from chunkeval.qa import filtering, generation
from chunkeval.qa.filtering import filter_paths
from chunkeval.evaluation import answering

from test_cli import calls, config_file, ollama  # noqa: F401  (fixtures)
from test_embedding import chunks_file, fake, make_chunks  # noqa: F401
from test_filtering import stage, two_corpora  # noqa: F401  (`two_corpora` needs `stage` by that name)

RECORD = data_record.RECORD_NAME
BUILT = "base-v1.0"                       # the run that builds the data in these tests


# --- the world of a test --------------------------------------------------------------------------

@pytest.fixture
def make(config_file, tmp_path):
    """`make(name, **override)`: a config file in tmp_path, the default config with its data_dir, runs_dir and PDF
    folders there, run_id `BUILT`, and `override` merged on top (`merge_config`: a mapping merges, a list or
    value replaces, None removes the key)."""
    raw = yaml.safe_load(config_file.read_text(encoding="utf-8"))
    raw["run_id"] = BUILT
    raw["paths"]["corpora"] = {c: str(tmp_path / "pdfs" / c) for c in raw["paths"]["corpora"]}

    def make(name: str, **override) -> Path:
        path = tmp_path / f"{name}.yaml"
        path.write_text(yaml.safe_dump(merge_config(raw, override)), encoding="utf-8")
        return path
    return make


@pytest.fixture
def spy(monkeypatch):
    """The targets of the stage functions `cli.main` calls, in order; each one runs for real."""
    called: list[str] = []
    real = cli.resolve

    def resolve(target):
        function = real(target)

        def spied(cfg, secrets, **options):
            called.append(target)
            return function(cfg, secrets, **options)
        return spied
    monkeypatch.setattr(cli, "resolve", resolve)
    return called


@pytest.fixture
def fake_parse(monkeypatch, tiny_doc):
    """Docling replaced: a PDF parses to tiny_doc under its own name. `.stop_on`: the PDF stem that raises Ctrl+C."""
    state = SimpleNamespace(stop_on=None, parsed=[])

    def parse_pdf(pdf, corpus, cfg):
        if pdf.stem == state.stop_on:
            raise KeyboardInterrupt
        state.parsed.append(pdf.stem)
        return replace(tiny_doc, doc_id=pdf.stem, corpus=corpus)
    monkeypatch.setattr(parsing, "parse_pdf", parse_pdf)
    return state


PDFS = {"papers": ["a", "b"], "reports": ["r"]}


@pytest.fixture
def legacy(make, tiny_doc, tmp_path):
    """Today's data/: a PDF and a parsed document for each of PDFS, and no record anywhere. Returns the data dir."""
    data = tmp_path / "data"
    for corpus, names in PDFS.items():
        (tmp_path / "pdfs" / corpus).mkdir(parents=True)
        for name in names:
            (tmp_path / "pdfs" / corpus / f"{name}.pdf").write_bytes(b"")
            write_json(data / "parsed" / corpus / f"{name}.json", replace(tiny_doc, doc_id=name, corpus=corpus))
    return data


@pytest.fixture
def chunked(make, legacy, counter, spy):
    """`legacy`, chunked by the real `chunk` stage under run BUILT, 256-token chunks: the data folder of a study
    (`spy` is emptied). Returns the data dir."""
    cli.main(["chunk", "--config", str(make("built"))])
    spy.clear()
    return legacy


def snapshot(folder):
    """Every file under `folder` and its bytes."""
    return {str(p.relative_to(folder)): p.read_bytes() for p in sorted(folder.rglob("*")) if p.is_file()}


def refused(argv, caplog) -> str:
    """Run `cli.main(argv)`, which must exit with code 1, without a traceback; return what it logged."""
    caplog.clear()
    with pytest.raises(SystemExit) as e:
        cli.main(argv)
    assert e.value.code == 1
    assert all(r.exc_info is None for r in caplog.records) and "Traceback" not in caplog.text
    return caplog.text


def logs_of(runs, run_id, stage) -> str:
    return "".join(p.read_text(encoding="utf-8") for p in sorted((runs / run_id / "logs").glob(f"{stage}_*.log")))


BIGGER = {"chunking": {"target_tokens": 512, "max_tokens": 1024}}


# --- the plan's own check: a new run_id with other chunk sizes on the shared data folder -----------

def test_a_new_run_id_with_other_chunk_sizes_is_refused_on_the_shared_data(chunked, make, spy, caplog, tmp_path):
    before = snapshot(chunked)
    other = make("size512", run_id="size512-v1.0", **BIGGER)

    text = refused(["chunk", "--config", str(other)], caplog)

    assert spy == []                                                     # the stage function was not called
    assert snapshot(chunked) == before                                   # every file as it was, byte for byte
    assert not (tmp_path / "runs" / "size512-v1.0" / "config.yaml").exists()
    for line in ("chunking.target_tokens: 256 -> 512", "chunking.max_tokens: 512 -> 1024"):
        assert line in text
    assert f"{chunked / 'chunks' / 'papers'} was built by run {BUILT} under other settings" in text
    assert "paths.data_dir" in text and "--accept-config" in text        # the two ways on
    assert "chunking.target_tokens: 256 -> 512" in logs_of(tmp_path / "runs", "size512-v1.0", "chunk")


def test_with_a_data_folder_of_its_own_the_same_run_id_runs(chunked, make, spy, caplog, tmp_path):
    """The refusal left no runs/<run_id>/config.yaml, which would otherwise make the run's own guard refuse this
    corrected config (its paths.data_dir differs from the record)."""
    refused(["chunk", "--config", str(make("size512", run_id="size512-v1.0", **BIGGER))], caplog)
    shutil.copytree(chunked / "parsed", tmp_path / "data512" / "parsed")
    own = make("own", run_id="size512-v1.0", paths={"data_dir": str(tmp_path / "data512")}, **BIGGER)

    cli.main(["chunk", "--config", str(own)])

    assert spy == ["chunkeval.corpus.chunking:run"]
    assert (tmp_path / "runs" / "size512-v1.0" / "config.yaml").exists()
    assert yaml.safe_load((tmp_path / "data512" / "chunks" / "papers" / RECORD).read_text())["chunking"][
        "target_tokens"] == 512
    assert (chunked / "chunks" / "papers" / RECORD).exists()             # the first folder is as it was


def test_accept_config_replaces_the_output_and_the_new_settings_are_the_record(chunked, make, spy, caplog):
    other = make("size512", run_id="size512-v1.0", **BIGGER)
    refused(["chunk", "--config", str(other)], caplog)

    cli.main(["chunk", "--config", str(other), "--accept-config"])
    assert spy == ["chunkeval.corpus.chunking:run"]
    assert "chunking.target_tokens: 256 -> 512" in caplog.text           # logged as a warning, as the run's guard does
    record = yaml.safe_load((chunked / "chunks" / "papers" / RECORD).read_text(encoding="utf-8"))
    assert (record["run_id"], record["chunking"]["target_tokens"]) == ("size512-v1.0", 512)

    spy.clear()
    cli.main(["chunk", "--config", str(other)])                          # the new settings pass
    assert len(spy) == 1
    text = refused(["chunk", "--config", str(make("old"))], caplog)      # the old ones are refused
    assert "chunking.target_tokens: 512 -> 256" in text and "built by run size512-v1.0" in text
    assert len(spy) == 1


# --- what is not refused --------------------------------------------------------------------------

def test_the_same_settings_under_another_run_id_pass(chunked, make, spy):
    cli.main(["chunk", "--config", str(make("again", run_id="again-v1.0"))])
    assert spy == ["chunkeval.corpus.chunking:run"]


def test_a_run_sharing_the_folder_under_the_same_settings_leaves_the_record_naming_its_builder(chunked, make, spy,
                                                                                             caplog):
    """Run B passes the guard on the data run A built, so what it records isn't B's: a later refusal must name A,
    the experiment that depends on the data, not the last run that went through."""
    record = chunked / "chunks" / "papers" / RECORD
    before = record.read_bytes()

    cli.main(["chunk", "--config", str(make("b", run_id="b-v1.0"))])

    assert spy == ["chunkeval.corpus.chunking:run"] and record.read_bytes() == before
    text = refused(["chunk", "--config", str(make("size512", run_id="size512-v1.0", **BIGGER))], caplog)
    assert f"was built by run {BUILT} under other settings" in text and "b-v1.0" not in text


def test_parse_under_a_run_sharing_the_folder_leaves_the_record_naming_its_builder(legacy, make, fake_parse, spy,
                                                                                    caplog):
    cli.main(["parse", "--config", str(make("first")), "--corpus", "papers", "--accept-config"])
    record = legacy / "parsed" / "papers" / RECORD
    before = record.read_bytes()

    cli.main(["parse", "--config", str(make("b", run_id="b-v1.0")), "--corpus", "papers"])

    assert len(spy) == 2 and record.read_bytes() == before
    flat = make("flat", run_id="flat-v1.0", parsing={"heading_levels": "flat"})
    text = refused(["parse", "--config", str(flat), "--corpus", "papers"], caplog)
    assert f"was built by run {BUILT} under other settings" in text and "b-v1.0" not in text


def test_a_change_the_cli_lets_through_is_recorded_under_the_run_that_made_it(chunked, make, spy):
    """The other half: a record that differs is replaced (accepted), and so is one with nothing to protect."""
    record = chunked / "chunks" / "papers" / RECORD
    for path in (chunked / "chunks" / "papers").glob("*.jsonl"):
        path.unlink()                                                     # nothing to protect: no refusal
    cli.main(["chunk", "--config", str(make("size512", run_id="size512-v1.0", **BIGGER)), "--corpus", "papers"])
    recorded = yaml.safe_load(record.read_text(encoding="utf-8"))
    assert (recorded["run_id"], recorded["chunking"]["target_tokens"]) == ("size512-v1.0", 512)


def test_a_change_in_another_section_passes(chunked, make, spy):
    cli.main(["chunk", "--config", str(make("k", run_id="k-v1.0", retrieval={"k_max": 10}))])
    assert spy == ["chunkeval.corpus.chunking:run"]


def test_a_folder_without_outputs_has_nothing_to_protect(chunked, make, spy):
    """Only the record is left (the chunk files were deleted): whatever it says, a run builds new ones."""
    for path in (chunked / "chunks" / "papers").glob("*.jsonl"):
        path.unlink()
    cli.main(["chunk", "--config", str(make("size512", run_id="size512-v1.0", **BIGGER)), "--corpus", "papers"])
    assert spy == ["chunkeval.corpus.chunking:run"]


def test_only_the_selected_corpora_are_checked(chunked, make, spy, caplog):
    """The record of reports differs, papers' doesn't."""
    path = chunked / "chunks" / "reports" / RECORD
    record = yaml.safe_load(path.read_text(encoding="utf-8"))
    record["chunking"]["overlap_ratio"] = 0.3
    path.write_text(yaml.safe_dump(record), encoding="utf-8")

    cli.main(["chunk", "--config", str(make("p")), "--corpus", "papers"])
    assert spy == ["chunkeval.corpus.chunking:run"]
    text = refused(["chunk", "--config", str(make("both"))], caplog)
    assert "chunking.overlap_ratio: 0.3 -> 0.12" in text and str(chunked / "chunks" / "papers") not in text


@pytest.mark.parametrize("override, corpus, is_refused, key", [
    ({"parsing": {"heading_levels": "flat"}}, "papers", True, "parsing.heading_levels"),
    ({"parsing": {"body": {"papers": {"start_titles": ["introduction"]}}}}, "papers", True,
     "parsing.body.papers.start_titles"),
    ({"parsing": {"body": {"papers": {"start_titles": ["introduction"]}}}}, "reports", False, None),
    ({"parsing": {"body": {"reports": {"drop_titles": ["contents"]}}}}, "papers", False, None),
    ({"parsing": {"skip_section_titles": ["references"]}}, "papers", False, None),    # only gen-qa reads it
    ({"paths": {"corpora": {"theses": "pdfs/theses"}}, "parsing": {"body": {"theses": {"start_titles": ["intro"]}}}},
     "papers", False, None),                                                           # a new corpus and its rule
], ids=["heading levels", "own body rule", "another corpus's change in the body rule", "another body rule",
        "skip_section_titles", "a new corpus"])
def test_parse_compares_what_decides_that_corpus_only(override, corpus, is_refused, key, legacy, make, fake_parse,
                                                       spy, caplog):
    cli.main(["parse", "--config", str(make("first")), "--corpus", corpus, "--accept-config"])    # legacy: asks once
    spy.clear()
    other = make("other", run_id="other-v1.0", **override)
    if is_refused:
        assert f"{key}: " in refused(["parse", "--config", str(other), "--corpus", corpus], caplog)
        assert spy == []
    else:
        cli.main(["parse", "--config", str(other), "--corpus", corpus])
        assert spy == ["chunkeval.corpus.parsing:run"]


def test_parse_with_another_pdf_folder_is_refused_and_deletes_nothing(legacy, make, fake_parse, spy, caplog, tmp_path):
    """`parse` deletes the parsed JSON of every document whose PDF isn't in the corpus's folder."""
    cli.main(["parse", "--config", str(make("first")), "--accept-config"])
    (tmp_path / "elsewhere").mkdir()
    (tmp_path / "elsewhere" / "z.pdf").write_bytes(b"")
    before = snapshot(legacy)
    spy.clear()

    text = refused(["parse", "--config", str(make("moved", run_id="moved-v1.0",
                                                     paths={"corpora": {"papers": str(tmp_path / "elsewhere")}}))],
                   caplog)

    assert f'paths.corpora.papers: "{tmp_path / "pdfs" / "papers"}" -> "{tmp_path / "elsewhere"}"' in text
    assert snapshot(legacy) == before and spy == [] and (legacy / "parsed" / "papers" / "a.json").exists()


# --- outputs without a record (today's data/) ------------------------------------------------------

BAD_RECORDS = {
    "none": None,
    "empty": "",
    "half written": "run_id: base-v1.0\nchunking:\n  target_tok",
    "not yaml": "chunking: [unclosed",
    "a list": "- just\n- a list\n",
    "not text": b"\xff\xfe\x00\x01",
}


@pytest.mark.parametrize("command", ["parse", "chunk"])
@pytest.mark.parametrize("state", BAD_RECORDS)
def test_output_without_a_usable_record_is_refused_once(command, state, legacy, make, fake_parse, spy, caplog, counter):
    """Parsed documents with no record, as today's data/, and chunk files with none (or one that can't be read)."""
    folder = legacy / ("parsed" if command == "parse" else "chunks") / "papers"
    if command == "chunk":
        write_jsonl(folder / "sentence_overlap.jsonl", [{"chunk_id": "x"}])
    if BAD_RECORDS[state] is not None:
        data = BAD_RECORDS[state]
        (folder / RECORD).write_bytes(data if isinstance(data, bytes) else data.encode())
    argv = [command, "--config", str(make("first")), "--corpus", "papers"]
    before = snapshot(legacy)

    text = refused(argv, caplog)

    assert spy == [] and snapshot(legacy) == before
    assert str(folder) in text
    assert ("nothing recorded how its output was built" if state == "none" else "can't be read") in text
    assert "one --accept-config is enough" in text

    cli.main([*argv, "--accept-config"])                                 # once
    assert spy == [f"chunkeval.corpus.{'parsing' if command == 'parse' else 'chunking'}:run"]
    assert yaml.safe_load((folder / RECORD).read_text(encoding="utf-8"))["run_id"] == BUILT
    assert "--accept-config takes it as built by this config" in caplog.text
    cli.main(argv)                                                        # not again
    assert len(spy) == 2


# --- a first run stopped by Ctrl+C resumes -------------------------------------------------------

def test_a_first_parse_stopped_after_its_first_output_resumes_without_accept_config(make, tmp_path, fake_parse, spy):
    for name in ("a", "b"):
        (tmp_path / "pdfs" / "papers").mkdir(parents=True, exist_ok=True)
        (tmp_path / "pdfs" / "papers" / f"{name}.pdf").write_bytes(b"")
    argv = ["parse", "--config", str(make("first")), "--corpus", "papers"]
    fake_parse.stop_on = "b"
    with pytest.raises(SystemExit) as e:
        cli.main(argv)
    assert e.value.code == 130
    folder = tmp_path / "data" / "parsed" / "papers"
    assert (folder / "a.json").exists() and not (folder / "b.json").exists() and (folder / RECORD).exists()

    fake_parse.stop_on = None
    cli.main(argv)
    assert fake_parse.parsed[-1] == "b" and (folder / "b.json").exists()


def test_a_first_chunk_stopped_after_its_first_output_resumes_without_accept_config(make, legacy, counter, spy,
                                                                                      monkeypatch):
    argv = ["chunk", "--config", str(make("first")), "--corpus", "papers"]
    real, written = chunking.write_jsonl, []

    def stop_after_the_first(path, records):
        if written:
            raise KeyboardInterrupt
        written.append(path)
        return real(path, records)
    monkeypatch.setattr(chunking, "write_jsonl", stop_after_the_first)
    with pytest.raises(SystemExit) as e:
        cli.main(argv)
    assert e.value.code == 130
    folder = legacy / "chunks" / "papers"
    assert len(list(folder.glob("*.jsonl"))) == 1 and (folder / RECORD).exists()

    monkeypatch.setattr(chunking, "write_jsonl", real)
    cli.main(argv)
    assert len(list(folder.glob("*.jsonl"))) == 6 and len(spy) == 2


def test_parse_writes_its_record_before_it_deletes_a_document_without_a_pdf(legacy, make, fake_parse, spy,
                                                                          monkeypatch):
    """The orphan deletion is the first change `parse` makes in a corpus's folder (and the worst one: another PDF
    folder deletes every document). Stopped there, a first run must resume without --accept-config, so the record
    is already written."""
    folder = legacy / "parsed" / "papers"
    write_json(folder / "gone.json", {})                                  # its PDF isn't in the corpus folder
    argv = ["parse", "--config", str(make("first")), "--corpus", "papers"]
    real_unlink = Path.unlink

    def stop_at_the_orphan(self, missing_ok=False):
        if self.name == "gone.json":
            raise KeyboardInterrupt
        return real_unlink(self, missing_ok=missing_ok)
    monkeypatch.setattr(Path, "unlink", stop_at_the_orphan)
    with pytest.raises(SystemExit) as e:
        cli.main([*argv, "--accept-config"])                              # parsed documents, no record: asks once
    assert e.value.code == 130
    assert (folder / "gone.json").exists() and (folder / RECORD).exists()

    monkeypatch.setattr(Path, "unlink", real_unlink)
    cli.main(argv)                                                        # resumes without it
    assert not (folder / "gone.json").exists() and len(spy) == 2


# --- the record file ----------------------------------------------------------------------------------

def test_the_record_is_written_atomically_and_leaves_no_temp_file(cfg, tmp_path, monkeypatch):
    folder = tmp_path / "data" / "chunks" / "papers"
    path = data_record.write_record(folder, cfg)
    assert sorted(p.name for p in folder.iterdir()) == [RECORD]
    assert yaml.safe_load(path.read_text(encoding="utf-8")) == config.portable(cfg.model_dump(mode="json"))
    first = path.read_bytes()
    cfg.chunking.target_tokens = 512

    def half_a_dump(data, stream, **kwargs):
        stream.write("run_id: half\nchunk")
        stream.flush()
        raise OSError("disk full")
    with monkeypatch.context() as m:                                      # a failure in the middle of the dump
        m.setattr(data_record.yaml, "safe_dump", half_a_dump)
        with pytest.raises(OSError, match="disk full"):
            data_record.write_record(folder, cfg)
    assert path.read_bytes() == first and sorted(p.name for p in folder.iterdir()) == [RECORD]

    real_replace, swaps = os.replace, []

    def interrupted(src, dst):
        swaps.append((Path(src), Path(dst)))
        if Path(dst) == path:
            raise KeyboardInterrupt
        return real_replace(src, dst)
    with monkeypatch.context() as m:                                      # Ctrl+C right before the swap
        m.setattr(os, "replace", interrupted)
        with pytest.raises(KeyboardInterrupt):
            data_record.write_record(folder, cfg)
    assert path.read_bytes() == first and sorted(p.name for p in folder.iterdir()) == [RECORD]
    (temp, target), = swaps
    assert target == path and temp.parent == folder and temp != path      # swapped in from the same folder

    data_record.write_record(folder, cfg)
    assert yaml.safe_load(path.read_text(encoding="utf-8"))["chunking"]["target_tokens"] == 512
    assert sorted(p.name for p in folder.iterdir()) == [RECORD]


# --- both guards at once ----------------------------------------------------------------------------

def test_one_refusal_names_both_changes_and_one_accept_config_clears_both(chunked, make, spy, caplog, tmp_path):
    """The run's config differs (qa.critic_min_score) and so do the chunk settings: the user is shown both
    before one --accept-config replaces both. A refusal changes neither record."""
    run = tmp_path / "runs" / BUILT
    both = make("both", qa={"critic_min_score": 3}, **BIGGER)
    run_record, data_record_bytes = (run / "config.yaml").read_bytes(), (chunked / "chunks" / "papers" / RECORD).read_bytes()

    text = refused(["chunk", "--config", str(both)], caplog)

    assert "qa.critic_min_score: 4 -> 3" in text and "chunking.target_tokens: 256 -> 512" in text
    assert text.count("--accept-config") == 1                            # one way on, for both
    assert spy == [] and not (run / "config_history").exists()
    assert (run / "config.yaml").read_bytes() == run_record
    assert (chunked / "chunks" / "papers" / RECORD).read_bytes() == data_record_bytes

    cli.main(["chunk", "--config", str(both), "--accept-config"])
    assert spy == ["chunkeval.corpus.chunking:run"] and len(list((run / "config_history").glob("*.yaml"))) == 1
    assert yaml.safe_load((run / "config.yaml").read_text(encoding="utf-8"))["qa"]["critic_min_score"] == 3
    assert yaml.safe_load((chunked / "chunks" / "papers" / RECORD).read_text(encoding="utf-8"))["chunking"][
        "target_tokens"] == 512
    cli.main(["chunk", "--config", str(both)])                           # both records are the new ones now
    assert len(spy) == 2


def test_the_run_alone_or_the_data_alone_each_refuse_in_their_own_words(chunked, make, caplog):
    run_only = refused(["chunk", "--config", str(make("k", retrieval={"k_max": 10}))], caplog)
    assert "retrieval.k_max: 20 -> 10" in run_only and "built by run" not in run_only
    data_only = refused(["chunk", "--config", str(make("c", run_id="c-v1.0", **BIGGER))], caplog)
    assert "built by run" in data_only and "recorded (" not in data_only


# --- a check that can't finish ----------------------------------------------------------------------

@pytest.mark.parametrize("raised, code, logged", [
    (KeyboardInterrupt(), 130, "interrupted while checking the settings"),
    (RuntimeError("boom"), 1, "the check of the settings failed"),
])
def test_a_check_stopped_by_ctrl_c_or_an_error_ends_before_anything_is_written(raised, code, logged, chunked, make,
                                                                                spy, monkeypatch, tmp_path):
    """Ctrl+C while a guard checks (filter-qa may wait on Ollama for the critic's digest), or an error in it (a
    corrupt chunk file, say): the stage ends with its exit code, nothing is written and the log file is closed,
    also with --accept-config, which never lets an unchecked stage through. An error is logged with its traceback,
    Ctrl+C without one."""
    def guard(*args, **kwargs):
        raise raised
    monkeypatch.setattr(chunking, "data_changes", guard)
    before = snapshot(chunked)

    with pytest.raises(SystemExit) as e:
        cli.main(["chunk", "--config", str(make("other", run_id="other-v1.0")), "--accept-config"])

    assert e.value.code == code
    assert spy == [] and snapshot(chunked) == before
    assert not (tmp_path / "runs" / "other-v1.0" / "config.yaml").exists()
    logs = tmp_path / "runs" / "other-v1.0" / "logs"
    assert not any(isinstance(h, logging.FileHandler) and Path(h.baseFilename).parent == logs
                   for h in logging.getLogger().handlers)                 # the log file is closed
    text = logs_of(tmp_path / "runs", "other-v1.0", "chunk")
    assert logged in text
    assert ("Traceback" in text) == (code == 1)


# --- the real guard runs under the fakes of the stage functions --------------------------------------

def test_the_guard_is_not_replaced_by_the_fakes_of_the_stage_functions(make, legacy, calls, caplog):
    folder = legacy / "chunks" / "papers"
    write_jsonl(folder / "sentence_overlap.jsonl", [{"chunk_id": "x"}])
    data_record.write_record(folder, load_config(make("built")))         # a record written by hand
    other = make("size512", run_id="size512-v1.0", **BIGGER)

    assert "chunking.target_tokens: 256 -> 512" in refused(["chunk", "--config", str(other), "--corpus", "papers"],
                                                            caplog)
    assert calls == []
    cli.main(["chunk", "--config", str(other), "--corpus", "papers", "--accept-config"])
    assert [c["target"] for c in calls] == ["chunkeval.corpus.chunking:run"]


# --- the record is no document ----------------------------------------------------------------------

def test_the_record_in_the_parsed_folder_is_no_document(legacy, make, fake_parse, spy, counter, tmp_path):
    cli.main(["parse", "--config", str(make("first")), "--accept-config"])
    cfg = load_config(make("first"))
    folder = legacy / "parsed" / "papers"
    assert (folder / RECORD).exists() and sorted(p.name for p in folder.glob("*.json")) == ["a.json", "b.json"]

    assert parsing.doc_id_clashes(cfg, ["papers", "reports"]) == []
    assert [d.doc_id for d in generation.select_docs(cfg, "papers", None)] == ["a", "b"]
    assert sorted(answering.doc_titles(cfg, "papers")) == ["a", "b"]
    cli.main(["chunk", "--config", str(make("first"))])
    chunks = list(read_jsonl(legacy / "chunks" / "papers" / "sentence_overlap.jsonl"))
    assert {c["doc_id"] for c in chunks} == {"a", "b"}


# --- embed ------------------------------------------------------------------------------------------

@pytest.fixture
def embedded(make, tmp_path, fake):
    """Chunk files for every corpus and variant, embedded by the real `embed` stage (a fake embedder) under run
    BUILT. Returns (data dir, the fake's events)."""
    cfg = load_config(make("built"))
    for corpus in cfg.paths.corpora:
        for variant in variants(cfg):
            write_jsonl(chunks_file(cfg, corpus, variant), make_chunks(corpus, variant))
    cli.main(["embed", "--config", str(make("built"))])
    assert sorted(fake.loads) == ["bge_m3", "qwen3_06b"]
    for list_ in (fake.loads, fake.encoded):
        list_.clear()
    fake.gpu_checks = 0
    return cfg.paths.data_dir, fake


QWEN_NEW = {"embedding": {"models": {"qwen3_06b": {"revision": "0" * 40}}}}


def test_embed_refuses_vectors_made_with_another_model_revision(embedded, make, caplog, tmp_path):
    data, events = embedded
    before = snapshot(data)

    text = refused(["embed", "--config", str(make("rev", run_id="rev-v1.0", **QWEN_NEW))], caplog)

    assert events.loads == [] and events.gpu_checks == 0                 # no model was loaded
    assert snapshot(data) == before and not (tmp_path / "runs" / "rev-v1.0").joinpath("config.yaml").exists()
    # one line for each corpus, not one for each of its six variants
    assert text.count("embedding.models.qwen3_06b.revision: ") == 2
    assert f'embedding.models.qwen3_06b.revision: "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3" -> "{"0" * 40}"' in text
    assert str(data / "embeddings" / "qwen3_06b" / "papers") in text and "bge_m3" not in text


def test_embed_checks_only_the_selected_embedders(embedded, make, caplog):
    _, events = embedded
    rev = make("rev", run_id="rev-v1.0", **QWEN_NEW)
    cli.main(["embed", "--config", str(rev), "--embedder", "bge_m3"])
    assert events.loads == []                                            # nothing to embed, and no refusal
    refused(["embed", "--config", str(rev)], caplog)


def test_embed_accepts_the_new_revision_and_refuses_the_old_one(embedded, make, caplog):
    _, events = embedded
    rev = make("rev", run_id="rev-v1.0", **QWEN_NEW)
    refused(["embed", "--config", str(rev)], caplog)

    cli.main(["embed", "--config", str(rev), "--accept-config"])
    assert events.loads == ["qwen3_06b"]                                 # only the model that changed
    events.loads.clear()
    cli.main(["embed", "--config", str(rev)])
    assert events.loads == []
    text = refused(["embed", "--config", str(make("old", run_id="old-v1.0"))], caplog)
    assert f'embedding.models.qwen3_06b.revision: "{"0" * 40}" -> "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3"' in text


def test_embed_reembeds_a_changed_chunk_file_and_an_interrupted_one_without_asking(embedded, make):
    """A new chunk file under the same settings was refused or accepted at `chunk`; a .npy without its .json is an
    embed that was interrupted (the .json is removed first and written last)."""
    data, events = embedded
    cfg = load_config(make("built"))
    write_jsonl(chunks_file(cfg, "papers", "sentence_overlap"), make_chunks("papers", "sentence_overlap", n=4))
    cli.main(["embed", "--config", str(make("same", run_id="same-v1.0"))])
    assert sorted(events.loads) == ["bge_m3", "qwen3_06b"] and len(events.encoded) == 2 * 4

    events.encoded.clear()
    (data / "embeddings" / "bge_m3" / "reports" / "character_overlap.json").unlink()
    cli.main(["embed", "--config", str(make("same", run_id="same-v1.0"))])
    assert [name for name, _ in events.encoded] == ["bge_m3"] * 3


# --- filter-qa --------------------------------------------------------------------------------------

@pytest.fixture
def filtered(two_corpora, make, ollama, monkeypatch, tmp_path):
    """Both corpora of test_filtering's `two_corpora`, filtered by the real stage (a fake critic and digest) under run
    BUILT. Returns the cfg, the critic (its `calls`), `write(name, **override)` for a config file of that cfg, the
    models Ollama was asked a digest of (`digests`) and `set_digest(0, digest)`."""
    cfg, critic, _, _ = two_corpora
    digests, current_digest = [], ["sha256:fake"]

    def digest(base_url, model):
        digests.append(model)
        return current_digest[0]
    monkeypatch.setattr(filtering, "ollama_model_digest", digest)
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://fake/v1")

    def write(name, **override):
        raw = merge_config(config.portable(cfg.model_dump(mode="json")), override)
        path = tmp_path / f"{name}.yaml"
        path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
        return path

    cli.main(["filter-qa", "--config", str(write("built", run_id=BUILT))])
    assert critic.calls and digests
    critic.calls.clear()
    digests.clear()
    return SimpleNamespace(cfg=cfg, critic=critic, write=write, digests=digests, set_digest=current_digest.__setitem__)


def files_of(cfg) -> dict:
    return snapshot(cfg.paths.data_dir / "qa")


def test_filter_qa_refuses_another_threshold_and_asks_the_critic_nothing(filtered, caplog, tmp_path):
    before = files_of(filtered.cfg)
    other = filtered.write("other", run_id="other-v1.0", qa={"critic_min_score": 3})

    text = refused(["filter-qa", "--config", str(other)], caplog)

    assert "critic_min_score: 4 -> 3" in text
    assert str(filtered.cfg.paths.data_dir / "qa") + ", corpus papers" in text and ", corpus reports" in text
    assert filtered.critic.calls == [] and files_of(filtered.cfg) == before
    assert not (tmp_path / "runs" / "other-v1.0" / "config.yaml").exists()
    assert "critic_min_score: 4 -> 3" in logs_of(tmp_path / "runs", "other-v1.0", "filter-qa")


def test_filter_qa_refuses_another_digest_of_the_critic(filtered, caplog):
    before = files_of(filtered.cfg)
    filtered.set_digest(0, "sha256:new")

    text = refused(["filter-qa", "--config", str(filtered.write("same", run_id="same-v1.0"))], caplog)

    assert 'critic.digest: "sha256:fake" -> "sha256:new"' in text
    assert filtered.critic.calls == [] and files_of(filtered.cfg) == before


def test_filter_qa_accepts_once_and_then_the_new_settings_pass_and_the_old_are_refused(filtered, caplog):
    other = filtered.write("other", run_id="other-v1.0", qa={"critic_min_score": 3})
    refused(["filter-qa", "--config", str(other)], caplog)

    cli.main(["filter-qa", "--config", str(other), "--accept-config"])
    settings = filter_provenance(filtered.cfg)
    assert {s["critic_min_score"] for s in settings.values()} == {3}
    cli.main(["filter-qa", "--config", str(other)])
    assert "critic_min_score: 3 -> 4" in refused(["filter-qa", "--config", str(filtered.write("old"))], caplog)


def filter_provenance(cfg) -> dict:
    return filtering.read_filter_provenance(cfg)


def test_filter_qa_refuses_lines_without_a_recorded_corpus_and_asks_ollama_nothing(filtered, caplog):
    """The question set of a study made before the settings were recorded."""
    paths = filter_paths(filtered.cfg)
    paths["provenance"].unlink()
    before = files_of(filtered.cfg)

    text = refused(["filter-qa", "--config", str(filtered.write("same", run_id="same-v1.0"))], caplog)

    assert text.count("nothing recorded how its output was built") == 2 and "one --accept-config is enough" in text
    assert filtered.digests == [] and filtered.critic.calls == [] and files_of(filtered.cfg) == before

    cli.main(["filter-qa", "--config", str(filtered.write("same", run_id="same-v1.0")), "--accept-config"])
    assert set(filter_provenance(filtered.cfg)) == {"papers", "reports"}
    cli.main(["filter-qa", "--config", str(filtered.write("same", run_id="same-v1.0"))])


UNREADABLE_PROVENANCE = {
    "half written": b'{"settings_by_corpus": [',
    "a list": b"[]",
    "not a mapping": b'{"settings_by_corpus": []}',
    "no settings_by_corpus": b"{}",
    "not text": b"\xff\xfe\x00",
}


@pytest.mark.parametrize("accept", [[], ["--accept-config"]], ids=["refused", "accepted"])
@pytest.mark.parametrize("content", UNREADABLE_PROVENANCE.values(), ids=UNREADABLE_PROVENANCE)
def test_filter_qa_with_an_unreadable_provenance_file_ends_before_writing_anything(filtered, caplog, tmp_path, content,
                                                                                    accept):
    """`run` reads the file after it has replaced filtered.jsonl and rejected.jsonl, and would stop there before it
    records anything: accepted, it would have replaced the question set and left every later try refused and
    crashing the same way. So the stage ends first, and --accept-config doesn't change that."""
    filter_paths(filtered.cfg)["provenance"].write_bytes(content)
    before = files_of(filtered.cfg)

    text = refused(["filter-qa", "--config", str(filtered.write("same", run_id="same-v1.0")), *accept], caplog)

    assert "filtered.provenance.json can't be read" in text and "Fix the file, or remove it" in text
    assert "Nothing was changed" in text and "one --accept-config is enough" not in text
    assert filtered.critic.calls == [] and filtered.digests == [] and files_of(filtered.cfg) == before
    assert not (tmp_path / "runs" / "same-v1.0" / "config.yaml").exists()


def test_filter_qa_unreadable_provenance_stops_also_a_corpus_without_lines(filtered, caplog):
    """The stage crashes on the file whichever corpus it filters, so also `--corpus X` with no line of X yet, which
    the guard of a corpus with lines doesn't reach."""
    paths = filter_paths(filtered.cfg)
    for name in ("filtered", "rejected"):
        write_jsonl(paths[name], [r for r in read_jsonl(paths[name]) if r["corpus"] == "papers"])
    paths["provenance"].write_bytes(b'{"settings_by_corpus": [')
    before = files_of(filtered.cfg)

    for accept in ([], ["--accept-config"]):
        text = refused(["filter-qa", "--config", str(filtered.write("same", run_id="same-v1.0")), "--corpus", "reports",
                        *accept], caplog)
        assert "filtered.provenance.json can't be read" in text
    assert filtered.critic.calls == [] and files_of(filtered.cfg) == before


def test_filter_qa_runs_again_once_the_unreadable_provenance_file_is_removed(filtered, caplog):
    """The way out the message names: remove the file, accept once (nothing is recorded), and it is recorded."""
    paths = filter_paths(filtered.cfg)
    paths["provenance"].write_bytes(b"[]")
    same = filtered.write("same", run_id="same-v1.0")
    refused(["filter-qa", "--config", str(same)], caplog)
    paths["provenance"].unlink()

    assert "nothing recorded how its output was built" in refused(["filter-qa", "--config", str(same)], caplog)
    cli.main(["filter-qa", "--config", str(same), "--accept-config"])
    assert set(filter_provenance(filtered.cfg)) == {"papers", "reports"}
    cli.main(["filter-qa", "--config", str(same)])


def test_filter_qa_with_a_critic_that_is_not_pulled_ends_before_writing_anything(filtered, caplog, monkeypatch, tmp_path):
    """The digest of a model Ollama doesn't have: no traceback, and nothing written, accepted or not."""
    def not_pulled(base_url, model):
        raise RuntimeError(f"Ollama model {model} is not pulled (ollama pull {model})")
    monkeypatch.setattr(filtering, "ollama_model_digest", not_pulled)
    before = files_of(filtered.cfg)

    for accept in ([], ["--accept-config"]):
        text = refused(["filter-qa", "--config", str(filtered.write("same", run_id="same-v1.0")), *accept], caplog)
        assert "gpt-oss:20b is not pulled (ollama pull gpt-oss:20b)" in text and "Nothing was changed" in text
    assert filtered.critic.calls == [] and files_of(filtered.cfg) == before
    assert not (tmp_path / "runs" / "same-v1.0" / "config.yaml").exists()


def test_filter_qa_checks_only_corpora_with_lines(filtered, caplog):
    """reports has no line in filtered.jsonl or rejected.jsonl (and no record): no check, whatever changed."""
    paths = filter_paths(filtered.cfg)
    for name in ("filtered", "rejected"):
        write_jsonl(paths[name], [r for r in read_jsonl(paths[name]) if r["corpus"] == "papers"])
    write_json(paths["provenance"], {"settings_by_corpus": {"papers": filter_provenance(filtered.cfg)["papers"]}})
    before = files_of(filtered.cfg)
    other = filtered.write("other", run_id="other-v1.0", qa={"critic_min_score": 3})

    text = refused(["filter-qa", "--config", str(other)], caplog)             # every corpus: papers has lines
    assert ", corpus papers" in text and ", corpus reports" not in text
    assert filtered.critic.calls == [] and files_of(filtered.cfg) == before

    cli.main(["filter-qa", "--config", str(other), "--corpus", "reports"])    # reports: nothing to replace
    assert filter_provenance(filtered.cfg)["reports"]["critic_min_score"] == 3    # it ran
    assert filter_provenance(filtered.cfg)["papers"]["critic_min_score"] == 4     # papers is as it was


def test_filter_qa_that_cannot_reach_ollama_ends_before_writing_anything(filtered, caplog, monkeypatch, tmp_path):
    def unreachable(base_url, model):
        raise requests.ConnectionError("connection refused")
    monkeypatch.setattr(filtering, "ollama_model_digest", unreachable)
    before = files_of(filtered.cfg)

    text = refused(["filter-qa", "--config", str(filtered.write("same", run_id="same-v1.0"))], caplog)

    assert "Ollama at http://fake/v1 can't be reached (ConnectionError)" in text and "nothing was changed" in text
    assert filtered.critic.calls == [] and files_of(filtered.cfg) == before
    assert not (tmp_path / "runs" / "same-v1.0" / "config.yaml").exists()
    assert refused(["filter-qa", "--config", str(filtered.write("same", run_id="same-v1.0")), "--accept-config"],
                   caplog)                                                    # --accept-config doesn't skip the check
