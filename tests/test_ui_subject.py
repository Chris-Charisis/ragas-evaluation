"""ui/subject.py and prompts/templates/: the templates are the shipped prompts with the subject taken out, filling them
gives prompt files the stages load, and a config's subject is read back from its three files.

Offline: the shipped prompts and the templates are only read; every file that is written is under tmp_path.
"""
import json
import re
from types import SimpleNamespace

import pytest

from chunkeval.core import prompts
from chunkeval.core.schema import REPO_ROOT
from chunkeval.evaluation import answering
from chunkeval.qa import filtering, generation
from chunkeval.ui import subject

SHIPPED = REPO_ROOT / "prompts"
TEMPLATES = SHIPPED / "templates"
LOADERS = {"qa_generation": (generation.load_prompt, generation.PROMPT_SECTIONS),
           "qa_critic": (filtering.load_critic_prompt, filtering.CRITIC_PROMPT_SECTIONS),
           "rag_answer": (answering.load_prompt, answering.PROMPT_SECTIONS)}
HOSPITAL = {"subject_collection": "contracts and policies of a hospital",
            "subject_asker": "a hospital administrator",
            "subject_details": "a department, a supplier, a contract, a year"}


def sections(folder, name) -> dict[str, str]:
    return prompts.load_sections(folder / f"{name}.md", LOADERS[name][1])


def write(folder, texts) -> SimpleNamespace:
    """The three files in `folder`, as a config's `prompts` names them."""
    folder.mkdir(parents=True, exist_ok=True)
    for name, text in texts.items():
        (folder / f"{name}.md").write_bytes(text.encode("utf-8"))
    return at(folder)


def at(folder) -> SimpleNamespace:
    return SimpleNamespace(**{name: folder / f"{name}.md" for name in subject.NAMES})


# --------------------------------------------------------------------------------------
# The templates
# --------------------------------------------------------------------------------------

# Every line of a template section that isn't the shipped line at its place.
REWORDED = {
    ("qa_generation", "system"): [
        "You write evaluation questions for a retrieval system. The system searches a large collection of "
        "{{collection}} (many documents on related topics) and answers questions from the passages it retrieves. Each "
        "question you write will be asked to that system, and the passage you were given is the evidence it has to "
        "find.",
        "3. Must be specific within the whole collection. Include at least one distinguishing detail: {{details}}. "
        '"What causes delays?" is too general; "Why was the opening of the Lindau ferry terminal delayed in 2016?" is '
        "specific. The document title can help you name the subject.",
        "4. Must be something {{asker}} would ask: not about figure or table numbers, citations, author names, page "
        "layout or contact details.",
        "- factoid: asks for a specific fact: what, which, who, where or when (a name, an organisation, a place, a "
        "method, an event).",
        "Example input (from another collection: it shows the format, not the subject):",
        "Document title: Noise barriers along the ring road of Halden: measurements after three years",
        "Section: 3. Results > 3.2 Sound levels",
        "Sound levels were measured at 14 homes in the Nordby and Eastgate districts during spring 2019. Homes behind "
        "the timber barrier TB-4 recorded 52 dB on average, against 61 dB for homes without a barrier. The gap was "
        "largest for homes closer than 40 m to the road.",
        '{"question": "What average sound level did homes behind the timber barrier TB-4 record in the spring 2019 '
        'measurements in the Nordby and Eastgate districts of Halden?", "answer": "Homes behind the timber barrier '
        'TB-4 recorded 52 dB on average in the spring 2019 measurements in the Nordby and Eastgate districts.", '
        '"evidence_quotes": ["Sound levels were measured at 14 homes in the Nordby and Eastgate districts during '
        'spring 2019.", "Homes behind the timber barrier TB-4 recorded 52 dB on average, against 61 dB for homes '
        'without a barrier."], "question_type": "numeric"}',
    ],
    ("qa_critic", "system_passage"): [
        "You check question-answer pairs written to evaluate a retrieval system. The system searches a large "
        "collection of {{collection}} (many documents on related topics) and answers questions from the passages it "
        "retrieves. Another model wrote each pair from the PASSAGE shown to you, and quoted the evidence for its "
        "answer. Your scores decide whether the pair enters the evaluation set. Many generated pairs have a flaw; "
        "your job is to find it. A score of 5 means you looked for the problem described and it is not there.",
        '1. question_asks_for: in a few words, what the QUESTION asks for (for example "the organisation that UNICEF '
        'works under", "the reason sales fell in 2019").',
        "- 1: the answer gives something other than what is asked: a restatement of the question, a fact the question "
        'already contains (the question asks which organisation UNICEF works under and the answer is "UNICEF"), or a '
        "different quantity. Also 1 when the question's premise does not fit the passage, or the question is not a "
        "sensible question.",
    ],
    ("qa_critic", "system_question"): [
        "You review questions written to evaluate a retrieval system. The system searches a large collection of "
        "{{collection}} (many documents on related topics) and answers questions from the passages it retrieves. You "
        "see ONLY the question, exactly as a user of the system would ask it, with no document. Many generated "
        "questions have a flaw; your job is to find it. A score of 5 means you looked for the problem described and "
        "it is not there.",
        "1. unresolved_references: phrases in the question that point to one particular thing the question never "
        'identifies, so a reader cannot tell which one is meant: "the warehouses" (which warehouses?), "the full '
        'model" (which model?), "the two control groups", "these companies", "the dataset", "their". NOT unresolved: '
        'what the question asks for ("which project ...", "which two organisations ..."); a thing the question '
        'describes itself ("the project launched in June 2018 for small harbours in Ghana", "first-year nursing '
        'students in Portugal"); proper names ("UNICEF", "the NORDLYS project"); general terms ("nursing students", '
        '"small harbours"). An empty list if there is none.',
        "specificity: in a large collection of {{collection}}, does the question identify the context it is about well "
        "enough to have one clear answer?",
        "- 5: a distinguishing detail named in the question ({{details}}), or the description of a unique event or "
        'entity ("the merger that forms the country\'s only ferry operator"), ties it to one context.',
        "- 3: a narrow topic but no such detail, so documents about other cases would answer it differently (\"What "
        'factor determined the number of tickets sold online?": whose, when?); or textbook knowledge that many '
        "documents state.",
        '- 1: a generic question that many documents answer differently ("What is the role of training?", "What are '
        'the main causes of delay?").',
        "usefulness: would {{asker}} plausibly ask it?",
    ],
    ("rag_answer", "system"): [
        "You answer questions for a retrieval system. The system searches a large collection of {{collection}} (many "
        "documents on related topics). For each question it retrieves a few passages, the CONTEXT, each shown with the "
        "title of the document it comes from, and you answer the QUESTION from them.",
        "2. The passages come from different documents, and some are not relevant. Use the ones that answer the "
        "question and ignore the others. Do not mix up facts about different settings (the setting is what a question "
        "or a document is about, such as {{details}}): a passage whose text or document title names a setting "
        "different from the question's is about another case, so do not use it for that question.",
        "5. Write plain sentences: no markdown, no lists, no headings. Do not mention the CONTEXT, the passages, their "
        'numbers or the document titles ("according to passage 2", "the context states", "the document titled"): '
        "state the facts directly.",
        "6. A question often names the setting it asks about. The document title often shows it, and the passage text "
        "often does not repeat it; a passage that does not repeat the setting can still answer the question. Answer "
        "whenever the CONTEXT holds the information the question asks for, even when it does not repeat the setting "
        "and when it words the information differently from the question. If it holds only part of what the question "
        "asks, give that part and stop: do not add sentences about what the CONTEXT does not say.",
        "Example input (from another collection: it shows the format, not the subject):",
        "Document: Resident groups and the planning of quiet streets in southern Jutland",
        "Support for quiet streets grew mainly through resident groups, which handed out leaflets supplied by the "
        "municipality.",
        "Document: Noise barriers along the ring road of Halden: measurements after three years",
        "Sound levels were measured at 14 homes in the Nordby and Eastgate districts during spring 2019. Homes behind "
        "the timber barrier TB-4 recorded 52 dB on average, against 61 dB for homes without a barrier.",
        "QUESTION: What average sound level did homes behind the timber barrier TB-4 record in the spring 2019 "
        "measurements in the Nordby and Eastgate districts of Halden?",
        "Homes behind the timber barrier TB-4 recorded 52 dB on average in the spring 2019 measurements in the Nordby "
        "and Eastgate districts.",
    ],
}


@pytest.mark.parametrize("name", subject.NAMES)
def test_a_template_is_the_shipped_prompt_but_for_the_reworded_lines(name):
    shipped, template = sections(SHIPPED, name), sections(TEMPLATES, name)
    assert list(template) == list(shipped)
    for section, text in template.items():
        old, new = shipped[section].split("\n"), text.split("\n")
        assert len(new) == len(old), section                    # no line added or lost
        assert [b for a, b in zip(old, new) if a != b] == REWORDED.get((name, section), []), section


def test_the_templates_use_all_three_markers_only_in_sections_sent_as_is():
    used = set()
    for name in subject.NAMES:
        expected = LOADERS[name][1]
        for section, text in sections(TEMPLATES, name).items():
            found = set(re.findall(r"\{\{(.*?)\}\}", text))
            assert not found or expected[section] is None, f"{name}: {section} is a string.Template section"
            assert "{{" not in re.sub(r"\{\{\w+\}\}", "", text), section
            used |= found
    assert used == set(subject.MARKERS.values()) == {"collection", "asker", "details"}


@pytest.mark.parametrize("values", [subject.SHIPPED, HOSPITAL], ids=["shipped", "another"])
def test_the_filled_files_pass_the_stages_loaders(tmp_path, values):
    files = write(tmp_path, subject.prompt_files(values))
    for name, (load, expected) in LOADERS.items():
        loaded = load(getattr(files, name))
        assert set(loaded) == set(expected) and not any("{{" in text for text in loaded.values())
    critic = filtering.load_critic_prompt(files.qa_critic)
    assert values["subject_collection"] in critic["system_question"]
    assert values["subject_asker"] in critic["system_question"]
    assert values["subject_details"] in generation.load_prompt(files.qa_generation)["system"]
    assert values["subject_details"] in answering.load_prompt(files.rag_answer)["system"]


def test_filled_with_another_subject_no_agricultural_word_is_left():
    words = re.compile(r"(?i:agricultur|farm|\bcrops?\b|\brice\b|maize|nitrogen|\byields?\b|genebank|hybrid|drought|"
                       r"harvest|fertili|\bbeans?\b|\bseeds?\b|paddy|zambia|malawi|chipata|katete|senegal|benin|"
                       r"inland valley|t/ha)|\bFAO\b|PEJERIZ")
    for name, text in subject.prompt_files(HOSPITAL).items():
        assert words.findall(text) == [], name
        assert words.search((SHIPPED / f"{name}.md").read_text(encoding="utf-8"))       # the pattern finds them


def test_the_examples_quotes_stand_in_its_passage():
    system = sections(TEMPLATES, "qa_generation")["system"]
    example = system.split("Example input", 1)[1]
    passage = example.split('"""\n')[1]
    output = json.loads(example.split("Example output:\n", 1)[1])
    assert set(output) == {"question", "answer", "evidence_quotes", "question_type"}
    assert len(output["evidence_quotes"]) == 2
    for quote in output["evidence_quotes"]:
        assert quote in passage, quote


# --------------------------------------------------------------------------------------
# Cleaning, filling, the header
# --------------------------------------------------------------------------------------

@pytest.mark.parametrize("typed, cleaned", [
    ("  contracts \n\t of a   hospital  ", "contracts of a hospital"),
    ("a hospital.", "a hospital"), ("a, b; c ;, .", "a, b; c"), ("e.g. this", "e.g. this"),
    ("x\r\ny\u2028z", "x y z"), (" . ,; ", ""), ("", ""), (None, ""), ("why?", "why?"),
])
def test_clean(typed, cleaned):
    assert subject.clean(typed) == cleaned


@pytest.mark.parametrize("value", ["{{asker}} and {{nothing}}", "$x, $$ and ${question}", "## user", '"quoted" \'it\'',
                                   r"\1 \g<0>"])
def test_a_value_stays_as_it_is(tmp_path, value):
    values = {"subject_collection": value, "subject_asker": "a reader", "subject_details": value}
    texts = subject.prompt_files(values)
    files = write(tmp_path, texts)
    assert f"a large collection of {value} (many documents" in answering.load_prompt(files.rag_answer)["system"]
    assert f"such as {value})" in answering.load_prompt(files.rag_answer)["system"]
    assert f"distinguishing detail: {value}." in generation.load_prompt(files.qa_generation)["system"]
    assert filtering.load_critic_prompt(files.qa_critic)
    assert subject.read(files) == subject.Found(values)


def test_a_saved_file_is_the_header_and_the_template_from_its_first_section_on():
    text = subject.prompt_files(HOSPITAL)["qa_generation"]
    header = ("# Q-A generation prompt\n\n"
              "Made by the UI's Setup screen from prompts/templates/qa_generation.md. Everything above the first "
              "section line is notes and is never sent. The reasons for the rules are in prompts/qa_generation.md.\n\n"
              "The subject it was filled with:\n"
              "- collection: contracts and policies of a hospital\n"
              "- asker: a hospital administrator\n"
              "- details: a department, a supplier, a contract, a year\n\n"
              "## system\n")
    assert text.startswith(header)
    template = (TEMPLATES / "qa_generation.md").read_text(encoding="utf-8")
    filled = template[template.index("\n## system\n") + 1:]
    for field, marker in subject.MARKERS.items():
        filled = filled.replace("{{%s}}" % marker, HOSPITAL[field])
    assert text == header[:-len("## system\n")] + filled
    assert [t.split("\n")[0] for t in subject.prompt_files(HOSPITAL).values()] == [
        "# Q-A generation prompt", "# Q-A critic prompt", "# RAG answer prompt"]


def test_the_same_subject_gives_the_same_bytes():
    assert subject.prompt_files(HOSPITAL) == subject.prompt_files(dict(HOSPITAL))
    other = subject.prompt_files({**HOSPITAL, "subject_asker": "a nurse"})
    assert other["qa_generation"] != subject.prompt_files(HOSPITAL)["qa_generation"]


def templates_in(tmp_path, monkeypatch):
    """Copies of the templates, which a test may break."""
    folder = tmp_path / "templates"
    folder.mkdir()
    for name in subject.NAMES:
        (folder / f"{name}.md").write_bytes((TEMPLATES / f"{name}.md").read_bytes())
    monkeypatch.setattr(subject, "TEMPLATES_DIR", folder)
    return folder


@pytest.mark.parametrize("break_it, message", [
    (lambda path: path.write_text("# t\n\n## system\n{{subject}}\n", encoding="utf-8"),
     r"qa_critic\.md has an unknown marker, \{\{subject\}\}"),
    (lambda path: path.write_text("# t\n\n## system\n{{ asker }}\n", encoding="utf-8"), "unknown marker"),
    (lambda path: path.unlink(), r"qa_critic\.md can't be read \(FileNotFoundError\)"),
    (lambda path: path.write_bytes(b"\xff\xfe"), r"qa_critic\.md can't be read \(UnicodeDecodeError\)"),
    (lambda path: path.write_text("# only a note\n", encoding="utf-8"), r"qa_critic\.md has no `## <name>` section"),
])
def test_a_broken_template_is_an_error_that_names_it(tmp_path, monkeypatch, break_it, message):
    break_it(templates_in(tmp_path, monkeypatch) / "qa_critic.md")
    with pytest.raises(subject.SubjectError, match=message):
        subject.prompt_files(HOSPITAL)


# --------------------------------------------------------------------------------------
# Reading the subject back
# --------------------------------------------------------------------------------------

def shipped_in(tmp_path) -> SimpleNamespace:
    return write(tmp_path, {n: (SHIPPED / f"{n}.md").read_text(encoding="utf-8") for n in subject.NAMES})


def test_the_shipped_files_and_copies_of_them_have_the_shipped_subject(tmp_path):
    expected = subject.Found({"subject_collection": "agricultural research papers and reports",
                              "subject_asker": "a researcher or practitioner in agriculture",
                              "subject_details": "a crop or variety, a place, an organisation or programme, a method, "
                                                 "a year or period"})
    assert subject.read(at(SHIPPED)) == expected
    assert subject.read(shipped_in(tmp_path)) == expected


def test_filled_files_give_their_fields_back(tmp_path):
    assert subject.read(write(tmp_path, subject.prompt_files(HOSPITAL))) == subject.Found(HOSPITAL)


@pytest.mark.parametrize("change", [
    lambda text: text.replace("Rules:", "My rules:") if "Rules:" in text else text + "\n",
    lambda text: text.replace("- asker: a hospital administrator\n", "- asker: a hospital administrator.\n"),
], ids=["a section", "the header's full stop"])
def test_files_edited_since_they_were_made_are_told_apart(tmp_path, change):
    files = write(tmp_path, {name: change(text) for name, text in subject.prompt_files(HOSPITAL).items()})
    assert subject.read(files) == subject.Found(HOSPITAL, edited=True)


def test_one_edited_file_of_the_three_is_enough(tmp_path):
    files = write(tmp_path, subject.prompt_files(HOSPITAL))
    files.rag_answer.write_bytes(files.rag_answer.read_bytes() + b"\nAnd be brief.\n")
    assert subject.read(files) == subject.Found(HOSPITAL, edited=True)


def mixed(tmp_path, files):
    files.qa_critic.write_bytes((SHIPPED / "qa_critic.md").read_bytes())


def another_value(tmp_path, files):
    files.rag_answer.write_text(subject.prompt_files({**HOSPITAL, "subject_asker": "a nurse"})["rag_answer"],
                                encoding="utf-8")


def rewrite_header(old, new):
    def change(tmp_path, files):
        for name in subject.NAMES:
            path = getattr(files, name)
            text = path.read_text(encoding="utf-8")
            assert old in text
            path.write_text(text.replace(old, new), encoding="utf-8")
    return change


@pytest.mark.parametrize("change", [
    mixed, another_value,
    lambda tmp_path, files: files.qa_critic.write_text("# mine\n\n## system_passage\nx\n", encoding="utf-8"),
    rewrite_header("The subject it was filled with:\n", "Subject:\n"),
    rewrite_header("- asker: a hospital administrator\n", "- asker: .\n"),
    rewrite_header("- asker: a hospital administrator\n", f"- asker: {'x' * 301}\n"),
    # below the first section line it is a prompt's text, not the header
    rewrite_header("The subject it was filled with:\n", "## system\nThe subject it was filled with:\n"),
], ids=["mixed", "two subjects", "hand-written", "no heading", "empty value", "too long", "not in the header"])
def test_anything_else_has_no_known_subject(tmp_path, change):
    files = write(tmp_path, subject.prompt_files(HOSPITAL))
    change(tmp_path, files)
    assert subject.read(files) == subject.Found()


def test_an_edited_shipped_prompt_has_no_known_subject(tmp_path):
    files = shipped_in(tmp_path)
    files.rag_answer.write_bytes(files.rag_answer.read_bytes() + b"\n")
    assert subject.read(files) == subject.Found()


@pytest.mark.parametrize("break_it, why", [
    (lambda path: path.write_bytes(b"\xff\xfe"), "UnicodeDecodeError"),
    (lambda path: (path.unlink(), path.mkdir()), "IsADirectoryError"),
])
def test_a_prompt_file_that_cant_be_read_is_named(tmp_path, break_it, why):
    files = write(tmp_path, subject.prompt_files(HOSPITAL))
    break_it(files.qa_critic)
    found = subject.read(files)
    assert found.values is None and found.unreadable == f"{files.qa_critic} can't be read ({why})"


def test_without_usable_templates_the_fields_are_still_read(tmp_path, monkeypatch):
    files = write(tmp_path / "made", subject.prompt_files(HOSPITAL))
    (templates_in(tmp_path, monkeypatch) / "qa_critic.md").unlink()
    assert subject.read(files) == subject.Found(HOSPITAL)


# --------------------------------------------------------------------------------------
# The query prompt
# --------------------------------------------------------------------------------------

def test_the_query_prompt_has_qwens_format(cfg):
    made = subject.query_prompt("contracts of a hospital")
    assert made == ("Instruct: Given a question about contracts of a hospital, retrieve the passages that contain the "
                    "evidence answering the question\nQuery:")
    assert subject.takes_instruction(made)
    assert subject.takes_instruction(cfg.embedding.models["qwen3_06b"].query_prompt)
    assert not subject.takes_instruction(cfg.embedding.models["bge_m3"].query_prompt)


@pytest.mark.parametrize("prompt", ["", "query: ", "Instruct: x\nQuery: ", "Instruct: x", "Find it.\nQuery:",
                                    "instruct: x\nQuery:"])
def test_other_query_prompts_take_no_instruction(prompt):
    assert not subject.takes_instruction(prompt)


# --------------------------------------------------------------------------------------
# A collection the critic's minimum score wasn't tried on
# --------------------------------------------------------------------------------------

def test_only_another_collection_than_the_shipped_one_is_untried(tmp_path):
    assert subject.untried_collection(at(SHIPPED)) is None
    others = {**subject.SHIPPED, "subject_asker": "a nurse", "subject_details": "a ward"}
    assert subject.untried_collection(write(tmp_path / "shipped", subject.prompt_files(others))) is None
    found = subject.untried_collection(write(tmp_path / "other", subject.prompt_files(HOSPITAL)))
    assert found.values == HOSPITAL
    own = write(tmp_path / "own", {name: "## system\nMy own.\n" for name in subject.NAMES})
    assert subject.untried_collection(own) == subject.Found()
    (tmp_path / "own" / "qa_critic.md").unlink()
    assert "qa_critic.md can't be read (FileNotFoundError)" in subject.untried_collection(own).unreadable
