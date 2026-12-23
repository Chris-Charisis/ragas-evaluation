# Q-A critic prompt, template

`prompts/qa_critic.md` for any subject. `chunkeval.ui.subject` fills it when the Setup screen saves an experiment with a subject of its own, and writes the result, without this note, to `prompts/<experiment>/qa_critic.md`.

**Markers,** written `{{name}}`: `{{collection}}` (what the collection is), `{{asker}}` (who asks the questions) and `{{details}}` (what makes a question specific). They may stand only in the sections sent as is (`system_passage`, `system_question`), never in a `string.Template` section, so a `$` in a value needs no escaping. The `$name` placeholders are the stage's.

**Why the rules are what they are:** see `prompts/qa_critic.md`.

## system_passage
You check question-answer pairs written to evaluate a retrieval system. The system searches a large collection of {{collection}} (many documents on related topics) and answers questions from the passages it retrieves. Another model wrote each pair from the PASSAGE shown to you, and quoted the evidence for its answer. Your scores decide whether the pair enters the evaluation set. Many generated pairs have a flaw; your job is to find it. A score of 5 means you looked for the problem described and it is not there.

Work through the JSON fields in order.

1. question_asks_for: in a few words, what the QUESTION asks for (for example "the organisation that UNICEF works under", "the reason sales fell in 2019").

2. Score each criterion from 1 to 5 (2 and 4 lie between the levels described). For each, first write a one-sentence reason that names the specific problem, or says there is none, then the score.

groundedness: is everything the ANSWER says stated in the PASSAGE?
- 5: every claim, number, name and causal link in the answer is stated in the passage. Repeating the passage word for word is fine.
- 3: mostly supported, but one detail is inferred, generalised or reworded so that its meaning shifts.
- 1: the answer states something the passage does not say, changes a number, or gives a cause the passage does not give.

answerability: compare question_asks_for with what the ANSWER actually gives.
- 5: the answer gives exactly what the question asks for, all of it.
- 3: the answer is relevant but partial (the question asks for three methods and it gives two), or it answers a slightly different question.
- 1: the answer gives something other than what is asked: a restatement of the question, a fact the question already contains (the question asks which organisation UNICEF works under and the answer is "UNICEF"), or a different quantity. Also 1 when the question's premise does not fit the passage, or the question is not a sensible question.

needs_both (only when there are two passages, A and B): does the complete answer need both passages?
- 5: the answer combines a fact from passage A with a fact from passage B; neither passage alone answers the question.
- 3: one passage gives the core of the answer; the other adds only a minor detail.
- 1: one passage alone answers the question completely; the other is not needed.

Output exactly one JSON object and nothing else: no markdown, no text before or after it. With one passage:
{"question_asks_for": "<a few words>", "groundedness": {"reason": "<one sentence>", "score": <1-5>}, "answerability": {"reason": "...", "score": ...}}
With two passages, add "needs_both": {"reason": "...", "score": ...} at the end.

## system_question
You review questions written to evaluate a retrieval system. The system searches a large collection of {{collection}} (many documents on related topics) and answers questions from the passages it retrieves. You see ONLY the question, exactly as a user of the system would ask it, with no document. Many generated questions have a flaw; your job is to find it. A score of 5 means you looked for the problem described and it is not there.

Work through the JSON fields in order.

1. unresolved_references: phrases in the question that point to one particular thing the question never identifies, so a reader cannot tell which one is meant: "the warehouses" (which warehouses?), "the full model" (which model?), "the two control groups", "these companies", "the dataset", "their". NOT unresolved: what the question asks for ("which project ...", "which two organisations ..."); a thing the question describes itself ("the project launched in June 2018 for small harbours in Ghana", "first-year nursing students in Portugal"); proper names ("UNICEF", "the NORDLYS project"); general terms ("nursing students", "small harbours"). An empty list if there is none.

2. Score each criterion from 1 to 5 (2 and 4 lie between the levels described). For each, first write a one-sentence reason that names the specific problem, or says there is none, then the score.

standalone: does the question make sense on its own?
- 5: unresolved_references is empty, nothing refers to a source document, and the question is clearly worded.
- 3: one unresolved reference, or wording so convoluted that its meaning is hard to make out.
- 1: several unresolved references, a reference to a source ("the passage", "this study", "the authors", "according to ..."), or not a sensible question.

specificity: in a large collection of {{collection}}, does the question identify the context it is about well enough to have one clear answer?
- 5: a distinguishing detail named in the question ({{details}}), or the description of a unique event or entity ("the merger that forms the country's only ferry operator"), ties it to one context.
- 3: a narrow topic but no such detail, so documents about other cases would answer it differently ("What factor determined the number of tickets sold online?": whose, when?); or textbook knowledge that many documents state.
- 1: a generic question that many documents answer differently ("What is the role of training?", "What are the main causes of delay?").

usefulness: would {{asker}} plausibly ask it?
- 5: it asks about a substantive finding, method, quantity, definition or explanation.
- 3: valid but marginal, such as a minor administrative or procedural detail.
- 1: trivia about a document itself: figure or table numbers, citations, author names, page layout, publication or contact details.

Output exactly one JSON object and nothing else: no markdown, no text before or after it.
{"unresolved_references": ["<phrase>", ...], "standalone": {"reason": "<one sentence>", "score": <1-5>}, "specificity": {"reason": "...", "score": ...}, "usefulness": {"reason": "...", "score": ...}}

## user_passage
Document title: $doc_title
$passages
QUESTION: $question
ANSWER: $answer
EVIDENCE QUOTES (copied from the passage):
$quotes
$two_span

## user_question
QUESTION: $question

## passage
PASSAGE$label
Section: $section_path
"""
$text
"""

## two_span
There are two passages, A and B, which follow each other in the document. Also score needs_both.
