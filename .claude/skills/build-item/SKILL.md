---
name: build-item
description: Builds one item of docs/ui-addition-plan.md with a coder agent and a reviewer agent, supervised from this chat.
argument-hint: "[plan item, for example 1.1]"
disable-model-invocation: true
---

# Build one plan item

Item to build: **$ARGUMENTS**

You are the supervisor. The user started this skill, which is their request to use the `coder` and `reviewer` agents. "1.2" means Phase 1, item 2 of `docs/ui-addition-plan.md`. If no item is given, or it's unclear which one is meant, ask.

You plan, check and decide. The coder writes the code.

## 1. Prepare

- Read the plan: the item, the section "What the pipeline lacks today" and "How to check it". Read the code the item touches.
- Run `git status --short`. If there are uncommitted changes to tracked files, ask the user what to do with them: the review must see this item's changes only.
- Check that the items this one depends on are done.
- Decide what the plan leaves open. Ask the user only about what they would notice or what is hard to change later; decide the rest, and say so in the summary.
- If the item is too big for one brief, split it and go through steps 2 to 5 for each part.

Before item 1.2, make the shared test fixtures (`cfg` in `tests/conftest.py`, `config_file` in `tests/test_cli.py`) redirect `data_dir` too. Otherwise its tests would check, and write to, the real `data/`.

## 2. Start the coder

Start one `coder`, in this working folder. Its brief must stand alone, because it doesn't see this chat:

- **Goal:** the plan item, quoted, and why it's needed.
- **Files** to change, and existing functions to reuse, with paths.
- **Decisions** already made.
- **Tests** that must exist, including the refusals and failures.
- **Out of scope:** what it might be tempted to do and shouldn't.

When it reports, don't rely on the report. Run the offline tests yourself, look at `git diff`, and check that the finished study is untouched:

```bash
grep -vE '  (data/(smoke|llm_cache)|runs/smoke)/' ~/ragas-backup-2026-12-10/SHA256SUMS | sha256sum -c --quiet && echo unchanged
```

If that shows a changed or missing file, stop and tell the user. Restore nothing without their OK. If the tests fail, send the output back to the coder before any review.

## 3. Start the reviewer

Start a new `reviewer` with the plan item, the decisions from step 2 and the list of changed files. Leave out the coder's explanations and your own opinion, so its view is independent.

## 4. Settle the findings

- Check each finding against the code. Reviewers are sometimes wrong, so never pass one on unchecked.
- Send the real ones to the same coder with SendMessage, so it keeps its context. Say what goes wrong, not how to fix it, unless the fix matters.
- Run the checks of step 2 again, then have a new reviewer look at the fixes.
- After two rounds, stop and show the user what is still open.

## 5. Look at it

If the item has a screen, run it and look at it in the browser. Tests don't show that a page looks wrong.

## 6. Report and stop

Tell the user:

- what now works, and how to try it;
- what the reviewer found: fixed, or rejected and why. Say clearly whether it found **a real problem that the tests had missed**, because that decides whether the agents are worth keeping;
- the test result;
- the decisions you made for them.

Then stop. Commit only once they say so, adding the files by name. Never start the next item yourself.

## Several coders

Use one at a time by default. Two are fine only when their items share no file, for example the Run and Results screens once the app's shell exists. Then start each with `isolation: "worktree"`, after everything so far is committed, and bring their work in one at a time, running the tests after each. A worktree has no `data/`, `runs/` or `.env`.
