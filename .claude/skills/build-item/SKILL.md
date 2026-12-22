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

- Read the plan: the item, the section "What the pipeline lacks today" and "How to check it".
- Read only the code the decisions need. Search first, to find where the item lands. Read in full only the files where the design is decided, usually one or two; elsewhere, read only the functions that change. Leave the tests, `docs/testing.md` and the docs to update to the coder: name them in the brief, and it reads them itself.
- Run `git status --short`. If there are uncommitted changes to tracked files, ask the user what to do with them: the review must see this item's changes only.
- Check that the items this one depends on are done.
- Decide what the plan leaves open. Ask the user only about what they would notice or what is hard to change later; decide the rest, and say so in the summary.
- If the item is too big for one brief, split it and take one part at a time through steps 2 to 6. Start the next part only once the user has committed the last one: the review covers everything uncommitted, so it would see both.
- If this chat isn't in Manual mode, say so before starting an agent. In any other mode the agents' own permission modes are ignored, and in plan mode the coder can't edit.

## 2. Start the coder

Start one `coder`, in this working folder. Its brief must stand alone, because it doesn't see this chat:

- **Goal:** the plan item, quoted, and why it's needed.
- **Files** to change, and existing functions to reuse, with paths.
- **Decisions** already made.
- **Tests** that must exist, including the refusals and failures.
- **Streamlit,** when the item touches `src/chunkeval/ui/`: read `.claude/skills/developing-with-streamlit/SKILL.md` yourself, then tell the coder to read it too, and name the guides in its `references/` that fit the item. Agents can't load a skill, but they can read its files. This project's rules at its top win over the guides.
- **Out of scope:** what it might be tempted to do and shouldn't.

When it reports, don't rely on the report. Run the offline tests yourself, look at `git diff --stat` and only the parts of the diff where the brief's decisions land (the reviewer reads all of it), and check that the finished study is untouched:

```bash
B=~/ragas-backup-2026-12-10 C=data/llm_cache
grep -vE '  (data/(smoke|llm_cache)|runs/smoke)/' $B/SHA256SUMS | sha256sum -c --quiet \
  && cmp -n $(stat -c %s $B/$C/answer_cache.jsonl) $B/$C/answer_cache.jsonl $C/answer_cache.jsonl \
  && cmp -n $(stat -c %s $B/$C/ragas_cache.jsonl) $B/$C/ragas_cache.jsonl $C/ragas_cache.jsonl \
  && echo unchanged
```

The two `cmp` lines check the saved answers and the paid judge calls. Their files may have grown, since smoke runs add to them, but what was there must be the same.

If it doesn't end with `unchanged`, stop and tell the user. Restore nothing without their OK. If the tests fail, send the output back to the coder before any review. If `tests/test_finished_study.py` fails, the code must change, never the values in that test.

## 3. Start the reviewer

Start a new `reviewer` with the plan item, the decisions from step 2 and the list of changed files. For a screen, also name `.claude/skills/developing-with-streamlit/SKILL.md`, whose project rules are part of what to check. Leave out the coder's explanations and your own opinion, so its view is independent.

## 4. Settle the findings

- Check each finding against the code. Reviewers are sometimes wrong, so never pass one on unchecked.
- Send the real ones to the same coder with SendMessage, so it keeps its context. Say what goes wrong, not how to fix it, unless the fix matters.
- Run the checks of step 2 again, then have a new reviewer check the fixes only: give it the findings you sent and the files the fixes touched, not the whole item again.
- After two rounds, stop, show the user what is still open and ask whether to start another coder-reviewer round. After each later round, ask again.

## 5. Look at it

If the item has a screen, run it on a made-up config with temp folders and look at it in the browser: light and dark, 1280 and 900 px wide. Tests don't show that a page looks wrong. For what the page says rather than how it looks, the agent API in the Streamlit skill's `references/testing.md` is quicker.

## 6. Report and stop

Tell the user:

- what now works, and how to try it;
- what the reviewer found: fixed, or rejected and why. Say clearly whether it found **a real problem that the tests had missed**, because that decides whether the agents are worth keeping;
- the test result;
- the decisions you made for them.

Then stop. Commit only once they say so, adding the files by name. Never start the next item yourself.

## Several coders

Use one at a time by default. Two are fine only when their items share no file, for example the Run and Results screens once the app's shell exists.

1. **Start:** once everything so far is committed, start each with `isolation: "worktree"`. A worktree starts from the last commit, without `data/`, `runs/`, `.env` or `.venv`, so its first test run is slow.
2. **Bring one coder's work here.** Coders don't commit, so there is no branch to merge: use a patch. `$W` is the coder's worktree, `$P` a file in the scratchpad:

   ```bash
   git -C $W add -N <its new files, by name>    # so that the diff includes them
   git -C $W diff --binary HEAD > $P && git apply $P
   ```
3. **Check it here,** from the checks of step 2 to step 6. If the coder fixes something after the review, take the old patch out with `git apply -R $P`, then make and apply a new one.
4. **Once the user has committed it,** bring the next coder's work here.
