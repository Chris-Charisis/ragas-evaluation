---
name: developing-with-streamlit
description: Streamlit guides adapted to this project's local UI (`src/chunkeval/ui/`, started with `chunkeval ui`). Use before adding, changing, testing or debugging a screen, or anything else that calls `st.*`. Covers forms, session state, tables and editable tables, layout, reruns and caching, Markdown escaping, accessible names, AppTest, and driving the running page without a browser.
license: Apache-2.0
metadata:
  based-on: Streamlit 1.68.0's bundled skill of the same name
---

# Streamlit in chunkeval

An adapted copy of the skill that ships with Streamlit 1.68, kept in the repo so that every computer has the same one. The rules below are this project's and win over the guides in `references/`. `CLAUDE.md`, [docs/ui.md](../../../docs/ui.md) (what each screen does), [docs/ui-internals.md](../../../docs/ui-internals.md) (the rules behind it) and [docs/development.md](../../../docs/development.md) win over both.

## This project's rules

**Structure**
- **Logic and drawing are separate modules.** `ui/<screen>.py` or `runner.py` reads, decides and writes, and never imports Streamlit. `ui/<screen>_page.py` or `run_page.py` only draws. Test the first with plain pytest and the second with `AppTest`.
- **A page is a function**, `page()`, that calls `render(svc)`, and `app.py` registers it with `st.Page`. No `pages/` or `app_pages/` folder, no page as a loose script.
- **Everything outside the page goes through `runner.Services`** (configs folder, launcher, status), so a test can replace it.
- **No heavy imports at the top of a UI module:** `app.py` loads every page at the start. `chunkeval.analysis`, pandas and Altair are imported inside the functions that need them; the UI process never imports torch or ragas.
- **The experiment comes from `selector.select`.** Don't add a second selector.

**Behaviour**
- **A screen starts nothing by itself.** Stages start only through `runner.launch`, and the paid `eval` only on the button that shows its price.
- **`full_data-v1.0` is read-only** (`runner.READ_ONLY_RUNS`): no button that starts or changes anything of it, and no text that sends the user to one. One exception, decided by the user on 2026-12-23: hand labelling on the Questions screen writes `qa_labels.csv` into its run folder (`ui/labelling.py`), and nothing else.
- **A problem costs its own section one line that names the file,** never the page, and never a false statement about another file.
- **Text the project didn't write is escaped** before anything that reads Markdown: [markdown.md](references/markdown.md#escaping-special-characters).

**Look**
- **Charts are Altair.** The general advice to prefer `st.echarts_chart` doesn't apply here. Reuse the colours of `results.setup_colours` and `results.outcome_colours`, which have a light and a dark set.
- **No theme file, no CSS, no custom HTML, no custom or third-party components.** The app follows Streamlit's light and dark themes.
- **Every cell must be readable in full at 1280 px.** `st.dataframe` cuts long cells off; use `st.table` for a small table that is only read.
- **Methods are called fixed-size, sentence and section,** never by their config keys (`character`, `recursive`).
- `width="stretch"` or `width="content"`; `use_container_width` is deprecated.
- Real labels on inputs, and `alt=` on charts, images and tables that says what they show: [accessibility.md](references/accessibility.md).

## Which guide to read

Read the matching guide in full before writing the code.

| Task | Guide |
|---|---|
| Forms, saving on submit, what reruns when, validation in the browser, slow sections, caching | [performance.md](references/performance.md) |
| Keeping a value across reruns and screens, callbacks, widget keys, the URL | [session-state.md](references/session-state.md) |
| Which widget for a choice, letting the user add an option, toggle or checkbox | [selection-widgets.md](references/selection-widgets.md) |
| Tables: columns, a button per row, selecting rows, editing cells | [data-display.md](references/data-display.md) |
| Columns, rows of controls, expanders, dialogs, placeholders, aligning | [layouts.md](references/layouts.md) |
| Coloured or highlighted text, badges, icons, escaping | [markdown.md](references/markdown.md) |
| Names for screen readers, colour not alone, the check before you say done | [accessibility.md](references/accessibility.md) |
| `AppTest`, and driving the running page over HTTP | [testing.md](references/testing.md) |

For the plan's next screens: **Setup** (forms) needs performance, session-state, selection-widgets and layouts; **Questions** (browsing, highlighted evidence, hand labelling) needs data-display, markdown and session-state; both need accessibility and testing.

**Anything else:** `.venv/bin/streamlit docs st.<command>` prints the signature and docstring of the installed version. Trust it over a guide and over memory.

## Check a change

1. **Tests:** the offline tests in `CLAUDE.md`.
2. **The running page without a browser:** the agent API in [testing.md](references/testing.md#check-a-running-app-with-the-agent-api), on a made-up config with temp folders. Read its rule on `trigger` first: some buttons start a stage or cost money.
3. **A browser, for anything visual:** light and dark theme, 1280 px and 900 px wide. Text can be cut off or overlap while every test passes. Wait until no `[data-testid=stSkeleton]` and no `[data-stale=true]` is left before a screenshot.

## Keeping this copy

- Streamlit's own version is in `.venv/lib/python3.12/site-packages/streamlit/.agents/skills/developing-with-streamlit/`, with 22 more guides and its app templates. After a Streamlit upgrade, compare the guides here with it.
- Streamlit may offer to install its skills from the page. Decline it: this copy replaces them. It can't overwrite this folder, but it adds a link under `.agents/`, which git ignores here.
