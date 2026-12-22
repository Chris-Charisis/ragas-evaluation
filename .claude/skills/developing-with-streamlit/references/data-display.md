<!-- From Streamlit 1.68.0's `developing-with-streamlit` skill (Apache-2.0, see ../LICENSE). Changed for chunkeval: sections this project doesn't need are removed and some text is adapted. ../SKILL.md comes first where they differ. -->

# Streamlit data display

Present tabular data clearly. For charts, see `_difference_chart` and `_funnel_chart` in `src/chunkeval/ui/results_page.py` (Altair).

## Accessible names (`alt`)

Pass keyword-only `alt=` on tables and grids so assistive technologies can name them. Write a short, plain-text accessible name (about one sentence) that states the table's purpose; Markdown syntax is announced literally. Do not paste cell values into `alt`. Broader author/agent accessibility defaults are in [accessibility.md](accessibility.md).

```python
st.dataframe(df, alt="Top 20 customers by revenue")
st.table(summary, alt="Quarterly KPI summary")
```

A whitespace-only `alt` is ignored (same as not passing `alt`) and logged on every command.

## Deprecated: `use_container_width`

**Do not use `use_container_width`.** It is deprecated. Dataframes and most charts stretch to fill their container by default. Use the `width` parameter instead: `width="stretch"` (equivalent to `use_container_width=True`) or `width="content"` (equivalent to `use_container_width=False`). Remove `use_container_width` when you see it, and never add it to new code.

```python
# BAD: deprecated parameter
st.dataframe(df, use_container_width=True)
st.altair_chart(chart, use_container_width=True, alt="Revenue trend")

# GOOD: just omit it — stretch is the default
st.dataframe(df)
st.altair_chart(chart, alt="Revenue trend")

# GOOD: explicitly set width when you need content-sized (non-stretching)
st.dataframe(df, width="content")
```

## Dataframe column configuration

Use `column_config` where it adds value—formatting currencies, showing progress bars, displaying links or images. Don't add config just for labels or tooltips that don't meaningfully improve readability. Works with both `st.dataframe` and `st.data_editor`.

Before configuring a column, proactively inspect the relevant column type's current docstring with `streamlit docs <command>` (for example, `streamlit docs st.column_config.NumberColumn`) to confirm its parameters, supported formats, and behavior.

```python
st.dataframe(
    df,
    column_config={
        "revenue": st.column_config.NumberColumn("Revenue", format="$%.2f"),
        "completion": st.column_config.ProgressColumn(
            "Progress", min_value=0, max_value=100
        ),
        "url": st.column_config.LinkColumn("Website"),
        "logo": st.column_config.ImageColumn("Logo"),
        "created_at": st.column_config.DatetimeColumn("Created", format="MMM DD, YYYY"),
        "internal_id": None,  # Hide non-essential columns
    },
    hide_index=True,
)
```

**Note on hiding columns:** Setting a column to `None` hides it from the UI, but the data is still sent to the frontend. For truly sensitive data, pre-filter the DataFrame before displaying.

**Dataframe best practices:**

- **Hide useless index:** `hide_index=True`
- **Or make index meaningful:** `df = df.set_index("customer_name")` before displaying
- **Hide internal/technical columns:** Set column to `None` in config (but pre-filter for sensitive data)
- **Use visual column types where they help:** sparklines for trends, progress bars for completion, images for logos

**Column types:**

- `AreaChartColumn` → Area sparklines
- `AudioColumn` → Audio playback
- `BarChartColumn` → Bar sparklines
- `ButtonColumn` → Clickable buttons that trigger callbacks
- `CheckboxColumn` → Boolean as checkbox
- `DateColumn` → Date only (no time)
- `DatetimeColumn` → Dates with formatting
- `ImageColumn` → Images
- `JsonColumn` → Display JSON objects
- `LineChartColumn` → Sparkline charts
- `LinkColumn` → Clickable links
- `ListColumn` → Display lists/arrays
- `MarkdownColumn` → Raw Markdown text with a rendered detail overlay
- `MultiselectColumn` → Multi-value selection or colored badges in read-only dataframes
- `NumberColumn` → Numbers and timedelta/duration values with formatting
- `ProgressColumn` → Progress bars
- `SelectboxColumn` → Editable dropdown
- `TextColumn` → Text with formatting
- `TimeColumn` → Clock time of day without a date (not elapsed duration)
- `VideoColumn` → Video playback

## Markdown in dataframe cells

Unlike `st.table`, `st.dataframe` and `st.data_editor` cannot render Markdown directly inside cells. Use `st.table` when a small, static table needs visible Markdown formatting in its cells, index labels, or headers.

`MarkdownColumn` does not change the inline cell rendering: the cell still shows the raw Markdown source string. When a user clicks the cell, a detail overlay opens and renders the Markdown. Use `MarkdownColumn` only when showing the raw source in the table and the rendered content on demand is acceptable.

## Row actions with ButtonColumn

Use `ButtonColumn` for clickable, per-row actions in `st.dataframe` or `st.data_editor`. The cell value is the button label (supports `:material/...:` icons). A cell holding a **list** renders a dropdown menu of multiple actions.

Prefer `ButtonColumn` over `st.dataframe` row or cell selections when a click should trigger a one-off action for a specific row, such as opening a `st.dialog` with its details or running an operation. Button clicks are transient and reset after the click-triggered rerun. Selections are ongoing state and persist across reruns until they change or are cleared. If the script opens a dialog whenever a selection is set, the dialog opens again on every later rerun while the item stays selected. Reserve selections for results that should last as long as the item stays selected, such as a details panel for the selected row on the same page.

Give every row the same label, or the same set of labels, naming the action (for example, `:material/visibility: View`), not the row's item such as its name. The other columns already identify the row.

```python
df = pd.DataFrame(
    {
        "name": ["Alice", "Bob"],
        "actions": [
            [":material/edit: Edit", ":material/delete: Delete"],
            [":material/edit: Edit", ":material/delete: Delete"],
        ],
    }
)

def handle_action():
    click = st.session_state.row_action  # dict-like: click.row, click.label
    st.toast(f"{click.label} on row {click.row}")

st.dataframe(
    df,
    column_config={
        "actions": st.column_config.ButtonColumn(
            "Actions", on_click=handle_action, key="row_action"
        ),
    },
)
```

**Key points:**

- **`key` is required** to enable clicks/callbacks. Click info lives in `st.session_state[key]` as a dict-like object with `row` and `label` attributes (also supports key access) — only during the click rerun, then resets to `None`.
- Import `ButtonColumnClickState` from `streamlit.typing` when annotating this click value.
- Use `on_click` (with optional `args`/`kwargs`) for the action; read the clicked row/label inside the callback.
- To open a dialog, call the dialog function after `st.dataframe` when `st.session_state[key]` is not `None`, and pass the clicked row into it. The click value exists only on this rerun, so the dialog body cannot read it later.
- Always **read-only** — even in `st.data_editor`, the cell values can't be edited, but clicks still fire.
- Style with `type="primary" | "secondary" | "tertiary"` and `alignment`.

## Choosing the right data widget

| Widget           | Use When                                                                      |
| ---------------- | ----------------------------------------------------------------------------- |
| `st.dataframe`   | Large datasets, interactive exploration, sorting, search, row selection       |
| `st.data_editor` | Users need to modify data (edit cells, add/delete rows)                       |
| `st.table`       | Small static tables and key-value lists; Markdown and extended Pandas Styler support |

Use `st.dataframe` with `on_select` for row selection — do **not** use `st.data_editor` with a checkbox column for selection-only use cases.

Search highlights matching cells and does not hide other rows. Search is unavailable when rows load lazily (automatic above 150,000 in-memory rows, or 10,000 for an unevaluated source such as a Polars `LazyFrame`). Pass `lazy=False` only when the full table still fits in the browser. When hiding non-matching rows is enough, filter the data in Python with separate widgets.

## Pandas Styler: formatting vs coloring

For `st.dataframe` and `st.data_editor`, use `column_config` for **all value formatting** (numbers, dates, percentages). With these commands, only use Pandas Styler for **coloring** (background gradients, highlights).

`st.table` does not have a `column_config` parameter. For small, static tables, pass a Pandas Styler to `st.table` for more extensive formatting and styling.

```python
# BAD: Styler for formatting with st.dataframe — AI tends to overuse this
styled = df.style.format({"revenue": "${:.2f}", "growth": "{:.1%}"})
st.dataframe(styled)

# GOOD: column_config for formatting with st.dataframe
st.dataframe(
    df,
    column_config={
        "revenue": st.column_config.NumberColumn(format="$%.2f"),
        "growth": st.column_config.NumberColumn(format="percent"),
        "created": st.column_config.DatetimeColumn(format="MMM DD, YYYY"),
    },
)

# GOOD: Styler for colors only + column_config for formatting
styled = df.style.background_gradient(subset=["revenue"], cmap="Greens")
st.dataframe(
    styled,
    column_config={
        "revenue": st.column_config.NumberColumn(format="$%.2f"),
    },
)
```

**Percentage formatting:** Use `NumberColumn(format="percent")` for 0-1 values, or `format="%.2f%%"` for already-multiplied values.

**Durations:** Use `NumberColumn` for `timedelta` values, not `TimeColumn`. Timedelta values are edited as a number of seconds, not a duration string. On a timedelta column, `format="compact"` is an elapsed-time clock (`02:00:00`) and `format="localized"` is a locale-aware duration. On other number columns, both keep their number meaning (`compact` is `1.2K`). On any number column, `format="duration"` shows the value in seconds as an approximate humanized duration.

## Editing data with st.data_editor

```python
edited_df = st.data_editor(
    df,
    key="my_editor",
    num_rows="dynamic",  # allow adding/deleting rows
    disabled=["id", "created"],  # lock specific columns
)
```

Access edit details via `st.session_state["my_editor"]["edited_rows"]`.

Import `DataEditorState` from `streamlit.typing` when annotating the pending edit state stored at this Session State key.

**Preserving edits on data refresh** — With a `key` and `num_rows="fixed"`, edits are kept when the data's *values* change and only reset when its structure changes (columns, dtypes, row count, or index labels). An edit is dropped once its value matches the new data. Edits are matched by row position, so use a meaningful index if edits should follow specific rows when the data is reordered. Omit `key` to reset edits on every data change.

**Double-input anti-pattern** — assigning the result back to the same session state used as input causes every other edit to disappear:

```python
# BAD: creates feedback loop — edits disappear on every other interaction
st.session_state.df = st.data_editor(st.session_state.df)
st.session_state.df["total"] = st.session_state.df["qty"] * st.session_state.df["price"]

# GOOD: use key parameter, compute from the returned value
edited = st.data_editor(df, key="editor")
edited["total"] = edited["qty"] * edited["price"]
st.dataframe(edited)
```

## Row, column and cell selections

Use `st.dataframe` (not `st.data_editor`) for selection:

```python
event = st.dataframe(df, on_select="rerun", selection_mode="multi-row")
selected_indices = event.selection.rows
selected_data = df.iloc[selected_indices]
```

Selection modes: `"single-row"`, `"multi-row"`, `"single-column"`, `"multi-column"`, `"single-cell"`, `"multi-cell"`.

Use selections for results that last while the item stays selected, such as showing the selected row's details below the table. To trigger a one-off row action, such as opening a dialog, use a [ButtonColumn](#row-actions-with-buttoncolumn) instead.

Import `DataframeState` from `streamlit.typing` when annotating the returned event; do not import it from Streamlit's internal modules.

## Empty DataFrames

When creating an empty DataFrame for `st.data_editor`, set explicit dtypes to avoid type inference issues:

```python
df = pd.DataFrame(
    {
        "label": pd.Series(dtype="string"),
        "amount": pd.Series(dtype="float"),
    }
)
st.data_editor(df)
```

## Pinned columns

Keep important columns visible while scrolling horizontally:

```python
st.dataframe(
    df,
    column_config={
        "Title": st.column_config.TextColumn(pinned=True),  # Always visible
        "Rating": st.column_config.ProgressColumn(min_value=0, max_value=10),
    },
    hide_index=True,
)
```
