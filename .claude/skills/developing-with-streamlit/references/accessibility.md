<!-- From Streamlit 1.68.0's `developing-with-streamlit` skill (Apache-2.0, see ../LICENSE). Changed for chunkeval: sections this project doesn't need are removed and some text is adapted. ../SKILL.md comes first where they differ. -->

# Accessibility when building Streamlit apps

This page covers what Streamlit already provides, what app authors must supply, and which workarounds to avoid. Streamlit's shipped defaults give a useful **baseline** (landmarks, skip link, keyboard support in most native widgets, default theme contrast when you do not override those colors) — **not** a claim that an app is WCAG-conformant. Conformance applies to the app you ship.

Prefer native `st.*` over custom HTML, third-party widgets, or CSS that recreates chrome. Custom and community surfaces often lose keyboard, focus, and naming behavior Streamlit already provides. See also [data-display.md](data-display.md#accessible-names-alt).

## Library already covers (do not reinvent)

- App frame: main landmark, "Skip to main content," and a named page-navigation landmark when multipage nav is shown.
- Most native widgets are keyboard-operable, and `st.dialog` contains focus while open.
- Default light and dark themes meet WCAG AA contrast for body text, muted text, links, and white labels on primary buttons, as long as you do not override those colors.

Do not rebuild headers, sidebars, menus, or toasts in raw HTML to "fix" accessibility. Fix author content first.

## What authors must add

- Pass keyword-only `alt=` on author-content media and data displays that accept it: `st.image`, `st.pyplot`, charts, maps, `st.video`, `st.audio`, `st.iframe`, `st.pdf`, `st.table`, `st.dataframe`, and `st.data_editor`. Write short plain text that states the **takeaway or purpose** — not the chart type, not `"Image of…"`, not a data dump. Decorative `alt=""` is only for `st.image` / `st.pyplot`. Whitespace-only `alt` is ignored. Do not pass `alt=` to app-chrome commands such as `st.logo` (no such parameter).
- When `st.image` receives a list of images, pass a same-length `alt` sequence (use `None` to skip one); a single string raises an error. `st.pyplot` takes one figure and one `alt` string (describe the whole figure, including subplots).
- Give input widgets a real label. Never `label=""` on inputs. Use `label_visibility="collapsed"` or `"hidden"` on widgets that accept it when the visible UI already names the control. Do not use `help=` or `placeholder=` as a substitute for a label on those widgets.
- Buttons have no `label_visibility`: for an icon-only button, pass `""` as the label with `icon=":material/…:"`. The spoken name is the Material icon id plus "icon" (for example `:material/delete:` → "delete icon"; `:material/thumb_up:` → "thumb_up icon"), so prefer a single-word icon id when the icon is the only name. Otherwise use a visible text label. Avoid emoji-only labels.
- Set a descriptive browser tab title with `st.set_page_config(page_title=...)` when the filename-derived default (for example `"streamlit_app"`) does not describe the app. On multipage apps, prefer descriptive per-page `st.Page` titles; a global `page_title` in the entrypoint sticks for the session and can flatten those tab titles.
- Do not encode meaning with color alone in charts, `st.metric` deltas, or status text. Pair color with text, pattern, or direct labels.
- Put **critical** errors in `st.error` / on-page alerts when the user must notice them — not only in `st.toast`.
- Colored markdown (`:orange[…]`, status fills as plain text): check that it can be read in both themes. This app sets no theme of its own.

```python
# BAD — missing name, empty label, generic alt
st.line_chart(df)
st.line_chart(df, alt="Line chart")
st.text_input("")
st.text_input("", placeholder="Search", help="Search")

# GOOD — takeaway alt; real label (visibility may be collapsed); page title
st.set_page_config(page_title="Q3 revenue dashboard")
st.line_chart(df, alt="Monthly revenue rising through Q3")
st.text_input(
    "Search",  # required accessible name
    label_visibility="collapsed",
    placeholder="Search",  # not a label substitute
)
st.button("", icon=":material/delete:")  # icon-only; name comes from the icon
```

## Common AI anti-patterns

- Claiming the app or Streamlit is "WCAG compliant," "AA certified," or "fully accessible."
- Generic or chart-type `alt` (`"Chart"`, `"Line chart"`, `"Image of…"`) or pasting the same string into `caption` and `alt`.
- Using decorative `alt=""` on meaningful images/charts to "satisfy" the rule.
- Icon-only controls with no spoken name; `help=` / placeholder as the only label on labeled inputs.
- Color-only metric deltas or status (red/green with no text).
- Critical failures only in `st.toast`.
- Rebuilding nav or page chrome with custom HTML when `st.navigation`, containers, and native widgets already cover the layout.
- Passing `label_visibility=` to buttons, or `alt=` to `st.logo`.

## Known library gaps (do not CSS-patch)

These need Streamlit (or dependency) changes. Do not invent brittle CSS or HTML workarounds; use native commands and good author content instead.

- Dataframe / data editor: column menus need a pointer, screen readers get incomplete cell names, and some toolbar buttons are hard to reach by keyboard.
- `st.toast` has a weak accessible name and isn't reliably announced. Use on-page alerts for critical errors.
- Default borders and focus rings can fall below non-text contrast.

## Verify before you say done

Scan the app you generated or edited:

1. Every `st.image`, chart, map, media, iframe, PDF, table, dataframe, and `st.data_editor` that accepts `alt=` has a **useful** value (takeaway, not chart type); decorative `alt=""` only on image/pyplot when intentional. Do not pass `alt=` to `st.logo`.
2. No empty labels on input widgets (icon-only buttons with a descriptive Material icon are fine); collapsed labels are intentional, and `help=` / `placeholder` are not substitutes elsewhere.
3. Browser tab titles are descriptive: filename-derived defaults are replaced when needed, and multipage apps keep useful per-page `st.Page` titles instead of one flattening global `page_title`.
4. Meaning is not color-only (charts, metrics, status).
5. You did not add custom HTML/CSS to replace native chrome or to "fix" a known library gap above.
