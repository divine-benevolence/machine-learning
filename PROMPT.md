# Authoring Spec — Machine Learning: A Map of Statistical Learning

How the site is written and built, so new chapters and edits stay consistent. Not published (`_config.yml` excludes it).

## Audience and promise

- Readers: students and practitioners learning statistical learning, reading *An Introduction to Statistical Learning, with Applications in Python* (ISLP) alongside — and agents choosing a method on someone’s behalf.
- Chapter numbers match ISLP. Every concept gets a **spec card** (from `_data/concepts.yml`) with its ISLP section; most get an **interactive figure, algorithm plate or lab**; every number comes from **code that has been run**.
- The prose, figures, labs and code are original. Never copy text or figures from the book; cite it in each chapter’s References table.
- Plain, direct prose. Numbers over adjectives. Say what the data are, what was computed and on how many observations.

## Accuracy rules

1. **Compute, do not recall.** Every quantitative claim in a chapter comes from a code block or a lab whose arithmetic is tested.
2. **Run every code block.** A ```` ```python ```` block followed by a ```` ```text ```` block is executed by `tools/run_snippets.py`, which writes the real output. Blocks that need PyTorch or a long training run start with `# no-run`. Data come from `ISLP.load_data`.
3. **Prose follows the output.** After running, re-read every sentence that quotes a number. If a result contradicts the draft (shrinkage does not beat least squares on Hitters), say so.
4. **Labs and text agree.** Pure functions in `assets/js/ml-labs.js` and the Finder/Builder logic in `assets/js/ml-atlas.js` are checked by `tools/test_labs.js`.
5. **No broken links.** `tools/check_links.py` checks every internal link and anchor in the built site.

## Chapter skeleton

```
---
title: "Title"
description: "One or two sentences for search and social cards."
islp: "Ch N"
concepts: [ids from _data/concepts.yml]
related:
  - { id: <key in _data/related.yml>, why: "What the reader finds there." }
---

[← Back to Contents](./README.md)

# Title

> **The one-sentence version:** …                 rendered as the dek

## Sections                                          h2s are numbered §N.k with a dot plot of position
{% include spec.html id="lasso" %}                   one spec card per concept, anchor #c-<id>
<figure class="algo" data-fig="kfold">…</figure>     algorithm plate (data-fig syncs a figure to the steps)
<figure class="plate"><div class="fig" data-fig="NAME"></div><figcaption>…</figcaption></figure>
<div class="lab" data-lab="NAME" id="lab-NAME"></div>
```python … ``` + ```text … ```                       executed code and its output

<div class="callout ponder"> … </div>                one open question per chapter
## Key Takeaways
## Check Yourself                                    4–6 <details class="check">
## References                                        | Source | Author / Org, Year | Link | What this chapter takes from it |
```

Math: write inline math as `$$…$$` inside Markdown paragraphs (kramdown turns it into `\(…\)` and protects backslashes); display math as `$$…$$` on its own lines. Inside raw HTML blocks, single `$…$` is fine. Avoid `\{`/`\}` in Markdown — use `\lbrace`/`\rbrace`.

## Components

| Component | Markup |
|---|---|
| Spec card | `{% include spec.html id="<concept id>" %}` |
| Workflow | `{% include workflow.html id="<workflow id>" %}` (from `_data/workflows.yml`) |
| Algorithm plate | `<figure class="algo" data-fig="NAME" data-intro="…"><figcaption><span class="algo-no">Algorithm</span><span class="algo-title">…</span></figcaption><div class="algo-body"><div class="algo-code"><div class="algo-sig"><b>in</b>…</div><ol class="algo-lines"><li data-s="0" data-note="…">…</li>…</ol></div><div class="algo-note"><div class="algo-fig"></div></div></div></figure>` |
| Algorithm figures | `knn irls kfold bootstrap forward coord backfit rbs boost backprop km kmeans hclust bh` in `assets/js/ml-figs.js` |
| Plates | `flexmap workflow design resid leverage interact sigmoid lda1d cvsplits criteria knots basis treepart margin kernelmap nnarch conv rnn censoring hazards scree linkages chapters` |
| Labs | the 21 entries of `_data/labs.yml`, renderers in `assets/js/ml-labs.js` |
| Key equation | `<div class="eqbox"><span class="ek">Label</span>` + blank line + `$$…$$` + blank line + `<p>…</p></div>` |
| Sidenote | `<aside class="side"><span class="sk">label</span>…</aside>` |
| Callouts | `<div class="callout note|pitfall|practice|trend|hw|stack|ponder"><span class="ct">Label</span>…</div>` |
| Cards / compare | `.cards > .card.c1..c6`, `.compare > div` |
| Checks | `<details class="check"><summary>Q</summary><p>A</p></details>` |

No inline `style=""` in content. Raw HTML blocks must not contain blank lines (except around display math inside `.eqbox`). Use `.html` links inside raw HTML.

## Data

- `_data/concepts.yml` — the 134 concepts (fields documented at the top of the file). Adding one means renumbering `n` and updating the “134” in `_config.yml`, `README.md`, `map.md` and the CI check.
- `_data/families.yml` — Map columns and colours. `_data/substrate.yml` — data sets and loss functions under the Map.
- `_data/workflows.yml` — ordered analysis workflows; `match` drives the Method Finder.
- `_data/index.yml` — the Index A–Z: term, one-sentence definition, concept id (`c`) or page (`u`).
- `_data/labs.yml`, `_data/related.yml` — labs and companion links.
- Generated: `assets/data/concepts.json`, `assets/data/search.json`, `llms.txt`.

## Design system — “Holdout”

A quiet statistical atlas in which everything that measures is a sample:

- **Themes:** sepia (default), light, dark; tokens on `:root[data-theme]`. **Accents:** seven, each with a paper-safe and a night-safe value. **Code themes:** eight. **Text:** three sizes, serif or sans prose. Stored in `localStorage['ml-prefs']`. **Sepia warmth:** while Sepia is on, a Night Shift–style slider under the theme row (`assets/js/warmth.js`, shared with every sepia site) shifts the paper, surfaces, ink and rules from near-neutral (Less Warm) through the theme as designed (centre detent) to 3000 K black-body amber (More Warm); accents are untouched and luminance is kept, so contrast holds. Stored in `localStorage['ml-warmth']` and applied before first paint.
- **Type:** Literata (prose), Schibsted Grotesk (headings, UI), Geist Mono (code, labels).
- **Signature pieces:** the brand mark is a scatter plot with its fitted line; chapter numbers are one-hot vectors over the 13 chapters; section numbers read §chapter.section with a dot plot of where the section sits; reading progress is 10-fold cross-validation (read folds filled, the current fold hatched — held out); the contents is a 13 × 4 design matrix whose cells fill as you read, with a response word ŷ and a two-step **Reset progress**; spec-card ratings are 4-level ordinal meters (flexibility, interpretability).
- **Read tracking:** a section counts as read when its end scrolls into view; a chapter is read when all its sections are (or via “Mark chapter as read”). Stored in `localStorage['ml-progress']`.
- **Figures and labs** draw theme-aware SVG with CSS custom properties, from seeded random numbers — the same picture for every reader.

## Checks before pushing

```bash
pip install numpy scipy pandas scikit-learn statsmodels && pip install ISLP --no-deps
python3 tools/run_snippets.py [0-9]*.md                          # refresh outputs (then re-read the prose)
LANG=C.UTF-8 bundle exec jekyll build --baseurl /machine-learning
python3 tools/check_links.py _site /machine-learning              # 0 broken internal links
node tools/test_labs.js _site/assets/data/concepts.json            # N/N lab checks passed
```

Open a few pages in all three themes and at phone width (no horizontal page scroll).
