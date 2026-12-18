# Paper figure and table data

This folder says what makes each figure and table of the paper, and where its inputs are.
A collaborator can pull only the inputs one figure needs, redraw it, and change it.
[`docs/FIGURES.md`](../docs/FIGURES.md) lists every entry with its script and inputs, and
[`docs/COLLABORATING.md`](../docs/COLLABORATING.md) explains how to add one.

## What is here

| File | What it holds |
|---|---|
| `MANIFEST.json` | Every paper figure and table: its LaTeX label, its script, its run steps, and the bytes and sha256 of every input and code file. The pull and rebuild scripts read it. |
| `sources.json` | The same entries without sizes and hashes. Edit it by hand when a figure changes. |

The inputs live in the private Hugging Face dataset `unrulyabstractions/stakes-score-results`.
Each file sits there at its path in this repository, such as `out/ask_model/table.csv`.
Two prefixes stand for files that are not in this repository.

| Prefix | Meaning |
|---|---|
| `out/paper_inputs/<p>` | File `<p>` of the paper repository: the results tables the main plots parse, and the hand-drawn SVGs. |
| `out/session_scripts/<p>` | A figure script that is in no repository yet. The dataset is its only durable copy. |

Each entry has a **status**.
`script` means a script makes it.
`drawn` means the source is a hand-drawn SVG, exported with `rsvg-convert`.
`manual` means a script fills cells of a table that already exists, so it is not run automatically.
`orphan` means the table was typed by hand, and the entry's notes name where its numbers come from.
An entry with `paper_edited` was restyled by hand in the paper after its script ran.
Its rebuild has the same numbers in the same order, but other colours, shading or caption words.

## Pull the data

You need read access to the dataset and a Hugging Face login (`hf auth login`).
From the repository root:

```
.venv/bin/python scripts/pull_figure_data.py --list --figure fig:robustness    # what it would fetch
.venv/bin/python scripts/pull_figure_data.py --figure fig:robustness          # one figure
.venv/bin/python scripts/pull_figure_data.py --paper-file figures/olmo_stages/olmo_stages.pdf
.venv/bin/python scripts/pull_figure_data.py                                  # everything
.venv/bin/python scripts/pull_figure_data.py --check                          # compare local files only
```

Every download is checked against its sha256 before it is put in place.
A local file whose bytes differ from the manifest is kept and reported, so a pull never overwrites your edits.
Pass `--overwrite` to replace such files.

## Redraw a figure

Most scripts need matplotlib, which `.venv` lacks, so add it with uv:

```
uv run --no-project --python .venv/bin/python --with matplotlib python scripts/rebuild_figures.py \
    --out /tmp/figs --figure fig:robustness
```

The rebuilt file lands at `/tmp/figs/paper/<paper file>`, such as `/tmp/figs/paper/figures/main_plots/robustness.pdf`.
`--dry-run` prints the commands, and leaving out `--figure` runs every entry that can run.
The script refuses an output folder that holds `main.tex`, so it never writes into the paper.

Many scripts name the author's own folders in their code.
The rebuild therefore runs each entry in its own work folder, `/tmp/figs/_entries/<label>/`, inside a **mirror**: a folder `code/` there that looks like this repository.
The script's own folder is a real copy in which every hard-coded path points at the mirror or at the work folder.
Everything else links back to the repository.
A script therefore reads its inputs as before, and files it writes beside itself stay in the copy.
Only the entry's own paper file is copied to `/tmp/figs/paper/`, so two scripts that draw the same file never overwrite each other.

## Change a figure

1. Pull the figure: `scripts/pull_figure_data.py --figure <label>`.
2. Edit its script at the path the manifest gives, for example `out/ask_model/paper/make.py`.
3. Redraw into a scratch folder with `scripts/rebuild_figures.py --figure <label>` and look at the result.
4. Compare it with the paper's copy:
   `uv run --no-project --python .venv/bin/python --with pillow python scripts/compare_rebuild.py --out /tmp/figs --paper-dir ../papers/stakes --figure <label>`.
   It needs `pdftoppm` from poppler.
5. Copy the new PDF into the paper by hand. For a `paper_edited` table, carry the new cells into the paper copy.

Edits to a script under `out/` or `out/session_scripts/` stay on your machine.
Share them by sending the file, or ask the dataset owner to republish it.

## Update the manifest

When a figure gains an input or a new script, edit its entry in `sources.json`, then rebuild the manifest and the upload folder:

```
.venv/bin/python scripts/figure_manifest.py build --stage /tmp/stage
hf upload unrulyabstractions/stakes-score-results /tmp/stage . --repo-type dataset
```

`build` hashes every file again, so rerun it whenever an input changes.
Then rerun `.venv/bin/python scripts/figures_doc.py`, which writes `docs/FIGURES.md` from the new manifest.
Keep the dataset private, and keep `MANIFEST.json` in this folder in step with the copy on the Hub.
`figure_manifest.py import` rebuilds `sources.json` from the inventory files that first listed the figures.

## Data we never share

Some inputs hold text that is not ours to share.
They are not on the Hub, and the manifest lists them under `restricted`.
A figure that reads one carries `needs_restricted_data`, which names the files it lacks.

| Figure | What it lacks |
|---|---|
| `fig:mup_box` | The nine Models Under Pressure inference caches, which hold that dataset's prompts. |
| `fig:behavior_agent` | The 24 agent `actions.csv` files, whose action column holds tool-call text from SafetyBench, ToolEmu and R-Judge. |

## How far a rebuild matches the paper

We rebuilt every runnable entry from the pulled files and compared each output with the paper's copy on 2026-12-18.
A figure counts as identical when its first page, rasterized at 100 dpi in greyscale, matches pixel for pixel.

| Outcome | Entries | Which |
|---|---|---|
| Identical figure | 44 | Main plots, headline, geometry, Olmo stages, sketches, curve geometry, interval figures, readout figures, labeler bias, layer sweep |
| Identical table text | 28 | Cross-model, curve geometry, interval transform, labeler agreement, Models Under Pressure probes, text baselines |
| Same numbers, other styling | 7 | Curve probes, curve vs score, agent sets, token positions |
| Table differs | 29 | Results tables (shading added later by hand), ask model, interval scale, layer sweep, multi-turn extra, severity people, random init |
| Figure differs | 15 | The six controlled figures, the two box plots, the pipeline diagram, multi-turn extra, severity people, token positions |
| Not run | 25 | Eleven `manual` tables and fourteen `orphan` tables |

A difference can come from hand edits made in the paper after the script ran, or from a script that changed since.
The entry's notes say what is known about each one.
