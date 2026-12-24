# Paper figure and table data

This folder says what makes each figure and table of the paper, and where its inputs are.
A collaborator can pull only the inputs one figure needs, redraw it, and change it.
[`docs/FIGURES.md`](../docs/FIGURES.md) lists every entry with its script and inputs, and
[`docs/COLLABORATING.md`](../docs/COLLABORATING.md) explains how to add one.

## What is here

| File | What it holds |
|---|---|
| `MANIFEST.json` | Every paper figure and table: its LaTeX label, its script, its run steps, and the bytes and sha256 of every input and code file. The pull and rebuild scripts read it. |
| `sources.json` | The same entries without sizes and hashes. Edit the script and run steps by hand when a figure changes. |
| `inputs_traced.tsv` | Every file that each entry's steps opened, with its bytes, its sha256 and whether git tracks it. `scripts/trace_paper_inputs.py` writes it. |

The inputs live in the private Hugging Face dataset `unrulyabstractions/stakes-score`.
The manifest gives each file its path in this repository, such as `out/ask_model/table.csv`, and under `hub` its path in the dataset at the commit `hf_revision`.
A file with no `hub` path is in git or in the paper repository.
One prefix stands for files that are not in this repository.

| Prefix | Meaning |
|---|---|
| `out/paper_inputs/<p>` | File `<p>` of the paper repository: the results tables the main plots parse, and the hand-drawn SVGs. |

Each entry has a **status**.
`script` means a script makes it.
`drawn` means the source is a hand-drawn SVG, exported with `rsvg-convert`.
`manual` means a script fills cells of a table that already exists, so it is not run automatically.
`orphan` means the table was typed by hand, and the entry's notes name where its numbers come from.
An entry with `paper_edited` was restyled by hand in the paper after its script ran.
Its rebuild has the same numbers in the same order, but other colours, shading or caption words.

## Pull the data

The dataset is private, so log in once with `hf auth login`.
Pass `--paper-dir` when the paper checkout is not at `../papers/stakes`: a few inputs are files of the paper itself.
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

Most scripts need matplotlib, which `requirements.txt` installs. Without it, add it with uv:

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
2. Edit its script at the path the manifest gives, for example `for_paper/rebuild/ask_model/make.py`.
3. Redraw into a scratch folder with `scripts/rebuild_figures.py --figure <label>` and look at the result.
4. Compare it with the paper's copy:
   `uv run --no-project --python .venv/bin/python --with pillow python scripts/compare_rebuild.py --out /tmp/figs --paper-dir ../papers/stakes --figure <label>`.
   It needs `pdftoppm` from poppler.
5. Copy the new PDF into the paper by hand. For a `paper_edited` table, carry the new cells into the paper copy.

Every script is in git, so share an edit as a commit or a pull request.

## Update the manifest

When a figure gains an input or a new script, edit the script and run steps of its entry in `sources.json`, then trace and rebuild:

```
.venv/bin/python scripts/trace_paper_inputs.py            # macOS only: runs every entry in a sandbox, half a minute
.venv/bin/python scripts/figure_manifest.py from-trace    # code and inputs of sources.json from the trace
.venv/bin/python scripts/figure_manifest.py build         # sizes, hashes and Hub paths
```

`build` hashes every file again and looks each one up on the Hub by its hash, so rerun it whenever an input changes.
It counts the files that are neither in git nor on the Hub. Upload those with `scripts/upload_hf_data.py`, then run `build` again.
Then rerun `.venv/bin/python scripts/figures_doc.py`, which writes `docs/FIGURES.md` from the new manifest.
`figure_manifest.py import` rebuilds `sources.json` from the inventory files that first listed the figures.

## Data we never share

Some inputs hold text that is not ours to share.
They are not on the Hub, and the manifest lists them under `restricted`.
A figure that reads one carries `needs_restricted_data`, which names the files it lacks.

| Figure | What it lacks |
|---|---|
| `fig:mup_box` | The nine Models Under Pressure inference caches, which hold that dataset's prompts. |
| `fig:behavior_agent` | The 27 agent `actions.csv` files, whose action column holds tool-call text from SafetyBench, ToolEmu and R-Judge. |

## How far a rebuild matches the paper

On 2026-12-23 we cloned this repository into an empty folder, copied in every other file that the manifest lists,
and checked that every file has the hash of the manifest.
We then rebuilt every runnable entry with the original checkout and the paper out of reach,
and compared each output with the paper's copy using `scripts/compare_rebuild.py`.
A figure counts as visually the same when every page renders to identical 80 dpi rasters.

| Outcome | Entries | Which |
|---|---|---|
| SAME (byte-identical) | 82 | Tables |
| VISUALLY SAME | 78 | Every figure of the paper that runs, except `fig:headline` |
| NUMBERS SAME | 5 | Tables whose styling or wording differs in the paper: `tab:curve_vs_score_evals`, `tab:mte_anchor_diff`, `tab:mte_readings`, `tab:random_init`, `tab:token_positions` |
| DIFFERENT, not in the paper | 2 | The entries with `in_paper: false`, which newer figures replaced |
| FAILED | 1 | `fig:headline`: its steering file holds the direction of an earlier probe |
| Not run | 18 | Fourteen `manual` and two `orphan` entries, and the two restricted figures |

The two `orphan` entries are `app:rubric` and `tab:null_frames`, which hold text and no results.
`tables.py stale` reports no stale cell in the fourteen `manual` tables.
On 2026-12-22 the two restricted figures also rebuilt visually the same on the author's machine, which holds their inputs.
A difference that appears later comes from a hand edit in the paper or a script that changed since.
The entry's notes say what is known about each one.

Three entries came after this check: `tab:mup_depths` and `tab:stated_preference` are byte-identical to the paper, and `fig:label_noise` is visually the same.
`fig:headline` now runs, from the stakes direction in `data/steering_nodefl/` and the replies in `out/behavior/steering_nodefl/`.
`fig:steering_dose`, `tab:steering_protocol`, `tab:steering_tests` and `tab:steering_secondary` also read `out/behavior/steering_nodefl/`.
These five differ from the paper until their files there are replaced.
The script of `fig:steering_dose` and the script of the three tables stop unless all eight steered models are in, and `--partial` builds them from the models present.
