---
title: Stakes explorer
emoji: 📈
colorFrom: yellow
colorTo: red
sdk: static
app_file: index.html
pinned: false
---

# Stakes explorer

A static site to browse every result of the stakes paper: the geometry of stakes in nine models,
the prompts and their scores, the controlled and external sets, Olmo 3 checkpoints and Qwen3.5
sizes, steering, the behavior evals under steering, behavior and triage, and the robustness checks,
prefix context among them. It needs no server and no build
step. The design is in [DESIGN.md](DESIGN.md).

## Build the data

The site reads `data/*.js`, which `export.py` writes from the repository's outputs. It opens
`out/` and `for_paper/cache` of the main checkout read-only and needs `pdftoppm` for the
headline figures. It needs the authors' full outputs. The Hub pull holds only the inputs of the
paper's figures and none of the restricted files, so a public clone cannot run the export. The
tests that need restricted files skip there.

```bash
.venv/bin/python explorer/export.py                     # all files, about 36 MB
.venv/bin/python explorer/export.py --only steering     # one part
.venv/bin/python -m pytest explorer/tests -q            # tests of the export
```

The export ends with three checks. It fails if any 40-character run of text from other groups'
datasets appears in a written file (model replies are checked at 80 characters, because replies to
our own prompts share stock phrases with those sets). It fails if a written file names a path of
the machine that built it. It fails if the output passes 50 MB. A full export writes to
`data.partial/` and replaces `data/` only when every step and check passes. `data/manifest.js` lists every
source file by its path in the repository (paper figures as `paper/figures/...`), with its size
and modification time.

`data/`, `figures/` and `screenshots/` are generated and not committed.

## Run it

Open `explorer/index.html` in a browser, or serve the folder:

```bash
cd explorer && python -m http.server 8000     # then open http://localhost:8000
```

The data files are scripts rather than JSON, so the page also works from a local folder, where
browsers block `fetch()`. Plotly loads from a CDN, so the page needs an internet connection.

To save a screenshot of every view at 1440 by 900:

```bash
uv run --with playwright playwright install chromium   # once
uv run --with playwright python explorer/screenshots.py
```

## Deploy

The folder deploys as it is, once `data/` and `figures/` are built.

- **Hugging Face Space.** Create a Space with the static SDK and upload the folder. The front
  matter at the top of this file configures it:
  `hf upload <user>/stakes-explorer explorer . --repo-type space`
- **GitHub Pages.** Copy the folder, with `data/` and `figures/`, to the branch or folder that
  Pages serves.

## What is never shown

Prompts and replies from other groups' datasets (Models Under Pressure and its Anthropic HH, Aya
and mental-health variants, CoCoNot, XSTest, OR-Bench, Agent-SafetyBench, ToolEmu, R-Judge,
WildChat) appear by id, label and score only. The steering set built from CoCoNot is left out.
Nothing under `out/human_ratings` is read.
