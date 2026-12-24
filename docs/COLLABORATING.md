# Working on this repository

This guide is for collaborators who want to read the code, pull the data behind one figure, or rerun an experiment.
The main [`README.md`](../README.md) is the reproduction guide.
[`PIPELINE.md`](PIPELINE.md) describes the original pipeline, the one evaluation and every experiment command.
[`paper_data/README.md`](../paper_data/README.md) gives the details of pulling and redrawing figures.
[`FIGURES.md`](FIGURES.md) lists every figure and table of the paper with its script and inputs.

## What the repository does

We turn coarse stakes labels into a continuous **stakes score** and then test that score.
The paper's pipeline has five stages, and each stage has its own code.

| Stage | What it does | Code |
|---|---|---|
| 1. Helper LLMs write and label tasks | A generator LLM writes short tasks. A judge LLM labels each one with one of seven stakes levels under our rubric. | `stakes_score/corpora/generation/`, `stakes_score/corpora/labeling/`, `scripts/label_task_sets.py`, `stakes_score/llm/` |
| 2. Build the parametric dataset | Every task is rendered in every register and template. The controlled sets each change one factor of a prompt. | `stakes_score/corpora/training/`, `stakes_score/corpora/inference/`, `scripts/build_hf_dataset.py` |
| 3. Stakes geometry and probe | Each model sees each prompt, and we cache one activation. We project it on the principal components, find the curve through the class centroids, and fit the ordinal stakes probe. | `capture.py`, `stakes_score/activations.py`, `stakes_score/cache.py`, `stakes_score/fitting/`, `stakes_score/fit.py`, `stakes_score/methods/` |
| 4. Test the score | We change the helper models and the number of levels, shuffle labels, and score the controlled sets and the external sets without refitting. | `evaluate.py`, `stakes_score/runs.py`, `stakes_score/results.py`, `stakes_score/evaluation/`, `scripts/ablation_grid.py` |
| 5. Validate and evaluate | We follow the probe across Olmo 3 training checkpoints, compare it with dedicated probes, and relate it to caution, unsafe actions and steering. | `scripts/olmo_stages_*.py`, `mup_baseline.py`, `token_probes.py`, `scripts/triage_simulation.py`, `behavior_*.py`, `stakes_score/behavior/` |

Paid LLM calls go through `stakes_score/llm/`, which enforces a dollar cap per run and caches every response.

## Setup

We use Python 3.12 in a virtual environment at `.venv`.

```
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
```

`torch` and `transformers` are needed to cache activations and to load caches.
The figure scripts mostly need numpy, pandas, scipy and matplotlib.
`.venv` has no matplotlib, so we add it per run with `uv run --with matplotlib`, as the commands below show.
We have not tested a lighter install for figures alone.

The dataset is private for now, so a pull needs `hf auth login` with an account that can read it.

Run the tests with `.venv/bin/python -m pytest -q`.
They need no GPU and make no paid calls.
`tests/test_token_probes.py::test_a_seed_repeats_exactly_and_does_not_depend_on_the_others[attention]` is not
stable: in one run on 2026-12-18 it missed its `1e-4` tolerance by a few ten-thousandths, and it passed on a rerun.

## Layout

| Folder | What it holds | In git |
|---|---|---|
| `stakes_score/` | The library: corpora, caching, fitting, readout methods, evaluation, behavior experiments, paid LLM calls | yes |
| top-level `*.py` | One entry point per experiment, such as `capture.py`, `evaluate.py`, `behavior_steer.py` | yes |
| `scripts/` | Helpers and analyses: ablation grids, Olmo stages, triage, the Hugging Face builders, the figure manifest, the box kit in `scripts/box/` | yes |
| `configs/` | Capture settings, one file per kind of capture | yes |
| `for_paper/` | Builders of the paper's figures. `design/` (the redesigned figures and their theme), `main_plots/`, `headline/`, `figure1_v2/` and `rebuild/` (every other figure and table script, one folder per topic) are in git. The package files `__init__.py`, `style.py`, `grid.py`, `build.py`, `paper_figs/` and `diagrams/`, and the caches under `cache/`, come from the results dataset and arrive as untracked files. | partly |
| `data/` | Generated task sets, judge labels and steering directions | yes |
| `paper_data/` | The figure manifest and its README | yes |
| `artifacts/` | The original manuscript's values and figures | yes |
| `out/` | Every other output | no |
| `tests/` | The pytest suite | yes |

`out/` is ignored by git.
The parts of it that the paper's figures read are on the Hugging Face results dataset, described below.

## Datasets

The dataset is private for now. Only the first author can upload to it.

| Dataset | What it holds | Built by |
|---|---|---|
| `unrulyabstractions/stakes-score` | The prompt data: the labeled task set, every training prompt, and the controlled evaluation sets | `scripts/build_hf_dataset.py` |
| `unrulyabstractions/stakes-score`, folder `results/` | A copy of the paper inputs, as of the last staged upload. The other folders hold the full results; `MANIFEST.json` names where each current input is | `scripts/figure_manifest.py build --stage DIR`, then `hf upload` |

Neither dataset copies another group's dataset text.
The Models Under Pressure prompts and the tool-call text of the agent benchmarks are left out.
The two figures that read them are marked restricted in [`FIGURES.md`](FIGURES.md).

## Pull the data of one figure

Find the figure's label in [`FIGURES.md`](FIGURES.md), then pull only what it needs.

```
.venv/bin/python scripts/pull_figure_data.py --list --figure fig:robustness   # what it would fetch
.venv/bin/python scripts/pull_figure_data.py --figure fig:robustness         # fetch it
.venv/bin/python scripts/pull_figure_data.py --paper-file figures/olmo_stages/olmo_stages.pdf
```

Each file lands at its manifest path under the repository root and is checked against its sha256.
A local file that differs is kept and reported. Pass `--overwrite` to replace it.
`--check` compares your local files with the manifest and downloads nothing.

## Redraw one figure

```
uv run --no-project --python .venv/bin/python --with matplotlib python scripts/rebuild_figures.py \
    --out /tmp/figs --figure fig:robustness
```

The result is at `/tmp/figs/paper/<paper file>`, here `/tmp/figs/paper/figures/main_plots/robustness.pdf`.
The log of each run is under `/tmp/figs/_logs/`.
`--dry-run` prints the commands without running them.
The script never writes into the paper and refuses a folder that holds `main.tex`.

To check a redraw against the paper, run `scripts/compare_rebuild.py` on the same folder:

```
uv run --no-project --python .venv/bin/python --with pillow python scripts/compare_rebuild.py \
    --out /tmp/figs --paper-dir ../papers/stakes --figure fig:robustness
```

It prints SAME, VISUALLY SAME (identical 80 dpi rasters), NUMBERS SAME or DIFFERENT for each entry, and needs
`pdftoppm` from poppler.
Tables marked `paper edited` in [`FIGURES.md`](FIGURES.md) were restyled by hand in the paper, so NUMBERS SAME is
their expected result.

To change a figure, edit its script at the path [`FIGURES.md`](FIGURES.md) gives, redraw it, and look at the result.
Then copy the new file into the paper by hand.
For a `paper edited` table, carry the new cells into the paper copy instead of replacing it.
The scripts under `for_paper/rebuild/` find the repository from their own path, the paper from `STAKES_PAPER` (default `../papers/stakes`), and write previews and summary files under `STAKES_SCRATCH` (default `out/rebuild_scratch`).

## Add a figure

1. Write the script. Have it take its input and output paths as arguments, so no path to your own folders is in the code.
2. Add an entry to `paper_data/sources.json`. Copy a similar entry and set `label`, `paper_file`, `part`, `status`,
   `script`, `inputs`, `code` and `run`.
3. In `run.steps`, write each command as an `argv` list. The placeholders are `{py}` (the Python that runs the
   rebuild), `{repo}` (this repository), `{mirror}` (the entry's copy of it), `{paper}` (where its paper file goes)
   and `{out}` (its work folder). List the script's folder under `run.relocate`.
4. Rebuild the manifest and this repository's figure table:

   ```
   .venv/bin/python scripts/figure_manifest.py build --stage /tmp/stage
   .venv/bin/python scripts/figures_doc.py
   ```

5. Redraw the new entry with `scripts/rebuild_figures.py --figure <label>` and compare it with the paper's copy.
6. Upload the staged inputs, which only the dataset owner can do:
   `hf upload unrulyabstractions/stakes-score /tmp/stage results --repo-type dataset`.
   Check first that the stage holds no private paths and no text of other groups' datasets.
7. Commit `sources.json`, `MANIFEST.json` and `docs/FIGURES.md` together.
   `tests/test_figures_doc.py` fails when `docs/FIGURES.md` is out of step with the manifest.

## Where each experiment lives

| Experiment | Code | Outputs | Paper figures |
|---|---|---|---|
| Steering | `behavior_steer.py`, `stakes_score/behavior/chat/steering*.py`, `steer_ask.py` and `steer_probe.py` there; stakes directions in `data/steering_nodefl/`, random directions in `data/steering/`; `for_paper/steering_runs.py` names the two result folders | `out/behavior/steering_nodefl/` (steered replies and analyses), `out/behavior/steering/` (unsteered replies and controls) | `fig:steering_dose`, and `fig:headline` from `for_paper/headline/make_headline_geo.py` |
| Directional ablation | `behavior_ablate.py`, `stakes_score/behavior/chat/ablate.py`; the report is on branch `ablation` | `out/behavior/ablation/` | not in the paper yet |
| Method, generator and judge ablations | `scripts/ablation_grid.py`, `evaluate.py`, `stakes_score/methods/` | `out/ablations/`, `out/results/` | `fig:robustness`, `fig:shuffled` and their tables |
| Olmo 3 training stages | `configs/sites_olmo_stages.yaml`, the box step `olmo_stages`, `scripts/olmo_stages_analysis.py`, `scripts/olmo_stages_table.py`, `scripts/olmo_curve_shape.py` | `out/olmo_stages/` | `fig:olmo_stages` |
| Rubric variants | `scripts/rubric_variants.py`, `stakes_score/rubric_refit.py`, `stakes_score/corpora/labeling/rubric_variants.py`; the tables by `scripts/rubric_variants_tables.py` | `out/rubric_variants/` | the `tab:rubric_variants_*` tables |
| Pairwise comparisons of tasks | `stated_preference.py`; the table by `for_paper/stated_preference_table.py` | `out/stated_preference/` | `tab:stated_preference` |
| Dedicated probes at three depths | `token_probes.py`, `mup_baseline.py`; the table by `for_paper/mup_depths_tex.py` | `out/token_probes/`, `out/mup_baseline_depths/` | `tab:mup_depths` |
| Label noise of the curve | `python -m stakes_score.stability`; the figure by `for_paper/label_noise/make_label_noise.py` | `for_paper/label_noise/` | `fig:label_noise` |
| Triage | `scripts/triage_simulation.py`; the figure by `for_paper/design/fig_triage.py` | `out/triage/` | `fig:mup_triage` |
| Cross-model geometry | the analyses under `out/cross_model_registration/`, which come from the results dataset, and `for_paper/rebuild/cross_model/make.py`; the headline in `for_paper/design/fig_cross_model.py` | `out/cross_model_registration/`, `out/cross_model_paper/` | `fig:cross_model_headline`, `fig:cross_model_nulls` and the `tab:cross_model_*` tables |
| Behavior in chat and agents | `behavior_chat.py`, `behavior_agent.py`, `stakes_score/behavior/` | `out/behavior/chat/`, `out/behavior/agent/` | `fig:behavior`, `fig:behavior_chat`, `fig:behavior_agent` |

Each entry point takes `--help`, and its module docstring lists its steps and outputs.
Work in progress sits on its own branch until it lands on `ian-plan`.
A folder can hold several versions of a figure script. [`FIGURES.md`](FIGURES.md) names the one that made the paper's file.

## Rerun an experiment on rented GPUs

The GPU stages run on rented boxes through `python -m scripts.box`.
Its module docstrings in `scripts/box/` give every step: `create`, `setup`, `run` or `scripts.box.wave`, then
`scripts.box.teardown`.
The experiment table in [`PIPELINE.md`](PIPELINE.md) names the box stage of each experiment.

A rented box bills by the hour until it is destroyed, whether or not a job runs on it.
Price the run before you rent, and destroy the box as soon as its job ends.
The teardown copies every output file off the box and proves the copy by bytes before it destroys the box.
Never destroy a box any other way, because the box holds the only copy of what it produced.

The kit refuses to rent unless a cloud box guard watches the checkout.
The guard is a local tool of the first author and is not in this repository, so ask before you rent.
A box never receives an API key. The kit passes only the SSH public key and the Hugging Face cache path.
Keep your own keys out of the repository, out of commands you paste, and off the box.
