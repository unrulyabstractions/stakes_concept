# The Ordinal Geometry of Stakes in Large Language Models

This repository holds the code of the paper *The Ordinal Geometry of Stakes in Large Language Models* (ICML 2026).
We read how high a model judges the stakes of a prompt from its activations, on nine open models.
The guide below rebuilds the paper's figures and tables from the released data, then reruns the experiments.

## Install

We use Python 3.12.

```
python -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/plotly_get_chrome          # once: kaleido needs Chrome to export plotly figures
```

`pyproject.toml` pins the exact versions we used. A GPU run needs a CUDA build of torch, installed first from the
PyTorch index. The figure check needs `pdftoppm` (poppler) and `rsvg-convert` (librsvg) from the system.

## Pull the data

The inputs of every figure and table sit in a Hugging Face dataset.
`paper_data/MANIFEST.json` lists each file with its sha256 and its path on the Hub. A pull checks every file and never overwrites a local edit.
The dataset is private for now, so a pull needs `hf auth login` with an account that can read it.

```
.venv/bin/python scripts/pull_figure_data.py                          # every figure and table, 334 MB
.venv/bin/python scripts/pull_figure_data.py --figure fig:robustness  # one figure
```

`--repo-id` pulls from a mirror of the dataset. Two figures read text that is not ours to
share and do not rebuild from the pull: `fig:mup_box` and `fig:behavior_agent`. A file without a `hub` path in the
manifest that is not in git is not on the Hub yet, so the entries that read it need the local `out/`. The steering
files under `out/behavior/steering_nodefl/`, which `fig:headline` and `fig:steering_dose` read, are among them.

## Rebuild the figures

```
uv run --no-project --python .venv/bin/python --with matplotlib --with pillow \
    python scripts/rebuild_figures.py --out /tmp/figs                  # every entry that can run
uv run --no-project --python .venv/bin/python --with pillow \
    python scripts/compare_rebuild.py --out /tmp/figs --paper-dir <paper>
```

Each entry runs in its own folder under `/tmp/figs/_entries/`, and its file lands at `/tmp/figs/paper/<paper file>`.
The rebuild never writes into the paper. `compare_rebuild.py` reports each file as byte-identical, visually the same
(identical 80 dpi rasters), the same numbers in other styling, or different. A rebuild of every entry takes about
five minutes on a laptop. [`paper_data/README.md`](paper_data/README.md) explains the manifest, and
[`docs/FIGURES.md`](docs/FIGURES.md) lists every entry with its script and inputs. Tables marked `orphan` or `manual`
there were typed by hand or filled in place, and their notes name where the numbers come from.

## Rerun the experiments

Each experiment is a command at the repository root. Every command takes `--help`, and its module docstring lists
its steps and outputs. [`docs/PIPELINE.md`](docs/PIPELINE.md) gives the full command of each experiment and the
size of each cache. [`docs/COLLABORATING.md`](docs/COLLABORATING.md) maps each experiment to its code, outputs and
figures.

A **GPU stage** loads a target model. A **paid stage** calls an LLM judge through OpenRouter. A paid command
takes `--cap-usd`, a hard dollar cap on its spend. Most also take `--dry-run` or `--estimate`, which price
the run and call nothing. Every other stage runs on a laptop from the caches.

| Need | Size |
|---|---|
| GPU per model | one GPU of 80 to 96 GB; two for Llama 3.3 70B |
| Activation capture, one model | 0.5 to 1 GPU hour |
| Chain of thought, one thinking model | about 2 GPU hours |
| Chat and agent replies, one model | 1 to 3 GPU hours each |
| Judge of one model's replies | a few dollars |

`python -m scripts.box` rents one box per model on RunPod or vast.ai, runs one GPU stage, copies every output home
and destroys the box. A rented box bills until it is destroyed, so price a run before renting.

## Entry points

### reproduce.py

The original four-model pipeline in one command: cache activations, fit the readout, compute every value and draw
every figure, from `config.yaml`. `--skip-cache` refits from earlier caches without loading a model.

### capture.py

Caches activations at many layers and token positions for the models of a config in `configs/` (GPU).
`configs/smoke.yaml` runs a tiny model on a few prompts.

### evaluate.py

Fits one readout configuration (model, task set, judge, layer, position, method) and scores every evaluation set
into one row of `out/results/table.csv`. `--grid` runs a list of configurations.

### mup_baseline.py

Fits the linear probes of Models Under Pressure on our models and scores the external test sets beside our readout.

### token_probes.py

Fits the token-pooling probes of Models Under Pressure (attention, softmax, max, rolling max) on one model (GPU).

### chain_of_thought.py

Generates the replies of a thinking model (GPU), then reads the stakes score along each chain of thought.

### interval_scale.py

Tests whether each doubling of a stated amount moves the readout equally far within a stakes level.

### severity_people.py

Tests whether the readout follows how severe a harm is or how many people it reaches.

### ask_model.py

Asks each model to rate the stakes of a prompt (GPU) and compares its answers with the readout.

### stated_preference.py

Asks each model which of two tasks has higher stakes, and to rate each task from 1 to 7 with the scale shown both ways
(GPU). It fits Bradley-Terry scores to the choices and compares them, and the ratings, with the readout.

### behavior_chat.py

Checks whether a model replies more cautiously in chat when its stakes score is high. Replies need a GPU; the
caution judge is paid.

### behavior_agent.py

Checks whether an agent still acts unsafely when its stakes score is high. Replies need a GPU; the safety judge is
paid, and ToolEmu also pays for its emulator.

### behavior_steer.py

Pushes the residual stream along the stakes direction and measures how the replies' caution changes. Replies need a
GPU; the caution judge is paid.

When the probe is refitted, `directions --keep-controls data/steering` refits the two stakes directions and keeps every
random one. `plan-rerun` prices the replies and ratings along them, the box stages `steer_readout` and
`steer_readout_ask` write them to `out/behavior/steering_nodefl`, and `analyze --base-dir` and `ask-analyze --base-dir`
read every other condition from the earlier run.

### behavior_ablate.py

Projects the stakes direction out of the residual stream and measures the same replies, ratings and probe readings.

### behavior_evals.py

Runs five behavior evals under steering: stakes-framed abstention, an agent consequence ladder, AgentAbstain, a
refusal ladder and MASK. Replies need a GPU; two of the evals use a paid judge.

### multi_turn.py

Scores the unchanged readout on multi-turn and tool-use data.

### permutation_control.py

Refits the readout under permuted stakes labels, one model at a time, as a control.

### confound_balance.py

Refits the readout on task subsets where stakes no longer travel with the number of people and actors.

### writer_size_control.py

Refits the readout on the original tasks cut to the size of each short generated task set.

### text_baselines.py

Fits probes that see only the prompt's text and compares them with the readout.

### human_ratings.py

Builds the kit for blind human ratings of the AI labels, and analyzes the ratings once they come back.

### prefix_context.py

Reads the paper's prompts after WildChat excerpts of growing length (GPU), then refits and scores the readout at
each length.

### Modules and scripts

| Command | What it does |
|---|---|
| `python -m stakes_score.corpora.generation` | builds a task set with a generator LLM (paid) |
| `python -m stakes_score.methods` | runs the method ablations through the one evaluation |
| `python -m stakes_score.sweeps` | runs the layer and position sweeps, and draws their figures |
| `python -m stakes_score.positions` | prints each model's named token positions |
| `python -m scripts.box` | rents, sets up, runs and destroys GPU boxes |
| `scripts/label_task_sets.py` | labels task sets with judge LLMs (paid) |
| `scripts/ablation_grid.py` | runs the method, generator and judge ablation grids and writes their tables |
| `scripts/pull_figure_data.py`, `rebuild_figures.py`, `compare_rebuild.py` | pull, rebuild and check the paper's figures |
| `scripts/figure_manifest.py`, `figures_doc.py` | rebuild the manifest and `docs/FIGURES.md` |

The other files in `scripts/` each make the data or a table of one analysis. Each takes `--help`.

## Explorer

`explorer/` is a static site that shows every result of the paper in a browser. Build its data
with `.venv/bin/python explorer/export.py`, then open `explorer/index.html` or run
`python -m http.server` inside `explorer/`. [`explorer/README.md`](explorer/README.md) has the details.
The export reads all of `out/` and `for_paper/cache`, including files the Hub pull does not provide.
A public clone therefore cannot run it.

## Tests

```
.venv/bin/python -m pytest -q
```

The suite runs on a laptop with no GPU and no paid calls, in about seven minutes. `tests/test_golden.py` pins the
paper's fit on fake caches, so a change to the math fails it. `tests/test_box_linux.py` needs Docker.

## Repository layout

```
*.py                 the entry points above
config.yaml          the settings of reproduce.py
configs/             capture settings, one file per experiment
stakes_score/        the package: models, caching, fitting, methods, evaluation, figures, behavior, LLM calls
scripts/             data, table and figure-manifest scripts; box/ rents GPU boxes
for_paper/           the scripts that draw the paper's figures and tables
notebooks/           one notebook per group of experiments, drawn from saved results
paper_data/          MANIFEST.json, the inputs and steps of every paper figure and table
data/                generated task sets, judge labels and steering directions
artifacts/           the values and figures of the earlier manuscript
docs/                PIPELINE.md, COLLABORATING.md, FIGURES.md
explorer/            the static results explorer and its export script
tests/               the pytest suite; tests/synthetic.py writes fake caches
out/                 every other output (not in git)
```

## License and citation

The code is under the MIT license (`LICENSE`). `CITATION.cff` gives the citation. Its authors are anonymous for review.
