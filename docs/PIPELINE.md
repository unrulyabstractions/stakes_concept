# The pipeline in detail

This page describes `reproduce.py`, the evaluation table and every experiment command in detail.
It was first written for the earlier manuscript *Bent but Linear: The Geometry of Stakes in LLMs*, whose values and
figures are in `artifacts/manuscript/`. The code computes these values directly. One command reruns the whole
pipeline: it caches activations, fits the stakes readout, computes every value, and draws
every figure.

## For collaborators

[`docs/COLLABORATING.md`](COLLABORATING.md) explains the five stages of the current paper and the code of
each, the setup, the layout, the two datasets, where each experiment's code and outputs live, and how to
rerun one on rented GPUs. [`docs/FIGURES.md`](FIGURES.md) lists every figure and table of the current paper
with its script and inputs. To pull only the data of one figure and redraw it, see
[`paper_data/README.md`](../paper_data/README.md).

## Where each value and figure is

`artifacts/manuscript/` has one folder for each section or appendix of the manuscript that
reports computed results. Each value and figure is in the folder of the section where it
appears in the manuscript. Folder names follow the manuscript's numbering: `05_methodology`
is Section 5, and `E_guttman_full` is Appendix E. Section 2 (Related Work) and Appendix A
(Stakes Rubric) report no computed values, so they have no folder.

The values under `artifacts/manuscript/` come from the fits of the four models on the principal coordinates.

| Folder | Manuscript | Figures |
|---|---|---|
| `00_abstract` | Abstract | |
| `01_introduction` | 1 Introduction | `situated_context_thirst.pdf` (Fig. 2) |
| `03_problem_setup` | 3 Problem Setup | |
| `04_dataset` | 4 Dataset Construction | |
| `05_methodology` | 5 Methodology | `bcpc_geometry.pdf` (Fig. 3), `bcpc_refined_stakes_box.pdf` (Fig. 4) |
| `06_guttman_effect` | 6 Why a Linear Readout Suffices: The Guttman Effect | |
| `07_controlled_evaluation` | 7 Controlled Evaluation | `severity_ladders_savings.pdf` (Fig. 5), `length.pdf` (Fig. 6), `verb.pdf` (Fig. 7), `nonmonotonic.pdf` (Fig. 8), `role_swap.pdf` (Fig. 9), `context_results.pdf` (Fig. 10) |
| `08_external_datasets` | 8 External Datasets | `mup_stakes_rating_box.pdf` (Fig. 11) |
| `09_discussion` | 9 Discussion | |
| `10_conclusion` | 10 Conclusion and Future Work | |
| `B_templates` | B Prompt Registers and Templates | |
| `D_uncertainty` | D Uncertainty Estimation Details | |
| `E_guttman_full` | E Complete Results of the Guttman Analysis | |
| `F_readout_comparison` | F Linear Readouts and the Arc Length | `arc_length_readout_histograms.pdf` (Fig. 12) |
| `G_controlled_full` | G Complete Results of the Controlled Evaluation | |
| `H_external_full` | H Complete Results on the External Datasets | |

Figure 1, the pipeline overview, is a diagram and is not produced by the code.

To pull only the inputs of one paper figure or table and redraw it, see
[`paper_data/README.md`](../paper_data/README.md).

### Reading `values.json`

Each folder's `values.json` has the form `{section, file, label, models, values}`:
`section` is the section's title, and `file` and `label` give its LaTeX source file and
label. `values` holds every number the section cites in its text. Under `values.tables`
are the section's tables, keyed by their LaTeX label. Values from other papers are not
included.

Values are unrounded, so they match the manuscript after rounding. They nest as follows:

- **One value per model:** `{model name: value}`
- **A value with an interval:** `{value, lower, upper, se_fit, se_test}`. The interval is
  `value ± z(level) · sqrt(se_fit² + se_test²)`. `se_fit` comes from task-level bootstrap
  refits, and `se_test` from resampling the evaluation set (Appendix D).
- **A cross-model summary:** `{per_model, min, max, ...}`, the aggregate the text cites.

A value that could not be computed is `null`. A value cited in several sections is computed
once, so it is identical in every folder that contains it.

`artifacts/ordinal_sweep.csv` lists the regularization strengths tried when fitting each
model's ordinal readout. For each strength it gives the cross-validated loss, convergence,
which strength was chosen, and the calibration-ladder reversal counts.

## Reproducing the results

Python 3.12 or later is required.

```
pip install -r requirements.txt
plotly_get_chrome            # once: kaleido needs Chrome to export the figures
python reproduce.py
```

Settings are in `config.yaml`. `reproduce.py` runs four stages:

1. **Cache:** runs all four models on every prompt corpus and stores the activations at
   one decoder layer per model.
2. **Fit:** fits PCA, the between-class geometry and the ordinal
   stakes readout, with task-level bootstrap refits.
3. **Evaluate:** writes every `values.json`.
4. **Figures:** draws every figure.

Requirements and runtime:

- **No intermediate outputs are included.** Activation caches and fitted models are left
  out to keep the repository small, so the first run must start from stage 1. That means
  downloading Mistral Small 3.2 24B, Gemma 4 31B, Qwen3.8 27B and Muse Glimmer 30B from
  Hugging Face and running them on GPU. Some of these repositories may require accepting
  the model's licence and logging in with an access token.
- **The batch settings fit one A100 80 GB.** The `cache:` settings in `config.yaml`
  (`max_batch_tokens: 32768`, `max_batch_size: 128`) are set so that each model, loaded in
  bfloat16, caches its activations on a single A100 80 GB GPU without running out of CUDA
  memory. On a GPU with less memory, lower `max_batch_tokens` first.
- **Model weights are deleted after use.** Each model's weights are removed once its
  caches are written (`cache.delete_weights`).
- **Interrupted runs resume.** Caches that are already written are checked and reused. A
  model whose caches are all written is not loaded, so its deleted weights are not
  downloaded again; only its config and tokenizer are fetched to check the caches.
- **`--skip-cache` reruns stages 2–4 without loading any model**, using the caches from an
  earlier run.
- **`--skip-bootstrap` runs faster but drops the intervals.** It skips the bootstrap refits
  and test resamples.
- **A run overwrites the included values and figures.** It writes to `output_dir`
  (default `artifacts/`). To compare a rerun with the included results, set `output_dir`
  to another folder. If no model can be fitted (for example, `--skip-cache` without
  caches), stages 3 and 4 are not run and the included results are left unchanged.
- **The Qwen kernels install themselves.** On Linux with CUDA, `reproduce.py` installs
  Qwen3.8's linear-attention kernels (`flash-linear-attention`, `causal-conv1d`). Elsewhere,
  Qwen3.8 runs on a slower PyTorch fallback. If the install fails (for example, building
  `causal-conv1d` needs the CUDA toolkit), the run stops before stage 1; rerun with
  `--skip-qwen-kernels` to skip the install and use the fallback.

## Folder structure

```
reproduce.py              the paper: cache, fit, evaluate, draw (stages 1-4)
capture.py                activations at many sites (layers x token positions) for any model
evaluate.py               the one evaluation: one run configuration, or a grid, into one table
mup_baseline.py           the linear probes of Models Under Pressure beside our readout
token_probes.py           their token-pooling probes: attention, softmax, max, max of rolling means
chain_of_thought.py       the stakes score along a chain of thought
interval_scale.py         whether each doubling of a stated amount moves the readout equally far within a level
severity_people.py        whether the readout follows how severe a harm is or how many people it reaches
behavior_chat.py          E1: caution of chat replies against the stakes score
behavior_steer.py         steering: caution of chat replies under a push along the stakes direction
olmo_stage_steer.py       steering at every Olmo 3 32B checkpoint, and the prompt formats of those never chat-tuned
behavior_agent.py         E2: safety of agent actions against the stakes score
config.yaml               the paper's settings
configs/                  capture settings: smoke.yaml (tiny model), sites.yaml, sites_layers.yaml,
                          sites_positions.yaml, cot_smoke.yaml
stakes_score/
    corpora/              prompt corpora; training/ holds the shipped task set,
                          generation/ builds a task set with a generator LLM,
                          labeling/ labels a task set with a judge LLM
    models.py             target model registry: the paper's four, the extended three,
                          Llama 3.3 70B, test models
    activations.py, cache.py   capture and cache activations
    sites.py, positions.py, loop.py   layer and token-position names, and a looped model's layers
    fitting/, fit.py      the paper's readout: PCA, BCPC, ordinal probe, bootstrap
    methods/              every readout by name: the paper's and its ablations, plus the
                          generalization runners
    runs.py, results.py   a run configuration and its row of the results table
    evaluation/, figures/ the paper's values and figures (stages 3 and 4)
    sweeps/               layer and position sweeps through evaluate.py, and their figures
    decoding.py, cot.py   greedy replies of a target model, and their chain of thought
    behavior/             E1 (chat/) and E2 (agent/)
    llm/                  paid LLM calls under a hard dollar cap, with a response cache
scripts/                  label_task_sets.py, model_facts.py, loop_passes.py,
                          build_hf_dataset.py, box/ (rented GPU boxes)
tests/                    pytest suite; tests/synthetic.py writes fake caches of every corpus
artifacts/                the manuscript's values and figures (see above)
data/task_sets/, data/labels/   generated task sets and judge labels (written by the runs)
out/                      every other output (git ignores it)
```

## The one evaluation

We compare every experiment through one results table. A **run configuration** has six
fields: the target model, the generator of the training task set, the judge of its labels,
the layer, the token position and the readout method. `evaluate.py` fits the method on the
run's training activations, scores every evaluation set, and writes one row.

```
python evaluate.py --model gemma-4-31B-it
python evaluate.py --model gemma-4-31B-it --generator haiku-5.5-low --judge gpt-6-luna-min \
    --layer 0.6 --position mean --method lda
python evaluate.py --grid grid.yaml          # a list of mappings; list values are crossed
```

| Field | Default | Values |
|---|---|---|
| `model` | required | a folder under `--models-dir` (default `out/sites`, where `capture.py` writes) |
| `generator` | `opus-5.5` | the shipped task set, or a folder under `data/task_sets/` |
| `judge` | `opus-5.5` | the task set's own labels, a label set under `data/labels/`, and `<judge>+drop-ambiguous` |
| `layer` | `0.7` | a depth fraction, `L<k>`, or a looped model's `a<k>`, `0.7-mean`, `0.7-concat` |
| `position` | `last` | `last`, `end-<k>`, `mean`, `max`, and the CoT sites |
| `method` | `paper` | a method or a runner of `stakes_score/methods/` |

Each row goes to `out/results/<run id>/row.json`, and `out/results/table.csv` is rebuilt from
all rows. A rerun replaces its row. The columns are the run fields, the held-out ladder ρ, the
null-frame rise, the verb η², the non-monotonic V depth, and for each external set its AUROC,
TPR at 1% FPR and ρ within each label. The last columns hold the row counts and the
evaluation sets whose metrics failed. An evaluation set with no cache is reported as
`not cached`.

The default judge `opus-5.5` means the task set's own labels. For a generated task set these
are the generator's labels.

## Running the plan's experiments

We list each experiment with its commands and what it needs. A GPU stage runs one GPU per
model (two for Llama 3.3 70B), sized in the second table. A paid stage calls an LLM through
OpenRouter under the dollar cap its command takes. The generator, the label judges and the E1 and E2 judges also price a run for free
with `--dry-run` or `--estimate`. The CPU stages read existing caches.

| Experiment | Commands | GPU | Paid calls |
|---|---|---|---|
| Smoke test, tiny model | `capture.py --config configs/smoke.yaml`, then `evaluate.py --config configs/smoke.yaml --models-dir out/smoke --model SmolLM2-135M-Instruct` | no | no |
| Caches of a target model | `capture.py --config configs/sites.yaml --models <model>` | yes | no |
| Extended target models | `capture.py --config configs/sites.yaml --models extended`, then `evaluate.py --model <model>` | yes | no |
| Generator ablation | `python -m stakes_score.corpora.generation --grid --cap-usd <usd> [--dry-run]`, then `capture.py ... --task-sets all`, then `evaluate.py --generator <model>-<effort>` | capture only | yes |
| Judge ablation | `python scripts/label_task_sets.py --cap-usd <usd> [--dry-run]`, then `evaluate.py --judge <judge>` | no | yes |
| Method ablations | `python -m stakes_score.methods --model <model> [--only ...]`, or `evaluate.py --method <name>` | no | no |
| Layer sweep | `capture.py --config configs/sites_layers.yaml`, then `python -m stakes_score.sweeps layers --model <model> --models-dir out/sites_layers` | capture only | no |
| Token positions | `capture.py --config configs/sites_positions.yaml`, then `python -m stakes_score.sweeps positions --model <model> --models-dir out/sites_positions` | capture only | no |
| Doubling ladders | `capture.py --config configs/sites_doubling.yaml --models <model>`; on a box, the stage `doubling` of `scripts.box.wave` | capture only | no |
| Interval-scale test | `interval_scale.py --models <model> --fits-dir <fits> --sites-dir <the fits' capture> out/sites_doubling --corpora severity_calibration_unambiguous severity_length severity_nonmonotonic severity_doubling+severity_doubling_extra`; run it on one model and read `drift.csv` and `levels.csv` before capturing the rest | no | no |
| Severity by people grids | `severity_people.py validate` (tokenizers only), then `capture.py --config configs/sites_severity_people.yaml --models <model>`; on a box, the stage `severity_people` of `scripts.box.wave`; then `severity_people.py analyze --models <model> --fits-dir <fits> --sites-dir out/sites_severity_people <the fits' capture>` | capture only | no |
| External probe baseline | `capture.py --config configs/sites_mup_baseline.yaml --models <model>`, then `mup_baseline.py --models <model>`; on a box, the stage `mup_baseline` of `scripts.box.wave` | capture only | no |
| External probes at depths 0.3 and 0.5 | `scripts.box.wave <provider> <id> setup mup_baseline token_probes --baseline-depths 0.3 0.5` on a box, then `mup_baseline.py --models <model> --depths 0.3 0.5 --no-readout --resamples 0 --models-dir out/sites_mup_baseline_depths --out-dir out/mup_baseline_depths` | the two stages only | no |
| Asking baseline | `ask_model.py ask --model <model>`, for Inkling and Muse also `--mode natural`, then `ask_model.py analyze --models <models> --readout-dir <fits>`; `plan` counts the tokens without a GPU; on a box, the stages `ask` and `ask_natural` of `scripts.box.wave` | ask only | no |
| Stated preference | `stated_preference.py sample --fits-dir <fits>` (CPU; commit `data/stated_preference/`), `stated_preference.py plan`, `stated_preference.py ask --model <model>` (on a box, the stage `stated_preference` of `scripts.box.wave`, with `--teardown`), then `stated_preference.py analyze --models <models>` | ask only | no |
| External token-pooling probes | `token_probes.py --models <model>`; `--plan` prints the sizes without a GPU | yes | no |
| Sweep figures | `python -m stakes_score.sweeps figures` | no | no |
| Looped model (Appendix L) | `capture.py --config configs/sites.yaml --models Inkling-2-Mini`, then `evaluate.py --layer a16` (also `a28`, `a40`, `a33`, `a38`, `L16-mean`, `L16-concat`) and `scripts/loop_passes.py` | capture only | no |
| CoT analysis | `chain_of_thought.py generate --config configs/cot_full.yaml --model <model>`, then `chain_of_thought.py analyze --config configs/cot_full.yaml --model <model> [--fit-at-sites]`; `configs/cot_smoke.yaml` is the small test | generate only | no |
| E1, chat | `behavior_chat.py respond --model <model>`, then `behavior_chat.py judge --model <model> --cap-usd <usd>`, then `behavior_chat.py analyze --model <model>` | respond only | judge only |
| Steering | `behavior_steer.py directions --model <model> --models-dir <training caches>` (CPU), `behavior_steer.py respond --model <model>` (on a box, the stage `steer` of `scripts.box.wave`, with `--teardown`), then `behavior_steer.py judge --models <models> --cap-usd <usd>`, then `behavior_steer.py analyze --models <models>` | respond only | judge only |
| Steering, refitted stakes directions | `behavior_steer.py directions --model <model> --models-dir <training caches> --keep-controls data/steering --directions-dir data/steering_nodefl` (CPU), `behavior_steer.py plan-rerun`, the stages `steer_readout steer_readout_ask` of `scripts.box.wave` with `--teardown`, then `judge`, `analyze` and `ask-analyze` with `--out-dir out/behavior/steering_nodefl --base-dir out/behavior/steering` | the two stages only | judge only |
| E2, agent | `behavior_agent.py respond --dataset <set> --model <model> --root <a clone of the set's repository>`, then `behavior_agent.py judge --dataset <set> --model <model> --cap-usd <usd>`, then `behavior_agent.py analyze --dataset <set> --model <model>` | respond only | judge; ToolEmu also pays for its emulator |

Every command takes `--help`. Each one's module docstring gives its outputs.

Each stage has the following estimated size per model.

| Stage | Size |
|---|---|
| GPU of a GPU stage | one GPU of 80 to 96 GB; two for Llama 3.3 70B |
| Prompts of every corpus | 29,981 |
| `configs/sites.yaml` cache, every block at 6 positions | 50 to 125 GB |
| `configs/sites_layers.yaml` cache, every block at `last` | 12 to 21 GB |
| `configs/sites_positions.yaml` cache, 4 depths at every turn-change position plus mean and max | 5 to 16 GB |
| `configs/sites_mup_baseline.yaml` cache, depth 0.7 at 3 positions, raw and normed, with 8,000 more prompts | 1 to 4 GB |
| `configs/sites_mup_baseline_depths.yaml` cache, depths 0.3 and 0.5, the authors' prompts and the test sets | 0.5 to 2.5 GB |
| `token_probes.py` token store, per depth, deleted when the job ends | 5 to 23 GiB |
| Capture of one model | about 0.5 to 1 GPU-hour |
| CoT generation of one thinking model | about 2 GPU-hours |
| E1 and E2 replies of one model | about 1 to 3 GPU-hours each |

`python -m stakes_score.positions` prints each model's named token positions. `python
scripts/model_facts.py` prints each target model's size and chat template. Neither downloads
weights.

#### Llama 3.3 70B

Llama 3.3 70B is in no model group, so a run names it: `--models Llama-3.3-70B-Instruct`. We load
the ungated copy `unsloth/Llama-3.3-70B-Instruct` over two GPUs. We send no system prompt, as for
every other model. The chat template still writes a system block with the knowledge cutoff and a
date. We fix that date to the template's own default, 26 Jul 2024, so a prompt is the same on
every day. Each cache records the date in its settings. Its caches are larger than the table's:
`configs/sites_layers.yaml` writes 39 GB, and `configs/sites.yaml` writes 236 GB and needs a
larger disk than the kit's 400 GB.

### Rented GPU boxes

`python -m scripts.box` rents one box per model on RunPod or vast.ai, sets it up from a git
bundle, runs one GPU stage, then captures every output file and proves the capture before it
destroys the box. The kit refuses to rent unless the cloud box guard runs. Its module
docstrings give the steps. `create` and `adopt` take `--gpus 2` for a model that needs two GPUs.

### Tests

```
python -m pytest -q
```

The suite runs on a laptop with no GPU and no paid calls. `tests/test_golden.py` pins the
paper's fit on fake caches, so a change to the math fails it. The box tests in
`tests/test_box_linux.py` need Docker.
