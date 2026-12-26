# Notebooks

Each notebook covers one group of experiments of the paper.
It loads saved result files and draws the plots inline.
No notebook runs a model, needs a GPU, or refits a probe.

The plots show the same results as the paper figures in a plainer form.
[`docs/FIGURES.md`](../docs/FIGURES.md) lists the scripts that draw the figures of the paper itself.

## What each notebook covers

| Notebook | Question | Paper figures and tables |
|---|---|---|
| `01_geometry_and_probe` | How do the activations arrange the stakes levels? | `fig:bcpc_geometry`, `fig:bcpc_box`, `fig:arc_hist`, `fig:agreement_training`, `fig:curve_vs_readout` |
| `02_reading_stakes_from_the_curve` | Does the position on the curve read stakes as well as the probe? | `fig:agreement_eval`, `fig:curve_vs_score_evals`, `fig:curve_probes_ranked`, `fig:curve_geometry_readouts`, `fig:curve_geometry_context` (top panel), `fig:curve_geometry_arrows` |
| `03_controlled_evaluation_sets` | Does the score follow the situation when one factor changes? | `fig:ladders_savings`, `fig:nonmonotonic`, `fig:context`, `fig:context_thirst`, `fig:role_swap`, `fig:length`, `fig:verb`, `tab:composition`, `fig:severity_people_score`, `fig:severity_people_arc` |
| `04_external_datasets_and_baselines` | Does the score work on datasets of other groups? | `fig:mup_auroc`, `fig:mup_box`, `fig:mup_triage`, `fig:text_baselines_differences`, `tab:mup_refit`, `tab:mup_depths` |
| `05_robustness_and_ablations` | How much do the choices of the pipeline matter? | `fig:balance`, `fig:shuffled`, `fig:label_noise`, `fig:robustness`, `fig:labeler_bias`, `fig:layer_sweep`, `fig:token_positions`, `tab:rubric_variants_probe`, `tab:random_init` |
| `06_model_size_and_training` | When does the geometry appear? | `fig:qwen_sizes`, `fig:olmo_stages`, `fig:olmo_transfer`, `fig:olmo_shape` |
| `07_cross_model_agreement` | Do the models share one shape? | `fig:cross_model_headline`, `fig:cross_model_nulls` |
| `08_interval_scale_and_transforms` | Does each doubling of an amount move the score equally? | `fig:is_amounts`, `fig:it_transforms` |
| `09_behavior_in_chat_and_agents` | Does the score go with what the model does next? | `fig:behavior`, `fig:behavior_chat`, `fig:behavior_agent`, `fig:agent_turns` |
| `10_steering` | Does a push along the stakes direction change behavior? | `fig:steering_dose`, `tab:steering_tests`, `tab:steering_secondary`, the figure of `fig_behavior_evals.py`, `tab:evals_e8` (answers under user pressure), the dose panel of the headline figure, and the appendix results by site, size and training stage |
| `11_conversations_and_prefix_context` | Does the score work in conversations and after a long text? | `fig:multi_turn`, `fig:mte_length`, `fig:mte_trajectory`, and the prefix-context figures |
| `12_reasoning_and_asking_the_model` | Does the score hold during reasoning, and what if we ask the model? | `fig:cot_along`, `fig:ask_model_paired`, `tab:stated_preference`, and the score along the reasoning on two prompts |

`_common.py` finds the data, prints each file that a cell reads, and holds the model names, colors and plot forms.

## Get the data

The notebooks read the files under `out/` and `for_paper/` at run time and hold no copy of them.
Run a notebook again after the results change, and its plots change with them.
Three sections draw the models whose results are on disk, and their cells print the models that are missing: the steering sections of notebook 10, the depths of the dedicated probes in notebook 04, and the pairwise comparisons in notebook 12.
For the last two, first run `for_paper/mup_depths_tex.py` and `for_paper/stated_preference_table.py`, which write the summaries in `for_paper/`.

`_common.py` looks for `out/` in this order.

1. The folder that the environment variable `STAKES_OUT` names.
2. The `out/` folder of this checkout.
3. The `out/` folder of the main checkout, when this checkout is a git worktree.

The public inputs come from Hugging Face without a login. From the repository root:

```
.venv/bin/python scripts/pull_figure_data.py
```

With the public files alone, notebooks 01, 02, 05, 06, 07, 08, 11 and 12 run from top to bottom.
The other notebooks stop at the first cell whose file is not public.
A result file that changed after the last upload is not public either, and `paper_data/MANIFEST.json` gives it no `hub` path. A notebook that reads such a file stops there until the next upload.
Run them with `--allow-errors` to draw the remaining plots.
These parts need the local `out/` folder:

| Notebook | Part that needs local files |
|---|---|
| 03 | Two harms in one prompt |
| 04 | Score against the rating of the dataset. The file holds the text of another group's dataset, so we do not share it. |
| 09 | Distribution of the score before safe and unsafe actions |
| 10 | The caution and the ratings under steering, from `out/behavior/steering_nodefl/` |
| 12 | The choices, task by task. The cell prints that the files are missing, and the notebook continues. |

## Run a notebook

From the repository root, run one notebook and save its plots in place:

```
uv run --no-project --python .venv/bin/python --with jupyter --with nbconvert --with matplotlib \
    jupyter nbconvert --to notebook --execute --inplace notebooks/01_geometry_and_probe.ipynb
```

Give `notebooks/*.ipynb` in place of the one path to run all of them.

Or open them in the browser:

```
uv run --no-project --python .venv/bin/python --with jupyter --with nbconvert --with matplotlib jupyter lab notebooks
```

In a git worktree, give the path of the `.venv` of the main checkout.

## What the notebooks leave out

- **Drawings.** The sketches of the dataset, of the evaluation sets and of the readout pipeline, and `fig:pipeline`, hold no data.
- **The headline figure as composed.** It also needs saved replies and activations. Notebook 10 draws its dose data.
- **The lower panels of `fig:curve_geometry_context`.** Notebook 02 draws the top panel and the arrows.
- **Tables without a figure.** We draw a table only where the list above names it.
- **Text of other groups' datasets.** The notebooks plot aggregates of these datasets and never show a row.
