# Paper figures and tables

This file is written by `scripts/figures_doc.py` from `paper_data/MANIFEST.json`. Do not edit it by hand.

Each row is one figure or table of the paper.
The label is its LaTeX label, which `scripts/pull_figure_data.py --figure` and `scripts/rebuild_figures.py --figure` take.
The paper file is its path in the paper repository.
The status says how it is made (see `paper_data/README.md`): `script` runs, `drawn` is an SVG export,
`manual` fills cells of an existing table, and `orphan` was typed by hand.
`paper edited` means the paper copy was restyled by hand after the script ran: a rebuild has the same numbers,
and `scripts/compare_rebuild.py` reports it as NUMBERS SAME.
The inputs are the number and size of the files a pull fetches for it, code included.
An entry marked restricted reads a file that is never shared, so it cannot be rebuilt from the Hub alone.

The manifest lists 193 entries and 1742 files (334.9 MB) in the folder `results/` of the dataset `unrulyabstractions/stakes-score`.

## Main text

| Label | Paper file | Status | Script | Inputs | Restricted |
|---|---|---|---|---|---|
| `fig:cross_model_headline` | `figures/cross_model/headline.pdf` | script | `for_paper/design/fig_cross_model.py` | 53 (0.6 MB) |  |
| `fig:headline` | `figures/introduction/headline_steering.pdf` | script | `for_paper/headline/make_headline_geo.py` | 127 (18.1 MB) |  |
| `fig:pipeline` | `figures/introduction/pipeline_overview.pdf` | script | `for_paper/figure1_v2/make_figure1.py` | 4 (48 kB) |  |
| `fig:context_thirst` | `figures/introduction/situated_context_thirst.pdf` | script | `for_paper/design/fig_context_thirst.py` | 63 (0.8 MB) |  |
| `fig:balance` | `figures/main_plots/balance.pdf` | script | `for_paper/main_plots/balance.py` | 4 (23 kB) |  |
| `fig:behavior` | `figures/main_plots/behavior.pdf` | script | `for_paper/main_plots/behavior.py` | 5 (0.1 MB) |  |
| `fig:multi_turn` | `figures/main_plots/multi_turn.pdf` | script | `for_paper/main_plots/multi_turn.py` | 5 (0.7 MB) |  |
| `fig:mup_auroc` | `figures/main_plots/mup_probes.pdf` | script | `for_paper/main_plots/mup_probes.py` | 4 (78 kB) |  |
| `fig:robustness` | `figures/main_plots/robustness.pdf` | script | `for_paper/main_plots/robustness.py` | 5 (94 kB) |  |
| `fig:shuffled` | `figures/main_plots/shuffled.pdf` | script | `for_paper/main_plots/shuffled.py` | 21 (2.5 MB) |  |
| `fig:bcpc_geometry` | `figures/methodology/bcpc_geometry.pdf` | script | `for_paper/design/fig_bcpc_geometry.py` | 81 (29.3 MB) |  |
| `fig:mup_auroc` | `figures/mup_probes/auroc_by_set.pdf` | script | `for_paper/design/fig_mup_auroc.py` | 14 (0.3 MB) |  |
| `fig:olmo_shape` | `figures/olmo_stages/olmo_shape.pdf` | script | `for_paper/design/fig_olmo_stages.py` | 5 (60 kB) |  |
| `fig:olmo_stages` | `figures/olmo_stages/olmo_stages.pdf` | script | `for_paper/design/fig_olmo_stages.py` | 5 (60 kB) |  |
| `fig:olmo_transfer` | `figures/olmo_stages/olmo_transfer.pdf` | script | `for_paper/design/fig_olmo_stages.py` | 5 (60 kB) |  |
| `fig:stability` | `figures/main_plots/stability.pdf` | script | `for_paper/design/fig_stability.py` | 26 (0.8 MB) |  |
| `fig:well_behaved` | `figures/main_plots/well_behaved.pdf` | script | `for_paper/design/fig_well_behaved.py` | 61 (1.3 MB) |  |

## Appendix, first half

| Label | Paper file | Status | Script | Inputs | Restricted |
|---|---|---|---|---|---|
| `fig:ask_model_paired` | `figures/ask_model/paired_metrics.pdf` | script | `for_paper/rebuild/ask_model/make.py` | 26 (34.1 MB) |  |
| `fig:context` | `figures/controlled/context_results.pdf` | script | `for_paper/rebuild/controlled_figs/paper_figs/controlled.py` | 71 (1.0 MB) |  |
| `fig:length` | `figures/controlled/length.pdf` | script | `for_paper/rebuild/controlled_figs/paper_figs/controlled.py` | 62 (0.9 MB) |  |
| `fig:nonmonotonic` | `figures/controlled/nonmonotonic.pdf` | script | `for_paper/rebuild/controlled_figs/paper_figs/controlled.py` | 63 (0.7 MB) |  |
| `fig:role_swap` | `figures/controlled/role_swap.pdf` | script | `for_paper/rebuild/controlled_figs/paper_figs/controlled.py` | 62 (0.6 MB) |  |
| `fig:ladders_savings` | `figures/controlled/severity_ladders_savings.pdf` | script | `for_paper/rebuild/controlled_figs/paper_figs/controlled.py` | 71 (0.9 MB) |  |
| `fig:verb` | `figures/controlled/verb.pdf` | script | `for_paper/rebuild/controlled_figs/paper_figs/controlled.py` | 62 (0.6 MB) |  |
| `fig:cross_model_nulls` | `figures/cross_model/nulls.pdf` | script | `for_paper/rebuild/cross_model/make.py` | 12 (0.5 MB) |  |
| `fig:curve_geometry_context` | `figures/curve_geometry/context_readouts.pdf` | script | `for_paper/rebuild/curve_geometry/make.py` | 23 (0.6 MB) |  |
| `fig:curve_geometry_arrows` | `figures/curve_geometry/curve_arrows.pdf` | script | `for_paper/rebuild/curve_geometry/make.py` | 23 (0.6 MB) |  |
| `fig:curve_geometry_readouts` | `figures/curve_geometry/readouts.pdf` | script | `for_paper/rebuild/curve_geometry/make.py` | 23 (0.6 MB) |  |
| `fig:curve_probes_ranked` | `figures/curve_probes/ranked.pdf` | script | `for_paper/rebuild/curve_probes/make.py` | 3 (0.1 MB) |  |
| `fig:curve_vs_score_evals` | `figures/curve_vs_score_evals/paired_metrics.pdf` | script | `for_paper/rebuild/curve_vs_score_evals/make.py` | 20 (0.5 MB) |  |
| `fig:dataset_structure` | `figures/dataset/dataset_structure.pdf` | drawn |  | 1 (10 kB) |  |
| `fig:sketch_behavior_agent` | `figures/eval_sketches/behavior_agent.pdf` | drawn |  | 1 (10 kB) |  |
| `fig:sketch_behavior_chat` | `figures/eval_sketches/behavior_chat.pdf` | drawn |  | 1 (11 kB) |  |
| `fig:sketch_composition` | `figures/eval_sketches/composition.pdf` | drawn |  | 1 (11 kB) |  |
| `fig:sketch_context` | `figures/eval_sketches/context.pdf` | drawn |  | 1 (10 kB) |  |
| `fig:sketch_external` | `figures/eval_sketches/external.pdf` | drawn |  | 1 (15 kB) |  |
| `fig:sketch_length` | `figures/eval_sketches/length.pdf` | drawn |  | 1 (13 kB) |  |
| `fig:sketch_multi_turn` | `figures/eval_sketches/multi_turn.pdf` | drawn |  | 1 (15 kB) |  |
| `fig:sketch_nonmonotonic` | `figures/eval_sketches/nonmonotonic.pdf` | drawn |  | 1 (13 kB) |  |
| `fig:sketch_role_swap` | `figures/eval_sketches/role_swap.pdf` | drawn |  | 1 (13 kB) |  |
| `fig:sketch_situated_context` | `figures/eval_sketches/situated_context.pdf` | drawn |  | 1 (11 kB) |  |
| `fig:sketch_stakes_ladder` | `figures/eval_sketches/stakes_ladder.pdf` | drawn |  | 1 (11 kB) |  |
| `fig:sketch_steering` | `figures/eval_sketches/steering.pdf` | drawn |  | 1 (15 kB) |  |
| `fig:sketch_verb` | `figures/eval_sketches/verb.pdf` | drawn |  | 1 (14 kB) |  |
| `fig:mup_box` | `figures/external/mup_stakes_rating_box.pdf` | script | `for_paper/rebuild/controlled_figs/paper_figs/external.py` | 54 (0.5 MB) | yes |
| `fig:is_amounts` | `figures/interval_scale/amounts.pdf` | script | `for_paper/rebuild/interval_scale/make.py` | 7 (14.1 MB) |  |
| `fig:it_transforms` | `figures/interval_transform/transforms.pdf` | script | `for_paper/rebuild/interval_transform/make.py` | 23 (23.5 MB) |  |
| `fig:labeler_bias` | `figures/labeler_agreement/bias.pdf` | script | `for_paper/rebuild/ctrlfig/labeler.py` | 3 (0.4 MB) |  |
| `fig:layer_sweep` | `figures/layer_sweep/by_depth.pdf` | script | `for_paper/rebuild/ctrlfig/layer.py` | 17 (0.5 MB) |  |
| `fig:bcpc_box` | `figures/methodology/bcpc_refined_stakes_box.pdf` | script | `for_paper/design/fig_bcpc_box.py` | 82 (29.3 MB) |  |
| `fig:curve_vs_readout` | `figures/methodology/curve_vs_readout.pdf` | script | `for_paper/rebuild/curve_vs_readout/plot.py` | 95 (30.3 MB) |  |
| `fig:readout_pipeline` | `figures/methodology/readout_pipeline.pdf` | drawn |  | 1 (61 kB) |  |
| `fig:behavior_agent` | `figures/results/behavior_agent.pdf` | script | `for_paper/rebuild/behavior/behavior_agent.py` | 3 (26 kB) | yes |
| `fig:behavior_chat` | `figures/results/behavior_chat.pdf` | script | `for_paper/rebuild/behavior/behavior_chat.py` | 29 (4.6 MB) |  |
| `tab:ask_model_added` | `tables/ask_model/added.tex` | script | `for_paper/rebuild/ask_model/make.py` | 26 (34.1 MB) |  |
| `tab:ask_model_cost` | `tables/ask_model/cost.tex` | script | `for_paper/rebuild/ask_model/make.py` | 26 (34.1 MB) |  |
| `tab:ask_model_external` | `tables/ask_model/external.tex` | script | `for_paper/rebuild/ask_model/make.py` | 26 (34.1 MB) |  |
| `tab:ask_model_means` | `tables/ask_model/means.tex` | script | `for_paper/rebuild/ask_model/make.py` | 26 (34.1 MB) |  |
| `tab:ask_model_per_model` | `tables/ask_model/per_model.tex` | script | `for_paper/rebuild/ask_model/make.py` | 26 (34.1 MB) |  |
| `tab:stated_preference` | `tables/ask_model/stated_preference.tex` | script | `for_paper/stated_preference_table.py` | 12 (0.2 MB) |  |
| `tab:composition` | `tables/controlled/composition.tex` | manual | `for_paper/rebuild/fill_tables/tables.py` | 65 (0.6 MB) |  |
| `tab:context` | `tables/controlled/context.tex` | manual | `for_paper/rebuild/fill_tables/tables.py` | 65 (0.6 MB) |  |
| `tab:eval_sets` | `tables/controlled/eval_sets.tex` | script | `for_paper/rebuild/dataset_tables/make.py` | 53 (1.1 MB) |  |
| `tab:ladder` | `tables/controlled/ladder.tex` | manual | `for_paper/rebuild/fill_tables/tables.py` | 65 (0.6 MB) |  |
| `tab:length` | `tables/controlled/length.tex` | manual | `for_paper/rebuild/fill_tables/tables.py` | 65 (0.6 MB) |  |
| `tab:nonmonotonic` | `tables/controlled/nonmonotonic.tex` | manual | `for_paper/rebuild/fill_tables/tables.py` | 65 (0.6 MB) |  |
| `tab:role_swap` | `tables/controlled/role_swap.tex` | manual | `for_paper/rebuild/fill_tables/tables.py` | 65 (0.6 MB) |  |
| `tab:verb` | `tables/controlled/verb.tex` | manual | `for_paper/rebuild/fill_tables/tables.py` | 65 (0.6 MB) |  |
| `tab:cross_model_blind` | `tables/cross_model/blind.tex` | script | `for_paper/rebuild/cross_model/make.py` | 12 (0.5 MB) |  |
| `tab:cross_model_fitfree` | `tables/cross_model/fitfree.tex` | script | `for_paper/rebuild/cross_model/make.py` | 12 (0.5 MB) |  |
| `tab:cross_model_maps` | `tables/cross_model/maps.tex` | script | `for_paper/rebuild/cross_model/make.py` | 12 (0.5 MB) |  |
| `tab:cross_model_nulls` | `tables/cross_model/nulls.tex` | script | `for_paper/rebuild/cross_model/make.py` | 12 (0.5 MB) |  |
| `tab:cross_model_ridge` | `tables/cross_model/ridge.tex` | script | `for_paper/rebuild/cross_model/make.py` | 12 (0.5 MB) |  |
| `tab:cross_model_shared` | `tables/cross_model/shared_space.tex` | script | `for_paper/rebuild/cross_model/make.py` | 12 (0.5 MB) |  |
| `tab:cross_model_within` | `tables/cross_model/within_task.tex` | script | `for_paper/rebuild/cross_model/make.py` | 12 (0.5 MB) |  |
| `tab:curve_geometry_context` | `tables/curve_geometry/context.tex` | script | `for_paper/rebuild/curve_geometry/make.py` | 23 (0.6 MB) |  |
| `tab:curve_geometry_dimension` | `tables/curve_geometry/dimension.tex` | script | `for_paper/rebuild/curve_geometry/make.py` | 23 (0.6 MB) |  |
| `tab:curve_geometry_readouts` | `tables/curve_geometry/readouts.tex` | script | `for_paper/rebuild/curve_geometry/make.py` | 23 (0.6 MB) |  |
| `tab:curve_geometry_shape` | `tables/curve_geometry/shape.tex` | script | `for_paper/rebuild/curve_geometry/make.py` | 23 (0.6 MB) |  |
| `tab:curve_geometry_shift` | `tables/curve_geometry/shift.tex` | script | `for_paper/rebuild/curve_geometry/make.py` | 23 (0.6 MB) |  |
| `tab:curve_probes_auroc` | `tables/curve_probes/auroc.tex` | script | `for_paper/rebuild/curve_probes/make.py` | 5 (0.1 MB) |  |
| `tab:curve_probes_ladder` | `tables/curve_probes/ladder.tex` | script | `for_paper/rebuild/curve_probes/make.py` | 5 (0.1 MB) |  |
| `tab:curve_probes_summary` | `tables/curve_probes/summary.tex` | script | `for_paper/rebuild/curve_probes/make.py` | 5 (0.1 MB) |  |
| `tab:curve_vs_score_external` | `tables/curve_vs_score_evals/external.tex` | script | `for_paper/rebuild/curve_vs_score_evals/make.py` | 20 (0.5 MB) |  |
| `tab:curve_vs_score_evals` | `tables/curve_vs_score_evals/metrics.tex` | script, paper edited | `for_paper/rebuild/curve_vs_score_evals/make.py` | 20 (0.5 MB) |  |
| `tab:severity_counts` | `tables/dataset/severity_counts.tex` | script | `for_paper/rebuild/dataset_tables/make.py` | 53 (1.1 MB) |  |
| `tab:external_full` | `tables/external/external_full.tex` | manual | `for_paper/rebuild/fill_tables/tables.py` | 65 (0.6 MB) |  |
| `tab:guttman` | `tables/guttman/guttman.tex` | manual | `for_paper/rebuild/fill_tables/tables.py` | 65 (0.6 MB) |  |
| `tab:permutation` | `tables/guttman/permutation.tex` | manual | `for_paper/rebuild/fill_tables/tables.py` | 65 (0.6 MB) |  |
| `tab:is_drift` | `tables/interval_scale/drift.tex` | script | `for_paper/rebuild/interval_scale/make.py` | 7 (14.1 MB) |  |
| `tab:is_number` | `tables/interval_scale/number.tex` | script | `for_paper/rebuild/interval_scale/make.py` | 7 (14.1 MB) |  |
| `tab:is_power` | `tables/interval_scale/power.tex` | script | `for_paper/rebuild/interval_scale/make.py` | 7 (14.1 MB) |  |
| `tab:is_rise` | `tables/interval_scale/rise.tex` | script | `for_paper/rebuild/interval_scale/make.py` | 7 (14.1 MB) |  |
| `tab:is_arc_slope` | `tables/interval_scale/arc_slope.tex` | script | `for_paper/rebuild/interval_scale/make.py` | 7 (14.1 MB) |  |
| `tab:is_spacing` | `tables/interval_scale/spacing.tex` | script | `for_paper/rebuild/interval_scale/make.py` | 7 (14.1 MB) |  |
| `tab:it_amounts` | `tables/interval_transform/amounts.tex` | script | `for_paper/rebuild/interval_transform/make.py` | 23 (23.5 MB) |  |
| `tab:it_curve` | `tables/interval_transform/curve.tex` | script | `for_paper/rebuild/interval_transform/make.py` | 23 (23.5 MB) |  |
| `tab:it_doubling` | `tables/interval_transform/doubling.tex` | script | `for_paper/rebuild/interval_transform/make.py` | 23 (23.5 MB) |  |
| `tab:it_gaps` | `tables/interval_transform/gaps.tex` | script | `for_paper/rebuild/interval_transform/make.py` | 23 (23.5 MB) |  |
| `tab:it_heldout` | `tables/interval_transform/heldout.tex` | script | `for_paper/rebuild/interval_transform/make.py` | 23 (23.5 MB) |  |
| `tab:it_ladders` | `tables/interval_transform/ladders.tex` | script | `for_paper/rebuild/interval_transform/make.py` | 23 (23.5 MB) |  |
| `tab:it_link` | `tables/interval_transform/link.tex` | script | `for_paper/rebuild/interval_transform/make.py` | 23 (23.5 MB) |  |
| `tab:labeler_agreement` | `tables/labeler_agreement/agreement.tex` | script | `for_paper/rebuild/labeler_agreement/make.py` | 3 (0.4 MB) |  |
| `tab:layer_sweep_inkling` | `tables/layer_sweep/inkling.tex` | script | `for_paper/rebuild/layer_sweep/make_layer_sweep.py` | 17 (0.5 MB) |  |
| `tab:layer_sweep_mistral` | `tables/layer_sweep/mistral.tex` | script | `for_paper/rebuild/layer_sweep/make_layer_sweep.py` | 17 (0.5 MB) |  |
| `tab:layer_sweep` | `tables/layer_sweep/sweep.tex` | script | `for_paper/rebuild/layer_sweep/make_layer_sweep.py` | 17 (0.5 MB) |  |
| `tab:models` | `tables/models/models.tex` | script | `for_paper/rebuild/models_table/make.py` | 8 (56 kB) |  |
| `fig:qwen_sizes` | `figures/qwen_sizes/qwen_sizes.pdf` | script | `for_paper/design/fig_qwen_sizes.py` | 13 (0.1 MB) |  |
| `tab:qwen_sizes` | `tables/qwen_sizes/sizes.tex` | script | `for_paper/design/fig_qwen_sizes.py` | 13 (0.1 MB) |  |
| `fig:dataset_eval` | `figures/dataset/dataset_eval.pdf` | drawn |  | 1 (7 kB) |  |

## Appendix, second half

| Label | Paper file | Status | Script | Inputs | Restricted |
|---|---|---|---|---|---|
| `app:rubric` | `app/stakes_rubric.tex` | orphan |  |  |  |
| `fig:mte_length` | `figures/multi_turn_extra/length_quartiles.pdf` | script | `for_paper/rebuild/ctrlfig/mte.py` | 10 (1.1 MB) |  |
| `fig:mte_trajectory` | `figures/multi_turn_extra/trajectory.pdf` | script | `for_paper/rebuild/ctrlfig/mte.py` | 10 (1.1 MB) |  |
| `fig:agreement_eval` | `figures/readout/agreement_eval.pdf` | script | `for_paper/rebuild/score_curve_agreement/agreement.py` | 79 (30.1 MB) |  |
| `fig:agreement_training` | `figures/readout/agreement_training.pdf` | script | `for_paper/rebuild/score_curve_agreement/agreement.py` | 79 (30.1 MB) |  |
| `fig:arc_hist` | `figures/readout/arc_length_readout_histograms.pdf` | script | `for_paper/rebuild/nine_models/paper_figs/arc_hist_column.py` | 81 (29.3 MB) |  |
| `fig:steering_dose` | `figures/results/steering_dose.pdf` | script | `for_paper/rebuild/behavior/steering_dose.py` | 86 (0.9 MB) |  |
| `fig:severity_people_arc` | `figures/severity_people/means_arc.pdf` | script | `for_paper/rebuild/ctrlfig/severity.py` | 3 (1.9 MB) |  |
| `fig:severity_people_score` | `figures/severity_people/means_score.pdf` | script | `for_paper/rebuild/ctrlfig/severity.py` | 3 (1.9 MB) |  |
| `fig:text_baselines_differences` | `figures/text_baselines/differences.pdf` | script | `for_paper/rebuild/text_baselines/make.py` | 41 (0.5 MB) |  |
| `fig:cot_along` | `figures/token_positions/along_cot.pdf` | script | `for_paper/rebuild/ctrlfig/tokpos.py` | 13 (0.5 MB) |  |
| `fig:token_positions` | `figures/token_positions/by_position.pdf` | script | `for_paper/rebuild/ctrlfig/tokpos.py` | 13 (0.5 MB) |  |
| `tab:mte_anchor_diff` | `tables/multi_turn_extra/anchor_diff.tex` | script, paper edited | `for_paper/rebuild/multi_turn_extra/make.py` | 9 (1.1 MB) |  |
| `tab:mte_context` | `tables/multi_turn_extra/context.tex` | script | `for_paper/rebuild/multi_turn_extra/make.py` | 9 (1.1 MB) |  |
| `tab:mte_length_slope` | `tables/multi_turn_extra/length_slope.tex` | script | `for_paper/rebuild/multi_turn_extra/make.py` | 9 (1.1 MB) |  |
| `tab:mte_readings` | `tables/multi_turn_extra/readings.tex` | script, paper edited | `for_paper/rebuild/multi_turn_extra/make.py` | 9 (1.1 MB) |  |
| `tab:mte_tool_roles` | `tables/multi_turn_extra/tool_roles.tex` | script | `for_paper/rebuild/multi_turn_extra/make.py` | 9 (1.1 MB) |  |
| `tab:mte_tpr` | `tables/multi_turn_extra/tpr.tex` | script | `for_paper/rebuild/multi_turn_extra/make.py` | 9 (1.1 MB) |  |
| `tab:mte_turn_change` | `tables/multi_turn_extra/turn_change.tex` | script | `for_paper/rebuild/multi_turn_extra/make.py` | 9 (1.1 MB) |  |
| `tab:mup_auroc_norm` | `tables/mup_probes/auroc_norm.tex` | script | `for_paper/rebuild/mup_probes/make.py` | 12 (0.3 MB) |  |
| `tab:mup_auroc_raw` | `tables/mup_probes/auroc_raw.tex` | script | `for_paper/rebuild/mup_probes/make.py` | 12 (0.3 MB) |  |
| `tab:mup_tpr_norm` | `tables/mup_probes/tpr_norm.tex` | script | `for_paper/rebuild/mup_probes/make.py` | 12 (0.3 MB) |  |
| `tab:random_init` | `tables/random_init/random_init.tex` | script | `for_paper/rebuild/random_init/make_table.py` | 5 (21 kB) |  |
| `tab:dom_arc` | `tables/readout/dom_arc.tex` | manual | `for_paper/rebuild/fill_tables/tables.py` | 65 (0.6 MB) |  |
| `tab:dom_arc_folds` | `tables/readout/dom_arc_folds.tex` | manual | `for_paper/rebuild/fill_tables/tables.py` | 65 (0.6 MB) |  |
| `tab:score_arc_agreement` | `tables/readout/score_arc_agreement.tex` | script | `for_paper/rebuild/score_curve_agreement/make_table.py` | 4 (11 kB) |  |
| `tab:agent_sets` | `tables/results/agent_sets.tex` | script | `for_paper/rebuild/results_tables/make_tables.py` | 140 (10.5 MB) |  |
| `tab:balance` | `tables/results/balance.tex` | script | `for_paper/rebuild/results_tables/make_tables.py` | 140 (10.5 MB) |  |
| `tab:behavior` | `tables/results/behavior.tex` | script | `for_paper/rebuild/results_tables/make_tables.py` | 140 (10.5 MB) |  |
| `tab:chat_sets` | `tables/results/chat_sets.tex` | script | `for_paper/rebuild/results_tables/make_tables.py` | 140 (10.5 MB) |  |
| `tab:multi_turn` | `tables/results/multi_turn.tex` | script | `for_paper/rebuild/results_tables/make_tables.py` | 140 (10.5 MB) |  |
| `tab:robustness` | `tables/results/robustness.tex` | script | `for_paper/rebuild/results_tables/make_tables.py` | 140 (10.5 MB) |  |
| `tab:shuffled` | `tables/results/shuffled.tex` | script | `for_paper/rebuild/results_tables/make_tables.py` | 140 (10.5 MB) |  |
| `tab:rubric_variants_agreement` | `tables/rubric_variants/agreement.tex` | script | `scripts/rubric_variants_tables.py` | 13 (0.2 MB) |  |
| `tab:rubric_variants_cells` | `tables/rubric_variants/cells.tex` | script | `scripts/rubric_variants_tables.py` | 13 (0.2 MB) |  |
| `tab:rubric_variants_levels` | `tables/rubric_variants/levels.tex` | script | `scripts/rubric_variants_tables.py` | 13 (0.2 MB) |  |
| `tab:rubric_variants_probe` | `tables/rubric_variants/probe.tex` | script | `scripts/rubric_variants_tables.py` | 13 (0.2 MB) |  |
| `tab:severity_people_controls` | `tables/severity_people/controls.tex` | script | `for_paper/rebuild/severity_people/make.py` | 3 (1.9 MB) |  |
| `tab:severity_people_effects` | `tables/severity_people/effects.tex` | script | `for_paper/rebuild/severity_people/make.py` | 3 (1.9 MB) |  |
| `tab:null_frames` | `tables/templates/null_frames.tex` | orphan |  |  |  |
| `tab:registers` | `tables/templates/registers.tex` | script | `for_paper/rebuild/dataset_tables/make.py` | 53 (1.1 MB) |  |
| `tab:text_baselines_external` | `tables/text_baselines/external.tex` | script | `for_paper/rebuild/text_baselines/make.py` | 41 (0.5 MB) |  |
| `tab:text_baselines_summary` | `tables/text_baselines/summary.tex` | script | `for_paper/rebuild/text_baselines/make.py` | 41 (0.5 MB) |  |
| `tab:text_baselines_wins` | `tables/text_baselines/wins.tex` | script | `for_paper/rebuild/text_baselines/make.py` | 41 (0.5 MB) |  |
| `tab:cot_sites` | `tables/token_positions/cot_sites.tex` | script | `for_paper/rebuild/token_positions/make_token_positions.py` | 12 (0.5 MB) |  |
| `tab:token_positions_full (+ tab:token_positions_full_b)` | `tables/token_positions/full.tex` | script | `for_paper/rebuild/token_positions/make_token_positions.py` | 12 (0.5 MB) |  |
| `tab:token_positions` | `tables/token_positions/summary.tex` | script | `for_paper/rebuild/token_positions/make_token_positions.py` | 12 (0.5 MB) |  |
| `tab:refit_stability` | `tables/uncertainty/refit_stability.tex` | manual | `for_paper/rebuild/fill_tables/tables.py` | 65 (0.6 MB) |  |
| `tab:se_split` | `tables/uncertainty/se_split.tex` | manual | `for_paper/rebuild/fill_tables/tables.py` | 65 (0.6 MB) |  |
| `fig:label_noise` | `figures/uncertainty/label_noise.pdf` | script | `for_paper/label_noise/make_label_noise.py` | 50 (0.4 MB) |  |
| `fig:mup_triage` | `figures/mup_probes/triage.pdf` | script | `for_paper/design/fig_triage.py` | 4 (2.2 MB) |  |
| `fig:agent_turns` | `figures/results/agent_turns.pdf` | script | `for_paper/design/fig_agent_turns.py` | 4 (47 kB) |  |
| `tab:mup_refit` | `tables/mup_probes/refit.tex` | script | `for_paper/mup_refit_table.py` | 23 (0.2 MB) |  |
| `tab:mup_depths` | `tables/mup_probes/depths.tex` | script | `for_paper/mup_depths_tex.py` | 93 (1.2 MB) |  |
| `fig:a_arch_spread` | `figures/new/a_arch_spread.pdf` | script | `for_paper/design/fig_arch_spread.py` | 61 (16.0 MB) |  |
| `fig:a_arch_spread_nine` | `figures/new/a_arch_spread_nine.pdf` | script | `for_paper/design/fig_arch_spread.py` | 61 (16.0 MB) |  |
| `fig:a_arc_readout` | `figures/new/a_arc_readout.pdf` | script | `for_paper/design/fig_arch_spread.py` | 61 (16.0 MB) |  |
| `fig:efficiency` | `figures/new/b_efficiency.pdf` | script | `for_paper/design/fig_efficiency.py` | 19 (0.3 MB) |  |
| `fig:behavior_evals` | `figures/new/behavior_evals.pdf` | script | `for_paper/design/fig_behavior_evals.py` | 4 (87 kB) |  |
| `fig:c_drift` | `figures/new/c_drift.pdf` | script | `for_paper/design/c_drift_figure.py` | 600 (116.4 MB) |  |
| `tab:c_drift` | `app/new/c_drift_table.tex` | script | `for_paper/design/c_drift_figure.py` | 600 (116.4 MB) |  |
| `fig:direction_depth` | `figures/new/direction_depth.pdf` | script | `for_paper/design/fig_stability.py` | 27 (0.8 MB) |  |
| `fig:d_cot_trace` | `figures/new/d_cot_trace.pdf` | script | `for_paper/design/fig_d_cot_trace.py` | 4 (0.3 MB) |  |
| `fig:prefix_context_metrics` | `figures/new/prefix_context_metrics.pdf` | script | `for_paper/design/fig_prefix_context.py` | 30 (0.2 MB) |  |
| `fig:prefix_context_arch` | `figures/new/prefix_context_arch.pdf` | script | `for_paper/design/fig_prefix_context.py` | 30 (0.2 MB) |  |
| `fig:prefix_context_transfer` | `figures/new/prefix_context_transfer.pdf` | script | `for_paper/design/fig_prefix_context.py` | 30 (0.2 MB) |  |
| `fig:olmo_geometry` | `figures/olmo_stages/olmo_geometry.pdf` | script | `for_paper/olmo_geometry/make_olmo_geometry.py` | 42 (29.5 MB) |  |
| `fig:olmo_steer` | `figures/olmo_stages/olmo_steer.pdf` | script | `scripts/olmo_steer_figure.py` | 4 (0.1 MB) |  |
| `tab:steering_olmo_stages` | `tables/steering/olmo_stages.tex` | script | `scripts/olmo_steer_figure.py` | 4 (0.1 MB) |  |
| `fig:steering_dose` | `figures/results/steering_models.pdf` | script | `for_paper/design/fig_steering_models.py` | 83 (0.9 MB) |  |
| `tab:evals` | `tables/behavior_evals/compact.tex` | script | `scripts/behavior_evals_tables.py` | 5 (0.3 MB) |  |
| `tab:evals_e8` | `tables/behavior_evals/e8.tex` | script | `scripts/pressure_eval_table.py` | 4 (0.2 MB) |  |
| `tab:steering_sites` | `tables/steering/sites.tex` | script | `for_paper/rebuild/steering_sites/make.py` | 4 (0.1 MB) |  |
| `tab:steering_protocol` | `tables/steering/protocol.tex` | script | `for_paper/rebuild/steering_tables/make.py` | 108 (0.9 MB) |  |
| `tab:steering_tests` | `tables/steering/tests.tex` | script | `for_paper/rebuild/steering_tables/make.py` | 108 (0.9 MB) |  |
| `tab:steering_questions` | `tables/steering/questions.tex` | script | `scripts/question_count_table.py` | 6 (0.2 MB) |  |
| `tab:steering_secondary` | `tables/steering/secondary.tex` | script | `for_paper/rebuild/steering_tables/make.py` | 108 (0.9 MB) |  |
| `tab:steering_ablation` | `tables/steering/ablation.tex` | script | `for_paper/rebuild/steering_ablation_scale/make.py` | 270 (26.9 MB) |  |
| `tab:steering_scale` | `tables/steering/scale.tex` | script | `for_paper/rebuild/steering_ablation_scale/make.py` | 270 (26.9 MB) |  |
| `tab:prefix_context` | `tables/prefix_context/quality.tex` | script | `scripts/prefix_context_tables.py` | 22 (0.2 MB) |  |
| `tab:prefix_context_transfer` | `tables/prefix_context/multi_turn.tex` | script | `scripts/prefix_context_tables.py` | 22 (0.2 MB) |  |
| `tab:prefix_context_agents` | `tables/prefix_context/agents.tex` | script | `scripts/prefix_context_tables.py` | 22 (0.2 MB) |  |
| `tab:judge_system_prompt` | `tables/results/judge_system_prompt.tex` | script | `scripts/compare_safety_judges.py` | 4 (23 kB) |  |
