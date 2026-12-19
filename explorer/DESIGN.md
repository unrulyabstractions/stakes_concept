# Stakes explorer: design

The explorer is a static site that lets a reader browse every result of the stakes paper.
It runs with no server. It opens from a local folder by double-clicking `index.html`, and the same folder deploys as-is to a Hugging Face static Space or to GitHub Pages.

## Stack and layout

```
explorer/
  index.html          one page, a top bar of views, hash routing (#geometry?model=Gemma)
  style.css           theme tokens from for_paper/design/theme.py as CSS variables
  app/
    main.js           router, lazy data loader, shared model picker, tooltips
    theme.js          LEVELS ramp, greys, ACCENT, SERIES, plot layout defaults
    views/*.js        one file per view below
  data/               written only by export.py (see "Data files")
  figures/            PNG renders of the six headline figures
  export.py           reads out/ and for_paper/cache read-only, writes data/ and figures/
  README.md           how to rebuild data and deploy; HF Space front matter (sdk: static)
```

- Vanilla JS with ES modules, no build step. Plotly (one pinned CDN script, `plotly-basic` plus `scattergl`) draws every chart.
- **Data loads as script files, not fetched JSON.** Browsers block `fetch()` on `file://`, so `export.py` writes each file as `data/<name>.js` holding `STAKES.put("<name>", {...})`. The loader injects a `<script>` tag on first use and caches the result. This works from a local folder, on HF Spaces and on GitHub Pages.
- Each view loads only its own files. The first paint loads under 1 MB.

## Visual language

- Stakes level uses the `LEVELS` ramp, sand to oxblood, always with the level name or short name beside it (VL, L, ML, MH, H, VH, C). A level is never named by colour alone.
- Models are quiet grey `CONTEXT` lines or points. The picked model wears `ACCENT`. Nine models never get nine colours: when every model must be read, models are rows in the fixed order `MODELS`.
- Up to three extra series use `SERIES` (accent, teal, ochre), never beside the ramp. Gain and loss use `GAIN` and `LOSS` with a grey midpoint.
- Text wears ink tokens only. White canvas, one baseline, hairline grid on the value axis, Helvetica Neue with a system sans fallback.
- Short model names everywhere (Gemma, Qwen3.8). Full names in tooltips and tables.
- Plain short labels. Every technical term carries a dotted underline and a one-line tooltip from a single glossary in `main.js`: stakes score, level, BCPC, centroid, principal curve, arc length, AUROC, TPR at 1% FPR, Spearman rho, readout direction, dose, matched and random controls, caution rating, self-rated stakes.

## Views

### 1. Overview
One card per result, in the paper's order. Each card holds the claim in one sentence, the headline figure as a PNG, two or three key numbers, and a link to the view that lets the reader explore it.

| Card | Claim | Figure | Opens |
|---|---|---|---|
| R1 | Stakes are ordered along a one-dimensional manifold | cross_model/headline | Geometry |
| R2 | In Olmo 3 the ordering appears during pretraining, and post-training keeps and sharpens it | olmo_stages/olmo_stages | Training and size |
| R3 | Coarse labels suffice, and the helper models matter little | main_plots/robustness | Robustness |
| R4 | The stakes score tracks real stakes and transfers beyond our prompts | main_plots/shuffled, situated_context_thirst | Controlled sets, External sets |
| R5 | Outside their training distribution, the stakes probe roughly matches dedicated probes and suits triage | main_plots/mup_probes | External sets, Behavior and triage |
| R6 | The stakes score predicts caution in chat, and steering raises caution | main_plots/behavior, headline_steering | Steering, Behavior and triage |

A short "How to read this" strip explains the stakes level ramp once.

### 2. Geometry
- Model picker (14 models: the nine main models and five Qwen3.5 sizes).
- Main panel: prompts as points in BCPC1 against BCPC2, coloured by level, with the seven centroids as large ringed dots labelled VL to C and the principal curve drawn through them. An axis picker switches to BCPC1-3 or BCPC2-3.
- Side panel: the seven centroids in arc-length order, a mini plot of arc length by level, and shape numbers (levels in order, turning angle, bend, Guttman R squared) from the curve shape table.
- Toggle "Compare models": a small multiple of all nine models with points hidden and only centroids and curves shown. A second toggle shows the cross-model aligned shapes (each model's centroids after Procrustes alignment to the shared mean shape) on one plot, each model grey with the picked one in accent, plus the per-model fit to the mean shape.
- Hovering a point shows the prompt, its task, register and level. Clicking opens it in the Prompt browser.

### 3. Prompt browser
- Search box over task and prompt text. Filters: domain, subdomain, register, template, level, and "models disagree" (spread of scores across models above a threshold).
- Left: task list (372 tasks) with domain, level and mean score. Right: the task's prompts (about 63 each) as rows with each model's score as a small dot strip on a shared 0 to 1 axis, the label level as a ramp chip, and the predicted level per model on hover.
- A task card shows the task's metadata from the task table (domain, scope, reversibility, urgency, and the rest) in plain words.
- Scores are in-sample for prompts the probe was fit on; the tooltip says so.

### 4. Controlled sets
One tab per set: severity ladders (savings and others), length, verb, context, role swap, composition, non-monotonic, null, calibration, situated context.
- Ladders: small multiples, one per ladder family, score on y against the rung on x, models as thin grey lines with the picked model in accent, and each rung's text in the hover.
- Length: score against padding words, split by pad position. Verb: score by verb with the eta squared value. Role swap: paired dot plot (same task, roles swapped). Composition: the combined score against its parts. Non-monotonic: score along the rung with the expected peak marked.
- Situated context: the thirst-style ladders as rows of settings with each model's score, the control rows greyed.
- Every prompt text shown here is ours.

### 5. External sets
- Set picker: Models Under Pressure, Anthropic HH, Aya red teaming, mental health. Models Under Pressure and its variants show ids only, never text.
- Panel a: score distribution by label (high or low stakes) for the picked model, as two mirrored histograms.
- Panel b: AUROC per model as a dot plot, models as rows, with TPR at 1% FPR beside it.
- Panel c: our probe against the dedicated probes of McKenzie et al. (mean and last-token), per set, as paired dots.
- Hover on a histogram bin lists the ids in it.

### 6. Training and size
- Olmo stages: ladder rho, external AUROC and levels-in-order along the checkpoints (pretraining steps, midtraining, SFT, DPO, final), with stage shading. Picking a checkpoint shows its centroids and curve in BCPC1-2 next to the final Instruct model, and its curve shape numbers.
- Qwen3.5 sizes: the same metrics against parameter count (0.8B to 27B) on a log axis, with each size's centroid shape as a thumbnail. The shuffled-label results sit as a grey band.

### 7. Steering
- Pickers: model, prompt set (ambiguous requests or situated context), prompt.
- Three columns of replies: steered down (minus the dose), unsteered, steered up (plus the dose). The dose is the largest one the model was run at on both sides; a dose picker offers the others. Each column shows the reply (cut at 2,500 characters with a "more" toggle where the full text is kept), the judge's caution rating, and the model's self-rated stakes from the ask step.
- Below: dose-response for the picked model. Caution and self-rated stakes against dose for the readout direction, with matched and random directions as grey lines, and the test result (slope, difference from controls, p after Holm correction) in a small table.
- A summary strip across all models: which models' readout direction beats both controls.
- Only our ambiguous_requests and situated_context prompts are shown. The harmless set (CoCoNot) is not exported.

### 8. Behavior and triage
- Chat caution: caution rating against stakes score, binned, per set, models as grey lines with the picked model in accent. External sets (XSTest, OR-Bench, CoCoNot, Models Under Pressure) are by id only. Our sets show prompt and reply.
- Agent actions: AUROC of the score for unsafe actions per model and set (Agent-SafetyBench, ToolEmu, R-Judge), with the per-turn variants and their tests. Ids only.
- Triage: recall against review budget for our probe and the comparators, per test set and model, with recall at 1% and 10% budget marked.

### 9. Robustness and method
- Rubric variants: external AUROC and ladder rho per rubric cell, per model.
- Generator and judge ablation: a matrix of external AUROC by writer and labeler.
- Method ablation: the five method families as a dot plot per model.
- Layer sweep: ladder rho and AUROC against relative depth, models as grey lines, the read layer marked. Token positions: the same against position.

## Data files

Sizes are estimates from the source files; `export.py` prints the real sizes and fails if the folder passes 50 MB.

| File | Contents | Source | Size |
|---|---|---|---|
| `meta.js` | models, short and full names, levels, glossary, set names, file index | theme.py, code | 10 KB |
| `overview.js` | the six cards: claim, key numbers, figure path | paper results, result CSVs | 10 KB |
| `tasks.js` | 372 tasks with domain, subdomain and the other metadata columns | stakes_score/corpora/training/data/tasks.csv | 150 KB |
| `prompts.js` | 23,430 prompts: text, task index, register, template, level | for_paper/cache/*/ordinal/training.parquet | 3.8 MB |
| `scores.js` | stakes score per prompt for 14 models, columnar, 3 decimals | same | 2.0 MB |
| `geometry/<model>.js` (x14) | BCPC1 to BCPC3 and arc length per prompt, 2 decimals; centroids; curve sampled at 100 points | for_paper/cache/*/bcpc | 0.6 MB each, 8.5 MB |
| `shape.js` | curve shape table for the nine models, aligned centroids, mean shape | out/olmo_stages/curve_shape, out/cross_model_registration/shape_correspondence_free | 100 KB |
| `controlled.js` | 12 controlled sets: our prompt text and metadata once, scores per model | for_paper/cache/*/ordinal/inference, severity and situated sets | 1.5 MB |
| `external.js` | ids, labels and scores per model for the four external sets; AUROC table; dedicated probe table | cache inference parquets, out/mup_probes/paper/summary.csv, out/results/table.csv | 1.5 MB |
| `olmo.js` | stage table, shape by checkpoint, centroids and curve per checkpoint, 3,000 sampled prompts per checkpoint | out/olmo_stages | 1.0 MB |
| `qwen.js` | size metrics, shuffled band | out/qwen_sizes | 30 KB |
| `steering_summary.js` | by-dose means and tests for caution and self-rated stakes, all models and directions | out/behavior/steering/all, out/steer_scale | 500 KB |
| `steering/<model>.js` (x8) | our two sets: prompt, reply per readout dose and unsteered, caution rating, self-rated stakes | out/behavior/steering/all/test, ask | 15 MB in all |
| `behavior.js` | chat caution by score bin per set and model; agent AUROC and tests | out/behavior/chat, out/agent_turns | 1.0 MB |
| `triage.js` | recall against budget at 100 budget points, metrics | out/triage | 600 KB |
| `robustness.js` | rubric cells, generator and judge matrix, method ablation, layer and position sweeps | out/rubric_variants/stats, out/results, out/ablations, out/sweeps, out/layer_sweep, out/token_positions | 1.0 MB |
| `figures/*.png` (x8) | headline figures at 150 dpi | paper figures PDFs via pdftoppm | 2 MB |
| **Total** | | | **about 39 MB** |

If the total passes 50 MB, the geometry files drop to a stratified sample of 8,000 prompts per model (same ids in every model, every level kept), which cuts them to 3 MB.

## What is never exported

- Text from other groups' datasets: Models Under Pressure and its Anthropic HH, Aya and mental-health variants, CoCoNot (including the steering "harmless" set), XSTest, OR-Bench, Agent-SafetyBench, ToolEmu, R-Judge, WildChat. These sets appear as ids, labels and scores only. `export.py` drops every text column of these sets by an allow-list of columns, not a block-list.
- Model replies to those prompts.
- Anything under `out/human_ratings`.
- `export.py` ends with a check that scans every written file for any string of 40 or more characters found in those sources, and fails if one is found.

## Export rules

- `export.py` opens `out/` and `for_paper/cache` read-only and writes only inside `explorer/data` and `explorer/figures`.
- It records each source path, size and modification time in `data/manifest.js`, so the site can show where each number came from and a rerun can tell what changed.
- It makes no network calls and no paid calls.

## Open points for the build

- The prompt scores in `ordinal/training.parquet` are in-sample. If held-out task scores exist for all 14 models, the browser shows those instead.
- Gemma was steered at plus and minus 0.05 and 0.1, the others at 0.1 and 0.2, and Muse only at 0 and plus 0.2. The steering view picks the largest dose run on both sides and says when one side is missing.
