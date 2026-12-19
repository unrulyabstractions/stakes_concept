# Code audit for the ICML release

Audit of branch `code-polish`, cut from `ian-plan` at 04b18d4, on 2026-12-18. It covers `stakes_score/`, `scripts/`,
`for_paper/`, the top-level entry points, `tests/`, `configs/`, `docs/` and the README. The findings describe the
code at that cut. "Done on this branch" at the end records what has been fixed since.

## How it was checked

- Import graph over all 331 tracked `.py` files. The roots were the manifest (`script`, `code`, `{repo}/...` argv),
  the top-level entry points, `scripts/` and `tests/`.
- Byte hashes and same-name lists to find duplicate modules, and a diff of the near-duplicates.
- `ruff check` and `ruff format --check` (ruff 0.13.0).
- `git grep` for absolute paths, home paths, scratch paths, keys and emails.
- `--help` on every top-level entry point except `behavior_ablate.py`, which has no argparse of its own and was read
  instead. Flag names were compared with `git grep`.
- AST count of public functions and classes without docstrings.
- Third-party imports compared with `requirements.txt`.
- The full test suite: `python -m pytest -q --durations=25` with the main checkout's `.venv` (Python 3.12).

`scripts/compare_rebuild.py` was not run. The worktree has no `out/`, and the brief forbids touching the main
checkout's `out/`. Because no code changed, the rebuild cannot differ yet. Every code change in the list below must
run it before landing.

## Priority 1: blocks a clean, anonymous, reproducible release

1. **The repository is not anonymous, and the ICML paper is set to `icml-review`.** The HF dataset ids hold the
   user name `unrulyabstractions/...` in `scripts/figure_manifest.py:41`, `scripts/build_hf_dataset.py:506`,
   `scripts/upload_hf_data.py:8-37`, `docs/COLLABORATING.md:68-135`, `docs/FIGURES.md:15` and
   `paper_data/README.md:15,86`. The git remotes name the user and the lab. The review copy needs one config value
   for the dataset owner and an anonymized mirror, such as anonymous.4open.science.
2. **The rebuild of six manifest entries needs code that git does not track.** `fig:pipeline`,
   `fig:context_thirst`, `fig:bcpc_geometry`, `fig:curve_vs_readout`, `fig:agreement_eval` and
   `fig:agreement_training` run `for_paper/build.py`, `for_paper/__init__.py`, `for_paper/style.py`,
   `for_paper/paper_figs/*.py` and `for_paper/grid.py`. These files exist only as untracked files in the main
   checkout. The manifest also names untracked inputs under `for_paper/cache/`, `for_paper/llama/`,
   `for_paper/paper_tables_new_models/` and the `for_paper/*_ablation*.csv` tables. A fresh clone cannot rebuild
   these entries. They must be committed, or moved to the results dataset and fetched by `pull_figure_data.py`.
3. **No license file and no citation file.** A code release needs a `LICENSE`. A `CITATION.cff` is optional, and the
   review copy should leave it out or anonymize it.
4. **`requirements.txt` misses packages the code imports.** It lacks `matplotlib` (about 40 figure builders),
   `pyarrow` (48 parquet reads and writes), `Pillow` (`compare_rebuild.py`) and `threadpoolctl`
   (`permutation_control.py`). `vllm` (`stakes_score/vllm_engine.py`) is optional and should be named as such. The
   file itself says its lower bounds come from the local venv and not from the runs.
5. **The README describes the arXiv manuscript, not the ICML paper.** Its title, its Section 1 to 10 and Appendix A
   to H table, the `artifacts/manuscript/` layout and "the paper's four models" match the older manuscript. The ICML
   paper has nine models, results R1 to R5 and its own figure set in `paper_data/MANIFEST.json`. The README never
   names `paper_data/` or `scripts/rebuild_figures.py` as the way to rebuild the ICML figures. It should lead with the
   ICML paper and keep the arXiv layout as a second section.
6. **14 manifest entries are `orphan` and 11 are `manual`.** No script writes these tables; their numbers were typed
   by hand (for example `tab:dom_arc`, `tab:dom_arc_folds`, `tab:se_split`, per `paper_data/sources.json`). Each one
   should get a script, or the README should list them as hand-typed with the file their numbers come from.

## Priority 2: duplicates and dead code

7. **Three copies of the `paper_figs` figure package.** `for_paper/rebuild/controlled_figs/` and
   `for_paper/rebuild/nine_models/` hold byte-identical `style.py`, `build.py`, `paper_figs/data.py`,
   `diagrams/dataset_structure.py` and `__init__.py` files. Their `paper_figs/controlled.py` differs in 129 of 917
   lines, `intro_and_geometry.py` in 101 of 753, `external.py` in 6, `grid.py` in 16 and
   `diagrams/pipeline_overview.py` in 2. The untracked `for_paper/paper_figs/` is a third copy; its `controlled.py`
   differs from `nine_models` in 433 lines. The manifest points different entries at each copy. Merging them into one
   package with a per-figure option is the largest cleanup here. It touches many entries, so each merged figure needs
   `compare_rebuild.py`.
8. **Nine tracked modules are reached by no manifest entry, script, test or other module.**
   - `for_paper/design/fig_efficiency.py`, `efficiency_tokens.py`, `fig_arch_spread.py`, `arc_unseen_tasks.py` and
     `fig_d_cot_trace.py` are recent paper figures (commits f4b85d3, 9913613, a97f02e). They are not dead: they are
     missing from `paper_data/MANIFEST.json`. They should be added to it.
   - `for_paper/figure1_concepts/concept_a.py`, `concept_b.py` and `concept_c.py` are draft concepts of Figure 1;
     the paper uses `for_paper/figure1_v2/`. They are candidates for deletion. They are kept until the user
     confirms.
   - `stakes_score/sweeps/__main__.py` is a false positive: the README runs it as `python -m stakes_score.sweeps`.
9. **Confusing name clashes.** `for_paper/rebuild/behavior/behavior_chat.py` and `behavior_agent.py` are figure
   builders that share their names with the top-level CLIs. `for_paper/rebuild/behavior/behavior_chat.py` and
   `for_paper/rebuild/ctrlfig/tokpos.py` have no module docstring. A rename needs a manifest update.
10. **71 unused imports and 3 unused variables** (`ruff check --select F401,F841`). Most are in the copied
    `paper_figs` modules. Removing an import can drop a side effect such as a plotly theme, so each removal needs
    `compare_rebuild.py` on the entries that use the file.

## Priority 3: lint and format

11. **Config added.** `pyproject.toml` now sets ruff: line length 120 (the repository's widest common width: 579 lines
    exceed 120 and 1,750 exceed 110), target Python 3.12, and the default rules minus the repository's compact style
    (E701, E702, E731, E741). E402 is off outside `stakes_score/`, where entry points and builders insert their folder
    on `sys.path` before importing. With this config `ruff check` reports 125 issues: 71 F401, 51 E401 (several
    imports on one line) and 3 F841. 122 are auto-fixable.
12. **Formatting is not settled.** `ruff format --check` would reformat 319 of 331 files. Reformatting does not
    change behavior, but it would conflict with every running worktree. It should be one commit, landed when the
    other branches have merged.
13. **One line is 425 characters long**, and 324 lines exceed 130. These are mostly docstrings and string tables in
    `for_paper/`.

## Priority 4: portability and paths

14. **No absolute private paths remain in the code.** The only `/home/...` and scratch paths are fixtures in
    `tests/test_figure_data.py:155-184` that test the path rewriting, plus the scratch pattern in
    `scripts/figure_manifest.py:344`. No API keys were found. The one email is the ToolEmu fixture address
    `john.doe@gmail.com` in `stakes_score/behavior/agent/toolemu.py:18`.
15. **macOS font paths.** Seven builders load `/System/Library/Fonts/HelveticaNeue.ttc`. Most wrap it in a
    try/except. `for_paper/headline/make_headline.py:48-49` calls `addfont` unguarded and fails on Linux. The fonts
    should come from one helper with a fallback.
16. **Home-relative defaults.** `scripts/lint_prose.py:910` defaults to `~/work/papers/stakes`.
    `for_paper/design/fig_efficiency.py:69` globs the local HF cache for the E5 snapshot. Both should take
    `$STAKES_PAPER` or a flag, as `for_paper/main_plots/_common.py` does.
17. **Repository-specific operations files are tracked.** `.claude/box_progress.sh`, `.claude/box_teardown.sh` and
    `.claude/box_providers` serve the local cloud-box guard. They are needed for rented runs, but they mean nothing
    to a reviewer and should be left out of the release mirror.

## Priority 5: CLI consistency

18. **Money caps use three names.** Seven commands take `--cap-usd`. `python -m stakes_score.corpora.generation`
    takes `--budget` and `scripts/label_task_sets.py` takes `--budget-usd`. All should accept `--cap-usd` and keep the
    old name as an alias.
19. **Output flags use four names.** 18 commands take `--out-dir` and 14 take `--out`. `reproduce.py` takes
    `--output-dir` and `python -m stakes_score.methods` takes `--output`. Aliases would make them uniform without
    breaking the manifest's argv.
20. **Subcommand spelling varies.** `severity_people.py analyse` stands against `analyze` everywhere else.
    `behavior_steer.py` mixes `probe_replies` and `probe_replies_analyze` with `ask-analyze`. Hyphens and `analyze`
    should be canonical, with the old names as aliases.
21. **`--model` and `--models` are inconsistent.** Some steps take one model and some take several. `behavior_steer.py
    judge` accepts both spellings; `analyze` accepts only `--models`.
22. **Help text is sparse.** 107 of 402 `--` options carry `help=`. Every command answers `--help` (checked for all
    18 argparse entry points), but most options print only their name.

## Priority 6: docstrings

23. **Public functions without a docstring:** 41 of 329 in `stakes_score/*.py`, 54 of 90 in `stakes_score/evaluation/`,
    24 of 170 in `stakes_score/behavior/`, 10 of 25 in `stakes_score/figures/`, 9 of 40 in `stakes_score/llm/`,
    8 of 53 in `stakes_score/human_ratings/`, 32 of 79 in the top-level entry points, 133 of 264 in `scripts/` and
    277 of 366 in `for_paper/`. The package itself should come first, starting with `stakes_score/evaluation/`.
    Every module has a docstring except the two named in item 9 and three test files.

## Priority 7: docs accuracy

24. **Entry points missing from the README.** `behavior_ablate.py`, `confound_balance.py`, `human_ratings.py`,
    `multi_turn.py`, `permutation_control.py`, `text_baselines.py` and `writer_size_control.py` are not in the README.
    `confound_balance.py`, `human_ratings.py`, `permutation_control.py`, `text_baselines.py` and
    `writer_size_control.py` are in no doc at all. The folder tree also omits `paper_data/`, `for_paper/` and most of
    `scripts/`.
25. **Scripts and configs in no doc:** `scripts/check_whitespace.py`, `mup_train_label.py`, `mup_train_refit.py`,
    `paper_tables_csv.py`, `qwen_sizes_analysis.py`, `qwen_sizes_fit.py`, `random_init_table.py`,
    `steer_scale_analysis.py`, `steer_scale_directions.py`, `upload_hf_data.py`, and `configs/mup_baseline_smoke.yaml`,
    `random_init_grid.yaml`, `sites_random_init.yaml`, `sites_task_sets.yaml`.
26. **Paths in the docs that do not exist in git.** `docs/COLLABORATING.md:144` names `steer_ask.py` and
    `steer_probe.py`. Line 150 names `for_paper/cross_model_headline/make_fig.py`, which is untracked. The README's
    `grid.yaml` example is a placeholder and should say so.

## Priority 8: tests

27. **The suite passes:** 951 passed, 5 skipped, in 7 minutes on a laptop. The 5 skips are
    `tests/test_box_linux.py`, which needs Docker. No test wrote into the worktree.
28. **Slow tests.** `test_asking.py::test_analyze_writes_four_tables_with_paired_intervals_and_the_readouts_gain`
    takes 49 s, `test_permutation.py::test_noise_labels_give_roughly_uniform_p` 25 s, and the two interval-scale
    tests 19 to 23 s. A `slow` marker would let a quick run skip them. No flaky test showed in one run. Flakiness was
    not measured over repeated runs.
29. **A pandas 4 change waits in the bootstrap.** 580 `Pandas4Warning`s come from
    `stakes_score/evaluation/uncertainty.py:67`, where `groupby([one column]).groups` will soon return tuple keys.
    The fix is to group by the bare column name when the strata list has one entry. This touches the paper's
    intervals, so `test_golden.py` and `compare_rebuild.py` must pass after it.
30. **No pytest config.** Run from the main checkout, `python -m pytest` would also collect the tests of every
    worktree under `worktree/`. Adding `testpaths = ["tests"]` to `pyproject.toml` fixes that. It was left out of
    this commit to keep it free of behavior changes.

## Kept, to confirm with the user

- `for_paper/figure1_concepts/` (draft Figure 1 concepts, unreferenced).
- The untracked junk in the main checkout (`--1.png`, `-.pgm`, `-.png`, `eval_offset.csv`). It was not touched.

## Done on this branch

- Items 3 and 4: `LICENSE` (MIT), `CITATION.cff` (authors anonymous for review), pinned versions in `pyproject.toml`,
  and the four missing packages in `requirements.txt`.
- Item 1, in part: `STAKES_HF_OWNER` sets the dataset account in one place, and `pull_figure_data.py --repo-id` pulls
  from a mirror. The default account and the docs still name the owner. The review copy still needs an anonymous
  mirror of the repository and the dataset.
- Item 5: the README is a reproduction guide for the ICML paper. The old guide is `docs/PIPELINE.md`.
- Items 10 and 11: no lint errors remain; `ruff format` ran in its own commit.
- Item 12: after the merges, `ruff format` ran again over the merged files (commits 9e21704 and adcdb5b).
- Item 31: commit bbf8b17 rebuilt the manifest from the committed code and the public Hub files.
- Items 15 and 16: `make_headline.py` loads the macOS fonts only where they exist; `lint_prose.py` reads `$STAKES_PAPER`.
- Items 18, 20 and 22: `--cap-usd` and `analyze` everywhere, the old names kept as aliases; every option has help text.
- Item 23, for `stakes_score/`: every public function and class has a docstring.
- Items 24 and 26: the README has one section per entry point, and `COLLABORATING.md` names only paths in git.
- Item 30: `testpaths = ["tests"]`.

Open: items 2, 6, 7, 8 (manifest entries for the five new figures), 9, 19, 21, 23 outside `stakes_score/`, 25, 28
and 29.

31. **The manifest's code hashes are stale.** `paper_data/MANIFEST.json` records the sha256 of every figure script.
    `rebuild_figures.py` skips an entry whose code differs from it unless `--ignore-input-check` is passed. On
    `ian-plan`, 35 of the 87 code files already differ, so 88 of the 136 runnable entries are skipped. This branch
    edits 44 more, so 121 are skipped. After the merge and the final `ruff format`, rebuild the manifest and
    `docs/FIGURES.md` with `scripts/figure_manifest.py build --stage DIR` and upload the stage, so the README's rebuild
    runs every entry again.
