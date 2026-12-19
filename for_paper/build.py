"""Build all paper-ready diagrams, redesigned empirical paper figures, and new-work plots.

Usage (from the repository root):
    .venv/bin/python -m for_paper.build                         # build everything available
    .venv/bin/python -m for_paper.build --only paper diagrams   # rebuild all 13 main/appendix paper figs
    .venv/bin/python -m for_paper.build --only paper diagrams --sync   # also sync into papers/stakes/figures/
"""

from __future__ import annotations

import argparse
import pathlib

from .diagrams import build_dataset_structure, build_pipeline_overview
from .paper_figs import (
    build_arc_length_readout_histograms,
    build_bcpc_geometry,
    build_bcpc_refined_stakes_box,
    build_context_results,
    build_length,
    build_mup_stakes_rating_box,
    build_nonmonotonic,
    build_role_swap,
    build_severity_ladders_savings,
    build_situated_context_thirst,
    build_verb,
)
from .style import DEFAULT_OUT_DIR, PAPER_FIGURES_DIR, sync_to_paper

ALL_GROUPS = ("diagrams", "paper", "models", "ablations", "sweeps", "looped", "cot", "behavior")
# for_paper/plots (the new-work plots) is not in git; only these groups need it.
PLOT_GROUPS = ("models", "ablations", "sweeps", "looped", "cot", "behavior")


def _rel_to_out(path: pathlib.Path, out_dir: pathlib.Path) -> str:
    return path.relative_to(out_dir).as_posix()


def build_all(
    out_dir: pathlib.Path = DEFAULT_OUT_DIR,
    only: tuple[str, ...] = ALL_GROUPS,
) -> tuple[list[tuple[pathlib.Path, str]], list[str]]:
    built: list[tuple[pathlib.Path, str]] = []
    skipped: list[str] = []

    def _record(result: pathlib.Path | list[pathlib.Path] | None, label: str):
        items = [result] if isinstance(result, pathlib.Path) else (result or [])
        if not items:
            skipped.append(label)
            return
        for p in items:
            built.append((p, _rel_to_out(p, out_dir)))

    if "diagrams" in only:
        _record(build_pipeline_overview(out_dir), "diagrams/pipeline_overview")
        _record(build_dataset_structure(out_dir), "diagrams/dataset_structure")

    if "paper" in only:
        _record(build_situated_context_thirst(out_dir=out_dir), "paper/situated_context_thirst")
        _record(build_bcpc_geometry(out_dir=out_dir), "paper/bcpc_geometry")
        _record(build_bcpc_refined_stakes_box(out_dir=out_dir), "paper/bcpc_refined_stakes_box")
        _record(build_arc_length_readout_histograms(out_dir=out_dir), "paper/arc_length_readout_histograms")
        _record(build_severity_ladders_savings(out_dir=out_dir), "paper/severity_ladders_savings")
        _record(build_length(out_dir=out_dir), "paper/length")
        _record(build_verb(out_dir=out_dir), "paper/verb")
        _record(build_nonmonotonic(out_dir=out_dir), "paper/nonmonotonic")
        _record(build_role_swap(out_dir=out_dir), "paper/role_swap")
        _record(build_context_results(out_dir=out_dir), "paper/context_results")
        _record(build_mup_stakes_rating_box(out_dir=out_dir), "paper/mup_stakes_rating_box")

    if any(g in only for g in PLOT_GROUPS):
        from .plots import (
            build_ablation_details,
            build_behavior_agent,
            build_behavior_chat,
            build_cot_analysis,
            build_generator_judge,
            build_layer_sweep,
            build_looped_model,
            build_method_ablations,
            build_position_sweep,
            build_target_models,
        )

    if "models" in only:
        _record(build_target_models(out_dir=out_dir), "models/target_models")

    if "ablations" in only:
        _record(build_method_ablations(out_dir=out_dir), "ablations/method_ablations")
        _record(build_ablation_details(out_dir=out_dir), "ablations/ablation_details")
        _record(build_generator_judge(out_dir=out_dir), "ablations/generator_judge")

    if "sweeps" in only:
        _record(build_layer_sweep(out_dir=out_dir), "sweeps/layer_sweep")
        _record(build_position_sweep(out_dir=out_dir), "sweeps/position_sweep")

    if "looped" in only:
        _record(build_looped_model(out_dir=out_dir), "sweeps/looped_inkling")

    if "cot" in only:
        _record(build_cot_analysis(out_dir=out_dir), "cot/cot_analysis")

    if "behavior" in only:
        _record(build_behavior_chat(out_dir=out_dir), "behavior/e1_chat")
        _record(build_behavior_agent(out_dir=out_dir), "behavior/e2_agent")

    return built, skipped


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate paper-grade figures for Bent but Linear.")
    parser.add_argument(
        "--out-dir",
        type=pathlib.Path,
        default=DEFAULT_OUT_DIR,
        help="Output directory for generated PDFs/SVGs (default: for_paper/out).",
    )
    parser.add_argument(
        "--only",
        nargs="+",
        choices=ALL_GROUPS,
        default=list(ALL_GROUPS),
        help="Subset of figure groups to build.",
    )
    parser.add_argument(
        "--sync",
        action="store_true",
        help=f"Copy generated figures into {PAPER_FIGURES_DIR} in place.",
    )
    parser.add_argument(
        "--paper-figures-dir",
        type=pathlib.Path,
        default=PAPER_FIGURES_DIR,
        help="Target paper figures directory when --sync is set.",
    )
    args = parser.parse_args(argv)

    built, skipped = build_all(out_dir=args.out_dir, only=tuple(args.only))
    for src, rel in built:
        print(f"  built    {src}  ->  ({rel})")
    for lbl in skipped:
        print(f"  waiting  {lbl}  (no source data yet)")

    if args.sync and built:
        sync_to_paper(built, args.paper_figures_dir)
        print(f"Synced {len(built)} figure(s) to {args.paper_figures_dir}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
