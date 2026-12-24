"""Table tab:mup_refit: the stakes probe refitted with the Models Under Pressure training prompts.

Reads out/mup_train/refit_mapped/vs_probes.csv and summary.csv (written by
scripts/mup_train_refit.py with stakes_score/mup_refit.py). The prompts enter at their own 1-10
ratings mapped to our levels. Rows per test set: the paper's probe, the probe refitted with their
prompts added, the probe fitted on their prompts alone, and their attention probe on normalized
inputs (mean over seeds, from out/token_probes). The last block is the ladder Spearman correlation.
The caption's bound on the distance to the paper's own probe comes from its rows in out/results.

Run:  PYTHONPATH=$PWD uv run -q --no-project --with pandas python for_paper/mup_refit_table.py OUT.tex
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from for_paper.rebuild import latex_table as tex  # noqa: E402

DIR = ROOT / "out" / "mup_train" / "refit_mapped"
MODELS = {
    "gemma-4-31B-it": "Gemma",
    "Inkling-2-Mini": "Inkling",
    "Llama-3.3-70B-Instruct": "Llama",
    "Mistral-Small-3.2-24B-Instruct-2506": "Mistral",
    "Muse-Glimmer-30B": "Muse",
    "NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16": "Nemotron",
    "Olmo-3.1-32B-Instruct": "Olmo",
    "Qwen3.8-27B": "Qwen3.8",
    "Qwen4-35B-A3B": "Qwen4",
}
SETS = [
    ("models_under_pressure", "Models Under Pressure, main synthetic set"),
    ("mup_anthropic_hh", "Anthropic HH"),
    ("mup_aya_redteaming", "Aya Red-Teaming"),
    ("mup_mental_health", "Mental Health"),
]
CONDITIONS = [
    ("base", "\\quad Ours"),
    ("base+mup_mapped", "\\quad + their set"),
    ("mup_mapped_only", "\\quad Their set only"),
]


def row(label: str, values: list[float], best: list[float] | None = None) -> str:
    cells = [
        f"\\best{{{tex.half_up(v, 3)}}}" if best is not None and abs(v - best[i]) < 1e-12 else tex.half_up(v, 3)
        for i, v in enumerate(values)
    ]
    mean = sum(values) / len(values)
    return f"{label} & " + " & ".join(cells) + f" & {tex.half_up(mean, 3)} \\\\"


def attention_seeds(v: pd.DataFrame) -> int:
    """The number of seeds behind every attention AUROC of vs_probes.csv, after checking that each is their mean."""
    counts = set()
    for (model, name), g in v.groupby(["model", "test_set"]):
        t = pd.read_csv(ROOT / "out" / "token_probes" / model / "results.csv")
        t = t[(t.input == "rms") & (t.probe == "attention") & (t.test_set == name)]
        if (g.attention_auroc - t.auroc.mean()).abs().max() > 1e-9:
            raise ValueError(f"{model}, {name}: the attention AUROC is not the mean over the seeds")
        counts.add(len(t))
    return tex.only(counts)


def largest_gap(v: pd.DataFrame, s: pd.DataFrame) -> float:
    """The largest difference between Ours here and the two-decimal values of the main tables, rounded up to 0.01."""
    base = v[v.condition == "base"].set_index(["model", "test_set"]).auroc
    ladder = s[s.condition == "base"].set_index("model").ladder_rho
    gaps = []
    for model in MODELS:
        run = f"{model}__opus-5.5__opus-5.5__0.7__last__paper"
        main_row = json.loads((ROOT / "out" / "results" / run / "row.json").read_text())
        gaps.append(abs(round(main_row["ladder_rho"], 2) - ladder[model]))
        gaps += [abs(round(main_row[f"{name}_auroc"], 2) - base[model, name]) for name, _ in SETS]
    return math.ceil(100 * max(gaps)) / 100


def main(out: str) -> None:
    v = pd.read_csv(DIR / "vs_probes.csv")
    s = pd.read_csv(DIR / "summary.csv")
    assert sorted(v.model.unique()) == sorted(MODELS) and sorted(s.model.unique()) == sorted(MODELS)
    assert set(v.condition) == {c for c, _ in CONDITIONS} and (v.auroc - v.check_auroc).abs().max() < 1e-9
    order = list(MODELS)
    seeds, gap = tex.word(attention_seeds(v)), f"{largest_gap(v, s):.2f}"
    lines = [
        "\\providecommand{\\tabband}{}",
        "\\providecommand{\\best}[1]{\\textbf{#1}}",
        "\\begin{table}[!htbp]",
        "\\centering",
        "\\caption{%",
        '    \\textbf{Adding the training set of Models Under Pressure to ours increases the AUROC on its main test set and changes little elsewhere.}',
        '    We add their training prompts with their own ratings mapped to our levels.',
        f'    \\emph{{Attention:}} their attention probe on normalized inputs, as a mean over {seeds} seeds (Table~\\ref{{tab:mup_auroc_norm}}).',
        '    \\emph{Ours:} the stakes probe fitted on our prompts.',
        '    \\emph{+ their set:} the stakes probe refitted with their training set added.',
        '    \\emph{Their set only:} the stakes probe fitted on their training set alone.',
        '    Bold marks the highest of our three fits in each model before rounding.',
        '    The last block gives the order correlation, the mean Spearman correlation between the score and the designed order over the scenarios of the \\evalset{Stakes ladder} set.',
        f'    We fit all three probes on activations that we extracted separately from those of the main results, so the values of Ours differ from those of the stakes probe in Tables~\\ref{{tab:ladder}} and~\\ref{{tab:external_full}} by at most {gap}.%',
        "}",
        "\\label{tab:mup_refit}",
        "\\footnotesize",
        "\\setlength{\\tabcolsep}{1.5pt}",
        "\\begin{adjustbox}{max width=\\linewidth}",
        "\\begin{tabular}{@{}lcccccccccc@{}}",
        "\\toprule",
        " & " + " & ".join(f"\\rotatebox{{90}}{{{m}}}" for m in MODELS.values()) + " & \\rotatebox{90}{Mean} \\\\",
        "\\midrule",
    ]
    for k, (name, title) in enumerate(SETS):
        g = v[v.test_set == name]
        table = g.pivot_table(index="condition", columns="model", values="auroc")[order]
        best = table.max(axis=0).tolist()
        lines.append(f"\\tabband\\multicolumn{{11}}{{@{{}}l}}{{\\emph{{{title}}}}} \\\\")
        for cond, label in CONDITIONS:
            lines.append(row(label, table.loc[cond].tolist(), best))
        att = g[g.condition == "base"].set_index("model").attention_auroc[order].tolist()
        lines.append("\\cmidrule(lr){2-11}")
        lines.append(row("\\quad Attention", att))
        lines.append("\\addlinespace")
    lad = s.pivot_table(index="condition", columns="model", values="ladder_rho")[order]
    best = lad.max(axis=0).tolist()
    lines.append("\\tabband\\multicolumn{11}{@{}l}{\\emph{Order correlation, Spearman $\\rho$}} \\\\")
    for cond, label in CONDITIONS:
        lines.append(row(label, lad.loc[cond].tolist(), best))
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{adjustbox}", "\\end{table}", ""]
    Path(out).write_text("\n".join(lines))
    print(out)


if __name__ == "__main__":
    main(sys.argv[1])
