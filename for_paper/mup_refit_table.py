"""Table tab:mup_refit: the stakes probe refitted with the Models Under Pressure training prompts.

Reads out/mup_train/refit_mapped/vs_probes.csv and summary.csv (written by
scripts/mup_train_refit.py with stakes_score/mup_refit.py). The prompts enter at their own 1-10
ratings mapped to our levels. Rows per test set: the paper's probe, the probe refitted with their
prompts added, the probe fitted on their prompts alone, and their attention probe on normalized
inputs (mean over three seeds). The last block is the ladder Spearman correlation.

Run:  PYTHONPATH=$PWD uv run -q --no-project --with pandas python for_paper/mup_refit_table.py OUT.tex
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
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
    ("base", "\\quad Stakes probe (ours)"),
    ("base+mup_mapped", "\\quad\\quad with their training set"),
    ("mup_mapped_only", "\\quad\\quad on their training set alone"),
]


def row(label: str, values: list[float], best: list[float] | None = None) -> str:
    cells = [
        f"\\best{{{v:.3f}}}" if best is not None and abs(v - best[i]) < 1e-12 else f"{v:.3f}"
        for i, v in enumerate(values)
    ]
    mean = sum(values) / len(values)
    return f"{label} & " + " & ".join(cells) + f" & {mean:.3f} \\\\"


def main(out: str) -> None:
    v = pd.read_csv(DIR / "vs_probes.csv")
    s = pd.read_csv(DIR / "summary.csv")
    assert sorted(v.model.unique()) == sorted(MODELS) and sorted(s.model.unique()) == sorted(MODELS)
    assert set(v.condition) == {c for c, _ in CONDITIONS} and (v.auroc - v.check_auroc).abs().max() < 1e-9
    order = list(MODELS)
    lines = [
        "\\providecommand{\\tabband}{}",
        "\\providecommand{\\best}[1]{\\textbf{#1}}",
        "\\begin{widetable}",
        "\\centering",
        "\\caption{%",
        "    \\textbf{Adding their training set to ours raises the AUROC on their test set and changes little elsewhere.}",
        "    Their training prompts enter at their own ratings mapped to our levels.",
        "    Their attention probe reads normalized inputs and is a mean over three seeds (Table~\\ref{tab:mup_auroc_norm}).",
        "    Bold marks the highest of our three fits in each model.",
        "    The last block is the Spearman correlation on the severity ladders.%",
        "}",
        "\\label{tab:mup_refit}",
        "\\small",
        "\\setlength{\\tabcolsep}{3.5pt}",
        "\\begin{adjustbox}{max width=\\linewidth}",
        "\\begin{tabular}{@{}lcccccccccc@{}}",
        "\\toprule",
        " & " + " & ".join(MODELS.values()) + " & Mean \\\\",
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
        lines.append(row("\\quad Their attention probe", att))
        lines.append("\\addlinespace")
    lad = s.pivot_table(index="condition", columns="model", values="ladder_rho")[order]
    best = lad.max(axis=0).tolist()
    lines.append("\\tabband\\multicolumn{11}{@{}l}{\\emph{Severity ladders, Spearman $\\rho$}} \\\\")
    for cond, label in CONDITIONS:
        lines.append(row(label, lad.loc[cond].tolist(), best))
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{adjustbox}", "\\end{widetable}", ""]
    Path(out).write_text("\n".join(lines))
    print(out)


if __name__ == "__main__":
    main(sys.argv[1])
