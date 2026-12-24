"""Fit the paper's readout and BCPC geometry on each Qwen3.5 size, as for_paper/fit_core_models.py does for the
paper's four models, and evaluate each size into out/results.

    python scripts/qwen_sizes_fit.py [Qwen3.5-0.8B ...]      # default: the group qwen35-sizes

Each size's every-block capture is found under out/boxes/*/files/workspace/stakes/out/sites_layers/<slug>/. The fit
reads block floor(0.7 L) at the last token and writes for_paper/cache/<slug>/ (bcpc/, ordinal/, ordinal/inference/).
Then evaluate.py's default configuration writes out/results/<slug>__opus-5.5__opus-5.5__0.7__last__paper/row.json.
A summary of both goes to out/qwen_sizes/summary.json.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from stakes_score import models  # noqa: E402
from stakes_score.config import load_config  # noqa: E402


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('names', nargs='*', help='model names, slugs or groups (default: qwen35-sizes)')
    names = parser.parse_args(argv).names or ['qwen35-sizes']
    from for_paper import fit_core_models as core
    import evaluate

    cfg = load_config(ROOT / 'config.yaml')
    summary = []
    for spec in models.select(names):
        src = core._find_sites_layers_dir(spec.slug)
        num_layers = json.loads((src / 'activations' / 'model.json').read_text())['num_layers']
        block = spec.layer_index(num_layers)
        models.REGISTRY[spec.slug] = dataclasses.replace(spec, layer=block)  # fit_one names the layer L<block>
        info = core.fit_one(spec.slug, spec.label, cfg.fit)
        code = evaluate.main(['--model', spec.slug, '--models-dir', str(src.parent)])
        if code:
            raise SystemExit(f'{spec.slug}: evaluate.py exited {code}, so row.json may be of an earlier run')
        row = json.loads(
            (ROOT / 'out' / 'results' / f'{spec.slug}__opus-5.5__opus-5.5__0.7__last__paper' / 'row.json').read_text()
        )
        summary.append(
            info
            | dict(
                num_layers=num_layers,
                block=block,
                source=str(src.relative_to(ROOT)),
                evaluate_exit=code,
                row_ladder_rho=row['ladder_rho'],
                row_mup_auroc=row['models_under_pressure_auroc'],
                row_errors=row['errors'],
            )
        )
    out = ROOT / 'out' / 'qwen_sizes' / 'summary.json'
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2) + '\n')
    print(f'wrote {out}')
    return 0 if all(s['evaluate_exit'] == 0 for s in summary) else 1


if __name__ == '__main__':
    raise SystemExit(main())
