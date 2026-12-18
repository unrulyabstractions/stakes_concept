"""Steering directions of the scale study: Qwen3.5 across size and Olmo 3 32B across training.

    python scripts/steer_scale_directions.py [SLUG ...]          # default: every model of MODELS

Each model's directions come from its own probe fit, as behavior_steer.py directions builds the paper's
(steering.directions): the readout is the probe weight on raw activations, the norm is the mean L2 norm of the
training activations, and the random directions are drawn with their covariance (CONTROLS of them; the grid
pairs each with a matched one of equal SD). The training activations are the captures of the size sweep (every
block, read at floor(0.7 L)) and of the Olmo stage study, found under the main checkout's out/boxes.
Files go to data/steering_scale/<slug>.npz, tracked, so a box gets them with the commit. The paper's files in
data/steering stay as they are: the final Olmo Instruct model has one there from another capture.

Each file is checked against the fit the size or stage study wrote: the cosine of the readout direction with
that fit's raw-space weight is printed and must be above MIN_COSINE.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

OUT = ROOT / 'data' / 'steering_scale'
CONTROLS = 2
MIN_COSINE = 0.999
CAPTURED = 'files/workspace/stakes/out'
# slug: (capture folder under out/boxes, the study's fit under the main checkout)
OLMO_BOXES = {'Olmo-3-1125-32B-stage1-step656000': 'vast-66557906',
              'Olmo-3-1125-32B-stage2-ingredient1-2-step23842': 'vast-66557906',
              'Olmo-3-1125-32B': 'vast-66557906',
              'Olmo-3.1-32B-Instruct-SFT': 'vast-66554423',
              'Olmo-3.1-32B-Instruct-DPO': 'vast-66554423',
              'Olmo-3.1-32B-Instruct': 'vast-66554423',
              'Olmo-3.1-32B-Think': 'vast-66554423'}
QWEN_SIZES = ('Qwen3.5-0.8B', 'Qwen3.5-2B', 'Qwen3.5-4B', 'Qwen3.5-9B', 'Qwen3.5-27B')


def sources(main):
    """{slug: (activation folder, reference ordinal/model.npz)} of every model of the study."""
    out = {}
    summary = {row['slug']: row for row in json.loads((main / 'out' / 'qwen_sizes' / 'summary.json').read_text())}
    for slug in QWEN_SIZES:
        out[slug] = (main / summary[slug]['source'], main / 'for_paper' / 'cache' / slug / 'ordinal' / 'model.npz')
    for slug, box in OLMO_BOXES.items():
        out[slug] = (main / 'out' / 'boxes' / box / CAPTURED / 'sites_olmo_stages' / slug,
                     main / 'out' / 'olmo_stages' / 'fits' / box / slug / 'ordinal' / 'model.npz')
    return out


MODELS = (*QWEN_SIZES, *OLMO_BOXES)


def cosine(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(a @ b / np.linalg.norm(a) / np.linalg.norm(b))


def build(slug, folder, reference, out_dir=OUT, controls=CONTROLS):
    """Write <out_dir>/<slug>.npz and return its check: cosine with the reference fit, norm, SD ratio."""
    from stakes_score.behavior.chat import steering
    from stakes_score.config import load_config
    from stakes_score.fitting import bcpc
    from stakes_score.runs import RunSpec

    bcpc.REQUIRE_ORDER = False      # as the stage study fitted its checkpoints
    arrays = steering.directions(RunSpec(slug), load_config(ROOT / 'config.yaml').fit, folder, n_random=controls)
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez(out_dir / f'{slug}.npz', **arrays)
    with np.load(reference) as fitted:
        weight = fitted['weight']
    names = list(arrays['names'])
    sd = arrays['sd']
    return dict(slug=slug, cosine_with_fit=cosine(arrays['vectors'][names.index('readout')], weight),
                norm=float(arrays['norm']), readout_sd=float(sd[names.index('readout')]),
                random_sd=[float(sd[i]) for i, n in enumerate(names) if n.startswith('random_')],
                names=names, dim=int(arrays['vectors'].shape[1]))


def main(argv=None) -> int:
    from scripts.box import registry

    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('names', nargs='*', help='model slugs (default: every model of MODELS)')
    names = parser.parse_args(argv).names or list(MODELS)
    found = sources(registry.main_checkout(ROOT))
    bad = 0
    for slug in names:
        folder, reference = found[slug]
        check = build(slug, folder, reference)
        print(json.dumps(check), flush=True)
        bad += check['cosine_with_fit'] < MIN_COSINE
    return 1 if bad else 0


if __name__ == '__main__':
    raise SystemExit(main())
