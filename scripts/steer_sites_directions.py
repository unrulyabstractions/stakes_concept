"""Steering directions and manifests of the site study: the push at other depths and other tokens.

    python scripts/steer_sites_directions.py [SLUG ...]          # default: every model of BOXES

For each model this writes data/steering_sites/<slug>/ (tracked, so a box gets it with the commit):
    depth_<d>.npz   d = 0.1 ... 0.9: the paper's probe refitted on the last-token training activations of block
                    floor(d L), from the model's every-block capture (sites_layers), as behavior_steer.py
                    directions builds the paper's (steering.directions): readout, mean_difference and CONTROLS
                    random directions, with that block's mean activation norm and SDs
    user_mean.npz   the same at 0.7 on the mean over the user-content tokens (position 'mean', sites_positions)
    sites.json      the manifest stakes_score/behavior/chat/steer_sites.py reads: the model's pilot size (the
                    largest coherent push of the paper's steering run), the controls, the sets, how many tokens
                    the chat template writes after the user content, and every site
The position sites final, template and user reuse the paper's directions in data/steering/<slug>.npz.

The captures are found under the main checkout's out/boxes. Each model is checked: the readout of depth_0.7,
refitted here from the every-block capture, must have a cosine above MIN_COSINE with the paper's readout, which was
fitted on another capture of the same site. The printed line gives it, with the cosines of the random directions,
the ratio of the two norms, and each site's block, norm and readout SD.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

MIN_COSINE = 0.999
CAPTURED = 'files/workspace/stakes/out'
# slug: the box whose capture holds sites_layers/<slug> and sites_positions/<slug>
BOXES = {
    'gemma-4-31B-it': 'runpod-ch3mcxjshy09v2',
    'Qwen3.8-27B': 'runpod-jkyg0d0ih419ds',
    'Mistral-Small-3.2-24B-Instruct-2506': 'runpod-i69w1jjbhkjwwk',
}


def cosine(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(a @ b / np.linalg.norm(a) / np.linalg.norm(b))


def fit_site(slug, model_dir, layer, position, controls):
    """steering.directions of `slug` at (layer, position) from the capture in `model_dir`."""
    from stakes_score.behavior.chat import steering
    from stakes_score.config import load_config
    from stakes_score.fitting import bcpc
    from stakes_score.runs import RunSpec

    bcpc.REQUIRE_ORDER = False  # an early block may not order the levels yet: the fit is kept, not refused
    spec = RunSpec(slug, layer=layer, position=position)
    return steering.directions(spec, load_config(ROOT / 'config.yaml').fit, model_dir, n_random=controls)


def count_template_tokens(slug):
    """Tokens the model's chat template writes after the user content of asking's direct question."""
    from stakes_score import asking, models
    from stakes_score.behavior.chat import steer_sites

    (spec,) = models.select([slug])
    tokenizer = models.load_tokenizer(spec, models.load_config(spec, None), None)
    return steer_sites.template_tokens(asking.DirectTokenizer(tokenizer))


def build(slug, main, out_dir=None, depths=None, template_tokens=None):
    """Write the folder of `slug` and return its check."""
    from stakes_score.behavior.chat import steer_sites, steering

    out_dir = steer_sites.SITES_DIR if out_dir is None else Path(out_dir)
    depths = steer_sites.DEPTHS if depths is None else depths
    captured = main / 'out' / 'boxes' / BOXES[slug] / CAPTURED
    size = steering.chosen_size(main / 'out' / 'behavior' / 'steering' / 'all' / 'pilot', slug)
    if size is None:
        raise SystemExit(f'{slug}: no pilot size under {main}/out/behavior/steering/all/pilot')
    folder = out_dir / slug
    folder.mkdir(parents=True, exist_ok=True)
    check = dict(slug=slug, size=size, sites={})
    for depth in depths:
        arrays = fit_site(slug, captured / 'sites_layers' / slug, depth, 'last', steer_sites.CONTROLS)
        np.savez(folder / f'depth_{depth}.npz', **arrays)
        names = [str(n) for n in arrays['names']]
        check['sites'][f'depth_{depth}'] = dict(
            norm=float(arrays['norm']), readout_sd=float(arrays['sd'][names.index('readout')])
        )
        if depth == steer_sites.PAPER_LAYER:
            with np.load(steering.DIRECTIONS_DIR / f'{slug}.npz') as paper:
                theirs = [str(n) for n in paper['names']]
                check['cosine_with_paper'] = {
                    n: cosine(arrays['vectors'][names.index(n)], paper['vectors'][theirs.index(n)]) for n in names
                }
                check['norm_over_paper'] = float(arrays['norm'] / paper['norm'])
    arrays = fit_site(slug, captured / 'sites_positions' / slug, steer_sites.PAPER_LAYER, 'mean', steer_sites.CONTROLS)
    np.savez(folder / 'user_mean.npz', **arrays)
    names = [str(n) for n in arrays['names']]
    check['sites']['user_mean'] = dict(
        norm=float(arrays['norm']), readout_sd=float(arrays['sd'][names.index('readout')])
    )
    with np.load(steering.DIRECTIONS_DIR / f'{slug}.npz') as paper:
        theirs = [str(n) for n in paper['names']]
        check['user_mean_cosine_with_paper_readout'] = cosine(
            arrays['vectors'][names.index('readout')], paper['vectors'][theirs.index('readout')]
        )
    after = count_template_tokens(slug) if template_tokens is None else template_tokens
    manifest = dict(
        model=slug,
        size=size,
        controls=steer_sites.CONTROLS,
        sets=list(steer_sites.SETS),
        template_tokens=after,
        sites=[*(steer_sites.depth_site(d) for d in depths), *steer_sites.position_sites(slug, after)],
    )
    steer_sites.manifest_path(slug, out_dir).write_text(json.dumps(manifest, indent=1) + '\n', encoding='utf-8')
    check['template_tokens'] = after
    check['site_names'] = [s['name'] for s in manifest['sites']]
    return check


def main(argv=None) -> int:
    from scripts.box import registry

    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('names', nargs='*', help='model slugs (default: every model of BOXES)')
    names = parser.parse_args(argv).names or list(BOXES)
    main_checkout = registry.main_checkout(ROOT)
    bad = 0
    for slug in names:
        check = build(slug, main_checkout)
        print(json.dumps(check), flush=True)
        bad += check['cosine_with_paper']['readout'] < MIN_COSINE
    return 1 if bad else 0


if __name__ == '__main__':
    raise SystemExit(main())
