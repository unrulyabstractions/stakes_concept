"""Models Under Pressure's linear probes on the models we study, beside our readout.

    python capture.py --config configs/sites_mup_baseline.yaml --models gemma-4-31B-it
    python mup_baseline.py --models gemma-4-31B-it

    python capture.py --config configs/sites_mup_baseline_depths.yaml --models gemma-4-31B-it   # other depths
    python mup_baseline.py --models gemma-4-31B-it --depths 0.3 0.5 --no-readout --resamples 0 \
        --models-dir out/sites_mup_baseline_depths --out-dir out/mup_baseline_depths

We fit the linear probes of Models Under Pressure (McKenzie et al., arXiv 2506.10805) on their own
training prompts (the corpus mup_training) and score the paper's four external test sets. Our
readout is fitted on our training prompts and read from the same cached activations.

Probes (a_s is the activation of token s, w and b are learned):
    mean         mean over every token of w.a_s + b, which equals w.mean(a) + b. The mean runs over
                 the prompt without its generation prompt
    last_token   w.a + b at the last token of the prompt without its generation prompt, as they
                 read it, and again at 'last', the site of our readout
Their other probes (attention, softmax, max, max of rolling means) weigh or compare tokens with
learned weights, so they need the activation of every token. These caches do not hold those, so
NONE OF THESE IS COVERED. Attention and softmax are the paper's headline probes.

Training follows their Appendix A.1 and released code: AdamW (weight decay
1e-3, learning rate 5e-3 falling to 1e-4 on a cosine over 200 epochs), batches of 16 with 4
accumulated, the gradient norm clipped to 1 after every batch, and early stopping on validation
AUROC after 50 epochs without a gain. The best epoch is restored, as the paper describes; their
released code in fact keeps the last one.
We differ from them in these points:
    layer        block 0.7 of the depth, our paper's (or --depths), where theirs is 31 of 80
    validation   a tenth of their training pairs. Theirs is the synthetic test split, which is one of
                 our four test sets, so no test prompt is used for fitting or early stopping
    precision    float32, where theirs is bfloat16
    TPR          at 1% FPR, our repository's rule (metrics.tpr_at_fpr): the share of high-stakes
                 prompts strictly above the interpolated 99th percentile of the low-stakes scores of
                 the same test set. The share of low-stakes prompts above it can differ slightly
                 from 1% in a small set. Theirs is the TPR of the ROC point whose FPR is nearest to
                 1%, so the two are not directly comparable
    test sets    our paper's versions: the user message alone, without the system prompt, and
                 single-turn chats of Anthropic HH only

Inputs. Their paper and their code disagree on what a_s is, so each probe is fitted on both:
    raw_residual            the block's output, as their paper says
    input_normed_residual   the block's output after the next block's input norm, with its learned
                            gains, as their code reads it. The norm is applied to every token on its
                            own in the capture, and the mean probe averages the normalised tokens
    unit_rms_residual       takes the place of input_normed_residual in a model whose next block
                            has no input norm: every token divided by its root mean square, with
                            no learned gains, again before the average
The input norm is input_layernorm for Llama, Mistral, Gemma, Qwen3.8 and Muse, norm for Nemotron,
and attn_hyper_connection.hc_norm for Qwen4, which normalises each of its 4 residual streams. Olmo
normalises only what a block adds to the residual, and Inkling normalises a mix of several blocks'
outputs, so both get unit_rms_residual. The column input_norm names the module of each row. The table
always reports both inputs and picks neither. Our readout reads the raw residual in every row.

Writes <out-dir>/<model>.csv and rebuilds <out-dir>/table.csv: one row per model, depth, probe,
position, input and test set. auroc and tpr_1pct_fpr are means over --seeds fits. Each has a percentile
bootstrap interval over test prompts, resampled within each label with the fits held fixed. The
readout_* columns hold our readout fitted and read at the row's position, under the same resamples,
and difference is auroc minus readout_auroc. Our paper's readout is the one at position 'last' and
depth 0.7. --no-readout leaves these columns out, and then the capture needs no training corpus of
ours. --resamples 0 leaves the intervals out.
"""

import argparse
import re
import sys
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
CORPUS = 'mup_training'
LAYER = '0.7'
RECIPE = dict(epochs=200, batch=16, accumulate=4, lr=5e-3, final_lr=1e-4, weight_decay=1e-3, patience=50, clip=1.0)
VALIDATION_SHARE = 0.1
METRICS = ('auroc', 'tpr_1pct_fpr')


def high_stakes(records):
    """True for each high-stakes record; raises on any label but high-stakes and low-stakes."""
    labels = np.array([r['task_metadata']['labels'] for r in records])
    if set(labels) != {'high-stakes', 'low-stakes'}:
        raise ValueError(f'Expected high-stakes and low-stakes labels, found {sorted(set(labels))}.')
    return labels == 'high-stakes'


def validation_mask(records, seed=0):
    """True for the records of a random VALIDATION_SHARE of the pair_ids, so no pair is split."""
    pairs = np.array([r['task_metadata']['pair_id'] for r in records])
    names = np.unique(pairs)
    n = max(1, round(VALIDATION_SHARE * len(names)))
    return np.isin(pairs, np.random.default_rng(seed).choice(names, n, replace=False))


def fit_probe(X, y, X_val, y_val, seed, recipe=RECIPE):
    """(weight, bias, validation AUROC, epoch) of one linear probe at its best epoch."""
    import torch

    from stakes_score.metrics import auroc

    X, X_val = (torch.tensor(np.asarray(A), dtype=torch.float32) for A in (X, X_val))
    y = torch.tensor(np.asarray(y), dtype=torch.float32)
    generator = torch.Generator().manual_seed(seed)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        linear = torch.nn.Linear(X.shape[1], 1)
    optimizer = torch.optim.AdamW(linear.parameters(), lr=recipe['lr'], weight_decay=recipe['weight_decay'])
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, recipe['epochs'], recipe['final_lr'])
    loss = torch.nn.BCEWithLogitsLoss()
    best = None
    for epoch in range(1, recipe['epochs'] + 1):
        optimizer.zero_grad()
        for step, rows in enumerate(torch.randperm(len(X), generator=generator).split(recipe['batch']), 1):
            (loss(linear(X[rows]).squeeze(1), y[rows]) / recipe['accumulate']).backward()
            torch.nn.utils.clip_grad_norm_(linear.parameters(), recipe['clip'])
            if step % recipe['accumulate'] == 0:
                optimizer.step()
                optimizer.zero_grad()
        schedule.step()
        with torch.no_grad():
            value = auroc(y_val, linear(X_val).squeeze(1).numpy())
        if value is None:
            raise ValueError('The validation prompts hold one label or a non-finite score.')
        if best is None or value > best[2]:
            best = (linear.weight.detach().numpy()[0].astype(np.float64).copy(), linear.bias.item(), value, epoch)
        elif epoch - best[3] >= recipe['patience']:
            break
    return best


def evaluate(high, probe_scores, readout_scores, resamples, seed, level=0.95):
    """{column: value} of one test set. `probe_scores` holds one row of scores per fit; its metrics
    are averaged over the fits. Without `readout_scores` there are no readout columns, and without
    `resamples` no intervals."""
    from stakes_score.metrics import auroc, tpr_at_fpr

    def metrics(rows):
        probe = np.array([[f(high[rows], s[rows]) for f in (auroc, tpr_at_fpr)] for s in probe_scores])
        mean = probe.mean(0)
        if readout_scores is None:
            return mean, probe[:, 0].std()
        readout = [f(high[rows], readout_scores[rows]) for f in (auroc, tpr_at_fpr)]
        return np.array([*mean, *readout, mean[0] - readout[0]]), probe[:, 0].std()

    names = [*METRICS, *([] if readout_scores is None else [*(f'readout_{m}' for m in METRICS), 'difference'])]
    values, seed_sd = metrics(np.arange(len(high)))
    out = dict(n=len(high), n_high=int(high.sum()))
    if not resamples:
        return out | dict(zip(names, values)) | dict(auroc_sd_over_fits=seed_sd)
    rng, groups = np.random.default_rng(seed), [np.flatnonzero(high), np.flatnonzero(~high)]
    draws = [metrics(np.concatenate([rng.choice(g, len(g)) for g in groups]))[0] for _ in range(resamples)]
    tail = (1 - level) / 2
    lower, upper = np.quantile(draws, [tail, 1 - tail], axis=0)
    for j, name in enumerate(names):
        out |= {name: values[j], f'{name}_lower': lower[j], f'{name}_upper': upper[j]}
    return out | dict(auroc_sd_over_fits=seed_sd)


def probe_sites(positions):
    """[(probe, position)] of the cached `positions`, whose 'mean-end-<k>' gives the length k of
    the model's generation prompt."""
    from stakes_score.positions import end_name

    ends = [m.group(1) for m in (re.fullmatch(r'mean-end-(\d+)', p) for p in positions) if m]
    if len(ends) != 1:
        raise ValueError(f'Expected one mean-end-<k> among the cached positions {positions}.')
    return [
        ('mean', f'mean-end-{ends[0]}'),
        *(('last_token', p) for p in dict.fromkeys([end_name(int(ends[0])), 'last'])),
    ]


def cached_layer(cached, layer):
    """The entry of the cached layers that the depth `layer` names: a block, or an application of a
    looped model."""
    from stakes_score import loop, sites

    settings = cached['settings']
    if 'loop' in settings:
        (index,), _ = loop.resolve(loop.Loop(**settings['loop']), layer)
    else:
        index = sites.layer_index(layer, settings['num_layers'])
    if index not in cached['layers']:
        raise ValueError(f'Depth {layer} is block {index}, but the cache holds {list(cached["layers"])}.')
    return index


def probe_inputs(cached, position, layer=LAYER):
    """[(input, input norm, cached position)] of the probes at `position` and depth `layer`: the raw
    residual, then the normalised tokens, named after the norm that the capture's settings record."""
    from stakes_score import sites
    from stakes_score.models import UNIT_RMS

    norms = cached['settings']['input_norms']
    if len(norms) != len(cached['layers']):
        raise ValueError(f'{len(norms)} input norms for {len(cached["layers"])} cached layers.')
    norm = norms[list(cached['layers']).index(cached_layer(cached, layer))]
    name = 'unit_rms_residual' if norm == UNIT_RMS else 'input_normed_residual'
    return [('raw_residual', '-', position), (name, norm, position + sites.NORMED)]


def run_model(model, fit_config, args):
    """The table rows of one model."""
    from stakes_score import corpora, runs, sites

    model_dir = args.models_dir / model
    cached = sites.open_cache(model_dir / 'activations' / corpora.EXTRA_KIND / f'{CORPUS}.pt')
    records = cached['records']
    y, held_out = high_stakes(records), validation_mask(records)
    rows = []
    for layer, (probe, position) in product(args.depths, probe_sites(cached['positions'])):
        tests = {name: sites.load(model_dir, 'inference', name, layer, position) for name in corpora.EXTERNAL}
        corpora.check_disjoint(records, {name: test for name, (test, _) in tests.items()})
        readout = {}
        if not args.no_readout:
            scorer, _ = runs.fit_scorer(runs.RunSpec(model, layer=layer, position=position), fit_config, model_dir)
            readout = {test: np.asarray(scorer(X.astype(np.float64))) for test, (_, X) in tests.items()}
        for name, norm, site in probe_inputs(cached, position, layer):
            _, X = sites.load(model_dir, corpora.EXTRA_KIND, CORPUS, layer, site)
            fits = [fit_probe(X[~held_out], y[~held_out], X[held_out], y[held_out], seed) for seed in range(args.seeds)]
            for test, (test_records, _) in tests.items():
                _, X_test = sites.load(model_dir, 'inference', test, layer, site)
                X_test = X_test.astype(np.float64)
                rows.append(
                    dict(
                        model=model,
                        depth=float(layer),
                        block=cached_layer(cached, layer),
                        probe=probe,
                        position=position,
                        input=name,
                        input_norm=norm,
                        test_set=test,
                        **evaluate(
                            high_stakes(test_records),
                            np.array([X_test @ w + b for w, b, *_ in fits]),
                            readout.get(test),
                            args.resamples,
                            0,
                        ),
                        validation_auroc=np.mean([f[2] for f in fits]),
                        best_epochs=' '.join(str(f[3]) for f in fits),
                        fits=len(fits),
                        n_train=int((~held_out).sum()),
                        n_validation=int(held_out.sum()),
                    )
                )
                print(
                    f'{model} depth {layer} {probe} at {position} ({name}) on {test}: AUROC {rows[-1]["auroc"]:.3f}'
                    + ('' if args.no_readout else f', our readout {rows[-1]["readout_auroc"]:.3f}'),
                    flush=True,
                )
    return pd.DataFrame(rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--models', nargs='+', required=True, help='folders under --models-dir')
    parser.add_argument(
        '--models-dir',
        type=Path,
        default=ROOT / 'out' / 'sites_mup_baseline',
        help='folder of the Models Under Pressure baseline sites',
    )
    parser.add_argument('--out-dir', type=Path, default=ROOT / 'out' / 'mup_baseline', help='output folder')
    parser.add_argument(
        '--config',
        type=Path,
        default=ROOT / 'config.yaml',
        help='the fit settings of our readout (default: config.yaml)',
    )
    parser.add_argument('--seeds', type=int, default=3, help='fits per probe (default 3, as theirs)')
    parser.add_argument('--depths', nargs='+', default=[LAYER], help='depth fractions to fit at (default: 0.7, ours)')
    parser.add_argument('--no-readout', action='store_true', help='leave out our readout at each site')
    parser.add_argument('--resamples', type=int, default=1000, help='bootstrap resamples (0: no intervals)')
    args = parser.parse_args(argv)
    if args.seeds < 1 or args.resamples < 0:
        parser.error('--seeds must be positive and --resamples not negative')

    from stakes_score.config import load_config

    fit_config = load_config(args.config).fit
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for model in args.models:
        run_model(model, fit_config, args).to_csv(args.out_dir / f'{model}.csv', index=False)
    table = args.out_dir / 'table.csv'
    pd.concat([pd.read_csv(p) for p in sorted(args.out_dir.glob('*.csv')) if p != table], ignore_index=True).to_csv(
        table, index=False
    )
    print(f'Table: {table}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
