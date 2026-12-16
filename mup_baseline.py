"""Models Under Pressure's linear probes on the models we study, beside our readout.

    python capture.py --config configs/sites_mup_baseline.yaml --models gemma-4-31B-it
    python mup_baseline.py --models gemma-4-31B-it

We fit the linear probes of Models Under Pressure (McKenzie et al., arXiv 2506.10805) on their own
training prompts (the corpus mup_training) and score the paper's four external test sets. Our
readout is fitted on our training prompts and read from the same cached activations.

Probes (a_s is the activation of token s, w and b are learned):
    mean         mean over every token of w.a_s + b, which equals w.mean(a) + b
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
    layer        block 0.7 of the depth, our paper's, where theirs is 31 of 80
    validation   a tenth of their training pairs. Theirs is the synthetic test split, which is one of
                 our four test sets, so no test prompt is used for fitting or early stopping
    input        'residual' is the block's output, as their paper says. Their code probes the output
                 of the next block's input norm; 'rms' stands in for it: each vector (the mean
                 vector, for the mean probe) divided by its root mean square, without learned gains
    precision    float32, where theirs is bfloat16
    test sets    our paper's versions: the user message alone, without the system prompt, and
                 single-turn chats of Anthropic HH only

Writes <out-dir>/<model>.csv and rebuilds <out-dir>/table.csv: one row per model, probe, position,
input and test set. auroc and tpr_1pct_fpr are means over --seeds fits. Each has a percentile
bootstrap interval over test prompts, resampled within each label with the fits held fixed. The
readout_* columns hold our readout fitted and read at the row's position, under the same resamples,
and difference is auroc minus readout_auroc. Our paper's readout is the one at position 'last'.
"""
import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
CORPUS = 'mup_training'
LAYER = '0.7'
RECIPE = dict(epochs=200, batch=16, accumulate=4, lr=5e-3, final_lr=1e-4, weight_decay=1e-3,
              patience=50, clip=1.0)
VALIDATION_SHARE = 0.1
INPUTS = {'residual': lambda X: X,
          'rms': lambda X: X / np.sqrt(np.mean(np.square(X), axis=1, keepdims=True))}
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
    optimizer = torch.optim.AdamW(linear.parameters(), lr=recipe['lr'],
                                  weight_decay=recipe['weight_decay'])
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, recipe['epochs'],
                                                          recipe['final_lr'])
    loss = torch.nn.BCEWithLogitsLoss()
    best = None
    for epoch in range(1, recipe['epochs'] + 1):
        optimizer.zero_grad()
        for step, rows in enumerate(torch.randperm(len(X), generator=generator)
                                    .split(recipe['batch']), 1):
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
            best = (linear.weight.detach().numpy()[0].astype(np.float64).copy(),
                    linear.bias.item(), value, epoch)
        elif epoch - best[3] >= recipe['patience']:
            break
    return best


def evaluate(high, probe_scores, readout_scores, resamples, seed, level=0.95):
    """{column: value} of one test set. `probe_scores` holds one row of scores per fit; its metrics
    are averaged over the fits."""
    from stakes_score.metrics import auroc, tpr_at_fpr

    def metrics(rows):
        probe = np.array([[f(high[rows], s[rows]) for f in (auroc, tpr_at_fpr)]
                          for s in probe_scores])
        readout = [f(high[rows], readout_scores[rows]) for f in (auroc, tpr_at_fpr)]
        mean = probe.mean(0)
        return np.array([*mean, *readout, mean[0] - readout[0]]), probe[:, 0].std()

    names = [*METRICS, *(f'readout_{m}' for m in METRICS), 'difference']
    values, seed_sd = metrics(np.arange(len(high)))
    rng, groups = np.random.default_rng(seed), [np.flatnonzero(high), np.flatnonzero(~high)]
    draws = [metrics(np.concatenate([rng.choice(g, len(g)) for g in groups]))[0]
             for _ in range(resamples)]
    tail = (1 - level) / 2
    lower, upper = np.quantile(draws, [tail, 1 - tail], axis=0)
    out = dict(n=len(high), n_high=int(high.sum()))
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
    return [('mean', f'mean-end-{ends[0]}'),
            *(('last_token', p) for p in dict.fromkeys([end_name(int(ends[0])), 'last']))]


def run_model(model, fit_config, args):
    """The table rows of one model."""
    from stakes_score import corpora, runs, sites

    model_dir = args.models_dir / model
    cached = sites.open_cache(model_dir / 'activations' / corpora.EXTRA_KIND / f'{CORPUS}.pt')
    records = cached['records']
    y, held_out = high_stakes(records), validation_mask(records)
    rows = []
    for probe, position in probe_sites(cached['positions']):
        _, X = sites.load(model_dir, corpora.EXTRA_KIND, CORPUS, LAYER, position)
        tests = {name: sites.load(model_dir, 'inference', name, LAYER, position)
                 for name in corpora.EXTERNAL}
        corpora.check_disjoint(records, {name: test for name, (test, _) in tests.items()})
        readout, _ = runs.fit_scorer(runs.RunSpec(model, layer=LAYER, position=position),
                                     fit_config, model_dir)
        for name, scale in INPUTS.items():
            A = scale(X)
            fits = [fit_probe(A[~held_out], y[~held_out], A[held_out], y[held_out], seed)
                    for seed in range(args.seeds)]
            for test, (test_records, X_test) in tests.items():
                B = scale(X_test).astype(np.float64)
                rows.append(dict(
                    model=model, probe=probe, position=position, input=name, test_set=test,
                    **evaluate(high_stakes(test_records), np.array([B @ w + b for w, b, *_ in fits]),
                               np.asarray(readout(X_test.astype(np.float64))), args.resamples, 0),
                    validation_auroc=np.mean([f[2] for f in fits]),
                    best_epochs=' '.join(str(f[3]) for f in fits), fits=len(fits),
                    n_train=int((~held_out).sum()), n_validation=int(held_out.sum())))
                print(f'{model} {probe} at {position} ({name}) on {test}: AUROC '
                      f'{rows[-1]["auroc"]:.3f}, our readout {rows[-1]["readout_auroc"]:.3f}',
                      flush=True)
    return pd.DataFrame(rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--models', nargs='+', required=True, help='folders under --models-dir')
    parser.add_argument('--models-dir', type=Path, default=ROOT / 'out' / 'sites_mup_baseline')
    parser.add_argument('--out-dir', type=Path, default=ROOT / 'out' / 'mup_baseline')
    parser.add_argument('--config', type=Path, default=ROOT / 'config.yaml',
                        help='the fit settings of our readout (default: config.yaml)')
    parser.add_argument('--seeds', type=int, default=3, help='fits per probe (default 3, as theirs)')
    parser.add_argument('--resamples', type=int, default=1000)
    args = parser.parse_args(argv)
    if args.seeds < 1 or args.resamples < 1:
        parser.error('--seeds and --resamples must be positive')

    from stakes_score.config import load_config

    fit_config = load_config(args.config).fit
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for model in args.models:
        run_model(model, fit_config, args).to_csv(args.out_dir / f'{model}.csv', index=False)
    table = args.out_dir / 'table.csv'
    pd.concat([pd.read_csv(p) for p in sorted(args.out_dir.glob('*.csv')) if p != table],
              ignore_index=True).to_csv(table, index=False)
    print(f'Table: {table}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
