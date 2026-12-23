"""The token-pooling probes of Models Under Pressure on a model we study: attention, softmax, max and
max of rolling means.

    python token_probes.py --models gemma-4-31B-it --plan     # prompts, tokens and store size only
    python token_probes.py --models gemma-4-31B-it            # capture, train, score
    python token_probes.py --models gemma-4-31B-it --store-dir /workspace/hf/token_store
    python token_probes.py --models gemma-4-31B-it --depths 0.3 0.5   # other blocks

We train the probes of McKenzie et al. (arXiv 2506.10805) on their own training prompts and score the
paper's four external test sets. The job captures the activation of every prompt token at each of
--depths (default 0.7, the block of our readout; stakes_score/token_store.py), trains the probes (stakes_score/pooling_probes.py)
and then deletes the token stores. mup_baseline.py has their last-token and mean probes.

We follow their Appendix A.1 and released code, and differ in these points:
    layer        depth 0.7, our paper's (or --depths), where theirs is 31 of 80
    prompt       formatted as for our readout, so with the generation prompt, and never truncated
    validation   a tenth of their training pairs, the split of mup_baseline.py. Theirs is the synthetic
                 test split, which is one of our four test sets
    input        'residual' is the block's output, as their paper says. Their code probes the output of
                 the next block's input norm; 'rms' stands in for it: each token divided by its root
                 mean square, without learned gains. Read 'rms' first: the raw first token, the same in
                 every prompt, can be far larger than the others (100 times in SmolLM2 135M), and an
                 attention probe that settles on it scores every prompt alike
    best epoch   restored, as their paper says. Their code keeps the last epoch's weights
    padding      never takes part. In their code it scores 0 in max and max of rolling means
    short prompt with fewer than 40 tokens, max of rolling means is the mean of its own tokens
    accumulation 4 batches for max of rolling means, as in their paper. Their code's config says 16
    precision    float32 probes and raw logits, where theirs are bfloat16 and sigmoids
    metrics      TPR at 1% FPR is our paper's (metrics.tpr_at_fpr), without their nearest-point rule
    test sets    our paper's versions: the user message alone, without the system prompt, and
                 single-turn chats of Anthropic HH only

Writes under <out-dir>/<model>/, and under <out-dir>/<model>/depth_<d>/ for a depth other than 0.7:
    runs/<input>-<probe>.pt    the probe of every seed at its best epoch, and its validation AUROCs
    runs/<input>-<probe>.csv   the logit of every test prompt, one column per seed
    results.csv                one row per input, probe, seed and test set: AUROC and TPR at 1% FPR with
                               percentile bootstrap intervals over prompts resampled within each label
                               (--resamples 0: point estimates only)
A rerun keeps finished corpora and finished runs. A depth's store is deleted once its results.csv is written.
The stores of all --depths are on disk together, so the model is loaded once.
The exit status is nonzero if any model failed.
"""

import argparse
import os
import sys
import traceback
from pathlib import Path

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')  # repeatable matrix products on CUDA

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
TRAINING = 'mup_training'


def load_corpora(limit=None):
    """{corpus: records}: the training prompts, then the four test sets."""
    from stakes_score import cache, corpora

    records = {TRAINING: corpora.build_extra(TRAINING), **{name: corpora.build(name) for name in corpora.EXTERNAL}}
    return {name: cache.subsample(rows, limit) for name, rows in records.items()}


def check_split(records, fit_rows, validation_rows):
    """Raise if the fit prompts share a pair or a text with the validation prompts, or either of
    them with a test set."""
    from stakes_score import corpora

    tests = {name: rows for name, rows in records.items() if name != TRAINING}
    fit, validation = ([records[TRAINING][i] for i in rows] for rows in (fit_rows, validation_rows))
    corpora.check_disjoint(fit, {'validation': validation, **tests})
    corpora.check_disjoint(validation, tests)


def split(records):
    """(fit rows, validation rows) of the training prompts: mup_baseline.validation_mask, less the
    validation prompts whose text is also a fit prompt's (the authors' data repeat one text)."""
    from mup_baseline import validation_mask

    held_out = validation_mask(records[TRAINING])
    fit, validation = np.flatnonzero(~held_out), np.flatnonzero(held_out)
    texts = {records[TRAINING][i]['text'] for i in fit}
    validation = np.array([i for i in validation if records[TRAINING][i]['text'] not in texts])
    check_split(records, fit, validation)
    return fit, validation


def intervals(high, scores, resamples, level=0.95):
    """{metric: value, metric_lower, metric_upper} of one score per prompt; no bounds without resamples."""
    from stakes_score.metrics import auroc, tpr_at_fpr

    metrics = {'auroc': auroc, 'tpr_1pct_fpr': tpr_at_fpr}
    rng, groups = np.random.default_rng(0), [np.flatnonzero(high), np.flatnonzero(~high)]
    samples = [np.concatenate([rng.choice(g, len(g)) for g in groups]) for _ in range(resamples)]
    out = {}
    for name, metric in metrics.items():
        if not resamples:
            out[name] = metric(high, scores)
            continue
        draws = [metric(high[rows], scores[rows]) for rows in samples]
        lower, upper = np.quantile(draws, [(1 - level) / 2, (1 + level) / 2])
        out |= {name: metric(high, scores), f'{name}_lower': lower, f'{name}_upper': upper}
    return out


def results(slug, runs, args, depth, block):
    """The results table of the finished runs {(input, probe): path} at one depth."""
    import torch

    rows = []
    for (kind, probe), path in runs.items():
        run = torch.load(path, weights_only=True)
        for test, frame in pd.read_csv(path.with_suffix('.csv')).groupby('test_set', sort=False):
            high = frame['high_stakes'].to_numpy()
            for j, seed in enumerate(run['seeds']):
                rows.append(
                    dict(
                        model=slug,
                        depth=float(depth),
                        block=block,
                        input=kind,
                        probe=probe,
                        seed=seed,
                        test_set=test,
                        n=len(frame),
                        n_high=int(high.sum()),
                        **intervals(high, frame[f'seed_{seed}'].to_numpy(), args.resamples),
                        validation_auroc=run['validation_auroc'][run['best_epoch'][j] - 1][j],
                        best_epoch=run['best_epoch'][j],
                        n_train=run['n_train'],
                        n_validation=run['n_validation'],
                    )
                )
    return pd.DataFrame(rows)


def finished(path, digest):
    """True if the run at `path` is complete; one of other prompts, settings or recipe raises."""
    import torch

    if not path.is_file():
        return False
    if torch.load(path, weights_only=True)['fingerprint'] != digest:
        raise RuntimeError(f'{path} was trained on other prompts or settings; move it away.')
    return True


def depth_folder(root, depth):
    """Where one depth's files go under a model's folder: the folder itself at the readout's depth."""
    from stakes_score import token_store

    return root if depth == token_store.LAYER else root / f'depth_{depth}'


class Job:
    """The runs of one model at one depth: their paths and fingerprints, and what is left to do."""

    def __init__(self, spec, records, args, model_config, tokenizer, depth):
        from stakes_score import activations, pooling_probes, token_store

        self.depth = depth
        self.folder = depth_folder(args.out_dir / spec.slug, depth)
        self.store = depth_folder((args.store_dir or args.out_dir) / spec.slug, depth) / 'store'
        self.block, self.call = token_store.site(model_config, depth)
        self.extraction = token_store.settings(spec, model_config, tokenizer, depth)
        self.digests = {name: activations.fingerprint(r, self.extraction) for name, r in records.items()}
        self.runs = {
            (kind, probe): self.folder / 'runs' / f'{kind}-{probe}.pt' for kind in args.inputs for probe in args.probes
        }
        self.recipes = {
            probe: pooling_probes.RECIPES[probe] | (dict(epochs=args.epochs) if args.epochs else {})
            for probe in args.probes
        }
        self.run_digests = {
            (kind, probe): activations.fingerprint(
                list(self.digests.values()), dict(input=kind, seeds=args.seeds, **self.recipes[probe])
            )
            for kind, probe in self.runs
        }
        self.pending = [key for key, path in self.runs.items() if not finished(path, self.run_digests[key])]
        self.missing = [
            name for name in records if self.pending and not token_store.finished(self.store, name, self.digests[name])
        ]


def run_model(spec, records, rows, args):
    """Capture every depth of one model, then train, score and tabulate a depth at a time, deleting
    its token store."""
    from stakes_score import models, token_store

    model_config = models.load_config(spec, args.hf_cache_dir)
    tokenizer = models.load_tokenizer(spec, model_config, args.hf_cache_dir)
    jobs = [Job(spec, records, args, model_config, tokenizer, depth) for depth in args.depths]
    if len({(job.block, job.call) for job in jobs}) != len(jobs):
        raise ValueError(f'{spec.slug}: two of the depths {args.depths} are the same block.')
    if any(job.missing for job in jobs):
        model = models.load_model(spec, model_config, args.hf_cache_dir)
        models.report_placement(model)
        try:
            for job in jobs:
                for name in job.missing:
                    token_store.capture(
                        job.store,
                        name,
                        records[name],
                        job.digests[name],
                        model,
                        tokenizer,
                        job.block,
                        job.call,
                        args.max_batch_tokens,
                        args.max_batch_size,
                    )
        finally:
            del model
            models.free_memory()
    for job in jobs:
        run_depth(spec, records, rows, args, job)


def run_depth(spec, records, rows, args, job):
    """Train, score and tabulate the runs of one depth from its token store, then delete the store."""
    import torch

    from mup_baseline import high_stakes
    from stakes_score import models, pooling_probes, token_store

    corpora = None
    if job.pending:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        corpora = {name: token_store.Tokens(job.store, name, device) for name in records}
        y = high_stakes(records[TRAINING])
    for kind, probe in job.pending:
        residual, path = kind == 'residual', job.runs[kind, probe]
        fit = pooling_probes.train(probe, corpora[TRAINING], y, *rows, args.seeds, residual, job.recipes[probe])
        path.parent.mkdir(parents=True, exist_ok=True)
        frames = []
        for name in list(records)[1:]:
            logits = pooling_probes.score(probe, fit['maps'], corpora[name], residual)
            frames.append(
                pd.DataFrame(
                    dict(
                        test_set=name,
                        task=[r['task'] for r in records[name]],
                        high_stakes=high_stakes(records[name]),
                        **{f'seed_{seed}': row for seed, row in zip(args.seeds, logits)},
                    )
                )
            )
        pd.concat(frames).to_csv(path.with_suffix('.csv'), index=False)
        saved = dict(
            fingerprint=job.run_digests[kind, probe],
            probe=probe,
            input=kind,
            seeds=args.seeds,
            recipe=job.recipes[probe],
            settings=job.extraction,
            maps=fit['maps'].cpu(),
            best_epoch=fit['best_epoch'].tolist(),
            validation_auroc=fit['validation_auroc'].tolist(),
            n_train=len(rows[0]),
            n_validation=len(rows[1]),
        )
        torch.save(saved, path.with_suffix('.pt.tmp'))
        path.with_suffix('.pt.tmp').replace(path)
        print(
            f'{spec.slug} depth {job.depth} {probe} ({kind}): best epochs {saved["best_epoch"]} of '
            f'{len(fit["validation_auroc"])}',
            flush=True,
        )
    del corpora
    models.free_memory()  # the next depth's store needs the room on the card

    table = results(spec.slug, job.runs, args, job.depth, job.block)
    temporary = job.folder / 'results.csv.tmp'
    table.to_csv(temporary, index=False)
    expected = len(job.runs) * len(args.seeds) * (len(records) - 1)
    if len(pd.read_csv(temporary)) != expected or table['auroc'].isna().any():
        raise RuntimeError(f'{temporary} does not hold {expected} scored rows; the store is kept.')
    temporary.replace(job.folder / 'results.csv')
    print(f'Results: {job.folder / "results.csv"} ({expected} rows)', flush=True)
    if not args.keep_store:
        token_store.free(job.store, records)


def plan(spec, records, rows, args):
    """Print prompts, tokens and store size per split; no weights are read."""
    from stakes_score import models, token_store

    model_config = models.load_config(spec, args.hf_cache_dir)
    tokenizer = models.load_tokenizer(spec, model_config, args.hf_cache_dir)
    hidden, total = models.block_output_size(model_config), 0
    sites = [token_store.site(model_config, depth) for depth in args.depths]
    print(f'\n{spec.slug}: (block, call) {sites} at depths {args.depths}, hidden {hidden}')
    for name, corpus in records.items():
        lengths = np.array(tokenizer.lengths([r['text'] for r in corpus]))
        total += token_store.size(lengths, hidden)
        parts = [('fit', rows[0]), ('validation', rows[1])] if name == TRAINING else [('test', np.arange(len(corpus)))]
        for part, index in parts:
            n = lengths[index]
            print(
                f'  {name:<22} {part:<10} {len(n):>6,} prompts {n.sum():>10,} tokens  median '
                f'{np.median(n):.0f}  max {n.max():,}  '
                f'{token_store.size(n, hidden) / 2**30:6.2f} GiB'
            )
    print(f'  token store: {total / 2**30:.2f} GiB per depth, {len(sites) * total / 2**30:.2f} GiB in all')


def main(argv=None):
    from stakes_score import models, pooling_probes, token_store

    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--models', nargs='+', help='names, slugs, labels or groups (models.select)')
    parser.add_argument('--out-dir', type=Path, default=ROOT / 'out' / 'token_probes', help='output folder')
    parser.add_argument('--store-dir', type=Path, help='where the token stores go (default: --out-dir)')
    parser.add_argument(
        '--hf-cache-dir', type=Path, help='Hugging Face cache folder for the weights (default: the HF default)'
    )
    for name, choices in (('--probes', pooling_probes.POOLS), ('--inputs', pooling_probes.INPUTS)):
        parser.add_argument(
            name, nargs='+', choices=choices, default=list(choices), help='which ones to fit (default: all)'
        )
    parser.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2], help='training seeds of the token probes')
    parser.add_argument(
        '--depths',
        nargs='+',
        default=[token_store.LAYER],
        help="depth fractions of the blocks read (default: 0.7, ours)",
    )
    parser.add_argument('--resamples', type=int, default=1000, help='bootstrap resamples (0: no intervals)')
    parser.add_argument('--max-batch-tokens', type=int, default=32768, help='token budget of one forward batch')
    parser.add_argument('--max-batch-size', type=int, default=128, help='most prompts in one batch')
    parser.add_argument('--limit', type=int, help='smoke runs: prompts kept per corpus')
    parser.add_argument('--epochs', type=int, help='smoke runs: most epochs (default: the recipe)')
    parser.add_argument('--keep-store', action='store_true', help='do not delete the token store')
    parser.add_argument('--skip-kernels', action='store_true', help='as in capture.py')
    parser.add_argument('--plan', action='store_true', help='print the sizes and stop')
    args = parser.parse_args(argv)
    specs = models.select(args.models)
    if not (args.skip_kernels or args.plan):
        models.ensure_kernels(specs)  # before anything imports transformers

    import torch

    torch.use_deterministic_algorithms(True, warn_only=True)
    records = load_corpora(args.limit)
    rows = split(records)
    failed = []
    for spec in specs:
        try:
            (plan if args.plan else run_model)(spec, records, rows, args)
        except Exception:
            traceback.print_exc()
            failed.append(spec.slug)
    print(f'\nFailed: {failed}' if failed else '\nAll models complete.')
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
