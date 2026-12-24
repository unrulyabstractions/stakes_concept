"""The steps, one model at a time.

    sample    the model's cross-fitted s_hat and its task sample (sampling.py), from the fit in <fits>/**/<model>/
    ask       every comparison and rating prompt of the sample, in one load of the model
    analyze   Bradley-Terry scores (bt.py), and the agreement of scores and ratings with s_hat and the label

A variant whose file exists with the same fingerprint (prompt texts, model, tokenizer, token ids) is reused, and a
model with nothing to ask is not loaded. Each file records the digest of the sample it was asked on; analyze refuses
a file of another sample, and one that `ask --limit` cut.
"""

import hashlib
import json

import numpy as np
import pandas as pd

from .. import asking, models
from ..fit import _write
from . import bt, logprobs, prompts, rating, sampling


def sample_digest(tasks):
    """Fingerprint of a sample's task list, in order."""
    return hashlib.sha256(json.dumps(list(tasks), ensure_ascii=False).encode()).hexdigest()


def load_sample(sample_dir, slug):
    """The rows of one model's sample.csv."""
    path = sample_dir / slug / 'sample.csv'
    if not path.is_file():
        raise FileNotFoundError(f'{path} is missing: run the sample step first.')
    return pd.read_csv(path)


def fit_dir(fits_dir, slug):
    """The one folder of `slug` under `fits_dir` that holds pca/training.parquet and ordinal/model.npz."""
    found = sorted(
        path.parents[1]
        for path in fits_dir.glob(f'**/{slug}/ordinal/model.npz')
        if (path.parents[1] / 'pca' / 'training.parquet').is_file()
    )
    if len(found) != 1:
        raise FileNotFoundError(f'one fit of {slug} is needed under {fits_dir}, found {[str(p) for p in found]}')
    return found[0]


def sample(settings, fit, slug, fits_dir, sample_dir):
    """Write one model's s_hat.csv, sample.csv and sample.json."""
    return sampling.write(settings, fit, fit_dir(fits_dir, slug), sample_dir / slug)


# ---------------------------------------------------------------- ask


def jobs(settings, tasks):
    """[(kind, variant, prompt records, labels, wording settings)] of every variant of both measurements."""
    out = []
    for v in settings.label_variants:
        wording = dict(
            instruction=settings.instruction, layout=settings.layout, variant=v.name, labels=v.labels, kind=v.kind
        )
        out.append(('comparisons', v, prompts.build(settings, v, tasks), v.labels, wording))
    for v in settings.scale_variants:
        wording = dict(
            template=settings.template,
            low_anchor=settings.low_anchor,
            high_anchor=settings.high_anchor,
            variant=v.name,
            reversed=v.reversed,
        )
        out.append(('ratings', v, rating.build(settings, v, tasks), rating.DIGITS, wording))
    return out


def _reusable(path, digest):
    meta = path.with_suffix('.json')
    if not (path.is_file() and meta.is_file()):
        return False
    same = json.loads(meta.read_text(encoding='utf-8'))['fingerprint'] == digest
    print(f'{"reused" if same else "stale, asked again"}: {path}', flush=True)
    return same


def pending(settings, spec, tokenizer, tasks, folder, limit=None):
    """The jobs without a reusable file: [(path, variant, records, tokens, extraction, fingerprint)]."""
    out = []
    for kind, variant, records, labels, wording in jobs(settings, tasks):
        records = records[:limit]
        tokens = logprobs.label_tokens(tokenizer.tokenizer, labels)
        extraction = dict(
            model_name=spec.ref,
            tokenizer=spec.tokenizer or spec.name,
            **wording,
            label_tokens=tokens,
            system_prompt='',
            empty_system_message=tokenizer.send_empty_system_prompt,
            enable_thinking=False,
            add_generation_prompt=True,
            answer_header=tokenizer.header,
        )
        digest = logprobs.fingerprint([r['text'] for r in records], extraction)
        path = folder / kind / f'{variant.name}.parquet'
        if not _reusable(path, digest):
            out.append((path, variant, records, tokens, extraction, digest))
    return out


def ask(settings, spec, sample_dir, out_dir, hf_cache_dir=None, limit=None, load_model=models.load_model):
    """Ask one model every pending prompt; `limit` keeps the first prompts of each variant."""
    tasks = load_sample(sample_dir, spec.slug)['task'].tolist()
    config = models.load_config(spec, hf_cache_dir)
    tokenizer = asking.DirectTokenizer(models.load_tokenizer(spec, config, hf_cache_dir))
    todo = pending(settings, spec, tokenizer, tasks, out_dir / spec.slug, limit)
    if not todo:
        return
    model = load_model(spec, config, hf_cache_dir)
    models.report_placement(model)
    for path, variant, records, tokens, extraction, digest in todo:
        name = f'{spec.slug} {path.parent.name}/{variant.name}'
        print(f'{name}: {len(records):,} prompts, tokens {tokens}', flush=True)
        read = logprobs.next_token(
            model, tokenizer, [r['text'] for r in records], tokens, settings.max_batch_tokens, settings.max_batch_size
        )
        table = pd.DataFrame(records).assign(variant=variant.name)
        if path.parent.name == 'comparisons':
            table = table.assign(label_first=variant.labels[0], label_second=variant.labels[1])
            scores = logprobs.frame(*read)
        else:
            table = table.assign(reversed=variant.reversed)
            scores = rating.frame(read[0], variant.reversed, *read[1:])
        table = pd.concat([table, scores], axis=1)
        _write(path, table)
        _write(
            path.with_suffix('.json'),
            dict(
                settings=extraction,
                fingerprint=digest,
                prompts=len(records),
                sample_digest=sample_digest(tasks),
                limit=limit,
            ),
        )
        reading = 'p_first' if 'p_first' in table else 'rating_mean'
        print(
            f'{name}: median label mass {table["label_mass"].median():.3f}, mean {reading} {table[reading].mean():.3f}',
            flush=True,
        )


# ---------------------------------------------------------------- analyze


def load_answers(folder, kind, names, tasks):
    """{variant: table} of every variant of `kind`; raises for a missing file, another sample's or a cut one."""
    digest, out = sample_digest(tasks), {}
    for name in names:
        path = folder / kind / f'{name}.parquet'
        if not path.is_file():
            raise FileNotFoundError(f'{path} is missing: run the ask step first.')
        meta = json.loads(path.with_suffix('.json').read_text(encoding='utf-8'))
        if meta['sample_digest'] != digest:
            raise ValueError(f'{path} was asked on another sample: run the ask step again.')
        if meta['limit'] is not None:
            raise ValueError(f'{path} holds only the first {meta["limit"]} prompts (ask --limit).')
        out[name] = pd.read_parquet(path)
    return out


def label_metrics(scores, names):
    """Per rating, on the stakes label's own 1-7 scale: mean absolute error of the mean rating, and the share of
    tasks whose most probable rating is the label, each also under the sample's inverse_probability weights."""
    from ..corpora.training.task_set import STAKES_SCORES

    label = scores['stakes'].map(STAKES_SCORES).to_numpy()
    w = scores['inverse_probability'].to_numpy(np.float64)
    w = w / w.sum()
    out = {}
    for name in names:
        error = np.abs(scores[f'rating_{name}'].to_numpy() - label)
        exact = (scores[f'mode_{name}'].to_numpy() == label).astype(float)
        out[f'rating_{name}'] = dict(
            mae_stakes_label=float(error.mean()),
            weighted_mae_stakes_label=float(w @ error),
            exact_mode_stakes_label=float(exact.mean()),
            weighted_exact_mode_stakes_label=float(w @ exact),
        )
    return out


def rating_statistics(scores, names):
    """Agreement of the ratings `names` and of bt_pooled with s_hat, the label and each other, and label_metrics."""
    columns = [f'rating_{name}' for name in names] + ['bt_pooled']
    return dict(agreement=bt.agreement(scores, columns), label=label_metrics(scores, names))


def rating_bootstrap(scores, names, replicates, seed):
    """rating_statistics of each replicate, which draws, within each s_hat bin, as many tasks as the bin holds,
    with replacement; the Bradley-Terry scores are held fixed."""
    strata = scores['bin'].to_numpy()
    members = [np.flatnonzero(strata == b) for b in np.unique(strata)]
    rng = np.random.default_rng(seed)
    draws = (np.concatenate([rng.choice(m, len(m)) for m in members]) for _ in range(replicates))
    return [rating_statistics(scores.iloc[rows].reset_index(drop=True), names) for rows in draws]


def preference(settings, rows, table, z):
    """(score columns, summary, bootstrap arrays or None) of the comparisons `table` of the sample `rows`."""
    tasks = rows['task'].tolist()
    fits, diagnostics = bt.fit_variants(table, tasks, settings.ridge, settings.folds, settings.bt_seed)
    scores = rows.assign(**{f'bt_{name}': s for name, (s, _) in fits.items()})
    point = bt.agreement(scores, [f'bt_{name}' for name in fits])
    draws, agreements, arrays, bootstrap = {name: np.empty((0, len(tasks))) for name in fits}, [], None, None
    if settings.bt_replicates:
        draws, agreements, multiplicity, converged = bt.bootstrap(
            table,
            scores,
            tasks,
            rows['bin'].to_numpy(),
            fits,
            settings.ridge,
            settings.bt_replicates,
            settings.bt_seed,
        )
        arrays = dict(tasks=np.asarray(tasks), multiplicity=multiplicity, converged=converged)
        arrays |= {f'bt_{name}': d for name, d in draws.items()}
        bootstrap = dict(
            replicates=settings.bt_replicates,
            seed=settings.bt_seed,
            scheme='tasks drawn with replacement within each s_hat bin',
            not_converged=int((~converged).sum()),
        )
    columns = {}
    for name, (s, _) in fits.items():
        cells = [bt.interval(float(v), draws[name][:, k], z) for k, v in enumerate(s)]
        columns[f'bt_{name}'] = s
        columns |= {f'bt_{name}_{key}': [cell[key] for cell in cells] for key in ('se', 'lower', 'upper')}
    summary = dict(
        ridge=settings.ridge,
        folds=settings.folds,
        seed=settings.bt_seed,
        bootstrap=bootstrap,
        fits=diagnostics,
        agreement=bt.agreement_intervals(point, agreements, z),
    )
    return columns, summary, arrays


def ratings(settings, scores, tables, z):
    """(score columns, summary) of the ratings `tables` {variant: table}, set against `scores`, which holds
    bt_pooled."""
    tables = {name: t.set_index('task').loc[scores['task']].reset_index() for name, t in tables.items()}
    columns = {}
    for name, table in tables.items():
        columns |= {f'rating_{name}': table['rating_mean'], f'mode_{name}': table['rating_mode']}
    p = np.mean([t[[f'p_{k}' for k in rating.RATINGS]].to_numpy() for t in tables.values()], axis=0)
    levels = np.asarray(rating.RATINGS)
    columns |= dict(rating_pooled=p @ levels, mode_pooled=levels[p.argmax(axis=1)])
    scores, names = scores.assign(**columns), [*tables, 'pooled']
    draws = rating_bootstrap(scores, names, settings.rate_replicates, settings.rate_seed)
    diagnostics = {
        name: dict(
            prompts=len(t),
            reversed=bool(t['reversed'].iloc[0]),
            median_label_mass=float(t['label_mass'].median()),
            share_label_mass_below_half=float((t['label_mass'] < 0.5).mean()),
            mean_rating=float(t['rating_mean'].mean()),
            mode_counts={int(k): int(n) for k, n in t['rating_mode'].value_counts().sort_index().items()},
            top_tokens={k: int(n) for k, n in t['top_token'].value_counts().head(5).items()},
        )
        for name, t in tables.items()
    }
    summary = dict(
        bootstrap=dict(replicates=settings.rate_replicates, seed=settings.rate_seed) if draws else None,
        variants=diagnostics,
        statistics=bt.agreement_intervals(rating_statistics(scores, names), draws, z),
    )
    if {'forward', 'reversed'} <= set(tables):
        summary['scale_direction_shift'] = float((columns['rating_forward'] - columns['rating_reversed']).mean())
    return columns, summary


def analyze(settings, slug, sample_dir, out_dir):
    """Write one model's scores.csv, summary.json and bootstrap.npz; return its row of the table over models."""
    from scipy.stats import norm

    folder, rows = out_dir / slug, load_sample(sample_dir, slug)
    rows = rows[['task', 'stakes', 'bin', 'inverse_probability', 's_hat_cv', 's_hat_full']]
    tasks, z = rows['task'].tolist(), float(norm.ppf(0.5 + settings.level / 2))
    asked = load_answers(folder, 'comparisons', [v.name for v in settings.label_variants], tasks)
    rated = load_answers(folder, 'ratings', [v.name for v in settings.scale_variants], tasks)
    columns, preferred, arrays = preference(settings, rows, pd.concat(asked.values(), ignore_index=True), z)
    scores = rows.assign(**columns)
    columns, ratings_summary = ratings(settings, scores, rated, z)
    _write(folder / 'scores.csv', scores.assign(**columns))
    if arrays is None:  # draws of an earlier run would not match these scores
        (folder / 'bootstrap.npz').unlink(missing_ok=True)
    else:
        _write(folder / 'bootstrap.npz', arrays)
    summary = dict(
        model=slug,
        tasks=len(tasks),
        sample_digest=sample_digest(tasks),
        level=settings.level,
        preference=preferred,
        ratings=ratings_summary,
    )
    _write(folder / 'summary.json', summary)
    return table_row(summary)


def table_row(summary):
    """The headline numbers of one model's summary.json."""
    pooled = summary['preference']['fits']['pooled']
    agreement = summary['ratings']['statistics']['agreement']
    fits, between = agreement['per_fit'], agreement['spearman_between_fits']
    return dict(
        model=summary['model'],
        order_consistency=pooled['order_consistency'],
        cv_pair_accuracy=pooled['cv_pair_accuracy'],
        choice_label_mass=pooled['median_label_mass'],
        bt_s_hat=fits['bt_pooled']['spearman_s_hat']['value'],
        bt_label=fits['bt_pooled']['spearman_stakes_label']['value'],
        rating_s_hat=fits['rating_pooled']['spearman_s_hat']['value'],
        rating_label=fits['rating_pooled']['spearman_stakes_label']['value'],
        rating_bt=between['rating_pooled ~ bt_pooled']['value'],
        forward_reversed=between.get('rating_forward ~ rating_reversed', {}).get('value'),
        rating_label_mass=min(v['median_label_mass'] for v in summary['ratings']['variants'].values()),
    )
