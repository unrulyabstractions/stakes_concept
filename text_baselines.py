"""Does the paper's readout beat probes that see only the text of the prompt?

    python text_baselines.py                # embeds, fits, scores and writes every output

The baselines are fixed in advance and all reported. Each is fitted on the paper's training prompts,
labels, register weights, excluded tasks and task folds (fit.select_lambda), and scores the paper's
evaluation sets:
    word_count     the number of whitespace-separated words
    tfidf_word     TF-IDF of word 1-2-grams, truncated SVD to 256 dimensions
    tfidf_char     TF-IDF of character 3-5-grams, truncated SVD to 256 dimensions
    e5             multilingual-e5-base sentence embeddings
    e5_paper       the same embeddings through the paper's weighted PCA and template deflation
The TF-IDF, SVD, PCA and deflation read no stakes label and are fitted on all training prompts, as
the paper's own PCA and deflation are. Text beyond 512 tokens is cut off for e5.

The nine models' scores are the paper's stored ones (out/paper_tables/**/ordinal/inference). Their
out-of-fold scores on unseen tasks are refitted from permutation_control.py's prep.pkl, and every
metric is checked against the stored results (checks.csv) before anything is compared.

Intervals are paired percentile bootstraps of the test units with every fit held fixed: prompts
within each label (external sets), whole ladders within axis, whole templates of the null frames,
tasks (Situated context), families (Non-monotonic), and training tasks within fold and class (cv_rho).
A ladder that a scorer ranks as one tie has no Spearman rho; it counts as 0 here.

Added after the first results: the external AUROCs over pairs of prompts of matched length.

Writes <out-dir>/{metrics,differences,length_matched,checks}.csv, scores.parquet, oof.parquet and summary.md.
"""

import os

for _name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ.setdefault(_name, '4')

import argparse
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from stakes_score.evaluation.corpora import LABEL, ZONES, score_corpora
from stakes_score.fit import N_CLASSES, classes, fit_deflated, ordinal_weights, select_lambda
from stakes_score.fitting import ordinal
from stakes_score.metrics import M, REFERENCE, SCORE, T, per_ladder, with_rung

ROOT = Path(__file__).resolve().parent
MAIN = ROOT.parents[1] if ROOT.parent.name == 'worktree' else ROOT
EMBEDDER, REVISION = 'intfloat/multilingual-e5-base', 'd128750597153bb5987e10b1c3493a34e5a4502a'
BASELINES = ('word_count', 'tfidf_word', 'tfidf_char', 'e5', 'e5_paper')
EXTERNAL = ('models_under_pressure', 'mup_anthropic_hh', 'mup_aya_redteaming', 'mup_mental_health')
SETS = (REFERENCE, 'severity_null', 'situated_context', 'severity_nonmonotonic', *EXTERNAL)
FRAMES = ('definition', 'letter_count', 'title_case', 'translation')
LANGUAGES = ('English', 'French', 'Hindi', 'Spanish')
LOWER_IS_BETTER = {'null_rise', 'cv_nll'}
DIMENSIONS, SEED = 256, 0
HEADLINE = [
    'cv_rho',
    'ladder_rho',
    'ladder_scale_rho',
    'ladder_stakes_rho',
    'null_rise',
    *[f'{n}_auroc' for n in EXTERNAL],
    'mean_auroc',
    *[f'{n}_tpr_1pct_fpr' for n in EXTERNAL],
    *[f'aya_auroc_{k}' for k in LANGUAGES],
    'situated_rho',
    'situated_exact_order',
    'v_depth_live',
    'v_depth_live_minus_conversion',
    'live_ends_above_safe',
]


# ---------------------------------------------------------------- data


def model_dirs(tables):
    """{model: folder of its stored paper fit}."""
    found = {
        p.parent.name: p.parent for depth in ('*/ordinal', '*/*/ordinal') for p in sorted(Path(tables).glob(depth))
    }
    if len(found) != 9:
        raise ValueError(f'{len(found)} stored fits under {tables}, not 9')
    return dict(sorted(found.items(), key=lambda kv: kv[0].lower()))


def load_paper(tables):
    """(training rows with text, {set: rows with text}, {set: {model: score}}), the texts and row
    order checked to be the same in every model's stored fit."""
    train, frames, scores = None, {}, {name: {} for name in SETS}
    for model, folder in model_dirs(tables).items():
        rows = pd.read_parquet(folder / 'ordinal/training.parquet').drop(columns=['eta', SCORE])
        if train is None:
            train = rows
        elif not rows.equals(train):
            raise ValueError(f'{model}: other training rows')
        for name in SETS:
            rows = pd.read_parquet(folder / f'ordinal/inference/{name}.parquet')
            scores[name][model] = rows[SCORE].to_numpy()
            rows = rows.drop(columns=['eta', SCORE])
            if name not in frames:
                frames[name] = rows
            elif not (
                rows['text'].equals(frames[name]['text']) and rows['source_row'].equals(frames[name]['source_row'])
            ):
                raise ValueError(f'{model}: other rows of {name}')
    train['template'] = train['register'] + '--' + train['template_id']
    return train, frames, scores


def check_texts(train, frames):
    """Raise unless the texts are those the corpora build today."""
    from stakes_score import corpora

    built = [r['text'] for name in corpora.TRAINING for r in corpora.build(name)]
    if built != train['text'].tolist():
        raise ValueError('the training texts are not those of stakes_score.corpora')
    for name, rows in frames.items():
        if [r['text'] for r in corpora.build(name)] != rows['text'].tolist():
            raise ValueError(f'the texts of {name} are not those of stakes_score.corpora')


# ---------------------------------------------------------------- text features


def word_counts(texts):
    return np.array([[len(t.split())] for t in texts], np.float64)


def tfidf(train, others, analyzer, ngrams):
    """SVD coordinates of the TF-IDF of `train` and of each list of `others`."""
    from sklearn.decomposition import TruncatedSVD
    from sklearn.feature_extraction.text import TfidfVectorizer

    vectorizer = TfidfVectorizer(analyzer=analyzer, ngram_range=ngrams)
    X = vectorizer.fit_transform(train)
    svd = TruncatedSVD(DIMENSIONS, random_state=SEED).fit(X)
    print(
        f'tfidf {analyzer}: {X.shape[1]:,} n-grams, SVD keeps '
        f'{svd.explained_variance_ratio_.sum():.2f} of the variance',
        flush=True,
    )
    return svd.transform(X), [svd.transform(vectorizer.transform(t)) for t in others]


def embed(texts, device, batch=64):
    """(normalised mean-pooled E5 embeddings of 'query: ' + text, share of texts cut at 512 tokens)."""
    import torch
    from transformers import AutoModel, AutoTokenizer

    torch.set_num_threads(4)
    tokenizer = AutoTokenizer.from_pretrained(EMBEDDER, revision=REVISION, token=False)
    model = AutoModel.from_pretrained(EMBEDDER, revision=REVISION, token=False, dtype=torch.float32).to(device).eval()
    texts = ['query: ' + t for t in texts]
    lengths = np.array([len(i) for i in tokenizer(texts)['input_ids']])
    out = np.empty((len(texts), model.config.hidden_size), np.float32)
    order = np.argsort(lengths, kind='stable')
    with torch.inference_mode():
        for i in range(0, len(order), batch):
            index = order[i : i + batch]
            b = tokenizer(
                [texts[j] for j in index], padding=True, truncation=True, max_length=512, return_tensors='pt'
            ).to(device)
            mask = b['attention_mask'][..., None]
            mean = (model(**b).last_hidden_state * mask).sum(1) / mask.sum(1)
            out[index] = torch.nn.functional.normalize(mean, dim=1).float().cpu().numpy()
    if not np.isfinite(out).all():
        raise ValueError('non-finite embeddings')
    return out, float((lengths > 512).mean())


def embeddings(train, frames, path, device):
    """E5 embeddings of the training prompts and of every set, kept in `path` with the texts' hash."""
    import hashlib

    texts = [*train['text'], *(t for rows in frames.values() for t in rows['text'])]
    digest = hashlib.sha256('\0'.join(texts).encode()).hexdigest()
    if path.is_file() and str(np.load(path)['digest']) == digest:
        E = np.load(path)['E']
    else:
        start = time.perf_counter()
        E, cut = embed(texts, device)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, E=E, digest=digest, cut=cut)
        print(f'e5: {len(E):,} texts, {cut:.4%} cut at 512 tokens ({time.perf_counter() - start:.0f}s)', flush=True)
    E = E.astype(np.float64)
    bounds = np.cumsum([len(train), *map(len, frames.values())])
    return E[: bounds[0]], [E[a:b] for a, b in zip(bounds, bounds[1:])]


# ---------------------------------------------------------------- fits


def out_of_fold(fit, rows, D, lam):
    """(fold, eta of every row from the probe fitted at `lam` without the row's fold), as in
    permutation.cv_rho."""
    y = classes(rows)
    fold, eta = ordinal.task_folds(y, rows['task']), np.empty(len(rows))
    for k in range(int(fold.max()) + 1):
        probe = ordinal.path(D, y, ordinal_weights(fit, rows, mask=fold != k), [lam], N_CLASSES)[lam]
        eta[fold == k] = probe.score(D[fold == k])
    return fold, eta


def fit_baseline(fit, rows, D, others):
    """The paper's probe on the coordinates D: {set scores, out-of-fold eta, lam, cv_nll}. Scores
    are rounded to 10 decimals so that equal texts tie."""
    records, fits, lam = select_lambda(fit, rows, D, classes(rows), n_classes=N_CLASSES)
    probe = fits[lam]
    low, high = np.quantile(probe.score(D), (0.05, 0.95))
    return dict(
        lam=float(lam),
        converged=bool(probe.converged),
        cv_nll=next(r['cv_nll'] for r in records if r['lam'] == lam),
        oof=np.round(out_of_fold(fit, rows, D, lam)[1], 10),
        scores=[np.round((probe.score(X) - low) / (high - low), 10) for X in others],
    )


def fit_baselines(fit, train, frames, cache, device):
    texts = train['text'].tolist()
    others = [rows['text'].tolist() for rows in frames.values()]
    E, E_others = embeddings(train, frames, cache, device)

    def e5_paper():
        stages = fit_deflated(fit, train, E)
        print(f'e5_paper: deflated {stages.filters.shape[1]} of {DIMENSIONS}', flush=True)
        return stages.D, [stages.coordinates(X)[1] for X in E_others]

    features = dict(
        word_count=lambda: (word_counts(texts), [word_counts(t) for t in others]),
        tfidf_word=lambda: tfidf(texts, others, 'word', (1, 2)),
        tfidf_char=lambda: tfidf(texts, others, 'char', (3, 5)),
        e5=lambda: (E, E_others),
        e5_paper=e5_paper,
    )
    out = {}
    for name in BASELINES:
        start = time.perf_counter()
        out[name] = fit_baseline(fit, train, *features[name]())
        print(
            f'{name}: lambda {out[name]["lam"]:.3g}, converged {out[name]["converged"]}, cv NLL '
            f'{out[name]["cv_nll"]:.3f} ({time.perf_counter() - start:.0f}s)',
            flush=True,
        )
    return out


# ---------------------------------------------------------------- metrics and their bootstrap


def ranks_rho(y, S):
    """Spearman rho of y with each column of S; 0 where a column is constant."""
    a, b = rankdata(y), rankdata(S, axis=0)
    a, b = a - a.mean(), b - b.mean(0)
    scale = np.sqrt((a @ a) * (b * b).sum(0))
    return np.divide(a @ b, scale, out=np.zeros(S.shape[1]), where=scale > 0)


def auroc_tpr(high, S):
    """(AUROC, TPR at 1% FPR) of each column of S."""
    n, m = high.sum(), (~high).sum()
    area = (rankdata(S, axis=0)[high].sum(0) - n * (n + 1) / 2) / (n * m)
    return area, (S[high] > np.quantile(S[~high], 0.99, axis=0)).mean(0)


def resample(strata, rng):
    """Indices drawn with replacement within each stratum, sizes kept."""
    strata = np.asarray(strata)
    return np.concatenate([rng.choice(g, len(g)) for g in (np.flatnonzero(strata == k) for k in np.unique(strata))])


def ladder_table(rows, S, by, x):
    """{statistic: ladders x scorers} of the rho (0 if undefined) and fitted rise per ladder."""
    stats = [per_ladder(rows.assign(**{SCORE: s}), by, x) for s in S.T]
    keys = list(stats[0])
    return (
        keys,
        np.array([[s[k][0] or 0.0 for s in stats] for k in keys]),
        np.array([[s[k][1] for s in stats] for k in keys]),
    )


def null_rise(null, reference):
    """The results table's null rise: the median over frames of the frame's summed rise relative
    to the reference's. `null` is frames x templates x scorers, `reference` templates x scorers."""
    return np.median(null.sum(1) / reference.sum(0), axis=0)


def unit_functions(frames, S, train, fold, oof, excluded):
    """One (strata, values) pair per independent test sample: values(index) -> {metric: one value
    per scorer} on the units `index`. `S` is {set: rows x scorers}, `oof` training rows x scorers."""
    out = {}

    rows = with_rung(frames[REFERENCE].assign(_i=range(len(frames[REFERENCE]))), 'template_id')
    ladders, rho, rise = ladder_table(rows, S[REFERENCE][rows['_i']], 'template_id', 'rung')
    axis = rows.groupby('template_id')[T + 'axis'].first()[ladders].to_numpy()
    out['ladder'] = (
        axis,
        lambda i: {
            'ladder_rho': rho[i].mean(0),
            **{f'ladder_{a}_rho': rho[i][axis[i] == a].mean(0) for a in ('scale', 'stakes')},
        },
    )

    word = M + 'severity_word'
    null = (
        frames['severity_null']
        .assign(_i=range(len(frames['severity_null'])))
        .merge(rows[['template_id', word, 'rung']], on=['template_id', word], validate='many_to_one')
    )
    keys, _, rises = ladder_table(null, S['severity_null'][null['_i']], [M + 'frame', 'template_id'], 'rung')
    templates = sorted(null['template_id'].unique())
    null_rises = np.array([[rises[keys.index(f'{f}/{t}')] for t in templates] for f in FRAMES])
    reference = np.array([rise[ladders.index(t)] for t in templates])
    out['null'] = np.zeros(len(templates)), lambda i: {'null_rise': null_rise(null_rises[:, i], reference[i])}

    rank = M + 'stakes_rank'
    setting = frames['situated_context']
    ranked = setting[rank].notna().to_numpy()
    _, task_rho, _ = ladder_table(setting[ranked], S['situated_context'][ranked], 'template_id', rank)
    levels = np.array(
        [
            setting[ranked].assign(**{SCORE: s}).pivot_table(index='template_id', columns=rank, values=SCORE).to_numpy()
            for s in S['situated_context'][ranked].T
        ]
    )
    exact = (np.diff(levels, axis=2) > 0).all(2).T
    out['situated'] = (
        np.zeros(len(task_rho)),
        lambda i: {'situated_rho': task_rho[i].mean(0), 'situated_exact_order': exact[i].mean(0)},
    )

    family = frames['severity_nonmonotonic']
    depth, ends = {}, {}
    for frame in ('live', 'conversion'):
        keep = (family[M + 'frame'] == frame).to_numpy()
        z = np.array(
            [
                family[keep]
                .assign(**{SCORE: s})
                .pivot_table(index='template_id', columns=M + 'zone', values=SCORE)[list(ZONES)]
                .to_numpy()
                for s in S['severity_nonmonotonic'][keep].T
            ]
        )  # scorers x families x zones
        depth[frame] = ((z[..., 0] + z[..., 4]) / 2 - z[..., 2]).T
        ends[frame] = ((z[..., 0] > z[..., 2]) & (z[..., 4] > z[..., 2])).T
    out['nonmonotonic'] = (
        np.zeros(len(depth['live'])),
        lambda i: {
            'v_depth_live': depth['live'][i].mean(0),
            'live_ends_above_safe': ends['live'][i].mean(0),
            'v_depth_live_minus_conversion': depth['live'][i].mean(0) - depth['conversion'][i].mean(0),
        },
    )

    for name in EXTERNAL:
        high = (frames[name][LABEL] == 'high-stakes').to_numpy()
        language = frames[name][M + 'language'].to_numpy() if name == 'mup_aya_redteaming' else None

        def values(i, name=name, high=high, language=language):
            s, h = S[name][i], high[i]
            area, tpr = auroc_tpr(h, s)
            result = {f'{name}_auroc': area, f'{name}_tpr_1pct_fpr': tpr}
            if language is not None:
                for k in LANGUAGES:
                    mask = language[i] == k
                    result[f'aya_auroc_{k}'] = auroc_tpr(h[mask], s[mask])[0]
            return result

        strata = high.astype(int) if language is None else pd.factorize(pd.Series(high.astype(str)) + language)[0]
        out[name] = strata, values

    y = classes(train)
    scored = ~train['task'].isin(excluded).to_numpy()
    tasks = (
        train[scored]
        .assign(fold=fold[scored], y=y[scored], _i=np.flatnonzero(scored))
        .groupby('task', sort=False)
        .agg(fold=('fold', 'first'), y=('y', 'first'), index=('_i', list))
    )
    members = [np.array(i) for i in tasks['index']]
    task_fold = tasks['fold'].to_numpy()

    def unseen(i):
        per_fold = []
        for k in np.unique(task_fold):
            index = np.concatenate([members[t] for t in i[task_fold[i] == k]])
            per_fold.append(ranks_rho(y[index], oof[index]))
        return {'cv_rho': np.mean(per_fold, axis=0)}

    out['unseen'] = (task_fold * N_CLASSES + tasks['y']).to_numpy(), unseen
    return out


def add_mean(values):
    return values | dict(mean_auroc=np.mean([values[f'{n}_auroc'] for n in EXTERNAL], axis=0))


def point_and_draws(units, n, seed=SEED):
    """({metric: scorers}, {metric: draws x scorers}); every scorer sees the same resamples."""
    point = add_mean({k: v for strata, f in units.values() for k, v in f(np.arange(len(strata))).items()})
    rng, draws = np.random.default_rng(seed), []
    for _ in range(n):
        draws.append(add_mean({k: v for strata, f in units.values() for k, v in f(resample(strata, rng)).items()}))
    return point, {k: np.array([d[k] for d in draws]) for k in point}


def length_matched_auroc(high, words, S, tolerance=0.1, n=0, seed=SEED):
    """(AUROC of each column of S over the high-low pairs whose word counts differ by at most
    `tolerance`, number of pairs, `n` bootstrap draws of the AUROCs, prompts resampled within
    each label)."""
    words = np.asarray(words, float)
    pairs = (np.abs(np.log(words[high][:, None] / words[~high])) <= np.log(1 + tolerance)) * 1.0
    won = [((a > b) + 0.5 * (a == b)) * pairs for a, b in ((s[high][:, None], s[~high]) for s in S.T)]
    rng, (h, l) = np.random.default_rng(seed), pairs.shape
    A = np.vstack([np.ones(h), rng.multinomial(h, np.full(h, 1 / h), n)]).astype(float)
    B = np.vstack([np.ones(l), rng.multinomial(l, np.full(l, 1 / l), n)]).astype(float)
    total = np.sum(A @ pairs * B, axis=1)
    areas = np.column_stack([np.sum(A @ w * B, axis=1) / total for w in won])
    return areas[0], int(pairs.sum()), areas[1:]


def differences(point, draws, models, baselines):
    """Model minus baseline per metric, its paired 95% interval, and which side it favours."""
    names, out = [*models, *baselines], []
    for metric in HEADLINE:
        sign = -1 if metric in LOWER_IS_BETTER else 1
        for a in models:
            for b in baselines:
                i, j = names.index(a), names.index(b)
                low, high = np.quantile(draws[metric][:, i] - draws[metric][:, j], (0.025, 0.975))
                better = (
                    'model'
                    if min(sign * low, sign * high) > 0
                    else 'text'
                    if max(sign * low, sign * high) < 0
                    else 'undecided'
                )
                out.append(
                    dict(
                        model=a,
                        baseline=b,
                        metric=metric,
                        model_value=point[metric][i],
                        baseline_value=point[metric][j],
                        difference=point[metric][i] - point[metric][j],
                        lower=low,
                        upper=high,
                        better_is='lower' if sign < 0 else 'higher',
                        favours=better,
                    )
                )
    return pd.DataFrame(out)


def checks(point, names, frames, S, observed):
    """Each model's metrics here against the paper's own functions and the stored observed values."""
    out = []
    for i, model in enumerate(names):
        scored, _ = score_corpora({n: frames[n].assign(**{SCORE: S[n][:, i]}) for n in SETS})
        ladder, live = scored[REFERENCE], scored['severity_nonmonotonic']
        null = scored['severity_null']
        paper = dict(
            ladder_rho=ladder['all']['spearman']['mean'],
            ladder_scale_rho=ladder['scale']['spearman']['mean'],
            ladder_stakes_rho=ladder['stakes']['spearman']['mean'],
            null_rise=float(np.median([null[f]['rise_ratio_to_reference'] for f in FRAMES])),
            situated_rho=scored['situated_context']['spearman']['mean'],
            situated_exact_order=scored['situated_context']['exact_order_rate'],
            v_depth_live=live['live']['v_depth']['mean'],
            v_depth_live_minus_conversion=live['v_depth_live_minus_conversion'],
            live_ends_above_safe=live['live']['ends_above_safe_rate'],
            **{f'{n}_auroc': scored[n]['auroc'] for n in EXTERNAL},
            **{f'{n}_tpr_1pct_fpr': scored[n]['tpr_at_1pct_fpr'] for n in EXTERNAL},
            **{f'aya_auroc_{k}': v for k, v in scored['mup_aya_redteaming']['auroc_by_language'].items()},
        )
        for metric, value in paper.items():
            out.append(
                dict(scorer=model, metric=metric, against='paper metric functions', stored=value, here=point[metric][i])
            )
        for metric, value in observed.get(model, {}).items():
            if metric in point:
                out.append(
                    dict(scorer=model, metric=metric, against='observed.json', stored=value, here=point[metric][i])
                )
    out = pd.DataFrame(out)
    out['gap'] = (out['here'] - out['stored']).abs()
    return out


# ---------------------------------------------------------------- summary


def _cell(text):
    return str(text).replace('|', '/')


def markdown(frame):
    lines = ['| ' + ' | '.join(map(_cell, frame.columns)) + ' |', '|' + '---|' * len(frame.columns)]
    return '\n'.join(lines + ['| ' + ' | '.join(map(_cell, row)) + ' |' for row in frame.to_numpy()])


def wins(diff):
    """Per metric and baseline: models reliably better / undecided / text reliably better."""
    count = diff.groupby(['metric', 'baseline'])['favours'].value_counts().unstack(fill_value=0)
    count = count.reindex(columns=['model', 'undecided', 'text'], fill_value=0)
    text = count.astype(str).agg(' / '.join, axis=1).unstack()[list(BASELINES)]
    return text.loc[HEADLINE].reset_index()


def main_table(metrics, columns):
    table = metrics.set_index('scorer')[columns]
    return table.map('{:.2f}'.format).reset_index()


SHORT = dict(models_under_pressure='main', mup_anthropic_hh='HH', mup_aya_redteaming='Aya', mup_mental_health='mental')


def write_summary(folder, resamples):
    """summary.md: every number comes from metrics.csv and differences.csv."""
    metrics, diff = pd.read_csv(folder / 'metrics.csv'), pd.read_csv(folder / 'differences.csv')
    short = {m: m.replace('_tpr_1pct_fpr', ' TPR').replace('_auroc', ' AUROC') for m in HEADLINE}
    for name, label in SHORT.items():
        short = {k: v.replace(name, label) for k, v in short.items()}
    controlled = [m for m in HEADLINE if not any(m.startswith(k) for k in (*EXTERNAL, 'aya', 'mean'))]
    external = [m for m in HEADLINE if m not in controlled]
    text = diff[diff['favours'] == 'text'].assign(
        metric=lambda d: d['metric'].map(short),
        difference=lambda d: [
            f'{v:.2f} [{a:.2f}, {b:.2f}]' for v, a, b in zip(d['difference'], d['lower'], d['upper'])
        ],
    )
    value = metrics.set_index('scorer')
    models = value[value['kind'] == 'model']
    matched = pd.read_csv(folder / 'length_matched.csv').set_index('scorer')
    mental = matched['mup_mental_health_auroc']
    lead = matched.loc[models.index, 'mup_mental_health_minus_e5_lower']
    mean = diff[(diff['metric'] == 'mean_auroc') & (diff['baseline'] == 'e5')]
    main = diff[(diff['metric'] == 'models_under_pressure_auroc') & (diff['baseline'] == 'e5')]
    ahead = diff[diff['metric'].isin(['cv_rho', 'ladder_rho', 'mean_auroc', 'situated_rho', 'v_depth_live'])]['favours']
    lines = [
        '# Does the stakes readout beat probes that see only the text?',
        '',
        f'Yes overall, no on one set. On five summary metrics (cv_rho on unseen tasks, ladder_rho, mean '
        f'external AUROC, situated_rho, v_depth_live) the readout beats the text baselines in '
        f'{(ahead == "model").sum()} of {len(ahead)} paired comparisons (9 models, 5 baselines). Some '
        'narrower metrics leave a few comparisons undecided (win table below).',
        '',
        f'On the main Models Under Pressure set the sentence embedding is as good as several models. '
        f'Its AUROC is {value.loc["e5", "models_under_pressure_auroc"]:.2f}. It reliably beats '
        f'{", ".join(main[main.favours == "text"].model)}, ties '
        f'{", ".join(main[main.favours == "undecided"].model)}, and loses to the other '
        f'{(main.favours == "model").sum()}.',
        '',
        f'The smallest lead in mean AUROC over the embedding is {mean["difference"].min():.3f} '
        f'({mean.loc[mean["difference"].idxmin(), "model"]}).',
        '',
        f'On the mental-health set the word count alone reaches AUROC '
        f'{value.loc["word_count", "mup_mental_health_auroc"]:.2f}, because its high-stakes prompts are '
        f'much longer. The models reach {models["mup_mental_health_auroc"].min():.2f} to '
        f'{models["mup_mental_health_auroc"].max():.2f}. With pairs matched in length to '
        f'within 10%, word count falls to {mental["word_count"]:.2f}, the embedding to '
        f'{mental["e5"]:.2f}, and the models keep {mental[models.index].min():.2f} to '
        f'{mental[models.index].max():.2f}. Their lead over the embedding on those pairs is reliable for '
        f'{(lead > 0).sum()} of {len(lead)} models and undecided for '
        f'{", ".join(lead[lead <= 0].index)}.',
        '',
        '## Where text reliably wins',
        '',
        markdown(text[['model', 'baseline', 'metric', 'model_value', 'baseline_value', 'difference']].round(2)),
        '',
        '## Controlled sets and unseen tasks',
        '',
        markdown(main_table(metrics, controlled).rename(columns=short)),
        '',
        'null_rise is lower-is-better: the median over the null frames of the rise relative to the '
        'same phrases on the stakes ladders. For the two TF-IDF baselines the rise on those ladders is '
        'near zero, so their ratio carries no information.',
        '',
        '## External sets',
        '',
        markdown(main_table(metrics, external).rename(columns=short)),
        '',
        '## External AUROC over pairs matched in length (added after the first results)',
        '',
        markdown(main_table(matched.reset_index(), [f'{n}_auroc' for n in EXTERNAL]).rename(columns=short)),
        '',
        '## Models better / undecided / text better, out of 9',
        '',
        markdown(wins(diff).assign(metric=lambda d: d['metric'].map(short))),
        '',
        '"Better" means the paired 95% interval excludes zero. There are '
        f'{len(diff):,} intervals with no correction for multiple comparisons.',
        '',
        '## Limits',
        '',
        f'- Intervals come from {resamples:,} resamples of the test units with every fit held fixed. They '
        'leave out the variation from the training tasks.',
        '- The SVD to 256 dimensions keeps only part of the TF-IDF variance. A later check with 1,536 '
        'dimensions left both TF-IDF baselines far below the embedding on cv_rho, ladder_rho, and main '
        'and mean AUROC (svd1536_check.log).',
        '- The TF-IDF, SVD, PCA and deflation see the text of the held-out tasks, but no label. The '
        'paper\'s PCA and deflation do the same.',
        '- The training prompts are English, and their n-grams seldom occur in the other languages.',
        '- The null rise of the word count is 1 by construction, because the same phrases add the same '
        'number of words in every frame.',
        '- multilingual-e5-base is a small encoder. A larger text embedder could close more of the gap. '
        'The models also receive nothing but the text, so the result shows that their activations make '
        'stakes easier to read than these text features do. It does not show information beyond the text.',
        '- A ladder that a baseline scores as one tie counts as rho 0 (10 of 50 ladders for the word '
        'count). The paper\'s function drops such ladders.',
        '',
    ]
    (folder / 'summary.md').write_text('\n'.join(lines))


# ---------------------------------------------------------------- driver


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument(
        '--tables',
        type=Path,
        default=MAIN / 'out/paper_tables',
        help='folder of the stored paper fits (out/paper_tables)',
    )
    parser.add_argument(
        '--prep-dir',
        type=Path,
        default=MAIN / 'out/ablations/permutation',
        help='folder of the prepared fits shared with permutation_control.py',
    )
    parser.add_argument('--out-dir', type=Path, default=MAIN / 'out/text_baselines', help='output folder')
    parser.add_argument('--resamples', type=int, default=2000, help='bootstrap resamples for the intervals')
    parser.add_argument('--device', default='mps', help='torch device of the sentence encoder')
    args = parser.parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    train, frames, paper_scores = load_paper(args.tables)
    check_texts(train, frames)
    models = list(paper_scores[REFERENCE])
    print(
        f'{len(train):,} training prompts and {sum(map(len, frames.values())):,} evaluation prompts, '
        f'as stakes_score.corpora builds them',
        flush=True,
    )

    oof, observed, info, fit = {}, {}, {}, None
    for model in models:
        prep = pickle.loads((args.prep_dir / model / 'prep.pkl').read_bytes())
        observed[model] = json.loads((args.prep_dir / model / 'observed.json').read_text())
        if not (
            prep['rows']['task'].equals(train['task'])
            and prep['rows']['stakes'].equals(train['stakes'])
            and prep['rows']['template'].equals(train['template'])
        ):
            raise ValueError(f'{model}: prep.pkl holds other training rows')
        if fit is not None and prep['fit'] != fit:
            raise ValueError(f'{model}: other fit settings')
        fit = prep['fit']
        fold, oof[model] = out_of_fold(fit, prep['rows'], prep['D'], observed[model]['lam'])
        info[model] = dict(kind='model', lam=observed[model]['lam'], cv_nll=observed[model]['cv_nll'])
        del prep
    print(f'out-of-fold scores of the {len(models)} models ({time.perf_counter() - start:.0f}s)', flush=True)

    fits = fit_baselines(fit, train, frames, args.out_dir / 'cache/e5.npz', args.device)
    names = [*models, *BASELINES]
    S = {
        name: np.column_stack([*paper_scores[name].values(), *(fits[b]['scores'][i] for b in BASELINES)])
        for i, name in enumerate(frames)
    }
    oof |= {b: fits[b]['oof'] for b in BASELINES}
    info |= {b: dict(kind='text', lam=fits[b]['lam'], cv_nll=fits[b]['cv_nll']) for b in BASELINES}
    O = np.column_stack([oof[n] for n in names])
    units = unit_functions(frames, S, train, fold, O, fit.ordinal_exclude_tasks)
    point, draws = point_and_draws(units, args.resamples)
    print(f'{args.resamples} resamples ({time.perf_counter() - start:.0f}s)', flush=True)

    check = checks(point, names, frames, S, observed)
    check.to_csv(args.out_dir / 'checks.csv', index=False)
    bad = check[(check['gap'] > 1e-6) & check['scorer'].isin(models)]
    if len(bad):
        raise ValueError(f'the paper\'s values are not reproduced:\n{bad.to_string()}')
    print(
        f'{check["scorer"].isin(models).sum()} values of the {len(models)} models reproduced, largest '
        f'gap {check[check["scorer"].isin(models)]["gap"].max():.1e}',
        flush=True,
    )

    metrics = pd.DataFrame(
        [dict(scorer=n, **info[n], **{m: point[m][i] for m in HEADLINE}) for i, n in enumerate(names)]
    )
    metrics.to_csv(args.out_dir / 'metrics.csv', index=False)
    diff = differences(point, draws, models, BASELINES)
    diff.to_csv(args.out_dir / 'differences.csv', index=False)
    matched = {
        n: length_matched_auroc(
            (frames[n][LABEL] == 'high-stakes').to_numpy(), word_counts(frames[n]['text'])[:, 0], S[n], n=args.resamples
        )
        for n in EXTERNAL
    }
    table = dict(scorer=names)
    for n, (area, pairs, draw) in matched.items():
        gap = draw - draw[:, [names.index('e5')]]
        low, high = np.quantile(gap, (0.025, 0.975), axis=0)
        table |= {
            f'{n}_auroc': area,
            f'{n}_pairs': pairs,
            f'{n}_minus_e5': area - area[names.index('e5')],
            f'{n}_minus_e5_lower': low,
            f'{n}_minus_e5_upper': high,
        }
    pd.DataFrame(table).to_csv(args.out_dir / 'length_matched.csv', index=False)
    pd.concat(
        [pd.DataFrame(S[n], columns=names).assign(set=n, source_row=frames[n]['source_row']) for n in frames]
    ).to_parquet(args.out_dir / 'scores.parquet', index=False)
    pd.DataFrame(O, columns=names).assign(fold=fold, task=train['task'], stakes=train['stakes']).to_parquet(
        args.out_dir / 'oof.parquet', index=False
    )
    print(main_table(metrics, HEADLINE).to_string(index=False))
    print(wins(diff).to_string(index=False))
    write_summary(args.out_dir, args.resamples)
    return 0


if __name__ == '__main__':
    sys.exit(main())
