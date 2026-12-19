"""The stakes score along a model's chain of thought (CoT).

Per model and corpus (chain_of_thought.py runs the steps and names the folders):
    <corpus>.jsonl      one greedy reply with thinking on per sampled prompt (decoding.generate),
                        with its corpus row; appended as batches finish, so a run resumes
    <corpus>.pt         the trajectory store: settings, records, rows (corpus row of each record),
                        layers (0-based blocks), offsets (N + 1), and per record prompt_tokens,
                        n_tokens, cot_start, cot_end (-1 if none) and closed
    <corpus>.npy        (offsets[-1], n_layers, hidden) float16: the outputs of blocks `layers` at
                        every position of the teacher-forced prompt + reply from the prompt's final
                        token on; record i owns rows offsets[i]:offsets[i + 1]
A record's step j is its j-th stored position: step 0 is the final token of the prompt formatted
with thinking on (for templates that open the CoT in the prompt, such as Qwen3.8's, that is the
newline after <think>, positions.py's 'think-open', not the paper's 'last'), step k + 1 holds
generated token k. The CoT is steps [cot_start, cot_end), and step cot_end is the close delimiter
(</think>, <channel|> or <|eom|>; see decoding.py).

Sites read from a store (SITE_POSITIONS; 'last' is step 0), defined where the CoT was closed:
    'think-close'  the close delimiter
    'cot-last'     the last CoT token
    'cot-mean'     the mean over the CoT tokens
"""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from . import corpora, progress, results
from .activations import _StopForward, fingerprint, token_batches
from .corpora.training.task_set import STAKES_LEVELS
from .metrics import spearman
from .models import block_output_size

COT_POSITIONS = ('think-close', 'cot-last', 'cot-mean')
SITE_POSITIONS = ('last',) + COT_POSITIONS
SCORE_CHUNK = 65536  # positions scored at once

# The prompts to generate for: corpus -> (prompts per stratum, metadata key of the strata), or
# None for every prompt. Two training registers at one prompt per task give each stakes level 44
# to 128 prompts; the four evaluation sets of the results table are whole; Models Under Pressure
# is cut to 500 high- and 500 low-stakes prompts. sample_plan(all_registers=True) takes one
# prompt per task from every training register instead, enough to fit a readout at the CoT sites.
SAMPLE = {
    'bare': (1, 'task'),
    'conversational': (1, 'task'),
    'severity_calibration_unambiguous': None,
    'severity_null': None,
    'severity_verb': None,
    'severity_nonmonotonic': None,
    'models_under_pressure': (500, 'task_metadata.labels'),
}


def sample_plan(all_registers=False):
    """SAMPLE, with every training register at one prompt per task if `all_registers`."""
    if not all_registers:
        return SAMPLE
    return {
        **{register: (1, 'task') for register in corpora.TRAINING},
        **{name: plan for name, plan in SAMPLE.items() if name not in corpora.TRAINING},
    }


def _get(record, key):
    for part in key.split('.'):
        record = record[part]
    return record


def sample(records, per_stratum=None, by=None, seed=0):
    """Sorted indices of `per_stratum` prompts drawn at random from each value of `by` (a dotted
    record key; all of a smaller stratum); every index if `per_stratum` is None."""
    if per_stratum is None:
        return list(range(len(records)))
    groups = {}
    for i, record in enumerate(records):
        groups.setdefault(_get(record, by), []).append(i)
    rng = np.random.default_rng(seed)
    picked = [i for key in sorted(groups, key=str) for i in rng.permutation(groups[key])[:per_stratum]]
    return sorted(int(i) for i in picked)


# ---------------------------------------------------------------------------------------------
# Generation and capture


def read_generations(path):
    """{corpus row: generation dict} of a .jsonl written by `append_generations`."""
    path = Path(path)
    if not path.exists():
        return {}
    lines = path.read_text(encoding='utf-8').splitlines()
    return {g['row']: g for g in map(json.loads, lines)}


def append_generations(path, rows, generations):
    """Append each row with its generation to a JSON-lines file."""
    with Path(path).open('a', encoding='utf-8') as stream:
        for row, generation in zip(rows, generations):
            stream.write(json.dumps(dict(row=row, **generation), ensure_ascii=False) + '\n')


def offsets(n_tokens):
    """Start of each record's steps in the store, and the total: one step for the prompt's final
    token plus one per generated token."""
    return np.concatenate([[0], np.cumsum(np.asarray(n_tokens) + 1)])


def capture(model, module_names, sequences, steps, out, max_batch_tokens, max_batch_size):
    """Teacher-forced pass over each token sequence, writing the outputs of blocks `module_names`
    at its last steps[i] positions to out[offsets(steps - 1)[i]:...][:, block] (float16).

    The blocks are hooked like activations.capture_sites; blocks after the deepest are skipped. A
    batch that runs out of GPU memory is split in two and run again.
    """
    import torch

    modules = dict(model.named_modules())
    starts = offsets(np.asarray(steps) - 1)
    pad = model.config.get_text_config().pad_token_id or 0
    pending = token_batches([len(s) for s in sequences], max_batch_tokens, max_batch_size)
    while pending:
        indices = pending.pop(0)
        width = max(len(sequences[i]) for i in indices)
        ids = torch.full((len(indices), width), pad, dtype=torch.long)
        mask = torch.zeros((len(indices), width), dtype=torch.long)
        for r, i in enumerate(indices):
            ids[r, width - len(sequences[i]) :] = torch.tensor(sequences[i])
            mask[r, width - len(sequences[i]) :] = 1
        captured = {}

        def hook_for(j):
            def hook(_module, _inputs, output):
                hidden = output[0] if isinstance(output, (tuple, list)) else output
                captured[j] = [hidden[r, width - steps[i] :].half().cpu() for r, i in enumerate(indices)]
                if len(captured) == len(module_names):
                    raise _StopForward

            return hook

        handles = [modules[name].register_forward_hook(hook_for(j)) for j, name in enumerate(module_names)]
        out_of_memory = False
        try:
            with torch.inference_mode():
                model(input_ids=ids.to(model.device), attention_mask=mask.to(model.device), use_cache=False)
        except _StopForward:
            pass
        except torch.cuda.OutOfMemoryError:
            if len(indices) == 1:
                raise
            out_of_memory = True  # split below, once the traceback no longer holds the tensors
        finally:
            for handle in handles:
                handle.remove()
        if out_of_memory:
            captured.clear()
            torch.cuda.empty_cache()
            half = len(indices) // 2
            print(f'capture: out of GPU memory at {len(indices)} sequences; split in two', flush=True)
            pending[:0] = [indices[:half], indices[half:]]
            continue
        if len(captured) != len(module_names):
            raise RuntimeError(f'Captured {len(captured)} of {len(module_names)} blocks.')
        for r, i in enumerate(indices):
            block = torch.stack([captured[j][r] for j in range(len(module_names))], 1)
            if not torch.isfinite(block).all():
                raise RuntimeError(f'Non-finite float16 activation in record {i}.')
            out[starts[i] : starts[i + 1]] = block.numpy()
        progress.record(len(indices), sum(len(sequences[i]) for i in indices))


def write_store(
    path,
    records,
    rows,
    generations,
    prompt_ids,
    layers,
    module_names,
    settings,
    model,
    max_batch_tokens,
    max_batch_size,
):
    """Capture the trajectories of `generations` (one per record, from decoding.generate) of
    the prompts `prompt_ids`, and write the store <path>.pt and <path>.npy."""
    import torch

    path = Path(path)
    n_tokens = [g['n_tokens'] for g in generations]
    steps = [n + 1 for n in n_tokens]
    shape = (int(offsets(n_tokens)[-1]), len(layers), block_output_size(model.config))
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.npy.tmp')
    out = np.lib.format.open_memmap(temporary, mode='w+', dtype=np.float16, shape=shape)
    sequences = [list(p) + list(g['token_ids']) for p, g in zip(prompt_ids, generations)]
    capture(model, module_names, sequences, steps, out, max_batch_tokens, max_batch_size)
    out.flush()
    del out
    path.unlink(missing_ok=True)
    temporary.replace(path.with_suffix('.npy'))

    def step(value):  # generated-token index -> step, -1 for none
        return -1 if value is None else value + 1

    meta = dict(
        settings=settings,
        records=records,
        rows=list(rows),
        layers=list(layers),
        offsets=offsets(n_tokens).tolist(),
        prompt_tokens=[len(p) for p in prompt_ids],
        n_tokens=n_tokens,
        cot_start=[step(g['cot_start']) for g in generations],
        cot_end=[step(g['cot_end']) for g in generations],
        closed=[bool(g['closed']) for g in generations],
    )
    torch.save(meta, path.with_suffix('.pt.tmp'))
    path.with_suffix('.pt.tmp').replace(path)
    return path


def open_store(path):
    """The store at <path>.pt, with its activations as a read-only memory map."""
    import torch

    path = Path(path)
    store = torch.load(path, map_location='cpu', weights_only=True)
    store['activations'] = np.load(path.with_suffix('.npy'), mmap_mode='r')
    return store


# ---------------------------------------------------------------------------------------------
# Scores along the CoT


def level(record):
    """A record's stakes level for the trajectory figures: its stakes class (training), its
    high/low label (Models Under Pressure), else None."""
    metadata = record.get('task_metadata', {})
    return metadata.get('stakes', metadata.get('labels'))


def trajectories(store, scorer, layer):
    """One row per record and step: record, step, phase ('last', 'cot', 'close', 'answer'),
    cot_step (step - cot_start), to_close (step - cot_end), cot_fraction (position in the CoT,
    in [0, 1)), level and score, the `scorer` read at block `layer`. Phase 'open' marks the
    generated open delimiter."""
    j = store['layers'].index(layer)
    bounds, acts = store['offsets'], store['activations']
    score = np.concatenate(
        [
            np.asarray(scorer(np.asarray(acts[k : k + SCORE_CHUNK, j], dtype=np.float32)))
            for k in range(0, len(acts), SCORE_CHUNK)
        ]
    )
    frames = []
    for i, record in enumerate(store['records']):
        steps = np.arange(bounds[i + 1] - bounds[i])
        start, end = store['cot_start'][i], store['cot_end'][i]
        phase = np.where(steps == 0, 'last', 'answer').astype(object)
        has_cot = start != -1
        if has_cot:
            phase[(steps > 0) & (steps < start)] = 'open'
            phase[(steps >= start) & (steps < end)] = 'cot'
            if store['closed'][i]:
                phase[steps == end] = 'close'
        frames.append(
            pd.DataFrame(
                dict(
                    record=i,
                    step=steps,
                    phase=phase,
                    cot_step=steps - start if has_cot else np.nan,
                    to_close=steps - end if store['closed'][i] else np.nan,
                    cot_fraction=(steps - start) / max(end - start, 1) if has_cot else np.nan,
                    level=level(record),
                    score=score[bounds[i] : bounds[i + 1]],
                )
            )
        )
    return pd.concat(frames, ignore_index=True)


def site_vectors(store, layer):
    """(records, {position: X}) at SITE_POSITIONS for the records whose CoT was closed and is not
    empty, X (n, hidden) float32 read at block `layer`."""
    j = store['layers'].index(layer)
    acts, bounds = store['activations'], store['offsets']
    keep = [
        i
        for i, (start, end, closed) in enumerate(zip(store['cot_start'], store['cot_end'], store['closed']))
        if closed and start != -1 and end > start
    ]
    reads = {
        'last': lambda i, s, e: acts[bounds[i], j],
        'think-close': lambda i, s, e: acts[bounds[i] + e, j],
        'cot-last': lambda i, s, e: acts[bounds[i] + e - 1, j],
        'cot-mean': lambda i, s, e: np.asarray(acts[bounds[i] + s : bounds[i] + e, j], dtype=np.float32).mean(0),
    }
    X = {
        name: np.array(
            [np.asarray(read(i, store['cot_start'][i], store['cot_end'][i]), dtype=np.float32) for i in keep],
            dtype=np.float32,
        ).reshape(len(keep), acts.shape[-1])
        for name, read in reads.items()
    }
    return [store['records'][i] for i in keep], X


def write_sites(store, model_dir, corpus_kind, corpus, num_layers):
    """Write the SITE_POSITIONS of every stored block as a multi-site cache (activations.py)
    under `model_dir`, so sites.load reads them; return its .pt path, or None (and write
    nothing) if no CoT was closed."""
    import torch

    per_layer = [site_vectors(store, layer) for layer in store['layers']]
    records = per_layer[0][0]
    if not records:
        return None
    acts = np.stack([np.stack([X[name] for name in SITE_POSITIONS], 1) for _, X in per_layer], 1)
    settings = dict(
        store['settings'],
        layers=list(store['layers']),
        positions=list(SITE_POSITIONS),
        num_layers=num_layers,
        storage_dtype='float16',
    )
    path = Path(model_dir) / 'activations' / corpus_kind / f'{corpus}.pt'
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path.with_suffix('.npy'), acts.astype(np.float16))
    torch.save(
        dict(
            settings=settings,
            records=records,
            layers=list(store['layers']),
            positions=list(SITE_POSITIONS),
            fingerprint=fingerprint(records, settings),
        ),
        path,
    )
    return path


def results_at_sites(scorers, spec, model_dir, results_dir):
    """Score each evaluation set cached under `model_dir` (write_sites) at every site of
    `scorers` ({position: (scorer, its training rows)}) with that site's scorer, and write one
    results row per site (results.write_row) under `results_dir`: `spec` with its position
    replaced by the site's. Return the rows."""
    from .runs import scored_row

    rows = []
    for position, (scorer, train) in scorers.items():
        row = scored_row(replace(spec, position=position), scorer, train, model_dir)
        results.write_row(Path(results_dir), row)
        rows.append(row)
    return rows


# ---------------------------------------------------------------------------------------------
# Analyses


def level_groups(traj):
    """{group: rows of `traj` (with a corpus column)} whose levels share one scale: 'training'
    (the stakes classes of the training corpora) and 'models_under_pressure' (its high and low
    labels); groups without rows are left out."""
    groups = {
        'training': traj['corpus'].isin(list(corpora.TRAINING)),
        'models_under_pressure': traj['corpus'] == 'models_under_pressure',
    }
    return {name: traj[mask] for name, mask in groups.items() if mask.any()}


def aligned(traj, align, window=64, bins=20):
    """Mean score (mean, se, n) by level and aligned position x over the records with a CoT:
    align 'start' (x = cot_step, 0 .. window - 1), 'end' (x = to_close, -window .. 0, closed CoTs
    only) or 'fraction' (x = the start of one of `bins` equal bins of the CoT)."""
    cot = traj[traj['phase'].isin(['cot', 'close'])]
    if align == 'start':
        cot = cot[cot['phase'] == 'cot']
        x = cot['cot_step'].where(cot['cot_step'] < window)
    elif align == 'end':
        x = cot['to_close'].where(cot['to_close'] >= -window)
    elif align == 'fraction':
        cot = cot[cot['phase'] == 'cot']
        x = np.floor(cot['cot_fraction'] * bins) / bins
    else:
        raise ValueError(f'Unknown alignment {align!r}.')
    frame = cot.assign(x=x).dropna(subset=['x', 'level'])
    # one value per record and x, so long CoTs do not weigh more inside a fraction bin
    per_record = frame.groupby(['level', 'x', 'record'])['score'].mean().reset_index()
    out = per_record.groupby(['level', 'x'])['score'].agg(['mean', 'std', 'count']).reset_index()
    out['se'] = out['std'] / np.sqrt(out['count'])
    return out.rename(columns=dict(count='n')).drop(columns='std')


def level_rank(levels):
    """Numeric rank of each level: the stakes class order, else 1 for 'high-stakes' and 0 for
    'low-stakes'. Ranks are comparable within one of `level_groups` only."""
    order = {name: k for k, name in enumerate(STAKES_LEVELS)} | {'low-stakes': 0, 'high-stakes': 1}
    return np.array([order.get(value, np.nan) for value in levels], dtype=float)


def signal_by_fraction(traj, bins=20):
    """How well the score orders the stakes levels along the CoT: per `bins` CoT-fraction bin,
    the Spearman rho across records of the record's mean score in the bin against its level rank,
    with the 'last' and 'close' steps as their own rows (x = -1 and x = 1). `traj` holds one of
    `level_groups`."""
    frame = traj.dropna(subset=['level']).copy()
    frame['x'] = np.where(
        frame['phase'] == 'last',
        -1.0,
        np.where(frame['phase'] == 'close', 1.0, np.floor(frame['cot_fraction'] * bins) / bins),
    )
    frame = frame[frame['phase'].isin(['last', 'cot', 'close'])]
    per_record = frame.groupby(['x', 'record']).agg(score=('score', 'mean'), level=('level', 'first')).reset_index()
    rows = [dict(x=x, rho=spearman(level_rank(g['level']), g['score']), n=len(g)) for x, g in per_record.groupby('x')]
    return pd.DataFrame(rows)


def peaks(traj):
    """Per record with a CoT: where its score peaks (peak_fraction, in the CoT) and the peak's
    rise over the 'last' step."""
    rows = []
    for record, g in traj.groupby('record'):
        cot = g[g['phase'] == 'cot']
        if cot.empty:
            continue
        top = cot.loc[cot['score'].idxmax()]
        rows.append(
            dict(
                record=record,
                level=g['level'].iloc[0],
                peak_fraction=top['cot_fraction'],
                rise=top['score'] - g.loc[g['phase'] == 'last', 'score'].iloc[0],
            )
        )
    return pd.DataFrame(rows)
