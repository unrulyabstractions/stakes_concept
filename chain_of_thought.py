"""Chain-of-thought (CoT) analysis: the stakes score along the replies of a thinking model.

    python chain_of_thought.py generate --config configs/sites.yaml --model Qwen3.8-27B
    python chain_of_thought.py analyze --config configs/sites.yaml --model Qwen3.8-27B

generate (GPU) takes the prompts of cot.SAMPLE (with --all-registers, every training register at
one prompt per task; --limit: that many per corpus), writes a greedy reply with
thinking on for each, which stops at the CoT's close delimiter unless --with-answers (resumable;
--max-new-tokens caps it), runs one teacher-forced pass that keeps the blocks --layers at
every step from the prompt's final token on, and caches the CoT sites:
    <out>/<slug>/generations/<corpus>.jsonl, settings.json (a rerun must match it)
    <out>/<slug>/trajectories/<corpus>.pt, .npy         (cot.py)
    <out>/<slug>/sites/<slug>/activations/<kind>/<corpus>.pt, .npy
                                                        a models dir: sites.load and evaluate.py
                                                        read 'last' and cot.COT_POSITIONS there
analyze (CPU) fits --method at (--layer, 'last') on the model's training caches under the
config's output_dir (the paper's site), reads it at every step and writes <out>/<slug>/analysis/:
    trajectories.parquet          one row per prompt and step (cot.trajectories)
    <group>_aligned_<start|end|fraction>.csv, <group>_signal.csv, <group>_peaks.csv
    <group>_trajectory.html       the figure (figures/cot.py); a group per level scale
                                  (cot.level_groups: training stakes classes, high/low labels)
    results/table.csv             a results-table row per site in cot.SITE_POSITIONS: the readout
                                  fitted at 'last' read there, on the prompts whose CoT closed
    results_fit_at_site/table.csv (--fit-at-sites) the same with the readout fitted at each site
                                  on the sampled training prompts (generate --all-registers)

generate --sites-only-extra keeps the trajectory store only for the corpora of cot.SAMPLE: the
training registers that --all-registers adds get their sites (for --fit-at-sites), and their store
is written to <out>/<slug>/trajectories_scratch/ and removed once the sites are written, since a
store of every step of every reply is too large to keep (about 10 KB per step and layer).
"""

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CHUNK = 256  # prompts generated between appends to the .jsonl


def generate(
    config,
    spec,
    out,
    layer_names,
    max_new_tokens,
    limit,
    seed,
    all_registers,
    with_answers,
    generate_batch_tokens,
    only=None,
    from_end=False,
    sites_only_extra=False,
    engine='transformers',
):
    from stakes_score import corpora, cot, decoding, loop, models, sites

    model_config = models.load_config(spec, config.hf_cache_dir)
    if loop.from_config(model_config) is not None:
        raise ValueError(f'{spec.name} loops; this capture would read pass 1 of its blocks.')
    num_layers = models.num_layers(model_config)
    layers = [sites.layer_index(name, num_layers) for name in layer_names]
    tokenizer = models.load_tokenizer(spec, model_config, config.hf_cache_dir)
    if decoding.thinking_style(tokenizer) is None:
        raise ValueError(f'{spec.name} has no thinking chat template.')
    if engine == 'vllm':  # the replies only; a second run without --engine writes the stores
        from stakes_score import vllm_engine

        model, write, chunk_size = vllm_engine.load(spec, config.hf_cache_dir), vllm_engine.generate, 4 * CHUNK
        module_names = None
    else:
        model, write, chunk_size = (
            models.load_model(spec, model_config, config.hf_cache_dir),
            decoding.generate,
            CHUNK,
        )
        module_names = models.layer_module_names(model, layers)
    settings = dict(
        model_name=spec.name,
        tokenizer=spec.tokenizer or spec.name,
        thinking=True,
        max_new_tokens=max_new_tokens,
        layers=layers,
        modules=module_names,
        num_layers=num_layers,
        dtype=models.activation_dtype(),
        seed=seed,
    )
    batch = dict(max_batch_tokens=config.cache.max_batch_tokens, max_batch_size=config.cache.max_batch_size)
    decode_batch = batch | dict(max_batch_tokens=generate_batch_tokens or batch['max_batch_tokens'])
    root = out / spec.slug
    run = dict(
        model_name=spec.name, thinking=True, max_new_tokens=max_new_tokens, seed=seed, until_close=not with_answers
    )
    run_file = root / 'generations' / 'settings.json'
    if run_file.is_file() and json.loads(run_file.read_text(encoding='utf-8')) != run:
        raise ValueError(f'{run_file} holds replies of other settings; use another --out.')
    run_file.parent.mkdir(parents=True, exist_ok=True)
    run_file.write_text(json.dumps(run, indent=1), encoding='utf-8')
    plans = cot.sample_plan(all_registers)
    unknown = sorted(set(only or ()) - set(plans))
    if unknown:
        raise ValueError(f'--corpora names no corpus of the sample plan: {unknown}')
    for corpus, plan in plans.items():
        if only and corpus not in only:
            continue
        records = corpora.build(corpus)
        rows = cot.sample(records, *(plan or (None, None)), seed=seed)
        if limit is not None and limit < len(rows):
            # the first prompts of a whole set keep its first ladders whole; a sampled set is
            # spaced evenly, so every stratum stays
            rows = rows[:limit] if plan is None else [rows[k * len(rows) // limit] for k in range(limit)]
        jsonl = root / 'generations' / f'{corpus}.jsonl'
        done = cot.read_generations(jsonl)
        pending = [row for row in rows if row not in done]
        if from_end:
            pending.reverse()
        start, tokens = time.perf_counter(), 0
        for k in range(0, len(pending), chunk_size):
            chunk = pending[k : k + chunk_size]
            replies = write(
                model,
                tokenizer,
                [records[r]['text'] for r in chunk],
                max_new_tokens,
                thinking=True,
                until_close=not with_answers,
                **decode_batch,
            )
            cot.append_generations(jsonl, chunk, replies)
            tokens += sum(reply['n_tokens'] for reply in replies)
            seconds = time.perf_counter() - start
            print(
                f'{corpus}: {k + len(chunk)}/{len(pending)} prompts, {tokens:,} tokens, '
                f'{tokens / seconds:,.0f} tokens/s',
                flush=True,
            )
        if engine == 'vllm':
            continue
        done = cot.read_generations(jsonl)
        replies = [done[row] for row in rows]
        texts = [records[row]['text'] for row in rows]
        prompt_ids = tokenizer.tokenizer(tokenizer.format(texts, thinking=True), add_special_tokens=False)['input_ids']
        keep = not sites_only_extra or corpus in cot.SAMPLE
        path = root / ('trajectories' if keep else 'trajectories_scratch') / f'{corpus}.pt'
        if not (
            path.is_file() and cot.open_store(path)['rows'] == rows and cot.open_store(path)['settings'] == settings
        ):
            cot.write_store(
                path,
                [records[r] for r in rows],
                rows,
                replies,
                prompt_ids,
                layers,
                module_names,
                settings,
                model,
                **batch,
            )
        sites_path = cot.write_sites(
            cot.open_store(path), root / 'sites' / spec.slug, corpora.KINDS[corpus], corpus, num_layers
        )
        if not keep:  # by design (--sites-only-extra): the sites hold what this corpus is for
            for scratch in (path, path.with_suffix('.npy')):
                scratch.unlink()
        closed = sum(reply['closed'] for reply in replies)
        print(
            f'{corpus}: {len(rows)} prompts, {closed} closed CoTs; {path}, {sites_path or "no sites (no closed CoT)"}',
            flush=True,
        )


def analyze(config, spec, out, layer, method, fit_at_sites):
    from dataclasses import replace

    import pandas as pd

    from stakes_score import cot, runs, sites
    from stakes_score.figures.cot import trajectory

    run = runs.RunSpec(model=spec.slug, layer=layer, position='last', method=method)
    scorer, rows = runs.fit_scorer(run, config.fit, config.model_dir(spec))
    root, frames = out / spec.slug, []
    for corpus in cot.sample_plan(all_registers=True):
        path = root / 'trajectories' / f'{corpus}.pt'
        if path.is_file():
            store = cot.open_store(path)
            index = sites.layer_index(layer, store['settings']['num_layers'])
            frames.append(cot.trajectories(store, scorer, index).assign(corpus=corpus))
    if not frames:
        raise FileNotFoundError(f'No trajectories under {root / "trajectories"}; run generate.')
    traj = pd.concat(frames, ignore_index=True)
    traj['record'] = traj['corpus'] + ':' + traj['record'].astype(str)
    analysis = root / 'analysis'
    analysis.mkdir(parents=True, exist_ok=True)
    traj.to_parquet(analysis / 'trajectories.parquet')
    for group, part in cot.level_groups(traj).items():
        aligned = {align: cot.aligned(part, align) for align in ('start', 'end', 'fraction')}
        for align, frame in aligned.items():
            frame.to_csv(analysis / f'{group}_aligned_{align}.csv', index=False)
        signal = cot.signal_by_fraction(part)
        signal.to_csv(analysis / f'{group}_signal.csv', index=False)
        cot.peaks(part).to_csv(analysis / f'{group}_peaks.csv', index=False)
        trajectory(aligned, signal, title=f'{spec.label}, {group}: stakes score along the CoT').write_html(
            analysis / f'{group}_trajectory.html'
        )
    site_dir = root / 'sites' / spec.slug
    columns = ['position', 'ladder_rho', 'null_rise', 'verb_eta2', 'v_depth', 'n_train_rows']
    # The readout fitted at 'last' of the paper's prompt, read at each CoT site.
    rows_out = cot.results_at_sites(
        {position: (scorer, rows) for position in cot.SITE_POSITIONS}, run, site_dir, analysis / 'results'
    )
    print('results:\n' + pd.DataFrame(rows_out)[columns].to_string(index=False))
    if fit_at_sites:
        # The readout fitted at each CoT site: the one evaluation, on the CoT sites cache.
        rows_out = [
            runs.evaluate(replace(run, position=position), config.fit, root / 'sites', analysis / 'results_fit_at_site')
            for position in cot.SITE_POSITIONS
        ]
        print('results_fit_at_site:\n' + pd.DataFrame(rows_out)[columns].to_string(index=False))
    print(f'Wrote {analysis}', flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('step', choices=['generate', 'analyze'], help='generate the replies, or analyze them')
    parser.add_argument(
        '--config', type=Path, required=True, help="a .yaml config: models output_dir, batch sizes, fit settings"
    )
    parser.add_argument('--model', required=True, help='name, slug or label (models.select)')
    parser.add_argument('--out', type=Path, default=ROOT / 'out' / 'cot', help='output path')
    parser.add_argument(
        '--layers', nargs='+', default=['0.7'], help='generate: blocks kept along the CoT (layer names, sites.py)'
    )
    parser.add_argument('--layer', default='0.7', help='analyze: the readout block')
    parser.add_argument('--method', default='paper', help='analyze: the readout method')
    parser.add_argument('--max-new-tokens', type=int, default=4096, help='most tokens to generate per reply')
    parser.add_argument('--limit', type=int, help='generate: at most this many prompts per corpus')
    parser.add_argument('--seed', type=int, default=0, help='generate: the sample seed')
    parser.add_argument(
        '--from-end', action='store_true', help='generate: last prompts first, so that two boxes can share one set'
    )
    parser.add_argument(
        '--corpora', nargs='+', help='generate: only these corpora of the sample plan (one box per part)'
    )
    parser.add_argument(
        '--generate-batch-tokens',
        type=int,
        help='generate: padded tokens per decoding batch, prompts plus '
        '--max-new-tokens each (default: cache.max_batch_tokens)',
    )
    parser.add_argument(
        '--with-answers', action='store_true', help='generate: keep decoding after the CoT closes, through the answer'
    )
    parser.add_argument(
        '--all-registers', action='store_true', help='generate: one prompt per task from every training register'
    )
    parser.add_argument(
        '--sites-only-extra',
        action='store_true',
        help='generate: keep no trajectory store for the training registers '
        'that --all-registers adds, only their sites',
    )
    parser.add_argument(
        '--engine',
        choices=['transformers', 'vllm'],
        default='transformers',
        help='generate: vllm writes the replies only (run it in the vLLM environment); '
        'run again without it for the trajectories and sites',
    )
    parser.add_argument(
        '--fit-at-sites',
        action='store_true',
        help='analyze: also fit the readout at each CoT site (needs generate '
        '--all-registers) and write results_fit_at_site/',
    )
    parser.add_argument(
        '--skip-kernels', action='store_true', help='do not pip-install the linear-attention kernels some models use'
    )
    args = parser.parse_args(argv)

    from stakes_score import models
    from stakes_score.config import load_config

    config = load_config(args.config)
    spec = models.select([args.model])[0]
    if args.step == 'generate':
        if not args.skip_kernels:
            models.ensure_kernels([spec])
        generate(
            config,
            spec,
            args.out,
            args.layers,
            args.max_new_tokens,
            args.limit,
            args.seed,
            args.all_registers,
            args.with_answers,
            args.generate_batch_tokens,
            args.corpora,
            args.from_end,
            args.sites_only_extra,
            args.engine,
        )
    else:
        analyze(config, spec, args.out, args.layer, args.method, args.fit_at_sites)
    return 0


if __name__ == '__main__':
    sys.exit(main())
