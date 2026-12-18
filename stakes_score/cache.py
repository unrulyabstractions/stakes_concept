"""Stage 1: cache activations for every model and corpus.

Per model, under `<output_dir>/<model slug>/`:
    activations/{training,inference}/<corpus>.pt   one activation cache per corpus (and its .npy
                                                   for a multi-site capture; see activations.py)
                                                   (every corpus of corpora.KINDS, or only those
                                                   a capture section names in `corpora`)
    activations/training/<task set>/<register>.pt  the training corpora of a generated task set,
                                                   when run() is given it
    activations/baseline/<corpus>.pt               the corpora a capture section names in
                                                   extra_corpora (corpora.EXTRA)
    batch_seed_<n>/activations/...                 the same corpora once more, their batches drawn at
                                                   random with seed n, for every n a capture section
                                                   lists in batch_seeds
    activations/model.json                         the model's name, cached layer and layer count,
                                                   and random_init / init_seed

A capture of randomly initialised weights (config.init_seed set, capture.py --random-init) goes
to `<output_dir>/<model slug>-random-init/`; its cache settings record random_init and the seed,
and a folder whose model.json records the other kind of weights is refused.

Without a `capture` section in the config, each cache holds the model's one layer at the final
prompt token (the paper's). With one, it holds every listed layer at every listed position.

Models run in order, each loaded at most once. Before a model is loaded, its existing caches are
checked against their fingerprints, which need only the model's config and tokenizer. A model
whose caches are all present and valid is not loaded, so its weights are not downloaded again
when an interrupted run resumes. A failed model does not stop later ones.
"""

import json
import traceback

from . import activations, corpora, loop, models, positions, sites


def _names(config):
    """read(model, blocks) -> (module names of the blocks, their input norms): the norms are None
    unless the capture lists a '-normed' position."""
    normed = config.capture is not None and any(sites.split_normed(p)[1] for p in config.capture.positions)
    return lambda model, blocks: (
        models.layer_module_names(model, blocks),
        models.input_norm_names(model, blocks) if normed else None,
    )


def _extraction(config, spec, module_names, layers, num_layers, dtype, tokenizer, looped, input_norms=None):
    """Extraction settings: legacy (one block at 'last') without a capture section. A capture of
    randomly initialised weights records random_init and init_seed (so its fingerprint differs
    from the trained capture's); a trained capture's settings are unchanged."""
    if config.capture is None:
        out = activations.settings(spec, layers[0], module_names[0], dtype, tokenizer)
    else:
        out = activations.site_settings(
            spec,
            module_names,
            dtype,
            tokenizer,
            layers,
            positions.expand(config.capture.positions, tokenizer),
            num_layers,
            looped,
            input_norms,
        )
    return out if config.init_seed is None else out | dict(random_init=True, init_seed=config.init_seed)


def weights_marker(config):
    """What model.json records about the weights: trained, or random with the seed."""
    return dict(random_init=config.init_seed is not None, init_seed=config.init_seed)


def check_weights_marker(info, config):
    """Refuse to write into a model folder whose model.json (`info`, a path) records the other
    kind of weights or another seed. A model.json without the marker is a trained capture's."""
    if not info.is_file():
        return
    found = json.loads(info.read_text(encoding='utf-8'))
    found = dict(random_init=found.get('random_init', False), init_seed=found.get('init_seed'))
    if found != weights_marker(config):
        raise RuntimeError(
            f'{info.parent.parent} holds a capture of {found}, not '
            f'{weights_marker(config)}; refusing to mix them in one folder.'
        )


def _layers(config, spec, num_layers, looped):
    """0-based blocks to cache: the spec's layer, or the capture section's list. For a looped
    model (`looped`, a loop.Loop), application indices, and only with a capture section."""
    if looped is not None:
        if config.capture is None:
            raise ValueError(f'{spec.name} is a looped model; cache it with a capture section.')
        if config.capture.layers == 'all':
            return list(range(looped.num_applications))
        names = [f'L{layer}' if type(layer) is int else layer for layer in config.capture.layers]
        return sorted({a for name in names for a in loop.resolve(looped, name)[0]})
    if config.capture is None:
        return [spec.layer_index(num_layers)]
    if config.capture.layers == 'all':
        return list(range(num_layers))
    return sorted({sites.layer_index(layer, num_layers) for layer in config.capture.layers})


def passes(config, model_dir):
    """{folder: its extra extraction settings}: the capture itself, then one per batch seed."""
    seeds = () if config.capture is None else config.capture.batch_seeds
    return {model_dir: {}} | {model_dir / f'batch_seed_{seed}': dict(batch_seed=seed) for seed in seeds}


def run_model(config, spec, records):
    """Cache {(kind, corpus): records} for one model, loading it only if a cache is missing."""
    model_config = models.load_config(spec, config.hf_cache_dir)
    num_layers = models.num_layers(model_config)
    layer = spec.layer_index(num_layers)
    looped = loop.from_config(model_config)
    layers = _layers(config, spec, num_layers, looped)
    blocks = layers if looped is None else [looped.block(a)[0] for a in layers]
    model_dir = config.model_dir(spec)
    folders = passes(config, model_dir)
    info = model_dir / 'activations' / 'model.json'
    check_weights_marker(info, config)
    info.parent.mkdir(parents=True, exist_ok=True)
    info.write_text(
        json.dumps(dict(name=spec.name, layer=layer, num_layers=num_layers, **weights_marker(config)), indent=2),
        encoding='utf-8',
    )
    write = activations.cache_corpus if config.capture is None else activations.cache_sites_corpus

    tokenizer = models.load_tokenizer(spec, model_config, config.hf_cache_dir)
    dtype = models.activation_dtype()
    print(
        f'\n=== {spec.name}: layer {layer} of {num_layers}'
        + (
            ''
            if config.capture is None
            else f'; capturing {len(layers)} layers at {list(positions.expand(config.capture.positions, tokenizer))}'
        )
        + ' ===',
        flush=True,
    )
    try:
        module_names, input_norms = models.layer_module_names_without_weights(model_config, blocks, _names(config))
    except Exception as exc:
        # Without the module names the caches cannot be checked before loading the model;
        # the cache writers still check each one once the model is loaded.
        print(
            f'WARNING: could not build {spec.name} without its weights '
            f'({type(exc).__name__}: {exc}); loading it to check the caches.',
            flush=True,
        )
        module_names = None
    if module_names is None:
        pending = [(folder, *key) for folder in folders for key in records]
    else:
        extraction = _extraction(config, spec, module_names, layers, num_layers, dtype, tokenizer, looped, input_norms)
        pending = [
            (folder, kind, name)
            for folder, extra in folders.items()
            for kind, name in records
            if not activations.reusable(
                activations.cache_path(folder, kind, name), records[kind, name], extraction | extra, config.cache.force
            )
        ]
        if not pending:
            print(
                f'All {len(folders) * len(records)} caches are present and valid; {spec.name} is not loaded.',
                flush=True,
            )
            del tokenizer
            return

    model = None
    try:
        model = models.load_model(spec, model_config, config.hf_cache_dir, config.init_seed)
        if config.init_seed is not None:
            print(
                f'Built {spec.name} with randomly initialised weights (seed {config.init_seed}); '
                'no weight file was read.',
                flush=True,
            )
        loaded_names, input_norms = _names(config)(model, blocks)
        if module_names is not None and loaded_names != module_names:
            raise RuntimeError(
                f'{spec.name}: layers {layers} are {loaded_names} in the loaded '
                f'model but {module_names} in the model built without weights.'
            )
        print(
            f'Loaded {spec.name} to write {len(pending)} caches; layer modules '
            f'{loaded_names[0]}{" ..." if len(loaded_names) > 1 else ""}',
            flush=True,
        )
        models.report_placement(model)
        if input_norms is not None:
            print(f'The normed positions use {", ".join(dict.fromkeys(input_norms))}', flush=True)
        extraction = _extraction(config, spec, loaded_names, layers, num_layers, dtype, tokenizer, looped, input_norms)
        for folder, kind, name in pending:
            path = activations.cache_path(folder, kind, name)
            write(
                path,
                records[kind, name],
                extraction | folders[folder],
                model,
                tokenizer,
                config.cache.max_batch_tokens,
                config.cache.max_batch_size,
                config.cache.force,
            )
            models.free_memory()
    finally:
        del model, tokenizer
        models.free_memory()


def existing(config, specs):
    """{model name: outcome} without loading any model: 'complete' if every corpus has a cache
    file, else the missing ones. Fingerprints are not checked, since that needs the tokenizer."""
    status = {}
    for spec in specs:
        try:
            source = config.activations_dir(spec)
        except FileNotFoundError as exc:
            status[spec.ref] = f'missing caches: {exc}'
            continue
        missing = [
            name for name, kind in corpora.KINDS.items() if not activations.cache_path(source, kind, name).is_file()
        ]
        status[spec.ref] = 'complete' if not missing else f'missing caches: {missing}'
    return status


def subsample(records, limit):
    """At most `limit` records, evenly spaced through `records`; all of them if limit is None."""
    if limit is None or len(records) <= limit:
        return records
    return [records[i * len(records) // limit] for i in range(limit)]


def limited(records, limit):
    """{name: records} with the training corpora and the Models Under Pressure sets cut to
    `limit` prompts each; the controlled sets stay whole, since their metrics need every group."""
    from .evaluation.corpora import ROW_RESAMPLED

    return {
        name: subsample(corpus, limit) if corpora.kind(name) == 'training' or name in ROW_RESAMPLED else corpus
        for name, corpus in records.items()
    }


def run(config, specs, task_sets=()):
    """Cache every corpus, or those the capture section's `corpora` names (no other one is built or
    downloaded), for every model in `specs`, and the training corpora of each generated
    task set in `task_sets` (kind 'training/<task set>'); return {model name: outcome}."""
    limit = None if config.capture is None else config.capture.limit
    only = () if config.capture is None else config.capture.corpora
    shipped = limited({name: corpora.build(name) for name in only} if only else corpora.build_all(), limit)
    # The extra corpora are captured first: no other capture holds them.
    records = {
        (corpora.EXTRA_KIND, name): subsample(corpora.build_extra(name), limit)
        for name in (() if config.capture is None else config.capture.extra_corpora)
    }
    records |= {(corpora.kind(name), name): shipped[name] for name in (only or corpora.KINDS)}
    for task_set in dict.fromkeys(task_sets):
        if task_set == corpora.DEFAULT_TASK_SET:
            continue
        for register, corpus in corpora.task_set_training(task_set).items():
            records[corpora.training_kind(task_set), register] = subsample(corpus, limit)
            print(f'{task_set}/{register}: {len(corpus):,} prompts', flush=True)
    status = {}
    for spec in specs:
        try:
            run_model(config, spec, records)
            status[spec.ref] = 'complete'
        except Exception as exc:
            traceback.print_exc()
            status[spec.ref] = f'failed: {type(exc).__name__}: {exc}'
        finally:
            # A random-init capture downloads no weights, and must not delete trained ones.
            if config.cache.delete_weights and config.init_seed is None:
                try:
                    models.delete_weights(spec.name, config.hf_cache_dir)
                except Exception as exc:
                    status[spec.ref] = status.get(spec.ref, 'interrupted') + f'; weight cleanup failed: {exc}'
    return status
