"""Stage 1: cache activations for every model and corpus.

Per model, under `<output_dir>/<model slug>/`:
    activations/{training,inference}/<corpus>.pt   one activation cache per corpus (and its .npy
                                                   for a multi-site capture; see activations.py)
    activations/training/<task set>/<register>.pt  the training corpora of a generated task set,
                                                   when run() is given it
    activations/model.json                         the model's name, cached layer and layer count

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


def _extraction(config, spec, module_names, layers, num_layers, dtype, tokenizer, looped):
    """Extraction settings: legacy (one block at 'last') without a capture section."""
    if config.capture is None:
        return activations.settings(spec, layers[0], module_names[0], dtype, tokenizer)
    return activations.site_settings(spec, module_names, dtype, tokenizer, layers,
                                     positions.expand(config.capture.positions, tokenizer),
                                     num_layers, looped)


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


def run_model(config, spec, records):
    """Cache {(kind, corpus): records} for one model, loading it only if a cache is missing."""
    model_config = models.load_config(spec, config.hf_cache_dir)
    num_layers = models.num_layers(model_config)
    layer = spec.layer_index(num_layers)
    looped = loop.from_config(model_config)
    layers = _layers(config, spec, num_layers, looped)
    blocks = layers if looped is None else [looped.block(a)[0] for a in layers]
    model_dir = config.model_dir(spec)
    info = model_dir / 'activations' / 'model.json'
    info.parent.mkdir(parents=True, exist_ok=True)
    info.write_text(json.dumps(dict(name=spec.name, layer=layer, num_layers=num_layers), indent=2),
                    encoding='utf-8')
    write = (activations.cache_corpus if config.capture is None
             else activations.cache_sites_corpus)

    tokenizer = models.load_tokenizer(spec, model_config, config.hf_cache_dir)
    dtype = models.activation_dtype()
    print(f'\n=== {spec.name}: layer {layer} of {num_layers}'
          + ('' if config.capture is None else
             f'; capturing {len(layers)} layers at '
             f'{list(positions.expand(config.capture.positions, tokenizer))}') + ' ===',
          flush=True)
    try:
        module_names = models.layer_module_names_without_weights(model_config, blocks)
    except Exception as exc:
        # Without the module names the caches cannot be checked before loading the model;
        # the cache writers still check each one once the model is loaded.
        print(f'WARNING: could not build {spec.name} without its weights '
              f'({type(exc).__name__}: {exc}); loading it to check the caches.', flush=True)
        module_names = None
    if module_names is None:
        pending = list(records)
    else:
        extraction = _extraction(config, spec, module_names, layers, num_layers, dtype, tokenizer,
                                 looped)
        pending = [(kind, name) for kind, name in records
                   if not activations.reusable(activations.cache_path(model_dir, kind, name),
                                               records[kind, name], extraction, config.cache.force)]
        if not pending:
            print(f'All {len(records)} caches are present and valid; '
                  f'{spec.name} is not loaded.', flush=True)
            del tokenizer
            return

    model = None
    try:
        model = models.load_model(spec, model_config, config.hf_cache_dir)
        loaded_names = models.layer_module_names(model, blocks)
        if module_names is not None and loaded_names != module_names:
            raise RuntimeError(f'{spec.name}: layers {layers} are {loaded_names} in the loaded '
                               f'model but {module_names} in the model built without weights.')
        print(f'Loaded {spec.name} to cache {len(pending)} corpora; layer modules '
              f'{loaded_names[0]}{" ..." if len(loaded_names) > 1 else ""}', flush=True)
        models.report_placement(model)
        extraction = _extraction(config, spec, loaded_names, layers, num_layers, dtype, tokenizer,
                                 looped)
        for kind, name in pending:
            path = activations.cache_path(model_dir, kind, name)
            write(path, records[kind, name], extraction, model, tokenizer, config.cache.max_batch_tokens,
                  config.cache.max_batch_size, config.cache.force)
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
            status[spec.name] = f'missing caches: {exc}'
            continue
        missing = [name for name, kind in corpora.KINDS.items()
                   if not activations.cache_path(source, kind, name).is_file()]
        status[spec.name] = 'complete' if not missing else f'missing caches: {missing}'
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

    return {name: subsample(corpus, limit)
            if corpora.KINDS[name] == 'training' or name in ROW_RESAMPLED else corpus
            for name, corpus in records.items()}


def run(config, specs, task_sets=()):
    """Cache every corpus for every model in `specs`, and the training corpora of each generated
    task set in `task_sets` (kind 'training/<task set>'); return {model name: outcome}."""
    limit = None if config.capture is None else config.capture.limit
    shipped = limited(corpora.build_all(), limit)
    records = {(kind, name): shipped[name] for name, kind in corpora.KINDS.items()}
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
            status[spec.name] = 'complete'
        except Exception as exc:
            traceback.print_exc()
            status[spec.name] = f'failed: {type(exc).__name__}: {exc}'
        finally:
            if config.cache.delete_weights:
                try:
                    models.delete_weights(spec.name, config.hf_cache_dir)
                except Exception as exc:
                    status[spec.name] = (status.get(spec.name, 'interrupted')
                                         + f'; weight cleanup failed: {exc}')
    return status
