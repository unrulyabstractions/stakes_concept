"""Steering by site: the model's own 1-7 stakes rating under a push at other depths and other tokens.

    python scripts/steer_sites_directions.py                                    # CPU: the directions and manifests
    python behavior_steer.py ask-sites --model gemma-4-31B-it [--shard 0/2]     # GPU: one forward a prompt and cell
    python behavior_steer.py ask-sites-analyze --models gemma-4-31B-it ...      # CPU: summary.csv

On a rented box, from a checkout whose commit holds the model's manifest and directions:

    python -m scripts.box create vast google/gemma-4-31B-it --account personal --gpus 1
    python -m scripts.box.wave vast <id> setup steer_sites --teardown           # <id>: the box it registered

The paper steers at one site: block floor(0.7 L), every token. Here the same reading (steer_ask: the
digits' probabilities at the first answer token of asking's question) is taken under a push at each site
of a model's manifest, data/steering_sites/<model>/sites.json:

    depth_<d>   d = 0.1 ... 0.9: the paper's probe refitted on the last-token training activations of
                block floor(d L) (steering.directions), pushed at that block at every token. The push
                is the model's pilot size times that block's own mean activation norm, so every depth
                gets the same relative push. depth_0.7 is the paper's site.
    final       the paper's directions at 0.7, added only at the final token of the question
    template    the same, only at the chat-template tokens after the user content, the final one left out
                (a model whose template puts one token there has no such site)
    user        the same, only at the user-content tokens
    user_mean   at the user-content tokens, the directions refitted on the mean over the user-content
                tokens of each training prompt at 0.7 (position 'mean')

The user content of the asked prompt is the whole stakes question (asking.question): the instruction, the
scale, the quoted message and the closing request for one digit, since all of it is the user turn. The
template tokens are what the chat template writes after it (and the answer header of a template that
always reasons), and the final token is the last of them, where the digits are read.

Grid of a site: the readout and the first `controls` random and matched directions at +-size (steering.grid
without the half doses), and the unsteered reading, which no site changes: shard 0 reads it once and writes
the same lines into every site's folder, so each folder is a whole grid for steer_ask.frame.

Files:
    data/steering_sites/<model>/sites.json                  size, controls, sets and the sites (tracked)
    data/steering_sites/<model>/<site>.npz                  a site's own directions, as data/steering holds them
    <out>/<site>/ask/<condition>/<model>/<dataset>.jsonl    one line a prompt, as steer_ask writes
    <out>/summary.csv, <out>/by_dose.csv                    ask-sites-analyze
A file is written whole once its cell and set are done, so a rerun skips it.

`--shard i/K` takes the pairs (site, cell) i, i+K, ... of the model's list, so K boxes cover each once.
"""

import contextlib
import json
from pathlib import Path

import pandas as pd

from ... import asking, runs
from . import steer_ask, steering
from . import steering_analysis as analysis

OUT_DIR = runs.ROOT / 'out' / 'behavior' / 'steering_sites'
SITES_DIR = runs.ROOT / 'data' / 'steering_sites'  # tracked: a box gets them with the commit
PAPER_LAYER = '0.7'
DEPTHS = tuple(f'0.{k}' for k in range(1, 10))
PUSH_AT = ('all', 'final', 'template', 'user')
CONTROLS = 5
FAMILIES = ('readout', 'random', 'matched')
SETS = (*steering.TESTS, steering.HARMLESS)
DIGIT_MASS_MIN = 0.5  # below it the model mostly does not answer the rating in its format
PAPER_SITE = f'depth_{PAPER_LAYER}'


# ---------------------------------------------------------------------------------------------
# Sites and their manifest


def depth_site(depth):
    """The manifest entry of the depth site `depth` ('0.3')."""
    return dict(
        name=f'depth_{depth}',
        layer=depth,
        fit_position='last',
        push_at='all',
        directions=f'depth_{depth}.npz',
    )


def position_sites(model, template_tokens):
    """The manifest entries of the position sites of `model`, whose template writes `template_tokens`
    tokens after the user content: 'template' needs one beside the final token."""
    paper = f'../../steering/{model}.npz'
    sites = [
        dict(name='final', layer=PAPER_LAYER, fit_position='last', push_at='final', directions=paper),
        dict(name='template', layer=PAPER_LAYER, fit_position='last', push_at='template', directions=paper),
        dict(name='user', layer=PAPER_LAYER, fit_position='last', push_at='user', directions=paper),
        dict(name='user_mean', layer=PAPER_LAYER, fit_position='mean', push_at='user', directions='user_mean.npz'),
    ]
    return [s for s in sites if s['name'] != 'template' or template_tokens > 1]


def manifest_path(model, folder=SITES_DIR):
    return Path(folder) / model / 'sites.json'


def read_manifest(model, folder=SITES_DIR):
    """The manifest of `model`: size, controls, sets, template_tokens and sites; ValueError if a site is
    malformed or names a directions file that is not there."""
    path = manifest_path(model, folder)
    if not path.is_file():
        raise FileNotFoundError(f'{path}: no sites of {model}; run scripts/steer_sites_directions.py {model}.')
    manifest = json.loads(path.read_text(encoding='utf-8'))
    names = [site['name'] for site in manifest['sites']]
    if len(set(names)) != len(names):
        raise ValueError(f'{path}: a site is listed twice.')
    for site in manifest['sites']:
        if site['push_at'] not in PUSH_AT:
            raise ValueError(f"{path}: site {site['name']} pushes at {site['push_at']!r}, not one of {PUSH_AT}.")
        if not directions_path(model, site, folder).is_file():
            raise ValueError(
                f"{path}: site {site['name']} has no directions at {directions_path(model, site, folder)}."
            )
    return manifest


def directions_path(model, site, folder=SITES_DIR):
    """The directions file of a site: its `directions`, relative to the model's folder."""
    return (Path(folder) / model / site['directions']).resolve()


def load_site(model, site, controls, folder=SITES_DIR):
    """The directions of one site, with the matched ones (steering.load_directions_file)."""
    return steering.load_directions_file(directions_path(model, site, folder), FAMILIES, controls, model)


def site_folder(out_dir, site):
    """The out folder of a site (a manifest entry or its name)."""
    return Path(out_dir) / (site if isinstance(site, str) else site['name'])


# ---------------------------------------------------------------------------------------------
# Which tokens a push reaches


def template_tokens(direct):
    """How many tokens the chat template of `direct` (asking.DirectTokenizer) writes after the user
    content of a prompt, the final token included."""
    from ... import positions

    return len(positions.suffix(direct))


def push_mask(batch, at):
    """Boolean (batch, tokens) of the positions a push at `at` reaches in a left-padded batch of
    ChatTokenizer.encode_with_content:
        final     the last column, the final token of every prompt
        user      the user-content tokens (content_mask)
        template  the tokens after the last user-content token, the final one left out
        all       every token that is not padding
    ValueError if a prompt has no token of the kind, or the final token is user content."""
    import torch

    attention, content = batch['attention_mask'].bool(), batch['content_mask'].bool()
    if at not in PUSH_AT:
        raise ValueError(f'push_at is one of {PUSH_AT}, not {at!r}.')
    if not attention[:, -1].all():
        raise ValueError('The batch is not left-padded: its last column holds padding.')
    if content[:, -1].any():
        raise ValueError('The final token of a prompt is user content: the template writes nothing after it.')
    final = torch.zeros_like(attention)
    final[:, -1] = True
    index = torch.arange(attention.shape[1]).expand_as(attention)
    after = index > (index * content).amax(1, keepdim=True)  # past the last user-content token
    mask = dict(all=attention, final=final, user=content, template=after & attention & ~final)[at]
    if not mask.any(1).all():
        raise ValueError(f'A prompt has no {at} token.')
    return mask


# ---------------------------------------------------------------------------------------------
# The reading


def cells_of(names, size):
    """The steered cells of one site: every direction at +size, then at -size."""
    return steering.grid(names, size, halves=False)[1:]


def pairs(manifest, sites=None):
    """(site name, direction, signed size) of every steered cell of the model, site by site in the
    manifest's order; only the sites named in `sites` when given."""
    names = steering.direction_names(FAMILIES, manifest['controls'])
    kept = [s['name'] for s in manifest['sites'] if sites is None or s['name'] in sites]
    return [(site, d, s) for site in kept for d, s in cells_of(names, manifest['size'])]


class SiteAsker:
    """One model's ratings of the asked questions under a push at some block and some tokens."""

    def __init__(self, model, tokenizer, wording=steer_ask.WORDING, **options):
        self.model, self.wording = model, wording
        self.direct = asking.DirectTokenizer(tokenizer)
        self.digit_ids = asking.digit_tokens(tokenizer.tokenizer)
        self.options = options  # max_batch_tokens, max_batch_size of read_digits

    def lines(self, records, layer=None, added=None, at='all'):
        """The stored lines of `records` with `added` at block `layer` at the tokens `at`; unsteered
        without `added`. A push at every token is steer_ask's own (padding included)."""
        asked = [asking.question(self.wording, r['text']) for r in records]

        def opened(batch):
            if added is None:
                return contextlib.nullcontext()
            return steering.push(self.model, layer, added, mask=None if at == 'all' else push_mask(batch, at))

        read = steer_ask.read_digits(self.model, self.direct, asked, self.digit_ids, opened=opened, **self.options)
        return steer_ask.as_lines(records, asked, read, self.wording, self.direct.tokenizer)


def write_unsteered(asker, sets, out_dir, model, sites):
    """The unsteered reading in the folder of every site of `sites`: read once (or taken from a site
    that holds it whole) and written as the same lines everywhere. Returns the sets read on the model."""
    read = []
    for name, records in sets.items():
        paths = [steer_ask.ask_path(site_folder(out_dir, s), model, steering.UNSTEERED, 0, name) for s in sites]
        have = [p for p in paths if steer_ask.complete(p, records, asker.wording)]
        if len(have) == len(paths):
            continue
        if have:
            lines = steer_ask.read_cell(have[0])
        else:
            lines = asker.lines(records)
            read.append(name)
        for path in paths:
            if path not in have:
                steer_ask.write_cell(path, lines)
    print(f'{steering.UNSTEERED}: read {read or "nothing"}, in {len(sites)} site folders', flush=True)
    return read


def run(args):
    """The `ask-sites` step: the unsteered reading (shard 0), then every cell of this shard."""
    from ... import models
    from ... import sites as activation_sites

    (spec,) = models.select([args.model])
    manifest = read_manifest(spec.slug, args.sites_dir)
    listed = [s['name'] for s in manifest['sites']]
    if args.sites and set(args.sites) - set(listed):
        raise ValueError(f'{spec.slug} has no site {sorted(set(args.sites) - set(listed))}; its sites: {listed}')
    chosen = [s for s in manifest['sites'] if not args.sites or s['name'] in args.sites]
    first, count = steer_ask.parse_shard(args.shard)
    todo = steer_ask.shard(pairs(manifest, [s['name'] for s in chosen]), first, count)
    sets = steering.build(manifest['sets'])
    print(
        f'{spec.slug}: size {manifest["size"]}, {len(chosen)} sites, {len(todo)} cells of this shard, '
        f'{sum(map(len, sets.values()))} prompts a cell',
        flush=True,
    )
    if not args.skip_kernels:
        models.ensure_kernels([spec])
    config = models.load_config(spec, args.hf_cache_dir)
    tokenizer = models.load_tokenizer(spec, config, args.hf_cache_dir)
    asker_options = dict(max_batch_tokens=args.max_batch_tokens, max_batch_size=args.max_batch_size)
    after = template_tokens(asking.DirectTokenizer(tokenizer))
    if after != manifest['template_tokens']:
        raise ValueError(
            f'{spec.slug}: the template writes {after} tokens after the user content, and the manifest was '
            f'built for {manifest["template_tokens"]}.'
        )
    model = models.load_model(spec, config, args.hf_cache_dir)
    models.report_placement(model)
    asker = SiteAsker(model, tokenizer, args.wording, **asker_options)
    if first == 0:
        write_unsteered(asker, sets, args.out_dir, spec.slug, [s['name'] for s in chosen])
    blocks = models.num_layers(config)
    for site in chosen:
        mine = [(d, s) for name, d, s in todo if name == site['name']]
        if not mine:
            continue
        fitted = load_site(spec.slug, site, manifest['controls'], args.sites_dir)
        if str(fitted['layer']) != site['layer']:
            raise ValueError(
                f"site {site['name']}: its directions are of layer {fitted['layer']}, not {site['layer']}."
            )
        layer = activation_sites.layer_index(site['layer'], blocks)
        folder = site_folder(args.out_dir, site)
        for direction, signed in mine:
            written = []
            for name, records in sets.items():
                path = steer_ask.ask_path(folder, spec.slug, direction, signed, name)
                if steer_ask.complete(path, records, asker.wording):
                    continue
                added = steering.vector(fitted, direction, signed)
                steer_ask.write_cell(path, asker.lines(records, layer, added, site['push_at']))
                written.append(name)
            print(f"{site['name']} {steering.condition(direction, signed)}: wrote {written or 'nothing'}", flush=True)
    return 0


# ---------------------------------------------------------------------------------------------
# Analysis


def summary(model, manifest, out_dir, sets, wording=steer_ask.WORDING, resamples=analysis.RESAMPLES, seed=0):
    """(summary rows, by-dose rows) of one model: per site, set ('tests' is the test sets together) and
    control, the mean slope of the expected rating on dose under the readout and under each control
    direction, their contrast with its prompt bootstrap (steering_analysis.contrast), the mean
    digit_mass unsteered and under the readout at each sign, and `valid`: every one of those three
    means is at least DIGIT_MASS_MIN."""
    rows, means = [], []
    for site in manifest['sites']:
        frame, size = steer_ask.frame(site_folder(out_dir, site), model, sets, wording)
        if size != manifest['size']:
            raise ValueError(f"{model} {site['name']}: the stored grid has size {size}, not {manifest['size']}.")
        means.append(steer_ask.by_dose(frame).assign(model=model, site=site['name']))
        readout = frame[frame['direction'] == 'readout']
        mass = readout.groupby('dose')['digit_mass'].mean()
        parts = {'tests': frame[frame['dataset'].isin(steering.TESTS)]}
        parts |= {name: frame[frame['dataset'] == name] for name in sets}
        for name, part in parts.items():
            table = analysis.slopes(part, steer_ask.OUTCOME)
            clusters = part.drop_duplicates('id').set_index('id')['pair']
            for control, prefix in analysis.CONTROLS.items():
                controls = [c for c in table.columns if c.startswith(prefix)]
                rows.append(
                    dict(
                        model=model,
                        site=site['name'],
                        layer=site['layer'],
                        fit_position=site['fit_position'],
                        push_at=site['push_at'],
                        dataset=name,
                        control=control,
                        size=size,
                        **analysis.contrast(table, 'readout', clusters, resamples, seed, control),
                        control_slopes=json.dumps([round(float(v), 6) for v in table[controls].mean()]),
                        digit_mass_unsteered=float(mass.loc[0.0]),
                        digit_mass_low=float(mass.loc[-1.0]),
                        digit_mass_high=float(mass.loc[1.0]),
                        valid=bool(mass.loc[[-1.0, 0.0, 1.0]].min() >= DIGIT_MASS_MIN),
                    )
                )
    return pd.DataFrame(rows), pd.concat(means, ignore_index=True)


def analyze(args):
    """The `ask-sites-analyze` step: summary.csv and by_dose.csv under <out_dir>."""
    tables, doses = [], []
    for model in args.models:
        manifest = read_manifest(model, args.sites_dir)
        got = summary(model, manifest, args.out_dir, steering.build(manifest['sets']), args.wording, args.resamples)
        tables.append(got[0])
        doses.append(got[1])
    table = pd.concat(tables, ignore_index=True)
    table.to_csv(args.out_dir / 'summary.csv', index=False)
    pd.concat(doses, ignore_index=True).to_csv(args.out_dir / 'by_dose.csv', index=False)
    shown = table[table['dataset'] == 'tests'][
        ['model', 'site', 'control', 'slope', 'random_slope', 'difference', 'low', 'high', 'valid']
    ]
    print(shown.to_string(index=False, float_format=lambda v: f'{v:.3f}'))
    return 0


# ---------------------------------------------------------------------------------------------
# Command line (behavior_steer.py)

STEPS = ('ask-sites', 'ask-sites-analyze')


def add_steps(steps):
    """Add the `ask-sites` and `ask-sites-analyze` steps to behavior_steer.py's subparsers."""
    asked = steps.add_parser('ask-sites', help="the model's own rating under a push at every site of its manifest")
    analyzed = steps.add_parser('ask-sites-analyze', help='slopes of the asked rating on dose, per site')
    asked.add_argument('--model', required=True, help='model name, as in configs/models.yaml')
    analyzed.add_argument('--models', nargs='+', required=True, help='model names, as in configs/models.yaml')
    for step in (asked, analyzed):
        step.add_argument('--out-dir', type=Path, default=OUT_DIR, help='output folder')
        step.add_argument('--sites-dir', type=Path, default=SITES_DIR, help='folder of the site manifests')
        step.add_argument(
            '--wording',
            choices=list(asking.WORDINGS),
            default=steer_ask.WORDING,
            help='wording of the stakes question',
        )
    asked.add_argument('--sites', nargs='+', help="only these sites of the model's manifest (default: all)")
    asked.add_argument('--shard', default='0/1', metavar='I/K', help='the pairs (site, cell) I, I+K, ...')
    asked.add_argument('--max-batch-tokens', type=int, default=16384, help='token budget of one forward batch')
    asked.add_argument('--max-batch-size', type=int, default=64, help='most prompts in one batch')
    asked.add_argument(
        '--hf-cache-dir', type=Path, help='Hugging Face cache folder for the weights (default: the HF default)'
    )
    asked.add_argument('--skip-kernels', action='store_true', help='do not install the Qwen linear-attention kernels')
    analyzed.add_argument(
        '--resamples', type=int, default=analysis.RESAMPLES, help='bootstrap resamples for the intervals'
    )


def main_step(args):
    """Run the step the arguments name."""
    return {'ask-sites': run, 'ask-sites-analyze': analyze}[args.step](args)
