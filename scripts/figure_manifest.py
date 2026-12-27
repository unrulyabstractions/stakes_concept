"""Build the manifest of every paper figure and table: the script that makes it, how to run it, and its inputs.

Two files under paper_data/ in this repository:

  sources.json   What makes each figure and table: script, run steps, code files and input paths. Edit the script and
                 the steps by hand when a figure changes; `from-trace` fills code and inputs with the files that
                 scripts/trace_paper_inputs.py saw the steps read.
  MANIFEST.json  sources.json plus the bytes and sha256 of every input and code file, where the Hub holds those
                 bytes, the files that must never be shared, and the figures that need them. `build` writes it from
                 sources.json, the files on disk and a listing of the dataset (which needs a Hugging Face login).

Collaborators read MANIFEST.json through scripts/pull_figure_data.py and scripts/rebuild_figures.py.

Paths inside both files are relative to the repository root. Two prefixes stand for files that live outside it:

  out/paper_inputs/<p>    the file <p> of the paper repository (for example tables/results/robustness.tex)
  out/session_scripts/<p> a script that so far lives only in a temporary session folder

`build --stage DIR` also copies every shareable file into DIR at its manifest path, ready for `hf upload`.

Run:
  .venv/bin/python scripts/figure_manifest.py from-trace
  .venv/bin/python scripts/figure_manifest.py build [--paper-dir ../papers/stakes] [--session-dir DIR] [--stage DIR]
  .venv/bin/python scripts/figure_manifest.py import inventory_main.json inventory_app1.json inventory_app2.json
"""

from __future__ import annotations

import argparse
import csv
import fnmatch
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
DATA_DIR = REPO / 'paper_data'
SOURCES = DATA_DIR / 'sources.json'
MANIFEST = DATA_DIR / 'MANIFEST.json'
# The Hugging Face account that holds the datasets. Set STAKES_HF_OWNER to use a mirror, such as an anonymous one.
HF_OWNER = os.environ.get('STAKES_HF_OWNER', 'unrulyabstractions')
HF_REPO = f'{HF_OWNER}/stakes-score'
# The folder of that dataset that `build --stage` is uploaded to. scripts/upload_hf_data.py puts the same files under
# other folders, so the manifest names each file's own path on the Hub, found by its hash.
HF_SUBDIR = 'results'
TRACED = DATA_DIR / 'inputs_traced.tsv'
PAPER_PREFIX = 'out/paper_inputs/'
SESSION_PREFIX = 'out/session_scripts/'

# Inputs that never leave this machine. A figure that reads one is marked "needs restricted data".
RESTRICTED = [
    ('*human_ratings*', 'human ratings: never shared'),
    (
        'for_paper/cache/*/ordinal/inference/models_under_pressure.parquet',
        'external dataset text: holds the Models Under Pressure prompts (another group\'s dataset)',
    ),
    (
        'for_paper/cache/*/ordinal/inference/mup_*.parquet',
        'external dataset text: holds the prompts of the other test sets of Models Under Pressure (other groups\' datasets)',
    ),
    (
        'out/behavior/agent/*/actions.csv',
        'external benchmark text: the action column holds tool-call text from SafetyBench, ToolEmu and R-Judge cases',
    ),
]


def restricted_reason(path: str) -> str | None:
    """Why a manifest path may not be shared, or None when it may."""
    for pattern, reason in RESTRICTED:
        if fnmatch.fnmatch(path, pattern):
            return reason
    return None


# An absolute path of a machine: a home folder, root's home or a cloud workspace, not inside a longer path.
MACHINE_PATH = re.compile(rb'(?<![\w./~-])/(?:Users/[^/\s"\']+|home/[^/\s"\']+|root|workspace)/')


# Files of model replies, and the fields of a line that hold what the model wrote. A reply may name an invented path,
# such as a macOS home folder with a made-up name, so in these fields only this machine's own home folder and user name count.
REPLIES = '*/responses/*.jsonl'
REPLY_FIELDS = ('text', 'thinking')


def _paths(data: bytes) -> set[str]:
    return {m.group(0).decode(errors='replace') for m in MACHINE_PATH.finditer(data)}


def machine_paths(data: bytes, path: str = '') -> list[str]:
    """The absolute machine paths in a file's bytes, so a shared file never names the machine that wrote it.

    `path` is the file's manifest path. In a file of model replies, the text of a reply is held to this machine's home
    folder and user name, and everything else, as in any other file, to every machine path."""
    if not fnmatch.fnmatch(path, REPLIES):
        return sorted(_paths(data))
    found = set()
    for line in data.splitlines():
        try:
            record = json.loads(line)
        except ValueError:
            record = None
        if not isinstance(record, dict):
            found |= _paths(line)
            continue
        written = ' '.join(str(record.pop(field, '')) for field in REPLY_FIELDS)
        found |= _paths(json.dumps(record, ensure_ascii=False).encode())
        found |= {own for own in (str(Path.home()), Path.home().name) if own in written}
    return sorted(found)


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for block in iter(lambda: fh.read(chunk), b''):
            h.update(block)
    return h.hexdigest()


def load_manifest(path: Path = MANIFEST) -> dict:
    """Read MANIFEST.json and check the fields the pull and rebuild scripts rely on."""
    m = json.loads(Path(path).read_text())
    if m.get('version') != 1:
        raise ValueError(f'unknown manifest version {m.get("version")!r}')
    files = m.get('files')
    if not isinstance(files, dict):
        raise ValueError('manifest has no files table')
    for p, f in files.items():
        if p.startswith('/') or '..' in Path(p).parts:
            raise ValueError(f'manifest path must be relative and inside the repo: {p}')
        if not re.fullmatch(r'[0-9a-f]{64}', f.get('sha256', '')) or not isinstance(f.get('bytes'), int):
            raise ValueError(f'bad sha256 or bytes for {p}')
        if restricted_reason(p):
            raise ValueError(f'restricted file listed as shareable: {p}')
    for e in m.get('entries', []):
        for p in e.get('inputs', []) + e.get('code', []):
            if p not in files and p not in m.get('restricted', {}):
                raise ValueError(f'{e["label"]}: {p} is in neither files nor restricted')
    return m


def select_entries(manifest: dict, labels=(), paper_files=()) -> list[dict]:
    """Entries matching any label or paper file; all entries when both are empty. Unknown names raise."""
    entries = manifest['entries']
    if not labels and not paper_files:
        return list(entries)
    chosen, missing = [], []
    for name in labels:
        hit = [e for e in entries if e['label'] == name]
        missing += [] if hit else [f'label {name}']
        chosen += hit
    for name in paper_files:
        hit = [e for e in entries if e['paper_file'] == name or e['paper_file'].endswith('/' + name)]
        missing += [] if hit else [f'paper file {name}']
        chosen += hit
    if missing:
        raise KeyError('not in the manifest: ' + ', '.join(missing))
    seen, out = set(), []
    for e in chosen:
        key = (e['label'], e['paper_file'])
        if key not in seen:
            seen.add(key)
            out.append(e)
    return out


def _steps_key(entry: dict) -> str | None:
    run = entry.get('run') or {}
    return json.dumps(run.get('steps'), sort_keys=True) if run.get('steps') else None


def run_siblings(manifest: dict, entry: dict) -> list[dict]:
    """The entry and every entry with the same run steps: one run of the script draws all of them,
    so it reads the inputs of all of them."""
    key = _steps_key(entry)
    if key is None:
        return [entry]
    return [e for e in manifest['entries'] if _steps_key(e) == key] or [entry]


def files_for(manifest: dict, entries: list[dict]) -> list[str]:
    """Shareable files (inputs and code) the entries need, sorted, without duplicates.

    Includes the inputs of entries that share an entry's run steps, because the script reads them all."""
    wide = [s for e in entries for s in run_siblings(manifest, e)]
    need = {p for e in wide for p in e.get('inputs', []) + e.get('code', []) if p in manifest['files']}
    return sorted(need)


def check_local(manifest: dict, paths: list[str], root: Path = REPO) -> dict[str, list[str]]:
    """Sort paths into ok, missing and differs by comparing local bytes and sha256 with the manifest."""
    report = {'ok': [], 'missing': [], 'differs': []}
    for p in paths:
        f, local = manifest['files'][p], root / p
        if not local.is_file():
            report['missing'].append(p)
        elif local.stat().st_size != f['bytes'] or sha256_file(local) != f['sha256']:
            report['differs'].append(p)
        else:
            report['ok'].append(p)
    return report


# ---------------------------------------------------------------- build


def hub_listing(repo_id: str = HF_REPO) -> tuple[str, dict[str, list[str]]]:
    """The dataset's current commit, and its paths by content hash (sha256 of a large file, git blob id of a small one)."""
    from huggingface_hub import HfApi
    from huggingface_hub.hf_api import RepoFile

    api = HfApi()
    revision = api.dataset_info(repo_id).sha
    by_hash: dict[str, list[str]] = {}
    for f in api.list_repo_tree(repo_id, repo_type='dataset', revision=revision, recursive=True):
        if isinstance(f, RepoFile):
            by_hash.setdefault(f.lfs.sha256 if f.lfs else f.blob_id, []).append(f.path)
    return revision, by_hash


def hub_path(path: str, data: bytes, by_hash: dict[str, list[str]]) -> str | None:
    """Where the Hub holds exactly these bytes, or None. Prefers the copy whose path ends most like the local one."""
    blob = hashlib.sha1(b'blob %d\0' % len(data) + data).hexdigest()
    found = by_hash.get(hashlib.sha256(data).hexdigest(), []) + by_hash.get(blob, [])
    here = Path(path).parts[::-1]

    def shared(q: str) -> int:
        there = Path(q).parts[::-1]
        return next((i for i, (a, b) in enumerate(zip(here, there)) if a != b), min(len(here), len(there)))

    return min(found, key=lambda q: (-shared(q), len(q), q)) if found else None


def from_trace(src: dict, rows: list[dict]) -> list[str]:
    """Set code and inputs of every traced entry to the files its steps read; return the entries without a trace."""
    read: dict[tuple, list[dict]] = {}
    for r in rows:
        read.setdefault((r['entry'], r['paper_file']), []).append(r)
    untraced = []
    for e in src['entries']:
        got = read.get((e['label'], e['paper_file']))
        if got is None:
            untraced.append(e['label'])
            continue
        got = [r for r in got if r['access'] in ('read', 'missing')]
        e['code'] = sorted(r['path'] for r in got if r['kind'] == 'code')
        e['inputs'] = sorted(r['path'] for r in got if r['kind'] != 'code')
        if e['run'] and e['status'] != 'drawn' and any(p.startswith(PAPER_PREFIX) for p in e['inputs']):
            e['run']['seed_paper'] = True
    return untraced


def main_checkout() -> Path:
    """The checkout that holds out/: this one, or the repository a worktree belongs to."""
    r = subprocess.run(
        ['git', 'rev-parse', '--path-format=absolute', '--git-common-dir'], cwd=REPO, capture_output=True, text=True
    )
    return Path(r.stdout.strip()).parent if r.returncode == 0 else REPO


def _source_of(path: str, paper_dir: Path, session_dir: Path | None) -> Path | None:
    """Where to read a manifest path from on this machine: the paper or session original if present, else the repo."""
    if path.startswith(PAPER_PREFIX) and paper_dir and (paper_dir / path[len(PAPER_PREFIX) :]).is_file():
        return paper_dir / path[len(PAPER_PREFIX) :]
    if path.startswith(SESSION_PREFIX) and session_dir and (session_dir / path[len(SESSION_PREFIX) :]).is_file():
        return session_dir / path[len(SESSION_PREFIX) :]
    # A worktree has no out/ and no untracked caches: those are in the main checkout.
    return next((root / path for root in (REPO, main_checkout()) if (root / path).is_file()), None)


def git_state(paths: list[str]) -> dict[str, str]:
    """tracked, ignored or untracked for each repo path."""
    tracked = set(
        subprocess.run(['git', 'ls-files', '-z', '--', *paths], cwd=REPO, capture_output=True, text=True).stdout.split(
            '\0'
        )
    )
    ignored = set(
        subprocess.run(
            ['git', 'check-ignore', '--no-index', '-z', '--stdin'],
            cwd=REPO,
            input='\0'.join(paths),
            capture_output=True,
            text=True,
        ).stdout.split('\0')
    )
    return {p: 'tracked' if p in tracked else 'ignored' if p in ignored else 'untracked' for p in paths}


def committed_version(path: str) -> bytes | None:
    """The bytes of a tracked file at HEAD, or None when git cannot give them."""
    r = subprocess.run(['git', 'show', f'HEAD:{path}'], cwd=REPO, capture_output=True)
    return r.stdout if r.returncode == 0 else None


def build(paper_dir: Path, session_dir: Path | None, stage: Path | None, hub: tuple[str, dict]) -> dict:
    src = json.loads(SOURCES.read_text())
    every = sorted({p for e in src['entries'] for p in e.get('inputs', []) + e.get('code', [])})
    files, restricted, missing, uncommitted, leaks = {}, {}, [], [], {}
    revision, by_hash = hub
    code = {p for e in src['entries'] for p in e.get('code', [])}
    state = git_state(every)
    for p in every:
        reason = restricted_reason(p)
        if reason:
            restricted[p] = reason
            continue
        where = _source_of(p, paper_dir, session_dir)
        if where is None:
            missing.append(p)
            continue
        body = committed_version(p) if state[p] == 'tracked' else None
        if body is not None and body == where.read_bytes():
            body = None
        if body is not None:
            # A clone holds the committed file, so the manifest describes that one, not an edit in progress here.
            uncommitted.append(p)
        data = body if body is not None else where.read_bytes()
        found = machine_paths(data, p)
        if found:
            leaks[p] = found
        files[p] = {
            'bytes': len(data),
            'sha256': hashlib.sha256(data).hexdigest(),
            'hub': hub_path(p, data, by_hash),
            'kind': 'code' if p in code else 'paper_input' if p.startswith(PAPER_PREFIX) else 'data',
            'git': 'outside_repo' if p.startswith((PAPER_PREFIX, SESSION_PREFIX)) else state[p],
        }
        if stage:
            dest = stage / p
            dest.parent.mkdir(parents=True, exist_ok=True)
            if body is not None:
                dest.write_bytes(body)
            else:
                shutil.copy2(where, dest)
    entries = []
    for e in src['entries']:
        e = dict(e)
        need = [p for p in e.get('inputs', []) + e.get('code', []) if p in restricted]
        gone = [p for p in e.get('inputs', []) + e.get('code', []) if p in missing]
        e['needs_restricted_data'] = [{'path': p, 'why': restricted[p]} for p in need]
        e['missing_inputs'] = gone
        e['input_bytes'] = sum(files[p]['bytes'] for p in e.get('inputs', []) if p in files)
        entries.append(e)
    manifest = {
        'version': 1,
        'hf_dataset': HF_REPO,
        'hf_subdir': HF_SUBDIR,
        'hf_revision': revision,
        'about': 'Every paper figure and table: its script, run steps, code and inputs. Paths are relative to the '
        'stakes_score_arxiv repository root. out/paper_inputs/<p> is file <p> of the paper repository; '
        'out/session_scripts/<p> is a script kept only on the Hub so far.',
        'totals': {
            'entries': len(entries),
            'files': len(files),
            'bytes': sum(f['bytes'] for f in files.values()),
            'restricted': len(restricted),
            'data_not_on_hub': sum(f['hub'] is None and f['git'] != 'tracked' for f in files.values()),
            'missing': len(missing),
            'entries_needing_restricted_data': sum(bool(e['needs_restricted_data']) for e in entries),
        },
        'rewrite': src.get('rewrite', []),
        'restricted': restricted,
        'missing': missing,
        'entries': entries,
        'files': dict(sorted(files.items())),
    }
    MANIFEST.write_text(json.dumps(manifest, indent=1) + '\n')
    manifest['_uncommitted'] = uncommitted  # reported by main(), never written
    manifest['_leaks'] = leaks  # reported by main(), never written
    return manifest


# ---------------------------------------------------------------- import from inventories

# Where the inventories and the scripts point on the machine that made them. `import` sets these from its arguments
# and writes them into sources.json as `rewrite`, so rebuild_figures.py can point a copy of each script elsewhere.
HOME_REPO = str(REPO) + '/'
HOME_PAPER = str(REPO.parent / 'papers' / 'stakes') + '/'
HOME_SESSION = ''

PY = '{py}'
FP_PKG = ['for_paper/__init__.py', 'for_paper/style.py', 'for_paper/grid.py']


def _paper_figs_run(module_root: str, fn: str, pythonpath: str) -> dict:
    # -P keeps the working folder off sys.path, so `import for_paper` finds the copy named in PYTHONPATH (a session
    # or nine-model package) and not the repository's own for_paper/.
    return {
        'steps': [
            {
                'argv': [
                    PY,
                    '-P',
                    '-c',
                    f'import pathlib; from {module_root} import {fn}; '
                    f'print({fn}(out_dir=pathlib.Path("{{paper}}/figures")))',
                ],
                'env': {'PYTHONPATH': pythonpath},
            }
        ]
    }


def _paper_arg(script: str, *extra: str) -> dict:
    return {'relocate': [str(Path(script).parent)], 'steps': [{'argv': [PY, '{mirror}/' + script, *extra]}]}


# How to run each producer. Placeholders: {py} python, {repo} this repo, {out} the chosen output folder,
# {paper} = {out}/paper (laid out like the paper repo), {mirror} = {out}/_code/<label>: a mirror of this repo in which
# each `relocate` folder is a real copy with every home path rewritten, and everything else links to the repo. A
# script in the mirror finds its inputs as before, and what it writes beside itself stays in the copy.
RUNS = {
    'for_paper/cross_model_headline/make_fig.py': {
        'relocate': ['for_paper/cross_model_headline'],
        'steps': [
            {'argv': [PY, '{mirror}/for_paper/cross_model_headline/make_fig.py'], 'env': {'PYTHONPATH': '{repo}'}}
        ],
        'code': ['out/cross_model_registration/shape_correspondence_free/common.py'],
    },
    SESSION_PREFIX + 'olmo_fig/make_olmo_fig.py': {
        'relocate': [SESSION_PREFIX + 'olmo_fig'],
        'steps': [
            {
                'argv': [
                    PY,
                    '{mirror}/' + SESSION_PREFIX + 'olmo_fig/make_olmo_fig.py',
                    '{repo}/out/olmo_stages/table.csv',
                    '{paper}/figures/olmo_stages/olmo_stages.pdf',
                    '{out}/olmo_stages.png',
                ]
            }
        ],
    },
    'out/ask_model/paper/make.py': _paper_arg('out/ask_model/paper/make.py', '{paper}'),
    'out/behavior/paper/behavior_agent.py': _paper_arg(
        'out/behavior/paper/behavior_agent.py', '{paper}/figures/results'
    ),
    'out/behavior/paper/behavior_chat.py': {
        'relocate': ['out/behavior/paper', SESSION_PREFIX + 'behavior_steer/chat'],
        'steps': [
            {
                'argv': [
                    PY,
                    '{mirror}/' + SESSION_PREFIX + 'behavior_steer/chat/compute.py',
                    '{out}/behavior_chat_rho.csv',
                ]
            },
            {
                'argv': [
                    PY,
                    '{mirror}/out/behavior/paper/behavior_chat.py',
                    '{out}/behavior_chat_rho.csv',
                    '{paper}/figures/results/behavior_chat',
                ]
            },
        ],
        'code': [SESSION_PREFIX + 'behavior_steer/chat/compute.py'],
    },
    'out/behavior/paper/steering_dose.py': _paper_arg(
        'out/behavior/paper/steering_dose.py', '{paper}/figures/results/steering_dose'
    ),
    'out/cross_model_paper/make.py': {
        'relocate': ['out/cross_model_paper'],
        'steps': [{'argv': [PY, '{mirror}/out/cross_model_paper/make.py'], 'env': {'PAPER': '{paper}'}}],
    },
    'out/curve_geometry_paper/make.py': _paper_arg('out/curve_geometry_paper/make.py', '{paper}'),
    'out/curve_probes/paper/make.py': _paper_arg('out/curve_probes/paper/make.py', '{paper}'),
    'out/curve_vs_score_evals/paper/make.py': _paper_arg('out/curve_vs_score_evals/paper/make.py', '{paper}'),
    'out/interval_scale/paper/make.py': _paper_arg(
        'out/interval_scale/paper/make.py', '{paper}', '{out}/interval_scale_numbers.json'
    ),
    'out/interval_transform/paper/make.py': _paper_arg(
        'out/interval_transform/paper/make.py', '{paper}', '{out}/interval_transform_numbers.json'
    ),
    'out/labeler_agreement/paper/make.py': _paper_arg('out/labeler_agreement/paper/make.py', '{paper}'),
    'out/layer_sweep/paper/make_layer_sweep.py': _paper_arg('out/layer_sweep/paper/make_layer_sweep.py', '{paper}'),
    'out/mup_probes/paper/make.py': _paper_arg('out/mup_probes/paper/make.py', '{paper}'),
    'out/multi_turn_extra/paper/make.py': _paper_arg('out/multi_turn_extra/paper/make.py', '{paper}'),
    'out/random_init/paper/make_table.py': _paper_arg(
        'out/random_init/paper/make_table.py', '{paper}/tables/random_init/random_init.tex'
    ),
    'out/results_draft/make_tables.py': _paper_arg('out/results_draft/make_tables.py', '{paper}/tables/results'),
    'out/severity_people/paper/make.py': _paper_arg('out/severity_people/paper/make.py', '{paper}'),
    'out/text_baselines/paper/make.py': _paper_arg('out/text_baselines/paper/make.py', '{paper}'),
    'out/token_positions/paper/make_token_positions.py': _paper_arg(
        'out/token_positions/paper/make_token_positions.py'
    ),
    # These two write into out/<their folder>/ relative to the working folder, so they run inside the mirror.
    'out/curve_vs_readout/plot.py': {
        'relocate': ['out/curve_vs_readout'],
        'steps': [
            {
                'argv': [PY, 'out/curve_vs_readout/plot.py'],
                'cwd': '{mirror}',
                'env': {'PYTHONPATH': '{repo}', 'PAPER_FIG_DIR': '{paper}/figures'},
            }
        ],
        'code': ['for_paper/__init__.py', 'for_paper/style.py'],
    },
    'out/score_curve_agreement/agreement.py': {
        'relocate': ['out/score_curve_agreement'],
        'steps': [
            {
                'argv': [PY, 'out/score_curve_agreement/agreement.py'],
                'cwd': '{mirror}',
                'env': {'PYTHONPATH': '{repo}', 'PAPER_FIG_DIR': '{paper}/figures'},
            }
        ],
        'code': ['for_paper/__init__.py', 'for_paper/style.py'],
    },
    SESSION_PREFIX + 'tablestyle/ctrlfig/labeler.py': {
        'relocate': [SESSION_PREFIX + 'tablestyle/ctrlfig'],
        'steps': [{'argv': [PY, '{mirror}/' + SESSION_PREFIX + 'tablestyle/ctrlfig/labeler.py', '{paper}']}],
    },
    SESSION_PREFIX + 'tablestyle/ctrlfig/layer.py': {
        'relocate': [SESSION_PREFIX + 'tablestyle/ctrlfig'],
        'steps': [{'argv': [PY, '{mirror}/' + SESSION_PREFIX + 'tablestyle/ctrlfig/layer.py', '{paper}']}],
    },
}
MANUAL = {
    SESSION_PREFIX
    + 'w/tables.py': 'tables.py fills the cells of tables that already exist (its `write` mode edits them in place, its `check` '
    'mode compares every cell with values.json). It writes into a hard-coded paper worktree, so it is not run '
    'automatically: copy out/session_scripts/w and the paper tables somewhere safe, point its WT path there, '
    'then run `tables.py write` and `tables.py check`.',
}
# Absolute paths the scripts hard-code, matched by shape rather than by anyone's home folder, and what a relocated
# copy uses instead. rebuild_figures.py applies them in one pass, first match wins.
_SEG = r"(?:/[^/\s'\"]+)*"
REWRITE = [
    [r'(?:/private)?/tmp/claude-\d+/s/\d+/scratchpad', '{out}/scratch'],
    [_SEG + r'/papers/stakes/worktree/[A-Za-z0-9_.-]+', '{paper}'],
    [_SEG + r'/papers/stakes(?![A-Za-z0-9_])', '{paper}'],
    [_SEG + r'/stakes_score_arxiv(?![A-Za-z0-9_])', '{repo}'],
]


def _scrub(text: str) -> str:
    """Notes keep no absolute path of this machine."""
    for pattern, repl in REWRITE:
        text = re.sub(
            pattern,
            repl.replace('{out}/scratch', '<session folder>').replace('{paper}', '<paper>').replace('{repo}', '<repo>'),
            text,
        )
    return re.sub(r'(?:/private)?/tmp(?=[)\s,.])', 'a temporary folder', text)


SVG_NOTE = 'Drawn by hand: the source is the SVG beside the PDF in the paper repo, exported with rsvg-convert.'


def _rel(p: str) -> str:
    p = p.split(' (')[0].strip()
    if p.startswith(HOME_REPO):
        return p[len(HOME_REPO) :]
    if p.startswith(HOME_PAPER):
        return PAPER_PREFIX + p[len(HOME_PAPER) :]
    if p.startswith(HOME_SESSION):
        return SESSION_PREFIX + p[len(HOME_SESSION) :]
    return p


def _paper_file(raw: str) -> tuple[str, str | None]:
    """(path inside the paper repo, the .tex that includes it) from the three inventory spellings."""
    inc = None
    if ' -> ' in raw:
        inc, raw = (s.strip() for s in raw.split(' -> ', 1))
    if raw.startswith(HOME_PAPER):
        raw = raw[len(HOME_PAPER) :]
    return raw, inc


def _code_for(script: str) -> list[str]:
    """The .py files a producer needs: its own folder, plus the package it imports from."""

    def pys(folder: str, recursive: bool = False) -> list[str]:
        base = HOME_SESSION + folder[len(SESSION_PREFIX) :] if folder.startswith(SESSION_PREFIX) else str(REPO / folder)
        globber = Path(base).rglob if recursive else Path(base).glob
        root = Path(base)
        return sorted(f'{folder}/{q.relative_to(root)}' for q in globber('*.py') if '__pycache__' not in q.parts)

    if script.startswith(SESSION_PREFIX + 'tablestyle/design/results_src'):
        base = SESSION_PREFIX + 'tablestyle/design/results_src'
        return pys(base + '/for_paper', True) + [base + '/run.sh']
    if script.startswith('out/for_paper_nine_models'):
        return pys('out/for_paper_nine_models', True)
    if script.startswith('for_paper/paper_figs'):
        return FP_PKG + pys('for_paper/paper_figs') + pys('for_paper/diagrams')
    if script.startswith('for_paper/diagrams'):
        return FP_PKG + pys('for_paper/diagrams')
    return pys(str(Path(script).parent))


def import_inventories(paths: list[Path]) -> dict:
    """Merge the inventory JSONs into sources.json: one entry per paper file and label, inputs deduplicated."""
    merged: dict[tuple, dict] = {}
    for inv in paths:
        part = inv.stem.replace('inventory_', '')
        for row in json.loads(inv.read_text()):
            pf, inc = _paper_file(row['paper_file'])
            raw_script = row.get('script') or ''
            fn = None
            m = re.search(r'::\s*(build_\w+)|\((build_\w+)\)', raw_script)
            if m:
                fn = m.group(1) or m.group(2)
            script = _rel(re.split(r'\s*::|\s+\(', raw_script)[0]) if raw_script else None
            run_key = script
            orphan = bool(row.get('orphan')) or row.get('status') == 'ORPHAN' or not script
            inputs = []
            for i in row.get('inputs', []) + row.get('upstream_inputs', []):
                inputs.append(_rel(i['path']))
            e = {
                'label': row.get('label'),
                'paper_file': pf,
                'included_from': row.get('included_from') or inc,
                'part': part,
                'script': None if (orphan and not fn) else script,
                'function': fn,
                'status': 'script',
                'inputs': inputs,
                'code': [],
                'run': None,
                'side_writes': [],
                'notes': (row.get('notes') or '')
                .replace(HOME_SESSION, SESSION_PREFIX)
                .replace(HOME_REPO, '')
                .replace(HOME_PAPER, '<paper>/'),
            }
            if (
                pf.endswith('.pdf')
                and (Path(HOME_PAPER) / pf).with_suffix('.svg').is_file()
                and (orphan or 'diagrams/dataset_structure' in raw_script)
            ):
                svg = PAPER_PREFIX + str(Path(pf).with_suffix('.svg'))
                e.update(
                    status='drawn',
                    script=None,
                    inputs=[svg] + inputs,
                    run={'steps': [{'argv': ['rsvg-convert', '-f', 'pdf', '{repo}/' + svg, '-o', '{paper}/' + pf]}]},
                )
                e['notes'] = (SVG_NOTE + ' ' + e['notes']).strip()
            elif fn and script and script.startswith(SESSION_PREFIX + 'tablestyle/design/results_src'):
                pkg = SESSION_PREFIX + 'tablestyle/design/results_src'
                e['code'] = _code_for(script)
                e['run'] = {
                    'relocate': [pkg + '/for_paper'],
                    **_paper_figs_run('for_paper.paper_figs', fn, '{mirror}/' + pkg + ':{repo}'),
                }
            elif fn and script and script.startswith('out/for_paper_nine_models'):
                e['code'] = _code_for(script)
                e['run'] = {
                    'relocate': ['out/for_paper_nine_models'],
                    **_paper_figs_run('for_paper_nine_models.paper_figs', fn, '{mirror}/out:{repo}'),
                }
            elif fn and script and script.startswith('for_paper/paper_figs'):
                e['code'] = _code_for(script)
                e['run'] = _paper_figs_run('for_paper.paper_figs', fn, '{repo}')
            elif script in MANUAL:
                e['status'] = 'manual'
                e['code'] = sorted({script, SESSION_PREFIX + 'w/merge.py'})
                e['notes'] = (MANUAL[script] + ' ' + e['notes']).strip()
            elif script and run_key in RUNS:
                spec = json.loads(json.dumps(RUNS[run_key]))
                e['code'] = sorted(set(_code_for(script) + spec.pop('code', [])))
                e['side_writes'] = spec.pop('side_writes', [])
                e['run'] = spec
            elif script and script.startswith('for_paper/main_plots/'):
                e['code'] = _code_for(script)
                e['run'] = {
                    'relocate': ['for_paper/main_plots'],
                    'seed_paper': True,
                    'steps': [
                        {
                            'argv': [PY, Path(script).name],
                            'cwd': '{mirror}/for_paper/main_plots',
                            'env': {'STAKES_PAPER': '{paper}', 'STAKES_PNG_DIR': '{out}/png'},
                        }
                    ],
                }
            elif script and script.startswith('for_paper/diagrams/'):
                e['code'] = _code_for(script)
            elif orphan:
                e['status'] = 'orphan'
            else:
                e['status'] = 'no_run_spec'
                e['code'] = _code_for(script) if script else []
            key = (e['label'], e['paper_file'])
            if key in merged:
                old = merged[key]
                old['inputs'] = sorted(set(old['inputs']) | set(e['inputs']))
                old['notes'] = (old['notes'] + ' | ' + e['notes']).strip(' |')
            else:
                e['inputs'] = sorted(set(e['inputs']))
                merged[key] = e
    entries = sorted(
        merged.values(),
        key=lambda e: ({'main': 0, 'app1': 1, 'app2': 2}.get(e['part'], 3), e['paper_file'], e['label'] or ''),
    )
    for e in entries:
        # Seed the paper copy with every paper file the entry reads (main plots parse tables/results/*.tex).
        if any(p.startswith(PAPER_PREFIX) and p.endswith('.tex') for p in e['inputs']) and e['run']:
            e['run']['seed_paper'] = True
    for e in entries:
        e['notes'] = _scrub(e['notes'])
    return {
        'version': 1,
        'about': 'Hand-maintained source of paper_data/MANIFEST.json. Edit an entry when its figure changes, '
        'then run scripts/figure_manifest.py build.',
        'rewrite': REWRITE,
        'entries': entries,
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    b = sub.add_parser('build', help='write paper_data/MANIFEST.json from sources.json and the files on disk')
    b.add_argument(
        '--paper-dir',
        type=Path,
        default=main_checkout().parent / 'papers' / 'stakes',
        help='the paper checkout (default: ../papers/stakes beside this repo)',
    )
    b.add_argument(
        '--session-dir',
        type=Path,
        default=os.environ.get('FIGURE_SESSION_DIR'),
        help='folder of the session scripts (default: $FIGURE_SESSION_DIR)',
    )
    b.add_argument('--stage', type=Path, help='also copy every shareable file here, at its manifest path')
    t = sub.add_parser('from-trace', help='fill code and inputs of sources.json from paper_data/inputs_traced.tsv')
    t.add_argument('--tsv', type=Path, default=TRACED)
    i = sub.add_parser('import', help='rebuild paper_data/sources.json from inventory JSONs')
    i.add_argument('inventories', nargs='+', type=Path, help='inventory JSON files to merge')
    i.add_argument('--session-dir', required=True, help='the session folder the inventories name')
    a = ap.parse_args(argv)
    if a.cmd == 'import':
        global HOME_SESSION
        HOME_SESSION = str(Path(a.session_dir).resolve()) + '/'
        src = import_inventories(a.inventories)
        DATA_DIR.mkdir(exist_ok=True)
        SOURCES.write_text(json.dumps(src, indent=1) + '\n')
        print(f'wrote {SOURCES.relative_to(REPO)}: {len(src["entries"])} entries')
        return 0
    if a.cmd == 'from-trace':
        src = json.loads(SOURCES.read_text())
        with open(a.tsv, newline='') as fh:
            untraced = from_trace(src, list(csv.DictReader(fh, delimiter='\t')))
        SOURCES.write_text(json.dumps(src, indent=1) + '\n')
        print(f'wrote {SOURCES.relative_to(REPO)}: {len(src["entries"])} entries, {len(untraced)} without a trace')
        for label in untraced:
            print('NOT TRACED', label)
        return 0
    m = build(a.paper_dir, a.session_dir and Path(a.session_dir), a.stage, hub_listing())
    t = m['totals']
    print(
        f'wrote {MANIFEST.relative_to(REPO)}: {t["entries"]} entries, {t["files"]} shareable files, '
        f'{t["bytes"]:,} bytes, {t["restricted"]} restricted, {t["missing"]} missing, '
        f'{t["data_not_on_hub"]} neither in git nor on the Hub, '
        f'{t["entries_needing_restricted_data"]} entries need restricted data'
    )
    for p in m['missing']:
        print('MISSING', p)
    for p in m['_uncommitted']:
        print('UNCOMMITTED', p, '(edited here but not committed: the manifest and the stage hold the committed file)')
    for p, found in m['_leaks'].items():
        print('MACHINE PATH', p, ' '.join(found), '(replace it with a path from the repository root before upload)')
    return 1 if m['missing'] or m['_leaks'] else 0


if __name__ == '__main__':
    sys.exit(main())
