"""Rebuild paper figures and tables from their scripts into a folder of your choice, never into the paper.

For each chosen entry of paper_data/MANIFEST.json this script:
  1. checks the entry's inputs on disk against the manifest (pull them first with scripts/pull_figure_data.py);
  2. gives the entry its own work folder W = OUT/_entries/<label>/, so entries never overwrite each other's files;
  3. makes W/code, a mirror of this repository: the entry's `relocate` folders are real copies, and every other file
     and folder is a link back to the repository. In the copies it rewrites the absolute paths written into the
     scripts (the author's repo, paper and session folders), so a script reads its inputs as before and writes its
     figure under W/paper and its own side files inside the copy;
  4. runs the entry's steps and logs them to OUT/_logs/<label>.log;
  5. copies the entry's own paper file from W/paper to OUT/paper and reports it. The copies of an earlier run into
     the same OUT are removed before step 4, so a failed run leaves none.

OUT/paper/ is laid out like the paper repository, so OUT/paper/figures/main_plots/robustness.pdf is the rebuilt
figures/main_plots/robustness.pdf. Entries drawn by hand (SVG) are exported with rsvg-convert. Entries with no
script (orphans) or with manual steps are listed, not run.

An entry whose scripts write into this repository outside the mirror lists those files under `side_writes`; it
runs only with --allow-side-writes.

Most scripts need matplotlib, which .venv lacks. Run with it added:
  uv run --no-project --python .venv/bin/python --with matplotlib python scripts/rebuild_figures.py \\
      --out /tmp/figs --figure fig:robustness
  ... --out DIR                     # every entry that can run
  ... --out DIR --paper-file figures/olmo_stages/olmo_stages.pdf
  ... --out DIR --dry-run           # print the commands only
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from figure_manifest import (  # noqa: E402
    MANIFEST,
    PAPER_PREFIX,
    REPO,
    check_local,
    files_for,
    load_manifest,
    select_entries,
)

TEXT_SUFFIXES = {'.py', '.sh'}


def safe_name(label: str) -> str:
    return re.sub(r'[^A-Za-z0-9_.-]+', '_', label or 'unlabelled')


def fill(text: str, values: dict[str, str]) -> str:
    """Replace {py}, {repo}, {out}, {paper} and {mirror} in a manifest string."""
    for k, v in values.items():
        text = text.replace('{' + k + '}', v)
    return text


def rewrite_code(code_dir: Path, rules: list[list[str]], values: dict[str, str]) -> list[Path]:
    """Point every home path in the copied scripts at this machine; return the scratch folders they now name."""
    made = []
    for f in code_dir.rglob('*'):
        if f.suffix not in TEXT_SUFFIXES or not f.is_file():
            continue
        s = f.read_text()
        if rules:
            # One pass over the text, first rule wins, so a rewritten path is never rewritten again.
            combined = re.compile('|'.join(f'(?P<r{i}>{pattern})' for i, (pattern, _) in enumerate(rules)))
            subs = [fill(repl, values) for _, repl in rules]
            s = combined.sub(lambda mt: subs[int(mt.lastgroup[1:])], s)
        f.write_text(s)
        scratch = re.escape(values['out'] + '/scratch')
        made += [Path(m) for m in re.findall(scratch + r"[^'\"\s)]*", s)]
    return made


def build_mirror(relocate: list[str], mirror: Path, repo: Path = REPO) -> None:
    """Make mirror look like repo: each relocated folder is copied, every other entry is a symlink into repo."""
    if mirror.is_symlink() or mirror.is_file():
        raise RuntimeError(f'{mirror} is not a folder this script made')
    if mirror.exists():
        shutil.rmtree(mirror)  # only ever OUT/_entries/<label>/code, which this script owns
    mirror.mkdir(parents=True)
    rels = [Path(r) for r in relocate]
    for r in rels:
        if not (repo / r).is_dir():
            raise FileNotFoundError(f'{r} is not on disk: pull it with scripts/pull_figure_data.py')
    real = {Path()} | {r.parents[i] for r in rels for i in range(len(r.parts) - 1)}
    for d in sorted(real, key=lambda q: len(q.parts)):
        (mirror / d).mkdir(parents=True, exist_ok=True)
        for child in (repo / d).iterdir():
            rel = d / child.name
            if rel in real or rel in rels or child.name in ('__pycache__', 'worktree', '.git'):
                continue
            (mirror / rel).symlink_to(child)
    ignore = shutil.ignore_patterns('__pycache__', '*.pyc')
    for r in rels:
        shutil.copytree(repo / r, mirror / r, ignore=ignore, symlinks=True)


def plan(entry: dict, out: Path, py: str) -> tuple[dict, list[dict]]:
    """Placeholder values and the filled-in steps for one entry, all inside its own work folder."""
    work = out / '_entries' / safe_name(entry['label'])
    values = {'py': py, 'repo': str(REPO), 'out': str(work), 'paper': str(work / 'paper'), 'mirror': str(work / 'code')}
    steps = []
    for st in entry['run']['steps']:
        steps.append(
            {
                'argv': [fill(a, values) for a in st['argv']],
                'cwd': fill(st.get('cwd', '{repo}'), values),
                'env': {k: fill(v, values) for k, v in st.get('env', {}).items()},
            }
        )
    return values, steps


def run_entry(entry: dict, manifest: dict, out: Path, py: str, dry: bool) -> str:
    values, steps = plan(entry, out, py)
    if dry:
        for st in steps:
            env = ' '.join(f'{k}={v}' for k, v in st['env'].items())
            print(f'  cd {st["cwd"]} && {env} {subprocess.list2cmdline(st["argv"])}'.replace('  ', ' ', 1))
        return 'dry-run'
    mirror = Path(values['mirror'])
    relocate = entry['run'].get('relocate', [])
    build_mirror(relocate, mirror)
    # In the copies, the author's repo path becomes the mirror, so files a script writes beside itself stay there.
    for r in relocate:
        for d in rewrite_code(mirror / r, manifest.get('rewrite', []), {**values, 'repo': str(mirror)}):
            (d if not d.suffix else d.parent).mkdir(parents=True, exist_ok=True)
    paper = Path(values['paper'])
    target, final = paper / entry['paper_file'], out / 'paper' / entry['paper_file']
    for old in (target, final):  # of an earlier run into the same folder: a failed step must not leave it as the result
        old.unlink(missing_ok=True)
    if entry['run'].get('seed_paper'):
        for p in files_for(manifest, [entry]):  # with the inputs of entries drawn by the same run
            if p.startswith(PAPER_PREFIX) and (REPO / p).is_file():
                dest = paper / p[len(PAPER_PREFIX) :]
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(REPO / p, dest)
    target.parent.mkdir(parents=True, exist_ok=True)
    logs = out / '_logs'
    logs.mkdir(parents=True, exist_ok=True)
    start = time.time()
    with open(logs / f'{safe_name(entry["label"])}.log', 'w') as log:
        for st in steps:
            env = dict(os.environ)
            for k, v in st['env'].items():
                env[k] = v + (os.pathsep + env[k] if k == 'PYTHONPATH' and env.get(k) else '')
            # Every script may import the stakes_score package of this repository.
            env['PYTHONPATH'] = os.pathsep.join(q for q in (env.get('PYTHONPATH'), str(REPO)) if q)
            env.setdefault('MPLBACKEND', 'Agg')
            log.write(f'$ (cd {st["cwd"]}) {subprocess.list2cmdline(st["argv"])}\n')
            log.flush()
            rc = subprocess.run(st['argv'], cwd=st['cwd'], env=env, stdout=log, stderr=subprocess.STDOUT).returncode
            if rc:
                return f'FAILED (exit {rc}), see {logs / (safe_name(entry["label"]) + ".log")}'
    work = Path(values['out'])
    made = target if target.is_file() and target.stat().st_mtime >= start - 1 else None
    note = ''
    if made is None and (work / 'scratch').is_dir():
        # Some scripts write their tables into a fixed folder of their own, which the rewrite moved under W/scratch.
        hits = [q for q in (work / 'scratch').rglob(target.name) if q.stat().st_mtime >= start - 1]
        hits.sort(key=lambda q: q.parent.name != target.parent.name)
        if hits:
            made, note = hits[0], f' (written by the script to {hits[0]})'
    if made is None:
        return f'ran, but {target} was not written (see the log)'
    final.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(made, final)
    return f'made {final}{note}'


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', type=Path, required=True, help='folder for the rebuilt files (created if absent)')
    ap.add_argument(
        '--figure', action='append', default=[], metavar='LABEL', help='a LaTeX label, e.g. fig:robustness (repeatable)'
    )
    ap.add_argument(
        '--paper-file',
        action='append',
        default=[],
        metavar='PATH',
        help='a paper file path, e.g. figures/main_plots/robustness.pdf (repeatable)',
    )
    ap.add_argument('--manifest', type=Path, default=MANIFEST, help='figure manifest')
    ap.add_argument('--python', default=sys.executable, help='interpreter for the figure scripts')
    ap.add_argument(
        '--allow-side-writes',
        action='store_true',
        help='also run entries whose scripts write preview files into this repository',
    )
    ap.add_argument('--ignore-input-check', action='store_true', help='run even if inputs are missing or differ')
    ap.add_argument('--dry-run', action='store_true', help='print the commands only')
    a = ap.parse_args(argv)

    out = a.out.resolve()
    for d in (out, out / 'paper'):
        if (d / 'main.tex').exists():
            print(f'refusing: {d} holds main.tex, so it looks like the paper itself', file=sys.stderr)
            return 2
    m = load_manifest(a.manifest)
    try:
        entries = select_entries(m, a.figure, a.paper_file)
    except KeyError as exc:
        print(exc.args[0], file=sys.stderr)
        return 2
    failed = 0
    for e in entries:
        head = f'{e["label"]}  {e["paper_file"]}'
        if not e.get('run'):
            print(f'SKIP {head}: {e["status"]}, nothing to run. {e.get("notes", "")[:160]}')
            continue
        if e.get('needs_restricted_data') and not all((REPO / x['path']).is_file() for x in e['needs_restricted_data']):
            print(f'SKIP {head}: needs restricted data: ' + ', '.join(x['path'] for x in e['needs_restricted_data']))
            continue
        if e.get('side_writes') and not a.allow_side_writes:
            print(
                f'SKIP {head}: also writes into this repo ({"; ".join(e["side_writes"])}); '
                'pass --allow-side-writes to run it'
            )
            continue
        r = check_local(m, files_for(m, [e]))  # with the inputs of entries drawn by the same run
        if (r['missing'] or r['differs']) and not a.ignore_input_check:
            print(
                f'SKIP {head}: {len(r["missing"])} inputs missing, {len(r["differs"])} differ from the manifest '
                f'(first: {(r["missing"] + r["differs"])[0]}); pull them or pass --ignore-input-check'
            )
            failed += 1
            continue
        print(f'RUN  {head}')
        try:
            status = run_entry(e, m, out, a.python, a.dry_run)
        except (OSError, RuntimeError) as exc:
            status = f'FAILED before running: {type(exc).__name__}: {exc}'
        print(f'     {status}')
        failed += status.startswith(('FAILED', 'ran, but'))
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
