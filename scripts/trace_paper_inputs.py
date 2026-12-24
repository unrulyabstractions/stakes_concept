"""List the files that each paper figure and table really reads, by running its steps and logging every open.

For each entry of paper_data/sources.json this runs the entry's steps through scripts/rebuild_figures.py, with
  * an audit hook on `open` in every Python process (scripts/trace_hook/sitecustomize.py);
  * a sandbox (macOS sandbox-exec) that refuses every write into this repository and into the paper repository
    except under the trace folder, and every read of the ratings by people and of the LLM cache;
  * a copy of the paper's .tex and .svg files as the paper folder, so a script that parses a paper table finds it.
Entries with the same steps run once. The `manual` entries share one more run, `tables.py stale -v`, which fills
their cells from the sources and compares them with the paper.

Writes paper_data/inputs_traced.tsv, one row per entry and file:
  entry, paper_file   the LaTeX label and the paper file ('fill_tables' is the run of the table filler)
  path                from the repository root; out/paper_inputs/<p> is file <p> of the paper repository;
                      {out}/<p> and {paper}/<p> are files the step made in its own work folder
  kind                code (.py, .sh) or data
  bytes, sha256       of the file on disk; empty for a file the step made, and for a missing one
  git                 tracked, ignored, untracked, or outside_repo for a paper file
  access              read, written, or missing (the step asked for it and it is not on disk)
and <trace folder>/status.json, one record per run: ok or not, the log's last line, the missing files.

    .venv/bin/python scripts/trace_paper_inputs.py                       # every entry
    .venv/bin/python scripts/trace_paper_inputs.py --only qwen_sizes     # entries whose label or file holds this
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
# The main checkout: out/ and the untracked caches of for_paper/ are only there, also when this runs from a worktree.
MAIN = Path(
    subprocess.run(
        ['git', 'rev-parse', '--path-format=absolute', '--git-common-dir'],
        cwd=HERE,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
).parent
sys.path.insert(0, str(MAIN / 'scripts'))
import figure_manifest as fm  # noqa: E402
import rebuild_figures as rb  # noqa: E402

COLUMNS = ['entry', 'paper_file', 'path', 'kind', 'bytes', 'sha256', 'git', 'access']
FORBIDDEN = ('out/human_ratings', 'out/llm_cache')
SKIP = ('.venv/', '.git/', 'worktree/')
FILL = {
    'label': 'fill_tables',
    'status': 'script',
    'paper_file': 'tables',
    'run': {
        'steps': [
            {
                'argv': ['{py}', '{repo}/for_paper/rebuild/fill_tables/tables.py', 'stale', '-v'],
                'env': {'STAKES_PAPER': '{paper}', 'STAKES_SCRATCH': '{out}/scratch'},
            }
        ]
    },
}


def sandbox_profile(trace: Path, paper: Path) -> str:
    """Seatbelt rules; the last rule that matches wins."""
    bad = ' '.join(f'(subpath "{MAIN / f}")' for f in FORBIDDEN)
    return (
        f'(version 1)(allow default)(deny file-write* (subpath "{MAIN}") (subpath "{paper}"))'
        f'(allow file-write* (subpath "{trace}"))(deny file-read-data {bad})'
    )


def seed_paper(paper: Path, dest: Path) -> None:
    for f in paper.rglob('*'):
        rel = f.relative_to(paper)
        if f.suffix in ('.tex', '.svg') and rel.parts[0] not in ('worktree', 'tmp', '.git') and f.is_file():
            (dest / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, dest / rel)


def wrapper(run_dir: Path, trace: Path, paper: Path, py: str, optimize: bool) -> Path:
    """The interpreter that rebuild_figures.py calls for this run: the real one, inside the sandbox, with the hook."""
    log, w = run_dir / 'opens.tsv', run_dir / 'python.sh'
    w.write_text(
        '#!/bin/sh\n'
        f'export PAPER_TRACE_LOG={shlex.quote(str(log))}\n'
        f'export PAPER_TRACE_ROOTS={shlex.quote(str(MAIN) + os.pathsep + str(paper))}\n'
        f'export PYTHONPATH={shlex.quote(str(HERE / "trace_hook"))}:"$PYTHONPATH"\n'
        'export PYTHONDONTWRITEBYTECODE=1\n'
        f'export PYTHONOPTIMIZE={"1" if optimize else ""}\n'
        f'exec sandbox-exec -p {shlex.quote(sandbox_profile(trace, paper))} {shlex.quote(py)} "$@"\n'
    )
    w.chmod(0o755)
    return w


def logical(path: str, work: Path, paper: Path) -> str | None:
    """A logged absolute path as a manifest path, or None for a file that is no input (environment, git, worktrees)."""
    pyc = re.fullmatch(r'(.*)/__pycache__/([^/]+?)\.cpython-\d+(?:\.opt-\d)?\.pyc(?:\.\d+)?', path)
    if pyc:
        path = f'{pyc[1]}/{pyc[2]}.py'
    for root, prefix in ((work / 'code', ''), (work / 'paper', '{paper}/'), (work, '{out}/'), (MAIN, '')):
        if path.startswith(f'{root}/'):
            real = os.path.realpath(path)
            if root == work and not real.startswith(f'{os.path.realpath(work)}/'):
                return logical(real, work, paper)  # a link from the work folder into the repository
            rel = path[len(str(root)) + 1 :]
            return None if not prefix and rel.startswith(SKIP) else prefix + rel
    if path.startswith(f'{paper}/'):
        return fm.PAPER_PREFIX + path[len(str(paper)) + 1 :]
    return None


def read_log(log: Path, work: Path, paper: Path, seeded: set[str]) -> dict[str, str]:
    """path -> read, written or missing, from the first way the run opened each file."""
    access: dict[str, str] = {}
    for line in log.read_text().splitlines() if log.exists() else []:
        kind, raw = line.split('\t', 1)
        p = logical(raw, work, paper)
        if p is None or kind == 'L':
            continue
        if p.startswith('{paper}/') and kind != 'W' and p[8:] in seeded and access.get(p) != 'written':
            p = fm.PAPER_PREFIX + p[8:]
        if p.startswith('{') and kind != 'W':
            continue  # the step reads back what it made
        here = source_file(p, paper)
        state = 'written' if kind == 'W' else 'read' if here and here.is_file() else 'missing'
        if here and here.is_dir():
            continue
        access.setdefault(p, state)
    return access


def source_file(p: str, paper: Path) -> Path | None:
    if p.startswith('{'):
        return None
    q = paper / p[len(fm.PAPER_PREFIX) :] if p.startswith(fm.PAPER_PREFIX) else MAIN / p
    return q if q.exists() or not p.startswith(fm.PAPER_PREFIX) else MAIN / p


def trace(entries: list[dict], out: Path, paper: Path, py: str, rewrite: list) -> dict:
    """Run the steps that these entries share; return the status, the opened files and the entries left unwritten."""
    entry = entries[0]
    # Two entries may share a label, so the paper file names the work folder.
    name = f'{entry["label"]} {entry["paper_file"]}'
    work = out / '_entries' / rb.safe_name(name)
    if work.exists():
        shutil.rmtree(work)  # this script's own scratch of the run before
    work.mkdir(parents=True)
    seed_paper(paper, work / 'paper')
    seeded = {str(f.relative_to(work / 'paper')) for f in (work / 'paper').rglob('*') if f.is_file()}
    # The paper folder is seeded above, from the paper itself, so rebuild_figures.py must not seed older copies.
    # A hand-drawn figure is exported from the paper's own SVG, not from the copy under out/paper_inputs/.
    steps = json.loads(json.dumps(entry['run']['steps']).replace('{repo}/' + fm.PAPER_PREFIX, '{paper}/'))
    e = {**entry, 'label': name, 'run': {**entry['run'], 'steps': steps, 'seed_paper': False}}
    log = out / '_logs' / f'{rb.safe_name(name)}.log'

    def run(optimize: bool) -> tuple[str, str]:
        try:
            status = rb.run_entry(e, {'rewrite': rewrite}, out, str(wrapper(work, out, paper, py, optimize)), False)
        except (OSError, RuntimeError) as exc:
            status = f'FAILED before running: {type(exc).__name__}: {exc}'
        tail = [x for x in log.read_text().splitlines() if x.strip()][-1:] if log.exists() else []
        return status, ''.join(tail)[:400]

    status, last = run(False)
    if last.startswith('AssertionError'):
        # The script refuses its data. Run it once more without assertions, only to log the files it reads after that.
        run(True)
    access = read_log(work / 'opens.tsv', work, paper, seeded)
    for st in rb.plan(e, out, py)[1]:
        for a in st['argv']:  # the script itself, and the SVG that a bare rsvg-convert step reads
            p = logical(a, work, paper) if a.startswith('/') and Path(a).is_file() else None
            if p and p.startswith('{paper}/') and p[8:] in seeded and access.get(p) != 'written':
                p = fm.PAPER_PREFIX + p[8:]
            if p and not p.startswith('{'):
                access.setdefault(p, 'read')
    # Some builders write their tables into a scratch folder; a file of the same folder name wins over a namesake.
    made = [p for p, how in access.items() if how == 'written' and p.startswith(('{paper}/', '{out}/'))]
    unwritten = []
    for x in entries if entry is not FILL else []:
        want = Path(x['paper_file'])
        hits = [p for p in made if Path(p).name == want.name]
        hits.sort(key=lambda p: (p != '{paper}/' + str(want), Path(p).parent.name != want.parent.name))
        found = rb.fill(hits[0], {'paper': str(work / 'paper'), 'out': str(work)}) if hits else None
        if entry['status'] == 'drawn':  # rsvg-convert is no Python process, so the log does not name its output
            found = str(work / 'paper' / want)
        if found and Path(found).is_file():
            (out / 'paper' / want).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(found, out / 'paper' / want)
        else:
            unwritten.append(str(want))
    ok = not status.startswith('FAILED') and not unwritten
    return {
        'label': entry['label'],
        'ok': ok,
        'status': status,
        'last_line': last,
        'unwritten': unwritten,
        'access': access,
    }


def rows_for(entries: list[dict], result: dict, facts: dict) -> list[list]:
    rows = []
    for e in entries:
        for p, a in sorted(result['access'].items()):
            size, sha, git = facts.get(p, ('', '', ''))
            kind = 'code' if p.endswith(('.py', '.sh')) else 'data'
            rows.append([e['label'], e['paper_file'], p, kind, size, sha, git, a])
    return rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--sources', type=Path, default=HERE.parent / 'paper_data' / 'sources.json')
    ap.add_argument('--tsv', type=Path, default=HERE.parent / 'paper_data' / 'inputs_traced.tsv')
    ap.add_argument('--trace-dir', type=Path, default=MAIN / 'out' / 'paper_inputs_trace', help='scratch folder')
    ap.add_argument('--paper-dir', type=Path, default=MAIN.parent / 'papers' / 'stakes', help='read only')
    ap.add_argument('--python', default=str(MAIN / '.venv/bin/python'), help='interpreter of the figure scripts')
    ap.add_argument('--only', help='trace only entries whose label or paper file holds this; keeps the other rows')
    ap.add_argument('--jobs', type=int, default=6)
    a = ap.parse_args(argv)
    out, paper = a.trace_dir.resolve(), a.paper_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)

    src = json.loads(a.sources.read_text())
    groups: dict[str, list[dict]] = {}
    for e in src['entries']:
        steps = (e.get('run') or {}).get('steps')
        if steps:
            groups.setdefault(json.dumps([steps, e['run'].get('relocate')], sort_keys=True), []).append(e)
    runs = [(g[0], g) for g in groups.values()]
    runs.append((FILL, [FILL] + [e for e in src['entries'] if e['status'] == 'manual']))
    if a.only:
        runs = [r for r in runs if any(a.only in f'{e["label"]} {e["paper_file"]}' for e in r[1])]

    def one(r):
        res = trace(r[1], out, paper, a.python, src.get('rewrite', []))
        print(f'{"ok  " if res["ok"] else "FAIL"} {res["label"]} {len(res["access"])} files', flush=True)
        return res

    with ThreadPoolExecutor(a.jobs) as pool:
        results = list(pool.map(one, runs))

    paths = sorted({p for r in results for p in r['access'] if not p.startswith('{')})
    git = fm.git_state(paths)
    facts = {}
    for p in paths:
        f = source_file(p, paper)
        state = 'outside_repo' if p.startswith(fm.PAPER_PREFIX) else git[p]
        readable = f.is_file() and not p.startswith(FORBIDDEN)
        facts[p] = (f.stat().st_size, fm.sha256_file(f), state) if readable else ('', '', state)

    rows = [row for (_, es), r in zip(runs, results) for row in rows_for(es, r, facts)]
    status = [
        {
            **{k: v for k, v in r.items() if k != 'access'},
            'entries': [e['paper_file'] for e in es],
            'missing': [p for p, x in r['access'].items() if x == 'missing'],
        }
        for (_, es), r in zip(runs, results)
    ]
    status_file = out / 'status.json'
    earlier = json.loads(status_file.read_text()) if status_file.is_file() else []
    if a.only and a.tsv.is_file():
        fresh = {(e['label'], e['paper_file']) for _, es in runs for e in es}
        with open(a.tsv, newline='') as fh:
            rows += [r for r in list(csv.reader(fh, delimiter='\t'))[1:] if (r[0], r[1]) not in fresh]
        new = {tuple(s['entries']) for s in status}
        status += [s for s in earlier if tuple(s['entries']) not in new]
    rows.sort(key=lambda r: (r[1], r[0], r[2]))
    with open(a.tsv, 'w', newline='') as fh:
        w = csv.writer(fh, delimiter='\t', lineterminator='\n')
        w.writerow(COLUMNS)
        w.writerows(rows)
    status_file.write_text(json.dumps(status, indent=1) + '\n')
    bad = [s for s in status if not s['ok']]
    print(f'wrote {a.tsv}: {len(rows)} rows; {len(status)} runs, {len(bad)} failed')
    for s in bad:
        print(f'FAILED {s["label"]}: {s["missing"][:1] or s["last_line"]} not written: {s["unwritten"]}')
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main())
