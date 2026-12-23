"""Download the inputs and code of the paper's figures and tables from the private Hugging Face dataset.

Reads paper_data/MANIFEST.json, picks the files the chosen figures need (all of them by default), downloads each
one the local copy lacks, checks its sha256 and puts it at its manifest path under the repository root (`out/...`,
`for_paper/...`). The manifest names each file's place on the Hub, at the dataset commit it was built from. A file of
the paper repository (`out/paper_inputs/...`) that the Hub lacks is copied from the paper checkout. A local file whose bytes differ from the manifest is left alone and reported, unless --overwrite.
Files that are never shared (human ratings, other groups' dataset text) are not on the Hub; the figures that read
them are listed at the end as needing restricted data.

The dataset is private: log in once with `hf auth login` as an account that can read it.

Run:
  .venv/bin/python scripts/pull_figure_data.py                       # every figure and table
  .venv/bin/python scripts/pull_figure_data.py --figure fig:robustness --figure tab:shuffled
  .venv/bin/python scripts/pull_figure_data.py --paper-file figures/main_plots/robustness.pdf
  .venv/bin/python scripts/pull_figure_data.py --list                # print what would be pulled, download nothing
  .venv/bin/python scripts/pull_figure_data.py --check               # only compare local files with the manifest
"""

from __future__ import annotations

import argparse
import shutil
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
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
    sha256_file,
)


def download(
    repo_id: str,
    paths: list[str],
    dest_root: Path,
    manifest: dict,
    overwrite: bool,
    revision: str | None = None,
    paper_dir: Path | None = None,
) -> dict[str, list[str]]:
    """Fetch paths from the Hub (or the paper checkout) into dest_root, checking every sha256 before a file is put in place."""
    from huggingface_hub import hf_hub_download

    report = {'pulled': [], 'already_ok': [], 'kept_local_differs': [], 'bad_sha': [], 'failed': [], 'not_on_hub': []}
    local = check_local(manifest, paths, dest_root)
    report['already_ok'] = local['ok']
    todo = local['missing'] + (local['differs'] if overwrite else [])
    report['kept_local_differs'] = [] if overwrite else local['differs']
    with tempfile.TemporaryDirectory(prefix='pull_figure_data_') as tmp:

        def fetch(job: tuple[int, str]) -> tuple[str, str]:
            """Put one file in place; return the report list it belongs to and its line there."""
            i, p = job
            f, folder = manifest['files'][p], Path(tmp) / str(i)  # two inputs may be one file on the Hub
            remote = f['hub'] if 'hub' in f else f"{manifest['hf_subdir']}/{p}" if manifest.get('hf_subdir') else p
            original = paper_dir / p[len(PAPER_PREFIX) :] if paper_dir and p.startswith(PAPER_PREFIX) else None
            if remote is not None:
                try:
                    got = Path(
                        hf_hub_download(repo_id, remote, repo_type='dataset', revision=revision, local_dir=str(folder))
                    )
                except Exception as exc:  # noqa: BLE001 - report every failure, keep going
                    return 'failed', f'{p}: {type(exc).__name__}: {exc}'
            elif original and original.is_file():
                folder.mkdir()
                got = Path(shutil.copyfile(original, folder / original.name))
            else:
                where = 'git' if f.get('git') == 'tracked' else 'the paper repository (--paper-dir)'
                return 'not_on_hub', f'{p}: get it from {where}'
            if got.stat().st_size != f['bytes'] or sha256_file(got) != f['sha256']:
                return 'bad_sha', p
            target = dest_root / p
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(got), target)
            return 'pulled', p

        with ThreadPoolExecutor(8) as pool:
            for outcome, line in pool.map(fetch, enumerate(todo)):
                report[outcome].append(line)
    return report


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--figure', action='append', default=[], metavar='LABEL', help='a LaTeX label, e.g. fig:robustness')
    ap.add_argument(
        '--paper-file',
        action='append',
        default=[],
        metavar='PATH',
        help='a file of the paper repo, e.g. figures/main_plots/robustness.pdf',
    )
    ap.add_argument('--manifest', type=Path, default=MANIFEST, help='figure manifest')
    ap.add_argument('--dest', type=Path, default=REPO, help='root to write into (default: this repository)')
    ap.add_argument('--repo-id', help='dataset to pull from (default: the manifest\'s hf_dataset)')
    ap.add_argument('--revision', help='a dataset commit or branch (default: the commit the manifest was built from)')
    ap.add_argument(
        '--paper-dir',
        type=Path,
        default=REPO.parent / 'papers' / 'stakes',
        help='the paper checkout, for paper files the Hub lacks (default: ../papers/stakes beside this repo)',
    )
    ap.add_argument('--overwrite', action='store_true', help='replace local files whose bytes differ')
    ap.add_argument('--list', action='store_true', help='print the files and sizes, download nothing')
    ap.add_argument('--check', action='store_true', help='compare local files with the manifest, download nothing')
    a = ap.parse_args(argv)

    m = load_manifest(a.manifest)
    try:
        entries = select_entries(m, a.figure, a.paper_file)
    except KeyError as exc:
        print(exc.args[0], file=sys.stderr)
        return 2
    paths = files_for(m, entries)
    total = sum(m['files'][p]['bytes'] for p in paths)
    print(f'{len(entries)} figures/tables, {len(paths)} files, {total:,} bytes')
    if a.list:
        for p in paths:
            print(f'{m["files"][p]["bytes"]:>12,}  {p}')
        rc = 0
    elif a.check:
        r = check_local(m, paths, a.dest)
        for k in ('missing', 'differs'):
            for p in r[k]:
                print(f'{k.upper():8} {p}')
        print(f'ok {len(r["ok"])}, missing {len(r["missing"])}, differs {len(r["differs"])}')
        rc = 0 if not r['missing'] and not r['differs'] else 1
    else:
        r = download(
            a.repo_id or m['hf_dataset'], paths, a.dest, m, a.overwrite, a.revision or m.get('hf_revision'), a.paper_dir
        )
        for k in ('kept_local_differs', 'bad_sha', 'failed', 'not_on_hub'):
            for p in r[k]:
                print(f'{k.upper()}  {p}')
        print(' '.join(f'{k} {len(v)}' for k, v in r.items()))
        rc = 0 if not (r['bad_sha'] or r['failed'] or r['kept_local_differs'] or r['not_on_hub']) else 1
    for e in entries:
        if e.get('needs_restricted_data'):
            need = e['needs_restricted_data']
            print(
                f'NEEDS RESTRICTED DATA  {e["label"]} ({e["paper_file"]}): {len(need)} files not shared, '
                f'e.g. {need[0]["path"]} [{need[0]["why"]}]'
            )
    return rc


if __name__ == '__main__':
    sys.exit(main())
