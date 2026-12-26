"""Remove a git worktree without losing a file that only it holds.

    python scripts/retire_worktree.py NAME [NAME ...] [--repo REPO] [--archive DIR] [--dry-run]

`git worktree remove` deletes untracked and ignored files without a word. This script first moves every
such file that the main checkout does not hold with the same content. An entry of the LLM response cache
that the main checkout lacks joins the main cache, where later runs read it. Every other file goes to
DIR/NAME/<its path> (default: <main checkout>/out/worktree_archive). Each move is checked by sha256 against
the hash taken before it, and a manifest of the moves is written beside the archive. The worktree is removed
only when a second walk finds nothing left that the main checkout lacks. The branch is kept.

It refuses a worktree with uncommitted changes to tracked files: commit them on its branch first.
Virtual environments and interpreter caches are rebuilt from the repository and are not kept.
"""

import argparse
import csv
import hashlib
import os
import subprocess
import sys
import time
from pathlib import Path

REBUILT = ('.venv', '__pycache__', '.pytest_cache', '.ruff_cache', '.mypy_cache', '.ipynb_checkpoints', 'node_modules')
CACHE = 'out/llm_cache/'


def git(where, *args):
    return subprocess.run(['git', '-C', str(where), *args], capture_output=True, text=True, check=True).stdout


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def own_files(worktree, main):
    """(links, files): the symlinks of the worktree, and [(relative path, sha256)] of every untracked or ignored
    file whose content the main checkout does not hold at the same path."""
    links, files = [], []
    for rel in git(worktree, 'ls-files', '-o', '-z').split('\0'):
        if not rel or rel.endswith('.DS_Store') or any(part in REBUILT for part in Path(rel).parts):
            continue
        path = worktree / rel
        if path.is_symlink():
            links.append(rel)
            continue
        digest = sha256(path)
        twin = main / rel
        if not (twin.is_file() and not twin.is_symlink() and twin.stat().st_size == path.stat().st_size and sha256(twin) == digest):
            files.append((rel, digest))
    return links, files


def retire(name, main, archive, dry_run):
    worktree = main / 'worktree' / name
    listed = [line.split(' ', 1)[1] for line in git(main, 'worktree', 'list', '--porcelain').splitlines() if line.startswith('worktree ')]
    if str(worktree) not in listed[1:]:
        sys.exit(f'refusing: {worktree} is not a worktree of {main}')
    changed = [line for line in git(worktree, 'status', '--porcelain', '-uno').splitlines() if line.strip()]
    if changed:
        sys.exit(f'refusing: {name} has {len(changed)} uncommitted changes to tracked files; commit them on its branch')
    links, files = own_files(worktree, main)
    to_cache = [(rel, d) for rel, d in files if rel.startswith(CACHE) and not (main / rel).exists()]
    print(f'{name}: {len(files)} files of its own ({len(to_cache)} new cache entries), {len(links)} symlinks', flush=True)
    if dry_run:
        return
    cached = set(to_cache)
    manifest = archive / f'{name}.moved.tsv'
    archive.mkdir(parents=True, exist_ok=True)
    with open(manifest, 'a', newline='') as out:
        rows = csv.writer(out, delimiter='\t')
        for rel, digest in files:
            target = (main if (rel, digest) in cached else archive / name) / rel
            if target.exists():
                sys.exit(f'refusing: {target} exists')
            target.parent.mkdir(parents=True, exist_ok=True)
            os.rename(worktree / rel, target)
            if sha256(target) != digest:
                sys.exit(f'refusing: {target} differs from the file that was moved')
            rows.writerow([time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), name, rel, digest, target])
    for rel in links:
        os.unlink(worktree / rel)  # removes the link, never its target
    links, left = own_files(worktree, main)
    if links or left:
        sys.exit(f'refusing: {name} still holds {len(left)} files of its own and {len(links)} symlinks')
    branch = git(worktree, 'rev-parse', '--abbrev-ref', 'HEAD').strip()
    git(main, 'worktree', 'remove', '--force', str(worktree))
    print(f'{name}: removed; branch {branch} kept; {len(files)} moves listed in {manifest}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('names', nargs='+')
    parser.add_argument('--repo', type=Path, default=Path(__file__).resolve().parent.parent)
    parser.add_argument('--archive', type=Path, help='default: REPO/out/worktree_archive')
    parser.add_argument('--dry-run', action='store_true', help='count and move nothing')
    args = parser.parse_args()
    repo = args.repo.resolve()
    archive = (args.archive or repo / 'out/worktree_archive').resolve()
    for name in args.names:
        retire(name, repo, archive, args.dry_run)
    git(repo, 'worktree', 'prune')
    return 0


if __name__ == '__main__':
    sys.exit(main())
