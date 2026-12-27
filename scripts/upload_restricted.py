"""Upload the files that hold other groups' dataset text to the two PRIVATE datasets, under restricted/.

upload_hf_data.py leaves these files on this machine. This script is the explicit opt-in for them. It takes
the classes of an audit's only_copies.tsv named in CLASSES and refuses when a dataset is not private.

    python scripts/upload_restricted.py scan     --audit out/disk_audit/20261222/only_copies.tsv --out DIR
    python scripts/upload_restricted.py scan     --files LIST [--text-check TABLE] --out DIR
    python scripts/upload_restricted.py matches  --files LIST --out DIR
    python scripts/upload_restricted.py upload   --out DIR
    python scripts/upload_restricted.py manifest --out DIR

scan      takes the files of an audit, or the files that LIST names. Each of those must be one that
          upload_hf_data.py holds back by its name, or one that TABLE lists as `external` with the same sha256.
          It checks every file on disk, hashes it, reads its content for credentials and writes
          plan_restricted.tsv (what goes up, and where) and held_restricted.tsv (what stays, and why).
          It needs numpy, pandas, pyarrow and torch.
          A string that matches a credential pattern holds its file back, unless REVIEWED lists the string's
          sha256: other groups' conversations and benchmark tool outputs contain pasted or invented keys.
matches   lists every distinct matched string of the files in LIST as its sha256, the pattern, its length and
          the masked text before it (matches.tsv), never the string. A person reads that table and adds to
          REVIEWED the rows that are text of another group's dataset. A secret of this machine is never passed.
upload    sends what the Hub lacks, in commits of a few hundred files. It never replaces an activation file. In the
          results dataset a changed result file replaces its older version, as in upload_hf_data.py, and the
          dataset's history keeps the older one. Rerun to resume.
manifest  hashes the local files again and lists the Hub at its current commit. It writes manifest_restricted.tsv
          for free_local_space.py --tier B, with a row only where the two hashes are equal.

Nothing is deleted, here or on the Hub.
"""

from __future__ import annotations

import argparse
import csv
import functools
import gzip
import hashlib
import os
import re
import subprocess
import sys
import time
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import upload_hf_data as hub

csv.field_size_limit(10**9)
CLASSES = (
    "other groups' text: WildChat files",
    "other groups' set by name (rows, prompts, agent activations)",
    "other groups' text: activations stored with WildChat conversations",
    "other groups' text: prep.pkl",
    "other groups' text found in the content",
)
TOP = 'restricted'
ARRAYS = ('.npy', '.npz', '.pt', '.safetensors')
README = """# Restricted files

This folder holds text of datasets that other groups published, such as Models Under Pressure, WildChat and
several agent benchmarks. It also holds activations and prepared files that contain this text.

This folder is private. Its files must not be redistributed, and this dataset must not be made public while
the folder is in it. The licences of the original datasets apply to their text.

Each file sits at its path in the project's repository.
"""
# The credential patterns of the content check that clears files for upload_hf_data.py (its --cleared table).
CREDENTIAL = re.compile(
    rb'hf_[A-Za-z0-9]{30,}|sk-(?:ant-|proj-|or-)?[A-Za-z0-9_-]{24,}|AKIA[0-9A-Z]{16}|gh[pousr]_[A-Za-z0-9]{30,}'
    rb'|github_pat_[A-Za-z0-9_]{30,}|rpa_[A-Z0-9]{30,}|AIza[0-9A-Za-z_-]{33,}|xox[baprs]-[A-Za-z0-9-]{20,}'
    rb'|-----BEGIN [A-Z ]*PRIVATE KEY|infura\.io/v3/[0-9a-fA-F]{32}'
    rb'|(?i:(?:api_?key|token|secret|password)["\']?\s*[=:]\s*["\']?'
    rb'(?=[A-Za-z0-9_-]*[0-9])(?=[A-Za-z0-9_-]*[A-Za-z])[A-Za-z0-9_-]{32,})'
)
# The same patterns one by one. Each starts with fixed letters, which makes the search many times faster on large files.
# The last group reads lower-cased bytes, since those patterns ignore case.
VALUE = rb'["\']?\s*[=:]\s*["\']?(?=[a-z0-9_-]*[0-9])(?=[a-z0-9_-]*[a-z])[a-z0-9_-]{32,}'
EXACT = [re.compile(p) for p in (
    rb'hf_[A-Za-z0-9]{30,}', rb'sk-(?:ant-|proj-|or-)?[A-Za-z0-9_-]{24,}', rb'AKIA[0-9A-Z]{16}',
    *(b'gh' + c + rb'_[A-Za-z0-9]{30,}' for c in (b'p', b'o', b'u', b's', b'r')),
    rb'github_pat_[A-Za-z0-9_]{30,}', rb'rpa_[A-Z0-9]{30,}', rb'AIza[0-9A-Za-z_-]{33,}',
    rb'xox[baprs]-[A-Za-z0-9-]{20,}', rb'-----BEGIN [A-Z ]*PRIVATE KEY', rb'infura\.io/v3/[0-9a-fA-F]{32}',
)]  # fmt: skip
NAMED = [re.compile(w + VALUE) for w in (b'api_key', b'apikey', b'token', b'secret', b'password')]
# sha256 of each matched string that a person read in its context and found to be text of another group's dataset.
REVIEWED_TABLE = Path(__file__).with_name('upload_restricted_reviewed.tsv')
REVIEWED: frozenset[str] = frozenset()
SEEN: dict[str, tuple[str, int, str]] | None = None  # filled by the matches step
KINDS = ('hf_', 'sk-', 'AKIA', 'gh', 'github_pat_', 'rpa_', 'AIza', 'xox', '-----BEGIN', 'infura.io')
# Never uploaded, whatever the audit says. prep.pkl is the one name of hub.BANNED_NAMES that this class allows.
NEVER_NAME = re.compile(
    r'(^|/)\.env[^/]*(/|$)|(^|/)(llm_cache|logs|[^/]*_logs|human_ratings|\.ssh)(/|$)|\.log$|\.tmp$', re.I
)
NEVER_FILE = re.compile(r'^cache\.db$|^repo\.bundle$', re.I)
BOX = re.compile(r'^out/boxes/[^/]+/files/workspace/stakes/(out/.+)$')
STAGE = re.compile(r'^/.*/scratchpad/(hf_stage/.+)$')
PLAN = ['dev', 'inode', 'bytes', 'alloc_bytes', 'mtime_ns', 'sha256', 'reason', 'repo', 'hub_path', 'paths']
MANIFEST = 'dev inode bytes alloc_bytes sha256 hf_repo hf_path hf_lfs_sha256 hf_git_blob reason paths'.split()


def local(path: str) -> Path:
    return Path(path) if path.startswith('/') else hub.MAIN / path


def read(path: Path) -> list[dict[str, str]]:
    with open(path, newline='') as f:
        return list(csv.DictReader(f, delimiter='\t'))


def write(path: Path, head: list[str], rows: list[dict]) -> None:
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, head, delimiter='\t', lineterminator='\n', extrasaction='ignore')
        w.writeheader()
        w.writerows(rows)
    print(f'{path}: {len(rows)} rows')


def banned(paths: list[str], tracked: set[str]) -> str:
    """Why a file must stay on this machine, judged from its names, or an empty string."""
    for p in paths:
        name = p.rsplit('/', 1)[-1]
        if NEVER_NAME.search(p) or NEVER_FILE.search(name) or any(b in '/' + p for b in hub.BANNED_PARTS):
            return 'never uploaded: credential file, log, cache of LLM calls, ratings by people or partial write'
        if name != 'prep.pkl' and hub.BANNED_NAMES.search(name):
            return 'never uploaded: record or credential file by its name'
        if p in tracked:
            return 'source file tracked in git'
    if all('/.cache/' in '/' + p or '/.git/' in '/' + p for p in paths):
        return 'bookkeeping of a download: the Hub client refuses paths under .cache/ and .git/'
    return ''


def kind(match: bytes) -> str:
    """The name of the pattern that matched. The matched text itself is never written anywhere."""
    text = match.decode('ascii', 'replace')
    return next((k for k in KINDS if text.startswith(k)), 'key, token, secret or password with a value')


@functools.cache
def own_secrets() -> list[bytes]:
    names = re.compile(r'KEY|TOKEN|SECRET|PASSWORD', re.I)
    return [v.encode() for k, v in os.environ.items() if names.search(k) and len(v) >= 16 and '/' not in v]


def search(data: bytes, found: Counter) -> None:
    lower = data.lower()
    for pattern, text in [(p, data) for p in EXACT] + [(p, lower) for p in NAMED]:
        for m in pattern.finditer(text):
            digest = hashlib.sha256(m[0]).hexdigest()
            if SEEN is not None and digest not in SEEN:
                # masked over a longer stretch than is shown, so that no cut-off piece of a neighbouring match is shown
                before = CREDENTIAL.sub(b'<masked>', data[max(0, m.start() - 600) : m.start()])
                shown = re.sub(r'[^ -~]+', ' ', before.decode('utf8', 'ignore'))[-100:]
                SEEN[digest] = (kind(m[0]), len(m[0]), shown)
            if digest not in REVIEWED:
                found[kind(m[0])] += 1
    for secret in own_secrets():
        if secret in data:
            found['a secret of this machine'] += 1


def texts(o, seen: set[int] | None = None):
    """Every string inside a loaded object."""
    import numpy as np

    seen = set() if seen is None else seen
    if isinstance(o, str):
        yield o
    elif isinstance(o, (bytes, bytearray)):
        yield bytes(o).decode('utf8', 'ignore')
    elif isinstance(o, (int, float, bool, type(None), np.generic)) or type(o).__name__ == 'Tensor' or id(o) in seen:
        return
    else:
        seen.add(id(o))
        if isinstance(o, dict):
            for k, v in o.items():
                yield from texts(k, seen)
                yield from texts(v, seen)
        elif isinstance(o, (list, tuple, set, frozenset)):
            for v in o:
                yield from texts(v, seen)
        elif isinstance(o, np.ndarray):
            if o.dtype.kind in 'OUS':
                yield from texts(o.ravel().tolist(), seen)
        elif type(o).__name__ == 'DataFrame':
            yield from texts([str(c) for c in o.columns], seen)
            for c in o.columns:
                if o[c].dtype.kind not in 'fiub':
                    yield from texts(o[c].tolist(), seen)
        elif type(o).__name__ in ('Series', 'Index', 'MultiIndex'):
            yield from texts(o.tolist(), seen)
        elif hasattr(o, '__dict__'):
            yield from texts(vars(o), seen)


def search_texts(strings, found: Counter) -> None:
    """Search strings together, with a zero byte between two of them so that no match spans both."""
    search(b'\0'.join(s.encode('utf8', 'ignore') for s in strings), found)


def parquet(path: Path, found: Counter) -> None:
    """Search the decoded column buffers; where they match, confirm on the single values."""
    import pyarrow.parquet as pq

    f = pq.ParquetFile(path)
    search(str(f.schema_arrow.metadata or '').encode(), found)
    for i in range(f.num_row_groups):
        group = f.read_row_group(i)
        rough: Counter = Counter()
        done = set()  # chunks can share one buffer
        for column in group.columns:
            for chunk in column.chunks:
                for buffer in chunk.buffers():
                    if buffer is not None and (buffer.address, buffer.size) not in done:
                        done.add((buffer.address, buffer.size))
                        search(buffer.to_pybytes(), rough)
        if rough:
            for column in group.columns:
                search_texts(texts(column.to_pylist()), found)


def scan_file(path: str) -> tuple[str, int, str, str, str]:
    """(path, size, sha256, verdict, detail). The verdict is clear, credential or unreadable."""
    p = Path(path)
    found: Counter = Counter()
    try:
        raw = p.read_bytes()
        size, sha = len(raw), hashlib.sha256(raw).hexdigest()
        search(raw, found)
        del raw
        suffix = p.suffix.lower()
        if suffix == '.gz':
            with gzip.open(p) as f:
                search(f.read(), found)
        elif suffix == '.parquet':
            parquet(p, found)
        elif suffix == '.pt':
            import torch

            search_texts(texts(torch.load(p, map_location='cpu', weights_only=False)), found)
        elif suffix == '.pkl':
            import pickle

            if str(hub.MAIN) not in sys.path:  # prep.pkl holds objects of this project's package
                sys.path.append(str(hub.MAIN))
            with open(p, 'rb') as f:
                search_texts(texts(pickle.load(f)), found)
        elif suffix in ('.npy', '.npz'):
            import numpy as np

            a = np.load(p, allow_pickle=True)
            search_texts(texts({k: a[k] for k in a.files} if suffix == '.npz' else a), found)
        elif suffix == '.pdf':
            search(subprocess.run(['pdftotext', '-q', str(p), '-'], capture_output=True, check=True).stdout, found)
    except Exception as e:
        return path, -1, '', 'unreadable', type(e).__name__
    detail = ', '.join(f'{k} ({n})' for k, n in sorted(found.items()))
    return path, size, sha, 'credential' if found else 'clear', detail


def natural(paths: list[str]) -> tuple[str, str]:
    """(path under restricted/, full path to use when another content holds the first)."""
    inside = [p for p in paths if not p.startswith('/')]
    plain = [p for p in inside if not p.startswith(('out/boxes/', 'out/hf_stage'))]
    first = (plain or inside or paths)[0]
    if m := STAGE.match(first):
        return 'scratchpad/' + m[1], 'scratchpad/' + m[1]
    m = BOX.match(first)
    return (m[1] if m else first), first


def assign(rows: list[dict]) -> None:
    """Give every row its dataset and path. A box file takes the short path unless another content has it."""
    taken: dict[str, str] = {}
    for r in sorted(rows, key=lambda r: (natural(r['_paths'])[0] != natural(r['_paths'])[1], r['_paths'][0])):
        short, full = natural(r['_paths'])
        here = hub.MAIN / short
        if short != full and here.is_file() and short not in taken:
            taken[short] = hub.digests(here)[1]
        rel = short if taken.get(short, r['sha256']) == r['sha256'] else full
        if taken.setdefault(rel, r['sha256']) != r['sha256']:
            sys.exit(f'refusing: two contents want {rel}')
        r['hub_path'] = f'{TOP}/{rel}'
        r['repo'] = hub.ACT_REPO if rel.endswith(ARRAYS) else hub.SMALL_REPO


def audit_rows(audit: Path) -> list[dict[str, str]]:
    rows = [r for r in read(audit) if r['reason'] in CLASSES]
    if missing := set(CLASSES) - {r['reason'] for r in rows}:
        sys.exit(f'refusing: classes absent from {audit}: {missing}')
    return rows


def listed_rows(listing: Path, checked: Path | None = None) -> list[dict[str, str]]:
    """Rows for files named one by one. Each must be a file that upload_hf_data.py holds back by its name, or one
    whose content a text check found to hold other groups' text (a table with path, sha256 and verdict `external`)."""
    external = {}
    if checked:
        with open(checked, newline='') as f:
            external = {r['sha256'] for r in csv.DictReader(f, delimiter='\t') if r['verdict'] == 'external'}
    rows = []
    for rel in dict.fromkeys(line.strip() for line in listing.read_text().splitlines() if line.strip()):
        rel = rel.removeprefix(str(hub.MAIN) + '/')
        f = hub.MAIN / rel
        if rel.startswith('/') or '..' in rel.split('/') or f.is_symlink() or not f.is_file():
            sys.exit(f'refusing: not a file of this repository: {rel}')
        if f.suffix in hub.EXTERNAL_SUFFIXES and hub.EXTERNAL_TEXT.search(hub.OWN_NAMES.sub('own', rel)):
            reason = CLASSES[1]
        elif hub.digests(f)[1] in external:
            reason = CLASSES[4]
        else:
            sys.exit(f'refusing: neither held back by its name nor external by the text check: {rel}')
        s = os.lstat(f)
        rows.append(
            {
                'dev': str(s.st_dev), 'inode': str(s.st_ino), 'bytes': str(s.st_size),
                'alloc_bytes': str(s.st_blocks * 512), 'reason': reason, 'paths': rel,
            }
        )  # fmt: skip
    if not rows:
        sys.exit(f'refusing: no file named in {listing}')
    return rows


def reviewed(table: Path) -> frozenset[str]:
    if not table.is_file():
        return frozenset()
    with open(table, newline='') as f:
        return frozenset(r['match_sha256'] for r in csv.DictReader(f, delimiter='\t'))


def use_reviewed(digests: frozenset[str]) -> None:
    global REVIEWED
    REVIEWED = digests


def matches(listing: Path, out: Path) -> int:
    """matches.tsv: one row per distinct matched string of the listed files, without the string."""
    global SEEN
    SEEN = {}
    files: Counter = Counter()
    for line in dict.fromkeys(x.strip() for x in listing.read_text().splitlines() if x.strip()):
        before = set(SEEN)
        if scan_file(str(local(line)))[3] == 'unreadable':
            sys.exit(f'refusing: unreadable: {line}')
        files.update(set(SEEN) - before)
    rows = [dict(match_sha256=d, kind=k, length=n, first_seen_in=files[d], before=b) for d, (k, n, b) in SEEN.items()]
    write(out / 'matches.tsv', ['match_sha256', 'kind', 'length', 'first_seen_in', 'before'], rows)
    return 0


def scan(rows: list[dict[str, str]], out: Path, jobs: int) -> int:
    tracked = set(
        subprocess.run(
            ['git', '-C', str(hub.MAIN), 'ls-files', '-z'], capture_output=True, text=True, check=True
        ).stdout.split('\0')
    )
    held, keep, gone = [], [], 0
    for r in rows:
        r['_paths'] = r['paths'].split('|')
        present = [p for p in r['_paths'] if os.path.lexists(local(p))]
        if not present:
            gone += 1
            continue
        stats = [os.lstat(local(p)) for p in present]
        r['_paths'], r['paths'] = present, '|'.join(present)
        why = banned(present, tracked)
        if not why and any(
            (str(s.st_dev), str(s.st_ino), str(s.st_size)) != (r['dev'], r['inode'], r['bytes']) for s in stats
        ):
            why = 'changed since the audit'
        if not why and time.time() - stats[0].st_mtime < hub.MIN_AGE_S:
            why = 'modified in the last 30 minutes'
        r['why'], r['mtime_ns'] = why, stats[0].st_mtime_ns
        (held if why else keep).append(r)
    print(f'{len(rows)} rows of the classes, {gone} no longer on disk, {len(held)} held by name or state', flush=True)
    human = {hub.digests(p)[1] for p in (hub.MAIN / 'out/human_ratings').rglob('*') if p.is_file() and p.stat().st_size}
    first: dict[str, str] = {}  # one file of each content is read
    same = hub.hash_plan({r['inode']: local(r['_paths'][0]) for r in keep})
    for r in keep:
        first.setdefault(same[local(r['_paths'][0])][1], str(local(r['_paths'][0])))
    scanned = {}
    jobs_ = sorted(first.values(), key=lambda p: -os.path.getsize(p))
    print(f'{len(keep)} files hashed, {len(jobs_)} different contents to read', flush=True)
    print(f'{len(REVIEWED)} reviewed strings pass the credential check', flush=True)
    with Pool(jobs, maxtasksperchild=50, initializer=use_reviewed, initargs=(REVIEWED,)) as pool:
        for i, result in enumerate(pool.imap_unordered(scan_file, jobs_), 1):
            scanned[result[0]] = result
            if i % 500 == 0:
                print(f'scanned {i} of {len(jobs_)}', flush=True)
    plan = []
    for r in keep:
        size, r['sha256'], _ = same[local(r['_paths'][0])]
        _, _, sha, verdict, detail = scanned[first[r['sha256']]]
        if verdict != 'clear':
            r['why'] = f'{verdict}: {detail}'
        elif size != int(r['bytes']) or sha != r['sha256']:
            r['why'] = 'changed while it was read'
        elif r['sha256'] in human:
            r['why'] = 'never uploaded: same content as a file of ratings by people'
        (held if r['why'] else plan).append(r)
    assign(plan)
    write(out / 'held_restricted.tsv', ['bytes', 'reason', 'why', 'paths'], held)
    write(out / 'plan_restricted.tsv', PLAN, plan)
    for (reason, why), n in sorted(Counter((r['reason'], r['why'].split(':')[0]) for r in held).items()):
        print(f'  held {n}: {reason}: {why}')
    return 0 if plan else 1


def planned(out: Path) -> tuple[list[dict], dict[str, dict[str, dict]]]:
    rows = read(out / 'plan_restricted.tsv')
    if not rows:
        sys.exit('refusing: the plan is empty')
    by_repo: dict[str, dict[str, dict]] = {hub.SMALL_REPO: {}, hub.ACT_REPO: {}}
    for r in rows:
        r['_paths'] = r['paths'].split('|')
        if (
            not r['hub_path'].startswith(TOP + '/')
            or by_repo[r['repo']].setdefault(r['hub_path'], r)['sha256'] != r['sha256']
        ):
            sys.exit(f'refusing: bad place in the plan: {r["hub_path"]}')
    return rows, by_repo


def upload(out: Path) -> int:
    from huggingface_hub import CommitOperationAdd, HfApi

    hub.BATCH_FILES = 400
    rows, by_repo = planned(out)
    for r in rows:
        s = os.lstat(local(r['_paths'][0]))
        if (str(s.st_ino), str(s.st_size), str(s.st_mtime_ns)) != (r['inode'], r['bytes'], r['mtime_ns']):
            sys.exit(f'refusing: changed since the scan: {r["_paths"][0]}')
    remotes = {repo: hub.remote_files(repo) for repo in by_repo}  # exits unless both datasets are private
    ok = True
    for repo, places in by_repo.items():
        digests = hub.hash_plan({k: local(r['_paths'][0]) for k, r in places.items()})
        if bad := [k for k, r in places.items() if digests[local(r['_paths'][0])][1] != r['sha256']]:
            sys.exit(f'refusing: content changed since the scan: {bad[:5]}')
        files = {k: local(r['_paths'][0]) for k, r in places.items()}
        new = {k: f for k, f in files.items() if not hub.same(digests[f], remotes[repo].get(k))}
        if repo == hub.ACT_REPO:
            hub.refuse_replacements(new, remotes[repo])
        elif changed := sorted(k for k in new if k in remotes[repo]):
            print(f'{repo}: {len(changed)} changed files replace their older version: {changed[:10]}', flush=True)
        print(
            f'{repo}: {len(files)} files planned, {len(new)} to send, {sum(f.stat().st_size for f in new.values())} bytes',
            flush=True,
        )
        if f'{TOP}/README.md' not in remotes[repo]:
            operation = CommitOperationAdd(path_in_repo=f'{TOP}/README.md', path_or_fileobj=README.encode())
            HfApi().create_commit(repo, [operation], repo_type='dataset', commit_message='Say what restricted/ holds')
        if new and not hub.upload(repo, new, None, "Upload files with other groups' text (private)"):
            ok = False
            continue
        ok &= hub.verify(repo, files, digests)
    return 0 if ok else 1


def manifest(out: Path) -> int:
    from huggingface_hub import HfApi

    rows, by_repo = planned(out)
    api = HfApi()
    listing = {}
    for repo in by_repo:
        info = api.dataset_info(repo)
        if not info.private:
            sys.exit(f'refusing: {repo} is not private')
        tree = api.list_repo_tree(repo, f'{TOP}', repo_type='dataset', recursive=True, revision=info.sha)
        listing[repo] = {e.path: e for e in tree if e.__class__.__name__ == 'RepoFile'}
        print(f'{repo}@{info.sha}: private, {len(listing[repo])} files under {TOP}/')
    digests = hub.hash_plan({r['inode']: local(r['_paths'][0]) for r in rows})
    proved, failed = [], []
    count: dict[tuple[str, str], list[int]] = defaultdict(lambda: [0, 0])
    for r in rows:
        size, sha, _ = d = digests[local(r['_paths'][0])]
        e = listing[r['repo']].get(r['hub_path'])
        remote = (e.size, e.lfs.sha256 if e.lfs else e.blob_id) if e else None
        if sha != r['sha256'] or not hub.same(d, remote):
            failed.append(r['hub_path'])
            continue
        r |= {'hf_repo': r['repo'], 'hf_path': r['hub_path']}
        r |= {'hf_lfs_sha256': e.lfs.sha256 if e.lfs else '', 'hf_git_blob': '' if e.lfs else e.blob_id}
        proved.append(r)
        count[r['repo'], r['reason']][0] += 1
        count[r['repo'], r['reason']][1] += size
    write(out / 'manifest_restricted.tsv', MANIFEST, proved)
    for (repo, reason), (n, b) in sorted(count.items()):
        print(f'  {repo}  {reason}: {n} files, {b / 2**30:.3f} GiB')
    print(f'not proved: {len(failed)} {failed[:10]}')
    return 1 if failed or not proved else 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('step', choices=['scan', 'matches', 'upload', 'manifest'])
    ap.add_argument('--out', type=Path, required=True, help='folder of the plan, the held list and the manifest')
    ap.add_argument('--audit', type=Path, help='only_copies.tsv of the audit (for scan)')
    ap.add_argument('--files', type=Path, help='for scan, in place of --audit: a list of paths, one per line')
    ap.add_argument('--text-check', type=Path, help='with --files: table (path, sha256, verdict) of a text check')
    ap.add_argument('--reviewed', type=Path, default=REVIEWED_TABLE, help='for scan: table of reviewed strings')
    ap.add_argument('--jobs', type=int, default=6)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.step == 'matches':
        if not args.files:
            ap.error('matches needs --files')
        return matches(args.files, args.out)
    if args.step == 'scan':
        use_reviewed(reviewed(args.reviewed))
        if bool(args.audit) == bool(args.files):
            ap.error('scan needs --audit or --files, and only one of them')
        return scan(audit_rows(args.audit) if args.audit else listed_rows(args.files, args.text_check), args.out, args.jobs)
    return upload(args.out) if args.step == 'upload' else manifest(args.out)


if __name__ == '__main__':
    sys.exit(main())
