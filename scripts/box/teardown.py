"""Capture every file of a box, prove the capture by bytes, then destroy the box.

    python -m scripts.box.teardown <provider> <id>              # what .claude/box_teardown.sh runs
    python -m scripts.box.teardown <provider> <id> --capture    # capture and proof only; the box stays
    python -m scripts.box.teardown <provider> <id> --dry-run    # steps 1-3 and the sizing sweep; changes nothing

Exits 0 only after every step passed, in this order; any failed step leaves the box alone and exits 1.
  1. The registry lists the id as live, and no other teardown of it runs.
  2. The box names the id in /root/box_id, and our job does not run. A job that has done no work for HUNG_S (the
     guard's idle threshold) is stopped first, so nothing writes during the capture.
  3. The account's complete listing shows the id under the registry's label.
  4. Capture into out/boxes/<provider>-<id>/files/<remote path>. A sweep lists every file under /workspace and /root
     with its size. Only reproducible files are exempt (EXEMPT_DIRS, EXEMPT_FILES, EXEMPT_NAMES): the weights, the
     venv, the package caches, the repository's git objects and the bundle they came from. A sweep with no file to
     capture, or more bytes than the entry's max_capture_gb or this Mac's free disk, refuses. rsync pulls the rest;
     a second sweep then writes proof_<utc>.tsv with every file's remote and local size, and one file without a
     same-size local copy refuses the destroy.
  5. A last probe: still this id, still no job running.
  6. The destroy, then GONE only from two complete listings in a row without the id.
  7. The registry entry is marked destroyed; destroyed.json and an entry in VERIFICATION_LOG.md record it.
The capture stays in out/, which git ignores: activation caches are far too large for git.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

from . import providers, registry, remote

HUNG_S = 1800
COPY_WAIT_S = 45 * 60  # under the guard's 75 minutes for one teardown
EXEMPT_DIRS = (
    '/workspace/hf/',
    '/workspace/venv/',
    '/workspace/vllm/',
    '/workspace/.cache/uv/',
    '/workspace/.cache/pip/',
    '/root/.cache/',
)
# vast.ai's ssh login appends the port to /root/ports.log on some hosts, so the sweep itself grows it and no size proof can hold.
EXEMPT_FILES = ('/workspace/stage/repo.bundle', '/root/ports.log')
EXEMPT_NAMES = ('.git', '__pycache__')
FREE_MARGIN_BYTES = 20 * 2**30


class Refused(Exception):
    """A step failed: the box stays."""


def exempt(path: str) -> bool:
    """Whether a remote file is reproducible elsewhere, so the capture may leave it."""
    return path.startswith(EXEMPT_DIRS) or path in EXEMPT_FILES or any(part in EXEMPT_NAMES for part in path.split('/'))


def rsync_excludes(root: str) -> list[str]:
    """rsync's --exclude options for one remote root: the same files exempt() exempts."""
    anchored = [f'--exclude=/{p[len(root) + 1 :]}' for p in EXEMPT_DIRS + EXEMPT_FILES if p.startswith(root + '/')]
    return anchored + [f'--exclude={name}' for name in EXEMPT_NAMES]


def copies_into(folder: Path, listing: str) -> list[int]:
    """The pids in a `ps -axo pid=,args=` listing of every rsync that writes into `folder` or below it."""
    pids = []
    for line in listing.splitlines():
        pid, _, args = line.strip().partition(' ')
        words = args.split()
        if words and Path(words[0]).name == 'rsync' and words[-1].startswith(f'{folder}/'):
            pids.append(int(pid))
    return pids


class Teardown:
    def __init__(self, provider: str, box_id: str, mode: str = 'destroy'):
        self.provider, self.id, self.mode = provider, str(box_id), mode
        self.box_dir = registry.boxes_dir() / f'{provider}-{self.id}'
        self.files = self.box_dir / 'files'
        self.stamp = time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())
        self.log_path = self.box_dir / f'teardown_{self.stamp}.log'
        self.entry: dict = {}

    def say(self, text: str) -> None:
        line = f'{registry.now_utc()} [teardown {self.provider} {self.id}] {text}'
        print(line, flush=True)
        if self.entry:  # never a folder for a box that is not ours
            self.box_dir.mkdir(parents=True, exist_ok=True)
            with open(self.log_path, 'a') as fh:
                fh.write(line + '\n')

    def run(self) -> None:
        try:
            self.entry = registry.live(self.provider, self.id) or {}
        except registry.RegistryError as exc:
            raise Refused(str(exc)) from None
        if not self.entry:
            raise Refused(f'the registry does not list {self.provider} {self.id} as live: not ours')
        if not self.entry.get('host'):
            raise Refused('the registry records no ssh endpoint for the box: it cannot be captured')
        lock = registry.boxes_dir() / f'.teardown_{self.provider}_{self.id}.lock'
        try:
            os.mkdir(lock)
        except FileExistsError:
            raise Refused(f'another teardown of this box runs ({lock} exists; remove it if none does)') from None
        try:
            self._steps()
        finally:
            os.rmdir(lock)

    def _steps(self) -> None:
        e = self.entry
        self.say(f'registry: {e["label"]} at {e["host"]}:{e["port"]}, model {e.get("model")}')
        self.quiet_box(stop=self.mode != 'dry-run')
        rows = providers.listing(self.provider, e.get('account'))
        if self.id not in rows:
            raise Refused('the account listing does not show the box')
        if rows[self.id]['label'] != e['label']:
            raise Refused(f'the listing labels the box {rows[self.id]["label"]!r}, the registry {e["label"]!r}')
        self.say(f'the account listing shows {self.id} as {e["label"]}')
        proof = self.capture()
        if self.mode == 'dry-run':
            self.say(
                f'dry run: would rsync {", ".join(remote.ROOTS)} with {" ".join(rsync_excludes("/workspace"))}, '
                f'prove every file by size, then destroy {self.provider} {self.id}'
            )
            return
        self.quiet_box(stop=False)
        if self.mode == 'capture':
            self.say(f'capture proven ({proof}); the box stays (--capture)')
            return
        self.say('destroy')
        providers.destroy(self.provider, self.id, e.get('account'))
        if not providers.gone(self.provider, self.id, e.get('account'), polls=12):
            self.say('still listed; destroy again')
            providers.destroy(self.provider, self.id, e.get('account'))
            if not providers.gone(self.provider, self.id, e.get('account'), polls=18):
                raise Refused('destroy sent but the box is not confirmed gone: the capture is safe; check by hand')
        self.say('gone from two complete listings in a row')
        self.record(proof)

    def quiet_box(self, stop: bool = True) -> None:
        """Refuse unless the box names this id and our job does not run (a hung job is stopped first)."""
        found = remote.probe(self.entry)
        if found.get('BOXID') != self.id:
            raise Refused(
                f'the box at {self.entry["host"]}:{self.entry["port"]} answers '
                f'{found.get("BOXID") or "nothing"} for /root/box_id'
            )
        alive, age = found.get('ALIVE', '0'), found.get('AGE', '')
        if found.get('JOB', 'none') != 'none' and alive != '0':
            if alive != '1' or not age.isdigit():
                raise Refused('cannot tell whether the job runs')
            if not stop or int(age) < HUNG_S:
                raise Refused(f'the job {found["JOB"]} still runs (last work {age}s ago)')
            self.say(f'the job {found["JOB"]} did no work for {age}s: stopping it before the capture')
            if remote.probe(self.entry, mode='stop').get('ALIVE') != '0':
                raise Refused('the job survived TERM and KILL')
        self.say(f'the box names {self.id}; no job of ours runs')

    def capture(self) -> Path | None:
        """Pull every non-exempt file and prove each one by its size; return the proof file."""
        swept = remote.sweep(self.entry)
        wanted = [(size, path) for size, path in swept if not exempt(path)]
        need = sum(size for size, _ in wanted)
        self.say(
            f'sweep: {len(swept)} files, {len(wanted)} to capture ({need} bytes), '
            f'{len(swept) - len(wanted)} exempt as reproducible: '
            f'{", ".join(EXEMPT_DIRS + EXEMPT_FILES + EXEMPT_NAMES)}'
        )
        if not wanted:
            raise Refused('the sweep found no file to capture: an empty capture is a failed check')
        cap = float(self.entry.get('max_capture_gb') or 300) * 2**30
        if need > cap:
            raise Refused(f'{need} bytes exceed the entry\'s max_capture_gb')
        self.files.mkdir(parents=True, exist_ok=True)
        if shutil.disk_usage(self.files).free < need + FREE_MARGIN_BYTES:
            raise Refused(f'this Mac lacks the free disk for {need} bytes and a 20 GiB margin')
        if self.mode == 'dry-run':
            return None
        self.wait_for_copies()
        for root in remote.ROOTS:
            if any(path.startswith(root + '/') for _, path in wanted):
                self.pull(root)
        return self.prove()

    def wait_for_copies(self) -> None:
        """Let a copy already running into this capture end, at most COPY_WAIT_S, so no file is pulled twice."""
        end = time.time() + COPY_WAIT_S
        said = False
        while time.time() < end:
            listing = subprocess.run(['ps', '-axwwo', 'pid=,args='], capture_output=True, text=True, check=True).stdout
            if not copies_into(self.files, listing):
                return
            if not said:
                self.say('another copy writes into this capture: waiting for it')
                said = True
            time.sleep(10)

    def pull(self, root: str) -> None:
        local = self.files / root.lstrip('/')
        local.mkdir(parents=True, exist_ok=True)
        for attempt in (1, 2):
            with open(self.log_path, 'a') as log:
                rc = subprocess.run(
                    [
                        'rsync',
                        '-a',
                        '--partial',
                        '--no-devices',
                        '--no-specials',
                        '--timeout=300',
                        *rsync_excludes(root),
                        '-e',
                        remote.ssh_command(self.entry),
                        f'root@{self.entry["host"]}:{root}/',
                        f'{local}/',
                    ],
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    stdin=subprocess.DEVNULL,
                ).returncode
            self.say(f'rsync {root} try {attempt} exited {rc} (the proof decides, not this code)')
            if rc == 0:
                return

    def prove(self) -> Path:
        rows, missing, taken = [], [], 0
        for size, path in remote.sweep(self.entry):
            if exempt(path):
                rows.append((size, path, 'exempt', ''))
                continue
            local = self.files / path.lstrip('/')
            have = local.stat().st_size if local.is_file() and not local.is_symlink() else None
            rows.append((size, path, 'captured' if have == size else 'MISSING', '' if have is None else have))
            if have == size:
                taken += 1
            else:
                missing.append(path)
        proven = bool(taken) and not missing
        # `place` reads any proof_*.tsv as a proven capture, so a failed sweep gets another name.
        proof = self.box_dir / f'{"proof" if proven else "unproven"}_{self.stamp}.tsv'
        with open(proof, 'w') as fh:
            fh.write('remote_bytes\tremote_path\tclass\tlocal_bytes\n')
            fh.writelines('\t'.join(map(str, r)) + '\n' for r in rows)
        self.say(
            f'proof: {len(rows)} files swept, {taken} captured, {len(rows) - taken - len(missing)} exempt, '
            f'{len(missing)} missing (per-file sizes in {proof})'
        )
        if not proven:
            raise Refused(f'{len(missing)} files lack a same-size local copy, e.g. {missing[:3]}')
        self.proof_counts = {'swept': len(rows), 'captured': taken, 'exempt': len(rows) - taken}
        return proof

    def record(self, proof: Path) -> None:
        now = registry.now_utc()
        registry.update(self.provider, self.id, destroyed=True, destroyed_utc=now)
        record = {
            'provider': self.provider,
            'id': self.id,
            'label': self.entry['label'],
            'destroyed_utc': now,
            'proof': str(proof),
            **self.proof_counts,
        }
        (self.box_dir / 'destroyed.json').write_text(json.dumps(record, indent=1) + '\n')
        log = registry.boxes_dir().parent.parent / 'VERIFICATION_LOG.md'
        if log.is_file():
            c = self.proof_counts
            with open(log, 'a') as fh:
                fh.write(
                    f'\n## {now[:10]}: box teardown {self.provider} {self.id} ({self.entry["label"]})\n\n'
                    '| Output | How verified | Result |\n|---|---|---|\n'
                    f'| Capture into `{self.files}` | scripts/box/teardown.py swept /workspace and /root: '
                    f'{c["swept"]} files, {c["captured"]} with a same-size local copy, {c["exempt"]} exempt '
                    f'as reproducible, 0 missing; per-file sizes in `{proof}` | VERIFIED (by the script) |\n'
                    f'| Destroy of {self.provider} {self.id} | destroy sent, then two complete listings without '
                    f'the id; registry marked destroyed at {now} | VERIFIED (by the script) |\n'
                )
        self.say(f'{self.entry["label"]} captured, destroyed and recorded')


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('provider', choices=registry.PROVIDERS, help='cloud provider')
    parser.add_argument('id', help='box id at the provider')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        '--capture', action='store_const', dest='mode', const='capture', help='capture and prove only; do not destroy'
    )
    mode.add_argument(
        '--dry-run',
        action='store_const',
        dest='mode',
        const='dry-run',
        help='check and size the capture; pull nothing, destroy nothing',
    )
    args = parser.parse_args(argv)
    job = Teardown(args.provider, args.id, args.mode or 'destroy')
    try:
        job.run()
    except (Refused, providers.ProviderError, RuntimeError, subprocess.SubprocessError, OSError) as exc:
        try:
            job.say(f'!! refused, the box stays: {exc}')
        except OSError:
            print(f'!! refused, the box stays: {exc}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
