"""ssh to a registered box: run a script under `bash -s`, read the probe, send a file, list every file.

ssh runs with -F /dev/null (no user config, so no SendEnv and no agent forwarding) against the box's direct TCP port,
as root with the key the registry names. Values travel to the box as %q-quoted shell assignments on stdin, never
spliced into a command line.
"""

from __future__ import annotations

import os
import shlex
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent / 'remote'
STAGE = '/workspace/stage'
HF = '/workspace/hf'
ROOTS = ('/workspace', '/root')
SSH_TIMEOUT_S = 150


def ssh_options(entry: dict) -> list[str]:
    return [
        '-F',
        '/dev/null',
        '-i',
        os.path.expanduser(entry['key']),
        '-o',
        'IdentitiesOnly=yes',
        '-o',
        'BatchMode=yes',
        '-o',
        'ConnectTimeout=20',
        '-o',
        'ServerAliveInterval=15',
        '-o',
        'ServerAliveCountMax=4',
        '-o',
        'StrictHostKeyChecking=no',
        '-o',
        'UserKnownHostsFile=/dev/null',
        '-o',
        'LogLevel=ERROR',
        '-o',
        'ForwardAgent=no',
        '-p',
        str(entry['port']),
    ]


def ssh_command(entry: dict) -> str:
    """The ssh command line for rsync's -e."""
    return ' '.join(shlex.quote(a) for a in ['ssh', *ssh_options(entry)])


def run(entry: dict, script: str, timeout: float = SSH_TIMEOUT_S, **values) -> subprocess.CompletedProcess:
    """Run `script` on the box under bash -s, after one assignment per value. Returns the finished process."""
    assignments = ''.join(f'{k}={shlex.quote(str(v))}\n' for k, v in values.items())
    return subprocess.run(
        ['ssh', *ssh_options(entry), f'root@{entry["host"]}', 'bash -s'],
        input=(assignments + script).encode(),
        capture_output=True,
        timeout=timeout,
    )


def probe(entry: dict, mode: str = 'probe') -> dict:
    """The box's answer to probe.sh as {KEY: value}; {} when ssh failed."""
    try:
        out = run(entry, (HERE / 'probe.sh').read_text(), want=entry['id'], stage=STAGE, hf=HF, mode=mode).stdout
    except subprocess.TimeoutExpired:
        return {}
    found = {}
    for line in out.decode(errors='replace').splitlines():
        words = line.split()
        if len(words) >= 3 and words[0] == 'BOXPROBE':
            found[words[1]] = words[2]
            if len(words) >= 5:
                found[words[3]] = words[4]
    return found


def send(entry: dict, local: Path, remote: str) -> None:
    """Copy one local file to the box through ssh's stdin; CalledProcessError when it fails."""
    with open(local, 'rb') as fh:
        subprocess.run(
            [
                'ssh',
                *ssh_options(entry),
                f'root@{entry["host"]}',
                f'mkdir -p {shlex.quote(str(Path(remote).parent))} && cat > {shlex.quote(remote)}.new && '
                f'mv {shlex.quote(remote)}.new {shlex.quote(remote)}',
            ],
            stdin=fh,
            check=True,
            capture_output=True,
            timeout=1800,
        )


SWEEP = r'''
set -o pipefail
printf 'SWEEP_BEGIN\0'
for r in $roots; do
  [ -d "$r" ] || continue
  find "$r" -type f -printf '%s\t%p\0' || exit 3
done
printf 'SWEEP_END\0'
'''


def sweep(entry: dict, roots=ROOTS) -> list[tuple[int, str]]:
    """Every regular file under the box's roots as (bytes, path). RuntimeError when the listing is not whole."""
    out = run(entry, SWEEP, timeout=1800, roots=' '.join(roots))
    records = out.stdout.split(b'\0')
    begin = [i for i, rec in enumerate(records) if rec.endswith(b'SWEEP_BEGIN')]  # after any login banner
    if out.returncode != 0 or not begin or b'SWEEP_END' not in records:
        raise RuntimeError(
            f'the remote file listing failed (exit {out.returncode}): {out.stderr.decode(errors="replace")[-300:]}'
        )
    body = records[begin[0] + 1 : records.index(b'SWEEP_END')]
    files = []
    for rec in body:
        size, _, path = rec.decode('utf-8', errors='surrogateescape').partition('\t')
        files.append((int(size), path))
    return files
