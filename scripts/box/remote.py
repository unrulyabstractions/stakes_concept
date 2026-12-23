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


SEND_CHUNK = 1 << 20  # bytes per ssh call when one stream is cut: some hosts reset an upload of tens of MB


def send(entry: dict, local: Path, remote: str) -> None:
    """Copy one local file to the box through ssh's stdin; CalledProcessError when it fails. The file takes its
    name only when the box holds every byte: a cut stream ends `cat` with exit 0, and would leave a short file.
    When the one stream fails, the file goes in parts of SEND_CHUNK bytes, each written at its own offset."""
    size = os.path.getsize(local)
    folder, name, part = (shlex.quote(str(x)) for x in (Path(remote).parent, remote, f'{remote}.new'))
    finish = f'test "$(stat -c %s {part})" = {size} && mv {part} {name}'
    command = ['ssh', *ssh_options(entry), f'root@{entry["host"]}']
    try:
        with open(local, 'rb') as fh:
            subprocess.run(
                [*command, f'mkdir -p {folder} && cat > {part} && {finish}'],
                stdin=fh,
                check=True,
                capture_output=True,
                timeout=1800,
            )
        return
    except subprocess.CalledProcessError:
        pass
    subprocess.run([*command, f'mkdir -p {folder} && : > {part}'], check=True, capture_output=True, timeout=120)
    with open(local, 'rb') as fh:
        for index in range(-(-size // SEND_CHUNK)):
            chunk = fh.read(SEND_CHUNK)
            write = f'dd of={part} bs={SEND_CHUNK} seek={index} conv=notrunc iflag=fullblock status=none'
            for attempt in range(4):
                done = subprocess.run([*command, write], input=chunk, capture_output=True, timeout=300)
                if done.returncode == 0:
                    break
            else:
                raise subprocess.CalledProcessError(done.returncode, done.args, done.stdout, done.stderr)
    subprocess.run([*command, finish], check=True, capture_output=True, timeout=120)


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
