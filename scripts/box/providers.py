"""RunPod and vast.ai through their command-line tools: list, find the ssh endpoint, create, destroy.

RunPod goes through `runpodctl`, which takes the user's own account from its config or RUNPOD_API_KEY. vast.ai goes
through `vastai` with the key of one account of ~/.config/vastai/accounts.json ({"<account>": "<key file>", ...,
"rent": "<account>"}): the key file is read here and handed to vastai in VAST_API_KEY, never on a command line and
never printed. A call that changes the account (create, destroy) only prints itself under dry_run.

Provider traps this module encodes:
- vast.ai: `destroy instance` without -y asks for confirmation, aborts and exits 0; listings come in pages of 25.
- vast.ai: a stopped instance still bills its disk; RunPod: a stopped pod bills its disk, and a zero balance
  terminates every pod and deletes its disk. So the kit destroys after capture and never stops to save money.
- RunPod: the ssh proxy (ssh.runpod.io) carries no rsync or scp, so every endpoint here is the pod's public IP and
  its direct TCP port for 22 (`runpodctl ssh info`), and pods are created with --ports 22/tcp.
"""

from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path

VAST_ACCOUNTS = Path.home() / '.config' / 'vastai' / 'accounts.json'
VAST_ACCOUNT = 'spar'
VAST_PAGES = 100
TIMEOUT_S = 120


class ProviderError(Exception):
    """A provider call failed or answered something this module cannot read. Never means 'gone'."""


def vast_env(account: str) -> dict:
    """The environment for vastai with the account's key in VAST_API_KEY."""
    try:
        accounts = json.loads(VAST_ACCOUNTS.read_text())
        key = Path(os.path.expanduser(accounts[account])).read_text().strip()
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise ProviderError(
            f'no key file for the vast.ai account {account!r} in {VAST_ACCOUNTS} ({type(exc).__name__})'
        ) from None
    if not key:
        raise ProviderError(f'the key file of the vast.ai account {account!r} is empty')
    return {**os.environ, 'VAST_API_KEY': key}


def cli(provider: str, args: list[str], account: str | None = None) -> str:
    """Run runpodctl or vastai and return stdout; ProviderError on a non-zero exit or a timeout."""
    tool = 'runpodctl' if provider == 'runpod' else 'vastai'
    env = vast_env(account or VAST_ACCOUNT) if provider == 'vast' else None
    try:
        out = subprocess.run(
            [tool, *args], capture_output=True, text=True, timeout=TIMEOUT_S, env=env, stdin=subprocess.DEVNULL
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise ProviderError(f'{tool} {" ".join(args[:3])}: {type(exc).__name__}') from None
    if out.returncode != 0:
        raise ProviderError(f'{tool} {" ".join(args[:3])} exited {out.returncode}: {out.stderr.strip()[-300:]}')
    if args[:1] == ['create'] and not out.stdout.strip():  # vastai exits 0 with its refusal on stderr
        raise ProviderError(f'{tool} create printed nothing: {out.stderr.strip()[-300:]}')
    return out.stdout


def _json(text: str, what: str):
    try:
        return json.loads(text)
    except ValueError:
        raise ProviderError(f'{what} is not JSON: {text.strip()[:200]!r}') from None


def listing(provider: str, account: str | None = None) -> dict[str, dict]:
    """Every instance of the account by id, from a complete listing; ProviderError when it is not complete."""
    if provider == 'runpod':
        pods = _json(cli('runpod', ['pod', 'list', '--all', '-o', 'json']), 'runpodctl pod list')
        if not isinstance(pods, list) or not all(isinstance(p, dict) and p.get('id') for p in pods):
            raise ProviderError('runpodctl pod list is not a list of pods')
        return {str(p['id']): {'label': p.get('name') or '', **p} for p in pods}
    rows, token, total = [], None, None
    for _ in range(VAST_PAGES):
        page = _json(
            cli('vast', ['show', 'instances-v1', '--raw'] + (['--next-token', token] if token else []), account),
            'vastai show instances-v1',
        )
        if not isinstance(page, dict) or page.get('success') is False or not isinstance(page.get('instances'), list):
            raise ProviderError('a vastai listing page is not an instances-v1 payload')
        rows += page['instances']
        if total is None and isinstance(page.get('total_instances'), int):
            total = page['total_instances']
        token = page.get('next_token')
        if not token:
            break
    else:
        raise ProviderError(f'the vastai listing did not end after {VAST_PAGES} pages')
    if total is not None and len(rows) < total:
        raise ProviderError(f'the vastai listing gave {len(rows)} of {total} instances')
    if not all(isinstance(r, dict) and r.get('id') for r in rows):
        raise ProviderError('a row of the vastai listing has no id')
    return {str(r['id']): {**r, 'label': r.get('label') or ''} for r in rows}


def endpoint(provider: str, box_id: str, account: str | None = None) -> tuple[str, int] | None:
    """(public IP, direct TCP port of 22), or None while the box cannot take ssh yet."""
    if provider == 'runpod':
        info = _json(cli('runpod', ['ssh', 'info', box_id]), 'runpodctl ssh info')
        if not isinstance(info, dict) or info.get('error') or not info.get('ip') or not info.get('port'):
            return None
        return str(info['ip']), int(info['port'])
    box = _json(cli('vast', ['show', 'instance', box_id, '--raw'], account), 'vastai show instance')
    try:
        return str(box['public_ipaddr']).strip(), int(box['ports']['22/tcp'][0]['HostPort'])
    except (KeyError, IndexError, TypeError, ValueError):
        return None


def create_command(
    provider: str,
    label: str,
    image: str,
    disk_gb: int,
    public_key: str,
    gpu: str | None = None,
    offer: str | None = None,
    cloud: str = 'COMMUNITY',
    gpus: int = 1,
) -> list[str]:
    """The argument list that rents one box. It passes no environment variable but HF_HOME and the public key.
    `cloud` is RunPod's cloud type, COMMUNITY or SECURE. `gpus` is RunPod's GPU count: a vast.ai offer has its own."""
    if provider == 'runpod':
        env = json.dumps({'PUBLIC_KEY': public_key, 'HF_HOME': '/workspace/hf'})
        return [
            'pod',
            'create',
            '--name',
            label,
            '--image',
            image,
            '--gpu-id',
            gpu,
            '--gpu-count',
            str(gpus),
            '--cloud-type',
            cloud,
            '--container-disk-in-gb',
            '40',
            '--volume-in-gb',
            str(disk_gb),
            '--volume-mount-path',
            '/workspace',
            '--ports',
            '22/tcp',
            '--min-cuda-version',
            '12.8',
            '--env',
            env,
        ]
    onstart = (
        f"mkdir -p /root/.ssh /workspace && echo '{public_key}' >> /root/.ssh/authorized_keys && "
        'chmod 600 /root/.ssh/authorized_keys'
    )
    return [
        'create',
        'instance',
        str(offer),
        '--image',
        image,
        '--disk',
        str(disk_gb),
        '--ssh',
        '--direct',
        '--label',
        label,
        '--env',
        '-e HF_HOME=/workspace/hf',
        '--onstart-cmd',
        onstart,
        '--cancel-unavail',
        '--raw',
    ]


def vast_offer(
    disk_gb: int, min_gpu_gb: int, account: str | None = None, gpus: int = 1, offer: str | None = None, skip=()
) -> dict:
    """The cheapest verified offer of `gpus` GPUs with at least min_gpu_gb of memory each, a direct port and the disk,
    other than the ids in `skip`; or, of those offers, the one whose id is `offer`."""
    query = (
        f'num_gpus={gpus} gpu_ram>={min_gpu_gb} disk_space>={disk_gb} direct_port_count>=1 reliability>0.98 '
        'verified=true rentable=true inet_down>=500 inet_down_cost<=0.02 cuda_vers>=12.8 cpu_arch=amd64'
    )  # an arm64 host cannot run the image; a model's download costs at most $0.02 a GB
    offers = _json(cli('vast', ['search', 'offers', query, '-o', 'dph_total', '--raw'], account), 'vastai search')
    if not isinstance(offers, list) or not offers:
        raise ProviderError(f'no vast.ai offer matches {query}')
    offers = [found for found in offers if str(found['id']) not in {str(s) for s in skip}]
    if not offers:
        raise ProviderError(f'no vast.ai offer matches {query} but the gone ones {sorted(skip)}')
    if offer is not None:
        offers = [found for found in offers if str(found['id']) == str(offer)]
        if not offers:
            raise ProviderError(f'offer {offer} is gone or does not meet {query}')
    return offers[0]


def created_id(provider: str, stdout: str) -> str:
    """The new box's id from the create call's output."""
    out = _json(stdout, f'{provider} create')
    box_id = out.get('id') if provider == 'runpod' else out.get('new_contract')
    if not box_id:
        raise ProviderError(f'the create call returned no id: {stdout.strip()[:200]!r}')
    return str(box_id)


def destroy(provider: str, box_id: str, account: str | None = None) -> None:
    """Send the destroy. Whether the box is gone is decided by gone(), never by this call's exit code."""
    if provider == 'runpod':
        cli('runpod', ['pod', 'delete', box_id])
    else:
        cli('vast', ['destroy', 'instance', box_id, '-y'], account)


def gone(provider: str, box_id: str, account: str | None = None, polls: int = 30, wait_s: float = 10) -> bool:
    """True only after two complete listings in a row without the id. A failed listing never counts."""
    misses = 0
    for _ in range(polls):
        time.sleep(wait_s)
        try:
            present = box_id in listing(provider, account)
        except ProviderError:
            misses = 0
            continue
        misses = 0 if present else misses + 1
        if misses >= 2:
            return True
    return False
