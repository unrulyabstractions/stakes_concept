"""The cloud run kit: one rented GPU box per target model, for the GPU stage only.

    python -m scripts.box create runpod MODEL --gpu "NVIDIA A100-SXM4-80GB" [--cloud SECURE] [--dry-run]
    python -m scripts.box create vast MODEL [--account spar] [--gpus 2] [--dry-run]
    python -m scripts.box adopt runpod POD_ID [--model MODEL] [--dry-run]    # a pod made in the web console
    python -m scripts.box setup PROVIDER ID [--model MODEL] [--no-weights] [--dry-run]  # repository, venv, weights
    python -m scripts.box run PROVIDER ID [--dry-run] -- COMMAND ...          # the GPU stage, in the clone
    python -m scripts.box status                                             # every live box, as the guard sees it
    python -m scripts.box.teardown PROVIDER ID [--capture | --dry-run]       # capture, prove, destroy
    python -m scripts.box place PROVIDER ID [--to DIR]                       # the captured out/ into this out/

create and adopt write the registry entry (scripts/box/registry.py) and /root/box_id on the box, so the guard's
adapters claim it. A command that changes an account (create) refuses unless the cloud box guard watches this
checkout for the provider and its daemon is ready to rent (`daemon-alive`); --dry-run prints what it would send and
writes nothing. The box gets no API key: create passes only PUBLIC_KEY and HF_HOME, ssh runs with -F /dev/null (no
SendEnv), and every job runs under job.sh's `env -i` allow-list. A gated model (it would need a Hugging Face token)
is refused by setup.

--gpus (create, adopt; default 1) is the box's GPU count. It is kept in the registry entry, and setup fails before the
weights download on a box that shows fewer GPUs, since the model would spill into host memory.
"""

from __future__ import annotations

import argparse
import filecmp
import os
import re
import shlex
import subprocess
import sys
import time
from pathlib import Path

from . import progress, providers, registry, remote

IMAGE = 'runpod/pytorch:1.0.3-cu1281-torch291-ubuntu2404'
KEY = '~/.ssh/id_ed25519'
DISK_GB = 400  # weights (Llama 3.3 70B: 141 GB) + every-block caches (up to 118 GB) + venv
MIN_GPU_GB = 80  # of each GPU
# GPU memory (GB, all GPUs together) below which a model cannot run: Llama 3.3 70B has 141 GB of bf16 weights,
# so one 141 GB card leaves nothing for the cache; two 80 GB cards are the smallest box it ran on.
NEEDS_GPU_GB = {'unsloth/Llama-3.3-70B-Instruct': 160}
# GB of a RunPod --gpu id that does not name it ('NVIDIA A100-SXM4-80GB' does); an id with neither is not counted
RUNPOD_GPU_GB = {'NVIDIA H200': 141, 'NVIDIA H200 NVL': 143, 'NVIDIA H100 NVL': 94, 'NVIDIA B200': 180}
SSH_WAIT_S = 20 * 60


def runpod_gpu_gb(gpu: str | None) -> int | None:
    """The memory of one GPU of a RunPod --gpu id, from the id ('...80GB') or RUNPOD_GPU_GB; None when unknown."""
    if not gpu:
        return None
    named = re.search(r'(\d+)\s*GB', gpu, re.IGNORECASE)
    return int(named.group(1)) if named else RUNPOD_GPU_GB.get(gpu)


def guard_refusal(provider: str) -> str | None:
    """Why the cloud box guard is not ready for a box of this provider here, or None."""
    guard = os.environ.get('STAKES_BOX_GUARD') or os.path.expanduser('~/.claude/hooks/cloud_boxes_guard.py')
    project = str(registry.main_checkout())
    for args in (['watches', '--provider', provider, '--project', project], ['daemon-alive', '--project', project]):
        out = subprocess.run([sys.executable, guard, *args], capture_output=True, text=True, timeout=120)
        if out.returncode != 0:
            return (out.stdout.strip() or out.stderr.strip())[-400:] or f'{guard} {args[0]} exited {out.returncode}'
    return None


def slug(model: str) -> str:
    return re.sub(r'[^a-z0-9]+', '-', model.split('/')[-1].lower()).strip('-')[:32]


def show(provider: str, args: list[str]) -> str:
    return ' '.join(shlex.quote(a) for a in ['runpodctl' if provider == 'runpod' else 'vastai', *args])


class OtherBox(SystemExit):
    """The address answers, but the box there names another id."""


def claim(entry: dict) -> None:
    """Write the id into /root/box_id, unless the box already names another id."""
    out = remote.run(
        entry,
        'got=$(cat /root/box_id 2>/dev/null); if [ -n "$got" ] && [ "$got" != "$want" ]; then '
        'echo "BOXCLAIM other $got"; exit 0; fi; echo "$want" > /root/box_id.new && '
        'mv /root/box_id.new /root/box_id && echo "BOXCLAIM ok"',
        want=entry['id'],
    )
    said = [ln for ln in out.stdout.decode(errors='replace').splitlines() if ln.startswith('BOXCLAIM')]
    if said != ['BOXCLAIM ok']:
        raise (OtherBox if said and said[0].startswith('BOXCLAIM other') else SystemExit)(
            f'refused: the box at {entry["host"]}:{entry["port"]} did not take the id: {said or out.returncode}'
        )


def wait_for_ssh(entry: dict) -> dict:
    """Poll the provider for the direct ssh endpoint, record it, and claim the box."""
    deadline = time.time() + SSH_WAIT_S
    while time.time() < deadline:
        found = providers.endpoint(entry['provider'], entry['id'], entry.get('account'))
        if found:
            entry = registry.update(entry['provider'], entry['id'], host=found[0], port=found[1])
            try:
                claim(entry)
                return entry
            except OtherBox:
                raise  # waiting does not change which box answers
            except (SystemExit, subprocess.SubprocessError):
                pass
        time.sleep(20)
    raise SystemExit(
        f'{entry["provider"]} {entry["id"]} is registered but took no ssh in {SSH_WAIT_S}s: '
        'the guard watches it; adopt-style retry with `setup`, or tear it down'
    )


def create(a) -> None:
    if '/' not in a.model:  # setup would look up a repository that does not exist while the box bills
        raise SystemExit(f'refused: {a.model!r} is not a full Hugging Face repository name (owner/name)')
    each = a.min_gpu_gb if a.provider == 'vast' else runpod_gpu_gb(a.gpu)
    if a.model in NEEDS_GPU_GB and each is None:
        raise SystemExit(
            f'refused: {a.model} needs {NEEDS_GPU_GB[a.model]} GB of GPU memory, and the memory of RunPod '
            f'GPU {a.gpu!r} is not known here (name one whose id gives its GB, e.g. NVIDIA A100-SXM4-80GB)'
        )
    if a.model in NEEDS_GPU_GB and a.gpus * each < NEEDS_GPU_GB[a.model]:
        raise SystemExit(
            f'refused: {a.model} needs {NEEDS_GPU_GB[a.model]} GB of GPU memory; {a.gpus} x {each} GB '
            'is less (give --gpus 2, and on vast.ai --min-gpu-gb 80 or more)'
        )
    why = guard_refusal(a.provider)
    if why and not a.dry_run:
        raise SystemExit(f'refused: {why}')
    label = f'stakes-{slug(a.model)}-{time.strftime("%m%d%H%M", time.gmtime())}'
    public_key = Path(os.path.expanduser(a.key + '.pub')).read_text().strip()
    if a.provider != 'vast' and not a.gpu:
        raise SystemExit('refused: RunPod needs --gpu (an id from `runpodctl gpu list`)')
    gone = set()  # vast.ai offers that a search listed but that were no longer for rent
    while True:
        offer, dph = None, None
        if a.provider == 'vast':
            found = providers.vast_offer(a.disk_gb, a.min_gpu_gb, a.account, a.gpus, a.offer, gone)
            offer, dph = str(found['id']), found.get('dph_total')
            print(f'offer {offer}: {a.gpus}x {found.get("gpu_name")} {found.get("gpu_ram")} MB, ${dph}/h')
        args = providers.create_command(
            a.provider, label, a.image, a.disk_gb, public_key, a.gpu, offer, a.cloud, a.gpus
        )
        if a.dry_run:
            refusal = f' (the guard would refuse: {why})' if why else ''
            print(f'dry run{refusal}; would run:\n  {show(a.provider, args)}')
            return
        try:
            box_id = providers.created_id(a.provider, providers.cli(a.provider, args, a.account))
            break
        except providers.ProviderError as error:  # no_such_ask: the offer went before the call; nothing rented
            if a.provider != 'vast' or a.offer or 'no_such_ask' not in str(error) or len(gone) >= 5:
                raise
            print(f'offer {offer} is no longer for rent; trying the next')
            gone.add(offer)
    entry = registry.add(
        {
            'provider': a.provider,
            'id': box_id,
            'label': label,
            'account': a.account if a.provider == 'vast' else None,
            'model': a.model,
            'host': None,
            'port': None,
            'key': a.key,
            'dph': dph,
            'gpus': a.gpus,
            'adopted': False,
        }
    )
    print(f'registered {a.provider} {box_id} ({label}); waiting for ssh')
    entry = wait_for_ssh(entry)
    print(f'{a.provider} {box_id} ready at {entry["host"]}:{entry["port"]}')


def adopt(a) -> None:
    rows = providers.listing(a.provider, a.account)
    if a.id not in rows:
        raise SystemExit(f'refused: the {a.provider} listing does not show {a.id}')
    found = providers.endpoint(a.provider, a.id, a.account)
    if not found:
        raise SystemExit(f'refused: {a.provider} {a.id} has no direct ssh port yet (RunPod: expose 22/tcp)')
    entry = {
        'provider': a.provider,
        'id': a.id,
        'label': rows[a.id]['label'],
        'account': a.account if a.provider == 'vast' else None,
        'model': a.model,
        'host': found[0],
        'port': found[1],
        'key': a.key,
        'gpus': a.gpus,
        'adopted': True,
    }
    if a.dry_run:
        print(f'dry run; would register {entry} and write /root/box_id on it')
        return
    why = guard_refusal(a.provider)
    entry = registry.add(entry)
    claim(entry)
    print(f'adopted {a.provider} {a.id} ({entry["label"]}) at {found[0]}:{found[1]}')
    if why:
        print(f'!! the guard is not ready to watch it: {why}')


def _entry(a) -> dict:
    try:
        entry = registry.live(a.provider, a.id)
    except registry.RegistryError as exc:
        raise SystemExit(f'refused: {exc}') from None
    if not entry:
        raise SystemExit(f'refused: the registry lists no live {a.provider} {a.id}: create or adopt it first')
    if not entry.get('host'):
        raise SystemExit(f'refused: {a.provider} {a.id} has no ssh endpoint yet')
    return entry


def _start(entry: dict, name: str, work: str, command: list[str], dry_run: bool) -> None:
    line = ' '.join(shlex.quote(w) for w in ['bash', f'{remote.STAGE}/job.sh', remote.STAGE, name, work, *command])
    if dry_run:
        print(f'dry run; would start on {entry["host"]}:{entry["port"]}: {line}')
        return
    found = remote.probe(entry)
    if found.get('BOXID') != entry['id']:
        raise SystemExit(f'refused: the box answers {found.get("BOXID") or "nothing"} for /root/box_id')
    if found.get('ALIVE') == '1':
        raise SystemExit(f'refused: the job {found.get("JOB")} still runs')
    if name == 'stage' and (found.get('JOB'), found.get('EXIT')) != ('setup', '0') and found.get('JOB') != 'stage':
        raise SystemExit(
            f'refused: setup has not finished with exit 0 (job {found.get("JOB")}, exit {found.get("EXIT")})'
        )
    out = remote.run(entry, f'nohup setsid {line} < /dev/null > /dev/null 2>&1 &\necho BOXSTART ok')
    if b'BOXSTART ok' not in out.stdout:
        raise SystemExit(f'refused: the job did not start (ssh exit {out.returncode})')
    print(f'started {name} on {entry["provider"]} {entry["id"]}: {" ".join(command)}')


def setup(a) -> None:
    entry = _entry(a)
    model = '' if a.no_weights else (a.model or entry.get('model') or '')
    root = registry.ROOT
    if subprocess.run(
        ['git', '-C', str(root), 'status', '--porcelain', '--untracked-files=no'],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip():
        raise SystemExit('refused: this checkout has uncommitted changes, and the box runs the commit')
    commit = subprocess.run(
        ['git', '-C', str(root), 'rev-parse', 'HEAD'], capture_output=True, text=True, check=True
    ).stdout.strip()
    if model:
        from huggingface_hub import model_info

        if model_info(model).gated:
            raise SystemExit(f'refused: {model} is gated on Hugging Face; the box gets no token')
    command = ['bash', f'{remote.STAGE}/setup.sh', commit, model]
    if entry.get('gpus', 1) > 1:
        command.append(str(entry['gpus']))
    if a.dry_run:
        print(f'dry run; would send the bundle of {commit} and scripts/box/remote/*.sh to {remote.STAGE}')
        _start(entry, 'setup', '/workspace', command, True)
        return
    bundle = registry.boxes_dir() / f'{a.provider}-{a.id}' / 'repo.bundle'
    bundle.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(['git', '-C', str(root), 'bundle', 'create', str(bundle), 'HEAD'], check=True, capture_output=True)
    remote.send(entry, bundle, f'{remote.STAGE}/repo.bundle')
    for script in ('job.sh', 'setup.sh', 'probe.sh'):
        remote.send(entry, remote.HERE / script, f'{remote.STAGE}/{script}')
    _start(entry, 'setup', '/workspace', command, False)


def run(a) -> None:
    if not a.command:
        raise SystemExit('refused: give the GPU stage command after --')
    _start(_entry(a), 'stage', '/workspace/stakes', a.command, a.dry_run)


def place(a) -> None:
    """Hard-link the captured clone's out/ into this checkout's out/ (or --to), so the CPU stages read it here.
    Refuses before linking anything when a file there differs, or when the capture has no proof yet. --skip
    leaves out top folders of out/ (llm_cache: a box's cached call may differ from this machine's)."""
    box_dir = registry.boxes_dir() / f'{a.provider}-{a.id}'
    src = box_dir / 'files' / 'workspace' / 'stakes' / 'out'
    dst = Path(a.to) if a.to else registry.ROOT / 'out'
    # A capture made before the failed sweeps got their own name can hold a proof_*.tsv with missing files.
    proven = any('\tMISSING\t' not in p.read_text() for p in box_dir.glob('proof_*.tsv'))
    if not proven or not src.is_dir():
        raise SystemExit(f'refused: no proven capture with an out/ folder in {box_dir}')
    pairs = [
        (f, dst / f.relative_to(src))
        for f in sorted(src.rglob('*'))
        if f.is_file() and not f.is_symlink() and f.relative_to(src).parts[0] not in (a.skip or ())
    ]
    there = [(f, t) for f, t in pairs if t.exists()]
    clash = [str(t) for f, t in there if not (os.path.samefile(f, t) or filecmp.cmp(f, t, shallow=False))]
    if clash:
        raise SystemExit(f'refused: {len(clash)} files differ from the capture, e.g. {clash[:3]}; nothing was linked')
    for f, t in pairs:
        if not t.exists():
            t.parent.mkdir(parents=True, exist_ok=True)
            os.link(f, t)
    print(f'linked {len(pairs) - len(there)} files into {dst}; {len(there)} were there with the same bytes')


def status(_a) -> None:
    boxes = registry.live_boxes()
    for b in boxes:
        answer = progress.answer(b['provider'], b['id'])
        print(f'{b["provider"]} {b["id"]} {b["label"]} {b.get("model") or "-"}: {answer}')
    print(f'{len(boxes)} live boxes in {registry.registry_path()}')


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    sub = parser.add_subparsers(dest='cmd', required=True)
    c = sub.add_parser('create')
    c.add_argument('provider', choices=registry.PROVIDERS, help='cloud provider')
    c.add_argument('model', help='model the box serves, as in configs/models.yaml')
    c.add_argument('--gpu', help='RunPod GPU id, from `runpodctl gpu list`')
    c.add_argument('--image', default=IMAGE, help='container image')
    c.add_argument('--disk-gb', type=int, default=DISK_GB, help='disk size in GB')
    c.add_argument('--offer', help='vast.ai offer id to take instead of the cheapest; it must meet the same conditions')
    c.add_argument('--min-gpu-gb', type=int, default=MIN_GPU_GB, help='memory of each vast.ai GPU')
    c.add_argument('--cloud', choices=('COMMUNITY', 'SECURE'), default='COMMUNITY', help='RunPod cloud type')
    for p in (c, ad := sub.add_parser('adopt')):
        p.add_argument('--account', default=providers.VAST_ACCOUNT, help='vast.ai account in accounts.json')
        p.add_argument('--gpus', type=int, default=1, help='GPUs of the box')
        p.add_argument('--key', default=KEY, help='ssh private key whose .pub goes on the box')
        p.add_argument('--dry-run', action='store_true', help='print what would be done, do nothing')
    ad.add_argument('provider', choices=registry.PROVIDERS, help='cloud provider')
    ad.add_argument('id', help='box id at the provider')
    ad.add_argument('--model', default='', help='model the box serves')
    for name in ('setup', 'run'):
        p = sub.add_parser(name)
        p.add_argument('provider', choices=registry.PROVIDERS, help='cloud provider')
        p.add_argument('id', help='box id at the provider')
        p.add_argument('--dry-run', action='store_true', help='print what would be done, do nothing')
    sub.choices['setup'].add_argument('--model', default='', help='model the box serves')
    sub.choices['setup'].add_argument(
        '--no-weights', action='store_true', help='clone and venv only (the random-init capture needs no weights)'
    )
    sub.choices['run'].add_argument('command', nargs=argparse.REMAINDER, help='command to run on the box, after --')
    sub.add_parser('status')
    p = sub.add_parser('place')
    p.add_argument('provider', choices=registry.PROVIDERS, help='cloud provider')
    p.add_argument('id', help='box id at the provider')
    p.add_argument('--to', help="folder to link into (default: this checkout's out/)")
    p.add_argument('--skip', nargs='+', help='top folders of out/ to leave out, e.g. llm_cache')
    a = parser.parse_args(argv)
    if getattr(a, 'command', None) and a.command[0] == '--':
        a.command = a.command[1:]
    {'create': create, 'adopt': adopt, 'setup': setup, 'run': run, 'status': status, 'place': place}[a.cmd](a)


if __name__ == '__main__':
    main()
