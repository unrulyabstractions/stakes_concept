"""Shared setup for the box kit's tests: fake provider tools on PATH, a temporary registry and home."""

import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FAKES = ROOT / 'tests' / 'box_fakes'
VAST_KEY = 'fake-vast-key-0123456789'


def make_env(tmp: Path, state: dict) -> dict:
    """An environment whose runpodctl, vastai and guard are the fakes, and whose registry and home live in tmp."""
    home = tmp / 'home'
    (home / '.config' / 'vastai').mkdir(parents=True)
    (home / '.config' / 'vastai' / 'spar_key').write_text(VAST_KEY + '\n')
    (home / '.config' / 'vastai' / 'accounts.json').write_text(
        json.dumps(
            {
                'personal': str(home / '.config' / 'vastai' / 'missing'),
                'spar': str(home / '.config' / 'vastai' / 'spar_key'),
                'rent': 'spar',
            }
        )
    )
    (tmp / 'cloud.json').write_text(json.dumps(state))
    return {
        **os.environ,
        'PATH': f'{FAKES}:{os.environ["PATH"]}',
        'HOME': str(home),
        'FAKE_CLOUD': str(tmp / 'cloud.json'),
        'STAKES_BOX_DIR': str(tmp / 'out' / 'boxes'),
        'STAKES_BOX_GUARD': str(FAKES / 'guard'),
    }


def calls(tmp: Path) -> list:
    path = tmp / 'cloud.json.calls'
    return [json.loads(line) for line in path.read_text().splitlines()] if path.is_file() else []


def box(env: dict, *args: str, module: str = 'scripts.box') -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, '-m', module, *args], cwd=ROOT, env=env, capture_output=True, text=True, timeout=300
    )


def progress(env: dict, provider: str, box_id: str) -> str:
    out = subprocess.run(
        [str(ROOT / '.claude' / 'box_progress.sh'), provider, box_id],
        cwd='/',
        env=env,
        capture_output=True,
        text=True,
        timeout=200,
    )
    return out.stdout.strip().splitlines()[-1]


def register(env: dict, **entry) -> None:
    path = Path(env['STAKES_BOX_DIR']) / 'registry.json'
    path.parent.mkdir(parents=True, exist_ok=True)
    boxes = json.loads(path.read_text())['boxes'] if path.is_file() else []
    path.write_text(json.dumps({'boxes': boxes + [{'destroyed': False, 'key': '~/.ssh/id_ed25519', **entry}]}))
