"""The box registry: every cloud box this project rents or adopts, in one JSON file.

The file is <main checkout>/out/boxes/registry.json, shared by every worktree of the repository, so the guard's
adapters in the main checkout see a box that any worktree rented. STAKES_BOX_DIR moves the whole folder (tests).
An entry is written the moment a box's id is known, before anything waits on the box, and is marked destroyed
only after a teardown confirmed the box gone. Lookups are by provider and id, never by name.
"""

from __future__ import annotations

import contextlib
import fcntl
import json
import os
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PROVIDERS = ('runpod', 'vast')


class RegistryError(Exception):
    """The registry cannot answer: unreadable, malformed, or the id is live in more than one entry."""


def main_checkout(root: Path = ROOT) -> Path:
    """The repository's main checkout: `root` itself, or the checkout a worktree's .git file points into."""
    git = root / '.git'
    if git.is_file():
        gitdir = (root / git.read_text().split(':', 1)[1].strip()).resolve()  # git may write a relative path
        return gitdir.parents[2]
    return root


def boxes_dir() -> Path:
    """The folder of the registry and of every box's capture."""
    return Path(os.environ.get('STAKES_BOX_DIR') or main_checkout() / 'out' / 'boxes')


def registry_path() -> Path:
    return boxes_dir() / 'registry.json'


def now_utc() -> str:
    return time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())


def load() -> list[dict]:
    """Every entry; [] when there is no registry yet. Raises RegistryError when the file is not a registry."""
    path = registry_path()
    if not path.is_file():
        return []
    try:
        boxes = json.loads(path.read_text())['boxes']
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise RegistryError(f'{path} is unreadable ({type(exc).__name__})') from exc
    if not isinstance(boxes, list) or not all(isinstance(b, dict) for b in boxes):
        raise RegistryError(f'{path} does not hold a list of boxes')
    return boxes


def live(provider: str, box_id: str) -> dict | None:
    """The one live entry of this provider and id, or None when the registry does not list it as live."""
    hits = [
        b
        for b in load()
        if b.get('provider') == provider and str(b.get('id')) == str(box_id) and not b.get('destroyed')
    ]
    if len(hits) > 1:
        raise RegistryError(f'{provider} {box_id} has {len(hits)} live entries')
    return hits[0] if hits else None


def live_boxes() -> list[dict]:
    return [b for b in load() if not b.get('destroyed')]


@contextlib.contextmanager
def _locked():
    path = registry_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path.with_suffix('.lock'), 'w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def _save(boxes: list[dict]) -> None:
    path = registry_path()
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix='.registry.', suffix='.json')
    with os.fdopen(fd, 'w') as fh:
        json.dump({'boxes': boxes}, fh, indent=1)
        fh.write('\n')
    os.replace(tmp, path)


def add(entry: dict) -> dict:
    """Write a new live entry. Refuses an id that is already live."""
    if entry.get('provider') not in PROVIDERS:
        raise RegistryError(f'unknown provider {entry.get("provider")!r}')
    entry = {**entry, 'id': str(entry['id']), 'registered_utc': now_utc(), 'destroyed': False}
    with _locked():
        boxes = load()
        if any(
            b.get('provider') == entry['provider'] and str(b.get('id')) == entry['id'] and not b.get('destroyed')
            for b in boxes
        ):
            raise RegistryError(f'{entry["provider"]} {entry["id"]} is already registered')
        _save([*boxes, entry])
    return entry


def update(provider: str, box_id: str, **fields) -> dict:
    """Set fields of the live entry of this provider and id."""
    with _locked():
        boxes = load()
        hits = [
            b
            for b in boxes
            if b.get('provider') == provider and str(b.get('id')) == str(box_id) and not b.get('destroyed')
        ]
        if len(hits) != 1:
            raise RegistryError(f'{provider} {box_id} has {len(hits)} live entries')
        hits[0].update(fields)
        _save(boxes)
    return hits[0]
