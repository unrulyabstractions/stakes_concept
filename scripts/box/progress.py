"""The cloud box guard's progress answer for one box: python -m scripts.box.progress <provider> <id>

Prints one line, which .claude/box_progress.sh passes on:
    unknown                 the registry does not list the box as live: another project's box, never claimed here
    progress <s>            our job runs; <s> seconds since its last unit of work (a prompt batch cached, tokens
                            generated, a setup step done, a weights write), never since a heartbeat
    ended <why>             our job exited, died, or none was started
    unreachable <why>       ours, but the registry entry is broken, ssh fails, or the box names another id
It only reads: the registry here, and the box through probe.sh.
"""
from __future__ import annotations

import sys

from . import registry, remote


def answer(provider: str, box_id: str) -> str:
    try:
        entry = registry.live(provider, box_id)
    except registry.RegistryError as exc:
        # A broken registry may hide one of our boxes, but it may as well list another project's: claim only
        # what the registry names.
        return f'unreachable registry: {exc}' if _named(box_id) else 'unknown'
    if entry is None:
        return 'unknown'
    if not entry.get('host'):
        return 'unreachable no ssh endpoint recorded yet'
    try:
        found = remote.probe(entry)
    except Exception as exc:  # noqa: BLE001 - any failure to ask the box is 'unreachable', never 'unknown'
        return f'unreachable probe failed: {type(exc).__name__}'
    got = found.get('BOXID')
    if not got:
        return f'unreachable ssh to {entry["host"]}:{entry["port"]}'
    if got != str(box_id):
        return f'unreachable wrong box: /root/box_id says {got}'
    job = found.get('JOB')
    if job in (None, 'none'):
        return 'ended no job started on the box'
    alive, code, age = found.get('ALIVE'), found.get('EXIT'), found.get('AGE', '')
    if alive == '1':
        return f'progress {age}' if age.isdigit() else 'unreachable probe unreadable'
    if alive != '0':
        return 'unreachable probe cannot tell whether the job lives'
    work = f'(prompts {found.get("PROMPTS", "?")}, tokens {found.get("TOKENS", "?")})'
    if code not in (None, 'none'):
        return f'ended {job} exited {code} {work}'
    return f'ended {job} died without an exit code {work}'


def _named(box_id: str) -> bool:
    """Whether the registry file's text names this id at all (used only when it cannot be parsed)."""
    try:
        return f'"{box_id}"' in registry.registry_path().read_text()
    except OSError:
        return False


if __name__ == '__main__':
    print(answer(*sys.argv[1:3]) if len(sys.argv) == 3 else 'unknown')
