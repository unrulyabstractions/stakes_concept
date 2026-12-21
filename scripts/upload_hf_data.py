"""Upload the project's finished data to two private Hugging Face dataset repos.

Re-runnable: each run stages hard links to every finished file, uploads with
`hf upload-large-folder` (resumable, skips what the Hub already holds) and then
lists the remote tree and compares every file's size with the local file.

Repos:
  <owner>/stakes-score              -> new top folder ablations/ only
  <owner>/stakes-score-activations  -> <sites folder>/<Model>/activations/... and
                                       other_captures/<box>/<sites folder>/<Model>/...

The script never deletes anything on the Hub and never deletes or edits a
source file. It removes only hard links inside its own staging folder.

Run:
  uv run --no-project --with huggingface_hub==1.7.2 python scripts/upload_hf_data.py [--dry-run] [--only small|activations]
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

from huggingface_hub import HfApi

# The main checkout, which holds out/ and data/, also when this runs from a worktree.
MAIN = Path(
    subprocess.run(
        ['git', 'rev-parse', '--path-format=absolute', '--git-common-dir'],
        cwd=Path(__file__).parent,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
).parent
STAGE = Path(os.environ.get('HF_STAGE', MAIN / 'out' / 'hf_stage'))  # set HF_STAGE to resume an upload staged elsewhere
HF_OWNER = os.environ.get('STAKES_HF_OWNER', 'unrulyabstractions')  # the account that holds the datasets
SMALL_REPO = f'{HF_OWNER}/stakes-score'
ACT_REPO = f'{HF_OWNER}/stakes-score-activations'
PREFIX = 'ablations'
MIN_AGE_S = 120

# Sources of labels and task sets: (name used on the Hub, checkout root).
CHECKOUTS = [
    ('main', MAIN),
    ('run-judging', MAIN / 'worktree/run-judging'),
    ('agent-llm', MAIN / 'worktree/agent-llm'),
    ('antigravity', MAIN / 'worktree/antigravity'),
]
JOINED = (
    'out/behavior/chat',
    'out/behavior/agent',
    'out/cot',
    'out/multi_turn_9',
    'out/multi_turn',
    'out/mup_baseline',
    'out/mup_baseline_llama',
    'out/interval_scale',
    'out/interval_scale_doubling',
    'out/interval_scale_llama',
    'out/interval_scale_nine',
    'out/interval_transform',
    'out/agent_turns',
    'out/prefix_context/analysis',
    'out/figures_check',
    'out/results_summary',
    'out/text_baselines',
    'out/ask_model',
    'out/severity_people',
    'out/behavior/steering',
    'for_paper',
)
# Folders whose arrays and tables are results too: the paper's fits, probes, baselines, run rows.
# Source folder: its name on the Hub (under PREFIX). Paths with a part named 'broken' stay off the Hub.
WHOLE = {
    'out/paper_tables': 'paper_tables',
    'for_paper/cache': 'for_paper/cache',
    'out/text_baselines': 'text_baselines',
    'out/multi_turn': 'multi_turn',
    'out/multi_turn_9': 'multi_turn_9',
    'out/multi_turn_rerun': 'multi_turn_rerun',
    'out/multi_turn_mistral': 'multi_turn_mistral',
    'out/labels': 'label_agreement',
    'out/results': 'run_rows/results',
    'out/ablations': 'run_rows/ablations',
}
WHOLE_SUFFIXES = ('.csv', '.json', '.jsonl', '.md', '.parquet', '.npz', '.npy', '.pt', '.pkl', '.tsv')
TASK_SET_SOURCES = ('main', 'agent-llm', 'antigravity')

# Never upload these. Checked against every planned source path.
BANNED_NAMES = re.compile(
    r'(^\.env|^entry\.json$|^destroyed\.json$|proof|^registry\.json$|^id_(rsa|ed25519|ecdsa)'
    r'|\.pem$|\.key$|^VERIFICATION_LOG\.md$|^prep\.pkl$)',
    re.I,
)
# prep.pkl (permutation_control.prepare) keeps the metadata text of other groups' evaluation sets.
# Row files (replies, episodes, scored prompts) of the evaluation sets other groups published keep those sets'
# text. They stay on this machine. Tables of numbers (.csv) and arrays are not row files.
EXTERNAL_TEXT = re.compile(
    r'(^|[/_.-])(models_under_pressure|mup|anthropic_hh|aya|coconot|xstest|or_bench|safetybench|toolemu|rjudge'
    r'|r_judge|wildchat|mask|agentabstain|abstention|mmlu)([/_.-]|$)',
    re.IGNORECASE,
)
EXTERNAL_SUFFIXES = ('.jsonl', '.json', '.parquet', '.pkl', '.pt')
BANNED_PARTS = ('out/logs', 'out/llm_cache', 'out/agent_requests', '/notes/', '/.ssh/')
# A capture taken after the Hub already held another box's capture of the same folder goes beside it, whole
# (its passes in other batch orders too), so the earlier capture keeps its path. Llama's first doubling capture
# (vast-66209805, the emergency families) is on the Hub and no longer on this machine.
BESIDE = {('sites_doubling', 'Llama-3.3-70B-Instruct'): 'vast-67041296'}

skipped: list[tuple[str, str]] = []


def finished(p: Path, now: float) -> bool:
    age = now - p.stat().st_mtime
    if age < MIN_AGE_S:
        skipped.append((str(p), f'modified {age:.0f}s ago'))
        return False
    return True


def box_name(p: Path) -> str:
    return p.relative_to(MAIN / 'out/boxes').parts[0]


def visible_files(d: Path):
    for p in sorted(d.rglob('*')):
        if p.is_file() and not any(part.startswith('.') for part in p.relative_to(d).parts):
            yield p


def plan_small(now: float) -> dict[str, Path]:
    plan: dict[str, Path] = {}
    # Task sets: every folder with a manifest.json; all its files must be finished.
    for name, root in CHECKOUTS:
        if name not in TASK_SET_SOURCES:
            continue
        ts = root / 'data/task_sets'
        if not ts.is_dir():
            continue
        for d in sorted(ts.iterdir()):
            if not (d / 'manifest.json').is_file():
                if d.is_dir():
                    skipped.append((str(d), 'no manifest.json'))
                continue
            files = list(visible_files(d))
            if not all(finished(f, now) for f in files):
                skipped.append((str(d), 'task set has a file still being written'))
                continue
            for f in files:
                plan[f'{PREFIX}/task_sets/{name}/{d.name}/{f.relative_to(d)}'] = f
    # Labels.
    for name, root in CHECKOUTS:
        for f in sorted((root / 'data/labels').glob('*.csv')):
            if finished(f, now):
                plan[f'{PREFIX}/labels/{name}/{f.name}'] = f
    # Chat responses from every pod, one folder per model; refuse to merge two pods.
    seen: dict[str, Path] = {}
    for f in sorted(MAIN.glob('out/boxes/runpod-*/files/workspace/stakes/out/behavior/chat/*/responses/*.jsonl')):
        model = f.parent.parent.name
        dest = f'{PREFIX}/chat/{model}/responses/{f.name}'
        if dest in seen and seen[dest].stat().st_size != f.stat().st_size:
            skipped.append((str(f), f'differs in size from {seen[dest]}; kept the first'))
            continue
        if dest not in seen and finished(f, now):
            seen[dest] = f
            plan[dest] = f
    # Results tables.
    results = sorted((MAIN / 'out/sweeps').glob('*.csv'))
    results += [MAIN / 'out/results/table.csv']
    results += sorted((MAIN / 'out/ablations').rglob('*.csv'))
    for f in results:
        if f.is_file() and finished(f, now):
            plan[f'{PREFIX}/results/{f.relative_to(MAIN / "out")}'] = f
    # Replies, ratings and analyses joined over the boxes, and the paper's tables.
    for source in JOINED:
        for f in visible_files(MAIN / source):
            if f.suffix in ('.csv', '.json', '.jsonl', '.md') and finished(f, now):
                plan[f'{PREFIX}/{source.removeprefix("out/")}/{f.relative_to(MAIN / source)}'] = f
    for source, name in WHOLE.items():
        for f in visible_files(MAIN / source):
            rel = f.relative_to(MAIN / source)
            if f.name == 'prep.pkl':
                skipped.append((str(f), "holds other groups' evaluation text"))
                continue
            if f.suffix in WHOLE_SUFFIXES and 'broken' not in rel.parts and finished(f, now):
                key = f'{PREFIX}/{name}/{rel}'
                if key in plan and plan[key].stat().st_size != f.stat().st_size:
                    sys.exit(f'refusing: {key} would replace {plan[key]} with {f}')
                plan[key] = f
    for key in [k for k, f in plan.items() if f.suffix in EXTERNAL_SUFFIXES and EXTERNAL_TEXT.search(k)]:
        skipped.append((str(plan.pop(key)), "rows of another group's dataset"))
    return plan


def plan_activations(now: float) -> dict[str, Path]:
    """<sites>/<Model>/activations/<file> from one box per (sites, model); the captures of every
    other box go under other_captures/<box>/, so two captures never share a folder."""
    by_key: dict[tuple[str, str], list[Path]] = defaultdict(list)
    for d in sorted(MAIN.glob('out/boxes/*/files/workspace/stakes/out/sites*/*/activations')):
        by_key[(d.parent.parent.name, d.parent.name)].append(d)
    plan: dict[str, Path] = {}
    for (sites, model), dirs in sorted(by_key.items()):
        # RunPod first, then the largest: the first uploads followed this order.
        main = max(
            dirs, key=lambda d: (box_name(d).startswith('runpod-'), sum(f.stat().st_size for f in visible_files(d)))
        )
        for d in dirs:
            if BESIDE.get((sites, model)) == box_name(d):
                for f in visible_files(d.parent):
                    if (f.suffix in ('.npy', '.pt') or f.name == 'model.json') and finished(f, now):
                        plan[f'other_captures/{box_name(d)}/{sites}/{model}/{f.relative_to(d.parent)}'] = f
                continue
            top = '' if d == main else f'other_captures/{box_name(d)}/'
            for f in visible_files(d):
                # .npy/.pt arrays, plus model.json (the model name and layer index the arrays need).
                if f.suffix not in ('.npy', '.pt') and f.name != 'model.json':
                    skipped.append((str(f), 'not an activation file'))
                elif finished(f, now):
                    plan[f'{top}{sites}/{model}/activations/{f.relative_to(d)}'] = f
    # The files this checkout analyses fill the main folder where no main capture has them, so a
    # rerun captured beside an older run shows which of the two the results use.
    for d in sorted(MAIN.glob('out/sites/*/activations')):
        for f in visible_files(d):
            key = f'{d.parent.parent.name}/{d.parent.name}/activations/{f.relative_to(d)}'
            if f.suffix in ('.npy', '.pt') and key not in plan and finished(f, now):
                plan[key] = Path(os.path.realpath(f))
    # Chain-of-thought trajectories, from the joined local folder (every box's arrays are in it).
    for f in visible_files(MAIN / 'out/cot'):
        if f.suffix in ('.npy', '.pt') and finished(f, now):
            plan[f'cot/{f.relative_to(MAIN / "out/cot")}'] = Path(os.path.realpath(f))
    # A box copy that differs from the joined one is kept beside it.
    for f in sorted(MAIN.glob('out/boxes/*/files/workspace/stakes/out/cot/**/*')):
        if f.is_file() and f.suffix in ('.npy', '.pt') and finished(f, now):
            rel = Path(str(f).split('/out/cot/', 1)[1])
            joined = plan.get(f'cot/{rel}')
            if joined is None or joined.stat().st_size != f.stat().st_size:
                plan[f'other_captures/{box_name(f)}/cot/{rel}'] = f
    # The .pt beside an array holds the prompts of its rows. Those of other groups' sets stay on this machine.
    for key in [k for k in plan if k.endswith('.pt') and EXTERNAL_TEXT.search(k)]:
        skipped.append((str(plan.pop(key)), "rows of another group's dataset"))
    return plan


def refuse_replacements(repo: str, plan: dict[str, Path], prefixes: list[str]) -> None:
    """An activation file is never replaced on the Hub: a capture that differs goes under other_captures."""
    api = HfApi()
    clash = []
    for pre in prefixes:
        for e in api.list_repo_tree(repo, path_in_repo=pre, recursive=True, repo_type='dataset'):
            if e.__class__.__name__ == 'RepoFile' and e.path in plan and e.size != plan[e.path].stat().st_size:
                clash.append(e.path)
    if clash:
        sys.exit(f'refusing: {len(clash)} files on the Hub would be replaced by a different capture: {clash[:10]}')


def check_banned(plan: dict[str, Path]) -> None:
    bad = [str(p) for p in plan.values() if BANNED_NAMES.search(p.name) or any(b in str(p) for b in BANNED_PARTS)]
    if bad:
        sys.exit(f'refusing: banned files in plan: {bad}')


def stage(plan: dict[str, Path], folder: Path) -> int:
    """Hard-link every planned file into folder; drop stale links. Returns total bytes."""
    folder.mkdir(parents=True, exist_ok=True)
    total = 0
    for rel, src in plan.items():
        dst = folder / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.exists() and os.path.samefile(dst, src):
            pass
        else:
            if dst.exists() or dst.is_symlink():
                dst.unlink()  # a link inside the staging folder only
            os.link(src, dst)
        total += src.stat().st_size
    wanted = {folder / r for r in plan}
    for p in visible_files(folder):
        if p not in wanted:
            assert folder in p.parents
            p.unlink()  # stale staging link, never a source file
    return total


def upload(repo: str, folder: Path) -> bool:
    cmd = [
        'hf',
        'upload-large-folder',
        repo,
        str(folder),
        '--repo-type',
        'dataset',
        '--private',
        '--num-workers',
        '8',
        '--no-bars',
    ]
    print('+', ' '.join(cmd), flush=True)
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    quota = None
    for line in proc.stdout:
        print(line, end='', flush=True)
        if re.search(r'quota|storage limit|exceed', line, re.I):
            quota = line.strip()
            proc.terminate()
    proc.wait()
    if quota:
        print(f'STOPPED {repo}: Hub refused for storage: {quota}')
        return False
    if proc.returncode != 0:
        print(f'upload of {repo} exited {proc.returncode}')
        return False
    return True


def verify(repo: str, plan: dict[str, Path], prefixes: list[str]) -> bool:
    api = HfApi()
    remote: dict[str, int] = {}
    for pre in prefixes:
        for e in api.list_repo_tree(repo, path_in_repo=pre, recursive=True, repo_type='dataset'):
            if hasattr(e, 'size') and e.__class__.__name__ == 'RepoFile':
                remote[e.path] = e.size
    missing = [r for r in plan if r not in remote]
    mismatch = [
        (r, plan[r].stat().st_size, remote[r]) for r in plan if r in remote and remote[r] != plan[r].stat().st_size
    ]
    extra = [r for r in remote if r not in plan]
    by_top: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for r in plan:
        if r in remote:
            top = '/'.join(r.split('/')[:2]) if r.startswith(PREFIX + '/') else r.split('/')[0]
            by_top[top][0] += 1
            by_top[top][1] += remote[r]
    print(f'VERIFY {repo}: local {len(plan)} files, remote {len(remote)} files under {prefixes}')
    for top, (n, b) in sorted(by_top.items()):
        print(f'  {top}: {n} files, {b} bytes ({b / 1e9:.2f} GB)')
    print(
        f'  missing on Hub: {len(missing)}  size mismatches: {len(mismatch)}  '
        f'remote-only (older uploads, kept): {len(extra)}'
    )
    for m in missing[:20]:
        print('  MISSING', m)
    for m in mismatch[:20]:
        print('  MISMATCH', m)
    return not missing and not mismatch


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--dry-run', action='store_true', help='plan and stage, do not upload')
    ap.add_argument('--only', choices=['small', 'activations'], help='upload only one of the two datasets')
    ap.add_argument('--verify-only', action='store_true', help='compare the Hub with the local files, upload nothing')
    args = ap.parse_args()
    now = time.time()
    ok = True
    jobs = []
    if args.only in (None, 'small'):
        jobs.append((SMALL_REPO, plan_small(now), STAGE / 'small', [PREFIX]))
    if args.only in (None, 'activations'):
        p = plan_activations(now)
        jobs.append((ACT_REPO, p, STAGE / 'activations', sorted({r.split('/')[0] for r in p})))
    for repo, plan, folder, prefixes in jobs:
        check_banned(plan)
        total = stage(plan, folder)
        print(f'{repo}: {len(plan)} files, {total} bytes ({total / 1e9:.2f} GB) staged in {folder}')
        if args.dry_run:
            continue
        if repo == ACT_REPO and not args.verify_only:
            refuse_replacements(repo, plan, prefixes)
        if not args.verify_only and not upload(repo, folder):
            ok = False
            continue
        ok &= verify(repo, plan, prefixes)
    print(f'skipped {len(skipped)}:')
    for p, why in skipped:
        print(f'  SKIP {p}: {why}')
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
