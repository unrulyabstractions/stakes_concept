"""Upload the project's finished data to two private Hugging Face dataset repos.

Re-runnable: each run hashes every finished file, stages hard links to the files whose
content the Hub lacks, commits them in batches (a rerun sends only the rest) and then
lists the remote tree again and compares every file's size and hash with the local file.

Repos:
  <owner>/stakes-score              -> top folder ablations/, and one top folder per frozen snapshot
  <owner>/stakes-score-activations  -> <sites folder>/<Model>/activations/... and
                                       other_captures/<box>/<sites folder>/<Model>/...

A file the Hub lacks goes up only when --cleared lists its sha256 as clear: a table (columns path,
sha256, verdict) from a check of its content for other groups' dataset text and for credentials.
--list-new writes the files that need this check.

The script never deletes anything on the Hub and never deletes or edits a
source file. It removes only hard links inside its own staging folder.

Run:
  uv run --no-project --with huggingface_hub==1.7.2 python scripts/upload_hf_data.py --dry-run --list-new new.txt
  uv run --no-project --with huggingface_hub==1.7.2 python scripts/upload_hf_data.py --cleared checked.tsv [--only small|activations]
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import os
import re
import subprocess
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from huggingface_hub import CommitOperationAdd, HfApi
from huggingface_hub.errors import HfHubHTTPError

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
# set HF_STAGE to resume an upload staged elsewhere. out/hf_stage, the first staging folder, is read by analysis scripts.
STAGE = Path(os.environ.get('HF_STAGE', MAIN / 'out' / 'hf_upload'))
HF_OWNER = os.environ.get('STAKES_HF_OWNER', 'unrulyabstractions')  # the account that holds the datasets
SMALL_REPO = f'{HF_OWNER}/stakes-score'
ACT_REPO = f'{HF_OWNER}/stakes-score-activations'
PREFIX = 'ablations'
BATCH_FILES = 1000
BATCH_BYTES = 2 * 10**9
MIN_AGE_S = 1800  # a file modified in the last 30 minutes may still be written

# Sources of labels and task sets: (name used on the Hub, root). The three worktrees are removed:
# scripts/retire_worktree.py moved the files that only they held to out/worktree_archive/<name>.
ARCHIVE = MAIN / 'out/worktree_archive'
CHECKOUTS = [
    ('main', MAIN),
    ('run-judging', ARCHIVE / 'run-judging'),
    ('agent-llm', ARCHIVE / 'agent-llm'),
    ('antigravity', ARCHIVE / 'antigravity'),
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
# Every other result folder of out/, whole, with its figures and the scripts kept beside the results.
# Source folder under out/: its name on the Hub (under PREFIX). A file that a table above already plans keeps that place.
RESULTS = {
    name: name
    for name in (
        'agent_turns ask_model behavior cot cross_model_paper cross_model_registration curve_dimension'
        ' curve_geometry_paper curve_probes curve_tracks_stakes curve_vs_readout curve_vs_score_evals'
        ' direction_across_depth figure1 figures_check for_paper_nine_models interval_scale interval_scale_doubling'
        ' interval_scale_llama interval_scale_llama_full interval_scale_nine interval_transform'
        ' interval_transform_before_llama interval_transform_rerun_llama labeler_agreement layer_sweep llama_backups'
        ' main_plots_png multi_turn multi_turn_9 multi_turn_extra multi_turn_mistral multi_turn_rerun mup_baseline'
        ' mup_baseline_llama mup_baseline_depths mup_probes mup_train nodefl olmo_stages paper_inputs paper_tables prefix_context qwen_sizes'
        ' random_init rebuild_scratch representation_drift results_diag_nokernels results_draft results_pilot'
        ' results_summary results_verify rubric_variants score_curve_agreement session_scripts severity_people'
        ' shuffled_explained steer_scale text_baselines token_positions token_probes triage'
    ).split()
} | {
    'labels': 'label_agreement',
    'results': 'run_rows/results',
    'ablations': 'run_rows/ablations',
    'sweeps': 'results/sweeps',
}
# Frozen copies of older results, each under its own top folder of the small dataset.
SNAPSHOTS = ('out_with_deflation_20261221',)
RESULT_SUFFIXES = ('.pdf', '.png', '.svg', '.html', '.yaml', '.tex', '.py', '.sh', '.txt')
# Captures as they came: a file goes up only when its content is nowhere else on the Hub or in the plan.
LEFTOVERS = {'out/pulled': 'pulled', 'out/broken': 'broken', 'out/qwen4_batch_shape': 'qwen4_batch_shape'}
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
    r'|r_judge|wildchat|mask|agentabstain|abstention|mmlu|toolace|mts|mt_samples|e1_abstain|e4_refusal|e7_belief'
    r'|e8_first|pressure_items)([/_.-]|$)',
    re.IGNORECASE,
)
# Our own analyses with the name of such a set in their folder: scores and metrics. The content check still reads them.
OWN_NAMES = re.compile(r'(?<=/)(mup_train|mup_baseline(_llama|_depths)?|mup_probes)(?=/)|mup_mapped')
EXTERNAL_SUFFIXES = ('.jsonl', '.json', '.parquet', '.pkl', '.pt', '.html', '.png', '.svg', '.txt')
BANNED_PARTS = ('out/logs', '/llm_cache/', 'out/agent_requests', 'out/human_ratings', '/notes/', '/.ssh/')
# Folders and files the walks below leave out: caches of LLM calls, logs, ratings by people, WildChat's own files.
LEFT_OUT = re.compile(
    r'(^|/)(llm_cache|logs|[^/]*_logs|human_ratings|wildchat[^/]*|__pycache__)(/|$)|(^|/)log_[^/]*$|\.log$'
)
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


def result_files(d: Path, now: float):
    """(path relative to d, file) for every finished result file of a folder that the rules let up."""
    for f in visible_files(d):
        rel = str(f.relative_to(d))
        if f.is_symlink() or f.suffix not in WHOLE_SUFFIXES + RESULT_SUFFIXES:
            continue
        if LEFT_OUT.search(rel) or BANNED_NAMES.search(f.name):
            skipped.append((str(f), 'cache, log, record or credential file'))
        elif finished(f, now):
            yield rel, f


def plan_leftovers(now: float) -> tuple[dict[str, Path], dict[str, Path]]:
    """Result and activation files that only a box capture holds: (small dataset, activations dataset)."""
    small: dict[str, Path] = {}
    arrays: dict[str, Path] = {}
    roots = [(box_name(d), d) for d in sorted(MAIN.glob('out/boxes/*/files/workspace/stakes/out'))]
    roots += [(box_name(d) + '/data', d) for d in sorted(MAIN.glob('out/boxes/*/files/workspace/stakes/data'))]
    roots += [(name, MAIN / source) for source, name in LEFTOVERS.items()]
    for name, d in roots:
        for rel, f in result_files(d, now):
            if name.endswith('/data') and not rel.startswith('steering'):
                continue
            if f.suffix in ('.npy', '.pt'):
                arrays[f'other_captures/{name}/{rel}'] = f
            else:
                small[f'{PREFIX}/box_files/{name}/{rel}'] = f
    for plan in (small, arrays):
        drop_external(plan)
    return small, arrays


def drop_external(plan: dict[str, Path], suffixes: tuple[str, ...] = EXTERNAL_SUFFIXES) -> None:
    for key in [k for k, f in plan.items() if f.suffix in suffixes and EXTERNAL_TEXT.search(OWN_NAMES.sub('own', k))]:
        skipped.append((str(plan.pop(key)), "rows of another group's dataset"))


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
    planned = set(plan.values())
    for source, name in RESULTS.items():
        for rel, f in result_files(MAIN / 'out' / source, now):
            # The activations of the prefix runs and the chain-of-thought arrays belong to the other dataset.
            array = f.suffix in ('.npy', '.pt') and source in ('prefix_context', 'cot')
            if f not in planned and not array and 'broken' not in Path(rel).parts:
                if f'{PREFIX}/{name}/{rel}' in plan:
                    sys.exit(f'refusing: {name}/{rel} is planned twice')
                plan[f'{PREFIX}/{name}/{rel}'] = f
    for source in SNAPSHOTS:
        for rel, f in result_files(MAIN / source, now):
            plan[f'{source}/{rel}'] = f
    drop_external(plan)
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
            # The passes in other batch orders of the same capture.
            for f in sorted(d.parent.glob('batch_seed_*/**/*')):
                if (f.suffix in ('.npy', '.pt') or f.name == 'model.json') and finished(f, now):
                    plan[f'{top}{sites}/{model}/{f.relative_to(d.parent)}'] = f
    for f in visible_files(MAIN / 'out/prefix_context/caches'):
        if (f.suffix in ('.npy', '.pt') or f.name == 'model.json') and finished(f, now):
            plan[f'prefix_context/{f.relative_to(MAIN / "out/prefix_context/caches")}'] = f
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


def digests(p: Path) -> tuple[int, str, str]:
    """Size, sha256 (the Hub's name for an LFS file) and git blob sha1 (its name for a plain file). The sha1 is empty from
    64 MiB on, where the Hub stores every file as LFS."""
    size = p.stat().st_size
    sha, blob = hashlib.sha256(), hashlib.sha1(b'blob %d\0' % size)
    with open(p, 'rb') as f:
        while chunk := f.read(8 << 20):
            sha.update(chunk)
            if size < 64 << 20:
                blob.update(chunk)
    return size, sha.hexdigest(), blob.hexdigest() if size < 64 << 20 else ''


def hash_plan(plan: dict[str, Path]) -> dict[Path, tuple[int, str, str]]:
    files = sorted(set(plan.values()))
    with ThreadPoolExecutor(8) as pool:
        return dict(zip(files, pool.map(digests, files)))


def remote_files(repo: str) -> dict[str, tuple[int, str]]:
    """Path: (size, sha256 of an LFS file or git blob sha1 of a plain one) at the current revision."""
    api = HfApi()
    info = api.dataset_info(repo)
    if not info.private:
        sys.exit(f'refusing: {repo} is not private')
    tree = api.list_repo_tree(repo, repo_type='dataset', recursive=True, expand=False, revision=info.sha)
    files = {e.path: (e.size, e.lfs.sha256 if e.lfs else e.blob_id) for e in tree if e.__class__.__name__ == 'RepoFile'}
    if not files:
        sys.exit(f'refusing: the listing of {repo} is empty')
    print(f'{repo}@{info.sha}: private, {len(files)} files')
    return files


def same(local: tuple[int, str, str], remote: tuple[int, str] | None) -> bool:
    return remote is not None and local[0] == remote[0] and remote[1] in local[1:]


def refuse_replacements(new: dict[str, Path], remote: dict[str, tuple[int, str]]) -> None:
    """An activation file is never replaced on the Hub: a capture that differs goes under other_captures."""
    clash = [k for k in new if k in remote]
    if clash:
        sys.exit(f'refusing: {len(clash)} files on the Hub would be replaced by a different capture: {clash[:10]}')


def check_banned(plan: dict[str, Path]) -> None:
    bad = [str(p) for p in plan.values() if BANNED_NAMES.search(p.name) or any(b in str(p) for b in BANNED_PARTS)]
    if bad:
        sys.exit(f'refusing: banned files in plan: {bad}')


def drop_link(p: Path) -> None:
    """Remove a hard link of the staging folder, never the last link to a file."""
    if not p.is_symlink() and p.stat().st_nlink < 2:
        sys.exit(f'refusing: {p} is the last link to its content')
    p.unlink()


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
                drop_link(dst)
            os.link(src, dst)
        total += src.stat().st_size
    wanted = {folder / r for r in plan}
    for p in visible_files(folder):
        if p not in wanted:
            assert folder in p.parents
            drop_link(p)  # stale staging link
    return total


def upload(repo: str, new: dict[str, Path], folder: Path | None, message: str = 'Upload results') -> bool:
    """Commit the staged files in batches, small files first. A rerun sends only what the Hub still lacks.
    Without a staging folder the files are read where they are."""
    api = HfApi()
    source = {k: folder / k if folder else f for k, f in new.items()}
    keys = sorted(new, key=lambda k: source[k].stat().st_size)
    batches: list[list[str]] = [[]]
    size = 0
    for key in keys:
        n = source[key].stat().st_size
        if batches[-1] and (len(batches[-1]) >= BATCH_FILES or size + n > BATCH_BYTES):
            batches.append([])
            size = 0
        batches[-1].append(key)
        size += n
    start = time.time()
    done = 0
    for i, batch in enumerate(batches, 1):
        for attempt in range(1, 6):
            operations = [CommitOperationAdd(path_in_repo=k, path_or_fileobj=str(source[k])) for k in batch]
            try:
                api.create_commit(
                    repo, operations, repo_type='dataset', commit_message=f'{message}, part {i} of {len(batches)}'
                )
                break
            except (HfHubHTTPError, OSError) as e:
                print(f'batch {i}, attempt {attempt}: {type(e).__name__}: {str(e)[:300]}', flush=True)
                if re.search(r'quota|storage limit', str(e), re.I) or attempt == 5:
                    print(f'STOPPED {repo} at batch {i} of {len(batches)}')
                    return False
                time.sleep(60 * attempt)
        done += sum(source[k].stat().st_size for k in batch)
        print(
            f'{repo}: batch {i}/{len(batches)}, {len(batch)} files, {done / 1e9:.2f} GB in {time.time() - start:.0f} s',
            flush=True,
        )
    return True


def verify(repo: str, plan: dict[str, Path], local: dict[Path, tuple[int, str, str]]) -> bool:
    remote = remote_files(repo)
    missing = [r for r in plan if r not in remote]
    mismatch = [r for r in plan if r in remote and not same(local[plan[r]], remote[r])]
    by_top: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for r in plan:
        if r in remote:
            top = '/'.join(r.split('/')[:2]) if r.startswith(PREFIX + '/') else r.split('/')[0]
            by_top[top][0] += 1
            by_top[top][1] += remote[r][0]
    print(f'VERIFY {repo}: local {len(plan)} files, remote {len(remote)} files')
    for top, (n, b) in sorted(by_top.items()):
        print(f'  {top}: {n} files, {b} bytes ({b / 1e9:.2f} GB)')
    print(
        f'  missing on Hub: {len(missing)}  size or hash mismatches: {len(mismatch)}  '
        f'remote-only (older uploads, kept): {len(set(remote) - set(plan))}'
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
    ap.add_argument('--list-new', type=Path, help='write the source path of every file the Hub lacks')
    ap.add_argument('--cleared', type=Path, help='table of checked contents (path, sha256, verdict)')
    args = ap.parse_args()
    clear = set()
    if args.cleared:
        with open(args.cleared, newline='') as f:
            clear = {row['sha256'] for row in csv.DictReader(f, delimiter='\t') if row['verdict'] == 'clear'}
    now = time.time()
    ok = True
    small, arrays = plan_leftovers(now)
    jobs = []
    if args.only in (None, 'small'):
        jobs.append((SMALL_REPO, plan_small(now), small, STAGE / 'small'))
    if args.only in (None, 'activations'):
        jobs.append((ACT_REPO, plan_activations(now), arrays, STAGE / 'activations'))
    remotes = {repo: remote_files(repo) for repo in (SMALL_REPO, ACT_REPO)}
    known = {digest for files in remotes.values() for _, digest in files.values()}
    fresh = []
    for repo, plan, leftovers, folder in jobs:
        remote = remotes[repo]
        local = hash_plan(plan | leftovers)
        known |= {local[f][1] for f in plan.values()}
        for key, f in leftovers.items():
            # Kept when the Hub holds it at this path, so that a later run still verifies it.
            if same(local[f], remote.get(key)) or not known & set(local[f][1:]):
                plan[key] = f
                known.add(local[f][1])
        check_banned(plan)
        new = {k: f for k, f in plan.items() if not same(local[f], remote.get(k))}
        fresh += sorted({str(f) for f in new.values()})
        for key in [k for k, f in new.items() if local[f][1] not in clear]:
            skipped.append((str(new.pop(key)), 'content not cleared'))
            del plan[key]
        if repo == ACT_REPO:
            refuse_replacements(new, remote)
        if not args.verify_only:
            total = stage(new, folder)
            print(
                f'{repo}: {len(plan)} files planned, {len(new)} new, {total} bytes ({total / 1e9:.2f} GB) in {folder}'
            )
            if args.dry_run:
                continue
            if new and not upload(repo, new, folder):
                ok = False
                continue
        ok &= verify(repo, plan, local)
    if args.list_new:
        args.list_new.write_text(''.join(f + '\n' for f in fresh))
    print(f'skipped {len(skipped)}:')
    for p, why in skipped:
        print(f'  SKIP {p}: {why}')
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
