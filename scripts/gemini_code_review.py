#!/usr/bin/env python3
"""Adversarial review of the code and of the result files by Gemini (the `agy` command line tool).

    python3 scripts/gemini_code_review.py --out DIR [--only core,behavior,...] [--model gemini-4-neon-high]

It copies the tracked code of this repository, the paper source and the small result tables that the paper's
tables are built from (never a restricted file, never anything untracked except those result tables) into
DIR/work, runs one review per share in parallel and writes DIR/<share>.txt. The reviewer edits nothing.
The paper folder is $STAKES_PAPER (default: ../papers/stakes beside this repository).
Exit 1 when a review wrote no output.
"""
import argparse
import json
import os
import pathlib
import shutil
import subprocess
import sys

REPO = pathlib.Path(__file__).resolve().parents[1]
PAPER = pathlib.Path(os.environ.get('STAKES_PAPER', REPO.parent / 'papers' / 'stakes'))
DATA_LIMIT = 150_000  # bytes per result table sent with the data share

HEAD = """You are a strict, adversarial reviewer of research code for a machine learning paper (ICML). Do NOT edit any file. Do NOT run any shell or terminal command (no grep, no find, no cat, no python): use only your file reading and listing tools. The folder holds code/ (the repository), paper/ (the LaTeX source: sections, app, tables) and data/ (result tables). The paper fits a seven-level ordinal "stakes probe" on residual-stream activations after a register-weighted PCA and a between-class PCA, with no template deflation in the main pipeline.
"""
PARTS = """Produce three sections, exhaustive, plain text. Assume the code is wrong until you have checked it. Report only what you can show from the files, with the exact lines.

PART 1 - BUGS. Every defect that can change a reported number: leakage between training and held-out folds or between tasks, a statistic computed over the wrong axis or the wrong rows, an off-by-one, a wrong sign, a wrong default, a seed that is not fixed or is reused, a silent fallback or a broad except that hides a failure, a filter that drops rows without saying so, a bootstrap that resamples the wrong unit, a mismatch between a docstring and its code. One line each:
FILE:LINE | SEVERITY (high/medium/low) | what is wrong | which reported quantity it can change | the fix in one sentence.

PART 2 - CODE AGAINST PAPER. Every place where the code does something different from what the paper says (a different layer, token, normalization, penalty, number of folds, number of resamples, threshold, prompt, metric, model list or sample size), and every quantity that the paper states and the code does not compute. One line each:
FILE:LINE | paper file and line with the quoted statement | what the code does instead.

PART 3 - CLARITY. Dead code, duplicated logic, misleading names, stale comments that describe an earlier design (for example template deflation as part of the main pipeline), and tests that assert nothing. One line each:
FILE:LINE | the problem | the suggested change.
If you find nothing for a part, say so explicitly. Be concrete and quote exactly.
"""
DATA = """Produce two sections, exhaustive, plain text. Assume every number is wrong until you have checked it. Report only what you can show from the files.

PART 1 - TABLES AGAINST DATA. For each result table under data/ find the paper table under paper/tables that reports it (data/INDEX.tsv lists, for each paper table, its result tables and its builder script under code/). Compare the values after rounding. One line for every mismatch, every value that the paper prints and no result table holds, and every row or model that a result table holds and the paper drops without saying so:
PAPER TABLE:LINE | DATA FILE and row | paper value | data value | what is wrong.

PART 2 - TEXT AGAINST TABLES. Every sentence of paper/sections/*.tex and paper/app/**/*.tex whose count, range, direction or ranking conflicts with the table or result file it describes (for example "in seven of the nine models", "between 0.89 and 0.98", "the highest in every model"). One line each:
FILE:LINE | "quoted statement" | the table or data file and the values | what is wrong.
If you find nothing for a part, say so explicitly. Be concrete and quote exactly.
"""
SHARES = {  # share -> (code paths, paper files to read against)
    'core': (['stakes_score/fitting', 'stakes_score/methods', 'stakes_score/evaluation', 'stakes_score/sweeps',
              'stakes_score/metrics.py', 'stakes_score/activations.py', 'stakes_score/positions.py', 'stakes_score/sites.py',
              'stakes_score/permutation.py', 'stakes_score/stability.py', 'stakes_score/models.py', 'stakes_score/results.py',
              'stakes_score/runs.py', 'stakes_score/token_store.py'],
             'paper/sections/methods.tex, paper/app/extended_methods/, paper/app/uncertainty.tex, paper/app/protocols/shuffled.tex'),
    'probes': (['stakes_score/pooling_probes.py', 'stakes_score/mup_train.py', 'stakes_score/mup_refit.py', 'stakes_score/multi_turn.py',
                'stakes_score/multi_turn_analysis.py', 'stakes_score/prefix_context.py', 'stakes_score/prefix_context_analysis.py',
                'stakes_score/asking.py', 'stakes_score/asking_analysis.py', 'stakes_score/cot.py', 'stakes_score/decoding.py',
                'stakes_score/stated_preference', 'stakes_score/rubric_refit.py', 'stakes_score/severity_people.py'],
               'paper/app/mup_probes.tex, paper/app/ask_model.tex, paper/app/token_positions.tex, paper/app/prefix_context.tex, '
               'paper/app/rubric_variants.tex and the files of paper/app that describe multi-turn transfer'),
    'behavior': (['stakes_score/behavior'],
                 'paper/app/steering.tex, paper/app/new/behavior_evals.tex, paper/app/protocols/agent.tex, paper/tables/steering, '
                 'paper/tables/behavior_evals'),
    'corpora': (['stakes_score/corpora', 'stakes_score/llm', 'stakes_score/human_ratings', 'stakes_score/figures'],
                'paper/app/extended_methods/dataset.tex and the appendix files that describe the evaluation sets and the labelers'),
    'rebuild_a': (['for_paper/rebuild'], 'the captions and bodies of the paper tables that each builder writes (paper/tables/**)', (0, 3)),
    'rebuild_b': (['for_paper/rebuild'], 'the captions and bodies of the paper tables that each builder writes (paper/tables/**)', (1, 3)),
    'rebuild_c': (['for_paper/rebuild'], 'the captions and bodies of the paper tables that each builder writes (paper/tables/**)', (2, 3)),
    'figures': (['for_paper/design', 'for_paper/main_plots'], 'the figure captions in paper/sections and paper/app'),
    'scripts_a': (['scripts'], 'the captions and bodies of paper/tables/** and the appendix sections that describe each analysis', (0, 2)),
    'scripts_b': (['scripts'], 'the captions and bodies of paper/tables/** and the appendix sections that describe each analysis', (1, 2)),
}  # a third element (i, k) keeps the i-th of k shares of the files, balanced by size; the reviewer cannot list folders


def tracked(paths):
    out = subprocess.run(['git', '-C', str(REPO), 'ls-files', '--', *paths], capture_output=True, text=True, check=True).stdout
    return [f for f in out.splitlines() if f.endswith(('.py', '.md', '.yaml', '.toml'))]


def copy(files, work):
    for f in files:
        dst = work / 'code' / f
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(REPO / f, dst)


def data_share(work):
    """The small result tables behind each paper table, with an index; restricted files are never copied."""
    manifest = json.loads((REPO / 'paper_data' / 'MANIFEST.json').read_text())
    restricted = set(manifest.get('restricted') or [])
    rows, scripts = [], set()
    for entry in manifest['entries']:
        if not entry['paper_file'].startswith('tables/'):
            continue
        kept = []
        for f in entry.get('inputs') or []:
            p = REPO / f
            if f in restricted or not f.endswith(('.csv', '.tsv')) or not p.is_file() or p.stat().st_size > DATA_LIMIT:
                continue
            if '/human_ratings' in f or '/boxes/' in f or '/llm_cache' in f:
                continue
            dst = work / 'data' / f
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(p, dst)
            kept.append(f)
        if kept:
            rows.append(f"{entry['paper_file']}\t{entry.get('script') or ''}\t{' '.join(kept)}")
            if entry.get('script'):
                scripts.add(entry['script'])
    (work / 'data').mkdir(parents=True, exist_ok=True)
    (work / 'data' / 'INDEX.tsv').write_text('paper_table\tbuilder\tresult_tables\n' + '\n'.join(rows) + '\n')
    copy([s for s in scripts if (REPO / s).is_file()], work)
    return len(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--only', help='comma-separated shares: ' + ', '.join([*SHARES, 'data']))
    ap.add_argument('--model', default='gemini-4-neon-high')
    ap.add_argument('--timeout', default='2400s')
    a = ap.parse_args()
    want = a.only.split(',') if a.only else [*SHARES, 'data']
    out = pathlib.Path(a.out)
    work = out / 'work'
    (work / 'paper').mkdir(parents=True, exist_ok=True)
    for d in ('sections', 'app', 'tables'):
        shutil.copytree(PAPER / d, work / 'paper' / d, dirs_exist_ok=True)
    jobs = {}
    for name in want:
        if name == 'data':
            n = data_share(work)
            jobs[name] = HEAD + f'Your task is the DATA: data/INDEX.tsv lists {n} paper tables with their result tables and builders; open every path it names.\n' + DATA
            continue
        paths, against, *part = SHARES[name]
        files = [f for f in tracked(paths) if f.endswith('.py')]
        if part:
            i, k = part[0]
            bins, load = [[] for _ in range(k)], [0] * k
            for f in sorted(files, key=lambda f: -(REPO / f).stat().st_size):
                j = load.index(min(load)); bins[j].append(f); load[j] += (REPO / f).stat().st_size
            files = sorted(bins[i])
        copy(files, work)
        jobs[name] = (HEAD + f'Your files are this share of the CODE ({len(files)} files; you cannot list folders, so open each path): ' +
                      ', '.join('code/' + f for f in files) + f'. Read them against {against}. Read any other file of code/ that they import.\n' + PARTS)
    copy(tracked(['stakes_score']), work)  # every share can follow an import into the package
    procs = {}
    for name, prompt in jobs.items():
        (work / f'prompt_{name}.txt').write_text(prompt)
        procs[name] = subprocess.Popen(
            ['agy', '-p', prompt, '--model', a.model, '--mode', 'plan', '--new-project', '--print-timeout', a.timeout],
            cwd=work, stdout=open(out / f'{name}.txt', 'w'), stderr=open(out / f'{name}.err', 'w'))
    bad = 0
    for name, p in procs.items():
        rc = p.wait()
        size = (out / f'{name}.txt').stat().st_size
        print(f'{name}: exit {rc}, {size} bytes -> {out / (name + ".txt")}')
        bad += size == 0
    sys.exit(1 if bad else 0)


if __name__ == '__main__':
    main()
