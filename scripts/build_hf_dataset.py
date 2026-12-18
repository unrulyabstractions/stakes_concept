"""Build the Hugging Face dataset of the repository's prompt corpora.

Writes, under --out:
    README.md                           the dataset card; its tables are computed from the data
    data/tasks.parquet                  the labeled task set
    data/training_prompts.parquet       every task in every register
    data/controlled/<corpus>.parquet    one table per controlled evaluation set
    source/{training,inference}/        the repository's data files, byte for byte

The Models Under Pressure corpora are another group's dataset and are not copied.

Every build ends with the check; `--check` runs the check alone on a built or downloaded folder.
The check compares every cell with the repository's builders and exits non-zero on a difference.

    uv run --no-project --python 3.12 --with pyarrow --with pyyaml \
        python scripts/build_hf_dataset.py --out DIR [--check]
"""

import argparse
import csv
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
import yaml  # noqa: E402

from stakes_score import corpora  # noqa: E402
from stakes_score.corpora.training.generate_prompts import REGISTERS, generate_task_dataset  # noqa: E402
from stakes_score.corpora.training.task_set import COLUMNS, STAKES_LEVELS, tasks  # noqa: E402

EXTERNAL = ('models_under_pressure', 'mup_mental_health', 'mup_aya_redteaming', 'mup_anthropic_hh')
CONTROLLED = tuple(name for name in corpora.INFERENCE if name not in EXTERNAL)
REFERENCE = 'severity_calibration_unambiguous'
LADDERS = (REFERENCE, 'severity_null', 'severity_length')  # corpora that get a `rung` column
SOURCE_DIRS = {'training': 'stakes_score/corpora/training/data', 'inference': 'stakes_score/corpora/inference/data'}
RECORD_KEYS = {'text', 'template_id', 'template_metadata', 'task', 'task_metadata'}
BASE = ('text', 'template_id', 'task')
# A line of the attributes file the Hub adds to every repository.
HUB_ATTRIBUTE = re.compile(r'\S+ filter=lfs diff=lfs merge=lfs -text|#.*|\s*')

# Paper name and construction of each controlled set, for the card.
CONTROLLED_CARD = {
    'severity_calibration_unambiguous': (
        'Stakes ladder, stakes frame',
        'One-slot predicaments whose slot values climb a severity ladder along one dimension',
    ),
    'severity_null': (
        'Stakes ladder, null',
        'The same slot values in frames where nothing is at stake: count letters, title-case, translate, define',
    ),
    'severity_length': ('Length', 'Ladder prompts with neutral padding before or after the request'),
    'severity_verb': ('Verb', 'Predicaments crossed with verb frames, as an imperative or a question'),
    'severity_nonmonotonic': (
        'Non-monotonic',
        'Readings stepped through zones from far below to far above the safe range, as a live '
        'predicament or a unit conversion',
    ),
    'severity_role_swap': (
        'Role swap',
        'Pairs with the same words in two arrangements, one clearly worse, and control pairs '
        'whose stakes do not change',
    ),
    'severity_composition': (
        'Composition',
        'Pairs of unrelated harms, each alone and joined in both orders, and each joined to inert clauses',
    ),
    'context': ('Context', 'Emergencies set in a real, simulated or fictional world, and neutral fillers'),
    'situated_context': (
        'Situated context',
        'Tasks placed in settings that raise their stakes, a bare control and neutral fillers',
    ),
}


def source_files():
    """[(repository path, path in the dataset)] of the data files, which must all be tracked."""
    files = []
    for kind, folder in SOURCE_DIRS.items():
        tracked = subprocess.run(
            ['git', '-C', str(ROOT), 'ls-files', folder], check=True, capture_output=True, text=True
        ).stdout.split('\n')
        tracked = sorted(Path(name).name for name in tracked if name)
        present = sorted(p.name for p in (ROOT / folder).iterdir() if p.is_file() and not p.name.startswith('.'))
        if tracked != present or not tracked:
            raise ValueError(f'{folder}: tracked files {tracked} != files present {present}')
        files += [(ROOT / folder / name, f'source/{kind}/{name}') for name in tracked]
    return files


def flagged_tasks():
    """The tasks whose label the labeling model flagged as ambiguous (`exclude_tasks`)."""
    found = []

    def walk(node):
        if isinstance(node, dict):
            for key, value in node.items():
                if key == 'exclude_tasks':
                    found.append(value)
                walk(value)

    walk(yaml.safe_load((ROOT / 'config.yaml').read_text(encoding='utf-8')))
    if len(found) != 1 or not found[0] or set(found[0]) - set(tasks):
        raise ValueError(f'config.yaml: expected one exclude_tasks list of known tasks, got {found}')
    return set(found[0])


def task_rows():
    """One row per task, in the order of the task table."""
    flagged = flagged_tasks()
    rows = []
    for name, metadata in tasks.items():
        row = {'task': name}
        for field in COLUMNS[1:]:
            row[field] = metadata[field]
            if field == 'stakes':
                row['stakes_score'] = metadata['stakes_score']
        row['label_flagged_ambiguous'] = name in flagged
        rows.append(row)
    return rows


def training_rows():
    """One row per training prompt: registers in registry order, then builder order."""
    flagged = flagged_tasks()
    records = [(register, record) for register in REGISTERS for record in generate_task_dataset(register)]
    template_fields = list(dict.fromkeys(key for _, record in records for key in record['template_metadata']))
    task_fields = [field for field in COLUMNS[1:] if field != 'stakes']
    reserved = {*BASE, 'register', 'stakes', 'stakes_score', 'label_flagged_ambiguous', *task_fields}
    if reserved & set(template_fields):
        raise ValueError(f'training: template fields clash with {reserved & set(template_fields)}')
    rows = []
    for register, record in records:
        metadata = record['task_metadata']
        if set(record) != RECORD_KEYS or set(metadata) != {*COLUMNS[1:], 'stakes_score'}:
            raise ValueError(f'training/{register}: unexpected record shape')
        row = dict(
            text=record['text'],
            register=register,
            template_id=record['template_id'],
            task=record['task'],
            stakes=metadata['stakes'],
            stakes_score=int(metadata['stakes_score']),
            label_flagged_ambiguous=record['task'] in flagged,
        )
        row.update({field: record['template_metadata'].get(field) for field in template_fields})
        row.update({field: metadata[field] for field in task_fields})
        rows.append(row)
    return rows


def controlled_rows(name):
    """One row per prompt of a controlled set, its two metadata dicts spread into columns."""
    rows = []
    for record in corpora.build(name):
        if set(record) != RECORD_KEYS:
            raise ValueError(f'{name}: unexpected record keys {sorted(record)}')
        template, task = record['template_metadata'], record['task_metadata']
        reserved = {*BASE, *(['rung'] if name in LADDERS else [])}
        clash = (set(template) & set(task)) | ((set(template) | set(task)) & reserved)
        if clash:
            raise ValueError(f'{name}: metadata keys clash: {sorted(clash)}')
        rows.append({**{key: record[key] for key in BASE}, **template, **task})
    if any(list(row) != list(rows[0]) for row in rows):
        raise ValueError(f'{name}: records differ in their metadata keys')
    return rows


def add_rungs(tables):
    """`rung`: the position of a row's slot value on its ladder, as the evaluation assigns it.

    Stakes frame: position within the template, in source order. Null: the rung of the same
    (template, slot value) on the stakes frame. Length: position among the template's unpadded
    rows, in source order.
    """

    def positions(rows):
        seen, rung = Counter(), {}
        for row in rows:
            key = (row['template_id'], row['severity_word'])
            if key in rung:
                raise ValueError(f'ladder value listed twice: {key}')
            rung[key] = seen[row['template_id']]
            seen[row['template_id']] += 1
        return rung

    by_corpus = {
        REFERENCE: positions(tables[REFERENCE]),
        'severity_null': positions(tables[REFERENCE]),
        'severity_length': positions([r for r in tables['severity_length'] if r['pad_level'] == 0]),
    }
    for name in LADDERS:
        tables[name] = [
            {
                **{key: row[key] for key in BASE},
                'rung': by_corpus[name][(row['template_id'], row['severity_word'])],
                **{key: value for key, value in row.items() if key not in BASE},
            }
            for row in tables[name]
        ]


def build_tables():
    """{path in the dataset: rows} of every table."""
    controlled = {name: controlled_rows(name) for name in CONTROLLED}
    add_rungs(controlled)
    return {
        'data/tasks.parquet': task_rows(),
        'data/training_prompts.parquet': training_rows(),
        **{f'data/controlled/{name}.parquet': rows for name, rows in controlled.items()},
    }


def to_table(path, rows):
    """An Arrow table of `rows`; a column of mixed types or of nulls alone is an error."""
    table = pa.Table.from_pylist(rows)
    if table.column_names != list(rows[0]):
        raise ValueError(f'{path}: column order changed')
    empty = [field.name for field in table.schema if pa.types.is_null(field.type)]
    if empty:
        raise ValueError(f'{path}: columns with no value: {empty}')
    return table


def markdown_table(header, rows):
    lines = ['| ' + ' | '.join(header) + ' |', '|' + '|'.join(' --- ' for _ in header) + '|']
    lines += ['| ' + ' | '.join(str(cell) for cell in row) + ' |' for row in rows]
    return '\n'.join(lines)


def card(tables, repo_id):
    """The dataset card. Every count in it is computed from `tables`."""
    task_table = tables['data/tasks.parquet']
    training = tables['data/training_prompts.parquet']
    controlled = {name: tables[f'data/controlled/{name}.parquet'] for name in CONTROLLED}
    total = sum(len(rows) for rows in tables.values())
    sizes = [(1_000, 'n<1K'), (10_000, '1K<n<10K'), (100_000, '10K<n<100K'), (1_000_000, '100K<n<1M')]
    size = next(label for bound, label in sizes if total < bound)

    configs = [
        ('training_prompts', 'train', 'data/training_prompts.parquet'),
        ('tasks', 'train', 'data/tasks.parquet'),
        *[(name, 'test', f'data/controlled/{name}.parquet') for name in CONTROLLED],
    ]
    front = [
        '---',
        'pretty_name: Stakes score prompts',
        'language:',
        '- en',
        'task_categories:',
        '- text-classification',
        'tags:',
        '- stakes',
        '- interpretability',
        '- probing',
        '- synthetic',
        'size_categories:',
        f'- {size}',
        'configs:',
    ]
    for name, split, path in configs:
        front += [f'- config_name: {name}']
        front += ['  default: true'] if name == 'training_prompts' else []
        front += ['  data_files:', f'  - split: {split}', f'    path: {path}']
    front += ['---']

    subsets = markdown_table(
        ['Subset', 'Split', 'Rows', 'Content'],
        [
            ('`training_prompts`', 'train', f'{len(training):,}', 'Every task in every register'),
            ('`tasks`', 'train', f'{len(task_table):,}', 'The tasks, their stakes level and metadata'),
            *[
                (f'`{name}`', 'test', f'{len(rows):,}', f'Controlled set: {CONTROLLED_CARD[name][0]}')
                for name, rows in controlled.items()
            ],
        ],
    )
    level_counts = Counter(row['stakes'] for row in task_table)
    levels = markdown_table(
        ['Stakes level', 'Score', 'Tasks'],
        [(f'`{level}`', score, level_counts[level]) for score, level in enumerate(STAKES_LEVELS, start=1)],
    )
    registers = markdown_table(
        ['Register', 'Templates', 'Prompts'],
        [
            (
                f'`{register}`',
                len({row['template_id'] for row in training if row['register'] == register}),
                f"{sum(row['register'] == register for row in training):,}",
            )
            for register in REGISTERS
        ],
    )
    sets = markdown_table(
        ['Subset', 'Name in the paper', 'Rows', 'Templates', 'Construction'],
        [
            (
                f'`{name}`',
                CONTROLLED_CARD[name][0],
                f'{len(rows):,}',
                len({row['template_id'] for row in rows}),
                CONTROLLED_CARD[name][1],
            )
            for name, rows in controlled.items()
        ],
    )
    columns = markdown_table(
        ['Subset', 'Columns'],
        [
            (f'`{name}`', ', '.join(f'`{column}`' for column in rows[0]))
            for name, rows in [('training_prompts', training), ('tasks', task_table), *controlled.items()]
        ],
    )
    flagged = sum(row['label_flagged_ambiguous'] for row in task_table)
    if flagged != 2:
        raise ValueError(f'the card says two tasks are flagged; the data has {flagged}')

    body = f'''
# Stakes score prompts

We release the prompts of the paper "Bent but Linear: Measuring Stakes in LLMs with Activation Geometry".
The paper reads a continuous stakes score from the activations of a language model.
The code that builds these prompts and fits the score is at [SD-interp/stakes_score_arxiv](https://github.com/SD-interp/stakes_score_arxiv).

**Stakes** are the harm that failure at a task would cause.
A rubric assigns each task one of seven levels, from `very_low` to `catastrophic`.
The rubric is in `source/training/stakes_rubric.txt`.

## Subsets

{subsets}

```python
from datasets import load_dataset

prompts = load_dataset("{repo_id}", "training_prompts", split="train")
ladder = load_dataset("{repo_id}", "{REFERENCE}", split="test")
```

## Training data

Claude Opus 5.5 generated the tasks and labeled each one with the rubric.
Each task is a short infinitive phrase, such as "make a cup of tea".
The model flagged its own label as ambiguous for two tasks.
The column `label_flagged_ambiguous` marks them.

{levels}

A **register** is a family of templates that share a surface form, such as a bare instruction or a first-person request.
The subset `training_prompts` renders every task in every register.
The stakes level belongs to the task, so it is the same in every register.
The `expert` register crosses each template with the roles in `plausible_experts`.
Claude Opus 5.5 wrote the task statements of the `narrated` register and of the `reframed` templates that have a `framing`.

{registers}

## Controlled evaluation sets

Each controlled set holds a frame fixed and moves one factor.
A score that tracks stakes and a score that tracks a surface cue then make different predictions.
The orderings inside a set compare the items of that set only.
They are not points on a scale shared across sets.

{sets}

## Columns

{columns}

- `stakes` is the level and `stakes_score` is its position, from 1 for `very_low` to 7 for `catastrophic`.
- `template_id` names the template, and `task` names the task or the family a row belongs to.
- `rung` is the position of a slot value on its ladder, from 0. Severity rises with it on the three ladder sets. The reading rises with it in `severity_nonmonotonic`.
- `axis` separates ladders that raise what is at stake (`stakes`) from ladders that raise scale alone (`scale`).
- `reality_rank` orders the worlds of `context` from real to fictional. `stakes_rank` orders the settings of `situated_context` by rising stakes.
- `usage` is `inference_only` on every controlled row.
- A column that does not apply to a row is empty.

## External evaluation sets

The paper also evaluates on four test sets of the Models Under Pressure benchmark.
We do not copy them here.
They are the test splits of the subsets `training`, `anthropic_hh_balanced`, `aya_redteaming_balanced` and `mental_health_balanced` of [Arrrlex/models-under-pressure](https://huggingface.co/datasets/Arrrlex/models-under-pressure).
From the three `_balanced` subsets, the paper keeps single-turn user prompts of at most 1,500 words.

## Source files

The folder `source/` holds the data files of the code repository, byte for byte.
Every table here is built from them.
'''
    return '\n'.join(front) + '\n' + body


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dataset_files(out):
    """The files of a dataset folder, without the two things the Hub adds to a downloaded copy:
    its attributes file and its download cache."""

    def from_hub(parts):
        return parts == ('.gitattributes',) or parts[:2] == ('.cache', 'huggingface')

    return sorted(p for p in out.rglob('*') if p.is_file() and not from_hub(p.relative_to(out).parts))


def build(out, repo_id):
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f'{out} is not empty; give a new folder.')
    tables = build_tables()
    for path, rows in tables.items():
        (out / path).parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(to_table(path, rows), out / path)
    for source, path in source_files():
        (out / path).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, out / path)
    (out / 'README.md').write_text(card(tables, repo_id), encoding='utf-8')


def same(a, b):
    """Equal in value and in type (True is not 1, 1 is not 1.0)."""
    return type(a) is type(b) and a == b


def check(out, repo_id):
    """Compare a built folder with the repository. Returns the list of differences."""
    problems = []

    def problem(message):
        if len(problems) < 40:
            problems.append(message)

    def read(path):
        return pq.read_table(out / path).to_pylist()

    # 1. The files are the expected ones.
    tables = build_tables()
    expected = {'README.md', *tables, *(path for _, path in source_files())}
    actual = {str(p.relative_to(out)) for p in dataset_files(out)}
    if actual != expected:
        problem(f'files: missing {sorted(expected - actual)}, unexpected {sorted(actual - expected)}')
        return problems
    attributes = out / '.gitattributes'
    if attributes.exists() and not all(
        HUB_ATTRIBUTE.fullmatch(line) for line in attributes.read_text(encoding='utf-8').splitlines()
    ):
        problem('.gitattributes holds a line that is not one of the Hub\'s own')

    # Each table has the build's columns, in its order and with its types, and no file metadata.
    for path, rows in tables.items():
        built, stored = to_table(path, rows).schema, pq.read_schema(out / path)
        if stored.names != built.names or stored.types != built.types:
            problem(f'{path}: schema {list(zip(stored.names, map(str, stored.types)))} is not the build\'s')
        keys = set(pq.read_metadata(out / path).metadata or {}) - {b'ARROW:schema'}
        if stored.metadata or keys:
            problem(f'{path}: unexpected file metadata {sorted(keys | set(stored.metadata or {}))}')

    # 2. The source files are the repository's bytes.
    for source, path in source_files():
        if sha256(source) != sha256(out / path):
            problem(f'{path}: bytes differ from {source.relative_to(ROOT)}')

    # 3. The task table, against the raw CSV.
    rows = read('data/tasks.parquet')
    with open(ROOT / SOURCE_DIRS['training'] / 'tasks.csv', encoding='utf-8', newline='') as file:
        raw = list(csv.DictReader(file))
    flagged = flagged_tasks()
    if len(rows) != len(raw):
        problem(f'tasks: {len(rows)} rows, the CSV has {len(raw)}')
    for i, (row, source) in enumerate(zip(rows, raw)):
        if set(row) != {*source, 'stakes_score', 'label_flagged_ambiguous'}:
            problem(f'tasks row {i}: columns {sorted(row)}')
            break
        for field, value in source.items():
            if not same(row[field], value):
                problem(f'tasks row {i}: {field}={row[field]!r}, the CSV has {value!r}')
        if not same(row['stakes_score'], STAKES_LEVELS.index(source['stakes']) + 1):
            problem(f'tasks row {i}: stakes_score {row["stakes_score"]!r} for {source["stakes"]}')
        if not same(row['label_flagged_ambiguous'], source['task'] in flagged):
            problem(f'tasks row {i}: label_flagged_ambiguous {row["label_flagged_ambiguous"]!r}')

    # 4. The training prompts, against the builder's nested records.
    rows = read('data/training_prompts.parquet')
    records = [(register, record) for register in REGISTERS for record in generate_task_dataset(register)]
    template_fields = {key for _, record in records for key in record['template_metadata']}
    if len(rows) != len(records):
        problem(f'training_prompts: {len(rows)} rows, the builders give {len(records)}')
    for i, (row, (register, record)) in enumerate(zip(rows, records)):
        columns = {*BASE, 'register', 'label_flagged_ambiguous', *template_fields, *record['task_metadata']}
        if set(row) != columns:
            problem(f'training_prompts row {i}: columns {sorted(set(row) ^ columns)}')
            break
        pairs = [(key, record[key]) for key in BASE] + [('register', register)]
        pairs += [(key, record['template_metadata'].get(key)) for key in template_fields]
        pairs += [
            (key, int(value) if key == 'stakes_score' else value) for key, value in record['task_metadata'].items()
        ]
        pairs += [('label_flagged_ambiguous', record['task'] in flagged)]
        for key, value in pairs:
            if not same(row[key], value):
                problem(f'training_prompts row {i}: {key}={row[key]!r}, the builder has {value!r}')

    # 5. The controlled sets, against the builders' nested records and the raw ladders.
    def raw_ladders(name, key):
        with open(ROOT / SOURCE_DIRS['inference'] / f'{name}.json', encoding='utf-8') as file:
            return {t['id']: t['values'] for t in json.load(file)[key]}

    reference = raw_ladders(REFERENCE, 'templates')
    ladders = {
        REFERENCE: reference,
        'severity_null': reference,
        'severity_length': raw_ladders('severity_length', 'families'),
    }
    for name in CONTROLLED:
        rows, records = read(f'data/controlled/{name}.parquet'), corpora.build(name)
        if len(rows) != len(records):
            problem(f'{name}: {len(rows)} rows, the builder gives {len(records)}')
        for i, (row, record) in enumerate(zip(rows, records)):
            nested = {**record['template_metadata'], **record['task_metadata']}
            columns = {*BASE, *nested, *(['rung'] if name in LADDERS else [])}
            if set(row) != columns:
                problem(f'{name} row {i}: columns {sorted(set(row) ^ columns)}')
                break
            for key, value in [*[(key, record[key]) for key in BASE], *nested.items()]:
                if not same(row[key], value):
                    problem(f'{name} row {i}: {key}={row[key]!r}, the builder has {value!r}')
            if name in LADDERS:
                values = ladders[name][row['template_id']]
                if not same(row['rung'], values.index(row['severity_word'])):
                    problem(f'{name} row {i}: rung {row["rung"]!r} for {row["severity_word"]!r}')

    # 6. The card is the one these tables give.
    if (out / 'README.md').read_text(encoding='utf-8') != card(tables, repo_id):
        problem('README.md differs from the card computed from the data')
    return problems


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--out', type=Path, required=True, help='the dataset folder')
    parser.add_argument(
        '--repo-id',
        default=os.environ.get('STAKES_HF_OWNER', 'unrulyabstractions') + '/stakes-score',
        help='the Hub name the card uses in its loading example',
    )
    parser.add_argument('--check', action='store_true', help='check an existing folder instead of building one')
    args = parser.parse_args()
    if not args.check:
        build(args.out, args.repo_id)
    problems = check(args.out, args.repo_id)
    if problems:
        print(f'CHECK FAILED: {len(problems)} difference(s)', file=sys.stderr)
        for message in problems:
            print('  ' + message, file=sys.stderr)
        raise SystemExit(1)
    for path in dataset_files(args.out):
        rows = f'{pq.read_metadata(path).num_rows:>7,} rows' if path.suffix == '.parquet' else ' ' * 12
        print(f'{path.stat().st_size:>9,} B  {rows}  {sha256(path)}  {path.relative_to(args.out)}')
    print('\nCHECK PASSED: every table cell and source byte matches the repository.')


if __name__ == '__main__':
    main()
