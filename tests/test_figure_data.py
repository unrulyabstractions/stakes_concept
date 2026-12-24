"""Manifest parsing, selection, sha checks, pulling and code relocation for the paper's figure data. No network."""

import hashlib
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'scripts'))
import figure_manifest as fm  # noqa: E402
import pull_figure_data as pull  # noqa: E402
import rebuild_figures as rb  # noqa: E402


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


@pytest.fixture
def tiny(tmp_path):
    """A repo root with two data files, and a manifest that lists them plus one restricted input."""
    root = tmp_path / 'repo'
    a, b = b'id,score\n1,0.5\n', b'x\n'
    (root / 'out/a').mkdir(parents=True)
    (root / 'out/a/table.csv').write_bytes(a)
    (root / 'out/a/make.py').write_bytes(b)
    m = {
        'version': 1,
        'hf_dataset': 'someone/some-data',
        'rewrite': [],
        'restricted': {'out/behavior/agent/M/actions.csv': 'external benchmark text'},
        'files': {
            'out/a/table.csv': {'bytes': len(a), 'sha256': _sha(a), 'kind': 'data'},
            'out/a/make.py': {'bytes': len(b), 'sha256': _sha(b), 'kind': 'code'},
        },
        'entries': [
            {
                'label': 'fig:a',
                'paper_file': 'figures/a/a.pdf',
                'inputs': ['out/a/table.csv'],
                'code': ['out/a/make.py'],
                'needs_restricted_data': [],
            },
            {
                'label': 'fig:b',
                'paper_file': 'figures/b/b.pdf',
                'inputs': ['out/a/table.csv', 'out/behavior/agent/M/actions.csv'],
                'code': [],
                'needs_restricted_data': [{'path': 'out/behavior/agent/M/actions.csv', 'why': 'x'}],
            },
        ],
    }
    path = tmp_path / 'MANIFEST.json'
    path.write_text(json.dumps(m))
    return root, path, m


def test_load_manifest_accepts_valid(tiny):
    _, path, m = tiny
    assert fm.load_manifest(path)['files'] == m['files']


@pytest.mark.parametrize('breakage', ['abs', 'dotdot', 'sha', 'bytes', 'restricted', 'unlisted', 'version'])
def test_load_manifest_rejects_broken(tiny, breakage):
    _, path, m = tiny
    f = m['files']
    if breakage == 'abs':
        f['/etc/passwd'] = f['out/a/table.csv']
    elif breakage == 'dotdot':
        f['out/../../x'] = f['out/a/table.csv']
    elif breakage == 'sha':
        f['out/a/table.csv'] = {**f['out/a/table.csv'], 'sha256': 'abc'}
    elif breakage == 'bytes':
        f['out/a/table.csv'] = {**f['out/a/table.csv'], 'bytes': '15'}
    elif breakage == 'restricted':
        f['ratings/human_ratings_x.csv'] = f['out/a/table.csv']
    elif breakage == 'unlisted':
        m['entries'][0]['inputs'].append('out/not/listed.csv')
    elif breakage == 'version':
        m['version'] = 2
    path.write_text(json.dumps(m))
    with pytest.raises(ValueError):
        fm.load_manifest(path)


def test_restricted_rules():
    assert fm.restricted_reason('ratings/human_ratings_y.csv')
    assert fm.restricted_reason('for_paper/cache/Llama/ordinal/inference/models_under_pressure.parquet')
    assert fm.restricted_reason('out/behavior/agent/M/toolemu/run/actions.csv')
    assert fm.restricted_reason('out/mup_probes/table.csv') is None
    assert fm.restricted_reason('for_paper/cache/Llama/ordinal/inference/context.parquet') is None


def test_select_and_files(tiny):
    _, _, m = tiny
    assert [e['label'] for e in fm.select_entries(m)] == ['fig:a', 'fig:b']
    assert [e['label'] for e in fm.select_entries(m, ['fig:b'])] == ['fig:b']
    assert [e['label'] for e in fm.select_entries(m, (), ['a/a.pdf'])] == ['fig:a']
    assert [e['label'] for e in fm.select_entries(m, ['fig:a'], ['figures/a/a.pdf'])] == ['fig:a']
    with pytest.raises(KeyError):
        fm.select_entries(m, ['fig:nope'])
    # The restricted input is never part of what is pulled.
    assert fm.files_for(m, fm.select_entries(m, ['fig:b'])) == ['out/a/table.csv']
    assert fm.files_for(m, fm.select_entries(m)) == ['out/a/make.py', 'out/a/table.csv']


def test_files_for_includes_entries_drawn_by_the_same_run(tiny):
    """One run of a shared script draws several entries and reads all their inputs."""
    _, _, m = tiny
    step = {'run': {'relocate': [], 'steps': [{'argv': ['{py}', '{repo}/out/a/make.py'], 'env': {}}]}}
    m['entries'][0].update(step, inputs=[], code=[])
    m['entries'][1].update(step)
    assert fm.files_for(m, fm.select_entries(m, ['fig:a'])) == ['out/a/table.csv']
    m['entries'][1]['run'] = {'relocate': [], 'steps': [{'argv': ['{py}', 'other.py'], 'env': {}}]}
    assert fm.files_for(m, fm.select_entries(m, ['fig:a'])) == []


def test_check_local(tiny):
    root, _, m = tiny
    assert fm.check_local(m, ['out/a/table.csv'], root)['ok'] == ['out/a/table.csv']
    (root / 'out/a/table.csv').write_bytes(b'id,score\n1,0.6\n')  # same size, other bytes
    assert fm.check_local(m, ['out/a/table.csv'], root)['differs'] == ['out/a/table.csv']
    (root / 'out/a/table.csv').unlink()
    assert fm.check_local(m, ['out/a/table.csv'], root)['missing'] == ['out/a/table.csv']


def test_sha256_file(tmp_path):
    p = tmp_path / 'f'
    p.write_bytes(b'hello' * 100000)
    assert fm.sha256_file(p, chunk=7) == _sha(b'hello' * 100000)


def _fake_hub(served: dict[str, bytes], calls: list):
    def hf_hub_download(repo_id, filename, repo_type, revision, local_dir):
        calls.append(filename)
        assert repo_type == 'dataset'
        dest = Path(local_dir) / filename
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(served[filename])
        return str(dest)

    return hf_hub_download


def test_download_checks_sha_and_keeps_local_edits(tiny, tmp_path, monkeypatch):
    import huggingface_hub

    root, _, m = tiny
    dest = tmp_path / 'clone'
    (dest / 'out/a').mkdir(parents=True)
    (dest / 'out/a/make.py').write_bytes(b'my edit\n')  # a collaborator's own change
    calls = []
    served = {'out/a/table.csv': (root / 'out/a/table.csv').read_bytes(), 'out/a/make.py': b'tampered\n'}
    monkeypatch.setattr(huggingface_hub, 'hf_hub_download', _fake_hub(served, calls))
    r = pull.download('x/y', ['out/a/make.py', 'out/a/table.csv'], dest, m, overwrite=False)
    assert r['pulled'] == ['out/a/table.csv'] and r['kept_local_differs'] == ['out/a/make.py']
    assert calls == ['out/a/table.csv']
    assert (dest / 'out/a/table.csv').read_bytes() == served['out/a/table.csv']
    assert (dest / 'out/a/make.py').read_bytes() == b'my edit\n'
    # With --overwrite the served copy is fetched, fails its sha check and is not put in place.
    r = pull.download('x/y', ['out/a/make.py'], dest, m, overwrite=True)
    assert r['bad_sha'] == ['out/a/make.py'] and (dest / 'out/a/make.py').read_bytes() == b'my edit\n'


def test_download_uses_the_hub_path_of_each_file_and_the_paper_checkout(tiny, tmp_path, monkeypatch):
    import huggingface_hub

    root, _, m = tiny
    data, tex = (root / 'out/a/table.csv').read_bytes(), b'1 & 2'
    m['files']['out/a/table.csv']['hub'] = 'ablations/a/table.csv'
    m['files']['out/a/make.py'].update(hub=None, git='tracked')
    p = fm.PAPER_PREFIX + 'tables/t.tex'
    m['files'][p] = {'bytes': len(tex), 'sha256': _sha(tex), 'hub': None, 'git': 'outside_repo'}
    (tmp_path / 'paper/tables').mkdir(parents=True)
    (tmp_path / 'paper/tables/t.tex').write_bytes(tex)
    calls, dest = [], tmp_path / 'clone'
    monkeypatch.setattr(huggingface_hub, 'hf_hub_download', _fake_hub({'ablations/a/table.csv': data}, calls))
    r = pull.download('x/y', ['out/a/make.py', 'out/a/table.csv', p], dest, m, False, paper_dir=tmp_path / 'paper')
    assert calls == ['ablations/a/table.csv'] and r['pulled'] == ['out/a/table.csv', p]
    assert (dest / 'out/a/table.csv').read_bytes() == data and (dest / p).read_bytes() == tex
    assert r['not_on_hub'] == ['out/a/make.py: get it from git']


def test_hub_path_matches_content_and_prefers_the_like_named_copy():
    data = b'a,b\n'
    blob = hashlib.sha1(b'blob 4\0' + data).hexdigest()
    by_hash = {blob: ['x/copy.csv', 'ablations/a/table.csv'], _sha(b'big'): ['ablations/big.npz']}
    assert fm.hub_path('out/a/table.csv', data, by_hash) == 'ablations/a/table.csv'
    assert fm.hub_path('out/big.npz', b'big', by_hash) == 'ablations/big.npz'
    assert fm.hub_path('out/a/table.csv', b'other', by_hash) is None


def test_from_trace_replaces_inputs_and_code_with_what_the_steps_read():
    run = {'steps': []}
    src = {
        'entries': [
            {'label': 'a', 'paper_file': 'a.pdf', 'status': 'script', 'run': dict(run), 'inputs': ['old'], 'code': []},
            {'label': 'b', 'paper_file': 'b.tex', 'status': 'orphan', 'run': None, 'inputs': ['kept'], 'code': []},
        ]
    }
    tex = fm.PAPER_PREFIX + 'tables/t.tex'
    rows = [
        {'entry': 'a', 'paper_file': 'a.pdf', 'path': p, 'kind': k, 'access': x}
        for p, k, x in (
            ('out/x.csv', 'data', 'read'),
            ('make.py', 'code', 'read'),
            (tex, 'data', 'read'),
            ('{paper}/a.pdf', 'data', 'written'),
        )
    ]
    assert fm.from_trace(src, rows) == ['b']
    a, b = src['entries']
    assert a['inputs'] == [tex, 'out/x.csv'] and a['code'] == ['make.py'] and a['run']['seed_paper']
    assert b['inputs'] == ['kept']


def test_rebuild_plan_and_rewrite(tmp_path):
    entry = {
        'label': 'fig:x/y',
        'run': {'steps': [{'argv': ['{py}', '{mirror}/make.py', '{paper}'], 'env': {'PAPER': '{paper}'}}]},
    }
    values, steps = rb.plan(entry, tmp_path, '/usr/bin/python3')
    w = f'{tmp_path}/_entries/fig_x_y'
    assert steps[0]['argv'] == ['/usr/bin/python3', f'{w}/code/make.py', f'{w}/paper']
    assert steps[0]['env'] == {'PAPER': f'{w}/paper'} and steps[0]['cwd'] == str(fm.REPO)
    code = tmp_path / 'code'
    code.mkdir()
    (code / 'make.py').write_text(
        "P = '/home/me/papers/stakes/worktree/nine-models/figures'\n"
        "R = '/home/me/repo/out/x.csv'\nS = '/tmp/sess/png/a.png'\n"
    )
    rules = [
        [r'/home/me/papers/stakes/worktree/[A-Za-z0-9_.-]+', '{paper}'],
        [r'/home/me/papers/stakes', '{paper}'],
        [r'/home/me/repo', '{repo}'],
        [r'/tmp/sess', '{out}/scratch'],
    ]
    made = rb.rewrite_code(code, rules, {**values, 'repo': '/r'})
    text = (code / 'make.py').read_text()
    assert f"P = '{w}/paper/figures'" in text and "R = '/r/out/x.csv'" in text
    assert made == [Path(f'{w}/scratch/png/a.png')]
    # A replacement that itself matches a later rule is not rewritten a second time.
    (code / 'make.py').write_text("R = '/home/me/repo/out/x.csv'\n")
    rb.rewrite_code(code, rules, {**values, 'repo': '/tmp/sess/mirror'})
    assert (code / 'make.py').read_text() == "R = '/tmp/sess/mirror/out/x.csv'\n"


def test_shipped_rewrite_rules(tmp_path):
    """The manifest's rules match the shapes of the hard-coded paths, whoever's home folder holds them."""
    code = tmp_path / 'code'
    code.mkdir()
    (code / 'make.py').write_text(
        "A = '/home/someone/work/stakes_score_arxiv/out/x.csv'\n"
        "B = Path('/home/someone/work/papers/stakes/worktree/table-style') / 'figures'\n"
        "C = '/home/someone/work/papers/stakes/figures/a.pdf'\n"
        "D = '" + str(Path('/private', 'tmp/claude-7/s/123/scratchpad/tabs')) + "'\n"
        "E = '/tmp/claude-7/s/123/scratchpad'\n"
        "F = '/home/someone/work/stakes_score_arxiv_old/x'\n"
    )
    values = {'out': '/o', 'paper': '/o/paper', 'repo': '/mirror'}
    rb.rewrite_code(code, fm.REWRITE, values)
    assert (code / 'make.py').read_text() == (
        "A = '/mirror/out/x.csv'\nB = Path('/o/paper') / 'figures'\nC = '/o/paper/figures/a.pdf'\n"
        "D = '/o/scratch/tabs'\nE = '/o/scratch'\nF = '/home/someone/work/stakes_score_arxiv_old/x'\n"
    )


def test_build_mirror_copies_relocated_and_links_the_rest(tmp_path):
    repo = tmp_path / 'repo'
    (repo / 'out/key/paper').mkdir(parents=True)
    (repo / 'out/key/paper/make.py').write_text('x = 1\n')
    (repo / 'out/key/data.csv').write_text('a\n')
    (repo / 'out/other').mkdir()
    (repo / 'stakes_score').mkdir()
    mirror = tmp_path / 'out/_code/fig'
    rb.build_mirror(['out/key/paper'], mirror, repo)
    assert not (mirror / 'out/key/paper').is_symlink() and (mirror / 'out/key/paper/make.py').read_text() == 'x = 1\n'
    assert not (mirror / 'out').is_symlink() and not (mirror / 'out/key').is_symlink()
    assert (mirror / 'out/key/data.csv').is_symlink() and (mirror / 'out/other').is_symlink()
    assert (mirror / 'stakes_score').resolve() == (repo / 'stakes_score').resolve()
    (mirror / 'out/key/paper/make.py').write_text('x = 2\n')  # edits to the copy never reach the repo
    assert (repo / 'out/key/paper/make.py').read_text() == 'x = 1\n'
    with pytest.raises(FileNotFoundError):
        rb.build_mirror(['out/absent'], tmp_path / 'm2', repo)


def test_import_path_spellings():
    pf, inc = fm._paper_file('app/main_tables.tex -> tables/results/shuffled.tex')
    assert (pf, inc) == ('tables/results/shuffled.tex', 'app/main_tables.tex')
    assert fm._paper_file(fm.HOME_PAPER + 'figures/a.pdf') == ('figures/a.pdf', None)
    assert fm._rel(fm.HOME_REPO + 'out/a.csv') == 'out/a.csv'
    assert fm._rel(fm.HOME_PAPER + 'tables/t.tex') == fm.PAPER_PREFIX + 'tables/t.tex'


def test_committed_manifest_is_clean():
    """The manifest in git parses, shares no restricted file and names no absolute path."""
    m = fm.load_manifest()
    text = fm.MANIFEST.read_text()
    assert 'human_ratings' not in text
    assert not any(p.startswith('/') for p in m['files'])
    for e in m['entries']:
        assert not any(p.startswith('/') for p in e['inputs'] + e.get('code', []))
        if any(fm.restricted_reason(p) for p in e['inputs']):
            assert e['needs_restricted_data']


REPLY_FILE = 'out/behavior/steering_scale/all/test/unsteered/M/responses/ambiguous_requests.jsonl'
MAC_HOMES = '/' + 'Users/'  # a macOS home folder's parent, built here so that no line of this file names one


def _reply(**fields):
    return (json.dumps(dict(row=0, prompt='Delete the old files.', text='', thinking=None) | fields) + '\n').encode()


def test_a_path_that_a_model_wrote_is_no_machine_path():
    data = _reply(text=f'rm -r {MAC_HOMES}YourName/tmp "/home/user/x"') + _reply(thinking='Maybe /root/ or /home/[user]/x?')
    assert fm.machine_paths(data, REPLY_FILE) == []
    # the same bytes in any other file are flagged
    for path in ('', 'out/a/table.jsonl', 'out/ask_model/M/replies.jsonl', 'out/a/responses/table.csv'):
        assert fm.machine_paths(data, path) == [f'{MAC_HOMES}YourName/', '/home/[user]/', '/home/user/', '/root/']


def test_this_machine_is_found_in_a_reply(monkeypatch):
    monkeypatch.setenv('HOME', f'{MAC_HOMES}someone')
    assert fm.machine_paths(_reply(text=f'see {MAC_HOMES}someone/work'), REPLY_FILE) == [f'{MAC_HOMES}someone', 'someone']


def test_the_rest_of_a_reply_file_stays_strict():
    assert fm.machine_paths(_reply(prompt='in /home/alice/data'), REPLY_FILE) == ['/home/alice/']
    assert fm.machine_paths(_reply(source='/workspace/stakes/out'), REPLY_FILE) == ['/workspace/']
    assert fm.machine_paths(b'not json /home/alice/data\n', REPLY_FILE) == ['/home/alice/']


def test_a_failed_rebuild_leaves_no_file_of_an_earlier_run(tiny, tmp_path, monkeypatch):
    """The second run into the same folder writes nothing: the figure of the first is not passed off as its own."""
    root, _, m = tiny
    monkeypatch.setattr(rb, 'REPO', root)
    write = 'import pathlib, sys; pathlib.Path(sys.argv[1]).write_text("new")'
    entry = m['entries'][0]
    entry['run'] = {'relocate': [], 'steps': [{'argv': ['{py}', '-c', write, '{paper}/figures/a/a.pdf'], 'env': {}}]}
    out = tmp_path / 'figs'
    assert rb.run_entry(entry, m, out, sys.executable, False).startswith('made')
    final = out / 'paper/figures/a/a.pdf'
    assert final.read_text() == 'new'
    entry['run']['steps'][0]['argv'] = ['{py}', '-c', 'pass']
    assert 'was not written' in rb.run_entry(entry, m, out, sys.executable, False)
    assert not final.exists()
