"""The restricted upload holds back credentials and banned files, and never gives one path to two contents."""

import gzip
import sys
from pathlib import Path

import pytest

pytest.importorskip('huggingface_hub')
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'scripts'))
import upload_restricted as up

FAKE = 'hf_' + 'a1B2' * 9


def test_scan_finds_a_credential_in_every_container(tmp_path):
    pd = pytest.importorskip('pandas')
    torch = pytest.importorskip('torch')
    (tmp_path / 'a.jsonl').write_text('{"x": "%s"}' % FAKE)
    with gzip.open(tmp_path / 'b.jsonl.gz', 'wt') as f:
        f.write(FAKE)
    frame = pd.DataFrame({'c': [[{'content': 'plain'}], [{'content': 'my key ' + FAKE}]]})
    frame.to_parquet(tmp_path / 'c.parquet')
    frame.to_pickle(tmp_path / 'd.pkl')
    torch.save({'records': [{'text': FAKE}], 'x': torch.zeros(3)}, tmp_path / 'e.pt')
    for p in sorted(tmp_path.iterdir()):
        *_, verdict, detail = up.scan_file(str(p))
        assert verdict == 'credential', p.name
        assert FAKE not in detail
    (tmp_path / 'clean.jsonl').write_text('{"x": "nothing"}')
    assert up.scan_file(str(tmp_path / 'clean.jsonl'))[3] == 'clear'
    (tmp_path / 'broken.parquet').write_text('no')
    assert up.scan_file(str(tmp_path / 'broken.parquet'))[3] == 'unreadable'


@pytest.mark.parametrize(
    'path',
    ['out/human_ratings/a.csv', 'out/llm_cache/x.json', 'a/.env', 'a/.env.example', 'a/run.log', 'a/id_rsa', 'a/x.tmp'],
)
def test_banned(path):
    assert up.banned([path], set())
    assert up.banned(['out/fine.csv', path], set())


def test_allowed_names():
    assert not up.banned(['out/ablations/permutation/M/prep.pkl'], set())
    assert up.banned(['a.py'], {'a.py'})


def test_places(monkeypatch, tmp_path):
    monkeypatch.setattr(up.hub, 'MAIN', tmp_path)
    box = 'out/boxes/{}/files/workspace/stakes/out/x.jsonl'
    rows = [{'_paths': [box.format(b)], 'sha256': s} for b, s in (('b1', 'A'), ('b2', 'B'), ('b3', 'A'))]
    rows.append({'_paths': ['out/y.pt', box.format('b4').replace('x.jsonl', 'y.pt')], 'sha256': 'C'})
    up.assign(rows)
    assert [r['hub_path'] for r in rows] == [
        'restricted/out/x.jsonl',
        'restricted/' + box.format('b2'),
        'restricted/out/x.jsonl',
        'restricted/out/y.pt',
    ]
    assert rows[3]['repo'] == up.hub.ACT_REPO and rows[0]['repo'] == up.hub.SMALL_REPO


def test_fast_patterns_find_what_the_reference_pattern_finds():
    value = 'aB3' * 12
    hits = [
        'hf_' + value, 'sk-ant-' + value, 'sk-' + value, 'AKIA' + 'A1' * 8, 'ghp_' + value, 'ghs_' + value,
        'github_pat_' + value, 'rpa_' + 'A1' * 16, 'AIza' + value, 'xoxb-' + value, '-----BEGIN RSA ' + 'PRIVATE KEY',
        'https://mainnet.infura.io/v3/' + 'a1' * 16, 'API_KEY = "' + value, "Token': '" + value, 'apikey:' + value, 'PASSWORD=' + value, 'client_secret": "' + value,
    ]  # fmt: skip
    misses = ['token: ' + 'a' * 40, 'token = short1', 'sk-short', 'hf_model_name', 'secret ' + value, 'key: ' + value]
    for text in hits + misses:
        data, found = f'some words {text} and more'.encode(), up.Counter()
        up.search(data, found)
        assert bool(found) == bool(up.CREDENTIAL.search(data)) == (text in hits), text


def test_listed_files_must_be_held_back_by_the_open_upload(monkeypatch, tmp_path):
    monkeypatch.setattr(up.hub, 'MAIN', tmp_path)
    for rel in ('out/behavior/evals/e8_first/unsteered/M.jsonl', 'out/behavior/evals/e8_pressure/unsteered/M.jsonl'):
        (tmp_path / rel).parent.mkdir(parents=True)
        (tmp_path / rel).write_text('{"x": 1}\n')
    listing = tmp_path / 'list.txt'
    listing.write_text('out/behavior/evals/e8_first/unsteered/M.jsonl\n\nout/behavior/evals/e8_first/unsteered/M.jsonl\n')
    rows = up.listed_rows(listing)
    assert [r['paths'] for r in rows] == ['out/behavior/evals/e8_first/unsteered/M.jsonl']
    assert rows[0]['reason'] in up.CLASSES and rows[0]['bytes'] == '9'
    for bad in ('out/behavior/evals/e8_pressure/unsteered/M.jsonl', 'out/missing.jsonl', '../x.jsonl', ''):
        listing.write_text(bad + '\n')
        with pytest.raises(SystemExit):
            up.listed_rows(listing)
    other = 'out/behavior/evals/e8_pressure/unsteered/M.jsonl'
    table = tmp_path / 'check.tsv'
    sha = up.hub.digests(tmp_path / other)[1]
    listing.write_text(str(tmp_path / other) + '\n')
    for verdict, digest, accepted in (('external', sha, True), ('clear', sha, False), ('external', 'f' * 64, False)):
        table.write_text(f'path\tsha256\tverdict\n{other}\t{digest}\t{verdict}\n')
        if accepted:
            assert [(r['paths'], r['reason']) for r in up.listed_rows(listing, table)] == [(other, up.CLASSES[4])]
        else:
            with pytest.raises(SystemExit):
                up.listed_rows(listing, table)


def test_a_reviewed_string_passes_and_every_other_string_still_holds_the_file(monkeypatch, tmp_path):
    listing = tmp_path / 'list.txt'
    quoted = tmp_path / 'quoted.jsonl'
    quoted.write_text('{"text": "a user pasted: api_key = %s into the chat"}' % ('a1' * 20))
    listing.write_text(f'{quoted}\n')
    assert up.scan_file(str(quoted))[3] == 'credential'
    monkeypatch.setattr(up, 'SEEN', None)
    assert up.matches(listing, tmp_path) == 0
    rows = up.read(tmp_path / 'matches.tsv')
    assert len(rows) == 1 and rows[0]['kind'].startswith('key, token') and 'a user pasted' in rows[0]['before']
    assert 'a1a1' not in (tmp_path / 'matches.tsv').read_text()  # the string itself is never written
    monkeypatch.setattr(up, 'SEEN', None)
    table = tmp_path / 'reviewed.tsv'
    table.write_text('match_sha256\tkind\n%s\t%s\n' % (rows[0]['match_sha256'], rows[0]['kind']))
    monkeypatch.setattr(up, 'REVIEWED', up.reviewed(table))
    assert up.scan_file(str(quoted))[3] == 'clear'
    other = tmp_path / 'other.jsonl'
    other.write_text(quoted.read_text() + FAKE)  # one reviewed string and one that nobody read
    assert up.scan_file(str(other))[3] == 'credential'
    monkeypatch.setenv('SOME_API_KEY', 'b2' * 20)
    up.own_secrets.cache_clear()
    mine = tmp_path / 'mine.jsonl'
    mine.write_text('api_key = ' + 'b2' * 20)
    monkeypatch.setattr(up, 'SEEN', None)
    listing.write_text(f'{mine}\n')
    assert up.matches(listing, tmp_path) == 0
    digests = frozenset(r['match_sha256'] for r in up.read(tmp_path / 'matches.tsv'))
    monkeypatch.setattr(up, 'SEEN', None)
    monkeypatch.setattr(up, 'REVIEWED', digests)
    verdict, detail = up.scan_file(str(mine))[3:]
    up.own_secrets.cache_clear()
    assert verdict == 'credential' and 'a secret of this machine' in detail  # never passed, even when listed
    assert up.reviewed(tmp_path / 'absent.tsv') == frozenset()


def test_upload_replaces_a_changed_result_file_but_never_an_activation_file(monkeypatch, tmp_path):
    monkeypatch.setattr(up.hub, 'MAIN', tmp_path)
    sent = {}
    monkeypatch.setattr(up.hub, 'upload', lambda repo, new, *a: sent.setdefault(repo, sorted(new)) is not None)
    monkeypatch.setattr(up.hub, 'verify', lambda *a: True)
    readme = {'restricted/README.md': (1, 'x')}

    def plan(repo, name):
        f = tmp_path / 'out' / name
        f.parent.mkdir(exist_ok=True)
        f.write_text('new content')
        s, key = f.lstat(), f'restricted/out/{name}'
        row = dict(inode=s.st_ino, bytes=s.st_size, mtime_ns=s.st_mtime_ns, sha256=up.hub.digests(f)[1], repo=repo)
        up.write(tmp_path / 'plan_restricted.tsv', up.PLAN, [row | {'hub_path': key, 'paths': f'out/{name}'}])
        monkeypatch.setattr(up.hub, 'remote_files', lambda r: readme | ({key: (3, 'old')} if r == repo else {}))
        return key

    key = plan(up.hub.SMALL_REPO, 'verdicts.jsonl')
    assert up.upload(tmp_path) == 0 and sent == {up.hub.SMALL_REPO: [key]}
    plan(up.hub.ACT_REPO, 'x.pt')
    with pytest.raises(SystemExit, match='would be replaced'):
        up.upload(tmp_path)
    assert up.hub.ACT_REPO not in sent
