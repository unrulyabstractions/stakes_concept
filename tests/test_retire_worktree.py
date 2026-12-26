"""scripts/retire_worktree.py on a scratch repository: nothing that only the worktree holds is lost."""

import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parent.parent / 'scripts/retire_worktree.py'


def git(where, *args):
    subprocess.run(['git', '-C', str(where), *args], check=True, capture_output=True)


def retire(repo, *args):
    return subprocess.run([sys.executable, str(SCRIPT), '--repo', str(repo), *args], capture_output=True, text=True)


@pytest.fixture
def repo(tmp_path):
    main = tmp_path / 'repo'
    main.mkdir()
    git(main, 'init', '-q', '-b', 'main')
    git(main, 'config', 'user.email', 'test@example.invalid')
    git(main, 'config', 'user.name', 'test')
    (main / '.gitignore').write_text('out/\nworktree/\n')
    (main / 'code.py').write_text('x = 1\n')
    git(main, 'add', '.')
    git(main, 'commit', '-q', '-m', 'first')
    (main / 'out/llm_cache/aa').mkdir(parents=True)
    (main / 'out/llm_cache/aa/shared.json').write_text('main reply')
    (main / 'out/table.csv').write_text('a,b\n1,2\n')
    (main / 'out/kept').mkdir()
    (main / 'out/kept/result.csv').write_text('only in main\n')
    git(main, 'worktree', 'add', '-q', 'worktree/side', '-b', 'side')
    side = main / 'worktree/side'
    (side / 'out/llm_cache/aa').mkdir(parents=True)
    (side / 'out/llm_cache/aa/shared.json').write_text('another reply')  # same request, other reply
    (side / 'out/llm_cache/aa/new.json').write_text('paid reply')  # the main cache lacks it
    (side / 'out/table.csv').write_text('a,b\n1,2\n')  # the same content as the main checkout
    (side / 'out/run.csv').write_text('only here\n')
    (side / 'notes.md').write_text('untracked note\n')
    (side / 'linked').symlink_to(main / 'out/kept')
    (side / '.venv/lib').mkdir(parents=True)
    (side / '.venv/lib/pkg.py').write_text('rebuilt\n')
    return main


def test_moves_what_only_the_worktree_holds_and_removes_it(repo):
    done = retire(repo, 'side')
    assert done.returncode == 0, done.stderr
    assert not (repo / 'worktree/side').exists()
    archive = repo / 'out/worktree_archive/side'
    assert (archive / 'out/run.csv').read_text() == 'only here\n'
    assert (archive / 'notes.md').read_text() == 'untracked note\n'
    assert (archive / 'out/llm_cache/aa/shared.json').read_text() == 'another reply'
    assert (repo / 'out/llm_cache/aa/shared.json').read_text() == 'main reply'
    assert (repo / 'out/llm_cache/aa/new.json').read_text() == 'paid reply'
    assert not (archive / 'out/table.csv').exists()  # the main checkout holds it
    assert not (archive / '.venv').exists()
    assert (repo / 'out/kept/result.csv').read_text() == 'only in main\n'  # the link's target is untouched
    moved = (repo / 'out/worktree_archive/side.moved.tsv').read_text().splitlines()
    assert len(moved) == 4
    branches = subprocess.run(['git', '-C', str(repo), 'branch', '--list', 'side'], capture_output=True, text=True)
    assert 'side' in branches.stdout


def test_dry_run_moves_nothing(repo):
    done = retire(repo, 'side', '--dry-run')
    assert done.returncode == 0 and '4 files of its own (1 new cache entries), 1 symlinks' in done.stdout
    assert (repo / 'worktree/side/out/run.csv').is_file()
    assert not (repo / 'out/worktree_archive').exists()


def test_refuses_uncommitted_changes_to_tracked_files(repo):
    (repo / 'worktree/side/code.py').write_text('x = 2\n')
    done = retire(repo, 'side')
    assert done.returncode != 0 and 'uncommitted changes' in done.stderr
    assert (repo / 'worktree/side/out/run.csv').is_file()
    assert not (repo / 'out/worktree_archive').exists()


def test_refuses_a_folder_that_is_not_a_worktree(repo):
    (repo / 'worktree/other').mkdir()
    done = retire(repo, 'other')
    assert done.returncode != 0 and 'not a worktree' in done.stderr


def test_refuses_to_overwrite_an_archived_file(repo):
    target = repo / 'out/worktree_archive/side/out/run.csv'
    target.parent.mkdir(parents=True)
    target.write_text('an earlier archive\n')
    done = retire(repo, 'side')
    assert done.returncode != 0 and 'exists' in done.stderr
    assert target.read_text() == 'an earlier archive\n'
    assert (repo / 'worktree/side').is_dir()
