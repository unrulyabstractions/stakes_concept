"""docs/FIGURES.md is written from paper_data/MANIFEST.json and stays in step with it. No network."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'scripts'))
import figures_doc  # noqa: E402


def test_doc_in_step_with_manifest():
    assert figures_doc.main(['--check']) == 0


def test_render_counts_pulled_files_and_marks_restricted():
    m = {
        'hf_dataset': 'someone/data',
        'totals': {'entries': 2, 'files': 2, 'bytes': 300},
        'files': {'out/a/t.csv': {'bytes': 100}, 'out/a/make.py': {'bytes': 200}},
        'entries': [
            {
                'label': 'fig:a',
                'paper_file': 'figures/a.pdf',
                'part': 'main',
                'status': 'script',
                'script': 'out/a/make.py',
                'inputs': ['out/a/t.csv', 'out/secret.csv'],
                'code': ['out/a/make.py'],
                'needs_restricted_data': ['out/secret.csv'],
            },
            {
                'label': 'tab:b',
                'paper_file': 'tables/b.tex',
                'part': 'app2',
                'status': 'orphan',
                'script': None,
                'inputs': [],
                'code': [],
            },
        ],
    }
    text = figures_doc.render(m)
    assert '| `fig:a` | `figures/a.pdf` | script | `out/a/make.py` | 2 (0 kB) | yes |' in text
    assert '| `tab:b` | `tables/b.tex` | orphan |  |  |  |' in text
    assert '## Main text' in text and '## Appendix, second half' in text
