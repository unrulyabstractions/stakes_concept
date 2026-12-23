"""Log every repository file that a Python process opens. scripts/trace_paper_inputs.py puts this folder on PYTHONPATH.

Each line of $PAPER_TRACE_LOG is <kind><TAB><absolute path>: R read, W opened for writing, L folder listed,
X an existing file named in the command line of a child process (rsvg-convert opens its SVG outside Python).
pyarrow opens Parquet files in C++, where no audit event fires, so its readers are wrapped to log their path.
"""

import functools
import importlib.abc
import importlib.util
import os
import sys

_LOG, _ROOTS = os.environ.get('PAPER_TRACE_LOG'), os.environ.get('PAPER_TRACE_ROOTS', '').split(os.pathsep)


def _install():
    fd = os.open(_LOG, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
    seen = set()

    def note(kind, path):
        if isinstance(path, int) or path is None:
            return
        path = os.path.abspath(os.fsdecode(path))
        if (kind, path) in seen or not any(path == r or path.startswith(r + os.sep) for r in _ROOTS):
            return
        seen.add((kind, path))
        os.write(fd, f'{kind}\t{path}\n'.encode())

    def hook(event, args):
        try:
            if event == 'open':
                path, _, flags = args
                flags = flags or 0
                if flags & os.O_NONBLOCK:
                    return  # shutil.rmtree opening a subfolder of a temporary folder by its bare name
                note('W' if flags & (os.O_WRONLY | os.O_RDWR) else 'R', path)
            elif event in ('os.listdir', 'os.scandir'):
                note('L', args[0] if args[0] is not None else '.')
            elif event == 'subprocess.Popen':
                argv = args[1] if isinstance(args[1], (list, tuple)) else []
                for a in argv:
                    if isinstance(a, (str, bytes, os.PathLike)) and os.path.isfile(a):
                        note('X', a)
        except (TypeError, ValueError, OSError):
            pass  # a path this hook cannot read must not stop the figure script

    sys.addaudithook(hook)
    sys.meta_path.insert(0, _ParquetFinder(note))


class _ParquetFinder(importlib.abc.MetaPathFinder):
    """Wraps the readers of pyarrow.parquet.core when that module is first imported."""

    def __init__(self, note):
        self.note = note

    def find_spec(self, name, path=None, target=None):
        if name != 'pyarrow.parquet.core':
            return None
        sys.meta_path.remove(self)
        spec = importlib.util.find_spec(name)
        run = spec.loader.exec_module

        def exec_module(module):
            run(module)
            module.read_table = self.wrap(module.read_table, 0)
            for cls in (module.ParquetFile, module.ParquetDataset):
                cls.__init__ = self.wrap(cls.__init__, 1)

        spec.loader.exec_module = exec_module
        return spec

    def wrap(self, fn, position):
        @functools.wraps(fn)
        def logged(*args, **kwargs):
            source = args[position] if len(args) > position else kwargs.get('source', kwargs.get('path_or_paths'))
            for p in source if isinstance(source, (list, tuple)) else [source]:
                if isinstance(p, (str, os.PathLike)):
                    self.note('R', p)
            return fn(*args, **kwargs)

        return logged


if _LOG:
    _install()
