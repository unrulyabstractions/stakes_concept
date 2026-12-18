"""Progress lines for the cloud box guard: one line per unit of work done, never on a timer.

On a rented box, scripts/box/remote/job.sh sets STAKES_PROGRESS_FILE, and the guard's probe reads the newest line's
time as the time of the last work done. Elsewhere the variable is unset and record() does nothing.
"""

import os
import time


def record(prompts=0, tokens=0):
    """Append `<unix time>\t<prompts>\t<tokens>` to $STAKES_PROGRESS_FILE, when it is set."""
    path = os.environ.get('STAKES_PROGRESS_FILE')
    if path:
        with open(path, 'a', encoding='utf-8') as fh:
            fh.write(f'{time.time():.0f}\t{int(prompts)}\t{int(tokens)}\n')
