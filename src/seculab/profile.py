"""
Profiling shortcuts.

Profilers can't see inside Numba-compiled functions, so both commands turn Numba off. The run is
much slower than normal: use it to see how the time is split, not how long a real run takes.

Whole-program profile (pyinstrument), opens in the browser:
    uv run prof

Line-by-line profile of specific functions (line_profiler), no code edits needed:
    NUMBA_DISABLE_JIT=1 uv run kernprof -lv -p seculab.secular.octupole_inner -m seculab.main

- -l: time each line
- -v: print the results when the run finishes
- -p: what to profile; comma-separate several functions
      (-p seculab.secular.octupole_inner,seculab.secular.quadrupole_inner) or pass a whole module (-p seculab.secular)
- -m seculab.main: run the normal script

Results are also saved as seculab.main.lprof in the current directory; view them again with:
    uv run python -m line_profiler seculab.main.lprof
"""

import os

# Numba reads this when it is first imported, so it must be set before importing seculab.main
os.environ["NUMBA_DISABLE_JIT"] = "1"

from pyinstrument import Profiler

from seculab.main import main


def profile():
    with Profiler() as profiler:
        main()
    profiler.open_in_browser()
