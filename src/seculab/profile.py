"""
Profiling shortcuts.

Whole-program profile (pyinstrument), opens in the browser:
    uv run prof

Line-by-line profile of specific functions (line_profiler), no code edits needed:
    uv run kernprof -lv -p seculab.secular.octupole_inner -m seculab.main

- -l: time each line
- -v: print the results when the run finishes
- -p: what to profile; comma-separate several functions
      (-p seculab.secular.octupole_inner,seculab.secular.quadrupole_inner) or pass a whole module (-p seculab.secular)
- -m seculab.main: run the normal script

Results are also saved as seculab.main.lprof in the current directory; view them again with:
    uv run python -m line_profiler seculab.main.lprof
"""

from pyinstrument import Profiler

from seculab.main import main


def profile():
    with Profiler() as profiler:
        main()
    profiler.open_in_browser()
