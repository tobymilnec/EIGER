"""Test helper for ``test_worker_reporting.py``: runs ``eiger2 call`` in this
process with one phase of the worker run slowed down and marked on stderr, so
a test can send a signal at a known point.

    python _sigterm_driver.py record|drain <eiger2 arguments...>

``record``: every step of the parent's record pass sleeps 0.2 s and prints
``MARK record``. ``drain``: each worker sleeps 60 s before its scan
(``_slow_worker.slow_scan_task``), and the parent prints ``MARK drain`` when
it starts waiting for results. Nothing here changes what a scan computes.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main() -> int:
    sys.path.insert(0, str(HERE))
    sys.path.insert(0, str(HERE.parents[0] / "Python"))
    import concurrent.futures as futures

    import eiger2.parallel as parallel
    from eiger2 import cli

    phase, argv = sys.argv[1], sys.argv[2:]
    if phase == "record":
        real_advance = parallel.advance_one_permutation

        def slow_advance(*args, **kwargs):
            print("MARK record", file=sys.stderr, flush=True)
            time.sleep(0.2)
            return real_advance(*args, **kwargs)

        parallel.advance_one_permutation = slow_advance
    elif phase == "drain":
        import _slow_worker

        real_wait = futures.wait
        marked = []

        def marked_wait(*args, **kwargs):
            if not marked:
                marked.append(True)
                print("MARK drain", file=sys.stderr, flush=True)
            return real_wait(*args, **kwargs)

        futures.wait = marked_wait
        parallel._scan_task = _slow_worker.slow_scan_task
    else:
        raise SystemExit(f"unknown phase {phase!r}")
    return cli.main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
