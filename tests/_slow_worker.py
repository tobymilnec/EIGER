"""Test helper for ``test_worker_reporting.py``: a permutation task that
sleeps first, so a test can signal the parent while every scan is still
running in the workers (the drain). Imported by the spawned workers by name;
nothing in EIGER refers to it."""

from __future__ import annotations

import time

SLEEP_S = 60.0


def slow_scan_task(b: int, state: dict) -> dict:
    time.sleep(SLEEP_S)
    from eiger2.parallel import _scan_task

    return _scan_task(b, state)
