"""The two lock files: science (``benchmark-2026.txt``) and dev tools
(``dev-2026.txt``). Every line is an exact pin, the dev lock pins pytest, ruff
and build, and the science lock stays science-only."""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEV_TOOLS = {"pytest", "ruff", "build"}


def _pins(name: str) -> dict[str, str]:
    pins = {}
    for line in (ROOT / "constraints" / name).read_text().splitlines():
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        match = re.fullmatch(r"([A-Za-z0-9_.-]+)==([0-9][0-9A-Za-z.+-]*)", line)
        assert match, f"{name}: not an exact pin: {line!r}"
        pins[match.group(1).lower().replace("_", "-")] = match.group(2)
    return pins


def test_dev_lock_pins_the_dev_tools():
    pins = _pins("dev-2026.txt")
    assert set(pins) >= DEV_TOOLS


def test_science_lock_holds_no_dev_tools_and_no_overlap():
    science, dev = _pins("benchmark-2026.txt"), _pins("dev-2026.txt")
    assert not DEV_TOOLS & set(science)
    assert not set(science) & set(dev)
    assert set(science) >= {"numpy", "pandas", "scipy", "numba"}
