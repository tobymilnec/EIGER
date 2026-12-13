"""P1 M7e: the v2.3.2 release candidate.

* M6 fix nit N1: the manifest note of blocked axis loadings depends on the
  self-test verdict. A ``failed`` or ``inconclusive`` self-test no longer
  records "Tested on macOS arm64 (Accelerate): identical".
* The guarantee the note ends with is the author's wording (2026-12-13, A1/Q1)
  and the same wording is in the CHANGELOG and the user guide.
* The version is 2.3.2 everywhere the release reads it.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "Python"))
sys.path.insert(0, str(ROOT / "tests"))

from test_low_memory import _degenerate_head, _directions, _matrix  # noqa: E402

import eiger2  # noqa: E402
from eiger2 import core  # noqa: E402
from eiger2.core import CentredRows  # noqa: E402

GUARANTEE_PARTS = (
    "every byte outside the axis_* columns is identical",
    "within 1e-12 x max |loading|",
    "rare whole kept/deflated verdict flip near the cutoff",
    "single candidate axis (k = 1)",
)


def test_there_is_one_note_per_verdict_and_each_ends_with_the_guarantee():
    assert set(core.LOADING_BLOCKED_NOTE) == {"passed", "failed", "inconclusive"}
    for verdict, note in core.LOADING_BLOCKED_NOTE.items():
        assert note.endswith(core.LOADING_BLOCKED_GUARANTEE), verdict
        assert "not verified" in note, verdict
        for part in GUARANTEE_PARTS:
            assert part in note, (verdict, part)


@pytest.mark.parametrize("verdict", ["failed", "inconclusive"])
def test_only_a_passed_self_test_mentions_the_macos_identity(verdict):
    note = core.LOADING_BLOCKED_NOTE[verdict]
    assert "macOS" not in note and "matched" not in note
    assert "Accelerate" in core.LOADING_BLOCKED_NOTE["passed"]


def test_a_run_records_the_note_of_its_own_verdict():
    rows = CentredRows(_matrix(2_000, 13), block_rows=100)
    rows.loadings(_directions(13, 2))
    report = rows.report
    assert report["method"] == "blocked"
    window = report["self_test_window_rows"]
    assert report["note"] == core.LOADING_BLOCKED_NOTE[report["self_test"]].format(
        window=window)


def test_a_failed_self_test_records_the_failed_note():
    class Unreliable(CentredRows):
        def _product(self, filled, directions):
            out = filled @ directions.T
            return out + 1e-15 if filled.shape[0] == self.block_rows else out

    rows = Unreliable(_matrix(2_000, 13), block_rows=100)
    rows.loadings(_directions(13, 2))
    assert rows.report["self_test"] == "failed"
    assert rows.report["note"] == core.LOADING_BLOCKED_NOTE["failed"].format(window=400)
    assert "identical. Elsewhere" not in rows.report["note"]  # the 2.3.1 wording


def test_an_inconclusive_self_test_records_the_inconclusive_note():
    m = 64
    rows = CentredRows(_degenerate_head("all_missing", 10 * m, 7 * m), block_rows=m)
    rows.loadings(_directions(30, 2))
    assert rows.report["self_test"] == "inconclusive"
    assert rows.report["note"] == core.LOADING_BLOCKED_NOTE["inconclusive"].format(
        window=4 * m)


def test_the_version_is_2_3_2_where_the_release_reads_it():
    assert eiger2.__version__ == "2.3.2"
    changelog = (ROOT / "CHANGELOG.md").read_text()
    first = re.search(r"^## \[(\d+\.\d+\.\d+)\]", changelog, re.M)
    assert first and first.group(1) == eiger2.__version__
    assert f'version: "{eiger2.__version__}"' in (ROOT / "CITATION.cff").read_text()
    for doc in ("README.md", "docs/USER_GUIDE.md"):
        text = (ROOT / doc).read_text()
        assert f"eiger-{eiger2.__version__}-py3-none-any.whl" in text, doc
        assert "eiger-2.3.1-py3-none-any.whl" not in text, doc


@pytest.mark.parametrize("doc", ["CHANGELOG.md", "docs/USER_GUIDE.md", "README.md"])
def test_the_docs_state_the_legacy_guarantee_for_both_platforms(doc):
    text = re.sub(r"\s+", " ", (ROOT / doc).read_text())
    if doc == "CHANGELOG.md":
        text = text[:text.index("## [2.3.1]")]
    for part in ("outside the `axis_*` columns", "`permutations.csv` in full",
                 "1e-12 × max|loading|", "whole kept/deflated verdict flip near the "
                 "cutoff", "single candidate axis (k = 1)", "macOS arm64",
                 "Linux x86-64"):
        assert part in text, (doc, part)


def test_the_user_guide_no_longer_claims_a_fallback_or_last_bit_axis_drift():
    text = re.sub(r"\s+", " ", (ROOT / "docs/USER_GUIDE.md").read_text())
    assert "falls back to one call" not in text
    assert "columns may differ in the last bits" not in text
    assert "--memory-cap" not in text  # not in 2.3.2 (S5 dropped)


def test_selftest_require_needs_legacy_is_documented():
    text = re.sub(r"\s+", " ", (ROOT / "docs/USER_GUIDE.md").read_text())
    assert "passes only with the `[legacy]` extra installed" in text
