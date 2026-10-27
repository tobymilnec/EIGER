"""Per-row finite counts computed in row blocks (V3-09).

``np.isfinite(matrix).sum(axis=1)`` allocates a full-size boolean array: about
10 GB for a genome-wide matrix at n = 374. ``finite_per_row`` and
``all_finite`` give the same answers block by block, so results are
unchanged while the temporary stays small.
"""

from __future__ import annotations

import sys
import tracemalloc
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Python"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from region_fdr_data import make_dataset  # noqa: E402

import eiger2.coordination as coordination  # noqa: E402
from eiger2 import RegionFdrConfig, call_coordinated_regions  # noqa: E402
from eiger2.coordination import all_finite, finite_per_row  # noqa: E402


def _matrix(n_rows=101, n_cols=13, seed=3):
    rng = np.random.default_rng(seed)
    matrix = rng.random((n_rows, n_cols))
    matrix[rng.random(matrix.shape) < 0.2] = np.nan
    matrix[5, :] = np.nan
    matrix[7, 2] = np.inf
    return matrix


@pytest.mark.parametrize("block_rows", [None, 1, 2, 3, 7, 100, 101, 500])
def test_finite_per_row_equals_the_one_shot_count(monkeypatch, block_rows):
    monkeypatch.setattr(coordination, "FINITE_BLOCK_ROWS", block_rows)
    for matrix in (_matrix(), _matrix().astype(np.float32),
                   np.asfortranarray(_matrix()), _matrix()[::2]):
        expected = np.isfinite(matrix).sum(axis=1)
        counts = finite_per_row(matrix)
        assert counts.dtype == expected.dtype
        assert np.array_equal(counts, expected)


@pytest.mark.parametrize("shape", [(0, 4), (4, 0), (0, 0)])
def test_finite_per_row_on_empty_matrices(shape):
    matrix = np.empty(shape)
    assert np.array_equal(finite_per_row(matrix), np.isfinite(matrix).sum(axis=1))
    assert all_finite(matrix) is bool(np.isfinite(matrix).all())


@pytest.mark.parametrize("block_rows", [None, 1, 3, 50])
def test_all_finite_equals_the_one_shot_test(monkeypatch, block_rows):
    monkeypatch.setattr(coordination, "FINITE_BLOCK_ROWS", block_rows)
    full = np.random.default_rng(1).random((60, 5))
    assert all_finite(full) is True
    last = full.copy()
    last[-1, -1] = np.nan
    assert all_finite(last) is False
    assert all_finite(_matrix()) is False


def test_block_size_follows_the_byte_budget(monkeypatch):
    monkeypatch.setattr(coordination, "FINITE_BLOCK_BYTES", 40)
    blocks = list(coordination._finite_blocks(np.zeros((25, 10))))
    assert [start for start, _ in blocks] == [0, 4, 8, 12, 16, 20, 24]


def test_the_boolean_temporary_is_one_block(monkeypatch):
    matrix = np.random.default_rng(2).random((20_000, 200))  # bool: 4 MB
    monkeypatch.setattr(coordination, "FINITE_BLOCK_ROWS", 500)  # bool: 100 kB
    tracemalloc.start()
    try:
        finite_per_row(matrix)
        all_finite(matrix)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak < 1_000_000


@pytest.mark.parametrize("options", [
    {"mask_mode": "mask_fixed"},
    {"min_sample_fraction": 0.8},
])
def test_runs_are_unchanged_by_the_block_size(monkeypatch, options):
    betas, locations = make_dataset(seed=77, n_samples=9,
                                    chromosomes=(("chr1", 3_400), ("chr2", 200)))
    betas[10, :] = np.nan
    config = RegionFdrConfig(fdr_replicates=2, axis_mode="off", **options)

    def run():
        return call_coordinated_regions(betas, locations, config=config)

    one_shot = run()
    if "min_sample_fraction" in options:
        assert one_shot.manifest["input"]["n_cpg_dropped_min_sample_fraction"] > 0
    monkeypatch.setattr(coordination, "FINITE_BLOCK_ROWS", 3)
    blocked = run()
    assert one_shot.regions.equals(blocked.regions)
    assert one_shot.permutations.equals(blocked.permutations)
    for key in ("input", "permutations", "results", "threshold_ratio"):
        assert one_shot.manifest.get(key) == blocked.manifest.get(key), key


def test_mask_fixed_all_observed_is_decided_on_the_whole_matrix(monkeypatch):
    """A fully observed block inside a matrix with gaps still draws sort keys."""

    monkeypatch.setattr(coordination, "FINITE_BLOCK_ROWS", 2)
    base = np.random.default_rng(4).random((6, 5))
    base[5, 0] = np.nan
    a, b = np.empty_like(base), np.empty_like(base)
    coordination.permute_rows_into(base, a, np.random.default_rng(9),
                                   "mask_fixed", chunk_rows=2)
    coordination.permute_rows_into(base, b, np.random.default_rng(9),
                                   "mask_fixed", chunk_rows=2, all_observed=False)
    assert a.tobytes() == b.tobytes()
