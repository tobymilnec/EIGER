"""The lazy per-chromosome permutation (P1) against v2.2.0, block by block.

v2.2.0 permutes the whole matrix into a buffer with ``permute_rows_into`` and
then scans the buffer. 2.3.0's :class:`LazyPermutedRows` permutes rows only
when the scan asks for them. The release spec requires (M4) that every block
the scan receives is bitwise the corresponding rows of v2.2.0's buffer, and
that the generator state (``bit_generator.state``, buffered 32-bit draws
included) is the same at the start of every permutation: an end-to-end
comparison alone can miss an extra draw, because ``permuted`` re-synchronises.

The v2.2.0 functions are copied below verbatim from the tag (``72eb379``), so
these tests keep comparing against v2.2.0 whatever the package's own copies
become.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Python"))

import eiger2.coordination as coordination  # noqa: E402
from eiger2.coordination import (  # noqa: E402
    LEGACY,
    NEWER,
    LazyPermutedRows,
    scan_by_chromosome,
    scan_lookback,
)

# --------------------------------------------------------------------------
# v2.2.0, verbatim (Python/eiger2/coordination.py at tag v2.2.0)
# --------------------------------------------------------------------------

MASK_MODES = ("values_with_mask", "mask_fixed")


def _mask_fixed_rows(
    x: np.ndarray, observed: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    n_rows, n_cols = x.shape
    keys = np.where(observed, rng.random(x.shape), np.inf)
    take = np.argsort(keys, axis=1, kind="stable")          # observed cols, shuffled
    put = np.argsort(~observed, axis=1, kind="stable")      # observed cols, in order
    counts = observed.sum(axis=1)
    slots = np.arange(n_cols)[None, :] < counts[:, None]
    rows = np.repeat(np.arange(n_rows)[:, None], n_cols, axis=1)
    out = np.full_like(x, np.nan)
    out[rows[slots], put[slots]] = x[rows[slots], take[slots]]
    return out


def permute_rows_into_v220(
    base: np.ndarray,
    out: np.ndarray,
    rng: np.random.Generator,
    mask_mode: str = "values_with_mask",
    *,
    chunk_rows: int = 200_000,
    all_observed: bool | None = None,
) -> None:
    if mask_mode not in MASK_MODES:
        raise ValueError(f"mask_mode must be one of {MASK_MODES}")
    if out.shape != base.shape:
        raise ValueError("out must have the same shape as base")
    if chunk_rows < 1:
        raise ValueError("chunk_rows must be at least 1")
    n_rows = base.shape[0]
    shortcut = mask_mode == "values_with_mask"
    if not shortcut:
        if all_observed is None:
            all_observed = bool(np.isfinite(base).all())
        shortcut = all_observed
    for start in range(0, n_rows, chunk_rows):
        stop = min(start + chunk_rows, n_rows)
        if shortcut:
            rng.permuted(base[start:stop], axis=1, out=out[start:stop])
        else:
            block = np.asarray(base[start:stop], dtype=float)
            out[start:stop] = _mask_fixed_rows(block, np.isfinite(block), rng)


# --------------------------------------------------------------------------
# inputs
# --------------------------------------------------------------------------

#: (name, rows): a chromosome shorter than 2 * pad, a 1-row and a 2-row one.
GEOMETRY = (("chr1", 1_203), ("chr2", 5), ("chr3", 1), ("chr4", 2),
            ("chr5", 611))


def _frame(geometry=GEOMETRY) -> pd.DataFrame:
    chrom = np.concatenate([[name] * n for name, n in geometry])
    start = np.concatenate([1_000 + 37 * np.arange(n) for _, n in geometry])
    return pd.DataFrame({"chr": chrom, "start": start, "end": start + 1})


def _base(n_samples: int, missing: float, dtype, seed: int = 0) -> np.ndarray:
    n_rows = sum(n for _, n in GEOMETRY)
    rng = np.random.default_rng(seed)
    base = rng.random((n_rows, n_samples))
    if missing:
        base[rng.random(base.shape) < missing] = np.nan
        base[3, :] = np.nan                                # an all-missing row
    return np.ascontiguousarray(base, dtype=dtype)


class Recorder:
    """Wraps a provider; keeps a copy of every block it hands out."""

    def __init__(self, provider):
        self.provider = provider
        self.private_rows = getattr(provider, "private_rows", False)
        self.n_columns = getattr(provider, "n_columns", None)
        self.blocks: list[tuple[int, int, np.ndarray]] = []

    def __call__(self, a, b):
        block = self.provider(a, b)
        self.blocks.append((a, b, np.array(block, copy=True)))
        return block


def compare_streams(base, profile, mask_mode, *, chunk_rows, n_permutations=3,
                    provider_class=LazyPermutedRows, all_observed="whole"):
    """Every mismatch between the lazy provider and v2.2.0, as text."""

    if all_observed == "whole":
        all_observed = (bool(np.isfinite(base).all())
                        if mask_mode == "mask_fixed" else None)
    frame = _frame()
    reference_rng = np.random.default_rng(7)
    lazy_rng = np.random.default_rng(7)
    buffer = np.empty_like(base)
    problems: list[str] = []
    for b in range(1, n_permutations + 1):
        if reference_rng.bit_generator.state != lazy_rng.bit_generator.state:
            problems.append(f"permutation {b}: generator state differs at start")
        permute_rows_into_v220(base, buffer, reference_rng, mask_mode,
                               chunk_rows=chunk_rows, all_observed=all_observed)
        rows = provider_class(base, lazy_rng, mask_mode, all_observed=all_observed,
                              chunk_rows=chunk_rows,
                              keep_rows=scan_lookback(profile))
        recorder = Recorder(rows)
        scan_by_chromosome(recorder, frame, profile, seed=b, low_memory=True)
        rows.finish()
        if not recorder.blocks:
            problems.append(f"permutation {b}: no block was requested")
        for a, stop, block in recorder.blocks:
            expected = np.asarray(buffer[a:stop], dtype=float)
            if block.dtype != np.float64 or block.tobytes() != expected.tobytes():
                problems.append(f"permutation {b}: rows {a}:{stop} differ")
    if reference_rng.bit_generator.state != lazy_rng.bit_generator.state:
        problems.append("generator state differs after the last permutation")
    return problems


PROFILES = {"win": NEWER, "adj": LEGACY}


@pytest.fixture(autouse=True)
def small_scan_chunks(monkeypatch):
    # Streamed adj chunks of 50 rows and centring blocks of 37 rows, so that
    # chunk cuts fall everywhere.
    monkeypatch.setattr(coordination, "SCAN_BLOCK_ROWS", 50)
    import eiger2.core as core

    monkeypatch.setattr(core, "CENTRE_BLOCK_ROWS", 37)


@pytest.mark.parametrize("mode", ["win", "adj"])
@pytest.mark.parametrize("mask_mode,missing", [
    ("values_with_mask", 0.1), ("values_with_mask", 0.0),
    ("mask_fixed", 0.1), ("mask_fixed", 0.0),
])
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("chunk_rows", [200_000, 100, 7, 1])
def test_every_block_and_state_matches_v220(mode, mask_mode, missing, dtype,
                                            chunk_rows):
    base = _base(9 if mode == "win" else 6, missing, dtype)
    problems = compare_streams(base, _profile(mode), mask_mode,
                               chunk_rows=chunk_rows)
    assert problems == []


def _profile(mode):
    # Mode win with a short minimum lag, so its distant-lag null is feasible
    # on these short chromosomes; the permutation stream does not depend on
    # it, the scan just has to run to the end.
    from dataclasses import replace

    if mode == "win":
        return replace(NEWER, null_min_lag=50)
    return PROFILES[mode]


@pytest.mark.parametrize("n_samples", [2, 5, 8, 9, 31, 129])
def test_stream_matches_for_any_row_length(n_samples):
    base = _base(n_samples, 0.1, np.float64, seed=n_samples)
    for mask_mode in MASK_MODES:
        assert compare_streams(base, LEGACY, mask_mode, chunk_rows=13) == []


def test_a_whole_matrix_decision_on_all_observed_is_kept():
    """A fully observed chunk inside a matrix with gaps still draws sort keys."""

    base = _base(6, 0.0, np.float64)
    base[-1, 0] = np.nan                       # the only gap, in the last row
    assert compare_streams(base, LEGACY, "mask_fixed", chunk_rows=10) == []


def test_an_extra_draw_is_caught():
    """The comparison sees one extra 32-bit draw, which permuted would hide."""

    class Leaky(LazyPermutedRows):
        def finish(self):
            super().finish()
            self.rng.integers(0, 10)

    base = _base(6, 0.1, np.float64)
    problems = compare_streams(base, LEGACY, "values_with_mask", chunk_rows=50,
                               provider_class=Leaky)
    assert problems and "generator state differs" in problems[0]


# --------------------------------------------------------------------------
# the provider on its own
# --------------------------------------------------------------------------


def _reference(base, mask_mode="values_with_mask", seed=3):
    rng = np.random.default_rng(seed)
    out = np.empty_like(base)
    permute_rows_into_v220(base, out, rng, mask_mode, chunk_rows=11)
    return out, rng.bit_generator.state


def test_skipped_and_trailing_rows_still_consume_the_stream():
    base = _base(5, 0.1, np.float64)
    expected, final_state = _reference(base)
    rng = np.random.default_rng(3)
    rows = LazyPermutedRows(base, rng, chunk_rows=11, keep_rows=4)
    assert rows(100, 140).tobytes() == expected[100:140].tobytes()
    assert rows(137, 300).tobytes() == expected[137:300].tobytes()   # look back 3
    assert rows(900, 901).tobytes() == expected[900:901].tobytes()   # skip ahead
    rows.finish()
    assert rng.bit_generator.state == final_state


def test_requesting_a_released_row_is_an_error():
    rows = LazyPermutedRows(_base(5, 0.0, np.float64), np.random.default_rng(1),
                            keep_rows=2)
    rows(0, 50)
    rows(48, 60)
    with pytest.raises(RuntimeError, match="requested after it was released"):
        rows(10, 70)


@pytest.mark.parametrize("bounds", [(-1, 3), (5, 3), (0, 10_000)])
def test_rows_outside_the_matrix_are_an_error(bounds):
    rows = LazyPermutedRows(_base(5, 0.0, np.float64), np.random.default_rng(1))
    with pytest.raises(ValueError, match="outside"):
        rows(*bounds)


def test_returned_rows_are_private_float64():
    base = _base(5, 0.1, np.float32)
    expected, _ = _reference(base)
    rows = LazyPermutedRows(base, np.random.default_rng(3), chunk_rows=11,
                            keep_rows=8)
    first = rows(0, 40)
    assert first.dtype == np.float64 and LazyPermutedRows.private_rows
    first[:] = -1.0                             # the caller may overwrite it
    again = rows(32, 60)
    assert again.tobytes() == expected[32:60].astype(np.float64).tobytes()


def test_read_only_base_is_never_written():
    base = _base(5, 0.1, np.float64)
    base.setflags(write=False)
    expected, _ = _reference(base)
    rows = LazyPermutedRows(base, np.random.default_rng(3), chunk_rows=11)
    assert rows(0, base.shape[0]).tobytes() == expected.tobytes()


def test_invalid_arguments():
    base = _base(5, 0.0, np.float64)
    with pytest.raises(ValueError, match="mask_mode"):
        LazyPermutedRows(base, np.random.default_rng(1), "shuffled")
    with pytest.raises(ValueError, match="chunk_rows"):
        LazyPermutedRows(base, np.random.default_rng(1), chunk_rows=0)


def test_scan_lookback():
    from dataclasses import replace

    assert scan_lookback(NEWER) == 2 * max(NEWER.window, 2)
    assert scan_lookback(replace(NEWER, window=1)) == 4
    assert scan_lookback(LEGACY) == 1
