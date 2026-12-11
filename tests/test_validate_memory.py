"""``cli._validate`` checks the value range without copying the matrix.

numpy 2.4's ``nanmin``/``nanmax`` take a fast path only for ``type(a) is
np.ndarray`` or ``np.memmap``. On any other subclass -- for example a
memory-mapped matrix viewed as a ``np.memmap`` subclass, as the frozen CPGEA
benchmark driver does -- they copy the whole matrix and build a NaN mask (P1
M4: about 23 GiB extra at genome scale). ``_validate`` therefore reads a plain
ndarray view of the matrix, and still returns the matrix it was given.
"""

from __future__ import annotations

import sys
import tracemalloc
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Python"))

import eiger2.cli as cli  # noqa: E402


class _Subclass(np.memmap):
    """A memmap subclass, like the benchmark driver's ``_NoCopyMemmap``."""


def _inputs(tmp_path, values):
    path = tmp_path / "m.npy"
    np.save(path, values)
    matrix = np.load(path, mmap_mode="r").view(_Subclass)
    locations = pd.DataFrame({"chr": "chr1", "start": np.arange(len(values)),
                              "end": np.arange(len(values)) + 1})
    return matrix, locations, [f"s{i}" for i in range(values.shape[1])]


def test_validate_does_not_copy_a_memmap_subclass(tmp_path):
    rng = np.random.default_rng(0)
    values = rng.random((200_000, 20))  # 32 MB
    values[rng.random(values.shape) < 0.01] = np.nan
    matrix, locations, samples = _inputs(tmp_path, values)
    tracemalloc.start()
    try:
        out, _, _ = cli._validate(matrix, locations, samples)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak < values.nbytes / 10, f"_validate allocated {peak} bytes"
    assert out is matrix


def test_validate_still_rejects_out_of_range_values_in_a_subclass(tmp_path):
    values = np.full((10, 3), 0.5)
    values[4, 1] = 50.0
    matrix, locations, samples = _inputs(tmp_path, values)
    with pytest.raises(SystemExit, match="range from 0.500 to 50.000"):
        cli._validate(matrix, locations, samples)
