"""P1 M7d S3: the observed scan makes no second copy of rows it already owns.

``_RowsOf`` serves the observed matrix to :func:`scan_by_chromosome`. Rows of
a float64 source are views of the caller's array or memory map; rows of any
other dtype (float32 storage) are a new float64 array. ``_RowsOf`` states
which in ``private_rows``, decided once from the source's dtype, and the low
memory scan of mode win copies rows before centring them in place only when
the provider does not own them (``coordination._scan_copy``).

* (a) a caller's float64 array and read-only memory maps are byte-equal
  before and after ``call``, in win and adj and in both mask modes;
* (b) float32 storage takes the no-second-copy path (``_scan_copy`` is never
  called), while float64 input takes the copy path;
* (c) a mutant that lets the scan centre caller-owned rows in place is
  caught by the check in (a).
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Python"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from region_fdr_data import make_dataset  # noqa: E402

import eiger2.coordination as coordination  # noqa: E402
from eiger2 import ExecutionConfig, RegionFdrConfig, call_coordinated_regions  # noqa: E402
from eiger2.coordination import LEGACY, NEWER, _prepare, _RowsOf  # noqa: E402

try:
    import numba  # noqa: F401

    HAVE_NUMBA = True
except ImportError:  # pragma: no cover - default install
    HAVE_NUMBA = False

FAST = ["off", pytest.param("require", marks=pytest.mark.skipif(
    not HAVE_NUMBA, reason="numba not installed"))]
PROFILES = [pytest.param(NEWER, id="win"), pytest.param(LEGACY, id="adj")]
MASKS = ["values_with_mask", "mask_fixed"]


def _data(seed=21):
    return make_dataset(seed=seed, n_samples=11, missing_fraction=0.05,
                        chromosomes=(("chr1", 3_200), ("chr2", 900), ("chr3", 400)))


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _run(betas, locations, profile, mask_mode, fast, storage_dtype="float64"):
    config = RegionFdrConfig(profile=profile, fdr_replicates=2, mask_mode=mask_mode,
                             storage_dtype=storage_dtype)
    return call_coordinated_regions(betas, locations, config=config,
                                    execution=ExecutionConfig(fast_paths=fast))


def _counting_copies(monkeypatch):
    calls = []
    real = coordination._scan_copy

    def counted(rows):
        calls.append(rows.shape)
        return real(rows)

    monkeypatch.setattr(coordination, "_scan_copy", counted)
    return calls


# --------------------------------------------------------------------------
# ownership is declared, from the dtype
# --------------------------------------------------------------------------


def test_rows_of_declares_ownership_from_the_dtype():
    x64 = np.random.default_rng(0).random((50, 6))
    x32 = x64.astype(np.float32)

    caller = _RowsOf(x64)
    assert caller.private_rows is False
    view = caller(3, 20)
    assert view.dtype == np.float64 and np.shares_memory(view, x64)

    owned = _RowsOf(x32)
    assert owned.private_rows is True
    rows = owned(3, 20)
    assert rows.dtype == np.float64 and rows.flags.c_contiguous
    assert rows.flags.writeable and rows.flags.owndata
    assert not np.shares_memory(rows, x32)
    assert rows.tobytes() == np.asarray(x32[3:20], dtype=float).tobytes()

    # A float64 source in the other byte order is converted, so it is owned.
    swapped = x64.astype(x64.dtype.newbyteorder())
    assert _RowsOf(swapped).private_rows is True
    assert _RowsOf(swapped)(0, 50).tobytes() == x64.tobytes()


# --------------------------------------------------------------------------
# (a) caller-owned input is never written
# --------------------------------------------------------------------------


@pytest.mark.parametrize("fast", FAST)
@pytest.mark.parametrize("mask_mode", MASKS)
@pytest.mark.parametrize("profile", PROFILES)
def test_caller_float64_array_is_not_written(profile, mask_mode, fast):
    betas, locations = _data()
    assert betas.dtype == np.float64 and betas.flags.writeable
    # The run analyses the caller's own array (no sort, no filter, no cast),
    # so a write by the scan would land in it.
    base = _prepare(betas, locations, RegionFdrConfig())[0]
    assert np.shares_memory(base, betas)
    before = betas.tobytes()
    _run(betas, locations, profile, mask_mode, fast)
    assert betas.tobytes() == before


@pytest.mark.parametrize("dtype", ["float64", "float32"])
@pytest.mark.parametrize("fast", FAST)
@pytest.mark.parametrize("mask_mode", MASKS)
@pytest.mark.parametrize("profile", PROFILES)
def test_read_only_memory_map_is_not_written(tmp_path, profile, mask_mode, fast,
                                             dtype):
    betas, locations = _data()
    path = tmp_path / "betas.npy"
    np.save(path, betas.astype(dtype))
    digest = _sha(path)
    mapped = np.load(path, mmap_mode="r")
    before = np.array(mapped).tobytes()
    _run(mapped, locations, profile, mask_mode, fast, storage_dtype=dtype)
    assert np.array(mapped).tobytes() == before
    del mapped
    assert _sha(path) == digest


# --------------------------------------------------------------------------
# (b) float32 storage: no second copy
# --------------------------------------------------------------------------


@pytest.mark.parametrize("fast", FAST)
@pytest.mark.parametrize("mask_mode", MASKS)
def test_float32_observed_scan_makes_no_second_copy(monkeypatch, mask_mode, fast):
    betas, locations = _data()
    x32 = betas.astype(np.float32)
    calls = _counting_copies(monkeypatch)
    run32 = _run(x32, locations, NEWER, mask_mode, fast, storage_dtype="float32")
    assert calls == []
    assert run32.manifest["memory"]["paths"]["scan"] == "win_centred_in_place"

    # The same run without the low-memory paths gives the same bytes.
    config = RegionFdrConfig(fdr_replicates=2, mask_mode=mask_mode,
                             storage_dtype="float32")
    high = call_coordinated_regions(
        x32, locations, config=config,
        execution=ExecutionConfig(fast_paths=fast, low_memory=False))
    assert run32.regions.equals(high.regions)
    assert run32.permutations.equals(high.permutations)
    assert [s.tobytes() for s in run32.null_scores] == [
        s.tobytes() for s in high.null_scores]


@pytest.mark.parametrize("fast", FAST)
def test_float64_observed_scan_copies_once_per_chromosome(monkeypatch, fast):
    betas, locations = _data()
    calls = _counting_copies(monkeypatch)
    _run(betas, locations, NEWER, "values_with_mask", fast)
    # The observed scan copies each chromosome's padded rows once; the
    # permutation scans read the lazy provider, whose rows are private.
    assert len(calls) == locations["chr"].nunique()


# --------------------------------------------------------------------------
# (c) the check in (a) catches a scan that writes caller-owned rows
# --------------------------------------------------------------------------


class _ClaimsEverything(_RowsOf):
    """Mutant: says every source's rows are private, so the scan centres the
    caller's float64 rows in place (the bug S3 must not introduce)."""

    def __init__(self, source):
        super().__init__(source)
        self.private_rows = True

    def __call__(self, a, b):
        return np.asarray(self.source[a:b], dtype=float)


def test_mutant_writing_caller_rows_is_caught(monkeypatch):
    monkeypatch.setattr(coordination, "_RowsOf", _ClaimsEverything)
    betas, locations = _data()
    before = betas.tobytes()
    _run(betas, locations, NEWER, "values_with_mask", "off")
    assert betas.tobytes() != before            # (a) would fail

    betas, locations = _data()
    betas.setflags(write=False)                 # a read-only map: (a) fails loudly
    with pytest.raises(ValueError):
        _run(betas, locations, NEWER, "values_with_mask", "off")
