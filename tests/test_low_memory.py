"""The 2.3.0 memory paths give v2.2.0's numbers bit for bit (P1, P2, P6).

* P2: :class:`~eiger2.core.CentredRows` replaces the axis step's whole-matrix
  centred copy with on-demand thinned rows and blocked loadings, used only
  after a self-test against one larger gemm call.
* P6: in-place centring (mode win) and the streamed adj scan.
* End to end: ``ExecutionConfig(low_memory=True)`` (the default) and
  ``low_memory=False`` (v2.2.0's buffers) give identical runs.
"""

from __future__ import annotations

import platform
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Python"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from region_fdr_data import make_dataset  # noqa: E402

import eiger2.coordination as coordination  # noqa: E402
import eiger2.core as core  # noqa: E402
from eiger2 import ExecutionConfig, RegionFdrConfig, call_coordinated_regions  # noqa: E402
from eiger2.axis import annotate_axes  # noqa: E402
from eiger2.coordination import LEGACY, NEWER, scan_by_chromosome  # noqa: E402
from eiger2.core import (  # noqa: E402
    CentredRows,
    Eiger2Config,
    _concentration_from_loadings,
    _fill_rows,
    _loading_concentration,
    centre_cpgs,
    centre_cpgs_in_place,
    latent_axes,
)


def _matrix(n_rows=2_000, n_samples=13, seed=0, dtype=np.float64):
    rng = np.random.default_rng(seed)
    matrix = rng.random((n_rows, n_samples))
    matrix[rng.random(matrix.shape) < 0.1] = np.nan
    matrix[4, :] = np.nan
    matrix[9, :] = 0.5
    return matrix.astype(dtype)


def _directions(n_samples, k, seed=1):
    rng = np.random.default_rng(seed)
    return np.ascontiguousarray(
        np.linalg.qr(rng.standard_normal((n_samples, k)))[0].T)


def _v220_filled(matrix):
    """v2.2.0's axis matrix: centred in 100,000-row chunks, then zero-filled."""

    residuals = np.empty(matrix.shape, dtype=float)
    for start in range(0, matrix.shape[0], 100_000):
        residuals[start:start + 100_000] = centre_cpgs(matrix[start:start + 100_000])
    residuals[~np.isfinite(residuals)] = 0.0
    return residuals


# --------------------------------------------------------------------------
# in-place centring
# --------------------------------------------------------------------------


@pytest.mark.parametrize("n_samples", [1, 2, 5, 8, 9, 128, 129, 517])
@pytest.mark.parametrize("block_rows", [None, 1, 7, 333])
def test_in_place_centring_is_centre_cpgs(n_samples, block_rows):
    matrix = _matrix(400, n_samples, seed=n_samples)
    values = matrix.copy()
    centre_cpgs_in_place(values, block_rows=block_rows)
    assert values.tobytes() == centre_cpgs(matrix).tobytes()


def test_in_place_centring_needs_float64():
    with pytest.raises(ValueError, match="float64"):
        centre_cpgs_in_place(_matrix(dtype=np.float32))


# --------------------------------------------------------------------------
# CentredRows: thinned rows and blocked loadings
# --------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("stride", [1, 3, 50])
def test_thinned_rows_are_the_v220_rows(monkeypatch, dtype, stride):
    monkeypatch.setattr(core, "CENTRE_BLOCK_ROWS", 17)
    matrix = _matrix(dtype=dtype)
    expected = np.empty(matrix.shape)
    for start in range(0, matrix.shape[0], 100_000):
        expected[start:start + 100_000] = centre_cpgs(matrix[start:start + 100_000])
    got = CentredRows(matrix).thinned(stride)
    assert got.tobytes() == np.ascontiguousarray(expected[::stride]).tobytes()


#: A run either blocks (self-test passed) or falls back to one call; which
#: one depends on the BLAS.
BLOCKED = ("blocked", "whole_after_self_test")

#: Path T bound (P1 M6 fix; author decision 2026-12-11, DECISIONS.md). The
#: self-test compares blocks with one call on its window, not on the whole
#: matrix, and on Linux x86-64 / OpenBLAS (GitHub CI runs 48803620930 and
#: 48830913260; AMD EPYC 7763 and Intel Xeon Platinum 8573C) blocks that pass
#: it can differ from the whole call in the last bits: max relative
#: difference measured 2.8e-16 for the shipped layout, 8.2e-16 for any probed
#: layout (``tools/blas_block_probe.py``). Where blocks are not known to be
#: exact, blocked loadings must lie within this bound of one whole call and
#: give the same kept/deflated verdicts. One call (``whole``,
#: ``whole_after_self_test``) must always be byte-equal.
LOADING_RELATIVE_BOUND = 1e-12
#: Where blocked loadings that pass the self-test have been byte-equal to one
#: whole call in every tested case: macOS arm64 with Accelerate (P1 M6 fix,
#: ``04_paper1/m6_fix/probe_mac_*.json``). Byte equality is asserted there,
#: and only for a ``passed`` verdict (a window of informative rows); a
#: ``failed`` or ``inconclusive`` verdict keeps the blocks (Path T), which are
#: then held to the bound.
BLOCKS_EXACT_HERE = sys.platform == "darwin" and platform.machine() == "arm64"


def _assert_one_call_loadings(got, expected, report):
    """Byte-equal to one whole call, or within the Path T bound (see above)."""

    if _bytes_expected(report):
        assert got.tobytes() == expected.tobytes()
        return
    assert report["verified_identical_to_one_call"] is False
    scale = float(np.abs(expected).max())
    assert float(np.abs(got - expected).max()) <= LOADING_RELATIVE_BOUND * scale
    config = Eiger2Config()
    quantile = config.deflation_concentration_quantile
    cutoff = config.deflation_max_concentration
    assert np.array_equal(
        _concentration_from_loadings(got, quantile) <= cutoff,
        _concentration_from_loadings(expected, quantile) <= cutoff)


@pytest.mark.parametrize("n_rows,block_rows,method", [
    (2_000, 100, BLOCKED),        # 20 blocks; the last one is the 20th exactly
    (2_017, 100, BLOCKED),        # 21 blocks, last one starts at 1917
    (2_000, 500, ("whole",)),     # <= 4 blocks of rows: one call, as v2.2.0
    (401, 100, BLOCKED),
    (400, 100, ("whole",)),
])
@pytest.mark.parametrize("k", [1, 2, 5])
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_loadings_equal_one_call_on_the_whole_matrix(n_rows, block_rows, method, k,
                                                     dtype):
    matrix = _matrix(n_rows, 13, dtype=dtype)
    directions = _directions(13, k)
    rows = CentredRows(matrix, block_rows=block_rows)
    got = rows.loadings(directions)
    _assert_one_call_loadings(got, _v220_filled(matrix) @ directions.T,
                              rows.report)
    assert rows.report["method"] in method
    assert rows.report["verified_identical_to_one_call"] is (
        rows.report["method"] != "blocked")
    if rows.report["method"] == "blocked":
        assert rows.report["self_test"] in ("passed", "failed", "inconclusive")
        assert rows.report["blocked_relative_bound"] == LOADING_RELATIVE_BOUND
        assert "not verified" in rows.report["note"]
        assert rows.report["n_blocks"] == -(-n_rows // block_rows)


def test_loadings_at_the_default_block_size_equal_one_call():
    """BLAS chunk invariance at the block size runs really use (P1 fail-safe 9).

    The cases above use tiny blocks. Here M is the default (65,536 rows at
    100 samples) and the matrix is just over the self-test window, so the
    run's own self-test, and then the blocks, meet the BLAS at full size.
    Whichever method the BLAS allows, the bits must be one call's.
    """

    n_samples = 100
    m = max(core.LOADING_BLOCK_ROWS,
            -(-core.LOADING_MIN_BLOCK_BYTES // (8 * n_samples)))
    n_rows = core.LOADING_SELFTEST_BLOCKS * m + 4_321
    matrix = _matrix(n_rows, n_samples, seed=7)
    directions = _directions(n_samples, 3, seed=8)
    rows = CentredRows(matrix)
    assert rows.block_rows == m
    got = rows.loadings(directions)
    assert rows.report["method"] in BLOCKED
    assert got.tobytes() == (_v220_filled(matrix) @ directions.T).tobytes()


def test_blocks_are_never_small():
    """M is at least LOADING_BLOCK_ROWS and LOADING_MIN_BLOCK_BYTES of rows."""

    assert CentredRows(np.zeros((10, 9))).block_rows == max(
        core.LOADING_BLOCK_ROWS, -(-core.LOADING_MIN_BLOCK_BYTES // 72))
    assert CentredRows(np.zeros((10, 517))).block_rows == core.LOADING_BLOCK_ROWS


def test_self_test_sees_a_kernel_switch_below_the_whole_call():
    """Blocks below a BLAS size threshold are caught when the window is above it.

    Simulated: products of fewer than 1,000 rows carry other last bits. Under
    Path T (P1 M6 fix) the failure is recorded and the blocks are kept.
    """

    class Switching(CentredRows):
        def _product(self, filled, directions):
            out = filled @ directions.T
            return out * (1 + 2**-52) if filled.shape[0] < 1_000 else out

    matrix = _matrix(5_000, 13)
    directions = _directions(13, 1)
    rows = Switching(matrix, block_rows=300)        # window 1,200 rows: above
    got = rows.loadings(directions)
    assert rows.report["method"] == "blocked"
    assert rows.report["self_test"] == "failed"
    assert rows.report["verified_identical_to_one_call"] is False
    expected = _v220_filled(matrix) @ directions.T
    assert got.tobytes() != expected.tobytes()
    _assert_one_call_loadings(got, expected, rows.report)


def test_a_failed_self_test_is_recorded_and_keeps_the_blocks():
    """Path T (P1 M6 fix): no fall-back to the whole filled matrix."""

    class Unreliable(CentredRows):
        """Pretends the BLAS gives fresh M-row arrays other bits."""

        def _product(self, filled, directions):
            out = filled @ directions.T
            if filled.shape[0] == self.block_rows:
                out = out + 1e-15
            return out

        def _filled_whole(self):
            raise AssertionError("the whole filled matrix must not be built")

    matrix = _matrix(2_000, 13)
    directions = _directions(13, 2)
    rows = Unreliable(matrix, block_rows=100)
    got = rows.loadings(directions)
    assert rows.report["method"] == "blocked"
    assert rows.report["self_test"] == "failed"
    assert rows.report["verified_identical_to_one_call"] is False
    assert "offsets [0, 100, 200, 300]" in rows.report["reason"]
    _assert_one_call_loadings(got, _v220_filled(matrix) @ directions.T,
                              rows.report)


class _OrderChanging(CentredRows):
    """A BLAS whose M-row calls sum over samples in another order (P1 M6 fix
    review repro): zero rows come out the same, informative rows do not."""

    def _product(self, filled, directions):
        if filled.shape[0] != self.block_rows:
            return filled @ directions.T
        out = np.zeros((filled.shape[0], directions.shape[0]))
        for j in reversed(range(filled.shape[1])):
            out += filled[:, j:j + 1] * directions[:, j][None, :]
        return out

    def _filled_whole(self):
        raise AssertionError("the whole filled matrix must not be built")


def _degenerate_head(kind, n_rows, head, n_samples=30, seed=1):
    rng = np.random.default_rng(seed)
    matrix = rng.uniform(0, 1, (n_rows, n_samples))
    if kind == "all_missing":
        matrix[:head] = np.nan
    elif kind == "constant":
        matrix[:head] = 0.5
    else:                                   # one observed sample per row
        matrix[:head] = np.nan
        matrix[:head, 0] = 0.3
    return matrix


@pytest.mark.parametrize("kind", ["all_missing", "constant", "one_sample"])
def test_self_test_window_skips_uninformative_rows(kind):
    """A leading window of zero rows must not make the self-test pass."""

    m = 64
    matrix = _degenerate_head(kind, 10 * m, 4 * m)
    directions = _directions(30, 2)
    rows = _OrderChanging(matrix, block_rows=m)
    got = rows.loadings(directions)
    expected = _v220_filled(matrix) @ directions.T
    assert got.tobytes() != expected.tobytes()      # the fake BLAS differs
    assert rows.report["method"] == "blocked"
    assert rows.report["self_test"] == "failed"
    assert rows.report["verified_identical_to_one_call"] is False
    _assert_one_call_loadings(got, expected, rows.report)


@pytest.mark.parametrize("kind", ["all_missing", "constant", "one_sample"])
def test_self_test_is_inconclusive_without_enough_informative_rows(kind):
    m = 64
    matrix = _degenerate_head(kind, 10 * m, 7 * m)  # 3 * m informative rows
    directions = _directions(30, 2)
    rows = _OrderChanging(matrix, block_rows=m)
    got = rows.loadings(directions)
    assert rows.report["method"] == "blocked"
    assert rows.report["self_test"] == "inconclusive"
    assert rows.report["verified_identical_to_one_call"] is False
    assert "informative rows" in rows.report["reason"]
    _assert_one_call_loadings(got, _v220_filled(matrix) @ directions.T,
                              rows.report)


def test_loading_concentration_is_unchanged():
    matrix = _matrix(2_017, 13)
    directions = _directions(13, 3)
    expected = _loading_concentration(_fill_rows(_v220_filled(matrix)), directions,
                                      0.01)
    got = CentredRows(matrix, block_rows=100).loading_concentration(directions, 0.01)
    assert got.tobytes() == expected.tobytes()


# --------------------------------------------------------------------------
# latent_axes and annotate_axes
# --------------------------------------------------------------------------


def _axis_data(seed=5, n_samples=40):
    betas, locations = make_dataset(
        seed=seed, n_samples=n_samples, axis_strength=0.15, axis_fraction=0.05,
        missing_fraction=0.02, chromosomes=(("chr1", 3_200), ("chr2", 3_100)),
    )
    return betas, locations


def _bytes_expected(report):
    """One call, or blocks with a ``passed`` verdict where blocks are exact."""

    return report["method"] != "blocked" or (BLOCKS_EXACT_HERE
                                             and report["self_test"] == "passed")


def _record_loading_reports(monkeypatch):
    """Every ``CentredRows.loadings`` report of the test, in call order."""

    reports: list[dict] = []
    original = CentredRows.loadings

    def recording(self, directions):
        out = original(self, directions)
        reports.append(dict(self.report))
        return out

    monkeypatch.setattr(CentredRows, "loadings", recording)
    return reports


def _small_loading_blocks(monkeypatch, rows):
    monkeypatch.setattr(core, "LOADING_BLOCK_ROWS", rows)
    monkeypatch.setattr(core, "LOADING_MIN_BLOCK_BYTES", 0)


@pytest.mark.parametrize("rule", ["absolute", "relative"])
@pytest.mark.parametrize("masked", [False, True])
@pytest.mark.parametrize("block_rows", [1_000, 1_500])
def test_latent_axes_from_centred_rows(monkeypatch, rule, masked, block_rows):
    _small_loading_blocks(monkeypatch, block_rows)
    betas, _ = _axis_data()
    config = Eiger2Config(deflation_rule=rule, deflation_thin=7)
    mask = None
    if masked:
        mask = np.ones(betas.shape[0], dtype=bool)
        mask[1_000:1_300] = False
    residuals = np.empty(betas.shape)
    residuals[:] = centre_cpgs(betas)
    whole = latent_axes(residuals, config, row_mask=mask, allow_relaxation=False,
                        overwrite_residuals=True)
    reports = _record_loading_reports(monkeypatch)
    rows = CentredRows(betas)
    blocked = latent_axes(rows, config, row_mask=mask, allow_relaxation=False,
                          overwrite_residuals=True)
    assert rows.report["method"] in BLOCKED and reports
    assert whole.candidates.shape[0] >= 1
    # Independent of the loadings: the thinned-row SVD.
    for field in ("candidates", "singular"):
        assert getattr(whole, field).tobytes() == getattr(blocked, field).tobytes()
    assert whole.verdicts == blocked.verdicts
    for field in ("deflation_mask", "basis"):           # follow the verdicts
        assert getattr(whole, field).tobytes() == getattr(blocked, field).tobytes()
    if all(_bytes_expected(report) for report in reports):
        assert whole.concentration.tobytes() == blocked.concentration.tobytes()
        assert whole.diagnostics == blocked.diagnostics
        return
    # Path T: concentration within the loading bound; the diagnostics that
    # print it (rounded to 4 places) or derive from it within rounding.
    scale = float(np.abs(whole.concentration).max())
    assert float(np.abs(whole.concentration - blocked.concentration).max()) <= (
        LOADING_RELATIVE_BOUND * scale)
    derived = ("loading_concentration", "near_cutoff_components",
               "deflation_boundary", "deflation_null_concentration")
    assert {k: v for k, v in whole.diagnostics.items() if k not in derived} == {
        k: v for k, v in blocked.diagnostics.items() if k not in derived}
    assert np.allclose(whole.diagnostics["loading_concentration"],
                       blocked.diagnostics["loading_concentration"],
                       rtol=0, atol=1e-4)


@pytest.mark.parametrize("mode", ["descriptive", "experimental_inference"])
def test_annotate_axes_low_memory_is_identical(monkeypatch, mode):
    _small_loading_blocks(monkeypatch, 1_000)
    betas, _ = _axis_data()
    regions = np.array([[100, 110], [2_000, 2_013], [5_000, 5_020]])
    columns, manifest = annotate_axes(betas, regions, mode=mode)
    report: dict = {}
    columns_low, manifest_low = annotate_axes(betas, regions, mode=mode,
                                              low_memory=True, report=report)
    assert manifest == manifest_low
    assert manifest["n_axes"] >= 1
    for name, values in columns.items():
        assert pd.Series(values).equals(pd.Series(columns_low[name])), name
    assert report["method"] in BLOCKED and report["block_rows"] == 1_000
    whole_report: dict = {}
    annotate_axes(betas, regions, mode=mode, report=whole_report)
    assert whole_report == {"method": "whole_copy"}


# --------------------------------------------------------------------------
# scans
# --------------------------------------------------------------------------


@pytest.fixture
def small_blocks(monkeypatch):
    monkeypatch.setattr(coordination, "SCAN_BLOCK_ROWS", 23)
    monkeypatch.setattr(core, "CENTRE_BLOCK_ROWS", 19)


@pytest.mark.parametrize("profile", [
    NEWER, replace(NEWER, window=1), replace(NEWER, statistic="covariance"),
    LEGACY, replace(LEGACY, impute_row_means=False),
], ids=["win", "win_window1", "win_covariance", "adj", "adj_no_impute"])
def test_low_memory_scan_is_identical(small_blocks, profile):
    betas, locations = make_dataset(seed=3, n_samples=9, missing_fraction=0.0
                                    if not profile.impute_row_means else 0.05,
                                    chromosomes=(("chr1", 3_100), ("chr2", 410)))
    # The last rows become a 7-row and a 1-row chromosome.
    locations.loc[locations.index[-8:], "chr"] = ["chr3"] * 7 + ["chr4"]
    betas.setflags(write=False)                 # in-place work must copy

    def provider(a, b):
        return np.asarray(betas[a:b], dtype=float)

    old = scan_by_chromosome(provider, locations, profile, seed=4,
                             keep_statistic=True)
    new = scan_by_chromosome(provider, locations, profile, seed=4,
                             keep_statistic=True, low_memory=True)
    assert old.statistic.tobytes() == new.statistic.tobytes()
    assert old.regions.tobytes() == new.regions.tobytes()
    assert old.areas.tobytes() == new.areas.tobytes()
    assert old.threshold == new.threshold
    assert old.diagnostics == new.diagnostics


# --------------------------------------------------------------------------
# end to end
# --------------------------------------------------------------------------


def _strip(manifest):
    return {k: v for k, v in manifest.items()
            if k not in ("execution", "memory", "reproducibility", "timing",
                         "peak_rss_mb")}


@pytest.mark.parametrize("options", [
    {},
    {"profile": LEGACY},
    {"mask_mode": "mask_fixed"},
    {"profile": LEGACY, "mask_mode": "mask_fixed", "permutation_chunk_rows": 7},
    {"storage_dtype": "float32", "permutation_chunk_rows": 1_000},
    {"axis_mode": "experimental_inference"},
    {"scan_mode": "whole"},
], ids=["win", "adj", "win_mask_fixed", "adj_mask_fixed_chunk7", "float32",
        "experimental", "whole"])
def test_low_memory_runs_equal_v220_memory_runs(monkeypatch, small_blocks, options):
    _small_loading_blocks(monkeypatch, 1_000)
    betas, locations = _axis_data(seed=11, n_samples=12)
    config = RegionFdrConfig(fdr_replicates=3, **options)
    low = call_coordinated_regions(betas, locations, config=config)
    high = call_coordinated_regions(betas, locations, config=config,
                                    execution=ExecutionConfig(low_memory=False))
    assert low.regions.equals(high.regions)
    assert low.permutations.equals(high.permutations)
    assert [s.tobytes() for s in low.null_scores] == [
        s.tobytes() for s in high.null_scores]
    assert _strip(low.manifest) == _strip(high.manifest)
    assert low.manifest["execution"]["low_memory"] is True
    paths = low.manifest["memory"]["paths"]
    assert paths["low_memory"] is True
    whole = options.get("scan_mode") == "whole"
    assert paths["permutation"] == ("genome_buffer" if whole
                                    else "lazy_per_chromosome")
    assert paths["axis_loadings"]["method"] in (*BLOCKED, "not_computed")
    if paths["axis_loadings"]["method"] in BLOCKED:
        assert paths["axis_loadings"]["verified_identical_to_one_call"] is (
            paths["axis_loadings"]["method"] != "blocked")
    assert high.manifest["memory"]["paths"] == {
        "low_memory": False, "permutation": "genome_buffer", "scan": "v2.2.0",
        "axis_loadings": {"method": "whole_copy"}}


def test_low_memory_run_reads_a_read_only_matrix():
    betas, locations = _axis_data(seed=12, n_samples=12)
    betas.setflags(write=False)
    run = call_coordinated_regions(betas, locations,
                                   config=RegionFdrConfig(fdr_replicates=2))
    assert run.manifest["memory"]["paths"]["permutation"] == "lazy_per_chromosome"
