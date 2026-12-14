"""The v3 research engine (``eiger2.v3``; ``eiger2 call --engine v3``).

What these tests hold the engine to:

* the random stream is Philox4x32-10 (Random123 known answers) and the row
  shuffle is the documented one (an independent Python reference);
* the top-K quantile equals ``np.quantile`` bit for bit (the sign of a
  zero aside);
* the pair statistic equals v2's numpy code bit for bit, for float64,
  float32 and uint8-coded rows, with and without missing values;
* the observed scan agrees with v2's: the same threshold (bit for bit at
  float64), the same regions, the same bookkeeping;
* a permuted scan agrees, to rounding, with v2's scan of the same permuted
  matrix built outside the engine (same regions and bookkeeping);
* no result depends on threads, ``chunk_rows``, worker processes, the exact
  skips, or how the values are stored (floats or codes);
* the legacy profile never reaches the engine, and a run without the engine
  selector never imports it.
"""

from __future__ import annotations

import contextlib
import json
import subprocess
import sys
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from region_fdr_data import make_dataset

pytest.importorskip("numba")

from eiger2 import cli  # noqa: E402
from eiger2.convert import ConvertError, build_codes  # noqa: E402
from eiger2.coordination import (  # noqa: E402
    CandidateThresholdError,
    RegionFdrConfig,
    ScanGeometry,
    call_coordinated_regions,
    profile_for_mode,
    scan_by_chromosome,
)
from eiger2.core import (  # noqa: E402
    _pair_statistic_numpy,
    _standardise_locations,
    centre_cpgs,
)
from eiger2.execution import ExecutionConfig  # noqa: E402
from eiger2.fastpath import pairwise_plan  # noqa: E402
from eiger2.v3 import EngineConfig  # noqa: E402
from eiger2.v3 import engine as v3engine  # noqa: E402
from eiger2.v3 import rng as stream  # noqa: E402
from eiger2.v3.quantile import TopK, buffer_size  # noqa: E402
from eiger2.v3.storage import CodedMatrix, StoredRows, load_matrix  # noqa: E402

CHROMOSOMES = (("chr1", 3_400), ("chr2", 3_100), ("chr3", 900))


def dataset(seed=11, n_samples=24, missing=0.04, **kwargs):
    return make_dataset(seed, n_samples=n_samples, chromosomes=CHROMOSOMES,
                        missing_fraction=missing, **kwargs)


def run_v3(betas, locations, config, engine=None, **execution):
    return call_coordinated_regions(
        betas, locations, config=config, engine=engine or EngineConfig(),
        execution=ExecutionConfig(**execution) if execution else None)


def same_run(a, b) -> bool:
    return (a.regions.equals(b.regions) and a.permutations.equals(b.permutations)
            and len(a.null_scores) == len(b.null_scores)
            and all(x.tobytes() == y.tobytes()
                    for x, y in zip(a.null_scores, b.null_scores, strict=True)))


# --------------------------------------------------------------------------
# the random stream
# --------------------------------------------------------------------------


def test_philox_known_answers_python_and_compiled():
    k = stream.kernels()
    assert len(stream.KNOWN_ANSWERS) == 3
    for counter, key, expected in stream.KNOWN_ANSWERS:
        assert stream.philox4x32_10(counter, key) == tuple(expected)
        got = k["philox"](*(np.uint64(v) for v in counter),
                          *(np.uint64(v) for v in key))
        assert tuple(int(v) for v in got) == tuple(expected)


def test_philox_compiled_equals_python_on_random_words():
    r = np.random.default_rng(5)
    counters = r.integers(0, 2 ** 32, size=(500, 4), dtype=np.uint64)
    keys = r.integers(0, 2 ** 32, size=(500, 2), dtype=np.uint64)
    # the corners of the word range
    counters[:4] = [[0, 0, 0, 0], [2 ** 32 - 1] * 4, [1, 0, 0, 0], [0, 0, 0, 1]]
    out = np.zeros((500, 4), dtype=np.uint64)
    stream.kernels()["philox_table"](counters, keys, out)
    for i in range(500):
        expected = stream.philox4x32_10([int(v) for v in counters[i]],
                                        [int(v) for v in keys[i]])
        assert tuple(int(v) for v in out[i]) == expected


@pytest.mark.parametrize("n", [1, 2, 3, 7, 20, 100, 374, 1000])
def test_shuffle_equals_python_reference(n):
    shuffle = stream.kernels()["shuffle_positions"]
    for seed, b, row, key in [(1, 1, 0, 0), (1, 2, 0, 0), (2 ** 32 - 1, 99, 5, 7),
                              (7, 3, 2_000_000, 2 ** 64 - 1),
                              (0, 0, 123, stream.chromosome_key("chr21"))]:
        positions = np.arange(n, dtype=np.int64)
        shuffle(positions, n, np.uint64(seed), np.uint64(b), np.uint64(row),
                np.uint64(key & 0xFFFFFFFF), np.uint64(key >> 32))
        assert positions.tolist() == stream.permutation_reference(
            n, seed, b, row, key)
        assert sorted(positions.tolist()) == list(range(n))


def test_shuffle_streams_differ_by_every_key_part():
    base = stream.permutation_reference(50, 1, 1, 0, 9)
    assert base != stream.permutation_reference(50, 2, 1, 0, 9)
    assert base != stream.permutation_reference(50, 1, 2, 0, 9)
    assert base != stream.permutation_reference(50, 1, 1, 1, 9)
    assert base != stream.permutation_reference(50, 1, 1, 0, 10)
    assert base != stream.permutation_reference(50, 1, 1, 0, 9 + 2 ** 32)


def test_shuffle_is_uniform_over_small_permutations():
    """Every one of the 24 orders of 4 values, about equally often."""

    shuffle = stream.kernels()["shuffle_positions"]
    counts: dict[tuple, int] = {}
    n_rows = 24_000
    for row in range(n_rows):
        positions = np.arange(4, dtype=np.int64)
        shuffle(positions, 4, np.uint64(3), np.uint64(1), np.uint64(row),
                np.uint64(1), np.uint64(2))
        counts[tuple(positions)] = counts.get(tuple(positions), 0) + 1
    assert len(counts) == 24
    expected = n_rows / 24
    chi2 = sum((c - expected) ** 2 / expected for c in counts.values())
    assert chi2 < 60.0          # 23 degrees of freedom: P(chi2 > 60) < 1e-4


def test_bounded_draw_rejection_loop_runs_and_matches_the_reference():
    """The Lemire rejection fires with probability about s / 2**32 per draw,
    so a shuffle of 2**19 positions meets it about 30 times. The compiled
    loop must then agree with an independent replay of the documented rule,
    which also counts the rejections (so the test knows the loop ran)."""

    n, seed, b, row, key = 2 ** 19, 5, 3, 7, stream.chromosome_key("chr2")
    words: list[int] = []
    state = {"call": 0, "rejected": 0}

    def word() -> int:
        if not words:
            words.extend(stream.philox4x32_10(
                (state["call"], row, key & 0xFFFFFFFF, key >> 32), (seed, b)))
            state["call"] += 1
        return words.pop(0)

    order = list(range(n))
    for i in range(n - 1, 0, -1):
        s = i + 1
        m = word() * s
        while (m & 0xFFFFFFFF) < (2 ** 32 - s) % s:
            state["rejected"] += 1
            m = word() * s
        j = m >> 32
        order[i], order[j] = order[j], order[i]
    assert state["rejected"] >= 5
    positions = np.arange(n, dtype=np.int64)
    stream.kernels()["shuffle_positions"](
        positions, n, np.uint64(seed), np.uint64(b), np.uint64(row),
        np.uint64(key & 0xFFFFFFFF), np.uint64(key >> 32))
    assert positions.tolist() == order
    assert stream.permutation_reference(n, seed, b, row, key) == order


def test_seed_must_fit_the_key():
    assert stream.check_seed(0, 99) == 0
    assert stream.check_seed(2 ** 32 - 1, 99) == 2 ** 32 - 1
    for bad in (-1, 2 ** 32, 1.5, True, "1"):
        with pytest.raises(ValueError):
            stream.check_seed(bad, 99)
    with pytest.raises(ValueError):
        stream.check_seed(1, 2 ** 32)


def test_chromosome_keys_are_stable_and_distinct():
    import hashlib

    name = "chr21"
    expected = int.from_bytes(hashlib.sha256(name.encode()).digest()[:8], "little")
    assert stream.chromosome_key(name) == expected
    keys = stream.chromosome_keys([f"chr{i}" for i in range(1, 23)] + ["chrX"])
    assert len(set(keys.tolist())) == 23
    with pytest.raises(ValueError):
        stream.chromosome_keys(["chr1", "chr1"])


def test_stream_description_names_the_generator_and_layout():
    description = stream.stream_description()
    text = json.dumps(description)
    assert stream.GENERATOR in text and stream.STREAM_LAYOUT in text
    assert stream.selftest()["status"] == "passed"


# --------------------------------------------------------------------------
# the quantile
# --------------------------------------------------------------------------


@pytest.mark.parametrize("q", [0.995, 0.9, 0.5, 0.999, 0.9999])
def test_topk_quantile_is_numpy_quantile(q):
    r = np.random.default_rng(int(q * 1e4))
    for case in range(60):
        n = int(r.choice([1, 2, 3, 5, 199, 200, 201, 1000, 20_001, 150_000]))
        values = r.normal(size=n)
        if case % 3 == 0:
            values = np.round(values, 1)           # many ties
        if case % 7 == 0:
            values[:] = 0.25                       # all equal
        top = TopK(n + int(r.integers(0, 500)), q)
        start = 0
        while start < n:
            size = int(r.integers(1, max(2, n // 3 + 2)))
            piece = values[start:start + size]
            start += size
            if case % 2:
                top.add(piece[piece > top.cutoff], n_finite=piece.size)
            else:
                top.add(piece)
        got, expected = top.quantile(), float(np.quantile(values, q))
        # Bit for bit, except the sign of a zero: -0.0 and +0.0 are equal, so
        # which of them a sort puts first is not defined (numpy's either).
        assert got == expected
        assert got.hex() == expected.hex() or expected == 0.0


def test_scan_results_do_not_depend_on_topk_compaction(monkeypatch):
    """With no spare room the top-K buffer compacts and filters by its
    cutoff inside every scan; the results must not change."""

    from eiger2.v3 import quantile

    betas, locations = dataset(n_samples=22)
    config = RegionFdrConfig(fdr_replicates=3, axis_mode="off")
    base = run_v3(betas, locations, config)
    monkeypatch.setattr(quantile, "MIN_SPARE", 0)
    monkeypatch.setattr(quantile, "MARGIN", 0)
    assert quantile.TopK(48_000, 0.995).capacity < 600
    assert same_run(base, run_v3(betas, locations, config, threads=2))


def test_topk_refuses_more_values_than_its_bound():
    top = TopK(10, 0.9)
    top.add(np.arange(10.0))
    with pytest.raises(RuntimeError):
        top.add(np.array([1.0]))
    with pytest.raises(ValueError):
        TopK(10, 0.9).quantile()
    assert buffer_size(1000, 0.995) < 20


# --------------------------------------------------------------------------
# the pair statistic
# --------------------------------------------------------------------------


def _moments(k, stored, lut):
    rows = stored.shape[0]
    n_obs = np.zeros(rows, dtype=np.int32)
    mean, s1, var = np.zeros(rows), np.zeros(rows), np.zeros(rows)
    lows, highs = np.zeros(1), np.zeros(1)
    k.row_moments(stored, lut, False, n_obs, mean, s1, var,
                  *pairwise_plan(stored.shape[1]), rows, lows, highs)
    return n_obs, mean, s1, var


@pytest.mark.parametrize("n", [5, 7, 8, 9, 20, 100, 128, 129, 374, 1030])
@pytest.mark.parametrize("statistic", ["correlation", "covariance"])
def test_pair_statistic_is_v2_bit_for_bit(n, statistic):
    k = v3engine._kernels()
    r = np.random.default_rng(n)
    x = np.clip(r.normal(0.5, 0.2, size=(120, n)), 0, 1)
    x[10:40][r.random((30, n)) < 0.2] = np.nan      # scattered gaps
    x[50] = np.nan                                  # an empty row
    x[60] = 0.5                                     # a constant row
    x[70, : n - 2] = np.nan                         # below min_paired
    coarse = np.round(x * 250) / 250
    codes, lut = build_codes(coarse)
    variants = [(x, np.zeros(256), x),
                (x.astype(np.float32), np.zeros(256),
                 x.astype(np.float32).astype(np.float64)),
                (codes, np.ascontiguousarray(lut, dtype=np.float64), coarse)]
    left = np.r_[np.arange(119), r.integers(0, 120, 200)].astype(np.int64)
    right = np.r_[np.arange(1, 120), r.integers(0, 120, 200)].astype(np.int64)
    for stored, table, values in variants:
        _n_obs, mean, s1, var = _moments(k, stored, table)
        out = np.empty(left.size)
        k.pair_rows(stored, table, mean, s1, var, left, right,
                    statistic == "correlation", 0.0, 5, out, *pairwise_plan(n))
        residuals = centre_cpgs(values)
        with np.errstate(all="ignore"):
            reference = _pair_statistic_numpy(residuals[left], residuals[right],
                                              statistic, 5)
        assert out.tobytes() == reference.tobytes()
        assert np.isfinite(reference).sum() > 100


def test_row_moments_round_to_float32_like_a_float32_matrix():
    k = v3engine._kernels()
    x = np.random.default_rng(0).random((50, 33))
    x[3, 4] = np.nan
    rows = 50
    plan = pairwise_plan(33)
    out = []
    for stored, round32 in ((x, True), (x.astype(np.float32), False)):
        n_obs = np.zeros(rows, dtype=np.int32)
        mean, s1, var = np.zeros(rows), np.zeros(rows), np.zeros(rows)
        k.row_moments(stored, np.zeros(256), round32, n_obs, mean, s1, var,
                      *plan, 7, np.zeros(8), np.zeros(8))
        out.append((n_obs.tobytes(), mean.tobytes(), s1.tobytes(), var.tobytes()))
    assert out[0] == out[1]


def test_s0_offsets_the_variances():
    k = v3engine._kernels()
    x = np.random.default_rng(1).random((40, 30))
    _n, mean, s1, var = _moments(k, x, np.zeros(256))
    left = np.arange(39, dtype=np.int64)
    right = left + 1
    plan = pairwise_plan(30)
    cov = np.empty(39)
    k.pair_rows(x, np.zeros(256), mean, s1, var, left, right, False, 0.0, 5,
                cov, *plan)
    out = np.empty(39)
    k.pair_rows(x, np.zeros(256), mean, s1, var, left, right, True, 0.05, 5,
                out, *plan)
    v = np.var(x, axis=1, ddof=1)
    expected = cov / np.sqrt((v[:-1] + 0.05) * (v[1:] + 0.05))
    np.testing.assert_allclose(out, expected, rtol=1e-12)


# --------------------------------------------------------------------------
# the kernel self-test
# --------------------------------------------------------------------------


def test_selftest_passes_and_is_never_passed_on_degenerate_rows():
    assert v3engine.selftest()["status"] == "passed"
    constant = np.full((48, 20), 0.5)
    report = v3engine.selftest(matrices=[constant])
    assert report["status"] == "inconclusive"
    empty = np.full((48, 20), np.nan)
    assert v3engine.selftest(matrices=[empty])["status"] == "inconclusive"
    # fully observed rows only: nothing tests the missing-value path
    full = np.random.default_rng(0).random((48, 20))
    assert v3engine.selftest(matrices=[full])["status"] == "inconclusive"


def test_engine_does_not_run_when_its_selftest_is_not_passed(monkeypatch):
    monkeypatch.setitem(v3engine._STATE, "selftest",
                        {"status": "inconclusive", "reason": "forced"})
    betas, locations = dataset()
    with pytest.raises(v3engine.EngineError, match="self-test"):
        run_v3(betas, locations, RegionFdrConfig(fdr_replicates=2))


# --------------------------------------------------------------------------
# a whole run against v2
# --------------------------------------------------------------------------


@pytest.mark.parametrize("n_samples,missing", [(20, 0.0), (24, 0.04),
                                               (61, 0.1), (140, 0.02)])
def test_observed_scan_agrees_with_v2_at_float64(n_samples, missing):
    betas, locations = dataset(n_samples=n_samples, missing=missing)
    config = RegionFdrConfig(fdr_replicates=3, random_seed=1,
                             storage_dtype="float64")
    v2 = call_coordinated_regions(betas, locations, config=config)
    v3 = run_v3(betas, locations, config, EngineConfig(storage="float64"))
    a, b = v2.manifest["observed_scan"], v3.manifest["observed_scan"]
    assert float(a["scan_threshold"]).hex() == float(b["scan_threshold"]).hex()
    assert a["diagnostics"] == b["diagnostics"]
    assert a["n_candidate_edges"] == b["n_candidate_edges"]
    assert a["n_eligible_edges"] == b["n_eligible_edges"]
    assert len(v2.regions) > 0
    structural = ["region_id", "chr", "start", "end", "cpg_index_start",
                  "cpg_index_end", "n_cpgs"]
    structural = [c for c in structural if c in v2.regions]
    assert v2.regions[structural].equals(v3.regions[structural])
    np.testing.assert_allclose(v3.regions["region_score"],
                               v2.regions["region_score"], rtol=0, atol=1e-11)
    axis = [c for c in v2.regions if c.startswith("axis")]
    assert axis and all(v2.regions[c].equals(v3.regions[c]) for c in axis)
    assert v3.manifest["input"] | {"storage_dtype": 0, "stored_as": 0} == (
        v2.manifest["input"] | {"storage_dtype": 0, "stored_as": 0})


def _reference_scan(matrix, locations, profile, seed):
    frame = _standardise_locations(locations, len(matrix))
    return scan_by_chromosome(
        lambda start, stop: np.asarray(matrix[start:stop], dtype=float),
        frame, profile, seed=seed, keep_statistic=True,
        geometry=ScanGeometry(frame))


@pytest.mark.parametrize("window", [1, 2, 3, 4, 5, 6])
def test_edge_statistic_agrees_with_v2_for_every_window(window):
    betas, locations = make_dataset(
        11, n_samples=30, missing_fraction=0.05,
        chromosomes=(("chr1", 6_300), ("chr2", 5_200), ("chr3", 900)))
    profile = replace(profile_for_mode("win"), window=window)
    config = RegionFdrConfig(profile=profile, fdr_replicates=2,
                             storage_dtype="float64", discovery_only=True,
                             axis_mode="off")
    reference = _reference_scan(betas, locations, profile, 1)
    prepared, _index, _summary, _axis = v3engine._prepare(
        betas, locations, config, EngineConfig(storage="float64"), 512,
        lambda _m: None)
    scanner = v3engine.Scanner(prepared, config,
                               EngineConfig(storage="float64", chunk_rows=512))
    result = scanner.scan(0)
    assert float(result.threshold).hex() == float(reference.threshold).hex()
    assert np.array_equal(np.isnan(result.statistic),
                          np.isnan(reference.statistic))
    finite = np.isfinite(reference.statistic)
    assert finite.sum() > 5000
    assert np.max(np.abs(result.statistic[finite]
                         - reference.statistic[finite])) <= 1e-12
    assert np.array_equal(result.regions, reference.regions)
    assert result.diagnostics == reference.diagnostics


@pytest.mark.parametrize("b", [1, 2, 3])
@pytest.mark.parametrize("mask_mode", ["values_with_mask", "mask_fixed"])
def test_permuted_scan_is_v2s_scan_of_the_reference_permuted_matrix(mask_mode, b):
    """Build permutation b outside the engine (pure-Python stream), scan it
    with v2's scan at seed ``random_seed + b``, compare with the engine.

    The permuted matrix itself must be equal byte for byte. The scan agrees
    to rounding, not bit for bit: the engine centres a permuted row with the
    stored row's mean, v2 with the permuted row's own, and the two means can
    differ in the last bit (DESIGN_v2 section 4)."""

    betas, locations = dataset(n_samples=22, missing=0.05)
    frame = _standardise_locations(locations, len(betas))
    config = RegionFdrConfig(fdr_replicates=2, random_seed=4,
                             permutation_seed=17, storage_dtype="float64",
                             mask_mode=mask_mode, axis_mode="off")
    engine = EngineConfig(storage="float64", exact_skips=False)
    prepared, _i, _s, _a = v3engine._prepare(betas, locations, config, engine,
                                             300, lambda _m: None)
    scanner = v3engine.Scanner(prepared, config, engine)
    permuted = np.empty_like(betas)
    starts = {name: start for name, start, _end in prepared.blocks}
    for g in range(len(betas)):
        name = frame["chr"].iloc[g]
        key = stream.chromosome_key(str(name))
        row = betas[g]
        if mask_mode == "mask_fixed":
            observed = np.flatnonzero(np.isfinite(row))
            order = stream.permutation_reference(observed.size, 17, b,
                                                 g - starts[name], key)
            out = row.copy()
            out[observed] = row[observed[order]]
        else:
            order = stream.permutation_reference(row.size, 17, b,
                                                 g - starts[name], key)
            out = row[order]
        permuted[g] = out
    reference = _reference_scan(permuted, locations, config.profile, 4 + b)
    result = scanner.scan(b, keep_statistic=True)
    assert abs(result.threshold - reference.threshold) <= 1e-13
    finite = np.isfinite(reference.statistic)
    assert np.array_equal(np.isnan(result.statistic), ~finite)
    assert np.max(np.abs(result.statistic[finite]
                         - reference.statistic[finite])) <= 1e-12
    assert np.array_equal(result.regions, reference.regions)
    np.testing.assert_allclose(result.areas, reference.areas, atol=1e-11, rtol=0)
    assert result.n_candidate_edges == reference.n_candidate_edges
    assert result.diagnostics == reference.diagnostics
    if mask_mode == "mask_fixed":
        assert np.array_equal(np.isnan(scanner.permuted_matrix(b)),
                              np.isnan(betas))
    # the engine's own buffer holds exactly the reference permutation
    assert scanner.permuted_matrix(b).tobytes() == permuted.tobytes()
    # the multiset of each row's values is unchanged
    assert np.array_equal(np.sort(scanner.permuted_matrix(b), axis=1),
                          np.sort(betas, axis=1), equal_nan=True)


def test_padding_rows_carry_their_own_chromosomes_permutation():
    betas, locations = dataset(missing=0.0)
    config = RegionFdrConfig(fdr_replicates=2, storage_dtype="float64")
    engine = EngineConfig(storage="float64")
    prepared, _i, _s, _a = v3engine._prepare(betas, locations, config, engine,
                                             100, lambda _m: None)
    scanner = v3engine.Scanner(prepared, config, engine)
    whole = scanner.permuted_matrix(1)
    # chr2's padded block: rows 3396..6504; a piece starting mid-chunk
    piece = scanner._permuted_rows(1, 3_396, 6_504).copy()
    assert np.array_equal(piece, whole[3_396:6_504])
    assert not np.array_equal(whole, betas)
    with pytest.raises(ValueError, match="do not fit"):
        scanner._permuted_rows(1, 0, prepared.n_cpg)


def test_float32_storage_matches_v2_at_float32():
    betas, locations = dataset(n_samples=40)
    config = RegionFdrConfig(fdr_replicates=3, storage_dtype="float32")
    v2 = call_coordinated_regions(betas, locations, config=config)
    v3 = run_v3(betas, locations, config)             # default storage
    assert v3.manifest["settings"]["storage_dtype"] == "float32"
    a, b = v2.manifest["observed_scan"], v3.manifest["observed_scan"]
    assert float(a["scan_threshold"]).hex() == float(b["scan_threshold"]).hex()
    assert a["diagnostics"] == b["diagnostics"]
    assert v2.regions[["cpg_index_start", "cpg_index_end"]].equals(
        v3.regions[["cpg_index_start", "cpg_index_end"]])
    # float32 values given directly are the same run
    assert same_run(v3, run_v3(betas.astype(np.float32), locations, config))


# --------------------------------------------------------------------------
# what no result may depend on
# --------------------------------------------------------------------------


@pytest.fixture(scope="module")
def invariance_base():
    betas, locations = dataset(n_samples=26, missing=0.05)
    config = RegionFdrConfig(fdr_replicates=5, random_seed=2, permutation_seed=3)
    return betas, locations, config, run_v3(betas, locations, config, threads=1)


@pytest.mark.parametrize("threads,chunk", [(2, 4096), (4, 131072), (3, 1),
                                           (2, 37), (4, 3400)])
def test_results_do_not_depend_on_threads_or_chunk(invariance_base, threads,
                                                   chunk):
    betas, locations, config, base = invariance_base
    other = run_v3(betas, locations, config, EngineConfig(chunk_rows=chunk),
                   threads=threads)
    assert same_run(base, other)
    assert len(base.regions) > 0 and base.manifest["status"] == "ok"


def test_results_do_not_depend_on_workers(invariance_base):
    betas, locations, config, base = invariance_base
    for workers, threads in ((2, 1), (3, 2)):
        other = run_v3(betas, locations, config, workers=workers,
                       threads=threads)
        assert other.manifest["execution"]["resolved"][
            "permutation_runner"] == "workers"
        assert same_run(base, other)


def test_exact_skips_change_no_result(invariance_base):
    betas, locations, config, base = invariance_base
    full = run_v3(betas, locations, config, EngineConfig(exact_skips=False),
                  threads=2)
    assert base.regions.equals(full.regions)
    assert all(x.tobytes() == y.tobytes() for x, y in
               zip(base.null_scores, full.null_scores, strict=True))
    drop = ["n_candidate_edges"]
    assert base.permutations.drop(columns=drop).equals(
        full.permutations.drop(columns=drop))
    # the documented difference: with skips, permuted candidate edges are
    # counted in runs that can hold a region only
    assert (base.permutations["n_candidate_edges"]
            <= full.permutations["n_candidate_edges"]).all()
    skips = base.manifest["engine"]["exact_skips"]
    assert skips["enabled"] and "min_cpgs" not in skips["lag_pairs"]
    assert full.manifest["engine"]["exact_skips"][
        "permuted_n_candidate_edges_scope"] == "all eligible edges"


def test_row_order_of_the_input_does_not_matter(invariance_base):
    betas, locations, config, base = invariance_base
    order = np.random.default_rng(0).permutation(len(betas))
    other = run_v3(betas[order], locations.iloc[order].reset_index(drop=True),
                   config, threads=2)
    assert same_run(base, other)


def test_permutation_seed_changes_the_permutations_only(invariance_base):
    betas, locations, config, base = invariance_base
    other = run_v3(betas, locations, replace(config, permutation_seed=4),
                   threads=2)
    assert base.regions["region_score"].equals(other.regions["region_score"])
    assert not base.permutations["scan_threshold"].equals(
        other.permutations["scan_threshold"])


def test_discovery_only_and_min_sample_fraction():
    betas, locations = dataset(missing=0.1)
    config = RegionFdrConfig(discovery_only=True, min_sample_fraction=0.8,
                             storage_dtype="float64")
    v2 = call_coordinated_regions(betas, locations, config=config)
    v3 = run_v3(betas, locations, config, EngineConfig(storage="float64"))
    assert v3.manifest["status"] == "discovery_only"
    assert v2.manifest["input"]["n_cpg_dropped_min_sample_fraction"] > 0
    assert (v2.manifest["input"]["n_cpg_dropped_min_sample_fraction"]
            == v3.manifest["input"]["n_cpg_dropped_min_sample_fraction"])
    assert v2.regions[["cpg_index_start", "cpg_index_end"]].equals(
        v3.regions[["cpg_index_start", "cpg_index_end"]])
    assert (v2.manifest["observed_scan"]["scan_threshold"]
            == v3.manifest["observed_scan"]["scan_threshold"])


# --------------------------------------------------------------------------
# uint8 codes
# --------------------------------------------------------------------------


def _coded(tmp_path, betas, lut_dtype=np.float64):
    coarse = np.round(betas * 100) / 100
    codes, lut = build_codes(coarse)
    np.save(tmp_path / "x.npy", codes)
    np.save(tmp_path / "x.lut.npy", lut.astype(lut_dtype))
    return coarse, tmp_path / "x.npy", tmp_path / "x.lut.npy"


@pytest.mark.parametrize("storage", ["float64", "float32"])
def test_coded_input_is_the_same_run_as_its_decoded_values(tmp_path, storage):
    betas, locations = dataset(n_samples=26)
    coarse, path, lut_path = _coded(tmp_path, betas)
    coded = load_matrix(path, lut_path=lut_path, storage=storage)
    assert isinstance(coded, CodedMatrix) and coded.codes.dtype == np.uint8
    config = RegionFdrConfig(fdr_replicates=3)
    engine = EngineConfig(storage=storage)
    from_codes = run_v3(coded, locations, config, engine, threads=2)
    from_floats = run_v3(coarse, locations, config, engine, threads=2)
    assert same_run(from_codes, from_floats)
    assert from_codes.manifest["input"]["stored_as"] == "uint8 codes"
    in_workers = run_v3(coded, locations, config, engine, workers=2)
    assert same_run(from_codes, in_workers)
    assert in_workers.manifest["execution"]["resolved"]["worker_run"][
        "matrix_shared_as"] == "input memory map"


def test_code_decoding_is_exactly_the_table(tmp_path):
    """G4: a decoded value is the table entry, bit for bit, at both storage
    precisions (the table is rounded as v2's decode rounds it)."""

    r = np.random.default_rng(3)
    values = r.random(200)                       # 200 arbitrary doubles
    lut = np.full(256, np.nan)
    lut[:200] = values
    codes = r.integers(0, 200, size=(300, 17)).astype(np.uint8)
    codes[r.random(codes.shape) < 0.1] = 255
    coded = CodedMatrix(codes, lut)
    coded.check_codes()
    for storage in ("float64", "float32"):
        rows = StoredRows(coded, storage)[0:300]
        expected = lut.astype(storage)[codes]
        assert rows.dtype == np.dtype(storage)
        assert rows.tobytes() == expected.tobytes()
        # and the kernels read the same values
        k = v3engine._kernels()
        table = v3engine.storage_lut(lut, storage)
        n_obs, mean, _s1, _var = _moments(k, codes, table)
        wide = expected.astype(np.float64)
        assert np.array_equal(n_obs, np.isfinite(wide).sum(axis=1))
        with np.errstate(all="ignore"):
            reference = np.nan_to_num(np.nanmean(wide, axis=1))
        assert mean.tobytes() == reference.tobytes()


def test_malformed_tables_and_codes_are_refused(tmp_path):
    codes = np.zeros((4, 5), dtype=np.uint8)
    good = np.full(256, np.nan)
    good[:3] = [0.0, 0.5, 1.0]
    CodedMatrix(codes, good).check_codes()
    for position, value in ((10, 0.25), (1, np.inf), (255, 0.5)):
        bad = good.copy()
        bad[position] = value
        with pytest.raises(ConvertError):
            CodedMatrix(codes, bad)
    with pytest.raises(ConvertError):
        CodedMatrix(codes, good[:200])
    with pytest.raises(ConvertError):
        CodedMatrix(codes.astype(np.int16), good)
    undefined = codes.copy()
    undefined[2, 2] = 7                          # the table defines 0..2
    with pytest.raises(ConvertError, match="does not define"):
        CodedMatrix(undefined, good).check_codes()
    # the loader applies both checks and v2's precision rule
    np.save(tmp_path / "c.npy", undefined)
    np.save(tmp_path / "c.lut.npy", good)
    with pytest.raises(ConvertError):
        load_matrix(tmp_path / "c.npy", lut_path=tmp_path / "c.lut.npy")
    np.save(tmp_path / "c.npy", codes)
    with pytest.raises(ConvertError, match="--lut"):
        load_matrix(tmp_path / "c.npy")
    np.save(tmp_path / "c.lut.npy", good.astype(np.float32))
    with pytest.raises(ConvertError, match="float32"):
        load_matrix(tmp_path / "c.npy", lut_path=tmp_path / "c.lut.npy",
                    storage="float64")
    np.save(tmp_path / "f.npy", np.zeros((3, 3), dtype=np.float32))
    with pytest.raises(ConvertError, match="float32"):
        load_matrix(tmp_path / "f.npy", storage="float64")


# --------------------------------------------------------------------------
# requests the engine refuses
# --------------------------------------------------------------------------


def test_engine_refuses_the_legacy_profile_and_other_code_paths():
    betas, locations = dataset()
    legacy = RegionFdrConfig(profile=profile_for_mode("adj"), fdr_replicates=2)
    with pytest.raises(ValueError, match="mode win"):
        run_v3(betas, locations, legacy)
    with pytest.raises(ValueError, match="chromosome"):
        run_v3(betas, locations, RegionFdrConfig(scan_mode="whole"))
    with pytest.raises(ValueError, match="fast_paths"):
        run_v3(betas, locations, RegionFdrConfig(), fast_paths="off")
    with pytest.raises(ValueError):
        run_v3(betas, locations, RegionFdrConfig(permutation_seed=2 ** 32))
    with pytest.raises(ValueError, match="s0"):
        run_v3(betas, locations, RegionFdrConfig(
            profile=replace(profile_for_mode("win"), statistic="covariance")),
            EngineConfig(s0=0.1))
    with pytest.raises(ValueError, match="EngineConfig"):
        call_coordinated_regions(betas, locations, engine="v3")
    with pytest.raises(ValueError, match="memory"):
        run_v3(betas, locations, RegionFdrConfig(fdr_replicates=2),
               EngineConfig(memory_cap_gib=0.01))
    for bad in ({"s0": -1.0}, {"lag_scheme": "bp"}, {"lag_rows": (5,)},
                {"lag_scheme": "fixed_rows"}, {"storage": "float16"},
                {"chunk_rows": 0}, {"null_type": "shift"},
                {"chrom_padding": "wrap"}, {"memory_cap_gib": 0}):
        with pytest.raises(ValueError):
            EngineConfig(**bad).validate()


def test_out_of_range_values_are_refused_like_v2():
    betas, locations = dataset()
    with pytest.raises(ValueError, match="proportions"):
        run_v3(betas * 100, locations, RegionFdrConfig(fdr_replicates=2))
    # judged before rounding to float32, and infinities count
    for value in (1 + 1e-8, -1e-8, np.inf, -np.inf):
        bad = betas.copy()
        bad[5, 3] = value
        for run in (lambda x: run_v3(x, locations, RegionFdrConfig()),
                    lambda x: call_coordinated_regions(x, locations)):
            with pytest.raises(ValueError, match="proportions"):
                run(bad)


def test_bad_codes_and_tables_are_refused_on_the_python_path_too():
    betas, locations = dataset()
    lut = np.full(256, np.nan)
    lut[:3] = [0.0, 0.5, 1.0]
    codes = np.random.default_rng(0).integers(0, 3, betas.shape).astype(np.uint8)
    good = CodedMatrix(codes.copy(), lut)
    good.lut = lut[:101]                       # replaced after construction
    with pytest.raises(ConvertError):
        run_v3(good, locations, RegionFdrConfig())
    codes[10, 2] = 9
    with pytest.raises(ConvertError, match="does not define"):
        run_v3(CodedMatrix(codes, lut), locations, RegionFdrConfig())


def test_engine_refuses_to_run_without_the_compiler(monkeypatch):
    import numba

    monkeypatch.setattr(numba.config, "DISABLE_JIT", True)
    monkeypatch.setitem(v3engine._STATE, "kernels", None)
    betas, locations = dataset()
    with pytest.raises(v3engine.EngineError, match="NUMBA_DISABLE_JIT"):
        run_v3(betas, locations, RegionFdrConfig())


def test_research_settings_run_and_are_recorded():
    betas, locations = dataset(n_samples=30)
    config = RegionFdrConfig(fdr_replicates=3)
    base = run_v3(betas, locations, config)
    assert base.manifest["engine"]["method_settings_are_v2"] is True
    for engine in (EngineConfig(s0=0.002),
                   EngineConfig(lag_scheme="fixed_rows",
                                lag_rows=(1000, 1050, 1100)),
                   EngineConfig(chrom_padding="none")):
        run = run_v3(betas, locations, config, engine, threads=2)
        assert run.manifest["status"] in ("ok", "no_candidates")
        assert run.manifest["engine"]["method_settings_are_v2"] is False
        assert run.manifest["engine"]["config"] == engine.to_dict()
        again = run_v3(betas, locations, config, engine, workers=2)
        assert same_run(run, again)
    fixed = run_v3(betas, locations, config, EngineConfig(
        lag_scheme="fixed_rows", lag_rows=(1000, 1050, 1100)))
    assert fixed.manifest["observed_scan"]["diagnostics"]["null_replicates"] == 3


def test_manifest_blocks_of_an_engine_run():
    betas, locations = dataset()
    run = run_v3(betas, locations, RegionFdrConfig(fdr_replicates=2), threads=2)
    manifest = run.manifest
    json.dumps(manifest)                          # JSON-ready
    assert manifest["engine"]["name"] == "v3"
    rng_block = manifest["reproducibility"]["rng"]
    assert stream.GENERATOR in json.dumps(rng_block)
    assert manifest["reproducibility"]["engine_selftest"]["status"] == "passed"
    assert manifest["execution"]["resolved"]["threads"] == 2
    assert manifest["memory"]["paths"]["engine"] == "v3"
    assert "keyed stream" in manifest["settings"]["internal_seed_schedule"]
    v2 = call_coordinated_regions(betas, locations,
                                  config=RegionFdrConfig(fdr_replicates=2))
    assert "engine" not in v2.manifest
    # every block v2 writes is there (consumers read one schema)
    assert set(v2.manifest) <= set(manifest)


# --------------------------------------------------------------------------
# the selector: the v2 path is untouched and never imports the engine
# --------------------------------------------------------------------------

_ISOLATION = """
import sys
import numpy as np
sys.path.insert(0, {tests!r})
from region_fdr_data import make_dataset
from eiger2.coordination import (RegionFdrConfig, call_coordinated_regions,
                                 profile_for_mode)
betas, locations = make_dataset(11, n_samples=20)
for mode in ("win", "adj"):
    config = RegionFdrConfig(profile=profile_for_mode(mode), fdr_replicates=2)
    call_coordinated_regions(betas, locations, config=config)
loaded = sorted(m for m in sys.modules if m.startswith("eiger2.v3"))
print("LOADED", loaded)
"""


def test_runs_without_the_selector_never_import_the_engine(tmp_path):
    import os

    code = _ISOLATION.format(tests=os.path.dirname(__file__))
    done = subprocess.run([sys.executable, "-c", code], capture_output=True,
                          text=True, check=True)
    assert "LOADED []" in done.stdout


def _write_inputs(tmp_path, betas, locations):
    samples = [f"s{i}" for i in range(betas.shape[1])]
    frame = pd.DataFrame(betas, columns=samples)
    frame.to_csv(tmp_path / "betas.tsv", sep="\t", index=False, na_rep="NA")
    locations.to_csv(tmp_path / "locations.tsv", sep="\t", index=False)
    return ["--betas", str(tmp_path / "betas.tsv"), "--locations",
            str(tmp_path / "locations.tsv")]


def test_cli_engine_v3_end_to_end(tmp_path, capsys):
    betas, locations = dataset()
    inputs = _write_inputs(tmp_path, betas, locations)
    common = [*inputs, "--fdr-replicates", "3", "--quiet"]
    assert cli.main(["call", *common, "--out", str(tmp_path / "v3"),
                     "--engine", "v3", "--threads", "2"]) == 0
    manifest = json.loads((tmp_path / "v3" / "run_manifest.json").read_text())
    assert manifest["engine"]["name"] == "v3"
    assert manifest["resolved_configuration"]["storage_dtype"] == "float32"
    assert manifest["engine"]["config"]["storage"] == "float32"
    for name in ("regions.csv", "discoveries.csv", "permutations.csv"):
        assert (tmp_path / "v3" / name).is_file()
    # the same run again, other execution settings: the same files
    assert cli.main(["call", *common, "--out", str(tmp_path / "v3b"),
                     "--engine", "v3", "--workers", "2",
                     "--engine-chunk-rows", "100"]) == 0
    for name in ("regions.csv", "discoveries.csv", "permutations.csv"):
        assert ((tmp_path / "v3" / name).read_bytes()
                == (tmp_path / "v3b" / name).read_bytes())
    # the default is the v2 code, at float64, with no engine block
    assert cli.main(["call", *common, "--out", str(tmp_path / "v2")]) == 0
    v2 = json.loads((tmp_path / "v2" / "run_manifest.json").read_text())
    assert "engine" not in v2
    assert v2["resolved_configuration"]["storage_dtype"] == "float64"
    explicit = tmp_path / "v2x"
    assert cli.main(["call", *common, "--out", str(explicit), "--engine", "v2",
                     "--storage-dtype", "float64"]) == 0
    for name in ("regions.csv", "discoveries.csv", "permutations.csv"):
        assert ((tmp_path / "v2" / name).read_bytes()
                == (explicit / name).read_bytes())
    capsys.readouterr()


def test_cli_engine_v3_reads_codes_without_decoding(tmp_path, capsys):
    betas, locations = dataset(n_samples=26)
    coarse, path, lut_path = _coded(tmp_path, betas)
    samples = tmp_path / "samples.tsv"
    samples.write_text("sample\n" + "\n".join(
        f"s{i}" for i in range(betas.shape[1])) + "\n")
    locations.to_csv(tmp_path / "locations.tsv", sep="\t", index=False)
    arguments = ["call", "--betas", str(path), "--lut", str(lut_path),
                 "--samples", str(samples), "--locations",
                 str(tmp_path / "locations.tsv"), "--fdr-replicates", "2",
                 "--quiet", "--engine", "v3"]
    assert cli.main([*arguments, "--out", str(tmp_path / "coded")]) == 0
    manifest = json.loads((tmp_path / "coded" / "run_manifest.json").read_text())
    assert manifest["input"]["stored_as"] == "uint8 codes"
    np.save(tmp_path / "f.npy", coarse.astype(np.float32))
    floats = [a if a != str(path) else str(tmp_path / "f.npy") for a in arguments]
    floats = [a for a in floats if a not in ("--lut", str(lut_path))]
    assert cli.main([*floats, "--out", str(tmp_path / "floats")]) == 0
    for name in ("regions.csv", "discoveries.csv", "permutations.csv"):
        assert ((tmp_path / "coded" / name).read_bytes()
                == (tmp_path / "floats" / name).read_bytes())
    capsys.readouterr()


@pytest.mark.parametrize("extra,message", [
    (["--engine", "v3", "--legacy"], "--mode adj"),
    (["--engine", "v3", "--mode", "adj"], "--mode adj"),
    (["--engine-s0", "0.1"], "--engine v3 only"),
    (["--engine-no-exact-skips"], "--engine v3 only"),
    (["--engine", "v3", "--engine-lag-rows", "a,b"], "whole numbers"),
    (["--engine", "v3", "--engine-s0", "-1"], "s0"),
])
def test_cli_refuses_engine_options_that_do_not_apply(tmp_path, extra, message):
    betas, locations = dataset()
    inputs = _write_inputs(tmp_path, betas, locations)
    with pytest.raises(SystemExit) as error:
        cli.main(["call", *inputs, "--out", str(tmp_path / "o"), "--quiet",
                  *extra])
    assert message in str(error.value)
    assert not (tmp_path / "o" / "regions.csv").exists()


def test_cli_engine_errors_are_reported_not_raised(tmp_path, capsys):
    betas, locations = dataset()
    inputs = _write_inputs(tmp_path, betas, locations)
    code = cli.main(["call", *inputs, "--out", str(tmp_path / "o"), "--quiet",
                     "--engine", "v3", "--scan-mode", "whole"])
    assert code == 1
    assert "chromosome" in capsys.readouterr().err


# --------------------------------------------------------------------------
# failures in worker processes
# --------------------------------------------------------------------------


@pytest.mark.parametrize("fault", ["raise:2", "exit:2"])
def test_a_failed_worker_scan_stops_the_run(monkeypatch, fault):
    from eiger2.coordination import PermutationScanError

    betas, locations = dataset()
    monkeypatch.setenv("_EIGER2_V3_WORKER_FAULT", fault)
    with pytest.raises(PermutationScanError):
        run_v3(betas, locations, RegionFdrConfig(fdr_replicates=4), workers=2)


# --------------------------------------------------------------------------
# findings of the independent review of 31b076d
# --------------------------------------------------------------------------


@pytest.mark.parametrize("value", [1 + 1e-8, -1e-8, np.inf, -np.inf])
def test_range_is_judged_before_rounding_whatever_the_row_order(tmp_path, value):
    """A float64 value just outside [0, 1] rounds into it at float32; the
    check must see it first, in sorted and unsorted input, in memory and in
    a memory-mapped file."""

    betas, locations = dataset()
    bad = betas.copy()
    bad[5, 3] = value
    order = np.random.default_rng(3).permutation(len(bad))
    np.save(tmp_path / "bad.npy", bad)
    mapped = np.load(tmp_path / "bad.npy", mmap_mode="r")
    for matrix, where in ((bad, locations),
                          (bad[order], locations.iloc[order]),
                          (mapped, locations)):
        with pytest.raises(ValueError, match="proportions"):
            run_v3(matrix, where, RegionFdrConfig(discovery_only=True))


def test_float64_input_is_stored_as_float32_unless_it_is_a_mapped_file(tmp_path):
    betas, locations = dataset()
    config = RegionFdrConfig(fdr_replicates=3)
    order = np.random.default_rng(4).permutation(len(betas))
    np.save(tmp_path / "betas.npy", betas)
    mapped = np.load(tmp_path / "betas.npy", mmap_mode="r")
    in_memory = run_v3(betas, locations, config)
    shuffled = run_v3(betas[order], locations.iloc[order], config)
    from_file = run_v3(mapped, locations, config)
    assert in_memory.manifest["input"]["stored_as"] == "float32"
    assert shuffled.manifest["input"]["stored_as"] == "float32"
    assert from_file.manifest["input"]["stored_as"] == "float64"   # not copied
    assert same_run(in_memory, from_file)
    assert in_memory.null_scores[0].tobytes() == shuffled.null_scores[0].tobytes()
    assert in_memory.permutations.equals(shuffled.permutations)


def test_float32_values_need_float32_storage_on_the_python_path():
    betas, locations = dataset()
    with pytest.raises(v3engine.EngineError, match="float32 storage"):
        run_v3(betas.astype(np.float32), locations, RegionFdrConfig(),
               engine=EngineConfig(storage="float64"))


def test_selftest_does_not_compare_the_sign_of_a_nan(monkeypatch):
    """0/0 is -NaN on x86-64 and +NaN on arm64; either is 'no value'."""

    from eiger2 import core

    original = core._pair_statistic_numpy

    def negative_nans(*args, **kwargs):
        out = np.array(original(*args, **kwargs), dtype=np.float64)
        out[np.isnan(out)] = np.copysign(np.nan, -1.0)
        return out

    monkeypatch.setattr(core, "_pair_statistic_numpy", negative_nans)
    report = v3engine._selftest(None)
    assert report["status"] == "passed", report


def test_selftest_still_fails_on_a_wrong_value(monkeypatch):
    from eiger2 import core

    original = core._pair_statistic_numpy

    def one_ulp_off(*args, **kwargs):
        out = np.array(original(*args, **kwargs), dtype=np.float64)
        finite = np.flatnonzero(np.isfinite(out) & (out != 0))
        out[finite[0]] = np.nextafter(out[finite[0]], np.inf)
        return out

    monkeypatch.setattr(core, "_pair_statistic_numpy", one_ulp_off)
    assert v3engine._selftest(None)["status"] == "failed"


def test_memory_cap_stops_a_discovery_only_run_before_it_scans(monkeypatch):
    betas, locations = dataset()
    scans = []
    monkeypatch.setattr(v3engine.Scanner, "scan",
                        lambda self, b, **kw: scans.append(b))
    with pytest.raises(v3engine.EngineError, match="observed scan needs"):
        run_v3(betas, locations, RegionFdrConfig(discovery_only=True),
               engine=EngineConfig(memory_cap_gib=0.001))
    assert scans == []


def test_scan_buffers_are_not_counted_twice_in_the_memory_plan(monkeypatch):
    """The observed scan's buffers are released before the plan reads the
    parent's footprint, in process and with workers."""

    betas, locations = dataset()
    held = []
    plan = v3engine._memory_plan

    def spy(scanner, *args, **kwargs):
        held.append((scanner._buffer is None, dict(scanner._scratch),
                     scanner._perm_stat is None))
        return plan(scanner, *args, **kwargs)

    monkeypatch.setattr(v3engine, "_memory_plan", spy)
    run = run_v3(betas, locations, RegionFdrConfig(fdr_replicates=3))
    assert held == [(True, {}, True)]
    resolved = run.manifest["execution"]["resolved"]
    assert resolved["memory_cap_source"] and "observed_scan_estimate_gib" in resolved
    assert "dir" in resolved["numba_cache"]


def test_an_earlier_code_check_is_not_trusted_for_writable_codes():
    betas, locations = dataset()
    lut = np.full(256, np.nan)
    lut[:3] = [0.0, 0.5, 1.0]
    codes = np.random.default_rng(0).integers(0, 3, betas.shape).astype(np.uint8)
    coded = CodedMatrix(codes, lut)
    config = RegionFdrConfig(discovery_only=True)
    with contextlib.suppress(CandidateThresholdError):   # random codes
        run_v3(coded, locations, config)
    codes[10, 2] = 9                            # changed after the first check
    with pytest.raises(ConvertError, match="does not define"):
        run_v3(coded, locations, config)


def test_a_second_concurrent_engine_run_is_refused():
    betas, locations = dataset()
    assert v3engine._RUN_LOCK.acquire(blocking=False)
    try:
        with pytest.raises(v3engine.EngineError, match="at once"):
            run_v3(betas, locations, RegionFdrConfig(discovery_only=True))
    finally:
        v3engine._RUN_LOCK.release()
    run_v3(betas, locations, RegionFdrConfig(discovery_only=True))


def test_auto_threads_share_the_cores_among_the_workers_there_are():
    import numba

    pool = int(numba.config.NUMBA_NUM_THREADS)
    before = numba.get_num_threads()
    try:
        record: dict = {}
        auto = ExecutionConfig(threads="auto", workers="auto")
        # memory left 2 workers on 8 cores: not 1 thread each
        got = v3engine._permutation_threads(auto, 2, 8, 1, record)
        assert got == min(4, pool) and record["threads"] == got
        assert numba.get_num_threads() == got
        # as many workers as cores: unchanged, nothing recorded
        record = {}
        assert v3engine._permutation_threads(auto, 8, 8, 1, record) == 1
        assert record == {}
        # an explicit thread count is kept
        explicit = ExecutionConfig(threads=1, workers=2)
        assert v3engine._permutation_threads(explicit, 2, 8, 1, {}) == 1
    finally:
        numba.set_num_threads(before)


def test_infeasible_fixed_lags_are_named_in_the_error():
    betas, locations = dataset()
    with pytest.raises(CandidateThresholdError, match=r"fixed lags \(50,000"):
        run_v3(betas, locations, RegionFdrConfig(discovery_only=True),
               engine=EngineConfig(lag_scheme="fixed_rows", lag_rows=(50_000,)))


def test_fixed_lags_record_the_profile_fields_they_replace():
    betas, locations = dataset()
    fixed = run_v3(betas, locations, RegionFdrConfig(discovery_only=True),
                   engine=EngineConfig(lag_scheme="fixed_rows",
                                       lag_rows=(300, 500)))
    drawn = run_v3(betas, locations, RegionFdrConfig(discovery_only=True))
    assert fixed.manifest["engine"]["profile_fields_not_used"] == [
        "null_replicates", "null_min_lag"]
    assert drawn.manifest["engine"]["profile_fields_not_used"] == []


@pytest.mark.parametrize("extra", [["--null-min-lag", "500"],
                                   ["--null-replicates", "4"]])
def test_cli_refuses_lag_options_the_fixed_lags_would_ignore(tmp_path, extra):
    betas, locations = dataset()
    inputs = _write_inputs(tmp_path, betas, locations)
    with pytest.raises(SystemExit) as error:
        cli.main(["call", *inputs, "--out", str(tmp_path / "o"), "--quiet",
                  "--engine", "v3", "--engine-lag-rows", "300,500", *extra])
    assert "cannot be combined with --engine-lag-rows" in str(error.value)
    assert not (tmp_path / "o" / "regions.csv").exists()


def test_the_first_phase_uses_the_cpus_the_workers_will():
    import numba

    pool = int(numba.config.NUMBA_NUM_THREADS)
    first = v3engine._first_phase_threads
    assert first(ExecutionConfig(threads=1, workers=4), 1, 8, {}) == min(4, pool)
    assert first(ExecutionConfig(threads=2, workers=3), 2, 8, {}) == max(
        2, min(6, pool))
    assert first(ExecutionConfig(threads=1, workers="auto"), 1, 8, {}) == min(
        8, pool)
    assert first(ExecutionConfig(threads=3, workers=1), 3, 8, {}) == 3
    assert first(ExecutionConfig(threads=1, workers=64), 1, 8, {}) == min(8, pool)


def test_first_phase_threads_change_no_result_and_are_restored(invariance_base):
    import numba

    betas, locations, config, base = invariance_base
    before = numba.get_num_threads()
    seen = []
    scan = v3engine.Scanner.scan

    def spy(self, b, **kwargs):
        seen.append((b, numba.get_num_threads()))
        return scan(self, b, **kwargs)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(v3engine.Scanner, "scan", spy)
        run = run_v3(betas, locations, config, threads=1, workers=2)
    assert numba.get_num_threads() == before
    assert same_run(run, base)
    pool = int(numba.config.NUMBA_NUM_THREADS)
    resolved = run.manifest["execution"]["resolved"]
    assert seen == [(0, resolved["threads_before_permutations"])]
    assert resolved["threads_before_permutations"] >= min(2, pool)
    assert resolved["worker_run"]["threads_per_worker"] == 1
