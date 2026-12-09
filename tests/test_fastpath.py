"""The compiled fast paths (P3): bit-identical to the numpy code.

Covers the pieces under the self-test (numpy's pairwise-sum split, signed
zeros), the self-test itself (it passes here and it catches a wrong kernel),
the three modes, the manifest record, and whole runs with the kernels against
the numpy code in every scan layout. Kernel tests are skipped when numba is
not installed; the mode tests run either way.
"""

from __future__ import annotations

import ast
import json
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))

from region_fdr_data import make_dataset  # noqa: E402

from eiger2 import ExecutionConfig, RegionFdrConfig, fastpath  # noqa: E402
from eiger2.coordination import call_coordinated_regions  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
KERNEL_SOURCE = ROOT / "Python" / "eiger2" / "_kernels.py"

try:
    import numba  # noqa: F401

    HAVE_NUMBA = True
except ImportError:  # pragma: no cover - default install
    HAVE_NUMBA = False

needs_numba = pytest.mark.skipif(not HAVE_NUMBA, reason="numba not installed")


def _bits(a) -> bytes:
    return np.ascontiguousarray(a, dtype=np.float64).tobytes()


def _recursive_pairwise(n: int, start: int = 0, out=None):
    """numpy's recursion, written plainly, as leaf (start, length) in order."""
    out = [] if out is None else out
    if n <= fastpath.PW_BLOCKSIZE:
        out.append((start, n))
    else:
        half = n // 2
        half -= half % 8
        _recursive_pairwise(half, start, out)
        _recursive_pairwise(n - half, start + half, out)
    return out


# --------------------------------------------------------------------------
# the kernel source: fastmath off, no recursion, no parallel reductions
# --------------------------------------------------------------------------


#: The threaded kernels (P4) and the serial kernel each one runs per chunk.
THREADED = {"pair_statistic_threaded": "pair_statistic",
            "legacy_covariance_threaded": "legacy_covariance"}


@needs_numba
def test_kernel_source_has_no_fastmath_recursion_or_float_reduction():
    """fastmath off and no recursion everywhere; ``prange`` only in the
    threaded kernels, whose loop body accumulates nothing and only runs the
    serial kernel on its own slice of the output (P1 fail-safe 4: no
    ``prange`` reduction over floats)."""

    source = KERNEL_SOURCE.read_text()
    tree = ast.parse(source)
    jit = next(node for node in tree.body if isinstance(node, ast.Assign)
               and getattr(node.targets[0], "id", "") == "_JIT")
    options = ast.literal_eval(jit.value)
    assert options["fastmath"] is False and options["cache"] is True
    assert "parallel" not in options
    from eiger2 import _kernels

    assert {**options, "inline": "always"} == _kernels._JIT_INLINE
    assert {**options, "parallel": True} == _kernels._JIT_PARALLEL
    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef)]
    for node in functions:
        decorators = {ast.unparse(d) for d in node.decorator_list}
        parallel = decorators == {"nb.njit(**_JIT_PARALLEL)"}
        assert parallel == (node.name in THREADED), node.name
        if not parallel:
            assert decorators <= {"nb.njit(**_JIT)", "nb.njit(**_JIT_INLINE)"}
            assert "prange" not in ast.unparse(node), node.name
        called = {c.func.id for c in ast.walk(node)
                  if isinstance(c, ast.Call) and isinstance(c.func, ast.Name)}
        assert node.name not in called, f"{node.name} recurses"
    for name, serial in THREADED.items():
        node = next(f for f in functions if f.name == name)
        loops = [n for n in ast.walk(node) if isinstance(n, ast.For)]
        assert len(loops) == 1 and ast.unparse(loops[0].iter).startswith("nb.prange(")
        body = loops[0].body
        assert not any(isinstance(n, ast.AugAssign) for b in body for n in ast.walk(b))
        # lo = ...; hi = ...; serial(..., out[lo:hi], ...)
        assigned = [t.id for b in body if isinstance(b, ast.Assign) for t in b.targets]
        assert assigned == ["lo", "hi"], assigned
        calls = [b.value for b in body if isinstance(b, ast.Expr)]
        assert len(calls) == 1 and calls[0].func.id == serial
        assert "out[lo:hi]" in {ast.unparse(a) for a in calls[0].args}


def test_import_eiger2_does_not_import_numba():
    code = ("import sys, eiger2, eiger2.cli, eiger2.coordination, eiger2.fastpath;"
            "print('numba' in sys.modules)")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True,
                         text=True, check=True,
                         env={"PYTHONPATH": str(ROOT / "Python"),
                              "PATH": "/usr/bin:/bin"})
    assert out.stdout.strip() == "False"


# --------------------------------------------------------------------------
# numpy's pairwise summation
# --------------------------------------------------------------------------


@pytest.mark.parametrize("n", [0, 1, 7, 8, 9, 128, 129, 136, 255, 256, 257, 517,
                               1000, 4099])
def test_pairwise_plan_matches_numpys_recursion(n):
    starts, lengths, ops = fastpath.pairwise_plan(n)
    leaves = [(int(starts[k]), int(lengths[k])) for k in ops if k >= 0]
    assert leaves == _recursive_pairwise(n)
    assert int(lengths.sum()) == n
    # a valid postfix programme: one value left on the stack
    depth = 0
    for op in ops:
        depth += 1 if op >= 0 else -1
        assert depth >= 1
    assert depth == 1


@needs_numba
def test_pairwise_sum_and_dot_are_numpys_bits():
    from eiger2 import _kernels as k

    rng = np.random.default_rng(7)
    for n in [*range(1, 300), 383, 384, 385, 517, 1031, 2049]:
        x = rng.standard_normal((3, n)) * 10.0 ** rng.integers(-8, 8, (3, n))
        plan = fastpath.pairwise_plan(n)
        stack = np.empty(len(plan[2]))
        for row in x:
            assert _bits(k.pw_sum(row, *plan, stack)) == _bits(row.sum())
            assert (_bits(k.pw_dot(row, row[::-1].copy(), *plan, stack))
                    == _bits((row * row[::-1]).sum()))


@needs_numba
@pytest.mark.parametrize("n", [1, 3, 8, 9, 128, 300])
def test_signed_zero_sums_are_numpys(n):
    from eiger2 import _kernels as k

    plan = fastpath.pairwise_plan(n)
    stack = np.empty(len(plan[2]))
    negative = np.full(n, -0.0)
    positive = np.ones(n)
    assert _bits(k.pw_sum(negative, *plan, stack)) == _bits(negative.sum())
    assert (_bits(k.pw_dot(negative, positive, *plan, stack))
            == _bits((negative * positive).sum()))
    assert not np.signbit(negative.sum())     # numpy adds to +0.0


# --------------------------------------------------------------------------
# the self-test
# --------------------------------------------------------------------------


@needs_numba
def test_selftest_passes_on_this_installation():
    report = fastpath.selftest(use_cache=False)
    for name in fastpath.KERNELS:
        assert report["kernels"][name]["status"] == "passed", report["kernels"][name]
        assert report["kernels"][name]["cases"] > 0
    assert report["source"] == "run"


@needs_numba
def test_selftest_catches_a_kernel_that_sums_in_the_wrong_order():
    from eiger2 import _kernels as k

    def sequential_pair(res, full, s1, s2, a0, b0, n_pairs, corr, required, out,
                        *plan):
        k.pair_statistic(res, full, s1, s2, a0, b0, n_pairs, corr, required, out,
                         *plan)
        for i in range(n_pairs):                 # recompute one way numpy does not
            x, y = res[a0 + i], res[b0 + i]
            if full[a0 + i] and full[b0 + i] and not corr and res.shape[1] > 8:
                total = 0.0
                for a, b in zip(x, y, strict=True):
                    total += a * b
                out[i] = (total - s1[a0 + i] * s1[b0 + i] / res.shape[1]) / (
                    res.shape[1] - 1)

    def wrong_impute(x, out, impute, *plan):
        k.legacy_covariance(x, out, impute, *plan)
        out[:1] = np.nextafter(out[:1], np.inf)

    def shifted_centre(x, out, full, s1, s2, *plan):
        k.centre_rows(x, out, full, s1, s2, *plan)
        out[0, 0] = np.nextafter(out[0, 0], np.inf)

    mutated = types.SimpleNamespace(
        centre_rows=shifted_centre, pair_statistic=sequential_pair,
        legacy_covariance=wrong_impute,
        pair_statistic_threaded=k.pair_statistic_threaded,
        legacy_covariance_threaded=k.legacy_covariance_threaded)
    verdicts = fastpath._selftest_kernels(mutated, fastpath._legacy_reference())
    for name in fastpath.KERNELS:
        assert verdicts[name]["status"] == "failed", (name, verdicts[name])


@needs_numba
def test_selftest_catches_a_wrong_threaded_kernel():
    """Correct serial kernels and wrong threaded ones: the kernel fails."""

    from eiger2 import _kernels as k

    def last_chunk_lost(res, full, s1, s2, a0, b0, n_pairs, corr, required, out,
                        *plan_and_chunk):
        *plan, chunk = plan_and_chunk
        k.pair_statistic_threaded(res, full, s1, s2, a0, b0, n_pairs, corr,
                                  required, out, *plan, chunk)
        out[-1:] = np.nan

    def off_by_one_row(x, out, impute, *plan_and_chunk):
        *plan, chunk = plan_and_chunk
        k.legacy_covariance_threaded(x, out, impute, *plan, chunk)
        if out.size > 1:
            out[1] = out[0]

    mutated = types.SimpleNamespace(
        centre_rows=k.centre_rows, pair_statistic=k.pair_statistic,
        legacy_covariance=k.legacy_covariance,
        pair_statistic_threaded=last_chunk_lost,
        legacy_covariance_threaded=off_by_one_row)
    verdicts = fastpath._selftest_kernels(mutated, fastpath._legacy_reference())
    assert verdicts["centre"]["status"] == "passed"
    for name in ("pair_statistic", "legacy_covariance"):
        assert verdicts[name]["status"] == "failed", (name, verdicts[name])
        assert "threaded" in verdicts[name]["reason"]


@needs_numba
def test_selftest_verdict_is_cached_per_installation(tmp_path, monkeypatch):
    monkeypatch.setenv("EIGER_CACHE_DIR", str(tmp_path))
    fastpath._reset_for_tests()
    try:
        first = fastpath.selftest(use_cache=True)
        assert first["source"] == "run"
        cached = Path(first["cache_file"])
        assert cached.is_file() and cached.parent.parent == tmp_path
        fastpath._reset_for_tests()
        assert fastpath.selftest(use_cache=True)["source"] == "cache"
        # a record whose key does not match this installation is ignored
        record = json.loads(cached.read_text())
        record["key"]["numpy"] = "0.0"
        cached.write_text(json.dumps(record))
        fastpath._reset_for_tests()
        assert fastpath.selftest(use_cache=True)["source"] == "run"
    finally:
        fastpath._reset_for_tests()


def test_numba_cache_goes_to_the_user_cache_when_the_package_is_read_only(
        tmp_path, monkeypatch):
    monkeypatch.delenv("NUMBA_CACHE_DIR", raising=False)
    monkeypatch.setenv("EIGER_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(fastpath, "_writable", lambda path: False)
    monkeypatch.delitem(sys.modules, "numba", raising=False)
    where = fastpath._numba_cache_location()
    assert where == {"dir": str(tmp_path / "numba"), "source": "eiger user cache"}
    import os
    assert os.environ["NUMBA_CACHE_DIR"] == str(tmp_path / "numba")
    monkeypatch.setenv("NUMBA_CACHE_DIR", "/somewhere")
    assert fastpath._numba_cache_location()["source"] == "NUMBA_CACHE_DIR"


# --------------------------------------------------------------------------
# modes
# --------------------------------------------------------------------------


def _fake_state(monkeypatch, status, reason="injected"):
    state = {"kernels": object(), "numba": "x", "numba_cache": None,
             "selftest": {name: {"status": status, "reason": reason}
                          for name in fastpath.KERNELS},
             "selftest_meta": {}}
    monkeypatch.setattr(fastpath, "_STATE", state)


def test_off_never_loads_the_kernels(monkeypatch):
    monkeypatch.setattr(fastpath, "_load", lambda: pytest.fail("loaded"))
    fast = fastpath.FastPaths("off")
    assert fast.for_kind("newer") is None and fast.for_kind("legacy") is None
    kernels = fast.report()["kernels"]
    assert all(v == {"used": False, "reason": "fast_paths=off",
                     "selftest": "not_run", "calls": 0,
                     "scans_without_kernel": 0} for v in kernels.values())


def test_require_stops_when_a_kernel_failed_its_selftest(monkeypatch):
    _fake_state(monkeypatch, "failed")
    with pytest.raises(fastpath.FastPathUnavailable, match="require"):
        fastpath.FastPaths("require").for_kind("newer")


def test_require_stops_without_numba(monkeypatch):
    _fake_state(monkeypatch, "unavailable", "numba is not importable")
    with pytest.raises(fastpath.FastPathUnavailable, match="not importable"):
        fastpath.FastPaths("require").for_kind("legacy")


def test_auto_falls_back_with_one_warning_and_a_manifest_reason(monkeypatch):
    _fake_state(monkeypatch, "failed", "element 3 differs")
    warnings = []
    fast = fastpath.FastPaths("auto", warn=warnings.append)
    assert fast.for_kind("newer") is None
    assert fast.for_kind("newer") is None
    assert len(warnings) == 1 and "self-test failed" in warnings[0]
    record = fast.report()["kernels"]
    assert record["centre"]["used"] is False
    assert "element 3 differs" in record["centre"]["reason"]
    assert record["legacy_covariance"]["reason"] == "not needed by this run"


def test_auto_without_numba_warns_once(monkeypatch):
    # P1 M3 fix (Adversary finding 2; author decision 2026-12-09): before
    # the fix this test asserted silence ("..._is_quiet"). ``auto`` must now
    # warn once for any status but "passed", "unavailable" included.
    _fake_state(monkeypatch, "unavailable", "numba is not importable")
    warnings = []
    fast = fastpath.FastPaths("auto", warn=warnings.append)
    assert fast.for_kind("legacy") is None
    assert fast.for_kind("legacy") is None
    assert len(warnings) == 1
    assert "unavailable (numba is not importable)" in warnings[0]
    assert "--threads" not in warnings[0]
    assert fast.report()["threads"]["effective"] == 1


def test_unknown_mode_is_rejected():
    with pytest.raises(ValueError, match="fast_paths must be one of"):
        fastpath.FastPaths("on")


# --------------------------------------------------------------------------
# whole runs: kernels against the numpy code, every scan layout
# --------------------------------------------------------------------------


@pytest.fixture(scope="module")
def dataset():
    betas, locations = make_dataset(seed=11)
    return betas, locations


def _profile(mode):
    from eiger2.coordination import profile_for_mode
    return profile_for_mode(mode)


def _same_run(a, b) -> None:
    assert a.regions.to_csv(index=False) == b.regions.to_csv(index=False)
    assert a.permutations.to_csv(index=False) == b.permutations.to_csv(index=False)
    for x, y in zip(a.null_scores, b.null_scores, strict=True):
        assert _bits(x) == _bits(y)
    volatile = {"timing", "peak_rss_mb", "execution", "memory", "reproducibility"}
    assert ({k: v for k, v in a.manifest.items() if k not in volatile}
            == {k: v for k, v in b.manifest.items() if k not in volatile})


@needs_numba
@pytest.mark.parametrize("mode", ["win", "adj"])
@pytest.mark.parametrize("scan_mode", ["chromosome", "whole"])
@pytest.mark.parametrize("low_memory", [True, False])
@pytest.mark.parametrize("mask_mode", ["values_with_mask", "mask_fixed"])
def test_run_with_kernels_equals_numpy_run(dataset, mode, scan_mode, low_memory,
                                           mask_mode):
    betas, locations = dataset
    runs = {}
    for fast in ("off", "require"):
        cfg = RegionFdrConfig(fdr_replicates=3, profile=_profile(mode),
                              scan_mode=scan_mode, mask_mode=mask_mode,
                              axis_mode="off")
        runs[fast] = call_coordinated_regions(
            betas, locations, config=cfg,
            execution=ExecutionConfig(fast_paths=fast, low_memory=low_memory),
        )
    _same_run(runs["off"], runs["require"])
    record = runs["require"].manifest["reproducibility"]["fast_paths"]
    needed = fastpath.MODE_KERNELS["newer" if mode == "win" else "legacy"]
    for name in fastpath.KERNELS:
        entry = record["kernels"][name]
        assert entry["used"] is (name in needed), (name, entry)
        assert (entry["calls"] > 0) is (name in needed)
        assert entry["selftest"] == "passed"
    off = runs["off"].manifest["reproducibility"]["fast_paths"]
    assert all(not v["used"] for v in off["kernels"].values())


@needs_numba
@pytest.mark.parametrize("statistic,window", [("correlation", 1), ("correlation", 2),
                                              ("covariance", 4), ("correlation", 6)])
def test_window_and_statistic_variants(dataset, statistic, window):
    from dataclasses import replace

    betas, locations = dataset
    profile = replace(_profile("win"), statistic=statistic, window=window,
                      null_min_lag=300)
    runs = [call_coordinated_regions(
        betas, locations,
        config=RegionFdrConfig(fdr_replicates=2, profile=profile, axis_mode="off"),
        execution=ExecutionConfig(fast_paths=fast)) for fast in ("off", "require")]
    _same_run(*runs)


@needs_numba
@pytest.mark.parametrize("n_samples", [5, 6, 7, 8, 9])
def test_small_sample_counts(n_samples):
    betas, locations = make_dataset(seed=20 + n_samples, n_samples=n_samples)
    for mode in ("win", "adj"):
        runs = [call_coordinated_regions(
            betas, locations,
            config=RegionFdrConfig(fdr_replicates=2, profile=_profile(mode),
                                   axis_mode="off"),
            execution=ExecutionConfig(fast_paths=fast)) for fast in ("off", "require")]
        _same_run(*runs)


# --------------------------------------------------------------------------
# threads (P4): the same bits at every thread count
# --------------------------------------------------------------------------


@needs_numba
@pytest.mark.parametrize("mode", ["win", "adj"])
@pytest.mark.parametrize("scan_mode", ["chromosome", "whole"])
@pytest.mark.parametrize("mask_mode", ["values_with_mask", "mask_fixed"])
def test_threads_give_the_numpy_bits(dataset, monkeypatch, mode, scan_mode,
                                     mask_mode):
    import numba

    # Small chunks, so these small matrices are split among the threads.
    monkeypatch.setattr(fastpath, "THREAD_CHUNK_PAIRS", 7)
    betas, locations = dataset
    cfg = RegionFdrConfig(fdr_replicates=3, profile=_profile(mode),
                          scan_mode=scan_mode, mask_mode=mask_mode,
                          axis_mode="off")
    reference = call_coordinated_regions(
        betas, locations, config=cfg, execution=ExecutionConfig(fast_paths="off"))
    pool = int(numba.config.NUMBA_NUM_THREADS)
    kernel = "pair_statistic" if mode == "win" else "legacy_covariance"
    for threads in sorted({1, min(2, pool), min(3, pool), pool}):
        run = call_coordinated_regions(
            betas, locations, config=cfg,
            execution=ExecutionConfig(fast_paths="require", threads=threads))
        _same_run(reference, run)
        record = run.manifest["reproducibility"]["fast_paths"]
        assert record["threads"]["requested"] == threads
        assert run.manifest["execution"]["threads"] == threads
        threaded = record["threads"]["threaded_calls"][kernel]
        assert (threaded > 0) is (threads > 1), record["threads"]
        if threads > 1:
            assert threaded == record["kernels"][kernel]["calls"]
            assert record["threads"]["threading_layer"]
            assert record["threads"]["numba_thread_pool"] == pool
        assert record["threads"]["threaded_calls"]["centre"] == 0


@needs_numba
def test_more_threads_than_numbas_pool_is_an_error(dataset):
    import numba

    betas, locations = dataset
    too_many = int(numba.config.NUMBA_NUM_THREADS) + 1
    with pytest.raises(ValueError, match="exceeds numba's thread pool"):
        call_coordinated_regions(
            betas, locations,
            config=RegionFdrConfig(fdr_replicates=1, profile=_profile("win"),
                                   axis_mode="off"),
            execution=ExecutionConfig(fast_paths="require", threads=too_many))
