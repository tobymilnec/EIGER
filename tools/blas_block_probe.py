#!/usr/bin/env python3
"""Diagnostic: are row-blocked axis loadings byte-equal to one whole gemm call?

    python tools/blas_block_probe.py --out probe.json [--max-case-gb 1.5] [--quick]

Read-only: it changes no EIGER behaviour and writes only ``--out``. It probes
the premise of :class:`eiger2.core.CentredRows` (P1 M6 fix): that
``filled[a:b] @ directions.T``, called on a fresh block of rows, gives the
same bits as rows ``a:b`` of one ``filled @ directions.T`` on the whole
matrix. For every shape it compares one whole call with blocked calls under
several layouts:

* ``production``: ``CentredRows.loadings`` itself, self-test included (its
  ``report`` is recorded; on a failed self-test it returns one whole call);
* ``overlap_last``: today's layout, blocks of M at multiples of M and a last
  block of M rows starting at ``n_rows - M``;
* ``remainder_last``: non-overlapping blocks at multiples of M, the
  remainder last;
* both again with M rounded up to a multiple of 4, 8, 16, 64, 256 and 512
  (layouts identical to one already probed are not repeated).

Shapes: the shapes of ``tests/test_low_memory.py`` (13 samples, M = 100,
the test's own data), and 100 and 374 samples with the default M at
``n_rows = 4 * 65,536 + r`` for several r, plus chr21's 394,841 rows; k = 1
to 6 directions; float64 and float32 inputs (the filled matrix is float64
either way, as in EIGER).

For each case the JSON gives: equal or not, the number of differing rows,
their positions modulo 4, 8 and 16 (in the matrix and within their block),
their distance from the end, max |delta|, max |loading|, and whether the
loading concentration (``_concentration_from_loadings``) and the
absolute-rule verdict against ``Eiger2Config().deflation_max_concentration``
change. The directions are random orthonormal rows, not fitted axes, so the
verdict is a mechanical check of the comparison, not a real axis verdict.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Python"))

import eiger2.core as core  # noqa: E402
from eiger2.core import (  # noqa: E402
    CentredRows,
    Eiger2Config,
    _concentration_from_loadings,
    centre_cpgs,
)

ROUNDINGS = (4, 8, 16, 64, 256, 512)
TEST_SHAPES = ((2_000, 100), (2_017, 100), (2_000, 500), (401, 100), (400, 100))
REAL_REMAINDERS = (1, 7, 100, 4_321, 65_535)
CHR21_ROWS = 394_841
KS = (1, 2, 3, 4, 5, 6)


# --------------------------------------------------------------------------
# data
# --------------------------------------------------------------------------


def _test_matrix(n_rows, n_samples, seed=0, dtype=np.float64):
    """``tests/test_low_memory.py::_matrix``, unchanged."""

    rng = np.random.default_rng(seed)
    matrix = rng.random((n_rows, n_samples))
    matrix[rng.random(matrix.shape) < 0.1] = np.nan
    matrix[4, :] = np.nan
    matrix[9, :] = 0.5
    return matrix.astype(dtype)


def _directions(n_samples, k, seed=1):
    """``tests/test_low_memory.py::_directions``, unchanged."""

    rng = np.random.default_rng(seed)
    return np.ascontiguousarray(
        np.linalg.qr(rng.standard_normal((n_samples, k)))[0].T)


def _fill(raw, out, start):
    block = centre_cpgs(raw)
    block[~np.isfinite(block)] = 0.0
    out[start:start + block.shape[0]] = block


def _filled_from(matrix):
    """v2.2.0's axis matrix: centred in 100,000-row chunks, gaps zero-filled."""

    filled = np.empty(matrix.shape, dtype=float)
    for start in range(0, matrix.shape[0], 100_000):
        _fill(matrix[start:start + 100_000], filled, start)
    return filled


def _filled_generated(n_rows, n_samples, dtype, seed):
    """A filled matrix built chunk by chunk, so the raw matrix is never whole.

    Same recipe as the test data (uniform values, 10 % missing), drawn per
    100,000-row chunk from one generator; float32 inputs are rounded to
    float32 before centring, as EIGER's float32 storage is.
    """

    rng = np.random.default_rng(seed)
    filled = np.empty((n_rows, n_samples), dtype=float)
    for start in range(0, n_rows, 100_000):
        rows = min(100_000, n_rows - start)
        raw = rng.random((rows, n_samples))
        raw[rng.random(raw.shape) < 0.1] = np.nan
        _fill(raw.astype(dtype), filled, start)
    return filled


# --------------------------------------------------------------------------
# layouts
# --------------------------------------------------------------------------


class _Prefilled(CentredRows):
    """``CentredRows`` over an already filled matrix: its ``_filled`` returns a
    fresh copy of the rows, as the real one returns a freshly centred block.
    Everything else -- the self-test, the layout, the fallback -- is the
    production code."""

    def _filled(self, start, stop):
        return self.matrix[start:stop].copy()

    def _filled_whole(self):
        return self.matrix


def _starts(kind, n_rows, m):
    if kind == "overlap_last":
        return [(s, s + m) for s in range(0, n_rows - m, m)] + [(n_rows - m, n_rows)]
    return [(s, min(s + m, n_rows)) for s in range(0, n_rows, m)]


def _blocked(filled, directions, kind, m):
    out = np.empty((filled.shape[0], directions.shape[0]), dtype=float)
    spans = _starts(kind, filled.shape[0], m)
    for start, stop in spans:
        out[start:stop] = filled[start:stop].copy() @ directions.T
    return out, spans


def _layouts(n_rows, m):
    seen, layouts = set(), []
    for q in (1, *ROUNDINGS):
        mq = -(-m // q) * q
        for kind in ("overlap_last", "remainder_last"):
            if mq >= n_rows:
                continue
            spans = tuple(_starts(kind, n_rows, mq))
            if spans in seen:
                continue
            seen.add(spans)
            name = kind if q == 1 else f"{kind}_m{q}"
            layouts.append((name, kind, mq))
    return layouts


# --------------------------------------------------------------------------
# comparison
# --------------------------------------------------------------------------


def _compare(whole, got, spans, quantile, boundary):
    rows_differ = np.flatnonzero(
        (whole.view(np.uint64) != got.view(np.uint64)).any(axis=1))
    n_rows = whole.shape[0]
    record = {
        "equal": bool(rows_differ.size == 0),
        "n_diff_rows": int(rows_differ.size),
    }
    conc_whole = _concentration_from_loadings(whole, quantile)
    conc_got = _concentration_from_loadings(got, quantile)
    record["concentration_equal"] = conc_whole.tobytes() == conc_got.tobytes()
    record["verdict_changed"] = bool(
        ((conc_whole <= boundary) != (conc_got <= boundary)).any())
    if rows_differ.size:
        delta = np.abs(whole[rows_differ] - got[rows_differ])
        scale = float(np.abs(whole).max())
        record["max_abs_delta"] = float(delta.max())
        record["max_abs_loading"] = scale
        record["max_rel_delta"] = float(delta.max() / scale) if scale else None
        record["max_abs_concentration_delta"] = float(
            np.abs(conc_whole - conc_got).max())
        for q in (4, 8, 16):
            record[f"row_mod_{q}"] = dict(sorted(
                Counter(int(v) for v in rows_differ % q).items()))
        block_of = np.searchsorted([a for a, _ in spans], rows_differ, side="right") - 1
        # rows covered twice (overlapping last block) belong to the last block,
        # whose write came last
        last_start = spans[-1][0]
        block_of = np.where(rows_differ >= last_start, len(spans) - 1, block_of)
        within = rows_differ - np.array([spans[b][0] for b in block_of])
        for q in (4, 8, 16):
            record[f"within_block_mod_{q}"] = dict(sorted(
                Counter(int(v) for v in within % q).items()))
        record["blocks_with_diffs"] = sorted({int(b) for b in block_of})
        from_end = n_rows - 1 - rows_differ
        record["dist_from_end_min"] = int(from_end.min())
        record["dist_from_end_max"] = int(from_end.max())
        record["first_diff_rows"] = [int(v) for v in rows_differ[:12]]
    return record


def _probe_matrix(filled, label, m, ks, quantile, boundary, direction_seed):
    n_rows, n_samples = filled.shape
    cases = []
    for k in ks:
        if k >= n_samples:
            continue
        directions = _directions(n_samples, k, seed=direction_seed)
        t0 = time.perf_counter()
        whole = filled @ directions.T
        rows = _Prefilled(filled, block_rows=m)
        got = rows.loadings(directions)
        report = dict(rows.report)
        if report["method"] == "blocked":
            spans = _starts("overlap_last", n_rows, m)
        else:
            spans = [(0, n_rows)]
        base = {**label, "k": k, "block_rows": m}
        cases.append({**base, "layout": "production", "n_blocks": len(spans),
                      "report": report,
                      **_compare(whole, got, spans, quantile, boundary)})
        for name, kind, mq in _layouts(n_rows, m):
            got, spans = _blocked(filled, directions, kind, mq)
            cases.append({**base, "layout": name, "layout_rows": mq,
                          "n_blocks": len(spans),
                          **_compare(whole, got, spans, quantile, boundary)})
        cases[-1]["seconds_for_k"] = round(time.perf_counter() - t0, 3)
    return cases


# --------------------------------------------------------------------------
# environment
# --------------------------------------------------------------------------


def _environment():
    env = {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "threads_env": {key: os.environ.get(key) for key in (
            "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS")},
        "cpu_count": os.cpu_count(),
    }
    try:
        with open("/proc/cpuinfo") as fh:
            info = fh.read()
        names = sorted({line.split(":", 1)[1].strip() for line in info.splitlines()
                        if line.startswith("model name")})
        flags = next((line.split(":", 1)[1].split() for line in info.splitlines()
                      if line.startswith("flags")), [])
        env["cpu_model"] = names
        env["simd"] = sorted(f for f in flags
                             if f in {"fma", "avx", "avx2"} or f.startswith("avx512"))
    except OSError:
        env["cpu_model"] = platform.processor()
    try:
        config = np.show_config(mode="dicts")
        env["numpy_blas"] = config.get("Build Dependencies", {}).get("blas")
        env["numpy_simd"] = config.get("SIMD Extensions")
    except Exception as exc:  # pragma: no cover - diagnostic only
        env["numpy_blas"] = f"unavailable: {exc}"
    try:
        from threadpoolctl import threadpool_info

        env["threadpoolctl"] = threadpool_info()
    except Exception as exc:  # pragma: no cover - diagnostic only
        env["threadpoolctl"] = f"unavailable: {exc}"
    env["eiger_constants"] = {
        "LOADING_BLOCK_ROWS": core.LOADING_BLOCK_ROWS,
        "LOADING_MIN_BLOCK_BYTES": core.LOADING_MIN_BLOCK_BYTES,
        "LOADING_SELFTEST_BLOCKS": core.LOADING_SELFTEST_BLOCKS,
    }
    return env


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--max-case-gb", type=float, default=1.5,
                    help="skip a real shape whose filled matrix exceeds this")
    ap.add_argument("--quick", action="store_true",
                    help="test shapes and one real shape only")
    args = ap.parse_args(argv)

    config = Eiger2Config()
    quantile = config.deflation_concentration_quantile
    boundary = float(config.deflation_max_concentration)
    started = time.perf_counter()
    cases, skipped = [], []

    for n_rows, m in TEST_SHAPES:
        for dtype in (np.float64, np.float32):
            label = {"group": "test_shapes", "n_rows": n_rows, "n_samples": 13,
                     "dtype": np.dtype(dtype).name}
            filled = _filled_from(_test_matrix(n_rows, 13, dtype=dtype))
            cases += _probe_matrix(filled, label, m, KS, quantile, boundary, 1)
            print(f"[probe] {label} done", flush=True)

    real = []
    for n_samples in (100, 374):
        m = max(core.LOADING_BLOCK_ROWS,
                -(-core.LOADING_MIN_BLOCK_BYTES // (8 * n_samples)))
        sizes = [core.LOADING_SELFTEST_BLOCKS * m + r for r in REAL_REMAINDERS]
        real += [(n_samples, n_rows, m) for n_rows in [*sizes, CHR21_ROWS]]
    if args.quick:
        real = real[:1]
    for n_samples, n_rows, m in real:
        gb = n_rows * n_samples * 8 / 1e9
        if gb > args.max_case_gb:
            skipped.append({"n_rows": n_rows, "n_samples": n_samples,
                            "filled_gb": round(gb, 3), "reason": "--max-case-gb"})
            continue
        for dtype in (np.float64, np.float32):
            label = {"group": "real_block_size", "n_rows": n_rows,
                     "n_samples": n_samples, "dtype": np.dtype(dtype).name,
                     "filled_gb": round(gb, 3)}
            filled = _filled_generated(n_rows, n_samples, dtype, seed=n_rows)
            cases += _probe_matrix(filled, label, m, KS, quantile, boundary, 8)
            del filled
            print(f"[probe] {label} done", flush=True)

    summary = {}
    for case in cases:
        key = f"{case['group']}/{case['layout']}"
        entry = summary.setdefault(key, {"cases": 0, "equal": 0,
                                         "verdict_changed": 0,
                                         "max_rel_delta": 0.0})
        entry["cases"] += 1
        entry["equal"] += int(case["equal"])
        entry["verdict_changed"] += int(case["verdict_changed"])
        entry["max_rel_delta"] = max(entry["max_rel_delta"],
                                     case.get("max_rel_delta") or 0.0)
    production = [c for c in cases if c["layout"] == "production"]
    result = {
        "tool": "tools/blas_block_probe.py",
        "environment": _environment(),
        "boundary": boundary,
        "quantile": quantile,
        "n_cases": len(cases),
        "all_equal": all(c["equal"] for c in cases),
        "production_self_test_blind": [
            {k: c[k] for k in ("group", "n_rows", "n_samples", "dtype", "k")}
            for c in production
            if c["report"].get("method") == "blocked"
            and c["report"].get("self_test") == "passed" and not c["equal"]],
        "summary": summary,
        "skipped": skipped,
        "seconds": round(time.perf_counter() - started, 1),
        "cases": cases,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1) + "\n")
    print(f"{'group/layout':48s} {'cases':>6s} {'equal':>6s} {'flips':>6s} "
          f"{'max rel delta':>14s}")
    for key, entry in summary.items():
        print(f"{key:48s} {entry['cases']:6d} {entry['equal']:6d} "
              f"{entry['verdict_changed']:6d} {entry['max_rel_delta']:14.3e}")
    print(f"[probe] {len(cases)} cases, all equal: {result['all_equal']}, "
          f"self-test passed but blocks differ: "
          f"{len(result['production_self_test_blind'])}, skipped: {skipped}, "
          f"{result['seconds']} s -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
