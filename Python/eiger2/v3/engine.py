"""The v3 engine: mode ``win`` with a keyed random stream (research, opt-in).

:func:`run` is reached only through ``call_coordinated_regions(...,
engine=EngineConfig(...))`` (``eiger2 call --engine v3``). It refuses the
legacy profile, so ``--legacy`` and ``--mode adj`` cannot run it.

What is the same as v2 (shared by import, one definition each): the caller
profile, edge eligibility, chromosome blocks and lag feasibility
(:class:`~eiger2.coordination.ScanGeometry`), the lag draws
(``default_rng(seed + 977)``), segmentation, the region score, the FDR
estimator and the region table.

What the engine does itself:

* **One scan path.** The observed scan and every permutation scan run
  :meth:`Scanner.scan`. The observed scan reads the stored rows; a
  permutation scan reads one permuted chromosome buffer, filled by the keyed
  stream (:mod:`eiger2.v3.rng`), each row generated once per scan.
* **Statistic.** Per-CpG moments (mean, sum, variance) are computed once
  per run, from the stored row. A pair of fully observed CpGs costs one dot
  product of centred rows; any other pair takes v2's pairwise-complete
  arithmetic. In the observed scan every pair statistic is v2's bit for bit
  at the same storage precision (window means are summed directly, so the
  edge statistic agrees to about 1e-13 and the threshold bit for bit on
  every matrix tried). In a permuted scan the moments are still those of
  the stored row: permuting a row does not change its observed values, but
  v2 re-centres the permuted row and its mean can differ in the last bit,
  so a permuted scan agrees with v2's scan of the same permuted matrix to
  about 1e-14, not bit for bit (DESIGN_v2 section 4).
* **Lag null in every scan**, with v2's bookkeeping rule for rule (pieces,
  eligibility, the last-position drop, ``null_positions_offered``), and the
  quantile from an exact top-K buffer (:mod:`eiger2.v3.quantile`).
* **Exact skips** (``EngineConfig.exact_skips``). (1) A lag pair statistic
  that no admissible null position uses is not computed, in any scan.
  (2) In permuted scans only, the window statistic of an edge in an eligible
  run spanning fewer than ``min_cpgs`` CpGs is not computed: such a run
  cannot hold a region. Neither changes a threshold, a region, a score or a
  q-value. The permuted ``n_candidate_edges`` of ``permutations.csv`` then
  counts edges in runs of at least ``min_cpgs`` CpGs only.

No result depends on threads, ``chunk_rows`` or worker processes.
"""

from __future__ import annotations

import contextlib
import math
import mmap
import os
import pickle
import shutil
import sys
import tempfile
import threading
import time
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .. import __version__
from ..coordination import (
    COORDINATE_SYSTEMS,
    FDR_FORMULA,
    FDR_FORMULA_VERSION,
    REFERENCE_PROFILE_NAMES,
    RUN_SCHEMA,
    CandidateThresholdError,
    PermutationScanError,
    RegionFdrConfig,
    RegionFdrRun,
    ScanGeometry,
    ScanResult,
    _draw_lags,
    _infeasible_message,
    _missingness_contract,
    _peak_rss_mb,
    _plain,
    _Progress,
    _region_table,
    coordination_fdr,
    eiger2_config,
    permutation_failed,
    samples_sha256,
)
from ..core import (
    _standardise_locations,
    chromosome_sort_permutation,
    region_area,
    segment,
)
from ..execution import ExecutionConfig
from ..fastpath import (
    _numba_cache_location,
    _same,
    pairwise_plan,
)
from ..runinfo import MemoryMonitor, execution_block, reproducibility_block
from . import rng as stream
from .config import EngineConfig
from .quantile import TopK, buffer_size, spare_capacity
from .storage import CodedMatrix, StoredRows, storage_lut

__all__ = ["ENGINE_NAME", "EngineError", "Scanner", "run", "selftest"]

ENGINE_NAME = "v3"
GIB = 1024 ** 3
#: Fixed per-process overhead in the memory estimate (interpreter, numpy,
#: numba and its compiled kernels).
PROCESS_OVERHEAD_BYTES = 350 * 2 ** 20


class EngineError(ValueError):
    """The v3 engine cannot run this request (a ``ValueError``, so that the
    command line reports it as an input error)."""


# --------------------------------------------------------------------------
# kernels and their self-test
# --------------------------------------------------------------------------

_STATE: dict[str, Any] = {}


def _kernels():
    """The compiled kernels, or :class:`EngineError` without numba."""

    module = _STATE.get("kernels")
    if module is None:
        # Before numba is imported: a writable home for cache=True (an
        # unwritable install would otherwise fail, or compile in every
        # worker process).
        _STATE["numba_cache"] = _numba_cache_location()
        try:
            import numba
        except ImportError:
            numba = None
        if numba is not None and numba.config.DISABLE_JIT:
            raise EngineError(
                "the v3 engine is compiled code and cannot run with "
                "NUMBA_DISABLE_JIT set; unset it, or run the v2 code (no "
                "engine option)")
        try:
            from . import _v3kernels as module
        except ImportError as exc:
            raise EngineError(
                "the v3 engine needs numba (its kernels are compiled; there is "
                "no numpy fallback); install it with: pip install numba (or "
                "install the EIGER wheel with its [fast] extra)"
            ) from exc
        _STATE["kernels"] = module
    return module


def _selftest_matrix(n: int, seed: int) -> np.ndarray:
    """Informative test rows: varied values, scattered and whole-row gaps,
    a constant row, and rows that share their observed samples."""

    rng = np.random.default_rng(seed)
    x = np.clip(rng.normal(0.5, 0.2, size=(48, n)), 0.0, 1.0)
    x[5, rng.random(n) < 0.3] = np.nan
    x[6, rng.random(n) < 0.3] = np.nan
    x[7, : n // 2] = np.nan
    x[20] = np.nan
    x[30] = 0.25
    x[31, 0] = np.nan
    return x


def selftest(matrices=None) -> dict:
    """The engine's kernels against their references (cached per process).

    * the random stream against the Random123 known-answer vectors
      (:func:`eiger2.v3.rng.selftest`);
    * the pair statistic against v2's numpy code
      (``core._pair_statistic_numpy`` on ``centre_cpgs``), bit for bit, on
      float64 rows and on the same rows read as float32 and as uint8 codes.

    ``status`` is ``"passed"`` only when the comparison saw informative
    pairs: finite statistics from fully observed pairs and from pairs with
    missing values. A comparison of degenerate rows is ``"inconclusive"``,
    never ``"passed"`` (lesson 14e of v2.3.1). ``matrices`` replaces the
    built-in test rows (tests use it to show a degenerate input).
    """

    cached = matrices is None
    if cached and "selftest" in _STATE:
        return _STATE["selftest"]
    report = _selftest(matrices)
    if cached:
        _STATE["selftest"] = report
    return report


def _selftest(matrices) -> dict:
    from ..convert import build_codes
    from ..core import _pair_statistic_numpy, centre_cpgs

    k = _kernels()
    report: dict[str, Any] = {"rng": stream.selftest()}
    if report["rng"]["status"] != "passed":
        return {**report, "status": report["rng"]["status"],
                "reason": "random stream: " + report["rng"]["reason"]}
    if matrices is None:
        matrices = [_selftest_matrix(n, seed)
                    for n, seed in ((7, 1), (13, 2), (100, 3), (129, 4),
                                    (374, 5))]
    informative_full = informative_masked = 0
    for x64 in matrices:
        x64 = np.ascontiguousarray(x64, dtype=np.float64)
        n = x64.shape[1]
        variants: list[tuple[str, np.ndarray, np.ndarray, np.ndarray]] = [
            ("float64", x64, np.zeros(256), x64),
        ]
        x32 = x64.astype(np.float32)
        variants.append(("float32", x32, np.zeros(256), x32.astype(np.float64)))
        coarse = np.round(x64 * 200) / 200          # at most 201 distinct values
        built = build_codes(coarse)
        if not isinstance(built, str):
            codes, lut = built
            variants.append(("uint8", codes, storage_lut(lut, "float64"), coarse))
        plan = pairwise_plan(n)
        left = np.arange(0, x64.shape[0] - 1, dtype=np.int64)
        right = left + 1
        for name, stored, lut, values in variants:
            rows = stored.shape[0]
            n_obs = np.zeros(rows, dtype=np.int32)
            mean = np.zeros(rows)
            s1 = np.zeros(rows)
            var = np.zeros(rows)
            lows = np.zeros(1)
            highs = np.zeros(1)
            k.row_moments(stored, lut, False, n_obs, mean, s1, var, *plan,
                          rows, lows, highs)
            for correlation in (True, False):
                out = np.empty(left.size)
                k.pair_rows(stored, lut, mean, s1, var, left, right,
                            correlation, 0.0, 5, out, *plan)
                residuals = centre_cpgs(values)
                with np.errstate(all="ignore"):
                    reference = _pair_statistic_numpy(
                        residuals[:-1], residuals[1:],
                        "correlation" if correlation else "covariance", 5)
                # Bit for bit on every value that is not NaN, and the same
                # NaN pattern: a NaN's sign and payload differ between
                # platforms (0/0 is -NaN on x86-64) and carry no meaning.
                if not _same(out, reference)[0]:
                    return {**report, "status": "failed",
                            "reason": f"the {name} pair statistic differs from "
                                      f"the numpy reference at n = {n}"}
                full = np.isfinite(values).all(axis=1)
                both = full[:-1] & full[1:]
                finite = np.isfinite(reference) & (reference != 0)
                informative_full += int(np.sum(finite & both))
                informative_masked += int(np.sum(finite & ~both))
    report["informative_pairs"] = {"fully_observed": informative_full,
                                   "with_missing": informative_masked}
    if informative_full < 20 or informative_masked < 4:
        return {**report, "status": "inconclusive",
                "reason": f"too few informative pairs ({informative_full} fully "
                          f"observed, {informative_masked} with missing values) "
                          "to test the pair statistic"}
    return {**report, "status": "passed", "reason": ""}


def _require_selftest() -> dict:
    _kernels()                  # refuses first when there is no compiler
    report = selftest()
    if report["status"] != "passed":
        raise EngineError(
            f"the v3 engine's kernel self-test is {report['status']} "
            f"({report['reason']}); the engine has no other code path and "
            "does not run"
        )
    return report


# --------------------------------------------------------------------------
# threads
# --------------------------------------------------------------------------


#: numba's workqueue threading layer (the only one on macOS without TBB or
#: OpenMP) aborts the process when two Python threads launch parallel kernels
#: at once, and the thread count is process-wide; so one engine run at a time
#: per process, and a second concurrent caller gets an error (as v2's
#: ``fastpath.threaded_kernel_section`` does for its kernels).
_RUN_LOCK = threading.Lock()


@contextlib.contextmanager
def _one_run():
    if not _RUN_LOCK.acquire(blocking=False):
        raise EngineError(
            "two Python threads called the v3 engine at once; its compiled "
            "kernels do not allow this. Run concurrent calls in separate "
            "processes.")
    try:
        yield
    finally:
        _RUN_LOCK.release()


@contextlib.contextmanager
def _numba_threads(threads: int):
    import numba

    pool = int(numba.config.NUMBA_NUM_THREADS)
    if threads > pool:
        raise EngineError(
            f"threads={threads} exceeds numba's thread pool ({pool}); start "
            f"the run with NUMBA_NUM_THREADS={threads} or more"
        )
    previous = numba.get_num_threads()
    numba.set_num_threads(int(threads))
    try:
        yield
    finally:
        numba.set_num_threads(previous)


# --------------------------------------------------------------------------
# the prepared input
# --------------------------------------------------------------------------


class Prepared:
    """The analysed matrix and everything a scan needs that does not depend
    on the permutation: the stored values, the per-row moments, the sorted
    location frame and its geometry, and the chromosome stream keys."""

    def __init__(self, source, lut, storage, frame, geometry, mean, s1, var):
        self.source = source                # float ndarray, or uint8 codes
        self.lut = lut                      # float64[256]
        self.storage = np.dtype(storage)    # precision of the values
        self.frame = frame
        self.geometry = geometry
        self.mean, self.s1, self.var = mean, s1, var
        self.n_cpg, self.n_samples = (int(v) for v in source.shape)
        blocks = geometry.blocks()
        self.blocks = blocks
        self.block_starts = np.asarray(
            [s for _n, s, _e in blocks] + [self.n_cpg], dtype=np.int64)
        keys = stream.chromosome_keys([n for n, _s, _e in blocks])
        self.keys_lo = np.ascontiguousarray(keys & np.uint64(0xFFFFFFFF))
        self.keys_hi = np.ascontiguousarray(keys >> np.uint64(32))
        if blocks and max(e - s for _n, s, e in blocks) >= stream.SEED_LIMIT:
            raise EngineError("a chromosome has 2**32 rows or more; the "
                              "random stream numbers rows in 32 bits")
        self.coded = source.dtype == np.uint8
        #: The dtype of a row buffer: the codes, or the storage precision.
        self.buffer_dtype = np.dtype(np.uint8) if self.coded else self.storage


def _check_range(low: float, high: float) -> None:
    """v2's range rule, over every value that is not NaN."""

    if low < -1e-9 or high > 1 + 1e-9:
        raise ValueError(
            "betas must be methylation proportions in [0, 1]; values range "
            f"from {low:.3f} to {high:.3f} (divide percentages by 100)"
        )


def _is_memory_map(array) -> bool:
    """Whether ``array``'s data is a memory-mapped file."""

    seen = 0
    while array is not None and seen < 16:
        if isinstance(array, (np.memmap, mmap.mmap)):
            return True
        array = getattr(array, "base", None)
        seen += 1
    return False


def _narrowed(matrix: np.ndarray, permutation, storage: np.dtype,
              step: int) -> tuple[np.ndarray, float, float]:
    """``matrix`` (rows in ``permutation`` order when given) as a new array
    in ``storage``, with the smallest and largest value that is not NaN
    **before** the rounding (``inf, -inf`` when there is none; infinities
    count). Works a block of rows at a time."""

    n_rows = matrix.shape[0]
    out = np.empty(matrix.shape, dtype=storage)
    low, high = math.inf, -math.inf
    for start in range(0, n_rows, max(1, int(step))):
        stop = min(start + max(1, int(step)), n_rows)
        block = (matrix[start:stop] if permutation is None
                 else matrix[permutation[start:stop]])
        if block.size:
            with np.errstate(invalid="ignore"):
                least = float(np.fmin.reduce(block, axis=None))
                most = float(np.fmax.reduce(block, axis=None))
            if least == least:                  # not an all-NaN block
                low, high = min(low, least), max(high, most)
        np.copyto(out[start:stop], block, casting="same_kind")
    return out, low, high


def _prepare(betas, locations, config: RegionFdrConfig, engine: EngineConfig,
             chunk: int, say) -> tuple[Prepared, np.ndarray, dict, Any]:
    """The engine's ``coordination._prepare``: sort, check, count, filter.

    Returns the prepared input, ``source_index`` (the analysed rows' indices
    in the sorted input), v2's ``input`` summary, and the object the axis
    annotations read. A float matrix that is already in canonical order with
    nothing filtered is used where it is (a memory map stays a memory map);
    its values are rounded to the storage precision as they are read.
    """

    k = _kernels()
    storage = np.dtype(engine.storage)
    coded = bool(getattr(betas, "is_coded", False))
    if coded:
        # The table and the codes are checked again here: the object may
        # have been built, or changed, outside the loader.
        coded_matrix = CodedMatrix(betas.codes, betas.lut)
        # An earlier check counts only for the same table size and for
        # codes nobody can have written to since.
        if not (getattr(betas, "_checked", False)
                and getattr(betas, "_checked_k", None) == coded_matrix.k
                and not coded_matrix.codes.flags.writeable):
            coded_matrix.check_codes()
            if not coded_matrix.codes.flags.writeable:
                betas._checked, betas._checked_k = True, coded_matrix.k
        matrix = np.asarray(coded_matrix.codes)
        if coded_matrix.lut.dtype == np.float32 and engine.storage != "float32":
            raise EngineError("the lookup table holds float32 values; they "
                              "need float32 storage")
        lut = storage_lut(coded_matrix.lut, engine.storage)
    else:
        matrix = np.asarray(betas)
        if matrix.ndim != 2:
            raise ValueError("betas must be a two-dimensional CpG-by-sample "
                             "matrix")
        if not np.issubdtype(matrix.dtype, np.number) or np.issubdtype(
                matrix.dtype, np.complexfloating):
            raise ValueError("betas must be numeric")
        if matrix.dtype not in (np.float32, np.float64):
            matrix = matrix.astype(storage)
        if matrix.dtype == np.float32 and engine.storage != "float32":
            # v2's rule, as the loader applies it to a file.
            raise EngineError("betas holds float32 values; they need float32 "
                              "storage (analysing them as float64 would not "
                              "match a run on the original values)")
        lut = np.zeros(256, dtype=np.float64)
    if matrix.ndim != 2:
        raise ValueError("betas must be a two-dimensional CpG-by-sample matrix")
    n_cpg, n_samples = (int(v) for v in matrix.shape)
    if n_samples < 1 or n_cpg < 1:
        raise ValueError("betas must have at least one row and one column")

    frame = _standardise_locations(locations, n_cpg)
    permutation, chromosome_order = chromosome_sort_permutation(frame)
    in_order = bool(np.array_equal(permutation, np.arange(n_cpg)))
    frame = frame.iloc[permutation].reset_index(drop=True)
    narrow = not coded and matrix.dtype != storage   # float64 at float32
    if narrow and (not in_order or not _is_memory_map(betas)):
        # Stored at the storage precision. The range is checked on the
        # values as given, before they are rounded: a value just outside
        # [0, 1] must not round into it (and the answer must not depend on
        # the order of the input rows).
        matrix, low, high = _narrowed(
            matrix, None if in_order else permutation, storage, chunk)
        _check_range(low, high)
    elif not in_order:
        matrix = np.ascontiguousarray(matrix[permutation])
    elif not matrix.flags.c_contiguous:
        matrix = np.ascontiguousarray(matrix)
    # A float64 memory map in canonical order stays where it is; its values
    # are rounded to the storage precision when they are read.
    round32 = (not coded and matrix.dtype == np.float64
               and storage == np.float32)

    plan = pairwise_plan(n_samples)
    n_obs = np.empty(n_cpg, dtype=np.int32)
    mean = np.empty(n_cpg)
    s1 = np.empty(n_cpg)
    var = np.empty(n_cpg)
    n_chunks = (n_cpg + chunk - 1) // chunk
    lows = np.empty(n_chunks)
    highs = np.empty(n_chunks)
    k.row_moments(matrix, lut, round32, n_obs, mean, s1, var, *plan, chunk,
                  lows, highs)
    # Over every value that is not NaN (an all-NaN matrix leaves inf, -inf).
    _check_range(float(lows.min()), float(highs.max()))
    keep = np.ones(n_cpg, dtype=bool)
    if config.min_sample_fraction > 0:
        keep = n_obs >= math.ceil(config.min_sample_fraction * n_samples)
    if not keep.all():
        matrix = np.ascontiguousarray(
            matrix[keep], dtype=matrix.dtype if coded else storage)
        mean, s1, var = mean[keep].copy(), s1[keep].copy(), var[keep].copy()
        round32 = False if not coded else round32
    elif round32:
        pass
    frame = frame.loc[keep].reset_index(drop=True)
    source_index = np.flatnonzero(keep)
    observed = n_obs[keep].astype(np.int64)
    size = int(matrix.shape[0]) * n_samples
    input_summary = {
        "n_cpg_input": int(n_cpg),
        "n_cpg_analysed": int(matrix.shape[0]),
        "n_samples": int(n_samples),
        "n_cpg_dropped_min_sample_fraction": int((~keep).sum()),
        "min_sample_fraction": float(config.min_sample_fraction),
        "n_cpg_all_missing_analysed": int(np.sum(observed == 0)),
        "missing_fraction_analysed": (
            float(1.0 - observed.sum() / size) if size else 0.0),
        "chromosome_order": [str(c) for c in chromosome_order],
        "n_chromosomes_analysed": int(frame["chr"].nunique()),
        "input_order_changed_by_sort": not in_order,
        "storage_dtype": engine.storage,
        "stored_as": ("uint8 codes" if coded else str(matrix.dtype)),
    }
    geometry = ScanGeometry(frame)
    prepared = Prepared(matrix, lut, storage, frame, geometry, mean, s1, var)
    # What the axis annotations read: the stored values in the storage
    # precision, decoded only where asked.
    if coded:
        axis_rows = StoredRows(CodedMatrix(matrix, betas.lut), engine.storage)
    elif matrix.dtype == storage:
        axis_rows = matrix
    else:
        axis_rows = StoredRows(matrix, engine.storage)
    return prepared, source_index, input_summary, axis_rows


# --------------------------------------------------------------------------
# one scan
# --------------------------------------------------------------------------


class Scanner:
    """Runs complete scans of a :class:`Prepared` input (one per process).

    :meth:`scan` with ``b = 0`` is the observed scan; ``b >= 1`` is
    permutation ``b``. Both run the same code; they differ in where a
    chromosome's rows come from and in which edges may be skipped.
    """

    def __init__(self, prepared: Prepared, config: RegionFdrConfig,
                 engine: EngineConfig) -> None:
        self.p = prepared
        self.config = config
        self.engine = engine
        self.profile = config.profile
        self.k = _kernels()
        self.plan = pairwise_plan(prepared.n_samples)
        self.chunk = int(engine.chunk_rows)
        profile = self.profile
        self.window = int(profile.window)
        self.span = max(self.window, 2)
        self.pad = self.span if engine.chrom_padding == "v2" else 0
        self.correlation = profile.statistic == "correlation"
        self.required = max(
            int(profile.min_paired_samples),
            int(np.ceil(profile.min_paired_fraction * prepared.n_samples)))
        cfg = eiger2_config(profile, seed=config.random_seed)
        self.eligible = prepared.geometry.eligible(cfg)
        self.feasibility = prepared.geometry.feasibility(cfg)
        self.n_edges = max(prepared.n_cpg - 1, 0)
        # Edges a permuted scan computes (exact skip 2).
        self.long_run = np.zeros(max(self.n_edges, 1), dtype=np.bool_)
        self.short_run_edges = int(self.k.edges_in_long_runs(
            np.ascontiguousarray(self.eligible), int(profile.min_cpgs),
            self.long_run)) if self.n_edges else 0
        self.mask_fixed = config.mask_mode == "mask_fixed"
        self.seed = np.uint64(stream.check_seed(config.permutation_seed,
                                                config.fdr_replicates))
        self._buffer: np.ndarray | None = None
        self._scratch: dict[str, np.ndarray] = {}
        self._perm_stat: np.ndarray | None = None
        self._dummy_edges = np.zeros(1, dtype=np.bool_)

    # -- sizes ---------------------------------------------------------------

    def largest_padded_rows(self) -> int:
        n_cpg = self.p.n_cpg
        return max((min(e + self.pad, n_cpg) - max(s - self.pad, 0)
                    for _n, s, e in self.p.blocks), default=0)

    def n_lag_replicates(self) -> int:
        if self.engine.lag_scheme == "fixed_rows":
            return len(self.engine.lag_rows)
        return int(self.profile.null_replicates)

    def estimate_bytes(self) -> dict[str, int]:
        """What one scanning process allocates, by part (bytes)."""

        p = self.p
        largest = max((e - s for _n, s, e in p.blocks), default=0)
        reps = self.n_lag_replicates()
        k = buffer_size(max(reps * p.n_cpg, 1), self.profile.null_quantile)
        return {
            # also holds the observed rows when they need rounding
            "row_buffer": int(self.largest_padded_rows() * p.n_samples
                                   * p.buffer_dtype.itemsize),
            "lag_pair_statistics": int(reps * (self.span - 1) * largest * 8),
            "lag_eligibility": int(reps * largest),
            "null_values": int(2 * largest * 8),
            "edge_statistic": int(self.n_edges * 8),
            "top_k": int(spare_capacity(k) * 8),
            "edge_masks": int(2 * self.n_edges),     # eligible, long_run
            "process_overhead": int(PROCESS_OVERHEAD_BYTES),
        }

    def observed_scan_bytes(self) -> int:
        """What the observed scan adds to the process: every part but the
        row buffer, which it needs only to round float64 rows."""

        parts = self.estimate_bytes()
        total = sum(parts.values()) - parts["process_overhead"]
        if self.p.source.dtype == self.p.buffer_dtype:
            total -= parts["row_buffer"]
        return int(total)

    def release(self) -> None:
        """Drop the scan buffers (they are allocated again when needed)."""

        self._buffer = None
        self._scratch = {}
        self._perm_stat = None

    # -- rows ----------------------------------------------------------------

    def _row_buffer(self) -> np.ndarray:
        if self._buffer is None:
            self._buffer = np.empty(
                (self.largest_padded_rows(), self.p.n_samples),
                dtype=self.p.buffer_dtype)
        return self._buffer

    def _observed_rows(self, lo: int, hi: int) -> np.ndarray:
        p = self.p
        rows = p.source[lo:hi]
        if rows.dtype == p.buffer_dtype:
            return rows
        # float64 values at float32 storage: rounded into the row buffer the
        # permutations use, so the observed scan allocates nothing of its own.
        out = self._row_buffer()[: hi - lo]
        np.copyto(out, rows, casting="same_kind")
        return out

    def _permuted_rows(self, b: int, lo: int, hi: int) -> np.ndarray:
        p = self.p
        out = self._row_buffer()
        if not 0 <= lo <= hi <= p.n_cpg or hi - lo > out.shape[0]:
            raise ValueError(
                f"rows {lo}:{hi} do not fit the permuted buffer of "
                f"{out.shape[0]} rows (the largest padded chromosome)")
        self.k.fill_permuted(p.source, lo, out, hi - lo, p.lut, self.mask_fixed,
                             self.seed, np.uint64(b), p.block_starts,
                             p.keys_lo, p.keys_hi, self.chunk)
        return out[: hi - lo]

    def permuted_matrix(self, b: int) -> np.ndarray:
        """Permutation ``b`` of the whole analysed matrix, as a new array in
        the buffer dtype (tests and checks; a scan never holds this)."""

        p = self.p
        out = np.empty((p.n_cpg, p.n_samples), dtype=p.buffer_dtype)
        self.k.fill_permuted(p.source, 0, out, p.n_cpg, p.lut, self.mask_fixed,
                             self.seed, np.uint64(b), p.block_starts,
                             p.keys_lo, p.keys_hi, self.chunk)
        return out

    # -- lags ----------------------------------------------------------------

    def _lags(self, seed: int):
        """Per lag replicate, the lag of every chromosome that has one."""

        cfg = eiger2_config(self.profile, seed=seed)
        blocks = self.p.blocks
        if self.engine.lag_scheme == "fixed_rows":
            maps = [{name: int(lag) for name, _s, _e in blocks
                     if self.feasibility[name]["l_max"] >= lag}
                    for lag in self.engine.lag_rows]
            with_lag = [b for b in blocks if any(b[0] in m for m in maps)]
            return cfg, maps, with_lag
        feasible = [b for b in blocks if self.feasibility[b[0]]["feasible"]]
        return cfg, _draw_lags(feasible, self.feasibility, cfg), feasible

    def _infeasible(self, cfg) -> str:
        if self.engine.lag_scheme == "fixed_rows":
            lags = ", ".join(f"{int(v):,}" for v in self.engine.lag_rows)
            longest = max((e - s for _n, s, e in self.p.blocks), default=0)
            return ("the distant-lag candidate threshold cannot be computed: "
                    f"none of the fixed lags ({lags} CpG rows) gives an "
                    f"admissible null position with a finite value (window "
                    f"{self.window}; a lag L needs a chromosome of at least "
                    f"{self.span - 1} x L + 2 retained CpGs; the longest has "
                    f"{longest:,}). Use smaller lags or supply more CpGs per "
                    "chromosome.")
        if self.p.frame is None:        # a worker process holds no frame
            return ("the distant-lag candidate threshold cannot be computed: "
                    "no admissible null position has a finite value in this "
                    "scan")
        return _infeasible_message(self.p.frame, cfg)

    # -- the scan ------------------------------------------------------------

    def scan(self, b: int, *, keep_statistic: bool = False) -> ScanResult:
        p, k = self.p, self.k
        seed = int(self.config.random_seed) + int(b)
        cfg, lag_maps, with_lag = self._lags(seed)
        n_reps = len(lag_maps)
        if not with_lag:
            raise CandidateThresholdError(self._infeasible(cfg))
        largest = max(e - s for _n, s, e in with_lag)
        scratch = self._scratch
        if scratch.get("S") is None or scratch["S"].shape != (
                n_reps, self.span - 1, largest):
            scratch["S"] = np.empty((n_reps, self.span - 1, largest))
            scratch["E"] = np.zeros((n_reps, largest), dtype=np.bool_)
            scratch["values"] = np.empty(largest)
            scratch["gathered"] = np.empty(largest)
            n_chunks = (largest + self.chunk - 1) // self.chunk
            scratch["kept"] = np.zeros(n_chunks, dtype=np.int64)
            scratch["finite"] = np.zeros(n_chunks, dtype=np.int64)
        S, E = scratch["S"], scratch["E"]

        observed = b == 0
        if observed or keep_statistic:
            stat = np.full(self.n_edges, np.nan)
        else:
            if self._perm_stat is None:
                self._perm_stat = np.empty(self.n_edges)
            stat = self._perm_stat
            stat.fill(np.nan)
        all_edges = observed or not self.engine.exact_skips
        edge_mask = self._dummy_edges if all_edges else self.long_run
        skip = bool(self.engine.exact_skips)

        top = TopK(n_reps * sum(e - s for _n, s, e in with_lag),
                   cfg.null_quantile)
        offered = 0
        replicate_has_piece = np.zeros(n_reps, dtype=bool)
        lags = np.zeros(n_reps, dtype=np.int64)
        usable = np.zeros(n_reps, dtype=np.int64)
        for name, start, end in p.blocks:
            n_c = end - start
            lo, hi = max(start - self.pad, 0), min(end + self.pad, p.n_cpg)
            W = (self._observed_rows(lo, hi) if observed
                 else self._permuted_rows(b, lo, hi))
            edge_ok = np.ascontiguousarray(
                self.eligible[start:max(end - 1, start)])
            lags[:] = 0
            usable[:] = 0
            for r, lag_map in enumerate(lag_maps):
                lag = int(lag_map.get(name, 0))
                if lag <= 0:
                    continue
                use = n_c - lag * (self.span - 1)
                if use < 2:                       # v2: an empty piece
                    continue
                any_ok, _count = k.lag_eligibility(edge_ok, n_c, lag,
                                                   self.window, use, E[r])
                if not any_ok:                    # v2: the piece is skipped
                    continue
                lags[r], usable[r] = lag, use
                offered += use
                replicate_has_piece[r] = True
            k.scan_chromosome(
                W, p.lut, lo, start, n_c, self.window, self.correlation,
                float(self.engine.s0), self.required, p.mean, p.s1, p.var,
                all_edges, edge_mask, stat, lags, usable, E, skip, S,
                *self.plan, self.chunk)
            for r in range(n_reps):
                if lags[r] <= 0:
                    continue
                use = int(usable[r])
                n_chunks = (use + self.chunk - 1) // self.chunk
                kept = scratch["kept"][:n_chunks]
                finite = scratch["finite"][:n_chunks]
                k.assemble_null(S[r], E[r], int(lags[r]), use, self.window,
                                float(top.cutoff), scratch["values"], kept,
                                finite, self.chunk)
                m = k.gather_kept(scratch["values"], kept, self.chunk,
                                  scratch["gathered"])
                top.add(scratch["gathered"][:m], n_finite=int(finite.sum()))
            del W
        if top.n == 0:
            raise CandidateThresholdError(self._infeasible(cfg))
        threshold = top.quantile()
        diagnostics = {
            "threshold_source": "lag_null_quantile", "streamed": True,
            "null_values": int(top.n),
            "null_positions_offered": int(offered),
            "null_coverage": float(top.n / offered) if offered else 0.0,
            "null_replicates": int(replicate_has_piece.sum()),
            "n_feasible_chromosomes": len(with_lag),
            "n_chromosomes": len(p.blocks),
        }
        profile = self.profile
        regions = segment(stat, self.eligible, threshold,
                          min_cpgs=profile.min_cpgs,
                          max_gap_edges=profile.max_gap_edges)
        areas = region_area(stat, regions, threshold)
        passing = int(np.sum(np.isfinite(stat) & (stat >= threshold)
                             & self.eligible))
        return ScanResult(
            regions=regions, areas=np.asarray(areas, float),
            threshold=float(threshold), n_candidate_edges=passing,
            n_eligible_edges=int(self.eligible.sum()),
            statistic=stat if (observed or keep_statistic) else None,
            diagnostics=diagnostics,
        )

    def scan_permutation(self, b: int) -> tuple[np.ndarray, dict]:
        """Permutation ``b``: its region scores and ``permutations.csv`` row."""

        result = self.scan(b)
        row = {
            "replicate": int(b),
            "internal_seed": int(self.config.random_seed) + int(b),
            "scan_threshold": float(result.threshold),
            "n_candidate_edges": int(result.n_candidate_edges),
            "n_regions": int(len(result.regions)),
            "null_values": (result.diagnostics or {}).get("null_values"),
        }
        return np.asarray(result.areas, float), row


# --------------------------------------------------------------------------
# memory
# --------------------------------------------------------------------------


def _memory_cap(engine: EngineConfig) -> tuple[int, str]:
    """The cap in bytes and which limit sets it."""

    from ..parallel import _cgroup_memory_limit, _physical_memory

    caps = {"memory_cap_gib": int(engine.memory_cap_gib * GIB)}
    cgroup = _cgroup_memory_limit()
    if cgroup:
        caps["cgroup_limit_x0.9"] = int(0.9 * cgroup)
    physical = _physical_memory()
    if physical:
        caps["physical_x0.75"] = int(0.75 * physical)
    source = min(caps, key=caps.get)
    return caps[source], source


def _check_observed_scan_fits(scanner: Scanner, engine: EngineConfig,
                              record: dict) -> None:
    """Refuse, before any scan, a run whose observed scan alone is over the
    cap (this is the only memory check a discovery-only run meets)."""

    from ..parallel import _current_footprint

    cap, source = _memory_cap(engine)
    parent = _current_footprint()
    needed = parent + scanner.observed_scan_bytes()
    record.update({
        "memory_cap_gib": round(cap / GIB, 3), "memory_cap_source": source,
        "observed_scan_estimate_gib": round(needed / GIB, 3),
    })
    if needed > cap:
        raise EngineError(
            f"the observed scan needs about {needed / GIB:.1f} GiB of memory, "
            f"above the cap of {cap / GIB:.1f} GiB ({source}); use uint8-coded "
            "input or raise the memory cap"
        )


def _memory_plan(scanner: Scanner, engine: EngineConfig, workers: int,
                 requested, cores: int, threads: int, b_total: int,
                 record: dict) -> tuple[int, int]:
    """The worker count the memory cap allows and the cap in bytes, or
    :class:`EngineError`. The caller has released the scanner's buffers, so
    the parent's footprint holds none of what the estimate counts.

    The cap is ``EngineConfig.memory_cap_gib`` (default 48, the protocol's
    cap), lowered to 0.9 x the cgroup memory limit and 0.75 x physical
    memory. It applies to every worker count: an explicit ``workers`` that
    does not fit is refused, ``"auto"`` is lowered to what fits.
    """

    from ..parallel import _current_footprint

    cap, source = _memory_cap(engine)
    parts = scanner.estimate_bytes()
    per_scanner = int(sum(parts.values()))
    parent = _current_footprint()
    record.update({
        "memory_cap_gib": round(cap / GIB, 3), "memory_cap_source": source,
        "scanner_estimate_gib": round(per_scanner / GIB, 3),
        "scanner_estimate_parts_mb": {k: round(v / 2 ** 20, 1)
                                      for k, v in parts.items()},
        "parent_footprint_gib": round(parent / GIB, 3),
    })
    # One process scanning in place adds its buffers to the parent; W
    # workers each hold a scanner of their own.
    in_process = parent + per_scanner - parts["process_overhead"]
    if requested == "auto":
        by_memory = max(0, cap - parent) // per_scanner
        by_cpu = max(1, cores // max(1, threads))
        workers = int(max(1, min(by_memory, by_cpu, b_total)))
        record.update({"workers_by_memory": int(by_memory),
                       "workers_by_cpu": int(by_cpu)})
    needed = in_process if workers <= 1 else parent + workers * per_scanner
    record["estimated_peak_gib"] = round(needed / GIB, 3)
    if needed > cap:
        raise EngineError(
            f"this run needs about {needed / GIB:.1f} GiB of memory with "
            f"{workers} worker(s) ({per_scanner / GIB:.2f} GiB per scanning "
            f"process), above the cap of {cap / GIB:.1f} GiB ({source}); use "
            "fewer workers, uint8-coded input, or raise the memory cap"
        )
    return workers, cap


# --------------------------------------------------------------------------
# worker processes
# --------------------------------------------------------------------------

_WORKER: dict[str, Any] = {}


def _open(spec: dict) -> np.ndarray:
    return np.memmap(spec["path"], dtype=np.dtype(spec["dtype"]), mode="r",
                     offset=spec["offset"], shape=tuple(spec["shape"]),
                     order="C")


def _init_worker(spec: dict) -> None:
    from ..parallel import _parent_watchdog

    if spec.get("parent_pid"):
        _parent_watchdog(int(spec["parent_pid"]))
    import numba

    numba.set_num_threads(int(spec["threads"]))
    source = np.asarray(_open(spec["matrix"]))
    # A1-S: a worker gets the scan geometry (chromosome blocks, edge
    # eligibility, lag feasibility), not the location frame: no chromosome
    # label per CpG is sent.
    with open(spec["geometry_path"], "rb") as handle:
        cache = pickle.load(handle)
    for value in cache.values():
        if isinstance(value, np.ndarray):
            value.setflags(write=False)
    frame = None
    geometry = ScanGeometry(frame)
    geometry._cache = cache
    moments = {name: np.load(spec["moments"][name], mmap_mode="r")
               for name in ("mean", "s1", "var")}
    prepared = Prepared(source, spec["lut"], spec["storage"], frame, geometry,
                        np.asarray(moments["mean"]), np.asarray(moments["s1"]),
                        np.asarray(moments["var"]))
    _WORKER["scanner"] = Scanner(prepared, spec["config"], spec["engine"])
    fault = os.environ.get("_EIGER2_V3_WORKER_FAULT", "")
    kind, _sep, at = fault.partition(":")
    _WORKER["fault"] = (kind, int(at)) if kind and at.isdigit() else None


def _scan_task(b: int) -> dict:
    from ..parallel import _current_footprint, _process_peak_mb

    scanner: Scanner = _WORKER["scanner"]
    reply: dict[str, Any] = {"b": b, "pid": os.getpid()}
    cpu = time.process_time()
    fault = _WORKER.get("fault")
    if fault is not None and fault == ("exit", b):
        os._exit(3)
    try:
        if fault is not None and fault == ("raise", b):
            raise MemoryError("simulated worker failure")
        areas, row = scanner.scan_permutation(b)
    except Exception as exc:  # noqa: BLE001 - reported to the parent
        import traceback

        reply["error"] = (type(exc).__name__, str(exc), traceback.format_exc())
        return reply
    reply.update(areas=areas, row=row, cpu_seconds=time.process_time() - cpu,
                 peak_mb=_process_peak_mb(), footprint=_current_footprint())
    return reply


def _run_in_workers(scanner: Scanner, raw_source, *, workers: int, threads: int,
                    execution: ExecutionConfig, cap_bytes: int, say,
                    resolved: dict) -> list[tuple[np.ndarray, dict]]:
    """Permutations ``1..B`` in ``workers`` spawn processes; outcomes in
    ``b`` order. Every permutation is keyed, so no state passes between
    them and the parent runs no record pass."""

    import multiprocessing
    from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
    from concurrent.futures.process import BrokenProcessPool

    from ..parallel import (
        _BlasOneThread,
        _current_footprint,
        _share_matrix,
        _SigtermCleanup,
    )

    p = scanner.p
    b_total = int(scanner.config.fdr_replicates)
    info: dict[str, Any] = {"start_method": "spawn", "workers": workers,
                            "threads_per_worker": threads}
    resolved["worker_run"] = info
    progress = _Progress(say, b_total)
    results: dict[int, dict] = {}
    futures: dict = {}
    footprints: dict[int, int] = {}
    tmp: Path | None = None
    executor = None

    def died(b: int, exc: BaseException) -> PermutationScanError:
        return permutation_failed(b, b_total, RuntimeError(
            f"a worker process died ({exc}); the most likely cause is that the "
            f"operating system killed it for lack of memory (out of memory). "
            f"Run with fewer --workers, or request more memory"))

    def collect(done) -> None:
        for future in done:
            b = futures.pop(future)
            try:
                reply = future.result()
            except BrokenProcessPool as exc:
                raise died(b, exc) from exc
            except Exception as exc:  # noqa: BLE001
                raise permutation_failed(b, b_total, exc) from exc
            if "error" in reply:
                name, message, trace = reply["error"]
                info["failed_traceback"] = trace
                raise PermutationScanError(
                    f"permutation scan {b} of {b_total} failed ({name}: "
                    f"{message}); no FDR is reported for an incomplete set of "
                    "permutation scans")
            results[b] = reply
            footprints[reply["pid"]] = int(reply.get("footprint") or 0)
            total = _current_footprint() + sum(footprints.values())
            info["footprint_peak_gib"] = max(info.get("footprint_peak_gib", 0.0),
                                             round(total / GIB, 3))
            if total > cap_bytes:
                raise PermutationScanError(
                    f"the run's processes hold {total / GIB:.1f} GiB, above "
                    f"the memory cap of {cap_bytes / GIB:.1f} GiB; stopped "
                    "(no FDR is reported). Use fewer --workers")
            progress.done(len(results), reply["row"]["n_regions"])

    guard = _SigtermCleanup(info)
    with guard:
        try:
            tmp = Path(tempfile.mkdtemp(prefix="eiger2-v3-workers-",
                                        dir=execution.temp_dir or None))
            shared = raw_source if _is_exactly(raw_source, p.source) else p.source
            moments = {}
            for name in ("mean", "s1", "var"):
                path = tmp / f"{name}.npy"
                np.save(path, getattr(p, name), allow_pickle=False)
                moments[name] = os.fspath(path)
            spec = {
                "matrix": _share_matrix(shared, tmp, info),
                "geometry_path": os.fspath(tmp / "geometry.pickle"),
                "moments": moments, "lut": p.lut, "storage": p.storage.name,
                "config": scanner.config, "engine": scanner.engine,
                "threads": threads, "parent_pid": os.getpid(),
            }
            # The scanner has already asked the geometry for everything a
            # scan reads, so its cache is complete.
            with open(spec["geometry_path"], "wb") as handle:
                pickle.dump(dict(p.geometry._cache), handle,
                            protocol=pickle.HIGHEST_PROTOCOL)
            say(f"permutations: {workers} worker processes (spawn), {threads} "
                f"thread(s) each; matrix shared as {info['matrix_shared_as']}")
            context = multiprocessing.get_context("spawn")
            with _BlasOneThread():
                executor = ProcessPoolExecutor(
                    max_workers=workers, mp_context=context,
                    initializer=_init_worker, initargs=(spec,))
                for b in range(1, b_total + 1):
                    try:
                        futures[executor.submit(_scan_task, b)] = b
                    except BrokenProcessPool as exc:
                        raise died(b, exc) from exc
                while futures:
                    done, _pending = wait(list(futures), timeout=0.5,
                                          return_when=FIRST_COMPLETED)
                    collect(done)
        except BaseException:
            guard.cleaning = True
            if executor is not None:
                for process in list(getattr(executor, "_processes", {}).values()):
                    process.terminate()
                executor.shutdown(wait=True, cancel_futures=True)
                executor = None
            raise
        finally:
            guard.cleaning = True
            if executor is not None:
                executor.shutdown(wait=True)
            if tmp is not None:
                shutil.rmtree(tmp, ignore_errors=True)

    peaks = [r["peak_mb"] for r in results.values() if r.get("peak_mb") is not None]
    info.update({
        "worker_pids": len({r["pid"] for r in results.values()}),
        "worker_cpu_seconds": float(sum(r["cpu_seconds"] for r in results.values())),
        "worker_peak_mb_max": max(peaks) if peaks else None,
        "worker_peak_mb_method": ("macOS lifetime max phys_footprint"
                                  if sys.platform == "darwin" else
                                  "Linux VmHWM (includes mapped input pages)"),
    })
    return [(results[b]["areas"], results[b]["row"])
            for b in range(1, b_total + 1)]


def _is_exactly(raw, array: np.ndarray) -> bool:
    """Whether ``array`` is ``raw``'s own data (same buffer, shape, dtype), so
    that workers may open ``raw``'s file instead of a copy."""

    if raw is None:
        return False
    raw = getattr(raw, "codes", raw)
    if not isinstance(raw, np.ndarray):
        return False
    return (raw.shape == array.shape and raw.dtype == array.dtype
            and raw.__array_interface__["data"][0]
            == array.__array_interface__["data"][0])


# --------------------------------------------------------------------------
# one run
# --------------------------------------------------------------------------


def _first_phase_threads(execution: ExecutionConfig, threads: int, cores: int,
                         record: dict) -> int:
    """Threads for the work before the permutations (preparing the input and
    the observed scan), which runs in this process alone.

    A run asked for ``workers`` processes of ``threads`` threads each may
    use ``workers x threads`` CPUs; until the workers exist this process
    uses that many threads rather than ``threads`` (every available core
    for ``workers="auto"``). Results do not depend on the thread count."""

    import numba

    pool = int(numba.config.NUMBA_NUM_THREADS)
    budget = (cores if execution.workers == "auto"
              else int(execution.workers) * threads)
    first = max(threads, min(budget, cores, pool))
    record["threads_before_permutations"] = first
    return first


def _permutation_threads(execution: ExecutionConfig, workers: int, cores: int,
                         threads: int, record: dict) -> int:
    """Threads per scanning process once the worker count is known.

    An explicit ``threads`` is kept. ``"auto"`` was resolved before the
    memory plan from the *requested* workers (1 per worker for
    ``workers="auto"``); when memory or the permutation count leaves fewer
    workers than that, the cores are shared among the workers there are."""

    if execution.threads != "auto":
        return threads
    import numba

    pool = int(numba.config.NUMBA_NUM_THREADS)
    share = max(1, min(cores // max(1, workers), pool))
    if share != threads:
        record["threads"] = share
        record["threads_reason"] = (
            f"{cores} cores / {workers} workers"
            + (f", numba thread pool {pool}" if share == pool
               and cores // max(1, workers) > pool else ""))
        numba.set_num_threads(share)
    return share


def _check_request(config: RegionFdrConfig, engine: EngineConfig,
                   execution: ExecutionConfig) -> None:
    profile = config.profile
    if profile.kind != "newer":
        raise EngineError(
            "the v3 engine runs mode win (the newer profile) only; --legacy "
            "and --mode adj always run the v2 code and cannot be combined "
            "with an engine setting"
        )
    engine.validate()
    if config.scan_mode != "chromosome":
        raise EngineError("the v3 engine scans one chromosome at a time; "
                          "scan_mode must be 'chromosome'")
    if execution.fast_paths == "off":
        raise EngineError("the v3 engine is compiled code; it cannot run with "
                          "fast_paths='off'")
    if engine.s0 != 0 and profile.statistic != "correlation":
        raise EngineError("s0 applies to the correlation statistic only")
    stream.check_seed(config.permutation_seed, config.fdr_replicates)


def run(
    betas,
    locations,
    *,
    engine: EngineConfig,
    sample_names: list[str] | None = None,
    config: RegionFdrConfig | None = None,
    progress=None,
    execution: ExecutionConfig | None = None,
    coordinate_system: str = "unspecified",
) -> RegionFdrRun:
    """Run mode ``win`` end to end on the v3 engine.

    The arguments are those of
    :func:`eiger2.coordination.call_coordinated_regions`, which dispatches
    here when it is given ``engine``. ``betas`` may also be a
    :class:`eiger2.v3.storage.CodedMatrix`. The values are analysed at
    ``engine.storage`` precision; ``config.storage_dtype`` is replaced by it
    in the run's records.
    """

    if coordinate_system not in COORDINATE_SYSTEMS:
        raise ValueError(f"coordinate_system must be one of {COORDINATE_SYSTEMS}; "
                         f"got {coordinate_system!r}")
    if not isinstance(engine, EngineConfig):
        raise EngineError("engine must be an eiger2.v3.EngineConfig")
    execution = execution or ExecutionConfig()
    execution.validate()
    config = config or RegionFdrConfig()
    config.validate()
    _check_request(config, engine, execution)
    config = replace(config, storage_dtype=engine.storage)
    from ..parallel import available_cores, children_cpu_seconds, resolve_threads

    cpu_started = time.process_time()
    children_started = children_cpu_seconds()
    resolved: dict[str, Any] = {}
    paths: dict[str, Any] = {}
    threads = resolve_threads(execution, resolved)
    _kernels()        # sets numba's cache home before numba is imported
    cores = available_cores()
    first = _first_phase_threads(execution, threads, cores, resolved)
    with _one_run(), MemoryMonitor() as memory, _numba_threads(first):
        kernel_report = _require_selftest()
        resolved["numba_cache"] = dict(_STATE.get("numba_cache") or {})
        run_ = _run(betas, locations, sample_names=sample_names, config=config,
                    engine=engine, progress=progress, execution=execution,
                    coordinate_system=coordinate_system, threads=threads,
                    cores=cores, resolved=resolved, paths=paths)
    manifest = run_.manifest
    manifest["execution"] = execution_block(
        execution, cpu_seconds=time.process_time() - cpu_started)
    manifest["execution"]["cpu_seconds_children"] = (
        children_cpu_seconds() - children_started)
    manifest["execution"]["resolved"] = resolved
    manifest["memory"] = {**memory.report(), "paths": paths}
    manifest["reproducibility"] = {
        **reproducibility_block(None),
        "rng": stream.stream_description(),
        "engine_selftest": _plain(kernel_report),
    }
    return run_


def _run(betas, locations, *, sample_names, config, engine, progress,
         execution, coordinate_system, threads, cores, resolved,
         paths) -> RegionFdrRun:
    profile = config.profile
    say = progress or (lambda _message: None)
    started = time.perf_counter()

    t0 = time.perf_counter()
    prepared, source_index, input_summary, axis_rows = _prepare(
        betas, locations, config, engine, int(engine.chunk_rows), say)
    t_prepare = time.perf_counter() - t0
    input_summary["coordinate_system"] = coordinate_system
    n_cpg, n_samples = prepared.n_cpg, prepared.n_samples
    if sample_names is not None and len(sample_names) != n_samples:
        raise ValueError("sample_names must match the matrix columns")
    if n_samples < profile.min_paired_samples:
        raise ValueError(f"at least {profile.min_paired_samples} samples are "
                         f"required; got {n_samples}")
    if n_cpg < 2:
        raise ValueError("at least two CpGs are required after filtering")
    frame = prepared.frame
    scanner = Scanner(prepared, config, engine)
    _check_observed_scan_fits(scanner, engine, resolved)

    say(f"observed scan: {n_cpg:,} CpGs x {n_samples} samples, profile "
        f"{profile.name}, engine {ENGINE_NAME}")
    t0 = time.perf_counter()
    observed = scanner.scan(0, keep_statistic=True)
    t_observed = time.perf_counter() - t0
    n_candidates = int(len(observed.regions))
    say(f"observed scan: {n_candidates:,} candidate regions, scan threshold "
        f"{observed.threshold:.6g} ({t_observed:.1f}s)")

    from ..axis import annotate_axes, empty_axis_columns

    t_axis = 0.0
    if config.axis_mode != "off" and n_candidates:
        say(f"axis annotations ({config.axis_mode}) on {n_candidates:,} "
            "candidate regions")
        t1 = time.perf_counter()
        axis_report: dict = {}
        axis_columns, axis_manifest = annotate_axes(
            axis_rows, observed.regions, mode=config.axis_mode,
            random_seed=config.random_seed, target_fdr=config.axis_target_fdr,
            low_memory=True, report=axis_report,
        )
        paths["axis_loadings"] = axis_report
        if axis_report.get("self_test") in ("failed", "inconclusive"):
            say(f"axis loadings: {axis_report['reason']}")
        t_axis = time.perf_counter() - t1
    else:
        axis_columns, axis_manifest = empty_axis_columns(
            n_candidates, mode=config.axis_mode)

    null_scores: list[np.ndarray] = []
    per_perm: list[dict] = []
    status = "ok"
    t_null = 0.0
    run_permutations = not config.discovery_only and n_candidates > 0
    if config.discovery_only:
        status = "discovery_only"
    elif n_candidates == 0:
        status = "no_candidates"
    paths.update({
        "engine": ENGINE_NAME,
        "permutation": ("keyed chromosome buffer" if run_permutations
                        else "not_run"),
        "scan": "v3 fused scan",
    })
    b_total = int(config.fdr_replicates)
    if run_permutations:
        requested = execution.workers
        resolved["workers_requested"] = requested
        workers = 1 if requested == "auto" else max(1, min(int(requested),
                                                           b_total))
        # The observed scan's buffers are dropped first: worker processes
        # hold their own, and a scan in this process allocates them again.
        scanner.release()
        workers, cap_bytes = _memory_plan(
            scanner, engine, workers, requested, cores, threads, b_total,
            resolved)
        resolved["workers"] = workers
        import numba

        numba.set_num_threads(threads)       # the first phase may have had more
        threads = _permutation_threads(execution, workers, cores, threads,
                                       resolved)
        t1 = time.perf_counter()
        if workers > 1:
            resolved["permutation_runner"] = "workers"
            raw = getattr(betas, "codes", betas)
            outcomes = _run_in_workers(
                scanner, raw, workers=workers, threads=threads,
                execution=execution, cap_bytes=cap_bytes, say=say,
                resolved=resolved)
        else:
            resolved["permutation_runner"] = "in_process"
            progress_lines = _Progress(say, b_total)
            outcomes = []
            for b in range(1, b_total + 1):
                try:
                    outcome = scanner.scan_permutation(b)
                except Exception as exc:
                    raise permutation_failed(b, b_total, exc) from exc
                outcomes.append(outcome)
                progress_lines.done(b, outcome[1]["n_regions"])
        t_null = time.perf_counter() - t1
        if len(outcomes) != b_total:  # pragma: no cover - runners raise first
            raise PermutationScanError("permutation scans are incomplete")
        for areas, row in outcomes:
            null_scores.append(areas)
            per_perm.append(row)

    fdr = None
    qvalue = None
    if run_permutations:
        fdr = coordination_fdr(observed.areas, null_scores,
                               n_permutations=b_total)
        qvalue = fdr.qvalue
    elif status == "no_candidates" and not config.discovery_only:
        qvalue = np.empty(0, dtype=float)

    regions = _region_table(observed, frame, source_index, profile, qvalue,
                            config.target_fdr, observed.statistic)
    for column, values in axis_columns.items():
        regions[column] = values

    n_selected = (int(regions["coordination_selected"].fillna(False).sum())
                  if qvalue is not None else None)
    thresholds = np.array([p["scan_threshold"] for p in per_perm], dtype=float)
    ratio: dict[str, Any] = {"observed_threshold": float(observed.threshold)}
    if thresholds.size:
        mean_perm = float(thresholds.mean())
        ratio["mean_permuted_threshold"] = mean_perm
        ratio["sd_permuted_threshold"] = (
            float(thresholds.std(ddof=1)) if thresholds.size > 1 else 0.0)
        if math.isfinite(mean_perm) and mean_perm > 0:
            ratio["observed_over_mean_permuted"] = float(
                observed.threshold / mean_perm)
        else:
            ratio["observed_over_mean_permuted"] = None
            ratio["undefined_reason"] = (
                "mean permuted threshold is not a positive finite number")
    else:
        ratio["observed_over_mean_permuted"] = None
        ratio["undefined_reason"] = "no permutation scans were run"
    ratio["note"] = "descriptive only; no warning or decision depends on this ratio"

    counts = np.array([p["n_regions"] for p in per_perm], dtype=int)
    skips_on = bool(engine.exact_skips)
    manifest: dict[str, Any] = {
        "run_schema": RUN_SCHEMA,
        "software_version": __version__,
        "status": status,
        "engine": {
            "name": ENGINE_NAME,
            "note": "research engine (opt-in). Results are equivalent to the "
                    "v2 code within its seed-to-seed noise, not identical: "
                    "the permutations come from a different random stream.",
            "config": engine.to_dict(),
            "method_settings_are_v2": engine.is_v2_method(),
            "profile_fields_not_used": (
                ["null_replicates", "null_min_lag"]
                if engine.lag_scheme == "fixed_rows" else []),
            "window_mean": "direct sum of the window's pair statistics",
            "lag_null_quantile": "exact top-K buffer, equal to np.quantile",
            "exact_skips": {
                "enabled": skips_on,
                "lag_pairs": "pair statistics no admissible null position "
                             "uses are not computed (every scan)",
                "permuted_short_runs": (
                    "window statistics of edges in eligible runs spanning "
                    "fewer than min_cpgs CpGs are not computed in permuted "
                    "scans (they cannot hold a region)"),
                "permuted_n_candidate_edges_scope": (
                    f"eligible edges in eligible runs of at least "
                    f"{profile.min_cpgs} CpGs" if skips_on
                    else "all eligible edges"),
                "eligible_edges_in_short_runs": int(scanner.short_run_edges),
            },
        },
        "method": {
            "name": "per-CpG permutation region FDR",
            "fdr_formula": FDR_FORMULA,
            "fdr_formula_version": FDR_FORMULA_VERSION,
            "pseudocount": 1,
            "q_rule": "ascending cumulative minimum of FDR_plus over distinct "
                      "observed scores; ties share counts and q-values; no BH",
            "region_score": "sum over region edges of (statistic - scan threshold)",
            "decision": "coordination_qvalue <= target_fdr",
            "decision_family": (
                "every candidate region of this run's observed scan across the "
                "whole analysed genomic scope, for this caller profile; no "
                "chromosome, length or exposure strata"
            ),
            "permutation": "sample values permuted independently within each "
                           "CpG row; each permuted matrix rescanned completely, "
                           "including the scan threshold",
            "automatic_deflation": False,
        },
        "profile": asdict(profile),
        "profile_is_reference_default": profile.is_reference_default(),
        "reference_profile": REFERENCE_PROFILE_NAMES[profile.kind],
        "mode": profile.mode,
        "settings": {
            "target_fdr": float(config.target_fdr),
            "fdr_replicates_requested": int(config.fdr_replicates),
            "random_seed": int(config.random_seed),
            "permutation_seed": int(config.permutation_seed),
            "internal_seed_schedule": (
                "observed scan: random_seed; outer replicate b (1-based): "
                "random_seed + b; lag draws inside a scan use seed + 977; "
                "row permutations: the keyed stream of (permutation_seed, b)"
            ),
            "mask_mode": config.mask_mode,
            "scan_mode": config.scan_mode,
            "storage_dtype": engine.storage,
            "discovery_only": bool(config.discovery_only),
            "axis_mode": config.axis_mode,
        },
        "input": input_summary,
        "missingness": _missingness_contract(profile, config.mask_mode),
        "observed_scan": {
            "scan_threshold": float(observed.threshold),
            "n_candidate_edges": int(observed.n_candidate_edges),
            "n_eligible_edges": int(observed.n_eligible_edges),
            "n_candidate_regions": n_candidates,
            "diagnostics": _plain(observed.diagnostics or {}),
        },
        "permutations": {
            "requested": 0 if not run_permutations else b_total,
            "completed": len(per_perm),
            "not_run_reason": (
                None if run_permutations
                else ("discovery_only requested" if config.discovery_only
                      else "no observed candidate regions")
            ),
            "null_regions_total": int(counts.sum()) if counts.size else 0,
            "null_regions_per_permutation": counts.tolist(),
            "scan_thresholds": thresholds.tolist(),
            "per_permutation_table": "permutations.csv",
        },
        "threshold_ratio": ratio,
        "results": {
            "n_candidates": n_candidates,
            "n_selected": n_selected,
            "candidate_retention_fraction": (
                float(n_selected / n_candidates)
                if n_selected is not None and n_candidates else None
            ),
            "qvalue_min": (
                float(np.min(qvalue)) if qvalue is not None and qvalue.size
                else None
            ),
            "qvalues_available": qvalue is not None,
        },
        "axis": axis_manifest,
        "timing": {
            "prepare_s": t_prepare,
            "observed_scan_s": t_observed,
            "axis_s": t_axis,
            "permutations_s": t_null,
            "per_permutation_s": t_null / len(per_perm) if per_perm else None,
            "total_s": time.perf_counter() - started,
        },
        "peak_rss_mb": _peak_rss_mb(),
    }
    if sample_names is not None:
        names = [str(name) for name in sample_names]
        manifest["inputs"] = {"samples": names,
                              "samples_sha256": samples_sha256(names)}
    if fdr is not None:
        manifest["fdr_curve"] = {
            "n_distinct_scores": int(fdr.thresholds.size),
            "stored": "not stored; recompute from region_score and the "
                      "permutation scores with coordination_fdr()",
        }
    permutations = pd.DataFrame(
        per_perm,
        columns=["replicate", "internal_seed", "scan_threshold",
                 "n_candidate_edges", "n_regions", "null_values"],
    )
    return RegionFdrRun(regions=regions, manifest=manifest,
                        permutations=permutations, null_scores=null_scores)
