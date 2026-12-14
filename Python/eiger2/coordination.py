"""Coordinated-region discovery with a per-CpG permutation region FDR.

This is EIGER's supported discovery method. One run does three things:

1. **Observed scan.** A caller profile turns the CpG-by-sample matrix into an
   adjacent-edge statistic, sets a scan threshold, and segments runs of
   passing, eligible edges into candidate regions. Each candidate's score is
   ``S = sum over its edges of (statistic - scan threshold)``.
2. **Complete permutation scans.** For each of ``B`` outer replicates the
   sample values are permuted independently *within every CpG row*, and the
   permuted matrix is passed through exactly the same scan, including the
   recomputation of the scan threshold. Permuted rows are shared by every
   window that reads them; finished statistics are never shuffled.
3. **Region FDR.** At every distinct observed score ``t``::

       R(t)        = observed regions with score >= t
       N_b(t)      = regions with score >= t in complete permutation scan b
       FDR_plus(t) = min(1, (1 + sum_b N_b(t)) / (B * max(R(t), 1)))

   and a region scoring ``S`` receives ``q(S) = min FDR_plus(t)`` over the
   distinct observed scores ``t <= S`` (an ascending cumulative minimum). Ties
   share counts and q-values. The added count is a safeguard against a zero
   estimate, not the exact permutation p-value theorem, and the q-values are
   never passed through Benjamini-Hochberg.

A region is selected when ``coordination_qvalue <= target_fdr``. All candidate
regions of one run -- the whole analysed genomic scope, for one caller profile
-- form one decision family. There is no stratification by chromosome, length
or exposure.

Two caller profiles are supported. Each has a mode name (v2.3.0), the value
of ``eiger2 call --mode``; the mode is derived from the profile's ``kind`` and
never stored separately (:data:`MODES`, :func:`profile_for_mode`,
:attr:`CallerProfile.mode`):

``newer`` (default; mode ``win``)
    Per-CpG centring, no deflation, window-four pairwise-complete Pearson
    correlation (at least five paired samples), scan threshold = the 0.995
    quantile of a distant-lag null (eight internal lag draws, minimum lag 1,000
    retained CpG rows), regions of at least four CpGs, no failing-edge bridges,
    edges eligible only on one chromosome with ``0 <= next.start - prev.end <=
    300`` bp.
``legacy`` (mode ``adj``; ``--legacy`` is an alias of ``--mode adj``)
    The original covariance statistic (``functions.processing.
    covariance_blocks(pairwise=False)``) on row-mean imputed values (an
    all-missing row is filled with 0.5), a fixed threshold of 0.01, and the same
    eligibility, segmentation and score as ``newer``. This is the legacy
    statistic inside the tested wrapper, not every historical legacy CLI
    behaviour: the old delta/prevalence criteria are not computed.

The scan, permutation and estimator are ports of the frozen validation
implementation (``vfdr/callers.py``, ``permute.py``, ``fdr.py``,
``streamed.py``, ``pipeline2.py``); the internal seed schedule is the
reference's: observed scan seed ``random_seed`` (default 1) and outer replicate
``b`` (numbered from 1) seed ``random_seed + b``. A separate
``permutation_seed`` drives the one generator that permutes rows.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import math
import resource
import sys
import time
import warnings
from collections.abc import Callable
from dataclasses import asdict, dataclass, field, replace
from types import MappingProxyType
from typing import Any

import numpy as np
import pandas as pd

from . import __version__
from .core import (
    Eiger2Config,
    _chromosome_blocks,
    _lag_null_track,
    _null_eligibility,
    _standardise_locations,
    centre_cpgs,
    centre_cpgs_in_place,
    chromosome_lag_feasibility,
    chromosome_sort_permutation,
    edge_statistic,
    eligible_edges,
    null_threshold,
    region_area,
    segment,
)
from .execution import ExecutionConfig
from .fastpath import FastPaths, FastResiduals, legacy_statistic
from .runinfo import MemoryMonitor, execution_block, reproducibility_block

__all__ = [
    "COORDINATE_SYSTEMS",
    "DEFAULT_FDR_REPLICATES",
    "FDR_FORMULA",
    "FDR_FORMULA_VERSION",
    "LEGACY",
    "LazyPermutedRows",
    "MASK_MODES",
    "MODES",
    "NEWER",
    "PROFILES",
    "RUN_SCHEMA",
    "SCAN_MODES",
    "CallerProfile",
    "CandidateThresholdError",
    "CoordinationFdr",
    "PermutationScanError",
    "RegionFdrConfig",
    "RegionFdrRun",
    "ScanGeometry",
    "ScanResult",
    "all_finite",
    "call_coordinated_regions",
    "coordination_fdr",
    "finite_per_row",
    "permute_rows",
    "profile_for_mode",
    "permute_rows_into",
    "samples_sha256",
    "scan",
    "scan_by_chromosome",
]

RUN_SCHEMA = "eiger.region_fdr_run/1"
FDR_FORMULA_VERSION = "fdr_plus_cummin/1"
FDR_FORMULA = (
    "FDR_plus(t) = min(1, (1 + sum_b N_b(t)) / (B * max(R(t), 1))); "
    "q(S) = min FDR_plus(t) over distinct observed scores t <= S"
)
DEFAULT_FDR_REPLICATES = 99
MASK_MODES = ("values_with_mask", "mask_fixed")
SCAN_MODES = ("chromosome", "whole")
STORAGE_DTYPES = ("float64", "float32")
AXIS_MODES = ("descriptive", "off", "experimental_inference")
#: What the input coordinates mean (V3-37). Metadata only: EIGER takes
#: ``start`` verbatim whatever the value, and records it as
#: ``input.coordinate_system`` for downstream tools.
COORDINATE_SYSTEMS = ("1-based", "0-based", "unspecified")
#: Bytes of the boolean temporary when counting finite values block by block
#: (V3-09): ``np.isfinite`` of a whole genome-wide matrix is ~10 GB at n = 374.
FINITE_BLOCK_BYTES = 1 << 26
#: Rows per block for those counts; ``None`` derives it from
#: ``FINITE_BLOCK_BYTES``. Tests and the differential harness set it small.
FINITE_BLOCK_ROWS: int | None = None
#: Bytes of each row chunk of the streamed adj scan (P6): the chunk and its
#: imputed copy stay this size instead of a whole chromosome.
SCAN_BLOCK_BYTES = 1 << 26
#: Rows per chunk of the streamed adj scan; ``None`` derives it from
#: ``SCAN_BLOCK_BYTES``. Tests and the differential harness set it small.
SCAN_BLOCK_ROWS: int | None = None


class CandidateThresholdError(ValueError):
    """The scan threshold cannot be computed for this input and profile."""


class PermutationScanError(RuntimeError):
    """A permutation scan failed; the run has no valid FDR and is aborted."""


# --------------------------------------------------------------------------
# caller profiles
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class CallerProfile:
    """Frozen caller settings. Everything data-dependent is recomputed per scan.

    Field for field the reference ``vfdr.callers.Profile``; the defaults of
    :data:`NEWER` and :data:`LEGACY` are the reference profiles
    ``newer_nodeflate`` and ``legacy_cov010``.
    """

    name: str
    kind: str                      # "legacy" | "newer"
    min_cpgs: int = 4
    max_gap_edges: int = 0
    max_cpg_gap_bp: int | None = 300
    # --- legacy only
    cov_threshold: float = 0.01
    impute_row_means: bool = True
    # --- newer only
    statistic: str = "correlation"
    window: int = 4
    null_quantile: float = 0.995
    null_replicates: int = 8
    null_min_lag: int = 1000
    min_paired_samples: int = 5
    min_paired_fraction: float = 0.0
    deflate_components: int | None = 0   # 0 == deflation disabled

    def validate(self) -> None:
        if self.kind not in {"newer", "legacy"}:
            raise ValueError("profile kind must be 'newer' or 'legacy'")
        if self.min_cpgs < 2:
            raise ValueError("min_cpgs must be at least 2")
        if self.max_gap_edges != 0:
            raise ValueError(
                "max_gap_edges must be 0: failing-edge bridges are not part of "
                "the supported method"
            )
        if self.max_cpg_gap_bp is not None and self.max_cpg_gap_bp < 0:
            raise ValueError("max_cpg_gap_bp must be non-negative")
        if self.deflate_components != 0:
            raise ValueError(
                "deflation is not part of the supported method; "
                "deflate_components must be 0"
            )
        if self.kind == "newer":
            if self.statistic not in {"correlation", "covariance"}:
                raise ValueError("statistic must be 'correlation' or 'covariance'")
            if self.window < 1:
                raise ValueError("window must be at least 1")
            # The bounds of Eiger2Config.__post_init__, which the run builds
            # from these fields later; checked here so that a bad value fails
            # before the matrix is prepared (M7 item A7c).
            if not 0.5 < self.null_quantile < 1.0:
                raise ValueError("null_quantile must lie in (0.5, 1)")
            if self.null_replicates < 1:
                raise ValueError("null_replicates must be at least 1")
            if self.null_min_lag < 1:
                raise ValueError("null_min_lag must be at least 1")
            if self.min_paired_samples < 3:
                raise ValueError("min_paired_samples must be at least 3")
            if not 0.0 <= self.min_paired_fraction <= 1.0:
                raise ValueError("min_paired_fraction must lie in [0, 1]")
        elif not math.isfinite(self.cov_threshold):
            raise ValueError("cov_threshold must be finite")

    @property
    def mode(self) -> str:
        """The mode name of this profile: ``"adj"`` (legacy) or ``"win"`` (newer).

        Derived from :attr:`kind` and read-only: it is not a dataclass field,
        so it is not part of ``asdict`` output, equality or the manifest's
        ``profile`` block.
        """

        try:
            return _KIND_TO_MODE[self.kind]
        except KeyError:
            raise ValueError(
                f"profile kind {self.kind!r} has no mode; kind must be "
                "'newer' or 'legacy'"
            ) from None

    def reference_default(self) -> CallerProfile:
        return NEWER if self.kind == "newer" else LEGACY

    def is_reference_default(self) -> bool:
        return replace(self, name=self.reference_default().name) == (
            self.reference_default()
        )


NEWER = CallerProfile(name="newer", kind="newer")
LEGACY = CallerProfile(name="legacy", kind="legacy", cov_threshold=0.01)
PROFILES = {NEWER.name: NEWER, LEGACY.name: LEGACY}
REFERENCE_PROFILE_NAMES = {"newer": "newer_nodeflate", "legacy": "legacy_cov010"}

#: Mode names of the two profiles (``eiger2 call --mode``), read-only. ``adj``:
#: adjacent-CpG covariance at a fixed threshold on row-mean imputed values
#: (:data:`LEGACY`). ``win``: windowed pairwise-complete statistic with a
#: distant-lag null threshold (:data:`NEWER`, the default). The names are
#: approximate: ``win`` with ``window=1`` is adjacent-pair correlation.
MODES = MappingProxyType({"adj": LEGACY, "win": NEWER})
_KIND_TO_MODE = {"legacy": "adj", "newer": "win"}


def profile_for_mode(mode: str) -> CallerProfile:
    """The frozen default profile of a mode: ``"adj"`` -> :data:`LEGACY`,
    ``"win"`` -> :data:`NEWER`. Raises ``ValueError`` for anything else."""

    if isinstance(mode, str) and mode in MODES:
        return MODES[mode]
    raise ValueError(f"mode must be one of {sorted(MODES)}; got {mode!r}")


def eiger2_config(profile: CallerProfile, seed: int = 1) -> Eiger2Config:
    """The :class:`Eiger2Config` the newer profile's library calls read."""

    return Eiger2Config(
        statistic=profile.statistic,
        window=profile.window,
        deflate_components=profile.deflate_components,
        max_cpg_gap_bp=profile.max_cpg_gap_bp,
        min_paired_samples=profile.min_paired_samples,
        min_paired_fraction=profile.min_paired_fraction,
        null_quantile=profile.null_quantile,
        null_replicates=profile.null_replicates,
        null_min_lag=profile.null_min_lag,
        random_seed=seed,
    )


def _legacy_config(profile: CallerProfile) -> Eiger2Config:
    """Only used for ``eligible_edges`` -- the gap/chromosome geometry."""

    return Eiger2Config(
        statistic="covariance", window=1, deflate_components=0,
        max_cpg_gap_bp=profile.max_cpg_gap_bp,
    )


def _legacy_processing():
    try:
        from functions import processing
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ImportError(
            "--mode adj (alias --legacy; the legacy profile) runs the original "
            "implementation in functions/processing.py, which needs numba and "
            "scikit-learn; install them with: pip install numba scikit-learn "
            "(or install the EIGER wheel with its [legacy] extra)"
        ) from exc
    return processing


# --------------------------------------------------------------------------
# one complete scan
# --------------------------------------------------------------------------


@dataclass
class ScanResult:
    regions: np.ndarray        # (n, 2) inclusive CpG index bounds
    areas: np.ndarray          # region score: summed excess over the threshold
    threshold: float
    n_candidate_edges: int
    n_eligible_edges: int
    statistic: np.ndarray | None = None
    diagnostics: dict[str, Any] | None = None


def _nanmean_quiet(values: np.ndarray, axis: int) -> np.ndarray:
    with np.errstate(invalid="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(values, axis=axis)


def _mean_impute(matrix: np.ndarray) -> np.ndarray:
    """Row-mean imputation; an all-missing row is filled with 0.5."""

    work = np.array(matrix, dtype=float, copy=True)
    # numpy warns "mean of empty slice" for an all-missing row; its NaN mean is
    # replaced by 0.5 on the next line, so the warning carries no information.
    row_means = _nanmean_quiet(np.where(np.isfinite(work), work, np.nan), axis=1)
    row_means = np.where(np.isfinite(row_means), row_means, 0.5)
    gaps = ~np.isfinite(work)
    work[gaps] = np.take(row_means, np.nonzero(gaps)[0])
    return work


def _finish(
    stat: np.ndarray,
    eligible: np.ndarray,
    threshold: float,
    profile: CallerProfile,
    keep_statistic: bool,
    diagnostics: dict,
) -> ScanResult:
    regions = segment(
        stat, eligible, threshold,
        min_cpgs=profile.min_cpgs, max_gap_edges=profile.max_gap_edges,
    )
    areas = region_area(stat, regions, threshold)
    passing = int(np.sum(np.isfinite(stat) & (stat >= threshold) & eligible))
    return ScanResult(
        regions=regions, areas=np.asarray(areas, float), threshold=float(threshold),
        n_candidate_edges=passing, n_eligible_edges=int(eligible.sum()),
        statistic=stat if keep_statistic else None,
        diagnostics=diagnostics,
    )


class ScanGeometry:
    """Per-run invariants of the scans (P8): which edges are eligible, the
    chromosome blocks and each chromosome's lag feasibility.

    They depend on the locations and the geometry settings
    (``max_cpg_gap_bp``, ``window``, ``null_min_lag``) only, never on the
    matrix or the seed, so a run computes them once instead of once per
    scan (the observed scan and every permutation scan). The values are the
    ones :func:`eligible_edges`, :func:`_chromosome_blocks` and
    :func:`chromosome_lag_feasibility` return; the arrays are read-only and
    the dicts must not be modified.
    """

    def __init__(self, locations: pd.DataFrame) -> None:
        self.locations = locations
        self._cache: dict[tuple, Any] = {}

    def blocks(self) -> list[tuple[str, int, int]]:
        key = ("blocks",)
        if key not in self._cache:
            self._cache[key] = _chromosome_blocks(self.locations["chr"].to_numpy())
        return self._cache[key]

    def eligible(self, cfg: Eiger2Config) -> np.ndarray:
        key = ("eligible", cfg.max_cpg_gap_bp)
        if key not in self._cache:
            eligible = eligible_edges(self.locations, cfg)
            eligible.setflags(write=False)
            self._cache[key] = eligible
        return self._cache[key]

    def feasibility(self, cfg: Eiger2Config) -> dict[str, dict]:
        key = ("feasibility", cfg.max_cpg_gap_bp, cfg.window, cfg.null_min_lag)
        if key not in self._cache:
            self._cache[key] = chromosome_lag_feasibility(
                self.locations, cfg, observed_eligible=self.eligible(cfg),
            )
        return self._cache[key]


def scan(
    betas: np.ndarray,
    locations: pd.DataFrame,
    profile: CallerProfile,
    *,
    seed: int = 1,
    keep_statistic: bool = False,
    fast: FastPaths | None = None,
    geometry: ScanGeometry | None = None,
) -> ScanResult:
    """One complete scan of a whole matrix (reference ``vfdr.callers.scan``).

    Identical code path for observed and permuted matrices; the only thing a
    caller may vary between them is ``betas`` (and the internal ``seed``).
    ``fast`` (:class:`~eiger2.fastpath.FastPaths`) selects the compiled
    kernels, which give the same bits; ``None`` runs the numpy code.
    ``geometry`` (:class:`ScanGeometry`) serves the run's cached edge
    eligibility; ``None`` computes it.
    """

    kernels = fast.for_kind(profile.kind) if fast is not None else None
    if profile.kind == "legacy":
        cfg = _legacy_config(profile)
        if kernels is not None:
            _legacy_processing()   # same ImportError without the [legacy] extra
            stat = legacy_statistic(np.asarray(betas, float),
                                    profile.impute_row_means, kernels, fast)
        else:
            work = (
                _mean_impute(betas) if profile.impute_row_means
                else np.asarray(betas, float)
            )
            stat = np.asarray(
                _legacy_processing().covariance_blocks(work, pairwise=False),
                float,
            )
        threshold: float = float(profile.cov_threshold)
        diagnostics: dict[str, Any] = {"threshold_source": "fixed_constant"}
    elif profile.kind == "newer":
        cfg = eiger2_config(profile, seed=seed)
        if kernels is not None:
            residuals = FastResiduals.centre(np.asarray(betas, float), kernels,
                                             fast)
        else:
            residuals = centre_cpgs(np.asarray(betas, float))
        stat = edge_statistic(residuals, cfg)
        try:
            threshold, diag = null_threshold(residuals, cfg, locations)
        except ValueError as exc:
            raise CandidateThresholdError(_infeasible_message(locations, cfg)) from exc
        diagnostics = {
            "threshold_source": "lag_null_quantile",
            "null_values": diag["null_values"],
            "null_coverage": diag["null_coverage"],
            "null_replicates": diag["null_replicates"],
        }
    else:  # pragma: no cover - validated upstream
        raise ValueError(profile.kind)

    eligible = (geometry.eligible(cfg) if geometry is not None
                else eligible_edges(locations, cfg))
    return _finish(stat, eligible, threshold, profile, keep_statistic, diagnostics)


def _draw_lags(blocks, feasibility, cfg) -> list[dict[str, int]]:
    """``null_tracks``' lag draws, in its order, before any chromosome is read."""

    rng = np.random.default_rng(cfg.random_seed + 977)
    return [
        {name: int(rng.integers(cfg.null_min_lag, feasibility[name]["l_max"] + 1))
         for name, _s, _e in blocks}
        for _ in range(cfg.null_replicates)
    ]


def _infeasible_message(locations: pd.DataFrame, cfg: Eiger2Config) -> str:
    feasibility = chromosome_lag_feasibility(locations, cfg)
    longest = max((v["n_cpg"] for v in feasibility.values()), default=0)
    span = max(cfg.window, 2)
    needed = cfg.null_min_lag * (span - 1) + 2
    return (
        "the distant-lag candidate threshold cannot be computed: no chromosome "
        f"offers a usable lag of at least {cfg.null_min_lag:,} CpG rows "
        f"(longest chromosome has {longest:,} retained CpGs; the newer profile "
        f"needs at least {needed:,} on some chromosome, with enough observed "
        "pairs). Supply more CpGs per chromosome, or use --legacy, whose fixed "
        "threshold needs no lag null."
    )


def scan_by_chromosome(
    provider: Callable[[int, int], np.ndarray],
    locations: pd.DataFrame,
    profile: CallerProfile,
    *,
    seed: int = 1,
    keep_statistic: bool = False,
    low_memory: bool = False,
    fast: FastPaths | None = None,
    geometry: ScanGeometry | None = None,
) -> ScanResult:
    """The same scan, one chromosome at a time (reference ``scan_streamed``).

    ``provider(start, stop)`` returns rows ``start:stop`` of the matrix as
    float64. One genome-wide candidate threshold and one genome-wide decision
    family are kept; only the order of work changes, so the whole float64
    residual matrix never exists at once.

    Reproduced from the whole-matrix scan: the lag draws (``null_tracks``'
    ``default_rng(seed + 977)`` sequence, drawn before any chromosome is read),
    the window support (each chromosome's statistic is computed on its rows
    padded by ``max(window, 2)`` rows on each side, then trimmed -- the padding
    crosses chromosome boundaries exactly as the monolithic window does), and
    the null (the library's own lag-track and eligibility functions on the
    unpadded chromosome slice). The inter-chromosome edge itself is set to NaN;
    it is ineligible in both paths, so no region or score depends on it.
    Agreement with :func:`scan` is to floating-point round-off in the
    statistic; thresholds and regions agree exactly on the reference checks.

    ``low_memory=True`` (P6) gives the same numbers bit for bit with fewer
    temporaries: mode win centres each window in place (on a private copy
    unless ``provider.private_rows`` says its arrays are the caller's to
    overwrite), and mode adj streams each chromosome in row chunks with one
    row of overlap (the covariance of adjacent rows is row-local), so it
    never holds a whole chromosome. Rows are requested in increasing order,
    never more than :func:`scan_lookback` rows behind the furthest row
    already requested, so a :class:`LazyPermutedRows` provider can serve it.

    ``fast`` selects the compiled kernels (:mod:`eiger2.fastpath`): the same
    rows are requested in the same order and the same bits come out.
    ``geometry`` (:class:`ScanGeometry`) serves the run's cached eligibility,
    chromosome blocks and lag feasibility; ``None`` computes them.
    """

    n_cpg = len(locations)
    if geometry is None:
        geometry = ScanGeometry(locations)
    all_blocks = geometry.blocks()
    kernels = fast.for_kind(profile.kind) if fast is not None else None

    if profile.kind == "legacy":
        cfg = _legacy_config(profile)
        eligible = geometry.eligible(cfg)
        processing = _legacy_processing()
        stat = np.full(n_cpg - 1, np.nan)
        for _name, start, end in all_blocks:
            if low_memory:
                _legacy_streamed(provider, start, end, stat, processing,
                                 profile.impute_row_means, kernels, fast)
                continue
            work = provider(start, end)
            if kernels is not None:
                piece = legacy_statistic(work, profile.impute_row_means,
                                         kernels, fast)
            else:
                if profile.impute_row_means:
                    work = _mean_impute(work)
                piece = np.asarray(
                    processing.covariance_blocks(work, pairwise=False), float
                )
            stat[start:end - 1] = piece[:end - 1 - start]
            del work, piece
        threshold = float(profile.cov_threshold)
        diagnostics: dict[str, Any] = {
            "threshold_source": "fixed_constant", "streamed": True,
        }
    elif profile.kind == "newer":
        cfg = eiger2_config(profile, seed=seed)
        eligible = geometry.eligible(cfg)
        feasibility = geometry.feasibility(cfg)
        blocks = [(n, s, e) for n, s, e in all_blocks if feasibility[n]["feasible"]]
        lags = _draw_lags(blocks, feasibility, cfg)
        pad = max(cfg.window, 2)

        stat = np.full(n_cpg - 1, np.nan)
        pooled: list[list[np.ndarray]] = [[] for _ in lags]
        offered = 0
        for name, start, end in all_blocks:
            lo, hi = max(start - pad, 0), min(end + pad, n_cpg)
            if low_memory:
                residuals = provider(lo, hi)
                if not getattr(provider, "private_rows", False):
                    residuals = _scan_copy(residuals)
                if kernels is not None:
                    residuals = FastResiduals.centre(
                        np.ascontiguousarray(residuals), kernels, fast,
                        in_place=True,
                    )
                else:
                    centre_cpgs_in_place(residuals)
            elif kernels is not None:
                residuals = FastResiduals.centre(provider(lo, hi), kernels, fast)
            else:
                residuals = centre_cpgs(provider(lo, hi))
            padded_stat = edge_statistic(residuals, cfg)
            stat[start:end - 1] = padded_stat[start - lo:end - 1 - lo]
            del padded_stat
            if feasibility[name]["feasible"]:
                core = residuals[start - lo:end - lo]
                obs_elig_c = eligible[start:max(end - 1, start)]
                for rep, lag_map in enumerate(lags):
                    piece = _lag_null_track(core, lag_map[name], cfg)
                    if not piece.size:
                        continue
                    piece_elig = _null_eligibility(
                        None, lag_map[name], cfg, piece.size,
                        observed_eligible=obs_elig_c,
                    )
                    if not piece_elig.any():
                        continue
                    piece_elig = piece_elig.copy()
                    piece_elig[-1] = False
                    offered += int(piece.size)
                    kept = piece[piece_elig]
                    pooled[rep].append(kept[np.isfinite(kept)])
                    del piece, piece_elig, kept
                del core
            del residuals
        values = [v for rep in pooled for v in rep if v.size]
        if not values:
            raise CandidateThresholdError(_infeasible_message(locations, cfg))
        flat = np.concatenate(values)
        threshold = float(np.quantile(flat, cfg.null_quantile))
        diagnostics = {
            "threshold_source": "lag_null_quantile", "streamed": True,
            "null_values": int(flat.size),
            "null_positions_offered": int(offered),
            "null_coverage": float(flat.size / offered) if offered else 0.0,
            "null_replicates": int(sum(1 for rep in pooled if rep)),
            "n_feasible_chromosomes": len(blocks),
            "n_chromosomes": len(all_blocks),
        }
        del flat, values, pooled
    else:  # pragma: no cover - validated upstream
        raise ValueError(profile.kind)

    return _finish(stat, eligible, threshold, profile, keep_statistic, diagnostics)


def _legacy_streamed(provider, start, end, stat, processing, impute,
                     kernels=None, fast=None) -> None:
    """The adj statistic of rows ``start:end`` in chunks (P6), into ``stat``.

    Edge j is the covariance of rows j and j + 1 after row-local imputation,
    so a chunk of rows ``s:e + 1`` gives edges ``s:e`` exactly. With
    ``kernels`` the fused compiled kernel computes each chunk.
    """

    if end - start < 2:
        return
    width = getattr(provider, "n_columns", None)
    step = SCAN_BLOCK_ROWS or (
        max(1, SCAN_BLOCK_BYTES // max(1, 8 * width)) if width else 65_536
    )
    for s in range(start, end - 1, step):
        e = min(s + step, end - 1)
        work = provider(s, e + 1)
        if kernels is not None:
            piece = legacy_statistic(work, impute, kernels, fast)
        else:
            if impute:
                work = _mean_impute(work)
            piece = np.asarray(processing.covariance_blocks(work, pairwise=False),
                               float)
        stat[s:e] = piece[: e - s]
        del work, piece


class _RowsOf:
    """``provider(a, b)``: rows ``a:b`` of a matrix as float64 (a view if
    possible, as in v2.2.0); ``n_columns`` sizes the streamed adj chunks.

    Who owns the rows is decided once, here, from the source's dtype, and
    stated in ``private_rows`` (2.3.2, M7d S3):

    * a float64 source is the caller's array or memory map. Its rows are
      returned as views, ``private_rows`` is False, and a scan that works in
      place copies them first (:func:`_scan_copy`). They are never written;
    * any other dtype (float32 storage) is converted into a new float64
      array that nothing else references. ``private_rows`` is True, so the
      scan centres it in place without a second copy.
    """

    def __init__(self, source: np.ndarray) -> None:
        self.source = source
        self.n_columns = int(source.shape[1])
        self.private_rows = source.dtype != np.float64

    def __call__(self, a: int, b: int) -> np.ndarray:
        if self.private_rows:
            return np.array(self.source[a:b], dtype=np.float64, order="C", copy=True)
        return np.asarray(self.source[a:b], dtype=np.float64)


def _scan_copy(rows: np.ndarray) -> np.ndarray:
    """A private float64 copy of rows the scan does not own, before it
    centres them in place (the provider's ``private_rows`` is False)."""

    return np.array(rows, dtype=float, copy=True)


def scan_lookback(profile: CallerProfile) -> int:
    """How far behind its furthest request a low-memory scan may ask for rows.

    Mode win pads each chromosome by ``max(window, 2)`` rows on both sides,
    so the next window starts twice that before the furthest row read; the
    streamed adj scan re-reads one row.
    """

    if profile.kind == "newer":
        return 2 * max(profile.window, 2)
    return 1


# --------------------------------------------------------------------------
# the permutation
# --------------------------------------------------------------------------


def permute_rows(
    betas: np.ndarray, rng: np.random.Generator, mask_mode: str = "values_with_mask"
) -> np.ndarray:
    """Independent within-row permutation of the sample axis (reference).

    ``values_with_mask`` (default): the whole row -- values and their
        missingness -- is permuted together. Assumes samples are exchangeable
        within a CpG including their observation pattern.
    ``mask_fixed``: missing positions stay put and only the observed values
        are permuted among the observed positions. Assumes exchangeability
        conditional on the observation mask.
    """

    x = np.asarray(betas, dtype=float)
    if mask_mode == "values_with_mask":
        return rng.permuted(x, axis=1)
    if mask_mode != "mask_fixed":
        raise ValueError(f"mask_mode must be one of {MASK_MODES}")

    observed = np.isfinite(x)
    if observed.all():
        return rng.permuted(x, axis=1)
    return _mask_fixed_rows(x, observed, rng)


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


def _finite_blocks(matrix: np.ndarray):
    """Row blocks of ``matrix`` whose boolean ``isfinite`` stays small."""

    n_rows = matrix.shape[0]
    step = FINITE_BLOCK_ROWS or max(1, FINITE_BLOCK_BYTES // max(1, matrix.shape[1]))
    for start in range(0, n_rows, step):
        yield start, matrix[start:start + step]


def finite_per_row(matrix: np.ndarray) -> np.ndarray:
    """``np.isfinite(matrix).sum(axis=1)``, computed in row blocks.

    The same integers as the one-shot expression, without its full-size
    boolean temporary.
    """

    matrix = np.asarray(matrix)
    # The dtype numpy gives the one-shot sum (the platform integer).
    dtype = np.isfinite(matrix[:0]).sum(axis=1).dtype
    counts = np.empty(matrix.shape[0], dtype=dtype)
    for start, block in _finite_blocks(matrix):
        np.isfinite(block).sum(axis=1, out=counts[start:start + block.shape[0]])
    return counts


def all_finite(matrix: np.ndarray) -> bool:
    """``bool(np.isfinite(matrix).all())``, computed in row blocks."""

    return all(bool(np.isfinite(block).all())
               for _, block in _finite_blocks(np.asarray(matrix)))


def permute_rows_into(
    base: np.ndarray,
    out: np.ndarray,
    rng: np.random.Generator,
    mask_mode: str = "values_with_mask",
    *,
    chunk_rows: int = 200_000,
    all_observed: bool | None = None,
) -> None:
    """:func:`permute_rows` written into a preallocated buffer, in row chunks.

    Draw-for-draw identical to ``permute_rows(base, rng, mask_mode)`` on the
    whole matrix: the generator is consumed row by row in the same order
    either way. For ``mask_fixed`` the fully-observed shortcut is decided once
    for the WHOLE matrix (``all_observed``), as the reference does, so a
    fully-observed chunk inside a matrix with gaps still draws sort keys.
    """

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
            all_observed = all_finite(base)
        shortcut = all_observed
    for start in range(0, n_rows, chunk_rows):
        stop = min(start + chunk_rows, n_rows)
        if shortcut:
            rng.permuted(base[start:stop], axis=1, out=out[start:stop])
        else:
            block = np.asarray(base[start:stop], dtype=float)
            out[start:stop] = _mask_fixed_rows(block, np.isfinite(block), rng)


# --------------------------------------------------------------------------
# the estimator
# --------------------------------------------------------------------------


class LazyPermutedRows:
    """The rows of one permuted matrix, made as a scan reads them (P1).

    v2.2.0 permutes the whole matrix into a second buffer
    (:func:`permute_rows_into`), then scans it. This provider instead permutes
    rows only when ``provider(start, stop)`` asks for them, strictly in
    increasing row order, with exactly the generator calls
    :func:`permute_rows_into` makes: ``rng.permuted`` row by row, or the
    mask-fixed sort keys ``rng.random`` row by row, whose consumption does not
    depend on where chunks are cut. The fully-observed shortcut of mask-fixed
    is decided for the whole matrix (``all_observed``), as v2.2.0 does. Rows a
    scan never asks for are permuted and dropped when it moves past them, and
    :meth:`finish` does the same for any rows after the last request, so the
    generator ends each permutation in v2.2.0's state.

    Only the requested rows and the last ``keep_rows`` rows (a scan's
    look-back, :func:`scan_lookback`) are held. Asking for a row older than
    that is an error. Returned arrays are float64 and private to the caller
    (``private_rows``), so a scan may centre them in place.
    """

    private_rows = True

    def __init__(
        self,
        base: np.ndarray,
        rng: np.random.Generator,
        mask_mode: str = "values_with_mask",
        *,
        all_observed: bool | None = None,
        chunk_rows: int = 200_000,
        keep_rows: int = 0,
    ) -> None:
        if mask_mode not in MASK_MODES:
            raise ValueError(f"mask_mode must be one of {MASK_MODES}")
        if chunk_rows < 1:
            raise ValueError("chunk_rows must be at least 1")
        self.base = base
        self.rng = rng
        self.chunk_rows = int(chunk_rows)
        self.keep_rows = int(keep_rows)
        self.n_rows = int(base.shape[0])
        self.n_columns = int(base.shape[1])
        shortcut = mask_mode == "values_with_mask"
        if not shortcut:
            shortcut = all_finite(base) if all_observed is None else all_observed
        self.shortcut = bool(shortcut)
        self.done = 0
        self.tail = base[:0].copy()
        self.peak_rows = 0

    def _permute(self, start: int, stop: int, out: np.ndarray) -> None:
        """Rows ``start:stop`` permuted into ``out``, in v2.2.0's draw order."""

        for s in range(start, stop, self.chunk_rows):
            e = min(s + self.chunk_rows, stop)
            if self.shortcut:
                self.rng.permuted(self.base[s:e], axis=1,
                                  out=out[s - start:e - start])
            else:
                block = np.asarray(self.base[s:e], dtype=float)
                out[s - start:e - start] = _mask_fixed_rows(
                    block, np.isfinite(block), self.rng)

    def _skip_to(self, row: int) -> None:
        """Permute and drop rows ``done:row``, which no request will need."""

        while self.done < row:
            stop = min(self.done + self.chunk_rows, row)
            scratch = np.empty((stop - self.done, self.base.shape[1]),
                               dtype=self.base.dtype)
            self._permute(self.done, stop, scratch)
            self.done = stop
        self.tail = self.base[:0].copy()

    def __call__(self, start: int, stop: int) -> np.ndarray:
        if not 0 <= start <= stop <= self.n_rows:
            raise ValueError(f"rows {start}:{stop} outside 0:{self.n_rows}")
        if start > self.done:
            self._skip_to(start)
        tail_start = self.done - self.tail.shape[0]
        if start < tail_start:
            raise RuntimeError(
                f"lazy permutation: row {start} was requested after it was "
                f"released (rows from {tail_start} are kept)"
            )
        out = np.empty((stop - start, self.base.shape[1]), dtype=self.base.dtype)
        have = max(0, min(self.done, stop) - start)
        if have:
            out[:have] = self.tail[start - tail_start:start - tail_start + have]
        if stop > self.done:
            self._permute(self.done, stop, out[self.done - start:])
            keep_from = max(stop - self.keep_rows, 0)
            older = self.tail[max(keep_from - tail_start, 0):start - tail_start] \
                if keep_from < start else self.tail[:0]
            self.tail = np.concatenate([older, out[max(keep_from - start, 0):]])
            self.done = stop
        self.peak_rows = max(self.peak_rows, stop - start)
        return out if out.dtype == np.float64 else out.astype(np.float64)

    def finish(self) -> None:
        """Advance the generator through every row not yet permuted."""

        self._skip_to(self.n_rows)


#: Rows the pipe's producer may hold ahead of the scan; ``None`` means the
#: largest chromosome block (so about two chromosomes are in memory: the one
#: being scanned and the next). Tests set it small.
PIPE_AHEAD_ROWS: int | None = None


def _piece_bounds(blocks, n_rows: int, chunk_rows: int) -> list[tuple[int, int]]:
    """Rows ``0:n_rows`` cut at every chromosome start and every
    ``chunk_rows`` within a chromosome: the producer's pieces."""

    cuts: list[tuple[int, int]] = []
    for _name, start, end in blocks:
        for s in range(start, end, chunk_rows):
            cuts.append((s, min(s + chunk_rows, end)))
    if not cuts or cuts[0][0] != 0 or cuts[-1][1] != n_rows or any(
        a[1] != b[0] for a, b in zip(cuts, cuts[1:], strict=False)
    ):
        raise ValueError("chromosome blocks must tile the matrix rows in order")
    return cuts


class PermutationPipe:
    """The in-process pipeline (P-pipe): permutations drawn one step ahead.

    A producer thread draws the permuted rows of permutations ``1..B`` with
    exactly the generator calls :func:`permute_rows_into` makes, row by row
    in v2.2.0's order (``rng.permuted`` on each piece, or the mask-fixed sort
    keys), into a queue of pieces cut at chromosome starts and at
    ``chunk_rows``. The scan of permutation ``b`` runs on the calling thread
    and reads its rows through :meth:`rows` (a :class:`LazyPermutedRows` that
    takes pieces from the queue instead of drawing), while the producer
    already draws the rows that follow, including those of ``b + 1``.

    numpy's ``permuted`` releases the GIL, so drawing and scanning overlap.
    The generator is used by the producer only, and no compiled kernel is
    ever called from the producer (numba's ``workqueue`` threading layer must
    not be entered from two threads at once). The pieces in the queue hold
    at most ``ahead_rows`` rows (default :data:`PIPE_AHEAD_ROWS`, else the
    largest chromosome block), so memory stays at about two chromosomes.

    The generator state at the start of every permutation is recorded in
    :attr:`states` (``bit_generator.state`` dicts, ``B + 1`` entries once
    the producer has finished: the last is the state after permutation B).
    Every piece is tagged with its permutation and first row, and the
    consumer checks both, so a piece can never be read by the wrong scan.
    """

    def __init__(
        self,
        base: np.ndarray,
        rng: np.random.Generator,
        mask_mode: str,
        *,
        blocks,
        n_permutations: int,
        all_observed: bool | None = None,
        chunk_rows: int = 200_000,
        ahead_rows: int | None = None,
    ) -> None:
        import queue
        import threading

        if mask_mode not in MASK_MODES:
            raise ValueError(f"mask_mode must be one of {MASK_MODES}")
        if chunk_rows < 1:
            raise ValueError("chunk_rows must be at least 1")
        self.base = base
        self.mask_mode = mask_mode
        self.n_rows = int(base.shape[0])
        self.n_permutations = int(n_permutations)
        shortcut = mask_mode == "values_with_mask"
        if not shortcut:
            shortcut = all_finite(base) if all_observed is None else all_observed
        self.shortcut = bool(shortcut)
        self.chunk_rows = int(chunk_rows)
        self.pieces = _piece_bounds(blocks, self.n_rows, self.chunk_rows)
        largest = max((e - s for _n, s, e in blocks), default=1)
        if ahead_rows is None:
            ahead_rows = PIPE_AHEAD_ROWS if PIPE_AHEAD_ROWS is not None else largest
        self.ahead_rows = max(1, int(ahead_rows))
        self.states: list[dict] = []
        self._rng = rng
        self._queue: queue.Queue = queue.Queue()
        self._cond = threading.Condition()
        self._queued_rows = 0
        self._stop = False
        self.peak_queued_rows = 0
        self._thread = threading.Thread(target=self._produce,
                                        name="eiger2-permutation-pipe",
                                        daemon=True)
        self._thread.start()

    # producer ----------------------------------------------------------------

    def _draw(self, s: int, e: int) -> np.ndarray:
        piece = np.empty((e - s, self.base.shape[1]), dtype=self.base.dtype)
        if self.shortcut:
            self._rng.permuted(self.base[s:e], axis=1, out=piece)
        else:
            block = np.asarray(self.base[s:e], dtype=float)
            piece[...] = _mask_fixed_rows(block, np.isfinite(block), self._rng)
        return piece

    def _produce(self) -> None:
        try:
            for b in range(1, self.n_permutations + 1):
                self.states.append(self._rng.bit_generator.state)
                for s, e in self.pieces:
                    with self._cond:
                        while (not self._stop and self._queued_rows
                               and self._queued_rows + (e - s) > self.ahead_rows):
                            self._cond.wait()
                        if self._stop:
                            return
                    piece = self._draw(s, e)
                    with self._cond:
                        self._queued_rows += e - s
                        self.peak_queued_rows = max(self.peak_queued_rows,
                                                    self._queued_rows)
                    self._queue.put((b, s, e, piece))
            self.states.append(self._rng.bit_generator.state)
        except BaseException as exc:  # noqa: BLE001 - handed to the consumer
            self._queue.put(("error", exc))

    # consumer ----------------------------------------------------------------

    def take(self, b: int, start: int) -> np.ndarray:
        """The next piece, which must be permutation ``b``'s piece starting
        at row ``start``."""

        import queue

        while True:
            try:
                item = self._queue.get(timeout=1.0)
                break
            except queue.Empty:
                if not self._thread.is_alive() and self._queue.empty():
                    raise RuntimeError("permutation pipe: the producer stopped "
                                       "without a piece or an error") from None
        if item[0] == "error":
            raise RuntimeError(f"permutation pipe: drawing failed "
                               f"({type(item[1]).__name__}: {item[1]})") from item[1]
        pb, s, e, piece = item
        with self._cond:
            self._queued_rows -= e - s
            self._cond.notify_all()
        if pb != b or s != start:
            raise RuntimeError(f"permutation pipe: expected permutation {b} row "
                               f"{start}, got permutation {pb} row {s}")
        return piece

    def rows(self, b: int, keep_rows: int = 0) -> PipedPermutedRows:
        """Permutation ``b``'s provider for a scan (call ``finish()`` after)."""

        return PipedPermutedRows(self, b, keep_rows=keep_rows)

    def wait(self) -> list[dict]:
        """Wait for the producer to end; the recorded states."""

        self._thread.join()
        return self.states

    def close(self) -> None:
        """Stop the producer and release what it holds (safe to repeat)."""

        import queue

        with self._cond:
            self._stop = True
            self._cond.notify_all()
        while self._thread.is_alive():
            with contextlib.suppress(queue.Empty):
                self._queue.get(timeout=0.05)
            with self._cond:
                self._queued_rows = 0
                self._cond.notify_all()
        while True:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break

    def __enter__(self) -> PermutationPipe:
        return self

    def __exit__(self, *_exc) -> None:
        self.close()


class PipedPermutedRows(LazyPermutedRows):
    """Permutation ``b`` of a :class:`PermutationPipe`, served to a scan.

    The same provider as :class:`LazyPermutedRows` (rows in increasing order,
    look-back, private float64 copies, :meth:`finish`), except that the rows
    are copied from the pipe's pieces instead of being drawn here.
    """

    def __init__(self, pipe: PermutationPipe, b: int, *,
                 keep_rows: int = 0) -> None:
        super().__init__(pipe.base, None, pipe.mask_mode,
                         all_observed=pipe.shortcut, chunk_rows=pipe.chunk_rows,
                         keep_rows=keep_rows)
        self.pipe = pipe
        self.b = int(b)
        self._piece: np.ndarray | None = None
        self._piece_start = 0

    def _permute(self, start: int, stop: int, out: np.ndarray) -> None:
        row = start
        while row < stop:
            if self._piece is None:
                self._piece = self.pipe.take(self.b, row)
                self._piece_start = row
            offset = row - self._piece_start
            n = min(stop - row, self._piece.shape[0] - offset)
            out[row - start:row - start + n] = self._piece[offset:offset + n]
            row += n
            if offset + n == self._piece.shape[0]:
                self._piece = None

    def finish(self) -> None:
        super().finish()
        if self._piece is not None:  # pragma: no cover - pieces tile the rows
            raise RuntimeError(f"permutation pipe: permutation {self.b} ended "
                               "inside a piece")


@dataclass
class CoordinationFdr:
    thresholds: np.ndarray        # unique observed scores, ascending
    r_at: np.ndarray              # R(t)
    null_sum_at: np.ndarray       # sum_b N_b(t)
    fdr_plus_at: np.ndarray
    qvalue: np.ndarray            # per observed region, FDR_plus cumulative minimum
    n_permutations: int = 0
    null_counts_per_perm: np.ndarray = field(
        default_factory=lambda: np.empty(0, int)
    )


def coordination_fdr(
    observed_scores: np.ndarray,
    null_scores_per_perm: list[np.ndarray],
    *,
    n_permutations: int | None = None,
) -> CoordinationFdr:
    """``FDR_plus`` and its q-values (reference ``vfdr.fdr.region_fdr``).

    Only observed scores need be examined: between two consecutive observed
    scores ``R(t)`` is constant while ``sum_b N_b(t)`` is non-increasing, so
    the minimum over that gap is attained at its upper end, itself an observed
    score. Equal scores share both the discovery count and the q-value.
    """

    observed = np.asarray(observed_scores, dtype=float)
    b = int(n_permutations if n_permutations is not None else len(null_scores_per_perm))
    if b <= 0:
        raise ValueError("at least one complete permutation scan is required")
    if len(null_scores_per_perm) != b:
        raise ValueError(
            f"{len(null_scores_per_perm)} permutation score sets were supplied for "
            f"B = {b}; every permutation scan must be complete"
        )
    if observed.size and not np.all(np.isfinite(observed)):
        raise ValueError("observed region scores must be finite")

    pooled = (
        np.concatenate([np.asarray(a, float) for a in null_scores_per_perm])
        if null_scores_per_perm else np.empty(0, float)
    )
    counts_per_perm = np.array([len(a) for a in null_scores_per_perm], dtype=int)

    if observed.size == 0:
        empty = np.empty(0, float)
        return CoordinationFdr(empty, empty.astype(int), empty, empty, empty,
                               b, counts_per_perm)

    thresholds = np.unique(observed)                       # ascending
    sorted_obs = np.sort(observed)
    sorted_null = np.sort(pooled)
    r_at = observed.size - np.searchsorted(sorted_obs, thresholds, side="left")
    null_sum_at = sorted_null.size - np.searchsorted(
        sorted_null, thresholds, side="left"
    )
    denom = b * np.maximum(r_at, 1)
    fdr_plus_at = np.minimum(1.0, (1.0 + null_sum_at) / denom)
    # q at threshold u_k = min over u_1..u_k: every threshold that includes a
    # region scoring u_k. Higher score, lower or equal q.
    q_plus_at = np.minimum.accumulate(fdr_plus_at)
    index = np.searchsorted(thresholds, observed, side="left")
    return CoordinationFdr(
        thresholds=thresholds, r_at=r_at, null_sum_at=null_sum_at,
        fdr_plus_at=fdr_plus_at, qvalue=q_plus_at[index],
        n_permutations=b, null_counts_per_perm=counts_per_perm,
    )


# --------------------------------------------------------------------------
# one run
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class RegionFdrConfig:
    """Resolved settings of one coordination-FDR run.

    ``fdr_replicates`` is the number ``B`` of complete outer permutation scans
    (default 99). ``profile.null_replicates`` is a different thing: the eight
    internal distant-lag draws that set each scan's candidate threshold.
    """

    profile: CallerProfile = NEWER
    target_fdr: float = 0.05
    fdr_replicates: int = DEFAULT_FDR_REPLICATES
    random_seed: int = 1
    permutation_seed: int = 1
    mask_mode: str = "values_with_mask"
    scan_mode: str = "chromosome"
    storage_dtype: str = "float64"
    permutation_chunk_rows: int = 200_000
    min_sample_fraction: float = 0.0
    discovery_only: bool = False
    axis_mode: str = "descriptive"
    axis_target_fdr: float = 0.05

    def validate(self) -> None:
        self.profile.validate()
        if not 0.0 < self.target_fdr < 1.0:
            raise ValueError("target_fdr must lie in (0, 1)")
        if isinstance(self.fdr_replicates, bool) or not isinstance(
            self.fdr_replicates, (int, np.integer)
        ):
            raise ValueError("fdr_replicates must be an integer")
        if not self.discovery_only and self.fdr_replicates < 1:
            raise ValueError(
                "fdr_replicates must be at least 1 (default 99); use discovery "
                "only mode for candidates without q-values"
            )
        if self.mask_mode not in MASK_MODES:
            raise ValueError(f"mask_mode must be one of {MASK_MODES}")
        if self.scan_mode not in SCAN_MODES:
            raise ValueError(f"scan_mode must be one of {SCAN_MODES}")
        if self.storage_dtype not in STORAGE_DTYPES:
            raise ValueError(f"storage_dtype must be one of {STORAGE_DTYPES}")
        if self.permutation_chunk_rows < 1:
            raise ValueError("permutation_chunk_rows must be at least 1")
        if not 0.0 <= self.min_sample_fraction <= 1.0:
            raise ValueError("min_sample_fraction must lie in [0, 1]")
        if self.axis_mode not in AXIS_MODES:
            raise ValueError(f"axis_mode must be one of {AXIS_MODES}")
        if not 0.0 < self.axis_target_fdr < 1.0:
            raise ValueError("axis_target_fdr must lie in (0, 1)")

    def to_dict(self) -> dict:
        out = asdict(self)
        out["profile"] = asdict(self.profile)
        return out


@dataclass
class RegionFdrRun:
    regions: pd.DataFrame          # every candidate, primary + axis columns
    manifest: dict
    permutations: pd.DataFrame     # one row per completed outer replicate
    null_scores: list[np.ndarray]  # region scores of every permutation scan

    @property
    def discoveries(self) -> pd.DataFrame:
        selected = self.regions["coordination_selected"].astype("boolean")
        return self.regions[selected.fillna(False).to_numpy(dtype=bool)].reset_index(
            drop=True
        )


PRIMARY_COLUMNS = [
    "region_id", "chr", "start", "end", "n_cpg",
    "cpg_index_start", "cpg_index_end", "caller",
    "region_score", "statistic_mean", "scan_threshold",
    "coordination_qvalue", "coordination_selected",
]


def _peak_rss_mb() -> float:
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return float(value / 2**20 if sys.platform == "darwin" else value / 1024)


def samples_sha256(sample_names) -> str:
    """SHA-256 of the sample names in column order (``inputs.samples_sha256``).

    The digest of the UTF-8 text with every name followed by a newline, so it
    equals ``sha256sum`` of a one-name-per-line file without a header.
    """

    text = "".join(f"{name}\n" for name in sample_names)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _plain(value):
    """Convert numpy scalars/arrays inside diagnostics to JSON-ready values."""

    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, np.ndarray):
        return [_plain(v) for v in value.tolist()]
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    return value


def _prepare(betas, locations, config: RegionFdrConfig):
    matrix = np.asarray(betas)
    if matrix.ndim != 2:
        raise ValueError("betas must be a two-dimensional CpG-by-sample matrix")
    if not np.issubdtype(matrix.dtype, np.number):
        raise ValueError("betas must be numeric")
    n_cpg, n_samples = matrix.shape
    frame = _standardise_locations(locations, n_cpg)
    permutation, chromosome_order = chromosome_sort_permutation(frame)
    frame = frame.iloc[permutation].reset_index(drop=True)
    # Row counts and the range check without a full-size copy of the values.
    observed_input = finite_per_row(matrix)
    if observed_input.any():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            low, high = float(np.nanmin(matrix)), float(np.nanmax(matrix))
        if low < -1e-9 or high > 1 + 1e-9:
            raise ValueError(
                "betas must be methylation proportions in [0, 1]; values range "
                f"from {low:.3f} to {high:.3f} (divide percentages by 100)"
            )
    observed_per_row = observed_input[permutation]
    keep = np.ones(n_cpg, dtype=bool)
    if config.min_sample_fraction > 0:
        keep = observed_per_row >= math.ceil(config.min_sample_fraction * n_samples)
    dtype = np.dtype(config.storage_dtype)
    if keep.all() and np.array_equal(permutation, np.arange(n_cpg)):
        # Already in canonical order with nothing filtered: use the caller's
        # matrix as is (no copy when it is already C-contiguous in `dtype`).
        # Nothing in the pipeline writes to it.
        base = np.ascontiguousarray(matrix, dtype=dtype)
    else:
        base = np.ascontiguousarray(matrix[permutation[keep]], dtype=dtype)
    frame = frame.loc[keep].reset_index(drop=True)
    source_index = np.flatnonzero(keep)
    input_summary = {
        "n_cpg_input": int(n_cpg),
        "n_cpg_analysed": int(base.shape[0]),
        "n_samples": int(n_samples),
        "n_cpg_dropped_min_sample_fraction": int((~keep).sum()),
        "min_sample_fraction": float(config.min_sample_fraction),
        "n_cpg_all_missing_analysed": int(np.sum(observed_per_row[keep] == 0)),
        "missing_fraction_analysed": (
            float(1.0 - observed_per_row[keep].sum() / base.size) if base.size else 0.0
        ),
        "chromosome_order": [str(c) for c in chromosome_order],
        "n_chromosomes_analysed": int(frame["chr"].nunique()),
        "input_order_changed_by_sort": bool(
            not np.array_equal(permutation, np.arange(n_cpg))
        ),
        "storage_dtype": config.storage_dtype,
    }
    return base, frame, source_index, input_summary


def _missingness_contract(profile: CallerProfile, mask_mode: str) -> dict:
    if profile.kind == "newer":
        statistic = (
            "pairwise-complete per edge; an edge needs at least "
            f"{profile.min_paired_samples} co-observed samples, else it is NaN "
            "and breaks a region"
        )
    elif profile.impute_row_means:
        statistic = (
            "row-mean imputation before the complete-case covariance; an "
            "all-missing row is filled with 0.5"
        )
    else:
        statistic = "complete-case covariance without imputation (non-default)"
    permutation = {
        "values_with_mask": (
            "values and their missingness are permuted together within each "
            "CpG row; assumes samples are exchangeable including observation "
            "pattern"
        ),
        "mask_fixed": (
            "missing positions stay fixed and only observed values are "
            "permuted among observed positions; assumes exchangeability "
            "conditional on the observation mask (alternative, not the default)"
        ),
    }[mask_mode]
    return {"statistic": statistic, "permutation": permutation,
            "mask_mode": mask_mode}


def _region_table(
    obs: ScanResult,
    frame: pd.DataFrame,
    source_index: np.ndarray,
    profile: CallerProfile,
    qvalue: np.ndarray | None,
    target_fdr: float,
    statistic: np.ndarray | None,
) -> pd.DataFrame:
    regions = np.asarray(obs.regions, dtype=int).reshape(-1, 2)
    n = len(regions)
    first, last = regions[:, 0], regions[:, 1]
    chrom = frame["chr"].to_numpy()
    starts = frame["start"].to_numpy(dtype=np.int64)
    ends = frame["end"].to_numpy(dtype=np.int64)
    prefix = "EIGER1" if profile.kind == "legacy" else "EIGER2"
    stat_mean = np.full(n, np.nan)
    if statistic is not None:
        for i, (a, b) in enumerate(regions):
            block = statistic[a:b]
            block = block[np.isfinite(block)]
            stat_mean[i] = float(block.mean()) if block.size else np.nan
    table = pd.DataFrame({
        "region_id": [
            f"{prefix}_{chrom[a]}_{int(starts[a])}_{int(ends[b])}"
            for a, b in regions
        ],
        "chr": chrom[first].astype(str) if n else np.empty(0, dtype=object),
        "start": starts[first] if n else np.empty(0, dtype=np.int64),
        "end": ends[last] if n else np.empty(0, dtype=np.int64),
        "n_cpg": (last - first + 1).astype(np.int64),
        "cpg_index_start": source_index[first] if n else np.empty(0, dtype=np.int64),
        "cpg_index_end": source_index[last] if n else np.empty(0, dtype=np.int64),
        "caller": profile.name,
        "region_score": obs.areas,
        "statistic_mean": stat_mean,
        "scan_threshold": float(obs.threshold),
    })
    if qvalue is None:
        table["coordination_qvalue"] = np.full(n, np.nan)
        table["coordination_selected"] = pd.array([pd.NA] * n, dtype="boolean")
    else:
        table["coordination_qvalue"] = qvalue
        table["coordination_selected"] = pd.array(qvalue <= target_fdr, dtype="boolean")
    return table


@dataclass
class PermutationJob:
    """Everything one permutation scan needs, the same in every runner.

    The in-process runner (:func:`_run_in_process`, serial or with the
    :class:`PermutationPipe`) and each worker process
    (:mod:`eiger2.parallel`) call :meth:`scan_permutation`, so the code that
    turns a generator state into a permutation scan is one function.
    """

    base: np.ndarray
    frame: pd.DataFrame
    profile: CallerProfile
    config: RegionFdrConfig
    fast: FastPaths | None
    geometry: ScanGeometry
    low_memory: bool
    lazy: bool
    all_observed: bool | None = None

    @property
    def n_permutations(self) -> int:
        return int(self.config.fdr_replicates)

    def run_scan(self, source: np.ndarray, seed: int, keep_statistic: bool = False):
        """One scan of a whole matrix ``source`` (the observed matrix, or a
        permuted genome buffer), as v2.2.0's ``run_scan``."""

        if self.config.scan_mode == "chromosome":
            return scan_by_chromosome(
                _RowsOf(source), self.frame, self.profile, seed=seed,
                keep_statistic=keep_statistic, low_memory=self.low_memory,
                fast=self.fast, geometry=self.geometry,
            )
        return scan(np.asarray(source, dtype=float), self.frame, self.profile,
                    seed=seed, keep_statistic=keep_statistic, fast=self.fast,
                    geometry=self.geometry)

    def new_pipe(self, rng: np.random.Generator,
                 n_permutations: int) -> PermutationPipe:
        return PermutationPipe(
            self.base, rng, self.config.mask_mode, blocks=self.geometry.blocks(),
            n_permutations=n_permutations, all_observed=self.all_observed,
            chunk_rows=self.config.permutation_chunk_rows,
        )

    def scan_permutation(self, b: int, *, rng: np.random.Generator | None = None,
                         rows: PipedPermutedRows | None = None,
                         buffer: np.ndarray | None = None):
        """Permutation ``b``'s scan; returns ``(areas, permutations.csv row)``.

        The rows come from ``rows`` (a pipe's provider) or are drawn from
        ``rng`` (lazily, or into ``buffer`` on the v2.2.0 path), leaving the
        generator where v2.2.0 leaves it after permutation ``b``.
        """

        internal_seed = self.config.random_seed + b
        if rows is not None or self.lazy:
            if rows is None:
                rows = LazyPermutedRows(
                    self.base, rng, self.config.mask_mode,
                    all_observed=self.all_observed,
                    chunk_rows=self.config.permutation_chunk_rows,
                    keep_rows=scan_lookback(self.profile),
                )
            result = scan_by_chromosome(rows, self.frame, self.profile,
                                        seed=internal_seed, low_memory=True,
                                        fast=self.fast, geometry=self.geometry)
            rows.finish()
        else:
            if buffer is None:
                buffer = np.empty_like(self.base)
            permute_rows_into(
                self.base, buffer, rng, self.config.mask_mode,
                chunk_rows=self.config.permutation_chunk_rows,
                all_observed=self.all_observed,
            )
            result = self.run_scan(buffer, internal_seed)
        row = {
            "replicate": b,
            "internal_seed": internal_seed,
            "scan_threshold": float(result.threshold),
            "n_candidate_edges": int(result.n_candidate_edges),
            "n_regions": int(len(result.regions)),
            "null_values": (result.diagnostics or {}).get("null_values"),
        }
        return np.asarray(result.areas, float), row


def permutation_failed(b: int, b_total: int,
                       exc: BaseException) -> PermutationScanError:
    """The error of a failed permutation scan (one text for every runner)."""

    return PermutationScanError(
        f"permutation scan {b} of {b_total} failed "
        f"({type(exc).__name__}: {exc}); no FDR is reported for an "
        "incomplete set of permutation scans"
    )


class _Progress:
    """v2.2.0's progress lines: the first and last scan and every 30 s."""

    def __init__(self, say, b_total: int) -> None:
        self.say = say
        self.b_total = b_total
        self.t0 = time.perf_counter()
        self.last = 0.0

    def done(self, b: int, n_regions: int) -> None:
        elapsed = time.perf_counter() - self.t0
        if b == 1 or b == self.b_total or elapsed - self.last >= 30.0:
            self.last = elapsed
            eta = elapsed / b * (self.b_total - b)
            self.say(f"permutation {b}/{self.b_total}: {n_regions:,} regions, "
                     f"elapsed {elapsed:.0f}s, remaining ~{eta:.0f}s, peak RSS "
                     f"{_peak_rss_mb():,.0f} MB")


def _run_in_process(job: PermutationJob, *, pipeline: bool, say, resolved: dict):
    """Permutations ``1..B`` in this process, in order.

    With ``pipeline`` (lazy path only) a :class:`PermutationPipe` draws the
    rows on its own thread while this thread scans. Returns the outcomes in
    ``b`` order and the generator state at each permutation start plus the
    final one.
    """

    b_total = job.n_permutations
    rng = np.random.default_rng(job.config.permutation_seed)
    progress = _Progress(say, b_total)
    outcomes: list[tuple[np.ndarray, dict]] = []
    states: list[dict] = []
    pipe = job.new_pipe(rng, b_total) if pipeline else None
    buffer = None if (job.lazy or pipeline) else np.empty_like(job.base)
    try:
        for b in range(1, b_total + 1):
            try:
                if pipe is not None:
                    rows = pipe.rows(b, keep_rows=scan_lookback(job.profile))
                    outcome = job.scan_permutation(b, rows=rows)
                else:
                    states.append(rng.bit_generator.state)
                    outcome = job.scan_permutation(b, rng=rng, buffer=buffer)
            except Exception as exc:
                raise permutation_failed(b, b_total, exc) from exc
            outcomes.append(outcome)
            progress.done(b, outcome[1]["n_regions"])
        if pipe is not None:
            states = list(pipe.wait())
            resolved["pipeline"] = {"ahead_rows": pipe.ahead_rows,
                                    "peak_queued_rows": pipe.peak_queued_rows,
                                    "pieces_per_permutation": len(pipe.pieces)}
        else:
            states.append(rng.bit_generator.state)
    finally:
        if pipe is not None:
            pipe.close()
    return outcomes, states


def _states_record(states: list[dict]) -> dict:
    """The manifest record of the generator states (outside identity): their
    count and one SHA-256 over all of them, so that runs with different
    runners can be compared state by state without storing the states."""

    text = json.dumps(_plain(states), sort_keys=True, separators=(",", ":"))
    return {"bit_generator": states[0]["bit_generator"] if states else None,
            "states_recorded": len(states),
            "states_sha256": hashlib.sha256(text.encode()).hexdigest(),
            "note": "bit_generator.state at the start of each permutation "
                    "1..B, then after B"}


def call_coordinated_regions(
    betas,
    locations,
    *,
    sample_names: list[str] | None = None,
    config: RegionFdrConfig | None = None,
    progress: Callable[[str], None] | None = None,
    execution: ExecutionConfig | None = None,
    coordinate_system: str = "unspecified",
    engine=None,
) -> RegionFdrRun:
    """Run the supported method end to end on one matrix.

    ``betas`` is CpG-by-sample, proportions in ``[0, 1]`` with NaN for missing;
    ``locations`` has ``chr``, ``start`` and optionally ``end`` per row. Rows
    are grouped by chromosome in canonical order and sorted by position before
    anything else; ``cpg_index_start``/``cpg_index_end`` index that sorted
    input (before any ``min_sample_fraction`` filtering).

    Returns every candidate region (``regions``), the run manifest, the
    per-permutation summary and the permutation region scores. Raises
    :class:`CandidateThresholdError` when the newer profile's lag threshold
    cannot be computed, and :class:`PermutationScanError` when any permutation
    scan fails -- a failed scan is never counted as a scan with no regions.

    ``execution`` (:class:`~eiger2.execution.ExecutionConfig`, default serial)
    says how the run executes; it never changes a result and is recorded in
    the manifest's ``execution`` block, not in ``resolved_configuration``.
    The manifest's ``execution``, ``memory`` and ``reproducibility`` blocks
    (:mod:`eiger2.runinfo`) describe the run's environment, outside identity.

    ``coordinate_system`` (one of :data:`COORDINATE_SYSTEMS`, default
    ``"unspecified"``) declares what ``locations`` means. It is metadata only,
    recorded as ``input.coordinate_system``; no computation reads it.

    ``engine`` (an :class:`eiger2.v3.EngineConfig`, default ``None``) selects
    the v3 research engine for mode ``win``. Left unset, nothing of the v3
    engine is imported and the run is the v2 code, unchanged. The legacy
    profile is refused by the engine: ``--legacy`` never reaches it.
    """

    if engine is not None:
        # Lazy: a run without ``engine`` never imports eiger2.v3.
        from .v3.engine import run as _v3_run

        return _v3_run(
            betas, locations, engine=engine, sample_names=sample_names,
            config=config, progress=progress, execution=execution,
            coordinate_system=coordinate_system,
        )
    if coordinate_system not in COORDINATE_SYSTEMS:
        raise ValueError(f"coordinate_system must be one of {COORDINATE_SYSTEMS}; "
                         f"got {coordinate_system!r}")
    execution = execution or ExecutionConfig()
    execution.validate()
    from .parallel import children_cpu_seconds, resolve_threads

    cpu_started = time.process_time()
    children_started = children_cpu_seconds()
    paths: dict[str, Any] = {}
    resolved: dict[str, Any] = {}
    threads = resolve_threads(execution, resolved)
    fast = FastPaths(execution.fast_paths, threads=threads)
    with MemoryMonitor() as memory:
        run = _call_coordinated_regions(
            betas, locations, sample_names=sample_names, config=config,
            progress=progress, coordinate_system=coordinate_system,
            low_memory=bool(execution.low_memory), paths=paths, fast=fast,
            execution=execution, resolved=resolved,
        )
    # v2.3.0 blocks, outside identity (compare_runs): how the run executed.
    run.manifest["execution"] = execution_block(
        execution, cpu_seconds=time.process_time() - cpu_started
    )
    run.manifest["execution"]["cpu_seconds_children"] = (
        children_cpu_seconds() - children_started)
    run.manifest["execution"]["resolved"] = resolved
    run.manifest["memory"] = {**memory.report(), "paths": paths}
    run.manifest["reproducibility"] = reproducibility_block(fast.report())
    return run


def _call_coordinated_regions(
    betas,
    locations,
    *,
    sample_names: list[str] | None,
    config: RegionFdrConfig | None,
    progress: Callable[[str], None] | None,
    coordinate_system: str,
    low_memory: bool = False,
    paths: dict | None = None,
    fast: FastPaths | None = None,
    execution: ExecutionConfig | None = None,
    resolved: dict | None = None,
) -> RegionFdrRun:
    """The body of :func:`call_coordinated_regions` (the v2.2.0 code path).

    ``low_memory`` selects the 2.3.0 memory paths (P1, P2, P6), which give
    the same results; ``paths`` receives which ones ran, for ``memory.paths``.
    ``execution`` says how the permutation scans run (in process, with the
    pipeline, or in worker processes; 2.3.1 P-pipe and P5), and ``resolved``
    receives the thread and worker counts and the recorded generator states.
    """

    paths = {} if paths is None else paths
    resolved = {} if resolved is None else resolved
    execution = execution or ExecutionConfig(threads=1, workers=1)

    config = config or RegionFdrConfig()
    config.validate()
    profile = config.profile
    say = progress or (lambda _message: None)
    started = time.perf_counter()

    base, frame, source_index, input_summary = _prepare(betas, locations, config)
    # v2.3.0, additive (V3-37): metadata only, never read by the method.
    input_summary["coordinate_system"] = coordinate_system
    n_cpg, n_samples = base.shape
    if sample_names is not None and len(sample_names) != n_samples:
        raise ValueError("sample_names must match the matrix columns")
    minimum_samples = profile.min_paired_samples if profile.kind == "newer" else 2
    if n_samples < minimum_samples:
        raise ValueError(
            f"at least {minimum_samples} samples are required; got {n_samples}"
        )
    if n_cpg < 2:
        raise ValueError("at least two CpGs are required after filtering")

    # P8: eligibility, chromosome blocks and lag feasibility, once per run.
    geometry = ScanGeometry(frame)
    lazy = low_memory and config.scan_mode == "chromosome"
    job = PermutationJob(base=base, frame=frame, profile=profile, config=config,
                         fast=fast, geometry=geometry, low_memory=low_memory,
                         lazy=lazy)
    run_scan = job.run_scan

    say(f"observed scan: {n_cpg:,} CpGs x {n_samples} samples, profile "
        f"{profile.name}")
    t0 = time.perf_counter()
    observed = run_scan(base, config.random_seed, keep_statistic=True)
    t_observed = time.perf_counter() - t0
    n_candidates = int(len(observed.regions))
    say(f"observed scan: {n_candidates:,} candidate regions, scan threshold "
        f"{observed.threshold:.6g} ({t_observed:.1f}s)")

    # Secondary axis annotations: estimated on the pre-FDR candidate family of
    # this observed scan, before and independently of any permutation. They
    # read the analysed matrix and nothing downstream reads them back.
    from .axis import annotate_axes, empty_axis_columns

    t_axis = 0.0
    if config.axis_mode != "off" and n_candidates:
        say(f"axis annotations ({config.axis_mode}) on {n_candidates:,} "
            "candidate regions")
        t1 = time.perf_counter()
        axis_report: dict = {}
        axis_columns, axis_manifest = annotate_axes(
            base, observed.regions, mode=config.axis_mode,
            random_seed=config.random_seed, target_fdr=config.axis_target_fdr,
            low_memory=low_memory, report=axis_report,
        )
        paths["axis_loadings"] = axis_report
        if axis_report.get("self_test") in ("failed", "inconclusive"):
            say(f"axis loadings: {axis_report['reason']}")
        t_axis = time.perf_counter() - t1
    else:
        axis_columns, axis_manifest = empty_axis_columns(
            n_candidates, mode=config.axis_mode
        )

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
        "low_memory": bool(low_memory),
        "permutation": ("lazy_per_chromosome" if lazy else "genome_buffer")
        if run_permutations else "not_run",
        "scan": ("adj_streamed" if profile.kind == "legacy"
                 else "win_centred_in_place")
        if low_memory and config.scan_mode == "chromosome" else "v2.2.0",
    })
    if run_permutations:
        from .parallel import run_in_workers, workers_for_run

        job.all_observed = (
            all_finite(base) if config.mask_mode == "mask_fixed" else None
        )
        b_total = int(config.fdr_replicates)
        workers = workers_for_run(execution, job, fast.effective_threads(), resolved)
        t1 = time.perf_counter()
        if workers > 1:
            resolved["permutation_runner"] = "workers"
            outcomes, states = run_in_workers(job, workers=workers,
                                              execution=execution, say=say,
                                              resolved=resolved)
        else:
            pipeline = bool(execution.pipeline) and lazy
            resolved["permutation_runner"] = "pipeline" if pipeline else "serial"
            outcomes, states = _run_in_process(job, pipeline=pipeline, say=say,
                                               resolved=resolved)
        t_null = time.perf_counter() - t1
        if len(outcomes) != b_total:  # pragma: no cover - runners raise first
            raise PermutationScanError("permutation scans are incomplete")
        for areas, row in outcomes:
            null_scores.append(areas)
            per_perm.append(row)
        resolved["permutation_rng"] = _states_record(states)

    fdr = None
    qvalue = None
    if run_permutations:
        fdr = coordination_fdr(observed.areas, null_scores,
                               n_permutations=int(config.fdr_replicates))
        qvalue = fdr.qvalue
    elif status == "no_candidates" and not config.discovery_only:
        qvalue = np.empty(0, dtype=float)

    regions = _region_table(
        observed, frame, source_index, profile, qvalue, config.target_fdr,
        observed.statistic,
    )
    for column, values in axis_columns.items():
        regions[column] = values

    n_selected = (
        int(regions["coordination_selected"].fillna(False).sum())
        if qvalue is not None else None
    )
    thresholds = np.array([p["scan_threshold"] for p in per_perm], dtype=float)
    ratio: dict[str, Any] = {"observed_threshold": float(observed.threshold)}
    if thresholds.size:
        mean_perm = float(thresholds.mean())
        ratio["mean_permuted_threshold"] = mean_perm
        ratio["sd_permuted_threshold"] = (
            float(thresholds.std(ddof=1)) if thresholds.size > 1 else 0.0
        )
        if math.isfinite(mean_perm) and mean_perm > 0:
            ratio["observed_over_mean_permuted"] = float(observed.threshold / mean_perm)
        else:
            ratio["observed_over_mean_permuted"] = None
            ratio["undefined_reason"] = (
                "mean permuted threshold is not a positive finite number"
            )
    else:
        ratio["observed_over_mean_permuted"] = None
        ratio["undefined_reason"] = "no permutation scans were run"
    ratio["note"] = (
        "descriptive only; no warning or decision depends on this ratio"
    )

    counts = np.array([p["n_regions"] for p in per_perm], dtype=int)
    manifest: dict[str, Any] = {
        "run_schema": RUN_SCHEMA,
        "software_version": __version__,
        "status": status,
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
        # v2.3.0: derived from profile.kind; outside identity (compare_runs).
        "mode": profile.mode,
        "settings": {
            "target_fdr": float(config.target_fdr),
            "fdr_replicates_requested": int(config.fdr_replicates),
            "random_seed": int(config.random_seed),
            "permutation_seed": int(config.permutation_seed),
            "internal_seed_schedule": (
                "observed scan: random_seed; outer replicate b (1-based): "
                "random_seed + b; lag draws inside a scan use seed + 977"
            ),
            "mask_mode": config.mask_mode,
            "scan_mode": config.scan_mode,
            "storage_dtype": config.storage_dtype,
            "permutation_chunk_rows": int(config.permutation_chunk_rows),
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
            "requested": 0 if not run_permutations else int(config.fdr_replicates),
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
                float(np.min(qvalue)) if qvalue is not None and qvalue.size else None
            ),
            "qvalues_available": qvalue is not None,
        },
        "axis": axis_manifest,
        "timing": {
            "observed_scan_s": t_observed,
            "axis_s": t_axis,
            "permutations_s": t_null,
            "per_permutation_s": t_null / len(per_perm) if per_perm else None,
            "total_s": time.perf_counter() - started,
        },
        "peak_rss_mb": _peak_rss_mb(),
    }
    if sample_names is not None:
        # v2.3.0, additive (V3-21): which samples were called, so that
        # downstream tools can tell held-out samples from calling samples.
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
