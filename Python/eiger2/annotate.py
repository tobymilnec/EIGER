"""Group annotation of called regions (``eiger2 annotate``).

EIGER calls regions without labels. ``annotate`` attaches labels afterwards:
for each called region it computes the difference in mean methylation between
two groups (``delta_beta`` = CASE - REFERENCE), a test of that difference and
a Benjamini-Hochberg q-value (release spec v2.3.0 section 2.5; review findings
V3-17 to V3-22 and section 5).

Regions are mapped to the matrix by coordinates, never by row indices
(V3-19): a region's CpGs are the matrix rows on its chromosome with
``region.start <= start`` and ``end <= region.end``. A sample's region value is
the mean of its observed CpGs in the region, usable when at least
``max(min_cpg, ceil(min_cpg_frac * n_cpg_matrix))`` of them are observed.

Two designs:

* **single stage** -- one set of samples. The BH family is every assessable
  region (before ``min_delta``): filtering on the effect and then correcting
  only the filtered regions would use the same evidence twice (section 5).
* **two stage** (``discovery_split`` / ``validation_split``) -- discovery
  samples give each region's ``delta_beta`` and direction; validation samples
  are tested. The BH family is the assessable regions passing ``min_delta`` on
  the *discovery* effect, and a region is ``replicated`` when its validation
  q-value is at most ``max_q`` with the discovery direction. This is the
  benchmark's held-out association analysis (``cpgbench.analysis``), with its
  rule for zero variance (p = 1 when the mean difference is 0, else p = 0).

Data-derived labels (clusters of the same samples) make tests on those samples
circular (Gao, Bien & Witten 2022): with ``labels_source="derived"`` p- and
q-values are left missing unless the run is two-stage (spec section 2.6).
"""

from __future__ import annotations

import itertools
import math
import warnings
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

__all__ = [
    "ANNOTATE_SCHEMA",
    "TESTS",
    "AnnotateConfig",
    "AnnotateResult",
    "annotate_regions",
    "benjamini_hochberg",
    "map_regions",
    "region_betas",
]

ANNOTATE_SCHEMA = "eiger.annotate/1"
TESTS = ("auto", "paired-t", "welch", "wilcoxon", "mwu", "permutation")
PAIRED_TESTS = ("paired-t", "wilcoxon", "permutation")
UNPAIRED_TESTS = ("welch", "mwu", "permutation")
LABEL_SOURCES = ("external", "derived")
SELECTIONS = ("selected", "all")
#: ``strong`` replication: the validation effect is at least this large.
STRONG_DELTA = 0.10
#: Two permutation statistics closer than this count as equal (beta scale).
PERMUTATION_TIE = 1e-10
#: Rounding allowance for delta_beta: this close to 0 counts as 0 for its
#: direction, and this close to --min-delta or 0.10 counts as reaching it.
#: Means of 2-decimal betas that are exactly 0 or 0.1 come out as ~1e-17 or
#: 0.09999999999999999.
DELTA_ZERO = 1e-12
#: Bytes of each (regions x permutations) block in the permutation test.
_PERMUTATION_BLOCK_BYTES = 1 << 26
#: Matrix rows gathered at once when computing region values.
_REGION_BLOCK_ROWS = 200_000

INFERENCE_SELECTIVE = "selective (calling samples)"
INFERENCE_HELD_OUT = "held-out"
INFERENCE_UNKNOWN = "unknown (call manifest lacks sample names)"


@dataclass(frozen=True)
class AnnotateConfig:
    """Options of one annotation; see ``eiger2 annotate --help``."""

    contrast: tuple[str, str]
    pair_column: str | None = None
    #: a name in :data:`TESTS`, or ``"default"``: ``auto`` in two-stage mode
    #: and for held-out samples, ``permutation`` on the calling samples (D6)
    test: str = "default"
    n_permutations: int = 9999
    seed: int = 1
    select: str = "selected"
    min_cpg: int = 2
    min_cpg_frac: float = 0.5
    min_samples_frac: float = 0.8
    min_delta: float = 0.10
    max_q: float | None = 0.05
    discovery_split: str | None = None
    validation_split: str | None = None
    labels_source: str = "external"
    allow_invalid_inference: bool = False

    @property
    def two_stage(self) -> bool:
        return self.discovery_split is not None

    def validate(self) -> None:
        if len(self.contrast) != 2 or self.contrast[0] == self.contrast[1]:
            raise ValueError("contrast must name two different groups, CASE,REFERENCE")
        if self.test not in (*TESTS, "default"):
            raise ValueError(f"test must be one of {TESTS}")
        if self.select not in SELECTIONS:
            raise ValueError(f"select must be one of {SELECTIONS}")
        if self.labels_source not in LABEL_SOURCES:
            raise ValueError(f"labels_source must be one of {LABEL_SOURCES}")
        if (self.discovery_split is None) != (self.validation_split is None):
            raise ValueError("two-stage mode needs both discovery_split and "
                             "validation_split")
        if self.two_stage and self.discovery_split == self.validation_split:
            raise ValueError("discovery_split and validation_split must differ")
        if not isinstance(self.n_permutations, int) or self.n_permutations < 1:
            raise ValueError("n_permutations must be a positive integer")
        if self.min_cpg < 1:
            raise ValueError("min_cpg must be at least 1")
        for name in ("min_cpg_frac", "min_samples_frac"):
            if not 0.0 <= getattr(self, name) <= 1.0:
                raise ValueError(f"{name} must lie in [0, 1]")
        if not math.isfinite(self.min_delta) or self.min_delta < 0:
            raise ValueError("min_delta must be a finite number of at least 0")
        if self.max_q is not None and not 0.0 < self.max_q <= 1.0:
            raise ValueError("max_q must lie in (0, 1]")


@dataclass
class AnnotateResult:
    table: pd.DataFrame          # annotations.csv
    passing: pd.DataFrame        # annotated_regions.csv
    summary: dict[str, Any]
    details: dict[str, Any]      # for the manifest
    region_values: np.ndarray    # regions x samples (NaN where unusable)
    region_value_samples: list[str] = field(default_factory=list)


# --------------------------------------------------------------------------
# statistics helpers
# --------------------------------------------------------------------------


def benjamini_hochberg(pvalues: np.ndarray) -> np.ndarray:
    """BH q-values over the finite entries; NaN stays NaN."""

    p = np.asarray(pvalues, dtype=float)
    q = np.full(p.shape, np.nan)
    ok = np.isfinite(p)
    m = int(ok.sum())
    if m == 0:
        return q
    order = np.argsort(p[ok], kind="stable")
    ranked = p[ok][order] * m / np.arange(1, m + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(m)
    out[order] = np.minimum(ranked, 1.0)
    q[ok] = out
    return q


def _is_zero(x: np.ndarray) -> np.ndarray:
    """``|x| <= DELTA_ZERO``: float noise of a zero counts as zero (M7 B10-B14
    item 2; a mean difference of 5.6e-17 is 0, not a significant effect)."""

    return np.abs(x) <= DELTA_ZERO


def _zero_variance(p: np.ndarray, se: np.ndarray, mean: np.ndarray) -> np.ndarray:
    """The benchmark's rule (V3-18): se = 0 gives p = 1 if mean = 0, else 0,
    with "= 0" meaning within ``DELTA_ZERO``."""

    zero = _is_zero(se)
    return np.where(zero & _is_zero(mean), 1.0, np.where(zero, 0.0, p))


def _paired_t(n, s1, var):
    """t-test of paired differences from their sum ``s1`` and their two-pass
    variance ``var`` (ddof 1, from ``_moments``).

    v2.3.0/2.3.1 used the one-pass variance ``(s2 - n * mean**2) / (n - 1)``
    of the benchmark's ``t_from_moments``. For constant differences that
    leaves float noise (se about 1e-9) where the two-pass variance gives 0 or
    noise below ``DELTA_ZERO``, so the zero-variance rule now fires (M7
    B10-B14 item 1, author decision 2026-12-13, option b). The reproduction
    tests against the benchmark pass unchanged.
    """

    with np.errstate(invalid="ignore", divide="ignore"):
        mean = s1 / n
        se = np.sqrt(var / n)
        t = mean / se
    p = 2 * stats.t.sf(np.abs(t), np.maximum(n - 1, 1))
    return t, _zero_variance(p, se, mean), se, n - 1


def _welch(n1, m1, v1, n2, m2, v2):
    with np.errstate(invalid="ignore", divide="ignore"):
        a, b = v1 / n1, v2 / n2
        se = np.sqrt(a + b)
        diff = m1 - m2
        t = diff / se
        df = (a + b) ** 2 / (a * a / (n1 - 1) + b * b / (n2 - 1))
    p = 2 * stats.t.sf(np.abs(t), np.where(np.isfinite(df), df, 1.0))
    return t, _zero_variance(p, se, diff), se, df


def _t_interval(estimate, se, df):
    with np.errstate(invalid="ignore"):
        half = stats.t.ppf(0.975, np.where(np.isfinite(df) & (df > 0), df, np.nan)) * se
    half = np.where(_is_zero(se), 0.0, half)
    return estimate - half, estimate + half


def _moments(values: np.ndarray, mask: np.ndarray):
    """Count, mean and SD (ddof 1) per row over ``mask``."""

    n = mask.sum(axis=1).astype(float)
    x = np.where(mask, values, 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = x.sum(axis=1) / n
        dev = np.where(mask, values - mean[:, None], 0.0)
        var = (dev * dev).sum(axis=1) / (n - 1)
    mean[n == 0] = np.nan
    var[n < 2] = np.nan
    return n, mean, var


# --------------------------------------------------------------------------
# regions -> matrix rows -> region values
# --------------------------------------------------------------------------


def map_regions(regions: pd.DataFrame, locations: pd.DataFrame) -> list[np.ndarray]:
    """Matrix rows of every region, by coordinates (V3-19), in genome order."""

    chrom = locations["chr"].astype(str).to_numpy()
    starts = locations["start"].to_numpy(dtype=np.int64)
    ends = locations["end"].to_numpy(dtype=np.int64)
    by_chrom: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for name in np.unique(chrom):
        rows = np.flatnonzero(chrom == name)
        rows = rows[np.argsort(starts[rows], kind="stable")]
        by_chrom[name] = (rows, starts[rows])
    out = []
    for name, lo_bp, hi_bp in zip(regions["chr"].astype(str),
                                  regions["start"].to_numpy(dtype=np.int64),
                                  regions["end"].to_numpy(dtype=np.int64),
                                  strict=True):
        rows, sorted_starts = by_chrom.get(name, (np.empty(0, np.int64),) * 2)
        a = np.searchsorted(sorted_starts, lo_bp, "left")
        b = np.searchsorted(sorted_starts, hi_bp, "right")
        inside = rows[a:b]
        out.append(inside[ends[inside] <= hi_bp])
    return out


def region_betas(
    betas: np.ndarray, rows: list[np.ndarray], *, min_cpg: int = 2,
    min_cpg_frac: float = 0.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Region x sample means over observed CpGs, and the usable mask.

    A value is usable when at least ``max(min_cpg, ceil(min_cpg_frac *
    n_cpg_matrix))`` CpGs are observed in that sample (S5, V3-19).
    """

    n_regions, n_samples = len(rows), betas.shape[1]
    means = np.full((n_regions, n_samples), np.nan)
    usable = np.zeros((n_regions, n_samples), dtype=bool)
    sizes = np.array([r.size for r in rows], dtype=np.int64)
    need = np.maximum(min_cpg, np.ceil(min_cpg_frac * sizes)).astype(np.int64)
    present = np.flatnonzero(sizes > 0)
    start = 0
    while start < present.size:
        stop, total = start, 0
        while stop < present.size and (
                total == 0 or total + sizes[present[stop]] <= _REGION_BLOCK_ROWS):
            total += sizes[present[stop]]
            stop += 1
        chunk = present[start:stop]
        index = np.concatenate([rows[i] for i in chunk])
        block = np.asarray(betas[index], dtype=float)
        observed = np.isfinite(block)
        offsets = np.concatenate([[0], np.cumsum(sizes[chunk])[:-1]])
        sums = np.add.reduceat(np.where(observed, block, 0.0), offsets, axis=0)
        counts = np.add.reduceat(observed.astype(np.int64), offsets, axis=0)
        with np.errstate(invalid="ignore", divide="ignore"):
            means[chunk] = sums / counts
        usable[chunk] = counts >= need[chunk, None]
        start = stop
    means[~usable] = np.nan
    return means, usable


# --------------------------------------------------------------------------
# designs
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class _Design:
    """The samples of one stage: CASE and REFERENCE columns, paired or not."""

    case: np.ndarray            # matrix columns
    reference: np.ndarray
    paired: bool
    n_units: int                # pairs, or samples per group (case, ref)
    group_sizes: tuple[int, int]


def _design(labels: pd.DataFrame, samples: list[str], config: AnnotateConfig,
            split: str | None, counts: dict) -> _Design:
    case_name, ref_name = config.contrast
    column = {name: i for i, name in enumerate(samples)}
    rows = labels if split is None else labels[labels["split"] == split]
    rows = rows[rows["group"].isin([case_name, ref_name])]
    tag = f"split {split}" if split is not None else "labels"
    if config.pair_column is None:
        case = np.array([column[s] for s in rows.loc[rows["group"] == case_name,
                                                      "sample"]], dtype=np.int64)
        ref = np.array([column[s] for s in rows.loc[rows["group"] == ref_name,
                                                     "sample"]], dtype=np.int64)
        if case.size < 2 or ref.size < 2:
            raise ValueError(f"{tag}: each group needs at least 2 samples "
                             f"({case_name}: {case.size}, {ref_name}: {ref.size})")
        return _Design(case, ref, False, 0, (int(case.size), int(ref.size)))
    case, ref, incomplete = [], [], 0
    # A missing pair key (NaN, or blank as the CLI reads it) pairs nothing:
    # each such sample counts as one incomplete pair, and two blanks are never
    # paired with each other (M7 B10-B14 item 6).
    key = rows[config.pair_column]
    missing_key = key.isna() | (key.astype(str).str.strip() == "")
    incomplete += int(missing_key.sum())
    rows = rows[~missing_key.to_numpy()]
    for pair, group in rows.groupby(config.pair_column, sort=True):
        members = group.groupby("group")["sample"].apply(list).to_dict()
        if any(len(v) > 1 for v in members.values()):
            raise ValueError(f"{tag}: pair {pair!r} has more than one sample in a "
                             f"group: {members}")
        if case_name in members and ref_name in members:
            case.append(column[members[case_name][0]])
            ref.append(column[members[ref_name][0]])
        else:
            incomplete += 1
    suffix = "" if split is None else "_" + split
    counts[f"incomplete_pairs_dropped{suffix}"] = incomplete
    if len(case) < 2:
        raise ValueError(f"{tag}: at least 2 complete {case_name}/{ref_name} pairs "
                         f"are needed; found {len(case)}")
    return _Design(np.array(case), np.array(ref), True, len(case),
                   (len(case), len(case)))


def _stage(values: np.ndarray, usable: np.ndarray, design: _Design,
           min_samples_frac: float) -> dict[str, np.ndarray]:
    """Effect, group summaries and sufficiency of one stage."""

    out: dict[str, np.ndarray] = {}
    if design.paired:
        valid = usable[:, design.case] & usable[:, design.reference]
        diff = values[:, design.case] - values[:, design.reference]
        n, delta, var = _moments(diff, valid)
        out.update(n_units=n, delta=delta, diff=diff, valid=valid, var=var)
        for name, cols in (("case", design.case), ("reference", design.reference)):
            gn, gm, gv = _moments(values[:, cols], valid)
            out.update({f"n_{name}": gn, f"mean_{name}": gm, f"sd_{name}": np.sqrt(gv)})
        enough = n >= min_samples_frac * design.n_units
    else:
        stats_ = {}
        for name, cols in (("case", design.case), ("reference", design.reference)):
            gn, gm, gv = _moments(values[:, cols], usable[:, cols])
            stats_[name] = (gn, gm, gv)
            out.update({f"n_{name}": gn, f"mean_{name}": gm, f"sd_{name}": np.sqrt(gv)})
        delta = stats_["case"][1] - stats_["reference"][1]
        out.update(n_units=stats_["case"][0] + stats_["reference"][0], delta=delta,
                   moments=stats_)
        n_case, n_ref = stats_["case"][0], stats_["reference"][0]
        enough = ((n_case >= min_samples_frac * design.group_sizes[0])
                  & (n_ref >= min_samples_frac * design.group_sizes[1]))
    out["enough"] = enough
    return out


# --------------------------------------------------------------------------
# tests
# --------------------------------------------------------------------------


def _permutation_matrix(design: _Design, config: AnnotateConfig):
    """Shared label permutations (unpaired) or sign flips (paired), one per column.

    Exact enumeration when every assignment fits in ``n_permutations``;
    otherwise ``n_permutations`` random ones from ``default_rng(seed)``.
    """

    if design.paired:
        n = design.n_units
        if 2 ** n <= config.n_permutations:
            signs = np.array(list(itertools.product((1.0, -1.0), repeat=n))).T
            return signs, "exact", 2.0 / 2 ** n
        rng = np.random.default_rng(config.seed)
        signs = rng.integers(0, 2, size=(n, config.n_permutations)) * 2.0 - 1.0
        return signs, "random", 1.0 / (config.n_permutations + 1)
    n_case, n_ref = design.group_sizes
    total = n_case + n_ref
    if math.comb(total, n_case) <= config.n_permutations:
        columns = []
        for chosen in itertools.combinations(range(total), n_case):
            column = np.zeros(total)
            column[list(chosen)] = 1.0
            columns.append(column)
        mirror = 2.0 if n_case == n_ref else 1.0
        return np.array(columns).T, "exact", mirror / math.comb(total, n_case)
    rng = np.random.default_rng(config.seed)
    base = np.r_[np.ones(n_case), np.zeros(n_ref)]
    labels = rng.permuted(np.tile(base, (config.n_permutations, 1)), axis=1).T
    return labels, "random", 1.0 / (config.n_permutations + 1)


def _permutation_pvalues(stage, design, rows, matrix, kind):
    """p = (1 + #{|T*| >= |T|}) / (1 + N), or the exact share when enumerated.

    A permuted statistic that is undefined (a permuted group with no usable
    sample) counts as at least as extreme, which is conservative.
    """

    n_perm = matrix.shape[1]
    p = np.full(stage["delta"].shape, np.nan)
    step = max(1, _PERMUTATION_BLOCK_BYTES // (8 * n_perm))
    observed = np.abs(stage["delta"])
    for start in range(0, rows.size, step):
        idx = rows[start:start + step]
        if design.paired:
            d = np.where(stage["valid"][idx], stage["diff"][idx], 0.0)
            with np.errstate(invalid="ignore", divide="ignore"):
                t = (d @ matrix) / stage["n_units"][idx, None]
        else:
            columns = np.r_[design.case, design.reference]
            values = stage["values"][idx][:, columns]
            usable = stage["usable"][idx][:, columns]
            x = np.where(usable, values, 0.0)
            u = usable.astype(float)
            cs, cc = x @ matrix, u @ matrix
            rs, rc = x.sum(1)[:, None] - cs, u.sum(1)[:, None] - cc
            with np.errstate(invalid="ignore", divide="ignore"):
                t = cs / cc - rs / rc
        extreme = ~(np.abs(t) < observed[idx, None] - PERMUTATION_TIE)
        count = extreme.sum(axis=1)
        p[idx] = count / n_perm if kind == "exact" else (1 + count) / (1 + n_perm)
    return p


def _scipy_loop(test, stage, design, rows):
    statistic = np.full(stage["delta"].shape, np.nan)
    p = np.full(stage["delta"].shape, np.nan)
    degenerate = np.zeros(stage["delta"].shape, dtype=bool)
    for i in rows:
        if design.paired:
            d = stage["diff"][i][stage["valid"][i]]
            if np.all(_is_zero(d)):
                statistic[i], p[i], degenerate[i] = 0.0, 1.0, True
                continue
            res = stats.wilcoxon(d, zero_method="wilcox")
        else:
            row, ok = stage["values"][i], stage["usable"][i]
            x = row[design.case][ok[design.case]]
            y = row[design.reference][ok[design.reference]]
            if np.ptp(np.r_[x, y]) == 0:
                statistic[i], p[i], degenerate[i] = 0.0, 1.0, True
                continue
            # "auto": exact at small n without ties (M7 B10-B14 item 8)
            res = stats.mannwhitneyu(x, y, method="auto", use_continuity=True,
                                     alternative="two-sided")
        statistic[i], p[i] = float(res.statistic), float(res.pvalue)
    return statistic, p, degenerate


def _test(test: str, stage, design: _Design, testable: np.ndarray,
          config: AnnotateConfig) -> dict[str, np.ndarray | str | float]:
    rows = np.flatnonzero(testable)
    shape = stage["delta"].shape
    out: dict[str, Any] = {"statistic": np.full(shape, np.nan),
                           "pvalue": np.full(shape, np.nan),
                           "degenerate": np.zeros(shape, dtype=bool),
                           "p_min": np.nan, "permutations": None}
    if design.paired:
        n = stage["n_units"]
        d = np.where(stage["valid"], stage["diff"], 0.0)
        t, p, se, df = _paired_t(n, d.sum(1), stage["var"])
    else:
        n1, m1, v1 = stage["moments"]["case"]
        n2, m2, v2 = stage["moments"]["reference"]
        t, p, se, df = _welch(n1, m1, v1, n2, m2, v2)
    out["ci_lower"], out["ci_upper"] = _t_interval(stage["delta"], se, df)
    if test in ("paired-t", "welch"):
        out["statistic"][rows], out["pvalue"][rows] = t[rows], p[rows]
        out["degenerate"][rows] = _is_zero(se[rows])
    elif test in ("wilcoxon", "mwu"):
        s, pp, deg = _scipy_loop(test, stage, design, rows)
        out["statistic"][rows], out["pvalue"][rows] = s[rows], pp[rows]
        out["degenerate"] = deg
    else:
        matrix, kind, p_min = _permutation_matrix(design, config)
        out["statistic"][rows] = stage["delta"][rows]
        out["pvalue"] = _permutation_pvalues(stage, design, rows, matrix, kind)
        out["degenerate"][rows] = _is_zero(se[rows])
        out["p_min"] = p_min
        out["permutations"] = {"kind": kind, "n": int(matrix.shape[1]),
                               "seed": int(config.seed) if kind == "random" else None,
                               "scheme": "sign flips of the pair differences"
                               if design.paired else "permutations of the group labels"}
    return out


def _resolve_test(config: AnnotateConfig, paired: bool, inference: str) -> str:
    test = config.test
    if test == "default":
        test = "auto" if config.two_stage or inference == INFERENCE_HELD_OUT \
            else "permutation"
    if test == "auto":
        test = "paired-t" if paired else "welch"
    allowed = PAIRED_TESTS if paired else UNPAIRED_TESTS
    if test not in allowed:
        kind = "paired (--pair-column)" if paired else "unpaired"
        raise ValueError(f"test {test!r} does not apply to a {kind} design; use one "
                         f"of {allowed}")
    return test


def _sign(delta: np.ndarray) -> np.ndarray:
    """-1, 0 or 1, with |delta| <= DELTA_ZERO counted as 0."""

    return np.where(np.abs(delta) <= DELTA_ZERO, 0.0, np.sign(delta))


def _direction(delta: np.ndarray, ok: np.ndarray) -> np.ndarray:
    sign = _sign(delta)
    out = np.full(delta.shape, "none", dtype=object)
    out[ok & (sign > 0)] = "hyper"
    out[ok & (sign < 0)] = "hypo"
    return out


# --------------------------------------------------------------------------
# the whole annotation
# --------------------------------------------------------------------------


def _check_labels(labels: pd.DataFrame, samples: list[str], config: AnnotateConfig,
                  counts: dict) -> pd.DataFrame:
    labels = labels.copy()
    for name in ("sample", "group"):
        if name not in labels.columns:
            raise ValueError(f"labels need a '{name}' column; found "
                             f"{list(labels.columns)}")
    if config.pair_column is not None and config.pair_column not in labels.columns:
        raise ValueError(f"labels have no pair column {config.pair_column!r}")
    if config.two_stage and "split" not in labels.columns:
        raise ValueError("two-stage mode needs a 'split' column in the labels")
    labels["sample"] = labels["sample"].astype(str)
    duplicated = labels["sample"][labels["sample"].duplicated()].unique().tolist()
    if duplicated:
        raise ValueError(f"labels list samples more than once: {duplicated[:5]}")
    missing = sorted(set(labels["sample"]) - set(samples))
    if missing:
        raise ValueError(f"{len(missing)} labelled sample(s) are not in the matrix: "
                         f"{missing[:5]}")
    groups = set(labels["group"].astype(str))
    absent = [g for g in config.contrast if g not in groups]
    if absent:
        raise ValueError(f"contrast group(s) {absent} not in the labels' groups "
                         f"{sorted(groups)}")
    if config.two_stage:
        splits = set(labels["split"].astype(str))
        for split in (config.discovery_split, config.validation_split):
            if split not in splits:
                raise ValueError(f"split {split!r} not in the labels' splits "
                                 f"{sorted(splits)}")
        labels["split"] = labels["split"].astype(str)
    labels["group"] = labels["group"].astype(str)
    counts["matrix_samples_not_labelled"] = len(set(samples) - set(labels["sample"]))
    counts["labelled_samples_other_groups"] = int(
        (~labels["group"].isin(config.contrast)).sum())
    return labels


def _inference(used: set[str],
               call_samples: list[str] | None) -> tuple[str, int | None]:
    if call_samples is None:
        return INFERENCE_UNKNOWN, None
    overlap = len(used & set(map(str, call_samples)))
    return (INFERENCE_SELECTIVE if overlap else INFERENCE_HELD_OUT), overlap


def annotate_regions(
    regions: pd.DataFrame,
    betas: np.ndarray,
    locations: pd.DataFrame,
    samples: list[str],
    labels: pd.DataFrame,
    config: AnnotateConfig,
    *,
    call_samples: list[str] | None = None,
) -> AnnotateResult:
    """Annotate ``regions`` (a ``regions.csv`` table) with a group contrast."""

    config.validate()
    names = [str(s) for s in samples]
    repeated = sorted({s for s in names if names.count(s) > 1})
    if repeated:
        # A name listed twice would silently select one of its columns
        # (M7 B10-B14 item 7).
        raise ValueError(f"the matrix lists sample names more than once: "
                         f"{repeated[:5]}")
    counts: dict[str, Any] = {"input_regions": int(len(regions))}
    for name in ("region_id", "chr", "start", "end"):
        if name not in regions.columns:
            raise ValueError(f"regions need a '{name}' column")
    if config.select == "selected":
        if "coordination_selected" not in regions.columns:
            raise ValueError("--select selected needs coordination_selected; use "
                             "--select all")
        flags = regions["coordination_selected"].astype("boolean")
        if flags.isna().all() and len(regions):
            raise ValueError("these regions have no coordination q-values "
                             "(--discovery-only?); use --select all")
        regions = regions[flags.fillna(False).to_numpy(dtype=bool)]
    regions = regions.reset_index(drop=True)
    counts["selected_regions"] = int(len(regions))
    labels = _check_labels(labels, samples, config, counts)

    rows = map_regions(regions, locations)
    n_cpg_matrix = np.array([r.size for r in rows], dtype=np.int64)
    values, usable = region_betas(betas, rows, min_cpg=config.min_cpg,
                                  min_cpg_frac=config.min_cpg_frac)
    counts["regions_without_matrix_cpgs"] = int((n_cpg_matrix == 0).sum())

    base = regions[["region_id", "chr", "start", "end"]].copy()
    if "n_cpg" in regions.columns:
        base["n_cpg"] = regions["n_cpg"].to_numpy()
    base["n_cpg_matrix"] = n_cpg_matrix
    if "n_cpg" in regions.columns:
        base["n_cpg_differs"] = n_cpg_matrix != regions["n_cpg"].to_numpy()
    for carried in ("coordination_qvalue", "coordination_selected", "axis_effect"):
        if carried in regions.columns:
            base[carried] = regions[carried].to_numpy()

    if config.two_stage:
        disc = _design(labels, samples, config, config.discovery_split, counts)
        val = _design(labels, samples, config, config.validation_split, counts)
        tested_design = val
        used = {samples[i] for i in np.r_[val.case, val.reference]}
    else:
        disc = None
        val = _design(labels, samples, config, None, counts)
        tested_design = val
        used = {samples[i] for i in np.r_[val.case, val.reference]}
    inference, overlap = _inference(used, call_samples)
    test = _resolve_test(config, tested_design.paired, inference)

    stage = _stage(values, usable, val, config.min_samples_frac)
    stage.update(values=values, usable=usable)
    testable = stage["enough"] & (stage["n_units"] >= (2 if val.paired else 4))
    if not val.paired:
        testable &= (stage["n_case"] >= 2) & (stage["n_reference"] >= 2)

    table = base.copy()
    if disc is not None:
        d = _stage(values, usable, disc, config.min_samples_frac)
        estimable = d["enough"] & (d["n_units"] > 0) & np.isfinite(d["delta"])
        direction = _direction(d["delta"], estimable)
        assessable = estimable & testable
        passes = assessable & (np.abs(d["delta"]) >= config.min_delta - DELTA_ZERO)
        family = passes
        table["disc_n_units"] = d["n_units"].astype(np.int64)
        table["disc_mean_case"] = d["mean_case"]
        table["disc_mean_reference"] = d["mean_reference"]
        table["disc_delta_beta"] = d["delta"]
        table["disc_direction"] = direction
        table["disc_estimable"] = estimable
        prefix = "val_"
    else:
        assessable = testable
        family = assessable
        passes = assessable & (np.abs(stage["delta"])
                               >= config.min_delta - DELTA_ZERO)
        direction = None
        prefix = ""

    result = _test(test, stage, val, family if disc is not None else assessable, config)
    # A confidence interval only where the region is testable (M7 B10-B14 9).
    result["ci_lower"] = np.where(testable, result["ci_lower"], np.nan)
    result["ci_upper"] = np.where(testable, result["ci_upper"], np.nan)
    pvalue = np.where(family, result["pvalue"], np.nan)
    qvalue = benjamini_hochberg(pvalue)

    for name in ("case", "reference"):
        table[f"{prefix}n_{name}"] = stage[f"n_{name}"].astype(np.int64)
        table[f"{prefix}mean_{name}"] = stage[f"mean_{name}"]
        table[f"{prefix}sd_{name}"] = stage[f"sd_{name}"]
    table[f"{prefix}{'n_pairs' if val.paired else 'n_samples'}"] = \
        stage["n_units"].astype(np.int64)
    table[f"{prefix}delta_beta"] = stage["delta"]
    table[f"{prefix}delta_ci_lower"] = result["ci_lower"]
    table[f"{prefix}delta_ci_upper"] = result["ci_upper"]
    table[f"{prefix}direction"] = _direction(stage["delta"],
                                             np.isfinite(stage["delta"]) & testable)
    table[f"{prefix}test"] = np.where(family, test, "not_tested")
    table[f"{prefix}statistic"] = np.where(family, result["statistic"], np.nan)
    table[f"{prefix}pvalue"] = pvalue
    table[f"{prefix}p_min_achievable"] = (
        np.where(family, result["p_min"], np.nan) if test == "permutation"
        else np.full(len(table), np.nan))
    table[f"{prefix}qvalue"] = qvalue
    table["assessable"] = assessable
    table["passes_min_delta"] = passes
    table[f"{prefix}degenerate_variance"] = family & result["degenerate"]

    blocked = (config.labels_source == "derived" and not config.two_stage)
    notes: list[str] = []
    if blocked:
        if config.allow_invalid_inference:
            table["inference_validity"] = "invalid_for_inference"
            notes.append("labels derived from the data and tested on the same "
                         "samples: p- and q-values kept at the user's request "
                         "and labelled invalid_for_inference")
        else:
            # Everything inferential goes, not only p and q (M7 B10-B14 5).
            table[f"{prefix}pvalue"] = np.nan
            table[f"{prefix}qvalue"] = np.nan
            table[f"{prefix}p_min_achievable"] = np.nan
            table[f"{prefix}test"] = "not_tested"
            table[f"{prefix}statistic"] = np.nan
            table[f"{prefix}delta_ci_lower"] = np.nan
            table[f"{prefix}delta_ci_upper"] = np.nan
            notes.append("labels derived from the data (--labels-source derived): "
                          "testing them on the samples they were derived from is "
                          "circular, so p- and q-values are left missing. Derive "
                          "the labels on a discovery split and run two-stage mode, "
                          "or pass --allow-invalid-inference")

    q = table[f"{prefix}qvalue"].to_numpy(dtype=float)
    if disc is not None:
        val_delta = stage["delta"]
        concordant = (assessable & (_sign(val_delta) == _sign(d["delta"]))
                      & (direction != "none"))
        # None (--max-q 1) is no q filter here too (M7 B10-B14 item 3).
        max_q = 1.0 if config.max_q is None else config.max_q
        replicated = family & concordant & (q <= max_q)
        table["sign_concordant"] = concordant
        table["replicated"] = replicated
        table["strong"] = replicated & (np.abs(val_delta)
                                        >= STRONG_DELTA - DELTA_ZERO)
        keep = replicated
    else:
        keep = passes.copy()
        if config.max_q is not None and np.isfinite(q).any():
            keep &= q <= config.max_q
    passing = table[keep].reset_index(drop=True)

    family_text = (
        "assessable regions (discovery-estimable and validation-usable) whose "
        f"discovery |delta_beta| >= {config.min_delta}" if disc is not None else
        "every assessable region of the selection, before the --min-delta filter"
    )
    m = int(np.isfinite(table[f"{prefix}pvalue"].to_numpy(dtype=float)).sum())
    p_min = result["p_min"]
    if test == "permutation" and m and p_min * m > (config.max_q or 0.05):
        notes.append(f"permutation resolution: the smallest achievable p-value "
                     f"({p_min:.3g}) times the family size ({m}) exceeds "
                     f"{config.max_q or 0.05}; BH may reject nothing. Increase "
                     f"--n-permutations")
    if inference == INFERENCE_SELECTIVE and not config.two_stage:
        notes.append("annotating the samples used for calling: delta_beta is "
                     "inflated (winner's curse) and these results are not "
                     "replication; see the USER_GUIDE")
    elif inference == INFERENCE_SELECTIVE:
        # Two-stage mode tests the validation samples; if they were used for
        # calling, replication is not independent (M7 B10-B14 item 4).
        notes.append(f"{overlap} validation sample(s) were also used for "
                     "calling: the validation delta_beta is inflated (winner's "
                     "curse) and 'replicated' is not independent replication; "
                     "see the USER_GUIDE")

    summary: dict[str, Any] = {
        "counts": {
            **counts,
            "assessable": int(assessable.sum()),
            "passing_min_delta": int(passes.sum()),
            "tested": m,
            "annotated": int(keep.sum()),
            "by_direction": {
                k: int(v) for k, v in pd.Series(
                    table.loc[keep, "disc_direction" if disc is not None
                              else "direction"]).value_counts().items()},
        },
        "bh_family": {"definition": family_text, "size": m},
        "test": test,
        "inference": inference,
        "sample_overlap_with_call": overlap,
        "notes": notes,
    }
    if disc is not None:
        summary["counts"].update(
            disc_estimable=int(table["disc_estimable"].sum()),
            sign_concordant=int(table["sign_concordant"].sum()),
            replicated=int(table["replicated"].sum()),
            strong=int(table["strong"].sum()),
        )
    details = {
        "config": {**asdict(config), "contrast": list(config.contrast)},
        "test": test,
        "permutations": result["permutations"],
        "design": {
            "paired": bool(val.paired),
            "case": config.contrast[0],
            "reference": config.contrast[1],
            "delta_beta": "mean(CASE) - mean(REFERENCE)" if not val.paired
            else "mean over usable pairs of (CASE - REFERENCE)",
            "tested_units": int(val.n_units) if val.paired else list(val.group_sizes),
            "discovery_units": (None if disc is None else
                                int(disc.n_units) if disc.paired
                                else list(disc.group_sizes)),
            "region_value": f"mean over observed CpGs; usable with at least "
                            f"max({config.min_cpg}, ceil({config.min_cpg_frac} x "
                            f"n_cpg_matrix)) observed",
            "sufficiency": f"usable {'pairs' if val.paired else 'samples per group'} "
                           f">= {config.min_samples_frac} x those in the labels",
        },
        "bh_family": summary["bh_family"],
        "inference": inference,
        "labels_source": config.labels_source,
        "inference_blocked": bool(blocked and not config.allow_invalid_inference),
    }
    used_samples = [samples[i] for i in np.r_[val.case, val.reference]]
    if disc is not None:
        used_samples = [samples[i] for i in np.r_[disc.case, disc.reference]] + \
            used_samples
    order = sorted(set(used_samples), key=used_samples.index)
    columns = [samples.index(s) for s in order]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        region_values = values[:, columns]
    return AnnotateResult(table=table, passing=passing, summary=summary,
                          details=details, region_values=region_values,
                          region_value_samples=order)
