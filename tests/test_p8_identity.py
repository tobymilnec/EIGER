"""P8 (P1 M2): the vectorised and batched code gives v2.2.0's results exactly.

* ``core.segment`` (vectorised) against a verbatim copy of v2.2.0's loop;
* the per-run geometry cache against fresh computation;
* the region-batch axis margin test against the per-region test.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from eiger2 import axis, core
from eiger2 import axis as _axis_module
from eiger2.coordination import ScanGeometry, eiger2_config, profile_for_mode


def _segment_v220(statistic, eligible, threshold, *, min_cpgs, max_gap_edges=0):
    """``core.segment`` as released in v2.2.0 (copied verbatim, loop form)."""

    statistic = np.asarray(statistic, dtype=float)
    eligible = np.asarray(eligible, dtype=bool)
    threshold_arr = np.asarray(threshold, dtype=float)
    passing = np.isfinite(statistic) & (statistic >= threshold_arr) & eligible

    regions: list[tuple[int, int]] = []
    index = 0
    n_edges = passing.size
    while index < n_edges:
        if not passing[index]:
            index += 1
            continue
        start = index
        end = index
        cursor = index + 1
        gap = 0
        while cursor < n_edges:
            if passing[cursor]:
                end = cursor
                gap = 0
            elif eligible[cursor] and gap < max_gap_edges:
                gap += 1
            else:
                break
            cursor += 1
        if (end - start + 2) >= min_cpgs:
            regions.append((start, end + 1))
        index = max(end + 1, start + 1)
    if not regions:
        return np.empty((0, 2), dtype=int)
    return np.asarray(regions, dtype=int)


def _same_array(a, b):
    assert a.dtype == b.dtype and a.shape == b.shape
    assert a.flags.c_contiguous == b.flags.c_contiguous
    assert np.array_equal(a, b)


@pytest.mark.parametrize("seed", range(40))
def test_segment_equals_the_v220_loop(seed):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(0, 400))
    statistic = rng.normal(size=n)
    statistic[rng.random(n) < rng.uniform(0, 0.3)] = np.nan
    statistic[rng.random(n) < 0.02] = np.inf
    eligible = rng.random(n) > rng.uniform(0, 0.4)
    scalar = float(rng.normal(0.0, 0.7))
    per_edge = rng.normal(0.0, 0.7, size=n)
    for threshold in (scalar, per_edge, -np.inf, np.inf):
        for min_cpgs in (1, 2, 3, 4, 6):
            for max_gap in (-1, 0, 1, 2, 5):
                got = core.segment(statistic, eligible, threshold,
                                   min_cpgs=min_cpgs, max_gap_edges=max_gap)
                want = _segment_v220(statistic, eligible, threshold,
                                     min_cpgs=min_cpgs, max_gap_edges=max_gap)
                _same_array(got, want)


def test_segment_edge_cases():
    for n in (0, 1, 2):
        for value in (np.nan, 1.0):
            statistic = np.full(n, value)
            for elig in (True, False):
                eligible = np.full(n, elig)
                for gap in (0, 3):
                    _same_array(
                        core.segment(statistic, eligible, 0.5, min_cpgs=1,
                                     max_gap_edges=gap),
                        _segment_v220(statistic, eligible, 0.5, min_cpgs=1,
                                      max_gap_edges=gap))
    with pytest.raises(ValueError):
        core.segment(np.zeros(3), np.ones(2, bool), 0.0, min_cpgs=2)


# --------------------------------------------------------------------------
# geometry cache
# --------------------------------------------------------------------------


def _locations(seed=3):
    rng = np.random.default_rng(seed)
    parts = []
    for name, n in (("chr1", 2500), ("chr2", 1800), ("chrM", 3), ("chr3", 40)):
        starts = np.cumsum(rng.integers(1, 600, size=n))
        parts.append(pd.DataFrame({"chr": name, "start": starts, "end": starts + 1}))
    return pd.concat(parts, ignore_index=True)


@pytest.mark.parametrize("mode", ["win", "adj"])
def test_geometry_cache_equals_fresh_computation(mode):
    from eiger2.coordination import _legacy_config

    locations = _locations()
    profile = profile_for_mode(mode)
    cfg = (eiger2_config(profile, seed=5) if profile.kind == "newer"
           else _legacy_config(profile))
    geometry = ScanGeometry(locations)
    for _ in range(2):           # the second round is served from the cache
        eligible = geometry.eligible(cfg)
        assert np.array_equal(eligible, core.eligible_edges(locations, cfg))
        assert not eligible.flags.writeable
        assert geometry.blocks() == core._chromosome_blocks(
            locations["chr"].to_numpy())
        if profile.kind == "newer":
            assert geometry.feasibility(cfg) == core.chromosome_lag_feasibility(
                locations, cfg)
    # another seed changes only the lag draws, never the geometry
    if profile.kind == "newer":
        assert geometry.eligible(eiger2_config(profile, seed=9)) is eligible


def test_geometry_cache_is_keyed_by_the_geometry_settings():
    from dataclasses import replace

    locations = _locations()
    cfg = eiger2_config(profile_for_mode("win"))
    geometry = ScanGeometry(locations)
    wide = replace(cfg, max_cpg_gap_bp=10_000)
    assert not np.array_equal(geometry.eligible(cfg), geometry.eligible(wide))
    assert np.array_equal(geometry.eligible(wide), core.eligible_edges(locations, wide))
    longer = replace(cfg, null_min_lag=10)
    assert geometry.feasibility(longer) == core.chromosome_lag_feasibility(
        locations, longer)


# --------------------------------------------------------------------------
# region-batch axis margin test
# --------------------------------------------------------------------------


def _regions_for_axis(seed, n_regions=300, n_samples=60, n_axes=3):
    rng = np.random.default_rng(seed)
    scores = rng.normal(size=(n_axes, n_samples))
    low, high = axis.axis_reference_points(scores)
    cases = []
    for r in range(n_regions):
        tested = rng.random(n_samples) > rng.uniform(0, 0.5)
        k = int(tested.sum())
        values = rng.normal(size=k) * rng.uniform(0.01, 2.0)
        if r % 7 == 0:
            values += 3.0 * scores[0, tested]        # a strong effect
        if r % 11 == 0:
            values[:] = 0.25                         # no residual variance
        if r % 13 == 0 and k:
            values[0] = 40.0                         # an outlier
        cases.append((values, scores[:, tested]))
    cases.append((np.zeros(5), scores[:, :5]))       # too few samples -> None
    cases.append((np.zeros(60), np.zeros((n_axes, 60))))   # singular -> None
    return cases, low, high


def _same_result(a, b):
    if a is None or b is None:
        assert a is None and b is None
        return
    assert a.keys() == b.keys()
    for key in a:
        x, y = a[key], b[key]
        assert type(x) is type(y), key
        if isinstance(x, float):
            assert np.float64(x).tobytes() == np.float64(y).tobytes() or (
                np.isnan(x) and np.isnan(y)), (key, x, y)
        else:
            assert x == y, key


# ``axis.axis_margin_test`` as it was before P8 (dev/v2.3.1 b4973d5), verbatim
# apart from module prefixes.
def _axis_margin_test_m1(
    values: np.ndarray,
    axis_scores: np.ndarray,
    low: np.ndarray,
    high: np.ndarray,
    *,
    delta_min: float = _axis_module.DELTA_MIN,
    alpha: float = _axis_module.AXIS_INTERVAL_ALPHA,
) -> dict:
    """Minimum-effect test of the region's logit means against K cohort axes.

    ``values`` are the tested samples' logit region means, ``axis_scores`` the
    ``(K, n_tested)`` block of oriented axis scores for the SAME samples in the
    same order, and ``low``/``high`` the run-level p10/p90 of each axis
    (:func:`axis_reference_points`).

    The region's logit mean is regressed on an intercept plus the K axes. For
    axis ``k`` the reported effect is the EXACT contrast

    ``Delta_k = expit(b0 + b_k * high_k) - expit(b0 + b_k * low_k)``

    with the other axes held at zero -- not the ``m(1-m)`` linearisation, which
    is wrong by an amount that grows with the effect it is measuring. Its
    standard error comes from the delta method on the HC3 covariance.

    The null is ``|Delta_k| <= delta_min``, tested in both directions by a
    one-sided t on ``n - K - 1`` degrees of freedom and Bonferroni-corrected
    across the ``2K`` tests. The reported axis is the one with the smallest
    corrected p-value. Returns ``None`` when the region cannot be tested.
    """

    values = np.asarray(values, dtype=float)
    scores = np.atleast_2d(np.asarray(axis_scores, dtype=float))
    n_axes, n = scores.shape
    if n_axes == 0 or values.size != n:
        return None
    if n < max(_axis_module.MIN_CONFIRM_SAMPLES, n_axes + 10):
        return None
    degrees = n - n_axes - 1
    if degrees <= 0:
        return None

    design = np.column_stack([np.ones(n), scores.T])
    gram = design.T @ design
    try:
        inverse = np.linalg.inv(gram)
    except np.linalg.LinAlgError:
        return None
    if not np.all(np.isfinite(inverse)):
        return None
    coefficients = inverse @ (design.T @ values)
    residuals = values - design @ coefficients
    covariance = _axis_module._hc3_covariance(design, residuals, inverse)

    family = 2 * n_axes
    best: dict | None = None
    for axis in range(n_axes):  # noqa: F402 (verbatim copy)
        eta_high = coefficients[0] + coefficients[1 + axis] * high[axis]
        eta_low = coefficients[0] + coefficients[1 + axis] * low[axis]
        beta_high = 1.0 / (1.0 + np.exp(-eta_high))
        beta_low = 1.0 / (1.0 + np.exp(-eta_low))
        effect = float(beta_high - beta_low)
        slope_high = beta_high * (1.0 - beta_high)
        slope_low = beta_low * (1.0 - beta_low)
        gradient = np.zeros(n_axes + 1, dtype=float)
        gradient[0] = slope_high - slope_low
        gradient[1 + axis] = high[axis] * slope_high - low[axis] * slope_low
        variance = float(gradient @ covariance @ gradient)
        error = float(np.sqrt(variance)) if variance > 0 else 0.0
        for sign in (1.0, -1.0):
            if error > 0 and np.isfinite(error):
                statistic = (sign * effect - delta_min) / error
                raw = float(stats.t.sf(statistic, degrees))
            else:
                # No usable standard error is no evidence against the margin.
                statistic, raw = float("nan"), 1.0
            corrected = float(min(1.0, family * raw))
            if best is None or corrected < best["axis_pvalue"]:
                best = {
                    "axis_index": axis,
                    "axis_direction": int(sign),
                    "axis_effect": effect,
                    "axis_effect_se": error,
                    "axis_statistic": statistic,
                    "axis_pvalue_raw": raw,
                    "axis_pvalue": corrected,
                }
    if best is None:  # pragma: no cover - n_axes >= 1 guarantees one pass
        return None
    critical = (
        float(stats.t.ppf(1.0 - alpha / family, degrees))
        if best["axis_effect_se"] > 0 else float("nan")
    )
    best["axis_effect_lower"] = best["axis_effect"] - critical * best["axis_effect_se"]
    best["axis_effect_upper"] = best["axis_effect"] + critical * best["axis_effect_se"]
    best["axis_n_axes"] = int(n_axes)
    best["axis_degrees_of_freedom"] = int(degrees)
    best["axis_interval_tail_alpha"] = float(alpha / family)
    return best


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("n_axes", [1, 3, 8])
def test_axis_margin_batch_equals_per_region(seed, n_axes):
    cases, low, high = _regions_for_axis(seed, n_axes=n_axes)
    batch = axis.axis_margin_test_batch(cases, low, high)
    assert len(batch) == len(cases)
    for (values, scores), got in zip(cases, batch, strict=True):
        _same_result(got, axis.axis_margin_test(values, scores, low, high))
        _same_result(got, _axis_margin_test_m1(values, scores, low, high))


def test_t_distribution_batch_has_the_scalar_bits():
    from scipy import stats

    rng = np.random.default_rng(0)
    x = np.concatenate([rng.normal(0, 5, 3000), [-1e300, -40, 0.0, -0.0, 40, 1e300,
                                                 np.inf, -np.inf, np.nan]])
    df = rng.integers(1, 400, size=x.size)
    batch = stats.t.sf(x, df)
    for xi, di, b in zip(x, df, batch, strict=True):
        s = float(stats.t.sf(float(xi), int(di)))
        assert np.float64(s).tobytes() == np.float64(b).tobytes() or (
            np.isnan(s) and np.isnan(b))
    q = 1.0 - 0.05 / np.array([2, 6, 16])
    for qi in q:
        batch = stats.t.ppf(qi, df)
        for di, b in zip(df, batch, strict=True):
            assert np.float64(float(stats.t.ppf(qi, int(di)))).tobytes() == \
                np.float64(b).tobytes()
