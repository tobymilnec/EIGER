"""P1 M7e: ``annotate``'s paired t-test uses the two-pass variance (B10-B14 item 1).

Author decision 2026-12-13, option (b). v2.3.0/2.3.1 used the benchmark's
one-pass variance ``(s2 - n * mean**2) / (n - 1)``. For constant paired
differences that leaves float noise (se about 1e-9, far above ``DELTA_ZERO``),
so the zero-variance rule did not fire: the region was reported with a huge
finite t and ``degenerate_variance`` False. With the two-pass variance the
same input gives a variance of exactly 0 (or, for some constants, noise below
``DELTA_ZERO``) and the zero-variance rule fires.

``tests/test_annotate_reproduction.py`` (the pin against the benchmark's
``t_from_moments``) is unchanged and still passes.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[0] / "Python"))
sys.path.insert(0, str(HERE))

from test_annotate import CPGS, _annotate, _toy  # noqa: E402

from eiger2.annotate import DELTA_ZERO, _moments, map_regions, region_betas  # noqa: E402


def _constant_differences(n: int, case: float, reference: float):
    """Region 0: every CASE value is ``case`` and every REFERENCE value
    ``reference``, so all ``n`` paired differences are the same float."""

    regions, betas, locations, samples, labels = _toy(n_per_group=n, missing=0.0)
    betas = betas.copy()
    betas[:CPGS, :n] = case
    betas[:CPGS, n:] = reference
    data = (regions, betas, locations, samples, labels)
    means, _ = region_betas(betas, map_regions(regions, locations))
    diff = means[0, :n] - means[0, n:]
    assert len(set(diff.tolist())) == 1  # the differences are bitwise equal
    return data, diff


def _one_pass_se(diff: np.ndarray) -> float:
    """The v2.3.1 formula (the benchmark's ``t_from_moments``)."""

    n = diff.size
    mean = diff.sum() / n
    var = max((float((diff * diff).sum()) - n * mean * mean) / (n - 1), 0.0)
    return float(np.sqrt(var / n))


def test_constant_paired_differences_give_an_exact_zero_variance():
    """6 pairs, every difference 0.7 - 0.2. One-pass: se 2.7e-9, so v2.3.1
    reported t of about 1.8e8 and ``degenerate_variance`` False. Two-pass:
    the variance is exactly 0, so se is 0, t is inf and the rule gives p = 0
    (mean not zero), with ``degenerate_variance`` True and a zero-width CI."""

    data, diff = _constant_differences(6, 0.7, 0.2)
    assert _one_pass_se(diff) > DELTA_ZERO  # the defect: one-pass leaves noise

    _, _, var = _moments(diff[None, :], np.ones((1, diff.size), dtype=bool))
    assert var[0] == 0.0  # exact zero, not noise

    table = _annotate(data, pair_column="donor", test="paired-t", min_delta=0).table
    assert table["test"][0] == "paired-t"
    assert table["delta_beta"][0] == pytest.approx(0.5)
    assert np.isinf(table["statistic"][0])
    assert table["pvalue"][0] == 0.0
    assert bool(table["degenerate_variance"][0])
    delta = table["delta_beta"][0]
    assert table["delta_ci_lower"][0] == table["delta_ci_upper"][0] == delta


@pytest.mark.parametrize("n,case,reference", [
    (6, 0.7, 0.2), (6, 0.9, 0.35), (6, 0.55, 0.2),
    (10, 0.7, 0.2), (10, 0.6, 0.3), (10, 0.45, 0.15), (10, 0.75, 0.1),
])
def test_constant_paired_differences_always_fire_the_zero_variance_rule(
        n, case, reference):
    """For each constant tried, the two-pass se is 0 or below ``DELTA_ZERO``,
    so the region is flagged degenerate with p = 0. (10, 0.75, 0.1) is a case
    where the two-pass variance is noise (se about 4e-17), not exactly 0: the
    claim is that the rule fires, not that the variance is always exactly 0."""

    data, diff = _constant_differences(n, case, reference)
    _, _, var = _moments(diff[None, :], np.ones((1, n), dtype=bool))
    assert np.sqrt(var[0] / n) <= DELTA_ZERO

    table = _annotate(data, pair_column="donor", test="paired-t", min_delta=0).table
    assert bool(table["degenerate_variance"][0])
    assert table["pvalue"][0] == 0.0


def test_constant_zero_differences_still_give_p_1():
    """Unchanged: identical CASE and REFERENCE values give p = 1."""

    data, diff = _constant_differences(6, 0.4, 0.4)
    assert diff[0] == 0.0
    table = _annotate(data, pair_column="donor", test="paired-t", min_delta=0).table
    assert table["pvalue"][0] == 1.0
    assert bool(table["degenerate_variance"][0])
