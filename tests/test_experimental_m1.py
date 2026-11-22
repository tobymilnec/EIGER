"""v3.0 M1 experimental profile fields: off by default, manifest-neutral, and
doing what the bake-off arms need (smoothing, covariance score, covariance floor)."""
from dataclasses import asdict, replace

import numpy as np
import pytest

from eiger2 import NEWER, LEGACY, RegionFdrConfig
from eiger2.coordination import _finish, _running_mean, profile_dict


def test_defaults_are_manifest_neutral():
    for p in (NEWER, LEGACY):
        d = profile_dict(p)
        assert not any(k.startswith("experimental_") for k in d)
        assert {k: v for k, v in asdict(p).items() if not k.startswith("experimental_")} == d
    p = replace(NEWER, experimental_smooth_k=3)
    assert profile_dict(p)["experimental_smooth_k"] == 3
    assert "experimental_score" not in profile_dict(p)


def test_validation():
    with pytest.raises(ValueError):
        replace(LEGACY, experimental_smooth_k=3).validate()
    with pytest.raises(ValueError):
        replace(NEWER, experimental_smooth_k=2).validate()
    with pytest.raises(ValueError):
        replace(NEWER, experimental_score="other").validate()
    with pytest.raises(ValueError):
        RegionFdrConfig(profile=replace(NEWER, experimental_smooth_k=3), scan_mode="whole").validate()
    replace(NEWER, window=1, experimental_smooth_k=3, experimental_score="covariance",
            experimental_cov_floor=0.0025).validate()


def test_running_mean():
    x = np.array([1.0, 2.0, np.nan, 4.0, 5.0, np.nan, np.nan])
    got = _running_mean(x, 3)
    want = np.array([1.5, 1.5, 3.0, 4.5, 4.5, np.nan, np.nan])  # >= 2 of 3 finite
    np.testing.assert_allclose(got, want, equal_nan=True)
    assert _running_mean(x, 1) is not None and np.array_equal(_running_mean(x, 1), x, equal_nan=True)


def test_covariance_score_and_floor():
    stat = np.array([0.0, 0.5, 0.6, 0.7, 0.0, 0.5, 0.5, 0.5, 0.0])
    cov = np.array([0.0, 0.01, 0.02, 0.03, 0.0, 0.001, 0.004, 0.004, 0.0])
    elig = np.ones(stat.size, bool)
    base = replace(NEWER, window=1, min_cpgs=3)
    r = _finish(stat, elig, 0.4, base, False, {}, covariance=cov)
    np.testing.assert_array_equal(r.regions, [[1, 4], [5, 8]])
    np.testing.assert_allclose(r.areas, [0.1 + 0.2 + 0.3, 0.3])
    r = _finish(stat, elig, 0.4, replace(base, experimental_score="covariance"), False, {}, covariance=cov)
    np.testing.assert_allclose(r.areas, [0.06, 0.009])
    r = _finish(stat, elig, 0.4, replace(base, experimental_score="covariance",
                                         experimental_cov_floor=0.0025), False, {}, covariance=cov)
    np.testing.assert_array_equal(r.regions, [[1, 4], [6, 8]])
    np.testing.assert_allclose(r.areas, [0.06, 0.008])
