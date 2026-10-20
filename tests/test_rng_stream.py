"""Golden random-stream digests: is numpy's Generator stream the one EIGER's
reference results were produced with?

EIGER's permutation FDR is reproducible only while numpy's ``Generator``
produces the same streams. numpy does not guarantee that across feature
releases (NEP 19), so these digests are frozen from the benchmark lock
(``constraints/benchmark-2026.txt``, numpy 2.4.6) and cover every generator
method the method uses:

* ``permuted`` -- the per-CpG permutation (values-with-mask, and mask-fixed on a
  fully observed matrix);
* ``random`` -- the sort keys of mask-fixed on a matrix with gaps;
* ``integers`` -- the distant-lag draws (``default_rng(seed + 977)``);
* ``permutation`` -- the axis and null helpers in ``core``.

On the locked numpy feature release (2.4) a mismatch FAILS. On any other numpy
the test REPORTS instead (xfail with the differing methods named): a mismatch
there means "results from this environment are not comparable with the
reference; update the documentation or the reference", not a broken build.
Set ``EIGER_REQUIRE_REFERENCE_STREAM=1`` to make a mismatch fail on any numpy.

Checked 2026-10-20: numpy 1.26.4 (the v2.2.0 ``environment.yml``) produces the
same four digests as numpy 2.4.6.
"""

from __future__ import annotations

import hashlib
import os

import numpy as np
import pytest

LOCKED_NUMPY_FEATURE_RELEASE = "2.4"
GOLDEN = {
    "permuted": "e2db28065ae4fbf710af8acde654dbc50d2b926d8555b0fb4957a41eda789038",
    "random": "43172f662d1f021c8abe62b4be2f002170275d17ee276c515bc325295766a637",
    "integers": "b370d7b9c9b0b324782218af2eb45de26f148bbb9c9555a7de58992d2cce3c3f",
    "permutation": "4cc8c481c9946b6cf07024c5f031c1014f2438ff63fe38ab3fed4643ead20794",
}


def _digest(array: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def stream_digests() -> dict[str, str]:
    """SHA-256 of fixed draws from ``default_rng`` with EIGER's seeds."""

    small = np.arange(7 * 13, dtype=np.float64).reshape(7, 13) / 100.0
    wide = np.arange(3 * 129, dtype=np.float64).reshape(3, 129) / 1000.0
    out = {}
    rng = np.random.default_rng(1)
    out["permuted"] = _digest(np.concatenate([
        rng.permuted(small, axis=1).ravel(), rng.permuted(wide, axis=1).ravel(),
    ]))
    rng = np.random.default_rng(1)
    out["random"] = _digest(rng.random((7, 13)))
    rng = np.random.default_rng(1 + 977)
    out["integers"] = _digest(np.array(
        [rng.integers(1000, 5000 + 1) for _ in range(8)], dtype=np.int64
    ))
    rng = np.random.default_rng(1 + 30011)
    out["permutation"] = _digest(rng.permutation(257))
    return out


def _feature_release() -> str:
    return ".".join(np.__version__.split(".")[:2])


def test_golden_rng_streams():
    differing = sorted(k for k, v in stream_digests().items() if GOLDEN[k] != v)
    if not differing:
        return
    message = (f"numpy {np.__version__}: Generator stream(s) {differing} differ "
               "from the reference (numpy 2.4.6); EIGER results from this "
               "environment are not byte-comparable with the reference")
    strict = (_feature_release() == LOCKED_NUMPY_FEATURE_RELEASE
              or os.environ.get("EIGER_REQUIRE_REFERENCE_STREAM") == "1")
    if strict:
        pytest.fail(message)
    pytest.xfail(message)


def test_chunked_permutation_consumes_the_same_stream():
    """Row chunks with ``out=`` draw exactly what one whole-matrix call draws:
    the property ``permute_rows_into`` (and the lazy permutation of M4) relies
    on. Holds on any numpy, so it always fails on a mismatch."""

    base = np.arange(7 * 13, dtype=np.float64).reshape(7, 13) / 100.0
    whole = np.random.default_rng(1).permuted(base, axis=1)
    rng = np.random.default_rng(1)
    chunked = np.empty_like(base)
    for start in range(0, 7, 3):
        rng.permuted(base[start:start + 3], axis=1, out=chunked[start:start + 3])
    assert whole.tobytes() == chunked.tobytes()
