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

The digests and :func:`eiger2.runinfo.stream_digests` are defined in the package
(``eiger2/runinfo.py``), which also checks them at run time.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Python"))

# The digests and the draws live in the package, which checks them at run time
# (manifest ``reproducibility.rng_stream_matches_reference``); this test is the
# CI gate on the same definition.
from eiger2.runinfo import GOLDEN_STREAM_DIGESTS as GOLDEN  # noqa: E402
from eiger2.runinfo import stream_digests  # noqa: E402

LOCKED_NUMPY_FEATURE_RELEASE = "2.4"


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
