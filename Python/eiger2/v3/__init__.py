"""The v3 engine (research; opt-in with ``--engine v3``).

A second implementation of the mode ``win`` scan and its permutation FDR,
with the same statistic, threshold rule, segmentation, region score and
q-value as v2, and three differences in how they are computed:

* the permutations come from a counter-based generator (Philox4x32-10) keyed
  by ``(permutation_seed, b)`` and, per CpG row, by ``(chromosome, row)``, so
  that no result depends on threads, chunk sizes or worker processes
  (:mod:`eiger2.v3.rng`);
* storage is float32 by default (or uint8 codes, decoded in the kernels), and
  one permuted chromosome is held at a time (:mod:`eiger2.v3.engine`);
* the lag-null quantile is taken from an exact top-K buffer
  (:mod:`eiger2.v3.quantile`).

Nothing in this package is imported by ``import eiger2`` or by any v2 code
path. ``--legacy`` and ``--mode adj`` never reach it (P2 design spec, section
2 rule 7): :func:`eiger2.v3.engine.run` refuses the legacy profile.
"""

from __future__ import annotations

from .config import EngineConfig

__all__ = ["EngineConfig"]
