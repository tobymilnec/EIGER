"""How a run executes, kept apart from what it computes.

:class:`ExecutionConfig` holds the execution knobs of one run: threads,
worker processes, fast paths and a temporary directory. None of them may
change a result, so they are deliberately not fields of
:class:`~eiger2.coordination.RegionFdrConfig`, which describes the science
and is serialised whole into the manifest's ``resolved_configuration``
(review finding V3-06). They are recorded in the manifest's ``execution``
block instead, which lies outside the identity comparison.

``fast_paths`` (2.3.1, P3) selects the compiled numba kernels of
:mod:`eiger2.fastpath`, which produce the same bits as the v2.2.0 numpy
code: ``"auto"`` (default; use them when numba is installed and their
self-test passes, otherwise the numpy code), ``"off"`` (always the numpy
code) or ``"require"`` (stop if a kernel cannot be used).
``low_memory`` (default on) runs the same arithmetic in less memory: the
permutation is produced chromosome by chromosome instead of into a second
copy of the matrix, and the axis step and the scans work in row blocks
(P1, P2, P6). ``low_memory=False`` restores v2.2.0's memory use.
``threads`` (2.3.1, P4) shares the CpG pairs of the compiled pair kernels
among that many numba threads; the bits do not depend on it. It needs the
compiled kernels, so ``threads > 1`` with ``fast_paths="off"`` is an error
rather than a silent no-op.
``workers`` (2.3.1, P5) runs the permutation scans in that many ``spawn``
worker processes sharing the matrix as a read-only memory map; the results
are combined in permutation order and do not depend on it. Each worker
uses ``threads`` threads. ``pipeline`` (2.3.1, P-pipe, default on) draws the
next permutation's rows on a second thread while the current one is
scanned. ``"auto"`` for ``threads`` or ``workers`` takes the counts from the
CPUs this process may use (``SLURM_CPUS_PER_TASK`` inside a Slurm job) and,
for workers, from the memory budget (:mod:`eiger2.parallel`).

A script that asks for ``workers > 1`` through the Python API must start
from an ``if __name__ == "__main__":`` guard: workers are started with
``spawn``, which imports the script's main module again.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np

__all__ = ["AUTO", "ExecutionConfig", "FAST_PATH_MODES"]

#: Every fast-path mode (V3-04); the default is ``auto``.
FAST_PATH_MODES = ("off", "auto", "require")

#: ``threads`` / ``workers`` value that asks EIGER to choose the count.
AUTO = "auto"


def _is_int(value) -> bool:
    return isinstance(value, (int, np.integer)) and not isinstance(
        value, (bool, np.bool_)
    )


@dataclass(frozen=True)
class ExecutionConfig:
    """Execution settings of one run; none of them changes a result.

    ``threads``     numba threads inside one scan (the pair kernels only),
                    or ``"auto"``. More than 1 needs ``fast_paths`` ``auto``
                    or ``require``.
    ``workers``     worker processes for the permutation scans, or
                    ``"auto"`` (from the CPUs and the memory budget).
    ``fast_paths``  ``"auto"`` (default), ``"off"`` (the v2.2.0 numpy
                    code) or ``"require"``; see :mod:`eiger2.fastpath`.
    ``temp_dir``    directory for temporary files, or ``None`` (the system
                    temporary directory). Only worker runs write one: a copy
                    of the analysed matrix when it is not already a
                    memory-mapped ``.npy`` file, deleted at the end.
    ``low_memory``  ``True`` (default): lazy per-chromosome permutation,
                    blocked axis loadings, in-place centring and a streamed
                    adj scan. ``False``: v2.2.0's whole-matrix buffers. The
                    results are identical either way.
    ``pipeline``    ``True`` (default): with ``low_memory``, draw the next
                    permutation's rows on a second thread while the current
                    one is scanned (P-pipe). Same results either way.
    """

    threads: int | str = 1
    workers: int | str = 1
    fast_paths: str = "auto"
    temp_dir: str | os.PathLike | None = None
    low_memory: bool = True
    pipeline: bool = True

    def validate(self) -> None:
        for name in ("threads", "workers"):
            value = getattr(self, name)
            if value == AUTO and isinstance(value, str):
                continue
            if not _is_int(value):
                raise ValueError(f"{name} must be an integer or 'auto'; got "
                                 f"{value!r}")
            if value < 1:
                raise ValueError(f"{name} must be at least 1; got {value}")
        if self.fast_paths not in FAST_PATH_MODES:
            raise ValueError(
                f"fast_paths must be one of {FAST_PATH_MODES}; got "
                f"{self.fast_paths!r}"
            )
        if _is_int(self.threads) and self.threads > 1 and self.fast_paths == "off":
            raise ValueError(
                f"threads={self.threads} needs the compiled kernels: the "
                "numpy code (fast_paths='off') runs on one thread. Use "
                "fast_paths='auto' or 'require', or threads=1."
            )
        for name in ("low_memory", "pipeline"):
            value = getattr(self, name)
            if not isinstance(value, (bool, np.bool_)):
                raise ValueError(f"{name} must be True or False; got {value!r}")
        if self.temp_dir is not None and not isinstance(
            self.temp_dir, (str, os.PathLike)
        ):
            raise ValueError(
                f"temp_dir must be a path or None; got {self.temp_dir!r}"
            )

    def to_dict(self) -> dict:
        def count(value):
            return value if isinstance(value, str) else int(value)

        return {
            "threads": count(self.threads),
            "workers": count(self.workers),
            "fast_paths": self.fast_paths,
            "temp_dir": None if self.temp_dir is None else os.fspath(self.temp_dir),
            "low_memory": bool(self.low_memory),
            "pipeline": bool(self.pipeline),
        }
