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
rather than a silent no-op. ``workers`` must still be 1 until worker
processes arrive later in 2.3.1.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np

__all__ = ["ExecutionConfig", "FAST_PATH_MODES"]

#: Every fast-path mode (V3-04); the default is ``auto``.
FAST_PATH_MODES = ("off", "auto", "require")

#: The release that brings threads, workers and fast paths.
_LATER = "2.3.1"


def _is_int(value) -> bool:
    return isinstance(value, (int, np.integer)) and not isinstance(
        value, (bool, np.bool_)
    )


@dataclass(frozen=True)
class ExecutionConfig:
    """Execution settings of one run; none of them changes a result.

    ``threads``     numba threads inside one scan (the pair kernels only).
                    More than 1 needs ``fast_paths`` ``auto`` or ``require``.
    ``workers``     worker processes for the permutation scans. Must be 1.
    ``fast_paths``  ``"auto"`` (default), ``"off"`` (the v2.2.0 numpy
                    code) or ``"require"``; see :mod:`eiger2.fastpath`.
    ``temp_dir``    directory for temporary files, or ``None``. Recorded
                    only: no 2.3.0 code path writes temporary files.
    ``low_memory``  ``True`` (default): lazy per-chromosome permutation,
                    blocked axis loadings, in-place centring and a streamed
                    adj scan. ``False``: v2.2.0's whole-matrix buffers. The
                    results are identical either way.
    """

    threads: int = 1
    workers: int = 1
    fast_paths: str = "auto"
    temp_dir: str | os.PathLike | None = None
    low_memory: bool = True

    def validate(self) -> None:
        for name in ("threads", "workers"):
            value = getattr(self, name)
            if not _is_int(value):
                raise ValueError(f"{name} must be an integer; got {value!r}")
            if value < 1:
                raise ValueError(f"{name} must be at least 1; got {value}")
        if self.workers != 1:
            raise ValueError(
                f"workers={self.workers} is not available yet: worker "
                f"processes arrive later in {_LATER}; use threads instead "
                "(workers=1)."
            )
        if self.fast_paths not in FAST_PATH_MODES:
            raise ValueError(
                f"fast_paths must be one of {FAST_PATH_MODES}; got "
                f"{self.fast_paths!r}"
            )
        if self.threads > 1 and self.fast_paths == "off":
            raise ValueError(
                f"threads={self.threads} needs the compiled kernels: the "
                "numpy code (fast_paths='off') runs on one thread. Use "
                "fast_paths='auto' or 'require', or threads=1."
            )
        if not isinstance(self.low_memory, (bool, np.bool_)):
            raise ValueError(f"low_memory must be True or False; got "
                             f"{self.low_memory!r}")
        if self.temp_dir is not None and not isinstance(
            self.temp_dir, (str, os.PathLike)
        ):
            raise ValueError(
                f"temp_dir must be a path or None; got {self.temp_dir!r}"
            )

    def to_dict(self) -> dict:
        return {
            "threads": int(self.threads),
            "workers": int(self.workers),
            "fast_paths": self.fast_paths,
            "temp_dir": None if self.temp_dir is None else os.fspath(self.temp_dir),
            "low_memory": bool(self.low_memory),
        }
