"""Settings of the v3 engine that v2's configuration does not have.

The window, the statistic, the null quantile, the number of lag draws and
the smallest lag stay where v2 keeps them, in
:class:`eiger2.coordination.CallerProfile`, so they have one definition. An
:class:`EngineConfig` holds the research parameters the profile lacks and
the engine's storage and processing settings. Its defaults reproduce v2's
method.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

__all__ = ["CHROM_PADDING", "DEFAULT_CHUNK_ROWS", "EngineConfig",
           "LAG_SCHEMES", "NULL_TYPES", "STORAGE"]

LAG_SCHEMES = ("random8", "fixed_rows")
NULL_TYPES = ("permute",)
CHROM_PADDING = ("v2", "none")
STORAGE = ("float32", "float64")
#: Rows per unit of threaded work (an execution setting; no result depends
#: on it).
DEFAULT_CHUNK_ROWS = 4096


@dataclass(frozen=True)
class EngineConfig:
    """Research and storage settings of one v3 engine run.

    ``s0``            variance offset: the pair statistic is
                      ``covariance / sqrt((v_i + s0) * (v_j + s0))``. 0 (the
                      default) is the correlation, v2's statistic. Needs the
                      profile's ``statistic="correlation"``.
    ``lag_scheme``    ``"random8"`` (default): v2's draws, the profile's
                      ``null_replicates`` lags per chromosome from
                      ``default_rng(seed + 977)``. ``"fixed_rows"``: the lags
                      in ``lag_rows`` (CpG rows), the same in every scan and
                      on every chromosome that can hold them.
    ``lag_rows``      the lags of ``"fixed_rows"``.
    ``null_type``     ``"permute"`` (v2: each CpG's values permuted across
                      samples). Other nulls are added in R3.
    ``chrom_padding`` ``"v2"`` (default): a chromosome's first and last
                      windows read rows of the neighbouring chromosomes, as
                      v2 does. ``"none"``: windows stop at the chromosome.
    ``storage``       ``"float32"`` (default) or ``"float64"``: the
                      precision the values are rounded to before any
                      arithmetic (all arithmetic is float64). uint8 codes
                      keep their own table's precision.
    ``chunk_rows``    rows per unit of threaded work. Execution only: no
                      result depends on it.
    ``memory_cap_gib`` the most memory the run's processes may be planned
                      to hold (default 48, the benchmark protocol's cap). It
                      is lowered to 0.9 x the cgroup limit and 0.75 x the
                      machine's memory. Execution only.
    ``exact_skips``   ``True`` (default): skip pair statistics that cannot
                      reach an output (see :mod:`eiger2.v3.engine`).
                      ``False`` computes them all; the results are the same.
    """

    s0: float = 0.0
    lag_scheme: str = "random8"
    lag_rows: tuple[int, ...] = ()
    null_type: str = "permute"
    chrom_padding: str = "v2"
    storage: str = "float32"
    chunk_rows: int = DEFAULT_CHUNK_ROWS
    exact_skips: bool = True
    memory_cap_gib: float = 48.0

    def validate(self) -> None:
        if isinstance(self.s0, bool) or not isinstance(self.s0, (int, float)):
            raise ValueError(f"s0 must be a number; got {self.s0!r}")
        if not math.isfinite(self.s0) or self.s0 < 0:
            raise ValueError(f"s0 must be finite and non-negative; got {self.s0}")
        if self.lag_scheme not in LAG_SCHEMES:
            raise ValueError(f"lag_scheme must be one of {LAG_SCHEMES}; got "
                             f"{self.lag_scheme!r}")
        if self.lag_scheme == "fixed_rows":
            if not self.lag_rows:
                raise ValueError("lag_scheme 'fixed_rows' needs lag_rows")
            for lag in self.lag_rows:
                if isinstance(lag, bool) or not isinstance(lag, int) or lag < 1:
                    raise ValueError("lag_rows must be positive integers; got "
                                     f"{self.lag_rows!r}")
        elif self.lag_rows:
            raise ValueError("lag_rows applies to lag_scheme 'fixed_rows' only")
        if self.null_type not in NULL_TYPES:
            raise ValueError(f"null_type must be one of {NULL_TYPES}; got "
                             f"{self.null_type!r}")
        if self.chrom_padding not in CHROM_PADDING:
            raise ValueError(f"chrom_padding must be one of {CHROM_PADDING}; "
                             f"got {self.chrom_padding!r}")
        if self.storage not in STORAGE:
            raise ValueError(f"storage must be one of {STORAGE}; got "
                             f"{self.storage!r}")
        if (isinstance(self.chunk_rows, bool)
                or not isinstance(self.chunk_rows, int) or self.chunk_rows < 1):
            raise ValueError("chunk_rows must be a positive integer; got "
                             f"{self.chunk_rows!r}")
        if not isinstance(self.exact_skips, bool):
            raise ValueError("exact_skips must be True or False")
        if (isinstance(self.memory_cap_gib, bool)
                or not isinstance(self.memory_cap_gib, (int, float))
                or not math.isfinite(self.memory_cap_gib)
                or self.memory_cap_gib <= 0):
            raise ValueError("memory_cap_gib must be a positive number; got "
                             f"{self.memory_cap_gib!r}")

    def is_v2_method(self) -> bool:
        """Whether the method settings are v2's (storage aside)."""

        return (self.s0 == 0 and self.lag_scheme == "random8"
                and self.null_type == "permute" and self.chrom_padding == "v2")

    def to_dict(self) -> dict:
        out = asdict(self)
        out["lag_rows"] = [int(v) for v in self.lag_rows]
        out["s0"] = float(self.s0)
        return out
