"""The lag-null quantile from an exact top-K buffer.

``np.quantile(x, q)`` with the default linear method needs two order
statistics of the ``N`` finite values: those at 0-based ascending ranks
``i = floor((N - 1) * q)`` and ``i + 1``. For ``q`` near 1 they are among the
largest ``N - i`` values, and ``N - floor((N - 1) * q)`` does not decrease
with ``N``. So a buffer of the ``K`` largest values seen, with ``K`` set from
an upper bound on ``N``, holds both, and the pooled null values (up to 1.7 GB
per scan at genome scale) never have to exist.

:class:`TopK` selects values and does no arithmetic on them until
:meth:`TopK.quantile`, which repeats numpy's own interpolation once, in
Python floats. The result equals ``np.quantile`` bit for bit (tested), with
one exception that changes no comparison: when the two order statistics are
zeros of both signs, which sign comes out is as undefined here as it is in
numpy (``-0.0 == 0.0``, so no sort orders them).
"""

from __future__ import annotations

import math

import numpy as np

__all__ = ["TopK", "buffer_size", "spare_capacity"]

#: Room kept beyond ``K`` so that compaction (a partial sort) is rare.
MIN_SPARE = 65_536

#: Extra ranks kept beyond the computed need (a guard against any one-off
#: disagreement between this module's and numpy's rank arithmetic).
MARGIN = 4


def buffer_size(n_bound: int, q: float) -> int:
    """How many of the largest values must be kept when at most ``n_bound``
    values will be offered."""

    n_bound = int(n_bound)
    if n_bound <= 0:
        return 1
    need = n_bound - math.floor((n_bound - 1) * q)
    return int(min(n_bound, need + MARGIN))


def spare_capacity(k: int) -> int:
    """Values a :class:`TopK` holds between compactions."""

    return max(2 * k, k + MIN_SPARE)


class TopK:
    """The ``K`` largest of the values offered, and how many were offered.

    ``cutoff`` is a value below which nothing can be among the ``K`` largest
    any more; a caller may drop values ``<= cutoff`` before offering them,
    provided it still reports how many finite values it saw
    (:meth:`add`'s ``n_finite``). Which values survive depends on the order
    of the offers; the ``K`` largest do not.
    """

    def __init__(self, n_bound: int, q: float) -> None:
        if not 0.0 < q < 1.0:
            raise ValueError("q must lie in (0, 1)")
        self.q = float(q)
        self.n_bound = int(n_bound)
        self.k = buffer_size(n_bound, q)
        self.capacity = spare_capacity(self.k)
        self.buffer = np.empty(self.capacity, dtype=np.float64)
        self.size = 0
        self.n = 0
        self.cutoff = -math.inf

    def _compact(self) -> None:
        if self.size <= self.k:
            return
        held = self.buffer[: self.size]
        top = np.partition(held, self.size - self.k)[self.size - self.k:]
        self.buffer[: self.k] = top
        self.size = self.k
        self.cutoff = float(top.min())

    def add(self, values: np.ndarray, n_finite: int | None = None) -> None:
        """Offer finite ``values``. ``n_finite`` is the number of finite
        values they stand for (default: their own number), when the caller
        has already dropped some at or below :attr:`cutoff`."""

        values = np.asarray(values, dtype=np.float64)
        self.n += int(values.size if n_finite is None else n_finite)
        if self.n > self.n_bound:
            raise RuntimeError(
                f"top-K buffer: {self.n} values offered, more than the bound "
                f"{self.n_bound} it was sized for"
            )
        start = 0
        while start < values.size:
            room = self.capacity - self.size
            if room == 0:
                self._compact()
                room = self.capacity - self.size
            piece = values[start:start + room]
            start += piece.size
            if self.cutoff > -math.inf:
                piece = piece[piece > self.cutoff]
            self.buffer[self.size:self.size + piece.size] = piece
            self.size += piece.size

    def quantile(self) -> float:
        """``np.quantile(all finite values offered, q)``."""

        n = self.n
        if n == 0:
            raise ValueError("no finite value was offered")
        held = np.sort(self.buffer[: self.size])
        first_rank = n - held.size          # ascending rank of held[0]
        virtual = (n - 1) * self.q
        if virtual >= n - 1:
            return float(held[-1])
        previous = math.floor(virtual)
        gamma = virtual - previous
        if previous < first_rank:
            raise RuntimeError(
                "top-K buffer: the quantile needs rank "
                f"{previous} but only ranks from {first_rank} are held"
            )
        a = float(held[previous - first_rank])
        b = float(held[previous + 1 - first_rank])
        diff = b - a
        # numpy's _lerp
        if gamma >= 0.5:
            return b - diff * (1 - gamma)
        return a + diff * gamma
