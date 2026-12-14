"""The v3 engine's input storage: float matrices and uint8 codes, never
expanded.

v2's ``convert.load_npy_matrix`` decodes a coded matrix into a full float
matrix before the run. The engine keeps the codes memory-mapped and decodes
them inside its kernels through the 256-entry table, so a coded genome costs
one byte per value on disk and in the permuted buffer.

A coded input is accepted only when it has the layout ``eiger2 convert
--codes`` writes (``convert.build_codes``): the table's first ``k`` entries
finite, every other entry NaN, and every code either below ``k`` or 255.
For such a file the engine decodes exactly the values v2 decodes
(``lut.astype(storage)[codes]``).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..convert import NAN_CODE, ConvertError

__all__ = ["CodedMatrix", "StoredRows", "load_matrix", "storage_lut"]

_FLOATS = (np.dtype(np.float64), np.dtype(np.float32))
#: Bytes of codes examined at a time by the code-range check.
_CHECK_BLOCK_BYTES = 1 << 26


def _check_precision(dtype: np.dtype, storage: str, what: str) -> None:
    """v2's rule: float32 values are never analysed as float64."""

    if np.dtype(dtype) == np.float32 and storage != "float32":
        raise ConvertError(
            f"{what} holds float32 values; analysing them as float64 would "
            f"not match a run on the original values. Use float32 storage"
        )


def storage_lut(lut: np.ndarray, storage: str) -> np.ndarray:
    """The table the kernels read: ``lut.astype(storage)`` as float64, so
    that ``table[code]`` is the value v2's ``decode_codes`` gives."""

    return np.ascontiguousarray(lut.astype(np.dtype(storage)), dtype=np.float64)


class CodedMatrix:
    """uint8 codes with their lookup table (not decoded).

    ``codes`` is the ``(n_cpg, n_samples)`` uint8 array (usually a read-only
    memory map), ``lut`` the 256-entry float table, ``k`` the number of
    finite entries. The constructor checks the table's layout; the codes'
    range is checked by :meth:`check_codes` (one pass over the matrix).
    """

    is_coded = True

    def __init__(self, codes: np.ndarray, lut: np.ndarray, *,
                 what: str = "the lookup table") -> None:
        if codes.ndim != 2 or codes.dtype != np.uint8:
            raise ConvertError("coded input must be a two-dimensional uint8 "
                               f"matrix, not {codes.dtype} {codes.shape}")
        lut = np.asarray(lut)
        if lut.shape != (NAN_CODE + 1,) or lut.dtype not in _FLOATS:
            raise ConvertError(f"{what} must be a float64 or float32 array of "
                               f"{NAN_CODE + 1} values, not {lut.dtype} "
                               f"{lut.shape}")
        if not np.isnan(lut[NAN_CODE]):
            raise ConvertError(f"{what}: code {NAN_CODE} must decode to NaN")
        finite = np.isfinite(lut)
        k = int(finite.sum())
        if not finite[:k].all() or not np.isnan(lut[k:]).all():
            raise ConvertError(
                f"{what} does not have the layout eiger2 convert --codes "
                f"writes: its first k entries finite and every later entry "
                f"NaN (an infinite entry, or a finite entry after a NaN, is "
                f"refused)"
            )
        self.codes = codes
        self.lut = lut
        self.k = k
        self.shape = tuple(codes.shape)
        self.ndim = 2
        self.dtype = codes.dtype
        self._checked = False
        self._checked_k = None

    def check_codes(self) -> None:
        """Every code must be below ``k`` or equal to 255. v2 would decode
        any other code to NaN without a word; the engine refuses it (the
        loader and the engine both call this). One pass over the matrix."""

        n_rows, n_cols = self.shape
        step = max(1, _CHECK_BLOCK_BYTES // max(1, n_cols))
        seen = np.zeros(NAN_CODE + 1, dtype=np.int64)
        for start in range(0, n_rows, step):
            block = np.asarray(self.codes[start:start + step])
            seen += np.bincount(block.ravel(), minlength=NAN_CODE + 1)
        bad = np.flatnonzero(seen[self.k:NAN_CODE]) + self.k
        if bad.size:
            raise ConvertError(
                f"the coded matrix uses code(s) {bad[:8].tolist()} that the "
                f"lookup table does not define (it defines codes 0..{self.k - 1} "
                f"and {NAN_CODE} for missing)"
            )
        self._checked = True
        self._checked_k = self.k

    def take_rows(self, index: np.ndarray) -> CodedMatrix:
        out = CodedMatrix.__new__(CodedMatrix)
        out.codes = np.ascontiguousarray(self.codes[index])
        out.lut, out.k = self.lut, self.k
        out.shape, out.ndim, out.dtype = tuple(out.codes.shape), 2, self.dtype
        out._checked, out._checked_k = self._checked, self._checked_k
        return out


class StoredRows:
    """Rows of the analysed matrix as the engine's values, for code that
    wants float arrays (the axis annotations).

    ``rows[a:b]`` and ``rows[::step]`` return float arrays in the storage
    dtype: decoded through the table for codes, rounded to the storage dtype
    for floats. Nothing is decoded until it is asked for. ``decodes_rows``
    tells :func:`eiger2.axis.annotate_axes` not to convert the whole object.
    """

    decodes_rows = True
    ndim = 2

    def __init__(self, source, storage: str) -> None:
        self.source = source
        self.storage = np.dtype(storage)
        self.shape = tuple(source.shape)
        self.dtype = self.storage
        self._table = (source.lut.astype(self.storage)
                       if getattr(source, "is_coded", False) else None)

    def __len__(self) -> int:
        return self.shape[0]

    def __getitem__(self, key) -> np.ndarray:
        if not isinstance(key, slice):
            raise TypeError("StoredRows supports row slices only")
        if self._table is not None:
            return self._table[np.asarray(self.source.codes[key])]
        return np.asarray(self.source[key]).astype(self.storage, copy=False)


def load_matrix(path, *, lut_path=None, storage: str = "float32"):
    """A ``.npy`` input for the engine: a read-only float memory map, or a
    :class:`CodedMatrix` (codes memory-mapped, range checked).

    The precision rule is v2's: float32 values (a float32 matrix, or a
    float32 table) need float32 storage.
    """

    path = Path(path)
    matrix = np.load(path, mmap_mode="r", allow_pickle=False)
    if matrix.ndim != 2:
        raise ConvertError(f"--betas {path} must hold a two-dimensional "
                           f"CpG-by-sample matrix, not shape {matrix.shape}")
    if matrix.dtype == np.uint8:
        if lut_path is None:
            raise ConvertError(
                f"--betas {path} holds uint8 codes; pass their lookup table "
                f"with --lut (written by eiger2 convert --codes as X.lut.npy)"
            )
        lut = np.load(lut_path, allow_pickle=False)
        coded = CodedMatrix(matrix, lut, what=f"--lut {lut_path}")
        _check_precision(lut.dtype, storage, f"--lut {lut_path}")
        coded.check_codes()
        return coded
    if lut_path is not None:
        raise ConvertError(f"--lut applies to uint8 codes; --betas {path} "
                           f"holds {matrix.dtype}")
    if matrix.dtype not in _FLOATS:
        raise ConvertError(f"--betas {path} holds {matrix.dtype}; a .npy input "
                           f"must be float64, float32 or uint8 codes with --lut")
    _check_precision(matrix.dtype, storage, f"--betas {path}")
    return matrix
