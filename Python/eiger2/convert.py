"""``.npy`` input for ``eiger2 call`` and the files ``eiger2 convert`` writes.

Parsing a large text matrix costs minutes and a full float64 copy on every
run. ``eiger2 convert`` parses it once, with exactly the reader that
``eiger2 call`` uses (``cli.load_inputs`` / ``cli.load_matrix_file``), and
saves the parsed values, so a later ``eiger2 call --betas X.npy`` analyses
the same float64 values bit for bit (V3-09). ``eiger2 convert --out X.npy``
writes:

``X.npy``            the matrix, C order, float64 (or float32 with
                     ``--storage-dtype float32``: ``astype(float32)`` of the
                     parsed values, as ``eiger2 call`` does in memory).
``X.samples.tsv``    one column, ``sample``: the names in column order.
``X.locations.tsv``  ``chr``, ``start``, ``end`` as ``eiger2 call``
                     standardises them.
``X.convert.json``   provenance: the source files and their SHA-256, shapes,
                     dtypes, and the SHA-256 of every file written.
``X.codes.npy``      with ``--codes``, and only when exact: uint8 codes,
``X.lut.npy``        and a 256-entry lookup table, ``lut[codes]`` equal to
                     ``X.npy`` bit for bit. Code 255 is NaN.

uint8 codes exist only when the matrix holds at most 255 distinct finite bit
patterns and the decoded table round-trips bit for bit (NaN included).
Continuous beta values do not qualify; 2-decimal values do.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

__all__ = [
    "CONVERT_FORMAT",
    "MAX_CODES",
    "NAN_CODE",
    "ConvertError",
    "build_codes",
    "convert_paths",
    "converted_from",
    "decode_codes",
    "load_npy_matrix",
    "read_samples",
    "write_samples",
]

CONVERT_FORMAT = "eiger.convert/1"
#: The code that decodes to NaN; codes 0..254 are the distinct finite values.
NAN_CODE = 255
MAX_CODES = 255
#: Bytes per block when encoding, decoding or checking codes.
_BLOCK_BYTES = 1 << 26
_BITS = {np.dtype(np.float64): np.uint64, np.dtype(np.float32): np.uint32}


class ConvertError(ValueError):
    """An input cannot be converted or a converted input cannot be read."""


def _block_rows(n_cols: int, itemsize: int) -> int:
    return max(1, _BLOCK_BYTES // max(1, n_cols * itemsize))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while chunk := handle.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


# --------------------------------------------------------------------------
# file names
# --------------------------------------------------------------------------


def _stem(path: Path) -> Path:
    """``X`` for ``X.npy`` or ``X.codes.npy``."""

    name = path.name
    for suffix in (".codes.npy", ".npy"):
        if name.lower().endswith(suffix):
            return path.with_name(name[: -len(suffix)])
    return path


def convert_paths(out: Path) -> dict[str, Path]:
    """Every file ``eiger2 convert --out X.npy`` may write, by role."""

    stem = _stem(Path(out))
    return {
        "matrix": stem.with_name(stem.name + ".npy"),
        "samples": stem.with_name(stem.name + ".samples.tsv"),
        "locations": stem.with_name(stem.name + ".locations.tsv"),
        "codes": stem.with_name(stem.name + ".codes.npy"),
        "lut": stem.with_name(stem.name + ".lut.npy"),
        "record": stem.with_name(stem.name + ".convert.json"),
    }


# --------------------------------------------------------------------------
# uint8 codes
# --------------------------------------------------------------------------


def build_codes(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray] | str:
    """uint8 codes and a 256-entry lookup table, or the reason there are none.

    Distinct values are distinct *bit patterns*, so ``-0.0`` and ``0.0`` get
    different codes. The table lists them in ascending value order (codes
    ``0..k-1``); every other entry, and code 255, is NaN. The result is
    returned only when ``lut[codes]`` reproduces ``matrix`` bit for bit.
    """

    dtype = matrix.dtype
    if dtype not in _BITS:
        return f"codes need a float64 or float32 matrix, not {dtype}"
    bits_type = _BITS[dtype]
    n_rows, n_cols = matrix.shape
    step = _block_rows(n_cols, dtype.itemsize)

    distinct = np.empty(0, dtype=bits_type)
    for start in range(0, n_rows, step):
        block = np.ascontiguousarray(matrix[start:start + step])
        finite = np.isfinite(block)
        distinct = np.union1d(distinct, np.unique(block.view(bits_type)[finite]))
        if distinct.size > MAX_CODES:
            return (f"more than {MAX_CODES} distinct finite values (at least "
                    f"{distinct.size}); uint8 codes would not be exact")

    values = distinct.view(dtype)
    order = np.argsort(values, kind="stable")
    lut = np.full(NAN_CODE + 1, np.nan, dtype=dtype)
    lut[: values.size] = values[order]
    code_of_rank = np.empty(values.size, dtype=np.uint8)
    code_of_rank[order] = np.arange(values.size, dtype=np.uint8)

    codes = np.empty((n_rows, n_cols), dtype=np.uint8)
    for start in range(0, n_rows, step):
        block = np.ascontiguousarray(matrix[start:start + step])
        bits = block.view(bits_type)
        finite = np.isfinite(block)
        out = np.full(block.shape, NAN_CODE, dtype=np.uint8)
        out[finite] = code_of_rank[np.searchsorted(distinct, bits[finite])]
        if not np.array_equal(lut[out].view(bits_type), bits):
            return ("the decoded table does not reproduce the matrix bit for "
                    "bit (a NaN with a non-standard bit pattern?)")
        codes[start:start + step] = out
    return codes, lut


def decode_codes(codes: np.ndarray, lut: np.ndarray, dtype) -> np.ndarray:
    """``lut.astype(dtype)[codes]``, in row blocks to bound the index temporary."""

    table = lut.astype(dtype)
    out = np.empty(codes.shape, dtype=table.dtype)
    step = _block_rows(codes.shape[1], 8)
    for start in range(0, codes.shape[0], step):
        np.take(table, codes[start:start + step], out=out[start:start + step])
    return out


# --------------------------------------------------------------------------
# sample lists
# --------------------------------------------------------------------------


def write_samples(path: Path, samples: list[str]) -> None:
    pd.DataFrame({"sample": list(samples)}).to_csv(path, sep="\t", index=False)


def read_samples(path: Path) -> list[str]:
    """Names from a TSV with a ``sample`` column (``eiger2 call --samples``)."""

    frame = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)
    if "sample" not in frame.columns:
        raise ConvertError(
            f"--samples {path} needs a header row with a 'sample' column (one "
            f"name per line, in the column order of --betas); columns found: "
            f"{list(frame.columns)}"
        )
    return [str(name) for name in frame["sample"]]


# --------------------------------------------------------------------------
# reading converted inputs
# --------------------------------------------------------------------------


def load_npy_matrix(
    path: Path, *, lut_path: Path | None = None, storage_dtype: str = "float64"
) -> np.ndarray:
    """The matrix of a ``.npy`` input, memory-mapped when it is float.

    * float64: returned as a read-only memory map.
    * float32: needs ``storage_dtype="float32"``. Analysing float32 values in
      float64 would differ from every text-input run, so it is refused.
    * uint8: codes; needs ``lut_path`` (``X.lut.npy``) and is decoded to
      ``storage_dtype``. A float32 table again needs float32 storage.
    """

    matrix = np.load(path, mmap_mode="r", allow_pickle=False)
    if matrix.ndim != 2:
        raise ConvertError(f"--betas {path} must hold a two-dimensional "
                           f"CpG-by-sample matrix, not shape {matrix.shape}")
    dtype = matrix.dtype
    if dtype == np.uint8:
        if lut_path is None:
            raise ConvertError(
                f"--betas {path} holds uint8 codes; pass their lookup table with "
                f"--lut (written by eiger2 convert --codes as X.lut.npy)"
            )
        lut = np.load(lut_path, allow_pickle=False)
        if lut.shape != (NAN_CODE + 1,) or lut.dtype not in _BITS:
            raise ConvertError(f"--lut {lut_path} must be a float64 or float32 "
                               f"array of {NAN_CODE + 1} values, not "
                               f"{lut.dtype} {lut.shape}")
        if not np.isnan(lut[NAN_CODE]):
            raise ConvertError(f"--lut {lut_path}: code {NAN_CODE} must decode "
                               f"to NaN")
        _check_precision(lut.dtype, storage_dtype, f"--lut {lut_path}")
        return decode_codes(matrix, lut, storage_dtype)
    if lut_path is not None:
        raise ConvertError(f"--lut applies to uint8 codes; --betas {path} holds "
                           f"{dtype}")
    if dtype not in _BITS:
        raise ConvertError(f"--betas {path} holds {dtype}; a .npy input must be "
                           f"float64, float32 or uint8 codes with --lut")
    _check_precision(dtype, storage_dtype, f"--betas {path}")
    return matrix


def _check_precision(dtype: np.dtype, storage_dtype: str, what: str) -> None:
    if dtype == np.float32 and storage_dtype != "float32":
        raise ConvertError(
            f"{what} holds float32 values; analysing them as float64 would not "
            f"match a run on the original values. Pass --storage-dtype float32 "
            f"(or convert again without --storage-dtype float32)"
        )


def converted_from(read: dict[Path, str]) -> dict | None:
    """Provenance of converted inputs, for ``inputs.converted_from``.

    ``read`` maps every input file that was read to its SHA-256. When one of
    them was written by ``eiger2 convert``, its ``X.convert.json`` names the
    source files; each input that the record describes is checked against the
    SHA-256 recorded at conversion (``verified``). ``None`` when there is no
    record (a ``.npy`` from elsewhere).
    """

    for path in read:
        record_path = convert_paths(path)["record"]
        if record_path.is_file():
            break
    else:
        return None
    try:
        record = json.loads(record_path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise ConvertError(f"{record_path} cannot be read: {exc}") from None
    if not isinstance(record, dict) or record.get("format") != CONVERT_FORMAT:
        raise ConvertError(f"{record_path} is not an eiger2 convert record")
    try:
        written = {Path(entry["file"]).name: entry["sha256"]
                   for entry in record.get("outputs", {}).values()}
        verified = {
            path.name: written[path.name] == digest
            for path, digest in read.items()
            if path.parent.resolve() == record_path.parent.resolve()
            and path.name in written
        }
        return {
            "record": {"path": str(record_path), "sha256": _sha256(record_path)},
            "source_files": record["source"]["files"],
            "storage_dtype": record["storage_dtype"],
            "verified": verified,
        }
    except (KeyError, TypeError, AttributeError, ValueError, OSError) as exc:
        # A damaged record is reported in the run manifest, never raised
        # (M7 item C18g).
        raise ConvertError(f"{record_path} is incomplete or malformed "
                           f"({type(exc).__name__}: {exc})") from None
