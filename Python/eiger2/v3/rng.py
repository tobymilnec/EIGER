"""The v3 engine's keyed random stream: Philox4x32-10, one stream per CpG row.

Stream layout ``eiger.v3.stream/1`` (a change to anything below changes
results and must bump :data:`STREAM_LAYOUT`):

* **Generator.** Philox4x32-10 (Salmon et al., "Parallel random numbers: as
  easy as 1, 2, 3", SC11; the Random123 library). One call maps a 64-bit key
  and a 128-bit counter to four 32-bit words. numpy's ``Philox`` is the
  4x64 variant and is a different generator.
* **Key** ``(k0, k1) = (permutation_seed, b)``. ``b`` is the permutation,
  from 1; ``b = 0`` (the observed scan) draws nothing. Both must lie in
  ``[0, 2**32)``; a seed outside that range is an error
  (:func:`check_seed`), never hashed or wrapped.
* **Counter** ``(c0, c1, c2, c3) = (call index, row in chromosome,
  chromosome key low word, chromosome key high word)``. The chromosome key is
  the first 8 bytes of SHA-256 of the chromosome's name (UTF-8), read as a
  little-endian 64-bit integer (:func:`chromosome_key`). The row index is the
  analysed row within its chromosome. The call index counts Philox calls for
  this row and permutation, from 0.
* **Words.** The words of call 0 are used in the order x0, x1, x2, x3, then
  those of call 1, and so on.
* **Bounded draw** in ``[0, s)``: Lemire's multiply-shift with rejection on
  one 32-bit word ``x``: ``m = x * s`` (64 bits), ``l = m mod 2**32``; if
  ``l < s`` and ``l < (2**32 - s) mod s`` the word is rejected and the next
  word is used; the result is ``m >> 32``.
* **Row permutation**, Fisher-Yates from the end: for ``i = n - 1`` down to
  1, ``j`` = a bounded draw in ``[0, i + 1)``, swap positions ``i`` and
  ``j``.

  - ``values_with_mask``: the ``n`` positions are the row's ``n`` samples
    (values and missing values move together).
  - ``mask_fixed``: the positions are the row's observed samples only, in
    column order; missing values stay where they are.

Every row's permutation therefore depends on ``(permutation_seed, b,
chromosome name, row in chromosome)`` and on nothing else: not on threads,
processing chunks, worker processes, or the other chromosomes in the run.

The kernels are integer-only and compiled with numba. :func:`philox4x32_10`
is a plain-Python reference of the generator, and :func:`selftest` checks the
compiled kernel against the Random123 known-answer vectors.
"""

from __future__ import annotations

import hashlib

import numpy as np

__all__ = [
    "GENERATOR",
    "KNOWN_ANSWERS",
    "KNOWN_ANSWER_SOURCE",
    "SEED_LIMIT",
    "STREAM_LAYOUT",
    "check_seed",
    "chromosome_key",
    "chromosome_keys",
    "permutation_reference",
    "philox4x32_10",
    "selftest",
    "stream_description",
]

GENERATOR = "philox4x32-10"
STREAM_LAYOUT = "eiger.v3.stream/1"
#: Seeds and permutation numbers must be below this (they are key words).
SEED_LIMIT = 2 ** 32

#: The ``philox4x32 10`` lines of Random123's ``tests/kat_vectors``:
#: (counter words, key words, expected output words).
KNOWN_ANSWERS = (
    ((0x00000000, 0x00000000, 0x00000000, 0x00000000),
     (0x00000000, 0x00000000),
     (0x6627E8D5, 0xE169C58D, 0xBC57AC4C, 0x9B00DBD8)),
    ((0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF),
     (0xFFFFFFFF, 0xFFFFFFFF),
     (0x408F276D, 0x41C83B0E, 0xA20BC7C6, 0x6D5451FD)),
    ((0x243F6A88, 0x85A308D3, 0x13198A2E, 0x03707344),
     (0xA4093822, 0x299F31D0),
     (0xD16CFE09, 0x94FDCCEB, 0x5001E420, 0x24126EA1)),
)
KNOWN_ANSWER_SOURCE = (
    "Random123 (D. E. Shaw Research), tests/kat_vectors, lines "
    "'philox4x32 10'; github.com/DEShawResearch/random123 at commit "
    "9545ff6413f258be2f04c1d319d99aaef7521150 (2021-11-30); file sha256 "
    "aab5ebabf40003f63d6d87b24cbd2c8a02652e00cf8bad64226fd50586929183"
)

_M0 = 0xD2511F53
_M1 = 0xCD9E8D57
_W0 = 0x9E3779B9
_W1 = 0xBB67AE85
_MASK32 = 0xFFFFFFFF


# --------------------------------------------------------------------------
# plain-Python reference (arbitrary-precision integers; used by tests and by
# the self-test, never by a scan)
# --------------------------------------------------------------------------


def philox4x32_10(counter, key) -> tuple[int, int, int, int]:
    """Philox4x32-10 of four counter words and two key words (reference)."""

    c0, c1, c2, c3 = (int(v) & _MASK32 for v in counter)
    k0, k1 = (int(v) & _MASK32 for v in key)
    for r in range(10):
        if r:
            k0 = (k0 + _W0) & _MASK32
            k1 = (k1 + _W1) & _MASK32
        p0 = _M0 * c0
        p1 = _M1 * c2
        c0, c1, c2, c3 = ((p1 >> 32) ^ c1 ^ k0, p1 & _MASK32,
                          (p0 >> 32) ^ c3 ^ k1, p0 & _MASK32)
    return c0, c1, c2, c3


def permutation_reference(n: int, seed: int, b: int, row: int,
                          key: int) -> list[int]:
    """The Fisher-Yates permutation of ``n`` positions for one row, in plain
    Python: ``out[p]`` is the original position of the value that ends at
    position ``p``. The reference the compiled shuffle is tested against."""

    words: list[int] = []
    call = 0

    def word() -> int:
        nonlocal call
        if not words:
            words.extend(philox4x32_10(
                (call, row, key & _MASK32, (key >> 32) & _MASK32), (seed, b)))
            call += 1
        return words.pop(0)

    order = list(range(n))
    for i in range(n - 1, 0, -1):
        s = i + 1
        m = word() * s
        low = m & _MASK32
        if low < s:
            threshold = (SEED_LIMIT - s) % s
            while low < threshold:
                m = word() * s
                low = m & _MASK32
        j = m >> 32
        order[i], order[j] = order[j], order[i]
    return order


# --------------------------------------------------------------------------
# keys
# --------------------------------------------------------------------------


def check_seed(permutation_seed, n_permutations: int = 0) -> int:
    """``permutation_seed`` as an int in ``[0, 2**32)``, or ``ValueError``.

    The seed is one word of the Philox key, so it is not hashed, folded or
    wrapped: a value that does not fit is refused before any work starts.
    """

    if isinstance(permutation_seed, (bool, np.bool_)) or not isinstance(
        permutation_seed, (int, np.integer)
    ):
        raise ValueError("permutation_seed must be an integer; got "
                         f"{permutation_seed!r}")
    seed = int(permutation_seed)
    if not 0 <= seed < SEED_LIMIT:
        raise ValueError(
            f"the v3 engine needs 0 <= permutation_seed < 2**32 (the seed is "
            f"one word of the {GENERATOR} key and is never hashed or "
            f"wrapped); got {seed}"
        )
    if not 0 <= int(n_permutations) < SEED_LIMIT:
        raise ValueError("the number of permutations must be below 2**32")
    return seed


def chromosome_key(name: str) -> int:
    """The 64-bit key of a chromosome name: the first 8 bytes of SHA-256 of
    its UTF-8 text, little-endian."""

    digest = hashlib.sha256(str(name).encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little")


def chromosome_keys(names) -> np.ndarray:
    """Keys of ``names`` as uint64; refuses two names with the same key."""

    keys = [chromosome_key(name) for name in names]
    if len(set(keys)) != len(keys):
        seen: dict[int, str] = {}
        for name, key in zip(names, keys, strict=True):
            if key in seen and seen[key] != name:
                raise ValueError(
                    f"chromosomes {seen[key]!r} and {name!r} have the same "
                    "64-bit stream key; rename one of them"
                )
            if key in seen:
                raise ValueError(f"chromosome {name!r} appears in two "
                                 "separate row blocks")
            seen[key] = name
    return np.asarray(keys, dtype=np.uint64)


def stream_description() -> dict:
    """The manifest's description of the stream (``reproducibility.rng``)."""

    return {
        "generator": GENERATOR,
        "stream_layout": STREAM_LAYOUT,
        "key": "(permutation_seed, b); b = 1..B, 0 is the observed scan",
        "counter": "(call index, row in chromosome, chromosome key low 32 "
                   "bits, high 32 bits); chromosome key = first 8 bytes "
                   "(little-endian) of SHA-256 of the chromosome name",
        "row_index": "row within its chromosome in the analysed matrix (after "
                     "the canonical sort and any min_sample_fraction filter)",
        "permutation": "Fisher-Yates from the last position; bounded draws by "
                       "Lemire's multiply-shift with rejection on 32-bit words",
        "seed_rule": "0 <= permutation_seed < 2**32, else an error (no "
                     "hashing or wrap-around)",
        "known_answer_source": KNOWN_ANSWER_SOURCE,
    }


# --------------------------------------------------------------------------
# compiled kernels (imported lazily: ``import eiger2.v3.rng`` needs no numba)
# --------------------------------------------------------------------------

_KERNELS: dict = {}


def kernels() -> dict:
    """The compiled stream kernels (:mod:`eiger2.v3._v3kernels`), imported on
    first use."""

    if not _KERNELS:
        from . import _v3kernels

        _KERNELS.update(philox=_v3kernels.philox,
                        shuffle_positions=_v3kernels.shuffle_positions,
                        philox_table=_v3kernels.philox_table)
    return _KERNELS


def selftest() -> dict:
    """The compiled generator against the Random123 known-answer vectors and
    against the plain-Python reference; ``status`` is ``"passed"``,
    ``"failed"`` or ``"inconclusive"`` (never "passed" on a degenerate
    check: the vectors must include a nonzero counter, a nonzero key and a
    nonzero output, and the compiled shuffle must move something)."""

    try:
        k = kernels()
    except Exception as exc:  # noqa: BLE001 - numba missing or broken
        return {"status": "inconclusive",
                "reason": f"kernels unavailable ({type(exc).__name__}: {exc})"}
    counters = np.array([c for c, _k, _o in KNOWN_ANSWERS], dtype=np.uint64)
    keys = np.array([k_ for _c, k_, _o in KNOWN_ANSWERS], dtype=np.uint64)
    expected = np.array([o for _c, _k, o in KNOWN_ANSWERS], dtype=np.uint64)
    if not (counters.any() and keys.any() and expected.any()
            and len({tuple(row) for row in expected.tolist()}) > 1):
        return {"status": "inconclusive",
                "reason": "the known-answer vectors are degenerate"}
    out = np.zeros_like(expected)
    k["philox_table"](counters, keys, out)
    if not np.array_equal(out, expected):
        return {"status": "failed",
                "reason": "the compiled Philox4x32-10 does not reproduce the "
                          "Random123 known-answer vectors"}
    for c, key, o in KNOWN_ANSWERS:
        if philox4x32_10(c, key) != o:
            return {"status": "failed",
                    "reason": "the Python reference does not reproduce the "
                              "Random123 known-answer vectors"}
    # The shuffle against the Python reference, on rows that must move.
    moved = False
    for n, seed, b, row, name in ((2, 1, 1, 0, "chr1"), (13, 1, 1, 5, "chr21"),
                                  (129, 4_000_000_000, 99, 2_277_118, "chrX"),
                                  (374, 5, 7, 123_456, "contig_Un")):
        key = chromosome_key(name)
        positions = np.arange(n, dtype=np.int64)
        k["shuffle_positions"](positions, n, np.uint64(seed), np.uint64(b),
                               np.uint64(row), np.uint64(key & _MASK32),
                               np.uint64(key >> 32))
        if positions.tolist() != permutation_reference(n, seed, b, row, key):
            return {"status": "failed",
                    "reason": f"the compiled shuffle differs from the Python "
                              f"reference at n = {n}"}
        if sorted(positions.tolist()) != list(range(n)):
            return {"status": "failed",
                    "reason": "the compiled shuffle is not a permutation"}
        moved = moved or bool(np.any(positions != np.arange(n)))
    if not moved:
        return {"status": "inconclusive",
                "reason": "no test row was moved by the shuffle"}
    return {"status": "passed", "reason": "",
            "known_answer_vectors": len(KNOWN_ANSWERS)}
