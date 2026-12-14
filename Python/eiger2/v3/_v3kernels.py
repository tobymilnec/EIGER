"""numba kernels of the v3 engine. Imported lazily, by the engine only.

Arithmetic rules, which the tests hold the kernels to:

* Every kernel is compiled with ``fastmath=False``: no reassociation and no
  fused multiply-add.
* A pair statistic is computed with the floating-point operations of v2's
  ``core._pair_statistic_numpy`` in the same order (numpy's pairwise
  summation, replayed from :func:`eiger2.fastpath.pairwise_plan`), on the
  float64 centred values ``x - mean``. Given the same stored values and the
  same row means the pair statistics are therefore v2's, bit for bit; only
  the window means are summed in a different order (directly, not as
  prefix-sum differences). The means are the run's (computed from the
  stored rows, once), also in permuted scans; see :mod:`eiger2.v3.engine`.
* No floating-point result is reduced across threads. A thread computes
  whole output elements; threads share work by output index only. So the
  results do not depend on the thread count or on ``chunk``.

Rows are read through :func:`_decode`: a float value is converted to
float64, a uint8 code is looked up in the 256-entry table. A row is centred
on the fly (``decode(x) - mean``) into thread-local scratch, never into a
second copy of the matrix.
"""

from __future__ import annotations

import math

import numba as nb
import numpy as np
from llvmlite import ir
from numba import types
from numba.core import cgutils
from numba.extending import intrinsic, overload

from .._kernels import _leaf_dot, _leaf_sum, pw_dot, pw_sum

_JIT = {"fastmath": False, "cache": True, "nogil": True,
        "error_model": "numpy"}
_JIT_INLINE = {**_JIT, "inline": "always"}
_JIT_PARALLEL = {**_JIT, "parallel": True}

_DBL_MAX = np.finfo(np.float64).max
#: Centred left rows held at a time by the scan kernel (bytes; no result
#: depends on it).
LEFT_BLOCK_BYTES = 65_536

# --------------------------------------------------------------------------
# Philox4x32-10 and the row shuffle (layout: eiger2.v3.rng)
# --------------------------------------------------------------------------

_M0 = np.uint64(0xD2511F53)
_M1 = np.uint64(0xCD9E8D57)
_W0 = np.uint64(0x9E3779B9)
_W1 = np.uint64(0xBB67AE85)
_MASK = np.uint64(0xFFFFFFFF)
_S32 = np.uint64(32)
_TWO32 = np.uint64(2 ** 32)
_ZERO = np.uint64(0)
_ONE = np.uint64(1)


@nb.njit(nb.types.UniTuple(nb.uint64, 4)(
    nb.uint64, nb.uint64, nb.uint64, nb.uint64, nb.uint64, nb.uint64), **_JIT)
def philox(c0, c1, c2, c3, k0, k1):
    """Philox4x32-10: four 32-bit output words (held in uint64)."""

    for r in range(10):
        if r > 0:
            k0 = (k0 + _W0) & _MASK
            k1 = (k1 + _W1) & _MASK
        p0 = _M0 * c0
        p1 = _M1 * c2
        n0 = (p1 >> _S32) ^ c1 ^ k0
        n1 = p1 & _MASK
        n2 = (p0 >> _S32) ^ c3 ^ k1
        n3 = p0 & _MASK
        c0, c1, c2, c3 = n0, n1, n2, n3
    return c0, c1, c2, c3


@nb.njit(**_JIT)
def philox_table(counters, keys, out):
    """``out[r] = philox(counters[r], keys[r])`` (tests and the self-test)."""

    for r in range(counters.shape[0]):
        a, b, c, d = philox(counters[r, 0], counters[r, 1], counters[r, 2],
                            counters[r, 3], keys[r, 0], keys[r, 1])
        out[r, 0] = a
        out[r, 1] = b
        out[r, 2] = c
        out[r, 3] = d


@nb.njit(**_JIT)
def _shuffle(positions, count, seed, b, row, key_lo, key_hi):
    """Fisher-Yates over ``positions[:count]``, in place, with the stream of
    ``(seed, b)`` and ``(row, key)``; see :mod:`eiger2.v3.rng`. Compiled for
    whatever one-dimensional array it is given: the swaps do not depend on
    what is swapped, so shuffling a row's values gives the row that
    shuffling its positions and reading the values through them would."""

    call = _ZERO
    have = 0
    x0 = _ZERO
    x1 = _ZERO
    x2 = _ZERO
    x3 = _ZERO
    i = count - 1
    while i > 0:
        s = np.uint64(i + 1)
        if have == 0:
            x0, x1, x2, x3 = philox(call, row, key_lo, key_hi, seed, b)
            call += _ONE
            have = 4
        if have == 4:
            x = x0
        elif have == 3:
            x = x1
        elif have == 2:
            x = x2
        else:
            x = x3
        have -= 1
        m = x * s
        low = m & _MASK
        if low < s:
            threshold = (_TWO32 - s) % s
            while low < threshold:
                if have == 0:
                    x0, x1, x2, x3 = philox(call, row, key_lo, key_hi, seed, b)
                    call += _ONE
                    have = 4
                if have == 4:
                    x = x0
                elif have == 3:
                    x = x1
                elif have == 2:
                    x = x2
                else:
                    x = x3
                have -= 1
                m = x * s
                low = m & _MASK
        j = np.int64(m >> _S32)
        t = positions[i]
        positions[i] = positions[j]
        positions[j] = t
        i -= 1


@nb.njit(nb.void(nb.int64[::1], nb.int64, nb.uint64, nb.uint64, nb.uint64,
                 nb.uint64, nb.uint64), **_JIT)
def shuffle_positions(positions, count, seed, b, row, key_lo, key_hi):
    """:func:`_shuffle` of an array of positions (the stream's reference
    form; tests compare it with the pure-Python stream)."""

    _shuffle(positions, count, seed, b, row, key_lo, key_hi)


# --------------------------------------------------------------------------
# reading stored values
# --------------------------------------------------------------------------


def _decode(value, lut):  # pragma: no cover - replaced by the overload
    raise NotImplementedError


@overload(_decode, inline="always")
def _decode_overload(value, lut):
    if isinstance(value, types.Integer):
        return lambda value, lut: lut[value]
    return lambda value, lut: np.float64(value)


@nb.njit(**_JIT_INLINE)
def _centre_row(W, i, mean, lut, out):
    """``out[k] = decode(W[i, k]) - mean``. Nothing else happens in the
    loop, so the compiler may widen and subtract several values at a time
    (the callers know from ``s1`` whether the row is fully observed)."""

    for k in range(W.shape[1]):
        out[k] = _decode(W[i, k], lut) - mean


# --------------------------------------------------------------------------
# per-row moments (once per run)
# --------------------------------------------------------------------------


@nb.njit(**_JIT)
def _moments_rows(src, lo, hi, lut, round32, n_obs, mean, s1, var,
                  plan_lo, plan_n, plan_ops):
    n = src.shape[1]
    buf = np.empty(n)
    res = np.empty(n)
    stack = np.empty(max(plan_ops.shape[0], 1))
    safe_full = float(n) if n > 0 else 1.0
    denominator_full = float(n - 1) if n > 1 else np.nan
    low = np.inf
    high = -np.inf
    for i in range(lo, hi):
        count = 0
        for k in range(n):
            v = _decode(src[i, k], lut)
            if v < low:                       # false for NaN; true for -inf
                low = v
            if v > high:                      # the range is that of the input,
                high = v                      # before any rounding (as v2)
            if round32:
                v = np.float64(np.float32(v))
            res[k] = v
            if math.isfinite(v):
                buf[k] = v
                count += 1
            else:
                buf[k] = 0.0
        total = pw_sum(buf, plan_lo, plan_n, plan_ops, stack)
        m = total / count if count > 0 else np.nan
        if not math.isfinite(m):
            m = 0.0
        full = True
        for k in range(n):
            r = res[k] - m
            res[k] = r
            if not math.isfinite(r):
                full = False
        n_obs[i] = count
        mean[i] = m
        if full:
            a = pw_sum(res, plan_lo, plan_n, plan_ops, stack)
            b = pw_dot(res, res, plan_lo, plan_n, plan_ops, stack)
            s1[i] = a
            var[i] = (b - a * a / safe_full) / denominator_full
        else:
            s1[i] = np.nan
            var[i] = np.nan
    return low, high


@nb.njit(**_JIT_PARALLEL)
def row_moments(src, lut, round32, n_obs, mean, s1, var,
                plan_lo, plan_n, plan_ops, chunk, lows, highs):
    """Per row of ``src``: the observed count, v2's mean (``centre_cpgs``),
    and for a fully observed row ``s1 = sum(r)`` and the variance
    ``(sum(r * r) - s1 * s1 / n) / (n - 1)`` of the centred values ``r``, in
    numpy's summation order. ``s1`` and ``var`` are NaN for any other row:
    ``isnan(s1)`` is the engine's "not fully observed" flag. ``round32``
    rounds each value to float32 first (float64 input, float32 storage).
    ``lows``/``highs`` receive each chunk's smallest and largest value that
    is not NaN (an infinite value is reported, so the range check refuses
    it; after that check "finite" and "not NaN" are the same thing)."""

    n_rows = src.shape[0]
    n_chunks = (n_rows + chunk - 1) // chunk
    for c in nb.prange(n_chunks):
        lo = c * chunk
        hi = min(lo + chunk, n_rows)
        a, b = _moments_rows(src, lo, hi, lut, round32, n_obs, mean, s1, var,
                             plan_lo, plan_n, plan_ops)
        lows[c] = a
        highs[c] = b


# --------------------------------------------------------------------------
# the permuted buffer
# --------------------------------------------------------------------------


@nb.njit(**_JIT)
def _fill_rows(src, g_lo, out, i_lo, i_hi, lut, mask_fixed, seed, b,
               block_starts, keys_lo, keys_hi):
    n = src.shape[1]
    observed = np.empty(n, dtype=np.int64)
    held = np.empty(n, dtype=out.dtype)
    block = np.searchsorted(block_starts, g_lo + i_lo, side="right") - 1
    for i in range(i_lo, i_hi):
        g = g_lo + i
        while g >= block_starts[block + 1]:
            block += 1
        row = np.uint64(g - block_starts[block])
        target = out[i]
        # The row is copied (converted to the buffer's dtype) and its values
        # are swapped where they lie: no table of positions, no gather.
        count = n
        if mask_fixed:
            count = 0
            for k in range(n):
                target[k] = src[g, k]
                if math.isfinite(_decode(src[g, k], lut)):
                    observed[count] = k
                    count += 1
        else:
            for k in range(n):
                target[k] = src[g, k]
        if count == n:
            # every sample observed: the two mask modes are the same shuffle
            _shuffle(target, n, seed, b, row, keys_lo[block], keys_hi[block])
        else:
            # mask_fixed with gaps: the observed values among themselves
            for t in range(count):
                held[t] = target[observed[t]]
            _shuffle(held, count, seed, b, row, keys_lo[block], keys_hi[block])
            for t in range(count):
                target[observed[t]] = held[t]


@nb.njit(**_JIT_PARALLEL)
def fill_permuted(src, g_lo, out, n_rows, lut, mask_fixed, seed, b,
                  block_starts, keys_lo, keys_hi, chunk):
    """``out[i] =`` row ``g_lo + i`` of ``src`` with its samples permuted by
    the keyed stream, for ``i < n_rows``. ``block_starts`` holds the first
    row of every chromosome block and, last, the number of rows; a row is
    keyed by its own block and its index within it, so a padding row from a
    neighbouring chromosome gets that chromosome's permutation. Assignment
    converts to ``out``'s dtype (the storage dtype)."""

    n_chunks = (n_rows + chunk - 1) // chunk
    for c in nb.prange(n_chunks):
        lo = c * chunk
        hi = min(lo + chunk, n_rows)
        _fill_rows(src, g_lo, out, lo, hi, lut, mask_fixed, seed, b,
                   block_starts, keys_lo, keys_hi)


# --------------------------------------------------------------------------
# the pair statistic
# --------------------------------------------------------------------------


# -- explicit 8-lane vector code ------------------------------------------------
#
# numpy's pairwise sum adds a block of up to 128 values with eight running
# sums r0..r7 (element i goes to r[i % 8]) and combines them as
# ((r0 + r1) + (r2 + r3)) + ((r4 + r5) + (r6 + r7)). The eight sums are
# independent, so one <8 x double> register holds them and every operation
# below is the same IEEE operation on the same operands as the scalar code:
# the results are bit-identical (tested against the numpy reference). LLVM
# does not find this form by itself (its SLP vectoriser is off in numba), so
# it is written out. No fast-math flag is set on any instruction, so nothing
# is reassociated or fused.

_V8 = ir.VectorType(ir.DoubleType(), 8)
_I32 = ir.IntType(32)
_I64 = ir.IntType(64)


def _is_c_array(ty, ndims, dtypes):
    return (isinstance(ty, types.Array) and ty.ndim in ndims
            and ty.layout == "C" and ty.dtype in dtypes)


def _element_pointer(context, builder, array_type, array, index):
    data = context.make_array(array_type)(context, builder, array).data
    return builder.gep(data, [index])


def _load8(builder, pointer, dtype):
    """Eight consecutive values at ``pointer`` as ``<8 x double>``."""

    if dtype == types.float32:
        vector = ir.VectorType(ir.FloatType(), 8)
        value = builder.load(builder.bitcast(pointer, ir.PointerType(vector)),
                             align=4)
        return builder.fpext(value, _V8)
    return builder.load(builder.bitcast(pointer, ir.PointerType(_V8)), align=8)


def _splat(builder, value):
    undefined = ir.Constant(_V8, ir.Undefined)
    first = builder.insert_element(undefined, value, ir.Constant(_I32, 0))
    return builder.shuffle_vector(first, undefined,
                                  ir.Constant(ir.VectorType(_I32, 8), None))


def _reduce8(builder, vector):
    """((r0 + r1) + (r2 + r3)) + ((r4 + r5) + (r6 + r7))."""

    r = [builder.extract_element(vector, ir.Constant(_I32, t)) for t in range(8)]
    return builder.fadd(
        builder.fadd(builder.fadd(r[0], r[1]), builder.fadd(r[2], r[3])),
        builder.fadd(builder.fadd(r[4], r[5]), builder.fadd(r[6], r[7])))


@intrinsic
def _value(typingctx, p, index):
    """``float64(p.flat[index])`` for a C-contiguous float array."""

    if not _is_c_array(p, (1, 2), (types.float32, types.float64)):
        return None

    def codegen(context, builder, signature, args):
        array, index = args
        pointer = _element_pointer(context, builder, signature.args[0], array,
                                   index)
        value = builder.load(pointer)
        if signature.args[0].dtype == types.float32:
            value = builder.fpext(value, ir.DoubleType())
        return value

    return types.float64(p, types.intp), codegen


@intrinsic
def _dot_blocks(typingctx, a, a_off, p, p_off, mean, n_blocks):
    """The eight-lane part of a pairwise leaf of ``a * (p - mean)``.

    Lane ``t`` holds ``sum_i a[a_off + 8i + t] * (p.flat[p_off + 8i + t] -
    mean)`` over ``i < n_blocks`` (``n_blocks >= 1``), started from the first
    product; the lanes are combined pairwise."""

    if not (_is_c_array(a, (1,), (types.float64,))
            and _is_c_array(p, (1, 2), (types.float32, types.float64))):
        return None

    def codegen(context, builder, signature, args):
        a_val, a_off, p_val, p_off, mean, n_blocks = args
        a_type, _o, p_type = signature.args[:3]
        pa = _element_pointer(context, builder, a_type, a_val, a_off)
        pp = _element_pointer(context, builder, p_type, p_val, p_off)
        centre = _splat(builder, mean)
        acc = cgutils.alloca_once(builder, _V8)
        first = builder.fmul(_load8(builder, pa, types.float64),
                             builder.fsub(_load8(builder, pp, p_type.dtype),
                                          centre))
        builder.store(first, acc)
        one = ir.Constant(n_blocks.type, 1)
        with cgutils.for_range_slice(builder, one, n_blocks, one,
                                     n_blocks.type, inc=True) as (i, _count):
            offset = builder.mul(i, ir.Constant(i.type, 8))
            x = _load8(builder, builder.gep(pa, [offset]), types.float64)
            y = builder.fsub(
                _load8(builder, builder.gep(pp, [offset]), p_type.dtype), centre)
            builder.store(builder.fadd(builder.load(acc), builder.fmul(x, y)),
                          acc)
        return _reduce8(builder, builder.load(acc))

    signature = types.float64(a, types.intp, p, types.intp, types.float64,
                              types.intp)
    return signature, codegen


@intrinsic
def _masked_blocks(typingctx, a, a_off, p, p_off, mean, n_blocks, acc):
    """The eight-lane part of the five masked sums of a pairwise leaf.

    With ``x = a[a_off + k]`` and ``y = p.flat[p_off + k] - mean``, both set
    to 0.0 where either is NaN: ``acc[0..4] = sum x, sum y, sum x*y,
    sum x*x, sum y*y`` over ``8 * n_blocks`` values (``n_blocks >= 1``), each
    in eight lanes combined pairwise. Returns the number of values where
    neither is NaN."""

    if not (_is_c_array(a, (1,), (types.float64,))
            and _is_c_array(p, (1, 2), (types.float32, types.float64))
            and _is_c_array(acc, (1,), (types.float64,))):
        return None

    def codegen(context, builder, signature, args):
        a_val, a_off, p_val, p_off, mean, n_blocks, out = args
        a_type, _o, p_type = signature.args[:3]
        pa = _element_pointer(context, builder, a_type, a_val, a_off)
        pp = _element_pointer(context, builder, p_type, p_val, p_off)
        centre = _splat(builder, mean)
        zero = ir.Constant(_V8, None)
        i64x8 = ir.VectorType(_I64, 8)
        sums = [cgutils.alloca_once(builder, _V8) for _ in range(5)]
        count = cgutils.alloca_once(builder, i64x8)

        def terms(offset):
            x = _load8(builder, builder.gep(pa, [offset]), types.float64)
            y = builder.fsub(
                _load8(builder, builder.gep(pp, [offset]), p_type.dtype), centre)
            both = builder.fcmp_ordered("ord", x, y)
            x = builder.select(both, x, zero)
            y = builder.select(both, y, zero)
            return (x, y, builder.fmul(x, y), builder.fmul(x, x),
                    builder.fmul(y, y)), builder.zext(both, i64x8)

        values, seen = terms(ir.Constant(n_blocks.type, 0))
        for slot, value in zip(sums, values, strict=True):
            builder.store(value, slot)
        builder.store(seen, count)
        one = ir.Constant(n_blocks.type, 1)
        with cgutils.for_range_slice(builder, one, n_blocks, one,
                                     n_blocks.type, inc=True) as (i, _count):
            values, seen = terms(builder.mul(i, ir.Constant(i.type, 8)))
            for slot, value in zip(sums, values, strict=True):
                builder.store(builder.fadd(builder.load(slot), value), slot)
            builder.store(builder.add(builder.load(count), seen), count)
        for q, slot in enumerate(sums):
            target = _element_pointer(context, builder, signature.args[6], out,
                                      ir.Constant(n_blocks.type, q))
            builder.store(_reduce8(builder, builder.load(slot)), target)
        counted = builder.load(count)
        total = builder.extract_element(counted, ir.Constant(_I32, 0))
        for t in range(1, 8):
            total = builder.add(total, builder.extract_element(
                counted, ir.Constant(_I32, t)))
        return total

    signature = types.intp(a, types.intp, p, types.intp, types.float64,
                           types.intp, acc)
    return signature, codegen


def _partner(W, i, lut, scratch):  # pragma: no cover - replaced by the overload
    raise NotImplementedError


@overload(_partner, inline="always")
def _partner_overload(W, i, lut, scratch):
    """Where the vector code reads row ``i`` of ``W``: the float buffer
    itself at the row's flat offset, or, for codes, the row decoded into
    ``scratch`` (not centred)."""

    if isinstance(W.dtype, types.Integer):
        def decoded(W, i, lut, scratch):
            for k in range(W.shape[1]):
                scratch[k] = lut[W[i, k]]
            return scratch, 0
        return decoded
    return lambda W, i, lut, scratch: (W, i * W.shape[1])


@nb.njit(**_JIT_INLINE)
def _leaf_dot_row(a, P, base, mean, lo, n):
    """:func:`eiger2._kernels._leaf_dot` of ``a`` and the centred values
    ``P.flat[base + k] - mean``, formed on the fly: the same products,
    rounded the same way, added in the same order."""

    if n < 8:
        res = -0.0
        for i in range(n):
            res += a[lo + i] * (_value(P, base + lo + i) - mean)
        return res
    res = _dot_blocks(a, lo, P, base + lo, mean, n // 8)
    for i in range(n - (n % 8), n):
        res += a[lo + i] * (_value(P, base + lo + i) - mean)
    return res


@nb.njit(**_JIT_INLINE)
def _pw_dot_row(a, P, base, mean, plan_lo, plan_n, plan_ops, stack):
    """``(a * (P.flat[base:base + n] - mean)).sum()`` in numpy's order."""

    if plan_ops.shape[0] == 1:
        return 0.0 + _leaf_dot_row(a, P, base, mean, plan_lo[0], plan_n[0])
    top = 0
    for op in plan_ops:
        if op >= 0:
            stack[top] = _leaf_dot_row(a, P, base, mean, plan_lo[op],
                                       plan_n[op])
            top += 1
        else:
            stack[top - 2] = stack[top - 2] + stack[top - 1]
            top -= 1
    return 0.0 + stack[0]


@nb.njit(**_JIT_INLINE)
def _leaf_masked(x, P, base, mean, lo, n, acc):
    """The five masked sums of one leaf, in one pass: with the left values
    ``x`` and the right values ``y = P.flat[base + k] - mean``, both
    replaced by 0.0 where either is missing (as v2 zero-fills them),
    ``acc = [sum x, sum y, sum x*y, sum x*x, sum y*y]``, each with the
    accumulators and the order of numpy's pairwise leaf. Returns the number
    of samples observed in both rows."""

    count = 0
    if n < 8:
        sx = -0.0
        sy = -0.0
        sxy = -0.0
        sxx = -0.0
        syy = -0.0
        for i in range(n):
            a = x[lo + i]
            b = _value(P, base + lo + i) - mean
            if math.isnan(a) or math.isnan(b):
                a = 0.0
                b = 0.0
            else:
                count += 1
            sx += a
            sy += b
            sxy += a * b
            sxx += a * a
            syy += b * b
        acc[0] = sx
        acc[1] = sy
        acc[2] = sxy
        acc[3] = sxx
        acc[4] = syy
        return count
    count = _masked_blocks(x, lo, P, base + lo, mean, n // 8, acc)
    for i in range(n - (n % 8), n):
        a = x[lo + i]
        b = _value(P, base + lo + i) - mean
        if math.isnan(a) or math.isnan(b):
            a = 0.0
            b = 0.0
        else:
            count += 1
        acc[0] += a
        acc[1] += b
        acc[2] += a * b
        acc[3] += a * a
        acc[4] += b * b
    return count


@nb.njit(**_JIT_INLINE)
def _pair_masked(x, P, base, mean, correlation, s0, required, plan_lo, plan_n,
                 plan_ops, stacks, acc):
    """One pair with missing values: v2's pairwise-complete statistic
    (``_kernels._pair_masked``) of the centred left row ``x`` (NaN where
    missing) and the right row ``P.flat[base:base + n] - mean``, the five
    sums taken in one pass. ``stacks`` is ``(5, len(plan_ops))`` scratch,
    ``acc`` five values."""

    if plan_ops.shape[0] == 1:
        count = _leaf_masked(x, P, base, mean, plan_lo[0], plan_n[0], acc)
    else:
        count = 0
        top = 0
        for op in plan_ops:
            if op >= 0:
                count += _leaf_masked(x, P, base, mean, plan_lo[op],
                                      plan_n[op], acc)
                for q in range(5):
                    stacks[q, top] = acc[q]
                top += 1
            else:
                for q in range(5):
                    stacks[q, top - 2] = stacks[q, top - 2] + stacks[q, top - 1]
                top -= 1
        for q in range(5):
            acc[q] = stacks[q, 0]
    sum_left = 0.0 + acc[0]
    sum_right = 0.0 + acc[1]
    safe = float(count) if count > 0 else 1.0
    cross = (0.0 + acc[2]) - sum_left * sum_right / safe
    denominator = float(count - 1) if count > 1 else np.nan
    covariance = cross / denominator
    if correlation:
        var_left = ((0.0 + acc[3]) - sum_left * sum_left / safe) / denominator
        var_right = ((0.0 + acc[4]) - sum_right * sum_right / safe) / denominator
        scale = np.sqrt((var_left + s0) * (var_right + s0))
        result = covariance / scale if scale > 0 else np.nan
    else:
        result = covariance
    return result if count >= required else np.nan


@nb.njit(**_JIT_INLINE)
def _pair(cl, full_left, s1_left, var_left, W, ir, mean_r, s1_right, var_right,
          lut, correlation, s0, required, safe_full, denominator_full,
          cr, stack, stacks, acc, plan_lo, plan_n, plan_ops):
    """The statistic of the centred left row ``cl`` and row ``ir`` of ``W``.

    Two fully observed rows: one dot product and the cached moments, the
    arithmetic of ``_kernels.pair_statistic``. Otherwise the masked path."""

    n = cl.shape[0]
    P, base = _partner(W, ir, lut, cr)
    if full_left and not math.isnan(s1_right):
        cross = (_pw_dot_row(cl, P, base, mean_r, plan_lo, plan_n, plan_ops,
                             stack) - s1_left * s1_right / safe_full)
        covariance = cross / denominator_full
        if correlation:
            scale = np.sqrt((var_left + s0) * (var_right + s0))
            result = covariance / scale if scale > 0 else np.nan
        else:
            result = covariance
        return result if n >= required else np.nan
    return _pair_masked(cl, P, base, mean_r, correlation, s0, required,
                        plan_lo, plan_n, plan_ops, stacks, acc)


@nb.njit(**_JIT)
def pair_rows(W, lut, mean, s1, var, left, right, correlation, s0, required,
              out, plan_lo, plan_n, plan_ops):
    """``out[k] = stat(W[left[k]], W[right[k]])`` (tests and the self-test:
    the engine's pair arithmetic on explicit row pairs)."""

    n = W.shape[1]
    cl = np.empty(n)
    cr = np.empty(n)
    stack = np.empty(max(plan_ops.shape[0], 1))
    stacks = np.empty((5, max(plan_ops.shape[0], 1)))
    acc = np.empty(5)
    safe_full = float(n) if n > 0 else 1.0
    denominator_full = float(n - 1) if n > 1 else np.nan
    for k in range(left.shape[0]):
        i = left[k]
        j = right[k]
        _centre_row(W, i, mean[i], lut, cl)
        out[k] = _pair(cl, not math.isnan(s1[i]), s1[i], var[i], W, j, mean[j],
                       s1[j], var[j], lut, correlation, s0, required,
                       safe_full, denominator_full, cr, stack, stacks, acc,
                       plan_lo, plan_n, plan_ops)


# --------------------------------------------------------------------------
# lag-null geometry
# --------------------------------------------------------------------------


@nb.njit(**_JIT)
def lag_eligibility(edge_ok, n_c, lag, window, usable, out):
    """v2's ``_null_eligibility(None, lag, cfg, usable, observed_eligible)``
    for one chromosome, followed by the streamed scan's last-position drop.

    ``edge_ok`` holds the chromosome's ``n_c - 1`` internal edges'
    eligibility; a member at the last CpG has no following edge and counts
    as eligible. Position ``i`` is admissible when the edge after every
    member ``i + a * lag`` (``a < max(window, 1)``) is. ``out[:usable]``
    receives the admissible positions with the last one cleared. Returns
    ``(any admissible before the clearing, admissible after it)``."""

    members = max(window, 1)
    count = 0
    for i in range(usable):
        ok = True
        for a in range(members):
            k = i + a * lag
            if k < n_c - 1 and not edge_ok[k]:
                ok = False
                break
        out[i] = ok
        if ok:
            count += 1
    if count == 0:
        return False, 0
    if out[usable - 1]:
        out[usable - 1] = False
        count -= 1
    return True, count


# --------------------------------------------------------------------------
# one chromosome of one scan: the adjacent track and the lag pair statistics
# --------------------------------------------------------------------------


@nb.njit(**_JIT_INLINE)
def _nan_to_num(v):
    """numpy's ``nan_to_num(v, nan=0.0)``."""

    if math.isnan(v):
        return 0.0
    if math.isinf(v):
        return _DBL_MAX if v > 0 else -_DBL_MAX
    return v


@nb.njit(**_JIT)
def _scan_chunk(W, lut, w_lo, start, n_c, j0, j1, window, correlation, s0,
                required, mean, s1, var, all_edges, edge_mask, stat,
                lags, usable, eligible, skip, S, plan_lo, plan_n, plan_ops):
    rows, n = W.shape
    off = start - w_lo
    span = max(window, 2)
    n_lag = span - 1
    offset = window // 2 - 1
    # Left rows decoded at a time: about 64 KiB of centred values.
    block = max(8, min(256, LEFT_BLOCK_BYTES // (8 * max(n, 1))))
    C = np.empty((block, n))
    cr = np.empty(n)
    stack = np.empty(max(plan_ops.shape[0], 1))
    stacks = np.empty((5, max(plan_ops.shape[0], 1)))
    acc = np.empty(5)
    safe_full = float(n) if n > 0 else 1.0
    denominator_full = float(n - 1) if n > 1 else np.nan
    n_reps = lags.shape[0]

    # ---- the adjacent track's extent (W-local rows) -----------------------
    e0 = off + j0
    e1 = off + min(j1, n_c - 1)           # this chunk computes edges e0:e1
    if e1 > e0:
        if window == 1:
            a_first = e0
            a_last = e1
        else:
            a_first = max(e0 - offset, 0)
            a_last = min(e1 - 1 - offset + window - 1, rows - 1)
        a_len = max(a_last - a_first, 0)
    else:
        a_first = e0
        a_last = e0
        a_len = 0
    A = np.empty((n_lag, max(a_len, 1)))
    need = np.zeros((n_lag, max(a_len, 1)), dtype=np.bool_)
    for e in range(e0, e1):
        if not (all_edges or edge_mask[w_lo + e]):
            continue
        if window == 1:
            need[0, e - a_first] = True
            continue
        s = e - offset
        for d in range(1, window):
            for i in range(max(s, 0), min(s + window - d, rows - d)):
                need[d - 1, i - a_first] = True

    # ---- pair statistics ---------------------------------------------------
    # A block of left rows is decoded once into ``C`` (small enough to stay
    # in the first-level cache), then paired with one stream of partner
    # rows at a time (the rows d ahead, then the rows d * lag ahead for each
    # lag replicate), so every stream is read front to back.
    i_begin = min(a_first, off + j0) if a_len > 0 else off + j0
    i_end = max(a_last, off + j1) if a_len > 0 else off + j1
    for b0 in range(i_begin, i_end, block):
        b1 = min(b0 + block, i_end)
        for i in range(b0, b1):
            _centre_row(W, i, mean[w_lo + i], lut, C[i - b0])
        for d in range(1, span):
            for i in range(max(b0, a_first), min(b1, a_last)):
                if need[d - 1, i - a_first]:
                    g = w_lo + i
                    gr = g + d
                    A[d - 1, i - a_first] = _pair(
                        C[i - b0], not math.isnan(s1[g]), s1[g], var[g], W,
                        i + d, mean[gr], s1[gr], var[gr], lut, correlation, s0,
                        required, safe_full, denominator_full, cr, stack,
                        stacks, acc, plan_lo, plan_n, plan_ops)
        # rows of this block that are core rows of the chunk
        c0 = max(b0, off + j0)
        c1 = min(b1, off + j1)
        for r in range(n_reps):
            lag = lags[r]
            if lag <= 0:
                continue
            use = usable[r]
            for d in range(1, span):
                # S_d[j] feeds positions j - a * lag only.
                a_max = 0 if window == 1 else window - 1 - d
                for i in range(c0, min(c1, off + n_c - d * lag)):
                    j = i - off
                    if skip:
                        wanted = False
                        for a in range(a_max + 1):
                            p = j - a * lag
                            if p < 0:
                                break
                            if p < use and eligible[r, p]:
                                wanted = True
                                break
                        if not wanted:
                            continue
                    g = w_lo + i
                    gr = g + d * lag
                    S[r, d - 1, j] = _pair(
                        C[i - b0], not math.isnan(s1[g]), s1[g], var[g], W,
                        i + d * lag, mean[gr], s1[gr], var[gr], lut,
                        correlation, s0, required, safe_full, denominator_full,
                        cr, stack, stacks, acc, plan_lo, plan_n, plan_ops)

    # ---- window means of this chunk's edges -------------------------------
    expected = window * (window - 1) / 2.0
    for e in range(e0, e1):
        if not (all_edges or edge_mask[w_lo + e]):
            continue
        if window == 1:
            stat[w_lo + e] = A[0, e - a_first]
            continue
        s = e - offset
        total = 0.0
        count = 0.0
        for d in range(1, window):
            part = 0.0
            for i in range(max(s, 0), min(s + window - d, rows - d)):
                v = A[d - 1, i - a_first]
                part += _nan_to_num(v)
                if math.isfinite(v):
                    count += 1.0
            total += part
        if count > 0 and count >= 0.5 * expected:
            stat[w_lo + e] = total / max(count, 1.0)
        else:
            stat[w_lo + e] = np.nan


@nb.njit(**_JIT_PARALLEL)
def scan_chromosome(W, lut, w_lo, start, n_c, window, correlation, s0,
                    required, mean, s1, var, all_edges, edge_mask, stat,
                    lags, usable, eligible, skip, S, plan_lo, plan_n,
                    plan_ops, chunk):
    """One chromosome of one scan.

    ``W`` holds rows ``w_lo : w_lo + W.shape[0]`` of the analysed matrix
    (observed or permuted), which contain the chromosome's rows
    ``start : start + n_c`` and whatever padding the windows may read.
    ``mean``, ``s1`` and ``var`` are the run's per-row moments, indexed by
    analysed row.

    Writes ``stat[e]`` for the chromosome's internal edges ``e`` (all of
    them, or those set in ``edge_mask``), and for every lag replicate ``r``
    with ``lags[r] > 0`` the pair statistics
    ``S[r, d - 1, j] = stat(row j, row j + d * lags[r])`` (rows within the
    chromosome) that an admissible null position needs (``eligible[r]``,
    ``usable[r]``; all of them when ``skip`` is false).
    """

    n_chunks = (n_c + chunk - 1) // chunk
    for c in nb.prange(n_chunks):
        j0 = c * chunk
        j1 = min(j0 + chunk, n_c)
        _scan_chunk(W, lut, w_lo, start, n_c, j0, j1, window, correlation, s0,
                    required, mean, s1, var, all_edges, edge_mask, stat,
                    lags, usable, eligible, skip, S, plan_lo, plan_n, plan_ops)


# --------------------------------------------------------------------------
# the lag-null track of one replicate, pooled through a cutoff
# --------------------------------------------------------------------------


@nb.njit(**_JIT_PARALLEL)
def assemble_null(S, eligible, lag, usable, window, cutoff, values, kept,
                  finite, chunk):
    """v2's ``_lag_null_track`` at the admissible positions of one replicate.

    ``S[d - 1, j]`` are the pair statistics of :func:`scan_chromosome`.
    Position ``i`` is the mean of the finite pair statistics among the
    members ``i, i + lag, ..``, accumulated in v2's order, NaN with fewer
    than half the pairs. Chunk ``c`` writes its finite values above
    ``cutoff`` to ``values[c * chunk : c * chunk + kept[c]]`` and its number
    of finite values to ``finite[c]``."""

    n_chunks = (usable + chunk - 1) // chunk
    expected = window * (window - 1) / 2.0
    for c in nb.prange(n_chunks):
        lo = c * chunk
        hi = min(lo + chunk, usable)
        n_kept = 0
        n_finite = 0
        for i in range(lo, hi):
            if not eligible[i]:
                continue
            if window == 1:
                v = S[0, i]
            else:
                total = 0.0
                count = 0.0
                for a in range(window):
                    for b in range(a + 1, window):
                        x = S[b - a - 1, i + a * lag]
                        total += _nan_to_num(x)
                        if math.isfinite(x):
                            count += 1.0
                if count > 0 and count >= 0.5 * expected:
                    v = total / max(count, 1.0)
                else:
                    v = np.nan
            if math.isfinite(v):
                n_finite += 1
                if v > cutoff:
                    values[lo + n_kept] = v
                    n_kept += 1
        kept[c] = n_kept
        finite[c] = n_finite


@nb.njit(**_JIT)
def gather_kept(values, kept, chunk, out):
    """The values :func:`assemble_null` kept, moved to the front of ``out``."""

    m = 0
    for c in range(kept.shape[0]):
        lo = c * chunk
        for t in range(kept[c]):
            out[m] = values[lo + t]
            m += 1
    return m


# --------------------------------------------------------------------------
# edges a permuted scan need not compute
# --------------------------------------------------------------------------


@nb.njit(**_JIT)
def edges_in_long_runs(eligible, min_cpgs, out):
    """``out[e]`` = edge ``e`` is eligible and lies in a maximal run of
    consecutive eligible edges spanning at least ``min_cpgs`` CpGs (a run of
    ``R`` edges spans ``R + 1``). Returns the number of eligible edges in
    shorter runs."""

    n = eligible.shape[0]
    short = 0
    e = 0
    while e < n:
        if not eligible[e]:
            out[e] = False
            e += 1
            continue
        f = e
        while f < n and eligible[f]:
            f += 1
        keep = (f - e + 1) >= min_cpgs
        for t in range(e, f):
            out[t] = keep
        if not keep:
            short += f - e
        e = f
    return short


_ = (_leaf_dot, _leaf_sum)   # the arithmetic these kernels replay
