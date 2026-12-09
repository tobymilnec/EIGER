"""numba kernels that reproduce EIGER's numpy arithmetic bit for bit (P3).

Imported only by :mod:`eiger2.fastpath`, lazily, the first time a run asks
for a fast path: ``import eiger2`` never imports numba.

Every kernel is compiled with ``fastmath=False`` (no reassociation, no
contraction of a multiply and an add into one fused operation) and performs
the same floating-point operations, in the same order, as the code it
replaces:

* numpy's ``ndarray.sum(axis=1)`` on a contiguous row is
  ``0.0 + pairwise_sum(row)``: blocks of at most 128 elements summed with
  eight interleaved accumulators, larger rows split in two at
  ``n // 2 - (n // 2) % 8`` and the halves added. numpy implements the split
  recursively; here it is replayed **iteratively** from a split plan computed
  once per sample count (:func:`eiger2.fastpath.pairwise_plan`), because a
  recursive njit function and ``cache=True`` crashed on reload (PERF
  section 4 item 4).
* ``(a * b).sum(axis=1)`` is the same pairwise sum over the rounded products;
  the products are formed on the fly instead of in a temporary.
* numba's own ``np.mean`` and ``np.sum`` (used by ``functions/processing``'s
  ``_cov2``, the legacy statistic) are sequential loops starting at ``0.0``.

The ``*_threaded`` kernels (P4, ``--threads``) share a kernel's CpG pairs
among numba's threads and nothing else: each chunk of pairs runs the serial
kernel and writes only its own outputs, so no float is reduced across
threads. :func:`eiger2.fastpath` self-tests each kernel, serial and
threaded, against the numpy code before a run uses it.
"""

from __future__ import annotations

import math

import numba as nb
import numpy as np

_JIT = {"fastmath": False, "cache": True, "nogil": True,
        "error_model": "numpy"}
#: The summation helpers are inlined into their callers at numba-IR level
#: (``inline="always"``). This changes the call structure only, not one
#: floating-point operation, and made the pair kernel about twice as fast
#: (P1 M1 report): LLVM did not inline them on its own.
_JIT_INLINE = {**_JIT, "inline": "always"}

#: numpy's PW_BLOCKSIZE: rows longer than this are split in two.
PW_BLOCKSIZE = 128


# --------------------------------------------------------------------------
# numpy's pairwise summation
# --------------------------------------------------------------------------


@nb.njit(**_JIT_INLINE)
def _leaf_sum(a, lo, n):
    """numpy ``pairwise_sum`` of ``a[lo:lo + n]`` for ``n <= 128``."""

    if n < 8:
        res = -0.0
        for i in range(n):
            res += a[lo + i]
        return res
    r0 = a[lo]
    r1 = a[lo + 1]
    r2 = a[lo + 2]
    r3 = a[lo + 3]
    r4 = a[lo + 4]
    r5 = a[lo + 5]
    r6 = a[lo + 6]
    r7 = a[lo + 7]
    i = 8
    stop = n - (n % 8)
    while i < stop:
        j = lo + i
        r0 += a[j]
        r1 += a[j + 1]
        r2 += a[j + 2]
        r3 += a[j + 3]
        r4 += a[j + 4]
        r5 += a[j + 5]
        r6 += a[j + 6]
        r7 += a[j + 7]
        i += 8
    res = ((r0 + r1) + (r2 + r3)) + ((r4 + r5) + (r6 + r7))
    while i < n:
        res += a[lo + i]
        i += 1
    return res


@nb.njit(**_JIT_INLINE)
def _leaf_dot(a, b, lo, n):
    """numpy ``pairwise_sum`` of the products ``a[k] * b[k]``, ``k`` in
    ``lo:lo + n``, ``n <= 128``. Each product is rounded before it is added,
    exactly as when numpy sums the materialised product array."""

    if n < 8:
        res = -0.0
        for i in range(n):
            res += a[lo + i] * b[lo + i]
        return res
    r0 = a[lo] * b[lo]
    r1 = a[lo + 1] * b[lo + 1]
    r2 = a[lo + 2] * b[lo + 2]
    r3 = a[lo + 3] * b[lo + 3]
    r4 = a[lo + 4] * b[lo + 4]
    r5 = a[lo + 5] * b[lo + 5]
    r6 = a[lo + 6] * b[lo + 6]
    r7 = a[lo + 7] * b[lo + 7]
    i = 8
    stop = n - (n % 8)
    while i < stop:
        j = lo + i
        r0 += a[j] * b[j]
        r1 += a[j + 1] * b[j + 1]
        r2 += a[j + 2] * b[j + 2]
        r3 += a[j + 3] * b[j + 3]
        r4 += a[j + 4] * b[j + 4]
        r5 += a[j + 5] * b[j + 5]
        r6 += a[j + 6] * b[j + 6]
        r7 += a[j + 7] * b[j + 7]
        i += 8
    res = ((r0 + r1) + (r2 + r3)) + ((r4 + r5) + (r6 + r7))
    while i < n:
        res += a[lo + i] * b[lo + i]
        i += 1
    return res


@nb.njit(**_JIT)
def _tree_sum(a, plan_lo, plan_n, plan_ops, stack):
    """Replay the split plan of a row longer than 128 (see :func:`pw_sum`)."""

    top = 0
    for op in plan_ops:
        if op >= 0:
            stack[top] = _leaf_sum(a, plan_lo[op], plan_n[op])
            top += 1
        else:
            stack[top - 2] = stack[top - 2] + stack[top - 1]
            top -= 1
    return stack[0]


@nb.njit(**_JIT)
def _tree_dot(a, b, plan_lo, plan_n, plan_ops, stack):
    """:func:`_tree_sum` for the products ``a[k] * b[k]``."""

    top = 0
    for op in plan_ops:
        if op >= 0:
            stack[top] = _leaf_dot(a, b, plan_lo[op], plan_n[op])
            top += 1
        else:
            stack[top - 2] = stack[top - 2] + stack[top - 1]
            top -= 1
    return stack[0]


@nb.njit(**_JIT_INLINE)
def pw_sum(a, plan_lo, plan_n, plan_ops, stack):
    """``a.sum()`` as numpy computes it for one contiguous row.

    ``plan_ops`` is the split tree in postfix order: ``k >= 0`` pushes the
    leaf sum of ``a[plan_lo[k]:plan_lo[k] + plan_n[k]]``; ``-1`` replaces the
    top two entries by their sum (left + right). ``stack`` is scratch space
    of at least ``len(plan_ops)`` entries. A row of at most 128 elements is
    one leaf, summed directly.
    """

    if plan_ops.shape[0] == 1:
        return 0.0 + _leaf_sum(a, plan_lo[0], plan_n[0])
    return 0.0 + _tree_sum(a, plan_lo, plan_n, plan_ops, stack)


@nb.njit(**_JIT_INLINE)
def pw_dot(a, b, plan_lo, plan_n, plan_ops, stack):
    """``(a * b).sum()`` as numpy computes it for one contiguous row."""

    if plan_ops.shape[0] == 1:
        return 0.0 + _leaf_dot(a, b, plan_lo[0], plan_n[0])
    return 0.0 + _tree_dot(a, b, plan_lo, plan_n, plan_ops, stack)


# --------------------------------------------------------------------------
# step 1: centring (core.centre_cpgs), plus the per-row moments
# --------------------------------------------------------------------------


@nb.njit(**_JIT)
def centre_rows(x, out, full, s1, s2, plan_lo, plan_n, plan_ops):
    """``out = core.centre_cpgs(x)``; ``out`` may be ``x`` itself.

    ``centre_cpgs`` is ``x - nanmean(where(isfinite(x), x, nan), axis=1)``
    with a non-finite mean replaced by 0. ``nanmean`` is the pairwise sum of
    the row with missing entries set to 0, divided by the count of finite
    entries.

    Also records, per row, whether every centred value is finite (``full``)
    and, for such rows, ``s1 = sum(r)`` and ``s2 = sum(r * r)`` in numpy's
    order: the masked sums ``_pair_statistic_numpy`` computes for a pair of
    fully observed rows, which do not depend on the partner row.
    """

    n_rows, n = x.shape
    buf = np.empty(n)
    stack = np.empty(max(plan_ops.shape[0], 1))
    for i in range(n_rows):
        count = 0
        for j in range(n):
            v = x[i, j]
            if math.isfinite(v):
                buf[j] = v
                count += 1
            else:
                buf[j] = 0.0
        total = pw_sum(buf, plan_lo, plan_n, plan_ops, stack)
        mean = total / count if count > 0 else np.nan
        if not math.isfinite(mean):
            mean = 0.0
        observed = True
        for j in range(n):
            r = x[i, j] - mean
            out[i, j] = r
            if not math.isfinite(r):
                observed = False
        full[i] = observed
        if observed:
            s1[i] = pw_sum(out[i], plan_lo, plan_n, plan_ops, stack)
            s2[i] = pw_dot(out[i], out[i], plan_lo, plan_n, plan_ops, stack)
        else:
            s1[i] = 0.0
            s2[i] = 0.0


# --------------------------------------------------------------------------
# step 3: the pair statistic (core._pair_statistic_numpy)
# --------------------------------------------------------------------------


@nb.njit(**_JIT)
def _pair_masked(x, y, correlation, required, lz, rz,
                 plan_lo, plan_n, plan_ops, stack):
    """One pair, from scratch: the masked arithmetic of the numpy code."""

    n = x.shape[0]
    count = 0
    for j in range(n):
        if math.isfinite(x[j]) and math.isfinite(y[j]):
            lz[j] = x[j]
            rz[j] = y[j]
            count += 1
        else:
            lz[j] = 0.0
            rz[j] = 0.0
    safe = float(count) if count > 0 else 1.0
    sum_left = pw_sum(lz, plan_lo, plan_n, plan_ops, stack)
    sum_right = pw_sum(rz, plan_lo, plan_n, plan_ops, stack)
    cross = (pw_dot(lz, rz, plan_lo, plan_n, plan_ops, stack)
             - sum_left * sum_right / safe)
    denominator = float(count - 1) if count > 1 else np.nan
    covariance = cross / denominator
    if correlation:
        var_left = (pw_dot(lz, lz, plan_lo, plan_n, plan_ops, stack)
                    - sum_left * sum_left / safe) / denominator
        var_right = (pw_dot(rz, rz, plan_lo, plan_n, plan_ops, stack)
                     - sum_right * sum_right / safe) / denominator
        scale = np.sqrt(var_left * var_right)
        result = covariance / scale if scale > 0 else np.nan
    else:
        result = covariance
    return result if count >= required else np.nan


@nb.njit(**_JIT)
def pair_statistic(res, full, s1, s2, a0, b0, n_pairs, correlation, required,
                   out, plan_lo, plan_n, plan_ops):
    """``out[k] = stat(res[a0 + k], res[b0 + k])`` for ``k < n_pairs``.

    A pair of fully observed rows reuses the cached moments; only the cross
    product is computed. Any other pair takes the masked path.
    """

    n = res.shape[1]
    lz = np.empty(n)
    rz = np.empty(n)
    stack = np.empty(max(plan_ops.shape[0], 1))
    safe_full = float(n) if n > 0 else 1.0
    denominator_full = float(n - 1) if n > 1 else np.nan
    for k in range(n_pairs):
        ia = a0 + k
        ib = b0 + k
        if full[ia] and full[ib]:
            sum_left = s1[ia]
            sum_right = s1[ib]
            cross = (pw_dot(res[ia], res[ib], plan_lo, plan_n, plan_ops, stack)
                     - sum_left * sum_right / safe_full)
            covariance = cross / denominator_full
            if correlation:
                var_left = (s2[ia] - sum_left * sum_left / safe_full) \
                    / denominator_full
                var_right = (s2[ib] - sum_right * sum_right / safe_full) \
                    / denominator_full
                scale = np.sqrt(var_left * var_right)
                result = covariance / scale if scale > 0 else np.nan
            else:
                result = covariance
            out[k] = result if n >= required else np.nan
        else:
            out[k] = _pair_masked(res[ia], res[ib], correlation, required,
                                  lz, rz, plan_lo, plan_n, plan_ops, stack)


# --------------------------------------------------------------------------
# mode adj: coordination._mean_impute + processing.covariance_blocks
# --------------------------------------------------------------------------


@nb.njit(**_JIT)
def legacy_covariance(x, out, impute, plan_lo, plan_n, plan_ops):
    """``out[j] = _cov2(work[j], work[j + 1])`` for every adjacent row pair.

    ``work`` is ``coordination._mean_impute(x)`` when ``impute`` (each
    non-finite entry replaced by its row's ``nanmean``, or 0.5 for a row with
    no finite entry), else ``x`` itself. ``_cov2`` is the published
    complete-case covariance: numba's sequential ``np.mean`` of each row, and
    the sequential ``np.sum`` of the products of the deviations, over
    ``n - 1``. One imputed row is kept from the previous step, so each row is
    imputed and averaged once; the values are the same as computing them
    twice.
    """

    n_rows, n = x.shape
    buf = np.empty(n)
    previous = np.empty(n)
    current = np.empty(n)
    stack = np.empty(max(plan_ops.shape[0], 1))
    previous_mean = 0.0
    for r in range(n_rows):
        if impute:
            count = 0
            for j in range(n):
                v = x[r, j]
                if math.isfinite(v):
                    buf[j] = v
                    count += 1
                else:
                    buf[j] = 0.0
            if count == n:
                for j in range(n):
                    current[j] = x[r, j]
            else:
                total = pw_sum(buf, plan_lo, plan_n, plan_ops, stack)
                mean = total / count if count > 0 else np.nan
                if not math.isfinite(mean):
                    mean = 0.5
                for j in range(n):
                    v = x[r, j]
                    current[j] = v if math.isfinite(v) else mean
        else:
            for j in range(n):
                current[j] = x[r, j]
        acc = 0.0
        for j in range(n):
            acc += current[j]
        current_mean = acc / n
        if r > 0:
            total = 0.0
            for j in range(n):
                total += (previous[j] - previous_mean) * (current[j] - current_mean)
            out[r - 1] = total / (n - 1)
        swap = previous
        previous = current
        current = swap
        previous_mean = current_mean


# --------------------------------------------------------------------------
# threads inside a scan (P4): prange over CpG pairs only
# --------------------------------------------------------------------------
#
# Each threaded kernel splits its CpG pairs into fixed chunks of ``chunk``
# pairs and runs the serial kernel above, unchanged, on every chunk. A pair's
# value depends only on its own two rows, and each chunk writes only its own
# slice of ``out``, so no floating-point value is combined across iterations
# or threads: the bits are those of the serial kernel whatever the thread
# count, the chunk size or the scheduling order.

_JIT_PARALLEL = {**_JIT, "parallel": True}


@nb.njit(**_JIT_PARALLEL)
def pair_statistic_threaded(res, full, s1, s2, a0, b0, n_pairs, correlation,
                            required, out, plan_lo, plan_n, plan_ops, chunk):
    """:func:`pair_statistic` with its pairs shared among numba's threads."""

    n_chunks = (n_pairs + chunk - 1) // chunk
    for c in nb.prange(n_chunks):
        lo = c * chunk
        hi = min(lo + chunk, n_pairs)
        pair_statistic(res, full, s1, s2, a0 + lo, b0 + lo, hi - lo,
                       correlation, required, out[lo:hi],
                       plan_lo, plan_n, plan_ops)


@nb.njit(**_JIT_PARALLEL)
def legacy_covariance_threaded(x, out, impute, plan_lo, plan_n, plan_ops, chunk):
    """:func:`legacy_covariance` with its adjacent-row pairs shared among
    numba's threads: the chunk of edges ``lo:hi`` reads rows ``lo:hi + 1``.
    Imputation is row-local, so a row read by two chunks is imputed the same
    way in both."""

    n_edges = x.shape[0] - 1
    n_chunks = (n_edges + chunk - 1) // chunk
    for c in nb.prange(n_chunks):
        lo = c * chunk
        hi = min(lo + chunk, n_edges)
        legacy_covariance(x[lo:hi + 1], out[lo:hi], impute,
                          plan_lo, plan_n, plan_ops)
