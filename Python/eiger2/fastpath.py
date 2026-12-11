"""Bit-identical compiled fast paths (P3) and their self-test.

Three kernels (:mod:`eiger2._kernels`, numba) replace the hot loops of a
scan without changing one bit of any result:

``centre``
    mode win: centring (:func:`eiger2.core.centre_cpgs`), plus per-row
    moments of fully observed rows, cached for the whole scan.
``pair_statistic``
    mode win: the pairwise-complete covariance/correlation of CpG pairs
    (:func:`eiger2.core._pair_statistic_numpy`), using those moments.
``legacy_covariance``
    mode adj (``--legacy``): row-mean imputation plus the published
    adjacent-row covariance, fused (``coordination._mean_impute`` +
    ``functions.processing.covariance_blocks``).

Threads (P4, ``ExecutionConfig.threads``, ``eiger2 call --threads``): with
more than one thread, ``pair_statistic`` and ``legacy_covariance`` run their
threaded variants, which share a kernel's CpG pairs among numba's threads in
fixed chunks and run the serial kernel on each chunk; no float is reduced
across threads, so the bits do not depend on the thread count. Centring
stays serial. The self-test covers both variants of each kernel.

Modes (``ExecutionConfig.fast_paths``, ``eiger2 call --fast-paths``):

``auto`` (default)
    use a kernel if numba imports and the kernel passes its self-test,
    otherwise run the v2.2.0 numpy code. Any kernel the run needs but cannot
    use (self-test failed, numba not importable, ...) prints one
    ``[eiger2] warning`` line on stderr per run, which also says when
    ``threads`` > 1 is not used; every outcome is recorded in the run
    manifest. A permutation scan in a worker process that could not use a
    kernel the parent used is counted in the kernel's
    ``scans_without_kernel``, raises ``worker_fallback``, and the parent
    prints one warning line (P1 M3 fix, Adversary findings 1 and 2).
``off``
    always the v2.2.0 numpy code.
``require``
    as ``auto``, but a kernel that is unavailable or fails its self-test
    stops the run (:class:`FastPathUnavailable`). Benchmarks and CI use it.

The self-test runs **lazily**, the first time a run needs a kernel, never at
``import eiger2`` (review V3-04). It compares every kernel bit for bit with
the numpy code over a fixed table of shapes: sample counts at every branch
of numpy's pairwise summation (1 to 9, 16, 127, 128, 129, 257, 517), rows
with 0 %, 10 % and 100 % missing values, constant rows, subnormal and
signed-zero values, every lag and both statistics. NaN results must be NaN
on both sides (their payload bits are not compared: a NaN is only ever
tested with ``isfinite``). The verdict is cached per (EIGER, kernel source,
numpy, numba, llvmlite, Python, CPU) key in the user cache directory, so a
process pays for it once per installation and CPU.

numba's on-disk cache (``cache=True``) needs a writable directory. If
``NUMBA_CACHE_DIR`` is not set and the package directory is read-only (a
site-packages on a cluster), it is set to ``<user cache>/numba`` before numba
is imported; numba keys its cache entries by CPU, so a shared cache does not
serve a kernel compiled for another CPU. Inside a batch job, point
``NUMBA_CACHE_DIR`` at node-local scratch.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import sys
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np

__all__ = [
    "FAST_PATH_MODES", "KERNELS", "FastPathUnavailable", "FastPaths",
    "FastResiduals", "pairwise_plan", "selftest", "user_cache_dir",
]

FAST_PATH_MODES = ("auto", "off", "require")
KERNELS = ("centre", "pair_statistic", "legacy_covariance")
#: The kernels each mode's scan needs.
MODE_KERNELS = {"newer": ("centre", "pair_statistic"),
                "legacy": ("legacy_covariance",)}
PW_BLOCKSIZE = 128
#: Version 2 (P1 M2): adds the threaded kernels to the self-test, and the
#: numpy reference code to the cache key.
SELFTEST_VERSION = 2
#: CpG pairs per chunk of a threaded kernel. Any value gives the same bits;
#: this one keeps each chunk's work well above numba's scheduling overhead.
THREAD_CHUNK_PAIRS = 4096
#: The self-test's chunk: small, so its matrices are split into many chunks.
SELFTEST_CHUNK_PAIRS = 3


class FastPathUnavailable(RuntimeError):
    """``fast_paths="require"`` and a kernel cannot be used."""


#: Held while a threaded (``parallel=True``) kernel runs. numba's
#: ``workqueue`` threading layer (the only one on macOS without TBB or
#: OpenMP) aborts the process if two Python threads launch parallel kernels
#: at once, so a second concurrent caller gets an error instead (review M2,
#: nit N3). EIGER itself calls kernels from one thread only: the permutation
#: pipe's producer thread draws, it never computes.
_THREADED_KERNEL_LOCK = threading.Lock()


class _OneThreadedCaller:
    def __enter__(self):
        if not _THREADED_KERNEL_LOCK.acquire(blocking=False):
            raise RuntimeError(
                "two Python threads called EIGER's threaded kernels at once; "
                "numba's workqueue threading layer does not allow this. Run "
                "concurrent EIGER calls in separate processes, or with "
                "threads=1."
            )
        return self

    def __exit__(self, *_exc):
        _THREADED_KERNEL_LOCK.release()


def threaded_kernel_section() -> _OneThreadedCaller:
    """Context manager around one threaded kernel call (see the lock)."""

    return _OneThreadedCaller()


# --------------------------------------------------------------------------
# numpy's pairwise-summation split, as a plan the kernels replay iteratively
# --------------------------------------------------------------------------

_PLANS: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}


def pairwise_plan(n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """numpy's pairwise-sum split of ``n`` elements, in postfix order.

    Returns ``(leaf_start, leaf_length, ops)``: ``ops[i] >= 0`` is a leaf (a
    block of at most 128 elements summed with eight accumulators), ``-1``
    adds the two most recent partial sums. Built here, in plain Python, so
    no compiled function recurses.
    """

    n = int(n)
    if n < 0:
        raise ValueError("n must be non-negative")
    cached = _PLANS.get(n)
    if cached is not None:
        return cached
    starts: list[int] = []
    lengths: list[int] = []
    ops: list[int] = []
    pending = [(0, n, False)]          # (start, length, children done)
    while pending:
        start, length, expanded = pending.pop()
        if length <= PW_BLOCKSIZE:
            ops.append(len(starts))
            starts.append(start)
            lengths.append(length)
        elif expanded:
            ops.append(-1)
        else:
            half = length // 2
            half -= half % 8
            pending.append((start, length, True))
            pending.append((start + half, length - half, False))
            pending.append((start, half, False))
    plan = (np.asarray(starts, dtype=np.int64), np.asarray(lengths, dtype=np.int64),
            np.asarray(ops, dtype=np.int64))
    _PLANS[n] = plan
    return plan


# --------------------------------------------------------------------------
# caches
# --------------------------------------------------------------------------


def user_cache_dir() -> Path:
    """``EIGER_CACHE_DIR``, else the platform's user cache folder + ``eiger``."""

    override = os.environ.get("EIGER_CACHE_DIR")
    if override:
        return Path(override)
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Caches" / "eiger"
    base = os.environ.get("XDG_CACHE_HOME") or str(Path.home() / ".cache")
    return Path(base) / "eiger"


def _writable(path: Path) -> bool:
    try:
        return os.access(path, os.W_OK)
    except OSError:  # pragma: no cover
        return False


def _numba_cache_location() -> dict[str, Any]:
    """Make sure numba's ``cache=True`` has a writable home; say which."""

    if os.environ.get("NUMBA_CACHE_DIR"):
        return {"dir": os.environ["NUMBA_CACHE_DIR"], "source": "NUMBA_CACHE_DIR"}
    package = Path(__file__).resolve().parent
    pycache = package / "__pycache__"
    if _writable(package) and (not pycache.exists() or _writable(pycache)):
        return {"dir": str(pycache), "source": "package"}
    target = user_cache_dir() / "numba"
    try:
        target.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        return {"dir": None, "source": f"none ({type(exc).__name__}: {exc})"}
    if "numba" in sys.modules:
        # numba read its configuration at import; its own fallback (a user
        # cache folder) applies to an unwritable source tree.
        return {"dir": None, "source": "numba default (numba imported earlier)"}
    os.environ["NUMBA_CACHE_DIR"] = str(target)
    return {"dir": str(target), "source": "eiger user cache"}


# --------------------------------------------------------------------------
# the self-test
# --------------------------------------------------------------------------


def _same(a: np.ndarray, b: np.ndarray) -> tuple[bool, str]:
    """Bitwise equality of two float64 arrays; NaN equals NaN."""

    a = np.ascontiguousarray(a, dtype=np.float64)
    b = np.ascontiguousarray(b, dtype=np.float64)
    if a.shape != b.shape:
        return False, f"shape {a.shape} != {b.shape}"
    nan_a, nan_b = np.isnan(a), np.isnan(b)
    if not np.array_equal(nan_a, nan_b):
        k = int(np.flatnonzero((nan_a != nan_b).ravel())[0])
        return False, f"NaN pattern differs at element {k}"
    bits_a = a.view(np.uint64)[~nan_a]
    bits_b = b.view(np.uint64)[~nan_b]
    if not np.array_equal(bits_a, bits_b):
        k = int(np.flatnonzero(bits_a != bits_b)[0])
        return False, (f"element {k} of the finite values: "
                       f"{a[~nan_a][k]!r} != {b[~nan_b][k]!r}")
    return True, ""


#: Sample counts of the shape table (V3-04): every branch of numpy's
#: pairwise sum (n < 8, 8 <= n <= 128, split), and an ICGC-sized n.
SELFTEST_SAMPLES = (1, 2, 3, 4, 5, 6, 7, 8, 9, 16, 127, 128, 129, 257, 517)
#: (min_paired_samples, min_paired_fraction) pairs.
SELFTEST_REQUIRED = ((3, 0.0), (5, 0.0), (3, 0.8))


def _selftest_matrix(n: int, seed: int) -> np.ndarray:
    """Rows of every kind the self-test covers, for ``n`` samples."""

    rng = np.random.default_rng(seed)
    rows: list[np.ndarray] = []

    def betas(scale=0.1, centre=0.5):
        return np.clip(centre + scale * rng.standard_normal(n), 0.0, 1.0)

    for _ in range(10):                                  # fully observed
        rows.append(betas())
    for _ in range(6):                                   # ~10 % missing
        r = betas()
        r[rng.random(n) < 0.1] = np.nan
        rows.append(r)
    for _ in range(3):                                   # ~60 % missing
        r = betas()
        r[rng.random(n) < 0.6] = np.nan
        rows.append(r)
    rows.append(np.full(n, np.nan))                      # all missing
    rows.append(np.full(n, 0.37))                        # constant
    rows.append(np.full(n, 0.0))                         # constant 0
    r = np.full(n, 1.0)                                  # constant + a gap
    r[0] = np.nan
    rows.append(r)
    rows.append(rng.choice([0.0, -0.0], n))              # signed zeros
    rows.append(np.full(n, -0.0))                        # negative zeros
    rows.append(rng.standard_normal(n) * 5e-324)         # subnormals
    rows.append(rng.standard_normal(n) * 1e-310)
    rows.append(rng.standard_normal(n) * 1e150)          # large
    r = betas()                                          # an infinity
    r[n // 2] = np.inf
    rows.append(r)
    rows.append(np.round(betas(), 2))                    # 2-decimal betas
    rows.append(betas().astype(np.float32).astype(np.float64))
    for _ in range(8):                                   # more ordinary rows
        rows.append(betas(scale=0.2))
    order = rng.permutation(len(rows))
    return np.ascontiguousarray(np.vstack([rows[i] for i in order]))


def _selftest_kernels(kernels, legacy_reference) -> dict[str, dict[str, Any]]:
    """Run each kernel over the shape table.

    Returns ``{name: {"status", "reason", "cases"}}``.
    """

    from .core import _pair_statistic_numpy, centre_cpgs

    result = {name: {"status": "passed", "reason": "", "cases": 0}
              for name in KERNELS}

    def fail(name, why):
        if result[name]["status"] == "passed":
            result[name].update(status="failed", reason=why)

    for n in SELFTEST_SAMPLES:
        x = _selftest_matrix(n, seed=4100 + n)
        n_rows = x.shape[0]
        plan = pairwise_plan(n)

        # centre (out of place and in place)
        with np.errstate(all="ignore"):
            expected = centre_cpgs(x)
        out = np.empty_like(x)
        full = np.empty(n_rows, dtype=np.bool_)
        s1 = np.empty(n_rows)
        s2 = np.empty(n_rows)
        kernels.centre_rows(x, out, full, s1, s2, *plan)
        ok, why = _same(out, expected)
        if not ok:
            fail("centre", f"n={n}: {why}")
        inplace = x.copy()
        kernels.centre_rows(inplace, inplace, full, s1, s2, *plan)
        ok, why = _same(inplace, expected)
        if not ok:
            fail("centre", f"n={n} in place: {why}")
        result["centre"]["cases"] += 2

        # pair statistic, on the kernel's residuals and moments
        residuals = out
        lags = sorted({1, 2, 3, 4, 7, n_rows // 3, n_rows - 2})
        for statistic in ("correlation", "covariance"):
            for min_samples, min_fraction in SELFTEST_REQUIRED:
                required = max(int(min_samples), int(np.ceil(min_fraction * n)))
                for lag in lags:
                    n_pairs = n_rows - lag
                    with np.errstate(all="ignore"):
                        expected = _pair_statistic_numpy(
                            residuals[:n_pairs], residuals[lag:], statistic,
                            min_samples, min_fraction,
                        )
                    got = np.full(n_pairs, np.nan)
                    kernels.pair_statistic(
                        residuals, full, s1, s2, 0, lag, n_pairs,
                        statistic == "correlation", required, got, *plan,
                    )
                    ok, why = _same(got, expected)
                    if not ok:
                        fail("pair_statistic",
                             f"n={n} {statistic} lag={lag} required={required}: "
                             f"{why}")
                    threaded = np.full(n_pairs, np.nan)
                    with threaded_kernel_section():
                        kernels.pair_statistic_threaded(
                            residuals, full, s1, s2, 0, lag, n_pairs,
                            statistic == "correlation", required, threaded,
                            *plan, SELFTEST_CHUNK_PAIRS,
                        )
                    ok, why = _same(threaded, expected)
                    if not ok:
                        fail("pair_statistic",
                             f"threaded, n={n} {statistic} lag={lag} "
                             f"required={required}: {why}")
                    result["pair_statistic"]["cases"] += 2

        # legacy covariance (needs n >= 2: the reference divides by n - 1)
        if n >= 2:
            if legacy_reference is None:
                fail("legacy_covariance", "reference functions/processing "
                     "not importable (install the [legacy] extra)")
            else:
                for impute in (True, False):
                    with np.errstate(all="ignore"):
                        expected = legacy_reference(x, impute)
                    got = np.empty(n_rows - 1)
                    kernels.legacy_covariance(x, got, impute, *plan)
                    ok, why = _same(got, expected)
                    if not ok:
                        fail("legacy_covariance",
                             f"n={n} impute={impute}: {why}")
                    threaded = np.empty(n_rows - 1)
                    with threaded_kernel_section():
                        kernels.legacy_covariance_threaded(
                            x, threaded, impute, *plan, SELFTEST_CHUNK_PAIRS,
                        )
                    ok, why = _same(threaded, expected)
                    if not ok:
                        fail("legacy_covariance",
                             f"threaded, n={n} impute={impute}: {why}")
                    result["legacy_covariance"]["cases"] += 2
    return result


def _legacy_reference():
    """``_mean_impute`` + ``processing.covariance_blocks``, or ``None``."""

    try:
        from functions import processing
    except ImportError:
        return None
    from .coordination import _mean_impute

    def reference(x, impute):
        work = _mean_impute(x) if impute else np.asarray(x, float)
        return np.asarray(processing.covariance_blocks(work, pairwise=False), float)

    return reference


def _source_files() -> list[Path]:
    """The kernel code and the numpy reference code the self-test compares
    it with (``core``, ``coordination._mean_impute`` and the legacy
    ``functions/processing``, when installed)."""

    import importlib.util

    package = Path(__file__).resolve().parent
    files = [package / name for name in
             ("_kernels.py", "fastpath.py", "core.py", "coordination.py")]
    try:
        spec = importlib.util.find_spec("functions.processing")
    except (ImportError, ValueError):
        spec = None
    if spec is not None and spec.origin:
        files.append(Path(spec.origin))
    return files


def _environment_key() -> dict[str, Any]:
    import llvmlite
    import llvmlite.binding as llvm
    import numba

    from . import __version__

    # The kernels and the numpy code they are tested against: an edit to
    # either invalidates a cached verdict (review P1 M1, nit N2).
    source = hashlib.sha256()
    for path in _source_files():
        source.update(path.name.encode())
        try:
            source.update(path.read_bytes())
        except OSError:
            source.update(b"<missing>")
    try:
        cpu = llvm.get_host_cpu_name()
        features = llvm.get_host_cpu_features().flatten()
    except Exception as exc:  # pragma: no cover - exotic llvmlite builds
        cpu, features = "unknown", f"{type(exc).__name__}"
    return {
        "selftest_version": SELFTEST_VERSION,
        "eiger": __version__,
        "kernel_source_sha256": source.hexdigest(),
        "numpy": np.__version__,
        "numba": numba.__version__,
        "llvmlite": llvmlite.__version__,
        "python": platform.python_version(),
        "system": platform.system(),
        "machine": platform.machine(),
        "cpu": cpu,
        "cpu_features_sha256": hashlib.sha256(features.encode()).hexdigest(),
    }


# --------------------------------------------------------------------------
# process-wide state: numba imported, kernels self-tested, at most once
# --------------------------------------------------------------------------

_LOCK = threading.Lock()
_STATE: dict[str, Any] = {}


def _load(use_cache: bool = True) -> dict[str, Any]:
    """Import the kernels and self-test them (once per process)."""

    with _LOCK:
        if _STATE:
            return _STATE
        state: dict[str, Any] = {"kernels": None, "selftest": {},
                                 "numba_cache": None, "numba": None}
        started = time.perf_counter()
        state["numba_cache"] = _numba_cache_location()
        try:
            import numba

            from . import _kernels
        except ImportError as exc:
            reason = (f"numba is not importable ({exc}); install "
                      "eiger[fast] for the compiled kernels")
            state["selftest"] = {name: {"status": "unavailable", "reason": reason}
                                 for name in KERNELS}
            state["selftest_meta"] = {"seconds": time.perf_counter() - started}
            _STATE.update(state)
            return _STATE
        state["kernels"] = _kernels
        state["numba"] = numba.__version__
        key = _environment_key()
        digest = hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()
        cache_file = user_cache_dir() / "selftest" / f"{digest}.json"
        cached = None
        if use_cache:
            try:
                cached = json.loads(cache_file.read_text())
                if cached.get("key") != key:
                    cached = None
            except (OSError, ValueError):
                cached = None
        # The cache records which checks ran ("run") and which could not
        # ("skipped": the legacy reference, functions/processing, needs
        # scikit-learn, which a [fast]-only install lacks). A skipped check
        # that has become possible since is re-run, never taken from the
        # cache (M7 item A5). A record without "checks" ran every check.
        reference = None
        if cached is not None:
            skipped = [name for name, how in (cached.get("checks") or {}).items()
                       if how != "run"]
            if skipped:
                reference = _legacy_reference()
                if reference is not None:
                    cached = None
        if cached is not None:
            verdicts = cached["kernels"]
            source = "cache"
        else:
            if reference is None:
                reference = _legacy_reference()
            checks = dict.fromkeys(KERNELS, "run")
            if reference is None:
                checks["legacy_covariance"] = "skipped"
            try:
                verdicts = _selftest_kernels(_kernels, reference)
            except Exception as exc:  # a crash is a failure, not a pass
                why = f"self-test raised {type(exc).__name__}: {exc}"
                verdicts = {name: {"status": "failed", "reason": why, "cases": 0}
                            for name in KERNELS}
            source = "run"
            try:
                cache_file.parent.mkdir(parents=True, exist_ok=True)
                tmp = cache_file.with_suffix(f".tmp{os.getpid()}")
                tmp.write_text(json.dumps({"key": key, "kernels": verdicts,
                                           "checks": checks},
                                          indent=1, sort_keys=True))
                os.replace(tmp, cache_file)
            except OSError:
                pass
        state["selftest"] = verdicts
        state["selftest_meta"] = {"source": source, "key_sha256": digest,
                                  "cache_file": str(cache_file),
                                  "seconds": time.perf_counter() - started}
        _STATE.update(state)
        return _STATE


def selftest(use_cache: bool = False) -> dict[str, Any]:
    """Run (or, with ``use_cache``, look up) the self-test; return a report."""

    if not use_cache:
        with _LOCK:
            _STATE.clear()
    state = _load(use_cache=use_cache)
    return {"numba": state["numba"], "numba_cache": state["numba_cache"],
            "kernels": state["selftest"], **state.get("selftest_meta", {})}


def _reset_for_tests() -> None:
    with _LOCK:
        _STATE.clear()


# --------------------------------------------------------------------------
# one run's view: which kernels it may use, and which it did use
# --------------------------------------------------------------------------


class FastPaths:
    """The fast paths of one run (mode ``auto``, ``off`` or ``require``).

    Scans ask :meth:`for_kind` for the kernels of their mode; the answer is
    the compiled module or ``None`` (run the numpy code). The first request
    triggers the self-test. :meth:`report` is the manifest's record: per
    kernel, whether it was used, why not, and how many times it was called.

    ``threads`` > 1 runs the threaded variants of the pair kernels on that
    many numba threads. It must not exceed numba's thread pool
    (``NUMBA_NUM_THREADS``, fixed when numba is imported): asking for more
    is an error, never a silent reduction.
    """

    def __init__(self, mode: str = "auto", warn=None, threads: int = 1) -> None:
        if mode not in FAST_PATH_MODES:
            raise ValueError(f"fast_paths must be one of {FAST_PATH_MODES}; "
                             f"got {mode!r}")
        self.mode = mode
        self.threads = int(threads)
        if self.threads < 1:
            raise ValueError(f"threads must be at least 1; got {threads}")
        self.calls = dict.fromkeys(KERNELS, 0)
        self.threaded_calls = dict.fromkeys(KERNELS, 0)
        self._thread_info: dict[str, Any] | None = None
        self._decided: dict[str, bool] = {}
        self._warned = False
        self._warn = warn or (lambda message: print(message, file=sys.stderr,
                                                    flush=True))
        # Permutation scans run in worker processes (parallel.run_in_workers):
        # how many, and per kernel how many ran without a kernel this process
        # used, with the workers' verdicts (status, reason) behind that.
        self.worker_scans = 0
        self.scans_without_kernel = dict.fromkeys(KERNELS, 0)
        self._worker_verdicts: dict[str, list[tuple[str, str]]] = {
            name: [] for name in KERNELS}

    def for_kind(self, kind: str):
        """The kernel module for a ``CallerProfile.kind``, or ``None``."""

        needed = MODE_KERNELS[kind]
        if self.mode == "off":
            return None
        state = _load()
        verdicts = state["selftest"]
        bad = [(name, verdicts[name]) for name in needed
               if verdicts[name]["status"] != "passed"]
        for name in needed:
            self._decided[name] = not bad
        if not bad:
            if self.threads > 1:
                self._check_thread_pool()
            return state["kernels"]
        detail = "; ".join(f"{name}: {v['status']} ({v.get('reason', '')})"
                           for name, v in bad)
        if self.mode == "require":
            raise FastPathUnavailable(
                f"--fast-paths require: {detail}"
            )
        if not self._warned:
            # Any status but "passed" (failed, unavailable, ...): one line
            # per run (Adversary finding 2).
            self._warned = True
            self._warn(self._fallback_warning(bad))
        return None

    def _fallback_warning(self, bad) -> str:
        """The one stderr line for ``auto`` running the numpy code."""

        groups: dict[tuple[str, str], list[str]] = {}
        for name, verdict in bad:
            key = (str(verdict.get("status")), str(verdict.get("reason", "")))
            groups.setdefault(key, []).append(name)
        detail = "; ".join(f"{', '.join(names)}: {status} ({reason})"
                           for (status, reason), names in groups.items())
        if any(status == "failed" for status, _reason in groups):
            head = "fast path self-test failed"
        else:
            head = "compiled kernels not available"
        message = (f"[eiger2] warning: {head}, using the v2.2.0 numpy code "
                   f"(same results, slower): {detail}")
        if self.threads > 1:
            message += (f"; --threads {self.threads} is not used: the numpy "
                        "code runs on one thread")
        return message

    def effective_threads(self) -> int:
        """Threads the run's kernels actually use: ``threads``, or 1 when the
        run decided to use no compiled kernel."""

        if self._decided and not any(self._decided.values()):
            return 1
        return self.threads

    def note_worker_scan(self, decided: dict[str, bool],
                         verdicts: dict[str, dict] | None = None) -> None:
        """Merge one permutation scan's kernel decisions from a worker.

        ``decided`` is the worker's ``{kernel: used}``; ``verdicts`` its
        self-test verdicts. A kernel this process decided to use and the
        worker did not counts as a scan without the kernel.
        """

        self.worker_scans += 1
        verdicts = verdicts or {}
        for name, used in decided.items():
            if self._decided.get(name) and not used:
                self.scans_without_kernel[name] += 1
                verdict = verdicts.get(name) or {}
                key = (str(verdict.get("status", "unknown")),
                       str(verdict.get("reason", "")))
                if key not in self._worker_verdicts[name]:
                    self._worker_verdicts[name].append(key)

    def worker_fallback(self) -> bool:
        return any(self.scans_without_kernel.values())

    def _worker_reason(self, name: str) -> str:
        why = "; ".join(f"worker self-test {status}: {reason}"
                        for status, reason in self._worker_verdicts[name])
        return (f"worker fallback: {self.scans_without_kernel[name]} of "
                f"{self.worker_scans} permutation scans in worker processes "
                f"ran the v2.2.0 numpy code without this kernel ({why})")

    def warn_worker_fallback(self) -> None:
        """One stderr line from the parent when any worker fell back."""

        if not self.worker_fallback():
            return
        parts = []
        for name in KERNELS:
            count = self.scans_without_kernel[name]
            if count:
                why = "; ".join(f"{status}: {reason}"
                                for status, reason in self._worker_verdicts[name])
                parts.append(f"{name} ({count} scans; worker self-test {why})")
        message = (f"[eiger2] warning: worker fallback: permutation scans in "
                   f"worker processes ran the v2.2.0 numpy code (same results, "
                   f"slower) without the compiled kernel(s) "
                   f"{', '.join(parts)}, of {self.worker_scans} scans in workers")
        self._warn(message)

    def _check_thread_pool(self) -> None:
        if self._thread_info is not None:
            return
        import numba

        pool = int(numba.config.NUMBA_NUM_THREADS)
        if self.threads > pool:
            env = os.environ.get("NUMBA_NUM_THREADS", "unset")
            raise ValueError(
                f"--threads {self.threads} exceeds numba's thread pool of "
                f"{pool} (NUMBA_NUM_THREADS={env}); set NUMBA_NUM_THREADS to "
                f"at least {self.threads}, or ask "
                f"for at most {pool} threads"
            )
        self._thread_info = {"numba_thread_pool": pool, "threading_layer": None}

    def use_threads(self, name: str) -> bool:
        """Whether kernel ``name`` should run threaded now; sets numba's
        thread count for the calling thread when it should."""

        if self.threads <= 1:
            return False
        import numba

        numba.set_num_threads(self.threads)
        self.threaded_calls[name] += 1
        return True

    def count(self, name: str, calls: int = 1) -> None:
        self.calls[name] += calls

    def report(self) -> dict[str, Any]:
        """The manifest record (``reproducibility.fast_paths``)."""

        state = _STATE if _STATE else None
        kernels: dict[str, Any] = {}
        for name in KERNELS:
            verdict = (state or {}).get("selftest", {}).get(name)
            if self.mode == "off":
                used, reason = False, "fast_paths=off"
            elif name not in self._decided:
                used, reason = False, "not needed by this run"
            elif self._decided[name]:
                used, reason = self.calls[name] > 0, ""
            else:
                used = False
                reason = (f"self-test {verdict['status']}: {verdict.get('reason', '')}"
                          if verdict else "unavailable")
            if self.scans_without_kernel[name]:
                reason = self._worker_reason(name)
            kernels[name] = {
                "used": bool(used),
                "reason": reason,
                "selftest": verdict["status"] if verdict else "not_run",
                "calls": int(self.calls[name]),
                # Permutation scans in worker processes that ran without
                # this kernel although this (the parent) process used it.
                "scans_without_kernel": int(self.scans_without_kernel[name]),
            }
        record: dict[str, Any] = {
            "mode": self.mode, "kernels": kernels,
            "worker_fallback": bool(self.worker_fallback()),
            "worker_scans": int(self.worker_scans),
        }
        threads: dict[str, Any] = {
            "requested": self.threads,
            "effective": int(self.effective_threads()),
            "threaded_calls": {k: int(v) for k, v in self.threaded_calls.items()},
        }
        if self._thread_info is not None:
            threads.update(self._thread_info)
            if any(self.threaded_calls.values()):
                try:
                    import numba

                    threads["threading_layer"] = numba.threading_layer()
                except (ImportError, ValueError):  # pragma: no cover
                    pass
        record["threads"] = threads
        if state:
            record["numba"] = state.get("numba")
            record["numba_cache"] = state.get("numba_cache")
            record["selftest"] = state.get("selftest_meta")
        return record


# --------------------------------------------------------------------------
# centred rows with their moments (mode win)
# --------------------------------------------------------------------------


class FastResiduals:
    """Centred rows plus the per-row moments the pair kernel reuses.

    Stands in for the float64 residual array in ``core``'s window and null
    code, which only reads ``.shape``, slices rows and calls
    :func:`eiger2.core._lag_statistic`. A row slice shares the parent's
    values and moments, so every pass of one scan (observed lags and every
    null replicate) reuses the moments computed once at centring.
    """

    __slots__ = ("values", "full", "s1", "s2", "kernels", "fast")

    def __init__(self, values, full, s1, s2, kernels, fast) -> None:
        self.values = values
        self.full = full
        self.s1 = s1
        self.s2 = s2
        self.kernels = kernels
        self.fast = fast

    @classmethod
    def centre(cls, matrix: np.ndarray, kernels, fast: FastPaths,
               in_place: bool = False) -> FastResiduals:
        """Centre ``matrix`` (float64; overwritten when ``in_place``)."""

        if in_place:
            values = matrix
            if (values.dtype != np.float64 or not values.flags.c_contiguous
                    or not values.flags.writeable):
                raise ValueError("in-place centring needs a writable C-contiguous "
                                 "float64 array")
        else:
            matrix = np.ascontiguousarray(matrix, dtype=np.float64)
            values = np.empty_like(matrix)
        n_rows = values.shape[0]
        full = np.empty(n_rows, dtype=np.bool_)
        s1 = np.empty(n_rows)
        s2 = np.empty(n_rows)
        if n_rows:
            kernels.centre_rows(matrix, values, full, s1, s2,
                                *pairwise_plan(values.shape[1]))
        fast.count("centre")
        return cls(values, full, s1, s2, kernels, fast)

    @property
    def shape(self) -> tuple[int, ...]:
        return self.values.shape

    def __len__(self) -> int:
        return self.values.shape[0]

    def __getitem__(self, key) -> FastResiduals:
        if not isinstance(key, slice) or key.step not in (None, 1):
            raise TypeError("FastResiduals supports contiguous row slices only")
        return FastResiduals(self.values[key], self.full[key], self.s1[key],
                             self.s2[key], self.kernels, self.fast)

    def lag_statistic(self, lag: int, statistic: str, min_paired_samples: int,
                      min_paired_fraction: float) -> np.ndarray:
        """:func:`eiger2.core._lag_statistic` from the cached moments."""

        n_rows, n_cols = self.values.shape
        n_pairs = max(n_rows - lag, 0)
        out = np.full(n_pairs, np.nan, dtype=float)
        if n_pairs:
            required = max(int(min_paired_samples),
                           int(np.ceil(min_paired_fraction * n_cols)))
            if self.fast.use_threads("pair_statistic"):
                with threaded_kernel_section():
                    self.kernels.pair_statistic_threaded(
                        self.values, self.full, self.s1, self.s2, 0, int(lag),
                        n_pairs, statistic == "correlation", required, out,
                        *pairwise_plan(n_cols), THREAD_CHUNK_PAIRS,
                    )
            else:
                self.kernels.pair_statistic(
                    self.values, self.full, self.s1, self.s2, 0, int(lag),
                    n_pairs, statistic == "correlation", required, out,
                    *pairwise_plan(n_cols),
                )
            self.fast.count("pair_statistic")
        return out


def legacy_statistic(matrix: np.ndarray, impute: bool, kernels,
                     fast: FastPaths) -> np.ndarray:
    """``covariance_blocks(_mean_impute(matrix) if impute else matrix)``."""

    matrix = np.ascontiguousarray(matrix, dtype=np.float64)
    out = np.empty(max(matrix.shape[0] - 1, 0), dtype=np.float64)
    if matrix.shape[0] >= 2:
        if fast.use_threads("legacy_covariance"):
            with threaded_kernel_section():
                kernels.legacy_covariance_threaded(
                    matrix, out, bool(impute), *pairwise_plan(matrix.shape[1]),
                    THREAD_CHUNK_PAIRS,
                )
        else:
            kernels.legacy_covariance(matrix, out, bool(impute),
                                      *pairwise_plan(matrix.shape[1]))
    fast.count("legacy_covariance")
    return out

