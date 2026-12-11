"""Worker processes for the permutation scans (2.3.1, P5), and ``auto`` counts.

v2.2.0 draws the ``B`` permuted matrices one after another from one
generator. A worker cannot start permutation ``b`` until it knows the
generator's state at that point, and ``rng.permuted`` consumes a random
number of draws (rejection sampling), so the state cannot be computed by a
jump. The parent therefore runs a **record pass**: it records
``bit_generator.state`` (the whole dict, buffered 32-bit draw included) at
the start of permutation ``b``, submits ``b`` to the pool at once, and then
advances its generator through permutation ``b`` with the same calls on a
small scratch buffer (``permuted`` consumes draws that depend on the row
length only, never on the values). For mask-fixed permutations of a matrix
with missing values the stream is one 64-bit draw per element, and the
generator is moved with ``PCG64.advance`` instead (review V3-07).

Each worker rebuilds the generator from the recorded state, runs the very
code the serial run uses (:meth:`~eiger2.coordination.PermutationJob.
scan_permutation`), and returns its scores with the state its generator
ended in, which must equal the recorded start of ``b + 1`` (or the record
pass's final state after ``B``). The results are combined in ``b`` order.

What the end-state check can and cannot see: it catches a worker that draws
for a different number of rows or columns, skips the trailing rows, or
draws after its shuffle. It cannot see an extra or missing draw *early* in
a permutation: ``permuted``'s rejection sampling re-synchronises with the
reference stream within a few draws, so the end state still matches while
the first rows differ. The guarantee against that comes from the workers
running the serial code path itself and from the block-by-block tests
(``tests/test_parallel_permutations.py``, ``tests/test_lazy_permutation.py``),
not from this check.

Workers are started with ``spawn`` (never ``fork``: numba's threading layer
and BLAS are not fork-safe), share the analysed matrix as a read-only memory
map (the input ``.npy`` itself when the run did not copy it, else a
temporary ``.npy`` in ``ExecutionConfig.temp_dir``, deleted at the end), and
run with BLAS limited to one thread (no scan calls BLAS; this only avoids
oversubscription).

Clean-up (P1 M3 fix, Adversary finding 3): any error, Ctrl-C, or a SIGTERM
to the parent (a Slurm time limit, ``scancel``) terminates the workers,
shuts the pool down and removes the temporary folder; after a SIGTERM the
parent then ends with the SIGTERM status (:class:`_SigtermCleanup`). Each
worker runs a watchdog thread that ends it about a second after its parent
is gone for any reason, SIGKILL included; only then is the temporary folder
left behind.

``auto`` counts: the CPUs come from ``SLURM_CPUS_PER_TASK`` inside a Slurm
job, else the CPU affinity mask, else the physical cores. The memory budget
is ``min(48 GiB, 0.9 x the cgroup memory limit, 0.75 x physical memory)``
minus a 6 GiB reserve (P0 protocol section 6) and the parent's own current
footprint, divided by an estimate of one worker's peak
(:func:`estimate_worker_peak_bytes`).
"""

from __future__ import annotations

import os
import pickle
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

__all__ = [
    "MEMORY_CAP_GIB", "RESERVE_GIB", "available_cores", "children_cpu_seconds",
    "estimate_worker_peak_bytes", "memory_budget", "resolve_threads",
    "run_in_workers", "workers_for_run",
]

GIB = 1024 ** 3
#: P0 section 6: the hard cap on EIGER's anonymous memory, and the reserve.
MEMORY_CAP_GIB = 48.0
RESERVE_GIB = 6.0
#: Rows of the record pass's scratch buffer (any value draws the same).
RECORD_PASS_ROWS = 4096
#: BLAS thread variables set to 1 for the workers.
_BLAS_THREAD_VARIABLES = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                          "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")


# --------------------------------------------------------------------------
# counts
# --------------------------------------------------------------------------


def _physical_cores() -> int | None:
    if sys.platform == "darwin":
        try:
            import subprocess

            out = subprocess.run(["/usr/sbin/sysctl", "-n", "hw.physicalcpu"],
                                 capture_output=True, text=True, timeout=5)
            return int(out.stdout.strip())
        except (OSError, ValueError, subprocess.SubprocessError):
            return None
    return None


def available_cores(record: dict | None = None) -> int:
    """CPUs this run may use: ``SLURM_CPUS_PER_TASK`` inside a Slurm job,
    else the CPU affinity mask (Linux), else the physical cores (macOS),
    else ``os.cpu_count()``. ``record`` receives the source."""

    record = {} if record is None else record
    slurm = os.environ.get("SLURM_CPUS_PER_TASK")
    if slurm:
        try:
            value = int(slurm)
            if value >= 1:
                record.update(cores=value, cores_source="SLURM_CPUS_PER_TASK")
                return value
        except ValueError:
            pass
    if hasattr(os, "sched_getaffinity"):
        value = len(os.sched_getaffinity(0))
        record.update(cores=value, cores_source="sched_getaffinity")
        return max(1, value)
    physical = _physical_cores()
    if physical:
        record.update(cores=physical, cores_source="hw.physicalcpu")
        return physical
    value = os.cpu_count() or 1
    record.update(cores=value, cores_source="os.cpu_count")
    return value


def _numba_pool() -> int | None:
    try:
        import numba
    except ImportError:
        return None
    return int(numba.config.NUMBA_NUM_THREADS)


def resolve_threads(execution, record: dict) -> int:
    """``execution.threads`` as a number. ``auto``: 1 without compiled
    kernels or when ``workers`` is ``auto`` too, else the available CPUs
    divided by the workers, at most numba's thread pool."""

    requested = execution.threads
    record["threads_requested"] = requested
    if requested != "auto":
        record["threads"] = int(requested)
        return int(requested)
    if execution.fast_paths == "off" or execution.workers == "auto":
        threads = 1
        record["threads_reason"] = ("fast_paths=off" if execution.fast_paths == "off"
                                    else "workers=auto: one thread per worker")
    else:
        cores = available_cores(record)
        threads = max(1, cores // int(execution.workers))
        pool = _numba_pool()
        if pool is None:
            threads = 1
            record["threads_reason"] = "numba is not installed"
        elif threads > pool:
            threads = pool
            record["threads_reason"] = f"numba thread pool {pool}"
        else:
            record["threads_reason"] = f"{cores} cores / {execution.workers} workers"
    record["threads"] = threads
    return threads


def _cgroup_memory_limit(proc_cgroup: str = "/proc/self/cgroup",
                         root: str = "/sys/fs/cgroup") -> int | None:
    """The tightest cgroup memory limit over this process's cgroup and its ancestors.

    Slurm sets the limit on the job's cgroup (``.../job_N``) while the process
    lives in a leaf below it (``.../step_batch/task_0``, or v2's
    ``.../user/task_0``), whose own ``memory.max`` is ``max``. So every level
    from the leaf up to the root is read and the smallest limit wins (v2
    ``memory.max``, v1 ``memory.limit_in_bytes``; v1's "unlimited" is a huge
    number and is ignored). None when no level sets a limit.
    """

    try:
        text = Path(proc_cgroup).read_text()
    except OSError:
        return None
    base = Path(root)
    limits = []
    for line in text.splitlines():
        parts = line.split(":", 2)
        if len(parts) != 3:
            continue
        relative = Path(parts[2].strip().lstrip("/"))
        if parts[0] == "0" and parts[1] == "":
            mount, name = base, "memory.max"
        elif "memory" in parts[1].split(","):
            mount, name = base / "memory", "memory.limit_in_bytes"
        else:
            continue
        levels = [relative, *relative.parents]   # leaf ... Path(".")
        for level in levels:
            try:
                value = (mount / level / name).read_text().strip()
            except OSError:
                continue
            if value and value != "max":
                try:
                    limit = int(value)
                except ValueError:
                    continue
                if 0 < limit < 2 ** 60:
                    limits.append(limit)
    return min(limits) if limits else None


def _physical_memory() -> int | None:
    try:
        return int(os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE"))
    except (ValueError, OSError, AttributeError):
        return None


def _current_footprint() -> int:
    """This process's anonymous memory now (bytes; 0 if unknown)."""

    from .runinfo import _macos_footprint_mb, _read_proc_status

    if sys.platform == "darwin":
        footprint = _macos_footprint_mb()
        if footprint:
            return int(footprint["phys_footprint_mb"] * 2 ** 20)
        return 0
    status = _read_proc_status()
    return int(status.get("RssAnon", 0.0) * 2 ** 20) if status else 0


def memory_budget(record: dict | None = None) -> int:
    """Bytes the workers may use together (see the module docstring)."""

    record = {} if record is None else record
    caps = {"protocol_cap": int(MEMORY_CAP_GIB * GIB)}
    cgroup = _cgroup_memory_limit()
    if cgroup:
        caps["cgroup_limit_x0.9"] = int(0.9 * cgroup)
    physical = _physical_memory()
    if physical:
        caps["physical_x0.75"] = int(0.75 * physical)
    source = min(caps, key=caps.get)
    cap = caps[source]
    reserve = min(int(RESERVE_GIB * GIB), cap // 2)
    parent = _current_footprint()
    budget = max(0, cap - reserve - parent)
    record.update({
        "memory_cap_gib": round(cap / GIB, 3), "memory_cap_source": source,
        "cgroup_limit_gib": None if not cgroup else round(cgroup / GIB, 3),
        "reserve_gib": round(reserve / GIB, 3),
        "parent_footprint_gib": round(parent / GIB, 3),
        "budget_gib": round(budget / GIB, 3),
    })
    return budget


#: The per-worker peak model (bytes). A fixed interpreter + numpy + numba
#: overhead, per-location tables (the location frame and the eligibility
#: arrays), and the scan's working set in units of the largest chromosome
#: block: win holds the padded block in float64 and its centred moments
#: (``WIN_BLOCK64_FACTOR`` x the block in float64) plus the pipe's pieces in
#: the storage dtype (up to one block queued); adj streams float64 chunks
#: of ``SCAN_BLOCK_BYTES`` plus the pipe's pieces. Measured in P1 M3 on the
#: Mac (REVIEW_P1_M3.md, "per-worker memory"): chr1 n = 374 float32 win
#: 9.9 GB (model 14.0), chr1 n = 100 float64 win 2.3 GB (model 4.9),
#: chr1 n = 374 float32 adj 0.9 GB (model 4.1), synthetic 200k x 100 win
#: 0.43 GB (model 0.8).
WORKER_OVERHEAD_BYTES = 400 * 2 ** 20
WORKER_BYTES_PER_LOCATION = 48
WIN_BLOCK64_FACTOR = 1.5
ADJ_CHUNKS_IN_FLIGHT = 3


def estimate_worker_peak_bytes(job) -> int:
    """An upper estimate of one worker's anonymous memory for ``job``."""

    from .coordination import SCAN_BLOCK_BYTES

    n_rows, n_cols = job.base.shape
    blocks = job.geometry.blocks()
    largest = max((e - s for _n, s, e in blocks), default=n_rows)
    item = np.dtype(job.base.dtype).itemsize
    block64 = largest * n_cols * 8
    queued = largest * n_cols * item
    if not job.lazy:
        working = n_rows * n_cols * (item + 2 * 8)        # whole-matrix buffers
    elif job.profile.kind == "legacy":
        working = ADJ_CHUNKS_IN_FLIGHT * min(block64, SCAN_BLOCK_BYTES) + queued
    else:
        working = int(WIN_BLOCK64_FACTOR * block64) + queued
    return int(WORKER_OVERHEAD_BYTES + WORKER_BYTES_PER_LOCATION * n_rows + working)


def workers_for_run(execution, job, threads: int, record: dict) -> int:
    """The worker processes for this run's permutation scans (1: none).

    A number is used as given, but never more than ``B``. ``auto``: as many
    as the memory budget holds at the estimated per-worker peak, at most the
    available CPUs divided by ``threads``, at most ``B``, at least 1.
    """

    b_total = job.n_permutations
    requested = execution.workers
    record["workers_requested"] = requested
    if requested != "auto":
        workers = max(1, min(int(requested), b_total))
        if workers != int(requested):
            record["workers_reason"] = f"at most B = {b_total}"
        record["workers"] = workers
        return workers
    cores = available_cores(record)
    per_worker = estimate_worker_peak_bytes(job)
    budget = memory_budget(record)
    by_memory = budget // per_worker if per_worker else cores
    by_cpu = max(1, cores // max(1, threads))
    workers = int(max(1, min(by_memory, by_cpu, b_total)))
    record.update({
        "worker_peak_estimate_gib": round(per_worker / GIB, 3),
        "workers_by_memory": int(by_memory), "workers_by_cpu": int(by_cpu),
        "workers": workers,
    })
    return workers


def children_cpu_seconds() -> float:
    import resource

    usage = resource.getrusage(resource.RUSAGE_CHILDREN)
    return float(usage.ru_utime + usage.ru_stime)


# --------------------------------------------------------------------------
# the shared matrix
# --------------------------------------------------------------------------


def _memmap_root(array: np.ndarray):
    """The read-only (``mode="r"``) ``np.memmap`` that ``array`` is exactly,
    or None."""

    import mmap

    node = array
    while node is not None:
        if isinstance(node, np.memmap) and isinstance(node.base, mmap.mmap):
            break
        node = getattr(node, "base", None)
        if not isinstance(node, np.ndarray):
            return None
    if node is None or not getattr(node, "filename", None):
        return None
    # Only a read-only map holds what is in the file. A copy-on-write map
    # ("c") may hold changes the file does not, and a worker re-opening the
    # file would scan other values than the parent (M7 item A1).
    if getattr(node, "mode", None) != "r":
        return None
    same = (array.shape == node.shape and array.dtype == node.dtype
            and array.flags.c_contiguous and node.flags.c_contiguous
            and array.__array_interface__["data"][0]
            == node.__array_interface__["data"][0])
    return node if same else None


def _share_matrix(base: np.ndarray, tmp: Path | None, record: dict):
    """How a worker opens ``base``: the input file itself when ``base`` is
    exactly a memory-mapped ``.npy``, else a new ``.npy`` in ``tmp``."""

    root = _memmap_root(base)
    if root is not None:
        record["matrix_shared_as"] = "input memory map"
        return {"path": os.fspath(root.filename), "offset": int(root.offset),
                "dtype": base.dtype.str, "shape": tuple(base.shape)}
    if tmp is None:  # pragma: no cover - the caller always passes one
        raise ValueError("a temporary directory is needed to share the matrix")
    need = int(base.nbytes) + 256 * 2 ** 20
    free = shutil.disk_usage(tmp).free
    if free < need:
        raise ValueError(
            f"workers need a {base.nbytes / GIB:.2f} GiB copy of the analysed "
            f"matrix in {tmp}, which has {free / GIB:.2f} GiB free; set "
            "--temp-dir to a larger disk, or run with --workers 1"
        )
    path = tmp / "matrix.npy"
    np.save(path, base, allow_pickle=False)
    view = np.load(path, mmap_mode="r")
    record["matrix_shared_as"] = "temporary .npy"
    record["temporary_matrix_gib"] = round(base.nbytes / GIB, 3)
    spec = {"path": os.fspath(path), "offset": int(view.offset),
            "dtype": view.dtype.str, "shape": tuple(view.shape)}
    del view
    return spec


# --------------------------------------------------------------------------
# the worker side
# --------------------------------------------------------------------------

_WORKER: dict[str, Any] = {}

#: Module-level block sizes a run may change (tests and the differential
#: driver force small ones). Workers start from a fresh import, so the
#: parent's values are copied into them; none of them changes a result.
_TUNABLES = (
    ("coordination", "FINITE_BLOCK_ROWS"), ("coordination", "FINITE_BLOCK_BYTES"),
    ("coordination", "SCAN_BLOCK_ROWS"), ("coordination", "SCAN_BLOCK_BYTES"),
    ("coordination", "PIPE_AHEAD_ROWS"), ("core", "CENTRE_BLOCK_ROWS"),
    ("core", "CENTRE_BLOCK_BYTES"), ("fastpath", "THREAD_CHUNK_PAIRS"),
)


def _tunables() -> dict[str, Any]:
    import importlib

    return {f"{m}.{name}": getattr(importlib.import_module(f"eiger2.{m}"), name)
            for m, name in _TUNABLES}


def _apply_tunables(values: dict[str, Any]) -> None:
    import importlib

    for key, value in values.items():
        module, name = key.split(".")
        setattr(importlib.import_module(f"eiger2.{module}"), name, value)


def _process_peak_mb() -> float | None:
    from .runinfo import _macos_footprint_mb, _read_proc_status

    if sys.platform == "darwin":
        footprint = _macos_footprint_mb()
        return footprint["lifetime_max_phys_footprint_mb"] if footprint else None
    status = _read_proc_status()
    return status.get("VmHWM") if status else None


#: Seconds between the worker watchdog's checks that the parent is alive.
WATCHDOG_INTERVAL_S = 1.0
#: Exit status of a worker whose parent has gone.
ORPHAN_EXIT_STATUS = 75


def _parent_watchdog(parent_pid: int, interval: float = WATCHDOG_INTERVAL_S) -> None:
    """End this worker when its parent is gone (any cause, SIGKILL included).

    A daemon thread compares ``os.getppid()`` with the parent's pid about once
    a second; a re-parented worker exits at once without clean-up (the
    kernels release the GIL, so the thread runs during a scan too).
    """

    import threading

    def watch() -> None:
        while True:
            time.sleep(interval)
            if os.getppid() != parent_pid:
                os._exit(ORPHAN_EXIT_STATUS)

    threading.Thread(target=watch, name="eiger2-parent-watchdog",
                     daemon=True).start()


def _init_worker(spec: dict) -> None:
    """Open the shared matrix and rebuild the job (once per worker)."""

    from .coordination import PermutationJob, ScanGeometry
    from .fastpath import FastPaths

    if spec.get("parent_pid"):
        _parent_watchdog(int(spec["parent_pid"]))
    _apply_tunables(spec["tunables"])
    matrix = spec["matrix"]
    base = np.memmap(matrix["path"], dtype=np.dtype(matrix["dtype"]), mode="r",
                     offset=matrix["offset"], shape=matrix["shape"], order="C")
    with open(spec["frame_path"], "rb") as handle:
        frame, cache = pickle.load(handle)
    for value in cache.values():
        if isinstance(value, np.ndarray):
            value.setflags(write=False)
    geometry = ScanGeometry(frame)
    geometry._cache = cache
    # The worker's own fallback line is not printed: each scan's decision
    # and verdict go back to the parent, which records them in the manifest
    # and prints one warning line for the run (P1 M3 fix, finding 1).
    fast = (FastPaths(spec["fast_mode"], threads=spec["threads"],
                      warn=lambda _message: None)
            if spec["fast_mode"] is not None else None)
    _WORKER["job"] = PermutationJob(
        base=base, frame=frame, profile=spec["profile"], config=spec["config"],
        fast=fast, geometry=geometry, low_memory=spec["low_memory"],
        lazy=spec["lazy"], all_observed=spec["all_observed"],
    )
    _WORKER["pipeline"] = bool(spec["pipeline"])
    # Test hook (tests/test_parallel_permutations.py): "<kind>:<b>" makes
    # permutation b fail inside the worker: "raise" an error, "exit" the
    # process, or "draw" one extra random number after the scan.
    fault = os.environ.get("_EIGER2_WORKER_FAULT", "")
    kind, _sep, at = fault.partition(":")
    _WORKER["fault"] = (kind, int(at)) if kind and at.isdigit() else None


def _scan_task(b: int, state: dict) -> dict:
    """Permutation ``b`` from the recorded generator state ``state``."""

    from .coordination import scan_lookback

    job = _WORKER["job"]
    fast = job.fast
    calls = dict(fast.calls) if fast is not None else {}
    threaded = dict(fast.threaded_calls) if fast is not None else {}
    cpu = time.process_time()
    rng = np.random.Generator(np.random.PCG64())
    rng.bit_generator.state = state
    reply: dict[str, Any] = {"b": b, "pid": os.getpid()}
    fault = _WORKER.get("fault")
    if fault is not None and fault == ("exit", b):
        os._exit(3)
    try:
        if fault is not None and fault == ("raise", b):
            raise MemoryError("simulated worker failure")
        if _WORKER["pipeline"] and job.lazy:
            pipe = job.new_pipe(rng, 1)
            try:
                rows = pipe.rows(1, keep_rows=scan_lookback(job.profile))
                areas, row = job.scan_permutation(b, rows=rows)
                pipe.wait()
            finally:
                pipe.close()
        else:
            areas, row = job.scan_permutation(b, rng=rng)
        if fault is not None and fault == ("draw", b):
            rng.random()
        reply["end_state"] = rng.bit_generator.state
    except Exception as exc:  # noqa: BLE001 - reported to the parent
        import traceback

        reply["error"] = (type(exc).__name__, str(exc), traceback.format_exc())
        return reply
    reply.update(areas=areas, row=row, cpu_seconds=time.process_time() - cpu,
                 peak_mb=_process_peak_mb(), tunables=_tunables())
    if fast is not None:
        reply["calls"] = {k: v - calls.get(k, 0) for k, v in fast.calls.items()}
        reply["threaded_calls"] = {k: v - threaded.get(k, 0)
                                   for k, v in fast.threaded_calls.items()}
        reply["kernels_decided"] = dict(fast._decided)
        from .fastpath import _STATE

        selftest = _STATE.get("selftest") or {}
        reply["kernel_verdicts"] = {
            name: {"status": (selftest.get(name) or {}).get("status", "not_run"),
                   "reason": (selftest.get(name) or {}).get("reason", "")}
            for name in fast._decided}
    return reply


# --------------------------------------------------------------------------
# the parent side
# --------------------------------------------------------------------------


def advance_one_permutation(rng: np.random.Generator, n_rows: int, n_cols: int,
                            shortcut: bool) -> None:
    """Move ``rng`` through one permutation of an ``n_rows x n_cols`` matrix
    exactly as :func:`~eiger2.coordination.permute_rows_into` does.

    ``shortcut`` (``rng.permuted`` row by row): the same ``permuted`` calls
    on a scratch buffer; the draws depend on the row length only. Otherwise
    (mask-fixed sort keys, one ``rng.random`` double per element):
    ``PCG64.advance`` by ``n_rows * n_cols``.
    """

    if not shortcut:
        rng.bit_generator.advance(int(n_rows) * int(n_cols))
        return
    step = max(1, min(RECORD_PASS_ROWS, n_rows))
    scratch = np.zeros((step, n_cols))
    for start in range(0, n_rows, step):
        rows = min(step, n_rows - start)
        rng.permuted(scratch[:rows], axis=1, out=scratch[:rows])


class _BlasOneThread:
    """BLAS thread variables set to 1 while the pool starts its workers."""

    def __enter__(self):
        self.saved = {k: os.environ.get(k) for k in _BLAS_THREAD_VARIABLES}
        for key in _BLAS_THREAD_VARIABLES:
            os.environ[key] = "1"
        return self

    def __exit__(self, *_exc):
        for key, value in self.saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


class _Terminated(BaseException):
    """SIGTERM reached the parent while its workers ran."""


class _SigtermCleanup:
    """SIGTERM handling for the duration of a worker run (P1 M3 fix, F3).

    Python's default SIGTERM action ends the process without running
    ``finally`` blocks, which orphaned the workers and left the temporary
    matrix copy behind. While the run is inside this context, SIGTERM raises
    :class:`_Terminated` in the main thread, so the run's own clean-up runs
    (terminate the workers, shut the pool down, remove the temporary folder);
    on leaving, the previous handler is restored and, if SIGTERM arrived, the
    signal is sent again so the process ends with the SIGTERM status (-15,
    143 from a shell) under the default action. A SIGTERM that arrives while
    clean-up is already running is held until clean-up ends.

    Nothing is installed when the run is not on the main thread
    (``signal.signal`` cannot be called there) or when SIGTERM is ignored;
    ``record["sigterm_handler"]`` says which.
    """

    def __init__(self, record: dict) -> None:
        self.record = record
        self.installed = False
        self.received = False
        self.cleaning = False
        self.previous = None

    def __enter__(self):
        import signal
        import threading

        if threading.current_thread() is not threading.main_thread():
            self.record["sigterm_handler"] = "not installed: not the main thread"
            return self
        previous = signal.getsignal(signal.SIGTERM)
        if previous == signal.SIG_IGN:
            self.record["sigterm_handler"] = "not installed: SIGTERM is ignored"
            return self
        self.previous = previous
        signal.signal(signal.SIGTERM, self._handle)
        self.installed = True
        self.record["sigterm_handler"] = "installed"
        return self

    def _handle(self, _signum, _frame) -> None:
        if self.received:
            return
        self.received = True
        if not self.cleaning:
            raise _Terminated()

    def __exit__(self, _type, _value, _trace):
        import signal

        if not self.installed:
            return False
        previous = signal.SIG_DFL if self.previous is None else self.previous
        signal.signal(signal.SIGTERM, previous)
        self.installed = False
        if self.received:
            self.record["terminated_by"] = "SIGTERM"
            os.kill(os.getpid(), signal.SIGTERM)
            # Only reached when the previous handler is a Python function
            # that returned: the run still must not go on.
            from .coordination import PermutationScanError

            raise PermutationScanError(
                "the permutation scans were stopped by SIGTERM; no FDR is "
                "reported for an incomplete set of permutation scans")
        return False


#: Seconds the parent waits for a result before checking for signals again.
_DRAIN_POLL_S = 0.5


def run_in_workers(job, *, workers: int, execution, say, resolved: dict):
    """Permutations ``1..B`` in ``workers`` spawn processes.

    Returns ``(outcomes, states)`` as the in-process runner does: the
    outcomes in ``b`` order, and the recorded generator states (``B + 1``).
    Raises :class:`~eiger2.coordination.PermutationScanError` if any
    permutation fails, a worker dies, or a worker's generator ends anywhere
    but at the recorded start of the next permutation.
    """

    import multiprocessing
    from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
    from concurrent.futures.process import BrokenProcessPool

    from .coordination import (
        PermutationScanError,
        _plain,
        _Progress,
        permutation_failed,
    )

    b_total = job.n_permutations
    n_rows, n_cols = job.base.shape
    shortcut = (job.config.mask_mode == "values_with_mask") or bool(job.all_observed)
    info: dict[str, Any] = {"start_method": "spawn", "workers": workers}
    resolved["worker_run"] = info
    tmp: Path | None = None
    executor = None
    progress = _Progress(say, b_total)
    results: dict[int, dict] = {}
    states: list[dict] = []
    futures: dict = {}

    def failed(b: int, name: str, message: str) -> PermutationScanError:
        return PermutationScanError(
            f"permutation scan {b} of {b_total} failed ({name}: {message}); no "
            "FDR is reported for an incomplete set of permutation scans"
        )

    def died(b: int, exc: BaseException) -> PermutationScanError:
        return permutation_failed(b, b_total, RuntimeError(
            f"a worker process died ({exc}); the most likely cause is that the "
            f"operating system killed it for lack of memory (out of memory). "
            f"Run with fewer --workers, or request more memory"))

    def collect(done) -> None:
        for future in done:
            b = futures.pop(future)
            try:
                reply = future.result()
            except BrokenProcessPool as exc:
                raise died(b, exc) from exc
            except Exception as exc:  # noqa: BLE001
                raise permutation_failed(b, b_total, exc) from exc
            if "error" in reply:
                name, message, trace = reply["error"]
                info["failed_traceback"] = trace
                raise failed(b, name, message)
            results[b] = reply
            progress.done(len(results), reply["row"]["n_regions"])

    guard = _SigtermCleanup(info)
    with guard:
        try:
            # Inside the guarded block, so that any failure after it removes
            # it (M7 item A3).
            tmp = Path(tempfile.mkdtemp(prefix="eiger2-workers-",
                                        dir=execution.temp_dir or None))
            spec = {
                "matrix": _share_matrix(job.base, tmp, info),
                "frame_path": os.fspath(tmp / "frame.pickle"),
                "profile": job.profile, "config": job.config,
                "fast_mode": job.fast.mode if job.fast is not None else None,
                "threads": job.fast.threads if job.fast is not None else 1,
                "low_memory": job.low_memory, "lazy": job.lazy,
                "all_observed": job.all_observed,
                "pipeline": bool(execution.pipeline),
                "tunables": _tunables(),
                "parent_pid": os.getpid(),
            }
            job.geometry.blocks()
            with open(spec["frame_path"], "wb") as handle:
                pickle.dump((job.frame, dict(job.geometry._cache)), handle,
                            protocol=pickle.HIGHEST_PROTOCOL)
            # The threads the kernels will use: 1 when this run decided to
            # use no compiled kernel (Adversary finding 2).
            threads = (job.fast.effective_threads() if job.fast is not None else 1)
            say(f"permutations: {workers} worker processes (spawn), "
                f"{threads} thread(s) each; matrix shared as "
                f"{info['matrix_shared_as']}")
            context = multiprocessing.get_context("spawn")
            with _BlasOneThread():
                executor = ProcessPoolExecutor(max_workers=workers,
                                               mp_context=context,
                                               initializer=_init_worker,
                                               initargs=(spec,))
                rng = np.random.default_rng(job.config.permutation_seed)
                t0 = time.perf_counter()
                for b in range(1, b_total + 1):
                    states.append(rng.bit_generator.state)
                    try:
                        future = executor.submit(_scan_task, b, states[-1])
                    except BrokenProcessPool as exc:
                        # A worker died while the parent was still recording
                        # (M7 item A2): the same error as a dead worker's
                        # result, not a raw traceback.
                        raise died(b, exc) from exc
                    futures[future] = b
                    advance_one_permutation(rng, n_rows, n_cols, shortcut)
                    collect([f for f in list(futures) if f.done()])
                states.append(rng.bit_generator.state)
                info["record_pass_s"] = time.perf_counter() - t0
                info["record_pass"] = ("permuted on scratch" if shortcut
                                       else "PCG64.advance")
                while futures:
                    # A timeout, so that a signal handler runs promptly: on
                    # macOS a lock wait without one is not interrupted.
                    done, _pending = wait(list(futures), timeout=_DRAIN_POLL_S,
                                          return_when=FIRST_COMPLETED)
                    collect(done)
        except BaseException:
            guard.cleaning = True
            if executor is not None:
                for process in list(getattr(executor, "_processes", {}).values()):
                    process.terminate()
                executor.shutdown(wait=True, cancel_futures=True)
                executor = None
            raise
        finally:
            guard.cleaning = True
            if executor is not None:
                if sys.exc_info()[0] is not None:
                    for process in list(getattr(executor, "_processes", {}).values()):
                        process.terminate()
                    executor.shutdown(wait=True, cancel_futures=True)
                else:
                    executor.shutdown(wait=True)
            if tmp is not None:
                shutil.rmtree(tmp, ignore_errors=True)

    # Every worker's generator must end where the next permutation starts.
    mismatched = [b for b in range(1, b_total + 1)
                  if _plain(results[b]["end_state"]) != _plain(states[b])]
    if mismatched:
        raise PermutationScanError(
            f"worker generator states differ from the recorded stream after "
            f"permutation(s) {mismatched[:10]}; no FDR is reported"
        )
    info["states_checked"] = b_total
    fast = job.fast
    fallbacks = 0
    for b in range(1, b_total + 1):
        reply = results[b]
        if fast is not None:
            for name, count in reply.get("calls", {}).items():
                fast.calls[name] += count
            for name, count in reply.get("threaded_calls", {}).items():
                fast.threaded_calls[name] += count
            if any(fast._decided.get(k) != v
                   for k, v in reply.get("kernels_decided", {}).items()):
                fallbacks += 1
            fast.note_worker_scan(reply.get("kernels_decided", {}),
                                  reply.get("kernel_verdicts", {}))
    if fast is not None:
        fast.warn_worker_fallback()
    peaks = [r["peak_mb"] for r in results.values() if r.get("peak_mb") is not None]
    info.update({
        "worker_pids": len({r["pid"] for r in results.values()}),
        "worker_cpu_seconds": float(sum(r["cpu_seconds"] for r in results.values())),
        "worker_peak_mb_max": max(peaks) if peaks else None,
        "worker_peak_mb_method": ("macOS lifetime max phys_footprint"
                                  if sys.platform == "darwin" else
                                  "Linux VmHWM (includes mapped input pages)"),
        "fast_path_decision_differs": fallbacks,
        "tunables_match_parent": all(r["tunables"] == spec["tunables"]
                                     for r in results.values()),
    })
    outcomes = [(results[b]["areas"], results[b]["row"]) for b in range(1, b_total + 1)]
    return outcomes, states
