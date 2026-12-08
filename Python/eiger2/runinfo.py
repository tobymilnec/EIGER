"""Run metadata outside identity: execution environment, memory, reproducibility.

Three top-level manifest blocks, new in v2.3.0. ``tools/compare_runs.py``
ignores all three: they describe *how* a run executed and on what, never what
it computed.

``execution``
    The :class:`~eiger2.execution.ExecutionConfig` knobs, the process CPU time,
    the BLAS library and thread settings as detected, and the versions of the
    numerical dependencies (review finding V3-06).
``memory``
    Best-effort peak memory with the method used to measure it, which differs
    by operating system (V3-12). Nothing reads it back.
``reproducibility``
    ``rng_stream_matches_reference``: whether numpy's ``Generator`` reproduces
    frozen digests of every random stream EIGER draws (about a millisecond),
    and the self-test status of every fast path (V3-01). 2.3.0 has no fast
    paths, so that map is empty.

Every probe here is defensive: a failure records ``None`` or a reason and never
stops a run.
"""

from __future__ import annotations

import hashlib
import os
import resource
import sys
import threading
import time
import warnings
from importlib import metadata
from pathlib import Path
from typing import Any

import numpy as np

from .execution import ExecutionConfig

__all__ = [
    "GOLDEN_STREAM_DIGESTS",
    "MemoryMonitor",
    "REFERENCE_NUMPY",
    "execution_block",
    "reproducibility_block",
    "rng_stream_check",
    "stream_digests",
]

# --------------------------------------------------------------------------
# golden random streams (V3-01)
# --------------------------------------------------------------------------

#: The numpy release the golden digests were frozen from: the benchmark lock
#: file ``constraints/benchmark-2026.txt``. numpy 1.26.4 gives the same four
#: digests (checked 2026-10-20).
REFERENCE_NUMPY = "2.4.6"

#: SHA-256 of fixed draws from ``default_rng`` with EIGER's seeds, one per
#: Generator method the method uses (see :func:`stream_digests`).
GOLDEN_STREAM_DIGESTS = {
    "permuted": "e2db28065ae4fbf710af8acde654dbc50d2b926d8555b0fb4957a41eda789038",
    "random": "43172f662d1f021c8abe62b4be2f002170275d17ee276c515bc325295766a637",
    "integers": "b370d7b9c9b0b324782218af2eb45de26f148bbb9c9555a7de58992d2cce3c3f",
    "permutation": "4cc8c481c9946b6cf07024c5f031c1014f2438ff63fe38ab3fed4643ead20794",
}


def _digest(array: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def stream_digests() -> dict[str, str]:
    """SHA-256 of fixed draws from ``default_rng`` with EIGER's seeds.

    * ``permuted``: the per-CpG permutation (values-with-mask, and mask-fixed
      on a fully observed matrix), at 13 and 129 samples;
    * ``random``: the sort keys of mask-fixed on a matrix with gaps;
    * ``integers``: the distant-lag draws (``default_rng(seed + 977)``);
    * ``permutation``: the axis and null helpers in ``core``.

    Each stream uses its own generator, so the check never touches a run's.
    """

    small = np.arange(7 * 13, dtype=np.float64).reshape(7, 13) / 100.0
    wide = np.arange(3 * 129, dtype=np.float64).reshape(3, 129) / 1000.0
    out = {}
    rng = np.random.default_rng(1)
    out["permuted"] = _digest(np.concatenate([
        rng.permuted(small, axis=1).ravel(), rng.permuted(wide, axis=1).ravel(),
    ]))
    rng = np.random.default_rng(1)
    out["random"] = _digest(rng.random((7, 13)))
    rng = np.random.default_rng(1 + 977)
    out["integers"] = _digest(np.array(
        [rng.integers(1000, 5000 + 1) for _ in range(8)], dtype=np.int64
    ))
    rng = np.random.default_rng(1 + 30011)
    out["permutation"] = _digest(rng.permutation(257))
    return out


def rng_stream_check() -> dict[str, Any]:
    """Compare this numpy's streams with the golden digests."""

    started = time.perf_counter()
    try:
        digests = stream_digests()
    except Exception as exc:  # pragma: no cover - numpy without Generator
        return {"rng_stream_matches_reference": None,
                "rng_stream_error": f"{type(exc).__name__}: {exc}"}
    differing = sorted(k for k, v in GOLDEN_STREAM_DIGESTS.items()
                       if digests.get(k) != v)
    return {
        "rng_stream_matches_reference": not differing,
        "rng_stream_differing_methods": differing,
        "rng_stream_reference": f"numpy {REFERENCE_NUMPY} "
                                "(constraints/benchmark-2026.txt)",
        "rng_stream_check_seconds": time.perf_counter() - started,
    }


def reproducibility_block(fast_paths: dict[str, Any] | None = None) -> dict[str, Any]:
    """The manifest's ``reproducibility`` block.

    ``fast_paths`` is :meth:`eiger2.fastpath.FastPaths.report`: the mode,
    and per kernel whether it was used (and why not), its self-test status
    and how many times it was called.
    """

    return {
        **rng_stream_check(),
        "numpy": np.__version__,
        "fast_paths": fast_paths if fast_paths is not None else {},
    }


# --------------------------------------------------------------------------
# execution environment (V3-06)
# --------------------------------------------------------------------------

#: Environment variables that set BLAS / OpenMP thread counts.
BLAS_THREAD_VARIABLES = (
    "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS",
    "NUMBA_NUM_THREADS",
)

#: Distributions whose versions are recorded (the import name when it differs).
VERSIONED = (("numpy", "numpy"), ("pandas", "pandas"), ("scipy", "scipy"),
             ("numba", "numba"), ("scikit-learn", "sklearn"),
             ("threadpoolctl", "threadpoolctl"))


def _version(distribution: str, module: str) -> str | None:
    """Installed version without importing the module (numba imports slowly)."""

    loaded = sys.modules.get(module)
    if loaded is not None and getattr(loaded, "__version__", None):
        return str(loaded.__version__)
    try:
        return metadata.version(distribution)
    except metadata.PackageNotFoundError:
        return None
    except Exception:  # pragma: no cover - broken metadata
        return None


def _numpy_blas() -> dict[str, Any]:
    """BLAS/LAPACK numpy was built against, from its build configuration."""

    try:
        config = np.show_config(mode="dicts")
        deps = config.get("Build Dependencies", {})
        return {
            kind: {"name": (deps.get(kind) or {}).get("name"),
                   "version": (deps.get(kind) or {}).get("version")}
            for kind in ("blas", "lapack")
        }
    except Exception as exc:  # numpy < 1.25 has no mode="dicts"
        return {"error": f"{type(exc).__name__}: {exc}"}


def _threadpools() -> list[dict[str, Any]] | None:
    """Loaded BLAS/OpenMP thread pools via threadpoolctl, when installed.

    threadpoolctl is not a dependency of EIGER (it arrives with the
    ``[legacy]`` extra); without it, or for a library it cannot inspect
    (Apple Accelerate), the thread count is recorded as unknown.
    """

    try:
        import threadpoolctl
    except ImportError:
        return None
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            info = threadpoolctl.threadpool_info()
    except Exception:  # pragma: no cover - a library it cannot read
        return None
    keep = ("user_api", "internal_api", "num_threads", "version")
    return [{k: pool.get(k) for k in keep} for pool in info]


def blas_info() -> dict[str, Any]:
    """BLAS library and thread setting as detected; best effort."""

    pools = _threadpools()
    blas_threads = None
    if pools:
        counts = {p["num_threads"] for p in pools if p.get("user_api") == "blas"}
        if len(counts) == 1:
            blas_threads = counts.pop()
    return {
        "build": _numpy_blas(),
        "threads": blas_threads,
        "threads_method": (
            "threadpoolctl" if blas_threads is not None
            else "unknown (threadpoolctl absent or the library not inspectable)"
        ),
        "threadpools": pools,
        "thread_environment": {v: os.environ[v] for v in BLAS_THREAD_VARIABLES
                               if v in os.environ},
    }


def execution_block(execution: ExecutionConfig, *,
                    cpu_seconds: float | None = None) -> dict[str, Any]:
    """The manifest's ``execution`` block."""

    import platform

    return {
        **execution.to_dict(),
        "cpu_seconds": cpu_seconds,
        "blas": blas_info(),
        "versions": {"python": platform.python_version(),
                     **{d: _version(d, m) for d, m in VERSIONED}},
        "cpu_count": os.cpu_count(),
        "machine": platform.machine(),
    }


# --------------------------------------------------------------------------
# memory (V3-12)
# --------------------------------------------------------------------------

_MB = 2.0**20


def _ru_maxrss_mb(who: int) -> float | None:
    try:
        value = resource.getrusage(who).ru_maxrss
    except Exception:  # pragma: no cover
        return None
    # bytes on macOS, KiB on Linux
    return float(value / _MB if sys.platform == "darwin" else value / 1024)


def parse_proc_status(text: str) -> dict[str, float]:
    """``VmHWM``, ``VmRSS``, ``RssAnon``, ``RssFile`` (MB) from /proc/*/status."""

    out = {}
    for line in text.splitlines():
        key, _, rest = line.partition(":")
        if key in ("VmHWM", "VmRSS", "RssAnon", "RssFile", "RssShmem"):
            parts = rest.split()
            if parts and parts[0].isdigit():
                out[key] = int(parts[0]) / 1024.0  # kB -> MB
    return out


def _read_proc_status() -> dict[str, float]:
    try:
        return parse_proc_status(Path("/proc/self/status").read_text())
    except OSError:
        return {}


def cgroup_memory_peak_path(proc_cgroup: str,
                            root: Path = Path("/sys/fs/cgroup")) -> Path | None:
    """``memory.peak`` of this process's cgroup v2, from /proc/self/cgroup."""

    for line in proc_cgroup.splitlines():
        if line.startswith("0::"):
            relative = line[3:].strip().lstrip("/")
            return root / relative / "memory.peak"
    return None


def _cgroup_memory_peak_mb() -> float | None:
    try:
        path = cgroup_memory_peak_path(Path("/proc/self/cgroup").read_text())
        if path is None:
            return None
        return int(path.read_text().strip()) / _MB
    except (OSError, ValueError):
        return None


def _macos_footprint_mb() -> dict[str, float] | None:
    """``ri_phys_footprint`` / ``ri_lifetime_max_phys_footprint`` (MB).

    From ``proc_pid_rusage(getpid(), RUSAGE_INFO_V4)``. The physical footprint
    counts anonymous and dirty memory and excludes clean file-backed pages,
    so a memory-mapped input that is only read does not inflate it.
    """

    import ctypes
    import ctypes.util

    class RusageInfoV4(ctypes.Structure):
        _fields_ = [("ri_uuid", ctypes.c_uint8 * 16)] + [
            (name, ctypes.c_uint64) for name in (
                "ri_user_time", "ri_system_time", "ri_pkg_idle_wkups",
                "ri_interrupt_wkups", "ri_pageins", "ri_wired_size",
                "ri_resident_size", "ri_phys_footprint", "ri_proc_start_abstime",
                "ri_proc_exit_abstime", "ri_child_user_time",
                "ri_child_system_time", "ri_child_pkg_idle_wkups",
                "ri_child_interrupt_wkups", "ri_child_pageins",
                "ri_child_elapsed_abstime", "ri_diskio_bytesread",
                "ri_diskio_byteswritten", "ri_cpu_time_qos_default",
                "ri_cpu_time_qos_maintenance", "ri_cpu_time_qos_background",
                "ri_cpu_time_qos_utility", "ri_cpu_time_qos_legacy",
                "ri_cpu_time_qos_user_initiated",
                "ri_cpu_time_qos_user_interactive", "ri_billed_system_time",
                "ri_serviced_system_time", "ri_logical_writes",
                "ri_lifetime_max_phys_footprint", "ri_instructions",
                "ri_cycles", "ri_billed_energy", "ri_serviced_energy",
                "ri_interval_max_phys_footprint", "ri_runnable_time",
            )
        ]

    try:
        name = ctypes.util.find_library("proc") or "/usr/lib/libproc.dylib"
        libproc = ctypes.CDLL(name, use_errno=True)
        info = RusageInfoV4()
        if libproc.proc_pid_rusage(os.getpid(), 4, ctypes.byref(info)) != 0:
            return None
        return {
            "phys_footprint_mb": info.ri_phys_footprint / _MB,
            "lifetime_max_phys_footprint_mb":
                info.ri_lifetime_max_phys_footprint / _MB,
        }
    except Exception:
        return None


class MemoryMonitor:
    """Best-effort peak memory of one call, outside identity (V3-12).

    * macOS: ``proc_pid_rusage(RUSAGE_INFO_V4).ri_lifetime_max_phys_footprint``
      (anonymous and dirty memory; clean file-backed pages excluded).
    * Linux: a sampling thread reads ``RssAnon`` and ``RssFile`` from
      ``/proc/self/status`` every ``interval`` seconds (1 s by default; a
      shorter spike can be missed), plus ``VmHWM`` and, inside a cgroup v2,
      ``memory.peak``.
    * Everywhere: ``getrusage`` ``ru_maxrss`` for this process and the largest
      child (``RUSAGE_CHILDREN`` is a maximum over children, not a sum).

    Lifetime peaks (``VmHWM``, the macOS footprint, ``ru_maxrss``) cover the
    whole process, including anything before the call. The sampler only reads
    memory statistics; it never touches the data or a random generator.
    """

    def __init__(self, interval: float = 1.0) -> None:
        self.interval = float(interval)
        self._linux = sys.platform.startswith("linux") and bool(_read_proc_status())
        self._peaks: dict[str, float] = {}
        self._n_samples = 0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def _sample(self) -> None:
        status = _read_proc_status()
        for key in ("RssAnon", "RssFile"):
            if key in status:
                self._peaks[key] = max(self._peaks.get(key, 0.0), status[key])
        self._n_samples += 1

    def _loop(self) -> None:
        while not self._stop.wait(self.interval):
            self._sample()

    def __enter__(self) -> MemoryMonitor:
        if self._linux:
            self._sample()
            self._thread = threading.Thread(
                target=self._loop, name="eiger-memory-sampler", daemon=True
            )
            self._thread.start()
        return self

    def __exit__(self, *_exc) -> None:
        if self._thread is not None:
            self._stop.set()
            self._thread.join(timeout=5.0)
            self._thread = None
            self._sample()

    def report(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        if sys.platform == "darwin":
            footprint = _macos_footprint_mb()
            out["method"] = (
                "macOS proc_pid_rusage(RUSAGE_INFO_V4) "
                "ri_lifetime_max_phys_footprint (process lifetime; anonymous "
                "and dirty memory, clean file-backed pages excluded); "
                "getrusage ru_maxrss (resident, includes file-backed pages)"
            )
            out.update(footprint or {"phys_footprint_mb": None,
                                     "lifetime_max_phys_footprint_mb": None})
        elif self._linux:
            status = _read_proc_status()
            out["method"] = (
                f"Linux /proc/self/status: RssAnon and RssFile sampled every "
                f"{self.interval:g} s during the call (shorter spikes can be "
                "missed); VmHWM (process lifetime); cgroup v2 memory.peak when "
                "available; getrusage ru_maxrss"
            )
            out["rss_anon_peak_mb"] = self._peaks.get("RssAnon")
            out["rss_file_peak_mb"] = self._peaks.get("RssFile")
            out["vm_hwm_mb"] = status.get("VmHWM")
            out["n_samples"] = self._n_samples
            out["cgroup_memory_peak_mb"] = _cgroup_memory_peak_mb()
        else:
            out["method"] = "getrusage ru_maxrss only"
        out["max_rss_mb"] = _ru_maxrss_mb(resource.RUSAGE_SELF)
        out["children_max_rss_mb"] = _ru_maxrss_mb(resource.RUSAGE_CHILDREN)
        out["note"] = "best effort; outside identity"
        return out
