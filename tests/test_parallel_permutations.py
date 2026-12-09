"""P1 M3: the permutation pipe (P-pipe) and worker processes (P5).

Fail-safe 3 of the P1 design spec: any change that touches the permutation
order must pass a bitwise test of every permuted block and of
``bit_generator.state`` at each permutation start, against v2.2.0's
``permute_rows_into`` (copied verbatim in ``test_lazy_permutation``). Here:

* the pipe's provider, block by block and state by state, for both modes,
  both mask modes, with and without missing values, float64 and float32,
  several chunk sizes and producer look-ahead limits;
* the workers' record pass (:func:`eiger2.parallel.advance_one_permutation`),
  state by state, for every sample count at a branch of the shuffle and the
  mask-fixed ``advance`` path;
* whole runs with workers {1, 3, 8} x threads {1, 4} x both mask modes x both
  modes against the serial numpy run (``fast_paths="off"``, no pipe);
* failure paths in real ``spawn`` workers: an error, a dead worker, an extra
  random draw (caught by the end-state check), a full temporary disk;
* the threaded-kernel guard (M2 review nit N3), and ``auto`` counts.
"""

from __future__ import annotations

import sys
import threading
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[0] / "Python"))
sys.path.insert(0, str(HERE))

from region_fdr_data import make_dataset  # noqa: E402
from test_lazy_permutation import (  # noqa: E402
    Recorder,
    _base,
    _frame,
    permute_rows_into_v220,
)

import eiger2.coordination as coordination  # noqa: E402
import eiger2.parallel as parallel  # noqa: E402
from eiger2 import ExecutionConfig, RegionFdrConfig  # noqa: E402
from eiger2.coordination import (  # noqa: E402
    LEGACY,
    NEWER,
    PermutationPipe,
    PermutationScanError,
    ScanGeometry,
    call_coordinated_regions,
    scan_by_chromosome,
    scan_lookback,
)

numba = pytest.importorskip("numba")


def _profile(mode):
    return replace(NEWER, null_min_lag=50) if mode == "win" else LEGACY


@pytest.fixture
def small_scan_chunks(monkeypatch):
    monkeypatch.setattr(coordination, "SCAN_BLOCK_ROWS", 50)
    import eiger2.core as core

    monkeypatch.setattr(core, "CENTRE_BLOCK_ROWS", 37)


# --------------------------------------------------------------------------
# the pipe, block by block and state by state
# --------------------------------------------------------------------------


def compare_pipe(base, profile, mask_mode, *, chunk_rows, ahead_rows,
                 n_permutations=3):
    all_observed = (bool(np.isfinite(base).all())
                    if mask_mode == "mask_fixed" else None)
    frame = _frame()
    blocks = ScanGeometry(frame).blocks()
    reference_rng = np.random.default_rng(7)
    buffer = np.empty_like(base)
    reference_states = []
    problems: list[str] = []
    pipe = PermutationPipe(base, np.random.default_rng(7), mask_mode,
                           blocks=blocks, n_permutations=n_permutations,
                           all_observed=all_observed, chunk_rows=chunk_rows,
                           ahead_rows=ahead_rows)
    with pipe:
        for b in range(1, n_permutations + 1):
            reference_states.append(reference_rng.bit_generator.state)
            permute_rows_into_v220(base, buffer, reference_rng, mask_mode,
                                   chunk_rows=chunk_rows,
                                   all_observed=all_observed)
            rows = pipe.rows(b, keep_rows=scan_lookback(profile))
            recorder = Recorder(rows)
            scan_by_chromosome(recorder, frame, profile, seed=b, low_memory=True)
            rows.finish()
            if not recorder.blocks:
                problems.append(f"permutation {b}: no block was requested")
            for a, stop, block in recorder.blocks:
                expected = np.asarray(buffer[a:stop], dtype=float)
                if block.dtype != np.float64 or block.tobytes() != expected.tobytes():
                    problems.append(f"permutation {b}: rows {a}:{stop} differ")
        reference_states.append(reference_rng.bit_generator.state)
        states = pipe.wait()
    if states != reference_states:
        problems.append("recorded generator states differ")
    if pipe.peak_queued_rows > max(pipe.ahead_rows, max(e - s for s, e in pipe.pieces)):
        problems.append(f"queue held {pipe.peak_queued_rows} rows")
    return problems


@pytest.mark.usefixtures("small_scan_chunks")
@pytest.mark.parametrize("mode", ["win", "adj"])
@pytest.mark.parametrize("mask_mode,missing", [
    ("values_with_mask", 0.1), ("values_with_mask", 0.0),
    ("mask_fixed", 0.1), ("mask_fixed", 0.0),
])
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("chunk_rows,ahead_rows", [
    (200_000, None), (100, 1), (7, 250), (1, 3),
])
def test_pipe_blocks_and_states_match_v220(mode, mask_mode, missing, dtype,
                                           chunk_rows, ahead_rows):
    base = _base(9 if mode == "win" else 6, missing, dtype)
    assert compare_pipe(base, _profile(mode), mask_mode, chunk_rows=chunk_rows,
                        ahead_rows=ahead_rows) == []


def test_pipe_catches_a_piece_for_the_wrong_permutation():
    base = _base(6, 0.0, np.float64)
    blocks = ScanGeometry(_frame()).blocks()
    with PermutationPipe(base, np.random.default_rng(1), "values_with_mask",
                         blocks=blocks, n_permutations=2) as pipe:
        rows = pipe.rows(2)
        with pytest.raises(RuntimeError, match="expected permutation 2 row 0, "
                                               "got permutation 1 row 0"):
            rows(0, 5)


def test_pipe_reports_a_drawing_error(monkeypatch):
    base = _base(6, 0.1, np.float64)
    calls = {"n": 0}
    real = coordination._mask_fixed_rows

    def flaky(*args):
        calls["n"] += 1
        if calls["n"] == 3:
            raise MemoryError("simulated")
        return real(*args)

    monkeypatch.setattr(coordination, "_mask_fixed_rows", flaky)
    blocks = ScanGeometry(_frame()).blocks()
    with PermutationPipe(base, np.random.default_rng(1), "mask_fixed",
                         blocks=blocks, n_permutations=1, chunk_rows=100) as pipe:
        rows = pipe.rows(1)
        with pytest.raises(RuntimeError, match="drawing failed .MemoryError"):
            rows.finish()


def test_a_failed_scan_stops_the_pipe_thread(monkeypatch):
    betas, locations = make_dataset(seed=3, n_samples=12,
                                    chromosomes=(("chr1", 1500), ("chr2", 900)))
    real = coordination.scan_by_chromosome
    calls = {"n": 0}

    def flaky(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 3:      # observed + 1 permutation succeed
            raise MemoryError("simulated")
        return real(*args, **kwargs)

    monkeypatch.setattr(coordination, "scan_by_chromosome", flaky)
    monkeypatch.setattr(coordination, "PIPE_AHEAD_ROWS", 10)
    with pytest.raises(PermutationScanError, match="permutation scan 2 of 6"):
        call_coordinated_regions(betas, locations,
                                 config=RegionFdrConfig(profile=LEGACY,
                                                        fdr_replicates=6,
                                                        axis_mode="off"))
    alive = [t for t in threading.enumerate()
             if t.name == "eiger2-permutation-pipe"]
    for thread in alive:
        thread.join(timeout=5)
    assert not any(t.is_alive() for t in alive)


# --------------------------------------------------------------------------
# the record pass
# --------------------------------------------------------------------------


@pytest.mark.parametrize("n_cols", [1, 2, 3, 5, 8, 9, 16, 100, 129, 374, 517])
@pytest.mark.parametrize("n_rows", [1, 4095, 4097, 9000])
def test_record_pass_follows_the_permuted_stream(n_rows, n_cols):
    x = np.random.default_rng(0).random((n_rows, n_cols)).astype(np.float32)
    reference = np.random.default_rng(11)
    recorded = np.random.default_rng(11)
    out = np.empty_like(x)
    for _b in range(2):
        permute_rows_into_v220(x, out, reference, "values_with_mask",
                               chunk_rows=1_000)
        parallel.advance_one_permutation(recorded, n_rows, n_cols, True)
        assert recorded.bit_generator.state == reference.bit_generator.state


@pytest.mark.parametrize("n_cols", [2, 9, 100])
def test_record_pass_advance_for_mask_fixed_with_missing(n_cols):
    x = np.random.default_rng(0).random((3_000, n_cols))
    x[x < 0.1] = np.nan
    reference = np.random.default_rng(5)
    recorded = np.random.default_rng(5)
    out = np.empty_like(x)
    for _b in range(3):
        permute_rows_into_v220(x, out, reference, "mask_fixed", chunk_rows=777,
                               all_observed=False)
        parallel.advance_one_permutation(recorded, *x.shape, False)
        assert recorded.bit_generator.state == reference.bit_generator.state


# --------------------------------------------------------------------------
# whole runs
# --------------------------------------------------------------------------


@pytest.fixture(scope="module")
def data():
    return make_dataset(seed=4242, n_samples=12,
                        chromosomes=(("chr1", 3200), ("chr2", 700), ("chr3", 3100)))


def _key(run):
    return (run.regions.to_csv(), run.permutations.to_csv(),
            [a.tobytes() for a in run.null_scores])


def _strip(manifest):
    volatile = {"timing", "peak_rss_mb", "execution", "memory", "reproducibility",
                "software_version"}
    return {k: v for k, v in manifest.items() if k not in volatile}


_REFERENCES: dict = {}


def _reference(data, kind, mask_mode, b_total):
    key = (kind, mask_mode, b_total)
    if key not in _REFERENCES:
        betas, locations = data
        config = RegionFdrConfig(profile=NEWER if kind == "win" else LEGACY,
                                 fdr_replicates=b_total, axis_mode="off",
                                 mask_mode=mask_mode)
        _REFERENCES[key] = call_coordinated_regions(
            betas, locations, config=config,
            execution=ExecutionConfig(fast_paths="off", pipeline=False))
    return _REFERENCES[key]


@pytest.mark.parametrize("kind", ["win", "adj"])
@pytest.mark.parametrize("mask_mode", ["values_with_mask", "mask_fixed"])
@pytest.mark.parametrize("workers", [1, 3, 8])
@pytest.mark.parametrize("threads", [1, 4])
def test_workers_and_threads_give_the_serial_run(data, kind, mask_mode, workers,
                                                 threads):
    b_total = 9
    reference = _reference(data, kind, mask_mode, b_total)
    betas, locations = data
    config = RegionFdrConfig(profile=NEWER if kind == "win" else LEGACY,
                             fdr_replicates=b_total, axis_mode="off",
                             mask_mode=mask_mode)
    run = call_coordinated_regions(
        betas, locations, config=config,
        execution=ExecutionConfig(fast_paths="require", workers=workers,
                                  threads=threads))
    assert _key(run) == _key(reference)
    assert _strip(run.manifest) == _strip(reference.manifest)
    resolved = run.manifest["execution"]["resolved"]
    assert (resolved["permutation_rng"]
            == reference.manifest["execution"]["resolved"]["permutation_rng"])
    assert resolved["permutation_rng"]["states_recorded"] == b_total + 1
    assert resolved["workers"] == workers
    if workers > 1:
        assert resolved["permutation_runner"] == "workers"
        info = resolved["worker_run"]
        assert info["start_method"] == "spawn"
        assert info["states_checked"] == b_total
        assert info["matrix_shared_as"] == "temporary .npy"
        assert info["fast_path_decision_differs"] == 0
    else:
        assert resolved["permutation_runner"] == "pipeline"
    fast = run.manifest["reproducibility"]["fast_paths"]
    pair = "pair_statistic" if kind == "win" else "legacy_covariance"
    serial = call_coordinated_regions(
        betas, locations, config=config,
        execution=ExecutionConfig(fast_paths="require", pipeline=False))
    expected = serial.manifest["reproducibility"]["fast_paths"]["kernels"]
    assert {k: v["calls"] for k, v in fast["kernels"].items()} == {
        k: v["calls"] for k, v in expected.items()}
    assert fast["kernels"][pair]["calls"] > 0
    if threads > 1:
        assert fast["threads"]["threaded_calls"][pair] == fast["kernels"][pair]["calls"]


def test_workers_share_a_memory_mapped_input(tmp_path, data):
    betas, locations = data
    path = tmp_path / "betas.npy"
    np.save(path, betas)
    mapped = np.load(path, mmap_mode="r")
    config = RegionFdrConfig(fdr_replicates=4, axis_mode="off")
    run = call_coordinated_regions(mapped, locations, config=config,
                                   execution=ExecutionConfig(workers=2,
                                                             temp_dir=tmp_path))
    reference = _reference(data, "win", "values_with_mask", 4)
    assert _key(run) == _key(reference)
    info = run.manifest["execution"]["resolved"]["worker_run"]
    assert info["matrix_shared_as"] == "input memory map"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["betas.npy"]


def test_temporary_matrix_is_deleted(tmp_path, data):
    betas, locations = data
    run = call_coordinated_regions(
        betas, locations, config=RegionFdrConfig(fdr_replicates=3, axis_mode="off"),
        execution=ExecutionConfig(workers=2, temp_dir=tmp_path))
    assert run.manifest["execution"]["resolved"]["worker_run"][
        "matrix_shared_as"] == "temporary .npy"
    assert list(tmp_path.iterdir()) == []


def test_workers_never_exceed_b(data):
    betas, locations = data
    run = call_coordinated_regions(
        betas, locations, config=RegionFdrConfig(fdr_replicates=2, axis_mode="off"),
        execution=ExecutionConfig(workers=8))
    resolved = run.manifest["execution"]["resolved"]
    assert resolved["workers"] == 2 and resolved["workers_requested"] == 8


@pytest.mark.parametrize("fault,match", [
    ("raise:3", r"permutation scan 3 of 6 failed \(MemoryError: simulated "
                r"worker failure\)"),
    ("exit:2", r"permutation scan \d of 6 failed \(RuntimeError: a worker "
               r"process died"),
    ("draw:4", r"generator states differ from the recorded stream after "
               r"permutation\(s\) \[4\]"),
])
def test_worker_failures_abort_the_run(monkeypatch, tmp_path, data, fault, match):
    monkeypatch.setenv("_EIGER2_WORKER_FAULT", fault)
    betas, locations = data
    with pytest.raises(PermutationScanError, match=match):
        call_coordinated_regions(
            betas, locations,
            config=RegionFdrConfig(profile=LEGACY, fdr_replicates=6,
                                   axis_mode="off"),
            execution=ExecutionConfig(workers=2, temp_dir=tmp_path))
    assert list(tmp_path.iterdir()) == []


def test_a_full_temporary_disk_is_an_error_before_any_worker(monkeypatch,
                                                             tmp_path, data):
    import shutil
    from collections import namedtuple

    usage = namedtuple("usage", "total used free")
    monkeypatch.setattr(shutil, "disk_usage", lambda _p: usage(1, 1, 1_000))
    betas, locations = data
    with pytest.raises(ValueError, match="set --temp-dir to a larger disk"):
        call_coordinated_regions(
            betas, locations, config=RegionFdrConfig(fdr_replicates=3,
                                                     axis_mode="off"),
            execution=ExecutionConfig(workers=2, temp_dir=tmp_path))
    assert list(tmp_path.iterdir()) == []


def test_pipeline_off_and_low_memory_off_give_the_same_run(data):
    reference = _reference(data, "adj", "mask_fixed", 9)
    betas, locations = data
    config = RegionFdrConfig(profile=LEGACY, fdr_replicates=9, axis_mode="off",
                             mask_mode="mask_fixed")
    for execution in (ExecutionConfig(pipeline=False),
                      ExecutionConfig(low_memory=False),
                      ExecutionConfig(low_memory=False, workers=3)):
        run = call_coordinated_regions(betas, locations, config=config,
                                       execution=execution)
        assert _key(run) == _key(reference)


# --------------------------------------------------------------------------
# the threaded-kernel guard (M2 review nit N3)
# --------------------------------------------------------------------------


def test_concurrent_threaded_kernel_calls_are_an_error():
    from eiger2 import fastpath

    fast = fastpath.FastPaths("require", threads=2)
    kernels = fast.for_kind("newer")
    x = np.random.default_rng(0).random((50, 9))
    residuals = fastpath.FastResiduals.centre(x, kernels, fast)
    # another thread is "inside" a threaded kernel
    with fastpath.threaded_kernel_section(), pytest.raises(
            RuntimeError, match="two Python threads"):
        residuals.lag_statistic(1, "correlation", 3, 0.0)
    residuals.lag_statistic(1, "correlation", 3, 0.0)   # released again


# --------------------------------------------------------------------------
# auto counts
# --------------------------------------------------------------------------


def test_threads_auto_takes_the_slurm_allocation(monkeypatch):
    monkeypatch.setenv("SLURM_CPUS_PER_TASK", "4")
    record: dict = {}
    threads = parallel.resolve_threads(
        ExecutionConfig(threads="auto", workers=1), record)
    pool = int(numba.config.NUMBA_NUM_THREADS)
    assert threads == min(4, pool)
    assert record["cores"] == 4 and record["cores_source"] == "SLURM_CPUS_PER_TASK"
    assert parallel.resolve_threads(
        ExecutionConfig(threads="auto", workers=2), {}) == min(2, pool)
    assert parallel.resolve_threads(
        ExecutionConfig(threads="auto", workers="auto"), {}) == 1
    assert parallel.resolve_threads(
        ExecutionConfig(threads="auto", fast_paths="off"), {}) == 1


def test_workers_auto_uses_cpus_and_memory(monkeypatch, data):
    monkeypatch.setenv("SLURM_CPUS_PER_TASK", "4")
    betas, locations = data
    run = call_coordinated_regions(
        betas, locations, config=RegionFdrConfig(fdr_replicates=9, axis_mode="off"),
        execution=ExecutionConfig(workers="auto", threads="auto"))
    resolved = run.manifest["execution"]["resolved"]
    assert resolved["threads"] == 1
    assert resolved["workers"] == 4 and resolved["workers_by_cpu"] == 4
    assert resolved["memory_cap_source"] in ("protocol_cap", "cgroup_limit_x0.9",
                                             "physical_x0.75")
    assert _key(run) == _key(_reference(data, "win", "values_with_mask", 9))


def test_memory_budget_takes_the_smallest_cap(monkeypatch):
    monkeypatch.setattr(parallel, "_cgroup_memory_limit", lambda: 10 * parallel.GIB)
    monkeypatch.setattr(parallel, "_physical_memory", lambda: 64 * parallel.GIB)
    monkeypatch.setattr(parallel, "_current_footprint", lambda: parallel.GIB)
    record: dict = {}
    budget = parallel.memory_budget(record)
    assert record["memory_cap_source"] == "cgroup_limit_x0.9"
    assert budget == int(9 * parallel.GIB) - int(4.5 * parallel.GIB) - parallel.GIB


def test_workers_auto_is_limited_by_memory(monkeypatch, data):
    monkeypatch.setenv("SLURM_CPUS_PER_TASK", "16")
    monkeypatch.setattr(parallel, "memory_budget",
                        lambda record=None: 2 * parallel.WORKER_OVERHEAD_BYTES)
    monkeypatch.setattr(parallel, "estimate_worker_peak_bytes",
                        lambda job: parallel.WORKER_OVERHEAD_BYTES)
    record: dict = {}

    class Job:
        n_permutations = 99

    assert parallel.workers_for_run(ExecutionConfig(workers="auto"), Job(), 1,
                                    record) == 2
    assert record["workers_by_memory"] == 2 and record["workers_by_cpu"] == 16


# --------------------------------------------------------------------------
# M2 review nit N1
# --------------------------------------------------------------------------


@pytest.mark.parametrize("gap", [0.5, 1.5, 2.5])
def test_segment_refuses_a_fractional_gap(gap):
    from eiger2.core import segment

    with pytest.raises(ValueError, match="whole number"):
        segment(np.ones(5), np.ones(5, bool), 0.5, min_cpgs=2, max_gap_edges=gap)
    segment(np.ones(5), np.ones(5, bool), 0.5, min_cpgs=2, max_gap_edges=2.0)


def test_an_early_extra_draw_often_resynchronises_the_end_state():
    """Why the workers' end-state check is not the identity guarantee: after
    one extra draw before a shuffle, the generator usually ends where it
    would have (``permuted``'s rejection sampling re-synchronises), while the
    permuted rows usually differ. Only block-by-block comparisons (above, and
    ``test_lazy_permutation``) see such a change. Seeds 0-19, 2,000 x 9."""

    x = np.random.default_rng(0).random((2_000, 9))
    same_end = rows_differ = 0
    for seed in range(20):
        clean, perturbed = np.random.default_rng(seed), np.random.default_rng(seed)
        perturbed.random()
        a, b = np.empty_like(x), np.empty_like(x)
        permute_rows_into_v220(x, a, clean)
        permute_rows_into_v220(x, b, perturbed)
        rows_differ += a.tobytes() != b.tobytes()
        same_end += clean.bit_generator.state == perturbed.bit_generator.state
    print(f"end state re-synchronised {same_end}/20; rows differ {rows_differ}/20")
    assert same_end >= 10
    assert rows_differ >= 15


def test_workers_see_the_parents_block_sizes(monkeypatch, data):
    import eiger2.core as core

    monkeypatch.setattr(coordination, "SCAN_BLOCK_ROWS", 50)
    monkeypatch.setattr(core, "CENTRE_BLOCK_ROWS", 37)
    monkeypatch.setattr(coordination, "PIPE_AHEAD_ROWS", 100)
    betas, locations = data
    for profile in (NEWER, LEGACY):
        run = call_coordinated_regions(
            betas, locations,
            config=RegionFdrConfig(profile=profile, fdr_replicates=4,
                                   axis_mode="off", permutation_chunk_rows=333),
            execution=ExecutionConfig(workers=2))
        info = run.manifest["execution"]["resolved"]["worker_run"]
        assert info["tunables_match_parent"] is True
        kind = "win" if profile is NEWER else "adj"
        assert _key(run) == _key(_reference(data, kind, "values_with_mask", 4))


# --- the cgroup limit is read up the hierarchy (Slurm limits the job, not the task) ---


def _write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def test_cgroup_v2_limit_on_the_slurm_job_is_found_from_the_task(tmp_path):
    root = tmp_path / "cg"
    leaf = "system.slice/slurmstepd.scope/job_7/step_batch/user/task_0"
    _write(tmp_path / "proc", f"0::/{leaf}\n")
    _write(root / leaf / "memory.max", "max\n")
    job = root / "system.slice/slurmstepd.scope/job_7"
    _write(job / "step_batch/memory.max", "max\n")
    _write(job / "memory.max", f"{12 * parallel.GIB}\n")
    _write(root / "system.slice/memory.max", "max\n")
    found = parallel._cgroup_memory_limit(str(tmp_path / "proc"), str(root))
    assert found == 12 * parallel.GIB


def test_cgroup_v1_limit_on_the_slurm_job_is_found_unlimited_ignored(tmp_path):
    root = tmp_path / "cg"
    leaf = "slurm/uid_1/job_7/step_batch/task_0"
    _write(tmp_path / "proc", f"12:cpuset:/{leaf}\n4:memory:/{leaf}\n")
    unlimited = "9223372036854771712\n"
    _write(root / "memory" / leaf / "memory.limit_in_bytes", unlimited)
    job = root / "memory/slurm/uid_1/job_7"
    _write(job / "step_batch/memory.limit_in_bytes", f"{20 * parallel.GIB}\n")
    _write(job / "memory.limit_in_bytes", f"{16 * parallel.GIB}\n")
    _write(root / "memory/memory.limit_in_bytes", unlimited)
    found = parallel._cgroup_memory_limit(str(tmp_path / "proc"), str(root))
    assert found == 16 * parallel.GIB


def test_cgroup_without_any_limit_or_file_gives_none(tmp_path):
    root = tmp_path / "cg"
    _write(tmp_path / "proc", "0::/user.slice/session-1.scope\n")
    _write(root / "user.slice/session-1.scope/memory.max", "max\n")
    assert parallel._cgroup_memory_limit(str(tmp_path / "proc"), str(root)) is None
    assert parallel._cgroup_memory_limit(str(tmp_path / "missing"), str(root)) is None


def test_memory_budget_records_the_raw_cgroup_limit(monkeypatch):
    monkeypatch.setattr(parallel, "_cgroup_memory_limit", lambda: 10 * parallel.GIB)
    record = {}
    parallel.memory_budget(record)
    assert record["cgroup_limit_gib"] == 10.0
