"""P1 M7a: robustness of the ``call`` path, with no change to any output.

One test (or one parametrised group) per item of ``P1_M7_SPEC.md`` section 4,
M7a. Each asserts the specific defect named there; each fails on v2.3.1
(``e7c3614``) unless the item was dropped (see ``REVIEW_P1_M7ab.md``).

* A2  a worker killed during the record pass: clean CLI error, no CSV, no
      temporary folder (not a raw ``BrokenProcessPool``).
* A3  a failure between the temporary folder and the guarded block leaves no
      temporary folder.
* A5  the self-test verdict is cached without scikit-learn, and re-checked
      once the legacy reference becomes importable.
* A6  ``--workers auto`` divides the CPUs by the threads the kernels really
      use (1 without numba), not by ``--threads``.
* A7c ``CallerProfile.validate`` has ``Eiger2Config``'s bounds, so bad values
      fail before ``_prepare`` runs.
* A1  a copy-on-write memory map is never shared with the workers by its
      file name.
* C18g the inputs are hashed and ``.convert.json`` is read before the compute;
      a bad record is reported in the manifest, not raised.
"""

from __future__ import annotations

import json
import os
import signal
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[0] / "Python"))
sys.path.insert(0, str(HERE))

from region_fdr_data import make_dataset  # noqa: E402

import eiger2.coordination as coordination  # noqa: E402
import eiger2.fastpath as fastpath  # noqa: E402
import eiger2.parallel as parallel  # noqa: E402
from eiger2 import ExecutionConfig, RegionFdrConfig, cli  # noqa: E402
from eiger2.convert import convert_paths  # noqa: E402
from eiger2.coordination import (  # noqa: E402
    LEGACY,
    NEWER,
    call_coordinated_regions,
    eiger2_config,
)

numba = pytest.importorskip("numba")


@pytest.fixture(scope="module")
def data():
    return make_dataset(seed=4242, n_samples=12,
                        chromosomes=(("chr1", 3200), ("chr2", 700), ("chr3", 3100)))


@pytest.fixture(scope="module")
def text_inputs(tmp_path_factory, data):
    root = tmp_path_factory.mktemp("m7a_text")
    betas, locations = data
    samples = [f"S{i}" for i in range(betas.shape[1])]
    pd.DataFrame(betas, columns=samples).to_csv(root / "betas.tsv", sep="\t",
                                               index=False, na_rep="NA")
    locations.to_csv(root / "cpgs.tsv", sep="\t", index=False)
    return {"betas": root / "betas.tsv", "locations": root / "cpgs.tsv"}


def _key(run):
    return (run.regions.to_csv(), run.permutations.to_csv(),
            [a.tobytes() for a in run.null_scores])


CSVS = ("regions.csv", "discoveries.csv", "permutations.csv")


# --------------------------------------------------------------------------
# A2: a worker killed (as by the OOM killer) during the parent's record pass
# --------------------------------------------------------------------------


def test_a2_worker_killed_during_the_record_pass_is_a_clean_cli_error(
        monkeypatch, tmp_path, capsys, text_inputs):
    """SIGKILL one worker just before the 3rd ``submit`` of the record pass and
    wait until the pool knows it is broken, so the real ``submit`` raises
    ``BrokenProcessPool``. v2.3.1 let that exception escape ``eiger2 call``
    as a traceback."""

    from concurrent.futures import ProcessPoolExecutor

    real_submit = ProcessPoolExecutor.submit
    submitted: list[int] = []

    def submit_after_a_kill(self, fn, *args, **kwargs):
        submitted.append(1)
        if len(submitted) == 3:
            victim = next(iter(self._processes))
            os.kill(victim, signal.SIGKILL)
            deadline = time.monotonic() + 30
            while not self._broken and time.monotonic() < deadline:
                time.sleep(0.02)
            assert self._broken, "the pool did not notice the killed worker"
        return real_submit(self, fn, *args, **kwargs)

    monkeypatch.setattr(ProcessPoolExecutor, "submit", submit_after_a_kill)
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    out = tmp_path / "out"
    rc = cli.main(["call", "--betas", str(text_inputs["betas"]), "--locations",
                   str(text_inputs["locations"]), "--legacy",
                   "--fdr-replicates", "6", "--workers", "2",
                   "--temp-dir", str(scratch), "--out", str(out)])
    err = capsys.readouterr().err
    assert len(submitted) >= 3, "the record pass never reached the 3rd submit"
    assert rc == 1
    message = [line for line in err.splitlines() if line.startswith("[eiger2] error:")]
    assert len(message) == 1, err
    assert "permutation scan 3 of 6 failed" in message[0]
    assert "worker process died" in message[0]
    assert "out of memory" in message[0]
    assert "fewer --workers" in message[0]
    assert "Traceback" not in err
    assert not any((out / name).exists() for name in CSVS)
    assert list(scratch.iterdir()) == []


# --------------------------------------------------------------------------
# A3: the temporary folder is created inside the guarded block
# --------------------------------------------------------------------------


class _Injected(RuntimeError):
    pass


def _raise(*_args, **_kwargs):
    raise _Injected("injected between mkdtemp and the guarded block")


@pytest.mark.parametrize("target", ["coordination._Progress",
                                    "parallel._SigtermCleanup.__enter__"])
def test_a3_a_failure_before_the_guarded_block_leaves_no_temp_folder(
        monkeypatch, tmp_path, data, target):
    """In v2.3.1 ``tempfile.mkdtemp`` ran before ``_Progress(...)`` and the
    SIGTERM guard were set up; an exception from either leaked an empty
    ``eiger2-workers-*`` folder in ``--temp-dir``."""

    if target == "coordination._Progress":
        monkeypatch.setattr(coordination, "_Progress", _raise)
    else:
        monkeypatch.setattr(parallel._SigtermCleanup, "__enter__", _raise)
    betas, locations = data
    with pytest.raises(_Injected):
        call_coordinated_regions(
            betas, locations, config=RegionFdrConfig(fdr_replicates=3,
                                                     axis_mode="off"),
            execution=ExecutionConfig(workers=2, temp_dir=tmp_path))
    assert list(tmp_path.iterdir()) == []


# --------------------------------------------------------------------------
# A5: the self-test cache on an install without scikit-learn ([fast] only)
# --------------------------------------------------------------------------


def _block_scikit_learn(m: pytest.MonkeyPatch) -> None:
    """Make ``from functions import processing`` fail as it does without
    scikit-learn: the module is re-imported and its sklearn import fails."""

    import functions

    m.delitem(sys.modules, "functions.processing", raising=False)
    m.delattr(functions, "processing", raising=False)
    for name in [n for n in sys.modules if n == "sklearn" or n.startswith("sklearn.")]:
        m.setitem(sys.modules, name, None)
    m.setitem(sys.modules, "sklearn", None)
    m.setitem(sys.modules, "sklearn.neighbors", None)


def test_a5_selftest_cache_without_scikit_learn_then_rechecked(tmp_path, monkeypatch):
    """Runs 1 and 2 without scikit-learn: the second reads the cache (v2.3.1
    never wrote one, so it re-ran). Run 3 with scikit-learn: the skipped
    ``legacy_covariance`` check is re-run, not taken from the cache."""

    monkeypatch.setenv("EIGER_CACHE_DIR", str(tmp_path))
    fastpath._reset_for_tests()
    try:
        with monkeypatch.context() as m:
            _block_scikit_learn(m)
            first = fastpath.selftest(use_cache=True)
            assert first["source"] == "run"
            assert "not importable" in first["kernels"]["legacy_covariance"]["reason"]
            assert first["kernels"]["pair_statistic"]["status"] == "passed"
            fastpath._reset_for_tests()
            second = fastpath.selftest(use_cache=True)
            assert second["source"] == "cache"
            assert second["kernels"] == first["kernels"]
            record = json.loads(Path(second["cache_file"]).read_text())
            assert record["checks"]["legacy_covariance"] == "skipped"
            assert record["checks"]["pair_statistic"] == "run"
        fastpath._reset_for_tests()
        third = fastpath.selftest(use_cache=True)
        assert third["source"] == "run"
        assert third["kernels"]["legacy_covariance"]["status"] == "passed"
        assert third["cache_file"] == first["cache_file"]
        fastpath._reset_for_tests()
        fourth = fastpath.selftest(use_cache=True)
        assert fourth["source"] == "cache"
        assert fourth["kernels"]["legacy_covariance"]["status"] == "passed"
    finally:
        fastpath._reset_for_tests()


# --------------------------------------------------------------------------
# A6: --workers auto counts the threads the kernels really use
# --------------------------------------------------------------------------


def test_a6_workers_auto_without_numba_uses_one_thread_per_worker(monkeypatch, data):
    """Without numba the kernels run on one thread, whatever ``--threads``
    says. v2.3.1 divided the CPUs by ``--threads`` (8 // 4 = 2)."""

    monkeypatch.setattr(fastpath, "_STATE", {})
    monkeypatch.setitem(sys.modules, "numba", None)   # import numba fails
    monkeypatch.setenv("SLURM_CPUS_PER_TASK", "8")
    seen: list[int] = []
    real = parallel.workers_for_run

    def spy(execution, job, threads, record):
        seen.append(threads)
        return real(execution, job, threads, record)

    monkeypatch.setattr(parallel, "workers_for_run", spy)
    betas, locations = data
    run = call_coordinated_regions(
        betas, locations, config=RegionFdrConfig(fdr_replicates=1, axis_mode="off"),
        execution=ExecutionConfig(fast_paths="auto", threads=4, workers="auto"))
    resolved = run.manifest["execution"]["resolved"]
    assert seen == [1]
    assert resolved["workers_by_cpu"] == 8
    assert run.manifest["reproducibility"]["fast_paths"]["threads"]["effective"] == 1


# --------------------------------------------------------------------------
# A7c: CallerProfile.validate has Eiger2Config's bounds
# --------------------------------------------------------------------------


@pytest.mark.parametrize("field,value", [
    ("null_quantile", 0.5), ("null_quantile", 0.3),
    ("min_paired_samples", 2),
    ("min_paired_fraction", -0.1), ("min_paired_fraction", 1.5),
])
def test_a7c_profile_bounds_fail_before_prepare(monkeypatch, data, field, value):
    """v2.3.1 accepted these in ``CallerProfile.validate``; the run then read
    and prepared the whole matrix before ``Eiger2Config`` refused them."""

    profile = replace(NEWER, **{field: value})
    with pytest.raises(ValueError):
        eiger2_config(profile)                     # what fails later today
    with pytest.raises(ValueError, match=field):
        profile.validate()
    prepared: list[int] = []

    def no_prepare(*_args, **_kwargs):
        prepared.append(1)
        raise AssertionError("_prepare ran")

    monkeypatch.setattr(coordination, "_prepare", no_prepare)
    betas, locations = data
    with pytest.raises(ValueError, match=field):
        call_coordinated_regions(betas, locations,
                                 config=RegionFdrConfig(profile=profile,
                                                        fdr_replicates=1))
    assert prepared == []


def test_a7c_legacy_profile_is_not_bound_by_the_newer_fields():
    """The newer-only fields are not read by the legacy profile; ``--legacy``
    keeps accepting what it accepted."""

    replace(LEGACY, null_quantile=0.3, min_paired_samples=2).validate()


# --------------------------------------------------------------------------
# A1 [unverified]: a copy-on-write memory map is not shared by file name
# --------------------------------------------------------------------------


def test_a1_copy_on_write_memmap_gives_the_same_run_with_1_and_2_workers(
        tmp_path, data):
    """``np.load(mmap_mode="c")`` changed in memory: the file on disk still
    holds the old values, so workers that re-open the file scan other data
    than the parent."""

    betas, locations = data
    path = tmp_path / "betas.npy"
    np.save(path, betas)
    mapped = np.load(path, mmap_mode="c")
    rng = np.random.default_rng(7)
    mapped[:3000] = np.clip(mapped[:3000] + rng.normal(0, 0.2, mapped[:3000].shape),
                            0, 1)
    config = RegionFdrConfig(profile=LEGACY, fdr_replicates=4, axis_mode="off")
    one = call_coordinated_regions(mapped, locations, config=config,
                                   execution=ExecutionConfig(workers=1))
    two = call_coordinated_regions(mapped, locations, config=config,
                                   execution=ExecutionConfig(workers=2,
                                                             temp_dir=tmp_path))
    assert _key(one) == _key(two)
    info = two.manifest["execution"]["resolved"]["worker_run"]
    assert info["matrix_shared_as"] == "temporary .npy"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["betas.npy"]


def test_a1_read_only_memmap_is_still_shared(tmp_path, data):
    betas, locations = data
    path = tmp_path / "betas.npy"
    np.save(path, betas)
    run = call_coordinated_regions(
        np.load(path, mmap_mode="r"), locations,
        config=RegionFdrConfig(fdr_replicates=2, axis_mode="off"),
        execution=ExecutionConfig(workers=2, temp_dir=tmp_path))
    info = run.manifest["execution"]["resolved"]["worker_run"]
    assert info["matrix_shared_as"] == "input memory map"


# --------------------------------------------------------------------------
# C18g: inputs hashed and .convert.json read before the compute
# --------------------------------------------------------------------------


def _converted(text_inputs, root: Path) -> dict[str, Path]:
    out = root / "x.npy"
    assert cli.main(["convert", "--betas", str(text_inputs["betas"]),
                     "--locations", str(text_inputs["locations"]),
                     "--out", str(out)]) == 0
    return convert_paths(out)


def _npy_call(paths, out: Path) -> int:
    return cli.main(["call", "--betas", str(paths["matrix"]), "--samples",
                     str(paths["samples"]), "--locations", str(paths["locations"]),
                     "--fdr-replicates", "2", "--axis-annotations", "off",
                     "--out", str(out), "--quiet"])


def test_c18g_a_convert_record_without_source_still_gives_a_manifest(
        text_inputs, tmp_path):
    """v2.3.1 raised ``KeyError: 'source'`` after writing the CSVs, so the run
    had results but no ``run_manifest.json``."""

    paths = _converted(text_inputs, tmp_path)
    record = json.loads(paths["record"].read_text())
    del record["source"]
    paths["record"].write_text(json.dumps(record))
    out = tmp_path / "out"
    assert _npy_call(paths, out) == 0
    manifest = json.loads((out / "run_manifest.json").read_text())
    error = manifest["inputs"]["converted_from"]["error"]
    assert "source" in error


def test_c18g_inputs_are_hashed_before_the_compute(text_inputs, tmp_path,
                                                   monkeypatch):
    """An input removed while the run computes: v2.3.1 hashed it afterwards
    and failed with ``FileNotFoundError`` before writing the manifest."""

    paths = _converted(text_inputs, tmp_path)
    expected = cli._sha256(paths["samples"])
    real = cli.call_coordinated_regions

    def remove_then_compute(*args, **kwargs):
        paths["samples"].unlink()
        return real(*args, **kwargs)

    monkeypatch.setattr(cli, "call_coordinated_regions", remove_then_compute)
    out = tmp_path / "out"
    assert _npy_call(paths, out) == 0
    manifest = json.loads((out / "run_manifest.json").read_text())
    by_name = {Path(f["path"]).name: f["sha256"] for f in manifest["inputs"]["files"]}
    assert by_name["x.samples.tsv"] == expected
    assert manifest["inputs"]["converted_from"]["verified"]["x.samples.tsv"] is True
