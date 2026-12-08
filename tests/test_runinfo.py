"""The v2.3.0 manifest blocks ``execution``, ``memory`` and ``reproducibility``.

They describe how a run executed (V3-06), its best-effort memory (V3-12) and
whether numpy reproduces the reference random streams (V3-01). They are
outside identity, so these tests check that they are present, well formed and
inert: they never touch a run's generator or results.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "Python"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from region_fdr_data import make_dataset  # noqa: E402

import eiger2.coordination as coordination  # noqa: E402
import eiger2.runinfo as runinfo  # noqa: E402
from eiger2 import ExecutionConfig, RegionFdrConfig  # noqa: E402
from eiger2.cli import main  # noqa: E402

BLOCKS = ("execution", "memory", "reproducibility")


@pytest.fixture(scope="module")
def data():
    return make_dataset(seed=777, n_samples=10,
                        chromosomes=(("chr1", 3_050), ("chr2", 300)))


def _config(**kw):
    return RegionFdrConfig(fdr_replicates=2, axis_mode="off", **kw)


# --------------------------------------------------------------------------
# reproducibility
# --------------------------------------------------------------------------


def test_rng_stream_check_agrees_with_the_digests():
    block = runinfo.reproducibility_block()
    expected = runinfo.stream_digests() == runinfo.GOLDEN_STREAM_DIGESTS
    assert block["rng_stream_matches_reference"] is expected
    assert block["rng_stream_differing_methods"] == ([] if expected else sorted(
        k for k, v in runinfo.stream_digests().items()
        if runinfo.GOLDEN_STREAM_DIGESTS[k] != v))
    assert block["rng_stream_reference"].startswith("numpy 2.4.6")
    assert block["numpy"] == np.__version__
    assert block["fast_paths"] == {}
    record = {"mode": "off", "kernels": {}}
    assert runinfo.reproducibility_block(record)["fast_paths"] is record


def test_rng_stream_check_reports_a_changed_stream(monkeypatch):
    golden = dict(runinfo.GOLDEN_STREAM_DIGESTS, random="0" * 64)
    monkeypatch.setattr(runinfo, "GOLDEN_STREAM_DIGESTS", golden)
    check = runinfo.rng_stream_check()
    assert check["rng_stream_matches_reference"] is False
    assert "random" in check["rng_stream_differing_methods"]


def test_rng_stream_check_is_cheap_and_leaves_global_state_alone():
    before = np.random.get_state()
    check = runinfo.rng_stream_check()
    after = np.random.get_state()
    assert before[0] == after[0] and np.array_equal(before[1], after[1])
    assert check["rng_stream_check_seconds"] < 0.25  # ~1 ms in practice


# --------------------------------------------------------------------------
# execution
# --------------------------------------------------------------------------


def test_execution_block_records_knobs_versions_and_blas(monkeypatch):
    monkeypatch.setenv("OMP_NUM_THREADS", "3")
    block = runinfo.execution_block(ExecutionConfig(), cpu_seconds=1.5)
    assert block["threads"] == 1 and block["workers"] == 1
    assert block["fast_paths"] == "auto" and block["temp_dir"] is None
    assert block["cpu_seconds"] == 1.5
    versions = block["versions"]
    assert versions["numpy"] == np.__version__
    assert versions["pandas"] == pd.__version__
    assert set(versions) >= {"python", "numpy", "pandas", "scipy", "numba"}
    blas = block["blas"]
    assert blas["thread_environment"]["OMP_NUM_THREADS"] == "3"
    assert blas["build"]["blas"]["name"]  # numpy >= 1.25 reports its BLAS
    if blas["threads"] is None:
        assert blas["threads_method"].startswith("unknown")
    json.dumps(block)  # JSON-ready


def test_execution_block_does_not_import_numba():
    code = ("import sys; import eiger2.runinfo as r; "
            "from eiger2 import ExecutionConfig; "
            "r.execution_block(ExecutionConfig()); "
            "print('numba' in sys.modules)")
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True,
        check=True, env={**os.environ, "PYTHONPATH": str(ROOT / "Python")},
    )
    assert result.stdout.strip() == "False"


def test_missing_distribution_version_is_none():
    assert runinfo._version("no-such-distribution-eiger", "no_such_module") is None


# --------------------------------------------------------------------------
# memory
# --------------------------------------------------------------------------


def test_memory_report_names_its_method():
    with runinfo.MemoryMonitor() as monitor:
        np.ones((256, 256)).sum()
    report = monitor.report()
    assert report["method"]
    assert report["max_rss_mb"] > 0
    assert report["note"] == "best effort; outside identity"
    if sys.platform == "darwin":
        assert "ri_lifetime_max_phys_footprint" in report["method"]
        assert report["lifetime_max_phys_footprint_mb"] > 0
        assert (report["lifetime_max_phys_footprint_mb"]
                >= report["phys_footprint_mb"] - 1.0)
    json.dumps(report)


def test_parse_proc_status():
    text = ("Name:\tpython\nVmHWM:\t  204800 kB\nVmRSS:\t  102400 kB\n"
            "RssAnon:\t   81920 kB\nRssFile:\t   20480 kB\nThreads:\t4\n")
    assert runinfo.parse_proc_status(text) == {
        "VmHWM": 200.0, "VmRSS": 100.0, "RssAnon": 80.0, "RssFile": 20.0,
    }


def test_cgroup_memory_peak_path(tmp_path):
    proc = "12:cpu:/ignored\n0::/user.slice/job-42.scope\n"
    path = runinfo.cgroup_memory_peak_path(proc, root=tmp_path)
    assert path == tmp_path / "user.slice" / "job-42.scope" / "memory.peak"
    assert runinfo.cgroup_memory_peak_path("3:memory:/x\n") is None


class _FakeLinuxMonitor(runinfo.MemoryMonitor):
    """The Linux sampler on any OS, fed a scripted /proc/self/status."""

    def __init__(self, interval=0.005):
        super().__init__(interval=interval)
        self._linux = True


def test_linux_sampler_tracks_peaks_and_stops(monkeypatch):
    readings = iter([{"RssAnon": 10.0, "RssFile": 5.0},
                     {"RssAnon": 70.0, "RssFile": 9.0},
                     {"RssAnon": 30.0, "RssFile": 40.0}])
    last = {"RssAnon": 1.0, "RssFile": 1.0, "VmHWM": 99.0}
    monkeypatch.setattr(runinfo, "_read_proc_status",
                        lambda: next(readings, last))
    monkeypatch.setattr(runinfo.sys, "platform", "linux")
    with _FakeLinuxMonitor() as monitor:
        while monitor._n_samples < 4:
            threading.Event().wait(0.005)
    assert not any(t.name == "eiger-memory-sampler" for t in threading.enumerate())
    report = monitor.report()
    assert report["rss_anon_peak_mb"] == 70.0
    assert report["rss_file_peak_mb"] == 40.0
    assert report["vm_hwm_mb"] == 99.0
    assert "RssAnon and RssFile sampled" in report["method"]


def test_sampler_stops_when_the_call_raises(monkeypatch, data):
    monkeypatch.setattr(runinfo, "_read_proc_status", lambda: {"RssAnon": 1.0})
    monkeypatch.setattr(coordination, "MemoryMonitor", _FakeLinuxMonitor)
    betas, locations = data
    with pytest.raises(ValueError, match="sample_names"):
        coordination.call_coordinated_regions(
            betas, locations, sample_names=["only-one"], config=_config(),
        )
    assert not any(t.name == "eiger-memory-sampler" for t in threading.enumerate())


# --------------------------------------------------------------------------
# in the manifests
# --------------------------------------------------------------------------


def test_api_manifest_has_the_three_blocks(data):
    betas, locations = data
    run = coordination.call_coordinated_regions(betas, locations, config=_config())
    for block in BLOCKS:
        assert isinstance(run.manifest[block], dict), block
    assert run.manifest["execution"]["cpu_seconds"] > 0
    assert run.manifest["reproducibility"]["rng_stream_matches_reference"] in (
        True, False)
    # nothing new inside the compared blocks
    for block in ("settings", "input", "permutations", "results"):
        assert not set(run.manifest[block]) & {"threads", "workers", "memory",
                                               "fast_paths"}


def test_cli_manifest_has_the_three_blocks(tmp_path, data):
    betas, locations = data
    samples = [f"S{i}" for i in range(betas.shape[1])]
    pd.DataFrame(betas, columns=samples).to_csv(
        tmp_path / "betas.tsv", sep="\t", index=False, na_rep="NA")
    locations.to_csv(tmp_path / "cpgs.tsv", sep="\t", index=False)
    out = tmp_path / "out"
    assert main(["call", "--betas", str(tmp_path / "betas.tsv"),
                 "--locations", str(tmp_path / "cpgs.tsv"), "--out", str(out),
                 "--fdr-replicates", "2", "--axis-annotations", "off",
                 "--quiet"]) == 0
    manifest = json.loads((out / "run_manifest.json").read_text())
    for block in BLOCKS:
        assert isinstance(manifest[block], dict), block
    assert manifest["execution"]["threads"] == 1
    assert "threads" not in manifest["resolved_configuration"]
    assert manifest["memory"]["method"]
