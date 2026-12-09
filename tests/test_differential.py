"""The differential identity harness: its synthetic cases, its driver, and --
when a reference install is available -- the differential run itself.

The full comparison against EIGER v2.2.0 needs a second interpreter with v2.2.0
installed from its tag (``make reference-env``). Set
``EIGER_REFERENCE_PYTHON`` to that interpreter to run it from pytest; ``make
differential`` and the CI ``differential`` job run it directly.
"""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / "tools"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, TOOLS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


cases = _load("differential_cases")


def test_case_list_covers_the_lean_identity_list():
    groups = {c.group for c in cases.CASES}
    assert groups == {"modes", "statistics", "data", "geometry", "fdr", "axis",
                      "input", "memory", "kernels"}
    names = {c.name for c in cases.CASES}
    for required in ("win_default", "adj_legacy", "adj_mode_adj", "win_mode_win",
                     "adj_no_impute", "win_window1", "win_covariance",
                     "win_B1", "adj_B1", "win_no_candidates", "adj_discovery_only",
                     "win_mask_fixed_missing", "adj_mask_fixed_full",
                     "win_axis_off", "win_gz", "win_float32",
                     "adj_geom3_unsorted_chunk1000", "win_npy", "adj_npy_codes",
                     "win_lowmem_geom3", "adj_lowmem_mask_fixed_missing",
                     "win_lowmem_axis2", "adj_lowmem_axis1"):
        assert required in names
    sample_counts = {cases.DATASETS[c.dataset].n_samples for c in cases.CASES}
    assert {5, 8, 9, 128, 129} <= sample_counts
    missing = {cases.DATASETS[c.dataset].missing_fraction for c in cases.CASES}
    assert {0.0, 0.10} <= missing


def test_case_list_covers_the_m1_kernel_list():
    """P1 design spec M1: the PERF section 7 cases, in both modes where both apply."""
    names = {c.name for c in cases.CASES}
    for required in ("special_rows", "hi_missing", "hi_missing_min_sample_fraction",
                     "geom3_unsorted_chunk1000", "n5", "n6", "n7", "n517",
                     "contigs", "discovery_only", "lowmem_axis2_experimental",
                     "scan_whole"):
        for mode in ("win", "adj"):
            assert f"{mode}_{required}" in names, f"{mode}_{required}"
    for required in ("win_covariance", "win_window1", "win_window2",
                     "win_window6"):
        assert required in names
    sample_counts = {cases.DATASETS[c.dataset].n_samples for c in cases.CASES}
    assert {5, 6, 7, 517} <= sample_counts
    assert any(cases.DATASETS[c.dataset].high_missing_rows for c in cases.CASES)


def test_mode_cases_map_to_the_v220_options():
    by_name = {c.name: c for c in cases.CASES}
    assert "--legacy" in by_name["adj_mode_adj"].args
    assert by_name["adj_mode_adj"].cand_args()[-3:-1] == ("--mode", "adj")
    assert "--legacy" not in by_name["win_mode_win"].args
    assert "--mode" in by_name["win_mode_win"].cand_args()


def test_datasets_are_deterministic(tmp_path):
    first = cases.write_datasets(tmp_path / "a", ["base", "geom3_unsorted"])
    second = cases.write_datasets(tmp_path / "b", ["base", "geom3_unsorted"])
    for name in first:
        for path in sorted(first[name].iterdir()):
            assert path.read_bytes() == (second[name] / path.name).read_bytes()


def test_special_rows_and_geometry(tmp_path):
    written = cases.write_datasets(tmp_path, ["special", "geom3",
                                              "geom3_unsorted", "full"])
    special = pd.read_csv(written["special"] / "betas.tsv", sep="\t")
    values = special.to_numpy(dtype=float)
    observed = np.isfinite(values).sum(axis=1)
    assert (observed == 0).sum() >= 1                       # an all-missing row
    finite_sd = np.nanstd(np.where(observed[:, None] > 0, values, 0.0), axis=1)
    assert ((finite_sd == 0) & (observed == values.shape[1])).any()  # constant
    assert ((observed > 0) & (observed < 5)).any()
    assert np.nanmin(values) == 0.0 and np.nanmax(values) == 1.0

    full = pd.read_csv(written["full"] / "betas.tsv", sep="\t")
    assert np.isfinite(full.to_numpy(dtype=float)).all()

    locations = pd.read_csv(written["geom3"] / "cpgs.tsv", sep="\t")
    sizes = locations.groupby("chr", sort=False).size()
    assert list(sizes.index) == ["chr1", "chr2", "chr3"]
    assert sizes["chr3"] < 2 * 4                            # shorter than 2 * pad
    boundaries = np.cumsum(sizes.to_numpy())[:-1]
    chunked = [c.chunk_rows for c in cases.CASES if c.dataset == "geom3"]
    assert chunked and all(chunked)
    assert all(b % rows for b in boundaries for rows in chunked)

    unsorted = pd.read_csv(written["geom3_unsorted"] / "cpgs.tsv", sep="\t")
    assert not unsorted.equals(locations)
    assert sorted(map(tuple, unsorted.to_numpy().tolist())) == sorted(
        map(tuple, locations.to_numpy().tolist())
    )


def test_driver_forces_permutation_chunk_rows(tmp_path):
    cases.write_datasets(tmp_path / "data", ["geom3"])
    data = tmp_path / "data" / "geom3"
    out = tmp_path / "out"
    env = {**os.environ, "PYTHONPATH": str(ROOT / "Python")}
    result = subprocess.run(
        [sys.executable, str(TOOLS / "differential_driver.py"), "--chunk-rows",
         "777", "--", "call", "--betas", str(data / "betas.tsv"), "--locations",
         str(data / "cpgs.tsv"), "--out", str(out), "--fdr-replicates", "1",
         "--axis-annotations", "off", "--quiet"],
        capture_output=True, text=True, env=env, cwd=tmp_path,
    )
    assert result.returncode == 0, result.stderr
    manifest = json.loads((out / "run_manifest.json").read_text())
    assert manifest["settings"]["permutation_chunk_rows"] == 777
    assert manifest["command"].startswith("eiger2 call ")


@pytest.mark.skipif(not os.environ.get("EIGER_REFERENCE_PYTHON"),
                    reason="set EIGER_REFERENCE_PYTHON to a v2.2.0 interpreter")
def test_differential_against_the_reference(tmp_path):
    differential = _load("differential")
    code = differential.main([
        "--reference-python", os.environ["EIGER_REFERENCE_PYTHON"],
        "--candidate-python", sys.executable,
        "--candidate-pythonpath", str(ROOT / "Python"),
        "--work", str(tmp_path), "--blas-threads", "1", "--jobs", "4",
        "--fail-on-skip",
    ])
    assert code == 0


def test_numba_threads_are_set_apart_from_blas():
    differential = _load("differential")
    env = differential.clean_environment("1", None)
    assert env["NUMBA_NUM_THREADS"] == "1" and env["OMP_NUM_THREADS"] == "1"
    env = differential.clean_environment("1", None, "unset")
    assert "NUMBA_NUM_THREADS" not in env and env["VECLIB_MAXIMUM_THREADS"] == "1"
    env = differential.clean_environment("unset", None, "16")
    assert env["NUMBA_NUM_THREADS"] == "16" and "OMP_NUM_THREADS" not in env
    assert "NUMBA_NUM_THREADS" not in differential.clean_environment("unset", None)


def _threads_manifest(mode, requested, calls, threaded):
    kernel = {"win": "pair_statistic", "adj": "legacy_covariance"}[mode]
    return {"mode": mode, "reproducibility": {"fast_paths": {
        "kernels": {kernel: {"calls": calls}},
        "threads": {"requested": requested,
                    "threaded_calls": {kernel: threaded}}}}}


def test_thread_check():
    problems = _load("differential").thread_problems
    assert problems(_threads_manifest("win", 8, 27, 27), 8) == []
    assert problems(_threads_manifest("adj", 2, 4, 4), 2) == []
    assert problems(_threads_manifest("win", 1, 27, 0), 1) == []
    assert problems(_threads_manifest("win", 8, 27, 26), 8)      # one serial call
    assert problems(_threads_manifest("win", 8, 0, 0), 8)        # kernel never ran
    assert problems(_threads_manifest("win", 4, 27, 27), 8)      # wrong count
    assert problems(_threads_manifest("win", 1, 27, 3), 1)       # threaded at 1
    assert problems({"mode": "win"}, 8)                          # no record
