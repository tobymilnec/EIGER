"""Tests for ``tools/compare_runs.py``, the operational definition of identity.

Each test writes a small reference run directory, copies it, changes one thing
in the copy, and checks that the comparison accepts exactly the changes the
allowlist permits and names every other one.
"""

from __future__ import annotations

import copy
import importlib.util
import json
import shutil
from pathlib import Path

import numpy as np
import pytest

TOOL = Path(__file__).resolve().parent.parent / "tools" / "compare_runs.py"

MANIFEST = {
    "run_schema": "eiger.region_fdr_run/1",
    "software_version": "2.2.0",
    "timestamp_utc": "2026-10-20T00:00:00+00:00",
    "command": "eiger2 call --legacy",
    "source": {"git_commit": "abc", "package_path": "/x"},
    "inputs": {
        "files": [{"path": "/a/betas.tsv", "sha256": "a" * 64},
                  {"path": "/a/cpgs.tsv", "sha256": "b" * 64}],
        "n_rows": 10,
        "n_samples": 5,
    },
    "resolved_configuration": {"target_fdr": 0.05, "profile": {"name": "legacy"}},
    "environment": {"python": "3.11.16"},
    "outputs": ["regions.csv", "discoveries.csv", "permutations.csv",
                "run_manifest.json"],
    "runtime_seconds": 1.5,
    "status": "ok",
    "profile": {"name": "legacy", "kind": "legacy"},
    "reference_profile": "legacy_cov010",
    "settings": {"target_fdr": 0.05, "fdr_replicates_requested": 3},
    "input": {"chromosome_order": ["chr1"], "n_rows_analysed": 10},
    "permutations": {"scan_thresholds": [0.01, 0.01, 0.01]},
    "threshold_ratio": {"mean_permuted_threshold": 0.009999999999999998},
    "results": {"n_candidates": 2, "n_selected": 1},
    "axis": {"mode": "descriptive"},
    "timing": {"total_s": 1.4},
    "peak_rss_mb": 100.0,
}


def load_tool():
    spec = importlib.util.spec_from_file_location("compare_runs", TOOL)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def write_run(directory: Path, manifest: dict | None = None, *,
              discoveries: bool = True, npz: dict | None = None) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "regions.csv").write_text(
        "region_id,chr,start,end,coordination_qvalue\n"
        "EIGER1_chr1_1,chr1,1,9,0.25\nEIGER1_chr1_2,chr1,20,40,0.0\n"
    )
    if discoveries:
        (directory / "discoveries.csv").write_text(
            "region_id,chr,start,end,coordination_qvalue\n"
            "EIGER1_chr1_2,chr1,20,40,0.0\n"
        )
    (directory / "permutations.csv").write_text(
        "replicate,scan_threshold\n1,0.01\n2,0.01\n3,0.01\n"
    )
    if npz is not None:
        np.savez_compressed(directory / "null_region_scores.npz", **npz)
    (directory / "run_manifest.json").write_text(
        json.dumps(manifest if manifest is not None else MANIFEST, indent=2)
    )
    return directory


@pytest.fixture
def tool():
    return load_tool()


@pytest.fixture
def pair(tmp_path):
    reference = write_run(tmp_path / "ref")
    candidate = tmp_path / "cand"
    shutil.copytree(reference, candidate)
    return reference, candidate


def _edit_manifest(directory: Path, edit) -> None:
    path = directory / "run_manifest.json"
    manifest = json.loads(path.read_text())
    edit(manifest)
    path.write_text(json.dumps(manifest, indent=2))


def test_identical_runs_compare_equal_and_exit_zero(tool, pair, capsys):
    reference, candidate = pair
    assert tool.compare_runs(reference, candidate) == []
    assert tool.main([str(reference), str(candidate)]) == 0
    assert "IDENTICAL" in capsys.readouterr().out


def test_one_byte_in_regions_csv_is_a_difference(tool, pair, capsys):
    reference, candidate = pair
    text = (candidate / "regions.csv").read_text().replace("0.25", "0.26")
    (candidate / "regions.csv").write_text(text)
    differences = tool.compare_runs(reference, candidate)
    assert len(differences) == 1
    assert "regions.csv" in differences[0] and "line 2" in differences[0]
    assert tool.main([str(reference), str(candidate)]) == 1
    out = capsys.readouterr().out
    assert "DIFFERENT" in out and "0.26" in out


@pytest.mark.parametrize("name", ["discoveries.csv", "permutations.csv"])
def test_every_csv_is_byte_compared(tool, pair, name):
    reference, candidate = pair
    with (candidate / name).open("a") as handle:
        handle.write("\n")
    assert any(name in d for d in tool.compare_runs(reference, candidate))


def test_line_endings_and_trailing_whitespace_count(tool, pair):
    reference, candidate = pair
    text = (candidate / "regions.csv").read_bytes().replace(b"\n", b"\r\n")
    (candidate / "regions.csv").write_bytes(text)
    assert tool.compare_runs(reference, candidate)


def test_discoveries_absent_from_both_is_fine_but_one_sided_is_not(tool, tmp_path):
    reference = write_run(tmp_path / "ref", discoveries=False)
    candidate = write_run(tmp_path / "cand", discoveries=False)
    assert tool.compare_runs(reference, candidate) == []
    (candidate / "discoveries.csv").write_text("x\n")
    differences = tool.compare_runs(reference, candidate)
    assert differences == ["discoveries.csv: present only in the candidate"]


@pytest.mark.parametrize("name", ["regions.csv", "permutations.csv",
                                  "run_manifest.json"])
def test_required_files_must_exist(tool, pair, name):
    reference, candidate = pair
    (reference / name).unlink()
    (candidate / name).unlink()
    assert tool.compare_runs(reference, candidate) == [
        f"{name}: missing from both runs"
    ]


def test_missing_directory_is_a_difference(tool, tmp_path, pair):
    reference, _ = pair
    differences = tool.compare_runs(reference, tmp_path / "nowhere")
    assert differences and "does not exist" in differences[0]


@pytest.mark.parametrize("key", ["software_version", "timestamp_utc", "command",
                                 "source", "environment", "runtime_seconds",
                                 "timing", "peak_rss_mb"])
def test_allowlisted_top_level_keys_are_ignored(tool, pair, key):
    reference, candidate = pair
    _edit_manifest(candidate, lambda m: m.__setitem__(key, {"changed": True}))
    assert tool.compare_runs(reference, candidate) == []
    _edit_manifest(candidate, lambda m: m.pop(key))
    assert tool.compare_runs(reference, candidate) == []


@pytest.mark.parametrize("block", ["mode", "execution", "memory",
                                   "reproducibility"])
def test_new_top_level_blocks_are_ignored(tool, pair, block):
    reference, candidate = pair
    _edit_manifest(candidate, lambda m: m.__setitem__(block, {"anything": 1}))
    assert tool.compare_runs(reference, candidate) == []


def test_input_paths_are_ignored_but_checksums_are_not(tool, pair):
    reference, candidate = pair

    def move(m):
        for entry in m["inputs"]["files"]:
            entry["path"] = "/elsewhere/" + entry["path"].rsplit("/", 1)[-1]

    _edit_manifest(candidate, move)
    assert tool.compare_runs(reference, candidate) == []
    _edit_manifest(candidate,
                   lambda m: m["inputs"]["files"][0].__setitem__("sha256", "c" * 64))
    differences = tool.compare_runs(reference, candidate)
    assert differences == [
        f'manifest.inputs.files[0].sha256: "{"a" * 64}" vs "{"c" * 64}"'
    ]


def test_outputs_may_gain_entries_but_not_lose_or_reorder_them(tool, pair):
    reference, candidate = pair
    _edit_manifest(candidate,
                   lambda m: m["outputs"].insert(3, "null_region_scores.npz"))
    assert tool.compare_runs(reference, candidate) == []
    _edit_manifest(candidate, lambda m: m["outputs"].remove("discoveries.csv"))
    assert any("outputs" in d for d in tool.compare_runs(reference, candidate))
    _edit_manifest(candidate, lambda m: m.__setitem__(
        "outputs", list(reversed(MANIFEST["outputs"]))))
    assert any("outputs" in d for d in tool.compare_runs(reference, candidate))


def test_additive_input_keys_are_ignored_only_when_new(tool, tmp_path):
    reference = write_run(tmp_path / "ref")
    candidate = write_run(tmp_path / "cand")
    _edit_manifest(candidate, lambda m: m["inputs"].update(
        samples=["S1", "S2"], samples_sha256="d" * 64))
    _edit_manifest(candidate,
                   lambda m: m["input"].__setitem__("coordinate_system", "1-based"))
    assert tool.compare_runs(reference, candidate) == []

    # Present in both: compared like any other key.
    _edit_manifest(reference, lambda m: m["inputs"].update(samples=["S1", "S3"]))
    differences = tool.compare_runs(reference, candidate)
    assert differences == ['manifest.inputs.samples[1]: "S3" vs "S2"']

    # Present only in the reference: a difference.
    _edit_manifest(candidate, lambda m: m["inputs"].pop("samples"))
    differences = tool.compare_runs(reference, candidate)
    assert differences == ['manifest.inputs.samples: only in the reference '
                           '(["S1", "S3"])']


@pytest.mark.parametrize("path,value", [
    (("status",), "no_candidates"),
    (("profile", "name"), "adj"),
    (("reference_profile",), "legacy"),
    (("settings", "target_fdr"), 0.01),
    (("input", "chromosome_order"), ["chr2"]),
    (("permutations", "scan_thresholds"), [0.01, 0.01]),
    (("threshold_ratio", "mean_permuted_threshold"), 0.01),
    (("results", "n_selected"), 2),
    (("axis", "mode"), "off"),
    (("resolved_configuration", "target_fdr"), 0.1),
    (("inputs", "n_samples"), 6),
    (("run_schema",), "eiger.region_fdr_run/2"),
])
def test_every_other_manifest_value_is_compared(tool, pair, path, value):
    reference, candidate = pair

    def edit(m):
        target = m
        for key in path[:-1]:
            target = target[key]
        target[path[-1]] = value

    _edit_manifest(candidate, edit)
    differences = tool.compare_runs(reference, candidate)
    assert len(differences) >= 1
    assert all(d.startswith("manifest." + ".".join(path)) for d in differences)


def test_manifest_numbers_compare_with_their_type(tool, pair):
    reference, candidate = pair
    _edit_manifest(candidate,
                   lambda m: m["results"].__setitem__("n_candidates", 2.0))
    differences = tool.compare_runs(reference, candidate)
    assert differences and "int" in differences[0] and "float" in differences[0]


def test_new_keys_in_compared_blocks_are_differences(tool, pair):
    reference, candidate = pair
    _edit_manifest(candidate, lambda m: m["settings"].__setitem__("threads", 4))
    assert tool.compare_runs(reference, candidate) == [
        "manifest.settings.threads: only in the candidate (4)"
    ]


def test_npz_arrays_are_compared_exactly_and_in_key_order(tool, tmp_path):
    arrays = {"replicate_0001": np.array([1.0, np.nan, 0.5]),
              "replicate_0002": np.array([], dtype=float)}
    reference = write_run(tmp_path / "ref", npz=arrays)
    candidate = write_run(tmp_path / "cand", npz=copy.deepcopy(arrays))
    assert tool.compare_runs(reference, candidate) == []

    changed = dict(arrays, replicate_0001=np.array([1.0, np.nan, np.nextafter(0.5, 1)]))
    write_run(candidate, npz=changed)
    differences = tool.compare_runs(reference, candidate)
    assert differences == ["null_region_scores.npz[replicate_0001]: 1 of 3 "
                           "element(s) differ (bitwise comparison)"]

    reordered = {"replicate_0002": arrays["replicate_0002"],
                 "replicate_0001": arrays["replicate_0001"]}
    write_run(candidate, npz=reordered)
    differences = tool.compare_runs(reference, candidate)
    assert len(differences) == 1 and "key order" in differences[0]

    write_run(candidate, npz=dict(arrays, replicate_0002=np.array([], np.float32)))
    differences = tool.compare_runs(reference, candidate)
    assert len(differences) == 1 and "dtype/shape" in differences[0]


def test_npz_signed_zero_is_a_difference(tool, tmp_path):
    reference = write_run(tmp_path / "ref", npz={"a": np.array([0.0])})
    candidate = write_run(tmp_path / "cand", npz={"a": np.array([-0.0])})
    assert len(tool.compare_runs(reference, candidate)) == 1


def test_npz_present_on_one_side_only(tool, tmp_path):
    reference = write_run(tmp_path / "ref", npz={"a": np.zeros(2)})
    candidate = write_run(tmp_path / "cand")
    assert tool.compare_runs(reference, candidate) == [
        "null_region_scores.npz: present only in the reference"
    ]


def test_invalid_manifest_is_reported_not_raised(tool, pair):
    reference, candidate = pair
    (candidate / "run_manifest.json").write_text("{not json")
    differences = tool.compare_runs(reference, candidate)
    assert len(differences) == 1 and "not valid JSON" in differences[0]


def test_report_is_truncated(tool, pair, capsys):
    reference, candidate = pair
    _edit_manifest(candidate, lambda m: m.__setitem__(
        "settings", {f"k{i}": i for i in range(10)}))
    assert tool.main([str(reference), str(candidate), "--max-report", "3"]) == 1
    out = capsys.readouterr().out
    assert "... and" in out and "DIFFERENT" in out


def test_script_runs_standalone(pair):
    import subprocess
    import sys

    reference, candidate = pair
    result = subprocess.run([sys.executable, str(TOOL), str(reference),
                             str(candidate)], capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr


def _as_converted(manifest: dict, verified: bool = True) -> None:
    """Make a candidate manifest look like a run on eiger2 convert output."""

    sources = [dict(entry) for entry in manifest["inputs"]["files"]]
    manifest["inputs"]["files"] = [
        {"path": "/c/x.npy", "sha256": "e" * 64},
        {"path": "/c/x.samples.tsv", "sha256": "f" * 64},
        {"path": "/c/x.locations.tsv", "sha256": "0" * 64},
    ]
    manifest["inputs"]["converted_from"] = {
        "record": {"path": "/c/x.convert.json", "sha256": "1" * 64},
        "source_files": sources,
        "storage_dtype": "float64",
        "verified": {"x.npy": True, "x.samples.tsv": verified,
                     "x.locations.tsv": True},
    }


def test_converted_inputs_check_the_conversion_chain(tool, pair, capsys):
    reference, candidate = pair
    _edit_manifest(candidate, _as_converted)
    assert tool.compare_runs(reference, candidate, converted_inputs=True) == []
    assert tool.main([str(reference), str(candidate), "--converted-inputs"]) == 0
    # Without the option the input files differ; converted_from is additive.
    differences = tool.compare_runs(reference, candidate)
    assert differences[0] == "manifest.inputs.files: list length 2 vs 3"
    assert not any("converted_from" in d for d in differences)


def test_converted_inputs_from_other_sources_are_a_difference(tool, pair):
    reference, candidate = pair

    def other_source(m):
        _as_converted(m)
        m["inputs"]["converted_from"]["source_files"][1]["sha256"] = "9" * 64

    _edit_manifest(candidate, other_source)
    differences = tool.compare_runs(reference, candidate, converted_inputs=True)
    assert len(differences) == 1
    assert "converted from other files" in differences[0]


def test_converted_inputs_must_be_verified(tool, pair):
    reference, candidate = pair
    _edit_manifest(candidate, lambda m: _as_converted(m, verified=False))
    differences = tool.compare_runs(reference, candidate, converted_inputs=True)
    assert len(differences) == 1 and ".verified" in differences[0]


def test_converted_inputs_require_converted_from(tool, pair):
    reference, candidate = pair
    differences = tool.compare_runs(reference, candidate, converted_inputs=True)
    assert differences == ["manifest.inputs.converted_from: absent from the "
                           "candidate; it did not read files written by eiger2 "
                           "convert"]


def test_converted_inputs_still_compare_everything_else(tool, pair):
    reference, candidate = pair

    def converted_and_changed(m):
        _as_converted(m)
        m["inputs"]["n_rows"] = 11

    _edit_manifest(candidate, converted_and_changed)
    assert tool.compare_runs(reference, candidate, converted_inputs=True) == [
        "manifest.inputs.n_rows: 10 vs 11"]
