"""``inputs.samples`` and ``inputs.samples_sha256`` (V3-21).

The call manifest records which samples were called, in column order, and a
digest of that list, so a downstream ``annotate`` can tell held-out samples
from calling samples. The keys are additive: ``tools/compare_runs.py``
ignores them when the reference (v2.2.0) lacks them.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Python"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from region_fdr_data import make_dataset  # noqa: E402

from eiger2 import RegionFdrConfig, call_coordinated_regions  # noqa: E402
from eiger2.cli import main  # noqa: E402
from eiger2.coordination import samples_sha256  # noqa: E402


@pytest.fixture(scope="module")
def data():
    return make_dataset(seed=909, n_samples=9,
                        chromosomes=(("chr1", 3_050), ("chr2", 200)))


def _config():
    return RegionFdrConfig(fdr_replicates=1, axis_mode="off")


def test_digest_is_sha256sum_of_one_name_per_line(tmp_path):
    names = ["S1", "tumour_02", "Ünïcode"]
    listing = tmp_path / "samples.txt"
    listing.write_text("".join(f"{n}\n" for n in names), encoding="utf-8")
    assert samples_sha256(names) == hashlib.sha256(listing.read_bytes()).hexdigest()
    assert samples_sha256(["a", "b"]) != samples_sha256(["b", "a"])


def test_api_records_sample_names_when_given(data):
    betas, locations = data
    names = [f"P{i}" for i in range(betas.shape[1])]
    run = call_coordinated_regions(betas, locations, sample_names=names,
                                   config=_config())
    assert run.manifest["inputs"] == {"samples": names,
                                      "samples_sha256": samples_sha256(names)}


def test_api_names_are_recorded_as_strings(data):
    betas, locations = data
    run = call_coordinated_regions(betas, locations,
                                   sample_names=list(range(betas.shape[1])),
                                   config=_config())
    assert run.manifest["inputs"]["samples"] == [str(i) for i in
                                                 range(betas.shape[1])]


def test_api_without_sample_names_has_no_inputs_block(data):
    betas, locations = data
    run = call_coordinated_regions(betas, locations, config=_config())
    assert "inputs" not in run.manifest


def _write_inputs(root: Path, betas, locations, names):
    pd.DataFrame(betas, columns=names).to_csv(
        root / "betas.tsv", sep="\t", index=False, na_rep="NA")
    locations.to_csv(root / "cpgs.tsv", sep="\t", index=False)
    pd.concat([locations, pd.DataFrame(betas, columns=names)], axis=1).to_csv(
        root / "matrix.tsv", sep="\t", index=False, na_rep="NA")


@pytest.mark.parametrize("form", ["betas", "matrix"])
def test_cli_manifest_records_samples_beside_the_files(tmp_path, data, form):
    betas, locations = data
    names = [f"sample_{i:02d}" for i in range(betas.shape[1])][::-1]
    _write_inputs(tmp_path, betas, locations, names)
    out = tmp_path / "out"
    inputs = (["--matrix", str(tmp_path / "matrix.tsv")] if form == "matrix" else
              ["--betas", str(tmp_path / "betas.tsv"),
               "--locations", str(tmp_path / "cpgs.tsv")])
    assert main(["call", *inputs, "--out", str(out), "--fdr-replicates", "1",
                 "--axis-annotations", "off", "--quiet"]) == 0
    manifest = json.loads((out / "run_manifest.json").read_text())
    block = manifest["inputs"]
    assert block["samples"] == names
    assert block["samples_sha256"] == samples_sha256(names)
    assert block["n_samples"] == len(names)
    assert len(block["files"]) == (1 if form == "matrix" else 2)
    assert all(len(f["sha256"]) == 64 for f in block["files"])
