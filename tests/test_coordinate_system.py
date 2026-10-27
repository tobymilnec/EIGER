"""``eiger2 call --coordinate-system`` (V3-37): metadata only.

The option declares what the input coordinates mean and is recorded as
``input.coordinate_system``. EIGER uses ``start`` as given whatever the value,
so every output except that one manifest key is identical across values.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "Python"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from region_fdr_data import make_dataset  # noqa: E402

from eiger2 import RegionFdrConfig, call_coordinated_regions  # noqa: E402
from eiger2.cli import build_parser, main  # noqa: E402
from eiger2.coordination import COORDINATE_SYSTEMS  # noqa: E402


def _compare_runs():
    spec = importlib.util.spec_from_file_location(
        "compare_runs", ROOT / "tools" / "compare_runs.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_choices_and_default():
    assert COORDINATE_SYSTEMS == ("1-based", "0-based", "unspecified")
    parse = build_parser().parse_args
    base = ["call", "--betas", "b", "--locations", "l", "--out", "o"]
    assert parse(base).coordinate_system == "unspecified"
    for value in COORDINATE_SYSTEMS:
        assert parse(base + ["--coordinate-system", value]).coordinate_system == value


@pytest.mark.parametrize("value", ["1based", "bed", "one-based", ""])
def test_unknown_value_is_a_usage_error(value, capsys):
    with pytest.raises(SystemExit) as stop:
        main(["call", "--betas", "b", "--locations", "l", "--out", "o",
              "--coordinate-system", value])
    assert stop.value.code == 2
    assert "--coordinate-system" in capsys.readouterr().err


@pytest.fixture(scope="module")
def data():
    return make_dataset(seed=3737, n_samples=10,
                        chromosomes=(("chr1", 3_050), ("chr2", 250)))


def test_api_default_and_validation(data):
    betas, locations = data
    config = RegionFdrConfig(fdr_replicates=1, axis_mode="off")
    run = call_coordinated_regions(betas, locations, config=config)
    assert run.manifest["input"]["coordinate_system"] == "unspecified"
    run = call_coordinated_regions(betas, locations, config=config,
                                   coordinate_system="0-based")
    assert run.manifest["input"]["coordinate_system"] == "0-based"
    with pytest.raises(ValueError, match="coordinate_system must be one of"):
        call_coordinated_regions(betas, locations, config=config,
                                 coordinate_system="bed")


@pytest.fixture(scope="module")
def runs(tmp_path_factory, data):
    root = tmp_path_factory.mktemp("coordinate_system")
    betas, locations = data
    samples = [f"S{i}" for i in range(betas.shape[1])]
    pd.DataFrame(betas, columns=samples).to_csv(
        root / "betas.tsv", sep="\t", index=False, na_rep="NA")
    locations.to_csv(root / "cpgs.tsv", sep="\t", index=False)
    out = {}
    for value in (None, *COORDINATE_SYSTEMS):
        directory = root / f"out_{value}"
        extra = [] if value is None else ["--coordinate-system", value]
        assert main(["call", "--betas", str(root / "betas.tsv"),
                     "--locations", str(root / "cpgs.tsv"),
                     "--out", str(directory), "--fdr-replicates", "2",
                     "--save-null-scores", "--quiet", *extra]) == 0
        out[value] = directory
    return out


@pytest.mark.parametrize("value", [None, *COORDINATE_SYSTEMS])
def test_cli_records_the_value_under_input(runs, value):
    manifest = json.loads((runs[value] / "run_manifest.json").read_text())
    assert manifest["input"]["coordinate_system"] == (value or "unspecified")
    for block in ("settings", "resolved_configuration", "inputs"):
        assert "coordinate_system" not in manifest[block]


@pytest.mark.parametrize("value", ["1-based", "0-based"])
def test_only_the_recorded_value_differs(runs, value):
    compare = _compare_runs()
    differences = compare.compare_runs(runs[None], runs[value])
    assert len(differences) == 1, differences
    assert "input.coordinate_system" in differences[0]
    # explicit 'unspecified' is the default: identical
    assert compare.compare_runs(runs[None], runs["unspecified"]) == []
