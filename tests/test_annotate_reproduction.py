"""``eiger2 annotate`` reproduces the benchmark's held-out association (V3-18, level 1).

The fixture (``tests/fixtures/annotate_cpgea_like``, built by
``tools/annotate_fixture.py``) holds a CPGEA-like extract and the per-region
output of ``cpgbench.analysis association`` run on it, unmodified, for both
splits. Two-stage ``annotate`` must give, per region:

* exactly the same ``disc_n_pairs``, ``val_n_pairs``, ``disc_estimable``,
  ``assessable`` and ``replicated``, and the same ``strong`` except where
  |val delta| is within 1e-6 of 0.10;
* ``disc_delta`` and ``val_delta`` within 1e-6 (the benchmark wrote ``%.6g``
  and computed in float32);
* ``val_p`` and ``val_q`` within 1e-4 relative;
* the same ``disc_direction`` and ``sign_concordant``, except where both
  discovery (or, for the sign, both validation) deltas lie within 1e-6 of
  zero (float32 vs float64 rounding of an exact zero, a V3-18 boundary case);
  p-values both below 1e-12 count as equal (float32 left a ~1e-64 p where the
  exact zero variance gives the benchmark rule's p = 0).

The post-hoc effect filter (``posthoc_filter.py``: keep |disc delta| >= 0.1,
then BH within that set) is ``--min-delta 0.1``; its replicated count must
match, discordant regions only within 1e-6 of the 0.1 or 0.05 boundaries.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Python"))

from eiger2 import cli  # noqa: E402
from eiger2.annotate import AnnotateConfig, annotate_regions  # noqa: E402

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "annotate_cpgea_like"
SPLITS = {"S1": ("A", "B"), "S2": ("B", "A")}
DIRECTION = {"hyper": 1, "hypo": -1, "none": 0}


@pytest.fixture(scope="module")
def extract():
    z = np.load(FIXTURE / "extract.npz")
    # The CPGEA store's decoding: code / 100 in float64, 255 = missing.
    lut = np.full(256, np.nan)
    lut[:101] = np.arange(101, dtype=np.float64) / 100.0
    locations = pd.DataFrame({"chr": "chr21", "start": z["pos1"],
                              "end": z["pos1"] + 1})
    return {
        "codes": z["codes"], "lut": lut, "betas": lut[z["codes"]],
        "samples": [str(s) for s in z["samples"]], "locations": locations,
        "regions": pd.read_csv(FIXTURE / "regions.csv"),
        "labels": pd.read_csv(FIXTURE / "labels.tsv", sep="\t", dtype=str),
    }


def _run(extract, split, min_delta):
    discovery, validation = SPLITS[split]
    config = AnnotateConfig(contrast=("tumour", "normal"), pair_column="donor",
                            discovery_split=discovery, validation_split=validation,
                            min_delta=min_delta)
    return annotate_regions(extract["regions"], extract["betas"],
                            extract["locations"], extract["samples"],
                            extract["labels"], config)


def _close(ours, expected, *, absolute=None, relative=None):
    ours, expected = np.asarray(ours, float), np.asarray(expected, float)
    assert np.array_equal(np.isfinite(ours), np.isfinite(expected))
    ok = np.isfinite(ours)
    diff = np.abs(ours[ok] - expected[ok])
    if absolute is not None:
        assert diff.max(initial=0) <= absolute
    if relative is not None:
        both_tiny = (ours[ok] < 1e-12) & (expected[ok] < 1e-12)
        scale = np.maximum(np.abs(expected[ok]), 1e-300)
        assert np.all((diff / scale <= relative) | both_tiny)


@pytest.mark.parametrize("split", ["S1", "S2"])
def test_two_stage_reproduces_cpgbench_association(extract, split):
    table = _run(extract, split, 0.0).table
    expected = pd.read_csv(FIXTURE / f"expected_{split}.tsv", sep="\t")
    assert list(table["region_id"]) == list(expected["call_id"])
    for ours, theirs in (("disc_n_units", "disc_n_pairs"),
                         ("val_n_pairs", "val_n_pairs"),
                         ("disc_estimable", "disc_estimable"),
                         ("assessable", "assessable"),
                         ("replicated", "replicated")):
        assert np.array_equal(table[ours].to_numpy(), expected[theirs].to_numpy()), ours
    _close(table["disc_delta_beta"], expected["disc_delta"], absolute=1e-6)
    _close(table["val_delta_beta"], expected["val_delta"], absolute=1e-6)
    assessable = table["assessable"].to_numpy()
    _close(table["val_pvalue"][assessable], expected["val_p"][assessable],
           relative=1e-4)
    _close(table["val_qvalue"], expected["val_q"], relative=1e-4)
    direction = table["disc_direction"].map(DIRECTION).to_numpy()
    differs = direction != expected["disc_direction"].to_numpy()
    near_zero = ((np.abs(table["disc_delta_beta"]) <= 1e-6)
                 & (np.abs(expected["disc_delta"]) <= 1e-6)).to_numpy()
    assert np.all(near_zero[differs])
    differs = (table["sign_concordant"].to_numpy()
               != expected["sign_concordant"].to_numpy())
    val_near_zero = ((np.abs(table["val_delta_beta"]) <= 1e-6)
                     & (np.abs(expected["val_delta"]) <= 1e-6)).to_numpy()
    assert np.all((near_zero | val_near_zero)[differs])
    # strong: |val delta| >= 0.10 -- the benchmark's float32 rounds an exact
    # 0.1 down; annotate counts it (within 1e-12) as reaching 0.10
    differs = table["strong"].to_numpy() != expected["strong"].to_numpy()
    at_threshold = (np.abs(np.abs(table["val_delta_beta"]) - 0.1) <= 1e-6).to_numpy()
    assert np.all(at_threshold[differs])
    # the fixture really exercises the edge rules
    assert table["val_degenerate_variance"].sum() >= 1
    assert (~table["disc_estimable"]).sum() >= 20
    assert table["replicated"].sum() > 100


@pytest.mark.parametrize("split", ["S1", "S2"])
def test_min_delta_reproduces_the_posthoc_effect_filter(extract, split):
    table = _run(extract, split, 0.1).table
    expected = pd.read_csv(FIXTURE / f"expected_{split}.tsv", sep="\t")
    # posthoc_filter.py, verbatim logic on the benchmark's regions.tsv
    x = expected[expected["assessable"]].copy()
    x = x[x["disc_delta"].abs() >= 0.1]
    p = x["val_p"].to_numpy()
    n = len(p)
    order = np.argsort(p)
    q = np.empty(n)
    q[order] = np.minimum.accumulate((p[order] * n / np.arange(1, n + 1))[::-1])[::-1]
    q = np.minimum(q, 1)
    replicated = (q <= 0.05) & x["sign_concordant"].to_numpy()
    theirs = set(x["call_id"][replicated])
    ours = set(table["region_id"][table["replicated"]])
    discordant = theirs ^ ours
    by_id = table.set_index("region_id")
    for region in discordant:
        row = by_id.loc[region]
        assert (abs(abs(row["disc_delta_beta"]) - 0.1) <= 1e-6
                or abs(row["val_qvalue"] - 0.05) <= 1e-6), region
    assert len(ours) > 100
    # the filtered set itself differs only at |disc delta| = 0.1
    filtered = set(table["region_id"][table["passes_min_delta"]])
    for region in filtered ^ set(x["call_id"]):
        assert abs(abs(by_id.loc[region, "disc_delta_beta"]) - 0.1) <= 1e-6, region


def test_the_cli_reproduces_it_from_uint8_codes(extract, tmp_path):
    """The same run through ``eiger2 annotate`` with ``.npy`` codes and ``--lut``."""

    np.save(tmp_path / "x.codes.npy", extract["codes"])
    np.save(tmp_path / "x.lut.npy", extract["lut"])
    pd.DataFrame({"sample": extract["samples"]}).to_csv(
        tmp_path / "x.samples.tsv", sep="\t", index=False)
    extract["locations"].to_csv(tmp_path / "x.locations.tsv", sep="\t", index=False)
    assert cli.main([
        "annotate", "--regions", str(FIXTURE / "regions.csv"),
        "--betas", str(tmp_path / "x.codes.npy"), "--lut", str(tmp_path / "x.lut.npy"),
        "--samples", str(tmp_path / "x.samples.tsv"),
        "--locations", str(tmp_path / "x.locations.tsv"),
        "--labels", str(FIXTURE / "labels.tsv"), "--contrast", "tumour,normal",
        "--pair-column", "donor", "--discovery-split", "A",
        "--validation-split", "B", "--min-delta", "0", "--out", str(tmp_path / "out"),
        "--quiet",
    ]) == 0
    written = pd.read_csv(tmp_path / "out" / "annotations.csv")
    expected = pd.read_csv(FIXTURE / "expected_S1.tsv", sep="\t")
    assert np.array_equal(written["replicated"].to_numpy(),
                          expected["replicated"].to_numpy())
    _close(written["val_delta_beta"], expected["val_delta"], absolute=1e-6)
