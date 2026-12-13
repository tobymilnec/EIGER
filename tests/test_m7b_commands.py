"""P1 M7b: the other commands and the Python API, with no ``call`` output change.

One test (or one parametrised group) per item of ``P1_M7_SPEC.md`` section 4,
M7b. Each asserts the specific defect; each fails on v2.3.1 (``e7c3614``)
unless the item was dropped (see ``REVIEW_P1_M7ab.md``).

* C16  ``compare`` reads ``chr`` as text: numeric-only A against {1, X} B.
* C17  ``annotate --storage-dtype float32`` reads a float32 ``.npy``.
* C18a a headerless ``--matrix`` with an ambiguous coordinate layout fails.
* C18b sample names that are coordinate names are not silently dropped.
* C18d ``--locations`` reads ``chr`` as text, "NA" included; ``convert``
       without ``--codes`` leaves no stale codes behind.
* C15  ``build_cpg_reference(chromosomes=None)`` keeps chromosomes first seen
       in a later file; filters are normalised; an empty reference is an error.
* C15d uint16 clipping keeps the methylated / total ratio.
* B10-B14 (2)-(10): the ``annotate`` statistics items. (1), the paired-t
       two-pass variance, was decided later (option b, 2026-12-13) and is
       tested in ``test_m7e_paired_t.py``.
"""

from __future__ import annotations

import gzip
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[0] / "Python"))
sys.path.insert(0, str(HERE))

from region_fdr_data import make_dataset  # noqa: E402
from test_annotate import CPGS, _annotate, _toy  # noqa: E402

from eiger2 import cli  # noqa: E402
from eiger2 import io as eio  # noqa: E402
from eiger2.annotate import AnnotateConfig  # noqa: E402
from eiger2.convert import convert_paths  # noqa: E402

# --------------------------------------------------------------------------
# C16: compare reads chr as text
# --------------------------------------------------------------------------


def test_c16_compare_numeric_only_a_against_1_and_x_b(tmp_path):
    """A has only chromosome 1 (pandas reads int 1), B has 1 and X (pandas
    reads str "1"): v2.3.1 matched no chromosome and reported shared_bp 0."""

    a = pd.DataFrame({"region_id": ["a1"], "chr": [1], "start": [100], "end": [200],
                      "coordination_selected": [True]})
    b = pd.DataFrame({"region_id": ["b1", "b2"], "chr": ["1", "X"],
                      "start": [150, 100], "end": [300, 200],
                      "coordination_selected": [True, True]})
    a.to_csv(tmp_path / "a.csv", index=False)
    b.to_csv(tmp_path / "b.csv", index=False)
    assert cli.main(["compare", "--regions-a", str(tmp_path / "a.csv"),
                     "--regions-b", str(tmp_path / "b.csv"),
                     "--out", str(tmp_path / "out")]) == 0
    summary = pd.read_csv(tmp_path / "out" / "comparison_summary.csv")
    assert summary["shared_bp"].item() == 50
    assert summary["A_bp"].item() == 100 and summary["B_bp"].item() == 250


def test_c16_compare_keeps_a_chromosome_named_na(tmp_path):
    """"NA" is a chromosome name here, not a missing value."""

    frame = pd.DataFrame({"region_id": ["r1"], "chr": ["NA"], "start": [10],
                          "end": [20], "coordination_selected": [True]})
    frame.to_csv(tmp_path / "a.csv", index=False)
    frame.to_csv(tmp_path / "b.csv", index=False)
    assert cli.main(["compare", "--regions-a", str(tmp_path / "a.csv"),
                     "--regions-b", str(tmp_path / "b.csv"),
                     "--out", str(tmp_path / "out")]) == 0
    summary = pd.read_csv(tmp_path / "out" / "comparison_summary.csv")
    assert summary["shared_bp"].item() == 10


# --------------------------------------------------------------------------
# C17: annotate --storage-dtype
# --------------------------------------------------------------------------


@pytest.fixture(scope="module")
def float32_inputs(tmp_path_factory):
    root = tmp_path_factory.mktemp("c17")
    betas, locations = make_dataset(seed=17, n_samples=8,
                                    chromosomes=(("chr1", 600),))
    samples = [f"S{i}" for i in range(8)]
    pd.DataFrame(betas, columns=samples).to_csv(root / "betas.tsv", sep="\t",
                                               index=False, na_rep="NA")
    locations.to_csv(root / "cpgs.tsv", sep="\t", index=False)
    assert cli.main(["convert", "--betas", str(root / "betas.tsv"), "--locations",
                     str(root / "cpgs.tsv"), "--out", str(root / "x.npy"),
                     "--storage-dtype", "float32"]) == 0
    starts = locations["start"].to_numpy()
    pd.DataFrame({"region_id": ["r0", "r1"], "chr": "chr1",
                  "start": [starts[0], starts[100]],
                  "end": [starts[20] + 1, starts[130] + 1]}).to_csv(
        root / "regions.csv", index=False)
    pd.DataFrame({"sample": samples, "group": ["t"] * 4 + ["n"] * 4}).to_csv(
        root / "labels.tsv", sep="\t", index=False)
    return root


def _annotate_cli(root: Path, out: Path, *extra) -> int:
    paths = convert_paths(root / "x.npy")
    return cli.main(["annotate", "--regions", str(root / "regions.csv"),
                     "--betas", str(paths["matrix"]), "--samples",
                     str(paths["samples"]), "--locations", str(paths["locations"]),
                     "--labels", str(root / "labels.tsv"), "--contrast", "t,n",
                     "--select", "all", "--test", "welch", "--out", str(out),
                     "--quiet", *extra])


def test_c17_annotate_reads_a_float32_npy_with_storage_dtype(float32_inputs, tmp_path):
    """v2.3.1's annotate had no --storage-dtype (argparse exit 2)."""

    assert _annotate_cli(float32_inputs, tmp_path / "a",
                         "--storage-dtype", "float32") == 0
    table = pd.read_csv(tmp_path / "a" / "annotations.csv")
    assert len(table) == 2 and table["delta_beta"].notna().all()


def test_c17_annotate_error_names_a_flag_annotate_has(float32_inputs, tmp_path):
    with pytest.raises(SystemExit, match="--storage-dtype float32") as error:
        _annotate_cli(float32_inputs, tmp_path / "b")
    flags = {flag for action in _subparser("annotate")._actions
             for flag in action.option_strings}
    assert "--storage-dtype" in flags, str(error.value)


def _subparser(name):
    parser = cli.build_parser()
    for action in parser._actions:
        if getattr(action, "choices", None) and name in action.choices:
            return action.choices[name]
    raise AssertionError(name)


# --------------------------------------------------------------------------
# C18a / C18b: coordinate columns of --matrix and --betas
# --------------------------------------------------------------------------


def test_c18a_headerless_matrix_with_two_coordinate_columns_fails(tmp_path):
    """chr, start, then samples: v2.3.1 took sample 0 as ``end`` and dropped
    it from the samples without a word."""

    rng = np.random.default_rng(0)
    values = np.round(rng.random((50, 4)), 3)
    frame = pd.DataFrame({"chr": "chr1", "start": 1000 + 10 * np.arange(50)})
    frame = pd.concat([frame, pd.DataFrame(values)], axis=1)
    frame.to_csv(tmp_path / "m.tsv", sep="\t", header=False, index=False)
    with pytest.raises(SystemExit, match="cannot tell"):
        cli.load_matrix_file(tmp_path / "m.tsv", no_header=True)


def test_c18a_headerless_bed_matrix_still_reads_every_sample(tmp_path):
    rng = np.random.default_rng(1)
    values = np.round(rng.random((50, 4)), 3)
    start = 1000 + 10 * np.arange(50)
    frame = pd.concat([pd.DataFrame({"chr": "chr1", "start": start,
                                     "end": start + 1}),
                       pd.DataFrame(values)], axis=1)
    frame.to_csv(tmp_path / "m.tsv", sep="\t", header=False, index=False)
    matrix, locations, samples = cli.load_matrix_file(tmp_path / "m.tsv",
                                                      no_header=True)
    assert matrix.shape == (50, 4) and samples == ["S0", "S1", "S2", "S3"]
    assert np.array_equal(locations["end"].to_numpy(), start + 1)


@pytest.mark.parametrize("names", [["POS", "S1", "S2"], ["index", "S1", "S2"],
                                   ["S0", "start", "S2"]])
def test_c18b_betas_sample_named_like_a_coordinate_is_not_dropped(tmp_path, names):
    """v2.3.1 dropped every --betas column with a coordinate name, so a sample
    called POS, index or start vanished silently."""

    rng = np.random.default_rng(2)
    values = np.round(rng.random((30, 3)), 3)
    pd.DataFrame(values, columns=names).to_csv(tmp_path / "b.tsv", sep="\t",
                                               index=False)
    start = 1000 + 10 * np.arange(30)
    pd.DataFrame({"chr": "chr1", "start": start, "end": start + 1}).to_csv(
        tmp_path / "l.tsv", sep="\t", index=False)
    try:
        matrix, _locations, samples = cli.load_inputs(tmp_path / "b.tsv",
                                                      tmp_path / "l.tsv")
    except SystemExit as exc:
        assert "rename" in str(exc) and any(n in str(exc) for n in names)
    else:
        assert samples == names and matrix.shape == (30, 3)


def test_c18b_matrix_sample_named_pos_is_not_dropped(tmp_path):
    rng = np.random.default_rng(3)
    start = 1000 + 10 * np.arange(30)
    frame = pd.DataFrame({"chr": "chr1", "start": start, "end": start + 1,
                          "POS": np.round(rng.random(30), 3),
                          "S1": np.round(rng.random(30), 3)})
    frame.to_csv(tmp_path / "m.tsv", sep="\t", index=False)
    try:
        matrix, _locations, samples = cli.load_matrix_file(tmp_path / "m.tsv")
    except SystemExit as exc:
        assert "POS" in str(exc) and "rename" in str(exc)
    else:
        assert samples == ["POS", "S1"] and matrix.shape == (30, 2)


def test_c18b_real_coordinate_columns_in_betas_are_still_dropped(tmp_path, capsys):
    """A leaked ``start`` / ``strand`` column (positions, text) is still not a
    sample; it is dropped as before, and now said so."""

    rng = np.random.default_rng(4)
    start = 1000 + 10 * np.arange(30)
    frame = pd.DataFrame({"start": start, "strand": "+",
                          "S1": np.round(rng.random(30), 3),
                          "S2": np.round(rng.random(30), 3)})
    frame.to_csv(tmp_path / "b.tsv", sep="\t", index=False)
    pd.DataFrame({"chr": "chr1", "start": start, "end": start + 1}).to_csv(
        tmp_path / "l.tsv", sep="\t", index=False)
    matrix, _locations, samples = cli.load_inputs(tmp_path / "b.tsv",
                                                  tmp_path / "l.tsv")
    assert samples == ["S1", "S2"] and matrix.shape == (30, 2)
    assert "start" in capsys.readouterr().err


# --------------------------------------------------------------------------
# C18d: chr as text in --locations; stale codes after convert
# --------------------------------------------------------------------------


def test_c18d_locations_read_chr_as_text_with_an_na_chromosome(tmp_path):
    """pandas reads 1, 2, NA as floats 1.0, 2.0, NaN; v2.3.1 then stored the
    chromosomes "1.0", "2.0" and "nan"."""

    pd.DataFrame({"chr": ["1", "1", "2", "NA"], "start": [10, 20, 30, 40],
                  "end": [11, 21, 31, 41]}).to_csv(tmp_path / "l.tsv", sep="\t",
                                                   index=False)
    locations = cli._load_locations(tmp_path / "l.tsv")
    assert locations["chr"].tolist() == ["1", "1", "2", "NA"]
    (tmp_path / "n.tsv").write_text("1\t10\t11\n2\t30\t31\nNA\t40\t41\n")
    headerless = cli._load_locations(tmp_path / "n.tsv", no_header=True)
    assert headerless["chr"].tolist() == ["1", "2", "NA"]


def test_c18d_convert_without_codes_removes_stale_codes(tmp_path):
    """``convert --codes`` then ``convert --force`` without codes: v2.3.1 left
    the old X.codes.npy and X.lut.npy beside the new matrix."""

    betas, locations = make_dataset(seed=5, n_samples=6, chromosomes=(("chr1", 300),))
    samples = [f"S{i}" for i in range(6)]
    pd.DataFrame(np.round(betas, 2), columns=samples).to_csv(
        tmp_path / "b.tsv", sep="\t", index=False, na_rep="NA", float_format="%.2f")
    locations.to_csv(tmp_path / "l.tsv", sep="\t", index=False)
    argv = ["convert", "--betas", str(tmp_path / "b.tsv"), "--locations",
            str(tmp_path / "l.tsv"), "--out", str(tmp_path / "x.npy")]
    assert cli.main([*argv, "--codes"]) == 0
    paths = convert_paths(tmp_path / "x.npy")
    assert paths["codes"].is_file() and paths["lut"].is_file()
    assert cli.main([*argv, "--force"]) == 0
    assert not paths["codes"].exists() and not paths["lut"].exists()
    record = json.loads(paths["record"].read_text())
    assert record["codes"]["written"] is False


# --------------------------------------------------------------------------
# C15 / C15d: io.build_cpg_reference and convert_cov_files
# --------------------------------------------------------------------------


def _cov(path: Path, rows) -> Path:
    with gzip.open(path, "wt") as handle:
        for chrom, pos, meth, unmeth in rows:
            total = meth + unmeth
            pct = 100.0 * meth / total if total else 0.0
            handle.write(f"{chrom}\t{pos}\t{pos}\t{pct:.4f}\t{meth}\t{unmeth}\n")
    return path


def test_c15_reference_keeps_a_chromosome_first_seen_in_file_2(tmp_path):
    """chromosomes=None: v2.3.1 named chromosomes from the first file only, so
    chrY (file 2 only) was not on the grid under its own name."""

    one = _cov(tmp_path / "a.cov.gz", [("chr1", 100, 1, 1), ("chr1", 200, 1, 1)])
    two = _cov(tmp_path / "b.cov.gz", [("chr1", 100, 1, 1), ("chrY", 50, 1, 1)])
    reference = eio.build_cpg_reference([one, two], chromosomes=None,
                                        progress=False)
    frame = reference.locations()
    assert sorted(set(frame["chr"])) == ["1", "Y"]
    assert frame[frame["chr"] == "Y"]["end"].tolist() == [50]
    assert len(reference) == 3


def test_c15_chromosome_filter_is_normalised(tmp_path):
    one = _cov(tmp_path / "a.cov.gz", [("chr1", 100, 1, 1), ("chr2", 100, 1, 1)])
    reference = eio.build_cpg_reference([one], chromosomes=["chr1"], progress=False)
    assert reference.locations()["chr"].tolist() == ["1"]


def test_c15_an_empty_reference_is_an_error(tmp_path):
    one = _cov(tmp_path / "a.cov.gz", [("chr1", 100, 1, 1)])
    with pytest.raises(ValueError, match="no CpG"):
        eio.build_cpg_reference([one], chromosomes=["chr5"], progress=False)


def test_c15d_uint16_clipping_keeps_the_methylated_fraction(tmp_path):
    """meth 40,000 and unmeth 40,000: v2.3.1 clipped only the total, storing
    40,000 / 65,535 = 0.61 for a CpG that is 0.50 methylated."""

    one = _cov(tmp_path / "a.cov.gz", [("chr1", 100, 40_000, 40_000),
                                       ("chr1", 200, 3, 1)])
    reference = eio.build_cpg_reference([one], progress=False)
    (out,) = eio.convert_cov_files([one], reference, tmp_path / "cache",
                                   progress=False)
    counts = np.load(out).astype(float)
    fraction = counts[:, 0] / counts[:, 1]
    assert counts[0, 1] == 65_535
    assert abs(fraction[0] - 0.5) <= 1 / 65_535
    assert counts[1].tolist() == [3, 4]


# --------------------------------------------------------------------------
# B10-B14: annotate statistics, items (2)-(10)
# --------------------------------------------------------------------------


def _noise_zero(paired: bool):
    """Region 0: every CASE value is 0.1 + 0.2 and every REFERENCE value 0.3,
    so the difference is float noise (5.6e-17) with zero variance."""

    regions, betas, locations, samples, labels = _toy(missing=0.0, paired=paired)
    betas = betas.copy()
    betas[:CPGS, :8] = 0.1 + 0.2
    betas[:CPGS, 8:] = 0.3
    return regions, betas, locations, samples, labels


@pytest.mark.parametrize("paired,test", [(True, "paired-t"), (False, "welch"),
                                         (True, "wilcoxon")])
def test_b2_float_noise_difference_is_zero_not_p_0(paired, test):
    """v2.3.1 compared with == 0: a 5.6e-17 mean difference with zero variance
    got p = 0 (t-tests), and the Wilcoxon test ranked the noise."""

    data = _noise_zero(paired)
    options = {"pair_column": "donor"} if paired else {}
    table = _annotate(data, test=test, min_delta=0, **options).table
    assert 0 < abs(table["delta_beta"][0]) < 1e-15
    assert table["pvalue"][0] == 1.0
    assert bool(table["degenerate_variance"][0])


def test_b3_two_stage_max_q_none_applies_no_q_filter():
    """``--max-q 1`` (max_q None): v2.3.1 put 0.05 back in two-stage mode."""

    data = _toy(n_per_group=16)
    result = _annotate(data, pair_column="donor", discovery_split="A",
                       validation_split="B", min_delta=0, max_q=None)
    table = result.table
    family = table["assessable"] & (table["disc_delta_beta"].abs() >= 0)
    expected = family & table["sign_concordant"]
    assert (table["val_qvalue"][expected] > 0.05).any()
    assert np.array_equal(table["replicated"].to_numpy(), expected.to_numpy())


def test_b4_two_stage_warns_when_validation_samples_were_called():
    data = _toy(n_per_group=16)
    samples = data[3]
    result = _annotate(data, pair_column="donor", discovery_split="A",
                       validation_split="B", call_samples=samples)
    assert any("winner's curse" in note for note in result.summary["notes"])
    called = ["C0", "R0"]                    # discovery samples only
    held_out = _annotate(data, pair_column="donor", discovery_split="A",
                         validation_split="B", call_samples=called)
    validation = set(data[4].loc[data[4]["split"] == "B", "sample"])
    assert not validation & set(called)
    assert not any("winner's curse" in n for n in held_out.summary["notes"])


def test_b5_derived_label_blocking_clears_every_inference_column():
    result = _annotate(_toy(), pair_column="donor", labels_source="derived",
                       test="paired-t", min_delta=0.1)
    table = result.table
    assert (table["test"] == "not_tested").all()
    assert table["statistic"].isna().all()
    assert table["delta_ci_lower"].isna().all() and table["delta_ci_upper"].isna().all()
    assert result.summary["counts"]["tested"] == 0
    assert table["delta_beta"].notna().any()          # the effect is kept


@pytest.mark.parametrize("missing", ["nan", "blank"])
def test_b6_missing_pair_keys_are_counted_as_dropped(missing):
    """C0's donor is missing; with "blank" R1's is too. v2.3.1 dropped NaN keys
    without counting them, and paired the two blanks with each other."""

    regions, betas, locations, samples, labels = _toy()
    labels = labels.copy().astype(object)
    if missing == "nan":
        labels.loc[labels["sample"] == "C0", "donor"] = np.nan
        dropped = 2                       # C0 (no key) and d0 (R0 alone)
    else:
        labels.loc[labels["sample"].isin(["C0", "R1"]), "donor"] = ""
        dropped = 4                       # C0, R1, d0 (R0 alone), d1 (C1 alone)
    result = _annotate((regions, betas, locations, samples, labels),
                       pair_column="donor", test="paired-t")
    assert result.summary["counts"]["incomplete_pairs_dropped"] == dropped
    assert result.details["design"]["tested_units"] == 8 - (dropped + 1) // 2


def test_b7_duplicate_matrix_sample_names_are_rejected():
    regions, betas, locations, samples, labels = _toy()
    samples = list(samples)
    samples[1] = samples[0]
    labels = labels[labels["sample"] != "C1"]
    with pytest.raises(ValueError, match="more than once"):
        _annotate((regions, betas, locations, samples, labels), test="welch")


def test_b8_mann_whitney_is_exact_at_small_n():
    data = _toy(n_per_group=4, missing=0.0, paired=False)
    table = _annotate(data, test="mwu", min_delta=0).table
    regions, betas, *_ = data
    means = betas.reshape(-1, CPGS, 8).mean(axis=1)
    for i in (0, 25, 40):
        exact = stats.mannwhitneyu(means[i, :4], means[i, 4:], method="auto")
        assert table["pvalue"][i] == pytest.approx(exact.pvalue, rel=1e-12)
    asymptotic = stats.mannwhitneyu(means[0, :4], means[0, 4:], method="asymptotic")
    assert table["pvalue"][0] != pytest.approx(asymptotic.pvalue, rel=1e-6)


def test_b9_confidence_intervals_only_for_testable_regions():
    """Region 0 has too few usable CASE samples to be tested; v2.3.1 still
    reported a confidence interval for it."""

    regions, betas, locations, samples, labels = _toy(missing=0.0, paired=False)
    betas = betas.copy()
    betas[:CPGS, :5] = np.nan                 # 3 of 8 CASE samples left
    table = _annotate((regions, betas, locations, samples, labels), test="welch",
                      min_delta=0).table
    assert not table["assessable"][0]
    assert math.isnan(table["delta_ci_lower"][0])
    assert math.isnan(table["delta_ci_upper"][0])
    assert table["delta_ci_lower"][1:].notna().all()


def test_b10_min_delta_nan_is_rejected():
    with pytest.raises(ValueError, match="min_delta"):
        AnnotateConfig(contrast=("a", "b"), min_delta=float("nan")).validate()


# --------------------------------------------------------------------------
# M7ab fix F1: C18d must not change how v2.3.1 parsed chromosome names
# --------------------------------------------------------------------------

#: Spellings that v2.2.0 and v2.3.1 read as the integers 1 and 2, so ``call``
#: wrote chromosomes "1" and "2". They must still do so.
F1_SPELLINGS = {"zero_padded": ("01", "02"), "plus_sign": ("+1", "+2"),
                "space_padded": (" 1", " 2")}


@pytest.fixture(scope="module")
def f1_data():
    return make_dataset(seed=7, n_samples=10,
                        chromosomes=(("chr1", 3050), ("chr2", 3050)))


def _f1_write(root: Path, data, names: tuple[str, str], layout: str) -> list[str]:
    betas, locations = data
    root.mkdir(parents=True, exist_ok=True)
    samples = [f"S{i}" for i in range(betas.shape[1])]
    locations = locations.copy()
    locations["chr"] = locations["chr"].map({"chr1": names[0], "chr2": names[1]})
    frame = pd.DataFrame(betas, columns=samples)
    if layout == "matrix":
        pd.concat([locations, frame], axis=1).to_csv(
            root / "m.tsv", sep="\t", index=False, na_rep="NA")
        return ["--matrix", str(root / "m.tsv")]
    frame.to_csv(root / "b.tsv", sep="\t", index=False, na_rep="NA")
    locations.to_csv(root / "l.tsv", sep="\t", index=False)
    return ["--betas", str(root / "b.tsv"), "--locations", str(root / "l.tsv")]


def _f1_call(root: Path, inputs: list[str], mode: list[str]) -> dict[str, bytes]:
    out = root / "out"
    assert cli.main(["call", *inputs, *mode, "--fdr-replicates", "2",
                     "--out", str(out), "--quiet"]) == 0
    return {name: (out / name).read_bytes() for name in
            ("regions.csv", "discoveries.csv", "permutations.csv")
            if (out / name).exists()}


@pytest.mark.parametrize("spelling", list(F1_SPELLINGS))
def test_f1_numeric_chromosome_spellings_parse_as_in_v231(tmp_path, spelling):
    """v2.3.1 read ``01``, ``+1`` and `` 1`` as 1; 8a4ffbb kept the spelling."""

    names = F1_SPELLINGS[spelling]
    pd.DataFrame({"chr": list(names), "start": [10, 20], "end": [11, 21]}).to_csv(
        tmp_path / "l.tsv", sep="\t", index=False)
    assert cli._load_locations(tmp_path / "l.tsv")["chr"].tolist() == ["1", "2"]
    pd.DataFrame({"chr": list(names), "start": [10, 20], "end": [11, 21],
                  "S1": [0.1, 0.2]}).to_csv(tmp_path / "m.tsv", sep="\t", index=False)
    _m, locations, _s = cli.load_matrix_file(tmp_path / "m.tsv")
    assert locations["chr"].tolist() == ["1", "2"]


@pytest.mark.parametrize("layout", ["betas", "matrix"])
@pytest.mark.parametrize("spelling", list(F1_SPELLINGS))
def test_f1_legacy_call_bytes_match_the_v231_parse(tmp_path, f1_data, layout,
                                                    spelling):
    """``call --legacy`` on each spelling writes the bytes of the plain ``1``/``2``
    run, which is what v2.3.1 (and v2.2.0) wrote for these spellings."""

    legacy = ["--legacy"]
    plain = _f1_call(tmp_path / "plain",
                     _f1_write(tmp_path / "plain", f1_data, ("1", "2"), layout), legacy)
    other = _f1_call(tmp_path / spelling,
                     _f1_write(tmp_path / spelling, f1_data, F1_SPELLINGS[spelling],
                               layout), legacy)
    assert other == plain
    assert b"\n1," in plain["regions.csv"] or b",1," in plain["regions.csv"]


def test_f1_win_call_bytes_match_the_v231_parse(tmp_path, f1_data):
    plain = _f1_call(tmp_path / "plain",
                     _f1_write(tmp_path / "plain", f1_data, ("1", "2"), "betas"), [])
    padded = _f1_call(tmp_path / "padded",
                      _f1_write(tmp_path / "padded", f1_data, ("01", "02"), "betas"),
                      [])
    assert padded == plain
