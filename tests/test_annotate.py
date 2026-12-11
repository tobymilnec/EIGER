"""Unit tests for ``eiger2 annotate`` (spec 2.5 and 2.6; V3-19, V3-20, section 5)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Python"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from region_fdr_data import make_dataset  # noqa: E402

from eiger2 import RegionFdrConfig, call_coordinated_regions, cli  # noqa: E402
from eiger2.annotate import (  # noqa: E402
    INFERENCE_HELD_OUT,
    INFERENCE_SELECTIVE,
    INFERENCE_UNKNOWN,
    AnnotateConfig,
    annotate_regions,
    benjamini_hochberg,
    map_regions,
    region_betas,
)

# --------------------------------------------------------------------------
# a small two-group design with known effects
# --------------------------------------------------------------------------

N_REGIONS = 60
CPGS = 5


def _toy(n_per_group=8, paired=True, seed=0, missing=0.05):
    """60 regions of 5 CpGs; regions 0-19 hyper, 20-29 hypo, rest null."""

    rng = np.random.default_rng(seed)
    rows = N_REGIONS * CPGS
    start = 1_000 + 10 * np.arange(rows)
    locations = pd.DataFrame({"chr": "chr1", "start": start, "end": start + 1})
    level = rng.uniform(0.2, 0.8, rows)
    donor = rng.normal(0, 0.05, n_per_group)
    effect = np.zeros(rows)
    effect[: 20 * CPGS] = 0.2
    effect[20 * CPGS: 30 * CPGS] = -0.15
    ref = level[:, None] + rng.normal(0, 0.05, (rows, n_per_group))
    noise = rng.normal(0, 0.05, (rows, n_per_group))
    case = level[:, None] + effect[:, None] + noise
    if paired:
        ref += donor
        case += donor
    betas = np.clip(np.hstack([case, ref]), 0, 1)
    betas[rng.random(betas.shape) < missing] = np.nan
    samples = ([f"C{i}" for i in range(n_per_group)]
               + [f"R{i}" for i in range(n_per_group)])
    labels = pd.DataFrame({
        "sample": samples,
        "group": ["case"] * n_per_group + ["ref"] * n_per_group,
        "donor": [f"d{i}" for i in range(n_per_group)] * 2,
        "split": (["A"] * (n_per_group // 2)
                  + ["B"] * (n_per_group - n_per_group // 2)) * 2,
    })
    regions = pd.DataFrame({
        "region_id": [f"r{i}" for i in range(N_REGIONS)],
        "chr": "chr1",
        "start": start[::CPGS],
        "end": start[CPGS - 1::CPGS] + 1,
        "n_cpg": CPGS,
        "coordination_qvalue": 0.01,
        "coordination_selected": True,
        "axis_effect": 0.5,
    })
    return regions, betas, locations, samples, labels


def _annotate(data, **options):
    regions, betas, locations, samples, labels = data
    call_samples = options.pop("call_samples", None)
    config = AnnotateConfig(contrast=("case", "ref"), **options)
    return annotate_regions(regions, betas, locations, samples, labels, config,
                            call_samples=call_samples)


# --------------------------------------------------------------------------
# mapping and region values
# --------------------------------------------------------------------------


def test_regions_map_to_cpgs_by_coordinates():
    locations = pd.DataFrame({"chr": ["chr1", "chr1", "chr1", "chr2", "chr1"],
                              "start": [10, 20, 30, 20, 25],
                              "end": [11, 21, 31, 21, 40]})
    regions = pd.DataFrame({"chr": ["chr1", "chr2", "chr3", "chr1"],
                            "start": [10, 20, 1, 21], "end": [31, 21, 5, 22]})
    rows = map_regions(regions, locations)
    # row 4 starts inside region 0 but ends after it; chr3 has no rows
    assert [sorted(r.tolist()) for r in rows] == [[0, 1, 2], [3], [], []]


def test_region_values_need_enough_observed_cpgs():
    betas = np.array([[0.1, np.nan], [0.3, np.nan], [0.5, 0.4], [np.nan, 0.6]])
    rows = [np.array([0, 1, 2, 3]), np.array([2])]
    means, usable = region_betas(betas, rows, min_cpg=2, min_cpg_frac=0.5)
    # region 0 needs max(2, ceil(0.5 * 4)) = 2 observed CpGs
    assert np.allclose(means[0], [0.3, 0.5]) and usable[0].all()
    # region 1 has one CpG: never usable with min_cpg = 2
    assert not usable[1].any() and np.isnan(means[1]).all()


def test_bh_matches_the_benchmark_rule():
    p = np.array([0.01, np.nan, 0.04, 0.03, 0.5])
    q = benjamini_hochberg(p)
    assert np.isnan(q[1])
    assert np.allclose(q[[0, 2, 3, 4]], [0.04, 0.16 / 3, 0.16 / 3, 0.5])


# --------------------------------------------------------------------------
# the tests against scipy
# --------------------------------------------------------------------------


def _values(result, data, design="paired"):
    regions, betas, locations, samples, labels = data
    means, usable = region_betas(betas, map_regions(regions, locations))
    return means


def test_paired_t_matches_scipy():
    data = _toy(missing=0.0)
    table = _annotate(data, pair_column="donor", test="paired-t", min_delta=0).table
    means = _values(None, data)
    for i in range(N_REGIONS):
        res = stats.ttest_rel(means[i, :8], means[i, 8:])
        assert table["pvalue"][i] == pytest.approx(res.pvalue, rel=1e-9)
        assert table["statistic"][i] == pytest.approx(res.statistic, rel=1e-9)
    assert table["delta_beta"][0] == pytest.approx(np.mean(means[0, :8] - means[0, 8:]))


def test_welch_matches_scipy():
    data = _toy(paired=False, missing=0.0)
    table = _annotate(data, test="welch", min_delta=0).table
    means = _values(None, data)
    for i in range(N_REGIONS):
        res = stats.ttest_ind(means[i, :8], means[i, 8:], equal_var=False)
        assert table["pvalue"][i] == pytest.approx(res.pvalue, rel=1e-9)
        ci = stats.ttest_ind(means[i, :8], means[i, 8:],
                             equal_var=False).confidence_interval()
        assert table["delta_ci_lower"][i] == pytest.approx(ci.low, rel=1e-9)
        assert table["delta_ci_upper"][i] == pytest.approx(ci.high, rel=1e-9)


def test_wilcoxon_and_mwu_match_scipy():
    data = _toy(missing=0.0)
    means = _values(None, data)
    paired = _annotate(data, pair_column="donor", test="wilcoxon", min_delta=0).table
    unpaired = _annotate(data, test="mwu", min_delta=0).table
    for i in range(0, N_REGIONS, 7):
        w = stats.wilcoxon(means[i, :8] - means[i, 8:], zero_method="wilcox")
        # M7 B10-B14 item 8: exact at small n ("auto"), as scipy chooses
        u = stats.mannwhitneyu(means[i, :8], means[i, 8:], method="auto")
        assert paired["pvalue"][i] == pytest.approx(w.pvalue)
        assert unpaired["pvalue"][i] == pytest.approx(u.pvalue)


def test_sign_flip_is_exact_when_every_flip_fits():
    data = _toy(n_per_group=6, missing=0.0)
    result = _annotate(data, pair_column="donor", test="permutation",
                       n_permutations=100, min_delta=0)
    assert result.details["permutations"]["kind"] == "exact"
    assert result.details["permutations"]["n"] == 64
    means = _values(None, data)
    d = means[0, :6] - means[0, 6:]
    flips = np.array(np.meshgrid(*[[1, -1]] * 6)).reshape(6, -1)
    expected = np.mean(np.abs(d @ flips / 6) >= abs(d.mean()) - 1e-10)
    assert result.table["pvalue"][0] == pytest.approx(expected)
    assert result.table["p_min_achievable"][0] == pytest.approx(2 / 64)


def test_label_permutation_is_seeded_and_bounded():
    data = _toy(n_per_group=10, paired=False)
    a = _annotate(data, test="permutation", n_permutations=999, seed=3, min_delta=0)
    b = _annotate(data, test="permutation", n_permutations=999, seed=3, min_delta=0)
    c = _annotate(data, test="permutation", n_permutations=999, seed=4, min_delta=0)
    p = a.table["pvalue"].to_numpy()
    assert np.array_equal(p, b.table["pvalue"].to_numpy())
    assert not np.array_equal(p, c.table["pvalue"].to_numpy())
    assert np.all((p >= 1 / 1000) & (p <= 1))
    assert a.details["permutations"] == {
        "kind": "random", "n": 999, "seed": 3,
        "scheme": "permutations of the group labels"}
    # planted effects are found, null regions are not
    assert np.all(p[:20] == 1 / 1000)
    assert np.median(p[30:]) > 0.2


def test_permutation_p_agrees_with_welch_on_large_effects_and_nulls():
    data = _toy(n_per_group=10, paired=False, seed=5)
    perm = _annotate(data, test="permutation", min_delta=0).table["pvalue"]
    welch = _annotate(data, test="welch", min_delta=0).table["pvalue"]
    assert stats.spearmanr(perm[30:], welch[30:]).statistic > 0.8


def test_zero_variance_rule():
    regions, betas, locations, samples, labels = _toy(missing=0.0)
    betas = betas.copy()
    betas[:CPGS, :8] = betas[:CPGS, 8:]              # region 0: no difference
    betas[CPGS:2 * CPGS, 8:] = 0.3
    betas[CPGS:2 * CPGS, :8] = 0.4                   # region 1: constant +0.1
    table = _annotate((regions, betas, locations, samples, labels),
                      pair_column="donor", test="paired-t", min_delta=0).table
    assert table["pvalue"][0] == 1.0 and table["pvalue"][1] == 0.0
    assert table["degenerate_variance"][:2].all()
    assert table["direction"][0] == "none" and table["direction"][1] == "hyper"


# --------------------------------------------------------------------------
# families, filters and outputs of one run
# --------------------------------------------------------------------------


def test_single_stage_bh_family_is_before_the_effect_filter():
    data = _toy()
    loose = _annotate(data, pair_column="donor", test="paired-t", min_delta=0)
    strict = _annotate(data, pair_column="donor", test="paired-t", min_delta=0.18)
    assert np.array_equal(loose.table["qvalue"].to_numpy(),
                          strict.table["qvalue"].to_numpy(), equal_nan=True)
    assert strict.summary["bh_family"]["size"] == int(loose.table["assessable"].sum())
    passing = strict.passing
    assert (passing["delta_beta"].abs() >= 0.18).all()
    assert (passing["qvalue"] <= 0.05).all()
    assert set(passing["region_id"]) <= {f"r{i}" for i in range(30)}


def test_two_stage_family_is_the_discovery_filter():
    data = _toy(n_per_group=16)
    result = _annotate(data, pair_column="donor", discovery_split="A",
                       validation_split="B", min_delta=0.1)
    table = result.table
    family = table["assessable"] & (table["disc_delta_beta"].abs() >= 0.1)
    assert result.summary["bh_family"]["size"] == int(family.sum())
    assert table["val_qvalue"][~family].isna().all()
    replicated = set(table["region_id"][table["replicated"]])
    assert set(result.passing["region_id"]) == replicated
    assert table["replicated"][:20].all() and not table["replicated"][30:].any()
    assert result.details["test"] == "paired-t"
    assert (table["strong"] <= table["replicated"]).all()


def test_regions_are_selected_and_carried_columns_kept():
    regions, *rest = _toy()
    regions = regions.copy()
    regions.loc[5:, "coordination_selected"] = False
    result = _annotate((regions, *rest), pair_column="donor", test="paired-t")
    assert len(result.table) == 5
    assert result.summary["counts"]["input_regions"] == N_REGIONS
    assert (result.table["axis_effect"] == 0.5).all()
    assert (result.table["n_cpg_matrix"] == CPGS).all()
    every = _annotate((regions, *rest), pair_column="donor", test="paired-t",
                      select="all")
    assert len(every.table) == N_REGIONS
    regions["coordination_selected"] = pd.NA
    with pytest.raises(ValueError, match="--select all"):
        _annotate((regions, *rest))


# --------------------------------------------------------------------------
# labels and design checks
# --------------------------------------------------------------------------


@pytest.mark.parametrize("edit,message", [
    (lambda lab: pd.concat([lab, pd.DataFrame(
        [{"sample": "ghost", "group": "case", "donor": "x", "split": "A"}])]),
     "not in the matrix"),
    (lambda lab: pd.concat([lab, lab.iloc[:1]]), "more than once"),
    (lambda lab: lab.assign(group="other"), "not in the labels' groups"),
    (lambda lab: lab.drop(columns="sample"), "'sample' column"),
])
def test_label_errors(edit, message):
    regions, betas, locations, samples, labels = _toy()
    with pytest.raises(ValueError, match=message):
        _annotate((regions, betas, locations, samples, edit(labels)))


def test_unlabelled_samples_other_groups_and_incomplete_pairs_are_counted():
    regions, betas, locations, samples, labels = _toy()
    labels = labels.iloc[1:].copy()                 # C0's donor loses its case
    labels.loc[labels["sample"] == "R7", "group"] = "third"
    result = _annotate((regions, betas, locations, samples, labels),
                       pair_column="donor", test="paired-t")
    counts = result.summary["counts"]
    assert counts["matrix_samples_not_labelled"] == 1
    assert counts["labelled_samples_other_groups"] == 1
    assert counts["incomplete_pairs_dropped"] == 2   # d0 and d7
    assert result.details["design"]["tested_units"] == 6


def test_a_pair_with_two_samples_in_one_group_is_an_error():
    regions, betas, locations, samples, labels = _toy()
    labels = labels.copy()
    labels.loc[labels["sample"] == "R1", "donor"] = "d0"
    with pytest.raises(ValueError, match="more than one sample in a group"):
        _annotate((regions, betas, locations, samples, labels), pair_column="donor")


@pytest.mark.parametrize("call_samples,two_stage,expected_test,inference", [
    (["C0", "R0"], False, "permutation", INFERENCE_SELECTIVE),
    (["other"], False, "paired-t", INFERENCE_HELD_OUT),
    (None, False, "permutation", INFERENCE_UNKNOWN),
    (None, True, "paired-t", INFERENCE_UNKNOWN),
])
def test_default_test_follows_d6(call_samples, two_stage, expected_test, inference):
    options = {"pair_column": "donor", "call_samples": call_samples}
    if two_stage:
        options.update(discovery_split="A", validation_split="B")
    result = _annotate(_toy(n_per_group=12), **options)
    assert result.details["test"] == expected_test
    assert result.details["inference"] == inference


@pytest.mark.parametrize("pair_column,test", [("donor", "welch"), ("donor", "mwu"),
                                             (None, "paired-t"), (None, "wilcoxon")])
def test_a_test_must_fit_the_design(pair_column, test):
    with pytest.raises(ValueError, match="does not apply"):
        _annotate(_toy(), pair_column=pair_column, test=test)


@pytest.mark.parametrize("options,message", [
    ({"contrast": ("a", "a")}, "two different groups"),
    ({"discovery_split": "A"}, "both discovery_split"),
    ({"test": "anova"}, "test must be one of"),
    ({"min_samples_frac": 1.5}, "min_samples_frac"),
    ({"max_q": 0}, "max_q"),
])
def test_config_validation(options, message):
    config = {"contrast": ("case", "ref"), **options}
    with pytest.raises(ValueError, match=message):
        AnnotateConfig(**config).validate()


# --------------------------------------------------------------------------
# data-derived labels (spec 2.6)
# --------------------------------------------------------------------------


def test_derived_labels_get_no_p_values_on_the_same_samples():
    result = _annotate(_toy(), pair_column="donor", labels_source="derived",
                       test="paired-t", min_delta=0.1)
    assert result.table["pvalue"].isna().all() and result.table["qvalue"].isna().all()
    assert result.details["inference_blocked"] is True
    assert any("circular" in note for note in result.summary["notes"])
    # the effect filter still applies; there is no q to filter on
    assert len(result.passing) == int(result.table["passes_min_delta"].sum())


def test_derived_labels_can_be_forced_and_are_marked():
    result = _annotate(_toy(), pair_column="donor", labels_source="derived",
                       allow_invalid_inference=True, test="paired-t")
    assert result.table["pvalue"].notna().any()
    assert (result.table["inference_validity"] == "invalid_for_inference").all()


def test_derived_labels_are_fine_in_two_stage_mode():
    result = _annotate(_toy(n_per_group=16), pair_column="donor",
                       labels_source="derived", discovery_split="A",
                       validation_split="B")
    assert result.table["val_pvalue"].notna().any()
    assert not result.details["inference_blocked"]


# --------------------------------------------------------------------------
# the command line, on a real call
# --------------------------------------------------------------------------


@pytest.fixture(scope="module")
def called(tmp_path_factory):
    root = tmp_path_factory.mktemp("annotate_cli")
    betas, locations = make_dataset(seed=31, n_samples=16, block_strength=0.2,
                                    chromosomes=(("chr1", 3_200), ("chr2", 300)))
    samples = [f"S{i}" for i in range(16)]
    pd.DataFrame(betas, columns=samples).to_csv(root / "betas.tsv", sep="\t",
                                               index=False, na_rep="NA")
    locations.to_csv(root / "cpgs.tsv", sep="\t", index=False)
    assert cli.main(["call", "--betas", str(root / "betas.tsv"), "--locations",
                     str(root / "cpgs.tsv"), "--fdr-replicates", "5",
                     "--coordinate-system", "1-based", "--out", str(root / "run"),
                     "--quiet"]) == 0
    pd.DataFrame({"sample": samples, "group": ["t"] * 8 + ["n"] * 8,
                  "donor": [f"d{i}" for i in range(8)] * 2}).to_csv(
        root / "labels.tsv", sep="\t", index=False)
    return root


def _cli(called, out, *extra):
    return cli.main(["annotate", "--regions", str(called / "run" / "regions.csv"),
                     "--betas", str(called / "betas.tsv"), "--locations",
                     str(called / "cpgs.tsv"), "--labels", str(called / "labels.tsv"),
                     "--contrast", "t,n", "--out", str(out), "--quiet", *extra])


def test_cli_writes_every_output(called, tmp_path):
    assert _cli(called, tmp_path / "a", "--pair-column", "donor", "--select", "all",
                "--n-permutations", "199", "--write-region-betas") == 0
    out = tmp_path / "a"
    for name in ("annotations.csv", "annotated_regions.csv", "annotated_regions.bed",
                 "annotate_summary.json", "annotate_manifest.json", "region_betas.npy",
                 "region_betas_regions.tsv", "region_betas_samples.tsv"):
        assert (out / name).is_file(), name
    manifest = json.loads((out / "annotate_manifest.json").read_text())
    assert manifest["annotate_schema"] == "eiger.annotate/1"
    assert manifest["inference"] == INFERENCE_SELECTIVE
    assert manifest["same_matrix_as_call"] is True
    assert manifest["test"] == "permutation"
    assert manifest["coordinate_system"] == "1-based"
    assert manifest["bh_family"]["definition"].startswith("every assessable region")
    summary = json.loads((out / "annotate_summary.json").read_text())
    assert summary["call"]["threshold_ratio"]["observed_threshold"] > 0
    assert summary["sample_overlap_with_call"] == 16
    table = pd.read_csv(out / "annotations.csv")
    values = np.load(out / "region_betas.npy")
    assert values.shape == (len(table), 16)
    bed = (out / "annotated_regions.bed").read_text().splitlines()
    passing = pd.read_csv(out / "annotated_regions.csv")
    assert bed[0].startswith("track name=eiger_annotate")
    assert len(bed) == len(passing) + 1
    if len(passing):
        chrom, start, end, name, *_ = bed[1].split("\t")
        row = passing.iloc[0]
        assert (int(start), int(end)) == (row["start"] - 1, row["end"] - 1)
        assert name == f"{row['region_id']}|{row['direction']}"


def test_cli_rejects_a_coordinate_system_mismatch(called, tmp_path):
    with pytest.raises(SystemExit, match="called on 1-based coordinates"):
        _cli(called, tmp_path / "b", "--coordinate-system", "0-based")


@pytest.mark.parametrize("contrast", ["t", "t,", "t,n,x"])
def test_cli_contrast_needs_two_groups(called, tmp_path, contrast):
    with pytest.raises(SystemExit, match="CASE,REFERENCE"):
        cli.main(["annotate", "--regions", str(called / "run" / "regions.csv"),
                  "--betas", str(called / "betas.tsv"), "--locations",
                  str(called / "cpgs.tsv"), "--labels", str(called / "labels.tsv"),
                  "--contrast", contrast, "--out", str(tmp_path / "c")])


def test_cli_reports_label_errors_with_exit_1(called, tmp_path, capsys):
    labels = pd.read_csv(called / "labels.tsv", sep="\t")
    labels.loc[0, "sample"] = "ghost"
    labels.to_csv(tmp_path / "bad.tsv", sep="\t", index=False)
    code = cli.main(["annotate", "--regions", str(called / "run" / "regions.csv"),
                     "--betas", str(called / "betas.tsv"), "--locations",
                     str(called / "cpgs.tsv"), "--labels", str(tmp_path / "bad.tsv"),
                     "--contrast", "t,n", "--out", str(tmp_path / "d")])
    assert code == 1
    assert "not in the matrix" in capsys.readouterr().err


def test_api_call_manifest_sample_names_drive_inference(called):
    run = call_coordinated_regions(
        *make_dataset(seed=31, n_samples=16, chromosomes=(("chr1", 3_200),)),
        sample_names=[f"S{i}" for i in range(16)],
        config=RegionFdrConfig(discovery_only=True))
    assert run.manifest["inputs"]["samples"][0] == "S0"
