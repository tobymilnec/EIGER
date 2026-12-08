#!/usr/bin/env python3
"""Synthetic inputs and the case list for the differential identity test.

    python tools/differential_cases.py --out DIR [--list]

Writes every dataset the differential cases need into ``DIR`` (one
subdirectory per dataset) and prints the case list. Used by
``tools/differential.py``, which runs each case through ``eiger2 call`` with
the reference install (v2.2.0 from its tag) and the checkout, then compares
the outputs with ``tools/compare_runs.py``.

The datasets are small (at most ~4,000 CpGs) so that every case runs in a few
seconds, and deterministic: numpy's PCG64 generator with fixed seeds, values
written with a fixed ``%.4f`` format. The reference and candidate read the
same files, so the generator's own environment does not affect identity.

The case list is the trimmed identity list of the v2.3.0 release spec (LEAN
SCOPE): modes, statistics, sample counts at pairwise-summation branch points,
missing data, all-missing and constant rows, chromosome geometry with
permutation chunks cut off chromosome boundaries, unsorted input, B = 1 and 3,
mask-fixed with and without missing data, ``no_candidates``,
``--discovery-only``, axis annotations on and off, TSV, ``.gz``, ``--matrix``,
float32 storage, and ``.npy`` + ``--samples`` input written by the candidate's
``eiger2 convert`` (float64, float32 and uint8 codes; the reference reads the
text files they were converted from), and the per-row finite counts computed
in small blocks. The low-memory axis block size joins with milestone M4.
"""

from __future__ import annotations

import argparse
import gzip
import shutil
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------
# datasets
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Dataset:
    """Parameters of one synthetic CpG-by-sample matrix."""

    seed: int
    n_samples: int = 20
    #: (name, n_cpg) per chromosome. One chromosome of >= 3,002 CpGs keeps the
    #: default (win) profile's distant-lag threshold feasible.
    chromosomes: tuple[tuple[str, int], ...] = (("chr1", 3_300), ("chr2", 600))
    missing_fraction: float = 0.10
    n_blocks: int = 8
    block_cpgs: tuple[int, int] = (6, 14)
    block_strength: float = 0.15
    noise_sd: float = 0.07
    long_gap_fraction: float = 0.03
    #: add one all-missing row, one constant row and rows at beta 0 and 1
    special_rows: bool = False
    #: write the rows in a shuffled order (EIGER sorts them itself)
    shuffle_rows: bool = False
    #: also write gzip copies and a single-table --matrix file
    variants: tuple[str, ...] = ()
    #: decimals of the written betas (2 gives <= 101 distinct values, so
    #: ``eiger2 convert --codes`` applies)
    decimals: int = 4
    #: genome-wide sample axes, (fraction of CpGs, strength) each: the CpGs
    #: shift by strength x a per-sample score. A small fraction gives an axis
    #: the axis annotations keep; a large one, a diffuse nuisance component.
    axes: tuple[tuple[float, float], ...] = ()
    #: fraction of rows given a high missing rate (50 to 95 %), drawn from a
    #: separate generator so that datasets without it are unchanged (P1 M1)
    high_missing_rows: float = 0.0


#: Three pseudo-chromosomes; chr3 (7 rows) is shorter than 2 * pad = 8.
GEOM3 = (("chr1", 3_200), ("chr2", 3_100), ("chr3", 7))

DATASETS: dict[str, Dataset] = {
    "base": Dataset(seed=2301, variants=("gz", "matrix")),
    "full": Dataset(seed=2302, missing_fraction=0.0),
    "n5": Dataset(seed=2305, n_samples=5),
    "n8": Dataset(seed=2308, n_samples=8),
    "n9": Dataset(seed=2309, n_samples=9),
    "n9_full": Dataset(seed=2319, n_samples=9, missing_fraction=0.0),
    "n128": Dataset(seed=2328, n_samples=128),
    "n129": Dataset(seed=2329, n_samples=129),
    "special": Dataset(seed=2340, special_rows=True),
    # Three pseudo-chromosomes. With permutation_chunk_rows forced to 1,000
    # the chunk cuts (1000, 2000, ...) fall inside chromosomes, never on the
    # boundaries (3200, 6300); chr3 has 7 rows, fewer than 2 * pad = 8.
    "geom3": Dataset(seed=2350, chromosomes=(("chr1", 3_200), ("chr2", 3_100),
                                             ("chr3", 7))),
    "geom3_unsorted": Dataset(seed=2350, chromosomes=(("chr1", 3_200),
                                                      ("chr2", 3_100),
                                                      ("chr3", 7)),
                              shuffle_rows=True),
    # 2-decimal betas: exact uint8 codes.
    "base2dp": Dataset(seed=2370, decimals=2),
    # Sample axes, so the axis step computes loadings (low-memory P2): one
    # kept axis (K = 1); a kept axis plus a diffuse nuisance (K = 2); and one
    # kept axis on 12 samples (small-p gemv).
    "axis1": Dataset(seed=2380, n_samples=40, missing_fraction=0.02,
                     chromosomes=GEOM3, axes=((0.05, 0.15),)),
    "axis2": Dataset(seed=2381, n_samples=40, missing_fraction=0.02,
                     chromosomes=GEOM3, axes=((0.05, 0.15), (0.5, 0.12))),
    "axis1_n12": Dataset(seed=2382, n_samples=12, missing_fraction=0.02,
                         chromosomes=GEOM3, axes=((0.05, 0.2),)),
    # Weak independent noise with no planted blocks: no candidate regions in
    # either mode.
    "noise": Dataset(seed=2360, n_blocks=0, noise_sd=0.01,
                     missing_fraction=0.02),
    # P1 M1 (compiled kernels): the PERF section 7 cases not yet covered.
    # n = 6 and 7 complete the n < 8 branch of numpy's pairwise sum; n = 517
    # is ICGC-sized (a split sum); rows with 50 to 95 % missing; and short
    # contigs on which no null lag is feasible.
    "n6": Dataset(seed=2306, n_samples=6),
    "n7": Dataset(seed=2307, n_samples=7),
    "n517": Dataset(seed=2317, n_samples=517),
    "hi_missing": Dataset(seed=2390, high_missing_rows=0.2),
    "contigs": Dataset(seed=2391, chromosomes=(
        ("chr1", 3_300), ("chr2", 600), ("chrM", 2), ("chrUn_a", 3),
        ("chrUn_b", 40), ("chrUn_c", 250))),
}


def simulate(spec: Dataset) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Betas in [0, 1] with NaN gaps, and chr/start/end locations."""

    rng = np.random.default_rng(spec.seed)
    names: list[str] = []
    starts: list[np.ndarray] = []
    for name, n in spec.chromosomes:
        steps = rng.integers(8, 140, size=n)
        long = rng.random(n) < spec.long_gap_fraction
        steps[long] = rng.integers(400, 2_000, size=int(long.sum()))
        starts.append(10_000 + np.cumsum(steps))
        names.extend([name] * n)
    start = np.concatenate(starts).astype(np.int64)
    n_cpg = start.size

    level = rng.beta(2.0, 2.0, size=n_cpg)
    betas = level[:, None] + rng.normal(0.0, spec.noise_sd,
                                        size=(n_cpg, spec.n_samples))
    offsets = np.cumsum([0] + [n for _, n in spec.chromosomes])
    long_chromosomes = [i for i, (_, n) in enumerate(spec.chromosomes)
                        if n > 4 * spec.block_cpgs[1]]
    for _ in range(spec.n_blocks):
        chrom = int(rng.choice(long_chromosomes))
        length = int(rng.integers(spec.block_cpgs[0], spec.block_cpgs[1] + 1))
        lo = int(offsets[chrom]) + int(
            rng.integers(0, spec.chromosomes[chrom][1] - length)
        )
        latent = rng.normal(0.0, 1.0, size=spec.n_samples)
        betas[lo:lo + length] += spec.block_strength * latent[None, :]
    for fraction, strength in spec.axes:
        score = rng.normal(0.0, 1.0, size=spec.n_samples)
        rows = rng.random(n_cpg) < fraction
        betas[rows] += strength * score[None, :]
    betas = np.clip(betas, 0.0, 1.0)
    if spec.missing_fraction:
        betas[rng.random(betas.shape) < spec.missing_fraction] = np.nan
    if spec.high_missing_rows:
        extra = np.random.default_rng([spec.seed, 1])
        rows = np.flatnonzero(extra.random(n_cpg) < spec.high_missing_rows)
        rates = extra.uniform(0.5, 0.95, size=rows.size)
        gaps = extra.random((rows.size, spec.n_samples)) < rates[:, None]
        block = betas[rows]
        block[gaps] = np.nan
        betas[rows] = block
    betas = np.round(betas, spec.decimals)

    if spec.special_rows:
        # Rows inside chr1, away from the planted-block positions' edges.
        betas[100, :] = np.nan            # all missing
        betas[200, :] = 0.5               # constant: zero variance
        betas[300, :] = 0.0               # beta exactly 0
        betas[301, :] = 1.0               # beta exactly 1
        betas[302, ::2] = 0.0             # a 0/1 row
        betas[302, 1::2] = 1.0
        betas[400, 3:] = np.nan           # fewer than 5 observed values

    samples = [f"S{i:03d}" for i in range(1, spec.n_samples + 1)]
    frame = pd.DataFrame(betas, columns=samples)
    locations = pd.DataFrame({"chr": names, "start": start, "end": start + 1})
    if spec.shuffle_rows:
        order = rng.permutation(n_cpg)
        frame = frame.iloc[order].reset_index(drop=True)
        locations = locations.iloc[order].reset_index(drop=True)
    return frame, locations


def write_dataset(name: str, spec: Dataset, out: Path) -> Path:
    directory = out / name
    directory.mkdir(parents=True, exist_ok=True)
    betas, locations = simulate(spec)
    options = {"sep": "\t", "index": False, "na_rep": "NA"}
    float_format = f"%.{spec.decimals}f"
    betas.to_csv(directory / "betas.tsv", float_format=float_format, **options)
    locations.to_csv(directory / "cpgs.tsv", **options)
    if "gz" in spec.variants:
        for stem in ("betas.tsv", "cpgs.tsv"):
            with open(directory / stem, "rb") as src, \
                    gzip.GzipFile(directory / f"{stem}.gz", "wb", mtime=0) as dst:
                shutil.copyfileobj(src, dst)
    if "matrix" in spec.variants:
        pd.concat([locations, betas], axis=1).to_csv(
            directory / "matrix.tsv", float_format=float_format, **options
        )
    return directory


def write_datasets(out: Path, names: list[str] | None = None) -> dict[str, Path]:
    out.mkdir(parents=True, exist_ok=True)
    return {name: write_dataset(name, DATASETS[name], out)
            for name in (names or list(DATASETS))}


# --------------------------------------------------------------------------
# cases
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Case:
    """One differential case.

    ``args`` are passed to ``eiger2 call`` on both sides; ``candidate_args``,
    when given, replace them for the checkout (for an option the reference
    does not have, such as ``--mode adj`` against v2.2.0's ``--legacy``).
    ``inputs`` selects the input files: ``tsv``, ``gz`` or ``matrix``.
    ``requires`` lists options the candidate's ``eiger2 call --help`` must
    show for the case to run (otherwise it is reported as skipped).
    ``chunk_rows`` forces ``RegionFdrConfig.permutation_chunk_rows`` on both
    sides (there is no CLI option for it). ``finite_block_rows`` forces the
    block size of the per-row finite counts (``FINITE_BLOCK_ROWS``; a no-op
    on v2.2.0, which counts in one go). ``scan_block_rows``,
    ``axis_block_rows`` and ``centre_block_rows`` force the low-memory block
    sizes of the streamed adj scan, the blocked axis loadings and in-place
    centring (no-ops on v2.2.0). ``expect_status`` is checked
    against the reference manifest so a case cannot silently stop exercising
    what it is named after.

    ``convert`` (``.npy`` cases): the candidate's ``eiger2 convert`` runs on
    the case's ``inputs`` with these extra options, and the candidate then
    reads its output (``--betas X.npy`` or ``X.codes.npy --lut X.lut.npy``,
    ``--samples X.samples.tsv``, and ``X.locations.tsv`` or, with
    ``npy_locations="source"``, the original coordinate file). The reference
    reads the text inputs, and the runs are compared with
    ``compare_runs --converted-inputs``.
    """

    name: str
    dataset: str
    args: tuple[str, ...] = ()
    candidate_args: tuple[str, ...] | None = None
    inputs: str = "tsv"
    requires: tuple[str, ...] = ()
    chunk_rows: int | None = None
    expect_status: str | None = None
    finite_block_rows: int | None = None
    scan_block_rows: int | None = None
    axis_block_rows: int | None = None
    centre_block_rows: int | None = None
    convert: tuple[str, ...] | None = None
    npy_locations: str = "converted"
    group: str = ""
    tags: tuple[str, ...] = field(default_factory=tuple)

    def cand_args(self) -> tuple[str, ...]:
        return self.args if self.candidate_args is None else self.candidate_args

    def forced_blocks(self) -> dict[str, int]:
        """Driver options for the internal block sizes this case forces."""

        sizes = {"finite-block-rows": self.finite_block_rows,
                 "scan-block-rows": self.scan_block_rows,
                 "axis-block-rows": self.axis_block_rows,
                 "centre-block-rows": self.centre_block_rows}
        return {k: v for k, v in sizes.items() if v is not None}


B = ("--fdr-replicates", "3")
NPY = ("--samples",)
#: Low-memory block sizes forced small (memory cases).
SMALL = {"scan_block_rows": 50, "axis_block_rows": 1_000, "centre_block_rows": 37}
ADJ = ("--legacy",)
NULLS = ("--save-null-scores",)


def _both(name, dataset, args=(), **kw) -> list[Case]:
    """The same case in mode win (default) and mode adj (--legacy)."""

    return [
        Case(f"win_{name}", dataset, B + tuple(args), **kw),
        Case(f"adj_{name}", dataset, B + ADJ + tuple(args), **kw),
    ]


CASES: list[Case] = [
    # -- modes
    Case("win_default", "base", B + NULLS, group="modes", expect_status="ok"),
    Case("adj_legacy", "base", B + ADJ + NULLS, group="modes",
         expect_status="ok"),
    Case("adj_mode_adj", "base", B + ADJ + NULLS,
         candidate_args=B + ("--mode", "adj") + NULLS, requires=("--mode",),
         group="modes", expect_status="ok"),
    Case("adj_legacy_and_mode_adj", "base", B + ADJ,
         candidate_args=B + ("--legacy", "--mode", "adj"), requires=("--mode",),
         group="modes", expect_status="ok"),
    Case("win_mode_win", "base", B + NULLS,
         candidate_args=B + ("--mode", "win") + NULLS, requires=("--mode",),
         group="modes", expect_status="ok"),
    Case("adj_no_impute", "base", B + ADJ + ("--no-impute",), group="modes"),
    Case("adj_no_impute_mode_adj", "base", B + ADJ + ("--no-impute",),
         candidate_args=B + ("--mode", "adj", "--no-impute"),
         requires=("--mode",), group="modes"),
    Case("adj_no_impute_full", "full", B + ADJ + ("--no-impute",),
         group="modes", expect_status="ok"),
    Case("adj_no_impute_full_mode_adj", "full", B + ADJ + ("--no-impute",),
         candidate_args=B + ("--mode", "adj", "--no-impute"),
         requires=("--mode",), group="modes", expect_status="ok"),
    Case("adj_cov_threshold_002_mode_adj", "base",
         B + ADJ + ("--cov-threshold", "0.02"),
         candidate_args=B + ("--mode", "adj", "--cov-threshold", "0.02"),
         requires=("--mode",), group="modes"),
    Case("adj_cov_threshold_002", "base", B + ADJ + ("--cov-threshold", "0.02"),
         group="modes"),
    # -- statistics
    Case("win_window1", "base", B + ("--window", "1"), group="statistics"),
    Case("win_window3_mode_win", "base", B + ("--window", "3"),
         candidate_args=B + ("--mode", "win", "--window", "3"),
         requires=("--mode",), group="statistics"),
    Case("win_covariance", "base", B + ("--statistic", "covariance"),
         group="statistics"),
    # -- data: sample counts at pairwise-summation branch points, missingness
    *[c for n in (5, 8, 9, 128, 129) for c in _both(f"n{n}", f"n{n}", group="data")],
    *_both("n9_full", "n9_full", group="data"),
    *_both("full", "full", group="data", expect_status="ok"),
    *_both("special_rows", "special", group="data"),
    # -- geometry: chunk cuts off chromosome boundaries, short chromosome,
    #    unsorted input
    *_both("geom3_chunk1000", "geom3", chunk_rows=1_000, group="geometry"),
    *_both("geom3_unsorted_chunk1000", "geom3_unsorted", chunk_rows=1_000,
           group="geometry"),
    *_both("geom3_mask_fixed_chunk1000", "geom3",
           ("--mask-mode", "mask-fixed"), chunk_rows=1_000, group="geometry"),
    # -- FDR
    *[Case(f"{mode}_B1", "base",
           ("--fdr-replicates", "1") + (ADJ if mode == "adj" else ()),
           group="fdr", expect_status="ok") for mode in ("win", "adj")],
    *_both("mask_fixed_missing", "base", ("--mask-mode", "mask-fixed"),
           group="fdr"),
    *_both("mask_fixed_full", "full", ("--mask-mode", "mask-fixed"),
           group="fdr"),
    *_both("no_candidates", "noise", group="fdr", expect_status="no_candidates"),
    *_both("discovery_only", "base", ("--discovery-only",), group="fdr",
           expect_status="discovery_only"),
    # -- axis
    *_both("axis_off", "base", ("--axis-annotations", "off"), group="axis"),
    # -- input
    *_both("gz", "base", inputs="gz", group="input"),
    Case("win_matrix", "base", B, inputs="matrix", group="input"),
    # metadata only (V3-37): accepted by the candidate alone, identical results
    Case("win_coordinate_system_1based", "base", B,
         candidate_args=B + ("--coordinate-system", "1-based"),
         requires=("--coordinate-system",), group="input"),
    Case("adj_coordinate_system_0based", "base", B + ADJ,
         candidate_args=B + ("--mode", "adj", "--coordinate-system", "0-based"),
         requires=("--mode", "--coordinate-system"), group="input"),
    *_both("float32", "base", ("--storage-dtype", "float32"), group="input"),
    # .npy from eiger2 convert (V3-09); the reference reads the text inputs
    *_both("npy", "base", convert=(), requires=NPY, group="input"),
    Case("win_npy_source_locations", "base", B, convert=(),
         npy_locations="source", requires=NPY, group="input"),
    Case("win_npy_from_gz", "base", B, inputs="gz", convert=(), requires=NPY,
         group="input"),
    Case("win_npy_from_matrix", "base", B, inputs="matrix", convert=(),
         requires=NPY, group="input"),
    *_both("npy_float32", "base", ("--storage-dtype", "float32"),
           convert=("--storage-dtype", "float32"), requires=NPY, group="input"),
    Case("win_npy_float64_stored_float32", "base",
         B + ("--storage-dtype", "float32"), convert=(), requires=NPY,
         group="input"),
    *_both("npy_codes", "base2dp", convert=("--codes",), requires=NPY,
           group="input"),
    Case("win_npy_codes_float32", "base2dp", B + ("--storage-dtype", "float32"),
         convert=("--codes", "--storage-dtype", "float32"), requires=NPY,
         group="input"),
    *_both("npy_special_rows", "special", convert=(), requires=NPY,
           group="input"),
    *_both("npy_geom3_unsorted_chunk1000", "geom3_unsorted", convert=(),
           chunk_rows=1_000, requires=NPY, group="input"),
    *_both("npy_mask_fixed_full", "full", ("--mask-mode", "mask-fixed"),
           convert=(), requires=NPY, group="input"),
    # -- memory (P1 lazy permutation, P2 blocked axis loadings, P6 in-place
    #    centring and the streamed adj scan) with every block size forced
    #    small: adj chunks of 50 rows, centring blocks of 37 rows, and axis
    #    blocks of 1,000 rows (7 blocks, the last overlapping, after a
    #    self-test on 4,000 rows; with one direction Accelerate's gemv
    #    switches kernel in between, so the self-test fails and the run
    #    falls back to one call -- both paths are compared with v2.2.0)
    *_both("lowmem_geom3", "geom3", chunk_rows=1_000, **SMALL, group="memory"),
    *_both("lowmem_axis1", "axis1", chunk_rows=1_000, **SMALL, group="memory"),
    *_both("lowmem_axis2", "axis2", **SMALL, group="memory"),
    *_both("lowmem_axis1_n12", "axis1_n12", **SMALL, group="memory"),
    *_both("lowmem_axis2_experimental", "axis2",
           ("--axis-annotations", "experimental-inference"), **SMALL,
           group="memory"),
    *_both("axis1", "axis1", group="axis"),
    *_both("axis2", "axis2", group="axis"),
    *_both("lowmem_geom3_unsorted", "geom3_unsorted", chunk_rows=1_000,
           **SMALL, group="memory"),
    *_both("lowmem_mask_fixed_missing", "geom3", ("--mask-mode", "mask-fixed"),
           chunk_rows=1_000, **SMALL, group="memory"),
    *_both("lowmem_mask_fixed_full_chunk7", "full", ("--mask-mode", "mask-fixed"),
           chunk_rows=7, **SMALL, group="memory"),
    *_both("lowmem_values_chunk1", "base", chunk_rows=1, **SMALL,
           group="memory"),
    *_both("lowmem_float32", "geom3", ("--storage-dtype", "float32"),
           chunk_rows=1_000, **SMALL, group="memory"),
    *_both("lowmem_special_rows", "special", **SMALL, group="memory"),
    *_both("lowmem_n5", "n5", **SMALL, group="memory"),
    *_both("lowmem_n129", "n129", **SMALL, group="memory"),
    *_both("lowmem_axis_experimental", "geom3",
           ("--axis-annotations", "experimental-inference"), chunk_rows=1_000,
           **SMALL, group="memory"),
    Case("adj_lowmem_no_impute_full", "full", B + ADJ + ("--no-impute",),
         **SMALL, group="memory", expect_status="ok"),
    Case("win_lowmem_window1", "geom3", B + ("--window", "1"), chunk_rows=1_000,
         **SMALL, group="memory"),
    Case("win_lowmem_npy", "geom3", B, convert=(), requires=NPY, chunk_rows=1_000,
         **SMALL, group="memory"),
    # -- P1 M1, compiled kernels: the PERF section 7 list not covered above
    *_both("n6", "n6", group="kernels"),
    *_both("n7", "n7", group="kernels"),
    *_both("n517", "n517", group="kernels"),
    *_both("n517_float32", "n517", ("--storage-dtype", "float32"),
           group="kernels"),
    *_both("hi_missing", "hi_missing", group="kernels"),
    # min_sample_fraction 0.5 leaves chr1 2,690 rows, under the 3,002 the
    # default 1,000-row null lag needs; mode win uses a 500-row lag so that
    # the case reaches the comparison (it failed on both sides otherwise).
    Case("win_hi_missing_min_sample_fraction", "hi_missing",
         B + ("--min-sample-fraction", "0.5", "--null-min-lag", "500"),
         group="kernels", expect_status="ok"),
    Case("adj_hi_missing_min_sample_fraction", "hi_missing",
         B + ADJ + ("--min-sample-fraction", "0.5"), group="kernels",
         expect_status="ok"),
    *_both("hi_missing_lowmem", "hi_missing", chunk_rows=1_000, **SMALL,
           group="kernels"),
    *_both("contigs", "contigs", group="kernels"),
    *_both("contigs_lowmem", "contigs", chunk_rows=1_000, **SMALL,
           group="kernels"),
    Case("win_window2", "base", B + ("--window", "2"), group="kernels"),
    Case("win_window6", "base", B + ("--window", "6", "--null-min-lag", "500"),
         group="kernels"),
    Case("win_covariance_window6", "base",
         B + ("--statistic", "covariance", "--window", "6",
              "--null-min-lag", "500"), group="kernels"),
    *_both("scan_whole", "base", ("--scan-mode", "whole"), group="kernels"),
    *_both("scan_whole_geom3_mask_fixed", "geom3",
           ("--scan-mode", "whole", "--mask-mode", "mask-fixed"),
           chunk_rows=1_000, group="kernels"),
    Case("win_scan_whole_window1", "base",
         B + ("--scan-mode", "whole", "--window", "1"), group="kernels"),
    *_both("special_rows_discovery_only", "special", ("--discovery-only",),
           group="kernels", expect_status="discovery_only"),
    # per-row finite counts in blocks of 7 rows (V3-09)
    *_both("finite_blocks7_geom3", "geom3", finite_block_rows=7,
           chunk_rows=1_000, group="input"),
    *_both("finite_blocks7_mask_fixed_full", "full",
           ("--mask-mode", "mask-fixed"), finite_block_rows=7, group="input"),
    *_both("finite_blocks7_min_sample_fraction", "special",
           ("--min-sample-fraction", "0.5"), finite_block_rows=7,
           group="input"),
]


def convert_key(case: Case) -> str:
    """Directory name of a ``.npy`` case's conversion (shared between cases)."""

    options = "".join(a.strip("-").replace("-", "") for a in case.convert or ())
    return f"{case.inputs}_{options or 'plain'}"


def converted_dir(case: Case, data_dir: Path) -> Path:
    return data_dir / case.dataset / "converted" / convert_key(case)


def candidate_input_args(case: Case, data_dir: Path) -> list[str]:
    """The candidate's inputs: the text inputs, or a case's converted files."""

    if case.convert is None:
        return input_args(case, data_dir)
    directory = converted_dir(case, data_dir)
    if "--codes" in case.convert:
        betas = ["--betas", str(directory / "betas.codes.npy"),
                 "--lut", str(directory / "betas.lut.npy")]
    else:
        betas = ["--betas", str(directory / "betas.npy")]
    if case.npy_locations == "source":
        locations = input_args(case, data_dir)[-1]
    else:
        locations = str(directory / "betas.locations.tsv")
    return [*betas, "--samples", str(directory / "betas.samples.tsv"),
            "--locations", locations]


def input_args(case: Case, data_dir: Path) -> list[str]:
    directory = data_dir / case.dataset
    if case.inputs == "tsv":
        return ["--betas", str(directory / "betas.tsv"),
                "--locations", str(directory / "cpgs.tsv")]
    if case.inputs == "gz":
        return ["--betas", str(directory / "betas.tsv.gz"),
                "--locations", str(directory / "cpgs.tsv.gz")]
    if case.inputs == "matrix":
        return ["--matrix", str(directory / "matrix.tsv")]
    raise ValueError(f"unknown input kind {case.inputs!r}")


def check_case_list() -> None:
    names = [c.name for c in CASES]
    duplicates = {n for n in names if names.count(n) > 1}
    if duplicates:
        raise ValueError(f"duplicate case names: {sorted(duplicates)}")
    for case in CASES:
        if case.dataset not in DATASETS:
            raise ValueError(f"{case.name}: unknown dataset {case.dataset}")
        if case.inputs != "tsv" and case.inputs not in DATASETS[case.dataset].variants:
            raise ValueError(f"{case.name}: dataset {case.dataset} has no "
                             f"{case.inputs} variant")
        if case.npy_locations == "source" and case.inputs == "matrix":
            raise ValueError(f"{case.name}: --matrix has no separate locations")


check_case_list()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", type=Path, help="write the datasets here")
    parser.add_argument("--list", action="store_true", help="print the cases")
    args = parser.parse_args(argv)
    if args.out:
        written = write_datasets(args.out)
        print(f"wrote {len(written)} datasets to {args.out}")
    if args.list or not args.out:
        for case in CASES:
            extra = (f" | candidate: {' '.join(case.candidate_args)}"
                     if case.candidate_args is not None else "")
            print(f"{case.group:10s} {case.name:32s} {case.dataset:15s} "
                  f"{' '.join(case.args)}{extra}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
