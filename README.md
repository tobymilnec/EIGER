# EIGER

EIGER finds regions of **coordinated DNA methylation** without predefined
sample groups. A region is a run of neighbouring CpGs whose methylation rises
and falls together across samples. Every candidate region gets a
**coordination q-value**, an estimate of the false discovery rate from complete
permutation rescans of the data. It also gets optional, descriptive
annotations of how the region follows genome-wide sample axes.

EIGER reports coordination, not its cause. A coordinated region may reflect a
sample subgroup, cell composition, genotype, batch or a local regulatory
event. The axis annotations help separate regions that follow a genome-wide
sample axis from local ones. They do not establish biological origin.

## Install

EIGER needs Python 3.11 or later. It depends on numpy, pandas and scipy.

```sh
pip install eiger-2.3.2-py3-none-any.whl          # a built wheel
pip install .                                        # or from a source checkout
pip install "./eiger-2.3.2-py3-none-any.whl[legacy]" # adds --mode adj
```

The `legacy` extra adds numba and scikit-learn. Only `--mode adj` (alias
`--legacy`) needs them.

## Quick start

`examples/make_example_data.py` writes a small, deterministic synthetic
dataset: 10,000 CpGs × 60 samples, with twelve planted regions.

```sh
python examples/make_example_data.py --out example_data
eiger2 call --betas example_data/betas.tsv --locations example_data/cpgs.tsv \
    --out results
```

This takes a few seconds and writes to `results/`:

| file | contents |
|---|---|
| `regions.csv` | every candidate region: coordinates, CpG count, `region_score`, `coordination_qvalue`, `coordination_selected` and the axis columns |
| `discoveries.csv` | the selected regions only |
| `permutations.csv` | one row per permutation scan |
| `run_manifest.json` | version, input checksums and sample names, resolved settings, seeds and per-scan counts; how the run executed (`execution`, `memory`, `reproducibility`) |

Input can be two files (a sample matrix plus coordinates in the same row
order) or one table with coordinate columns followed by sample columns:

```sh
eiger2 call --matrix example_data/matrix.tsv --out results_matrix
```

Values are methylation proportions in [0, 1]. Missing values are allowed.

To compare groups in the called regions, `eiger2 annotate` adds each region's
difference in mean methylation, a test and a q-value; with a discovery and a
validation split it tests replication on held-out samples (see the user
guide on what is and is not valid on the calling samples):

```sh
eiger2 annotate --regions results/regions.csv \
    --betas example_data/betas.tsv --locations example_data/cpgs.tsv \
    --labels example_data/labels.tsv --contrast high,low --out annotation
```

For a large matrix, parse it once with `eiger2 convert` and call the `.npy`.
The results are identical to calling the text files:

```sh
eiger2 convert --betas example_data/betas.tsv \
    --locations example_data/cpgs.tsv --out example_data/betas.npy
eiger2 call --betas example_data/betas.npy \
    --samples example_data/betas.samples.tsv \
    --locations example_data/betas.locations.tsv --out results_npy
```

## The three evidence columns

| column | meaning | status |
|---|---|---|
| `coordination_qvalue` | estimated FDR of calling this region coordinated. `coordination_selected` is `coordination_qvalue <= --target-fdr` (default 0.05). | primary result |
| `axis_effect` | beta-scale change in the region's mean methylation between the 10th and 90th percentiles of a genome-wide sample axis estimated from the data, with a standard error and an interval | descriptive, on by default |
| `axis_qvalue` (with `axis_pvalue`, `axis_supported`) | test that the axis effect exceeds 0.10 | **experimental**: empty unless `--axis-annotations experimental-inference` is given |

Axis columns never change which regions are candidates or selected. A missing
axis value means "not computed" (see `axis_status`), never "no effect".

Axis inference has been checked only in simulations with one retained axis
and no missing values. Typical real data fall outside those settings, so it
stays off by default.

## Modes

`eiger2 call --mode win|adj` chooses the co-variation statistic. Both modes
use the same region rules, score and permutation FDR.

| mode | profile (`caller` column, `region_id` prefix) | statistic | threshold | missing data | extra needed |
|---|---|---|---|---|---|
| `win` (default) | `newer`, `EIGER2_` | Pearson correlation of neighbouring CpGs averaged over a window of 4 CpGs (`--statistic covariance`, `--window`) | 0.995 quantile of a distant-lag null, recomputed in every scan (`--null-quantile`, `--null-replicates`, `--null-min-lag`) | pairwise-complete: an edge needs at least 5 samples observed at both CpGs, otherwise it breaks a region | none |
| `adj` (alias `--legacy`) | `legacy`, `EIGER1_` | covariance of adjacent CpGs, with the original 2023 code | fixed, `--cov-threshold` (default 0.01) | each CpG's missing values filled with its mean (0.5 for a CpG with no observations); `--no-impute` for complete-case covariance | `[legacy]` (numba, scikit-learn) |

The names are approximate: `--mode win --window 1` is adjacent-pair
correlation, and `--mode win --statistic covariance` is windowed covariance.
The real distinction is a fixed covariance threshold on imputed values (`adj`)
versus a pairwise-complete statistic with a threshold from a distant-lag null
(`win`).

`eiger2 call --mode adj` runs the originally published covariance statistic,
with row-mean imputation and a fixed threshold of 0.01 (`--cov-threshold`),
inside the same permutation FDR. `--legacy` is a supported alias of
`--mode adj` and keeps working, without a warning; `--mode adj` is preferred
in new scripts. Both spellings give byte-identical outputs. Its regions differ
from those of pre-2.2 `--legacy` output. See the
[migration notes](docs/USER_GUIDE.md#migrating-from-earlier-versions).

## Runtime

Each run scans the data once, then rescans `--fdr-replicates` (default 99)
permuted copies. Runtime scales roughly with CpGs × samples × 100. The example
takes about 5 seconds. For scale, 400,000 CpGs × 100 samples took about
3.5 seconds per permutation scan in an API benchmark. Peak memory was about
1.4 GB with axis annotations off and 1.6 GB with descriptive annotations
(float64, chromosome mode). A whole-genome cohort of several million CpGs and
hundreds of samples takes hours. Since 2.3.0 a run no longer holds a second
copy of the matrix: permutations are made one chromosome at a time and the
axis annotations work in row blocks (results identical to v2.2.0 except the
descriptive axis columns, which stay within a bound, see Reproducibility). On a
synthetic chr1-sized input (2.3 million CpGs × 100 samples, `.npy`), peak
physical memory fell from 7.2 to 2.1 GB (mode adj) and from 5.4 to 2.2 GB
(mode win). `--storage-dtype float32` halves the analysed matrix. Progress, with an estimated time remaining, is printed to
stderr.

2.3.1 adds compiled kernels (install numba, e.g. the `fast` extra),
`--threads` and `--workers`, with the same results. On a 16-core Apple M3 Max
with `--threads 4 --workers 4`, 200,000 CpGs × 100 samples take 15.9 s in
mode win (196.8 s with 2.3.0) and 15.2 s in mode adj (30.6 s), and the
100-sample CPGEA genome (26.8 million CpGs) takes about 31 minutes in either
mode. The user guide has the full table, the memory figures and a Slurm
example.

## Reproducibility

EIGER 2.3.2 gives the same results as 2.2.0, 2.3.0 and 2.3.1: its primary
outputs match v2.2.0 run in the same environment (numpy feature release,
numba, pandas, BLAS library and BLAS thread setting) on the same platform, as
`tools/compare_runs.py` defines identity, with any `--fast-paths` setting and
any `--threads` and `--workers` count (by design: no floating-point sum is
split between threads or workers; tested at 1, 2, 4 and 16 threads and 1, 2,
3, 4 and 8 workers). On macOS arm64 and Linux x86-64 alike, every byte of
`regions.csv` and `discoveries.csv` outside the `axis_*` columns, and
`permutations.csv` in full, is identical to v2.2.0. The descriptive `axis_*`
columns are within 1e-12 × max|loading| of v2.2.0's, except a rare whole
kept/deflated verdict flip near the cutoff, possible when there is a single
candidate axis (k = 1); every tested real cohort run (k ≥ 6) was unchanged.
(The axis loadings are computed in row blocks, which a BLAS library can give
other last bits than one whole call; they reach the CSV files only through
each axis's kept/deflated verdict, so the axis columns are either unchanged
or change by a whole verdict.) The manifest's
`memory.paths.axis_loadings` records how a run's loadings were computed.
`--legacy`, the original
EIGER caller, is supported permanently and locked to v2.2.0's output (see
the user guide). numpy does not guarantee its random
streams across feature releases, so every run records
`reproducibility.rng_stream_matches_reference`. The environment of the
published benchmarks is `constraints/benchmark-2026.txt` (Python 3.11, numpy
2.4.6, numba 0.67.0, pandas 3.0.6, scipy 1.17.1):

```sh
pip install -c constraints/benchmark-2026.txt ".[legacy]"
```

## Documentation

[docs/USER_GUIDE.md](docs/USER_GUIDE.md) covers input formats, every option,
all output columns and manifest fields, the method, its assumptions,
`eiger2 annotate`, the Python API and migration from earlier versions.
[CHANGELOG.md](CHANGELOG.md) lists the changes in each release.

## Citation and license

If you use EIGER, please cite the software (see [CITATION.cff](CITATION.cff)).
Results from `--legacy` (mode `adj`) reproduce the caller used in
Milne-Clark T. et al., *Epigenetic Drivers of Localised Prostate Cancers
Reveal Neuronal and Microenvironmental Reprogramming and Inform Liquid Biopsy
Biomarkers* (preprint, [SSRN 6121766](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=6121766)),
which used EIGER v2.2.0 ([doi:10.5281/zenodo.24943135](https://doi.org/10.5281/zenodo.24943135)).
MIT licensed: see [LICENSE](LICENSE).
