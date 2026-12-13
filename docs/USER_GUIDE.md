# EIGER user guide

This guide covers EIGER 2.3.2: installation, inputs, `eiger2 call` and its
options, the output files, how to read the results, runtime and memory,
running on a cluster, `eiger2 annotate`, `eiger2 convert`, the Python API,
reproducing the original EIGER caller and migration from earlier versions.
The [README](../README.md) is the short version.

## Installation

```sh
pip install eiger-2.3.2-py3-none-any.whl                # default: numpy, pandas, scipy
pip install "./eiger-2.3.2-py3-none-any.whl[legacy]"    # also numba, scikit-learn
pip install "./eiger-2.3.2-py3-none-any.whl[fast]"      # numba only: the compiled kernels
pip install ".[legacy,dev]"                                # from a checkout, with tests
```

Python 3.11 or later. The default install is enough for everything except
`--mode adj` (alias `--legacy`). Without the extra, `--mode adj` exits with an
install hint. With numba installed (`[fast]` or `[legacy]`), runs use the
compiled kernels, which give the same bytes as the numpy code and are faster
([Runtime and memory](#runtime-and-memory)).
`eiger2 selftest --require` checks all three compiled kernels, including the
`--mode adj` kernel, whose reference is the original code and needs
scikit-learn: it passes only with the `[legacy]` extra installed, and exits 1
by design on a `[fast]`-only install (where `eiger2 selftest` without
`--require` reports the `win` kernels and marks the `adj` check as failed for
lack of its reference).
`environment.yml` describes an equivalent conda environment.

**Reproducibility guarantee.** For the same inputs and options, EIGER 2.3.2
(like 2.3.0 and 2.3.1) writes primary outputs that are byte-identical to
v2.2.0 run in the *same environment*: the same numpy feature release (x.y),
numba version, pandas version, BLAS library and BLAS thread setting, on the
same platform, with one exception for the descriptive `axis_*` columns
(below). This holds for every `--fast-paths` setting, with or without the
permutation pipeline, and for any `--threads` and `--workers` count by
design: these options change how a run executes, never what it computes
(each thread or worker repeats the serial arithmetic on its own share of the
work, and no floating-point sum is split between them). It is tested at 1,
2, 4 and 16 threads and at 1, 2, 3, 4 and 8 workers. The guarantee is per
platform. Two platforms (for example macOS arm64 with Accelerate and Linux
x86-64 with OpenBLAS) can differ in the last bits of BLAS results; in the
CPGEA genome this changed only the descriptive `axis_effect` columns, by at
most 3.1e-14, and no region, score, q-value or permutation row.

*The exception: the axis annotations.* On macOS arm64 and on Linux x86-64
alike:
- **Exact:** every byte of `regions.csv` and `discoveries.csv` outside the
  `axis_*` columns, and `permutations.csv` in full, is identical to v2.2.0.
- **Within a bound:** the `axis_*` columns are within 1e-12 × max|loading| of
  v2.2.0's, except a rare whole kept/deflated verdict flip near the cutoff,
  possible when there is a single candidate axis (k = 1). Every tested real
  cohort run (k ≥ 6; CPGEA chr21 at 100 and 374 samples, the 100-sample
  genome) was unchanged.

This applies to `--legacy` and `--mode adj` as to mode `win`. Why: since
2.3.0 the axis step computes its genomic loadings in row blocks rather than
holding a second, filled copy of the matrix (about 21 GB at genome scale),
and a BLAS library can give a block other last bits than one call on the
whole matrix. The largest loading difference measured was 2.8e-16 ×
max|loading| on Linux (OpenBLAS) and 3.55e-16 on macOS (k = 1), against the
tested bound of 1e-12, and no verdict changed in any measured case. The
loadings reach the CSV files only through each candidate axis's
kept/deflated verdict, so in practice the `axis_*` columns are either
unchanged or change by a whole verdict, when a candidate's
`loading_concentration` sits within rounding of the cutoff; they do not
drift in the last bits. The manifest's `axis` block follows the same rule
(its `loading_concentration` is rounded to 4 decimals, so a value on a
rounding edge can move in the 4th decimal).
- A matrix of at most four blocks (65,536 rows or more each) gets one call,
  as in v2.2.0. A larger one is always computed in blocks, after a self-test
  that compares the blocks with one call on a window of informative rows (at
  least half the samples nonzero after centring); it cannot compare them with
  one call on the whole matrix without that copy. Its verdict is `passed`,
  `failed` or `inconclusive` (too few informative rows). Whatever the
  verdict, the run never falls back to the whole filled matrix. On macOS
  arm64 (Accelerate), blocks that pass the self-test have matched one whole
  call in every tested case; with a single candidate axis it fails there.
  On Linux x86-64 (OpenBLAS) some blocks pass it and still differ in the last
  bits.
- How to read a run: `memory.paths.axis_loadings` in `run_manifest.json`.
  `verified_identical_to_one_call: true` means the loadings came from one
  call, as in v2.2.0 (`method` `whole`); `false` means blocked loadings,
  whose identity to v2.2.0 is not verified on that machine. `self_test`
  gives the verdict, `reason` explains a `failed` or `inconclusive` one, and
  `note` states the guarantee above, worded for the verdict.
  `--axis-annotations off` skips the step.

The primary outputs are
`regions.csv`, `discoveries.csv`, `permutations.csv`,
`null_region_scores.npz` and the manifest's result blocks; the exact rule is
`tools/compare_runs.py`, which ignores only run metadata (times, paths,
versions, and the new `mode`, `execution`, `memory` and `reproducibility`
blocks). numpy does not guarantee `Generator` streams across feature releases
(NEP 19), so the guarantee does not extend across them. Each run records
`reproducibility.rng_stream_matches_reference`, a check of frozen digests of
every random stream EIGER draws. The exact environment of the published
benchmarks ships as `constraints/benchmark-2026.txt` (Python 3.11, numpy
2.4.6, numba 0.67.0, pandas 3.0.6, scipy 1.17.1):
`pip install -c constraints/benchmark-2026.txt ".[legacy]"`.
`pyproject.toml` keeps open lower bounds.

## Inputs

Both forms carry one row per CpG and one column per sample. Values are
methylation proportions in [0, 1]. A missing value is an empty field, `NA` or
`NaN`. The separator follows the file extension: `.csv` is comma-separated and
anything else is tab-separated, with `.gz` allowed.

**Two files.** `--betas` holds the sample columns only; its header row gives
the sample names. `--locations` gives the coordinates in the same row order,
with columns `chr`/`chrom`/`chromosome`/`seqnames`, then `start`/`pos`/`position`,
and optionally `end`/`stop`. For a headerless three-column BED, add
`--locations-no-header`.

```sh
eiger2 call --betas betas.tsv --locations cpgs.tsv --out results
```

**One table.** `--matrix` holds the coordinate columns followed by the sample
columns, as exported by methrix or bsseq. Columns named `strand` or
`cpg_index` are recognised as coordinates, not samples.

```sh
eiger2 call --matrix matrix.tsv --out results
```

**Converted `.npy` input.** Parsing a large text matrix takes minutes on every
run. `eiger2 convert` parses it once, with exactly the reader `eiger2 call`
uses, and saves the parsed values:

```sh
eiger2 convert --betas betas.tsv --locations cpgs.tsv --out betas.npy
eiger2 call --betas betas.npy --samples betas.samples.tsv \
    --locations betas.locations.tsv --out results
```

`convert` also accepts `--matrix` and `--locations-no-header`. It writes:

* `betas.npy`: the matrix, as float64;
* `betas.samples.tsv`: a `sample` column naming the matrix columns in order;
* `betas.locations.tsv`: the coordinates as `chr`, `start`, `end`;
* `betas.convert.json`: the source files with their SHA-256, the shape and
  dtype, and the SHA-256 of every file written.

The `.npy` holds the very values the text run analyses, so the results are
identical to a run on the text files. The call reads the `.npy` through a
memory map instead of parsing text. A `.npy` input needs `--samples` (a TSV
with a `sample` column) and `--locations`; the original coordinate file works
as well as `betas.locations.tsv`. The manifest records, under
`inputs.converted_from`, the text files the inputs were converted from, and
whether each converted file read is still the one `convert` wrote
(`verified`).

* `--storage-dtype float32` on `convert` writes float32 values, half the
  size. They match a `--storage-dtype float32` run on the text files, and
  must be called with `--storage-dtype float32`. A float32 `.npy` analysed
  as float64 would match no text run, so `eiger2 call` refuses it.
* `--codes` also writes `betas.codes.npy` (one byte per value) and its
  lookup table `betas.lut.npy`. Call them with `--betas betas.codes.npy
  --lut betas.lut.npy`. Codes are written only when they are exact: at most
  255 distinct values (for example, beta values rounded to 2 decimals), and
  the table must decode to the `.npy` values bit for bit. Otherwise `convert`
  stops and writes nothing. Continuous beta values do not qualify. The codes
  save disk space and reading time; in this version the call decodes them to
  a full matrix in memory.
* `convert` will not overwrite existing files unless you pass `--force`.

**Coordinate system.** EIGER uses `start` exactly as given and sets `end` to
the given end or `start + 1`, so the coordinates of every output region mean
whatever the input coordinates meant. `--coordinate-system 1-based`,
`0-based` or `unspecified` (the default) declares which. It is metadata only:
it changes no result and is recorded as `input.coordinate_system` in
`run_manifest.json`, so that downstream tools need not guess.

Rows may be in any order. EIGER sorts them by chromosome (`chr1`…`chr22`,
`chrX`, `chrY`, `chrM`, then other contigs alphabetically) and by position.
The `cpg_index_*` output columns refer to this sorted order.

**Size requirement.** Mode `win` (the default) sets its threshold from CpG pairs at
least 1,000 rows apart on the same chromosome. At least one chromosome must
therefore have 3,002 or more CpGs; otherwise the run stops with an
explanation. Shorter chromosomes are still scanned, using the threshold from
the longer ones. Real WGBS or panel data meet this easily. A toy test file may
not.

**Bismark coverage files.** `eiger2.io` converts Bismark `.cov`/`.cov.gz`
files into a matrix:

```python
from eiger2.io import build_cpg_reference, convert_cov_files, load_matrix
reference = build_cpg_reference(cov_files)            # union CpG grid
cache = convert_cov_files(cov_files, reference, "cache/")
betas, depth, locations = load_matrix(cache, reference, min_depth=5)
```

## What `eiger2 call` does

These steps describe the default mode, `win`. Mode `adj` changes only steps 1
and 2 (see [Modes](#modes)).

1. **Scan.** For each pair of adjacent CpGs, compute a co-variation statistic
   across samples. The default is Pearson correlation averaged over a window of
   4 CpGs, using samples observed at both CpGs, with at least 5 such samples.
   An edge is eligible when both CpGs lie on the same chromosome and
   `next.start - previous.end` is between 0 and 300 bp.
2. **Candidate threshold.** The same statistic is computed on windows whose
   members lie a distant lag (at least 1,000 CpG rows) apart. Eight random
   lags are drawn per chromosome. The 0.995 quantile of these values becomes
   the scan threshold.
3. **Candidates.** Runs of eligible edges at or above the threshold, spanning
   at least 4 CpGs, are candidate regions. A region's score is
   `S = sum over its edges of (statistic − threshold)`.
4. **Permutation scans.** In each of B = 99 replicates, the sample values are
   permuted independently within every CpG row. The permuted matrix goes
   through steps 1–3 unchanged, including a new threshold.
5. **Coordination q-value.** At each distinct observed score *t*, let
   `R(t)` be the number of observed regions scoring ≥ *t* and `N_b(t)` the number
   in permutation *b*. Then

   ```text
   FDR_plus(t) = min(1, (1 + Σ_b N_b(t)) / (B · max(R(t), 1)))
   coordination_qvalue(S) = min of FDR_plus(t) over observed scores t ≤ S
   ```

   Tied scores share a q-value. The smallest possible q-value is
   `1 / (B · R)`. The added 1 prevents an estimate of zero when no permuted
   region is that strong. All candidates of one run form one decision family.
6. **Axis annotations** (secondary). See [below](#axis-columns).

Seeds make runs exactly reproducible. The observed scan uses `--random-seed`
(default 1); permutation *b* uses `--random-seed` + *b*. `--permutation-seed`
(default 1) drives the row permutations. Scanning one chromosome at a time
(the default, to bound memory) gives the same regions and selections as
scanning the whole matrix, with scores equal to floating-point rounding.

## Outputs

### `regions.csv`

One row per candidate region, in genomic order. `NA` marks a missing value.

| column | meaning |
|---|---|
| `region_id` | `EIGER2_<chr>_<start>_<end>` (`EIGER1_…` for `--mode adj`); depends only on the profile and coordinates |
| `chr`, `start`, `end` | region coordinates: start of the first CpG, end of the last |
| `n_cpg` | CpGs in the region |
| `cpg_index_start`, `cpg_index_end` | first and last row in the sorted input |
| `caller` | `newer` (mode `win`) or `legacy` (mode `adj`) |
| `region_score` | `S`, the summed excess of the statistic over the threshold |
| `statistic_mean` | mean edge statistic inside the region |
| `scan_threshold` | the observed scan's threshold |
| `coordination_qvalue` | the estimated FDR (above); `NA` with `--discovery-only` |
| `coordination_selected` | `coordination_qvalue <= --target-fdr`; `NA` with `--discovery-only` |
| `axis_status` | how far the axis analysis got for this region (table below) |
| `axis_n_axes` | genome-wide sample axes used |
| `axis_n_samples_tested` | samples observing at least half the region's CpGs |
| `axis_index` | which axis `axis_effect` refers to (0-based); 0 also when no axis passes the selection margin (below) |
| `axis_effect` | beta-scale p10→p90 contrast along that axis |
| `axis_effect_se` | its standard error (HC3, delta method) |
| `axis_effect_lower`, `axis_effect_upper` | its interval (95%, Bonferroni-corrected over 2 × `axis_n_axes`) |
| `axis_pvalue`, `axis_qvalue`, `axis_supported` | experimental axis test; `NA` unless requested |

### Other files

* `discoveries.csv`: the rows of `regions.csv` with `coordination_selected`
  true. Not written with `--discovery-only` or `--no-discoveries-table`.
* `permutations.csv`: one row per completed permutation scan: `replicate`,
  `internal_seed`, `scan_threshold`, `n_candidate_edges`, `n_regions` and
  `null_values` (usable distant-lag values behind that scan's threshold).
* `null_region_scores.npz`: every permutation scan's region scores. Written
  only with `--save-null-scores`.
* `run_manifest.json` (schema `eiger.region_fdr_run/1`):
  * `software_version`, `source` (git commit and dirty state when run from a
    checkout, `unknown` when installed) and `command`;
  * `inputs`: every input file with its SHA-256, the matrix size, the sample
    names in column order (`samples`) and `samples_sha256`, the SHA-256 of
    those names written one per line, each followed by a newline (equal to
    `sha256sum` of such a list). For inputs written by `eiger2 convert`,
    `converted_from` names the text files they came from, with their SHA-256,
    and whether each converted file read still matches what `convert` wrote
    (`verified`);
  * `input`: the analysed matrix (CpGs kept and dropped, missing fraction,
    chromosome order) and `coordinate_system` (`--coordinate-system`);
  * `mode`: `win` or `adj`;
  * `resolved_configuration`, `profile`, `settings`: every setting and seed;
  * `status`: `ok`, `no_candidates` or `discovery_only`;
  * `method`: the FDR formula and version (`fdr_plus_cummin/1`);
  * `observed_scan` and `permutations`: thresholds and counts, requested and
    completed scans;
  * `threshold_ratio`: the observed threshold divided by the mean permuted
    threshold, recorded for description only;
  * `results`: candidates, selected, the retained fraction and the smallest
    q-value;
  * `axis`: mode, number of axes, status counts, reference points;
  * `timing` and `peak_rss_mb`;
  * `execution`: how the run executed: `threads` (`--threads`), `workers`
    (`--workers`), `fast_paths` (`--fast-paths`), `temp_dir`, `low_memory`,
    `pipeline`, the counts actually used and how `auto` chose them, with a
    digest of the generator states at every permutation start
    (`resolved`), the CPU time of the process and of its workers
    (`cpu_seconds`, `cpu_seconds_children`), the BLAS library numpy was built with and the BLAS thread
    count where it can be detected (`blas`; with the thread environment
    variables that were set), and the versions of Python, numpy, pandas,
    scipy, numba and scikit-learn;
  * `memory`: best-effort peak memory and the `method` used to measure it.
    On macOS, the process's lifetime maximum physical footprint (anonymous
    and dirty memory; clean file-backed pages excluded). On Linux, `RssAnon`
    and `RssFile` sampled once a second during the call, `VmHWM`, and the
    cgroup v2 `memory.peak` when inside one. Everywhere, `max_rss_mb` and the
    largest child process (`children_max_rss_mb`). `paths` says how the run
    saved memory: `permutation` (`lazy_per_chromosome`, or `genome_buffer`
    for `--scan-mode whole`), `scan` (`win_centred_in_place` or
    `adj_streamed`) and `axis_loadings` (`blocked`, with the self-test
    verdict, or `whole` for a matrix small enough for one call; with
    `verified_identical_to_one_call`, see "Reproducibility guarantee".
    2.3.0 also wrote `whole_after_self_test`; 2.3.1 no longer falls back);
  * `reproducibility`: `rng_stream_matches_reference` is `true` when this
    numpy reproduces frozen digests of every random stream EIGER draws, as
    numpy 2.4.6 does (`constraints/benchmark-2026.txt`). `false` means results
    from this environment may not be byte-comparable with the reference
    runs. `fast_paths` records the mode, and per compiled kernel its
    self-test status, whether it was used and how often it was called;
    `fast_paths.threads` records the threads requested, numba's thread pool
    and threading layer, and how many kernel calls ran threaded.

`execution`, `memory`, `reproducibility` and `mode` describe the run, not its
results: `tools/compare_runs.py`, which defines identical results, ignores
them.

A run with no candidates is a valid result: it writes a header-only
`regions.csv` and status `no_candidates`.

## Reading the results

### Coordination q-value

The permutation scans keep each CpG's own distribution of values, including
its missing values, but break every link between CpGs. The q-value therefore
estimates the FDR of calling a region coordinated when neighbouring CpGs do
not co-vary. Keep in mind:

* It concerns coordination, not cause. Genome-wide sample structure, such as
  cell composition, purity, batch or a sample subgroup, makes neighbouring
  CpGs co-vary too. Regions it produces are genuinely coordinated and can be
  selected. The axis columns help tell them apart from local events.
* Samples are treated as exchangeable within each CpG. With the default
  `--mask-mode values-with-mask`, a CpG's missing values are permuted
  together with its observed values. `mask-fixed` keeps each missing
  position in place and permutes only the observed values; it assumes
  exchangeability given the pattern of observations. The default is the
  validated setting.
* With R candidates, no q-value can be smaller than `1 / (B · R)`. When
  permuted scans produce few regions, many candidates share values near this
  floor. Increasing `--fdr-replicates` resolves small q-values more finely.
  Do not reduce it for reported results.
* **Screening.** `--fdr-replicates 19` runs 20 instead of 100 scans and is
  useful to screen parameters or datasets quickly. Its q-values are coarse
  (none below `1 / (19 · R)`) and noisier; rerun with the default B = 99 for
  results you report.
* The threshold, window, minimum length and gap limit were validated at their
  defaults. The options that change them are for exploration.

### Axis columns

EIGER estimates genome-wide sample axes once per run. It uses a thinned set of
CpGs, excludes every candidate region's CpGs and keeps only complete rows.
Parallel analysis chooses how many axes to keep, and only axes concentrated on
a subset of CpGs are kept. For each candidate, the logit of each sample's
region mean is regressed on the axes. `axis_effect` is the fitted change in
beta between the 10th and 90th percentile of the reported axis.

| `axis_status` | meaning |
|---|---|
| `estimated` | effect and interval computed (the default mode) |
| `no_axes` | no usable axis. Common with scattered missing values, because only complete rows are used. |
| `insufficient_samples` | fewer than max(10, axes + 10) samples observe the region |
| `fit_failed` | the regression could not be fitted |
| `not_computed` | `--axis-annotations off` |
| `below_inference_floor` | experimental mode: effect computed, test withheld below 200 tested samples |
| `tested` | experimental mode: effect and test computed |

The standard error and interval describe the contrast along the axis
estimated in this run, treating that axis and its percentiles as fixed. They
are not an interval for a population-level axis.

`axis_index` is 0 when no axis passes the selection margin; read it with
`axis_effect` and the margin columns. The reported axis is the one whose
one-sided test of |effect| > 0.10 (both directions of every axis) gives the
smallest Bonferroni-corrected p-value, and ties go to the first axis. When
every axis's effect lies within ±0.10, every corrected p-value is 1, so the
first axis, `axis_index` 0, is reported: that is not evidence that axis 0
fits best. A reported `axis_effect` within ±0.10 marks that case;
`axis_effect_lower` and `axis_effect_upper` show how far it is from the
margin. (In the experimental mode `axis_pvalue` is then 1.)

`--axis-annotations experimental-inference` adds `axis_pvalue`, `axis_qvalue`
and `axis_supported`. The test is of |effect| > 0.10 across both directions
of every axis, with Benjamini–Hochberg over all candidates. It runs only for
regions with at least 200 tested samples. It has been checked only in
simulations with a single retained axis and no missing values. Treat it as
experimental.

## Options

| option | default | meaning |
|---|---|---|
| `--target-fdr` | 0.05 | selection level for `coordination_qvalue` |
| `--fdr-replicates` | 99 | B, the number of permutation scans |
| `--random-seed`, `--permutation-seed` | 1, 1 | internal scan seed; row-permutation seed |
| `--mask-mode` | `values-with-mask` | or `mask-fixed` (above) |
| `--discovery-only` | off | candidates and scores only; no permutation scans, no q-values |
| `--samples`, `--lut` | none | with a `.npy` `--betas` only: the sample list; the lookup table of uint8 codes ([Inputs](#inputs)) |
| `--min-sample-fraction` | keep all | drop CpGs observed in fewer than this fraction of samples |
| `--coordinate-system` | `unspecified` | `1-based`, `0-based` or `unspecified`: what the input coordinates mean; recorded only, changes no result |
| `--min-cpgs` | 4 | minimum region length |
| `--max-cpg-gap-bp` | 300 | largest gap between adjacent CpGs of a region |
| `--mode` | `win` | `win` or `adj` ([Modes](#modes)) |
| `--legacy` | off | alias of `--mode adj`; cannot be combined with `--mode win` |
| `--statistic`, `--window` | correlation, 4 | mode `win` only |
| `--null-quantile`, `--null-replicates`, `--null-min-lag` | 0.995, 8, 1000 | mode `win` only: threshold quantile, internal lag draws, minimum lag in rows |
| `--cov-threshold`, `--no-impute` | 0.01, off | mode `adj` only: fixed threshold; complete-case covariance |
| `--axis-annotations` | `descriptive` | or `off`, `experimental-inference` |
| `--scan-mode` | `chromosome` | or `whole` (same results, more memory) |
| `--storage-dtype` | `float64` | `float32` reduces matrix storage; peak-memory savings vary |
| `--fast-paths` | `auto` | `auto`: the compiled kernels when numba is installed and their self-test passes, else the numpy code (one warning line); `off`: the numpy code; `require`: the kernels or exit 1. Same results in all three |
| `--threads` | 1 | `N` or `auto`: threads sharing the compiled pair kernels. Needs the kernels and `NUMBA_NUM_THREADS` ≥ N |
| `--workers` | 1 | `N` or `auto`: processes running the permutation scans (at most B) |
| `--temp-dir` | system temporary directory | where workers' temporary matrix copy goes, when one is needed |
| `--no-pipeline` | off | do not draw the next permutation on a second thread (less memory, slower) |
| `--no-discoveries-table`, `--save-null-scores`, `--quiet` | off | output and progress controls |

An option of one mode used with the other mode is an error (exit 1), and so is
`--legacy --mode win` (exit 2). A missing input file is an error (exit 1) with
a one-line message. `--fast-paths`, `--threads`, `--workers`, `--temp-dir`
and `--no-pipeline` say how the run executes and never change a result
(see [Runtime and memory](#runtime-and-memory)). Exit codes
are 0 for success (including no candidates), 1 for an input or method error
(explained on stderr) and 2 for a command-line usage error.

`eiger2 convert --betas T --locations L --out X.npy` (or `--matrix M`) saves
a text input as `.npy` for `eiger2 call` ([Inputs](#inputs)). Its options are
`--storage-dtype float64|float32`, `--codes` and `--force`.

`eiger2 compare --regions-a A/regions.csv --regions-b B/regions.csv --out DIR`
writes the base-pair overlap of the selected regions of two runs to
`comparison_summary.csv`. Add `--all-candidates` to compare every candidate.

## Runtime and memory

A run costs B + 1 = 100 scans. The example (10,000 CpGs × 60 samples) takes
about 5 seconds. In an API benchmark, 400,000 CpGs × 100 samples took about
3.5 seconds per scan in chromosome mode with float64 storage. Peak memory was
about 1.4 GB with axis annotations off and 1.6 GB with descriptive annotations.
These measurements are workload- and machine-specific.

Peak memory no longer grows with a second copy of the matrix. Since 2.3.0:

* each permuted matrix is produced one chromosome at a time as the scan
  reads it, instead of into a full-size buffer;
* the axis annotations compute their loadings in blocks of 65,536 rows or
  more, instead of from a centred copy of the whole matrix;
* mode win centres each chromosome in place, and mode adj streams each
  chromosome in row chunks.

The arithmetic is unchanged, so the results are identical to v2.2.0's (the
permutation draws the same random numbers in the same order). The blocked
axis loadings are the one exception: they are exact only where the BLAS
library gives a block the same bits as one call on the whole matrix. Each
run self-tests this on its own data and records the verdict in
`memory.paths`; it never falls back to the whole matrix. What that means for
the `axis_*` columns is stated under the reproducibility guarantee in
[Installation](#installation).

What remains is the analysed matrix itself, the largest chromosome (about
three times over during its scan), an `n_cpg × K` loading matrix for the
axes, and parsing. A converted `.npy` input (`eiger2 convert`) skips the text
parse and its temporary copies; a float64 `.npy` analysed as float64 is
memory-mapped rather than copied when its rows are already in sorted order
and none are filtered out. `--storage-dtype float32` halves the analysed
matrix. Measure a representative subset before sizing a whole-genome job. Several million CpGs
and hundreds of samples take hours. Progress and an estimate of the
remaining time go to stderr.

**Faster permutations, same results (2.3.1).** Identical results require
numpy's own shuffle, drawn serially in v2.2.0's order; at about 6 ns per
matrix element per permutation it is the floor of a run's time. Three
options bring a run close to it:

* `--threads N` shares the compiled pair kernels among N threads;
* the permutation pipeline (on by default; `--no-pipeline` turns it off)
  draws the next permutation on a second thread while the current one is
  scanned, holding about one more chromosome of rows;
* `--workers N` runs the permutation scans in N processes that share the
  matrix as a memory map. The main process draws the generator states in
  order; each worker repeats its permutation from that state and runs the
  same scan. Each worker holds about one and a half times its largest
  chromosome in float64. A text input, or a `.npy` that must be re-sorted,
  filtered or converted to another precision, is first written to a
  temporary `.npy` in `--temp-dir` (default: the system temporary
  directory), which needs that much free disk.

`--threads auto` and `--workers auto` choose from the CPUs the run may use
(`SLURM_CPUS_PER_TASK` inside a Slurm job) and, for workers, from a memory
budget (min(48 GiB, 90 % of the job's cgroup limit, 75 % of RAM) minus
6 GiB) and an estimate of a worker's peak. Every choice is
recorded in the manifest's `execution.resolved`.

*`--workers N` or `--workers auto`?* `--workers N` starts exactly N workers
(at most B) and applies no memory budget: you size it. `--workers auto`
divides the budget above by an estimate of one worker's peak, made from the
input's shape before the run starts; the estimate is a model, not a
measurement of this run, and the 48 GiB ceiling is fixed (2.3.2 has no
option to change it). With either choice no memory check runs
once the run has started: nothing stops a run that grows beyond the job's
memory, and Slurm then kills it (EIGER reports a worker that died, and
suggests fewer workers). On a cluster:
* prefer an explicit `--workers N`, sized from a measured run of one large
  chromosome with the same `--threads` and `--workers` (read `memory` and
  `execution.resolved` in its `run_manifest.json`);
* request memory for the anonymous peak of the whole process tree (the main
  process plus N workers) **plus** the size of the memory-mapped `.npy`
  input, whose file pages Slurm charges to the job;
* `--workers auto` inside a job reads the job's cgroup limit, not the
  node's memory, so it never plans for more than the job asked for, but it
  plans from the estimate, not from a measurement.

With `--fast-paths auto` (the default), a run that cannot use a compiled
kernel (numba not installed, or a failed self-test) runs the numpy code,
with the same results, and prints one `[eiger2] warning` line. If
`--threads N` was asked for, the line says the threads are not used, and the
manifest records `threads.effective: 1`. A worker process that falls back
on its own is counted per kernel in `reproducibility.fast_paths`
(`scans_without_kernel`, and `worker_fallback: true`), and the main process
prints one warning line. Use `--fast-paths require` to stop instead.

Ctrl-C or SIGTERM (a Slurm time limit, `scancel`) stops the workers and
removes the temporary files before the run exits. After SIGKILL the workers
stop within about a second, but the `eiger2-workers-*` folder in
`--temp-dir` stays. In a batch job, point `--temp-dir` at job-local scratch.

**Measured time and memory (2.3.1).** One Apple M3 Max (16 cores, 64 GB,
macOS), B = 99, `--fast-paths require`, isolated runs. Synthetic inputs:
median of 3 runs after a discarded warm-up. Genome: single runs. Memory is
the anonymous memory of the whole process tree (main process and workers),
in GB of 10^9 bytes; a memory-mapped `.npy` input is not included, because
its pages belong to the file cache.

| input | mode | 2.3.0 (= v2.2.0 bytes) | 2.3.1, 1 thread | 2.3.1, 4 threads × 4 workers |
|---|---|---|---|---|
| 200,000 CpGs × 100 samples | win | 196.8 s, 0.61 GB | 61.9 s, 0.65 GB | 15.9 s, 1.09 GB |
| 200,000 CpGs × 100 samples | adj | 30.6 s, 0.60 GB | 15.4 s, 0.84 GB | 15.2 s, 1.34 GB |
| 200,000 CpGs × 500 samples | win | 1,032.5 s, 4.98 GB | 367.4 s, 3.94 GB | 74.5 s, 5.63 GB |
| 200,000 CpGs × 500 samples | adj | 136.6 s, 1.80 GB | 71.5 s, 3.40 GB | 65.9 s, 3.94 GB |
| CPGEA genome, 26,775,099 CpGs × 100 samples, float64 `.npy` (21.4 GB, mapped) | win | not run | not run | 30.8 min, at most 12.8 GB |
| same | adj | not run | not run | 30.3 min, 3.0 GB |

The genome win figure depends on how many workers start: each holds about
4.3 GB, and 6.4 GB was measured when 2 of the 4 started. Mode adj is held at
about the time of numpy's serial shuffle, so threads and workers help it
little. Workers and the pipeline cost memory: on small inputs 2.3.1 can use
more than 2.3.0. 2.3.2 makes no speed change, so these figures still
describe it; its one memory change is that mode win no longer copies a
float32-stored chromosome's rows twice in the observed scan (main-process
peak 13,260.6 → 6,966.7 MiB, −6.60 GB, at CPGEA chr1 × 374 samples, float32,
2 workers; the inputs above are float64 and are not affected). To size a
job, measure one chromosome with the intended `--threads` and `--workers`,
and read `memory` and `execution.resolved` in its `run_manifest.json`.

## Running on a cluster

A Slurm job script for one `eiger2 call`. Replace the values marked `EDIT`.
It follows three rules:

* **Cores from the allocation.** Threads and workers come from
  `SLURM_CPUS_PER_TASK`, never from the node's core count. Here
  `--workers 4 --threads auto` gives each of the 4 workers
  `SLURM_CPUS_PER_TASK / 4` threads; `NUMBA_NUM_THREADS` must be at least
  that. BLAS and OpenMP threads stay at 1.
* **Memory request = anonymous peak + the size of the `.npy` input.** Slurm
  charges the memory-mapped input's file pages to the job, although it can
  reclaim them. For the 100-sample genome in mode win: 12.8 GB + 21.4 GB,
  rounded up to 40 GB (and up to a multiple of the partition's memory per
  core). `--workers auto` reads the job's cgroup limit, not the node's
  memory.
* **Node-local scratch** for the input (never memory-map over a network
  filesystem), the outputs, `--temp-dir`, and the numba and EIGER caches: a
  cache on a shared filesystem can serve a kernel compiled for another CPU.
  If the node's scratch (`$TMPDIR`) is RAM-backed (`tmpfs`; check with
  `df -T "$TMPDIR"`), the copied input and any `--temp-dir` copy are memory
  the job holds and cannot reclaim. The request above still covers them
  (anonymous peak + input size), but leave no margin to reclaim, and add the
  size of a `--temp-dir` copy if the run makes one.

```bash
#!/usr/bin/env bash
#SBATCH --job-name=eiger
#SBATCH --account=EDIT
#SBATCH --partition=EDIT
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=40G
#SBATCH --time=02:00:00
set -euo pipefail

IN=EDIT/converted      # from eiger2 convert: betas.npy, betas.samples.tsv, betas.locations.tsv
OUT=EDIT/results       # on the shared filesystem; must not exist yet

# The environment with EIGER installed, with the [legacy] extra (selftest
# --require below needs it); or: module load ...; conda activate EDIT
source EDIT/eiger-env/bin/activate

export NUMBA_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

LOCAL="${TMPDIR:-/tmp}/eiger_$SLURM_JOB_ID"     # node-local scratch
mkdir -p "$LOCAL/in" "$LOCAL/tmp" "$LOCAL/out"
export NUMBA_CACHE_DIR="$LOCAL/numba_cache" EIGER_CACHE_DIR="$LOCAL/eiger_cache"
# Copy the results back and clean up, also after a failure or the time limit.
trap 'mkdir -p "$OUT"; cp -r "$LOCAL/out/." "$OUT/"; rm -rf "$LOCAL"' EXIT

cp "$IN/betas.npy" "$IN/betas.samples.tsv" "$IN/betas.locations.tsv" "$LOCAL/in/"
eiger2 selftest --require > "$LOCAL/out/selftest.json"
eiger2 call --betas "$LOCAL/in/betas.npy" --samples "$LOCAL/in/betas.samples.tsv" \
    --locations "$LOCAL/in/betas.locations.tsv" --out "$LOCAL/out" \
    --mode win --fast-paths require --workers 4 --threads auto \
    --temp-dir "$LOCAL/tmp"
```

`eiger2 selftest --require` stops the job before the long run if a compiled
kernel does not reproduce the numpy code on this CPU, and
`--fast-paths require` makes the run stop rather than fall back.
`selftest --require` passes only with the `[legacy]` extra installed
([Installation](#installation)); in a `[fast]`-only environment drop that
line and rely on `--fast-paths require`, which checks the kernels the run
uses. Without the `source` line the job runs `eiger2` only if it was
submitted from an activated environment (Slurm's default `--export=ALL`). For a
timing, request the node exclusively (`#SBATCH --exclusive`). Without
workers (`--workers 1 --threads auto`), the run uses all the job's CPUs as
threads and holds less memory, but is slower in mode win.

## Annotating regions with groups (`eiger2 annotate`)

EIGER calls regions without labels. `eiger2 annotate` attaches labels
afterwards: for every called region it reports the difference in mean
methylation between two groups, a test of that difference and a
Benjamini-Hochberg q-value.

```sh
eiger2 annotate --regions results/regions.csv \
    --betas betas.tsv --locations cpgs.tsv \
    --labels labels.tsv --contrast tumour,normal --pair-column donor \
    --out annotation
```

**Inputs.**

* `--regions`: a `regions.csv` (or `discoveries.csv`) of an `eiger2 call` run.
  Its `run_manifest.json` is read from the same directory when present, for
  the calling samples, the coordinate system and the run's threshold ratio.
* The matrix: `--betas`/`--locations`, `--matrix`, or a `.npy` with
  `--samples` (and `--lut` for codes), as for `eiger2 call`. It may be the
  calling matrix or another one with held-out samples.
* `--labels`: a TSV or CSV with columns `sample` and `group`, optionally a pair
  column (`--pair-column`) and `split`. Every labelled sample must be in the
  matrix. Matrix samples without labels, and samples of other groups, are left
  out and counted.

**What is computed.**

* **Region CpGs.** A region's CpGs are found in the matrix by coordinates: the
  rows on its chromosome with `start` at or after the region's start and `end`
  at or before its end (`n_cpg_matrix`; `n_cpg_differs` flags a difference
  from the call). A sample's region value is the mean of its observed CpGs,
  usable when at least `max(--min-cpg, ceil(--min-cpg-frac x n_cpg_matrix))`
  are observed (defaults 2 and 0.5).
* **`delta_beta`** = mean(CASE) - mean(REFERENCE) for `--contrast CASE,REFERENCE`.
  With `--pair-column`, it is the mean over usable pairs of (CASE -
  REFERENCE); a pair needs exactly one sample of each group.
* **Assessable.** A region is assessable when its usable pairs (or, unpaired,
  usable samples in each group) are at least `--min-samples-frac` (0.8) of
  those labelled.
* **Tests** (`--test`):
  * `paired-t` (pairs) or `welch` (unpaired), with a 95 % t-interval for
    `delta_beta`;
  * `wilcoxon` (signed rank; pairs) or `mwu` (Mann-Whitney U, asymptotic
    with tie correction; unpaired);
  * `permutation`: sign flips of the pair differences, or permutations of
    the group labels, `--n-permutations` (9,999) of them from `--seed`, all
    of them when there are fewer. p = (1 + #{|T*| >= |T|}) / (1 + N).
    `p_min_achievable` is the smallest p the test can give.
  * The default is `permutation` on the samples used for calling, and `auto`
    (`paired-t` with pairs, otherwise `welch`) for held-out samples and in
    two-stage mode.
  * A zero variance gives p = 1 when `delta_beta` is 0 and p = 0 otherwise,
    flagged `degenerate_variance`.
* **q-values.** BH over every assessable region of the selection
  (`--select selected`, the default, or `all`), **before** the `--min-delta`
  filter.
* **`annotated_regions.csv`** keeps the assessable regions with
  |`delta_beta`| >= `--min-delta` (0.10) and q <= `--max-q` (0.05; 1 turns
  the q filter off).

**Two-stage mode.** Give the labels a `split` column and pass
`--discovery-split D --validation-split V`. The discovery samples give each
region's `disc_delta_beta` and direction. The validation samples are tested.
The BH family is the assessable regions whose discovery |`delta_beta`| is at
least `--min-delta`. A region is `replicated` when its validation q-value is
at most `--max-q` and the validation effect has the discovery direction, and
`strong` when it is also at least 0.10. This is the held-out analysis of the
CPGEA benchmark, and `annotate` reproduces it (`tests/test_annotate_reproduction.py`).

**Outputs** (in `--out`):

* `annotations.csv`: every selected region, with the region columns,
  `coordination_qvalue` and `axis_effect` carried over, per-group counts,
  means and SDs, `delta_beta` and its interval, `direction` (`hyper`, `hypo`
  or `none`), the test, `statistic`, `pvalue`, `qvalue`, `assessable`,
  `passes_min_delta` and `degenerate_variance`. In two-stage mode the
  discovery columns start with `disc_` and the tested ones with `val_`, and
  `sign_concordant`, `replicated` and `strong` are added.
* `annotated_regions.csv` and `annotated_regions.bed`. The BED is 0-based and
  half-open; it uses the coordinate system recorded by the call or given with
  `--coordinate-system`, and its name field is `region_id|direction`.
* `annotate_summary.json`: counts at each step, the BH family, the test, the
  `inference` label, `sample_overlap_with_call`, and the call's threshold
  ratio.
* `annotate_manifest.json`: inputs and their SHA-256, the options, the design,
  `same_matrix_as_call`, `inference` (`selective (calling samples)`,
  `held-out` or `unknown (call manifest lacks sample names)`) and
  `labels_source`.
* With `--write-region-betas`: `region_betas.npy` (regions x samples, NaN where
  not usable) with `region_betas_regions.tsv` and `region_betas_samples.tsv`.

**Interpreting `annotate` on the samples used for calling.** EIGER chooses regions without labels, and its choice does not depend on the order of the samples. For a region whose methylation is unrelated to the groups, the group labels are therefore still randomly assigned after EIGER's selection. A permutation p-value (`--test permutation`) computed on the calling samples is valid, and the t-tests are approximately valid. Three things are **not** valid on the calling samples:
1. **Effect sizes are inflated.** A group difference itself produces coordination, so EIGER preferentially selects regions where the observed difference happens to be large. `delta_beta`, and any filter on it, are optimistic.
2. **Filter before BH is invalid.** Filtering on `delta_beta` and then correcting only the filtered regions uses the same evidence twice. On calling samples, `annotate` therefore always computes q-values over the full family before applying `--min-delta`.
3. **These numbers are not replication.** A replication claim or an effect-size claim needs samples not used for calling.

**Recommended design.**
- Split at the level of the independent unit: donors, keeping both samples of a donor in the same set. Stratify the split by group.
- Call on the discovery set. Run `annotate` in two-stage mode, which takes Δβ and direction from the discovery set and tests the validation set.
- To use all samples, swap the roles and report both splits, as in the benchmark (S1/S2).
- No test in `annotate` adjusts for confounding of group with batch, purity or cell composition.

**Labels derived from the data.** If the groups were made from the data
themselves, for example by clustering the samples on EIGER's regions, testing
those regions between those groups on the same samples is circular: the
groups were chosen to differ there, so the p-values are invalid, not merely
optimistic (Gao, Bien & Witten 2022, selective inference after hierarchical
clustering). Declare such labels with `--labels-source derived`. `annotate`
then reports effect sizes only, leaves p- and q-values missing and says why,
unless the run is two-stage with the labels derived on the discovery split.
`--allow-invalid-inference` restores them, marked `invalid_for_inference`.

**Limitation.** `annotate` describes only regions that were called; a region
the scan missed cannot be recovered by annotation. In simulation, rare
subgroups are largely missed in mode adj: for a subgroup of 5 % of samples
(RS05), recall was 0.00 at n = 20 and at n = 100, against 0.22 (n = 20) and
0.66 (n = 100) in mode win; for 15 % (RS15) at n = 100, 0.39 (adj) and 0.92
(win). Use `--mode win` for rare or unlabelled structure. At n = 20 the RS05
subgroup is a single sample, which `annotate` refuses to test.

## Python API

```python
from eiger2 import call_coordinated_regions, RegionFdrConfig, profile_for_mode

run = call_coordinated_regions(betas, locations, sample_names=names,
                               config=RegionFdrConfig())
run.regions        # the regions.csv table
run.discoveries    # the selected subset
run.permutations   # the permutations.csv table
run.manifest       # the run's manifest (without the CLI's file checksums)

adj = call_coordinated_regions(
    betas, locations, config=RegionFdrConfig(profile=profile_for_mode("adj"))
)
```

`betas` is a CpG-by-sample array and `locations` a table with `chr`, `start`
and `end`. `RegionFdrConfig` takes the same settings as the command line.
`profile_for_mode("adj")` and `profile_for_mode("win")` return the frozen
profiles `LEGACY` and `NEWER` (also available as `MODES["adj"]` and
`MODES["win"]`), and a profile's read-only `.mode` gives its mode name.
`coordination_fdr(observed_scores, null_scores_per_permutation)` computes
q-values from region scores, and `annotate_axes(betas, regions)` annotates a
fixed set of regions given as inclusive CpG row ranges.

`call_coordinated_regions` also takes `coordinate_system="1-based"`,
`"0-based"` or `"unspecified"` (the default), recorded as
`input.coordinate_system`, and `execution=ExecutionConfig(...)`. An
`ExecutionConfig` (`threads`, `workers`, `fast_paths`, `temp_dir`,
`low_memory`) says how a run executes and never changes a result; it is
recorded in the manifest's `execution` block, not in the configuration.
`workers` (default 1, or `"auto"`) runs the permutation scans in that many
worker processes started with `spawn`, so a script that uses them must start
from an `if __name__ == "__main__":` guard; `pipeline` (default `True`) draws
the next permutation on a second thread. `fast_paths` is `"auto"` (default),
`"off"` or `"require"`. `threads` (default 1) shares the compiled pair
kernels' CpG pairs among that many numba threads; the results are the same
at every thread count. More than one thread needs the compiled kernels
(`fast_paths` not `"off"`) and at most `NUMBA_NUM_THREADS` threads (numba's
default is the number of cores); either mistake is refused, not ignored.
`low_memory=False` turns off the memory savings described under
[Runtime and memory](#runtime-and-memory) and uses v2.2.0's whole-matrix
buffers; the results are identical either way. The API manifest records `inputs.samples`
and `inputs.samples_sha256` when `sample_names` is given.

## Modes

`--mode` chooses the co-variation statistic and its threshold. Region
geometry, score and the permutation FDR are the same in both modes.

| mode | profile (`caller` column, `region_id` prefix) | statistic | threshold | missing data | extra needed |
|---|---|---|---|---|---|
| `win` (default) | `newer`, `EIGER2_` | Pearson correlation of neighbouring CpGs averaged over a window of 4 CpGs (`--statistic covariance`, `--window`) | 0.995 quantile of a distant-lag null, recomputed in every scan (`--null-quantile`, `--null-replicates`, `--null-min-lag`) | pairwise-complete: an edge needs at least 5 samples observed at both CpGs, otherwise it breaks a region | none |
| `adj` (alias `--legacy`) | `legacy`, `EIGER1_` | covariance of adjacent CpGs, with the original 2023 code | fixed, `--cov-threshold` (default 0.01) | each CpG's missing values filled with its mean (0.5 for a CpG with no observations); `--no-impute` for complete-case covariance | `[legacy]` (numba, scikit-learn) |

The names are approximate: `--mode win --window 1` is adjacent-pair
correlation, and `--mode win --statistic covariance` is windowed covariance.
The real distinction is a fixed covariance threshold on imputed values (`adj`)
versus a pairwise-complete statistic with a threshold from a distant-lag null
(`win`).

Mode `adj` computes the covariance of adjacent CpGs with the original 2023
code, after filling missing values with each CpG's mean (0.5 for a CpG with
no observations). It uses a fixed threshold of 0.01 (`--cov-threshold`). A
fixed covariance threshold depends on the scale of the data; the threshold of
mode `win` does not.

`--legacy` is a supported alias of `--mode adj`. It keeps working, without a
warning, and gives byte-identical outputs; `--mode adj` is preferred in new
scripts. The mode is recorded as the manifest's top-level `mode`
(`"win"` or `"adj"`). Every other output value is the same as in 2.2: the
profile names `newer` and `legacy`, the `caller` column, the `EIGER2_` and
`EIGER1_` prefixes and `reference_profile`.

## Reproducing the original EIGER caller

`--legacy` runs the original EIGER caller: the covariance of adjacent CpGs
with the 2023 code. It is the caller used for all analyses in

> Milne-Clark T. et al. Epigenetic Drivers of Localised Prostate Cancers
> Reveal Neuronal and Microenvironmental Reprogramming and Inform Liquid
> Biopsy Biomarkers. Preprint, SSRN abstract 6121766:
> <https://papers.ssrn.com/sol3/papers.cfm?abstract_id=6121766>

which ran EIGER v2.2.0 with `--legacy`. That release is archived on Zenodo:
EIGER v2.2.0, [doi:10.5281/zenodo.24943135](https://doi.org/10.5281/zenodo.24943135).
v2.2.0 also contains mode `win`, which that paper does not use.

`--legacy` is supported permanently. It stays an alias of `--mode adj`,
prints no deprecation note, and will not be removed or renamed.

It gives the same regions as v2.2.0. In the same environment, on macOS arm64
and on Linux x86-64, the output of `--legacy`, `--mode adj`,
`--legacy --no-impute`, `--legacy --cov-threshold 0.02` and
`--legacy --mask-mode mask-fixed` matches v2.2.0 as follows:
- **exact:** every byte of `regions.csv` and `discoveries.csv` outside the
  `axis_*` columns, and `permutations.csv` in full;
- **within a bound:** the descriptive `axis_*` columns are within
  1e-12 × max|loading| of v2.2.0's, except a rare whole kept/deflated
  verdict flip near the cutoff, possible when there is a single candidate
  axis (k = 1). Every tested real cohort run (k ≥ 6) was unchanged. This is
  the axis exception of the reproducibility guarantee
  ([Installation](#installation)); `--axis-annotations off` skips the axis
  step.

A test (`tests/test_legacy_lock.py`) compares them with a frozen set of
v2.2.0 outputs made on the same platform, with the numpy code, the compiled
kernels, threads and worker processes: byte for byte on macOS arm64; on
Linux x86-64, `axis_*` columns and the manifest's axis block within the
bound above and every other byte exactly. The frozen files are never
regenerated. The 2.2 release
changed what `--legacy` computes compared with earlier releases
([Migrating](#migrating-from-earlier-versions)); to reproduce the output of a
release before 2.2, install that release.

**Keep EIGER in its own environment.** The original code ships, unchanged,
as a top-level Python package with the generic name `functions`; renaming it
would change the code `--legacy` runs, so the name stays. Python imports
another package or module called `functions` instead of EIGER's if one is
installed in the same environment, is on `PYTHONPATH`, or (with
`python -m eiger2.cli`, not the `eiger2` command) sits in the directory you
start from. `--legacy` would then run that code, or fail. The test suite and
the installed-wheel check fail when `functions` does not resolve to EIGER's
copy; to check an environment yourself:
`python -c "import functions.processing as p; print(p.__file__)"` must print
a path next to the installed `eiger2` package.

It is also faster, and at genome scale much smaller than v2.2.0. Measured on
one Apple M3 Max with `--threads 4 --workers 4`, against 2.3.0 (which writes
v2.2.0's bytes) on the same machine: 30.6 s to 15.2 s (2.0×) at
200,000 CpGs × 100 samples, and 136.6 s to 65.9 s (2.1×) at 500 samples. The
100-sample CPGEA genome takes 30.3 minutes with 3.0 GB of anonymous memory;
v2.2.0 took 2.7 to 2.8 hours with about 51 GB peak, on a different
workstation under concurrent load, so that comparison is context, not a
measured factor. On small inputs it can use more memory than 2.3.0 (the
table in [Runtime and memory](#runtime-and-memory)). Most of the remaining
time is numpy's serial shuffle, which identical results require.

## Migrating from earlier versions

EIGER 2.2 replaces the earlier discovery pipeline (`call_dmrs`, region-level
lag/member-step nulls and dip-test confirmation) with the permutation FDR
above. To reproduce earlier results, install the earlier release (for
example, tag `v2.1.1`).

* **Output columns.** `coordination_qvalue` and `coordination_selected`
  replace `region_qvalue` and `significant`, which are no longer written.
  `eiger2 compare` still reads `significant` from old files. Confirmation,
  biological-support, posterior, delta and prevalence columns are gone. The
  axis columns are new.
* **Options.** These now fail with a message saying why:
  `--null-mode`, `--region-null-mode`, `--n-lag-draws`, `--edge-threshold`,
  `--support-binned-threshold`, `--support-bins`, `--fdr-decision`,
  `--no-confirm`, `--biological-support-policy`, `--min-prevalence-samples`,
  `--compute-posterior`, `--delta-threshold` and `--max-gap-edges`.
* **Changed meaning.** `--fdr-replicates` is now the number of permutation
  scans for both profiles (default 99). `--null-replicates` defaults to 8.
  `--legacy` now uses threshold 0.01, a 4-CpG minimum and the permutation FDR;
  it no longer applies the old delta or prevalence criteria.
* **Behaviour.** No automatic deflation of latent factors. No
  length-stratified FDR. The manifest schema is `eiger.region_fdr_run/1`.
* **Python API.** `eiger2` now exports only the names listed above. The
  modules `eiger2.benchmark`, `eiger2.probability`, `eiger2.confirm`,
  `eiger2.layouts` and `eiger2.manifest_utils` are removed. So are `call_dmrs`,
  `region_fdr` and `deflate`.
* **Dependencies.** `diptest` is no longer required.
