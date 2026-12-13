# Changelog

All notable changes to EIGER. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/).

## [2.3.2]

**Results unchanged from 2.2.0 (same guarantee as 2.3.1), now stated for
both platforms.** On macOS arm64 and on Linux x86-64, for the same inputs and
options in the same environment, every byte of `regions.csv` and
`discoveries.csv` outside the `axis_*` columns, and `permutations.csv` in
full, is identical to v2.2.0, with the compiled kernels on or off and with
any `--threads`, `--workers` and pipeline setting. The `axis_*` columns are
within 1e-12 × max|loading| of v2.2.0's, except a rare whole kept/deflated
verdict flip near the cutoff, possible when there is a single candidate axis
(k = 1); every tested real cohort run (k ≥ 6) was unchanged. This holds for
`--legacy` (alias of `--mode adj`) too. In practice the axis loadings reach
the CSV files only through each candidate axis's kept/deflated verdict, so
the `axis_*` columns are either unchanged or change by a whole verdict.
`eiger2 annotate` outputs do change: see "Changed: `annotate` statistics"
below. 2.3.2 contains fixes and one memory reduction; it makes no speed
change and claims none.

### Fixed: `eiger2 call` (no change to its outputs)

- A worker process that dies during the permutation scans (for example
  killed for running out of memory) is now a one-line error naming the
  permutation, a likely out-of-memory kill and fewer `--workers` as the
  remedy, with exit 1 and no CSV written; 2.3.1 raised a raw
  `BrokenProcessPool` traceback.
- The workers' temporary folder in `--temp-dir` is created inside the
  guarded block, so a failure just after it is made no longer leaves an
  empty `eiger2-workers-*` folder behind.
- The compiled-kernel self-test result is cached also on a `[fast]`-only
  install (no scikit-learn). The cache records which checks ran; once a
  skipped check becomes possible (scikit-learn installed), the self-test
  runs again.
- `--workers auto` sizes workers by the threads the run can really use: with
  numba unavailable, by 1 thread, not by `--threads`.
- The bounds on `null_quantile`, `min_paired_samples` and
  `min_paired_fraction` are checked when a caller profile is validated
  (Python API), before any work starts.
- Only an input memory-mapped read-only (`mmap_mode="r"`) is shared with the
  workers as a file. A copy-on-write map (`mmap_mode="c"`) changed in memory
  is copied to a temporary `.npy` first, so 1 and N workers scan the same
  values (Python API; the command line never makes such a map).
- The inputs are hashed, and a `.convert.json` beside a `.npy` is read,
  before the compute instead of after it. A malformed `.convert.json` (for
  example without `source`) is recorded as an error in the manifest's
  `converted_from` instead of stopping the run after the compute.
- When `call` runs from a source checkout, each `git` call that records the
  provenance is limited to 10 s. A hung `git` costs about 20 s in practice
  (up to about 30 s), and the commit and dirty state are then recorded as
  unknown; a run outside a checkout records the same.
- Memory (M7d S3): mode win's low-memory observed scan no longer copies the
  rows of a float32-stored matrix twice. The rows converted to float64 are
  already a private copy, so they are centred in place. Measured parent peak
  at CPGEA chr1 × 374 samples, float32 storage, B = 3, `--workers 2
  --threads 4`: 13,260.6 MiB → 6,966.7 MiB, −6.6 GB parent peak (one copy
  is 6.8 GB), with byte-identical
  outputs; worker and process-tree peaks unchanged at that shape. A float64
  input array or memory map is still copied before centring and is never
  written. Mode adj is unchanged.

### Fixed: other commands and the Python API

- `eiger2 compare` reads `chr` as text, so a numeric-only chromosome column
  (`1`) matches `1` in a file that also has `X`.
- `eiger2 annotate --storage-dtype float32|float64` reads a float32 `.npy`
  from `eiger2 convert`; the error for a float32 input without it names that
  option.
- `--locations` and the `chr` column of `--matrix` keep a chromosome named
  `NA` (pandas read it as missing); other spellings parse as in 2.3.1, so
  `call` outputs are unchanged.
- `io.build_cpg_reference(chromosomes=None)` takes chromosome names from
  every coverage file, not only the first; a chromosome filter is normalised
  (`chr1` matches `1`).
- uint16 count storage (`eiger2 convert` from coverage files): a CpG with a
  depth above 65,535 is scaled so that its methylated fraction is kept
  (within 1/65,535); 2.3.1 clipped only the total.

### Changed: now an error instead of a silent wrong result

- A headerless `--matrix` whose third column is not a whole-number `end`
  (for example `chr, start`, then samples) is an error asking for a header
  row; 2.3.1 took the first sample as `end`.
- A `--betas` or `--matrix` column named like a coordinate (`POS`, `index`,
  `start`, …) that holds values in [0, 1], or is all missing, could be a
  sample: it is an error asking to rename it. Real coordinate columns are
  still dropped from `--betas`, now with a `[eiger2] note:` line.
- `eiger2 convert` without `--codes` refuses to leave stale
  `X.codes.npy`/`X.lut.npy` files from an earlier `--codes` run beside the
  new output; `--force` removes them.
- An empty CpG reference (`build_cpg_reference`, for example a chromosome
  filter that matches nothing) is an error.
- `eiger2 annotate`: duplicate matrix sample names, and `--min-delta` that is
  not a finite number ≥ 0, are errors.

### Changed: `annotate` statistics (these change `eiger2 annotate` outputs)

`eiger2 annotate` (new in 2.3.0) has no identity guarantee. These changes
alter its p-values, q-values, flags or counts; results made with 2.3.0 or
2.3.1 should be re-run. The CPGEA reproduction tests
(`tests/test_annotate_reproduction.py`) pass unchanged.

- Paired t-test: the variance of the pair differences is now the two-pass
  variance (deviations from the mean), not the one-pass
  `(Σd² − n·mean²)/(n − 1)` of the benchmark's `t_from_moments`. Constant
  differences now give a variance of 0 (or float noise below 1e-12), so the
  zero-variance rule applies (`degenerate_variance`, p = 0 for a nonzero
  mean); 2.3.1 left noise (standard error about 1e-9) and reported a huge
  t. Elsewhere paired-t p-values move by at most about 2e-12 (relative) in
  the reproduction tests.
- Zero checks use |x| ≤ 1e-12 instead of `== 0` (the zero-variance rule of
  the t-tests, `degenerate_variance`, the intervals and the Wilcoxon
  all-zero test): a mean difference of float noise (for example 5.6e-17)
  with zero variance gives p = 1, not p = 0. This departs from the frozen
  `t_from_moments` when 0 < |standard error| ≤ 1e-12.
- Mann–Whitney uses scipy's `method="auto"` (exact at small n) instead of
  the asymptotic p-value, so its p-values change at small n.
- Two-stage mode with `--max-q 1` (no q-value filter) no longer applies
  0.05.
- Two-stage mode prints a winner's-curse note when the validation samples
  were also used to call the regions.
- Blocking by a derived label also clears `test`, `statistic` and the
  intervals and removes the regions from `tested` and the BH family.
- A missing or blank pair key is dropped and counted in
  `incomplete_pairs_dropped`, and blank keys are never paired with each
  other. The count is per sample: one for each sample without a usable
  key and one for each sample left without its partner, so a single
  missing key can add 2.
- Confidence intervals are reported only for testable regions (NaN
  elsewhere).

### Changed: packaging and release tooling

- Lowest supported dependencies: `numpy>=1.23.2`, `scipy>=1.9.2` (the first
  releases with Python 3.11 wheels). Ruff targets Python 3.11.
- The top-level `functions` package (the original code that `--legacy`
  runs) keeps its name. A test and the installed-wheel check fail if
  another `functions` shadows it; the user guide explains the risk.
- `make wheel-gate` also imports `eiger2.parallel`, `eiger2.fastpath` and
  `eiger2._kernels` from the wheel, and runs, on a `[fast]`-only and then a
  `[fast,legacy]` install, `convert --codes` followed by `call --workers 2
  --threads 2 --fast-paths require`, which must match `--workers 1
  --fast-paths off` byte for byte. The Makefile runs recipes under bash with
  `pipefail` and quotes every path.
- The manifest note on blocked axis loadings (`memory.paths.axis_loadings.note`)
  depends on the self-test verdict: a `failed` or `inconclusive` self-test no
  longer records "Tested on macOS arm64 (Accelerate): identical". Every note
  ends with the guarantee above.
- `tests/test_legacy_lock.py`: on Linux x86-64 the lock compares the `axis_*`
  columns and the manifest's axis block within 1e-12 × the largest
  magnitude of the column or list, and every other byte exactly
  (`permutations.csv` always exactly); a verdict flip fails. macOS arm64
  stays byte for byte. The Linux golden set from v2.2.0 is generated on
  Linux (`tools/legacy_golden.py generate`, which now also stores each
  case's v2.2.0 axis block) and is not in this release; until it is added
  the lock skips on Linux, as before.

## [2.3.1]

**Results unchanged from 2.2.0 and 2.3.0.** For the same inputs and options,
`regions.csv`, `discoveries.csv` and `permutations.csv` are byte-identical to
v2.2.0 run in the same environment, with the compiled kernels on or off and
at every `--threads` and `--workers` count, **except the descriptive `axis_*`
columns and the manifest's axis block where the BLAS library is not
row-block invariant** (next paragraph). `--legacy` (alias of `--mode adj`) is
locked to v2.2.0's bytes by a frozen golden set (`tests/test_legacy_lock.py`).

**Axis annotations on Linux (found by this release's first Linux CI run).**
Since 2.3.0 the axis step computes its loadings in row blocks instead of
holding a second copy of the matrix (about 21 GB at genome scale). A
self-test checks the blocks against one call on the first rows only. On
macOS arm64 (Accelerate) blocks that pass it matched one whole call in every
tested case, so the `axis_*` columns are byte-identical to v2.2.0 there for
runs whose self-test passes (all tested cohort runs); with a single
candidate axis the self-test fails there too and they may differ in the last
bits, as below. On
Linux x86-64 (OpenBLAS; AMD EPYC and Intel Xeon CI runners) some blocks pass
it and still differ from one whole call in the last bits: the largest
relative difference measured was 2.8e-16 of the largest loading (bound
tested: 1e-12), and no kept/deflated axis verdict changed in any measured
case. A candidate axis whose `loading_concentration` sits within rounding of
the cutoff could change verdict, and with it the `axis_*` columns. Regions,
scores, q-values, selections, the non-axis columns and `permutations.csv` do
not depend on the axis step and stay byte-identical everywhere. The manifest
says which applies to a run: `memory.paths.axis_loadings` records the
method, the self-test verdict and `verified_identical_to_one_call` (`false`
for blocked loadings, with a note). `--axis-annotations off` skips the step.

### Changed (axis loadings, memory)

- The blocked axis loadings no longer fall back to one call on the whole
  filled matrix when their self-test fails (2.3.0 did, at v2.2.0's memory);
  the verdict is recorded instead. On macOS this changes the last bits of the
  `axis_*` columns only for runs whose self-test fails (seen with a single
  candidate axis); the tested cohort runs (CPGEA chr21 at n = 100 and 374,
  and the n = 100 genome) are byte-identical to v2.2.0.
- The self-test window is built from informative rows (at least half the
  samples nonzero after centring). A leading window of all-missing, constant
  or one-sample rows (zero rows after centring) used to pass whatever the
  BLAS did; such rows are now skipped, so the verdict comes from informative
  rows, and it is `inconclusive` only when the matrix has too few of them.

**Faster, and smaller at genome scale.** Measured on one Apple M3 Max
(16 cores, 64 GB), isolated runs, median of 3 after a discarded warm-up, with
`--fast-paths require --threads 4 --workers 4`, against 2.3.0 (which writes
2.2.0's bytes) on the same machine with its defaults:

| input, B = 99 | mode | 2.3.0 | 2.3.1 | factor |
|---|---|---|---|---|
| synthetic, 200,000 CpGs × 100 samples | win | 196.8 s | 15.9 s | 12.4× |
| synthetic, 200,000 CpGs × 100 samples | adj | 30.6 s | 15.2 s | 2.0× |
| synthetic, 200,000 CpGs × 500 samples | win | 1,032.5 s | 74.5 s | 13.9× |
| synthetic, 200,000 CpGs × 500 samples | adj | 136.6 s | 65.9 s | 2.1× |

- Mode adj gains less because most of its time is numpy's serial shuffle
  (about 6 ns per matrix element per permutation), which identical results
  require.
- Whole genome (CPGEA, 26,775,099 CpGs × 100 samples, B = 99, `.npy` input,
  4 threads × 4 workers, same Mac, single runs): mode win 30.8 min, mode adj
  30.3 min. Anonymous memory of the process tree: at most 12.8 GB (win, with
  4 workers started) and 3.0 GB (adj). For context only, not a like-for-like
  comparison: v2.2.0 took 29 to 30 h (win) and 2.7 to 2.8 h (adj), with a
  peak of about 51 GB, on the Linux workstation of the published benchmarks
  (different hardware, under concurrent load).
- On small inputs 2.3.1 holds more memory than 2.3.0, not less: the
  permutation pipeline holds about one more chromosome of rows and each
  worker has its own scan buffers. At 200,000 × 100 the process tree's
  anonymous peak is, for win, 0.61 GB (2.3.0), 0.65 GB (2.3.1, one thread,
  no workers) and 1.09 GB (4 threads × 4 workers); for adj, 0.60, 0.84 and
  1.34 GB. `--no-pipeline` and fewer workers trade time for memory.

### Added

- Compiled fast paths (numba, `pip install "eiger[fast]"`): centring, the
  pair statistic of mode `win` with per-row moments cached within a scan, and
  the fused imputation and covariance of mode `adj`. Each kernel repeats the
  numpy code's floating-point operations in the same order (numpy's pairwise
  summation is replayed exactly) and is self-tested against it, bit for bit,
  the first time a run needs it. `eiger2 call --fast-paths auto|off|require`
  (default `auto`: use the kernels when numba is installed and the self-test
  passes, else the numpy code); `eiger2 selftest [--require]`. The manifest
  records, per kernel, its self-test status, whether it was used and how
  often it was called (`reproducibility.fast_paths`).
- `eiger2 call --threads N` (`ExecutionConfig.threads`): the compiled pair
  kernels (mode `win`'s pair statistic, mode `adj`'s imputation and
  covariance) share their CpG pairs among N numba threads. Each chunk of
  pairs runs the serial kernel and writes only its own outputs; no float is
  combined across threads, so the results are the same at every N. Needs
  the compiled kernels and at most `NUMBA_NUM_THREADS` threads; both are
  errors otherwise, never a silent fallback. The manifest records the
  threads requested, numba's pool and threading layer, and how many kernel
  calls ran threaded (`reproducibility.fast_paths.threads`).
- Permutation pipeline (default on; `--no-pipeline` turns it off): a second
  thread draws the next permutation's rows, in v2.2.0's order and with
  v2.2.0's generator calls, while the current one is scanned. numpy's
  shuffle releases the GIL, so the serial shuffle (the floor of an identical
  run) is hidden behind the scan; about one extra chromosome of rows is held.
- `eiger2 call --workers N|auto` (`ExecutionConfig.workers`): the
  permutation scans run in N worker processes (`spawn`), which share the
  analysed matrix as a read-only memory map (the input `.npy` itself, or a
  temporary copy in `--temp-dir`, deleted at the end). The parent records
  the generator state at the start of every permutation and advances it
  with the same draws; each worker rebuilds its permutation from that
  state, runs the serial scan code and must end at the next recorded state.
  Results are combined in permutation order, so they are the same for every
  N. `--threads auto` / `--workers auto` take their counts from the CPUs the
  run may use (`SLURM_CPUS_PER_TASK` in a Slurm job) and, for workers, a
  memory budget of min(48 GiB, 90 % of the tightest cgroup limit from the
  process's cgroup up to the root, which is where Slurm puts the job's limit,
  75 % of RAM) minus 6 GiB. Python scripts that use workers need an
  `if __name__ == "__main__":` guard. The manifest records the counts, how
  they were chosen, and a digest of the recorded generator states
  (`execution.resolved`).

### Fixed (no result changes)

- Checking that `--betas` values lie in [0, 1] no longer copies the whole
  matrix when it arrives as an `ndarray` subclass other than `np.memmap`
  (numpy's `nanmin`/`nanmax` copy such arrays and build a NaN mask: over
  20 GB for the 100-sample CPGEA genome read through its benchmark driver).
  It now reads a plain view.
- `--fast-paths auto` now warns (one stderr line) whenever a needed kernel
  is not used, including when numba is not installed. With `--threads N > 1`
  the line says that the threads are not used, the progress line no longer
  claims them, and the manifest records `threads.effective`.
- A worker process that falls back to the numpy code is now recorded in
  `reproducibility.fast_paths` (per kernel `scans_without_kernel`, and
  `worker_fallback`) and warned about by the main process, not only counted
  in `execution.resolved.worker_run.fast_path_decision_differs`.
- SIGTERM to the main process of a `--workers` run now stops the workers and
  removes the temporary matrix copy, then exits with the SIGTERM status.
  Workers also end on their own within about a second when the main process
  dies for any other reason, SIGKILL included.

### Changed

- Faster, same results: candidate regions are segmented with array
  operations instead of an edge-by-edge loop; edge eligibility, chromosome
  blocks and lag feasibility are computed once per run instead of once per
  scan; the axis margin test evaluates the t-distribution for batches of
  regions in one call each (scipy's `t.sf`/`t.ppf` are elementwise, so each
  value has the bits of the per-region call).
- The kernel self-test (now version 2) also covers the threaded kernels,
  and its cached verdict is keyed by the numpy reference code as well as by
  the kernel code.
- Two Python threads entering the threaded kernels at once is an error
  instead of a process abort (numba's `workqueue` layer).
- `segment` refuses a fractional `max_gap_edges` (no caller passes one).

## [2.3.0]

**Results unchanged.** For the same inputs and options, every primary output
is byte-identical to v2.2.0 run in the same environment (the same numpy
feature release, numba, pandas, BLAS library and BLAS thread setting), as
`tools/compare_runs.py` defines it. This was checked case by case against
v2.2.0 installed from its tag, in the lock-file environment
`constraints/benchmark-2026.txt`.

### Added

- `--mode win|adj` names the two callers: `win` (the default; profile
  `newer`) and `adj` (profile `legacy`). `--legacy` stays as a silent alias of
  `--mode adj`. Python: `profile_for_mode`, `MODES`, `CallerProfile.mode`.
- `eiger2 annotate`: per called region, the difference in mean methylation
  between two groups (unpaired or paired), paired-t, Welch, Wilcoxon,
  Mann-Whitney or permutation tests, and BH q-values over the full assessable
  family; a two-stage discovery/validation mode that tests replication on
  held-out samples; a guard against testing data-derived labels on the same
  samples; CSV, BED and JSON outputs. It reproduces the CPGEA benchmark's
  held-out association analysis.
- `eiger2 convert` parses a text matrix once into `.npy` (float64, float32,
  or exact uint8 codes with a lookup table), and `eiger2 call --betas X.npy
  --samples S.tsv` reads it memory-mapped, with identical results.
- `--coordinate-system 1-based|0-based|unspecified` (metadata only).
- Manifest: the sample names (`inputs.samples`, `inputs.samples_sha256`),
  `input.coordinate_system`, `inputs.converted_from`, and the new blocks
  `mode`, `execution` (threads, BLAS, versions, CPU time), `memory` (peak
  memory and its method; which memory paths ran) and `reproducibility`
  (`rng_stream_matches_reference`).
- `ExecutionConfig` for the Python API: how a run executes, kept out of the
  scientific configuration. Threads and workers stay at 1 in 2.3.0.
- `constraints/benchmark-2026.txt`, the method-of-record environment, and
  `tools/compare_runs.py`, the definition of identical results, with a
  differential test against v2.2.0 in CI.

### Changed

- Lower peak memory with the same arithmetic: each permutation is produced
  one chromosome at a time instead of in a second full-size copy of the
  matrix; the axis annotations compute their loadings in row blocks (after a
  self-test of the BLAS library) instead of from a centred copy of the whole
  matrix; mode win centres in place and mode adj streams each chromosome; the
  per-row finite counts run in blocks. On a 2.3-million-CpG chromosome with
  100 samples, peak physical memory fell from 7.2 to 2.1 GB (mode adj) and
  from 5.4 to 2.2 GB (mode win).
- A missing input file is a one-line error (exit 1), not a traceback.
- `environment.yml` now pins the lock-file versions (numpy 2.4.6 and so on)
  instead of numpy 1.26.4.

### Removed

- Python 3.10. EIGER needs Python 3.11 or later.

## [2.2.0]

The permutation-based coordination FDR (`coordination_qvalue`) replaces the
earlier discovery pipeline; see the user guide's migration section.

[2.3.1]: https://github.com/tobymilnec/EIGER/compare/v2.3.0...v2.3.1
[2.3.0]: https://github.com/tobymilnec/EIGER/compare/v2.2.0...v2.3.0
[2.2.0]: https://github.com/tobymilnec/EIGER/releases/tag/v2.2.0
