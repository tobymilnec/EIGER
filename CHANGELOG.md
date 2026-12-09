# Changelog

All notable changes to EIGER. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/).

## [Unreleased] (2.3.1, in progress)

**Results unchanged**, as for 2.3.0: byte-identical to v2.2.0 in the same
environment, with the compiled kernels on or off.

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

### Fixed (P1 M3 review, Adversary findings 1-3; no result changes)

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
- `__version__` is `2.3.1.dev0`.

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

[2.3.0]: https://github.com/tobymilnec/EIGER/compare/v2.2.0...v2.3.0
[2.2.0]: https://github.com/tobymilnec/EIGER/releases/tag/v2.2.0
