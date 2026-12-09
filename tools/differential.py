#!/usr/bin/env python3
"""Differential identity test: the checkout against a reference EIGER install.

    python tools/differential.py --reference-python REF/bin/python \\
        [--candidate-python python] [--work DIR] [--blas-threads 1,unset] \\
        [--cases PATTERN ...] [--jobs N] [--fail-on-skip] \\
        [--candidate-extra-args "--fast-paths require" --check-fast-paths]
        [--numba-threads unset --check-threads N] [--check-workers N]
        [--fdr-replicates-override B]

Runs every case of ``tools/differential_cases.py`` through ``eiger2 call``
twice -- once with the reference interpreter (EIGER v2.2.0 installed from its
tag) and once with the candidate interpreter (the checkout) -- and compares
the two output directories with ``tools/compare_runs.py``, the single
definition of identity. Exit status 0 when every case that ran is identical,
1 otherwise (or when a case is skipped under ``--fail-on-skip``).

Both interpreters must have the same locked dependency versions
(``constraints/benchmark-2026.txt``) and BLAS; the runner checks numpy,
pandas, scipy, numba and the BLAS library before running anything, because
identity is defined within one environment only. Each pair of runs uses the
same clean environment: ``LANG=C``, ``PYTHONHASHSEED=0`` and, per
``--blas-threads``, either every BLAS/OpenMP/numba thread variable set to 1
or none of them set.

``--candidate-extra-args`` appends options to every candidate run (the
reference never sees them), e.g. ``--fast-paths require`` for the compiled
kernels (P1 M1). ``--check-fast-paths`` then also requires, from each
candidate manifest, that every kernel the case's mode needs passed its
self-test and was actually called; a case that is identical but ran the
numpy code is reported as ``NOT_FAST``, a failure (P1 fail-safe 1).

``--numba-threads`` sets ``NUMBA_NUM_THREADS`` for both interpreters
independently of ``--blas-threads`` (default ``follow``: as the BLAS
setting), so a candidate can run ``--threads N`` with BLAS on one thread
(P1 M2). ``--check-threads N`` then requires, from each candidate manifest,
that N threads were requested and that every call of the mode's pair kernel
ran threaded (for N > 1); otherwise the case is ``NOT_THREADED``, a failure.

``--check-workers N`` (P1 M3) requires, from each candidate manifest of a
case that ran permutations, that ``min(N, B)`` workers ran them, that with
more than one the permutations ran in worker processes whose generator end
states were all checked, and that the recorded generator states equal the
reference count ``B + 1``; otherwise the case is ``NOT_WORKERS``, a failure.
``--fdr-replicates-override B`` replaces ``--fdr-replicates`` in every case
that sets it, for the reference and the candidate alike, so that a worker
count above the cases' own B = 3 is really exercised.

Reference setup (once), from the repository root::

    make reference-env REFERENCE_ENV=/path/outside/the/repo/ref-v2.2.0
    make differential PYTHON=/path/to/dev/python \\
        REFERENCE_PYTHON=/path/outside/the/repo/ref-v2.2.0/bin/python
"""

from __future__ import annotations

import argparse
import fnmatch
import json
import os
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import compare_runs  # noqa: E402
import differential_cases as cases_module  # noqa: E402

#: Kernels each mode's scan needs (eiger2.fastpath.MODE_KERNELS, by mode name).
FAST_KERNELS = {"win": ("centre", "pair_statistic"), "adj": ("legacy_covariance",)}


def fast_path_problems(manifest: dict) -> list[str]:
    """Why this candidate run did not use every kernel its mode needs."""

    record = (manifest.get("reproducibility") or {}).get("fast_paths") or {}
    kernels = record.get("kernels") or {}
    mode = manifest.get("mode")
    if mode not in FAST_KERNELS:
        return [f"manifest mode {mode!r} unknown"]
    problems = []
    for name in FAST_KERNELS[mode]:
        entry = kernels.get(name)
        if entry is None:
            problems.append(f"{name}: not in the manifest")
        elif not (entry.get("selftest") == "passed" and entry.get("used")
                  and entry.get("calls", 0) > 0):
            problems.append(f"{name}: {entry}")
        elif entry.get("scans_without_kernel", 0):
            problems.append(f"{name}: worker fallback in "
                            f"{entry['scans_without_kernel']} permutation scans: "
                            f"{entry.get('reason', '')}")
    # P1 M3 fix (Adversary finding 1): a permutation scan in a worker that ran
    # the numpy code is a problem; a manifest without the field predates it.
    if "worker_fallback" not in record:
        problems.append("worker_fallback not in the manifest (written before "
                        "the P1 M3 fix)")
    elif record["worker_fallback"]:
        problems.append("worker_fallback: true")
    return problems


#: The kernel of each mode that runs threaded under ``--threads`` > 1.
THREADED_KERNEL = {"win": "pair_statistic", "adj": "legacy_covariance"}


def thread_problems(manifest: dict, threads: int) -> list[str]:
    """Why this candidate run did not run its pair kernel on ``threads``."""

    record = (manifest.get("reproducibility") or {}).get("fast_paths") or {}
    info = record.get("threads") or {}
    problems = []
    if info.get("requested") != threads:
        problems.append(f"threads requested {info.get('requested')!r}, "
                        f"expected {threads}")
    kernel = THREADED_KERNEL.get(manifest.get("mode"))
    if kernel is None:
        return [*problems, f"manifest mode {manifest.get('mode')!r} unknown"]
    calls = ((record.get("kernels") or {}).get(kernel) or {}).get("calls", 0)
    threaded = (info.get("threaded_calls") or {}).get(kernel, 0)
    expected = calls if threads > 1 else 0
    if threaded != expected or (threads > 1 and calls == 0):
        problems.append(f"{kernel}: {threaded} threaded of {calls} calls")
    return problems


def worker_problems(manifest: dict, workers: int) -> list[str]:
    """Why this candidate run did not run its permutations on the workers."""

    if (manifest.get("permutations") or {}).get("requested", 0) == 0:
        return []
    b_total = int(manifest["permutations"]["requested"])
    resolved = (manifest.get("execution") or {}).get("resolved") or {}
    expected = max(1, min(workers, b_total))
    problems = []
    if resolved.get("workers") != expected:
        problems.append(f"workers {resolved.get('workers')!r}, expected {expected}")
    runner = resolved.get("permutation_runner")
    if expected > 1:
        info = resolved.get("worker_run") or {}
        if runner != "workers":
            problems.append(f"runner {runner!r}, expected 'workers'")
        if info.get("states_checked") != b_total:
            problems.append(f"{info.get('states_checked')!r} worker end states "
                            f"checked of {b_total}")
        if info.get("worker_pids", 0) < 1:
            problems.append("no worker process recorded")
    elif runner not in ("pipeline", "serial"):
        problems.append(f"runner {runner!r} with one worker")
    states = (resolved.get("permutation_rng") or {}).get("states_recorded")
    if states != b_total + 1:
        problems.append(f"{states!r} generator states recorded, expected "
                        f"{b_total + 1}")
    return problems


def _override_b(args: list[str], b_total: int | None) -> list[str]:
    if b_total is None or "--fdr-replicates" not in args:
        return list(args)
    out = list(args)
    i = out.index("--fdr-replicates")
    out[i + 1] = str(b_total)
    return out


THREAD_VARIABLES = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                    "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS")
PROBE = r"""
import json, sys
import numpy, pandas, scipy
info = {"python": sys.version.split()[0], "numpy": numpy.__version__,
        "pandas": pandas.__version__, "scipy": scipy.__version__}
try:
    import numba
    info["numba"] = numba.__version__
except ImportError:
    info["numba"] = None
try:
    blas = numpy.show_config(mode="dicts")["Build Dependencies"]["blas"]
    info["blas"] = f"{blas.get('name')} {blas.get('version')}"
except Exception as exc:
    info["blas"] = f"unknown ({type(exc).__name__})"
import eiger2
info["eiger2_file"] = eiger2.__file__
info["eiger2_version"] = eiger2.__version__
print(json.dumps(info))
"""
#: Must agree between the two interpreters for identity to be meaningful.
SAME_ENVIRONMENT = ("python", "numpy", "pandas", "scipy", "numba", "blas")


def clean_environment(blas_threads: str, pythonpath: str | None,
                      numba_threads: str = "follow") -> dict[str, str]:
    env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "HOME": os.environ.get("HOME", "/tmp"),
        "TMPDIR": os.environ.get("TMPDIR", "/tmp"),
        "LANG": "C",
        "LC_ALL": "C",
        "PYTHONHASHSEED": "0",
        "PYTHONDONTWRITEBYTECODE": "1",
        "MPLBACKEND": "Agg",
    }
    if blas_threads != "unset":
        env.update(dict.fromkeys(THREAD_VARIABLES, blas_threads))
    if numba_threads != "follow":
        env.pop("NUMBA_NUM_THREADS", None)
        if numba_threads != "unset":
            env["NUMBA_NUM_THREADS"] = numba_threads
    if pythonpath:
        env["PYTHONPATH"] = pythonpath
    return env


def probe(python: str, pythonpath: str | None, cwd: Path) -> dict:
    result = subprocess.run(
        [python, "-c", PROBE], capture_output=True, text=True, cwd=cwd,
        env=clean_environment("1", pythonpath),
    )
    if result.returncode != 0:
        raise SystemExit(f"[differential] cannot import eiger2 with {python}:\n"
                         f"{result.stderr}")
    return json.loads(result.stdout.strip().splitlines()[-1])


def candidate_help(python: str, pythonpath: str | None, cwd: Path) -> str:
    result = subprocess.run(
        [python, "-m", "eiger2.cli", "call", "--help"], capture_output=True,
        text=True, cwd=cwd, env=clean_environment("1", pythonpath),
    )
    return result.stdout


def run_eiger(python: str, args: list[str], out: Path, *, chunk_rows: int | None,
              blas_threads: str, pythonpath: str | None, cwd: Path,
              blocks: dict[str, int] | None = None,
              numba_threads: str = "follow") -> dict:
    """Run ``eiger2 call``; ``blocks`` maps driver options (``finite-block-rows``,
    ``scan-block-rows``, ...) to the internal block sizes they force."""

    out.parent.mkdir(parents=True, exist_ok=True)
    forced = []
    if chunk_rows is not None:
        forced += ["--chunk-rows", str(chunk_rows)]
    for option, value in (blocks or {}).items():
        forced += [f"--{option}", str(value)]
    if not forced:
        command = [python, "-m", "eiger2.cli", "call", *args, "--out", str(out)]
    else:
        command = [python, str(HERE / "differential_driver.py"), *forced,
                   "--", "call", *args, "--out", str(out)]
    started = time.perf_counter()
    result = subprocess.run(command, capture_output=True, text=True, cwd=cwd,
                            env=clean_environment(blas_threads, pythonpath,
                                                  numba_threads))
    (out.parent / f"{out.name}.stdout").write_text(result.stdout)
    (out.parent / f"{out.name}.stderr").write_text(result.stderr)
    return {"exit": result.returncode, "seconds": time.perf_counter() - started,
            "stderr_tail": result.stderr.strip().splitlines()[-3:]}


def convert_inputs(cases, options, data_dir: Path, runs_dir: Path,
                   help_text: str) -> None:
    """Run the candidate's ``eiger2 convert`` once for every ``.npy`` case input."""

    done: set[Path] = set()
    for case in cases:
        if case.convert is None or any(o not in help_text for o in case.requires):
            continue
        directory = cases_module.converted_dir(case, data_dir)
        if directory in done:
            continue
        done.add(directory)
        directory.mkdir(parents=True, exist_ok=True)
        command = [options.candidate_python, "-m", "eiger2.cli", "convert",
                   *cases_module.input_args(case, data_dir), *case.convert,
                   "--out", str(directory / "betas.npy"), "--force"]
        result = subprocess.run(command, capture_output=True, text=True,
                                cwd=runs_dir,
                                env=clean_environment("1",
                                                      options.candidate_pythonpath))
        (directory / "convert.log").write_text(result.stdout + result.stderr)
        state = "ok" if result.returncode == 0 else f"FAILED ({result.returncode})"
        print(f"[differential] convert {case.dataset}/{directory.name}: {state}",
              flush=True)


def run_case(case, blas: str, options, data_dir: Path, runs_dir: Path,
             help_text: str) -> dict:
    record = {"case": case.name, "group": case.group, "blas_threads": blas}
    missing = [opt for opt in case.requires if opt not in help_text]
    if missing:
        record.update(outcome="SKIPPED",
                      detail=f"candidate has no {', '.join(missing)}")
        return record
    base = runs_dir / f"blas-{blas}" / case.name
    if case.convert is not None and not cases_module.converted_dir(
            case, data_dir).joinpath("betas.convert.json").is_file():
        record.update(outcome="ERROR", detail="eiger2 convert failed for this "
                      "case's inputs (see the conversion log)")
        return record
    inputs = cases_module.input_args(case, data_dir)
    cand_inputs = cases_module.candidate_input_args(case, data_dir)
    common = {"chunk_rows": case.chunk_rows, "blas_threads": blas,
              "cwd": runs_dir, "blocks": case.forced_blocks(),
              "numba_threads": options.numba_threads}
    override = options.fdr_replicates_override
    ref_args = _override_b(case.args, override)
    ref = run_eiger(options.reference_python, inputs + ref_args,
                    base / "reference", pythonpath=None, **common)
    extra = options.candidate_extra_args.split() if options.candidate_extra_args else []
    cand_args = _override_b(case.cand_args(), override) + extra
    cand = run_eiger(options.candidate_python, cand_inputs + cand_args,
                     base / "candidate", pythonpath=options.candidate_pythonpath,
                     **common)
    record["seconds"] = round(ref["seconds"] + cand["seconds"], 2)
    record["reference_args"] = ref_args
    record["candidate_args"] = cand_args
    if ref["exit"] != 0 or cand["exit"] != 0:
        record.update(outcome="ERROR" if ref["exit"] == cand["exit"] else "DIFFERENT",
                      detail=f"exit codes: reference {ref['exit']}, candidate "
                             f"{cand['exit']}; reference stderr "
                             f"{ref['stderr_tail']}; candidate stderr "
                             f"{cand['stderr_tail']}")
        return record
    status = json.loads((base / "reference" / "run_manifest.json").read_text())[
        "status"]
    record["status"] = status
    differences = compare_runs.compare_runs(
        base / "reference", base / "candidate",
        converted_inputs=case.convert is not None,
    )
    if case.expect_status and status != case.expect_status:
        differences = [f"case invalid: reference status {status!r}, case expects "
                       f"{case.expect_status!r}", *differences]
        record["outcome"] = "INVALID"
    else:
        record["outcome"] = "IDENTICAL" if not differences else "DIFFERENT"
    if options.check_fast_paths:
        manifest = json.loads((base / "candidate" / "run_manifest.json").read_text())
        record["fast_paths"] = (manifest.get("reproducibility") or {}).get(
            "fast_paths")
        problems = fast_path_problems(manifest)
        if problems and record["outcome"] == "IDENTICAL":
            record["outcome"] = "NOT_FAST"
        differences = [*differences, *(f"fast path: {p}" for p in problems)]
    if options.check_threads is not None:
        manifest = json.loads((base / "candidate" / "run_manifest.json").read_text())
        problems = thread_problems(manifest, options.check_threads)
        record["threads"] = ((manifest.get("reproducibility") or {}).get(
            "fast_paths") or {}).get("threads")
        if problems and record["outcome"] == "IDENTICAL":
            record["outcome"] = "NOT_THREADED"
        differences = [*differences, *(f"threads: {p}" for p in problems)]
    if options.check_workers is not None:
        manifest = json.loads((base / "candidate" / "run_manifest.json").read_text())
        problems = worker_problems(manifest, options.check_workers)
        resolved = (manifest.get("execution") or {}).get("resolved") or {}
        record["workers"] = {k: resolved.get(k) for k in
                             ("workers", "permutation_runner", "worker_run")}
        if problems and record["outcome"] == "IDENTICAL":
            record["outcome"] = "NOT_WORKERS"
        differences = [*differences, *(f"workers: {p}" for p in problems)]
    record["differences"] = differences
    return record


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--reference-python", required=True,
                        help="interpreter with the reference EIGER (v2.2.0 from "
                             "its tag) installed")
    parser.add_argument("--candidate-python", default=sys.executable,
                        help="interpreter that imports the checkout (default: "
                             "this one)")
    parser.add_argument("--candidate-pythonpath", default=None,
                        help="PYTHONPATH for the candidate only, e.g. "
                             "<checkout>/Python when it is not installed")
    parser.add_argument("--candidate-source", type=Path,
                        default=HERE.parent / "Python",
                        help="the candidate's eiger2 must be imported from here "
                             "(default: this checkout's Python/)")
    parser.add_argument("--work", type=Path, default=None,
                        help="working directory (default: a new temporary one, "
                             "kept for inspection)")
    parser.add_argument("--blas-threads", default="1,unset",
                        help="comma-separated BLAS thread settings to run every "
                             "case under: integers or 'unset' (default 1,unset)")
    parser.add_argument("--cases", nargs="*", default=None,
                        help="run only cases matching these glob patterns")
    parser.add_argument("--jobs", type=int, default=1,
                        help="cases run concurrently (default 1)")
    parser.add_argument("--fail-on-skip", action="store_true",
                        help="a skipped case fails the run")
    parser.add_argument("--candidate-extra-args", default="",
                        help="options appended to every candidate run, e.g. "
                             "'--fast-paths require'")
    parser.add_argument("--check-fast-paths", action="store_true",
                        help="fail a case whose candidate did not run every "
                             "compiled kernel its mode needs")
    parser.add_argument("--numba-threads", default="follow",
                        help="NUMBA_NUM_THREADS for both interpreters: an "
                             "integer, 'unset', or 'follow' (default: as "
                             "--blas-threads)")
    parser.add_argument("--check-threads", type=int, default=None, metavar="N",
                        help="fail a case whose candidate did not request N "
                             "threads or did not run its pair kernel threaded")
    parser.add_argument("--check-workers", type=int, default=None, metavar="N",
                        help="fail a case whose candidate did not run its "
                             "permutations on min(N, B) worker processes")
    parser.add_argument("--fdr-replicates-override", type=int, default=None,
                        metavar="B",
                        help="replace --fdr-replicates in every case that sets "
                             "it, for both the reference and the candidate")
    parser.add_argument("--allow-environment-mismatch", action="store_true",
                        help="do not require identical dependency versions")
    options = parser.parse_args(argv)

    work = options.work or Path(tempfile.mkdtemp(prefix="eiger-differential-"))
    work.mkdir(parents=True, exist_ok=True)
    data_dir, runs_dir = work / "data", work / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)

    ref_info = probe(options.reference_python, None, runs_dir)
    cand_info = probe(options.candidate_python, options.candidate_pythonpath,
                      runs_dir)
    print(f"[differential] reference: eiger {ref_info['eiger2_version']} from "
          f"{ref_info['eiger2_file']}")
    print(f"[differential] candidate: eiger {cand_info['eiger2_version']} from "
          f"{cand_info['eiger2_file']}")
    source = options.candidate_source.resolve()
    if not Path(cand_info["eiger2_file"]).resolve().is_relative_to(source):
        raise SystemExit(f"[differential] the candidate imports eiger2 from "
                         f"{cand_info['eiger2_file']}, not from {source}")
    if Path(ref_info["eiger2_file"]).resolve().is_relative_to(source):
        raise SystemExit("[differential] the reference imports eiger2 from the "
                         "checkout; install the reference from its tag")
    mismatched = [k for k in SAME_ENVIRONMENT if ref_info[k] != cand_info[k]]
    environment = {k: ref_info[k] for k in SAME_ENVIRONMENT}
    print(f"[differential] environment: {environment}")
    if mismatched:
        message = ("[differential] the two interpreters differ in "
                   + ", ".join(f"{k} ({ref_info[k]} vs {cand_info[k]})"
                               for k in mismatched))
        if not options.allow_environment_mismatch:
            raise SystemExit(message + "; identity is defined within one "
                             "environment only")
        print(message + " (allowed)")

    cases_module.write_datasets(data_dir)
    selected = [c for c in cases_module.CASES
                if not options.cases
                or any(fnmatch.fnmatch(c.name, p) for p in options.cases)]
    if not selected:
        raise SystemExit("[differential] no case matches --cases")
    help_text = candidate_help(options.candidate_python,
                               options.candidate_pythonpath, runs_dir)
    convert_inputs(selected, options, data_dir, runs_dir, help_text)
    settings = [s.strip() for s in options.blas_threads.split(",") if s.strip()]
    jobs = [(case, blas) for blas in settings for case in selected]
    print(f"[differential] {len(selected)} cases x BLAS threads {settings}; "
          f"work directory {work}")

    started = time.perf_counter()

    def one(job):
        case, blas = job
        record = run_case(case, blas, options, data_dir, runs_dir, help_text)
        line = (f"[differential] {record['outcome']:9s} blas={blas:5s} "
                f"{case.name:34s} {record.get('status', '') or '':15s} "
                f"{record.get('seconds', '')}")
        print(line, flush=True)
        for difference in (record.get("differences") or [])[:10]:
            print(f"    {difference}", flush=True)
        if record.get("detail"):
            print(f"    {record['detail']}", flush=True)
        return record

    with ThreadPoolExecutor(max_workers=max(1, options.jobs)) as pool:
        records = list(pool.map(one, jobs))

    counts: dict[str, int] = {}
    for record in records:
        counts[record["outcome"]] = counts.get(record["outcome"], 0) + 1
    summary = {"environment": environment, "reference": ref_info,
               "candidate": cand_info, "counts": counts, "records": records,
               "seconds": round(time.perf_counter() - started, 1)}
    (work / "differential_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"[differential] {counts} in {summary['seconds']} s; summary in "
          f"{work / 'differential_summary.json'}")
    failed = any(r["outcome"] not in ("IDENTICAL", "SKIPPED") for r in records)
    if options.fail_on_skip and counts.get("SKIPPED"):
        failed = True
    print("[differential] " + ("FAILED" if failed else "PASSED"))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
