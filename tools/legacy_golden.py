#!/usr/bin/env python3
"""The ``--legacy`` golden set (P1 design spec, fail-safe 10).

``--legacy`` reproduces a published paper and must never drift. This script
GENERATES the golden outputs once per platform, with EIGER v2.2.0 (the
reference install), and is also the library that ``tests/test_legacy_lock.py``
uses to re-run the checkout and compare byte for byte.

    python tools/legacy_golden.py generate --reference-python REF/bin/python \\
        [--out tests/fixtures/legacy_golden/<platform>] [--jobs 8]

The golden files are FROZEN. Never regenerate them to make a test pass: a
failure of test_legacy_lock is a stop for the author, whatever the cause.
``generate`` refuses to write into an existing directory.

Datasets: at generation, every dataset of ``tools/differential_cases.py`` (tsv
inputs). After that the golden set describes itself: the (dataset, variant)
cases are the keys of its own ``exit_codes.json``, and ``INPUTS.sha256`` holds
the SHA-256 of every input file (``<dataset>/betas.tsv``, ``<dataset>/cpgs.tsv``)
that ``differential_cases.write_datasets`` wrote for those datasets. Adding a
dataset to ``differential_cases.py`` therefore never changes the lock, and a
change to an existing dataset's generator fails as "fixture inputs changed",
not as legacy drift. ``generate`` writes ``INPUTS.sha256``; for a golden set
made before it existed (darwin-arm64, P1 M0) it is added once with

    python tools/legacy_golden.py write-inputs [--golden DIR]

which writes only ``INPUTS.sha256`` and refuses if that file exists.
Variants (v2.2.0 has no ``--mode``; the golden for ``mode_adj`` is v2.2.0
``--legacy``, and the checkout is run with ``--mode adj``):

    legacy          --legacy
    mode_adj        --mode adj               (golden: --legacy)
    no_impute       --legacy --no-impute
    cov_0.02        --legacy --cov-threshold 0.02
    mask_fixed      --legacy --mask-mode mask-fixed

all with ``--fdr-replicates 3`` and the default seeds. Compared files:
``regions.csv``, ``discoveries.csv``, ``permutations.csv`` and the exit code.

The chr21 n = 100, B = 3 part of the golden set is generated outside the repo
(``EIGER_benchmarks/04_paper1/references/legacy_golden_chr21/``); only its
SHA-256 sums are stored here (``chr21_n100_B3.sha256``).
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import json
import os
import platform
import subprocess
import sys
import tempfile
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parent
sys.path.insert(0, str(TOOLS))
import differential_cases as dc  # noqa: E402

B = ("--fdr-replicates", "3")
FILES = ("regions.csv", "discoveries.csv", "permutations.csv")
#: input files of each dataset hashed into INPUTS.sha256
INPUT_FILES = ("betas.tsv", "cpgs.tsv")
INPUTS_SUMS = "INPUTS.sha256"
#: variant -> (golden args for v2.2.0, args for the checkout)
VARIANTS: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "legacy": (("--legacy",), ("--legacy",)),
    "mode_adj": (("--legacy",), ("--mode", "adj")),
    "no_impute": (("--legacy", "--no-impute"), ("--legacy", "--no-impute")),
    "cov_0.02": (
        ("--legacy", "--cov-threshold", "0.02"),
        ("--legacy", "--cov-threshold", "0.02"),
    ),
    "mask_fixed": (
        ("--legacy", "--mask-mode", "mask-fixed"),
        ("--legacy", "--mask-mode", "mask-fixed"),
    ),
}
THREAD_VARIABLES = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "NUMBA_NUM_THREADS",
)


def platform_key() -> str:
    m = platform.machine().lower()
    return f"{sys.platform}-{'arm64' if m in ('arm64', 'aarch64') else m}"


def golden_dir(key: str | None = None) -> Path:
    return ROOT / "tests" / "fixtures" / "legacy_golden" / (key or platform_key())


def clean_env(
    pythonpath: str | None = None, extra: dict | None = None
) -> dict[str, str]:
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
    env.update(dict.fromkeys(THREAD_VARIABLES, "1"))
    for k in ("NUMBA_CACHE_DIR",):
        if k in os.environ:
            env[k] = os.environ[k]
    if pythonpath:
        env["PYTHONPATH"] = pythonpath
    env.update(extra or {})
    return env


def cases() -> list[tuple[str, str]]:
    """(dataset, variant) pairs to GENERATE a new golden set, in a fixed order.

    Only ``generate`` uses this. The lock test uses ``golden_cases``.
    """
    return [(d, v) for d in dc.DATASETS for v in VARIANTS]


def golden_cases(golden: Path) -> list[tuple[str, str]]:
    """(dataset, variant) pairs recorded in the golden set's ``exit_codes.json``."""
    out = []
    for name in json.loads((golden / "exit_codes.json").read_text()):
        d, sep, v = name.rpartition("__")
        if not sep or not d or v not in VARIANTS:
            raise ValueError(f"unknown golden case name {name!r} in {golden}")
        out.append((d, v))
    return out


def golden_datasets(golden: Path) -> list[str]:
    """Datasets of the golden set, in first-appearance order."""
    return list(dict.fromkeys(d for d, _ in golden_cases(golden)))


def run_one(
    python: str,
    data: Path,
    dataset: str,
    args,
    out: Path,
    pythonpath=None,
    extra_env=None,
) -> int:
    inputs = [
        "--betas",
        str(data / dataset / "betas.tsv"),
        "--locations",
        str(data / dataset / "cpgs.tsv"),
    ]
    cmd = [
        python,
        str(TOOLS / "differential_driver.py"),
        "--",
        "call",
        *inputs,
        "--out",
        str(out),
        *B,
        *args,
    ]
    r = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        env=clean_env(pythonpath, extra_env),
        cwd=str(out.parent),
    )
    (out.parent / f"{out.name}.stderr").write_text(r.stderr)
    return r.returncode


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def write_data(tmp: Path, names: list[str] | None = None) -> Path:
    """Write the input datasets under ``tmp/data``.

    ``names`` given: write exactly those datasets (it must not be empty, since
    ``write_datasets`` treats an empty list as "all").
    """
    data = tmp / "data"
    if names is not None:
        if not names:
            raise ValueError("write_data: empty dataset list")
        dc.write_datasets(data, list(names))
    else:
        dc.write_datasets(data)
    return data


def input_sums(data: Path, names: list[str]) -> list[str]:
    """``"<sha256>  <dataset>/<file>"`` lines for every input file of ``names``."""
    return [
        f"{sha256(data / d / f)}  {d}/{f}" for d in sorted(names) for f in INPUT_FILES
    ]


def check_inputs(golden: Path, data: Path) -> list[str]:
    """Differences between the regenerated inputs in ``data`` and INPUTS.sha256.

    An empty list means the inputs are the ones the golden set was made from.
    """
    sums_file = golden / INPUTS_SUMS
    if not sums_file.exists():
        return [f"{sums_file} is missing"]
    expected = dict(
        reversed(line.split("  ", 1))
        for line in sums_file.read_text().splitlines()
        if line.strip()
    )
    want = {f"{d}/{f}" for d in golden_datasets(golden) for f in INPUT_FILES}
    problems = []
    if set(expected) != want:
        problems.append(
            f"{INPUTS_SUMS} lists {sorted(set(expected) ^ want)} "
            "not matching the golden datasets"
        )
    for rel, h in sorted(expected.items()):
        p = data / rel
        if not p.exists():
            problems.append(f"{rel}: not regenerated")
        elif sha256(p) != h:
            problems.append(f"{rel}: sha256 {sha256(p)} != {h}")
    return problems


def write_inputs(golden: Path) -> int:
    """Add INPUTS.sha256 to an EXISTING golden set. Touches no other file."""
    target = golden / INPUTS_SUMS
    if not (golden / "exit_codes.json").exists():
        raise SystemExit(f"{golden} is not a golden set (no exit_codes.json)")
    if target.exists():
        raise SystemExit(f"{target} exists: it is frozen and is never rewritten")
    names = golden_datasets(golden)
    with tempfile.TemporaryDirectory() as t:
        data = write_data(Path(t), names)
        lines = input_sums(data, names)
    with open(target, "x") as fh:  # "x": never overwrite
        fh.write("\n".join(lines) + "\n")
    print(f"wrote {target}: {len(lines)} input files of {len(names)} datasets")
    return 0


def generate(reference_python: str, out: Path, jobs: int) -> int:
    if out.exists():
        raise SystemExit(
            f"{out} exists: golden files are frozen and are never regenerated"
        )
    probe = subprocess.run(
        [
            reference_python,
            "-c",
            "import eiger2,numpy,sys;print(eiger2.__version__,"
            "numpy.__version__,sys.version.split()[0])",
        ],
        capture_output=True,
        text=True,
        env=clean_env(),
    )
    ver = probe.stdout.split()
    if probe.returncode != 0 or not ver or ver[0] != "2.2.0":
        raise SystemExit(f"reference is not EIGER 2.2.0: {probe.stdout}{probe.stderr}")
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        names = list(dict.fromkeys(d for d, _ in cases()))
        data = write_data(tmp, names)
        runs = tmp / "runs"
        runs.mkdir()

        def job(dv):
            d, v = dv
            rc = run_one(reference_python, data, d, VARIANTS[v][0], runs / f"{d}__{v}")
            return d, v, rc

        with cf.ThreadPoolExecutor(jobs) as ex:
            results = list(ex.map(job, cases()))
        out.mkdir(parents=True)
        sums, status = [], {}
        for d, v, rc in results:
            name = f"{d}__{v}"
            status[name] = rc
            dst = out / name
            dst.mkdir()
            for f in FILES:
                src = runs / name / f
                if src.exists():
                    dst.joinpath(f).write_bytes(src.read_bytes())
                    sums.append(f"{sha256(dst / f)}  {name}/{f}")
        (out / "exit_codes.json").write_text(
            json.dumps(status, indent=1, sort_keys=True) + "\n"
        )
        (out / "SHA256SUMS").write_text("\n".join(sums) + "\n")
        (out / INPUTS_SUMS).write_text("\n".join(input_sums(data, names)) + "\n")
        (out / "GENERATED.json").write_text(
            json.dumps(
                {
                    "reference": {
                        "eiger": ver[0],
                        "numpy": ver[1],
                        "python": ver[2],
                        "interpreter": reference_python,
                    },
                    "platform": platform_key(),
                    "fdr_replicates": 3,
                    "variants": {k: list(v[0]) for k, v in VARIANTS.items()},
                    "datasets": list(dc.DATASETS),
                    "frozen": "never regenerate; see tools/legacy_golden.py",
                },
                indent=1,
            )
            + "\n"
        )
    bad = {k: v for k, v in status.items() if v != 0}
    print(f"wrote {len(status)} golden runs to {out}; non-zero exit: {bad or 'none'}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generate")
    g.add_argument("--reference-python", required=True)
    g.add_argument("--out", type=Path, default=None)
    g.add_argument("--jobs", type=int, default=8)
    w = sub.add_parser(
        "write-inputs",
        help=f"add {INPUTS_SUMS} to an existing golden set (refuses if present)",
    )
    w.add_argument("--golden", type=Path, default=None)
    a = ap.parse_args(argv)
    if a.cmd == "write-inputs":
        return write_inputs(a.golden or golden_dir())
    return generate(a.reference_python, a.out or golden_dir(), a.jobs)


if __name__ == "__main__":
    raise SystemExit(main())
