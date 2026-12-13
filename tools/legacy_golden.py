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

Axis columns on Linux (author decision 2026-12-13, A1/Q1 option b). Since the
P1 M6 fix (Path T) the axis loadings of a large matrix are computed in row
blocks. On Linux x86-64 (OpenBLAS) blocks can differ from v2.2.0's one call in
the last bits. On the platforms in ``AXIS_BOUNDED_PLATFORMS`` the lock therefore
compares the ``axis_*`` columns of ``regions.csv`` and ``discoveries.csv``, and
the manifest's axis block, within the Path T bound (``AXIS_RELATIVE_BOUND`` x
the largest magnitude in the compared column or list), and every other byte
exactly (``compare_csv_axis_bounded``, ``compare_axis_block``). A text or
integer change in an axis field (a kept/deflated verdict flip) is never within
the bound. ``generate`` also stores each case's v2.2.0 axis block
(``axis_block.json``); the macOS arm64 set predates that and stays byte for
byte.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import json
import math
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
#: Platforms whose lock compares the ``axis_*`` columns and the manifest's axis
#: block within the Path T bound, and every other byte exactly (author decision
#: 2026-12-13, A1/Q1 option b). macOS arm64 is not listed: its golden set still
#: matches byte for byte, so its lock stays byte for byte.
AXIS_BOUNDED_PLATFORMS = frozenset({"linux-x86_64"})
#: The Path T bound, ``eiger2.core.LOADING_BLOCKED_BOUND``: a value may differ by
#: at most this times the largest magnitude in its column (CSV) or list (axis
#: block). Kept here as a literal so the tool needs no ``eiger2`` import; a test
#: asserts the two are equal.
AXIS_RELATIVE_BOUND = 1e-12
#: v2.2.0's manifest ``axis`` block of each case, stored by ``generate``.
AXIS_BLOCK = "axis_block.json"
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


def axis_bounded(key: str | None = None) -> bool:
    """Does this platform's lock compare axis fields within the bound?"""
    return (key or platform_key()) in AXIS_BOUNDED_PLATFORMS


def _csv_fields(line: bytes) -> list[bytes]:
    """The raw fields of one CSV line (double quotes respected, bytes kept)."""
    fields, start, quoted = [], 0, False
    for i, ch in enumerate(line):
        if ch == 0x22:  # "
            quoted = not quoted
        elif ch == 0x2C and not quoted:  # ,
            fields.append(line[start:i])
            start = i + 1
    fields.append(line[start:])
    return fields


def _number(field: bytes) -> float | None:
    try:
        return float(field)
    except ValueError:
        return None


def compare_csv_axis_bounded(
    golden: bytes, candidate: bytes, bound: float = AXIS_RELATIVE_BOUND
) -> list[str]:
    """Problems of ``candidate`` against ``golden`` with the axis bound.

    Every byte outside the ``axis_*`` fields must be equal: the header, the
    line endings, the number of lines and fields, and every non-axis field. An
    ``axis_*`` field that differs must be a finite number on both sides, within
    ``bound`` x the largest finite magnitude of that column in ``golden``. A
    text, missing or non-finite value that differs (``NA``, a status, a
    verdict) is a problem. Returns an empty list when the files agree.
    """
    if golden == candidate:
        return []
    g_lines, c_lines = golden.split(b"\n"), candidate.split(b"\n")
    if len(g_lines) != len(c_lines):
        return [f"{len(c_lines)} lines, golden {len(g_lines)}"]
    if g_lines[0] != c_lines[0]:
        return ["header differs"]
    names = [f.decode("utf-8", "replace") for f in _csv_fields(g_lines[0])]
    axis = {i for i, n in enumerate(names) if n.strip('"').startswith("axis_")}
    scale = dict.fromkeys(axis, 0.0)
    for line in g_lines[1:]:
        fields = _csv_fields(line)
        for i in axis:
            v = _number(fields[i]) if i < len(fields) else None
            if v is not None and math.isfinite(v):
                scale[i] = max(scale[i], abs(v))
    problems = []
    for k, (g, c) in enumerate(zip(g_lines, c_lines, strict=True), start=1):
        if g == c:
            continue
        gf, cf = _csv_fields(g), _csv_fields(c)
        if len(gf) != len(cf) or len(gf) != len(names):
            problems.append(f"line {k}: {len(cf)} fields, golden {len(gf)}")
            continue
        for i, (a, b) in enumerate(zip(gf, cf, strict=True)):
            if a == b:
                continue
            where = f"line {k} {names[i]}"
            if i not in axis:
                problems.append(f"{where}: {b!r} != golden {a!r} (exact column)")
                continue
            x, y = _number(a), _number(b)
            if x is None or y is None or not (math.isfinite(x) and math.isfinite(y)):
                problems.append(f"{where}: {b!r} != golden {a!r} (not a number "
                                "within the bound: a status or verdict change)")
            elif abs(x - y) > bound * scale[i]:
                problems.append(f"{where}: |{y!r} - {x!r}| = {abs(x - y):.3g} > "
                                f"{bound:g} x max|column| {scale[i]:.6g}")
    return problems


def _is_number(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def compare_axis_block(
    golden, candidate, bounded: bool, bound: float = AXIS_RELATIVE_BOUND
) -> list[str]:
    """Problems of a manifest ``axis`` block against v2.2.0's.

    Byte-for-byte platforms (``bounded`` False) need equal JSON values. With
    ``bounded``, keys, list lengths, text, booleans and integers must still be
    equal, and a float may differ by at most ``bound`` x the largest magnitude
    of the list it is in (or its own magnitude, outside a list).
    """
    if not bounded:
        return [] if golden == candidate else ["axis block differs"]
    problems: list[str] = []

    def walk(g, c, path, scale):
        if isinstance(g, dict) and isinstance(c, dict):
            if sorted(g) != sorted(c):
                problems.append(
                    f"{path or '.'}: keys {sorted(c)} != golden {sorted(g)}")
                return
            for k in g:
                walk(g[k], c[k], f"{path}.{k}", None)
        elif isinstance(g, list) and isinstance(c, list):
            if len(g) != len(c):
                problems.append(f"{path}: {len(c)} items, golden {len(g)}")
                return
            nums = [abs(v) for v in g if _is_number(v) and math.isfinite(v)]
            s = max(nums, default=0.0)
            for i, (a, b) in enumerate(zip(g, c, strict=True)):
                walk(a, b, f"{path}[{i}]", s)
        elif (_is_number(g) and _is_number(c)
              and (isinstance(g, float) or isinstance(c, float))):
            s = abs(g) if scale is None else scale
            if g != c and not (math.isfinite(g) and math.isfinite(c)
                               and abs(g - c) <= bound * s):
                problems.append(f"{path}: {c!r} != golden {g!r} (bound {bound:g} "
                                f"x {s:.6g})")
        elif type(g) is not type(c) or g != c:
            problems.append(f"{path}: {c!r} != golden {g!r}")

    walk(golden, candidate, "", None)
    return problems


def compare_case(
    golden_case: Path, candidate_case: Path, bounded: bool,
    manifest: dict | None = None,
) -> list[str]:
    """Problems of one candidate run folder against its golden folder.

    ``FILES`` must be present in both or neither. ``permutations.csv`` is
    always compared byte for byte; ``regions.csv`` and ``discoveries.csv``
    byte for byte unless ``bounded``, then with ``compare_csv_axis_bounded``.
    When the golden folder holds ``AXIS_BLOCK`` and ``manifest`` is given,
    the manifest's ``axis`` block is compared with ``compare_axis_block``.
    """
    problems = []
    for f in FILES:
        g, c = golden_case / f, candidate_case / f
        if g.exists() != c.exists():
            problems.append(f"{f}: present golden={g.exists()} candidate={c.exists()}")
            continue
        if not g.exists():
            continue
        gb, cb = g.read_bytes(), c.read_bytes()
        if gb == cb:
            continue
        if bounded and f != "permutations.csv":
            problems += [f"{f}: {p}" for p in compare_csv_axis_bounded(gb, cb)]
        else:
            problems.append(f"{f}: bytes differ")
    block = golden_case / AXIS_BLOCK
    if manifest is not None and block.exists():
        problems += [f"axis block: {p}" for p in compare_axis_block(
            json.loads(block.read_text()), manifest.get("axis"), bounded)]
    return problems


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
            manifest = runs / name / "run_manifest.json"
            if manifest.exists():
                block = json.loads(manifest.read_text()).get("axis")
                if block is not None:
                    dst.joinpath(AXIS_BLOCK).write_text(
                        json.dumps(block, indent=1, sort_keys=True) + "\n")
                    sums.append(f"{sha256(dst / AXIS_BLOCK)}  {name}/{AXIS_BLOCK}")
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
