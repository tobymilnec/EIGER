"""--legacy never drifts (P1 design spec, fail-safe 10).

Re-runs the checkout on every (dataset, variant) of the frozen golden set made
with EIGER v2.2.0 on this platform (``tests/fixtures/legacy_golden/<platform>``,
written by ``tools/legacy_golden.py generate``) and compares ``regions.csv``,
``discoveries.csv``, ``permutations.csv`` and the exit code byte for byte.

The golden files are FROZEN: nobody regenerates them to make this test pass.
A failure is a stop for the author, whatever the cause.

The chr21 n = 100, B = 3 part needs the CPGEA pilot and the frozen benchmark
driver; it runs when ``EIGER_LEGACY_CHR21`` names the pilot input folder
(``.../tool_inputs/pilot100__chr21``) and ``EIGER_CPGEA_DRIVER`` the driver.
"""

from __future__ import annotations

import concurrent.futures as cf
import hashlib
import io
import json
import os
import subprocess
import sys
import tempfile
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import legacy_golden as lg  # noqa: E402

GOLDEN = lg.golden_dir()
pytestmark = pytest.mark.skipif(
    not GOLDEN.exists(),
    reason=f"no legacy golden set for platform {lg.platform_key()} "
    "(generated at P1 M0 / H0)",
)


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


@pytest.fixture(scope="module")
def candidate_runs():
    """Run every golden case with the checkout once (in parallel)."""
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        data = lg.write_data(tmp)
        runs = tmp / "runs"
        runs.mkdir()
        pythonpath = str(ROOT / "Python")

        def job(dv):
            d, v = dv
            return f"{d}__{v}", lg.run_one(
                sys.executable,
                data,
                d,
                lg.VARIANTS[v][1],
                runs / f"{d}__{v}",
                pythonpath,
            )

        with cf.ThreadPoolExecutor(min(8, os.cpu_count() or 1)) as ex:
            codes = dict(ex.map(job, lg.cases()))
        yield runs, codes


def test_golden_set_is_intact():
    """The frozen files still hash to their SHA256SUMS (nobody edited them)."""
    for line in (GOLDEN / "SHA256SUMS").read_text().splitlines():
        h, name = line.split("  ", 1)
        assert _sha(GOLDEN / name) == h, f"golden file changed: {name}"
    assert len(json.loads((GOLDEN / "exit_codes.json").read_text())) == len(lg.cases())


def test_legacy_identical_to_v220_golden(candidate_runs):
    runs, codes = candidate_runs
    expected = json.loads((GOLDEN / "exit_codes.json").read_text())
    diffs = []
    for d, v in lg.cases():
        name = f"{d}__{v}"
        if codes[name] != expected[name]:
            diffs.append(f"{name}: exit {codes[name]} != golden {expected[name]}")
            continue
        for f in lg.FILES:
            g, c = GOLDEN / name / f, runs / name / f
            if g.exists() != c.exists():
                diffs.append(
                    f"{name}/{f}: present golden={g.exists()} candidate={c.exists()}"
                )
            elif g.exists() and g.read_bytes() != c.read_bytes():
                diffs.append(f"{name}/{f}: bytes differ")
    assert not diffs, "LEGACY DRIFT (stop for the author):\n" + "\n".join(diffs)


def test_legacy_and_mode_adj_parse_identically_without_notes():
    from eiger2 import cli

    parser = cli.build_parser()
    base = ["call", "--betas", "b.tsv", "--locations", "l.tsv", "--out", "o"]
    configs = []
    for extra in (["--legacy"], ["--mode", "adj"]):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            args = parser.parse_args(base + extra)
            configs.append(cli._config_from_args(args))
        assert out.getvalue() == "" and err.getvalue() == "", (
            extra,
            out.getvalue(),
            err.getvalue(),
        )
    assert configs[0] == configs[1]


CHR21 = os.environ.get("EIGER_LEGACY_CHR21")
DRIVER = os.environ.get("EIGER_CPGEA_DRIVER")
CHR21_SUMS = GOLDEN / "chr21_n100_B3.sha256"
#: same profile as the M0 references (RELEASE_SPECS/validation_m4/run_pair.sh, arm adj)
CHR21_BASE = (
    "--fdr-replicates",
    "3",
    "--target-fdr",
    "0.05",
    "--random-seed",
    "1",
    "--permutation-seed",
    "1",
    "--min-cpgs",
    "4",
    "--max-cpg-gap-bp",
    "300",
    "--axis-annotations",
    "descriptive",
    "--scan-mode",
    "chromosome",
    "--storage-dtype",
    "float64",
)
CHR21_VARIANTS = {
    "legacy": (
        "--legacy",
        "--cov-threshold",
        "0.01",
        "--mask-mode",
        "values-with-mask",
    ),
    "mode_adj": (
        "--mode",
        "adj",
        "--cov-threshold",
        "0.01",
        "--mask-mode",
        "values-with-mask",
    ),
    "no_impute": (
        "--legacy",
        "--cov-threshold",
        "0.01",
        "--mask-mode",
        "values-with-mask",
        "--no-impute",
    ),
    "cov_0.02": (
        "--legacy",
        "--cov-threshold",
        "0.02",
        "--mask-mode",
        "values-with-mask",
    ),
    "mask_fixed": ("--legacy", "--cov-threshold", "0.01", "--mask-mode", "mask-fixed"),
}


@pytest.mark.skipif(
    not (CHR21 and DRIVER and CHR21_SUMS.exists()),
    reason="set EIGER_LEGACY_CHR21 and EIGER_CPGEA_DRIVER "
    "(and generate the chr21 sums at M0)",
)
@pytest.mark.parametrize("variant", list(CHR21_VARIANTS))
def test_legacy_chr21_identical_to_v220_golden(variant, tmp_path):
    sums = dict(
        reversed(line.split("  ", 1))
        for line in CHR21_SUMS.read_text().splitlines()
        if line.strip()
    )
    out = tmp_path / "native"
    cmd = [
        sys.executable,
        DRIVER,
        "--samples-tsv",
        f"{CHR21}/samples.tsv",
        "--",
        "call",
        "--betas",
        f"{CHR21}/eiger_betas.npy",
        "--locations",
        f"{CHR21}/eiger_locations.tsv",
        "--out",
        str(out),
        *CHR21_BASE,
        *CHR21_VARIANTS[variant],
    ]
    r = subprocess.run(
        cmd, capture_output=True, text=True, env=lg.clean_env(str(ROOT / "Python"))
    )
    assert r.returncode == 0, r.stderr[-2000:]
    for f in lg.FILES:
        assert _sha(out / f) == sums[f"{variant}/{f}"], (
            f"LEGACY DRIFT chr21 {variant}/{f} (stop for the author)"
        )
