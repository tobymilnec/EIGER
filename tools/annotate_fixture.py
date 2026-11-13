#!/usr/bin/env python3
"""Build the annotate reproduction fixture (release spec V3-18, level 1).

    python tools/annotate_fixture.py --cpgbench-code DIR --cpgbench-python PY \\
        --out tests/fixtures/annotate_cpgea_like

The benchmark's held-out association analysis (``cpgbench.analysis
association``, the source of the post-hoc effect-filter result) is run,
unmodified, on a small CPGEA-like extract, and its per-region output becomes
the expected values that ``eiger2 annotate`` must reproduce in two-stage mode.

The extract is synthetic, because the CPGEA store is not distributable: chr21,
``N_ROWS`` CpGs, 20 donors with a tumour (T) and a normal (N) sample each,
beta values with 2 decimals stored as uint8 codes (255 = missing) exactly like
the CPGEA store, and ``N_REGIONS`` called regions. Split S1 discovers on
donors 1-10 (``disc_A``) and validates on 11-20 (``val_S1``); S2 the reverse.
Some regions are built to exercise the edge rules: identical T and N (zero
variance, mean 0: p = 1), a constant non-zero difference (zero variance: p =
0), heavy missingness (not estimable or not assessable) and single-CpG
regions (``max(2, ...)`` CpGs needed: never usable).

``cpgbench`` reads its data through ``CPGBENCH_ROOT`` / ``CPGBENCH_BULK``; this
script lays out a private copy of that tree in a temporary directory, so no
benchmark file is touched. Writes ``extract.npz`` (codes, positions, sample
names), ``labels.tsv``, ``regions.csv`` (``eiger2 call`` columns) and
``expected_S1.tsv`` / ``expected_S2.tsv`` (cpgbench's ``regions.tsv``).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

N_ROWS = 16_000
N_REGIONS = 2_000
N_DONORS = 20
SEED = 20261028
CHR21 = 20                      # index of chr21 in cpgbench's AUTOSOMES


def simulate():
    rng = np.random.default_rng(SEED)
    pos1 = 15_000_000 + np.cumsum(rng.integers(2, 60, size=N_ROWS)).astype(np.int64)
    # regions: consecutive runs of CpGs with gaps between them
    lengths = rng.integers(1, 13, size=N_REGIONS)
    lengths[:20] = 1                                     # single-CpG regions
    gaps = rng.integers(1, 6, size=N_REGIONS)
    starts = np.cumsum(np.r_[0, (lengths + gaps)[:-1]])
    keep = starts + lengths <= N_ROWS
    starts, lengths = starts[keep], lengths[keep]
    ends = starts + lengths - 1

    level = rng.beta(2.0, 2.0, size=N_ROWS)
    donor = rng.normal(0.0, 0.03, size=(N_ROWS, N_DONORS))
    shift = np.zeros(N_ROWS)
    effect = rng.random(len(starts))
    for i, (a, b) in enumerate(zip(starts, ends, strict=True)):
        if effect[i] < 0.45:
            shift[a:b + 1] = rng.choice([-1, 1]) * rng.uniform(0.03, 0.35)
    normal = level[:, None] + donor + rng.normal(0, 0.05, (N_ROWS, N_DONORS))
    tumour = normal + shift[:, None] + rng.normal(0, 0.06, (N_ROWS, N_DONORS))
    # edge cases on the regions after the single-CpG ones
    special = {"zero_mean_zero_var": range(20, 30), "constant_shift": range(30, 40),
               "missing_heavy": range(40, 80)}
    for i in special["zero_mean_zero_var"]:
        tumour[starts[i]:ends[i] + 1] = normal[starts[i]:ends[i] + 1]
    for i in special["constant_shift"]:
        normal[starts[i]:ends[i] + 1] = np.round(normal[starts[i]:ends[i] + 1], 2)
        tumour[starts[i]:ends[i] + 1] = normal[starts[i]:ends[i] + 1] + 0.12
    codes = np.empty((N_ROWS, 2 * N_DONORS), dtype=np.uint8)
    for k, block in enumerate((normal, tumour)):
        values = np.clip(np.round(block * 100), 0, 100).astype(np.uint8)
        codes[:, k * N_DONORS:(k + 1) * N_DONORS] = values
    missing = rng.random(codes.shape) < 0.04
    for i in special["missing_heavy"]:
        missing[starts[i]:ends[i] + 1] |= rng.random(
            (ends[i] - starts[i] + 1, codes.shape[1])) < 0.45
    codes[missing] = 255
    samples = [f"N{d}" for d in range(1, N_DONORS + 1)] + \
        [f"T{d}" for d in range(1, N_DONORS + 1)]
    return pos1, codes, samples, starts, ends


def write_tree(root: Path, pos1, codes, samples, starts, ends):
    """A private CPGBENCH_ROOT / CPGBENCH_BULK with the extract."""

    (root / "plan").mkdir(parents=True)
    (root / "audit").mkdir()
    (root / "bulk" / "matrices").mkdir(parents=True)
    np.save(root / "bulk" / "matrices" / "cpgea_beta_u8.npy", codes)
    key = (np.int64(CHR21) << 32) | pos1
    np.savez(root / "bulk" / "matrices" / "universe_v1.npz",
             chrom=np.full(N_ROWS, CHR21, np.int8), pos1=pos1,
             src_row=np.arange(N_ROWS, dtype=np.int64), key=key)
    pd.DataFrame({"sample": samples}).to_csv(root / "audit" / "cpgea_coldata.tsv",
                                            sep="\t", index=False)
    donors_a = range(1, 11)
    donors_b = range(11, N_DONORS + 1)
    for name, donors in (("disc_A", donors_a), ("val_S1", donors_b),
                         ("disc_B", donors_b), ("val_S2", donors_a)):
        names = [f"{g}{d}" for d in donors for g in ("N", "T")]
        (root / "plan" / f"set_{name}.json").write_text(
            json.dumps({"set_id": name, "samples": names}))
    calls = pd.DataFrame({
        "call_id": [f"R{i:05d}" for i in range(len(starts))],
        "chrom": "chr21", "u_start": starts, "u_end": ends,
        "n_cpg": ends - starts + 1, "pos1_start": pos1[starts], "pos1_end": pos1[ends],
        "stat": 0.0, "score": 0.0, "direction": ".",
    })
    for split, disc in (("S1", "disc_A"), ("S2", "disc_B")):
        run = root / f"run_{split}"
        run.mkdir()
        calls.to_csv(run / "calls.tsv", sep="\t", index=False)
        (run / "run_manifest.json").write_text(json.dumps({"set_id": disc}))
    return calls


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--cpgbench-code", type=Path, required=True,
                        help="directory containing the cpgbench package")
    parser.add_argument("--cpgbench-python", required=True,
                        help="the benchmark's analysis interpreter")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)

    pos1, codes, samples, starts, ends = simulate()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="annotate-fixture-") as tmp:
        root = Path(tmp)
        calls = write_tree(root, pos1, codes, samples, starts, ends)
        env = {**os.environ, "CPGBENCH_ROOT": str(root),
               "CPGBENCH_BULK": str(root / "bulk"),
               "PYTHONPATH": str(args.cpgbench_code)}
        for split in ("S1", "S2"):
            subprocess.run(
                [args.cpgbench_python, "-m", "cpgbench.analysis", "association",
                 "--run-dir", str(root / f"run_{split}"), "--split", split,
                 "--out", str(root / f"assoc_{split}")],
                check=True, env=env, cwd=root, capture_output=True, text=True)
            shutil.copy(root / f"assoc_{split}" / "regions.tsv",
                        out / f"expected_{split}.tsv")
            shutil.copy(root / f"assoc_{split}" / "summary.json",
                        out / f"expected_{split}_summary.json")

    np.savez_compressed(out / "extract.npz", codes=codes, pos1=pos1,
                        samples=np.array(samples))
    donor = [s[1:] for s in samples]
    pd.DataFrame({
        "sample": samples,
        "group": ["normal" if s[0] == "N" else "tumour" for s in samples],
        "donor": donor,
        "split": ["A" if int(d) <= 10 else "B" for d in donor],
    }).to_csv(out / "labels.tsv", sep="\t", index=False)
    pd.DataFrame({
        "region_id": calls["call_id"], "chr": "chr21",
        "start": calls["pos1_start"], "end": calls["pos1_end"] + 1,
        "n_cpg": calls["n_cpg"], "coordination_qvalue": 0.01,
        "coordination_selected": True,
    }).to_csv(out / "regions.csv", index=False)
    print(f"fixture written to {out}: {len(calls)} regions, {N_ROWS} CpGs, "
          f"{len(samples)} samples")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
