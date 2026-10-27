#!/usr/bin/env python3
"""Decide whether two ``eiger2 call`` output directories are identical.

    python tools/compare_runs.py REFERENCE_DIR CANDIDATE_DIR [--max-report N]
        [--converted-inputs]

This script is the single operational definition of "identical results" for
EIGER releases (release spec v2.3.0, review finding V3-02). A candidate run is
identical to a reference run when all of the following hold:

* ``regions.csv``, ``discoveries.csv`` and ``permutations.csv`` are
  byte-identical. ``discoveries.csv`` may be absent (``--discovery-only``,
  ``--no-discoveries-table``), but then it must be absent from both.
* ``null_region_scores.npz`` (only with ``--save-null-scores``) holds the same
  arrays under the same keys in the same order, each with the same dtype,
  shape and bytes. Raw zip bytes are not compared: zip entries carry
  timestamps.
* ``run_manifest.json`` parses to the same JSON value, compared exactly (types
  included, so ``1`` differs from ``1.0``), once the keys that legitimately
  differ between two runs of the same method are removed:

  - always removed, from both sides: ``software_version``, ``timestamp_utc``,
    ``command``, ``source``, ``environment``, ``runtime_seconds``, ``timing``,
    ``peak_rss_mb``, the path of every entry of ``inputs.files`` (its
    ``sha256`` is still compared), and the v2.3.0 top-level blocks ``mode``,
    ``execution``, ``memory`` and ``reproducibility``;
  - additive (ignored when only the candidate has them, compared when both
    do, a difference when only the reference has them): ``inputs.samples``,
    ``inputs.samples_sha256`` and any other ``inputs.samples*`` key,
    ``inputs.converted_from``, and ``input.coordinate_system``;
  - ``outputs``: the candidate may list additional files, but every
    reference entry must appear in the candidate in the same relative order.

``--converted-inputs`` is for a candidate that read the output of ``eiger2
convert`` (``.npy``) while the reference read the text files it was converted
from. ``inputs.files`` then legitimately differs, and is replaced by a check
of the conversion chain: the candidate's ``inputs.converted_from.source_files``
must have the same SHA-256 values, in order, as the reference's
``inputs.files``, and every entry of ``inputs.converted_from.verified`` must
be true (each converted file read is the one ``eiger2 convert`` wrote).

Everything else is compared, including ``settings``, ``profile``,
``reference_profile``, ``input``, ``observed_scan``, ``permutations``,
``threshold_ratio``, ``results``, ``axis``, ``fdr_curve`` and
``resolved_configuration``.

Identity is defined within one environment: the same numpy feature release,
numba, pandas, BLAS library and BLAS thread setting. Two runs from different
environments may legitimately differ.

Exit status: 0 identical, 1 different (or a required file is missing or
unreadable), 2 usage error. Needs numpy only to compare ``.npz`` files.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path
from typing import Any

#: Files compared byte for byte. ``required`` files must exist in both runs.
CSV_FILES = (
    ("regions.csv", True),
    ("discoveries.csv", False),
    ("permutations.csv", True),
)
NPZ_FILE = "null_region_scores.npz"
MANIFEST_FILE = "run_manifest.json"

#: Top-level manifest keys that may differ between two runs of the same method.
IGNORED_TOP_LEVEL = (
    "software_version",
    "timestamp_utc",
    "command",
    "source",
    "environment",
    "runtime_seconds",
    "timing",
    "peak_rss_mb",
)
#: Top-level blocks introduced in v2.3.0, outside identity by design.
NEW_TOP_LEVEL_BLOCKS = ("mode", "execution", "memory", "reproducibility")
#: (block, key-prefix) pairs that a newer version may add: ignored when only
#: the candidate has them.
ADDITIVE_KEYS = (
    ("inputs", "samples"),          # inputs.samples, inputs.samples_sha256, ...
    ("inputs", "converted_from"),
    ("input", "coordinate_system"),
)


# --------------------------------------------------------------------------
# reporting
# --------------------------------------------------------------------------


def _short(value: Any, limit: int = 120) -> str:
    text = json.dumps(value, sort_keys=False, default=str)
    return text if len(text) <= limit else text[: limit - 3] + "..."


# --------------------------------------------------------------------------
# CSV and other byte-compared files
# --------------------------------------------------------------------------


def compare_bytes(reference: Path, candidate: Path, name: str) -> list[str]:
    """Byte comparison, describing the first differing line when they differ."""

    a, b = reference.read_bytes(), candidate.read_bytes()
    if a == b:
        return []
    lines_a, lines_b = a.split(b"\n"), b.split(b"\n")
    detail = (f"{name}: files differ ({len(a)} vs {len(b)} bytes, "
              f"{len(lines_a)} vs {len(lines_b)} lines)")
    for number, (la, lb) in enumerate(zip(lines_a, lines_b, strict=False), start=1):
        if la != lb:
            detail += (f"; first difference at line {number}:\n"
                       f"    reference: {la.decode(errors='replace')[:200]}\n"
                       f"    candidate: {lb.decode(errors='replace')[:200]}")
            break
    else:
        detail += "; one file is a prefix of the other"
    differing = sum(la != lb for la, lb in zip(lines_a, lines_b, strict=False))
    differing += abs(len(lines_a) - len(lines_b))
    detail += f"\n    {differing} line(s) differ in total"
    return [detail]


# --------------------------------------------------------------------------
# null_region_scores.npz
# --------------------------------------------------------------------------


def compare_npz(reference: Path, candidate: Path, name: str = NPZ_FILE) -> list[str]:
    """Array-by-array exact comparison, in key order. NaN equals NaN bitwise."""

    import numpy as np

    out: list[str] = []
    with np.load(reference, allow_pickle=False) as ra, \
            np.load(candidate, allow_pickle=False) as rb:
        keys_a, keys_b = list(ra.files), list(rb.files)
        if keys_a != keys_b:
            out.append(f"{name}: key order differs\n"
                       f"    reference: {_short(keys_a)}\n"
                       f"    candidate: {_short(keys_b)}")
        for key in keys_a:
            if key not in keys_b:
                continue
            x, y = ra[key], rb[key]
            if x.dtype != y.dtype or x.shape != y.shape:
                out.append(f"{name}[{key}]: dtype/shape {x.dtype}{x.shape} vs "
                           f"{y.dtype}{y.shape}")
                continue
            if x.tobytes() != y.tobytes():
                if x.size and x.dtype.kind in "fc":
                    same = (x == y) | (np.isnan(x) & np.isnan(y))
                    n_diff = int((~same).sum())
                elif x.size:
                    n_diff = int((x != y).sum())
                else:
                    n_diff = 0
                out.append(f"{name}[{key}]: {n_diff} of {x.size} element(s) "
                           "differ (bitwise comparison)")
    return out


# --------------------------------------------------------------------------
# run_manifest.json
# --------------------------------------------------------------------------


def _is_subsequence(needle: list, haystack: list) -> bool:
    iterator = iter(haystack)
    return all(any(item == other for other in iterator) for item in needle)


def _conversion_problems(ref: dict, cand: dict) -> list[str]:
    """``--converted-inputs``: the candidate's inputs derive from the reference's.

    On success, ``inputs.files`` is removed from both manifests and
    ``inputs.converted_from`` from the candidate.
    """

    ref_inputs, cand_inputs = ref.get("inputs"), cand.get("inputs")
    if not (isinstance(ref_inputs, dict) and isinstance(cand_inputs, dict)):
        return ["manifest.inputs: missing, cannot check converted inputs"]
    source = cand_inputs.pop("converted_from", None)
    if not isinstance(source, dict):
        return ["manifest.inputs.converted_from: absent from the candidate; it "
                "did not read files written by eiger2 convert"]
    problems = []
    expected = [f.get("sha256") for f in ref_inputs.get("files") or []]
    found = [f.get("sha256") for f in source.get("source_files") or []]
    if expected != found:
        problems.append("manifest.inputs.converted_from.source_files: the "
                        "candidate's inputs were converted from other files\n"
                        f"    reference inputs.files sha256: {_short(expected)}\n"
                        f"    candidate converted from:      {_short(found)}")
    verified = source.get("verified") or {}
    if not verified or not all(value is True for value in verified.values()):
        problems.append("manifest.inputs.converted_from.verified: "
                        f"{_short(verified)}; every converted input must match "
                        "what eiger2 convert wrote")
    ref_inputs.pop("files", None)
    cand_inputs.pop("files", None)
    return problems


def normalise_manifests(
    reference: dict, candidate: dict, *, converted_inputs: bool = False
) -> tuple[dict, dict, list[str]]:
    """Apply the identity allowlist to deep copies of two parsed manifests.

    Returns the two normalised manifests and any differences found while
    applying additive rules (an ``outputs`` entry or additive key that the
    reference has and the candidate lacks) or, with ``converted_inputs``,
    checking the conversion chain.
    """

    ref, cand = copy.deepcopy(reference), copy.deepcopy(candidate)
    problems: list[str] = []
    if converted_inputs:
        problems.extend(_conversion_problems(ref, cand))

    for manifest in (ref, cand):
        for key in IGNORED_TOP_LEVEL + NEW_TOP_LEVEL_BLOCKS:
            manifest.pop(key, None)
        inputs = manifest.get("inputs")
        if isinstance(inputs, dict) and isinstance(inputs.get("files"), list):
            for entry in inputs["files"]:
                if isinstance(entry, dict):
                    entry.pop("path", None)

    # outputs: additions only
    if "outputs" in ref or "outputs" in cand:
        ref_out, cand_out = ref.pop("outputs", None), cand.pop("outputs", None)
        if not (isinstance(ref_out, list) and isinstance(cand_out, list)):
            if ref_out != cand_out:
                problems.append(f"manifest.outputs: {_short(ref_out)} vs "
                                f"{_short(cand_out)}")
        elif not _is_subsequence(ref_out, cand_out):
            problems.append("manifest.outputs: the candidate does not list every "
                            "reference output in order\n"
                            f"    reference: {_short(ref_out)}\n"
                            f"    candidate: {_short(cand_out)}")

    # additive keys: ignored when only the candidate has them
    for block, prefix in ADDITIVE_KEYS:
        rb, cb = ref.get(block), cand.get(block)
        if not isinstance(cb, dict):
            continue
        for key in [k for k in cb if k.startswith(prefix)]:
            if not isinstance(rb, dict) or key not in rb:
                del cb[key]
    return ref, cand, problems


def diff_json(a: Any, b: Any, path: str = "manifest") -> list[str]:
    """Every difference between two parsed JSON values, as path: a vs b."""

    if type(a) is not type(b):
        return [f"{path}: {_short(a)} ({type(a).__name__}) vs "
                f"{_short(b)} ({type(b).__name__})"]
    if isinstance(a, dict):
        out: list[str] = []
        for key in a:
            if key not in b:
                out.append(f"{path}.{key}: only in the reference "
                           f"({_short(a[key])})")
            else:
                out.extend(diff_json(a[key], b[key], f"{path}.{key}"))
        for key in b:
            if key not in a:
                out.append(f"{path}.{key}: only in the candidate "
                           f"({_short(b[key])})")
        return out
    if isinstance(a, list):
        out = []
        if len(a) != len(b):
            out.append(f"{path}: list length {len(a)} vs {len(b)}")
        for index, (x, y) in enumerate(zip(a, b, strict=False)):
            out.extend(diff_json(x, y, f"{path}[{index}]"))
        return out
    if a != b:
        return [f"{path}: {_short(a)} vs {_short(b)}"]
    return []


def compare_manifests(reference: Path, candidate: Path, *,
                      converted_inputs: bool = False) -> list[str]:
    try:
        ref = json.loads(reference.read_text())
        cand = json.loads(candidate.read_text())
    except json.JSONDecodeError as exc:
        return [f"{MANIFEST_FILE}: not valid JSON ({exc})"]
    if not (isinstance(ref, dict) and isinstance(cand, dict)):
        return [f"{MANIFEST_FILE}: not a JSON object"]
    ref, cand, problems = normalise_manifests(
        ref, cand, converted_inputs=converted_inputs
    )
    return problems + diff_json(ref, cand)


# --------------------------------------------------------------------------
# whole runs
# --------------------------------------------------------------------------


def compare_runs(reference: Path, candidate: Path, *,
                 converted_inputs: bool = False) -> list[str]:
    """Every difference between two ``eiger2 call`` output directories.

    ``converted_inputs``: the candidate read ``eiger2 convert`` output made
    from the reference's input files (see the module docstring).
    """

    differences: list[str] = []
    for directory, label in ((reference, "reference"), (candidate, "candidate")):
        if not directory.is_dir():
            return [f"{label} directory {directory} does not exist"]

    for name, required in CSV_FILES + ((NPZ_FILE, False), (MANIFEST_FILE, True)):
        a, b = reference / name, candidate / name
        present_a, present_b = a.is_file(), b.is_file()
        if not present_a and not present_b:
            if required:
                differences.append(f"{name}: missing from both runs")
            continue
        if present_a != present_b:
            where = "reference" if present_a else "candidate"
            differences.append(f"{name}: present only in the {where}")
            continue
        try:
            if name == NPZ_FILE:
                differences.extend(compare_npz(a, b))
            elif name == MANIFEST_FILE:
                differences.extend(compare_manifests(
                    a, b, converted_inputs=converted_inputs))
            else:
                differences.extend(compare_bytes(a, b, name))
        except (OSError, ValueError) as exc:
            differences.append(f"{name}: cannot be read ({type(exc).__name__}: "
                               f"{exc})")
    return differences


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("reference", type=Path,
                        help="output directory of the reference run")
    parser.add_argument("candidate", type=Path,
                        help="output directory of the candidate run")
    parser.add_argument("--max-report", type=int, default=50,
                        help="print at most this many differences (default 50)")
    parser.add_argument("--quiet", action="store_true",
                        help="print only the one-line verdict")
    parser.add_argument("--converted-inputs", action="store_true",
                        help="the candidate read eiger2 convert output made from "
                             "the reference's input files: check that chain "
                             "instead of comparing inputs.files")
    args = parser.parse_args(argv)

    differences = compare_runs(args.reference, args.candidate,
                               converted_inputs=args.converted_inputs)
    if not differences:
        print(f"[compare_runs] IDENTICAL: {args.candidate} == {args.reference}")
        return 0
    if not args.quiet:
        for line in differences[: args.max_report]:
            print(f"[compare_runs]   {line}")
        if len(differences) > args.max_report:
            print(f"[compare_runs]   ... and {len(differences) - args.max_report} "
                  "more")
    print(f"[compare_runs] DIFFERENT: {len(differences)} difference(s) between "
          f"{args.reference} and {args.candidate}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
