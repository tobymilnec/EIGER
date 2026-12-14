"""Command-line interface for EIGER.

``eiger2 call``
    Find regions of coordinated methylation and estimate their coordination
    FDR. Every candidate region of the observed scan is written with its
    ``region_score`` and ``coordination_qvalue``; regions with
    ``coordination_qvalue <= --target-fdr`` are selected. The q-values come
    from ``--fdr-replicates`` (default 99) complete rescans of the matrix with
    sample values permuted independently within every CpG row.

``eiger2 call --mode adj``
    The same FDR wrapper around the original covariance statistic of adjacent
    CpGs (``functions/processing.py``), with row-mean imputation and a fixed
    threshold of ``--cov-threshold`` (default 0.01). ``--legacy`` is a
    supported alias of ``--mode adj``; ``--mode adj`` is preferred.

Modes
-----
``--mode win`` (default)  profile ``newer``: a windowed pairwise-complete
                          statistic (``--statistic``, default correlation;
                          ``--window``, default 4) with a distant-lag null
                          threshold (``--null-*``).
``--mode adj``            profile ``legacy`` (alias ``--legacy``): adjacent-CpG
                          covariance at a fixed ``--cov-threshold`` on row-mean
                          imputed values (``--no-impute`` for complete-case);
                          needs the ``[legacy]`` extra (numba, scikit-learn).

``eiger2 compare``
    Base-pair overlap between two existing ``regions.csv`` files.

``eiger2 annotate``
    Attach group labels to called regions: per region, the difference in mean
    methylation between two groups, a test and a BH q-value; optionally a
    two-stage discovery/validation design that tests replication.

``eiger2 convert``
    Parse a text matrix once and save it as ``.npy`` (plus its sample list,
    coordinates and provenance) for faster ``eiger2 call --betas X.npy`` runs
    on the same values bit for bit; ``--codes`` adds exact uint8 codes.

Examples
--------
    eiger2 call --betas betas.tsv --locations cpgs.bed --out results/
    eiger2 call --betas betas.tsv --locations cpgs.bed --out adj/ --mode adj
    eiger2 compare --regions-a results/regions.csv \\
        --regions-b adj/regions.csv --out comparison/
    eiger2 annotate --regions results/regions.csv --betas betas.tsv \\
        --locations cpgs.bed --labels labels.tsv --contrast tumour,normal \\
        --out annotation/
    eiger2 convert --betas betas.tsv --locations cpgs.bed --out betas.npy
    eiger2 call --betas betas.npy --samples betas.samples.tsv \\
        --locations betas.locations.tsv --out results/

Inputs
------
``--betas``      CpG-by-sample matrix, TSV/CSV, one row per CpG, proportions in
                 [0, 1]; missing values as empty fields, ``NA`` or ``NaN``.
``--locations``  ``chr``, ``start`` (and optionally ``end``) per CpG, in the
                 same order as ``--betas``; or ``--matrix`` for one table with
                 coordinate columns and sample columns.
``--betas X.npy`` a matrix saved by ``eiger2 convert`` (float64, float32 or
                 uint8 codes with ``--lut``), with ``--samples`` naming its
                 columns.
``--coordinate-system``  ``1-based``, ``0-based`` or ``unspecified`` (default):
                 what the coordinates mean. Recorded in the manifest only;
                 coordinates are always used as given.

Outputs
-------
``regions.csv``        every candidate region: coordinates, CpG count,
                       ``region_score``, ``coordination_qvalue``,
                       ``coordination_selected`` and secondary axis columns.
``discoveries.csv``    the selected subset (same columns).
``permutations.csv``   one row per completed permutation scan.
``run_manifest.json``  resolved settings, seeds, input checksums, counts and
                       per-permutation thresholds.

Axis columns are secondary annotations and never change a primary call. By
default they are descriptive (``axis_effect`` and its uncertainty);
``axis_pvalue``, ``axis_qvalue`` and ``axis_supported`` stay empty unless
``--axis-annotations experimental-inference`` is requested.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import subprocess
import sys
import time
from collections.abc import Iterable
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from . import __version__
from .convert import (
    CONVERT_FORMAT,
    ConvertError,
    build_codes,
    convert_paths,
    converted_from,
    load_npy_matrix,
    read_samples,
    write_samples,
)
from .coordination import (
    COORDINATE_SYSTEMS,
    DEFAULT_FDR_REPLICATES,
    LEGACY,
    MODES,
    NEWER,
    CandidateThresholdError,
    PermutationScanError,
    RegionFdrConfig,
    call_coordinated_regions,
    profile_for_mode,
    samples_sha256,
)
from .execution import ExecutionConfig
from .fastpath import FastPathUnavailable

# --------------------------------------------------------------------------
# input
# --------------------------------------------------------------------------


def _positive_int(text: str) -> int:
    """argparse type: an integer of at least 1."""

    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected an integer, got {text!r}") from None
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be at least 1, got {value}")
    return value


def _count_or_auto(text: str) -> int | str:
    """argparse type: an integer of at least 1, or ``auto``."""

    if text == "auto":
        return text
    return _positive_int(text)


def _read_table(path: Path, **kwargs) -> pd.DataFrame:
    """Read a delimited table with pandas' C parser.

    The separator is taken from the file extension, and gzip is handled by
    extension too. ``engine="python"`` with ``sep=None`` would sniff the
    delimiter automatically but is roughly eleven-fold slower, which on a
    three-million-row panel matrix is the difference between five seconds and a
    minute, so the delimiter is inferred from the name instead.
    """

    name = path.name.lower()
    name = name.removesuffix(".gz")
    separator = "," if name.endswith(".csv") else "\t"
    return pd.read_csv(path, sep=separator, **kwargs)


def _source_checkout() -> Path | None:
    """The EIGER checkout this module runs from, or ``None`` when installed.

    Only a directory whose ``Python/eiger2/cli.py`` is this very file counts.
    An installed package can sit inside some other Git repository (a virtual
    environment created in an analysis project, say); that repository's
    commit and dirty state say nothing about the EIGER code that ran.
    """

    here = Path(__file__).resolve()
    repository = here.parents[2]
    candidate = repository / "Python" / "eiger2" / "cli.py"
    if candidate.is_file() and candidate.resolve() == here:
        return repository
    return None


#: Seconds each ``git`` call of the run provenance may take (P1 M7c F4). A
#: run from a source checkout calls ``git rev-parse``, ``git status`` and, when
#: the tree is dirty, ``git diff``; on a huge or slow worktree (a network
#: filesystem, many untracked files) these must not hold up or hang ``call``.
#: On a timeout the field is recorded as unknown, as outside a checkout.
GIT_TIMEOUT_S = 10.0


def _git(repository: Path, *args: str, text: bool = False):
    """``git ARGS`` in ``repository``: stdout, or an exception (also after
    :data:`GIT_TIMEOUT_S` seconds, when git is killed)."""

    return subprocess.run(
        ["git", *args], cwd=repository, capture_output=True, text=text,
        check=True, timeout=GIT_TIMEOUT_S,
    ).stdout


def _git_commit() -> str:
    """The checkout's HEAD commit, or ``"unknown"`` outside a checkout."""

    repository = _source_checkout()
    if repository is None:
        return "unknown"
    try:
        return _git(repository, "rev-parse", "HEAD", text=True).strip()
    except Exception:
        return "unknown"


def _git_provenance() -> dict[str, str | bool | None]:
    """Identify both HEAD and the exact dirty worktree used for a run.

    ``git_commit`` alone is misleading when tracked source changes have not
    been committed. The fingerprint covers Git's porcelain status (including
    untracked path names) and the binary-safe tracked diff from HEAD. It does
    not read untracked file contents, avoiding accidentally hashing large
    generated cohort outputs while still making their presence visible in the
    dirty state/fingerprint.
    """

    repository = _source_checkout()
    try:
        if repository is None:
            raise LookupError("not running from an EIGER source checkout")
        commit = _git_commit()
        status = _git(repository, "status", "--porcelain=v1", "-z",
                      "--untracked-files=all")
        dirty = bool(status)
        fingerprint = None
        if dirty:
            tracked_diff = _git(repository, "diff", "--binary", "HEAD", "--", ".")
            digest = hashlib.sha256()
            digest.update(status)
            digest.update(b"\0EIGER_TRACKED_DIFF\0")
            digest.update(tracked_diff)
            fingerprint = digest.hexdigest()
        return {
            "git_commit": commit,
            "git_worktree_dirty": dirty,
            "git_worktree_fingerprint_sha256": fingerprint,
        }
    except Exception:
        return {
            "git_commit": "unknown",
            "git_worktree_dirty": None,
            "git_worktree_fingerprint_sha256": None,
        }


#: Column names recognised as coordinates rather than samples, in any case.
COORDINATE_NAMES = {
    "chr", "chrom", "chromosome", "seqnames",
    "start", "pos", "position", "end", "stop",
    "strand", "cpg_index", "cpgindex", "index",
}
CHROMOSOME_NAMES = ("chr", "chrom", "chromosome", "seqnames")


def _chromosome_column(path: Path, no_header: bool):
    """The label of the chromosome column ``_standardise_locations`` will
    use (column 0 without a header), read from the header row only."""

    if no_header:
        return 0
    lower = {str(c).lower(): c for c in _read_table(path, nrows=0).columns}
    return next((lower[c] for c in CHROMOSOME_NAMES if c in lower), None)


def _text_chromosomes(frame: pd.DataFrame, path: Path, column, no_header: bool):
    """The chromosome column as v2.3.1 parsed it, except where that parse gives
    a missing value ("NA", ...): only then is the column read again as text
    (M7 item C18d). Spellings such as ``01``, ``+1`` or `` 1`` keep v2.3.1's
    (and v2.2.0's) parse, ``1``, so ``call`` output is unchanged (M7ab F1)."""

    if column is None or column not in frame.columns or not frame[column].isna().any():
        return frame
    text = _read_table(path, header=None if no_header else "infer",
                       usecols=[column], dtype=str, keep_default_na=False)
    frame[column] = text[column].to_numpy()
    return frame


def _coordinate_like(values: pd.Series) -> bool:
    """A column holds coordinates, not methylation values: text, or numbers
    outside [0, 1]. All missing, or every value in [0, 1], could be a sample."""

    numeric = pd.to_numeric(values, errors="coerce")
    if (values.notna() & numeric.isna()).any():
        return True
    finite = numeric.dropna()
    return bool(len(finite) and ((finite < -1e-9) | (finite > 1 + 1e-9)).any())


def _ambiguous_columns(frame: pd.DataFrame, columns, option: str) -> None:
    """Columns with a coordinate name that may hold a sample: an error, never a
    silent drop (M7 item C18b)."""

    ambiguous = [str(c) for c in columns if not _coordinate_like(frame[c])]
    if ambiguous:
        raise SystemExit(
            f"[eiger2] error: {option} column(s) {ambiguous} have coordinate "
            f"names ({', '.join(sorted(COORDINATE_NAMES))}) but hold values "
            f"in [0, 1], so they may be samples. If they are samples, rename "
            f"them; if they are coordinates, they must hold positions or text."
        )


def _standardise_locations(frame: pd.DataFrame, source: str) -> pd.DataFrame:
    """Coerce any of the accepted coordinate layouts to ``chr/start/end``.

    Accepted:

    * named columns ``chr``/``chrom``/``chromosome``/``seqnames``,
      ``start``/``pos``/``position``, and optionally ``end``/``stop``;
    * a headerless three-column BED, either ``chr start end`` or the
      wgbstools ``chr position CpG_index`` layout.

    Where no end coordinate is supplied the CpG is represented as a one-base
    interval, which is what every downstream step assumes.
    """

    lower = {str(c).lower(): c for c in frame.columns}
    chrom = next((lower[c] for c in ("chr", "chrom", "chromosome", "seqnames")
                  if c in lower), None)
    start = next((lower[c] for c in ("start", "pos", "position")
                  if c in lower), None)
    end = next((lower[c] for c in ("end", "stop") if c in lower), None)

    if chrom is None or start is None:
        raise SystemExit(
            f"{source} needs a chromosome column (chr / chrom / chromosome / "
            f"seqnames) and a position column (start / pos / position).\n"
            f"Columns found: {list(frame.columns)}\n"
            f"If the file is headerless, this is expected: pandas has taken "
            f"the first data row as the header. Pass --locations-no-header."
        )

    out = pd.DataFrame({
        "chr": frame[chrom].astype(str),
        "start": pd.to_numeric(frame[start], errors="coerce").astype("int64"),
    })
    if end is not None:
        candidate = pd.to_numeric(frame[end], errors="coerce")
        # A wgbstools CpG index is a running counter, not a coordinate; it is
        # detected by being smaller than the start it supposedly ends.
        if (candidate >= out["start"]).mean() > 0.99:
            out["end"] = candidate.astype("int64")
        else:
            out["end"] = out["start"] + 1
    else:
        out["end"] = out["start"] + 1
    return out


def load_matrix_file(
    path: Path, *, no_header: bool = False
) -> tuple[np.ndarray, pd.DataFrame, list[str]]:
    """Read a single table holding coordinates AND samples.

    This is the methrix / bsseq layout: the leading columns are coordinates
    (``chr``, ``start``, and often ``strand``) and every remaining column is a
    sample. It avoids having to split the data into two files that must then be
    kept in the same order.
    """

    chrom = _chromosome_column(path, no_header)
    frame = _read_table(path, header=None if no_header else "infer")
    frame = _text_chromosomes(frame, path, chrom, no_header)
    if no_header:
        # chr, start, end, then samples. A third column that is not an end
        # coordinate (or a CpG index) may be sample 0 of a two-column layout;
        # it is never used as one silently (M7 item C18a).
        if frame.shape[1] > 3:
            third = pd.to_numeric(frame.iloc[:, 2], errors="coerce")
            whole = third.notna().all() and bool((third == np.floor(third)).all())
            if not whole or not _coordinate_like(frame.iloc[:, 2]):
                raise SystemExit(
                    f"[eiger2] error: --matrix {path} has no header row and its "
                    f"third column is not an end coordinate (it holds missing, "
                    f"fractional or [0, 1] values), so EIGER cannot tell whether "
                    f"the file has two coordinate columns (chr, start) or three "
                    f"(chr, start, end) before the samples. Add a header row "
                    f"naming the columns, e.g. chr, start, end, then the sample "
                    f"names."
                )
        frame.columns = (
            ["chr", "start", "end"][: min(3, frame.shape[1])]
            + [f"S{i}" for i in range(max(0, frame.shape[1] - 3))]
        )
    locations = _standardise_locations(frame, str(path))
    lower = {str(c).lower(): c for c in frame.columns}
    used = {next(lower[c] for c in CHROMOSOME_NAMES if c in lower),
            next(lower[c] for c in ("start", "pos", "position") if c in lower)}
    _ambiguous_columns(frame, [c for c in frame.columns
                               if str(c).lower() in COORDINATE_NAMES and c not in used],
                       "--matrix")
    sample_columns = [
        c for c in frame.columns if str(c).lower() not in COORDINATE_NAMES
    ]
    if not sample_columns:
        raise SystemExit(
            f"{path} contains only coordinate columns; no sample columns were "
            f"found. Columns: {list(frame.columns)}"
        )
    matrix = frame[sample_columns].to_numpy(dtype=np.float64)
    return matrix, locations, [
        str(c) for c in sample_columns
    ]


def _load_locations(path: Path, no_header: bool = False) -> pd.DataFrame:
    """``--locations`` read and standardised to ``chr/start/end``."""

    # Parsed as in v2.3.1; a chromosome column with a missing value (pandas
    # reads 1, 2, NA as 1.0, 2.0, NaN) is read again as text (M7 C18d, F1).
    chrom = _chromosome_column(path, no_header)
    raw = _read_table(path, header=None if no_header else "infer")
    raw = _text_chromosomes(raw, path, chrom, no_header)
    if no_header:
        raw.columns = ["chr", "start", "end"][: raw.shape[1]] + list(
            raw.columns[3:]
        )
    return _standardise_locations(raw, "--locations")


def load_npy_inputs(
    betas_path: Path,
    locations_path: Path,
    samples_path: Path,
    *,
    lut_path: Path | None = None,
    storage_dtype: str = "float64",
    locations_no_header: bool = False,
    keep_codes: bool = False,
) -> tuple[np.ndarray, pd.DataFrame, list[str]]:
    """Read a ``.npy`` matrix, its ``--samples`` list and its coordinates.

    ``keep_codes`` (the v3 engine only) reads the matrix with the engine's
    loader: uint8 codes stay codes, behind their lookup table.
    """

    try:
        if keep_codes:
            from .v3.storage import load_matrix as load_engine_matrix

            matrix = load_engine_matrix(betas_path, lut_path=lut_path,
                                        storage=storage_dtype)
        else:
            matrix = load_npy_matrix(betas_path, lut_path=lut_path,
                                     storage_dtype=storage_dtype)
        samples = read_samples(samples_path)
    except ConvertError as exc:
        raise SystemExit(f"[eiger2] error: {exc}") from None
    if len(samples) != matrix.shape[1]:
        raise SystemExit(
            f"[eiger2] error: --samples {samples_path} lists {len(samples)} "
            f"names but --betas {betas_path} has {matrix.shape[1]} columns"
        )
    locations = _load_locations(locations_path, locations_no_header)
    if matrix.shape[0] != len(locations):
        raise SystemExit(
            f"--betas has {matrix.shape[0]} rows and --locations has "
            f"{len(locations)}; they must correspond row for row."
        )
    if getattr(matrix, "is_coded", False):
        # Codes are not decoded here; the engine checks the value range as
        # it reads them.
        return matrix, locations[["chr", "start", "end"]], samples
    return _validate(matrix, locations, samples)


def _is_npy(path: Path) -> bool:
    return path.name.lower().endswith(".npy")


def load_inputs(
    betas_path: Path,
    locations_path: Path,
    *,
    locations_no_header: bool = False,
) -> tuple[np.ndarray, pd.DataFrame, list[str]]:
    """Read the matrix and coordinates, validating that they correspond."""

    betas = _read_table(betas_path)
    locations = _load_locations(locations_path, locations_no_header)

    # Drop coordinate columns that leaked into the matrix, but only those that
    # hold coordinates, and say so; one that may be a sample is an error
    # (M7 item C18b).
    drop = [c for c in betas.columns if str(c).lower() in COORDINATE_NAMES]
    if drop:
        _ambiguous_columns(betas, drop, "--betas")
        print(f"[eiger2] note: --betas column(s) {[str(c) for c in drop]} hold "
              f"coordinates, not samples; they are ignored", file=sys.stderr)
        betas = betas.drop(columns=drop)

    if len(betas) != len(locations):
        raise SystemExit(
            f"--betas has {len(betas)} rows and --locations has "
            f"{len(locations)}; they must correspond row for row."
        )

    matrix = betas.to_numpy(dtype=np.float64)
    return _validate(matrix, locations, [str(c) for c in betas.columns])


def _validate(
    matrix: np.ndarray, locations: pd.DataFrame, samples: list[str]
) -> tuple[np.ndarray, pd.DataFrame, list[str]]:
    # A plain ndarray view: numpy's nanmin/nanmax copy the whole matrix (and
    # build a NaN mask) for any ndarray subclass other than np.memmap.
    values = np.asarray(matrix)
    low, high = np.nanmin(values), np.nanmax(values)
    if low < -1e-9 or high > 1 + 1e-9:
        raise SystemExit(
            "--betas must contain methylation proportions in [0, 1]; values "
            f"range from {low:.3f} to {high:.3f}. "
            "Percentages should be divided by 100."
        )
    # Any row order is accepted: the pipeline groups rows by chromosome in
    # canonical order and sorts positions within each chromosome itself.
    return matrix, locations[["chr", "start", "end"]], samples


def _json_safe(value):
    """Replace NaN/Inf floats with None, recursively.

    ``null_exchangeability`` can return NaN for p_null/ratio/calibration_threshold
    when a null replicate's holdout half is empty (only reachable at the
    edge case null_replicates=1); ``json.dumps(..., default=str)`` otherwise
    writes those out as a bare, non-standard ``NaN`` token, which is not valid
    strict JSON and breaks any downstream `json.load`.
    """

    if isinstance(value, (float, np.floating)):
        return float(value) if math.isfinite(value) else None
    if isinstance(value, dict):
        return {k: _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    return value


def _write_manifest(out: Path, payload: dict) -> None:
    (out / "run_manifest.json").write_text(
        json.dumps(_json_safe(payload), indent=2, default=str)
    )


def _require_file(path: Path, option: str) -> Path:
    """Exit with a message (exit 1), not a traceback, when an input is missing."""

    if not path.is_file():
        reason = "is not a file" if path.exists() else "does not exist"
        raise SystemExit(f"[eiger2] error: {option} {path} {reason}")
    return path


def _resolve_inputs(args: argparse.Namespace):
    """Accept ``--matrix``, or ``--betas`` + ``--locations`` (text or ``.npy``)."""

    samples_option = getattr(args, "samples", None)
    lut_option = getattr(args, "lut", None)
    npy = bool(args.betas) and _is_npy(Path(args.betas))
    if (samples_option or lut_option) and not npy:
        raise SystemExit(
            "[eiger2] error: --samples and --lut apply to a .npy --betas only; "
            "a text matrix names its samples in its header"
        )
    if args.matrix:
        if args.betas or args.locations:
            raise SystemExit(
                "--matrix supplies both coordinates and samples; do not also "
                "pass --betas or --locations."
            )
        path = _require_file(Path(args.matrix), "--matrix")
        matrix, locations, samples = load_matrix_file(
            path, no_header=args.locations_no_header
        )
        return (*_validate(matrix, locations, samples), [path])
    if not (args.betas and args.locations):
        raise SystemExit(
            "Supply either --matrix (coordinates and samples in one file) or "
            "both --betas and --locations."
        )
    betas_path = _require_file(Path(args.betas), "--betas")
    locations_path = _require_file(Path(args.locations), "--locations")
    if npy:
        if not samples_option:
            raise SystemExit(
                f"[eiger2] error: --betas {betas_path} is a .npy matrix, which "
                f"has no sample names; pass --samples (a TSV with a 'sample' "
                f"column, such as the X.samples.tsv eiger2 convert writes)"
            )
        samples_path = _require_file(Path(samples_option), "--samples")
        lut_path = _require_file(Path(lut_option), "--lut") if lut_option else None
        paths = [betas_path, *([lut_path] if lut_path else []), samples_path,
                 locations_path]
        return (
            *load_npy_inputs(betas_path, locations_path, samples_path,
                             lut_path=lut_path,
                             storage_dtype=_storage_dtype(args),
                             locations_no_header=args.locations_no_header,
                             keep_codes=_engine_name(args) == "v3"),
            paths,
        )
    return (
        *load_inputs(betas_path, locations_path,
                     locations_no_header=args.locations_no_header),
        [betas_path, locations_path],
    )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while chunk := handle.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


# --------------------------------------------------------------------------
# eiger2 call
# --------------------------------------------------------------------------

#: Options of mode win (the newer profile), and of mode adj (the legacy
#: profile), with their defaults.
_NEWER_ONLY = {
    "statistic": NEWER.statistic,
    "window": NEWER.window,
    "null_quantile": NEWER.null_quantile,
    "null_replicates": NEWER.null_replicates,
    "null_min_lag": NEWER.null_min_lag,
}
_LEGACY_ONLY = {"cov_threshold": LEGACY.cov_threshold, "no_impute": False}

_AXIS_MODES = {
    "descriptive": "descriptive",
    "off": "off",
    "experimental-inference": "experimental_inference",
}


#: ``eiger2 call`` options of the v3 research engine (``--engine v3``), with
#: the value each has when it was not given.
_ENGINE_OPTIONS = {"engine_s0": None, "engine_lag_rows": None,
                   "engine_chrom_padding": None, "engine_chunk_rows": None,
                   "engine_memory_cap_gib": None, "engine_exact_skips": True}


def _engine_name(args: argparse.Namespace) -> str:
    return getattr(args, "engine", None) or "v2"


def _storage_dtype(args: argparse.Namespace) -> str:
    """``--storage-dtype``, or its default: float64 (float32 on the v3
    engine)."""

    given = getattr(args, "storage_dtype", None)
    if given:
        return given
    return "float32" if _engine_name(args) == "v3" else "float64"


def _engine_from_args(args: argparse.Namespace):
    """``None`` for the v2 code (the default), or the v3 engine's settings.

    Nothing of ``eiger2.v3`` is imported unless ``--engine v3`` was given.
    ``--engine v3`` with ``--legacy`` / ``--mode adj`` is an error: those
    always run the v2 code.
    """

    given = [k for k, default in _ENGINE_OPTIONS.items()
             if getattr(args, k, default) != default]
    if _engine_name(args) != "v3":
        if given:
            raise SystemExit(
                "[eiger2] error: "
                + ", ".join("--" + k.replace("_", "-").replace(
                    "engine-exact-skips", "engine-no-exact-skips") for k in given)
                + (" applies" if len(given) == 1 else " apply")
                + " to --engine v3 only"
            )
        return None
    if _resolve_mode(args) == "adj":
        raise SystemExit(
            "[eiger2] error: --engine v3 runs --mode win only; --mode adj "
            "(--legacy) always runs the v2 code and cannot be combined with it"
        )
    from .v3 import EngineConfig

    settings: dict = {"storage": _storage_dtype(args),
                      "exact_skips": bool(getattr(args, "engine_exact_skips",
                                                  True))}
    if getattr(args, "engine_s0", None) is not None:
        settings["s0"] = args.engine_s0
    if getattr(args, "engine_lag_rows", None) is not None:
        try:
            lags = tuple(int(v) for v in args.engine_lag_rows.split(","))
        except ValueError:
            raise SystemExit("[eiger2] error: --engine-lag-rows takes "
                             "comma-separated whole numbers of CpG rows, such "
                             "as 1000,2000,4000") from None
        ignored = [flag for flag, name in (("--null-replicates", "null_replicates"),
                                           ("--null-min-lag", "null_min_lag"))
                   if getattr(args, name, None) is not None]
        if ignored:
            raise SystemExit(
                f"[eiger2] error: {' and '.join(ignored)} cannot be combined "
                "with --engine-lag-rows: the fixed lags replace the drawn "
                "ones, so the option would have no effect")
        settings.update(lag_scheme="fixed_rows", lag_rows=lags)
    if getattr(args, "engine_chrom_padding", None) is not None:
        settings["chrom_padding"] = args.engine_chrom_padding
    if getattr(args, "engine_chunk_rows", None) is not None:
        settings["chunk_rows"] = args.engine_chunk_rows
    if getattr(args, "engine_memory_cap_gib", None) is not None:
        settings["memory_cap_gib"] = args.engine_memory_cap_gib
    engine = EngineConfig(**settings)
    try:
        engine.validate()
    except ValueError as exc:
        raise SystemExit(f"[eiger2] error: {exc}") from None
    return engine


def _resolve_mode(args: argparse.Namespace) -> str:
    """``"adj"`` for ``--mode adj`` or its alias ``--legacy``, else ``"win"``.

    ``--legacy --mode win`` never reaches this point: the parser rejects it.
    """

    mode = getattr(args, "mode", None)
    if getattr(args, "legacy", False):
        if mode not in (None, "adj"):
            raise SystemExit("[eiger2] error: --legacy is an alias of --mode adj "
                             f"and cannot be combined with --mode {mode}")
        return "adj"
    return mode or "win"


def _config_from_args(args: argparse.Namespace) -> RegionFdrConfig:
    """Resolve parsed options to a :class:`RegionFdrConfig`, or exit with a reason."""

    mode = _resolve_mode(args)
    if mode == "adj":
        given = [k for k in _NEWER_ONLY if getattr(args, k) is not None]
        if given:
            raise SystemExit(
                "[eiger2] error: "
                + ", ".join("--" + k.replace("_", "-") for k in given)
                + (" applies" if len(given) == 1 else " apply")
                + " to --mode win (the newer profile) only; --mode adj "
                "(--legacy) uses the covariance statistic at --cov-threshold"
            )
        profile = profile_for_mode(mode)
        if args.cov_threshold is not None:
            profile = replace(profile, cov_threshold=args.cov_threshold)
        if args.no_impute:
            profile = replace(profile, impute_row_means=False)
    else:
        given = [k for k in _LEGACY_ONLY if getattr(args, k) not in (None, False)]
        if given:
            raise SystemExit(
                "[eiger2] error: "
                + ", ".join("--" + k.replace("_", "-") for k in given)
                + (" applies" if len(given) == 1 else " apply")
                + " to --mode adj (alias --legacy) only; --mode win (the "
                "default) uses the distant-lag null threshold"
            )
        overrides = {k: getattr(args, k) for k in _NEWER_ONLY
                     if getattr(args, k) is not None}
        profile = replace(profile_for_mode(mode), **overrides)
    shared = {}
    if args.min_cpgs is not None:
        shared["min_cpgs"] = args.min_cpgs
    if args.max_cpg_gap_bp is not None:
        shared["max_cpg_gap_bp"] = args.max_cpg_gap_bp
    if shared:
        profile = replace(profile, **shared)
    config = RegionFdrConfig(
        profile=profile,
        target_fdr=args.target_fdr,
        fdr_replicates=args.fdr_replicates,
        random_seed=args.random_seed,
        permutation_seed=args.permutation_seed,
        mask_mode=args.mask_mode.replace("-", "_"),
        scan_mode=args.scan_mode,
        storage_dtype=_storage_dtype(args),
        min_sample_fraction=args.min_sample_fraction or 0.0,
        discovery_only=args.discovery_only,
        axis_mode=_AXIS_MODES[args.axis_annotations],
        axis_target_fdr=args.target_fdr,
    )
    try:
        config.validate()
    except ValueError as exc:
        raise SystemExit(f"[eiger2] error: {exc}") from None
    return config


def _environment() -> dict:
    import scipy

    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scipy": scipy.__version__,
        "platform": platform.platform(),
    }


def _write_csv(frame: pd.DataFrame, path: Path) -> None:
    frame.to_csv(path, index=False, na_rep="NA")


def command_call(args: argparse.Namespace) -> int:
    # Provenance before the output directory exists, so an in-repository output
    # path cannot make the source tree look dirty.
    git_provenance = _git_provenance()
    config = _config_from_args(args)
    engine = _engine_from_args(args)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    matrix, locations, samples, input_paths = _resolve_inputs(args)
    n_rows, n_samples = matrix.shape
    if engine is None and config.storage_dtype == "float32":
        # Convert before the call so the parsed float64 copy can be freed. A
        # float32 .npy input is already float32 and is not copied.
        matrix = matrix.astype(np.float32, copy=False)
    say = (lambda _m: None) if args.quiet else (
        lambda m: print(f"[eiger2] {m}", file=sys.stderr, flush=True)
    )
    # The inputs are hashed, and a convert record is read, before the compute:
    # a file changed or removed during a long run cannot then cost the run its
    # manifest, and a damaged record is reported in it (M7 item C18g).
    try:
        digests = {p: _sha256(p) for p in input_paths}
    except OSError as exc:
        print(f"[eiger2] error: cannot read an input to hash it: {exc}",
              file=sys.stderr)
        return 1
    try:
        provenance = converted_from(digests)
    except ConvertError as exc:
        provenance = {"error": str(exc)}

    started = time.perf_counter()
    try:
        run = call_coordinated_regions(
            matrix, locations, sample_names=samples, config=config, progress=say,
            coordinate_system=getattr(args, "coordinate_system", "unspecified"),
            execution=ExecutionConfig(fast_paths=getattr(args, "fast_paths",
                                                         "auto"),
                                      threads=getattr(args, "threads", 1),
                                      workers=getattr(args, "workers", 1),
                                      temp_dir=getattr(args, "temp_dir", None),
                                      pipeline=getattr(args, "pipeline", True)),
            **({} if engine is None else {"engine": engine}),
        )
    except (CandidateThresholdError, PermutationScanError, ValueError,
            ImportError, FastPathUnavailable) as exc:
        print(f"[eiger2] error: {exc}", file=sys.stderr)
        return 1
    elapsed = time.perf_counter() - started

    _write_csv(run.regions, out / "regions.csv")
    written = ["regions.csv"]
    if run.manifest["results"]["qvalues_available"] and not args.no_discoveries_table:
        _write_csv(run.discoveries, out / "discoveries.csv")
        written.append("discoveries.csv")
    _write_csv(run.permutations, out / "permutations.csv")
    written.append("permutations.csv")
    if args.save_null_scores and run.null_scores:
        np.savez_compressed(
            out / "null_region_scores.npz",
            **{f"replicate_{i + 1:04d}": s for i, s in enumerate(run.null_scores)},
        )
        written.append("null_region_scores.npz")
    written.append("run_manifest.json")

    manifest = {
        "run_schema": run.manifest["run_schema"],
        "software_version": __version__,
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "command": " ".join(sys.argv),
        "source": {
            **git_provenance,
            "package_path": str(Path(__file__).resolve().parent),
        },
        "inputs": {
            "files": [{"path": str(p), "sha256": digests[p]} for p in input_paths],
            "n_rows": int(n_rows),
            "n_samples": int(n_samples),
            # v2.3.0: inputs.samples and inputs.samples_sha256 (V3-21).
            **run.manifest.get("inputs", {}),
            # v2.3.0: the source of inputs written by eiger2 convert (V3-09).
            **({"converted_from": provenance} if provenance else {}),
        },
        "resolved_configuration": config.to_dict(),
        "environment": _environment(),
        "outputs": written,
        "runtime_seconds": elapsed,
        **{k: v for k, v in run.manifest.items()
           if k not in ("run_schema", "software_version", "inputs")},
    }
    _write_manifest(out, manifest)

    results = run.manifest["results"]
    status = run.manifest["status"]
    print(f"[eiger2] caller     : {config.profile.name} "
          f"(mode {config.profile.mode})")
    print(f"[eiger2] candidates : {results['n_candidates']}")
    if status == "discovery_only":
        print("[eiger2] selected   : not computed (--discovery-only: no "
              "permutation scans, coordination_qvalue is empty)")
    else:
        print(f"[eiger2] selected   : {results['n_selected']} at "
              f"coordination_qvalue <= {config.target_fdr} "
              f"({run.manifest['permutations']['completed']} permutation scans)")
    print(f"[eiger2] status     : {status}")
    axis = run.manifest["axis"]
    if config.axis_mode != "off":
        print(f"[eiger2] axes       : {axis.get('n_axes')} "
              f"({axis['inference_label']})")
    print(f"[eiger2] written to : {out}")
    return 0


# --------------------------------------------------------------------------
# eiger2 annotate
# --------------------------------------------------------------------------


def _read_labels(path: Path) -> pd.DataFrame:
    return _read_table(path, dtype=str, keep_default_na=False)


def _bed_rows(passing: pd.DataFrame, coordinate_system: str, two_stage: bool):
    """BED lines (0-based half-open) of the annotated regions."""

    shift = 1 if coordinate_system == "1-based" else 0
    direction = passing["disc_direction" if two_stage else "direction"]
    for (_, row), sign in zip(passing.iterrows(), direction, strict=True):
        yield (f"{row['chr']}\t{int(row['start']) - shift}\t"
               f"{int(row['end']) - shift}\t{row['region_id']}|{sign}\t0\t.")


def command_annotate(args: argparse.Namespace) -> int:
    """``eiger2 annotate``: group contrasts of called regions."""

    from . import annotate as annotate_module

    contrast = tuple(part.strip() for part in args.contrast.split(","))
    if len(contrast) != 2 or not all(contrast):
        raise SystemExit("[eiger2] error: --contrast takes CASE,REFERENCE "
                         "(delta_beta = CASE - REFERENCE)")
    regions_path = _require_file(Path(args.regions), "--regions")
    labels_path = _require_file(Path(args.labels), "--labels")
    call_manifest_path = regions_path.parent / "run_manifest.json"
    call = (json.loads(call_manifest_path.read_text())
            if call_manifest_path.is_file() else None)
    call_samples = ((call or {}).get("inputs") or {}).get("samples")
    call_cs = ((call or {}).get("input") or {}).get("coordinate_system", "unspecified")
    coordinate_system = args.coordinate_system
    if ("unspecified" not in (coordinate_system, call_cs)
            and coordinate_system != call_cs):
        raise SystemExit(
            f"[eiger2] error: the regions were called on {call_cs} coordinates but "
            f"--coordinate-system says the matrix is {coordinate_system}; convert "
            f"one of them first")
    if coordinate_system == "unspecified":
        coordinate_system = call_cs
    config = annotate_module.AnnotateConfig(
        contrast=contrast,
        pair_column=args.pair_column,
        test=args.test,
        n_permutations=args.n_permutations,
        seed=args.seed,
        select=args.select,
        min_cpg=args.min_cpg,
        min_cpg_frac=args.min_cpg_frac,
        min_samples_frac=args.min_samples_frac,
        min_delta=args.min_delta,
        max_q=None if args.max_q is None or args.max_q >= 1 else args.max_q,
        discovery_split=args.discovery_split,
        validation_split=args.validation_split,
        labels_source=args.labels_source,
        allow_invalid_inference=args.allow_invalid_inference,
    )
    try:
        config.validate()
    except ValueError as exc:
        raise SystemExit(f"[eiger2] error: {exc}") from None

    git_provenance = _git_provenance()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    matrix, locations, samples, input_paths = _resolve_inputs(args)
    regions = pd.read_csv(regions_path)
    labels = _read_labels(labels_path)
    say = (lambda _m: None) if args.quiet else (
        lambda m: print(f"[eiger2] {m}", file=sys.stderr, flush=True))
    started = time.perf_counter()
    try:
        result = annotate_module.annotate_regions(
            regions, matrix, locations, samples, labels, config,
            call_samples=call_samples,
        )
    except ValueError as exc:
        print(f"[eiger2] error: {exc}", file=sys.stderr)
        return 1
    elapsed = time.perf_counter() - started
    for note in result.summary["notes"]:
        say(f"note: {note}")

    _write_csv(result.table, out / "annotations.csv")
    _write_csv(result.passing, out / "annotated_regions.csv")
    with open(out / "annotated_regions.bed", "w") as handle:
        handle.write(f'track name=eiger_annotate description="EIGER annotate '
                     f'{contrast[0]} vs {contrast[1]}; name = region_id|direction"\n')
        for line in _bed_rows(result.passing, coordinate_system, config.two_stage):
            handle.write(line + "\n")
    written = ["annotations.csv", "annotated_regions.csv", "annotated_regions.bed",
               "annotate_summary.json"]
    if args.write_region_betas:
        np.save(out / "region_betas.npy", result.region_values)
        result.table[["region_id"]].to_csv(out / "region_betas_regions.tsv",
                                           sep="\t", index=False)
        pd.DataFrame({"sample": result.region_value_samples}).to_csv(
            out / "region_betas_samples.tsv", sep="\t", index=False)
        written += ["region_betas.npy", "region_betas_regions.tsv",
                    "region_betas_samples.tsv"]
    written.append("annotate_manifest.json")

    digests = {p: _sha256(p) for p in input_paths}
    call_digests = [f.get("sha256") for f in ((call or {}).get("inputs") or {})
                    .get("files", [])]
    summary = {
        **result.summary,
        "call": None if call is None else {
            "mode": call.get("mode"),
            "status": call.get("status"),
            # The run-level local-vs-global indicator (V4-10); the per-region
            # one is axis_effect, carried into annotations.csv.
            "threshold_ratio": call.get("threshold_ratio"),
        },
    }
    (out / "annotate_summary.json").write_text(
        json.dumps(_json_safe(summary), indent=2, default=str))
    manifest = {
        "annotate_schema": annotate_module.ANNOTATE_SCHEMA,
        "software_version": __version__,
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "command": " ".join(sys.argv),
        "source": {**git_provenance,
                   "package_path": str(Path(__file__).resolve().parent)},
        "inputs": {
            "regions": {"path": str(regions_path), "sha256": _sha256(regions_path)},
            "call_manifest": None if call is None else {
                "path": str(call_manifest_path),
                "sha256": _sha256(call_manifest_path)},
            "labels": {"path": str(labels_path), "sha256": _sha256(labels_path)},
            "files": [{"path": str(p), "sha256": digests[p]} for p in input_paths],
            "n_rows": int(matrix.shape[0]),
            "samples": [str(s) for s in samples],
            "samples_sha256": samples_sha256(samples),
        },
        "same_matrix_as_call": (
            None if not call_digests
            else sorted(digests.values()) == sorted(call_digests)),
        "coordinate_system": coordinate_system,
        **result.details,
        "environment": _environment(),
        "outputs": written,
        "runtime_seconds": elapsed,
    }
    (out / "annotate_manifest.json").write_text(
        json.dumps(_json_safe(manifest), indent=2, default=str))

    counts = result.summary["counts"]
    print(f"[eiger2] regions    : {counts['selected_regions']} "
          f"({args.select}) of {counts['input_regions']}")
    print(f"[eiger2] test       : {result.details['test']} "
          f"({result.details['inference']})")
    print(f"[eiger2] assessable : {counts['assessable']}; BH family "
          f"{result.summary['bh_family']['size']}")
    if config.two_stage:
        print(f"[eiger2] replicated : {counts['replicated']} "
              f"(strong {counts['strong']})")
    print(f"[eiger2] annotated  : {counts['annotated']}")
    print(f"[eiger2] written to : {out}")
    return 0


# --------------------------------------------------------------------------
# eiger2 convert
# --------------------------------------------------------------------------


def command_convert(args: argparse.Namespace) -> int:
    """Parse a text input once and save it for ``eiger2 call --betas X.npy``.

    The input is read by the very functions ``eiger2 call`` uses, so the saved
    values are the ones a text-input run analyses (V3-09). Nothing is written
    until the input has been read and, with ``--codes``, the codes proven
    exact.
    """

    out = Path(args.out)
    if not _is_npy(out) or out.name.lower().endswith(".codes.npy"):
        raise SystemExit("[eiger2] error: --out must name the .npy matrix to "
                         "write, for example --out betas.npy")
    if args.betas and _is_npy(Path(args.betas)):
        raise SystemExit(f"[eiger2] error: --betas {args.betas} is already a "
                         f".npy matrix")
    paths = convert_paths(out)
    roles = ["matrix", "samples", "locations", "record"]
    if args.codes:
        roles += ["codes", "lut"]
    # Codes of an earlier conversion would not match the new matrix: they are
    # refused like any other file, and removed with --force (M7 item C18d).
    stale = [] if args.codes else [paths[r] for r in ("codes", "lut")
                                   if paths[r].exists()]
    existing = [str(paths[role]) for role in roles if paths[role].exists()]
    existing += [str(path) for path in stale]
    if existing and not args.force:
        raise SystemExit(f"[eiger2] error: would overwrite {', '.join(existing)}; "
                         f"pass --force to replace")

    matrix, locations, samples, input_paths = _resolve_inputs(args)
    # The conversion eiger2 call applies in memory (astype), so a float32 file
    # holds exactly what a --storage-dtype float32 run analyses.
    stored = np.ascontiguousarray(matrix, dtype=np.dtype(args.storage_dtype))
    del matrix
    codes = lut = None
    if args.codes:
        result = build_codes(stored)
        if isinstance(result, str):
            raise SystemExit(f"[eiger2] error: --codes: {result}. Convert "
                             f"without --codes; {paths['matrix'].name} alone "
                             f"is exact")
        codes, lut = result

    paths["matrix"].parent.mkdir(parents=True, exist_ok=True)
    for path in stale:
        path.unlink(missing_ok=True)
    np.save(paths["matrix"], stored)
    write_samples(paths["samples"], samples)
    locations.to_csv(paths["locations"], sep="\t", index=False)
    if codes is not None:
        np.save(paths["codes"], codes)
        np.save(paths["lut"], lut)
    # The sample list and coordinates must read back as they were parsed.
    if (read_samples(paths["samples"]) != samples
            or not _load_locations(paths["locations"]).equals(locations)):
        for role in roles:
            paths[role].unlink(missing_ok=True)
        raise SystemExit(
            "[eiger2] error: the sample names or coordinates do not read back "
            "identically from TSV; nothing was written. Run eiger2 call on the "
            "text input instead"
        )

    n_distinct = int((~np.isnan(lut)).sum()) if lut is not None else None
    written = [role for role in roles if role != "record"]
    record = {
        "format": CONVERT_FORMAT,
        "software_version": __version__,
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "command": " ".join(sys.argv),
        "source": {
            "files": [{"path": str(p), "sha256": _sha256(p)} for p in input_paths],
            "n_rows": int(stored.shape[0]),
            "n_samples": int(stored.shape[1]),
            "samples_sha256": samples_sha256(samples),
        },
        "storage_dtype": args.storage_dtype,
        "dtype": str(stored.dtype),
        "shape": [int(n) for n in stored.shape],
        "codes": {"written": codes is not None, "n_distinct_values": n_distinct},
        "outputs": {role: {"file": paths[role].name,
                           "sha256": _sha256(paths[role])} for role in written},
    }
    paths["record"].write_text(json.dumps(record, indent=2))

    print(f"[eiger2] converted  : {stored.shape[0]} CpGs x {stored.shape[1]} "
          f"samples, {stored.dtype}")
    for role in roles:
        print(f"[eiger2] {role:11s}: {paths[role]}")
    betas = paths["codes"] if codes is not None else paths["matrix"]
    lut_option = f" --lut {paths['lut']}" if codes is not None else ""
    dtype_option = (" --storage-dtype float32"
                    if args.storage_dtype == "float32" else "")
    print(f"[eiger2] use with   : eiger2 call --betas {betas}{lut_option} "
          f"--samples {paths['samples']} --locations {paths['locations']}"
          f"{dtype_option} --out ...")
    return 0


# --------------------------------------------------------------------------
# eiger2 compare
# --------------------------------------------------------------------------


def _overlap_summary(
    a: pd.DataFrame, b: pd.DataFrame, label_a: str, label_b: str
) -> pd.DataFrame:
    """Base-pair overlap between two region sets, computed on coordinates.

    Interval-based rather than index-based, so it works on outputs produced by
    separate runs and does not require the two to share a CpG indexing.
    """

    def intervals(frame: pd.DataFrame) -> dict:
        by_chrom: dict = {}
        for chrom, block in frame.groupby("chr"):
            order = np.argsort(block["start"].to_numpy())
            spans = block[["start", "end"]].to_numpy(dtype=np.int64)[order]
            merged = []
            for start, end in spans:
                if merged and start <= merged[-1][1]:
                    merged[-1][1] = max(merged[-1][1], end)
                else:
                    merged.append([start, end])
            by_chrom[chrom] = np.array(merged, dtype=np.int64)
        return by_chrom

    ia, ib = intervals(a), intervals(b)
    covered_a = sum(int((v[:, 1] - v[:, 0]).sum()) for v in ia.values())
    covered_b = sum(int((v[:, 1] - v[:, 0]).sum()) for v in ib.values())

    shared = 0
    for chrom, va in ia.items():
        vb = ib.get(chrom)
        if vb is None or not len(va) or not len(vb):
            continue
        i = j = 0
        while i < len(va) and j < len(vb):
            lo = max(va[i, 0], vb[j, 0])
            hi = min(va[i, 1], vb[j, 1])
            if hi > lo:
                shared += int(hi - lo)
            if va[i, 1] < vb[j, 1]:
                i += 1
            else:
                j += 1

    union = covered_a + covered_b - shared
    return pd.DataFrame([{
        f"{label_a}_regions": len(a),
        f"{label_b}_regions": len(b),
        f"{label_a}_bp": covered_a,
        f"{label_b}_bp": covered_b,
        "shared_bp": shared,
        "jaccard_bp": shared / union if union else float("nan"),
        f"{label_b}_bp_recovered_by_{label_a}": (
            shared / covered_b if covered_b else float("nan")
        ),
        f"{label_a}_bp_recovered_by_{label_b}": (
            shared / covered_a if covered_a else float("nan")
        ),
    }])


def _selected_rows(frame: pd.DataFrame) -> pd.DataFrame:
    """Rows a caller reported as selected; unavailable counts as not selected."""

    for column in ("coordination_selected", "significant"):
        if column in frame.columns:
            flags = frame[column].astype("boolean").fillna(False).astype(bool)
            return frame[flags.to_numpy()]
    return frame


def _read_regions(path: Path) -> pd.DataFrame:
    """A ``regions.csv`` with ``chr`` as text: numeric-only chromosomes
    would otherwise not match the same names in a file that also has X
    (M7 item C16)."""

    frame = pd.read_csv(path, dtype={"chr": str})
    if "chr" in frame.columns and frame["chr"].isna().any():
        frame["chr"] = pd.read_csv(path, usecols=["chr"], dtype=str,
                                   keep_default_na=False)["chr"].to_numpy()
    return frame


def command_compare(args: argparse.Namespace) -> int:
    """Overlap of the selected regions of two existing ``regions.csv`` files."""

    if not (args.regions_a and args.regions_b):
        raise SystemExit(
            "[eiger2] error: compare needs --regions-a and --regions-b (two "
            "existing regions.csv files). To compare the modes, run "
            "`eiger2 call` once with --mode win and once with --mode adj."
        )
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    a = _read_regions(Path(args.regions_a))
    b = _read_regions(Path(args.regions_b))
    if not args.all_candidates:
        a, b = _selected_rows(a), _selected_rows(b)
    summary = _overlap_summary(a, b, args.label_a, args.label_b)
    summary.to_csv(out / "comparison_summary.csv", index=False)
    print(summary.round(4).to_string(index=False))
    print(f"[eiger2] written to : {out}")
    return 0


# --------------------------------------------------------------------------
# parser
# --------------------------------------------------------------------------

#: Historical options and the reason each is no longer accepted.
RETIRED_OPTIONS: dict[str, str] = {
    "--null-mode": "there is one candidate-threshold null (the distant-lag "
                   "quantile); remove --null-mode",
    "--region-null-mode": "the member-step/lag region nulls were replaced by the "
                          "per-CpG permutation FDR; set its size with "
                          "--fdr-replicates (default 99)",
    "--n-lag-draws": "the member-step region null was removed; the permutation "
                     "FDR is sized with --fdr-replicates",
    "--edge-threshold": "the newer profile's candidate threshold is always the "
                        "distant-lag quantile; observed-quantile thresholds were "
                        "removed",
    "--support-binned-threshold": "support-binned candidate thresholds were "
                                  "removed from the supported method",
    "--support-bins": "support-binned candidate thresholds were removed from the "
                      "supported method",
    "--fdr-decision": "the only decision rule is coordination_qvalue <= "
                      "--target-fdr; there is no upper-bound decision",
    "--no-confirm": "the dip/split confirmation tier is not part of the "
                    "supported method; use --axis-annotations off to skip the "
                    "secondary axis columns",
    "--biological-support-policy": "the five-class biological support layer is "
                                   "not part of the supported method",
    "--min-prevalence-samples": "prevalence filters no longer change primary "
                                "calls; filter regions.csv downstream if needed",
    "--compute-posterior": "posterior/local-FDR scores were removed; use "
                           "coordination_qvalue",
    "--delta-threshold": "the legacy delta/effect criteria are no longer "
                         "computed; --legacy runs the covariance statistic at "
                         "--cov-threshold inside the permutation FDR",
    "--max-gap-edges": "failing-edge bridges are not part of the supported "
                       "method (always 0)",
}


#: ``eiger2 annotate --test`` choices (``eiger2.annotate.TESTS``).
TEST_CHOICES = ("auto", "paired-t", "welch", "wilcoxon", "mwu", "permutation")

_LEGACY_WITH_WIN = ("--legacy is an alias of --mode adj and cannot be combined "
                    "with --mode win")


class _ModeAction(argparse.Action):
    """``--mode``: rejects ``--mode win`` together with ``--legacy``."""

    def __call__(self, parser, namespace, values, option_string=None):
        if values == "win" and getattr(namespace, "legacy", False):
            parser.error(_LEGACY_WITH_WIN)
        setattr(namespace, self.dest, values)


class _LegacyAction(argparse.Action):
    """``--legacy``: a silent alias of ``--mode adj``; ``--mode win`` conflicts."""

    def __init__(self, option_strings, dest, **kwargs):
        super().__init__(option_strings, dest, nargs=0, default=False, **kwargs)

    def __call__(self, parser, namespace, values, option_string=None):
        if getattr(namespace, "mode", None) == "win":
            parser.error(_LEGACY_WITH_WIN)
        setattr(namespace, self.dest, True)


class _RetiredOption(argparse.Action):
    def __call__(self, parser, namespace, values, option_string=None):
        parser.error(
            f"{option_string} is no longer supported: "
            f"{RETIRED_OPTIONS[option_string]}"
        )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="eiger2",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--version", action="version",
                        version=f"eiger {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    call = sub.add_parser(
        "call", help="find coordinated regions and their coordination FDR",
        description="Find regions of coordinated methylation and estimate their "
                    "coordination FDR with complete per-CpG permutation scans.",
    )
    inputs = call.add_argument_group("inputs")
    inputs.add_argument("--matrix",
                        help="single table with coordinate columns AND samples "
                             "(chr, start[, end/strand], then one column per "
                             "sample). Use instead of --betas/--locations.")
    inputs.add_argument("--betas",
                        help="CpG-by-sample matrix, no coordinates: a TSV/CSV "
                             "(optionally .gz), or a .npy from eiger2 convert "
                             "(then also --samples)")
    inputs.add_argument("--locations",
                        help="coordinates for --betas: chr/start[/end], or a "
                             "headerless 3-column BED")
    inputs.add_argument("--locations-no-header", dest="locations_no_header",
                        action="store_true",
                        help="the coordinate file has no header row")
    inputs.add_argument("--samples",
                        help="with a .npy --betas: a TSV whose 'sample' column "
                             "names the matrix columns in order (X.samples.tsv "
                             "from eiger2 convert)")
    inputs.add_argument("--lut",
                        help="with uint8 codes as --betas (X.codes.npy): their "
                             "lookup table, X.lut.npy")
    inputs.add_argument("--coordinate-system", dest="coordinate_system",
                        choices=list(COORDINATE_SYSTEMS), default="unspecified",
                        help="what the input coordinates mean: '1-based', "
                             "'0-based' or 'unspecified' (default). Metadata "
                             "only, recorded as input.coordinate_system in "
                             "run_manifest.json; coordinates are used as given "
                             "and no result changes")
    inputs.add_argument("--out", required=True, help="output directory")
    inputs.add_argument("--min-sample-fraction", dest="min_sample_fraction",
                        type=float, default=None,
                        help="drop CpGs observed in fewer than this fraction of "
                             "samples before analysis (default: keep all)")

    fdr = call.add_argument_group("coordination FDR")
    fdr.add_argument("--mode", choices=sorted(MODES), action=_ModeAction,
                     default=None,
                     help="'win' (default): a windowed pairwise-complete "
                          "statistic (correlation unless --statistic "
                          "covariance) with a distant-lag null threshold "
                          "(profile 'newer'); 'adj': the original covariance "
                          "of adjacent CpGs at a fixed --cov-threshold on "
                          "row-mean imputed values (profile 'legacy'; needs "
                          "the [legacy] extra). Both use the same permutation "
                          "FDR")
    fdr.add_argument("--legacy", action=_LegacyAction,
                     help="alias of --mode adj, kept for existing scripts "
                          "(--mode adj is preferred)")
    fdr.add_argument("--target-fdr", dest="target_fdr", type=float, default=0.05,
                     help="select regions with coordination_qvalue <= this "
                          "(default 0.05)")
    fdr.add_argument("--fdr-replicates", dest="fdr_replicates", type=int,
                     default=DEFAULT_FDR_REPLICATES,
                     help="B, the number of complete permutation scans behind "
                          "coordination_qvalue (default 99)")
    fdr.add_argument("--permutation-seed", dest="permutation_seed", type=int,
                     default=1,
                     help="seed of the generator that permutes samples within "
                          "each CpG row (default 1)")
    fdr.add_argument("--random-seed", dest="random_seed", type=int, default=1,
                     help="internal scan seed: the observed scan uses it, "
                          "permutation scan b uses it + b (default 1)")
    fdr.add_argument("--mask-mode", dest="mask_mode",
                     choices=["values-with-mask", "mask-fixed"],
                     default="values-with-mask",
                     help="'values-with-mask' (default) permutes each row's "
                          "values and missingness together; 'mask-fixed' keeps "
                          "missing positions and permutes observed values only "
                          "(assumes exchangeability given the observation mask)")
    fdr.add_argument("--discovery-only", dest="discovery_only",
                     action="store_true",
                     help="observed scan only: candidates and scores, no "
                          "permutation scans, empty coordination_qvalue")

    caller = call.add_argument_group("caller settings (validated at defaults)")
    caller.add_argument("--min-cpgs", dest="min_cpgs", type=int, default=None,
                        help="minimum region length in CpGs (default 4)")
    caller.add_argument("--max-cpg-gap-bp", dest="max_cpg_gap_bp", type=int,
                        default=None,
                        help="largest gap in bp between adjacent CpGs of one "
                             "region (default 300)")
    caller.add_argument("--statistic", choices=["correlation", "covariance"],
                        default=None, help="--mode win: statistic "
                                           "(default correlation)")
    caller.add_argument("--window", type=int, default=None,
                        help="--mode win: CpGs per co-variation window "
                             "(default 4)")
    caller.add_argument("--null-quantile", dest="null_quantile", type=float,
                        default=None,
                        help="--mode win: quantile of the distant-lag null "
                             "used as the scan threshold (default 0.995)")
    caller.add_argument("--null-replicates", dest="null_replicates", type=int,
                        default=None,
                        help="--mode win: internal distant-lag draws per scan "
                             "that set the scan threshold (default 8); not the "
                             "permutation count, which is --fdr-replicates")
    caller.add_argument("--null-min-lag", dest="null_min_lag", type=int,
                        default=None,
                        help="--mode win: minimum distant lag in CpG rows "
                             "(default 1000)")
    caller.add_argument("--cov-threshold", dest="cov_threshold", type=float,
                        default=None,
                        help="--mode adj: fixed covariance threshold (default "
                             "0.01)")
    caller.add_argument("--no-impute", dest="no_impute", action="store_true",
                        help="--mode adj: complete-case covariance without "
                             "row-mean imputation (non-default)")

    axis = call.add_argument_group("secondary axis annotations")
    axis.add_argument("--axis-annotations", dest="axis_annotations",
                      choices=list(_AXIS_MODES), default="descriptive",
                      help="'descriptive' (default): axis effect and its "
                           "uncertainty; 'off'; 'experimental-inference': also "
                           "axis_pvalue/axis_qvalue/axis_supported for regions "
                           "with >= 200 tested samples -- EXPERIMENTAL, checked "
                           "only with one retained axis and complete data. "
                           "Never changes primary calls.")

    run = call.add_argument_group("resources and output")
    run.add_argument("--scan-mode", dest="scan_mode",
                     choices=["chromosome", "whole"], default="chromosome",
                     help="'chromosome' (default) computes each scan one "
                          "chromosome at a time to bound memory; 'whole' scans "
                          "the whole matrix at once")
    run.add_argument("--storage-dtype", dest="storage_dtype",
                     choices=["float64", "float32"], default=None,
                     help="in-memory precision of the matrix and its permuted "
                          "copy; peak-memory savings vary (default float64; "
                          "float32 with --engine v3)")
    run.add_argument("--engine", choices=["v2", "v3"], default="v2",
                     help="'v2' (default): the released code. 'v3': the "
                          "research engine for --mode win (opt-in; keyed "
                          "random stream, float32 storage by default, uint8 "
                          "codes read without decoding). Its results agree "
                          "with v2 within seed-to-seed noise but are not "
                          "identical to it. Not available with --mode adj "
                          "(--legacy). Needs numba.")
    run.add_argument("--engine-s0", dest="engine_s0", type=float, default=None,
                     help="--engine v3: variance offset s0 of the pair "
                          "statistic, covariance / sqrt((v_i + s0)(v_j + s0)) "
                          "(default 0: the correlation)")
    run.add_argument("--engine-lag-rows", dest="engine_lag_rows", default=None,
                     metavar="L1,L2,...",
                     help="--engine v3: fixed lags in CpG rows for the null "
                          "threshold, instead of the random draws")
    run.add_argument("--engine-chrom-padding", dest="engine_chrom_padding",
                     choices=["v2", "none"], default=None,
                     help="--engine v3: 'v2' (default) lets a chromosome's "
                          "first and last windows read the neighbouring "
                          "chromosome's rows, as v2 does; 'none' stops "
                          "windows at the chromosome")
    run.add_argument("--engine-chunk-rows", dest="engine_chunk_rows", type=int,
                     default=None,
                     help="--engine v3: rows per unit of threaded work "
                          "(default 4096); no result depends on it")
    run.add_argument("--engine-memory-cap-gib", dest="engine_memory_cap_gib",
                     type=float, default=None,
                     help="--engine v3: memory the run may plan to use "
                          "(default 48; lowered to 90%% of a cgroup limit and "
                          "75%% of RAM). A run that needs more stops before "
                          "it starts")
    run.add_argument("--engine-no-exact-skips", dest="engine_exact_skips",
                     action="store_false",
                     help="--engine v3: compute every pair statistic, also "
                          "those that cannot reach an output (same results, "
                          "slower; for checking)")
    run.add_argument("--no-discoveries-table", dest="no_discoveries_table",
                     action="store_true",
                     help="do not write discoveries.csv")
    run.add_argument("--save-null-scores", dest="save_null_scores",
                     action="store_true",
                     help="also write every permutation scan's region scores "
                          "to null_region_scores.npz")
    run.add_argument("--quiet", action="store_true",
                     help="no progress messages on stderr")
    run.add_argument("--fast-paths", dest="fast_paths",
                     choices=["auto", "off", "require"], default="auto",
                     help="compiled numba kernels, bit-identical to the numpy "
                          "code: 'auto' (default) uses them when numba is "
                          "installed and their self-test passes, else the "
                          "numpy code; 'off' always the numpy code; 'require' "
                          "stops if a kernel cannot be used. Results are the "
                          "same in every mode.")
    run.add_argument("--threads", dest="threads", type=_count_or_auto, default=1,
                     metavar="N|auto",
                     help="numba threads for the compiled pair kernels "
                          "(default 1). The results are the same for every N. "
                          "Needs the compiled kernels (not --fast-paths off) "
                          "and at most NUMBA_NUM_THREADS (default: the number "
                          "of cores). 'auto': the CPUs this run may use "
                          "(SLURM_CPUS_PER_TASK in a Slurm job) divided by "
                          "--workers; 1 if --workers is auto.")
    run.add_argument("--workers", dest="workers", type=_count_or_auto, default=1,
                     metavar="N|auto",
                     help="worker processes for the permutation scans "
                          "(default 1: none). Each uses --threads threads and "
                          "shares the matrix as a read-only memory map. The "
                          "results are the same for every N. 'auto': as many "
                          "as the CPUs and a memory budget of min(48 GiB, 90%% "
                          "of a cgroup limit, 75%% of RAM) minus 6 GiB allow.")
    run.add_argument("--temp-dir", dest="temp_dir", default=None, metavar="DIR",
                     help="directory for the workers' temporary copy of the "
                          "analysed matrix, written only when the input is not "
                          "already a memory-mappable .npy in the analysed "
                          "order and precision (default: the system temporary "
                          "directory); deleted at the end, also after "
                          "Ctrl-C or SIGTERM (Slurm time limit, scancel). "
                          "After SIGKILL (kill -9, an out-of-memory kill) the "
                          "workers stop within about a second, but the "
                          "eiger2-workers-* folder stays: in a batch job, "
                          "use job-local scratch")
    run.add_argument("--no-pipeline", dest="pipeline", action="store_false",
                     help="draw each permutation only when its scan starts, "
                          "instead of on a second thread while the previous "
                          "one is scanned (same results; for diagnosis)")

    retired = call.add_argument_group("retired options (rejected with a reason)")
    for option in RETIRED_OPTIONS:
        retired.add_argument(option, action=_RetiredOption, nargs="?",
                             help=argparse.SUPPRESS)
    call.set_defaults(func=command_call)

    annotate = sub.add_parser(
        "annotate", help="group contrasts (delta beta, test, q-value) of called "
                         "regions",
        description="Attach group labels to the regions of an eiger2 call run. "
                    "Each region's CpGs are found in the matrix by coordinates; "
                    "delta_beta = mean(CASE) - mean(REFERENCE), or the mean "
                    "paired difference with --pair-column. On the samples used "
                    "for calling, delta_beta is inflated and the results are "
                    "not replication: use two-stage mode (--discovery-split, "
                    "--validation-split) for held-out testing.",
    )
    a_in = annotate.add_argument_group("inputs")
    a_in.add_argument("--regions", required=True,
                      help="regions.csv (or discoveries.csv) of an eiger2 call "
                           "run; its run_manifest.json is read from the same "
                           "directory when present")
    a_in.add_argument("--matrix", help="single table with coordinates and samples")
    a_in.add_argument("--betas", help="CpG-by-sample matrix (text or .npy)")
    a_in.add_argument("--locations", help="coordinates for --betas")
    a_in.add_argument("--locations-no-header", dest="locations_no_header",
                      action="store_true", help="the coordinate file has no header")
    a_in.add_argument("--samples", help="with a .npy --betas: its sample list")
    a_in.add_argument("--lut", help="with uint8 codes as --betas: X.lut.npy")
    a_in.add_argument("--storage-dtype", dest="storage_dtype",
                      choices=["float64", "float32"], default="float64",
                      help="with a .npy --betas: 'float32' reads a float32 "
                           "matrix (or a float32 --lut) as stored; values are "
                           "averaged in float64 (default float64)")
    a_in.add_argument("--coordinate-system", dest="coordinate_system",
                      choices=list(COORDINATE_SYSTEMS), default="unspecified",
                      help="what the matrix coordinates mean (default: as the "
                           "call recorded); used for the BED output")
    a_in.add_argument("--labels", required=True,
                      help="TSV/CSV with columns sample, group, and optionally a "
                           "pair column and 'split'")
    a_in.add_argument("--labels-source", dest="labels_source",
                      choices=["external", "derived"], default="external",
                      help="'derived': the labels came from the data (for "
                           "example clusters); then p- and q-values are left "
                           "missing unless two-stage")
    a_in.add_argument("--allow-invalid-inference", dest="allow_invalid_inference",
                      action="store_true",
                      help="with --labels-source derived: keep p- and q-values, "
                           "labelled invalid_for_inference")
    a_test = annotate.add_argument_group("contrast and test")
    a_test.add_argument("--contrast", required=True,
                        help="CASE,REFERENCE: delta_beta = CASE - REFERENCE")
    a_test.add_argument("--pair-column", dest="pair_column", default=None,
                        help="labels column pairing samples (one CASE and one "
                             "REFERENCE per pair), e.g. donor")
    a_test.add_argument("--test", choices=["default", *TEST_CHOICES],
                        default="default",
                        help="'default': 'permutation' on the calling samples, "
                             "'auto' (paired-t with pairs, else welch) on held-out "
                             "samples and in two-stage mode")
    a_test.add_argument("--n-permutations", dest="n_permutations", type=int,
                        default=9999,
                        help="label permutations or sign flips (default 9999; "
                             "all of them when there are fewer)")
    a_test.add_argument("--seed", type=int, default=1,
                        help="seed of the permutations (default 1)")
    a_test.add_argument("--select", choices=["selected", "all"], default="selected",
                        help="'selected' (default): regions with "
                             "coordination_selected; 'all': every candidate")
    a_test.add_argument("--min-cpg", dest="min_cpg", type=int, default=2,
                        help="a sample's region value needs at least this many "
                             "observed CpGs (default 2) ...")
    a_test.add_argument("--min-cpg-frac", dest="min_cpg_frac", type=float,
                        default=0.5,
                        help="... and this fraction of the region's CpGs "
                             "(default 0.5)")
    a_test.add_argument("--min-samples-frac", dest="min_samples_frac", type=float,
                        default=0.8,
                        help="a region is assessable when usable pairs (or "
                             "samples per group) are at least this fraction of "
                             "those labelled (default 0.8)")
    a_test.add_argument("--min-delta", dest="min_delta", type=float, default=0.10,
                        help="effect filter |delta_beta| (default 0.10); in "
                             "two-stage mode applied to the discovery effect "
                             "before BH")
    a_test.add_argument("--max-q", dest="max_q", type=float, default=0.05,
                        help="q-value filter for annotated_regions.csv (default "
                             "0.05; 1 disables)")
    a_test.add_argument("--discovery-split", dest="discovery_split", default=None,
                        help="two-stage mode: the 'split' value of the discovery "
                             "samples")
    a_test.add_argument("--validation-split", dest="validation_split",
                        default=None,
                        help="two-stage mode: the 'split' value of the held-out "
                             "samples")
    a_out = annotate.add_argument_group("output")
    a_out.add_argument("--write-region-betas", dest="write_region_betas",
                       action="store_true",
                       help="also write the region x sample values "
                            "(region_betas.npy with two index TSVs)")
    a_out.add_argument("--out", required=True, help="output directory")
    a_out.add_argument("--quiet", action="store_true",
                       help="no notes on stderr")
    annotate.set_defaults(func=command_annotate)

    convert = sub.add_parser(
        "convert", help="save a text matrix as .npy for faster eiger2 call runs",
        description="Parse --betas/--locations (or --matrix) exactly as eiger2 "
                    "call does and save the values as X.npy, with "
                    "X.samples.tsv, X.locations.tsv and X.convert.json "
                    "(provenance). eiger2 call --betas X.npy --samples "
                    "X.samples.tsv --locations X.locations.tsv then analyses "
                    "the same values bit for bit.",
    )
    convert.add_argument("--matrix",
                         help="single table with coordinate columns AND samples")
    convert.add_argument("--betas", help="CpG-by-sample text matrix")
    convert.add_argument("--locations", help="coordinates for --betas")
    convert.add_argument("--locations-no-header", dest="locations_no_header",
                         action="store_true",
                         help="the coordinate file has no header row")
    convert.add_argument("--out", required=True,
                         help="the .npy matrix to write, e.g. betas.npy; the "
                              "other files take its name (betas.samples.tsv, "
                              "...)")
    convert.add_argument("--storage-dtype", dest="storage_dtype",
                         choices=["float64", "float32"], default="float64",
                         help="'float64' (default); 'float32' halves the file "
                              "and must then be called with --storage-dtype "
                              "float32")
    convert.add_argument("--codes", action="store_true",
                         help="also write uint8 codes X.codes.npy and their "
                              "lookup table X.lut.npy; refused unless exact "
                              "(at most 255 distinct values)")
    convert.add_argument("--force", action="store_true",
                         help="replace existing output files")
    convert.set_defaults(func=command_convert)

    compare = sub.add_parser(
        "compare", help="overlap of two existing regions.csv files",
    )
    compare.add_argument("--regions-a", dest="regions_a", required=False,
                         help="an existing regions.csv")
    compare.add_argument("--regions-b", dest="regions_b", required=False,
                         help="a second existing regions.csv")
    compare.add_argument("--label-a", dest="label_a", default="A")
    compare.add_argument("--label-b", dest="label_b", default="B")
    compare.add_argument("--all-candidates", dest="all_candidates",
                         action="store_true",
                         help="compare every candidate, not only selected rows")
    compare.add_argument("--out", required=True, help="output directory")
    compare.set_defaults(func=command_compare)

    check = sub.add_parser(
        "selftest",
        help="check this installation: the random streams and the compiled "
             "fast paths",
        description="Compare numpy's random streams with the reference digests "
                    "and run the fast-path self-test (each compiled kernel "
                    "against the numpy code, bit for bit, over a fixed table "
                    "of shapes). Prints a JSON report.",
    )
    check.add_argument("--require", action="store_true",
                       help="exit 1 unless the random streams match and every "
                            "fast path passed")
    check.add_argument("--cached", action="store_true",
                       help="reuse a cached self-test verdict for this "
                            "installation and CPU instead of re-running it")
    check.set_defaults(func=command_selftest)
    return parser


def command_selftest(args: argparse.Namespace) -> int:
    from . import fastpath
    from .runinfo import rng_stream_check

    streams = rng_stream_check()
    report = {"eiger": __version__, "numpy": np.__version__,
              "random_streams": streams,
              "fast_paths": fastpath.selftest(use_cache=args.cached)}
    print(json.dumps(report, indent=2, sort_keys=True, default=str))
    kernels = report["fast_paths"]["kernels"]
    passed = all(v["status"] == "passed" for v in kernels.values())
    ok = bool(streams.get("rng_stream_matches_reference")) and passed
    print(f"[eiger2] selftest: random streams "
          f"{'match' if streams.get('rng_stream_matches_reference') else 'DIFFER'}; "
          + ", ".join(f"{k} {v['status']}" for k, v in kernels.items()),
          file=sys.stderr)
    return 0 if ok or not args.require else 1


#: Characters that word processors and some terminals substitute for "--".
_DASH_LOOKALIKES = ("\u2014", "\u2013", "\u2012", "\u2212")


def _normalise_dashes(argv: list[str]) -> list[str]:
    """Rewrite em-dash and en-dash option prefixes to a plain double hyphen.

    Copying a command out of a document or chat window frequently converts
    ``--matrix`` to ``—matrix``. argparse then reports it as an unrecognised
    positional argument, which is an unhelpful way to learn about a typographic
    substitution.
    """

    fixed, substituted = [], []
    for token in argv:
        original = token
        for dash in _DASH_LOOKALIKES:
            if token.startswith(dash):
                token = "--" + token[len(dash):]
                break
        if token != original:
            substituted.append((original, token))
        fixed.append(token)
    if substituted:
        for before, after in substituted:
            print(f"[eiger2] note: read '{before}' as '{after}' "
                  f"(the leading character was an en/em dash, not two hyphens)")
    return fixed


def main(argv: Iterable[str] | None = None) -> int:
    raw = list(argv) if argv is not None else sys.argv[1:]
    args = build_parser().parse_args(_normalise_dashes(raw))
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
