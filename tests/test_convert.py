"""``eiger2 convert`` and ``.npy`` input to ``eiger2 call`` (P7, V3-09).

A converted matrix must hold exactly the values the text reader produces, so
that a ``.npy`` run is identical to a text run. uint8 codes exist only when
they decode bit for bit. The call manifest traces converted inputs back to the
text files they came from.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Python"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from region_fdr_data import make_dataset  # noqa: E402

import eiger2.convert as convert  # noqa: E402
from eiger2 import cli  # noqa: E402
from eiger2.convert import (  # noqa: E402
    NAN_CODE,
    ConvertError,
    build_codes,
    convert_paths,
    decode_codes,
    load_npy_matrix,
    read_samples,
    write_samples,
)

TOOL = Path(__file__).resolve().parents[1] / "tools" / "compare_runs.py"


def _compare_runs():
    spec = importlib.util.spec_from_file_location("compare_runs", TOOL)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.compare_runs


def _write_text(root: Path, *, decimals: int, seed: int = 4401) -> dict[str, Path]:
    betas, locations = make_dataset(seed=seed, n_samples=9, shuffle_rows=True,
                                    chromosomes=(("chr1", 3_050), ("chr2", 200)))
    root.mkdir(parents=True, exist_ok=True)
    # Sample names that pandas would read as missing or numbers by default.
    samples = ["NA", "1", "S 3", *[f"S{i}" for i in range(4, 10)]]
    frame = pd.DataFrame(np.round(betas, decimals), columns=samples)
    frame.to_csv(root / "betas.tsv", sep="\t", index=False, na_rep="NA",
                 float_format=f"%.{decimals}f")
    locations.to_csv(root / "cpgs.tsv", sep="\t", index=False)
    pd.concat([locations, frame], axis=1).to_csv(
        root / "matrix.tsv", sep="\t", index=False, na_rep="NA",
        float_format=f"%.{decimals}f",
    )
    return {"betas": root / "betas.tsv", "locations": root / "cpgs.tsv",
            "matrix": root / "matrix.tsv"}


@pytest.fixture(scope="module")
def text(tmp_path_factory):
    return _write_text(tmp_path_factory.mktemp("text4"), decimals=4)


@pytest.fixture(scope="module")
def text2dp(tmp_path_factory):
    return _write_text(tmp_path_factory.mktemp("text2"), decimals=2, seed=4402)


def _convert(text, out: Path, *extra) -> dict[str, Path]:
    assert cli.main(["convert", "--betas", str(text["betas"]), "--locations",
                     str(text["locations"]), "--out", str(out), *extra]) == 0
    return convert_paths(out)


# --------------------------------------------------------------------------
# what convert writes
# --------------------------------------------------------------------------


def test_convert_saves_the_values_the_text_reader_produces(text, tmp_path):
    paths = _convert(text, tmp_path / "x.npy")
    matrix, locations, samples = cli.load_inputs(text["betas"], text["locations"])
    saved = np.load(paths["matrix"])
    assert saved.dtype == np.float64 and saved.flags.c_contiguous
    assert saved.tobytes() == np.ascontiguousarray(matrix).tobytes()
    assert read_samples(paths["samples"]) == samples == [
        "NA", "1", "S 3", *[f"S{i}" for i in range(4, 10)]]
    assert cli._load_locations(paths["locations"]).equals(locations)
    assert not paths["codes"].exists() and not paths["lut"].exists()


def test_convert_record_names_sources_and_outputs(text, tmp_path):
    paths = _convert(text, tmp_path / "x.npy")
    record = json.loads(paths["record"].read_text())
    assert record["format"] == "eiger.convert/1"
    assert [f["sha256"] for f in record["source"]["files"]] == [
        cli._sha256(text["betas"]), cli._sha256(text["locations"])]
    assert record["shape"] == [3_250, 9] and record["dtype"] == "float64"
    assert record["codes"] == {"written": False, "n_distinct_values": None}
    for role in ("matrix", "samples", "locations"):
        entry = record["outputs"][role]
        assert entry["file"] == paths[role].name
        assert entry["sha256"] == cli._sha256(paths[role])


def test_convert_float32_matches_the_in_memory_conversion(text, tmp_path):
    paths = _convert(text, tmp_path / "x.npy", "--storage-dtype", "float32")
    matrix, _, _ = cli.load_inputs(text["betas"], text["locations"])
    saved = np.load(paths["matrix"])
    assert saved.dtype == np.float32
    assert saved.tobytes() == np.ascontiguousarray(
        matrix.astype(np.float32)).tobytes()


def test_convert_from_a_single_matrix_file(text, tmp_path):
    out = tmp_path / "m.npy"
    assert cli.main(["convert", "--matrix", str(text["matrix"]),
                     "--out", str(out)]) == 0
    matrix, locations, samples = cli.load_matrix_file(text["matrix"])
    paths = convert_paths(out)
    assert np.load(paths["matrix"]).tobytes() == np.ascontiguousarray(
        matrix).tobytes()
    assert read_samples(paths["samples"]) == samples
    assert cli._load_locations(paths["locations"]).equals(locations)


def test_convert_codes_decode_bit_for_bit(text2dp, tmp_path):
    paths = _convert(text2dp, tmp_path / "x.npy", "--codes")
    saved = np.load(paths["matrix"])
    codes, lut = np.load(paths["codes"]), np.load(paths["lut"])
    assert codes.dtype == np.uint8 and codes.shape == saved.shape
    assert lut.shape == (256,) and np.isnan(lut[NAN_CODE])
    assert lut[codes].tobytes() == saved.tobytes()
    finite = lut[~np.isnan(lut)]
    assert np.all(np.diff(finite) > 0)          # ascending, no repeats
    record = json.loads(paths["record"].read_text())
    assert record["codes"] == {"written": True,
                               "n_distinct_values": int(finite.size)}
    assert {"codes", "lut"} <= set(record["outputs"])


def test_convert_refuses_inexact_codes_and_writes_nothing(text, tmp_path, capsys):
    with pytest.raises(SystemExit, match="more than 255 distinct finite values"):
        _convert(text, tmp_path / "x.npy", "--codes")
    assert not any(tmp_path.iterdir())


def test_convert_refuses_to_overwrite_without_force(text, tmp_path):
    _convert(text, tmp_path / "x.npy")
    with pytest.raises(SystemExit, match="would overwrite .*pass --force"):
        _convert(text, tmp_path / "x.npy")
    _convert(text, tmp_path / "x.npy", "--force")


@pytest.mark.parametrize("out,message", [
    ("x.tsv", "--out must name the .npy matrix"),
    ("x.codes.npy", "--out must name the .npy matrix"),
])
def test_convert_out_must_be_the_matrix_name(text, tmp_path, out, message):
    with pytest.raises(SystemExit, match=message):
        _convert(text, tmp_path / out)


def test_convert_input_must_be_text(text, tmp_path):
    paths = _convert(text, tmp_path / "x.npy")
    with pytest.raises(SystemExit, match="already a .npy matrix"):
        cli.main(["convert", "--betas", str(paths["matrix"]), "--locations",
                  str(text["locations"]), "--out", str(tmp_path / "y.npy")])


# --------------------------------------------------------------------------
# build_codes / decode_codes
# --------------------------------------------------------------------------


def test_codes_keep_signed_zero_distinct():
    matrix = np.array([[0.0, -0.0, np.nan], [1.0, 0.25, -0.0]])
    codes, lut = build_codes(matrix)
    assert lut[codes].tobytes() == matrix.tobytes()
    assert int((~np.isnan(lut)).sum()) == 4      # -0.0, 0.0, 0.25, 1.0
    assert codes[0, 2] == NAN_CODE


def test_codes_refuse_a_non_standard_nan():
    matrix = np.array([[0.5, np.nan]])
    matrix.view(np.uint64)[0, 1] |= 1            # a NaN with another payload
    assert "bit for bit" in build_codes(matrix)


def test_codes_float32():
    matrix = np.array([[0.1, 0.2, np.nan], [0.2, 0.1, 0.3]], dtype=np.float32)
    codes, lut = build_codes(matrix)
    assert lut.dtype == np.float32
    assert lut[codes].tobytes() == matrix.tobytes()


def test_codes_count_is_bounded_across_blocks(monkeypatch):
    monkeypatch.setattr(convert, "_BLOCK_BYTES", 16)
    values = np.arange(256, dtype=np.float64) / 1000
    assert "more than 255" in build_codes(values.reshape(128, 2))
    codes, lut = build_codes(values[:255].reshape(-1, 5))
    assert lut[codes].tobytes() == values[:255].reshape(-1, 5).tobytes()


def test_decode_in_blocks_equals_one_shot(monkeypatch):
    rng = np.random.default_rng(7)
    lut = np.full(256, np.nan)
    lut[:101] = np.arange(101) / 100
    codes = rng.integers(0, 101, size=(50, 7)).astype(np.uint8)
    codes[3, 4] = NAN_CODE
    monkeypatch.setattr(convert, "_BLOCK_BYTES", 64)
    for dtype in ("float64", "float32"):
        decoded = decode_codes(codes, lut, dtype)
        assert decoded.tobytes() == lut.astype(dtype)[codes].tobytes()


# --------------------------------------------------------------------------
# reading .npy inputs
# --------------------------------------------------------------------------


def test_float64_npy_is_memory_mapped(tmp_path):
    np.save(tmp_path / "x.npy", np.zeros((3, 2)))
    assert isinstance(load_npy_matrix(tmp_path / "x.npy"), np.memmap)


@pytest.mark.parametrize("array,options,message", [
    (np.zeros((3, 2), dtype=np.float32), {}, "holds float32 values"),
    (np.zeros((3, 2), dtype=np.uint8), {}, "pass their lookup table with --lut"),
    (np.zeros((3, 2), dtype=np.int64), {}, "must be float64, float32 or uint8"),
    (np.zeros(3), {}, "two-dimensional"),
    (np.zeros((3, 2)), {"lut": np.full(256, np.nan)}, "--lut applies to uint8"),
    (np.zeros((3, 2), dtype=np.uint8), {"lut": np.zeros(10)},
     "array of 256 values"),
    (np.zeros((3, 2), dtype=np.uint8), {"lut": np.zeros(256)},
     "must decode to NaN"),
    (np.zeros((3, 2), dtype=np.uint8),
     {"lut": np.full(256, np.nan, dtype=np.float32)}, "holds float32 values"),
])
def test_npy_inputs_that_would_not_be_exact_are_refused(tmp_path, array, options,
                                                        message):
    np.save(tmp_path / "x.npy", array)
    lut_path = None
    if "lut" in options:
        lut_path = tmp_path / "x.lut.npy"
        np.save(lut_path, options["lut"])
    with pytest.raises(ConvertError, match=message):
        load_npy_matrix(tmp_path / "x.npy", lut_path=lut_path)


def test_samples_file_needs_a_sample_column(tmp_path):
    (tmp_path / "s.tsv").write_text("name\nA\n")
    with pytest.raises(ConvertError, match="'sample' column"):
        read_samples(tmp_path / "s.tsv")
    write_samples(tmp_path / "t.tsv", ["NA", "", "1"])
    assert read_samples(tmp_path / "t.tsv") == ["NA", "", "1"]


# --------------------------------------------------------------------------
# eiger2 call --betas X.npy
# --------------------------------------------------------------------------


def _call(out: Path, *inputs: str, extra=()) -> None:
    assert cli.main(["call", *inputs, "--fdr-replicates", "2",
                     "--axis-annotations", "off", "--out", str(out), "--quiet",
                     *extra]) == 0


def _npy_inputs(paths, codes=False):
    betas = (["--betas", str(paths["codes"]), "--lut", str(paths["lut"])]
             if codes else ["--betas", str(paths["matrix"])])
    return [*betas, "--samples", str(paths["samples"]),
            "--locations", str(paths["locations"])]


@pytest.mark.parametrize("variant", ["float64", "float32", "codes",
                                     "codes_float32"])
def test_npy_call_is_identical_to_the_text_call(text, text2dp, tmp_path, variant):
    source = text2dp if variant.startswith("codes") else text
    extra = ("--storage-dtype", "float32") if variant.endswith("float32") else ()
    convert_extra = (("--codes",) if variant.startswith("codes") else ()) + extra
    paths = _convert(source, tmp_path / "x.npy", *convert_extra)
    _call(tmp_path / "text", "--betas", str(source["betas"]), "--locations",
          str(source["locations"]), extra=extra)
    _call(tmp_path / "npy", *_npy_inputs(paths, codes="codes" in variant),
          extra=extra)
    compare_runs = _compare_runs()
    assert compare_runs(tmp_path / "text", tmp_path / "npy",
                        converted_inputs=True) == []
    # Without the conversion check the input files legitimately differ.
    assert compare_runs(tmp_path / "text", tmp_path / "npy")


def test_npy_call_manifest_traces_the_conversion(text, tmp_path):
    paths = _convert(text, tmp_path / "x.npy")
    _call(tmp_path / "npy", *_npy_inputs(paths))
    inputs = json.loads((tmp_path / "npy" / "run_manifest.json").read_text())[
        "inputs"]
    assert [Path(f["path"]).name for f in inputs["files"]] == [
        "x.npy", "x.samples.tsv", "x.locations.tsv"]
    source = inputs["converted_from"]
    assert [f["sha256"] for f in source["source_files"]] == [
        cli._sha256(text["betas"]), cli._sha256(text["locations"])]
    assert source["verified"] == {"x.npy": True, "x.samples.tsv": True,
                                  "x.locations.tsv": True}
    assert source["record"]["sha256"] == cli._sha256(paths["record"])
    assert inputs["samples"] == read_samples(paths["samples"])


def test_npy_call_flags_a_file_changed_after_conversion(text, tmp_path):
    paths = _convert(text, tmp_path / "x.npy")
    matrix = np.load(paths["matrix"])
    matrix[0, 0] = 0.5 if matrix[0, 0] != 0.5 else 0.25
    np.save(paths["matrix"], matrix)
    _call(tmp_path / "npy", *_npy_inputs(paths))
    manifest = json.loads((tmp_path / "npy" / "run_manifest.json").read_text())
    assert manifest["inputs"]["converted_from"]["verified"]["x.npy"] is False


def test_npy_without_a_convert_record_runs_without_provenance(text, tmp_path):
    matrix, locations, samples = cli.load_inputs(text["betas"], text["locations"])
    np.save(tmp_path / "own.npy", matrix)
    write_samples(tmp_path / "own_samples.tsv", samples)
    _call(tmp_path / "npy", "--betas", str(tmp_path / "own.npy"), "--samples",
          str(tmp_path / "own_samples.tsv"), "--locations", str(text["locations"]))
    manifest = json.loads((tmp_path / "npy" / "run_manifest.json").read_text())
    assert "converted_from" not in manifest["inputs"]


def _call_error(tmp_path, *inputs):
    return cli.main(["call", *inputs, "--out", str(tmp_path / "out"), "--quiet"])


def test_npy_call_needs_samples(text, tmp_path):
    paths = _convert(text, tmp_path / "x.npy")
    with pytest.raises(SystemExit, match="has no sample names; pass --samples"):
        _call_error(tmp_path, "--betas", str(paths["matrix"]),
                    "--locations", str(paths["locations"]))


def test_samples_and_lut_need_a_npy_matrix(text, tmp_path):
    for option in ("--samples", "--lut"):
        with pytest.raises(SystemExit, match="apply to a .npy --betas only"):
            _call_error(tmp_path, "--betas", str(text["betas"]), "--locations",
                        str(text["locations"]), option, str(text["betas"]))


def test_npy_call_checks_sample_count_and_rows(text, tmp_path):
    paths = _convert(text, tmp_path / "x.npy")
    write_samples(tmp_path / "short.tsv", ["A", "B"])
    with pytest.raises(SystemExit, match="lists 2 names but .* has 9 columns"):
        _call_error(tmp_path, "--betas", str(paths["matrix"]), "--samples",
                    str(tmp_path / "short.tsv"), "--locations",
                    str(paths["locations"]))
    pd.read_csv(paths["locations"], sep="\t").head(10).to_csv(
        tmp_path / "few.tsv", sep="\t", index=False)
    with pytest.raises(SystemExit, match="must correspond row for row"):
        _call_error(tmp_path, "--betas", str(paths["matrix"]), "--samples",
                    str(paths["samples"]), "--locations", str(tmp_path / "few.tsv"))


def test_float32_npy_needs_float32_storage(text, tmp_path):
    paths = _convert(text, tmp_path / "x.npy", "--storage-dtype", "float32")
    with pytest.raises(SystemExit, match="Pass --storage-dtype float32"):
        _call_error(tmp_path, *_npy_inputs(paths))


@pytest.mark.parametrize("option", ["--samples", "--lut"])
def test_missing_samples_or_lut_file_is_a_message(text2dp, tmp_path, option):
    paths = _convert(text2dp, tmp_path / "x.npy", "--codes")
    inputs = _npy_inputs(paths, codes=True)
    inputs[inputs.index(option) + 1] = str(tmp_path / "absent.tsv")
    with pytest.raises(SystemExit, match=f"{option} .*absent.tsv does not exist"):
        _call_error(tmp_path, *inputs)
