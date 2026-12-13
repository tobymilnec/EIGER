"""The Linux legacy lock's comparison, tested on any platform (P1 M7e).

Author decision 2026-12-13 (A1/Q1, option b): on Linux x86-64 the legacy lock
compares the ``axis_*`` columns of ``regions.csv`` and ``discoveries.csv``, and
the manifest's axis block, within the Path T bound (1e-12 x the largest
magnitude of the column or list), and every other byte exactly. The Linux
golden set (P1 bundle H0b) needs a Linux run of v2.2.0 and does not exist yet,
so these tests drive ``legacy_golden.compare_case`` -- the function
``test_legacy_lock.py`` calls -- with synthetic perturbations of the existing
macOS golden files, copied into ``tmp_path``. The golden files themselves are
only read.
"""

from __future__ import annotations

import json
import math
import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "Python"))
import legacy_golden as lg  # noqa: E402

GOLDEN = lg.golden_dir("darwin-arm64")
pytestmark = pytest.mark.skipif(not GOLDEN.exists(),
                                reason="the macOS golden set is not in this checkout")
BOUND = lg.AXIS_RELATIVE_BOUND
CSVS = ("regions.csv", "discoveries.csv")


def _cases_with_axis_values() -> list[str]:
    """Golden cases whose regions.csv has at least one finite axis_effect."""
    out = []
    for case in sorted(p.name for p in GOLDEN.iterdir() if p.is_dir()):
        f = GOLDEN / case / "regions.csv"
        if not f.exists():
            continue
        lines = f.read_bytes().split(b"\n")
        names = lg._csv_fields(lines[0])
        if b"axis_effect" not in names:
            continue
        i = names.index(b"axis_effect")
        if any(_finite(lg._csv_fields(x)[i]) for x in lines[1:] if x):
            out.append(case)
    return out


def _finite(field: bytes) -> bool:
    v = lg._number(field)
    return v is not None and math.isfinite(v)


AXIS_CASES = _cases_with_axis_values() if GOLDEN.exists() else []


def _copy(case: str, tmp_path: Path) -> Path:
    dst = tmp_path / case
    shutil.copytree(GOLDEN / case, dst)
    return dst


def _edit_field(path: Path, line: int, column: str, new: bytes) -> bytes:
    """Replace one raw CSV field; return the old field."""
    lines = path.read_bytes().split(b"\n")
    names = lg._csv_fields(lines[0])
    i = names.index(column.encode())
    fields = lg._csv_fields(lines[line])
    old, fields[i] = fields[i], new
    lines[line] = b",".join(fields)
    path.write_bytes(b"\n".join(lines))
    return old


def _column_scale(path: Path, column: str) -> float:
    lines = path.read_bytes().split(b"\n")
    i = lg._csv_fields(lines[0]).index(column.encode())
    return max(abs(lg._number(lg._csv_fields(x)[i])) for x in lines[1:]
               if x and _finite(lg._csv_fields(x)[i]))


def _first_finite_line(path: Path, column: str) -> int:
    lines = path.read_bytes().split(b"\n")
    i = lg._csv_fields(lines[0]).index(column.encode())
    return next(k for k, x in enumerate(lines) if k and x
                and _finite(lg._csv_fields(x)[i]))


# --------------------------------------------------------------------------
# configuration
# --------------------------------------------------------------------------


def test_the_bound_is_the_path_t_bound():
    from eiger2 import core

    assert BOUND == core.LOADING_BLOCKED_BOUND == 1e-12


def test_only_linux_x86_64_is_axis_bounded():
    assert lg.axis_bounded("linux-x86_64")
    assert not lg.axis_bounded("darwin-arm64")  # the Mac lock stays byte for byte


def test_there_are_golden_cases_with_axis_values_to_perturb():
    assert len(AXIS_CASES) >= 5, AXIS_CASES


# --------------------------------------------------------------------------
# unperturbed goldens pass, in both modes
# --------------------------------------------------------------------------


@pytest.mark.parametrize("bounded", [False, True])
def test_every_golden_case_agrees_with_itself(bounded, tmp_path):
    cases = [p.name for p in GOLDEN.iterdir() if p.is_dir()]
    assert len(cases) >= 80
    for case in cases:
        assert lg.compare_case(GOLDEN / case, GOLDEN / case, bounded) == []


# --------------------------------------------------------------------------
# axis_* fields: within the bound passes (bounded only), beyond fails
# --------------------------------------------------------------------------

AXIS_NUMERIC = ("axis_effect", "axis_effect_se", "axis_effect_lower",
                "axis_effect_upper")


@pytest.mark.parametrize("column", AXIS_NUMERIC)
@pytest.mark.parametrize("case", AXIS_CASES[:6])
def test_an_axis_value_moved_within_the_bound_passes_only_when_bounded(
        case, column, tmp_path):
    cand = _copy(case, tmp_path)
    f = cand / "regions.csv"
    line = _first_finite_line(f, column)
    scale = _column_scale(GOLDEN / case / "regions.csv", column)
    old = _edit_field(f, line, column, b"0")
    x = float(old)
    new = x + 0.5 * BOUND * scale
    assert new != x
    _edit_field(f, line, column, repr(new).encode())
    assert lg.compare_case(GOLDEN / case, cand, bounded=True) == []
    assert lg.compare_case(GOLDEN / case, cand, bounded=False) == [
        "regions.csv: bytes differ"]


@pytest.mark.parametrize("column", AXIS_NUMERIC)
@pytest.mark.parametrize("case", AXIS_CASES[:6])
def test_an_axis_value_moved_beyond_the_bound_fails(case, column, tmp_path):
    cand = _copy(case, tmp_path)
    f = cand / "regions.csv"
    line = _first_finite_line(f, column)
    scale = _column_scale(GOLDEN / case / "regions.csv", column)
    x = float(_edit_field(f, line, column, b"0"))
    _edit_field(f, line, column, repr(x + 2 * BOUND * scale).encode())
    problems = lg.compare_case(GOLDEN / case, cand, bounded=True)
    assert len(problems) == 1 and column in problems[0] and "> 1e-12" in problems[0]


@pytest.mark.parametrize("column,new", [
    ("axis_index", b"1"),            # another axis chosen
    ("axis_n_axes", b"0"),           # a candidate axis deflated instead of kept
    ("axis_status", b"no_axes"),     # the verdict flip seen as status
    ("axis_effect", b"NA"),          # a value lost
])
def test_a_verdict_flip_in_the_axis_columns_fails(column, new, tmp_path):
    case = AXIS_CASES[0]
    cand = _copy(case, tmp_path)
    f = cand / "regions.csv"
    line = _first_finite_line(f, "axis_effect")
    old = _edit_field(f, line, column, new)
    assert old != new
    problems = lg.compare_case(GOLDEN / case, cand, bounded=True)
    assert len(problems) == 1 and column in problems[0], problems


# --------------------------------------------------------------------------
# every other byte stays exact
# --------------------------------------------------------------------------

NON_AXIS = ("region_id", "start", "end", "n_cpg", "region_score",
            "statistic_mean", "scan_threshold", "coordination_qvalue",
            "coordination_selected")


@pytest.mark.parametrize("column", NON_AXIS)
@pytest.mark.parametrize("name", CSVS)
def test_any_change_outside_the_axis_columns_fails(name, column, tmp_path):
    case = next(c for c in AXIS_CASES
                if len((GOLDEN / c / name).read_bytes().split(b"\n")) > 2)
    cand = _copy(case, tmp_path)
    f = cand / name
    old = _edit_field(f, 1, column, b"0")
    x = lg._number(old)
    # the smallest possible change: one ulp for a number, one byte for text
    new = (repr(math.nextafter(x, math.inf)).encode() if x is not None
           and math.isfinite(x) and "." in old.decode() else old + b"x")
    _edit_field(f, 1, column, new)
    problems = lg.compare_case(GOLDEN / case, cand, bounded=True)
    assert len(problems) == 1 and "exact column" in problems[0], problems


def test_permutations_csv_is_always_byte_for_byte(tmp_path):
    case = AXIS_CASES[0]
    cand = _copy(case, tmp_path)
    f = cand / "permutations.csv"
    data = f.read_bytes()
    f.write_bytes(data.replace(b"\n", b"\r\n", 1))
    assert lg.compare_case(GOLDEN / case, cand, bounded=True) == [
        "permutations.csv: bytes differ"]


@pytest.mark.parametrize("edit", ["crlf", "extra_line", "no_final_newline",
                                  "header", "extra_field"])
def test_structure_changes_fail(edit, tmp_path):
    case = AXIS_CASES[0]
    cand = _copy(case, tmp_path)
    f = cand / "regions.csv"
    data = f.read_bytes()
    lines = data.split(b"\n")
    if edit == "crlf":
        data = data.replace(b"\n", b"\r\n", 1)
    elif edit == "extra_line":
        data = data + lines[1] + b"\n"
    elif edit == "no_final_newline":
        data = data.rstrip(b"\n")
    elif edit == "header":
        data = data.replace(b"axis_effect,", b"axis_Effect,", 1)
    else:
        lines[1] = lines[1] + b",0"
        data = b"\n".join(lines)
    f.write_bytes(data)
    assert data != (GOLDEN / case / "regions.csv").read_bytes()
    assert lg.compare_case(GOLDEN / case, cand, bounded=True) != []


def test_a_missing_or_extra_output_file_fails(tmp_path):
    case = AXIS_CASES[0]
    cand = _copy(case, tmp_path)
    (cand / "discoveries.csv").unlink()
    assert lg.compare_case(GOLDEN / case, cand, bounded=True) == [
        "discoveries.csv: present golden=True candidate=False"]


# --------------------------------------------------------------------------
# the manifest's axis block
# --------------------------------------------------------------------------

BLOCK = {
    "mode": "descriptive", "n_axes": 1,
    "axis_estimation": {
        "random_seed": 1, "kept_component_indices": [0],
        "diagnostics": {
            "singular_values": [1.0944005930508585, 0.8686066784731117, 0.61],
            "null_cutoff": [0.971532725840556, 0.8995805318805715, 0.65],
            "loading_concentration": [0.2374],
            "component_verdict": ["biological_kept"],
            "deflation_boundary": 0.12,
        },
    },
    "reference_points": {"p10": [-0.31], "p90": [0.29]},
}


def _block_case(tmp_path: Path, block: dict) -> Path:
    case = tmp_path / "golden_case"
    shutil.copytree(GOLDEN / AXIS_CASES[0], case)
    (case / lg.AXIS_BLOCK).write_text(json.dumps(block))
    return case


def _moved(path: list, delta: float) -> dict:
    block = json.loads(json.dumps(BLOCK))
    node = block
    for key in path[:-1]:
        node = node[key]
    node[path[-1]] += delta
    return block


def test_an_equal_axis_block_passes_in_both_modes(tmp_path):
    golden = _block_case(tmp_path, BLOCK)
    for bounded in (False, True):
        assert lg.compare_case(golden, golden, bounded, {"axis": BLOCK}) == []


def test_an_axis_block_float_within_the_bound_passes_only_when_bounded(tmp_path):
    golden = _block_case(tmp_path, BLOCK)
    path = ["axis_estimation", "diagnostics", "singular_values", 1]
    moved = {"axis": _moved(path, 0.5 * BOUND * 1.0944005930508585)}
    assert lg.compare_case(golden, golden, True, moved) == []
    assert lg.compare_case(golden, golden, False, moved) == [
        "axis block: axis block differs"]


@pytest.mark.parametrize("path,delta", [
    (["axis_estimation", "diagnostics", "singular_values", 1], 2e-12 * 1.1),
    (["axis_estimation", "diagnostics", "deflation_boundary"], 2e-12 * 0.12),
    # the 4-place rounded concentration at a rounding edge moves by 1e-4:
    # not within the bound, so the bounded lock reports it (author's stop)
    (["axis_estimation", "diagnostics", "loading_concentration", 0], 1e-4),
])
def test_an_axis_block_float_beyond_the_bound_fails(path, delta, tmp_path):
    golden = _block_case(tmp_path, BLOCK)
    problems = lg.compare_case(golden, golden, True, {"axis": _moved(path, delta)})
    assert len(problems) == 1 and str(path[-2] if isinstance(path[-1], int)
                                      else path[-1]) in problems[0], problems


@pytest.mark.parametrize("change", ["n_axes", "kept", "verdict", "key"])
def test_an_axis_block_verdict_or_structure_change_fails(change, tmp_path):
    golden = _block_case(tmp_path, BLOCK)
    block = json.loads(json.dumps(BLOCK))
    d = block["axis_estimation"]["diagnostics"]
    if change == "n_axes":
        block["n_axes"] = 0
    elif change == "kept":
        block["axis_estimation"]["kept_component_indices"] = []
    elif change == "verdict":
        d["component_verdict"] = ["nuisance_deflated"]
    else:
        d["extra"] = 1
    assert lg.compare_case(golden, golden, True, {"axis": block}) != []


def test_no_axis_block_in_the_golden_case_means_no_block_comparison(tmp_path):
    case = AXIS_CASES[0]
    assert not (GOLDEN / case / lg.AXIS_BLOCK).exists()  # the macOS set predates it
    assert lg.compare_case(GOLDEN / case, GOLDEN / case, True,
                           {"axis": {"anything": 1}}) == []
