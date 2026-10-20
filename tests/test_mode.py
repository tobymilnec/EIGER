"""``--mode adj|win`` (release spec v2.3.0 §2.1; review findings V3-13 to V3-16).

``--mode adj`` resolves to the legacy profile and ``--mode win`` (the default)
to the newer profile. ``--legacy`` is a silent, supported alias of ``--mode
adj``. Every existing output value is unchanged: profile names, the ``caller``
column, the ``EIGER1_``/``EIGER2_`` prefixes, ``reference_profile`` and
``resolved_configuration``. The only additions are a top-level manifest key
``mode`` and the stdout summary ``caller : legacy (mode adj)``.
"""

from __future__ import annotations

import dataclasses
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "Python"))

import eiger2  # noqa: E402
import eiger2.cli as cli  # noqa: E402
from eiger2 import (  # noqa: E402
    LEGACY,
    MODES,
    NEWER,
    CallerProfile,
    RegionFdrConfig,
    profile_for_mode,
)
from eiger2.cli import build_parser  # noqa: E402

BASE = ["call", "--matrix", "m.tsv", "--out", "o"]


def _config(*options: str) -> RegionFdrConfig:
    return cli._config_from_args(build_parser().parse_args([*BASE, *options]))


# --------------------------------------------------------------------------
# parse level (V3-16)
# --------------------------------------------------------------------------

ADJ_SPELLINGS = [("--legacy",), ("--mode", "adj"), ("--legacy", "--mode", "adj"),
                 ("--mode", "adj", "--legacy")]
ADJ_SETTINGS = [(), ("--cov-threshold", "0.02"), ("--no-impute",)]


@pytest.mark.parametrize("settings", ADJ_SETTINGS, ids=["default", "cov002",
                                                        "no-impute"])
def test_mode_adj_and_legacy_resolve_to_the_same_configuration(settings):
    configs = [_config(*spelling, *settings) for spelling in ADJ_SPELLINGS]
    assert all(c == configs[0] for c in configs[1:])
    assert all(c.to_dict() == configs[0].to_dict() for c in configs[1:])
    profile = configs[0].profile
    assert profile.name == "legacy" and profile.kind == "legacy"
    assert profile.mode == "adj"
    expected = LEGACY
    if "--cov-threshold" in settings:
        expected = dataclasses.replace(expected, cov_threshold=0.02)
    if "--no-impute" in settings:
        expected = dataclasses.replace(expected, impute_row_means=False)
    assert profile == expected


@pytest.mark.parametrize("settings", [(), ("--window", "3")],
                         ids=["default", "window3"])
def test_mode_win_is_the_default(settings):
    default, explicit = _config(*settings), _config("--mode", "win", *settings)
    assert default == explicit
    assert default.to_dict() == explicit.to_dict()
    assert default.profile.name == "newer" and default.profile.mode == "win"
    expected = NEWER if not settings else dataclasses.replace(NEWER, window=3)
    assert default.profile == expected


def test_v220_spellings_resolve_exactly_as_before():
    """The configuration v2.2.0 built from --legacy / no flag."""

    assert _config("--legacy").profile == LEGACY
    assert _config().profile == NEWER
    assert _config("--legacy").profile.is_reference_default()
    assert _config().profile.is_reference_default()


@pytest.mark.parametrize("order", [("--legacy", "--mode", "win"),
                                   ("--mode", "win", "--legacy")])
def test_legacy_with_mode_win_is_a_usage_error(order, capsys):
    with pytest.raises(SystemExit) as stop:
        build_parser().parse_args([*BASE, *order])
    assert stop.value.code == 2
    err = capsys.readouterr().err
    assert "--legacy is an alias of --mode adj" in err
    assert "usage: eiger2 call" in err


def test_unknown_mode_is_a_usage_error(capsys):
    with pytest.raises(SystemExit) as stop:
        build_parser().parse_args([*BASE, "--mode", "window"])
    assert stop.value.code == 2
    assert "invalid choice" in capsys.readouterr().err


@pytest.mark.parametrize("spelling", ADJ_SPELLINGS[:2], ids=["legacy", "mode-adj"])
@pytest.mark.parametrize("option", [("--window", "3"), ("--statistic", "covariance"),
                                    ("--null-quantile", "0.99"),
                                    ("--null-replicates", "4"),
                                    ("--null-min-lag", "500")])
def test_win_options_with_mode_adj_name_the_mode(spelling, option):
    args = build_parser().parse_args([*BASE, *spelling, *option])
    with pytest.raises(SystemExit) as stop:
        cli._config_from_args(args)
    message = str(stop.value.code)          # a message: the process exits 1
    assert message.startswith("[eiger2] error: " + option[0])
    assert "--mode win" in message and "--mode adj" in message


@pytest.mark.parametrize("spelling", [(), ("--mode", "win")], ids=["default",
                                                                  "mode-win"])
@pytest.mark.parametrize("option", [("--cov-threshold", "0.02"), ("--no-impute",)])
def test_adj_options_with_mode_win_name_the_mode(spelling, option):
    args = build_parser().parse_args([*BASE, *spelling, *option])
    with pytest.raises(SystemExit) as stop:
        cli._config_from_args(args)
    message = str(stop.value.code)
    assert message.startswith("[eiger2] error: " + option[0])
    assert "--mode adj" in message and "--legacy" in message


def test_profile_specific_option_errors_exit_1(tmp_path):
    result = subprocess.run(
        [sys.executable, "-m", "eiger2.cli", *BASE, "--mode", "adj", "--window",
         "3"], capture_output=True, text=True, cwd=tmp_path,
        env={"PYTHONPATH": str(ROOT / "Python"), "PATH": "/usr/bin:/bin"},
    )
    assert result.returncode == 1
    assert "--mode win" in result.stderr


def test_help_documents_mode_and_the_alias():
    text = build_parser()._subparsers._group_actions[0].choices["call"].format_help()
    assert "--mode {adj,win}" in text
    assert "alias of --mode adj" in text
    assert "--mode adj is preferred" in " ".join(text.split())
    assert "--mode adj" in cli.__doc__ and "--legacy" in cli.__doc__


# --------------------------------------------------------------------------
# Python API
# --------------------------------------------------------------------------


def test_modes_map_to_the_frozen_profiles():
    assert dict(MODES) == {"adj": LEGACY, "win": NEWER}
    assert profile_for_mode("adj") is LEGACY
    assert profile_for_mode("win") is NEWER
    with pytest.raises(TypeError):
        MODES["adj"] = NEWER                                   # read-only


@pytest.mark.parametrize("bad", ["legacy", "newer", "ADJ", "", None, 1])
def test_profile_for_mode_rejects_anything_else(bad):
    with pytest.raises(ValueError, match="mode must be one of"):
        profile_for_mode(bad)


def test_caller_profile_mode_is_derived_and_read_only():
    assert LEGACY.mode == "adj" and NEWER.mode == "win"
    custom = dataclasses.replace(LEGACY, name="mine", cov_threshold=0.03)
    assert custom.mode == "adj"
    with pytest.raises(AttributeError):
        NEWER.mode = "adj"
    assert "mode" not in {f.name for f in dataclasses.fields(CallerProfile)}
    assert "mode" not in dataclasses.asdict(NEWER)
    with pytest.raises(ValueError, match="has no mode"):
        _ = CallerProfile(name="x", kind="other").mode


def test_no_field_is_added_to_region_fdr_config():
    names = {f.name for f in dataclasses.fields(RegionFdrConfig)}
    assert "mode" not in names
    assert names == {
        "profile", "target_fdr", "fdr_replicates", "random_seed",
        "permutation_seed", "mask_mode", "scan_mode", "storage_dtype",
        "permutation_chunk_rows", "min_sample_fraction", "discovery_only",
        "axis_mode", "axis_target_fdr",
    }


def test_package_exports_the_mode_api():
    assert eiger2.MODES is MODES
    assert eiger2.profile_for_mode is profile_for_mode


# --------------------------------------------------------------------------
# end to end, one check per mode, on examples/make_example_data.py
# --------------------------------------------------------------------------


def _load_tool(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "tools" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def example(tmp_path_factory):
    root = tmp_path_factory.mktemp("example")
    subprocess.run([sys.executable, str(ROOT / "examples" / "make_example_data.py"),
                    "--out", str(root)], check=True, capture_output=True)
    return root


def _run(example, out, *options, capsys):
    code = cli.main(["call", "--betas", str(example / "betas.tsv"), "--locations",
                     str(example / "cpgs.tsv"), "--out", str(out), "--quiet",
                     "--fdr-replicates", "9", *options])
    return code, capsys.readouterr()


@pytest.mark.parametrize(
    ("mode", "alias", "profile", "prefix", "reference"),
    [("adj", ("--legacy",), "legacy", "EIGER1_", "legacy_cov010"),
     ("win", (), "newer", "EIGER2_", "newer_nodeflate")],
)
def test_end_to_end_mode_matches_its_v220_spelling(
    example, tmp_path, capsys, mode, alias, profile, prefix, reference
):
    if mode == "adj":
        pytest.importorskip("numba")
    code, captured = _run(example, tmp_path / "mode", "--mode", mode, capsys=capsys)
    assert code == 0
    assert f"[eiger2] caller     : {profile} (mode {mode})" in captured.out
    code, _ = _run(example, tmp_path / "alias", *alias, capsys=capsys)
    assert code == 0

    manifest = json.loads((tmp_path / "mode" / "run_manifest.json").read_text())
    assert manifest["mode"] == mode
    assert manifest["profile"]["name"] == profile
    assert manifest["profile"]["kind"] == profile
    assert manifest["reference_profile"] == reference
    assert manifest["resolved_configuration"]["profile"]["name"] == profile
    assert "mode" not in manifest["resolved_configuration"]
    assert "mode" not in manifest["settings"]
    regions = (tmp_path / "mode" / "regions.csv").read_text().splitlines()
    assert len(regions) > 1
    assert all(line.startswith(prefix) and f",{profile}," in line
               for line in regions[1:])

    # identical to the v2.2.0 spelling, by the release's definition of identity
    compare = _load_tool("compare_runs")
    assert compare.compare_runs(tmp_path / "alias", tmp_path / "mode") == []

    checker = _load_tool("check_smoke_manifest")
    assert checker.main([str(tmp_path / "mode"), "--exit-code", "0", "--mode", mode,
                         "--profile", profile]) == 0


def test_mode_adj_without_numba_exits_1_with_the_reworded_hint(
    example, tmp_path, monkeypatch, capsys
):
    import functions

    monkeypatch.delattr(functions, "processing", raising=False)
    monkeypatch.setitem(sys.modules, "functions.processing", None)
    code, captured = _run(example, tmp_path / "out", "--mode", "adj", capsys=capsys)
    assert code == 1
    err = captured.err
    assert "--mode adj" in err
    assert "pip install numba scikit-learn" in err
    assert not (tmp_path / "out" / "regions.csv").exists()
