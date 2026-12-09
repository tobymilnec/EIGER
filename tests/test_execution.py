"""``ExecutionConfig``: execution knobs kept out of the science (V3-06).

Threads (P4) and workers (P5) are positive integers or ``"auto"``; the
pipeline (P-pipe) is on by default. The fast paths (P3, 2.3.1) default to
``auto`` and accept ``off`` and ``require``. An ``ExecutionConfig`` never
changes a result and never enters ``resolved_configuration`` or ``settings``.
"""

from __future__ import annotations

import dataclasses
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Python"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from region_fdr_data import make_dataset  # noqa: E402

from eiger2 import ExecutionConfig, RegionFdrConfig  # noqa: E402
from eiger2.coordination import call_coordinated_regions  # noqa: E402
from eiger2.execution import FAST_PATH_MODES  # noqa: E402


def test_default_is_serial_with_auto_fast_paths():
    execution = ExecutionConfig()
    execution.validate()
    assert execution.to_dict() == {
        "threads": 1, "workers": 1, "fast_paths": "auto", "temp_dir": None,
        "low_memory": True, "pipeline": True,
    }
    assert FAST_PATH_MODES == ("off", "auto", "require")


@pytest.mark.parametrize("value", [2, 4, np.int64(8), "auto"])
def test_workers_are_accepted(value):
    ExecutionConfig(workers=value).validate()
    expected = value if isinstance(value, str) else int(value)
    assert ExecutionConfig(workers=value).to_dict()["workers"] == expected


@pytest.mark.parametrize("name", ["threads", "workers"])
@pytest.mark.parametrize("value", ["AUTO", "all", "0"])
def test_only_lowercase_auto_is_a_word(name, value):
    with pytest.raises(ValueError, match=name):
        ExecutionConfig(**{name: value}).validate()


@pytest.mark.parametrize("value", [0, 1, "yes", None])
def test_pipeline_must_be_a_bool(value):
    with pytest.raises(ValueError, match="pipeline must be True or False"):
        ExecutionConfig(pipeline=value).validate()


@pytest.mark.parametrize("value", [2, 4, np.int64(8)])
@pytest.mark.parametrize("mode", ["auto", "require"])
def test_threads_are_accepted_with_the_compiled_kernels(value, mode):
    ExecutionConfig(threads=value, fast_paths=mode).validate()
    assert ExecutionConfig(threads=value).to_dict()["threads"] == int(value)


def test_threads_without_the_compiled_kernels_are_an_error():
    with pytest.raises(ValueError, match="needs the compiled kernels"):
        ExecutionConfig(threads=2, fast_paths="off").validate()
    ExecutionConfig(threads=1, fast_paths="off").validate()


@pytest.mark.parametrize("name", ["threads", "workers"])
@pytest.mark.parametrize("value", [0, -1, 1.0, "1", True, None])
def test_threads_and_workers_must_be_positive_integers(name, value):
    with pytest.raises(ValueError, match=name):
        ExecutionConfig(**{name: value}).validate()


def test_numpy_integer_one_is_accepted():
    ExecutionConfig(threads=np.int64(1), workers=np.int32(1)).validate()
    assert ExecutionConfig(threads=np.int64(1)).to_dict()["threads"] == 1


@pytest.mark.parametrize("mode", ["auto", "off", "require"])
def test_every_fast_path_mode_is_accepted(mode):
    ExecutionConfig(fast_paths=mode).validate()
    assert ExecutionConfig(fast_paths=mode).to_dict()["fast_paths"] == mode


def test_unknown_fast_path_mode_is_rejected():
    with pytest.raises(ValueError, match="fast_paths must be one of"):
        ExecutionConfig(fast_paths="on").validate()


def test_temp_dir_is_a_path_or_none(tmp_path):
    ExecutionConfig(temp_dir=tmp_path).validate()
    assert ExecutionConfig(temp_dir=tmp_path).to_dict()["temp_dir"] == str(tmp_path)
    ExecutionConfig(temp_dir=str(tmp_path)).validate()
    with pytest.raises(ValueError, match="temp_dir"):
        ExecutionConfig(temp_dir=3).validate()


def test_execution_knobs_are_not_part_of_the_science_config():
    science = {f.name for f in dataclasses.fields(RegionFdrConfig)}
    knobs = {f.name for f in dataclasses.fields(ExecutionConfig)}
    assert not science & knobs


def test_execution_config_is_frozen():
    with pytest.raises(dataclasses.FrozenInstanceError):
        ExecutionConfig().threads = 2  # type: ignore[misc]


# --------------------------------------------------------------------------
# call_coordinated_regions(..., execution=)
# --------------------------------------------------------------------------


@pytest.fixture(scope="module")
def data():
    return make_dataset(seed=4242, n_samples=12,
                        chromosomes=(("chr1", 3_100), ("chr2", 500)))


def _config():
    return RegionFdrConfig(fdr_replicates=2, axis_mode="off")


def test_execution_is_optional_and_recorded(data):
    betas, locations = data
    run = call_coordinated_regions(betas, locations, config=_config())
    assert run.manifest["execution"]["threads"] == 1
    assert run.manifest["execution"]["workers"] == 1
    assert run.manifest["execution"]["fast_paths"] == "auto"
    for block in ("resolved_configuration", "settings"):
        assert "threads" not in run.manifest.get(block, {})


@pytest.mark.parametrize("fast_paths", ["off", "auto"])
def test_explicit_execution_changes_nothing(data, fast_paths):
    """The default (fast paths ``auto``) and the numpy code give the same run."""
    betas, locations = data
    plain = call_coordinated_regions(betas, locations, config=_config())
    explicit = call_coordinated_regions(
        betas, locations, config=_config(),
        execution=ExecutionConfig(threads=1, workers=1, fast_paths=fast_paths),
    )
    assert plain.regions.equals(explicit.regions)
    assert plain.permutations.equals(explicit.permutations)
    for a, b in zip(plain.null_scores, explicit.null_scores, strict=True):
        assert a.tobytes() == b.tobytes()
    volatile = {"timing", "peak_rss_mb", "execution", "memory",
                "reproducibility"}
    assert ({k: v for k, v in plain.manifest.items() if k not in volatile}
            == {k: v for k, v in explicit.manifest.items() if k not in volatile})


def test_invalid_execution_fails_before_any_work(data):
    betas, locations = data
    calls = []
    with pytest.raises(ValueError, match="workers must be at least 1"):
        call_coordinated_regions(
            betas, locations, config=_config(),
            progress=calls.append, execution=ExecutionConfig(workers=0),
        )
    assert calls == []


@pytest.mark.parametrize("value", [0, 1, "yes", None])
def test_low_memory_must_be_a_bool(value):
    with pytest.raises(ValueError, match="low_memory must be True or False"):
        ExecutionConfig(low_memory=value).validate()
    ExecutionConfig(low_memory=False).validate()
    assert ExecutionConfig(low_memory=np.bool_(False)).to_dict()["low_memory"] is False
