"""P1 M7c (release tooling): tests for F1-F4.

* F1: the wheel audit requires ``parallel``, ``fastpath`` and ``_kernels``;
  ``installed --fast`` imports the kernels; the smoke-manifest checker can
  require that a run used the workers and the compiled kernels.
* F2: ``pyproject.toml`` targets Python 3.11, its floors (and
  ``requirements.txt``'s) are the first numpy and scipy with 3.11 wheels, and
  no ruff ``ignore`` names a rule that is not selected. The top-level
  ``functions`` package that ``--legacy`` imports is not shadowed by another
  ``functions`` package or module (decision D-M7-5).
* F3: the Makefile runs under bash, every recipe pipe is under ``pipefail``,
  and a smoke target works with spaces in PYTHON's and TMPDIR's paths.
* F4: the ``git`` calls of the run provenance are time-limited.
"""

from __future__ import annotations

import importlib.util
import os
import re
import shutil
import subprocess
import sys
import time
import tomllib
from pathlib import Path

import pytest

import eiger2
from eiger2 import cli

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / "tools"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, TOOLS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# --------------------------------------------------------------------------
# F2: the top-level `functions` package must not be shadowed (D-M7-5)
# --------------------------------------------------------------------------


def test_functions_package_is_not_shadowed():
    """``--legacy`` runs ``functions.processing``, imported by that generic
    top-level name. Another ``functions`` package or module on ``sys.path``
    (a regular package anywhere on the path, or a module, wins over EIGER's
    namespace package) would silently replace the published code. The name
    must resolve to the directory beside ``eiger2`` and nowhere else."""

    own = (Path(eiger2.__file__).resolve().parent.parent / "functions").resolve()
    spec = importlib.util.find_spec("functions")
    assert spec is not None, "functions is not importable"
    # A set: the same directory can sit on sys.path twice (tests insert it).
    locations = {Path(p).resolve() for p in (spec.submodule_search_locations or [])}
    assert spec.origin in (None, "namespace"), (
        f"functions resolves to {spec.origin}, not to {own}: it is shadowed")
    assert locations == {own}, (
        f"functions resolves to {locations}, not only to {own}: it is shadowed")
    processing = importlib.util.find_spec("functions.processing")
    assert Path(processing.origin).resolve() == own / "processing.py"


@pytest.mark.parametrize(
    "plant",
    ["regular package", "module", "namespace portion"],
)
def test_the_shadowing_test_fails_with_a_planted_functions(tmp_path, plant):
    """The test above, run with a ``functions`` planted ahead on PYTHONPATH,
    must fail: the check is shown to catch what it exists for."""

    plant_dir = tmp_path / "plant"
    if plant == "regular package":
        (plant_dir / "functions").mkdir(parents=True)
        (plant_dir / "functions" / "__init__.py").write_text("")
        (plant_dir / "functions" / "processing.py").write_text("")
    elif plant == "module":
        plant_dir.mkdir()
        (plant_dir / "functions.py").write_text("")
    else:
        (plant_dir / "functions").mkdir(parents=True)
        (plant_dir / "functions" / "processing.py").write_text("")
    env = dict(os.environ, PYTHONPATH=str(plant_dir))
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
         f"{__file__}::test_functions_package_is_not_shadowed"],
        cwd=tmp_path, env=env, capture_output=True, text=True, timeout=300,
    )
    assert result.returncode == 1, result.stdout + result.stderr
    assert "shadowed" in result.stdout


def test_the_wheel_audit_reports_a_shadowed_functions(tmp_path):
    """``check_wheel.py installed`` makes the same check in the installed
    environment (every mode, also a default install)."""

    checker = _load("check_wheel")
    purelib = Path(eiger2.__file__).resolve().parent.parent
    assert checker._functions_problem(purelib) is None
    plant = tmp_path / "plant"
    (plant / "functions").mkdir(parents=True)
    (plant / "functions" / "__init__.py").write_text("")
    code = ("import sys; sys.path.insert(0, sys.argv[1]); "
            "import importlib.util as u; from pathlib import Path; "
            "s = u.spec_from_file_location('c', sys.argv[2]); "
            "m = u.module_from_spec(s); s.loader.exec_module(m); "
            "print(m._functions_problem(Path(sys.argv[3])))")
    result = subprocess.run(
        [sys.executable, "-c", code, str(plant), str(TOOLS / "check_wheel.py"),
         str(purelib)], capture_output=True, text=True, timeout=120,
    )
    assert result.returncode == 0, result.stderr
    assert "shadows the one --legacy needs" in result.stdout


# --------------------------------------------------------------------------
# F2: pyproject.toml and requirements.txt
# --------------------------------------------------------------------------


def _pyproject() -> dict:
    return tomllib.loads((ROOT / "pyproject.toml").read_text())


def test_ruff_targets_the_oldest_supported_python():
    project = _pyproject()
    assert project["project"]["requires-python"] == ">=3.11"
    assert project["tool"]["ruff"]["target-version"] == "py311"


def test_dependency_floors_have_python_311_wheels():
    """numpy 1.23.2 and scipy 1.9.2 are the first releases with wheels for
    Python 3.11, the oldest Python this release supports."""

    declared = _pyproject()["project"]["dependencies"]
    assert "numpy>=1.23.2" in declared
    assert "scipy>=1.9.2" in declared
    requirements = (ROOT / "requirements.txt").read_text().splitlines()
    assert "numpy>=1.23.2" in requirements
    assert "scipy>=1.9.2" in requirements


def test_no_ruff_ignore_names_an_unselected_rule():
    """An ``ignore`` entry for a rule that ``select`` does not enable has no
    effect and reads as if the rule were checked (N999, RUF046 until M7c)."""

    lint = _pyproject()["tool"]["ruff"]["lint"]
    selected = lint["select"]
    inactive = [code for code in lint.get("ignore", [])
                if not any(code.startswith(prefix) for prefix in selected)]
    assert not inactive, f"ignore lists unselected rules {inactive}"


# --------------------------------------------------------------------------
# F1: the wheel audit
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "module", ["eiger2/parallel.py", "eiger2/_kernels.py", "eiger2/fastpath.py"],
)
def test_the_wheel_audit_requires_the_parallel_and_kernel_modules(module):
    checker = _load("check_wheel")
    names = {f"{m}" for m in checker.REQUIRED_MODULES}
    assert checker._module_problem(names, prefix="") is None
    assert module in checker._module_problem(names - {module}, prefix="")


@pytest.mark.parametrize(
    ("numpy", "scipy", "problem"),
    [
        ("numpy>=1.23.2", "scipy>=1.9.2", None),
        ("numpy>=2.0", "scipy>=1.10", None),
        ("numpy>=1.23", "scipy>=1.9.2", "older than 1.23.2"),
        ("numpy>=1.23.2", "scipy>=1.9", "older than 1.9.2"),
        ("numpy", "scipy>=1.9.2", "older than 1.23.2"),
    ],
)
def test_the_wheel_audit_enforces_the_dependency_floors(numpy, scipy, problem):
    checker = _load("check_wheel")
    metadata = (
        f"Requires-Dist: {numpy}\nRequires-Dist: pandas>=1.5\n"
        f"Requires-Dist: {scipy}\n"
        'Requires-Dist: numba>=0.57; extra == "legacy"\n'
        'Requires-Dist: scikit-learn>=1.1; extra == "legacy"\n'
    )
    found = checker._requirement_problem(metadata)
    if problem is None:
        assert found is None
    else:
        assert problem in found


def test_installed_fast_imports_the_kernels(monkeypatch, capsys, tmp_path):
    """``installed --fast`` imports ``eiger2._kernels`` and ``parallel``; it is
    run here against the dev environment, from outside the checkout, with the
    package directory accepted as purelib, up to the closing package run."""

    pytest.importorskip("numba")
    checker = _load("check_wheel")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(checker, "check_run", lambda version, legacy=False: 0)
    purelib = str(Path(eiger2.__file__).resolve().parent.parent)
    monkeypatch.setattr("sysconfig.get_paths", lambda: {"purelib": purelib})
    monkeypatch.delenv("PYTHONPATH", raising=False)
    status = checker.main(["--version", eiger2.__version__, "installed", "--fast"])
    out = capsys.readouterr().out
    assert status == 0, out
    assert "eiger2.parallel" in out and "eiger2._kernels" in out
    assert "not shadowed" in out
    with pytest.raises(SystemExit):
        checker.main(["--version", "x", "installed", "--fast", "--legacy"])


# --------------------------------------------------------------------------
# F1: the smoke-manifest checker's worker and kernel checks
# --------------------------------------------------------------------------


def _parallel_manifest(workers=2, threads=2) -> dict:
    return {
        "mode": "win",
        "execution": {"resolved": {
            "workers": workers,
            "permutation_runner": "workers" if workers > 1 else "pipeline",
            "worker_run": {"states_checked": 3, "worker_pids": workers},
        }},
        "reproducibility": {"fast_paths": {
            "kernels": {
                "centre": {"used": True, "selftest": "passed", "calls": 8,
                           "scans_without_kernel": 0},
                "pair_statistic": {"used": True, "selftest": "passed",
                                   "calls": 40, "scans_without_kernel": 0},
            },
            "worker_fallback": False,
            "threads": {"requested": threads,
                        "threaded_calls": {"pair_statistic": 40 if threads > 1 else 0}},
        }},
    }


def test_the_parallel_checks_pass_a_parallel_run():
    checker = _load("check_smoke_manifest")
    manifest = _parallel_manifest()
    assert checker._worker_problem(manifest, 2, 3) is None
    assert checker._fast_path_problem(manifest, 2) is None


@pytest.mark.parametrize(
    ("path", "value", "message"),
    [
        (("execution", "resolved", "workers"), 1, "expected 2"),
        (("execution", "resolved", "permutation_runner"), "pipeline", "'workers'"),
        (("execution", "resolved", "worker_run", "states_checked"), 2, "end states"),
        (("execution", "resolved", "worker_run", "worker_pids"), 0, "no worker"),
    ],
)
def test_the_worker_check_names_what_did_not_run(path, value, message):
    checker = _load("check_smoke_manifest")
    manifest = _parallel_manifest()
    node = manifest
    for key in path[:-1]:
        node = node[key]
    node[path[-1]] = value
    assert message in checker._worker_problem(manifest, 2, 3)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda fp: fp["kernels"]["centre"].update(selftest="failed"), "centre"),
        (lambda fp: fp["kernels"]["pair_statistic"].update(used=False),
         "pair_statistic"),
        (lambda fp: fp["kernels"]["pair_statistic"].update(calls=0), "pair_statistic"),
        (lambda fp: fp["kernels"]["centre"].update(scans_without_kernel=1),
         "numpy code in a worker"),
        (lambda fp: fp.update(worker_fallback=True), "worker_fallback"),
        (lambda fp: fp["threads"].update(requested=1), "threads requested"),
        (lambda fp: fp["threads"]["threaded_calls"].update(pair_statistic=0),
         "0 threaded of 40"),
    ],
)
def test_the_kernel_check_names_what_did_not_run(change, message):
    checker = _load("check_smoke_manifest")
    manifest = _parallel_manifest()
    change(manifest["reproducibility"]["fast_paths"])
    assert message in checker._fast_path_problem(manifest, 2)


# --------------------------------------------------------------------------
# F3: the Makefile
# --------------------------------------------------------------------------


def _recipes() -> list[str]:
    """Logical lines of the Makefile (backslash continuations joined)."""

    text = (ROOT / "Makefile").read_text()
    return text.replace("\\\n", " ").splitlines()


def test_the_makefile_runs_recipes_under_bash():
    assert "SHELL := /bin/bash" in (ROOT / "Makefile").read_text().splitlines()


def test_every_recipe_pipe_runs_under_pipefail():
    """A pipe's status is its last command's: ``git archive TAG | tar -x``
    exits 0 when the tag does not exist (bsdtar accepts empty input)."""

    piped = []
    for line in _recipes():
        if line.lstrip().startswith("#"):
            continue
        # Drop `||`, and the `|` of a `case ... esac` pattern.
        body = re.sub(r"\|\|", " ", line)
        body = re.sub(r"\bcase .*?\besac\b", " ", body)
        if "|" in body:
            piped.append(body)
    assert piped, "expected the reference-env pipe"
    for body in piped:
        assert "set -o pipefail" in body.split("|", 1)[0], body[:300]


@pytest.mark.skipif(shutil.which("make") is None, reason="make not installed")
def test_a_smoke_target_runs_with_spaces_in_the_paths(tmp_path):
    """PYTHON and TMPDIR under directories whose names contain a space."""

    bindir = tmp_path / "python dir"
    bindir.mkdir()
    wrapper = bindir / "python"
    wrapper.write_text(f'#!/bin/sh\nexec "{sys.executable}" "$@"\n')
    wrapper.chmod(0o755)
    tmpdir = tmp_path / "tmp dir"
    tmpdir.mkdir()
    env = dict(os.environ, TMPDIR=str(tmpdir))
    result = subprocess.run(
        ["make", "-C", str(ROOT), "smoke-newer", f"PYTHON={wrapper}"],
        env=env, capture_output=True, text=True, timeout=900,
    )
    assert result.returncode == 0, result.stdout[-3000:] + result.stderr[-3000:]
    assert "[smoke] status ok" in result.stdout
    assert not list(tmpdir.iterdir()), "the smoke target left its temp dir"


# --------------------------------------------------------------------------
# F4: bounded git provenance; no output change from the dead sort
# --------------------------------------------------------------------------


@pytest.mark.skipif(cli._source_checkout() is None,
                    reason="git provenance runs only from a source checkout")
def test_git_provenance_is_time_limited(monkeypatch, tmp_path):
    """A git that hangs (a huge or network worktree) must not hang ``call``:
    each git call is killed after ``GIT_TIMEOUT_S`` and recorded as unknown."""

    fake = tmp_path / "bin"
    fake.mkdir()
    (fake / "git").write_text("#!/bin/sh\nexec sleep 60\n")
    (fake / "git").chmod(0o755)
    monkeypatch.setenv("PATH", f"{fake}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setattr(cli, "GIT_TIMEOUT_S", 0.5, raising=False)
    started = time.monotonic()
    result = cli._git_provenance()
    elapsed = time.monotonic() - started
    assert elapsed < 10, f"git provenance took {elapsed:.1f} s"
    assert result == {
        "git_commit": "unknown",
        "git_worktree_dirty": None,
        "git_worktree_fingerprint_sha256": None,
    }


def test_the_default_git_time_limit_is_bounded():
    assert 0 < cli.GIT_TIMEOUT_S <= 60


def test_overlap_summary_merges_unsorted_nested_regions():
    """``compare``'s overlap after the dead ``np.sort`` was removed (M7c F4):
    unsorted, nested and touching intervals on two chromosomes."""

    import pandas as pd

    a = pd.DataFrame({"chr": ["1", "1", "1", "2"],
                      "start": [500, 100, 150, 10], "end": [600, 400, 200, 20]})
    b = pd.DataFrame({"chr": ["1", "2", "1"],
                      "start": [350, 0, 600], "end": [550, 15, 700]})
    summary = cli._overlap_summary(a, b, "a", "b").iloc[0]
    # a: [100,400) + [500,600) + chr2 [10,20) = 410; b: 200 + 100 + 15 = 315.
    # shared: chr1 [350,400) + [500,550) = 100; chr2 [10,15) = 5.
    assert int(summary["a_bp"]) == 410
    assert int(summary["b_bp"]) == 315
    assert int(summary["shared_bp"]) == 105
