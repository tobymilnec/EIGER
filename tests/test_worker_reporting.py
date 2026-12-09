"""P1 M3 fix: Adversary findings 1-3 (``RELEASE_SPECS/ADVERSARY_P1_M3.md``).

* F1: a permutation scan in a worker process that falls back to the numpy
  code under ``--fast-paths auto`` is counted per kernel in
  ``reproducibility.fast_paths`` (``scans_without_kernel``), raises
  ``worker_fallback``, makes ``tools/differential.fast_path_problems`` fail,
  and the parent prints one warning line. ``require`` still stops the run.
  The trigger is the Adversary's: the parent holds a "passed" verdict, the
  workers read a "failed" one from ``EIGER_CACHE_DIR`` (no hook in EIGER).
* F2: ``auto`` with numba not importable prints one warning line; with
  ``--threads 4`` it says the threads are not used, the progress line does
  not claim them, and the manifest records ``threads.effective: 1``.
* F3: SIGTERM to the parent of a worker run (during the record pass, during
  the drain, and to the whole process group) ends with no CSVs, no live
  child processes and an empty ``--temp-dir``; after SIGKILL of the parent
  the workers end within 5 s (their watchdog).

Every test here fails at ``1893cf6`` (M3) and passes after the fix.
"""

from __future__ import annotations

import hashlib
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd
import pytest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[0]
sys.path.insert(0, str(ROOT / "Python"))
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "tools"))

from region_fdr_data import make_dataset  # noqa: E402

import eiger2.fastpath as fastpath  # noqa: E402
from eiger2 import ExecutionConfig, RegionFdrConfig  # noqa: E402
from eiger2.coordination import (  # noqa: E402
    LEGACY,
    NEWER,
    PermutationScanError,
    call_coordinated_regions,
)

numba = pytest.importorskip("numba")

MODE_KERNELS = {"win": ("centre", "pair_statistic"), "adj": ("legacy_covariance",)}
CSVS = ("regions.csv", "discoveries.csv", "permutations.csv")


@pytest.fixture(scope="module")
def data():
    return make_dataset(seed=777, n_samples=12,
                        chromosomes=(("chr1", 3200), ("chr2", 700), ("chr3", 3100)))


def _config(kind, b_total):
    return RegionFdrConfig(profile=NEWER if kind == "win" else LEGACY,
                           fdr_replicates=b_total, axis_mode="off")


def _key(run):
    return (run.regions.to_csv(), run.permutations.to_csv(),
            [a.tobytes() for a in run.null_scores])


def _warnings(text):
    return [line for line in text.splitlines()
            if line.startswith("[eiger2] warning")]


# --------------------------------------------------------------------------
# F1: a worker-side fallback
# --------------------------------------------------------------------------


def _forge_worker_verdict(cache_dir: Path, kind: str) -> None:
    """A self-test cache in ``cache_dir`` with this environment's key and a
    "failed" verdict for ``kind``'s kernels (the others passed)."""

    key = fastpath._environment_key()
    digest = hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()
    kernels = {name: {"status": "passed", "reason": "", "cases": 1}
               for name in fastpath.KERNELS}
    for name in MODE_KERNELS[kind]:
        kernels[name] = {"status": "failed", "reason": "TEST: forced in the workers",
                         "cases": 0}
    path = cache_dir / "selftest" / f"{digest}.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"key": key, "kernels": kernels}))


@pytest.fixture
def parent_passed(monkeypatch):
    """This (the parent) process holds passing verdicts for every kernel."""

    monkeypatch.setattr(fastpath, "_STATE", {})
    state = fastpath._load()
    if not all(v["status"] == "passed" for v in state["selftest"].values()):
        pytest.skip("the kernels do not pass their self-test here")


@pytest.mark.usefixtures("parent_passed")
@pytest.mark.parametrize("kind", ["win", "adj"])
def test_worker_fallback_is_flagged_counted_and_warned(monkeypatch, tmp_path,
                                                      capsys, data, kind):
    from differential import fast_path_problems

    betas, locations = data
    b_total = 4
    reference = call_coordinated_regions(
        betas, locations, config=_config(kind, b_total),
        execution=ExecutionConfig(fast_paths="off", pipeline=False))
    capsys.readouterr()
    _forge_worker_verdict(tmp_path / "cache", kind)
    monkeypatch.setenv("EIGER_CACHE_DIR", str(tmp_path / "cache"))
    run = call_coordinated_regions(
        betas, locations, config=_config(kind, b_total),
        execution=ExecutionConfig(fast_paths="auto", workers=2,
                                  temp_dir=tmp_path))
    err = capsys.readouterr().err
    assert _key(run) == _key(reference)          # the numpy code: same bits
    record = run.manifest["reproducibility"]["fast_paths"]
    assert record["worker_fallback"] is True
    assert record["worker_scans"] == b_total
    for name in MODE_KERNELS[kind]:
        entry = record["kernels"][name]
        assert entry["scans_without_kernel"] == b_total
        assert "worker fallback" in entry["reason"]
        assert "TEST: forced in the workers" in entry["reason"]
    for name in set(fastpath.KERNELS) - set(MODE_KERNELS[kind]):
        assert record["kernels"][name]["scans_without_kernel"] == 0
    assert run.manifest["execution"]["resolved"]["worker_run"][
        "fast_path_decision_differs"] == b_total
    assert fast_path_problems(run.manifest)
    lines = _warnings(err)
    assert len(lines) == 1, err
    assert "worker fallback" in lines[0]
    assert all(name in lines[0] for name in MODE_KERNELS[kind])


@pytest.mark.usefixtures("parent_passed")
def test_worker_fallback_under_require_still_stops(monkeypatch, tmp_path, data):
    _forge_worker_verdict(tmp_path / "cache", "win")
    monkeypatch.setenv("EIGER_CACHE_DIR", str(tmp_path / "cache"))
    betas, locations = data
    with pytest.raises(PermutationScanError, match="FastPathUnavailable"):
        call_coordinated_regions(
            betas, locations, config=_config("win", 3),
            execution=ExecutionConfig(fast_paths="require", workers=2,
                                      temp_dir=tmp_path))


@pytest.mark.parametrize("kind", ["win", "adj"])
def test_no_fallback_is_recorded_as_zero_not_missing(data, kind):
    from differential import fast_path_problems

    betas, locations = data
    for workers in (1, 2):
        run = call_coordinated_regions(
            betas, locations, config=_config(kind, 3),
            execution=ExecutionConfig(fast_paths="require", workers=workers))
        record = run.manifest["reproducibility"]["fast_paths"]
        assert record["worker_fallback"] is False
        assert all(v["scans_without_kernel"] == 0
                   for v in record["kernels"].values())
        assert record["worker_scans"] == (3 if workers > 1 else 0)
        assert fast_path_problems(run.manifest) == []


def test_fast_path_problems_flags_an_old_manifest():
    from differential import fast_path_problems

    manifest = {"mode": "adj", "reproducibility": {"fast_paths": {"kernels": {
        "legacy_covariance": {"used": True, "selftest": "passed", "calls": 3}}}}}
    assert any("worker_fallback not in the manifest" in p
               for p in fast_path_problems(manifest))


# --------------------------------------------------------------------------
# F2: numba not importable
# --------------------------------------------------------------------------


def test_auto_without_numba_warns_once_and_records_one_thread(monkeypatch,
                                                             capsys, data):
    monkeypatch.setattr(fastpath, "_STATE", {})
    monkeypatch.setitem(sys.modules, "numba", None)   # import numba fails
    betas, locations = data
    run = call_coordinated_regions(
        betas, locations, config=_config("win", 3),
        execution=ExecutionConfig(fast_paths="auto", threads=4))
    lines = _warnings(capsys.readouterr().err)
    assert len(lines) == 1, lines
    assert "numba is not importable" in lines[0]
    assert "unavailable" in lines[0]
    assert "--threads 4 is not used" in lines[0]
    record = run.manifest["reproducibility"]["fast_paths"]
    assert record["threads"]["requested"] == 4
    assert record["threads"]["effective"] == 1
    assert record["kernels"]["pair_statistic"]["used"] is False


def _write_inputs(root: Path, data) -> list[str]:
    betas, locations = data
    root.mkdir(parents=True, exist_ok=True)
    samples = [f"S{i}" for i in range(betas.shape[1])]
    pd.DataFrame(betas, columns=samples).to_csv(root / "betas.tsv", sep="\t",
                                                index=False, na_rep="NA")
    locations.to_csv(root / "cpgs.bed", sep="\t", index=False)
    return ["--betas", str(root / "betas.tsv"), "--locations", str(root / "cpgs.bed")]


def test_workers_without_numba_warn_once_and_do_not_claim_threads(tmp_path, data):
    blocker = tmp_path / "blocker" / "numba"
    blocker.mkdir(parents=True)
    (blocker / "__init__.py").write_text(
        'raise ImportError("numba blocked by a test")\n')
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(
        [str(tmp_path / "blocker"), str(ROOT / "Python")]), LC_ALL="C", LANG="C")
    out = tmp_path / "out"
    proc = subprocess.run(
        [sys.executable, "-m", "eiger2.cli", "call",
         *_write_inputs(tmp_path / "in", data), "--fdr-replicates", "3",
         "--workers", "2", "--threads", "4", "--temp-dir", str(tmp_path),
         "--out", str(out)],
        env=env, capture_output=True, text=True, timeout=600)
    assert proc.returncode == 0, proc.stderr
    lines = _warnings(proc.stderr)
    assert len(lines) == 1, proc.stderr
    assert "numba is not importable" in lines[0]
    assert "--threads 4 is not used" in lines[0]
    assert "4 thread(s)" not in proc.stderr
    assert "2 worker processes (spawn), 1 thread(s) each" in proc.stderr
    manifest = json.loads((out / "run_manifest.json").read_text())
    threads = manifest["reproducibility"]["fast_paths"]["threads"]
    assert threads["requested"] == 4 and threads["effective"] == 1


# --------------------------------------------------------------------------
# F3: SIGTERM and SIGKILL to the parent of a worker run
# --------------------------------------------------------------------------


def _children(pid: int) -> list[int]:
    text = subprocess.run(["ps", "-A", "-o", "pid=,ppid="], capture_output=True,
                          text=True, check=True).stdout
    pairs = (line.split() for line in text.splitlines())
    return [int(a) for a, p in (q for q in pairs if len(q) == 2) if int(p) == pid]


def _alive(pids: list[int]) -> list[int]:
    alive = []
    for pid in pids:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            continue
        except PermissionError:  # pragma: no cover - a recycled pid
            continue
        alive.append(pid)
    return alive


def _start(tmp_path: Path, data, phase: str, mode: str, b_total: int,
           new_session: bool = False):
    work = tmp_path / "temp"
    work.mkdir()
    err = tmp_path / "stderr.txt"
    cmd = [sys.executable, str(HERE / "_sigterm_driver.py"), phase, "call",
           *_write_inputs(tmp_path / "in", data), "--mode", mode,
           "--fdr-replicates", str(b_total), "--workers", "2",
           "--temp-dir", str(work), "--out", str(tmp_path / "out")]
    env = dict(os.environ, LC_ALL="C", LANG="C")
    handle = open(err, "w")  # noqa: SIM115 - closed by the caller
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=handle, env=env,
                            start_new_session=new_session)
    return proc, err, work, handle


def _wait_for(path: Path, text: str, count: int, proc, timeout: float = 120.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if path.read_text().count(text) >= count:
            return
        if proc.poll() is not None:
            pytest.fail(f"the run ended early:\n{path.read_text()}")
        time.sleep(0.05)
    proc.kill()
    pytest.fail(f"no {text!r} in {timeout} s:\n{path.read_text()}")


def _leftovers(tmp_path: Path, work: Path) -> tuple[list[str], list[str]]:
    out = tmp_path / "out"
    csvs = [n for n in CSVS if (out / n).exists()]
    files = sorted(str(p.relative_to(work)) for p in work.rglob("*"))
    return csvs, files


def _kill_leftovers(pids):
    for pid in _alive(pids):
        os.kill(pid, signal.SIGKILL)


@pytest.mark.parametrize("phase,mode,b_total,marks", [
    ("record", "win", 40, 3),
    ("drain", "adj", 4, 1),
])
def test_sigterm_to_the_parent_cleans_up(tmp_path, data, phase, mode, b_total,
                                         marks):
    proc, err, work, handle = _start(tmp_path, data, phase, mode, b_total)
    children: list[int] = []
    try:
        _wait_for(err, f"MARK {phase}", marks, proc)
        time.sleep(1.0)                      # the workers have started
        children = _children(proc.pid)
        assert children, "no worker processes were found"
        started = time.monotonic()
        proc.send_signal(signal.SIGTERM)
        rc = proc.wait(timeout=30)
        cleanup_s = time.monotonic() - started
        time.sleep(5.0)
        alive = _alive(children)
        csvs, files = _leftovers(tmp_path, work)
        assert rc == -signal.SIGTERM, (rc, err.read_text())
        assert csvs == []
        assert alive == [], alive
        assert files == [], files
        assert cleanup_s < 10.0, cleanup_s
    finally:
        handle.close()
        if proc.poll() is None:
            proc.kill()
        _kill_leftovers(children)


def test_sigterm_to_the_process_group_cleans_up(tmp_path, data):
    proc, err, work, handle = _start(tmp_path, data, "drain", "win", 4,
                                     new_session=True)
    children: list[int] = []
    try:
        _wait_for(err, "MARK drain", 1, proc)
        time.sleep(1.0)
        children = _children(proc.pid)
        assert children
        os.killpg(proc.pid, signal.SIGTERM)
        rc = proc.wait(timeout=30)
        time.sleep(5.0)
        alive = _alive(children)
        csvs, files = _leftovers(tmp_path, work)
        assert rc != 0
        assert csvs == []
        assert alive == [], alive
        assert files == [], files
    finally:
        handle.close()
        if proc.poll() is None:
            proc.kill()
        _kill_leftovers(children)


def test_sigkill_to_the_parent_ends_the_workers(tmp_path, data):
    proc, err, work, handle = _start(tmp_path, data, "drain", "win", 4)
    children: list[int] = []
    try:
        _wait_for(err, "MARK drain", 1, proc)
        time.sleep(1.0)
        children = _children(proc.pid)
        assert children
        proc.kill()
        assert proc.wait(timeout=30) == -signal.SIGKILL
        time.sleep(5.0)
        assert _alive(children) == []
    finally:
        handle.close()
        _kill_leftovers(children)


def test_the_temp_dir_help_documents_sigkill():
    from eiger2 import cli

    text = cli.build_parser().format_help()
    for action in cli.build_parser()._subparsers._group_actions[0].choices[
            "call"]._actions:
        if "--temp-dir" in action.option_strings:
            text = action.help
    assert "SIGKILL" in text and "SIGTERM" in text


def test_the_sigterm_handler_is_restored_after_the_run(data):
    before = signal.getsignal(signal.SIGTERM)
    betas, locations = data
    run = call_coordinated_regions(
        betas, locations, config=_config("adj", 3),
        execution=ExecutionConfig(workers=2))
    assert signal.getsignal(signal.SIGTERM) is before
    info = run.manifest["execution"]["resolved"]["worker_run"]
    assert info["sigterm_handler"] == "installed"
    assert "terminated_by" not in info


def test_no_sigterm_handler_off_the_main_thread(data):
    import threading

    betas, locations = data
    box = {}

    def target():
        box["run"] = call_coordinated_regions(
            betas, locations, config=_config("adj", 3),
            execution=ExecutionConfig(workers=2))

    thread = threading.Thread(target=target)
    thread.start()
    thread.join(timeout=600)
    info = box["run"].manifest["execution"]["resolved"]["worker_run"]
    assert info["sigterm_handler"] == "not installed: not the main thread"
