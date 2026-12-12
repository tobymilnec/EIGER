# EIGER software task interface.
#
# Scope: the installed package only -- lint, software tests, isolated build,
# installed-wheel validation and smoke runs of every documented command over
# the synthetic example.  No cohort data, paper analyses or benchmarks.
#
# Nothing in this file downloads data, touches a cohort, or removes a file it
# did not itself create.  `make` on its own only prints help.
#
# Requires GNU make and bash (/bin/bash, for `set -o pipefail`); tested with
# the stock macOS make 3.81 and bash 3.2, and GNU make on Linux.  Use a Python
# that the package supports (3.11-3.12):
#
#     make check PYTHON=python3.12
#
# Every path a recipe expands is quoted, so a checkout, PYTHON or TMPDIR whose
# path contains a space works.  A recipe whose pipe feeds a later step sets
# `pipefail`, so a failure on the left of the pipe is not hidden (P1 M7c F3).

SHELL := /bin/bash

PYTHON ?= python3
PIP    := "$(PYTHON)" -m pip
# Invoked through the selected interpreter so every target uses the same
# environment; `wheel-check` and `wheel-gate` instead use the `eiger2` console
# script of the temporary environment they install the built wheel into.
# A command line, not a path: it is expanded unquoted on purpose.
EIGER2 ?= "$(PYTHON)" -m eiger2.cli

# The software scope already validated in CI.
LINT_PATHS := Python/eiger2 tests tools examples
TEST_PATHS := tests

DIST_DIR ?= dist
# One source of the version: Python/eiger2/__init__.py.
VERSION  := $(shell sed -n 's/^__version__ = "\(.*\)"$$/\1/p' "$(CURDIR)/Python/eiger2/__init__.py")

# Helper scripts.  Both are ordinary Python scripts with their own tests in
# `tests/`, so a target's verdict is tested logic rather than shell.
#
# `check_smoke_manifest.py` is stdlib-only, and so are `check_wheel.py`'s
# `environment`, `contents` and `sdist` modes: they inspect PYTHONPATH and read
# the archives without installing or importing them.  `check_wheel.py
# installed` is deliberately not stdlib-only -- after auditing provenance it
# imports the installed eiger2 and runs one small permutation-FDR call, so that
# the artefact a user installs is exercised rather than only opened.  Those
# imports resolve inside the isolated environment the target just built the
# wheel into, never from the checkout; the mode's own path checks enforce that.
WHEEL_CHECKER   := $(CURDIR)/tools/check_wheel.py
MANIFEST_CHECKER := $(CURDIR)/tools/check_smoke_manifest.py
RUN_COMPARER    := $(CURDIR)/tools/compare_runs.py
EXAMPLE_SCRIPT  := $(CURDIR)/examples/make_example_data.py

# Optional modules a default install must not contain.
DEFAULT_ABSENT := --require-absent numba --require-absent sklearn \
                  --require-absent diptest

.DEFAULT_GOAL := help
.PHONY: help install-dev lint test build wheel-check wheel-gate \
        smoke-newer smoke-legacy smoke check reference-env differential

help: ## Show this help
	@echo "EIGER $(VERSION) -- software development tasks"
	@echo
	@awk 'BEGIN {FS = ":.*## "} /^[a-z][a-z-]*:.*## / \
	      {printf "  make %-13s %s\n", $$1, $$2}' $(MAKEFILE_LIST)
	@echo
	@echo "  PYTHON=$(PYTHON)  (override to select an interpreter)"
	@echo "  Smoke and wheel targets work in temporary directories only."

install-dev: ## Install the package editably with the legacy and dev extras
	$(PIP) install -e ".[legacy,dev]"

lint: ## Ruff over the package, tests, tools and example
	"$(PYTHON)" -m ruff check $(LINT_PATHS)

test: ## Run the software test suite
	"$(PYTHON)" -m pytest $(TEST_PATHS) -q

build: ## Build the sdist and wheel into dist/ (dist/ is never cleaned)
	@echo "[build] writing to $(DIST_DIR)/ -- the directory is never cleaned;"
	@echo "[build] an artefact of the same name is replaced by the new build"
	"$(PYTHON)" -m build --outdir "$(DIST_DIR)" .

# ---------------------------------------------------------------------------
# Shared building blocks
#
# `wheel-check`, `wheel-gate` and the smoke targets are assembled from these so
# there is one implementation of each step rather than one per target, and so
# CI can run exactly what a contributor runs.  Each block is one `&&` chain in
# the calling recipe's single shell: `TMP`, `WHEEL` and the `SMOKE_*` variables
# set by an earlier block are visible to a later one.  `$(1)` is the label the
# calling target prints under.
# ---------------------------------------------------------------------------

# One temporary directory per invocation, outside the repository, removed on
# exit.  The trap removes only the directory mktemp just created.
define tmp_setup
TMP="$$(mktemp -d "$${TMPDIR:-/tmp}/eiger-$(1).XXXXXX")" && \
trap 'test -n "$$TMP" && rm -rf "$$TMP"' EXIT HUP INT TERM && \
echo "[$(1)] temporary directory: $$TMP"
endef

# The forbidden directories every wheel target checks against: the checkout,
# and under Actions the workspace as well.
FORBID := --forbid "$(CURDIR)" $${GITHUB_WORKSPACE:+--forbid "$$GITHUB_WORKSPACE"}

# Isolated sdist and wheel into $$TMP/dist rather than dist/, so a
# contributor's own distributions are never overwritten.  `python -m build`
# builds the sdist first and then the wheel FROM that sdist, so a wheel that
# passes the audit also shows the sdist is self-contained.  Exactly one of each
# must exist; `check_wheel.py contents` and `sdist` then audit the archives --
# filename, version, platform tag, modules, requirements, licence, entry point.
#
# PYTHONPATH is inspected before anything is built: a checkout on it does not
# merely shadow an import, it makes pip read the editable install's
# `eiger.egg-info` and skip installing the wheel at all.
define wheel_build
"$(PYTHON)" "$(WHEEL_CHECKER)" --version $(VERSION) environment $(FORBID) && \
{ "$(PYTHON)" -m build --outdir "$$TMP/dist" "$(CURDIR)" > "$$TMP/build.log" 2>&1 \
  || { cat "$$TMP/build.log" >&2; exit 1; } ; } && \
echo "[$(1)] isolated sdist and wheel built (wheel built from the sdist)" && \
set -- "$$TMP"/dist/*.whl && \
if [ "$$#" -ne 1 ]; then \
    echo "[$(1)] expected exactly one wheel, found $$#" >&2; exit 1; \
fi && \
WHEEL="$$1" && \
test -f "$$WHEEL" && \
set -- "$$TMP"/dist/*.tar.gz && \
if [ "$$#" -ne 1 ]; then \
    echo "[$(1)] expected exactly one sdist, found $$#" >&2; exit 1; \
fi && \
SDIST="$$1" && \
echo "[$(1)] candidate wheel: $$(basename "$$WHEEL"); sdist: $$(basename "$$SDIST")" && \
"$(PYTHON)" "$(WHEEL_CHECKER)" --version $(VERSION) contents "$$WHEEL" && \
"$(PYTHON)" "$(WHEEL_CHECKER)" --version $(VERSION) sdist "$$SDIST"
endef

# A fresh virtual environment outside the repository, installed from the built
# wheel WITHOUT extras and never from `.`, an index copy of eiger or an
# editable checkout.  pip's own output names the wheel it processed, and
# check_wheel.py later confirms the same provenance from installed metadata.
define wheel_venv
"$(PYTHON)" -m venv "$$TMP/venv" && \
"$$TMP/venv/bin/python" -m pip install --disable-pip-version-check "$$WHEEL" && \
"$$TMP/venv/bin/python" -m pip check && \
echo "[$(1)] default install (no extras): pip check ok"
endef

# Every import and CLI check runs from $$TMP/run, which is not the source
# checkout, with the checker copied there so even its own directory on
# sys.path is a temporary one.  PYTHONPATH is deliberately not unset: the
# checker inspects it and fails if it -- or sys.path, or the working
# directory, or the imported module itself -- reaches into the checkout or,
# under Actions, into $$GITHUB_WORKSPACE.  `$(2)` is extra `installed` options.
define wheel_imports
mkdir -p "$$TMP/run" && \
cp "$(WHEEL_CHECKER)" "$$TMP/run/check_wheel.py" && \
( cd "$$TMP/run" && "$$TMP/venv/bin/python" check_wheel.py \
      --version $(VERSION) installed --wheel "$$WHEEL" $(FORBID) $(2) ) && \
( cd "$$TMP/run" && "$$TMP/venv/bin/eiger2" --help > /dev/null ) && \
test "$$(cd "$$TMP/run" && "$$TMP/venv/bin/eiger2" --version)" = "eiger $(VERSION)" && \
echo "[$(1)] eiger2 console entry point ok (eiger $(VERSION))"
endef

# The legacy extra added to the same environment from the same wheel.
define wheel_legacy_extra
"$$TMP/venv/bin/python" -m pip install --disable-pip-version-check "$$WHEEL[legacy]" && \
"$$TMP/venv/bin/python" -m pip check && \
echo "[$(1)] legacy extra installed: pip check ok"
endef

# The fast extra (numba only: the compiled kernels) added to the same
# environment from the same wheel, before the legacy extra, so the kernels are
# checked in the install `pip install "eiger[fast]"` gives.
define wheel_fast_extra
"$$TMP/venv/bin/python" -m pip install --disable-pip-version-check "$$WHEEL[fast]" && \
"$$TMP/venv/bin/python" -m pip check && \
echo "[$(1)] fast extra installed: pip check ok"
endef
FAST_ONLY := --fast --require-absent sklearn --require-absent diptest

# ---------------------------------------------------------------------------
# Installed-wheel checks
# ---------------------------------------------------------------------------

wheel-check: ## Build sdist and wheel in isolation; audit both; check a default install
	@$(call tmp_setup,wheel-check) && \
	$(call wheel_build,wheel-check) && \
	$(call wheel_venv,wheel-check) && \
	$(call wheel_imports,wheel-check,$(DEFAULT_ABSENT))

# The complete installed-wheel gate CI runs: one build, one temporary
# environment, every documented command driven through the wheel's own console
# script -- first as a default install (the legacy option must then fail with
# the install hint), then with the fast extra (the compiled kernels), then
# with the legacy extra added; the parallel smoke run comes last, when every
# kernel's self-test can run.
wheel-gate: ## The full installed-wheel gate: build, audit, default and legacy installs, smoke runs
	@$(call tmp_setup,wheel-gate) && \
	$(call wheel_build,wheel-gate) && \
	$(call wheel_venv,wheel-gate) && \
	$(call wheel_imports,wheel-gate,$(DEFAULT_ABSENT)) && \
	SMOKE_PY="$$TMP/venv/bin/python" && \
	SMOKE_EIGER2="$$TMP/venv/bin/eiger2" && \
	smoke_eiger2() { "$$SMOKE_EIGER2" "$$@"; } && \
	echo "[wheel-gate] smoke runs use the installed wheel: $$SMOKE_EIGER2" && \
	cd "$$TMP/run" && \
	$(smoke_inputs) && \
	$(smoke_newer) && \
	$(smoke_matrix) && \
	$(smoke_convert) && \
	$(smoke_annotate) && \
	$(smoke_legacy_needs_extra) && \
	$(call wheel_fast_extra,wheel-gate) && \
	$(call wheel_imports,wheel-gate,$(FAST_ONLY)) && \
	$(smoke_fast_only) && \
	$(call wheel_legacy_extra,wheel-gate) && \
	$(call wheel_imports,wheel-gate,--legacy) && \
	$(smoke_legacy) && \
	$(smoke_compare) && \
	$(smoke_fast) && \
	echo "[wheel-gate] installed wheel audited; every documented command passed"

# ---------------------------------------------------------------------------
# Smoke runs
#
# The example generator is copied into a private temporary directory and
# writes there, so the checkout is never touched.  `SMOKE_PY` and the shell
# function `smoke_eiger2` are the interpreter and command under test: the
# selected interpreter for `make smoke`, the temporary wheel environment's own
# executables for `make wheel-gate`.  Every run's outputs are judged by
# tools/check_smoke_manifest.py from the manifest and the tables it describes.
# ---------------------------------------------------------------------------
define smoke_inputs
cp "$(EXAMPLE_SCRIPT)" "$$TMP/make_example_data.py" && \
( cd "$$TMP" && "$$SMOKE_PY" make_example_data.py --out "$$TMP/data" > "$$TMP/generate.log" ) && \
echo "[smoke] synthetic example generated" && \
DATA="$$TMP/data"
endef

define smoke_check
"$$SMOKE_PY" "$(MANIFEST_CHECKER)" "$$OUT" --exit-code "$$rc" --version $(VERSION)
endef

define smoke_newer
OUT="$$TMP/out_newer" && \
echo "[smoke] eiger2 call (default: mode win)" && \
{ smoke_eiger2 call --betas "$$DATA/betas.tsv" --locations "$$DATA/cpgs.tsv" \
      --out "$$OUT" --quiet; rc=$$?; } && \
$(smoke_check) --profile newer --mode win --axis-mode descriptive
endef

define smoke_matrix
OUT="$$TMP/out_matrix" && \
echo "[smoke] eiger2 call --matrix (single-table input)" && \
{ smoke_eiger2 call --matrix "$$DATA/matrix.tsv" --out "$$OUT" --quiet; rc=$$?; } && \
$(smoke_check) --profile newer && \
cmp -s "$$OUT/regions.csv" "$$TMP/out_newer/regions.csv" && \
echo "[smoke] --matrix regions.csv identical to --betas/--locations"
endef

# eiger2 annotate on the default run's regions, with the example's labels:
# it must write its tables and label the calling-sample inference.
define smoke_annotate
OUT="$$TMP/out_annotate" && \
echo "[smoke] eiger2 annotate" && \
smoke_eiger2 annotate --regions "$$TMP/out_newer/regions.csv" \
    --betas "$$DATA/betas.tsv" --locations "$$DATA/cpgs.tsv" \
    --labels "$$DATA/labels.tsv" --contrast high,low --n-permutations 999 \
    --out "$$OUT" --quiet > /dev/null && \
test -s "$$OUT/annotations.csv" && test -s "$$OUT/annotated_regions.bed" && \
"$$SMOKE_PY" -c "import json, sys; m = json.load(open(sys.argv[1])); \
assert m['inference'] == 'selective (calling samples)', m['inference']; \
assert m['test'] == 'permutation' and m['same_matrix_as_call'] is True" \
    "$$OUT/annotate_manifest.json" && \
echo "[smoke] annotations.csv written; calling-sample inference labelled"
endef

# eiger2 convert, then eiger2 call on its .npy output: identical to the text
# run as tools/compare_runs.py defines it (--converted-inputs checks that the
# .npy was converted from the same text files).
define smoke_convert
echo "[smoke] eiger2 convert, then eiger2 call --betas X.npy" && \
smoke_eiger2 convert --betas "$$DATA/betas.tsv" --locations "$$DATA/cpgs.tsv" \
    --out "$$TMP/converted/betas.npy" > /dev/null && \
OUT="$$TMP/out_npy" && \
{ smoke_eiger2 call --betas "$$TMP/converted/betas.npy" \
      --samples "$$TMP/converted/betas.samples.tsv" \
      --locations "$$TMP/converted/betas.locations.tsv" --out "$$OUT" --quiet; \
  rc=$$?; } && \
$(smoke_check) --profile newer --mode win && \
"$$SMOKE_PY" "$(RUN_COMPARER)" --converted-inputs "$$TMP/out_newer" "$$OUT"
endef

# A fast-only install (numba, no scikit-learn): the kernels `call` uses by
# default (mode win) must pass their self-test. `legacy_covariance` cannot be
# tested without the legacy extra (its reference is functions/processing), so
# `selftest --require` exits 1 here by design; the report must say why.
# Then the parallel comparison (below) runs on this install, with
# scikit-learn shown to be absent (M7c fix F1).  Fresh caches in $$TMP, exported for the rest of the gate, so no verdict from
# outside this run is reused.
define smoke_fast_only
export EIGER_CACHE_DIR="$$TMP/eiger_cache" NUMBA_CACHE_DIR="$$TMP/numba_cache" && \
echo "[smoke] eiger2 selftest, fast extra only" && \
smoke_eiger2 selftest > "$$TMP/selftest_fast_only.json" && \
"$$SMOKE_PY" -c "import json, sys; r = json.load(open(sys.argv[1])); \
k = r['fast_paths']['kernels']; \
assert r['random_streams']['rng_stream_matches_reference'], r['random_streams']; \
assert k['centre']['status'] == 'passed' and k['pair_statistic']['status'] == 'passed', k; \
assert 'not importable' in k['legacy_covariance']['reason'], k['legacy_covariance']" \
    "$$TMP/selftest_fast_only.json" && \
echo "[smoke] fast extra only: centre and pair_statistic passed; legacy_covariance needs [legacy]" && \
"$$SMOKE_PY" -c "import importlib.util as u; \
assert u.find_spec('sklearn') is None, 'scikit-learn is installed: not a fast-only install'" && \
echo "[smoke] fast extra only: scikit-learn is not importable" && \
$(call smoke_parallel,fast-only)
endef

# The installed-wheel parallel comparison (P1 M7c F1), run twice: on the
# fast-only install (numba, no scikit-learn; M7c fix F1, so a [legacy]
# dependency leaking into the win or parallel path fails the gate), and last
# in the gate, when the fast and legacy extras are both installed, after
# `selftest --require` has passed every kernel.  `convert --codes` must write
# exact uint8 codes (the example rounded to 2 decimals: at most 101 distinct
# values), and `call` on those codes with --workers 2 --threads 2
# --fast-paths require must have run on 2 workers and the compiled kernels on
# 2 threads, and give the same results as the same command with --workers 1
# --fast-paths off, as tools/compare_runs.py defines them (the three CSVs
# byte for byte, and the manifest).  `$(1)` labels the stage and its folders.
# SMOKE_FAST_ARGS is appended to the parallel runs only; it is empty in the
# gate.  A value that changes results (`--permutation-seed 2`) must make the
# gate fail, which is how the comparison itself is tested.
SMOKE_FAST_ARGS ?=
define smoke_fast_call
smoke_eiger2 call --betas "$$CODES/betas.codes.npy" --lut "$$CODES/betas.lut.npy" \
    --samples "$$CODES/betas.samples.tsv" --locations "$$CODES/betas.locations.tsv" \
    --out "$$OUT" --quiet
endef
define smoke_parallel
CODES="$$TMP/codes_$(1)" && \
"$$SMOKE_PY" -c "import sys; src = open(sys.argv[1]); dst = open(sys.argv[2], 'w'); \
dst.write(src.readline()); \
dst.writelines('\t'.join(v if v in ('', 'NA') else '%.2f' % float(v) \
    for v in line.rstrip('\n').split('\t')) + '\n' for line in src); dst.close()" \
    "$$DATA/betas.tsv" "$$TMP/betas_2dp.tsv" && \
smoke_eiger2 convert --betas "$$TMP/betas_2dp.tsv" --locations "$$DATA/cpgs.tsv" \
    --out "$$CODES/betas.npy" --codes > /dev/null && \
test -s "$$CODES/betas.codes.npy" && test -s "$$CODES/betas.lut.npy" && \
echo "[smoke] ($(1)) eiger2 convert --codes: uint8 codes and lookup table written" && \
OUT="$$TMP/out_$(1)_w2t2" && \
echo "[smoke] ($(1)) eiger2 call on the codes: --workers 2 --threads 2 --fast-paths require" && \
{ $(smoke_fast_call) --workers 2 --threads 2 --fast-paths require $(SMOKE_FAST_ARGS); \
  rc=$$?; } && \
$(smoke_check) --profile newer --mode win --workers 2 --fast-threads 2 && \
OUT="$$TMP/out_$(1)_w1_off" && \
echo "[smoke] ($(1)) eiger2 call on the codes: --workers 1 --fast-paths off" && \
{ $(smoke_fast_call) --workers 1 --fast-paths off; rc=$$?; } && \
$(smoke_check) --profile newer --mode win --workers 1 && \
"$$SMOKE_PY" "$(RUN_COMPARER)" "$$TMP/out_$(1)_w1_off" "$$TMP/out_$(1)_w2t2" && \
echo "[smoke] ($(1)) --workers 2 --threads 2 identical to --workers 1 --fast-paths off"
endef
define smoke_fast
echo "[smoke] eiger2 selftest --require" && \
smoke_eiger2 selftest --require > "$$TMP/selftest.json" && \
echo "[smoke] kernel self-test and random streams passed" && \
$(call smoke_parallel,fast+legacy)
endef

define smoke_legacy_needs_extra
echo "[smoke] eiger2 call --mode adj without the legacy extra must refuse" && \
{ smoke_eiger2 call --betas "$$DATA/betas.tsv" --locations "$$DATA/cpgs.tsv" \
      --out "$$TMP/out_legacy_no_extra" --mode adj --quiet 2> "$$TMP/no_extra.err"; \
  rc=$$?; } && \
if [ "$$rc" -ne 1 ] || ! grep -q "pip install numba scikit-learn" "$$TMP/no_extra.err"; then \
    echo "[smoke] expected exit 1 with the install hint, got $$rc:" >&2; \
    cat "$$TMP/no_extra.err" >&2; exit 1; \
fi && \
echo "[smoke] refused with the install hint, as documented"
endef

# Mode adj, then its alias --legacy, which must give identical results as
# tools/compare_runs.py defines them.
define smoke_legacy
OUT="$$TMP/out_legacy" && \
echo "[smoke] eiger2 call --mode adj" && \
{ smoke_eiger2 call --betas "$$DATA/betas.tsv" --locations "$$DATA/cpgs.tsv" \
      --out "$$OUT" --mode adj --quiet; rc=$$?; } && \
$(smoke_check) --profile legacy --mode adj && \
OUT="$$TMP/out_legacy_alias" && \
echo "[smoke] eiger2 call --legacy (alias of --mode adj)" && \
{ smoke_eiger2 call --betas "$$DATA/betas.tsv" --locations "$$DATA/cpgs.tsv" \
      --out "$$OUT" --legacy --quiet; rc=$$?; } && \
$(smoke_check) --profile legacy --mode adj && \
"$$SMOKE_PY" "$(RUN_COMPARER)" "$$TMP/out_legacy" "$$OUT"
endef

define smoke_compare
echo "[smoke] eiger2 compare" && \
smoke_eiger2 compare --regions-a "$$TMP/out_newer/regions.csv" \
    --regions-b "$$TMP/out_legacy/regions.csv" --out "$$TMP/out_compare" > /dev/null && \
test -s "$$TMP/out_compare/comparison_summary.csv" && \
echo "[smoke] comparison_summary.csv written"
endef

define smoke_under_test
SMOKE_PY="$(PYTHON)" && smoke_eiger2() { $(EIGER2) "$$@"; }
endef

smoke-newer: ## Default caller over a temporary copy of the synthetic example
	@$(call tmp_setup,smoke) && \
	$(smoke_under_test) && \
	$(smoke_inputs) && \
	$(smoke_newer)

smoke-legacy: ## Legacy caller over a temporary copy of the synthetic example
	@$(call tmp_setup,smoke) && \
	$(smoke_under_test) && \
	$(smoke_inputs) && \
	$(smoke_legacy)

smoke: ## Every documented command over one generated temporary input
	@$(call tmp_setup,smoke) && \
	$(smoke_under_test) && \
	$(smoke_inputs) && \
	$(smoke_newer) && \
	$(smoke_matrix) && \
	$(smoke_convert) && \
	$(smoke_annotate) && \
	$(smoke_legacy) && \
	$(smoke_compare)

check: lint test wheel-check smoke ## The complete local software gate
	@echo "[check] lint, software tests, isolated wheel check and smoke runs passed"

# ---------------------------------------------------------------------------
# Differential identity test against a reference release
#
# `tools/compare_runs.py` is the single definition of identical results.
# `make reference-env` installs the reference release from its Git tag (never
# from the working tree) into a virtual environment OUTSIDE the checkout, with
# the benchmark lock file's dependency versions; `make differential` then runs
# every case of tools/differential_cases.py through `eiger2 call` with both
# interpreters and compares the outputs. Both must share the locked
# dependency versions and BLAS (the runner checks), e.g.
#
#     python -m pip install -c constraints/benchmark-2026.txt -e ".[legacy,dev]"
#     make reference-env PYTHON=python REFERENCE_ENV=$HOME/eiger-ref-v2.2.0
#     make differential PYTHON=python \
#         REFERENCE_PYTHON=$HOME/eiger-ref-v2.2.0/bin/python
# ---------------------------------------------------------------------------
REFERENCE_TAG     ?= v2.2.0
REFERENCE_ENV     ?= $${TMPDIR:-/tmp}/eiger-reference-$(REFERENCE_TAG)
REFERENCE_PYTHON  ?= $(REFERENCE_ENV)/bin/python
CONSTRAINTS       ?= $(CURDIR)/constraints/benchmark-2026.txt
DIFFERENTIAL_ARGS ?= --jobs 4

reference-env: ## Install REFERENCE_TAG (default v2.2.0) from its tag into REFERENCE_ENV with the lock file
	@ENV="$(REFERENCE_ENV)" && \
	case "$$ENV" in "$(CURDIR)"|"$(CURDIR)"/*) \
	    echo "[reference-env] REFERENCE_ENV must lie outside the checkout" >&2; \
	    exit 1;; esac && \
	SRC="$$(mktemp -d "$${TMPDIR:-/tmp}/eiger-reference-src.XXXXXX")" && \
	trap 'test -n "$$SRC" && rm -rf "$$SRC"' EXIT HUP INT TERM && \
	set -o pipefail && \
	git -C "$(CURDIR)" archive "$(REFERENCE_TAG)" | tar -x -C "$$SRC" && \
	echo "[reference-env] $(REFERENCE_TAG) = $$(git -C "$(CURDIR)" rev-parse "$(REFERENCE_TAG)^{commit}")" && \
	"$(PYTHON)" -m venv "$$ENV" && \
	"$$ENV/bin/python" -m pip install --disable-pip-version-check -q \
	    -c "$(CONSTRAINTS)" "$$SRC[legacy]" && \
	"$$ENV/bin/python" -m pip check && \
	echo "[reference-env] $(REFERENCE_TAG) installed: $$ENV/bin/python"

differential: ## Compare the checkout with REFERENCE_PYTHON on every differential case
	"$(PYTHON)" "$(CURDIR)/tools/differential.py" --reference-python "$(REFERENCE_PYTHON)" \
	    --candidate-python "$(PYTHON)" --candidate-pythonpath "$(CURDIR)/Python" \
	    $(DIFFERENTIAL_ARGS)
