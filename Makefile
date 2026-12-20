.DEFAULT_GOAL := help

PYTHON          ?= python3
DAG_YAML        ?= curriculum/dag.yaml
DAG_SCHEMA      ?= curriculum/schemas/dag.schema.json
DAG_JSON        ?= curriculum/dag.json
VALIDATE_DAG    ?= scripts/validate_dag.py
SCAFFOLD_SCRIPT ?= scripts/scaffold_module.py
MODULES_DIR     ?= modules
DAG_TESTS       ?= tests/test_validate_dag.py
PYTEST_ARGS     ?=

SORT_KEYS ?=
ID        ?=
DRY_RUN   ?=
FORCE     ?=

SORT_FLAG    := $(if $(filter 1 true yes,$(SORT_KEYS)),--sort-keys,)
DRY_RUN_FLAG := $(if $(filter 1 true yes,$(DRY_RUN)),--dry-run,)
FORCE_FLAG   := $(if $(filter 1 true yes,$(FORCE)),--force,)

.PHONY: help install-validator sync dag-validate dag-compile dag-check-sync dag-check test-dag test-core test-cert test-m00 test-m01 test-m02 test-m03 test-m04 test-m05 test-m06 test-m07 test-m08 test-m09 test-m10 test-m11 test-m12 test-m13 test-research test-all test scaffold-module cert-dry-run cert-dry-run-all lint ci

help: ## Show available targets and overridable variables
	@awk 'BEGIN {FS = ":.*## "}; /^[a-zA-Z0-9_-]+:.*## / {printf "  %-20s %s\n", $$1, $$2}' $(MAKEFILE_LIST)

install-validator: ## Install dependencies for DAG validation and pytest (swap to uv sync once locked)
	$(PYTHON) -m pip install "pyyaml>=6.0" "jsonschema>=4.18" "pytest>=8.0"

dag-validate: ## Validate all 6 DAG invariants strictly without writing dag.json
	$(PYTHON) $(VALIDATE_DAG) \
		--yaml "$(DAG_YAML)" \
		--schema "$(DAG_SCHEMA)" \
		--out "$(DAG_JSON)" \
		--check-only --strict

dag-compile: ## Validate dag.yaml strictly and compile curriculum/dag.json [SORT_KEYS=1]
	$(PYTHON) $(VALIDATE_DAG) \
		--yaml "$(DAG_YAML)" \
		--schema "$(DAG_SCHEMA)" \
		--out "$(DAG_JSON)" \
		--strict $(SORT_FLAG)

dag-check-sync: ## Fail if curriculum/dag.json has drifted from curriculum/dag.yaml [SORT_KEYS=1]
	$(PYTHON) $(VALIDATE_DAG) \
		--yaml "$(DAG_YAML)" \
		--schema "$(DAG_SCHEMA)" \
		--out "$(DAG_JSON)" \
		--check-synced --strict $(SORT_FLAG)

dag-check: dag-validate dag-check-sync ## Run strict DAG validation and JSON sync drift check

test-dag: ## Run pytest suite for validate_dag.py [PYTEST_ARGS=...]
	$(PYTHON) -m pytest -v $(PYTEST_ARGS) $(DAG_TESTS)

test: test-dag ## Run repository test suites (extend as dpp_core/dpp_cert tests land)

scaffold-module: ## Scaffold one module skeleton from dag.yaml (ID=M9 [DRY_RUN=1] [FORCE=1])
	@if [ -z "$(ID)" ]; then \
		echo "ERROR: Missing ID. Usage: make scaffold-module ID=M9 [DRY_RUN=1] [FORCE=1]" >&2; \
		exit 2; \
	fi
	@if [ ! -f "$(SCAFFOLD_SCRIPT)" ]; then \
		echo "ERROR: $(SCAFFOLD_SCRIPT) not found yet. Expected CLI: --module-id <ID> --dag $(DAG_YAML) --modules-dir $(MODULES_DIR) [--dry-run] [--force]" >&2; \
		exit 2; \
	fi
	$(PYTHON) $(SCAFFOLD_SCRIPT) \
		--module-id "$(ID)" \
		--dag "$(DAG_YAML)" \
		--modules-dir "$(MODULES_DIR)" \
		$(DRY_RUN_FLAG) $(FORCE_FLAG)

ci: dag-validate dag-check-sync test-dag ## Run the full local pre-push check matching CI

sync: ## Resolve and install locked core, lab, and dev dependencies via uv
	uv sync --extra lab --extra dev

test-core: ## Run dpp_core and scaffolder pytest suites on CPU float64
	JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 $(PYTHON) -m pytest -v tests/test_scaffold_module.py tests/test_dpp_core.py

test-cert: ## Run dpp_cert Open Badges 3.0 and PDF verification tests
	$(PYTHON) -m pytest -v tests/test_dpp_cert.py

test-m00: ## Run M00 entry diagnostic and assessment tests (pure Python + NumPy)
	$(PYTHON) -m pytest -v tests/test_m00_assessments.py modules/M00-entry-diagnostic/tests/test_m00.py

test-m01: ## Run M01 measure, L^p, and CF inversion tests on CPU float64
	JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 $(PYTHON) -m pytest -v tests/test_m01_assessments.py modules/M01-measure-lp-foundations/tests/test_m01.py

test-m02: ## Run M02 JAX autodiff, custom-VJP IFT, and recompilation tests on CPU float64
	JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 $(PYTHON) -m pytest -v tests/test_m02_assessments.py modules/M02-jax-autodiff/tests/test_m02.py

test-m03: ## Run M03 functional analysis, Besov, and Gagliardo tests on CPU float64
	JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 $(PYTHON) -m pytest -v tests/test_m03_assessments.py modules/M03-functional-analysis-besov/tests/test_m03.py

test-m04: ## Run M04 stiff ODE stability, convergence-order, and Diffrax adjoint tests on CPU float64
	JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 $(PYTHON) -m pytest -v tests/test_m04_assessments.py modules/M04-numerical-stiff-neural-odes/tests/test_m04.py

test-m05: ## Run M05 stochastic processes, fBm, codifference, and LFSM tests on CPU float64
	JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 $(PYTHON) -m pytest -v tests/test_m05_assessments.py modules/M05-stochastic-levy-lfsm/tests/test_m05.py

test-m06: ## Run M06 NUTS heavy-tail, ELBO variance, tempered SMC, and SBC tests on CPU float64
	JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 $(PYTHON) -m pytest -v tests/test_m06_assessments.py modules/M06-probabilistic-programming-sbi/tests/test_m06.py

test-m07: ## Run M07 Mittag-Leffler, GL FFT custom-VJP, and Stynes graded L1 tests on CPU float64
	JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 $(PYTHON) -m pytest -v tests/test_m07_assessments.py modules/M07-fractional-calculus-spectral/tests/test_m07.py

test-m08: ## Run M08 Neural SDE, Levy-SDE, Caputo fNODE, Girsanov guard, and ECF/FLOM tests on CPU float64
	JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 $(PYTHON) -m pytest -v tests/test_m08_assessments.py modules/M08-neural-sdes-levy-fnodes/tests/test_m08.py

test-m09: ## Run M09 golden exemplar numerical and assessment tests on CPU float64
	JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 $(PYTHON) -m pytest -v tests/test_m09_assessments.py modules/M09-lrd-heavy-tails-variance-trap/tests/test_m09.py

test-m10: ## Run M10 criticality, CSN, and MR subsampling tests on CPU float64
	JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 $(PYTHON) -m pytest -v tests/test_m10_assessments.py modules/M10-statistical-physics-criticality/tests/test_m10.py

test-m11: ## Run M11 inverse problems, NPE, ridge, and SBC tests on CPU float64
	JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 $(PYTHON) -m pytest -v tests/test_m11_assessments.py modules/M11-inverse-problems-identifiability/tests/test_m11.py

test-m12: ## Run M12 Neural Dynamics Engine capstone, figures_sha256, and OB 3.0 tier tests on CPU float64
	JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 $(PYTHON) -m pytest -v tests/test_m12_assessments.py modules/M12-capstone-neural-dynamics-engine/tests/test_m12.py

test-m13: ## Run M13 Dependency Atlas capstone, blind audit, and track cert tests on CPU float64
	JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 $(PYTHON) -m pytest -v tests/test_m13_assessments.py modules/M13-capstone-dependency-atlas/tests/test_m13.py

test-research: ## Run unwaived full_research cross-track synthesis and fellowship workbook tests on CPU float64
	JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 $(PYTHON) -m pytest -v tests/test_full_research_track.py tests/test_full_research_workbook.py

test-all: test-dag test-core test-cert test-m00 test-m01 test-m02 test-m03 test-m04 test-m05 test-m06 test-m07 test-m08 test-m09 test-m10 test-m11 test-m12 test-m13 test-research ## Run every repository, module, and cross-track test suite

cert-dry-run: ## Issue and offline-verify a synthetic Foundations Micro-Credential PDF + JSON-LD
	$(PYTHON) scripts/verify_certificate.py --dry-run-issue --dag "$(DAG_JSON)"

cert-dry-run-all: ## Issue and offline-verify synthetic OB 3.0 bundles for all 4 certificate tiers
	@for tier in foundations_micro applied_practitioner_sciml applied_practitioner_diagnostics research_fellow; do \
		$(PYTHON) scripts/verify_certificate.py --dry-run-issue --dag "$(DAG_JSON)" --tier "$$tier" || exit 1; \
	done

lint: ## Run ruff linting and strict marimo workbook checks across src, scripts, tests, modules, and workbooks
	$(PYTHON) -m ruff check src scripts tests modules workbooks
	$(PYTHON) -m marimo check --strict modules/*/workbooks/*.py workbooks/*.py