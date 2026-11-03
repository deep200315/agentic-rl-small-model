.PHONY: install lint typecheck test coverage secret-scan validate-results eval-gate check run web web-build demo

install:
	uv sync --locked
	cd web && npm ci

lint:
	uv run ruff check src tests gpu/kaggle
	uv run ruff format --check src tests gpu/kaggle
	shellcheck gpu/*.sh gpu/kaggle/*.sh evals/*.sh

typecheck:
	uv run mypy
	cd web && npm run typecheck

# unit, integration and e2e; live tests need --live, gpu tests need CUDA.
test:
	uv run pytest

coverage:
	uv run pytest --cov=app.core --cov-report=term-missing:skip-covered --cov-fail-under=80

secret-scan:
	uv run arl secret-scan

# Every committed experiment log (results/) against runlog's schema and guarantees.
validate-results:
	uv run runlog validate-all results

# The regression gate (EVALS.md): re-score the committed frontier and toy runs and rerun the
# offline evals; fails on any value outside evals/thresholds.yaml. It scores with a clean clone
# of the Kaavali commit pinned there, never ../04-kaavali's working tree. No calls, no GPU.
eval-gate:
	bash evals/gate.sh

# Everything a change must pass, from a fresh clone: install, format and lint, types, tests
# with the coverage floor on core/, the secret scan, the committed experiment logs and the
# eval gate.
check: install lint typecheck coverage secret-scan validate-results eval-gate

run:
	uv run arl serve

web:
	cd web && npm run dev

web-build:
	cd web && npm run build

demo:
	uv run arl demo
