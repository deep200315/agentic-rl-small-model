.PHONY: install lint typecheck test coverage secret-scan check run web web-build demo

install:
	uv sync --locked
	cd web && npm ci

lint:
	uv run ruff check src tests
	uv run ruff format --check src tests
	shellcheck gpu/*.sh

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

# Everything a change must pass, from a fresh clone: install, format and lint, types, tests
# with the coverage floor on core/, and the secret scan.
check: install lint typecheck coverage secret-scan

run:
	uv run arl serve

web:
	cd web && npm run dev

web-build:
	cd web && npm run build

demo:
	uv run arl demo
