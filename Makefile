.PHONY: install lint typecheck test run web web-build demo

install:
	uv sync
	cd web && npm install

lint:
	uv run ruff check src tests
	uv run ruff format --check src tests
	shellcheck gpu/*.sh

typecheck:
	uv run mypy
	cd web && npm run typecheck

test:
	uv run pytest

run:
	uv run arl serve

web:
	cd web && npm run dev

web-build:
	cd web && npm run build

demo:
	uv run arl demo
