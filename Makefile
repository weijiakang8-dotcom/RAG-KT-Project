.PHONY: setup lint test smoke train experiment download-data docker-build docker-run

setup:
	uv sync --extra dev

lint:
	uv run ruff check .

test:
	uv run pytest -m "not smoke"

smoke:
	uv run pytest -m smoke

train:
	uv run rag-kt train --model_name dkt

experiment:
	uv run rag-kt train --model_name dkt --seeds 42 2024 7

download-data:
	uv run python scripts/download_data.py

docker-build:
	docker compose build

docker-run:
	docker compose run --rm rag-kt
