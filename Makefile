.PHONY: setup lint test smoke train experiment download-data serve dashboard docker-build docker-up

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

docker-up:
	docker compose up --build

serve:
	uv run rag-kt serve

dashboard:
	uv run rag-kt dashboard
