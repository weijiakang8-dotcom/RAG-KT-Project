# AuraDerm Makefile
.PHONY: install lint test smoke download verify synth govern dict quality train baseline external report serve dashboard docker demo

install:
	uv sync --extra dev

lint:
	uv run ruff check src tests

test:
	uv run pytest -m "not slow"

smoke:
	uv run pytest -m smoke

download:
	uv run auraderm download

verify:
	uv run auraderm verify

synth:
	uv run auraderm synth

govern:
	uv run auraderm govern

dict:
	uv run auraderm dict-all

quality:
	uv run auraderm quality clinic_operations

train:
	uv run auraderm train --model-name efficientnet_b0 --epochs 12 --seeds 42,2024,7

baseline:
	uv run auraderm baseline-metadata

external:
	uv run auraderm external-eval $(RUN_ID)

report:
	uv run auraderm report

serve:
	uv run auraderm serve

dashboard:
	uv run auraderm dashboard

docker:
	docker compose up --build

demo:
	./scripts/run_demo.sh
