# AuraDerm Makefile
.PHONY: install lint test smoke download verify synth govern dict quality train train-conversion predict-record baseline external report serve dashboard docker demo stress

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
	uv run auraderm quality customers --rule-set clinic_canonical

train:
	uv run auraderm train --model-name efficientnet_b0 --epochs 12 --seeds 42,2024,7

train-conversion:
	uv run auraderm train-conversion --seed 42

predict-record:
	uv run auraderm predict-record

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

stress:
	uv run python scripts/stress_test.py --rounds $(ROUNDS)
