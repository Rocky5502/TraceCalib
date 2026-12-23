.PHONY: install validate test lint preflight data pilot smoke-rq5 rq5

PUBLIC_TESTS := tests/test_schema.py tests/test_adapters.py tests/test_prefix_features.py \
	tests/test_chat_messages.py tests/test_metrics.py tests/test_rq5.py

install:
	python -m pip install -r requirements.txt

validate:
	python scripts/validate_config.py

test:
	python -m pytest $(PUBLIC_TESTS)

lint:
	python -m ruff check src scripts/validate_config.py scripts/smoke_rq5.py $(PUBLIC_TESTS)

preflight:
	python scripts/preflight.py --write artifacts/private/machine_manifest.json

data:
	python scripts/download_datasets.py --all

pilot:
	python scripts/run_pilot.py --config configs/experiments/pilot.yaml

smoke-rq5:
	python scripts/smoke_rq5.py

rq5:
	python scripts/evaluate_rq5.py --predictions artifacts/frozen/rq5_predictions.parquet --output-dir results/rq5
