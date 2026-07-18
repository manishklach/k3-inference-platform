.PHONY: test lint validate-dev synthetic

test:
	python -m pytest

lint:
	ruff check .

validate-dev:
	python -m k3_inference.cli validate-config configs/dev.yaml

synthetic:
	python scripts/make_synthetic_checkpoint.py artifacts/synthetic-k3
	python -m k3_inference.cli inspect artifacts/synthetic-k3
	python -m k3_inference.cli validate-checkpoint artifacts/synthetic-k3 --profile configs/synthetic-release-gates.yaml
