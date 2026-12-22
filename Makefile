install:
	pip install -e ".[dev]"
data:
	python -m src.data.ingestion
train: data
	python -m src.models.delay.train
test:
	pytest -q
api:
	uvicorn src.api.main:app --host 0.0.0.0 --port 8000
