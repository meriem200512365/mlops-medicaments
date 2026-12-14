.PHONY: install ingest split train register serve test docker-build docker-run monitor retrain all
PYTHON ?= python

install:
	$(PYTHON) -m pip install -r requirements.txt
ingest:
	$(PYTHON) -m src.ingest
split:
	$(PYTHON) -m src.split
train:
	$(PYTHON) -m src.train
register:
	$(PYTHON) -m src.register
serve:
	$(PYTHON) -m uvicorn app.main:app --reload
test:
	$(PYTHON) -m pytest -q
docker-build:
	docker build -t mlops-medicaments:local .
docker-run:
	docker run --rm -p 8000:8000 mlops-medicaments:local
monitor:
	$(PYTHON) -m src.monitor
retrain:
	$(PYTHON) -m src.train
	$(PYTHON) -m src.register
all: ingest split train register monitor
