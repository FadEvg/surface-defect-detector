.PHONY: install test train serve summary docker-build docker-run clean

install:            ## поставить проект и зависимости для разработки
	pip install -e ".[dev]"

test:               ## прогнать тесты
	pytest

train:              ## обучить baseline (конфиг можно переопределить: make train CONFIG=configs/few_shot.yaml)
	python -m defects.train --config $(or $(CONFIG),configs/baseline.yaml)

serve:              ## поднять сервис локально на http://localhost:8000
	uvicorn defects.api:app --reload --port 8000

summary:            ## свести все прогоны в одну таблицу
	python scripts/summarize_runs.py

docker-build:       ## собрать образ
	docker build -t surface-defect-detector .

docker-run:         ## запустить контейнер, подложив обученные модели с хоста
	docker run --rm -p 8000:8000 -v $(PWD)/reports:/app/reports surface-defect-detector

clean:              ## убрать временные файлы
	rm -rf .pytest_cache **/__pycache__ build *.egg-info
