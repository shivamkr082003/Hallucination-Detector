.PHONY: setup run test eval docker

setup:
	python3 -m venv venv && ./venv/bin/pip install -r requirements-dev.txt
	@test -f .env || cp .env.example .env

run:
	./venv/bin/streamlit run app.py

test:
	./venv/bin/python -m pytest -q

eval:
	./venv/bin/python evaluate.py

docker:
	docker build -t verilens . && docker run --rm -p 8501:8501 --env-file .env verilens
