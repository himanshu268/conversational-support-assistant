# ShopSphere Support Assistant - common tasks
PY := .venv/bin/python
PIP := .venv/bin/pip

.PHONY: help setup data index all api ui cli test eval seed demo clean reset check audit \
        docker docker-up docker-run docker-test docker-eval docker-ui docker-chroma docker-down

help:
	@echo "make setup   - create .venv and install dependencies"
	@echo "make data    - clean the raw dataset into data/cleaned/"
	@echo "make index   - build the FAISS index"
	@echo "make all     - backend + chat UI + admin + Streamlit, one command"
	@echo "make api     - run the FastAPI backend (http://127.0.0.1:8000)"
	@echo "make ui      - run the Streamlit frontend (needs the API running)"
	@echo "make cli     - run the terminal client (no server needed)"
	@echo "make test    - run the test suite (371 tests)"
	@echo "make eval    - run the behavioural evaluation"
	@echo "make seed    - load demo conversations, feedback and a ticket"
	@echo "make audit   - check every assignment requirement against the code"
	@echo "make check   - data + index + tests + eval + audit, end to end"
	@echo "make reset   - delete the local databases (keeps the index)"
	@echo ""
	@echo "make docker-up     - build, start and smoke-test in Docker (start here)"
	@echo "make docker        - build the image only"
	@echo "make docker-run    - run it on http://localhost:8000"
	@echo "make docker-test   - run the test suite inside the image"
	@echo "make docker-ui     - also run the Streamlit UI on :8501"
	@echo "make docker-chroma - run app + a real Chroma vector database"

setup:
	python3 -m venv .venv
	$(PIP) install --upgrade pip
	$(PIP) install -r requirements.txt
	$(PY) -c "import nltk; nltk.download('vader_lexicon')"
	@test -f .env || cp .env.example .env
	@echo "Setup done. Add an API key to .env, then: make data index api"

data:
	$(PY) scripts/clean_data.py

index:
	$(PY) scripts/build_index.py --force

all:
	./run.sh all

api:
	.venv/bin/uvicorn app.main:app --reload --host 127.0.0.1 --port 8000

ui:
	.venv/bin/streamlit run ui/streamlit_app.py

cli:
	$(PY) ui/cli.py --customer CUST-10001

test:
	$(PY) -m pytest

eval:
	$(PY) scripts/evaluate.py --json eval_report.json

seed:
	$(PY) scripts/seed_demo.py

audit:
	$(PY) scripts/audit_requirements.py

check: data index test eval audit
	@echo "All checks passed."

reset:
	rm -f storage/shopsphere.db storage/shopsphere.db-wal storage/shopsphere.db-shm
	rm -f storage/checkpoints.db storage/checkpoints.db-wal storage/checkpoints.db-shm
	@echo "Databases reset."

# NB: clean never touches .env or data/ — your API key and the authored corpus are not
# disposable state. Only generated artefacts are removed.
clean: reset
	rm -rf storage/index .pytest_cache eval_report.json
	find . -type d -name __pycache__ -prune -exec rm -rf {} +

# ---------------------------------------------------------------- docker

docker:
	docker build -t shopsphere-assistant .

docker-up:
	./docker-up.sh

docker-run: docker
	docker compose up

docker-test:
	docker compose run --rm app pytest

docker-eval:
	docker compose run --rm app python scripts/evaluate.py

docker-ui:
	docker compose --profile ui up --build

docker-chroma:
	docker compose -f docker-compose.yml -f docker-compose.chroma.yml up --build

docker-down:
	docker compose -f docker-compose.yml -f docker-compose.chroma.yml --profile ui down -v
