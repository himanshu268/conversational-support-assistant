# ShopSphere Support Assistant - common tasks
PY := .venv/bin/python
PIP := .venv/bin/pip

.PHONY: help setup data index api ui cli test eval seed demo clean reset check

help:
	@echo "make setup   - create .venv and install dependencies"
	@echo "make data    - clean the raw dataset into data/cleaned/"
	@echo "make index   - build the FAISS index"
	@echo "make api     - run the FastAPI backend (http://127.0.0.1:8000)"
	@echo "make ui      - run the Streamlit frontend (needs the API running)"
	@echo "make cli     - run the terminal client (no server needed)"
	@echo "make test    - run the test suite (132 tests)"
	@echo "make eval    - run the behavioural evaluation"
	@echo "make seed    - load demo conversations, feedback and a ticket"
	@echo "make check   - data + index + tests + eval, end to end"
	@echo "make reset   - delete the local databases (keeps the index)"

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

check: data index test eval
	@echo "All checks passed."

reset:
	rm -f storage/shopsphere.db storage/shopsphere.db-wal storage/shopsphere.db-shm
	rm -f storage/checkpoints.db storage/checkpoints.db-wal storage/checkpoints.db-shm
	@echo "Databases reset."

clean: reset
	rm -rf storage/index .pytest_cache eval_report.json
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
