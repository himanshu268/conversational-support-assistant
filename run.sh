#!/usr/bin/env bash
# One-command bootstrap + run.
#   ./run.sh              start the API (sets everything up first)
#   ./run.sh ui           start the Streamlit frontend
#   ./run.sh cli          start the terminal client
#   ./run.sh test         run the test suite (132 tests)
#   ./run.sh eval         run the behavioural evaluation
set -euo pipefail
cd "$(dirname "$0")"

PY=.venv/bin/python

if [ ! -d .venv ]; then
  echo "==> creating virtualenv"
  python3 -m venv .venv
  .venv/bin/pip install --upgrade pip >/dev/null
  echo "==> installing dependencies (this takes a few minutes the first time)"
  .venv/bin/pip install -r requirements.txt
  $PY -c "import nltk; nltk.download('vader_lexicon', quiet=True)"
fi

[ -f .env ] || { cp .env.example .env; echo "==> created .env from .env.example"; }

if [ ! -f data/cleaned/knowledge_base.jsonl ]; then
  echo "==> cleaning dataset"
  $PY scripts/clean_data.py
fi

if [ ! -d storage/index/faiss ]; then
  echo "==> building the retrieval index (downloads the embedding model once)"
  $PY scripts/build_index.py --force
fi

case "${1:-api}" in
  api)  echo "==> API on http://127.0.0.1:8000 (chat UI at /, docs at /docs)"
        exec .venv/bin/uvicorn app.main:app --reload --host 127.0.0.1 --port 8000 ;;
  ui)   exec .venv/bin/streamlit run ui/streamlit_app.py ;;
  cli)  exec $PY ui/cli.py --customer CUST-10001 ;;
  test) exec $PY -m pytest ;;
  eval) exec $PY scripts/evaluate.py --json eval_report.json ;;
  *)    echo "usage: ./run.sh [api|ui|cli|test|eval]"; exit 1 ;;
esac
