#!/usr/bin/env bash
# One-command bootstrap + run. Creates the venv, installs dependencies, cleans the
# dataset and builds the vector index on first use, then starts what you asked for.
#
#   ./run.sh              API + chat UI + admin + docs on :8000   <- start here
#   ./run.sh all          the above AND the Streamlit UI on :8501
#   ./run.sh ui           Streamlit only (needs the API already running)
#   ./run.sh cli          terminal client, no server needed
#   ./run.sh test         the test suite
#   ./run.sh eval         the behavioural evaluation
#   ./run.sh seed         load demo conversations, feedback and a live ticket
set -euo pipefail
cd "$(dirname "$0")"

PY=.venv/bin/python
STAMP=.venv/.deps-installed

# Fail on the actual problem rather than 200 lines into pip's resolver.
if ! command -v python3 >/dev/null 2>&1; then
  echo "!! python3 not found. Install Python 3.10+ from https://python.org and re-run." >&2
  exit 1
fi
python3 - <<'EOF' || { echo "!! Python 3.10 or newer is required (the pinned dependencies need it)." >&2; exit 1; }
import sys
sys.exit(0 if sys.version_info >= (3, 10) else 1)
EOF

# Keyed on a stamp file, not on .venv existing: a Ctrl-C halfway through the first
# pip install leaves a directory that looks finished, and every later run would skip
# the install and fail on a missing import instead.
if [ ! -f "$STAMP" ]; then
  [ -d .venv ] || { echo "==> creating virtualenv"; python3 -m venv .venv; }
  .venv/bin/pip install --upgrade pip >/dev/null
  echo "==> installing dependencies (a few minutes and ~1.5 GB, first time only)"
  .venv/bin/pip install -r requirements.txt
  $PY -c "import nltk; nltk.download('vader_lexicon', quiet=True)"
  touch "$STAMP"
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
  all)
    # Two processes, one command. The API goes to the background; Streamlit runs in
    # the foreground so Ctrl-C stops both rather than orphaning the API.
    echo "==> starting the API on :8000"
    .venv/bin/uvicorn app.main:app --host 127.0.0.1 --port 8000 &
    API_PID=$!
    trap 'echo; echo "==> stopping"; kill $API_PID 2>/dev/null || true' EXIT INT TERM

    for i in $(seq 1 60); do
      curl -fsS http://127.0.0.1:8000/healthz >/dev/null 2>&1 && break
      if ! kill -0 $API_PID 2>/dev/null; then
        echo "!! the API exited during startup" >&2; exit 1
      fi
      sleep 1
    done

    echo "==> ready"
    echo "    chat UI     http://127.0.0.1:8000"
    echo "    knowledge   http://127.0.0.1:8000/admin"
    echo "    API docs    http://127.0.0.1:8000/docs"
    echo "    streamlit   http://127.0.0.1:8501  (starting…)"
    echo
    exec .venv/bin/streamlit run ui/streamlit_app.py \
         --server.address=127.0.0.1 --server.port=8501 --server.headless=true
    ;;
  seed) exec $PY scripts/seed_demo.py --reset ;;
  api)  echo "==> API on http://127.0.0.1:8000"
        echo "    chat UI at /, knowledge base at /admin, docs at /docs"
        exec .venv/bin/uvicorn app.main:app --reload --host 127.0.0.1 --port 8000 ;;
  ui)   exec .venv/bin/streamlit run ui/streamlit_app.py ;;
  cli)  exec $PY ui/cli.py --customer CUST-10001 ;;
  test) exec $PY -m pytest ;;
  eval) exec $PY scripts/evaluate.py --json eval_report.json ;;
  *)    echo "usage: ./run.sh [api|all|ui|cli|test|eval|seed]"; exit 1 ;;
esac
