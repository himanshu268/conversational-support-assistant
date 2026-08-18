#!/usr/bin/env bash
# Run the assistant against a real Chroma vector database instead of the embedded
# FAISS index. Just a shorthand for the two-file compose invocation.
set -euo pipefail
cd "$(dirname "$0")"
exec docker compose -f docker-compose.yml -f docker-compose.chroma.yml "${@:-up --build}"
