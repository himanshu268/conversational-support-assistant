# ─────────────────────────────────────────────────────────────────────────────
# ShopSphere Support Assistant
#
# Two stages. The builder compiles wheels; the runtime image gets only the
# installed packages, so no compiler toolchain ships to production.
#
# The embedding model (~90 MB) is baked in at build time on purpose: a container
# that downloads a model on first request has a slow, network-dependent cold
# start and fails entirely in an air-gapped environment.
#
#   docker build -t shopsphere-assistant .
#   docker run --rm -p 8000:8000 --env-file .env shopsphere-assistant
# ─────────────────────────────────────────────────────────────────────────────

# ── stage 1: build wheels ────────────────────────────────────────────────────
FROM python:3.12-slim AS builder

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# build-essential is needed by a few scientific wheels on slim; it stays in this
# stage and never reaches the runtime image.
RUN apt-get update \
 && apt-get install -y --no-install-recommends build-essential \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /build
COPY requirements.txt .

RUN python -m venv /opt/venv && /opt/venv/bin/pip install --upgrade pip

# CPU-only torch FIRST, from PyTorch's own index.
#
# This is the difference between a ~1.5 GB image and a ~6 GB one. The default PyPI
# torch wheel for linux/amd64 is 900 MB and declares 15 nvidia-cu12 dependencies
# (cuDNN, cuBLAS, NCCL and friends) worth several GB more - all of it for an
# application that only ever runs a 22 MB sentence-transformer on the CPU.
#
# sentence-transformers requires torch>=1.11.0 with no upper bound, so installing the
# CPU build here satisfies that constraint and the next step leaves it alone. Pinned
# to the version everything was developed and tested against; wheels exist for both
# x86_64 and aarch64, so this works on Apple Silicon too.
RUN /opt/venv/bin/pip install \
      --index-url https://download.pytorch.org/whl/cpu \
      "torch==2.13.0+cpu"

RUN /opt/venv/bin/pip install -r requirements.txt \
 # Fail the build rather than ship a CUDA image if the resolver ever swaps torch out.
 && /opt/venv/bin/python -c "import torch; assert '+cpu' in torch.__version__, \
f'expected a CPU build, got {torch.__version__}'; print('torch', torch.__version__)"


# ── stage 2: runtime ─────────────────────────────────────────────────────────
FROM python:3.12-slim AS runtime

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PATH="/opt/venv/bin:$PATH" \
    # Model caches inside the image, owned by the app user.
    HF_HOME=/home/app/.cache/huggingface \
    SENTENCE_TRANSFORMERS_HOME=/home/app/.cache/torch/sentence_transformers \
    NLTK_DATA=/home/app/nltk_data \
    # The index is baked into the image, so it must NOT live under /app/storage:
    # compose mounts a volume there for the databases, which would mask it and
    # force a rebuild on first request - exactly what baking it avoids.
    INDEX_DIR=/app/index \
    # Threads: the container is I/O bound on the LLM, and letting BLAS grab every
    # core makes it slower under concurrency, not faster.
    OMP_NUM_THREADS=2 \
    TOKENIZERS_PARALLELISM=false

# curl is here for the healthcheck below, nothing else.
RUN apt-get update \
 && apt-get install -y --no-install-recommends curl \
 && rm -rf /var/lib/apt/lists/* \
 && useradd --create-home --uid 10001 app

COPY --from=builder /opt/venv /opt/venv

WORKDIR /app
COPY --chown=app:app app ./app
COPY --chown=app:app scripts ./scripts
COPY --chown=app:app ui ./ui
COPY --chown=app:app data ./data
COPY --chown=app:app tests ./tests
COPY --chown=app:app pytest.ini Makefile ./

RUN mkdir -p /app/storage /app/index && chown -R app:app /app/storage /app/index
USER app

# Bake the models and the index so the first request is fast and offline-safe.
# Order matters: NLTK and the embedding model first, then the index that needs it.
RUN python -c "import nltk; nltk.download('vader_lexicon')" \
 && python -c "from sentence_transformers import SentenceTransformer as S; \
S('sentence-transformers/all-MiniLM-L6-v2')" \
 && python scripts/clean_data.py \
 && python scripts/build_index.py --force

EXPOSE 8000

# Reports unhealthy before the app can serve, which is what an orchestrator needs
# to know. /healthz is deliberately cheap: no model call, no database write.
HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
  CMD curl -fsS http://127.0.0.1:8000/healthz || exit 1

# Single worker by default: the LangGraph checkpointer and the per-session locks
# are per-process, so multiple workers would each hold their own. Scale with
# replicas behind a load balancer, or move the checkpointer to Postgres first.
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
