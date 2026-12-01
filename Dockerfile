# grounded-rag: API, web UI and the local embedding model in one image.
#   docker compose up --build      then open http://localhost:8000

# --- 1. Build the web UI -----------------------------------------------------------
FROM node:22-slim AS ui
WORKDIR /ui
COPY ui/package.json ui/package-lock.json ./
RUN npm ci
COPY ui/ ./
RUN npm run build

# --- 2. The Python application -------------------------------------------------------
FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# Runs as an unprivileged user. The model is downloaded as that same user at build
# time, so the files land in the home folder the server will look in at run time.
RUN useradd --create-home --uid 10001 app
WORKDIR /app

COPY pyproject.toml README.md LICENSE ./
COPY src/ src/
RUN pip install .

COPY --from=ui /ui/dist /app/ui
ENV UI_DIR=/app/ui \
    FASTEMBED_CACHE_PATH=/home/app/.cache/fastembed

USER app
# Fetch the embedding model and its tokenizer now (about 70 MB), so the container
# starts without downloading anything.
RUN python -c "from grounded_rag.embed import FastEmbedEmbedder as F; F().count('warm up')"
# From here on, use only the files fetched above; never reach out to Hugging Face.
ENV HF_HUB_OFFLINE=1

EXPOSE 8000
HEALTHCHECK --interval=10s --timeout=3s --start-period=30s --retries=5 \
    CMD python -c "import urllib.request as u; u.urlopen('http://127.0.0.1:8000/health/ready', timeout=2)"
CMD ["uvicorn", "grounded_rag.app:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
