FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PORT=8000 \
    HOST=0.0.0.0

RUN apt-get update && apt-get install -y --no-install-recommends \
    libsndfile1 \
    ffmpeg \
    curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt pyproject.toml /app/
RUN pip install --upgrade pip && pip install -r requirements.txt

COPY src /app/src
COPY backend /app/backend
COPY frontend /app/frontend
COPY knowledge_base /app/knowledge_base
COPY book /app/book
COPY artifacts /app/artifacts
COPY artifacts_rag /app/artifacts_rag
COPY artifacts_stage1 /app/artifacts_stage1
COPY artifacts_colab /app/artifacts_colab
COPY configs /app/configs
COPY scripts /app/scripts

# Pre-download embedding + reranker models into /app/models/ so container boots fast
# (models/ is gitignored because bge-small model.safetensors exceeds GitHub's 100 MB limit)
RUN python -c "from huggingface_hub import snapshot_download; \
    snapshot_download('BAAI/bge-small-en-v1.5', local_dir='/app/models/bge-small-en-v1.5', ignore_patterns=['*.onnx*','*.bin','openvino/*','flax_*','tf_*']); \
    snapshot_download('cross-encoder/ms-marco-MiniLM-L-6-v2', local_dir='/app/models/ms-marco-MiniLM-L-6-v2', ignore_patterns=['*.onnx*','*.bin','openvino/*','flax_*','tf_*'])"

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
  CMD curl -f http://localhost:${PORT:-8000}/health || exit 1

CMD ["python", "scripts/run_api.py"]
