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
# Install CPU-only PyTorch wheels first (saves ~2 GB CUDA bloat in Docker image)
RUN pip install --upgrade pip && \
    pip install --index-url https://download.pytorch.org/whl/cpu torch torchaudio && \
    pip install -r requirements.txt

# Copy ONLY required runtime code, frontend, configs, and entrypoint
COPY src /app/src
COPY backend /app/backend
COPY frontend /app/frontend
COPY configs /app/configs
COPY scripts/run_api.py /app/scripts/run_api.py

# Copy ONLY public PDFs (internal drafts excluded via .dockerignore)
COPY book /app/book

# Copy ONLY clean KB corpus files (no logs, test queue, or staff roster)
COPY knowledge_base/book_chunks.jsonl \
     knowledge_base/book_index_meta.json \
     knowledge_base/book_vectors.npy \
     knowledge_base/sanjeevani_kb.json \
     knowledge_base/sanjeevani_partner_hospitals.json \
     knowledge_base/sanjeevani_chapters.jsonl \
     knowledge_base/sanjeevani_website_pages.jsonl \
     knowledge_base/hospital_ops_demo.json \
     knowledge_base/longitudinal_history.json \
     /app/knowledge_base/

# Copy runtime calibration parameters + live ML checkpoints + Benchmarks tab assets
COPY artifacts_rag/calibrated_escalation_params.json /app/artifacts_rag/calibrated_escalation_params.json
COPY artifacts /app/artifacts
COPY artifacts_stage1 /app/artifacts_stage1
COPY artifacts_colab/eval_summary.json /app/artifacts_colab/eval_summary.json
COPY artifacts_colab/plots /app/artifacts_colab/plots

# Pre-download embedding + reranker models into /app/models/ so container boots fast
# (models/ is excluded from Git because bge-small exceeds GitHub's 100 MB limit)
RUN python -c "from huggingface_hub import snapshot_download; \
    snapshot_download('BAAI/bge-small-en-v1.5', local_dir='/app/models/bge-small-en-v1.5', ignore_patterns=['*.onnx*','*.bin','openvino/*','flax_*','tf_*']); \
    snapshot_download('cross-encoder/ms-marco-MiniLM-L-6-v2', local_dir='/app/models/ms-marco-MiniLM-L-6-v2', ignore_patterns=['*.onnx*','*.bin','openvino/*','flax_*','tf_*'])"

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
  CMD curl -f http://localhost:${PORT:-8000}/health || exit 1

CMD ["python", "scripts/run_api.py"]
