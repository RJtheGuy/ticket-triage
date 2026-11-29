# Backend: FastAPI + the ML pipeline, CPU only.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/cache/huggingface

WORKDIR /app

# PyTorch for CPU first: the default Linux wheel bundles CUDA and weighs several GB.
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch

COPY requirements.txt .
RUN pip install -r requirements.txt \
 && python -m spacy download it_core_news_md

COPY app ./app
COPY eval ./eval
COPY domain ./domain
COPY models.yaml .

# A normal user; /cache (downloaded embedding models) is a volume, so it survives rebuilds.
RUN useradd --create-home --uid 1000 triage \
 && mkdir -p /cache \
 && chown triage /cache
USER triage

EXPOSE 8000
# The first start downloads the embedding model: give it a few minutes.
HEALTHCHECK --interval=30s --timeout=5s --start-period=300s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/api/health', timeout=4)"
CMD ["uvicorn", "app.api:app", "--host", "0.0.0.0", "--port", "8000"]
