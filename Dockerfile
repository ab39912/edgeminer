# CPU image for the EdgeMiner API.
#   docker build -t edgeminer .
#   docker run -p 8000:8000 -v $PWD/artifacts:/app/artifacts edgeminer
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    TORCH_HOME=/app/.cache/torch

WORKDIR /app

# libgl/glib are needed by opencv (pulled in by ultralytics)
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

RUN pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt .
RUN pip install -r requirements.txt

# Bake the DINOv2 weights into the image so containers start without network access.
RUN python -c "import torch; torch.hub.load('facebookresearch/dinov2', 'dinov2_vits14')"

COPY src ./src
COPY configs ./configs

RUN useradd --create-home app && chown -R app /app
USER app

ENV EDGEMINER_CHECKPOINT=/app/artifacts/checkpoints/best.pt \
    EDGEMINER_INDEX=/app/artifacts/index
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"
CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
