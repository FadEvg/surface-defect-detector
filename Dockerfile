FROM python:3.11-slim

WORKDIR /app

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MODEL_CHECKPOINT=/app/reports/baseline/best.pt

# torch ставится отдельным слоём: он тяжёлый и меняется реже остального,
# поэтому пересборка после правки кода не тянет его заново
RUN pip install --upgrade pip && \
    pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install ".[serve]"

COPY configs ./configs
COPY scripts ./scripts

EXPOSE 8000
CMD ["uvicorn", "defects.api:app", "--host", "0.0.0.0", "--port", "8000"]
