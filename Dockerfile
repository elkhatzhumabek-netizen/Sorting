
FROM python:3.10-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV HF_HOME=/tmp/huggingface
ENV TORCH_HOME=/tmp/torch
ENV MODEL_PATH=/app/models/checkpoint_best_ema.pth

RUN apt-get update && apt-get install -y \
    git libgl1 libglib2.0-0 ca-certificates \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .

RUN pip install --no-cache-dir -r requirements.txt

RUN mkdir -p /app/models

RUN python -c "import urllib.request; urllib.request.urlretrieve('https://huggingface.co/Elkhat/waste-sorting/resolve/main/checkpoint_best_ema.pth', '/app/models/checkpoint_best_ema.pth')"

COPY . .

EXPOSE 8000

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
