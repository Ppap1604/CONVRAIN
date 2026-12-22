FROM python:3.12-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

COPY requirements.txt pyproject.toml ./
COPY convrain ./convrain
RUN pip install --no-cache-dir -r requirements.txt \
 && pip install --no-cache-dir --no-deps .

COPY config ./config
COPY worker ./worker

CMD ["python", "worker/run_realtime.py", "--watch-dir", "/incoming", "--out", "/output", "--config", "config/thailand_phs.yaml"]
