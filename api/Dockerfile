FROM python:3.12-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

COPY api/requirements.txt ./api/requirements.txt
RUN pip install --no-cache-dir -r api/requirements.txt

COPY pyproject.toml ./
COPY convrain ./convrain
RUN pip install --no-cache-dir --no-deps .

COPY api ./api
COPY config ./config
COPY examples ./examples

EXPOSE 8000
CMD ["python", "api/main.py", "--host", "0.0.0.0", "--port", "8000"]
