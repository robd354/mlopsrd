FROM python:3.10-slim AS builder

WORKDIR /app
COPY requirements-api.txt .
RUN pip install --no-cache-dir --prefix=/install -r requirements-api.txt

FROM python:3.10-slim

WORKDIR /app
COPY --from=builder /install /usr/local
COPY config.yaml .
COPY src/ ./src/

EXPOSE 8000

CMD ["uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8000"]
