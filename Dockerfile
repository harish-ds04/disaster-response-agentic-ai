# Simple, minimal Cloud Run / container image for Disaster Assessment & Response Prototype
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8080

WORKDIR /app

# Runtime shared libraries required by OpenCV headless
RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY pyproject.toml ./
COPY src ./src

RUN pip install --no-cache-dir --no-deps .

# Run as non-root user
RUN useradd --create-home --shell /bin/bash appuser \
    && mkdir -p /app/uploads /app/outputs \
    && chown -R appuser:appuser /app

USER appuser

EXPOSE 8080

CMD ["sh", "-c", "uvicorn disaster_response.api:app --host 0.0.0.0 --port ${PORT}"]
