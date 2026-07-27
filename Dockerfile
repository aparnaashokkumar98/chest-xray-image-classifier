# --- Base image ---
FROM python:3.11-slim

# Prevents Python from buffering stdout/stderr -- logs show up immediately in `docker logs`
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /srv

# System deps needed by Pillow/torch at runtime
RUN apt-get update && apt-get install -y --no-install-recommends \
      libgl1 \
      libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Install Python deps first (separate layer -> cached unless requirements change)
COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt

# Copy application code and static assets
COPY app/ ./app/
COPY static/ ./static/

# Model weights are NOT baked into the image (they're large and change independently of code).
# Mount them at runtime via docker-compose volume, or COPY them in a separate build stage
# for a fully self-contained image -- see README for both options.
RUN mkdir -p models

# Non-root user -- don't run the service as root in production
RUN useradd --create-home appuser && chown -R appuser:appuser /srv
USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')" || exit 1

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
