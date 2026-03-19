FROM python:3.11-slim

# System deps for PostgreSQL and WeasyPrint
RUN apt-get update && apt-get install -y --no-install-recommends \
    libpq-dev gcc \
    libpango-1.0-0 libpangoft2-1.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python dependencies (base only, no ML)
COPY pyproject.toml ./
RUN pip install --no-cache-dir .

# Copy application code (configs are inside src/stroke_engine/configs/)
COPY src/ src/

# Expose port
EXPOSE 8000

# Health check
HEALTHCHECK --interval=30s --timeout=5s --retries=3 \
    CMD python -c "import httpx; r = httpx.get('http://localhost:8000/health'); r.raise_for_status()"

# Run
CMD ["uvicorn", "stroke_engine.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
