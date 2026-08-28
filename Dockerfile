# Slim, not alpine: alpine uses musl libc, which forces slow source
# builds for some Python wheels. slim is Debian-based and just works.
FROM python:3.12-slim

# PYTHONDONTWRITEBYTECODE: no .pyc clutter in the image layers.
# PYTHONUNBUFFERED: logs reach docker logs immediately instead of
# sitting in a buffer — otherwise you debug blind.
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Copy requirements BEFORE the source code. Docker caches each layer;
# if only your Python files change, this pip layer is reused and the
# rebuild takes seconds instead of minutes. Copying everything at once
# would invalidate the cache on every edit.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app/ ./app/

# Run as an unprivileged user. A container process running as root
# that escapes the container is root on the host — this is the single
# cheapest hardening step and it costs nothing.
RUN useradd --system --uid 10001 --no-create-home appuser \
    && chown -R appuser:appuser /app
USER appuser

EXPOSE 8000

# Healthcheck using stdlib urllib — no curl in the slim image, and
# installing curl just for this would add an attack surface for no
# reason. Hits liveness (/health), not readiness: a missing Ollama
# model should not make Docker kill and restart this container.
HEALTHCHECK --interval=15s --timeout=5s --start-period=10s --retries=5 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://localhost:8000/health', timeout=4).status==200 else 1)"

# No --reload in the image: that's a development flag which watches the
# filesystem and doubles the process count.
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]