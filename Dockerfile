# Same Python version as the training environment; "slim" keeps the image small.
FROM python:3.11-slim

WORKDIR /app

# Install libraries before copying the code, so Docker can reuse this layer
# when only the code changes.
COPY requirements-inference.txt .
RUN pip install --no-cache-dir -r requirements-inference.txt

COPY api ./api
COPY src ./src
COPY model_bundle ./model_bundle

# Run as a normal user to limit the damage if the service is compromised.
RUN useradd --no-create-home appuser
USER appuser

EXPOSE 8000

# The slim image has no curl, so Python calls the health endpoint.
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"

# 0.0.0.0 makes the server reachable from outside the container.
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]