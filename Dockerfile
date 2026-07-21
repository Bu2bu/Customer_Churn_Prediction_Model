# Multi-stage build so the runtime image doesn't carry pip cache or build tools.
FROM python:3.11-slim AS builder

WORKDIR /build

# Only what's needed for `pip install .` — copying src ahead of the install
# lets the package be resolved without editable mode.
COPY pyproject.toml README.md ./
COPY src/ ./src/

RUN pip install --no-cache-dir --user ".[api]"


FROM python:3.11-slim AS runtime

WORKDIR /app

# Copy the installed packages from the builder's per-user site-packages.
COPY --from=builder /root/.local /root/.local

ENV PATH=/root/.local/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    # By default the service looks for the model at /models/best_model.joblib.
    # Mount the trained model with: `docker run -v $(pwd)/data/models:/models ...`
    CHURN_MODELS_DIR=/models

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=3s --retries=3 \
    CMD python -c "import urllib.request, sys; sys.exit(0 if urllib.request.urlopen('http://localhost:8000/health').status == 200 else 1)"

CMD ["uvicorn", "churn.serve:app", "--host", "0.0.0.0", "--port", "8000"]
