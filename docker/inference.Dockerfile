# Slim inference-only image.
#
# Differs from api.Dockerfile deliberately: it carries only what the scoring
# path needs, and it is the image deployed behind a SageMaker endpoint (which
# invokes the container with `serve` and health-checks /ping).
#
# Keeping this separate from the full API image means the thing exposed to
# production traffic does not ship the training, tuning or retraining code
# paths at all -- smaller attack surface, faster cold start.

FROM python:3.12-slim-bookworm AS builder

ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1

RUN apt-get update \
 && apt-get install -y --no-install-recommends build-essential gcc \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /build
COPY requirements.txt docker/constraints.txt ./
ARG CONSTRAINTS=constraints.txt
RUN python -m venv /opt/venv \
 && /opt/venv/bin/pip install --upgrade pip setuptools wheel \
 && /opt/venv/bin/pip install -r requirements.txt -c "$CONSTRAINTS"

FROM python:3.12-slim-bookworm AS runtime

LABEL org.opencontainers.image.title="assay-inference" \
      org.opencontainers.image.description="Assay real-time inference endpoint"

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PATH="/opt/venv/bin:$PATH" \
    ASSAY_ENV=production \
    ASSAY_LOG_FORMAT=json \
    ASSAY_SERVER__DOCS_ENABLED=false \
    ASSAY_TUNING__ENABLED=false

RUN apt-get update \
 && apt-get install -y --no-install-recommends curl \
 && rm -rf /var/lib/apt/lists/* \
 && groupadd --gid 10001 assay \
 && useradd --uid 10001 --gid assay --create-home --shell /usr/sbin/nologin assay

COPY --from=builder /opt/venv /opt/venv

WORKDIR /app
COPY --chown=assay:assay assay/ ./assay/
COPY --chown=assay:assay configs/ ./configs/
COPY --chown=assay:assay pyproject.toml README.md ./

RUN mkdir -p /app/artifacts /app/data /opt/ml/model \
 && chown -R assay:assay /app/artifacts /app/data /opt/ml

USER assay
EXPOSE 8080

HEALTHCHECK --interval=20s --timeout=5s --start-period=30s --retries=3 \
  CMD curl -fsS http://localhost:8080/health/ready || exit 1

# Port 8080 and the `serve` convention match what SageMaker expects from a
# bring-your-own inference container.
CMD ["uvicorn", "assay.api.main:app", "--host", "0.0.0.0", "--port", "8080", "--workers", "2", "--no-access-log"]
