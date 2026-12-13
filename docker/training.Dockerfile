# Assay training image.
#
# Runs the training / evaluation / retraining pipelines. This is also the image
# referenced by ASSAY_AWS__SAGEMAKER_TRAINING_IMAGE when training on SageMaker:
# SageMaker invokes the container with the argument `train`, which the
# entrypoint below maps onto the training pipeline.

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

LABEL org.opencontainers.image.title="assay-training" \
      org.opencontainers.image.description="Assay training and retraining pipelines"

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PATH="/opt/venv/bin:$PATH" \
    ASSAY_LOG_FORMAT=json

RUN groupadd --gid 10001 assay \
 && useradd --uid 10001 --gid assay --create-home --shell /usr/sbin/nologin assay

COPY --from=builder /opt/venv /opt/venv

WORKDIR /app
COPY --chown=assay:assay assay/ ./assay/
COPY --chown=assay:assay pipelines/ ./pipelines/
COPY --chown=assay:assay scripts/ ./scripts/
COPY --chown=assay:assay configs/ ./configs/
COPY --chown=assay:assay docker/entrypoint-training.sh /usr/local/bin/entrypoint-training.sh
COPY --chown=assay:assay pyproject.toml README.md ./

RUN chmod +x /usr/local/bin/entrypoint-training.sh \
 && mkdir -p /app/artifacts /app/data /opt/ml \
 && chown -R assay:assay /app/artifacts /app/data /opt/ml

USER assay

ENTRYPOINT ["/usr/local/bin/entrypoint-training.sh"]
CMD ["train"]
