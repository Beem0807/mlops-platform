# Image: fraud-detection-monitoring
#
# Drift detection and the Prometheus exporter. The exporter is the default
# because it is the long-running one; drift.py is runnable directly for a
# one-shot comparison or as a pipeline gate.
#
# Build context is applications/fraud-detection:
#   docker build -f docker/monitoring.Dockerfile .
FROM python:3.12-slim-bookworm@sha256:935c3c5b12357a7e10caa9c1e6ca5692344d97cf229832ef584be2cec9fc03df AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

COPY requirements/common.txt requirements/monitoring.txt requirements/
RUN pip install -r requirements/monitoring.txt

COPY src/__init__.py src/
COPY src/common/ src/common/
COPY src/monitoring/ src/monitoring/

RUN useradd --uid 1000 --create-home --shell /usr/sbin/nologin app \
 && chown -R app:app /app
USER 1000

ENV PYTHONPATH=/app/src

# The commit this image was built from, baked in at build time.
#
# Declared after every COPY and RUN so it cannot invalidate an earlier layer's
# cache: two builds of identical source differ only in this value.
#
# This is the image's own account of its provenance, and it is what makes a run
# able to record WHICH CODE EXECUTED rather than which commit a submitter
# claimed. A file in git can be edited or go stale; this travels with the
# artifact and cannot disagree with it.
ARG SOURCE_SHA=unknown
ENV IMAGE_SOURCE_SHA=${SOURCE_SHA}

EXPOSE 9090
ENTRYPOINT ["python", "-m", "monitoring.exporter"]
