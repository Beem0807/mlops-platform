# Image: fraud-detection-ingestion
#
# The SQS worker. Deliberately the smallest of the three - no scikit-learn, no
# mlflow, no evidently. It validates a batch against the schema and commits a
# pointer; it never trains or scores anything.
#
# Build context is applications/fraud-detection:
#   docker build -f docker/ingestion.Dockerfile .
FROM python:3.12-slim-bookworm@sha256:935c3c5b12357a7e10caa9c1e6ca5692344d97cf229832ef584be2cec9fc03df AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# git is a genuine runtime dependency, not a build tool: worker.py shells out
# to `git clone`, `git commit` and `git push`, and dvc shells out to git too.
# --no-install-recommends keeps this to git itself rather than pulling in perl
# documentation and a mail transport agent.
RUN apt-get update \
 && apt-get install --no-install-recommends -y git ca-certificates \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements/common.txt requirements/ingestion.txt requirements/
RUN pip install -r requirements/ingestion.txt

# The DVC CLI in its own virtualenv - worker.py shells out to it and never
# imports it. See requirements/dvc.txt for why this cannot share the
# application environment: dvc[s3] -> aiobotocore pins botocore below what
# boto3 requires, and the resulting pip failure names neither package.
COPY requirements/dvc.txt requirements/
RUN python -m venv /opt/dvc \
 && /opt/dvc/bin/pip install --no-cache-dir -r requirements/dvc.txt \
 && ln -s /opt/dvc/bin/dvc /usr/local/bin/dvc

COPY src/__init__.py src/
COPY src/common/ src/common/
# preprocessing comes along because worker.py imports validate() - the batch is
# held to exactly the same schema check the pipeline applies, by running the
# same code rather than a second copy of the rules.
COPY src/preprocessing/ src/preprocessing/
COPY src/ingestion/ src/ingestion/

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

# This image has exactly one job, so it does get an entrypoint. The ScaledJob
# supplies --drain.
ENTRYPOINT ["python", "-m", "ingestion.worker"]
