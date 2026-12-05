# Image: fraud-detection-pipeline
#
# Runs the validate, preprocess, train and evaluate steps. One image for all
# four rather than one per step: they share the schema, the dataframe stack and
# scikit-learn, so four images would be four copies of the same 400 MB of
# dependencies differing only in entrypoint.
#
# The base is pinned by DIGEST, not by tag. python:3.12-slim-bookworm is a
# moving target - it is rebuilt whenever Debian patches - so a tag alone means
# two builds of the same commit can produce different images. Digest-pinned,
# the only way the base changes is a commit that changes this line.
#
# Build context is applications/fraud-detection:
#   docker build -f docker/pipeline.Dockerfile .
FROM python:3.12-slim-bookworm@sha256:935c3c5b12357a7e10caa9c1e6ca5692344d97cf229832ef584be2cec9fc03df AS base

# PYTHONDONTWRITEBYTECODE: readOnlyRootFilesystem at runtime means .pyc files
# cannot be written anyway, and the attempt is a per-import cost.
# PYTHONUNBUFFERED: without it, logs from a Job that is killed are lost in the
# stdio buffer.
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# Dependencies before source. The requirements change rarely and the source
# changes constantly, so this ordering means a code edit reuses the - expensive
# - dependency layer instead of recompiling the stack.
COPY requirements/common.txt requirements/pipeline.txt requirements/
RUN pip install -r requirements/pipeline.txt

# The DVC CLI goes in its own virtualenv, not alongside the application.
#
# dvc[s3] pulls aiobotocore, which pins botocore below what boto3 1.44.2
# needs. In one environment that is unresolvable, and pip does not say so
# clearly - it backtracks to a boto3 old enough to have no wheel and dies
# building it, with an error about configparser. Resolved separately, dvc gets
# botocore 1.43.117 and the application keeps 1.44.2.
#
# Correct as well as convenient: the pipeline steps invoke `dvc` as a
# subprocess and never import it.
COPY requirements/dvc.txt requirements/
RUN python -m venv /opt/dvc \
 && /opt/dvc/bin/pip install --no-cache-dir -r requirements/dvc.txt \
 && ln -s /opt/dvc/bin/dvc /usr/local/bin/dvc

# Only what this image runs. Copying src/ wholesale would mean an edit to the
# monitoring code invalidates this image's layer and rebuilds it for no reason.
#
# common/ is shared by all three images, and a change to it DOES rebuild all
# three. That is correct: common/schema.py is the dataset contract, and an
# image still running the old contract is the bug this is meant to prevent.
COPY src/__init__.py src/
COPY src/common/ src/common/
COPY src/preprocessing/ src/preprocessing/
COPY src/training/ src/training/

# uid 1000, matching runAsUser in the manifests. Numeric rather than a name so
# the securityContext's runAsNonRoot check can be satisfied without resolving
# /etc/passwd.
RUN useradd --uid 1000 --create-home --shell /usr/sbin/nologin app \
 && chown -R app:app /app
USER 1000

# No ENTRYPOINT. Each pipeline step names the module it wants, and an
# entrypoint here would mean every step overrides it:
#   python -m preprocessing.validate --data ...
#   python -m training.train --data ...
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
