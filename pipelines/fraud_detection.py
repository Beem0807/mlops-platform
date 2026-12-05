"""Kubeflow Pipelines definition for the fraud detection training pipeline.

Built from container components, not from @dsl.component. The steps are modules
that already exist in a digest-pinned image, so there is nothing to serialise
into the pipeline spec and no lightweight-component base image to keep in sync
with the application's dependencies. The pipeline is wiring; the images are the
code.

One image for all six steps. They share the schema, the dataframe stack and
scikit-learn, so splitting them would mean six copies of the same ~400 MB of
dependencies differing only in entrypoint.

The dataset is identified by CONTENT HASH, not by a branch or a path.

    dataset_md5 comes from data/raw/creditcard.csv.dvc, which CI reads and
    passes in. A DVC remote is content-addressed, so that hash resolves to one
    object - the exact bytes trained on. A run's own parameters therefore
    record its dataset version, with no indirection through a ref that may
    have moved since.

Compile with:

    PIPELINE_IMAGE=<account>.dkr.ecr.<region>.amazonaws.com/fraud-detection-pipeline@sha256:... \\
    DEFAULT_DATASET_MD5=<outs[0].md5 of the pointer> \\
    GIT_SHA=<commit> \\
      python pipelines/fraud_detection.py

PIPELINE_IMAGE and GIT_SHA are baked in as LITERALS - they are the run's
identity, fixed by whoever compiles. DEFAULT_DATASET_MD5 becomes a parameter
DEFAULT, because the dataset is an input and varying it per run is a real use
case; baking it in is what makes a version registered in Kubeflow runnable
from its UI in one click - see scripts/upload-pipeline.py.

PIPELINE_IMAGE, DEFAULT_DATASET_MD5 and MLFLOW_TRACKING_URI are optional.
GIT_SHA is NOT: compiling
without it is refused outright, because the alternative is a refusal four
steps into a run, after fetch-dataset has already pulled the dataset.
ALLOW_UNKNOWN_LINEAGE=1 opts out for a syntax check.

A spec that does carry `unknown` - via that opt-out - is still refused by
every gate downstream: upload-pipeline.py will not register it, submit-run.py
will not submit it, and train.py refuses before it reads the dataset. So the
opt-out buys a syntax check and cannot leak into a real run.
"""

# NO `from __future__ import annotations` in this file.
#
# KFP resolves type annotations at runtime to decide what is a parameter and
# what is an artifact. With PEP 563 in effect every annotation becomes a
# string, so `Output[Dataset]` arrives as the literal text "Output[Dataset]"
# and compilation fails with:
#
#   TypeError: Artifacts must have both a schema_title and a schema_version,
#   separated by `@`. Got: str
#
# which names neither the import nor the parameter responsible.

import os

from kfp import compiler, dsl
from kfp.dsl import Dataset, Input, Metrics, Model, Output

# Overridden by CI with an immutable digest reference. The placeholder is
# deliberately not a resolvable tag: a pipeline compiled without the variable
# must fail to pull rather than quietly run last week's image.
PIPELINE_IMAGE = os.environ.get(
    "PIPELINE_IMAGE", "fraud-detection-pipeline:PIPELINE_IMAGE-NOT-SET"
)

# The commit this spec was compiled from. A compile-time CONSTANT, like the
# image above and for the same reason: it is the run's IDENTITY, not one of its
# inputs.
#
# It was a pipeline parameter once. That was wrong twice over. For CI it was
# redundant - train.yml compiles and submits in one job from one GITHUB_SHA, so
# the value passed always equalled the default. For the Kubeflow UI it was
# worse than redundant: an editable text box for the one tag whose entire
# purpose is being trustworthy, so anyone could tag a model with any commit.
#
# The split this restores: compile time fixes WHAT RUNS (the image, the
# commit), parameters supply WHAT IT RUNS ON (the dataset, the
# hyperparameters). The image already worked that way; this was the exception.
GIT_SHA = os.environ.get("GIT_SHA") or "unknown"

# The MLflow tracking server. Infrastructure configuration, not an input - so a
# compile-time constant for the same reason as the image and the commit.
#
# It was a pipeline parameter, which made it an editable text box in the
# Kubeflow form. There is no default-deny egress on pipeline pods (see
# kustomize/kubeflow/networkpolicy.yaml, which explains why), so a run created
# from the UI could point training at any reachable URL and quietly register
# the model somewhere nobody would look for it. Varying it per run is not a
# real use case either: a different MLflow means a different cluster, which
# means a different compile.
#
# The host is not arbitrary. It is `releaseName` from gitops/mlflow/mlflow.yaml
# (`mlflow`), the Application's destination namespace (`mlops-system`) and the
# chart's service.port (5000). The release name is load-bearing - the
# `name: mlflow` nearby in that file is the ServiceAccount, not the Service -
# so renaming the release breaks this silently.
TRACKING_URI = (
    os.environ.get("MLFLOW_TRACKING_URI")
    or "http://mlflow.mlops-system.svc.cluster.local:5000"
)

# The dataset IS a parameter - varying it is a real use case - so this is only
# its default, baked in so a version registered in Kubeflow arrives with the
# form filled in and a run is one click. The md5 is a fact about a commit and
# only a checkout knows it, so it is resolved at compile time rather than
# pasted into the UI from a terminal.
#
# `unknown` when unset, which is what a local syntax-check compile produces.
# Nothing accepts it: fetch.py refuses an md5 that is not 32 hex characters and
# train.py refuses to register with an unknown commit, so an unregistered spec
# fails at its first step instead of training something nobody asked for.
DEFAULT_DATASET_MD5 = os.environ.get("DEFAULT_DATASET_MD5") or "unknown"

DATASET_BUCKET = "nabeem-fraud-detection-datasets"
ARTIFACT_BUCKET = "nabeem-fraud-detection-artifacts"

# Every step runs under this ServiceAccount, which carries the pipeline IRSA
# role - S3 read/write on tagged buckets plus SQS. KFP's default
# `pipeline-runner` is annotated with the same role by the ApplicationSet in
# gitops/kubeflow/, so this is the name that already has an AWS identity.
SERVICE_ACCOUNT = "pipeline-runner"


@dsl.container_component
def fetch_dataset(dataset_md5: str, dataset: Output[Dataset]):
    """Resolve a content hash to the dataset bytes, verifying as it goes."""
    return dsl.ContainerSpec(
        image=PIPELINE_IMAGE,
        command=["python", "-m", "preprocessing.fetch"],
        args=[
            "--md5", dataset_md5,
            "--bucket", DATASET_BUCKET,
            "--out", dataset.path,
        ],
    )


@dsl.container_component
def validate_dataset(dataset: Input[Dataset], report: Output[Dataset]):
    """Schema and quality gate. Exits non-zero on anything untrainable."""
    return dsl.ContainerSpec(
        image=PIPELINE_IMAGE,
        command=["python", "-m", "preprocessing.validate"],
        args=["--data", dataset.path, "--report-out", report.path],
    )


@dsl.container_component
def preprocess_dataset(
    dataset: Input[Dataset],
    prepared: Output[Dataset],
    reference_profile: Output[Dataset],
    stats: Output[Dataset],
):
    """Deduplicate, drop Time, and emit the drift reference profile."""
    return dsl.ContainerSpec(
        image=PIPELINE_IMAGE,
        command=["python", "-m", "preprocessing.preprocess"],
        args=[
            "--data", dataset.path,
            "--data-out", prepared.path,
            "--reference-profile-out", reference_profile.path,
            "--stats-out", stats.path,
        ],
    )


@dsl.container_component
def train_model(
    prepared: Input[Dataset],
    dataset_md5: str,
    model: Output[Model],
    metrics: Output[Metrics],
    lineage: Output[Dataset],
    n_estimators: int = 200,
    max_depth: int = 12,
    seed: int = 42,
):
    """Fit, select a threshold on validation, register in MLflow."""
    return dsl.ContainerSpec(
        image=PIPELINE_IMAGE,
        command=["python", "-m", "training.train"],
        args=[
            "--data", prepared.path,
            "--model-out", model.path,
            "--metrics-out", metrics.path,
            "--lineage-out", lineage.path,
            "--n-estimators", n_estimators,
            "--max-depth", max_depth,
            "--seed", seed,
            # Lineage. These become MLflow tags, which is what makes the claim
            # "given a prediction, identify the data and code behind it"
            # answerable by a query rather than by reading logs.
            "--dvc-rev", dataset_md5,
            # A literal, not a template: see GIT_SHA above. Nothing at run time
            # can change it, so the tag records the commit that compiled this
            # spec and nothing else.
            "--git-sha", GIT_SHA,
            "--mlflow-tracking-uri", TRACKING_URI,
        ],
    )


@dsl.container_component
def publish_model(
    lineage: Input[Dataset],
    published: Output[Dataset],
):
    """Copy the registered model to a version-keyed path KServe can serve.

    MLflow 3 stores artifacts under a generated id and records the registry
    source as `models:/m-<uuid>`. KServe's storage-initializer understands
    only s3://, so without this step there is nothing for storageUri to point
    at except an unreviewable UUID path.
    """
    return dsl.ContainerSpec(
        image=PIPELINE_IMAGE,
        command=["python", "-m", "training.publish_model"],
        args=[
            "--lineage", lineage.path,
            "--bucket", ARTIFACT_BUCKET,
            "--mlflow-tracking-uri", TRACKING_URI,
            "--uri-out", published.path,
        ],
    )


@dsl.container_component
def publish_reference(
    prepared: Input[Dataset],
    reference_profile: Input[Dataset],
    lineage: Input[Dataset],
    published: Output[Dataset],
):
    """Copy the training rows to reference/<model>/<version>/ for drift.

    Last step on purpose: it keys off the registered version, which does not
    exist until training has registered the model.
    """
    return dsl.ContainerSpec(
        image=PIPELINE_IMAGE,
        command=["python", "-m", "training.publish_reference"],
        args=[
            "--data", prepared.path,
            "--profile", reference_profile.path,
            "--lineage", lineage.path,
            "--bucket", ARTIFACT_BUCKET,
            "--uri-out", published.path,
        ],
    )


@dsl.pipeline(
    name="fraud-detection-training",
    description=(
        "Fetch a dataset by content hash, validate, preprocess, train, "
        "register, then publish the servable model and the drift reference."
    ),
)
def fraud_detection_pipeline(
    dataset_md5: str = DEFAULT_DATASET_MD5,
    n_estimators: int = 200,
    max_depth: int = 12,
    seed: int = 42,
):
    fetch = fetch_dataset(dataset_md5=dataset_md5)
    fetch.set_caching_options(False)  # a fetch is cheap; a stale dataset is not

    check = validate_dataset(dataset=fetch.outputs["dataset"])

    prep = preprocess_dataset(dataset=fetch.outputs["dataset"])
    # Explicit ordering: preprocessing must not start until validation passed.
    # Without this they are independent - both only consume `fetch` - and KFP
    # would run them in parallel, so a batch that fails validation could still
    # be preprocessed and trained on.
    prep.after(check)

    train = train_model(
        prepared=prep.outputs["prepared"],
        dataset_md5=dataset_md5,
        n_estimators=n_estimators,
        max_depth=max_depth,
        seed=seed,
    )
    # Training is the expensive step and its inputs fully determine its output,
    # so caching is left ON: re-running the same dataset hash with the same
    # hyperparameters reuses the result instead of burning a node.
    train.set_memory_request("2G")
    train.set_memory_limit("6G")
    train.set_cpu_request("1")
    train.set_cpu_limit("2")

    publish_reference(
        prepared=prep.outputs["prepared"],
        reference_profile=prep.outputs["reference_profile"],
        lineage=train.outputs["lineage"],
    ).set_caching_options(False)  # publishing is a side effect, never cached

    # Keyed by the registered version, so promotion is a readable diff rather
    # than a UUID. Runs after training for the same reason publish_reference
    # does: the version does not exist until the model is registered.
    publish_model(
        lineage=train.outputs["lineage"],
    ).set_caching_options(False)


if __name__ == "__main__":
    # The earliest possible gate, and the only one that costs nothing.
    #
    # Everything downstream refuses an `unknown` commit too - upload-pipeline.py
    # will not register the spec, submit-run.py will not submit it, train.py
    # will not train from it. But train.py is the FOURTH pipeline step, so by
    # the time it refuses, fetch-dataset has already pulled the dataset and
    # validate and preprocess have run. Refusing to emit the spec at all means
    # no version, no run, and no pod.
    #
    # ALLOW_UNKNOWN_LINEAGE=1 opts out, for a syntax check or a local dry run
    # where no commit is meaningful. The resulting spec is still refused by
    # every gate downstream, so the opt-out cannot leak into a real run.
    if GIT_SHA == "unknown" and os.environ.get("ALLOW_UNKNOWN_LINEAGE") != "1":
        raise SystemExit(
            "refusing to compile without GIT_SHA.\n"
            "\n"
            "A spec compiled without it can only ever produce a model whose\n"
            "provenance is untraceable, and the refusal would otherwise come\n"
            "four steps into a run - after the dataset has been downloaded.\n"
            "\n"
            "  GIT_SHA=\"$(python3 scripts/submit-run.py --print-git-sha)\" \\\n"
            "  PIPELINE_IMAGE=... python3 pipelines/fraud_detection.py\n"
            "\n"
            "Set ALLOW_UNKNOWN_LINEAGE=1 for a syntax check."
        )

    output = os.environ.get("PIPELINE_OUT", "pipelines/fraud_detection.yaml")
    compiler.Compiler().compile(
        pipeline_func=fraud_detection_pipeline,
        package_path=output,
    )
    print(f"compiled -> {output}")
    print(f"image     {PIPELINE_IMAGE}")
