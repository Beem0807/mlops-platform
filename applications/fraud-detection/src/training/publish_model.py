"""Copy a registered model's artifacts to a version-keyed path KServe can serve.

MLflow 3 stores a logged model's artifacts under a generated identifier:

    <artifact_root>/models/m-9de7fbe03b354988b0a0f00bffd6ec7f/artifacts/

and the registry records `source` as `models:/m-<id>` - an MLflow URI, not an
S3 one. KServe's storage-initializer understands neither: it does an S3 GET and
nothing else.

So something has to translate "registered version 7" into an object prefix.
This does, by copying to:

    s3://<bucket>/models/<model>/<version>/

Why copy rather than point `storageUri` at the generated path:

  * A UUID in a GitOps manifest is unreviewable. `modelUri: .../fraud-detection/7`
    tells a reviewer which version is being promoted; `.../m-9de7fbe03b35.../`
    tells them nothing, and two promotions cannot be compared by eye.
  * It matches how the drift reference is already published
    (`reference/<model>/<version>/`), so promotion is two edits of the same
    shape rather than two different lookups.
  * The serving path then has no runtime dependency on MLflow at all. If the
    tracking server is down, the predictor still starts.

The copy is server-side - S3 to S3 within one bucket - so nothing is
downloaded, and a 50 MB model costs one API call per object.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from urllib.parse import urlparse

import boto3

# KServe's sklearn runtime scans model_dir for these and ERRORS if it finds
# more than one (sklearnserver/model.py). An MLflow sklearn directory contains
# exactly one - model.pkl - alongside MLmodel and the env files, which are not
# model extensions. Verified after the copy rather than assumed.
MODEL_EXTENSIONS = (".joblib", ".pkl", ".pickle")


def resolve_source(lineage: dict, tracking_uri: str | None) -> str:
    """Ask MLflow where it actually put the artifacts.

    Reconstructing the path from the model id would work today and break the
    next time MLflow changes its layout - which it did between 2.x and 3.x.
    """
    model_id = lineage.get("model_id")
    if not model_id:
        sys.exit(
            "lineage has no model_id. The training step ran with --no-mlflow, "
            "so nothing was registered and there is no artifact to publish."
        )

    import mlflow
    from mlflow import MlflowClient

    if tracking_uri:
        mlflow.set_tracking_uri(tracking_uri)

    logged = MlflowClient().get_logged_model(model_id)
    location = logged.artifact_location
    if not location:
        sys.exit(f"MLflow reports no artifact_location for {model_id}")
    return location


def split_s3(uri: str) -> tuple[str, str]:
    parsed = urlparse(uri)
    if parsed.scheme not in ("s3", "s3a"):
        sys.exit(
            f"expected an s3:// artifact location, got {uri!r}. MLflow's "
            "artifactRoot must point at S3 for the served model to be "
            "reachable by KServe."
        )
    return parsed.netloc, parsed.path.lstrip("/")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lineage", required=True, help="train.py's lineage JSON.")
    parser.add_argument("--bucket", default="nabeem-fraud-detection-artifacts")
    parser.add_argument("--model-name", default="fraud-detection")
    parser.add_argument("--mlflow-tracking-uri")
    parser.add_argument(
        "--uri-out",
        help="Write the resulting model URI here, for the promotion step to read.",
    )
    args = parser.parse_args()

    lineage = json.loads(Path(args.lineage).read_text())
    version = lineage.get("registered_model_version")
    if not version:
        sys.exit(
            "lineage has no registered_model_version - nothing was registered, "
            "so there is no version to key a served model by."
        )

    source = resolve_source(lineage, args.mlflow_tracking_uri)
    src_bucket, src_prefix = split_s3(source)
    src_prefix = src_prefix.rstrip("/") + "/"

    dest_prefix = f"models/{args.model_name}/{version}/"
    client = boto3.client("s3")

    # Immutable per version, like the drift reference. Replacing the artifacts
    # of a version that is already serving would change what every past
    # prediction was made by, with no record that it happened.
    existing = client.list_objects_v2(Bucket=args.bucket, Prefix=dest_prefix, MaxKeys=1)
    if existing.get("KeyCount"):
        print(
            f"ERROR: s3://{args.bucket}/{dest_prefix} already exists.\n"
            "A served model version is immutable. Register a new version "
            "rather than replacing the artifacts of an existing one.",
            file=sys.stderr,
        )
        return 1

    # Enumerate and validate BEFORE copying anything. Validating afterwards
    # would leave a rejected publish half-written at dest_prefix, and because a
    # version is immutable the guard above would then refuse every retry - the
    # version would be permanently unpublishable without manual S3 surgery.
    paginator = client.get_paginator("list_objects_v2")
    objects = []
    model_files = []
    for page in paginator.paginate(Bucket=src_bucket, Prefix=src_prefix):
        for obj in page.get("Contents", []):
            relative = obj["Key"][len(src_prefix):]
            if not relative:
                continue
            objects.append((obj["Key"], relative))
            if relative.endswith(MODEL_EXTENSIONS):
                model_files.append(relative)

    if not objects:
        print(f"ERROR: nothing found at {source}", file=sys.stderr)
        return 1

    # Checked here rather than discovered when the predictor refuses to start.
    if len(model_files) != 1:
        print(
            f"ERROR: expected exactly one model file, found {len(model_files)}: "
            f"{model_files}\nKServe's sklearn runtime refuses a model_dir "
            "containing more than one .joblib/.pkl/.pickle file.",
            file=sys.stderr,
        )
        return 1

    for source_key, relative in objects:
        client.copy_object(
            Bucket=args.bucket,
            Key=dest_prefix + relative,
            CopySource={"Bucket": src_bucket, "Key": source_key},
        )
    copied = len(objects)

    storage_uri = f"s3://{args.bucket}/{dest_prefix.rstrip('/')}"
    print(f"copied {copied} object(s) for version {version}")
    print(f"  from {source}")
    print(f"  to   {storage_uri}")
    print(f"  model file: {model_files[0]}")
    print()
    # Both are named generator values at the TOP of their ApplicationSet, so
    # this is a two-line edit. They must move together - see
    # docs/model-promotion.md.
    print("Promote by setting both, in the same commit:")
    print("  gitops/fraud-detection/inference-service.yaml")
    print(f"    modelUri: '{storage_uri}'")
    print("  gitops/fraud-detection/drift-exporter.yaml")
    print(
        f"    referenceData: 's3://{args.bucket}/reference/"
        f"{args.model_name}/{version}/training-data.parquet'"
    )

    if args.uri_out:
        out = Path(args.uri_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(
            json.dumps(
                {
                    "storage_uri": storage_uri,
                    "model_name": args.model_name,
                    "model_version": version,
                    "model_id": lineage.get("model_id"),
                    "source": source,
                },
                indent=2,
            )
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
