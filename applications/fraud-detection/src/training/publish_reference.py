"""Publish the training data as the drift reference for one model version.

The drift job needs the rows the model was actually fitted on. Those exist as a
KFP output artifact already, but a KFP artifact path contains the run id, so a
long-lived exporter cannot name it - and should not have to, because what it
wants is not "some run's output" but "the reference for the version currently
served".

So the preprocessed data is copied to a path keyed by model name and version:

    s3://<bucket>/reference/<model>/<version>/training-data.parquet
    s3://<bucket>/reference/<model>/<version>/reference-profile.json

Versioned, never overwritten. Promoting a model changes which path the exporter
reads, which is a manifest change and therefore a commit - the same mechanism
as the InferenceService's modelUri. An exporter comparing live traffic
against the wrong model's training data reports drift that does not exist, and
that failure is silent, so the binding is made explicit rather than implied by
a "latest" pointer.

Parquet rather than CSV: typed, a third the size, and read directly by
pandas.read_parquet in monitoring/drift.py.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import boto3
import pandas as pd


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, help="Preprocessed training CSV.")
    parser.add_argument("--profile", required=True, help="reference-profile.json.")
    parser.add_argument("--bucket", default="nabeem-fraud-detection-artifacts")
    parser.add_argument("--model-name", default="fraud-detection")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--model-version",
        help="Registered model version this reference belongs to.",
    )
    source.add_argument(
        "--lineage",
        help=(
            "train.py's lineage JSON; the version is read from "
            "registered_model_version. Preferred in a pipeline - it takes the "
            "version from the run that produced the model rather than asking "
            "the registry, which would race a concurrent run."
        ),
    )
    parser.add_argument(
        "--uri-out",
        help="Write the published s3:// directory here, for the next step to consume.",
    )
    args = parser.parse_args()

    frame = pd.read_csv(args.data)
    if frame.empty:
        print("ERROR: refusing to publish an empty reference", file=sys.stderr)
        return 1

    version = args.model_version
    if args.lineage:
        record = json.loads(Path(args.lineage).read_text())
        version = record.get("registered_model_version")
        if not version:
            print(
                f"ERROR: {args.lineage} has no registered_model_version. The "
                "training step ran with --no-mlflow, so nothing was registered "
                "and there is no version to key a reference by.",
                file=sys.stderr,
            )
            return 1

    base = f"reference/{args.model_name}/{version}"
    client = boto3.client("s3")

    # Refuse to overwrite. A reference is immutable for a version; silently
    # replacing it would change what every past drift number meant.
    existing = client.list_objects_v2(
        Bucket=args.bucket, Prefix=f"{base}/", MaxKeys=1
    )
    if existing.get("KeyCount"):
        print(
            f"ERROR: s3://{args.bucket}/{base}/ already exists.\n"
            "A reference is immutable for a model version. If this version is "
            "being retrained, register a new version rather than replacing the "
            "data an existing one was evaluated against.",
            file=sys.stderr,
        )
        return 1

    local = Path("/tmp/training-data.parquet")
    frame.to_parquet(local, index=False)

    data_key = f"{base}/training-data.parquet"
    profile_key = f"{base}/reference-profile.json"

    client.upload_file(str(local), args.bucket, data_key)
    client.upload_file(args.profile, args.bucket, profile_key)

    uri = f"s3://{args.bucket}/{base}"
    print(f"published {len(frame)} reference rows")
    print(f"  {uri}/training-data.parquet")
    print(f"  {uri}/reference-profile.json")

    if args.uri_out:
        out = Path(args.uri_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        # The directory, not a file: the exporter's referenceData points at
        # the parquet, and a dashboard or a human may want the profile.
        out.write_text(json.dumps({"reference_uri": uri,
                                   "training_data": f"{uri}/training-data.parquet",
                                   "profile": f"{uri}/reference-profile.json"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
