#!/usr/bin/env python3
"""Register the compiled DAG as a Kubeflow pipeline version. Starts no run.

Why this exists separately from submitting a run:

    `train.yml` submits with `create_run_from_pipeline_package`, which sends
    the spec INLINE. That keeps a run self-contained and reproducible - its
    record holds the exact spec it executed - but it registers nothing, so the
    KFP UI's Pipelines list stays empty and a human wanting to start a run has
    nothing to click.

    This fills that gap without touching how CI runs. Editing the DAG updates
    the registered pipeline; it does not spend a training run, because identical
    data trained by a rearranged DAG gives the same model.

A version is named `<commit>-<image digest>`, because the pairing is the thing
that matters and either half can change independently:

    the DAG comes from pipelines/fraud_detection.py at some commit
    the image comes from whatever digest was pinned when it was compiled

So a DAG edit and an image rebuild each produce a new version, and the UI shows
which combination you are about to run rather than hiding it.
"""

from __future__ import annotations

import argparse
import os
import re
import sys
from pathlib import Path

PIPELINE_NAME = "fraud-detection-training"

# KFP version names: lowercase alphanumerics and dashes.
SAFE = re.compile(r"[^a-z0-9-]")


def short(value: str, length: int = 12) -> str:
    """Trim a sha or digest to its leading hex, dropping any `sha256:`."""
    return value.split(":")[-1][:length]


def version_name(git_sha: str, image: str) -> str:
    """`<commit>-<digest>`, so a version names the pair it will run."""
    digest = short(image.split("@")[-1]) if "@" in image else "unpinned"
    name = f"{short(git_sha)}-{digest}".lower()
    return SAFE.sub("-", name)


def describe(git_sha: str, image: str) -> str:
    return f"DAG {short(git_sha, 40)} | image {image}"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", required=True, help="Compiled pipeline YAML.")
    parser.add_argument("--endpoint", default=os.getenv("KFP_ENDPOINT"))
    parser.add_argument("--pipeline-name", default=PIPELINE_NAME)
    parser.add_argument("--git-sha", default=os.getenv("GITHUB_SHA", "unknown"))
    parser.add_argument(
        "--image",
        help="The digest-pinned image the spec was compiled with. "
        "Default: read from the spec.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Resolve the names and print, without contacting Kubeflow.",
    )
    args = parser.parse_args()

    spec = Path(args.spec)
    if not spec.exists():
        sys.exit(f"{spec} does not exist - compile the pipeline first")

    text = spec.read_text()
    if "@sha256:" not in text:
        sys.exit(
            f"{spec} does not reference a digest-pinned image. A registered "
            "version that runs a floating tag cannot be reproduced - compile "
            "with PIPELINE_IMAGE set to a digest."
        )

    # Refused at REGISTRATION, not at run time. git_sha is a literal in the
    # spec now, so an `unknown` one cannot be corrected by whoever creates the
    # run - the version is simply unusable, and registering it would put a
    # one-click trap in the Kubeflow UI.
    baked = re.search(r"--git-sha\n\s*-\s*(\S+)", text)
    if not baked or baked.group(1) in ("unknown", "\"unknown\""):
        sys.exit(
            f"{spec} was compiled without GIT_SHA. Registering it would offer "
            "a version that cannot produce a traceable model.\n"
            "Recompile with GIT_SHA set - see docs/running-the-pipeline.md."
        )

    image = args.image
    if not image:
        found = re.search(r"\S+@sha256:[0-9a-f]{64}", text)
        if not found:
            sys.exit(f"could not find a digest-pinned image reference in {spec}")
        image = found.group(0)

    name = version_name(args.git_sha, image)
    description = describe(args.git_sha, image)

    print(f"pipeline   {args.pipeline_name}")
    print(f"version    {name}")
    print(f"image      {image}")

    if args.dry_run:
        print("\n--dry-run: nothing uploaded")
        return 0

    if not args.endpoint:
        parser.error("--endpoint or KFP_ENDPOINT is required")

    from kfp.client import Client

    client = Client(host=args.endpoint)

    pipeline_id = client.get_pipeline_id(args.pipeline_name)
    if pipeline_id is None:
        created = client.upload_pipeline(
            pipeline_package_path=str(spec),
            pipeline_name=args.pipeline_name,
            description=(
                "Fraud detection training. Versions are registered by CI; "
                "each names the DAG commit and the image digest it runs."
            ),
        )
        print(f"\ncreated pipeline {created.pipeline_id}")
        print(f"first version is {name}")
        return 0

    # Re-running a workflow must not fail. The same commit and the same image
    # describe the same version, so an existing one is success, not a clash.
    for existing in client.list_pipeline_versions(
        pipeline_id=pipeline_id, page_size=100, sort_by="created_at desc"
    ).pipeline_versions or []:
        if existing.display_name == name:
            print(f"\nversion {name} already registered - nothing to do")
            return 0

    version = client.upload_pipeline_version(
        pipeline_package_path=str(spec),
        pipeline_version_name=name,
        pipeline_id=pipeline_id,
        description=description,
    )
    print(f"\nregistered version {version.pipeline_version_id}")
    print("No run was started. Create one from the Kubeflow UI, or dispatch train.yml.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
