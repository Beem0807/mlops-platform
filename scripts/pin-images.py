#!/usr/bin/env python3
"""Pin image references in the manifests to immutable digests.

CI calls this after pushing, with the digest of each image it just built. It
rewrites every place an image is named, so the repository never carries a
floating tag that could resolve to different bytes tomorrow.

Also used in --print mode to read a pin back out, which is how the training
workflow discovers which pipeline image to compile against: the pipeline must
run the image that was published and pinned, not one that job happens to build.

The references are found by pattern rather than by line number, so adding a
manifest that uses an image does not require editing this script - but a
manifest whose reference this does not match will silently keep a stale pin,
so --check exists to fail CI on exactly that.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Where each image is referenced. One entry per image, listing the files that
# name it. A repository is the stable part; the tag or digest after it is what
# gets rewritten.
TARGETS: dict[str, list[str]] = {
    "ingestion": ["gitops/keda/ingestion-scaledjob.yaml"],
    "monitoring": ["gitops/fraud-detection/drift-exporter.yaml"],
    # The pipeline image is not in a manifest: it is compiled into the KFP
    # spec at submit time. It is recorded here so --print can return it and so
    # the pin is reviewable in git like the others.
    "pipeline": ["pipelines/image.txt"],
}

# Where build-images.yml records WHICH COMMIT's source produced the pinned
# pipeline image. The digest proves what will run; this says what it was built
# from. Without it, `git_sha` in MLflow is a claim about the repository at
# submit time, not a fact about the code that executed - they diverge whenever
# a run is submitted before the pin commit lands.
SOURCE_SHA_FILE = "pipelines/image-source-sha.txt"

# The source paths that go into each image. This is the same fact as the COPY
# lines in each Dockerfile and the paths-filter in build-images.yml. Three
# statements of one fact is two too many, so tests/test_pin_images.py asserts
# this list and the workflow filter agree - drift fails a test rather than
# silently training stale code.
IMAGE_INPUTS: dict[str, list[str]] = {
    "pipeline": [
        "applications/fraud-detection/docker/pipeline.Dockerfile",
        "applications/fraud-detection/requirements/pipeline.txt",
        "applications/fraud-detection/src/training",
        "applications/fraud-detection/src/preprocessing",
        "applications/fraud-detection/requirements/dvc.txt",
        "applications/fraud-detection/src/common",
        "applications/fraud-detection/src/__init__.py",
        "applications/fraud-detection/requirements/common.txt",
    ],
    "ingestion": [
        "applications/fraud-detection/docker/ingestion.Dockerfile",
        "applications/fraud-detection/requirements/ingestion.txt",
        "applications/fraud-detection/src/ingestion",
        "applications/fraud-detection/src/preprocessing",
        "applications/fraud-detection/requirements/dvc.txt",
        "applications/fraud-detection/src/common",
        "applications/fraud-detection/src/__init__.py",
        "applications/fraud-detection/requirements/common.txt",
    ],
    "monitoring": [
        "applications/fraud-detection/docker/monitoring.Dockerfile",
        "applications/fraud-detection/requirements/monitoring.txt",
        "applications/fraud-detection/src/monitoring",
        "applications/fraud-detection/src/common",
        "applications/fraud-detection/src/__init__.py",
        "applications/fraud-detection/requirements/common.txt",
    ],
}

REPO_PREFIX = "fraud-detection-"


# The manifests hoist the editable version to a named value at the top of the
# ApplicationSet, so a human edits one line instead of hunting 130 lines down.
# Only the VERSION is hoistable: the registry host is built from accountId and
# region, which come from the cluster Secret, so the full reference cannot be a
# static value.
#
# Rewriting a named key is also sturdier than matching an inline reference -
# the old pattern had to match a templated registry loosely, and would have
# silently stopped matching if the manifest's indentation or quoting changed.
VERSION_KEYS: dict[str, str] = {
    "ingestion": "ingestionVersion",
    "monitoring": "monitoringVersion",
}


def version_pattern(image: str) -> re.Pattern:
    """Match the hoisted version value for one image.

    Anchored on the key name at the start of a line, so nothing else in the
    file can match it.
    """
    return re.compile(
        rf"^(?P<indent>\s*){re.escape(VERSION_KEYS[image])}:\s*"
        r"'?(?P<ref>@sha256:[0-9a-f]{64}|:[A-Za-z0-9._-]+)'?\s*$",
        re.MULTILINE,
    )


def pin(image: str, new_ref: str) -> list[str]:
    """Rewrite every reference to `image`. Returns the files changed."""
    if "@sha256:" not in new_ref:
        sys.exit(
            f"refusing to pin {image} to {new_ref!r}: not a digest reference. "
            "A tag can be moved to different bytes; a digest cannot."
        )

    # Only the digest is needed. The registry host stays a Go template over
    # the cluster's accountId and region, so it is never rewritten.
    _, _, digest = new_ref.partition(f"/{REPO_PREFIX}{image}@")
    digest = "@" + digest

    # ── image.txt holds repository@digest, NOT the full reference ───────────
    #
    # The registry host is `<account>.dkr.ecr.<region>.amazonaws.com`, so
    # writing a full reference records the AWS account ID and region in Git.
    # Four files in gitops/crossplane/ state that neither is hardcoded in this
    # repository, and they are right about the manifests - which store only the
    # digest and leave the host as a Go template over the cluster Secret. This
    # file was the one exception.
    #
    # The digest is the half that matters: it is what makes a pin a pin. The
    # host is derivable, and every consumer already resolves it at runtime -
    # build-images.yml from amazon-ecr-login, train.yml and pipeline.yml from
    # the role they assume. Dropping it costs a prefix at the point of use and
    # buys a repository that does not say which account it was deployed into.
    #
    # The repository name is kept so the file is self-describing: a reader sees
    # which artifact is pinned, not a bare hash.
    pinned = f"{REPO_PREFIX}{image}{digest}"

    changed = []
    for rel in TARGETS[image]:
        path = ROOT / rel
        if not path.exists():
            if rel.endswith("image.txt"):
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(pinned + "\n")
                changed.append(rel)
                continue
            sys.exit(f"{rel} does not exist")

        if rel.endswith("image.txt"):
            if path.read_text().strip() != pinned:
                path.write_text(pinned + "\n")
                changed.append(rel)
            continue

        text = path.read_text()
        pattern = version_pattern(image)
        if not pattern.search(text):
            sys.exit(
                f"no {VERSION_KEYS[image]} value found in {rel}. The manifest "
                "changed shape and this script would otherwise leave a stale "
                "pin in place."
            )

        # Only the hoisted value is rewritten. The registry host stays a Go
        # template over the cluster's accountId and region, untouched.
        updated = pattern.sub(
            lambda m: f"{m.group('indent')}{VERSION_KEYS[image]}: '{digest}'",
            text,
        )
        if updated != text:
            path.write_text(updated)
            changed.append(rel)
    return changed


def current(image: str) -> str:
    """Read the pin back. Used by the training workflow.

    Returns what is recorded, which for every image is now account-free:

      ingestion, monitoring   `@sha256:...`                  (manifest value)
      pipeline                `fraud-detection-pipeline@sha256:...`

    None of them includes the registry host - it is per-cluster, and recording
    it would put the AWS account ID in Git. Callers that need a pullable
    reference prefix the registry they resolved at runtime; `--check` only
    needs to see whether a digest is present.
    """
    for rel in TARGETS[image]:
        path = ROOT / rel
        if not path.exists():
            continue
        if rel.endswith("image.txt"):
            return path.read_text().strip()
        match = version_pattern(image).search(path.read_text())
        if match:
            return match.group("ref")
    sys.exit(f"no pin recorded for {image}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for image in TARGETS:
        parser.add_argument(f"--{image}", help=f"Digest reference for the {image} image.")
    parser.add_argument(
        "--print",
        dest="print_image",
        choices=sorted(TARGETS),
        help="Print the recorded reference for one image and exit.",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Exit 1 if any reference is not digest-pinned. For PR validation.",
    )
    parser.add_argument(
        "--print-inputs",
        choices=sorted(IMAGE_INPUTS),
        help="Print the source paths that go into one image, one per line.",
    )
    parser.add_argument(
        "--source-sha",
        help=f"Record the commit the pipeline image was built from in {SOURCE_SHA_FILE}.",
    )
    parser.add_argument(
        "--print-source-sha",
        action="store_true",
        help="Print the commit the pinned pipeline image was built from.",
    )
    args = parser.parse_args()

    if args.print_image:
        print(current(args.print_image))
        return 0

    if args.print_inputs:
        for rel in IMAGE_INPUTS[args.print_inputs]:
            print(rel)
        return 0

    if args.print_source_sha:
        path = ROOT / SOURCE_SHA_FILE
        if not path.exists():
            sys.exit(
                f"{SOURCE_SHA_FILE} does not exist - build-images.yml has not "
                "recorded a source commit for the pipeline image yet."
            )
        print(path.read_text().strip())
        return 0

    if args.source_sha:
        path = ROOT / SOURCE_SHA_FILE
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(args.source_sha.strip() + "\n")
        print(f"recorded source commit {args.source_sha.strip()[:12]} in {SOURCE_SHA_FILE}")

    if args.check:
        bad = []
        for image in TARGETS:
            try:
                ref = current(image)
            except SystemExit:
                bad.append((image, "no pin recorded"))
                continue
            if "@sha256:" not in ref:
                bad.append((image, ref))
        for image, ref in bad:
            print(f"NOT PINNED  {REPO_PREFIX}{image}: {ref}", file=sys.stderr)
        if bad:
            print(
                f"\n{len(bad)} image(s) are not pinned to a digest. Run "
                "build-images.yml, or pin them by hand.",
                file=sys.stderr,
            )
            return 1
        print(f"all {len(TARGETS)} images are digest-pinned")
        return 0

    changed: list[str] = []
    for image in TARGETS:
        ref = getattr(args, image)
        if ref:
            changed.extend(pin(image, ref))

    if not changed:
        print("nothing to pin")
    for rel in changed:
        print(f"pinned {rel}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
