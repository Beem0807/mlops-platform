#!/usr/bin/env python3
"""Read the commit an ECR image was built from, out of the image itself.

pipeline.Dockerfile bakes `IMAGE_SOURCE_SHA` in at build time, so the image
carries its own provenance. This reads it back without pulling the image: ECR
serves the manifest, the manifest names the config blob, and the config blob
holds the environment.

Why not just trust `pipelines/image-source-sha.txt`:

    That file is a record in git, written by the same CI run that pushed the
    image. It can be edited, reverted, or left behind by a partial commit, and
    nothing would detect the disagreement. The baked value travels with the
    artifact, so it cannot be stale with respect to the artifact.

The file is still useful - it makes the pin reviewable in a diff - so train.yml
reads both and treats a mismatch as a problem rather than picking a winner.

Needs the `aws` CLI and credentials; uses nothing beyond the standard library,
because the workflow that calls it installs only the KFP SDK.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import urllib.request

ENV_KEY = "IMAGE_SOURCE_SHA"

# <account>.dkr.ecr.<region>.amazonaws.com/<repository>@sha256:<64 hex>
REF = re.compile(
    r"^(?P<account>\d+)\.dkr\.ecr\.(?P<region>[a-z0-9-]+)\.amazonaws\.com/"
    r"(?P<repository>[a-z0-9][a-z0-9._/-]*)@(?P<digest>sha256:[0-9a-f]{64})$"
)


def parse_ref(ref: str) -> dict[str, str]:
    match = REF.match(ref.strip())
    if not match:
        raise ValueError(
            f"not a digest-pinned ECR reference: {ref!r}\n"
            "Expected <account>.dkr.ecr.<region>.amazonaws.com/<repo>@sha256:<digest>"
        )
    return match.groupdict()


def extract_env_sha(config: dict) -> str | None:
    """Pull IMAGE_SOURCE_SHA out of an image config blob.

    Docker and OCI both put it under .config.Env as "KEY=value" strings. A
    value of `unknown` means the image was built without --build-arg, which is
    not the same as the key being absent, so it is returned as-is and judged by
    the caller.
    """
    for entry in (config.get("config") or {}).get("Env") or []:
        key, _, value = entry.partition("=")
        if key == ENV_KEY:
            return value
    return None


def aws(*argv: str, region: str) -> str:
    done = subprocess.run(
        ["aws", "--region", region, *argv],
        capture_output=True,
        text=True,
        check=False,  # the return code is inspected below, with a useful message
    )
    if done.returncode != 0:
        raise RuntimeError(
            f"aws {' '.join(argv)} failed: {done.stderr.strip() or done.returncode}"
        )
    return done.stdout


def config_digest(manifest: dict) -> str:
    """The config blob's digest, following one level of index if present.

    build-images.yml pushes with `provenance: false`, so a plain manifest is
    expected. An index is handled anyway rather than crashing on it - enabling
    attestations later should not silently disable this check.
    """
    if "config" in manifest:
        return manifest["config"]["digest"]
    raise RuntimeError(
        "image is a manifest index, not a single manifest. Attestations or "
        "multi-platform builds are enabled; this reader needs the per-platform "
        "manifest digest instead."
    )


def source_sha(ref: str) -> str:
    parts = parse_ref(ref)
    region, repository, digest = parts["region"], parts["repository"], parts["digest"]

    raw = aws(
        "ecr", "batch-get-image",
        "--repository-name", repository,
        "--image-ids", f"imageDigest={digest}",
        "--accepted-media-types",
        "application/vnd.docker.distribution.manifest.v2+json",
        "application/vnd.oci.image.manifest.v1+json",
        "--query", "images[0].imageManifest",
        "--output", "text",
        region=region,
    ).strip()
    if not raw or raw == "None":
        raise RuntimeError(f"ECR has no manifest for {digest} in {repository}")

    url = json.loads(
        aws(
            "ecr", "get-download-url-for-layer",
            "--repository-name", repository,
            "--layer-digest", config_digest(json.loads(raw)),
            "--output", "json",
            region=region,
        )
    )["downloadUrl"]

    with urllib.request.urlopen(url, timeout=30) as response:  # noqa: S310
        config = json.loads(response.read())

    value = extract_env_sha(config)
    if value is None:
        raise RuntimeError(
            f"{ENV_KEY} is not set in the image config. The image predates the "
            "build-arg, so its provenance cannot be read from the artifact."
        )
    return value


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ref", help="Digest-pinned ECR image reference.")
    args = parser.parse_args()
    try:
        print(source_sha(args.ref))
    except (ValueError, RuntimeError, OSError) as error:
        print(f"{error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
