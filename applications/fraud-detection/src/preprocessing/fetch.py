"""Fetch a dataset version from the DVC remote by content hash.

Deliberately does NOT use the dvc CLI, and does not need a git checkout.

A DVC remote is content-addressed: the object key is derived from the file's
md5, which is exactly the value committed in data/raw/creditcard.csv.dvc. So
given that md5 - which CI reads from the pointer and passes as a pipeline
parameter - the dataset can be fetched with a plain S3 GET:

    s3://<bucket>/<prefix>/files/md5/<first 2 chars>/<remaining 30>

Why this matters rather than shelling out to `dvc pull`:

  * `dvc pull` needs the repository cloned, which means git in the image and a
    credential to clone with. A training step has no business holding a git
    token.
  * The md5 IS the dataset version. Passing it as a parameter makes the
    pipeline run self-describing: the run's own inputs record which bytes were
    trained on, with no indirection through a branch that may have moved.

The hash is verified after download. A content-addressed store that returns
the wrong bytes is not a situation to continue training through.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

import boto3
from botocore.exceptions import ClientError

# DVC's layout. Two characters of the hash become a directory, which keeps any
# single prefix from accumulating every object in the store.
HASH_DIR_PREFIX_LEN = 2

CHUNK = 8 * 1024 * 1024


def remote_key(prefix: str, md5: str) -> str:
    prefix = prefix.strip("/")
    head, tail = md5[:HASH_DIR_PREFIX_LEN], md5[HASH_DIR_PREFIX_LEN:]
    parts = [p for p in (prefix, "files", "md5", head, tail) if p]
    return "/".join(parts)


def md5_of(path: Path) -> str:
    digest = hashlib.md5()  # noqa: S324 - DVC's algorithm, not a security choice
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(CHUNK), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--md5",
        required=True,
        help="Content hash from the .dvc pointer's outs[0].md5.",
    )
    parser.add_argument("--bucket", default="nabeem-fraud-detection-datasets")
    parser.add_argument("--prefix", default="dvc")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    md5 = args.md5.strip().lower()
    if len(md5) != 32 or not all(c in "0123456789abcdef" for c in md5):
        print(f"ERROR: {args.md5!r} is not a 32-character md5", file=sys.stderr)
        return 1

    key = remote_key(args.prefix, md5)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    print(f"fetching s3://{args.bucket}/{key}")
    client = boto3.client("s3")
    try:
        client.download_file(args.bucket, key, str(out))
    except ClientError as exc:
        code = exc.response.get("Error", {}).get("Code")
        if code in {"404", "NoSuchKey"}:
            print(
                f"ERROR: no object at s3://{args.bucket}/{key}\n"
                "The pointer references a version that was never pushed to the "
                "remote. Run scripts/seed-dataset.sh, or `dvc push` from a "
                "checkout that has the data.",
                file=sys.stderr,
            )
            return 1
        raise

    actual = md5_of(out)
    if actual != md5:
        # Content-addressed storage returning different content means the
        # store is corrupt or the key was overwritten. Either way, training on
        # it would attach a hash to a model that does not describe its data.
        print(
            f"ERROR: hash mismatch. expected {md5}, got {actual}",
            file=sys.stderr,
        )
        return 1

    print(f"verified {out} ({out.stat().st_size} bytes, md5 {actual})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
