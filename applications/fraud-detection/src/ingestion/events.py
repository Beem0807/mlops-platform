"""Parse the S3-upload events that EventBridge delivers to SQS.

Kept separate from the worker, and free of boto3, because this is where the
subtle failures live and it needs to be testable without AWS.

The message shape is fixed by gitops/crossplane/eventbridge.yaml: the Target
has no input transformer, so the SQS message body is the raw EventBridge
envelope. Not an S3 notification, and not SNS-wrapped - both of which nest the
object key differently, which is exactly the kind of thing that is easier to
assert than to remember.

    {
      "source": "aws.s3",
      "detail-type": "Object Created",
      "detail": {
        "bucket": {"name": "nabeem-fraud-detection-datasets"},
        "object": {"key": "raw/batch-001.csv", "size": 12345, "etag": "..."}
      }
    }

The rule already filters on source, detail-type, bucket and the raw/ prefix, so
anything arriving here should match. It is re-checked anyway: the queue is a
separate resource from the rule, and a second producer pointed at it - or a
hand-sent test message - must not be able to drive the worker into fetching an
arbitrary object.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

# Must agree with the rule's eventPattern. Duplicated deliberately rather than
# read from the YAML: this is a trust boundary, and a worker that derives its
# own allowlist from whatever the event claims is not checking anything.
EXPECTED_SOURCE = "aws.s3"
EXPECTED_DETAIL_TYPE = "Object Created"
EXPECTED_BUCKET = "nabeem-fraud-detection-datasets"
EXPECTED_PREFIX = "raw/"
EXPECTED_SUFFIXES = (".csv", ".csv.gz")

# 1 GiB. The real dataset is 144 MB; anything an order of magnitude larger is a
# mistake or an attempt to exhaust the worker's disk.
MAX_OBJECT_BYTES = 1024 * 1024 * 1024


class RejectedEvent(Exception):
    """The message is not a dataset upload this worker should act on.

    Distinct from a transient failure: a rejected event will never succeed on
    retry, so the worker deletes it instead of letting it consume all three
    receive attempts before reaching the DLQ.
    """


@dataclass(frozen=True)
class UploadEvent:
    bucket: str
    key: str
    size: int
    etag: str

    @property
    def batch_id(self) -> str:
        """Stable identifier for this exact object version.

        Used for idempotency. The key alone is not enough - a key can be
        overwritten - and SQS guarantees at-least-once delivery, so the worker
        must be able to recognise a batch it has already processed.
        """
        return f"{self.key}@{self.etag}"


def parse(body: str) -> UploadEvent:
    """Validate an SQS message body and extract the object reference.

    Raises RejectedEvent for anything that is not a dataset upload. Never
    returns a partially-populated event.
    """
    try:
        event = json.loads(body)
    except json.JSONDecodeError as exc:
        raise RejectedEvent(f"body is not JSON: {exc}") from exc

    if not isinstance(event, dict):
        raise RejectedEvent(f"body is {type(event).__name__}, expected an object")

    source = event.get("source")
    if source != EXPECTED_SOURCE:
        raise RejectedEvent(f"source is {source!r}, expected {EXPECTED_SOURCE!r}")

    detail_type = event.get("detail-type")
    if detail_type != EXPECTED_DETAIL_TYPE:
        raise RejectedEvent(
            f"detail-type is {detail_type!r}, expected {EXPECTED_DETAIL_TYPE!r}"
        )

    detail = event.get("detail")
    if not isinstance(detail, dict):
        raise RejectedEvent("detail is missing or not an object")

    bucket = (detail.get("bucket") or {}).get("name")
    if bucket != EXPECTED_BUCKET:
        # The worker's IAM role can read other buckets. Pinning the name here
        # means a forged event cannot redirect it at one of them.
        raise RejectedEvent(f"bucket is {bucket!r}, expected {EXPECTED_BUCKET!r}")

    obj = detail.get("object")
    if not isinstance(obj, dict):
        raise RejectedEvent("detail.object is missing or not an object")

    key = obj.get("key")
    if not isinstance(key, str) or not key:
        raise RejectedEvent("detail.object.key is missing or empty")

    if not key.startswith(EXPECTED_PREFIX):
        raise RejectedEvent(f"key {key!r} is not under {EXPECTED_PREFIX!r}")

    # Traversal is meaningless to S3 - a key is a flat string - but the key
    # becomes part of a local filename when the object is downloaded, and
    # 'raw/../../etc/x' would escape the working directory there.
    if ".." in key.split("/"):
        raise RejectedEvent(f"key {key!r} contains a path traversal segment")

    if not key.endswith(EXPECTED_SUFFIXES):
        raise RejectedEvent(
            f"key {key!r} does not end in one of {EXPECTED_SUFFIXES}"
        )

    size = obj.get("size")
    if not isinstance(size, int) or isinstance(size, bool) or size <= 0:
        raise RejectedEvent(f"detail.object.size is {size!r}, expected a positive int")

    if size > MAX_OBJECT_BYTES:
        raise RejectedEvent(
            f"object is {size} bytes, over the {MAX_OBJECT_BYTES} limit"
        )

    etag = obj.get("etag")
    if not isinstance(etag, str) or not etag:
        raise RejectedEvent("detail.object.etag is missing or empty")

    return UploadEvent(bucket=bucket, key=key, size=size, etag=etag)
