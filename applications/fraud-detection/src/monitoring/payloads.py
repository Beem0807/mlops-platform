"""Reconstruct a feature frame from KServe's payload logs.

KServe v0.21's inference logger writes batched Parquet directly to S3 - there
is no receiver service in this design, because the logger already does the job.
What it writes is NOT a table of features, though, so this module exists to
turn it into one.

The schema is fixed by pkg/logger/marshaller_record.go upstream:

    url, bytes, contentType, reqType, id, sourceUri, inferenceService,
    namespace, component, endpoint, metadata, annotations, certName,
    tlsSkipVerify

Two columns matter here:

    bytes    the inference payload, BASE64-encoded (marshaller_record.go does
             base64.StdEncoding.EncodeToString on the raw body). The features
             are in here, not in any column of their own.
    reqType  a CloudEvent type ending in ".request" or ".response". Requests
             carry the inputs; responses carry the predictions. `id` is shared
             between the two halves of one inference.

Object keys look like

    <prefix>/<namespace>/<inferenceService>/<component>/payloads/<id>-<request|response>.parquet

The `payloads` segment is not ours and not a convention: it is the
`storage.path` from the cluster-wide logger config, which KServe appends after
the component and which has to be non-empty for the blob store to be
constructed at all. See spec.predictor.logger.storage in
gitops/fraud-detection/inference-service.yaml. The listing
below is recursive, so the depth does not matter to this module - but a reader
comparing a real key against this docstring should know where it comes from.

The layout is worth knowing for one reason: there is no date partitioning. Keys are
built from the request id, so selecting "the last six hours" means listing the
prefix and filtering on each object's LastModified. That is why the bucket
lifecycle expires this prefix - an unbounded prefix makes the listing, not the
storage, the cost.
"""

from __future__ import annotations

import base64
import binascii
import json
from collections import Counter
import logging
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

LOG = logging.getLogger("monitoring.payloads")

# Columns this module relies on. Checked explicitly so an upstream schema
# change produces one clear error instead of a KeyError deep in a loop.
REQUIRED_COLUMNS = {"bytes", "reqType", "id"}

REQUEST_SUFFIX = ".request"


class PayloadError(Exception):
    """The logs could not be turned into a feature frame."""


# Why a record was unusable. The first four mean "this was never an inference
# request" and are overwhelmingly the load balancer's health check, which the
# agent proxies and therefore logs like any other traffic. The last means a
# request that LOOKED like inference and was not usable, which is the only one
# worth waking anyone for.
NOT_INFERENCE = ("no_body", "not_json", "not_an_object", "no_instances")
MALFORMED = "unusable_instances"


def _decode_one(
    encoded: str, features: list[str], reasons: Counter | None = None
) -> list[list[float]]:
    """Base64 -> JSON -> list of instance rows, in `features` order.

    `features` is required rather than optional because a named payload has to
    be mapped by name. Returning values in whatever order the JSON happened to
    use, and letting the caller label them positionally, mis-assigns every
    column without raising - see the dict branch below.

    Returns [] rather than raising for a single unusable record. One malformed
    payload out of thousands must not take down a drift run; the count of
    skipped records is reported by the caller instead.

    `reasons` is an optional Counter that records WHY each record was
    unusable. It exists because the bare count was useless: in a six-hour
    window this saw 609 request records, skipped 568 of them, and warned about
    it every cycle. All 568 were health checks - one every ~38 seconds, which
    is the ALB's 30s default - so the warning fired on entirely healthy
    operation, and a genuinely malformed payload would have been invisible
    among them.
    """

    def _skip(reason: str) -> list[list[float]]:
        if reasons is not None:
            reasons[reason] += 1
        return []

    try:
        raw = base64.b64decode(encoded, validate=True)
    except (binascii.Error, ValueError):
        # Includes the empty and `None`-stringified bodies a GET produces,
        # whose length is not a multiple of four.
        return _skip("no_body")

    try:
        body = json.loads(raw)
    except (json.JSONDecodeError, UnicodeDecodeError):
        # A body that decoded but is not JSON - an empty health-check body
        # lands here rather than above when it is logged as a zero-length
        # string rather than as null.
        return _skip("not_json")

    if not isinstance(body, dict):
        return _skip("not_an_object")

    # KServe v1 protocol, which is what the sklearn runtime serves.
    instances = body.get("instances")
    if isinstance(instances, list) and instances:
        # NESTED list of row dicts: [[{...}, {...}]]
        #
        # This is the shape the sklearn runtime actually requires, so it is the
        # shape the logger records. kserve's get_predict_input calls
        # pd.DataFrame(instance) on each element of `instances`; a flat
        # [{...}] makes that a dict of scalars and pandas refuses with "If
        # using all scalar values, you must pass an index". One level of
        # nesting is pandas' records orientation and works.
        #
        # Checked before the flat-list branch below, because an element here
        # IS a list - it would otherwise be mistaken for a row of floats and
        # fail the width check with a width of 1 or 2 instead of 29.
        if all(
            isinstance(group, list) and group and all(isinstance(r, dict) for r in group)
            for group in instances
        ):
            rows: list[list[float]] = []
            for group in instances:
                for row in group:
                    if not set(features).issubset(row):
                        return _skip(MALFORMED)
                    rows.append([row[name] for name in features])
            return rows

        if all(isinstance(row, list) for row in instances):
            return instances
        # A list of dicts is the shape the served model actually requires: its
        # ColumnTransformer selects columns BY NAME, so KServe must hand it a
        # DataFrame, which `get_predict_input` only builds for dict instances.
        #
        # Map each row by name into `features` order. The previous version
        # sorted the keys instead - for V1..V28 plus Amount that is
        # alphabetical, so `Amount, V1, V10, V11, ...`, and the caller then
        # labelled those values `V1, V2, V3, ...`. Every column got the wrong
        # name, the width check passed because 29 is 29 either way, and drift
        # compared V1 against Amount with nothing raising.
        #
        # Extra keys are ignored, matching the model's remainder="drop". A row
        # MISSING a feature is unusable and skipped, because the alternative -
        # substituting a zero or a NaN - would move the distribution being
        # measured for drift.
        if all(isinstance(row, dict) for row in instances):
            rows: list[list[float]] = []
            for row in instances:
                if not set(features).issubset(row):
                    return _skip(MALFORMED)
                rows.append([row[name] for name in features])
            return rows
        # `instances` was present but no branch recognised its shape.
        return _skip(MALFORMED)

    # v2 / Open Inference Protocol, in case the runtime is switched later.
    inputs = body.get("inputs")
    if isinstance(inputs, list) and len(inputs) == 1:
        data = inputs[0].get("data")
        shape = inputs[0].get("shape")
        if isinstance(data, list) and isinstance(shape, list) and len(shape) == 2:
            width = int(shape[1])
            if width > 0 and len(data) % width == 0:
                return [data[i : i + width] for i in range(0, len(data), width)]
        return _skip(MALFORMED)
    return _skip("no_instances")


def load_logs(paths: list[str | Path], features: list[str]) -> pd.DataFrame:
    """Read KServe payload-log Parquet files into a feature frame.

    Only requests are used. Responses hold predictions, which are not what
    input drift is computed on - and including them would double-count every
    inference.
    """
    if not paths:
        raise PayloadError("no payload-log files to read")

    frames = []
    for path in paths:
        try:
            frames.append(pd.read_parquet(path))
        except Exception as exc:
            LOG.warning("skipping unreadable log file %s: %s", path, exc)

    if not frames:
        raise PayloadError("none of the payload-log files could be read")

    logs = pd.concat(frames, ignore_index=True)

    missing = REQUIRED_COLUMNS - set(logs.columns)
    if missing:
        raise PayloadError(
            f"payload logs are missing columns {sorted(missing)}; KServe's "
            "logRecord schema may have changed (pkg/logger/marshaller_record.go)"
        )

    requests = logs[logs["reqType"].astype(str).str.endswith(REQUEST_SUFFIX)]
    if requests.empty:
        raise PayloadError(
            f"no records with reqType ending in {REQUEST_SUFFIX!r} - the logger "
            "may be set to mode: response"
        )

    rows: list[list[float]] = []
    reasons: Counter = Counter()
    for encoded in requests["bytes"].astype(str):
        decoded = _decode_one(encoded, features, reasons)
        if not decoded:
            continue
        rows.extend(decoded)

    # ── Reporting, split by whether anyone should care ──────────────────────
    #
    # Everything the agent proxies is logged, including the load balancer's
    # health check - a GET with no body, arriving every 30 seconds. In a
    # six-hour window that was 568 of 609 request records, so the old single
    # warning fired on completely healthy operation and said "undecodable",
    # which is true and useless. A real malformed payload was one line among
    # hundreds of health checks.
    #
    # Now the two are counted apart: non-inference traffic is expected and
    # logged at INFO, a malformed inference payload is not and keeps the
    # WARNING. The breakdown is included because which bucket health checks
    # fall into depends on whether KServe logs an absent body as an empty
    # string or as null, and that is worth seeing rather than assuming.
    ignored = sum(reasons[name] for name in NOT_INFERENCE)
    malformed = reasons[MALFORMED]
    detail = ", ".join(f"{name}={count}" for name, count in sorted(reasons.items()) if count)

    if ignored:
        LOG.info(
            "ignored %d non-inference request record(s) of %d - health checks "
            "traverse the logging agent like any other request (%s)",
            ignored, len(requests), detail,
        )
    if malformed:
        LOG.warning(
            "skipped %d MALFORMED inference payload(s) of %d - these looked "
            "like inference and were not usable (%s)",
            malformed, len(requests), detail,
        )

    if not rows:
        raise PayloadError(
            f"decoded 0 usable instances from {len(requests)} request record(s)"
        )

    widths = {len(row) for row in rows}
    if widths != {len(features)}:
        # Almost always a model/schema mismatch: the served model takes a
        # different number of features than this code expects. Reporting the
        # widths found is what makes that diagnosable.
        raise PayloadError(
            f"expected {len(features)} values per instance, found widths "
            f"{sorted(widths)}. The served model's input shape does not match "
            "common.schema.FEATURES."
        )

    frame = pd.DataFrame(rows, columns=features)

    # Positional input means a non-numeric value here is a silent corruption
    # rather than an error, so coerce and report.
    before = len(frame)
    frame = frame.apply(pd.to_numeric, errors="coerce").dropna()
    if len(frame) < before:
        LOG.warning("dropped %d row(s) with non-numeric values", before - len(frame))

    LOG.info(
        "decoded %d instance(s) from %d request record(s)", len(frame), len(requests)
    )
    return frame


def recent_log_uris(
    uri: str,
    window_hours: int,
    limit: int = 5000,
    fs=None,
) -> list[str]:
    """Return s3:// URIs of payload-log objects modified within the window.

    Filtered on LastModified rather than on the key, because KServe keys these
    objects by request id and embeds no timestamp - so there is no date
    partition to narrow the listing with. That makes this a full listing of the
    prefix every time, which is exactly why the bucket lifecycle expires
    observations/ at 30 days: the dominant cost here is the listing, not the
    storage.

    Uses s3fs rather than boto3 on purpose. s3fs is already present for reading
    Parquet, and its detail listings pass ListObjectsV2's Contents straight
    through, LastModified included. Adding boto3 to this image would reintroduce
    the botocore conflict described in requirements/dvc.txt, for an API call
    s3fs already makes.

    `fs` is injectable so the window logic can be tested without S3.
    """
    if not uri.startswith("s3://"):
        raise PayloadError(f"expected an s3:// URI, got {uri!r}")

    if fs is None:
        import s3fs

        fs = s3fs.S3FileSystem()

    path = uri[len("s3://"):].rstrip("/")
    cutoff = datetime.now(timezone.utc) - timedelta(hours=window_hours)

    try:
        entries = fs.find(path, detail=True, withdirs=False)
    except FileNotFoundError:
        return []

    selected: list[tuple[datetime, str]] = []
    undated = 0
    for name, info in entries.items():
        if not name.endswith(".parquet"):
            continue
        modified = info.get("LastModified")
        if not isinstance(modified, datetime):
            # Should not happen with s3fs, but a listing entry with no
            # timestamp must not be silently treated as current - that would
            # feed stale traffic into a drift comparison.
            undated += 1
            continue
        if modified.tzinfo is None:
            modified = modified.replace(tzinfo=timezone.utc)
        if modified >= cutoff:
            selected.append((modified, f"s3://{name}"))

    if undated:
        LOG.warning("skipped %d listing entry/entries with no LastModified", undated)

    # Newest first, so truncating at the limit keeps the most recent traffic
    # rather than an arbitrary slice of it.
    selected.sort(key=lambda pair: pair[0], reverse=True)

    if len(selected) > limit:
        LOG.warning(
            "%d objects in the window, using the %d most recent - shorten "
            "--window-hours if this happens routinely",
            len(selected),
            limit,
        )
        selected = selected[:limit]

    return [uri for _, uri in selected]
