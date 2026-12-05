"""The SQS event parser - the trust boundary.

An SQS message is attacker-controllable input if anything can send to the
queue, and the worker acts on what it says by downloading the S3 object it
names. The EventBridge rule already filters on source, detail-type, bucket and
prefix, but the rule and the queue are separate AWS resources: a second
producer, or a hand-sent test message, must not be able to redirect the worker
at an arbitrary object its IAM role happens to be able to read.

So these tests are mostly about rejection, and they carry no boto3 import.
"""

from __future__ import annotations

import json

import pytest

from ingestion.events import (
    EXPECTED_BUCKET,
    MAX_OBJECT_BYTES,
    RejectedEvent,
    UploadEvent,
    parse,
)


class TestAccepts:
    def test_valid_eventbridge_event(self, eventbridge_event):
        event = parse(eventbridge_event())
        assert isinstance(event, UploadEvent)
        assert event.bucket == EXPECTED_BUCKET
        assert event.key == "raw/batch-001.csv"
        assert event.size == 150_828_752

    def test_gzipped_batch(self, eventbridge_event):
        assert parse(eventbridge_event(object={"key": "raw/b.csv.gz"})).key == "raw/b.csv.gz"

    def test_nested_prefix_under_raw(self, eventbridge_event):
        assert parse(eventbridge_event(object={"key": "raw/2026/01/b.csv"})).key.endswith("b.csv")


class TestRejectsMalformed:
    def test_not_json(self):
        with pytest.raises(RejectedEvent, match="not JSON"):
            parse("{not json")

    def test_json_array(self):
        with pytest.raises(RejectedEvent, match="expected an object"):
            parse("[1, 2]")

    def test_detail_missing(self, eventbridge_event):
        with pytest.raises(RejectedEvent, match="detail is missing"):
            parse(eventbridge_event(detail=None))

    def test_object_missing(self, eventbridge_event):
        with pytest.raises(RejectedEvent, match="detail.object is missing"):
            parse(eventbridge_event(object=None))


class TestRejectsWrongShape:
    """Shapes that are valid JSON from AWS, but not this event."""

    def test_s3_notification_not_eventbridge(self):
        # The older S3 -> SQS notification format nests the key under
        # Records[].s3.object.key. Accepting it by accident would mean reading
        # a key from a place the prefix filter never checked.
        body = json.dumps({"Records": [{"s3": {"object": {"key": "raw/x.csv"}}}]})
        with pytest.raises(RejectedEvent, match="source"):
            parse(body)

    def test_sns_wrapped(self):
        body = json.dumps({"Type": "Notification", "Message": "{}"})
        with pytest.raises(RejectedEvent, match="source"):
            parse(body)

    def test_object_deleted(self, eventbridge_event):
        with pytest.raises(RejectedEvent, match="detail-type"):
            parse(eventbridge_event(**{"detail-type": "Object Deleted"}))


class TestRejectsForged:
    """The checks that exist because the rule is not the only producer."""

    def test_wrong_source(self, eventbridge_event):
        with pytest.raises(RejectedEvent, match="source"):
            parse(eventbridge_event(source="aws.lambda"))

    def test_other_bucket(self, eventbridge_event):
        # The worker's role can read other buckets. Pinning the name is what
        # stops a forged event pointing it at one of them.
        with pytest.raises(RejectedEvent, match="bucket"):
            parse(eventbridge_event(bucket="attacker-owned-bucket"))

    def test_outside_raw_prefix(self, eventbridge_event):
        with pytest.raises(RejectedEvent, match="not under"):
            parse(eventbridge_event(object={"key": "models/fraud/1/model.pkl"}))

    @pytest.mark.parametrize(
        "key",
        [
            "raw/../../etc/passwd.csv",
            "raw/../secrets.csv",
            "raw/a/../../b.csv",
        ],
    )
    def test_path_traversal(self, eventbridge_event, key):
        # Traversal means nothing to S3 - a key is a flat string - but the key
        # becomes part of a local filename when the object is downloaded.
        with pytest.raises(RejectedEvent, match="traversal"):
            parse(eventbridge_event(object={"key": key}))

    def test_wrong_suffix(self, eventbridge_event):
        with pytest.raises(RejectedEvent, match="does not end in"):
            parse(eventbridge_event(object={"key": "raw/model.pkl"}))


class TestRejectsBadSize:
    def test_zero(self, eventbridge_event):
        with pytest.raises(RejectedEvent, match="size"):
            parse(eventbridge_event(object={"size": 0}))

    def test_negative(self, eventbridge_event):
        with pytest.raises(RejectedEvent, match="size"):
            parse(eventbridge_event(object={"size": -1}))

    def test_bool_is_not_an_int(self, eventbridge_event):
        # bool is a subclass of int in Python, so `isinstance(True, int)` is
        # True and a naive check would accept size=true.
        with pytest.raises(RejectedEvent, match="size"):
            parse(eventbridge_event(object={"size": True}))

    def test_over_the_ceiling(self, eventbridge_event):
        with pytest.raises(RejectedEvent, match="over the"):
            parse(eventbridge_event(object={"size": MAX_OBJECT_BYTES + 1}))

    def test_at_the_ceiling_is_allowed(self, eventbridge_event):
        assert parse(eventbridge_event(object={"size": MAX_OBJECT_BYTES})).size == MAX_OBJECT_BYTES


class TestIdempotencyKey:
    def test_batch_id_combines_key_and_etag(self, eventbridge_event):
        event = parse(eventbridge_event())
        assert event.batch_id == f"{event.key}@{event.etag}"

    def test_same_key_different_content_is_a_different_batch(self, eventbridge_event):
        # The key alone is not enough: a key can be overwritten, and SQS is
        # at-least-once, so the ledger must distinguish content.
        first = parse(eventbridge_event(object={"etag": "a" * 32}))
        second = parse(eventbridge_event(object={"etag": "b" * 32}))
        assert first.key == second.key
        assert first.batch_id != second.batch_id

    def test_missing_etag(self, eventbridge_event):
        with pytest.raises(RejectedEvent, match="etag"):
            parse(eventbridge_event(object={"etag": ""}))

    def test_event_is_frozen(self, eventbridge_event):
        event = parse(eventbridge_event())
        with pytest.raises(Exception):
            event.key = "raw/other.csv"  # type: ignore[misc]
