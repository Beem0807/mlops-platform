"""Decoding KServe's inference payload logs.

KServe v0.21 writes batched parquet directly to S3, so there is no receiver
service in this design. What it writes is NOT a feature table: each row is a
CloudEvent record with the inference body base64-encoded in a `bytes` column,
per pkg/logger/marshaller_record.go upstream. These tests use that exact
schema, because a decoder tested against a convenient shape proves nothing.
"""

from __future__ import annotations

import base64
import json

import pandas as pd
import pytest

from common.schema import FEATURES
from monitoring.payloads import PayloadError, load_logs, recent_log_uris

from datetime import datetime, timedelta, timezone


def instances(n, width=len(FEATURES), seed=0):
    import numpy as np

    rng = np.random.default_rng(seed)
    return [[float(v) for v in rng.normal(0, 1, width)] for _ in range(n)]


class TestDecodeV1:
    def test_decodes_instances(self, kserve_log_parquet):
        rows = instances(50)
        path = kserve_log_parquet([{"instances": rows[i : i + 5]} for i in range(0, 50, 5)])
        frame = load_logs([path], list(FEATURES))
        assert frame.shape == (50, len(FEATURES))
        assert list(frame.columns) == list(FEATURES)

    def test_all_columns_numeric(self, kserve_log_parquet):
        path = kserve_log_parquet([{"instances": instances(10)}])
        frame = load_logs([path], list(FEATURES))
        assert all(pd.api.types.is_numeric_dtype(frame[c]) for c in frame.columns)

    def test_dict_instances_with_consistent_keys(self, kserve_log_parquet):
        rows = [dict(zip(FEATURES, row)) for row in instances(5)]
        path = kserve_log_parquet([{"instances": rows}])
        assert len(load_logs([path], list(FEATURES))) == 5

    def test_dict_instances_with_inconsistent_keys_are_skipped(self, kserve_log_parquet):
        # A row missing a feature cannot be mapped. Substituting a zero or a
        # NaN would move the distribution being measured for drift.
        rows = [dict(zip(FEATURES, r)) for r in instances(3)]
        del rows[1][FEATURES[0]]
        path = kserve_log_parquet([{"instances": rows}])
        with pytest.raises(PayloadError):
            load_logs([path], list(FEATURES))

    def test_dict_instances_land_under_the_right_names(self, kserve_log_parquet):
        """The assertion the count-only tests were missing.

        Named rows used to be flattened by `sorted(keys)` and then labelled
        positionally by the caller. For V1..V28 plus Amount that is
        alphabetical - Amount, V1, V10, V11, ... - so every column got the
        wrong name while the width check still passed, and drift compared V1
        against Amount with nothing raising.
        """
        marker = 987.5
        rows = [dict(zip(FEATURES, row)) for row in instances(3)]
        for row in rows:
            row["Amount"] = marker
        path = kserve_log_parquet([{"instances": rows}])
        frame = load_logs([path], list(FEATURES))
        assert frame["Amount"].tolist() == [marker] * 3
        assert (frame["V1"] != marker).all()

    def test_json_key_order_does_not_change_the_mapping(self, kserve_log_parquet):
        """JSON objects have no guaranteed order, so the mapping must not care."""
        rows = [dict(zip(FEATURES, row)) for row in instances(3)]
        for row in rows:
            row["Amount"] = 111.5
        reversed_rows = [dict(reversed(list(row.items()))) for row in rows]
        a = load_logs([kserve_log_parquet([{"instances": rows}])], list(FEATURES))
        b = load_logs([kserve_log_parquet([{"instances": reversed_rows}])], list(FEATURES))
        assert a.equals(b)

    def test_nested_dict_instances_decode(self, kserve_log_parquet):
        """[[{...}, {...}]] - the shape the sklearn runtime actually requires.

        kserve's get_predict_input calls pd.DataFrame(instance) per element of
        `instances`. A flat [{...}] makes that a dict of scalars and pandas
        refuses - "If using all scalar values, you must pass an index" - so the
        wire format is nested, and the payload logger records what was sent.

        Decoded BEFORE the positional branch: an element here is a list, and
        would otherwise be read as a row of floats and fail the width check
        with a width of 1 rather than 29.
        """
        marker = 555.25
        rows = [dict(zip(FEATURES, row)) for row in instances(3)]
        for row in rows:
            row["Amount"] = marker
        path = kserve_log_parquet([{"instances": [rows]}])
        frame = load_logs([path], list(FEATURES))
        assert len(frame) == 3
        assert frame["Amount"].tolist() == [marker] * 3
        assert (frame["V1"] != marker).all()

    def test_nested_instances_may_hold_several_groups(self, kserve_log_parquet):
        """A batched client may send more than one group per request."""
        rows = [dict(zip(FEATURES, row)) for row in instances(4)]
        path = kserve_log_parquet([{"instances": [rows[:2], rows[2:]]}])
        assert len(load_logs([path], list(FEATURES))) == 4

    def test_extra_keys_are_ignored(self, kserve_log_parquet):
        """Matches the model's remainder="drop": unknown fields are dropped."""
        rows = [dict(zip(FEATURES, row)) for row in instances(2)]
        for row in rows:
            row["request_id"] = "abc"
            row["Time"] = 140000.0
        path = kserve_log_parquet([{"instances": rows}])
        frame = load_logs([path], list(FEATURES))
        assert list(frame.columns) == list(FEATURES)
        assert len(frame) == 2


class TestDecodeV2:
    def test_open_inference_protocol(self, kserve_log_parquet):
        rows = instances(10)
        flat = [v for row in rows for v in row]
        path = kserve_log_parquet(
            [{"inputs": [{"name": "input-0", "shape": [10, len(FEATURES)],
                          "datatype": "FP32", "data": flat}]}]
        )
        frame = load_logs([path], list(FEATURES))
        assert frame.shape == (10, len(FEATURES))

    def test_v2_with_inconsistent_shape_is_rejected(self, kserve_log_parquet):
        path = kserve_log_parquet(
            [{"inputs": [{"shape": [3, len(FEATURES)], "data": [1.0, 2.0]}]}]
        )
        with pytest.raises(PayloadError):
            load_logs([path], list(FEATURES))


class TestRejects:
    def test_response_only_logs(self, kserve_log_parquet):
        # Responses hold predictions, not inputs. Reporting this rather than
        # returning an empty frame is what tells an operator the logger is set
        # to mode: response.
        path = kserve_log_parquet(
            [{"predictions": [0, 1]}],
            reqtype="org.kubeflow.serving.inference.response",
        )
        with pytest.raises(PayloadError, match="mode: response"):
            load_logs([path], list(FEATURES))

    def test_feature_width_mismatch(self, kserve_log_parquet):
        # The served model takes a different number of features than this code
        # expects. Reporting the widths found is what makes it diagnosable.
        path = kserve_log_parquet([{"instances": [[1.0, 2.0, 3.0]]}])
        with pytest.raises(PayloadError, match="expected 29 values"):
            load_logs([path], list(FEATURES))

    def test_no_files(self):
        with pytest.raises(PayloadError, match="no payload-log files"):
            load_logs([], list(FEATURES))

    def test_unreadable_file_is_skipped_then_reported(self, tmp_path):
        bad = tmp_path / "not-parquet.parquet"
        bad.write_text("this is not parquet")
        with pytest.raises(PayloadError, match="none of the payload-log files"):
            load_logs([bad], list(FEATURES))

    def test_missing_schema_columns(self, tmp_path):
        # Guards against an upstream logRecord change: one clear error rather
        # than a KeyError deep in a loop.
        path = tmp_path / "wrong.parquet"
        pd.DataFrame({"foo": [1], "bar": [2]}).to_parquet(path, index=False)
        with pytest.raises(PayloadError, match="missing columns"):
            load_logs([path], list(FEATURES))


class TestResilience:
    def test_corrupt_base64_is_skipped_not_fatal(self, kserve_log_parquet):
        # One malformed payload out of thousands must not take down a drift
        # run.
        path = kserve_log_parquet([{"instances": instances(5)}])
        frame = pd.read_parquet(path)
        frame.loc[len(frame)] = frame.iloc[0].to_dict()
        frame.loc[len(frame) - 1, "bytes"] = "!!!not-base64!!!"
        frame.to_parquet(path, index=False)
        assert len(load_logs([path], list(FEATURES))) == 5

    def test_valid_base64_that_is_not_json_is_skipped(self, kserve_log_parquet):
        path = kserve_log_parquet([{"instances": instances(5)}])
        frame = pd.read_parquet(path)
        frame.loc[len(frame)] = frame.iloc[0].to_dict()
        frame.loc[len(frame) - 1, "bytes"] = base64.standard_b64encode(b"\xff\xfe").decode()
        frame.to_parquet(path, index=False)
        assert len(load_logs([path], list(FEATURES))) == 5

    def test_mixed_request_and_response_rows(self, kserve_log_parquet, tmp_path):
        # mode: all writes both. Only requests carry inputs; including
        # responses would double-count every inference.
        req = kserve_log_parquet([{"instances": instances(4)}], name="req.parquet")
        frame = pd.read_parquet(req)
        resp = frame.iloc[0].to_dict()
        resp["reqType"] = "org.kubeflow.serving.inference.response"
        resp["bytes"] = base64.standard_b64encode(json.dumps({"predictions": [0]}).encode()).decode()
        frame.loc[len(frame)] = resp
        frame.to_parquet(req, index=False)
        assert len(load_logs([req], list(FEATURES))) == 4


class TestWindowSelection:
    """recent_log_uris filters on LastModified, because the keys hold no date."""

    class FakeFS:
        def __init__(self, entries):
            self.entries = entries

        def find(self, path, detail=True, withdirs=False):
            return self.entries

    BASE = "nabeem-fraud-detection-artifacts/observations/mlops/fraud-detection/predictor"

    def _entries(self, now):
        return {
            f"{self.BASE}/r1-request.parquet": {"LastModified": now - timedelta(minutes=5)},
            f"{self.BASE}/r2-request.parquet": {"LastModified": now - timedelta(hours=2)},
            f"{self.BASE}/r3-request.parquet": {"LastModified": now - timedelta(hours=30)},
            f"{self.BASE}/notes.txt": {"LastModified": now},
            f"{self.BASE}/r4-request.parquet": {},
        }

    def test_only_objects_inside_the_window(self):
        now = datetime.now(timezone.utc)
        got = recent_log_uris(f"s3://{self.BASE}", 6, fs=self.FakeFS(self._entries(now)))
        assert len(got) == 2
        assert all(u.endswith(".parquet") for u in got)

    def test_widening_the_window_includes_older_objects(self):
        now = datetime.now(timezone.utc)
        got = recent_log_uris(f"s3://{self.BASE}", 48, fs=self.FakeFS(self._entries(now)))
        assert len(got) == 3

    def test_non_parquet_is_ignored(self):
        now = datetime.now(timezone.utc)
        got = recent_log_uris(f"s3://{self.BASE}", 6, fs=self.FakeFS(self._entries(now)))
        assert not any("notes.txt" in u for u in got)

    def test_entry_without_last_modified_is_skipped(self):
        # Treating it as current would feed stale traffic into a comparison.
        now = datetime.now(timezone.utc)
        got = recent_log_uris(f"s3://{self.BASE}", 6, fs=self.FakeFS(self._entries(now)))
        assert not any("r4-request" in u for u in got)

    def test_newest_first_so_the_limit_keeps_recent_traffic(self):
        now = datetime.now(timezone.utc)
        many = {
            f"{self.BASE}/x{i}-request.parquet": {"LastModified": now - timedelta(minutes=i)}
            for i in range(20)
        }
        got = recent_log_uris(f"s3://{self.BASE}", 6, limit=3, fs=self.FakeFS(many))
        assert [u.split("/")[-1] for u in got] == [
            "x0-request.parquet",
            "x1-request.parquet",
            "x2-request.parquet",
        ]

    def test_non_s3_uri_rejected(self):
        with pytest.raises(PayloadError, match="s3://"):
            recent_log_uris("/local/path", 6, fs=self.FakeFS({}))

    def test_missing_prefix_returns_empty(self):
        class Missing:
            def find(self, *args, **kwargs):
                raise FileNotFoundError

        assert recent_log_uris(f"s3://{self.BASE}", 6, fs=Missing()) == []

    def test_returns_full_s3_uris(self):
        now = datetime.now(timezone.utc)
        got = recent_log_uris(f"s3://{self.BASE}", 6, fs=self.FakeFS(self._entries(now)))
        assert all(u.startswith("s3://") for u in got)


class TestWhyARecordWasSkipped:
    """Health checks are not malformed payloads, and the log has to say so.

    Everything the agent proxies is logged, including the load balancer's
    health check - a GET with no body every 30 seconds. In one six-hour window
    that was 568 of 609 request records. The old code counted them all as
    "undecodable" and warned once per cycle, so the warning fired on entirely
    healthy operation and a genuinely malformed payload was one line among
    hundreds of health checks.
    """

    def _reasons(self, payload):
        from collections import Counter

        from monitoring.payloads import _decode_one

        counter: Counter = Counter()
        if isinstance(payload, str):
            encoded = payload
        else:
            encoded = base64.standard_b64encode(json.dumps(payload).encode()).decode()
        _decode_one(encoded, list(FEATURES), counter)
        return counter

    def test_an_empty_body_is_not_inference(self):
        """What a GET /v1/models/<name> leaves in the `bytes` column."""
        from monitoring.payloads import NOT_INFERENCE

        reasons = self._reasons("")
        assert set(reasons) <= set(NOT_INFERENCE), reasons

    def test_a_non_base64_body_is_not_inference(self):
        from monitoring.payloads import NOT_INFERENCE

        # `None` stringified by `.astype(str)`, length not a multiple of four.
        reasons = self._reasons("None")
        assert set(reasons) <= set(NOT_INFERENCE), reasons

    def test_json_that_is_not_an_object(self):
        assert self._reasons([1, 2, 3])["not_an_object"] == 1

    def test_an_object_without_instances(self):
        assert self._reasons({"ping": True})["no_instances"] == 1

    def test_instances_missing_features_is_MALFORMED(self):
        """The one that should still wake someone.

        A request shaped like inference whose rows lack the model's features
        is a producer sending the wrong thing - not traffic to ignore.
        """
        from monitoring.payloads import MALFORMED

        reasons = self._reasons({"instances": [{"V1": 1.0, "V2": 2.0}]})
        assert reasons[MALFORMED] == 1

    def test_the_two_categories_do_not_overlap(self):
        from monitoring.payloads import MALFORMED, NOT_INFERENCE

        assert MALFORMED not in NOT_INFERENCE


class TestTheLogSeparatesNoiseFromProblems:
    def test_health_checks_are_info_not_warning(self, kserve_log_parquet, caplog):
        """A corpus that is mostly health checks must not warn.

        This is the whole point: before, every cycle produced a WARNING on
        healthy operation, which is how a warning stops being read.
        """
        payloads = [{"ping": True}] * 20 + [{"instances": instances(5)}]
        path = kserve_log_parquet(payloads)
        with caplog.at_level("INFO"):
            load_logs([path], list(FEATURES))

        warnings = [r for r in caplog.records if r.levelname == "WARNING"]
        assert not warnings, [r.getMessage() for r in warnings]
        assert any("non-inference" in r.getMessage() for r in caplog.records)

    def test_a_malformed_payload_warns_and_is_counted_alone(
        self, kserve_log_parquet, caplog
    ):
        """One bad payload among twenty health checks reports as one, not 21.

        The number in the warning is the number someone acts on, so the health
        checks must not inflate it.
        """
        payloads = (
            [{"ping": True}] * 20
            + [{"instances": [{"V1": 1.0}]}]
            + [{"instances": instances(5)}]
        )
        path = kserve_log_parquet(payloads)
        with caplog.at_level("INFO"):
            load_logs([path], list(FEATURES))

        warnings = [r.getMessage() for r in caplog.records if r.levelname == "WARNING"]
        assert len(warnings) == 1, warnings
        assert "1 MALFORMED" in warnings[0], warnings[0]
        assert "unusable_instances=1" in warnings[0], warnings[0]

    def test_a_clean_corpus_says_nothing(self, kserve_log_parquet, caplog):
        path = kserve_log_parquet([{"instances": instances(5)}])
        with caplog.at_level("INFO"):
            load_logs([path], list(FEATURES))
        assert not [
            r for r in caplog.records
            if "non-inference" in r.getMessage() or "MALFORMED" in r.getMessage()
        ]
