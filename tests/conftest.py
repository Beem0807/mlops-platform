"""Shared fixtures.

sys.path is set to `applications/fraud-detection/src`, which is exactly what
the Dockerfiles set as PYTHONPATH. A test therefore imports the module by the
same name the container does - `from ingestion.events import parse`, not a
path-relative import - so a package rename breaks the tests rather than
quietly working in one place and not the other.
"""

from __future__ import annotations

import base64
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "applications" / "fraud-detection" / "src"
sys.path.insert(0, str(SRC))

SAMPLE = ROOT / "applications" / "fraud-detection" / "data" / "samples" / "creditcard-sample.csv"


@pytest.fixture(scope="session")
def repo_root() -> Path:
    return ROOT


@pytest.fixture(scope="session")
def sample_frame():
    """The committed 2.5 MB sample.

    Real data, not synthetic: the point of committing it is that tests and a
    reader see the same rows. It is fraud-enriched to 3.83%, so no test should
    assert anything about the true class balance from it.
    """
    pandas = pytest.importorskip("pandas")
    if not SAMPLE.exists():
        pytest.skip(f"{SAMPLE} is not present")
    return pandas.read_csv(SAMPLE)


@pytest.fixture
def eventbridge_event():
    """Build an S3-upload event in the shape EventBridge delivers to SQS.

    Not an S3 notification and not SNS-wrapped - both nest the object key
    differently, and the worker must reject them.
    """

    def build(**overrides) -> str:
        event = {
            "version": "0",
            "id": "test-event",
            "source": "aws.s3",
            "detail-type": "Object Created",
            "account": "000000000000",
            "region": "ap-south-1",
            "resources": ["arn:aws:s3:::nabeem-fraud-detection-datasets"],
            "detail": {
                "bucket": {"name": "nabeem-fraud-detection-datasets"},
                "object": {
                    "key": "raw/batch-001.csv",
                    "size": 150_828_752,
                    "etag": "e90efcb83d69faf99fcab8b0255024de",
                },
            },
        }
        for key, value in overrides.items():
            if key == "object":
                if value is None:
                    event["detail"]["object"] = None
                else:
                    event["detail"]["object"].update(value)
            elif key == "bucket":
                event["detail"]["bucket"]["name"] = value
            elif key == "detail":
                event["detail"] = value
            else:
                event[key] = value
        return json.dumps(event)

    return build


@pytest.fixture
def kserve_log_parquet(tmp_path):
    """Write a parquet file in KServe's exact logRecord schema.

    The field list is fixed by pkg/logger/marshaller_record.go upstream, and
    the inference body is base64-encoded in `bytes`. Reproduced faithfully
    here, because a decoder tested against a convenient shape proves nothing.
    """
    pandas = pytest.importorskip("pandas")
    pytest.importorskip("pyarrow")

    def build(payloads, reqtype="org.kubeflow.serving.inference.request", name="log.parquet"):
        rows = [
            {
                "url": "http://fraud-detection-predictor.mlops/v1/models/fraud:predict",
                "bytes": base64.standard_b64encode(json.dumps(p).encode()).decode(),
                "contentType": "application/json",
                "reqType": reqtype,
                "id": f"req-{i}",
                "sourceUri": "http://kserve",
                "inferenceService": "fraud-detection",
                "namespace": "mlops",
                "component": "predictor",
                "endpoint": "",
                "metadata": "{}",
                "annotations": "{}",
                "certName": "",
                "tlsSkipVerify": False,
            }
            for i, p in enumerate(payloads)
        ]
        path = tmp_path / name
        pandas.DataFrame(rows).to_parquet(path, index=False)
        return path

    return build


@pytest.fixture
def aws_credentials(monkeypatch):
    """Fake credentials, so a misconfigured test cannot reach real AWS."""
    for key, value in {
        "AWS_ACCESS_KEY_ID": "testing",
        "AWS_SECRET_ACCESS_KEY": "testing",
        "AWS_SECURITY_TOKEN": "testing",
        "AWS_SESSION_TOKEN": "testing",
        "AWS_DEFAULT_REGION": "ap-south-1",
        "AWS_REGION": "ap-south-1",
    }.items():
        monkeypatch.setenv(key, value)
