"""Fetching a dataset version from the DVC remote by content hash.

No dvc CLI and no git checkout: a DVC remote is content-addressed, so the md5
committed in the .dvc pointer resolves to exactly one object. These tests use
moto, so nothing reaches real S3.
"""

from __future__ import annotations

import hashlib
import sys

import pytest

boto3 = pytest.importorskip("boto3")
moto = pytest.importorskip("moto")

from preprocessing.fetch import HASH_DIR_PREFIX_LEN, main, md5_of, remote_key  # noqa: E402

BUCKET = "nabeem-fraud-detection-datasets"
REGION = "ap-south-1"


class TestKeyLayout:
    def test_splits_the_hash_after_two_characters(self):
        digest = "e90efcb83d69faf99fcab8b0255024de"
        assert remote_key("dvc", digest) == (
            f"dvc/files/md5/{digest[:2]}/{digest[2:]}"
        )

    def test_prefix_is_optional(self):
        digest = "a" * 32
        assert remote_key("", digest) == f"files/md5/aa/{'a' * 30}"

    def test_prefix_slashes_are_normalised(self):
        digest = "b" * 32
        assert remote_key("/dvc/", digest) == remote_key("dvc", digest)

    def test_split_matches_dvc_layout_constant(self):
        assert HASH_DIR_PREFIX_LEN == 2

    def test_matches_the_committed_pointer(self, repo_root):
        import yaml

        pointer = yaml.safe_load(
            (repo_root / "applications/fraud-detection/data/raw/creditcard.csv.dvc").read_text()
        )
        digest = pointer["outs"][0]["md5"]
        assert remote_key("dvc", digest).startswith(f"dvc/files/md5/{digest[:2]}/")


class TestHashing:
    def test_md5_of_a_file(self, tmp_path):
        path = tmp_path / "x.csv"
        payload = b"a,b\n1,2\n"
        path.write_bytes(payload)
        assert md5_of(path) == hashlib.md5(payload).hexdigest()

    def test_chunked_read_matches_whole_file(self, tmp_path):
        # The reader is chunked for a 144 MB file; the result must be identical.
        path = tmp_path / "big.bin"
        payload = b"x" * (9 * 1024 * 1024)
        path.write_bytes(payload)
        assert md5_of(path) == hashlib.md5(payload).hexdigest()


@pytest.fixture
def s3(aws_credentials):
    with moto.mock_aws():
        client = boto3.client("s3", region_name=REGION)
        client.create_bucket(
            Bucket=BUCKET,
            CreateBucketConfiguration={"LocationConstraint": REGION},
        )
        yield client


def run(argv):
    saved = sys.argv
    sys.argv = ["fetch", *argv]
    try:
        return main()
    finally:
        sys.argv = saved


class TestDownload:
    def test_fetches_and_verifies(self, s3, tmp_path):
        payload = b"V1,V2,Class\n1.0,2.0,0\n" * 100
        digest = hashlib.md5(payload).hexdigest()
        s3.put_object(Bucket=BUCKET, Key=remote_key("dvc", digest), Body=payload)

        out = tmp_path / "fetched.csv"
        assert run(["--md5", digest, "--out", str(out)]) == 0
        assert out.read_bytes() == payload

    def test_missing_object_is_reported_clearly(self, s3, tmp_path):
        # The pointer references a version never pushed to the remote.
        assert run(["--md5", "0" * 32, "--out", str(tmp_path / "x.csv")]) == 1

    def test_hash_mismatch_refuses(self, s3, tmp_path):
        # Content-addressed storage returning different content means the store
        # is corrupt or the key was overwritten. Training on it would attach a
        # hash to a model that does not describe its data.
        claimed = hashlib.md5(b"the real content").hexdigest()
        s3.put_object(Bucket=BUCKET, Key=remote_key("dvc", claimed), Body=b"TAMPERED")
        assert run(["--md5", claimed, "--out", str(tmp_path / "x.csv")]) == 1

    @pytest.mark.parametrize("bad", ["not-a-hash", "abc", "g" * 32, "A" * 31])
    def test_malformed_hash_rejected_before_any_call(self, s3, tmp_path, bad):
        assert run(["--md5", bad, "--out", str(tmp_path / "x.csv")]) == 1

    def test_uppercase_hash_is_normalised(self, s3, tmp_path):
        payload = b"data\n"
        digest = hashlib.md5(payload).hexdigest()
        s3.put_object(Bucket=BUCKET, Key=remote_key("dvc", digest), Body=payload)
        out = tmp_path / "x.csv"
        assert run(["--md5", digest.upper(), "--out", str(out)]) == 0

    def test_creates_the_output_directory(self, s3, tmp_path):
        payload = b"data\n"
        digest = hashlib.md5(payload).hexdigest()
        s3.put_object(Bucket=BUCKET, Key=remote_key("dvc", digest), Body=payload)
        out = tmp_path / "nested" / "deeper" / "x.csv"
        assert run(["--md5", digest, "--out", str(out)]) == 0
        assert out.exists()
