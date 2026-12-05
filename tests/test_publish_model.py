"""Translating a registered MLflow version into a prefix KServe can serve.

MLflow 3 stores a logged model under a generated id
(`models/m-<uuid>/artifacts/`) and records the registry `source` as an
`models:/m-<uuid>` URI. KServe's storage-initializer does an S3 GET and nothing
else, so `publish_model` copies to `models/<model>/<version>/`.

These tests use moto, so nothing reaches real S3, and `resolve_source` is
stubbed wherever a test is not about MLflow itself - the module imports mlflow
lazily precisely so this is possible without the dependency.
"""

from __future__ import annotations

import json

import pytest

boto3 = pytest.importorskip("boto3")
moto = pytest.importorskip("moto")

from training import publish_model  # noqa: E402

BUCKET = "nabeem-fraud-detection-artifacts"
REGION = "ap-south-1"
MODEL_ID = "m-9de7fbe03b354988b0a0f00bffd6ec7f"
SOURCE = f"s3://{BUCKET}/1/models/{MODEL_ID}/artifacts"

# What MLflow's sklearn flavour actually writes: one pickle plus metadata.
MLFLOW_ARTIFACTS = {
    "MLmodel": b"flavors:\n  sklearn: {}\n",
    "model.pkl": b"\x80\x05 not really a pickle",
    "conda.yaml": b"name: mlflow-env\n",
    "requirements.txt": b"scikit-learn==1.5.2\n",
    "python_env.yaml": b"python: 3.12.3\n",
}


def write_lineage(tmp_path, **overrides):
    lineage = {
        "model_id": MODEL_ID,
        "registered_model_version": 7,
        "git_sha": "abc123",
        "dvc_rev": "def456",
    }
    lineage.update(overrides)
    for key, value in list(lineage.items()):
        if value is None:
            del lineage[key]
    path = tmp_path / "lineage.json"
    path.write_text(json.dumps(lineage))
    return path


@pytest.fixture
def s3(aws_credentials):
    with moto.mock_aws():
        client = boto3.client("s3", region_name=REGION)
        client.create_bucket(
            Bucket=BUCKET,
            CreateBucketConfiguration={"LocationConstraint": REGION},
        )
        yield client


def seed_source(client, files=None, prefix=f"1/models/{MODEL_ID}/artifacts/"):
    for name, body in (files or MLFLOW_ARTIFACTS).items():
        client.put_object(Bucket=BUCKET, Key=prefix + name, Body=body)


def run(monkeypatch, lineage_path, *extra, source=SOURCE):
    """Invoke main() with MLflow stubbed out."""
    monkeypatch.setattr(publish_model, "resolve_source", lambda *_: source)
    monkeypatch.setattr(
        "sys.argv",
        ["publish_model.py", "--lineage", str(lineage_path), "--bucket", BUCKET, *extra],
    )
    return publish_model.main()


def keys_under(client, prefix):
    response = client.list_objects_v2(Bucket=BUCKET, Prefix=prefix)
    return sorted(o["Key"] for o in response.get("Contents", []))


class TestS3UriParsing:
    def test_splits_bucket_from_key(self):
        assert publish_model.split_s3("s3://bkt/a/b/c") == ("bkt", "a/b/c")

    def test_accepts_s3a_as_well(self):
        assert publish_model.split_s3("s3a://bkt/a") == ("bkt", "a")

    def test_rejects_a_local_artifact_root(self):
        # MLflow defaults to ./mlruns. A model logged there is unreachable by
        # KServe, and the failure must be here rather than in the predictor.
        with pytest.raises(SystemExit) as excinfo:
            publish_model.split_s3("/mlruns/1/models/m-abc/artifacts")
        assert "s3://" in str(excinfo.value)

    def test_rejects_an_mlflow_models_uri(self):
        with pytest.raises(SystemExit):
            publish_model.split_s3(f"models:/{MODEL_ID}")


class TestResolveSource:
    def test_refuses_lineage_from_a_no_mlflow_run(self):
        # train.py --no-mlflow produces lineage without a model_id. Nothing was
        # registered, so there is nothing to publish.
        with pytest.raises(SystemExit) as excinfo:
            publish_model.resolve_source({"registered_model_version": 7}, None)
        assert "no model_id" in str(excinfo.value)


class TestPublish:
    def test_copies_every_artifact_to_the_version_keyed_prefix(
        self, s3, monkeypatch, tmp_path
    ):
        seed_source(s3)
        assert run(monkeypatch, write_lineage(tmp_path)) == 0
        assert keys_under(s3, "models/fraud-detection/7/") == sorted(
            f"models/fraud-detection/7/{name}" for name in MLFLOW_ARTIFACTS
        )

    def test_does_not_flatten_nested_artifacts(self, s3, monkeypatch, tmp_path):
        seed_source(s3, {**MLFLOW_ARTIFACTS, "metadata/MLmodel": b"nested\n"})
        assert run(monkeypatch, write_lineage(tmp_path)) == 0
        assert "models/fraud-detection/7/metadata/MLmodel" in keys_under(
            s3, "models/fraud-detection/7/"
        )

    def test_content_is_copied_not_just_the_key(self, s3, monkeypatch, tmp_path):
        seed_source(s3)
        run(monkeypatch, write_lineage(tmp_path))
        body = s3.get_object(
            Bucket=BUCKET, Key="models/fraud-detection/7/model.pkl"
        )["Body"].read()
        assert body == MLFLOW_ARTIFACTS["model.pkl"]

    def test_the_source_is_left_untouched(self, s3, monkeypatch, tmp_path):
        seed_source(s3)
        before = keys_under(s3, f"1/models/{MODEL_ID}/")
        run(monkeypatch, write_lineage(tmp_path))
        assert keys_under(s3, f"1/models/{MODEL_ID}/") == before

    def test_version_keys_the_destination(self, s3, monkeypatch, tmp_path):
        seed_source(s3)
        run(monkeypatch, write_lineage(tmp_path, registered_model_version=12))
        assert keys_under(s3, "models/fraud-detection/12/")
        assert not keys_under(s3, "models/fraud-detection/7/")

    def test_model_name_keys_the_destination(self, s3, monkeypatch, tmp_path):
        seed_source(s3)
        run(monkeypatch, write_lineage(tmp_path), "--model-name", "other-model")
        assert keys_under(s3, "models/other-model/7/")


class TestImmutability:
    def test_refuses_to_republish_an_existing_version(
        self, s3, monkeypatch, tmp_path
    ):
        # The serving path for version N is what every past prediction was made
        # by. Overwriting it rewrites history with no record.
        seed_source(s3)
        s3.put_object(Bucket=BUCKET, Key="models/fraud-detection/7/model.pkl", Body=b"old")
        assert run(monkeypatch, write_lineage(tmp_path)) == 1

    def test_the_existing_version_is_not_modified_by_the_refusal(
        self, s3, monkeypatch, tmp_path
    ):
        seed_source(s3)
        s3.put_object(Bucket=BUCKET, Key="models/fraud-detection/7/model.pkl", Body=b"old")
        run(monkeypatch, write_lineage(tmp_path))
        body = s3.get_object(
            Bucket=BUCKET, Key="models/fraud-detection/7/model.pkl"
        )["Body"].read()
        assert body == b"old"
        assert keys_under(s3, "models/fraud-detection/7/") == [
            "models/fraud-detection/7/model.pkl"
        ]


class TestServabilityChecks:
    def test_refuses_two_model_files(self, s3, monkeypatch, tmp_path):
        # KServe's sklearn runtime errors on a model_dir holding more than one
        # .joblib/.pkl/.pickle, so the predictor would never become ready.
        seed_source(s3, {**MLFLOW_ARTIFACTS, "extra.joblib": b"second"})
        assert run(monkeypatch, write_lineage(tmp_path)) == 1

    def test_refuses_zero_model_files(self, s3, monkeypatch, tmp_path):
        seed_source(s3, {"MLmodel": b"flavors: {}\n", "conda.yaml": b"x\n"})
        assert run(monkeypatch, write_lineage(tmp_path)) == 1

    def test_a_rejected_publish_writes_nothing(self, s3, monkeypatch, tmp_path):
        # Validation runs before the copy. If it ran after, the destination
        # would be left half-written and the immutability guard above would
        # then refuse every retry - the version could never be published.
        seed_source(s3, {**MLFLOW_ARTIFACTS, "extra.joblib": b"second"})
        run(monkeypatch, write_lineage(tmp_path))
        assert keys_under(s3, "models/fraud-detection/7/") == []

    def test_metadata_files_are_not_counted_as_models(self, s3, monkeypatch, tmp_path):
        # MLmodel, conda.yaml and requirements.txt sit beside the pickle. If
        # any were counted the one-model-file assertion would never pass.
        seed_source(s3)
        assert run(monkeypatch, write_lineage(tmp_path)) == 0

    def test_recognises_every_sklearn_extension(self, s3, monkeypatch, tmp_path):
        assert publish_model.MODEL_EXTENSIONS == (".joblib", ".pkl", ".pickle")

    def test_refuses_an_empty_source(self, s3, monkeypatch, tmp_path):
        assert run(monkeypatch, write_lineage(tmp_path)) == 1


class TestLineageGuards:
    def test_refuses_lineage_without_a_registered_version(
        self, s3, monkeypatch, tmp_path
    ):
        # Without a version there is nothing to key the served path by, and a
        # promotion could not name what it is promoting.
        seed_source(s3)
        with pytest.raises(SystemExit) as excinfo:
            run(monkeypatch, write_lineage(tmp_path, registered_model_version=None))
        assert "registered_model_version" in str(excinfo.value)


class TestUriOut:
    def test_records_the_uri_the_manifest_should_name(self, s3, monkeypatch, tmp_path):
        seed_source(s3)
        out = tmp_path / "nested" / "uri.json"
        assert run(monkeypatch, write_lineage(tmp_path), "--uri-out", str(out)) == 0
        recorded = json.loads(out.read_text())
        assert recorded["storage_uri"] == f"s3://{BUCKET}/models/fraud-detection/7"

    def test_the_uri_has_no_trailing_slash_or_artifacts_suffix(
        self, s3, monkeypatch, tmp_path
    ):
        # The manifest's storageUri must match this exactly. An earlier version
        # of the manifest carried a trailing /artifacts/model that never
        # existed, and the predictor failed at the storage-initializer.
        seed_source(s3)
        out = tmp_path / "uri.json"
        run(monkeypatch, write_lineage(tmp_path), "--uri-out", str(out))
        uri = json.loads(out.read_text())["storage_uri"]
        assert not uri.endswith("/")
        assert "artifacts" not in uri.rsplit("/", 1)[-1]

    def test_carries_the_provenance_back(self, s3, monkeypatch, tmp_path):
        seed_source(s3)
        out = tmp_path / "uri.json"
        run(monkeypatch, write_lineage(tmp_path), "--uri-out", str(out))
        recorded = json.loads(out.read_text())
        assert recorded["model_id"] == MODEL_ID
        assert recorded["model_version"] == 7
        assert recorded["source"] == SOURCE

    def test_nothing_is_written_when_the_publish_is_refused(
        self, s3, monkeypatch, tmp_path
    ):
        seed_source(s3, {**MLFLOW_ARTIFACTS, "extra.pkl": b"second"})
        out = tmp_path / "uri.json"
        assert run(monkeypatch, write_lineage(tmp_path), "--uri-out", str(out)) == 1
        assert not out.exists()


class TestMatchesTheManifest:
    @staticmethod
    def hoisted(repo_root, relative, key):
        """Read an editable value from the top of an ApplicationSet.

        These used to be buried inline - storageUri 150 lines down, the
        exporter's REFERENCE_DATA env var at 136. They are now named generator
        values at the top of each file, which is what makes a promotion a
        one-line edit per file instead of a hunt.
        """
        import yaml

        appset = yaml.safe_load((repo_root / relative).read_text())
        return (appset["spec"]["generators"][0]["clusters"]["values"] or {})[key]

    def test_the_committed_model_uri_is_a_path_this_step_produces(self, repo_root):
        """The one assertion that would have caught the original bug.

        publish_model writes `models/<model>/<version>/`. The manifest has to
        name that shape, not a path that merely looks plausible.
        """
        import re

        uri = self.hoisted(repo_root, "gitops/fraud-detection/inference-service.yaml", "modelUri")
        assert re.fullmatch(r"s3://[^/]+/models/[^/]+/\d+", uri), uri

    def test_the_inline_storage_uri_just_references_the_value(self, repo_root):
        # If it were still a literal, anything reading the value (pin-images.py,
        # a promotion edit) would be looking at one place while ArgoCD rendered
        # another.
        import yaml

        appset = yaml.safe_load(
            (repo_root / "gitops/fraud-detection/inference-service.yaml").read_text()
        )
        values = appset["spec"]["template"]["spec"]["source"]["helm"]["values"]
        assert "storageUri: '{{ .values.modelUri }}'" in values

    def test_the_reference_and_the_model_name_the_same_version(self, repo_root):
        # The drift exporter compares live traffic against the data its model
        # was trained on. A mismatch produces a plausible but wrong number.
        import re

        model_uri = self.hoisted(
            repo_root, "gitops/fraud-detection/inference-service.yaml", "modelUri"
        )
        reference = self.hoisted(
            repo_root, "gitops/fraud-detection/drift-exporter.yaml", "referenceData"
        )
        reference_version = re.search(r"reference/[^/]+/(\d+)/", reference).group(1)
        assert model_uri.rsplit("/", 1)[-1] == reference_version

    def test_both_halves_of_a_promotion_sit_at_the_top_of_their_files(self, repo_root):
        # The property that makes them hard to forget. Buried 130 lines apart,
        # promoting one and not the other is the easy mistake - and it fails
        # silently, because drift against the wrong baseline still produces a
        # plausible number.
        import yaml

        for relative, key in (
            ("gitops/fraud-detection/inference-service.yaml", "modelUri"),
            ("gitops/fraud-detection/drift-exporter.yaml", "referenceData"),
        ):
            text = (repo_root / relative).read_text()
            line = next(
                i for i, l in enumerate(text.splitlines(), 1)
                if l.strip().startswith(f"{key}:")
            )
            total = len(text.splitlines())
            assert line < total * 0.4, f"{key} is at line {line} of {total}"
