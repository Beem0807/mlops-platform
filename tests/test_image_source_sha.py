"""Reading an image's provenance out of the image itself.

`IMAGE_SOURCE_SHA` is baked in at build time, so the artifact carries its own
account of which commit produced it. That matters because the alternative -
a file in git written by the same CI run - can be edited, reverted or left
behind by a partial commit, and nothing would notice the disagreement.

The AWS calls are not exercised here; parsing and extraction are, because
those are where a wrong answer would be silent. A malformed reference or an
absent env key must fail loudly rather than return something plausible.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

spec = importlib.util.spec_from_file_location(
    "image_source_sha", ROOT / "scripts/image-source-sha.py"
)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)

ACCOUNT = "123456789012"
REGION = "ap-south-1"
DIGEST = "sha256:" + "ab" * 32
REF = f"{ACCOUNT}.dkr.ecr.{REGION}.amazonaws.com/fraud-detection-pipeline@{DIGEST}"


class TestParseRef:
    def test_splits_a_digest_pinned_reference(self):
        parts = module.parse_ref(REF)
        assert parts["account"] == ACCOUNT
        assert parts["region"] == REGION
        assert parts["repository"] == "fraud-detection-pipeline"
        assert parts["digest"] == DIGEST

    def test_tolerates_surrounding_whitespace(self):
        # The reference arrives from `pin-images.py --print`, through a shell.
        assert module.parse_ref(f"  {REF}\n")["digest"] == DIGEST

    def test_rejects_a_tag(self):
        # A tag can be moved to different bytes, so provenance read against one
        # proves nothing.
        tagged = f"{ACCOUNT}.dkr.ecr.{REGION}.amazonaws.com/fraud-detection-pipeline:abc123"
        with pytest.raises(ValueError):
            module.parse_ref(tagged)

    def test_rejects_a_non_ecr_registry(self):
        with pytest.raises(ValueError):
            module.parse_ref(f"docker.io/library/python@{DIGEST}")

    def test_rejects_a_truncated_digest(self):
        with pytest.raises(ValueError):
            module.parse_ref(
                f"{ACCOUNT}.dkr.ecr.{REGION}.amazonaws.com/x@sha256:abcd"
            )

    def test_rejects_a_placeholder(self):
        # What an uncompiled pipeline carries.
        with pytest.raises(ValueError):
            module.parse_ref("fraud-detection-pipeline:PIPELINE_IMAGE-NOT-SET")


class TestExtractEnvSha:
    def test_finds_the_key(self):
        config = {"config": {"Env": ["PATH=/usr/bin", "IMAGE_SOURCE_SHA=" + "a" * 40]}}
        assert module.extract_env_sha(config) == "a" * 40

    def test_absent_key_is_none_not_an_empty_string(self):
        # None means "this image predates the build-arg"; an empty string would
        # read as a value and compare unequal to everything.
        assert module.extract_env_sha({"config": {"Env": ["PATH=/usr/bin"]}}) is None

    def test_unknown_is_returned_rather_than_hidden(self):
        # Built without --build-arg. The caller decides what to do; silently
        # treating it as absent would lose the distinction.
        config = {"config": {"Env": ["IMAGE_SOURCE_SHA=unknown"]}}
        assert module.extract_env_sha(config) == "unknown"

    def test_handles_a_config_with_no_env(self):
        assert module.extract_env_sha({"config": {}}) is None

    def test_handles_an_empty_config(self):
        assert module.extract_env_sha({}) is None

    def test_null_env_does_not_raise(self):
        assert module.extract_env_sha({"config": {"Env": None}}) is None

    def test_a_value_containing_equals_survives(self):
        config = {"config": {"Env": ["IMAGE_SOURCE_SHA=a=b"]}}
        assert module.extract_env_sha(config) == "a=b"

    def test_does_not_match_a_similarly_named_key(self):
        config = {"config": {"Env": ["MY_IMAGE_SOURCE_SHA=" + "c" * 40]}}
        assert module.extract_env_sha(config) is None


class TestConfigDigest:
    def test_reads_a_plain_manifest(self):
        manifest = {"config": {"digest": "sha256:" + "cd" * 32}}
        assert module.config_digest(manifest) == "sha256:" + "cd" * 32

    def test_refuses_an_index_with_an_explanation(self):
        # build-images.yml sets provenance: false, so an index is unexpected -
        # but if attestations are enabled later this must say so rather than
        # raise KeyError.
        index = {"manifests": [{"digest": "sha256:" + "ef" * 32}]}
        with pytest.raises(RuntimeError, match="manifest index"):
            module.config_digest(index)


class TestTheDockerfilesBakeIt:
    @pytest.mark.parametrize("image", ["pipeline", "ingestion", "monitoring"])
    def test_every_image_declares_the_build_arg(self, image):
        text = (ROOT / f"applications/fraud-detection/docker/{image}.Dockerfile").read_text()
        assert "ARG SOURCE_SHA=unknown" in text
        assert f"ENV {module.ENV_KEY}=${{SOURCE_SHA}}" in text

    @pytest.mark.parametrize("image", ["pipeline", "ingestion", "monitoring"])
    def test_it_comes_after_every_copy_and_run(self, image):
        # Placed earlier, a changed sha would invalidate the dependency layers
        # and every build would reinstall from scratch.
        text = (ROOT / f"applications/fraud-detection/docker/{image}.Dockerfile").read_text()
        arg_at = text.index("ARG SOURCE_SHA=unknown")
        for directive in ("COPY ", "RUN "):
            last = text.rfind(f"\n{directive}")
            assert last < arg_at, f"{directive.strip()} appears after ARG SOURCE_SHA"

    @pytest.mark.parametrize("image", ["pipeline", "ingestion", "monitoring"])
    def test_the_workflow_passes_the_full_sha(self, image):
        # github.sha, not the 12-character tag: the guard compares commits, and
        # a short sha would make an exact comparison impossible.
        import yaml

        workflow = yaml.safe_load((ROOT / ".github/workflows/build-images.yml").read_text())
        for step in workflow["jobs"]["build"]["steps"]:
            if step.get("name") == f"Build and push - {image}":
                assert "SOURCE_SHA=${{ github.sha }}" in step["with"]["build-args"]
                return
        raise AssertionError(f"no build step for {image}")
