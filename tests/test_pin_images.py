"""Digest pinning.

The property worth protecting: a tag can be moved to different bytes, a digest
cannot. These tests work on copies of the real manifests, so a manifest whose
shape changes in a way the pinner cannot match fails here rather than in CI.
"""

from __future__ import annotations

import importlib.util
import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DIGEST = "sha256:" + "ab" * 32


@pytest.fixture
def pinner(tmp_path, monkeypatch):
    """Load pin-images.py against a throwaway copy of the repository files."""
    for relative in (
        "gitops/keda/ingestion-scaledjob.yaml",
        "gitops/fraud-detection/drift-exporter.yaml",
    ):
        target = tmp_path / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(ROOT / relative, target)

    spec = importlib.util.spec_from_file_location("pin_images", ROOT / "scripts/pin-images.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "ROOT", tmp_path)
    return module, tmp_path


def ref(image, digest=DIGEST):
    return f"000000000000.dkr.ecr.ap-south-1.amazonaws.com/fraud-detection-{image}@{digest}"


class TestPinning:
    def test_rewrites_a_tag_to_a_digest(self, pinner):
        # The digest lands in the hoisted `ingestionVersion` value at the top
        # of the file, not inline beside the repository name - the image line
        # is `...fraud-detection-ingestion{{ .values.ingestionVersion }}`.
        module, root = pinner
        changed = module.pin("ingestion", ref("ingestion"))
        assert changed
        text = (root / "gitops/keda/ingestion-scaledjob.yaml").read_text()
        assert f"ingestionVersion: '@{DIGEST}'" in text
        assert "ingestionVersion: ':0.1.0'" not in text

    def test_the_hoisted_value_stays_near_the_top(self, pinner):
        # The point of hoisting. Rewriting it must not relocate it.
        module, root = pinner
        module.pin("ingestion", ref("ingestion"))
        lines = (root / "gitops/keda/ingestion-scaledjob.yaml").read_text().splitlines()
        at = next(i for i, l in enumerate(lines, 1)
                  if l.strip().startswith("ingestionVersion:"))
        assert at < len(lines) * 0.4, f"line {at} of {len(lines)}"

    def test_the_templated_image_line_is_untouched(self, pinner):
        # It references the value; rewriting the value must not rewrite it.
        module, root = pinner
        module.pin("ingestion", ref("ingestion"))
        text = (root / "gitops/keda/ingestion-scaledjob.yaml").read_text()
        assert "fraud-detection-ingestion{{ .values.ingestionVersion }}" in text

    def test_preserves_the_go_template_registry(self, pinner):
        # The registry is templated from the cluster Secret, so only the
        # hoisted version value may be replaced.
        module, root = pinner
        module.pin("ingestion", ref("ingestion"))
        text = (root / "gitops/keda/ingestion-scaledjob.yaml").read_text()
        assert "{{ .values.accountId }}" in text
        assert "{{ .values.region }}" in text

    def test_rewrites_an_existing_digest(self, pinner):
        module, _ = pinner
        module.pin("monitoring", ref("monitoring"))
        new = "sha256:" + "cd" * 32
        module.pin("monitoring", ref("monitoring", new))
        assert module.current("monitoring").endswith(new)

    def test_is_idempotent(self, pinner):
        module, _ = pinner
        module.pin("monitoring", ref("monitoring"))
        assert module.pin("monitoring", ref("monitoring")) == []

    def test_pipeline_pin_is_a_tracked_file(self, pinner):
        # The pipeline image is not in a manifest - it is compiled into the
        # KFP spec - so the pin is recorded in a file to keep it reviewable.
        module, root = pinner
        module.pin("pipeline", ref("pipeline"))
        assert (root / "pipelines/image.txt").read_text().strip() == (
            f"fraud-detection-pipeline@{DIGEST}"
        )

    def test_pipeline_pin_records_no_account_id(self, pinner):
        """The registry host carries the AWS account ID and the region.

        Four files in gitops/crossplane/ state that neither is hardcoded in
        this repository. The manifests honour that - they store only the digest
        and leave the host as a Go template over the cluster Secret - and this
        file used to be the one exception, recording a full reference.
        """
        module, root = pinner
        module.pin("pipeline", ref("pipeline"))
        written = (root / "pipelines/image.txt").read_text()
        assert "dkr.ecr" not in written
        assert "000000000000" not in written
        # but it still names which artifact is pinned, and the digest
        assert "fraud-detection-pipeline" in written
        assert DIGEST in written

    def test_only_the_named_image_is_touched(self, pinner):
        module, root = pinner
        before = (root / "gitops/fraud-detection/drift-exporter.yaml").read_text()
        module.pin("ingestion", ref("ingestion"))
        assert (root / "gitops/fraud-detection/drift-exporter.yaml").read_text() == before


class TestRefusals:
    def test_refuses_a_tag(self, pinner):
        # The whole point of the script.
        module, _ = pinner
        with pytest.raises(SystemExit, match="not a digest"):
            module.pin("ingestion", "registry/fraud-detection-ingestion:v1.2.3")

    def test_refuses_latest(self, pinner):
        module, _ = pinner
        with pytest.raises(SystemExit, match="not a digest"):
            module.pin("monitoring", "registry/fraud-detection-monitoring:latest")

    def test_fails_loudly_if_the_manifest_shape_changed(self, pinner):
        # Otherwise a renamed manifest would leave a stale pin in place and
        # report success.
        module, root = pinner
        path = root / "gitops/keda/ingestion-scaledjob.yaml"
        path.write_text(path.read_text().replace("ingestionVersion", "renamedValue"))
        with pytest.raises(SystemExit, match="no ingestionVersion value found"):
            module.pin("ingestion", ref("ingestion"))


class TestReadBack:
    def test_current_returns_the_pinned_version(self, pinner):
        # For a hoisted image this is the VERSION, not a full reference: the
        # registry host is per-cluster and not knowable from the manifest.
        # Only --check reads these, and it only needs to see a digest.
        module, _ = pinner
        module.pin("ingestion", ref("ingestion"))
        assert module.current("ingestion") == f"@{DIGEST}"

    def test_current_returns_repository_and_digest_for_the_pipeline(self, pinner):
        # Read back exactly as recorded: repository and digest, no registry
        # host. train.yml prefixes the registry it resolves from the identity
        # it assumed, so the account ID never has to be in Git.
        module, _ = pinner
        module.pin("pipeline", ref("pipeline"))
        assert module.current("pipeline") == f"fraud-detection-pipeline@{DIGEST}"

    def test_check_fails_on_an_unpinned_image(self, pinner, capsys):
        module, _ = pinner
        sys.argv = ["pin-images", "--check"]
        assert module.main() == 1

    def test_check_passes_once_all_are_pinned(self, pinner):
        module, _ = pinner
        for image in ("pipeline", "ingestion", "monitoring"):
            module.pin(image, ref(image))
        sys.argv = ["pin-images", "--check"]
        assert module.main() == 0


class TestImageInputsMatchTheWorkflow:
    """IMAGE_INPUTS and build-images.yml's paths-filter state one fact twice.

    The Dockerfile COPY set, the workflow's change-detection filter, and the
    list train.yml uses to decide whether a pinned image is stale all describe
    the same thing: what goes into an image. Drift between them is silent and
    expensive - a filter that misses a path means a code change does not
    rebuild, and train.yml then happily trains stale code believing it is
    current. This test makes that drift loud.
    """

    @staticmethod
    def workflow_filters():
        import yaml

        workflow = yaml.safe_load((ROOT / ".github/workflows/build-images.yml").read_text())
        for step in workflow["jobs"]["build"]["steps"]:
            if str(step.get("uses", "")).startswith("dorny/paths-filter"):
                return yaml.safe_load(step["with"]["filters"])
        raise AssertionError("no paths-filter step in build-images.yml")

    @staticmethod
    def normalise(paths):
        # The workflow globs a directory as `src/training/**`; git diff and
        # IMAGE_INPUTS name the directory itself. Same set, two spellings.
        return {p[: -len("/**")] if p.endswith("/**") else p for p in paths}

    def test_every_image_has_an_input_list(self, pinner):
        module, _ = pinner
        assert set(module.IMAGE_INPUTS) == set(self.workflow_filters())

    @pytest.mark.parametrize("image", ["pipeline", "ingestion", "monitoring"])
    def test_the_lists_agree(self, pinner, image):
        module, _ = pinner
        assert self.normalise(module.IMAGE_INPUTS[image]) == self.normalise(
            self.workflow_filters()[image]
        )

    def test_every_input_path_exists(self, pinner):
        # A path that no longer exists silently stops matching, so a real code
        # change would stop triggering a rebuild.
        module, _ = pinner
        missing = [
            rel
            for paths in module.IMAGE_INPUTS.values()
            for rel in paths
            if not (ROOT / rel).exists()
        ]
        assert missing == []

    def test_shared_code_is_an_input_to_all_three(self, pinner):
        # src/common is copied into every image. If it were listed for only
        # some, a change to the dataset contract would rebuild a subset and
        # leave the others disagreeing about the schema.
        module, _ = pinner
        for image, paths in module.IMAGE_INPUTS.items():
            assert "applications/fraud-detection/src/common" in paths, image


class TestSourceSha:
    def test_records_and_reads_back(self, pinner):
        module, _ = pinner
        sha = "a" * 40
        (module.ROOT / "pipelines").mkdir(parents=True, exist_ok=True)
        (module.ROOT / module.SOURCE_SHA_FILE).write_text(sha + "\n")
        assert (module.ROOT / module.SOURCE_SHA_FILE).read_text().strip() == sha

    def test_the_file_sits_beside_the_pipeline_pin(self, pinner):
        # Both are written by the same build and read by the same job, so they
        # belong in the same directory - and that directory is a train.yml
        # trigger path, which keeps the pair reviewable in one diff.
        module, _ = pinner
        assert module.SOURCE_SHA_FILE.startswith("pipelines/")
        assert module.TARGETS["pipeline"] == ["pipelines/image.txt"]
