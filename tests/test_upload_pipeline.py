"""Registering the DAG as a Kubeflow pipeline version.

A registered version names a PAIR: the DAG commit and the image digest it will
run. Either half moves independently - a DAG edit changes one, a rebuild the
other - so the version name carries both. Getting that wrong is quiet: someone
creating a run from the UI would get a combination they did not expect, and the
run would look fine.

No Kubeflow server here. What is tested is the naming and the refusals, which
is where a wrong answer would not announce itself.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

spec = importlib.util.spec_from_file_location(
    "upload_pipeline", ROOT / "scripts/upload-pipeline.py"
)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)

SHA = "35b03da70a4ec8fc9932d31a050761588529692f"
DIGEST = "sha256:" + "ab" * 32
IMAGE = f"123456789012.dkr.ecr.ap-south-1.amazonaws.com/fraud-detection-pipeline@{DIGEST}"


class TestVersionName:
    def test_names_the_commit_and_the_digest(self):
        assert module.version_name(SHA, IMAGE) == "35b03da70a4e-abababababab"

    def test_a_dag_change_alone_produces_a_new_name(self):
        other = "f" * 40
        assert module.version_name(SHA, IMAGE) != module.version_name(other, IMAGE)

    def test_a_rebuild_alone_produces_a_new_name(self):
        # This is the case build-images.yml re-registers for. Without it the
        # newest version would keep naming the previous image.
        rebuilt = IMAGE.replace("ab" * 32, "cd" * 32)
        assert module.version_name(SHA, IMAGE) != module.version_name(SHA, rebuilt)

    def test_the_same_pair_is_the_same_name(self):
        # Re-running a workflow must be idempotent, which depends on the name
        # being a pure function of the pair.
        assert module.version_name(SHA, IMAGE) == module.version_name(SHA, IMAGE)

    def test_an_unpinned_image_is_labelled_not_silently_blank(self):
        assert module.version_name(SHA, "fraud-detection-pipeline:latest").endswith(
            "-unpinned"
        )

    def test_the_name_is_safe_for_kfp(self):
        import re

        name = module.version_name(SHA, IMAGE)
        assert re.fullmatch(r"[a-z0-9-]+", name), name

    def test_illegal_characters_are_replaced(self):
        assert "_" not in module.version_name("AB_CD" * 8, IMAGE)


class TestShort:
    def test_trims_a_plain_sha(self):
        assert module.short(SHA) == "35b03da70a4e"

    def test_drops_the_sha256_prefix_of_a_digest(self):
        assert module.short(DIGEST) == "ab" * 6

    def test_length_is_adjustable(self):
        assert module.short(SHA, 40) == SHA


class TestDescription:
    def test_records_both_halves_in_full(self):
        # The UI shows this. A reader has to be able to tell which image a
        # version runs without decoding the twelve-character name.
        described = module.describe(SHA, IMAGE)
        assert SHA in described
        assert IMAGE in described


def write_spec(tmp_path, image=IMAGE, git_sha=SHA, name="spec.yaml"):
    """A minimal spec in the shape upload-pipeline.py reads.

    `git_sha` is a literal in the train step's container args, not a pipeline
    parameter - that is the whole point of the design, so the fixture has to
    reproduce it rather than pass it alongside.
    """
    path = tmp_path / name
    path.write_text(
        "deploymentSpec:\n"
        "  executors:\n"
        "    exec-train-model:\n"
        "      container:\n"
        "        args:\n"
        "        - --git-sha\n"
        f"        - {git_sha}\n"
        f"        image: {image}\n"
    )
    return path


class TestRefusals:
    def _run(self, monkeypatch, spec_path, *extra):
        monkeypatch.setattr(
            "sys.argv",
            ["upload-pipeline.py", "--spec", str(spec_path), "--dry-run", *extra],
        )
        return module.main()

    def test_refuses_a_missing_spec(self, monkeypatch, tmp_path):
        with pytest.raises(SystemExit, match="does not exist"):
            self._run(monkeypatch, tmp_path / "absent.yaml")

    def test_refuses_a_spec_running_a_floating_tag(self, monkeypatch, tmp_path):
        # A registered version that runs a tag cannot be reproduced: the tag
        # can be moved to different bytes afterwards.
        unpinned = write_spec(tmp_path, image="fraud-detection-pipeline:latest")
        with pytest.raises(SystemExit, match="digest-pinned"):
            self._run(monkeypatch, unpinned)

    def test_refuses_a_spec_compiled_without_a_commit(self, monkeypatch, tmp_path):
        # The commit is a literal in the spec, so whoever creates the run
        # cannot supply a missing one. Registering it would put a version in
        # the Kubeflow UI that can only ever produce an untraceable model.
        with pytest.raises(SystemExit, match="without GIT_SHA"):
            self._run(monkeypatch, write_spec(tmp_path, git_sha="unknown"))

    def test_refuses_a_spec_with_no_git_sha_argument_at_all(self, monkeypatch, tmp_path):
        bare = tmp_path / "bare.yaml"
        bare.write_text(f"image: {IMAGE}\n")
        with pytest.raises(SystemExit, match="without GIT_SHA"):
            self._run(monkeypatch, bare)

    def test_accepts_a_digest_pinned_spec(self, monkeypatch, tmp_path):
        assert self._run(monkeypatch, write_spec(tmp_path), "--git-sha", SHA) == 0

    def test_reads_the_image_out_of_the_spec_when_not_given(self, monkeypatch, tmp_path, capsys):
        self._run(monkeypatch, write_spec(tmp_path), "--git-sha", SHA)
        assert "abababababab" in capsys.readouterr().out

    def test_dry_run_contacts_nothing(self, monkeypatch, tmp_path, capsys):
        # No endpoint is configured, so reaching the client would fail.
        assert self._run(monkeypatch, write_spec(tmp_path), "--git-sha", SHA) == 0
        assert "nothing uploaded" in capsys.readouterr().out


class TestAgainstTheRealCompiledSpec:
    def test_the_image_is_discoverable_in_a_real_spec(self, tmp_path):
        """The regex has to match what the KFP compiler actually emits."""
        import os
        import re
        import subprocess

        out = tmp_path / "compiled.yaml"
        env = {
            **os.environ,
            "PIPELINE_IMAGE": IMAGE,
            "PIPELINE_OUT": str(out),
            "GIT_SHA": SHA,
        }
        subprocess.run(
            [sys.executable, str(ROOT / "pipelines/fraud_detection.py")],
            cwd=ROOT, env=env, check=True, capture_output=True,
        )
        found = re.search(r"\S+@sha256:[0-9a-f]{64}", out.read_text())
        assert found and found.group(0) == IMAGE
