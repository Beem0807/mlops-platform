"""Resolving what a run is tagged with, before it is submitted.

The lineage tag `git_sha` is only as good as whatever puts a value in it. CI
exports GITHUB_SHA; everywhere else the value has to be derived from the
checkout, and the two ways that derivation can go wrong are both silent:

  * it returns nothing, and the run registers as `unknown` - a dead end;
  * it returns the WRONG repository's commit, because git walks up past a
    directory that is not a repository and answers for an ancestor. That is
    worse, because a plausible sha pointing at unrelated code looks correct.

These tests pin both. They use real git repositories in tmp_path rather than
mocking subprocess, because what is being tested is precisely how git behaves
at a repository boundary.
"""

from __future__ import annotations

import importlib.util
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="needs git")


def load(root: Path | None = None):
    """Load submit-run.py, optionally rooted somewhere else."""
    spec = importlib.util.spec_from_file_location(
        "submit_run", ROOT / "scripts/submit-run.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if root is not None:
        module.ROOT = root
    return module


def git_init(path: Path, message="initial"):
    path.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init", "-q", "."], cwd=path, check=True)
    subprocess.run(
        ["git", "-c", "user.email=t@t", "-c", "user.name=t",
         "commit", "-q", "--allow-empty", "-m", message],
        cwd=path, check=True,
    )
    done = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=path,
        capture_output=True, text=True, check=True,
    )
    return done.stdout.strip()


class TestResolveFromCI:
    def test_github_sha_wins(self, monkeypatch, tmp_path):
        monkeypatch.setenv("GITHUB_SHA", "c" * 40)
        assert load(tmp_path).resolve_git_sha() == "c" * 40

    def test_github_sha_is_used_without_consulting_git(self, monkeypatch, tmp_path):
        # tmp_path is not a repository, so a git-first implementation would
        # fail here. CI must not depend on the checkout's git state.
        monkeypatch.setenv("GITHUB_SHA", "d" * 40)
        assert load(tmp_path).resolve_git_sha() == "d" * 40

    def test_an_empty_github_sha_falls_through(self, monkeypatch, tmp_path):
        monkeypatch.setenv("GITHUB_SHA", "")
        assert load(tmp_path).resolve_git_sha() == "unknown"


class TestResolveFromTheCheckout:
    def test_reads_head_of_its_own_repository(self, monkeypatch, tmp_path):
        monkeypatch.delenv("GITHUB_SHA", raising=False)
        sha = git_init(tmp_path / "repo")
        assert load(tmp_path / "repo").resolve_git_sha() == sha

    def test_unknown_outside_any_repository(self, monkeypatch, tmp_path):
        monkeypatch.delenv("GITHUB_SHA", raising=False)
        plain = tmp_path / "plain"
        plain.mkdir()
        assert load(plain).resolve_git_sha() == "unknown"

    def test_unknown_in_a_repository_with_no_commits(self, monkeypatch, tmp_path):
        monkeypatch.delenv("GITHUB_SHA", raising=False)
        fresh = tmp_path / "fresh"
        fresh.mkdir()
        subprocess.run(["git", "init", "-q", "."], cwd=fresh, check=True)
        assert load(fresh).resolve_git_sha() == "unknown"


class TestTheAncestorRepositoryTrap:
    """The case that motivated the guard.

    Run from a directory that is not a repository but sits inside one - this
    repo vendored into a monorepo, or scripts/ copied somewhere - plain git
    answers with the OUTER repository's commit. Recording that would tag a
    model with a commit from unrelated code, and nothing downstream could tell.
    """

    @pytest.fixture
    def vendored(self, tmp_path):
        outer_sha = git_init(tmp_path / "outer", message="outer repo")
        inner = tmp_path / "outer" / "vendored"
        inner.mkdir()
        return inner, outer_sha

    def test_plain_git_really_does_report_the_ancestor(self, vendored):
        # Guarding against this is only worth doing if it happens. It does.
        inner, outer_sha = vendored
        done = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=inner,
            capture_output=True, text=True, check=True,
        )
        assert done.stdout.strip() == outer_sha

    def test_the_ancestors_commit_is_refused(self, monkeypatch, vendored):
        monkeypatch.delenv("GITHUB_SHA", raising=False)
        inner, outer_sha = vendored
        resolved = load(inner).resolve_git_sha()
        assert resolved != outer_sha
        assert resolved == "unknown"

    def test_a_nested_repository_of_its_own_is_accepted(self, monkeypatch, tmp_path):
        # The guard must reject only the ancestor case. A real repository that
        # happens to live inside another is still its own repository.
        monkeypatch.delenv("GITHUB_SHA", raising=False)
        git_init(tmp_path / "outer", message="outer")
        inner_sha = git_init(tmp_path / "outer" / "inner", message="inner")
        assert load(tmp_path / "outer" / "inner").resolve_git_sha() == inner_sha


class TestDirtyTreeWarning:
    def test_warns_when_there_are_uncommitted_changes(self, tmp_path, capsys):
        git_init(tmp_path / "repo")
        (tmp_path / "repo" / "new.txt").write_text("uncommitted\n")
        load(tmp_path / "repo").warn_if_dirty()
        assert "uncommitted change" in capsys.readouterr().err

    def test_silent_on_a_clean_tree(self, tmp_path, capsys):
        git_init(tmp_path / "repo")
        load(tmp_path / "repo").warn_if_dirty()
        assert capsys.readouterr().err == ""

    def test_silent_outside_a_repository(self, tmp_path, capsys):
        # No repository is not the same as a dirty one; a spurious warning
        # trains people to ignore the real one.
        plain = tmp_path / "plain"
        plain.mkdir()
        load(plain).warn_if_dirty()
        assert capsys.readouterr().err == ""


class TestDatasetMd5:
    def test_reads_the_committed_pointer(self):
        """Reads `outs[0].md5` out of the real pointer, whatever it currently is.

        This used to assert a literal hash, and that was wrong in a way worth
        recording: the pointer's md5 changes every time a batch is ingested -
        which is the system working. The ingestion worker committed a new
        dataset version and this test failed, reporting a successful
        end-to-end run as a defect.

        A test that breaks on correct operation trains people to ignore it. So
        the hash is read rather than hardcoded, and the properties that
        actually matter are pinned below against fixtures.
        """
        import yaml

        module = load()
        pointer = ROOT / "applications/fraud-detection/data/raw/creditcard.csv.dvc"
        expected = yaml.safe_load(pointer.read_text())["outs"][0]["md5"]
        assert module.dataset_md5(pointer) == expected

    def test_prefers_outs_over_the_pointer_s_own_md5(self, tmp_path):
        """The trap a hardcoded hash hid.

        A `.dvc` file carries TWO md5 fields: the content hash of the dataset
        under `outs`, and the pointer file's own hash at the top level. They
        are different values and only the first identifies the data. Returning
        the wrong one yields a plausible-looking hash that matches nothing in
        the DVC remote, and the fetch step fails much later with a cache miss.
        """
        pointer = tmp_path / "creditcard.csv.dvc"
        pointer.write_text(
            "frozen: true\n"
            "deps:\n"
            "- path: https://example.invalid/creditcard.csv\n"
            "  checksum: '\"deadbeef-18\"'\n"
            "outs:\n"
            "- md5: aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\n"
            "  size: 531546\n"
            "  path: creditcard.csv\n"
            "md5: bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb\n"
        )
        assert load().dataset_md5(pointer) == "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"

    def test_ignores_the_deps_checksum(self, tmp_path):
        """`deps` carries the SOURCE's checksum - an S3 ETag, not a DVC hash.

        In the committed pointer it is a multipart ETag ending `-18`, which is
        not an md5 of anything and would never be found in the remote.
        """
        pointer = tmp_path / "creditcard.csv.dvc"
        pointer.write_text(
            "deps:\n"
            "- path: https://example.invalid/creditcard.csv\n"
            "  checksum: '\"1ddae438c4878202889b3b5ef90d3a7d-18\"'\n"
            "outs:\n"
            "- md5: cccccccccccccccccccccccccccccccc\n"
            "  path: creditcard.csv\n"
        )
        assert load().dataset_md5(pointer) == "cccccccccccccccccccccccccccccccc"

    def test_refuses_a_pointer_with_no_outs(self, tmp_path):
        bad = tmp_path / "bad.dvc"
        bad.write_text("deps:\n- path: x\n")
        with pytest.raises(SystemExit):
            load().dataset_md5(bad)

    def test_refuses_a_pointer_with_no_md5(self, tmp_path):
        bad = tmp_path / "bad.dvc"
        bad.write_text("outs:\n- path: creditcard.csv\n  size: 1\n")
        with pytest.raises(SystemExit):
            load().dataset_md5(bad)
