#!/usr/bin/env python3
"""Submit a Kubeflow Pipelines run for the current dataset version.

Called by .github/workflows/train.yml. A script rather than Python embedded in
the workflow for two reasons: a heredoc inside a YAML block scalar arrives
indented, which Python rejects with IndentationError and a line number that
points at the generated file rather than the workflow; and logic in a file can
be run by hand and tested.

The dataset is identified by the content hash in the committed .dvc pointer, so
the run records exactly which bytes it trained on - not a branch that may have
moved by the time the pipeline starts.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_POINTER = ROOT / "applications/fraud-detection/data/raw/creditcard.csv.dvc"


def dataset_md5(pointer: Path) -> str:
    record = yaml.safe_load(pointer.read_text())
    outs = record.get("outs") or []
    if not outs or not outs[0].get("md5"):
        sys.exit(f"{pointer} has no outs[0].md5 - it is not a usable DVC pointer")
    return str(outs[0]["md5"])


def git(*argv: str) -> str | None:
    """Run a git command in the repository, or return None if it cannot."""
    try:
        done = subprocess.run(
            ["git", *argv],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return done.stdout.strip()


def resolve_git_sha() -> str:
    """CI exports GITHUB_SHA. Outside CI, read it from the checkout.

    Without this the local path defaults to `unknown`, which is the one value
    that silently destroys the lineage tag - so the value a human is most
    likely to omit is the one that matters most. train.py now refuses to
    register with `unknown`, and this is the other half: resolve it rather
    than make someone paste 40 characters.
    """
    from_ci = os.getenv("GITHUB_SHA")
    if from_ci:
        return from_ci

    # Verify the repository git answers for is THIS one. Run from a directory
    # with a repository ancestor - this repo vendored inside a monorepo, or
    # scripts/ copied elsewhere - `git rev-parse HEAD` happily returns the
    # ANCESTOR's commit. That is worse than `unknown`: it is a plausible sha
    # that points at unrelated code, and nothing downstream could detect it.
    toplevel = git("rev-parse", "--show-toplevel")
    if not toplevel or Path(toplevel).resolve() != ROOT:
        return "unknown"

    return git("rev-parse", "HEAD") or "unknown"


def warn_if_dirty() -> None:
    """A dirty tree makes the recorded sha a claim rather than a fact.

    The spec was compiled from the working tree, so uncommitted edits are in
    the run but not in the commit the run will be tagged with. Not fatal -
    experimenting before committing is legitimate - but it must be visible.
    """
    status = git("status", "--porcelain")
    if status:
        count = len(status.splitlines())
        print(
            f"WARNING: {count} uncommitted change(s) in the working tree.\n"
            "         The recorded git_sha will not describe what ran.",
            file=sys.stderr,
        )


def baked_git_sha(spec_text: str) -> str | None:
    """The commit compiled into the spec's train step, if any.

    `git_sha` is no longer a pipeline parameter - it is a literal in the
    container args, fixed by whoever compiled. So it cannot be supplied here,
    and a spec compiled without GIT_SHA set carries `unknown`. Reading it back
    lets that be refused at submit time instead of discovered three steps in.
    """
    document = yaml.safe_load(spec_text)
    executors = (document.get("deploymentSpec") or {}).get("executors") or {}
    args = ((executors.get("exec-train-model") or {}).get("container") or {}).get("args") or []
    for index, value in enumerate(args):
        if value == "--git-sha" and index + 1 < len(args):
            return str(args[index + 1])
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    # Not required: --print-dataset-md5 only reads the pointer, and demanding a
    # compiled spec to print an md5 would mean passing /dev/null in two
    # workflows. Checked below, on the paths that submit.
    parser.add_argument("--spec", help="Compiled pipeline YAML.")
    parser.add_argument("--endpoint", default=os.getenv("KFP_ENDPOINT"))
    parser.add_argument("--pointer", default=str(DEFAULT_POINTER))
    parser.add_argument("--dataset-md5", help="Override the hash from the pointer.")
    # Resolved after parsing, so an explicit --git-sha still wins.
    parser.add_argument("--git-sha", help="Default: GITHUB_SHA, else git rev-parse HEAD.")
    parser.add_argument("--n-estimators", type=int, default=200)
    parser.add_argument("--experiment", default="fraud-detection")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Resolve everything and print, without contacting Kubeflow.",
    )
    parser.add_argument(
        "--print-git-sha",
        action="store_true",
        help="Print the commit and exit. For the compile step, which bakes it "
             "into the spec as a literal.",
    )
    parser.add_argument(
        "--print-dataset-md5",
        action="store_true",
        help="Print the pointer's md5 and exit. For the workflows that compile "
             "a pipeline with it as the registered default.",
    )
    args = parser.parse_args()

    if args.print_dataset_md5:
        print(args.dataset_md5 or dataset_md5(Path(args.pointer)))
        return 0

    if args.print_git_sha:
        # Used by every workflow's compile step, so the repository-boundary
        # guard in resolve_git_sha applies there too rather than being
        # reimplemented as `git rev-parse` in YAML.
        resolved = args.git_sha or resolve_git_sha()
        if resolved == "unknown":
            sys.exit(
                "could not determine the commit: GITHUB_SHA is unset and this "
                "directory is not the repository root."
            )
        warn_if_dirty()
        print(resolved)
        return 0

    if not args.spec:
        parser.error("--spec is required to submit a run")

    if not args.endpoint and not args.dry_run:
        parser.error("--endpoint or KFP_ENDPOINT is required")

    if not args.git_sha:
        args.git_sha = resolve_git_sha()
        if args.git_sha == "unknown":
            sys.exit(
                "could not determine the commit: GITHUB_SHA is unset and "
                "`git rev-parse HEAD` failed.\n"
                "Pass --git-sha explicitly. Registering with an unknown "
                "commit leaves the model's provenance untraceable."
            )
        warn_if_dirty()

    md5 = args.dataset_md5 or dataset_md5(Path(args.pointer))

    spec = Path(args.spec)
    if not spec.exists():
        sys.exit(f"{spec} does not exist - compile the pipeline first")

    text = spec.read_text()

    # The compiled spec must name an immutable image. A pipeline that runs a
    # floating tag cannot be reproduced, which defeats recording the dataset
    # hash in the first place.
    if "@sha256:" not in text:
        sys.exit(
            f"{spec} does not reference a digest-pinned image. Compile with "
            "PIPELINE_IMAGE set to a digest - run build-images.yml first."
        )

    compiled_sha = baked_git_sha(text)
    if compiled_sha in (None, "", "unknown"):
        sys.exit(
            f"{spec} was compiled without GIT_SHA, so it would register a "
            "model whose provenance is untraceable.\n"
            "\n"
            "Recompile with:\n"
            "  GIT_SHA=\"$(python3 scripts/submit-run.py --print-git-sha)\" \\\n"
            "  PIPELINE_IMAGE=... python3 pipelines/fraud_detection.py"
        )

    # `git_sha` is NOT passed here. It is a literal in the compiled spec - the
    # run's identity is fixed by whoever compiled it, not by whoever submits.
    arguments = {
        "dataset_md5": md5,
        "n_estimators": args.n_estimators,
    }
    run_name = f"fraud-detection-{args.git_sha[:12]}"

    print(f"spec       {spec}")
    print(f"endpoint   {args.endpoint}")
    print(f"run name   {run_name}")
    for key, value in arguments.items():
        print(f"  {key:16s} {value}")

    if args.dry_run:
        print("\n--dry-run: nothing submitted")
        return 0

    from kfp.client import Client

    client = Client(host=args.endpoint)
    run = client.create_run_from_pipeline_package(
        pipeline_file=str(spec),
        arguments=arguments,
        run_name=run_name,
        experiment_name=args.experiment,
        enable_caching=True,
    )
    print(f"\nsubmitted run {run.run_id}")

    summary = os.getenv("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a") as handle:
            handle.write("### Training run submitted\n\n")
            handle.write(f"- run id: `{run.run_id}`\n")
            handle.write(f"- dataset md5: `{md5}`\n")
            handle.write(f"- commit: `{args.git_sha[:12]}`\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
