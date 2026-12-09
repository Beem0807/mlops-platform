"""Turn a dataset upload into a reviewable commit.

The flow this implements, end to end:

    someone uploads s3://nabeem-fraud-detection-datasets/raw/batch-NNN.csv
      -> EventBridge rule matches the raw/ prefix
      -> message lands on the fraud-detection-ingestion queue
      -> THIS WORKER:
           downloads the object
           validates it against common.schema
           records it as a new DVC version and pushes the content
           rewrites the .dvc pointer and the ingestion ledger
           commits and pushes to Git
      -> the commit changes data/raw/*.dvc
      -> CI sees that path change and starts a Kubeflow Pipelines run

The last two steps are the point. Nothing here triggers training directly; it
produces a commit, and the commit is what triggers training. That means every
model can be traced to a diff a human can read, and a bad batch can be reverted
with `git revert` rather than by remembering which pipeline run to re-run.

Failure handling leans on the queue rather than reimplementing it:

  RejectedEvent      - will never succeed. Deleted immediately, so it does not
                       burn three receives on its way to the DLQ.
  anything else      - left on the queue. The visibility timeout returns it,
                       and the redrive policy (maxReceiveCount 3, set in
                       gitops/crossplane/sqs-queues.yaml) moves it to
                       fraud-detection-ingestion-dlq after the third failure.

Idempotency comes from the ledger committed at data/raw/ingested.json. SQS is
at-least-once, so a batch WILL occasionally arrive twice; the ledger is checked
before any work and is the same artifact a reviewer reads to see what has been
ingested. Keeping the record in Git rather than in a database means there is no
state to restore if the worker is rescheduled.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import boto3
import pandas as pd
import yaml
from botocore.exceptions import ClientError

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ingestion.events import RejectedEvent, UploadEvent, parse  # noqa: E402
from ingestion.github_auth import GitHubAuthError, resolve_token  # noqa: E402
from preprocessing.validate import validate  # noqa: E402

LOG = logging.getLogger("ingestion")

QUEUE_NAME = "fraud-detection-ingestion"
DATASET_BUCKET = "nabeem-fraud-detection-datasets"

# Paths inside the checked-out repository.
POINTER_PATH = Path("applications/fraud-detection/data/raw/creditcard.csv.dvc")
LEDGER_PATH = Path("applications/fraud-detection/data/raw/ingested.json")
DATASET_PATH = Path("applications/fraud-detection/data/raw/creditcard.csv")

# Long polling. Without this the worker spins on empty receives and bills a
# request per iteration.
WAIT_SECONDS = 20
VISIBILITY_SECONDS = 900


def git(*args: str, cwd: Path, check: bool = True) -> str:
    result = subprocess.run(
        ["git", *args], cwd=cwd, capture_output=True, text=True, check=False
    )
    if check and result.returncode != 0:
        raise RuntimeError(
            f"git {' '.join(args)} failed ({result.returncode}): {result.stderr.strip()}"
        )
    return result.stdout.strip()


def dvc(*args: str, cwd: Path) -> str:
    result = subprocess.run(
        ["dvc", *args], cwd=cwd, capture_output=True, text=True, check=False
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"dvc {' '.join(args)} failed ({result.returncode}): {result.stderr.strip()}"
        )
    return result.stdout.strip()


def clone_repo(repo_url: str, token: str | None, workdir: Path) -> Path:
    """Shallow-clone the repository the pointer lives in.

    The token is injected into the remote URL at clone time and never written
    to disk: a shallow clone has no reflog to leak it into, and the URL is not
    persisted anywhere this process writes. It is still kept out of logs by
    never formatting the authenticated URL into a message.
    """
    target = workdir / "repo"
    url = repo_url
    if token:
        if not repo_url.startswith("https://"):
            raise RuntimeError(
                "a token was supplied but the repo URL is not https - refusing "
                "to construct an authenticated URL from an unexpected scheme"
            )
        url = repo_url.replace("https://", f"https://x-access-token:{token}@", 1)

    # --depth=1: the worker only needs to write a commit on top of the tip.
    result = subprocess.run(
        ["git", "clone", "--depth=1", url, str(target)],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        # Scrub, because git echoes the remote URL - with the token in it - on
        # failure.
        message = result.stderr.replace(token, "***") if token else result.stderr
        raise RuntimeError(f"clone failed ({result.returncode}): {message.strip()}")

    git("config", "user.email", "mlops-ingestion@users.noreply.github.com", cwd=target)
    git("config", "user.name", "mlops-ingestion", cwd=target)
    return target


def read_ledger(repo: Path) -> list[dict]:
    path = repo / LEDGER_PATH
    if not path.exists():
        return []
    try:
        entries = json.loads(path.read_text())
    except json.JSONDecodeError as exc:
        # Refuse rather than overwrite: a corrupt ledger means the idempotency
        # record is unreliable, and silently resetting it would allow every
        # past batch to be reprocessed.
        raise RuntimeError(f"ledger at {LEDGER_PATH} is not valid JSON: {exc}") from exc
    if not isinstance(entries, list):
        raise RuntimeError(f"ledger at {LEDGER_PATH} is not a list")
    return entries


def download(s3, event: UploadEvent, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        s3.download_file(event.bucket, event.key, str(dest))
    except ClientError as exc:
        code = exc.response.get("Error", {}).get("Code")
        if code in {"404", "NoSuchKey"}:
            # Uploaded then deleted before the worker got to it. Retrying
            # cannot help, so this is a rejection rather than a failure.
            raise RejectedEvent(f"s3://{event.bucket}/{event.key} no longer exists")
        raise


def process(event: UploadEvent, repo: Path, s3, args) -> dict:
    """Validate a batch, register it with DVC, and commit the pointer.

    Returns the ledger entry. Raises RejectedEvent for data that can never be
    accepted, and anything else for transient problems.
    """
    ledger = read_ledger(repo)
    if any(entry.get("batch_id") == event.batch_id for entry in ledger):
        LOG.info("batch %s already in the ledger - duplicate delivery", event.batch_id)
        return {}

    target = repo / DATASET_PATH
    download(s3, event, target)

    frame = pd.read_csv(target)
    errors, warnings, facts = validate(frame, reference=False)
    for warning in warnings:
        LOG.warning("validation: %s", warning)
    if errors:
        # A batch that fails the schema is not a transient problem. Deleting it
        # rather than retrying keeps the DLQ meaningful - it should hold things
        # that broke, not things that were wrong.
        raise RejectedEvent("; ".join(errors))

    LOG.info(
        "validated %s: %d rows, %d positives (%.4f%%)",
        event.key,
        facts["rows"],
        facts["positives"],
        facts["fraud_rate"] * 100,
    )

    # Record the new content as the dataset version. `dvc add` rather than
    # `import-url`: the authoritative location for an ingested batch is the DVC
    # remote, not a URL, and the ledger below is what records its provenance.
    dvc("add", str(DATASET_PATH), cwd=repo)
    dvc("push", str(POINTER_PATH), cwd=repo)

    pointer = yaml.safe_load((repo / POINTER_PATH).read_text())
    out = pointer["outs"][0]

    entry = {
        "batch_id": event.batch_id,
        "source": f"s3://{event.bucket}/{event.key}",
        "etag": event.etag,
        "bytes": event.size,
        "rows": facts["rows"],
        "positives": facts["positives"],
        "fraud_rate": facts["fraud_rate"],
        "md5": out["md5"],
        "ingested_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    ledger.append(entry)
    (repo / LEDGER_PATH).write_text(json.dumps(ledger, indent=2) + "\n")

    git("add", str(POINTER_PATH), str(LEDGER_PATH), cwd=repo)
    if not git("status", "--porcelain", cwd=repo):
        # Byte-identical re-upload under a new key. The ledger entry is still
        # worth having, but there is nothing to commit.
        LOG.info("no pointer change - content identical to the current version")
        return entry

    message = (
        f"data: ingest {Path(event.key).name}\n\n"
        f"{facts['rows']} rows, {facts['positives']} positives "
        f"({facts['fraud_rate']:.4%})\n"
        f"source: s3://{event.bucket}/{event.key}\n"
        f"etag:   {event.etag}\n"
        f"md5:    {out['md5']}\n"
    )
    git("commit", "-m", message, cwd=repo)

    if args.dry_run:
        LOG.warning("--dry-run: commit created but not pushed")
        return entry

    git("push", "origin", "HEAD", cwd=repo)
    LOG.info("pushed commit %s", git("rev-parse", "--short", "HEAD", cwd=repo))
    return entry


def handle_message(message: dict, args, s3, workdir: Path) -> bool:
    """Return True if the message should be deleted from the queue."""
    try:
        event = parse(message["Body"])
    except RejectedEvent as exc:
        LOG.warning("rejecting message: %s", exc)
        return True

    LOG.info("processing %s (%d bytes)", event.key, event.size)
    # Minted per Job, not read from a Secret. See ingestion/github_auth.py for
    # why: an installation token lives 60 minutes and cannot be extended, so a
    # cached one can be dead by the time a Job picks it up.
    repo = clone_repo(args.repo_url, resolve_token(), workdir)
    try:
        process(event, repo, s3, args)
    except RejectedEvent as exc:
        LOG.error("rejecting %s: %s", event.key, exc)
        return True
    finally:
        shutil.rmtree(repo, ignore_errors=True)
    return True


def _exit_code(failures: list[str]) -> int:
    """Non-zero when any message failed, and the reason it has to be.

    The loop below deliberately leaves a failed message on the queue - SQS
    redrive is the retry mechanism and it is the right one. But the Job used to
    go on to `return 0`, so Kubernetes recorded a SUCCESS for a run that
    ingested nothing. `kube_job_status_failed` stayed at zero, which is the
    series FraudIngestionJobsFailing alerts on, so the alert built for exactly
    this could not fire. The only evidence was a traceback in a pod log and,
    three receives later, a message in the DLQ.

    A non-zero exit makes the Job fail, which is what the alert watches. The
    message still stays queued; this changes what Kubernetes is told, not what
    SQS is told.
    """
    if not failures:
        return 0
    LOG.error(
        "%d message(s) failed (%s) - exiting non-zero so the Job is recorded as "
        "failed and FraudIngestionJobsFailing can fire",
        len(failures),
        ", ".join(sorted(set(failures))),
    )
    return 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--repo-url",
        default=os.getenv("REPO_URL", "https://github.com/Beem0807/mlops-platform.git"),
    )
    parser.add_argument("--queue-name", default=os.getenv("QUEUE_NAME", QUEUE_NAME))
    parser.add_argument("--region", default=os.getenv("AWS_REGION"))
    parser.add_argument(
        "--drain",
        action="store_true",
        help=(
            "Process everything queued, then exit. The CronJob mode - new "
            "datasets arrive rarely, so a long-lived Deployment would idle for "
            "days holding a pod slot."
        ),
    )
    parser.add_argument(
        "--max-batches",
        type=int,
        default=20,
        help=(
            "Safety bound on a --drain run. Without it a producer in a loop "
            "would keep one CronJob pod alive indefinitely, and the next "
            "scheduled run would overlap it."
        ),
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Do everything except push the commit.",
    )
    parser.add_argument(
        "--check-auth",
        action="store_true",
        help=(
            "Mint an installation token and exit. Touches no queue and no "
            "repository. Run this after setting the App secret, rather than "
            "finding out when a dataset arrives weeks later."
        ),
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)-7s %(message)s"
    )

    # ── Before touching AWS ─────────────────────────────────────────────────
    #
    # The credential is the one input to this worker that nothing else
    # validates. It is not in Git, so scripts/verify.py cannot see it; it is
    # numeric, so a Terraform `validation` block cannot tell a truncated
    # installation id from a whole one - 18514880 is as valid-looking as
    # 185148801, and that single dropped digit is a real bug this platform
    # shipped. Nothing noticed until a dataset arrived, because this code path
    # runs only when one does.
    #
    # So the check is available on demand, to be run where the secret is set
    # rather than where it is first used:
    #
    #   kubectl run auth-check --rm -it --restart=Never -n mlops-system \
    #     --image=<ingestion image> --serviceaccount=mlops-pipeline \
    #     --env=... -- --check-auth
    #
    # See docs/deployment.md.
    if args.check_auth:
        token = resolve_token()
        if token is None:
            LOG.error(
                "no App credentials configured: set GITHUB_APP_ID, "
                "GITHUB_APP_INSTALLATION_ID and GITHUB_APP_PRIVATE_KEY_FILE"
            )
            return 1
        # Deliberately prints no part of the token, not even a prefix - a
        # length is enough to distinguish "minted" from "empty string".
        LOG.info("minted an installation token (%d chars) - credentials work", len(token))
        return 0

    session = boto3.Session(region_name=args.region)
    sqs = session.client("sqs")
    s3 = session.client("s3")
    queue_url = sqs.get_queue_url(QueueName=args.queue_name)["QueueUrl"]
    LOG.info("polling %s", queue_url)

    handled = 0
    failures: list[str] = []
    while True:
        received = sqs.receive_message(
            QueueUrl=queue_url,
            MaxNumberOfMessages=1,
            WaitTimeSeconds=WAIT_SECONDS,
            VisibilityTimeout=VISIBILITY_SECONDS,
        )
        messages = received.get("Messages", [])
        if not messages:
            if args.drain:
                # An empty long-poll means the queue really is empty, not that
                # the timing was unlucky: SQS held the connection for
                # WAIT_SECONDS waiting for anything to arrive.
                LOG.info("queue empty after %d batch(es) - exiting", handled)
                return _exit_code(failures)
            continue

        for message in messages:
            workdir = Path(tempfile.mkdtemp(prefix="ingest-"))
            try:
                if handle_message(message, args, s3, workdir):
                    sqs.delete_message(
                        QueueUrl=queue_url, ReceiptHandle=message["ReceiptHandle"]
                    )
            except GitHubAuthError:
                # Not transient, and saying so matters. A wrong installation id
                # or a bad key fails identically on every retry, so the honest
                # description is "misconfigured", not "try again". Labelling it
                # transient sent someone looking for a network fault while the
                # message burned its three receives into the DLQ - 45 minutes
                # of apparent retrying at the 900s visibility timeout.
                failures.append("github app credentials")
                LOG.exception("PERMANENT failure - the App credentials are wrong")
            except Exception:
                # Left on the queue on purpose. The visibility timeout returns
                # it and the redrive policy sends it to the DLQ on the third
                # failure.
                failures.append("transient")
                LOG.exception("transient failure - leaving the message queued")
            finally:
                shutil.rmtree(workdir, ignore_errors=True)
            handled += 1

        if args.drain and handled >= args.max_batches:
            # Exit rather than keep going. Whatever is still queued is picked
            # up by the next scheduled run, and the pod does not outlive its
            # schedule window.
            LOG.warning(
                "stopping after %d batches (--max-batches) - more may be queued",
                handled,
            )
            # The same accounting as the drain exit above. Hitting the batch
            # bound is not itself a failure, but a failure that happened before
            # hitting it still has to be reported - otherwise the exit code
            # depends on which of the two paths the loop happened to leave by.
            return _exit_code(failures)


if __name__ == "__main__":
    raise SystemExit(main())
