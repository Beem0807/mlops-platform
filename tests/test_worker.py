"""The ingestion worker, end to end.

Marked slow: these use moto for SQS and S3 and a real local git repository with
a real DVC remote, because the properties worth proving are about what ends up
committed. Mocking git would test the mocks.

The two that matter most:

  * a duplicate SQS delivery produces no second commit. SQS is at-least-once,
    so this WILL happen in production.
  * a schema-invalid batch is deleted rather than retried. The DLQ should hold
    things that broke, not things that were wrong.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
from pathlib import Path

import pytest

boto3 = pytest.importorskip("boto3")
moto = pytest.importorskip("moto")

pytestmark = pytest.mark.slow

REGION = "ap-south-1"
BUCKET = "nabeem-fraud-detection-datasets"
QUEUE = "fraud-detection-ingestion"


def sh(*args, cwd=None):
    result = subprocess.run(args, cwd=cwd, capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError(f"{' '.join(args)}\n{result.stdout}\n{result.stderr}")
    return result.stdout.strip()


def have(tool):
    return shutil.which(tool) is not None


@pytest.fixture(scope="module")
def origin(tmp_path_factory, sample_frame):
    """A bare repo shaped like mlops-platform, with a local DVC remote."""
    if not (have("git") and have("dvc")):
        pytest.skip("git and dvc are required for the worker integration test")

    root = tmp_path_factory.mktemp("worker")
    work = root / "origin-work"
    raw = work / "applications/fraud-detection/data/raw"
    raw.mkdir(parents=True)

    sh("git", "init", "-q", "-b", "main", str(work))
    sh("git", "config", "user.email", "t@example.invalid", cwd=work)
    sh("git", "config", "user.name", "test", cwd=work)
    sh("dvc", "init", "-q", cwd=work)

    remote = root / "dvc-remote"
    remote.mkdir()
    sh("dvc", "remote", "add", "-d", "local", str(remote), "-q", cwd=work)

    (raw / "ingested.json").write_text("[]\n")
    sh("git", "add", "-A", cwd=work)
    sh("git", "commit", "-qm", "init", cwd=work)

    bare = root / "origin.git"
    sh("git", "clone", "--bare", "-q", str(work), str(bare))
    return bare


@pytest.fixture
def batch_csv(tmp_path, sample_frame):
    path = tmp_path / "batch-001.csv"
    sample_frame.sample(n=3000, random_state=7).to_csv(path, index=False)
    return path


class Args:
    def __init__(self, repo_url):
        self.repo_url = str(repo_url)
        self.dry_run = False


def eb_event(key, size, etag):
    return json.dumps(
        {
            "version": "0",
            "source": "aws.s3",
            "detail-type": "Object Created",
            "detail": {
                "bucket": {"name": BUCKET},
                "object": {"key": key, "size": size, "etag": etag},
            },
        }
    )


@pytest.fixture
def aws(aws_credentials, batch_csv):
    with moto.mock_aws():
        s3 = boto3.client("s3", region_name=REGION)
        s3.create_bucket(
            Bucket=BUCKET, CreateBucketConfiguration={"LocationConstraint": REGION}
        )
        s3.upload_file(str(batch_csv), BUCKET, "raw/batch-001.csv")
        head = s3.head_object(Bucket=BUCKET, Key="raw/batch-001.csv")

        sqs = boto3.client("sqs", region_name=REGION)
        url = sqs.create_queue(QueueName=QUEUE)["QueueUrl"]
        yield {
            "s3": s3,
            "sqs": sqs,
            "queue_url": url,
            "etag": head["ETag"].strip('"'),
            "size": head["ContentLength"],
        }


def receive(aws):
    messages = aws["sqs"].receive_message(QueueUrl=aws["queue_url"], MaxNumberOfMessages=1)
    return messages["Messages"][0]


def head_of(origin, tmp_path):
    check = tmp_path / "check"
    shutil.rmtree(check, ignore_errors=True)
    sh("git", "clone", "-q", str(origin), str(check))
    return sh("git", "rev-parse", "HEAD", cwd=check), check


class TestValidBatch:
    def test_commits_pointer_and_ledger(self, origin, aws, tmp_path, monkeypatch):
        from ingestion import worker

        monkeypatch.setenv("HOME", str(tmp_path / "home"))
        monkeypatch.setenv("TMPDIR", str(tmp_path / "tmp"))
        (tmp_path / "home").mkdir(exist_ok=True)
        (tmp_path / "tmp").mkdir(exist_ok=True)

        aws["sqs"].send_message(
            QueueUrl=aws["queue_url"],
            MessageBody=eb_event("raw/batch-001.csv", aws["size"], aws["etag"]),
        )
        message = receive(aws)
        work = Path(tempfile.mkdtemp())
        assert worker.handle_message(message, Args(origin), aws["s3"], work) is True

        _sha, check = head_of(origin, tmp_path)
        ledger = json.loads(
            (check / "applications/fraud-detection/data/raw/ingested.json").read_text()
        )
        assert len(ledger) == 1
        entry = ledger[0]
        assert entry["etag"] == aws["etag"]
        assert entry["rows"] == 3000
        assert entry["md5"]
        assert (check / "applications/fraud-detection/data/raw/creditcard.csv.dvc").exists()

    def test_commit_message_records_provenance(self, origin, tmp_path):
        _sha, check = head_of(origin, tmp_path)
        body = sh("git", "log", "-1", "--format=%s%n%b", cwd=check)
        assert "ingest batch-001.csv" in body
        assert f"s3://{BUCKET}/raw/batch-001.csv" in body


class TestDuplicateDelivery:
    def test_no_second_commit(self, origin, aws, tmp_path, monkeypatch):
        # SQS is at-least-once. The ledger is the idempotency record, and it
        # is committed to Git rather than held in a database so there is no
        # state to restore if the worker is rescheduled.
        from ingestion import worker

        monkeypatch.setenv("HOME", str(tmp_path / "home2"))
        monkeypatch.setenv("TMPDIR", str(tmp_path / "tmp2"))
        (tmp_path / "home2").mkdir(exist_ok=True)
        (tmp_path / "tmp2").mkdir(exist_ok=True)

        before, _ = head_of(origin, tmp_path)
        aws["sqs"].send_message(
            QueueUrl=aws["queue_url"],
            MessageBody=eb_event("raw/batch-001.csv", aws["size"], aws["etag"]),
        )
        worker.handle_message(
            receive(aws), Args(origin), aws["s3"], Path(tempfile.mkdtemp())
        )
        after, _ = head_of(origin, tmp_path)
        assert before == after


class TestPoisonPills:
    def test_schema_violation_is_deleted_not_retried(self, origin, aws, tmp_path, monkeypatch):
        # A batch that fails the schema will never succeed on retry. Deleting
        # it keeps the DLQ meaningful.
        from ingestion import worker

        monkeypatch.setenv("HOME", str(tmp_path / "home3"))
        monkeypatch.setenv("TMPDIR", str(tmp_path / "tmp3"))
        (tmp_path / "home3").mkdir(exist_ok=True)
        (tmp_path / "tmp3").mkdir(exist_ok=True)

        bad = tmp_path / "bad.csv"
        bad.write_text("Time,V1,Class\n1,2,7\n")
        aws["s3"].upload_file(str(bad), BUCKET, "raw/batch-bad.csv")
        head = aws["s3"].head_object(Bucket=BUCKET, Key="raw/batch-bad.csv")
        aws["sqs"].send_message(
            QueueUrl=aws["queue_url"],
            MessageBody=eb_event(
                "raw/batch-bad.csv", head["ContentLength"], head["ETag"].strip('"')
            ),
        )
        before, _ = head_of(origin, tmp_path)
        assert (
            worker.handle_message(
                receive(aws), Args(origin), aws["s3"], Path(tempfile.mkdtemp())
            )
            is True
        )
        after, _ = head_of(origin, tmp_path)
        assert before == after, "a rejected batch must not produce a commit"

    def test_forged_event_rejected_before_any_s3_call(self, origin, aws, tmp_path):
        from ingestion import worker

        body = eb_event("raw/x.csv", 10, "abc").replace(BUCKET, "attacker-bucket")
        aws["sqs"].send_message(QueueUrl=aws["queue_url"], MessageBody=body)
        assert (
            worker.handle_message(
                receive(aws), Args(origin), aws["s3"], Path(tempfile.mkdtemp())
            )
            is True
        )


class TestLedger:
    def test_corrupt_ledger_refuses_rather_than_resetting(self, tmp_path):
        # Silently resetting it would allow every past batch to be
        # reprocessed.
        from ingestion import worker

        repo = tmp_path / "repo"
        (repo / "applications/fraud-detection/data/raw").mkdir(parents=True)
        (repo / worker.LEDGER_PATH).write_text("{not json")
        with pytest.raises(RuntimeError, match="not valid JSON"):
            worker.read_ledger(repo)

    def test_ledger_must_be_a_list(self, tmp_path):
        from ingestion import worker

        repo = tmp_path / "repo2"
        (repo / "applications/fraud-detection/data/raw").mkdir(parents=True)
        (repo / worker.LEDGER_PATH).write_text('{"a": 1}')
        with pytest.raises(RuntimeError, match="not a list"):
            worker.read_ledger(repo)

    def test_absent_ledger_is_empty_not_an_error(self, tmp_path):
        from ingestion import worker

        repo = tmp_path / "repo3"
        repo.mkdir()
        assert worker.read_ledger(repo) == []


class TestCloneSafety:
    def test_refuses_a_token_with_a_non_https_remote(self, tmp_path):
        # Constructing an authenticated URL from an unexpected scheme could
        # send the token somewhere unintended.
        from ingestion import worker

        with pytest.raises(RuntimeError, match="refusing"):
            worker.clone_repo("git@github.com:owner/repo.git", "ghs_token", tmp_path)


class TestAFailedRunFailsTheJob:
    """A failure has to reach Kubernetes, not just the pod log.

    The loop leaves a failed message on the queue on purpose - SQS redrive is
    the retry mechanism. But it used to go on to `return 0`, so a run that
    ingested nothing was recorded as a SUCCESS. `kube_job_status_failed` stayed
    at zero, which is the series FraudIngestionJobsFailing alerts on, so the
    alert built for exactly this could not fire. The only evidence was a
    traceback in a pod nobody was tailing and, three receives later, a DLQ
    message.

    These test the accounting, not the retry: what Kubernetes is told changed,
    what SQS is told did not.
    """

    def test_a_clean_run_still_succeeds(self):
        from ingestion import worker

        assert worker._exit_code([]) == 0

    def test_any_failure_is_non_zero(self):
        from ingestion import worker

        assert worker._exit_code(["transient"]) == 1
        assert worker._exit_code(["github app credentials"]) == 1

    def test_mixed_failures_are_still_one_failure(self):
        from ingestion import worker

        assert worker._exit_code(["transient", "github app credentials"]) == 1

    def test_both_exit_paths_report_failures(self):
        """The drain exit and the --max-batches exit.

        Two `return` statements leave this loop, and reporting on only one
        would make the exit code depend on which path the run happened to take
        - a queue that emptied versus a queue that hit the batch bound.
        """
        import ast
        import inspect

        from ingestion import worker

        tree = ast.parse(inspect.getsource(worker.main))

        # --check-auth is excluded on purpose, and it is the only exclusion.
        # It returns before the queue is touched, so there is no message
        # outcome to account for and a bare 0 is the honest answer. Every
        # other exit happens after messages may have failed.
        preflight: set[int] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.If) and "check_auth" in ast.dump(node.test):
                preflight = {
                    inner.lineno for inner in ast.walk(node)
                    if isinstance(inner, ast.Return)
                }

        returns = [
            node for node in ast.walk(tree)
            if isinstance(node, ast.Return)
            and node.value is not None
            and node.lineno not in preflight
        ]
        bare_zero = [
            node.lineno for node in returns
            if isinstance(node.value, ast.Constant) and node.value.value == 0
        ]
        assert not bare_zero, (
            f"main() returns a bare 0 at line(s) {bare_zero} (relative to main); "
            "a run whose messages failed would be recorded as a successful Job"
        )
        via_helper = [
            node for node in returns
            if isinstance(node.value, ast.Call)
            and getattr(node.value.func, "id", "") == "_exit_code"
        ]
        assert len(via_helper) >= 2, (
            "expected both the drain exit and the --max-batches exit to go "
            f"through _exit_code; found {len(via_helper)}"
        )

    def test_auth_errors_are_labelled_permanent_not_transient(self):
        """The log line is the diagnosis, so the wording is behaviour.

        "transient failure" sent someone looking for a network fault while a
        wrong installation id burned its three receives into the DLQ.
        """
        import inspect

        from ingestion import worker

        source = inspect.getsource(worker.main)
        assert "except GitHubAuthError:" in source
        assert "PERMANENT failure" in source
