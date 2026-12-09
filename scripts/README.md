# `scripts/`

Eight scripts. None of them is part of the application — the pipeline steps live
in [`applications/fraud-detection/src/`](../applications/fraud-detection/src/).
These are the things CI calls, plus the ones you run by hand when setting the
platform up or exercising it.

Every script carries a module docstring explaining *why* it exists rather than
what it does line by line. This file is the index: what each one is for, who
calls it, and what it needs to run.

| Script | Purpose | Called by | Needs |
|---|---|---|---|
| [`verify.py`](verify.py) | 23 repo invariants that nothing else checks | `ci.yml`, and by hand before pushing | python3, `pyyaml`; network for two checks |
| [`pin-images.py`](pin-images.py) | Rewrite and read back image digest pins | `build-images.yml`, `train.yml`, `pipeline.yml` | python3 only |
| [`image-source-sha.py`](image-source-sha.py) | Read the commit an ECR image was built from, out of the image | `train.yml` | `aws` CLI + credentials |
| [`submit-run.py`](submit-run.py) | Submit a KFP run for the committed dataset version | `train.yml` | KFP SDK, cluster reachable |
| [`upload-pipeline.py`](upload-pipeline.py) | Register the compiled DAG as a KFP pipeline version | `pipeline.yml` | KFP SDK, cluster reachable |
| [`seed-dataset.sh`](seed-dataset.sh) | Load the DVC remote with a dataset version, once | by hand, at setup | `curl`, `dvc`, `aws` + credentials |
| [`drift-fixture.py`](drift-fixture.py) | Produce a perturbed batch to exercise ingestion or serving | by hand, to drive a demo | `pandas`; `requests` for `--predict-url` |
| [`check-schedulable.py`](check-schedulable.py) | Prove every deployed workload can actually be scheduled | by hand, after a chart bump | `helm`, `kubectl`, network |

---

## `verify.py`

The one to run before pushing. Each check guards a failure that is **silent** —
a pin file git would quietly refuse to commit, a template flag whose absence
renders `{{ .values.x }}` as literal text, an InferenceService annotation whose
absence publishes an unauthenticated endpoint. A linter finds unused imports;
these find things that cost a deployment.

```bash
python3 scripts/verify.py                    # everything
python3 scripts/verify.py --list             # what it would check
python3 scripts/verify.py --only logger_store,public_ingress
python3 scripts/verify.py --json
```

`--only` takes substrings of check names, repeated or comma-separated. Two
checks reach the network (the Kubeflow overlay render and the chart comparison)
and `skip` rather than fail when it is unavailable, so a laptop without
connectivity still gets useful output.

The invariants are tabulated in [`.github/CI.md`](../.github/CI.md) with the
failure each one prevents.

## `pin-images.py`

Images are referenced by digest, never by tag — a tag can be repointed at
different bytes, a digest cannot. This is the only thing that writes those
references, and it finds them by pattern rather than by line number, so adding
a manifest that uses an image needs no edit here.

```bash
# CI, after pushing
scripts/pin-images.py --pipeline <digest> --source-sha $GITHUB_SHA

scripts/pin-images.py --print pipeline        # read a pin back
scripts/pin-images.py --print-source-sha      # the commit that image was built from
scripts/pin-images.py --print-inputs pipeline # paths that go into that image
scripts/pin-images.py --check                 # exit 1 on any unpinned reference
```

`--check` exists because of the pattern matching: a manifest whose reference the
patterns do not match would keep a stale pin silently. `--print` is how
`train.yml` discovers which image to compile the DAG against, so the pipeline
runs the image that was published rather than one the job rebuilt.

## `image-source-sha.py`

Provenance, read out of the artifact instead of out of git.

```bash
scripts/image-source-sha.py <account>.dkr.ecr.<region>.amazonaws.com/fraud-detection-pipeline@sha256:...
```

`pipeline.Dockerfile` bakes `IMAGE_SOURCE_SHA` in at build time, and this reads
it back without pulling the image — ECR serves the manifest, the manifest names
the config blob, the blob holds the environment.

`pipelines/image-source-sha.txt` records the same value in git, which makes the
pin reviewable in a diff but can be edited, reverted or left behind by a partial
commit. The baked value cannot be stale with respect to the artifact, so
`train.yml` reads both and treats disagreement as a failure rather than picking
a winner.

## `submit-run.py`

Starts one training run against the dataset version currently committed.

```bash
scripts/submit-run.py --spec pipeline.yaml --endpoint http://localhost:8888
```

The dataset is identified by the content hash in the `.dvc` pointer, so the run
records which **bytes** it trained on rather than a branch that may have moved
by the time the pipeline starts. Flags: `--pointer`, `--dataset-md5`,
`--git-sha`, `--n-estimators`, `--experiment`.

It is a file rather than Python embedded in the workflow for a reason worth
knowing: a heredoc inside a YAML block scalar arrives indented, and Python
rejects it with an `IndentationError` pointing at a generated file instead of
the workflow.

## `upload-pipeline.py`

Registers the DAG so the KFP UI has something to click. Starts no run.

```bash
scripts/upload-pipeline.py --spec pipeline.yaml --endpoint http://localhost:8888
```

`train.yml` submits runs with the spec **inline**, which keeps each run
self-contained and reproducible but registers nothing — so without this the
Pipelines list stays empty. Versions are named `<commit>-<image digest>`,
because either half can change independently and the UI should show which
combination you are about to run.

## `seed-dataset.sh`

Run **once** per dataset version, by someone with bucket credentials.

```bash
scripts/seed-dataset.sh
```

```
curl the CSV  ->  verify its md5  ->  load the DVC cache  ->  push to S3
```

Both the URL and the expected md5 come from the committed `.dvc` pointer, so the
script has no dataset facts baked into it. After it succeeds, everyone gets the
data with a plain `dvc pull` and the release domain is never contacted again.

Not `aws s3 cp`: a DVC remote is content-addressed, keyed by hash
(`files/md5/<2 chars>/<remainder>`) rather than by filename. Copying the CSV to
`s3://.../creditcard.csv` puts the bytes somewhere DVC will never look, and
`dvc pull` still fails.

## `drift-fixture.py`

Perturbs **real** rows rather than synthesising transactions, because the
feature-label relationships then come from the dataset instead of being
invented. A generator built the other way had a Bayes-optimal ceiling of
AUC 0.655 — its metrics described the generator, not the model.

Two uses, and they exercise opposite halves of the platform:

```bash
# ingestion -> EventBridge -> SQS -> KEDA -> worker -> commit -> train.yml
scripts/drift-fixture.py --mode amount --out /tmp/batch-002.csv
aws s3 cp /tmp/batch-002.csv s3://nabeem-fraud-detection-datasets/raw/batch-002.csv

# serving -> payload logs -> drift exporter -> alert
scripts/drift-fixture.py --mode amount \
  --predict-url https://<isvc>/v1/models/fraud-detection:predict
```

Shifts: `amount` (the one interpretable feature, and what
`FraudTransactionAmountDrift` alerts on), `pca` (looks like an upstream
feature-engineering change), `rate` (class balance — which does show as input
drift, because fraud rows occupy different regions of feature space), `none`.
Also `--strength`, `--rows`, `--seed`, `--source`, `--batch`, `--timeout`.

Needs `pandas`, which is not a dependency of anything else here:

```bash
python3 -m venv .venv && .venv/bin/pip install pandas requests
```

## `check-schedulable.py`

```bash
helm pull --untar <each chart> -d /tmp/charts
python3 scripts/check-schedulable.py /tmp/charts
```

Both node pools are tainted — `app=core` on the core group, `app=workload` on
the Karpenter pool — so a pod tolerating neither is not short of capacity, it is
permanently unschedulable, and nothing scales to fix it. The failure is silent
in the way that matters: every manifest renders, every Application syncs, and
`kubectl get pods` shows `Pending` with no event about resources, which reads as
a cluster that is too small.

Separate from `verify.py` because it needs `helm template` against five remote
chart repositories and a `kubectl kustomize` of a remote base. `verify.py` is
meant to finish in seconds on a laptop.
