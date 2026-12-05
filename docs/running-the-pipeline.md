# Running the training pipeline

Nothing here starts a training run except a **new dataset**. A code change
builds images; a DAG change registers a pipeline version; neither trains. Which
workflow does what, and why the triggers are shaped that way, is
[.github/CI.md](../.github/CI.md) — this page is about starting a run on purpose.

There are three ways, differing in what resolves the two values that identify a
run — which dataset, and which code:

| | Dataset | Commit | Image freshness |
|---|---|---|---|
| Dispatch `train.yml` | from the `.dvc` pointer in that commit | `GITHUB_SHA` | **checked** |
| `submit-run.py` from a checkout | from the pointer in your working tree | from your checkout | not checked |
| Kubeflow UI | prefilled, editable | fixed in the spec | not checked |

Only the first verifies that the pinned image actually contains the code the run
will be tagged with. Use it unless you need something it cannot reach.

## 1. Dispatch `train.yml`

```bash
gh workflow run train.yml --ref main
gh workflow run train.yml --ref main -f n_estimators=400
```

This is the only path that checks the pinned image is current. Before
submitting, it compares the commit `build-images.yml` recorded as the image's
source against the commit the run will be tagged with, and refuses if any
pipeline input changed between them:

```
ERROR: the pinned pipeline image does not contain this commit's code
  Image built from : a1b2c3d4e5f6
  This run tags    : 9f8e7d6c5b4a
```

That is the failure worth preventing. Without it, dispatching before
`build-images.yml` finishes trains the *old* code and records the *new* commit
in MLflow — a green run whose lineage is wrong, and nothing downstream can
detect it.

So: wait for `build-images.yml` to finish and push its pin commit, then
dispatch against that commit.

### Where that commit comes from

Two places record it, and they are not equally trustworthy:

| Source | What it is | Weakness |
|---|---|---|
| `IMAGE_SOURCE_SHA` in the image | baked in by `--build-arg` at build time | needs a registry read |
| `pipelines/image-source-sha.txt` | a record in git | editable; can go stale |

The guard prefers the baked value, because it travels with the artifact and
cannot be stale with respect to it. The file is kept because it makes the pin
reviewable in a diff. **If the two disagree, the step fails** rather than
picking a winner — a disagreement means the committed pin was not written by
the build that produced the image, which is the same class of problem the
guard exists to catch.

`scripts/image-source-sha.py` reads it back without pulling the image: ECR
serves the manifest, the manifest names the config blob, the blob holds the
environment. It needs the `aws` CLI and nothing beyond the standard library.

Both shas are then recorded on the MLflow run:

| Tag | Meaning |
|---|---|
| `git_sha` | the commit the spec was compiled from |
| `image_source_sha` | the commit the code that ran was built from |
| `lineage_consistent` | whether they agree (`unknown` counts as agreement — it is an absence, not a conflict) |

So even a run submitted from the Kubeflow UI, which runs none of the gates,
records what actually executed rather than only what someone typed.

## 2. `submit-run.py` from a checkout

Reaches `max_depth` and `seed`, which `train.yml` does not pass.

```bash
kubectl -n kubeflow port-forward svc/ml-pipeline 8888:8888

git checkout main && git pull
PIPELINE_IMAGE="$(python3 scripts/pin-images.py --print pipeline)" \
PIPELINE_OUT=/tmp/fd.yaml python3 pipelines/fraud_detection.py

python3 scripts/submit-run.py --spec /tmp/fd.yaml --endpoint http://localhost:8888
```

Nothing needs typing. The dataset hash comes from the `.dvc` pointer in your
checkout and the commit from `git rev-parse HEAD`. `--dry-run` resolves
everything and prints it without contacting Kubeflow.

Two things it tells you rather than hides:

- **Uncommitted changes** produce a warning. The spec was compiled from your
  working tree, so the recorded commit does not describe what will run.
- **Outside its own repository** it refuses instead of guessing. Run from a
  directory that is not a repository but sits inside one — this repo vendored
  into a monorepo, `scripts/` copied elsewhere — and plain `git rev-parse HEAD`
  answers with the *ancestor* repository's commit. A plausible sha pointing at
  unrelated code is worse than no sha, so it returns `unknown`, and `unknown`
  is refused.

It does **not** check that the pinned image is current. Compile from a pin you
just pulled.

## 3. The Kubeflow UI

**Pipelines → `fraud-detection-training`** is registered by CI, so there is
nothing to upload. Pick a version, then **+ Create run**.

Versions are named `<commit>-<image digest>`, because a version is a *pair* and
either half moves on its own:

| What changed | Registered by | Produces |
|---|---|---|
| the DAG | `pipeline.yml` on a `pipelines/fraud_detection.py` push | a version with the new commit, same digest |
| the image | `build-images.yml` after a **pipeline-image** rebuild | a version with the same commit, new digest |

Both halves re-register, so the newest version always names the current image.
Without the second one, a UI-created run would silently keep using the image
from before the last rebuild. The full commit and image reference are in each
version's description.

One thing to be clear about: `train.yml` does **not** run the registered
version. It compiles and submits inline, so a CI run is self-contained and
reproducible from its own record. The registered pipeline exists for humans
creating runs from the UI. They are built from the same file at the same
commit, but they are two paths, not one.

Then **+ Create run**, experiment `fraud-detection`. **The form arrives filled
in** — nothing needs typing:

| Field | Comes from |
|---|---|
| `dataset_md5` | the `.dvc` pointer at the commit that registered this version |
| `n_estimators` / `max_depth` / `seed` | the pipeline's own defaults — change these |

Four fields, all of them genuinely **inputs** — things a run legitimately
varies. Three things that look like they should be fields are deliberately
not:

| Absent | Why |
|---|---|
| image | identity — a literal in all six container specs |
| `git_sha` | identity — a literal in the train step's arguments |
| `tracking_uri` | configuration — pipeline pods have no default-deny egress, so an editable field let a UI run point training at any reachable URL |

`MLFLOW_TRACKING_URI` overrides the last one at compile time, for a different
cluster. Its default is derived rather than invented: `releaseName` from
`gitops/mlflow/mlflow.yaml`, the Application's destination namespace, and the
chart's `service.port`. A test asserts the three still agree, because renaming
the Helm release would otherwise break training silently.

### Why the commit is not editable

Compile time fixes *what runs*; parameters supply *what it runs on*. The image
always worked that way — it is a literal in all six container specs. `git_sha`
is now the same: a literal in the train step's arguments, fixed by whoever
compiled the spec.

It used to be a parameter, which was wrong twice over. For CI it was
redundant — `train.yml` compiles and submits in one job from one `GITHUB_SHA`,
so the value passed always equalled the default. For the UI it was worse than
redundant: an editable text box for the one tag whose entire purpose is being
trustworthy, so anyone could tag a model with any commit they liked.

`dataset_md5` stays a parameter because varying it is a real use case — one
registered version can train a different dataset. The commit cannot vary
independently of the compile, so it is not a parameter.

A spec cannot normally be compiled without `GIT_SHA` at all — that is refused
outright, which is the only gate that costs nothing. Four gates in total, in
the order they are reached:

| Gate | Refuses at | Already spent |
|---|---|---|
| `fraud_detection.py` | **compile** | nothing |
| `upload-pipeline.py` | registration | nothing |
| `submit-run.py` | submission | nothing |
| `train.py` | start of `train-model`, in under a second | `fetch` (a full dataset download), `validate`, `preprocess` |

That last row is why the compile-time gate matters: `train-model` is the
fourth step, so a refusal there is correct but has already cost three. None of
the lower gates can be reached in practice — they are backstops for a spec
compiled with `ALLOW_UNKNOWN_LINEAGE=1`, which exists for syntax checks and
which no workflow sets.

Keeping the dataset default current is why all three workflows re-register:
`train.yml` on a new dataset, `build-images.yml` on a pipeline-image rebuild,
`pipeline.yml` on a DAG change.

An **ingestion or monitoring** rebuild does not re-register. Their digests go
into gitops manifests that ArgoCD reads; the compiled spec names only the
pipeline image, so a new version would be identical to the previous one and
the version list would stop meaning anything. The exception is
`src/common/**`, which is an input to all three — a change there rebuilds the
pipeline image too, so it re-registers correctly. `train.yml` registers *before* it submits — if the submit
fails, the UI is where you retry by hand, and that is exactly when it must not
be offering the previous dataset.

**Or clone a run**: Experiments → a run → **Clone run**. Parameters arrive
prefilled from that run, which is the quickest route to a hyperparameter sweep.

### Two things that surprise people here

**Identical parameters produce a failing run, not a no-op.** `validate`,
`preprocess` and `train` are cached, so they skip and no new model version is
registered — but `publish-model` is not cached, re-runs, reads the reused
lineage pointing at the already-published version, and exits 1 on the
immutability guard. Change `max_depth` or `seed` so training actually executes.

**Pick the newest version.** An older version's digest is frozen at the point
it was registered, so running one deliberately runs that older image. That is
useful for reproducing a past result and a trap otherwise — the version list is
ordered newest first, and the description names the image.

## Reaching the cluster at all

Both services are ClusterIP with no ingress — the same reason `train.yml` needs
self-hosted runners:

```bash
kubectl -n kubeflow get svc ml-pipeline-ui       # confirm the port
kubectl -n kubeflow port-forward svc/ml-pipeline-ui 3000:80
kubectl -n kubeflow port-forward svc/ml-pipeline 8888:8888
```

## Why the commit is recorded at all

`dataset_md5` answers *which bytes*. Nothing else answers *which code*, and the
same bytes trained through different preprocessing give a different model.

It becomes load-bearing in one place: the `FraudDatasetDrift` alert fires when
most features drift at once, which is more often an upstream feature-
engineering change than a real shift in traffic. The alert tells an operator to
compare current preprocessing against the serving model's `image_source_sha`
— preprocessing ships inside the image, so that is the commit whose code
actually ran. Without a usable commit you cannot distinguish "the world
changed" from "we shipped a change", and those have opposite responses.

That is why `unknown` is refused rather than merely discouraged, and why
`train.yml` proves the image matches the commit instead of assuming it.

A local experiment that genuinely has no commit can pass
`--allow-unknown-lineage` to `train.py`, or `--no-mlflow` to skip registration
entirely.
