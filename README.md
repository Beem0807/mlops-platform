# MLOps Platform

An end-to-end MLOps platform built **on top of**
[eks-gitops-platform](https://github.com/Beem0807/eks-gitops-platform), using a
fraud detection model as the demonstration application.

This repository is a **platform consumer**. It installs no cluster, no
Crossplane, no ARC controller, and no observability stack — it consumes those
from the EKS platform and would not reconcile without them. What belongs to
which repository, and the compatibility assumptions that depend on it, are in
[docs/compatibility.md](docs/compatibility.md).

> **Build status: Phase 1 of 4.** This repository is under active construction.
> The table at the bottom of this file states exactly what is implemented and
> what is not. Nothing here has been deployed to a cluster.

---

## Stack

| Layer | Technology | Owned by |
|-------|-----------|----------|
| Kubernetes | EKS 1.34 | EKS platform |
| GitOps | ArgoCD | EKS platform |
| AWS provisioning | Crossplane AWS providers | EKS platform (claims here) |
| CI | GitHub Actions | This repo |
| CI runners | ARC `platform-runners` | EKS platform |
| Pipeline orchestration | Kubeflow Pipelines 2.18.0 (standalone) | This repo |
| Experiment tracking + registry | MLflow 3.16.0 (community chart, image pinned by digest) | This repo |
| KFP metadata database | MySQL (bundled with KFP, upstream default) | This repo |
| MLflow backend store | PostgreSQL | This repo |
| Dataset versioning | DVC, S3 remote | This repo |
| Object storage | S3 | Crossplane claims here |
| Model serving | KServe (RawDeployment) | This repo |
| Model monitoring | Evidently | This repo |
| Metrics / dashboards / logs / alerts | Prometheus, Thanos, Grafana, Loki, Alertmanager | EKS platform |

Deliberately **not** used: Airflow, ZenML, or any second orchestrator; Knative
and Istio (KServe runs in `RawDeployment` mode); a second ingress controller;
a second observability stack.

---

## Architecture

```mermaid
flowchart TB
  subgraph aws["AWS"]
    s3d[("S3<br/>datasets")]
    s3a[("S3<br/>artifacts")]
    ecr[("ECR<br/>3 repositories")]
    eb["EventBridge"]
    sqs["SQS + DLQ"]
  end

  subgraph plat["EKS platform - not owned here"]
    argo["ArgoCD"]
    xp["Crossplane<br/>AWS providers"]
    keda["KEDA"]
    arc["ARC<br/>platform-runners"]
    obs["Prometheus / Thanos<br/>Grafana / Alertmanager"]
    alb["ALB Controller<br/>ExternalDNS / ACM"]
  end

  subgraph mlops["kubeflow + mlops-system + mlops"]
    job["Ingestion Job<br/>validate, DVC, commit"]
    kfp["Kubeflow Pipelines"]
    pg[("PostgreSQL")]
    mlf["MLflow<br/>tracking + registry"]
    ks["KServe<br/>InferenceService"]
    exp["Drift exporter<br/>Evidently + /metrics"]
  end

  git["Git<br/>this repository"]
  gha["GitHub Actions<br/>on platform-runners"]

  s3d -->|Object Created, raw/| eb --> sqs
  sqs -.->|queue depth| keda
  keda -->|creates Job, scales 0 to 1| job
  job -->|dvc push| s3d
  job -->|commit .dvc pointer| git
  git -->|path filter on data/raw/*.dvc| gha
  gha -->|submit run| kfp
  gha -->|build, push, pin digests| ecr
  kfp --> mlf
  kfp -->|reference data| s3a
  mlf -->|backend store| pg
  mlf -->|artifact store| s3a
  s3a -->|model artifacts| ks
  ks -->|payload logger<br/>batched parquet| s3a
  s3a -->|reference + observations| exp --> obs
  argo -.->|reconciles| mlops
  xp -.->|provisions| aws
  alb -.->|ingress| ks
```

The arrow that matters most is the one that **is not there**: nothing goes from
the ingestion Job to Kubeflow Pipelines. The Job ends by pushing a commit, and
CI reacts to the commit. See [The ML lifecycle](#the-ml-lifecycle) below.

### The ML lifecycle

```mermaid
sequenceDiagram
  participant U as Data producer
  participant S3 as S3 datasets
  participant Q as EventBridge + SQS
  participant KE as KEDA
  participant W as Ingestion Job
  participant G as Git
  participant CI as GitHub Actions
  participant K as Kubeflow Pipelines
  participant M as MLflow
  participant KS as KServe

  U->>S3: upload raw/batch-NNN.csv
  S3->>Q: Object Created (prefix raw/)
  Q-->>KE: queue depth >= 1
  KE->>W: create Job (scale 0 to 1)
  W->>W: parse event, check ledger for duplicate
  W->>W: validate against common.schema
  W->>S3: dvc push (content-addressed by md5)
  W->>G: commit the .dvc pointer and the ledger
  Note over W,G: the Job's work ends here - it never contacts Kubeflow
  G->>CI: push to main touching data/raw/*.dvc
  CI->>CI: compile with the pinned digest, dataset md5 and commit as defaults
  CI->>K: register a pipeline version (so the UI can run it in one click)
  CI->>K: submit run, dataset identified by md5
  K->>K: fetch by hash, validate, preprocess, train
  K->>M: log params, metrics, lineage tags, and register a version
  K->>S3: publish models/<model>/<version>/ (servable, immutable)
  K->>S3: publish reference/<model>/<version>/ (drift baseline)
  Note over M,KS: Promotion is a reviewed commit, not an automatic step
  KS->>S3: load the model version named in .values.modelUri
  KS->>S3: write payload logs to observations/
```

Model promotion is deliberately a **human-approved GitOps change**, not an
automatic consequence of training. See
[docs/model-promotion.md](docs/model-promotion.md).

---

## Namespaces

| Namespace | Holds | Created by |
|-----------|-------|------------|
| `kubeflow` | Kubeflow Pipelines, its bundled MySQL, Argo Workflows | This repo |
| `mlops-system` | cert-manager, PostgreSQL, MLflow, KServe controller, the ingestion ScaledJob, Crossplane claims | This repo |
| `mlops` | Fraud detection InferenceService, its predictor, and the drift exporter | This repo |
| `monitoring` | Dashboard ConfigMaps, PrometheusRules, AlertmanagerConfig | EKS platform (written into) |

Namespaces are created by this repository rather than the platform's shared
namespace chart, so an EKS-only cluster has none of them.

`kubeflow` is a separate namespace because KFP's upstream overlay hardcodes it
and warns that moving it requires patching a cluster-scoped ClusterRoleBinding.
Everything this repository fully controls lives in `mlops-system`. Both the
`mlops` AppProject and the `mlops-pipeline` IRSA trust policy in the EKS
platform have been extended to cover `kubeflow`.

Which IRSA role a pod receives follows from its namespace: `mlops-system` and
`kubeflow` get `mlops-pipeline` (S3 read/write plus SQS), while `mlops` gets
`mlops-serving`. So a workload that needs to write must not be placed in
`mlops`.

`mlops-serving` is read-only on S3 with exactly one exception: `s3:PutObject`
under the `observations/` prefix. KServe's inference logger runs inside the
predictor pod and writes payload logs there, so without that grant it fails
every upload and drift detection has nothing to compare against. The
concession is one action, one prefix, and still gated on the bucket's
`Workload` tag — but it does mean the predictor is no longer strictly
read-only, which is worth knowing rather than discovering.

The **drift exporter deliberately runs in `mlops`, not `mlops-system`**: it
only reads, so it takes the weaker of the two roles. That is the whole reason
it sits in the serving namespace.

---

## Repository structure

```
gitops/                         EVERYTHING DEPLOYED. ArgoCD syncs this path, recursively.
  namespaces/                   kubeflow, mlops-system, mlops          (wave -1)
  crossplane/                   S3 x2, ECR x3, SQS + DLQ, EventBridge  (waves 1, 2)
  cert-manager/                 Required by KServe's webhooks          (wave 0)
  postgres/                     MLflow backend store                   (wave 1)
  keda/                         Ingestion identity + SQS ScaledJob     (waves 2, 3)
  mlflow/                       Tracking server + model registry       (wave 3)
  kubeflow/                     Cluster-scoped CRDs + the overlay below (waves 2, 3)
  kserve/                       CRDs, controller, serving runtimes  (waves 1, 2, 3)
  monitoring/                   PrometheusRule + Grafana dashboard     (wave 22)
                                -> gitops/monitoring/README.md documents every
                                   metric, alert and panel
  fraud-detection/              THE APPLICATION'S OWN WORKLOAD. Both are gated
                                on mlops-model=available and both are edited by
                                a promotion, so they live together rather than
                                under the component that runs them
                                  inference-service.yaml  KServe isvc  (wave 20)
                                  drift-exporter.yaml     exporter     (wave 21)

kustomize/
  kubeflow/                     KFP overlay - remote base pinned at ?ref=2.18.0, patched
                                for S3 and IRSA. Outside gitops/ because a kustomization.yaml
                                inside a directory-recursed path would be applied as a manifest

applications/
  fraud-detection/              Application SOURCE - built into images by CI, not deployed
    src/common/schema.py        The dataset contract, shared by every stage
    src/ingestion/              SQS event parsing, GitHub App auth, the worker
    src/preprocessing/          fetch by hash, validate, preprocess
    src/training/               train, publish the model, publish the drift reference
    src/monitoring/             payload decode, drift, Prometheus exporter
    requirements/               One file per image, plus an isolated one for the DVC CLI
    docker/                     3 Dockerfiles, one per image
    data/raw/                   The .dvc pointer - the dataset version record
    data/samples/               2.5 MB committed sample, so the repo is useful on clone

pipelines/
  fraud_detection.py            The KFP pipeline. Compiled by CI with the pinned
                                digest and the dataset/commit as parameter
                                defaults, so a version registered in Kubeflow is
                                runnable from its UI in one click. The compiled
                                YAML is a build artifact and is gitignored

tests/                          pytest suite - 396 tests, no network, no AWS
  conftest.py                   sys.path = the images' PYTHONPATH, so a test
                                imports exactly what a container imports
  test_events.py                the SQS trust boundary (26)
  test_publish_model.py         registry version -> servable prefix (28)
  test_preprocessing.py         validation gate + preprocessing (27)
  test_payloads.py              KServe payload-log decode (36)
  test_github_auth.py           App JWT, verified cryptographically (24)
  test_schema.py                the dataset contract (19)
  test_drift.py                 drift detection (17)
  test_drift_fixture.py         what each --mode actually perturbs (12)
  test_fetch.py                 fetch by content hash, via moto (16)
  test_training.py              the generalisation gap is measured (28)
  test_pin_images.py            digest pinning + image-input drift (24)
  test_submit_run.py            commit resolution at the repo boundary (15)
  test_image_source_sha.py      image provenance read from the image (25)
  test_workflows.py             triggers, identity vs inputs, gates (57)
  test_upload_pipeline.py       DAG registered as a commit/digest pair (19)
  test_template_escaping.py     ArgoCD's {{ }} vs every downstream engine (9)
  test_worker.py                worker end to end, moto + real git (14, marked slow)
pytest.ini

scripts/
  seed-dataset.sh               curl from the release domain into the DVC remote
  submit-run.py                 Compile-check and submit a KFP run. Resolves
                                the dataset md5 from the pointer and the commit
                                from the checkout, so nothing is typed
  verify.py                     Repo invariants that guard SILENT failures.
  check-schedulable.py          Renders every workload and checks it tolerates
                                one of the two node taints. Separate from
                                verify.py because it needs helm, kubectl and
                                network; a pod that tolerates neither pool is
                                Pending forever and nothing scales to fix it.
                                What ci.yml runs; run it before pushing
  pin-images.py                 Rewrite manifests to immutable digests; also
                                records which commit built the pipeline image
                                and prints each image's source paths
  upload-pipeline.py            Registers the compiled DAG as a KFP pipeline
                                version, named <commit>-<image digest>
  image-source-sha.py           Reads IMAGE_SOURCE_SHA back out of an ECR
                                image, so provenance comes from the artifact
  drift-fixture.py              Perturbs REAL rows to drive a drift demo
  README.md                     How to run each of the above, what it needs,
                                and why it exists -> scripts/README.md

.github/workflows/
  ci.yml                        Tests and repo invariants. The only workflow
                                needing no cluster, no runner and no AWS, so it
                                is green from the first commit
  build-images.yml              buildx (remote driver) -> ECR -> pin digests ->
                                re-register the pipeline -> commit
  train.yml                     On a data/raw/*.dvc change ONLY: compile,
                                register a pipeline version, then submit a run.
                                A DAG or code change does not retrain - that is
                                a dispatch. Refuses when the pinned image
                                predates the commit it would tag
  pipeline.yml                  On a DAG change: compile and register a KFP
                                pipeline version. Starts no training run

docs/
  running-the-pipeline.md       Starting a training run, and the Kubeflow UI
  model-promotion.md            Why promotion is a reviewed commit, and what it is
  deployment.md                 First deployment, in order, with expected failures
  compatibility.md              Version constraints and the kustomize render checklist
  demo-tradeoffs.md             What is MVP here and what production would need

.github/
  CI.md                         The four CI workflows - triggers, jobs, gates
  workflows/                    ci, build-images, pipeline, train
```

### Why everything deployable lives under `gitops/`

The EKS platform's `optional/mlops/mlops-platform.yaml` Application syncs
`path: gitops` with `directory.recurse: true`. That makes deployment a property
of **location**: a manifest under `gitops/` is applied, and a manifest anywhere
else is not, with no flag involved.

A manifest placed outside `gitops/` is never applied — there is no flag that
would enable it.

Two consequences shape the tree above:

1. **`gitops/` holds ApplicationSets, not raw manifests.** A recursing Directory
   source applies files verbatim, so a raw manifest cannot carry an AWS account
   ID or region. Routing resources through an ApplicationSet lets the cluster
   generator read them from the ArgoCD cluster Secret the platform maintains —
   so no account ID is hardcoded anywhere in this repository.
2. **The shared charts come from the platform repo, not copies.** `charts/raw`
   and `charts/namespaces` are generic plumbing — a passthrough for arbitrary
   resources, and a namespace factory — so this repository references them
   rather than carrying duplicates that would drift. The `mlops` AppProject
   permits the platform repository as a source for exactly this reason.

   The coupling is real and worth naming: these Applications reference chart
   paths in the platform repo at `targetRevision: main`, so moving or renaming
   either chart breaks this repository. Both should be treated as a published
   interface.

The other split that matters: `applications/fraud-detection/` is **source code**,
built into container images by CI. It is not deployed from Git. The manifests
that run those images live under `gitops/` — the InferenceService and the drift
exporter in `gitops/fraud-detection/`, the ingestion ScaledJob in
`gitops/keda/`.

---

## Prerequisites

> The platform repository has an ordered end-to-end walkthrough covering both
> GitHub Apps, the Terraform variables and what to verify at each stage:
> `eks-gitops-platform/docs/first-deployment.md`. The sections below list what
> this repository needs; that one puts it in sequence.

### Order matters, and the first push will fail

This repository and the cluster bootstrap each other, so the sequence is not
obvious.

**The runners are not defined here.** The `platform-runners` scale set, its
BuildKit sidecar and its GitHub App all live in the EKS platform repository
under `gitops/ci/actions-runner-controller/`. This repository contains no
runner configuration at all — only two `runs-on: platform-runners` lines and a
NetworkPolicy admitting the `arc-runners` namespace to Kubeflow.

What connects them is `github_config_url`, a Terraform variable in the
platform: the scale set is *operated* there and *registers with* whichever
GitHub repository that variable names — this one, because these are the only
workflows that use self-hosted runners. The platform's own CI runs on
`ubuntu-latest`.

The practical consequence is step 1 below: **runners exist as soon as the
platform is bootstrapped**, before any code is pushed here. Registration needs
the repository to exist on GitHub, not to have contents.

| # | Step | Why here |
|---|------|----------|
| 1 | Bootstrap the EKS platform with `github_config_url` pointing at this repo | the scale set is defined there and registers here. Push code before this and the workflows **queue forever** rather than failing — no runner exists to pick the job up |
| 2 | Push this repository to GitHub | ArgoCD reads `gitops/` from GitHub, so the code must be there before step 3 |
| 3 | Apply `optional/mlops/` in the platform repo | Crossplane creates the **ECR repositories and S3 buckets** at wave 1 |
| 4 | Re-run `build-images.yml` | now the ECR repositories exist |
| 5 | `./scripts/seed-dataset.sh`, then a training run | produces the model and reference data |
| 6 | Label the cluster Secret `mlops-model=available` | ungates the InferenceService and drift exporter |

**Pushing this repository triggers three workflows that cannot succeed yet.**
Each lists its own file in its path filters, so committing them is itself a
trigger, and ECR does not exist until step 3. Cancel them rather than letting
them fail:

```bash
sleep 10
for wf in build-images.yml pipeline.yml train.yml; do
  id=$(gh run list --workflow=$wf -L1 --json databaseId -q '.[0].databaseId' 2>/dev/null)
  [ -n "$id" ] && gh run cancel "$id"
done
```

Both workflows preflight their dependencies anyway, so if you let them run
they fail with a message naming the cause and the `kubectl apply` that fixes
it — not a bare `repository does not exist` or a connection timeout.

> The full sequence — the Crossplane wait, the image build, the dataset seed,
> a pipeline run, promotion and an expected-failure table — is in
> [docs/deployment.md](docs/deployment.md). The platform half (bootstrap, the
> two GitHub Apps, the runner scale set) is in the platform repository at
> `eks-gitops-platform/docs/first-deployment.md`.

### 1. The EKS platform

Deployed and healthy, with the MLOps integration enabled:

```bash
# In the eks-gitops-platform repository
kubectl apply -f optional/mlops/mlops-project.yaml
kubectl apply -f optional/mlops/mlops-platform.yaml
```

That second Application is the only thing that points at this repository — it
syncs `gitops/` here as a second app-of-apps. KEDA, Crossplane, ARC and the
observability stack all come from the platform; this repository installs none
of them.

### 2. AWS authentication for CI — already provisioned

The workflows assume an IAM role through **GitHub's OIDC identity provider**.
Both the provider and the role already exist in the account (they were created
alongside the portfolio website), so nothing here creates them — an account can
hold only one OIDC provider per issuer URL, and a second `terraform apply`
would fail with `EntityAlreadyExists`.

What this repository needs is the ARN, as **repository variables** (not
secrets — neither value is sensitive):

| Variable | Required | Value |
|----------|----------|-------|
| `AWS_ROLE_ARN` | **yes** | the role GitHub Actions assumes |
| `AWS_REGION` | no | defaults to `ap-south-1` in all three workflows |

```bash
gh variable set AWS_ROLE_ARN --body 'arn:aws:iam::<account>:role/<ci-role>'
```

`AWS_REGION` is defaulted rather than required. The region is not a secret and
the platform already fixes it (`terraform.tfvars` sets `ap-south-1`), so a
repository variable would be a second source of truth that can disagree — plus
one more thing to forget. Set it only to deploy elsewhere.

The **manifests** do not carry that fallback: they read the region from a label
on the ArgoCD cluster Secret, so they follow whatever the cluster actually is.
Only CI defaults.

The role needs ECR push on the three `fraud-detection-*` repositories. No
access key is stored anywhere, and `permissions: id-token: write` in each
workflow is what allows the token request.

### 3. Two GitHub Apps

Separate Apps on purpose — one can write to `main`, and no CI runner should
hold that.

| App | Permissions | Secrets Manager entry | Created by |
|-----|-------------|----------------------|------------|
| ARC runners | as ARC documents | `arc-github-app` | platform Terraform |
| Ingestion | **Contents: read and write** on this repo | `mlops-ingestion-github-app` | platform Terraform |

Both are owned by a **personal account** — no organisation is needed, and
neither costs anything. Supply the ingestion App's values when applying the
platform:

```bash
export TF_VAR_mlops_github_app_id=...
export TF_VAR_mlops_github_app_installation_id=...
export TF_VAR_mlops_github_app_private_key="$(cat app.private-key.pem)"
```

`bootstrap.sh` reports which of the two Apps is configured and which is empty.
Both Secrets Manager entries are created either way, so an EKS-only cluster
applies cleanly. The ingestion worker mints a short-lived installation token
per Job rather than reading a stored token — see
[`src/ingestion/github_auth.py`](applications/fraud-detection/src/ingestion/github_auth.py)
for why a cached one is unsafe.

If you would rather skip the App, a fine-grained PAT with `Contents: write`
scoped to this repository works: the worker honours `GITHUB_TOKEN` and logs a
warning when it uses one.

### 4. Seed the dataset

The raw dataset is not in Git. The committed `.dvc` pointer records where it
came from and what it must hash to; the bytes have to be put in the DVC remote
once per version:

```bash
./scripts/seed-dataset.sh     # curl -> verify md5 -> dvc commit -> dvc push
```

Until that runs, pipeline steps fail at `preprocessing.fetch` with a message
naming the missing object. Details, and why `aws s3 cp` does not work for this:
[`data/raw/README.md`](applications/fraud-detection/data/raw/README.md).

### 5. Build the images once

Nothing serves until the three images exist and the manifests are pinned to
their digests:

```bash
gh workflow run build-images.yml
```

`train.yml` refuses to run before then — it checks that the pipeline image is
digest-pinned and fails with a message saying to run the build first, rather
than submitting a pipeline that cannot pull.

Note that a **code** change does not itself start a training run: the digest
pin is committed with the default `GITHUB_TOKEN`, and GitHub does not start
workflow runs from those pushes. Retraining is a separate trigger. The three
ways to start one, and which of them verify that the pinned image matches the
code being recorded, are in
[docs/running-the-pipeline.md](docs/running-the-pipeline.md).

### 6. Enable serving, after the first pipeline run

The InferenceService and the drift exporter are **gated** and do not deploy on
a fresh install. Both depend on artifacts the first pipeline run produces — a
registered model under `models/<version>/`, its reference data under
`reference/<model>/<version>/`, and the monitoring image in ECR. Without the
gate they would sit permanently Degraded: the storage-initializer cannot fetch
a model that was never trained, and the exporter sits in `ImagePullBackOff`.

Their ApplicationSets select on an `mlops-model=available` label on the ArgoCD
cluster Secret, the same mechanism the platform uses for its runner scale set.
With the label absent, **no Application is generated** — nothing red, nothing
to prune later.

```bash
# Both Applications select on this label, so nothing is generated until it is
# set - that is what keeps a fresh install from showing two permanently
# Degraded Applications.
SECRET=$(kubectl get secret -n argocd \
  -l argocd.argoproj.io/secret-type=cluster \
  -o jsonpath='{.items[0].metadata.name}')

# Check the artifacts exist first. Setting the label before they do just moves
# the failure: the storage-initializer cannot fetch a model that was never
# trained, and the exporter sits in ImagePullBackOff.
aws s3 ls s3://nabeem-fraud-detection-artifacts/models/fraud-detection/<N>/
aws s3 ls s3://nabeem-fraud-detection-artifacts/reference/fraud-detection/<N>/

kubectl label secret -n argocd "$SECRET" mlops-model=available --overwrite

# To gate them again:
kubectl label secret -n argocd "$SECRET" mlops-model- --overwrite
```

It refuses to enable while anything is missing, because doing so would just
reproduce the failure the gate avoids. `--force` overrides.

Everything else — Crossplane claims, the buckets and ECR repos themselves,
Kubeflow Pipelines, MLflow, PostgreSQL, KServe's controller, the ingestion
ScaledJob, the alerts and the dashboard — deploys on a fresh install and is
expected to be green.

---

Full capability list and the assumptions each one carries:
[docs/compatibility.md](docs/compatibility.md#required-eks-platform-capabilities).

What is measured, which alerts exist and what the dashboard shows:
[gitops/monitoring/README.md](gitops/monitoring/README.md).

Deliberate shortcuts and what they cost, with the production alternative for
each: [docs/demo-tradeoffs.md](docs/demo-tradeoffs.md). The headline one is that
PostgreSQL and MySQL run in-cluster as single replicas; in production both
would be RDS.

---

## Implementation status

Honest accounting. **Nothing below has been applied to a cluster.** Every
"validated" claim means static validation, schema validation, or a test run
locally — never a deployment. Where something was verified by executing it,
the table says how.

| Area | Status |
|------|--------|
| Compatibility verification | **Done** — versions checked against upstream registries, not documentation |
| Namespaces — `kubeflow`, `mlops-system`, `mlops` at wave -1 | **Done** |
| Crossplane claims — S3 ×2, ECR ×3, SQS + DLQ, EventBridge | **Done** — 23 resources, field paths validated against the provider CRDs; no hardcoded account ID or region |
| cert-manager `v1.21.3` | **Done** — 48 resources |
| PostgreSQL `17.6-alpine` + ESO-generated password | **Done** |
| MLflow — community chart `1.11.7`, digest-pinned image | **Done** — 9 resources |
| KServe `v0.21.0` — CRDs + `kserve-resources` + `kserve-runtime-configs`, `Standard` mode | **Done** — 6 CRDs + 22 resources + 14 ClusterServingRuntimes, of which only `kserve-sklearnserver` is selectable |
| Kubeflow Pipelines `2.18.0` standalone — S3 via IRSA | **Done** — 78 resources, 28/28 render assertions pass against the ArgoCD-equivalent render |
| NetworkPolicy fence on `kubeflow` | **Declared, not enforced** — default-deny plus 4 allows. Inert until the VPC CNI NetworkPolicy controller is enabled on the cluster (a deliberate two-step change in the platform) |
| Ingestion — SQS event parsing | **Done** — 16/16 cases pass, including forged events, path traversal, and SNS/S3-notification shapes |
| Ingestion — worker end to end | **Done** — integration-tested against moto + a real local git repo: valid batch commits, duplicate delivery produces no second commit, schema-invalid batch is deleted without reaching the DLQ |
| Ingestion — GitHub App token minting | **Done** — 5/5 cases, JWT verified against its public key, `exp` inside GitHub's 600 s ceiling |
| Ingestion — KEDA ScaledJob, scale-to-zero | **Done** — `scaleOnInFlight: "false"` is load-bearing; the default would start a second Job mid-run |
| Preprocessing — validate and preprocess | **Done** — run on the committed sample |
| Dataset fetch by content hash | **Done** — 4/4 cases against moto, including a hash mismatch refusing to proceed |
| Training — threshold selection, MLflow registration, lineage | **Done** — runs in-image; `registered_model_version` captured so downstream steps key off it |
| Model publication for serving | **Done** — resolves the logged model's real artifact location from MLflow (rather than reconstructing the UUID path) and copies server-side to `models/<model>/<version>/`. Validates before writing, so a rejected publish leaves the destination empty and the version stays retryable |
| Drift reference publication | **Done** — immutability enforced: republishing a version refuses |
| Monitoring — KServe payload-log decode | **Done** — 6/6 cases on parquet written in KServe's exact `logRecord` schema, v1 and v2 protocols |
| Monitoring — drift detection | **Done** — Amount ×5 detected at 3.29 while the dataset rollup correctly stays false |
| Monitoring — Prometheus exporter | **Done** — started, scraped, SIGTERM-clean; reference loaded once and cached |
| Three images | **Done** — all three build; full chain runs in-image to `f1=0.8889`; the DVC CLI is isolated in its own virtualenv because `dvc[s3]` and `boto3` cannot co-resolve |
| KFP pipeline | **Done** — compiles with the SDK pinned to the deployed 2.18.0; DAG, caching flags and resources verified in the compiled spec |
| Grafana dashboard + PrometheusRules | **Done** — 8 rules and 15 dashboard expressions all pass `promtool check` |
| GitHub Actions workflows | **Done** — four of them, documented in [.github/CI.md](.github/CI.md). `ci.yml` (tests plus `scripts/verify.py`; GitHub-hosted, no credentials, so it passes before anything is deployed), and three self-hosted: `build-images.yml` (buildx remote driver against the rootless BuildKit sidecar, OIDC role assumption, per-image change detection, digest pinning, pipeline re-registration), `pipeline.yml` (compile and register a KFP pipeline version on a DAG change — no run submitted) and `train.yml` (compile and submit on a `.dvc` change only). The three deploy triggers are disjoint, so no commit starts two of them |
| Pipeline registration | **Done** — the DAG is registered in Kubeflow as `fraud-detection-training`, versions named `<commit>-<image digest>` so a version names the pair it runs. Three workflows re-register — `pipeline.yml` on a DAG change, `build-images.yml` only when the **pipeline** image is rebuilt (the ingestion and monitoring digests go into gitops manifests, which the spec never names), `train.yml` on a new dataset (before it submits, so the UI is current if the submit fails). The dataset md5 and commit are compiled in as parameter defaults, so a UI run is one click |
| Model provenance guards | **Done** — `train.py` refuses to register with `git_sha=unknown`; `submit-run.py` resolves the commit from the checkout and returns `unknown` rather than an ancestor repository's commit; `train.yml` refuses to submit when the pinned image predates the commit the run would be tagged with, reading the commit out of the image itself (`IMAGE_SOURCE_SHA`, baked in at build time) and failing if the committed pin disagrees with it. `git_sha` is compiled in as a literal rather than exposed as a pipeline parameter — identity is fixed at compile time, like the image, so the Kubeflow form cannot falsify it; four gates refuse a spec compiled without one, the first being the compiler itself. MLflow records `git_sha`, `image_source_sha` (what ran) and `lineage_consistent`. See [docs/running-the-pipeline.md](docs/running-the-pipeline.md) |
| Unit tests | **Done** — 346 tests, run with `pytest`. No network and no AWS: moto for S3/SQS, a real local git repo + DVC remote for the worker, `requests.post` replaced for the GitHub App. The 9 worker tests are marked `slow` and skip cleanly if `git` or `dvc` is absent |
| Bias/variance measurement | **Done** — training scores both splits and logs `train_*` metrics plus a `*_gap` per metric; `--cv-folds` records mean and spread. See [docs/model-promotion.md](docs/model-promotion.md#bias-and-variance-and-what-is-done-about-it) |
| InferenceService | **Done** — every field validated against the v0.21.0 CRD schema |
| Documentation | **Done** — see the table of contents in this README; monitoring has its own reference at [gitops/monitoring/README.md](gitops/monitoring/README.md) |

### Driving a demo without waiting for production traffic

[`scripts/drift-fixture.py`](scripts/drift-fixture.py) perturbs **real rows**
rather than synthesising transactions, so the relationships between features
and the label are whatever the dataset actually contains — only the
distribution is shifted.

What each mode produces, measured against the drift detector:

| mode | what it shifts | `amount_drifted` | components | `dataset_drifted` |
|---|---|---|---|---|
| `none` | nothing (the control) | False | 0/28 | False |
| `amount` | Amount × 5 | **True** | 0/28 | False |
| `pca` | every component +1.5 | False | 28/28 | **True** |
| `rate` | class balance × 4 | False | 19/28 | **True** |

The `amount` row is the design point: a shift in the one interpretable feature
is caught by `FraudTransactionAmountDrift` while the dataset rollup stays
False. An alert on the rollup alone would miss it.

The `rate` row is worth understanding. Oversampling positives edits no feature
value, yet 19 of 28 components drift — because fraud rows occupy different
regions of feature space than legitimate ones. That separability is what makes
the model possible, so changing the class mix necessarily moves the marginal
distributions. Input drift can therefore fire without any feature being
touched.

Two ways to use it, and they are not interchangeable: `--out` writes a CSV and
sends nothing, `--predict-url` POSTs rows and writes no file.

```bash
# once: pandas is not in the system python
python3 -m venv .venv && .venv/bin/pip install -q pandas requests

# exercise ingestion -> commit -> training
.venv/bin/python scripts/drift-fixture.py --mode amount --out /tmp/batch-002.csv
aws s3 cp /tmp/batch-002.csv s3://nabeem-fraud-detection-datasets/raw/batch-002.csv

# exercise serving -> payload logs -> drift alert
.venv/bin/python scripts/drift-fixture.py --mode amount \
  --predict-url https://<isvc>/v1/models/fraud-detection:predict
```

### Why there is no `dvc.yaml`

DVC's own pipeline feature (`dvc.yaml` stages, `dvc repro`) would be a second
orchestrator describing the same six steps Kubeflow Pipelines already runs.
They would drift apart, and the KFP one is the one that executes in the
cluster, records lineage in MLflow and gets its image pinned by digest.

DVC is used for exactly one thing here: **versioning the dataset**. The `.dvc`
pointer is the version record and the GitOps trigger; `dvc push`/`pull` move
content. Orchestration is KFP's job.

### What has not been verified, and cannot be here

| | |
|---|---|
| Anything requiring a cluster | No EKS cluster was created. Sync waves, CRD readiness ordering, webhook availability, IRSA token exchange and ALB provisioning are unverified |
| Anything requiring AWS | Crossplane reconciliation, EventBridge delivery, SQS redrive, S3 lifecycle and the IAM policies were validated as configuration only |
| Terraform plan/apply | `terraform validate` passes (aws provider `6.73.0`), but no `plan` or `apply` has been run against an account |
| The GitHub Actions workflows | Never executed. They are syntactically valid and their scripts are tested locally, but no run has happened |
| End-to-end flow | Each stage is tested in isolation and the contracts between them are checked by schema. The whole loop has never run |

