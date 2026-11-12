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
| Experiment tracking + registry | MLflow | This repo |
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
    arc["ARC<br/>platform-runners"]
    obs["Prometheus / Thanos<br/>Grafana / Loki / Alertmanager"]
    alb["ALB Controller<br/>ExternalDNS / ACM"]
  end

  subgraph mlops["mlops-system + mlops"]
    ing["Ingestion worker<br/>Deployment"]
    job["Ingestion Job<br/>DVC versioning"]
    kfp["Kubeflow Pipelines"]
    pg[("PostgreSQL")]
    mlf["MLflow<br/>tracking + registry"]
    ks["KServe<br/>InferenceService"]
    ev["Evidently CronJob"]
    exp["Metrics exporter"]
  end

  s3d -->|upload event| eb --> sqs --> ing
  ing -->|creates| job
  job -->|dvc push| s3d
  job -->|trigger run| kfp
  kfp --> mlf
  kfp -->|artifacts| s3a
  mlf -->|backend store| pg
  mlf -->|artifact store| s3a
  ks -->|model URI| s3a
  ks -->|predictions| s3a
  s3a --> ev --> exp --> obs
  argo -.->|reconciles| mlops
  xp -.->|provisions| aws
  alb -.->|ingress| ks
```

### The ML lifecycle

```mermaid
sequenceDiagram
  participant U as Data producer
  participant S3 as S3 datasets
  participant W as Ingestion worker
  participant K as Kubeflow Pipelines
  participant M as MLflow
  participant G as Git / ArgoCD
  participant KS as KServe

  U->>S3: upload dataset
  S3->>W: EventBridge -> SQS
  W->>W: idempotency check
  W->>K: Job: DVC version, then trigger run
  K->>K: validate, preprocess, train, evaluate
  K->>M: log params, metrics, artifacts
  K->>M: register model version
  Note over M,G: Promotion is manual and reviewed
  G->>KS: InferenceService pins model URI
  KS->>S3: load model artifact
```

Model promotion is deliberately a **human-approved GitOps change**, not an
automatic consequence of training. See
[docs/model-promotion.md](docs/model-promotion.md).

---

## Namespaces

| Namespace | Holds | Created by |
|-----------|-------|------------|
| `kubeflow` | Kubeflow Pipelines, its bundled MySQL, Argo Workflows | This repo |
| `mlops-system` | cert-manager, PostgreSQL, MLflow, KServe controller, ingestion worker, Evidently, metrics exporter, Crossplane claims | This repo |
| `mlops` | Fraud detection InferenceService and application workloads | This repo |
| `monitoring` | Dashboard ConfigMaps, PrometheusRules, AlertmanagerConfig | EKS platform (written into) |

Namespaces are created by this repository rather than the platform's shared
namespace chart, so an EKS-only cluster has none of them.

`kubeflow` is a separate namespace because KFP's upstream overlay hardcodes it
and warns that moving it requires patching a cluster-scoped ClusterRoleBinding.
Everything this repository fully controls lives in `mlops-system`. Both the
`mlops` AppProject and the `mlops-workload` IRSA trust policy in the EKS
platform have been extended to cover `kubeflow`.

---

## Repository structure

```
gitops/                         ArgoCD Applications - shared MLOps services
  bootstrap/                    app-of-apps root, synced by the EKS repo's optional/mlops Application
  cert-manager/                 Required by KServe's webhooks
  postgres/                     MLflow backend store (KFP brings its own MySQL)
  mlflow/                       Tracking server + model registry
  kubeflow/                     Standalone Kubeflow Pipelines
  kserve/                       KServe controller - a shared capability
  model-monitoring/             Evidently CronJob + metrics exporter
  applications/
    fraud-detection/            The app's InferenceService, ServiceMonitors, rules

applications/
  fraud-detection/              The demonstration application
    src/                        ingestion, preprocessing, training, inference, monitoring
    pipelines/                  KFP SDK pipeline + components
    tests/
    docker/
    dvc.yaml

infrastructure/
  crossplane/claims/            S3, ECR, SQS - consumed from the EKS platform's APIs

dashboards/                     Grafana dashboard JSON
.github/workflows/              Image builds, pipeline release, promotion
scripts/
docs/
```

The split that matters: `gitops/` holds **shared MLOps services**, and anything
under a `fraud-detection/` path is the **demonstration application**. Adding a
second model should not require touching a shared service.

---

## Prerequisites

The EKS platform must be deployed and healthy through sync wave 14, with the
MLOps integration enabled:

```bash
# In the eks-gitops-platform repository
kubectl apply -f optional/mlops/mlops-project.yaml
kubectl apply -f optional/mlops/mlops-platform.yaml
```

That second Application is the only thing that points at this repository — it
syncs `gitops/` here as a second app-of-apps.

Full capability list and the assumptions each one carries:
[docs/compatibility.md](docs/compatibility.md#required-eks-platform-capabilities).

---

## Implementation status

Honest accounting. Nothing below has been applied to a cluster; "validated"
means static validation only.

| Area | Status |
|------|--------|
| Compatibility verification | **Done** — versions pinned and checked against upstream registries |
| Repository structure | **Done** |
| Crossplane claims (S3 ×2, ECR ×3, SQS + DLQ) | **Done** — 19 resources, 112 field paths validated against the provider CRDs |
| cert-manager, PostgreSQL, MLflow, KFP, KServe manifests | **Not started** |
| Ingestion worker and Job | **Not started** |
| KFP pipeline and components | **Not started** |
| Fraud detection training code | **Not started** |
| Evidently monitoring and exporter | **Not started** |
| Grafana dashboards, rules, alerts | **Not started** |
| GitHub Actions workflows | **Not started** |
| Documentation beyond compatibility | **Not started** |

### Open decisions blocking the next phase

1. **Runner scale set ownership** — the EKS platform owns `platform-runners`,
   so `infrastructure/arc/` is intentionally not populated with a second scale
   set. Workflows will use `runs-on: platform-runners` unless a dedicated MLOps
   pool is wanted.
2. **GitHub OIDC for AWS** — requires an IAM OIDC provider and a role, which
   only the EKS repository's Terraform can create. A cross-repo dependency that
   blocks the CI workflows in Phase 4, not Phase 2.

*Resolved:* KFP runs in the `kubeflow` namespace; KFP uses its bundled MySQL and
MLflow uses PostgreSQL.
