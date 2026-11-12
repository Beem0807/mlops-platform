# Compatibility and version matrix

Every version below was checked against its upstream registry or repository
rather than taken from documentation. Where a finding changed the design, the
evidence is recorded with it — these are the facts the rest of the repository is
built on, and they are the first thing to re-verify on an upgrade.

---

## Pinned versions

| Component | Version | Source | Install method |
|-----------|---------|--------|----------------|
| Kubernetes (EKS) | 1.34 | Provided by the EKS platform | — |
| Kubeflow Pipelines | `2.18.0` | `github.com/kubeflow/pipelines` | Kustomize, `env/platform-agnostic` |
| MySQL (KFP metadata) | bundled with KFP | `third-party/mysql` in the KFP manifests | Kustomize (transitive) |
| Argo Workflows | bundled with KFP | `third-party/argo` in the KFP manifests | Kustomize (transitive) |
| KServe | chart `v0.17.0` | `oci://ghcr.io/kserve/charts/kserve` | Helm |
| cert-manager | `v1.19.x` | `https://charts.jetstack.io` | Helm |
| MLflow | `3.x` | `oci://registry-1.docker.io/bitnamicharts/mlflow` *(see note)* | Helm |
| PostgreSQL (MLflow backend) | `17.x` | Bitnami chart | Helm |
| Evidently | `0.7.x` | PyPI, in the monitoring image | Container |
| scikit-learn | `1.7.x` | PyPI, in the pipeline image | Container |

> KServe's newest **release** is `v0.21.0` but the newest published **chart tag**
> at the time of writing is `v0.17.0`. The chart lags the release, so the chart
> tag is what gets pinned. Re-check `ghcr.io/kserve/charts/kserve` before
> upgrading.

---

## Findings that shaped the design

### 1. Two databases, deliberately: MySQL for KFP, PostgreSQL for MLflow

KFP uses its **upstream default** — the `env/platform-agnostic` overlay, which
bundles MySQL via `third-party/mysql/base`:

```yaml
resources:
- ../../base/installs/generic
- ../../base/metadata/base
- ../../third-party/argo/installs/namespace
- ../../third-party/seaweedfs/base
- ../../third-party/mysql/base
```

MLflow uses PostgreSQL as its backend store, deployed separately in
`gitops/postgres/`.

PostgreSQL for KFP *is* possible — there is a `platform-agnostic-postgresql`
overlay that sets `DBDriverName=pgx` and swaps every `DBCONFIG_MYSQLCONFIG_*`
environment variable for `DBCONFIG_POSTGRESQLCONFIG_*`, deleting the MySQL ones
with `$patch: delete` because they reference a `mysql-secret` that does not
exist in a PostgreSQL install. It was evaluated and not chosen.

Running KFP on its default database keeps it on the best-tested upstream path
and removes a patch set from the overlay. The cost is two database engines in
the cluster rather than one — which is a real cost, but a smaller one than
carrying a non-default KFP storage configuration through every upgrade. The two
stores have no relationship: KFP's holds pipeline and run metadata, MLflow's
holds experiments and the model registry.

Consequence worth noting: KFP's bundled MySQL is a single pod with no
persistence configured by default. Pipeline run history is therefore not durable
until a PVC is attached — see the deployment notes in `gitops/kubeflow/`.

### 2. KFP 2.18.0 artifact storage is SeaweedFS, not MinIO

Older guides describe MinIO. Every current overlay — including
`platform-agnostic` — pulls in `third-party/seaweedfs/base`, and the API server
deployment hardcodes:

```yaml
- name: OBJECTSTORECONFIG_HOST
  value: seaweedfs.kubeflow
- name: OBJECTSTORECONFIG_SECURE
  value: "false"
```

Both the SeaweedFS resource and these three environment variables have to be
removed to use S3. Copying a MinIO-era tutorial produces a cluster that silently
writes artifacts to in-cluster storage instead of S3.

### 3. S3 artifact storage works with IRSA — no access keys

This was the finding that decided the storage design. KFP's object store layer
(`backend/src/v2/objectstore/config.go`) accepts `s3://` and supports a
`fromEnv` credential parameter:

```go
S3ParamFromEnv = "fromEnv"
...
if ms[1] != "gs://" && ms[1] != "s3://" && ms[1] != "minio://" && ms[1] != "mem://" {
```

`fromEnv: true` means the AWS SDK default credential chain, which is satisfied
by IRSA or EKS Pod Identity. So the platform requirement "no permanent AWS
access keys" is achievable without patching KFP — the base overlay's
`OBJECTSTORECONFIG_ACCESSKEY` / `SECRETACCESSKEY` env vars are removed rather
than populated.

### 4. KFP hardcodes the `kubeflow` namespace, with a known gotcha

The overlay sets `namespace: kubeflow` and carries this warning:

```yaml
# !!! If you want to customize the namespace,
# please also update base/cache-deployer/cluster-scoped/cache-deployer-clusterrolebinding.yaml
```

Kustomize's `namespace:` transformer rewrites namespaced resources but **not**
the subject namespace of a cluster-scoped `ClusterRoleBinding`. The
`OBJECTSTORECONFIG_HOST: seaweedfs.kubeflow` value above is a second hardcoded
reference.

**Decision: KFP runs in `kubeflow`.** Moving it is possible but means patching
the cache-deployer binding and auditing for further literals on every upgrade,
for no benefit. Staying on the documented namespace keeps it on the supported
path.

Two consequences in the EKS platform repository, both already applied:

- the `mlops` AppProject permits `kubeflow` as a destination
- the `mlops-workload` IRSA trust policy accepts `system:serviceaccount:kubeflow:*`,
  which KFP needs because its object store resolves S3 credentials through the
  AWS SDK default chain (finding 3) rather than from a Secret

### 5. KServe needs cert-manager, and the chart gives no way out

`templates/certificate.yaml` is unconditional — there is no `{{- if }}` guard —
and all six webhook configurations rely on cert-manager's cainjector:

```yaml
annotations:
  cert-manager.io/inject-ca-from: {{ .Release.Namespace }}/serving-cert
```

Without cert-manager, the `Certificate` and `Issuer` fail to apply
(`no matches for kind`), and even if they applied nothing would populate the
`caBundle` — leaving the API server unable to reach the webhook, which makes
**every `InferenceService` create fail**.

Worth noting what cert-manager is actually doing here: the issuer is
`selfSigned: {}`. It provides no external trust at all, only the plumbing to
mint a self-signed certificate and inject a CA bundle. It is unrelated to the
ACM certificate that terminates public TLS at the ALB — different DNS namespace
(`.svc`, which ACM cannot issue for), different trust root, different consumer.
The two never interact.

### 6. KServe `RawDeployment` avoids Knative and Istio entirely

The chart defaults to `deploymentMode: Serverless`, which requires Knative
Serving and an Istio ingress gateway. `RawDeployment` uses plain Deployments
plus HPA and an ingress class, which is what lets this platform keep using the
AWS Load Balancer Controller it already runs:

```yaml
deploymentMode: RawDeployment
ingress:
  ingressClassName: alb
  domain: platform.<domain>
  domainTemplate: "{{ .Name }}-{{ .Namespace }}.{{ .IngressDomain }}"
```

That template yields `fraud-detection-mlops.platform.<domain>`, already covered
by the platform's existing `*.platform.<domain>` ACM wildcard certificate and
routed by the existing ALB controller and ExternalDNS. No new ingress
controller, no new certificate.

---

## Required EKS platform capabilities

This repository is a **consumer**. It installs none of the following and will
not reconcile without them.

| Capability | Provided by | Consumed as |
|------------|-------------|-------------|
| EKS cluster, Kubernetes 1.34 | `eks-gitops-platform` Terraform | — |
| ArgoCD + the `mlops` AppProject | `eks-gitops-platform`, `optional/mlops/` | This repo's Applications |
| Crossplane + AWS providers (S3, ECR, SQS) | `eks-gitops-platform`, `gitops/infrastructure/` | Claims in `infrastructure/crossplane/claims/` |
| `mlops-workload` IRSA role | `eks-gitops-platform`, `terraform/mlops-workload-irsa.tf` | ServiceAccount annotations |
| ARC controller + `platform-runners` scale set | `eks-gitops-platform`, `gitops/ci/` | `runs-on: platform-runners` |
| Prometheus, Thanos, Grafana, Alertmanager | `eks-gitops-platform`, `gitops/monitoring/` | ServiceMonitors, rules, dashboard ConfigMaps |
| Fluent Bit + Loki | `eks-gitops-platform`, `gitops/logs/` | Automatic — stdout is collected |
| AWS Load Balancer Controller, ExternalDNS, ACM wildcard | `eks-gitops-platform`, `gitops/networking/` | Ingress annotations |
| External Secrets Operator + `aws-secrets-manager` ClusterSecretStore | `eks-gitops-platform`, `gitops/secrets/` | ExternalSecrets |

### Compatibility assumptions

1. **The `mlops` AppProject permits what this repo deploys.** It allows the
   `mlops`, `mlops-system`, and `monitoring` namespaces, and the cluster-scoped
   kinds `Namespace`, `CustomResourceDefinition`, `ClusterRole`,
   `ClusterRoleBinding`, `MutatingWebhookConfiguration`, and
   `ValidatingWebhookConfiguration`. Deploying a component that needs anything
   else — an `APIService`, say — requires a change in the EKS repository first.
2. **Namespaces are created by this repo**, not by the platform's shared
   namespace chart, so that an EKS-only cluster has none of them.
3. **Crossplane activation covers only S3, ECR, and SQS.** The activation policy
   serves `*.s3.aws.m.upbound.io`, `*.ecr.aws.m.upbound.io`, and
   `*.sqs.aws.m.upbound.io`. Any other AWS service — RDS, for example — fails
   with `no matches for kind` until the EKS repo activates it.
4. **Only the namespaced Crossplane API works** (`*.aws.m.upbound.io`). The
   cluster-scoped variants are deliberately not activated.
5. **The `mlops-workload` IRSA role grants access by tag.** Its policy is scoped
   to resources carrying `Workload=mlops`, so every Crossplane claim here must
   set that tag or the workload gets `AccessDenied`.
6. **The IRSA trust policy is a namespace wildcard** —
   `system:serviceaccount:mlops:*` and `mlops-system:*`. Service accounts in any
   other namespace cannot assume the role without a change in the EKS repo.
7. **Prometheus discovers ServiceMonitors cluster-wide** but PodMonitors need a
   `release: prometheus` label. PrometheusRules likewise.
8. **Grafana's sidecar imports dashboard ConfigMaps from `monitoring` only**,
   labelled `grafana_dashboard: "1"`.
9. **`Validate=false` must never be set** in an Application's `syncOptions`.
   ArgoCD sends `fieldValidation=Strict`, which is what catches a misspelled
   field on a Crossplane managed resource; with `Ignore` the field is dropped
   silently and the resource reports Ready with the setting missing.
