# Compatibility and version matrix

Every version below was checked against its upstream registry or repository
rather than taken from documentation. Where a finding changed the design, the
evidence is recorded with it — these are the facts the rest of the repository is
built on, and they are the first thing to re-verify on an upgrade.

---

## Pinned versions

Every version here was read back out of the manifests and requirements files
that actually deploy, not transcribed from notes.

### Cluster components

| Component | Version | Source | Install method |
|-----------|---------|--------|----------------|
| Kubernetes (EKS) | 1.34 | Provided by the EKS platform | — |
| KEDA | `2.21.0` | `kedacore/charts` | Helm, **from the platform repo** |
| Kubeflow Pipelines | `2.18.0` | `github.com/kubeflow/pipelines` | Kustomize, `env/platform-agnostic` + overlay |
| MySQL (KFP metadata) | bundled with KFP | `third-party/mysql` in the KFP manifests | Kustomize (transitive) |
| Argo Workflows | bundled with KFP | `third-party/argo` in the KFP manifests | Kustomize (transitive) |
| KServe CRDs | chart `v0.21.0` | `oci://ghcr.io/kserve/charts/kserve-crd` | Helm |
| KServe controller | chart `v0.21.0` | `oci://ghcr.io/kserve/charts/kserve-resources` | Helm |
| cert-manager | `v1.21.3` | `https://charts.jetstack.io` | Helm |
| MLflow | chart `1.11.7`, image digest-pinned | `community-charts/mlflow` + `burakince/mlflow` | Helm *(see finding 8)* |
| PostgreSQL (MLflow backend) | `17.6-alpine` | `docker.io/library/postgres` | StatefulSet *(see finding 8)* |

> The chart **renamed** at v0.17: `kserve` became `kserve-resources`, and the
> CRDs split into `kserve-crd`. Both are published at `v0.21.0`.

### Python, in the three images

One set of pins across all three images, with one exception noted below.

| Package | Version | Why pinned here |
|---------|---------|-----------------|
| base image | `python:3.12-slim-bookworm` **by digest** | A tag is rebuilt on Debian patches; the digest is what makes two builds of one commit identical |
| pandas | `2.3.3` | **Below 3.0 deliberately** — see finding 12 |
| numpy | `2.5.4` | |
| pyarrow | `26.0.1` | Parquet, for the reference data and KServe's payload logs |
| scikit-learn | `1.9.1` | pipeline and monitoring images |
| mlflow | `3.18.0` | pipeline image; full package, not `mlflow-skinny` — `mlflow.sklearn.log_model` is not in skinny |
| boto3 | `1.44.2` | pipeline and ingestion images |
| s3fs / fsspec | `2026.9.0` | monitoring image **only** — see finding 13 |
| evidently | `0.7.23` | monitoring image |
| prometheus-client | `0.26.0` | monitoring image |
| PyJWT[crypto] | `2.15.1` | ingestion image, for GitHub App assertions |
| requests | `2.34.2` | ingestion image |
| dvc[s3] | `3.67.1` | **isolated virtualenv** in the pipeline and ingestion images — see finding 13 |
| kfp (SDK) | `2.18.0` | CI only, matched exactly to the deployed server |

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

Removing those env vars is not the whole job, though. The base also ships a
Secret, `mlpipeline-minio-artifact`, holding `accesskey: minio` /
`secretkey: minio123` for the object store that `patches/remove-seaweedfs.yaml`
deletes, and `ml-pipeline-ui` reads it into `MINIO_ACCESS_KEY` /
`MINIO_SECRET_KEY`. `patches/remove-static-credentials.yaml` deletes the Secret
and those two env vars together — separately would leave the UI in
`CreateContainerConfigError`. It is behaviour-neutral: the frontend defaults
those two variables to the same literals in code, and for `s3://` artifacts it
takes the `fromNodeProviderChain()` branch that *absent* credentials select.

**One finding left deliberately unaddressed.** KFP's bundled MySQL runs with an
empty root password — `mysql-secret` carries `password: ""` and the Deployment
sets `MYSQL_ALLOW_EMPTY_PASSWORD: "true"`. That is upstream's default, not
something this overlay introduces. It is reachable only from inside the
`kubeflow` namespace, which the NetworkPolicy in `networkpolicy.yaml` fences —
though note that fence is inert until the VPC CNI NetworkPolicy controller is
enabled. Setting a real password means generating it, wiring it into
`mysql-secret` and into the API server's `DBCONFIG_PASSWORD`, and handling the
first-boot-versus-existing-volume case; worth doing, not done here. The
`no literal credentials` check in `scripts/verify.py` skips empty values for
exactly this reason, so this will not start failing CI on its own.

### 3b. The scikit-learn version is set by the serving runtime, not by us

The training image pickles the model; `kserve/sklearnserver` unpickles it. Those
are two different scikit-learn installations, and scikit-learn does not support
unpickling estimators across versions.

| | scikit-learn |
|---|---|
| `kserve/sklearnserver:v0.21.0` (`python/sklearnserver/uv.lock`) | **1.5.2** |
| `requirements/pipeline.txt`, `requirements/test.txt` | **1.5.2**, to match |

The mismatch was found at 1.9.1 against 1.5.2 and **it does not fail** —
measured, not assumed: the `Pipeline` loads, `.predict()` returns, and the only
output is one `InconsistentVersionWarning` per nested estimator (26 for this
model) carrying scikit-learn's own wording, *"This might lead to breaking code
or invalid results."*

That is the worst available failure mode here. This platform's claim is that the
object served is exactly the object that was scored; a silent numerical
divergence between the metrics a human promoted and the predictions production
returns breaks that claim while breaking nothing visible. The warnings land in a
pod log nobody reads.

So the pin follows the runtime, and `scripts/verify.py` asserts they stay
matched — in both directions, so bumping the chart without re-deriving the
version fails too. **To bump scikit-learn, bump the runtime first** and
re-derive from `python/sklearnserver/uv.lock` at the new chart tag.

The full test suite was re-run on 1.5.2: 350 passed, 5 skipped, unchanged.
`evidently` needs only `scikit-learn>=1.1.1`, so the monitoring image is free to
follow if uniformity is ever wanted; it is left at 1.9.1 because no artifact
crosses from it into serving, and changing it could move drift statistics.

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
- the `mlops-pipeline` IRSA trust policy accepts
  `system:serviceaccount:kubeflow:*`, which KFP needs because its object store
  resolves S3 credentials through the AWS SDK default chain (finding 3) rather
  than from a Secret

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

### 7. The ingestion event rule must be prefix-scoped, or it loops

The dataset flow is S3 upload → EventBridge → SQS → worker → Job → `dvc push`.
That `dvc push` writes to the **same bucket** the rule watches, so an unscoped
rule retriggers itself: ingest → push → object created → ingest.

The rule therefore matches only `raw/`, which is where uploads land, while DVC
writes its content-addressed objects under `files/md5/`. This is a correctness
requirement, not a tidiness one — without it the first upload produces an
unbounded ingestion loop that also burns a KFP run per iteration.

The target also carries EventBridge's own DLQ, which is a different mechanism
from the queue's redrive DLQ: EventBridge's catches events it could not deliver
to SQS at all, the redrive policy catches messages the worker failed to process.

### 8. Bitnami charts cannot satisfy the immutable-tag requirement

The obvious way to deploy PostgreSQL and MLflow is the Bitnami charts. They are
not usable here, and the reason is not a preference.

Since Bitnami's 2025 distribution change, the free `docker.io/bitnami/*`
repositories carry **only** `latest`. Every pinned version tag is gone:

```
docker.io/bitnami/postgresql:18.7.0              -> 404
docker.io/bitnami/postgresql:18.7.0-debian-12-r0 -> 404
docker.io/bitnami/postgresql:latest              -> 200
```

And the chart's own default reflects it:

```yaml
image:
  registry: registry-1.docker.io
  repository: bitnami/postgresql
  tag: latest          # <- the chart ships this
```

Versioned images moved to a paid "Bitnami Secure Images" subscription, with
older ones parked in `docker.io/bitnamilegacy/*`.

That is a direct conflict with two of this platform's rules — *use immutable
container image references* and *do not use mutable `latest` tags* — so the
charts are rejected rather than worked around.

> The EKS platform repository hit the same wall earlier and solved it in place:
> its Thanos Application sets `global.security.allowInsecureImages: true` and
> overrides the image to `quay.io/thanos/thanos`. That is a reasonable patch for
> one pre-existing component, but it is not a pattern worth repeating for two
> new ones.

**PostgreSQL** is therefore a plain StatefulSet on
`docker.io/library/postgres:17.6-alpine` (verified 200). For a single database,
a chart is indirection without benefit.

**MLflow needed more thought, because its own chart cannot be used.** MLflow
*does* publish an official chart — `oci://ghcr.io/mlflow/charts/mlflow:3.18.0`,
sourced from the mlflow repo and described as production-ready. It is the better
chart: `backendStoreUriFrom` reads the URI from a Secret, `serviceMonitor` and
`networkPolicy` are built in, and its default security context is already
non-root with a read-only root filesystem.

But it pairs with `ghcr.io/mlflow/mlflow`, which is built from a single
instruction — `pip install --no-cache mlflow==$VERSION`. Checking MLflow 3.18.0's
dependency metadata settles why that matters:

```
core deps:        sqlalchemy ✓   alembic ✓      (the ORM layer)
psycopg2-binary:  core=False     extras=['db']  (the PostgreSQL driver)
boto3:            core=False     extras=['extras', ...]
```

So the ORM is present and the driver is not, which is exactly why the chart can
document `postgresql://user:pass@host/db` as a supported backend while its image
cannot connect to one. The chart offers no pip-install hook.

That leaves three options: build an image, pair the official chart with a
third-party image nobody tests that combination against, or use a chart and
image maintained together. The third was chosen:

| Component | Source | Why |
|-----------|--------|-----|
| Chart | `community-charts/mlflow` `1.11.7` | `backendStore.postgres` and `artifactRoot.s3` are first-class values, not hand-assembled URIs |
| Image | `burakince/mlflow`, pinned by **digest** | Ships the drivers; the chart supports `digest`, which a tag cannot guarantee |

One honest caveat: the image's registry layer history is squashed, so the
presence of `psycopg2` and `boto3` could not be *proven* from the registry
alone — the chart exposing those backends as supported features is strong
evidence, but confirming it requires pulling and running the image.

Worth noting the chart's own bundled PostgreSQL points at
`bitnamilegacy/postgresql`, which independently confirms the finding above.

**One coupling to re-check on every chart bump.** `serviceMonitor.enabled: true`
makes this chart append `--expose-prometheus=/mlflow/metrics` to the server
command, at a path hardcoded in `templates/deployment.yaml`. MLflow calls
`os.makedirs` on that path at import time, while the chart's default container
securityContext sets `readOnlyRootFilesystem: true` and mounts only `/tmp` - so
the two defaults are mutually incompatible and the pod crash-loops on
`OSError: [Errno 30] Read-only file system: '/mlflow/metrics'`.

`gitops/mlflow/mlflow.yaml` mounts an emptyDir there to resolve it. If a future
chart version changes that hardcoded path, the mount stops matching and the
crash loop returns, so the check on a bump is one command:

```bash
helm template mlflow community-charts/mlflow --version <new> --values <ours> \
  | grep -e expose-prometheus -e 'mountPath: /mlflow'
```

The two paths must agree.

**CloudNativePG was considered for PostgreSQL** (operator `v1.30.1`,
`ghcr.io/cloudnative-pg/postgresql:17.6`, both properly versioned) and deferred.
It is the stronger answer once HA failover or scheduled base backups to S3
matter; for one MVP metadata database it is a second operator and a CRD for
capability this platform does not yet use. The MLflow backend store holds the
model registry — the mapping from a model version to its artifact URI — so it is
not throwaway data, but the platform's existing Velero schedule already captures
the PVC nightly. Revisit when that is no longer enough.

### 9. No Helm chart for Kubeflow Pipelines exists, and the S3 wiring is DIY

Kubeflow publishes no Helm chart. The only two on ArtifactHub are a 1-star stub
and `getindata/kubeflow-pipelines`, last updated 2022-08-22 at appVersion
`1.8.2` — KFP **v1**, a different product before the v2 rewrite of the pipeline
spec, SDK and backend. Kustomize is the upstream method, and upstream's own
README documents exactly what this repository does:

```
kubectl apply -k github.com/kubeflow/pipelines/manifests/kustomize/env/platform-agnostic?ref=2.18.0
```

The S3 patching is likewise not a workaround. Look at the env overlays upstream
ships:

```
cert-manager  dev-kind  dev  gcp  openshift  plain  platform-agnostic  ...
```

There is a **`gcp`** overlay. There is no **`aws`**. Google gets first-class
object-store wiring; every AWS user writes it themselves.

`awslabs/kubeflow-manifests` does offer an `rds-s3` deployment, and it does not
help here: it is *full* Kubeflow — Istio, Dex, dashboard, notebooks, Katib — and
its latest release is `v1.7.0-aws-b1.0.3`, i.e. Kubeflow 1.7, carrying KFP ~2.0
rather than 2.18.

**Full Kubeflow was considered and rejected.** Its `common/` directory —
mandatory prerequisites, not optional add-ons — is `cert-manager dex istio
knative kubeflow-namespace kubeflow-roles oauth2-proxy user-namespace`. Istio
*and* Knative are both required, so "full Kubeflow with the ALB instead of
Istio" is not available; the most you can do is front the Istio ingress gateway
with an ALB, because Kubeflow's authorization model is mesh-internal (Dex and
oauth2-proxy inject a `kubeflow-userid` header that components trust, enforced
by Istio AuthorizationPolicies). It would also mean deploying KServe twice in
conflicting modes — this platform runs it in `Standard` precisely to avoid
Knative — and `oauth2-proxy`, which the MVP scope rules out.

The `pipeline` application installed here is the same component full Kubeflow
deploys, so adopting the full distribution later is additive rather than a
rewrite.

### 10. Only *some* Kustomize patches fail loudly

The overlay patches a remote base, and the two patch forms behave differently
when an upstream rename makes a target stop matching. Tested rather than
assumed:

| Form | Target missing |
|------|----------------|
| `patches: [{path: ...}]` — strategic merge, no selector | **Build fails**: `error: no resource matches strategic merge patch ...` |
| `patches: [{target: ..., patch: ...}]` — JSON6902 with a selector | **Silently ignored** — exit 0, output unchanged, no warning |

The three patches in `kustomization.yaml` are the first form, so they police
themselves: rename `seaweedfs` or the `ml-pipeline` Deployment upstream and the
build fails before anything deploys.

The seven patches in the ApplicationSet are the second form, and they are the
exposure — they carry the region and all six IRSA annotations. They have to be
inline, because only an inline `patch:` string can be templated by the
ApplicationSet from the cluster Secret. If upstream renames ServiceAccount
`argo`, the patch quietly no-ops, the annotation is absent, and pipeline *steps*
fail on artifact upload with a 403 while the KFP UI looks healthy.

There is a second gap no patch covers: kustomize erroring proves only that *the
thing being patched still exists*, never that *the result is still correct*.

**This gap is currently unguarded.** A script used to assert the rendered
output had the properties the patches are meant to produce; it has been removed.
On every KFP version bump, render the overlay and check these by hand:

```bash
kustomize build kustomize/kubeflow > /tmp/rendered.yaml
```

| Property | Why it matters if the patch silently no-ops |
|---|---|
| SeaweedFS absent | artifacts go to in-cluster storage instead of S3, and KFP looks healthy |
| the four host/credential env vars removed | the server keeps talking to SeaweedFS |
| `fromEnv` artifact providers | credentials are read from a Secret rather than the IRSA chain |
| Argo's `useSDKCreds: true` | the workflow controller cannot assume the role |
| six IRSA annotations | steps fail on artifact upload with a 403 |
| the five NetworkPolicies | the namespace is open |
| no static credentials anywhere | a long-lived key ends up in the cluster |

A patch whose target matches nothing is silently ignored, so `kustomize build`
succeeding proves only that the patched objects still exist — never that the
result is still correct.

### 11. Standalone KFP has no authentication, so the NetworkPolicy *is* the control

The `platform-agnostic` overlay is single-user. `USERID_HEADER: kubeflow-userid`
appears in `pipeline-install-config` but is inert — upstream's own comment says
those keys "are only consumed by the multi-user overlay; in single-user installs
they are ignored." There is no auth proxy and the API is plain HTTP on
`ml-pipeline:8888`.

Kubernetes RBAC does not close this. KFP's API is not the Kubernetes API, so a
ServiceAccount and Role govern who may `port-forward` or `exec` — not who may
upload a pipeline, trigger a run, or delete every experiment once they can reach
the Service.

Nothing is exposed externally: all Services are ClusterIP and the overlay
renders no Ingress. But without a policy, **every pod in the cluster** can drive
the API, including SimpleTimeService in the platform's demo namespace.

So access control is network position, and `kustomize/kubeflow/networkpolicy.yaml`
constrains it: default-deny ingress, re-opened for the namespace itself (KFP is
13 Deployments in constant conversation), `arc-runners` (CI), `mlops-system`
(the ingestion worker), and `monitoring` (Prometheus).

**This is why in-cluster CI runners matter.** The only client that must reach KFP
already lives in the cluster, so KFP needs no Ingress, no public exposure and no
credentials. A GitHub-hosted runner would force KFP to be exposed, which would
then demand real authentication in front of it.

Ingress only — a default-deny **egress** was considered and rejected. KFP's pods
need S3 over the NAT gateway, the Kubernetes API (Argo creates a pod per
pipeline step), and DNS, so an egress fence is far more likely to break the
platform than to protect it, against a threat (KFP exfiltrating data) much less
pressing than the one addressed here.

> **These policies are not enforced by default.** The VPC CNI NetworkPolicy
> controller is off, and the EKS platform keeps enabling it a deliberate
> two-step change: `enableNetworkPolicy = "true"` on the vpc-cni addon plus a
> `terraform apply`, then the manifests. Both are needed.
>
> The API server accepts `NetworkPolicy` objects whether or not a controller
> implements them, so their presence is not evidence of enforcement. Check for
> the agent instead:
>
> ```bash
> kubectl get ds -n kube-system aws-node \
>   -o jsonpath='{.spec.template.spec.containers[*].name}'
> ```
>
> Until then the fence is the *declared* posture, reviewed in Git and ready to
> take effect the moment the controller is turned on — but the live cluster is
> unfenced, and this document says so rather than implying otherwise.

---

### 12. Evidently 0.7.23 cannot import on pandas 3.x

This is why pandas is pinned below 3.0 for **every** image, not just the
monitoring one.

```python
# evidently/legacy/tests/data_integrity_tests.py:11
from pandas.core.dtypes.common import infer_dtype_from_object
```

pandas 3.0 removed that symbol. On pandas 3.1.1 the monitoring image cannot
`import evidently` at all:

```
ImportError: cannot import name 'infer_dtype_from_object'
from 'pandas.core.dtypes.common'
```

Evidently's own metadata declares `pandas[parquet]>=1.3.5` with no upper bound,
so pip resolves pandas 3.x happily and the failure appears at import time
rather than install time.

Splitting the pin — pandas 3 for training, pandas 2 for monitoring — is not
done. Training and monitoring read the same files and must agree on how those
files parse. Training metrics are identical on both to four decimal places
(`f1=0.8889`, `roc_auc=0.9723`), so one conservative pin costs nothing
measurable.

A second consequence worth knowing before trying to slim the monitoring image:
**plotly cannot be removed.** Evidently hard-requires it, and
`evidently/legacy/renderers/html_widgets.py` imports `plotly.graph_objs` at
module load, reached from the metrics import chain. Uninstalling it makes the
image 236 MB smaller and then fails on first use. Of evidently's 26 mandatory
dependencies, plotly, statsmodels, nltk, litestar and uvicorn are all present
because the same package also ships a UI and a service mode. ~1.5 GB is what
this stack costs.

---

### 13. `dvc[s3]` and `boto3` cannot coexist, and pip does not say so

`dvc[s3]` pulls `s3fs`, which pulls `aiobotocore`, which pins
`botocore<1.43.118`. `boto3==1.44.2` requires `botocore>=1.44.2`. There is no
resolution.

What makes this worth documenting is the failure mode. pip does not report a
conflict; it backtracks through years of boto3 releases looking for one that
fits, reaches a version old enough to have no wheel, tries to build it from
source, and dies:

```
AttributeError: module 'configparser' has no attribute 'SafeConfigParser'
```

That error names `configparser` — removed in Python 3.12 — and mentions neither
boto3 nor dvc. A local virtualenv hides the problem, because installing incrementally
produces only a warning — it appears the first time the image is built from a
clean environment.

The fix follows the real coupling rather than fighting the resolver. Both the
worker and the pipeline steps invoke `dvc` as a **subprocess** and never import
it, so its dependency tree has no business in the application environment:

```dockerfile
RUN python -m venv /opt/dvc  && /opt/dvc/bin/pip install -r requirements/dvc.txt  && ln -s /opt/dvc/bin/dvc /usr/local/bin/dvc
```

Resolved separately, dvc gets `botocore 1.43.117` and the application keeps
`1.44.2`. Verified in-image: `aiobotocore` is absent from the application
environment and `dvc --version` works.

The monitoring image is the exception that proves the rule — it installs s3fs
and **no boto3**, so aiobotocore conflicts with nothing. That is also why the
drift exporter lists S3 objects through s3fs rather than boto3.

---

### 14. KServe v0.21 writes payload logs to S3 itself — no receiver needed

No receiver service is needed: v0.21's logger batches and uploads to blob
storage itself. From `pkg/logger/` in the KServe repository:

```
store.go                  S3Storage StorageStrategy = "s3"   (also s3a, gcs, azure)
marshaller_parquet.go     parquet.NewGenericWriter[logRecord]
batch_size.go             batching by count
batch_timed.go            batching by interval
```

**But `storage` is mandatory, and omitting it does not fall back.** This is the
least discoverable thing in this document, and reading it wrong cost a working
drift pipeline twice.

The agent constructs a store only when `--log-store-path` is non-empty:

```go
// cmd/agent/main.go
if logStorePath != nil && *logStorePath != "" {
    store, err = kfslogger.NewStoreForScheme(logUrlParsed.Scheme, *logStorePath, marshaller, log)
}
```

That flag comes from `loggerConfig.Store`. There is a cluster-wide default for
it, in the `logger` key of `inferenceservice-config` — and this is the trap:

```go
// pkg/webhook/admission/pod/agent_injector.go
if isvc != nil && isvc.Spec.Predictor.Logger != nil {
    loggerConfig.Store = isvc.Spec.Predictor.Logger.Storage      // unconditional
    if isvc.Spec.Predictor.Logger.MarshallerURL != nil { ... }    // nil-guarded
    if isvc.Spec.Predictor.Logger.BatchSize != nil { ... }        // nil-guarded
    if isvc.Spec.Predictor.Logger.BatchInterval != nil { ... }    // nil-guarded
}
```

Compare the first assignment with the three beneath it. `MarshallerURL`,
`BatchSize` and `BatchInterval` fall back to the ConfigMap when absent from the
isvc. **`Store` does not** — it is assigned unconditionally, so an
InferenceService that carries a `logger` block at all and does not declare
`storage` overwrites the cluster-wide value with `nil`.

So configuring the store cluster-wide is a dead end. It applies cleanly, shows
the right JSON in `kubectl get cm inferenceservice-config -o jsonpath='{.data.logger}'`,
and is discarded for every InferenceService that logs anything. The symptom is
the agent accepting batches and dropping them:

```
{"severity":"ERROR","caller":"logger/dispatcher.go:55",
 "message":"Logger store not configured, cannot store batch"}
```

in the predictor's `agent` container and nowhere else. The InferenceService
stays Ready, predictions are correct, `observations/` stays empty, and the drift
dashboard reads `No data`.

Two detours are recorded here because both looked correct and neither was. A
second ArgoCD Application owning just `data.logger` cannot work — ownership
lives in the single-valued `argocd.argoproj.io/tracking-id` annotation, so two
Applications fight rather than merge, and `ignoreDifferences` does not help.
Vendoring the whole ConfigMap does avoid that fight, and it also configures
nothing, for the reason above. The working configuration is one block:

```yaml
logger:
  mode: all              # enum: all | request | response
  url: s3://nabeem-fraud-detection-artifacts/observations
  storage:
    path: payloads
    parameters:
      format: parquet
    key: credentials     # required by the validator, ignored by the controller
  batchSize: 100
  batchInterval: 60s
```

`format` is load-bearing: the default is `json`, and `payloads.py` filters on
`.endswith(".parquet")`, so the wrong format writes objects the consumer skips
without complaint. `path` only has to be non-empty — its value becomes an extra
key segment. All of these are in the v0.21.0 CRD schema
(`logger.storage: {path, parameters, key, serviceAccountName}`), so none is
pruned on apply.

**`key` is required by the webhook and unused by the controller.** Supplying
`storage` without all three sub-fields fails the sync, not the pod:

```go
// pkg/apis/serving/v1beta1/component.go — validateLogger
if logger.Storage.Path == nil || logger.Storage.Parameters == nil || logger.Storage.StorageKey == nil {
    return errors.New(InvalidLoggerStorageConfigError)
}
```

```
admission webhook "inferenceservice.kserve-webhook-server.validator"
denied the request: invalid logger storage configuration (retried 5 times)
```

The message names none of the three fields, and `key` is the one most easily
missed — because the injector only ever *defaults* `StorageKey`, to
`constants.LoggerDefaultStorageKey` = `"credentials"`, and never reads it
again. So it is mandatory at admission and inert at runtime. `credentials`
names a key inside `storageSpecSecretName` for deployments that authenticate
the log store with a Secret; this platform uses IRSA on the predictor's
ServiceAccount, so no Secret is involved and the value only has to be present.

Two details that shape the consumer, both read out of the source rather than
assumed:Two details that shape the consumer, both read out of the source rather than
assumed:

**The payload is base64 in one column.** The parquet schema is the `logRecord`
struct — `url, bytes, contentType, reqType, id, sourceUri, inferenceService,
namespace, component, endpoint, metadata, annotations, certName,
tlsSkipVerify`. The inference body is in `bytes`, base64-encoded
(`base64.StdEncoding.EncodeToString`). It is **not** a feature table, which is
why `src/monitoring/payloads.py` exists.

**There is no date partitioning.** The object key is

```
<prefix>/<namespace>/<inferenceService>/<component>/payloads/<id>-<request|response>.parquet
```

keyed by request id. Selecting "the last six hours" therefore means listing the
prefix and filtering on `LastModified`, so the listing cost grows with object
count. That is why the bucket lifecycle expires `observations/` at 30 days
rather than a year — the dominant cost of keeping these is
the listing, not the storage.

**IAM consequence.** The logger runs inside the predictor pod, so it carries
the serving role, which was strictly read-only. It now has `s3:PutObject`
scoped to `arn:aws:s3:::*/observations/*`. One action, one prefix, still gated
on the bucket tag — but the predictor is no longer read-only, and that is a
real change rather than a nit.

---

### 15. `runtime` and `protocolVersion` belong on `.model`, not `.predictor`

Written one level up they are **silently dropped** by the API server's schema
pruning. No error, no warning; autoSelect then runs as though nothing had been
specified.

```yaml
spec:
  predictor:
    model:
      runtime: kserve-sklearnserver    # correct
      protocolVersion: v1              # correct
```

This matters because of what autoSelect picks. Both runtimes claim
`modelFormat: sklearn`:

| Runtime | priority | protocols |
|---------|---------|-----------|
| `kserve-sklearnserver` | 1 | v1, v2 |
| `kserve-mlserver` | 2 | **v2 only** |

MLServer wins on priority, and it serves v2 only — so the payload bodies the
logger records would change shape from `{"instances": [...]}` to
`{"inputs": [...]}` without anything in the manifest changing. The decoder
handles both, but a monitoring path whose input shape can shift under it is not
one to depend on. Every field in the InferenceService was validated against the
v0.21.0 CRD schema; the misplacement above was caught that way, not by review.

**Model format.** `sklearnserver/model.py` accepts `.joblib`, `.pkl` and
`.pickle`, loads with `joblib.load`, and **errors if `model_dir` holds more
than one** such file. An MLflow sklearn artifact directory contains exactly one
(`model.pkl`; `MLmodel`, `conda.yaml` and the env files are not model
extensions), so `storageUri` can point straight at it with no re-export step.

---

### 16. The KFP SDK cannot compile a module using PEP 563 annotations

`from __future__ import annotations` turns every annotation into a string, and
KFP resolves annotations at runtime to decide what is a parameter and what is
an artifact. With it in effect, `Output[Dataset]` arrives as the literal text
`"Output[Dataset]"`:

```
TypeError: Artifacts must have both a schema_title and a schema_version,
separated by `@`. Got: str
```

The error names neither the import nor the parameter responsible.
`pipelines/fraud_detection.py` carries a comment saying so, because the import
is reflexive in modern Python and would otherwise be added back.

---

### 17. KEDA's SQS scaler counts in-flight messages by default

`scaleOnInFlight` defaults to **true**, meaning queue depth is
`ApproximateNumberOfMessages + ApproximateNumberOfMessagesNotVisible`.

For a ScaledJob that is actively wrong. A message being processed stays
invisible for the worker's 900 s visibility timeout, so KEDA would keep seeing
depth ≥ 1 for the whole run and start a **second** Job on top of the first —
the concurrent push that `maxReplicaCount: 1` exists to prevent. The setting is
load-bearing:

```yaml
scaleOnInFlight: "false"
```

`identityOwner` is also documented as deprecated since KEDA v2.13, so the
`TriggerAuthentication` uses `podIdentity: {provider: aws}` and lets the
operator's own EKS Pod Identity association supply credentials.

---

### 18. ESO's GitHub generator exists, and is still the wrong tool here

External Secrets has a `GithubAccessToken` generator
(`generators.external-secrets.io/v1alpha1`) that mints App installation tokens
into a Secret. It would have meant no token-minting code at all.

It is not used, for a reason the generator's own documentation states:

> "Github tokens expire after 60 minutes by default and this is
> non-configurable, make sure you choose a refreshInterval that is below this
> number."

A cached token is therefore always racing its own expiry, and a Job that starts
inside the gap gets a dead credential and fails after already downloading a
dataset. The worker mints a token per Job instead — it runs for about a minute,
so the token is always fresh and never persists in a Secret. The generator's
documented examples also target `external-secrets.io/v1`, while this platform
runs ESO 0.10.7 on `v1beta1`.

---

## Considered and deferred: namespace-bootstrap-operator

[namespace-bootstrap-operator](https://github.com/Beem0807/namespace-bootstrap-operator)
would cover more of this platform's needs than `charts/namespaces` does. Its
`NamespaceProfile` renders a namespace plus a ResourceQuota, a LimitRange,
NetworkPolicies, and Pod Security Admission labels, and the two fields that
matter here both exist:

- `allowIngressFromNamespaces` — needed so a default-deny namespace still
  permits Prometheus to scrape from `monitoring`
- `allowKubeAPI` — needed by the ingestion worker, which creates Jobs through
  the Kubernetes API

It also handles a trap the chart cannot: a ResourceQuota constraining
`requests.cpu` makes requests **mandatory** for every pod in the namespace, so a
quota without a matching `limitRange.defaultRequest` rejects any pod that omits
them. That coupling is why `resourceQuota` is left empty here.

Not adopted for now, for three reasons rather than one:

1. **It is platform infrastructure, not an MLOps concern.** A CRD plus a
   controller belongs in the EKS repository, which makes it a third repository
   to wire into the deployment.
2. **The image is `docker.io/nabeemdev/namespace-bootstrap-operator:latest`** —
   a mutable tag, which this platform's own rules forbid. It would need a pinned
   digest first.
3. **Version skew.** `dist/chart` is at `0.2.0` while the git tags are `v0.1.0`
   and `helm-0.1.0`, and neither the image nor the chart could be confirmed as
   published from here.

Revisit when the NetworkPolicy work in section 15 of the spec is implemented —
at that point the operator is the natural answer, and hand-written
NetworkPolicies in `gitops/` are the alternative being chosen against.

---

## Required EKS platform capabilities

This repository is a **consumer**. It installs none of the following and will
not reconcile without them.

| Capability | Provided by | Consumed as |
|------------|-------------|-------------|
| EKS cluster, Kubernetes 1.34 | `eks-gitops-platform` Terraform | — |
| ArgoCD + the `mlops` AppProject | `eks-gitops-platform`, `optional/mlops/` | This repo's Applications |
| Crossplane + AWS providers (S3, ECR, SQS, EventBridge) | `eks-gitops-platform`, `gitops/infrastructure/` | Claims in `infrastructure/crossplane/claims/` |
| `mlops-pipeline` IRSA role (read/write) | `eks-gitops-platform`, `terraform/mlops-workload-irsa.tf` | ServiceAccount annotations in `mlops-system` and `kubeflow` |
| `mlops-serving` IRSA role (read-only) | `eks-gitops-platform`, `terraform/mlops-workload-irsa.tf` | ServiceAccount annotations in `mlops` |
| ARC controller + `platform-runners` scale set | `eks-gitops-platform`, `gitops/ci/` | `runs-on: platform-runners` |
| Prometheus, Thanos, Grafana, Alertmanager | `eks-gitops-platform`, `gitops/monitoring/` | ServiceMonitors, rules, dashboard ConfigMaps |
| Fluent Bit + Loki | `eks-gitops-platform`, `gitops/logs/` | Automatic — stdout is collected |
| AWS Load Balancer Controller, ExternalDNS, ACM wildcard | `eks-gitops-platform`, `gitops/networking/` | Ingress annotations |
| External Secrets Operator + `aws-secrets-manager` ClusterSecretStore | `eks-gitops-platform`, `gitops/secrets/` | ExternalSecrets |

### Compatibility assumptions

0. **The `mlops` AppProject permits the platform repository as a source.** This
   repository references `charts/raw` and `charts/namespaces` from
   `eks-gitops-platform` rather than duplicating them. Both are a published
   interface: moving or renaming either path breaks this repository.
1. **The `mlops` AppProject permits what this repo deploys.** It allows the
   `mlops`, `mlops-system`, and `monitoring` namespaces, and the cluster-scoped
   kinds `Namespace`, `CustomResourceDefinition`, `ClusterRole`,
   `ClusterRoleBinding`, `MutatingWebhookConfiguration`, and
   `ValidatingWebhookConfiguration`. Deploying a component that needs anything
   else — an `APIService`, say — requires a change in the EKS repository first.
2. **Namespaces are created by this repo** — `kubeflow`, `mlops-system`, and
   `mlops`, at sync wave -1, using the platform's `charts/namespaces` chart with
   this repository's own values. They are deliberately not in the platform's
   shared namespace list, which is applied to every EKS deployment including
   EKS-only ones.
3. **Crossplane activation covers S3, ECR, SQS, and EventBridge.** The
   activation policy serves `*.s3.aws.m.upbound.io`,
   `*.ecr.aws.m.upbound.io`, `*.sqs.aws.m.upbound.io`, and
   `*.cloudwatchevents.aws.m.upbound.io`. Any other AWS service — RDS, for
   example — fails with `no matches for kind` until the EKS repo activates it.

   EventBridge is `cloudwatchevents`, not `eventbridge`: upjet derives API
   groups from Terraform resource names, and an EventBridge rule is
   `aws_cloudwatch_event_rule`.
4. **Only the namespaced Crossplane API works** (`*.aws.m.upbound.io`). The
   cluster-scoped variants are deliberately not activated.
5. **Both IRSA roles grant access by tag.** Their policies are scoped to
   resources carrying `Workload=mlops`, so every Crossplane claim here must set
   that tag or the workload gets `AccessDenied` — with a perfectly healthy
   Crossplane status, because provisioning succeeded and only the data-plane
   access failed.
6. **There are two roles, split read/write from read-only, on a namespace
   boundary.** Which one a pod gets is decided by where it runs:

   | Namespace | Role | Permissions |
   |-----------|------|-------------|
   | `mlops-system`, `kubeflow` | `mlops-pipeline` | S3 read/write + SQS |
   | `mlops` | `mlops-serving` | S3 **read-only**, no SQS |

   The KServe predictor therefore cannot write or delete anything — it runs
   model code and serves external requests, so it holds only what it needs to
   download a model artifact.

   Trust is a namespace wildcard (`StringLike system:serviceaccount:<ns>:*`), so
   this repository names its own ServiceAccounts freely. But the wildcard is
   only *permission to assume* — the actual grant is the
   `eks.amazonaws.com/role-arn` annotation on a ServiceAccount, so an
   unannotated pod gets no credentials.

   Practical consequence: **a workload that needs to write must not be placed in
   the `mlops` namespace.** The failure is a read-only `AccessDenied` at runtime,
   not a deployment error.
7. **Prometheus discovers ServiceMonitors cluster-wide** but PodMonitors need a
   `release: prometheus` label. PrometheusRules likewise.
8. **Grafana's sidecar imports dashboard ConfigMaps from `monitoring` only**,
   labelled `grafana_dashboard: "1"`.
8a. **The KFP NetworkPolicies are declared, not enforced.** The namespace ships
   a default-deny ingress fence, but the VPC CNI NetworkPolicy controller is
   **off** by default and the EKS platform keeps enabling it a deliberate
   two-step change. Until step 1 is applied, every pod in the cluster can still
   reach the unauthenticated KFP API. `kubectl get networkpolicy` proves
   nothing — the API server accepts the objects regardless.
9. **Enabling MLOps installs a cluster-wide cert-manager.** It has no
   watch-scope option, so it reconciles `Certificate` and `Issuer` resources in
   every namespace. If the EKS platform ever needs cert-manager it should own
   it, and `gitops/cert-manager/` here should be removed — two releases would
   otherwise contend for the same cluster-scoped CRDs and webhook
   configurations.
10. **`Validate=false` must never be set** in an Application's `syncOptions`.
   ArgoCD sends `fieldValidation=Strict`, which is what catches a misspelled
   field on a Crossplane managed resource; with `Ignore` the field is dropped
   silently and the resource reports Ready with the setting missing.
