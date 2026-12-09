# Demo trade-offs

Deliberate shortcuts taken for a demonstration environment. Each entry says what
was simplified, what breaks because of it, and what the production-ready
alternative is — so the boundary between this and something you would run for
real is explicit rather than discovered.

Mirrors the same section in
[eks-gitops-platform](https://github.com/Beem0807/eks-gitops-platform/blob/main/docs/design-decisions.md#demo-trade-offs).

---

## In-cluster PostgreSQL for the MLflow backend store

A single-replica StatefulSet with a 10 GiB `gp3` PVC.

**What this costs you.** No HA — a node failure takes MLflow's experiment
history and model registry offline until the pod reschedules and the EBS volume
reattaches. No point-in-time recovery: the only backup is the platform's nightly
Velero schedule, so the worst case is losing up to 24 hours of experiment
metadata. That metadata includes the mapping from a registered model version to
its artifact URI, so losing it means a deployed `InferenceService` still serves
but you can no longer say which run produced the model it is serving.

**Production.** Amazon RDS for PostgreSQL — Multi-AZ, automated backups, and
point-in-time recovery. Provisioned through Crossplane for consistency with the
rest of this repository, which needs three changes in the platform repo:

1. install `provider-aws-rds` in `gitops/infrastructure/crossplane/crossplane-providers.yaml`
2. give it a role and a Pod Identity association in `terraform/crossplane.tf`
3. add `*.rds.aws.m.upbound.io` to the activation policy

Then replace the StatefulSet in `gitops/postgres/` with an RDS `Instance` claim
plus a `SubnetGroup`, and point MLflow's `--backend-store-uri` at the endpoint.
MLflow needs no change beyond the connection string.

[CloudNativePG](https://cloudnative-pg.io/) is the middle option if the database
should stay in-cluster: properly versioned images, HA failover, and scheduled
base backups to S3. It was evaluated and deferred — see
[compatibility.md finding 8](compatibility.md#8-bitnami-charts-cannot-satisfy-the-immutable-tag-requirement).

---

## Kubeflow Pipelines' bundled MySQL

KFP's `platform-agnostic` overlay ships a single MySQL pod, which this
repository keeps rather than replacing.

**What this costs you.** Same shape of risk as above, for pipeline and run
metadata rather than experiments: one replica, no HA, no point-in-time recovery.

Upstream *does* configure persistence — the `platform-agnostic` overlay renders a
20 GiB `mysql-pv-claim` mounted at `/var/lib/mysql`, with no `storageClassName`
set, so it binds to the cluster default (`gp3`). Run history therefore survives a
reschedule without any patch from this repository. What it does not survive is
loss of the volume, for which the only cover is the platform's nightly Velero
schedule.

**Production.** RDS again, via the same provider work. KFP reads its database
connection from the `pipeline-install-config` ConfigMap and a `mysql-secret`, so
pointing it at RDS is a configuration change rather than a manifest rewrite.

Note that KFP on **PostgreSQL** is also supported, via the
`platform-agnostic-postgresql` overlay — which would let one RDS instance back
both KFP and MLflow. That is attractive in production and was not chosen here;
the reasoning is in [compatibility.md finding 1](compatibility.md#1-two-databases-deliberately-mysql-for-kfp-postgresql-for-mlflow).

---

## Single replica for every stateful component

PostgreSQL, MySQL, the MLflow server and the drift exporter each run one pod.

The ingestion worker is **not** in that list, and is worth distinguishing: it
is a KEDA `ScaledJob`, so at rest it runs **zero** pods. KEDA creates one Job
when a message lands and the Job exits when the queue is drained. There is no
standing replica to be a single point of failure.

**What this costs you.** For the four above, each is a single point of failure
and a rolling update is a brief outage rather than zero-downtime.

The exporter's single replica is deliberate rather than a shortcut: two
replicas would each recompute the same comparison and publish the same series
from two scrape targets, doubling the S3 listing cost to produce identical
numbers. Losing it loses drift *visibility*, not drift detection history —
Thanos keeps what was already scraped, and
`fraud_drift_report_age_seconds` is what alerts on the gap.

**Production.** The MLflow server is stateless — scale it out behind its
Service and it is genuinely HA. The databases need the RDS or CloudNativePG
path above.

The ingestion worker is capped at one concurrent Job (`maxReplicaCount: 1`)
because each run ends in a push to `main`, and two concurrent workers would
have one push rejected. Raising it is safe but wasteful rather than dangerous:
the losing push fails, its SQS message stays queued, the visibility timeout
returns it, and the retry re-clones from the new tip — costing a wasted
download, not a corrupt state.

Idempotency does **not** come from Job naming. It comes from the ledger
committed at `data/raw/ingested.json`, keyed by `<object key>@<etag>`: SQS is
at-least-once, so a batch will occasionally arrive twice, and the worker checks
that ledger before doing any work. Keeping the record in Git rather than a
database means there is no state to restore if the worker is rescheduled, and
the same file a reviewer reads is the one the worker trusts.

---

## The Kubeflow network fence is declared but not enforced

`kustomize/kubeflow/networkpolicy.yaml` default-denies ingress to the KFP
namespace and re-opens it for `arc-runners`, `mlops-system`, `monitoring`, and
the namespace itself.

**What this costs you.** Nothing enforces it yet. The VPC CNI NetworkPolicy
controller is off, and the EKS platform keeps enabling it a deliberate two-step
change, so on a default cluster every pod — including SimpleTimeService in the
platform's own demo namespace — can still reach `ml-pipeline:8888` and upload a
pipeline, trigger a run, or delete every experiment.

This is the most dangerous kind of gap, because `kubectl get networkpolicy -n
kubeflow` lists five policies and looks reassuring. The API server accepts
NetworkPolicy objects whether or not any controller implements them.

**Production.** Apply step 1 — `enableNetworkPolicy = "true"` on the vpc-cni
addon — and confirm with:

```bash
kubectl get ds -n kube-system aws-node \
  -o jsonpath='{.spec.template.spec.containers[*].name}'
```

The `aws-network-policy-agent` container appears only when the controller is
on. Then test the fence rather than trusting it: exec into a pod in an
unlisted namespace and confirm `curl ml-pipeline.kubeflow.svc:8888` fails.

---

## No authentication in front of Kubeflow Pipelines or MLflow

Access is restricted by network position rather than by identity: neither has a
public Ingress, and both are reached by `kubectl port-forward`.

**What this costs you.** Anyone with `kubectl` access to the namespace has full
read and write access to pipelines, experiments, and the model registry. There
is no audit trail of who promoted a model.

This is a deliberate MVP boundary, and it is worth being precise about one thing:
**Kubeflow's authentication does not protect MLflow.** They are separate
services with separate (absent) auth. Securing one does nothing for the other.

**Production.** OIDC at the ALB, or an authenticating proxy in front of each
service, wired to the same identity provider — and KFP multi-user mode, which is
a different overlay (`platform-agnostic-multi-user`) rather than a configuration
flag, and brings a dependency on an auth proxy injecting the
`kubeflow-userid` header.

---

## The inference endpoint is public, bounded by source IP

The InferenceService's ALB is `internet-facing`. That is the one place this
platform exposes something to the internet that has no authentication of its
own, so it is worth being exact about what bounds it and what does not.

KServe Standard mode puts nothing in front of the predictor - the ALB forwards
straight to it. There is no token, no API key, no mTLS. Access is bounded by
`alb.ingress.kubernetes.io/inbound-cidrs`, which the ApplicationSet reads from
the `mlops-demo-inbound-cidrs` annotation on the ArgoCD cluster Secret, so the
security group admits one address.

That is the same principle the section above states for Kubeflow and MLflow -
**network position rather than identity** - and the same honest limitation: it
authenticates a route, not a caller.

**What this costs you.** The bound is operational, not architectural. Nothing
in the cluster notices if the annotation is wrong, and an ISP reassigning the
address silently locks you out rather than letting anyone in - which is the
right direction to fail, but means the endpoint is unreachable at the moment
you want to demonstrate it. `scripts/verify.py` fails the build if the manifest
pairs `internet-facing` with no bound at all; it cannot check what the cluster
Secret actually says.

**Why it matters more than an open read-only UI would.** Two reasons, and
neither is data theft - the payload is PCA components `V1`-`V28` plus `Amount`,
so there is nothing personal in a request.

First, unlimited query access to a fraud classifier is an oracle. It lets an
attacker binary-search the decision boundary and construct transactions that
score under it, which defeats the model rather than merely copying it. Query
budget is the binding constraint on that attack, which is why bounding who may
query is the control, and why returning bare labels rather than probabilities
(what `.predict()` already does) matters: every extra bit per response speeds
extraction.

Second, `spec.predictor.logger` writes every request to
`s3://.../observations/`, and the drift exporter computes drift from exactly
that prefix. An open endpoint is therefore a writable channel into this
platform's monitoring input - enough to fire a false
`FraudTransactionAmountDrift` or to bury a real one under volume.

**Production.** A model endpoint is not user-facing. The shape is:

```
end user -> application (authenticates the user, applies policy)
         -> predictor (private)
```

The fraud model is a dependency of a payments service, not a product. The
service holds the session, authorises the user, calls the predictor over
in-cluster DNS or an internal ALB, and applies the decision threshold itself.
The predictor's threat model becomes "which workloads may call me", answered
with `scheme: internal` or no Ingress at all, a NetworkPolicy admitting only
the calling namespace, and mTLS from a service mesh so the caller has a
cryptographic identity rather than an IP.

AWS's own managed inference is the reference point: a SageMaker real-time
endpoint and a Bedrock model both have **no public URL**. You invoke them
through the AWS API with SigV4-signed requests authorised by IAM, optionally
inside your VPC. Neither added OAuth to a public hostname; both made the
endpoint private and reused an existing identity system. Self-managing KServe
means rebuilding that property with a mesh or a gateway.

Where an endpoint genuinely must be externally reachable - a multi-tenant ML
API, a partner integration - the public component is a gateway, not the ALB:

```
internet -> API Gateway / Kong / Apigee  (public)
         -> VPC Link -> internal ALB -> KServe
```

The gateway owns what the model should not: OAuth2 client-credentials JWTs for
machine-to-machine callers (not the OIDC redirect flow, which is for browsers),
per-tenant API keys, usage plans and quotas, request-schema validation, WAF.
Quotas there are a **security** control and not only a cost one, for the
extraction reason above. Two further controls are specific to ML and have no
equivalent in ordinary API hardening: flagging callers whose requests sweep a
feature monotonically instead of resembling the production distribution, and
tagging payload logs by caller identity so a single tenant can be excluded from
the drift corpus rather than silently shaping it.

**Deliberately not added here: a NetworkPolicy on `mlops`.** It would be the
right production control and the wrong addition to this repository. The VPC CNI
NetworkPolicy controller is off - the section above explains why that makes an
unenforced policy the most dangerous kind of gap - and with
`target-type: ip` the ALB connects directly to pod IPs from the VPC, so a
correct policy has to admit load-balancer traffic by CIDR. A policy that is
both unenforced and plausibly wrong reassures a reader for nothing. Enable the
controller first, then write it, then test the fence.

---

## Payload logging is asynchronous and best-effort

Production inputs reach the drift job through KServe's **own** inference
logger, which marshals batches to Parquet and uploads them to
`s3://nabeem-fraud-detection-artifacts/observations/` itself. There is no receiver
service: `pkg/logger/store.go` in KServe v0.21 supports `s3`, so one was not
needed.

**`logger.storage` is mandatory and does not fall back.** The agent builds a
blob store only when `--log-store-path` is non-empty, and the injector assigns
`loggerConfig.Store = isvc.Spec.Predictor.Logger.Storage` *unconditionally* —
unlike `batchSize`, `batchInterval` and `marshallerUrl` beside it, which are
nil-guarded and do fall back to the cluster-wide `logger` config. So an
InferenceService with a logger block and no `storage` overwrites the cluster
value with nil, and configuring the store in `inferenceservice-config` is a
dead end: it applies, it reads back correctly, and it is discarded.

That cost two wrong turns before the branch was read — a second ArgoCD
Application owning one ConfigMap key, which cannot work because ownership is a
single-valued tracking annotation and two Applications fight over it, and then
a vendored copy of KServe's entire controller config, which avoids the fight
and configures nothing. Meanwhile the agent discarded every batch:

```
{"severity":"ERROR","caller":"logger/dispatcher.go:55",
 "message":"Logger store not configured, cannot store batch"}
```

The endpoint was Ready, the predictions were correct, `observations/` was empty
and the drift panels read `No data`. `scripts/verify.py` now fails the build if
`storage` goes missing, if its format stops being parquet, or if `logger.url`
and the exporter's `PAYLOAD_LOGS` stop naming the same prefix — because nothing
else notices any of the three.

**What this costs you.** The logger is not in the request path. It batches —
`batchSize: 100`, `batchInterval: 60s` — so an
upload failure, or a pod killed between batches, loses observations silently. The prediction still succeeds,
which is the right trade for a serving path, but it means drift analysis works
on an incomplete sample and narrows its window rather than erroring.

Two further consequences worth naming:

- **The keys carry no date.** They are `<prefix>/<ns>/<isvc>/<component>/payloads/<id>-<type>.parquet`,
  so selecting "the last six hours" means listing the prefix and filtering on
  `LastModified`. The listing cost grows with object count, which is why the
  bucket lifecycle expires this prefix at 30 days.
- **The predictor is no longer read-only.** The logger runs inside the
  predictor pod, so the serving IAM role needed `s3:PutObject`. It is scoped to
  the `observations/` prefix and nothing else, but the previous absolute
  property is gone. See design decision 32 in the platform repository.

**Production.** An inference-graph transformer that writes observations as part
of the request path, so a logging failure fails the request rather than passing
silently — and a separate IAM identity for the logger so the predictor can go
back to being read-only.

---

## Ground truth is not automated

Precision, recall and F1 can only be computed where labels exist. In a real
fraud system labels arrive days or weeks later, from chargebacks and
investigations.

**What this costs you.** There is no model-quality dashboard, because there is
nothing truthful to put on one. The single Grafana dashboard
("MLOps - Fraud Detection") shows **input drift** and pipeline health, not
precision or recall against live outcomes — those are computed once, at
training time, on a held-out split, and logged to MLflow with the run.

So the platform can answer "has the input distribution moved" and "did this
model score well on historical data". It cannot answer "is the model still
right", and the dashboard deliberately does not imply otherwise.

The training-time numbers also come with a measured caveat: 5-fold CV PR-AUC on
this data is 0.915 ± 0.029, and the fold-to-fold spread is larger than the
difference between hyperparameter settings. A single split's score is not
precise enough to compare two models, which is why promotion is a human
decision — see [model-promotion.md](model-promotion.md).

**Production.** A label ingestion path joining outcomes back to prediction IDs,
and quality metrics computed only over the window where labels have settled.
Drift should trigger investigation or retraining — never automatic promotion.
