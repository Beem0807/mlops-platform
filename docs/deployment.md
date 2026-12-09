# Deploying the MLOps platform

The ordered path from a running EKS platform to a model serving predictions,
with drift monitoring on top.

**Prerequisite:** the EKS platform must already be bootstrapped, with both
GitHub Apps supplied and the `platform-runners` scale set registered against
this repository. That half is documented in the platform repository at
`eks-gitops-platform/docs/first-deployment.md` — do not start here until
`kubectl get pods -n arc-runners` shows a Running listener.

Everything below runs from this repository, except the two `kubectl apply`
commands in step 1 that enable the integration from the platform side.

---

## The MLOps ordering constraint

Steps 4-8 below must run in that order. The constraints are not arbitrary, and
getting them wrong produces failures that do not name their cause:

| Constraint | Forces |
|------------|--------|
| Runner scale sets register against a **repository**, and are defined in *this* repo | the platform must be bootstrapped **before** anything is pushed to the MLOps repo — otherwise its workflows queue forever with no runner to pick them up |
| The MLOps app-of-apps tracks `targetRevision: main` | the MLOps code must be **pushed** before `optional/mlops/` is applied, or ArgoCD syncs an empty path |
| ECR repositories and S3 buckets are created by **Crossplane**, at wave 1 of the MLOps sync | `optional/mlops/` must be applied **before** images can be pushed |
| `train.yml` refuses to submit an unpinned image | images must be built **before** a training run |
| Serving is gated on a model and reference data existing | a training run must complete **before** serving is ungated |

The awkward consequence: **pushing the MLOps code triggers three workflows
that cannot succeed yet.** `build-images.yml`, `pipeline.yml` and `train.yml`
each list their own file in their path filters, so committing them is itself a
trigger. Cancel them rather than letting them fail.

---

## 1. Enable the integration and push this repository

Opt-in by location — the root app never reads `optional/`, so these are applied
by hand and are **not** self-healing:

```bash
kubectl apply -f optional/mlops/mlops-project.yaml
kubectl apply -f optional/mlops/mlops-platform.yaml
```

ArgoCD reads `gitops/` from `main`, so this repository must be pushed **before**
those two files are applied — otherwise the Application syncs an empty path.

```bash
cd ../mlops-platform
git add -A && git commit -m "feat: MLOps platform" && git push

# None of them can succeed yet - ECR does not exist until the step above
# finishes. Cancelling leaves them grey rather than red.
sleep 10
for wf in build-images.yml pipeline.yml train.yml; do
  id=$(gh run list --workflow=$wf -L1 --json databaseId -q '.[0].databaseId' 2>/dev/null)
  [ -n "$id" ] && gh run cancel "$id"
done
```

Then apply the two files above and wait for Crossplane to provision:

```bash
kubectl get application mlops-platform -n argocd -w
kubectl get managed                    # Repository and Bucket -> READY=True
aws ecr describe-repositories --query 'repositories[].repositoryName' --output text
```

Three repositories — `fraud-detection-pipeline`, `-ingestion`, `-monitoring` —
and two buckets must exist before the next step.

See `eks-gitops-platform/optional/mlops/README.md`.

---

## 2. Build the images

Now that ECR exists:

```bash
cd ../mlops-platform
gh workflow run build-images.yml
gh run watch
git pull          # CI commits the digest pins back
```

The workflow preflights the ECR repositories and fails with the `kubectl apply`
to run if they are missing, rather than a bare `repository does not exist`.

Only the images whose inputs changed are rebuilt; on a first run that is all
three.

---

## 3. Seed the dataset

The raw dataset is not in Git. The committed `.dvc` pointer records where it
came from and what it must hash to; the bytes have to reach the DVC remote
once per version:

```bash
./scripts/seed-dataset.sh
```

Until this runs, pipeline steps fail at `preprocessing.fetch` with a message
naming the missing object. A plain `aws s3 cp` into the DVC remote does **not**
work — that store is content-addressed, so the key comes from the file's hash
rather than its name.

---

## Reaching the UIs

Needed from step 4 onward — to watch a run, and to read off the model version
step 5 promotes. Both services are **ClusterIP with no ingress**, so access is
by port-forward:

```bash
# Kubeflow Pipelines - runs, step graphs, step logs
kubectl -n kubeflow port-forward svc/ml-pipeline-ui 3000:80
#   -> http://localhost:3000

# MLflow - params, metrics, lineage tags, the model registry
kubectl -n mlops-system port-forward svc/mlflow 5000:5000
#   -> http://localhost:5000
```

Run each in its own terminal, or background them and `kill %1 %2` when done.

**There is no ingress on purpose.** Standalone Kubeflow Pipelines ships with no
authentication whatsoever - its API will create and run pipelines for any
caller that can reach it - so network position is the only access control there
is. `kustomize/kubeflow/networkpolicy.yaml` is the fence; publishing the UI
through the ALB would put an unauthenticated pipeline-execution API on the
internet. If it ever needs a URL, the shape is an **internal**-scheme ALB
restricted by security group, not a public one. See
[demo-tradeoffs.md](demo-tradeoffs.md).

A third port-forward is worth knowing about, though nothing below needs it -
the **API** rather than the UI, which is what `submit-run.py` talks to when you
want to reach parameters `train.yml` does not pass:

```bash
kubectl -n kubeflow port-forward svc/ml-pipeline 8888:8888
```

[running-the-pipeline.md](running-the-pipeline.md) covers that path, and what
each submission route does and does not record.

---

## 4. Run the pipeline

```bash
gh workflow run train.yml           # or commit a data/raw/*.dvc change
gh run watch
```

`train.yml` preflights that Kubeflow Pipelines is reachable and that the
pipeline image is digest-pinned, so a missing deployment reads as a missing
deployment rather than a connection timeout.

Watch the run in the KFP UI - see [Reaching the UIs](#reaching-the-uis) for the
port-forward - or from the command line:

```bash
kubectl get workflows -n kubeflow

# every step with its phase and failure message, which is what the UI graph shows
WF=$(kubectl get workflows -n kubeflow -o name | tail -1)
kubectl get -n kubeflow "$WF" \
  -o jsonpath='{range .status.nodes[*]}{.displayName}{"  "}{.phase}{"  "}{.message}{"\n"}{end}'
```

It ends with a registered model version in MLflow and reference data at
`s3://nabeem-fraud-detection-artifacts/reference/fraud-detection/<version>/`.

---

## 5. Promote, then enable serving

The InferenceService and the drift exporter are **gated** and deploy on no
fresh install. Both depend on artifacts only a completed run produces, so
without the gate they would sit permanently Degraded — the storage-initializer
cannot fetch a model that was never trained, and the exporter sits in
`ImagePullBackOff`.

The version number comes from MLflow's model registry - open it with the
port-forward in [Reaching the UIs](#reaching-the-uis), or:

```bash
kubectl -n mlops-system port-forward svc/mlflow 5000:5000 &
curl -s "http://localhost:5000/api/2.0/mlflow/registered-models/get?name=fraud-detection" \
  | python3 -m json.tool | grep -E '"version"|"source"'
```

S3 is the other authority, and the one the gate below checks:

```bash
aws s3 ls s3://nabeem-fraud-detection-artifacts/models/fraud-detection/
```

Point both at the version the run registered — they must move together, or
drift is measured against the wrong baseline and fails silently:

```
gitops/fraud-detection/inference-service.yaml     modelUri:      .../models/fraud-detection/<N>
gitops/fraud-detection/drift-exporter.yaml       referenceData: .../reference/fraud-detection/<N>/training-data.parquet

Both are generator values at the TOP of their ApplicationSet, so this is a
two-line edit rather than a hunt through the rendered manifests.
```

Commit, push, then:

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

# Who may reach the public inference endpoint. REQUIRED, not optional - see
# below. One /32 is enough; the value is a comma-separated CIDR list.
kubectl annotate secret -n argocd "$SECRET" \
  mlops-demo-inbound-cidrs="$(curl -s https://checkip.amazonaws.com | tr -d '\n')/32" \
  --overwrite

kubectl label secret -n argocd "$SECRET" mlops-model=available --overwrite

# To gate them again:
kubectl label secret -n argocd "$SECRET" mlops-model- --overwrite
```

### Why the annotation is required

The InferenceService's ALB is `internet-facing`, and KServe Standard mode puts
**no authentication** in front of the predictor. The annotation becomes
`alb.ingress.kubernetes.io/inbound-cidrs`, which is the only thing standing
between a public hostname and an open fraud model.

It is an annotation rather than a committed value because it is an operator's
address, not a property of the application - and because this repository is
public, so committing it would publish the deployer's home address alongside a
description of what it is permitted to reach.

The ApplicationSet renders it from the cluster Secret, so **forgetting it
renders an empty value, and an empty `inbound-cidrs` means `0.0.0.0/0`**.
Confirm it took effect against AWS rather than against the manifest:

```bash
ALB=$(kubectl get ingress -n mlops fraud-detection \
  -o jsonpath='{.status.loadBalancer.ingress[0].hostname}')

# The command substitution is inlined deliberately. The controller attaches TWO
# security groups to the ALB - a frontend one carrying the listener rules and a
# shared backend one - so `--output text` returns two tab-separated ids. zsh
# does not word-split an unquoted `$SG`, so assigning them to a variable first
# passes both as a single argument:
#
#   An error occurred (InvalidGroupId.Malformed) ... Invalid id:
#   "sg-01ca4dfbc127d067c      sg-04dda772e20ec41cf"
#
# zsh does split the result of `$(...)`, which is why this form works in both
# shells. `${=SG}` is the zsh-only alternative.
aws ec2 describe-security-groups \
  --group-ids $(aws elbv2 describe-load-balancers \
    --query "LoadBalancers[?DNSName=='$ALB'].SecurityGroups[]" --output text) \
  --query 'SecurityGroups[].{SG:GroupId,Allows:IpPermissions[].{Port:FromPort,Cidrs:IpRanges[].CidrIp}}'
```

That must print your CIDR and not `0.0.0.0/0`. `scripts/verify.py` fails the
build if the manifest ever pairs `internet-facing` with no bound, but it cannot
see whether the annotation was set on the cluster - only this can.

See [demo-tradeoffs.md](demo-tradeoffs.md) for how a production deployment
would reach the model instead.

It refuses to enable while anything is missing, because doing so reproduces
exactly the failure the gate avoids. `--disable` gates them again.

Promotion is deliberately a reviewed commit rather than an automatic step —
see [model-promotion.md](model-promotion.md) for why.

---

## 6. Exercise the loop

```bash
./scripts/drift-fixture.py --mode amount --out /tmp/batch-002.csv
aws s3 cp /tmp/batch-002.csv s3://nabeem-fraud-detection-datasets/raw/batch-002.csv
```

Then watch each hop:

```bash
kubectl get jobs -n mlops-system -w                   # KEDA created a Job
kubectl logs -n mlops-system -l app.kubernetes.io/name=fraud-detection-ingestion
git pull && git log --oneline -3                      # the worker's commit
gh run list --workflow=train.yml                      # CI submitted a run
```

---

## Expected failures, and what each means

| Symptom | Cause | Action |
|---------|-------|--------|
| Workflow queued, never starts | no runner registered | the platform was not bootstrapped with `github_config_url`, or the scale set is not Healthy |
| `ECR repositories do not exist` | `optional/mlops/` not applied, or Crossplane still reconciling | `kubectl get managed` and wait |
| `cannot reach Kubeflow Pipelines` | MLOps not deployed, or the `allow-ci-runners` NetworkPolicy is blocking | `kubectl get pods -n kubeflow` |
| `pipeline image is not digest-pinned` | `build-images.yml` has not run | run it, then `git pull` |
| InferenceService stuck in init | model or reference data missing | complete a training run before setting the label |
| InferenceService never Ready | `modelUri` points at a version that does not exist | check the init container logs |
| Pods `ContainerCreating`, `aws-cni ... failed to assign an IP address` | subnet or node IP exhaustion | see VPC sizing in the platform's `terraform/README.md` |

---


## What this does not cover

None of this has been executed. The manifests are schema-validated, the Python
is tested (346 tests) and the workflows parse — but no cluster has run this
sequence end to end. Expect to debug sync-wave ordering, CRD readiness and
IRSA token exchange on the first real attempt.
