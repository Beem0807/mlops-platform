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

## 6. Test the served model

Promotion moved a pointer; nothing has yet proved the predictor can load that
model and answer. Three things are being checked here, and they fail
separately: KServe pulled the artifact, the ALB routes to it over TLS, and the
payload logger is writing — which is what step 7 depends on.

### Is it serving at all

```bash
kubectl get isvc -n mlops
```

`READY: True` and a `URL` beginning `https://`. If `READY` is blank or `False`,
the model never loaded and no amount of curl will help:

```bash
kubectl logs -n mlops -l serving.kserve.io/inferenceservice=fraud-detection \
  -c storage-initializer
```

A 403 there is IRSA or bucket policy; `NoSuchKey` means `modelUri` points at a
prefix `publish_model.py` never wrote.

### Build a payload

The shape matters more than the values, and getting it wrong produces an error
that names neither the shape nor the fix. Generate it from the committed sample
so the rows carry known labels:

```bash
cat > /tmp/payload.py <<'EOF'
import csv, json, sys
sys.path.insert(0, "applications/fraud-detection/src")
from common.schema import FEATURES

want = {"1": None, "0": None}
with open("applications/fraud-detection/data/samples/creditcard-sample.csv") as fh:
    for row in csv.DictReader(fh):
        label = row["Class"].strip()
        if label in want and want[label] is None:
            want[label] = {f: float(row[f]) for f in FEATURES}
        if all(want.values()):
            break

# NESTED: one list of row dicts inside `instances`.
print(json.dumps({"instances": [[want["1"], want["0"]]]}))
EOF
python3 /tmp/payload.py > /tmp/predict.json
```

**Why the extra nesting.** The sklearn runtime calls `pd.DataFrame()` on each
element of `instances`. A flat `[{...}]` makes that a dict of scalars and pandas
refuses:

```
{"error":"If using all scalar values, you must pass an index"}
```

One more level is pandas' records orientation and works. `[[{...}, {...}]]`
sends two rows in one request. `src/monitoring/payloads.py` decodes this exact
shape back out of the logs, so a payload that works here is one the drift job
can read.

### Call it

```bash
curl -sS https://fraud-detection-mlops.platform.<domain>/v1/models/fraud-detection:predict \
  -H 'Content-Type: application/json' -d @/tmp/predict.json; echo
```

```json
{"predictions":[1,0]}
```

One label per input row, in order: `1` = fraud, `0` = legitimate. Those are
**class labels, not probabilities**. The two rows above were selected by their
`Class` column, so `[1,0]` is the model agreeing with the dataset — any other
answer means the wrong model was promoted or the feature order is wrong.

Keep the `; echo`. The response carries no trailing newline, so without it the
shell prints a stray `%` (zsh) or runs the prompt onto the same line.

Then confirm port 80 is closed:

```bash
curl -sSI http://fraud-detection-mlops.platform.<domain>/v1/models/fraud-detection | head -3
```

`HTTP/1.1 301` from `awselb/2.0`. A `200` here means `ssl-redirect` is missing
from the InferenceService annotations and predictions are being served in the
clear.

### Confirm payload logging

This is the step people skip, and it is the one step 7 needs:

```bash
kubectl logs -n mlops -l serving.kserve.io/inferenceservice=fraud-detection \
  -c agent --tail=20 | grep -iE "store|upload"
```

Wanted: `Logger storage is enabled` at startup and `Successfully uploaded
object` within `batchInterval` (60s). Then the objects themselves:

```bash
aws s3 ls s3://nabeem-fraud-detection-artifacts/observations/ --recursive | tail -5
```

Two rows prove the path works but tell the drift exporter nothing — it needs at
least 200 rows in its window before it reports. To give it something real:

```bash
# once: the fixture needs pandas, which the system python does not have
python3 -m venv .venv && .venv/bin/pip install -q pandas requests

.venv/bin/python scripts/drift-fixture.py --mode amount \
  --predict-url https://fraud-detection-mlops.platform.<domain>/v1/models/fraud-detection:predict
```

```
rows        1000
Amount      mean 82.50 -> 412.51
sent 1000 instance(s) in batches of 50; 0 request(s) failed
```

`--mode amount` shifts the one interpretable feature deliberately, so
`fraud_amount_drift_score` should cross `fraud_drift_threshold` rather than
sitting flat — a dashboard showing *detected* drift is better evidence than a
green one. The exporter recomputes every 15 minutes; `kubectl delete pod -n
mlops -l app.kubernetes.io/name=fraud-detection-drift-exporter` forces a cycle
immediately, because its loop computes before it sleeps.

Note this leaves the shifted rows in the 6-hour window. Capture the
no-drift state first if you want both.

If instead you see

```
"message":"Logger store not configured, cannot store batch"
```

the InferenceService is missing `spec.predictor.logger.storage`. Everything
else keeps working — Ready, correct predictions — and only the drift panels go
blank. See finding 14 in [compatibility.md](compatibility.md): that field is
assigned unconditionally from the isvc, so a logger block without it overwrites
the cluster-wide default with nil.

### If curl cannot reach it

| Symptom | Cause | Action |
|---|---|---|
| `Could not resolve host` while `dig @8.8.8.8` answers | your resolver cached the NXDOMAIN from before ExternalDNS created the record; Route53's SOA gives negative answers a 900s TTL | wait it out, or `curl --resolve <host>:443:<ip>` with an IP from `dig @8.8.8.8` |
| `dig` empty everywhere | the Ingress has no address, so ExternalDNS created nothing | `kubectl describe ingress -n mlops fraud-detection`; look for `FailedDeployModel` |
| connection times out | the ALB security group admits only `mlops-demo-inbound-cidrs`, and your address changed | re-run the `kubectl annotate` from step 5, then `kubectl delete ingress -n mlops fraud-detection` |
| `503` from the ALB | listener up, no healthy target | the `healthcheck-path` annotation must be `/v1/models/fraud-detection`; the default `/` is not served |

The last two share a cause worth knowing: the generated Ingress takes its
annotations from the InferenceService, and KServe compares only the Ingress
**spec** when reconciling. An annotation-only change is therefore never applied
to an existing Ingress — delete it and let the controller recreate it.

### One caveat on the numbers

`evaluate()` measured precision and recall at the tuned threshold
`select_threshold()` found, but serving calls `model.predict()`, which uses
scikit-learn's internal `0.5`. The endpoint is therefore slightly more
permissive than the metrics promoted alongside it. It does not change `[1,0]`
for these two rows — neither is near the boundary — but it does mean the
promoted precision is not what production delivers for borderline inputs.

---

## 7. Verify monitoring after a promotion

Promotion moved two pointers, and step 6 proved only that one of them works.
This checks the other one and the chain hanging off it: reference data →
exporter → Prometheus → dashboard → alert → Slack. Each hop fails
independently and none of them fails loudly.

### First: do the two halves of the promotion agree

This is the check specific to promotion, and the only one whose failure
produces *plausible wrong numbers* rather than an obvious outage. Read it from
the cluster, not from the files you just edited:

```bash
kubectl get isvc fraud-detection -n mlops \
  -o jsonpath='{.spec.predictor.model.storageUri}{"\n"}'

kubectl get deploy fraud-detection-drift-exporter -n mlops \
  -o jsonpath='{.spec.template.spec.containers[0].env[?(@.name=="REFERENCE_DATA")].value}{"\n"}'
```

```
s3://nabeem-fraud-detection-artifacts/models/fraud-detection/2
s3://nabeem-fraud-detection-artifacts/reference/fraud-detection/2/training-data.parquet
```

**The same `N` in both.** If they diverge, the exporter compares live traffic
against a different model's training data and reports drift that is not there,
or misses drift that is — and it cannot tell, because a comparison against the
wrong baseline still yields a plausible number. See
[model-promotion.md](model-promotion.md) for why these are deliberately two
edits in one commit.

### Is the exporter being scraped

If not, every panel reads `No data` and `FraudDriftExporterAbsent` fires after
15 minutes — which is the alert working correctly and is still not what you
want to be looking at.

```bash
kubectl port-forward -n monitoring svc/prometheus-operated 9090:9090
```

Then `http://localhost:9090/graph` and query `up{pod=~"fraud-detection-drift-exporter.*"}`
— `1` means the PodMonitor matched. `absent()` returning a result means it did
not.

### Are the metrics real

```bash
kubectl port-forward -n mlops deploy/fraud-detection-drift-exporter 9091:9090
curl -s localhost:9091/metrics | grep ^fraud_ | sort
```

All nine should be present, and after a `--mode amount --strength 5.0` run
these are the values to expect — "present" and "right" are different questions:

| Metric | Expected | Means |
|---|---|---|
| `fraud_drift_current_rows` | ≥ 200 | below the minimum nothing was computed at all, whatever the other gauges say |
| `fraud_drift_threshold` | `0.1` | what the alert compares against; exported so the dashboard and the alert cannot disagree about it |
| `fraud_amount_drift_score` | ≈ `1.29` | measured for strength 5.0 — an order of magnitude over the threshold, so it will not dip back under between evaluations |
| `fraud_pca_drift_share` | `0.0` | `amount` moves one feature; this staying at zero is correct, not a failure |

**Check these before waiting on the alert.** The wait below is 30 minutes, and
there is no worse way to spend it than on an expression that was never going to
be true.

### Does the dashboard show it

`https://grafana.platform.<domain>` → **MLOps - Fraud Detection** (uid
`mlops-fraud-detection`). The panel that matters is *Transaction Amount drift
(the actionable signal)*, which plots `fraud_amount_drift_score` against
`fraud_drift_threshold` — two series, so a breach is visible as a crossing
rather than a number you have to know how to read.

After step 6's `--mode amount` run the score should be above the threshold
line. If the panel is populated but flat and below, the fixture's rows landed
outside the 6-hour window or went to a different prefix.

**Expect "Dataset drifted" to read `No` at the same time, and do not fix it.**
`amount` moves one of 29 features; the rollup trips at half the components. A
dashboard showing one signal breached and the other calm is the two signals
doing their job — they exist to separate "the traffic changed" from "an
upstream feature pipeline changed", and a mode that lit both would make the
separate alerts redundant. `scripts/drift-fixture.py --mode pca --strength 1.5`
is what trips the rollup, if a frame with both lit is wanted — at the cost of a
muddier story in one picture.

### Does the alert fire

Three stages, and they fail for different reasons. Prometheus first:

`http://localhost:9090/alerts` → `FraudTransactionAmountDrift`

- **PENDING** immediately once the expression is true. This already proves the
  PromQL is valid and evaluating against real data.
- **FIRING** only after `for: 30m`. The wait is deliberate: a drift score that
  crosses for one scrape is noise.

Then Alertmanager, which is where routing is proved:

```bash
kubectl port-forward -n monitoring svc/alertmanager-operated 9093:9093
curl -s localhost:9093/api/v2/alerts \
  | jq -r '.[] | .labels.alertname + "  " + .status.state + "  notify=" + (.labels.notify // "NONE")'
```

`notify=slack` is the label the `AlertmanagerConfig` route matches on. An alert
present here with `notify=NONE` is routed nowhere and will never reach Slack no
matter how long you wait.

Then the Slack channel, after `groupWait: 30s`.

**And once, verify it resolves.** `sendResolved: true`, so when the shifted rows
age out of the 6-hour window the alert should clear and post a `[RESOLVED]`
message. A receiver that only ever fires looks healthy while hiding an alert
that can never clear.

### The 30 minutes look worse than they are

`for: 30m` needs no workaround, and the reason is worth understanding because
it is the same mechanism that makes the alert trustworthy.

The exporter compares a **6-hour window**. One fixture run therefore keeps the
shifted rows in scope for six hours, and the gauge holds its last computed
value between cycles — so the expression is continuously true from the first
evaluation onward, not true-then-false-then-true. `PENDING` becomes `FIRING`
after thirty minutes on its own, and at a score of ~1.29 against a 0.1
threshold there is no realistic chance of dipping under in between.

So the whole sequence is one command and a wait:

| | |
|---|---|
| T+0 | the healthy dashboard frame, if wanted — after this the window is dirty for six hours |
| T+0 | `drift-fixture.py --mode amount --predict-url ...` |
| T+1m | **wait for the logger's 60s flush**, then delete the exporter pod to force a cycle |
| T+2m | the metric table above — confirm before investing the wait |
| T+3m | the dashboard shows the crossing; Prometheus shows `PENDING` |
| T+33m | `FIRING`, then Slack after `groupWait: 30s` |

The ordering in the T+1m row is the one trap: restart the exporter before the
logger has flushed and it reads a window that does not contain the run, reports
no drift, and the next cycle is fifteen minutes away.

The Slack message renders the rule's `description`, so it carries the measured
number rather than just a name:

> Normed Wasserstein distance for Amount is **1.288** against the data the
> served model was trained on, sustained for 30 minutes.

### Proving routing without any drift at all

A different question from the above: whether the route and receiver work, with
no drift involved. Two options, and they prove different things — worth being
precise about which:

```bash
# Proves route + receiver + Slack credentials. Does NOT touch the expression.
curl -sS -XPOST localhost:9093/api/v2/alerts -H 'Content-Type: application/json' -d '[{
  "labels": {"alertname":"RouteTest","notify":"slack","severity":"warning"},
  "annotations": {"summary":"routing test, safe to ignore"}
}]'
```

A message in the channel means the AlertmanagerConfig, the webhook Secret and
the route matcher all work. It says nothing about whether
`fraud_amount_drift_score > fraud_drift_threshold` is ever true.

The other option is to temporarily lower `for:` in
`gitops/monitoring/mlops-alerts.yaml` to `1m` — a commit you revert. That tests
the real expression end to end, and it is the right tool when the drift
condition is hard to reproduce rather than merely slow. It is not needed here:
the condition holds for six hours by itself. Note also that the `description`
then says "sustained for 30 minutes" about an alert that waited one, so a
screenshot taken this way is mildly dishonest unless you say so.

### If something is off

| Symptom | Cause | Action |
|---|---|---|
| panels `No data`, exporter scraped | fewer than 200 rows in the window | run step 6's `--predict-url` fixture; `fraud_drift_current_rows` tells you |
| metrics stale by more than 15 min | the exporter's cycle failed | `kubectl logs -n mlops deploy/fraud-detection-drift-exporter`; `FraudDriftReportStale` covers this at 1h |
| drift score suspiciously high on a fresh promotion | `referenceData` and `modelUri` name different versions | the first check in this section |
| `PENDING` never becomes `FIRING` | the breach is not sustained — the score dips below the threshold between evaluations | widen the shift: `--strength 8` |
| `FIRING` but no Slack | the alert lacks `notify: slack`, or the webhook Secret is missing | the `api/v2/alerts` query above, then the `RouteTest` POST to separate the two |

Waiting out a 15-minute exporter cycle is avoidable — its loop computes
**before** it sleeps, so `kubectl delete pod -n mlops -l
app.kubernetes.io/name=fraud-detection-drift-exporter` forces a fresh
comparison immediately.

---

## 8. Exercise the loop

A different path from step 6, and the fixture's two output modes are not
interchangeable: `--predict-url` POSTs rows to the endpoint and writes no file,
`--out` writes a CSV and sends nothing. Step 6 drove **serving → payload logs →
drift**; this drives **ingestion → commit → training**. Running one and then
the other's follow-up command gives you

```
The user-provided path /tmp/batch-002.csv does not exist.
```

Both halves below are needed, in order:

```bash
python scripts/drift-fixture.py --mode amount --out /tmp/batch-002.csv
aws s3 cp /tmp/batch-002.csv s3://nabeem-fraud-detection-datasets/raw/batch-002.csv
```

The upload is the trigger. The EventBridge rule is scoped to `raw/`, which is
also why `dvc push` writing to `files/md5/` in the same bucket does not
retrigger it — see finding 7 in [compatibility.md](compatibility.md).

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
| Ingestion Job logs `token request returned 404` | the GitHub App's installation id in Secrets Manager does not belong to its app id — a dropped digit does this, and `18514880` looks as valid as `185148801` | the error now lists the installations the App does have; correct `githubAppInstallationId`, then force a resync (below) |
| Ingestion Job logs `ModuleNotFoundError` | the image predates a requirements change | re-run `build-images.yml`; the Job runs the pinned digest, not this checkout |

---


### Checking the GitHub App before a dataset needs it

The ingestion worker's App credential is the one input nothing else validates.
It is not in Git, so `scripts/verify.py` cannot see it, and an installation id
is numeric, so a Terraform `validation` block cannot tell a truncated one from
a whole one. The credential is also used **only** when a dataset arrives, so a
wrong value sits undetected until the first upload — which may be weeks after
the secret was written.

So check it when you set it, not when you need it:

```bash
IMAGE=$(kubectl get scaledjob fraud-detection-ingestion -n mlops-system \
  -o jsonpath='{.spec.jobTargetRef.template.spec.containers[0].image}')

kubectl run app-auth-check --rm -i --restart=Never -n mlops-system \
  --image="$IMAGE" \
  --overrides='{"spec":{"serviceAccountName":"mlops-pipeline","containers":[{
      "name":"app-auth-check","image":"'"$IMAGE"'","args":["--check-auth"],
      "env":[
        {"name":"GITHUB_APP_ID","valueFrom":{"secretKeyRef":{"name":"mlops-ingestion-github-app","key":"app-id"}}},
        {"name":"GITHUB_APP_INSTALLATION_ID","valueFrom":{"secretKeyRef":{"name":"mlops-ingestion-github-app","key":"installation-id"}}},
        {"name":"GITHUB_APP_PRIVATE_KEY","valueFrom":{"secretKeyRef":{"name":"mlops-ingestion-github-app","key":"private-key"}}}
      ]}]}}'
```

`--check-auth` mints an installation token and exits. It touches no queue and
no repository, and prints a token length rather than any part of the token. On
failure the message names the configured installation id alongside the ones the
App actually has, which is the comparison a bare `404: Not Found` withholds.

After correcting the secret, External Secrets has a `refreshInterval: 1h`, so
force it rather than waiting:

```bash
kubectl annotate externalsecret -n mlops-system mlops-ingestion-github-app \
  force-sync="$(date +%s)" --overwrite
kubectl get secret -n mlops-system mlops-ingestion-github-app \
  -o jsonpath='{.data.installation-id}' | base64 -d; echo
```

A failed ingestion now exits non-zero, so the Job is recorded as failed and
`FraudIngestionJobsFailing` fires. It used to exit 0 — the message stayed
queued and retried correctly, but Kubernetes recorded a success, so the alert
built for this could not fire and the only evidence was a pod log.

## What this does not cover

None of this has been executed. The manifests are schema-validated, the Python
is tested (346 tests) and the workflows parse — but no cluster has run this
sequence end to end. Expect to debug sync-wave ordering, CRD readiness and
IRSA token exchange on the first real attempt.
