# Monitoring

What this platform measures about a deployed fraud detection model, how it
reaches Prometheus, and what fires when something changes.

Everything here plugs into the EKS platform's existing observability stack —
Prometheus, Thanos, Grafana and Alertmanager. No second Prometheus, no second
Grafana, no Pushgateway.

---

## What is monitored, and what is not

**Monitored: input drift.** Whether the data arriving at the model still looks
like the data it was trained on.

**Not monitored: live accuracy.** Precision and recall cannot be computed
without labels, and in fraud a label arrives days or weeks later through a
chargeback. The quality metrics that exist are computed once at training time
on a held-out split and logged to MLflow with the run; they describe the model
as evaluated, not as currently performing.

So the question this answers is *"has the input distribution moved?"*, which is
answerable now. *"Is the model still right?"* is not, and no dashboard here
implies otherwise. Drift is a signal to investigate or retrain — never a
trigger for automatic promotion.

---

## Where the numbers come from

```
InferenceService (mlops)
  │  spec.predictor.logger — mode: all, batchSize 100, batchInterval 60s
  ▼
s3://nabeem-fraud-detection-artifacts/observations/<ns>/<isvc>/<component>/
  │  batched Parquet; the inference body is base64 in a `bytes` column
  ▼
drift exporter (Deployment, namespace mlops)
  │  decodes the payloads, compares against the training data
  │  s3://nabeem-fraud-detection-artifacts/reference/<model>/<version>/
  ▼
:9090/metrics  ──PodMonitor──▶ Prometheus ──▶ Thanos (history)
                                   │
                                   ├──▶ Grafana dashboard
                                   └──▶ Alertmanager ──▶ Slack
```

KServe's own inference logger writes the payload logs; there is no receiver
service in the request path. The exporter recomputes every
`INTERVAL_SECONDS` (default 900) over the last `WINDOW_HOURS` (default 6) and
serves the most recent result.

Two inputs, both version-pinned by manifest rather than discovered:

| Env var | Points at |
|---------|-----------|
| `REFERENCE_DATA` | `reference/<model>/<version>/training-data.parquet` — the rows the served model was trained on |
| `PAYLOAD_LOGS` | `observations/` — production traffic |

Promoting a model means changing **both** the InferenceService's `storageUri`
and `REFERENCE_DATA` in the same commit. Comparing live traffic against a
different model's training data produces a plausible-looking number that means
nothing. See [docs/model-promotion.md](../../docs/model-promotion.md).

---

## Metrics

Scraped from the exporter at `:9090/metrics` every 60s via a `PodMonitor`
labelled `release: prometheus`.

| Metric | Type | Meaning |
|--------|------|---------|
| `fraud_drift_last_success_timestamp_seconds` | gauge | Unix time of the last successful comparison. **0 means never succeeded.** |
| `fraud_drift_threshold` | gauge | The per-feature drift threshold in use (0.1). Published so a dashboard and an alert cannot disagree about it. |
| `fraud_amount_drift_score` | gauge | Normed Wasserstein distance for `Amount` against the training data |
| `fraud_pca_drift_share` | gauge | Share of the 28 PCA components whose distribution drifted |
| `fraud_pca_drift_max` | gauge | Largest single drift score across those 28 |
| `fraud_dataset_drifted` | gauge | `1` when the drifted share crossed the dataset threshold (0.5) |
| `fraud_drifted_columns` | gauge | Count of features that drifted, out of 29 |
| `fraud_drift_current_rows` | gauge | Rows of production data in the most recent comparison |
| `fraud_drift_runs_total{outcome}` | counter | Computations attempted. `outcome` is `ok`, `insufficient_data` or `error` |

### Two things about these metrics that are easy to get wrong

**The drift gauges are absent, not zero, before the first result.** A
module-level Gauge exists from import with value 0, which would make the
endpoint report `fraud_amount_drift_score 0` — "no drift" — during the window
before the first comparison finishes. Evidently's first run is slow enough for
a scrape to land there. The exporter uses a custom collector that yields
nothing until it has a report, so Prometheus records no series, panels show
"No data", and `absent(fraud_amount_drift_score)` is alertable.

**Staleness is a timestamp, not an age.** `..._last_success_timestamp_seconds`
is published rather than a `..._age_seconds`. Age is then
`time() - fraud_drift_last_success_timestamp_seconds`, evaluated at query time,
so it keeps growing while the process is wedged. An age computed in-process
only advances while the process is healthy enough to advance it — which is
backwards for detecting a stuck process.

**`insufficient_data` is not a failure.** Fewer than 200 rows in the window
means no comparison was made. The gauges are deliberately left untouched
rather than published as zero.

### Metrics from elsewhere that the dashboard and alerts use

| Metric | Source |
|--------|--------|
| `keda_scaler_metrics_value` | KEDA's own metrics — its reading of the SQS queue depth |
| `keda_scaler_errors_total` | KEDA |
| `kube_job_status_succeeded` / `_failed` | kube-state-metrics |
| `kube_deployment_status_replicas_available` / `kube_deployment_spec_replicas` | kube-state-metrics |

There is **no CloudWatch exporter**, so no SQS metrics come from AWS directly.
KEDA's reading is the only queue-depth metric in this Prometheus — which is the
same number the autoscaler acts on.

---

## Alerts

Eight rules in one `PrometheusRule` (`mlops-fraud-detection`, namespace
`monitoring`). All carry `notify: slack` **on the alert**, which is what the
platform's Alertmanager route matches on — a label on the `PrometheusRule`
metadata only controls which rule files the Operator loads.

### Drift

| Alert | Fires when | For | Severity |
|-------|-----------|-----|----------|
| `FraudDriftReportStale` | last success over 1h ago | 10m | warning |
| `FraudDriftExporterAbsent` | `fraud_drift_threshold` absent | 15m | warning |
| `FraudTransactionAmountDrift` | `fraud_amount_drift_score` > threshold | 30m | warning |
| `FraudDatasetDrift` | `fraud_dataset_drifted == 1` | 30m | warning |

`FraudDriftReportStale` is the most important rule here and the least obvious.
"No drift" and "the drift job stopped working" look identical on a dashboard —
both are a flat, low number. Without this, a wedged exporter reads as a healthy
model indefinitely.

`FraudTransactionAmountDrift` and `FraudDatasetDrift` are separate on purpose.
`Amount` is the only feature with real-world meaning; the other 28 are
anonymised principal components, so an alert naming one of them gives nobody
anything to act on. A 5× shift in `Amount` moves one column out of 29 — well
below the dataset share threshold — so an alert on the rollup alone would
**miss the only change a human could investigate**. Conversely a broad shift
across the components usually means an upstream feature-engineering change, a
different investigation entirely.

### Ingestion

| Alert | Fires when | For | Severity |
|-------|-----------|-----|----------|
| `FraudIngestionBacklog` | queue depth > 5 | 20m | warning |
| `FraudIngestionJobsFailing` | > 2 Job failures in 1h | 5m | warning |
| `FraudIngestionScalerErrors` | any KEDA scaler error in 30m | 10m | warning |

A schema-invalid batch is **not** a Job failure — the worker deletes those
deliberately so they never reach the DLQ. `FraudIngestionJobsFailing` therefore
means something transient that is not recovering.

`FraudIngestionScalerErrors` catches a failure that otherwise looks like
silence: if KEDA cannot read the queue, no Job is created even when a dataset
is uploaded, which presents as "no new data" rather than as an error. Usually
the `keda-operator` Pod Identity association is missing or its role lost
`sqs:GetQueueAttributes`.

### Serving

| Alert | Fires when | For | Severity |
|-------|-----------|-----|----------|
| `FraudPredictorUnavailable` | 0 available predictor replicas | 5m | **critical** |

The usual cause is the storage-initializer failing to download `storageUri` —
either the model version in the InferenceService does not exist in the bucket,
or the ServiceAccount lost its role annotation. Check the init container logs.

---

## Dashboard

One Grafana dashboard, **MLOps - Fraud Detection** (uid
`mlops-fraud-detection`), delivered as a ConfigMap labelled
`grafana_dashboard: "1"` and picked up by the platform's existing Grafana
sidecar. Refreshes every minute over a 24h window by default.

### Row 1 — Model input drift

Four stat tiles, then the two charts that matter:

| Panel | Shows |
|-------|-------|
| Dataset drifted | Yes/No, red when the rollup tripped |
| Drifted features (of 29) | green → yellow at 2 → red at 15 |
| Report age | seconds since the last success; yellow at 30m, red at 1h |
| Rows in last comparison | red below 200, the minimum for a comparison |

**Transaction Amount drift** — the headline panel, plotted against the
threshold line. This is the number to investigate, because it is the only one
that names something real.

**PCA components, aggregated** — drifted share and largest single score, again
against the threshold. Deliberately an aggregate: the components are
anonymised, so a grid of 28 per-feature panels would give a viewer nothing to
act on.

### Row 2 — Dataset ingestion

| Panel | Shows |
|-------|-------|
| Ingestion queue depth | KEDA's reading of the SQS queue |
| Ingestion Jobs | cumulative succeeded vs failed |

### Row 3 — Serving

| Panel | Shows |
|-------|-------|
| Predictor replicas available | available vs desired |
| Drift computation outcomes | `ok` / `insufficient_data` / `error` per 30m |

A dashboard showing no drift data at all is usually the exporter, not the
model: check `Report age` and `Drift computation outcomes` before concluding
anything about the data.

---

## Files

| File | Contains |
|------|----------|
| `drift-exporter.yaml` | ServiceAccount, Deployment, PodMonitor (wave 21) |
| `mlops-alerts.yaml` | the `PrometheusRule` with all eight rules (wave 22) |
| `mlops-dashboard.yaml` | the dashboard ConfigMap (wave 22) |

The exporter runs in the `mlops` namespace, not `mlops-system`, because it only
reads — so it takes the weaker of the two IRSA roles. One replica, deliberately:
a second would recompute the same comparison and publish identical series from
two scrape targets, doubling the S3 listing cost for nothing.

Source for the exporter and the drift logic:
[`applications/fraud-detection/src/monitoring/`](../../applications/fraud-detection/src/monitoring/).
