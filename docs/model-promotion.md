# Model promotion

Training registers a model version. Nothing serves it until a human changes a
file and someone reviews the change.

That is deliberate, and it is the one place in this platform where automation
stops on purpose.

## Why not automatic

A gate on metrics is the obvious alternative: register the version, compare it
against the incumbent, promote if it wins. It was rejected for a specific
reason rather than a general preference for caution.

The metrics this pipeline produces are computed on a held-out split of the same
dataset, and the split itself moves them more than a model change does.
Measured with 5-fold stratified CV on the committed sample (**3.83% positives —
see the caveat below**):

| | PR-AUC |
|---|---|
| `max_depth=4` | 0.9028 ± 0.0384 |
| `max_depth=12` | 0.9082 ± 0.0316 |

The two settings differ by **0.005**. The fold-to-fold standard deviation is
**0.03** — six times larger. So a rule like "promote if PR-AUC improves",
evaluated on one split, would promote on noise far more often than on
improvement, and the audit trail would record that a machine decided it.

This is also why `train.py` takes `--cv-folds`: before a promotion decision,
the number worth having is a mean and a spread, not a single split's score.

The deeper problem is that fraud labels arrive late. A transaction is confirmed
fraudulent by a chargeback, days or weeks after the prediction. So at the
moment of promotion there is no measurement of how the incumbent is actually
performing in production — only how a candidate performs on historical data.
Promoting against that is not a safety check, it just looks like one.

## What promotion actually is

Two files name a model version. Promotion is changing them:

Both are named **generator values at the top of their ApplicationSet**, not
buried in the rendered manifest 130 lines down:

```
gitops/fraud-detection/inference-service.yaml          (~line 55)
    modelUri: 's3://nabeem-fraud-detection-artifacts/models/fraud-detection/<N>'

gitops/fraud-detection/drift-exporter.yaml            (~line 60)
    referenceData: 's3://nabeem-fraud-detection-artifacts/reference/fraud-detection/<N>/training-data.parquet'
```

That placement is deliberate. Promoting one and forgetting the other is the
easy mistake, and it fails silently — so the two lines a promotion touches sit
where a reviewer sees them immediately, each with a comment saying it is half
of a pair. Deeper in each file, the rendered field just references the value
(`storageUri: '{{ .values.modelUri }}'`).

Both are **version-specific paths, not a `latest` pointer**, and they must move
together. The second one is the subtle half: the drift exporter compares live
traffic against the data its model was trained on. Point a new model at an old
reference and the exporter reports drift that does not exist — or worse, misses
drift that does — and it fails silently, because a comparison against the wrong
baseline still produces a plausible number.

So a promotion is one commit touching two lines, reviewed, and reverted with
`git revert` if it was wrong.

## The sequence

1. A pipeline run registers version `N` in MLflow, then publishes two
   version-keyed prefixes that the manifests above can actually name:

   | Step | Writes | Read by |
   |---|---|---|
   | `publish_model.py` | `models/fraud-detection/N/` | KServe storage-initializer |
   | `publish_reference.py` | `reference/fraud-detection/N/` | drift exporter |

   MLflow itself stores artifacts under a run-scoped UUID
   (`models/m-<uuid>/artifacts/`), which is not a path a manifest can be written
   against ahead of time. These two steps copy server-side into a predictable
   path, and both refuse to overwrite an existing version — so a re-run cannot
   silently change what a promoted version means.

2. Compare `N` against the serving version in the MLflow UI — the lineage tags
   carry `git_sha`, `image_source_sha`, `dvc_rev`, `kfp_run_id`, so a difference in metrics can be
   traced to a difference in data or code.
3. Edit the two paths above to `N`. One commit.
4. ArgoCD rolls the predictor. KServe's storage-initializer pulls the new
   artifacts; the exporter restarts and loads the new reference.
5. Verify both halves landed, not just the predictor. The failure mode unique
   to this step is `modelUri` and `referenceData` naming different versions:
   the exporter then compares live traffic against another model's training
   data and reports a plausible number that is wrong in an unknown direction.
   [deployment.md §7](deployment.md#7-verify-monitoring-after-a-promotion)
   is the procedure — the version check, then the exporter, the dashboard, the
   alert and its delivery. A rollback is `git revert` of step 3.

## What this costs

Promotion is manual, so it is slow and someone has to remember to do it. For a
model retrained on new data every few weeks that is the right trade. It would
be the wrong trade for a model retrained hourly, and the honest answer there is
a shadow deployment with a traffic split — KServe supports
`canaryTrafficPercent` — plus a delayed-label evaluation job that scores
predictions once chargebacks settle. Neither is built here.

## Which dataset these numbers come from

Two datasets appear in this repository, and every number below says which one
it came from, because they are not comparable.

| | rows | positives | where it lives |
|---|---|---|---|
| **Full ULB dataset** | 284,807 | 492 (**0.1727%**) | Not in Git. Downloaded from Hugging Face during development, re-hosted at `release.nabeem.com`, referenced by `data/raw/creditcard.csv.dvc` |
| **Committed sample** | 4,991 | 191 (**3.83%**) | `data/samples/creditcard-sample.csv`, 2.6 MB, in Git |

The sample is **enriched to roughly 22× the real base rate**. A uniform
5,000-row sample of a 0.17% dataset contains about nine frauds — too few to
train on or even eyeball — so it was deliberately over-weighted. The cost is
that **precision in particular looks far better on it than it should**, because
precision depends directly on how many negatives there are to raise false
positives against.

### What the full dataset actually produced

Measured once during development, on the real file downloaded from Hugging
Face, before it was removed from the working tree (it is 144 MB and gitignored):

| | real ULB (0.1727%) | synthetic generator |
|---|---|---|
| Precision | **0.907** | 0.216 |
| F1 | **0.843** | 0.259 |
| PR-AUC | **0.853** | — |

PR-AUC of 0.853 against a 0.1727% base rate is roughly **491× the no-skill
baseline**, which is what established fraud detection as a real learning
problem here rather than an arbitrary demo.

The synthetic column is why no generator is used. Synthesised data requires
inventing the relationship between features and the label, and the result had a
Bayes-optimal ceiling of AUC 0.655 — the metrics described the generator rather
than the model.

**These numbers are not reproducible from a clean clone.** The file is not
committed; seeding the dataset and re-running the pipeline is what regenerates
them. Everything else in this document is measured on the sample and is
reproducible with `pytest`.

## Bias and variance, and what is done about it

Nothing is "fixed", because the measurement does not show a defect to fix. It
shows a property of the model, and the platform's job is to record it.

At `max_depth=12`, on the committed sample (not the full dataset — the absolute
values are optimistic, but the train-test *gap* is the subject here and is not
an artifact of the class balance):

| | train | test | gap |
|---|---|---|---|
| F1 | 1.0000 | 0.8824 | 0.118 |
| PR-AUC | 1.0000 | 0.8742 | 0.126 |
| ROC-AUC | 1.0000 | 0.9608 | 0.039 |

Train PR-AUC is **1.0000** — the model memorises the training set completely.
That is variance, not bias, and it does not shrink with more data: measured
from 747 to 2991 training rows, train PR-AUC is 1.0000 at every size and the
gap stays near 0.12.

The reason not to tune it away is that it is how the model works. Unpruned
decision trees memorise by construction, and bagging is what keeps test
performance stable despite that. Test PR-AUC is identical at depth 4, 8, 12 and
unlimited — the extra depth buys memorisation and nothing else, but it costs
nothing either, and CV says the depths are statistically indistinguishable.

So the change made was to **measure it**, not to chase it:

- `train.py` now scores the training split as well, logging `train_*` metrics
  and a `*_gap` for each. Both go to MLflow as run metrics.
- `--cv-folds` records `cv_pr_auc_mean` and `cv_pr_auc_std`.
- If the gap is smaller than the fold spread, the run says so explicitly
  rather than leaving a reader to compare two numbers.

Reporting test metrics alone made this invisible. A gap that suddenly widens,
or a train score that stops being near-perfect, is a signal about the *data* —
and it was not previously recorded anywhere, so nobody could have seen it.

What is **not** done, and would be the next step if the model mattered as much
as the platform: a hyperparameter search, calibration (the thresholds here come
from uncalibrated forest probabilities), and a delayed-label evaluation job to
measure the incumbent against chargebacks once they settle.

## What is automated

Everything up to the decision:

- A new dataset produces a commit, with no human involved
  (see [`src/ingestion/worker.py`](../applications/fraud-detection/src/ingestion/worker.py)).
- That commit produces a pipeline run (`.github/workflows/train.yml`).
- The run produces a registered version and an immutable reference.
- Images are built and pinned to digests with no manual step.

The pipeline stops at "a version exists and is comparable". The last two lines
are a person's.
