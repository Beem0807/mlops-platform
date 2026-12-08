"""Train the fraud detection baseline and record it in MLflow.

The model is deliberately plain - a RandomForest over the 28 PCA components
plus Amount. This repository demonstrates an MLOps platform, not modelling, so
effort goes into what the platform has to prove: that every artifact is
traceable to the exact data, code and pipeline version that produced it.

Two decisions here are platform decisions rather than ML ones:

1. Scaling lives INSIDE the sklearn Pipeline, not in a separate step. KServe's
   sklearn runtime loads a single pickled object and calls .predict() on raw
   input. A separate preprocessing artifact would mean serving silently applies
   different scaling from evaluation - which does not fail, it just degrades.
   Bundling it means the served object is exactly the object that was scored.

2. Every lineage field is logged as an MLflow tag or param, not a log line. The
   platform's claim is "given a prediction, identify the dataset revision,
   commit and pipeline version behind it". That requires the values to be
   queryable, which means tags.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common.schema import (  # noqa: E402
    FEATURES,
    NUMERIC_FEATURES,
    TARGET,
)


def build_pipeline(n_estimators: int, max_depth: int | None, seed: int) -> Pipeline:
    """Preprocessing and model as one servable object."""
    # All 29 features are numeric, so this is a scaler alone - V1..V28 are
    # already PCA components and Amount is the only raw field.
    #
    # ColumnTransformer rather than a bare StandardScaler because it selects
    # columns *by name*. Given a DataFrame it takes exactly FEATURES and in that
    # order, so an inference request carrying extra fields, or the same fields
    # reordered, is handled correctly instead of silently scoring garbage.
    # remainder="drop" is what discards `Time` and any identifier.
    preprocessor = ColumnTransformer(
        transformers=[("numeric", StandardScaler(), NUMERIC_FEATURES)],
        remainder="drop",
    )
    model = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        # The whole point of the dataset: ~0.5% positives. Without this the
        # model learns to predict the majority class and scores 99.5% accuracy
        # while catching no fraud at all.
        class_weight="balanced",
        n_jobs=-1,
        random_state=seed,
    )
    return Pipeline([("preprocess", preprocessor), ("model", model)])


def select_threshold(model: Pipeline, x: pd.DataFrame, y: pd.Series) -> float:
    """Choose the decision threshold that maximises F1 on a held-out split.

    This exists because 0.5 is the wrong threshold for this problem and using it
    makes a usable model look broken. At a ~0.5% positive rate the first
    baseline here scored ROC-AUC 0.84 - the ranking was good - while precision
    and recall at 0.5 were 0.05 and 0.27, because almost no sample crosses 0.5
    when positives are that rare.

    Tuned on a *validation* split, never on test: picking the threshold on the
    same data the metrics are reported from would inflate them.

    The chosen value is logged and travels with the model, because serving has
    to apply the same threshold the model was evaluated at - otherwise the
    precision and recall promised at promotion time are not what production
    delivers.
    """
    probabilities = model.predict_proba(x)[:, 1]
    precision, recall, thresholds = precision_recall_curve(y, probabilities)
    # precision_recall_curve returns one more precision/recall than thresholds.
    precision, recall = precision[:-1], recall[:-1]
    f1 = np.divide(
        2 * precision * recall,
        precision + recall,
        out=np.zeros_like(precision),
        where=(precision + recall) > 0,
    )
    if len(thresholds) == 0:
        return 0.5
    return float(thresholds[int(np.argmax(f1))])


def evaluate(model: Pipeline, x: pd.DataFrame, y: pd.Series, threshold: float) -> dict:
    """Imbalance-aware metrics at a given decision threshold.

    Accuracy is deliberately absent. At a 0.5% positive rate a model predicting
    "never fraud" scores 99.5%, so reporting it would be actively misleading.
    Average precision (PR-AUC) is included because it is far more informative
    than ROC-AUC when positives are rare.
    """
    probabilities = model.predict_proba(x)[:, 1]
    predictions = (probabilities >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, predictions, labels=[0, 1]).ravel()
    return {
        "threshold": float(threshold),
        "precision": float(precision_score(y, predictions, zero_division=0)),
        "recall": float(recall_score(y, predictions, zero_division=0)),
        "f1": float(f1_score(y, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(y, probabilities)),
        "average_precision": float(average_precision_score(y, probabilities)),
        "true_positives": int(tp),
        "false_positives": int(fp),
        "true_negatives": int(tn),
        "false_negatives": int(fn),
        "positive_rate": float(y.mean()),
        "n_samples": int(len(y)),
    }


def write_lineage(path: str, info: dict) -> None:
    """Write the lineage record a downstream pipeline step consumes.

    Separate from the .lineage.json beside the model: that one is for a human
    reading the artifact directory, this one is a named output a pipeline wires
    into the next step. Both carry the same content.
    """
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(info, indent=2))


def lineage_is_consistent(git_sha: str, image_source_sha: str) -> bool:
    """Whether the commit claimed and the commit that actually ran agree.

    `git_sha` is what the submitter said; `image_source_sha` is what the image
    reports about itself. They diverge when a run was submitted against a
    commit newer than the pinned image - the run then trains old code and
    records a new commit, and this tag is what makes that visible afterwards.

    An `unknown` image sha is an ABSENCE, not a disagreement: images built
    before the build-arg existed cannot report their provenance, and marking
    every one of them inconsistent would make the tag useless for finding the
    real cases.
    """
    return image_source_sha in ("unknown", git_sha)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True)
    parser.add_argument("--model-out", required=True)
    parser.add_argument("--metrics-out", required=True)
    parser.add_argument("--n-estimators", type=int, default=200)
    parser.add_argument("--max-depth", type=int, default=12)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    # Lineage. Supplied by the pipeline, not discovered here - a component that
    # guesses its own provenance will eventually guess wrong.
    parser.add_argument("--git-sha", default=os.getenv("GIT_SHA", "unknown"))
    # Not supplied by the pipeline: read from the image itself, where
    # pipeline.Dockerfile baked it in at build time. `git_sha` is what the
    # submitter claimed; this is what the running code actually is. They agree
    # when the pinned image is current and diverge when it is not - and the
    # divergence is only visible if both are recorded.
    parser.add_argument(
        "--image-source-sha",
        default=os.getenv("IMAGE_SOURCE_SHA", "unknown"),
        help="Default: IMAGE_SOURCE_SHA, baked into the image at build time.",
    )
    parser.add_argument("--dvc-rev", default=os.getenv("DVC_REV", "unknown"))
    parser.add_argument("--pipeline-version", default=os.getenv("KFP_PIPELINE_VERSION", "unknown"))
    parser.add_argument("--kfp-run-id", default=os.getenv("KFP_RUN_ID", "unknown"))
    parser.add_argument("--experiment", default="fraud-detection")
    parser.add_argument("--registered-model", default="fraud-detection")
    parser.add_argument(
        "--cv-folds",
        type=int,
        default=0,
        help=(
            "Run stratified k-fold CV and record mean and standard deviation. "
            "0 disables it. Worth the k-times cost before promotion: on this "
            "data the fold-to-fold std is about 0.03 PR-AUC, which is larger "
            "than the difference between hyperparameter settings, so a "
            "single-split comparison is measuring noise."
        ),
    )
    parser.add_argument(
        "--lineage-out",
        help="Write the lineage record here as well, for the next pipeline step.",
    )
    parser.add_argument(
        "--mlflow-tracking-uri",
        default=os.getenv("MLFLOW_TRACKING_URI"),
        help=(
            "Tracking server to log to. The pipeline passes this explicitly - "
            "see pipelines/fraud_detection.py - because the URI is part of a "
            "run's provenance and should be visible in the step's argv rather "
            "than inherited from whatever the pod environment happens to hold. "
            "Falls back to MLFLOW_TRACKING_URI so a local run needs no flag."
        ),
    )
    parser.add_argument(
        "--no-mlflow",
        action="store_true",
        help="Train and write artifacts without logging. For local runs only.",
    )
    parser.add_argument(
        "--allow-unknown-lineage",
        action="store_true",
        help=(
            "Register even when --git-sha is unknown. Off by default: a "
            "registered version whose provenance is untraceable cannot be "
            "compared against the code that produced it."
        ),
    )
    args = parser.parse_args()

    # Refused before training rather than after, so the cost is a second
    # instead of the full fit.
    #
    # A version tagged git_sha=unknown is a dead end. It is the only record of
    # the repository state a run came from: the DAG in pipelines/ and the .dvc
    # pointer are NOT image inputs, so image_source_sha cannot substitute for
    # it. Without it, two models trained by different DAG wiring, or from
    # different dataset pointers, are indistinguishable after the fact.
    #
    # For "which preprocessing code ran", image_source_sha is the better tag
    # and FraudDatasetDrift cites that one. The two overlap but differ:
    # git_sha covers the whole repository, image_source_sha only what was
    # baked into the image.
    #
    # Empty is treated as unknown. git_sha is no longer a pipeline parameter -
    # it is a literal compiled into the spec - so the Kubeflow form cannot
    # clear it and the remaining ways to arrive here are a spec compiled
    # without GIT_SHA, or train.py run directly. Both are refused; an empty
    # string would otherwise sail past a `== "unknown"` test and register a
    # version tagged with nothing at all.
    #
    # This is the LAST of four gates, and the only expensive one. The compiler
    # refuses to emit a spec without GIT_SHA at all; upload-pipeline.py will
    # not register one; submit-run.py will not submit one. Reaching here means
    # all three were bypassed - and train-model is the fourth pipeline step, so
    # fetch-dataset has already pulled the dataset. Hence the refusal sits
    # before pd.read_csv rather than near the registration call: given that it
    # is reached at all, it should cost a second, not a full fit.
    if args.git_sha is None or not args.git_sha.strip():
        args.git_sha = "unknown"
    if not args.no_mlflow and args.git_sha == "unknown" and not args.allow_unknown_lineage:
        sys.exit(
            "refusing to register with git_sha=unknown.\n"
            "\n"
            "Pass --git-sha, or submit through scripts/submit-run.py, which\n"
            "resolves it from the checkout. In the Kubeflow UI, a version\n"
            "registered by CI already carries the right commit as the git_sha\n"
            "default - restore it rather than leaving the field blank.\n"
            "\n"
            "--allow-unknown-lineage overrides this for throwaway experiments;\n"
            "--no-mlflow skips registration entirely."
        )

    frame = pd.read_csv(args.data)
    x = frame[FEATURES]
    y = frame[TARGET]

    # Stratified, because an unstratified split of a 0.5% positive dataset can
    # leave the test set with almost no positives, making recall meaningless.
    #
    # Three-way: the threshold is tuned on validation and the reported metrics
    # come from test, so the numbers quoted at promotion are not the numbers the
    # threshold was fitted to.
    x_train, x_holdout, y_train, y_holdout = train_test_split(
        x, y, test_size=args.test_size * 2, random_state=args.seed, stratify=y
    )
    x_val, x_test, y_val, y_test = train_test_split(
        x_holdout, y_holdout, test_size=0.5, random_state=args.seed, stratify=y_holdout
    )

    model = build_pipeline(args.n_estimators, args.max_depth, args.seed)
    model.fit(x_train, y_train)
    threshold = select_threshold(model, x_val, y_val)
    metrics = evaluate(model, x_test, y_test, threshold)

    # Scored on TRAIN as well, so the generalisation gap is observable.
    #
    # Reporting test metrics alone makes overfitting invisible: the number
    # looks fine and nothing says whether the model learned the problem or
    # memorised the rows. Measured on this data, a RandomForest at
    # max_depth=12 reaches train PR-AUC 1.0000 against test 0.87 - a gap of
    # about 0.12 that does NOT shrink as training data grows (checked from 747
    # to 2991 rows; train PR-AUC is 1.0000 at every size).
    #
    # That gap is characteristic of the model, not a defect to tune away.
    # Unpruned trees memorise by construction and bagging keeps test
    # performance stable, which is exactly what the numbers show. What matters
    # is that it is RECORDED - a gap that suddenly widens, or a train score
    # that stops being near-perfect, is a signal about the data.
    train_metrics = evaluate(model, x_train, y_train, threshold)
    metrics.update(
        # `threshold` is excluded: it is the same value in both, chosen on the
        # validation split, so a `train_threshold` key would just be a
        # confusing duplicate in the MLflow run.
        {
            f"train_{key}": value
            for key, value in train_metrics.items()
            if key != "threshold"
        }
    )
    for key in ("precision", "recall", "f1", "roc_auc", "average_precision"):
        metrics[f"{key}_gap"] = train_metrics[key] - metrics[key]

    info: dict = {
        "mlflow_run_id": None,
        "experiment_id": None,
        "model_uri": None,
        "registered_model": args.registered_model,
        "registered_model_version": None,
        "model_id": None,
        # Carried into the lineage artifact so publish_model's record, and
        # anything reading it later, can see which code produced the artifacts
        # without querying MLflow.
        "git_sha": args.git_sha,
        "image_source_sha": args.image_source_sha,
    }

    model_path = Path(args.model_out)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path = Path(args.metrics_out)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(metrics, indent=2))

    if args.cv_folds > 1:
        # Deliberately on the full dataset rather than the training split: the
        # question CV answers is "how much does this score move with the
        # split?", and answering it on one split's subset would understate
        # exactly that variance.
        from sklearn.model_selection import StratifiedKFold, cross_val_score

        folds = StratifiedKFold(
            n_splits=args.cv_folds, shuffle=True, random_state=args.seed
        )
        scores = cross_val_score(
            build_pipeline(args.n_estimators, args.max_depth, args.seed),
            x,
            y,
            cv=folds,
            scoring="average_precision",
        )
        metrics["cv_pr_auc_mean"] = float(scores.mean())
        metrics["cv_pr_auc_std"] = float(scores.std())
        metrics["cv_folds"] = args.cv_folds

    print("evaluation:")
    for key, value in metrics.items():
        print(f"  {key:24s} {value}")

    # The comparison a reader actually needs, spelled out rather than left to
    # be computed from two rows of a table.
    print(
        f"\ngeneralisation gap (train - test): "
        f"f1 {metrics['f1_gap']:+.4f}  "
        f"PR-AUC {metrics['average_precision_gap']:+.4f}"
    )
    if metrics.get("cv_pr_auc_std") is not None:
        print(
            f"  CV PR-AUC {metrics['cv_pr_auc_mean']:.4f} "
            f"+/- {metrics['cv_pr_auc_std']:.4f} over {metrics['cv_folds']} folds"
        )
        if abs(metrics["average_precision_gap"]) < metrics["cv_pr_auc_std"]:
            print(
                "  NOTE: the gap is smaller than the fold-to-fold spread, so "
                "it is not distinguishable from split noise"
            )

    if args.no_mlflow:
        import joblib

        joblib.dump(model, model_path)
        print(f"model written to {model_path} (MLflow logging skipped)")
        if args.lineage_out:
            # Written even here. A pipeline step declares this as an output
            # artifact, and KFP fails the step if a declared output is absent -
            # so a local --no-mlflow run must still produce a well-formed
            # record, with nulls where the registry would have been.
            write_lineage(args.lineage_out, info)
        return 0

    import mlflow
    import mlflow.sklearn

    # Set before set_experiment: that call already talks to the server, so an
    # unset URI sends it to the default ./mlruns and the run is logged nowhere
    # anyone can see - a success with no trace of itself.
    if args.mlflow_tracking_uri:
        mlflow.set_tracking_uri(args.mlflow_tracking_uri)

    mlflow.set_experiment(args.experiment)
    with mlflow.start_run() as run:
        # Lineage as tags, so it is queryable. Together these answer "which
        # dataset revision and which code produced the model serving this
        # prediction?" - two independent axes, because the same bytes trained
        # by different preprocessing give a different model and `dataset_md5`
        # alone cannot tell them apart.
        #
        # Query a serving version's provenance with:
        #   mlflow.search_runs(filter_string="tags.git_sha = '<sha>'")
        # or read the tags off the version in the MLflow UI. The drift alert
        # FraudDatasetDrift tells you to compare preprocessing against the
        # git_sha recorded here.
        mlflow.set_tags(
            {
                "git_sha": args.git_sha,
                "image_source_sha": args.image_source_sha,
                "lineage_consistent": str(
                    lineage_is_consistent(args.git_sha, args.image_source_sha)
                ).lower(),
                "dvc_rev": args.dvc_rev,
                "kfp_pipeline_version": args.pipeline_version,
                "kfp_run_id": args.kfp_run_id,
                "dataset_path": args.data,
                "model_type": "RandomForestClassifier",
            }
        )
        mlflow.log_params(
            {
                "n_estimators": args.n_estimators,
                "max_depth": args.max_depth,
                "test_size": args.test_size,
                "seed": args.seed,
                "class_weight": "balanced",
                "n_features": len(FEATURES),
                "n_train_rows": len(x_train),
                "decision_threshold": threshold,
            }
        )
        mlflow.log_metrics({k: v for k, v in metrics.items() if isinstance(v, (int, float))})

        # An input example makes MLflow infer and store a signature, which is
        # what lets KServe reject malformed requests rather than coercing them.
        #
        # serialization_format="pickle" is deliberate. MLflow 3.x defaults to
        # skops, a sandboxed format that refuses to load types which can crash
        # on deserialisation - and every tree ensemble is on that list, because
        # sklearn.tree._tree.Tree stores raw node indices that .predict()
        # dereferences without bounds checking. Logging a RandomForest with the
        # default therefore fails outright:
        #
        #   MlflowException: The saved sklearn model references untrusted
        #   types ... ['sklearn.tree._tree.Tree']
        #
        # The alternative is skops_trusted_types=["sklearn.tree._tree.Tree"],
        # which works but produces a .skops artifact. KServe's sklearn runtime
        # loads joblib/pickle, so pickle keeps the registered artifact and the
        # served artifact the same object - which is the point of registering
        # it at all.
        #
        # The security trade-off is real and worth naming: pickle executes
        # arbitrary code on load. It is acceptable here only because the
        # artifact never leaves a bucket this platform controls, written by a
        # pipeline whose image is pinned by digest.
        model_info = mlflow.sklearn.log_model(
            model,
            name="model",
            input_example=x_test.head(5),
            registered_model_name=args.registered_model,
            serialization_format="pickle",
        )

        # The registered version number is captured, not discarded.
        #
        # Everything downstream is keyed by it: the drift reference is
        # published to reference/<model>/<version>/, and the InferenceService's
        # modelUri names one version's artifacts. Without it those steps
        # would have to ask the registry "what is the latest?", which is a
        # race - two runs finishing close together would each publish against
        # the other's version.
        info = {
            "mlflow_run_id": run.info.run_id,
            "experiment_id": run.info.experiment_id,
            "model_uri": f"runs:/{run.info.run_id}/model",
            "registered_model": args.registered_model,
            "registered_model_version": model_info.registered_model_version,
            "model_id": model_info.model_id,
        }
        print("\nlineage:")
        for key, value in info.items():
            print(f"  {key:20s} {value}")
        Path(args.model_out).with_suffix(".lineage.json").write_text(json.dumps(info, indent=2))

    if args.lineage_out:
        write_lineage(args.lineage_out, info)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
