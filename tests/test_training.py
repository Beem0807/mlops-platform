"""Training: the generalisation gap is measured, not assumed.

These tests do not assert that the model is good. They assert that the
evidence needed to judge it is recorded - which is the MLOps concern. A
pipeline that registers a model with only test metrics makes overfitting
invisible: the number looks fine and nothing says whether the model learned the
problem or memorised the rows.

The measured facts on this data, for context:

    max_depth=12  train PR-AUC 1.0000, test ~0.87   gap ~0.126
    the gap does not shrink from 747 to 2991 training rows
    5-fold CV PR-AUC 0.915 +/- 0.029

So the fold-to-fold spread is larger than the difference between
hyperparameter settings, which is why a single split is not enough to compare
two models - and why these tests check for the CV numbers rather than for a
threshold on any one score.
"""

from __future__ import annotations

import warnings

import pytest

warnings.filterwarnings("ignore")
pytest.importorskip("sklearn")

import pandas as pd  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402

from common.schema import FEATURES, TARGET  # noqa: E402
from preprocessing.preprocess import preprocess  # noqa: E402
from training.train import build_pipeline, evaluate, select_threshold  # noqa: E402


@pytest.fixture(scope="module")
def splits(sample_frame):
    prepared, _ = preprocess(sample_frame)
    x, y = prepared[FEATURES], prepared[TARGET]
    x_train, x_hold, y_train, y_hold = train_test_split(
        x, y, test_size=0.4, random_state=42, stratify=y
    )
    x_val, x_test, y_val, y_test = train_test_split(
        x_hold, y_hold, test_size=0.5, random_state=42, stratify=y_hold
    )
    return dict(
        x_train=x_train, y_train=y_train,
        x_val=x_val, y_val=y_val,
        x_test=x_test, y_test=y_test,
    )


@pytest.fixture(scope="module")
def fitted(splits):
    model = build_pipeline(n_estimators=50, max_depth=12, seed=42)
    model.fit(splits["x_train"], splits["y_train"])
    threshold = select_threshold(model, splits["x_val"], splits["y_val"])
    return model, threshold


class TestPipelineShape:
    def test_scaler_is_inside_the_pipeline(self, fitted):
        # KServe loads a single pickled object and calls .predict() on raw
        # input. A separate preprocessing artifact would mean serving applies
        # different scaling from evaluation - which does not fail, it degrades.
        model, _ = fitted
        assert "preprocess" in model.named_steps
        assert "model" in model.named_steps

    def test_class_weight_is_balanced(self, fitted):
        # 0.17% positives in the real data. Without this the model can reach
        # 99.8% accuracy by predicting "not fraud" every time.
        model, _ = fitted
        assert model.named_steps["model"].class_weight == "balanced"

    def test_is_deterministic_for_a_seed(self, splits):
        a = build_pipeline(20, 4, 7).fit(splits["x_train"], splits["y_train"])
        b = build_pipeline(20, 4, 7).fit(splits["x_train"], splits["y_train"])
        pd.testing.assert_series_equal(
            pd.Series(a.predict_proba(splits["x_test"])[:, 1]),
            pd.Series(b.predict_proba(splits["x_test"])[:, 1]),
        )


class TestThresholdSelection:
    def test_chosen_on_validation_not_test(self, splits, fitted):
        # The reported metrics must not be the ones the threshold was fitted
        # to, or they are optimistic by construction.
        model, threshold = fitted
        on_val = select_threshold(model, splits["x_val"], splits["y_val"])
        assert threshold == on_val

    def test_is_a_probability(self, fitted):
        _model, threshold = fitted
        assert 0.0 < threshold < 1.0

    def test_not_the_naive_half(self, fitted):
        # 0.5 is the wrong default under class imbalance; the point of
        # selecting it is that it moves.
        _model, threshold = fitted
        assert threshold != 0.5


class TestGapIsMeasurable:
    """The actual subject of this file."""

    def test_train_and_test_are_both_scored(self, splits, fitted):
        model, threshold = fitted
        train = evaluate(model, splits["x_train"], splits["y_train"], threshold)
        test = evaluate(model, splits["x_test"], splits["y_test"], threshold)
        for key in ("precision", "recall", "f1", "roc_auc", "average_precision"):
            assert key in train and key in test

    def test_the_model_memorises_the_training_set(self, splits, fitted):
        # Documented rather than treated as a defect: unpruned trees memorise
        # by construction. The test exists so that if this STOPS being true,
        # someone notices and asks why.
        model, threshold = fitted
        train = evaluate(model, splits["x_train"], splits["y_train"], threshold)
        assert train["average_precision"] > 0.99

    def test_gap_is_positive_and_bounded(self, splits, fitted):
        model, threshold = fitted
        train = evaluate(model, splits["x_train"], splits["y_train"], threshold)
        test = evaluate(model, splits["x_test"], splits["y_test"], threshold)
        gap = train["average_precision"] - test["average_precision"]
        assert gap > 0, "train should not score worse than test"
        # Loose on purpose: this asserts "the gap has not exploded", not a
        # tuned value. A tight bound here would fail on every reseed.
        assert gap < 0.4

    def test_test_performance_is_not_degenerate(self, splits, fitted):
        # Guards the other direction: memorisation that also destroyed test
        # performance would be a real problem, not a property of the model.
        model, threshold = fitted
        test = evaluate(model, splits["x_test"], splits["y_test"], threshold)
        assert test["average_precision"] > 0.5
        assert test["recall"] > 0.5


class TestCrossValidation:
    def test_fold_spread_exceeds_small_hyperparameter_differences(self, sample_frame):
        # The reason a single split cannot be used to compare two models here,
        # and the reason model promotion is a human decision rather than a
        # metric threshold.
        from sklearn.model_selection import StratifiedKFold, cross_val_score

        prepared, _ = preprocess(sample_frame)
        x, y = prepared[FEATURES], prepared[TARGET]
        folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)

        shallow = cross_val_score(
            build_pipeline(50, 4, 42), x, y, cv=folds, scoring="average_precision"
        )
        deep = cross_val_score(
            build_pipeline(50, 12, 42), x, y, cv=folds, scoring="average_precision"
        )
        difference = abs(shallow.mean() - deep.mean())
        spread = max(shallow.std(), deep.std())
        assert spread > difference, (
            f"depth 4 vs 12 differ by {difference:.4f} while the fold spread is "
            f"{spread:.4f} - tuning depth on one split would be chasing noise"
        )


class TestMetricChoice:
    def test_average_precision_is_reported(self, splits, fitted):
        # PR-AUC, not accuracy. At a 0.17% base rate, accuracy is ~99.8% for a
        # model that predicts nothing.
        model, threshold = fitted
        assert "average_precision" in evaluate(
            model, splits["x_test"], splits["y_test"], threshold
        )

    def test_confusion_counts_are_reported(self, splits, fitted):
        # So a reader can recompute any metric and see the actual cost.
        model, threshold = fitted
        metrics = evaluate(model, splits["x_test"], splits["y_test"], threshold)
        for key in ("true_positives", "false_positives", "true_negatives", "false_negatives"):
            assert key in metrics
        assert (
            metrics["true_positives"] + metrics["false_negatives"]
            == (splits["y_test"] == 1).sum()
        )


class TestLineageGuard:
    """Registering a model whose provenance is untraceable is refused.

    `git_sha=unknown` is the default, so it is what you get by leaving the
    Kubeflow UI's parameter form alone - the easiest path to a registered model
    nobody can trace. The FraudDatasetDrift alert exists to tell an operator
    "compare current preprocessing against the serving model's git_sha", and
    with `unknown` there is nothing to compare against.

    The guard runs before the dataset is read, so these tests pass a path that
    does not exist: reaching FileNotFoundError proves the guard let the run
    through, and SystemExit proves it did not.
    """

    @staticmethod
    def run_main(monkeypatch, *extra, data="/nonexistent/data.csv"):
        from training.train import main

        monkeypatch.setattr(
            "sys.argv",
            [
                "train.py",
                "--data", data,
                "--model-out", "/nonexistent/model.pkl",
                "--metrics-out", "/nonexistent/metrics.json",
                *extra,
            ],
        )
        return main()

    def test_refuses_to_register_without_a_commit(self, monkeypatch):
        with pytest.raises(SystemExit) as excinfo:
            self.run_main(monkeypatch)
        assert "git_sha=unknown" in str(excinfo.value)

    def test_the_refusal_names_a_way_forward(self, monkeypatch):
        # An error that states a rule without stating the remedy just moves the
        # problem to whoever reads the log.
        with pytest.raises(SystemExit) as excinfo:
            self.run_main(monkeypatch)
        message = str(excinfo.value)
        assert "submit-run.py" in message
        assert "--allow-unknown-lineage" in message

    def test_refuses_before_touching_the_dataset(self, monkeypatch):
        # Cheap failure. If the guard ran after training it would cost a full
        # fit to learn the run was never going to be registrable.
        with pytest.raises(SystemExit):
            self.run_main(monkeypatch, data="/nonexistent/data.csv")

    def test_an_explicit_commit_passes_the_guard(self, monkeypatch):
        with pytest.raises(FileNotFoundError):
            self.run_main(monkeypatch, "--git-sha", "a" * 40)

    def test_the_override_passes_the_guard(self, monkeypatch):
        with pytest.raises(FileNotFoundError):
            self.run_main(monkeypatch, "--allow-unknown-lineage")

    def test_no_mlflow_is_unaffected(self, monkeypatch):
        # Nothing is registered, so there is no provenance to protect. A local
        # run must stay runnable without inventing a commit.
        with pytest.raises(FileNotFoundError):
            self.run_main(monkeypatch, "--no-mlflow")

    def test_a_blank_commit_is_refused(self, monkeypatch):
        # The registered spec carries a real default, so the way to get here is
        # to CLEAR the field in the Kubeflow form. An empty string would sail
        # past a `== "unknown"` test and register a version tagged with
        # nothing at all.
        with pytest.raises(SystemExit, match="git_sha=unknown"):
            self.run_main(monkeypatch, "--git-sha", "")

    def test_whitespace_is_refused_too(self, monkeypatch):
        with pytest.raises(SystemExit, match="git_sha=unknown"):
            self.run_main(monkeypatch, "--git-sha", "   ")

    def test_a_blank_commit_still_passes_under_the_override(self, monkeypatch):
        with pytest.raises(FileNotFoundError):
            self.run_main(monkeypatch, "--git-sha", "", "--allow-unknown-lineage")

    def test_the_env_var_is_still_honoured(self, monkeypatch):
        # The pipeline passes --git-sha, but GIT_SHA remains supported for a
        # container run outside KFP.
        monkeypatch.setenv("GIT_SHA", "b" * 40)
        with pytest.raises(FileNotFoundError):
            self.run_main(monkeypatch)


class TestLineageConsistency:
    """`git_sha` is a claim; `image_source_sha` is what ran.

    They agree when the pinned image is current. They diverge when a run was
    submitted against a commit newer than the image - which trains old code
    while recording a new commit. train.yml refuses that case up front, but the
    tag is what makes an already-registered model's inconsistency findable.
    """

    def test_matching_shas_are_consistent(self):
        from training.train import lineage_is_consistent

        assert lineage_is_consistent("a" * 40, "a" * 40) is True

    def test_differing_shas_are_not(self):
        from training.train import lineage_is_consistent

        assert lineage_is_consistent("a" * 40, "b" * 40) is False

    def test_an_unknown_image_sha_is_absence_not_disagreement(self):
        # An image built before the build-arg cannot report its provenance.
        # Flagging all of those would bury the real cases.
        from training.train import lineage_is_consistent

        assert lineage_is_consistent("a" * 40, "unknown") is True

    def test_an_unknown_git_sha_still_compares(self):
        # train.py refuses to register with git_sha=unknown, so this only
        # arises under --allow-unknown-lineage - where a real image sha is a
        # genuine mismatch worth recording.
        from training.train import lineage_is_consistent

        assert lineage_is_consistent("unknown", "b" * 40) is False

    def test_the_image_sha_defaults_from_the_environment(self, monkeypatch):
        # Supplied by the image, not by the pipeline - nothing passes
        # --image-source-sha, so the env default is the whole mechanism.
        monkeypatch.setenv("IMAGE_SOURCE_SHA", "e" * 40)
        with pytest.raises(FileNotFoundError):
            TestLineageGuard.run_main(monkeypatch, "--git-sha", "e" * 40)
