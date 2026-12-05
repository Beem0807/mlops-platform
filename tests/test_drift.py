"""Drift detection.

The design decision these tests exist to protect: Amount drift is reported
separately from the dataset-level rollup. 28 of the 29 features are anonymised
PCA components, so "V14 drifted" cannot be acted on, while Amount can.

The case that proves it is test_amount_shift_does_not_trip_the_dataset_rollup -
a 5x shift in the one interpretable feature leaves `dataset_drifted` False,
because one column out of 29 is below the share threshold. An alert on the
rollup alone would miss the only change a human could investigate.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("evidently")
warnings.filterwarnings("ignore")

from common.schema import AMOUNT_FEATURE, FEATURES, PCA_FEATURES  # noqa: E402
from monitoring.drift import (  # noqa: E402
    DATASET_DRIFT_SHARE,
    DRIFT_THRESHOLD,
    MIN_CURRENT_ROWS,
    InsufficientData,
    compute,
)


def frame(n, seed=0, amount_mu=3.0):
    rng = np.random.default_rng(seed)
    data = {}
    for column in FEATURES:
        if column == AMOUNT_FEATURE:
            data[column] = np.abs(rng.lognormal(amount_mu, 1.0, n))
        else:
            data[column] = rng.normal(0, 1, n)
    return pd.DataFrame(data)


@pytest.fixture(scope="module")
def reference():
    return frame(3000, seed=1)


class TestNoDrift:
    def test_same_distribution(self, reference):
        current = frame(1000, seed=2)
        report = compute(reference, current)
        assert report["amount_drifted"] is False
        assert report["dataset_drifted"] is False

    def test_reports_row_counts(self, reference):
        report = compute(reference, frame(900, seed=3))
        assert report["reference_rows"] == len(reference)
        assert report["current_rows"] == 900

    def test_publishes_the_threshold_it_used(self, reference):
        # The exporter exposes this as a gauge so a Grafana alert and the
        # report cannot disagree about the threshold.
        assert compute(reference, frame(900, seed=4))["threshold"] == DRIFT_THRESHOLD

    def test_scores_cover_every_feature(self, reference):
        report = compute(reference, frame(900, seed=5))
        assert set(report["scores"]) == set(FEATURES)


class TestAmountDrift:
    def test_detects_an_amount_shift(self, reference):
        current = frame(1000, seed=6)
        current[AMOUNT_FEATURE] = current[AMOUNT_FEATURE] * 5
        report = compute(reference, current)
        assert report["amount_drift"] > DRIFT_THRESHOLD
        assert report["amount_drifted"] is True

    def test_amount_shift_does_not_trip_the_dataset_rollup(self, reference):
        # THE case for separating the two signals. One column of 29 is well
        # below the dataset share threshold, so a dashboard or alert watching
        # only the rollup would show "no drift" while the single interpretable
        # feature moved 5x.
        current = frame(1000, seed=7)
        current[AMOUNT_FEATURE] = current[AMOUNT_FEATURE] * 5
        report = compute(reference, current)
        assert report["amount_drifted"] is True
        assert report["dataset_drifted"] is False
        assert report["drifted_share"] < DATASET_DRIFT_SHARE

    def test_amount_appears_in_drifted_columns(self, reference):
        current = frame(1000, seed=8)
        current[AMOUNT_FEATURE] = current[AMOUNT_FEATURE] * 5
        assert AMOUNT_FEATURE in compute(reference, current)["drifted_columns"]


class TestPcaDrift:
    def test_single_component_is_treated_as_noise(self, reference):
        # At this dimensionality one component moving is not a dataset shift.
        current = frame(1000, seed=9)
        current["V14"] = current["V14"] + 5
        report = compute(reference, current)
        assert report["dataset_drifted"] is False
        assert report["pca_drifted_count"] >= 1

    def test_broad_shift_trips_the_rollup(self, reference):
        # A shift across most components usually means an upstream feature
        # pipeline changed rather than a change in traffic.
        current = frame(1000, seed=10)
        for column in PCA_FEATURES:
            current[column] = current[column] + 1.5
        report = compute(reference, current)
        assert report["dataset_drifted"] is True
        assert report["pca_drift_share"] > 0.5

    def test_pca_is_aggregated_not_enumerated(self, reference):
        # The exported shape is a share and a max, not 28 named gauges -
        # naming an anonymised component helps nobody.
        report = compute(reference, frame(900, seed=11))
        assert 0.0 <= report["pca_drift_share"] <= 1.0
        assert report["pca_drift_max"] is not None
        assert report["pca_drifted_count"] <= len(PCA_FEATURES)


class TestRefusesToGuess:
    def test_too_few_rows(self, reference):
        # Below this, Wasserstein over 29 columns is dominated by sampling
        # noise and would alert on nothing.
        with pytest.raises(InsufficientData, match=str(MIN_CURRENT_ROWS)):
            compute(reference, frame(MIN_CURRENT_ROWS - 1, seed=12))

    def test_exactly_the_minimum_is_allowed(self, reference):
        report = compute(reference, frame(MIN_CURRENT_ROWS, seed=13))
        assert report["current_rows"] == MIN_CURRENT_ROWS

    def test_missing_feature(self, reference):
        with pytest.raises(InsufficientData, match="missing features"):
            compute(reference, frame(900, seed=14).drop(columns=["V3"]))

    def test_insufficient_data_is_not_no_drift(self, reference):
        # The distinction the exporter depends on: it must not publish zeros,
        # because a zero reads as "no drift" when the truth is "cannot tell".
        with pytest.raises(InsufficientData):
            compute(reference, frame(10, seed=15))


class TestOutputContract:
    """The exporter reads these keys, so their absence breaks the gauges."""

    REQUIRED = (
        "reference_rows",
        "current_rows",
        "threshold",
        "amount_drift",
        "amount_drifted",
        "pca_drift_share",
        "pca_drift_max",
        "pca_drifted_count",
        "dataset_drifted",
        "drifted_share",
        "drifted_count",
        "drifted_columns",
        "scores",
    )

    def test_all_keys_present(self, reference):
        report = compute(reference, frame(900, seed=16))
        assert set(self.REQUIRED) <= set(report)

    def test_report_is_json_serialisable(self, reference):
        import json

        json.dumps(compute(reference, frame(900, seed=17)))

    def test_flags_are_real_bools_not_numpy(self, reference):
        # A numpy bool_ fails json.dumps, and the report is written to a file.
        report = compute(reference, frame(900, seed=18))
        assert isinstance(report["dataset_drifted"], bool)
        assert isinstance(report["amount_drifted"], bool)
