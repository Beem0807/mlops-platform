"""The dataset contract.

common/schema.py is imported by the validator, the preprocessor, the trainer
and the monitoring decoder. Everything downstream is positional or keyed by
these names, so the invariants below are the ones whose violation would be
silent rather than loud: a reordered feature list produces confident nonsense
rather than an error.
"""

from __future__ import annotations

from common import schema


def test_twenty_eight_pca_components_in_published_order():
    assert schema.PCA_FEATURES == [f"V{i}" for i in range(1, 29)]
    assert len(schema.PCA_FEATURES) == 28


def test_features_are_the_components_plus_amount():
    assert schema.FEATURES == schema.PCA_FEATURES + [schema.AMOUNT_FEATURE]
    assert len(schema.FEATURES) == 29


def test_time_is_not_a_feature():
    # Time is seconds since the first transaction in this particular capture.
    # Training on it learns "fraud happens at second 140,000", which is true of
    # the file and meaningless in production.
    assert schema.TIME_COLUMN not in schema.FEATURES
    assert schema.TIME_COLUMN in schema.ALL_COLUMNS


def test_target_is_not_a_feature():
    assert schema.TARGET not in schema.FEATURES


def test_id_column_is_not_a_feature():
    assert schema.ID_COLUMN not in schema.FEATURES


def test_no_duplicate_feature_names():
    assert len(set(schema.FEATURES)) == len(schema.FEATURES)


def test_all_columns_is_the_raw_file_layout():
    assert schema.ALL_COLUMNS[0] == schema.TIME_COLUMN
    assert schema.ALL_COLUMNS[-1] == schema.TARGET
    assert set(schema.ALL_COLUMNS) == set(schema.FEATURES) | {
        schema.TIME_COLUMN,
        schema.TARGET,
    }


def test_there_are_no_categorical_features():
    # All 29 are numeric, which is why preprocessing has no encoder.
    assert schema.CATEGORICAL_FEATURES == []
    assert schema.NUMERIC_FEATURES == schema.FEATURES


def test_published_reference_values_are_self_consistent():
    assert schema.EXPECTED_FRAUD < schema.EXPECTED_ROWS
    assert schema.EXPECTED_FRAUD_RATE == schema.EXPECTED_FRAUD / schema.EXPECTED_ROWS
    # The real rate is 0.1727%.
    assert 0.0017 < schema.EXPECTED_FRAUD_RATE < 0.0018


def test_fraud_rate_bounds_bracket_the_real_rate():
    assert schema.MIN_FRAUD_RATE < schema.EXPECTED_FRAUD_RATE < schema.MAX_FRAUD_RATE


# Measured over all 284,807 rows of the real ULB file. The bounds were once
# +/-100 with a comment claiming that was "far outside anything in the real
# data" - these two values are what disproved it, and validate.py rejected the
# real dataset until the bounds were widened.
REAL_PCA_MIN = -113.7433   # V5
REAL_PCA_MAX = 120.5895    # V7


def test_bounds_accept_the_real_dataset_extremes():
    # The regression this prevents is severe and silent: the committed sample
    # contains no row this extreme, so every test here passed while the real
    # file could not get through the validation gate.
    low, high = schema.PCA_BOUNDS
    assert low <= REAL_PCA_MIN, (
        f"PCA_BOUNDS lower bound {low} rejects V5's real minimum {REAL_PCA_MIN}"
    )
    assert high >= REAL_PCA_MAX, (
        f"PCA_BOUNDS upper bound {high} rejects V7's real maximum {REAL_PCA_MAX}"
    )


def test_bounds_still_leave_headroom_without_being_useless():
    # Wide enough for real data, narrow enough to catch a mis-parsed file.
    low, high = schema.PCA_BOUNDS
    assert low >= 10 * REAL_PCA_MIN and high <= 10 * REAL_PCA_MAX


def test_bounds_are_generous_enough_for_real_data():
    # These exist to catch a corrupt or mis-parsed file, not an unusual
    # transaction, so they must not be tight.
    low, high = schema.PCA_BOUNDS
    assert low < -50 and high > 50
    amount_low, amount_high = schema.AMOUNT_BOUNDS
    assert amount_low == 0.0, "a negative charge is a refund, not a purchase"
    assert amount_high > 25_000


class TestAgainstTheCommittedSample:
    def test_sample_has_exactly_the_declared_columns(self, sample_frame):
        assert list(sample_frame.columns) == schema.ALL_COLUMNS

    def test_sample_features_are_all_numeric(self, sample_frame):
        import pandas as pd

        for column in schema.FEATURES:
            assert pd.api.types.is_numeric_dtype(sample_frame[column]), column

    def test_sample_target_is_binary(self, sample_frame):
        assert set(sample_frame[schema.TARGET].unique()) <= {0, 1}

    def test_sample_has_no_duplicate_rows(self, sample_frame):
        # A duplicated positive lands in both the train and test split, so the
        # model is scored on rows it has already memorised. An earlier version
        # of the committed sample had nine, from sampling with replacement.
        assert sample_frame.duplicated().sum() == 0

    def test_sample_is_enriched_not_representative(self, sample_frame):
        # Deliberately NOT the real rate. Asserted so nobody quotes metrics
        # from this file as though they were real.
        rate = (sample_frame[schema.TARGET] == 1).mean()
        assert rate > 10 * schema.EXPECTED_FRAUD_RATE
        assert rate <= schema.MAX_FRAUD_RATE

    def test_sample_values_are_inside_the_validation_bounds(self, sample_frame):
        low, high = schema.PCA_BOUNDS
        for column in schema.PCA_FEATURES:
            assert sample_frame[column].min() >= low, column
            assert sample_frame[column].max() <= high, column
        amount_low, amount_high = schema.AMOUNT_BOUNDS
        assert sample_frame[schema.AMOUNT_FEATURE].min() >= amount_low
        assert sample_frame[schema.AMOUNT_FEATURE].max() <= amount_high
