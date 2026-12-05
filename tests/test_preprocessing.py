"""The validation gate and the preprocessing step.

The gate's job is to fail, so most of these assert rejection. The important
structural property is the separation between errors and warnings: a duplicate
row is a warning because the real ULB dataset contains duplicates, and
rejecting them would reject the real dataset.
"""

from __future__ import annotations

import json

import pandas as pd
import pytest

from common import schema
from preprocessing.preprocess import QUANTILES, preprocess, reference_profile
from preprocessing.validate import MIN_POSITIVES, MIN_ROWS, validate


@pytest.fixture
def good(sample_frame):
    return sample_frame.copy()


class TestValidateAccepts:
    def test_the_committed_sample(self, good):
        errors, _warnings, facts = validate(good, reference=False)
        assert errors == []
        assert facts["rows"] == len(good)
        assert facts["positives"] == int((good[schema.TARGET] == 1).sum())

    def test_extra_columns_are_a_warning_not_an_error(self, good):
        # An ingestion batch may carry an id or a received-at timestamp.
        # Preprocessing selects by name and drops them.
        good["received_at"] = "2026-01-01"
        errors, warnings, _ = validate(good, reference=False)
        assert errors == []
        assert any("unexpected columns" in w for w in warnings)

    def test_duplicates_are_a_warning_not_an_error(self, good):
        # The real ULB file has exact duplicates. Rejecting them would reject
        # the real dataset.
        with_dupes = pd.concat([good, good.head(5)], ignore_index=True)
        errors, warnings, facts = validate(with_dupes, reference=False)
        assert errors == []
        assert facts["duplicate_rows"] == 5
        assert any("duplicate" in w for w in warnings)


class TestValidateRejects:
    def test_missing_required_column(self, good):
        errors, _, _ = validate(good.drop(columns=["V5"]), reference=False)
        assert any("missing required columns" in e for e in errors)

    def test_missing_column_short_circuits(self, good):
        # Everything after indexes by name, so it must stop rather than
        # produce a cascade of KeyErrors.
        errors, _, _ = validate(good.drop(columns=["V5"]), reference=False)
        assert len(errors) == 1

    def test_non_numeric_column(self, good):
        good["V3"] = "not-a-number"
        errors, _, _ = validate(good, reference=False)
        assert any("non-numeric" in e for e in errors)

    def test_nulls(self, good):
        good.loc[0, "V7"] = None
        errors, _, _ = validate(good, reference=False)
        assert any("null values" in e for e in errors)

    def test_too_few_rows(self, good):
        errors, _, _ = validate(good.head(MIN_ROWS - 1), reference=False)
        assert any(str(MIN_ROWS) in e for e in errors)

    def test_label_not_binary(self, good):
        good[schema.TARGET] = 7
        errors, _, _ = validate(good, reference=False)
        assert any("must be 0 or 1" in e for e in errors)

    def test_too_few_positives(self, good):
        # Below this a stratified split cannot yield usable recall.
        mostly_negative = pd.concat(
            [good[good[schema.TARGET] == 0], good[good[schema.TARGET] == 1].head(3)],
            ignore_index=True,
        )
        errors, _, _ = validate(mostly_negative, reference=False)
        assert any(str(MIN_POSITIVES) in e for e in errors)

    def test_implausible_fraud_rate(self, good):
        # 40% positives means mislabelled data far more often than a fraud wave.
        half = pd.concat(
            [good[good[schema.TARGET] == 1]] * 40 + [good[good[schema.TARGET] == 0].head(200)],
            ignore_index=True,
        )
        errors, _, _ = validate(half, reference=False)
        assert any("fraud rate" in e for e in errors)

    def test_pca_out_of_bounds(self, good):
        good.loc[0, "V1"] = 10_000.0
        errors, _, _ = validate(good, reference=False)
        assert any("PCA components outside" in e for e in errors)

    def test_negative_amount(self, good):
        good.loc[0, schema.AMOUNT_FEATURE] = -5.0
        errors, _, _ = validate(good, reference=False)
        assert any(schema.AMOUNT_FEATURE in e and "outside" in e for e in errors)


class TestReferenceDatasetMode:
    def test_sample_is_not_the_reference_dataset(self, good):
        # --reference-dataset asserts the published ULB counts exactly. The
        # sample is a slice, so it must fail in that mode and pass without it.
        errors, _, _ = validate(good, reference=True)
        assert any(str(schema.EXPECTED_ROWS) in e for e in errors)
        assert validate(good, reference=False)[0] == []


class TestPreprocess:
    def test_drops_exact_duplicates(self, good):
        with_dupes = pd.concat([good, good.head(7)], ignore_index=True)
        _out, stats = preprocess(with_dupes)
        assert stats["exact_duplicates_dropped"] == 7

    def test_output_has_no_duplicate_feature_rows(self, good):
        # The property that actually matters. Deduplicating the raw frame is
        # not enough: two rows differing only in Time survive that pass and
        # become identical once Time is dropped. The committed sample has zero
        # duplicates with Time and five without it, and those five would land
        # on both sides of the train/test split.
        out, stats = preprocess(good)
        assert out.duplicated().sum() == 0
        assert stats["feature_duplicates_dropped"] == 5

    def test_duplicates_dropped_is_the_sum_of_both_passes(self, good):
        with_dupes = pd.concat([good, good.head(7)], ignore_index=True)
        _out, stats = preprocess(with_dupes)
        assert stats["duplicates_dropped"] == (
            stats["exact_duplicates_dropped"] + stats["feature_duplicates_dropped"]
        )

    def test_rows_differing_only_in_time_are_collapsed(self, good):
        pair = good.head(1).copy()
        shifted = pair.copy()
        shifted[schema.TIME_COLUMN] = shifted[schema.TIME_COLUMN] + 1000
        frame = pd.concat([good, shifted], ignore_index=True)
        _out, stats = preprocess(frame)
        # Not an exact duplicate (Time differs), so only the second pass sees it.
        assert stats["feature_duplicates_dropped"] >= 1

    def test_conflicting_labels_are_counted_not_resolved(self, good):
        # Same features, opposite label. Picking one is a judgement no
        # preprocessing step should make quietly, so both are kept and the
        # group is reported.
        flipped = good.head(1).copy()
        flipped[schema.TARGET] = 1 - flipped[schema.TARGET]
        frame = pd.concat([good, flipped], ignore_index=True)
        out, stats = preprocess(frame)
        assert stats["conflicting_label_groups"] == 1
        assert len(out) == len(preprocess(good)[0]) + 1

    def test_drops_time_and_keeps_the_rest(self, good):
        out, stats = preprocess(good)
        assert schema.TIME_COLUMN not in out.columns
        assert stats["time_column_dropped"] is True
        assert list(out.columns) == schema.FEATURES + [schema.TARGET]

    def test_reindexes_by_name_so_column_order_cannot_leak(self, good):
        # A source file with shuffled columns must produce identical output;
        # scikit-learn is positional, so a reordered frame would train a model
        # whose feature positions are wrong.
        shuffled = good[list(reversed(good.columns))]
        out_a, _ = preprocess(good)
        out_b, _ = preprocess(shuffled)
        assert list(out_a.columns) == list(out_b.columns)
        pd.testing.assert_frame_equal(
            out_a.reset_index(drop=True), out_b.reset_index(drop=True)
        )

    def test_does_not_scale(self, good):
        # Scaling lives inside the sklearn Pipeline so the served object
        # carries its own. Scaling here as well would mean serving applies a
        # scaler fitted on already-scaled data - which does not fail, it
        # quietly degrades.
        out, _ = preprocess(good)
        # The same two passes preprocess applies, so this compares values
        # rather than row counts.
        expected = (
            good.drop_duplicates()
            .reset_index(drop=True)[schema.FEATURES + [schema.TARGET]]
            .drop_duplicates()
            .reset_index(drop=True)
        )
        pd.testing.assert_series_equal(
            out[schema.AMOUNT_FEATURE],
            expected[schema.AMOUNT_FEATURE],
            check_names=False,
        )

    def test_row_accounting_adds_up(self, good):
        out, stats = preprocess(good)
        assert stats["rows_in"] - stats["duplicates_dropped"] == stats["rows_out"] == len(out)


class TestReferenceProfile:
    def test_covers_every_feature(self, good):
        out, _ = preprocess(good)
        profile = reference_profile(out)
        assert set(profile["features"]) == set(schema.FEATURES)

    def test_records_the_interpretable_feature(self, good):
        # The monitoring job leads with Amount rather than naming an
        # anonymised component, so the profile says which one that is.
        out, _ = preprocess(good)
        assert reference_profile(out)["interpretable_feature"] == schema.AMOUNT_FEATURE

    def test_quantiles_are_monotonic(self, good):
        out, _ = preprocess(good)
        profile = reference_profile(out)
        for name, stats in profile["features"].items():
            values = [stats["quantiles"][str(q)] for q in QUANTILES]
            assert values == sorted(values), name
            assert stats["min"] <= values[0]
            assert stats["max"] >= values[-1]

    def test_profile_is_json_serialisable(self, good):
        # It is written to a file and read by the exporter, so a numpy scalar
        # leaking in would fail at write time.
        out, _ = preprocess(good)
        json.dumps(reference_profile(out))
