"""What `scripts/drift-fixture.py` actually does to the data.

The fixture is how every drift demo and every manual verification of the
monitoring chain is driven, so a mode that stops doing what its name says
invalidates the exercise rather than failing it. Nothing tested `perturb()`
until a comment on the `rate` branch was found asserting the opposite of the
module docstring - the docstring citing a measurement, the comment citing
intuition - and neither was wrong loudly enough for anyone to notice.

Two layers here. The contract tests pin what each mode touches and what it
leaves alone, and need nothing but pandas. The behaviour test at the bottom
pins the claim that caused the contradiction, and runs real evidently.

The script's filename is hyphenated, so it cannot be imported as a module;
importlib loads it by path, which is also what keeps it honest - the tests
exercise the file CI and humans run, not a copy.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pandas as pd
import pytest

from common.schema import AMOUNT_FEATURE, PCA_FEATURES, TARGET

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "applications/fraud-detection/data/samples/creditcard-sample.csv"


def _load_fixture():
    spec = importlib.util.spec_from_file_location(
        "drift_fixture", ROOT / "scripts" / "drift-fixture.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def perturb():
    return _load_fixture().perturb


@pytest.fixture(scope="module")
def base() -> pd.DataFrame:
    frame = pd.read_csv(SAMPLE)
    return frame.sample(n=1000, random_state=42).reset_index(drop=True)


class TestNone:
    """The negative control. `rate` is not one; this is."""

    def test_is_the_identity(self, perturb, base):
        pd.testing.assert_frame_equal(perturb(base, "none", 5.0, 42), base)


class TestAmount:
    def test_scales_amount_multiplicatively(self, perturb, base):
        out = perturb(base, "amount", 5.0, 42)
        # Multiplicative, not additive: Amount is lognormal-ish, and a
        # distribution test looks at the shape, which adding a constant does
        # not change.
        pd.testing.assert_series_equal(out[AMOUNT_FEATURE], base[AMOUNT_FEATURE] * 5.0)

    def test_leaves_every_other_feature_alone(self, perturb, base):
        out = perturb(base, "amount", 5.0, 42)
        for column in PCA_FEATURES:
            pd.testing.assert_series_equal(out[column], base[column])

    def test_does_not_change_the_class_mix(self, perturb, base):
        out = perturb(base, "amount", 5.0, 42)
        assert (out[TARGET] == 1).mean() == (base[TARGET] == 1).mean()
        assert len(out) == len(base)


class TestPca:
    def test_shifts_every_component(self, perturb, base):
        out = perturb(base, "pca", 1.5, 42)
        for column in PCA_FEATURES:
            pd.testing.assert_series_equal(out[column], base[column] + 1.5)

    def test_leaves_amount_alone(self, perturb, base):
        out = perturb(base, "pca", 1.5, 42)
        pd.testing.assert_series_equal(out[AMOUNT_FEATURE], base[AMOUNT_FEATURE])


class TestRate:
    """Changes the class mix and edits no feature value."""

    def test_adds_rows(self, perturb, base):
        out = perturb(base, "rate", 4.0, 42)
        assert len(out) > len(base)

    def test_raises_the_fraud_rate(self, perturb, base):
        out = perturb(base, "rate", 4.0, 42)
        assert (out[TARGET] == 1).mean() > (base[TARGET] == 1).mean()

    def test_edits_no_feature_value(self, perturb, base):
        """Every row is a row that was already in the source.

        This is the property the mode depends on: it reweights, it does not
        synthesise. If a value appeared that was not in the input, the drift it
        produces would be an artefact of this script rather than of the mix.
        """
        out = perturb(base, "rate", 4.0, 42)
        for column in [AMOUNT_FEATURE, *PCA_FEATURES]:
            assert set(out[column]).issubset(set(base[column]))

    def test_is_deterministic(self, perturb, base):
        pd.testing.assert_frame_equal(
            perturb(base, "rate", 4.0, 42), perturb(base, "rate", 4.0, 42)
        )


class TestRateReallyDrifts:
    """The claim that caused the contradiction, as an assertion.

    `rate` edits no feature and input drift fires anyway, because fraud rows
    occupy different regions of feature space than legitimate ones - the
    separability that makes the model possible at all. The marginal is a
    weighted average of the two class-conditional distributions, so reweighting
    the classes moves it necessarily.

    Measured rather than argued: 19 of 28 components at strength 4.0.
    """

    @pytest.fixture(scope="class")
    def reference(self) -> pd.DataFrame:
        frame = pd.read_csv(SAMPLE)
        return frame.sample(n=2000, random_state=7).reset_index(drop=True)

    def test_rate_trips_the_dataset_rollup(self, perturb, base, reference):
        pytest.importorskip("evidently")
        from monitoring.drift import compute

        report = compute(reference, perturb(base, "rate", 4.0, 42))
        assert report["dataset_drifted"] is True
        assert report["pca_drift_share"] > 0.5

    def test_rate_leaves_the_amount_signal_at_noise(self, perturb, base, reference):
        """The pair of assertions is the point.

        `rate` trips the PCA rollup and leaves Amount quiet; `amount` does the
        opposite. If one mode produced both, the two exported signals would not
        be measuring different things and the separate alerts would be
        redundant.
        """
        pytest.importorskip("evidently")
        from monitoring.drift import compute
        from monitoring.drift import DRIFT_THRESHOLD

        rate = compute(reference, perturb(base, "rate", 4.0, 42))
        amount = compute(reference, perturb(base, "amount", 5.0, 42))

        assert rate["amount_drift"] < DRIFT_THRESHOLD
        assert rate["pca_drift_share"] > 0.5

        assert amount["amount_drift"] > DRIFT_THRESHOLD
        assert amount["dataset_drifted"] is False
