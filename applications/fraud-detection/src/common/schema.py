"""Dataset contract shared by every stage of the pipeline.

One definition, imported by the validator, the preprocessor, the trainer, the
inference logger and the monitoring job. A column renamed here fails validation
immediately rather than surfacing three stages later as a KeyError inside a
training container.

The dataset
-----------
ULB credit card fraud (Pozzetto et al., Université Libre de Bruxelles) -
284,807 real card transactions over two days in September 2013, of which 492
are fraud. A 0.172% positive rate, which is what makes every metric decision
downstream non-negotiable.

Features V1..V28 are principal components. The original fields were dropped for
confidentiality before release, so there is no way to recover what they meant.
Only `Time` and `Amount` survive in their original units.

That has one consequence worth stating up front, because it shapes the
monitoring work: a drift report saying "V14 drifted" cannot be acted on. `Amount`
drift can. The monitoring dashboard therefore leads with Amount and treats the
V-components as an aggregate signal rather than naming them individually.
"""

from __future__ import annotations

# The 28 principal components, in their published order.
#
# Order is part of the contract, not incidental: scikit-learn models are
# positional, so a model trained on these and served a DataFrame with them
# reordered produces confident nonsense rather than an error. The inference path
# reindexes to FEATURES before predicting.
PCA_FEATURES: list[str] = [f"V{i}" for i in range(1, 29)]

# Transaction amount, in euros. The only feature with real-world meaning, and
# therefore the one worth putting on a dashboard.
AMOUNT_FEATURE = "Amount"

# Seconds elapsed since the first transaction in the dataset.
#
# Deliberately NOT a model feature. It is an index into this particular
# two-day capture, so training on it would learn "fraud happens at second
# 140,000" - which is true of the file and meaningless in production. It is
# kept in the raw data because it is what the ingestion stage splits batches
# on, giving a realistic "new data arrives over time" flow.
TIME_COLUMN = "Time"

FEATURES: list[str] = PCA_FEATURES + [AMOUNT_FEATURE]

# All numeric - there are no categorical columns, so nothing needs encoding.
#
# Scaling is NOT done by the preprocessing stage. It is a step inside the
# sklearn Pipeline in training/train.py, so the pickled object KServe serves
# carries its own scaler and cannot be served unscaled input by mistake.
# preprocessing/preprocess.py deliberately leaves the values untouched.
NUMERIC_FEATURES: list[str] = FEATURES
CATEGORICAL_FEATURES: list[str] = []

TARGET = "Class"

# Synthesised during ingestion: the source file has no identifier column.
# Carried through to prediction observations so a prediction can be joined back
# to its input. Never a model feature, and never a Prometheus label - it is
# unbounded cardinality.
ID_COLUMN = "transaction_id"

ALL_COLUMNS: list[str] = [TIME_COLUMN] + PCA_FEATURES + [AMOUNT_FEATURE, TARGET]

# Validation bounds. Deliberately generous - these catch a corrupt or
# mis-parsed file, not an unusual transaction.
#
# The V components are standardised PCA outputs, so they sit near zero with
# occasional large excursions.
#
# These bounds were originally +/-100, with a comment claiming that was "far
# outside anything in the real data". That was wrong, and the real file proves
# it: measured over all 284,807 rows,
#
#     V5  reaches -113.7433
#     V7  reaches +120.5895
#
# so +/-100 REJECTED THE REAL ULB DATASET. The failure was invisible until the
# full file was downloaded and run through validate.py, because the committed
# sample happens to contain no row that extreme.
#
# Set to +/-250, which is roughly double the widest observed excursion. Wide
# enough that no genuine row trips it, narrow enough to still catch what these
# bounds are for: a corrupt or mis-parsed file, where values land orders of
# magnitude out or a column shifts.
#
# Amount is bounded below by zero because a negative charge is a refund, not a
# purchase.
PCA_BOUNDS: tuple[float, float] = (-250.0, 250.0)
AMOUNT_BOUNDS: tuple[float, float] = (0.0, 50_000.0)

# A batch whose positive rate falls outside this range is rejected. The real
# rate is 0.172%; a batch at 40% means mislabelled data, and training on it
# would produce a model that flags everything.
MIN_FRAUD_RATE = 0.0001
MAX_FRAUD_RATE = 0.10

# Published reference values, used by the validation stage as a sanity check
# and quoted in the docs so the numbers are not folklore.
EXPECTED_ROWS = 284_807
EXPECTED_FRAUD = 492
EXPECTED_FRAUD_RATE = EXPECTED_FRAUD / EXPECTED_ROWS  # 0.001727...
