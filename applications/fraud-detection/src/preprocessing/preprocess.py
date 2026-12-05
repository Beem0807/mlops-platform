"""Turn a validated raw file into the exact table training consumes.

Deliberately small. Three operations, each with a reason:

  1. Drop exact duplicate rows.
  2. Drop the Time column.
  3. Select FEATURES + TARGET in the schema's order.

What this stage does NOT do is scale. That is not an oversight - the scaler
lives inside the sklearn Pipeline in training/train.py, so the object KServe
serves carries its own preprocessing. Scaling here as well would mean the
served model applies a scaler fitted on already-scaled data, which does not
fail; it just quietly degrades. Having exactly one place that scales is the
whole point.

It also does not split. Training owns the three-way stratified split because
the split depends on the seed that training logs to MLflow.

The second output is the reference statistics file. Evidently needs a baseline
distribution to compare production traffic against, and that baseline has to be
the training data - not a re-sample taken later, which would already contain
whatever drift it is supposed to detect.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common.schema import (  # noqa: E402
    AMOUNT_FEATURE,
    FEATURES,
    TARGET,
    TIME_COLUMN,
)

# Quantiles stored in the reference profile. Enough to describe a distribution's
# shape and tails without storing the data itself - the profile is a few KB and
# can live in Git or an MLflow artifact.
QUANTILES = [0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99]


def reference_profile(frame: pd.DataFrame) -> dict:
    """Summary statistics for drift comparison.

    Per-feature rather than whole-frame: Evidently reports drift per column,
    and `Amount` is the only column a human can act on, so it must be
    distinguishable from the 28 anonymous components.
    """
    features = {}
    for column in FEATURES:
        series = frame[column]
        features[column] = {
            "mean": float(series.mean()),
            "std": float(series.std()),
            "min": float(series.min()),
            "max": float(series.max()),
            "quantiles": {str(q): float(series.quantile(q)) for q in QUANTILES},
        }
    return {
        "rows": int(len(frame)),
        "positives": int((frame[TARGET] == 1).sum()),
        "fraud_rate": float((frame[TARGET] == 1).mean()),
        "features": features,
        # Named explicitly so the monitoring job can lead with it rather than
        # treating all 29 features as equally interpretable.
        "interpretable_feature": AMOUNT_FEATURE,
    }


def preprocess(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    before = len(frame)

    # Duplicates are dropped rather than flagged. The ULB file contains exact
    # duplicate transactions; left in, they land on both sides of the
    # train/test split and inflate test metrics with rows the model has
    # already seen.
    frame = frame.drop_duplicates().reset_index(drop=True)
    exact_duplicates = before - len(frame)

    # Time is dropped, not kept-and-ignored. If it stayed in the training file,
    # the next person to write `x = frame.drop(columns=[TARGET])` would train on
    # it and learn the capture window. See the comment on TIME_COLUMN in
    # common/schema.py.
    dropped_time = TIME_COLUMN in frame.columns

    # Reindex by name, so a source file with reordered columns produces the
    # same output rather than a model whose feature positions are shuffled.
    out = frame[FEATURES + [TARGET]]

    # Deduplicate AGAIN, now that Time is gone.
    #
    # This second pass is the one that matters, and it is easy to miss. Two
    # rows that differ only in Time are not duplicates of each other in the
    # raw file, so the first pass keeps both - and then Time is dropped and
    # they become identical. The committed sample has zero duplicates with
    # Time and five without it.
    #
    # Those five are the same train/test leakage the first pass exists to
    # prevent: an identical feature row on both sides of the split means the
    # model is scored on a row it has memorised. Deduplicating before the
    # column selection only looks like it has handled that.
    #
    # Rows whose FEATURES match but whose label does not are a different
    # problem - the same transaction labelled both ways - and are counted
    # rather than silently resolved, because picking one is a judgement no
    # preprocessing step should make quietly.
    conflicting = int(
        (out.groupby(FEATURES, sort=False, dropna=False)[TARGET].nunique() > 1).sum()
    )

    before_feature_dedupe = len(out)
    out = out.drop_duplicates().reset_index(drop=True)
    feature_duplicates = before_feature_dedupe - len(out)

    stats = {
        "rows_in": before,
        "rows_out": int(len(out)),
        "duplicates_dropped": int(exact_duplicates + feature_duplicates),
        "exact_duplicates_dropped": int(exact_duplicates),
        "feature_duplicates_dropped": int(feature_duplicates),
        "conflicting_label_groups": conflicting,
        "time_column_dropped": dropped_time,
        "columns_out": list(out.columns),
    }
    return out, stats


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True)
    parser.add_argument("--data-out", required=True)
    parser.add_argument(
        "--reference-profile-out",
        required=True,
        help="Baseline distribution for drift detection.",
    )
    parser.add_argument("--stats-out", required=True)
    args = parser.parse_args()

    frame = pd.read_csv(args.data)
    out, stats = preprocess(frame)

    data_path = Path(args.data_out)
    data_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(data_path, index=False)

    profile_path = Path(args.reference_profile_out)
    profile_path.parent.mkdir(parents=True, exist_ok=True)
    profile_path.write_text(json.dumps(reference_profile(out), indent=2))

    stats_path = Path(args.stats_out)
    stats_path.parent.mkdir(parents=True, exist_ok=True)
    stats_path.write_text(json.dumps(stats, indent=2))

    print(
        f"{stats['rows_in']} -> {stats['rows_out']} rows "
        f"({stats['exact_duplicates_dropped']} exact duplicates, "
        f"{stats['feature_duplicates_dropped']} more once Time was dropped), "
        f"{len(out.columns)} columns"
    )
    if stats["conflicting_label_groups"]:
        print(
            f"  WARNING: {stats['conflicting_label_groups']} group(s) of "
            "feature-identical rows carry conflicting labels; both kept"
        )
    print(f"  data      {data_path}")
    print(f"  reference {profile_path}")
    print(f"  stats     {stats_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
