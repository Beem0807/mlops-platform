"""Reject bad data before it reaches training.

This is the pipeline's first stage and the only one whose job is to fail. A
schema violation caught here costs one container start; the same violation
caught later is a model trained on garbage, promoted on metrics computed from
garbage, and served until someone notices.

Every threshold comes from common.schema. Nothing is defined locally, so the
contract has exactly one home.

Two classes of finding, deliberately separated:

  errors   - the data cannot be trained on. Exit 1, pipeline stops.
  warnings - worth knowing, not worth stopping for. Duplicate rows are the
             canonical example: the ULB dataset genuinely contains exact
             duplicates, so rejecting them would reject the real dataset.

The report is written whether validation passes or fails. A stage that fails
without emitting its findings forces whoever is debugging to re-run it.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common.schema import (  # noqa: E402
    ALL_COLUMNS,
    AMOUNT_BOUNDS,
    AMOUNT_FEATURE,
    EXPECTED_FRAUD,
    EXPECTED_ROWS,
    MAX_FRAUD_RATE,
    MIN_FRAUD_RATE,
    PCA_BOUNDS,
    PCA_FEATURES,
    TARGET,
)

# Below this, a stratified three-way split cannot produce a test set with
# enough positives for recall to mean anything.
MIN_ROWS = 1_000
MIN_POSITIVES = 20


def validate(frame: pd.DataFrame, reference: bool) -> tuple[list[str], list[str], dict]:
    """Return (errors, warnings, facts) without raising.

    Collecting findings rather than raising on the first one means a single run
    reports everything wrong with a file. Failing fast here would turn one bad
    upload into five debugging cycles.
    """
    errors: list[str] = []
    warnings: list[str] = []

    missing = [c for c in ALL_COLUMNS if c not in frame.columns]
    if missing:
        # Everything downstream indexes by name, so stop here rather than
        # produce a cascade of KeyErrors from the checks below.
        return [f"missing required columns: {missing}"], warnings, {"rows": len(frame)}

    extra = [c for c in frame.columns if c not in ALL_COLUMNS]
    if extra:
        # Not an error: an ingestion batch may legitimately carry an id or a
        # received-at timestamp. Preprocessing selects by name and drops these.
        warnings.append(f"unexpected columns, will be dropped: {extra}")

    if list(frame.columns[: len(ALL_COLUMNS)]) != ALL_COLUMNS and not extra:
        warnings.append("column order differs from the published order")

    non_numeric = [c for c in ALL_COLUMNS if not pd.api.types.is_numeric_dtype(frame[c])]
    if non_numeric:
        # Almost always a header row read as data, or a thousands separator.
        errors.append(f"non-numeric columns: {non_numeric}")

    null_counts = {c: int(frame[c].isna().sum()) for c in ALL_COLUMNS}
    nulls = {c: n for c, n in null_counts.items() if n}
    if nulls:
        errors.append(f"null values present: {nulls}")

    if len(frame) < MIN_ROWS:
        errors.append(f"only {len(frame)} rows, need at least {MIN_ROWS}")

    # Bounds. Only meaningful on numeric columns, so skip if dtypes already
    # failed - comparing strings to floats raises rather than reporting.
    if not non_numeric:
        lo, hi = PCA_BOUNDS
        out_of_range = {
            c: [float(frame[c].min()), float(frame[c].max())]
            for c in PCA_FEATURES
            if frame[c].min() < lo or frame[c].max() > hi
        }
        if out_of_range:
            errors.append(f"PCA components outside {PCA_BOUNDS}: {out_of_range}")

        a_lo, a_hi = AMOUNT_BOUNDS
        amount_min = float(frame[AMOUNT_FEATURE].min())
        amount_max = float(frame[AMOUNT_FEATURE].max())
        if amount_min < a_lo or amount_max > a_hi:
            errors.append(
                f"{AMOUNT_FEATURE} outside {AMOUNT_BOUNDS}: "
                f"[{amount_min}, {amount_max}]"
            )

    labels = set(frame[TARGET].dropna().unique().tolist())
    if not labels <= {0, 1}:
        errors.append(f"{TARGET} must be 0 or 1, found {sorted(labels)}")

    positives = int((frame[TARGET] == 1).sum())
    fraud_rate = positives / len(frame) if len(frame) else 0.0

    if positives < MIN_POSITIVES:
        errors.append(
            f"only {positives} positives, need at least {MIN_POSITIVES} for a "
            "stratified split to yield usable recall"
        )
    elif not MIN_FRAUD_RATE <= fraud_rate <= MAX_FRAUD_RATE:
        # A rate far from 0.172% means mislabelled data far more often than it
        # means a genuine fraud wave.
        errors.append(
            f"fraud rate {fraud_rate:.6f} outside "
            f"[{MIN_FRAUD_RATE}, {MAX_FRAUD_RATE}]"
        )

    duplicates = int(frame.duplicated().sum())
    if duplicates:
        warnings.append(
            f"{duplicates} exact duplicate rows - preprocessing will drop them"
        )

    if reference:
        # Only when the input claims to be the full published dataset. An
        # ingestion batch is a slice and must not be held to these.
        if len(frame) != EXPECTED_ROWS:
            errors.append(
                f"reference dataset should have {EXPECTED_ROWS} rows, has {len(frame)}"
            )
        if positives != EXPECTED_FRAUD:
            errors.append(
                f"reference dataset should have {EXPECTED_FRAUD} frauds, has {positives}"
            )

    facts = {
        "rows": int(len(frame)),
        "columns": int(frame.shape[1]),
        "positives": positives,
        "fraud_rate": round(fraud_rate, 8),
        "duplicate_rows": duplicates,
        "null_counts": null_counts,
        f"{AMOUNT_FEATURE}_min": float(frame[AMOUNT_FEATURE].min()) if not non_numeric else None,
        f"{AMOUNT_FEATURE}_max": float(frame[AMOUNT_FEATURE].max()) if not non_numeric else None,
        f"{AMOUNT_FEATURE}_mean": float(frame[AMOUNT_FEATURE].mean()) if not non_numeric else None,
    }
    return errors, warnings, facts


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True)
    parser.add_argument("--report-out", required=True)
    parser.add_argument(
        "--reference-dataset",
        action="store_true",
        help=(
            "Assert the published ULB row and fraud counts exactly. Use for the "
            "full dataset; never for an ingestion batch, which is a slice."
        ),
    )
    args = parser.parse_args()

    frame = pd.read_csv(args.data)
    errors, warnings, facts = validate(frame, reference=args.reference_dataset)

    report = {
        "source": args.data,
        "reference_dataset": args.reference_dataset,
        "passed": not errors,
        "errors": errors,
        "warnings": warnings,
        "facts": facts,
    }

    out = Path(args.report_out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))

    for warning in warnings:
        print(f"WARN  {warning}")
    for error in errors:
        print(f"ERROR {error}")

    if errors:
        print(f"\nValidation FAILED with {len(errors)} error(s). Report: {out}")
        return 1

    print(
        f"\nValidation passed: {facts['rows']} rows, {facts['positives']} positives "
        f"({facts['fraud_rate']:.4%}). Report: {out}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
