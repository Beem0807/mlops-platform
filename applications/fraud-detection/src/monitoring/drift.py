"""Compare production traffic against the data the model was trained on.

Evidently needs two datasets, not two summaries. Wasserstein distance is
computed from samples, so the reference has to be the actual preprocessed
training data - which is why this reads it from the artifacts bucket where the
pipeline's preprocess step wrote it, rather than from the JSON profile that
step also emits. The profile is for dashboards and for a human to read; it
cannot drive a distribution test.

What is deliberately NOT done here is comparing predictions against labels.
Fraud labels arrive days or weeks later through chargebacks, so a job that
waited for them would report accuracy about a model that had already been
replaced twice. Drift on the inputs is the signal available now, and the
honest framing is "the data moved, go look", not "the model got worse".

Interpretability shapes the output. Twenty-eight of the twenty-nine features
are anonymous principal components, so "V14 drifted" is not actionable. The
report therefore separates:

    amount_drift      - one number a human can reason about
    pca_drift_share   - the 28 components as an aggregate
    drifted_columns   - the full detail, for whoever wants it
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common.schema import AMOUNT_FEATURE, FEATURES, PCA_FEATURES  # noqa: E402
from monitoring.payloads import load_logs, recent_log_uris  # noqa: E402

LOG = logging.getLogger("monitoring.drift")

# Evidently's own default for the normed Wasserstein test. Named here so the
# number in the Grafana alert and the number in the report cannot drift apart.
DRIFT_THRESHOLD = 0.1

# Share of the 29 features that must drift before the dataset as a whole is
# called drifted. A single component moving is noise at this dimensionality.
DATASET_DRIFT_SHARE = 0.5

# Below this, Wasserstein on 29 columns is dominated by sampling noise and
# would alert on nothing.
MIN_CURRENT_ROWS = 200


class InsufficientData(Exception):
    """Not enough rows to say anything. Distinct from "no drift"."""


def load(path: str) -> pd.DataFrame:
    """Read a feature table - a CSV or Parquet of FEATURES columns.

    Used for the reference data, and for a --current passed by hand when
    backfilling or testing. NOT the shape KServe writes; see
    load_payload_logs for that.

    pandas resolves s3:// through s3fs, which uses the same botocore
    credential chain as everything else - so IRSA covers it and no explicit
    credential handling belongs here.
    """
    reader = pd.read_parquet if path.endswith((".parquet", ".pq")) else pd.read_csv
    return reader(path)


def load_payload_logs(uri: str, window_hours: int) -> pd.DataFrame:
    """Read recent production traffic from KServe's payload logs.

    This is the production path for --current. KServe's inference logger writes
    batched Parquet whose rows are CloudEvent records with the inference body
    base64-encoded in a `bytes` column - not a feature table - so it goes
    through the decoder in monitoring.payloads rather than through load().

    The objects are keyed by request id with no date in the key, so selecting a
    window means listing the prefix and filtering on LastModified. The bucket
    lifecycle expires this prefix at 30 days to keep that listing bounded.
    """
    if not uri.startswith("s3://"):
        raise InsufficientData(
            f"payload log location must be an s3:// URI, got {uri!r}"
        )

    uris = recent_log_uris(uri, window_hours)

    if not uris:
        raise InsufficientData(
            f"no payload-log objects modified in the last {window_hours}h under "
            f"{uri} - either nothing is being served, or the InferenceService "
            "has no spec.predictor.logger configured"
        )

    LOG.info("found %d payload-log object(s) in the last %dh", len(uris), window_hours)
    return load_logs(uris, list(FEATURES))


def compute(reference: pd.DataFrame, current: pd.DataFrame) -> dict:
    """Run the drift report and reduce it to the numbers that get exported."""
    missing = [c for c in FEATURES if c not in current.columns]
    if missing:
        raise InsufficientData(f"current data is missing features: {missing}")

    if len(current) < MIN_CURRENT_ROWS:
        raise InsufficientData(
            f"only {len(current)} rows of current data, need {MIN_CURRENT_ROWS}"
        )

    # Imported here rather than at module scope: evidently pulls in a large
    # dependency tree, and the exporter should be able to start and serve
    # "no report yet" even if that import is the slow part of boot.
    from evidently import DataDefinition, Dataset, Report
    from evidently.presets import DataDriftPreset

    definition = DataDefinition(numerical_columns=list(FEATURES))
    reference_ds = Dataset.from_pandas(reference[FEATURES], data_definition=definition)
    current_ds = Dataset.from_pandas(current[FEATURES], data_definition=definition)

    # Argument order is (current, reference). Reversing it inverts the
    # comparison silently - the run succeeds and the numbers are wrong.
    result = Report([DataDriftPreset(drift_share=DATASET_DRIFT_SHARE)]).run(
        current_ds, reference_ds
    )
    payload = result.dict()

    # Evidently reports per-column drift as
    # ValueDrift(column=X,method=...,threshold=...) with the score as `value`,
    # and the rollup as DriftedColumnsCount with {count, share}. Both are read
    # from `config` rather than parsed out of the display name, which changes
    # between releases.
    per_column: dict[str, float] = {}
    dataset_share = None
    dataset_count = None

    for metric in payload.get("metrics", []):
        config = metric.get("config", {})
        kind = config.get("type", "")
        if kind.endswith("ValueDrift"):
            column = config.get("column")
            if column:
                per_column[column] = float(metric["value"])
        elif kind.endswith("DriftedColumnsCount"):
            value = metric.get("value", {})
            dataset_share = float(value.get("share", 0.0))
            dataset_count = int(value.get("count", 0))

    if not per_column:
        raise RuntimeError(
            "evidently returned no ValueDrift metrics - its output shape "
            "changed and this parser needs updating"
        )

    pca_scores = [per_column[c] for c in PCA_FEATURES if c in per_column]
    pca_drifted = [c for c in PCA_FEATURES if per_column.get(c, 0.0) > DRIFT_THRESHOLD]
    amount_score = per_column.get(AMOUNT_FEATURE)

    return {
        "reference_rows": int(len(reference)),
        "current_rows": int(len(current)),
        "threshold": DRIFT_THRESHOLD,
        # The actionable number.
        "amount_drift": amount_score,
        "amount_drifted": bool(amount_score is not None and amount_score > DRIFT_THRESHOLD),
        # The 28 components, aggregated - naming one of them helps nobody.
        "pca_drift_share": round(len(pca_drifted) / len(PCA_FEATURES), 4),
        "pca_drift_max": round(max(pca_scores), 6) if pca_scores else None,
        "pca_drifted_count": len(pca_drifted),
        # The rollup Evidently itself computed.
        "dataset_drifted": bool(
            dataset_share is not None and dataset_share >= DATASET_DRIFT_SHARE
        ),
        "drifted_share": dataset_share,
        "drifted_count": dataset_count,
        "drifted_columns": sorted(
            c for c, v in per_column.items() if v > DRIFT_THRESHOLD
        ),
        "scores": {c: round(v, 6) for c, v in sorted(per_column.items())},
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--reference",
        required=True,
        help="Preprocessed training data. Local path or s3:// URI.",
    )
    # Two ways to supply production data, and they are deliberately separate
    # flags rather than one path that gets sniffed. A feature table and a
    # directory of KServe CloudEvent records are different shapes, and
    # guessing between them would mean an operator who points --current at a
    # log prefix gets "0 usable rows" instead of "wrong flag".
    current = parser.add_mutually_exclusive_group(required=True)
    current.add_argument(
        "--current",
        help="A feature table (CSV/Parquet of FEATURES columns), local or s3://. For backfills and testing.",
    )
    current.add_argument(
        "--payload-logs",
        help=(
            "s3://bucket/prefix of KServe inference payload logs. The "
            "production path - decodes the base64 bodies KServe writes."
        ),
    )
    parser.add_argument(
        "--window-hours",
        type=int,
        default=6,
        help="With --payload-logs: how far back to read. Default 6.",
    )
    parser.add_argument("--report-out", required=True)
    parser.add_argument(
        "--fail-on-drift",
        action="store_true",
        help="Exit 1 when the dataset is drifted. For use as a pipeline gate.",
    )
    args = parser.parse_args()

    try:
        reference = load(args.reference)
        current = (
            load_payload_logs(args.payload_logs, args.window_hours)
            if args.payload_logs
            else load(args.current)
        )
        report = compute(reference, current)
    except InsufficientData as exc:
        # Not a failure and not a pass. Writing a report that says so keeps the
        # exporter from publishing a stale "no drift" as though it were fresh.
        report = {"status": "insufficient_data", "reason": str(exc)}
        Path(args.report_out).write_text(json.dumps(report, indent=2))
        print(f"SKIPPED: {exc}")
        return 0

    out = Path(args.report_out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))

    print(f"reference {report['reference_rows']} rows, current {report['current_rows']}")
    print(f"  {AMOUNT_FEATURE:18s} {report['amount_drift']:.4f}"
          f"{'  DRIFTED' if report['amount_drifted'] else ''}")
    print(f"  {'PCA components':18s} {report['pca_drifted_count']}/{len(PCA_FEATURES)} drifted"
          f" (max {report['pca_drift_max']})")
    print(f"  {'dataset':18s} {report['drifted_count']}/{len(FEATURES)} columns, "
          f"share {report['drifted_share']}"
          f"{'  DRIFTED' if report['dataset_drifted'] else ''}")
    print(f"report: {out}")

    if args.fail_on_drift and report["dataset_drifted"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
