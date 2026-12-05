"""Serve drift metrics for Prometheus to scrape.

A Deployment rather than a CronJob, because a CronJob has nowhere to publish
to: Prometheus scrapes, so something has to be listening when it calls. The
alternative is a Pushgateway, which then owns the problem of stale metrics
outliving the job that produced them - and stale drift metrics are worse than
absent ones, because they look fresh on a dashboard.

So: one long-lived process. It recomputes on an interval and serves the last
result. The platform's existing Prometheus picks it up via a PodMonitor, and
Thanos keeps the history - none of which this process needs to know about.

Staleness is made explicit rather than hidden. Every scrape exposes
fraud_drift_report_age_seconds, so an alert can fire on "the drift job stopped
working" separately from "the data drifted". A dashboard that cannot tell those
apart will eventually show a comforting zero that means nothing is running.
"""

from __future__ import annotations

import argparse
import logging
import os
import signal
import sys
import threading
import time
from pathlib import Path

import pandas as pd
from prometheus_client import REGISTRY, Counter, start_http_server
from prometheus_client.core import GaugeMetricFamily

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common.schema import AMOUNT_FEATURE  # noqa: E402
from monitoring.drift import (  # noqa: E402
    DRIFT_THRESHOLD,
    InsufficientData,
    compute,
    load,
    load_payload_logs,
)

LOG = logging.getLogger("drift-exporter")

RUNS = Counter(
    "fraud_drift_runs_total",
    "Drift computations attempted, by outcome",
    ["outcome"],
)


class DriftCollector:
    """Publish drift metrics only once there is a report to publish.

    A custom collector rather than module-level Gauges, because a Gauge exists
    from import time with the value 0. Before the first computation finishes
    that endpoint says `fraud_amount_drift_score 0` and
    `fraud_drift_report_age_seconds 0` - "no drift, perfectly fresh" - which is
    the most dangerous thing it could say. Evidently's first run takes long
    enough for a scrape to land inside that window.

    Absent is the honest answer. Prometheus records no series, dashboards show
    "No data", and `absent(fraud_amount_drift_score)` is alertable.

    The one metric always published is the last-success timestamp, as a
    timestamp rather than an age. Zero means "never succeeded", and staleness
    is `time() - fraud_drift_last_success_timestamp_seconds` - evaluated at
    query time, so it keeps increasing while the process is wedged. An age
    gauge computed in-process only moves while the process is healthy enough
    to move it, which is backwards.
    """

    def collect(self):
        last = _last_success or 0.0
        yield GaugeMetricFamily(
            "fraud_drift_last_success_timestamp_seconds",
            "Unix time of the last successful drift computation. 0 = never.",
            value=last,
        )
        yield GaugeMetricFamily(
            "fraud_drift_threshold",
            "Drift score above which a single feature counts as drifted",
            value=DRIFT_THRESHOLD,
        )

        report = _report
        if report is None:
            # No report yet, or the only runs so far had too little data.
            return

        amount = report.get("amount_drift")
        if amount is not None:
            yield GaugeMetricFamily(
                "fraud_amount_drift_score",
                f"Normed Wasserstein distance for {AMOUNT_FEATURE} against training data",
                value=amount,
            )
        yield GaugeMetricFamily(
            "fraud_pca_drift_share",
            "Share of the 28 PCA components whose distribution drifted",
            value=report["pca_drift_share"],
        )
        if report.get("pca_drift_max") is not None:
            yield GaugeMetricFamily(
                "fraud_pca_drift_max",
                "Largest drift score across the 28 PCA components",
                value=report["pca_drift_max"],
            )
        yield GaugeMetricFamily(
            "fraud_dataset_drifted",
            "1 when the share of drifted features crossed the dataset threshold",
            value=1 if report["dataset_drifted"] else 0,
        )
        yield GaugeMetricFamily(
            "fraud_drifted_columns",
            "Number of features whose distribution drifted",
            value=report.get("drifted_count") or 0,
        )
        yield GaugeMetricFamily(
            "fraud_drift_current_rows",
            "Rows of production data in the most recent comparison",
            value=report["current_rows"],
        )


_last_success: float | None = None
_report: dict | None = None
_stop = threading.Event()

# The reference data is immutable for a given model version, so it is loaded
# once and kept. Re-reading it every cycle would re-download the training set
# from S3 on a timer for a frame that cannot have changed.
#
# Promoting a new model changes the reference, which means restarting this
# Deployment - which happens anyway, because the manifest's REFERENCE_DATA
# points at a version-specific path.
_reference: pd.DataFrame | None = None


def refresh(args) -> None:
    """Recompute and store. Never raises - a failure must not kill the server.

    An exporter that exits on a transient S3 error takes the metrics endpoint
    with it, so Prometheus records a scrape failure instead of the drift state,
    and the alert that fires names the wrong problem.
    """
    global _last_success, _report, _reference
    try:
        if _reference is None:
            _reference = load(args.reference)
            LOG.info(
                "loaded %d reference rows from %s", len(_reference), args.reference
            )

        # Two sources, chosen by which flag was given. The production one
        # decodes KServe's payload logs; --current takes a plain feature table
        # for backfills and tests.
        current = (
            load_payload_logs(args.payload_logs, args.window_hours)
            if args.payload_logs
            else load(args.current)
        )
        report = compute(_reference, current)
    except InsufficientData as exc:
        # The previous report is left in place rather than cleared. It is still
        # the last thing that was true, and its timestamp says how old it is.
        LOG.warning("skipping: %s", exc)
        RUNS.labels(outcome="insufficient_data").inc()
        return
    except Exception:
        LOG.exception("drift computation failed")
        RUNS.labels(outcome="error").inc()
        return

    _report = report
    _last_success = time.time()
    RUNS.labels(outcome="ok").inc()
    LOG.info(
        "%s=%.4f  pca %d/28  dataset_drifted=%s",
        AMOUNT_FEATURE,
        report["amount_drift"] if report["amount_drift"] is not None else float("nan"),
        report["pca_drifted_count"],
        report["dataset_drifted"],
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--reference",
        default=os.getenv("REFERENCE_DATA"),
        help="Preprocessed training data, local or s3://.",
    )
    parser.add_argument(
        "--current",
        default=os.getenv("CURRENT_DATA"),
        help="A feature table of recent inputs, local or s3://. For testing.",
    )
    parser.add_argument(
        "--payload-logs",
        default=os.getenv("PAYLOAD_LOGS"),
        help=(
            "s3://bucket/prefix of KServe inference payload logs. The "
            "production source of current data."
        ),
    )
    parser.add_argument(
        "--window-hours",
        type=int,
        default=int(os.getenv("WINDOW_HOURS", "6")),
        help="With --payload-logs: how far back each cycle reads.",
    )
    parser.add_argument("--port", type=int, default=int(os.getenv("PORT", "9090")))
    parser.add_argument(
        "--interval",
        type=int,
        default=int(os.getenv("INTERVAL_SECONDS", "900")),
        help="Seconds between recomputations.",
    )
    parser.add_argument(
        "--once", action="store_true", help="Compute once, print, and exit."
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)-7s %(message)s"
    )

    if not args.reference:
        parser.error("--reference is required (or set REFERENCE_DATA)")
    if bool(args.current) == bool(args.payload_logs):
        parser.error(
            "exactly one of --current / CURRENT_DATA or "
            "--payload-logs / PAYLOAD_LOGS is required"
        )

    REGISTRY.register(DriftCollector())

    if args.once:
        refresh(args)
        return 0

    # Serving starts before the first computation finishes. The endpoint is up
    # immediately with a zero age, so the readiness probe passes and Prometheus
    # does not record scrape failures during the first - slow - evidently run.
    start_http_server(args.port)
    LOG.info("serving /metrics on :%d, interval %ds", args.port, args.interval)

    def shutdown(signum, _frame):
        LOG.info("signal %d - shutting down", signum)
        _stop.set()

    # SIGTERM is what Kubernetes sends. Without a handler the process dies on
    # the default disposition and the pod logs nothing about why.
    signal.signal(signal.SIGTERM, shutdown)
    signal.signal(signal.SIGINT, shutdown)

    while not _stop.is_set():
        refresh(args)
        _stop.wait(args.interval)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
