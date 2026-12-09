#!/usr/bin/env python3
"""Produce a perturbed batch from real data, to exercise the platform.

Perturbs REAL rows rather than synthesising transactions. The relationships
between features and the label are whatever the dataset actually contains; only
the distribution is shifted, in a way that is stated rather than invented.

Synthesised data would require inventing those relationships, and a generator
built that way had a Bayes-optimal ceiling of AUC 0.655 - its metrics described
the generator rather than the model.

Two uses:

  --out FILE              write a CSV. Upload it to the datasets bucket under
                          raw/ to exercise EventBridge, SQS, KEDA, the worker,
                          the commit, and the training pipeline.

  --predict-url URL       POST the rows to an InferenceService as v1 predict
                          requests. KServe's logger writes them to
                          observations/, the drift exporter reads that window,
                          and the drift alert fires. This is how a drift demo
                          is driven without waiting for production traffic.

Shifts available, and what each one is meant to look like:

  amount     Transaction amounts scale up. The one interpretable feature, so
             this is the shift a human could actually investigate - it is what
             FraudTransactionAmountDrift alerts on.
  pca        Every component shifts slightly. Meant to look like an upstream
             feature-engineering change, which is what trips the dataset-level
             rollup rather than the Amount alert.
  rate       The class balance changes by oversampling positives.
             Counter-intuitively this DOES show up as input drift - measured
             at strength 4.0, 19 of 28 components drift and the dataset
             rollup trips - because fraud rows occupy different regions of
             feature space than legitimate ones. That separability is exactly
             what makes the model possible, so changing the mix necessarily
             moves the marginal distributions.
             Worth demonstrating for that reason: it is the case where input
             drift fires and the features themselves were never edited.
  none       Resample only. The control - it should report no drift, and if it
             does not, the threshold is too tight.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "applications" / "fraud-detection"
sys.path.insert(0, str(APP / "src"))

from common.schema import AMOUNT_FEATURE, FEATURES, PCA_FEATURES, TARGET  # noqa: E402

DEFAULT_SOURCE = APP / "data" / "samples" / "creditcard-sample.csv"


def perturb(frame: pd.DataFrame, mode: str, strength: float, seed: int) -> pd.DataFrame:
    # No generator needed: the perturbations are deterministic, and the two
    # sampling calls below take `random_state=seed` directly.
    out = frame.copy()

    if mode == "amount":
        # Multiplicative, because Amount is lognormal-ish: adding a constant
        # would shift the mean without changing the shape, and a distribution
        # test is looking at the shape.
        out[AMOUNT_FEATURE] = out[AMOUNT_FEATURE] * strength

    elif mode == "pca":
        # A small shift applied to every component. Individually each stays
        # under the per-feature threshold at low strength; together they cross
        # the dataset share. That is the distinction the two signals exist to
        # make.
        for column in PCA_FEATURES:
            out[column] = out[column] + strength

    elif mode == "rate":
        # Oversample the positives. No feature is edited - and input drift
        # fires anyway, which is the whole reason this mode exists.
        #
        # The intuition says otherwise, so it was measured rather than argued,
        # against evidently 0.7.23 with a 2000-row reference and 1000 sampled
        # rows (DRIFT_THRESHOLD 0.1, DATASET_DRIFT_SHARE 0.5):
        #
        #   mode    strength   PCA drifted   dataset_drifted   amount score
        #   none    1.0          0/28          False             0.0371
        #   rate    4.0         19/28          True              0.0241
        #   rate    5.0         20/28          True              0.0256
        #   amount  5.0          0/28          False             1.2878
        #
        # Fraud rows occupy different regions of feature space than legitimate
        # ones - that separability is what makes the model possible at all - so
        # changing the mix necessarily moves the marginal distributions. It
        # cannot not: the marginal is a weighted average of the two
        # class-conditional distributions, and this reweights it.
        #
        # Note what `rate` leaves alone: the Amount score stays at noise level
        # (0.024 against a 0.1 threshold) while two thirds of the components
        # trip. That is the opposite shape from `amount` above, and the pair is
        # what shows the two signals are measuring different things.
        #
        # So this is NOT a negative control. `none` is the negative control.
        positives = out[out[TARGET] == 1]
        extra = positives.sample(
            n=int(len(positives) * max(strength - 1, 0)),
            replace=True,
            random_state=seed,
        )
        out = pd.concat([out, extra], ignore_index=True)
        out = out.sample(frac=1.0, random_state=seed).reset_index(drop=True)

    elif mode == "none":
        pass

    else:  # pragma: no cover - argparse restricts this
        sys.exit(f"unknown mode {mode!r}")

    return out


def post_predictions(frame: pd.DataFrame, url: str, batch: int, timeout: int) -> int:
    """Send the rows as v1 predict requests so payload logs accumulate."""
    try:
        import requests
    except ImportError:
        sys.exit("--predict-url needs requests: pip install requests")

    # NAMED instances, not positional lists.
    #
    # KServe's get_predict_input branches on the shape: a list of dicts becomes
    # a pandas DataFrame, anything else becomes a bare numpy array. The served
    # model's ColumnTransformer selects columns by name, so a numpy array fails
    # outright with
    #
    #   ValueError: Specifying the columns using strings is only supported
    #               for dataframes
    #
    # which this script previously triggered on every request. Named instances
    # are also what make the column contract real: a reordered or augmented
    # request is reindexed by name instead of being read positionally.
    #
    # float() rather than relying on pandas: a numpy float64 is not JSON
    # serialisable, and the failure would surface as a TypeError from the
    # request rather than anything about the payload.
    rows = [
        {name: float(value) for name, value in record.items()}
        for record in frame[FEATURES].to_dict(orient="records")
    ]
    # NESTED, and the nesting is load-bearing. kserve's get_predict_input
    # builds the DataFrame with
    #
    #     pd.DataFrame(instance, columns=None)
    #
    # for each element of `instances`. Given a flat list of row dicts, each
    # element is a dict of SCALARS, and pandas refuses:
    #
    #     {"error": "If using all scalar values, you must pass an index"}
    #
    # One level of nesting makes each element a LIST of row dicts, which is
    # pandas' records orientation and needs no index. Verified against
    # kserve/utils/utils.py: [{...}] fails, [[{...}]] and [[{...},{...}]] work.
    #
    # Chunking therefore nests too - see the request body below.
    sent = 0
    failed = 0
    for start in range(0, len(rows), batch):
        chunk = rows[start : start + batch]
        try:
            response = requests.post(
                url,
                # [[row, row, ...]] - one element, holding the chunk
                json={"instances": [chunk]},
                headers={"Content-Type": "application/json"},
                timeout=timeout,
            )
        except Exception as exc:
            failed += 1
            print(f"  request failed: {exc}")
            continue
        if response.status_code != 200:
            failed += 1
            print(f"  HTTP {response.status_code}: {response.text[:160]}")
            continue
        sent += len(chunk)

    print(f"sent {sent} instance(s) in batches of {batch}; {failed} request(s) failed")
    if failed and not sent:
        return 1

    # The logger batches by count and interval, so logs appear with a lag.
    print(
        "\nKServe's logger batches before uploading (batchSize 100, "
        "batchInterval 60s), so observations/ fills shortly after this returns."
    )
    print(
        "The exporter recomputes every 15 minutes over a 6 hour window and "
        "needs at least 200 rows to report anything."
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--mode",
        choices=("amount", "pca", "rate", "none"),
        default="amount",
        help="Which shift to apply. Default: amount, the interpretable one.",
    )
    parser.add_argument(
        "--strength",
        type=float,
        default=5.0,
        help="amount: multiplier. pca: additive shift. rate: positive-class multiplier.",
    )
    parser.add_argument("--rows", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--source",
        default=str(DEFAULT_SOURCE),
        help="Real data to perturb. Defaults to the committed sample; pass the full dataset for a realistic class balance.",
    )
    parser.add_argument("--out", help="Write the perturbed rows to this CSV.")
    parser.add_argument("--predict-url", help="POST the rows to an InferenceService instead.")
    parser.add_argument("--batch", type=int, default=50)
    parser.add_argument("--timeout", type=int, default=30)
    args = parser.parse_args()

    if not args.out and not args.predict_url:
        parser.error("one of --out or --predict-url is required")

    source = Path(args.source)
    if not source.exists():
        sys.exit(f"{source} does not exist. Seed the dataset, or use the committed sample.")

    frame = pd.read_csv(source)
    if args.rows > len(frame):
        print(f"source has {len(frame)} rows; using all of them")
        sample = frame.copy()
    else:
        sample = frame.sample(n=args.rows, random_state=args.seed).reset_index(drop=True)

    shifted = perturb(sample, args.mode, args.strength, args.seed)

    print(f"source      {source.name} ({len(frame)} rows)")
    print(f"mode        {args.mode} (strength {args.strength})")
    print(f"rows        {len(shifted)}")
    if AMOUNT_FEATURE in shifted:
        print(
            f"{AMOUNT_FEATURE:11s} mean {sample[AMOUNT_FEATURE].mean():.2f} "
            f"-> {shifted[AMOUNT_FEATURE].mean():.2f}"
        )
    if TARGET in shifted:
        print(
            f"{TARGET:11s} rate {(sample[TARGET] == 1).mean():.4%} "
            f"-> {(shifted[TARGET] == 1).mean():.4%}"
        )

    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        shifted.to_csv(out, index=False)
        print(f"\nwrote {out}")
        print(
            "Upload it under raw/ to exercise the ingestion path:\n"
            f"  aws s3 cp {out} s3://nabeem-fraud-detection-datasets/raw/{out.name}"
        )
        print(
            "\nNote: the worker validates it, and `rate` at a high strength "
            "will be REJECTED for an implausible fraud rate - which is the "
            "validation gate working, not a bug."
        )
        return 0

    return post_predictions(shifted, args.predict_url, args.batch, args.timeout)


if __name__ == "__main__":
    raise SystemExit(main())
