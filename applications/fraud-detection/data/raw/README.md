# Raw dataset

The 144 MB dataset is **not** in Git. `creditcard.csv.dvc` is, and it is the
dataset version.

```yaml
frozen: true
deps:
- path: https://release.nabeem.com/datasets/creditcard/v1/creditcard.csv   # where it comes from
  size: 150828752
outs:
- md5: e90efcb83d69faf99fcab8b0255024de                                   # what it must hash to
  path: creditcard.csv
```

## Why `dvc import-url` and not `dvc add`

`dvc add` records a hash and nothing else. The *location* then comes from
`.dvc/config`, which points at the Crossplane-provisioned S3 bucket — so
`dvc pull` would require the platform to be deployed and AWS credentials to be
present, just to read a CSV. That is a poor first experience for anyone who
clones this repository to look around.

`import-url` records the source URL **in the pointer itself**, so the pointer
states where the data came from and not merely what it hashes to.

`frozen: true` stops DVC re-fetching to check for upstream changes on every
command. The URL is a versioned path (`/v1/`) and is treated as immutable, so
there is nothing to re-check.

## Which command reads from where

This is worth being exact about, because the two commands do not do the same
thing and only one of them touches the URL:

| Command | Reads from | Needs AWS |
|---|---|---|
| `dvc pull` | the S3 remote in `.dvc/config` | yes |
| `dvc update` | the URL in the `deps` block | no |
| `curl <the URL>` | the URL | no |

`dvc pull` does **not** fall back to the source URL. With no remote access it
fails with `failed to pull data from the cloud` — verified, not assumed. So in
the deployed platform, every pipeline run gets the dataset from
`s3://nabeem-fraud-detection-datasets/dvc`, by hash. The URL is the *seed* and the
*version source*, not the hot path.

## Seeding the DVC remote

Once per dataset version, someone with credentials for the DVC remote moves the
data from the URL in the pointer into that remote. After this `dvc pull`
resolves from S3 for everyone and the URL is not contacted again.

```bash
./scripts/seed-dataset.sh
```

The script takes the URL and the expected md5 from the pointer above - it has no
dataset facts of its own - then curls, verifies, and pushes. It refuses to
publish anything whose hash does not match, so a truncated download or a
replaced upstream file stops before it can become a dataset version that
disagrees with the commits referencing it. It is safe to re-run; a correct local
copy skips the 144 MB download.

### Why not just `aws s3 cp`

Because a DVC remote is content-addressed. The object key comes from the file's
hash, not its name:

```
s3://nabeem-fraud-detection-datasets/dvc/files/md5/e9/0efcb83d69faf99fcab8b0255024de
                                            ^^^^^^^^ the md5, split after 2 chars
```

`aws s3 cp creditcard.csv s3://nabeem-fraud-detection-datasets/dvc/` puts the bytes
somewhere DVC will never look, and `dvc pull` still fails. The upload has to go
through DVC so the key is derived correctly.

### Why the script runs `dvc commit` before `dvc push`

`dvc push` uploads from the DVC **cache**, not from the working tree. Curling
the CSV into place and running `dvc push` prints `Everything is up to date` and
uploads **nothing** - a silent no-op, not an error. `dvc commit` is what loads
the file on disk into the cache and makes it pushable.

### Reading the data with no AWS account

`dvc update data/raw/creditcard.csv.dvc` fetches straight from the URL, or
`curl` the URL directly. Either works with no credentials and no cluster.

## Why the path is versioned

`datasets/creditcard/v1/creditcard.csv`, not `datasets/creditcard.csv`.
Overwriting in place would silently invalidate the md5 in every `.dvc` file
already committed — the same immutability argument applied to ECR tags and
image digests, applied to data. A new dataset is `/v2/`.

## What changes when the dataset changes

This file. That is the entire trigger:

```
new data published  ->  dvc update  ->  md5 in this file changes
                    ->  commit      ->  CI sees data/raw/*.dvc changed
                    ->  triggers a new Kubeflow Pipelines run
```

A reviewer sees a 130-byte diff with an old hash and a new one. That is the
reviewability the GitOps trigger depends on, and it is the reason the data
itself is not committed: a 65 MB binary diff tells you nothing, and Git history
can never shed it.

## The sample

`../samples/creditcard-sample.csv` (2.5 MB, 4,991 rows, 191 frauds) **is**
committed, so the repository is useful immediately without DVC, AWS, or a
cluster.

Its rows are real — drawn from the full dataset during development, when the
Hugging Face copy was on disk. Nothing here is synthesised.

It is deliberately **fraud-enriched to 3.83%**. A uniform 5,000-row sample of a
0.1727% dataset contains about nine frauds - too few to train on or even
eyeball. Do not quote metrics from the sample as though they were real: the
class balance is wrong on purpose, and precision in particular will look far
better than it should.

Both classes are sampled **without replacement**. That matters: a duplicated
positive lands in both the train and the test split, so the model would be
scored on rows it has already memorised.

If you want the real class balance, fetch the complete dataset - it is a plain
`curl` from the URL in the pointer above and needs no credentials. The sample is
a convenience and a test fixture, not a substitute.

## Provenance

**The dataset.** ULB (Université Libre de Bruxelles) credit card fraud
dataset — 284,807 real card transactions over 48 hours in September 2013, 492
of them fraud (**0.1727%**). Features `V1`–`V28` are principal components; the
original fields were dropped for confidentiality before release and cannot be
recovered. Only `Time` and `Amount` retain real-world units.

**Where this copy came from.** Downloaded from **Hugging Face**,
[`David-Egea/Creditcard-fraud-detection`](https://huggingface.co/datasets/David-Egea/Creditcard-fraud-detection)
(`creditcard.csv`, 150,828,752 bytes — byte-identical to the file the pointer's
md5 was computed from), then re-hosted at
`https://release.nabeem.com/datasets/creditcard/v1/creditcard.csv`, which is
the URL recorded in the pointer.

The re-host is deliberate, not laziness about attribution:

- **The md5 belongs to one specific file.** This dataset is mirrored in several
  places, and copies differ in ways that change the hash without changing the
  data — line endings, float formatting, column order, a trailing newline. The
  pointer commits to `e90efcb83d69faf99fcab8b0255024de`, so it commits to
  *that* file. Pointing at an upstream mirror that might be re-uploaded would
  break every commit referencing the hash.
- **A demo should not depend on a third party's availability.** Rate limits,
  an auth requirement, or a renamed repo would break the ingestion path for
  reasons unrelated to this platform.
- **The path is versioned** (`/v1/`), so a new dataset becomes `/v2/` rather
  than silently replacing bytes other commits depend on.

If the Hugging Face copy is ever re-fetched, expect a different md5 and treat
it as a new version: `dvc update` records the new hash, and the changed pointer
is the commit that triggers retraining.

**Verified on download.** Run through the repository's own gate:

```
$ python src/preprocessing/validate.py --data data/raw/creditcard.csv \
    --report-out /tmp/r.json --reference-dataset
WARN  1081 exact duplicate rows - preprocessing will drop them
Validation passed: 284807 rows, 492 positives (0.1727%)
```

| | |
|---|---|
| rows | 284,807 ✓ `EXPECTED_ROWS` |
| positives | 492 ✓ `EXPECTED_FRAUD` |
| fraud rate | 0.172749% |
| exact duplicate rows | **1,081** |
| `Amount` | min 0.00, max 25,691.16, mean 88.35 |

The 1,081 duplicates are a property of the published dataset, which is why
`validate.py` treats duplicates as a *warning* rather than an error —
rejecting them would reject the real file. `preprocess.py` drops them, then
drops more once `Time` is removed.

**Validation bounds.** `PCA_BOUNDS` is ±250. The components are standardised
PCA outputs that sit near zero, but the real data has genuine excursions well
past ±100 — `V5` reaches -113.74 and `V7` reaches +120.59 — so the bounds are
set to roughly double the widest observed value. Wide enough that no real row
is rejected, narrow enough to still catch a corrupt or mis-parsed file.
