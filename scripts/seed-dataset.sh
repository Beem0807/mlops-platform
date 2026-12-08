#!/usr/bin/env bash
#
# Seed the DVC remote with a dataset version published on the release domain.
#
# Run this ONCE per dataset version, by someone who has credentials for the
# bucket. After it succeeds, every pipeline run and every developer gets the
# data with a plain `dvc pull` and the release domain is never contacted again.
#
#   curl the CSV  ->  verify its md5  ->  load the DVC cache  ->  push to S3
#
# Both the URL and the expected md5 come from the committed .dvc pointer, so
# this script has no dataset facts baked into it. Change the pointer and this
# script follows.
#
# WHY NOT `aws s3 cp`: a DVC remote is content-addressed. The object key is
# derived from the file's hash (files/md5/<2 chars>/<remainder>), not from its
# name. Copying the CSV to s3://.../creditcard.csv puts the bytes in the bucket
# where DVC will never look for them, and `dvc pull` still fails. The upload has
# to go through DVC so the key is right.

set -euo pipefail

# The AWS CLI pipes output through a pager when stdout is a terminal, so any
# `aws` call whose output is neither captured nor redirected opens `less` and
# blocks until someone quits it. In a script that reads as a hang: the run
# stops partway through, and Ctrl+C both quits the pager AND lets the script
# continue - which makes it look intermittent rather than deterministic.
#
# Empty disables it. Set here rather than on individual calls so a future
# `aws` line cannot reintroduce the hang by forgetting --no-cli-pager.
export AWS_PAGER=""


ROOT_DIR="$(git -C "$(dirname "${BASH_SOURCE[0]}")" rev-parse --show-toplevel)"
APP_DIR="${ROOT_DIR}/applications/fraud-detection"
POINTER="${APP_DIR}/data/raw/creditcard.csv.dvc"

REQUIRED_COMMANDS=(
  dvc
  curl
  python3
  aws
)

for cmd in "${REQUIRED_COMMANDS[@]}"; do
  if ! command -v "$cmd" >/dev/null 2>&1; then
    echo "ERROR: required command not found: ${cmd}" >&2
    exit 1
  fi
done

# Resolve the md5 tool once. Linux ships md5sum, macOS ships md5, and they
# differ in both flags and output. Deciding here keeps the comparison below a
# plain string equality.
#
# Do NOT inline this as `md5sum f | cut -d' ' -f1 || md5 -q f`: the exit status
# of a pipeline is the exit status of its LAST command, so when md5sum is
# absent cut still succeeds with empty input, the || never fires, and the hash
# compares as empty against every file.
if command -v md5sum >/dev/null 2>&1; then
  md5_of() { md5sum "$1" | cut -d' ' -f1; }
elif command -v md5 >/dev/null 2>&1; then
  md5_of() { md5 -q "$1"; }
else
  echo "ERROR: need either md5sum or md5 to verify the download" >&2
  exit 1
fi

if [[ ! -f "$POINTER" ]]; then
  echo "ERROR: pointer not found: ${POINTER}" >&2
  exit 1
fi

# Read the URL, expected hash and expected size straight out of the pointer.
read -r SOURCE_URL EXPECTED_MD5 EXPECTED_SIZE OUT_PATH <<EOF
$(python3 - "$POINTER" <<'PY'
import sys, yaml

with open(sys.argv[1]) as handle:
    pointer = yaml.safe_load(handle)

deps = pointer.get("deps") or []
if not deps or "path" not in deps[0]:
    sys.exit(
        "pointer has no deps[0].path - it was created with 'dvc add' rather "
        "than 'dvc import-url', so it does not record where the data came from"
    )

out = pointer["outs"][0]
print(deps[0]["path"], out["md5"], out["size"], out["path"])
PY
)
EOF

TARGET="${APP_DIR}/data/raw/${OUT_PATH}"

echo "Seeding DVC remote from the release domain"
echo "  source   : ${SOURCE_URL}"
echo "  expected : ${EXPECTED_MD5} (${EXPECTED_SIZE} bytes)"
echo "  remote   : $(cd "$ROOT_DIR" && dvc remote list | awk '$1=="s3remote"{print $2}')"
echo

# Step 1 - fetch. Skip the download if a correct copy is already on disk, so
# re-running after a failed push does not re-pull 144 MB.
if [[ -f "$TARGET" ]] && [[ "$(md5_of "$TARGET")" == "$EXPECTED_MD5" ]]; then
  echo "Local copy already matches the pointer. Skipping download."
else
  echo "Downloading..."
  curl --fail --location --progress-bar "$SOURCE_URL" -o "${TARGET}.part"
  mv "${TARGET}.part" "$TARGET"
fi

# Step 2 - verify before anything is published. A truncated download or a
# replaced upstream file must stop here, not become a dataset version that
# disagrees with every commit that references this hash.
ACTUAL_MD5="$(md5_of "$TARGET")"
ACTUAL_SIZE="$(wc -c < "$TARGET" | tr -d ' ')"

if [[ "$ACTUAL_MD5" != "$EXPECTED_MD5" ]]; then
  echo "ERROR: md5 mismatch - refusing to push" >&2
  echo "  expected ${EXPECTED_MD5}" >&2
  echo "  actual   ${ACTUAL_MD5} (${ACTUAL_SIZE} bytes)" >&2
  echo >&2
  echo "Either the download is incomplete, or the file at the source URL was" >&2
  echo "replaced. The URL is a versioned path and is meant to be immutable; if" >&2
  echo "the data genuinely changed, publish it under a new version prefix and" >&2
  echo "run 'dvc update' to record the new hash." >&2
  exit 1
fi
echo "Verified: md5 matches the committed pointer."
echo

# Step 3 - load the cache. This is the step that is easy to miss: 'dvc push'
# uploads from the cache, not from the working tree. With an empty cache it
# reports "Everything is up to date" and uploads nothing at all.
echo "Loading the DVC cache from the downloaded file..."
cd "$ROOT_DIR"
dvc commit --force "$POINTER"

# Step 4 - publish.
echo "Pushing to the remote..."
dvc push "$POINTER"

echo
echo "Done. The dataset is now in the remote and resolvable by hash."
echo "Anyone with read access to the bucket can run:"
echo
echo "  dvc pull"
