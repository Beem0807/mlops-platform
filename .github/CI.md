# CI Workflows

Four workflows. One validates and needs nothing to exist; three deploy something and run on self-hosted runners inside the cluster.

| Workflow | Triggers on a push to `main` touching | Trains? | Runner |
|----------|---------------------------------------|---------|--------|
| `validate.yml` | nothing — called by the four below | no | GitHub-hosted |
| `ci.yml` | anything (and every pull request) | no | GitHub-hosted |
| `build-images.yml` | `src/**`, `requirements/**`, `docker/**` — **after `validate.yml` passes** | no | self-hosted |
| `pipeline.yml` | `pipelines/fraud_detection.py` — **after `validate.yml` passes** | no | self-hosted |
| `train.yml` | `data/raw/*.dvc` — **after `validate.yml` passes** | **yes** | self-hosted |

**A new dataset trains. A code change builds. A DAG change registers. Nothing else happens by itself.** Starting a run deliberately is [docs/running-the-pipeline.md](../docs/running-the-pipeline.md).

The three deploy triggers are **disjoint** — no commit can start two of them. A test asserts this, because the consequence is specific: a commit touching both `src/` and the dataset pointer would start a build and a training run simultaneously, and the training run would fail its image-currency check, the only image available being the pre-change one.

---

## `ci.yml` - Validation

**Triggers:** every pull request, every push to `main`, and `workflow_dispatch`.

The only workflow here that needs nothing to exist yet. The other three depend on ECR repositories or a Kubeflow API reachable from inside the cluster, so on a first push they cannot succeed and [docs/deployment.md](../docs/deployment.md) says to cancel them. This one runs on a GitHub-hosted runner with `permissions: contents: read` — no OIDC, no AWS, no cluster — so it is green from the first commit. It is also the only one that runs on pull requests at all.

### Job: `verify`

| Step | What it checks |
|------|----------------|
| `scripts/verify.py` | 28 checks; the invariants they guard are tabulated below, some grouped |
| `yamllint -c .yamllint.yaml gitops/ kustomize/` | YAML style across every manifest |

Installs `kustomize` so the overlay render check uses it; without it the check falls back to `kubectl kustomize` rather than skipping. Preferring the standalone binary and skipping otherwise is how this check came to skip in CI while the overlay was emitting a Deployment the API server rejected.

### Job: `test`

Installs [`requirements/test.txt`](../applications/fraud-detection/requirements/test.txt) and runs `pytest`. Also installs the DVC CLI into a **separate virtualenv** and symlinks only its binary onto `PATH` — `dvc[s3]` and `boto3` cannot co-resolve, which is why `pipeline.Dockerfile` isolates it the same way. Without that, the worker integration tests skip.

**Symlink the binary, never the venv's `bin` directory.** `$GITHUB_PATH` entries are *prepended*, and a venv's `bin` holds `python`, `python3` and `pip` as well as `dvc` — so adding the directory shadows the interpreter `setup-python` configured, and the next step fails with `/tmp/dvcvenv/bin/python3: No module named pytest`, which reads like a missing dependency rather than a `PATH` problem. A step after it asserts `python3` still resolves to the right interpreter and that `dvc` resolves at all, so the shadowing cannot come back silently.

The job then runs `verify.py --only readme_test_counts`. That one check cannot live in the `verify` job: counting tests means collecting them, collecting imports every test module, and that needs the test requirements the fast job deliberately does not install — so it skips there and is enforced here.

Split into two jobs so a broken invariant reports in seconds rather than after a 400 MB install.

### The gate

`build-images.yml`, `pipeline.yml` and `train.yml` each open with

```yaml
jobs:
  gate:
    uses: ./.github/workflows/validate.yml
  <real job>:
    needs: gate
```

Before that edge existed all four workflows were independent `on: push`
triggers racing each other, so a commit that failed an invariant or a test
still built an image, **pushed it to ECR and committed the digest pin** — and
that pin is what `train.yml` then resolves. The red X appeared beside a green
build rather than instead of it.

`workflow_run` is the obvious mechanism and the wrong one here. It runs in the
default-branch context, so `github.sha` is main's tip rather than the
triggering commit — and this repository's provenance chain (`IMAGE_SOURCE_SHA`
baked into the image, read back by `image-source-sha.py`, with `train.yml`
refusing when the pinned image does not contain the commit being tagged) is
built on that SHA being right. Path filters also do not apply to it, which
would cost `train.yml` the `data/raw/*.dvc` filter that makes "new data
retrains, new code does not" true.

The cost of a `needs:` edge instead is that a push touching `src/**` validates
twice, once as `ci.yml` and once as the gate. That is about a minute on a
hosted runner.

Two properties worth keeping:

- **the gate runs on GitHub-hosted runners.** If it used `platform-runners`, a
  broken ARC deployment would block `build-images.yml` — which is how the fix
  for a broken ARC deployment ships.
- **`validate.yml` carries no `concurrency` block.** `ci.yml` cancels
  superseded runs of itself; were that inherited, a caller's gate and a
  standalone `ci.yml` run would cancel each other, and a cancelled gate fails
  the job that needed it.

One operational consequence to know: `train.yml` is triggered by the ingestion
worker's own commit, so a broken invariant now means **new data does not
train** rather than training against a repository whose invariants are broken.
That is the right direction to fail and a quiet one — the queue drains, the
commit lands, and no run appears.

### Why the checks are a script, not workflow steps

`scripts/verify.py` is the thing worth running *before* pushing, and logic in a file can be run by hand and tested. The workflow only calls it, so what CI runs and what you can run are the same.

```bash
python3 scripts/verify.py          # all of them
python3 scripts/verify.py --list   # what it checks, and why
```

Every check guards a **silent** failure — one that would not announce itself at deploy time and that the test suite cannot see:

| Check | What it prevents |
|-------|------------------|
| CI-committed pins are not gitignored | a `.gitignore` rule swallowing `pipelines/image.txt`, so `git add -A` skips it, the pin is never committed, and `train.yml` fails to resolve an image forever |
| `goTemplate: true` wherever `.values` is used | `{{ .values.modelUri }}` rendering as literal text — the manifest still applies, just the wrong thing |
| every `{{ .values.X }}` defined, none unused | a missing key fails the sync loudly, but an unused one silently misleads a reader about which identity mechanism is in play |
| the pipeline compiles, and refuses without `GIT_SHA` | the cheapest of four provenance gates; if it stops refusing, a run four steps deep becomes the first thing to notice |
| every flag the DAG passes is accepted by its step | the compiler does not check argv against argparse. `--mlflow-tracking-uri` was added to two call sites while only one module implemented it, and it surfaced five steps into a cluster run as `unrecognized arguments` - after fetching, validating and preprocessing 144 MB |
| pipeline modules and Dockerfile `COPY` sources exist | a rename failing at pod start or image build rather than at review |
| markdown links resolve, README test counts match | a repo read before it is run, where a dangling link is the first thing a reader finds |
| no mutable image tags | a tag can be moved to different bytes; a digest cannot |
| downstream `{{ }}` escaped inside ApplicationSets | ArgoCD evaluates `{{ }}` **before** External Secrets, Prometheus or Grafana ever see it. Under `missingkey=error` the Application is never generated at all; without that option it would render empty, which is worse |
| every ApplicationSet declares a destination | an Application with no destination lands wherever ArgoCD defaults, or is rejected by the AppProject - and the rejection names the project, not the file |
| ECR repository names agree | an ECR name may contain a slash, so `mlops/fraud-detection-pipeline` is valid. Crossplane takes the name from `crossplane.io/external-name`; nothing connected that to what the workflow pushes to, and they diverged - the preflight reported three repositories missing while the console showed three present |
| self-hosted workflows install what they use | `ghcr.io/actions/actions-runner` ships the runner and little else. A step that shells out to `aws` works on ubuntu-latest and fails on `platform-runners` with `aws: command not found`, attributed to whichever step called it first |
| workflows parse | a YAML slip in `.github/workflows/` disables the workflow silently; GitHub does not report a file it cannot read |
| README sync waves match the manifests | a wave edited in one place and not the other, so the documented ordering is not the deployed ordering |
| the kubeflow overlay renders correctly | a kustomize patch whose target matches nothing is **silently ignored** - `kustomize build` succeeding proves only that the patched objects still exist, never that the result is still correct. Rendered against the **ArgoCD-equivalent** overlay (the inline `source.kustomize.patches` from the ApplicationSet appended), because the IRSA annotations live there and a bare `kustomize build` shows none of them |
| training scikit-learn matches the serving runtime | the model is pickled by one scikit-learn and unpickled by another, across versions, which does not fail - it warns per estimator and may return different numbers. A silent divergence between the metrics promoted and the predictions served is the one failure this platform cannot afford |
| no literal credentials in the rendered overlay | the KFP base ships `accesskey: minio` / `secretkey: minio123`; a Secret holding a literal, rather than a reference, is the finding |
| referenced ServiceAccounts exist | a `serviceAccountName` nothing creates. For a Deployment the API server says so loudly; for a KEDA ScaledJob it does not - KEDA creates the Job, the Job is admitted, and the pod is never created, so `kubectl get scaledjob` looks right, `kubectl get pods` is empty, the SQS message stays on the queue, and the only evidence is `error looking up service account mlops-system/mlops-pipeline` on a Job nobody is tailing. `mlops-pipeline` was referenced once and created nowhere |
| this count is right | the number in the cell above drifting from the list in `verify.py`. It went 21 -> 22 -> 23 -> 24 -> 25 in one afternoon and was wrong at most of those points, because adding a check and updating a sentence are separate acts of memory. The check counts `CHECKS`, including itself |
| scratch paths are writable | a tool writing outside the pod's volume under `readOnlyRootFilesystem`, and doing it LATE. The ingestion worker already redirected `TMPDIR`, `HOME` and `XDG_CACHE_HOME` to its volume; DVC's SITE cache is none of those - `dvc/dirs.py` falls back to a hardcoded `/var/tmp/dvc` and consults none of them - so the first `dvc add` died with `[Errno 30] Read-only file system` after the message was parsed, the App token minted, the batch downloaded and 1000 rows validated. Everything before that point looked like a working ingestion. Asserts every scratch variable resolves under one of the pod's own `volumeMounts` |
| deletion finalizers match FINALIZER / KEPT | disabling mlops leaving workloads running with nothing managing them, or deleting data with them. The platform's root Application cascades the delete; each ApplicationSet's own finalizer decides whether its resources go. Workloads go; the S3 buckets, PostgreSQL, the other Crossplane resources, the operators and the namespaces stay. A new ApplicationSet in neither list fails until someone decides |
| embedded JSON parses | a Grafana dashboard vanishing silently. The dashboard is JSON inside a YAML block scalar inside a Helm value inside an ApplicationSet, and only the outer three layers are checked by anything - yamllint reads the YAML, ArgoCD renders the Helm, the API server accepts the ConfigMap. A `#` line added inside the scalar looks exactly like the YAML comments above it, is not one, and makes the JSON invalid; Grafana's sidecar then refuses the ConfigMap and the dashboard does not appear. No sync failure, no CrashLoop, nothing wrong in `kubectl get cm`. Found by a human noticing an absence |
| image imports are installed | a module an image imports that its requirements do not provide. The test suite cannot see this: `requirements/test.txt` is one environment for all three images, so a module missing from a single image stays importable throughout the suite. `worker.py` passed its tests green while the ingestion image could not `import yaml` - PyYAML looks like it arrives with dvc, and dvc lives in its own virtualenv at `/opt/dvc`, so nothing it installs is importable by the application. It surfaced on the first real ingestion Job. Which packages each image carries is read from the Dockerfile's `COPY` lines, so an image that starts copying a package is checked against that package's imports |
| the logger store is configured and agrees | payload logging silently doing nothing. The agent builds a blob store only when `--log-store-path` is non-empty, and the injector assigns `loggerConfig.Store = isvc.Spec.Predictor.Logger.Storage` **unconditionally** - unlike `batchSize`/`batchInterval`/`marshallerUrl` beside it, which are nil-guarded. So a logger block without `storage` overwrites the cluster-wide config with nil, and setting the store in `inferenceservice-config` applies cleanly and is discarded. The agent then logs `Logger store not configured, cannot store batch` in a sidecar nobody tails while the endpoint stays Ready and serves correctly. Checks that `storage` is present with a `path`, that the format is parquet (the default is json, which `payloads.py` skips), and that `logger.url` and the exporter's `PAYLOAD_LOGS` resolve to the same prefix. Also that `storage` carries all three sub-fields the validating webhook demands - `path`, `parameters` and `key` - since omitting `key` fails the ArgoCD sync with `invalid logger storage configuration`, a message naming none of them, while the controller only ever defaults that field and never reads it |
| public ALBs declare who may reach them | `scheme: internet-facing` with no `inbound-cidrs`, WAF ACL or ALB auth. KServe Standard mode puts **no** authentication in front of the predictor, so that one annotation is the difference between a demo endpoint and an open fraud model - and an open one is both an oracle for mapping the decision boundary and a writable channel into `observations/`, which is the prefix the drift exporter reads. The diff that adds `internet-facing` looks like the line that makes the demo work |
| no env var with both `value` and `valueFrom` | a strategic-merge patch MERGES a list entry rather than replacing it, so overriding a `valueFrom` var with a `value` produces an entry carrying both - which kustomize renders happily and the API server rejects outright |

`pin-images.py --check` is reported but never fatal: before the first build nothing is pinned, so failing on it would fail the very first pull request by design.

**There is no linter.** The defects one found here were unused imports and variables, none of which would cause a failure. The checks above are the ones that would.

**Required secrets:** none.

---

## `build-images.yml` - Images and digest pins

**Triggers:** a push to `main` under `applications/fraud-detection/src/**`, `requirements/**`, `docker/**`, or the workflow file itself.

### Job: `build`

Builds only the images whose inputs changed, via `dorny/paths-filter`. Without that, any `src/` change rebuilds all three — an image config carries a `created` timestamp, so rebuilding unchanged source still yields a **new digest**, all three pins would change, and ArgoCD would roll the predictor and the ingestion job because someone edited a drift threshold.

Images build with buildx against a **rootless BuildKit sidecar** over the `remote` driver. The default `docker` driver needs a daemon, which on a Kubernetes runner means a mounted `/var/run/docker.sock` or `containerMode: dind` — both root-equivalent access to the node, on a runner that executes pull-request code. The scale set deliberately provides neither.

Then `scripts/pin-images.py` writes:

| Image | Digest goes to | Read by |
|-------|----------------|---------|
| pipeline | `pipelines/image.txt` | the compile step, into the KFP spec |
| ingestion | `ingestionVersion` in `gitops/keda/ingestion-scaledjob.yaml` | ArgoCD |
| monitoring | `monitoringVersion` in `gitops/fraud-detection/drift-exporter.yaml` | ArgoCD |

For the two manifest images only the **version** is a named generator value, not the whole reference: the registry host is built from the cluster's `accountId` and `region`, so it cannot be static.

It also records the building commit in `pipelines/image-source-sha.txt`, bakes it into each image as `IMAGE_SOURCE_SHA`, and re-registers the pipeline — but **only when the pipeline image was rebuilt**. The compiled spec names only that image; the other two digests go into manifests ArgoCD reads, so re-registering for them would add a pipeline version identical to the previous one. The exception is `src/common/**`, an input to all three.

The pin commit is pushed with the default `GITHUB_TOKEN`, which starts no workflow runs. That is belt-and-braces: the pin paths are not triggers either.

**Required variables:** `AWS_ROLE_ARN` (OIDC role to assume), optionally `AWS_REGION`.

---

## `pipeline.yml` - Register the DAG

**Triggers:** a push to `main` touching `pipelines/fraud_detection.py` or the workflow file itself.

### Job: `register`

Compiling *is* the validation a DAG edit needs, so a broken DAG fails in seconds. The result is registered as a version of the `fraud-detection-training` pipeline in Kubeflow via `scripts/upload-pipeline.py`, named `<commit>-<image digest>` — a version is a pair, and either half moves independently.

It does **not** train. A DAG edit produces nothing new to learn: identical data gives an identical model. It used to train, and the result was both expensive and misleading — `fetch-dataset` is uncached so the dataset re-downloaded, `train-model` cache-hit so no new version was registered, and `publish-model` then failed against the already-published version. A comment change cost a full download and a red run.

**Required variables:** `AWS_ROLE_ARN`, optionally `AWS_REGION`.

---

## `train.yml` - The only one that trains

**Triggers:** a push to `main` touching `applications/fraud-detection/data/raw/*.dvc`, or `workflow_dispatch`.

### Job: `submit`

Four gates before anything is submitted:

| Gate | Refuses when |
|------|--------------|
| Kubeflow reachable | the MLOps platform is not deployed — distinguishes that from a network fault |
| image is digest-pinned | `pipelines/image.txt` holds a tag, or is missing |
| **the pinned image contains this commit's code** | any pipeline input changed between the image's source commit and the commit being tagged |
| the compiled spec names a digest | the spec would run a floating tag |

The third reads `IMAGE_SOURCE_SHA` out of the image itself via `scripts/image-source-sha.py` and **prefers it over the committed record**, because the artifact's own account of itself cannot be stale with respect to the artifact. If the two disagree it fails rather than picking one.

Without it, dispatching before `build-images.yml` finishes trains the **old** code and records the **new** commit — a green run whose provenance names code that never ran.

It then registers a pipeline version **before** submitting. If the submit fails, the Kubeflow UI is where someone retries by hand, and that is exactly when it must not be offering the previous dataset. Registration is `continue-on-error`, so a hiccup there cannot fail the training this workflow exists to do.

**Inputs (`workflow_dispatch`):** `dataset_md5` (defaults to the committed pointer), `n_estimators` (200).

**Required variables:** `AWS_ROLE_ARN`, optionally `AWS_REGION`.

---

## Concurrency

| Workflow | Group | `cancel-in-progress` | Why |
|----------|-------|----------------------|-----|
| `ci.yml` | per ref | **true** | superseded validation is waste |
| `build-images.yml` | per ref | false | two runs would both commit pins and one push would be rejected |
| `pipeline.yml` | global | false | two uploads would both miss the existing version and create duplicates |
| `train.yml` | global | false | two runs would register two versions from different datasets seconds apart, leaving the served version ambiguous |

## Runners

`ci.yml` is GitHub-hosted. The other three need `platform-runners`, a scale set registered against this repository and defined in the **platform** repo — because the Kubeflow Pipelines API and the BuildKit sidecar are both in-cluster ClusterIP services. The platform must be bootstrapped before anything is pushed here, or those workflows queue forever with no runner to pick them up.

## What CI does not do

It never **promotes a model**. Training registers a candidate; serving changes only when a human edits two values and someone reviews the commit — see [docs/model-promotion.md](../docs/model-promotion.md).

It never sets the `mlops-model=available` label that ungates serving and drift monitoring. That is manual; [docs/deployment.md](../docs/deployment.md) has the commands.

There is no PR-title, CODEOWNERS or branch-protection tooling here, unlike the platform repo's [.github/CI.md](https://github.com/Beem0807/eks-gitops-platform/blob/main/.github/CI.md). This repository is small enough that `ci.yml` is the whole gate.
