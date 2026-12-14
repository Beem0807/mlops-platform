#!/usr/bin/env python3
"""Repo invariants that nothing else checks. Offline: no cluster, no AWS.

Why a script rather than steps in a workflow: these are the checks worth
running BEFORE pushing, and logic in a file can be run by hand. `ci.yml` just
calls it, so what CI runs and what you can run are the same thing.

Why these checks and not a linter: every one of them guards a failure that is
SILENT. A linter finds unused imports, which cost nothing. These find a pin
file that git would quietly refuse to commit, a template flag whose absence
renders `{{ .values.x }}` as literal text, and documentation that promises
files which do not exist. None of those announce themselves, and the test suite
cannot see any of them.

    python3 scripts/verify.py            # everything
    python3 scripts/verify.py --list     # what it would check
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import time
import urllib.parse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "applications" / "fraud-detection" / "src"
APP = ROOT / "applications" / "fraud-detection"
WORKFLOWS = ROOT / ".github" / "workflows"

PASS, FAIL, SKIP, INFO = "pass", "FAIL", "skip", "info"

results: list[tuple[str, str, str]] = []


def record(status: str, name: str, detail: str = "") -> None:
    results.append((status, name, detail))


def yaml_load(path: Path):
    import yaml

    return yaml.safe_load(path.read_text())


# ── the checks ──────────────────────────────────────────────────────────────


def check_pipeline_compiles() -> None:
    """A spec that will not compile cannot be registered or submitted."""
    out = ROOT / ".verify-spec.yaml"
    env = {
        **os.environ,
        "GIT_SHA": "0" * 40,
        "DEFAULT_DATASET_MD5": "0" * 32,
        "PIPELINE_IMAGE": "registry/img@sha256:" + "0" * 64,
        "PIPELINE_OUT": str(out),
    }
    done = subprocess.run(
        [sys.executable, str(ROOT / "pipelines" / "fraud_detection.py")],
        cwd=ROOT, env=env, capture_output=True, text=True, check=False,
    )
    try:
        if done.returncode != 0:
            record(FAIL, "pipeline compiles", done.stderr.strip().splitlines()[-1:][0] if done.stderr.strip() else "non-zero exit")
            return
        record(PASS, "pipeline compiles")
    finally:
        out.unlink(missing_ok=True)


def check_compile_refuses_without_commit() -> None:
    """The cheapest of the four provenance gates. If it stops refusing, a run
    four steps deep becomes the first thing that notices."""
    env = {k: v for k, v in os.environ.items() if k not in ("GIT_SHA", "ALLOW_UNKNOWN_LINEAGE")}
    env["PIPELINE_IMAGE"] = "registry/img@sha256:" + "0" * 64
    env["PIPELINE_OUT"] = str(ROOT / ".verify-nosha.yaml")
    done = subprocess.run(
        [sys.executable, str(ROOT / "pipelines" / "fraud_detection.py")],
        cwd=ROOT, env=env, capture_output=True, text=True, check=False,
    )
    (ROOT / ".verify-nosha.yaml").unlink(missing_ok=True)
    if done.returncode == 0:
        record(FAIL, "compile refuses without GIT_SHA", "it compiled anyway")
    else:
        record(PASS, "compile refuses without GIT_SHA")


def check_workflows_parse() -> None:
    """A workflow that does not parse never runs, and GitHub reports it quietly."""
    bad = []
    for path in sorted(WORKFLOWS.glob("*.yml")):
        try:
            yaml_load(path)
        except Exception as error:  # noqa: BLE001 - any parse failure is the finding
            bad.append(f"{path.name}: {error}")
    record(FAIL if bad else PASS, "workflows parse", "; ".join(bad))


def check_applicationset_destinations() -> None:
    """Every ApplicationSet must declare a destination and a syncPolicy.

    Six of seventeen were missing both. An Application with no destination is
    rejected by ArgoCD at generation time, and the error names the ApplicationSet
    rather than the field - so it reads like a permissions problem. The
    namespace must also appear in the mlops AppProject, or the sync fails with

        destination ... do not match any of the allowed destinations
    """
    allowed = {"argocd", "mlops", "mlops-system", "kubeflow", "monitoring"}
    bad = []
    for path in sorted((ROOT / "gitops").rglob("*.yaml")):
        doc = yaml_load(path)
        if not isinstance(doc, dict) or doc.get("kind") != "ApplicationSet":
            continue
        spec = doc["spec"]["template"]["spec"]
        name = path.relative_to(ROOT)
        namespace = (spec.get("destination") or {}).get("namespace")
        if not namespace:
            bad.append(f"{name}: no destination.namespace")
        elif namespace not in allowed:
            bad.append(f"{name}: namespace {namespace!r} not in the mlops AppProject")
        if not spec.get("syncPolicy"):
            bad.append(f"{name}: no syncPolicy")
    record(FAIL if bad else PASS, "ApplicationSets declare a destination", "; ".join(bad))


# What disabling mlops (`kubectl delete` of the platform's root Application,
# which carries the resources finalizer) deletes, and what it keeps.
#
# FINALIZER: workloads that hold no data. Their ApplicationSets' templates
# carry ArgoCD's resources finalizer, so their resources go with them.
#
# KEPT: no finalizer, so their resources stay when the Application goes.
#   - data that can't be rebuilt: the S3 buckets (training data, artifacts;
#     no forceDestroy) and PostgreSQL with its volume (MLflow run history),
#     and the other Crossplane resources alongside them;
#   - operators and their CRDs: a cascade has no order between Applications,
#     and KServe must still be running to process the InferenceService's own
#     finalizer - delete it at the same time and the InferenceService hangs;
#   - the namespaces.
# Account-level cleanup of what is kept is terraform/scripts/cleanup.sh in the
# platform repository.
FINALIZER = {
    "mlops-drift-exporter",
    "mlops-fraud-detection-isvc",
    "mlops-ingestion-scaledjob",
    "mlops-ingestion-identity",
    "mlops-mlflow",
    "mlops-dashboard",
    "mlops-alerts",
}
KEPT = {
    "crossplane-claims-s3",
    "crossplane-claims-ecr",
    "crossplane-claims-sqs",
    "crossplane-claims-events",
    "mlops-postgres",
    "mlops-cert-manager",
    "mlops-kserve-crds",
    "mlops-kserve",
    "mlops-kserve-serving-runtimes",
    "mlops-kubeflow-cluster-scoped",
    "mlops-kubeflow-pipelines",
    "mlops-namespaces",
}
RESOURCES_FINALIZER = "resources-finalizer.argocd.argoproj.io"


def check_deletion_finalizers() -> None:
    """Every ApplicationSet is listed in FINALIZER or KEPT, and its template
    agrees with the list.

    A new ApplicationSet in neither list fails, so the choice is made
    deliberately: without the finalizer, disabling mlops leaves its resources
    running with nothing managing them; with it on a data-holding one, the data
    goes with it.
    """
    bad = []
    for path in sorted((ROOT / "gitops").rglob("*.yaml")):
        doc = yaml_load(path)
        if not isinstance(doc, dict) or doc.get("kind") != "ApplicationSet":
            continue
        appset = doc["metadata"]["name"]
        has = RESOURCES_FINALIZER in (doc["spec"]["template"]["metadata"].get("finalizers") or [])
        where = path.relative_to(ROOT)
        if appset in FINALIZER and not has:
            bad.append(f"{where}: {appset} should carry the resources finalizer")
        elif appset in KEPT and has:
            bad.append(f"{where}: {appset} is KEPT and must not carry the resources finalizer")
        elif appset not in FINALIZER | KEPT:
            bad.append(f"{where}: {appset} is in neither FINALIZER nor KEPT")
    record(FAIL if bad else PASS, "deletion finalizers match FINALIZER / KEPT", "; ".join(bad))


def check_template_values() -> None:
    """Every {{ .values.X }} must be defined, and nothing defined unused.

    `goTemplateOptions: [missingkey=error]` turns a missing key into a sync
    failure, so a typo is loud - but an UNUSED value is silent, and it misleads
    a reader about which identity or configuration is in play.
    """
    missing, unused = [], []
    for path in sorted((ROOT / "gitops").rglob("*.yaml")):
        text = path.read_text()
        refs = set(re.findall(r"\{\{\s*\.values\.(\w+)", text))
        if not refs:
            continue
        doc = yaml_load(path)
        defined: set[str] = set()
        for gen in (doc.get("spec") or {}).get("generators") or []:
            for kind in ("clusters", "list", "git"):
                if kind in gen:
                    defined |= set((gen[kind].get("values") or {}).keys())
        rel = path.relative_to(ROOT)
        if refs - defined:
            missing.append(f"{rel}: {sorted(refs - defined)}")
        if defined - refs:
            unused.append(f"{rel}: {sorted(defined - refs)}")
    record(FAIL if missing else PASS, "templated values are defined", "; ".join(missing))
    record(FAIL if unused else PASS, "no unused generator values", "; ".join(unused))


def check_go_template_enabled() -> None:
    """Without goTemplate: true, `{{ .values.x }}` is literal text.

    The manifest still applies. It just applies the wrong thing - an image
    reference containing braces, a storageUri KServe cannot resolve.
    """
    bad = []
    for path in sorted((ROOT / "gitops").rglob("*.yaml")):
        text = path.read_text()
        if "kind: ApplicationSet" not in text or not re.search(r"\{\{\s*\.values\.", text):
            continue
        if (yaml_load(path)["spec"].get("goTemplate")) is not True:
            bad.append(str(path.relative_to(ROOT)))
    record(FAIL if bad else PASS, "goTemplate enabled where .values is used", ", ".join(bad))


def _go_template_actions(text: str):
    """Yield (line, action_text, error) for every `{{ ... }}` Go would lex.

    A regex cannot do this. `{{ \u0060{{ .x }}\u0060 }}` contains braces inside a raw
    string, and a nested wrapper - `{{ \u0060{{ .a }}-{{ \u0060{{ .b }}\u0060 }}\u0060 }}` -
    looks balanced to a regex while Go rejects it with
    `unexpected "{" in operand`. So walk the text the way the lexer does:
    inside an action, a backtick opens a raw string that swallows everything
    (braces included) up to the next backtick, and a bare `{` outside one is
    the error.
    """
    i, n = 0, len(text)
    while True:
        start = text.find("{{", i)
        if start < 0:
            return
        line = text.count("\n", 0, start) + 1
        j = start + 2
        quote = None
        while j < n:
            ch = text[j]
            if quote:
                if ch == quote:
                    quote = None
                elif quote == '"' and ch == "\\":
                    j += 1
            elif ch in ('`', '"'):
                quote = ch
            elif ch == "{":
                yield line, text[start:j + 1], 'unexpected "{" in operand'
                i = j + 1
                break
            elif text.startswith("}}", j):
                yield line, text[start:j + 2], None
                i = j + 2
                break
            j += 1
        else:
            yield line, text[start:], "unclosed action"
            return


def check_downstream_templates_escaped() -> None:
    """ArgoCD evaluates `{{ }}` before any downstream engine ever sees it.

    An ApplicationSet with goTemplate renders the whole embedded manifest as a
    Go template. A `{{ .password }}` meant for External Secrets, a
    `{{ $value }}` meant for Prometheus, a `{{outcome}}` meant for a Grafana
    legend - ArgoCD tries to resolve all of them against the generator's data
    and, under missingkey=error, refuses to generate the Application at all.

    The fix is a backtick raw string: `{{ \u0060{{ .password }}\u0060 }}` renders to the
    literal `{{ .password }}`. One raw string wraps the whole value - wrapping
    each expression separately nests them, and Go then fails to parse the
    template at all.
    """
    allowed = [
        re.compile(r"\{\{\s*\.values\."),
        re.compile(r"\{\{\s*index\s+\.metadata"),
        re.compile(r"\{\{\s*\.(server|name|nameNormalized)\s*\}\}"),
        re.compile(r"\{\{-?\s*(if|else|end|range|with)\b"),
    ]
    raw_string = re.compile(r"\A\{\{-?\s*`.*`\s*-?\}\}\Z", re.S)
    bad = []
    for path in sorted((ROOT / "gitops").rglob("*.yaml")):
        text = path.read_text()
        if "kind: ApplicationSet" not in text:
            continue
        rel = path.relative_to(ROOT)
        for line, action, error in _go_template_actions(text):
            if error:
                bad.append(f"{rel}:{line} {error}")
            elif raw_string.match(action):
                continue  # an escape: emitted verbatim for the downstream engine
            elif not any(rule.match(action) for rule in allowed):
                bad.append(f"{rel}:{line} unescaped {action.splitlines()[0][:40]}")
    record(
        FAIL if bad else PASS,
        "downstream templates escaped",
        "; ".join(bad[:3]) + (f" (+{len(bad) - 3} more)" if len(bad) > 3 else ""),
    )


def check_sklearn_matches_serving_runtime() -> None:
    """The model is pickled by one scikit-learn and unpickled by another.

    KServe's sklearn runtime image carries its own scikit-learn, and
    scikit-learn does not support unpickling estimators across versions. The
    mismatch does NOT fail: measured, a 1.9.1 Pipeline loads under 1.5.2 and
    predicts, emitting one InconsistentVersionWarning per nested estimator and
    carrying scikit-learn's caveat that results may be invalid.

    So the failure mode is a silent numerical divergence between the metrics
    promoted and the predictions served - which is precisely the claim this
    platform makes about itself. Nothing in the cluster reports it; the
    warnings go to a pod log nobody reads.

    The runtime's version cannot be read offline, so it is recorded here and
    re-derived on a chart bump from
    python/sklearnserver/uv.lock in the kserve repo at the chart's tag.
    """
    # kserve/sklearnserver:v0.21.0 -> scikit-learn 1.5.2
    runtime_chart = "v0.21.0"
    runtime_sklearn = "1.5.2"

    appset = ROOT / "gitops" / "kserve" / "kserve-serving-runtimes.yaml"
    chart_version = yaml_load(appset)["spec"]["template"]["spec"]["source"]["targetRevision"]

    problems = []
    if chart_version != runtime_chart:
        problems.append(
            f"runtime chart is {chart_version}, but the recorded sklearn version "
            f"({runtime_sklearn}) was derived from {runtime_chart} - re-derive it"
        )
    for name in ("pipeline.txt", "test.txt"):
        path = ROOT / "applications" / "fraud-detection" / "requirements" / name
        found = re.search(r"^scikit-learn==(\S+)", path.read_text(), re.M)
        if not found:
            problems.append(f"{name} does not pin scikit-learn")
        elif found.group(1) != runtime_sklearn:
            problems.append(
                f"{name} pins {found.group(1)}, serving runtime has {runtime_sklearn}"
            )
    record(
        FAIL if problems else PASS,
        "training sklearn matches the serving runtime",
        "; ".join(problems),
    )


def check_self_hosted_tools() -> None:
    """A self-hosted runner has far less installed than ubuntu-latest.

    `ghcr.io/actions/actions-runner` ships the runner and little else. The AWS
    CLI, which GitHub-hosted images preinstall, is absent - so a workflow step
    that shells out to `aws` works when written against a hosted runner and
    fails on `platform-runners` with

        aws: command not found

    attributed to whichever step called it first. The same applies to any tool
    the image does not carry.

    This checks the one direction that is silent: a workflow that targets
    platform-runners and invokes a tool without installing it first.
    """
    import re as _re

    # tool -> how its install step is recognised
    needs_install = {
        # Both markers must be `uses:` lines, not mentions - the comments that
        # explain these actions would otherwise satisfy the check on their own.
        "aws": "uses: ./.github/actions/aws-cli",
        "pip": "uses: ./.github/actions/kfp-client",
    }
    problems = []
    for path in sorted((ROOT / ".github" / "workflows").glob("*.yml")):
        # Full-line comments stripped FIRST, and the gate below is why. The
        # marker patterns were already comment-proofed; the `platform-runners`
        # test was not, so validate.yml - every job of which runs on
        # ubuntu-latest - was flagged for a sentence explaining why it must
        # never run on platform-runners. A check that reads its own
        # documentation as configuration has done this once already in this
        # file; see check_public_ingress_is_bounded.
        text = "\n".join(
            line for line in path.read_text().splitlines()
            if not line.lstrip().startswith("#")
        )
        if "platform-runners" not in text:
            continue
        for tool, marker in needs_install.items():
            # Unanchored, and that matters: an anchored pattern missed
            # `ACCOUNT="$(aws sts get-caller-identity ...)"` because the line
            # does not START with the tool. The lookbehind keeps
            # `aws-actions/configure-aws-credentials` and `python3-pip` from
            # matching - a hyphen or word character before the name means it is
            # part of a longer token, not an invocation.
            pattern = (
                r"python3 -m pip\s" if tool == "pip"
                else rf"(?<![\w-]){tool}\s"
            )
            uses = _re.search(pattern, text)
            if uses and marker not in text:
                problems.append(
                    f"{path.name} runs `{tool}` on platform-runners "
                    f"but never installs it"
                )
    record(
        FAIL if problems else PASS,
        "self-hosted workflows install what they use",
        "; ".join(problems),
    )


def check_ecr_names_agree() -> None:
    """The name Crossplane creates must be the name the workflow pushes to.

    An ECR repository name may contain a slash, so `mlops/fraud-detection-pipeline`
    is valid. Crossplane takes the name from `crossplane.io/external-name`,
    which is what AWS sees - and nothing connected that to the names
    build-images.yml and the workload manifests use. They diverged: Crossplane
    created three repositories with an `mlops/` prefix while every consumer
    looked for the unprefixed name, so the build preflight reported all three
    missing while the console showed three present.

    Silent in the way that matters: both halves are internally consistent, and
    the failure arrives much later as a repository that "does not exist".
    """
    import re as _re

    ecr = (ROOT / "gitops" / "crossplane" / "ecr.yaml").read_text()
    declared = set(_re.findall(r"crossplane\.io/external-name:\s*(\S+)", ecr))
    # the lifecycle/policy resources reference the repository by name too
    referenced = set(_re.findall(r"^\s*repository:\s*(\S+)\s*$", ecr, _re.M))

    workflow = (ROOT / ".github" / "workflows" / "build-images.yml").read_text()
    pushed = set(_re.findall(r"registry\s*\}\}/(\S+?):", workflow))
    pushed |= set(_re.findall(r"REGISTRY\}/(\S+?)@", workflow))

    problems = []
    if declared != referenced:
        problems.append(
            f"ecr.yaml disagrees with itself: external-name {sorted(declared)} "
            f"vs repository refs {sorted(referenced)}"
        )
    if pushed and not pushed <= declared:
        problems.append(
            f"build-images.yml pushes to {sorted(pushed - declared)}, which "
            f"ecr.yaml does not create (it creates {sorted(declared)})"
        )
    record(
        FAIL if problems else PASS,
        f"ECR names agree ({len(declared)} repositories)",
        "; ".join(problems),
    )


def check_pipeline_flags_accepted() -> None:
    """Every flag the DAG passes must be one the step's parser accepts.

    The compiler does not check this. `pipelines/fraud_detection.py` builds an
    argv list for each container step, and nothing compares it against the
    argparse definition in the module that step runs. The mismatch surfaces
    five steps into a cluster run:

        train.py: error: unrecognized arguments: --mlflow-tracking-uri
                  http://mlflow.mlops-system.svc.cluster.local:5000
        Component failed to execute successfully: exit status 2

    which is how `--mlflow-tracking-uri` got added to two call sites while only
    one of the two modules implemented it. By then the run has fetched a 144 MB
    dataset, validated it and preprocessed it.
    """
    import re as _re

    src = ROOT / "applications" / "fraud-detection" / "src"
    spec = (ROOT / "pipelines" / "fraud_detection.py").read_text()

    # Bounded by the NEXT command=, so one step's flags cannot be attributed to
    # another - an unbounded match collapses all six into the first.
    hits = list(_re.finditer(r'command=\["python", "-m", "([\w.]+)"\]', spec))
    problems = []
    for i, hit in enumerate(hits):
        module = hit.group(1)
        end = hits[i + 1].start() if i + 1 < len(hits) else len(spec)
        passed = set(_re.findall(r'"(--[a-z0-9-]+)"', spec[hit.end():end]))

        path = src / (module.replace(".", "/") + ".py")
        if not path.exists():
            problems.append(f"{module} has no module at {path.relative_to(ROOT)}")
            continue
        accepted = set(
            _re.findall(r'add_argument\(\s*"(--[a-z0-9-]+)"', path.read_text())
        )
        for flag in sorted(passed - accepted):
            problems.append(f"{module} does not accept {flag}")

    if not hits:
        record(FAIL, "pipeline flags are accepted", "found no container steps to check")
        return
    record(
        FAIL if problems else PASS,
        f"pipeline flags are accepted ({len(hits)} steps)",
        "; ".join(problems[:3]) + (f" (+{len(problems) - 3} more)" if len(problems) > 3 else ""),
    )


def check_pins_not_gitignored() -> None:
    """build-images.yml commits these with `git add -A`.

    If a .gitignore rule ever swallows one, the add silently skips it, the pin
    is never committed, and train.yml fails to resolve an image forever with
    nothing pointing at the cause.
    """
    must_track = ["pipelines/image.txt", "pipelines/image-source-sha.txt"]
    if not shutil.which("git"):
        record(SKIP, "CI-committed pins are not gitignored", "git not available")
        return
    ignored = []
    for rel in must_track:
        done = subprocess.run(
            ["git", "check-ignore", "-q", rel], cwd=ROOT, capture_output=True, check=False
        )
        if done.returncode == 0:
            ignored.append(rel)
    record(FAIL if ignored else PASS, "CI-committed pins are not gitignored", ", ".join(ignored))


def check_pipeline_modules_exist() -> None:
    """Each step runs `python -m <module>`. A rename fails at pod start."""
    source = (ROOT / "pipelines" / "fraud_detection.py").read_text()
    modules = re.findall(r'command=\["python", "-m", "([\w.]+)"\]', source)
    missing = [m for m in modules if not (SRC / (m.replace(".", "/") + ".py")).exists()]
    record(
        FAIL if missing else PASS,
        f"pipeline modules exist ({len(modules)} steps)",
        ", ".join(missing),
    )


def check_dockerfile_copies_exist() -> None:
    """A COPY of a path that no longer exists fails the build, not the review."""
    missing = []
    for image in ("pipeline", "ingestion", "monitoring"):
        dockerfile = APP / "docker" / f"{image}.Dockerfile"
        for match in re.finditer(r"^COPY\s+(?!--from)(.+)$", dockerfile.read_text(), re.M):
            parts = match.group(1).split()
            for source in parts[:-1]:
                if not (APP / source.rstrip("/")).exists():
                    missing.append(f"{image}: {source}")
    record(FAIL if missing else PASS, "Dockerfile COPY sources exist", ", ".join(missing))


def check_markdown_links() -> None:
    """A portfolio repo is read before it is run. A link to a file that does
    not exist is the first thing a reader finds."""
    broken = []
    for path in sorted(ROOT.rglob("*.md")):
        # Skip anything vendored or installed. A virtualenv in the repo (.venv
        # is gitignored) carries thousands of package READMEs whose links are
        # not ours to fix, and one of them WILL be broken.
        if any(
            part in ("node_modules", "__pycache__", "venv", "site-packages")
            or part.startswith(".")
            for part in path.parts
        ):
            continue
        for match in re.finditer(r"\[[^\]]+\]\(([^)#]+?)(?:#[^)]*)?\)", path.read_text()):
            target = match.group(1)
            if target.startswith(("http", "mailto:")):
                continue
            # Percent-decode: a path with a space is written `A%20B.png` in
            # markdown, and comparing the encoded form against the filesystem
            # reports a file that is plainly there as missing.
            target = urllib.parse.unquote(target)
            if not (path.parent / target).resolve().exists():
                broken.append(f"{path.relative_to(ROOT)} -> {target}")
    record(FAIL if broken else PASS, "markdown links resolve", "; ".join(broken))


def check_readme_test_counts() -> None:
    """The README lists a count per test file. They drift on every change."""
    readme = (ROOT / "README.md").read_text()
    claimed = dict(re.findall(r"(test_\w+\.py)\s+.*?\((\d+)", readme))
    if not claimed:
        record(SKIP, "README test counts", "no counts listed")
        return
    # Collecting imports every test module, so this needs pytest AND the test
    # requirements. The verify job installs neither - it exists to report a
    # broken invariant in seconds rather than after a 400 MB install. Without
    # this probe, every file reports `actual=?` and the check fails with
    # sixteen mismatches that are really one missing dependency.
    probe = subprocess.run(
        [sys.executable, "-m", "pytest", "--version"],
        cwd=ROOT, capture_output=True, text=True, check=False,
    )
    if probe.returncode != 0:
        record(SKIP, f"README test counts ({len(claimed)} listed)",
               "pytest is not installed for this interpreter")
        return
    wrong = []
    total = 0
    for path in sorted((ROOT / "tests").glob("test_*.py")):
        done = subprocess.run(
            [sys.executable, "-m", "pytest", str(path), "--collect-only", "-q"],
            cwd=ROOT, capture_output=True, text=True, check=False,
        )
        found = re.search(r"^(\d+) test", done.stdout, re.M)
        if not found:
            reason = " ".join((done.stderr or done.stdout).split())[-120:]
            wrong.append(f"{path.name}: could not collect ({reason})")
            continue
        actual = found.group(1)
        total += int(actual)
        if claimed.get(path.name) != actual:
            wrong.append(f"{path.name}: README={claimed.get(path.name)} actual={actual}")

    # The header total, which drifts separately from the per-file counts and
    # for a duller reason: someone adds tests, updates the one line next to the
    # file they touched, and never looks at the summary. It read 346 against an
    # actual 373 - every per-file number correct, the sum 27 behind, and this
    # check passing throughout because it only ever compared the parts.
    header = re.search(r"pytest suite\s*[-–]\s*(\d+)\s+tests", readme)
    if not header:
        wrong.append("no `pytest suite - N tests` header to check the total against")
    elif int(header.group(1)) != total:
        wrong.append(f"header total README={header.group(1)} actual={total}")

    record(FAIL if wrong else PASS, f"README test counts ({len(claimed)} listed, {total} tests)",
           "; ".join(wrong))


def check_readme_sync_waves() -> None:
    """The README annotates each gitops/ directory with its sync wave.

    Prose that restates a machine-readable fact drifts, and this drifted twice
    before anyone looked - crossplane gained a wave-2 Application and postgres
    moved from 2 to 1, with the README asserting the old values either way.
    """
    readme = (ROOT / "README.md").read_text()
    actual: dict[str, set[int]] = {}
    for path in (ROOT / "gitops").rglob("*.yaml"):
        found = re.search(r'sync-wave:\s*"(-?\d+)"', path.read_text())
        if found:
            actual.setdefault(path.parent.name, set()).add(int(found.group(1)))

    wrong = []
    for match in re.finditer(r"^  ([\w-]+)/\s+.*?\(waves? ([-\d, ]+)\)", readme, re.M):
        directory = match.group(1)
        claimed = {int(x) for x in match.group(2).replace(" ", "").split(",")}
        if claimed != actual.get(directory, set()):
            wrong.append(f"{directory}: README={sorted(claimed)} actual={sorted(actual.get(directory, set()))}")
    record(FAIL if wrong else PASS, "README sync waves match", "; ".join(wrong))


def check_no_mutable_tags() -> None:
    """A tag can be moved to different bytes; a digest cannot."""
    hits = []
    for pattern in ("*.yaml", "*.yml", "*.Dockerfile"):
        for path in sorted(ROOT.rglob(pattern)):
            if ".git" in path.parts:
                continue
            for number, line in enumerate(path.read_text().splitlines(), 1):
                if re.search(r"image:.*:(latest|main|master)\b", line):
                    hits.append(f"{path.relative_to(ROOT)}:{number}")
    record(FAIL if hits else PASS, "no mutable image tags", ", ".join(hits))


def check_digest_pins() -> None:
    """Informational, never fatal: before the first build nothing IS pinned,
    so failing here would fail the very first pull request by design."""
    done = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "pin-images.py"), "--check"],
        cwd=ROOT, capture_output=True, text=True, check=False,
    )
    if done.returncode == 0:
        record(PASS, "images are digest-pinned")
    else:
        record(INFO, "images are digest-pinned", "not yet - build-images.yml has not run")


KUBEFLOW_RENDER_PROPERTIES = [
    ("SeaweedFS absent", lambda t: "seaweedfs" not in t.lower(),
     "artifacts would go to in-cluster storage instead of S3, and KFP would look healthy"),
    ("Argo useSDKCreds", lambda t: "useSDKCreds" in t and "true" in t,
     "the workflow controller could not assume the role"),
    ("IRSA role annotations present", lambda t: t.count("eks.amazonaws.com/role-arn") >= 3,
     "steps would fail on artifact upload with a 403"),
    ("NetworkPolicies present", lambda t: t.count("kind: NetworkPolicy") >= 1,
     "the namespace would be open"),
    ("cache-deployer removed", lambda t: "cache-deployer-deployment" not in t,
     "its self-approved kubelet-serving CSR is never signed on EKS, so it exits 1 and restarts forever"),
    ("cache-server reads cert-manager's filenames",
     lambda t: "--tls_cert_filename=tls.crt" in t and "--tls_key_filename=tls.key" in t,
     "it would look for cert.pem, which cert-manager never writes, and exit on "
     "`open /etc/webhook/certs/cert.pem: no such file or directory`"),
    ("cache-server kept its database args",
     lambda t: all(f"--db_{k}=" in t for k in ("driver", "host", "port", "name", "user", "password")),
     "the args list is REPLACED by a strategic-merge patch, so a trimmed copy "
     "silently drops a database setting"),
    ("cache webhook cert issued by cert-manager",
     lambda t: "cert-manager.io/inject-ca-from" in t and "secretName: webhook-server-tls" in t,
     "cache-server would sit in MountVolume.SetUp failed for secret webhook-server-tls"),
]


def _argocd_equivalent_overlay() -> str:
    """The overlay as ArgoCD renders it, not as `kustomize build` renders it.

    Half the overlay lives in the ApplicationSet. `source.kustomize.patches`
    carries the cluster-specific half - the region for the KFP launcher and the
    IRSA annotation on six ServiceAccounts - because a static kustomization.yaml
    cannot be templated from the ArgoCD cluster Secret and an ApplicationSet
    can. ArgoCD appends those patches to the kustomization before building.

    Rendering only `kustomize/kubeflow` therefore shows no role-arn annotation
    at all, and asserting on that render would report a configuration that is
    actually present as missing. So reproduce what ArgoCD does: copy the
    overlay, append the inline patches, and build that.
    """
    import shutil as _shutil
    import tempfile

    import yaml

    appset = yaml_load(ROOT / "gitops" / "kubeflow" / "kubeflow-pipelines.yaml")
    patches = appset["spec"]["template"]["spec"]["source"]["kustomize"]["patches"]

    # The generator's values, which ArgoCD substitutes before the build. Only
    # the shape matters here - these assertions are about structure, not about
    # which account the platform happens to be in.
    substitutions = {
        "{{ .values.region }}": "us-east-1",
        "{{ .values.pipelineRoleArn }}": "arn:aws:iam::000000000000:role/placeholder",
    }
    rendered = yaml.safe_load(
        _substitute(yaml.safe_dump(patches), substitutions)
    )

    tmp = pathlib.Path(tempfile.mkdtemp(prefix="kfp-argocd-"))
    _shutil.copytree(ROOT / "kustomize" / "kubeflow", tmp / "kubeflow")
    kfile = tmp / "kubeflow" / "kustomization.yaml"
    kustomization = yaml.safe_load(kfile.read_text())
    kustomization.setdefault("patches", []).extend(rendered)
    kfile.write_text(yaml.safe_dump(kustomization, sort_keys=False))
    return str(tmp / "kubeflow")


def _substitute(text: str, pairs: dict) -> str:
    for needle, value in pairs.items():
        text = text.replace(needle, value)
    return text


def _static_credentials(rendered: str) -> list[str]:
    """Literal credentials in the rendered output, as opposed to references.

    This started as `re.search("(?i)(secretkey|accesskey):")` over the text,
    which flagged `secretKey: signing-secret` - the *field name* inside a
    secretKeyRef, naming a key in another Secret. A reference is the thing the
    platform wants; only a literal value is a finding. So look at where a
    literal can actually live: a Secret's own data, and an env var's `value`.
    """
    import base64
    import binascii

    import yaml

    CREDENTIAL = re.compile(r"(?i)(access[_-]?key|secret[_-]?key|secret[_-]?access|password|token)$")
    # A name ending in PASSWORD is not always a password. MYSQL_ALLOW_EMPTY_PASSWORD
    # is a boolean, and KFP sets it; a boolean literal is a configuration choice,
    # not a credential in the cluster.
    BOOLEAN = {"true", "false", "1", "0", "yes", "no"}
    problems = []

    def is_literal_credential(value) -> bool:
        text = "" if value is None else str(value)
        return bool(text) and text.lower() not in BOOLEAN
    for doc in yaml.safe_load_all(rendered):
        if not doc:
            continue
        if doc.get("kind") == "Secret":
            for field in ("data", "stringData"):
                for key, value in (doc.get(field) or {}).items():
                    if not CREDENTIAL.search(key):
                        continue
                    shown = value
                    if field == "data":
                        try:
                            shown = base64.b64decode(value).decode()
                        except (binascii.Error, UnicodeDecodeError, ValueError):
                            shown = "<non-utf8>"
                    # An empty password is a weak configuration, not a credential
                    # that leaked into git. KFP's bundled MySQL ships one; see
                    # docs/compatibility.md.
                    if not is_literal_credential(shown):
                        continue
                    problems.append(
                        f"Secret/{doc['metadata']['name']} carries a literal {key}"
                        + (f" = {shown}" if len(str(shown)) < 24 else "")
                    )
            continue
        spec = doc.get("spec", {})
        pod = (spec.get("template") or {}).get("spec") or {}
        for container in (pod.get("containers") or []) + (pod.get("initContainers") or []):
            for entry in container.get("env") or []:
                if (
                    "value" in entry
                    and CREDENTIAL.search(entry.get("name", ""))
                    and is_literal_credential(entry["value"])
                ):
                    problems.append(
                        f"{doc['kind']}/{doc['metadata']['name']}:{container['name']} "
                        f"env {entry['name']} is set to a literal value"
                    )
    return problems


def _env_merge_conflicts(rendered: str) -> list[str]:
    """A strategic-merge patch MERGES a list entry; it does not replace it.

    Setting `value` on an env var the base defines with `valueFrom` leaves an
    entry carrying both. kustomize renders it without complaint and the API
    server then rejects the whole Deployment:

      spec.template.spec.containers[0].env[1].valueFrom: Invalid value: "":
      may not be specified when `value` is not empty

    Deleting the inherited field needs `valueFrom: null`, or - usually better -
    the value belongs wherever the base reads it from.
    """
    import yaml

    kinds = ("Deployment", "StatefulSet", "DaemonSet", "Job", "CronJob")
    problems = []
    for doc in yaml.safe_load_all(rendered):
        if not doc or doc.get("kind") not in kinds:
            continue
        spec = doc.get("spec", {})
        pod = spec.get("template", {}).get("spec") or spec.get("jobTemplate", {}).get(
            "spec", {}).get("template", {}).get("spec", {})
        for container in (pod.get("containers") or []) + (pod.get("initContainers") or []):
            for entry in container.get("env") or []:
                if "value" in entry and "valueFrom" in entry:
                    problems.append(
                        f"{doc['kind']}/{doc['metadata']['name']}:{container['name']} "
                        f"env {entry['name']} has both value and valueFrom "
                        "(a strategic-merge patch merged rather than replaced it)"
                    )
    return problems


def check_kubeflow_render() -> None:
    """A kustomize patch whose target matches nothing is SILENTLY IGNORED.

    `kustomize build` succeeding proves only that the patched objects still
    exist - never that the result is still correct. So the rendered output is
    checked for the properties the patches are meant to produce. Run on every
    KFP version bump; see docs/compatibility.md.
    """
    overlay = _argocd_equivalent_overlay()
    # kubectl renders kustomize overlays too, and is far likelier to be present.
    # Preferring the standalone binary and skipping otherwise is how this check
    # came to skip in CI while the overlay was emitting an invalid Deployment.
    if shutil.which("kustomize"):
        argv = ["kustomize", "build", "--enable-helm", overlay]
    elif shutil.which("kubectl"):
        argv = ["kubectl", "kustomize", overlay]
    else:
        record(SKIP, "kubeflow overlay renders correctly", "neither kustomize nor kubectl installed")
        return
    # The overlay's base is `github.com/kubeflow/pipelines//...?ref=2.18.0`, so
    # rendering it clones a repository. That fails transiently, and a fetch
    # failure is not a render failure - reporting it as one would fail a pull
    # request for a GitHub hiccup and point the reader at the patches.
    for attempt in (1, 2):
        done = subprocess.run(argv, capture_output=True, text=True, check=False)
        if done.returncode == 0:
            break
        if attempt == 1:
            time.sleep(3)
    if done.returncode != 0:
        err = " ".join((done.stderr or "").split())[-200:] or "non-zero exit"
        fetch_failed = done.returncode == 128 or any(
            s in err.lower() for s in ("exit status 128", "could not read", "connection",
                                       "timeout", "temporary failure", "unable to access")
        )
        record(
            SKIP if fetch_failed else FAIL,
            "kubeflow overlay renders",
            f"could not fetch the remote base: {err}" if fetch_failed else err,
        )
        return
    rendered = done.stdout
    failed = [f"{name} ({why})" for name, test, why in KUBEFLOW_RENDER_PROPERTIES if not test(rendered)]
    failed += _static_credentials(rendered)
    failed += _env_merge_conflicts(rendered)
    record(FAIL if failed else PASS, "kubeflow overlay renders correctly", "; ".join(failed))


def check_public_ingress_is_bounded() -> None:
    """A public ALB in this repo must declare who may reach it.

    KServe Standard mode puts no authentication in front of the predictor -
    the ALB forwards straight to it. So `scheme: internet-facing` on its own
    publishes an unauthenticated fraud model: an unlimited oracle for mapping
    its decision boundary, and a writable channel into the drift corpus, since
    spec.predictor.logger records every request to the prefix the drift
    exporter reads.

    Nothing announces that. The Ingress reconciles, the endpoint answers, and
    the only difference between a bounded endpoint and an open one is a
    security-group rule nobody opens the console to look at. A reviewer reading
    the diff that adds `internet-facing` sees a line that makes the demo work.

    Hence enforced rather than reviewed. Public is allowed; public with no
    stated bound is not. Any of inbound-cidrs, a WAF ACL, or ALB
    authentication satisfies it.

    Full-line comments are stripped first: this file explains the annotations
    in prose directly above them, and an earlier version of a check in here
    passed its own negative test three times by matching its own commentary.
    """
    bounds = ("inbound-cidrs", "wafv2-acl-arn", "auth-type")
    unbounded: list[str] = []
    for path in sorted((ROOT / "gitops").rglob("*.yaml")):
        text = "\n".join(
            line for line in path.read_text().splitlines() if not line.lstrip().startswith("#")
        )
        if "scheme: internet-facing" not in text:
            continue
        rel = path.relative_to(ROOT)
        if not any(f"alb.ingress.kubernetes.io/{b}" in text for b in bounds):
            unbounded.append(f"{rel}: internet-facing with no inbound-cidrs, WAF or auth")
            continue
        for match in re.finditer(
            r"alb\.ingress\.kubernetes\.io/inbound-cidrs:\s*(.*)$", text, re.M
        ):
            value = match.group(1).strip().strip("'\"")
            if not value:
                unbounded.append(f"{rel}: inbound-cidrs is empty, which means 0.0.0.0/0")
            elif "0.0.0.0/0" in value:
                unbounded.append(f"{rel}: inbound-cidrs is 0.0.0.0/0")
    record(
        FAIL if unbounded else PASS,
        "public ALBs declare who may reach them",
        "; ".join(unbounded),
    )


def check_logger_store_agrees() -> None:
    """Payload logging has one mandatory field and one agreement to keep.

    `spec.predictor.logger.storage` is what switches the blob store on. The
    agent builds a store only when `--log-store-path` is non-empty, and the
    injector assigns

        loggerConfig.Store = isvc.Spec.Predictor.Logger.Storage

    UNCONDITIONALLY, unlike the three sibling fields next to it, which are
    nil-guarded. So an InferenceService with a logger block and no `storage`
    does not fall back to the cluster-wide config - it overwrites it with nil.
    Configuring the store in inferenceservice-config therefore looks correct,
    applies cleanly, and is discarded.

    Three ways this breaks silently, all leaving the endpoint Ready and the
    predictions correct:

      - `storage` is dropped: the agent logs "Logger store not configured,
        cannot store batch" once per flush, in a sidecar nobody tails, and
        observations/ stays empty
      - the format stops being parquet: objects are written as .json and
        payloads.py skips every one, because it filters on
        `.endswith(".parquet")`
      - `logger.url` and the exporter's PAYLOAD_LOGS drift apart: the agent
        writes one prefix and the exporter reads another

    None is a sync failure, so none is visible anywhere except a drift panel
    reading No data.
    """
    isvc_path = ROOT / "gitops" / "fraud-detection" / "inference-service.yaml"
    isvc = isvc_path.read_text()
    exporter = (ROOT / "gitops" / "fraud-detection" / "drift-exporter.yaml").read_text()
    problems: list[str] = []

    def resolve(text: str, raw: str) -> str | None:
        """Follow `{{ .values.name }}` back to its generator literal.

        Both files hoist the URI into their generator block, so the value at
        the point of use is a template reference. Comparing those references
        textually would pass whenever both files happen to spell the same
        name - which proves nothing about where either one points.
        """
        raw = raw.strip().strip("'\"")
        reference = re.fullmatch(r"\{\{\s*\.values\.(\w+)\s*\}\}", raw)
        if not reference:
            return raw.rstrip("/")
        literal = re.search(rf"^\s+{reference.group(1)}:\s*(.+?)\s*$", text, re.M)
        if not literal:
            return None
        return literal.group(1).strip().strip("'\"").rstrip("/")

    # The logger block, from `logger:` to the first line that dedents out of it.
    block = re.search(r"^(\s+)logger:\s*$((?:\n(?:\1\s+.*|\s*))*)", isvc, re.M)
    if not block:
        record(FAIL, "logger store is configured and agrees", "no logger block on the predictor")
        return
    body = block.group(2)

    if not re.search(r"^\s+storage:\s*$", body, re.M):
        problems.append("the logger block has no `storage`, which overwrites the "
                        "cluster config with nil and builds no store")
    if not re.search(r"^\s+path:\s*\S+", body, re.M):
        problems.append("logger.storage has no `path`, so --log-store-path stays empty")
    if not re.search(r"^\s+format:\s*parquet\s*$", body, re.M):
        problems.append("logger.storage.parameters.format is not parquet, which "
                        "payloads.py requires")
    # The validating webhook demands all three sub-fields whenever `storage` is
    # present, and names none of them when it refuses:
    #
    #   admission webhook "inferenceservice.kserve-webhook-server.validator"
    #   denied the request: invalid logger storage configuration
    #
    # `key` is the one easily left out, because the injector only ever defaults
    # it and never reads it - so it is required by the validator and ignored by
    # the controller. ArgoCD retries five times and gives up.
    if not re.search(r"^\s+key:\s*\S+", body, re.M):
        problems.append("logger.storage has no `key`; the validating webhook "
                        "rejects the InferenceService without it")
    mode = re.search(r"^\s+mode:\s*(\S+)", body, re.M)
    if not mode or mode.group(1) not in ("all", "request", "response"):
        problems.append(f"logger.mode is {mode.group(1) if mode else 'absent'}, "
                        "not one of all/request/response")

    url = re.search(r"^\s+url:\s*(.+?)\s*$", body, re.M)
    if not url:
        problems.append("no logger.url on the InferenceService")
    else:
        logged = resolve(isvc, url.group(1))
        found = re.search(
            r"name: PAYLOAD_LOGS\s*\n(?:\s*#.*\n)*\s*value:\s*(.+?)\s*$", exporter, re.M
        )
        if logged is None:
            problems.append(f"logger.url {url.group(1)} resolves to no generator value")
        elif not found:
            problems.append("no PAYLOAD_LOGS on the drift exporter")
        else:
            read = resolve(exporter, found.group(1))
            if read is None:
                problems.append(f"PAYLOAD_LOGS {found.group(1)} resolves to no generator value")
            elif read != logged:
                problems.append(f"logger.url {logged} != PAYLOAD_LOGS {read}")

    record(
        FAIL if problems else PASS,
        "logger store is configured and agrees",
        "; ".join(problems),
    )


def check_service_accounts_exist() -> None:
    """Every `serviceAccountName` in gitops/ names a ServiceAccount we create.

    A pod template may reference any name; the API server only objects when it
    tries to create the pod. For a Deployment that is loud. For a KEDA
    ScaledJob it is not: KEDA creates the Job, the Job is admitted, and the pod
    is never created. `kubectl get scaledjob` looks right, `kubectl get pods`
    is empty, the SQS message stays on the queue, and the only evidence is an
    event on a Job nobody is watching:

      Error creating: pods "fraud-detection-ingestion-7cgdm-" is forbidden:
      error looking up service account mlops-system/mlops-pipeline:
      serviceaccount "mlops-pipeline" not found

    which reads like an RBAC problem and is an absent object. `mlops-pipeline`
    was referenced once and created nowhere for the life of the manifest.

    Scoped to gitops/, where this repository authors raw resources. Pods from
    the Kubeflow kustomize base reference ServiceAccounts that base also
    creates, and chart-created ones (MLflow's) are named through chart values
    rather than a serviceAccountName field, so neither is in scope here.
    """
    declared: dict[str, str] = {}
    referenced: list[tuple[str, str, int]] = []

    for path in sorted((ROOT / "gitops").rglob("*.yaml")):
        lines = path.read_text().splitlines()
        rel = str(path.relative_to(ROOT))
        for number, line in enumerate(lines, 1):
            if line.lstrip().startswith("#"):
                continue
            found = re.search(r"serviceAccountName:\s*(\S+)", line)
            if found:
                referenced.append((found.group(1).strip("'\""), rel, number))
            if re.search(r"kind:\s*ServiceAccount\s*$", line):
                # The name follows inside the next few lines, under metadata.
                for ahead in lines[number : number + 6]:
                    name = re.match(r"\s+name:\s*(\S+)", ahead)
                    if name:
                        declared.setdefault(name.group(1).strip("'\""), rel)
                        break

    missing = [
        f"{where}:{line} references {name}, which no ServiceAccount in gitops/ creates"
        for name, where, line in referenced
        if name not in declared
    ]
    record(
        FAIL if missing else PASS,
        f"referenced ServiceAccounts exist ({len(referenced)} references)",
        "; ".join(missing),
    )


# A distribution does not have to be named after the module it provides, and
# some modules arrive as a hard dependency of something else. Both are listed
# here explicitly rather than resolved by installing anything: verify.py exists
# to answer in seconds, and `pip install -r monitoring.txt` is 400 MB.
#
# Transitive entries are the interesting ones. They say "this module is
# available because X guarantees it", which is a claim worth seeing in a diff:
# if sklearn ever stops depending on joblib, this line is where that breaks.
PROVIDES: dict[str, tuple[str, ...]] = {
    "boto3": ("boto3", "botocore", "s3transfer"),
    "evidently": ("evidently",),
    "fsspec": ("fsspec",),
    "joblib": ("joblib",),
    "mlflow": ("mlflow",),
    "numpy": ("numpy",),
    "pandas": ("pandas",),
    "prometheus-client": ("prometheus_client",),
    "pyarrow": ("pyarrow",),
    "pyjwt": ("jwt",),
    "pyyaml": ("yaml",),
    "requests": ("requests",),
    "s3fs": ("s3fs", "fsspec"),
    "scikit-learn": ("sklearn", "joblib"),
}


def _requirement_names(path: Path, seen: set[Path] | None = None) -> set[str]:
    """Distribution names from a requirements file, following `-r` includes."""
    seen = seen if seen is not None else set()
    if path in seen or not path.exists():
        return set()
    seen.add(path)
    names: set[str] = set()
    for line in path.read_text().splitlines():
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        if line.startswith("-r"):
            names |= _requirement_names(path.parent / line[2:].strip(), seen)
            continue
        # name[extra]==version  ->  name
        names.add(re.split(r"[\[<>=!~;]", line, 1)[0].strip().lower())
    return names


def check_image_imports_are_installed() -> None:
    """Every module an image imports is provided by that image's requirements.

    The test suite cannot see this. requirements/test.txt installs one
    environment for all three images plus the tests' own needs, so a module
    missing from a single image is importable throughout the suite. The worker
    was tested green against a `yaml` import its image could not satisfy:

      File "/app/src/ingestion/worker.py", line 53, in <module>
        import yaml
      ModuleNotFoundError: No module named 'yaml'

    and it surfaced on the first real ingestion Job, as a crash-looped Job with
    a traceback in a pod nobody was tailing. PyYAML was easy to assume came
    with dvc - dvc does depend on it, and dvc lives in its own virtualenv at
    /opt/dvc, so nothing it installs is importable by the application.

    Which packages each image carries comes from its Dockerfile's COPY lines,
    not from a list here, so an image that starts copying a new package is
    checked against the imports that package actually has.
    """
    src = APP / "src"
    local = {path.name for path in src.iterdir() if path.is_dir()}
    stdlib = set(sys.stdlib_module_names)
    problems: list[str] = []
    checked = 0

    for image in ("pipeline", "ingestion", "monitoring"):
        dockerfile = APP / "docker" / f"{image}.Dockerfile"
        requirements = APP / "requirements" / f"{image}.txt"
        if not dockerfile.exists() or not requirements.exists():
            problems.append(f"{image}: no Dockerfile or requirements file")
            continue

        available: set[str] = set()
        for distribution in _requirement_names(requirements):
            available.update(PROVIDES.get(distribution, (distribution.replace("-", "_"),)))

        packages = re.findall(r"^COPY\s+src/(\w+)/", dockerfile.read_text(), re.M)
        for package in packages:
            for module in sorted((src / package).rglob("*.py")):
                try:
                    tree = ast.parse(module.read_text())
                except SyntaxError as error:
                    problems.append(f"{module.relative_to(ROOT)}: {error}")
                    continue
                imported: set[str] = set()
                for node in ast.walk(tree):
                    if isinstance(node, ast.Import):
                        imported.update(alias.name.split(".")[0] for alias in node.names)
                    elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                        imported.add(node.module.split(".")[0])
                checked += 1
                for name in sorted(imported):
                    if name in stdlib or name in local or name in available:
                        continue
                    problems.append(
                        f"{image}: {module.relative_to(ROOT)} imports {name}, "
                        f"not provided by requirements/{image}.txt"
                    )

    record(
        FAIL if problems else PASS,
        f"image imports are installed ({checked} modules)",
        "; ".join(problems),
    )


def check_embedded_json_parses() -> None:
    """ConfigMap values that are JSON strings are still JSON.

    A Grafana dashboard is a JSON document carried inside a YAML block scalar
    inside a Helm value inside an ApplicationSet. Four layers, and only the
    outer three are checked by anything: yamllint reads the YAML, ArgoCD
    renders the Helm, the API server accepts the ConfigMap. The innermost layer
    is an opaque string to all of them.

    So a `#` line added inside that scalar - which looks exactly like the YAML
    comments a few lines above it, and is not one - makes the JSON invalid
    while everything else stays green. Grafana's sidecar refuses the ConfigMap
    and the dashboard simply does not appear. No sync failure, no CrashLoop,
    nothing in `kubectl get cm` that looks wrong. That is precisely what
    happened, and it was found by a human noticing an absence.

    Checks every `*.json` key of every ConfigMap this repository renders, so a
    second dashboard or a provisioning file is covered without editing this.
    """
    import json as _json

    problems: list[str] = []
    checked = 0
    for path in sorted((ROOT / "gitops").rglob("*.yaml")):
        text = path.read_text()
        if "kind: ConfigMap" not in text:
            continue
        try:
            doc = yaml_load(path)
            values = doc["spec"]["template"]["spec"]["source"]["helm"]["values"]
        except (KeyError, TypeError):
            continue
        try:
            rendered = __import__("yaml").safe_load(
                re.sub(r"\{\{.*?\}\}", "PLACEHOLDER", values)
            )
        except Exception as error:  # noqa: BLE001 - report, do not raise
            problems.append(f"{path.name}: helm values are not YAML ({error})")
            continue
        for resource in (rendered or {}).get("resources", []) or []:
            if not isinstance(resource, dict) or resource.get("kind") != "ConfigMap":
                continue
            for key, body in (resource.get("data") or {}).items():
                if not key.endswith(".json"):
                    continue
                checked += 1
                try:
                    _json.loads(body)
                except _json.JSONDecodeError as error:
                    problems.append(
                        f"{path.name}: data.{key} is not valid JSON "
                        f"(line {error.lineno}: {error.msg})"
                    )

    if not checked:
        record(SKIP, "embedded JSON parses", "no .json ConfigMap keys found")
        return
    record(
        FAIL if problems else PASS,
        f"embedded JSON parses ({checked} document(s))",
        "; ".join(problems),
    )


# Tools that write scratch files, and the env var that moves each one. A pod
# with readOnlyRootFilesystem needs every one of these inside its volume.
#
# DVC_SITE_CACHE_DIR is the member that is easy to miss and the reason this
# check exists: dvc/dirs.py falls back to a HARDCODED `/var/tmp/dvc` and never
# consults TMPDIR, HOME or XDG_CACHE_HOME, so setting those three looks
# complete and is not.
SCRATCH_ENV = ("TMPDIR", "HOME", "XDG_CACHE_HOME", "DVC_SITE_CACHE_DIR")


def check_scratch_paths_are_writable() -> None:
    """Every scratch directory is inside a mounted volume, not on the root fs.

    The ingestion worker runs with readOnlyRootFilesystem, so anything writing
    outside its volume fails - and fails LATE. The SQS message is parsed, the
    App token is minted, the batch is downloaded and validated, and only then
    does the first write happen:

      RuntimeError: dvc add ... failed (255): ERROR: unexpected error -
      [Errno 30] Read-only file system: '/var/tmp/dvc'

    Everything before that point looks like a working ingestion, which is why
    three env redirections were in place and the fourth was not noticed.

    Checks that each var in SCRATCH_ENV is set and points under one of the
    pod's own volumeMounts, so adding a tool with its own cache var fails here
    rather than on the next real upload.
    """
    import yaml as _yaml

    path = ROOT / "gitops" / "keda" / "ingestion-scaledjob.yaml"
    if not path.exists():
        record(SKIP, "scratch paths are writable", f"{path.name} is missing")
        return

    doc = yaml_load(path)
    values = _yaml.safe_load(
        re.sub(r"\{\{.*?\}\}", "PLACEHOLDER",
               doc["spec"]["template"]["spec"]["source"]["helm"]["values"])
    )
    job = None
    for resource in values.get("resources", []):
        if isinstance(resource, dict) and resource.get("kind") == "ScaledJob":
            job = resource["spec"]["jobTargetRef"]["template"]["spec"]
    if job is None:
        record(FAIL, "scratch paths are writable", "no ScaledJob pod template found")
        return

    container = job["containers"][0]
    mounts = [m["mountPath"].rstrip("/") for m in container.get("volumeMounts", [])]
    env = {e["name"]: e.get("value") for e in container.get("env", []) if "value" in e}

    problems: list[str] = []
    if not mounts:
        problems.append("the worker has no volumeMounts, so nothing is writable")
    for name in SCRATCH_ENV:
        value = env.get(name)
        if value is None:
            problems.append(f"{name} is not set")
        elif not any(value == m or value.startswith(m + "/") for m in mounts):
            problems.append(
                f"{name}={value} is not under a mounted volume ({', '.join(mounts)})"
            )

    record(
        FAIL if problems else PASS,
        f"scratch paths are writable ({len(SCRATCH_ENV)} vars)",
        "; ".join(problems),
    )


CHECKS = [
    check_deletion_finalizers,
    check_pipeline_compiles,
    check_compile_refuses_without_commit,
    check_workflows_parse,
    check_self_hosted_tools,
    check_ecr_names_agree,
    check_applicationset_destinations,
    check_template_values,
    check_go_template_enabled,
    check_downstream_templates_escaped,
    check_sklearn_matches_serving_runtime,
    check_pins_not_gitignored,
    check_pipeline_modules_exist,
    check_pipeline_flags_accepted,
    check_dockerfile_copies_exist,
    check_image_imports_are_installed,
    check_embedded_json_parses,
    check_scratch_paths_are_writable,
    check_markdown_links,
    check_readme_test_counts,
    check_readme_sync_waves,
    check_no_mutable_tags,
    check_digest_pins,
    check_kubeflow_render,
    check_public_ingress_is_bounded,
    check_logger_store_agrees,
    check_service_accounts_exist,
]


def check_ci_doc_check_count() -> None:
    """.github/CI.md states how many checks this file runs.

    A number in prose about a list in code, which is the shape that always
    drifts: it went 21 -> 22 -> 23 -> 24 in a single afternoon, wrong at three
    of those four points, because adding a check and updating a sentence are
    separate acts of memory.

    Deliberately not comparing against the table of invariants below it in that
    file. Some rows group two checks - markdown links and README counts share
    one - and some describe properties of a single check rather than checks,
    like the two kubeflow render assertions. The honest count is of functions
    in CHECKS, and the header now says "checks" rather than implying a row each.
    """
    doc = ROOT / ".github" / "CI.md"
    if not doc.exists():
        record(SKIP, "CI.md states the right check count", "CI.md is missing")
        return
    stated = re.search(r"`scripts/verify\.py`\s*\|\s*(\d+)\s+checks", doc.read_text())
    if not stated:
        record(FAIL, "CI.md states the right check count",
               "no '`scripts/verify.py` | N checks' cell to compare against")
        return
    actual = len(CHECKS)
    record(
        PASS if int(stated.group(1)) == actual else FAIL,
        "CI.md states the right check count",
        "" if int(stated.group(1)) == actual
        else f"CI.md says {stated.group(1)}, CHECKS has {actual}",
    )

CHECKS.append(check_ci_doc_check_count)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list", action="store_true", help="Print the checks and exit.")
    parser.add_argument("--json", action="store_true", help="Machine-readable output.")
    parser.add_argument(
        "--only", metavar="NAME", action="append",
        help="Run only the checks whose name contains NAME. Repeatable. "
             "Lets a job run the one check its environment can satisfy - the "
             "README test counts need the test requirements, which the fast "
             "verify job does not install.",
    )
    args = parser.parse_args()

    if args.list:
        for check in CHECKS:
            lines = (check.__doc__ or "").strip().splitlines()
            summary = lines[0] if lines else "(no description)"
            print(f"  {check.__name__[6:].replace('_', ' '):42s} {summary}")
        return 0

    try:
        import yaml  # noqa: F401 - every check that parses YAML needs it
    except ImportError:
        print("pyyaml is required: pip install pyyaml", file=sys.stderr)
        return 1

    selected = CHECKS
    if args.only:
        # Accept both `--only a --only b` and `--only a,b`; typing the comma
        # is the natural guess and failing on it teaches nothing.
        names = [
            part.strip().lower().replace("-", " ").replace(" ", "_")
            for value in args.only for part in value.split(",") if part.strip()
        ]
        selected = [c for c in CHECKS if any(n in c.__name__.lower() for n in names)]
        if not selected:
            print(f"--only matched no checks: {args.only}", file=sys.stderr)
            return 1

    for check in selected:
        try:
            check()
        except Exception as error:  # noqa: BLE001 - a check that crashes is a failure
            record(FAIL, check.__name__[6:].replace("_", " "), f"{type(error).__name__}: {error}")

    if args.json:
        print(json.dumps([{"status": s, "check": n, "detail": d} for s, n, d in results], indent=2))
    else:
        width = max(len(name) for _, name, _ in results)
        for status, name, detail in results:
            print(f"  {status:5s}  {name:{width}s}  {detail}".rstrip())

    failures = [r for r in results if r[0] == FAIL]
    skipped = [r for r in results if r[0] == SKIP]
    print()
    print(f"  {len(results) - len(failures) - len(skipped)} passed, "
          f"{len(failures)} failed, {len(skipped)} skipped")
    if failures:
        print("\n  These guard SILENT failures - none of them would announce "
              "themselves at deploy time.", file=sys.stderr)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
