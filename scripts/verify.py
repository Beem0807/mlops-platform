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
import json
import os
import re
import shutil
import subprocess
import sys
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
    wrong = []
    for path in sorted((ROOT / "tests").glob("test_*.py")):
        done = subprocess.run(
            [sys.executable, "-m", "pytest", str(path), "--collect-only", "-q"],
            cwd=ROOT, capture_output=True, text=True, check=False,
        )
        found = re.search(r"^(\d+) test", done.stdout, re.M)
        actual = found.group(1) if found else "?"
        if claimed.get(path.name) != actual:
            wrong.append(f"{path.name}: README={claimed.get(path.name)} actual={actual}")
    record(FAIL if wrong else PASS, f"README test counts ({len(claimed)} listed)", "; ".join(wrong))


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
    ("no static AWS credentials", lambda t: not re.search(r"(?i)(aws_access_key_id|secretkey|accesskey):", t),
     "a long-lived key would end up in the cluster"),
    ("Argo useSDKCreds", lambda t: "useSDKCreds" in t and "true" in t,
     "the workflow controller could not assume the role"),
    ("IRSA role annotations present", lambda t: t.count("eks.amazonaws.com/role-arn") >= 3,
     "steps would fail on artifact upload with a 403"),
    ("NetworkPolicies present", lambda t: t.count("kind: NetworkPolicy") >= 1,
     "the namespace would be open"),
]


def check_kubeflow_render() -> None:
    """A kustomize patch whose target matches nothing is SILENTLY IGNORED.

    `kustomize build` succeeding proves only that the patched objects still
    exist - never that the result is still correct. So the rendered output is
    checked for the properties the patches are meant to produce. Run on every
    KFP version bump; see docs/compatibility.md.
    """
    if not shutil.which("kustomize"):
        record(SKIP, "kubeflow overlay renders correctly", "kustomize not installed")
        return
    done = subprocess.run(
        ["kustomize", "build", "--enable-helm", str(ROOT / "kustomize" / "kubeflow")],
        capture_output=True, text=True, check=False,
    )
    if done.returncode != 0:
        record(FAIL, "kubeflow overlay renders", (done.stderr or "").strip().splitlines()[-1:][0] if done.stderr.strip() else "non-zero exit")
        return
    rendered = done.stdout
    failed = [f"{name} ({why})" for name, test, why in KUBEFLOW_RENDER_PROPERTIES if not test(rendered)]
    record(FAIL if failed else PASS, "kubeflow overlay renders correctly", "; ".join(failed))


CHECKS = [
    check_pipeline_compiles,
    check_compile_refuses_without_commit,
    check_workflows_parse,
    check_applicationset_destinations,
    check_template_values,
    check_go_template_enabled,
    check_downstream_templates_escaped,
    check_pins_not_gitignored,
    check_pipeline_modules_exist,
    check_dockerfile_copies_exist,
    check_markdown_links,
    check_readme_test_counts,
    check_readme_sync_waves,
    check_no_mutable_tags,
    check_digest_pins,
    check_kubeflow_render,
]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list", action="store_true", help="Print the checks and exit.")
    parser.add_argument("--json", action="store_true", help="Machine-readable output.")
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

    for check in CHECKS:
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
