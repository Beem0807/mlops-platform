#!/usr/bin/env python3
"""Can every workload this repository deploys actually be scheduled?

Both of the cluster's node pools are tainted:

    core node group     label app=core      taint app=core:NO_SCHEDULE
    Karpenter NodePool  label app=workload  taint app=workload:NoSchedule

so a pod that tolerates neither is not short of capacity - it is
unschedulable, permanently, and nothing scales to fix it. cluster-autoscaler
would only add another tainted core node, and Karpenter provisions for a
pending pod only if that pod tolerates the NodePool's taint.

The failure is silent in the way that matters: every manifest renders, every
Application syncs, `kubectl get pods` shows Pending with no event about
resources, and the obvious reading is that the cluster is too small.

This cannot live in verify.py - it needs `helm template` against five remote
chart repositories and a `kubectl kustomize` of a remote base, so it needs
network and both binaries. verify.py is meant to run in seconds on a laptop.
Run this after changing a chart version or adding a component:

    python3 scripts/check-schedulable.py <dir-with-pulled-charts>

Charts are expected unpacked in that directory under their chart names, as
`helm pull --untar` leaves them.
"""
import pathlib, re, subprocess, sys, yaml

MLOPS = pathlib.Path('/Users/nabeem/Documents/personal/mlops-platform')
EKS = pathlib.Path('/Users/nabeem/Documents/personal/eks-gitops-platform')
CHARTS = pathlib.Path(sys.argv[1])

TAINTS = [("app", "core"), ("app", "workload")]
WORKLOADS = ("Deployment", "StatefulSet", "DaemonSet", "Job", "CronJob", "ScaledJob", "InferenceService")
FINDINGS: list[str] = []

def tolerates(tols, key, value):
    for t in tols or []:
        if t.get("operator") == "Exists" and t.get("key") in (None, key):
            return True
        if t.get("key") == key and t.get("value") == value:
            return True
    return False

def report(source, docs):
    for d in docs:
        if not d or d.get("kind") not in WORKLOADS:
            continue
        spec = d.get("spec", {})
        pod = (spec.get("template") or {}).get("spec")
        if pod is None:                                    # ScaledJob / InferenceService
            pod = (((spec.get("jobTargetRef") or {}).get("template") or {}).get("spec")
                   or ((spec.get("predictor") or {})))
        if not isinstance(pod, dict):
            continue
        tols = pod.get("tolerations")
        ns = pod.get("nodeSelector") or {}
        landable = any(tolerates(tols, k, v) for k, v in TAINTS)
        flag = "  " if landable else "!!"
        print(f"{flag} {source:38} {d['kind']}/{d['metadata']['name']:36} "
              f"nodeSelector={ns.get('app', '-'):9} tolerates={'yes' if landable else 'NO'}")
        if not landable:
            FINDINGS.append(f"{source} {d['kind']}/{d['metadata']['name']}")

for appset, chart in [
    ("cert-manager/cert-manager.yaml", "cert-manager"),
    ("kserve/kserve.yaml", "kserve-resources"),
    ("mlflow/mlflow.yaml", "mlflow"),
]:
    spec = yaml.safe_load((MLOPS / "gitops" / appset).read_text())
    v = (spec["spec"]["template"]["spec"]["source"].get("helm") or {}).get("values", "")
    v = re.sub(r"\{\{\s*`(.*?)`\s*\}\}", r"\1", v)
    v = re.sub(r"\{\{[^}]*\}\}", "placeholder", v)
    vf = CHARTS / f"sweep-{chart}.yaml"; vf.write_text(v)
    out = subprocess.run(["helm", "template", chart, str(CHARTS / chart), "-n", "mlops-system",
                          "--values", str(vf)], capture_output=True, text=True)
    report(appset, list(yaml.safe_load_all(out.stdout)))

for appset in sorted((MLOPS / "gitops").rglob("*.yaml")):
    text = appset.read_text()
    if "kind: ApplicationSet" not in text:
        continue
    spec = yaml.safe_load(text)
    src = spec["spec"]["template"]["spec"]["source"]
    if "path" not in src:
        continue
    repo = MLOPS if "mlops-platform" in src["repoURL"] else EKS
    target = repo / src["path"]
    name = appset.relative_to(MLOPS / "gitops").as_posix()
    if (target / "kustomization.yaml").exists():
        out = subprocess.run(["kubectl", "kustomize", str(target)], capture_output=True, text=True)
    else:
        v = (src.get("helm") or {}).get("values", "")
        v = re.sub(r"\{\{\s*`(.*?)`\s*\}\}", r"\1", v)
        v = re.sub(r"\{\{[^}]*\}\}", "placeholder", v)
        vf = CHARTS / f"sweep-{name.replace('/', '_')}"; vf.write_text(v)
        out = subprocess.run(["helm", "template", "x", str(target), "-n", "mlops-system",
                              "--values", str(vf)], capture_output=True, text=True)
    report(name, list(yaml.safe_load_all(out.stdout)))

print()
if FINDINGS:
    print(f"  {len(FINDINGS)} workload(s) tolerate neither taint and will stay Pending:")
    for f in FINDINGS:
        print(f"    {f}")
    raise SystemExit(1)
print("  every workload tolerates a node pool")
