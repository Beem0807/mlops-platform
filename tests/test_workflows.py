"""What starts a training run, and what deliberately does not.

Only a NEW DATASET warrants spending a training run automatically. Everything
else - a DAG edit, a workflow fix, a rebuilt image - is a decision someone
makes by dispatching.

These assertions exist because the trigger list is the kind of thing that gets
widened back out of helpfulness. Each path added to it is a full pipeline run
per commit, and the expensive cases are not obvious from reading the YAML.
"""

from __future__ import annotations

import fnmatch
import sys
from pathlib import Path

import pytest

yaml = pytest.importorskip("yaml")

ROOT = Path(__file__).resolve().parents[1]
POINTER = "applications/fraud-detection/data/raw/creditcard.csv.dvc"


def workflow(name: str) -> dict:
    return yaml.safe_load((ROOT / ".github/workflows" / name).read_text())


def push_paths(name: str) -> list[str]:
    # `on:` parses as the boolean True in YAML 1.1, which PyYAML implements.
    return workflow(name)[True]["push"]["paths"]


def compile_spec(git_sha="a" * 40, dataset_md5="b" * 32):
    """Compile the real pipeline and return the parsed spec.

    Compiled in a subprocess with an explicit environment, because the module
    reads GIT_SHA and DEFAULT_DATASET_MD5 at import time - importing it in
    process would cache whatever the first test set.
    """
    import os
    import subprocess
    import tempfile

    env = {
        k: v for k, v in os.environ.items()
        if k not in ("GIT_SHA", "DEFAULT_DATASET_MD5")
    }
    if git_sha is not None:
        env["GIT_SHA"] = git_sha
    else:
        # Compiling without a commit is refused outright; the opt-out exists
        # for syntax checks and for tests of exactly that case.
        env["ALLOW_UNKNOWN_LINEAGE"] = "1"
    if dataset_md5 is not None:
        env["DEFAULT_DATASET_MD5"] = dataset_md5
    env["PIPELINE_IMAGE"] = "registry/img@sha256:" + "0" * 64

    with tempfile.TemporaryDirectory() as tmp:
        out = os.path.join(tmp, "spec.yaml")
        env["PIPELINE_OUT"] = out
        subprocess.run(
            [sys.executable, str(ROOT / "pipelines/fraud_detection.py")],
            cwd=ROOT, env=env, check=True, capture_output=True,
        )
        return yaml.safe_load(open(out))


def matches(pattern: str, path: str) -> bool:
    """Approximate GitHub's path filter closely enough to compare sets."""
    if pattern.endswith("/**"):
        return path.startswith(pattern[: -len("**")])
    return fnmatch.fnmatch(path, pattern)


class TestOnlyDataTriggersTraining:
    def test_the_dataset_pointer_is_the_only_push_trigger(self):
        assert push_paths("train.yml") == [
            "applications/fraud-detection/data/raw/*.dvc"
        ]

    def test_the_committed_pointer_matches_it(self):
        # A trigger that does not match the real file would mean no run ever
        # starts, and nothing else would report that.
        assert any(matches(p, POINTER) for p in push_paths("train.yml"))

    def test_a_dag_change_does_not_trigger_training(self):
        # Editing the DAG produces no new thing to learn: identical data gives
        # an identical model. It used to trigger, and a cosmetic edit then cost
        # a full dataset download plus a failed publish-model.
        assert not any(
            matches(p, "pipelines/fraud_detection.py") for p in push_paths("train.yml")
        )

    def test_a_workflow_change_does_not_trigger_training(self):
        assert not any(
            matches(p, ".github/workflows/train.yml") for p in push_paths("train.yml")
        )

    def test_training_code_does_not_trigger_training(self):
        # It triggers a BUILD. Retraining on the new image is a separate
        # decision - see docs/running-the-pipeline.md.
        assert not any(
            matches(p, "applications/fraud-detection/src/training/train.py")
            for p in push_paths("train.yml")
        )

    def test_it_is_still_dispatchable(self):
        # Narrowing the automatic trigger is only reasonable because the manual
        # one resolves everything itself.
        assert "workflow_dispatch" in workflow("train.yml")[True]


class TestThePinCommitCannotRetrain:
    """The digest pin must not start a training run.

    This was previously true only because `build-images.yml` pushes with the
    default GITHUB_TOKEN, and GitHub does not start workflow runs from those -
    a correct but fragile guarantee, resting on platform behaviour rather than
    on anything in this repository. Now the pin files simply are not trigger
    paths, so the property holds regardless.
    """

    @pytest.mark.parametrize(
        "pin_file", ["pipelines/image.txt", "pipelines/image-source-sha.txt"]
    )
    def test_pin_files_are_not_training_triggers(self, pin_file):
        assert not any(matches(p, pin_file) for p in push_paths("train.yml"))

    def test_the_pin_paths_are_the_ones_pin_images_writes(self):
        # If pin-images.py moved its output, the assertion above would pass
        # while testing nothing.
        import importlib.util

        spec = importlib.util.spec_from_file_location(
            "pin_images", ROOT / "scripts/pin-images.py"
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        assert module.TARGETS["pipeline"] == ["pipelines/image.txt"]
        assert module.SOURCE_SHA_FILE == "pipelines/image-source-sha.txt"


class TestPipelineRegistration:
    """A DAG change registers a pipeline version; it does not train.

    The split is the point: updating how the steps are wired is cheap and
    worth doing on every commit, while spending a training run is not.
    """

    def test_a_dag_change_triggers_registration(self):
        assert any(
            matches(p, "pipelines/fraud_detection.py")
            for p in push_paths("pipeline.yml")
        )

    def test_a_dag_change_does_not_trigger_training(self):
        assert not any(
            matches(p, "pipelines/fraud_detection.py") for p in push_paths("train.yml")
        )

    def test_registration_submits_no_run(self):
        # The whole distinction. Registering must stay cheap; submitting a run
        # here would make it as expensive as the behaviour it replaced.
        #
        # submit-run.py IS invoked, but only as `--print-dataset-md5`, to read
        # the pointer for the registered defaults. Every invocation must carry
        # that flag - a bare one would submit.
        text = (ROOT / ".github/workflows/pipeline.yml").read_text()
        assert "upload-pipeline.py" in text
        for line in text.splitlines():
            if "submit-run.py" in line:
                assert "--print-dataset-md5" in line, line.strip()

    def test_registration_does_not_pass_an_endpoint_to_submit_run(self):
        # The flag that would turn the md5 read into a submission.
        text = (ROOT / ".github/workflows/pipeline.yml").read_text()
        for line in text.splitlines():
            if "submit-run.py" in line:
                assert "--endpoint" not in line, line.strip()

    @pytest.mark.parametrize(
        "pin_file", ["pipelines/image.txt", "pipelines/image-source-sha.txt"]
    )
    def test_the_pin_files_do_not_trigger_registration(self, pin_file):
        # They live under pipelines/ but are written by build-images.yml, which
        # re-registers itself with the new digest already in hand. A
        # `pipelines/**` glob here would duplicate that - and be dead anyway,
        # since the pin commit is pushed with GITHUB_TOKEN.
        assert not any(matches(p, pin_file) for p in push_paths("pipeline.yml"))

    def test_a_rebuild_re_registers(self):
        # Otherwise the newest registered version keeps naming the previous
        # image, and a UI-created run silently gets the old one.
        workflow_text = (ROOT / ".github/workflows/build-images.yml").read_text()
        assert "upload-pipeline.py" in workflow_text

    def test_only_a_PIPELINE_rebuild_re_registers(self):
        """The compiled spec names the pipeline image and nothing else.

        The ingestion and monitoring digests go into gitops manifests, which
        ArgoCD reads - the KFP spec never mentions them. Re-registering because
        the drift exporter was rebuilt would add a pipeline version identical
        to the previous one, so the version list would stop meaning anything.

        Grepping for upload-pipeline.py is not enough: the condition is what
        makes this true, and deleting it would leave that grep passing.
        """
        for step in workflow("build-images.yml")["jobs"]["build"]["steps"]:
            if "egister" in step.get("name", ""):
                condition = step.get("if", "")
                assert "steps.pipeline.outputs.digest" in condition, condition
                assert "ingestion" not in condition
                assert "monitoring" not in condition
                return
        raise AssertionError("no re-registration step in build-images.yml")

    @pytest.mark.parametrize(
        "exclusive_path,rebuilds",
        [
            ("applications/fraud-detection/src/training/train.py", {"pipeline"}),
            ("applications/fraud-detection/src/ingestion/worker.py", {"ingestion"}),
            ("applications/fraud-detection/src/monitoring/drift.py", {"monitoring"}),
            # Shared by all three, so it is the one case where a non-training
            # change does re-register - correctly, since the pipeline image
            # genuinely changed.
            ("applications/fraud-detection/src/common/schema.py",
             {"pipeline", "ingestion", "monitoring"}),
        ],
    )
    def test_which_images_a_change_rebuilds(self, exclusive_path, rebuilds):
        import importlib.util

        spec = importlib.util.spec_from_file_location(
            "pin_images", ROOT / "scripts/pin-images.py"
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

        hit = {
            image
            for image, paths in module.IMAGE_INPUTS.items()
            if any(exclusive_path.startswith(p) or exclusive_path == p for p in paths)
        }
        assert hit == rebuilds, exclusive_path

    def test_the_spec_never_mentions_the_other_two_images(self):
        # If it did, a monitoring or ingestion rebuild would have to
        # re-register, and the gating above would be wrong.
        spec = compile_spec()
        images = {
            ex["container"]["image"]
            for ex in spec["deploymentSpec"]["executors"].values()
        }
        assert len(images) == 1, images
        assert "ingestion" not in images.pop().rsplit("/", 1)[-1]

    def test_registration_requires_a_digest_pinned_image(self):
        text = (ROOT / ".github/workflows/pipeline.yml").read_text()
        assert "--print pipeline" in text
        assert "@sha256:" in text


class TestRegistrationOrdering:
    """Registration happens before the submit, and cannot fail the job.

    If the submit fails, the Kubeflow UI is where someone retries by hand - so
    that is precisely when the registered version must already carry the
    current dataset. Registering afterwards would leave the fallback stale at
    the only moment it matters.
    """

    @staticmethod
    def step_names(name: str, job: str) -> list[str]:
        return [
            s.get("name", s.get("uses", ""))
            for s in workflow(name)["jobs"][job]["steps"]
        ]

    def test_training_registers_before_submitting(self):
        names = self.step_names("train.yml", "submit")
        assert names.index("Register the pipeline version") < names.index(
            "Submit the run"
        )

    def test_registration_runs_after_the_image_currency_check(self):
        # Otherwise a version pairing the new dataset with a stale image gets
        # registered, and the UI would offer it.
        names = self.step_names("train.yml", "submit")
        assert names.index("Check the pinned image contains this commit's code") < (
            names.index("Register the pipeline version")
        )

    def test_a_registration_failure_cannot_fail_training(self):
        for step in workflow("train.yml")["jobs"]["submit"]["steps"]:
            if step.get("name") == "Register the pipeline version":
                assert step.get("continue-on-error") is True
                return
        raise AssertionError("no registration step in train.yml")

    def test_a_registration_failure_cannot_block_the_digest_pin(self):
        # An image pushed to ECR but pinned nowhere is referenced by nothing.
        steps = workflow("build-images.yml")["jobs"]["build"]["steps"]
        names = [s.get("name", "") for s in steps]
        register = names.index("Re-register the pipeline on the new image")
        assert register < names.index("Commit the pins")
        assert steps[register].get("continue-on-error") is True

    def test_the_compile_injects_the_commit_and_the_dataset(self):
        # GIT_SHA is baked in as a literal; DEFAULT_DATASET_MD5 becomes a
        # parameter default. Without them the spec carries `unknown` for both
        # and every gate refuses it.
        text = (ROOT / ".github/workflows/train.yml").read_text()
        assert "GIT_SHA" in text
        assert "DEFAULT_DATASET_MD5" in text

    def test_training_compiles_only_once(self):
        # Two compiles would be two specs that could differ; the registered
        # version and the submitted run must be the same artifact.
        text = (ROOT / ".github/workflows/train.yml").read_text()
        assert text.count("python3 pipelines/fraud_detection.py") == 1


class TestTheTwoWorkflowsDoNotRace:
    def test_no_path_starts_both_workflows(self):
        # A commit matching both would start a build and a training run at
        # once, and the training run would fail its image-currency guard
        # because the only image available is the pre-change one.
        probes = [
            POINTER,
            "pipelines/fraud_detection.py",
            "applications/fraud-detection/src/training/train.py",
            "applications/fraud-detection/src/common/schema.py",
            "applications/fraud-detection/docker/pipeline.Dockerfile",
            "applications/fraud-detection/requirements/common.txt",
        ]
        for probe in probes:
            in_train = any(matches(p, probe) for p in push_paths("train.yml"))
            in_build = any(matches(p, probe) for p in push_paths("build-images.yml"))
            assert not (in_train and in_build), probe

    def test_registration_and_training_never_fire_together(self):
        # A commit starting both would register a version and train it before
        # the registration finished - and the training run would not use the
        # registered version anyway, since train.yml submits inline.
        for probe in [POINTER, "pipelines/fraud_detection.py"]:
            in_train = any(matches(p, probe) for p in push_paths("train.yml"))
            in_register = any(matches(p, probe) for p in push_paths("pipeline.yml"))
            assert not (in_train and in_register), probe

    def test_training_runs_are_serialised(self):
        # Two concurrent runs would register two versions from different
        # datasets seconds apart, leaving the InferenceService pin ambiguous.
        concurrency = workflow("train.yml")["concurrency"]
        assert concurrency["cancel-in-progress"] is False

    def test_the_working_jobs_use_self_hosted_runners(self):
        """The KFP API and the BuildKit sidecar are both in-cluster.

        Only jobs that run steps are checked. Each of these workflows also has
        a `gate` job, which is a `uses:` call to validate.yml and therefore
        carries no `runs-on` of its own - the next test is about where that one
        runs, and the answer is the opposite.
        """
        for name in ("train.yml", "build-images.yml", "pipeline.yml"):
            jobs = workflow(name)["jobs"]
            doers = {n: j for n, j in jobs.items() if "uses" not in j}
            assert doers, f"{name} has no job that runs steps"
            for job_name, job in doers.items():
                assert job.get("runs-on") == "platform-runners", f"{name}:{job_name}"

    def test_the_heavy_workflows_are_gated_on_validation(self):
        """Nothing builds, registers or trains before the checks pass.

        Before this edge existed all four workflows were independent `on: push`
        triggers racing each other, so a commit that failed a repo invariant
        still built an image, pushed it to ECR and committed the digest pin -
        which is the pin train.yml then resolves. The red X appeared beside a
        green build rather than instead of it.
        """
        for name in ("train.yml", "build-images.yml", "pipeline.yml"):
            jobs = workflow(name)["jobs"]
            gates = {n for n, j in jobs.items() if "uses" in j}
            assert gates, f"{name} has no gate job"
            for gate in gates:
                assert jobs[gate]["uses"].endswith("validate.yml"), f"{name}:{gate}"
            for job_name, job in jobs.items():
                if job_name in gates:
                    continue
                needs = job.get("needs")
                needs = [needs] if isinstance(needs, str) else (needs or [])
                assert gates & set(needs), (
                    f"{name}:{job_name} does not need the gate, so it runs "
                    "whether validation passed or not"
                )

    def test_the_gate_does_not_depend_on_the_cluster(self):
        """validate.yml must stay on GitHub-hosted runners.

        If the gate ran on `platform-runners`, a broken ARC deployment would
        block build-images.yml - which is how the fix for a broken ARC
        deployment ships. The gate has to work when the cluster does not.
        """
        for job_name, job in workflow("validate.yml")["jobs"].items():
            assert job["runs-on"] == "ubuntu-latest", job_name

    def test_the_gate_carries_no_concurrency_of_its_own(self):
        """Cancellation belongs to the caller.

        ci.yml cancels superseded runs of itself. Were that block inherited by
        validate.yml, two runs in the same group - a standalone ci.yml run and
        a caller's gate - would cancel each other, and a cancelled gate FAILS
        the job that needed it.
        """
        assert "concurrency" not in workflow("validate.yml")

    def test_validation_still_runs_on_pull_requests(self):
        """Which is why ci.yml exists at all now that validate.yml holds the jobs.

        validate.yml is `workflow_call` only, and the three gated workflows are
        pushes to main with path filters. Without ci.yml a pull request would
        get no checks, and so would any push touching only gitops/, kustomize/,
        docs/ or scripts/ - which is where most of the invariants live.
        """
        triggers = workflow("ci.yml")[True]
        assert "pull_request" in triggers
        assert "main" in triggers["push"]["branches"]

        called = workflow("validate.yml")[True]
        assert set(called) == {"workflow_call"}, (
            "validate.yml gained a trigger of its own; ci.yml's concurrency no "
            "longer protects a caller's gate from cancellation"
        )


class TestIdentityIsCompiledInNotParameterised:
    """Compile time fixes WHAT RUNS; parameters supply WHAT IT RUNS ON.

    The image always worked that way. `git_sha` was the exception - a pipeline
    parameter, so an editable text box in the Kubeflow form for the one tag
    whose entire purpose is being trustworthy. Anyone could tag a model with
    any commit, and for CI it was redundant anyway: train.yml compiles and
    submits in one job from one GITHUB_SHA.

    The dataset stays a parameter, because varying it is a real use case.
    """

    def test_the_commit_is_not_a_pipeline_parameter(self):
        params = compile_spec()["root"]["inputDefinitions"]["parameters"]
        assert "git_sha" not in params

    def test_the_image_is_not_a_pipeline_parameter_either(self):
        params = compile_spec()["root"]["inputDefinitions"]["parameters"]
        assert not [k for k in params if "image" in k.lower()]

    def test_the_dataset_remains_a_parameter(self):
        # Not identity - an input. A single registered version must be able to
        # train a different dataset.
        params = compile_spec()["root"]["inputDefinitions"]["parameters"]
        assert "dataset_md5" in params

    def test_every_editable_parameter_is_genuinely_an_input(self):
        # Four fields, and each one is something a run legitimately varies.
        # Anything else in this set is identity or configuration leaking into
        # a text box.
        params = compile_spec()["root"]["inputDefinitions"]["parameters"]
        assert set(params) == {"dataset_md5", "n_estimators", "max_depth", "seed"}

    def test_the_tracking_server_is_not_a_pipeline_parameter(self):
        # Infrastructure configuration, not an input. Pipeline pods have no
        # default-deny egress, so an editable field here let a UI-created run
        # point training at any reachable URL.
        params = compile_spec()["root"]["inputDefinitions"]["parameters"]
        assert "tracking_uri" not in params

    def test_the_tracking_server_is_a_literal_in_both_steps_that_use_it(self):
        spec = compile_spec()
        for step in ("exec-train-model", "exec-publish-model"):
            args = spec["deploymentSpec"]["executors"][step]["container"]["args"]
            value = args[args.index("--mlflow-tracking-uri") + 1]
            assert "{{" not in value, f"{step} takes it as a template"
            assert value.startswith("http://"), step

    def test_the_tracking_uri_matches_the_deployed_mlflow(self):
        """The host is derived, not invented - so it can be checked.

        releaseName names the Service (the `name: mlflow` nearby in that file
        is the ServiceAccount), the Application's destination gives the
        namespace, and the chart's service.port gives the port. Renaming the
        release would otherwise break training silently.
        """
        import re
        from urllib.parse import urlparse

        text = (ROOT / "gitops/mlflow/mlflow.yaml").read_text()
        release = re.search(r"releaseName:\s*(\S+)", text).group(1)
        namespace = re.findall(r"namespace:\s*(\S+)", text)[-1]
        port = re.search(r"service:\s*\n\s*type:\s*\S+\s*\n\s*port:\s*(\d+)", text).group(1)

        spec = compile_spec()
        args = spec["deploymentSpec"]["executors"]["exec-train-model"]["container"]["args"]
        parsed = urlparse(args[args.index("--mlflow-tracking-uri") + 1])

        assert parsed.hostname == f"{release}.{namespace}.svc.cluster.local"
        assert parsed.port == int(port)

    def test_the_commit_is_a_literal_in_the_train_step(self):
        spec = compile_spec(git_sha="f" * 40)
        args = spec["deploymentSpec"]["executors"]["exec-train-model"]["container"]["args"]
        value = args[args.index("--git-sha") + 1]
        assert value == "f" * 40
        assert "{{" not in value, "a template would be runtime-substitutable"

    def test_an_unset_commit_is_unknown_not_blank(self):
        # Reachable only via ALLOW_UNKNOWN_LINEAGE, since compiling without a
        # commit is otherwise refused. Blank would slip past a `== "unknown"`
        # test; every gate compares against that literal string.
        spec = compile_spec(git_sha=None)
        args = spec["deploymentSpec"]["executors"]["exec-train-model"]["container"]["args"]
        assert args[args.index("--git-sha") + 1] == "unknown"

    def test_the_dataset_default_is_injected(self):
        md5 = "e90efcb83d69faf99fcab8b0255024de"
        params = compile_spec(dataset_md5=md5)["root"]["inputDefinitions"]["parameters"]
        assert params["dataset_md5"]["defaultValue"] == md5

    def test_an_unset_dataset_default_is_unknown(self):
        params = compile_spec(dataset_md5=None)["root"]["inputDefinitions"]["parameters"]
        assert params["dataset_md5"]["defaultValue"] == "unknown"

    def test_the_pipeline_reads_both_from_the_environment(self):
        text = (ROOT / "pipelines/fraud_detection.py").read_text()
        assert 'os.environ.get("GIT_SHA")' in text
        assert 'os.environ.get("DEFAULT_DATASET_MD5")' in text

    def test_all_three_workflows_set_both(self):
        for name in ("train.yml", "pipeline.yml", "build-images.yml"):
            text = (ROOT / ".github/workflows" / name).read_text()
            assert "GIT_SHA" in text, name
            assert "DEFAULT_DATASET_MD5" in text, name

    def test_no_workflow_still_uses_the_old_variable(self):
        # DEFAULT_GIT_SHA would now be silently ignored by the compile, and the
        # spec would carry `unknown`.
        for name in ("train.yml", "pipeline.yml", "build-images.yml"):
            text = (ROOT / ".github/workflows" / name).read_text()
            assert "DEFAULT_GIT_SHA" not in text, name


class TestTheCompileTimeGate:
    """A spec with no commit is never produced, let alone run.

    Four gates refuse an unknown commit. Three of them are cheap but late:
    upload-pipeline.py and submit-run.py act before anything runs, and train.py
    refuses in under a second - but train-model is the FOURTH pipeline step, so
    reaching it means fetch-dataset already pulled the dataset and validate and
    preprocess already ran. Refusing at compile means no spec, no version, no
    run, no pod.
    """

    @staticmethod
    def compile_attempt(env_extra):
        import os
        import subprocess
        import tempfile

        env = {
            k: v for k, v in os.environ.items()
            if k not in ("GIT_SHA", "ALLOW_UNKNOWN_LINEAGE", "DEFAULT_DATASET_MD5")
        }
        env["PIPELINE_IMAGE"] = "registry/img@sha256:" + "0" * 64
        env.update(env_extra)
        with tempfile.TemporaryDirectory() as tmp:
            env["PIPELINE_OUT"] = os.path.join(tmp, "spec.yaml")
            done = subprocess.run(
                [sys.executable, str(ROOT / "pipelines/fraud_detection.py")],
                cwd=ROOT, env=env, capture_output=True, text=True,
            )
            produced = os.path.exists(env["PIPELINE_OUT"])
        return done, produced

    def test_compiling_without_a_commit_is_refused(self):
        done, produced = self.compile_attempt({})
        assert done.returncode != 0
        assert not produced, "a spec was written despite the refusal"

    def test_the_refusal_explains_the_cost_it_avoids(self):
        # An error that states a rule without the reason just moves the problem
        # to whoever reads the log.
        done, _ = self.compile_attempt({})
        assert "GIT_SHA" in done.stderr
        assert "--print-git-sha" in done.stderr
        assert "ALLOW_UNKNOWN_LINEAGE" in done.stderr

    def test_a_real_commit_compiles(self):
        done, produced = self.compile_attempt({"GIT_SHA": "a" * 40})
        assert done.returncode == 0
        assert produced

    def test_the_opt_out_allows_a_syntax_check(self):
        # Compiling has to stay possible without a repository - that is how the
        # DAG gets checked locally.
        done, produced = self.compile_attempt({"ALLOW_UNKNOWN_LINEAGE": "1"})
        assert done.returncode == 0
        assert produced

    def test_the_opt_out_cannot_leak_into_a_run(self):
        # The spec it produces still carries `unknown`, which upload-pipeline.py
        # and submit-run.py both refuse. The opt-out buys a syntax check and
        # nothing else.
        spec = compile_spec(git_sha=None)
        args = spec["deploymentSpec"]["executors"]["exec-train-model"]["container"]["args"]
        assert args[args.index("--git-sha") + 1] == "unknown"

    def test_every_workflow_sets_a_commit_so_none_needs_the_opt_out(self):
        for name in ("train.yml", "pipeline.yml", "build-images.yml"):
            text = (ROOT / ".github/workflows" / name).read_text()
            assert "GIT_SHA" in text, name
            assert "ALLOW_UNKNOWN_LINEAGE" not in text, name
