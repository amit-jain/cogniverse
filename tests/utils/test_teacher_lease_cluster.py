"""The teacher lease against the cogniverse-e2e cluster.

Each test drives a teacher run itself, so the module owns the lease
(``owns_lease``): the session does not lease the teacher for it, and it runs
before any test that would. The run is the module's own stand-in of the
chart's on-demand teacher run (``tests/utils/teacher_lease_stand_in.py``):
stub deployments under the module's own template and teacher mutex, so the
tests hold whatever the cluster's teacher mode and touch no serving pod.
"""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import pytest

from cogniverse_foundation.inference_specs import get_inference_service_spec
from tests.e2e.cron_guard import (
    SESSION_TRIGGER_HOLD_SECONDS,
    hold_quality_triggers,
    new_session_token,
    release_quality_triggers,
    restore_cronworkflows,
    session_trigger_holder,
    suspend_cronworkflows_for_session,
)
from tests.utils.teacher_lease import (
    DONE_PHASES,
    LEASE_LABEL,
    RUNNER_TEMPLATE,
    Kubectl,
    MutexClaim,
    TeacherLease,
    TeacherLeaseError,
    TeacherLeaseRefused,
    TeacherRunPlan,
    declares_teacher_run,
    end_workflow,
    mutex_claims,
    runs_claiming_mutex,
    teacher_completion,
    teacher_run_plan,
)
from tests.utils.teacher_lease_stand_in import StandIn, teacher_stand_in

pytestmark = [pytest.mark.requires_teacher_model(owns_lease=True)]

TEACHER = get_inference_service_spec("vllm_llm_teacher")
_CLAIM_TIMEOUT_S = 60.0
# The longest run that claims the teacher mutex, which may be in flight when
# the module holds new ones back: the agent-optimization cron's, measured
# 2828 s on the e2e cluster (HEAVY_TIMEOUT_S in the heavy cron e2e); x1.25.
_IN_FLIGHT_RUN_TIMEOUT_S = 3540.0


@pytest.fixture(scope="module")
def kubectl() -> Kubectl:
    return Kubectl()


@pytest.fixture(scope="module")
def stand_in(kubectl) -> StandIn:
    with teacher_stand_in(kubectl, teacher_model=TEACHER.model_id) as created:
        yield created


@pytest.fixture(scope="module")
def plan(stand_in) -> TeacherRunPlan:
    return stand_in.plan


def _lease(stand_in: StandIn, kubectl: Kubectl, **kwargs) -> TeacherLease:
    return TeacherLease(
        kubectl=kubectl,
        template_name=stand_in.template_name,
        teacher_url=stand_in.teacher_url,
        **kwargs,
    )


@pytest.fixture(scope="module")
def serving_pause(kubectl, plan):
    """Read the recorded serving pause from the cluster's config store."""
    from cogniverse_core.query.serving_pause import current_serving_pause
    from cogniverse_foundation.config.utils import create_default_config_manager

    env = dict(plan.make_room[0][0].env)
    port = TeacherLease(kubectl=kubectl).host_port(
        env["BACKEND_URL"].split("://", 1)[1], int(env["BACKEND_PORT"])
    )
    with pytest.MonkeyPatch.context() as patched:
        patched.setenv("BACKEND_URL", "http://127.0.0.1")
        patched.setenv("BACKEND_PORT", str(port))
        patched.chdir(Path(__file__).resolve().parents[2])
        yield lambda: current_serving_pause(create_default_config_manager().store)


def _real_runs_in_flight(kubectl: Kubectl, serving_pause) -> list[str]:
    """Runs of the cluster's own runner that claim its teacher mutex, and the
    run a recorded serving pause names: the pause record is the cluster's
    one, so the stand-in waits for any real run that holds it."""
    runs = []
    deployed = kubectl.json("get", "workflowtemplate", RUNNER_TEMPLATE)
    if declares_teacher_run(deployed):
        runs += runs_claiming_mutex(
            kubectl.json("get", "workflows")["items"],
            kubectl.json("get", "workflowtemplates")["items"],
            teacher_run_plan(deployed).mutex,
        )
    pause = serving_pause()
    if pause is not None:
        runs.append(pause.run)
    return runs


@pytest.fixture(scope="module", autouse=True)
def scheduled_runs_held(kubectl, plan, serving_pause):
    """The CronWorkflows (the serving-pause reaper among them) and the quality
    monitor's triggers that start optimization runs are held while the module
    runs, and a real run started before that ends first: the serving pause it
    records is the one the stand-in's run records too. Inside an e2e session
    the session already holds them."""
    token = new_session_token()
    holder = session_trigger_holder(token)
    suspended = suspend_cronworkflows_for_session(token)
    try:
        assert suspended.failures == ()
        hold_quality_triggers(holder, SESSION_TRIGGER_HOLD_SECONDS)
        deadline = time.monotonic() + _IN_FLIGHT_RUN_TIMEOUT_S
        while (
            runs := _real_runs_in_flight(kubectl, serving_pause)
        ) and time.monotonic() < deadline:
            time.sleep(5)
        assert (runs, _claiming_runs(kubectl, plan), _claims(kubectl, plan)) == (
            [],
            [],
            [],
        )
        yield
    finally:
        restored = restore_cronworkflows(suspended.restore_names)
        release_quality_triggers(holder)
        assert (restored.restored_names, restored.failures) == (
            suspended.restore_names,
            (),
        )


def _deployments(kubectl: Kubectl, plan: TeacherRunPlan) -> dict[str, dict]:
    names = [plan.teacher.deployment, *(s.deployment for s in plan.paused)]
    return {name: kubectl.json("get", "deployment", name) for name in names}


def _replicas_and_generation(deployments: dict[str, dict]) -> dict[str, tuple]:
    return {
        name: (d["spec"]["replicas"], d["metadata"]["generation"])
        for name, d in deployments.items()
    }


def _pods(kubectl: Kubectl, deployment: dict) -> list[str]:
    selector = ",".join(
        f"{k}={v}" for k, v in deployment["spec"]["selector"]["matchLabels"].items()
    )
    pods = kubectl.json("get", "pods", "-l", selector)["items"]
    return sorted(p["metadata"]["name"] for p in pods)


def _claims(kubectl: Kubectl, plan: TeacherRunPlan) -> list[MutexClaim]:
    return mutex_claims(
        kubectl.json("get", "workflows")["items"], plan.namespace, plan.mutex
    )


def _claiming_runs(kubectl: Kubectl, plan: TeacherRunPlan) -> list[str]:
    return runs_claiming_mutex(
        kubectl.json("get", "workflows")["items"],
        kubectl.json("get", "workflowtemplates")["items"],
        plan.mutex,
    )


def _lease_workflows(kubectl: Kubectl) -> list[str]:
    listed = kubectl.json("get", "workflows", "-l", f"{LEASE_LABEL}=pytest")
    return sorted(w["metadata"]["name"] for w in listed["items"])


@pytest.fixture
def standing_leases(kubectl) -> list[str]:
    """Lease Workflows already on the cluster, every one finished: a session
    killed between stopping its holder and deleting it leaves one behind. The
    tests own only the holders they create."""
    listed = kubectl.json("get", "workflows", "-l", f"{LEASE_LABEL}=pytest")
    assert [
        w["metadata"]["name"]
        for w in listed["items"]
        if (w.get("status") or {}).get("phase") not in DONE_PHASES
    ] == []
    return sorted(w["metadata"]["name"] for w in listed["items"])


@pytest.fixture
def idle_teacher(kubectl, plan, serving_pause, standing_leases):
    """The cluster as serving leaves it: teacher stopped, paused services up,
    no unfinished run that claims the teacher mutex, no lease holder running,
    no pause recorded."""
    deployments = _deployments(kubectl, plan)
    teacher = deployments[plan.teacher.deployment]
    assert (teacher["spec"]["replicas"], _pods(kubectl, teacher)) == (0, []), (
        "the teacher is running; these tests need the cluster serving without it"
    )
    assert (_claiming_runs(kubectl, plan), _claims(kubectl, plan)) == ([], [])
    assert serving_pause() is None
    return _replicas_and_generation(deployments)


def _assert_serving_restored(
    kubectl, plan, serving_pause, before, standing_leases
) -> None:
    deployments = _deployments(kubectl, plan)
    teacher = deployments[plan.teacher.deployment]
    assert (teacher["spec"]["replicas"], _pods(kubectl, teacher)) == (0, [])
    for step in plan.paused:
        status = deployments[step.deployment]["status"]
        assert (
            deployments[step.deployment]["spec"]["replicas"],
            status.get("readyReplicas", 0),
        ) == (step.replicas, step.replicas), step.deployment
    assert serving_pause() is None
    assert _lease_workflows(kubectl) == standing_leases
    assert _claims(kubectl, plan) == []
    # Every deployment was scaled exactly once each way.
    assert _replicas_and_generation(deployments) == {
        name: (replicas, generation + 2)
        for name, (replicas, generation) in before.items()
    }


def test_a_claimed_teacher_mutex_refuses_the_lease_and_scales_nothing(
    stand_in, kubectl, plan, serving_pause, idle_teacher, standing_leases, tmp_path
):
    foreign = json.loads(
        kubectl.run(
            "create",
            "-f",
            "-",
            "-o",
            "json",
            stdin=json.dumps(
                {
                    "apiVersion": "argoproj.io/v1alpha1",
                    "kind": "Workflow",
                    "metadata": {
                        "generateName": "teacher-mutex-holder-",
                        "namespace": plan.namespace,
                    },
                    "spec": {
                        "entrypoint": "hold",
                        "templates": [
                            {
                                "name": "hold",
                                "synchronization": {"mutex": {"name": plan.mutex}},
                                "suspend": {"duration": "10m"},
                            }
                        ],
                    },
                }
            ),
        )
    )["metadata"]["name"]
    try:
        deadline = time.monotonic() + _CLAIM_TIMEOUT_S
        while _claims(kubectl, plan) != [MutexClaim(foreign, "Running", "holding")]:
            assert time.monotonic() < deadline, _claims(kubectl, plan)
            time.sleep(2)

        with pytest.raises(TeacherLeaseRefused) as caught:
            _lease(stand_in, kubectl, state_dir=tmp_path).acquire()

        assert str(caught.value) == (
            f"mutex {plan.mutex!r} is claimed by {foreign} (holding, phase "
            "Running); an optimization run owns the teacher, so the session does "
            "not scale it"
        )
        assert _replicas_and_generation(_deployments(kubectl, plan)) == idle_teacher
        assert _lease_workflows(kubectl) == standing_leases
        assert serving_pause() is None
        assert json.loads((tmp_path / "lease.json").read_text()) == {
            "workflow": "",
            "holders": [],
        }
    finally:
        end_workflow(kubectl, foreign, "Terminate", timeout_s=_CLAIM_TIMEOUT_S)


def test_concurrent_holders_share_one_teacher_and_the_last_restores_serving(
    stand_in, kubectl, plan, serving_pause, idle_teacher, standing_leases, tmp_path
):
    leases = [_lease(stand_in, kubectl, state_dir=tmp_path) for _ in range(2)]
    barrier = threading.Barrier(len(leases))
    outcomes: list = [None] * len(leases)

    def acquire(index: int) -> None:
        barrier.wait()
        try:
            outcomes[index] = leases[index].acquire()
        except Exception as exc:
            outcomes[index] = exc

    threads = [threading.Thread(target=acquire, args=(i,)) for i in range(2)]
    try:
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        assert outcomes == [True, True]

        holder = leases[0].workflow
        assert _lease_workflows(kubectl) == sorted([*standing_leases, holder])
        assert [lease.workflow for lease in leases] == [holder, holder]
        assert _claims(kubectl, plan) == [MutexClaim(holder, "Running", "holding")]
        deployments = _deployments(kubectl, plan)
        assert _replicas_and_generation(deployments) == {
            name: (
                plan.teacher.replicas if name == plan.teacher.deployment else 0,
                generation + 1,
            )
            for name, (_, generation) in idle_teacher.items()
        }
        assert {
            s.deployment: _pods(kubectl, deployments[s.deployment]) for s in plan.paused
        } == {s.deployment: [] for s in plan.paused}
        pause = serving_pause()
        assert (pause.run, pause.services) == (holder, tuple(sorted(plan.services)))

        answer = teacher_completion(leases[0].teacher_url, TEACHER.model_id)
        assert (
            answer["model"],
            answer["choices"][0]["finish_reason"],
            answer["usage"]["completion_tokens"],
        ) == (TEACHER.model_id, "length", 1)

        leases[0].release()
        assert _lease_workflows(kubectl) == sorted([*standing_leases, holder])
        assert _replicas_and_generation(_deployments(kubectl, plan))[
            plan.teacher.deployment
        ] == (plan.teacher.replicas, idle_teacher[plan.teacher.deployment][1] + 1)

        leases[1].release()
        _assert_serving_restored(
            kubectl, plan, serving_pause, idle_teacher, standing_leases
        )
        assert json.loads((tmp_path / "lease.json").read_text()) == {
            "workflow": "",
            "holders": [],
        }
    finally:
        for lease in leases:
            lease.release()


def test_a_teacher_missing_its_boot_deadline_restores_serving(
    stand_in, kubectl, plan, serving_pause, idle_teacher, standing_leases, tmp_path
):
    lease = _lease(stand_in, kubectl, state_dir=tmp_path, boot_deadline_seconds=0)

    with pytest.raises(TeacherLeaseError) as caught:
        lease.acquire()

    assert str(caught.value) == (
        "making room for the teacher failed and serving was restored: "
        f"TeacherLeaseError: teacher at {lease.teacher_url} reported no model "
        "within its 0s boot deadline"
    )
    assert lease.workflow is None
    _assert_serving_restored(
        kubectl, plan, serving_pause, idle_teacher, standing_leases
    )
    assert json.loads((tmp_path / "lease.json").read_text()) == {
        "workflow": "",
        "holders": [],
    }
