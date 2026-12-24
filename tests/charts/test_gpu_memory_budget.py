"""Unified-pool GPU memory budget rendered by the Helm chart.

``--gpu-memory-utilization`` is a fraction of the GPU pool, and on a unified
host that pool is carved out of system RAM. Every fraction handed to a model
is memory the desktop, the cluster's CPU-side services and the test
containers no longer have, so the enabled fractions have to sum to less than
the whole pool with room left over.
"""

import re
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

from tests.fixtures.chart_models import SET_TEXT_MODELS_ON
from tests.utils.release_memory import quantity_gib

REPO_ROOT = Path(__file__).resolve().parents[2]
CHART_PATH = REPO_ROOT / "charts" / "cogniverse"

# Measured on the ROCm host this overlay targets:
#   /sys/class/drm/card1/device/mem_info_gtt_total = 103079215104 B = 96 GiB
#   /proc/meminfo MemTotal                         = 129462244 kB  = 123.46 GiB
POOL_GIB = 96.0
SYSTEM_RAM_GIB = 123.46

# Everything that must fit in system RAM outside the vLLM reservations.
# Cluster figure is the summed memory requests of the non-inference workloads
# rendered by this same overlay; the rest is desktop + daemons, the e2e
# suite's own containers, the PyTorch pods that allocate from the pool without
# declaring a fraction, and page-cache slack.
RESERVED_GIB = {
    # Summed memory LIMITS of the non-inference workloads rendered by this
    # overlay, which since requests==limits is their whole commitment. It was
    # previously their summed requests, which understated the reservation by
    # every gigabyte the scheduler had handed out twice.
    # Pinned against the render by
    # test_memory_qos_budget.test_cluster_service_limits_stay_within_the_gpu_budget_reservation.
    "cluster services": 31.5,
    "desktop and daemons": 10.0,
    "test containers": 12.0,
    # Pool-allocating pods that declare no fraction, reserved at their
    # memory limits (3.25Gi + 2Gi + 6Gi) with the opt-in text models on.
    # See test_pool_pods_declare_a_fraction_or_limit.
    "fraction-free pool pods": 11.25,
    # CPU-only, but reserved at their limits rather than their requests
    # because the limit is what each may actually take.
    "gliner": 6.0,
    "gliclass": 4.125,
    "page cache slack": 8.0,
}
# Bounded by what is left of system RAM after RESERVED_GIB, not by the nominal
# pool: 123.46 - 82.875 = 40.585 GiB, and 0.42 * 96 = 40.32 GiB fits inside it.
MAX_UTILIZATION_SUM = 0.42

pytestmark = pytest.mark.skipif(
    shutil.which("helm") is None,
    reason="helm CLI not installed — chart tests require helm",
)


def _render(*extra: str) -> list[dict]:
    command = [
        "helm",
        "template",
        "cogniverse",
        str(CHART_PATH),
        "-f",
        str(CHART_PATH / "values.rocm.yaml"),
        "--set",
        "runtime.qualityMonitor.tenantId=test-tenant",
    ]
    command.extend(extra)
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    assert result.returncode == 0, (
        f"helm template failed (exit {result.returncode}):\n{result.stderr}"
    )
    return [d for d in yaml.safe_load_all(result.stdout) if d]


MODAL_LLM_VALUES = ("-f", str(CHART_PATH / "values.modal-llm.yaml"))


def _rocm_utilizations(*extra: str) -> dict[str, float]:
    utilizations = {}
    declared = 0
    for document in _render(*extra):
        if document.get("kind") != "Deployment":
            continue
        component = document["metadata"]["labels"].get(
            "app.kubernetes.io/component", ""
        )
        if not component.startswith("inference-"):
            continue
        container = document["spec"]["template"]["spec"]["containers"][0]
        # Two rendered shapes: a plain arg list, and a shell-wrapped serve
        # script whose flags are single-quoted across line continuations.
        # Normalizing quotes and backslashes reads both.
        blob = (
            " ".join(container.get("args") or [])
            + " "
            + " ".join(container.get("command") or [])
        )
        blob = re.sub(r"[\\'\"]", " ", blob)
        declared += blob.count("--gpu-memory-utilization")
        match = re.search(r"--gpu-memory-utilization\s+([0-9.]+)", blob)
        if match:
            utilizations[component.removeprefix("inference-")] = float(match.group(1))

    # A service whose rendered form this parser cannot read would drop out of
    # the budget silently, which is the one way this guard could pass while
    # the pool is oversubscribed.
    assert len(utilizations) == declared, (
        f"parsed {len(utilizations)} fractions but the render declares "
        f"{declared}; a service is escaping the budget"
    )
    return utilizations


def test_reserved_ram_leaves_the_expected_pool_share_for_models():
    reserved = sum(RESERVED_GIB.values())

    assert reserved == 82.875
    assert SYSTEM_RAM_GIB - reserved == pytest.approx(40.585)
    # The ceiling has to be buyable out of what is left after the reservations
    # above, not merely out of the nominal pool.
    assert round(MAX_UTILIZATION_SUM * POOL_GIB, 2) == 40.32
    assert MAX_UTILIZATION_SUM * POOL_GIB <= SYSTEM_RAM_GIB - reserved


def test_deployed_rocm_modal_models_fit_the_unified_pool_budget():
    """The configuration this host actually deploys must fit the pool.

    Serving is Modal-backed here, so no chat model is resident; the encoders
    reserve from the unified pool. The budget holds with the opt-in text
    models on too.
    """
    shipped = _rocm_utilizations(*MODAL_LLM_VALUES)
    assert shipped == {
        "vllm_omni_embed": 0.08,
        "vllm_asr": 0.04,
    }
    assert round(sum(shipped.values()) * POOL_GIB, 2) == 11.52

    utilizations = _rocm_utilizations(*MODAL_LLM_VALUES, *SET_TEXT_MODELS_ON)

    assert utilizations == {
        "vllm_omni_embed": 0.08,
        "vllm_asr": 0.04,
        "denseon": 0.05,
    }

    total = round(sum(utilizations.values()), 4)
    assert total == 0.17
    assert total <= MAX_UTILIZATION_SUM
    assert round(total * POOL_GIB, 2) == 16.32
    # Named headroom: what the budget still has after every model reserves.
    assert round((MAX_UTILIZATION_SUM - total) * POOL_GIB, 2) == 24.0


def test_all_local_serving_exceeds_the_pool_budget_which_is_why_modal_is_default():
    """All-local serving does not fit this host, and the numbers say by how much.

    Measured rather than asserted: with the chat models resident the declared
    fractions, opt-in text models included, sum to 0.61 of a 96 GiB pool --
    58.56 GiB -- against a 40.32 GiB ceiling. Peak GTT during a full run with everything resident measured
    56-59 GiB, and the three hard freezes on this host all began with the
    stack idle at that residency. Modal serving is the resolution; this pins
    the arithmetic so the trade is visible rather than folklore.
    """
    utilizations = _rocm_utilizations(*SET_TEXT_MODELS_ON)

    assert utilizations == {
        "vllm_llm_student": 0.22,
        "vllm_llm_teacher": 0.22,
        "vllm_omni_embed": 0.08,
        "vllm_asr": 0.04,
        "denseon": 0.05,
    }

    total = round(sum(utilizations.values()), 4)
    assert total == 0.61
    assert total > MAX_UTILIZATION_SUM
    assert round(total * POOL_GIB, 2) == 58.56
    assert round((total - MAX_UTILIZATION_SUM) * POOL_GIB, 2) == 18.24


def _pool_pods(*extra: str) -> dict[str, dict]:
    """Inference pods that can allocate from the unified pool.

    A pod reaches the pool exactly when the chart gives it the ROCm device
    nodes, so the /dev/kfd + /dev/dri mounts are the structural marker. Any
    future service rendered with them is picked up here without the test
    having to name it.
    """
    pods = {}
    for document in _render(*extra):
        if document.get("kind") != "Deployment":
            continue
        component = document["metadata"]["labels"].get(
            "app.kubernetes.io/component", ""
        )
        if not component.startswith("inference-"):
            continue
        spec = document["spec"]["template"]["spec"]
        volumes = {v["name"] for v in spec.get("volumes", [])}
        if not {"kfd", "dri"} <= volumes:
            continue
        container = spec["containers"][0]
        blob = (
            " ".join(container.get("args") or [])
            + " "
            + " ".join(container.get("command") or [])
        )
        blob = re.sub(r"[\\'\"]", " ", blob)
        match = re.search(r"--gpu-memory-utilization\s+([0-9.]+)", blob)
        limit = container.get("resources", {}).get("limits", {}).get("memory")
        pods[component.removeprefix("inference-")] = {
            "fraction": float(match.group(1)) if match else None,
            "limit_gib": float(limit.removesuffix("Gi")) if limit else None,
        }
    return pods


def test_pool_pods_declare_a_fraction_or_limit():
    pods = _pool_pods(*SET_TEXT_MODELS_ON)

    assert pods == {
        "vllm_llm_student": {"fraction": 0.22, "limit_gib": 20.0},
        "vllm_llm_teacher": {"fraction": 0.22, "limit_gib": 24.0},
        "vllm_omni_embed": {"fraction": 0.08, "limit_gib": 8.0},
        "vllm_asr": {"fraction": 0.04, "limit_gib": 6.0},
        "denseon": {"fraction": 0.05, "limit_gib": 6.0},
        # PyTorch services: the caching allocator has no fraction knob, so
        # their declared bound is the memory limit, reserved above.
        "colbert_pylate": {"fraction": None, "limit_gib": 3.25},
        "code_colbert_pylate": {"fraction": None, "limit_gib": 2.0},
        "pplx_page_embed": {"fraction": None, "limit_gib": 6.0},
    }

    unbounded = {
        name
        for name, pod in pods.items()
        if pod["fraction"] is None and pod["limit_gib"] is None
    }
    assert unbounded == set()


def test_fraction_free_pool_pods_are_reserved_at_their_limits():
    pods = _pool_pods(*SET_TEXT_MODELS_ON)

    limit_bounded = sorted(
        name for name, pod in pods.items() if pod["fraction"] is None
    )

    assert limit_bounded == ["code_colbert_pylate", "colbert_pylate", "pplx_page_embed"]
    assert sum(pods[name]["limit_gib"] for name in limit_bounded) == 11.25
    # The reserve above must cover them, or they are consuming pool the
    # budget already promised to something else.
    assert RESERVED_GIB["fraction-free pool pods"] == 11.25


def test_cpu_inference_services_are_reserved_at_their_rendered_limits():
    limits = {}
    for document in _render("--set", "inference.gliclass.enabled=true"):
        if document.get("kind") != "Deployment":
            continue
        component = document["metadata"]["labels"].get(
            "app.kubernetes.io/component", ""
        )
        name = component.removeprefix("inference-")
        if name in ("gliner", "gliclass"):
            container = document["spec"]["template"]["spec"]["containers"][0]
            limits[name] = quantity_gib(container["resources"]["limits"]["memory"])

    assert limits == {name: RESERVED_GIB[name] for name in ("gliner", "gliclass")}


def test_budget_guard_rejects_an_unbounded_pool_pod():
    """A pool pod with neither a fraction nor a limit must be caught."""
    pods = _pool_pods(
        *SET_TEXT_MODELS_ON,
        "--set",
        "inference.colbert_pylate.resources.limits.memory=null",
    )

    assert pods["colbert_pylate"] == {"fraction": None, "limit_gib": None}

    unbounded = {
        name
        for name, pod in pods.items()
        if pod["fraction"] is None and pod["limit_gib"] is None
    }
    assert unbounded == {"colbert_pylate"}


def test_distillation_teacher_is_not_resident_under_modal_serving():
    """Neither chat model reserves from the pool in the deployed configuration.

    The teacher cannot share this 96 GiB pool with the student and the
    encoders inside the budget -- see the all-local test above for that
    arithmetic. Modal serving is how both chat models come off the host.
    """
    utilizations = _rocm_utilizations(*MODAL_LLM_VALUES)

    assert "vllm_llm_teacher" not in utilizations
    assert "vllm_llm_student" not in utilizations


def _pylate_request_limits() -> dict[str, dict[str, str]]:
    limits = {}
    for document in _render(*SET_TEXT_MODELS_ON):
        if document.get("kind") != "Deployment":
            continue
        component = document["metadata"]["labels"].get(
            "app.kubernetes.io/component", ""
        )
        if not component.startswith("inference-"):
            continue
        container = document["spec"]["template"]["spec"]["containers"][0]
        env = {e["name"]: e.get("value") for e in container.get("env", [])}
        keys = {"MAX_INPUT_ITEMS", "MAX_INPUT_CHARS", "ENCODE_BATCH_SIZE"}
        if keys <= env.keys():
            limits[component.removeprefix("inference-")] = {
                k: env[k] for k in sorted(keys)
            }
    return limits


def test_pylate_pods_carry_request_bounds():
    limits = _pylate_request_limits()

    # colbert_pylate sets them in values; code_colbert_pylate omits the block
    # and takes the template defaults. Both must arrive identical.
    assert limits == {
        "colbert_pylate": {
            "ENCODE_BATCH_SIZE": "32",
            "MAX_INPUT_CHARS": "2000000",
            "MAX_INPUT_ITEMS": "256",
        },
        "code_colbert_pylate": {
            "ENCODE_BATCH_SIZE": "32",
            "MAX_INPUT_CHARS": "2000000",
            "MAX_INPUT_ITEMS": "256",
        },
    }


def test_request_bounds_render_as_plain_integers():
    """YAML reads a large plain integer as a float, which renders as 2e+06.

    The server parses these with int(), so a float-formatted value crashes
    the pod at startup rather than at deploy time.
    """
    for service, bounds in _pylate_request_limits().items():
        for name, value in bounds.items():
            assert str(int(value)) == value, f"{service}.{name} is not an integer"


def _paused_services(*extra: str) -> set[str]:
    """The inference services a teacher run stops, as the rendered
    serving-pause step records them."""
    (runner,) = [
        d
        for d in _render(*extra)
        if d.get("kind") == "WorkflowTemplate"
        and d["metadata"]["name"] == "cogniverse-optimization-runner"
    ]
    (pause,) = [t for t in runner["spec"]["templates"] if t["name"] == "serving-pause"]
    args = pause["container"]["args"]
    return set(args[args.index("--services") + 1].split(","))


def test_a_teacher_run_with_every_text_model_on_overruns_the_budget():
    """While a teacher run holds the teacher, the services it pauses are
    stopped. With every opt-in text model on, what stays resident, teacher
    and text embedder included, takes 1.335 GiB more than serving's cap
    leaves plus the limits of the fraction-free pool pods the run stops. The
    shipped configuration fits: see the test below."""
    paused = _paused_services(*SET_TEXT_MODELS_ON)
    utilizations = _rocm_utilizations(*SET_TEXT_MODELS_ON)
    pods = _pool_pods(*SET_TEXT_MODELS_ON)

    running = {k: v for k, v in utilizations.items() if k not in paused}
    freed_gib = sum(
        pod["limit_gib"]
        for name, pod in pods.items()
        if name in paused and pod["fraction"] is None
    )
    room_gib = SYSTEM_RAM_GIB - sum(RESERVED_GIB.values()) + freed_gib

    assert paused == {
        "denseon",
        "vllm_asr",
        "code_colbert_pylate",
        "pplx_page_embed",
    }
    assert running == {
        "vllm_llm_student": 0.22,
        "vllm_llm_teacher": 0.22,
        "vllm_omni_embed": 0.08,
    }
    assert freed_gib == 8.0
    assert round(sum(running.values()) * POOL_GIB, 2) == 49.92
    assert round(room_gib, 3) == 48.585
    assert round(sum(running.values()) * POOL_GIB - room_gib, 3) == 1.335


# Every reservation but the fraction-free pool pods, which a teacher run
# holds only while they run.
NON_POOL_RESERVED_GIB = (
    sum(RESERVED_GIB.values()) - RESERVED_GIB["fraction-free pool pods"]
)


@pytest.mark.parametrize(
    ("extra", "paused", "fractions", "limits", "needed_gib", "spare_gib"),
    [
        (
            (),
            {"vllm_asr", "pplx_page_embed"},
            {
                "vllm_llm_student": 0.22,
                "vllm_llm_teacher": 0.22,
                "vllm_omni_embed": 0.08,
            },
            {},
            121.545,
            1.915,
        ),
        (
            SET_TEXT_MODELS_ON,
            {
                "denseon",
                "vllm_asr",
                "code_colbert_pylate",
                "pplx_page_embed",
            },
            {
                "vllm_llm_student": 0.22,
                "vllm_llm_teacher": 0.22,
                "vllm_omni_embed": 0.08,
            },
            {"colbert_pylate": 3.25},
            124.795,
            -1.335,
        ),
    ],
    ids=["shipped", "text-models-on"],
)
def test_what_a_teacher_run_holds_beside_the_services_it_does_not_pause(
    extra, paused, fractions, limits, needed_gib, spare_gib
):
    """Every pool pod a teacher run leaves running, the teacher included,
    takes its fraction of the pool or its memory limit. With the non-pool
    reservations the shipped configuration leaves 1.915 GiB of system RAM
    spare; with every opt-in text model on it is 1.335 GiB over."""
    stopped = _paused_services(*extra)
    running = {
        name: pod for name, pod in _pool_pods(*extra).items() if name not in stopped
    }
    held_fractions = {
        name: pod["fraction"]
        for name, pod in running.items()
        if pod["fraction"] is not None
    }
    held_limits = {
        name: pod["limit_gib"]
        for name, pod in running.items()
        if pod["fraction"] is None
    }
    needed = (
        sum(held_fractions.values()) * POOL_GIB
        + sum(held_limits.values())
        + NON_POOL_RESERVED_GIB
    )

    assert NON_POOL_RESERVED_GIB == 71.625
    assert (stopped, held_fractions, held_limits) == (paused, fractions, limits)
    assert round(needed, 3) == needed_gib
    assert round(SYSTEM_RAM_GIB - needed, 3) == spare_gib


FAST_READING_VALUES = ("-f", str(CHART_PATH / "values.rocm-fast-reading.yaml"))


def test_fast_reading_leaves_no_room_for_a_teacher_beside_the_student():
    """The fast reading mode keeps an unpacked copy of the weights, so the
    student holds 0.43 of the pool. The teacher run that fits this host
    without it is 18.245 GiB over with it: a host that reads fast takes its
    teacher from outside the cluster."""
    stopped = _paused_services(*FAST_READING_VALUES)
    running = {
        name: pod["fraction"]
        for name, pod in _pool_pods(*FAST_READING_VALUES).items()
        if name not in stopped
    }
    needed = sum(running.values()) * POOL_GIB + NON_POOL_RESERVED_GIB

    assert running == {
        "vllm_llm_student": 0.43,
        "vllm_llm_teacher": 0.22,
        "vllm_omni_embed": 0.08,
    }
    assert round(SYSTEM_RAM_GIB - needed, 3) == -18.245

    external = _pool_pods(
        *FAST_READING_VALUES,
        "--set",
        "inference.vllm_llm_teacher.externalUrl=https://teacher.example",
    )
    resident = {
        name: pod["fraction"]
        for name, pod in external.items()
        if pod["fraction"] is not None
    }

    assert resident == {
        "vllm_llm_student": 0.43,
        "vllm_omni_embed": 0.08,
        "vllm_asr": 0.04,
    }
    assert round(sum(resident.values()) * POOL_GIB, 2) == 52.8
