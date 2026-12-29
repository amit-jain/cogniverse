"""Chart tests for the generic inference services.

The chart supports N parallel inference services under ``inference`` — each
entry deploys one pod. Keys are logical tags (e.g. ``colbert_pylate`` for
the LateOn text multi-vector pod, ``denseon`` for the DenseOn dense pod).
Each service has an ``engine`` that selects the container template
(``pylate`` for exact PyLate per-token multi-vector, ``vllm_token_embed``
for vLLM per-token multi-vector, ``vllm_embed`` for dense single-vector,
``vllm_chat``, ``vllm_transcription``, ``gliner``, ``fastapi``, …) and a
``type`` (``multi_vector`` or ``single_vector``).

The runtime receives one ``INFERENCE_SERVICE_URLS`` JSON env var containing
{service_key: url} for every enabled service. Profiles pick a service by key.
"""

import contextlib
import copy
import inspect
import json
import os
import re
import shlex
import shutil
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest
import uvicorn
import yaml
from cogniverse_cli.config import (
    LLM_SERVING_LOCAL,
    LLM_SERVING_MODAL,
    compose_values_files,
)
from cogniverse_cli.deploy import helm_install
from cogniverse_cli.images import DEVICE_IMAGE_BUILDS, SIDECAR_BUILDS
from cogniverse_cli.modal_inference.servers import gliclass as gliclass_server
from cogniverse_cli.modal_inference.servers import pplx_page as pplx_page_server
from cogniverse_cli.modal_inference.servers.clap import ClapEmbedConfig
from fastapi import Body, FastAPI, HTTPException

from cogniverse_core.registries.schema_deploy_lease import DEFAULT_WAIT_SECONDS
from cogniverse_foundation.config.utils import resolve_default_profile
from cogniverse_foundation.inference_specs import (
    INFERENCE_SERVICE_SPECS,
    VLLM_IMAGE_TAG,
    VLLM_ROCM_IMAGE_TAG,
    get_inference_service_spec,
)
from cogniverse_runtime.admin.profile_models import SchemaDeploymentResponse
from cogniverse_vespa.backend import SCHEMA_CONVERGENCE_TIMEOUT_S
from cogniverse_vespa.vespa_schema_manager import DEPLOY_REQUEST_TIMEOUT_S
from tests.fixtures.chart_models import TEXT_MODELS_ON
from tests.fixtures.colpali_opt_in import COLPALI_PROFILES

REPO_ROOT = Path(__file__).resolve().parents[2]
CHART_PATH = REPO_ROOT / "charts" / "cogniverse"

pytestmark = pytest.mark.skipif(
    shutil.which("helm") is None,
    reason="helm CLI not installed — chart tests require helm",
)


def _render(*set_args: str, values: str | tuple[str, ...] | None = None) -> list[dict]:
    cmd = ["helm", "template", "cogniverse", str(CHART_PATH)]
    for values_file in (values,) if isinstance(values, str) else (values or ()):
        cmd.extend(["-f", str(CHART_PATH / values_file)])
    # The chart fail-fasts if qualityMonitor.tenantId is empty; supply a
    # placeholder so inference wiring is the only variable under test.
    cmd.extend(["--set", "runtime.qualityMonitor.tenantId=test-tenant"])
    for arg in set_args:
        cmd.extend(["--set", arg])
    result = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        raise AssertionError(
            f"helm template failed (exit {result.returncode}):\n{result.stderr}"
        )
    return [d for d in yaml.safe_load_all(result.stdout) if d is not None]


def _values(name: str) -> dict:
    return yaml.safe_load((CHART_PATH / name).read_text())


def _inference_deployments(docs: list[dict]) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for d in docs:
        if d.get("kind") != "Deployment":
            continue
        component = (
            d.get("metadata", {})
            .get("labels", {})
            .get("app.kubernetes.io/component", "")
        )
        if component.startswith("inference-"):
            out[component.removeprefix("inference-")] = d
    return out


def _inference_services(docs: list[dict]) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for document in docs:
        if document.get("kind") != "Service":
            continue
        component = (
            document.get("metadata", {})
            .get("labels", {})
            .get("app.kubernetes.io/component", "")
        )
        if component.startswith("inference-"):
            out[component.removeprefix("inference-")] = document
    return out


def _inference_env(deps: dict[str, dict], key: str) -> dict[str, str]:
    container = deps[key]["spec"]["template"]["spec"]["containers"][0]
    return {e["name"]: e.get("value") for e in container.get("env", [])}


_TUNABLEOP_VARS = {
    "PYTORCH_TUNABLEOP_ENABLED",
    "PYTORCH_TUNABLEOP_TUNING",
    "PYTORCH_TUNABLEOP_FILENAME",
}


def _runtime_env(docs: list[dict]) -> dict[str, str]:
    for d in docs:
        if (
            d.get("kind") == "Deployment"
            and d.get("metadata", {})
            .get("labels", {})
            .get("app.kubernetes.io/component")
            == "runtime"
        ):
            container = d["spec"]["template"]["spec"]["containers"][0]
            return {e["name"]: e.get("value") for e in container.get("env", [])}
    raise AssertionError("runtime Deployment not found")


def _service_urls(docs: list[dict]) -> dict[str, str]:
    env = _runtime_env(docs)
    raw = env.get("INFERENCE_SERVICE_URLS", "").strip()
    if not raw:
        return {}
    return json.loads(raw)


def _teacher_api_base(docs: list[dict]) -> str:
    cm = next(
        d
        for d in docs
        if d.get("kind") == "ConfigMap" and "config.json" in (d.get("data") or {})
    )
    return json.loads(cm["data"]["config.json"])["llm_config"]["teacher"]["api_base"]


def test_default_runs_the_services_the_defaults_bind():
    """Default-enabled inference services: vllm_omni_embed (EmbeddingGemma 2,
    which embeds all text), gliner (zero-shot NER, which the slim runtime
    image excludes) and vllm_asr (Whisper transcription, which every video and
    audio profile needs). The teacher (vllm_llm_teacher) also renders by
    default, at scale-to-zero, for optimization runs. The student
    (vllm_llm_student) serves the chat model. The opt-in
    text models each render once switched on."""
    deps = _inference_deployments(_render())
    assert set(deps.keys()) == {
        "gliner",
        "vllm_asr",
        "vllm_llm_student",
        "vllm_llm_teacher",
        "vllm_omni_embed",
    }
    opted_in = _inference_deployments(_render(*TEXT_MODELS_ON))
    assert {
        name: opted_in[name]["metadata"]["name"] for name in set(opted_in) - set(deps)
    } == {
        "colbert_pylate": "cogniverse-colbert-pylate",
        "code_colbert_pylate": "cogniverse-code-colbert-pylate",
        "denseon": "cogniverse-denseon",
    }
    assert deps["vllm_omni_embed"]["metadata"]["name"] == "cogniverse-vllm-omni-embed"
    assert deps["gliner"]["metadata"]["name"] == "cogniverse-gliner"
    assert deps["vllm_asr"]["metadata"]["name"] == "cogniverse-vllm-asr"
    assert deps["vllm_llm_teacher"]["metadata"]["name"] == "cogniverse-vllm-llm-teacher"
    assert deps["vllm_llm_teacher"]["spec"]["replicas"] == 0
    assert deps["vllm_llm_student"]["metadata"]["name"] == "cogniverse-vllm-llm-student"
    assert deps["vllm_llm_student"]["spec"]["replicas"] == 1


def test_default_gliner_deployment_uses_the_pinned_production_model():
    docs = _render()
    deps = _inference_deployments(docs)

    assert _inference_env(deps, "gliner")["MODEL_NAME"] == ("urchade/gliner_large-v2.1")


def test_clap_embed_sidecar_env_matches_the_shipped_spec():
    """The chart must serve the checkpoint the spec declares, at the sample
    rate the server decodes audio at.

    Compared against the production constants, not restated literals, so a
    spec or server change cannot pass unnoticed.
    """
    spec = INFERENCE_SERVICE_SPECS["clap_embed"]
    sidecar = ClapEmbedConfig()
    deps = _inference_deployments(_render("inference.clap_embed.enabled=true"))
    env = _inference_env(deps, "clap_embed")

    assert env["CLAP_EMBED_MODEL"] == spec.model_id
    assert env["CLAP_EMBED_MODEL_REVISION"] == spec.model_revision
    assert env["CLAP_EMBED_SAMPLE_RATE"] == str(sidecar.sample_rate)
    assert (sidecar.model_name, sidecar.model_revision) == (
        spec.model_id,
        spec.model_revision,
    )

    container = deps["clap_embed"]["spec"]["template"]["spec"]["containers"][0]
    base = _values("values.yaml")["inference"]["clap_embed"]
    assert container["image"] == (
        f"{SIDECAR_BUILDS['clap_embed'][0]}:{base['image']['tag']}"
    )
    # Model weights live in RAM for the pod's life; a request below the limit
    # makes the pod Burstable and evictable out of the shared pool.
    assert (
        container["resources"]["requests"]["memory"]
        == (container["resources"]["limits"]["memory"])
    )


def test_k3s_overlay_serves_clap_embed_from_the_locally_built_image():
    """The local stack's acoustic audio search runs through the CLAP sidecar
    the deploy builds itself: the overlay enables the pod on the image family
    ``cogniverse up`` produces, serves the spec's checkpoint offline at the
    server's sample rate, exposes the fixed NodePort, and hands the runtime
    the in-cluster URL. Memory request equals the limit so the pod holding the
    weights cannot be evicted out of the shared pool."""
    spec = get_inference_service_spec("clap_embed")
    base = _values("values.yaml")["inference"]["clap_embed"]
    overlay = _values("values.k3s.yaml")["inference"]["clap_embed"]
    docs = _render(values="values.k3s.yaml")
    deps = _inference_deployments(docs)
    container = deps["clap_embed"]["spec"]["template"]["spec"]["containers"][0]

    assert container["image"] == (
        f"{SIDECAR_BUILDS['clap_embed'][0]}:{overlay['image']['tag']}"
    )
    assert container["imagePullPolicy"] == "Never"

    env = _inference_env(deps, "clap_embed")
    assert env["CLAP_EMBED_MODEL"] == spec.model_id
    assert env["CLAP_EMBED_MODEL_REVISION"] == spec.model_revision
    assert env["CLAP_EMBED_SAMPLE_RATE"] == str(ClapEmbedConfig().sample_rate)
    assert env["CLAP_EMBED_SAMPLE_RATE"] == base["env"]["CLAP_EMBED_SAMPLE_RATE"]
    assert env["HF_HUB_OFFLINE"] == "1"
    assert env["PORT"] == str(base["service"]["port"])

    services = _inference_services(docs)
    assert services["clap_embed"]["spec"]["type"] == "NodePort"
    assert services["clap_embed"]["spec"]["ports"] == [
        {
            "name": "http",
            "nodePort": base["service"]["nodePort"],
            "port": base["service"]["port"],
            "protocol": "TCP",
            "targetPort": "http",
        }
    ]
    node_ports = {
        key: service["spec"]["ports"][0]["nodePort"]
        for key, service in services.items()
        if service["spec"]["type"] == "NodePort"
    }
    assert node_ports["clap_embed"] == base["service"]["nodePort"]
    assert len(set(node_ports.values())) == len(node_ports)

    assert _service_urls(docs)["clap_embed"] == (
        f"http://cogniverse-clap-embed:{base['service']['port']}"
    )

    resources = container["resources"]
    assert resources["requests"]["memory"] == resources["limits"]["memory"]


def test_gliner_and_face_nodeports_are_distinct_when_both_are_exposed():
    services = _inference_services(
        _render(
            "inference.gliner.service.type=NodePort",
            "inference.face_embed.enabled=true",
        )
    )

    assert services["gliner"]["spec"]["ports"] == [
        {
            "name": "http",
            "nodePort": 29007,
            "port": 8080,
            "protocol": "TCP",
            "targetPort": "http",
        }
    ]
    assert services["face_embed"]["spec"]["ports"] == [
        {
            "name": "http",
            "nodePort": 29009,
            "port": 8000,
            "protocol": "TCP",
            "targetPort": "http",
        }
    ]


@pytest.mark.parametrize(
    ("service", "port", "readiness_timing", "liveness_timing"),
    [
        (
            "gliner",
            8080,
            {
                "failureThreshold": 30,
                "initialDelaySeconds": 0,
                "periodSeconds": 15,
                "timeoutSeconds": 5,
            },
            {
                "failureThreshold": 10,
                "initialDelaySeconds": 60,
                "periodSeconds": 30,
                "timeoutSeconds": 5,
            },
        ),
        (
            "clap_embed",
            8000,
            {
                "failureThreshold": 5,
                "initialDelaySeconds": 0,
                "periodSeconds": 10,
                "timeoutSeconds": 5,
            },
            {
                "failureThreshold": 5,
                "initialDelaySeconds": 30,
                "periodSeconds": 30,
                "timeoutSeconds": 5,
            },
        ),
        (
            "face_embed",
            8000,
            {
                "failureThreshold": 5,
                "initialDelaySeconds": 0,
                "periodSeconds": 10,
                "timeoutSeconds": 5,
            },
            {
                "failureThreshold": 5,
                "initialDelaySeconds": 30,
                "periodSeconds": 30,
                "timeoutSeconds": 5,
            },
        ),
    ],
)
def test_model_sidecars_separate_model_readiness_from_process_liveness(
    service: str,
    port: int,
    readiness_timing: dict[str, int],
    liveness_timing: dict[str, int],
):
    deps = _inference_deployments(
        _render(
            "inference.clap_embed.enabled=true",
            "inference.face_embed.enabled=true",
        )
    )
    container = deps[service]["spec"]["template"]["spec"]["containers"][0]

    assert container["readinessProbe"] == {
        "httpGet": {"path": "/health", "port": port},
        **readiness_timing,
    }
    assert container["livenessProbe"] == {
        "tcpSocket": {"port": port},
        **liveness_timing,
    }


def test_colbert_pylate_serves_lateon_via_pylate():
    """The colbert_pylate service runs the PyLate sidecar image with the
    pinned LateOn revision. LateOn needs PyLate's exact encode (query
    expansion over masked padding), which stock vLLM cannot reproduce, so
    the pod must not carry a vLLM launch command."""
    deps = _inference_deployments(_render("inference.colbert_pylate.enabled=true"))
    container = deps["colbert_pylate"]["spec"]["template"]["spec"]["containers"][0]
    assert container["image"] == "cogniverse/pylate:0.1.0"
    assert "command" not in container
    assert "args" not in container
    env = {e["name"]: e.get("value") for e in container.get("env", [])}
    assert env == {
        "MODEL_NAME": "lightonai/LateOn",
        "MODEL_REVISION": "c01907b70557ee5c7753680d4819a5cce1674b83",
        "DEVICE": "cpu",
        "HOST": "0.0.0.0",
        "PORT": "8000",
        "MAX_INPUT_ITEMS": "256",
        "MAX_INPUT_CHARS": "2000000",
        "ENCODE_BATCH_SIZE": "32",
        "HF_HOME": "/root/.cache/huggingface",
        "HF_HUB_OFFLINE": "1",
    }
    assert container["ports"] == [{"name": "http", "containerPort": 8000}]


@pytest.mark.parametrize("device", ["cpu", "rocm"])
def test_the_router_renders_the_gpu_access_of_its_device(device):
    """A router on rocm runs the ROCm image with the GPU's device nodes,
    groups and node placement and tells torch to use its GPU; on cpu it runs
    the CPU image with none of them."""
    overlay = _values("values.k3s.yaml")["inference"]["gliclass"]
    docs = _render(f"inference.gliclass.device={device}", values="values.k3s.yaml")
    pod = _inference_deployments(docs)["gliclass"]["spec"]["template"]["spec"]
    container = pod["containers"][0]
    env = {e["name"]: e.get("value") for e in container["env"]}
    gpu = device == "rocm"

    assert container["image"] == (
        f"{DEVICE_IMAGE_BUILDS['gliclass'][0][device]}:"
        f"{overlay['imagesByDevice'][device]['tag']}"
    )
    assert env["DEVICE"] == ("cuda" if gpu else "cpu")
    assert [m["mountPath"] for m in container["volumeMounts"]] == (
        ["/root/.cache/huggingface", "/dev/kfd", "/dev/dri", "/dev/shm"]
        if gpu
        else ["/root/.cache/huggingface"]
    )
    assert container.get("securityContext", {}).get("privileged") is (
        True if gpu else None
    )
    assert pod.get("nodeSelector") == ({"amd.com/gpu.present": "true"} if gpu else None)
    assert pod.get("securityContext", {}).get("supplementalGroups") == (
        [992, 44] if gpu else None
    )


@pytest.mark.parametrize("service", ["vllm_llm_student", "vllm_llm_pro"])
def test_rocm_overlay_serves_the_pinned_model_and_its_draft(service):
    """On ROCm a serving chat pod speculates with the spec's pinned draft
    model, and the model-warm step puts both pinned checkpoints in the cache
    before the server starts."""
    spec = INFERENCE_SERVICE_SPECS[service]
    overlay = _values("values.rocm.yaml")["inference"][service]
    pod = _inference_deployments(
        _render(
            f"inference.{service}.enabled=true",
            values=("values.k3s.yaml", "values.rocm.yaml"),
        )
    )[service]["spec"]["template"]["spec"]
    server = pod["containers"][0]
    args = server["args"]
    warm = next(c for c in pod["initContainers"] if c["name"] == "model-warm")
    warm_env = {e["name"]: e.get("value") for e in warm["env"]}
    assert overlay["draft"] == {
        "model": spec.draft_model_id,
        "revision": spec.draft_model_revision,
        "numSpeculativeTokens": 4,
    }
    assert json.loads(args[args.index("--speculative-config") + 1]) == {
        "model": spec.draft_model_id,
        "revision": spec.draft_model_revision,
        "num_speculative_tokens": 4,
    }
    assert args.count("--speculative-config") == 1
    assert {
        k: warm_env[k] for k in ("MODEL", "REVISION", "DRAFT_MODEL", "DRAFT_REVISION")
    } == {
        "MODEL": spec.model_id,
        "REVISION": spec.model_revision,
        "DRAFT_MODEL": spec.draft_model_id,
        "DRAFT_REVISION": spec.draft_model_revision,
    }


def test_a_chat_pod_without_a_draft_model_renders_no_draft():
    pod = _inference_deployments(_render("inference.vllm_llm_pro.enabled=true"))[
        "vllm_llm_pro"
    ]["spec"]["template"]["spec"]
    warm = next(c for c in pod["initContainers"] if c["name"] == "model-warm")

    assert "--speculative-config" not in pod["containers"][0]["args"]
    assert [e["name"] for e in warm["env"] if e["name"].startswith("DRAFT_")] == []


def test_rocm_overlay_runs_the_router_on_the_gpu():
    overlay = _values("values.k3s.yaml")["inference"]["gliclass"]
    deps = _inference_deployments(
        _render(values=("values.k3s.yaml", "values.rocm.yaml"))
    )
    container = deps["gliclass"]["spec"]["template"]["spec"]["containers"][0]

    assert container["image"] == (
        f"{DEVICE_IMAGE_BUILDS['gliclass'][0]['rocm']}:"
        f"{overlay['imagesByDevice']['rocm']['tag']}"
    )
    assert _inference_env(deps, "gliclass")["DEVICE"] == "cuda"


def test_only_the_rocm_overlay_runs_the_page_embedder():
    """The ROCm overlay serves the default document profile's page embedder:
    it renders the pod and hands the runtime its URL. The base values and the
    k3s overlay alone render neither."""
    rendered = {}
    for values in (None, "values.k3s.yaml", ("values.k3s.yaml", "values.rocm.yaml")):
        docs = _render(values=values)
        rendered[str(values)] = (
            "pplx_page_embed" in _inference_deployments(docs),
            "pplx_page_embed" in _service_urls(docs),
        )

    assert rendered == {
        "None": (False, False),
        "values.k3s.yaml": (False, False),
        "('values.k3s.yaml', 'values.rocm.yaml')": (True, True),
    }


def test_the_rocm_document_default_needs_the_page_embedder():
    """The overlay's document default embeds pages with pplx_page_embed, so
    the overlay without that service is refused."""
    stderr = _composition_failure(
        ("values.rocm.yaml",), "inference.pplx_page_embed.enabled=false"
    )

    assert stderr == (
        "config.defaultProfiles.document=document_pplx_page_mv binds "
        "inference_services.embedding to pplx_page_embed: set "
        "inference.pplx_page_embed.enabled=true or "
        "inference.pplx_page_embed.externalUrl"
    ), stderr


@pytest.mark.parametrize(
    "values, device, cpu_request",
    [
        ("values.k3s.yaml", "cpu", "1"),
        (("values.k3s.yaml", "values.rocm.yaml"), "rocm", "500m"),
    ],
    ids=["k3s", "k3s-rocm"],
)
def test_an_enabled_page_embedder_serves_its_pinned_checkpoint_on_its_device(
    values, device, cpu_request
):
    """Enabled, the page embedder runs the image built for the overlay's
    device, warms and serves the checkpoint the spec and the server both pin
    with the Hub offline, keeps the model's own code out of the shared model
    cache, and holds its memory request at its limit."""
    spec = get_inference_service_spec("pplx_page_embed")
    base = _values("values.yaml")["inference"]["pplx_page_embed"]
    overlay = _values("values.k3s.yaml")["inference"]["pplx_page_embed"]
    docs = _render("inference.pplx_page_embed.enabled=true", values=values)
    deps = _inference_deployments(docs)
    pod = deps["pplx_page_embed"]["spec"]["template"]["spec"]
    container = pod["containers"][0]
    gpu = device == "rocm"

    assert (spec.model_id, spec.model_revision) == (
        pplx_page_server.MODEL_ID,
        pplx_page_server.MODEL_REVISION,
    )
    assert container["image"] == (
        f"{DEVICE_IMAGE_BUILDS['pplx_page_embed'][0][device]}:"
        f"{overlay['imagesByDevice'][device]['tag']}"
    )
    assert container["imagePullPolicy"] == "Never"
    assert _inference_env(deps, "pplx_page_embed") == {
        "HOST": "0.0.0.0",
        "PORT": "8080",
        "HF_HOME": "/root/.cache/huggingface",
        "DEVICE": "cuda" if gpu else "cpu",
        "HF_HUB_OFFLINE": "1",
        "HF_MODULES_CACHE": "/tmp/hf_modules",
        "MODEL_NAME": spec.model_id,
        "MODEL_REVISION": spec.model_revision,
    }
    assert [m["mountPath"] for m in container["volumeMounts"]] == (
        ["/root/.cache/huggingface", "/dev/kfd", "/dev/dri", "/dev/shm"]
        if gpu
        else ["/root/.cache/huggingface"]
    )

    warm = next(c for c in pod["initContainers"] if c["name"] == "model-warm")
    warm_env = {e["name"]: e.get("value") for e in warm["env"]}
    assert (warm_env["MODEL"], warm_env["REVISION"]) == (
        spec.model_id,
        spec.model_revision,
    )

    assert container["readinessProbe"]["httpGet"] == {"path": "/health", "port": 8080}
    assert container["resources"] == {
        "limits": {"cpu": "4", "memory": "6Gi"},
        "requests": {"cpu": cpu_request, "memory": "6Gi"},
    }
    assert base["enabled"] is False
    assert _service_urls(docs)["pplx_page_embed"] == (
        "http://cogniverse-pplx-page-embed:8080"
    )


def test_k3s_overlay_serves_the_gliclass_router_with_its_pinned_checkpoint():
    """The gateway's index router runs from the locally built image, warms
    and serves the checkpoint the spec and the server both pin, reaches MinIO
    for s3:// adapters through the chart's own secret, and holds its weights
    and 16 adapter slots under concurrent requests in a pod whose memory
    request equals its limit, with glibc's malloc arenas capped."""
    spec = get_inference_service_spec("gliclass")
    base = _values("values.yaml")["inference"]["gliclass"]
    overlay = _values("values.k3s.yaml")["inference"]["gliclass"]
    docs = _render(values="values.k3s.yaml")
    deps = _inference_deployments(docs)
    pod = deps["gliclass"]["spec"]["template"]["spec"]
    container = pod["containers"][0]

    assert (spec.model_id, spec.model_revision) == (
        gliclass_server.MODEL_ID,
        gliclass_server.MODEL_REVISION,
    )
    assert container["image"] == (
        f"{DEVICE_IMAGE_BUILDS['gliclass'][0]['cpu']}:"
        f"{overlay['imagesByDevice']['cpu']['tag']}"
    )
    assert container["imagePullPolicy"] == "Never"
    env = _inference_env(deps, "gliclass")
    assert env["DEVICE"] == "cpu"
    assert (env["MODEL_NAME"], env["MODEL_REVISION"]) == (
        spec.model_id,
        spec.model_revision,
    )
    assert env["HF_HUB_OFFLINE"] == "1"
    assert env["PORT"] == str(base["service"]["port"])
    assert env["MALLOC_ARENA_MAX"] == "2"
    assert [e for e in container["env"] if e["name"].startswith("MINIO_")] == [
        {"name": "MINIO_ENDPOINT", "value": "http://cogniverse-minio:9000"},
        {
            "name": "MINIO_ACCESS_KEY",
            "valueFrom": {
                "secretKeyRef": {"name": "cogniverse-minio", "key": "rootUser"}
            },
        },
        {
            "name": "MINIO_SECRET_KEY",
            "valueFrom": {
                "secretKeyRef": {"name": "cogniverse-minio", "key": "rootPassword"}
            },
        },
    ]

    warm = next(c for c in pod["initContainers"] if c["name"] == "model-warm")
    warm_env = {e["name"]: e.get("value") for e in warm["env"]}
    assert (warm_env["MODEL"], warm_env["REVISION"]) == (
        spec.model_id,
        spec.model_revision,
    )

    assert container["readinessProbe"]["httpGet"] == {
        "path": "/health",
        "port": base["service"]["port"],
    }
    resources = container["resources"]
    assert (resources["requests"]["memory"], resources["limits"]["memory"]) == (
        "4224Mi",
        "4224Mi",
    )
    assert _service_urls(docs)["gliclass"] == (
        f"http://cogniverse-gliclass:{base['service']['port']}"
    )


def test_enabled_code_colbert_pylate_pins_lateon_code_edge():
    deps = _inference_deployments(_render("inference.code_colbert_pylate.enabled=true"))
    container = deps["code_colbert_pylate"]["spec"]["template"]["spec"]["containers"][0]
    assert container["image"] == "cogniverse/pylate:0.1.0"
    env = {e["name"]: e.get("value") for e in container.get("env", [])}
    assert env["MODEL_NAME"] == "lightonai/LateOn-Code-edge"
    assert env["MODEL_REVISION"] == "07ef20f406c86badca122464808f4cac2f6e4b25"


def test_default_inference_service_urls_name_the_running_services():
    urls = _service_urls(_render())
    assert urls == {
        "gliner": "http://cogniverse-gliner:8080",
        "vllm_asr": "http://cogniverse-vllm-asr:8000",
        "vllm_llm_student": "http://cogniverse-vllm-llm-student:8000",
        "vllm_omni_embed": "http://cogniverse-vllm-omni-embed:8000",
    }


def test_enabling_code_adds_one_service():
    """code_colbert_pylate adds one pod alongside the defaults."""
    docs = _render("inference.code_colbert_pylate.enabled=true")
    deps = _inference_deployments(docs)
    assert set(deps.keys()) == {
        "gliner",
        "vllm_asr",
        "vllm_llm_student",
        "vllm_llm_teacher",
        "vllm_omni_embed",
        "code_colbert_pylate",
    }
    assert deps["vllm_omni_embed"]["metadata"]["name"] == "cogniverse-vllm-omni-embed"
    assert (
        deps["code_colbert_pylate"]["metadata"]["name"]
        == "cogniverse-code-colbert-pylate"
    )


def test_enabling_code_adds_to_url_map():
    urls = _service_urls(_render("inference.code_colbert_pylate.enabled=true"))
    assert urls == {
        "code_colbert_pylate": "http://cogniverse-code-colbert-pylate:8000",
        "gliner": "http://cogniverse-gliner:8080",
        "vllm_asr": "http://cogniverse-vllm-asr:8000",
        "vllm_llm_student": "http://cogniverse-vllm-llm-student:8000",
        "vllm_omni_embed": "http://cogniverse-vllm-omni-embed:8000",
    }


def test_overriding_one_service_model_does_not_affect_another():
    """Overriding one service's model must not bleed into a sibling pod."""
    docs = _render(
        *TEXT_MODELS_ON,
        "inference.colbert_pylate.model=lightonai/Reason-ModernColBERT",
    )
    deps = _inference_deployments(docs)

    def _env(service: str) -> dict:
        container = deps[service]["spec"]["template"]["spec"]["containers"][0]
        return {e["name"]: e.get("value") for e in container.get("env", [])}

    assert _env("colbert_pylate")["MODEL_NAME"] == "lightonai/Reason-ModernColBERT"
    assert _env("code_colbert_pylate")["MODEL_NAME"] == "lightonai/LateOn-Code-edge"


def test_denseon_serves_via_vllm_embed():
    """The denseon service serves DenseOn via vLLM's dense embed runner."""
    deps = _inference_deployments(_render("inference.denseon.enabled=true"))
    container = deps["denseon"]["spec"]["template"]["spec"]["containers"][0]
    assert container["image"].startswith("vllm/vllm-openai")
    args = container["args"]
    assert "lightonai/DenseOn" in args
    assert "serve" in args
    assert "--convert" in args and args[args.index("--convert") + 1] == "embed"
    assert "--hf-overrides" not in args  # dense, no multi-vector arch override
    env = {e["name"]: e.get("value") for e in container.get("env", [])}
    assert "MODEL_NAME" not in env


def test_disabling_colbert_pylate_drops_service_and_url():
    docs = _render(
        "inference.colbert_pylate.enabled=false", "config.defaultProfiles.document="
    )
    deps = _inference_deployments(docs)
    assert "colbert_pylate" not in deps
    assert "colbert_pylate" not in _service_urls(docs)


@pytest.mark.colpali
def test_vllm_colpali_serves_tomoro_token_embed():
    docs = _render("inference.vllm_colpali.enabled=true")
    dep = _inference_deployments(docs)["vllm_colpali"]
    c = dep["spec"]["template"]["spec"]["containers"][0]
    # Pinned image, not a floating ``latest`` or ``nightly``: a stale cached
    # floating tag silently serves whatever vLLM it was pulled at.
    assert c["image"] == f"vllm/vllm-openai-cpu:{VLLM_IMAGE_TAG}"
    args = c["args"]
    assert "TomoroAI/tomoro-colqwen3-embed-4b" in args
    assert args[args.index("--runner") + 1] == "pooling"
    assert args[args.index("--convert") + 1] == "embed"
    # qwen3_vl's ViT tower OOMs vLLM's startup profiler on a worst-case
    # video buffer unless video multimodal input is disabled.
    assert args[args.index("--limit-mm-per-prompt") + 1] == '{"video":0,"image":1}'


def _vllm_image_tags(node, found: list[tuple[str, str]]) -> list[tuple[str, str]]:
    if isinstance(node, dict):
        repository = node.get("repository")
        if isinstance(repository, str) and repository.startswith("vllm/vllm-openai"):
            found.append((repository, node.get("tag")))
        for value in node.values():
            _vllm_image_tags(value, found)
    elif isinstance(node, list):
        for item in node:
            _vllm_image_tags(item, found)
    return found


def test_every_vllm_image_in_every_values_file_runs_the_pinned_build():
    """Every CPU and CUDA vLLM service runs one vLLM build and every ROCm one
    the ROCm release. The chart pins each as a literal in the values files and
    the audio image pins them as its bases, so each literal is compared
    against the constants the Modal apps and the chart read."""
    images = {
        name: sorted(
            _vllm_image_tags(yaml.safe_load((CHART_PATH / name).read_text()), [])
        )
        for name in (
            "values.yaml",
            "values.cpu.yaml",
            "values.cuda.yaml",
            "values.rocm.yaml",
        )
    }
    audio_bases = re.findall(
        r"^ARG (\w+_BASE)=(\S+)$",
        (REPO_ROOT / "deploy" / "vllm_audio" / "Dockerfile").read_text(),
        re.MULTILINE,
    )

    assert images == {
        "values.yaml": [("vllm/vllm-openai-cpu", VLLM_IMAGE_TAG)] * 6,
        "values.cpu.yaml": [],
        "values.cuda.yaml": [("vllm/vllm-openai", VLLM_IMAGE_TAG)] * 3,
        "values.rocm.yaml": [("vllm/vllm-openai-rocm", VLLM_ROCM_IMAGE_TAG)] * 7,
    }
    assert audio_bases == [
        ("CPU_BASE", f"vllm/vllm-openai-cpu:{VLLM_IMAGE_TAG}"),
        ("CUDA_BASE", f"vllm/vllm-openai:{VLLM_IMAGE_TAG}"),
        ("ROCM_BASE", f"vllm/vllm-openai-rocm:{VLLM_ROCM_IMAGE_TAG}"),
    ]


def test_inference_readiness_has_no_fixed_cold_start_delay():
    docs = _render(
        "inference.vllm_colpali.enabled=true",
        "inference.code_colbert_pylate.enabled=true",
        "inference.vllm_llm_student.enabled=true",
        "inference.vllm_llm_teacher.enabled=true",
        "inference.clap_embed.enabled=true",
        "inference.face_embed.enabled=true",
    )
    deployments = _inference_deployments(docs)

    probes = {
        name: deployment["spec"]["template"]["spec"]["containers"][0]["readinessProbe"]
        for name, deployment in deployments.items()
    }
    engine_ready = {
        "exec": {
            "command": [
                "python3",
                "-S",
                "/opt/engine-probe/engine_probe.py",
                "readiness",
            ]
        },
        "periodSeconds": 10,
        "timeoutSeconds": 10,
        "failureThreshold": 3,
    }
    on_engine = {name: probe for name, probe in probes.items() if "exec" in probe}
    on_health = {name: probe for name, probe in probes.items() if "httpGet" in probe}

    assert on_engine == dict.fromkeys(
        [
            "vllm_colpali",
            "vllm_llm_student",
            "vllm_llm_teacher",
            "vllm_omni_embed",
            "vllm_asr",
        ],
        engine_ready,
    )
    assert {name: probe["httpGet"] for name, probe in on_health.items()} == {
        "code_colbert_pylate": {"path": "/health", "port": 8000},
        "clap_embed": {"path": "/health", "port": 8000},
        "face_embed": {"path": "/health", "port": 8000},
        "gliner": {"path": "/health", "port": 8080},
    }
    assert {
        name: probe["initialDelaySeconds"] for name, probe in on_health.items()
    } == dict.fromkeys(on_health, 0)


def test_vllm_llm_student_allows_keyframe_images():
    """The answer/student LLM accepts up to 4 still images per prompt — the
    keyframes the multimodal generation agents attach — while keeping video at
    0. Profiling the video encoder cache is what blows startup memory; a few
    still images is bounded. image must stay >= the agents' max_keyframes_to_llm."""
    docs = _render("inference.vllm_llm_student.enabled=true")
    c = _inference_deployments(docs)["vllm_llm_student"]["spec"]["template"]["spec"][
        "containers"
    ][0]
    args = c["args"]
    assert args[args.index("--limit-mm-per-prompt") + 1] == '{"video":0,"image":4}'


_STUDENT_DRAFT_ARGS = [
    "--speculative-config",
    json.dumps(
        {
            "model": INFERENCE_SERVICE_SPECS["vllm_llm_student"].draft_model_id,
            "num_speculative_tokens": 4,
            "revision": INFERENCE_SERVICE_SPECS[
                "vllm_llm_student"
            ].draft_model_revision,
        },
        separators=(",", ":"),
    ),
]


@pytest.mark.parametrize(
    ("values", "serving_args"),
    [
        (
            None,
            [
                "--max-model-len",
                "16384",
                "--enforce-eager",
                "--max-num-seqs",
                "1",
                "--limit-mm-per-prompt",
                '{"video":0,"image":4}',
                "--mm-processor-cache-gb",
                "0",
                "--reasoning-parser",
                "gemma4",
            ],
        ),
        (
            ("values.k3s.yaml", "values.rocm.yaml"),
            [
                "--max-model-len",
                "16384",
                "--gpu-memory-utilization",
                "0.22",
                "--max-num-seqs",
                "8",
                "--limit-mm-per-prompt",
                '{"video":0,"image":4}',
                "--mm-processor-cache-gb",
                "0",
                "--reasoning-parser",
                "gemma4",
                "--attention-backend",
                "ROCM_RDNA_ATTN",
                "--block-size",
                "16",
                *_STUDENT_DRAFT_ARGS,
            ],
        ),
        (
            ("values.k3s.yaml", "values.rocm.yaml", "values.rocm-fast-reading.yaml"),
            [
                "--max-model-len",
                "16384",
                "--gpu-memory-utilization",
                "0.43",
                "--max-num-seqs",
                "8",
                "--max-num-batched-tokens",
                "8192",
                "--kernel-config",
                '{"rdna_hybrid_w4a16_prefill_dequant":"enable"}',
                "--limit-mm-per-prompt",
                '{"video":0,"image":4}',
                "--mm-processor-cache-gb",
                "0",
                "--reasoning-parser",
                "gemma4",
                "--attention-backend",
                "ROCM_RDNA_ATTN",
                "--block-size",
                "16",
                *_STUDENT_DRAFT_ARGS,
            ],
        ),
        (
            ("values.k3s.yaml", "values.cuda.yaml"),
            [
                "--max-model-len",
                "16384",
                "--limit-mm-per-prompt",
                '{"video":0,"image":4}',
                "--mm-processor-cache-gb",
                "0",
                "--reasoning-parser",
                "gemma4",
            ],
        ),
    ],
    ids=["base", "rocm", "rocm-fast-reading", "cuda"],
)
def test_vllm_llm_student_keeps_no_multimodal_processor_cache(values, serving_args):
    """Every keyframe the student describes is a new image, so vLLM's default
    processor cache never hits and only grows the pod's memory; the student
    runs with it off."""
    docs = _render("inference.vllm_llm_student.enabled=true", values=values)
    args = _inference_deployments(docs)["vllm_llm_student"]["spec"]["template"]["spec"][
        "containers"
    ][0]["args"]
    assert args == [
        "serve",
        "google/gemma-4-12B-it-qat-w4a16-ct",
        "--revision",
        "1d2c2d7f2466070e69d6fb3fd5ce9a7d75f2f6ee",
        "--host",
        "0.0.0.0",
        "--port",
        "8000",
        "--enable-server-load-tracking",
        *serving_args,
    ]


def test_vllm_asr_enabled_by_default():
    """vllm_asr ships enabled in base values.yaml because the default
    video-ingestion profiles hard-require transcription. Operators that
    never ingest video can disable it explicitly."""
    deps = _inference_deployments(_render())
    assert "vllm_asr" in deps
    assert _service_urls(_render())["vllm_asr"] == "http://cogniverse-vllm-asr:8000"


def test_disabling_vllm_asr_drops_service_and_url():
    docs = _render("inference.vllm_asr.enabled=false")
    deps = _inference_deployments(docs)
    assert "vllm_asr" not in deps
    assert "vllm_asr" not in _service_urls(docs)


def test_vllm_asr_serves_whisper_turbo_transcription():
    """When enabled, vllm_asr serves openai/whisper-large-v3-turbo via the
    transcription runner and gets a resolvable URL in the service map."""
    docs = _render("inference.vllm_asr.enabled=true")
    dep = _inference_deployments(docs)["vllm_asr"]
    assert dep["metadata"]["name"] == "cogniverse-vllm-asr"
    c = dep["spec"]["template"]["spec"]["containers"][0]
    # The audio packages are baked into the image; the pod runs vLLM directly.
    assert c["image"] == "cogniverse/vllm-audio-cpu:0.1.0"
    assert c["command"] == ["vllm"]
    assert c["args"][:2] == ["serve", "openai/whisper-large-v3-turbo"]
    assert c["args"][-4:] == ["--runner", "generate", "--max-model-len", "448"]
    urls = _service_urls(docs)
    assert urls["vllm_asr"] == "http://cogniverse-vllm-asr:8000"


def test_denseon_uses_vllm_embed_engine():
    docs = _render(
        "inference.denseon.enabled=true",
        "inference.denseon.engine=vllm_embed",
        "inference.denseon.model=lightonai/DenseOn",
    )
    c = _inference_deployments(docs)["denseon"]["spec"]["template"]["spec"][
        "containers"
    ][0]
    assert c["image"].startswith("vllm/vllm-openai")
    args = " ".join(c["args"])
    assert "lightonai/DenseOn" in args and "serve" in args
    assert "--hf-overrides" not in args  # dense, no arch override


def test_service_keys_in_url_map_match_deployment_names():
    """Every deployed service that runs a pod has a matching URL entry; the
    on-demand teacher (replicaCount 0) is deployed but has none."""
    docs = _render(
        "inference.code_colbert_pylate.enabled=true",
        "inference.vllm_colpali.enabled=true",
    )
    deps = _inference_deployments(docs)
    urls = _service_urls(docs)
    on_demand = {key for key, d in deps.items() if d["spec"]["replicas"] == 0}
    assert on_demand == {"vllm_llm_teacher"}
    assert set(deps.keys()) - on_demand == set(urls.keys())
    for key in urls:
        # cogniverse-<key-kebabcased>
        kebab = key.replace("_", "-")
        assert urls[key].startswith(f"http://cogniverse-{kebab}")


def test_k3s_exposes_every_stateless_inference_service_on_a_unique_node_port():
    docs = _render(
        "inference.vllm_colpali.enabled=true",
        *TEXT_MODELS_ON,
        "inference.vllm_llm_student.enabled=true",
        "inference.clap_embed.enabled=true",
        "inference.face_embed.enabled=true",
        "inference.vllm_omni_embed.enabled=true",
        values="values.k3s.yaml",
    )
    services = _inference_services(docs)
    expected_ports = {
        "vllm_colpali": 29001,
        "colbert_pylate": 29002,
        "code_colbert_pylate": 29004,
        "vllm_asr": 29005,
        "denseon": 29006,
        "gliner": 29007,
        "clap_embed": 29008,
        "face_embed": 29009,
        "vllm_llm_student": 29010,
        "vllm_omni_embed": 29003,
    }

    actual_ports = {}
    for key in expected_ports:
        service = services[key]
        assert service["spec"]["type"] == "NodePort", key
        actual_ports[key] = service["spec"]["ports"][0]["nodePort"]

    assert actual_ports == expected_ports
    assert len(set(actual_ports.values())) == len(actual_ports)


def _rendered_chart_config() -> dict:
    """Parse the config.json the chart renders into the runtime ConfigMap."""
    docs = _render("runtime.qualityMonitor.tenantId=test-tenant")
    cm = next(
        d
        for d in docs
        if d.get("kind") == "ConfigMap" and "config.json" in (d.get("data") or {})
    )
    return json.loads(cm["data"]["config.json"])


def _normalize_profiles(profiles: dict) -> dict:
    """Strip the deploy-specific VLM endpoint before comparing. The chart's
    config.json is ``tpl``-rendered: ``vlm_endpoint`` is injected as the
    in-cluster vLLM ``/v1`` URL, while local leaves it empty for the operator
    to set. That field differs by design; every other field (models,
    inference_services, all other strategies) stays strict, so real
    profile/model drift is still caught."""
    normalized = copy.deepcopy(profiles)
    for profile in normalized.values():
        params = (profile.get("strategies", {}).get("description", {}) or {}).get(
            "params", {}
        )
        params.pop("vlm_endpoint", None)
    return normalized


def test_chart_config_profiles_match_local_config():
    """The chart-bundled config.json (what the deployed runtime reads) must
    carry the SAME backend.profiles as configs/config.json (what local/tests
    use), modulo deploy-specific VLM endpoint injection. Drift here ships a
    stale model to the cluster and crashes the runtime's
    validate_inference_services on startup — the colpali-v1.3 vs Tomoro
    mismatch this test guards against."""
    local = json.loads((REPO_ROOT / "configs" / "config.json").read_text())
    chart = _rendered_chart_config()
    assert _normalize_profiles(chart["backend"]["profiles"]) == _normalize_profiles(
        local["backend"]["profiles"]
    )


@pytest.mark.colpali
def test_chart_visual_profiles_serve_tomoro():
    """Every col* visual profile in the deployed config must bind vllm_colpali
    to Tomoro ColQwen3 — the model the chart actually serves."""
    chart = _rendered_chart_config()
    visual = {
        "video_colpali_smol500_mv_frame",
        "image_colpali_mv",
        "document_visual_colpali",
        "video_colqwen_omni_mv_chunk_30s",
    }
    profiles = chart["backend"]["profiles"]
    for name in visual:
        p = profiles[name]
        assert p["embedding_model"] == "TomoroAI/tomoro-colqwen3-embed-4b", name
        assert p["inference_services"]["embedding"] == "vllm_colpali", name


# Document token pooling factor each shipped visual profile declares: 1, no
# pooling, for all four. On the exported production frame corpus and golden
# set, pooling at factor 3 lowered MRR and R@1 of every binary-MaxSim strategy
# with paired 95% CIs below zero (binary_binary MRR -0.052, hybrid_binary_bm25
# -0.056, hybrid_bm25_binary -0.051), and at factor 2 the two binary hybrids
# still lost MRR (-0.028, -0.030). The chunk corpus (34 documents) was level
# with its binary strategies trending the same way, and the image and
# document-visual profiles have no evaluation corpus.
SHIPPED_TOKEN_POOL_FACTORS = dict.fromkeys(sorted(COLPALI_PROFILES), 1)


@pytest.mark.colpali
def test_shipped_visual_profiles_declare_their_token_pool_factor():
    local = json.loads((REPO_ROOT / "configs" / "config.json").read_text())
    example = json.loads(
        (REPO_ROOT / "configs" / "examples" / "config.example.json").read_text()
    )
    chart = _rendered_chart_config()

    for name, config in (("local", local), ("chart", chart), ("example", example)):
        profiles = config["backend"]["profiles"]
        declared = {
            profile: profiles[profile]["model_config"]["token_pool_factor"]
            for profile in SHIPPED_TOKEN_POOL_FACTORS
            if profile in profiles
        }
        expected = {
            profile: factor
            for profile, factor in SHIPPED_TOKEN_POOL_FACTORS.items()
            if profile in profiles
        }
        assert declared == expected, name
    assert set(SHIPPED_TOKEN_POOL_FACTORS) <= set(local["backend"]["profiles"])
    assert set(SHIPPED_TOKEN_POOL_FACTORS) <= set(chart["backend"]["profiles"])


@pytest.mark.colpali
def test_shipped_video_chunk_profile_has_one_exact_colqwen3_contract():
    profile_name = "video_colqwen_omni_mv_chunk_30s"
    local = json.loads((REPO_ROOT / "configs" / "config.json").read_text())
    example = json.loads(
        (REPO_ROOT / "configs" / "examples" / "config.example.json").read_text()
    )
    chart = _rendered_chart_config()

    profiles = tuple(
        config["backend"]["profiles"][profile_name]
        for config in (local, chart, example)
    )
    for profile in profiles:
        assert profile["description"] == (
            "ColQwen3 visual document retrieval served by the Cogniverse ColPali "
            "service. 320-dim per-patch multi-vector embeddings."
        )
        assert profile["embedding_model"] == "TomoroAI/tomoro-colqwen3-embed-4b"
        assert profile["model_config"] == {"token_pool_factor": 1}
        assert profile["model_loader"] == "colqwen"
        assert profile["inference_services"] == {
            "embedding": "vllm_colpali",
            "transcription": "vllm_asr",
            "voice_detection": "clap_embed",
        }
        assert profile["schema_config"] == {
            "schema_name": profile_name,
            "model_name": "ColQwen3",
            "num_patches": 1024,
            "embedding_dim": 320,
            "binary_dim": 40,
        }


# values.rocm.yaml and values.cuda.yaml select the 30-second chunk profile.
_DEFAULT_VIDEO_PROFILE = "video_embeddinggemma2_sv_chunk_30s"
# Keyframes embedded by ColPali, each described by VLMDescriptionStrategy at the
# student endpoint.
(_FRAME_VIDEO_PROFILE,) = {p for p in COLPALI_PROFILES if p.endswith("_mv_frame")}
_COLPALI_ON = "inference.vllm_colpali.enabled=true"
_FRAME_PROFILE_ON_ROCM = (
    _COLPALI_ON,
    f"config.defaultProfiles.video={_FRAME_VIDEO_PROFILE}",
)


def _chart_config(docs: list[dict]) -> dict:
    cm = next(
        d
        for d in docs
        if d.get("kind") == "ConfigMap" and "config.json" in (d.get("data") or {})
    )
    return json.loads(cm["data"]["config.json"])


def _shipped_default_profiles() -> dict:
    local = json.loads((REPO_ROOT / "configs" / "config.json").read_text())
    return local["backend"]["default_profiles"]


def test_base_values_select_no_video_or_audio_profile():
    """The base values run neither the describing model nor the voice
    detector, so they select no video or audio profile rather than one
    something undeployed serves."""
    config = _chart_config(_render())

    assert _values("values.yaml")["config"]["defaultProfiles"] == {
        "video": "",
        "image": "image_embeddinggemma2_sv",
        "audio": "",
        "document": "document_text_embeddinggemma2_sv",
        "code": "code_embeddinggemma2_sv",
        "wiki": "wiki_semantic",
    }
    assert _values("values.yaml")["config"]["defaultProfilesBeside"] == {}
    assert config["backend"]["default_profiles"] == {
        "image": {"profile": "image_embeddinggemma2_sv"},
        "document": {"profile": "document_text_embeddinggemma2_sv"},
        "code": {"profile": "code_embeddinggemma2_sv"},
        "wiki": {"profile": "wiki_semantic"},
    }
    assert "active_video_profile" not in config
    assert resolve_default_profile(config) is None


def test_rocm_overlay_selects_the_shipped_default_video_and_image_profiles():
    """The overlay selects the video and image defaults configs/config.json
    ships. The selection names the profile only; the ranking is the profile's
    default_ranking."""
    config = _chart_config(_render(values="values.rocm.yaml"))
    shipped = _shipped_default_profiles()

    assert {modality: shipped[modality] for modality in ("video", "image")} == {
        "video": {"profile": _DEFAULT_VIDEO_PROFILE},
        "image": {"profile": "image_embeddinggemma2_sv"},
    }
    assert config["backend"]["default_profiles"] == shipped
    assert shipped == {
        "video": {"profile": _DEFAULT_VIDEO_PROFILE},
        "image": {"profile": "image_embeddinggemma2_sv"},
        "audio": {"profile": "audio_clap_embeddinggemma2"},
        "document": {
            "profile": "document_pplx_page_mv",
            "beside": ["document_text_embeddinggemma2_sv"],
        },
        "code": {"profile": "code_embeddinggemma2_sv"},
        "wiki": {"profile": "wiki_semantic"},
    }
    assert config["active_video_profile"] == _DEFAULT_VIDEO_PROFILE
    assert resolve_default_profile(config) == _DEFAULT_VIDEO_PROFILE


_STUDENT_API_BASE = "https://student.example.com/v1"
_PROD_SECRETS = (
    "minio.rootPassword=test-minio",
    "openshell.server.sshHandshakeSecret=test-handshake",
    "phoenix.postgres.auth.password=test-postgres",
    "redis.auth.password=test-redis",
)
_VISUAL_SERVICES = {"vllm_colpali", "vllm_asr", "vllm_llm_student"}


def _cli_values_stack(
    backend: str | None, *, use_k3d: bool, serving: str = LLM_SERVING_LOCAL
) -> tuple[str, ...]:
    """The values files ``cogniverse up`` composes, in its order."""
    return tuple(
        path.name
        for path in compose_values_files(
            use_k3d=use_k3d, backend=backend, serving=serving
        )
    )


def test_cli_values_stacks_name_the_composed_files():
    """An existing cluster gets values.prod.yaml alone whatever the host's
    device and serving mode; k3d layers both overlays on values.k3s.yaml."""
    assert _cli_values_stack("rocm", use_k3d=False, serving=LLM_SERVING_MODAL) == (
        "values.prod.yaml",
    )
    assert _cli_values_stack("rocm", use_k3d=True, serving=LLM_SERVING_MODAL) == (
        "values.k3s.yaml",
        "values.rocm.yaml",
        "values.modal-llm.yaml",
    )
    assert _cli_values_stack("cpu", use_k3d=True) == (
        "values.k3s.yaml",
        "values.cpu.yaml",
    )
    assert _cli_values_stack("mps", use_k3d=True) == ("values.k3s.yaml",)


def _composition_failure(values: tuple[str, ...], *set_args: str) -> str:
    """The message the configmap's validation refuses a composition with."""
    cmd = ["helm", "template", "cogniverse", str(CHART_PATH)]
    for values_file in values:
        cmd.extend(["-f", str(CHART_PATH / values_file)])
    cmd.extend(["--set", "runtime.qualityMonitor.tenantId=test-tenant"])
    for arg in set_args:
        cmd.extend(["--set", arg])
    result = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert result.returncode != 0, (
        "chart rendered instead of refusing:\n" + result.stdout[:2000]
    )
    first_line = result.stderr.strip().splitlines()[0]
    prefix = "Error: execution error at (cogniverse/templates/configmap.yaml:2:4): "
    assert first_line.startswith(prefix), result.stderr
    return first_line.removeprefix(prefix)


def _description_endpoint(config: dict, profile: str) -> str:
    strategies = config["backend"]["profiles"][profile]["strategies"]
    assert strategies["description"]["class"] == "VLMDescriptionStrategy"
    return strategies["description"]["params"]["vlm_endpoint"]


def _served_model_arg(deployment: dict) -> str:
    """The model id ``vllm serve`` is given, in list or shell-script form."""
    container = deployment["spec"]["template"]["spec"]["containers"][0]
    tokens = [
        token
        for part in [*container.get("command", []), *container.get("args", [])]
        for token in shlex.split(part.replace("\\\n", " "))
    ]
    return tokens[tokens.index("serve") + 1]


_ROCM_MODAL_STACKS = pytest.mark.parametrize(
    "values",
    [
        _cli_values_stack("rocm", use_k3d=True, serving=LLM_SERVING_MODAL),
        # Operator helm composition; the CLI never layers overlays on prod.
        ("values.prod.yaml", "values.rocm.yaml", "values.modal-llm.yaml"),
    ],
    ids=["cli-k3d-rocm-modal", "operator-prod-rocm-modal"],
)


@_ROCM_MODAL_STACKS
def test_rocm_composition_with_the_external_student_serves_its_default_video_profile(
    values: tuple[str, ...],
):
    """ROCm embedders in-cluster, the one chat model external: it describes
    the chunks of the 30-second default from its own address, and in-cluster
    pods serve the rest."""
    docs = _render(*_PROD_SECRETS, values=values)
    config = _chart_config(docs)
    deployments = _inference_deployments(docs)
    profile = config["backend"]["profiles"][_DEFAULT_VIDEO_PROFILE]

    assert resolve_default_profile(config) == _DEFAULT_VIDEO_PROFILE
    assert profile["inference_services"] == {
        "embedding": "vllm_omni_embed",
        "transcription": "vllm_asr",
        "description": "vllm_llm_student",
        "voice_detection": "clap_embed",
    }
    assert {
        key: _service_urls(docs)[key] for key in profile["inference_services"].values()
    } == {
        "vllm_omni_embed": "http://cogniverse-vllm-omni-embed:8000",
        "vllm_asr": "http://cogniverse-vllm-asr:8000",
        "vllm_llm_student": _values("values.modal-llm.yaml")["runtime"]["primaryLLM"][
            "apiBase"
        ].removesuffix("/v1"),
        "clap_embed": "http://cogniverse-clap-embed:8000",
    }
    # Every service the profile binds but the chat model runs a pod here.
    assert sorted(set(deployments) & set(profile["inference_services"].values())) == [
        "clap_embed",
        "vllm_asr",
        "vllm_omni_embed",
    ]
    assert _VISUAL_SERVICES & set(deployments) == {"vllm_asr"}
    assert {
        key: _served_model_arg(deployments[key])
        for key in ("vllm_omni_embed", "vllm_asr")
    } == {
        "vllm_omni_embed": profile["embedding_model"],
        "vllm_asr": profile["strategies"]["transcription"]["params"]["model"],
    }
    assert profile["strategies"]["description"] == {
        "class": "ChunkDescriptionStrategy",
        "params": {},
    }


@pytest.mark.colpali
@_ROCM_MODAL_STACKS
def test_rocm_composition_with_the_external_student_serves_the_selected_frame_profile(
    values: tuple[str, ...],
):
    """ColPali in the pro model's place serves the frame profile, and the
    external student describes its frames."""
    docs = _render(*_PROD_SECRETS, *_FRAME_PROFILE_ON_ROCM, values=values)
    config = _chart_config(docs)
    deployments = _inference_deployments(docs)
    profile = config["backend"]["profiles"][_FRAME_VIDEO_PROFILE]

    assert resolve_default_profile(config) == _FRAME_VIDEO_PROFILE
    assert profile["inference_services"] == {
        "embedding": "vllm_colpali",
        "transcription": "vllm_asr",
        "voice_detection": "clap_embed",
    }
    assert {
        key: _service_urls(docs)[key] for key in profile["inference_services"].values()
    } == {
        "vllm_colpali": "http://cogniverse-vllm-colpali:8000",
        "vllm_asr": "http://cogniverse-vllm-asr:8000",
        "clap_embed": "http://cogniverse-clap-embed:8000",
    }
    # Every service the profile binds is served by a pod of this composition.
    assert sorted(set(deployments) & set(profile["inference_services"].values())) == [
        "clap_embed",
        "vllm_asr",
        "vllm_colpali",
    ]
    assert _VISUAL_SERVICES & set(deployments) == {"vllm_colpali", "vllm_asr"}
    assert {
        key: _served_model_arg(deployments[key]) for key in ("vllm_colpali", "vllm_asr")
    } == {
        "vllm_colpali": profile["embedding_model"],
        "vllm_asr": profile["strategies"]["transcription"]["params"]["model"],
    }
    assert (
        _description_endpoint(config, _FRAME_VIDEO_PROFILE)
        == _values("values.modal-llm.yaml")["runtime"]["primaryLLM"]["apiBase"]
    )


_CPU_VIDEO_PROFILE = "video_embeddinggemma2_sv_chunk_6s"
_K3S_CPU_DEFAULTS = {
    "video": {"profile": _CPU_VIDEO_PROFILE},
    "audio": {"profile": "audio_clap_embeddinggemma2"},
}


@pytest.mark.parametrize(
    ("values", "voice_detected"),
    [
        # values.k3s.yaml runs clap_embed, the voice detector of the video and
        # audio profiles it selects.
        (_cli_values_stack("cpu", use_k3d=True), _K3S_CPU_DEFAULTS),
        (_cli_values_stack(None, use_k3d=False), {}),
        # Operator helm composition; the CLI never layers overlays on prod.
        (("values.prod.yaml", "values.cpu.yaml"), {}),
    ],
    ids=["cli-k3d-cpu", "cli-prod", "operator-prod-cpu"],
)
def test_cpu_composition_selects_only_profiles_it_serves(
    values: tuple[str, ...], voice_detected: dict
):
    docs = _render(*_PROD_SECRETS, values=values)
    config = _chart_config(docs)

    assert config["backend"]["default_profiles"] == {
        **voice_detected,
        "image": {"profile": "image_embeddinggemma2_sv"},
        "document": {"profile": "document_text_embeddinggemma2_sv"},
        "code": {"profile": "code_embeddinggemma2_sv"},
        "wiki": {"profile": "wiki_semantic"},
    }
    video = voice_detected.get("video", {}).get("profile")
    assert config.get("active_video_profile") == video
    assert resolve_default_profile(config) == video
    assert "vllm_colpali" not in _service_urls(docs)
    deployments = _inference_deployments(docs)
    needed = {
        key
        for entry in config["backend"]["default_profiles"].values()
        for key in config["backend"]["profiles"][entry["profile"]]
        .get("inference_services", {})
        .values()
    }
    assert needed - set(deployments) == set()
    assert _VISUAL_SERVICES & set(deployments) == {"vllm_asr", "vllm_llm_student"}
    assert deployments["vllm_llm_student"]["spec"]["template"]["spec"]["containers"][0][
        "image"
    ] == (f"vllm/vllm-openai-cpu:{VLLM_IMAGE_TAG}")


_CUDA_STACKS = pytest.mark.parametrize(
    "values",
    [
        _cli_values_stack("cuda", use_k3d=True),
        # Operator helm composition; the CLI never layers overlays on prod.
        ("values.prod.yaml", "values.cuda.yaml"),
    ],
    ids=["cli-k3d-cuda", "operator-prod-cuda"],
)


@_CUDA_STACKS
def test_cuda_composition_serves_the_student_on_the_gpu(
    values: tuple[str, ...],
):
    docs = _render(*_PROD_SECRETS, values=values)
    config = _chart_config(docs)
    student = _inference_deployments(docs)["vllm_llm_student"]["spec"]["template"][
        "spec"
    ]

    assert student["containers"][0]["image"] == f"vllm/vllm-openai:{VLLM_IMAGE_TAG}"
    assert student["nodeSelector"] == {"nvidia.com/gpu.present": "true"}
    assert (
        _description_endpoint(config, _FRAME_VIDEO_PROFILE)
        == "http://cogniverse-vllm-llm-student:8000/v1"
    )


@_CUDA_STACKS
def test_cuda_composition_with_an_explicit_student_endpoint_renders(
    values: tuple[str, ...],
):
    docs = _render(
        *_PROD_SECRETS,
        f"runtime.primaryLLM.apiBase={_STUDENT_API_BASE}",
        "inference.vllm_llm_student.enabled=false",
        values=values,
    )
    config = _chart_config(docs)
    deployments = _inference_deployments(docs)
    chunk_services = ("vllm_omni_embed", "vllm_asr", "vllm_llm_student")
    profile = config["backend"]["profiles"][_DEFAULT_VIDEO_PROFILE]

    assert resolve_default_profile(config) == _DEFAULT_VIDEO_PROFILE
    assert profile["inference_services"] == {
        "embedding": "vllm_omni_embed",
        "transcription": "vllm_asr",
        "description": "vllm_llm_student",
        "voice_detection": "clap_embed",
    }
    assert {key: _service_urls(docs)[key] for key in chunk_services} == {
        "vllm_omni_embed": "http://cogniverse-vllm-omni-embed:8000",
        "vllm_asr": "http://cogniverse-vllm-asr:8000",
        "vllm_llm_student": _STUDENT_API_BASE.removesuffix("/v1"),
    }
    assert "vllm_llm_student" not in deployments
    assert [
        deployments[key]["spec"]["template"]["spec"]["nodeSelector"]
        for key in ("vllm_omni_embed", "vllm_asr")
    ] == [{"nvidia.com/gpu.present": "true"}] * 2


@_CUDA_STACKS
def test_cuda_composition_defaults_to_profiles_served_without_colpali(
    values: tuple[str, ...],
):
    """Photos encode on the omni embedder and pages on the page embedder, each
    in-cluster on a GPU node and serving the model its profile names; ColPali
    is not deployed."""
    docs = _render(*_PROD_SECRETS, values=values)
    config = _chart_config(docs)
    profiles = config["backend"]["profiles"]
    deployments = _inference_deployments(docs)

    assert config["backend"]["default_profiles"] == {
        "video": {"profile": _DEFAULT_VIDEO_PROFILE},
        "image": {"profile": "image_embeddinggemma2_sv"},
        "audio": {"profile": "audio_clap_embeddinggemma2"},
        "document": {
            "profile": "document_pplx_page_mv",
            "beside": ["document_text_embeddinggemma2_sv"],
        },
        "code": {"profile": "code_embeddinggemma2_sv"},
        "wiki": {"profile": "wiki_semantic"},
    }
    assert {
        name: profiles[name]["inference_services"]["embedding"]
        for name in ("image_embeddinggemma2_sv", "document_pplx_page_mv")
    } == {
        "image_embeddinggemma2_sv": "vllm_omni_embed",
        "document_pplx_page_mv": "pplx_page_embed",
    }
    assert {
        key: _service_urls(docs)[key] for key in ("vllm_omni_embed", "pplx_page_embed")
    } == {
        "vllm_omni_embed": "http://cogniverse-vllm-omni-embed:8000",
        "pplx_page_embed": "http://cogniverse-pplx-page-embed:8080",
    }
    pods = {
        key: deployments[key]["spec"]["template"]["spec"]
        for key in ("vllm_omni_embed", "pplx_page_embed")
    }
    assert [pod["nodeSelector"] for pod in pods.values()] == [
        {"nvidia.com/gpu.present": "true"}
    ] * 2
    assert (
        _served_model_arg(deployments["vllm_omni_embed"])
        == profiles["image_embeddinggemma2_sv"]["embedding_model"]
    )
    page = pods["pplx_page_embed"]["containers"][0]
    env = {entry["name"]: entry.get("value") for entry in page["env"]}
    assert (env["MODEL_NAME"], env["DEVICE"]) == (
        profiles["document_pplx_page_mv"]["embedding_model"],
        "cuda",
    )
    assert page["image"].startswith("cogniverse/pplx-page-embed-cuda:")
    assert "vllm_colpali" not in deployments
    assert "vllm_colpali" not in _service_urls(docs)


@pytest.mark.parametrize(
    ("profile", "external"),
    [
        (
            _DEFAULT_VIDEO_PROFILE,
            {
                "vllm_omni_embed": "https://omni.example.com",
                "vllm_asr": "https://asr.example.com",
                "clap_embed": "https://voice.example.com",
            },
        ),
        pytest.param(
            _FRAME_VIDEO_PROFILE,
            {
                "vllm_colpali": "https://colpali.example.com",
                "vllm_asr": "https://asr.example.com",
                "clap_embed": "https://voice.example.com",
            },
            marks=pytest.mark.colpali,
        ),
    ],
    ids=["chunk-profile", "frame-profile"],
)
def test_fully_external_composition_renders_without_local_model_pods(
    profile: str, external: dict[str, str]
):
    """The CLI's existing-cluster composition with every selected key
    off-cluster and its ``--llm external`` overrides: no local Deployment
    serves any of them."""
    docs = _render(
        *_PROD_SECRETS,
        f"config.defaultProfiles.video={profile}",
        *(f"inference.{key}.externalUrl={url}" for key, url in external.items()),
        "inference.vllm_asr.enabled=false",
        f"runtime.primaryLLM.apiBase={_STUDENT_API_BASE}",
        "inference.vllm_llm_student.enabled=false",
        values=_cli_values_stack(None, use_k3d=False),
    )
    config = _chart_config(docs)
    bound = config["backend"]["profiles"][profile]["inference_services"]

    assert resolve_default_profile(config) == profile
    assert {key: _service_urls(docs)[key] for key in bound.values()} == {
        **external,
        **(
            {"vllm_llm_student": _STUDENT_API_BASE.removesuffix("/v1")}
            if "vllm_llm_student" in bound.values()
            else {}
        ),
    }
    assert (_VISUAL_SERVICES | set(external)) & set(
        _inference_deployments(docs)
    ) == set()
    assert _description_endpoints(config) == dict.fromkeys(
        _described_profiles(config), _STUDENT_API_BASE
    )


@pytest.mark.parametrize(
    ("set_args", "role", "key"),
    [
        (
            ("inference.vllm_omni_embed.enabled=false",),
            "embedding",
            "vllm_omni_embed",
        ),
        (
            (
                "inference.vllm_omni_embed.enabled=true",
                "inference.vllm_asr.enabled=false",
            ),
            "transcription",
            "vllm_asr",
        ),
        (
            ("inference.vllm_omni_embed.enabled=true",),
            "voice_detection",
            "clap_embed",
        ),
    ],
    ids=[
        "embedder-disabled",
        "asr-disabled",
        "voice-detector-disabled",
    ],
)
def test_a_selected_profile_bound_to_an_undeployed_service_is_refused(
    set_args: tuple[str, ...], role: str, key: str
):
    stderr = _composition_failure(
        _cli_values_stack(None, use_k3d=False),
        *_PROD_SECRETS,
        f"config.defaultProfiles.video={_DEFAULT_VIDEO_PROFILE}",
        f"runtime.primaryLLM.apiBase={_STUDENT_API_BASE}",
        *set_args,
    )

    assert stderr == (
        f"config.defaultProfiles.video={_DEFAULT_VIDEO_PROFILE} binds "
        f"inference_services.{role} to {key}: set inference.{key}.enabled=true "
        f"or inference.{key}.externalUrl"
    ), stderr


def test_a_selected_profile_bound_to_an_undefined_service_is_refused():
    stderr = _composition_failure(
        ("values.rocm.yaml",),
        "inference.vllm_omni_embed=null",
    )

    assert stderr == (
        f"config.defaultProfiles.video={_DEFAULT_VIDEO_PROFILE} binds "
        "inference_services.embedding to vllm_omni_embed, which is not a service "
        "under inference"
    ), stderr


def test_an_unknown_selected_profile_is_refused():
    stderr = _composition_failure(
        ("values.rocm.yaml",), "config.defaultProfiles.video=video_missing"
    )

    assert stderr == (
        "config.defaultProfiles.video=video_missing is not a profile in "
        "backend.profiles"
    ), stderr


def test_an_image_default_bound_to_an_undeployed_service_is_refused():
    stderr = _composition_failure(
        (),
        "inference.vllm_omni_embed.enabled=false",
        "config.defaultProfiles.image=image_embeddinggemma2_sv",
    )

    assert stderr == (
        "config.defaultProfiles.image=image_embeddinggemma2_sv binds "
        "inference_services.embedding to vllm_omni_embed: set "
        "inference.vllm_omni_embed.enabled=true or "
        "inference.vllm_omni_embed.externalUrl"
    ), stderr


@pytest.mark.colpali
@pytest.mark.parametrize(
    ("content", "profile"),
    [("image", "image_colpali_mv"), ("document", "document_visual_colpali")],
)
def test_a_colpali_default_is_refused_where_the_service_is_off(
    content: str, profile: str
):
    """The ROCm overlay leaves ColPali off, so its profiles have no embedder
    there."""
    stderr = _composition_failure(
        ("values.rocm.yaml",), f"config.defaultProfiles.{content}={profile}"
    )

    assert stderr == (
        f"config.defaultProfiles.{content}={profile} binds "
        "inference_services.embedding to vllm_colpali: set "
        "inference.vllm_colpali.enabled=true or inference.vllm_colpali.externalUrl"
    ), stderr


def test_an_image_default_naming_a_video_profile_is_refused():
    stderr = _composition_failure(
        ("values.rocm.yaml",),
        f"config.defaultProfiles.image={_DEFAULT_VIDEO_PROFILE}",
    )

    assert stderr == (
        f"config.defaultProfiles.image={_DEFAULT_VIDEO_PROFILE} is a profile of type video"
    ), stderr


def test_a_document_default_bound_to_an_undeployed_service_is_refused():
    """The ROCm overlay leaves ``pplx_embed`` off, so the pplx text profile has
    no embedder there."""
    stderr = _composition_failure(
        ("values.rocm.yaml",),
        "config.defaultProfiles.document=document_text_pplx",
    )

    assert stderr == (
        "config.defaultProfiles.document=document_text_pplx binds "
        "inference_services.embedding to pplx_embed: set "
        "inference.pplx_embed.enabled=true or inference.pplx_embed.externalUrl"
    ), stderr


def test_an_audio_default_bound_to_an_undeployed_service_is_refused():
    """The base values run no acoustic embedder, so an audio default needs
    the overlay that enables its services."""
    stderr = _composition_failure(
        _cli_values_stack(None, use_k3d=False),
        *_PROD_SECRETS,
        "config.defaultProfiles.audio=audio_clap_semantic",
    )

    assert stderr == (
        "config.defaultProfiles.audio=audio_clap_semantic binds "
        "inference_services.acoustic_embedding to clap_embed: set "
        "inference.clap_embed.enabled=true or inference.clap_embed.externalUrl"
    ), stderr


@pytest.mark.parametrize(
    ("set_args", "message"),
    [
        (
            ("config.defaultProfilesBeside.document={document_pplx_page_mv}",),
            "config.defaultProfilesBeside.document repeats "
            "config.defaultProfiles.document=document_pplx_page_mv",
        ),
        (
            ("config.defaultProfilesBeside.document={document_text_pplx}",),
            "config.defaultProfilesBeside.document=document_text_pplx binds "
            "inference_services.embedding to pplx_embed: set "
            "inference.pplx_embed.enabled=true or inference.pplx_embed.externalUrl",
        ),
        (
            ("config.defaultProfilesBeside.document={document_missing}",),
            "config.defaultProfilesBeside.document=document_missing is not a "
            "profile in backend.profiles",
        ),
        (
            ("config.defaultProfilesBeside.document={image_embeddinggemma2_sv}",),
            "config.defaultProfilesBeside.document=image_embeddinggemma2_sv is a "
            "profile of type image",
        ),
        (
            (
                "config.defaultProfiles.document=",
                "config.defaultProfilesBeside.document={document_text_semantic}",
            ),
            "config.defaultProfilesBeside.document is set but "
            "config.defaultProfiles.document selects no profile",
        ),
    ],
    ids=[
        "repeats-default",
        "undeployed-service",
        "unknown",
        "another-type",
        "no-default",
    ],
)
def test_a_profile_beside_the_document_default_is_held_to_the_same_checks(
    set_args: tuple[str, ...], message: str
):
    stderr = _composition_failure(("values.rocm.yaml",), *set_args)

    assert stderr == message, stderr


def test_disabling_the_student_without_a_primary_llm_api_base_is_refused():
    result = subprocess.run(
        [
            "helm",
            "template",
            "cogniverse",
            str(CHART_PATH),
            "-f",
            str(CHART_PATH / "values.rocm.yaml"),
            "--set",
            "runtime.qualityMonitor.tenantId=test-tenant",
            "--set",
            "inference.vllm_llm_student.enabled=false",
        ],
        capture_output=True,
        text=True,
        check=False,
    )

    assert (result.returncode, result.stdout) == (1, "")
    assert (
        result.stderr.strip()
        .splitlines()[0]
        .endswith(
            "inference.vllm_llm_student.enabled=false needs runtime.primaryLLM.apiBase: "
            "the chat model is served by the student pod or off-cluster"
        )
    ), result.stderr


def _render_refusal(*set_args: str) -> str:
    """The message a ROCm render refuses with, from whichever template first
    reaches the failing helper."""
    cmd = ["helm", "template", "cogniverse", str(CHART_PATH)]
    cmd.extend(["-f", str(CHART_PATH / "values.rocm.yaml")])
    cmd.extend(["--set", "runtime.qualityMonitor.tenantId=test-tenant"])
    for arg in set_args:
        cmd.extend(["--set", arg])
    result = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert result.returncode != 0, (
        "chart rendered instead of refusing:\n" + result.stdout[:2000]
    )
    first_line = result.stderr.strip().splitlines()[0]
    match = re.fullmatch(
        r"Error: execution error at \(cogniverse/templates/[^)]+\): (.*)",
        first_line,
    )
    assert match, result.stderr
    return match.group(1)


def _student_address_refusal(api_base: str) -> str:
    return (
        f"runtime.primaryLLM.apiBase={api_base} is the in-cluster "
        "vllm_llm_student Service: set inference.vllm_llm_student.enabled=true "
        "or point runtime.primaryLLM.apiBase at a served endpoint"
    )


@pytest.mark.parametrize(
    "api_base",
    [
        "http://cogniverse-vllm-llm-student:8000/v1",
        "http://cogniverse-vllm-llm-student:8000/v1/",
        "http://cogniverse-vllm-llm-student.default:8000/v1",
        "http://cogniverse-vllm-llm-student.default.svc:8000/v1",
        "http://cogniverse-vllm-llm-student.default.svc.cluster.local:8000/v1",
        "http://cogniverse-vllm-llm-student.default.svc.cluster.local.:8000/v1/",
        "HTTP://Cogniverse-VLLM-LLM-Student:8000/v1",
    ],
    ids=["short", "trailing-slash", "ns", "svc", "fqdn", "fqdn-root-dot", "case"],
)
def test_an_api_base_naming_the_undeployed_student_is_refused(api_base: str):
    """An apiBase is not an endpoint by being set: one naming the in-cluster
    student Service, in any spelling the cluster resolves, backs nothing
    while that service is disabled. The shipped ROCm defaults describe
    nothing at the student, so the refusal cannot rest on a profile."""
    stderr = _render_refusal(
        "inference.vllm_llm_student.enabled=false",
        f"runtime.primaryLLM.apiBase={api_base}",
    )

    assert stderr == _student_address_refusal(api_base), stderr


@pytest.mark.parametrize(
    "composition",
    [
        (),
        pytest.param(_FRAME_PROFILE_ON_ROCM, marks=pytest.mark.colpali),
        pytest.param(
            (
                "inference.vllm_colpali.enabled=true",
                "config.defaultProfiles.image=image_colpali_mv",
            ),
            marks=pytest.mark.colpali,
        ),
    ],
    ids=["shipped-defaults", "frame-video-default", "colpali-image-default"],
)
def test_the_student_address_is_refused_whatever_the_defaults_describe_with(
    composition: tuple[str, ...],
):
    """Defaults whose profiles describe at the chat model's address and
    defaults that describe nothing are refused alike."""
    api_base = "http://cogniverse-vllm-llm-student:8000/v1"
    stderr = _render_refusal(
        *composition,
        "inference.vllm_llm_student.enabled=false",
        f"runtime.primaryLLM.apiBase={api_base}",
    )

    assert stderr == _student_address_refusal(api_base), stderr


@pytest.mark.parametrize(
    "api_base",
    [
        "http://cogniverse-vllm-llm-student.example.com:8000/v1",
        "http://cogniverse-vllm-llm-student.other.svc.cluster.local:8000/v1",
        "http://cogniverse-vllm-llm-student:8001/v1",
    ],
    ids=["external-host", "other-namespace", "other-port"],
)
def test_an_api_base_naming_another_endpoint_renders_without_the_student(
    api_base: str,
):
    config = _chart_config(
        _render(
            "inference.vllm_llm_student.enabled=false",
            f"runtime.primaryLLM.apiBase={api_base}",
            values="values.rocm.yaml",
        )
    )

    assert _description_endpoints(config) == dict.fromkeys(
        _described_profiles(config), api_base
    )
    assert "image_embeddinggemma2_sv" in _described_profiles(config)


def _description_endpoints(config: dict) -> dict[str, str]:
    return {
        name: _description_endpoint(config, name)
        for name in _described_profiles(config)
    }


def _described_profiles(config: dict) -> set[str]:
    return {
        name
        for name, profile in config["backend"]["profiles"].items()
        if (profile.get("strategies", {}).get("description") or {}).get("class")
        == "VLMDescriptionStrategy"
    }


@pytest.mark.parametrize("values", ["values.rocm.yaml", "values.cuda.yaml"])
def test_every_description_step_renders_the_in_cluster_chat_model(values: str):
    config = _chart_config(_render(values=values))
    student = "http://cogniverse-vllm-llm-student:8000/v1"

    assert _described_profiles(config) - COLPALI_PROFILES == {
        "image_embeddinggemma2_sv"
    }
    assert _description_endpoints(config) == dict.fromkeys(
        _described_profiles(config), student
    )


@pytest.mark.colpali
def test_the_frame_and_colpali_image_profiles_describe_at_the_chat_model():
    config = _chart_config(_render(values="values.rocm.yaml"))

    assert _described_profiles(config) & COLPALI_PROFILES == {
        "video_colpali_smol500_mv_frame",
        "image_colpali_mv",
    }


def _schema_deployment_calls(docs: list[dict]) -> list[tuple[str, str]]:
    """(tenant, profile) for each deploy call the schema-deployment job makes."""
    (job,) = [
        d
        for d in docs
        if d.get("kind") == "Job"
        and d["metadata"]["name"] == "cogniverse-schema-deployment"
    ]
    script = job["spec"]["template"]["spec"]["containers"][0]["command"][-1]
    return re.findall(
        r'/admin/profiles/([^/"]+)/deploy" \\\n.*\n\s*-d \'\{"tenant_id": "([^"]+)"',
        script,
    )


_CHART_TENANT_CREATOR = "helm:cogniverse"


def _tenant_registration_calls(docs: list[dict]) -> list[tuple[str, str]]:
    """(tenant, created_by) for each tenant the schema-deployment job registers."""
    job = _schema_deployment_job(docs)
    script = job["spec"]["template"]["spec"]["containers"][0]["command"][-1]
    return re.findall(
        r'/admin/tenants" \\\n.*\n\s*-d \'\{"tenant_id": "([^"]+)", '
        r'"created_by": "([^"]+)"\}\'',
        script,
    )


@pytest.mark.parametrize(
    "values",
    [
        _cli_values_stack("cpu", use_k3d=True),
        _cli_values_stack("rocm", use_k3d=True, serving=LLM_SERVING_MODAL),
    ],
    ids=["cli-k3d-cpu", "cli-k3d-rocm-modal"],
)
def test_schema_deployment_job_registers_every_chart_tenant(values: tuple[str, ...]):
    """The chart's own tenants are registered whether or not a video profile
    is selected: the web client and uploads refuse an unregistered tenant."""
    assert _tenant_registration_calls(_render(values=values)) == [
        ("default", _CHART_TENANT_CREATOR)
    ]
    assert _tenant_registration_calls(_schema_deployment_docs()) == [
        ("acme", _CHART_TENANT_CREATOR),
        ("beta", _CHART_TENANT_CREATOR),
    ]


@pytest.mark.parametrize(
    ("values", "set_args", "expected"),
    [
        (
            _cli_values_stack("cpu", use_k3d=True),
            (),
            [(_CPU_VIDEO_PROFILE, "default")],
        ),
        (
            _cli_values_stack("rocm", use_k3d=True, serving=LLM_SERVING_MODAL),
            (),
            [(_DEFAULT_VIDEO_PROFILE, "default")],
        ),
        (
            _cli_values_stack("rocm", use_k3d=True, serving=LLM_SERVING_MODAL),
            ("config.defaultProfiles.video=video_embeddinggemma2_sv_chunk_6s",),
            [("video_embeddinggemma2_sv_chunk_6s", "default")],
        ),
        pytest.param(
            _cli_values_stack("rocm", use_k3d=True, serving=LLM_SERVING_MODAL),
            _FRAME_PROFILE_ON_ROCM,
            [(_FRAME_VIDEO_PROFILE, "default")],
            marks=pytest.mark.colpali,
        ),
        pytest.param(
            _cli_values_stack("rocm", use_k3d=True, serving=LLM_SERVING_MODAL),
            (
                _COLPALI_ON,
                "config.defaultProfiles.video=video_colqwen_omni_mv_chunk_30s",
            ),
            [("video_colqwen_omni_mv_chunk_30s", "default")],
            marks=pytest.mark.colpali,
        ),
    ],
    ids=[
        "cli-k3d-cpu",
        "cli-k3d-rocm-modal",
        "cli-k3d-rocm-modal-6s-chunk-profile",
        "cli-k3d-rocm-modal-frame-profile",
        "cli-k3d-rocm-modal-colqwen-chunk-profile",
    ],
)
def test_schema_deployment_job_deploys_only_the_selected_video_profile(
    values: tuple[str, ...], set_args: tuple[str, ...], expected: list
):
    docs = _render(*set_args, values=values)

    assert _schema_deployment_calls(docs) == expected


def test_the_removed_schema_deployment_profiles_key_fails_the_render():
    """An override of the removed list would otherwise be ignored silently."""
    result = subprocess.run(
        [
            "helm",
            "template",
            "cogniverse",
            str(CHART_PATH),
            "--set",
            "runtime.qualityMonitor.tenantId=test-tenant",
            "--set",
            "initJobs.schemaDeployment.profiles[0]=image_embeddinggemma2_sv",
        ],
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 1, result.stdout[:2000]
    first_line = result.stderr.strip().splitlines()[0]
    assert first_line.startswith(
        "Error: execution error at (cogniverse/templates/init-jobs.yaml:"
    ), result.stderr
    assert first_line.split("): ", 1)[1] == (
        "initJobs.schemaDeployment.profiles is removed: the schema-deployment "
        "job deploys config.defaultProfiles.video"
    ), result.stderr


_SCHEMA_JOB_TENANTS = ("acme", "beta")
_RUNTIME_URL_LINE = 'RUNTIME_URL="http://cogniverse-runtime:8000"'


def _schema_deployment_docs(
    *set_args: str, tenants: tuple[str, ...] = _SCHEMA_JOB_TENANTS
) -> list[dict]:
    return _render(
        *(
            f"config.tenants[{index}].id={tenant}"
            for index, tenant in enumerate(tenants)
        ),
        *set_args,
        values=_cli_values_stack("rocm", use_k3d=True, serving=LLM_SERVING_MODAL),
    )


def _schema_deployment_job(docs: list[dict]) -> dict:
    (job,) = [
        d
        for d in docs
        if d.get("kind") == "Job"
        and d["metadata"]["name"] == "cogniverse-schema-deployment"
    ]
    return job


def _schema_deployment_script() -> str:
    job = _schema_deployment_job(_schema_deployment_docs())
    return job["spec"]["template"]["spec"]["containers"][0]["command"][-1]


# One deploy attempt as the admin route answers it: the lease wait for a live
# holder, one prepareandactivate request at its connect + read bound, the
# convergence wait after the lease, and a margin for the reads around them.
# A longer deploy is not lost: the Job retries, a retry meeting the live
# holder answers "failed" within the lease wait, and ingestion deploys a
# missing schema on first use. A tenant create activates the tenant's base
# schemas in one such deploy, so it gets the same bound.
_ATTEMPT_MARGIN_SECONDS = 30
_ATTEMPT_SECONDS = (
    DEFAULT_WAIT_SECONDS
    + sum(DEPLOY_REQUEST_TIMEOUT_S)
    + SCHEMA_CONVERGENCE_TIMEOUT_S
    + _ATTEMPT_MARGIN_SECONDS
)

# restartPolicy OnFailure restarts a failed pod's container in place, so the
# delay before each retry is the kubelet's crash-loop backoff, capped at five
# minutes.
_MAX_RETRY_DELAY_SECONDS = 300

# Each tenant costs a create (POST /admin/tenants) and a profile deploy.
_CALLS_PER_TENANT = 2


def _runtime_startup_budget(docs: list[dict]) -> int:
    (runtime,) = [
        d
        for d in docs
        if d.get("kind") == "Deployment"
        and d["metadata"]["name"] == "cogniverse-runtime"
    ]
    probe = runtime["spec"]["template"]["spec"]["containers"][0]["startupProbe"]
    return (
        probe["initialDelaySeconds"]
        + probe["periodSeconds"] * probe["failureThreshold"]
    )


def test_the_rocm_pplx_embed_pod_has_the_time_and_memory_its_start_takes():
    """On the ROCm image the pod answers /health 10 minutes after it starts
    and peaks at 5.7 GiB on the way. The startup probe must not act before
    then (a restart begins the graph capture again) and the limit must hold
    the peak."""
    docs = _render("inference.pplx_embed.enabled=true", values="values.rocm.yaml")
    (pod,) = [
        d
        for d in docs
        if d.get("kind") == "Deployment"
        and d["metadata"]["name"] == "cogniverse-pplx-embed"
    ]
    (container,) = pod["spec"]["template"]["spec"]["containers"]

    assert container["startupProbe"] == {
        "httpGet": {"path": "/health", "port": "http"},
        "periodSeconds": 10,
        "timeoutSeconds": 5,
        "failureThreshold": 120,
    }
    assert container["resources"] == {
        "limits": {"cpu": "2", "memory": "7Gi"},
        "requests": {"cpu": "500m", "memory": "7Gi"},
    }


def test_each_runtime_call_is_bounded_by_one_deploy_attempt():
    script = _schema_deployment_script()
    calls = [
        (
            int(max_time.group(1))
            if (max_time := re.search(r"--max-time (\d+) ", line))
            else None,
            path,
        )
        for line, path in re.findall(
            r"^(.*-X POST \"\$RUNTIME_URL(/admin/[^\"]+)\".*)$",
            script,
            re.MULTILINE,
        )
    ]

    assert _ATTEMPT_SECONDS == 580
    assert calls == [
        (_ATTEMPT_SECONDS, path)
        for tenant in _SCHEMA_JOB_TENANTS
        for path in (
            "/admin/tenants",
            f"/admin/profiles/{_DEFAULT_VIDEO_PROFILE}/deploy",
        )
    ], script


@pytest.mark.parametrize(
    ("set_args", "tenants"),
    [
        ((), _SCHEMA_JOB_TENANTS),
        (("initJobs.schemaDeployment.backoffLimit=2",), ("acme", "beta", "gamma")),
        (("runtime.startupProbe.failureThreshold=40",), ("acme",)),
    ],
    ids=["two-tenants", "three-tenants-two-retries", "shorter-runtime-start"],
)
def test_the_job_deadline_covers_runtime_start_every_attempt_and_retry_delays(
    set_args: tuple[str, ...], tenants: tuple[str, ...]
):
    """The Job's absolute ceiling: the runtime's startup budget, every
    attempt's tenant creates and deploy calls, and the retry delays between
    attempts."""
    docs = _schema_deployment_docs(*set_args, tenants=tenants)
    spec = _schema_deployment_job(docs)["spec"]
    retries = spec["backoffLimit"]

    assert spec["activeDeadlineSeconds"] == (
        _runtime_startup_budget(docs)
        + (retries + 1) * len(tenants) * _CALLS_PER_TENANT * _ATTEMPT_SECONDS
        + retries * _MAX_RETRY_DELAY_SECONDS
    )


def test_the_cli_helm_timeout_sits_between_one_attempt_and_the_job_deadline():
    """``cogniverse up`` waits helm's --timeout for the hook: long enough for
    one deploy attempt on a healthy runtime, shorter than the Job's deadline,
    so a Job still retrying fails the install while it keeps running."""
    default = inspect.signature(helm_install).parameters["timeout"].default
    docs = _render(
        values=_cli_values_stack("rocm", use_k3d=True, serving=LLM_SERVING_MODAL)
    )
    deadline = _schema_deployment_job(docs)["spec"]["activeDeadlineSeconds"]

    assert default == "10m"
    assert _ATTEMPT_SECONDS < 10 * 60 < deadline


def test_chart_validation_fires_on_the_sources_the_schema_job_tests_import():
    """The schema-deployment tests derive their bounds from runtime modules,
    so editing those modules must re-run this suite."""
    workflow = yaml.safe_load(
        (REPO_ROOT / ".github" / "workflows" / "chart-validation.yml").read_text()
    )
    triggers = workflow.get("on", workflow.get(True))
    sources = sorted(
        str(Path(sys.modules[name].__file__).resolve().relative_to(REPO_ROOT))
        for name in {
            "cogniverse_core.registries.schema_deploy_lease",
            SchemaDeploymentResponse.__module__,
            helm_install.__module__,
            "cogniverse_vespa.backend",
            "cogniverse_vespa.vespa_schema_manager",
        }
    )

    for trigger in ("push", "pull_request"):
        assert [
            path for path in sources if path not in triggers[trigger]["paths"]
        ] == []


@contextlib.contextmanager
def _deploy_endpoint(
    outcomes: dict[str, str | int], registrations: dict[str, int] | None = None
):
    """The runtime's tenant-create and deploy routes. A create answers each
    tenant with a fixed HTTP status (200 when unnamed); a deploy with a fixed
    outcome: a ``deployment_status`` string, or an HTTP error status. Both
    record each request, in arrival order."""
    app = FastAPI()
    requests: list[tuple[str, dict]] = []
    registrations = registrations or {}

    @app.get("/health")
    def health() -> dict:
        return {"status": "healthy"}

    @app.post("/admin/tenants")
    def create_tenant(body: dict = Body(...)) -> dict:
        requests.append(("/admin/tenants", body))
        status = registrations.get(body["tenant_id"], 200)
        if status != 200:
            raise HTTPException(status_code=status, detail=f"create error {status}")
        return {"tenant_full_id": f"{body['tenant_id']}:{body['tenant_id']}"}

    @app.post(
        "/admin/profiles/{profile_name}/deploy",
        response_model=SchemaDeploymentResponse,
    )
    def deploy(profile_name: str, body: dict = Body(...)) -> SchemaDeploymentResponse:
        requests.append((f"/admin/profiles/{profile_name}/deploy", body))
        outcome = outcomes[body["tenant_id"]]
        if isinstance(outcome, int):
            raise HTTPException(status_code=outcome, detail="deploy error")
        return SchemaDeploymentResponse(
            profile_name=profile_name,
            tenant_id=body["tenant_id"],
            schema_name=profile_name,
            tenant_schema_name="",
            deployment_status=outcome,
            deployed_at="2026-09-24T00:00:00+00:00",
        )

    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    server = uvicorn.Server(
        uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning")
    )
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 30
    while not server.started:
        assert time.monotonic() < deadline, "deploy endpoint did not start"
        time.sleep(0.05)
    try:
        yield f"http://127.0.0.1:{port}", requests
    finally:
        server.should_exit = True
        thread.join(timeout=30)


@pytest.mark.parametrize(
    ("outcomes", "exit_code", "attempted"),
    [
        ({"acme": "success", "beta": "already_deployed"}, 0, ["acme", "beta"]),
        ({"acme": 500, "beta": "success"}, 1, ["acme"]),
        ({"acme": "success", "beta": 500}, 1, ["acme", "beta"]),
        ({"acme": 410, "beta": "success"}, 1, ["acme"]),
    ],
    ids=["deployed", "first-failed", "second-failed", "tenant-deleted"],
)
def test_schema_deployment_job_fails_unless_every_tenant_is_deployed(
    outcomes: dict, exit_code: int, attempted: list[str]
):
    """A deploy answering an error status prints the answer and fails the
    attempt, so the Job's backoffLimit retries it."""
    script = _schema_deployment_script()
    assert script.count(_RUNTIME_URL_LINE) == 1, script

    with _deploy_endpoint(outcomes) as (url, requests):
        env = {
            name: value
            for name, value in os.environ.items()
            if name.lower() not in {"http_proxy", "https_proxy", "all_proxy"}
        }
        result = subprocess.run(
            [
                "/bin/sh",
                "-c",
                script.replace(_RUNTIME_URL_LINE, f'RUNTIME_URL="{url}"'),
            ],
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )

    assert result.returncode == exit_code, result.stdout + result.stderr
    assert requests == [
        call for tenant in attempted for call in (_register(tenant), _deploy(tenant))
    ]
    assert ("Schema deployment completed!" in result.stdout) is (exit_code == 0), (
        result.stdout
    )
    failed = attempted[-1] if exit_code else None
    assert result.stdout.splitlines()[-2:] == (
        [
            '  Response: {"detail":"deploy error"}',
            f"Schema deployment failed for tenant {failed}",
        ]
        if failed
        else [
            result.stdout.splitlines()[-2],
            "Schema deployment completed!",
        ]
    )


def _register(tenant: str) -> tuple[str, dict]:
    return (
        "/admin/tenants",
        {"tenant_id": tenant, "created_by": _CHART_TENANT_CREATOR},
    )


def _deploy(tenant: str) -> tuple[str, dict]:
    return (
        f"/admin/profiles/{_DEFAULT_VIDEO_PROFILE}/deploy",
        {"tenant_id": tenant, "force": False},
    )


def _run_hook(script: str, url: str) -> subprocess.CompletedProcess:
    assert script.count(_RUNTIME_URL_LINE) == 1, script
    env = {
        name: value
        for name, value in os.environ.items()
        if name.lower() not in {"http_proxy", "https_proxy", "all_proxy"}
    }
    return subprocess.run(
        ["/bin/sh", "-c", script.replace(_RUNTIME_URL_LINE, f'RUNTIME_URL="{url}"')],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )


@pytest.mark.parametrize(
    ("registrations", "exit_code", "requests_made", "lines"),
    [
        (
            {"acme": 200, "beta": 200},
            0,
            [_register("acme"), _deploy("acme"), _register("beta"), _deploy("beta")],
            [
                "=== Registering tenant: acme ===",
                '  Response (200): {"tenant_full_id":"acme:acme"}',
                "  Registered tenant acme",
                "=== Registering tenant: beta ===",
                '  Response (200): {"tenant_full_id":"beta:beta"}',
                "  Registered tenant beta",
            ],
        ),
        (
            {"acme": 409, "beta": 200},
            0,
            [_register("acme"), _deploy("acme"), _register("beta"), _deploy("beta")],
            [
                '  Response (409): {"detail":"create error 409"}',
                "  Tenant acme is already registered",
                "  Registered tenant beta",
            ],
        ),
        (
            {"acme": 500, "beta": 200},
            1,
            [_register("acme")],
            [
                '  Response (500): {"detail":"create error 500"}',
                "Tenant registration failed for tenant acme",
            ],
        ),
        (
            {"acme": 200, "beta": 503},
            1,
            [_register("acme"), _deploy("acme"), _register("beta")],
            [
                "  Registered tenant acme",
                '  Response (503): {"detail":"create error 503"}',
                "Tenant registration failed for tenant beta",
            ],
        ),
        (
            {"acme": 400, "beta": 200},
            1,
            [_register("acme")],
            [
                '  Response (400): {"detail":"create error 400"}',
                "Tenant registration failed for tenant acme",
            ],
        ),
    ],
    ids=[
        "created",
        "already-registered",
        "server-error",
        "second-unavailable",
        "rejected",
    ],
)
def test_schema_deployment_job_registers_each_tenant_before_deploying_it(
    registrations: dict, exit_code: int, requests_made: list, lines: list[str]
):
    """A create answering 200 or 409 (already registered) proceeds to the
    tenant's profile deploy; any other status prints the answer and fails the
    attempt so the Job's backoffLimit retries it."""
    with _deploy_endpoint(
        {"acme": "success", "beta": "already_deployed"}, registrations
    ) as (url, requests):
        result = _run_hook(_schema_deployment_script(), url)

    assert result.returncode == exit_code, result.stdout + result.stderr
    assert requests == requests_made
    stdout_lines = result.stdout.splitlines()
    assert [line for line in lines if line not in stdout_lines] == [], result.stdout
    assert ("Schema deployment completed!" in result.stdout) is (exit_code == 0), (
        result.stdout
    )


def test_schema_deployment_job_registers_tenants_when_no_video_profile_is_selected():
    """With no video profile the Job still registers every chart tenant and
    deploys nothing."""
    docs = _render(
        "config.tenants[0].id=acme",
        "config.tenants[1].id=beta",
        "config.defaultProfiles.video=",
        values=_cli_values_stack("cpu", use_k3d=True),
    )
    script = _schema_deployment_job(docs)["spec"]["template"]["spec"]["containers"][0][
        "command"
    ][-1]

    with _deploy_endpoint({}, {"beta": 409}) as (url, requests):
        result = _run_hook(script, url)

    assert result.returncode == 0, result.stdout + result.stderr
    assert requests == [_register("acme"), _register("beta")]
    assert result.stdout.rstrip().endswith("Schema deployment completed!")


def _is_rocm(dep: dict) -> bool:
    vols = dep["spec"]["template"]["spec"].get("volumes", [])
    return any(v.get("name") == "kfd" for v in vols)


def test_rocm_overlay_wires_tunableop_env_on_rocm_pods_only():
    """The ROCm overlay sets runtime.tunableOp, so every rocm-device
    inference pod that does not opt out gets PyTorch TunableOp pointed at a
    per-service results file inside the persistent model-cache mount. The
    PyLate sidecars opt out explicitly, and CPU sidecars in the same render
    (e.g. gliner) carry none. ColPali, off in the overlay, gets the same
    wiring when it serves."""
    deps = _inference_deployments(_render(*TEXT_MODELS_ON, values="values.rocm.yaml"))
    rocm_pods = [k for k, d in deps.items() if _is_rocm(d)]
    assert set(rocm_pods) == {
        "vllm_asr",
        "vllm_llm_student",
        "vllm_llm_teacher",
        "denseon",
        "colbert_pylate",
        "code_colbert_pylate",
        "vllm_omni_embed",
        "pplx_page_embed",
    }, rocm_pods
    # These replay their results file without tuning new shapes: their step
    # lengths vary (batched mixes, or eager-mode prompts), and tuning an
    # unseen one stalls the engine for every queued request.
    expected_tuning = {
        "vllm_asr": "1",
        "vllm_llm_student": "0",
        "vllm_llm_teacher": "0",
        "denseon": "1",
        "vllm_omni_embed": "0",
    }
    for key, tuning in expected_tuning.items():
        env = _inference_env(deps, key)
        assert env["PYTORCH_TUNABLEOP_ENABLED"] == "1", key
        assert env["PYTORCH_TUNABLEOP_TUNING"] == tuning, key
        assert (
            env["PYTORCH_TUNABLEOP_FILENAME"]
            == f"/root/.cache/huggingface/tunableop_{key.replace('_', '-')}_%d.csv"
        ), key
    for key in ("colbert_pylate", "code_colbert_pylate"):
        assert not (set(_inference_env(deps, key)) & _TUNABLEOP_VARS), key
    for key, dep in deps.items():
        if not _is_rocm(dep):
            assert not (set(_inference_env(deps, key)) & _TUNABLEOP_VARS), key


@pytest.mark.colpali
def test_colpali_rocm_pod_reuses_its_tuning_and_never_tunes():
    colpali = _inference_env(
        _inference_deployments(
            _render(*_FRAME_PROFILE_ON_ROCM, values="values.rocm.yaml")
        ),
        "vllm_colpali",
    )
    assert {var: colpali[var] for var in _TUNABLEOP_VARS} == {
        "PYTORCH_TUNABLEOP_ENABLED": "1",
        "PYTORCH_TUNABLEOP_TUNING": "0",
        "PYTORCH_TUNABLEOP_FILENAME": (
            "/root/.cache/huggingface/tunableop_vllm-colpali_%d.csv"
        ),
    }


def _eager_rocm_tuning(deps: dict[str, dict]) -> dict[str, str]:
    """PYTORCH_TUNABLEOP_TUNING of every ROCm pod whose server runs
    ``--enforce-eager``, by service."""
    return {
        key: _inference_env(deps, key).get("PYTORCH_TUNABLEOP_TUNING", "")
        for key, dep in deps.items()
        if _is_rocm(dep)
        and "--enforce-eager"
        in dep["spec"]["template"]["spec"]["containers"][0].get("args", [])
    }


def test_eager_mode_rocm_servers_never_tune_online():
    """An eager-mode server runs each step at its own token count, so every
    new prompt length is a GEMM shape the results file lacks, and tuning it
    stalls decoding mid-answer. Each one replays its file without tuning."""
    deps = _inference_deployments(_render(values="values.rocm.yaml"))

    assert _eager_rocm_tuning(deps) == {
        "vllm_llm_teacher": "0",
    }


def test_eager_mode_tuning_check_flags_a_server_that_tunes():
    deps = _inference_deployments(
        _render(
            "inference.vllm_llm_teacher.tunableOpTuning=true",
            values="values.rocm.yaml",
        )
    )

    assert _eager_rocm_tuning(deps) == {
        "vllm_llm_teacher": "1",
    }


def test_tunableop_tuning_follows_the_per_service_toggle():
    """``tunableOpTuning: false`` keeps TunableOp on but stops it tuning.

    The results file is still read and applied; only benchmarking an unseen
    shape at request time is switched off. Unset, tuning stays on.
    """
    base = (
        "inference.denseon.enabled=true",
        "inference.denseon.device=rocm",
        "runtime.tunableOp=true",
    )

    tuned = _inference_env(_inference_deployments(_render(*base)), "denseon")
    replayed = _inference_env(
        _inference_deployments(
            _render(*base, "inference.denseon.tunableOpTuning=false")
        ),
        "denseon",
    )

    assert {k: tuned[k] for k in _TUNABLEOP_VARS} == {
        "PYTORCH_TUNABLEOP_ENABLED": "1",
        "PYTORCH_TUNABLEOP_TUNING": "1",
        "PYTORCH_TUNABLEOP_FILENAME": "/root/.cache/huggingface/tunableop_denseon_%d.csv",
    }
    assert {k: replayed[k] for k in _TUNABLEOP_VARS} == {
        "PYTORCH_TUNABLEOP_ENABLED": "1",
        "PYTORCH_TUNABLEOP_TUNING": "0",
        "PYTORCH_TUNABLEOP_FILENAME": "/root/.cache/huggingface/tunableop_denseon_%d.csv",
    }


def test_tunableop_env_absent_by_default():
    """Default (non-rocm) render carries no TunableOp env on any pod."""
    for key, dep in _inference_deployments(_render(*TEXT_MODELS_ON)).items():
        names = {
            e["name"]
            for e in dep["spec"]["template"]["spec"]["containers"][0].get("env", [])
        }
        assert not (names & _TUNABLEOP_VARS), key


def test_tunableop_requires_both_rocm_device_and_toggle():
    """Both conditions are necessary: a rocm pod with the toggle off, and a
    cpu pod with the toggle on, each carry no TunableOp env."""
    rocm_no_toggle = _inference_env(
        _inference_deployments(
            _render("inference.denseon.enabled=true", "inference.denseon.device=rocm")
        ),
        "denseon",
    )
    assert not (set(rocm_no_toggle) & _TUNABLEOP_VARS)

    toggle_no_rocm = _inference_env(
        _inference_deployments(
            _render("inference.denseon.enabled=true", "runtime.tunableOp=true")
        ),
        "denseon",
    )
    assert not (set(toggle_no_rocm) & _TUNABLEOP_VARS)


def test_cpu_overlay_keeps_tunableop_env_off_even_when_global_toggle_is_on():
    deps = _inference_deployments(
        _render("runtime.tunableOp=true", values="values.cpu.yaml")
    )

    for key, deployment in deps.items():
        names = {
            e["name"]
            for e in deployment["spec"]["template"]["spec"]["containers"][0].get(
                "env", []
            )
        }
        assert not (names & _TUNABLEOP_VARS), key


# Chart-served vLLM services whose artifact is pinned in INFERENCE_SERVICE_SPECS.
# Helm cannot read the Python spec map, so values.yaml holds a second copy of
# each model id and sha; test_chart_model_pins_match_inference_service_specs
# fails as soon as the two copies disagree.
REVISION_PINNED_SERVICES = (
    "vllm_colpali",
    "vllm_llm_student",
    "denseon",
    "vllm_asr",
    "vllm_omni_embed",
)


def test_chart_model_pins_match_inference_service_specs():
    """Both copies of every pinned model id and revision agree."""
    values = yaml.safe_load((CHART_PATH / "values.yaml").read_text())["inference"]
    assert {
        name: (values[name]["model"], values[name]["revision"])
        for name in REVISION_PINNED_SERVICES
    } == {
        name: (
            INFERENCE_SERVICE_SPECS[name].model_id,
            INFERENCE_SERVICE_SPECS[name].model_revision,
        )
        for name in REVISION_PINNED_SERVICES
    }


@pytest.mark.colpali
def test_vllm_token_embed_serve_args_pin_the_revision():
    """vllm_colpali serves the pinned ColQwen3 artifact, so /v1/models reports
    the revision the identity gate demands."""
    docs = _render("inference.vllm_colpali.enabled=true")
    c = _inference_deployments(docs)["vllm_colpali"]["spec"]["template"]["spec"][
        "containers"
    ][0]
    assert c["args"][:8] == [
        "serve",
        "TomoroAI/tomoro-colqwen3-embed-4b",
        "--revision",
        "bf790bd8780b098b86453444632a184bb770be1a",
        "--host",
        "0.0.0.0",
        "--port",
        "8000",
    ]


def test_vllm_chat_serve_args_pin_the_revision():
    """vllm_llm_student serves the pinned Gemma artifact."""
    docs = _render("inference.vllm_llm_student.enabled=true")
    c = _inference_deployments(docs)["vllm_llm_student"]["spec"]["template"]["spec"][
        "containers"
    ][0]
    assert c["args"][:8] == [
        "serve",
        "google/gemma-4-12B-it-qat-w4a16-ct",
        "--revision",
        "1d2c2d7f2466070e69d6fb3fd5ce9a7d75f2f6ee",
        "--host",
        "0.0.0.0",
        "--port",
        "8000",
    ]


def test_no_engine_forbids_whitespace_in_schema_bound_replies():
    """Without layout whitespace the served chat model writes ":" in place of
    a sentence, so every engine keeps vLLM's default structured-output
    settings."""
    docs = _render(
        "inference.vllm_llm_student.enabled=true",
        "inference.vllm_llm_teacher.enabled=true",
        "inference.vllm_llm_pro.enabled=true",
        "inference.vllm_colpali.enabled=true",
        "inference.denseon.enabled=true",
        values="values.rocm.yaml",
    )
    option = re.compile(r"structured[-_]outputs[-_]config|disable[-_]any[-_]whitespace")
    told_compact = ["--structured-outputs-config", '{"disable_any_whitespace":true}']
    assert [arg for arg in [*told_compact, "--port"] if option.search(arg)] == (
        told_compact
    )
    engines = {
        name: deployment["spec"]["template"]["spec"]["containers"][0].get("args") or []
        for name, deployment in _inference_deployments(docs).items()
    }
    # The values file's own arguments follow the template's last one directly.
    after_template = {
        name: args[args.index("--enable-server-load-tracking") + 1 :][:2]
        for name, args in engines.items()
        if "--enable-server-load-tracking" in args
    }
    assert after_template == {
        "vllm_llm_student": ["--max-model-len", "16384"],
        "vllm_llm_teacher": ["--max-model-len", "16384"],
        "vllm_llm_pro": ["--max-model-len", "16384"],
        "vllm_colpali": ["--max-model-len", "1536"],
        "vllm_asr": ["--runner", "generate"],
        "vllm_omni_embed": ["--runner", "pooling"],
        "denseon": ["--gpu-memory-utilization", "0.05"],
    }
    assert {
        name: [arg for arg in args if option.search(arg)]
        for name, args in engines.items()
    } == {name: [] for name in engines}


def test_vllm_embed_serve_args_pin_the_revision():
    """denseon serves the pinned DenseOn artifact; the revision precedes the
    engine's own conversion flags."""
    c = _inference_deployments(_render("inference.denseon.enabled=true"))["denseon"][
        "spec"
    ]["template"]["spec"]["containers"][0]
    assert c["args"] == [
        "serve",
        "lightonai/DenseOn",
        "--revision",
        "cb9947ebccb33862d24e3c7ca2edb25e51acd887",
        "--convert",
        "embed",
        "--dtype",
        "float32",
        "--host",
        "0.0.0.0",
        "--port",
        "8000",
        "--enable-server-load-tracking",
    ]


def test_vllm_transcription_serve_args_pin_the_revision():
    """The pinned whisper revision precedes the engine's own flags."""
    docs = _render("inference.vllm_asr.enabled=true")
    c = _inference_deployments(docs)["vllm_asr"]["spec"]["template"]["spec"][
        "containers"
    ][0]
    assert c["args"] == [
        "serve",
        "openai/whisper-large-v3-turbo",
        "--revision",
        "41f01f3fe87f28c78e2fbf8b568835947dd65ed9",
        "--host",
        "0.0.0.0",
        "--port",
        "8000",
        "--enable-server-load-tracking",
        "--runner",
        "generate",
        "--max-model-len",
        "448",
    ]


def test_the_teacher_serves_the_revision_its_spec_pins():
    """The teacher is launched with the revision INFERENCE_SERVICE_SPECS pins:
    the clients that verify the endpoint refuse an unpinned one."""
    docs = _render("inference.vllm_llm_teacher.enabled=true")
    c = _inference_deployments(docs)["vllm_llm_teacher"]["spec"]["template"]["spec"][
        "containers"
    ][0]
    assert INFERENCE_SERVICE_SPECS["vllm_llm_teacher"].model_revision == (
        "71dface38d4cbfa34121f1d446d4a0fa1025f13c"
    )
    assert c["args"][:4] == [
        "serve",
        "RedHatAI/Qwen3.8-27B-INT4",
        "--revision",
        "71dface38d4cbfa34121f1d446d4a0fa1025f13c",
    ]


@pytest.mark.parametrize(
    ("values", "serving_args", "memory"),
    [
        (
            None,
            [
                "--max-model-len",
                "262144",
                "--reasoning-parser",
                "qwen3",
                "--limit-mm-per-prompt",
                '{"image":0,"video":0}',
            ],
            "32Gi",
        ),
        (
            ("values.k3s.yaml", "values.rocm.yaml"),
            [
                "--max-model-len",
                "16384",
                "--enforce-eager",
                "--gpu-memory-utilization",
                "0.22",
                "--max-num-seqs",
                "1",
                "--reasoning-parser",
                "qwen3",
                "--limit-mm-per-prompt",
                '{"image":0,"video":0}',
                "--speculative-config",
                '{"method":"mtp","num_speculative_tokens":2}',
            ],
            "24Gi",
        ),
    ],
    ids=["base", "rocm"],
)
def test_the_teacher_is_served_text_only_with_its_overlay_arguments(
    values, serving_args, memory
):
    """The teacher refuses image parts on every overlay; the ROCm overlay
    adds its pool share, its window and the model's own draft head."""
    docs = _render("inference.vllm_llm_teacher.enabled=true", values=values)
    c = _inference_deployments(docs)["vllm_llm_teacher"]["spec"]["template"]["spec"][
        "containers"
    ][0]

    assert c["args"][4:] == [
        "--host",
        "0.0.0.0",
        "--port",
        "8000",
        "--enable-server-load-tracking",
        *serving_args,
    ]
    assert c["resources"]["limits"]["memory"] == memory
    assert c["resources"]["requests"]["memory"] == (
        "20Gi" if values is None else memory
    )


def test_cpu_overlay_swaps_whisper_without_inheriting_the_turbo_revision():
    """The CPU overlay serves whisper-tiny, whose repo has no such sha, so it
    carries the swapped model and no revision at all."""
    docs = _render("inference.vllm_asr.enabled=true", values="values.cpu.yaml")
    c = _inference_deployments(docs)["vllm_asr"]["spec"]["template"]["spec"][
        "containers"
    ][0]
    assert c["image"] == "cogniverse/vllm-audio-cpu:0.1.0"
    assert c["args"] == [
        "serve",
        "openai/whisper-tiny",
        "--host",
        "0.0.0.0",
        "--port",
        "8000",
        "--enable-server-load-tracking",
        "--runner",
        "generate",
        "--max-model-len",
        "448",
    ]


def _runtime_container(docs: list[dict]) -> dict:
    for doc in docs:
        if doc.get("kind") != "Deployment":
            continue
        if doc["metadata"]["labels"].get("app.kubernetes.io/component") == "runtime":
            return doc["spec"]["template"]["spec"]["containers"][0]
    raise AssertionError("no runtime Deployment rendered")


def _env(container: dict, name: str) -> str:
    for entry in container["env"]:
        if entry["name"] == name:
            return entry["value"]
    raise AssertionError(f"{name} not in rendered runtime env")


def test_k3s_rocm_runtime_receives_the_clap_embed_url():
    """audio_analysis_agent encodes its query with CLAP. The runtime image
    carries no torch, so the acoustic path works only through the sidecar,
    and the sidecar URL reaches the runtime only when clap_embed is enabled."""
    docs = _render(values=("values.k3s.yaml", "values.rocm.yaml"))
    urls = json.loads(_env(_runtime_container(docs), "INFERENCE_SERVICE_URLS"))

    assert urls["clap_embed"] == "http://cogniverse-clap-embed:8000"


def test_k3s_rocm_clap_embed_pod_is_cpu_only():
    """clap_embed must not draw on the GPU pool the vLLM pods share — its
    fractions are budgeted exactly and an unbudgeted GPU claim freezes the host."""
    docs = _render(values=("values.k3s.yaml", "values.rocm.yaml"))
    container = _inference_deployments(docs)["clap_embed"]["spec"]["template"]["spec"][
        "containers"
    ][0]

    resources = container["resources"]
    assert resources == {
        # 2Gi: its cgroup peak was 1.17 GiB over the walkthrough's and seven
        # more clips. Memory request equals the limit so the scheduler
        # reserves what the pod may take; cpu stays burstable because
        # exceeding it throttles.
        "limits": {"cpu": "2", "memory": "2Gi"},
        "requests": {"cpu": "500m", "memory": "2Gi"},
    }
    assert {e["name"]: e["value"] for e in container["env"]} == {
        "CLAP_EMBED_MODEL": "laion/clap-htsat-unfused",
        "CLAP_EMBED_MODEL_REVISION": "8fa0f1c6d0433df6e97c127f64b2a1d6c0dcda8a",
        "CLAP_EMBED_SAMPLE_RATE": "48000",
        "HF_HOME": "/root/.cache/huggingface",
        "HF_HUB_OFFLINE": "1",
        "HOST": "0.0.0.0",
        "PORT": "8000",
    }
    assert "--gpu-memory-utilization" not in container.get("args", [])


def _ingestor_env(docs: list[dict]) -> dict[str, str]:
    for d in docs:
        if (
            d.get("kind") == "Deployment"
            and d.get("metadata", {}).get("name") == "cogniverse-ingestor"
        ):
            container = d["spec"]["template"]["spec"]["containers"][0]
            return {e["name"]: e.get("value") for e in container.get("env", [])}
    raise AssertionError("ingestor Deployment not found")


_COLBERT_MODAL_URL = "https://amit--cogniverse-colbert-pylate.modal.run"


def test_external_url_replaces_the_cluster_internal_url_in_both_url_maps():
    """Strategy B: a Modal-hosted service keeps its key in the URL map but
    resolves to the external endpoint, for the runtime and the ingestor, with
    no in-cluster pod enabled."""
    docs = _render(f"inference.colbert_pylate.externalUrl={_COLBERT_MODAL_URL}")
    expected = {
        "colbert_pylate": _COLBERT_MODAL_URL,
        "gliner": "http://cogniverse-gliner:8080",
        "vllm_asr": "http://cogniverse-vllm-asr:8000",
        "vllm_llm_student": "http://cogniverse-vllm-llm-student:8000",
        "vllm_omni_embed": "http://cogniverse-vllm-omni-embed:8000",
    }
    assert _service_urls(docs) == expected
    assert json.loads(_ingestor_env(docs)["INFERENCE_SERVICE_URLS"]) == expected


def test_external_url_skips_the_local_deployment_and_service():
    docs = _render(
        "inference.colbert_pylate.enabled=true",
        f"inference.colbert_pylate.externalUrl={_COLBERT_MODAL_URL}",
    )
    assert set(_inference_deployments(docs)) == {
        "gliner",
        "vllm_asr",
        "vllm_llm_student",
        "vllm_llm_teacher",
        "vllm_omni_embed",
    }
    assert set(_inference_services(docs)) == {
        "gliner",
        "vllm_asr",
        "vllm_llm_student",
        "vllm_llm_teacher",
        "vllm_omni_embed",
    }


def test_no_external_url_renders_the_default_env_byte_identical():
    """Strategy A: without externalUrl the rendered env value is exactly the
    pre-externalUrl form, byte for byte, in both consumers."""
    docs = _render()
    expected = (
        "{\n"
        '  "gliner": "http://cogniverse-gliner:8080",\n'
        '  "vllm_asr": "http://cogniverse-vllm-asr:8000",\n'
        '  "vllm_llm_student": "http://cogniverse-vllm-llm-student:8000",\n'
        '  "vllm_omni_embed": "http://cogniverse-vllm-omni-embed:8000"}'
    )
    assert _runtime_env(docs)["INFERENCE_SERVICE_URLS"] == expected
    assert _ingestor_env(docs)["INFERENCE_SERVICE_URLS"] == expected


def test_external_url_skips_the_model_cache_pvc():
    docs = _render(
        "hfCache.persistence.enabled=true",
        "inference.colbert_pylate.enabled=true",
        f"inference.colbert_pylate.externalUrl={_COLBERT_MODAL_URL}",
    )
    pvcs = {
        d["metadata"]["name"] for d in docs if d.get("kind") == "PersistentVolumeClaim"
    }
    assert "cogniverse-colbert-pylate-model-cache" not in pvcs
    assert "cogniverse-vllm-omni-embed-model-cache" in pvcs


def test_external_url_predecessor_is_skipped_by_its_successors_gate():
    """In the rocm startup chain denseon follows vllm_asr; a Modal-hosted
    vllm_asr deploys no local Service, so denseon waits on the nearest earlier
    entry with a pod (vllm_omni_embed) rather than on a /health that can
    never answer, and rather than starting ungated."""
    docs = _render(
        "inference.denseon.enabled=true",
        "inference.vllm_asr.externalUrl=https://amit--cogniverse-vllm-asr.modal.run",
        values="values.rocm.yaml",
    )
    deps = _inference_deployments(docs)
    assert "vllm_asr" not in deps
    inits = deps["denseon"]["spec"]["template"]["spec"]["initContainers"]
    gates = [c for c in inits if c["name"] == "startup-gate"]
    assert [
        {e["name"]: e["value"] for e in gate["env"]}["GATE_URL"] for gate in gates
    ] == ["http://cogniverse-vllm-omni-embed:8000/health"]


def test_an_external_text_embedder_is_reached_at_its_own_url():
    """Text is embedded at the service map's entry for config.embeddingModel's
    service; hosted elsewhere, the entry must not name the skipped pod."""
    modal_url = "https://amit--cogniverse-denseon.modal.run"
    docs = _render(
        "config.embeddingModel=lightonai/DenseOn",
        f"inference.denseon.externalUrl={modal_url}",
    )
    assert _chart_config(docs)["embedding_model"] == "lightonai/DenseOn"
    assert _service_urls(docs)["denseon"] == modal_url
    assert "denseon" not in _inference_deployments(docs)


def test_teacher_endpoint_uses_the_in_cluster_url_when_not_external():
    docs = _render(
        "inference.vllm_llm_teacher.enabled=true",
        "inference.vllm_llm_teacher.replicaCount=1",
        "inference.vllm_llm_teacher.trainingOnly=false",
    )

    assert _service_urls(docs)["vllm_llm_teacher"] == (
        "http://cogniverse-vllm-llm-teacher:8000"
    )
    assert _teacher_api_base(docs) == ("http://cogniverse-vllm-llm-teacher:8000/v1")


def test_an_on_demand_teacher_has_no_url_entry_but_keeps_its_api_base():
    """At replicaCount 0 the teacher runs only while an optimization run
    scales it up: nothing routes to it, but the optimizer's teacher LM still
    names the in-cluster service it is scaled up behind."""
    docs = _render("inference.vllm_llm_teacher.enabled=true")
    deps = _inference_deployments(docs)

    assert deps["vllm_llm_teacher"]["spec"]["replicas"] == 0
    assert "vllm_llm_teacher" not in _service_urls(docs)
    assert _teacher_api_base(docs) == ("http://cogniverse-vllm-llm-teacher:8000/v1")


def test_teacher_endpoint_uses_the_modal_url_when_external():
    modal_url = "https://amit--cogniverse-vllm-llm-teacher.modal.run"
    docs = _render(
        "inference.vllm_llm_teacher.enabled=true",
        f"inference.vllm_llm_teacher.externalUrl={modal_url}",
        "inference.vllm_llm_teacher.trainingOnly=false",
    )

    assert _service_urls(docs)["vllm_llm_teacher"] == modal_url
    assert _teacher_api_base(docs) == f"{modal_url}/v1"


@pytest.mark.parametrize(
    "external_url",
    (
        "https://amit--cogniverse-vllm-llm-teacher.modal.run/v1",
        "https://amit--cogniverse-vllm-llm-teacher.modal.run/",
    ),
)
def test_teacher_external_url_rejects_trailing_slash_or_v1_suffix(external_url):
    expected = (
        "inference.vllm_llm_teacher.externalUrl must be the service root URL "
        "(no trailing / or /v1)"
    )

    with pytest.raises(AssertionError, match=re.escape(expected)):
        _render(
            "inference.vllm_llm_teacher.enabled=true",
            f"inference.vllm_llm_teacher.externalUrl={external_url}",
        )


def test_external_url_on_the_student_llm_fails_the_render():
    """The primary/teacher LLM endpoints are derived by their own helpers
    with their own override (runtime.primaryLLM.*); externalUrl on the LLM
    services would skip the pod while LLM_ENDPOINT still points at it."""
    with pytest.raises(AssertionError, match="runtime.primaryLLM"):
        _render(
            "inference.vllm_llm_student.enabled=true",
            "inference.vllm_llm_student.externalUrl=https://amit--llm.modal.run",
        )
    # Invalid even while the service is disabled: the key would silently
    # start lying the moment the service is enabled.
    with pytest.raises(AssertionError, match="runtime.primaryLLM"):
        _render("inference.vllm_llm_student.externalUrl=https://amit--llm.modal.run")


def test_every_inference_service_can_be_pointed_off_cluster():
    """A service with no off-cluster hook cannot be moved to Modal at all.

    Every service uses ``externalUrl`` except the student, whose endpoint is
    derived from ``runtime.primaryLLM.apiBase`` — the chart fails the render if
    ``inference.vllm_llm_student.externalUrl`` is set, so it must not have one.
    """
    values = yaml.safe_load((CHART_PATH / "values.yaml").read_text())["inference"]
    services = {
        name: block
        for name, block in values.items()
        if isinstance(block, dict) and "enabled" in block
    }

    without_hook = sorted(n for n, b in services.items() if "externalUrl" not in b)

    assert without_hook == ["vllm_llm_student"], without_hook


def test_external_url_survives_disabling_the_local_pod():
    """Moving a service to Modal means: point the client there AND stop running
    the pod. ``enabled`` governs the pod, ``externalUrl`` governs the client, so
    disabling one must not silently discard the other.
    """
    docs = _render(
        "inference.vllm_llm_teacher.enabled=false",
        "inference.vllm_llm_teacher.externalUrl=https://teacher.example.modal.run",
    )

    assert "cogniverse-vllm-llm-teacher" not in _inference_deployments(docs)
    assert _teacher_api_base(docs) == "https://teacher.example.modal.run/v1"


def test_disabled_external_service_still_consumes_the_bearer_secret():
    docs = _render(
        "inference.vllm_llm_teacher.enabled=false",
        "inference.vllm_llm_teacher.externalUrl=https://teacher.example.modal.run",
    )
    runtime = next(
        d
        for d in docs
        if d.get("kind") == "Deployment"
        and d["metadata"]["name"] == "cogniverse-runtime"
    )
    container = next(
        c
        for c in runtime["spec"]["template"]["spec"]["containers"]
        if c["name"] == "runtime"
    )
    env = {e["name"]: e for e in container["env"]}

    assert env["COGNIVERSE_INFERENCE_API_KEY"]["valueFrom"]["secretKeyRef"] == {
        "name": "cogniverse-inference-api-key",
        "key": "COGNIVERSE_INFERENCE_API_KEY",
        "optional": False,
    }


class TestLlmServingOverlay:
    """Where the chat LLMs are served is orthogonal to the local GPU vendor.

    values.rocm.yaml means 'this host has AMD GPUs'. Folding Modal endpoints
    into it would hand Modal to every ROCm deployment, including ones with no
    Modal account. The redirection is a separate, opt-in, backend-agnostic
    overlay composed on top.
    """

    ROCM = "values.rocm.yaml"
    MODAL = "values.modal-llm.yaml"

    def _runtime_env(self, docs: list[dict]) -> dict:
        runtime = next(
            d
            for d in docs
            if d.get("kind") == "Deployment"
            and d["metadata"]["name"] == "cogniverse-runtime"
        )
        container = next(
            c
            for c in runtime["spec"]["template"]["spec"]["containers"]
            if c["name"] == "runtime"
        )
        return {e["name"]: e for e in container["env"]}

    def test_device_overlay_alone_keeps_the_chat_models_local(self):
        docs = _render(values=self.ROCM)
        env = self._runtime_env(docs)

        deployments = _inference_deployments(docs)
        assert "vllm_llm_student" in deployments
        assert "vllm_llm_teacher" in deployments
        assert (
            env["LLM_ENDPOINT"]["value"] == "http://cogniverse-vllm-llm-student:8000/v1"
        )
        assert (
            env["COGNIVERSE_INFERENCE_API_KEY"]["value"] == "placeholder-no-auth-needed"
        )

    def test_serving_overlay_moves_both_chat_models_off_cluster(self):
        docs = _render(values=(self.ROCM, self.MODAL))
        env = self._runtime_env(docs)

        deployments = _inference_deployments(docs)
        assert "vllm_llm_student" not in deployments
        assert "vllm_llm_teacher" not in deployments
        assert env["LLM_ENDPOINT"]["value"] == (
            "https://amit-jain--cogniverse-vllm-llm-student-inference.modal.run/v1"
        )
        assert _teacher_api_base(docs) == (
            "https://amit-jain--cogniverse-vllm-llm-teacher-inference.modal.run/v1"
        )
        assert env["COGNIVERSE_INFERENCE_API_KEY"]["valueFrom"]["secretKeyRef"] == {
            "name": "cogniverse-inference-api-key",
            "key": "COGNIVERSE_INFERENCE_API_KEY",
            "optional": False,
        }

    def test_serving_overlay_leaves_the_embedders_on_the_local_gpu(self):
        """It redirects the chat models only; the embedders stay where the
        device overlay put them."""
        local = _inference_deployments(_render(values=self.ROCM))
        composed = _inference_deployments(_render(values=(self.ROCM, self.MODAL)))

        assert sorted(set(local) - set(composed)) == [
            "vllm_llm_student",
            "vllm_llm_teacher",
        ]
        assert sorted(set(composed) - set(local)) == []


# Every engine ``inference.<svc>.engine`` accepts, mapped to the container
# name its branch renders. ``fastapi`` names the container after the service
# key; the rest name it after the engine. Anything outside this map is
# refused at render time rather than served as a plain vLLM pod.
_ENGINE_CONTAINER_NAMES = {
    "fastapi": "denseon",
    "gliner": "gliner",
    "pylate": "pylate",
    "vllm": "vllm",
    "vllm_chat": "vllm-chat",
    "vllm_embed": "vllm-embed",
    "vllm_token_embed": "vllm-token-embed",
    "vllm_transcription": "vllm-transcription",
}

# The service whose engine the refusal and branch tests override. Enabled by
# every profile, and its key kebabcases to a name no engine branch produces,
# so the ``fastapi`` container name cannot be confused with an engine's.
_ENGINE_CARRIER = "denseon"


def _render_failure(*set_args: str) -> str:
    """Stderr of a render the chart must refuse."""
    cmd = [
        "helm",
        "template",
        "cogniverse",
        str(CHART_PATH),
        "--set",
        "runtime.qualityMonitor.tenantId=test-tenant",
    ]
    for arg in set_args:
        cmd.extend(["--set", arg])
    result = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert result.returncode != 0, (
        "chart rendered instead of refusing:\n" + result.stdout[:2000]
    )
    return result.stderr


def _shipped_inference_engines() -> dict[str, str]:
    """``{service key: engine}`` over every values file the chart ships."""
    engines: dict[str, str] = {}
    for values_file in sorted(CHART_PATH.glob("values*.yaml")):
        inference = yaml.safe_load(values_file.read_text()).get("inference") or {}
        for key, cfg in inference.items():
            if isinstance(cfg, dict) and "engine" in cfg:
                engines[key] = cfg["engine"]
    return engines


def test_each_engine_renders_the_container_its_branch_names():
    for engine, container_name in _ENGINE_CONTAINER_NAMES.items():
        deps = _inference_deployments(
            _render(
                f"inference.{_ENGINE_CARRIER}.enabled=true",
                f"inference.{_ENGINE_CARRIER}.engine={engine}",
            )
        )
        containers = deps[_ENGINE_CARRIER]["spec"]["template"]["spec"]["containers"]
        assert [c["name"] for c in containers] == [container_name], (
            f"engine {engine!r} rendered the wrong container"
        )


def test_every_engine_the_shipped_values_select_is_one_the_chart_implements():
    """A shipped profile may only name an engine that has a branch.

    ``vllm`` is the default and the one implemented engine no shipped service
    selects by name, so it is the only member of the map that is absent here.
    """
    shipped = _shipped_inference_engines()

    assert shipped == {
        "clap_embed": "fastapi",
        "code_colbert_pylate": "pylate",
        "colbert_pylate": "pylate",
        "denseon": "vllm_embed",
        "face_embed": "fastapi",
        "gliclass": "fastapi",
        "gliner": "gliner",
        "pplx_embed": "vllm_embed",
        "pplx_page_embed": "fastapi",
        "vllm_asr": "vllm_transcription",
        "vllm_colpali": "vllm_token_embed",
        "vllm_llm_pro": "vllm_chat",
        "vllm_llm_student": "vllm_chat",
        "vllm_llm_teacher": "vllm_chat",
        "vllm_omni_embed": "vllm_embed",
    }
    assert set(shipped.values()) == set(_ENGINE_CONTAINER_NAMES) - {"vllm"}


def test_the_pro_pod_serves_its_pinned_model_first_and_paces_only_the_student():
    """Switched on, the pro pod loads first on ROCm, gated on no other model,
    and the student is the one model pod whose start waits on it: serving the pro
    model off-cluster instead leaves every other model Deployment as it is,
    save the student's startup gate and the progress deadline that covers
    it."""
    overlays = ("values.k3s.yaml", "values.rocm.yaml")
    without = _inference_deployments(
        _render(
            "inference.vllm_llm_pro.enabled=false",
            "inference.vllm_llm_pro.externalUrl=https://pro.example.com",
            values=overlays,
        )
    )
    docs = _render("inference.vllm_llm_pro.enabled=true", values=overlays)
    deployments = _inference_deployments(docs)
    pro = deployments.pop("vllm_llm_pro")
    pod = pro["spec"]["template"]["spec"]
    (container,) = pod["containers"]
    spec = INFERENCE_SERVICE_SPECS["vllm_llm_pro"]
    student = copy.deepcopy(deployments["vllm_llm_student"])
    student_pod = student["spec"]["template"]["spec"]
    (student_gate,) = [
        c for c in student_pod["initContainers"] if c["name"] == "startup-gate"
    ]
    student_pod["initContainers"].remove(student_gate)

    assert student["spec"].pop("progressDeadlineSeconds") == 2700
    assert {**deployments, "vllm_llm_student": student} == without
    assert {
        entry["name"]: entry["value"]
        for entry in student_gate["env"]
        if entry["name"].startswith("GATE_")
    } == {
        "GATE_URL": "http://cogniverse-vllm-llm-pro:8000/health",
        "GATE_DEADLINE_SECONDS": "1800",
    }
    assert [c["name"] for c in pod["initContainers"]] == ["model-warm"]
    assert pro["metadata"]["name"] == "cogniverse-vllm-llm-pro"
    assert container["image"] == f"vllm/vllm-openai-rocm:{VLLM_ROCM_IMAGE_TAG}"
    assert container["args"] == [
        "serve",
        spec.model_id,
        "--revision",
        spec.model_revision,
        "--host",
        "0.0.0.0",
        "--port",
        "8000",
        "--enable-server-load-tracking",
        "--max-model-len",
        "16384",
        "--gpu-memory-utilization",
        "0.17",
        "--max-num-seqs",
        "4",
        "--reasoning-parser",
        "gemma4",
        "--attention-backend",
        "ROCM_RDNA_ATTN",
        "--block-size",
        "16",
        "--speculative-config",
        json.dumps(
            {
                "model": spec.draft_model_id,
                "num_speculative_tokens": 4,
                "revision": spec.draft_model_revision,
            },
            separators=(",", ":"),
        ),
    ]
    assert container["resources"] == {
        "limits": {"cpu": "4", "memory": "20Gi"},
        "requests": {"cpu": "4", "memory": "20Gi"},
    }
    assert [
        entry["name"] for entry in container["env"] if entry["name"] == "HF_TOKEN"
    ] == []
    (service,) = [
        d
        for d in docs
        if d.get("kind") == "Service"
        and d["metadata"]["name"] == "cogniverse-vllm-llm-pro"
    ]
    assert (service["spec"]["type"], service["spec"]["ports"]) == (
        "NodePort",
        [
            {
                "port": 8000,
                "targetPort": "http",
                "protocol": "TCP",
                "name": "http",
                "nodePort": 29013,
            }
        ],
    )


def test_the_colpali_native_engine_is_refused():
    """ColPali is served by ``vllm_colpali`` on the ``vllm_token_embed``
    engine. Nothing in the image tooling produces a standalone ColPali sidecar
    image, so the name must fail the render rather than schedule a pod that can
    only ImagePullBackOff."""
    stderr = _render_failure(
        f"inference.{_ENGINE_CARRIER}.enabled=true",
        f"inference.{_ENGINE_CARRIER}.engine=colpali_native",
    )

    assert "colpali_native" in stderr
    assert f"inference.{_ENGINE_CARRIER}.engine" in stderr


def test_an_unrecognised_engine_is_refused_rather_than_served_as_plain_vllm():
    """Generic over the engine name: a typo must fail the render rather than
    quietly serve a plain vLLM pod from whatever image the service names."""
    stderr = _render_failure(
        f"inference.{_ENGINE_CARRIER}.enabled=true",
        f"inference.{_ENGINE_CARRIER}.engine=vllm_token_embeb",
    )

    assert "vllm_token_embeb" in stderr
    assert f"inference.{_ENGINE_CARRIER}.engine" in stderr


def test_shipped_profiles_render_exactly_these_inference_containers():
    """The engine each shipped profile selects, read off the rendered pods."""
    per_profile = {
        profile: {
            key: dep["spec"]["template"]["spec"]["containers"][0]["name"]
            for key, dep in _inference_deployments(_render(values=values)).items()
        }
        for profile, values in {
            "default": (),
            "k3s": ("values.k3s.yaml",),
            "rocm": ("values.rocm.yaml",),
            "modal-llm": ("values.rocm.yaml", "values.modal-llm.yaml"),
        }.items()
    }
    per_profile["devMode"] = {
        key: dep["spec"]["template"]["spec"]["containers"][0]["name"]
        for key, dep in _inference_deployments(
            _render("devMode.enabled=true", "devMode.hostPath=/cogniverse-src")
        ).items()
    }

    assert per_profile == {
        "default": {
            "gliner": "gliner",
            "vllm_asr": "vllm-transcription",
            "vllm_llm_student": "vllm-chat",
            "vllm_llm_teacher": "vllm-chat",
            "vllm_omni_embed": "vllm-embed",
        },
        "devMode": {
            "gliner": "gliner",
            "vllm_asr": "vllm-transcription",
            "vllm_llm_student": "vllm-chat",
            "vllm_llm_teacher": "vllm-chat",
            "vllm_omni_embed": "vllm-embed",
        },
        "k3s": {
            "clap_embed": "clap-embed",
            "gliclass": "gliclass",
            "gliner": "gliner",
            "vllm_asr": "vllm-transcription",
            "vllm_llm_student": "vllm-chat",
            "vllm_llm_teacher": "vllm-chat",
            "vllm_omni_embed": "vllm-embed",
        },
        "modal-llm": {
            "clap_embed": "clap-embed",
            "gliner": "gliner",
            "pplx_page_embed": "pplx-page-embed",
            "vllm_asr": "vllm-transcription",
            "vllm_omni_embed": "vllm-embed",
        },
        "rocm": {
            "clap_embed": "clap-embed",
            "gliner": "gliner",
            "pplx_page_embed": "pplx-page-embed",
            "vllm_asr": "vllm-transcription",
            "vllm_llm_student": "vllm-chat",
            "vllm_llm_teacher": "vllm-chat",
            "vllm_omni_embed": "vllm-embed",
        },
    }


def test_rocm_omni_embed_serves_the_pinned_model_at_one_frame_per_second():
    """The ROCm overlay serves EmbeddingGemma 2 on the GPU from the audio image
    built on the pinned nightly, sampling video at 1 fps, with memory reserved
    as it is limited."""
    docs = _render(values="values.rocm.yaml")
    deployment = _inference_deployments(docs)["vllm_omni_embed"]
    container = deployment["spec"]["template"]["spec"]["containers"][0]

    assert container["image"] == "cogniverse/vllm-audio-rocm:0.1.0"
    assert container["args"] == [
        "serve",
        "google/embeddinggemma-2",
        "--revision",
        "914f7f89142e33e77833254d9c9b90c3cef7303b",
        "--convert",
        "embed",
        "--dtype",
        "auto",
        "--host",
        "0.0.0.0",
        "--port",
        "8000",
        "--enable-server-load-tracking",
        "--runner",
        "pooling",
        "--max-model-len",
        "8192",
        "--limit-mm-per-prompt",
        '{"image":1,"video":1,"audio":1}',
        "--media-io-kwargs",
        '{"video":{"fps":1}}',
        "--mm-processor-cache-gb",
        "0",
        "--gpu-memory-utilization",
        "0.08",
    ]
    assert (
        container["resources"]["requests"]["memory"]
        == container["resources"]["limits"]["memory"]
    )
    k3s_services = _inference_services(
        _render(values=("values.k3s.yaml", "values.rocm.yaml"))
    )
    assert k3s_services["vllm_omni_embed"]["spec"]["ports"][0]["nodePort"] == 29003
    assert _service_urls(docs)["vllm_omni_embed"] == (
        "http://cogniverse-vllm-omni-embed:8000"
    )


def test_every_vllm_service_serves_the_revision_its_spec_pins():
    """Each vLLM-served model the chart can run is launched with the exact
    revision INFERENCE_SERVICE_SPECS pins, so the endpoint the clients
    verify against the spec is the artifact they expect. Rendered with the
    on-demand teacher scaled up, since its pod is what a teacher run starts,
    and with the second serving model and the opt-in ColPali and DenseOn on."""
    from cogniverse_foundation.inference_specs import INFERENCE_SERVICE_SPECS

    docs = _render(
        "inference.vllm_llm_teacher.replicaCount=1",
        "inference.vllm_llm_pro.enabled=true",
        "inference.vllm_colpali.enabled=true",
        "inference.denseon.enabled=true",
        values=("values.k3s.yaml", "values.rocm.yaml"),
    )
    served = {}
    for name, deployment in _inference_deployments(docs).items():
        args = deployment["spec"]["template"]["spec"]["containers"][0].get("args") or []
        if args[:1] == ["serve"]:
            served[name] = (
                args[1],
                args[args.index("--revision") + 1] if "--revision" in args else None,
            )

    assert served == {
        name: (
            INFERENCE_SERVICE_SPECS[name].model_id,
            INFERENCE_SERVICE_SPECS[name].model_revision,
        )
        for name in served
    }
    assert sorted(served) == [
        "denseon",
        "vllm_asr",
        "vllm_colpali",
        "vllm_llm_pro",
        "vllm_llm_student",
        "vllm_llm_teacher",
        "vllm_omni_embed",
    ]


@pytest.mark.parametrize(
    ("service", "parser"),
    [("vllm_llm_student", "gemma4"), ("vllm_llm_teacher", "qwen3")],
)
@pytest.mark.parametrize("values", [None, ("values.k3s.yaml", "values.rocm.yaml")])
def test_chat_llms_return_thinking_apart_from_the_answer(service, parser, values):
    """Each chat model is served with the reasoning parser of its own family,
    so a reply that thought carries the thinking in ``reasoning`` and only the
    answer in ``content``."""
    docs = _render(f"inference.{service}.enabled=true", values=values)
    args = _inference_deployments(docs)[service]["spec"]["template"]["spec"][
        "containers"
    ][0]["args"]
    assert [
        args[i + 1] for i, arg in enumerate(args) if arg == "--reasoning-parser"
    ] == [parser]


def _documented_two_model_values() -> str:
    """The values block docs/operations/models-and-inference.md gives for two
    serving models."""
    guide = (REPO_ROOT / "docs" / "operations" / "models-and-inference.md").read_text()
    (section,) = re.findall(
        r"^### Two serving models\n(.*?)^---$", guide, re.DOTALL | re.MULTILINE
    )
    (block,) = re.findall(r"^```yaml\n(.*?)^```$", section, re.DOTALL | re.MULTILINE)
    return block


def test_the_documented_values_serve_two_models(tmp_path):
    """Going back to a small student with a larger answer model takes only the
    documented values: both pods serve their own model with its draft, the
    router's pro entry and the chunk descriptions move to the pro pod, and the
    student keeps the rest."""
    overlay = tmp_path / "two-models.yaml"
    overlay.write_text(_documented_two_model_values())
    docs = _render(
        "semanticRouter.enabled=true",
        values=("values.k3s.yaml", "values.rocm.yaml", overlay),
    )
    deployments = _inference_deployments(docs)
    served = {}
    for name in ("vllm_llm_student", "vllm_llm_pro"):
        (container,) = deployments[name]["spec"]["template"]["spec"]["containers"]
        args = container["args"]
        draft = json.loads(args[args.index("--speculative-config") + 1])
        served[name] = (
            args[1],
            args[args.index("--revision") + 1],
            args[args.index("--gpu-memory-utilization") + 1],
            args[args.index("--max-num-seqs") + 1],
            (draft["model"], draft["revision"]),
            container["resources"]["limits"],
            deployments[name]["spec"]["replicas"],
        )
    (router,) = [
        yaml.safe_load(d["data"]["config.yaml"])
        for d in docs
        if d["kind"] == "ConfigMap"
        and d["metadata"]["name"] == "cogniverse-semantic-router-config"
    ]
    config = _chart_config(docs)
    pro = INFERENCE_SERVICE_SPECS["vllm_llm_pro"]

    assert served == {
        "vllm_llm_student": (
            "google/gemma-4-e4b-it",
            "ee0ef6023621cff504d758262d4e04895a5af4a2",
            "0.22",
            "8",
            (
                "google/gemma-4-E4B-it-assistant",
                "8d0031ea8c2109e2b1e86bb9368a4539b537f80a",
            ),
            {"cpu": "4", "memory": "24Gi"},
            1,
        ),
        "vllm_llm_pro": (
            pro.model_id,
            pro.model_revision,
            "0.17",
            "4",
            (pro.draft_model_id, pro.draft_model_revision),
            {"cpu": "4", "memory": "20Gi"},
            1,
        ),
    }
    assert {
        m["name"]: (m["provider_model_id"], m["backend_refs"][0]["endpoint"])
        for m in router["providers"]["models"]
    } == {
        "basic-chat": ("google/gemma-4-e4b-it", "cogniverse-vllm-llm-student:8000"),
        "pro-reasoning": (pro.model_id, "cogniverse-vllm-llm-pro:8000"),
    }
    assert config["llm_config"]["primary"]["model"] == "openai/google/gemma-4-e4b-it"
    assert config["llm_config"]["pro"]["model"] == f"openai/{pro.model_id}"
    assert (
        config["backend"]["profiles"][_DEFAULT_VIDEO_PROFILE]["inference_services"][
            "description"
        ]
        == "vllm_llm_pro"
    )


_VLLM_PODS = (
    "denseon",
    "pplx_embed",
    "vllm_asr",
    "vllm_colpali",
    "vllm_llm_pro",
    "vllm_llm_student",
    "vllm_llm_teacher",
    "vllm_omni_embed",
)
_INTERRUPTS_OFF = {"name": "HSA_ENABLE_INTERRUPT", "value": "0"}
_EMBED_ENV = [
    "VLLM_ALLOW_LONG_MAX_MODEL_LEN",
    "MALLOC_ARENA_MAX",
    "HF_HOME",
    "HF_HUB_OFFLINE",
    "VLLM_CACHE_ROOT",
]


def _model_pod_env(
    *set_args: str, values: tuple[str, ...] | None = None
) -> dict[str, list[dict]]:
    docs = _render(
        *(f"inference.{name}.enabled=true" for name in _VLLM_PODS),
        *set_args,
        values=values,
    )
    return {
        name: deployment["spec"]["template"]["spec"]["containers"][0]["env"]
        for name, deployment in _inference_deployments(docs).items()
    }


def test_model_pods_carry_no_gpu_runtime_env_by_default():
    env = _model_pod_env()

    assert {name: [entry["name"] for entry in env[name]] for name in _VLLM_PODS} == {
        "denseon": _EMBED_ENV,
        "pplx_embed": _EMBED_ENV,
        "vllm_omni_embed": _EMBED_ENV,
        "vllm_llm_pro": _EMBED_ENV,
        "vllm_llm_teacher": [*_EMBED_ENV, "HF_TOKEN"],
        "vllm_llm_student": [*_EMBED_ENV, "VLLM_CPU_KVCACHE_SPACE", "HF_TOKEN"],
        "vllm_colpali": [*_EMBED_ENV, "VLLM_CPU_KVCACHE_SPACE"],
        "vllm_asr": ["HF_HOME", "HF_HUB_OFFLINE", "VLLM_CPU_KVCACHE_SPACE"],
    }


def test_no_shipped_values_file_sets_gpu_runtime_env():
    carrying = {
        path.name: sorted(
            name
            for name, service in (
                yaml.safe_load(path.read_text()).get("inference") or {}
            ).items()
            if "gpuRuntimeEnv" in (service or {})
        )
        for path in CHART_PATH.glob("values*.yaml")
    }

    assert carrying == {
        "values.yaml": [],
        "values.cpu.yaml": [],
        "values.cuda.yaml": [],
        "values.k3s.yaml": [],
        "values.modal-llm.yaml": [],
        "values.prod.yaml": [],
        "values.rocm.yaml": [],
        "values.rocm-fast-reading.yaml": [],
    }


def test_gpu_runtime_env_lands_first_on_the_named_pods_of_each_vllm_engine():
    """One service per vLLM engine takes the map, names sorted and values as
    strings, ahead of the variables the chart sets; every other pod keeps
    the env it has without it."""
    plain = _model_pod_env()

    extra = _model_pod_env(
        "inference.vllm_asr.gpuRuntimeEnv.HSA_ENABLE_INTERRUPT=0",
        "inference.vllm_asr.gpuRuntimeEnv.AMD_LOG_LEVEL=1",
        "inference.vllm_llm_student.gpuRuntimeEnv.HSA_ENABLE_INTERRUPT=0",
        "inference.vllm_omni_embed.gpuRuntimeEnv.HSA_ENABLE_INTERRUPT=0",
        "inference.vllm_colpali.gpuRuntimeEnv.HSA_ENABLE_INTERRUPT=0",
    )

    assert extra == {
        **plain,
        "vllm_asr": [
            {"name": "AMD_LOG_LEVEL", "value": "1"},
            _INTERRUPTS_OFF,
            *plain["vllm_asr"],
        ],
        "vllm_llm_student": [_INTERRUPTS_OFF, *plain["vllm_llm_student"]],
        "vllm_omni_embed": [_INTERRUPTS_OFF, *plain["vllm_omni_embed"]],
        "vllm_colpali": [_INTERRUPTS_OFF, *plain["vllm_colpali"]],
    }


def test_gpu_runtime_env_from_an_overrides_file_reaches_the_dev_cluster_pods(
    tmp_path,
):
    overrides = tmp_path / "overrides.yaml"
    overrides.write_text(
        "inference:\n"
        "  vllm_llm_student:\n"
        "    gpuRuntimeEnv:\n"
        '      HSA_ENABLE_INTERRUPT: "0"\n'
        "  vllm_omni_embed:\n"
        "    gpuRuntimeEnv:\n"
        '      HSA_ENABLE_INTERRUPT: "0"\n'
        "  vllm_asr:\n"
        "    gpuRuntimeEnv:\n"
        '      HSA_ENABLE_INTERRUPT: "0"\n'
    )
    dev = ("values.k3s.yaml", "values.rocm.yaml")
    plain = _model_pod_env(values=dev)

    extra = _model_pod_env(values=(*dev, str(overrides)))

    assert [entry["name"] for entry in plain["vllm_llm_student"][:3]] == [
        "PYTORCH_TUNABLEOP_ENABLED",
        "PYTORCH_TUNABLEOP_TUNING",
        "PYTORCH_TUNABLEOP_FILENAME",
    ]
    assert extra == {
        **plain,
        "vllm_llm_student": [_INTERRUPTS_OFF, *plain["vllm_llm_student"]],
        "vllm_omni_embed": [_INTERRUPTS_OFF, *plain["vllm_omni_embed"]],
        "vllm_asr": [_INTERRUPTS_OFF, *plain["vllm_asr"]],
    }


def test_gpu_runtime_env_on_an_engine_that_does_not_read_it_fails_the_render():
    with pytest.raises(AssertionError) as failure:
        _render("inference.gliner.gpuRuntimeEnv.HSA_ENABLE_INTERRUPT=0")

    assert (
        "inference.gliner.gpuRuntimeEnv is read by the vLLM engines only; "
        "engine gliner does not take it"
    ) in str(failure.value)
