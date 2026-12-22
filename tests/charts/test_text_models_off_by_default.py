"""EmbeddingGemma 2 embeds all text; DenseOn, LateOn and LateOn-Code are
switched on one at a time, and no shipped default needs one of them."""

import json
import re
import subprocess
from pathlib import Path

import pytest
import yaml

from cogniverse_foundation.config.entrypoint_env import resolve_library_env_defaults
from cogniverse_foundation.config.text_embedding import (
    DEFAULT_TEXT_EMBEDDING_MODEL,
    embedding_service_spec,
)
from tests.fixtures.chart_models import OPT_IN_TEXT_MODELS

REPO_ROOT = Path(__file__).resolve().parents[2]
CHART_PATH = REPO_ROOT / "charts" / "cogniverse"
SHIPPED = REPO_ROOT / "configs" / "config.json"

PROD_SECRETS = (
    "minio.rootPassword=overlay-secret",
    "openshell.server.sshHandshakeSecret=overlay-secret",
    "phoenix.postgres.auth.password=overlay-secret",
    "redis.auth.password=overlay-secret",
    "runtime.primaryLLM.apiBase=https://student.example.com/v1",
)
LOCAL_ROCM = ("values.k3s.yaml", "values.rocm.yaml")
COMPOSITIONS = {
    "base": ((), ()),
    "k3s": (("values.k3s.yaml",), ()),
    "k3s-cpu": (("values.k3s.yaml", "values.cpu.yaml"), ()),
    "k3s-rocm": (LOCAL_ROCM, ()),
    "k3s-rocm-modal": ((*LOCAL_ROCM, "values.modal-llm.yaml"), ()),
    "k3s-cuda": (("values.k3s.yaml", "values.cuda.yaml"), ()),
    "prod": (("values.prod.yaml",), PROD_SECRETS),
    "prod-cuda": (("values.prod.yaml", "values.cuda.yaml"), PROD_SECRETS),
}


def _helm(files, sets) -> subprocess.CompletedProcess:
    command = ["helm", "template", "cogniverse", str(CHART_PATH)]
    for name in files:
        command += ["-f", str(CHART_PATH / name)]
    for value in ("runtime.qualityMonitor.tenantId=test-tenant", *sets):
        command += ["--set", value]
    return subprocess.run(command, capture_output=True, text=True, check=False)


def _render(files=(), sets=()) -> list[dict]:
    result = _helm(files, sets)
    assert result.returncode == 0, result.stderr
    return [d for d in yaml.safe_load_all(result.stdout) if d]


def _refusal(files=(), sets=()) -> str:
    """The message the chart's validation refuses the values with."""
    result = _helm(files, sets)
    assert result.returncode != 0, "chart rendered instead of refusing"
    return result.stderr.splitlines()[0].split("): ", 1)[1]


def _config(docs: list[dict]) -> dict:
    [config_map] = [
        d
        for d in docs
        if d["kind"] == "ConfigMap" and d["metadata"]["name"] == "cogniverse-config"
    ]
    return json.loads(config_map["data"]["config.json"])


def _deployments(docs: list[dict]) -> dict[str, dict]:
    return {
        component.removeprefix("inference-"): d
        for d in docs
        if d["kind"] == "Deployment"
        and (
            component := d["metadata"]["labels"].get("app.kubernetes.io/component", "")
        ).startswith("inference-")
    }


def _runtime_env(docs: list[dict]) -> dict[str, str]:
    [runtime] = [
        d
        for d in docs
        if d["kind"] == "Deployment" and d["metadata"]["name"] == "cogniverse-runtime"
    ]
    container = runtime["spec"]["template"]["spec"]["containers"][0]
    return {e["name"]: e.get("value") for e in container["env"]}


def _served(docs: list[dict]) -> dict[str, str]:
    return json.loads(_runtime_env(docs)["INFERENCE_SERVICE_URLS"])


def _gates(docs: list[dict]) -> dict[str, str]:
    """The service each gated model pod waits for before it starts."""
    gates = {}
    for name, deployment in _deployments(docs).items():
        for init in deployment["spec"]["template"]["spec"].get("initContainers", []):
            if init["name"] == "startup-gate":
                env = {e["name"]: e["value"] for e in init["env"]}
                gates[name] = re.fullmatch(
                    r"http://cogniverse-(.+):\d+/health", env["GATE_URL"]
                ).group(1)
    return gates


def defaults_on_unserved_models(config: dict, served: set[str]) -> list[str]:
    """Every default of ``config`` that needs an inference service outside
    ``served``: the profile a search or an upload of a type uses when none is
    named, the profiles beside it, the text model, and the second pass while it
    is on."""
    profiles = config["backend"]["profiles"]
    selected = [
        (f"default_profiles.{kind}", name)
        for kind, default in config["backend"]["default_profiles"].items()
        for name in (default["profile"], *default.get("beside", []))
    ]
    reranking = config["reranking"]
    if reranking["enabled"]:
        selected.append(("reranking.second_pass", reranking["second_pass"]["profile"]))
    needed = [
        (f"{where}={name}", service)
        for where, name in selected
        for service in (profiles[name].get("inference_services") or {}).values()
    ]
    needed += [
        (
            f"{where}.embedding_model={model}",
            embedding_service_spec(model).name,
        )
        for where, model in (
            ("config", config["embedding_model"]),
            *(
                (f"{where}={name}", profiles[name]["embedding_model"])
                for where, name in selected
                if profiles[name].get("encoder") == "semantic"
            ),
        )
    ]
    return sorted(
        f"{where} needs {service}" for where, service in needed if service not in served
    )


def _synthetic_config(**changes) -> dict:
    config = {
        "embedding_model": "google/embeddinggemma-2",
        "reranking": {"enabled": False, "second_pass": {"profile": "late"}},
        "backend": {
            "profiles": {
                "pages": {"inference_services": {"embedding": "page_embed"}},
                "text": {"inference_services": {"embedding": "vllm_omni_embed"}},
                "late": {"inference_services": {"embedding": "colbert_pylate"}},
                "wiki": {
                    "encoder": "semantic",
                    "embedding_model": "google/embeddinggemma-2",
                },
                "old_wiki": {
                    "encoder": "semantic",
                    "embedding_model": "lightonai/DenseOn",
                },
            },
            "default_profiles": {
                "document": {"profile": "pages", "beside": ["text"]},
                "wiki": {"profile": "wiki"},
            },
        },
    }
    for path, value in changes.items():
        *parents, leaf = path.split("__")
        target = config
        for key in parents:
            target = target[key]
        target[leaf] = value
    return config


SYNTHETIC_SERVED = {"page_embed", "vllm_omni_embed"}


@pytest.mark.parametrize(
    ("changes", "expected"),
    [
        ({}, []),
        (
            {"backend__default_profiles__document": {"profile": "late"}},
            ["default_profiles.document=late needs colbert_pylate"],
        ),
        (
            {
                "backend__default_profiles__document": {
                    "profile": "pages",
                    "beside": ["text", "late"],
                }
            },
            ["default_profiles.document=late needs colbert_pylate"],
        ),
        (
            {"embedding_model": "lightonai/DenseOn"},
            ["config.embedding_model=lightonai/DenseOn needs denseon"],
        ),
        (
            {"backend__default_profiles__wiki": {"profile": "old_wiki"}},
            [
                "default_profiles.wiki=old_wiki.embedding_model=lightonai/DenseOn "
                "needs denseon"
            ],
        ),
        (
            {"reranking__enabled": True},
            ["reranking.second_pass=late needs colbert_pylate"],
        ),
    ],
    ids=["served", "default", "beside", "text-model", "semantic", "second-pass"],
)
def test_the_detector_names_each_default_that_needs_an_unserved_model(
    changes, expected
):
    assert (
        defaults_on_unserved_models(_synthetic_config(**changes), SYNTHETIC_SERVED)
        == expected
    )


@pytest.mark.parametrize("composition", sorted(COMPOSITIONS))
def test_no_shipped_default_needs_a_model_that_is_off(composition):
    docs = _render(*COMPOSITIONS[composition])
    served = set(_served(docs))

    assert defaults_on_unserved_models(_config(docs), served) == []
    assert embedding_service_spec(DEFAULT_TEXT_EMBEDDING_MODEL).name in served
    assert served & set(OPT_IN_TEXT_MODELS) == set()
    assert set(_deployments(docs)) & set(OPT_IN_TEXT_MODELS) == set()


@pytest.mark.parametrize("composition", ["k3s-rocm", "k3s-cuda"])
def test_the_local_config_defaults_are_served_on_every_gpu_overlay(composition):
    """configs/config.json selects the defaults the GPU overlays serve."""
    served = set(_served(_render(*COMPOSITIONS[composition])))

    assert defaults_on_unserved_models(json.loads(SHIPPED.read_text()), served) == []


def test_the_shipped_startup_chain_skips_the_models_that_are_off():
    assert _gates(_render(LOCAL_ROCM)) == {
        "vllm_llm_student": "vllm-llm-pro",
        "vllm_omni_embed": "vllm-llm-student",
        "vllm_asr": "vllm-omni-embed",
        "pplx_page_embed": "vllm-asr",
    }


@pytest.mark.parametrize("name", OPT_IN_TEXT_MODELS)
def test_switching_one_model_on_adds_only_its_pod_and_its_place_in_the_chain(name):
    shipped = _render(LOCAL_ROCM)
    docs = _render(LOCAL_ROCM, (f"inference.{name}.enabled=true",))
    host = f"cogniverse-{name.replace('_', '-')}"

    assert set(_deployments(docs)) - set(_deployments(shipped)) == {name}
    assert set(_deployments(shipped)) - set(_deployments(docs)) == set()
    assert _served(docs) == {**_served(shipped), name: f"http://{host}:8000"}
    assert _gates(docs) == {
        **_gates(shipped),
        name: "vllm-asr",
        "pplx_page_embed": host.removeprefix("cogniverse-"),
    }
    pod = _deployments(docs)[name]["spec"]["template"]["spec"]
    assert {v["name"] for v in pod["volumes"]} >= {"kfd", "dri"}
    # Every default stays as shipped, the text model included.
    assert _config(docs) == _config(shipped)


def test_denseon_has_the_memory_its_start_needs():
    """Its API and engine processes hold 4.0 GiB at the end of a start."""
    docs = _render(LOCAL_ROCM, ("inference.denseon.enabled=true",))
    container = _deployments(docs)["denseon"]["spec"]["template"]["spec"]["containers"]

    assert container[0]["resources"] == {
        "limits": {"cpu": "4", "memory": "6Gi"},
        "requests": {"cpu": "1", "memory": "6Gi"},
    }


def _text_embedder(docs, monkeypatch, tmp_path) -> tuple[str, str]:
    """The text model and its address, as the rendered runtime resolves them
    from its config.json and environment at startup."""
    path = tmp_path / "config.json"
    path.write_text(json.dumps(_config(docs)))
    monkeypatch.setenv("COGNIVERSE_CONFIG", str(path))
    for name in ("COGNIVERSE_SEMANTIC_EMBED_URL", "COGNIVERSE_SEMANTIC_EMBED_MODEL"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv(
        "INFERENCE_SERVICE_URLS", _runtime_env(docs)["INFERENCE_SERVICE_URLS"]
    )
    resolved = resolve_library_env_defaults()
    return resolved["semantic_embed_model"], resolved["semantic_embed_url"]


def test_the_text_model_moves_once_its_service_runs_and_teacher_runs_keep_it(
    monkeypatch, tmp_path
):
    model = "config.embeddingModel=lightonai/DenseOn"
    served = (model, "inference.denseon.enabled=true")
    kept_up = (
        "argo.optimization.teacherRun.pauses={vllm_colpali,vllm_llm_pro,"
        "vllm_omni_embed,vllm_asr,code_colbert_pylate,pplx_page_embed,ingestor}"
    )

    assert _text_embedder(_render(LOCAL_ROCM), monkeypatch, tmp_path) == (
        "google/embeddinggemma-2",
        "http://cogniverse-vllm-omni-embed:8000",
    )

    assert _refusal(LOCAL_ROCM, (model,)) == (
        "config.embeddingModel=lightonai/DenseOn is served by no enabled "
        "inference service or externalUrl"
    )
    assert _refusal(LOCAL_ROCM, served) == (
        "argo.optimization.teacherRun.pauses names denseon, which serves "
        "config.embeddingModel=lightonai/DenseOn: an optimization run embeds "
        "text with it"
    )
    docs = _render(LOCAL_ROCM, (*served, kept_up))
    assert _text_embedder(docs, monkeypatch, tmp_path) == (
        "lightonai/DenseOn",
        "http://cogniverse-denseon:8000",
    )
    wiki = _config(docs)["backend"]["profiles"]["wiki_semantic"]
    assert wiki["embedding_model"] == "lightonai/DenseOn"


def test_the_second_pass_is_off_and_turns_on_with_lateon():
    on = "config.secondPass=true"

    assert _config(_render(LOCAL_ROCM))["reranking"]["enabled"] is False
    assert _refusal(LOCAL_ROCM, (on,)) == (
        "config.secondPass=true with "
        "reranking.second_pass.profile=document_text_semantic binds "
        "inference_services.embedding to colbert_pylate: set "
        "inference.colbert_pylate.enabled=true or "
        "inference.colbert_pylate.externalUrl"
    )
    enabled = _render(LOCAL_ROCM, (on, "inference.colbert_pylate.enabled=true"))
    assert _config(enabled)["reranking"]["enabled"] is True


@pytest.mark.parametrize(
    ("kind", "profile", "service"),
    [
        ("document", "document_text_semantic", "colbert_pylate"),
        ("audio", "audio_clap_semantic", "colbert_pylate"),
        ("code", "code_lateon_mv", "code_colbert_pylate"),
    ],
)
def test_a_late_interaction_profile_is_selectable_once_its_service_runs(
    kind, profile, service
):
    select = f"config.defaultProfiles.{kind}={profile}"

    assert _refusal(LOCAL_ROCM, (select,)) == (
        f"{select} binds inference_services.embedding to {service}: set "
        f"inference.{service}.enabled=true or inference.{service}.externalUrl"
    )
    docs = _render(LOCAL_ROCM, (select, f"inference.{service}.enabled=true"))
    assert _config(docs)["backend"]["default_profiles"][kind]["profile"] == profile
