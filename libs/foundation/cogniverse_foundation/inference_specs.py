"""Canonical production model contracts for Modal inference services."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from types import MappingProxyType
from typing import Mapping

# Image tag every CPU and CUDA vLLM service runs: the official vllm-openai and
# vllm-openai-cpu images built from this vLLM commit, multi-arch (amd64 and
# arm64).
VLLM_IMAGE_TAG = "nightly-3f1bcfd82bb2e93fcd364fc7a5491718453a77e2"
# The vllm-openai-rocm release every ROCm vLLM service runs: it serves Gemma
# 4's attention on the RDNA kernels (ROCM_RDNA_ATTN), and its ROCm runtime
# keeps no thread polling an idle GPU.
VLLM_ROCM_IMAGE_TAG = "v0.35.0"


class EndpointAuth(StrEnum):
    """Authentication scheme required by an inference endpoint."""

    BEARER = "bearer"
    MODAL_PROXY = "modal_proxy"


@dataclass(frozen=True, slots=True)
class InferenceServiceSpec:
    """Immutable deployment and response contract for one inference service."""

    name: str
    model_id: str
    model_revision: str
    output_dimension: int | None
    gpu_candidates: tuple[str, ...]
    requires_hf_token: bool = False
    source_revision: str | None = None
    auth: EndpointAuth = EndpointAuth.BEARER
    modal_object: str = "Inference"
    health_path: str = "/health"
    models_path: str = "/v1/models"
    # Tokens the served engine accepts per request: launched as
    # --max-model-len and published as max_model_len. None for services that
    # serve the model default.
    context_window: int | None = None
    scaledown_window: int = 300
    # Pre-measurement cold-start budget for the scale-to-zero Modal app.
    # This is the shared deadline the runtime teacher probe uses when the
    # endpoint is external and needs to wake from zero.
    boot_deadline_seconds: float = 600.0
    min_containers: int = 0
    # False for a service the local cluster serves and Modal never deploys.
    modal_deployable: bool = True
    # The draft model a chat service speculates with, pinned like the model.
    draft_model_id: str | None = None
    draft_model_revision: str | None = None

    def __post_init__(self) -> None:
        if not self.model_revision or self.model_revision in {
            "main",
            "master",
            "latest",
        }:
            raise ValueError(
                f"{self.name}: model_revision must identify an immutable artifact"
            )
        if self.draft_model_id is not None and (
            not self.draft_model_revision
            or self.draft_model_revision in {"main", "master", "latest"}
        ):
            raise ValueError(
                f"{self.name}: draft_model_revision must identify an immutable artifact"
            )
        if self.draft_model_id is None and self.draft_model_revision is not None:
            raise ValueError(
                f"{self.name}: draft_model_revision names no draft_model_id"
            )
        if not self.modal_deployable:
            if self.gpu_candidates:
                raise ValueError(
                    f"{self.name}: a cluster-only service names no Modal GPU candidates"
                )
        elif not self.gpu_candidates:
            raise ValueError(f"{self.name}: at least one GPU candidate is required")
        if self.context_window is not None and self.context_window <= 0:
            raise ValueError(
                f"{self.name}: context_window must be a positive token count, "
                f"got {self.context_window}"
            )

    @property
    def modal_app(self) -> str:
        """Stable Modal deployment name for this service."""

        return f"cogniverse-{self.name.replace('_', '-')}"


def _spec(
    name: str,
    model_id: str,
    model_revision: str,
    output_dimension: int | None,
    *gpu_candidates: str,
    requires_hf_token: bool = False,
    source_revision: str | None = None,
    context_window: int | None = None,
    draft_model_id: str | None = None,
    draft_model_revision: str | None = None,
) -> InferenceServiceSpec:
    return InferenceServiceSpec(
        name=name,
        model_id=model_id,
        model_revision=model_revision,
        output_dimension=output_dimension,
        gpu_candidates=gpu_candidates,
        requires_hf_token=requires_hf_token,
        source_revision=source_revision,
        context_window=context_window,
        draft_model_id=draft_model_id,
        draft_model_revision=draft_model_revision,
    )


INFERENCE_SERVICE_SPECS: Mapping[str, InferenceServiceSpec] = MappingProxyType(
    {
        "vllm_colpali": _spec(
            "vllm_colpali",
            "TomoroAI/tomoro-colqwen3-embed-4b",
            "bf790bd8780b098b86453444632a184bb770be1a",
            320,
            "L4",
            "A10",
            "L40S",
            context_window=4096,
        ),
        "colbert_pylate": _spec(
            "colbert_pylate",
            "lightonai/LateOn",
            "c01907b70557ee5c7753680d4819a5cce1674b83",
            128,
            "T4",
            "L4",
        ),
        "code_colbert_pylate": _spec(
            "code_colbert_pylate",
            "lightonai/LateOn-Code-edge",
            "07ef20f406c86badca122464808f4cac2f6e4b25",
            48,
            "T4",
            "L4",
        ),
        "denseon": _spec(
            "denseon",
            "lightonai/DenseOn",
            "cb9947ebccb33862d24e3c7ca2edb25e51acd887",
            768,
            "T4",
            "L4",
        ),
        "gliner": _spec(
            "gliner",
            "urchade/gliner_large-v2.1",
            "abd49a1f1ebc12af1be84d06f6848221cf96dcad",
            None,
            "T4",
            "L4",
        ),
        "vllm_llm_student": _spec(
            "vllm_llm_student",
            "google/gemma-4-12B-it-qat-w4a16-ct",
            "1d2c2d7f2466070e69d6fb3fd5ce9a7d75f2f6ee",
            None,
            "H100",
            "A100-80GB",
            "L40S",
            requires_hf_token=True,
            context_window=16384,
            draft_model_id="google/gemma-4-12B-it-assistant",
            draft_model_revision="3b0b0a4a3b31b5556516329227fb55f275c23c9f",
        ),
        "vllm_llm_teacher": _spec(
            "vllm_llm_teacher",
            "RedHatAI/Qwen3.8-27B-INT4",
            "71dface38d4cbfa34121f1d446d4a0fa1025f13c",
            None,
            "H100",
            "A100-80GB",
            "L40S",
            requires_hf_token=True,
            context_window=16384,
        ),
        "vllm_llm_pro": InferenceServiceSpec(
            name="vllm_llm_pro",
            model_id="google/gemma-4-12B-it-qat-w4a16-ct",
            model_revision="1d2c2d7f2466070e69d6fb3fd5ce9a7d75f2f6ee",
            output_dimension=None,
            gpu_candidates=(),
            context_window=16384,
            modal_deployable=False,
            draft_model_id="google/gemma-4-12B-it-assistant",
            draft_model_revision="3b0b0a4a3b31b5556516329227fb55f275c23c9f",
        ),
        "vllm_asr": _spec(
            "vllm_asr",
            "openai/whisper-large-v3-turbo",
            "41f01f3fe87f28c78e2fbf8b568835947dd65ed9",
            None,
            "T4",
            "L4",
            context_window=448,
        ),
        "clap_embed": _spec(
            "clap_embed",
            "laion/clap-htsat-unfused",
            "8fa0f1c6d0433df6e97c127f64b2a1d6c0dcda8a",
            512,
            "T4",
            "L4",
        ),
        "face_embed": _spec(
            "face_embed",
            "buffalo_l",
            "80ffe37d8a5940d59a7384c201a2a38d4741f2f3c51eef46ebb28218a7b0ca2f",
            512,
            "T4",
            "L4",
        ),
        "gliclass": InferenceServiceSpec(
            name="gliclass",
            model_id="knowledgator/gliclass-v4-edge",
            model_revision="885af1af8a07edf4ed34df83ca0d995ed8201283",
            output_dimension=None,
            gpu_candidates=(),
            modal_deployable=False,
        ),
        "vllm_omni_embed": InferenceServiceSpec(
            name="vllm_omni_embed",
            model_id="google/embeddinggemma-2",
            model_revision="914f7f89142e33e77833254d9c9b90c3cef7303b",
            output_dimension=768,
            gpu_candidates=(),
            context_window=8192,
            modal_deployable=False,
        ),
        "pplx_embed": InferenceServiceSpec(
            name="pplx_embed",
            model_id="perplexity-ai/pplx-embed-v1-0.6b",
            model_revision="2c4d510dd4a732063c31a0f70193e35067b51fd8",
            output_dimension=1024,
            gpu_candidates=(),
            context_window=8192,
            modal_deployable=False,
        ),
        "pplx_page_embed": InferenceServiceSpec(
            name="pplx_page_embed",
            model_id="perplexity-ai/pplx-embed-v2-context-0.6b",
            model_revision="91073e9a1fa6f797033647ee7acc6ff27aad77fb",
            output_dimension=1024,
            gpu_candidates=(),
            modal_deployable=False,
        ),
    }
)


def get_inference_service_spec(name: str) -> InferenceServiceSpec:
    """Return the canonical contract for ``name`` or reject unknown services."""

    try:
        return INFERENCE_SERVICE_SPECS[name]
    except KeyError:
        raise KeyError(f"unknown inference service {name!r}") from None
