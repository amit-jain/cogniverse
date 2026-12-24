import pytest

from cogniverse_foundation.inference_specs import (
    INFERENCE_SERVICE_SPECS,
    EndpointAuth,
    InferenceServiceSpec,
    get_inference_service_spec,
)

EXPECTED_MODELS = {
    "vllm_colpali": (
        "TomoroAI/tomoro-colqwen3-embed-4b",
        "bf790bd8780b098b86453444632a184bb770be1a",
        320,
    ),
    "colbert_pylate": (
        "lightonai/LateOn",
        "c01907b70557ee5c7753680d4819a5cce1674b83",
        128,
    ),
    "code_colbert_pylate": (
        "lightonai/LateOn-Code-edge",
        "07ef20f406c86badca122464808f4cac2f6e4b25",
        48,
    ),
    "denseon": (
        "lightonai/DenseOn",
        "cb9947ebccb33862d24e3c7ca2edb25e51acd887",
        768,
    ),
    "gliner": (
        "urchade/gliner_large-v2.1",
        "abd49a1f1ebc12af1be84d06f6848221cf96dcad",
        None,
    ),
    "gliclass": (
        "knowledgator/gliclass-v4-edge",
        "885af1af8a07edf4ed34df83ca0d995ed8201283",
        None,
    ),
    "vllm_llm_student": (
        "google/gemma-4-12B-it-qat-w4a16-ct",
        "1d2c2d7f2466070e69d6fb3fd5ce9a7d75f2f6ee",
        None,
    ),
    "vllm_llm_teacher": (
        "RedHatAI/Qwen3.8-27B-INT4",
        "71dface38d4cbfa34121f1d446d4a0fa1025f13c",
        None,
    ),
    "vllm_llm_pro": (
        "google/gemma-4-12B-it-qat-w4a16-ct",
        "1d2c2d7f2466070e69d6fb3fd5ce9a7d75f2f6ee",
        None,
    ),
    "vllm_asr": (
        "openai/whisper-large-v3-turbo",
        "41f01f3fe87f28c78e2fbf8b568835947dd65ed9",
        None,
    ),
    "clap_embed": (
        "laion/clap-htsat-unfused",
        "8fa0f1c6d0433df6e97c127f64b2a1d6c0dcda8a",
        512,
    ),
    "face_embed": (
        "buffalo_l",
        "80ffe37d8a5940d59a7384c201a2a38d4741f2f3c51eef46ebb28218a7b0ca2f",
        512,
    ),
    "vllm_omni_embed": (
        "google/embeddinggemma-2",
        "914f7f89142e33e77833254d9c9b90c3cef7303b",
        768,
    ),
    "pplx_embed": (
        "perplexity-ai/pplx-embed-v1-0.6b",
        "2c4d510dd4a732063c31a0f70193e35067b51fd8",
        1024,
    ),
    "pplx_page_embed": (
        "perplexity-ai/pplx-embed-v2-context-0.6b",
        "91073e9a1fa6f797033647ee7acc6ff27aad77fb",
        1024,
    ),
}

CLUSTER_ONLY_SERVICES = {
    "gliclass",
    "pplx_embed",
    "pplx_page_embed",
    "vllm_llm_pro",
    "vllm_omni_embed",
}

EXPECTED_HF_TOKEN_SERVICES = {"vllm_llm_student", "vllm_llm_teacher"}


def test_definitions_pin_every_production_model_contract():
    observed = {
        name: (spec.model_id, spec.model_revision, spec.output_dimension)
        for name, spec in INFERENCE_SERVICE_SPECS.items()
    }

    assert observed == EXPECTED_MODELS


def test_tomoro_definition_retains_the_production_encoder_dimension():
    spec = get_inference_service_spec("vllm_colpali")

    assert spec.model_id == "TomoroAI/tomoro-colqwen3-embed-4b"
    assert spec.output_dimension == 320
    assert spec.auth is EndpointAuth.BEARER
    assert spec.min_containers == 0


def test_teacher_definition_pins_the_production_chat_contract():
    spec = get_inference_service_spec("vllm_llm_teacher")

    assert spec == InferenceServiceSpec(
        name="vllm_llm_teacher",
        model_id="RedHatAI/Qwen3.8-27B-INT4",
        model_revision="71dface38d4cbfa34121f1d446d4a0fa1025f13c",
        output_dimension=None,
        gpu_candidates=("H100", "A100-80GB", "L40S"),
        requires_hf_token=True,
        context_window=16384,
    )
    assert spec.boot_deadline_seconds == 600.0
    assert spec.scaledown_window == 300


def test_exact_hf_token_services_are_the_chat_models():
    observed = {
        name for name, spec in INFERENCE_SERVICE_SPECS.items() if spec.requires_hf_token
    }

    assert observed == EXPECTED_HF_TOKEN_SERVICES


def test_each_modal_service_has_an_independent_scale_to_zero_app():
    specs = tuple(
        spec for spec in INFERENCE_SERVICE_SPECS.values() if spec.modal_deployable
    )

    assert len(specs) == 10
    assert len({spec.modal_app for spec in specs}) == 10
    assert all(
        spec.modal_app == f"cogniverse-{spec.name.replace('_', '-')}" for spec in specs
    )
    assert all(spec.min_containers == 0 for spec in specs)
    assert {spec.name: spec.scaledown_window for spec in specs} == {
        name: 300 for name in set(EXPECTED_MODELS) - CLUSTER_ONLY_SERVICES
    }
    assert set(EXPECTED_MODELS) - CLUSTER_ONLY_SERVICES == {spec.name for spec in specs}
    assert all(spec.boot_deadline_seconds == 600.0 for spec in specs)


def test_chat_models_scale_down_after_the_window_every_service_shares():
    shared = InferenceServiceSpec.__dataclass_fields__["scaledown_window"].default
    assert shared == 300
    assert get_inference_service_spec("vllm_llm_student").scaledown_window == shared
    assert get_inference_service_spec("vllm_llm_teacher").scaledown_window == shared


def test_mutable_or_missing_model_revisions_are_rejected():
    for spec in INFERENCE_SERVICE_SPECS.values():
        assert spec.model_revision
        assert spec.model_revision not in {"main", "master", "latest"}


def test_cluster_only_services_are_exactly_the_router_the_pro_pod_and_the_embedders():
    assert {
        name
        for name, spec in INFERENCE_SERVICE_SPECS.items()
        if not spec.modal_deployable
    } == CLUSTER_ONLY_SERVICES


def test_pro_definition_pins_the_cluster_only_chat_contract():
    assert get_inference_service_spec("vllm_llm_pro") == InferenceServiceSpec(
        name="vllm_llm_pro",
        model_id="google/gemma-4-12B-it-qat-w4a16-ct",
        model_revision="1d2c2d7f2466070e69d6fb3fd5ce9a7d75f2f6ee",
        output_dimension=None,
        gpu_candidates=(),
        context_window=16384,
        modal_deployable=False,
        draft_model_id="google/gemma-4-12B-it-assistant",
        draft_model_revision="3b0b0a4a3b31b5556516329227fb55f275c23c9f",
    )


def test_omni_embed_definition_pins_the_cluster_only_contract():
    assert get_inference_service_spec("vllm_omni_embed") == InferenceServiceSpec(
        name="vllm_omni_embed",
        model_id="google/embeddinggemma-2",
        model_revision="914f7f89142e33e77833254d9c9b90c3cef7303b",
        output_dimension=768,
        gpu_candidates=(),
        context_window=8192,
        modal_deployable=False,
    )


def test_a_cluster_only_spec_with_modal_gpus_is_refused():
    with pytest.raises(ValueError) as exc:
        InferenceServiceSpec(
            name="vllm_omni_embed",
            model_id="google/embeddinggemma-2",
            model_revision="914f7f89142e33e77833254d9c9b90c3cef7303b",
            output_dimension=768,
            gpu_candidates=("L4",),
            modal_deployable=False,
        )

    assert str(exc.value) == (
        "vllm_omni_embed: a cluster-only service names no Modal GPU candidates"
    )


def test_unknown_service_is_an_error():
    with pytest.raises(KeyError, match="unknown inference service 'missing'"):
        get_inference_service_spec("missing")


@pytest.mark.parametrize("window", (0, -1))
def test_a_non_positive_context_window_is_refused_at_construction(window: int):
    with pytest.raises(ValueError) as exc:
        InferenceServiceSpec(
            name="vllm_llm_teacher",
            model_id="RedHatAI/Qwen3.8-27B-INT4",
            model_revision="71dface38d4cbfa34121f1d446d4a0fa1025f13c",
            output_dimension=None,
            gpu_candidates=("H100",),
            context_window=window,
        )

    assert str(exc.value) == (
        f"vllm_llm_teacher: context_window must be a positive token count, got {window}"
    )


# Decode is memory-bandwidth bound, so the chat models' throughput tracks GPU
# bandwidth almost linearly. Measured on a deployed student: L4 (300 GB/s) served
# 21-24 tok/s, which is no better than the local APU. H100 (3350 GB/s) and
# A100-80GB (2039 GB/s) are the tiers that make offloading the compiles worthwhile.
_HIGH_BANDWIDTH_GPUS = ("H100", "A100-80GB")


def test_chat_models_prefer_a_high_bandwidth_gpu():
    chat_services = sorted(
        name for name, spec in INFERENCE_SERVICE_SPECS.items() if spec.requires_hf_token
    )

    assert chat_services == ["vllm_llm_student", "vllm_llm_teacher"]
    for name in chat_services:
        candidates = get_inference_service_spec(name).gpu_candidates
        assert candidates[0] in _HIGH_BANDWIDTH_GPUS, name
        assert candidates == ("H100", "A100-80GB", "L40S"), name


@pytest.mark.parametrize("revision", [None, "", "main", "master", "latest"])
def test_a_draft_model_without_an_immutable_revision_is_refused(revision):
    with pytest.raises(ValueError) as refused:
        InferenceServiceSpec(
            name="chat",
            model_id="org/model",
            model_revision="0123456789abcdef0123456789abcdef01234567",
            output_dimension=None,
            gpu_candidates=(),
            modal_deployable=False,
            draft_model_id="org/draft",
            draft_model_revision=revision,
        )

    assert str(refused.value) == (
        "chat: draft_model_revision must identify an immutable artifact"
    )


def test_a_draft_revision_without_a_draft_model_is_refused():
    with pytest.raises(ValueError) as refused:
        InferenceServiceSpec(
            name="chat",
            model_id="org/model",
            model_revision="0123456789abcdef0123456789abcdef01234567",
            output_dimension=None,
            gpu_candidates=(),
            modal_deployable=False,
            draft_model_revision="0123456789abcdef0123456789abcdef01234567",
        )

    assert str(refused.value) == "chat: draft_model_revision names no draft_model_id"


def test_student_definition_pins_its_draft_model():
    spec = get_inference_service_spec("vllm_llm_student")

    assert (spec.draft_model_id, spec.draft_model_revision) == (
        "google/gemma-4-12B-it-assistant",
        "3b0b0a4a3b31b5556516329227fb55f275c23c9f",
    )
