"""AudioEmbeddingGenerator and the ingestion failure contract live in core.

The audio agent and the runtime's ingestion path both reach them there, so
the agent imports nothing from the runtime and the error the generator
raises is the class the runtime's per-segment handler catches.
"""

import httpx
import pytest
import requests

from cogniverse_core.common.models.audio_embedding_generator import (
    AudioEmbeddingGenerator,
)
from cogniverse_core.ingestion import exceptions as core_exceptions

pytestmark = [pytest.mark.unit, pytest.mark.ci_fast]


def test_the_audio_agent_uses_the_core_generator():
    from cogniverse_agents import audio_analysis_agent

    assert audio_analysis_agent.AudioEmbeddingGenerator is AudioEmbeddingGenerator


def test_the_runtime_catches_the_errors_the_core_generator_raises():
    from cogniverse_runtime.ingestion import pipeline
    from cogniverse_runtime.ingestion.processors.embedding_generator import (
        embedding_generator_impl,
    )

    assert (
        embedding_generator_impl.EmbeddingGenerationError
        is core_exceptions.EmbeddingGenerationError
    )
    assert embedding_generator_impl.is_transient_failure is (
        core_exceptions.is_transient_failure
    )
    assert pipeline.PipelineException is core_exceptions.PipelineException


def test_blank_text_raises_the_core_embedding_error():
    generator = AudioEmbeddingGenerator(semantic_model="denseon-test")

    with pytest.raises(core_exceptions.EmbeddingGenerationError) as raised:
        generator.generate_semantic_embedding("  ")

    assert str(raised.value) == (
        "Semantic embedding needs non-empty text (Context: "
        "model_name=denseon-test, segment_count=None, embedding_type=semantic)"
    )


def _http_error(cls, status: int):
    request = httpx.Request("POST", "http://svc/v1/embeddings")
    if cls is httpx.HTTPStatusError:
        return cls(
            "boom", request=request, response=httpx.Response(status, request=request)
        )
    response = requests.Response()
    response.status_code = status
    return cls("boom", response=response)


@pytest.mark.parametrize(
    ("error", "transient"),
    [
        (_http_error(requests.HTTPError, 503), True),
        (_http_error(requests.HTTPError, 400), False),
        (_http_error(httpx.HTTPStatusError, 502), True),
        (_http_error(httpx.HTTPStatusError, 404), False),
        (requests.ConnectionError("refused"), True),
        (httpx.ReadTimeout("slow"), True),
        (TimeoutError("slow"), True),
        (ValueError("bad input"), False),
    ],
)
def test_is_transient_failure_classifies_by_type_and_status(error, transient):
    assert core_exceptions.is_transient_failure(error) is transient


def test_is_transient_failure_follows_the_cause_chain():
    wrapped = core_exceptions.EmbeddingGenerationError("segment failed")
    wrapped.__cause__ = requests.ConnectionError("refused")

    assert core_exceptions.is_transient_failure(wrapped) is True


@pytest.fixture
def in_process_generator():
    """The in-process CLAP path with a real ClapModel and ClapProcessor."""
    from tests.utils.tiny_clap import tiny_clap

    generator = AudioEmbeddingGenerator()
    generator._clap_model, generator._clap_processor = tiny_clap()
    return generator


def test_in_process_acoustic_embedding_is_the_models_audio_projection(
    in_process_generator,
):
    import numpy as np
    import torch

    samples = (0.3 * np.sin(2 * np.pi * 440 * np.arange(48000) / 48000)).astype(
        np.float32
    )

    embedding = in_process_generator.generate_acoustic_embedding(audio_array=samples)

    with torch.no_grad():
        expected = in_process_generator.clap_model.get_audio_features(
            **in_process_generator.clap_processor(
                audio=samples, sampling_rate=48000, return_tensors="pt"
            )
        ).pooler_output[0]
    assert embedding.tolist() == expected.tolist()
    assert float(np.linalg.norm(embedding)) == pytest.approx(1.0)


def test_in_process_acoustic_text_embedding_is_the_models_text_projection(
    in_process_generator,
):
    import numpy as np
    import torch

    embedding = in_process_generator.generate_acoustic_text_embedding(
        "rain on a tin roof"
    )

    with torch.no_grad():
        expected = in_process_generator.clap_model.get_text_features(
            **in_process_generator.clap_processor(
                text=["rain on a tin roof"], return_tensors="pt", padding=True
            )
        ).pooler_output[0]
    assert embedding.tolist() == expected.tolist()
    assert float(np.linalg.norm(embedding)) == pytest.approx(1.0)
