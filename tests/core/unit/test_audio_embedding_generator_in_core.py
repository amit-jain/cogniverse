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
