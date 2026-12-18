"""Real ``pplx_embed`` (pplx-embed on vLLM): the served vectors are the model's own.

Resolves the cluster's service and pins what the production client relies on:

- the production client's 8-bit vectors for four documents (one batch) and
  two queries equal the 8-bit form of the vectors the model's own
  ``transformers`` code gives on CPU, recorded by
  ``scripts/record_model_references.py``;
- a text past the 8,192-token context surfaces the server's 400.
"""

from __future__ import annotations

import pytest

from cogniverse_core.common.models.model_loaders import ModelLoaderFactory
from tests.utils.model_references import load_reference

pytestmark = [
    pytest.mark.requires_models,
    pytest.mark.slow,
    pytest.mark.integration,
]

MODEL = "perplexity-ai/pplx-embed-v1-0.6b"


@pytest.fixture(scope="module")
def pplx(remote_inference):
    endpoint = remote_inference.resolve("pplx_embed")
    model, _ = ModelLoaderFactory.create_loader(
        MODEL,
        {"model_loader": "pplx_embed", "remote_inference_url": endpoint.base_url},
        _resolved_headers=dict(endpoint.headers),
    ).load_model()
    try:
        yield model
    finally:
        model._close()


def test_served_8bit_vectors_equal_the_models_own(pplx):
    reference = load_reference("pplx_embed")
    documents = [case for case in reference["cases"] if not case["is_query"]]
    queries = [case for case in reference["cases"] if case["is_query"]]

    assert pplx.encode([case["text"] for case in documents]).tolist() == [
        case["int8"] for case in documents
    ]
    assert [
        pplx.encode([case["text"]], is_query=True)[0].tolist() for case in queries
    ] == [case["int8"] for case in queries]


def test_a_text_past_the_context_is_refused_by_the_server(pplx):
    with pytest.raises(ValueError) as caught:
        pplx.encode(["word " * 9000])

    assert str(caught.value).startswith(
        f"pplx_embed at {pplx.endpoint_url} rejected the request (400): "
    )
