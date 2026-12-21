"""The model that embeds text: memories, wiki pages, job actions, training
queries.

One model embeds a deployment's text, named by ``embedding_model`` in
config.json. Each model reads its own prompts, and vectors of two models are
not comparable, so the prompts are defined here beside the model and every
caller takes model and endpoint together from ``text_embedder``.
"""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, Mapping

from cogniverse_foundation.inference_specs import (
    INFERENCE_SERVICE_SPECS,
    InferenceServiceSpec,
)

if TYPE_CHECKING:
    from cogniverse_foundation.config.unified_config import SystemConfig

DEFAULT_TEXT_EMBEDDING_MODEL = "google/embeddinggemma-2"


@dataclass(frozen=True, slots=True)
class TextPrompts:
    """What a model expects before a query and before a document.

    ``document`` is a format string; ``{title}`` takes the document's title,
    or ``none``. A model whose prompt has no ``{title}`` reads no title.
    """

    query: str
    document: str

    def document_prompt(self, title: str | None = None) -> str:
        return self.document.format(title=" ".join((title or "").split()) or "none")


NO_PROMPTS = TextPrompts(query="", document="")

TEXT_PROMPTS: Mapping[str, TextPrompts] = MappingProxyType(
    {
        "google/embeddinggemma-2": TextPrompts(
            query="task: search result | query: ",
            document="title: {title} | text: ",
        ),
        "lightonai/DenseOn": TextPrompts(query="query: ", document="document: "),
    }
)


class TextEmbedderNotDeployedError(RuntimeError):
    """The deployment does not serve the model that embeds its text."""


@dataclass(frozen=True, slots=True)
class TextEmbedder:
    """The model that embeds text and the endpoint that serves it."""

    model: str
    service: str
    url: str


def embedding_service_spec(model: str) -> InferenceServiceSpec:
    """The inference service that serves the embedding model ``model``."""
    serving = [
        spec
        for spec in INFERENCE_SERVICE_SPECS.values()
        if spec.model_id == model and spec.output_dimension is not None
    ]
    if len(serving) != 1:
        known = sorted(
            spec.model_id
            for spec in INFERENCE_SERVICE_SPECS.values()
            if spec.output_dimension is not None
        )
        raise ValueError(
            f"embedding model {model!r} is served by {len(serving)} inference "
            f"services, expected one. Embedding models: {known}"
        )
    return serving[0]


def text_embedder(system_config: SystemConfig) -> TextEmbedder:
    """The model and endpoint that embed this deployment's text."""
    model = system_config.embedding_model
    service = embedding_service_spec(model).name
    urls = system_config.inference_service_urls or {}
    url = urls.get(service)
    if not url:
        raise TextEmbedderNotDeployedError(
            f"{model} embeds text and is served by the {service!r} inference "
            f"service, which is not deployed. Available: {sorted(urls)}"
        )
    return TextEmbedder(model=model, service=service, url=url)
