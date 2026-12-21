"""Which model embeds a deployment's text, and what it is sent."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from cogniverse_foundation.config.entrypoint_env import resolve_library_env_defaults
from cogniverse_foundation.config.text_embedding import (
    DEFAULT_TEXT_EMBEDDING_MODEL,
    TEXT_PROMPTS,
    TextEmbedder,
    TextEmbedderNotDeployedError,
    embedding_service_spec,
    text_embedder,
)
from cogniverse_foundation.config.unified_config import SystemConfig
from tests.fixtures.shipped_config import load_shipped_config

pytestmark = [pytest.mark.unit, pytest.mark.ci_fast]

REPO = Path(__file__).resolve().parents[3]
URLS = {
    "vllm_omni_embed": "http://omni:8000",
    "denseon": "http://denseon:8000",
    "gliner": "http://gliner:8080",
}


def test_embeddinggemma_2_embeds_text_unless_the_config_names_another_model():
    assert text_embedder(SystemConfig(inference_service_urls=URLS)) == TextEmbedder(
        model="google/embeddinggemma-2",
        service="vllm_omni_embed",
        url="http://omni:8000",
    )
    assert text_embedder(
        SystemConfig(inference_service_urls=URLS, embedding_model="lightonai/DenseOn")
    ) == TextEmbedder(
        model="lightonai/DenseOn", service="denseon", url="http://denseon:8000"
    )


@pytest.mark.parametrize("urls", [{}, {"denseon": "http://denseon:8000"}])
def test_an_undeployed_text_model_raises_naming_its_service(urls):
    with pytest.raises(TextEmbedderNotDeployedError) as failure:
        text_embedder(SystemConfig(inference_service_urls=urls))

    assert str(failure.value) == (
        "google/embeddinggemma-2 embeds text and is served by the "
        "'vllm_omni_embed' inference service, which is not deployed. "
        f"Available: {sorted(urls)}"
    )


def test_a_model_no_service_embeds_with_raises():
    with pytest.raises(ValueError) as failure:
        embedding_service_spec("google/gemma-4-e4b-it")

    assert str(failure.value).startswith(
        "embedding model 'google/gemma-4-e4b-it' is served by 0 inference "
        "services, expected one. Embedding models: ["
    )
    assert "'google/embeddinggemma-2'" in str(failure.value)


def test_each_model_reads_its_own_prompts():
    gemma, denseon = (
        TEXT_PROMPTS["google/embeddinggemma-2"],
        TEXT_PROMPTS["lightonai/DenseOn"],
    )
    assert gemma.query == "task: search result | query: "
    assert gemma.document_prompt() == "title: none | text: "
    assert gemma.document_prompt(" Snow {clip}\n plan ") == (
        "title: Snow {clip} plan | text: "
    )
    assert denseon.query == "query: "
    assert denseon.document_prompt("Snow clip") == "document: "


def test_the_model_round_trips_through_the_stored_system_config():
    stored = SystemConfig(embedding_model="lightonai/DenseOn").to_dict()
    assert stored["embedding_model"] == "lightonai/DenseOn"
    assert SystemConfig.from_dict(stored).embedding_model == "lightonai/DenseOn"

    del stored["embedding_model"]
    assert (
        SystemConfig.from_dict(stored).embedding_model == DEFAULT_TEXT_EMBEDDING_MODEL
    )


@pytest.fixture
def config_file(tmp_path, monkeypatch):
    for name in ("COGNIVERSE_SEMANTIC_EMBED_URL", "COGNIVERSE_SEMANTIC_EMBED_MODEL"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("INFERENCE_SERVICE_URLS", json.dumps(URLS))
    path = tmp_path / "config.json"
    monkeypatch.setenv("COGNIVERSE_CONFIG", str(path))

    def _write(**values):
        path.write_text(json.dumps(values))

    return _write


def _resolved() -> tuple:
    env = resolve_library_env_defaults()
    return env["semantic_embed_model"], env["semantic_embed_url"]


def test_the_entrypoint_reads_the_model_from_config_and_its_url_from_the_service_map(
    config_file, monkeypatch
):
    config_file(embedding_model="lightonai/DenseOn")
    assert _resolved() == ("lightonai/DenseOn", "http://denseon:8000")

    config_file(embedding_model="google/embeddinggemma-2")
    assert _resolved() == ("google/embeddinggemma-2", "http://omni:8000")

    config_file(search_backend="vespa")
    assert _resolved() == ("google/embeddinggemma-2", "http://omni:8000")

    monkeypatch.setenv("COGNIVERSE_SEMANTIC_EMBED_MODEL", "lightonai/DenseOn")
    monkeypatch.setenv("COGNIVERSE_SEMANTIC_EMBED_URL", "https://denseon.example")
    assert _resolved() == ("lightonai/DenseOn", "https://denseon.example")


@pytest.mark.parametrize(
    "path",
    [
        REPO / "configs/config.json",
        REPO / "charts/cogniverse/files/config.json",
        REPO / "configs/examples/config.example.json",
    ],
)
def test_shipped_configs_embed_text_with_embeddinggemma_2(path):
    shipped = load_shipped_config(path)
    assert shipped["embedding_model"] == DEFAULT_TEXT_EMBEDDING_MODEL
    wiki = shipped["backend"]["profiles"].get("wiki_semantic")
    if wiki is not None:
        assert (wiki["embedding_model"], wiki["encoder"]) == (
            DEFAULT_TEXT_EMBEDDING_MODEL,
            "semantic",
        )
