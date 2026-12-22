"""Media agents must resolve query encoders through QueryEncoderFactory so the
deployed inference sidecar (SystemConfig.inference_service_urls) is used.

Before the fix, DocumentAgent and ImageSearchAgent constructed bare local
encoders -- ColBERTQueryEncoder(embedding_dim=128) and
ColPaliQueryEncoder(model_name=...) -- that never consult
inference_service_urls, so text hits a local pylate ImportError and visual a
"ColQwen3/Tomoro remote-only" RuntimeError in every real deployment while the
sibling /search route resolves the same profile's encoder correctly through the
factory. These pin the agents onto that same wiring, and pin the factory to
fail loud (naming the service) when a profile declares a sidecar but no URL is
configured, instead of silently attempting a local load.
"""

import json
from pathlib import Path

import pytest

from cogniverse_core.query.encoders import QueryEncoderFactory

pytestmark = [pytest.mark.unit, pytest.mark.ci_fast]


def _memory_config_manager():
    """The ConfigManager the runtime binds into this agent, over an in-memory store."""
    from cogniverse_foundation.config.manager import ConfigManager
    from tests.utils.memory_store import InMemoryConfigStore

    store = InMemoryConfigStore()
    store.initialize()
    return ConfigManager(store=store)


_CONFIG = json.loads(Path("configs/config.json").read_text())
_COLBERT_URL = "http://sentinel-colbert:8000"
_COLPALI_URL = "http://sentinel-colpali:8000"
_OMNI_URL = "http://sentinel-omni:8000"
_PAGE_URL = "http://sentinel-page:8000"


class _MergedConfig:
    """The ConfigUtils shape create_encoder consumes: ``.get("backend")`` for
    the profile table and ``.inference_service_urls`` for sidecar resolution.
    This is exactly the two-method contract the real merged config exposes."""

    def __init__(self, urls):
        self.inference_service_urls = dict(urls)

    def get(self, key, default=None):
        return _CONFIG.get(key, default)


@pytest.fixture(autouse=True)
def _clear_encoder_cache():
    # create_encoder keys the cache on (model, service, dim), not the URL, so a
    # stale entry from another test would mask the wiring under test.
    QueryEncoderFactory._encoder_cache.clear()
    yield
    QueryEncoderFactory._encoder_cache.clear()


@pytest.fixture
def wired():
    return _MergedConfig(
        {
            "colbert_pylate": _COLBERT_URL,
            "vllm_colpali": _COLPALI_URL,
            "vllm_omni_embed": _OMNI_URL,
            "pplx_page_embed": _PAGE_URL,
        }
    )


def _document_agent(encoder_config, visual_profile="document_pplx_page_mv"):
    from cogniverse_agents.document_agent import DocumentAgent, DocumentAgentDeps

    agent = DocumentAgent(
        deps=DocumentAgentDeps(
            text_profile="document_text_semantic",
            visual_profile=visual_profile,
            vespa_endpoint="http://localhost:8080",
            tenant_id="acme:acme",
            encoder_config=encoder_config,
        )
    )
    agent.bind_config_manager(_memory_config_manager())
    return agent


def _image_agent(encoder_config, image_profile="image_embeddinggemma2_sv"):
    from cogniverse_agents.image_search_agent import (
        ImageSearchAgent,
        ImageSearchDeps,
    )

    agent = ImageSearchAgent(
        deps=ImageSearchDeps(
            vespa_endpoint="http://localhost:8080",
            tenant_id="acme:acme",
            image_profile=image_profile,
            image_schema=image_profile,
            encoder_config=encoder_config,
        )
    )
    agent.bind_config_manager(_memory_config_manager())
    return agent


class TestDocumentAgentEncoderWiring:
    def test_text_encoder_routes_through_deployed_colbert_sidecar(self, wired):
        enc = _document_agent(wired).text_query_encoder
        # Remote mode: the ColBERT model is the requests-backed wrapper pointed
        # at the configured colbert_pylate URL, not a local pylate load.
        assert enc.model.__class__.__name__ == "ColBERTRemoteWrapper"
        assert enc.model.endpoint_url == _COLBERT_URL

    def test_visual_encoder_routes_through_the_deployed_page_service(self, wired):
        enc = _document_agent(wired).query_encoder
        assert type(enc).__name__ == "PplxPageQueryEncoder"
        assert enc.inference_service_url == _PAGE_URL

    @pytest.mark.colpali
    def test_visual_encoder_routes_through_deployed_colpali_sidecar(self, wired):
        enc = _document_agent(wired, "document_visual_colpali").query_encoder
        assert enc._remote_client is not None
        assert enc._remote_client.endpoint_url == _COLPALI_URL

    def test_declared_sidecar_without_url_fails_loud(self):
        agent = _document_agent(_MergedConfig({}))
        with pytest.raises(ValueError, match="colbert_pylate"):
            _ = agent.text_query_encoder


class TestImageSearchAgentEncoderWiring:
    def test_encoder_routes_through_the_deployed_omni_service(self, wired):
        enc = _image_agent(wired).query_encoder
        assert type(enc).__name__ == "EmbeddingGemma2QueryEncoder"
        assert enc.inference_service_url == _OMNI_URL

    @pytest.mark.colpali
    def test_encoder_routes_through_deployed_colpali_sidecar(self, wired):
        enc = _image_agent(wired, "image_colpali_mv").query_encoder
        assert enc._remote_client is not None
        assert enc._remote_client.endpoint_url == _COLPALI_URL

    @pytest.mark.parametrize(
        ("image_profile", "service"),
        [
            ("image_embeddinggemma2_sv", "vllm_omni_embed"),
            pytest.param("image_colpali_mv", "vllm_colpali", marks=pytest.mark.colpali),
        ],
    )
    def test_declared_sidecar_without_url_fails_loud(self, image_profile, service):
        agent = _image_agent(_MergedConfig({}), image_profile)
        with pytest.raises(ValueError, match=service):
            _ = agent.query_encoder
