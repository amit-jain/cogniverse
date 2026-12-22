"""
Integration tests for search router with real Vespa backend.

Tests verify the full wiring between routers, ConfigManager (VespaConfigStore),
BackendRegistry, SchemaLoader, and the served video query encoder with real
documents fed into Vespa.
"""

import json
import logging
import time

import pytest
import requests
from PIL import Image

from cogniverse_core.query.encoders import (
    EmbeddingGemma2QueryEncoder,
    QueryEncoderFactory,
)
from tests.runtime.integration.conftest import (
    EMBEDDING_MODEL,
    TENANT_B,
    TENANT_B_PROFILE,
    VIDEO_SCHEMA,
)
from tests.utils.omni_stand_in import sign_bits

logger = logging.getLogger(__name__)

TENANT_SCHEMA_NAME = f"{VIDEO_SCHEMA}_test_unit"


@pytest.fixture
def embedding_service_configured(config_manager):
    """Register a URL for the ``test_embedding`` service without serving it.

    ``GET /search/profiles`` advertises a profile when its embedding service
    resolves to a URL; it never encodes, so no model server is required.
    """
    sys_cfg = config_manager.get_system_config()
    previous = dict(sys_cfg.inference_service_urls)
    sys_cfg.inference_service_urls = dict(previous)
    sys_cfg.inference_service_urls["test_embedding"] = "http://embed.invalid:8000"
    sys_cfg.inference_service_urls["vllm_omni_embed"] = (
        "http://vllm-omni-embed.invalid:8000"
    )
    config_manager.set_system_config(sys_cfg)
    QueryEncoderFactory._encoder_cache.clear()
    yield
    sys_cfg = config_manager.get_system_config()
    sys_cfg.inference_service_urls = previous
    config_manager.set_system_config(sys_cfg)
    QueryEncoderFactory._encoder_cache.clear()


@pytest.fixture(scope="module")
def seeded_documents(vespa_instance, video_search_url):
    """Feed documents embedded by the served model into Vespa for search tests."""
    encoder = EmbeddingGemma2QueryEncoder(video_search_url)

    test_docs = [
        {
            "color": (255, 0, 0),
            "title": "Red sunset landscape",
            "video_id": "sunset_vid",
        },
        {
            "color": (0, 0, 255),
            "title": "Ocean waves coastal scene",
            "video_id": "ocean_vid",
        },
        {
            "color": (0, 128, 0),
            "title": "Forest trail nature walk",
            "video_id": "forest_vid",
        },
    ]

    http_port = vespa_instance["http_port"]

    for i, doc_info in enumerate(test_docs):
        img = Image.new("RGB", (224, 224), color=doc_info["color"])

        doc_id = f"search_test_doc_{i}"
        vespa_doc = {
            "fields": {
                "video_id": doc_info["video_id"],
                "video_title": doc_info["title"],
                "segment_id": 0,
                "start_time": 0.0,
                "end_time": 5.0,
                "segment_description": doc_info["title"],
                "audio_transcript": "",
                "embedding_binary": {"values": sign_bits(encoder.encode_image(img))},
            }
        }

        resp = requests.post(
            f"http://localhost:{http_port}/document/v1/video/{TENANT_SCHEMA_NAME}/docid/{doc_id}",
            json=vespa_doc,
            timeout=10,
        )
        assert resp.status_code in [200, 201], (
            f"Failed to feed doc {doc_id}: {resp.status_code}: {resp.text[:200]}"
        )

    time.sleep(5)

    yield test_docs

    for i in range(len(test_docs)):
        doc_id = f"search_test_doc_{i}"
        try:
            requests.delete(
                f"http://localhost:{http_port}/document/v1/video/{TENANT_SCHEMA_NAME}/docid/{doc_id}",
                timeout=5,
            )
        except Exception:
            pass


@pytest.mark.integration
@pytest.mark.ci_fast
@pytest.mark.requires_vespa
class TestListProfilesIntegration:
    def test_list_profiles_from_vespa_config(
        self, search_client, embedding_service_configured
    ):
        """GET /search/profiles returns the tenant profiles it can serve.

        ``test_chunks`` is advertised only while its ``test_embedding``
        service has a configured URL.
        """
        resp = search_client.get("/search/profiles?tenant_id=test:unit")

        assert resp.status_code == 200
        data = resp.json()
        assert data["tenant_id"] == "test:unit"

        profile_names = {p["name"] for p in data["profiles"]}
        assert data["count"] == len(data["profiles"])
        assert {n for n in profile_names if n.startswith("test_")} == {
            "test_chunks",
            "test_embeddinggemma2",
        }

        assert "test_chunks" in profile_names
        assert "test_embeddinggemma2" in profile_names

        profiles_by_name = {p["name"]: p for p in data["profiles"]}
        assert profiles_by_name["test_chunks"]["model"] == EMBEDDING_MODEL
        assert profiles_by_name["test_chunks"]["type"] == "video"
        assert (
            profiles_by_name["test_embeddinggemma2"]["model"]
            == "google/embeddinggemma-2"
        )
        assert profiles_by_name["test_embeddinggemma2"]["type"] == "video"

    def test_list_profiles_tenant_scoping(self, search_client):
        """GET /search/profiles?tenant_id=tenant_b advertises what tenant_b seeded.

        The tenant is seeded with one profile and that profile's schema, so the
        whole advertised set is that one profile: nothing the default tenant
        was seeded with crosses over.
        """
        resp = search_client.get(f"/search/profiles?tenant_id={TENANT_B}")

        assert resp.status_code == 200
        data = resp.json()
        assert data["tenant_id"] == TENANT_B
        assert data["count"] == 1
        assert data["profiles"] == [
            {
                "name": TENANT_B_PROFILE.profile_name,
                "model": TENANT_B_PROFILE.embedding_model,
                "type": TENANT_B_PROFILE.type,
            }
        ]

        profile_names = {p["name"] for p in data["profiles"]}
        assert profile_names == {TENANT_B_PROFILE.profile_name}
        assert profile_names.isdisjoint({"test_chunks", "test_embeddinggemma2"})


@pytest.mark.integration
@pytest.mark.requires_vespa
@pytest.mark.requires_inference("vllm_omni_embed")
class TestSearchIntegration:
    # No ``ci_fast`` marker: ``seeded_documents`` embeds with the served model,
    # which a CI runner has no endpoint for.

    def test_search_returns_real_results(
        self,
        search_client,
        seeded_documents,
        video_search_url,
    ):
        """POST /search with the served encoder and real Vespa documents.

        Verifies SearchService works through the full chain:
        ConfigManager -> profile lookup -> real encoder creation -> encode query ->
        VespaSearchBackend -> Vespa query -> ranked results from seeded documents.
        Real Phoenix telemetry captures spans via TelemetryManager singleton.
        """
        resp = search_client.post(
            "/search",
            json={
                "query": "sunset landscape scenery",
                "profile": "test_chunks",
                "strategy": "default",
                "top_k": 5,
                "tenant_id": "test:unit",
            },
        )

        assert resp.status_code == 200
        data = resp.json()
        assert data["query"] == "sunset landscape scenery"
        assert data["profile"] == "test_chunks"
        assert isinstance(data["results"], list)
        assert data["results_count"] == len(data["results"])
        assert data["results_count"] > 0, (
            "Real encoder + seeded docs should return results"
        )

    def test_search_stream_returns_real_results(
        self,
        search_client,
        seeded_documents,
        video_search_url,
    ):
        """POST /search (stream=True) with the served encoder — verifies SSE path.

        Real Phoenix telemetry captures spans via TelemetryManager singleton.
        """
        resp = search_client.post(
            "/search",
            json={
                "query": "ocean waves water",
                "profile": "test_chunks",
                "strategy": "default",
                "top_k": 3,
                "stream": True,
                "tenant_id": "test:unit",
            },
        )

        assert resp.status_code == 200
        assert resp.headers["content-type"].startswith("text/event-stream")

        events = []
        for line in resp.text.strip().split("\n"):
            if line.startswith("data: "):
                events.append(json.loads(line[6:]))

        assert len(events) == 2
        assert events[0]["type"] == "status"
        assert events[0]["query"] == "ocean waves water"
        assert events[1]["type"] == "final"
        assert events[1]["data"]["query"] == "ocean waves water"
        assert isinstance(events[1]["data"]["results"], list)
        assert len(events[1]["data"]["results"]) > 0

    def test_configless_backend_creation_does_not_poison_search(
        self,
        search_client,
        seeded_documents,
        video_search_url,
        vespa_instance,
        config_manager,
        schema_loader,
    ):
        """Startup wires a shared search backend before any query (the
        synthetic-data service, via a config-less get_search_backend). That
        creation must not leave the cached backend dialing localhost:8080 or
        without an encoder — otherwise every later search connection-errors or
        returns 0 results. Reproduces the exact startup ordering by creating
        the shared instance config-less, then querying through the router.
        """
        from cogniverse_core.registries.backend_registry import BackendRegistry

        # Evict any healthy instance an earlier test created so our config-less
        # creation is first, exactly as main.py's synthetic_backend wiring runs
        # before the first request.
        BackendRegistry.clear_instances()
        try:
            BackendRegistry.get_instance().get_search_backend(
                name="vespa",
                config_manager=config_manager,
                schema_loader=schema_loader,
            )

            resp = search_client.post(
                "/search",
                json={
                    "query": "sunset landscape scenery",
                    "profile": "test_chunks",
                    "strategy": "default",
                    "top_k": 5,
                    "tenant_id": "test:unit",
                },
            )

            assert resp.status_code == 200
            data = resp.json()
            assert data["results_count"] > 0, (
                "Config-less shared backend poisoned the search "
                "(localhost dial / dropped encoder): 0 results"
            )

            shared = BackendRegistry.get_instance().get_search_backend(
                name="vespa",
                config_manager=config_manager,
                schema_loader=schema_loader,
            )
            inner = shared._vespa_search_backend
            assert inner is not None
            assert inner.backend_url == "http://localhost"
            assert inner.backend_port == vespa_instance["http_port"]
            # The shared instance holds no baked-in encoder — results above
            # prove the per-request encoder threaded through query_dict was used.
            assert inner.query_encoder is None
        finally:
            BackendRegistry.clear_instances()
