"""A Vespa soft-timeout (HTTP 200 + root.errors) is surfaced, not swallowed.

The media search agents read root.children after only a status check, so a
degraded query (200 + root.errors code 12 + partial children) returned
incomplete results as if complete. vespa_search_children raises instead —
mirroring the base search_backend._process_results contract.
"""

from __future__ import annotations

import pytest

from cogniverse_agents.search.vespa_query import (
    VespaSearchDegraded,
    vespa_hit_fields,
    vespa_search_children,
)
from cogniverse_vespa.search_timeout import SearchTimedOut

pytestmark = [pytest.mark.unit, pytest.mark.ci_fast]


def test_soft_timeout_body_raises():
    degraded = {
        "root": {
            "errors": [{"code": 12, "summary": "Timeout", "message": "timed out"}],
            "children": [],  # partial/empty on a soft timeout
        }
    }
    with pytest.raises(VespaSearchDegraded, match="errors"):
        vespa_search_children(degraded)


def test_clean_body_returns_children():
    ok = {"root": {"children": [{"fields": {"id": "d1"}}, {"fields": {"id": "d2"}}]}}
    hits = vespa_search_children(ok)
    assert [h["fields"]["id"] for h in hits] == ["d1", "d2"]


def test_empty_result_is_not_an_error():
    assert vespa_search_children({"root": {"children": []}}) == []
    assert vespa_search_children({}) == []


def test_non_dict_coverage_shape_does_not_crash():
    body = {"root": {"coverage": "full", "children": [{"fields": {"id": "d1"}}]}}
    assert len(vespa_search_children(body)) == 1


def test_degraded_coverage_warns_but_returns_hits(caplog):
    import logging

    body = {
        "root": {
            "coverage": {"degraded": {"timeout": True}},
            "children": [{"fields": {"id": "d1"}}],
        }
    }
    with caplog.at_level(logging.WARNING):
        hits = vespa_search_children(body)
    assert len(hits) == 1
    assert any("degraded" in r.getMessage().lower() for r in caplog.records)


def test_a_caller_that_needs_every_match_gets_an_error_for_a_partial_answer():
    children = [{"fields": {"id": "d1"}}]
    coverage = {"coverage": 50, "full": False, "degraded": {"timeout": True}}
    with pytest.raises(VespaSearchDegraded) as raised:
        vespa_search_children(
            {"root": {"coverage": coverage, "children": children}},
            "edges of docA",
            whole=True,
        )
    assert str(raised.value) == (
        "Vespa searched only part of the documents [edges of docA]: "
        "{'coverage': 50, 'full': False, 'degraded': {'timeout': True}}"
    )
    full = {"coverage": 100, "full": True}
    assert (
        vespa_search_children(
            {"root": {"coverage": full, "children": children}}, whole=True
        )
        == children
    )


class _DegradedHTTPResponse:
    """HTTP 200 whose body carries root.errors — a Vespa soft-timeout."""

    status_code = 200
    text = "ok"

    hits = []

    def get_json(self):
        return {
            "root": {
                "errors": [{"code": 12, "summary": "Timeout", "message": "timed out"}],
                "coverage": {"degraded": {"timeout": True}},
                "children": [],
            }
        }

    def json(self):
        return self.get_json()


@pytest.mark.asyncio
async def test_document_text_search_raises_on_degraded_body(monkeypatch):
    """search_documents surfaces a soft timeout as the query that ran out of
    its ranking's budget, sent once."""
    from pathlib import Path

    import numpy as np

    from cogniverse_agents.document_agent import DocumentAgent, DocumentAgentDeps
    from cogniverse_core.schemas.filesystem_loader import FilesystemSchemaLoader
    from tests.fixtures.shipped_config import shipped_profiles_config

    posted = []

    def post(url, json=None, timeout=None):
        posted.append((url, json["ranking.profile"], json["timeout"], timeout))
        return _DegradedHTTPResponse()

    monkeypatch.setattr("requests.post", post)
    agent = DocumentAgent(
        deps=DocumentAgentDeps(
            text_profile="document_text_semantic",
            visual_profile="document_pplx_page_mv",
            tenant_id="t1",
            vespa_endpoint="http://localhost:1",
            deployed_document_schemas=("document_text",),
            encoder_config=shipped_profiles_config(),
            schema_loader=FilesystemSchemaLoader(Path("configs/schemas")),
        )
    )
    # Bypass the lazy ColBERT load — the seam under test is the Vespa response.
    agent._text_query_encoder = type(
        "_Enc", (), {"encode": staticmethod(lambda q: np.zeros((4, 128), np.float32))}
    )()
    with pytest.raises(SearchTimedOut) as raised:
        await agent.search_documents(query="quarterly report", strategy="text", limit=3)
    assert (raised.value.schema, raised.value.ranking, raised.value.timeout_s) == (
        "document_text_t1_t1",
        "hybrid_float_bm25",
        2.0,
    )
    assert posted == [("http://localhost:1/search/", "hybrid_float_bm25", "2.0s", 7.0)]


@pytest.mark.asyncio
async def test_audio_transcript_search_raises_on_degraded_body(monkeypatch):
    """search_audio surfaces a soft timeout through both except layers as the
    query that ran out of its ranking's budget."""
    from pathlib import Path

    from cogniverse_agents.audio_analysis_agent import (
        AudioAnalysisAgent,
        AudioAnalysisDeps,
    )
    from cogniverse_core.schemas.filesystem_loader import FilesystemSchemaLoader
    from cogniverse_foundation.config.manager import ConfigManager
    from cogniverse_foundation.config.unified_config import SystemConfig
    from cogniverse_vespa.search_backend import VespaSearchBackend
    from tests.utils.memory_store import InMemoryConfigStore

    store = InMemoryConfigStore()
    store.initialize()
    config_manager = ConfigManager(store=store)
    config_manager.set_system_config(
        SystemConfig(backend_url="http://localhost", backend_port=8080)
    )
    schema_loader = FilesystemSchemaLoader(Path("configs/schemas"))
    agent = AudioAnalysisAgent(
        deps=AudioAnalysisDeps(
            audio_profile="audio_clap_semantic",
            audio_schema="audio_content",
            acoustic_service="clap_embed",
            tenant_id="t1",
            vespa_endpoint="http://localhost:1",
            config_manager=config_manager,
            schema_loader=schema_loader,
            backend_config={
                "backend": {
                    "profiles": {
                        "audio_transcript_profile": {
                            "type": "audio",
                            "schema_name": "audio_content",
                        }
                    },
                    "default_profiles": {
                        "audio": {
                            "profile": "audio_transcript_profile",
                            "strategy": "transcript_search",
                        }
                    },
                }
            },
        )
    )
    backend = agent._get_backend()
    search_backend = VespaSearchBackend(
        config=backend.config,
        config_manager=config_manager,
        schema_loader=schema_loader,
        is_schema_deployed=lambda _tenant_id, base: base in {"audio_content"},
    )

    class _Conn:
        def __init__(self, response):
            self._response = response

        def query(self, body):
            return self._response

    class _ConnCtx:
        def __init__(self, response):
            self._response = response

        def __enter__(self):
            return _Conn(self._response)

        def __exit__(self, exc_type, exc, tb):
            return False

    monkeypatch.setattr(
        search_backend.pool,
        "get_connection",
        lambda: _ConnCtx(_DegradedHTTPResponse()),
    )
    backend._vespa_search_backend = search_backend
    with pytest.raises(SearchTimedOut) as raised:
        await agent.search_audio(
            query="keynote speech", search_mode="transcript", limit=3
        )
    assert (raised.value.schema, raised.value.ranking, raised.value.timeout_s) == (
        "audio_content_t1_t1",
        "transcript_search",
        2.0,
    )


def test_a_hit_without_fields_raises_degraded_naming_the_hit():
    hit = {"id": "index:content/0/f77e1bad", "relevance": 0.0, "source": "content"}
    with pytest.raises(VespaSearchDegraded) as raised:
        vespa_hit_fields(hit, ("doc_id",))
    assert str(raised.value) == (
        "Vespa returned hit index:content/0/f77e1bad without summary fields ['doc_id']"
    )


def test_a_hit_missing_one_required_field_raises_naming_only_that_field():
    hit = {"id": "id:g:kg::n1", "fields": {"doc_id": "n1"}}
    with pytest.raises(VespaSearchDegraded) as raised:
        vespa_hit_fields(hit, ("doc_id", "tenant_id"))
    assert str(raised.value) == (
        "Vespa returned hit id:g:kg::n1 without summary fields ['tenant_id']"
    )


def test_a_filled_hit_returns_its_fields():
    hit = {"id": "id:g:kg::n1", "fields": {"doc_id": "n1", "name": "Sorbonne"}}
    assert vespa_hit_fields(hit, ("doc_id",)) == {"doc_id": "n1", "name": "Sorbonne"}
