"""
Unit tests for search router endpoints.

Tests HTTP routing, request validation, and response structure
without requiring backend infrastructure or ML models.
"""

import json
from contextlib import contextmanager
from unittest.mock import MagicMock, patch

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from cogniverse_foundation.config.manager import ConfigManager
from cogniverse_foundation.config.unified_config import BackendProfileConfig
from cogniverse_runtime.routers import search
from cogniverse_runtime.routers.search import SearchRequest
from cogniverse_sdk.document import (
    ContentType,
    Document,
    SearchResult,
    SearchResultBatch,
)
from cogniverse_sdk.interfaces.schema_loader import SchemaLoader
from tests.utils.memory_store import (
    InMemoryConfigStore,
    register_deployed_schema,
)


def _make_config_manager() -> ConfigManager:
    """Create ConfigManager with in-memory store for testing."""
    store = InMemoryConfigStore()
    store.initialize()
    return ConfigManager(store=store)


def _make_mock_schema_loader() -> SchemaLoader:
    """Create a mock SchemaLoader."""
    loader = MagicMock(spec=SchemaLoader)
    loader.load_schema.return_value = {"fields": []}
    loader.list_available_schemas.return_value = []
    loader.schema_exists.return_value = True
    return loader


def _make_noop_telemetry_manager():
    """Create a no-op telemetry manager that returns dummy context managers."""
    manager = MagicMock()

    @contextmanager
    def _noop_span(*args, **kwargs):
        span = MagicMock()
        yield span

    manager.span = _noop_span
    manager.session_span = _noop_span
    return manager


# A catalog with profiles but no selected default, as a CPU composition
# renders it.
_CATALOG_WITHOUT_A_DEFAULT = {
    "backend": {
        "default_profiles": {},
        "profiles": {
            "video_embeddinggemma2_sv_chunk_30s": {
                "type": "video",
                "strategies": {"segmentation": {}},
            },
            "document_text_semantic": {
                "type": "document",
                "strategies": {"embedding": {}},
            },
        },
    },
}
_NO_DEFAULT_DETAIL = (
    "No profile specified on the request and tenant 'acme:acme' has no "
    "configured default video profile."
)


@contextmanager
def _search_app_context(config_manager: ConfigManager | None = None):
    test_app = FastAPI()
    test_app.include_router(search.router, prefix="/search")

    if config_manager is None:
        config_manager = _make_config_manager()
    schema_loader = _make_mock_schema_loader()

    test_app.dependency_overrides[search.get_config_manager_dependency] = lambda: (
        config_manager
    )
    test_app.dependency_overrides[search.get_schema_loader_dependency] = lambda: (
        schema_loader
    )

    async def _noop_tenant_check(tenant_id: str) -> None:
        return None

    with (
        patch(
            "cogniverse_runtime.routers.search.get_telemetry_manager",
            return_value=_make_noop_telemetry_manager(),
        ),
        patch(
            "cogniverse_runtime.routers.search.assert_tenant_exists",
            new=_noop_tenant_check,
        ),
    ):
        yield test_app


def _make_search_result(
    doc_id: str = "doc-1",
    score: float = 0.95,
    *,
    matched_segments=None,
    segments_in_window=None,
) -> SearchResult:
    """Create a SearchResult for test assertions."""
    doc = Document(
        id=doc_id,
        content_type=ContentType.VIDEO,
        metadata={"source_id": "video-1", "start_time": 0.0, "end_time": 5.0},
    )
    return SearchResult(
        document=doc,
        score=score,
        matched_segments=matched_segments,
        segments_in_window=segments_in_window,
    )


@pytest.fixture
def search_client():
    """
    TestClient with search router mounted and dependencies overridden.

    Patches SearchService to avoid backend/model initialization and
    patches get_telemetry_manager to avoid Phoenix/OTLP dependencies.
    """
    with _search_app_context() as test_app:
        with TestClient(test_app) as client:
            yield client


# ── GET /search/strategies ──────────────────────────────────────────────


@pytest.mark.unit
@pytest.mark.ci_fast
class TestListStrategies:
    def test_missing_tenant_rejected(self, search_client):
        """Strategies are per-tenant/profile; no tenant_id is a 422, not a
        static list."""
        resp = search_client.get("/search/strategies")
        assert resp.status_code == 422

    @patch("cogniverse_runtime.routers.search.SearchService")
    def test_returns_service_strategies_for_resolved_profile(
        self, mock_service_cls, search_client
    ):
        """The endpoint returns exactly what the service reports the profile
        accepts — not a hardcoded list disconnected from POST /search."""
        mock_instance = MagicMock()
        mock_instance.get_available_strategies.return_value = [
            "bm25_only",
            "default",
            "float_float",
        ]
        mock_service_cls.return_value = mock_instance

        with patch(
            "cogniverse_runtime.routers.search.get_config",
            return_value={"active_video_profile": "video_embeddinggemma2_sv_chunk_30s"},
        ):
            resp = search_client.get("/search/strategies?tenant_id=acme:acme")

        assert resp.status_code == 200
        data = resp.json()
        assert data["tenant_id"] == "acme:acme"
        assert data["profile"] == "video_embeddinggemma2_sv_chunk_30s"
        assert data["strategies"] == ["bm25_only", "default", "float_float"]
        assert data["count"] == 3
        mock_instance.get_available_strategies.assert_called_once_with(
            "video_embeddinggemma2_sv_chunk_30s", "acme:acme"
        )

    @patch("cogniverse_runtime.routers.search.SearchService")
    def test_unknown_profile_returns_404(self, mock_service_cls, search_client):
        """A ValueError from the service (unknown profile/no strategies) is a
        404, not a 500."""
        mock_instance = MagicMock()
        mock_instance.get_available_strategies.side_effect = ValueError(
            "Profile 'nope' not found in backend.profiles."
        )
        mock_service_cls.return_value = mock_instance

        with patch(
            "cogniverse_runtime.routers.search.get_config",
            return_value={"active_video_profile": "nope"},
        ):
            resp = search_client.get("/search/strategies?tenant_id=acme:acme")

        assert resp.status_code == 404

    def test_no_profile_configured_returns_400(self, search_client):
        """No profile on the request and none configured is a 400."""
        with patch(
            "cogniverse_runtime.routers.search.get_config",
            return_value={"active_video_profile": None, "backend": {}},
        ):
            resp = search_client.get("/search/strategies?tenant_id=acme:acme")
        assert resp.status_code == 400

    @patch("cogniverse_runtime.routers.search.SearchService")
    def test_a_catalog_without_a_selected_default_is_refused_not_guessed(
        self, mock_service_cls, search_client
    ):
        """A CPU composition selects no video profile while its catalog still
        lists visual profiles nothing serves; picking the first one activated
        exactly such a profile."""
        mock_instance = MagicMock()
        mock_service_cls.return_value = mock_instance

        with patch(
            "cogniverse_runtime.routers.search.get_config",
            return_value=_CATALOG_WITHOUT_A_DEFAULT,
        ):
            resp = search_client.get("/search/strategies?tenant_id=acme:acme")

        assert resp.status_code == 400
        assert resp.json() == {"detail": _NO_DEFAULT_DETAIL}
        mock_instance.get_available_strategies.assert_not_called()

    @patch("cogniverse_runtime.routers.search.SearchService")
    def test_search_resolves_the_same_default_profile_upload_ingests_into(
        self, mock_service_cls, search_client
    ):
        """Upload reads ``backend.default_profiles.video.profile`` first.

        Search reading only ``active_video_profile`` meant a tenant that set
        the first while the second still named another profile ingested into
        one corpus and queried another — and an empty result from an
        un-ingested profile is indistinguishable from a corpus with no match.
        """
        from cogniverse_foundation.config.utils import resolve_default_profile

        tenant_config = {
            "backend": {
                "default_profiles": {"video": {"profile": "video_ingested"}},
                "profiles": {
                    "video_ingested": {"type": "video", "strategies": {"a": {}}},
                    "video_stale": {"type": "video", "strategies": {"a": {}}},
                },
            },
            "active_video_profile": "video_stale",
        }
        mock_instance = MagicMock()
        mock_instance.get_available_strategies.return_value = ["default"]
        mock_service_cls.return_value = mock_instance

        with patch(
            "cogniverse_runtime.routers.search.get_config",
            return_value=tenant_config,
        ):
            resp = search_client.get("/search/strategies?tenant_id=acme:acme")

        assert resp.status_code == 200
        assert resp.json()["profile"] == "video_ingested"
        # The name upload's own resolution produces for the same tenant view.
        assert resolve_default_profile(tenant_config) == "video_ingested"


# ── GET /search/profiles ────────────────────────────────────────────────


@pytest.mark.unit
@pytest.mark.ci_fast
class TestListProfiles:
    def test_list_profiles_missing_tenant_rejected(self, search_client):
        """GET /search/profiles without tenant_id returns 422 — no silent default."""
        resp = search_client.get("/search/profiles")
        assert resp.status_code == 422

    def test_list_profiles_custom_tenant(self, search_client):
        """A tenant with no configured profiles advertises none."""
        resp = search_client.get("/search/profiles?tenant_id=acme")
        assert resp.status_code == 200
        assert resp.json() == {"tenant_id": "acme", "count": 0, "profiles": []}

    def test_list_profiles_entries_follow_profile_type_order(self):
        """Entries carry name/model/type, ordered video before document."""
        tenant_id = "acme:ordered"
        config_manager = _make_config_manager()
        system_config = config_manager.get_system_config()
        system_config.inference_service_urls = {"live_embedding": "http://live:8000"}
        config_manager.set_system_config(system_config)

        for profile_name, profile_type, model in (
            ("doc_profile", "document", "doc/model"),
            ("video_profile", "video", "video/model"),
        ):
            config_manager.add_backend_profile(
                BackendProfileConfig(
                    profile_name=profile_name,
                    type=profile_type,
                    embedding_model=model,
                    extra_config={
                        "inference_services": {"embedding": "live_embedding"}
                    },
                ),
                tenant_id=tenant_id,
            )
            register_deployed_schema(config_manager, tenant_id, profile_name)

        with _search_app_context(config_manager=config_manager) as test_app:
            with TestClient(test_app) as client:
                resp = client.get("/search/profiles", params={"tenant_id": tenant_id})

        assert resp.status_code == 200
        assert resp.json() == {
            "tenant_id": tenant_id,
            "count": 2,
            "profiles": [
                {"name": "video_profile", "model": "video/model", "type": "video"},
                {"name": "doc_profile", "model": "doc/model", "type": "document"},
            ],
        }


@pytest.mark.unit
@pytest.mark.ci_fast
class TestListProfilesAdvertisesOnlyServable:
    def test_profile_with_unconfigured_embedding_service_is_not_advertised(self):
        """Advertised profiles equal the servable set, not every configured one."""
        tenant_id = "acme:profiles"
        config_manager = _make_config_manager()
        system_config = config_manager.get_system_config()
        system_config.inference_service_urls = {"live_embedding": "http://live:8000"}
        config_manager.set_system_config(system_config)

        for profile_name, model, service in (
            ("servable_video", "live/model", "live_embedding"),
            ("unservable_video", "missing/model", "absent_embedding"),
        ):
            config_manager.add_backend_profile(
                BackendProfileConfig(
                    profile_name=profile_name,
                    type="video",
                    embedding_model=model,
                    extra_config={"inference_services": {"embedding": service}},
                ),
                tenant_id=tenant_id,
            )
            # Both schemas are deployed, so the embedding service is the only
            # thing separating the advertised profile from the unadvertised one.
            register_deployed_schema(config_manager, tenant_id, profile_name)

        with _search_app_context(config_manager=config_manager) as test_app:
            with TestClient(test_app) as client:
                resp = client.get("/search/profiles", params={"tenant_id": tenant_id})

                assert resp.status_code == 200
                assert resp.json() == {
                    "tenant_id": tenant_id,
                    "count": 1,
                    "profiles": [
                        {
                            "name": "servable_video",
                            "model": "live/model",
                            "type": "video",
                        }
                    ],
                }

                # Configuring the absent service makes the profile servable:
                # the filter tracks configuration, not the profile's name.
                system_config = config_manager.get_system_config()
                system_config.inference_service_urls = {
                    "live_embedding": "http://live:8000",
                    "absent_embedding": "http://late:8000",
                }
                config_manager.set_system_config(system_config)

                resp = client.get("/search/profiles", params={"tenant_id": tenant_id})

        assert resp.status_code == 200
        assert resp.json() == {
            "tenant_id": tenant_id,
            "count": 2,
            "profiles": [
                {"name": "servable_video", "model": "live/model", "type": "video"},
                {
                    "name": "unservable_video",
                    "model": "missing/model",
                    "type": "video",
                },
            ],
        }


@pytest.mark.unit
@pytest.mark.ci_fast
class TestListProfilesRequiresADeployedSchema:
    def test_profile_without_a_deployed_tenant_schema_is_not_advertised(self):
        """A configured embedding service is not enough to serve a profile.

        Advertising a profile whose tenant schema was never deployed made every
        search against it answer from an application that does not carry its
        documents — an empty result that reads as a clean "no matches".
        """
        tenant_id = "acme:deployment"
        config_manager = _make_config_manager()
        system_config = config_manager.get_system_config()
        system_config.inference_service_urls = {"live_embedding": "http://live:8000"}
        config_manager.set_system_config(system_config)

        for profile_name, schema_name, model in (
            ("deployed_video", "video_embeddinggemma2_sv_chunk_30s", "deployed/model"),
            (
                "undeployed_video",
                "video_embeddinggemma2_sv_chunk_6s",
                "undeployed/model",
            ),
        ):
            config_manager.add_backend_profile(
                BackendProfileConfig(
                    profile_name=profile_name,
                    type="video",
                    schema_name=schema_name,
                    embedding_model=model,
                    extra_config={
                        "inference_services": {"embedding": "live_embedding"}
                    },
                ),
                tenant_id=tenant_id,
            )
        register_deployed_schema(
            config_manager, tenant_id, "video_embeddinggemma2_sv_chunk_30s"
        )

        with _search_app_context(config_manager=config_manager) as test_app:
            with TestClient(test_app) as client:
                resp = client.get("/search/profiles", params={"tenant_id": tenant_id})

                assert resp.status_code == 200
                assert resp.json() == {
                    "tenant_id": tenant_id,
                    "count": 1,
                    "profiles": [
                        {
                            "name": "deployed_video",
                            "model": "deployed/model",
                            "type": "video",
                        }
                    ],
                }

                # Deploying the second schema is the only change; it is then
                # advertised, so the filter tracks deployment, not the name.
                register_deployed_schema(
                    config_manager, tenant_id, "video_embeddinggemma2_sv_chunk_6s"
                )

                resp = client.get("/search/profiles", params={"tenant_id": tenant_id})

        assert resp.status_code == 200
        assert resp.json() == {
            "tenant_id": tenant_id,
            "count": 2,
            "profiles": [
                {
                    "name": "deployed_video",
                    "model": "deployed/model",
                    "type": "video",
                },
                {
                    "name": "undeployed_video",
                    "model": "undeployed/model",
                    "type": "video",
                },
            ],
        }

    def test_another_tenants_deployment_does_not_advertise_this_tenants_profile(self):
        """Deployment is per tenant: a peer's row must not advertise ours."""
        config_manager = _make_config_manager()
        system_config = config_manager.get_system_config()
        system_config.inference_service_urls = {"live_embedding": "http://live:8000"}
        config_manager.set_system_config(system_config)

        for tenant_id in ("acme:one", "rival:two"):
            config_manager.add_backend_profile(
                BackendProfileConfig(
                    profile_name="shared_video",
                    type="video",
                    schema_name="video_embeddinggemma2_sv_chunk_30s",
                    embedding_model="shared/model",
                    extra_config={
                        "inference_services": {"embedding": "live_embedding"}
                    },
                ),
                tenant_id=tenant_id,
            )
        register_deployed_schema(
            config_manager, "rival:two", "video_embeddinggemma2_sv_chunk_30s"
        )

        with _search_app_context(config_manager=config_manager) as test_app:
            with TestClient(test_app) as client:
                mine = client.get("/search/profiles", params={"tenant_id": "acme:one"})
                theirs = client.get(
                    "/search/profiles", params={"tenant_id": "rival:two"}
                )

        assert mine.json() == {"tenant_id": "acme:one", "count": 0, "profiles": []}
        assert theirs.json() == {
            "tenant_id": "rival:two",
            "count": 1,
            "profiles": [
                {"name": "shared_video", "model": "shared/model", "type": "video"}
            ],
        }


# ── POST /search ─────────────────────────────────────────────────────────


@pytest.mark.unit
@pytest.mark.ci_fast
class TestSearchEndpoint:
    def test_search_missing_query(self, search_client):
        """POST /search without query field returns 422."""
        resp = search_client.post("/search", json={"top_k": 5})
        assert resp.status_code == 422

    def test_search_no_profile_returns_400_not_500(self, search_client):
        """No profile on the request and none configured is a client error (400);
        the broad exception handler must not re-wrap that HTTPException as 500."""
        from unittest.mock import MagicMock, patch

        no_profile = MagicMock()
        no_profile.get.side_effect = lambda k, d=None: {
            "active_video_profile": None,
            "backend": {},
        }.get(k, d)
        with patch(
            "cogniverse_runtime.routers.search.get_config", return_value=no_profile
        ):
            resp = search_client.post(
                "/search", json={"query": "cats", "tenant_id": "acme"}
            )
        assert resp.status_code == 400
        assert "profile" in resp.json()["detail"].lower()

    @patch("cogniverse_runtime.routers.search.SearchService")
    def test_search_without_a_selected_default_is_refused_not_guessed(
        self, mock_service_cls, search_client
    ):
        mock_instance = MagicMock()
        mock_service_cls.return_value = mock_instance

        with patch(
            "cogniverse_runtime.routers.search.get_config",
            return_value=_CATALOG_WITHOUT_A_DEFAULT,
        ):
            resp = search_client.post(
                "/search", json={"query": "cats", "tenant_id": "acme:acme"}
            )

        assert resp.status_code == 400
        assert resp.json() == {"detail": _NO_DEFAULT_DETAIL}
        mock_instance.search.assert_not_called()

    def test_search_rejects_out_of_bounds_top_k(self, search_client):
        """top_k must be bounded: a negative value reached Vespa as hits<0
        (backend 400 surfaced as a customer 500) and an unbounded one is a
        heap-sized allocation request. The graph search route already
        bounds its limit; this pins the same contract here."""
        for bad in (0, -5, 1_000_000_000):
            resp = search_client.post(
                "/search", json={"query": "cats", "top_k": bad, "tenant_id": "acme"}
            )
            assert resp.status_code == 422, (bad, resp.text)

    def test_search_rejects_blank_query(self, search_client):
        for bad in ("", "   "):
            resp = search_client.post(
                "/search", json={"query": bad, "tenant_id": "acme"}
            )
            assert resp.status_code == 422, (bad, resp.text)

    def test_search_degraded_returns_503_not_500(self, search_client):
        """A Vespa soft-timeout (VespaSearchDegraded) is a transient, retryable
        backend fault — the route must return 503, matching /agents/process,
        not the opaque 500 the broad exception handler would otherwise give."""
        from unittest.mock import MagicMock, patch

        from cogniverse_agents.search.vespa_query import VespaSearchDegraded

        with_profile = MagicMock()
        with_profile.get.side_effect = lambda k, d=None: {
            "active_video_profile": "video_embeddinggemma2_sv_chunk_30s",
            "backend": {},
        }.get(k, d)

        service = MagicMock()
        service.search.side_effect = VespaSearchDegraded(
            "Vespa query returned errors: [soft timeout]"
        )

        with (
            patch(
                "cogniverse_runtime.routers.search.get_config",
                return_value=with_profile,
            ),
            patch(
                "cogniverse_runtime.routers.search.SearchService",
                return_value=service,
            ),
        ):
            resp = search_client.post(
                "/search", json={"query": "cats", "tenant_id": "acme"}
            )
        assert resp.status_code == 503, resp.text
        assert resp.json() == {
            "detail": {
                "error": "search_degraded",
                "message": (
                    "The search backend answered with degraded coverage; retry "
                    "the search."
                ),
                "failure": "VespaSearchDegraded",
                "profile": "video_embeddinggemma2_sv_chunk_30s",
                "strategy": None,
            }
        }
        assert "soft timeout" not in resp.text

    def test_org_id_combined_into_canonical_tenant(self, search_client):
        """A separately-supplied org_id must combine with a simple tenant_id
        into org:tenant, not be silently dropped (which searched the wrong
        namespace). The service must be called with 'acme:research'."""
        from unittest.mock import MagicMock, patch

        with_profile = MagicMock()
        with_profile.get.side_effect = lambda k, d=None: {
            "active_video_profile": "video_embeddinggemma2_sv_chunk_30s",
            "backend": {},
        }.get(k, d)

        service = MagicMock()
        service.search.return_value = SearchResultBatch()

        with (
            patch(
                "cogniverse_runtime.routers.search.get_config",
                return_value=with_profile,
            ),
            patch(
                "cogniverse_runtime.routers.search.SearchService",
                return_value=service,
            ),
        ):
            resp = search_client.post(
                "/search",
                json={"query": "cats", "tenant_id": "research", "org_id": "acme"},
            )
        assert resp.status_code == 200, resp.text
        assert service.search.call_args.kwargs["tenant_id"] == "acme:research"

    def test_search_request_defaults(self):
        """SearchRequest model has correct defaults."""
        req = SearchRequest(query="test query")
        assert (req.strategy, req.result_granularity) == (None, None)
        assert req.result_granularity is None
        assert req.top_k == 10
        assert req.stream is False
        assert req.filters == {}
        assert req.tenant_id is None
        assert req.session_id is None

    @pytest.mark.asyncio
    async def test_search_accepts_explicit_result_granularity(self):
        with _search_app_context() as test_app:
            mock_backend = MagicMock()
            mock_backend.search.return_value = SearchResultBatch()

            with (
                patch(
                    "cogniverse_runtime.routers.search.get_config",
                    return_value={
                        "active_video_profile": "video_embeddinggemma2_sv_chunk_30s",
                        "backend": {
                            "profiles": {
                                "video_embeddinggemma2_sv_chunk_30s": {
                                    "type": "video",
                                    "schema_name": "video_embeddinggemma2_sv_chunk_30s",
                                    "embedding_model": "google/embeddinggemma-2",
                                    "result_granularity": "source",
                                }
                            }
                        },
                    },
                ),
                patch(
                    "cogniverse_runtime.routers.search.SearchService._get_backend",
                    return_value=mock_backend,
                ),
            ):
                async with httpx.AsyncClient(
                    transport=httpx.ASGITransport(app=test_app),
                    base_url="http://test",
                ) as client:
                    resp = await client.post(
                        "/search/",
                        json={
                            "query": "find sunset scenes",
                            "profile": "video_embeddinggemma2_sv_chunk_30s",
                            "tenant_id": "test:unit",
                            "result_granularity": "segment",
                        },
                    )

        assert resp.status_code == 200
        assert mock_backend.search.call_args.args[0]["result_granularity"] == "segment"

    @pytest.mark.asyncio
    async def test_search_defaults_video_profiles_to_source(self):
        with _search_app_context() as test_app:
            mock_backend = MagicMock()
            mock_backend.search.return_value = SearchResultBatch()

            with (
                patch(
                    "cogniverse_runtime.routers.search.get_config",
                    return_value={
                        "active_video_profile": "video_embeddinggemma2_sv_chunk_30s",
                        "backend": {
                            "profiles": {
                                "video_embeddinggemma2_sv_chunk_30s": {
                                    "type": "video",
                                    "schema_name": "video_embeddinggemma2_sv_chunk_30s",
                                    "embedding_model": "google/embeddinggemma-2",
                                    "result_granularity": "source",
                                }
                            }
                        },
                    },
                ),
                patch(
                    "cogniverse_runtime.routers.search.SearchService._get_backend",
                    return_value=mock_backend,
                ),
            ):
                async with httpx.AsyncClient(
                    transport=httpx.ASGITransport(app=test_app),
                    base_url="http://test",
                ) as client:
                    resp = await client.post(
                        "/search/",
                        json={
                            "query": "find sunset scenes",
                            "tenant_id": "test:unit",
                        },
                    )

        assert resp.status_code == 200
        assert mock_backend.search.call_args.args[0]["result_granularity"] == "source"

    @pytest.mark.asyncio
    async def test_search_rejects_unknown_result_granularity(self):
        with _search_app_context() as test_app:
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=test_app),
                base_url="http://test",
            ) as client:
                resp = await client.post(
                    "/search/",
                    json={
                        "query": "find sunset scenes",
                        "tenant_id": "test:unit",
                        "result_granularity": "frame",
                    },
                )

        assert resp.status_code == 422
        assert "source" in resp.text
        assert "segment" in resp.text

    @patch("cogniverse_runtime.routers.search.SearchService")
    def test_search_success(self, mock_service_cls, search_client):
        """POST /search with valid query returns SearchResponse."""
        mock_instance = MagicMock()
        mock_instance.search.return_value = SearchResultBatch([_make_search_result()])
        mock_service_cls.return_value = mock_instance

        resp = search_client.post(
            "/search",
            json={"query": "find sunset scenes", "top_k": 5, "tenant_id": "test:unit"},
        )

        assert resp.status_code == 200
        data = resp.json()
        assert data["query"] == "find sunset scenes"
        assert data["results_count"] == 1
        assert len(data["results"]) == 1

    @patch("cogniverse_runtime.routers.search.SearchService")
    def test_search_source_results_include_segment_window(
        self, mock_service_cls, search_client
    ):
        mock_instance = MagicMock()
        mock_instance.search.return_value = SearchResultBatch(
            [
                _make_search_result(
                    matched_segments=[
                        {
                            "document_id": "doc-1",
                            "score": 0.95,
                            "start_time": 0.0,
                            "end_time": 5.0,
                        },
                        {
                            "document_id": "doc-2",
                            "score": 0.90,
                            "start_time": 5.0,
                            "end_time": 10.0,
                        },
                    ],
                    segments_in_window=2,
                )
            ]
        )
        mock_service_cls.return_value = mock_instance

        resp = search_client.post(
            "/search",
            json={
                "query": "find sunset scenes",
                "top_k": 5,
                "tenant_id": "test:unit",
                "result_granularity": "source",
            },
        )

        assert resp.status_code == 200
        row = resp.json()["results"][0]
        assert row["matched_segments"] == [
            {
                "document_id": "doc-1",
                "score": 0.95,
                "start_time": 0.0,
                "end_time": 5.0,
            },
            {
                "document_id": "doc-2",
                "score": 0.90,
                "start_time": 5.0,
                "end_time": 10.0,
            },
        ]
        assert row["segments_in_window"] == 2

    @patch("cogniverse_runtime.routers.search.SearchService")
    def test_search_segment_results_omit_segment_window(
        self, mock_service_cls, search_client
    ):
        mock_instance = MagicMock()
        mock_instance.search.return_value = SearchResultBatch([_make_search_result()])
        mock_service_cls.return_value = mock_instance

        resp = search_client.post(
            "/search",
            json={
                "query": "find sunset scenes",
                "top_k": 5,
                "tenant_id": "test:unit",
                "result_granularity": "segment",
            },
        )

        assert resp.status_code == 200
        row = resp.json()["results"][0]
        assert "matched_segments" not in row
        assert "segments_in_window" not in row

    @patch("cogniverse_runtime.routers.search.SearchService")
    def test_search_empty_results(self, mock_service_cls, search_client):
        """POST /search returns results_count=0 when no matches."""
        mock_instance = MagicMock()
        mock_instance.search.return_value = SearchResultBatch()
        mock_service_cls.return_value = mock_instance

        resp = search_client.post(
            "/search", json={"query": "nonexistent content", "tenant_id": "test:unit"}
        )

        assert resp.status_code == 200
        assert resp.json()["results_count"] == 0
        assert resp.json()["results"] == []

    @patch("cogniverse_runtime.routers.search.SearchService")
    def test_search_service_error(self, mock_service_cls, search_client):
        """POST /search returns 500 when SearchService raises."""
        mock_service_cls.side_effect = RuntimeError("Backend unavailable")

        resp = search_client.post(
            "/search", json={"query": "test", "tenant_id": "test:unit"}
        )
        assert resp.status_code == 500
        assert resp.json() == {
            "detail": {
                "error": "search_failed",
                "message": "Search failed; the runtime log names the cause.",
                "failure": "RuntimeError",
                "profile": None,
                "strategy": None,
            }
        }
        assert "Backend unavailable" not in resp.text

    @pytest.mark.parametrize(
        ("request_fields", "subject"),
        [
            ({"strategy": None}, "Search"),
            (
                {"profile": "video_embeddinggemma2_sv_chunk_30s", "strategy": None},
                "Search with profile 'video_embeddinggemma2_sv_chunk_30s'",
            ),
            ({"strategy": "bm25_only"}, "Search with strategy 'bm25_only'"),
        ],
    )
    @patch("cogniverse_runtime.routers.search.SearchService")
    def test_rejected_search_names_only_what_the_request_set(
        self, mock_service_cls, search_client, request_fields, subject
    ):
        """A rejected search names the profile and strategy it was given and
        never renders an absent one as 'None'."""
        mock_service_cls.side_effect = ValueError("unknown profile at /etc/x")

        resp = search_client.post(
            "/search",
            json={"query": "test", "tenant_id": "test:unit", **request_fields},
        )

        assert resp.status_code == 400
        assert resp.json() == {
            "detail": {
                "error": "invalid_search_request",
                "message": (
                    f"{subject} was rejected; GET /search/profiles and GET "
                    "/search/strategies list what this tenant accepts."
                ),
                "failure": "ValueError",
                "profile": request_fields.get("profile"),
                "strategy": request_fields["strategy"],
            }
        }
        assert "/etc/x" not in resp.text

    @patch("cogniverse_runtime.routers.search.SearchService")
    def test_search_with_session_id(self, mock_service_cls, search_client):
        """POST /search with session_id uses session_span for telemetry."""
        mock_instance = MagicMock()
        mock_instance.search.return_value = SearchResultBatch()
        mock_service_cls.return_value = mock_instance

        resp = search_client.post(
            "/search",
            json={
                "query": "test",
                "session_id": "sess-abc123",
                "tenant_id": "test:unit",
            },
        )

        assert resp.status_code == 200
        assert resp.json()["session_id"] == "sess-abc123"


# ── POST /search (stream=True) ──────────────────────────────────────────


@pytest.mark.unit
@pytest.mark.ci_fast
class TestSearchStreaming:
    @patch("cogniverse_runtime.routers.search.SearchService")
    def test_search_stream_success(self, mock_service_cls, search_client):
        """POST /search with stream=True returns SSE with status + final events."""
        mock_instance = MagicMock()
        mock_instance.search.return_value = SearchResultBatch([_make_search_result()])
        mock_service_cls.return_value = mock_instance

        resp = search_client.post(
            "/search",
            json={"query": "sunset", "stream": True, "tenant_id": "test:unit"},
        )

        assert resp.status_code == 200
        assert resp.headers["content-type"].startswith("text/event-stream")

        # Parse SSE events
        events = []
        for line in resp.text.strip().split("\n"):
            if line.startswith("data: "):
                events.append(json.loads(line[6:]))

        assert len(events) == 2
        assert events[0]["type"] == "status"
        assert events[0]["query"] == "sunset"
        assert events[1]["type"] == "final"
        assert events[1]["data"]["results_count"] == 1

    @patch("cogniverse_runtime.routers.search.SearchService")
    def test_search_stream_error(self, mock_service_cls, search_client):
        """POST /search with stream=True emits SSE error event on failure."""
        mock_instance = MagicMock()
        mock_instance.search.side_effect = RuntimeError("encoder crashed")
        mock_service_cls.return_value = mock_instance

        resp = search_client.post(
            "/search",
            json={"query": "test", "stream": True, "tenant_id": "test:unit"},
        )

        assert resp.status_code == 200  # SSE always returns 200

        events = []
        for line in resp.text.strip().split("\n"):
            if line.startswith("data: "):
                events.append(json.loads(line[6:]))

        # status event + error event, built from typed fields only
        assert events[0]["type"] == "status"
        message = (
            "Search with profile 'video_embeddinggemma2_sv_chunk_30s' failed; "
            "the runtime log names the cause."
        )
        assert events[1:] == [
            {
                "type": "error",
                "error": message,
                "error_type": "RuntimeError",
                "detail": {
                    "error": "search_failed",
                    "message": message,
                    "failure": "RuntimeError",
                    "profile": "video_embeddinggemma2_sv_chunk_30s",
                    "strategy": None,
                },
            }
        ]
        assert "encoder crashed" not in resp.text


# ── POST /search/rerank ──────────────────────────────────────────────────


@pytest.mark.unit
@pytest.mark.ci_fast
class TestRerankEndpoint:
    def test_rerank_missing_query(self, search_client):
        """POST /search/rerank without query returns 400."""
        resp = search_client.post(
            "/search/rerank",
            json={
                "tenant_id": "test_tenant",
                "results": [{"id": "1", "score": 0.5}],
            },
        )
        assert resp.status_code == 400

    def test_rerank_missing_results(self, search_client):
        """POST /search/rerank without results returns 400."""
        resp = search_client.post(
            "/search/rerank",
            json={"tenant_id": "test_tenant", "query": "test"},
        )
        assert resp.status_code == 400

    def test_rerank_unknown_strategy(self, search_client):
        """POST /search/rerank with unknown strategy returns 400."""
        resp = search_client.post(
            "/search/rerank",
            json={
                "tenant_id": "test_tenant",
                "query": "test",
                "results": [{"id": "1", "score": 0.5}],
                "strategy": "nonexistent_strategy",
            },
        )
        # Unknown strategy → 400 from the endpoint (before import failure)
        assert resp.status_code == 400
        assert "Unknown strategy" in resp.json()["detail"]

    def test_rerank_backend_failure_is_a_typed_500(self, search_client):
        """A rerank that fails server-side answers with typed fields, never
        the exception text (which can name the reranker's endpoint)."""
        with patch(
            "cogniverse_agents.search.rerank_service.rerank_result_dicts",
            side_effect=RuntimeError("reranker at http://reranker:9000 refused"),
        ):
            resp = search_client.post(
                "/search/rerank",
                json={
                    "tenant_id": "test_tenant",
                    "query": "test",
                    "results": [{"id": "1", "score": 0.5}],
                    "strategy": "learned",
                },
            )
        assert resp.status_code == 500
        assert resp.json() == {
            "detail": {
                "error": "rerank_failed",
                "message": (
                    "Rerank with strategy 'learned' failed; the runtime log "
                    "names the cause."
                ),
                "failure": "RuntimeError",
            }
        }
        assert "reranker:9000" not in resp.text

    def test_rerank_missing_tenant_id(self, search_client):
        """POST /search/rerank without tenant_id returns 400 (not 500)."""
        resp = search_client.post(
            "/search/rerank",
            json={"query": "test", "results": [{"id": "1", "score": 0.5}]},
        )
        assert resp.status_code == 400
        assert "tenant_id" in resp.json()["detail"]

    def test_rerank_non_dict_result_element_returns_400(self, search_client):
        """A non-object element in the caller-supplied results list is bad
        input — it must map to 400, not crash into a 500 deep in conversion."""
        resp = search_client.post(
            "/search/rerank",
            json={
                "tenant_id": "test_tenant",
                "query": "cat",
                "results": ["just-a-string"],
            },
        )
        assert resp.status_code == 400
        assert "must be objects" in resp.json()["detail"]

    def test_rerank_non_scalar_score_returns_400(self, search_client):
        """A non-scalar score is bad input — float() coercion raises TypeError,
        which must surface as 400, not a 500."""
        resp = search_client.post(
            "/search/rerank",
            json={
                "tenant_id": "test_tenant",
                "query": "cat",
                "results": [
                    {
                        "id": "a",
                        "title": "x",
                        "content": "y",
                        "modality": "video",
                        "score": [1, 2],
                    }
                ],
                "strategy": "multi_modal",
            },
        )
        assert resp.status_code == 400, resp.text

    def test_rerank_multi_modal_happy_path(self, search_client):
        """POST /search/rerank actually reranks (multi_modal is pure-heuristic,
        no external model). Guards the regression where the endpoint called a
        non-existent/un-awaited reranker.rerank: it must await the unified
        rerank and return the reordered result set."""
        results = [
            {
                "id": "a",
                "title": "cat",
                "content": "a cat plays",
                "modality": "video",
                "score": 0.3,
            },
            {
                "id": "b",
                "title": "dog",
                "content": "a dog runs",
                "modality": "video",
                "score": 0.9,
            },
            {
                "id": "c",
                "title": "bird",
                "content": "a bird sings",
                "modality": "video",
                "score": 0.5,
            },
        ]
        resp = search_client.post(
            "/search/rerank",
            json={
                "tenant_id": "test_tenant",
                "query": "cat",
                "results": results,
                "strategy": "multi_modal",
            },
        )
        assert resp.status_code == 200, resp.text
        body = resp.json()
        assert body["strategy"] == "multi_modal"
        assert body["original_count"] == 3
        assert body["reranked_count"] == 3
        returned = body["results"]
        # Reranking reorders but preserves the id set and scores every result.
        assert sorted(r["id"] for r in returned) == ["a", "b", "c"]
        assert all(isinstance(r["score"], (int, float)) for r in returned)


# ── event-loop responsiveness ───────────────────────────────────────────


@pytest.mark.unit
@pytest.mark.ci_fast
class TestSearchEventLoopOffload:
    async def test_search_keeps_event_loop_responsive(self):
        """POST /search must not stall the event loop while the synchronous
        SearchService.search (encoder inference + Vespa HTTP) runs.

        The stub search blocks its thread for 0.4s. A heartbeat coroutine on
        the same event loop must keep ticking during the request — it can only
        do so when the route offloads the search to a worker thread.
        """
        import asyncio
        import time

        from httpx import ASGITransport, AsyncClient

        test_app = FastAPI()
        test_app.include_router(search.router, prefix="/search")

        config_manager = _make_config_manager()
        schema_loader = _make_mock_schema_loader()
        test_app.dependency_overrides[search.get_config_manager_dependency] = lambda: (
            config_manager
        )
        test_app.dependency_overrides[search.get_schema_loader_dependency] = lambda: (
            schema_loader
        )

        async def _noop_tenant_check(tenant_id: str) -> None:
            return None

        def _slow_search(**kwargs):
            time.sleep(0.4)
            return SearchResultBatch()

        mock_service = MagicMock()
        mock_service.search = _slow_search

        ticks = 0

        async def _heartbeat():
            nonlocal ticks
            while True:
                await asyncio.sleep(0.02)
                ticks += 1

        with (
            patch(
                "cogniverse_runtime.routers.search.get_telemetry_manager",
                return_value=_make_noop_telemetry_manager(),
            ),
            patch(
                "cogniverse_runtime.routers.search.assert_tenant_exists",
                new=_noop_tenant_check,
            ),
            patch(
                "cogniverse_runtime.routers.search.SearchService",
                return_value=mock_service,
            ),
        ):
            transport = ASGITransport(app=test_app)
            async with AsyncClient(
                transport=transport, base_url="http://test"
            ) as client:
                hb = asyncio.create_task(_heartbeat())
                try:
                    resp = await client.post(
                        "/search/",
                        json={"query": "sunset", "tenant_id": "test:unit"},
                    )
                finally:
                    hb.cancel()

        assert resp.status_code == 200, resp.text
        assert resp.json()["results_count"] == 0
        # 0.4s blocked loop would allow ~0-2 ticks; offloaded search allows ~20.
        assert ticks >= 5, (
            f"event loop stalled during search: only {ticks} heartbeat ticks — "
            "SearchService.search is running on the event loop instead of a "
            "worker thread"
        )
