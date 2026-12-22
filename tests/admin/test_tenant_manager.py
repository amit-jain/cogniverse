"""
Integration tests for Tenant Management API.

Tests organization and tenant CRUD operations against the project-wide
``shared_vespa`` container.
"""

import logging
import uuid
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import cogniverse_vespa  # noqa: F401 - trigger Vespa backend self-registration
from cogniverse_agents.routing.annotation_queue import AnnotationQueue
from cogniverse_runtime.cluster_events import ClusterEvents
from cogniverse_runtime.shared_state import connect_shared_state_redis
from cogniverse_runtime.task_events import TaskEventStore
from tests.utils.async_polling import wait_for_vespa_indexing

logger = logging.getLogger(__name__)


class _SharedVespaTenantManagerAdapter:
    """Drop-in for VespaTestManager exposing the attrs this test reads:
    ``http_port``, ``config_port``, ``container_name``, ``test_schemas_resource_dir``."""

    def __init__(self, http_port: int, config_port: int, container_name: str):
        self.http_port = http_port
        self.config_port = config_port
        self.container_name = container_name
        self.test_schemas_resource_dir = Path("configs/schemas")

    def cleanup(self) -> None:
        # No-op — shared_vespa owns the container lifecycle.
        pass


@pytest.mark.integration
@pytest.mark.requires_vespa
class TestTenantManagerAPI:
    """Integration tests for tenant management API"""

    @pytest.fixture(scope="module")
    def vespa_backend(self, shared_vespa):
        """Compatibility shim: yields a VespaTestManager-like adapter
        backed by shared_vespa. Metadata schemas are already deployed
        at session start; this test exercises tenant CRUD on top.
        """
        adapter = _SharedVespaTenantManagerAdapter(
            http_port=shared_vespa["http_port"],
            config_port=shared_vespa["config_port"],
            container_name=shared_vespa["container_name"],
        )
        logger.info(f"Using shared_vespa on port {adapter.http_port}")
        yield adapter

    @pytest.fixture(scope="module")
    def shared_test_db(self, tmp_path_factory):
        """Create shared database for all tests in this module"""
        db_dir = tmp_path_factory.mktemp("test_db")
        db_path = db_dir / "test_tenant_config.db"
        return db_path

    @pytest.fixture(scope="module")
    def config_manager(self, vespa_backend, shared_test_db):
        """Create class-scoped ConfigManager"""
        from cogniverse_core.registries.backend_registry import BackendRegistry
        from cogniverse_core.schemas.filesystem_loader import FilesystemSchemaLoader
        from cogniverse_foundation.config.manager import ConfigManager
        from cogniverse_foundation.config.unified_config import SystemConfig
        from cogniverse_vespa.config.config_store import VespaConfigStore

        wait_for_vespa_indexing(delay=1, description="Vespa startup")

        # Create ConfigManager with VespaConfigStore pointing to test Docker container
        store = VespaConfigStore(
            backend_url="http://localhost",
            backend_port=vespa_backend.http_port,
        )
        config_manager = ConfigManager(store=store)

        # FIRST: Deploy metadata schemas via backend initialization
        # This must happen BEFORE set_system_config() which writes to config_metadata schema
        schema_loader = FilesystemSchemaLoader(vespa_backend.test_schemas_resource_dir)
        logger.info(
            f"Creating backend for system tenant on port {vespa_backend.http_port}"
        )
        system_backend = BackendRegistry.get_instance().get_ingestion_backend(
            name="vespa",
            tenant_id="system",
            config={
                "backend": {
                    "url": "http://localhost",
                    "port": vespa_backend.http_port,
                    "config_port": vespa_backend.config_port,
                }
            },
            config_manager=config_manager,
            schema_loader=schema_loader,
        )
        # Deploy metadata schemas explicitly (not done in VespaBackend.__init__).
        # allow_schema_removal=True: a test harness reclaiming the shared Vespa
        # deliberately drops any leftover schema from a prior test.
        system_backend.schema_manager.upload_metadata_schemas(
            app_name="cogniverse", allow_schema_removal=True
        )
        logger.info("Backend created and metadata schemas deployed")

        # Wait for Vespa to be ready and for schemas to be fully activated
        from tests.utils.vespa_health import wait_for_vespa_ready

        wait_for_vespa_ready(port=vespa_backend.http_port, max_timeout=120)

        # Additional wait for metadata schema activation
        wait_for_vespa_indexing(delay=3, description="metadata schema activation")

        # NOW set system config (schemas are deployed, config_metadata exists)
        logger.info(
            f"Setting up config with Vespa on port {vespa_backend.http_port} (config port {vespa_backend.config_port})"
        )
        system_config = SystemConfig(
            backend_url="http://localhost",
            backend_port=vespa_backend.http_port,
        )
        config_manager.set_system_config(system_config)
        logger.info(f"System config set: backend_port={system_config.backend_port}")

        yield config_manager

    @pytest.fixture
    def test_client(self, vespa_backend, config_manager, workflow_state_redis_url):
        """Create function-scoped test client reusing backend from config_manager"""
        from cogniverse_core.registries.backend_registry import BackendRegistry
        from cogniverse_core.schemas.filesystem_loader import FilesystemSchemaLoader
        from cogniverse_runtime.admin import tenant_manager

        # DO NOT clear BackendRegistry cache - reuse backend with deployed metadata schemas
        logger.info(
            "Reusing backend from config_manager fixture (with metadata schemas)"
        )

        schema_loader = FilesystemSchemaLoader(vespa_backend.test_schemas_resource_dir)

        # Get existing backend (which already has metadata schemas deployed)
        backend = BackendRegistry.get_instance().get_ingestion_backend(
            name="vespa",
            tenant_id="system",
            config={
                "backend": {
                    "url": "http://localhost",
                    "port": vespa_backend.http_port,
                    "config_port": vespa_backend.config_port,
                }
            },
            config_manager=config_manager,
            schema_loader=schema_loader,
        )

        # Set up tenant_manager with fresh backend
        tenant_manager.set_backend(backend)
        tenant_manager.set_config_manager(config_manager)
        tenant_manager.set_schema_loader(schema_loader)

        # This process is the one worker on its own cluster-events channel,
        # started on the client's event loop so tenant deletes reach it.
        events = ClusterEvents(
            workflow_state_redis_url,
            "tenant-manager-test-worker",
            {"tenant_deleted": tenant_manager.release_deleted_tenant},
            channel=f"cogniverse:test-events:{uuid.uuid4().hex[:8]}",
        )
        with TestClient(tenant_manager.app) as client:
            client.portal.call(events.start)
            tenant_manager.set_cluster_events(events)
            # Tenant deletes cancel the tenant's tasks and remove its queued
            # annotation requests through stores whose client lives on the
            # client's event loop, under keys of their own.
            redis = client.portal.call(
                connect_shared_state_redis, workflow_state_redis_url
            )
            prefix = f"test:task-events:{uuid.uuid4().hex}"
            tenant_manager.set_task_event_store(
                TaskEventStore(
                    redis,
                    key_prefix=prefix,
                    ingestion_stream_prefix=f"{prefix}:ingest:",
                )
            )
            tenant_manager.set_annotation_queue(
                AnnotationQueue(redis, key_prefix=f"{prefix}:annotations")
            )
            tenant_manager.set_ingestion_redis(redis)
            try:
                yield client
            finally:
                tenant_manager.set_cluster_events(None)
                tenant_manager.set_task_event_store(None)
                tenant_manager.set_annotation_queue(None)
                tenant_manager.set_ingestion_redis(None)
                client.portal.call(events.close)
                client.portal.call(redis.aclose)

        # Cleanup after each test to prevent state leakage
        logger.info("Cleaning up test_client fixture")
        tenant_manager.set_backend(None)
        tenant_manager._config_manager = None
        tenant_manager._schema_loader = None

        # Small delay to let Vespa settle between tests
        wait_for_vespa_indexing(delay=1, description="post-test cleanup")

    @pytest.mark.ci_fast
    def test_health_check(self):
        """Test health check endpoint without Vespa"""
        from cogniverse_runtime.admin.tenant_manager import app

        client = TestClient(app)
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "healthy"
        assert data["service"] == "tenant_manager"

    def test_create_organization(self, test_client):
        """Test creating a new organization"""
        response = test_client.post(
            "/admin/organizations",
            json={"org_id": "testorg", "org_name": "Test Org", "created_by": "test"},
        )
        assert response.status_code == 200
        data = response.json()
        assert data["org_id"] == "testorg"
        assert data["org_name"] == "Test Org"
        assert data["status"] == "active"
        assert data["tenant_count"] == 0

    def test_create_duplicate_organization(self, test_client):
        """Test creating duplicate organization fails"""
        # Create first org
        response1 = test_client.post(
            "/admin/organizations",
            json={
                "org_id": "duporg",
                "org_name": "Duplicate Org",
                "created_by": "test",
            },
        )
        assert response1.status_code == 200, (
            f"First org creation failed: {response1.status_code} - {response1.text}"
        )

        # Wait for Vespa to index the document
        wait_for_vespa_indexing(delay=6, description="organization indexing")

        # Try to create same org again
        response = test_client.post(
            "/admin/organizations",
            json={
                "org_id": "duporg",
                "org_name": "Duplicate Org 2",
                "created_by": "test",
            },
        )
        assert response.status_code == 409
        assert "already exists" in response.json()["detail"]

    def test_list_organizations(self, test_client):
        """Test listing organizations"""
        # Create a few orgs
        test_client.post(
            "/admin/organizations",
            json={"org_id": "org1", "org_name": "Org 1", "created_by": "test"},
        )
        test_client.post(
            "/admin/organizations",
            json={"org_id": "org2", "org_name": "Org 2", "created_by": "test"},
        )

        wait_for_vespa_indexing(delay=7, description="multiple organization documents")

        response = test_client.get("/admin/organizations")
        assert response.status_code == 200
        data = response.json()
        assert data["total_count"] >= 2
        assert len(data["organizations"]) >= 2

    def test_get_organization(self, test_client):
        """Test getting single organization"""
        # Create org
        test_client.post(
            "/admin/organizations",
            json={"org_id": "getorg", "org_name": "Get Org", "created_by": "test"},
        )

        wait_for_vespa_indexing(delay=4, description="organization indexing")

        response = test_client.get("/admin/organizations/getorg")
        assert response.status_code == 200
        data = response.json()
        assert data["org_id"] == "getorg"
        assert data["org_name"] == "Get Org"

    def test_get_nonexistent_organization(self, test_client):
        """Test getting nonexistent organization"""
        response = test_client.get("/admin/organizations/nonexistent")
        assert response.status_code == 404

    def test_create_tenant_with_org_tenant_format(self, test_client):
        """Test creating tenant with org:tenant format"""
        response = test_client.post(
            "/admin/tenants",
            json={"tenant_id": "acme:production", "created_by": "test"},
        )

        # Wait for schema deployment to complete
        wait_for_vespa_indexing(delay=3, description="tenant schema deployment")

        assert response.status_code == 200
        data = response.json()
        assert data["tenant_full_id"] == "acme:production"
        assert data["org_id"] == "acme"
        assert data["tenant_name"] == "production"
        assert data["status"] == "active"
        assert len(data["schemas_deployed"]) > 0

    def test_create_tenant_auto_creates_org(self, test_client):
        """Test creating tenant auto-creates organization if doesn't exist"""
        response = test_client.post(
            "/admin/tenants",
            json={"tenant_id": "neworg:dev", "created_by": "test"},
        )
        assert response.status_code == 200

        wait_for_vespa_indexing(delay=2, description="organization and tenant indexing")

        # Verify org was created
        org_response = test_client.get("/admin/organizations/neworg")
        assert org_response.status_code == 200
        org_data = org_response.json()
        assert org_data["org_id"] == "neworg"
        assert org_data["tenant_count"] > 0

    def test_create_duplicate_tenant(self, test_client):
        """Test creating duplicate tenant fails"""
        # Create first tenant
        test_client.post(
            "/admin/tenants",
            json={"tenant_id": "duptenant:prod", "created_by": "test"},
        )

        # Wait for Vespa to index both tenant and organization documents
        wait_for_vespa_indexing(delay=5, description="tenant and organization indexing")

        # Try to create same tenant again
        response = test_client.post(
            "/admin/tenants",
            json={"tenant_id": "duptenant:prod", "created_by": "test"},
        )
        assert response.status_code == 409
        assert "already exists" in response.json()["detail"]

    def test_list_tenants_for_org(self, test_client):
        """Test listing tenants for an organization"""
        # Create org with multiple tenants
        test_client.post(
            "/admin/tenants",
            json={"tenant_id": "listorg:dev", "created_by": "test"},
        )
        test_client.post(
            "/admin/tenants",
            json={"tenant_id": "listorg:staging", "created_by": "test"},
        )
        test_client.post(
            "/admin/tenants",
            json={"tenant_id": "listorg:prod", "created_by": "test"},
        )

        wait_for_vespa_indexing(delay=3, description="multiple tenant documents")

        response = test_client.get("/admin/organizations/listorg/tenants")
        assert response.status_code == 200
        data = response.json()
        assert data["org_id"] == "listorg"
        assert data["total_count"] == 3
        assert len(data["tenants"]) == 3

        tenant_names = {t["tenant_name"] for t in data["tenants"]}
        assert tenant_names == {"dev", "staging", "prod"}

    def test_get_tenant(self, test_client):
        """Test getting single tenant"""
        # Create tenant
        test_client.post(
            "/admin/tenants",
            json={"tenant_id": "gettenant:test", "created_by": "test"},
        )

        wait_for_vespa_indexing(delay=2, description="tenant indexing")

        response = test_client.get("/admin/tenants/gettenant:test")
        assert response.status_code == 200
        data = response.json()
        assert data["tenant_full_id"] == "gettenant:test"
        assert data["org_id"] == "gettenant"
        assert data["tenant_name"] == "test"

    def test_get_nonexistent_tenant(self, test_client):
        """Test getting nonexistent tenant"""
        response = test_client.get("/admin/tenants/nonexistent:tenant")
        assert response.status_code == 404

    def test_delete_tenant(self, test_client):
        """Test deleting tenant"""
        # Create tenant
        test_client.post(
            "/admin/tenants",
            json={"tenant_id": "deltenant:test", "created_by": "test"},
        )

        wait_for_vespa_indexing(delay=2, description="tenant indexing")

        # Delete tenant
        response = test_client.delete("/admin/tenants/deltenant:test")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "deleted"
        assert data["tenant_full_id"] == "deltenant:test"

        # Verify tenant is gone
        get_response = test_client.get("/admin/tenants/deltenant:test")
        assert get_response.status_code == 404

    def test_delete_schema_only_tenant_via_router(self, test_client):
        """DELETE /admin/tenants/{id} succeeds for tenants that have a
        schema deployed but no ``tenant_metadata`` record.

        ``/ingestion/upload`` auto-deploys the per-tenant schema without
        going through ``POST /admin/tenants``, leaving a tenant with
        Vespa state but no metadata document. The pre-fix early 404 in
        ``delete_tenant_internal`` rejected DELETE for these tenants and
        the e2e session-start orphan reconciliation could not clean them
        up. This is the router-level coverage of the loosened branch
        — the integration test file covers the schema-manager layer.
        """
        from cogniverse_runtime.admin import tenant_manager

        backend = tenant_manager.get_backend()
        assert backend is not None, "test_client fixture must wire backend"

        tid = "schemaonly:test"
        backend.schema_registry.deploy_schema(tid, "video_embeddinggemma2_sv_chunk_30s")
        full_name = "video_embeddinggemma2_sv_chunk_30s_" + tid.replace(":", "_")
        deployed = backend.schema_manager.list_deployed_document_types()
        assert full_name in deployed, "setup failure — schema not deployed"

        get_resp = test_client.get(f"/admin/tenants/{tid}")
        assert get_resp.status_code == 404, (
            "tenant_metadata exists for a tenant the test bypassed; setup invalid"
        )

        delete_resp = test_client.delete(f"/admin/tenants/{tid}")
        assert delete_resp.status_code == 200, (
            f"DELETE refused schema-only tenant: {delete_resp.status_code} "
            f"{delete_resp.text}"
        )
        body = delete_resp.json()
        assert body["status"] == "deleted"
        assert body["schemas_deleted"] >= 1
        assert any(
            name.endswith(tid.replace(":", "_")) for name in body["deleted_schemas"]
        )

        deployed_after = backend.schema_manager.list_deployed_document_types()
        assert full_name not in deployed_after, (
            "schema still in Vespa after schema-only-tenant DELETE"
        )

    def test_delete_refuses_when_peer_orphan_would_be_dropped(
        self, test_client, caplog
    ):
        """A tenant delete whose redeploy would drop ANOTHER tenant's
        deployed-but-unregistered schema must surface the refusal over HTTP
        and leave the tenant intact — never silently destroy peer data."""
        from cogniverse_runtime.admin import tenant_manager

        backend = tenant_manager.get_backend()
        victim = "orphanvictim:test"
        target = "orphandeltgt:test"

        create = test_client.post(
            "/admin/tenants",
            json={
                "tenant_id": target,
                "created_by": "test",
                "base_schemas": ["video_embeddinggemma2_sv_chunk_30s"],
            },
        )
        assert create.status_code == 200, create.text
        wait_for_vespa_indexing(delay=2, description="tenant indexing")

        # Victim: deployed schema whose registry row is then removed —
        # deployed-but-unregistered, unreconstructable by any redeploy.
        backend.schema_registry.deploy_schema(
            victim, "video_embeddinggemma2_sv_chunk_30s"
        )
        backend.schema_manager._schema_registry.unregister_schema(
            victim, "video_embeddinggemma2_sv_chunk_30s"
        )
        try:
            with caplog.at_level(
                logging.ERROR, logger="cogniverse_runtime.http_errors"
            ):
                resp = test_client.delete(f"/admin/tenants/{target}")
            assert resp.status_code == 500, resp.text
            assert resp.json() == {
                "detail": {
                    "error": "tenant_delete_failed",
                    "message": (
                        f"Deleting tenant {target} failed; the runtime log "
                        "names the cause."
                    ),
                    "failure": "BackendDeploymentError",
                    "tenant_id": target,
                }
            }
            causes = [
                record.getMessage()
                for record in caplog.records
                if record.name == "cogniverse_runtime.http_errors"
            ]
            assert len(causes) == 1
            assert causes[0].startswith(
                "tenant_delete_failed: BackendDeploymentError: refusing to "
                "redeploy: 1 deployed schema(s) have no registry record"
            )

            # The refusal keeps the tenant; the delete is retryable.
            assert test_client.get(f"/admin/tenants/{target}").status_code == 200
        finally:
            # Recover the cluster: the victim IS the named tenant here, so its
            # orphan schema is a deletion target (not an unconfirmable peer
            # survivor) and the bulk redeploy drops it so later tests' deletes
            # aren't poisoned by it.
            backend.schema_manager.delete_tenant_schemas_bulk([victim])

        retry = test_client.delete(f"/admin/tenants/{target}")
        assert retry.status_code == 200, retry.text
        assert test_client.get(f"/admin/tenants/{target}").status_code == 404

    def test_raw_form_delete_covers_registry_and_vespa(self, test_client):
        """DELETE with the raw id form removes everything: the registry APIs
        canonicalize on reads and writes, so one canonical pass drains both
        the registry rows and the deployed schema — no residue under either
        key form."""
        from cogniverse_runtime.admin import tenant_manager

        backend = tenant_manager.get_backend()
        raw = "rawdel"
        base = "video_embeddinggemma2_sv_chunk_30s"

        create = test_client.post(
            "/admin/tenants",
            json={
                "tenant_id": f"{raw}:{raw}",
                "created_by": "test",
                "base_schemas": [base],
            },
        )
        assert create.status_code == 200, create.text
        wait_for_vespa_indexing(delay=2, description="tenant indexing")

        registry = backend.schema_manager._schema_registry
        full_name = backend.schema_manager.get_tenant_schema_name(raw, base)
        assert registry.get_tenant_schemas(raw), "setup failure — no registry row"

        resp = test_client.delete(f"/admin/tenants/{raw}")
        assert resp.status_code == 200, resp.text
        assert full_name in resp.json()["deleted_schemas"]

        assert registry.get_tenant_schemas(raw) == []
        assert registry.get_tenant_schemas(f"{raw}:{raw}") == []
        deployed_after = backend.schema_manager.list_deployed_document_types()
        assert full_name not in deployed_after

    def test_delete_organization(self, test_client):
        """Test deleting organization and all its tenants"""
        # Create org with tenants
        test_client.post(
            "/admin/tenants",
            json={"tenant_id": "delorg:dev", "created_by": "test"},
        )
        test_client.post(
            "/admin/tenants",
            json={"tenant_id": "delorg:prod", "created_by": "test"},
        )

        wait_for_vespa_indexing(delay=3, description="multiple tenant documents")

        # Delete org
        response = test_client.delete("/admin/organizations/delorg")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "deleted"
        assert data["org_id"] == "delorg"
        assert data["tenants_deleted"] == 2

        # Verify org is gone
        get_response = test_client.get("/admin/organizations/delorg")
        assert get_response.status_code == 404

    def test_invalid_tenant_id_format(self, test_client):
        """Test creating tenant with invalid format"""
        response = test_client.post(
            "/admin/tenants",
            json={"tenant_id": "invalid@tenant", "created_by": "test"},
        )
        assert response.status_code == 400

    def test_invalid_org_id_format(self, test_client):
        """Test creating org with invalid format"""
        response = test_client.post(
            "/admin/organizations",
            json={"org_id": "invalid@org", "org_name": "Invalid", "created_by": "test"},
        )
        assert response.status_code == 400


class TestDeleteMatchesCanonicalSuffixOnly:
    """A tenant delete must not match another tenant's schema by a short
    (bare) suffix. Every deploy canonicalizes, so only the canonical suffix
    is matched — the same guarantee now lives in
    VespaSchemaManager.delete_tenant_schemas' suffix filter."""

    def test_canonical_suffix_only_no_cross_tenant_over_delete(self):
        from unittest.mock import MagicMock

        from cogniverse_vespa.vespa_schema_manager import VespaSchemaManager

        mgr = object.__new__(VespaSchemaManager)
        mgr._logger = MagicMock()
        registry = MagicMock()
        registry.get_tenant_schemas.return_value = []
        mgr._schema_registry = registry
        deployed = [
            "video_colpali_pr_pr",  # tenant "pr" canonical → ours
            "agent_memories_pr_pr",  # tenant "pr" Mem0 (canonical) → ours
            "video_colpali_base_a_pr",  # tenant "a_pr" — ends in "_pr", NOT ours
            "agent_memories_a_pr_a_pr",  # tenant "a_pr" canonical → NOT ours
        ]
        mgr.list_deployed_document_types = MagicMock(return_value=deployed)
        dropped: dict = {}

        def _capture(targets, _dropped_tenants):
            dropped["targets"] = set(targets)
            return sorted(targets)

        mgr._redeploy_dropping = _capture

        mgr.delete_tenant_schemas("pr:pr")

        assert dropped["targets"] == {
            "video_colpali_pr_pr",
            "agent_memories_pr_pr",
        }


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
