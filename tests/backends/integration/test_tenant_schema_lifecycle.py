"""
Integration tests for SchemaRegistry with real Vespa Docker instance.

Tests actual schema deployment, deletion, and tenant isolation via SchemaRegistry.
Requires Docker to be running.
"""

import json
import logging
import socket
from pathlib import Path

import pytest
import requests

from cogniverse_core.registries.backend_registry import BackendRegistry

logger = logging.getLogger(__name__)

_REPO_ROOT = Path(__file__).resolve().parents[3]
_SHIPPED_CONFIG = json.loads((_REPO_ROOT / "configs" / "config.json").read_text())
_SHIPPED_BACKEND_PROFILES = _SHIPPED_CONFIG["backend"]["profiles"]
_SHIPPED_ACTIVE_VIDEO_PROFILE = _SHIPPED_CONFIG["active_video_profile"]
_SHIPPED_VIDEO_BASE_SCHEMAS = tuple(
    profile_name
    for profile_name, profile_config in _SHIPPED_BACKEND_PROFILES.items()
    if profile_config.get("type") == "video"
)


def _dead_port() -> int:
    """A local TCP port with nothing listening on it."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    return port


_KNOWN_BASE_SCHEMAS = _SHIPPED_VIDEO_BASE_SCHEMAS + (
    "agent_memories",
    "knowledge_graph",
    "wiki",
)

# Tenant_ids THIS module deploys under. The wipe fixture below clears
# only schemas owned by these tenants — leaving tenants from other
# packages (e.g. memory tests' ``test_tenant``) intact. Without this
# allow-list, the wipe would delete other packages' schemas when the
# whole sweep shares one Vespa.
#
# Note ``test_tenant`` is intentionally NOT in this list because
# tests/memory/integration owns it. The single test in this file that
# uses ``test_tenant`` (``test_delete_nonexistent_schema_with_existing_tenant``,
# line ~221) intentionally exercises a tenant that already has schemas
# but isn't this test's responsibility to clean up.
_THIS_MODULES_TENANTS = frozenset(
    {
        "acme",
        "bulk_a",
        "bulk_noop",
        "del_orphan",
        "del_round_trip",
        "ensure_noop",
        "deploy_orphan_a",
        "deploy_orphan_b",
        "guard_empty",
        "guard_protected",
        "idempotent_test",
        "multi_tenant_test",
        "schema_only_tenant",
        "shared_a",
        "shared_b",
        "single_delete",
        "startup",
        "test_tenant_nonexistent",
        "tombstone_fail",
        "valid_tenant",
        "vespa_fail",
        "victim_a",
    }
)


@pytest.fixture
def wipe_non_protected_schemas(get_backend):
    """Per-test fixture: wipe ONLY this module's tenant-scoped schemas
    before yield, not other packages' schemas living on the same
    shared_vespa container.

    A wipe of every non-protected schema matching the base-name list would
    erase the memory suite's ``agent_memories_*`` and this module's shipped
    video-profile schemas, which live on the same container. The
    ``_THIS_MODULES_TENANTS`` allow-list bounds the wipe to schemas this file
    itself deployed in prior tests.
    """
    backend = get_backend("__bootstrap_cleanup__")
    sm = backend.schema_manager
    try:
        deployed = sm.list_deployed_document_types()
    except Exception as exc:
        pytest.fail(f"Could not enumerate schemas for bounded cleanup: {exc}")

    for full_name in deployed:
        if full_name in sm._PROTECTED_SCHEMAS:
            continue
        for base in _KNOWN_BASE_SCHEMAS:
            if full_name.startswith(base + "_"):
                tenant_id = full_name[len(base) + 1 :]
                if tenant_id not in _THIS_MODULES_TENANTS:
                    # Belongs to another package — leave it alone.
                    break
                try:
                    sm.delete_schema(tenant_id, base)
                except Exception as e:
                    logger.warning(f"per-test cleanup failed for {full_name}: {e}")
                break


@pytest.mark.integration
@pytest.mark.ci_fast
class TestSchemaRegistryDeployment:
    """Test schema deployment via SchemaRegistry"""

    def test_deploy_single_schema(self, get_backend, vespa_instance):
        """Test deploying a single schema for a tenant"""
        backend = get_backend("acme")

        # Deploy schema
        backend.schema_registry.deploy_schema("acme", _SHIPPED_ACTIVE_VIDEO_PROFILE)

        # Verify registered
        schemas = backend.schema_registry.get_tenant_schemas("acme")
        assert len(schemas) == 1
        assert schemas[0].base_schema_name == _SHIPPED_ACTIVE_VIDEO_PROFILE
        assert (
            schemas[0].full_schema_name == f"{_SHIPPED_ACTIVE_VIDEO_PROFILE}_acme_acme"
        )

        from vespa.application import Vespa

        schema_name = f"{_SHIPPED_ACTIVE_VIDEO_PROFILE}_acme_acme"
        app = Vespa(url=vespa_instance["base_url"])
        documents = [
            {"id": f"first_feed_{i}", "fields": {"video_id": f"video_{i}"}}
            for i in range(5)
        ]
        responses = []
        app.feed_iterable(
            documents,
            schema=schema_name,
            namespace=schema_name,
            callback=lambda response, doc_id: responses.append(
                (doc_id, response.status_code)
            ),
        )
        assert sorted(responses) == [
            ("first_feed_0", 200),
            ("first_feed_1", 200),
            ("first_feed_2", 200),
            ("first_feed_3", 200),
            ("first_feed_4", 200),
        ]
        for document in documents:
            stored = app.get_data(
                schema=schema_name,
                namespace=schema_name,
                data_id=document["id"],
            )
            assert stored.status_code == 200
            assert stored.json["id"] == (
                f"id:{schema_name}:{schema_name}::{document['id']}"
            )
            assert stored.json["fields"]["video_id"] == document["fields"]["video_id"]

    def test_deploy_multiple_schemas_same_tenant(self, get_backend):
        """Test deploying multiple schemas for the same tenant"""
        backend = get_backend("startup")
        second_video_profile = next(
            profile_name
            for profile_name in _SHIPPED_VIDEO_BASE_SCHEMAS
            if profile_name != _SHIPPED_ACTIVE_VIDEO_PROFILE
        )

        # Deploy two schemas
        backend.schema_registry.deploy_schema("startup", _SHIPPED_ACTIVE_VIDEO_PROFILE)
        backend.schema_registry.deploy_schema("startup", second_video_profile)

        # Verify both registered
        schemas = backend.schema_registry.get_tenant_schemas("startup")
        assert len(schemas) == 2
        base_names = {s.base_schema_name for s in schemas}
        assert _SHIPPED_ACTIVE_VIDEO_PROFILE in base_names
        assert second_video_profile in base_names

    def test_deploy_same_schema_multiple_tenants(self, get_backend):
        """Test deploying the same base schema for different tenants"""
        # Use same backend but deploy for different tenants
        # (SchemaRegistry is per-backend instance, so both deployments share registry)
        backend = get_backend("multi_tenant_test")

        # Deploy for both tenants via same SchemaRegistry
        backend.schema_registry.deploy_schema("tenant_a", _SHIPPED_ACTIVE_VIDEO_PROFILE)
        backend.schema_registry.deploy_schema("tenant_b", _SHIPPED_ACTIVE_VIDEO_PROFILE)

        # Verify isolation - each tenant has their own schema
        schemas_a = backend.schema_registry.get_tenant_schemas("tenant_a")
        schemas_b = backend.schema_registry.get_tenant_schemas("tenant_b")

        assert len(schemas_a) == 1
        assert len(schemas_b) == 1
        assert (
            schemas_a[0].full_schema_name
            == f"{_SHIPPED_ACTIVE_VIDEO_PROFILE}_tenant_a_tenant_a"
        )
        assert (
            schemas_b[0].full_schema_name
            == f"{_SHIPPED_ACTIVE_VIDEO_PROFILE}_tenant_b_tenant_b"
        )

    def test_idempotent_deployment(self, get_backend):
        """Test that deploying same schema twice is idempotent"""
        backend = get_backend("idempotent_test")

        # Deploy twice
        result1 = backend.schema_registry.deploy_schema(
            "idempotent_test", _SHIPPED_ACTIVE_VIDEO_PROFILE
        )
        result2 = backend.schema_registry.deploy_schema(
            "idempotent_test", _SHIPPED_ACTIVE_VIDEO_PROFILE
        )

        # Both should succeed and return same name
        assert result1 == result2
        assert result1 == (
            f"{_SHIPPED_ACTIVE_VIDEO_PROFILE}_idempotent_test_idempotent_test"
        )

        # Should only have one schema registered
        schemas = backend.schema_registry.get_tenant_schemas("idempotent_test")
        assert len(schemas) == 1

    def test_invalid_tenant_id_rejected(self, get_backend):
        """Test that invalid tenant IDs are rejected"""
        backend = get_backend("valid_tenant")

        # Invalid characters
        with pytest.raises(
            ValueError, match="only alphanumeric, underscore, and colon allowed"
        ):
            backend.schema_registry.deploy_schema(
                "tenant-with-dash", _SHIPPED_ACTIVE_VIDEO_PROFILE
            )

        # Empty tenant_id
        with pytest.raises(ValueError, match="tenant_id is required"):
            backend.schema_registry.deploy_schema("", _SHIPPED_ACTIVE_VIDEO_PROFILE)

    def test_invalid_schema_name_rejected(self, get_backend):
        """Test that invalid schema names are rejected"""
        backend = get_backend("test_tenant")

        # Empty schema name
        with pytest.raises(ValueError, match="schema_name is required"):
            backend.schema_registry.deploy_schema("test_tenant", "")

    def test_nonexistent_schema_fails(self, get_backend):
        """Test that deploying nonexistent schema raises exception"""
        backend = get_backend("test_tenant_nonexistent")

        with pytest.raises(Exception, match="Failed to load base schema"):
            backend.schema_registry.deploy_schema(
                "test_tenant_nonexistent", "nonexistent_schema_xyz"
            )

    def test_deploy_refuses_to_drop_peer_orphan(self, get_backend):
        """Deploying a new tenant's schema must not silently drop a peer
        tenant's Vespa-only orphan and destroy its documents.

        A peer schema that is live in Vespa but missing from the registry
        (a peer mid-registration, or an interrupted cleanup) was force-removed
        by the new tenant's deploy via ``allow_schema_removal=True`` — silent
        cross-tenant data loss. The deploy must refuse instead; the peer's
        schema and documents survive.
        """
        from cogniverse_core.registries.exceptions import BackendDeploymentError

        backend = get_backend("deploy_orphan_a")
        peer = "deploy_orphan_b"
        b_full = "video_embeddinggemma2_sv_chunk_30s_deploy_orphan_b_deploy_orphan_b"

        # Peer B: deploy, then tombstone only the registry entry — leaving B
        # live in Vespa but unregistered (the orphan state).
        backend.schema_registry.deploy_schema(
            peer, "video_embeddinggemma2_sv_chunk_30s"
        )
        peer_info = backend.schema_registry.get_tenant_schemas(peer)[0]
        backend.schema_registry.unregister_schema(
            peer, "video_embeddinggemma2_sv_chunk_30s"
        )

        try:
            assert b_full in backend.schema_manager.list_deployed_document_types(), (
                "setup failure — peer orphan not live in Vespa"
            )

            # Deploying tenant A must refuse rather than force-drop the orphan.
            with pytest.raises(BackendDeploymentError):
                backend.schema_registry.deploy_schema(
                    "deploy_orphan_a", "video_embeddinggemma2_sv_chunk_30s"
                )

            # The peer orphan's schema — and therefore every document it holds
            # — survives the refused deploy. Dropping the doc type is what
            # destroys the data.
            assert b_full in backend.schema_manager.list_deployed_document_types(), (
                f"peer orphan {b_full!r} dropped by tenant A's deploy — "
                f"cross-tenant data loss"
            )
        finally:
            try:
                backend.schema_registry.register_schema(
                    tenant_id=peer,
                    base_schema_name=peer_info.base_schema_name,
                    full_schema_name=peer_info.full_schema_name,
                    schema_definition=peer_info.schema_definition,
                    config=peer_info.config,
                )
                backend.schema_manager.delete_tenant_schemas_bulk(
                    ["deploy_orphan_a", peer]
                )
            except Exception as cleanup_exc:
                logger.warning(f"deploy-orphan cleanup failed: {cleanup_exc}")


@pytest.mark.integration
@pytest.mark.ci_fast
class TestSchemaRegistryDeletion:
    """Test schema deletion paths — both the registry-tracked happy path
    and the orphan-recovery case (Vespa has the schema, registry doesn't).

    The orphan case is the bug from
    ``.claude/plans/i-would-like-you-melodic-sunbeam.md``: a SIGKILL or
    crash mid-cleanup can leave the registry's tombstone half-written
    while Vespa still has the schema. Without the union-of-sources
    discovery in ``delete_tenant_schemas``, a subsequent DELETE returned
    200 OK while the orphan stayed in Vespa, blocking the next deploy
    with ``Refusing to deploy: Vespa has schemas X that are not in
    SchemaRegistry``.
    """

    def test_delete_tenant_schema_round_trip(self, get_backend):
        """Deploy → DELETE → verify gone from BOTH registry and Vespa.

        Round-trip: registry write + Vespa deploy → registry tombstone +
        Vespa redeploy without the schema. After the cycle, the running
        application generation must no longer list the tenant-namespaced
        schema.
        """
        backend = get_backend("del_round_trip")

        backend.schema_registry.deploy_schema(
            "del_round_trip", "video_embeddinggemma2_sv_chunk_30s"
        )
        full_name = "video_embeddinggemma2_sv_chunk_30s_del_round_trip_del_round_trip"

        # Sanity: schema is deployed in Vespa.
        deployed_before = backend.schema_manager.list_deployed_document_types()
        assert full_name in deployed_before, (
            f"setup failure — schema {full_name!r} not in Vespa after deploy"
        )

        # Delete via the bulk path (same code DELETE /admin/tenants takes).
        deleted = backend.schema_manager.delete_tenant_schemas("del_round_trip")
        assert full_name in deleted

        # Vespa-side: schema removed from running application.
        deployed_after = backend.schema_manager.list_deployed_document_types()
        assert full_name not in deployed_after, (
            f"orphan: {full_name!r} still in Vespa after delete_tenant_schemas"
        )

        # Registry-side: tombstoned.
        assert backend.schema_registry.get_tenant_schemas("del_round_trip") == [], (
            "registry still lists schemas for the deleted tenant"
        )

    def test_delete_tenant_schema_recovers_orphan(self, get_backend):
        """Simulate the kill-recovery case: registry empty, Vespa has it.

        Build the inconsistent state by deploying a schema, then directly
        clearing the registry entry without going through the redeploy
        path (mimics a SIGKILL between ``unregister_schema`` and the
        application-package redeploy). ``delete_tenant_schemas`` must
        still drop the schema from Vespa using the Vespa-side discovery
        leg, otherwise the next deploy fails with
        ``Refusing to deploy: Vespa has schemas X that are not in
        SchemaRegistry``.
        """
        backend = get_backend("del_orphan")
        tenant_id = "del_orphan"
        full_name = "video_embeddinggemma2_sv_chunk_30s_del_orphan_del_orphan"

        backend.schema_registry.deploy_schema(
            tenant_id, "video_embeddinggemma2_sv_chunk_30s"
        )
        deployed_before = backend.schema_manager.list_deployed_document_types()
        assert full_name in deployed_before, "setup failure — schema not deployed"

        # Force registry-only tombstone (no redeploy) → orphan in Vespa.
        # This is what an interrupted cleanup leaves behind.
        backend.schema_registry.unregister_schema(
            tenant_id, "video_embeddinggemma2_sv_chunk_30s"
        )
        assert backend.schema_registry.get_tenant_schemas(tenant_id) == [], (
            "setup failure — registry still has the entry"
        )
        deployed_mid = backend.schema_manager.list_deployed_document_types()
        assert full_name in deployed_mid, (
            "setup failure — Vespa already dropped the schema; cannot test "
            "orphan recovery"
        )

        # Run the cleanup. Pre-fix this returned [] (registry empty → no
        # work, redeploy skipped). Post-fix it must include the orphan.
        deleted = backend.schema_manager.delete_tenant_schemas(tenant_id)
        assert full_name in deleted, (
            f"delete_tenant_schemas did not see the Vespa-side orphan "
            f"{full_name!r} (returned {deleted!r}). The union-of-sources "
            f"discovery is broken — this is the regression the plan fixed."
        )

        deployed_after = backend.schema_manager.list_deployed_document_types()
        assert full_name not in deployed_after, (
            f"orphan {full_name!r} still in Vespa after kill-recovery cleanup"
        )

    def test_delete_schema_only_tenant_succeeds(self, get_backend):
        """``DELETE /admin/tenants`` must clean up tenants that have a
        schema in Vespa + registry but no ``tenant_metadata`` record.

        ``/ingestion/upload`` auto-deploys the per-tenant ingestion schema
        without going through the tenant-create flow, so the tenant_metadata
        document is never created. Pre-fix the early 404 check in
        ``delete_tenant_internal`` rejected DELETE for these tenants — the
        e2e session-start orphan reconciliation could not clean them up
        and the suite kept piling on schemas every run.
        """
        backend = get_backend("schema_only_tenant")
        tenant_id = "schema_only_tenant"
        backend.schema_registry.deploy_schema(
            tenant_id, "video_embeddinggemma2_sv_chunk_30s"
        )
        full_name = (
            "video_embeddinggemma2_sv_chunk_30s_schema_only_tenant_schema_only_tenant"
        )
        deployed = backend.schema_manager.list_deployed_document_types()
        assert full_name in deployed, "setup failure — schema not deployed"

        # No tenant_metadata exists for this tenant — delete must still
        # succeed and drop the schema. Calling the schema-side leg
        # directly mirrors what ``delete_tenant_internal`` now does
        # after the early-404 check was loosened.
        deleted = backend.schema_manager.delete_tenant_schemas(tenant_id)
        assert full_name in deleted, (
            f"delete_tenant_schemas missed {full_name!r}; returned {deleted!r}"
        )

        deployed_after = backend.schema_manager.list_deployed_document_types()
        assert full_name not in deployed_after, (
            f"schema {full_name!r} still in Vespa after schema-only tenant delete"
        )

    def test_delete_tenant_does_not_drop_peer_tenant_orphan(self, get_backend):
        """Deleting tenant A must not silently drop tenant B's Vespa-only orphan.

        ``delete_tenant_schemas`` previously built the redeploy survivor list
        from the registry only. A peer tenant's Vespa-only orphan (schema in
        Vespa but no registry entry — e.g. from an interrupted earlier
        cleanup) was excluded from survivors and silently dropped by the
        ``allow_schema_removal=True`` redeploy. Multi-tenant data loss.

        Setup builds the inconsistent peer state by deploying tenant B's
        schema, then tombstoning the registry entry without redeploy. Then
        delete tenant A. Tenant B's orphan must either survive the redeploy
        or the call must refuse with a clear error.
        """
        from cogniverse_core.registries.exceptions import BackendDeploymentError

        backend = get_backend("victim_a")
        peer_tenant = "victim_b"
        a_full = "video_embeddinggemma2_sv_chunk_30s_victim_a_victim_a"
        b_full = "video_embeddinggemma2_sv_chunk_30s_victim_b_victim_b"

        backend.schema_registry.deploy_schema(
            "victim_a", "video_embeddinggemma2_sv_chunk_30s"
        )
        backend.schema_registry.deploy_schema(
            peer_tenant, "video_embeddinggemma2_sv_chunk_30s"
        )

        # Capture the peer's registry record BEFORE we tombstone it so the
        # finally-block can re-register and clean up properly. Without
        # this the peer orphan blocks every later test in the module.
        peer_info = backend.schema_registry.get_tenant_schemas(peer_tenant)[0]
        backend.schema_registry.unregister_schema(
            peer_tenant, "video_embeddinggemma2_sv_chunk_30s"
        )

        try:
            deployed_before = backend.schema_manager.list_deployed_document_types()
            assert a_full in deployed_before, "setup failure — tenant A schema missing"
            assert b_full in deployed_before, "setup failure — peer orphan missing"

            try:
                backend.schema_manager.delete_tenant_schemas("victim_a")
            except BackendDeploymentError:
                deployed_after = backend.schema_manager.list_deployed_document_types()
                assert b_full in deployed_after, (
                    f"peer orphan {b_full!r} dropped despite refused delete"
                )
                return

            deployed_after = backend.schema_manager.list_deployed_document_types()
            assert a_full not in deployed_after, (
                f"tenant A schema {a_full!r} still in Vespa"
            )
            assert b_full in deployed_after, (
                f"peer orphan {b_full!r} silently dropped when deleting tenant A"
            )
        finally:
            # Re-register peer_tenant in the registry, then delete it via
            # the bulk path so both Vespa and the registry are clean.
            try:
                backend.schema_registry.register_schema(
                    tenant_id=peer_tenant,
                    base_schema_name=peer_info.base_schema_name,
                    full_schema_name=peer_info.full_schema_name,
                    schema_definition=peer_info.schema_definition,
                    config=peer_info.config,
                )
                backend.schema_manager.delete_tenant_schemas(peer_tenant)
            except Exception as cleanup_exc:
                # Surface but don't mask the test result.
                logger.warning(f"peer orphan cleanup failed: {cleanup_exc}")


@pytest.mark.integration
@pytest.mark.ci_fast
class TestBulkTenantDelete:
    """Atomic bulk-delete path that drops schemas for multiple tenants in
    one Vespa redeploy. Single-tenant ``delete_tenant_schemas`` refuses
    when an unreconstructable peer-tenant orphan exists; the bulk variant
    accepts every orphan tenant in ``deletion_targets`` simultaneously
    so the survivor reconstruction succeeds.
    """

    def test_bulk_delete_two_orphan_tenants_in_one_redeploy(self, get_backend):
        backend = get_backend("bulk_a")

        backend.schema_registry.deploy_schema(
            "bulk_a", "video_embeddinggemma2_sv_chunk_30s"
        )
        backend.schema_registry.deploy_schema(
            "bulk_b", "video_embeddinggemma2_sv_chunk_30s"
        )
        a_full = "video_embeddinggemma2_sv_chunk_30s_bulk_a_bulk_a"
        b_full = "video_embeddinggemma2_sv_chunk_30s_bulk_b_bulk_b"

        backend.schema_registry.unregister_schema(
            "bulk_a", "video_embeddinggemma2_sv_chunk_30s"
        )
        backend.schema_registry.unregister_schema(
            "bulk_b", "video_embeddinggemma2_sv_chunk_30s"
        )

        deployed_before = backend.schema_manager.list_deployed_document_types()
        assert a_full in deployed_before
        assert b_full in deployed_before

        deleted = backend.schema_manager.delete_tenant_schemas_bulk(
            ["bulk_a", "bulk_b"]
        )
        assert a_full in deleted
        assert b_full in deleted

        deployed_after = backend.schema_manager.list_deployed_document_types()
        assert a_full not in deployed_after
        assert b_full not in deployed_after

    def test_bulk_delete_empty_list_is_noop(self, get_backend):
        backend = get_backend("bulk_noop")
        assert backend.schema_manager.delete_tenant_schemas_bulk([]) == []

    def test_exact_orphan_name_round_trip(self, get_backend):
        backend = get_backend("orphan_name_with_underscores:content")
        tenant_id = "orphan_name_with_underscores:content"
        base = "knowledge_graph"
        full_name = "knowledge_graph_orphan_name_with_underscores_content"

        backend.schema_registry.deploy_schema(tenant_id, base)
        assert full_name in backend.schema_manager.list_deployed_document_types()

        with pytest.raises(ValueError, match="registered schema"):
            backend.schema_manager.delete_orphan_schemas([full_name])
        assert full_name in backend.schema_manager.list_deployed_document_types()

        backend.schema_registry.unregister_schema(tenant_id, base)
        assert backend.schema_manager.delete_orphan_schemas([full_name]) == [full_name]
        assert full_name not in backend.schema_manager.list_deployed_document_types()

    def test_exact_orphan_delete_fails_loud_when_config_server_is_down(
        self, get_backend
    ):
        backend = get_backend("orphan_boundary_down")
        backend.schema_manager.backend_endpoint = "http://127.0.0.1"
        backend.schema_manager.backend_port = 1

        with pytest.raises(
            RuntimeError,
            match="Cannot enumerate Vespa-deployed schemas before orphan delete",
        ) as exc:
            backend.schema_manager.delete_orphan_schemas(
                ["knowledge_graph_orphan_boundary_down_orphan_boundary_down"]
            )

        cause = exc.value.__cause__
        assert isinstance(cause, requests.exceptions.ConnectionError)
        assert str(exc.value) == (
            f"Cannot enumerate Vespa-deployed schemas before orphan delete: {cause}"
        )


@pytest.mark.integration
@pytest.mark.ci_fast
class TestSharedSchemaRegistry:
    """The process-wide ``_shared_schema_registry`` singleton is the
    coupling that lets two backends in one process see each other's
    ``register_schema`` writes. Without this round-trip test the wiring
    is constructor-acceptance only — backends accept the parameter but
    nothing proves they actually share state.
    """

    def test_two_ingestion_backends_share_registry(
        self,
        vespa_instance,
        temp_config_manager,
        schema_loader,
        wipe_non_protected_schemas,
    ):
        """Two ingestion backends for different tenants share one registry.

        Reset the singleton, build two ingestion backends keyed by
        different tenants, register a schema via backend A, and assert
        backend B's ``schema_registry`` reflects it without any
        cross-backend reload.
        """
        BackendRegistry._shared_schema_registry = None
        BackendRegistry._backend_instances.clear()

        registry = BackendRegistry.get_instance()
        config = {
            "backend": {
                "url": "http://localhost",
                "config_port": vespa_instance["config_port"],
                "port": vespa_instance["http_port"],
            }
        }
        backend_a = registry.get_ingestion_backend(
            name="vespa",
            tenant_id="shared_a",
            config=config,
            config_manager=temp_config_manager,
            schema_loader=schema_loader,
        )
        backend_b = registry.get_ingestion_backend(
            name="vespa",
            tenant_id="shared_b",
            config=config,
            config_manager=temp_config_manager,
            schema_loader=schema_loader,
        )

        assert backend_a is not backend_b, (
            "ingestion backends are tenant-keyed; same instance defeats the test"
        )
        assert backend_a.schema_registry is backend_b.schema_registry, (
            "shared singleton broken — backends got two distinct registries"
        )

        backend_a.schema_registry.deploy_schema(
            "shared_a", "video_embeddinggemma2_sv_chunk_30s"
        )
        peer_view = backend_b.schema_registry.get_tenant_schemas("shared_a")
        assert peer_view, (
            "peer backend's schema_registry doesn't see schemas registered "
            "via backend_a — singleton sharing is broken or each "
            "registry holds its own in-memory cache."
        )
        assert peer_view[0].base_schema_name == "video_embeddinggemma2_sv_chunk_30s"


@pytest.mark.integration
@pytest.mark.ci_fast
class TestDeleteSchemaDirect:
    """Direct coverage for the per-schema ``delete_schema`` entry point on
    VespaSchemaManager. The bulk path ``delete_tenant_schemas`` exercises it
    transitively, but the input-validation guards (system schema list,
    tenant suffix typo) need explicit coverage so a future refactor can't
    quietly weaken them.
    """

    def test_delete_schema_refuses_protected_metadata(self, get_backend):
        """``tenant_metadata`` and the other system schemas must not be
        droppable via the per-tenant entry point.
        """
        backend = get_backend("guard_protected")
        with pytest.raises(ValueError, match="Protected schemas"):
            backend.schema_manager.delete_schema("guard_protected", "tenant_metadata")

    def test_delete_schema_refuses_empty_inputs(self, get_backend):
        backend = get_backend("guard_empty")
        with pytest.raises(ValueError, match="tenant_id is required"):
            backend.schema_manager.delete_schema(
                "", "video_embeddinggemma2_sv_chunk_30s"
            )
        with pytest.raises(ValueError, match="base_schema_name is required"):
            backend.schema_manager.delete_schema("guard_empty", "")

    def test_delete_schema_round_trip(self, get_backend, wipe_non_protected_schemas):
        """Deploy → delete_schema → schema gone from Vespa AND tombstoned."""
        backend = get_backend("single_delete")
        backend.schema_registry.deploy_schema(
            "single_delete", "video_embeddinggemma2_sv_chunk_30s"
        )
        full_name = "video_embeddinggemma2_sv_chunk_30s_single_delete_single_delete"

        deployed = backend.schema_manager.list_deployed_document_types()
        assert full_name in deployed

        removed = backend.schema_manager.delete_schema(
            "single_delete", "video_embeddinggemma2_sv_chunk_30s"
        )
        assert removed == full_name

        deployed_after = backend.schema_manager.list_deployed_document_types()
        assert full_name not in deployed_after
        assert backend.schema_registry.get_tenant_schemas("single_delete") == []


@pytest.mark.integration
@pytest.mark.ci_fast
class TestDeleteFailureSemantics:
    """The reordered delete path promises two invariants:

    1. ``Vespa redeploy fails → registry untouched.`` The whole point of
       deploying Vespa first and tombstoning the registry second.
    2. ``Vespa redeploy succeeds, registry tombstone fails → Vespa is
       authoritative; failure is logged.`` The asymmetric rollback
       trade-off the docstring acknowledges.

    Both paths are failure-injection tests; without them the docstring
    is aspirational.
    """

    def test_vespa_failure_leaves_registry_untouched(
        self, get_backend, monkeypatch, wipe_non_protected_schemas
    ):
        """Inject a ``_deploy_package`` failure during delete_tenant_schemas.

        After the failure the registry must STILL have the schema entry —
        if it doesn't, the next delete retry would observe an empty
        registry, redeploy successfully, and Vespa would still hold the
        schema as an orphan. That's the bug the reorder was supposed to
        eliminate.
        """
        backend = get_backend("vespa_fail")
        backend.schema_registry.deploy_schema(
            "vespa_fail", "video_embeddinggemma2_sv_chunk_30s"
        )
        assert backend.schema_registry.get_tenant_schemas("vespa_fail")

        original = backend.schema_manager._deploy_package

        def failing_deploy(*args, **kwargs):
            raise RuntimeError("simulated Vespa redeploy failure")

        monkeypatch.setattr(backend.schema_manager, "_deploy_package", failing_deploy)

        with pytest.raises(RuntimeError, match="simulated Vespa redeploy failure"):
            backend.schema_manager.delete_tenant_schemas("vespa_fail")

        monkeypatch.setattr(backend.schema_manager, "_deploy_package", original)

        assert backend.schema_registry.get_tenant_schemas("vespa_fail"), (
            "registry was tombstoned despite Vespa redeploy failure — "
            "ordering invariant violated"
        )

        # Cleanup: properly delete now that the failure is uninjected so
        # the schema doesn't pollute later module-scoped tests.
        backend.schema_manager.delete_tenant_schemas("vespa_fail")

    def test_registry_tombstone_failure_surfaces_after_vespa_removal(
        self, get_backend, monkeypatch, wipe_non_protected_schemas
    ):
        """When ``unregister_schema`` fails AFTER Vespa removal, the
        schema is gone from Vespa but the caller still receives the durable
        registry failure. A retry must finish the tombstone even though there
        is no Vespa schema left to remove.
        """
        backend = get_backend("tombstone_fail")
        backend.schema_registry.deploy_schema(
            "tombstone_fail", "video_embeddinggemma2_sv_chunk_30s"
        )
        full_name = "video_embeddinggemma2_sv_chunk_30s_tombstone_fail_tombstone_fail"
        assert full_name in backend.schema_manager.list_deployed_document_types()

        original_unregister = backend.schema_registry.unregister_schema

        def failing_unregister(*args, **kwargs):
            raise RuntimeError("simulated registry tombstone failure")

        monkeypatch.setattr(
            backend.schema_registry, "unregister_schema", failing_unregister
        )

        with pytest.raises(RuntimeError, match="registry tombstone"):
            backend.schema_manager.delete_tenant_schemas("tombstone_fail")

        monkeypatch.setattr(
            backend.schema_registry, "unregister_schema", original_unregister
        )

        deployed_after = backend.schema_manager.list_deployed_document_types()
        assert full_name not in deployed_after, (
            "Vespa redeploy must have removed the schema even though the "
            "registry tombstone failed; Vespa is authoritative."
        )

        assert backend.schema_manager.delete_tenant_schemas("tombstone_fail") == []
        assert backend.schema_registry.get_tenant_schemas("tombstone_fail") == []


@pytest.mark.integration
@pytest.mark.ci_fast
class TestSchemaExistenceContract:
    """schema_exists / validate_schema report an honest bool against real Vespa
    and RAISE (not return False) when the config-server enumeration or the
    tenant registry lookup fails.

    A masked enumeration outage reads as "schema missing" and lets the deploy
    route redeploy over live data, so the failure must surface, not flatten to
    False. No MagicMock stands in for the schema manager in any of these.
    """

    def test_deployed_true_absent_false_against_real_vespa(self, get_backend):
        backend = get_backend("schema_existence")
        backend.schema_registry.deploy_schema("schema_existence", "agent_memories")

        # Tenant registry lookup: deployed base -> True, never-deployed -> False.
        assert (
            backend.schema_exists("agent_memories", tenant_id="schema_existence")
            is True
        )
        assert backend.schema_exists("wiki", tenant_id="schema_existence") is False

        # validate_schema enumerates the real config-server doctypes.
        full_name = backend.get_tenant_schema_name("schema_existence", "agent_memories")
        assert backend.validate_schema(full_name) is True
        assert backend.validate_schema("schema_that_was_never_deployed") is False

    def test_validate_schema_raises_on_dead_config_server(self):
        from cogniverse_vespa.backend import VespaBackend
        from cogniverse_vespa.vespa_schema_manager import VespaSchemaManager

        backend = object.__new__(VespaBackend)
        backend._vespa_search_backend = None
        backend.schema_manager = VespaSchemaManager(
            backend_endpoint="http://127.0.0.1", backend_port=_dead_port()
        )
        with pytest.raises(requests.exceptions.ConnectionError):
            backend.validate_schema("agent_memories")

    def test_nontenant_schema_exists_raises_on_dead_config_server(self):
        from cogniverse_vespa.backend import VespaBackend
        from cogniverse_vespa.vespa_schema_manager import VespaSchemaManager

        backend = object.__new__(VespaBackend)
        backend._vespa_search_backend = None
        backend._tenant_id = None
        backend.schema_manager = VespaSchemaManager(
            backend_endpoint="http://127.0.0.1", backend_port=_dead_port()
        )
        # No tenant -> schema_exists delegates to validate_schema -> real probe.
        with pytest.raises(requests.exceptions.ConnectionError):
            backend.schema_exists("agent_memories")

    def test_tenant_schema_exists_raises_on_lookup_failure(self):
        from cogniverse_vespa.backend import VespaBackend
        from cogniverse_vespa.vespa_schema_manager import VespaSchemaManager

        backend = object.__new__(VespaBackend)
        backend._tenant_id = "acme:acme"
        backend.schema_manager = VespaSchemaManager(
            backend_endpoint="http://127.0.0.1",
            backend_port=19071,
            schema_registry=None,
        )
        with pytest.raises(ValueError, match="schema_registry required"):
            backend.schema_exists("agent_memories", tenant_id="acme:acme")


@pytest.mark.integration
@pytest.mark.ci_fast
class TestEnsuringADeployedSchemaCarriesNoOtherTenantsRows:
    """``deploy_schema`` on an already-deployed schema runs on a request.

    Memory init ensures a tenant's ``agent_memories`` and ``provenance``
    schemas on the request that first touches that tenant, so "already
    deployed" is the common case and it must not carry the cluster's whole
    schema history back: that read grows with every tenant ever deployed and
    parsing it on a worker thread starves the serving loop.
    """

    ENSURE_TENANT = "ensure_noop"

    def _reads(self, store, monkeypatch):
        from collections import Counter

        reads: Counter = Counter()
        for method in ("get_config", "list_configs", "list_all_configs"):
            original = getattr(store, method)

            def counting(*args, _method=method, _original=original, **kwargs):
                reads[(_method, kwargs.get("service"))] += 1
                return _original(*args, **kwargs)

            monkeypatch.setattr(store, method, counting)
        return reads

    def test_ensuring_an_existing_schema_reads_only_its_own_row(
        self, get_backend, temp_config_manager, monkeypatch
    ):
        from collections import Counter

        from cogniverse_core.registries.schema_registry import SCHEMA_REGISTRY_SERVICE

        backend = get_backend(self.ENSURE_TENANT)
        registry = backend.schema_registry
        base = _SHIPPED_ACTIVE_VIDEO_PROFILE
        deployed = registry.deploy_schema(self.ENSURE_TENANT, base)

        reads = self._reads(temp_config_manager.store, monkeypatch)
        ensured = registry.deploy_schema(self.ENSURE_TENANT, base)

        assert ensured == deployed
        # The tenant's own row decides it: one point read, and none of the
        # whole-store reads a deploy with work to do makes.
        assert reads == Counter({("get_config", SCHEMA_REGISTRY_SERVICE): 1})

    def test_deploying_a_new_schema_still_reads_every_schema(
        self, get_backend, temp_config_manager, monkeypatch
    ):
        """The whole-schema view is the deployment package's other half, so a
        deploy that has something to do still reads it — three times over the
        registry rows (the package this call builds, the backend's own rebuild
        of it, and the reconcile after activation) and twice over the journal.
        """
        from cogniverse_core.registries.schema_deployment_intents import (
            _SERVICE as INTENTS_SERVICE,
        )
        from cogniverse_core.registries.schema_registry import SCHEMA_REGISTRY_SERVICE

        backend = get_backend(self.ENSURE_TENANT)
        registry = backend.schema_registry
        base = "agent_memories"
        assert registry.schema_exists(self.ENSURE_TENANT, base) is False

        reads = self._reads(temp_config_manager.store, monkeypatch)
        full_name = registry.deploy_schema(self.ENSURE_TENANT, base)

        assert full_name == backend.get_tenant_schema_name(self.ENSURE_TENANT, base)
        assert {
            key: count for key, count in reads.items() if key[0] == "list_all_configs"
        } == {
            ("list_all_configs", SCHEMA_REGISTRY_SERVICE): 3,
            ("list_all_configs", INTENTS_SERVICE): 2,
        }
