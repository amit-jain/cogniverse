"""Tenant creation retains pending schemas and rolls back completed deployments."""

from __future__ import annotations

import logging

import pytest
from fastapi import HTTPException
from requests import exceptions as requests_exceptions

from cogniverse_core.memory.manager import (
    MEMORY_BASE_SCHEMA,
    PROVENANCE_BASE_SCHEMA,
)

pytestmark = [pytest.mark.unit, pytest.mark.ci_fast]

_MISSING = object()

# What a tenant created with no base_schemas gets under the shipped config:
# the schema of its default video profile, then memories and provenance.
_SHIPPED_BASE_SCHEMAS = [
    "video_embeddinggemma2_sv_chunk_30s",
    MEMORY_BASE_SCHEMA,
    PROVENANCE_BASE_SCHEMA,
]


class _RecordingSchemaRegistry:
    def __init__(self, outcomes):
        self.calls: list[tuple[str, list[str]]] = []
        self._outcomes = list(outcomes)

    def deploy_schemas(self, tenant_id, base_schema_names):
        self.calls.append((tenant_id, base_schema_names))
        if not self._outcomes:
            raise AssertionError("deploy_schemas called more times than expected")

        outcome = self._outcomes.pop(0)
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome


class _RecordingSchemaManager:
    def __init__(self):
        self.calls: list[str] = []

    def delete_tenant_schemas(self, tenant_id):
        self.calls.append(tenant_id)
        return [f"rolled_back:{tenant_id}"]


class _RecordingBackend:
    def __init__(self, *, deploy_outcomes, create_outcomes, schema_manager=_MISSING):
        self.schema_registry = _RecordingSchemaRegistry(deploy_outcomes)
        self.schema_manager = (
            _RecordingSchemaManager() if schema_manager is _MISSING else schema_manager
        )
        self.create_metadata_calls: list[tuple[str, str, dict]] = []
        self.delete_metadata_calls: list[tuple[str, str]] = []
        self._create_outcomes = list(create_outcomes)

    def create_metadata_document(self, *, schema, doc_id, fields):
        self.create_metadata_calls.append((schema, doc_id, dict(fields)))
        if not self._create_outcomes:
            raise AssertionError(
                "create_metadata_document called more times than expected"
            )

        outcome = self._create_outcomes.pop(0)
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome

    def delete_metadata_document(self, *, schema, doc_id):
        self.delete_metadata_calls.append((schema, doc_id))
        return True


def _prepare_create_tenant(monkeypatch, backend, *, org_exists=False, store=None):
    from cogniverse_foundation.config.manager import ConfigManager
    from cogniverse_runtime.admin import tenant_manager as tm
    from tests.utils.memory_store import InMemoryConfigStore

    monkeypatch.setattr(tm, "get_backend", lambda: backend)
    monkeypatch.setattr(
        tm, "_config_manager", ConfigManager(store=store or InMemoryConfigStore())
    )

    async def _no_sleep(_seconds):
        return None

    async def _tenant(_tid):
        return None

    async def _org(_org_id):
        return object() if org_exists else None

    monkeypatch.setattr(tm.asyncio, "sleep", _no_sleep)
    monkeypatch.setattr(tm.time, "time", lambda: 1234.567)
    monkeypatch.setattr(tm, "get_tenant_internal", _tenant)
    monkeypatch.setattr(tm, "get_organization_internal", _org)
    return tm


@pytest.mark.asyncio
async def test_create_tenant_retries_transport_timeout_without_rollback(monkeypatch):
    from cogniverse_runtime.admin import tenant_manager as tenant_manager_mod

    backend = _RecordingBackend(
        deploy_outcomes=[
            requests_exceptions.Timeout("server took too long"),
            None,
        ],
        create_outcomes=[True, True],
    )
    tenant_manager = _prepare_create_tenant(monkeypatch, backend)

    tenant = await tenant_manager.create_tenant(
        tenant_manager_mod.CreateTenantRequest(
            tenant_id="acme:prod", created_by="admin"
        )
    )

    assert tenant == tenant_manager_mod.Tenant(
        tenant_full_id="acme:prod",
        org_id="acme",
        tenant_name="prod",
        created_at=1234567,
        created_by="admin",
        status="active",
        schemas_deployed=_SHIPPED_BASE_SCHEMAS,
    )
    assert backend.schema_registry.calls == [
        ("acme:prod", _SHIPPED_BASE_SCHEMAS),
        ("acme:prod", _SHIPPED_BASE_SCHEMAS),
    ]
    assert backend.schema_manager.calls == []
    assert backend.create_metadata_calls == [
        (
            "organization_metadata",
            "acme",
            {
                "org_id": "acme",
                "org_name": "Acme",
                "created_at": 1234567,
                "created_by": "admin",
                "status": "active",
                "tenant_count": 0,
            },
        ),
        (
            "tenant_metadata",
            "acme:prod",
            {
                "tenant_full_id": "acme:prod",
                "org_id": "acme",
                "tenant_name": "prod",
                "created_at": 1234567,
                "created_by": "admin",
                "status": "active",
                "schemas_deployed": _SHIPPED_BASE_SCHEMAS,
            },
        ),
    ]
    assert backend.delete_metadata_calls == []


@pytest.mark.asyncio
async def test_create_tenant_preserves_pending_schemas_after_deploy_failure(
    monkeypatch,
):
    from cogniverse_runtime.admin import tenant_manager as tenant_manager_mod

    backend = _RecordingBackend(
        deploy_outcomes=[RuntimeError("schema validation failed")],
        create_outcomes=[True],
    )
    tenant_manager = _prepare_create_tenant(monkeypatch, backend)

    request = tenant_manager_mod.CreateTenantRequest(
        tenant_id="acme:prod",
        created_by="admin",
        base_schemas=[
            "video_embeddinggemma2_sv_chunk_30s",
            "document_pplx_page_mv",
        ],
    )

    with pytest.raises(HTTPException) as exc:
        await tenant_manager.create_tenant(request)

    assert exc.value.status_code == 500
    assert exc.value.detail == {
        "error": "tenant_create_failed",
        "message": (
            "Creating tenant acme:prod failed; the runtime log names the cause."
        ),
        "failure": "RuntimeError",
        "tenant_id": "acme:prod",
    }
    assert str(exc.value.__context__) == "schema validation failed"
    assert backend.schema_registry.calls == [
        ("acme:prod", ["video_embeddinggemma2_sv_chunk_30s", "document_pplx_page_mv"]),
    ]
    assert backend.schema_manager.calls == []
    assert backend.create_metadata_calls == [
        (
            "organization_metadata",
            "acme",
            {
                "org_id": "acme",
                "org_name": "Acme",
                "created_at": 1234567,
                "created_by": "admin",
                "status": "active",
                "tenant_count": 0,
            },
        ),
    ]
    assert backend.delete_metadata_calls == [("organization_metadata", "acme")]


@pytest.mark.asyncio
async def test_create_tenant_rolls_back_schema_and_org_after_metadata_failure(
    monkeypatch,
):
    from cogniverse_runtime.admin import tenant_manager as tenant_manager_mod

    backend = _RecordingBackend(
        deploy_outcomes=[None],
        create_outcomes=[True, False],
    )
    tenant_manager = _prepare_create_tenant(monkeypatch, backend)

    request = tenant_manager_mod.CreateTenantRequest(
        tenant_id="acme:prod", created_by="admin"
    )

    with pytest.raises(HTTPException) as exc:
        await tenant_manager.create_tenant(request)

    assert exc.value.status_code == 500
    assert exc.value.detail == "Failed to create tenant acme:prod in backend"
    assert backend.schema_registry.calls == [
        ("acme:prod", _SHIPPED_BASE_SCHEMAS),
    ]
    assert backend.schema_manager.calls == ["acme:prod"]
    assert backend.create_metadata_calls == [
        (
            "organization_metadata",
            "acme",
            {
                "org_id": "acme",
                "org_name": "Acme",
                "created_at": 1234567,
                "created_by": "admin",
                "status": "active",
                "tenant_count": 0,
            },
        ),
        (
            "tenant_metadata",
            "acme:prod",
            {
                "tenant_full_id": "acme:prod",
                "org_id": "acme",
                "tenant_name": "prod",
                "created_at": 1234567,
                "created_by": "admin",
                "status": "active",
                "schemas_deployed": _SHIPPED_BASE_SCHEMAS,
            },
        ),
    ]
    assert backend.delete_metadata_calls == [("organization_metadata", "acme")]


@pytest.mark.asyncio
async def test_create_tenant_logs_when_schema_manager_missing_during_rollback(
    monkeypatch,
    caplog,
):
    from cogniverse_runtime.admin import tenant_manager as tenant_manager_mod

    backend = _RecordingBackend(
        deploy_outcomes=[None],
        create_outcomes=[True, False],
        schema_manager=None,
    )
    tenant_manager = _prepare_create_tenant(monkeypatch, backend)

    request = tenant_manager_mod.CreateTenantRequest(
        tenant_id="acme:prod",
        created_by="admin",
        base_schemas=[
            "video_embeddinggemma2_sv_chunk_30s",
            "document_pplx_page_mv",
        ],
    )

    with caplog.at_level(logging.ERROR):
        with pytest.raises(HTTPException) as exc:
            await tenant_manager.create_tenant(request)

    assert exc.value.detail == "Failed to create tenant acme:prod in backend"
    assert backend.delete_metadata_calls == [("organization_metadata", "acme")]
    assert [
        record.getMessage()
        for record in caplog.records
        if record.levelno >= logging.ERROR
    ] == [
        "Cannot roll back tenant schemas for acme:prod: backend.schema_manager "
        "is unavailable after deploying 2 schema(s)"
    ]


@pytest.mark.asyncio
async def test_registration_deploys_every_schema_memory_init_would_ensure(monkeypatch):
    """A serving request must never deploy a schema.

    Memory init ensures the tenant's memory and provenance schemas on the first
    request that touches it. Deploying a Vespa application package there reads
    every tenant's registry rows and the whole deployment journal on a worker
    thread, and the GIL that parsing holds stops the replica answering anything
    while it runs. Registration deploys them instead, so that ensure is a
    lookup.
    """
    from cogniverse_core.memory.manager import (
        MEMORY_BASE_SCHEMA,
        PROVENANCE_BASE_SCHEMA,
    )
    from cogniverse_runtime.admin import tenant_manager as tenant_manager_mod

    backend = _RecordingBackend(deploy_outcomes=[None], create_outcomes=[True, True])
    tenant_manager = _prepare_create_tenant(monkeypatch, backend)

    tenant = await tenant_manager.create_tenant(
        tenant_manager_mod.CreateTenantRequest(
            tenant_id="acme:prod", created_by="admin"
        )
    )

    assert backend.schema_registry.calls == [
        ("acme:prod", _SHIPPED_BASE_SCHEMAS),
    ]
    assert set(tenant.schemas_deployed) >= {MEMORY_BASE_SCHEMA, PROVENANCE_BASE_SCHEMA}


@pytest.mark.asyncio
async def test_create_tenant_retries_a_registry_revision_conflict(monkeypatch):
    """A peer's registration superseding the deploy's revision is
    authoritative and retryable: the next attempt deploys from it."""
    from cogniverse_core.registries.exceptions import (
        RegistryConflictError,
        SchemaRevisionConflictError,
    )
    from cogniverse_runtime.admin import tenant_manager as tenant_manager_mod

    conflict = SchemaRevisionConflictError(
        "wiki_pages_acme_prod", "registration", activated=True
    )
    conflict.__cause__ = RegistryConflictError(
        "Registration of 'wiki_pages_acme_prod' conflicted with a newer registry revision"
    )
    backend = _RecordingBackend(
        deploy_outcomes=[conflict, None],
        create_outcomes=[True, True],
    )
    tenant_manager = _prepare_create_tenant(monkeypatch, backend)

    tenant = await tenant_manager.create_tenant(
        tenant_manager_mod.CreateTenantRequest(
            tenant_id="acme:prod", created_by="admin"
        )
    )

    assert tenant.status == "active"
    assert backend.schema_registry.calls == [
        ("acme:prod", _SHIPPED_BASE_SCHEMAS),
        ("acme:prod", _SHIPPED_BASE_SCHEMAS),
    ]
    assert backend.schema_manager.calls == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("peer_revision", "activated"),
    [("tombstone", True), ("tombstone", False), ("unknown", True)],
)
async def test_create_tenant_does_not_retry_a_peer_deletion(
    monkeypatch, peer_revision, activated
):
    """A peer's deletion, or a peer revision that could not be read, is not
    retried: a retry would recreate a schema the peer deliberately removed."""
    from cogniverse_core.registries.exceptions import (
        RegistryConflictError,
        SchemaRevisionConflictError,
    )
    from cogniverse_runtime.admin import tenant_manager as tenant_manager_mod

    conflict = SchemaRevisionConflictError(
        "wiki_pages_acme_prod", peer_revision, activated=activated
    )
    conflict.__cause__ = RegistryConflictError(
        "Registration of 'wiki_pages_acme_prod' conflicted with a newer registry revision"
    )
    backend = _RecordingBackend(
        deploy_outcomes=[conflict, None],
        create_outcomes=[True, True],
    )
    tenant_manager = _prepare_create_tenant(monkeypatch, backend)

    with pytest.raises(HTTPException) as caught:
        await tenant_manager.create_tenant(
            tenant_manager_mod.CreateTenantRequest(
                tenant_id="acme:prod", created_by="admin"
            )
        )

    assert caught.value.status_code == 500
    assert caught.value.detail == {
        "error": "tenant_create_failed",
        "message": (
            "Creating tenant acme:prod failed; the runtime log names the cause."
        ),
        "failure": "SchemaRevisionConflictError",
        "tenant_id": "acme:prod",
    }
    assert caught.value.__context__ is conflict
    assert backend.schema_registry.calls == [
        ("acme:prod", _SHIPPED_BASE_SCHEMAS),
    ]


def _store_with_default_video(profile: str):
    """A config store whose system backend selects ``profile`` as the default
    video profile."""
    from cogniverse_core.common.tenant_utils import SYSTEM_TENANT_ID
    from cogniverse_foundation.config.manager import ConfigManager
    from cogniverse_foundation.config.unified_config import BackendConfig
    from tests.utils.memory_store import InMemoryConfigStore

    store = InMemoryConfigStore()
    ConfigManager(store=store).set_backend_config(
        BackendConfig(
            tenant_id=SYSTEM_TENANT_ID,
            default_profiles={"video": {"profile": profile}},
        )
    )
    return store


@pytest.mark.asyncio
async def test_a_new_tenant_gets_the_schema_of_the_configured_default_video_profile(
    monkeypatch,
):
    from cogniverse_runtime.admin import tenant_manager as tenant_manager_mod

    backend = _RecordingBackend(deploy_outcomes=[None], create_outcomes=[True])
    tenant_manager = _prepare_create_tenant(
        monkeypatch,
        backend,
        org_exists=True,
        store=_store_with_default_video("video_embeddinggemma2_sv_chunk_30s"),
    )

    tenant = await tenant_manager.create_tenant(
        tenant_manager_mod.CreateTenantRequest(
            tenant_id="acme:prod", created_by="admin"
        )
    )

    expected = [
        "video_embeddinggemma2_sv_chunk_30s",
        MEMORY_BASE_SCHEMA,
        PROVENANCE_BASE_SCHEMA,
    ]
    assert backend.schema_registry.calls == [("acme:prod", expected)]
    assert tenant.schemas_deployed == expected
    assert [call[2]["schemas_deployed"] for call in backend.create_metadata_calls] == [
        expected
    ]


@pytest.mark.asyncio
async def test_a_default_video_profile_that_names_no_profile_creates_nothing(
    monkeypatch,
):
    from cogniverse_runtime.admin import tenant_manager as tenant_manager_mod

    backend = _RecordingBackend(deploy_outcomes=[], create_outcomes=[])
    tenant_manager = _prepare_create_tenant(
        monkeypatch, backend, store=_store_with_default_video("video_no_such_profile")
    )

    with pytest.raises(HTTPException) as caught:
        await tenant_manager.create_tenant(
            tenant_manager_mod.CreateTenantRequest(
                tenant_id="acme:prod", created_by="admin"
            )
        )

    assert caught.value.status_code == 500
    assert caught.value.detail == {
        "error": "tenant_create_failed",
        "message": (
            "Creating tenant acme:prod failed; the runtime log names the cause."
        ),
        "failure": "UnknownDefaultVideoProfileError",
        "tenant_id": "acme:prod",
    }
    assert str(caught.value.__context__) == (
        "The default video profile 'video_no_such_profile' is not a configured profile"
    )
    assert backend.schema_registry.calls == []
    assert backend.create_metadata_calls == []


@pytest.mark.asyncio
async def test_a_config_store_that_does_not_answer_creates_nothing(monkeypatch):
    from cogniverse_core.common.tenant_utils import SYSTEM_TENANT_ID
    from cogniverse_runtime.admin import tenant_manager as tenant_manager_mod
    from cogniverse_sdk.interfaces.config_store import (
        ConfigScope,
        ConfigStoreUnavailableError,
    )
    from tests.utils.memory_store import InMemoryConfigStore

    class _ReadsRefused(InMemoryConfigStore):
        """Refuses reads of the system's backend config once ``refused``."""

        refused = False

        def get_config(self, tenant_id, scope, service, config_key, version=None):
            if self.refused and (tenant_id, scope) == (
                SYSTEM_TENANT_ID,
                ConfigScope.BACKEND,
            ):
                raise ConfigStoreUnavailableError("config store read refused")
            return super().get_config(tenant_id, scope, service, config_key, version)

    store = _ReadsRefused()
    backend = _RecordingBackend(deploy_outcomes=[], create_outcomes=[])
    tenant_manager = _prepare_create_tenant(monkeypatch, backend, store=store)

    async def _nothing_to_finish(_config_manager, _tenant_id):
        return None

    async def _nothing_to_free(_store, _tenant_id):
        return None

    monkeypatch.setattr(tenant_manager, "_finish_incomplete_delete", _nothing_to_finish)
    monkeypatch.setattr(tenant_manager, "_free_deleted_tenant_id", _nothing_to_free)
    store.refused = True

    with pytest.raises(HTTPException) as caught:
        await tenant_manager.create_tenant(
            tenant_manager_mod.CreateTenantRequest(
                tenant_id="acme:prod", created_by="admin"
            )
        )

    assert caught.value.status_code == 503
    assert caught.value.detail["error"] == "config_store_unavailable"
    assert caught.value.detail["message"] == (
        "Tenant acme:prod was not created: the config store did not answer "
        "while reading the default video profile; retry."
    )
    assert backend.schema_registry.calls == []
    assert backend.create_metadata_calls == []
