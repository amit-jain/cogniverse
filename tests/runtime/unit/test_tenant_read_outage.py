"""Tenant/org registry reads distinguish a backend outage from 'not found'.

get_tenant_internal / get_organization_internal caught every exception and
returned None, so a Vespa outage read as 'tenant not found' → assert_tenant_exists
404'd every search/ingestion/graph request during a blip (a permanent-looking
'tenant deleted'), and create_tenant/create_organization read a live record as
missing and could clobber it. A backend failure must now surface 503; a genuine
miss still returns None.
"""

from unittest.mock import MagicMock

import pytest
from fastapi import HTTPException

from cogniverse_runtime.admin.models import Tenant

pytestmark = [pytest.mark.unit, pytest.mark.ci_fast]


@pytest.mark.asyncio
async def test_get_tenant_internal_raises_503_on_outage(monkeypatch):
    from cogniverse_runtime.admin import tenant_manager as tm

    backend = MagicMock()
    backend.get_metadata_document.side_effect = RuntimeError("Vespa unreachable")
    monkeypatch.setattr(tm, "get_backend", lambda: backend)

    with pytest.raises(HTTPException) as exc:
        await tm.get_tenant_internal("acme:prod")
    assert exc.value.status_code == 503


@pytest.mark.asyncio
async def test_get_tenant_internal_returns_none_on_genuine_not_found(monkeypatch):
    from cogniverse_runtime.admin import tenant_manager as tm

    backend = MagicMock()
    backend.get_metadata_document.return_value = None  # genuine 404
    monkeypatch.setattr(tm, "get_backend", lambda: backend)

    assert await tm.get_tenant_internal("acme:prod") is None


@pytest.mark.asyncio
async def test_get_organization_internal_raises_503_on_outage(monkeypatch):
    from cogniverse_runtime.admin import tenant_manager as tm

    backend = MagicMock()
    backend.get_metadata_document.side_effect = RuntimeError("Vespa unreachable")
    monkeypatch.setattr(tm, "get_backend", lambda: backend)

    with pytest.raises(HTTPException) as exc:
        await tm.get_organization_internal("acme")
    assert exc.value.status_code == 503


@pytest.mark.asyncio
async def test_assert_tenant_exists_surfaces_503_not_404_on_outage(monkeypatch):
    """The whole point: the guard on every tenant-scoped request must return a
    retryable 503 on outage, not a 404 that reads as 'tenant deregistered'."""
    import cogniverse_runtime.admin.tenant_manager as tm

    # Fresh tenant id so the positive cache doesn't short-circuit.
    tid = "outagetest:outagetest"
    tm._TENANT_EXISTS_CACHE.pop(tid, None)

    async def _raise_503(_canonical):
        raise HTTPException(status_code=503, detail="registry down")

    monkeypatch.setattr(
        "cogniverse_runtime.admin.tenant_manager.get_tenant_internal", _raise_503
    )

    with pytest.raises(HTTPException) as exc:
        await tm.assert_tenant_exists(tid)
    assert exc.value.status_code == 503


@pytest.mark.asyncio
async def test_list_organizations_internal_raises_on_outage(monkeypatch):
    """A whole-sweep [] on outage let the cleanup cron report success while
    doing nothing — it must raise so the cron fails loudly instead."""
    from cogniverse_runtime.admin import tenant_manager as tm

    backend = MagicMock()
    backend.query_metadata_documents.side_effect = RuntimeError("Vespa 503")
    monkeypatch.setattr(tm, "get_backend", lambda: backend)

    with pytest.raises(HTTPException) as exc:
        await tm.list_organizations_internal()
    assert exc.value.status_code == 503


@pytest.mark.asyncio
async def test_list_tenants_for_org_internal_raises_on_outage(monkeypatch):
    from cogniverse_runtime.admin import tenant_manager as tm

    backend = MagicMock()
    backend.query_metadata_documents.side_effect = RuntimeError("Vespa 503")
    monkeypatch.setattr(tm, "get_backend", lambda: backend)

    with pytest.raises(HTTPException) as exc:
        await tm.list_tenants_for_org_internal("acme")
    assert exc.value.status_code == 503


@pytest.mark.asyncio
async def test_list_tenants_for_org_internal_returns_tenants_on_success(monkeypatch):
    from cogniverse_runtime.admin import tenant_manager as tm

    backend = MagicMock()
    backend.query_metadata_documents.return_value = [
        {"tenant_full_id": "acme:prod", "org_id": "acme", "tenant_name": "prod"},
    ]
    monkeypatch.setattr(tm, "get_backend", lambda: backend)

    tenants = await tm.list_tenants_for_org_internal("acme")
    assert [t.tenant_full_id for t in tenants] == ["acme:prod"]


def _delete_seam(monkeypatch, *, remaining_tenants, org_exists=True):
    """Wire delete_tenant_internal's collaborators for org-lifecycle tests."""
    from cogniverse_runtime.admin import tenant_manager as tm

    backend = MagicMock()
    backend.schema_manager.delete_tenant_schemas.return_value = []
    monkeypatch.setattr(tm, "get_backend", lambda: backend)

    tenant = MagicMock()

    async def _tenant(_tid):
        return tenant

    async def _org(_org_id):
        return MagicMock() if org_exists else None

    async def _remaining(_org_id):
        return remaining_tenants

    monkeypatch.setattr(tm, "get_tenant_internal", _tenant)
    monkeypatch.setattr(tm, "get_organization_internal", _org)
    monkeypatch.setattr(tm, "list_tenants_for_org_internal", _remaining)
    return tm, backend


def _org_deletes(backend):
    return [
        c
        for c in backend.delete_metadata_document.call_args_list
        if c.kwargs.get("schema") == "organization_metadata"
    ]


@pytest.mark.usefixtures(
    "harness_key_config_store", "in_process_cluster_events", "tenant_task_events"
)
@pytest.mark.asyncio
async def test_deleting_last_tenant_deletes_the_auto_created_org(monkeypatch):
    """Tenant create auto-creates the org; deleting the org's last tenant
    must remove it again, or every provision/teardown cycle leaks an org."""
    tm, backend = _delete_seam(monkeypatch, remaining_tenants=[])

    result = await tm.delete_tenant_internal("acme:acme")

    assert result["status"] == "deleted"
    assert result["organization_deleted"] is True
    org_calls = _org_deletes(backend)
    assert len(org_calls) == 1
    assert org_calls[0].kwargs["doc_id"] == "acme"


@pytest.mark.usefixtures(
    "harness_key_config_store", "in_process_cluster_events", "tenant_task_events"
)
@pytest.mark.asyncio
async def test_org_with_remaining_tenants_is_kept(monkeypatch):
    tm, backend = _delete_seam(monkeypatch, remaining_tenants=[MagicMock()])

    result = await tm.delete_tenant_internal("acme:acme")

    assert result["status"] == "deleted"
    assert result["organization_deleted"] is False
    assert _org_deletes(backend) == []


@pytest.mark.usefixtures(
    "harness_key_config_store", "in_process_cluster_events", "tenant_task_events"
)
@pytest.mark.asyncio
async def test_org_cleanup_failure_keeps_tenant_delete_successful(monkeypatch, caplog):
    """The tenant IS deleted by the time org cleanup runs; a backend blip
    there must warn and report organization_deleted false, not turn the
    whole delete into an error."""
    import logging

    from cogniverse_runtime.admin import tenant_manager as tm

    backend = MagicMock()
    backend.schema_manager._schema_registry = None
    backend.schema_manager.list_deployed_document_types.return_value = []
    monkeypatch.setattr(tm, "get_backend", lambda: backend)

    tenant = MagicMock()

    async def _tenant(_tid):
        return tenant

    async def _boom(_org_id):
        raise HTTPException(status_code=503, detail="registry unavailable")

    monkeypatch.setattr(tm, "get_tenant_internal", _tenant)
    monkeypatch.setattr(tm, "list_tenants_for_org_internal", _boom)

    with caplog.at_level(logging.WARNING):
        result = await tm.delete_tenant_internal("acme:acme")

    assert result["status"] == "deleted"
    assert result["organization_deleted"] is False
    assert "Organization cleanup" in caplog.text


@pytest.mark.usefixtures(
    "harness_key_config_store", "in_process_cluster_events", "tenant_task_events"
)
@pytest.mark.asyncio
async def test_org_delete_reporting_failure_is_not_claimed_deleted(monkeypatch, caplog):
    """delete_metadata_document returns False on a non-200 without raising;
    the response must not claim organization_deleted in that case."""
    import logging

    tm, backend = _delete_seam(monkeypatch, remaining_tenants=[])
    # Tenant metadata delete confirms; only the ORG delete reports False.
    backend.delete_metadata_document.side_effect = lambda *, schema, doc_id: (
        schema != "organization_metadata"
    )

    with caplog.at_level(logging.WARNING):
        result = await tm.delete_tenant_internal("acme:acme")

    assert result["status"] == "deleted"
    assert result["organization_deleted"] is False
    assert len(_org_deletes(backend)) == 1
    assert "may remain" in caplog.text


@pytest.mark.usefixtures(
    "harness_key_config_store", "in_process_cluster_events", "tenant_task_events"
)
@pytest.mark.asyncio
async def test_tenant_schemas_dropped_in_one_offloaded_redeploy(monkeypatch):
    """All of a tenant's schemas go in ONE redeploy (delete_tenant_schemas),
    run off the event loop — the per-schema loop did one multi-minute
    redeploy per schema, blocking the whole runtime API for each."""
    import threading

    from cogniverse_runtime.admin import tenant_manager as tm

    loop_thread = threading.get_ident()
    call_threads: list[int] = []

    backend = MagicMock()

    def _record_bulk(tid):
        call_threads.append(threading.get_ident())
        assert tid == "acme:acme"
        return ["video_x_acme_acme", "wiki_pages_acme_acme"]

    backend.schema_manager.delete_tenant_schemas.side_effect = _record_bulk
    monkeypatch.setattr(tm, "get_backend", lambda: backend)

    tenant = MagicMock()

    async def _tenant(_tid):
        return tenant

    async def _org(_org_id):
        return None

    async def _remaining(_org_id):
        return []

    monkeypatch.setattr(tm, "get_tenant_internal", _tenant)
    monkeypatch.setattr(tm, "get_organization_internal", _org)
    monkeypatch.setattr(tm, "list_tenants_for_org_internal", _remaining)

    result = await tm.delete_tenant_internal("acme:acme")

    assert result["schemas_deleted"] == 2
    assert result["deleted_schemas"] == [
        "video_x_acme_acme",
        "wiki_pages_acme_acme",
    ]
    backend.schema_manager.delete_tenant_schemas.assert_called_once_with("acme:acme")
    backend.schema_manager.delete_schema.assert_not_called()
    assert call_threads, "delete_tenant_schemas was never called"
    assert all(t != loop_thread for t in call_threads)


@pytest.mark.usefixtures(
    "harness_key_config_store", "in_process_cluster_events", "tenant_task_events"
)
@pytest.mark.asyncio
async def test_schema_drop_failure_keeps_the_tenant(monkeypatch):
    """A refused or failed redeploy propagates: the tenant record stays and
    the delete is retryable — schemas are never silently stranded behind a
    deleted tenant record."""
    from cogniverse_runtime.admin import tenant_manager as tm

    backend = MagicMock()
    backend.schema_manager.delete_tenant_schemas.side_effect = RuntimeError(
        "Cannot enumerate Vespa-deployed schemas"
    )
    monkeypatch.setattr(tm, "get_backend", lambda: backend)

    tenant = MagicMock()

    async def _tenant(_tid):
        return tenant

    monkeypatch.setattr(tm, "get_tenant_internal", _tenant)

    with pytest.raises(RuntimeError, match="Cannot enumerate"):
        await tm.delete_tenant_internal("acme:acme")

    backend.delete_metadata_document.assert_not_called()


@pytest.mark.usefixtures(
    "harness_key_config_store", "in_process_cluster_events", "tenant_task_events"
)
@pytest.mark.asyncio
async def test_raw_form_input_resolves_to_one_canonical_pass(monkeypatch):
    """A raw-form tenant id goes through exactly one canonical
    delete_tenant_schemas pass — the registry APIs canonicalize on both
    reads and writes, so no raw-keyed follow-up work exists."""
    from cogniverse_runtime.admin import tenant_manager as tm

    backend = MagicMock()
    backend.schema_manager.delete_tenant_schemas.return_value = ["video_x_acme_acme"]
    monkeypatch.setattr(tm, "get_backend", lambda: backend)

    tenant = MagicMock()

    async def _tenant(_tid):
        return tenant

    async def _org(_org_id):
        return None

    async def _remaining(_org_id):
        return []

    monkeypatch.setattr(tm, "get_tenant_internal", _tenant)
    monkeypatch.setattr(tm, "get_organization_internal", _org)
    monkeypatch.setattr(tm, "list_tenants_for_org_internal", _remaining)

    result = await tm.delete_tenant_internal("acme")

    backend.schema_manager.delete_tenant_schemas.assert_called_once_with("acme:acme")
    backend.schema_manager.delete_schema.assert_not_called()
    assert result["deleted_schemas"] == ["video_x_acme_acme"]
    assert result["tenant_full_id"] == "acme:acme"


@pytest.mark.asyncio
async def test_org_delete_continues_past_one_failing_tenant(monkeypatch):
    """A child failure retains the parent and reports each child's outcome."""
    from types import SimpleNamespace

    from cogniverse_runtime.admin import tenant_manager as tm

    backend = MagicMock()
    monkeypatch.setattr(tm, "get_backend", lambda: backend)

    async def _org(_org_id):
        return MagicMock()

    async def _tenants(_org_id):
        return [
            SimpleNamespace(tenant_full_id="acme:one"),
            SimpleNamespace(tenant_full_id="acme:two"),
        ]

    deleted: list[str] = []

    async def _delete_tenant(tid):
        if tid == "acme:one":
            raise RuntimeError("redeploy refused")
        deleted.append(tid)
        return {"status": "deleted"}

    monkeypatch.setattr(tm, "get_organization_internal", _org)
    monkeypatch.setattr(tm, "list_tenants_for_org_internal", _tenants)
    monkeypatch.setattr(tm, "delete_tenant_internal", _delete_tenant)

    with pytest.raises(HTTPException) as failure:
        await tm.delete_organization("acme")

    assert failure.value.status_code == 503
    result = failure.value.detail
    assert (
        result["message"] == "Organization acme deletion incomplete; retry the delete"
    )
    assert result["org_id"] == "acme"
    assert result["deleted_tenant_ids"] == ["acme:two"]
    assert result["failed_tenant_ids"] == ["acme:one"]
    assert deleted == ["acme:two"]
    org_deletes = [
        c
        for c in backend.delete_metadata_document.call_args_list
        if c.kwargs.get("schema") == "organization_metadata"
    ]
    assert org_deletes == []


@pytest.mark.asyncio
async def test_org_delete_retains_the_parent_until_its_delete_confirms(monkeypatch):
    """An unconfirmed organization_metadata delete is not "deleted".

    ``delete_metadata_document`` reports any non-200 as False. Returning
    ``status=deleted`` for a record that is still there leaves an organization
    no retry reaches, because the next delete would 404 on its own tenants.
    """
    from cogniverse_runtime.admin import tenant_manager as tm

    backend = MagicMock()
    backend.delete_metadata_document.return_value = False
    backend.get_metadata_document.return_value = {"org_id": "acme"}
    monkeypatch.setattr(tm, "get_backend", lambda: backend)

    async def _org(_org_id):
        return MagicMock()

    async def _tenants(_org_id):
        return []

    monkeypatch.setattr(tm, "get_organization_internal", _org)
    monkeypatch.setattr(tm, "list_tenants_for_org_internal", _tenants)

    with pytest.raises(HTTPException) as failure:
        await tm.delete_organization("acme")

    assert failure.value.status_code == 502
    assert failure.value.detail == (
        "organization_metadata delete for acme did not confirm; retry the delete"
    )
    assert backend.get_metadata_document.call_args.kwargs == {
        "schema": "organization_metadata",
        "doc_id": "acme",
    }


@pytest.mark.asyncio
async def test_org_delete_accepts_an_unreported_delete_that_removed_the_record(
    monkeypatch,
):
    """A False return for a record that is actually gone is a durable delete."""
    from cogniverse_runtime.admin import tenant_manager as tm

    backend = MagicMock()
    backend.delete_metadata_document.return_value = False
    backend.get_metadata_document.return_value = None
    monkeypatch.setattr(tm, "get_backend", lambda: backend)

    async def _org(_org_id):
        return MagicMock()

    async def _tenants(_org_id):
        return []

    monkeypatch.setattr(tm, "get_organization_internal", _org)
    monkeypatch.setattr(tm, "list_tenants_for_org_internal", _tenants)

    assert await tm.delete_organization("acme") == {
        "status": "deleted",
        "org_id": "acme",
        "tenants_deleted": 0,
        "deleted_tenant_ids": [],
    }


@pytest.mark.usefixtures(
    "harness_key_config_store", "in_process_cluster_events", "tenant_task_events"
)
@pytest.mark.asyncio
async def test_delete_tenant_surfaces_failed_metadata_delete(monkeypatch):
    """delete_metadata_document reports a non-200 as False without raising;
    claiming "deleted" anyway leaves a routable ghost tenant with zero
    schemas that is never retried. The delete must fail loud and stay
    retryable (the metadata record survives, so a retry proceeds)."""
    from cogniverse_runtime.admin import tenant_manager as tm

    backend = MagicMock()
    backend.delete_metadata_document.return_value = False
    # The re-read that distinguishes an unconfirmed delete from one another
    # request already completed: the record is still there, so this IS
    # unconfirmed.
    backend.get_metadata_document.return_value = {
        "tenant_full_id": "acme:acme",
        "org_id": "acme",
    }
    schema_manager = MagicMock()
    schema_manager.delete_tenant_schemas.return_value = ["video_colpali__acme_acme"]
    backend.schema_manager = schema_manager
    monkeypatch.setattr(tm, "get_backend", lambda: backend)

    tenant = Tenant(
        tenant_full_id="acme:acme",
        org_id="acme",
        tenant_name="acme",
        created_at=1757000000000,
        created_by="unit",
    )

    async def _tenant(_tid):
        return tenant

    monkeypatch.setattr(tm, "get_tenant_internal", _tenant)

    with pytest.raises(HTTPException) as exc:
        await tm.delete_tenant_internal("acme:acme")
    assert exc.value.status_code == 502
    assert exc.value.detail == (
        "tenant_metadata delete for acme:acme did not confirm — tenant "
        "record retained, retry the delete"
    )


@pytest.mark.usefixtures(
    "harness_key_config_store", "in_process_cluster_events", "tenant_task_events"
)
@pytest.mark.asyncio
async def test_delete_tenant_reports_deleted_when_the_record_is_already_gone(
    monkeypatch,
):
    """A concurrent delete that already removed the record makes
    delete_metadata_document report False. 502-ing there fails a request
    whose effect is durable, so the record is re-read: absent means the
    delete completed."""
    from cogniverse_runtime.admin import tenant_manager as tm

    backend = MagicMock()
    backend.delete_metadata_document.return_value = False
    backend.get_metadata_document.return_value = None
    schema_manager = MagicMock()
    schema_manager.delete_tenant_schemas.return_value = []
    backend.schema_manager = schema_manager
    monkeypatch.setattr(tm, "get_backend", lambda: backend)

    tenant = Tenant(
        tenant_full_id="acme:acme",
        org_id="acme",
        tenant_name="acme",
        created_at=1757000000000,
        created_by="unit",
    )

    async def _tenant(_tid):
        return tenant

    async def _remaining(_org_id):
        return []

    async def _org(_org_id):
        return None

    monkeypatch.setattr(tm, "get_tenant_internal", _tenant)
    monkeypatch.setattr(tm, "list_tenants_for_org_internal", _remaining)
    monkeypatch.setattr(tm, "get_organization_internal", _org)

    result = await tm.delete_tenant_internal("acme:acme")

    assert result["status"] == "deleted"
    assert result["tenant_full_id"] == "acme:acme"
    assert result["deleted_schemas"] == []
    assert result["schemas_deleted"] == 0
    assert backend.get_metadata_document.call_args.kwargs == {
        "schema": "tenant_metadata",
        "doc_id": "acme:acme",
    }


@pytest.mark.usefixtures(
    "harness_key_config_store", "in_process_cluster_events", "tenant_task_events"
)
@pytest.mark.asyncio
async def test_delete_tenant_reports_deleted_when_metadata_delete_confirms(
    monkeypatch,
):
    from cogniverse_runtime.admin import tenant_manager as tm

    backend = MagicMock()
    backend.delete_metadata_document.return_value = True
    schema_manager = MagicMock()
    schema_manager.delete_tenant_schemas.return_value = ["video_colpali__acme_acme"]
    backend.schema_manager = schema_manager
    monkeypatch.setattr(tm, "get_backend", lambda: backend)

    tenant = Tenant(
        tenant_full_id="acme:acme",
        org_id="acme",
        tenant_name="acme",
        created_at=1757000000000,
        created_by="unit",
    )

    async def _tenant(_tid):
        return tenant

    async def _remaining(_org):
        return ["acme:other"]

    monkeypatch.setattr(tm, "get_tenant_internal", _tenant)
    monkeypatch.setattr(tm, "list_tenants_for_org_internal", _remaining)

    result = await tm.delete_tenant_internal("acme:acme")
    assert result["status"] == "deleted"
    assert result["schemas_deleted"] == 1


def test_injected_backend_is_returned_without_registry_or_schema_loader(monkeypatch):
    from cogniverse_core.registries.backend_registry import BackendRegistry
    from cogniverse_foundation.config.manager import ConfigManager
    from cogniverse_runtime.admin import tenant_manager as tm
    from tests.utils.memory_store import InMemoryConfigStore

    injected = MagicMock(name="injected")
    monkeypatch.setattr(tm, "_backend", None)
    monkeypatch.setattr(tm, "_schema_loader", None)
    monkeypatch.setattr(
        tm, "_config_manager", ConfigManager(store=InMemoryConfigStore())
    )
    monkeypatch.setattr(
        BackendRegistry,
        "get_instance",
        classmethod(lambda cls: (_ for _ in ()).throw(AssertionError("registry"))),
    )

    tm.set_backend(injected)
    assert tm.get_backend() is injected
    with tm.metadata_backend() as held:
        assert held is injected

    tm.set_backend(None)
    with pytest.raises(RuntimeError, match="SchemaLoader not initialized"):
        tm.get_backend()


@pytest.mark.asyncio
async def test_active_tenants_are_listed_across_organizations(monkeypatch):
    from cogniverse_runtime.admin import tenant_manager as tm

    stored = {
        "organization_metadata": [{"org_id": "acme"}, {"org_id": "globex"}],
        "org_id:acme": [
            {"tenant_full_id": "acme:prod", "org_id": "acme", "tenant_name": "prod"},
            {
                "tenant_full_id": "acme:old",
                "org_id": "acme",
                "tenant_name": "old",
                "status": "deleted",
            },
        ],
        "org_id:globex": [
            {
                "tenant_full_id": "globex:lab",
                "org_id": "globex",
                "tenant_name": "lab",
                "status": "suspended",
            },
            {
                "tenant_full_id": "globex:main",
                "org_id": "globex",
                "tenant_name": "main",
                "status": "active",
            },
        ],
    }
    backend = MagicMock()
    backend.query_metadata_documents.side_effect = lambda schema, **asked: stored[
        asked.get("query", schema)
    ]
    monkeypatch.setattr(tm, "get_backend", lambda: backend)

    assert await tm.list_active_tenant_ids() == ["acme:prod", "globex:main"]


@pytest.mark.asyncio
async def test_listing_active_tenants_raises_on_outage(monkeypatch):
    from cogniverse_runtime.admin import tenant_manager as tm

    backend = MagicMock()
    backend.query_metadata_documents.side_effect = RuntimeError("Vespa 503")
    monkeypatch.setattr(tm, "get_backend", lambda: backend)

    with pytest.raises(HTTPException) as exc:
        await tm.list_active_tenant_ids()
    assert (exc.value.status_code, exc.value.detail) == (
        503,
        "Organization registry temporarily unavailable",
    )
