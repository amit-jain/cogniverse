"""The daily cleanup forgets tenants whose delete completed long ago.

A completed delete keeps three marks, in the config store, the annotation
queue and the ingestion Redis, and the lease creates and deletes of the
tenant contend through. The marks refuse work that began before the delete.
Real Vespa and real Redis hold them here, written by the code a delete runs.
"""

from __future__ import annotations

import asyncio
import threading
import uuid
from datetime import datetime, timedelta, timezone

import pytest
from redis.asyncio import Redis

from cogniverse_agents.routing.annotation_queue import AnnotationQueue
from cogniverse_core.common.tenant_utils import (
    SYSTEM_TENANT_ID,
    TENANT_DELETIONS_SERVICE,
    complete_tenant_delete,
    mark_tenant_deleted,
    tenant_delete_pending,
    tenant_is_deleted,
)
from cogniverse_runtime.admin import tenant_manager as tm
from cogniverse_runtime.ingestion_worker import idempotency
from cogniverse_runtime.ingestion_worker.queue import tenant_deleted_key
from cogniverse_sdk.interfaces.config_store import (
    ConfigScope,
    ConfigStoreUnavailableError,
)
from cogniverse_vespa.config.config_store import VespaConfigStore

pytestmark = pytest.mark.integration

WEEK = timedelta(days=7)
NOTHING = {"forgotten": 0, "pending": [], "failed": {}}


@pytest.fixture
def queue_prefix():
    return f"test:annotation-queue:{uuid.uuid4().hex}"


@pytest.fixture
def wired(config_manager, schema_loader, shared_state_redis, queue_prefix, monkeypatch):
    """tenant_manager on the test Vespa and Redis; returns the config manager."""
    monkeypatch.setattr(tm, "_config_manager", config_manager)
    monkeypatch.setattr(tm, "_schema_loader", schema_loader)
    monkeypatch.setattr(
        tm,
        "_annotation_queue",
        AnnotationQueue(shared_state_redis, key_prefix=queue_prefix),
    )
    monkeypatch.setattr(tm, "_ingestion_redis", shared_state_redis)
    return config_manager


def _tenant(kind: str) -> str:
    return f"forget_{kind}_{uuid.uuid4().hex[:8]}:t1"


def _lease_versions(store, tenant_id: str) -> list:
    """Every stored version of the tenant's lease as (version, held)."""
    return [
        (entry.version, entry.config_value["holder"] is not None)
        for entry in store.get_config_history(
            SYSTEM_TENANT_ID, ConfigScope.SCHEMA, "tenant_operation_lease", tenant_id
        )
    ]


async def _delete_marks(store, tenant_id: str, *, completed: bool = True) -> None:
    """What a delete of ``tenant_id`` leaves, written by the code it runs."""
    async with tm._tenant_operation(store, tenant_id, "deleted"):
        mark_tenant_deleted(store, tenant_id)
        await tm._annotation_queue.delete_tenant(tenant_id)
        await idempotency.delete_tenant_state(tm._ingestion_redis, tenant_id)
        if completed:
            complete_tenant_delete(store, tenant_id)


def _age(store, tenant_id: str, days: float, *services: str) -> None:
    """Date every stored version of the tenant's rows in ``services`` back."""
    then = (datetime.now(timezone.utc) - timedelta(days=days)).isoformat()
    for service in services:
        scope = (
            ConfigScope.SYSTEM
            if service == TENANT_DELETIONS_SERVICE
            else ConfigScope.SCHEMA
        )
        config_id = store._create_document_id(
            SYSTEM_TENANT_ID, scope, service, tenant_id
        )
        for entry in store.get_config_history(
            SYSTEM_TENANT_ID, scope, service, tenant_id
        ):
            store.vespa_app.update_data(
                schema=store.schema_name,
                data_id=f"{store.schema_name}::{config_id}::{entry.version}",
                fields={"updated_at": then},
            )


BOTH = (TENANT_DELETIONS_SERVICE, "tenant_operation_lease")


async def _marks(store, redis, queue_prefix: str, tenant_id: str) -> dict:
    """Every place a completed delete leaves something, and whether it does."""
    config_id = store._create_document_id(
        SYSTEM_TENANT_ID, ConfigScope.SCHEMA, "tenant_operation_lease", tenant_id
    )
    return {
        "config": tenant_is_deleted(store, tenant_id),
        "annotations": bool(
            await redis.exists(f"{queue_prefix}:deleted-tenant:{tenant_id}")
        ),
        "ingest": bool(await redis.exists(tenant_deleted_key(tenant_id))),
        "lease": bool(_lease_versions(store, tenant_id)),
        "lease_counter": store._read_counter(config_id) is not None,
    }


def _all(present: bool) -> dict:
    return dict.fromkeys(
        ("config", "annotations", "ingest", "lease", "lease_counter"), present
    )


@pytest.mark.asyncio
async def test_only_completed_deletes_past_the_retention_are_forgotten(
    wired, shared_state_redis, queue_prefix
):
    store = wired.store
    old, recent, pending, again, leased = (
        _tenant(kind) for kind in ("old", "recent", "pending", "again", "leased")
    )
    for tenant_id in (old, recent, again):
        await _delete_marks(store, tenant_id)
    await _delete_marks(store, pending, completed=False)
    # A create that never finished leaves a lease and no mark.
    async with tm._tenant_operation(store, leased, "created"):
        pass
    for tenant_id in (old, pending, leased):
        _age(store, tenant_id, 8, *BOTH)
    _age(store, recent, 6, *BOTH)
    # Marked long ago, and its delete run again yesterday.
    _age(store, again, 30, TENANT_DELETIONS_SERVICE)
    _age(store, again, 1, "tenant_operation_lease")

    async def marks(tenant_id):
        return await _marks(store, shared_state_redis, queue_prefix, tenant_id)

    assert await marks(old) == _all(True)

    assert await tm.forget_deleted_tenants(wired, older_than=WEEK) == {
        "forgotten": 2,
        "pending": [pending],
        "failed": {},
    }

    assert await marks(old) == _all(False)
    assert await marks(leased) == _all(False)
    assert await marks(recent) == _all(True)
    assert await marks(again) == _all(True)
    assert await marks(pending) == _all(True)
    assert tenant_delete_pending(store, pending) is True
    assert await tm.forget_deleted_tenants(wired, older_than=WEEK) == {
        **NOTHING,
        "pending": [pending],
    }
    complete_tenant_delete(store, pending)
    assert await tm.forget_deleted_tenants(wired, older_than=WEEK) == {
        **NOTHING,
        "forgotten": 1,
    }
    assert await marks(pending) == _all(False)


def _tenant_row(tenant_id: str) -> dict:
    org_id, name = tenant_id.split(":")
    return {
        "tenant_full_id": tenant_id,
        "org_id": org_id,
        "tenant_name": name,
        "created_at": 1,
        "created_by": "integration-test",
        "status": "active",
        "schemas_deployed": [],
    }


@pytest.mark.asyncio
async def test_a_tenant_created_while_the_cleanup_waits_for_it_keeps_its_lease(wired):
    """The cleanup decides again once it holds the tenant: a create that held
    it first leaves a live tenant, whose lease stays."""
    store = wired.store
    tenant_id = _tenant("recreated")
    await _delete_marks(store, tenant_id)
    _age(store, tenant_id, 8, *BOTH)
    decided = asyncio.Event()
    real_get_tenant = tm.get_tenant_internal

    async def observed_get_tenant(tid):
        found = await real_get_tenant(tid)
        if tid == tenant_id:
            decided.set()
        return found

    backend = tm.get_backend()
    try:
        with pytest.MonkeyPatch.context() as patch:
            async with tm._tenant_operation(store, tenant_id, "created"):
                # The lease rows' age is what listed it; the claim above
                # renewed it.
                _age(store, tenant_id, 8, *BOTH)
                patch.setattr(tm, "get_tenant_internal", observed_get_tenant)
                sweep = asyncio.create_task(
                    tm.forget_deleted_tenants(wired, older_than=WEEK)
                )
                await asyncio.wait_for(decided.wait(), 30)
                await tm._free_deleted_tenant_id(store, tenant_id)
                backend.create_metadata_document(
                    schema="tenant_metadata",
                    doc_id=tenant_id,
                    fields=_tenant_row(tenant_id),
                )
            assert await asyncio.wait_for(sweep, 60) == NOTHING
        assert tenant_is_deleted(store, tenant_id) is False
        assert _lease_versions(store, tenant_id)[0][1] is False
        assert (await tm.get_tenant_internal(tenant_id)).tenant_full_id == tenant_id
    finally:
        backend.delete_metadata_document(schema="tenant_metadata", doc_id=tenant_id)


@pytest.mark.asyncio
async def test_no_create_takes_the_tenant_before_its_lease_rows_are_all_gone(
    wired, shared_state_redis, queue_prefix, monkeypatch
):
    """The lease rows go one document at a time and an older one reads as
    released. A create waiting for the tenant must not be handed it from one."""
    store = wired.store
    tenant_id = _tenant("raced")
    await _delete_marks(store, tenant_id)
    await _delete_marks(store, tenant_id)
    _age(store, tenant_id, 8, *BOTH)
    config_id = store._create_document_id(
        SYSTEM_TENANT_ID, ConfigScope.SCHEMA, "tenant_operation_lease", tenant_id
    )
    peer = tm._tenant_operation_lease(store, tenant_id)
    taken = threading.Event()
    errors: list = []
    taken_during: list = []

    def create():
        try:
            peer.acquire()
            taken.set()
        except Exception as exc:
            errors.append(exc)

    waiting = threading.Thread(target=create)
    real_delete = store.vespa_app.delete_data

    def observed_delete(*args, **kwargs):
        if config_id not in kwargs["data_id"]:
            return real_delete(*args, **kwargs)
        # Held open before each document goes, while the create polls.
        if not waiting.is_alive() and not taken.is_set():
            waiting.start()
        taken_during.append(taken.wait(1.5))
        return real_delete(*args, **kwargs)

    monkeypatch.setattr(store.vespa_app, "delete_data", observed_delete)
    try:
        assert await tm.forget_deleted_tenants(wired, older_than=WEEK) == {
            **NOTHING,
            "forgotten": 1,
        }
        monkeypatch.undo()
        await asyncio.to_thread(waiting.join, 60)
        assert errors == []
        # Five rows, two deletes' claims and releases and the cleanup's own
        # claim, then the version counter.
        assert taken_during == [False] * 6
        assert _lease_versions(store, tenant_id) == [(1, True)]
        assert (
            store.get_config(
                SYSTEM_TENANT_ID,
                ConfigScope.SCHEMA,
                "tenant_operation_lease",
                tenant_id,
            ).config_value["holder"]
            == peer.holder
        )
    finally:
        peer.release()
        store.delete_config(
            SYSTEM_TENANT_ID, ConfigScope.SCHEMA, "tenant_operation_lease", tenant_id
        )


@pytest.mark.parametrize(
    ("down", "error", "cleared"),
    [
        ("_annotation_queue", "the annotation queue did not answer", []),
        (
            "_ingestion_redis",
            "the ingestion state store did not answer",
            ["annotations"],
        ),
    ],
)
@pytest.mark.asyncio
async def test_a_redis_outage_keeps_the_tenant_marked_and_the_next_cleanup_finishes(
    wired, shared_state_redis, queue_prefix, down, error, cleared
):
    store = wired.store
    tenant_id = _tenant("outage")
    await _delete_marks(store, tenant_id)
    _age(store, tenant_id, 8, *BOTH)
    unreachable = Redis.from_url("redis://127.0.0.1:29079/0")
    try:
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(
                tm,
                down,
                AnnotationQueue(unreachable, key_prefix=queue_prefix)
                if down == "_annotation_queue"
                else unreachable,
            )
            assert await tm.forget_deleted_tenants(wired, older_than=WEEK) == {
                **NOTHING,
                "failed": {tenant_id: f"DeletionMarkUnavailable: {error}"},
            }
    finally:
        await unreachable.aclose()
    marks = await _marks(store, shared_state_redis, queue_prefix, tenant_id)
    assert marks == {**_all(True), **dict.fromkeys(cleared, False)}
    # The attempt took and released the lease, so its age starts again.
    assert _lease_versions(store, tenant_id)[0][1] is False
    _age(store, tenant_id, 8, *BOTH)
    assert await tm.forget_deleted_tenants(wired, older_than=WEEK) == {
        **NOTHING,
        "forgotten": 1,
    }
    marks = await _marks(store, shared_state_redis, queue_prefix, tenant_id)
    assert marks == _all(False)


@pytest.mark.asyncio
async def test_a_config_store_outage_raises(wired, monkeypatch):
    monkeypatch.setattr(
        wired,
        "store",
        VespaConfigStore(backend_url="http://localhost", backend_port=29071),
    )
    with pytest.raises(ConfigStoreUnavailableError):
        await tm.forget_deleted_tenants(wired, older_than=WEEK)


@pytest.mark.asyncio
async def test_marks_younger_than_a_day_cannot_be_asked_for(wired):
    with pytest.raises(ValueError) as refused:
        await tm.forget_deleted_tenants(wired, older_than=timedelta(hours=23))
    assert str(refused.value) == (
        "Deleted tenants are kept for at least 1 day, 0:00:00, got 23:00:00"
    )
