"""Deleting a tenant takes its memory schema and the memories in it.

The memory path deploys ``agent_memories_<tenant>`` and
``provenance_<tenant>`` on first use (cogniverse_core.memory.manager
``_build_and_store_memory``), so a tenant that ever used memory owns two
schemas the delete has to drop. Every schema left behind is carried by
every later application package, and its documents stay readable under a
tenant id that no longer resolves.

The ordering under test is deletion marker first, then data and schema,
tenant record last: from the marker on, every process refuses the tenant's
memory writes and schema deploys, and each later step that fails leaves the
tenant record present, so the delete is retryable and the residue is
observable through the tenant registry. Every worker process, each with its
own cluster-events subscription, releases what it holds for the tenant
before anything is dropped.
"""

from __future__ import annotations

import asyncio
import contextvars
import copy
import json
import logging
import multiprocessing
import os
import socket
import subprocess
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import httpx
import pytest
import requests
from fastapi import HTTPException
from requests.exceptions import ConnectionError
from vespa.application import Vespa
from vespa.exceptions import VespaError

from cogniverse_agents.routing.annotation_agent import (
    AnnotationPriority,
    AnnotationRequest,
    AnnotationStatus,
)
from cogniverse_agents.routing.annotation_queue import (
    AnnotationQueue,
    AnnotationTenantDeletedError,
)
from cogniverse_core.common.tenant_utils import TenantDeletedError, tenant_is_deleted
from cogniverse_core.registries.backend_registry import BackendRegistry
from cogniverse_runtime.admin import tenant_manager as tm
from cogniverse_runtime.admin.models import CreateTenantRequest
from cogniverse_runtime.cluster_events import ClusterEvents
from cogniverse_runtime.task_events import INGESTION, WORKFLOW, TaskEventStore

pytestmark = pytest.mark.integration

MEMORY_BASE_SCHEMAS = ["agent_memories", "provenance"]
EMBEDDING_DIMS = 768

# The config server drops a schema on activate; the query container's
# source-ref config follows. Measured at 5.05s on the shared test Vespa with
# the k3d cluster resident. The ceiling is 60s -- headroom for a loaded box,
# still far under a budget that would pass while the schema never converged.
SOURCE_REF_CONVERGENCE_CEILING_S = 60.0

# Two memories fed verbatim; the delete has to take these, not just the
# schema definition.
MEMORIES = (
    {
        "id": "mem-orphan-1",
        "text": "The operator prefers dry-run before any schema removal.",
        "agent_id": "search_agent",
        "session_id": "sess-a",
    },
    {
        "id": "mem-orphan-2",
        "text": "Vespa redeploys cost one slot per tenant schema.",
        "agent_id": "summarizer_agent",
        "session_id": "sess-b",
    },
)


@pytest.fixture
async def cluster_events(workflow_state_redis_url):
    """This process as one runtime worker on its own cluster-events channel."""
    events = ClusterEvents(
        workflow_state_redis_url,
        f"test-worker-{os.getpid()}",
        {"tenant_deleted": tm.release_deleted_tenant},
        channel=f"cogniverse:test-events:{uuid.uuid4().hex[:8]}",
    )
    await events.start()
    yield events
    await events.close()


def _task_event_store(redis, prefix: str) -> TaskEventStore:
    return TaskEventStore(
        redis, key_prefix=prefix, ingestion_stream_prefix=f"{prefix}:ingest:"
    )


@pytest.fixture
async def task_events(shared_state_redis):
    """The task event store tenant deletes cancel the tenant's tasks through,
    under keys of its own."""
    return _task_event_store(shared_state_redis, f"test:task-events:{uuid.uuid4().hex}")


@pytest.fixture
def annotation_queue_prefix():
    return f"test:annotation-queue:{uuid.uuid4().hex}"


@pytest.fixture
async def annotation_queue(shared_state_redis, annotation_queue_prefix):
    """The annotation queue tenant deletes empty, under keys of its own."""
    return AnnotationQueue(shared_state_redis, key_prefix=annotation_queue_prefix)


@pytest.fixture
def wired_tenant_manager(
    config_manager,
    schema_loader,
    cluster_events,
    task_events,
    annotation_queue,
    shared_state_redis,
    telemetry_manager_with_phoenix,
):
    """tenant_manager wired to the test Vespa, this process's cluster-events
    channel, a task event store, an annotation queue, the ingestion Redis and
    a Phoenix of this module's own, module seams restored after."""
    previous_config_manager = tm._config_manager
    previous_schema_loader = tm._schema_loader
    previous_cluster_events = tm._cluster_events
    previous_task_events = tm._task_events
    previous_annotation_queue = tm._annotation_queue
    previous_ingestion_redis = tm._ingestion_redis
    tm.set_config_manager(config_manager)
    tm.set_schema_loader(schema_loader)
    tm.set_cluster_events(cluster_events)
    tm.set_task_event_store(task_events)
    tm.set_annotation_queue(annotation_queue)
    tm.set_ingestion_redis(shared_state_redis)
    yield tm
    tm.set_config_manager(previous_config_manager)
    tm.set_schema_loader(previous_schema_loader)
    tm.set_cluster_events(previous_cluster_events)
    tm.set_task_event_store(previous_task_events)
    tm.set_annotation_queue(previous_annotation_queue)
    tm.set_ingestion_redis(previous_ingestion_redis)
    BackendRegistry.get_instance().clear_instances()


def _unique_tenant() -> str:
    """A tenant id this test owns outright on the shared Vespa."""
    return f"memdel{uuid.uuid4().hex[:8]}:t1"


def _schema_names(tenant_id: str) -> list[str]:
    suffix = tenant_id.replace(":", "_")
    return [f"{base}_{suffix}" for base in MEMORY_BASE_SCHEMAS]


def _feed_memories(base_url: str, schema: str) -> None:
    statuses: list[tuple[str, int]] = []
    documents = [
        {
            "id": memory["id"],
            "fields": {
                "id": memory["id"],
                "text": memory["text"],
                "agent_id": memory["agent_id"],
                "session_id": memory["session_id"],
                "user_id": schema,
                "subject_key": "operator",
                "metadata_": "{}",
                "created_at": 1757000000,
                "embedding": [0.0125] * EMBEDDING_DIMS,
            },
        }
        for memory in MEMORIES
    ]
    Vespa(url=base_url).feed_iterable(
        documents,
        schema=schema,
        namespace=schema,
        callback=lambda response, doc_id: statuses.append(
            (doc_id, response.status_code)
        ),
    )
    assert sorted(statuses) == [("mem-orphan-1", 200), ("mem-orphan-2", 200)]


def _assert_memories_readable(base_url: str, schema: str) -> None:
    """Both memories come back by id and through a query on the schema."""
    app = Vespa(url=base_url)
    for memory in MEMORIES:
        stored = app.get_data(schema=schema, namespace=schema, data_id=memory["id"])
        assert stored.status_code == 200
        assert stored.json["id"] == f"id:{schema}:{schema}::{memory['id']}"
        assert stored.json["fields"]["text"] == memory["text"]
        assert stored.json["fields"]["agent_id"] == memory["agent_id"]

    found = app.query(body={"yql": f"select * from {schema} where true", "hits": 10})
    assert found.status_code == 200
    assert found.json["root"]["fields"]["totalCount"] == len(MEMORIES)
    assert sorted(
        (hit["fields"]["id"], hit["fields"]["text"])
        for hit in found.json["root"]["children"]
    ) == sorted((memory["id"], memory["text"]) for memory in MEMORIES)


def _provenance_fields(tenant_id: str) -> dict:
    return {
        "id": "provenance-memory-1",
        "memory_id": MEMORIES[0]["id"],
        "tenant_id": tenant_id,
        "written_by": "search_agent",
        "written_at": 1757000000,
        "derivation_kind": "observation",
        "confidence": 0.75,
        "derived_from_ids": ["source-memory"],
        "derived_from_other": '{"source":"operator"}',
        "trace_id": "trace-memory-1",
    }


def _assert_provenance_readable(base_url: str, tenant_id: str) -> None:
    schema = _schema_names(tenant_id)[1]
    stored = Vespa(url=base_url).get_data(
        schema=schema, namespace=schema, data_id="provenance-memory-1"
    )
    assert stored.status_code == 200
    assert stored.json["fields"] == _provenance_fields(tenant_id)


def _wait_until_source_unresolvable(
    base_url: str, schema: str, ceiling_s: float = SOURCE_REF_CONVERGENCE_CEILING_S
) -> tuple[float, list]:
    """Wait until a query on ``schema`` stops resolving, returning how long it
    took and the exact error list Vespa answered with.

    The config server drops the schema from the application synchronously on
    activate; the query container's source-ref config follows. Waiting on THIS
    schema's own resolve failure, not on "some error", is what makes the wait
    mean anything.
    """
    app = Vespa(url=base_url)
    deadline = time.monotonic() + ceiling_s
    started = time.monotonic()
    while True:
        try:
            app.query(body={"yql": f"select * from {schema} where true", "hits": 1})
        except VespaError as exc:
            errors = exc.args[0]
            if errors and errors[0].get("code") == 4:
                return time.monotonic() - started, errors
            raise
        if time.monotonic() >= deadline:
            raise AssertionError(
                f"{schema} still resolved as a query source {ceiling_s}s after "
                f"it was dropped from the deployed application"
            )
        time.sleep(1.0)


async def _create_tenant_with_memory(tenant_id: str, base_url: str) -> str:
    """Create the tenant through the real route and fill its memory schema."""
    created = await tm.create_tenant(
        CreateTenantRequest(
            tenant_id=tenant_id,
            created_by="memory-orphan-test",
            base_schemas=list(MEMORY_BASE_SCHEMAS),
        )
    )
    assert created.tenant_full_id == tenant_id
    assert sorted(created.schemas_deployed) == sorted(MEMORY_BASE_SCHEMAS)

    memory_schema, provenance_schema = _schema_names(tenant_id)
    deployed = set(tm.get_backend().schema_manager.list_deployed_document_types())
    assert {memory_schema, provenance_schema} <= deployed

    _feed_memories(base_url, memory_schema)
    _assert_memories_readable(base_url, memory_schema)
    responses = []
    Vespa(url=base_url).feed_iterable(
        [{"id": "provenance-memory-1", "fields": _provenance_fields(tenant_id)}],
        schema=provenance_schema,
        namespace=provenance_schema,
        callback=lambda response, doc_id: responses.append(
            (doc_id, response.status_code)
        ),
    )
    assert responses == [("provenance-memory-1", 200)]
    _assert_provenance_readable(base_url, tenant_id)
    return memory_schema


@pytest.mark.asyncio
async def test_delete_tenant_removes_memory_schema_and_its_documents(
    wired_tenant_manager, vespa_instance
):
    tenant_id = _unique_tenant()
    base_url = vespa_instance["base_url"]
    memory_schema, provenance_schema = _schema_names(tenant_id)

    await _create_tenant_with_memory(tenant_id, base_url)
    peer_id = f"peer_{tenant_id}"
    peer_schema = await _create_tenant_with_memory(peer_id, base_url)

    result = await tm.delete_tenant_internal(tenant_id)

    assert result["status"] == "deleted"
    assert result["tenant_full_id"] == tenant_id
    assert sorted(result["deleted_schemas"]) == sorted(
        [memory_schema, provenance_schema]
    )
    assert result["schemas_deleted"] == 2
    _assert_memories_readable(base_url, peer_schema)
    _assert_provenance_readable(base_url, peer_id)
    assert (await tm.get_tenant_internal(peer_id)).tenant_full_id == peer_id

    # The schema is gone from the deployed application, not merely unregistered.
    deployed = set(
        tm.get_backend().schema_manager.list_deployed_document_types(
            raise_on_failure=True
        )
    )
    assert deployed & {memory_schema, provenance_schema} == set()

    # The same query that returned both memories before the delete stops
    # resolving the source once the query container picks up the new
    # application config: error code 4, and the enumeration of valid source
    # refs no longer names this schema. The document type is gone from the
    # content cluster, so its documents are gone with it.
    elapsed, errors = _wait_until_source_unresolvable(base_url, memory_schema)
    assert len(errors) == 1
    assert errors[0]["code"] == 4
    assert errors[0]["summary"] == "Invalid query parameter"
    assert errors[0]["message"].startswith(
        f"Could not resolve source ref '{memory_schema}'. Valid source refs are "
    )
    valid_refs = {
        ref.strip().rstrip(".")
        for ref in errors[0]["message"].split("Valid source refs are ", 1)[1].split(",")
    }
    assert f"cogniverse_content.{memory_schema}" not in valid_refs
    assert f"cogniverse_content.{provenance_schema}" not in valid_refs
    assert "cogniverse_content.tenant_metadata" in valid_refs
    print(f"MEASURED_SOURCE_REF_CONVERGENCE_S {elapsed:.2f}")

    # No residue: the tenant record is gone and nothing reports an orphan.
    assert await tm.get_tenant_internal(tenant_id) is None
    diff = tm._list_orphan_schemas()
    assert [
        n
        for n in diff["tenant_orphan_schemas"]
        if n.endswith(tenant_id.replace(":", "_"))
    ] == []
    assert [
        n for n in diff["orphan_schemas"] if n.endswith(tenant_id.replace(":", "_"))
    ] == []


@pytest.mark.asyncio
async def test_schema_removal_failure_retains_tenant_record_and_documents(
    wired_tenant_manager, vespa_instance, monkeypatch
):
    """Data and schema go first, so a failure there leaves the tenant record
    present and the memories intact, and the retry completes. This is what
    the ordering buys instead of a ``deleting`` state."""
    tenant_id = _unique_tenant()
    base_url = vespa_instance["base_url"]
    memory_schema, provenance_schema = _schema_names(tenant_id)

    await _create_tenant_with_memory(tenant_id, base_url)

    from cogniverse_vespa.vespa_schema_manager import VespaSchemaManager

    real_deploy = VespaSchemaManager._deploy_package
    requests = []
    with socket.socket() as unavailable:
        unavailable.bind(("127.0.0.1", 0))
        unavailable_port = unavailable.getsockname()[1]

        def deploy_to_unavailable_port(manager, package, **kwargs):
            isolated_manager = copy.copy(manager)
            isolated_manager.backend_port = unavailable_port
            return real_deploy(isolated_manager, package, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(
                VespaSchemaManager, "_deploy_package", deploy_to_unavailable_port
            )
            with pytest.raises(ConnectionError) as failure:
                await tm.delete_tenant_internal(tenant_id)
            requests.append((failure.value.request.method, failure.value.request.url))
        assert requests == [
            (
                "POST",
                f"http://localhost:{unavailable_port}/application/v2/tenant/default/session",
            )
        ]

    # Tenant record survives, so the delete is observably incomplete and
    # retryable through the same route; the tenant stays marked deleted, so
    # its writes are refused meanwhile.
    retained = await tm.get_tenant_internal(tenant_id)
    assert retained.tenant_full_id == tenant_id
    assert retained.status == "active"
    assert tenant_is_deleted(tm._config_manager.store, tenant_id) is True

    # Schemas and memories are untouched.
    deployed = set(
        tm.get_backend().schema_manager.list_deployed_document_types(
            raise_on_failure=True
        )
    )
    assert {memory_schema, provenance_schema} <= deployed
    _assert_memories_readable(base_url, memory_schema)
    _assert_provenance_readable(base_url, tenant_id)

    result = await tm.delete_tenant_internal(tenant_id)
    assert sorted(result["deleted_schemas"]) == sorted(
        [memory_schema, provenance_schema]
    )
    assert await tm.get_tenant_internal(tenant_id) is None
    deployed_after = set(
        tm.get_backend().schema_manager.list_deployed_document_types(
            raise_on_failure=True
        )
    )
    assert deployed_after & {memory_schema, provenance_schema} == set()


_OPERATION = contextvars.ContextVar("operation", default="tenant operation")


async def _labelled(label: str, operation):
    """Run ``operation`` with ``label`` as the operation the tenant lease
    order records for it."""
    _OPERATION.set(label)
    return await operation


def _arriving_together(
    monkeypatch, parties: int, order: list, first: str | None = None
) -> None:
    """Hold every create or delete at its tenant lease until ``parties`` of
    them have arrived, so all are in flight before any takes the tenant.
    ``order`` receives each one's label in the order they took it. With
    ``first``, the others start taking the lease only once the operation
    so labelled holds it."""
    barrier = threading.Barrier(parties, timeout=120)
    first_holds = threading.Event()
    real_lease = tm._tenant_operation_lease

    def arriving(store, tenant_id):
        lease = real_lease(store, tenant_id)
        acquire = lease.acquire

        def acquire_together():
            barrier.wait()
            label = _OPERATION.get()
            if first is not None and label != first:
                assert first_holds.wait(120), f"{first} never took the tenant"
            acquired = acquire()
            order.append(label)
            if label == first:
                first_holds.set()
            return acquired

        lease.acquire = acquire_together
        return lease

    monkeypatch.setattr(tm, "_tenant_operation_lease", arriving)


@pytest.mark.asyncio
async def test_concurrent_deletes_of_one_tenant_both_complete(
    wired_tenant_manager, vespa_instance, cluster_events, monkeypatch
):
    """Two requests deleting the same tenant are in flight together and take
    the tenant one after the other: exactly one drops the schemas, and the
    other, finding the tenant it was asked to delete already gone, reports an
    empty drop rather than a 500 or a 404 for a delete whose effect is
    already durable."""
    tenant_id = _unique_tenant()
    base_url = vespa_instance["base_url"]
    memory_schema, provenance_schema = _schema_names(tenant_id)

    await _create_tenant_with_memory(tenant_id, base_url)

    from cogniverse_vespa.vespa_schema_manager import VespaSchemaManager

    order = []
    _arriving_together(monkeypatch, 2, order)
    calls = []
    real_delete = VespaSchemaManager.delete_tenant_schemas

    def recorded_delete(manager, requested_tenant):
        calls.append(requested_tenant)
        return real_delete(manager, requested_tenant)

    monkeypatch.setattr(VespaSchemaManager, "delete_tenant_schemas", recorded_delete)

    outcomes = await asyncio.gather(
        _labelled("delete-1", tm.delete_tenant_internal(tenant_id)),
        _labelled("delete-2", tm.delete_tenant_internal(tenant_id)),
        return_exceptions=True,
    )

    assert sorted(order) == ["delete-1", "delete-2"]
    assert calls == [tenant_id]
    assert [type(outcome) for outcome in outcomes] == [dict, dict], outcomes
    assert [outcome["status"] for outcome in outcomes] == ["deleted", "deleted"]
    dropped = sorted(
        (sorted(outcome["deleted_schemas"]) for outcome in outcomes),
        key=len,
    )
    assert dropped == [[], sorted([memory_schema, provenance_schema])]
    first, second = (outcomes[["delete-1", "delete-2"].index(label)] for label in order)
    assert first["workers_released"] == [cluster_events.worker_id]
    assert second == {
        "status": "deleted",
        "tenant_full_id": tenant_id,
        "schemas_deleted": 0,
        "deleted_schemas": [],
        "organization_deleted": False,
        "workers_released": [],
    }
    assert _tenant_rows(tm._config_manager.store, tenant_id) == []

    assert await tm.get_tenant_internal(tenant_id) is None
    deployed = set(
        tm.get_backend().schema_manager.list_deployed_document_types(
            raise_on_failure=True
        )
    )
    assert deployed & {memory_schema, provenance_schema} == set()


@pytest.mark.asyncio
async def test_delete_without_a_tenant_record_or_schemas_is_a_404(
    wired_tenant_manager,
):
    tenant_id = _unique_tenant()
    with pytest.raises(HTTPException) as exc:
        await tm.delete_tenant_internal(tenant_id)
    assert exc.value.status_code == 404
    assert exc.value.detail == f"Tenant {tenant_id} not found"
    # Nothing existed, so the id is not left marked deleted.
    assert tenant_is_deleted(tm._config_manager.store, tenant_id) is False


@pytest.mark.asyncio
@pytest.mark.parametrize("bulk", [False, True])
async def test_concurrent_deploy_cannot_restore_a_schema_awaiting_unregistration(
    wired_tenant_manager, vespa_instance, monkeypatch, bulk
):
    from cogniverse_core.registries.schema_registry import SchemaRegistry

    tenant = _unique_tenant()
    await _create_tenant_with_memory(tenant, vespa_instance["base_url"])
    backend = tm.get_backend()
    registry = backend.schema_manager._schema_registry
    peer_registry = SchemaRegistry(tm._config_manager, backend, tm._schema_loader)
    peer = _unique_tenant()
    peer_schema = f"agent_memories_{peer.replace(':', '_')}"
    unregister = registry.unregister_schema
    read = peer_registry._get_all_schemas
    waiting = threading.Event()
    release_delete = threading.Event()
    snapshot_taken = threading.Event()
    release_snapshot = threading.Event()
    order = []
    remaining = set(MEMORY_BASE_SCHEMAS)

    def delayed_unregister(tid, base):
        if tid == tenant and base == "agent_memories":
            waiting.set()
            assert release_delete.wait(60) is True
        unregister(tid, base)
        if tid == tenant:
            remaining.remove(base)
            if remaining == set():
                order.append("unregistered")

    def capture_snapshot():
        rows = read()
        order.append("snapshot")
        snapshot_taken.set()
        assert release_snapshot.wait(60) is True
        return rows

    monkeypatch.setattr(registry, "unregister_schema", delayed_unregister)
    monkeypatch.setattr(peer_registry, "_get_all_schemas", capture_snapshot)
    if bulk:
        monkeypatch.setattr(
            backend.schema_manager,
            "delete_tenant_schemas",
            lambda tid: backend.schema_manager.delete_tenant_schemas_bulk([tid]),
        )
    deletion = asyncio.create_task(tm.delete_tenant_internal(tenant))
    deployment = None
    try:
        assert await asyncio.to_thread(waiting.wait, 60) is True
        deployment = asyncio.create_task(
            asyncio.to_thread(peer_registry.deploy_schema, peer, "agent_memories")
        )
        await asyncio.to_thread(snapshot_taken.wait, 1)
        release_delete.set()
        release_snapshot.set()
        result = await deletion
        assert await deployment == peer_schema
        assert sorted(result["deleted_schemas"]) == sorted(_schema_names(tenant))
        assert order == ["unregistered", "snapshot"]
        assert set(backend.schema_manager.list_deployed_document_types()) & {
            *_schema_names(tenant),
            peer_schema,
        } == {peer_schema}
        assert registry.get_tenant_schemas(tenant) == []
        assert await tm.get_tenant_internal(tenant) is None
    finally:
        release_delete.set()
        release_snapshot.set()
        await asyncio.gather(
            deletion, *([deployment] if deployment else []), return_exceptions=True
        )


def _seed_organization(org_id: str) -> None:
    assert (
        tm.get_backend().create_metadata_document(
            schema="organization_metadata",
            doc_id=org_id,
            fields={
                "org_id": org_id,
                "org_name": "Deletion contract",
                "created_at": 1757000000000,
                "created_by": "tenant-delete-test",
                "status": "active",
            },
        )
        is True
    )


@pytest.mark.asyncio
async def test_organization_child_failure_retains_parent_and_retry_deletes_remaining(
    wired_tenant_manager, vespa_instance, monkeypatch
):
    from cogniverse_vespa.vespa_schema_manager import VespaSchemaManager

    failed_id = _unique_tenant()
    org_id = failed_id.split(":")[0]
    sibling_id = f"{org_id}:sibling"
    await _create_tenant_with_memory(failed_id, vespa_instance["base_url"])
    assert (
        tm.get_backend().create_metadata_document(
            schema="tenant_metadata",
            doc_id=sibling_id,
            fields={
                "tenant_full_id": sibling_id,
                "org_id": org_id,
                "tenant_name": "sibling",
                "created_at": 1757000000000,
                "created_by": "tenant-delete-test",
                "status": "active",
                "schemas_deployed": [],
            },
        )
        is True
    )
    real_deploy = VespaSchemaManager._deploy_package
    with socket.socket() as unavailable:
        unavailable.bind(("127.0.0.1", 0))

        def refuse_schema_drop(manager, package, **kwargs):
            isolated_manager = copy.copy(manager)
            isolated_manager.backend_port = unavailable.getsockname()[1]
            return real_deploy(isolated_manager, package, **kwargs)

        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=tm.app), base_url="http://tenant-test"
        ) as client:
            with monkeypatch.context() as patch:
                patch.setattr(VespaSchemaManager, "_deploy_package", refuse_schema_drop)
                response = await client.delete(f"/admin/organizations/{org_id}")
            assert response.status_code == 503
            assert response.json() == {
                "detail": {
                    "message": f"Organization {org_id} deletion incomplete; retry the delete",
                    "org_id": org_id,
                    "deleted_tenant_ids": [sibling_id],
                    "failed_tenant_ids": [failed_id],
                }
            }
            assert (await tm.get_organization_internal(org_id)).org_id == org_id
            assert (await tm.get_tenant_internal(failed_id)).tenant_full_id == failed_id
            assert await tm.get_tenant_internal(sibling_id) is None
            _assert_memories_readable(
                vespa_instance["base_url"], _schema_names(failed_id)[0]
            )
            retried = await client.delete(f"/admin/organizations/{org_id}")
            assert retried.status_code == 200
            assert retried.json() == {
                "status": "deleted",
                "org_id": org_id,
                "tenants_deleted": 1,
                "deleted_tenant_ids": [failed_id],
            }
    assert await tm.get_tenant_internal(failed_id) is None
    assert await tm.get_organization_internal(org_id) is None


@pytest.mark.asyncio
async def test_overlapping_organization_deletes_retain_parent_on_child_failure(
    wired_tenant_manager, vespa_instance, monkeypatch
):
    from cogniverse_vespa.vespa_schema_manager import VespaSchemaManager

    tenant_id = _unique_tenant()
    org_id = tenant_id.split(":")[0]
    await _create_tenant_with_memory(tenant_id, vespa_instance["base_url"])
    real_delete = VespaSchemaManager.delete_tenant_schemas
    real_deploy = VespaSchemaManager._deploy_package
    order = []
    _arriving_together(monkeypatch, 2, order)
    calls = []
    with socket.socket() as unavailable:
        unavailable.bind(("127.0.0.1", 0))

        def interleave(manager, requested_tenant):
            calls.append(requested_tenant)
            return real_delete(manager, requested_tenant)

        def refuse_schema_drop(manager, package, **kwargs):
            isolated_manager = copy.copy(manager)
            isolated_manager.backend_port = unavailable.getsockname()[1]
            return real_deploy(isolated_manager, package, **kwargs)

        monkeypatch.setattr(VespaSchemaManager, "delete_tenant_schemas", interleave)
        monkeypatch.setattr(VespaSchemaManager, "_deploy_package", refuse_schema_drop)
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=tm.app), base_url="http://tenant-test"
        ) as client:
            responses = await asyncio.gather(
                client.delete(f"/admin/organizations/{org_id}"),
                client.delete(f"/admin/organizations/{org_id}"),
            )
    assert order == ["tenant operation", "tenant operation"]
    assert calls == [tenant_id, tenant_id]
    assert [response.status_code for response in responses] == [503, 503]
    assert [response.json() for response in responses] == [
        {
            "detail": {
                "message": f"Organization {org_id} deletion incomplete; retry the delete",
                "org_id": org_id,
                "deleted_tenant_ids": [],
                "failed_tenant_ids": [tenant_id],
            }
        }
    ] * 2
    assert (await tm.get_organization_internal(org_id)).org_id == org_id
    assert (await tm.get_tenant_internal(tenant_id)).tenant_full_id == tenant_id
    _assert_memories_readable(vespa_instance["base_url"], _schema_names(tenant_id)[0])


@pytest.mark.asyncio
async def test_organization_delete_refusal_retains_parent_until_confirmed(
    wired_tenant_manager, vespa_instance, monkeypatch
):
    org_id = f"orgdel{uuid.uuid4().hex[:8]}"
    _seed_organization(org_id)
    refused = []

    class Handler(BaseHTTPRequestHandler):
        def do_DELETE(self):
            refused.append(self.path)
            body = json.dumps({"message": "injected delete refusal"}).encode()
            self.send_response(404)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            response = requests.get(vespa_instance["base_url"] + self.path, timeout=15)
            self.send_response(response.status_code)
            self.send_header("Content-Length", str(len(response.content)))
            self.end_headers()
            self.wfile.write(response.content)

        def do_POST(self):
            response = requests.post(
                vespa_instance["base_url"] + self.path,
                data=self.rfile.read(int(self.headers.get("Content-Length", "0"))),
                headers={"Content-Type": "application/json"},
                timeout=15,
            )
            self.send_response(response.status_code)
            self.send_header("Content-Length", str(len(response.content)))
            self.end_headers()
            self.wfile.write(response.content)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    backend = tm.get_backend()
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=tm.app), base_url="http://tenant-test"
        ) as client:
            with monkeypatch.context() as patch:
                patch.setattr(
                    backend,
                    "_metadata_app",
                    Vespa(url=f"http://127.0.0.1:{server.server_port}"),
                )
                response = await client.delete(f"/admin/organizations/{org_id}")
            assert response.status_code == 502
            assert response.json() == {
                "detail": f"organization_metadata delete for {org_id} did not confirm; retry the delete"
            }
            assert refused == [
                f"/document/v1/organization_metadata/organization_metadata/docid/{org_id}"
            ]
            assert (await tm.get_organization_internal(org_id)).org_id == org_id
            retried = await client.delete(f"/admin/organizations/{org_id}")
            assert retried.status_code == 200
            assert retried.json() == {
                "status": "deleted",
                "org_id": org_id,
                "tenants_deleted": 0,
                "deleted_tenant_ids": [],
            }
            assert await tm.get_organization_internal(org_id) is None
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def _deployed_for(tenant_id: str) -> list[str]:
    """The tenant's schemas Vespa serves right now."""
    suffix = "_" + tenant_id.replace(":", "_")
    return sorted(
        name
        for name in tm.get_backend().schema_manager.list_deployed_document_types(
            raise_on_failure=True
        )
        if name.endswith(suffix)
    )


def _deleted_message(tenant_id: str) -> str:
    return (
        f"Tenant '{tenant_id}' has been deleted; its schemas and memories are "
        "not written until the tenant is created again"
    )


@pytest.mark.asyncio
async def test_a_deleted_tenants_schemas_are_never_deployed_again_until_it_is_recreated(
    wired_tenant_manager, vespa_instance, cluster_events
):
    tenant_id = _unique_tenant()
    await _create_tenant_with_memory(tenant_id, vespa_instance["base_url"])

    result = await tm.delete_tenant_internal(tenant_id)

    assert result["workers_released"] == [cluster_events.worker_id]
    assert sorted(result["deleted_schemas"]) == sorted(_schema_names(tenant_id))
    store = tm._config_manager.store
    assert tenant_is_deleted(store, tenant_id) is True
    backend = BackendRegistry.get_instance().get_ingestion_backend(
        "vespa",
        tenant_id=tenant_id,
        config_manager=tm._config_manager,
        schema_loader=tm._schema_loader,
    )
    # A write's first feed builds the ingestion client, which deploys the
    # schema it feeds when missing: refused for a deleted tenant.
    with pytest.raises(TenantDeletedError) as caught:
        backend.prepare_ingestion("agent_memories")
    assert str(caught.value) == _deleted_message(tenant_id)
    assert _deployed_for(tenant_id) == []

    recreated = await tm.create_tenant(
        CreateTenantRequest(
            tenant_id=tenant_id,
            created_by="memory-orphan-test",
            base_schemas=["provenance"],
        )
    )
    try:
        assert recreated.schemas_deployed == ["provenance"]
        assert tenant_is_deleted(store, tenant_id) is False
        assert _deployed_for(tenant_id) == [_schema_names(tenant_id)[1]]
    finally:
        await tm.delete_tenant_internal(tenant_id)


class _WarmMemory:
    """Stands in for a warm tenant's Mem0 client: a deleted tenant's write is
    refused before Mem0 is reached, so any call here fails the test."""

    def __getattr__(self, name):
        raise AssertionError(f"Mem0 reached for a deleted tenant: {name}")


def _peer_worker(
    redis_url, channel, vespa_port, tenant_id, ready, release, report
) -> None:
    """Another runtime worker process: a warm manager for the tenant, one of
    its memory writes running and one queued behind it."""
    import asyncio
    import threading

    from cogniverse_agents.background_memory_writes import (
        get_background_memory_writer,
    )
    from cogniverse_core.common.tenant_utils import TenantDeletedError
    from cogniverse_core.memory.manager import Mem0MemoryManager
    from cogniverse_core.registries.backend_registry import BackendRegistry
    from cogniverse_core.schemas.filesystem_loader import FilesystemSchemaLoader
    from cogniverse_foundation.config.manager import ConfigManager
    from cogniverse_runtime.admin import tenant_manager
    from cogniverse_runtime.cluster_events import ClusterEvents
    from cogniverse_vespa.config.config_store import VespaConfigStore

    async def run():
        store = VespaConfigStore(
            backend_url="http://localhost", backend_port=vespa_port
        )
        manager = Mem0MemoryManager(tenant_id)
        manager._provenance_lease_store = store
        manager.memory = _WarmMemory()
        events = ClusterEvents(
            redis_url,
            "worker-b",
            {"tenant_deleted": tenant_manager.release_deleted_tenant},
            channel=channel,
        )
        await events.start()
        writer = get_background_memory_writer()
        running = threading.Event()
        outcomes = {"queued_ran": False}

        def running_write():
            running.set()
            release.wait(300)
            try:
                manager.add_memory("written after the delete", tenant_id, "agent")
                outcomes["running"] = "written"
            except TenantDeletedError as exc:
                outcomes["running"] = f"refused: {exc}"

        def queued_write():
            outcomes["queued_ran"] = True

        writer.submit(running_write, tenant_id=tenant_id, agent_name="running")
        writer.submit(
            lambda: release.wait(300), tenant_id="other:other", agent_name="x"
        )
        writer.submit(queued_write, tenant_id=tenant_id, agent_name="queued")
        assert running.wait(30)
        ready.set()
        await asyncio.to_thread(release.wait, 300)
        outcomes["drained"] = await writer.drain(60)
        outcomes["manager_held"] = (
            Mem0MemoryManager._instances.get(tenant_id) is not None
        )
        backend = BackendRegistry.get_instance().get_ingestion_backend(
            "vespa",
            tenant_id=tenant_id,
            config_manager=ConfigManager(store=store),
            schema_loader=FilesystemSchemaLoader("configs/schemas"),
        )
        try:
            backend.prepare_ingestion("agent_memories")
            outcomes["new_write"] = "deployed"
        except TenantDeletedError as exc:
            outcomes["new_write"] = f"refused: {exc}"
        await events.close()
        report.put(outcomes)

    asyncio.run(run())


@pytest.mark.asyncio
async def test_a_delete_on_one_process_refuses_another_processs_queued_and_new_writes(
    wired_tenant_manager, vespa_instance, cluster_events, workflow_state_redis_url
):
    """Worker B holds the tenant warm, with a memory write running and one
    queued. The delete served by this process reaches B before anything is
    dropped: the queued write never runs, the running one is refused when it
    writes, and B's first-feed deploy for the tenant is refused — nothing of
    the tenant comes back."""
    tenant_id = _unique_tenant()
    await _create_tenant_with_memory(tenant_id, vespa_instance["base_url"])
    context = multiprocessing.get_context("spawn")
    ready, release, report = context.Event(), context.Event(), context.Queue()
    peer = context.Process(
        target=_peer_worker,
        args=(
            workflow_state_redis_url,
            cluster_events.channel,
            vespa_instance["http_port"],
            tenant_id,
            ready,
            release,
            report,
        ),
    )
    peer.start()
    try:
        assert await asyncio.to_thread(ready.wait, 120) is True
        result = await tm.delete_tenant_internal(tenant_id)
        release.set()
        outcomes = await asyncio.to_thread(report.get, True, 300)
        await asyncio.to_thread(peer.join, 60)
    finally:
        release.set()
        if peer.is_alive():
            peer.kill()

    assert result["workers_released"] == sorted([cluster_events.worker_id, "worker-b"])
    assert outcomes == {
        "queued_ran": False,
        "running": f"refused: {_deleted_message(tenant_id)}",
        "drained": True,
        "manager_held": False,
        "new_write": f"refused: {_deleted_message(tenant_id)}",
    }
    assert peer.exitcode == 0
    assert _deployed_for(tenant_id) == []
    assert await tm.get_tenant_internal(tenant_id) is None


@pytest.mark.asyncio
async def test_a_delete_whose_marker_cannot_be_written_changes_nothing(
    wired_tenant_manager, vespa_instance, monkeypatch, caplog
):
    caplog.set_level(logging.ERROR, logger="cogniverse_runtime.http_errors")
    from cogniverse_foundation.caching import TenantLRUCache, register_tenant_cache
    from cogniverse_sdk.interfaces.config_store import ConfigStoreUnavailableError

    tenant_id = _unique_tenant()
    await _create_tenant_with_memory(tenant_id, vespa_instance["base_url"])
    held = register_tenant_cache(TenantLRUCache(capacity=4))
    held.set(tenant_id, "gateway-agent")
    store = tm._config_manager.store

    def unavailable(*args, **kwargs):
        raise ConfigStoreUnavailableError("config store did not answer")

    with monkeypatch.context() as patch:
        patch.setattr(store, "put_immutable_config", unavailable)
        with pytest.raises(HTTPException) as caught:
            await tm.delete_tenant_internal(tenant_id)

    assert caught.value.status_code == 503
    assert caught.value.detail == {
        "error": "tenant_delete_marker_unavailable",
        "message": f"Tenant {tenant_id} was not deleted: the deletion marker "
        "store did not answer; retry the delete.",
        "failure": "ConfigStoreUnavailableError",
        "tenant_id": tenant_id,
    }
    assert [
        record.getMessage()
        for record in caplog.records
        if record.name == "cogniverse_runtime.http_errors"
    ] == [
        "tenant_delete_marker_unavailable: ConfigStoreUnavailableError: "
        "config store did not answer"
    ]
    # Nothing was released or dropped: no worker was told.
    assert held.get(tenant_id) == "gateway-agent"
    assert tenant_is_deleted(store, tenant_id) is False
    assert _deployed_for(tenant_id) == sorted(_schema_names(tenant_id))
    assert (await tm.get_tenant_internal(tenant_id)).tenant_full_id == tenant_id

    await tm.delete_tenant_internal(tenant_id)
    assert _deployed_for(tenant_id) == []


@pytest.mark.asyncio
async def test_a_delete_no_worker_could_confirm_keeps_the_tenant_and_refuses_its_writes(
    wired_tenant_manager, vespa_instance, owned_redis, caplog
):
    """With the channel down the delete reports 503, not success: the tenant
    is marked, so every process already refuses its writes, its schemas and
    record stay for the retry, and the retry completes once the channel is
    back."""
    caplog.set_level(logging.ERROR, logger="cogniverse_runtime.http_errors")
    tenant_id = _unique_tenant()
    await _create_tenant_with_memory(tenant_id, vespa_instance["base_url"])
    events = ClusterEvents(
        owned_redis["url"],
        "worker-a",
        {"tenant_deleted": tm.release_deleted_tenant},
        channel=f"cogniverse:test-events:{uuid.uuid4().hex[:8]}",
        redis_timeout_s=2,
    )
    await events.start()
    tm.set_cluster_events(events)
    subprocess.run(
        ["docker", "pause", owned_redis["name"]],
        check=True,
        capture_output=True,
        timeout=30,
    )
    try:
        with pytest.raises(HTTPException) as caught:
            await tm.delete_tenant_internal(tenant_id)
    finally:
        subprocess.run(
            ["docker", "unpause", owned_redis["name"]],
            check=True,
            capture_output=True,
            timeout=30,
        )

    assert caught.value.status_code == 503
    assert caught.value.detail == {
        "error": "tenant_delete_incomplete",
        "message": f"Tenant {tenant_id} is marked deleted and its writes are "
        "refused, but not every runtime worker released it; retry the delete.",
        "failure": "ClusterEventUnavailable",
        "tenant_id": tenant_id,
    }
    [logged] = [
        record.getMessage()
        for record in caplog.records
        if record.name == "cogniverse_runtime.http_errors"
    ]
    assert logged.startswith(
        "tenant_delete_incomplete: ClusterEventUnavailable: cluster events: "
        "cannot publish 'tenant_deleted': "
    ), logged
    store = tm._config_manager.store
    assert tenant_is_deleted(store, tenant_id) is True
    assert _deployed_for(tenant_id) == sorted(_schema_names(tenant_id))
    assert (await tm.get_tenant_internal(tenant_id)).tenant_full_id == tenant_id
    backend = BackendRegistry.get_instance().get_ingestion_backend(
        "vespa",
        tenant_id=tenant_id,
        config_manager=tm._config_manager,
        schema_loader=tm._schema_loader,
    )
    with pytest.raises(TenantDeletedError):
        backend.schema_registry.deploy_schema(
            tenant_id=tenant_id, base_schema_name="agent_memories", force=True
        )

    try:
        result = await tm.delete_tenant_internal(tenant_id)
    finally:
        await events.close()
    assert result["workers_released"] == ["worker-a"]
    assert sorted(result["deleted_schemas"]) == sorted(_schema_names(tenant_id))
    assert _deployed_for(tenant_id) == []
    assert await tm.get_tenant_internal(tenant_id) is None


@pytest.mark.asyncio
async def test_a_delete_landing_after_a_deploy_decided_stops_it_under_the_lease(
    wired_tenant_manager, monkeypatch
):
    """A delete on another process marks the tenant after this deploy passed
    its first check: the re-check under the deploy lease, before activation,
    refuses it, and the schema never appears."""
    from cogniverse_core.common.tenant_utils import mark_tenant_deleted

    tenant_id = _unique_tenant()
    await tm.create_tenant(
        CreateTenantRequest(
            tenant_id=tenant_id,
            created_by="memory-orphan-test",
            base_schemas=["provenance"],
        )
    )
    provenance_schema = _schema_names(tenant_id)[1]
    backend = BackendRegistry.get_instance().get_ingestion_backend(
        "vespa",
        tenant_id=tenant_id,
        config_manager=tm._config_manager,
        schema_loader=tm._schema_loader,
    )
    registry = backend.schema_registry
    confirm = registry.confirm_decided_revisions
    confirmed = []

    def delete_lands_first(definitions):
        mark_tenant_deleted(tm._config_manager.store, tenant_id)
        confirmed.append(sorted(definition["name"] for definition in definitions))
        return confirm(definitions)

    monkeypatch.setattr(registry, "confirm_decided_revisions", delete_lands_first)
    try:
        with pytest.raises(TenantDeletedError) as caught:
            await asyncio.to_thread(
                registry.deploy_schema,
                tenant_id=tenant_id,
                base_schema_name="agent_memories",
            )
        assert str(caught.value) == _deleted_message(tenant_id)
        assert confirmed == [[_schema_names(tenant_id)[0]]]
        assert _deployed_for(tenant_id) == [provenance_schema]
    finally:
        monkeypatch.undo()
        result = await tm.delete_tenant_internal(tenant_id)
    assert result["deleted_schemas"] == [provenance_schema]
    assert _deployed_for(tenant_id) == []


@pytest.mark.asyncio
async def test_a_route_reaching_a_deleted_tenant_answers_410_naming_it(
    wired_tenant_manager, monkeypatch
):
    """Concurrent wiki searches for a tenant deleted through the real delete
    path reach the wiki schema's first deploy, which refuses it: each answers
    the typed 410 the admin routes answer, and no wiki schema appears."""
    from types import SimpleNamespace

    from fastapi import FastAPI

    from cogniverse_runtime.main import (
        build_wiki_manager_factory,
        register_tenant_deleted_handler,
    )
    from cogniverse_runtime.routers import wiki

    tenant_id = _unique_tenant()
    await tm.create_tenant(
        CreateTenantRequest(
            tenant_id=tenant_id,
            created_by="memory-orphan-test",
            base_schemas=["provenance"],
        )
    )
    await tm.delete_tenant_internal(tenant_id)
    backend = BackendRegistry.get_instance().get_ingestion_backend(
        "vespa",
        tenant_id=tenant_id,
        config_manager=tm._config_manager,
        schema_loader=tm._schema_loader,
    )
    refused_before_any_manager = SimpleNamespace(
        get_llm_config=lambda: pytest.fail("a refused deploy builds no manager")
    )
    monkeypatch.setattr(
        wiki,
        "_wiki_manager_factory",
        build_wiki_manager_factory(
            lambda: backend, refused_before_any_manager, tm._config_manager
        ),
    )
    app = FastAPI()
    register_tenant_deleted_handler(app)
    app.include_router(wiki.router, prefix="/wiki")

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://runtime"
    ) as client:
        responses = await asyncio.gather(
            *(
                client.post(
                    "/wiki/search", json={"query": "lifting", "tenant_id": tenant_id}
                )
                for _ in range(4)
            )
        )

    refused = (
        410,
        {
            "detail": {
                "error": "tenant_deleted",
                "message": _deleted_message(tenant_id) + ".",
                "failure": "TenantDeletedError",
                "tenant_id": tenant_id,
            }
        },
    )
    assert [(r.status_code, r.json()) for r in responses] == [refused] * 4
    assert _deployed_for(tenant_id) == []


def _counting_release(released: list):
    """The ``tenant_deleted`` handler every worker runs, recording each tenant
    this worker released."""

    def release(payload):
        result = tm.release_deleted_tenant(payload)
        released.append(payload["tenant_id"])
        return result

    return release


def _docker(*args: str) -> None:
    subprocess.run(["docker", *args], check=True, capture_output=True, timeout=30)


async def _await_subscribers(redis_url: str, channel: str, count: int) -> None:
    """Wait until ``count`` workers are subscribed to ``channel``."""
    from redis.asyncio import Redis

    client = Redis.from_url(redis_url, decode_responses=True)
    try:
        deadline = time.monotonic() + 60
        while True:
            [(_, subscribed)] = await client.pubsub_numsub(channel)
            if subscribed == count:
                return
            assert time.monotonic() < deadline, f"{subscribed} of {count} subscribed"
            await asyncio.sleep(0.2)
    finally:
        await client.aclose()


def _provenance_status(base_url: str, tenant_id: str) -> int:
    """The HTTP status of reading the provenance document the tenant's first
    incarnation fed."""
    schema = _schema_names(tenant_id)[1]
    return (
        Vespa(url=base_url)
        .get_data(schema=schema, namespace=schema, data_id="provenance-memory-1")
        .status_code
    )


@pytest.mark.asyncio
async def test_a_create_finishes_an_incomplete_delete_and_answers_503_until_it_can(
    wired_tenant_manager, vespa_instance, owned_redis, caplog
):
    """A delete whose broadcast failed leaves the tenant marked, its record
    and schemas in place. A create of that tenant finishes the delete first.
    While the broadcast still fails, the create answers a typed 503 naming
    the incomplete delete and changes nothing. Once the channel is back, the
    create releases the tenant on every worker, drops its schemas and their
    documents, and creates the tenant afresh with no marker left."""
    from cogniverse_foundation.caching import TenantLRUCache, register_tenant_cache

    caplog.set_level(logging.ERROR, logger="cogniverse_runtime.http_errors")
    tenant_id = _unique_tenant()
    base_url = vespa_instance["base_url"]
    memory_schema, provenance_schema = _schema_names(tenant_id)
    await _create_tenant_with_memory(tenant_id, base_url)
    released = []
    events = ClusterEvents(
        owned_redis["url"],
        "worker-a",
        {"tenant_deleted": _counting_release(released)},
        channel=f"cogniverse:test-events:{uuid.uuid4().hex[:8]}",
        redis_timeout_s=2,
    )
    await events.start()
    tm.set_cluster_events(events)
    held = register_tenant_cache(TenantLRUCache(capacity=4))
    held.set(tenant_id, "gateway-agent")
    store = tm._config_manager.store
    request = CreateTenantRequest(
        tenant_id=tenant_id, created_by="recreate-test", base_schemas=["provenance"]
    )
    try:
        _docker("pause", owned_redis["name"])
        try:
            with pytest.raises(HTTPException) as incomplete:
                await tm.delete_tenant_internal(tenant_id)
            caplog.clear()
            with pytest.raises(HTTPException) as caught:
                await tm.create_tenant(request)
        finally:
            _docker("unpause", owned_redis["name"])

        assert (incomplete.value.status_code, incomplete.value.detail["error"]) == (
            503,
            "tenant_delete_incomplete",
        )
        assert caught.value.status_code == 503
        from cogniverse_core.common.tenant_utils import tenant_delete_pending

        assert caught.value.detail == {
            "error": "tenant_delete_incomplete",
            "message": f"Tenant {tenant_id} was not created: its earlier delete "
            "is incomplete and could not be finished, so it stays marked "
            "deleted; retry the create or the delete.",
            "failure": "ClusterEventUnavailable",
            "tenant_id": tenant_id,
        }
        [logged] = [
            record.getMessage()
            for record in caplog.records
            if record.name == "cogniverse_runtime.http_errors"
        ]
        assert logged.startswith(
            "tenant_delete_incomplete: ClusterEventUnavailable: cluster events: "
            "cannot publish 'tenant_deleted': "
        ), logged
        assert released == []
        assert held.get(tenant_id) == "gateway-agent"
        assert tenant_delete_pending(store, tenant_id) is True
        assert _deployed_for(tenant_id) == sorted([memory_schema, provenance_schema])
        retained = await tm.get_tenant_internal(tenant_id)
        assert retained.created_by == "memory-orphan-test"
        _assert_memories_readable(base_url, memory_schema)
        assert _provenance_status(base_url, tenant_id) == 200

        await _await_subscribers(owned_redis["url"], events.channel, 1)
        created = await tm.create_tenant(request)

        assert (
            created.tenant_full_id,
            created.created_by,
            created.schemas_deployed,
        ) == (tenant_id, "recreate-test", ["provenance"])
        assert released == [tenant_id]
        assert held.get(tenant_id) is None
        assert tenant_is_deleted(store, tenant_id) is False
        assert tenant_delete_pending(store, tenant_id) is False
        assert _deployed_for(tenant_id) == [provenance_schema]
        assert _provenance_status(base_url, tenant_id) == 404
        assert (await tm.get_tenant_internal(tenant_id)).created_by == "recreate-test"
    finally:
        await tm.delete_tenant_internal(tenant_id)
        await events.close()


@pytest.mark.asyncio
async def test_a_create_after_a_completed_delete_clears_the_marker_without_the_channel(
    wired_tenant_manager, owned_redis
):
    """A completed delete leaves only the marker, and a create clears it
    without reaching the workers again: it succeeds with the channel down."""
    tenant_id = _unique_tenant()
    provenance_schema = _schema_names(tenant_id)[1]
    request = CreateTenantRequest(
        tenant_id=tenant_id,
        created_by="memory-orphan-test",
        base_schemas=["provenance"],
    )
    await tm.create_tenant(request)
    released = []
    events = ClusterEvents(
        owned_redis["url"],
        "worker-a",
        {"tenant_deleted": _counting_release(released)},
        channel=f"cogniverse:test-events:{uuid.uuid4().hex[:8]}",
        redis_timeout_s=2,
    )
    await events.start()
    tm.set_cluster_events(events)
    store = tm._config_manager.store
    try:
        deleted = await tm.delete_tenant_internal(tenant_id)
        assert (deleted["workers_released"], released) == (["worker-a"], [tenant_id])
        assert tenant_is_deleted(store, tenant_id) is True

        _docker("pause", owned_redis["name"])
        try:
            recreated = await tm.create_tenant(
                CreateTenantRequest(
                    tenant_id=tenant_id,
                    created_by="recreate-test",
                    base_schemas=["provenance"],
                )
            )
        finally:
            _docker("unpause", owned_redis["name"])

        assert (recreated.tenant_full_id, recreated.created_by) == (
            tenant_id,
            "recreate-test",
        )
        assert released == [tenant_id]
        assert tenant_is_deleted(store, tenant_id) is False
        assert _deployed_for(tenant_id) == [provenance_schema]
    finally:
        await _await_subscribers(owned_redis["url"], events.channel, 1)
        await tm.delete_tenant_internal(tenant_id)
        await events.close()


def _releasing_peer(redis_url, channel, refuse, ready, done, report) -> None:
    """Another runtime worker process on the channel. While ``refuse`` is set
    it fails every ``tenant_deleted`` event; otherwise it releases the tenant
    as every worker does. Reports each tenant it released."""
    import asyncio

    from cogniverse_runtime.admin import tenant_manager
    from cogniverse_runtime.cluster_events import ClusterEvents

    released = []

    def release(payload):
        if refuse.is_set():
            raise RuntimeError("worker-b could not release the tenant")
        result = tenant_manager.release_deleted_tenant(payload)
        released.append(payload["tenant_id"])
        return result

    async def run():
        events = ClusterEvents(
            redis_url, "worker-b", {"tenant_deleted": release}, channel=channel
        )
        await events.start()
        ready.set()
        await asyncio.to_thread(done.wait, 900)
        await events.close()
        report.put(released)

    asyncio.run(run())


@pytest.mark.asyncio
@pytest.mark.parametrize("first", ["delete", "create-1"])
async def test_two_creates_and_a_delete_retry_of_an_incomplete_delete_leave_one_tenant(
    wired_tenant_manager, vespa_instance, workflow_state_redis_url, monkeypatch, first
):
    """A delete another worker process could not confirm leaves the tenant
    marked, its record and schemas in place. Two creates of the tenant and a
    retry of the delete then arrive together, and ``first`` takes the tenant
    first. Whichever does finishes the delete, so each worker releases the
    tenant exactly once; exactly one create makes the tenant and the other
    finds it; the retry never deletes the tenant made after it arrived; no
    marker is left."""
    from cogniverse_core.common.tenant_utils import tenant_delete_pending
    from cogniverse_runtime.admin.models import Tenant

    tenant_id = _unique_tenant()
    base_url = vespa_instance["base_url"]
    memory_schema, provenance_schema = _schema_names(tenant_id)
    await _create_tenant_with_memory(tenant_id, base_url)
    store = tm._config_manager.store
    channel = f"cogniverse:test-events:{uuid.uuid4().hex[:8]}"
    released_here = []
    events = ClusterEvents(
        workflow_state_redis_url,
        "worker-a",
        {"tenant_deleted": _counting_release(released_here)},
        channel=channel,
    )
    await events.start()
    tm.set_cluster_events(events)
    context = multiprocessing.get_context("spawn")
    refuse, ready, done = context.Event(), context.Event(), context.Event()
    report = context.Queue()
    refuse.set()
    peer = context.Process(
        target=_releasing_peer,
        args=(workflow_state_redis_url, channel, refuse, ready, done, report),
    )
    peer.start()
    try:
        assert await asyncio.to_thread(ready.wait, 120) is True
        with pytest.raises(HTTPException) as incomplete:
            await tm.delete_tenant_internal(tenant_id)
        assert (
            incomplete.value.status_code,
            incomplete.value.detail["error"],
            incomplete.value.detail["failure"],
        ) == (503, "tenant_delete_incomplete", "ClusterEventIncomplete")
        assert tenant_delete_pending(store, tenant_id) is True
        refuse.clear()
        released_here.clear()
        order = []
        _arriving_together(monkeypatch, 3, order, first=first)

        outcomes = await asyncio.gather(
            *(
                _labelled(
                    label,
                    tm.create_tenant(
                        CreateTenantRequest(
                            tenant_id=tenant_id,
                            created_by=label,
                            base_schemas=["provenance"],
                        )
                    ),
                )
                for label in ("create-1", "create-2")
            ),
            _labelled("delete", tm.delete_tenant_internal(tenant_id)),
            return_exceptions=True,
        )
        done.set()
        released_there = await asyncio.to_thread(report.get, True, 120)
        await asyncio.to_thread(peer.join, 60)

        assert sorted(order) == ["create-1", "create-2", "delete"]
        assert order[0] == first
        winner, loser = [label for label in order if label != "delete"]
        made, found = (
            outcomes[["create-1", "create-2"].index(label)] for label in (winner, loser)
        )
        assert type(made) is Tenant, made
        assert (made.tenant_full_id, made.created_by, made.schemas_deployed) == (
            tenant_id,
            winner,
            ["provenance"],
        )
        assert (type(found), found.status_code, found.detail) == (
            HTTPException,
            409,
            f"Tenant {tenant_id} already exists",
        )
        retried = outcomes[2]
        assert type(retried) is dict, retried
        if first == "delete":
            assert {
                **retried,
                "deleted_schemas": sorted(retried["deleted_schemas"]),
            } == {
                "status": "deleted",
                "tenant_full_id": tenant_id,
                "schemas_deleted": 2,
                "deleted_schemas": sorted([memory_schema, provenance_schema]),
                "organization_deleted": True,
                "workers_released": ["worker-a", "worker-b"],
            }
        else:
            assert retried == {
                "status": "deleted",
                "tenant_full_id": tenant_id,
                "schemas_deleted": 0,
                "deleted_schemas": [],
                "organization_deleted": False,
                "workers_released": [],
            }
        assert (released_here, released_there) == ([tenant_id], [tenant_id])
        assert peer.exitcode == 0
        assert tenant_is_deleted(store, tenant_id) is False
        assert tenant_delete_pending(store, tenant_id) is False
        assert (await tm.get_tenant_internal(tenant_id)).created_by == winner
        assert _deployed_for(tenant_id) == [provenance_schema]
        assert _provenance_status(base_url, tenant_id) == 404
    finally:
        done.set()
        refuse.clear()
        if peer.is_alive():
            peer.kill()
        monkeypatch.undo()
        await tm.delete_tenant_internal(tenant_id)
        await events.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("operation", ["create", "delete"])
async def test_a_tenant_operation_another_holds_answers_503_and_changes_nothing(
    wired_tenant_manager, cluster_events, monkeypatch, operation
):
    """Another create or delete of the tenant holds it for the whole wait:
    the request answers a typed 503 and changes nothing."""
    tenant_id = _unique_tenant()
    store = tm._config_manager.store
    if operation == "delete":
        await tm.create_tenant(
            CreateTenantRequest(
                tenant_id=tenant_id,
                created_by="memory-orphan-test",
                base_schemas=["provenance"],
            )
        )
    holder = tm._tenant_operation_lease(store, tenant_id)
    await asyncio.to_thread(holder.acquire)
    monkeypatch.setattr(tm, "TENANT_OPERATION_WAIT_S", 1.0)
    try:
        with pytest.raises(HTTPException) as caught:
            if operation == "create":
                await tm.create_tenant(
                    CreateTenantRequest(
                        tenant_id=tenant_id,
                        created_by="memory-orphan-test",
                        base_schemas=["provenance"],
                    )
                )
            else:
                await tm.delete_tenant_internal(tenant_id)
    finally:
        await asyncio.to_thread(holder.release)

    verb = {"create": "created", "delete": "deleted"}[operation]
    assert caught.value.status_code == 503
    assert caught.value.detail == {
        "error": "tenant_operation_in_progress",
        "message": f"Tenant {tenant_id} was not {verb}: another create or "
        "delete of it is still running; retry.",
        "failure": "LeaseWaitTimeout",
        "tenant_id": tenant_id,
    }
    assert tenant_is_deleted(store, tenant_id) is False
    if operation == "create":
        assert await tm.get_tenant_internal(tenant_id) is None
        assert _deployed_for(tenant_id) == []
    else:
        assert (await tm.get_tenant_internal(tenant_id)).tenant_full_id == tenant_id
        assert _deployed_for(tenant_id) == [_schema_names(tenant_id)[1]]
        await tm.delete_tenant_internal(tenant_id)


@pytest.mark.asyncio
@pytest.mark.parametrize("operation", ["create", "delete"])
async def test_a_tenant_operation_whose_lease_cannot_be_written_changes_nothing(
    wired_tenant_manager, vespa_instance, config_manager, operation, caplog
):
    """The config store refuses the write that takes the tenant for this
    create or delete: the request answers a typed 503 naming the failure's
    type, logs the cause, and changes nothing."""
    from urllib.parse import unquote

    from cogniverse_foundation.config.manager import ConfigManager
    from cogniverse_vespa.config.config_store import VespaConfigStore
    from tests.utils.http_fault_proxy import InterceptFaultProxy

    caplog.set_level(logging.ERROR, logger="cogniverse_runtime.http_errors")
    tenant_id = _unique_tenant()
    provenance_schema = _schema_names(tenant_id)[1]
    request = CreateTenantRequest(
        tenant_id=tenant_id,
        created_by="memory-orphan-test",
        base_schemas=["provenance"],
    )
    if operation == "delete":
        await tm.create_tenant(request)

    def refuse_lease_writes(method, path, _body):
        if method != "GET" and "tenant_operation_lease" in unquote(path):
            return 500, {"message": "injected storage failure"}
        return None

    with InterceptFaultProxy(vespa_instance["base_url"], refuse_lease_writes) as proxy:
        proxied = ConfigManager(
            store=VespaConfigStore(
                backend_url="http://127.0.0.1", backend_port=proxy.port
            )
        )
        # A backend is bound to the store it was built with: drop the ones
        # built over the real store, so the request reads through the proxy.
        BackendRegistry.get_instance().clear_instances()
        tm.set_config_manager(proxied)
        try:
            with pytest.raises(HTTPException) as caught:
                if operation == "create":
                    await tm.create_tenant(request)
                else:
                    await tm.delete_tenant_internal(tenant_id)
        finally:
            BackendRegistry.get_instance().clear_instances()
            tm.set_config_manager(config_manager)
            proxied.store.close()

    verb = {"create": "created", "delete": "deleted"}[operation]
    assert caught.value.status_code == 503
    assert caught.value.detail == {
        "error": "tenant_operation_unavailable",
        "message": f"Tenant {tenant_id} was not {verb}: the config store could "
        "not record the operation's lease; retry.",
        "failure": "VespaError",
        "tenant_id": tenant_id,
    }
    assert [
        record.getMessage()
        for record in caplog.records
        if record.name == "cogniverse_runtime.http_errors"
    ] == ["tenant_operation_unavailable: VespaError: injected storage failure"]
    assert tenant_is_deleted(config_manager.store, tenant_id) is False
    if operation == "create":
        assert await tm.get_tenant_internal(tenant_id) is None
        assert _deployed_for(tenant_id) == []
    else:
        assert (await tm.get_tenant_internal(tenant_id)).tenant_full_id == tenant_id
        assert _deployed_for(tenant_id) == [provenance_schema]
        await tm.delete_tenant_internal(tenant_id)


def _tenant_rows(store, tenant_id: str) -> list[str]:
    """Every config-store row the tenant's delete removes, as service:key:
    its own rows, its schema deployment intents and its provenance write
    lease."""
    from cogniverse_core.memory.manager import PROVENANCE_WRITE_LEASE_SERVICE
    from cogniverse_sdk.interfaces.config_store import ConfigScope

    rows = [
        f"{entry.service}:{entry.config_key}" for entry in store.list_configs(tenant_id)
    ]
    rows += [
        f"schema_deployment_intents:{entry.config_key}"
        for entry in store.list_all_configs(
            scope=ConfigScope.SCHEMA,
            service="schema_deployment_intents",
            config_key_suffix="_" + tenant_id.replace(":", "_"),
        )
        if entry.config_value["registration"]["tenant_id"] == tenant_id
    ]
    if store.get_config(
        "__system__", ConfigScope.SCHEMA, PROVENANCE_WRITE_LEASE_SERVICE, tenant_id
    ):
        rows.append(f"{PROVENANCE_WRITE_LEASE_SERVICE}:{tenant_id}")
    return sorted(rows)


async def _create_tenant_with_state(tenant_id: str, base_url: str) -> list[str]:
    """A tenant with memory schemas and documents, a backend profile, a pin
    quota and a provenance write lease that was taken and released; returns
    its rows."""
    from cogniverse_core.memory.manager import PROVENANCE_WRITE_LEASE_SERVICE
    from cogniverse_core.registries.schema_deploy_lease import SchemaDeployLease
    from cogniverse_foundation.config.unified_config import BackendProfileConfig
    from cogniverse_sdk.interfaces.config_store import ConfigScope

    await _create_tenant_with_memory(tenant_id, base_url)
    store = tm._config_manager.store
    tm._config_manager.add_backend_profile(
        BackendProfileConfig(
            profile_name="state_profile",
            type="video",
            schema_name="video_colpali_smol500_mv_frame",
            embedding_model="TomoroAI/tomoro-colqwen3-embed-4b",
        ),
        tenant_id=tenant_id,
    )
    store.set_config(
        tenant_id, ConfigScope.SYSTEM, "admin_overrides", "pin_quotas", {"quota": 3}
    )
    lease = SchemaDeployLease(
        store,
        service=PROVENANCE_WRITE_LEASE_SERVICE,
        config_key=tenant_id,
        purpose=f"provenance writes for {tenant_id}",
    )
    await asyncio.to_thread(lease.acquire)
    await asyncio.to_thread(lease.release)
    return _tenant_rows(store, tenant_id)


def _expected_rows(tenant_id: str) -> list[str]:
    memory_schema, provenance_schema = _schema_names(tenant_id)
    return sorted(
        [
            "admin_overrides:pin_quotas",
            "backend:backend_config",
            "provenance_write_lease:" + tenant_id,
            "schema_deployment_intents:" + memory_schema,
            "schema_deployment_intents:" + provenance_schema,
            "schema_registry:schema_agent_memories",
            "schema_registry:schema_provenance",
        ]
    )


@pytest.mark.asyncio
async def test_a_delete_removes_every_row_of_the_tenant_but_its_marker(
    wired_tenant_manager, vespa_instance, cluster_events
):
    """Registry tombstones, deployment intents, the backend profile, a pin
    quota and the provenance write lease all go with the tenant. Its
    deletion marker stays, the delete recorded complete, until a create."""
    from cogniverse_core.common.tenant_utils import tenant_delete_pending

    tenant_id = _unique_tenant()
    store = tm._config_manager.store
    assert await _create_tenant_with_state(
        tenant_id, vespa_instance["base_url"]
    ) == _expected_rows(tenant_id)

    result = await tm.delete_tenant_internal(tenant_id)

    assert result["workers_released"] == [cluster_events.worker_id]
    assert sorted(result["deleted_schemas"]) == sorted(_schema_names(tenant_id))
    assert _tenant_rows(store, tenant_id) == []
    assert (
        tenant_is_deleted(store, tenant_id),
        tenant_delete_pending(store, tenant_id),
    ) == (True, False)

    recreated = await tm.create_tenant(
        CreateTenantRequest(
            tenant_id=tenant_id, created_by="recreate-test", base_schemas=["provenance"]
        )
    )
    try:
        assert recreated.schemas_deployed == ["provenance"]
        provenance_schema = _schema_names(tenant_id)[1]
        assert _tenant_rows(store, tenant_id) == sorted(
            [
                "schema_deployment_intents:" + provenance_schema,
                "schema_registry:schema_provenance",
            ]
        )
    finally:
        await tm.delete_tenant_internal(tenant_id)


@pytest.mark.asyncio
@pytest.mark.parametrize("finish", ["retry", "create"])
async def test_tenant_rows_the_delete_cannot_remove_are_removed_by_its_retry_or_a_create(
    wired_tenant_manager, vespa_instance, config_manager, cluster_events, caplog, finish
):
    """The config store refuses to delete the tenant's own rows. The delete
    still answers that the tenant is deleted, logs each row it could not
    remove at ERROR by tenant, and stays pending; its retry, or a create of
    the tenant, removes them and completes it."""
    from urllib.parse import unquote

    from cogniverse_core.common.tenant_utils import tenant_delete_pending
    from cogniverse_foundation.config.manager import ConfigManager
    from cogniverse_vespa.config.config_store import VespaConfigStore
    from tests.utils.http_fault_proxy import InterceptFaultProxy

    tenant_id = _unique_tenant()
    store = config_manager.store
    rows = await _create_tenant_with_state(tenant_id, vespa_instance["base_url"])
    own = [
        row for row in rows if not row.startswith(("schema_deployment", "provenance"))
    ]
    caplog.set_level(logging.ERROR, logger=tm.logger.name)

    def refuse_own_row_deletes(method, path, _body):
        if method == "DELETE" and f"::{tenant_id}:" in unquote(path):
            return 500, {"message": "injected storage failure"}
        return None

    with InterceptFaultProxy(
        vespa_instance["base_url"], refuse_own_row_deletes
    ) as proxy:
        proxied = ConfigManager(
            store=VespaConfigStore(
                backend_url="http://127.0.0.1", backend_port=proxy.port
            )
        )
        BackendRegistry.get_instance().clear_instances()
        tm.set_config_manager(proxied)
        try:
            result = await tm.delete_tenant_internal(tenant_id)
        finally:
            BackendRegistry.get_instance().clear_instances()
            tm.set_config_manager(config_manager)
            proxied.store.close()

    assert result["status"] == "deleted"
    assert result["workers_released"] == [cluster_events.worker_id]
    assert sorted(result["deleted_schemas"]) == sorted(_schema_names(tenant_id))
    logged = sorted(
        record.getMessage()
        for record in caplog.records
        if record.name == tm.logger.name and record.levelno == logging.ERROR
    )
    assert [message.split(" (", 1)[0] for message in logged] == [
        f"Cannot delete {row} of deleted tenant {tenant_id}" for row in sorted(own)
    ]
    assert all(
        message.endswith(
            "; the delete stays pending and its retry, or the next create of the "
            "tenant, deletes it"
        )
        for message in logged
    ), logged
    assert _tenant_rows(store, tenant_id) == sorted(own)
    assert tenant_delete_pending(store, tenant_id) is True
    assert await tm.get_tenant_internal(tenant_id) is None

    caplog.clear()
    if finish == "retry":
        retried = await tm.delete_tenant_internal(tenant_id)
        assert retried == {
            "status": "deleted",
            "tenant_full_id": tenant_id,
            "schemas_deleted": 0,
            "deleted_schemas": [],
            "organization_deleted": False,
            "workers_released": [cluster_events.worker_id],
        }
        assert _tenant_rows(store, tenant_id) == []
        assert (
            tenant_is_deleted(store, tenant_id),
            tenant_delete_pending(store, tenant_id),
        ) == (True, False)
    else:
        created = await tm.create_tenant(
            CreateTenantRequest(
                tenant_id=tenant_id,
                created_by="recreate-test",
                base_schemas=["provenance"],
            )
        )
        try:
            assert created.created_by == "recreate-test"
            provenance_schema = _schema_names(tenant_id)[1]
            assert _tenant_rows(store, tenant_id) == sorted(
                [
                    "schema_deployment_intents:" + provenance_schema,
                    "schema_registry:schema_provenance",
                ]
            )
            assert tenant_is_deleted(store, tenant_id) is False
        finally:
            await tm.delete_tenant_internal(tenant_id)
    assert [
        record.getMessage()
        for record in caplog.records
        if record.name == tm.logger.name and record.levelno == logging.ERROR
    ] == []


def _deployer_holding_the_lease(
    vespa_port, tenant_id, take, held, read_now, read_done, report
) -> None:
    """Another runtime process deploying: once ``take`` is set it takes the
    deployment lease the way a deploy does and reports its holder, and once
    ``read_now`` is set it reads, inside the lease, what a package build
    reads of the tenant: its registry rows, the schemas the registry reports
    registered and its deployment intents."""
    from cogniverse_core.registries.schema_deployment_intents import (
        SchemaDeploymentIntents,
    )
    from cogniverse_core.schemas.filesystem_loader import FilesystemSchemaLoader
    from cogniverse_foundation.config.manager import ConfigManager
    from cogniverse_runtime.admin import tenant_manager
    from cogniverse_sdk.interfaces.config_store import ConfigScope
    from cogniverse_vespa.config.config_store import VespaConfigStore

    store = VespaConfigStore(backend_url="http://localhost", backend_port=vespa_port)
    tenant_manager.set_config_manager(ConfigManager(store=store))
    tenant_manager.set_schema_loader(FilesystemSchemaLoader("configs/schemas"))
    with tenant_manager.metadata_backend() as backend:
        schema_manager = backend.schema_manager
        assert take.wait(600) is True
        with schema_manager.deployment_lease() as lease:
            report.put(lease.holder)
            held.set()
            assert read_now.wait(600) is True
            registry_rows = {
                entry.config_key: entry.config_value.get("deleted", False)
                for entry in store.list_configs(
                    tenant_id, scope=ConfigScope.SCHEMA, service="schema_registry"
                )
            }
            registered = sorted(
                info.full_schema_name
                for info in schema_manager._schema_registry._get_all_schemas(
                    strict=True
                )
                if info.tenant_id == tenant_id
            )
            intents = SchemaDeploymentIntents(store).tenant_names(tenant_id)
            report.put((registry_rows, registered, intents))
            read_done.set()


def _state_deletion_meeting(deployer_events):
    """Replace the tenant delete's state deletion with one that, on entry,
    has the deployer take the deployment lease and waits until it holds it.
    Returns the replacement and the list it records its thread in."""
    take, held = deployer_events
    delete_state = tm._delete_tenant_state
    deleting: list[int] = []

    def state_deleted_while_a_deploy_holds_the_lease(*args):
        deleting.append(threading.get_ident())
        take.set()
        assert held.wait(600) is True
        return delete_state(*args)

    return state_deleted_while_a_deploy_holds_the_lease, deleting


@pytest.mark.asyncio
async def test_a_deploy_holding_the_lease_never_reads_a_deleted_tenants_schemas_registered(
    wired_tenant_manager, vespa_instance, cluster_events, monkeypatch
):
    """Another runtime process takes the deployment lease to deploy just as a
    tenant's delete, its schemas dropped and their registry rows tombstoned,
    goes to delete the tenant's rows. Every version of a registry row is a
    document of its own, so a registry read landing between the deletion of
    the tombstone and of the registration under it reads the schema as
    registered and the deploy activates it again. While the deployer holds
    the lease the tenant's rows stay tombstoned and its read finds none of
    the tenant's schemas registered; once it releases the lease the delete
    removes the rows and completes."""
    from cogniverse_core.common.tenant_utils import tenant_delete_pending
    from cogniverse_core.registries.schema_deploy_lease import SchemaDeployLease

    tenant_id = _unique_tenant()
    store = tm._config_manager.store
    await _create_bare_tenant(tenant_id)
    provenance_schema = _schema_names(tenant_id)[1]
    context = multiprocessing.get_context("spawn")
    report = context.Queue()
    take, held, read_now, read_done = (context.Event() for _ in range(4))
    deployer = context.Process(
        target=_deployer_holding_the_lease,
        args=(
            vespa_instance["http_port"],
            tenant_id,
            take,
            held,
            read_now,
            read_done,
            report,
        ),
    )
    meeting, deleting = _state_deletion_meeting((take, held))
    acquire = SchemaDeployLease.acquire
    delete_data = store.vespa_app.delete_data

    def acquiring(self):
        # The delete waits for the lease the deployer holds: the deployer reads.
        if deleting and threading.get_ident() == deleting[0]:
            read_now.set()
        return acquire(self)

    def deleting_a_version(*, schema, data_id, **kwargs):
        deleted = delete_data(schema=schema, data_id=data_id, **kwargs)
        # A registry row version is gone: the deployer reads before the next.
        if (
            deleting
            and threading.get_ident() == deleting[0]
            and ":schema_registry:" in data_id
        ):
            read_now.set()
            assert read_done.wait(600) is True
        return deleted

    monkeypatch.setattr(tm, "_delete_tenant_state", meeting)
    monkeypatch.setattr(SchemaDeployLease, "acquire", acquiring)
    monkeypatch.setattr(store.vespa_app, "delete_data", deleting_a_version)
    deployer.start()
    try:
        result = await tm.delete_tenant_internal(tenant_id)
        await asyncio.to_thread(report.get, True, 600)
        read = await asyncio.to_thread(report.get, True, 600)
        await asyncio.to_thread(deployer.join, 60)
    finally:
        for event in (take, held, read_now, read_done):
            event.set()
        if deployer.is_alive():
            deployer.kill()
        monkeypatch.undo()

    assert deployer.exitcode == 0
    assert read == ({"schema_provenance": True}, [], [provenance_schema])
    assert result["deleted_schemas"] == [provenance_schema]
    assert result["workers_released"] == [cluster_events.worker_id]
    assert _tenant_rows(store, tenant_id) == []
    assert (
        tenant_is_deleted(store, tenant_id),
        tenant_delete_pending(store, tenant_id),
    ) == (True, False)
    assert _deployed_for(tenant_id) == []


@pytest.mark.asyncio
async def test_registry_rows_a_delete_cannot_take_the_lease_for_are_removed_by_its_retry(
    wired_tenant_manager, vespa_instance, cluster_events, caplog, monkeypatch
):
    """Another runtime process holds the deployment lease for the delete's
    whole wait when the delete goes to remove the tenant's registry rows and
    deployment intents. The delete still answers that the tenant is deleted,
    keeps those rows, names each at ERROR by tenant with the wait's timeout,
    and stays pending; once the deployer releases the lease, the delete's
    retry removes them and completes it."""
    from cogniverse_core.common.tenant_utils import tenant_delete_pending
    from cogniverse_core.registries import schema_deploy_lease
    from cogniverse_sdk.interfaces.config_store import ConfigScope

    tenant_id = _unique_tenant()
    store = tm._config_manager.store
    await _create_bare_tenant(tenant_id)
    provenance_schema = _schema_names(tenant_id)[1]
    context = multiprocessing.get_context("spawn")
    report = context.Queue()
    take, held, read_now, read_done = (context.Event() for _ in range(4))
    deployer = context.Process(
        target=_deployer_holding_the_lease,
        args=(
            vespa_instance["http_port"],
            tenant_id,
            take,
            held,
            read_now,
            read_done,
            report,
        ),
    )
    meeting, _ = _state_deletion_meeting((take, held))
    monkeypatch.setattr(tm, "_delete_tenant_state", meeting)
    monkeypatch.setattr(schema_deploy_lease, "DEFAULT_WAIT_SECONDS", 3.0)
    caplog.set_level(logging.ERROR, logger=tm.logger.name)
    deployer.start()
    try:
        result = await tm.delete_tenant_internal(tenant_id)
        holder = await asyncio.to_thread(report.get, True, 600)
        kept = _tenant_rows(store, tenant_id)
        tombstone = store.get_config(
            tenant_id, ConfigScope.SCHEMA, "schema_registry", "schema_provenance"
        )
        pending = tenant_delete_pending(store, tenant_id)
        read_now.set()
        read = await asyncio.to_thread(report.get, True, 600)
        await asyncio.to_thread(deployer.join, 60)
    finally:
        for event in (take, held, read_now, read_done):
            event.set()
        if deployer.is_alive():
            deployer.kill()
        monkeypatch.undo()

    assert deployer.exitcode == 0
    assert result["status"] == "deleted"
    assert result["deleted_schemas"] == [provenance_schema]
    timeout = (
        f"LeaseWaitTimeout: Vespa deployment lease still held by {holder!r} after "
        "3.0s; refusing to replace the application package concurrently with "
        "another deployer"
    )
    retried_by = (
        "; the delete stays pending and its retry, or the next create of the "
        "tenant, deletes it"
    )
    assert sorted(_error_lines(caplog)) == [
        f"Cannot delete schema_registry:schema_provenance of deleted tenant "
        f"{tenant_id} ({timeout}){retried_by}",
        f"Cannot delete the schema deployment intents of deleted tenant "
        f"{tenant_id} ({timeout}){retried_by}",
    ]
    assert kept == sorted(
        [
            "schema_deployment_intents:" + provenance_schema,
            "schema_registry:schema_provenance",
        ]
    )
    assert tombstone.config_value["deleted"] is True
    assert pending is True
    assert read == ({"schema_provenance": True}, [], [provenance_schema])

    caplog.clear()
    retried = await tm.delete_tenant_internal(tenant_id)
    assert retried == {
        "status": "deleted",
        "tenant_full_id": tenant_id,
        "schemas_deleted": 0,
        "deleted_schemas": [],
        "organization_deleted": False,
        "workers_released": [cluster_events.worker_id],
    }
    assert _tenant_rows(store, tenant_id) == []
    assert (
        tenant_is_deleted(store, tenant_id),
        tenant_delete_pending(store, tenant_id),
    ) == (True, False)
    assert _error_lines(caplog) == []
    assert _deployed_for(tenant_id) == []


async def _create_tenant_with_tasks(tenant_id: str, store: TaskEventStore):
    """A tenant with a workflow running on this process, an ingestion job
    queued for it, and a workflow that already ended; returns the running
    workflow's queue."""
    from cogniverse_core.events import create_complete_event

    await tm.create_tenant(
        CreateTenantRequest(
            tenant_id=tenant_id, created_by="task-test", base_schemas=["provenance"]
        )
    )
    running = await store.open_task(WORKFLOW, f"wf-{tenant_id}", tenant_id)
    await store.register_queued(f"job-{tenant_id}", tenant_id)
    ended = await store.open_task(WORKFLOW, f"wf-ended-{tenant_id}", tenant_id)
    await ended.finish(
        create_complete_event(f"wf-ended-{tenant_id}", tenant_id, result={})
    )
    return running


async def _cancellations(store: TaskEventStore, tenant_id: str) -> dict:
    """Each of ``_create_tenant_with_tasks``'s tasks: cancelled, and why."""
    reads = {
        task: await store.read(task, count=0)
        for task in (
            f"wf-{tenant_id}",
            f"job-{tenant_id}",
            f"wf-ended-{tenant_id}",
        )
    }
    return {task: (read.cancelled, read.cancel_reason) for task, read in reads.items()}


@pytest.mark.asyncio
async def test_a_delete_cancels_the_tenants_running_and_queued_tasks(
    wired_tenant_manager, task_events, caplog
):
    """The tenant's running workflow and its queued ingestion job are
    cancelled, each with the delete as the reason, and the running one learns
    it on its process's next poll; its ended workflow and another tenant's
    task are left as they are. Nothing of the tenant stays listed active once
    its workflow ends."""
    from cogniverse_core.events import create_complete_event

    tenant_id = _unique_tenant()
    peer = _unique_tenant()
    caplog.set_level(logging.INFO, logger=tm.logger.name)
    running = await _create_tenant_with_tasks(tenant_id, task_events)
    other = await task_events.open_task(WORKFLOW, f"wf-{peer}", peer)
    # This process's poller keeps its tasks leased while the delete runs.
    task_events.start()
    try:
        result = await tm.delete_tenant_internal(tenant_id)
        await task_events.poll_once()
    finally:
        await task_events.close()

    reason = f"tenant {tenant_id} was deleted"
    assert result["status"] == "deleted"
    assert await _cancellations(task_events, tenant_id) == {
        f"wf-{tenant_id}": (True, reason),
        f"job-{tenant_id}": (True, reason),
        f"wf-ended-{tenant_id}": (False, None),
    }
    assert (
        running.cancellation_token.is_cancelled,
        running.cancellation_token.reason,
    ) == (
        True,
        reason,
    )
    assert other.cancellation_token.is_cancelled is False
    assert (await task_events.read(f"wf-{peer}", count=0)).cancelled is False
    assert (
        f"Cancelled the tasks ['job-{tenant_id}', 'wf-{tenant_id}'] of deleted "
        f"tenant {tenant_id}"
    ) in [record.getMessage() for record in caplog.records]
    assert sorted(
        (row["task_id"], row["kind"], row["is_cancelled"])
        for row in await task_events.list_active(tenant_id)
    ) == [(f"job-{tenant_id}", INGESTION, True), (f"wf-{tenant_id}", WORKFLOW, True)]
    await running.finish(create_complete_event(f"wf-{tenant_id}", tenant_id, result={}))
    assert [row["task_id"] for row in await task_events.list_active(tenant_id)] == [
        f"job-{tenant_id}"
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("finish", ["retry", "create"])
async def test_tasks_the_delete_cannot_cancel_are_cancelled_by_its_retry_or_a_create(
    wired_tenant_manager, cluster_events, own_redis, caplog, finish
):
    """The task event store does not answer. The delete still drops the
    tenant and answers that it is deleted, logs at ERROR that its tasks were
    not cancelled, and stays pending; once the store answers, its retry, or a
    create of the tenant, cancels them and completes it."""
    from cogniverse_core.common.tenant_utils import tenant_delete_pending
    from cogniverse_runtime.shared_state import connect_shared_state_redis

    url, pause, resume = own_redis
    redis = await connect_shared_state_redis(url, timeout_seconds=1.0)
    store = _task_event_store(redis, f"test:task-events:{uuid.uuid4().hex}")
    tm.set_task_event_store(store)
    config_store = tm._config_manager.store
    tenant_id = _unique_tenant()
    caplog.set_level(logging.ERROR, logger=tm.logger.name)
    try:
        await _create_tenant_with_tasks(tenant_id, store)
        store.start()
        pause()
        try:
            result = await tm.delete_tenant_internal(tenant_id)
        finally:
            resume()
        logged = [
            record.getMessage()
            for record in caplog.records
            if record.name == tm.logger.name and record.levelno == logging.ERROR
        ]
        uncancelled = await _cancellations(store, tenant_id)
        pending = tenant_delete_pending(config_store, tenant_id)
        caplog.clear()
        if finish == "retry":
            finished = await tm.delete_tenant_internal(tenant_id)
            assert finished == {
                "status": "deleted",
                "tenant_full_id": tenant_id,
                "schemas_deleted": 0,
                "deleted_schemas": [],
                "organization_deleted": False,
                "workers_released": [cluster_events.worker_id],
            }
            assert (
                tenant_is_deleted(config_store, tenant_id),
                tenant_delete_pending(config_store, tenant_id),
            ) == (True, False)
        else:
            created = await tm.create_tenant(
                CreateTenantRequest(
                    tenant_id=tenant_id,
                    created_by="recreate-test",
                    base_schemas=["provenance"],
                )
            )
            assert created.created_by == "recreate-test"
            assert tenant_is_deleted(config_store, tenant_id) is False
        cancelled = await _cancellations(store, tenant_id)
        assert [
            record.getMessage()
            for record in caplog.records
            if record.name == tm.logger.name and record.levelno == logging.ERROR
        ] == []
    finally:
        if finish == "create":
            await tm.delete_tenant_internal(tenant_id)
        await store.close()
        await redis.aclose()

    assert (result["status"], result["deleted_schemas"]) == (
        "deleted",
        [_schema_names(tenant_id)[1]],
    )
    assert [message.split(" (", 1)[0] for message in logged] == [
        f"Cannot cancel the tasks of deleted tenant {tenant_id}"
    ]
    assert logged[0].endswith(
        "; the delete stays pending and its retry, or the next create of the "
        "tenant, cancels them"
    ), logged
    assert pending is True
    assert uncancelled == {
        f"wf-{tenant_id}": (False, None),
        f"job-{tenant_id}": (False, None),
        f"wf-ended-{tenant_id}": (False, None),
    }
    reason = f"tenant {tenant_id} was deleted"
    assert cancelled == {
        f"wf-{tenant_id}": (True, reason),
        f"job-{tenant_id}": (True, reason),
        f"wf-ended-{tenant_id}": (False, None),
    }


def _deleting_peer(
    redis_url, channel, task_prefix, vespa_port, tenant_id, report
) -> None:
    """Another runtime process serving a delete of the tenant."""
    import asyncio

    from cogniverse_core.schemas.filesystem_loader import FilesystemSchemaLoader
    from cogniverse_foundation.config.manager import ConfigManager
    from cogniverse_runtime.admin import tenant_manager
    from cogniverse_runtime.cluster_events import ClusterEvents
    from cogniverse_runtime.shared_state import connect_shared_state_redis
    from cogniverse_vespa.config.config_store import VespaConfigStore

    async def run():
        store = VespaConfigStore(
            backend_url="http://localhost", backend_port=vespa_port
        )
        tenant_manager.set_config_manager(ConfigManager(store=store))
        tenant_manager.set_schema_loader(FilesystemSchemaLoader("configs/schemas"))
        events = ClusterEvents(
            redis_url,
            "worker-peer",
            {"tenant_deleted": tenant_manager.release_deleted_tenant},
            channel=channel,
        )
        await events.start()
        tenant_manager.set_cluster_events(events)
        redis = await connect_shared_state_redis(redis_url)
        tenant_manager.set_task_event_store(_task_event_store(redis, task_prefix))
        tenant_manager.set_annotation_queue(
            AnnotationQueue(redis, key_prefix=f"{task_prefix}:annotations")
        )
        tenant_manager.set_ingestion_redis(redis)
        try:
            report.put(await tenant_manager.delete_tenant_internal(tenant_id))
        finally:
            await events.close()
            await redis.aclose()

    asyncio.run(run())


@pytest.mark.asyncio
async def test_a_deploy_refused_by_a_delete_that_landed_after_its_decision_leaves_no_row(
    wired_tenant_manager,
    vespa_instance,
    cluster_events,
    task_events,
    workflow_state_redis_url,
):
    """A deploy of a new schema journals its intent; then another process
    serves the tenant's whole delete before the deploy takes the deployment
    lease. The delete leaves the deploy's pending schema out of its own
    package; under the lease the deploy is refused, and its retire does not
    write back the journal entry the delete removed, so once both finish
    nothing of the tenant is left but its marker."""
    from cogniverse_core.common.tenant_utils import TenantDeletedError

    tenant_id = _unique_tenant()
    store = tm._config_manager.store
    await tm.create_tenant(
        CreateTenantRequest(
            tenant_id=tenant_id,
            created_by="memory-orphan-test",
            base_schemas=["provenance"],
        )
    )
    backend = BackendRegistry.get_instance().get_ingestion_backend(
        "vespa",
        tenant_id=tenant_id,
        config_manager=tm._config_manager,
        schema_loader=tm._schema_loader,
    )
    # The backend the registry activates through, which may be another
    # tenant's instance sharing the registry.
    activating = backend.schema_registry._backend
    context = multiprocessing.get_context("spawn")
    report = context.Queue()
    deleted = []
    deploy = activating.deploy_schemas

    def delete_lands_first(schema_definitions, *args, **kwargs):
        journaled = _tenant_rows(store, tenant_id)
        peer = context.Process(
            target=_deleting_peer,
            args=(
                workflow_state_redis_url,
                cluster_events.channel,
                task_events._prefix,
                vespa_instance["http_port"],
                tenant_id,
                report,
            ),
        )
        peer.start()
        try:
            deleted.append((journaled, report.get(True, 600)))
            peer.join(60)
        finally:
            if peer.is_alive():
                peer.kill()
        deleted.append(peer.exitcode)
        return deploy(schema_definitions, *args, **kwargs)

    activating.deploy_schemas = delete_lands_first
    try:
        with pytest.raises(TenantDeletedError) as caught:
            await asyncio.to_thread(
                backend.schema_registry.deploy_schema,
                tenant_id=tenant_id,
                base_schema_name="agent_memories",
            )
    finally:
        activating.deploy_schemas = deploy
    [(journaled, result), exitcode] = deleted
    memory_schema, provenance_schema = _schema_names(tenant_id)
    assert exitcode == 0
    assert journaled == sorted(
        [
            "schema_deployment_intents:" + memory_schema,
            "schema_deployment_intents:" + provenance_schema,
            "schema_registry:schema_provenance",
        ]
    )
    assert result["deleted_schemas"] == [provenance_schema]
    assert result["workers_released"] == sorted(
        ["worker-peer", cluster_events.worker_id]
    )
    assert str(caught.value) == _deleted_message(tenant_id)
    assert _tenant_rows(store, tenant_id) == []
    assert _deployed_for(tenant_id) == []


def _drop_schema_in_another_process(vespa_port, tenant_id, base_schema_name, report):
    """Another process (a CLI, a job, another runtime) dropping a tenant
    schema through the backend method the admin profile delete calls."""
    from cogniverse_core.registries.backend_registry import BackendRegistry
    from cogniverse_core.schemas.filesystem_loader import FilesystemSchemaLoader
    from cogniverse_foundation.config.manager import ConfigManager
    from cogniverse_vespa.config.config_store import VespaConfigStore

    store = VespaConfigStore(backend_url="http://localhost", backend_port=vespa_port)
    backend = BackendRegistry.get_instance().get_ingestion_backend(
        "vespa",
        tenant_id=tenant_id,
        config_manager=ConfigManager(store=store),
        schema_loader=FilesystemSchemaLoader("configs/schemas"),
    )
    try:
        report.put(backend.delete_schema(base_schema_name, tenant_id=tenant_id))
    except Exception as exc:
        report.put(f"{type(exc).__name__}: {exc}")


@pytest.mark.asyncio
async def test_a_cached_ingestion_client_redeploys_a_schema_another_process_dropped(
    wired_tenant_manager, vespa_instance
):
    """This process built its ingestion client for a tenant schema, which
    another process then drops. Preparing ingestion again redeploys the
    schema rather than handing back the cached client for a document type
    Vespa no longer has."""
    from cogniverse_sdk.interfaces.config_store import ConfigScope

    tenant_id = _unique_tenant()
    provenance_schema = _schema_names(tenant_id)[1]
    backend = BackendRegistry.get_instance().get_ingestion_backend(
        "vespa",
        tenant_id=tenant_id,
        config_manager=tm._config_manager,
        schema_loader=tm._schema_loader,
    )
    await asyncio.to_thread(backend.prepare_ingestion, "provenance")
    assert _deployed_for(tenant_id) == [provenance_schema]

    context = multiprocessing.get_context("spawn")
    report = context.Queue()
    peer = context.Process(
        target=_drop_schema_in_another_process,
        args=(vespa_instance["http_port"], tenant_id, "provenance", report),
    )
    peer.start()
    dropped = await asyncio.to_thread(report.get, True, 600)
    await asyncio.to_thread(peer.join, 60)
    assert (dropped, peer.exitcode) == ([provenance_schema], 0)
    assert _deployed_for(tenant_id) == []

    await asyncio.to_thread(backend.prepare_ingestion, "provenance")

    try:
        assert _deployed_for(tenant_id) == [provenance_schema]
        stored = tm._config_manager.store.get_config(
            tenant_id, ConfigScope.SCHEMA, "schema_registry", "schema_provenance"
        )
        assert stored.config_value.get("deleted", False) is False
        assert stored.config_value["full_schema_name"] == provenance_schema
    finally:
        await tm.delete_tenant_internal(tenant_id)


def _counting_store_reads(monkeypatch) -> list:
    """Record every config-store read any store in this process answers from
    now on: the backend's schema registry may hold a store of its own."""
    from cogniverse_vespa.config.config_store import VespaConfigStore

    reads = []
    for method in (
        "get_config",
        "list_configs",
        "list_all_configs",
        "get_immutable_config",
    ):
        real = getattr(VespaConfigStore, method)

        def counted(self, *args, _real=real, _method=method, **kwargs):
            reads.append(_method)
            return _real(self, *args, **kwargs)

        monkeypatch.setattr(VespaConfigStore, method, counted)
    return reads


@pytest.mark.asyncio
async def test_a_tenant_metadata_query_reads_the_config_store_once_not_per_query(
    wired_tenant_manager, vespa_instance, monkeypatch
):
    """A tenant-scoped metadata query on a deployed schema answers whether
    the schema is deployed from memory after the first read: five queries in
    a row cost the config store nothing."""
    tenant_id = _unique_tenant()
    await _create_tenant_with_memory(tenant_id, vespa_instance["base_url"])
    backend = BackendRegistry.get_instance().get_ingestion_backend(
        "vespa",
        tenant_id=tenant_id,
        config_manager=tm._config_manager,
        schema_loader=tm._schema_loader,
    )
    try:
        first = await asyncio.to_thread(
            backend.query_metadata_documents, schema="provenance", tenant_id=tenant_id
        )
        assert [row["id"] for row in first] == ["provenance-memory-1"]
        reads = _counting_store_reads(monkeypatch)

        for _ in range(5):
            rows = await asyncio.to_thread(
                backend.query_metadata_documents,
                schema="provenance",
                tenant_id=tenant_id,
            )
            assert [row["id"] for row in rows] == ["provenance-memory-1"]

        assert reads == []
    finally:
        monkeypatch.undo()
        await tm.delete_tenant_internal(tenant_id)


@pytest.mark.asyncio
async def test_a_metadata_query_inside_the_staleness_window_of_a_peer_drop_answers_no_rows(
    wired_tenant_manager, vespa_instance, caplog
):
    """This process last read the tenant's provenance schema as deployed;
    another process then drops it. Within the read's staleness window the
    query still goes to Vespa, which no longer resolves the schema: the
    stored row decides, and the query answers no rows instead of raising
    Vespa's error. The next query skips Vespa altogether."""
    caplog.set_level(logging.INFO, logger="cogniverse_vespa.backend")
    tenant_id = _unique_tenant()
    base_url = vespa_instance["base_url"]
    await _create_tenant_with_memory(tenant_id, base_url)
    provenance_schema = _schema_names(tenant_id)[1]
    backend = BackendRegistry.get_instance().get_ingestion_backend(
        "vespa",
        tenant_id=tenant_id,
        config_manager=tm._config_manager,
        schema_loader=tm._schema_loader,
    )
    try:
        warm = await asyncio.to_thread(
            backend.query_metadata_documents, schema="provenance", tenant_id=tenant_id
        )
        assert [row["id"] for row in warm] == ["provenance-memory-1"]

        context = multiprocessing.get_context("spawn")
        report = context.Queue()
        peer = context.Process(
            target=_drop_schema_in_another_process,
            args=(vespa_instance["http_port"], tenant_id, "provenance", report),
        )
        peer.start()
        dropped = await asyncio.to_thread(report.get, True, 600)
        await asyncio.to_thread(peer.join, 60)
        assert (dropped, peer.exitcode) == ([provenance_schema], 0)
        await asyncio.to_thread(
            _wait_until_source_unresolvable, base_url, provenance_schema
        )
        assert backend._deployed_schema_names(tenant_id, "provenance") is True

        rows = await asyncio.to_thread(
            backend.query_metadata_documents, schema="provenance", tenant_id=tenant_id
        )

        assert rows == []
        assert backend._deployed_schema_names(tenant_id, "provenance") is False
        assert [
            record.getMessage()
            for record in caplog.records
            if record.name == "cogniverse_vespa.backend"
            and "was dropped" in record.getMessage()
        ] == [
            "Tenant-scoped metadata query answered no rows: schema 'provenance' "
            f"of tenant '{tenant_id}' was dropped"
        ]
        again = await asyncio.to_thread(
            backend.query_metadata_documents, schema="provenance", tenant_id=tenant_id
        )
        assert again == []
    finally:
        await tm.delete_tenant_internal(tenant_id)


def _signal_config_proxy(container: str, signal: str) -> list[str]:
    """Stop or resume the config proxy that hands config to the content
    node, so the node lags behind the activated generation."""
    pids = subprocess.run(
        ["docker", "exec", container, "pgrep", "-f", "config.proxy.ProxyServer"],
        capture_output=True,
        text=True,
        timeout=30,
    ).stdout.split()
    for pid in pids:
        subprocess.run(
            ["docker", "exec", container, "kill", f"-{signal}", pid],
            check=True,
            capture_output=True,
            timeout=30,
        )
    return pids


@pytest.mark.asyncio
async def test_a_dropped_schema_redeployed_never_serves_its_previous_documents(
    wired_tenant_manager, vespa_instance
):
    """The content node is slow to take config while a tenant schema with a
    document is dropped. The drop returns only once the node has applied
    the removal, holding the deployment lease meanwhile, so the schema
    deployed again afterwards starts empty: the previous incarnation's
    document is gone. Without that wait a re-add could activate first and
    the node, going straight to the newer generation, keep the document."""
    tenant_id = _unique_tenant()
    base_url = vespa_instance["base_url"]
    provenance_schema = _schema_names(tenant_id)[1]
    await tm.create_tenant(
        CreateTenantRequest(
            tenant_id=tenant_id,
            created_by="memory-orphan-test",
            base_schemas=["provenance"],
        )
    )
    fed = []
    Vespa(url=base_url).feed_iterable(
        [{"id": "provenance-memory-1", "fields": _provenance_fields(tenant_id)}],
        schema=provenance_schema,
        namespace=provenance_schema,
        callback=lambda response, doc_id: fed.append(response.status_code),
    )
    assert fed == [200]
    assert _provenance_status(base_url, tenant_id) == 200
    backend = BackendRegistry.get_instance().get_ingestion_backend(
        "vespa",
        tenant_id=tenant_id,
        config_manager=tm._config_manager,
        schema_loader=tm._schema_loader,
    )
    container = vespa_instance["container_name"]
    outcome = {}

    def drop():
        try:
            outcome["dropped"] = backend.schema_manager.delete_schema(
                tenant_id, "provenance"
            )
        except Exception as exc:
            outcome["dropped"] = f"{type(exc).__name__}: {exc}"

    stopped = _signal_config_proxy(container, "STOP")
    try:
        assert len(stopped) == 1, stopped
        dropping = threading.Thread(target=drop)
        dropping.start()
        await asyncio.to_thread(dropping.join, 8)
        still_waiting = dropping.is_alive()
    finally:
        _signal_config_proxy(container, "CONT")
    await asyncio.to_thread(dropping.join, 180)

    try:
        assert still_waiting is True
        assert outcome == {"dropped": provenance_schema}
        await asyncio.to_thread(
            backend.schema_registry.deploy_schema, tenant_id, "provenance"
        )
        assert _deployed_for(tenant_id) == [provenance_schema]
        assert _provenance_status(base_url, tenant_id) == 404
        found = Vespa(url=base_url).query(
            body={"yql": f"select * from {provenance_schema} where true", "hits": 1}
        )
        assert found.json["root"]["fields"]["totalCount"] == 0
    finally:
        await tm.delete_tenant_internal(tenant_id)


def _deleting_peer_paused_after_tenant_read(
    redis_url, channel, task_prefix, vespa_port, tenant_id, read, resume, report
) -> None:
    """Another runtime process serving a delete of the tenant that stops,
    holding the deployment lease, right after it read the tenant's
    registered schemas and before it lists what Vespa deploys."""
    from cogniverse_core.registries.schema_registry import SchemaRegistry

    tenant_schemas = SchemaRegistry.get_tenant_schemas
    paused = []

    def read_then_pause(self, tid, strict=False):
        rows = tenant_schemas(self, tid, strict=strict)
        if tid == tenant_id and strict and not paused:
            paused.append(tid)
            read.set()
            assert resume.wait(600) is True
        return rows

    SchemaRegistry.get_tenant_schemas = read_then_pause
    _deleting_peer(redis_url, channel, task_prefix, vespa_port, tenant_id, report)


def _wiki_deploy_fixture(tenant_id: str):
    """The registry the deploy runs through and the backend it activates
    through, which may be another tenant's instance sharing the registry."""
    backend = BackendRegistry.get_instance().get_ingestion_backend(
        "vespa",
        tenant_id=tenant_id,
        config_manager=tm._config_manager,
        schema_loader=tm._schema_loader,
    )
    return backend.schema_registry, backend.schema_registry._backend


async def _assert_nothing_of_the_tenant_comes_back(tenant_id: str) -> None:
    """A later deploy rebuilds the application package from the registry; a
    schema of the deleted tenant registered there would be activated again."""
    peer = _unique_tenant()
    await tm.create_tenant(
        CreateTenantRequest(
            tenant_id=peer, created_by="memory-orphan-test", base_schemas=["provenance"]
        )
    )
    try:
        assert _deployed_for(tenant_id) == []
    finally:
        await tm.delete_tenant_internal(peer)


@pytest.mark.asyncio
async def test_a_registration_landing_between_a_deletes_reads_is_dropped_with_it(
    wired_tenant_manager,
    vespa_instance,
    cluster_events,
    task_events,
    workflow_state_redis_url,
    monkeypatch,
):
    """A tenant's first wiki access activates its wiki schema on one runtime
    process; another serves the tenant's delete and has read the tenant's
    registered schemas when the wiki deploy finishes converging and goes to
    register. The registration never lands inside the delete: the delete
    drops the wiki schema with the tenant's others, the registration is
    refused, and no later deploy brings the schema back."""
    from cogniverse_core.registries.schema_deploy_lease import SchemaDeployLease
    from cogniverse_vespa.backend import VespaBackend

    tenant_id = _unique_tenant()
    store = tm._config_manager.store
    await tm.create_tenant(
        CreateTenantRequest(
            tenant_id=tenant_id,
            created_by="memory-orphan-test",
            base_schemas=["provenance"],
        )
    )
    wiki = f"wiki_pages_{tenant_id.replace(':', '_')}"
    provenance_schema = _schema_names(tenant_id)[1]
    registry, _ = _wiki_deploy_fixture(tenant_id)
    context = multiprocessing.get_context("spawn")
    report = context.Queue()
    read = context.Event()
    resume = context.Event()
    peer = context.Process(
        target=_deleting_peer_paused_after_tenant_read,
        args=(
            workflow_state_redis_url,
            cluster_events.channel,
            task_events._prefix,
            vespa_instance["http_port"],
            tenant_id,
            read,
            resume,
            report,
        ),
    )
    deploying = []
    # Set when the wiki registration has landed, or is waiting for the
    # deployment lease the paused delete holds.
    registration_reached = threading.Event()
    converge = VespaBackend._wait_for_schema_convergence
    register = registry.register_schema
    acquire = SchemaDeployLease.acquire

    def converged_while_a_delete_reads(self, generation, names, timeout):
        converge(self, generation, names, timeout=timeout)
        if wiki in names:
            deploying.append(threading.get_ident())
            peer.start()
            assert read.wait(600) is True

    def registering(**registration):
        try:
            return register(**registration)
        finally:
            if registration["full_schema_name"] == wiki:
                registration_reached.set()

    def acquiring(self):
        if deploying and threading.get_ident() == deploying[0]:
            registration_reached.set()
        return acquire(self)

    monkeypatch.setattr(
        VespaBackend, "_wait_for_schema_convergence", converged_while_a_delete_reads
    )
    monkeypatch.setattr(registry, "register_schema", registering)
    monkeypatch.setattr(SchemaDeployLease, "acquire", acquiring)

    def resume_once_the_registration_is_reached():
        assert registration_reached.wait(600) is True
        resume.set()

    releaser = threading.Thread(target=resume_once_the_registration_is_reached)
    releaser.start()
    try:
        [deployed] = await asyncio.gather(
            asyncio.to_thread(
                registry.deploy_schema,
                tenant_id=tenant_id,
                base_schema_name="wiki_pages",
            ),
            return_exceptions=True,
        )
        result = await asyncio.to_thread(report.get, True, 600)
        await asyncio.to_thread(peer.join, 60)
    finally:
        registration_reached.set()
        resume.set()
        releaser.join(60)
        if peer.is_alive():
            peer.kill()
        monkeypatch.undo()
    assert peer.exitcode == 0
    assert (
        type(deployed).__name__,
        str(deployed),
        result["deleted_schemas"],
        _deployed_for(tenant_id),
        _tenant_rows(store, tenant_id),
    ) == (
        TenantDeletedError.__name__,
        _deleted_message(tenant_id),
        sorted([provenance_schema, wiki]),
        [],
        [],
    )
    await _assert_nothing_of_the_tenant_comes_back(tenant_id)


@pytest.mark.asyncio
async def test_a_registration_after_a_completed_delete_is_refused(
    wired_tenant_manager,
    vespa_instance,
    cluster_events,
    task_events,
    workflow_state_redis_url,
    monkeypatch,
):
    """The wiki schema activates and converges on one runtime process; another
    serves the tenant's whole delete before the deploy registers it. The
    delete drops the live, unregistered schema; the registration that follows
    is refused, so no row of the deleted tenant brings the schema back on the
    next deploy."""
    from cogniverse_vespa.backend import VespaBackend

    tenant_id = _unique_tenant()
    store = tm._config_manager.store
    await tm.create_tenant(
        CreateTenantRequest(
            tenant_id=tenant_id,
            created_by="memory-orphan-test",
            base_schemas=["provenance"],
        )
    )
    wiki = f"wiki_pages_{tenant_id.replace(':', '_')}"
    provenance_schema = _schema_names(tenant_id)[1]
    registry, _ = _wiki_deploy_fixture(tenant_id)
    context = multiprocessing.get_context("spawn")
    report = context.Queue()
    deleted = []
    converge = VespaBackend._wait_for_schema_convergence

    def converged_then_deleted_elsewhere(self, generation, names, timeout):
        converge(self, generation, names, timeout=timeout)
        if wiki not in names:
            return
        peer = context.Process(
            target=_deleting_peer,
            args=(
                workflow_state_redis_url,
                cluster_events.channel,
                task_events._prefix,
                vespa_instance["http_port"],
                tenant_id,
                report,
            ),
        )
        peer.start()
        try:
            deleted.append(report.get(True, 600))
            peer.join(60)
        finally:
            if peer.is_alive():
                peer.kill()
        deleted.append(peer.exitcode)

    monkeypatch.setattr(
        VespaBackend, "_wait_for_schema_convergence", converged_then_deleted_elsewhere
    )
    try:
        [deployed] = await asyncio.gather(
            asyncio.to_thread(
                registry.deploy_schema,
                tenant_id=tenant_id,
                base_schema_name="wiki_pages",
            ),
            return_exceptions=True,
        )
    finally:
        monkeypatch.undo()
    [result, exitcode] = deleted
    assert exitcode == 0
    assert (
        type(deployed).__name__,
        str(deployed),
        result["deleted_schemas"],
        _deployed_for(tenant_id),
        _tenant_rows(store, tenant_id),
    ) == (
        TenantDeletedError.__name__,
        _deleted_message(tenant_id),
        sorted([provenance_schema, wiki]),
        [],
        [],
    )
    await _assert_nothing_of_the_tenant_comes_back(tenant_id)


@pytest.mark.asyncio
async def test_a_registration_that_cannot_take_the_deployment_lease_writes_no_row(
    wired_tenant_manager, monkeypatch
):
    """A peer holds the deployment lease for the whole wait when a deploy that
    activated and converged goes to register: the wait's own timeout reaches
    the caller, the registry gains no row, the journal keeps the deploy's
    intent for recovery and the schema stays live, so the tenant's delete
    still finds and drops it."""
    from cogniverse_core.registries.schema_deploy_lease import (
        LeaseWaitTimeout,
        SchemaDeployLease,
    )
    from cogniverse_core.registries.schema_deployment_intents import (
        SchemaDeploymentIntents,
    )
    from cogniverse_vespa.backend import VespaBackend

    tenant_id = _unique_tenant()
    store = tm._config_manager.store
    await tm.create_tenant(
        CreateTenantRequest(
            tenant_id=tenant_id,
            created_by="memory-orphan-test",
            base_schemas=["provenance"],
        )
    )
    wiki = f"wiki_pages_{tenant_id.replace(':', '_')}"
    provenance_schema = _schema_names(tenant_id)[1]
    registry, _ = _wiki_deploy_fixture(tenant_id)
    converge = VespaBackend._wait_for_schema_convergence
    acquire = SchemaDeployLease.acquire
    deploying = []
    timeout = LeaseWaitTimeout("deployment lease held by peer-holder for 120 s")

    def converged(self, generation, names, timeout):
        converge(self, generation, names, timeout=timeout)
        if wiki in names:
            deploying.append(threading.get_ident())

    def held_by_a_peer(self):
        if deploying and threading.get_ident() == deploying[0]:
            raise timeout
        return acquire(self)

    monkeypatch.setattr(VespaBackend, "_wait_for_schema_convergence", converged)
    monkeypatch.setattr(SchemaDeployLease, "acquire", held_by_a_peer)
    try:
        with pytest.raises(LeaseWaitTimeout) as caught:
            await asyncio.to_thread(
                registry.deploy_schema,
                tenant_id=tenant_id,
                base_schema_name="wiki_pages",
            )
    finally:
        monkeypatch.undo()
    assert caught.value is timeout
    assert _tenant_rows(store, tenant_id) == sorted(
        [
            "schema_deployment_intents:" + provenance_schema,
            "schema_deployment_intents:" + wiki,
            "schema_registry:schema_provenance",
        ]
    )
    assert [
        record["registration"]["full_schema_name"]
        for record in SchemaDeploymentIntents(store).pending_for_tenant(tenant_id)
    ] == [wiki]
    assert _deployed_for(tenant_id) == sorted([provenance_schema, wiki])
    result = await tm.delete_tenant_internal(tenant_id)
    assert result["deleted_schemas"] == sorted([provenance_schema, wiki])
    assert _deployed_for(tenant_id) == []
    assert _tenant_rows(store, tenant_id) == []


def _phoenix_names(http_endpoint: str) -> set:
    from phoenix.client import Client

    return {
        project["name"] for project in Client(base_url=http_endpoint).projects.list()
    }


def _create_projects(http_endpoint: str, names: list) -> None:
    from phoenix.client import Client

    projects = Client(base_url=http_endpoint).projects
    for name in names:
        projects.create(name=name)


def _telemetry_projects(tenant_id: str) -> list:
    """The projects a tenant's spans land in: its own and two service ones."""
    return [
        f"cogniverse-{tenant_id}",
        f"cogniverse-{tenant_id}-routing",
        f"cogniverse-{tenant_id}-synthetic_data",
    ]


def _use_telemetry_endpoint(http_endpoint: str, grpc_endpoint: str) -> None:
    """Make ``http_endpoint`` the Phoenix every telemetry read goes to."""
    import cogniverse_foundation.telemetry.manager as telemetry_manager_module
    from cogniverse_foundation.telemetry.config import (
        BatchExportConfig,
        TelemetryConfig,
    )
    from cogniverse_foundation.telemetry.manager import TelemetryManager
    from cogniverse_foundation.telemetry.registry import get_telemetry_registry

    TelemetryManager.reset()
    get_telemetry_registry().clear_cache()
    telemetry_manager_module._telemetry_manager = TelemetryManager(
        config=TelemetryConfig(
            otlp_endpoint=grpc_endpoint,
            provider_config={
                "http_endpoint": http_endpoint,
                "grpc_endpoint": grpc_endpoint,
            },
            batch_config=BatchExportConfig(use_sync_export=True),
        )
    )


def _error_lines(caplog) -> list:
    return [
        record.getMessage()
        for record in caplog.records
        if record.name == tm.logger.name and record.levelno == logging.ERROR
    ]


async def _create_bare_tenant(tenant_id: str) -> None:
    await tm.create_tenant(
        CreateTenantRequest(
            tenant_id=tenant_id, created_by="cleanup-test", base_schemas=["provenance"]
        )
    )


@pytest.mark.asyncio
async def test_a_delete_removes_the_tenants_telemetry_projects_and_no_others(
    wired_tenant_manager, phoenix_container, caplog
):
    """The tenant's own and service projects go; a tenant whose id its own
    id begins, a project merely naming it and a shared project stay."""
    from cogniverse_core.common.tenant_utils import tenant_delete_pending

    phoenix = phoenix_container["http_endpoint"]
    tenant_id = _unique_tenant()
    neighbour = f"{tenant_id}0"
    survivors = {
        *_telemetry_projects(neighbour),
        f"{tenant_id}-notes",
        f"cogniverse-shared-{uuid.uuid4().hex[:8]}",
    }
    _create_projects(phoenix, [*_telemetry_projects(tenant_id), *sorted(survivors)])
    await _create_bare_tenant(tenant_id)
    caplog.set_level(logging.ERROR, logger=tm.logger.name)

    result = await tm.delete_tenant_internal(tenant_id)

    assert result["status"] == "deleted"
    assert _phoenix_names(phoenix) & {*_telemetry_projects(tenant_id), *survivors} == (
        survivors
    )
    assert _error_lines(caplog) == []
    assert (
        tenant_is_deleted(tm._config_manager.store, tenant_id),
        tenant_delete_pending(tm._config_manager.store, tenant_id),
    ) == (True, False)


@pytest.mark.asyncio
async def test_an_unreachable_phoenix_leaves_the_delete_pending_until_its_retry(
    wired_tenant_manager, phoenix_container, cluster_events, caplog
):
    """Phoenix does not answer. The delete still drops the tenant, logs at
    ERROR that its telemetry projects were not removed, and stays pending;
    its retry, once Phoenix answers, removes them and completes it."""
    from cogniverse_core.common.tenant_utils import tenant_delete_pending

    phoenix = phoenix_container["http_endpoint"]
    store = tm._config_manager.store
    tenant_id = _unique_tenant()
    _create_projects(phoenix, _telemetry_projects(tenant_id))
    await _create_bare_tenant(tenant_id)
    caplog.set_level(logging.ERROR, logger=tm.logger.name)

    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        dead = f"http://127.0.0.1:{probe.getsockname()[1]}"
    _use_telemetry_endpoint(dead, phoenix_container["grpc_endpoint"])
    try:
        result = await tm.delete_tenant_internal(tenant_id)
    finally:
        _use_telemetry_endpoint(phoenix, phoenix_container["grpc_endpoint"])
    logged = _error_lines(caplog)
    pending = tenant_delete_pending(store, tenant_id)
    left = _phoenix_names(phoenix) & set(_telemetry_projects(tenant_id))
    caplog.clear()

    retried = await tm.delete_tenant_internal(tenant_id)

    assert (result["status"], result["deleted_schemas"]) == (
        "deleted",
        [_schema_names(tenant_id)[1]],
    )
    assert [message.split(" (", 1)[0] for message in logged] == [
        f"Cannot list the telemetry projects of deleted tenant {tenant_id}"
    ]
    assert logged[0].endswith(
        "; the delete stays pending and its retry, or the next create of the "
        "tenant, deletes them"
    ), logged
    assert (pending, left) == (True, set(_telemetry_projects(tenant_id)))
    assert retried == {
        "status": "deleted",
        "tenant_full_id": tenant_id,
        "schemas_deleted": 0,
        "deleted_schemas": [],
        "organization_deleted": False,
        "workers_released": [cluster_events.worker_id],
    }
    assert _phoenix_names(phoenix) & set(_telemetry_projects(tenant_id)) == set()
    assert _error_lines(caplog) == []
    assert tenant_delete_pending(store, tenant_id) is False


@pytest.mark.asyncio
async def test_a_project_phoenix_refuses_to_delete_is_named_and_removed_on_retry(
    wired_tenant_manager, phoenix_container, caplog
):
    """Phoenix refuses one project's delete: the others go, the refused one
    is named at ERROR and stays, the delete stays pending, and its retry
    removes it."""
    from urllib.parse import unquote

    from cogniverse_core.common.tenant_utils import tenant_delete_pending
    from tests.utils.http_fault_proxy import InterceptFaultProxy

    phoenix = phoenix_container["http_endpoint"]
    store = tm._config_manager.store
    tenant_id = _unique_tenant()
    refused = f"cogniverse-{tenant_id}-routing"
    _create_projects(phoenix, _telemetry_projects(tenant_id))
    await _create_bare_tenant(tenant_id)
    caplog.set_level(logging.ERROR, logger=tm.logger.name)

    def refuse_one(method, path, _body):
        if method == "DELETE" and unquote(path).endswith(f"/v1/projects/{refused}"):
            return 500, {"detail": "injected storage failure"}
        return None

    with InterceptFaultProxy(phoenix, refuse_one) as proxy:
        _use_telemetry_endpoint(
            f"http://127.0.0.1:{proxy.port}", phoenix_container["grpc_endpoint"]
        )
        try:
            await tm.delete_tenant_internal(tenant_id)
        finally:
            _use_telemetry_endpoint(phoenix, phoenix_container["grpc_endpoint"])
        deletes = sorted(
            unquote(path) for method, path, _ in proxy.requests if method == "DELETE"
        )
    logged = _error_lines(caplog)
    pending = tenant_delete_pending(store, tenant_id)
    left = _phoenix_names(phoenix) & set(_telemetry_projects(tenant_id))
    caplog.clear()

    await tm.delete_tenant_internal(tenant_id)

    assert deletes == sorted(
        f"/v1/projects/{name}" for name in _telemetry_projects(tenant_id)
    )
    assert [message.split(" (", 1)[0] for message in logged] == [
        f"Cannot delete telemetry project {refused} of deleted tenant {tenant_id}"
    ]
    assert (pending, left) == (True, {refused})
    assert _phoenix_names(phoenix) & set(_telemetry_projects(tenant_id)) == set()
    assert tenant_delete_pending(store, tenant_id) is False


@pytest.mark.asyncio
async def test_two_tenants_deleted_together_each_remove_only_their_projects(
    wired_tenant_manager, phoenix_container, caplog
):
    """Two deletes, one tenant's id beginning the other's, reach Phoenix
    together: each holds at a barrier until the other's first project delete
    has arrived. Each removes exactly its own projects."""
    from urllib.parse import unquote

    from cogniverse_core.common.tenant_utils import tenant_delete_pending
    from tests.utils.http_fault_proxy import InterceptFaultProxy

    phoenix = phoenix_container["http_endpoint"]
    store = tm._config_manager.store
    first = _unique_tenant()
    second = f"{first}0"
    shared = f"cogniverse-shared-{uuid.uuid4().hex[:8]}"
    _create_projects(
        phoenix, [*_telemetry_projects(first), *_telemetry_projects(second), shared]
    )
    await _create_bare_tenant(first)
    await _create_bare_tenant(second)
    caplog.set_level(logging.ERROR, logger=tm.logger.name)
    together = threading.Barrier(2)
    arrived: set = set()
    lock = threading.Lock()

    def hold_until_both(method, path, _body):
        if method != "DELETE":
            return None
        tenant = unquote(path).rsplit("/", 1)[1].removeprefix("cogniverse-")
        owner = second if tenant.startswith(second) else first
        with lock:
            first_arrival = owner not in arrived
            arrived.add(owner)
        if first_arrival:
            together.wait(timeout=120)
        return None

    with InterceptFaultProxy(phoenix, hold_until_both) as proxy:
        _use_telemetry_endpoint(
            f"http://127.0.0.1:{proxy.port}", phoenix_container["grpc_endpoint"]
        )
        try:
            results = await asyncio.gather(
                tm.delete_tenant_internal(first), tm.delete_tenant_internal(second)
            )
        finally:
            _use_telemetry_endpoint(phoenix, phoenix_container["grpc_endpoint"])

    assert [result["status"] for result in results] == ["deleted", "deleted"]
    assert (arrived, together.broken) == ({first, second}, False)
    assert _phoenix_names(phoenix) & {
        *_telemetry_projects(first),
        *_telemetry_projects(second),
        shared,
    } == {shared}
    assert _error_lines(caplog) == []
    assert (
        tenant_delete_pending(store, first),
        tenant_delete_pending(store, second),
    ) == (False, False)


_CRON_WORKFLOW_LABEL = "workflows.argoproj.io/cron-workflow"


@pytest.fixture(scope="module")
def argo_cluster(tmp_path_factory):
    """A real Argo API over a Kubernetes datastore of this module's own."""
    from tests.utils.argo_api import argo_api_server

    with argo_api_server(tmp_path_factory.mktemp("delete-argo")) as cluster:
        yield cluster


def _use_argo(api_url) -> None:
    from cogniverse_runtime.config_loader import WorkflowSettings, get_workflow_settings

    get_workflow_settings._instance = WorkflowSettings(
        api_url=api_url,
        namespace="cogniverse",
        job_template="cogniverse-job-runner",
        optimization_template="cogniverse-optimization-runner",
    )


@pytest.fixture
def argo(argo_cluster):
    """Workflow settings naming the module's Argo, whose stopped Workflows
    end as the controller ends them (``ender``); the previous settings after."""
    from cogniverse_runtime.config_loader import get_workflow_settings
    from tests.utils.argo_api import StoppedWorkflowEnder

    previous = getattr(get_workflow_settings, "_instance", None)
    _use_argo(argo_cluster["url"])
    with StoppedWorkflowEnder(argo_cluster["kubeconfig"]) as ender:
        yield {**argo_cluster, "ender": ender}
    if previous is None:
        del get_workflow_settings._instance
    else:
        get_workflow_settings._instance = previous


def _workflow(name: str, tenant_id: str, phase: str | None, *, label: str, cron: bool):
    """A Workflow as the runtime submits it (tenant label) or as a
    CronWorkflow spawns it (cron label only); both carry the raw tenant id
    as their ``tenant-id`` argument. ``phase`` None is a Workflow Argo has
    not picked up yet."""
    from cogniverse_foundation.common.tenant_utils import sanitize_k8s_label_value

    labels = (
        {_CRON_WORKFLOW_LABEL: "tenant-job"}
        if cron
        else {"cogniverse.ai/tenant": sanitize_k8s_label_value(label)}
    )
    workflow = {
        "apiVersion": "argoproj.io/v1alpha1",
        "kind": "Workflow",
        "metadata": {"name": name, "namespace": "cogniverse", "labels": labels},
        "spec": {
            "entrypoint": "run",
            "arguments": {"parameters": [{"name": "tenant-id", "value": tenant_id}]},
            "workflowTemplateRef": {"name": "cogniverse-optimization-runner"},
        },
    }
    if phase is not None:
        workflow["status"] = {"phase": phase}
    return workflow


# The tenant's Workflows Argo still runs, or has yet to run.
_UNFINISHED_ROLES = ("running", "pending", "unstarted")


def _seed_workflows(kubeconfig, tenant_id: str, peer: str) -> dict:
    """The tenant's finished, running, pending and not yet started Workflows,
    and a peer's finished and running ones carrying the tenant's label;
    returns their names by role."""
    from tests.utils.argo_api import apply_manifest

    stem = uuid.uuid4().hex[:8]
    names = {
        "succeeded": f"optimize-succeeded-{stem}",
        "failed_scheduled": f"job-failed-{stem}",
        "errored": f"optimize-error-{stem}",
        "running": f"optimize-running-{stem}",
        "pending": f"job-pending-{stem}",
        "unstarted": f"optimize-unstarted-{stem}",
        "peer": f"optimize-peer-{stem}",
        "peer_running": f"optimize-peer-running-{stem}",
    }
    for role, owner, phase, cron in (
        ("succeeded", tenant_id, "Succeeded", False),
        ("failed_scheduled", tenant_id, "Failed", True),
        ("errored", tenant_id, "Error", False),
        ("running", tenant_id, "Running", False),
        ("pending", tenant_id, "Pending", True),
        ("unstarted", tenant_id, None, False),
        ("peer", peer, "Succeeded", False),
        ("peer_running", peer, "Running", True),
    ):
        apply_manifest(
            kubeconfig,
            _workflow(names[role], owner, phase, label=tenant_id, cron=cron),
        )
    return names


def _own_workflows(names: dict) -> set:
    return {name for role, name in names.items() if not role.startswith("peer")}


def _seed_cron_workflows(kubeconfig, tenant_id: str) -> dict:
    """Two scheduled jobs of the tenant, one of a raw tenant id whose label
    and CronWorkflow name prefix are the tenant's, and one of a tenant whose
    id the tenant's begins, each as ``create_job`` builds it; returns their
    names by role."""
    from cogniverse_runtime.routers import tenant as tenant_router
    from tests.utils.argo_api import apply_manifest

    stem = uuid.uuid4().hex[:6]
    names = {}
    for role, owner in (
        ("own_a", tenant_id),
        ("own_b", tenant_id),
        ("label_peer", tenant_id.replace(":", "-")),
        ("prefix_peer", f"{tenant_id}0"),
    ):
        manifest = tenant_router._build_cron_workflow(
            owner, f"{role.replace('_', '')}{stem}", "0 3 * * *", "cogniverse"
        )
        apply_manifest(kubeconfig, manifest)
        names[role] = manifest["metadata"]["name"]
    return names


def _own_cron_workflows(names: dict) -> set:
    return {names["own_a"], names["own_b"]}


def _argo_workflows(api_url: str) -> set:
    listed = requests.get(f"{api_url}/api/v1/workflows/cogniverse", timeout=10)
    assert listed.status_code == 200, listed.text
    return {item["metadata"]["name"] for item in listed.json().get("items") or []}


def _argo_cron_workflows(api_url: str) -> set:
    listed = requests.get(f"{api_url}/api/v1/cron-workflows/cogniverse", timeout=10)
    assert listed.status_code == 200, listed.text
    return {item["metadata"]["name"] for item in listed.json().get("items") or []}


def _argo_mutations(proxy) -> list:
    """Every Argo request that changes something, in arrival order."""
    return [
        (method, path.split("?", 1)[0])
        for method, path, _ in proxy.requests
        if method != "GET"
    ]


def _expected_mutations(cron_names, unfinished, workflow_names) -> list:
    """CronWorkflows deleted first, then running Workflows stopped, then
    every Workflow deleted, each in name order."""
    return [
        *(
            ("DELETE", f"/api/v1/cron-workflows/cogniverse/{name}")
            for name in sorted(cron_names)
        ),
        *(
            ("PUT", f"/api/v1/workflows/cogniverse/{name}/stop")
            for name in sorted(unfinished)
        ),
        *(
            ("DELETE", f"/api/v1/workflows/cogniverse/{name}")
            for name in sorted(workflow_names)
        ),
    ]


@pytest.mark.asyncio
async def test_a_delete_stops_and_removes_the_tenants_schedules_and_workflows(
    wired_tenant_manager, argo, caplog
):
    """Its scheduled jobs' CronWorkflows go first; then its running, pending
    and not yet started Workflows are stopped, and every Workflow of it,
    finished or stopped, run on demand or by a schedule, is deleted. A peer's
    schedules and runs, whether they carry the tenant's label or its CronWorkflow
    name prefix, stay untouched."""
    from cogniverse_core.common.tenant_utils import tenant_delete_pending
    from tests.utils.http_fault_proxy import InterceptFaultProxy

    tenant_id = _unique_tenant()
    workflows = _seed_workflows(argo["kubeconfig"], tenant_id, f"{tenant_id}0")
    crons = _seed_cron_workflows(argo["kubeconfig"], tenant_id)
    await _create_bare_tenant(tenant_id)
    caplog.set_level(logging.ERROR, logger=tm.logger.name)

    with InterceptFaultProxy(argo["url"]) as proxy:
        _use_argo(proxy.url)
        try:
            result = await tm.delete_tenant_internal(tenant_id)
        finally:
            _use_argo(argo["url"])
        mutations = _argo_mutations(proxy)

    assert result["status"] == "deleted"
    assert mutations == _expected_mutations(
        _own_cron_workflows(crons),
        {workflows[role] for role in _UNFINISHED_ROLES},
        _own_workflows(workflows),
    )
    assert _argo_workflows(argo["url"]) & set(workflows.values()) == {
        workflows["peer"],
        workflows["peer_running"],
    }
    assert _argo_cron_workflows(argo["url"]) & set(crons.values()) == {
        crons["label_peer"],
        crons["prefix_peer"],
    }
    assert _error_lines(caplog) == []
    assert tenant_delete_pending(tm._config_manager.store, tenant_id) is False


@pytest.mark.asyncio
async def test_an_unreachable_argo_leaves_the_delete_pending_until_its_retry(
    wired_tenant_manager, argo, cluster_events, caplog
):
    """Argo does not answer: the delete drops the tenant, names at ERROR the
    schedules and Workflows it could not list, and stays pending with both
    intact; its retry, once Argo answers, removes them and completes it."""
    from cogniverse_core.common.tenant_utils import tenant_delete_pending

    store = tm._config_manager.store
    tenant_id = _unique_tenant()
    names = _seed_workflows(argo["kubeconfig"], tenant_id, f"{tenant_id}0")
    crons = _seed_cron_workflows(argo["kubeconfig"], tenant_id)
    own = _own_workflows(names)
    own_crons = _own_cron_workflows(crons)
    await _create_bare_tenant(tenant_id)
    caplog.set_level(logging.ERROR, logger=tm.logger.name)
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        dead = f"http://127.0.0.1:{probe.getsockname()[1]}"

    _use_argo(dead)
    try:
        result = await tm.delete_tenant_internal(tenant_id)
    finally:
        _use_argo(argo["url"])
    logged = _error_lines(caplog)
    pending = tenant_delete_pending(store, tenant_id)
    left = _argo_workflows(argo["url"]) & own
    left_crons = _argo_cron_workflows(argo["url"]) & own_crons
    caplog.clear()

    retried = await tm.delete_tenant_internal(tenant_id)

    assert result["status"] == "deleted"
    assert [message.split(" (", 1)[0] for message in logged] == [
        f"Cannot list the CronWorkflows of deleted tenant {tenant_id}",
        f"Cannot list the workflows of deleted tenant {tenant_id}",
    ]
    assert [message.split("; ", 1)[1] for message in logged] == [
        "the delete stays pending and its retry, or the next create of the "
        "tenant, deletes them"
    ] * 2, logged
    assert [message.split(" (", 1)[1].split(");", 1)[0] for message in logged] == [
        "ArgoListUnavailableError: Argo API unreachable: All connection attempts failed"
    ] * 2, logged
    assert (pending, left, left_crons) == (True, own, own_crons)
    assert retried["workers_released"] == [cluster_events.worker_id]
    assert _argo_workflows(argo["url"]) & set(names.values()) == {
        names["peer"],
        names["peer_running"],
    }
    assert _argo_cron_workflows(argo["url"]) & set(crons.values()) == {
        crons["label_peer"],
        crons["prefix_peer"],
    }
    assert _error_lines(caplog) == []
    assert tenant_delete_pending(store, tenant_id) is False


@pytest.mark.asyncio
async def test_argo_refusals_mid_delete_are_named_and_finished_by_the_retry(
    wired_tenant_manager, argo, caplog
):
    """Argo refuses one CronWorkflow delete, one stop and one Workflow
    delete: everything else goes, the refused ones are named at ERROR with
    Argo's answer and stay, a Workflow it would not stop is not deleted, the
    delete stays pending, and its retry removes the rest."""
    from cogniverse_core.common.tenant_utils import tenant_delete_pending
    from tests.utils.http_fault_proxy import InterceptFaultProxy

    store = tm._config_manager.store
    tenant_id = _unique_tenant()
    names = _seed_workflows(argo["kubeconfig"], tenant_id, f"{tenant_id}0")
    crons = _seed_cron_workflows(argo["kubeconfig"], tenant_id)
    own = _own_workflows(names)
    refused_cron = crons["own_b"]
    unstoppable = names["running"]
    refused = names["errored"]
    refusals = {
        ("DELETE", f"/api/v1/cron-workflows/cogniverse/{refused_cron}"),
        ("PUT", f"/api/v1/workflows/cogniverse/{unstoppable}/stop"),
        ("DELETE", f"/api/v1/workflows/cogniverse/{refused}"),
    }
    await _create_bare_tenant(tenant_id)
    caplog.set_level(logging.ERROR, logger=tm.logger.name)

    def refuse(method, path, _body):
        if (method, path) in refusals:
            return 500, {"code": 13, "message": "injected storage failure"}
        return None

    with InterceptFaultProxy(argo["url"], refuse) as proxy:
        _use_argo(proxy.url)
        try:
            await tm.delete_tenant_internal(tenant_id)
        finally:
            _use_argo(argo["url"])
        mutations = _argo_mutations(proxy)
    logged = _error_lines(caplog)
    pending = tenant_delete_pending(store, tenant_id)
    left = _argo_workflows(argo["url"]) & own
    left_crons = _argo_cron_workflows(argo["url"]) & _own_cron_workflows(crons)
    caplog.clear()

    await tm.delete_tenant_internal(tenant_id)

    assert mutations == _expected_mutations(
        _own_cron_workflows(crons),
        {names[role] for role in _UNFINISHED_ROLES},
        own - {unstoppable},
    )
    assert [message.split(" (", 1)[0] for message in logged] == [
        f"Cannot delete CronWorkflow {refused_cron} of deleted tenant {tenant_id}",
        f"Cannot stop workflow {unstoppable} of deleted tenant {tenant_id}",
        f"Cannot delete workflow {refused} of deleted tenant {tenant_id}",
    ]
    assert [message.split(" (", 1)[1].split(")", 1)[0] for message in logged] == [
        'HTTP 500: {"code": 13, "message": "injected storage failure"}'
    ] * 3, logged
    assert (pending, left, left_crons) == (True, {unstoppable, refused}, {refused_cron})
    assert _argo_workflows(argo["url"]) & own == set()
    assert _argo_cron_workflows(argo["url"]) & set(crons.values()) == {
        crons["label_peer"],
        crons["prefix_peer"],
    }
    assert tenant_delete_pending(store, tenant_id) is False


@pytest.mark.asyncio
async def test_a_stopped_run_still_in_its_exit_handler_is_deleted_by_the_retry(
    wired_tenant_manager, argo, caplog, monkeypatch
):
    """A run stopped by the delete whose exit handler outlasts the wait (a
    teacher run's restore) is not deleted, so its restore still runs: the
    delete names it at ERROR and stays pending; the retry, once the run has
    finished, deletes it and completes."""
    from cogniverse_core.common.tenant_utils import tenant_delete_pending
    from cogniverse_runtime.routers import tenant as tenant_router

    monkeypatch.setattr(tenant_router, "WORKFLOW_STOP_WAIT_S", 3.0)
    store = tm._config_manager.store
    tenant_id = _unique_tenant()
    names = _seed_workflows(argo["kubeconfig"], tenant_id, f"{tenant_id}0")
    own = _own_workflows(names)
    restoring = names["running"]
    argo["ender"].held.add(restoring)
    await _create_bare_tenant(tenant_id)
    caplog.set_level(logging.ERROR, logger=tm.logger.name)

    await tm.delete_tenant_internal(tenant_id)
    logged = _error_lines(caplog)
    pending = tenant_delete_pending(store, tenant_id)
    left = _argo_workflows(argo["url"]) & own
    caplog.clear()
    argo["ender"].held.discard(restoring)

    await tm.delete_tenant_internal(tenant_id)

    assert logged == [
        f"Cannot delete workflow {restoring} of deleted tenant {tenant_id} "
        "(still Running 3 s after its stop, running its exit handler); the "
        "delete stays pending and its retry, or the next create of the "
        "tenant, removes it"
    ]
    assert (pending, left) == (True, {restoring})
    assert _argo_workflows(argo["url"]) & own == set()
    assert _error_lines(caplog) == []
    assert tenant_delete_pending(store, tenant_id) is False


@pytest.mark.asyncio
async def test_a_deployment_without_argo_completes_the_delete_touching_no_workflow(
    wired_tenant_manager, argo, caplog
):
    """With no Argo API configured the runtime schedules and runs nothing on
    Argo, so the delete has none to remove: it completes, logs no error, and
    sends Argo nothing."""
    from cogniverse_core.common.tenant_utils import tenant_delete_pending
    from cogniverse_runtime.config_loader import WorkflowSettings, get_workflow_settings

    store = tm._config_manager.store
    tenant_id = _unique_tenant()
    names = _seed_workflows(argo["kubeconfig"], tenant_id, f"{tenant_id}0")
    crons = _seed_cron_workflows(argo["kubeconfig"], tenant_id)
    await _create_bare_tenant(tenant_id)
    caplog.set_level(logging.ERROR, logger=tm.logger.name)

    get_workflow_settings._instance = WorkflowSettings(api_url=None)
    try:
        result = await tm.delete_tenant_internal(tenant_id)
    finally:
        _use_argo(argo["url"])

    assert result["status"] == "deleted"
    assert _error_lines(caplog) == []
    assert tenant_delete_pending(store, tenant_id) is False
    assert _argo_workflows(argo["url"]) & set(names.values()) == set(names.values())
    assert _argo_cron_workflows(argo["url"]) & set(crons.values()) == set(
        crons.values()
    )


@pytest.mark.asyncio
async def test_two_tenants_deleted_together_each_remove_only_their_argo_objects(
    wired_tenant_manager, argo, caplog
):
    """Two deletes, one tenant's id beginning the other's, reach Argo
    together: each holds at a barrier until the other's first CronWorkflow
    delete has arrived. Each removes exactly its own schedules and Workflows;
    a third tenant's stay."""
    from cogniverse_core.common.tenant_utils import tenant_delete_pending
    from tests.utils.http_fault_proxy import InterceptFaultProxy

    store = tm._config_manager.store
    first = _unique_tenant()
    second = f"{first}0"
    bystander = _unique_tenant()
    first_runs = _seed_workflows(argo["kubeconfig"], first, bystander)
    second_runs = _seed_workflows(argo["kubeconfig"], second, bystander)
    first_crons = _seed_cron_workflows(argo["kubeconfig"], first)
    second_crons = _seed_cron_workflows(argo["kubeconfig"], second)
    bystander_crons = _seed_cron_workflows(argo["kubeconfig"], bystander)
    # The first tenant's prefix peer is the second tenant.
    owners = {
        **{name: first for name in _own_cron_workflows(first_crons)},
        **{name: second for name in _own_cron_workflows(second_crons)},
        first_crons["prefix_peer"]: second,
    }
    await _create_bare_tenant(first)
    await _create_bare_tenant(second)
    caplog.set_level(logging.ERROR, logger=tm.logger.name)
    together = threading.Barrier(2)
    arrived: list = []
    lock = threading.Lock()

    def hold_until_both(method, path, _body):
        prefix = "/api/v1/cron-workflows/cogniverse/"
        if method != "DELETE" or not path.startswith(prefix):
            return None
        owner = owners.get(path.removeprefix(prefix), "unknown")
        with lock:
            first_arrival = owner not in arrived
            arrived.append(owner)
        if first_arrival:
            together.wait(timeout=120)
        return None

    with InterceptFaultProxy(argo["url"], hold_until_both) as proxy:
        _use_argo(proxy.url)
        try:
            results = await asyncio.gather(
                tm.delete_tenant_internal(first), tm.delete_tenant_internal(second)
            )
        finally:
            _use_argo(argo["url"])

    seeded_runs = {*first_runs.values(), *second_runs.values()}
    assert [result["status"] for result in results] == ["deleted", "deleted"]
    assert (sorted(arrived), together.broken) == (
        sorted([first, first, second, second, second]),
        False,
    )
    assert _argo_workflows(argo["url"]) & seeded_runs == {
        first_runs["peer"],
        first_runs["peer_running"],
        second_runs["peer"],
        second_runs["peer_running"],
    }
    assert _argo_cron_workflows(argo["url"]) & {
        *first_crons.values(),
        *second_crons.values(),
        *bystander_crons.values(),
    } == {
        first_crons["label_peer"],
        second_crons["label_peer"],
        second_crons["prefix_peer"],
        *bystander_crons.values(),
    }
    assert _error_lines(caplog) == []
    assert (
        tenant_delete_pending(store, first),
        tenant_delete_pending(store, second),
    ) == (False, False)


@pytest.mark.asyncio
async def test_a_schedule_firing_while_its_delete_lands_leaves_no_run_behind(
    wired_tenant_manager, argo, caplog
):
    """The tenant's CronWorkflow fires at the moment its delete reaches Argo:
    the delete request is held at a barrier while the schedule spawns a
    running Workflow, then forwarded. The spawned run is stopped and deleted
    with the tenant's others, because schedules go before runs are listed."""
    from cogniverse_core.common.tenant_utils import tenant_delete_pending
    from tests.utils.argo_api import apply_manifest
    from tests.utils.http_fault_proxy import InterceptFaultProxy

    store = tm._config_manager.store
    tenant_id = _unique_tenant()
    crons = _seed_cron_workflows(argo["kubeconfig"], tenant_id)
    firing = crons["own_a"]
    spawned = f"{firing}-{int(time.time())}"
    await _create_bare_tenant(tenant_id)
    caplog.set_level(logging.ERROR, logger=tm.logger.name)
    fired = threading.Barrier(2)
    spawn_done = threading.Event()
    spawns: list = []

    def controller():
        try:
            fired.wait(timeout=60)
        except threading.BrokenBarrierError:
            return
        apply_manifest(
            argo["kubeconfig"],
            _workflow(spawned, tenant_id, "Running", label=tenant_id, cron=True),
        )
        spawns.append(spawned)
        spawn_done.set()

    def fire_on_delete(method, path, _body):
        if (method, path) == ("DELETE", f"/api/v1/cron-workflows/cogniverse/{firing}"):
            fired.wait(timeout=60)
            spawn_done.wait(timeout=60)
        return None

    schedule = threading.Thread(target=controller, daemon=True)
    schedule.start()
    with InterceptFaultProxy(argo["url"], fire_on_delete) as proxy:
        _use_argo(proxy.url)
        try:
            result = await tm.delete_tenant_internal(tenant_id)
        finally:
            _use_argo(argo["url"])
            fired.abort()
            schedule.join(timeout=60)
        mutations = _argo_mutations(proxy)

    assert result["status"] == "deleted"
    assert spawns == [spawned]
    assert mutations == _expected_mutations(
        _own_cron_workflows(crons), {spawned}, {spawned}
    )
    assert spawned not in _argo_workflows(argo["url"])
    assert _argo_cron_workflows(argo["url"]) & set(crons.values()) == {
        crons["label_peer"],
        crons["prefix_peer"],
    }
    assert _error_lines(caplog) == []
    assert tenant_delete_pending(store, tenant_id) is False


@pytest.fixture(scope="module")
def minio():
    from tests.system.minio_test_manager import MinIOTestManager

    with MinIOTestManager().lifecycle(name_prefix="tenant-delete-ingest") as instance:
        yield instance


@pytest.fixture
def ingest_bucket(wired_tenant_manager, minio):
    """A bucket of this test's own as the ingest bucket tenant deletes empty."""
    from tests.utils.ingest_objects import object_store

    with object_store(tm._config_manager, minio) as bucket:
        yield bucket


def _ingest_keys(tenant_id: str) -> set:
    """The keys ``seed_tenant_objects`` writes for a tenant."""
    import hashlib

    video = hashlib.sha256(f"video of {tenant_id}".encode()).hexdigest()
    return {
        f"{tenant_id}/{video}.mp4",
        f"{tenant_id}/keyframes/clip/0000.jpg",
        f"{tenant_id}/keyframes/clip/0001.jpg",
    }


@pytest.mark.ci_fast
@pytest.mark.asyncio
async def test_a_delete_removes_the_tenants_ingest_objects_and_no_others(
    wired_tenant_manager, minio, ingest_bucket, tmp_path, caplog
):
    """The tenant's uploads and keyframes go; those of a tenant whose id its
    own id begins, and of a tenant in its organization, stay."""
    from cogniverse_core.common.tenant_utils import tenant_delete_pending
    from tests.utils.ingest_objects import bucket_keys, seed_tenant_objects

    tenant_id = _unique_tenant()
    neighbour = f"{tenant_id}0"
    sibling = f"{tenant_id.split(':')[0]}:t2"
    written = {
        owner: seed_tenant_objects(owner, tmp_path)
        for owner in (tenant_id, neighbour, sibling)
    }
    await _create_bare_tenant(tenant_id)
    caplog.set_level(logging.ERROR, logger=tm.logger.name)

    result = await tm.delete_tenant_internal(tenant_id)

    assert written == {
        owner: _ingest_keys(owner) for owner in (tenant_id, neighbour, sibling)
    }
    assert result["status"] == "deleted"
    assert bucket_keys(minio, ingest_bucket) == (
        _ingest_keys(neighbour) | _ingest_keys(sibling)
    )
    assert _error_lines(caplog) == []
    assert (
        tenant_is_deleted(tm._config_manager.store, tenant_id),
        tenant_delete_pending(tm._config_manager.store, tenant_id),
    ) == (True, False)


@pytest.mark.ci_fast
@pytest.mark.asyncio
async def test_a_delete_of_a_tenant_with_only_ingest_objects_removes_them(
    wired_tenant_manager, minio, ingest_bucket, tmp_path
):
    """A tenant id with no record, schemas or state, but with objects in the
    bucket, is deleted rather than answered 404."""
    from tests.utils.ingest_objects import bucket_keys, seed_tenant_objects

    tenant_id = _unique_tenant()
    seed_tenant_objects(tenant_id, tmp_path)

    result = await tm.delete_tenant_internal(tenant_id)

    assert (result["status"], result["schemas_deleted"]) == ("deleted", 0)
    assert bucket_keys(minio, ingest_bucket) == set()


@pytest.mark.ci_fast
@pytest.mark.asyncio
async def test_an_unreachable_object_store_leaves_the_delete_pending_until_its_retry(
    wired_tenant_manager, minio, ingest_bucket, cluster_events, tmp_path, caplog
):
    """The object store does not answer. The delete still drops the tenant,
    logs at ERROR that its ingest objects were not removed, and stays
    pending; its retry, once the store answers, removes them and completes
    it."""
    from cogniverse_core.common.tenant_utils import tenant_delete_pending
    from tests.utils.ingest_objects import (
        bucket_keys,
        seed_tenant_objects,
        unreachable_object_store,
    )

    store = tm._config_manager.store
    tenant_id = _unique_tenant()
    neighbour = f"{tenant_id}0"
    seed_tenant_objects(tenant_id, tmp_path)
    seed_tenant_objects(neighbour, tmp_path)
    await _create_bare_tenant(tenant_id)
    caplog.set_level(logging.ERROR, logger=tm.logger.name)

    with unreachable_object_store():
        result = await tm.delete_tenant_internal(tenant_id)
    logged = _error_lines(caplog)
    pending = tenant_delete_pending(store, tenant_id)
    left = bucket_keys(minio, ingest_bucket)
    caplog.clear()

    retried = await tm.delete_tenant_internal(tenant_id)

    assert (result["status"], result["deleted_schemas"]) == (
        "deleted",
        [_schema_names(tenant_id)[1]],
    )
    assert [message.split(" (", 1)[0] for message in logged] == [
        f"Cannot remove the ingest objects of deleted tenant {tenant_id}"
    ]
    assert logged[0].endswith(
        "; the delete stays pending and its retry, or the next create of the "
        "tenant, deletes them"
    ), logged
    assert (pending, left) == (True, _ingest_keys(tenant_id) | _ingest_keys(neighbour))
    assert retried == {
        "status": "deleted",
        "tenant_full_id": tenant_id,
        "schemas_deleted": 0,
        "deleted_schemas": [],
        "organization_deleted": False,
        "workers_released": [cluster_events.worker_id],
    }
    assert bucket_keys(minio, ingest_bucket) == _ingest_keys(neighbour)
    assert _error_lines(caplog) == []
    assert tenant_delete_pending(store, tenant_id) is False


@pytest.mark.ci_fast
@pytest.mark.asyncio
async def test_two_tenants_deleted_together_each_remove_only_their_objects(
    wired_tenant_manager, minio, ingest_bucket, tmp_path, caplog, monkeypatch
):
    """Two deletes, one tenant's id beginning the other's, reach the object
    store together: each holds at a barrier before its batch delete until the
    other's has arrived. Each removes exactly its own objects."""
    from cogniverse_core.common.tenant_utils import tenant_delete_pending
    from cogniverse_runtime.ingestion_worker import minio_client
    from tests.utils.ingest_objects import bucket_keys, seed_tenant_objects

    store = tm._config_manager.store
    first = _unique_tenant()
    second = f"{first}0"
    bystander = f"{first}00"
    for owner in (first, second, bystander):
        seed_tenant_objects(owner, tmp_path)
    await _create_bare_tenant(first)
    await _create_bare_tenant(second)
    caplog.set_level(logging.ERROR, logger=tm.logger.name)
    together = threading.Barrier(2)
    batches: list = []
    build_client = minio_client._client

    def client_meeting_at_delete(**config):
        client = build_client(**config)
        delete_objects = client.delete_objects

        def held(**request):
            batches.append(
                sorted(entry["Key"] for entry in request["Delete"]["Objects"])
            )
            together.wait(timeout=120)
            return delete_objects(**request)

        client.delete_objects = held
        return client

    monkeypatch.setattr(minio_client, "_client", client_meeting_at_delete)

    results = await asyncio.gather(
        tm.delete_tenant_internal(first), tm.delete_tenant_internal(second)
    )

    assert [result["status"] for result in results] == ["deleted", "deleted"]
    assert together.broken is False
    assert sorted(batches) == sorted(
        [sorted(_ingest_keys(first)), sorted(_ingest_keys(second))]
    )
    assert bucket_keys(minio, ingest_bucket) == _ingest_keys(bystander)
    assert _error_lines(caplog) == []
    assert (
        tenant_delete_pending(store, first),
        tenant_delete_pending(store, second),
    ) == (False, False)


def _annotation_request(span_id: str, tenant_id: str) -> AnnotationRequest:
    from datetime import datetime, timezone

    from cogniverse_evaluation.evaluators.routing_evaluator import RoutingOutcome

    return AnnotationRequest(
        span_id=span_id,
        timestamp=datetime(2026, 9, 1, 11, tzinfo=timezone.utc),
        query=f"what did {tenant_id} ask",
        chosen_agent="search_agent",
        routing_confidence=0.3,
        outcome=RoutingOutcome.AMBIGUOUS,
        priority=AnnotationPriority.HIGH,
        reason="low routing confidence",
        context={},
        tenant_id=tenant_id,
    )


async def _queue_requests(queue: AnnotationQueue, tenant_id: str) -> list:
    """Three requests of the tenant: one pending, one assigned, one
    completed; returns their span ids."""
    tenant_queue = queue.for_tenant(tenant_id)
    spans = [f"{tenant_id}-pending", f"{tenant_id}-assigned", f"{tenant_id}-done"]
    await tenant_queue.enqueue_batch(
        [_annotation_request(span, tenant_id) for span in spans]
    )
    await tenant_queue.assign(spans[1], reviewer="alice")
    await tenant_queue.complete(spans[2], label="correct")
    return spans


async def _queued(queue: AnnotationQueue, tenant_id: str, spans: list) -> tuple:
    """The tenant's queue statistics and each span's status, or None."""
    tenant_queue = queue.for_tenant(tenant_id)
    requests = [await tenant_queue.get(span) for span in spans]
    return (
        await tenant_queue.statistics(),
        [None if request is None else request.status for request in requests],
    )


_THREE_QUEUED = (
    {
        "total": 3,
        "by_status": {"pending": 1, "assigned": 1, "completed": 1},
        "by_priority": {"high": 3},
    },
    [AnnotationStatus.PENDING, AnnotationStatus.ASSIGNED, AnnotationStatus.COMPLETED],
)
_NONE_QUEUED = ({"total": 0, "by_status": {}, "by_priority": {}}, [None] * 3)


@pytest.mark.ci_fast
@pytest.mark.asyncio
async def test_a_delete_removes_the_tenants_queued_annotations_and_no_others(
    wired_tenant_manager, annotation_queue, caplog
):
    """The tenant's queued annotation requests go, whatever their status;
    those of a tenant whose id its own id begins, and of a tenant in its
    organization, stay."""
    from cogniverse_core.common.tenant_utils import tenant_delete_pending

    tenant_id = _unique_tenant()
    neighbour = f"{tenant_id}0"
    sibling = f"{tenant_id.split(':')[0]}:t2"
    queued = {
        owner: await _queue_requests(annotation_queue, owner)
        for owner in (tenant_id, neighbour, sibling)
    }
    await _create_bare_tenant(tenant_id)
    caplog.set_level(logging.INFO, logger=tm.logger.name)

    result = await tm.delete_tenant_internal(tenant_id)

    assert result["status"] == "deleted"
    assert {
        owner: await _queued(annotation_queue, owner, spans)
        for owner, spans in queued.items()
    } == {
        tenant_id: _NONE_QUEUED,
        neighbour: _THREE_QUEUED,
        sibling: _THREE_QUEUED,
    }
    assert (
        f"Deleted 3 queued annotation request(s) of deleted tenant {tenant_id}"
    ) in [record.getMessage() for record in caplog.records]
    assert _error_lines(caplog) == []
    assert (
        tenant_is_deleted(tm._config_manager.store, tenant_id),
        tenant_delete_pending(tm._config_manager.store, tenant_id),
    ) == (True, False)


@pytest.mark.ci_fast
@pytest.mark.asyncio
async def test_a_delete_of_a_tenant_with_only_queued_annotations_removes_them(
    wired_tenant_manager, annotation_queue
):
    """A tenant id with no record, schemas or state, but with queued
    annotation requests, is deleted rather than answered 404."""
    tenant_id = _unique_tenant()
    spans = await _queue_requests(annotation_queue, tenant_id)

    result = await tm.delete_tenant_internal(tenant_id)

    assert (result["status"], result["schemas_deleted"]) == ("deleted", 0)
    assert await _queued(annotation_queue, tenant_id, spans) == _NONE_QUEUED


@pytest.mark.ci_fast
@pytest.mark.asyncio
async def test_an_unreachable_annotation_queue_leaves_the_delete_pending_until_its_retry(
    wired_tenant_manager, cluster_events, own_redis, caplog
):
    """The annotation queue's Redis is paused while the delete runs. The
    delete still drops the tenant, logs at ERROR that its queued requests
    were not removed, and stays pending; its retry, once Redis answers,
    removes them and completes it."""
    from cogniverse_core.common.tenant_utils import tenant_delete_pending
    from cogniverse_runtime.shared_state import connect_shared_state_redis

    url, pause, resume = own_redis
    redis = await connect_shared_state_redis(url, timeout_seconds=1.0)
    queue = AnnotationQueue(redis, key_prefix="test:annotation-queue")
    tm.set_annotation_queue(queue)
    store = tm._config_manager.store
    tenant_id = _unique_tenant()
    neighbour = f"{tenant_id}0"
    try:
        spans = await _queue_requests(queue, tenant_id)
        neighbour_spans = await _queue_requests(queue, neighbour)
        await _create_bare_tenant(tenant_id)
        caplog.set_level(logging.ERROR, logger=tm.logger.name)
        pause()
        try:
            result = await tm.delete_tenant_internal(tenant_id)
        finally:
            resume()
        logged = _error_lines(caplog)
        pending = tenant_delete_pending(store, tenant_id)
        left = await _queued(queue, tenant_id, spans)
        caplog.clear()

        retried = await tm.delete_tenant_internal(tenant_id)

        after = (
            await _queued(queue, tenant_id, spans),
            await _queued(queue, neighbour, neighbour_spans),
        )
    finally:
        await redis.aclose()

    assert (result["status"], result["deleted_schemas"]) == (
        "deleted",
        [_schema_names(tenant_id)[1]],
    )
    assert [message.split(" (", 1)[0] for message in logged] == [
        f"Cannot remove the queued annotation requests of deleted tenant {tenant_id}"
    ]
    assert logged[0].endswith(
        "; the delete stays pending and its retry, or the next create of the "
        "tenant, deletes them"
    ), logged
    assert (pending, left) == (True, _THREE_QUEUED)
    assert retried == {
        "status": "deleted",
        "tenant_full_id": tenant_id,
        "schemas_deleted": 0,
        "deleted_schemas": [],
        "organization_deleted": False,
        "workers_released": [cluster_events.worker_id],
    }
    assert after == (_NONE_QUEUED, _THREE_QUEUED)
    assert _error_lines(caplog) == []
    assert tenant_delete_pending(store, tenant_id) is False


async def _tenant_queue_keys(redis, prefix: str, tenant_id: str) -> list:
    return sorted(
        [key async for key in redis.scan_iter(f"{prefix}:tenant:{tenant_id}:*")]
    )


@pytest.mark.ci_fast
@pytest.mark.asyncio
async def test_a_deleted_tenants_queue_refuses_enqueues_until_it_is_created_again(
    wired_tenant_manager, annotation_queue, annotation_queue_prefix, shared_state_redis
):
    """An annotation cycle enqueueing after the delete cleared the tenant's
    queue is refused and writes nothing; the tenant created again enqueues
    into an empty queue."""
    tenant_id = _unique_tenant()
    spans = await _queue_requests(annotation_queue, tenant_id)
    await _create_bare_tenant(tenant_id)
    tenant_queue = annotation_queue.for_tenant(tenant_id)

    await tm.delete_tenant_internal(tenant_id)
    with pytest.raises(AnnotationTenantDeletedError) as refused:
        await tenant_queue.enqueue(_annotation_request("late", tenant_id))
    left = await _tenant_queue_keys(
        shared_state_redis, annotation_queue_prefix, tenant_id
    )
    await _create_bare_tenant(tenant_id)
    try:
        landed = await tenant_queue.enqueue(_annotation_request("fresh", tenant_id))
        recreated = await _queued(annotation_queue, tenant_id, [*spans, "fresh"])
    finally:
        await tm.delete_tenant_internal(tenant_id)

    assert str(refused.value) == (
        f"Tenant '{tenant_id}' has been deleted; its annotation requests are not "
        "queued until the tenant is created again"
    )
    assert left == []
    assert landed is True
    assert recreated == (
        {"total": 1, "by_status": {"pending": 1}, "by_priority": {"high": 1}},
        [None, None, None, AnnotationStatus.PENDING],
    )


@pytest.mark.ci_fast
@pytest.mark.asyncio
async def test_a_delete_of_nothing_leaves_the_tenant_id_free_to_enqueue(
    wired_tenant_manager, annotation_queue
):
    """A delete that found nothing clears the queue's deletion mark with the
    config store's, so the id enqueues as any other."""
    tenant_id = _unique_tenant()

    with pytest.raises(HTTPException) as missing:
        await tm.delete_tenant_internal(tenant_id)
    landed = await annotation_queue.for_tenant(tenant_id).enqueue(
        _annotation_request("first", tenant_id)
    )

    assert missing.value.status_code == 404
    assert landed is True
    assert tenant_is_deleted(tm._config_manager.store, tenant_id) is False


@pytest.mark.ci_fast
@pytest.mark.asyncio
async def test_a_create_whose_annotation_queue_does_not_answer_leaves_the_tenant_deleted(
    wired_tenant_manager, own_redis
):
    """Creating a deleted tenant again clears the queue's deletion mark
    before the config store's. With the queue's Redis paused the create
    answers 503 and creates nothing: the tenant stays marked deleted in the
    config store. Once Redis answers, the create succeeds and the tenant
    enqueues again."""
    from cogniverse_runtime.shared_state import connect_shared_state_redis

    url, pause, resume = own_redis
    redis = await connect_shared_state_redis(url, timeout_seconds=1.0)
    queue = AnnotationQueue(redis, key_prefix="test:annotation-queue")
    tm.set_annotation_queue(queue)
    store = tm._config_manager.store
    tenant_id = _unique_tenant()
    try:
        await _create_bare_tenant(tenant_id)
        await tm.delete_tenant_internal(tenant_id)
        pause()
        try:
            with pytest.raises(HTTPException) as refused:
                await _create_bare_tenant(tenant_id)
        finally:
            resume()
        marked = tenant_is_deleted(store, tenant_id)
        record = await tm.get_tenant_internal(tenant_id)

        await _create_bare_tenant(tenant_id)
        landed = await queue.for_tenant(tenant_id).enqueue(
            _annotation_request("after", tenant_id)
        )
        await tm.delete_tenant_internal(tenant_id)
    finally:
        await redis.aclose()

    assert (refused.value.status_code, refused.value.detail) == (
        503,
        {
            "error": "annotation_queue_unavailable",
            "message": f"Tenant {tenant_id} was not created: the annotation queue "
            "did not answer while clearing the tenant's deletion mark; retry.",
            "failure": "AnnotationQueueUnavailableError",
            "tenant_id": tenant_id,
        },
    )
    assert (marked, record) == (True, None)
    assert landed is True


async def _seed_ingest_state(redis, tenant_id: str) -> dict:
    """One completed and one in-flight ingest of the tenant, recorded through
    the ingestion queue's own writers; returns the keys they hold and the
    completed run's idempotency key."""
    from cogniverse_runtime.ingestion_worker import idempotency, queue

    done_sha = idempotency.compute_sha(
        f"s3://cogniverse-ingest/{tenant_id}/done.mp4", "video", tenant_id
    )
    queued_sha = idempotency.compute_sha(
        f"s3://cogniverse-ingest/{tenant_id}/queued.mp4", "video", tenant_id
    )
    done_id, queued_id = (f"ingest_{uuid.uuid4().hex}" for _ in range(2))
    for sha, ingest_id in ((done_sha, done_id), (queued_sha, queued_id)):
        assert (
            await idempotency.claim_inflight(
                redis, sha, ingest_id, 3600, tenant_id=tenant_id
            )
            is None
        )
        await queue.publish_status(
            redis, ingest_id, {"state": "queued"}, tenant_id=tenant_id
        )
    await queue.increment_active(redis, tenant_id)
    assert await queue.publish_terminal_status(
        redis,
        done_id,
        {"state": "complete", "ingest_id": done_id, "result": {"chunks": 3}},
        tenant_id=tenant_id,
        record_ttl_seconds=3600,
    )
    assert await idempotency.mark_done(
        redis, done_sha, done_id, 3600, tenant_id=tenant_id
    )
    await idempotency.clear_inflight(redis, done_sha)
    keys = {
        f"{idempotency.DONE_KEY_PREFIX}{done_sha}",
        f"{idempotency.INFLIGHT_KEY_PREFIX}{queued_sha}",
        f"{queue.STATUS_STREAM_KEY_PREFIX}{done_id}",
        f"{queue.STATUS_STREAM_KEY_PREFIX}{queued_id}",
        f"{queue.TERMINAL_RECORD_KEY_PREFIX}{done_id}",
        queue.tenant_ingests_key(tenant_id),
        queue.active_key(tenant_id),
    }
    return {"keys": keys, "done_sha": done_sha}


async def _present(redis, keys) -> set:
    return {key for key in keys if await redis.exists(key)}


@pytest.mark.ci_fast
@pytest.mark.asyncio
async def test_a_delete_removes_the_tenants_ingest_state_and_a_create_ingests_afresh(
    wired_tenant_manager, shared_state_redis, caplog
):
    """The tenant's idempotency markers, terminal records, status streams,
    ingest index and active counter go; those of a tenant whose id its own id
    begins, and of a tenant in its organization, stay. Created again, the
    tenant claims the same file as a new ingest instead of finding it
    done."""
    from cogniverse_core.common.tenant_utils import tenant_delete_pending
    from cogniverse_runtime.ingestion_worker import idempotency, queue

    tenant_id = _unique_tenant()
    neighbour = f"{tenant_id}0"
    sibling = f"{tenant_id.split(':')[0]}:t2"
    seeded = {
        owner: await _seed_ingest_state(shared_state_redis, owner)
        for owner in (tenant_id, neighbour, sibling)
    }
    await _create_bare_tenant(tenant_id)
    caplog.set_level(logging.INFO, logger=tm.logger.name)

    result = await tm.delete_tenant_internal(tenant_id)
    left = {
        owner: await _present(shared_state_redis, state["keys"])
        for owner, state in seeded.items()
    }
    marked = await shared_state_redis.exists(queue.tenant_deleted_key(tenant_id))
    await _create_bare_tenant(tenant_id)
    try:
        reclaimed = await idempotency.claim_inflight(
            shared_state_redis,
            seeded[tenant_id]["done_sha"],
            "ingest_again",
            3600,
            tenant_id=tenant_id,
        )
        existing = await idempotency.get_done_ingest_id(
            shared_state_redis, seeded[tenant_id]["done_sha"]
        )
    finally:
        await tm.delete_tenant_internal(tenant_id)
        for owner in (neighbour, sibling):
            await idempotency.delete_tenant_state(shared_state_redis, owner)
            await idempotency.clear_tenant_deleted(shared_state_redis, owner)

    assert result["status"] == "deleted"
    assert left == {
        tenant_id: set(),
        neighbour: seeded[neighbour]["keys"],
        sibling: seeded[sibling]["keys"],
    }
    assert marked == 1
    assert (reclaimed, existing) == (None, None)
    assert (f"Deleted 7 ingest state key(s) of deleted tenant {tenant_id}") in [
        record.getMessage() for record in caplog.records
    ]
    assert _error_lines(caplog) == []
    assert tenant_delete_pending(tm._config_manager.store, tenant_id) is False


@pytest.mark.ci_fast
@pytest.mark.asyncio
async def test_an_unreachable_ingestion_redis_leaves_the_delete_pending_until_its_retry(
    wired_tenant_manager, cluster_events, own_redis, caplog
):
    """The ingestion Redis is paused while the delete runs. The delete still
    drops the tenant, logs at ERROR that its ingest state was not removed,
    and stays pending; its retry, once Redis answers, removes the state and
    completes the delete."""
    from cogniverse_core.common.tenant_utils import tenant_delete_pending
    from cogniverse_runtime.shared_state import connect_shared_state_redis

    url, pause, resume = own_redis
    redis = await connect_shared_state_redis(url, timeout_seconds=1.0)
    tm.set_ingestion_redis(redis)
    store = tm._config_manager.store
    tenant_id = _unique_tenant()
    neighbour = f"{tenant_id}0"
    try:
        seeded = await _seed_ingest_state(redis, tenant_id)
        neighbour_seeded = await _seed_ingest_state(redis, neighbour)
        await _create_bare_tenant(tenant_id)
        caplog.set_level(logging.ERROR, logger=tm.logger.name)
        pause()
        try:
            result = await tm.delete_tenant_internal(tenant_id)
        finally:
            resume()
        logged = _error_lines(caplog)
        pending = tenant_delete_pending(store, tenant_id)
        left = await _present(redis, seeded["keys"])
        caplog.clear()

        retried = await tm.delete_tenant_internal(tenant_id)

        after = (
            await _present(redis, seeded["keys"]),
            await _present(redis, neighbour_seeded["keys"]),
        )
    finally:
        await redis.aclose()

    assert (result["status"], result["deleted_schemas"]) == (
        "deleted",
        [_schema_names(tenant_id)[1]],
    )
    assert [message.split(" (", 1)[0] for message in logged] == [
        f"Cannot remove the ingest state of deleted tenant {tenant_id}"
    ]
    assert logged[0].endswith(
        "; the delete stays pending and its retry, or the next create of the "
        "tenant, deletes it"
    ), logged
    assert (pending, left) == (True, seeded["keys"])
    assert retried == {
        "status": "deleted",
        "tenant_full_id": tenant_id,
        "schemas_deleted": 0,
        "deleted_schemas": [],
        "organization_deleted": False,
        "workers_released": [cluster_events.worker_id],
    }
    assert after == (set(), neighbour_seeded["keys"])
    assert _error_lines(caplog) == []
    assert tenant_delete_pending(store, tenant_id) is False


@pytest.mark.asyncio
async def test_the_worker_graph_store_of_a_recreated_tenant_deploys_its_schema_again(
    wired_tenant_manager, monkeypatch
):
    """The ingestion worker keeps a graph manager per tenant and does not
    receive tenant deletes. After the tenant is deleted, which drops its
    knowledge_graph schema from Vespa, and created again, the worker's next
    graph write deploys the schema again instead of feeding a schema that no
    longer exists. The ColBERT model load is replaced: building a manager
    loads it, and only the Vespa schema is under test here."""
    from types import SimpleNamespace

    from cogniverse_core.common.models.model_loaders import RemoteColBERTLoader
    from cogniverse_runtime.ingestion_worker import worker

    monkeypatch.setattr(
        RemoteColBERTLoader, "load_model", lambda self: (object(), None)
    )
    tenant_id = _unique_tenant()
    graph_schema = f"knowledge_graph_{tenant_id.replace(':', '_')}"
    factory = worker._build_worker_graph_factory(
        tm.get_backend,
        SimpleNamespace(
            get_system_config=lambda: SimpleNamespace(
                inference_service_urls={
                    "colbert_pylate": "http://127.0.0.1:29071",
                    "gliner": "http://127.0.0.1:29071",
                }
            )
        ),
    )
    await _create_bare_tenant(tenant_id)
    try:
        first = await asyncio.to_thread(factory, tenant_id)
        before = _deployed_for(tenant_id)
        await tm.delete_tenant_internal(tenant_id)
        dropped = _deployed_for(tenant_id)
        await _create_bare_tenant(tenant_id)
        second = await asyncio.to_thread(factory, tenant_id)
        after = _deployed_for(tenant_id)
        again = await asyncio.to_thread(factory, tenant_id)
    finally:
        await tm.delete_tenant_internal(tenant_id)

    provenance = _schema_names(tenant_id)[1]
    assert before == sorted([graph_schema, provenance])
    assert dropped == []
    assert after == sorted([graph_schema, provenance])
    assert (second is not first, again is second) == (True, True)
    assert second._schema_name == graph_schema
