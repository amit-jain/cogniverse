"""The A2A agent card must advertise the real loaded agents.

Regression: the card was built from agent_registry.list_agents() BEFORE
config_loader.load_agents() ran, so the registry was empty and skills fell back
to a single 'default' skill. This drives the real main.py lifespan and reads the
mounted card over ASGI.
"""

from __future__ import annotations

import httpx
import pytest
from fastapi import FastAPI

pytestmark = pytest.mark.integration


@pytest.mark.asyncio
async def test_a2a_card_advertises_loaded_agents(monkeypatch, workflow_state_redis_url):
    # Keep the lifespan light: no sandbox connect, no memory lifecycle scan.
    monkeypatch.setenv("REDIS_URL", workflow_state_redis_url)
    monkeypatch.setenv("COGNIVERSE_SANDBOX_POLICY", "disabled")
    monkeypatch.setenv("COGNIVERSE_MEMORY_LIFECYCLE_DISABLED", "1")
    # dspy.configure is once-per-task; stub so a re-run in the module is safe.
    import dspy

    monkeypatch.setattr(dspy, "configure", lambda *a, **kw: None)

    from cogniverse_runtime.main import lifespan

    app = FastAPI()
    async with lifespan(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://test"
        ) as client:
            resp = await client.get("/a2a/.well-known/agent-card.json")

        assert resp.status_code == 200, resp.text[:300]
        body = resp.json()
        skill_ids = {s["id"] for s in body["skills"]}
        # The card must reflect the populated registry, not the 'default' stub.
        assert "search_agent" in skill_ids, skill_ids
        assert "default" not in skill_ids, skill_ids
        assert len(skill_ids) > 1, skill_ids


@pytest.mark.asyncio
async def test_the_schema_migration_runs_after_startup_without_holding_it(
    monkeypatch, workflow_state_redis_url
):
    """The schema migration deploys one package per drifted tenant, so it
    runs once startup completes: the runtime serves while it runs."""
    import asyncio

    import dspy

    from cogniverse_runtime import main as runtime_main

    monkeypatch.setenv("REDIS_URL", workflow_state_redis_url)
    monkeypatch.setenv("COGNIVERSE_SANDBOX_POLICY", "disabled")
    monkeypatch.setenv("COGNIVERSE_MEMORY_LIFECYCLE_DISABLED", "1")
    monkeypatch.setattr(dspy, "configure", lambda *a, **kw: None)
    running = asyncio.Event()
    release = asyncio.Event()
    migrated = []

    async def migration_in_progress(resolve_registry, stop):
        registry = await asyncio.to_thread(resolve_registry)
        migrated.append(type(registry).__name__)
        running.set()
        await release.wait()

    monkeypatch.setattr(runtime_main, "_migrate_drifted_schemas", migration_in_progress)

    app = FastAPI()
    async with runtime_main.lifespan(app):
        await asyncio.wait_for(running.wait(), timeout=5)
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            served = await client.get("/a2a/.well-known/agent-card.json")
        release.set()

    assert migrated == ["SchemaRegistry"]
    assert served.status_code == 200
    assert served.json()["name"] == "Cogniverse Runtime"


@pytest.mark.asyncio
async def test_shutdown_stops_the_background_deploys_before_its_drains(
    monkeypatch, workflow_state_redis_url
):
    """No background deploy may start while shutdown drains: the migration is
    cancelled before the first drain runs."""
    import asyncio

    import dspy

    from cogniverse_runtime import main as runtime_main
    from cogniverse_runtime.routers import agents as agents_router

    monkeypatch.setenv("REDIS_URL", workflow_state_redis_url)
    monkeypatch.setenv("COGNIVERSE_SANDBOX_POLICY", "disabled")
    monkeypatch.setenv("COGNIVERSE_MEMORY_LIFECYCLE_DISABLED", "1")
    monkeypatch.setattr(dspy, "configure", lambda *a, **kw: None)
    running = asyncio.Event()
    order = []

    async def migration_never_done(resolve_registry, stop):
        running.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            order.append(f"migration cancelled, stop set: {stop.is_set()}")
            raise

    async def recording_conversation_drain() -> bool:
        order.append("conversation drain")
        return True

    monkeypatch.setattr(runtime_main, "_migrate_drifted_schemas", migration_never_done)
    monkeypatch.setattr(
        agents_router, "drain_conversation_saves", recording_conversation_drain
    )

    async with runtime_main.lifespan(FastAPI()):
        await asyncio.wait_for(running.wait(), timeout=5)

    assert order == ["migration cancelled, stop set: True", "conversation drain"]


@pytest.mark.asyncio
async def test_shutdown_lands_pending_memory_writes_after_the_a2a_drain(
    monkeypatch, workflow_state_redis_url
):
    """A2A executions finishing during their drain still queue memory writes,
    so the memory-write drain runs after it, within its own budget, and waits
    for a write still in flight."""
    import threading

    import dspy

    from cogniverse_agents import background_memory_writes
    from cogniverse_runtime import main as runtime_main

    monkeypatch.setenv("REDIS_URL", workflow_state_redis_url)
    monkeypatch.setenv("COGNIVERSE_SANDBOX_POLICY", "disabled")
    monkeypatch.setenv("COGNIVERSE_MEMORY_LIFECYCLE_DISABLED", "1")
    monkeypatch.setattr(dspy, "configure", lambda *a, **kw: None)
    order = []
    release = threading.Event()

    def held_write():
        assert release.wait(10) is True
        order.append("memory write landed")

    real_close = runtime_main._SharedA2AProtocol.close
    real_drain = background_memory_writes.drain_background_memory_writes

    async def recording_close(self):
        await real_close(self)
        order.append("a2a drained")

    async def recording_drain(timeout_s):
        order.append(f"memory drain {timeout_s}")
        threading.Timer(0.3, release.set).start()
        return await real_drain(timeout_s)

    monkeypatch.setattr(runtime_main._SharedA2AProtocol, "close", recording_close)
    monkeypatch.setattr(
        background_memory_writes, "drain_background_memory_writes", recording_drain
    )

    async with runtime_main.lifespan(FastAPI()):
        queued = background_memory_writes.get_background_memory_writer().submit(
            held_write, tenant_id="acme:acme", agent_name="search_plan_agent"
        )

    assert queued is True
    assert order == [
        "a2a drained",
        f"memory drain {background_memory_writes.MEMORY_WRITE_DRAIN_TIMEOUT_S}",
        "memory write landed",
    ]


@pytest.mark.asyncio
@pytest.mark.ci_fast
@pytest.mark.parametrize("sandbox_policy", ["optional", "disabled"])
async def test_an_agent_registered_at_its_own_address_is_called_under_the_runtimes_policy(
    monkeypatch, workflow_state_redis_url, sandbox_policy
):
    """The runtime as its entrypoint wires it: an agent registered over HTTP
    at an address the shipped policy does not allow is refused while the
    sandbox policy is on and called while it is off, and shutdown closes the
    client those calls share."""
    import json
    import uuid

    import dspy

    from cogniverse_runtime import main as runtime_main
    from cogniverse_runtime.registered_agent_calls import RegisteredAgentCallError
    from cogniverse_runtime.routers import agents as agents_router
    from tests.utils.recorded_endpoints import registered_agent_service

    monkeypatch.setenv("REDIS_URL", workflow_state_redis_url)
    monkeypatch.setenv("COGNIVERSE_SANDBOX_POLICY", sandbox_policy)
    monkeypatch.setenv("COGNIVERSE_MEMORY_LIFECYCLE_DISABLED", "1")
    monkeypatch.setattr(dspy, "configure", lambda *a, **kw: None)
    name = f"notes_agent_{uuid.uuid4().hex[:8]}"
    answer = {
        "status": "success",
        "agent": name,
        "result": {"result": "Two notes give port 8090."},
    }
    app = FastAPI()
    app.include_router(agents_router.router, prefix="/agents")

    with registered_agent_service((200, json.dumps(answer).encode())) as (
        url,
        requests,
    ):
        address = url.removeprefix("http://")
        async with runtime_main.lifespan(app):
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://runtime"
            ) as client:
                registered = await client.post(
                    "/agents/register",
                    json={
                        "name": name,
                        "url": url,
                        "capabilities": ["note_reading"],
                        "process_endpoint": "/tasks/send",
                        "timeout": 10,
                        "description": "Reads the tenant's notes.",
                    },
                )
                processed = await client.post(
                    f"/agents/{name}/process",
                    json={
                        "agent_name": name,
                        "query": "what do the notes say about the port",
                        "context": {"tenant_id": "acme:acme", "request_id": "req-7"},
                    },
                )
                removed = await client.delete(f"/agents/{name}")
            dispatcher = agents_router._dispatcher
            endpoint = dispatcher._registry.get_agent("search_agent")
        with pytest.raises(RegisteredAgentCallError) as after_shutdown:
            await dispatcher._registered_agents.call(endpoint, "asked late", {})

    assert registered.status_code == 201
    assert removed.status_code == 200
    assert (processed.status_code, processed.json(), len(requests)) == {
        "optional": (
            502,
            {
                "detail": {
                    "error": "registered_agent_unavailable",
                    "message": (
                        f"Agent '{name}', served at {address}, gave no usable "
                        "reply (egress_denied)."
                    ),
                    "failure": "RegisteredAgentCallError",
                    "agent": name,
                    "address": address,
                    "kind": "egress_denied",
                    "request_id": "req-7",
                }
            },
            0,
        ),
        "disabled": (200, {**answer, "answer": "Two notes give port 8090."}, 1),
    }[sandbox_policy]
    assert after_shutdown.value.kind == "closed"
