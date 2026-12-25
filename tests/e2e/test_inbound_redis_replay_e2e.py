"""A session's messages are kept in Redis, outside the runtime pod.

A request the gateway answers in steps registers its session in Redis;
messages sent to it are stored there, survive the pod and are removed when
the request ends.

Requires:
* k3d cluster running cogniverse-runtime with ``REDIS_URL`` env set
  (default in the chart — points at ``cogniverse-redis``).
* ``COGNIVERSE_TEST_REDIS_URL`` env (default
  ``redis://localhost:26379/0``) reachable via kubectl port-forward
  or NodePort.
"""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import threading
import time
import uuid

import httpx
import pytest
import redis.asyncio as aioredis

from tests.e2e.cluster import KUBECTL_CONTEXT, PLANNED_PROCESS_TIMEOUT_S

RUNTIME_BASE = os.environ.get("COGNIVERSE_RUNTIME_BASE", "http://localhost:33000")
REDIS_URL = os.environ.get("COGNIVERSE_TEST_REDIS_URL", "redis://localhost:26379/0")
_CONSTRAINT_TEXT = "focus on safety equipment"
_TENANT = "flywheel_org:production"


async def _redis_reachable() -> bool:
    try:
        r = aioredis.from_url(REDIS_URL, decode_responses=True)
        await r.ping()
        await r.aclose()
        return True
    except Exception:
        return False


def _runtime_reachable() -> bool:
    try:
        with httpx.Client(timeout=2.0) as c:
            r = c.get(f"{RUNTIME_BASE}/health")
        return r.status_code == 200
    except Exception:
        return False


def _redis_reachable_sync() -> bool:
    """Loop-free reachability probe.

    Uses the sync redis client — running the async probe here explodes
    under pytest-asyncio's already-running suite loop ("asyncio.run()
    cannot be called from a running event loop").
    """
    import redis as sync_redis

    try:
        r = sync_redis.Redis.from_url(REDIS_URL, socket_connect_timeout=3)
        try:
            return bool(r.ping())
        finally:
            r.close()
    except Exception:
        return False


pytestmark = [pytest.mark.e2e]


@pytest.fixture(scope="module", autouse=True)
def _redis_port_forward():
    """Ensure Redis is reachable at REDIS_URL, port-forwarding it ourselves.

    Requiring a manually started `kubectl port-forward` made these tests
    skip in every unattended full-suite run — the test owns its tunnel
    now. An already-reachable Redis (external forward or real service)
    is used as-is and left untouched.
    """
    if _redis_reachable_sync():
        yield
        return

    import re

    port_match = re.search(r":(\d+)/", REDIS_URL)
    local_port = port_match.group(1) if port_match else "26379"
    proc = subprocess.Popen(
        [
            "kubectl",
            "--context",
            KUBECTL_CONTEXT,
            "-n",
            "cogniverse",
            "port-forward",
            "svc/cogniverse-redis",
            f"{local_port}:6379",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        deadline = time.time() + 30
        while time.time() < deadline:
            if _redis_reachable_sync():
                break
            time.sleep(0.5)
        else:
            pytest.fail(
                f"Redis not reachable at {REDIS_URL} within 30s of starting "
                "kubectl port-forward svc/cogniverse-redis"
            )
        yield
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()


class _Asked:
    """One gateway request running beside the test, its answer always
    written so it runs in steps and opens its session."""

    def __init__(self, session_id: str) -> None:
        self.session_id = session_id
        self.status: int | None = None
        self.error: list[BaseException] = []
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        try:
            with httpx.Client(timeout=PLANNED_PROCESS_TIMEOUT_S) as c:
                r = c.post(
                    f"{RUNTIME_BASE}/agents/gateway_agent/process",
                    json={
                        "agent_name": "gateway_agent",
                        "query": "what is bear grylls saying",
                        "context": {"tenant_id": _TENANT, "answer": "always"},
                        "top_k": 5,
                        "session_id": self.session_id,
                    },
                )
            self.status = r.status_code
        except BaseException as exc:
            self.error.append(exc)

    async def registered_tenant(self, redis) -> str | None:
        """The tenant Redis holds the session under, read until the request
        registers it or ends."""
        deadline = time.time() + 120
        while time.time() < deadline:
            tenant = await redis.get(f"session:{self.session_id}:tenant")
            if tenant is not None or not self._thread.is_alive():
                return tenant
            await asyncio.sleep(0.02)
        return None

    def finished(self) -> int | None:
        self._thread.join(timeout=PLANNED_PROCESS_TIMEOUT_S + 30)
        assert not self._thread.is_alive(), "the request did not finish"
        assert self.error == [], self.error
        return self.status


@pytest.mark.asyncio
async def test_a_running_request_registers_its_session_in_redis():
    session_id = f"e2e-redis-detect-{uuid.uuid4().hex[:8]}"
    redis = aioredis.from_url(REDIS_URL, decode_responses=True)
    asked = _Asked(session_id)

    registered = await asked.registered_tenant(redis)
    status = asked.finished()
    await redis.aclose()

    assert registered == _TENANT
    assert status == 200


@pytest.mark.asyncio
async def test_a_message_sent_to_a_running_request_is_stored_in_redis():
    """The message is in the session's Redis list until the request reads
    it; a request that read it first has emptied the list."""
    session_id = f"e2e-redis-replay-{uuid.uuid4().hex[:8]}"
    redis = aioredis.from_url(REDIS_URL, decode_responses=True)
    asked = _Asked(session_id)

    registered = await asked.registered_tenant(redis)
    with httpx.Client(timeout=10.0) as c:
        told = c.post(
            f"{RUNTIME_BASE}/agents/gateway_agent/message",
            json={
                "session_id": session_id,
                "tenant_id": _TENANT,
                "role": "user",
                "content": _CONSTRAINT_TEXT,
                "tags": ["constraint"],
            },
        )
    stored = await redis.lrange(f"inbound:{_TENANT}:{session_id}", 0, -1)
    status = asked.finished()
    await redis.aclose()

    assert registered == _TENANT
    assert told.status_code == 202, told.text
    assert [json.loads(item)["content"] for item in stored] in (
        [_CONSTRAINT_TEXT],
        [],
    ), stored
    assert status == 200


@pytest.mark.asyncio
async def test_a_finished_request_leaves_nothing_of_its_session_in_redis():
    session_id = f"e2e-redis-cleanup-{uuid.uuid4().hex[:8]}"
    redis = aioredis.from_url(REDIS_URL, decode_responses=True)
    asked = _Asked(session_id)

    registered = await asked.registered_tenant(redis)
    status = asked.finished()
    marker = await redis.get(f"session:{session_id}:tenant")
    kept = await redis.llen(f"inbound:{_TENANT}:{session_id}")
    await redis.aclose()

    assert registered == _TENANT
    assert status == 200
    assert marker is None
    assert kept == 0


@pytest.mark.asyncio
async def test_constraint_buffered_in_redis_survives_pod_restart():
    """A session holds a pending message in Redis; the runtime pod is
    killed; the new pod comes up with the same Redis and the message is
    still in the inbound list.

    Strong assertion: after ``kubectl delete pod`` mid-flight, the
    inbound list under ``inbound:<tenant>:<session>`` still
    contains the constraint payload — proving Redis truly
    persists messages across pod death (the canonical
    durability contract).
    """
    session_id = f"e2e-replay-kill-{uuid.uuid4().hex[:8]}"

    # Direct Redis path: register the session ourselves via Redis to
    # control timing exactly (the /process call has variable
    # planning latency). The runtime's REDIS_URL must point at the
    # same Redis we're talking to; we already verified that.
    redis = aioredis.from_url(REDIS_URL, decode_responses=True)

    # Register a session in Redis directly, as a request's
    # get_or_create_queue does on the first pod.
    await redis.set(f"session:{session_id}:tenant", _TENANT, ex=3600, nx=True)

    # Enqueue a constraint via the HTTP route (which writes to Redis).
    with httpx.Client(timeout=10.0) as c:
        mr = c.post(
            f"{RUNTIME_BASE}/agents/gateway_agent/message",
            json={
                "session_id": session_id,
                "tenant_id": _TENANT,
                "role": "user",
                "content": _CONSTRAINT_TEXT,
                "tags": ["constraint"],
            },
        )
    assert mr.status_code == 202, f"POST failed: {mr.text}"

    list_key = f"inbound:{_TENANT}:{session_id}"
    raw_before = await redis.lrange(list_key, 0, -1)
    assert len(raw_before) == 1
    item_before = json.loads(raw_before[0])
    assert item_before["content"] == _CONSTRAINT_TEXT

    # Kill the runtime pod (simulates Argo workflow pod death).
    subprocess.run(
        [
            "kubectl",
            "--context",
            KUBECTL_CONTEXT,
            "-n",
            "cogniverse",
            "delete",
            "pod",
            "-l",
            "app.kubernetes.io/component=runtime",
            "--wait=true",
        ],
        check=True,
        capture_output=True,
    )

    # Wait for the new pod to be ready.
    subprocess.run(
        [
            "kubectl",
            "--context",
            KUBECTL_CONTEXT,
            "-n",
            "cogniverse",
            "wait",
            "--for=condition=Ready",
            "pod",
            "-l",
            "app.kubernetes.io/component=runtime",
            "--timeout=180s",
        ],
        check=True,
        capture_output=True,
    )

    # Redis state MUST still hold the constraint — the strong Phase
    # 3 durability assertion.
    raw_after = await redis.lrange(list_key, 0, -1)
    assert len(raw_after) == 1, (
        f"constraint vanished from Redis after pod kill; expected 1 "
        f"item under {list_key}, got {len(raw_after)}"
    )
    item_after = json.loads(raw_after[0])
    assert item_after["content"] == _CONSTRAINT_TEXT
    # And the active-marker survived too (TTL hadn't expired).
    assert await redis.get(f"session:{session_id}:tenant") == _TENANT

    # Cleanup — wipe the test session from Redis.
    await redis.delete(list_key)
    await redis.delete(f"session:{session_id}:tenant")
    await redis.aclose()
