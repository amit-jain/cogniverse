"""The annotation queue every runtime process shares, against a real Redis.

Each queue under test gets its own key prefix. A second ``AnnotationQueue``
on its own client stands in for another runtime process: it shares nothing
with the first but Redis. Every request belongs to one tenant; ``queue`` is
tenant ``TENANT``'s view of the queue and ``other`` tenant ``OTHER``'s.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import socket
import subprocess
import sys
import time
import uuid
from datetime import datetime, timedelta, timezone

import pytest
from redis.asyncio import Redis

from cogniverse_agents.routing.annotation_agent import (
    AnnotationPriority,
    AnnotationRequest,
    AnnotationStatus,
)
from cogniverse_agents.routing.annotation_queue import (
    AnnotationCompletionInProgressError,
    AnnotationQueue,
    AnnotationQueueFullError,
    AnnotationQueueUnavailableError,
    AnnotationTenantDeletedError,
    EnqueueOutcome,
)
from cogniverse_evaluation.evaluators.routing_evaluator import RoutingOutcome
from cogniverse_runtime.shared_state import connect_shared_state_redis

pytestmark = [
    pytest.mark.integration,
    pytest.mark.ci_fast,
    pytest.mark.no_shared_vespa,
    pytest.mark.asyncio,
]

T0 = datetime(2026, 9, 1, 12, 0, 0, tzinfo=timezone.utc)
TENANT = "acme:acme"
OTHER = "globex:globex"


class Clock:
    def __init__(self, now: datetime = T0):
        self.now = now

    def __call__(self) -> datetime:
        return self.now

    def advance(self, **delta) -> None:
        self.now += timedelta(**delta)


def _request(
    span_id: str,
    priority: AnnotationPriority = AnnotationPriority.MEDIUM,
    timestamp: datetime = T0 - timedelta(hours=1),
    **fields,
) -> AnnotationRequest:
    return AnnotationRequest(
        span_id=span_id,
        timestamp=timestamp,
        query=fields.pop("query", "find clips of animals"),
        chosen_agent="search_agent",
        routing_confidence=fields.pop("routing_confidence", 0.42),
        outcome=RoutingOutcome.AMBIGUOUS,
        priority=priority,
        reason="low confidence",
        context=fields.pop("context", {}),
        tenant_id=fields.pop("tenant_id", TENANT),
        **fields,
    )


@pytest.fixture
def prefix():
    return f"test:annotation-queue:{uuid.uuid4().hex}"


@pytest.fixture
def clock():
    return Clock()


@pytest.fixture
def store(shared_state_redis, prefix, clock):
    return AnnotationQueue(shared_state_redis, key_prefix=prefix, clock=clock)


@pytest.fixture
def queue(store):
    return store.for_tenant(TENANT)


@pytest.fixture
def other(store):
    return store.for_tenant(OTHER)


@pytest.fixture
async def peer_redis(shared_state_redis_url):
    client = await connect_shared_state_redis(shared_state_redis_url)
    yield client
    await client.aclose()


@pytest.fixture
def peer(peer_redis, prefix, clock):
    """The same tenant's queue as another process sees it."""
    return AnnotationQueue(peer_redis, key_prefix=prefix, clock=clock).for_tenant(
        TENANT
    )


class TestEnqueue:
    async def test_a_request_round_trips_every_field_to_another_process(
        self, queue, peer
    ):
        request = _request(
            "span-1",
            context={"tags": [], "nested": {"ids": [1, 2]}, "empty": {}},
            routing_confidence=0.1 + 0.2,
            tenant_id="acme:acme",
            agent_type="search",
        )

        assert await queue.enqueue(request) is True

        stored = await peer.get("span-1")
        assert stored.to_dict() == {
            "span_id": "span-1",
            "timestamp": "2026-09-01T11:00:00+00:00",
            "query": "find clips of animals",
            "chosen_agent": "search_agent",
            "routing_confidence": 0.1 + 0.2,
            "outcome": "ambiguous",
            "priority": "medium",
            "reason": "low confidence",
            "context": {"tags": [], "nested": {"ids": [1, 2]}, "empty": {}},
            "status": "pending",
            "assigned_to": None,
            "assigned_at": None,
            "sla_deadline": None,
            "completed_at": None,
            "label": None,
            "agent_type": "search",
            "tenant_id": "acme:acme",
        }

    async def test_an_enqueued_request_enters_pending_unassigned(self, queue):
        request = _request("span-1", label="correct_routing")
        request.status = AnnotationStatus.COMPLETED
        request.assigned_to = "alice"

        await queue.enqueue(request)

        stored = await queue.get("span-1")
        assert (stored.status, stored.assigned_to, stored.label) == (
            AnnotationStatus.PENDING,
            None,
            "correct_routing",
        )

    async def test_a_batch_skips_spans_already_queued_or_repeated(self, queue):
        assert await queue.enqueue(_request("span-0")) is True
        assert await queue.enqueue(_request("span-0")) is False

        outcome = await queue.enqueue_batch(
            [
                _request("span-0"),
                _request("span-1"),
                _request("span-2"),
                _request("span-1"),
            ]
        )

        assert outcome == EnqueueOutcome(enqueued=2, total=3)

    async def test_statistics_count_by_status_and_priority(self, queue):
        await queue.enqueue_batch(
            [
                _request("s1", AnnotationPriority.HIGH),
                _request("s2", AnnotationPriority.MEDIUM),
                _request("s3", AnnotationPriority.LOW),
                _request("s4", AnnotationPriority.LOW),
            ]
        )
        await queue.assign("s1", reviewer="alice")
        await queue.complete("s2")

        assert await queue.statistics() == {
            "total": 4,
            "by_status": {"pending": 2, "assigned": 1, "completed": 1},
            "by_priority": {"high": 1, "medium": 1, "low": 2},
        }

    async def test_an_empty_queue_has_zero_statistics(self, queue):
        snapshot = await queue.snapshot()

        assert snapshot.statistics == {"total": 0, "by_status": {}, "by_priority": {}}
        assert (snapshot.pending, snapshot.assigned, snapshot.expired) == ([], [], [])
        assert await queue.get("missing") is None

    async def test_pending_requests_list_by_priority_then_timestamp(self, queue):
        await queue.enqueue_batch(
            [
                _request("low-old", AnnotationPriority.LOW, T0 - timedelta(hours=9)),
                _request("med-new", AnnotationPriority.MEDIUM, T0 - timedelta(hours=1)),
                _request("high-new", AnnotationPriority.HIGH, T0 - timedelta(hours=1)),
                _request("med-old", AnnotationPriority.MEDIUM, T0 - timedelta(hours=5)),
                _request("high-old", AnnotationPriority.HIGH, T0 - timedelta(hours=3)),
            ]
        )

        snapshot = await queue.snapshot(limit=4)

        assert [r.span_id for r in snapshot.pending] == [
            "high-old",
            "high-new",
            "med-old",
            "med-new",
        ]

    async def test_a_batch_past_the_open_cap_is_refused_whole(
        self, shared_state_redis, prefix, clock
    ):
        queue = AnnotationQueue(
            shared_state_redis, key_prefix=prefix, clock=clock, max_open=3
        ).for_tenant(TENANT)
        await queue.enqueue_batch([_request("open-1"), _request("open-2")])

        with pytest.raises(AnnotationQueueFullError) as refused:
            await queue.enqueue_batch([_request("new-1"), _request("new-2")])

        assert str(refused.value) == (
            "annotation queue of tenant acme:acme holds 2 open requests; adding "
            "this batch would pass the limit of 3"
        )
        assert await queue.get("new-1") is None
        assert (await queue.statistics())["total"] == 2
        assert await queue.enqueue_batch(
            [_request("open-1"), _request("new-1")]
        ) == EnqueueOutcome(enqueued=1, total=3)


class TestAssign:
    async def test_assign_records_reviewer_and_deadline(self, queue, peer):
        await queue.enqueue(_request("span-1"))

        assigned = await queue.assign("span-1", reviewer="bob", sla_hours=48)

        assert assigned.to_dict() == (await peer.get("span-1")).to_dict()
        assert (
            assigned.status,
            assigned.assigned_to,
            assigned.assigned_at,
            assigned.sla_deadline,
        ) == (AnnotationStatus.ASSIGNED, "bob", T0, T0 + timedelta(hours=48))
        snapshot = await peer.snapshot()
        assert [r.span_id for r in snapshot.assigned] == ["span-1"]
        assert snapshot.pending == []

    async def test_the_default_sla_follows_priority(self, queue):
        await queue.enqueue_batch(
            [
                _request("high", AnnotationPriority.HIGH),
                _request("medium", AnnotationPriority.MEDIUM),
                _request("low", AnnotationPriority.LOW),
            ]
        )

        deadlines = [
            (await queue.assign(span, reviewer="alice")).sla_deadline
            for span in ("high", "medium", "low")
        ]

        assert deadlines == [
            T0 + timedelta(hours=4),
            T0 + timedelta(hours=24),
            T0 + timedelta(hours=72),
        ]

    async def test_assign_of_a_missing_span_raises_key_error(self, queue):
        with pytest.raises(KeyError) as missing:
            await queue.assign("nonexistent", reviewer="alice")

        assert missing.value.args == ("Span nonexistent not found in annotation queue",)

    async def test_assign_of_an_assigned_span_raises_value_error(self, queue):
        await queue.enqueue(_request("span-1"))
        await queue.assign("span-1", reviewer="alice")

        with pytest.raises(ValueError) as refused:
            await queue.assign("span-1", reviewer="bob")

        assert str(refused.value) == "Cannot assign span span-1: status is assigned"
        assert (await queue.get("span-1")).assigned_to == "alice"


class TestComplete:
    async def test_complete_from_assigned_records_label_and_time(
        self, queue, peer, clock
    ):
        await queue.enqueue(_request("span-1"))
        await queue.assign("span-1", reviewer="alice")
        clock.advance(minutes=5)

        completed = await queue.complete("span-1", label="correct_routing")

        assert completed.to_dict() == (await peer.get("span-1")).to_dict()
        assert (completed.status, completed.label, completed.completed_at) == (
            AnnotationStatus.COMPLETED,
            "correct_routing",
            T0 + timedelta(minutes=5),
        )
        assert (await peer.statistics())["by_status"] == {"completed": 1}

    async def test_complete_from_pending_without_label(self, queue):
        await queue.enqueue(_request("span-1"))

        completed = await queue.complete("span-1")

        assert (completed.status, completed.label) == (AnnotationStatus.COMPLETED, None)

    async def test_complete_of_a_completed_span_raises(self, queue):
        await queue.enqueue(_request("span-1"))
        await queue.complete("span-1")

        with pytest.raises(ValueError) as refused:
            await queue.complete("span-1")

        assert str(refused.value) == "Cannot complete span span-1: status is completed"

    async def test_complete_of_a_missing_span_raises_key_error(self, queue):
        with pytest.raises(KeyError) as missing:
            await queue.complete("nonexistent")

        assert missing.value.args == ("Span nonexistent not found in annotation queue",)

    async def test_a_held_claim_refuses_a_second_completion(self, queue, peer):
        await queue.enqueue(_request("span-1"))
        claim = await queue.begin_completion("span-1")

        with pytest.raises(AnnotationCompletionInProgressError) as busy:
            await peer.begin_completion("span-1")

        assert str(busy.value) == "Span span-1 is being completed by another request"
        await queue.abandon_completion(claim)
        retry = await peer.begin_completion("span-1")
        completed = await peer.finish_completion(retry, "wrong_routing")
        assert (completed.status, completed.label) == (
            AnnotationStatus.COMPLETED,
            "wrong_routing",
        )

    async def test_a_lapsed_claim_frees_the_request_and_loses_its_finish(
        self, shared_state_redis, peer_redis, prefix, clock
    ):
        first = AnnotationQueue(
            shared_state_redis, key_prefix=prefix, clock=clock, claim_seconds=60
        ).for_tenant(TENANT)
        second = AnnotationQueue(
            peer_redis, key_prefix=prefix, clock=clock, claim_seconds=60
        ).for_tenant(TENANT)
        await first.enqueue(_request("span-1"))
        stale = await first.begin_completion("span-1")
        clock.advance(seconds=61)
        taken = await second.begin_completion("span-1")

        with pytest.raises(AnnotationCompletionInProgressError) as lost:
            await first.finish_completion(stale, "correct_routing")

        assert str(lost.value) == (
            "Span span-1 completion claim lapsed and was taken over"
        )
        completed = await second.finish_completion(taken, "wrong_routing")
        assert completed.label == "wrong_routing"


class TestTimeRules:
    async def test_an_overdue_assignment_expires_on_read(self, queue, peer, clock):
        await queue.enqueue(_request("span-1"))
        await queue.enqueue(_request("span-2"))
        await queue.assign("span-1", reviewer="alice", sla_hours=1)
        await queue.assign("span-2", reviewer="bob", sla_hours=3)
        clock.advance(hours=2)

        snapshot = await peer.snapshot()

        assert [r.span_id for r in snapshot.expired] == ["span-1"]
        assert snapshot.expired[0].status == AnnotationStatus.EXPIRED
        assert [r.span_id for r in snapshot.assigned] == ["span-2"]
        assert snapshot.statistics["by_status"] == {"assigned": 1, "expired": 1}
        with pytest.raises(ValueError) as refused:
            await queue.complete("span-1")
        assert str(refused.value) == "Cannot complete span span-1: status is expired"

    async def test_a_claimed_overdue_assignment_is_not_expired(
        self, shared_state_redis, prefix, clock
    ):
        queue = AnnotationQueue(
            shared_state_redis, key_prefix=prefix, clock=clock, claim_seconds=3 * 3600
        ).for_tenant(TENANT)
        await queue.enqueue(_request("span-1"))
        await queue.assign("span-1", reviewer="alice", sla_hours=1)
        claim = await queue.begin_completion("span-1")
        clock.advance(hours=2)

        snapshot = await queue.snapshot()
        completed = await queue.finish_completion(claim, "correct_routing")

        assert [r.span_id for r in snapshot.assigned] == ["span-1"]
        assert snapshot.expired == []
        assert completed.status == AnnotationStatus.COMPLETED

    async def test_finished_requests_are_removed_after_retention(
        self, shared_state_redis, prefix, clock
    ):
        queue = AnnotationQueue(
            shared_state_redis, key_prefix=prefix, clock=clock, retention_seconds=86400
        ).for_tenant(TENANT)
        await queue.enqueue_batch(
            [
                _request("done", AnnotationPriority.HIGH),
                _request("open", AnnotationPriority.LOW),
            ]
        )
        await queue.complete("done")
        clock.advance(days=1)
        assert (await queue.statistics())["total"] == 2

        clock.advance(milliseconds=1)

        assert await queue.statistics() == {
            "total": 1,
            "by_status": {"pending": 1},
            "by_priority": {"low": 1},
        }
        assert await queue.get("done") is None
        assert (await queue.get("open")).status == AnnotationStatus.PENDING


class TestConcurrentProcesses:
    """Sixteen clients, each with its own connection pool, act at once."""

    CLIENTS = 16

    async def _queues(self, url, prefix, clock):
        clients = [await connect_shared_state_redis(url) for _ in range(self.CLIENTS)]
        return clients, [
            AnnotationQueue(client, key_prefix=prefix, clock=clock).for_tenant(TENANT)
            for client in clients
        ]

    async def test_overlapping_batches_enqueue_each_span_once(
        self, shared_state_redis_url, prefix, clock
    ):
        clients, queues = await self._queues(shared_state_redis_url, prefix, clock)
        barrier = asyncio.Barrier(self.CLIENTS)
        spans = [f"span-{i}" for i in range(10)]

        async def enqueue(index, queue):
            batch = [
                _request(span) for span in spans[index % 10 :] + spans[: index % 10]
            ]
            await barrier.wait()
            return await queue.enqueue_batch(batch)

        try:
            outcomes = await asyncio.gather(
                *(enqueue(i, q) for i, q in enumerate(queues))
            )
            statistics = await queues[0].statistics()
        finally:
            for client in clients:
                await client.aclose()

        assert sum(outcome.enqueued for outcome in outcomes) == 10
        assert statistics == {
            "total": 10,
            "by_status": {"pending": 10},
            "by_priority": {"medium": 10},
        }

    async def test_concurrent_assigns_admit_exactly_one(
        self, shared_state_redis_url, prefix, clock
    ):
        clients, queues = await self._queues(shared_state_redis_url, prefix, clock)
        await queues[0].enqueue(_request("span-1"))
        barrier = asyncio.Barrier(self.CLIENTS)

        async def assign(index, queue):
            await barrier.wait()
            try:
                return (await queue.assign("span-1", reviewer=f"r{index}")).assigned_to
            except ValueError as refused:
                return str(refused)

        try:
            answers = await asyncio.gather(
                *(assign(i, q) for i, q in enumerate(queues))
            )
            stored = await queues[0].get("span-1")
        finally:
            for client in clients:
                await client.aclose()

        winners = [a for a in answers if not a.startswith("Cannot")]
        assert len(winners) == 1
        assert sorted(a for a in answers if a.startswith("Cannot")) == [
            "Cannot assign span span-1: status is assigned"
        ] * (self.CLIENTS - 1)
        assert stored.assigned_to == winners[0]

    async def test_concurrent_completions_admit_exactly_one_claim(
        self, shared_state_redis_url, prefix, clock
    ):
        clients, queues = await self._queues(shared_state_redis_url, prefix, clock)
        await queues[0].enqueue(_request("span-1"))
        barrier = asyncio.Barrier(self.CLIENTS)

        async def begin(queue):
            await barrier.wait()
            try:
                return await queue.begin_completion("span-1")
            except AnnotationCompletionInProgressError as busy:
                return str(busy)

        try:
            answers = await asyncio.gather(*(begin(q) for q in queues))
            claims = [a for a in answers if not isinstance(a, str)]
            completed = await queues[0].finish_completion(claims[0], "correct_routing")
        finally:
            for client in clients:
                await client.aclose()

        assert len(claims) == 1
        assert [a for a in answers if isinstance(a, str)] == [
            "Span span-1 is being completed by another request"
        ] * (self.CLIENTS - 1)
        assert completed.label == "correct_routing"


class _GatedStorage:
    """Stands in for the telemetry write of a reviewer's label.

    Records every write; a write waits for ``release`` once ``hold`` is set,
    runs ``during`` first when given, and raises when ``fail`` is set.
    """

    writes: list = []
    hold = False
    fail = False
    during = None
    entered: asyncio.Event
    release: asyncio.Event

    def __init__(self, tenant_id, agent_type="routing"):
        self.tenant_id = tenant_id

    @classmethod
    def reset(cls) -> None:
        cls.writes = []
        cls.hold = False
        cls.fail = False
        cls.during = None
        cls.entered = asyncio.Event()
        cls.release = asyncio.Event()

    async def store_human_annotation(
        self, span_id, label, reasoning, suggested_agent=None, annotator_id="human"
    ):
        type(self).entered.set()
        if type(self).hold:
            await type(self).release.wait()
        if type(self).during is not None:
            await asyncio.to_thread(type(self).during)
        if type(self).fail:
            raise RuntimeError("telemetry backend down")
        type(self).writes.append((self.tenant_id, span_id, label.value, annotator_id))
        return True


@pytest.fixture
def storage(monkeypatch):
    _GatedStorage.reset()
    monkeypatch.setattr(
        "cogniverse_agents.routing.annotation_storage.AnnotationStorage",
        _GatedStorage,
    )
    return _GatedStorage


@pytest.fixture
def route():
    """The runtime's agents router; ``route(store)`` serves ``store``."""
    import httpx
    from fastapi import FastAPI

    from cogniverse_runtime.routers import agents as agents_router

    app = FastAPI()
    app.include_router(agents_router.router, prefix="/agents")
    previous = agents_router._annotation_queue

    def serve(store: AnnotationQueue) -> httpx.AsyncClient:
        agents_router.set_annotation_queue(store)
        return httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://runtime"
        )

    yield serve
    agents_router._annotation_queue = previous


COMPLETE_SPAN_1 = f"/agents/annotations/queue/span-1/complete?tenant_id={TENANT}"


# Run in a fresh interpreter, where the label types have never been imported:
# completes one request with a label while a ticker measures the longest gap
# between turns of the event loop. The label store the route loads is swapped,
# as it loads, for one recording each write.
_FIRST_LABEL_PROBE = """
import asyncio, importlib.abc, importlib.util, json, sys, time
from datetime import datetime, timezone

import httpx
from fastapi import FastAPI

from cogniverse_agents.routing.annotation_agent import (
    AnnotationPriority, AnnotationRequest,
)
from cogniverse_agents.routing.annotation_queue import AnnotationQueue
from cogniverse_evaluation.evaluators.routing_evaluator import RoutingOutcome
from cogniverse_runtime.routers import agents
from cogniverse_runtime.shared_state import connect_shared_state_redis

LABEL_TYPES = "cogniverse_agents.routing.llm_auto_annotator"
LABEL_STORE = "cogniverse_agents.routing.annotation_storage"
WRITES = []


class RecordingStorage:
    def __init__(self, tenant_id, agent_type="routing"):
        self.tenant_id = tenant_id

    async def store_human_annotation(self, span_id, label, reasoning, **_):
        WRITES.append([self.tenant_id, span_id, label.value])
        return True


class SwapLabelStore(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target=None):
        if name != LABEL_STORE:
            return None
        sys.meta_path.remove(self)
        spec = importlib.util.find_spec(name)
        load = spec.loader.exec_module

        def exec_module(module):
            load(module)
            module.AnnotationStorage = RecordingStorage

        spec.loader.exec_module = exec_module
        return spec


sys.meta_path.insert(0, SwapLabelStore())


async def main(url, prefix):
    redis = await connect_shared_state_redis(url)
    store = AnnotationQueue(redis, key_prefix=prefix)
    await store.for_tenant("acme:acme").enqueue(AnnotationRequest(
        span_id="span-1",
        timestamp=datetime(2026, 9, 1, 11, tzinfo=timezone.utc),
        query="find clips of animals",
        chosen_agent="search_agent",
        routing_confidence=0.42,
        outcome=RoutingOutcome.AMBIGUOUS,
        priority=AnnotationPriority.MEDIUM,
        reason="low confidence",
        context={},
        tenant_id="acme:acme",
    ))
    agents.set_annotation_queue(store)
    app = FastAPI()
    app.include_router(agents.router, prefix="/agents")
    loaded_before = LABEL_TYPES in sys.modules
    gaps = []

    async def tick():
        last = time.monotonic()
        while True:
            await asyncio.sleep(0.01)
            now = time.monotonic()
            gaps.append(now - last)
            last = now

    ticker = asyncio.create_task(tick())
    await asyncio.sleep(0.05)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://runtime"
    ) as client:
        answer = await client.post(
            "/agents/annotations/queue/span-1/complete",
            params={"tenant_id": "acme:acme"},
            json={"label": "correct"},
        )
    ticker.cancel()
    await redis.delete(*[key async for key in redis.scan_iter(prefix + ":*")])
    await redis.aclose()
    print(json.dumps({
        "loaded_before": loaded_before,
        "loaded_after": LABEL_TYPES in sys.modules,
        "status": answer.status_code,
        "persisted": answer.json()["persisted"],
        "writes": WRITES,
        "longest_gap_s": round(max(gaps), 3),
    }))


asyncio.run(main(sys.argv[1], sys.argv[2]))
"""


class TestCompleteRoute:
    """``POST /agents/annotations/queue/{span_id}/complete`` claims the request
    before it writes the reviewer's label."""

    async def test_the_first_labelled_completion_keeps_the_event_loop_turning(
        self, shared_state_redis_url, prefix, tmp_path
    ):
        """The label types load litellm on first use, and litellm's import
        fetches its model cost map over the network with a five-second
        timeout. Here that fetch reaches a peer that never answers; the route
        must not hold the loop that serves every other request meanwhile."""
        probe = tmp_path / "first_label_probe.py"
        probe.write_text(_FIRST_LABEL_PROBE)
        env = {
            k: v for k, v in os.environ.items() if k != "LITELLM_LOCAL_MODEL_COST_MAP"
        }

        with socket.socket() as silent_peer:
            silent_peer.bind(("127.0.0.1", 0))
            silent_peer.listen(8)
            env["LITELLM_MODEL_COST_MAP_URL"] = (
                f"http://127.0.0.1:{silent_peer.getsockname()[1]}/costs.json"
            )
            finished = await asyncio.to_thread(
                subprocess.run,
                [sys.executable, str(probe), shared_state_redis_url, prefix],
                capture_output=True,
                text=True,
                timeout=300,
                env=env,
            )

        assert finished.returncode == 0, finished.stderr[-4000:]
        measured = json.loads(finished.stdout.strip().splitlines()[-1])
        assert measured["longest_gap_s"] < 1.0, measured
        assert {k: v for k, v in measured.items() if k != "longest_gap_s"} == {
            "loaded_before": False,
            "loaded_after": True,
            "status": 200,
            "persisted": True,
            "writes": [["acme:acme", "span-1", "correct"]],
        }

    async def test_concurrent_completions_write_one_label(
        self, store, queue, route, storage
    ):
        await queue.enqueue(_request("span-1"))
        storage.hold = True
        body = {"label": "correct", "annotator": "reviewer"}

        async with route(store) as client:
            winner = asyncio.create_task(client.post(COMPLETE_SPAN_1, json=body))
            await storage.entered.wait()
            contenders = [
                asyncio.create_task(client.post(COMPLETE_SPAN_1, json=body))
                for _ in range(15)
            ]
            # Each contender answers while the winner still holds the request.
            _, waiting = await asyncio.wait(contenders, timeout=10)
            storage.release.set()
            won = await winner
            losers = await asyncio.gather(*contenders)

        assert waiting == set()
        assert [(r.status_code, r.json()) for r in losers] == [
            (409, {"detail": "Span span-1 is being completed by another request"})
        ] * 15
        assert won.status_code == 200, won.text
        assert (won.json()["persisted"], won.json()["annotation"]["label"]) == (
            True,
            "correct",
        )
        assert storage.writes == [("acme:acme", "span-1", "correct", "reviewer")]
        assert (await queue.get("span-1")).status == AnnotationStatus.COMPLETED

    async def test_a_failed_label_write_frees_the_request_for_a_retry(
        self, store, queue, route, storage
    ):
        await queue.enqueue(_request("span-1"))
        storage.fail = True

        async with route(store) as client:
            failed = await client.post(COMPLETE_SPAN_1, json={"label": "wrong"})
            status_after_failure = (await queue.get("span-1")).status
            storage.fail = False
            retried = await client.post(COMPLETE_SPAN_1, json={"label": "wrong"})

        assert (failed.status_code, failed.json()) == (
            502,
            {
                "detail": "Annotation could not be persisted to the telemetry "
                "backend; the item remains open for retry."
            },
        )
        assert status_after_failure == AnnotationStatus.PENDING
        assert retried.status_code == 200, retried.text
        assert retried.json()["annotation"]["status"] == "completed"
        assert storage.writes == [("acme:acme", "span-1", "wrong", "human")]

    async def test_a_queue_outage_after_the_label_write_is_503_until_the_claim_lapses(
        self, own_redis, prefix, route, storage, caplog
    ):
        """Redis stops answering between the label write and the completion:
        the route answers 503 and the request stays claimed; once the claim
        lapses a retry completes it, writing the same label again."""
        caplog.set_level(logging.ERROR, logger="cogniverse_runtime.http_errors")
        url, pause, resume = own_redis
        claim_seconds = 10
        client = await connect_shared_state_redis(url, timeout_seconds=1.5)
        store = AnnotationQueue(client, key_prefix=prefix, claim_seconds=claim_seconds)
        queue = store.for_tenant(TENANT)
        await queue.enqueue(_request("span-1"))
        storage.during = pause
        body = {"label": "correct"}

        try:
            async with route(store) as http:
                claimed_by = time.monotonic()
                down = await http.post(COMPLETE_SPAN_1, json=body)
                storage.during = None
                resume()
                held = await http.post(COMPLETE_SPAN_1, json=body)
                held_after = time.monotonic() - claimed_by
                await asyncio.sleep(claimed_by + claim_seconds + 2 - time.monotonic())
                retried = await http.post(COMPLETE_SPAN_1, json=body)
        finally:
            await client.aclose()

        assert (down.status_code, down.json()) == (
            503,
            {
                "detail": {
                    "error": "annotation_queue_unavailable",
                    "message": "The annotation queue did not answer; retry.",
                    "failure": "AnnotationQueueUnavailableError",
                    "tenant_id": TENANT,
                    "span_id": "span-1",
                }
            },
        )
        assert [
            record.getMessage()
            for record in caplog.records
            if record.name == "cogniverse_runtime.http_errors"
        ] == [
            "annotation_queue_unavailable: AnnotationQueueUnavailableError: "
            "annotation queue unavailable: complete span span-1"
        ]
        assert held_after < claim_seconds, held_after
        assert (held.status_code, held.json()) == (
            409,
            {"detail": "Span span-1 is being completed by another request"},
        )
        assert retried.status_code == 200, retried.text
        assert retried.json()["annotation"]["status"] == "completed"
        assert storage.writes == [("acme:acme", "span-1", "correct", "human")] * 2


class TestRedisFailures:
    async def test_every_operation_raises_when_redis_is_unreachable(
        self, dead_redis_url, prefix
    ):
        client = Redis.from_url(
            dead_redis_url, decode_responses=True, socket_connect_timeout=1
        )
        store = AnnotationQueue(client, key_prefix=prefix)
        queue = store.for_tenant(TENANT)
        operations = {
            "enqueue requests": lambda: queue.enqueue_batch([_request("span-1")]),
            "get span span-1": lambda: queue.get("span-1"),
            "claim span span-1": lambda: queue.begin_completion("span-1"),
            "read queue": lambda: queue.snapshot(),
            "delete the requests of tenant acme:acme": lambda: store.delete_tenant(
                TENANT
            ),
            "clear the deletion mark of tenant acme:acme": lambda: (
                store.clear_tenant_deleted(TENANT)
            ),
        }
        try:
            for operation, call in operations.items():
                with pytest.raises(AnnotationQueueUnavailableError) as failed:
                    await call()
                assert str(failed.value) == f"annotation queue unavailable: {operation}"
            with pytest.raises(AnnotationQueueUnavailableError) as failed:
                await queue.assign("span-1", reviewer="alice")
            assert str(failed.value) == "annotation queue unavailable: get span span-1"
        finally:
            await client.aclose()

    async def test_a_hung_redis_fails_within_the_command_timeout(
        self, own_redis, prefix
    ):
        url, pause, _ = own_redis
        client = await connect_shared_state_redis(url, timeout_seconds=1.5)
        queue = AnnotationQueue(client, key_prefix=prefix).for_tenant(TENANT)
        await queue.enqueue(_request("span-1"))
        pause()
        started = time.monotonic()
        try:
            with pytest.raises(AnnotationQueueUnavailableError) as failed:
                await queue.snapshot()
            elapsed = time.monotonic() - started
        finally:
            await client.aclose()

        assert str(failed.value) == "annotation queue unavailable: read queue"
        assert 1.5 <= elapsed < 4.0, elapsed


STRANGER = "initech:initech"
EMPTY_STATISTICS = {"total": 0, "by_status": {}, "by_priority": {}}


async def _keys(redis, prefix: str) -> list:
    return sorted([key async for key in redis.scan_iter(f"{prefix}:*")])


async def _hgetall_calls(redis) -> int:
    stats = await redis.info("commandstats")
    return stats.get("cmdstat_hgetall", {}).get("calls", 0)


class TestTenantScope:
    async def test_each_tenant_reads_only_its_own_requests(self, queue, other):
        await queue.enqueue_batch(
            [
                _request("a-high", AnnotationPriority.HIGH),
                _request("a-low", AnnotationPriority.LOW),
                _request("shared", AnnotationPriority.MEDIUM),
            ]
        )
        await other.enqueue_batch(
            [
                _request(
                    "b-high",
                    AnnotationPriority.HIGH,
                    T0 - timedelta(hours=5),
                    tenant_id=OTHER,
                ),
                _request(
                    "shared",
                    AnnotationPriority.LOW,
                    tenant_id=OTHER,
                    query="globex query",
                ),
            ]
        )
        await queue.assign("shared", reviewer="alice")
        await other.complete("b-high")

        mine, theirs = await queue.snapshot(), await other.snapshot()

        assert mine.statistics == {
            "total": 3,
            "by_status": {"pending": 2, "assigned": 1},
            "by_priority": {"high": 1, "medium": 1, "low": 1},
        }
        assert (
            [(r.span_id, r.tenant_id) for r in mine.pending],
            [(r.span_id, r.tenant_id, r.assigned_to) for r in mine.assigned],
            mine.expired,
        ) == (
            [("a-high", TENANT), ("a-low", TENANT)],
            [("shared", TENANT, "alice")],
            [],
        )
        assert theirs.statistics == {
            "total": 2,
            "by_status": {"pending": 1, "completed": 1},
            "by_priority": {"high": 1, "low": 1},
        }
        assert (
            [(r.span_id, r.tenant_id, r.query) for r in theirs.pending],
            theirs.assigned,
            theirs.expired,
        ) == ([("shared", OTHER, "globex query")], [], [])
        assert await queue.get("b-high") is None
        assert (await other.get("b-high")).status == AnnotationStatus.COMPLETED

    async def test_another_tenants_request_is_unknown_and_untouched(self, queue, other):
        await other.enqueue(_request("b-1", tenant_id=OTHER))
        before = (await other.get("b-1")).to_dict()

        refusals = {}
        for span in ("b-1", "never-queued"):
            for action, call in (
                ("assign", lambda s=span: queue.assign(s, reviewer="mallory")),
                ("claim", lambda s=span: queue.begin_completion(s)),
                ("complete", lambda s=span: queue.complete(s, label="wrong")),
            ):
                with pytest.raises(KeyError) as missing:
                    await call()
                refusals[(span, action)] = missing.value.args

        assert refusals == {
            (span, action): (f"Span {span} not found in annotation queue",)
            for span in ("b-1", "never-queued")
            for action in ("assign", "claim", "complete")
        }
        assert await queue.get("b-1") is None
        assert (await other.get("b-1")).to_dict() == before
        assert await other.statistics() == {
            "total": 1,
            "by_status": {"pending": 1},
            "by_priority": {"medium": 1},
        }
        assert await queue.statistics() == EMPTY_STATISTICS

    async def test_a_tenant_snapshot_is_exact_among_thousands_of_other_requests(
        self, own_redis, prefix, clock
    ):
        """Another tenant's 3000 requests all sort before this tenant's: older
        and of higher priority. This tenant's snapshot still lists exactly its
        own three, reading only those three requests and its priority counts."""
        url, _, _ = own_redis
        redis = await connect_shared_state_redis(url)
        store = AnnotationQueue(redis, key_prefix=prefix, clock=clock)
        mine, theirs = store.for_tenant(TENANT), store.for_tenant(OTHER)
        crowd = [
            _request(
                f"b-{i:04d}",
                AnnotationPriority.HIGH,
                T0 - timedelta(days=30, seconds=i),
                tenant_id=OTHER,
            )
            for i in range(3000)
        ]
        try:
            for start in range(0, len(crowd), 500):
                await theirs.enqueue_batch(crowd[start : start + 500])
            await mine.enqueue_batch(
                [
                    _request("a-2", AnnotationPriority.LOW, T0 - timedelta(hours=2)),
                    _request("a-1", AnnotationPriority.LOW, T0 - timedelta(hours=3)),
                    _request("a-3", AnnotationPriority.MEDIUM),
                ]
            )
            reads_before = await _hgetall_calls(redis)
            snapshot = await mine.snapshot(limit=50)
            reads = await _hgetall_calls(redis) - reads_before
            crowded = await theirs.snapshot(limit=50)
        finally:
            await redis.aclose()

        assert snapshot.statistics == {
            "total": 3,
            "by_status": {"pending": 3},
            "by_priority": {"medium": 1, "low": 2},
        }
        assert [r.span_id for r in snapshot.pending] == ["a-3", "a-1", "a-2"]
        assert reads == 4
        assert crowded.statistics == {
            "total": 3000,
            "by_status": {"pending": 3000},
            "by_priority": {"high": 3000},
        }
        assert [r.span_id for r in crowded.pending] == [
            f"b-{i:04d}" for i in range(2999, 2949, -1)
        ]

    async def test_the_open_cap_holds_per_tenant(
        self, shared_state_redis, prefix, clock
    ):
        store = AnnotationQueue(
            shared_state_redis, key_prefix=prefix, clock=clock, max_open=2
        )
        mine, theirs = store.for_tenant(TENANT), store.for_tenant(OTHER)

        filled = await mine.enqueue_batch([_request("a-1"), _request("a-2")])
        with pytest.raises(AnnotationQueueFullError) as refused:
            await mine.enqueue(_request("a-3"))
        admitted = await theirs.enqueue_batch(
            [_request("b-1", tenant_id=OTHER), _request("b-2", tenant_id=OTHER)]
        )

        assert filled == EnqueueOutcome(enqueued=2, total=2)
        assert str(refused.value) == (
            "annotation queue of tenant acme:acme holds 2 open requests; adding "
            "this batch would pass the limit of 2"
        )
        assert admitted == EnqueueOutcome(enqueued=2, total=2)
        assert await mine.get("a-3") is None

    async def test_a_request_of_no_tenant_or_another_refuses_the_batch(
        self, queue, other
    ):
        with pytest.raises(ValueError) as unnamed:
            await queue.enqueue_batch(
                [_request("a-1"), _request("a-2", tenant_id=None)]
            )
        with pytest.raises(ValueError) as foreign:
            await queue.enqueue_batch([_request("b-1", tenant_id=OTHER)])

        assert str(unnamed.value) == "requests[1] (span a-2) names no tenant_id"
        assert str(foreign.value) == (
            "requests[0] (span b-1) belongs to tenant globex:globex, not acme:acme"
        )
        assert (await queue.statistics(), await other.statistics()) == (
            EMPTY_STATISTICS,
            EMPTY_STATISTICS,
        )

    async def test_a_simple_tenant_id_names_its_canonical_queue(self, store, queue):
        await store.for_tenant("acme").enqueue(_request("a-1", tenant_id="acme"))

        stored = await queue.get("a-1")

        assert (stored.span_id, stored.tenant_id) == ("a-1", TENANT)
        with pytest.raises(ValueError) as malformed:
            store.for_tenant("acme:prod:extra")
        assert str(malformed.value) == (
            "Invalid tenant_id format: acme:prod:extra. Expected 'org:tenant' "
            "with single colon"
        )
        with pytest.raises(ValueError) as empty:
            store.for_tenant("")
        assert str(empty.value) == "tenant_id cannot be empty"

    async def test_deleting_a_tenant_removes_its_requests_and_no_others(
        self, shared_state_redis, store, queue, other, prefix, clock
    ):
        await other.enqueue_batch(
            [_request("b-1", tenant_id=OTHER), _request("shared", tenant_id=OTHER)]
        )
        await other.assign("b-1", reviewer="bob")
        others_keys = await _keys(shared_state_redis, prefix)
        await queue.enqueue_batch(
            [_request(f"a-{i:04d}") for i in range(1200)] + [_request("shared")]
        )
        await queue.assign("a-0000", reviewer="alice")
        await queue.complete("a-0001")
        await queue.assign("a-0002", reviewer="alice", sla_hours=0)
        clock.advance(minutes=1)
        before = (await queue.snapshot()).statistics

        removed = await store.delete_tenant(TENANT)

        assert before == {
            "total": 1201,
            "by_status": {
                "pending": 1198,
                "assigned": 1,
                "completed": 1,
                "expired": 1,
            },
            "by_priority": {"medium": 1201},
        }
        assert removed == 1201
        assert await queue.statistics() == EMPTY_STATISTICS
        assert (await queue.get("shared"), await queue.get("a-0000")) == (None, None)
        assert await _keys(shared_state_redis, prefix) == sorted(
            [*others_keys, f"{prefix}:deleted-tenant:{TENANT}"]
        )
        assert await other.statistics() == {
            "total": 2,
            "by_status": {"pending": 1, "assigned": 1},
            "by_priority": {"medium": 2},
        }
        assert (await other.get("shared")).tenant_id == OTHER
        assert await store.delete_tenant(TENANT) == 0


class TestConcurrentTenants:
    """Sixteen clients, each with its own connection pool, act at once on the
    same span id: six as one tenant, six as another, four as a tenant that
    never queued it."""

    CLIENTS = 16

    @staticmethod
    def _tenant(index: int) -> str:
        return TENANT if index < 6 else OTHER if index < 12 else STRANGER

    async def test_assigns_and_completions_stay_within_their_tenant(
        self, shared_state_redis_url, prefix, clock
    ):
        clients = [
            await connect_shared_state_redis(shared_state_redis_url)
            for _ in range(self.CLIENTS)
        ]
        queues = [
            AnnotationQueue(client, key_prefix=prefix, clock=clock).for_tenant(
                self._tenant(i)
            )
            for i, client in enumerate(clients)
        ]
        await queues[0].enqueue(_request("span-1"))
        await queues[6].enqueue(_request("span-1", tenant_id=OTHER))

        async def assign(index, queue, barrier):
            await barrier.wait()
            try:
                return (await queue.assign("span-1", reviewer=f"r{index}")).assigned_to
            except (KeyError, ValueError) as refused:
                return str(refused)

        async def begin(queue, barrier):
            await barrier.wait()
            try:
                return await queue.begin_completion("span-1")
            except (KeyError, AnnotationCompletionInProgressError) as refused:
                return str(refused)

        try:
            barrier = asyncio.Barrier(self.CLIENTS)
            assigned = await asyncio.gather(
                *(assign(i, q, barrier) for i, q in enumerate(queues))
            )
            barrier = asyncio.Barrier(self.CLIENTS)
            claimed = await asyncio.gather(*(begin(q, barrier) for q in queues))
            mine = [c for c in claimed[:6] if not isinstance(c, str)]
            theirs = [c for c in claimed[6:12] if not isinstance(c, str)]
            labelled = (
                await queues[0].finish_completion(mine[0], "correct_routing"),
                await queues[6].finish_completion(theirs[0], "wrong_routing"),
            )
            stored = (await queues[0].get("span-1"), await queues[6].get("span-1"))
            statistics = [await queues[i].statistics() for i in (0, 6, 12)]
        finally:
            for client in clients:
                await client.aclose()

        refused = "Cannot assign span span-1: status is assigned"
        missing = "'Span span-1 not found in annotation queue'"
        winners = (
            [a for a in assigned[:6] if a != refused],
            [a for a in assigned[6:12] if a != refused],
        )
        assert (len(winners[0]), len(winners[1])) == (1, 1)
        assert winners[0][0] in {f"r{i}" for i in range(6)}
        assert winners[1][0] in {f"r{i}" for i in range(6, 12)}
        assert assigned[12:] == [missing] * 4
        assert (len(mine), len(theirs)) == (1, 1)
        assert claimed[12:] == [missing] * 4
        assert [c for c in claimed[:12] if isinstance(c, str)] == [
            "Span span-1 is being completed by another request"
        ] * 10
        assert [(r.tenant_id, r.status, r.assigned_to, r.label) for r in labelled] == [
            (TENANT, AnnotationStatus.COMPLETED, winners[0][0], "correct_routing"),
            (OTHER, AnnotationStatus.COMPLETED, winners[1][0], "wrong_routing"),
        ]
        assert [r.to_dict() for r in stored] == [r.to_dict() for r in labelled]
        done = {"total": 1, "by_status": {"completed": 1}, "by_priority": {"medium": 1}}
        assert statistics == [done, done, EMPTY_STATISTICS]


DELETED = (
    "Tenant 'acme:acme' has been deleted; its annotation requests are not "
    "queued until the tenant is created again"
)


def _tenant_keys(redis, prefix: str, tenant: str):
    return _keys(redis, f"{prefix}:tenant:{tenant}")


class TestDeletedTenant:
    """Once a tenant's delete has begun clearing its queue, every enqueue of
    the tenant is refused in the script that would write it, until the
    tenant is created again."""

    async def test_an_enqueue_after_the_delete_began_is_refused_and_writes_nothing(
        self, shared_state_redis, store, queue, other, prefix
    ):
        await queue.enqueue(_request("a-1"))
        await other.enqueue(_request("b-1", tenant_id=OTHER))

        removed = await store.delete_tenant(TENANT)
        with pytest.raises(AnnotationTenantDeletedError) as refused:
            await queue.enqueue_batch([_request("a-2"), _request("a-3")])
        landed = await other.enqueue(_request("b-2", tenant_id=OTHER))

        assert removed == 1
        assert (str(refused.value), refused.value.tenant_id) == (DELETED, TENANT)
        assert await _tenant_keys(shared_state_redis, prefix, TENANT) == []
        assert await _keys(shared_state_redis, prefix) == sorted(
            [
                f"{prefix}:deleted-tenant:{TENANT}",
                f"{prefix}:tenant:{OTHER}:item:b-1",
                f"{prefix}:tenant:{OTHER}:item:b-2",
                f"{prefix}:tenant:{OTHER}:pending",
                f"{prefix}:tenant:{OTHER}:priority",
            ]
        )
        assert landed is True
        assert await queue.statistics() == EMPTY_STATISTICS

    async def test_a_tenant_created_again_enqueues_into_an_empty_queue(
        self, shared_state_redis, store, queue, prefix
    ):
        await queue.enqueue_batch([_request("a-1"), _request("a-2")])
        await store.delete_tenant(TENANT)

        cleared = await store.clear_tenant_deleted(TENANT)
        cleared_again = await store.clear_tenant_deleted(TENANT)
        landed = await queue.enqueue_batch([_request("a-3")])

        assert (cleared, cleared_again) == (True, False)
        assert landed == EnqueueOutcome(enqueued=1, total=1)
        assert await queue.statistics() == {
            "total": 1,
            "by_status": {"pending": 1},
            "by_priority": {"medium": 1},
        }
        assert [r.span_id for r in (await queue.snapshot()).pending] == ["a-3"]
        assert await _keys(shared_state_redis, prefix) == sorted(
            [
                f"{prefix}:tenant:{TENANT}:item:a-3",
                f"{prefix}:tenant:{TENANT}:pending",
                f"{prefix}:tenant:{TENANT}:priority",
            ]
        )

    async def test_a_simple_tenant_id_marks_and_clears_its_canonical_queue(
        self, store, queue
    ):
        await store.delete_tenant("acme")

        with pytest.raises(AnnotationTenantDeletedError) as refused:
            await queue.enqueue(_request("a-1"))
        cleared = await store.clear_tenant_deleted("acme")

        assert str(refused.value) == DELETED
        assert cleared is True
        assert await queue.enqueue(_request("a-1")) is True

    async def test_enqueues_racing_a_delete_leave_the_tenant_nothing(
        self, shared_state_redis_url, shared_state_redis, prefix, clock
    ):
        """Twelve clients enqueue the tenant's requests, three another
        tenant's, and one deletes the tenant, released together while the
        tenant holds 1,200 requests, so the delete runs in three batches.
        Whatever the order, each of the tenant's enqueues lands before the
        delete's first batch (and is removed by it) or is refused; the
        tenant's keys end empty and every other tenant's request lands."""
        clients = [await connect_shared_state_redis(shared_state_redis_url)]
        seed = AnnotationQueue(clients[0], key_prefix=prefix, clock=clock)
        await seed.for_tenant(TENANT).enqueue_batch(
            [_request(f"seed-{i:04d}") for i in range(1200)]
        )
        clients += [
            await connect_shared_state_redis(shared_state_redis_url) for _ in range(15)
        ]
        stores = [
            AnnotationQueue(client, key_prefix=prefix, clock=clock)
            for client in clients
        ]
        barrier = asyncio.Barrier(len(stores))

        async def enqueue(index, tenant):
            queue = stores[index].for_tenant(tenant)
            await barrier.wait()
            try:
                return await queue.enqueue(_request(f"r-{index}", tenant_id=tenant))
            except AnnotationTenantDeletedError as refused:
                return str(refused)

        async def delete():
            await barrier.wait()
            return await stores[0].delete_tenant(TENANT)

        try:
            removed, *results = await asyncio.gather(
                delete(),
                *(enqueue(i, TENANT) for i in range(1, 13)),
                *(enqueue(i, OTHER) for i in range(13, 16)),
            )
            mine = stores[0].for_tenant(TENANT)
            after = (
                await _tenant_keys(shared_state_redis, prefix, TENANT),
                await mine.statistics(),
                await stores[0].for_tenant(OTHER).statistics(),
            )
            with pytest.raises(AnnotationTenantDeletedError):
                await mine.enqueue(_request("late"))
        finally:
            for client in clients:
                await client.aclose()

        landed = results[:12].count(True)
        assert [r for r in results[:12] if r is not True and r != DELETED] == []
        assert removed == 1200 + landed
        assert results[12:] == [True, True, True]
        assert after == (
            [],
            EMPTY_STATISTICS,
            {"total": 3, "by_status": {"pending": 3}, "by_priority": {"medium": 3}},
        )


def _payload(span_id: str, tenant_id=TENANT, **fields) -> dict:
    return _request(span_id, tenant_id=tenant_id, **fields).to_dict()


class TestTenantRoutes:
    """Every queue route reads and acts on the tenant its ``tenant_id``
    query parameter names, and on no other."""

    async def test_the_queue_route_serves_only_the_named_tenant(self, store, route):
        async with route(store) as client:
            mine = await client.post(
                "/agents/annotations/queue/enqueue",
                params={"tenant_id": TENANT},
                json={
                    "requests": [
                        _payload("a-1", priority=AnnotationPriority.HIGH),
                        _payload("a-2", priority=AnnotationPriority.LOW),
                    ]
                },
            )
            theirs = await client.post(
                "/agents/annotations/queue/enqueue",
                params={"tenant_id": OTHER},
                json={"requests": [_payload("b-1", tenant_id=OTHER)]},
            )
            assigned = await client.post(
                "/agents/annotations/queue/a-2/assign",
                params={"tenant_id": TENANT},
                json={"reviewer": "alice"},
            )
            served = {
                tenant: (
                    await client.get(
                        "/agents/annotations/queue", params={"tenant_id": tenant}
                    )
                ).json()
                for tenant in (TENANT, OTHER, "acme")
            }

        assert (mine.status_code, mine.json()) == (
            200,
            {"enqueued": 2, "skipped": 0, "queue_total": 2},
        )
        assert (theirs.status_code, theirs.json()) == (
            200,
            {"enqueued": 1, "skipped": 0, "queue_total": 1},
        )
        assert assigned.status_code == 200, assigned.text
        lists = {
            tenant: {
                status: [(r["span_id"], r["tenant_id"]) for r in body[status]]
                for status in ("pending", "assigned", "expired")
            }
            for tenant, body in served.items()
        }
        assert lists == {
            TENANT: {
                "pending": [("a-1", TENANT)],
                "assigned": [("a-2", TENANT)],
                "expired": [],
            },
            OTHER: {"pending": [("b-1", OTHER)], "assigned": [], "expired": []},
            "acme": {
                "pending": [("a-1", TENANT)],
                "assigned": [("a-2", TENANT)],
                "expired": [],
            },
        }
        assert {tenant: body["statistics"] for tenant, body in served.items()} == {
            TENANT: {
                "total": 2,
                "by_status": {"pending": 1, "assigned": 1},
                "by_priority": {"high": 1, "low": 1},
            },
            OTHER: {
                "total": 1,
                "by_status": {"pending": 1},
                "by_priority": {"medium": 1},
            },
            "acme": {
                "total": 2,
                "by_status": {"pending": 1, "assigned": 1},
                "by_priority": {"high": 1, "low": 1},
            },
        }

    async def test_another_tenants_span_answers_as_an_unknown_span(
        self, store, other, route, storage
    ):
        await other.enqueue(_request("b-1", tenant_id=OTHER))
        before = (await other.get("b-1")).to_dict()

        answers = {}
        async with route(store) as client:
            for span in ("b-1", "never-queued"):
                path = f"/agents/annotations/queue/{span}"
                params = {"tenant_id": TENANT}
                for action, send in (
                    ("get", lambda p=path: client.get(p, params=params)),
                    (
                        "assign",
                        lambda p=path: client.post(
                            f"{p}/assign", params=params, json={"reviewer": "mallory"}
                        ),
                    ),
                    (
                        "complete",
                        lambda p=path: client.post(
                            f"{p}/complete", params=params, json={"label": "wrong"}
                        ),
                    ),
                ):
                    answer = await send()
                    answers[(span, action)] = (answer.status_code, answer.json())

        assert answers == {
            (span, action): (404, {"detail": f"Span {span} not in queue"})
            for span in ("b-1", "never-queued")
            for action in ("get", "assign", "complete")
        }
        assert (await other.get("b-1")).to_dict() == before
        assert storage.writes == []

    async def test_a_route_naming_no_tenant_is_refused_and_reads_nothing(
        self, store, queue, route
    ):
        await queue.enqueue(_request("a-1"))
        missing = [
            {
                "type": "missing",
                "loc": ["query", "tenant_id"],
                "msg": "Field required",
                "input": None,
            }
        ]
        async with route(store) as client:
            unnamed = [
                await client.get("/agents/annotations/queue"),
                await client.get("/agents/annotations/queue/a-1"),
                await client.post(
                    "/agents/annotations/queue/a-1/assign", json={"reviewer": "x"}
                ),
                await client.post(
                    "/agents/annotations/queue/a-1/complete", json={"label": "wrong"}
                ),
                await client.post(
                    "/agents/annotations/queue/enqueue",
                    json={"requests": [_payload("a-2")]},
                ),
            ]
            malformed = await client.get(
                "/agents/annotations/queue", params={"tenant_id": "acme:prod:extra"}
            )

        assert [(r.status_code, r.json()["detail"]) for r in unnamed] == [
            (422, missing)
        ] * 5
        assert (malformed.status_code, malformed.json()) == (
            400,
            {
                "detail": "Invalid tenant_id format: acme:prod:extra. Expected "
                "'org:tenant' with single colon"
            },
        )
        assert (await queue.get("a-1")).status == AnnotationStatus.PENDING
        assert await queue.statistics() == {
            "total": 1,
            "by_status": {"pending": 1},
            "by_priority": {"medium": 1},
        }

    async def test_enqueue_refuses_a_request_of_no_tenant_or_another(
        self, store, queue, other, route
    ):
        no_tenant = _payload("a-2")
        del no_tenant["tenant_id"]
        async with route(store) as client:
            unnamed = await client.post(
                "/agents/annotations/queue/enqueue",
                params={"tenant_id": TENANT},
                json={"requests": [_payload("a-1"), no_tenant]},
            )
            foreign = await client.post(
                "/agents/annotations/queue/enqueue",
                params={"tenant_id": TENANT},
                json={"requests": [_payload("b-1", tenant_id=OTHER)]},
            )

        assert (unnamed.status_code, unnamed.json()) == (
            400,
            {"detail": "requests[1] (span a-2) names no tenant_id"},
        )
        assert (foreign.status_code, foreign.json()) == (
            400,
            {
                "detail": "requests[0] (span b-1) belongs to tenant globex:globex, "
                "not acme:acme"
            },
        )
        assert (await queue.statistics(), await other.statistics()) == (
            EMPTY_STATISTICS,
            EMPTY_STATISTICS,
        )

    async def test_enqueue_for_a_deleted_tenant_answers_410_and_writes_nothing(
        self, shared_state_redis, store, prefix, route
    ):
        async def enqueue(client, tenant, span):
            answer = await client.post(
                "/agents/annotations/queue/enqueue",
                params={"tenant_id": tenant},
                json={"requests": [_payload(span, tenant_id=tenant)]},
            )
            return answer.status_code, answer.json()

        async with route(store) as client:
            before = await enqueue(client, TENANT, "a-1")
            await store.delete_tenant(TENANT)
            refused = await enqueue(client, TENANT, "a-2")
            others = await enqueue(client, OTHER, "b-1")
            listed = await client.get(
                "/agents/annotations/queue", params={"tenant_id": TENANT}
            )
            await store.clear_tenant_deleted(TENANT)
            recreated = await enqueue(client, TENANT, "a-3")

        assert before == (200, {"enqueued": 1, "skipped": 0, "queue_total": 1})
        assert refused == (
            410,
            {
                "detail": {
                    "error": "tenant_deleted",
                    "message": "Tenant acme:acme has been deleted; its annotation "
                    "requests are not queued until it is created again.",
                    "failure": "AnnotationTenantDeletedError",
                    "tenant_id": TENANT,
                }
            },
        )
        assert others == (200, {"enqueued": 1, "skipped": 0, "queue_total": 1})
        assert (listed.status_code, listed.json()["statistics"]) == (
            200,
            EMPTY_STATISTICS,
        )
        assert recreated == (200, {"enqueued": 1, "skipped": 0, "queue_total": 1})
        assert await _tenant_keys(shared_state_redis, prefix, TENANT) == sorted(
            [
                f"{prefix}:tenant:{TENANT}:item:a-3",
                f"{prefix}:tenant:{TENANT}:pending",
                f"{prefix}:tenant:{TENANT}:priority",
            ]
        )

    async def test_a_paused_redis_refuses_a_deleted_tenants_enqueue_with_503(
        self, own_redis, prefix, route
    ):
        """The deletion mark is read in the script that would write, so a
        Redis that does not answer refuses the enqueue as unavailable and,
        once it answers again, holds nothing of the tenant but its mark."""
        url, pause, resume = own_redis
        client = await connect_shared_state_redis(url, timeout_seconds=1.5)
        store = AnnotationQueue(client, key_prefix=prefix)
        await store.for_tenant(TENANT).enqueue(_request("a-1"))
        await store.delete_tenant(TENANT)
        pause()
        try:
            async with route(store) as http:
                answer = await http.post(
                    "/agents/annotations/queue/enqueue",
                    params={"tenant_id": TENANT},
                    json={"requests": [_payload("a-2")]},
                )
        finally:
            resume()
        try:
            keys = await _keys(client, prefix)
            with pytest.raises(AnnotationTenantDeletedError):
                await store.for_tenant(TENANT).enqueue(_request("a-2"))
        finally:
            await client.aclose()

        assert (answer.status_code, answer.json()) == (
            503,
            {
                "detail": {
                    "error": "annotation_queue_unavailable",
                    "message": "The annotation queue did not answer; retry.",
                    "failure": "AnnotationQueueUnavailableError",
                    "tenant_id": TENANT,
                }
            },
        )
        assert keys == [f"{prefix}:deleted-tenant:{TENANT}"]

    async def test_duplicates_skip_and_a_full_tenant_answers_429(
        self, shared_state_redis, prefix, clock, route
    ):
        store = AnnotationQueue(
            shared_state_redis, key_prefix=prefix, clock=clock, max_open=2
        )

        async def enqueue(client, tenant, *spans):
            answer = await client.post(
                "/agents/annotations/queue/enqueue",
                params={"tenant_id": tenant},
                json={"requests": [_payload(span, tenant_id=tenant) for span in spans]},
            )
            return answer.status_code, answer.json()

        async with route(store) as client:
            filled = await enqueue(client, TENANT, "a-1", "a-2")
            repeated = await enqueue(client, TENANT, "a-1")
            full = await enqueue(client, TENANT, "a-1", "a-3")
            others = await enqueue(client, OTHER, "b-1", "b-2")

        assert filled == (200, {"enqueued": 2, "skipped": 0, "queue_total": 2})
        assert repeated == (200, {"enqueued": 0, "skipped": 1, "queue_total": 2})
        assert full == (
            429,
            {
                "detail": "annotation queue of tenant acme:acme holds 2 open "
                "requests; adding this batch would pass the limit of 2"
            },
        )
        assert others == (200, {"enqueued": 2, "skipped": 0, "queue_total": 2})

    async def test_a_paused_redis_answers_503_not_an_empty_queue(
        self, own_redis, prefix, route
    ):
        url, pause, resume = own_redis
        client = await connect_shared_state_redis(url, timeout_seconds=1.5)
        store = AnnotationQueue(client, key_prefix=prefix)
        await store.for_tenant(TENANT).enqueue(_request("a-1"))
        pause()
        try:
            async with route(store) as http:
                listed = await http.get(
                    "/agents/annotations/queue", params={"tenant_id": TENANT}
                )
                read = await http.get(
                    "/agents/annotations/queue/a-1", params={"tenant_id": TENANT}
                )
        finally:
            resume()
            await client.aclose()

        unavailable = {
            "error": "annotation_queue_unavailable",
            "message": "The annotation queue did not answer; retry.",
            "failure": "AnnotationQueueUnavailableError",
            "tenant_id": TENANT,
        }
        assert (listed.status_code, listed.json()) == (
            503,
            {"detail": unavailable},
        )
        assert (read.status_code, read.json()) == (
            503,
            {"detail": {**unavailable, "span_id": "a-1"}},
        )
