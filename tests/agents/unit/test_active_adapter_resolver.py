"""The active-adapter lookup runs off the event loop, once per cold key, and an
outage raises instead of reading as "no adapter".

The registry here is a stand-in whose read is gated by the test so the
interleaving can be executed; the real Vespa round trip, a real not-found and
a dead registry port are in
tests/agents/integration/test_adapter_resolution_real.py.
"""

from __future__ import annotations

import asyncio
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import dspy
import pytest

from cogniverse_agents import adapter_loader
from cogniverse_agents.adapter_loader import (
    ACTIVE_ADAPTER_TTL_S,
    ActiveAdapterResolver,
    AdapterLookupError,
)

pytestmark = [pytest.mark.unit]

TENANT = "acme:acme"
CONCURRENT_CALLS = 20
# Longest gap a 5 ms heartbeat may see while every call waits on the gated
# read and then builds its adapter LM on a worker thread. Measured over 20 runs
# on a host at load ~20: 15-35 ms typically, worst 274 ms (a full garbage
# collection of the test process's heap while 20 threads build LMs). A read on
# the loop stalls it for the whole hold.
MAX_LOOP_GAP_S = 0.4
READ_HOLD_S = 1.0
# Worker threads the loop gets in the shared-read tests: one for the read and
# one that must stay free however many calls wait on that read.
WORKER_THREADS = 2


class _GatedRegistry:
    """Answers get_active_adapter after the test opens the gate; counts reads."""

    def __init__(self, answer=None, error: Exception | None = None):
        self.answer = answer
        self.error = error
        self.gate = threading.Event()
        self.reads: list[tuple[str, str, int]] = []

    def get_active_adapter(self, tenant_id: str, agent_type: str):
        self.reads.append((tenant_id, agent_type, threading.get_ident()))
        self.gate.wait(timeout=30)
        if self.error is not None:
            raise self.error
        return self.answer


class _Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


def _adapter(name: str):
    return SimpleNamespace(name=name)


def _counting(resolver: ActiveAdapterResolver) -> list[tuple[str, str]]:
    """Record every async lookup of ``resolver`` as it starts."""
    entered: list[tuple[str, str]] = []
    lookup = resolver.resolve_async

    async def resolve_async(tenant_id: str, agent_type: str):
        entered.append((tenant_id, agent_type))
        return await lookup(tenant_id, agent_type)

    resolver.resolve_async = resolve_async
    return entered


def _use_worker_threads(count: int) -> None:
    """Give the running loop ``count`` worker threads for ``to_thread``."""
    asyncio.get_running_loop().set_default_executor(
        ThreadPoolExecutor(max_workers=count)
    )


class _NoWorkerThreads(ThreadPoolExecutor):
    """An executor that refuses work: a call that reaches it left the loop."""

    def submit(self, *args, **kwargs):
        raise AssertionError("the lookup went to a worker thread")


async def _free_worker_thread() -> int:
    """The thread an unrelated offloaded call runs on, while lookups wait."""
    return await asyncio.wait_for(asyncio.to_thread(threading.get_ident), 5)


async def _until(predicate, timeout_s: float = 10.0) -> None:
    deadline = time.monotonic() + timeout_s
    while not predicate():
        if time.monotonic() > deadline:
            raise AssertionError("condition never held")
        await asyncio.sleep(0.005)


class _Heartbeat:
    def __init__(self) -> None:
        self.max_gap = 0.0
        self._stop = asyncio.Event()

    async def run(self) -> None:
        last = time.monotonic()
        while not self._stop.is_set():
            await asyncio.sleep(0.005)
            now = time.monotonic()
            self.max_gap = max(self.max_gap, now - last)
            last = now

    def stop(self) -> None:
        self._stop.set()


def _real_config_manager():
    from cogniverse_foundation.config.manager import ConfigManager
    from tests.utils.memory_store import InMemoryConfigStore

    store = InMemoryConfigStore()
    store.initialize()
    return ConfigManager(store=store)


def _profile_selection_agent(config_manager):
    from cogniverse_agents.profile_selection_agent import ProfileSelectionAgent

    agent = object.__new__(ProfileSelectionAgent)
    agent._artifact_tenant_id = TENANT
    agent._config_manager = config_manager
    agent.deps = SimpleNamespace(tenant_id=TENANT)
    return agent


class _RecordingModule:
    """A DSPy module that records the LM bound for its call."""

    def __init__(self) -> None:
        self.models: list[str] = []
        self._lock = threading.Lock()

    def __call__(self, **kwargs):
        with self._lock:
            self.models.append(dspy.settings.lm.model)
        return dspy.Prediction(selected_profile="video_embeddinggemma2_sv_chunk_30s")


@pytest.mark.asyncio
async def test_concurrent_profile_selections_share_one_off_loop_registry_read(
    monkeypatch,
):
    _use_worker_threads(WORKER_THREADS)
    registry = _GatedRegistry(answer=_adapter("profile_sft_v2"))
    resolver = ActiveAdapterResolver(registry_factory=lambda: registry)
    entered = _counting(resolver)
    monkeypatch.setattr(adapter_loader, "_RESOLVER", resolver)
    agent = _profile_selection_agent(_real_config_manager())
    module = _RecordingModule()
    heartbeat = _Heartbeat()
    probe = asyncio.create_task(heartbeat.run())

    calls = [
        asyncio.create_task(agent.call_dspy(module, output_field="selected_profile"))
        for _ in range(CONCURRENT_CALLS)
    ]
    await _until(lambda: len(entered) == CONCURRENT_CALLS and len(registry.reads) == 1)
    free_thread = await _free_worker_thread()
    await asyncio.sleep(READ_HOLD_S)
    registry.gate.set()
    results = await asyncio.gather(*calls)
    heartbeat.stop()
    await probe

    assert [r.selected_profile for r in results] == [
        "video_embeddinggemma2_sv_chunk_30s"
    ] * CONCURRENT_CALLS
    assert [(t, a) for t, a, _ in registry.reads] == [(TENANT, "profile_selection")]
    assert registry.reads[0][2] != threading.get_ident()
    assert free_thread not in (registry.reads[0][2], threading.get_ident())
    assert module.models == ["openai/profile_sft_v2"] * CONCURRENT_CALLS
    assert heartbeat.max_gap < MAX_LOOP_GAP_S, heartbeat.max_gap


@pytest.mark.asyncio
async def test_a_warm_key_is_answered_on_the_loop_without_a_read(monkeypatch):
    registry = _GatedRegistry(answer=None)
    registry.gate.set()
    clock = _Clock()
    resolver = ActiveAdapterResolver(registry_factory=lambda: registry, clock=clock)
    entered = _counting(resolver)

    assert await resolver.resolve_async(TENANT, "profile_selection") is None
    clock.now += ACTIVE_ADAPTER_TTL_S - 0.001
    asyncio.get_running_loop().set_default_executor(_NoWorkerThreads(max_workers=1))
    assert await resolver.resolve_async(TENANT, "profile_selection") is None

    assert entered == [(TENANT, "profile_selection")] * 2
    assert len(registry.reads) == 1


@pytest.mark.asyncio
async def test_an_expired_key_reads_the_registry_again():
    registry = _GatedRegistry(answer=None)
    registry.gate.set()
    clock = _Clock()
    resolver = ActiveAdapterResolver(registry_factory=lambda: registry, clock=clock)

    assert await resolver.resolve_async(TENANT, "profile_selection") is None
    registry.answer = _adapter("profile_sft_v3")
    clock.now += ACTIVE_ADAPTER_TTL_S
    adapter = await resolver.resolve_async(TENANT, "profile_selection")

    assert adapter.name == "profile_sft_v3"
    assert len(registry.reads) == 2


@pytest.mark.asyncio
async def test_keys_are_separate_per_tenant_and_agent_type():
    answers = {
        ("a:a", "profile_selection"): _adapter("a_profile"),
        ("b:b", "profile_selection"): None,
        ("a:a", "entity_extraction"): _adapter("a_entity"),
    }
    reads: list[tuple[str, str]] = []

    class _Registry:
        def get_active_adapter(self, tenant_id, agent_type):
            reads.append((tenant_id, agent_type))
            return answers[(tenant_id, agent_type)]

    resolver = ActiveAdapterResolver(registry_factory=_Registry)
    resolved = await asyncio.gather(
        *(resolver.resolve_async(t, a) for t, a in answers),
        *(resolver.resolve_async(t, a) for t, a in answers),
    )

    assert [getattr(r, "name", None) for r in resolved] == [
        "a_profile",
        None,
        "a_entity",
        "a_profile",
        None,
        "a_entity",
    ]
    assert sorted(reads) == sorted(answers)


@pytest.mark.asyncio
async def test_a_failed_cold_read_raises_for_every_waiter_and_is_not_cached():
    _use_worker_threads(WORKER_THREADS)
    registry = _GatedRegistry(error=ConnectionError("vespa refused"))
    resolver = ActiveAdapterResolver(registry_factory=lambda: registry)
    entered = _counting(resolver)

    waiters = [
        asyncio.create_task(resolver.resolve_async(TENANT, "profile_selection"))
        for _ in range(CONCURRENT_CALLS)
    ]
    await _until(lambda: len(entered) == CONCURRENT_CALLS and len(registry.reads) == 1)
    free_thread = await _free_worker_thread()
    registry.gate.set()
    outcomes = await asyncio.gather(*waiters, return_exceptions=True)

    assert len(registry.reads) == 1
    assert free_thread not in (registry.reads[0][2], threading.get_ident())
    assert {type(o) for o in outcomes} == {AdapterLookupError}
    assert {str(o) for o in outcomes} == {
        "adapter registry lookup failed for tenant 'acme:acme', agent type "
        "'profile_selection': ConnectionError('vespa refused')"
    }
    assert {type(o.__cause__) for o in outcomes} == {ConnectionError}

    registry.error = None
    registry.answer = _adapter("profile_sft_v2")
    adapter = await resolver.resolve_async(TENANT, "profile_selection")
    assert adapter.name == "profile_sft_v2"
    assert len(registry.reads) == 2


@pytest.mark.asyncio
async def test_an_outage_after_expiry_raises_instead_of_reusing_the_old_answer():
    registry = _GatedRegistry(answer=_adapter("profile_sft_v2"))
    registry.gate.set()
    clock = _Clock()
    resolver = ActiveAdapterResolver(registry_factory=lambda: registry, clock=clock)
    assert (await resolver.resolve_async(TENANT, "profile_selection")).name == (
        "profile_sft_v2"
    )

    registry.error = ConnectionError("vespa refused")
    clock.now += ACTIVE_ADAPTER_TTL_S
    with pytest.raises(AdapterLookupError) as raised:
        await resolver.resolve_async(TENANT, "profile_selection")
    assert str(raised.value) == (
        "adapter registry lookup failed for tenant 'acme:acme', agent type "
        "'profile_selection': ConnectionError('vespa refused')"
    )


@pytest.mark.asyncio
async def test_a_registry_that_cannot_be_built_raises_with_the_tenant():
    def broken():
        raise ValueError("BACKEND_URL environment variable is required")

    resolver = ActiveAdapterResolver(registry_factory=broken)
    with pytest.raises(AdapterLookupError) as raised:
        await resolver.resolve_async(TENANT, "profile_selection")
    assert str(raised.value) == (
        "adapter registry lookup failed for tenant 'acme:acme', agent type "
        "'profile_selection': ValueError('BACKEND_URL environment variable is "
        "required')"
    )


@pytest.mark.asyncio
async def test_the_blocking_lookup_refuses_to_run_on_an_event_loop_thread():
    registry = _GatedRegistry(answer=None)
    registry.gate.set()
    resolver = ActiveAdapterResolver(registry_factory=lambda: registry)

    with pytest.raises(RuntimeError) as raised:
        resolver.resolve(TENANT, "entity_extraction")
    assert str(raised.value) == (
        "active-adapter lookup for tenant 'acme:acme', agent type "
        "'entity_extraction' called on an event loop thread; await "
        "resolve_async instead"
    )
    assert registry.reads == []


@pytest.mark.asyncio
async def test_profile_selection_outage_fails_the_dspy_call(monkeypatch):
    registry = _GatedRegistry(error=ConnectionError("vespa refused"))
    registry.gate.set()
    monkeypatch.setattr(
        adapter_loader,
        "_RESOLVER",
        ActiveAdapterResolver(registry_factory=lambda: registry),
    )
    agent = _profile_selection_agent(_real_config_manager())
    module = _RecordingModule()

    with pytest.raises(AdapterLookupError) as raised:
        await agent.call_dspy(module, output_field="selected_profile")

    assert str(raised.value) == (
        "adapter registry lookup failed for tenant 'acme:acme', agent type "
        "'profile_selection': ConnectionError('vespa refused')"
    )
    assert module.models == []


def test_blocking_lookups_from_worker_threads_share_one_read():
    """Callers already on worker threads (the dispatcher's router binding)
    wait for the one read in flight and get its answer."""
    registry = _GatedRegistry(answer=_adapter("gateway_router_v3"))
    resolver = ActiveAdapterResolver(registry_factory=lambda: registry)
    together = threading.Barrier(8)
    answers: list[str] = []
    lock = threading.Lock()

    def lookup() -> None:
        together.wait(10)
        adapter = resolver.resolve(TENANT, "gateway_router")
        with lock:
            answers.append(adapter.name)

    threads = [threading.Thread(target=lookup) for _ in range(8)]
    for thread in threads:
        thread.start()
    deadline = time.monotonic() + 10
    while len(registry.reads) < 1 and time.monotonic() < deadline:
        time.sleep(0.005)
    time.sleep(0.2)
    registry.gate.set()
    for thread in threads:
        thread.join(10)

    assert answers == ["gateway_router_v3"] * 8
    assert [(t, a) for t, a, _ in registry.reads] == [(TENANT, "gateway_router")]


@pytest.mark.asyncio
async def test_a_lookup_whose_caller_is_cancelled_still_answers_the_others():
    """The call that started the read is cancelled while it runs: the read
    finishes and every other waiter gets its answer."""
    _use_worker_threads(WORKER_THREADS)
    registry = _GatedRegistry(answer=_adapter("profile_sft_v2"))
    resolver = ActiveAdapterResolver(registry_factory=lambda: registry)

    leader = asyncio.create_task(resolver.resolve_async(TENANT, "profile_selection"))
    await _until(lambda: len(registry.reads) == 1)
    waiters = [
        asyncio.create_task(resolver.resolve_async(TENANT, "profile_selection"))
        for _ in range(CONCURRENT_CALLS)
    ]
    await asyncio.sleep(0.05)
    leader.cancel()
    registry.gate.set()
    outcomes = await asyncio.gather(leader, *waiters, return_exceptions=True)

    assert type(outcomes[0]) is asyncio.CancelledError
    assert [o.name for o in outcomes[1:]] == ["profile_sft_v2"] * CONCURRENT_CALLS
    assert len(registry.reads) == 1
