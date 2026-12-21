"""The coding agent searches the tenant's own default code profile."""

from __future__ import annotations

import asyncio
import threading
from types import SimpleNamespace

import pytest

from cogniverse_foundation.config.manager import ConfigManager
from cogniverse_runtime.agent_dispatcher import AgentDispatcher, CodeContextUnavailable
from cogniverse_sdk.interfaces.backend import SchemaNotDeployedError
from tests.utils.memory_store import InMemoryConfigStore

pytestmark = [pytest.mark.unit, pytest.mark.ci_fast, pytest.mark.asyncio]

SHIPPED_CODE_PROFILE = "code_embeddinggemma2_sv"


def _dispatcher() -> AgentDispatcher:
    store = InMemoryConfigStore()
    store.initialize()
    dispatcher = object.__new__(AgentDispatcher)
    dispatcher._config_manager = ConfigManager(store=store)
    dispatcher._schema_loader = None
    return dispatcher


@pytest.fixture
def searches(monkeypatch):
    """Records each search and answers it with ``answer(tenant, profile)``."""
    seen = []
    script = SimpleNamespace(calls=seen, answer=lambda tenant_id, profile: [])

    class _Service:
        def __init__(self, **kwargs):
            pass

        def search(self, *, query, profile, tenant_id, top_k):
            seen.append((query, profile, tenant_id, top_k))
            return script.answer(tenant_id, profile)

    monkeypatch.setattr("cogniverse_agents.search.service.SearchService", _Service)
    return script


def _select(monkeypatch, defaults: dict) -> None:
    """Each tenant's ``backend.default_profiles``, by tenant."""
    from cogniverse_foundation.config import utils

    monkeypatch.setattr(
        utils,
        "get_config",
        lambda tenant_id, config_manager: {
            "backend": {"default_profiles": defaults[tenant_id]}
        },
    )


async def test_the_shipped_code_profile_is_searched(searches):
    searches.answer = lambda tenant_id, profile: [
        SimpleNamespace(to_dict=lambda: {"document_id": "store.py:save"})
    ]

    hits = await _dispatcher()._code_search("save a row", "acme:acme")

    assert hits == [{"document_id": "store.py:save"}]
    assert searches.calls == [("save a row", SHIPPED_CODE_PROFILE, "acme:acme", 10)]


async def test_a_tenant_that_selects_no_code_profile_has_no_code(searches, monkeypatch):
    _select(monkeypatch, {"acme:acme": {"wiki": {"profile": "wiki_semantic"}}})

    assert await _dispatcher()._code_search("save a row", "acme:acme") == []
    assert searches.calls == []


async def test_an_undeployed_schema_is_no_code_and_an_outage_raises(searches):
    def undeployed(tenant_id, profile):
        raise SchemaNotDeployedError(f"{profile} is not deployed")

    searches.answer = undeployed
    assert await _dispatcher()._code_search("q", "acme:acme") == []

    def down(tenant_id, profile):
        raise ConnectionError("vespa is down")

    searches.answer = down
    with pytest.raises(CodeContextUnavailable) as raised:
        await _dispatcher()._code_search("q", "acme:acme")
    assert (raised.value.profile, str(raised.value)) == (
        SHIPPED_CODE_PROFILE,
        "Code context for tenant acme:acme over profile "
        f"{SHIPPED_CODE_PROFILE} is unavailable: ConnectionError: vespa is down",
    )


async def test_an_unreadable_config_raises_naming_what_failed(searches, monkeypatch):
    from cogniverse_foundation.config import utils

    def unreadable(tenant_id, config_manager):
        raise ConnectionError("config store is down")

    monkeypatch.setattr(utils, "get_config", unreadable)

    with pytest.raises(CodeContextUnavailable) as raised:
        await _dispatcher()._code_search("q", "acme:acme")

    assert str(raised.value) == (
        "Code context for tenant acme:acme is unavailable: ConnectionError: "
        "config store is down"
    )
    assert searches.calls == []


async def test_concurrent_searches_each_use_their_own_tenants_profile(
    searches, monkeypatch
):
    _select(
        monkeypatch,
        {
            "acme:acme": {"code": {"profile": SHIPPED_CODE_PROFILE}},
            "beta:beta": {"code": {"profile": "code_lateon_mv"}},
        },
    )
    barrier = threading.Barrier(2)

    def answer(tenant_id, profile):
        barrier.wait(timeout=5)
        return [SimpleNamespace(to_dict=lambda: {"tenant": tenant_id, "in": profile})]

    searches.answer = answer
    dispatcher = _dispatcher()

    found = await asyncio.gather(
        dispatcher._code_search("q", "acme:acme"),
        dispatcher._code_search("q", "beta:beta"),
    )

    assert found == [
        [{"tenant": "acme:acme", "in": SHIPPED_CODE_PROFILE}],
        [{"tenant": "beta:beta", "in": "code_lateon_mv"}],
    ]
