"""An artefact-store outage is a named overlay state, not a silent default.

``resolve_artefact_for_request`` keeps serving the request on default prompts
— raising would fail every request for the outage's duration — but the overlay
it returns says ``store_unavailable``/``error``, so "the store is down" is
never read as "this tenant promoted nothing and selected no variant".
"""

import logging
from unittest.mock import AsyncMock

import pytest

from cogniverse_agents.optimizer.artifact_manager import (
    ARTIFACT_LOAD_ERROR,
    ARTIFACT_LOAD_LOADED,
    ARTIFACT_LOAD_STORE_UNAVAILABLE,
)
from cogniverse_foundation.telemetry.providers.base import (
    DatasetStoreUnavailableError,
)
from cogniverse_runtime.agent_dispatcher import AgentDispatcher
from cogniverse_runtime.routers import admin as admin_router

pytestmark = [pytest.mark.unit, pytest.mark.ci_fast]


def _dispatcher(factory):
    d = object.__new__(AgentDispatcher)
    d._artifact_manager_factory = factory
    return d


@pytest.mark.asyncio
async def test_factory_outage_returns_store_unavailable_overlay(caplog):
    def _boom(tenant_id):
        raise DatasetStoreUnavailableError(
            "store down", endpoint="http://phoenix:6006", dataset="dspy-model-acme-x"
        )

    d = _dispatcher(_boom)
    with caplog.at_level(logging.WARNING):
        result = await d.resolve_artefact_for_request(
            "search_agent", "acme:acme", "seed-1"
        )

    assert result == {
        "prompts": None,
        "served_from": "default",
        "version": None,
        "variant_id": None,
        "artifact_load_status": ARTIFACT_LOAD_STORE_UNAVAILABLE,
        "variant_lookup_status": ARTIFACT_LOAD_LOADED,
        "error": "DatasetStoreUnavailableError: store down",
    }
    assert [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING] == [
        "Artefact resolution for agent=search_agent tenant=acme:acme failed "
        "(store_unavailable) — serving default prompts: store down"
    ]


@pytest.mark.asyncio
async def test_load_failure_returns_error_overlay_with_the_resolved_variant(
    caplog, monkeypatch
):
    am = AsyncMock()
    am.load_for_request = AsyncMock(side_effect=RuntimeError("Phoenix read failed"))

    d = _dispatcher(lambda tenant_id: am)
    monkeypatch.setattr(
        admin_router,
        "cached_signature_variants",
        AsyncMock(return_value={"search_agent": "variant-b", "other": "variant-c"}),
    )

    with caplog.at_level(logging.WARNING):
        result = await d.resolve_artefact_for_request(
            "search_agent", "acme:acme", "seed-1"
        )

    assert result == {
        "prompts": None,
        "served_from": "default",
        "version": None,
        "variant_id": "variant-b",
        "artifact_load_status": ARTIFACT_LOAD_ERROR,
        "variant_lookup_status": ARTIFACT_LOAD_LOADED,
        "error": "RuntimeError: Phoenix read failed",
    }
    assert [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING] == [
        "Artefact resolution for agent=search_agent tenant=acme:acme failed "
        "(error) — serving default prompts: Phoenix read failed"
    ]


@pytest.mark.asyncio
async def test_variant_store_outage_serves_the_default_variant_and_names_it(
    caplog, monkeypatch
):
    from cogniverse_sdk.interfaces.config_store import ConfigStoreUnavailableError

    am = AsyncMock()
    am.load_for_request = AsyncMock(
        return_value={
            "prompts": None,
            "served_from": "default",
            "version": None,
            "variant_id": "default",
        }
    )
    lookup = AsyncMock(side_effect=ConfigStoreUnavailableError("vespa down"))
    monkeypatch.setattr(admin_router, "cached_signature_variants", lookup)

    with caplog.at_level(logging.WARNING):
        result = await _dispatcher(lambda tenant_id: am).resolve_artefact_for_request(
            "search_agent", "acme:acme", "seed-1"
        )

    assert result == {
        "prompts": None,
        "served_from": "default",
        "version": None,
        "variant_id": "default",
        "artifact_load_status": ARTIFACT_LOAD_LOADED,
        "variant_lookup_status": ARTIFACT_LOAD_STORE_UNAVAILABLE,
    }
    assert am.load_for_request.await_args.kwargs == {
        "request_seed": "seed-1",
        "variant_id": "default",
    }
    assert [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING] == [
        "Signature-variant lookup for agent=search_agent tenant=acme:acme failed "
        "(store_unavailable) — serving the default variant: vespa down"
    ]


@pytest.mark.asyncio
async def test_no_factory_configured_returns_no_overlay():
    assert (
        await _dispatcher(None).resolve_artefact_for_request(
            "search_agent", "acme:acme", "seed-1"
        )
        is None
    )


@pytest.mark.asyncio
async def test_each_outage_is_recorded_for_the_request(monkeypatch):
    from cogniverse_foundation.telemetry.request_degradation import (
        Degradation,
        collecting_degradations,
    )
    from cogniverse_sdk.interfaces.config_store import ConfigStoreUnavailableError

    def _boom(tenant_id):
        raise DatasetStoreUnavailableError(
            "store down", endpoint="http://phoenix:6006", dataset="dspy-model-acme-x"
        )

    failing_load = AsyncMock()
    failing_load.load_for_request = AsyncMock(
        side_effect=RuntimeError("Phoenix read failed")
    )
    loaded = AsyncMock()
    loaded.load_for_request = AsyncMock(
        return_value={
            "prompts": None,
            "served_from": "default",
            "version": None,
            "variant_id": "default",
        }
    )
    monkeypatch.setattr(
        admin_router,
        "cached_signature_variants",
        AsyncMock(side_effect=ConfigStoreUnavailableError("vespa down")),
    )

    recorded = []
    for factory in (_boom, lambda tenant_id: failing_load):
        with collecting_degradations() as collected:
            await _dispatcher(factory).resolve_artefact_for_request(
                "search_agent", "acme:acme", "seed-1"
            )
        recorded.append(collected)
    monkeypatch.setattr(
        admin_router, "cached_signature_variants", AsyncMock(return_value={})
    )
    with collecting_degradations() as collected:
        await _dispatcher(lambda tenant_id: loaded).resolve_artefact_for_request(
            "search_agent", "acme:acme", "seed-1"
        )
    recorded.append(collected)

    assert recorded == [
        [
            Degradation(
                "artefact_store_unavailable",
                "search_agent: DatasetStoreUnavailableError: store down",
            )
        ],
        [
            Degradation(
                "signature_variant_store_unavailable",
                "search_agent: ConfigStoreUnavailableError: vespa down",
            ),
            Degradation(
                "artefact_error", "search_agent: RuntimeError: Phoenix read failed"
            ),
        ],
        [],
    ]
