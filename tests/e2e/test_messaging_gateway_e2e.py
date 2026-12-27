"""
End-to-end tests for messaging gateway with real services.

Tests the full flow: mock Telegram updates → gateway handler → real runtime API.
Real Mem0 for conversation history. Real invite token flow.

Requires the deployed cluster: runtime at localhost:33000 and the configured
LM endpoint.
"""

import logging
import re

import httpx
import pytest
from cogniverse_messaging.command_router import parse_message
from cogniverse_messaging.runtime_client import RuntimeClient
from cogniverse_messaging.telegram_handler import format_agent_response

from tests.e2e.conftest import (
    assert_complex_reply,
    assert_telegram_chunks,
    expected_gateway_routing,
)

logger = logging.getLogger(__name__)

from cogniverse_runtime.harness_turn import extract_answer_text

pytestmark = [pytest.mark.e2e]

RUNTIME_URL = "http://localhost:33000"

SEARCH_RESPONSE_FIELDS = {
    "status",
    "agent",
    "message",
    "answer",
    "results_count",
    "results",
    "profile",
    "profiles",
    "degraded_profiles",
    "modality",
    "query_rewrite",
    "search_mode",
    "span_id",
}


def _assert_search_response(
    response: dict, query: str, *, managed_context: bool = False
) -> None:
    """The dispatcher's search_agent payload: fixed keys (plus the multi-turn
    pair when a conversation history was resolved), count == len(results), and
    the message naming that count and the query the search actually ran.

    A dispatch with a context_id has its history kept by the server, and the
    envelope reports that history's read in a ``conversation`` block."""
    multi_turn = {"original_query", "rewritten_query"}
    expected_fields = SEARCH_RESPONSE_FIELDS | (
        {"conversation"} if managed_context else set()
    )
    assert set(response) - multi_turn == expected_fields, response
    if managed_context:
        conversation = response["conversation"]
        assert set(conversation) == {"state", "turn_count", "reason"}, response
        assert conversation["state"] == "loaded", response
        assert conversation["reason"] is None, response
        # Turns are saved as user/assistant pairs, so a loaded history is even.
        assert isinstance(conversation["turn_count"], int), response
        assert conversation["turn_count"] % 2 == 0, response
    assert set(response) & multi_turn in (set(), multi_turn), response
    if multi_turn <= set(response):
        assert response["original_query"] == query, response
    assert response["status"] == "success", response
    assert response["agent"] == "search_agent", response
    # Both dispatches search the tenant's video corpus.
    assert response["modality"] == "video", response
    # The search span a client rates the results on: the cluster runs with
    # telemetry on, so it is always the span's 16-hex-digit id.
    assert re.fullmatch(r"[0-9a-f]{16}", response["span_id"]), response
    # The rewrite reports here and nowhere else: a top-level enhanced_query is
    # the inline-routing shape the A2A response does not carry.
    assert set(response["query_rewrite"]) == {"enhanced_query", "degraded"}, response
    without_answer = {k: v for k, v in response.items() if k != "answer"}
    assert response["answer"] == extract_answer_text(without_answer), response
    assert response["results_count"] == len(response["results"]), response
    # The reply names the query as asked; a rewrite is reported under
    # query_rewrite.
    assert response["message"] == (
        f"Found {response['results_count']} results for '{query}'"
        if response["results_count"]
        else f"No results found for '{query}'"
    ), response


def _assert_gateway_response(response: dict, query: str) -> None:
    """The gateway triage block plus the path-specific payload shape."""
    assert response["status"] == "success", response
    gw = response["gateway"]
    assert set(gw) == {
        "complexity",
        "modality",
        "generation_type",
        "routed_to",
        "confidence",
        "fast_path_confidence_threshold",
        "gliner_threshold",
        "router_decision",
        "steps_decision",
        "wants_decision",
        "form_decision",
        "step_decision",
        "step_agent",
    }, gw
    assert (gw["complexity"], gw["routed_to"]) == expected_gateway_routing(gw)
    if gw["complexity"] == "simple":
        assert response["agent"] == "gateway_agent", response
        assert response["downstream_result"]["status"] == "success", response
        assert response["downstream_result"]["agent"] == gw["routed_to"], response
    else:
        assert_complex_reply(response, query, gw)


async def _assert_runtime_ready() -> None:
    # /health/live is cheap; /health does backend + registry lookups and
    # can block under LLM load.
    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            response = await client.get(f"{RUNTIME_URL}/health/live")
    except httpx.HTTPError as exc:
        raise AssertionError(
            f"Runtime liveness endpoint must be reachable at {RUNTIME_URL}"
        ) from exc
    assert response.status_code == 200, (
        f"Runtime liveness must return HTTP 200; got {response.status_code}: "
        f"{response.text}"
    )
    assert response.json() == {"status": "alive"}, response.json()


class TestRuntimeClientIntegration:
    """Test RuntimeClient against real runtime API."""

    async def test_health_check(self):
        await _assert_runtime_ready()
        client = RuntimeClient(RUNTIME_URL)
        try:
            result = await client.health()
            assert result is True
        finally:
            await client.close()

    async def test_dispatch_gateway_agent(self):
        """Dispatch a query to gateway_agent via real runtime."""
        await _assert_runtime_ready()
        query = "Show me videos about machine learning"
        client = RuntimeClient(RUNTIME_URL)
        try:
            response = await client.dispatch_agent(
                agent_name="gateway_agent",
                query=query,
                tenant_id="flywheel_org:production",
                context_id="test_chat_123",
                top_k=3,
            )
            assert response.get("status") != "error", (
                f"Agent dispatch failed: {response}"
            )
            _assert_gateway_response(response, query)
        finally:
            await client.close()

    async def test_dispatch_search_agent(self):
        """Dispatch a search query via real runtime."""
        await _assert_runtime_ready()
        client = RuntimeClient(RUNTIME_URL)
        try:
            response = await client.dispatch_agent(
                agent_name="search_agent",
                query="people exercising",
                tenant_id="flywheel_org:production",
                top_k=3,
            )
            assert response.get("status") != "error", (
                f"Search dispatch failed: {response}"
            )
            _assert_search_response(response, "people exercising")
            assert response["results_count"] <= 3, response
        finally:
            await client.close()


class TestInviteTokenIntegration:
    """Test invite token creation via real admin API."""

    async def test_create_invite_token_via_api(self):
        """Create invite token through the admin endpoint."""
        await _assert_runtime_ready()
        client = RuntimeClient(RUNTIME_URL)
        try:
            token = await client.create_invite_token(
                tenant_id="flywheel_org:production",
                expires_in_hours=1,
            )
            assert re.fullmatch(r"[0-9a-f]{32}", token), token  # uuid4 hex
            assert len(token) == 32  # uuid4 hex
        finally:
            await client.close()


class TestMessageHandlingIntegration:
    """Test message handling flow with real runtime."""

    async def test_full_message_flow(self):
        """Parse command → dispatch to runtime → format response."""
        await _assert_runtime_ready()
        parsed = parse_message(text="/search videos of cats playing")
        assert (parsed.agent_name, parsed.route, parsed.answer) == (
            "gateway_agent",
            {"form": "raw_results"},
            "never",
        )

        client = RuntimeClient(RUNTIME_URL)
        try:
            response = await client.dispatch_agent(
                agent_name=parsed.agent_name,
                query=parsed.query,
                tenant_id="flywheel_org:production",
                context_id="integration_test_chat",
                top_k=3,
                route=parsed.route,
                answer=parsed.answer,
            )

            # The command fixed the form and asked for hits only: the reply
            # is the search of the source the router read in the query, by
            # the agent the registry names for it.
            assert response["status"] == "success", response
            assert response["agent"] == "gateway_agent", response
            gw = response["gateway"]
            assert (gw["generation_type"], gw["form_decision"]) == (
                "raw_results",
                "fixed",
            ), gw
            assert response["downstream_result"]["agent"] == gw["routed_to"], response
            assert "written" not in response, response
            assert response["conversation"]["state"] == "loaded", response
            assert response["results_count"] == len(response["results"]), response
            assert response["results_count"] <= 3, response
            chunks = format_agent_response(response)
            assert_telegram_chunks(chunks, response)
        finally:
            await client.close()

    async def test_plain_text_routes_through_gateway_agent(self):
        """Plain text → gateway_agent → response formatted."""
        await _assert_runtime_ready()
        parsed = parse_message(text="What videos do you have about cooking?")
        assert parsed.agent_name == "gateway_agent"

        client = RuntimeClient(RUNTIME_URL)
        try:
            response = await client.dispatch_agent(
                agent_name=parsed.agent_name,
                query=parsed.query,
                tenant_id="flywheel_org:production",
                context_id="integration_test_chat_2",
                top_k=3,
            )

            _assert_gateway_response(response, parsed.query)
            chunks = format_agent_response(response)
            assert_telegram_chunks(chunks, response)
        finally:
            await client.close()
