"""Which agent the router has take a step, with the served decision model.

The agents named to the router are the ones the dispatcher derives from the
shipped configuration; each decision is one call to the cluster's gliclass
service, about the request as typed.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from cogniverse_agents.gateway_agent import (
    STEP_DECISION_UNAVAILABLE,
    GatewayAgent,
    GatewayDeps,
    RouterBinding,
    StepAgentDecision,
)
from cogniverse_core.common.agent_models import AgentEndpoint
from cogniverse_core.common.models.model_loaders import RemoteGliclassClient
from cogniverse_core.registries.agent_registry import AgentRegistry
from cogniverse_foundation.config.manager import ConfigManager
from cogniverse_foundation.inference_specs import get_inference_service_spec
from cogniverse_foundation.telemetry.request_degradation import (
    collecting_degradations,
)
from cogniverse_runtime.agent_dispatcher import AgentDispatcher
from tests.utils.memory_store import InMemoryConfigStore
from tests.utils.shipped_agents import shipped_planner_agent, shipped_route_agent

pytestmark = [pytest.mark.integration, pytest.mark.local_only]

TENANT = "stepdecision:real"
# Requests a deployment answered with a search and a written answer.
ONE_SEARCH = [
    "compare what the maintenance log says about the harbour crane with "
    "the crane inspection clips",
    "which crane parts were replaced in March and where is the hoist "
    "brake handled in the code",
    "find the crane clips and the notes about the night shifts",
    "explain why the crane was out of service and summarise what the inspector checked",
    "what do the notes and the clips say about the hoist brake, and how do they differ",
    "evaluate how the two onboarding guides differ",
    "what tags did the polish advert end up with",
    "summarize quantum computing research",
]
ASKS_FOR = [
    ("analyse the tone of the interview transcripts", "text_analysis_agent"),
    ("classify the support notes by topic", "text_analysis_agent"),
    (
        "investigate thoroughly why ingestion slowed down, following every "
        "lead across the sources",
        "deep_research_agent",
    ),
    (
        "write a python script that counts distinct videos per tenant",
        "coding_agent",
    ),
    ("fix the bug in the cache key function and run the tests", "coding_agent"),
    (
        "extract the people, places and organisations named in the board meeting notes",
        "entity_extraction_agent",
    ),
    ("expand this search with synonyms: heap size", "query_enhancement_agent"),
    (
        "which search profile should be used for a slide deck with charts",
        "profile_selection_agent",
    ),
]


@pytest.fixture(scope="module")
def step_agents() -> dict:
    """The agents the router may name for a tenant of a deployment running
    every agent the shipped configuration enables."""
    shipped = json.loads(Path("configs/config.json").read_text())["agents"]
    store = InMemoryConfigStore()
    store.initialize()
    config_manager = ConfigManager(store=store)
    registry = AgentRegistry(tenant_id=TENANT, config_manager=config_manager)
    for name, entry in shipped.items():
        if entry.get("enabled", True):
            registry.register_agent(
                AgentEndpoint(
                    name=name,
                    url="http://runtime.test",
                    capabilities=entry["capabilities"],
                    modalities=entry.get("modalities", []),
                )
            )
    dispatcher = AgentDispatcher(
        agent_registry=registry,
        config_manager=config_manager,
        schema_loader=MagicMock(),
    )
    agents = dispatcher._plan_step_agents(TENANT)
    assert agents == {
        name: shipped[name]["description"]
        for name in (
            "text_analysis_agent",
            "deep_research_agent",
            "coding_agent",
            "entity_extraction_agent",
            "query_enhancement_agent",
            "profile_selection_agent",
        )
    }
    return agents


def _gateway(url: str, step_agents: dict) -> tuple[GatewayAgent, RouterBinding]:
    binding = RouterBinding(
        RemoteGliclassClient(url, get_inference_service_spec("gliclass").model_id),
        {"video": "Videos"},
        None,
        None,
        None,
        None,
        None,
        step_agents,
    )
    gateway = GatewayAgent(deps=GatewayDeps())
    gateway.set_routes(shipped_route_agent, shipped_planner_agent)
    return gateway, binding


@pytest.fixture(scope="module")
def served(remote_inference, step_agents):
    return _gateway(remote_inference.resolve("gliclass").base_url, step_agents)


@pytest.mark.parametrize("query", ONE_SEARCH)
def test_a_request_a_search_and_an_answer_serve_names_no_agent(served, query):
    agent, binding = served
    decided = agent._ask_step_agent(binding, query)

    assert (decided.decision, decided.agent) == ("none", None)


@pytest.mark.parametrize("query, wanted", ASKS_FOR)
def test_a_request_for_what_one_agent_does_names_that_agent(served, query, wanted):
    agent, binding = served
    decided = agent._ask_step_agent(binding, query)

    assert (decided.decision, decided.agent) == ("agent", wanted)


@pytest.mark.asyncio
async def test_concurrent_requests_each_get_their_own_decision(served):
    agent, binding = served
    queries = [query for query, _ in ASKS_FOR] + ONE_SEARCH

    decided = await asyncio.gather(
        *(asyncio.to_thread(agent._ask_step_agent, binding, q) for q in queries)
    )

    assert [d.agent for d in decided] == [wanted for _, wanted in ASKS_FOR] + [
        None
    ] * len(ONE_SEARCH)


def test_a_decision_model_that_is_down_names_no_agent_and_says_so(step_agents):
    agent, binding = _gateway("http://127.0.0.1:29071", step_agents)

    with collecting_degradations() as collected:
        decided = agent._ask_step_agent(binding, ASKS_FOR[0][0])

    assert decided == StepAgentDecision("router_unavailable")
    assert [(d.reason, d.detail.split(":")[0]) for d in collected] == [
        (STEP_DECISION_UNAVAILABLE, "ConnectionError")
    ]
