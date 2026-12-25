"""Which agents the search planner has take a step, with the served model.

The agents offered are the ones the dispatcher derives from the shipped
configuration; the plan is one call to the production Gemma.
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock

import dspy
import pytest

from cogniverse_agents.search_plan_agent import (
    FoundItem,
    SearchPlanAgent,
    SearchPlanDeps,
    SearchPlanInput,
)
from cogniverse_core.common.agent_models import AgentEndpoint
from cogniverse_core.registries.agent_registry import AgentRegistry
from cogniverse_foundation.config.manager import ConfigManager
from cogniverse_runtime.agent_dispatcher import AgentDispatcher
from tests.agents.integration.conftest import skip_if_no_lm
from tests.utils.memory_store import InMemoryConfigStore

pytestmark = [pytest.mark.integration, pytest.mark.asyncio]

TENANT = "plansteps:real"
SOURCES = ["video", "document", "code"]
FOUND = [
    FoundItem(
        source="document",
        title="Harbour crane maintenance log",
        text=(
            "The gantry crane was out of service twice in March. The crew "
            "replaced the hoist brake and say they are worn out by the night "
            "shifts and angry that spare parts take three weeks to arrive."
        ),
    ),
    FoundItem(
        source="video",
        title="Crane inspection walkthrough",
        text="An inspector walks along the gantry rail and checks the hoist.",
    ),
]


@pytest.fixture(scope="module")
def step_agents() -> dict:
    """The agents a plan may name for a tenant of a deployment running every
    agent the shipped configuration enables."""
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


async def _steps(query: str, agents: dict) -> list:
    planner = SearchPlanAgent(deps=SearchPlanDeps())
    planner.telemetry_manager = None
    plan = await planner.process(
        SearchPlanInput(
            query=query,
            tenant_id=TENANT,
            found=FOUND,
            sources=SOURCES,
            searched=[],
            agents=agents,
            budget_s=60.0,
        )
    )
    return plan.steps


@skip_if_no_lm
@pytest.mark.parametrize(
    "query",
    [
        "compare what the maintenance log says about the harbour crane with "
        "the crane inspection clips",
        "which crane parts were replaced in March and where is the hoist "
        "brake handled in the code",
        "find the crane clips and the notes about the night shifts",
        "explain why the crane was out of service and summarise what the "
        "inspector checked",
        "what do the notes and the clips say about the hoist brake, and how do "
        "they differ",
    ],
)
async def test_a_request_for_what_was_searched_names_no_step(
    dspy_lm, step_agents, query
):
    with dspy.context(lm=dspy_lm):
        assert await _steps(query, step_agents) == []


@skip_if_no_lm
@pytest.mark.parametrize(
    "query, agent",
    [
        (
            "find the harbour crane maintenance notes and analyse the sentiment "
            "of what the crew wrote in them",
            "text_analysis_agent",
        ),
        (
            "find the crane notes and write a python script that counts the "
            "outages per month",
            "coding_agent",
        ),
    ],
)
async def test_a_request_for_what_one_agent_does_names_that_agent(
    dspy_lm, step_agents, query, agent
):
    with dspy.context(lm=dspy_lm):
        assert await _steps(query, step_agents) == [agent]
