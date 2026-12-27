"""The agents the shipped configuration declares, as registrations, and the
routes they serve."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, Optional

from cogniverse_agents.cited_answer_agent import CITED_ANSWER_CAPABILITY
from cogniverse_agents.search_plan_agent import SEARCH_PLAN_CAPABILITY
from cogniverse_core.common.agent_models import AgentEndpoint
from cogniverse_core.common.router_vocabulary import REPLY_FORMS, ROUTER_SOURCES
from cogniverse_core.registries.agent_registry import (
    AgentRegistry,
    endpoint_from_data,
    planning_agents,
    retrieval_agent_sources,
)
from cogniverse_foundation.config.manager import ConfigManager
from tests.utils.memory_store import InMemoryConfigStore

SHIPPED_AGENTS: dict = json.loads(
    (Path(__file__).resolve().parents[2] / "configs" / "config.json").read_text()
)["agents"]


def shipped_endpoint(name: str, **overrides) -> AgentEndpoint:
    """The registration of the shipped agent ``name``: its declared
    capabilities, modalities and token streaming, with ``overrides``."""
    return endpoint_from_data({**SHIPPED_AGENTS[name], "name": name, **overrides})


def register_shipped_agents(
    registry: AgentRegistry, names: Optional[Iterable[str]] = None, **overrides
) -> AgentRegistry:
    """Register ``names`` (every enabled shipped agent when None) in
    ``registry`` as configured agents."""
    for name in names or [
        name for name, entry in SHIPPED_AGENTS.items() if entry.get("enabled", True)
    ]:
        registry.register_agent(shipped_endpoint(name, **overrides))
    return registry


def shipped_registry(tenant_id: str = "shipped:routes") -> AgentRegistry:
    """A registry serving every enabled shipped agent."""
    store = InMemoryConfigStore()
    store.initialize()
    return register_shipped_agents(
        AgentRegistry(tenant_id=tenant_id, config_manager=ConfigManager(store=store))
    )


_REGISTRY = shipped_registry()


def shipped_route(source: str, form: str = "raw_results") -> str:
    """The shipped agent ``form`` for ``source`` is routed to."""
    return _REGISTRY.agent_serving(source, form).agent


async def shipped_route_agent(source: str, form: str) -> str:
    """``shipped_route`` as a gateway takes it (``GatewayAgent.set_routes``)."""
    return shipped_route(source, form)


async def shipped_planner_agent() -> str:
    """The shipped planner as a gateway takes it (``GatewayAgent.set_routes``)."""
    return SHIPPED_PLANNER


def serve_shipped_routes(registry):
    """Have a registry stand-in name the shipped agent of each route, as a
    registry of the shipped agents does."""
    registry.agents_serving = _REGISTRY.agents_serving
    registry.agent_serving = _REGISTRY.agent_serving
    registry.agent_declaring = _REGISTRY.agent_declaring
    return registry


# Every shipped agent a route goes to.
SHIPPED_ROUTE_AGENTS: list = sorted(
    {shipped_route(source, form) for source in ROUTER_SOURCES for form in REPLY_FORMS}
)

# The shipped agent that searches each source.
SHIPPED_RETRIEVAL_AGENT: dict = {
    source: shipped_route(source) for source in ROUTER_SOURCES
}

# The source each shipped searching agent serves.
SHIPPED_SOURCE_OF_AGENT: dict = retrieval_agent_sources(SHIPPED_AGENTS)

# The shipped agents a planned request runs itself: the one that plans its
# searches and the one that writes its answer.
SHIPPED_PLANNER: str = _REGISTRY.agent_declaring(SEARCH_PLAN_CAPABILITY).name
SHIPPED_WRITER: str = _REGISTRY.agent_declaring(CITED_ANSWER_CAPABILITY).name
SHIPPED_PLANNED_SEARCH_AGENTS: list = [SHIPPED_PLANNER, SHIPPED_WRITER]

# The shipped agents that plan searches, as the learned plans recognise them.
SHIPPED_PLANNERS: frozenset = planning_agents(SHIPPED_AGENTS, {})
