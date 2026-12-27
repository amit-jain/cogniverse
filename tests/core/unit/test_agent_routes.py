"""Which registered agent serves a form of reply for a source."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from cogniverse_core.common.agent_models import AgentEndpoint
from cogniverse_core.common.router_vocabulary import (
    CAPABILITY_OF_FORM,
    PLANNED_SEARCH_CAPABILITIES,
    REPLY_FORMS,
    ROUTE_KEYS,
    ROUTER_SOURCES,
    capability_agents_problems,
    fixed_route,
    route_agents_problems,
    route_key,
)
from cogniverse_core.registries.agent_registry import (
    AgentRegistry,
    NoAgentServesRouteError,
    RegistrySnapshot,
    RegistryVersion,
    RouteChoice,
    configured_routes,
    endpoint_data,
    endpoint_from_data,
    planning_agents,
    retrieval_agent_sources,
    serves_a_route,
)
from cogniverse_foundation.config.manager import ConfigManager
from cogniverse_foundation.config.unified_config import RoutingConfigUnified
from tests.utils.memory_store import InMemoryConfigStore
from tests.utils.shipped_agents import SHIPPED_AGENTS, shipped_registry

pytestmark = [pytest.mark.unit, pytest.mark.ci_fast]

TENANT = "acme:prod"
REPO = Path(__file__).resolve().parents[3]
# The agent each route went to when a fixed table named it.
ROUTES = {
    ("video", "raw_results"): "search_agent",
    ("image", "raw_results"): "image_search_agent",
    ("audio", "raw_results"): "audio_analysis_agent",
    ("document", "raw_results"): "document_agent",
    ("code", "raw_results"): "code_search_agent",
    ("wiki", "raw_results"): "wiki_search_agent",
    ("video", "summary"): "summarizer_agent",
    ("image", "summary"): "summarizer_agent",
    ("audio", "summary"): "summarizer_agent",
    ("document", "summary"): "summarizer_agent",
    ("code", "summary"): "summarizer_agent",
    ("wiki", "summary"): "summarizer_agent",
    ("video", "detailed_report"): "detailed_report_agent",
    ("image", "detailed_report"): "detailed_report_agent",
    ("audio", "detailed_report"): "detailed_report_agent",
    ("document", "detailed_report"): "detailed_report_agent",
    ("code", "detailed_report"): "detailed_report_agent",
    ("wiki", "detailed_report"): "detailed_report_agent",
}


def _config_manager() -> ConfigManager:
    store = InMemoryConfigStore()
    store.initialize()
    return ConfigManager(store=store)


def _registry(*agents: AgentEndpoint) -> AgentRegistry:
    registry = AgentRegistry(tenant_id=TENANT, config_manager=_config_manager())
    for agent in agents:
        registry.register_agent(agent)
    return registry


def _agent(name: str, capabilities=("retrieval",), modalities=("document",)):
    return AgentEndpoint(
        name=name,
        url="http://agents.example:9000",
        capabilities=list(capabilities),
        modalities=list(modalities),
    )


def test_the_vocabulary_names_one_capability_for_each_form_of_reply():
    assert REPLY_FORMS == ("raw_results", "summary", "detailed_report")
    assert CAPABILITY_OF_FORM == {
        "raw_results": "retrieval",
        "summary": "summarization",
        "detailed_report": "detailed_report",
    }
    assert route_key("video", "raw_results") == "video:raw_results"


@pytest.mark.parametrize(
    "path",
    [
        "configs/config.json",
        "configs/examples/config.example.json",
    ],
)
def test_each_route_has_exactly_the_one_shipped_agent_the_table_named(path):
    declared = json.loads((REPO / path).read_text())["agents"]
    registry = _registry(
        *(
            endpoint_from_data({**entry, "name": name})
            for name, entry in declared.items()
            if entry.get("enabled", True)
        )
    )

    serving = {
        (source, form): [agent.name for agent in registry.agents_serving(source, form)]
        for form in REPLY_FORMS
        for source in ROUTER_SOURCES
    }

    assert serving == {route: [agent] for route, agent in ROUTES.items()}
    assert {route: registry.agent_serving(*route) for route in ROUTES} == {
        route: RouteChoice(agent) for route, agent in ROUTES.items()
    }


def test_the_chart_serves_every_route_with_the_shipped_declarations():
    """The chart's configuration is a template, so its declarations are read
    as text: each agent's modalities and capabilities lines."""
    chart = (REPO / "charts/cogniverse/files/config.json").read_text()
    section = chart[chart.index('"agents": {') :]
    section = section[: section.index("\n  },")]
    names = re.findall(r'^    "([a-z_]+)": \{', section, re.MULTILINE)

    def declared(name: str, key: str) -> list:
        entry = section[section.index(f'"{name}": {{') :]
        entry = entry[: entry.index("\n    }")]
        if f'"{key}": [' not in entry:
            return []
        listed = entry[entry.index(f'"{key}": [') + len(f'"{key}": [') :]
        return json.loads("[" + listed[: listed.index("]")] + "]")

    assert sorted(set(ROUTES.values()) - set(names)) == []
    assert {
        name: (declared(name, "modalities"), declared(name, "capabilities"))
        for name in names
    } == {
        name: (
            SHIPPED_AGENTS[name].get("modalities", []),
            SHIPPED_AGENTS[name]["capabilities"],
        )
        for name in names
    }


def test_the_shipped_searching_agents_each_name_their_one_source():
    assert retrieval_agent_sources(SHIPPED_AGENTS) == {
        "search_agent": "video",
        "image_search_agent": "image",
        "audio_analysis_agent": "audio",
        "document_agent": "document",
        "code_search_agent": "code",
        "wiki_search_agent": "wiki",
    }
    assert (
        retrieval_agent_sources(
            {
                "both_agent": {
                    "capabilities": ["retrieval"],
                    "modalities": ["video", "audio"],
                },
                "writer_agent": {
                    "capabilities": ["summarization"],
                    "modalities": ["video"],
                },
                "bare_agent": {},
            }
        )
        == {}
    )


def test_which_shipped_agents_the_gateway_routes_to():
    registry = shipped_registry()

    assert sorted(
        name for name, agent in registry.agents.items() if serves_a_route(agent)
    ) == sorted(set(ROUTES.values()))
    assert [
        serves_a_route(agent)
        for agent in (
            _agent("no_source", modalities=()),
            _agent("no_form", capabilities=("search",)),
            _agent("report_only", capabilities=("detailed_report",)),
        )
    ] == [False, False, True]


def test_a_modality_outside_the_router_sources_is_refused():
    with pytest.raises(ValueError) as refused:
        _agent("loud_agent", modalities=("VIDEO", "document", "notes"))

    assert str(refused.value) == (
        "Agent 'loud_agent' declares modalities ['VIDEO', 'notes']; a modality "
        "is one of ['video', 'image', 'audio', 'document', 'code', 'wiki']"
    )


def test_a_registration_keeps_its_modalities_through_its_stored_form():
    agent = _agent("notes_agent", modalities=("document", "wiki"))

    data = endpoint_data(agent)

    assert data["modalities"] == ["document", "wiki"]
    assert endpoint_from_data(json.loads(json.dumps(data))) == agent
    assert endpoint_from_data({"name": "bare", "url": "http://a:1"}).modalities == []


class TestWhichAgentARouteGoesTo:
    def test_the_agent_the_tenant_prefers_when_it_serves_the_route(self):
        registry = _registry(_agent("document_agent"), _agent("notes_agent"))

        assert registry.agent_serving(
            "document", "raw_results", preferred="notes_agent"
        ) == RouteChoice("notes_agent")

    def test_several_configured_agents_go_by_name(self):
        registry = _registry(_agent("notes_agent"), _agent("document_agent"))

        assert [a.name for a in registry.agents_serving("document", "raw_results")] == [
            "document_agent",
            "notes_agent",
        ]
        assert registry.agent_serving("document", "raw_results") == RouteChoice(
            "document_agent"
        )

    @pytest.mark.parametrize(
        "preferred, why",
        [
            ("ghost_agent", "not registered"),
            ("video_agent", "serves another source"),
            ("writer_agent", "serves another form"),
            ("paused_agent", "disabled"),
        ],
    )
    def test_a_preferred_agent_that_does_not_serve_the_route_is_named(
        self, preferred, why
    ):
        registry = _registry(
            _agent("document_agent"),
            _agent("video_agent", modalities=("video",)),
            _agent("writer_agent", capabilities=("summarization",)),
            _agent("paused_agent"),
        )

        assert registry.agent_serving(
            "document", "raw_results", preferred=preferred, disabled={"paused_agent"}
        ) == RouteChoice("document_agent", unavailable=preferred)

    def test_a_disabled_agent_serves_nothing(self):
        registry = _registry(_agent("document_agent"), _agent("notes_agent"))

        assert registry.agent_serving(
            "document", "raw_results", disabled={"document_agent"}
        ) == RouteChoice("notes_agent")

    @pytest.mark.parametrize(
        "source, form, message",
        [
            (
                "audio",
                "raw_results",
                "No registered agent serves raw_results for audio: none declares "
                "the modality 'audio' with the capability 'retrieval'",
            ),
            (
                "document",
                "summary",
                "No registered agent serves summary for document: none declares "
                "the modality 'document' with the capability 'summarization'",
            ),
            (
                "document",
                "detailed_report",
                "No registered agent serves detailed_report for document: none "
                "declares the modality 'document' with the capability "
                "'detailed_report'",
            ),
        ],
    )
    def test_a_route_no_agent_serves_raises_naming_it(self, source, form, message):
        registry = _registry(_agent("document_agent"))

        with pytest.raises(NoAgentServesRouteError) as raised:
            registry.agent_serving(source, form, preferred="document_agent")

        assert (str(raised.value), raised.value.source, raised.value.form) == (
            message,
            source,
            form,
        )

    def test_the_only_agent_left_enabled_raises_once_it_is_disabled_too(self):
        registry = _registry(_agent("document_agent"))

        with pytest.raises(NoAgentServesRouteError) as raised:
            registry.agent_serving(
                "document", "raw_results", disabled={"document_agent"}
            )

        assert str(raised.value) == (
            "No registered agent serves raw_results for document: none declares "
            "the modality 'document' with the capability 'retrieval'"
        )


class TestRoutesOfAProcessWithoutARegistry:
    async def test_it_names_the_enabled_declared_agent_or_the_preferred_one(self):
        declared = {
            **SHIPPED_AGENTS,
            "notes_agent": {
                "url": "http://agents.example:9000",
                "capabilities": ["retrieval"],
                "modalities": ["document"],
            },
            "paused_agent": {
                "enabled": False,
                "url": "http://agents.example:9000",
                "capabilities": ["retrieval"],
                "modalities": ["code"],
            },
        }
        route_agent, planner = configured_routes(
            TENANT,
            _config_manager(),
            declared,
            {"document:raw_results": "notes_agent", "code:raw_results": "paused_agent"},
            {},
        )

        assert [
            await route_agent(source, form)
            for source, form in (
                ("document", "raw_results"),
                ("code", "raw_results"),
                ("video", "raw_results"),
                ("document", "summary"),
            )
        ] == ["notes_agent", "code_search_agent", "search_agent", "summarizer_agent"]
        assert await planner() == "search_plan_agent"

    @pytest.mark.parametrize(
        "named, disabled, planned_by",
        [
            ("search_plan_agent", (), "search_plan_agent"),
            ("ghost_planner", (), "notes_planner"),
            (None, ("notes_planner",), "search_plan_agent"),
            (None, ("search_plan_agent", "notes_planner"), None),
        ],
        ids=["the one named", "a name nobody carries", "the one enabled", "none"],
    )
    async def test_it_names_the_planner_among_the_enabled_declared_agents(
        self, named, disabled, planned_by
    ):
        declared = {
            **SHIPPED_AGENTS,
            "notes_planner": {
                "url": "http://agents.example:9000",
                "capabilities": ["search_planning"],
            },
        }
        declared = {
            name: {**entry, "enabled": name not in disabled}
            for name, entry in declared.items()
        }
        _, planner = configured_routes(
            TENANT,
            _config_manager(),
            declared,
            {},
            {"search_planning": named} if named else {},
        )

        assert await planner() == planned_by

    def test_the_agents_that_plan_are_the_declared_ones_and_the_one_named(self):
        declared = {
            **SHIPPED_AGENTS,
            "house_planner": {"capabilities": ["search_planning", "ledger"]},
        }

        assert planning_agents(SHIPPED_AGENTS, {}) == {"search_plan_agent"}
        assert planning_agents(declared, {"cited_answer": "notes_writer"}) == {
            "search_plan_agent",
            "house_planner",
        }
        assert planning_agents(declared, {"search_planning": "notes_planner"}) == {
            "search_plan_agent",
            "house_planner",
            "notes_planner",
        }
        assert planning_agents({}, {}) == frozenset()


class TestTheTenantsRouteAgents:
    def test_a_tenants_route_agents_come_back_as_they_were_saved(self):
        config_manager = _config_manager()
        config_manager.set_routing_config(
            RoutingConfigUnified(
                tenant_id=TENANT,
                route_agents={
                    "document:raw_results": "notes_agent",
                    "video:summary": "brief_agent",
                },
            )
        )

        assert ConfigManager(store=config_manager.store).get_routing_config(
            TENANT
        ).route_agents == {
            "document:raw_results": "notes_agent",
            "video:summary": "brief_agent",
        }
        assert config_manager.get_routing_config("other:tenant").route_agents == {}
        assert RoutingConfigUnified(tenant_id=TENANT).to_dict()["route_agents"] == {}

    def test_a_tenants_capability_agents_come_back_as_they_were_saved(self):
        named = {"search_planning": "notes_planner", "cited_answer": "notes_writer"}
        config_manager = _config_manager()
        config_manager.set_routing_config(
            RoutingConfigUnified(tenant_id=TENANT, capability_agents=named)
        )

        read = ConfigManager(store=config_manager.store).get_routing_config(TENANT)
        assert (read.capability_agents, read.route_agents) == (named, {})
        assert config_manager.get_routing_config("other:tenant").capability_agents == {}
        assert (
            RoutingConfigUnified(tenant_id=TENANT).to_dict()["capability_agents"] == {}
        )

    def test_a_capability_agent_is_named_for_planning_or_writing_alone(self):
        assert PLANNED_SEARCH_CAPABILITIES == ("search_planning", "cited_answer")
        assert (
            capability_agents_problems(
                {"search_planning": "notes_planner", "cited_answer": "notes_writer"}
            )
            == []
        )
        assert capability_agents_problems(
            {"retrieval": "notes_agent", "cited_answer": "  ", "": "x"}
        ) == [
            "capability_agents.: not a capability an agent is named for; those "
            "are search_planning, cited_answer",
            "capability_agents.cited_answer: names no agent",
            "capability_agents.retrieval: not a capability an agent is named "
            "for; those are search_planning, cited_answer",
        ]


class TestWhichAgentDoesWhatACapabilityNames:
    """``agent_declaring``: the planner and the answer writer of a planned
    request are found by the capability each declares."""

    def _planners(self) -> AgentRegistry:
        registry = _registry(
            _agent("search_plan_agent", ("search_planning",), ()),
            _agent("house_planner", ("search_planning", "ledger"), ()),
            _agent("document_agent"),
        )
        registry._apply(
            RegistrySnapshot(
                RegistryVersion("one", 1),
                registered={
                    "a_planner": endpoint_data(
                        _agent("a_planner", ("search_planning",), ())
                    )
                },
            )
        )
        return registry

    def test_several_are_served_and_configured_ones_go_first_by_name(self):
        registry = self._planners()

        assert sorted(
            agent.name
            for agent in registry.find_agents_by_capability("search_planning")
        ) == ["a_planner", "house_planner", "search_plan_agent"]
        assert registry.agent_declaring("search_planning").name == "house_planner"

    def test_a_disabled_one_is_passed_over(self):
        registry = self._planners()

        chosen = registry.agent_declaring("search_planning", disabled={"house_planner"})

        assert chosen.name == "search_plan_agent"

    def test_one_from_another_process_is_it_when_no_configured_one_is(self):
        registry = self._planners()

        chosen = registry.agent_declaring(
            "search_planning", disabled={"house_planner", "search_plan_agent"}
        )

        assert chosen.name == "a_planner"

    def test_only_an_eligible_one_is_it(self):
        registry = self._planners()

        chosen = registry.agent_declaring(
            "search_planning", eligible=lambda agent: "ledger" not in agent.capabilities
        )

        assert chosen.name == "search_plan_agent"

    def test_a_preferred_one_is_it_over_the_configured_ones(self):
        registry = self._planners()

        assert [
            registry.agent_declaring("search_planning", preferred=name).name
            for name in ("a_planner", "search_plan_agent", "house_planner")
        ] == ["a_planner", "search_plan_agent", "house_planner"]

    @pytest.mark.parametrize(
        "preferred, why",
        [
            ("ghost_planner", {}),
            ("document_agent", {}),
            ("a_planner", {"disabled": {"a_planner"}}),
            ("a_planner", {"eligible": lambda agent: agent.name != "a_planner"}),
        ],
        ids=["not registered", "declares another capability", "disabled", "ineligible"],
    )
    def test_a_preferred_one_that_cannot_leaves_it_to_the_registrys_choice(
        self, preferred, why
    ):
        registry = self._planners()

        chosen = registry.agent_declaring("search_planning", preferred=preferred, **why)

        assert chosen.name == "house_planner"

    def test_none_is_none(self):
        registry = self._planners()

        assert registry.agent_declaring("cited_answer") is None
        assert (
            registry.agent_declaring("search_planning", eligible=lambda agent: False)
            is None
        )

    def test_the_shipped_planner_and_writer_serve_no_route(self):
        registry = shipped_registry()

        assert registry.agent_declaring("search_planning").name == "search_plan_agent"
        assert registry.agent_declaring("cited_answer").name == "cited_answer_agent"
        assert [
            (name, serves_a_route(registry.get_agent(name)))
            for name in ("search_plan_agent", "cited_answer_agent")
        ] == [("search_plan_agent", False), ("cited_answer_agent", False)]


class TestWhatATenantsRouteAgentsMayHold:
    def test_the_routes_are_every_source_in_every_form(self):
        assert sorted(ROUTE_KEYS) == sorted(
            f"{source}:{form}"
            for source in ("video", "image", "audio", "document", "code", "wiki")
            for form in ("raw_results", "summary", "detailed_report")
        )

    def test_routes_naming_agents_registered_or_not_have_no_problem(self):
        assert (
            route_agents_problems(
                {
                    "document:raw_results": "notes_agent",
                    "wiki:detailed_report": "an_agent_nobody_registered",
                }
            )
            == []
        )
        assert route_agents_problems({}) == []

    def test_each_key_that_is_no_route_and_each_unnamed_agent_is_named(self):
        not_a_route = (
            "not a route; a route is <source>:<form> with a source of video, "
            "image, audio, document, code, wiki and a form of raw_results, "
            "summary, detailed_report"
        )

        assert route_agents_problems(
            {
                "video:summary": "  ",
                "documents:raw_results": "notes_agent",
                "document": "notes_agent",
                "document:answer": "notes_agent",
                "audio:raw_results": "",
                "image:raw_results": "photo_agent",
            }
        ) == [
            "route_agents.audio:raw_results: names no agent",
            f"route_agents.document: {not_a_route}",
            f"route_agents.document:answer: {not_a_route}",
            f"route_agents.documents:raw_results: {not_a_route}",
            "route_agents.video:summary: names no agent",
        ]


class TestWhatARequestFixesOfItsRoute:
    @pytest.mark.parametrize(
        "context, fixed",
        [
            ({}, (None, None)),
            ({"route": None}, (None, None)),
            ({"route": {}}, (None, None)),
            ({"route": {"form": "summary"}}, (None, "summary")),
            ({"route": {"source": "image"}}, ("image", None)),
            (
                {"route": {"source": "video", "form": "raw_results"}},
                ("video", "raw_results"),
            ),
            (
                {"route": {"source": None, "form": "detailed_report"}},
                (None, "detailed_report"),
            ),
        ],
        ids=["absent", "none", "empty", "form", "source", "both", "source-none"],
    )
    def test_each_given_value_is_fixed_and_the_rest_left_to_the_router(
        self, context, fixed
    ):
        assert fixed_route(context) == fixed

    def test_every_source_and_form_of_the_vocabulary_may_be_fixed(self):
        assert [
            fixed_route({"route": {"source": source, "form": form}})
            for source in ROUTER_SOURCES
            for form in REPLY_FORMS
        ] == [(source, form) for source in ROUTER_SOURCES for form in REPLY_FORMS]

    @pytest.mark.parametrize(
        "route, refusal",
        [
            (
                {"source": "photos"},
                "context['route']['source'] must be one of video, image, audio, "
                "document, code, wiki, got 'photos'",
            ),
            (
                {"source": "Video"},
                "context['route']['source'] must be one of video, image, audio, "
                "document, code, wiki, got 'Video'",
            ),
            (
                {"source": "both", "form": "summary"},
                "context['route']['source'] must be one of video, image, audio, "
                "document, code, wiki, got 'both'",
            ),
            (
                {"form": "answer"},
                "context['route']['form'] must be one of raw_results, summary, "
                "detailed_report, got 'answer'",
            ),
            (
                {"source": "video", "form": ["summary"]},
                "context['route']['form'] must be one of raw_results, summary, "
                "detailed_report, got ['summary']",
            ),
            (
                {"source": "video", "agent": "search_agent"},
                "context['route'] must be a mapping of 'source' and 'form', got "
                "{'source': 'video', 'agent': 'search_agent'}",
            ),
            (
                "video:summary",
                "context['route'] must be a mapping of 'source' and 'form', got "
                "'video:summary'",
            ),
        ],
        ids=[
            "unknown-source",
            "source-case",
            "several-media",
            "unknown-form",
            "form-list",
            "names-an-agent",
            "route-key",
        ],
    )
    def test_a_value_outside_the_vocabulary_is_refused_naming_it(self, route, refusal):
        with pytest.raises(ValueError) as refused:
            fixed_route({"route": route})

        assert str(refused.value) == refusal
