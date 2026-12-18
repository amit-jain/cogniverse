"""The orchestrator plans only with agents that can serve the tenant.

A video-only tenant's orchestration planned image search and audio analysis
steps, which could only answer that the tenant has no such content. The real
OrchestratorAgent and AgentRegistry run here over a ConfigManager on the test
Vespa config store; tenants are seeded the way registration and profile
creation leave them.
"""

from __future__ import annotations

import asyncio
import json
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import Mock

import dspy
import pytest
import requests
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
    InMemorySpanExporter,
)

from cogniverse_agents.orchestrator_agent import (
    INVENTORY_TTL_S,
    OrchestratorAgent,
    OrchestratorDeps,
)
from cogniverse_core.registries.agent_registry import AgentRegistry
from cogniverse_core.schemas.filesystem_loader import FilesystemSchemaLoader
from cogniverse_foundation.config.manager import ConfigManager
from cogniverse_foundation.config.unified_config import (
    BackendProfileConfig,
    SystemConfig,
)
from cogniverse_runtime.agent_dispatcher import AgentDispatcher
from cogniverse_sdk.interfaces.config_store import ConfigStoreUnavailableError
from cogniverse_vespa.config.config_store import VespaConfigStore
from tests.utils.memory_store import (
    register_deployed_schema,
    unregister_deployed_schema,
)
from tests.utils.vespa_test_helpers import deploy_tenant_schema, schema_tensor_dim

pytestmark = pytest.mark.integration

_SHIPPED = json.loads(
    (Path(__file__).resolve().parents[3] / "configs" / "config.json").read_text()
)
_SERVICE_URLS = {
    service: "http://inference.invalid"
    for data in _SHIPPED["backend"]["profiles"].values()
    for service in [(data.get("inference_services") or {}).get("embedding")]
    if service
}
# Each of these tenants serves one profile, so profile selection has no
# choice to make and is withheld with the retrieval agents.
VIDEO_ONLY_DROPPED = {
    "image_search_agent",
    "audio_analysis_agent",
    "document_agent",
    "profile_selection_agent",
    "code_search_agent",
    "wiki_search_agent",
}
DOCUMENT_ONLY_DROPPED = {
    "search_agent",
    "image_search_agent",
    "audio_analysis_agent",
    "profile_selection_agent",
    "code_search_agent",
    "wiki_search_agent",
}


def _tenant(label: str) -> str:
    return f"planning_{label}_{uuid.uuid4().hex[:8]}"


def _config_manager(http_port: int) -> ConfigManager:
    config_manager = ConfigManager(
        store=VespaConfigStore(backend_url="http://localhost", backend_port=http_port)
    )
    config_manager.set_system_config(
        SystemConfig(
            backend_url="http://localhost",
            backend_port=http_port,
            inference_service_urls=dict(_SERVICE_URLS),
        )
    )
    return config_manager


# The placeholder registry rows this module wrote to the shared Vespa's config
# store; each is removed when its test ends, so no deploy reconstructs one.
_REGISTERED: list[tuple[str, str]] = []


def _register(config_manager, tenant_id: str, base_schema_name: str) -> None:
    register_deployed_schema(config_manager, tenant_id, base_schema_name)
    _REGISTERED.append((tenant_id, base_schema_name))


@pytest.fixture(scope="module")
def config_manager(shared_vespa):
    return _config_manager(shared_vespa["http_port"])


@pytest.fixture(autouse=True)
def _placeholder_rows_last_one_test(config_manager):
    """A placeholder row lives only for the test that wrote it: a real deploy
    on the same Vespa cannot rebuild one and refuses to deploy around it."""
    yield
    while _REGISTERED:
        unregister_deployed_schema(config_manager, *_REGISTERED.pop())


def _video_tenant(config_manager) -> str:
    """Registered: the built-in video schema deployed, no stored profile."""
    tenant_id = _tenant("video")
    _register(config_manager, tenant_id, "video_colpali_smol500_mv_frame")
    return tenant_id


def _two_video_profile_tenant(config_manager) -> str:
    """Registered with two built-in video schemas deployed."""
    tenant_id = _tenant("two_video")
    _register(config_manager, tenant_id, "video_colpali_smol500_mv_frame")
    _register(config_manager, tenant_id, "video_colqwen_omni_mv_chunk_30s")
    return tenant_id


def _document_tenant(config_manager) -> str:
    """Stores a document profile and deployed only its schema."""
    tenant_id = _tenant("document")
    data = _SHIPPED["backend"]["profiles"]["document_text_semantic"]
    config_manager.add_backend_profile(
        BackendProfileConfig.from_dict("document_text_semantic", data),
        tenant_id=tenant_id,
    )
    _register(config_manager, tenant_id, data["schema_name"])
    return tenant_id


def _orchestrator(
    config_manager, tenant_id: str, source_counter=None
) -> OrchestratorAgent:
    """The orchestrator over a registry holding every enabled shipped agent,
    registered as the runtime's config loader registers them."""
    registry = AgentRegistry(tenant_id=tenant_id, config_manager=config_manager)
    for name, agent in _SHIPPED["agents"].items():
        if agent.get("enabled", True):
            assert registry.register_agent_from_data(
                {
                    "name": name,
                    "url": agent["url"],
                    "capabilities": agent.get("capabilities", []),
                    "process_endpoint": f"/agents/{name}/process",
                }
            )
    return OrchestratorAgent(
        deps=OrchestratorDeps(),
        registry=registry,
        config_manager=config_manager,
        source_counter=source_counter,
    )


@pytest.mark.asyncio
class TestPlanningFollowsTheTenantsModalities:
    async def test_a_video_tenant_is_planned_without_other_retrieval_agents(
        self, config_manager
    ):
        tenant_id = _video_tenant(config_manager)
        orchestrator = _orchestrator(config_manager, tenant_id)
        registered = orchestrator.registry.list_agents()

        planning = await orchestrator._planning_agents(tenant_id)

        assert VIDEO_ONLY_DROPPED <= set(registered)
        assert planning == [a for a in registered if a not in VIDEO_ONLY_DROPPED]

    async def test_a_document_tenant_is_planned_without_video_retrieval(
        self, config_manager
    ):
        tenant_id = _document_tenant(config_manager)
        orchestrator = _orchestrator(config_manager, tenant_id)
        registered = orchestrator.registry.list_agents()

        planning = await orchestrator._planning_agents(tenant_id)

        assert DOCUMENT_ONLY_DROPPED <= set(registered)
        assert planning == [a for a in registered if a not in DOCUMENT_ONLY_DROPPED]

    async def test_the_planner_is_offered_and_held_to_the_tenants_agents(
        self, config_manager
    ):
        """The LM sees only the agents the tenant can use, and an image step
        it names anyway is reported unavailable instead of run."""
        tenant_id = _video_tenant(config_manager)
        orchestrator = _orchestrator(config_manager, tenant_id)
        planning = await orchestrator._planning_agents(tenant_id)
        orchestrator.dspy_module.forward = Mock(
            return_value=dspy.Prediction(
                agent_sequence="image_search_agent,search_agent,summarizer_agent",
                parallel_steps="",
                reasoning="find the clips, then summarize",
            )
        )

        plan = await orchestrator._create_plan(
            "Videos of people on a grassy field and what they do",
            available_agents=planning,
        )

        assert orchestrator.dspy_module.forward.call_args.kwargs[
            "available_agents"
        ] == "\n".join(planning)
        assert [step.agent_name for step in plan.steps] == [
            "search_agent",
            "summarizer_agent",
        ]
        assert plan.unavailable_agents == ["image_search_agent"]

    async def test_the_withheld_agents_are_named_with_what_they_retrieve(
        self, config_manager
    ):
        tenant_id = _video_tenant(config_manager)
        orchestrator = _orchestrator(config_manager, tenant_id)

        planning, withheld = await orchestrator._tenant_planning(tenant_id)

        assert planning == await orchestrator._planning_agents(tenant_id)
        assert withheld == {
            "image_search_agent": frozenset({"image"}),
            "audio_analysis_agent": frozenset({"audio"}),
            "document_agent": frozenset({"document"}),
            "profile_selection_agent": frozenset(),
            "code_search_agent": frozenset({"code"}),
            "wiki_search_agent": frozenset({"wiki"}),
        }

    async def test_a_tenant_with_two_profiles_keeps_profile_selection(
        self, config_manager
    ):
        tenant_id = _two_video_profile_tenant(config_manager)
        orchestrator = _orchestrator(config_manager, tenant_id)
        registered = orchestrator.registry.list_agents()

        planning, withheld = await orchestrator._tenant_planning(tenant_id)

        assert planning == [
            a
            for a in registered
            if a not in VIDEO_ONLY_DROPPED - {"profile_selection_agent"}
        ]
        assert "profile_selection_agent" in planning
        assert withheld == {
            "image_search_agent": frozenset({"image"}),
            "audio_analysis_agent": frozenset({"audio"}),
            "document_agent": frozenset({"document"}),
            "code_search_agent": frozenset({"code"}),
            "wiki_search_agent": frozenset({"wiki"}),
        }

    @pytest.mark.parametrize("named", ["profile_selection_agent", "profile_selection"])
    async def test_profile_selection_named_for_a_one_profile_tenant_is_dropped(
        self, config_manager, named
    ):
        """The planner names profile selection anyway: the step is dropped,
        not run and not reported, since there is no profile to choose."""
        tenant_id = _video_tenant(config_manager)
        orchestrator = _orchestrator(config_manager, tenant_id)
        planning, withheld = await orchestrator._tenant_planning(tenant_id)
        orchestrator.dspy_module.forward = Mock(
            return_value=dspy.Prediction(
                agent_sequence=f"{named},query_enhancement_agent,search_agent",
                parallel_steps="0,1",
                reasoning="pick the profile, sharpen the query, then search",
            )
        )

        plan = await orchestrator._create_plan(
            "find videos of a man washing dishes in a kitchen sink",
            available_agents=planning,
            withheld_agents=withheld,
            requested_modalities=["video"],
        )

        assert [step.agent_name for step in plan.steps] == [
            "query_enhancement_agent",
            "search_agent",
        ]
        assert plan.unavailable_agents == []

    async def test_a_withheld_agent_the_request_did_not_ask_for_is_dropped(
        self, config_manager
    ):
        """A video request on a video tenant, planned as query enhancement
        then image search: the image step is dropped, not reported, and the
        plan ends with the search agent instead of with no execution step."""
        tenant_id = _video_tenant(config_manager)
        orchestrator = _orchestrator(config_manager, tenant_id)
        planning, withheld = await orchestrator._tenant_planning(tenant_id)
        orchestrator.dspy_module.forward = Mock(
            return_value=dspy.Prediction(
                agent_sequence="query_enhancement_agent,image_search_agent",
                parallel_steps="",
                reasoning="sharpen the query, then find the clips",
            )
        )

        plan = await orchestrator._create_plan(
            "find videos of a man washing dishes in a kitchen sink",
            available_agents=planning,
            withheld_agents=withheld,
            requested_modalities=["video"],
        )

        assert [(step.agent_name, step.depends_on) for step in plan.steps] == [
            ("query_enhancement_agent", []),
            ("search_agent", [0]),
        ]
        assert plan.unavailable_agents == []

    async def test_a_withheld_agent_the_request_asked_for_is_reported(
        self, config_manager
    ):
        """The same plan for a request detected to ask for images: the tenant
        cannot serve them, and the plan says so."""
        tenant_id = _video_tenant(config_manager)
        orchestrator = _orchestrator(config_manager, tenant_id)
        planning, withheld = await orchestrator._tenant_planning(tenant_id)
        orchestrator.dspy_module.forward = Mock(
            return_value=dspy.Prediction(
                agent_sequence="image_search_agent,search_agent",
                parallel_steps="",
                reasoning="find the photos and the clips",
            )
        )

        plan = await orchestrator._create_plan(
            "photos and videos of a man washing dishes",
            available_agents=planning,
            withheld_agents=withheld,
            requested_modalities=["Image", "video"],
        )

        assert [step.agent_name for step in plan.steps] == ["search_agent"]
        assert plan.unavailable_agents == ["image_search_agent"]

    async def test_an_agent_no_tenant_has_is_reported_whatever_was_asked(
        self, config_manager
    ):
        tenant_id = _video_tenant(config_manager)
        orchestrator = _orchestrator(config_manager, tenant_id)
        planning, withheld = await orchestrator._tenant_planning(tenant_id)
        orchestrator.dspy_module.forward = Mock(
            return_value=dspy.Prediction(
                agent_sequence="hologram_agent,search_agent",
                parallel_steps="",
                reasoning="find the clips",
            )
        )

        plan = await orchestrator._create_plan(
            "videos of a man washing dishes",
            available_agents=planning,
            withheld_agents=withheld,
            requested_modalities=["video"],
        )

        assert [step.agent_name for step in plan.steps] == ["search_agent"]
        assert plan.unavailable_agents == ["hologram_agent"]

    async def test_the_planner_instructions_name_no_agent_a_tenant_may_lack(self):
        """The planner is told which agents exist through ``available_agents``
        alone; its instructions name only the preprocessing agents."""
        import re

        from cogniverse_agents.orchestrator_agent import OrchestrationSignature

        named = set(re.findall(r"`(\w+_agent)`", OrchestrationSignature.instructions))

        assert named <= set(_SHIPPED["agents"])
        assert named == {
            "entity_extraction_agent",
            "query_enhancement_agent",
            "profile_selection_agent",
        }

    async def test_concurrent_plans_for_two_tenants_never_bleed(self, config_manager):
        video = _video_tenant(config_manager)
        document = _document_tenant(config_manager)
        orchestrator = _orchestrator(config_manager, video)
        registered = orchestrator.registry.list_agents()
        tenants = [video, document] * 5
        barrier = threading.Barrier(len(tenants))

        def plan_for(tenant_id: str) -> list[str]:
            barrier.wait()
            return asyncio.run(orchestrator._planning_agents(tenant_id))

        loop = asyncio.get_running_loop()
        with ThreadPoolExecutor(max_workers=len(tenants)) as pool:
            planned = await asyncio.gather(
                *(
                    loop.run_in_executor(pool, plan_for, tenant_id)
                    for tenant_id in tenants
                )
            )

        assert (VIDEO_ONLY_DROPPED | DOCUMENT_ONLY_DROPPED) <= set(registered)
        assert (
            planned
            == [
                [a for a in registered if a not in VIDEO_ONLY_DROPPED],
                [a for a in registered if a not in DOCUMENT_ONLY_DROPPED],
            ]
            * 5
        )

    async def test_an_unreachable_config_store_fails_planning_naming_the_tenant(
        self, config_manager
    ):
        tenant_id = _video_tenant(config_manager)
        orchestrator = _orchestrator(config_manager, tenant_id)
        orchestrator._config_manager = _config_manager_on_dead_port()

        with pytest.raises(RuntimeError) as failure:
            await orchestrator._planning_agents(tenant_id)

        assert str(failure.value).startswith(
            f"Cannot plan for tenant {tenant_id!r}: its servable profiles could "
            "not be read (ConfigStoreUnavailableError: "
        )
        assert isinstance(failure.value.__cause__, ConfigStoreUnavailableError)


def _config_manager_on_dead_port() -> ConfigManager:
    import socket

    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    return ConfigManager(
        store=VespaConfigStore(backend_url="http://127.0.0.1", backend_port=port)
    )


VIDEO_PROFILE = "video_colpali_smol500_mv_frame"
# Three frames of two videos.
FED_FRAMES = [("clip_a", 0), ("clip_a", 1), ("clip_b", 0)]


@pytest.fixture(scope="module")
def inventory_config_manager(shared_memory_vespa):
    """The config store of the Vespa the fed tenant is really deployed in;
    ``shared_vespa`` holds this module's placeholder schema rows, which a
    real deploy cannot rebuild."""
    return _config_manager(shared_memory_vespa["http_port"])


@pytest.fixture(scope="module")
def fed_video_tenant(shared_memory_vespa, inventory_config_manager):
    """A tenant with the built-in video schema deployed and three frames of
    two videos fed into it."""
    tenant_id = _tenant("fed")
    schema = deploy_tenant_schema(
        shared_memory_vespa,
        tenant_id=tenant_id,
        base_schema_name=VIDEO_PROFILE,
        config_manager=inventory_config_manager,
    )
    dim = schema_tensor_dim(VIDEO_PROFILE, "embedding")
    port = shared_memory_vespa["http_port"]
    for video_id, segment in FED_FRAMES:
        response = requests.post(
            f"http://localhost:{port}/document/v1/video/{schema}/docid/"
            f"{video_id}_{segment}",
            json={
                "fields": {
                    "video_id": video_id,
                    "video_title": video_id,
                    "segment_id": segment,
                    "start_time": float(segment),
                    "end_time": float(segment + 1),
                    "embedding": {"blocks": {"0": [0.5] * dim}},
                    "embedding_binary": {"blocks": {"0": [1] * (dim // 8)}},
                }
            },
            timeout=10,
        )
        assert response.status_code == 200, response.text
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline:
        found = requests.post(
            f"http://localhost:{port}/search/",
            json={"yql": f"select * from {schema} where true", "hits": 0},
            timeout=10,
        ).json()["root"]["fields"]["totalCount"]
        if found == len(FED_FRAMES):
            break
        time.sleep(0.5)
    assert found == len(FED_FRAMES)
    return tenant_id


class _Counted:
    """The dispatcher's source counter, recording each count it makes."""

    def __init__(self, counter):
        self._counter = counter
        self.calls: list[tuple[str, str]] = []
        self._lock = threading.Lock()

    def __call__(self, profile: str, tenant_id: str) -> int:
        with self._lock:
            self.calls.append((profile, tenant_id))
        return self._counter(profile, tenant_id)


def _dispatcher_counter(config_manager) -> _Counted:
    dispatcher = AgentDispatcher(
        agent_registry=AgentRegistry(
            tenant_id="planning_counter", config_manager=config_manager
        ),
        config_manager=config_manager,
        schema_loader=FilesystemSchemaLoader(Path("configs/schemas")),
    )
    return _Counted(dispatcher._count_sources)


def _planner_lines(planning, *, holds: dict[str, str]) -> str:
    return "\n".join(
        f"{name}: {_SHIPPED['agents'][name]['description']}"
        + (f" {holds[name]}" if name in holds else "")
        for name in planning
    )


class _Spans:
    def __init__(self):
        self.exporter = InMemorySpanExporter()
        provider = TracerProvider()
        provider.add_span_processor(SimpleSpanProcessor(self.exporter))
        self._tracer = provider.get_tracer("planning")

    def span(self, name, tenant_id, project_name=None, attributes=None):
        from contextlib import contextmanager

        @contextmanager
        def _ctx():
            with self._tracer.start_as_current_span(name) as span:
                span.set_attribute("tenant.id", tenant_id)
                for key, value in (attributes or {}).items():
                    span.set_attribute(key, value)
                yield span

        return _ctx()

    def inventory(self) -> list[dict]:
        return [
            dict(span.attributes)
            for span in self.exporter.get_finished_spans()
            if span.name == "cogniverse.orchestration.inventory"
        ]


async def _planned_agents_string(orchestrator, tenant_id: str, planning) -> str:
    orchestrator.dspy_module.forward = Mock(
        return_value=dspy.Prediction(
            agent_sequence="search_agent", parallel_steps="", reasoning="find it"
        )
    )
    await orchestrator._create_plan(
        "a man lifting weights",
        available_agents=planning,
        agent_notes=await orchestrator._agent_notes(tenant_id, planning),
    )
    return orchestrator.dspy_module.forward.call_args.kwargs["available_agents"]


@pytest.mark.asyncio
class TestThePlannerSeesWhatTheTenantHolds:
    async def test_the_planner_is_offered_descriptions_and_the_tenant_inventory(
        self, inventory_config_manager, fed_video_tenant
    ):
        counter = _dispatcher_counter(inventory_config_manager)
        orchestrator = _orchestrator(
            inventory_config_manager, fed_video_tenant, counter
        )
        orchestrator.telemetry_manager = spans = _Spans()
        planning = await orchestrator._planning_agents(fed_video_tenant)

        offered = await _planned_agents_string(orchestrator, fed_video_tenant, planning)

        assert offered == _planner_lines(
            planning, holds={"search_agent": "Holds 2 videos."}
        )
        assert VIDEO_ONLY_DROPPED.isdisjoint(planning)
        assert counter.calls == [(VIDEO_PROFILE, fed_video_tenant)]
        assert spans.inventory() == [
            {"tenant.id": fed_video_tenant, "inventory": '{"video": 2}'}
        ]

    async def test_concurrent_plans_read_the_inventory_once(
        self, inventory_config_manager, fed_video_tenant
    ):
        counter = _dispatcher_counter(inventory_config_manager)
        orchestrator = _orchestrator(
            inventory_config_manager, fed_video_tenant, counter
        )
        planning = await orchestrator._planning_agents(fed_video_tenant)
        barrier = asyncio.Barrier(8)

        async def notes():
            await barrier.wait()
            return await orchestrator._agent_notes(fed_video_tenant, planning)

        answers = await asyncio.gather(*(notes() for _ in range(8)))

        assert [a["search_agent"].endswith(" Holds 2 videos.") for a in answers] == [
            True
        ] * 8
        assert counter.calls == [(VIDEO_PROFILE, fed_video_tenant)]

    async def test_the_inventory_is_read_again_once_it_is_stale(
        self, inventory_config_manager, fed_video_tenant
    ):
        counter = _dispatcher_counter(inventory_config_manager)
        orchestrator = _orchestrator(
            inventory_config_manager, fed_video_tenant, counter
        )
        planning = await orchestrator._planning_agents(fed_video_tenant)

        await orchestrator._agent_notes(fed_video_tenant, planning)
        await orchestrator._agent_notes(fed_video_tenant, planning)
        read_at, counts = orchestrator._inventory[fed_video_tenant]
        orchestrator._inventory[fed_video_tenant] = (read_at - INVENTORY_TTL_S, counts)
        await orchestrator._agent_notes(fed_video_tenant, planning)

        assert (INVENTORY_TTL_S, counter.calls) == (
            300.0,
            [(VIDEO_PROFILE, fed_video_tenant)] * 2,
        )

    async def test_an_unreadable_inventory_plans_with_descriptions_alone(
        self, inventory_config_manager, fed_video_tenant
    ):
        from cogniverse_core.common.utils.retry import RetryConfig
        from cogniverse_core.registries.schema_registry import DeployedSchemaNames
        from cogniverse_vespa.search_backend import VespaSearchBackend

        backend = VespaSearchBackend(
            config={"url": "http://127.0.0.1", "port": 29071, "profiles": {}},
            config_manager=inventory_config_manager,
            schema_loader=FilesystemSchemaLoader(Path("configs/schemas")),
            is_schema_deployed=DeployedSchemaNames(inventory_config_manager),
            retry_config=RetryConfig(max_attempts=2, initial_delay=0.01),
        )
        down = _Counted(backend.count_sources)
        orchestrator = _orchestrator(inventory_config_manager, fed_video_tenant, down)
        orchestrator.telemetry_manager = spans = _Spans()
        planning = await orchestrator._planning_agents(fed_video_tenant)
        try:
            first = await _planned_agents_string(
                orchestrator, fed_video_tenant, planning
            )
            second = await _planned_agents_string(
                orchestrator, fed_video_tenant, planning
            )
        finally:
            backend.close()

        assert first == second == _planner_lines(planning, holds={})
        assert down.calls == [(VIDEO_PROFILE, fed_video_tenant)] * 2
        recorded = spans.inventory()
        assert [sorted(span) for span in recorded] == [
            ["inventory_unavailable", "tenant.id"]
        ] * 2
        assert recorded[0]["inventory_unavailable"].startswith(
            f"counting {VIDEO_PROFILE} for tenant {fed_video_tenant!r} failed: "
        )
