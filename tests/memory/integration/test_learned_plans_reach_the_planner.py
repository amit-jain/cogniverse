"""What the workflow optimizer learns from planned searches reaches the search
planner through the planner's own memory.

Real Phoenix holds the workflow records, real Mem0 over real Vespa +
EmbeddingGemma 2 holds the planner's memory. The optimizer's ``workflow`` mode
reads the records of planned requests, stores the template they share and
writes it to that memory; a planner built afterwards recalls it for a similar
request and its prompt carries it.
"""

from __future__ import annotations

import asyncio
import json
import os
import socket
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path

import dspy
import httpr
import pytest

import tests.runtime.unit.test_reply_while_it_is_made as planned_search
from cogniverse_agents.background_memory_writes import drain_background_memory_writes
from cogniverse_agents.search_plan_agent import (
    LEARNED_PLANS_MEMORY,
    SEARCH_PLAN_AGENT,
    SearchPlanAgent,
    SearchPlanDeps,
    SearchPlanInput,
    learned_plan_statement,
    remember_learned_plans,
)
from cogniverse_core.memory.manager import (
    Mem0MemoryManager,
    MemoryManagerDroppedError,
)
from cogniverse_core.registries import WorkflowStoreRegistry
from cogniverse_core.schemas.filesystem_loader import FilesystemSchemaLoader
from cogniverse_foundation.config.manager import ConfigManager
from cogniverse_foundation.config.unified_config import SystemConfig
from cogniverse_foundation.telemetry.config import (
    SPAN_NAME_MISSING_SEARCH,
    SPAN_NAME_ORCHESTRATION,
)
from cogniverse_foundation.telemetry.span_contract import (
    OP_MISSING_SEARCH,
    PLANNED_SEARCH_PATTERN,
    TYPED_SEARCH_PATTERN,
)
from cogniverse_sdk.interfaces.workflow_store import WorkflowTemplate
from cogniverse_vespa.config.config_store import VespaConfigStore
from tests.utils.recorded_endpoints import recorded_completion_lm
from tests.utils.shipped_agents import SHIPPED_PLANNERS, SHIPPED_SOURCE_OF_AGENT
from tests.utils.tenant_helpers import MEM0_ROUNDTRIP_TENANT_ID, MEMORY_TENANT_ID

pytestmark = [pytest.mark.integration]

TENANT = MEM0_ROUNDTRIP_TENANT_ID
OTHER_TENANT = MEMORY_TENANT_ID
SCHEMAS = Path("configs/schemas")


def _dead_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _config_manager(shared_memory_vespa, text_embedder_url, backend_port=None):
    port = backend_port or shared_memory_vespa["http_port"]
    config_manager = ConfigManager(
        store=VespaConfigStore(
            backend_url="http://localhost",
            backend_port=shared_memory_vespa["http_port"],
        )
    )
    config_manager.set_system_config(
        SystemConfig(
            backend_url="http://localhost",
            backend_port=port,
            inference_service_urls={"vllm_omni_embed": text_embedder_url},
        )
    )
    return config_manager


def _memory_settings(shared_memory_vespa, text_embedder_url, config_manager) -> dict:
    return {
        "backend_host": "http://localhost",
        "backend_port": shared_memory_vespa["http_port"],
        "backend_config_port": shared_memory_vespa["config_port"],
        "llm_model": "learnedplans-unused",
        "llm_base_url": f"http://127.0.0.1:{_dead_port()}/v1",
        "llm_api_key": "learnedplans-stub",
        "embedding_model": "google/embeddinggemma-2",
        "embedder_base_url": text_embedder_url,
        "config_manager": config_manager,
        "schema_loader": FilesystemSchemaLoader(SCHEMAS),
        "auto_create_schema": False,
    }


def _started_memory(
    shared_memory_vespa, text_embedder_url, config_manager, tenant_id=TENANT
):
    """A tenant's memory as a process that has not used it yet builds it."""
    Mem0MemoryManager._instances.clear()
    memory = Mem0MemoryManager(tenant_id=tenant_id)
    memory.initialize(
        **_memory_settings(shared_memory_vespa, text_embedder_url, config_manager)
    )
    return memory


def _started_planner(shared_memory_vespa, text_embedder_url, config_manager):
    """The search planner as a runtime that has just started builds it."""
    Mem0MemoryManager._instances.clear()
    planner = SearchPlanAgent(deps=SearchPlanDeps())
    planner.bind_config_manager(config_manager)
    settings = _memory_settings(shared_memory_vespa, text_embedder_url, config_manager)
    for tenant_id in (TENANT, OTHER_TENANT):
        assert (
            planner.initialize_memory(
                agent_name=SEARCH_PLAN_AGENT, tenant_id=tenant_id, **settings
            )
            is True
        )
    return planner


@pytest.fixture
def config_manager(shared_memory_vespa, text_embedder_url):
    return _config_manager(shared_memory_vespa, text_embedder_url)


@pytest.fixture
def memory(shared_memory_vespa, text_embedder_url, config_manager):
    """The planner's memory for the tenant, holding nothing, as the other
    tenant's holds nothing."""

    def emptied(tenant_id):
        started = _started_memory(
            shared_memory_vespa, text_embedder_url, config_manager, tenant_id
        )
        for name in (SEARCH_PLAN_AGENT, LEARNED_PLANS_MEMORY):
            started.clear_agent_memory(tenant_id=tenant_id, agent_name=name)
        return started

    emptied(OTHER_TENANT)
    try:
        yield emptied(TENANT)
    finally:
        for tenant_id in (TENANT, OTHER_TENANT):
            emptied(tenant_id)
        Mem0MemoryManager._instances.clear()


@pytest.fixture(scope="module")
def workflow_records(phoenix_container):
    """The telemetry manager of a runtime exporting to the real Phoenix."""
    import cogniverse_foundation.telemetry.manager as telemetry_manager_module
    from cogniverse_foundation.telemetry.config import (
        BatchExportConfig,
        TelemetryConfig,
    )
    from cogniverse_foundation.telemetry.manager import TelemetryManager
    from cogniverse_foundation.telemetry.registry import get_telemetry_registry

    TelemetryManager.reset()
    get_telemetry_registry().clear_cache()
    manager = TelemetryManager(
        config=TelemetryConfig(
            otlp_endpoint=os.getenv(
                "TELEMETRY_OTLP_ENDPOINT", phoenix_container["otlp_endpoint"]
            ),
            provider_config={
                "http_endpoint": phoenix_container["http_endpoint"],
                "grpc_endpoint": phoenix_container["grpc_endpoint"],
            },
            batch_config=BatchExportConfig(use_sync_export=True),
        )
    )
    telemetry_manager_module._telemetry_manager = manager
    yield manager
    TelemetryManager.reset()
    get_telemetry_registry().clear_cache()


def _template(
    template_id: str, agents: list, query: str, pattern: str = PLANNED_SEARCH_PATTERN
) -> WorkflowTemplate:
    return WorkflowTemplate(
        template_id=template_id,
        name="general planned_search workflow",
        description="Workflow learned from checked orchestration outcomes",
        pattern=pattern,
        query_patterns=[query],
        task_sequence=[
            {"agent": agent, "task": "process", "dependencies": []} for agent in agents
        ],
        expected_execution_time=2.0,
        success_rate=1.0,
    )


def _rows(memory, name) -> dict:
    """The id of every statement the tenant's memory holds under ``name``."""
    rows = memory.get_all_memories(tenant_id=TENANT, agent_name=name, limit=None)
    by_statement = {row["memory"]: row["id"] for row in rows}
    assert len(by_statement) == len(rows), sorted(row["memory"] for row in rows)
    return by_statement


def _held(memory) -> list:
    """Every learned plan the tenant's memory holds, sorted."""
    return sorted(
        row["memory"]
        for row in memory.get_all_memories(
            tenant_id=TENANT, agent_name=LEARNED_PLANS_MEMORY, limit=None
        )
    )


async def _spans_of(workflow_records, name: str, query: str, count: int):
    """The ``count`` spans named ``name`` the tenant's project holds of
    requests for ``query``, once Phoenix shows them all."""
    workflow_records.force_flush(timeout_millis=10000)
    provider = workflow_records.get_provider(tenant_id=TENANT)
    project = workflow_records.config.get_project_name(TENANT)
    deadline = time.monotonic() + 30
    while True:
        end_time = datetime.now(timezone.utc)
        spans = await provider.traces.get_all_spans(
            project=project,
            start_time=end_time - timedelta(hours=1),
            end_time=end_time,
            filters={"name": name},
        )
        if len(spans):
            spans = spans[spans["attributes.input.value"] == query]
        if len(spans) == count:
            return spans
        assert time.monotonic() < deadline, f"Phoenix shows {len(spans)} of {count}"
        await asyncio.sleep(0.25)


@pytest.mark.asyncio
async def test_what_the_optimizer_learned_reaches_a_restarted_planners_prompt(
    workflow_records,
    workflow_state_redis_url,
    shared_memory_vespa,
    text_embedder_url,
    config_manager,
    memory,
    monkeypatch,
):
    from cogniverse_runtime.optimization_cli import run_workflow_learning

    token = uuid.uuid4().hex[:8]
    query = f"compare the harbour crane notes with the crane clips {token}"
    dispatcher = planned_search.serving(monkeypatch)(planned_search.NOTES_AND_CLIPS)
    plan = planned_search._plan("list", ("crane booking slots", "code"))
    with recorded_completion_lm(plan) as lm, dspy.context(lm=lm):
        for _ in range(3):
            await dispatcher.dispatch(
                planned_search.GATEWAY, query, {"tenant_id": TENANT}
            )
    provider = workflow_records.get_provider(tenant_id=TENANT)
    await _spans_of(workflow_records, SPAN_NAME_ORCHESTRATION, query, 3)

    WorkflowStoreRegistry.clear_cache()
    store = WorkflowStoreRegistry.get(
        name="telemetry",
        config={"telemetry_provider": provider, "redis_url": workflow_state_redis_url},
    )
    result = await run_workflow_learning(
        tenant_id=TENANT,
        lookback_hours=1,
        schemas_dir=SCHEMAS,
        config_manager=config_manager,
    )

    assert result == {
        "status": "success",
        "spans_found": 3,
        "workflows_extracted": 3,
        "execution_demos_saved": 3,
        "agent_profiles_saved": 4,
        "workflow_templates_saved": 1,
        "learned_plans_remembered": 1,
    }
    [template] = await store.load_templates(TENANT)
    learned = (
        f"LEARNED PLAN - Requests like '{query}' searched video, document, code: "
        f"100% completed, {template.expected_execution_time:.1f} s on average."
    )
    assert (
        learned_plan_statement(template, SHIPPED_SOURCE_OF_AGENT, SHIPPED_PLANNERS)
        == learned
    )

    planner = _started_planner(shared_memory_vespa, text_embedder_url, config_manager)
    similar = f"compare the crane notes against the crane clips {token}"
    recalled = await planner.past_outcomes(similar, TENANT)
    assert recalled == f"1. {learned}"
    assert await planner.past_outcomes(similar, OTHER_TENANT) == ""

    requests: list = []
    with recorded_completion_lm(plan, requests) as lm, dspy.context(lm=lm):
        await planner.process(
            SearchPlanInput(
                query=similar,
                tenant_id=TENANT,
                sources=["video", "document", "code"],
                past_outcomes=recalled,
                budget_s=10.0,
            )
        )
    [request] = requests
    assert request["messages"][1]["content"].split("[[ ## found ## ]]")[1].split(
        "\n\n", 1
    )[1] == (
        f"[[ ## past_outcomes ## ]]\n1. {learned}\n\n"
        "[[ ## missing ## ]]\n\n\n"
        "Respond with a JSON object in the following order of fields: "
        "`wants` (must be formatted as a valid Python Literal['list', "
        "'written']), then `searches` (must be formatted as a valid Python "
        "list[PlannedSearch])."
    )


@pytest.mark.asyncio
async def test_a_second_round_no_planner_made_is_recorded_and_learned(
    workflow_records,
    workflow_state_redis_url,
    config_manager,
    memory,
    monkeypatch,
):
    """Three answers whose missing part is searched for with no plan: each
    round is a span in the tenant's own project, and the workflow job learns
    from the workflows. A request that only searched as typed teaches
    nothing."""
    from cogniverse_runtime.optimization_cli import run_workflow_learning

    token = uuid.uuid4().hex[:8]
    query = f"what do the harbour crane notes say {token}"
    answers = [
        planned_search._answer(planned_search.PORT, missing=planned_search.MISSING),
        planned_search._addition(planned_search.CODE_ADDED),
    ] * 3
    lanes = planned_search._lanes(
        [], [*answers, planned_search._answer(planned_search.PORT)]
    )
    dispatcher = planned_search.serving(monkeypatch)()
    with recorded_completion_lm(lanes) as lm, dspy.context(lm=lm):
        # Equal requests would share one call; each round has to be made.
        lm.response_cache_enabled = False
        for asked in (query, query, query, f"what is typed {token}"):
            await dispatcher.dispatch(
                planned_search.GATEWAY, asked, {"tenant_id": TENANT}
            )

    rounds = await _spans_of(workflow_records, SPAN_NAME_MISSING_SEARCH, query, 3)
    assert list(rounds["attributes.operation"]) == [OP_MISSING_SEARCH] * 3
    assert [json.loads(value) for value in rounds["attributes.output.value"]] == [
        {
            "found": planned_search.NOTES_WITH_TEXT.split("\n"),
            "missing": planned_search.MISSING,
            "searches": [
                {
                    "query": planned_search.MISSING,
                    "source": "document",
                    "results_count": 1,
                }
            ],
            "routed": None,
            "answer_changed": True,
        }
    ] * 3
    await _spans_of(workflow_records, SPAN_NAME_ORCHESTRATION, query, 3)

    provider = workflow_records.get_provider(tenant_id=TENANT)
    WorkflowStoreRegistry.clear_cache()
    store = WorkflowStoreRegistry.get(
        name="telemetry",
        config={"telemetry_provider": provider, "redis_url": workflow_state_redis_url},
    )
    await run_workflow_learning(
        tenant_id=TENANT,
        lookback_hours=1,
        schemas_dir=SCHEMAS,
        config_manager=config_manager,
    )
    [template] = [
        template
        for template in await store.load_templates(TENANT)
        if query in template.query_patterns
    ]
    assert (
        template.pattern,
        [task["agent"] for task in template.task_sequence],
    ) == (PLANNED_SEARCH_PATTERN, ["document_agent", "cited_answer_agent"])
    assert [statement for statement in _held(memory) if token in statement] == [
        f"LEARNED PLAN - Requests like '{query}' searched document and ran "
        "cited_answer_agent: 100% completed, "
        f"{template.expected_execution_time:.1f} s on average."
    ]


@pytest.mark.asyncio
async def test_a_learned_plan_is_read_whatever_its_distance_and_an_outcome_is_not(
    shared_memory_vespa, text_embedder_url, config_manager, memory
):
    """A learned plan names requests of one kind; a request of another
    subject still reads it, where the outcome of an unlike request stays
    out and the outcome of a like one is read before it."""
    token = uuid.uuid4().hex[:8]
    crane = f"compare the harbour crane notes with the crane clips {token}"
    learned = (
        "LEARNED PLAN - Requests like 'list the tide tables'; 'what do the "
        f"night shift notes say'; '{crane}' searched video, document: 100% "
        "completed, 2.0 s on average."
    )
    template = _template(
        "workflow-three", ["search_agent", "document_agent", "search_plan_agent"], crane
    )
    template.query_patterns = [
        "list the tide tables",
        "what do the night shift notes say",
        crane,
    ]
    assert (
        learned_plan_statement(template, SHIPPED_SOURCE_OF_AGENT, SHIPPED_PLANNERS)
        == learned
    )
    assert (
        remember_learned_plans(
            memory, TENANT, [template], SHIPPED_SOURCE_OF_AGENT, SHIPPED_PLANNERS
        )
        == 1
    )

    planner = _started_planner(shared_memory_vespa, text_embedder_url, config_manager)
    pier = f"find the pier notes {token}"
    planner.remember_plan(pier, TENANT, [("document", "pier notes", 2)])
    assert await drain_background_memory_writes(60.0) is True
    outcome = (
        f"SUCCESS - Successfully answered: {pier}. The answer was: document for "
        "'pier notes' found 2"
    )

    assert [
        await planner.past_outcomes(asked, TENANT)
        for asked in (
            "reranker score ensemble",
            f"find the notes about the pier {token}",
        )
    ] == [f"1. {learned}", f"1. {outcome}\n\n2. {learned}"]
    assert await planner.past_outcomes("reranker score ensemble", OTHER_TENANT) == ""
    planner.set_tenant_for_context(TENANT)
    assert sorted(_rows(planner.memory_manager, SEARCH_PLAN_AGENT)) == [outcome]
    assert _held(planner.memory_manager) == [learned]


def test_a_later_run_replaces_what_was_learned_before_and_nothing_else(
    shared_memory_vespa, text_embedder_url, config_manager, memory
):
    token = uuid.uuid4().hex[:8]
    searched = ["search_agent", "search_plan_agent"]
    answered = ["document_agent", "search_plan_agent", "cited_answer_agent"]
    clips = _template("workflow-clips", searched, f"list the crane clips {token}")
    notes = _template("workflow-notes", answered, f"what do the notes say {token}")
    older = _template("workflow-older", searched, f"list the tide clips {token}")
    unplanned = _template(
        "workflow-unplanned",
        ["search_agent", "summarizer_agent"],
        f"sum up {token}",
        pattern=TYPED_SEARCH_PATTERN,
    )
    planner = SearchPlanAgent(deps=SearchPlanDeps())
    planner.bind_config_manager(config_manager)
    assert planner.initialize_memory(
        agent_name=SEARCH_PLAN_AGENT,
        tenant_id=TENANT,
        **_memory_settings(shared_memory_vespa, text_embedder_url, config_manager),
    )
    planner.remember_plan(
        f"find the pier notes {token}", TENANT, [("document", "pier notes", 2)]
    )
    assert asyncio.run(drain_background_memory_writes(60.0)) is True
    outcome = (
        f"SUCCESS - Successfully answered: find the pier notes {token}. The answer "
        "was: document for 'pier notes' found 2"
    )

    assert (
        remember_learned_plans(
            memory,
            TENANT,
            [older, clips, unplanned],
            SHIPPED_SOURCE_OF_AGENT,
            SHIPPED_PLANNERS,
        )
        == 2
    )
    outcomes = _rows(memory, SEARCH_PLAN_AGENT)
    assert sorted(outcomes) == [outcome]
    first = _rows(memory, LEARNED_PLANS_MEMORY)
    assert sorted(first) == sorted(
        [
            f"LEARNED PLAN - Requests like 'list the tide clips {token}' searched "
            "video: 100% completed, 2.0 s on average.",
            f"LEARNED PLAN - Requests like 'list the crane clips {token}' searched "
            "video: 100% completed, 2.0 s on average.",
        ]
    )

    assert (
        remember_learned_plans(
            memory, TENANT, [clips, notes], SHIPPED_SOURCE_OF_AGENT, SHIPPED_PLANNERS
        )
        == 2
    )
    second = _rows(memory, LEARNED_PLANS_MEMORY)
    kept = (
        f"LEARNED PLAN - Requests like 'list the crane clips {token}' searched "
        "video: 100% completed, 2.0 s on average."
    )
    assert sorted(second) == sorted(
        [
            kept,
            f"LEARNED PLAN - Requests like 'what do the notes say {token}' searched "
            "document and ran cited_answer_agent: 100% completed, 2.0 s on average.",
        ]
    )
    assert second[kept] == first[kept]
    assert _rows(memory, SEARCH_PLAN_AGENT) == outcomes

    assert (
        remember_learned_plans(
            memory, TENANT, [], SHIPPED_SOURCE_OF_AGENT, SHIPPED_PLANNERS
        )
        == 0
    )
    assert _held(memory) == []
    assert _rows(memory, SEARCH_PLAN_AGENT) == outcomes


def test_a_plan_is_learned_from_whichever_registered_agent_planned_it(memory):
    """A search another planner planned is learned; that planner's step is
    left out of what is learned once it is among the agents that plan."""
    token = uuid.uuid4().hex[:8]
    steps = ["document_agent", "notes_planner", "cited_answer_agent"]
    planned = _template("workflow-notes", steps, f"what do the pier notes say {token}")
    requests = f"LEARNED PLAN - Requests like 'what do the pier notes say {token}' "

    for planners, ran in (
        (SHIPPED_PLANNERS, "notes_planner, cited_answer_agent"),
        (SHIPPED_PLANNERS | {"notes_planner"}, "cited_answer_agent"),
    ):
        assert (
            remember_learned_plans(
                memory, TENANT, [planned], SHIPPED_SOURCE_OF_AGENT, planners
            )
            == 1
        )
        assert _held(memory) == [
            f"{requests}searched document and ran {ran}: 100% completed, 2.0 s on "
            "average."
        ]


def test_runs_that_overlap_never_leave_the_planner_without_what_was_learned(
    memory,
):
    """Three runs that all read the memory before any of them writes: each
    writes the new statement and deletes the earlier one, so the new one is
    held three times and the next run leaves it once."""
    token = uuid.uuid4().hex[:8]
    steps = ["search_agent", "search_plan_agent"]
    earlier = _template("workflow-earlier", steps, f"list the tide clips {token}")
    newer = _template("workflow-newer", steps, f"list the crane clips {token}")
    assert (
        remember_learned_plans(
            memory, TENANT, [earlier], SHIPPED_SOURCE_OF_AGENT, SHIPPED_PLANNERS
        )
        == 1
    )

    runs = 3
    all_read = threading.Barrier(runs, timeout=60)
    read = memory.get_all_memories

    def read_together(**kwargs):
        rows = read(**kwargs)
        all_read.wait()
        return rows

    memory.get_all_memories = read_together
    results: list = []
    threads = [
        threading.Thread(
            target=lambda: results.append(
                remember_learned_plans(
                    memory, TENANT, [newer], SHIPPED_SOURCE_OF_AGENT, SHIPPED_PLANNERS
                )
            )
        )
        for _ in range(runs)
    ]
    try:
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=120)
    finally:
        del memory.get_all_memories

    statement = (
        f"LEARNED PLAN - Requests like 'list the crane clips {token}' searched "
        "video: 100% completed, 2.0 s on average."
    )
    assert results == [1, 1, 1]
    assert _held(memory) == [statement] * runs

    assert (
        remember_learned_plans(
            memory, TENANT, [newer], SHIPPED_SOURCE_OF_AGENT, SHIPPED_PLANNERS
        )
        == 1
    )
    assert _held(memory) == [statement]


def test_a_write_that_fails_raises_and_leaves_what_was_learned_before(memory):
    token = uuid.uuid4().hex[:8]
    steps = ["search_agent", "search_plan_agent"]
    earlier = _template("workflow-earlier", steps, f"list the tide clips {token}")
    assert (
        remember_learned_plans(
            memory, TENANT, [earlier], SHIPPED_SOURCE_OF_AGENT, SHIPPED_PLANNERS
        )
        == 1
    )
    add = memory.add_memory
    added: list = []

    def second_write_fails(**kwargs):
        if added:
            raise ConnectionError("memory backend went away")
        added.append(kwargs["content"])
        return add(**kwargs)

    memory.add_memory = second_write_fails
    try:
        with pytest.raises(ConnectionError, match="^memory backend went away$"):
            remember_learned_plans(
                memory,
                TENANT,
                [
                    _template("workflow-a", steps, f"list the crane clips {token}"),
                    _template("workflow-b", steps, f"list the pier clips {token}"),
                ],
                SHIPPED_SOURCE_OF_AGENT,
                SHIPPED_PLANNERS,
            )
    finally:
        del memory.add_memory

    assert _held(memory) == sorted(
        [
            f"LEARNED PLAN - Requests like 'list the tide clips {token}' searched "
            "video: 100% completed, 2.0 s on average.",
            f"LEARNED PLAN - Requests like 'list the crane clips {token}' searched "
            "video: 100% completed, 2.0 s on average.",
        ]
    )


DROPPED = (
    f"The memory manager of tenant {TENANT} was dropped from its registry "
    "and holds no store"
)


def test_a_memory_dropped_during_a_run_fails_it_and_keeps_what_was_learned(
    shared_memory_vespa, text_embedder_url, config_manager, memory
):
    """The registry drops the tenant's manager once a run has stored its new
    statement and not yet deleted the earlier one: the run raises, both
    statements are held and the next run leaves the new one. A run through a
    manager dropped before it reads raises and writes nothing."""
    token = uuid.uuid4().hex[:8]
    steps = ["search_agent", "search_plan_agent"]
    earlier = _template("workflow-earlier", steps, f"list the tide clips {token}")
    newer = _template("workflow-newer", steps, f"list the crane clips {token}")
    tide, crane = (
        f"LEARNED PLAN - Requests like 'list the {what} clips {token}' searched "
        "video: 100% completed, 2.0 s on average."
        for what in ("tide", "crane")
    )
    assert (
        remember_learned_plans(
            memory, TENANT, [earlier], SHIPPED_SOURCE_OF_AGENT, SHIPPED_PLANNERS
        )
        == 1
    )
    add = memory.add_memory

    def dropped_once_written(**kwargs):
        stored = add(**kwargs)
        Mem0MemoryManager._instances.clear()
        return stored

    memory.add_memory = dropped_once_written
    try:
        with pytest.raises(MemoryManagerDroppedError) as raised:
            remember_learned_plans(
                memory, TENANT, [newer], SHIPPED_SOURCE_OF_AGENT, SHIPPED_PLANNERS
            )
    finally:
        del memory.add_memory
    assert str(raised.value) == DROPPED

    again = _started_memory(shared_memory_vespa, text_embedder_url, config_manager)
    assert _held(again) == sorted([tide, crane])
    assert (
        remember_learned_plans(
            again, TENANT, [newer], SHIPPED_SOURCE_OF_AGENT, SHIPPED_PLANNERS
        )
        == 1
    )
    assert _held(again) == [crane]

    Mem0MemoryManager._instances.clear()
    with pytest.raises(MemoryManagerDroppedError) as raised:
        remember_learned_plans(
            again, TENANT, [earlier], SHIPPED_SOURCE_OF_AGENT, SHIPPED_PLANNERS
        )
    assert str(raised.value) == DROPPED
    assert _held(
        _started_memory(shared_memory_vespa, text_embedder_url, config_manager)
    ) == [crane]


def test_readers_racing_a_dropped_memory_read_the_plan_or_raise(memory):
    """Eight readers of a tenant's learned plans, listing and searching,
    while the registry drops its manager: each read before the drop answers
    the stored plan, each read racing it answers the plan or raises, and
    each read after it raises. None answers that the tenant holds nothing."""
    token = uuid.uuid4().hex[:8]
    request = f"list the crane clips {token}"
    statement = (
        f"LEARNED PLAN - Requests like '{request}' searched video: 100% "
        "completed, 2.0 s on average."
    )
    assert (
        remember_learned_plans(
            memory,
            TENANT,
            [_template("workflow-a", ["search_agent", "search_plan_agent"], request)],
            SHIPPED_SOURCE_OF_AGENT,
            SHIPPED_PLANNERS,
        )
        == 1
    )
    readers = 8
    rounds = 5
    all_read_once = threading.Barrier(readers + 1, timeout=120)
    dropped = threading.Event()

    def listed():
        rows = memory.get_all_memories(
            tenant_id=TENANT, agent_name=LEARNED_PLANS_MEMORY, limit=None
        )
        return [row["memory"] for row in rows]

    def nearest():
        rows = memory.search_memory(
            query=request, tenant_id=TENANT, agent_name=LEARNED_PLANS_MEMORY
        )
        return [row["memory"] for row in rows]

    def outcome(read):
        try:
            return read()
        except MemoryManagerDroppedError as raised:
            return str(raised)

    def reader(read):
        before = outcome(read)
        all_read_once.wait()
        racing = [outcome(read) for _ in range(rounds)]
        assert dropped.wait(timeout=120)
        return before, racing, outcome(read)

    with ThreadPoolExecutor(max_workers=readers) as pool:
        reads = [
            pool.submit(reader, read) for read in [listed, nearest] * (readers // 2)
        ]
        all_read_once.wait()
        Mem0MemoryManager._instances.clear()
        dropped.set()
        results = [read.result(timeout=300) for read in reads]

    assert [before for before, _, _ in results] == [[statement]] * readers
    assert [
        answer
        for _, racing, _ in results
        for answer in racing
        if answer not in ([statement], DROPPED)
    ] == []
    assert [after for _, _, after in results] == [DROPPED] * readers


@pytest.mark.asyncio
async def test_a_memory_backend_that_is_gone_fails_the_run(
    workflow_records, workflow_state_redis_url, shared_memory_vespa, text_embedder_url
):
    from cogniverse_runtime.optimization_cli import remember_workflow_plans

    provider = workflow_records.get_provider(tenant_id=OTHER_TENANT)
    WorkflowStoreRegistry.clear_cache()
    WorkflowStoreRegistry.get(
        name="telemetry",
        config={"telemetry_provider": provider, "redis_url": workflow_state_redis_url},
    )
    Mem0MemoryManager._instances.clear()
    port = _dead_port()
    gone = _config_manager(shared_memory_vespa, text_embedder_url, port)
    started = time.monotonic()
    try:
        with pytest.raises(httpr.ConnectError) as raised:
            await remember_workflow_plans(
                OTHER_TENANT, schemas_dir=SCHEMAS, config_manager=gone
            )
    finally:
        Mem0MemoryManager._instances.clear()

    assert str(raised.value) == (
        f"error sending request for url (http://localhost:{port}/search/)"
    )
    assert time.monotonic() - started < 60
