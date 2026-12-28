"""Per-agent strategy filter + agent strategy injection round-trip tests.

``StrategyLearner.get_strategies_for_agent()`` filters stored strategies by
``metadata.agent`` at retrieval time so an agent only receives strategies
learned for itself (search_agent strategies never leak into coding_agent
prompts, etc.).

Agents that include ``MemoryAwareMixin`` call ``inject_context_into_prompt``
in ``_process_impl`` to prepend matching strategies to their LLM prompt; the
mixin routes the fetch through ``get_strategies_for_agent(agent_name=...)``.

These tests use real Mem0 backed by real Vespa (via memory_manager fixture).
No mocks at the Mem0/Vespa boundary.
"""

import time
from pathlib import Path
from typing import Any, Callable, List

import pytest

from cogniverse_agents.memory_aware_mixin import MemoryAwareMixin
from cogniverse_agents.optimizer.strategy_learner import (
    Strategy,
    StrategyLearner,
    strategy_namespace,
)

# How long a seeded strategy may take to become visible to Vespa. The feed is
# acknowledged before the document is searchable, and the lag grows with what
# else is writing to the shared agent_memories_test_unit schema.
_STRATEGY_VISIBLE_TIMEOUT_S = 60

SCHEMAS_DIR = Path(__file__).resolve().parents[3] / "configs" / "schemas"


def _seed_strategy(
    memory_manager,
    agent_name: str,
    tenant_id: str,
    text: str,
    applies_when: str = "testing strategy filter",
) -> None:
    """Store one strategy entry tagged for agent_name via real StrategyLearner.

    Returns once the entry is listable for its namespace, so a retrieval
    assertion that follows cannot race the write.
    """
    learner = StrategyLearner(
        memory_manager=memory_manager,
        tenant_id=tenant_id,
    )
    strategy = Strategy(
        text=text,
        applies_when=applies_when,
        agent=agent_name,
        level="user",
        confidence=0.9,
        source="test",
        tenant_id=tenant_id,
        trace_count=10,
    )
    learner._store_strategy(strategy)

    namespace = strategy_namespace(agent_name)
    stored = _poll(
        lambda: memory_manager.get_all_memories(
            tenant_id=tenant_id,
            agent_name=namespace,
        ),
        lambda rows: any(text in row.get("memory", "") for row in rows),
    )
    assert any(text in row.get("memory", "") for row in stored), (
        f"strategy {text!r} never became listable under {tenant_id}/{namespace} "
        f"within {_STRATEGY_VISIBLE_TIMEOUT_S}s; namespace holds {stored!r}"
    )


def _poll(fetch: Callable[[], Any], done: Callable[[Any], bool]) -> Any:
    """Re-run ``fetch`` until ``done`` accepts its result or the deadline
    passes; returns the last result either way so callers assert on it."""
    deadline = time.monotonic() + _STRATEGY_VISIBLE_TIMEOUT_S
    result = fetch()
    while not done(result) and time.monotonic() < deadline:
        time.sleep(1)
        result = fetch()
    return result


def _retrieve_strategies(
    learner: StrategyLearner,
    *,
    query: str,
    agent_name: str,
    contains: str,
    top_k: int = 5,
) -> List[dict]:
    """Retrieve strategies for an agent, polling until ``contains`` shows up."""
    return _poll(
        lambda: learner.get_strategies_for_agent(
            query=query,
            agent_name=agent_name,
            top_k=top_k,
        ),
        lambda rows: any(contains in row.get("memory", "") for row in rows),
    )


class _MemoryProxy(MemoryAwareMixin):
    """Minimal MemoryAwareMixin carrier used to test inject_context_into_prompt
    without constructing a full agent (which requires telemetry, LLM, etc.)."""

    pass


@pytest.mark.integration
class TestPerAgentStrategyFilter:
    """Fix #6 — strategies are filtered by metadata.agent at retrieval time."""

    def test_search_strategy_not_visible_to_coding_agent(self, memory_manager):
        """Strategy seeded for search_agent must NOT appear in coding_agent results.

        Before fix #6, get_strategies_for_agent ignored the agent_name parameter
        and returned all strategies — this test would have caught it."""
        tenant_id = f"filter_test_{int(time.time() * 1000)}"
        search_text = "use ColBERT reranking when video relevance is ambiguous"

        _seed_strategy(memory_manager, "search_agent", tenant_id, search_text)

        learner = StrategyLearner(
            memory_manager=memory_manager,
            tenant_id=tenant_id,
        )
        # Retrieve it as search_agent first: without that positive control an
        # empty coding_agent result proves nothing, since a not-yet-searchable
        # write is also empty.
        search_results = _retrieve_strategies(
            learner,
            query="how to search for videos",
            agent_name="search_agent",
            contains=search_text,
        )
        assert [
            r.get("memory", "") for r in search_results if search_text in r["memory"]
        ], (
            f"search_agent cannot retrieve its own strategy, so the coding_agent "
            f"assertion below would be vacuous. Got: {search_results}"
        )

        coding_results = learner.get_strategies_for_agent(
            query="how to search for code snippets",
            agent_name="coding_agent",
        )
        texts = [r.get("memory", "") for r in coding_results]
        assert not any("ColBERT" in t or "colbert" in t.lower() for t in texts), (
            f"search_agent strategy leaked to coding_agent — the per-agent "
            f"filter has regressed. Returned: {texts}"
        )

    def test_search_strategy_visible_to_search_agent(self, memory_manager):
        """Strategy seeded for search_agent MUST appear in search_agent results.

        Fix #6 should not over-filter: agents must still see their own strategies."""
        tenant_id = f"filter_test_pos_{int(time.time() * 1000)}"
        search_text = "use ColBERT reranking when video relevance is ambiguous"

        _seed_strategy(memory_manager, "search_agent", tenant_id, search_text)

        learner = StrategyLearner(
            memory_manager=memory_manager,
            tenant_id=tenant_id,
        )
        results = _retrieve_strategies(
            learner,
            query="how to search for videos",
            agent_name="search_agent",
            contains=search_text,
        )
        assert [r["memory"] for r in results if search_text in r["memory"]], (
            f"search_agent strategy is missing from search_agent retrieval — "
            f"the per-agent filter is too aggressive, blocking the agent's own "
            f"strategies. Got: {results}"
        )

    def test_cross_agent_isolation_both_directions(self, memory_manager):
        """Two distinct strategies for two agents — each sees only its own.

        Seeding search_agent + gateway_agent strategies into the same tenant,
        then verifying neither agent sees the other's strategy."""
        tenant_id = f"cross_agent_test_{int(time.time() * 1000)}"

        search_text = "filter video frames by temporal proximity to query keywords"
        routing_text = "escalate to orchestration when query spans multiple modalities"

        _seed_strategy(
            memory_manager,
            "search_agent",
            tenant_id,
            search_text,
            applies_when="video search",
        )
        _seed_strategy(
            memory_manager,
            "gateway_agent",
            tenant_id,
            routing_text,
            applies_when="query routing",
        )

        learner = StrategyLearner(
            memory_manager=memory_manager,
            tenant_id=tenant_id,
        )

        # Each agent must first retrieve its OWN strategy — otherwise the
        # no-leak assertions pass on two empty result sets.
        search_results = _retrieve_strategies(
            learner,
            query="search for videos about machine learning",
            agent_name="search_agent",
            contains=search_text,
            top_k=10,
        )
        routing_results = _retrieve_strategies(
            learner,
            query="route this complex multimodal query",
            agent_name="gateway_agent",
            contains=routing_text,
            top_k=10,
        )

        search_texts = [r.get("memory", "") for r in search_results]
        routing_texts = [r.get("memory", "") for r in routing_results]

        assert any(search_text in t for t in search_texts), (
            f"search_agent cannot retrieve its own strategy: {search_texts}"
        )
        assert any(routing_text in t for t in routing_texts), (
            f"gateway_agent cannot retrieve its own strategy: {routing_texts}"
        )
        assert not any("escalate to orchestration" in t for t in search_texts), (
            f"gateway_agent strategy leaked into search_agent results: {search_texts}"
        )
        assert not any("temporal proximity" in t for t in routing_texts), (
            f"search_agent strategy leaked into gateway_agent results: {routing_texts}"
        )


@pytest.mark.integration
class TestGatewayAgentStrategyInjection:
    """``MemoryAwareMixin.inject_context_into_prompt`` returns strategies from
    Mem0 when memory is initialized for gateway_agent."""

    def test_gateway_agent_receives_strategies_via_mixin(
        self, memory_manager, config_manager
    ):
        """inject_context_into_prompt must include strategies seeded for
        gateway_agent. This guards the mixin's strategy-injection path."""
        tenant_id = f"gateway_strat_test_{int(time.time() * 1000)}"
        routing_text = "escalate to orchestration when query spans multiple modalities"
        prompt = "route this complex multimodal query"

        _seed_strategy(
            memory_manager,
            "gateway_agent",
            tenant_id,
            routing_text,
            applies_when="multi-modal routing",
        )

        # Wire up the mixin directly — no need to construct a full agent
        # (which requires telemetry, LLM config, etc.). The mixin is the unit
        # under test here.
        proxy = _MemoryProxy()
        proxy.bind_config_manager(config_manager)
        proxy.memory_manager = memory_manager
        proxy._memory_initialized = True
        proxy._memory_agent_name = "gateway_agent"
        # Same call production dispatch uses: sets the request-scoped tenant
        # ContextVar (which _current_memory_tenant_id prefers) plus the
        # instance attribute.
        proxy.set_tenant_for_context(tenant_id)

        enriched = _poll(
            lambda: proxy.inject_context_into_prompt(prompt, prompt),
            lambda text: routing_text in text,
        )

        assert enriched == (
            f"{prompt}\n\n## Learned Strategies\n"
            f"- I prefer the following approach for gateway_agent: {routing_text} "
            "I use this when multi-modal routing. "
            "(confidence: 0.90, from 10 traces, user-level)\n\n"
            f"## Current Query:\n{prompt}"
        )
        assert enriched.startswith(f"{prompt}\n\n")
        assert enriched.endswith(f"## Current Query:\n{prompt}")

    def test_gateway_agent_memory_init_sets_agent_name(
        self,
        memory_manager,
        vespa_instance,
        config_manager,
        schema_loader,
        text_embedder_url,
    ):
        """initialize_memory() must set _memory_agent_name = 'gateway_agent'
        so that get_strategies() retrieves gateway_agent-tagged strategies only."""
        from tests.utils.llm_config import (
            get_llm_base_url,
            get_llm_model,
        )

        proxy = _MemoryProxy()
        success = proxy.initialize_memory(
            agent_name="gateway_agent",
            tenant_id="routing_init_test",
            backend_host="http://localhost",
            backend_port=vespa_instance["http_port"],
            backend_config_port=vespa_instance["config_port"],
            llm_model=get_llm_model(),
            embedding_model="google/embeddinggemma-2",
            llm_base_url=get_llm_base_url(),
            embedder_base_url=text_embedder_url,
            config_manager=config_manager,
            schema_loader=schema_loader,
            auto_create_schema=False,
        )
        assert success, "initialize_memory returned False for gateway_agent proxy"
        assert proxy._memory_agent_name == "gateway_agent", (
            f"_memory_agent_name is {proxy._memory_agent_name!r}, expected 'gateway_agent'. "
            f"get_strategies() will filter on the wrong agent name."
        )
        assert proxy.is_memory_enabled(), (
            "is_memory_enabled() returned False after successful initialize_memory()"
        )


@pytest.mark.integration
class TestCodingAgentStrategyInjection:
    """Fix #9 — CodingAgent.inject_context_into_prompt returns strategies
    from Mem0 when memory is initialized for coding_agent."""

    def test_coding_agent_receives_strategies_via_mixin(
        self, memory_manager, config_manager
    ):
        """inject_context_into_prompt must include strategies seeded for coding_agent.

        Before fix #9, CodingAgent lacked MemoryAwareMixin entirely."""
        tenant_id = f"coding_strat_test_{int(time.time() * 1000)}"
        coding_text = (
            "prefer test-driven approach: write failing test before implementation"
        )
        prompt = "implement a binary search function"

        _seed_strategy(
            memory_manager,
            "coding_agent",
            tenant_id,
            coding_text,
            applies_when="code generation tasks",
        )

        proxy = _MemoryProxy()
        proxy.bind_config_manager(config_manager)
        proxy.memory_manager = memory_manager
        proxy._memory_initialized = True
        proxy._memory_agent_name = "coding_agent"
        # Same call production dispatch uses: sets the request-scoped tenant
        # ContextVar (which _current_memory_tenant_id prefers) plus the
        # instance attribute.
        proxy.set_tenant_for_context(tenant_id)

        enriched = _poll(
            lambda: proxy.inject_context_into_prompt(prompt, prompt),
            lambda text: coding_text in text,
        )

        assert enriched == (
            f"{prompt}\n\n## Learned Strategies\n"
            f"- I prefer the following approach for coding_agent: {coding_text} "
            "I use this when code generation tasks. "
            "(confidence: 0.90, from 10 traces, user-level)\n\n"
            f"## Current Query:\n{prompt}"
        )
        assert enriched.startswith(f"{prompt}\n\n")
        assert enriched.endswith(f"## Current Query:\n{prompt}")

    def test_coding_strategy_not_visible_to_search_agent(self, memory_manager):
        """Coding strategies must not bleed into search_agent retrieval.

        This is the same cross-contamination check as fix #6 but exercises
        the coding_agent → search_agent direction."""
        tenant_id = f"coding_isolation_test_{int(time.time() * 1000)}"
        coding_text = "always write docstrings before function body"

        _seed_strategy(memory_manager, "coding_agent", tenant_id, coding_text)

        learner = StrategyLearner(
            memory_manager=memory_manager,
            tenant_id=tenant_id,
        )
        # Positive control first: an empty search_agent result only means
        # something once coding_agent can retrieve the strategy itself.
        coding_results = _retrieve_strategies(
            learner,
            query="write a python function",
            agent_name="coding_agent",
            contains=coding_text,
        )
        assert any(coding_text in r["memory"] for r in coding_results), (
            f"coding_agent cannot retrieve its own strategy, so the search_agent "
            f"assertion below would be vacuous. Got: {coding_results}"
        )

        search_results = learner.get_strategies_for_agent(
            query="search for Python functions",
            agent_name="search_agent",
        )
        texts = [r.get("memory", "") for r in search_results]
        assert not any("docstring" in t.lower() for t in texts), (
            f"coding_agent strategy leaked to search_agent — per-agent filter "
            f"is broken in the coding_agent → search_agent direction. Got: {texts}"
        )


def _agent_config(agent_name: str):
    from cogniverse_foundation.config.agent_config import (
        AgentConfig,
        DSPyModuleType,
        ModuleConfig,
    )

    return AgentConfig(
        agent_name=agent_name,
        agent_version="1.0.0",
        agent_description=f"{agent_name} for strategy lookup",
        agent_url=f"http://localhost:8000/agents/{agent_name}",
        capabilities=["search"],
        skills=[],
        module_config=ModuleConfig(
            module_type=DSPyModuleType.PREDICT, signature="query -> answer"
        ),
    )


def _memory_text(agent_name: str, text: str, applies_when: str) -> str:
    return (
        f"I prefer the following approach for {agent_name}: {text} "
        f"I use this when {applies_when}."
    )


@pytest.mark.integration
class TestWildcardStrategyLookup:
    """A wildcard lookup reads every agent namespace the tenant configures."""

    def test_wildcard_returns_every_configured_agents_strategies_by_score(
        self, memory_manager_without_lm, config_manager
    ):
        tenant_id = f"wildcard_strat_{int(time.time() * 1000)}"
        search_text = "rerank video hits with ColBERT when the query names an object"
        summary_text = "summarize transcripts by grouping sentences per speaker turn"
        _seed_strategy(
            memory_manager_without_lm,
            "search_agent",
            tenant_id,
            search_text,
            applies_when="video search",
        )
        _seed_strategy(
            memory_manager_without_lm,
            "summarizer_agent",
            tenant_id,
            summary_text,
            applies_when="summarization",
        )
        for agent_name in ("search_agent", "summarizer_agent"):
            config_manager.set_agent_config(
                tenant_id, agent_name, _agent_config(agent_name)
            )
        search_memory = _memory_text("search_agent", search_text, "video search")
        summary_memory = _memory_text("summarizer_agent", summary_text, "summarization")
        learner = StrategyLearner(
            memory_manager=memory_manager_without_lm,
            tenant_id=tenant_id,
            config_manager=config_manager,
        )

        assert config_manager.list_agent_names(tenant_id) == [
            "search_agent",
            "summarizer_agent",
        ]

        by_search = learner.get_strategies_for_agent(
            query=search_text, agent_name="*", top_k=5
        )
        assert [(r["memory"], r["_level"]) for r in by_search] == [
            (search_memory, "user"),
            (summary_memory, "user"),
        ]
        assert by_search[0]["score"] > by_search[1]["score"]

        by_summary = learner.get_strategies_for_agent(
            query=summary_text, agent_name=None, top_k=5
        )
        assert [r["memory"] for r in by_summary] == [summary_memory, search_memory]
        assert by_summary[0]["score"] > by_summary[1]["score"]

        top_one = learner.get_strategies_for_agent(
            query=summary_text, agent_name="*", top_k=1
        )
        assert [r["memory"] for r in top_one] == [summary_memory]

    def test_wildcard_raises_when_agent_config_store_is_down(
        self, memory_manager_without_lm
    ):
        import socket

        from cogniverse_foundation.config.manager import ConfigManager
        from cogniverse_sdk.interfaces.config_store import ConfigStoreUnavailableError
        from cogniverse_vespa.config.config_store import VespaConfigStore

        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            dead_port = s.getsockname()[1]
        dead_config_manager = ConfigManager(
            store=VespaConfigStore(
                backend_url="http://127.0.0.1", backend_port=dead_port
            )
        )
        learner = StrategyLearner(
            memory_manager=memory_manager_without_lm,
            tenant_id="wildcard_strat_outage",
            config_manager=dead_config_manager,
        )

        with pytest.raises(ConfigStoreUnavailableError) as exc_info:
            learner.get_strategies_for_agent(query="anything", agent_name="*")

        message = str(exc_info.value)
        assert message.startswith("Failed to read Vespa config visit after 5 attempts")
        assert f"host='127.0.0.1', port={dead_port}" in message
        assert (
            "selection=config_metadata.tenant_id+%3D%3D+"
            "%22wildcard_strat_outage%3Awildcard_strat_outage%22"
            "+and+config_metadata.scope+%3D%3D+%22agent%22"
        ) in message


@pytest.mark.integration
class TestStrategyDistillationResult:
    """The success shape of the optimization CLI's distillation entry; the
    failure shape is pinned in tests/runtime/unit/test_batch_optimization_modes.py."""

    @pytest.mark.asyncio
    async def test_successful_distillation_records_only_the_count(
        self, memory_manager_without_lm, vespa_instance, text_embedder_url
    ):
        import json
        import socket

        import pandas as pd

        from cogniverse_foundation.config.unified_config import (
            LLMEndpointConfig,
            SystemConfig,
        )
        from cogniverse_runtime.optimization_cli import _distill_strategies

        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            dead_port = s.getsockname()[1]
        trigger_df = pd.DataFrame(
            [
                {
                    "agent": "search",
                    "category": "high_scoring",
                    "query": f"find the red car {i}",
                    "score": 0.9,
                    "output": json.dumps({"results": [1, 2, 3]}),
                }
                for i in range(5)
            ]
        )
        expected = {
            "I prefer the following approach for search_agent: Object queries "
            "(what, show, find) perform well with current search configuration "
            "(100% score above threshold). I use this when Query contains object "
            "keywords.",
            "I prefer the following approach for search_agent: High-scoring "
            "searches return an average of 3 results. Adjust top_k accordingly. "
            "I use this when Configuring search result count.",
        }
        namespace = strategy_namespace("search_agent")

        def clear_namespace():
            for row in memory_manager_without_lm.get_all_memories(
                tenant_id="test", agent_name=namespace
            ):
                memory_manager_without_lm.delete_memory(
                    memory_id=row["id"], tenant_id="test", agent_name=namespace
                )

        # The namespace is shared with every other test on this tenant that
        # distills search strategies; start from it empty.
        clear_namespace()
        assert (
            _poll(
                lambda: memory_manager_without_lm.get_all_memories(
                    tenant_id="test", agent_name=namespace
                ),
                lambda rows: rows == [],
            )
            == []
        )

        try:
            result = await _distill_strategies(
                tenant_id=memory_manager_without_lm.tenant_id,
                trigger_df=trigger_df,
                system_config=SystemConfig(
                    backend_url="http://localhost",
                    backend_port=vespa_instance["http_port"],
                    inference_service_urls={"vllm_omni_embed": text_embedder_url},
                ),
                llm_endpoint=LLMEndpointConfig(
                    model="openai/unused",
                    api_base=f"http://127.0.0.1:{dead_port}/v1",
                ),
                config_manager=None,
                schemas_dir=SCHEMAS_DIR,
            )

            assert result == {
                "strategy_distillation": {
                    "status": "success",
                    "strategies_distilled": 2,
                }
            }
            stored = _poll(
                lambda: memory_manager_without_lm.get_all_memories(
                    tenant_id="test", agent_name=namespace
                ),
                lambda rows: {row["memory"] for row in rows} == expected,
            )
            assert {row["memory"] for row in stored} == expected
        finally:
            clear_namespace()


def _trigger_rows(agent_type: str) -> list:
    """Five requests scored high and five scored low for ``agent_type``."""
    return [
        {
            "agent": agent_type,
            "category": category,
            "query": query.format(n=n),
            "score": score,
            "output": "{}",
        }
        for category, query, score in (
            ("high_scoring", "find the red car {n}", 0.9),
            ("low_scoring", "when did launch {n} happen", 0.1),
        )
        for n in range(5)
    ]


def _distilled_memories(agent_type: str, agent_name: str) -> list:
    """The three memories pattern extraction distils from ``_trigger_rows``,
    with the confidence and row count each is read back with."""
    prefix = f"I prefer the following approach for {agent_name}: "
    return [
        (
            f"{prefix}High-scoring {agent_type} queries average 0.90 while "
            "low-scoring average 0.10. Focus on improving queries similar to the "
            f"low-scoring patterns. I use this when Processing {agent_type} "
            "requests.",
            "(confidence: 0.20, from 10 traces, org-level)",
        ),
        (
            f"{prefix}Temporal queries (when, before, after) consistently score "
            "poorly (0% above threshold). Consider alternative search strategy or "
            "profile for these query types. I use this when Query contains "
            "temporal keywords.",
            "(confidence: 0.25, from 5 traces, org-level)",
        ),
        (
            f"{prefix}Object queries (what, show, find) perform well with current "
            f"{agent_type} configuration (100% score above threshold). I use this "
            "when Query contains object keywords.",
            "(confidence: 0.25, from 5 traces, org-level)",
        ),
    ]


def _held(memory_manager, agent_name: str) -> list:
    """Memories the org holds in ``agent_name``'s strategy namespace, sorted."""
    return sorted(
        row["memory"]
        for row in memory_manager.get_all_memories(
            tenant_id="test", agent_name=strategy_namespace(agent_name)
        )
    )


def _hold_nothing(memory_manager, *agent_names: str) -> None:
    """Empty the org's strategy namespaces of ``agent_names``."""
    for agent_name in agent_names:
        namespace = strategy_namespace(agent_name)
        for row in memory_manager.get_all_memories(
            tenant_id="test", agent_name=namespace
        ):
            memory_manager.delete_memory(
                memory_id=row["id"], tenant_id="test", agent_name=namespace
            )
    for agent_name in agent_names:
        emptied = _poll(
            lambda: _held(memory_manager, agent_name), lambda rows: not rows
        )
        assert emptied == []


def _stored_trigger_frame(phoenix_container, agent_type: str):
    """``_trigger_rows`` stored as a trigger dataset in Phoenix and read back
    the way a triggered run reads it."""
    import pandas as pd
    from phoenix.client import Client

    from cogniverse_runtime.optimization_cli import _trigger_frame

    client = Client(base_url=phoenix_container["http_endpoint"])
    name = f"optimization-trigger-{agent_type}-{int(time.time() * 1000)}"
    client.datasets.create_dataset(
        name=name,
        dataframe=pd.DataFrame(_trigger_rows(agent_type)),
        input_keys=["agent", "category", "query"],
        output_keys=["score", "output"],
    )
    return _trigger_frame(client, name)


async def _distil_as_a_triggered_run(
    memory_manager, vespa_instance, text_embedder_url, trigger_df
) -> dict:
    """The strategy distillation of a triggered run on the test store; its
    model endpoint is a closed port, so only pattern extraction distils."""
    import socket

    from cogniverse_foundation.config.unified_config import (
        LLMEndpointConfig,
        SystemConfig,
    )
    from cogniverse_runtime.optimization_cli import _distill_strategies

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        dead_port = s.getsockname()[1]
    return await _distill_strategies(
        tenant_id=memory_manager.tenant_id,
        trigger_df=trigger_df,
        system_config=SystemConfig(
            backend_url="http://localhost",
            backend_port=vespa_instance["http_port"],
            inference_service_urls={"vllm_omni_embed": text_embedder_url},
        ),
        llm_endpoint=LLMEndpointConfig(
            model="openai/unused", api_base=f"http://127.0.0.1:{dead_port}/v1"
        ),
        config_manager=None,
        schemas_dir=SCHEMAS_DIR,
    )


def _strategy_lines(read) -> list:
    """The strategies of one ``get_strategies`` read, sorted; the heading is
    the first line."""
    if read is None:
        return []
    heading, *lines = read.split("\n")
    assert heading == "## Learned Strategies"
    return sorted(lines)


@pytest.mark.integration
class TestADistilledStrategyReachesTheAgentThatServesItsType:
    """A triggered run distils strategies from the trigger rows of a scored
    agent type; the agent that serves the type reads them into its prompt."""

    @pytest.mark.asyncio
    async def test_the_serving_agent_reads_what_its_types_rows_distilled(
        self,
        memory_manager_without_lm,
        vespa_instance,
        text_embedder_url,
        phoenix_container,
        dispatcher,
    ):
        from cogniverse_agents.query_enhancement_agent import (
            QueryEnhancementAgent,
            QueryEnhancementDeps,
        )
        from cogniverse_evaluation.evaluators.agent_evaluators import serving_agent

        agent_type = "query_enhancement"
        agent_name = serving_agent(agent_type)
        assert agent_name == "query_enhancement_agent"
        _hold_nothing(memory_manager_without_lm, agent_name, agent_type)
        distilled = _distilled_memories(agent_type, agent_name)
        expected_lines = sorted(
            f"- {memory} {read_with}" for memory, read_with in distilled
        )
        query = "find the red car"

        try:
            result = await _distil_as_a_triggered_run(
                memory_manager_without_lm,
                vespa_instance,
                text_embedder_url,
                _stored_trigger_frame(phoenix_container, agent_type),
            )
            agent = await dispatcher._build_generic_agent(
                agent_name, "test:unit", QueryEnhancementAgent, QueryEnhancementDeps
            )
            read = _poll(
                lambda: _strategy_lines(agent.get_strategies(query, top_k=5)),
                lambda lines: lines == expected_lines,
            )
            prompt = await agent.inject_context_into_prompt_async(query, query)

            assert {
                "result": result,
                "held for the serving agent": _held(
                    memory_manager_without_lm, agent_name
                ),
                "held under the type's own name": _held(
                    memory_manager_without_lm, agent_type
                ),
                "read by the serving agent": read,
            } == {
                "result": {
                    "strategy_distillation": {
                        "status": "success",
                        "strategies_distilled": 3,
                    }
                },
                "held for the serving agent": sorted(memory for memory, _ in distilled),
                "held under the type's own name": [],
                "read by the serving agent": expected_lines,
            }
            opening = f"{query}\n\n## Learned Strategies\n"
            closing = f"\n\n## Current Query:\n{query}"
            assert prompt.startswith(opening) and prompt.endswith(closing)
            assert sorted(prompt[len(opening) : -len(closing)].split("\n")) == (
                expected_lines
            )
        finally:
            _hold_nothing(memory_manager_without_lm, agent_name, agent_type)

    @pytest.mark.asyncio
    async def test_the_writer_reads_none_of_the_strategies_held_for_it(
        self,
        memory_manager_without_lm,
        vespa_instance,
        text_embedder_url,
        phoenix_container,
        dispatcher,
    ):
        """Rows of additions distil into the writer's namespace, where a
        reader bound to the writer's name finds them; the writer, whose calls
        replay from their spans, reads none."""
        from cogniverse_agents.cited_answer_agent import (
            CitedAnswerAgent,
            CitedAnswerDeps,
        )
        from cogniverse_evaluation.evaluators.agent_evaluators import serving_agent

        agent_type = "answer_addition"
        agent_name = serving_agent(agent_type)
        assert agent_name == "cited_answer_agent"
        _hold_nothing(memory_manager_without_lm, agent_name, agent_type)
        distilled = _distilled_memories(agent_type, agent_name)
        expected_lines = sorted(
            f"- {memory} {read_with}" for memory, read_with in distilled
        )
        query = "find the red car"

        try:
            await _distil_as_a_triggered_run(
                memory_manager_without_lm,
                vespa_instance,
                text_embedder_url,
                _stored_trigger_frame(phoenix_container, agent_type),
            )
            reader = _MemoryProxy()
            dispatcher._init_agent_memory(reader, agent_name, "test:unit")
            writer = await dispatcher._build_generic_agent(
                agent_name, "test:unit", CitedAnswerAgent, CitedAnswerDeps
            )
            read = _poll(
                lambda: _strategy_lines(reader.get_strategies(query, top_k=5)),
                lambda lines: lines == expected_lines,
            )

            assert read == expected_lines
            assert writer.is_memory_enabled() is True
            assert writer.get_strategies(query, top_k=5) is None
        finally:
            _hold_nothing(memory_manager_without_lm, agent_name, agent_type)

    @pytest.mark.asyncio
    async def test_a_store_that_fails_mid_distillation_fails_the_run_and_keeps_nothing(
        self,
        memory_manager_without_lm,
        vespa_instance,
        text_embedder_url,
        phoenix_container,
        monkeypatch,
    ):
        """The store takes the first strategy and refuses the second: the run
        fails naming the strategy, and the first, seen stored before the
        refusal, is withdrawn."""
        from cogniverse_runtime.optimization_cli import _run_failed

        agent_type, agent_name = "profile_selection", "profile_selection_agent"
        _hold_nothing(memory_manager_without_lm, agent_name)
        first = _distilled_memories(agent_type, agent_name)[0][0]
        add = memory_manager_without_lm.add_memory
        seen_before_the_refusal = []

        def refuse_the_second(**kwargs):
            if kwargs["content"] == first:
                return add(**kwargs)
            seen_before_the_refusal.append(
                _poll(
                    lambda: _held(memory_manager_without_lm, agent_name),
                    lambda rows: rows == [first],
                )
            )
            raise ConnectionError("store unreachable")

        monkeypatch.setattr(memory_manager_without_lm, "add_memory", refuse_the_second)
        try:
            result = await _distil_as_a_triggered_run(
                memory_manager_without_lm,
                vespa_instance,
                text_embedder_url,
                _stored_trigger_frame(phoenix_container, agent_type),
            )

            assert result == {
                "strategy_distillation": {
                    "status": "failed",
                    "error": (
                        "StrategyStoreError: storing strategy 2 of 3 for "
                        "profile_selection_agent failed: ConnectionError: store "
                        "unreachable; withdrew the 1 stored before it"
                    ),
                }
            }
            assert _run_failed(result) is True
            assert seen_before_the_refusal == [[first]]
            kept = _poll(
                lambda: _held(memory_manager_without_lm, agent_name),
                lambda rows: not rows,
            )
            assert kept == []
        finally:
            monkeypatch.undo()
            _hold_nothing(memory_manager_without_lm, agent_name)
