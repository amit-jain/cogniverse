"""Unit tests for StrategyLearner — pattern extraction, LLM distillation, dedup."""

from unittest.mock import MagicMock

import pandas as pd
import pytest

from cogniverse_agents.optimizer.strategy_learner import (
    Strategy,
    StrategyLearner,
    _text_overlap,
)

pytestmark = [pytest.mark.unit, pytest.mark.ci_fast]


@pytest.fixture
def mock_memory_manager():
    """Mock Mem0MemoryManager for testing."""
    mm = MagicMock()
    mm.memory = MagicMock()  # Non-None = initialized
    mm.add_memory.return_value = "mem_123"
    mm.search_memory.return_value = []  # retrieval path (get_strategies_for_agent)
    mm.get_all_memories.return_value = []  # dedup read: no existing strategies
    return mm


@pytest.fixture
def learner(mock_memory_manager):
    """StrategyLearner with mock memory and no LLM."""
    return StrategyLearner(
        memory_manager=mock_memory_manager,
        tenant_id="acme:alice",
    )


@pytest.fixture
def trigger_df():
    """Sample trigger dataset DataFrame."""
    return pd.DataFrame(
        [
            {
                "agent": "search",
                "category": "high_scoring",
                "query": "man lifting weights",
                "score": 0.95,
                "output": '{"results": [{"video_id": "v1"}]}',
            },
            {
                "agent": "search",
                "category": "high_scoring",
                "query": "person running outdoors",
                "score": 0.88,
                "output": '{"results": [{"video_id": "v2"}, {"video_id": "v3"}]}',
            },
            {
                "agent": "search",
                "category": "high_scoring",
                "query": "what is the dog doing",
                "score": 0.82,
                "output": '{"results": [{"video_id": "v4"}]}',
            },
            {
                "agent": "search",
                "category": "high_scoring",
                "query": "show me the red car",
                "score": 0.90,
                "output": '{"results": [{"video_id": "v5"}]}',
            },
            {
                "agent": "search",
                "category": "high_scoring",
                "query": "find the building",
                "score": 0.85,
                "output": '{"results": [{"video_id": "v6"}]}',
            },
            {
                "agent": "search",
                "category": "low_scoring",
                "query": "when did the event happen after the explosion",
                "score": 0.15,
                "output": '{"results": []}',
            },
            {
                "agent": "search",
                "category": "low_scoring",
                "query": "timeline of events before the crash",
                "score": 0.10,
                "output": '{"results": []}',
            },
            {
                "agent": "search",
                "category": "low_scoring",
                "query": "sequence during the performance",
                "score": 0.20,
                "output": '{"results": []}',
            },
            {
                "agent": "search",
                "category": "low_scoring",
                "query": "what happened after the goal",
                "score": 0.18,
                "output": '{"results": []}',
            },
            {
                "agent": "search",
                "category": "low_scoring",
                "query": "before the sunrise scene",
                "score": 0.12,
                "output": '{"results": []}',
            },
            {
                "agent": "summary",
                "category": "low_scoring",
                "query": "summarize the lecture",
                "score": 0.25,
                "output": "{}",
            },
            {
                "agent": "summary",
                "category": "high_scoring",
                "query": "brief overview of tutorial",
                "score": 0.80,
                "output": "{}",
            },
        ]
    )


class TestTenantParsing:
    def test_org_extracted_from_tenant_id(self):
        mm = MagicMock()
        mm.memory = MagicMock()
        learner = StrategyLearner(memory_manager=mm, tenant_id="acme:alice")
        assert learner.org_id == "acme"
        assert learner.tenant_id == "acme:alice"

    def test_simple_tenant_id(self):
        """Simple (no colon) tenant_id sets org_id to the same value."""
        mm = MagicMock()
        mm.memory = MagicMock()
        learner = StrategyLearner(memory_manager=mm, tenant_id="simpleorg")
        assert learner.org_id == "simpleorg"

    def test_explicit_org_id(self):
        mm = MagicMock()
        mm.memory = MagicMock()
        learner = StrategyLearner(memory_manager=mm, tenant_id="alice", org_id="acme")
        assert learner.org_id == "acme"


class TestPatternExtraction:
    def test_extracts_quality_assessment_strategy(self, learner, trigger_df):
        strategies = learner._extract_patterns(trigger_df)

        search_strategies = [s for s in strategies if s.agent == "search"]
        assert len(search_strategies) >= 1

        # Should have at least the overall quality assessment
        quality = [s for s in search_strategies if "High-scoring" in s.text]
        assert len(quality) >= 1
        assert quality[0].level == "org"
        assert quality[0].source == "pattern_extraction"

    def test_extracts_keyword_patterns(self, learner, trigger_df):
        strategies = learner._extract_patterns(trigger_df)

        # Temporal keywords (when, before, after, during, timeline, sequence)
        # should be identified as low-scoring pattern
        temporal = [s for s in strategies if "temporal" in s.text.lower()]
        if temporal:
            assert (
                "poorly" in temporal[0].text.lower()
                or "low" in temporal[0].applies_when.lower()
            )

    def test_skips_agents_with_few_traces(self, learner):
        small_df = pd.DataFrame(
            [
                {
                    "agent": "report",
                    "category": "low_scoring",
                    "query": "q1",
                    "score": 0.1,
                    "output": "{}",
                },
                {
                    "agent": "report",
                    "category": "high_scoring",
                    "query": "q2",
                    "score": 0.9,
                    "output": "{}",
                },
            ]
        )
        strategies = learner._extract_patterns(small_df)
        report_strategies = [s for s in strategies if s.agent == "report"]
        assert len(report_strategies) == 0  # Below MIN_TRACES_FOR_PATTERN

    def test_output_pattern_extraction_for_search(self, learner, trigger_df):
        strategies = learner._extract_patterns(trigger_df)
        result_count = [s for s in strategies if "results return" in s.text.lower()]
        if result_count:
            assert "search" == result_count[0].agent

    def test_non_numeric_scores_dropped_from_quality_averages(self, learner):
        """A junk score row is dropped; the averages come from the numeric rows."""
        df = pd.DataFrame(
            [
                {
                    "agent": "search",
                    "category": "high_scoring",
                    "query": "q one",
                    "score": 0.9,
                    "output": "{}",
                },
                {
                    "agent": "search",
                    "category": "high_scoring",
                    "query": "q two",
                    "score": 0.8,
                    "output": "{}",
                },
                {
                    "agent": "search",
                    "category": "high_scoring",
                    "query": "q three",
                    "score": "corrupt",
                    "output": "{}",
                },
                {
                    "agent": "search",
                    "category": "low_scoring",
                    "query": "q four",
                    "score": 0.2,
                    "output": "{}",
                },
                {
                    "agent": "search",
                    "category": "low_scoring",
                    "query": "q five",
                    "score": 0.2,
                    "output": "{}",
                },
                {
                    "agent": "search",
                    "category": "low_scoring",
                    "query": "q six",
                    "score": None,
                    "output": "{}",
                },
            ]
        )

        strategies = learner._extract_patterns(df)

        quality = [s for s in strategies if s.text.startswith("High-scoring")]
        assert len(quality) == 1
        assert quality[0].text == (
            "High-scoring search queries average 0.85 while low-scoring "
            "average 0.20. Focus on improving queries similar to the "
            "low-scoring patterns."
        )
        assert quality[0].agent == "search"
        assert quality[0].trace_count == 6
        assert quality[0].confidence == 6 / 50

    def test_all_junk_scores_in_category_skip_quality_strategy(self, learner):
        """When one category has no numeric scores, no quality strategy emits."""
        df = pd.DataFrame(
            [
                {
                    "agent": "search",
                    "category": "high_scoring",
                    "query": f"q{i}",
                    "score": "corrupt",
                    "output": "{}",
                }
                for i in range(3)
            ]
            + [
                {
                    "agent": "search",
                    "category": "low_scoring",
                    "query": f"q{i + 3}",
                    "score": 0.2,
                    "output": "{}",
                }
                for i in range(3)
            ]
        )

        strategies = learner._extract_patterns(df)
        assert [s for s in strategies if s.text.startswith("High-scoring")] == []


class TestStrategyDataclass:
    def test_to_memory_content(self):
        s = Strategy(
            text="Use chunk search for temporal queries",
            applies_when="Query contains temporal keywords",
            agent="search",
            level="org",
            confidence=0.85,
            source="pattern_extraction",
            tenant_id="acme",
            trace_count=20,
        )
        content = s.to_memory_content()
        assert "I prefer" in content
        assert "Use chunk search" in content
        assert "I use this when" in content

    def test_to_metadata(self):
        s = Strategy(
            text="test",
            applies_when="always",
            agent="search",
            level="user",
            confidence=0.9,
            source="llm_distillation",
            tenant_id="alice",
            trace_count=10,
        )
        meta = s.to_metadata()
        assert meta["type"] == "strategy"
        assert meta["level"] == "user"
        assert meta["agent"] == "search"
        assert meta["confidence"] == 0.9
        assert meta["source"] == "llm_distillation"


class TestDeduplication:
    def test_stores_when_no_duplicates(self, learner, mock_memory_manager):
        strategy = Strategy(
            text="New unique strategy",
            applies_when="always",
            agent="search",
            level="org",
            confidence=0.8,
            source="pattern_extraction",
            tenant_id="acme",
            trace_count=10,
        )
        stored = learner._store_strategy(strategy)
        assert stored is True
        mock_memory_manager.add_memory.assert_called_once()

    def test_bumps_confirmation_when_duplicate_exists(
        self, learner, mock_memory_manager
    ):
        # Simulate existing strategy with high overlap and confirmation_count=1
        mock_memory_manager.get_all_memories.return_value = [
            {
                "id": "mem_existing",
                "memory": "I prefer the following approach for search: New unique strategy here I use this when always.",
                "metadata": {
                    "type": "strategy",
                    "confirmation_count": 1,
                    "trace_count": 5,
                    "confidence": 0.7,
                },
            }
        ]
        strategy = Strategy(
            text="New unique strategy here",  # Nearly identical
            applies_when="always",
            agent="search",
            level="org",
            confidence=0.8,
            source="pattern_extraction",
            tenant_id="acme",
            trace_count=10,
        )
        stored = learner._store_strategy(strategy)
        # Production contract: dedup hit replaces the existing record with a
        # bumped copy (delete-and-readd). Returns True; add_memory is called
        # exactly once with confirmation_count = prior + 1 = 2.
        assert stored is True
        mock_memory_manager.delete_memory.assert_called_once()
        mock_memory_manager.add_memory.assert_called_once()
        readd_meta = mock_memory_manager.add_memory.call_args.kwargs["metadata"]
        assert readd_meta["confirmation_count"] == 2, readd_meta
        # trace_count accumulates: prior 5 + new 10 = 15
        assert readd_meta["trace_count"] == 15, readd_meta
        # confidence takes the max of the two
        assert readd_meta["confidence"] == 0.8, readd_meta

    def test_outage_during_dedup_read_raises(self, learner, mock_memory_manager):
        """A backend outage on the dedup read raises; nothing is written, and
        the failure is not reported as the duplicate-not-stored ``False``."""
        mock_memory_manager.get_all_memories.side_effect = RuntimeError(
            "vespa unreachable"
        )
        strategy = Strategy(
            text="Strategy learned during an outage",
            applies_when="always",
            agent="search",
            level="org",
            confidence=0.8,
            source="pattern_extraction",
            tenant_id="acme",
            trace_count=10,
        )
        with pytest.raises(RuntimeError) as exc_info:
            learner._store_strategy(strategy)
        assert str(exc_info.value) == "vespa unreachable"
        mock_memory_manager.get_all_memories.assert_called_once_with(
            tenant_id="acme", agent_name="_strategy_store_search"
        )
        mock_memory_manager.add_memory.assert_not_called()

    def test_text_overlap_identical(self):
        assert _text_overlap("hello world foo", "hello world foo") == 1.0

    def test_text_overlap_disjoint(self):
        assert _text_overlap("hello world", "foo bar") == 0.0

    def test_text_overlap_partial(self):
        overlap = _text_overlap("hello world foo", "hello world bar")
        assert 0.3 < overlap < 0.8


class TestStrategyRetrieval:
    def test_retrieves_user_and_org_strategies(self, mock_memory_manager):
        mock_memory_manager.search_memory.side_effect = [
            # User-level results
            [
                {"memory": "User prefers detailed results", "score": 0.8},
            ],
            # Org-level results
            [
                {"memory": "ColPali works best for object queries", "score": 0.9},
            ],
        ]

        learner = StrategyLearner(
            memory_manager=mock_memory_manager,
            tenant_id="acme:alice",
        )
        strategies = learner.get_strategies_for_agent("find the car", "search")

        # Production contract: user + org results are merged then re-ranked
        # by adjusted score (rank_strategies_with_decay). Org wins here
        # because its score (0.9) > user's score (0.8); level is metadata
        # for downstream display, not the ordering key.
        assert len(strategies) == 2
        assert {s["_level"] for s in strategies} == {"user", "org"}
        assert strategies[0]["_level"] == "org"
        assert strategies[1]["_level"] == "user"

    def test_results_without_metadata_pass_filter(self, mock_memory_manager):
        """Backward compat: items stored without metadata.agent (e.g. legacy
        rows from before) should still flow through. The filter
        treats missing ``agent`` as a wildcard so existing data isn't lost."""
        mock_memory_manager.search_memory.side_effect = [
            [
                {"memory": "strategy without metadata", "score": 0.8},
                {"memory": "another strategy", "score": 0.7},
            ],
            [],
        ]

        learner = StrategyLearner(
            memory_manager=mock_memory_manager, tenant_id="acme:alice"
        )
        strategies = learner.get_strategies_for_agent("query", "search_agent")

        assert len(strategies) == 2

    def test_respects_top_k(self, mock_memory_manager):
        mock_memory_manager.search_memory.side_effect = [
            [{"memory": f"strategy {i}", "score": 0.8} for i in range(10)],
            [],
        ]

        learner = StrategyLearner(
            memory_manager=mock_memory_manager, tenant_id="acme:alice"
        )
        strategies = learner.get_strategies_for_agent("query", "search", top_k=3)
        assert len(strategies) == 3

    def test_filters_strategies_by_agent_metadata(self, mock_memory_manager):
        """strategies tagged for one agent must NOT leak to
        another agent's queries. Isolation is enforced by using agent-specific
        Mem0 namespaces (_strategy_store_{agent_name}) so the vector store
        itself separates strategies at query time — not post-fetch Python.

        The mock simulates Vespa returning only search_agent strategies
        because the query namespace is _strategy_store_search_agent."""
        mock_memory_manager.search_memory.side_effect = [
            [
                {
                    "memory": "Use chunked retrieval for temporal queries",
                    "metadata": {"agent": "search_agent", "type": "strategy"},
                    "score": 0.9,
                },
            ],
            [],  # org-level returns nothing
        ]

        learner = StrategyLearner(
            memory_manager=mock_memory_manager, tenant_id="acme:alice"
        )

        search_strategies = learner.get_strategies_for_agent("query", "search_agent")

        # Verify the lookup used the agent-specific namespace — not the
        # shared STRATEGY_AGENT_NAME — so the vector store does the isolation.
        first_call_kwargs = mock_memory_manager.search_memory.call_args_list[0]
        actual_namespace = first_call_kwargs.kwargs.get(
            "agent_name",
            first_call_kwargs.args[2] if len(first_call_kwargs.args) > 2 else None,
        )
        assert actual_namespace == "_strategy_store_search_agent", (
            f"Expected namespace '_strategy_store_search_agent', got '{actual_namespace}'. "
            f"Fix #6 must use namespace-based isolation, not Python post-filtering."
        )
        assert len(search_strategies) == 1

    @staticmethod
    def _namespace_searches(results_by_call):
        """search_memory stand-in answering per (tenant, namespace)."""
        calls = []

        def search(query, tenant_id, agent_name, top_k):
            calls.append((query, tenant_id, agent_name, top_k))
            outcome = results_by_call[(tenant_id, agent_name)]
            if isinstance(outcome, Exception):
                raise outcome
            return [dict(r) for r in outcome]

        return search, calls

    @pytest.mark.parametrize("wildcard", ["*", None])
    def test_wildcard_searches_each_configured_agent_and_merges_by_score(
        self, mock_memory_manager, wildcard
    ):
        config_manager = MagicMock()
        config_manager.list_agent_names.return_value = [
            "search_agent",
            "summarizer_agent",
        ]
        search, calls = self._namespace_searches(
            {
                ("acme:alice", "_strategy_store_search_agent"): [
                    {"memory": "search user", "score": 0.6},
                ],
                ("acme", "_strategy_store_search_agent"): [
                    {"memory": "search org", "score": 0.95},
                ],
                ("acme:alice", "_strategy_store_summarizer_agent"): [
                    {"memory": "summary user", "score": 0.8},
                    {"memory": "summary user low", "score": 0.1},
                ],
                ("acme", "_strategy_store_summarizer_agent"): [],
            }
        )
        mock_memory_manager.search_memory.side_effect = search
        learner = StrategyLearner(
            memory_manager=mock_memory_manager,
            tenant_id="acme:alice",
            config_manager=config_manager,
        )

        strategies = learner.get_strategies_for_agent("query", wildcard, top_k=3)

        assert [(s["memory"], s["_level"]) for s in strategies] == [
            ("search org", "org"),
            ("summary user", "user"),
            ("search user", "user"),
        ]
        config_manager.list_agent_names.assert_called_once_with("acme:alice")
        assert calls == [
            ("strategy for query", "acme:alice", "_strategy_store_search_agent", 3),
            ("strategy for query", "acme", "_strategy_store_search_agent", 3),
            (
                "strategy for query",
                "acme:alice",
                "_strategy_store_summarizer_agent",
                3,
            ),
            ("strategy for query", "acme", "_strategy_store_summarizer_agent", 3),
        ]

    def test_wildcard_raises_when_any_namespace_read_fails(self, mock_memory_manager):
        config_manager = MagicMock()
        config_manager.list_agent_names.return_value = [
            "search_agent",
            "summarizer_agent",
        ]
        search, calls = self._namespace_searches(
            {
                ("acme:alice", "_strategy_store_search_agent"): [
                    {"memory": "search user", "score": 0.6},
                ],
                ("acme", "_strategy_store_search_agent"): [],
                ("acme:alice", "_strategy_store_summarizer_agent"): ConnectionError(
                    "vespa unreachable"
                ),
                ("acme", "_strategy_store_summarizer_agent"): [],
            }
        )
        mock_memory_manager.search_memory.side_effect = search
        learner = StrategyLearner(
            memory_manager=mock_memory_manager,
            tenant_id="acme:alice",
            config_manager=config_manager,
        )

        with pytest.raises(ConnectionError) as exc_info:
            learner.get_strategies_for_agent("query", "*")

        assert str(exc_info.value) == "vespa unreachable"
        assert [c[1:3] for c in calls] == [
            ("acme:alice", "_strategy_store_search_agent"),
            ("acme", "_strategy_store_search_agent"),
            ("acme:alice", "_strategy_store_summarizer_agent"),
        ]

    def test_wildcard_without_config_manager_raises(self, mock_memory_manager):
        learner = StrategyLearner(
            memory_manager=mock_memory_manager, tenant_id="acme:alice"
        )

        with pytest.raises(ValueError) as exc_info:
            learner.get_strategies_for_agent("query", None)

        assert str(exc_info.value) == (
            "A wildcard strategy lookup reads the tenant's agent names from its "
            "agent configs and needs a config_manager"
        )
        mock_memory_manager.search_memory.assert_not_called()


class TestFormatStrategies:
    def test_formats_with_confidence_and_trace_count(self):
        strategies = [
            {
                "memory": "I prefer the following approach for search: Use chunk search for temporal queries | Applies when: temporal keywords",
                "metadata": {"confidence": 0.87, "trace_count": 23, "level": "org"},
                "_level": "org",
            },
        ]
        output = StrategyLearner.format_strategies_for_context(strategies)
        assert "## Learned Strategies" in output
        assert "chunk search" in output
        assert "0.87" in output
        assert "23 traces" in output
        assert "org-level" in output

    def test_returns_empty_string_for_no_strategies(self):
        assert StrategyLearner.format_strategies_for_context([]) == ""


class TestLearnFromTriggerDataset:
    @pytest.mark.asyncio
    async def test_full_pipeline_without_llm(self, learner, trigger_df):
        strategies = await learner.learn_from_trigger_dataset(trigger_df)
        assert len(strategies) >= 1
        assert all(isinstance(s, Strategy) for s in strategies)
        assert all(s.source == "pattern_extraction" for s in strategies)


class TestStrategyRetrievalFaultContract:
    """A memory outage must propagate from get_strategies_for_agent - the
    debug-level swallow returned [] ("this agent has learned nothing") on an
    outage, and an org-read failure alone returned a half-populated list
    indistinguishable from a tenant with no org trunk."""

    def test_user_read_outage_propagates(self, learner, mock_memory_manager):
        mock_memory_manager.search_memory.side_effect = RuntimeError(
            "Vespa query failed: connection refused"
        )

        with pytest.raises(RuntimeError, match="connection refused"):
            learner.get_strategies_for_agent("robots", "search_agent")

    def test_org_read_outage_propagates(self, mock_memory_manager):
        learner = StrategyLearner(
            memory_manager=mock_memory_manager,
            tenant_id="acme:alice",
        )
        assert learner.org_id != learner.tenant_id
        mock_memory_manager.search_memory.side_effect = [
            [{"memory": "user strategy", "score": 0.9, "metadata": {}}],
            RuntimeError("Vespa query failed: connection refused"),
        ]

        with pytest.raises(RuntimeError, match="connection refused"):
            learner.get_strategies_for_agent("robots", "search_agent")
