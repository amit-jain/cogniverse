"""Unit tests for QualityMonitor — dual evaluation + threshold + trigger packaging."""

import asyncio
import hashlib
import json
import logging
from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest

from cogniverse_runtime.quality_monitor import (
    GOLDEN_SEARCHES_IN_FLIGHT,
    AgentEvalResult,
    AgentType,
    GoldenEvalResult,
    LiveEvalResult,
    OptimizationTrigger,
    QualityMonitor,
    QualityThresholds,
    SearchProfileNotSelectedError,
    Verdict,
)
from tests.evaluation.fakes import (
    FailingDatasetStore,
    InMemoryDatasetStore,
    StubArtifactManager,
    StubTelemetryProvider,
)
from tests.utils.memory_store import InMemoryConfigStore

pytestmark = pytest.mark.unit

# canonical_tenant_id("test_tenant") — the form every derived name uses
CANON = "test_tenant:test_tenant"

# The chart's shared optimization WorkflowTemplate. A submitted Workflow
# references it and carries no container spec of its own.
TEMPLATE = "cogniverse-optimization-runner"


GOLDEN_ROWS = [
    {
        "query": "man lifting barbell",
        "expected_videos": ["v_-HpCLXdtcas"],
        "ground_truth": "Man lifting a barbell",
        "query_type": "answer_phrase",
        "source": "test",
        "modality": "video",
        "set": "clips",
    },
    {
        "query": "dog playing in park",
        "expected_videos": ["v_dog123"],
        "ground_truth": "Dog playing fetch in a park",
        "query_type": "question",
        "source": "test",
        "modality": "video",
        "set": "clips",
    },
]


LIVE_SET = {"modality": "video", "set": "live"}


@pytest.fixture
def golden_dataset(monkeypatch):
    """The tenant's golden set, as the artifact blob the monitor loads."""
    stub_manager = StubArtifactManager(raw=json.dumps(GOLDEN_ROWS))
    monkeypatch.setattr(
        "cogniverse_agents.optimizer.artifact_manager.ArtifactManager",
        lambda *args, **kwargs: stub_manager,
    )
    return stub_manager


@pytest.fixture
def monitor(golden_dataset):
    """Create a QualityMonitor instance for testing.

    The dataset store is an in-memory fake so baseline reads see a genuine
    empty store (first run) instead of reaching for a real Phoenix; the
    config store holds no trigger holds.
    """
    m = QualityMonitor(
        tenant_id="test_tenant",
        search_profiles={"video": "video_embeddinggemma2_sv_chunk_30s"},
        runtime_url="http://localhost:28000",
        phoenix_http_endpoint="http://localhost:6006",
        llm_base_url="http://cogniverse-vllm-llm-student:8000",
        llm_model="qwen3:4b",
        golden_dataset_path="unused-by-the-monitor",
        argo_api_url="http://localhost:2746",
        argo_namespace="test-ns",
        workflow_template=TEMPLATE,
        trigger_hold_store=InMemoryConfigStore(),
    )
    m._dataset_store = InMemoryDatasetStore()
    return m


def _hashed_row(title: str) -> dict:
    """A /search result row as a content-hash tenant returns it."""
    return {
        "document_id": f"{hashlib.sha256(title.encode()).hexdigest()}_seg_0",
        "source_id": hashlib.sha256(title.encode()).hexdigest(),
        "source_title": title,
        "score": 0.9,
    }


class TestSpanEvaluatorEndpoint:
    def test_span_evaluator_uses_monitor_phoenix_endpoint(self, golden_dataset):
        """The live-traffic span evaluator must query THIS monitor's Phoenix,
        not the provider default (localhost) — inside an Argo workflow pod
        the default endpoint is unreachable and every span query fails."""
        monitor = QualityMonitor(
            tenant_id="test_tenant",
            search_profiles={"video": "video_embeddinggemma2_sv_chunk_30s"},
            runtime_url="http://localhost:28000",
            phoenix_http_endpoint="http://cogniverse-phoenix:6006",
            llm_base_url="http://cogniverse-vllm-llm-student:8000",
            llm_model="qwen3:4b",
            golden_dataset_path=golden_dataset,
            argo_api_url="http://localhost:2746",
            argo_namespace="test-ns",
        )
        # The wiring under test is the CALL — the monitor must hand its
        # endpoint over to the provider factory.
        with patch(
            "cogniverse_evaluation.providers.get_evaluation_provider"
        ) as factory:
            monitor._make_span_evaluator()
        call = factory.call_args
        assert call.kwargs["tenant_id"] == CANON
        assert call.kwargs["config"]["http_endpoint"] == (
            "http://cogniverse-phoenix:6006"
        )
        # The project production agents actually WRITE spans to: the
        # tenant-only user-ops project. No "-runtime" suffix exists on any
        # span writer — reading a suffixed project scores zero live samples.
        assert call.kwargs["config"]["project_name"] == f"cogniverse-{CANON}"


class TestGoldenDatasetLoading:
    def test_load_golden_queries(self, monitor):
        assert monitor._load_golden_queries() == GOLDEN_ROWS

    def test_load_golden_queries_cached(self, monitor):
        first = monitor._load_golden_queries()
        second = monitor._load_golden_queries()
        assert first is second

    def test_load_golden_queries_missing_blob(self, monkeypatch):
        from cogniverse_agents.optimizer.golden_set_ground_truth import (
            GoldenSetGroundTruthMissingError,
        )

        monkeypatch.setattr(
            "cogniverse_agents.optimizer.artifact_manager.ArtifactManager",
            lambda *args, **kwargs: StubArtifactManager(raw=None),
        )
        m = QualityMonitor(
            tenant_id="test_tenant",
            search_profiles={"video": "video_embeddinggemma2_sv_chunk_30s"},
            runtime_url="http://localhost:28000",
            phoenix_http_endpoint="http://localhost:6006",
            llm_base_url="http://cogniverse-vllm-llm-student:8000",
            llm_model="qwen3:4b",
            golden_dataset_path="unused-by-the-monitor",
            argo_api_url="http://localhost:2746",
            argo_namespace="test-ns",
            telemetry_provider=StubTelemetryProvider(InMemoryDatasetStore()),
        )
        with pytest.raises(GoldenSetGroundTruthMissingError) as caught:
            m._load_golden_queries()
        assert str(caught.value) == (
            "golden_set_ground_truth is not configured for tenant test_tenant:test_tenant"
        )

    def test_golden_mrr_drop_triggers_optimize(self, monitor):
        # Prior baseline 0.6 carried on the result — drop is 33% > 10%.
        golden = GoldenEvalResult(
            timestamp=datetime.utcnow(),
            tenant_id="test_tenant",
            mean_mrr=0.4,
            mean_ndcg=0.5,
            mean_precision_at_5=0.3,
            query_count=10,
            baseline_mrr=0.6,
        )
        verdicts = monitor.check_thresholds(golden, None)
        assert verdicts[AgentType.SEARCH] == Verdict.OPTIMIZE

    def test_golden_no_drop_skips(self, monitor):
        # Baseline 0.6 carried on the result — drop is 3% < 10%.
        golden = GoldenEvalResult(
            timestamp=datetime.utcnow(),
            tenant_id="test_tenant",
            mean_mrr=0.58,
            mean_ndcg=0.6,
            mean_precision_at_5=0.5,
            query_count=10,
            baseline_mrr=0.6,
        )
        verdicts = monitor.check_thresholds(golden, None)
        assert verdicts[AgentType.SEARCH] == Verdict.SKIP

    def test_live_score_below_floor_triggers(self, monitor):
        live = LiveEvalResult(
            timestamp=datetime.utcnow(),
            tenant_id="test_tenant",
            agent_results={
                AgentType.SUMMARY: AgentEvalResult(
                    agent=AgentType.SUMMARY,
                    score=0.3,
                    baseline_score=0.7,
                    degradation_pct=0.57,
                    sample_count=15,
                ),
            },
        )
        verdicts = monitor.check_thresholds(None, live)
        assert verdicts[AgentType.SUMMARY] == Verdict.OPTIMIZE

    def test_insufficient_samples_skips(self, monitor):
        live = LiveEvalResult(
            timestamp=datetime.utcnow(),
            tenant_id="test_tenant",
            agent_results={
                AgentType.REPORT: AgentEvalResult(
                    agent=AgentType.REPORT,
                    score=0.1,
                    baseline_score=0.8,
                    degradation_pct=0.87,
                    sample_count=3,  # Below min_samples_for_verdict=10
                ),
            },
        )
        verdicts = monitor.check_thresholds(None, live)
        assert AgentType.REPORT not in verdicts

    def test_multiple_agents_independent_verdicts(self, monitor):
        live = LiveEvalResult(
            timestamp=datetime.utcnow(),
            tenant_id="test_tenant",
            agent_results={
                AgentType.SEARCH: AgentEvalResult(
                    agent=AgentType.SEARCH,
                    score=0.8,
                    baseline_score=0.8,
                    degradation_pct=0.0,
                    sample_count=20,
                ),
                AgentType.SUMMARY: AgentEvalResult(
                    agent=AgentType.SUMMARY,
                    score=0.3,
                    baseline_score=0.7,
                    degradation_pct=0.57,
                    sample_count=20,
                ),
            },
        )
        verdicts = monitor.check_thresholds(None, live)
        assert verdicts.get(AgentType.SEARCH) == Verdict.SKIP
        assert verdicts[AgentType.SUMMARY] == Verdict.OPTIMIZE


class TestTriggerBuilding:
    def test_build_trigger_packages_low_and_high_scoring(self, monitor):
        golden = GoldenEvalResult(
            timestamp=datetime.utcnow(),
            tenant_id="test_tenant",
            mean_mrr=0.3,
            mean_ndcg=0.4,
            mean_precision_at_5=0.2,
            query_count=10,
            low_scoring_queries=[{"query": "bad query", "mrr": 0.0}],
            high_scoring_queries=[{"query": "good query", "mrr": 1.0}],
        )
        live = LiveEvalResult(
            timestamp=datetime.utcnow(),
            tenant_id="test_tenant",
            agent_results={
                AgentType.SUMMARY: AgentEvalResult(
                    agent=AgentType.SUMMARY,
                    score=0.3,
                    baseline_score=0.7,
                    degradation_pct=0.57,
                    sample_count=20,
                    low_scoring_examples=[{"query": "bad summary", "score": 0.2}],
                    high_scoring_examples=[],
                ),
            },
        )

        trigger = monitor._build_trigger(
            [AgentType.SEARCH, AgentType.SUMMARY], golden, live
        )

        assert AgentType.SEARCH in trigger.agents_to_optimize
        assert AgentType.SUMMARY in trigger.agents_to_optimize
        assert len(trigger.low_scoring_examples[AgentType.SEARCH]) == 1
        assert len(trigger.high_scoring_examples[AgentType.SEARCH]) == 1
        assert len(trigger.low_scoring_examples[AgentType.SUMMARY]) == 1


class TestGoldenSetGrowth:
    @pytest.mark.asyncio
    async def test_grow_golden_set_adds_new_queries(self, monitor, golden_dataset):
        from cogniverse_agents.optimizer.golden_set_ground_truth import (
            GOLDEN_SET_GROUND_TRUTH_BLOB_KEY,
            GOLDEN_SET_GROUND_TRUTH_BLOB_KIND,
        )

        original = await monitor._load_golden_queries_async()
        assert original == GOLDEN_ROWS

        new_row = {
            "query": "cat sitting on couch",
            "expected_videos": ["v_cat456"],
            "ground_truth": "Cat on couch",
            "query_type": "live_traffic",
            "source": "quality_monitor",
            "modality": "video",
            "set": "live",
        }
        await monitor.grow_golden_set([new_row])

        expected_rows = GOLDEN_ROWS + [new_row]
        assert [
            {**call, "content": json.loads(call["content"])}
            for call in golden_dataset.save_calls
        ] == [
            {
                "kind": GOLDEN_SET_GROUND_TRUTH_BLOB_KIND,
                "key": GOLDEN_SET_GROUND_TRUTH_BLOB_KEY,
                "content": expected_rows,
                "consumed_example_ids": ["quality_monitor:golden_set_ground_truth"],
                "decision": "promote",
                "scored": False,
                "score": None,
                "base_score": None,
                "candidate_score": None,
                "metric_id": None,
            }
        ]
        assert golden_dataset.activate_calls == [
            (GOLDEN_SET_GROUND_TRUTH_BLOB_KIND, GOLDEN_SET_GROUND_TRUTH_BLOB_KEY, 1)
        ]
        assert monitor._golden_queries == expected_rows
        assert await monitor._load_golden_queries_async() == expected_rows

    @pytest.mark.asyncio
    async def test_grow_golden_set_skips_queries_without_ground_truth(
        self, monitor, golden_dataset
    ):
        """A query with no expected_videos can only ever score MRR 0 — adding
        it poisons the golden mean and spawns spurious optimization triggers.
        Such queries must never enter the golden set."""
        await monitor.grow_golden_set(
            [
                {"query": "unanswerable live query", "expected_videos": []},
                {"query": "also empty", "expected_videos": ""},
                {"query": "good one", "expected_videos": ["v9"], **LIVE_SET},
            ]
        )

        assert [json.loads(call["content"]) for call in golden_dataset.save_calls] == [
            GOLDEN_ROWS + [{"query": "good one", "expected_videos": ["v9"], **LIVE_SET}]
        ]

    @pytest.mark.asyncio
    async def test_grow_golden_set_failed_save_leaves_the_loaded_set_unchanged(
        self, monitor
    ):
        """A store failure mid-save must propagate, activate nothing, and leave
        the loaded golden set exactly as it was — never a half-grown set."""
        manager = StubArtifactManager(
            raw=json.dumps(GOLDEN_ROWS), save_exc=RuntimeError("store down")
        )
        monitor._artifact_manager = manager
        original = await monitor._load_golden_queries_async()
        assert original == GOLDEN_ROWS

        with pytest.raises(RuntimeError, match="store down"):
            await monitor.grow_golden_set(
                [{"query": "new q", "expected_videos": ["v1"], **LIVE_SET}]
            )

        assert manager.save_calls == []
        assert manager.activate_calls == []
        assert monitor._golden_queries == GOLDEN_ROWS
        assert await monitor._load_golden_queries_async() == GOLDEN_ROWS

    @pytest.mark.asyncio
    async def test_grow_golden_set_deduplicates(self, monitor, golden_dataset):
        # Try adding a query that already exists
        new_queries = [
            {
                "query": "man lifting barbell",  # Already exists
                "expected_videos": ["v_-HpCLXdtcas"],
                **LIVE_SET,
            },
        ]

        await monitor.grow_golden_set(new_queries)

        assert golden_dataset.save_calls == []
        assert golden_dataset.activate_calls == []
        assert await monitor._load_golden_queries_async() == GOLDEN_ROWS


class TestLLMJudgePrompts:
    def test_search_judge_prompt_includes_query_and_results(self, monitor):
        prompt = monitor._build_search_judge_prompt(
            "find videos of dogs",
            [
                {"video_id": "v_123", "score": 0.9},
                {"video_id": "v_456", "score": 0.7},
            ],
        )
        assert "find videos of dogs" in prompt
        assert "v_123" in prompt
        assert "Score: X/10" in prompt

    def test_summary_judge_prompt(self, monitor):
        prompt = monitor._build_summary_judge_prompt(
            "summarize machine learning", "ML is a field of AI..."
        )
        assert "summarize machine learning" in prompt
        assert "ML is a field of AI" in prompt

    def test_report_judge_prompt_truncates(self, monitor):
        long_report = "x" * 5000
        prompt = monitor._build_report_judge_prompt("query", long_report)
        assert len(prompt) < 5000  # Truncated to 2000 chars


class TestArgoSubmission:
    @pytest.mark.asyncio
    async def test_submit_optimization_creates_workflow(self, monitor):
        trigger = OptimizationTrigger(
            timestamp=datetime.utcnow(),
            tenant_id="test_tenant",
            agents_to_optimize=[AgentType.SEARCH, AgentType.SUMMARY],
            golden_eval=None,
            live_eval=None,
            low_scoring_examples={},
            high_scoring_examples={},
            misrouted_queries=[],
        )

        mock_response = MagicMock()
        mock_response.status_code = 201
        mock_response.json.return_value = {
            "metadata": {"name": "quality-triggered-optimization-test"}
        }

        mock_client = AsyncMock()
        mock_client.post = AsyncMock(return_value=mock_response)
        monitor._argo_client = mock_client

        await monitor.submit_optimization(trigger, trigger_dataset="opt-trigger-ds")

        mock_client.post.assert_called_once()
        call_args = mock_client.post.call_args
        assert "workflows/test-ns" in call_args[0][0]
        workflow = call_args[1]["json"]["workflow"]
        params = {
            p["name"]: p["value"] for p in workflow["spec"]["arguments"]["parameters"]
        }
        assert params["agents"] == "search,summary"
        assert params["tenant-id"] == CANON
        # The submitted workflow references EXACTLY the dataset that was
        # stored — never an independently re-derived name that may not exist.
        assert params["trigger-dataset"] == "opt-trigger-ds"

    @pytest.mark.asyncio
    async def test_submit_optimization_delegates_the_whole_pod_spec(self):
        """The monitor submits a reference and arguments. A container spec
        here would be a second definition of the optimizer pod, silently
        without the per-tenant mutex, the cpu/memory requests and limits, and
        the backend/inference/LLM env the shared template declares."""
        from cogniverse_runtime.quality_monitor import QualityMonitor

        monitor = QualityMonitor(
            tenant_id="acme",
            search_profiles={"video": "video_embeddinggemma2_sv_chunk_30s"},
            runtime_url="http://runtime:8000",
            phoenix_http_endpoint="http://phoenix:6006",
            llm_base_url="http://llm:8000/v1",
            llm_model="qwen2.5:0.5b",
            golden_dataset_path="/nonexistent.csv",
            argo_api_url="https://argo:2746",
            argo_namespace="test-ns",
            workflow_template=TEMPLATE,
        )
        mock_response = MagicMock()
        mock_response.status_code = 201
        mock_response.json.return_value = {"metadata": {"name": "wf-y"}}
        mock_client = AsyncMock()
        mock_client.post = AsyncMock(return_value=mock_response)
        monitor._argo_client = mock_client

        trigger = OptimizationTrigger(
            timestamp=datetime(2026, 9, 8, 3, 0),
            tenant_id="acme",
            agents_to_optimize=[AgentType.SEARCH],
            golden_eval=None,
            live_eval=None,
            low_scoring_examples={},
            high_scoring_examples={},
            misrouted_queries=[],
        )
        assert await monitor.submit_optimization(trigger, trigger_dataset="opt-ds")

        workflow = mock_client.post.call_args[1]["json"]["workflow"]
        assert workflow["spec"] == {
            "workflowTemplateRef": {"name": TEMPLATE},
            "arguments": {
                "parameters": [
                    {"name": "mode", "value": "triggered"},
                    {"name": "tenant-id", "value": "acme:acme"},
                    {"name": "lookback-hours", "value": "4.0"},
                    {"name": "agents", "value": "search"},
                    {"name": "trigger-dataset", "value": "opt-ds"},
                ]
            },
        }
        assert workflow["metadata"] == {
            "generateName": "quality-triggered-optimization-20260908-030000-",
            "namespace": "test-ns",
            "labels": {
                "app": "cogniverse",
                "trigger": "quality-monitor",
                "tenant": "acme-acme",
            },
        }


class TestOptimizationWorkflowSubmission:
    """A submitted Workflow references the chart's shared WorkflowTemplate.

    The template owns the container: image, command, env, resources, config
    mount, and the workflow-level ``optimize-<tenant>`` mutex that serialises
    one tenant's optimizations. Anything the submitter builds itself is a
    second definition that drifts from it.
    """

    def _submit_kwargs(self, mock_client):
        return dict(
            http_client=mock_client,
            argo_api_url="https://argo:2746",
            argo_namespace="test-ns",
            tenant_id="acme",
            name_prefix="annotation-feedback-routing",
            trigger_label="annotation-feedback",
            workflow_template=TEMPLATE,
            mode="gateway-thresholds",
            lookback_hours="24.0",
        )

    def _mock_client(self):
        mock_response = MagicMock()
        mock_response.status_code = 201
        mock_response.json.return_value = {"metadata": {"name": "wf-x"}}
        mock_client = AsyncMock()
        mock_client.post = AsyncMock(return_value=mock_response)
        return mock_client

    @pytest.mark.asyncio
    async def test_canonical_tenant_label_is_sanitized(self):
        """Kubernetes label values reject ':' — the canonical tenant form
        must be sanitized in labels while the tenant-id parameter keeps the
        exact value Argo interpolates into the per-tenant mutex."""
        from cogniverse_runtime.quality_monitor import (
            submit_argo_optimization_workflow,
        )

        mock_client = self._mock_client()
        kwargs = self._submit_kwargs(mock_client)
        kwargs["tenant_id"] = "acme:acme"
        ok = await submit_argo_optimization_workflow(**kwargs)
        assert ok is True
        workflow = mock_client.post.call_args[1]["json"]["workflow"]
        # Shared sanitizer (sanitize_k8s_label_value): illegal chars -> '-'.
        assert workflow["metadata"]["labels"]["tenant"] == "acme-acme"
        params = {
            p["name"]: p["value"] for p in workflow["spec"]["arguments"]["parameters"]
        }
        assert params["tenant-id"] == "acme:acme"

    @pytest.mark.asyncio
    async def test_workflow_carries_only_a_reference_and_arguments(self):
        from cogniverse_runtime.quality_monitor import (
            OPTIMIZATION_WORKFLOW_PARAMETER_NAMES,
            submit_argo_optimization_workflow,
        )

        mock_client = self._mock_client()
        ok = await submit_argo_optimization_workflow(**self._submit_kwargs(mock_client))
        assert ok is True
        workflow = mock_client.post.call_args[1]["json"]["workflow"]
        assert workflow["spec"] == {
            "workflowTemplateRef": {"name": TEMPLATE},
            "arguments": {
                "parameters": [
                    {"name": "mode", "value": "gateway-thresholds"},
                    {"name": "tenant-id", "value": "acme"},
                    {"name": "lookback-hours", "value": "24.0"},
                    {"name": "agents", "value": ""},
                    {"name": "trigger-dataset", "value": ""},
                ]
            },
        }
        assert [p["name"] for p in workflow["spec"]["arguments"]["parameters"]] == list(
            OPTIMIZATION_WORKFLOW_PARAMETER_NAMES
        )
        assert workflow["metadata"] == {
            "generateName": "annotation-feedback-routing-",
            "namespace": "test-ns",
            "labels": {
                "app": "cogniverse",
                "trigger": "annotation-feedback",
                "tenant": "acme",
            },
        }
        assert workflow["kind"] == "Workflow"
        assert workflow["apiVersion"] == "argoproj.io/v1alpha1"
        assert mock_client.post.call_args[0][0] == (
            "https://argo:2746/api/v1/workflows/test-ns"
        )

    @pytest.mark.asyncio
    async def test_triggered_mode_passes_the_agent_set_and_dataset(self):
        from cogniverse_runtime.quality_monitor import (
            submit_argo_optimization_workflow,
        )

        mock_client = self._mock_client()
        kwargs = self._submit_kwargs(mock_client)
        kwargs.update(
            mode="triggered", agents="search,summary", trigger_dataset="opt-ds"
        )
        assert await submit_argo_optimization_workflow(**kwargs) is True
        spec = mock_client.post.call_args[1]["json"]["workflow"]["spec"]
        assert set(spec) == {"workflowTemplateRef", "arguments"}
        assert spec["workflowTemplateRef"] == {"name": TEMPLATE}
        params = spec["arguments"]["parameters"]
        assert params == [
            {"name": "mode", "value": "triggered"},
            {"name": "tenant-id", "value": "acme"},
            {"name": "lookback-hours", "value": "24.0"},
            {"name": "agents", "value": "search,summary"},
            {"name": "trigger-dataset", "value": "opt-ds"},
        ]

    @pytest.mark.asyncio
    async def test_no_template_refuses_to_submit(self):
        """Fault contract: submitting without a template spawns a pod with no
        mutex, no resources and no endpoints, and Argo reports it accepted."""
        from cogniverse_runtime.quality_monitor import (
            submit_argo_optimization_workflow,
        )

        mock_client = self._mock_client()
        kwargs = self._submit_kwargs(mock_client)
        kwargs["workflow_template"] = ""
        with pytest.raises(ValueError) as exc:
            await submit_argo_optimization_workflow(**kwargs)
        assert "OPTIMIZATION_WORKFLOW_TEMPLATE" in str(exc.value)
        assert mock_client.post.await_count == 0

    @pytest.mark.asyncio
    async def test_argo_rejection_is_reported_as_failure(self):
        """A non-2xx from the Argo API means no pod was created; the caller
        must see False rather than a clean return that reads as submitted."""
        from cogniverse_runtime.quality_monitor import (
            submit_argo_optimization_workflow,
        )

        mock_response = MagicMock()
        mock_response.status_code = 403
        mock_response.text = "workflows.argoproj.io is forbidden"
        mock_client = AsyncMock()
        mock_client.post = AsyncMock(return_value=mock_response)

        ok = await submit_argo_optimization_workflow(**self._submit_kwargs(mock_client))
        assert ok is False
        assert mock_client.post.await_count == 1
        assert mock_client.post.call_args[0][0] == (
            "https://argo:2746/api/v1/workflows/test-ns"
        )


class TestGoldenEvaluation:
    @pytest.mark.asyncio
    async def test_evaluate_golden_set_scores_queries(self, monitor):
        """Test golden eval with mocked HTTP responses."""
        import httpx

        def mock_handler(request):
            body = json.loads(request.content)
            query = body.get("query", "")
            if "barbell" in query:
                return httpx.Response(
                    200,
                    json={"results": [_hashed_row("v_-HpCLXdtcas.mkv")]},
                )
            return httpx.Response(200, json={"results": []})

        monitor._http_client = httpx.AsyncClient(
            transport=httpx.MockTransport(mock_handler),
            base_url="http://testserver",
        )

        with patch.object(monitor, "_store_golden_eval_result", new_callable=AsyncMock):
            result = await monitor.evaluate_golden_set()

        assert result.query_count == 2
        assert result.mean_mrr == 0.5

        scores = {s["query"]: s for s in result.per_query_scores}
        assert scores["man lifting barbell"]["mrr"] == 1.0
        assert scores["dog playing in park"]["mrr"] == 0.0

    @pytest.mark.asyncio
    async def test_evaluate_golden_set_handles_http_errors(self, monitor):
        """500 responses are skipped, not crashes."""
        import httpx

        monitor._http_client = httpx.AsyncClient(
            transport=httpx.MockTransport(lambda r: httpx.Response(500, text="error")),
            base_url="http://testserver",
        )

        with pytest.raises(RuntimeError, match="No golden queries evaluated"):
            with patch.object(
                monitor, "_store_golden_eval_result", new_callable=AsyncMock
            ):
                await monitor.evaluate_golden_set()

    @pytest.mark.asyncio
    async def test_evaluate_golden_set_runs_queries_concurrently(self, monitor):
        """The per-query /search posts run concurrently, not one at a time."""
        import asyncio

        n = len(await monitor._load_golden_queries_async())
        assert n == len(GOLDEN_ROWS)
        barrier = asyncio.Barrier(n)

        class _FakeResp:
            status_code = 200

            def json(self):
                return {"results": [_hashed_row("v1.mp4")]}

        class _GatedClient:
            async def post(self, url, json=None):
                # Releases only when all N posts are concurrently in flight; a
                # sequential loop blocks the first one and wait_for times out.
                await barrier.wait()
                return _FakeResp()

        monitor._http_client = _GatedClient()

        with patch.object(monitor, "_store_golden_eval_result", new_callable=AsyncMock):
            result = await asyncio.wait_for(monitor.evaluate_golden_set(), timeout=10)

        assert result.query_count == n


MIXED_ROWS = [
    {
        "query": "red bus",
        "expected_videos": ["p_bus"],
        "modality": "image",
        "set": "photos",
    },
    {
        "query": "eiffel tower",
        "expected_videos": ["p_tower", "p_tower2"],
        "modality": "image",
        "set": "landmarks",
    },
    {
        "query": "dog barking",
        "expected_videos": ["a_dog"],
        "modality": "audio",
        "set": "sounds",
    },
    {
        "query": "man lifting barbell",
        "expected_videos": ["v_lift"],
        "modality": "video",
        "set": "clips",
    },
]
MIXED_PROFILES = {
    "image": "tenant_photos",
    "audio": "tenant_sounds",
    "video": "tenant_frames",
}
# What each profile's index returns for each query, best first.
MIXED_RESULTS = {
    ("tenant_photos", "red bus"): ["p_bus", "p_car"],
    ("tenant_photos", "eiffel tower"): ["p_bridge", "p_tower", "p_tower2"],
    ("tenant_sounds", "dog barking"): ["a_cat", "a_cow", "a_dog"],
    ("tenant_frames", "man lifting barbell"): ["v_lift"],
}


def _mixed_monitor(monkeypatch, profiles, rows=MIXED_ROWS):
    monkeypatch.setattr(
        "cogniverse_agents.optimizer.artifact_manager.ArtifactManager",
        lambda *args, **kwargs: StubArtifactManager(raw=json.dumps(rows)),
    )
    monitor = QualityMonitor(
        tenant_id="test_tenant",
        search_profiles=profiles,
        runtime_url="http://localhost:28000",
        phoenix_http_endpoint="http://localhost:6006",
        llm_base_url="http://cogniverse-vllm-llm-student:8000",
        llm_model="qwen3:4b",
        golden_dataset_path="unused-by-the-monitor",
    )
    monitor._dataset_store = InMemoryDatasetStore()
    return monitor


class TestGoldenRowsAcrossModalities:
    @pytest.mark.asyncio
    async def test_each_row_is_searched_on_its_modalitys_profile_and_scored_in_its_set(
        self, monkeypatch
    ):
        import httpx

        monitor = _mixed_monitor(monkeypatch, MIXED_PROFILES)
        searched = []

        def handler(request):
            body = json.loads(request.content)
            searched.append((body["profile"], body["query"]))
            ids = MIXED_RESULTS.get((body["profile"], body["query"]), [])
            return httpx.Response(
                200, json={"results": [_hashed_row(f"{i}.jpg") for i in ids]}
            )

        monitor._http_client = httpx.AsyncClient(
            transport=httpx.MockTransport(handler), base_url="http://testserver"
        )

        result = await monitor.evaluate_golden_set()

        assert sorted(searched) == sorted(MIXED_RESULTS)
        assert {
            s["query"]: (s["set"], s["profile"], s["mrr"])
            for s in result.per_query_scores
        } == {
            "red bus": ("photos", "tenant_photos", 1.0),
            "eiffel tower": ("landmarks", "tenant_photos", 0.5),
            "dog barking": ("sounds", "tenant_sounds", pytest.approx(1 / 3)),
            "man lifting barbell": ("clips", "tenant_frames", 1.0),
        }
        assert {
            name: (scores["mrr"], scores["query_count"])
            for name, scores in result.per_set.items()
        } == {
            "photos": (1.0, 1),
            "landmarks": (0.5, 1),
            "sounds": (pytest.approx(1 / 3), 1),
            "clips": (1.0, 1),
        }
        assert result.mean_mrr == pytest.approx((1.0 + 0.5 + 1 / 3 + 1.0) / 4)
        assert result.baseline_per_set == {}

        second = await monitor.evaluate_golden_set()
        assert second.baseline_per_set == json.loads(json.dumps(result.per_set))

    @pytest.mark.asyncio
    async def test_a_modality_without_a_profile_stops_the_run_before_any_search(
        self, monkeypatch
    ):
        """No guess at another modality's profile: an audio row searched on the
        photo index would score a corpus that cannot hold its answer."""
        monitor = _mixed_monitor(
            monkeypatch, {"image": "tenant_photos", "video": "tenant_frames"}
        )
        searched = []

        class _RecordingClient:
            async def post(self, url, json=None):
                searched.append(json)

        monitor._http_client = _RecordingClient()

        with pytest.raises(SearchProfileNotSelectedError) as caught:
            await monitor.evaluate_golden_set()

        assert caught.value.to_result() == {
            "status": "skipped",
            "reason": "search_profile_missing",
            "retryable": False,
            "error": "tenant 'test_tenant:test_tenant' has no default profile "
            "selected for golden-set modalities ['audio']",
        }
        assert searched == []

    @pytest.mark.asyncio
    async def test_rows_scored_concurrently_keep_their_own_set(self, monkeypatch):
        """Twelve rows across four sets, GOLDEN_SEARCHES_IN_FLIGHT of them in
        flight at once and never more: each answer is scored in the set of the
        row that asked."""
        import asyncio

        rows = [
            {
                "query": f"{name} q{i}",
                "expected_videos": [f"{name}_{i}"],
                "modality": "image",
                "set": name,
            }
            for name in ("a", "b", "c", "d")
            for i in range(3)
        ]
        monitor = _mixed_monitor(monkeypatch, {"image": "tenant_photos"}, rows)
        # Each wave of searches releases only when the full allowance is in
        # flight together; a run that searched one at a time would never
        # release.
        barrier = asyncio.Barrier(GOLDEN_SEARCHES_IN_FLIGHT)
        in_flight = {"now": 0, "most": 0}

        class _Resp:
            status_code = 200

            def __init__(self, ids):
                self._ids = ids

            def json(self):
                return {"results": [_hashed_row(f"{i}.jpg") for i in self._ids]}

        class _GatedClient:
            async def post(self, url, json=None):
                in_flight["now"] += 1
                in_flight["most"] = max(in_flight["most"], in_flight["now"])
                await barrier.wait()
                in_flight["now"] -= 1
                name, index = json["query"].split(" q")
                # Sets a and c find their row's item first; b and d second.
                hit = f"{name}_{index}"
                return _Resp([hit] if name in "ac" else ["other", hit])

        monitor._http_client = _GatedClient()

        result = await asyncio.wait_for(monitor.evaluate_golden_set(), timeout=10)

        assert in_flight["most"] == GOLDEN_SEARCHES_IN_FLIGHT == 4
        assert {s["query"]: s["set"] for s in result.per_query_scores} == {
            row["query"]: row["set"] for row in rows
        }
        assert {
            name: (scores["mrr"], scores["query_count"])
            for name, scores in result.per_set.items()
        } == {"a": (1.0, 3), "b": (0.5, 3), "c": (1.0, 3), "d": (0.5, 3)}


class TestGoldenSetDropThresholds:
    def _golden(self, per_set, baseline_per_set, mean_mrr=0.8, baseline_mrr=0.8):
        return GoldenEvalResult(
            timestamp=datetime(2026, 12, 8, tzinfo=timezone.utc),
            tenant_id=CANON,
            mean_mrr=mean_mrr,
            mean_ndcg=mean_mrr,
            mean_precision_at_5=0.5,
            query_count=20,
            baseline_mrr=baseline_mrr,
            baseline_ndcg=baseline_mrr,
            per_set=per_set,
            baseline_per_set=baseline_per_set,
        )

    @staticmethod
    def _scores(mrr, ndcg):
        return {"mrr": mrr, "ndcg": ndcg, "precision@5": 0.5, "query_count": 10}

    def test_a_drop_in_one_set_optimizes_search_while_the_overall_mean_holds(
        self, monitor, caplog
    ):
        golden = self._golden(
            per_set={
                "photos": self._scores(0.9, 0.9),
                "sounds": self._scores(0.6, 0.7),
            },
            baseline_per_set={
                "photos": self._scores(0.8, 0.8),
                "sounds": self._scores(0.7, 0.7),
            },
        )
        with caplog.at_level("WARNING", logger="cogniverse_runtime.quality_monitor"):
            verdicts = monitor.check_thresholds(golden, None)

        assert verdicts == {AgentType.SEARCH: Verdict.OPTIMIZE}
        assert [
            r.getMessage() for r in caplog.records if "Golden set" in r.getMessage()
        ] == ["Golden set 'sounds' mrr dropped 14.3% (0.700 → 0.600)"]

    def test_sets_within_the_drop_threshold_or_new_since_the_baseline_skip(
        self, monitor
    ):
        golden = self._golden(
            per_set={"photos": self._scores(0.75, 0.75), "new": self._scores(0.1, 0.1)},
            baseline_per_set={"photos": self._scores(0.8, 0.8)},
        )

        assert monitor.check_thresholds(golden, None) == {
            AgentType.SEARCH: Verdict.SKIP
        }


class TestUpdateBaseline:
    @pytest.mark.asyncio
    async def test_update_baseline_stores_golden(self, monitor):
        with patch.object(
            monitor, "_store_golden_eval_result", new_callable=AsyncMock
        ) as mock:
            result = GoldenEvalResult(
                timestamp=datetime.utcnow(),
                tenant_id="test_tenant",
                mean_mrr=0.8,
                mean_ndcg=0.75,
                mean_precision_at_5=0.6,
                query_count=10,
            )
            await monitor.update_baseline(golden_result=result)
            mock.assert_called_once_with(result)

    @pytest.mark.asyncio
    async def test_update_baseline_round_trips_golden_payload(self, monitor):
        per_set = {
            "photos": {"mrr": 1.0, "ndcg": 0.9, "precision@5": 0.2, "query_count": 4},
            "clips": {"mrr": 0.5, "ndcg": 0.5, "precision@5": 0.8, "query_count": 6},
        }
        result = GoldenEvalResult(
            timestamp=datetime(2026, 4, 4, 0, 0, 0),
            tenant_id="test_tenant",
            mean_mrr=0.75,
            mean_ndcg=0.7,
            mean_precision_at_5=0.5,
            query_count=10,
            per_set=per_set,
        )

        await monitor.update_baseline(golden_result=result)

        stored = monitor._dataset_store._frames[f"quality-baseline-{monitor.tenant_id}"]
        expected_payload = {
            "timestamp": result.timestamp.isoformat(),
            "mean_mrr": 0.75,
            "mean_ndcg": 0.7,
            "mean_precision_at_5": 0.5,
            "query_count": 10,
            "failed_query_count": 0,
            "sets": per_set,
        }
        assert stored["payload"].iloc[-1] == json.dumps(expected_payload, default=str)
        assert await monitor._read_baseline_metric("mean_mrr") == 0.75
        assert await monitor._read_baseline_metric("mean_ndcg") == 0.7
        assert await monitor._read_baseline_metric("mean_precision_at_5") == 0.5
        assert await monitor._read_baseline_sets() == per_set

    @pytest.mark.asyncio
    async def test_grow_golden_set_empty_list(self, monitor):
        await monitor.grow_golden_set([])
        # Should not modify file


class TestEvaluateLiveTraffic:
    @pytest.mark.asyncio
    async def test_evaluate_live_traffic_returns_results(self, monitor):
        """Live traffic eval with mocked span evaluator."""
        import pandas as pd

        mock_spans = pd.DataFrame(
            [
                {
                    "span_id": "s1",
                    "attributes": {"query": "test"},
                    "outputs": {"results": []},
                },
            ]
        )

        with patch("cogniverse_evaluation.span_evaluator.SpanEvaluator") as MockEval:
            mock_eval = MagicMock()
            mock_eval.get_recent_spans = AsyncMock(return_value=mock_spans)
            MockEval.return_value = mock_eval

            with patch.object(
                monitor, "_evaluate_agent_spans", new_callable=AsyncMock
            ) as mock_agent:
                mock_agent.return_value = AgentEvalResult(
                    agent=AgentType.SEARCH,
                    score=0.7,
                    baseline_score=0.8,
                    degradation_pct=0.12,
                    sample_count=1,
                )
                with patch.object(
                    monitor, "_store_live_eval_result", new_callable=AsyncMock
                ):
                    result = await monitor.evaluate_live_traffic()

        assert result.tenant_id == CANON


class TestEvaluateAgentSpans:
    @pytest.mark.asyncio
    async def test_evaluate_search_spans(self, monitor):
        """Score search spans via LLM judge."""
        import pandas as pd

        spans = pd.DataFrame(
            [
                {
                    "span_id": "s1",
                    "attributes": {"query": "test video"},
                    "outputs": {"results": [{"video_id": "v1", "score": 0.9}]},
                }
            ]
        )

        mock_judge = MagicMock()
        mock_judge._call_llm = AsyncMock(return_value="Score: 8/10. Good results.")
        mock_judge._extract_score_from_response = MagicMock(return_value=(0.8, "Good"))
        monitor._llm_judge = mock_judge

        with patch.object(
            monitor, "_get_agent_baseline", new_callable=AsyncMock, return_value=0.85
        ):
            result = await monitor._evaluate_agent_spans(AgentType.SEARCH, spans, None)

        assert result.agent == AgentType.SEARCH
        assert result.score == 0.8
        assert result.sample_count == 1

    @pytest.mark.asyncio
    async def test_unscored_judge_response_is_skipped_not_averaged(self, monitor):
        """A judge reply with no parseable score is skipped, not folded into
        the live quality average as a neutral 0.5."""
        import pandas as pd

        from cogniverse_evaluation.evaluators.llm_judge import LLMJudgeCore

        spans = pd.DataFrame(
            [
                {
                    "span_id": "s1",
                    "attributes": {"query": "q1"},
                    "outputs": {"results": [{"video_id": "v1", "score": 0.9}]},
                },
                {
                    "span_id": "s2",
                    "attributes": {"query": "q2"},
                    "outputs": {"results": [{"video_id": "v2", "score": 0.9}]},
                },
            ]
        )

        judge = LLMJudgeCore(model_name="x", base_url="http://unused")
        responses = iter(["Score: 8/10. Good.", "I cannot rate these results."])

        async def fake_call_llm(prompt, system_prompt=None, images=None):
            return next(responses)

        judge._call_llm = fake_call_llm
        monitor._llm_judge = judge

        with patch.object(
            monitor, "_get_agent_baseline", new_callable=AsyncMock, return_value=None
        ):
            result = await monitor._evaluate_agent_spans(AgentType.SEARCH, spans, None)

        # Only the scored span counts; averaging the failed one would give 0.65.
        assert result.sample_count == 1
        assert result.score == 0.8
        assert result.judge_failures == []

    @pytest.mark.asyncio
    async def test_evaluate_agent_spans_scores_concurrently(self, monitor):
        """Each span's judge call runs concurrently, not one at a time."""
        import asyncio

        import pandas as pd

        n = 3
        spans = pd.DataFrame(
            [
                {
                    "span_id": f"s{i}",
                    "attributes": {"query": f"q{i}"},
                    "outputs": {"results": [{"video_id": f"v{i}", "score": 0.9}]},
                }
                for i in range(n)
            ]
        )

        barrier = asyncio.Barrier(n)

        async def gated_call_llm(prompt, system_prompt=None, images=None):
            # Releases only when all N judge calls are concurrently in flight.
            await barrier.wait()
            return "Score: 8/10. Good."

        judge = MagicMock()
        judge._call_llm = gated_call_llm
        judge._extract_score_from_response = MagicMock(return_value=(0.8, "Good"))
        monitor._llm_judge = judge

        with patch.object(
            monitor, "_get_agent_baseline", new_callable=AsyncMock, return_value=None
        ):
            result = await asyncio.wait_for(
                monitor._evaluate_agent_spans(AgentType.SEARCH, spans, None), timeout=10
            )

        assert result.sample_count == n
        assert result.score == pytest.approx(0.8)

    @pytest.mark.asyncio
    async def test_unreachable_lm_endpoint_records_judge_failure(self, monitor):
        """A real LM transport failure (unreachable endpoint) is recorded as
        that span's judge failure naming the endpoint; the span gets no
        score — exercises the real _call_llm httpx error path, not a stub."""
        import pandas as pd

        from cogniverse_evaluation.evaluators.llm_judge import LLMJudgeCore

        spans = pd.DataFrame(
            [
                {
                    "span_id": "s1",
                    "attributes": {"query": "q1"},
                    "outputs": {"results": [{"video_id": "v1", "score": 0.9}]},
                }
            ]
        )
        # Port 1 refuses immediately -> _call_llm raises JudgeCallError.
        monitor._llm_judge = LLMJudgeCore(model_name="x", base_url="http://127.0.0.1:1")

        with patch.object(
            monitor, "_get_agent_baseline", new_callable=AsyncMock, return_value=None
        ):
            result = await monitor._evaluate_agent_spans(AgentType.SEARCH, spans, None)

        assert result.sample_count == 0
        assert result.score == 0.0
        assert result.low_scoring_examples == []
        assert result.high_scoring_examples == []
        assert result.judge_failures == [
            {
                "span_id": "s1",
                "error_type": "JudgeCallError",
                "error": (
                    "LLM judge call to http://127.0.0.1:1/v1/chat/completions "
                    "(model x) failed: ConnectError: All connection attempts failed"
                ),
            }
        ]

    @pytest.mark.asyncio
    async def test_all_judge_failures_yield_no_samples(self, monitor):
        """Every judgement failing leaves zero samples, not a 0.5 average, and
        each span is recorded as its own judge failure."""
        import pandas as pd

        from cogniverse_evaluation.evaluators.llm_judge import (
            JudgeCallError,
            LLMJudgeCore,
        )

        spans = pd.DataFrame(
            [
                {"span_id": "s1", "attributes": {"query": "q1"}, "outputs": {}},
                {"span_id": "s2", "attributes": {"query": "q2"}, "outputs": {}},
            ]
        )

        judge = LLMJudgeCore(model_name="x", base_url="http://judge:9")

        async def fake_call_llm(prompt, system_prompt=None, images=None):
            raise JudgeCallError(
                "http://judge:9/v1/chat/completions", "x", TimeoutError("boom")
            )

        judge._call_llm = fake_call_llm
        monitor._llm_judge = judge

        with patch.object(
            monitor, "_get_agent_baseline", new_callable=AsyncMock, return_value=None
        ):
            result = await monitor._evaluate_agent_spans(AgentType.SEARCH, spans, None)

        assert result.sample_count == 0
        assert result.score == 0.0
        message = (
            "LLM judge call to http://judge:9/v1/chat/completions (model x) "
            "failed: TimeoutError: boom"
        )
        assert result.judge_failures == [
            {"span_id": "s1", "error_type": "JudgeCallError", "error": message},
            {"span_id": "s2", "error_type": "JudgeCallError", "error": message},
        ]

    @pytest.mark.asyncio
    async def test_judge_failure_mid_batch_scores_only_the_judged_spans(self, monitor):
        """One span's judge call failing leaves the other spans scored and
        records the failed span by id; the failure contributes no score."""
        import pandas as pd

        from cogniverse_evaluation.evaluators.llm_judge import (
            JudgeCallError,
            LLMJudgeCore,
        )

        spans = pd.DataFrame(
            [
                {"span_id": f"s{i}", "attributes": {"query": f"q{i}"}, "outputs": {}}
                for i in range(3)
            ]
        )
        judge = LLMJudgeCore(model_name="x", base_url="http://judge:9")

        async def fake_call_llm(prompt, system_prompt=None, images=None):
            if "q1" in prompt:
                raise JudgeCallError(
                    "http://judge:9/v1/chat/completions", "x", ConnectionError("reset")
                )
            return "Score: 9/10. Good." if "q0" in prompt else "Score: 3/10. Weak."

        judge._call_llm = fake_call_llm
        monitor._llm_judge = judge

        result = await monitor._evaluate_agent_spans(AgentType.SEARCH, spans, None)

        assert result.sample_count == 2
        assert result.score == pytest.approx(0.6)
        assert [e["span_id"] for e in result.high_scoring_examples] == ["s0"]
        assert [e["span_id"] for e in result.low_scoring_examples] == ["s2"]
        assert result.judge_failures == [
            {
                "span_id": "s1",
                "error_type": "JudgeCallError",
                "error": (
                    "LLM judge call to http://judge:9/v1/chat/completions "
                    "(model x) failed: ConnectionError: reset"
                ),
            }
        ]


class TestGetAgentBaseline:
    @pytest.mark.asyncio
    async def test_returns_none_when_no_baseline(self, monitor):
        """A genuinely absent baseline dataset reads as None (first run)."""
        result = await monitor._get_agent_baseline(AgentType.SEARCH)
        assert result is None

    @pytest.mark.asyncio
    async def test_raises_on_backend_outage(self, monitor):
        """A dead telemetry backend must raise — 'no baseline' would silently
        skip the degradation check for the whole outage."""
        monitor._dataset_store = FailingDatasetStore()
        with pytest.raises(ConnectionError, match="connection refused"):
            await monitor._get_agent_baseline(AgentType.SEARCH)

    @pytest.mark.asyncio
    async def test_reads_score_from_payload_row(self, monitor):
        """update_baseline writes agent/score in the canonical payload row;
        the read side must decode it back exactly."""
        import pandas as pd

        monitor._dataset_store._frames[f"quality-baseline-{monitor.tenant_id}"] = (
            pd.DataFrame(
                [
                    {
                        "payload": json.dumps({"agent": "search", "score": 0.83}),
                    },
                    {
                        "payload": json.dumps({"agent": "summary", "score": 0.65}),
                    },
                ]
            )
        )
        assert await monitor._get_agent_baseline(AgentType.SEARCH) == 0.83
        assert await monitor._get_agent_baseline(AgentType.SUMMARY) == 0.65

    @pytest.mark.asyncio
    async def test_per_set_baselines_that_are_not_an_object_are_refused(self, monitor):
        """A stored run whose sets are not an object is corrupt: refuse it
        rather than read past it to an older run's sets."""
        import pandas as pd

        older = {"mrr": 0.9, "ndcg": 0.9, "precision@5": 0.5, "query_count": 4}
        monitor._dataset_store._frames[f"quality-baseline-{monitor.tenant_id}"] = (
            pd.DataFrame(
                [
                    {
                        "payload": json.dumps(
                            {"mean_mrr": 0.9, "sets": {"photos": older}}
                        )
                    },
                    {"payload": json.dumps({"mean_mrr": 0.8, "sets": "photos"})},
                ]
            )
        )

        with pytest.raises(TypeError) as caught:
            await monitor._read_baseline_sets()

        assert str(caught.value) == (
            "QualityMonitor baseline payload field 'sets' must be an object, got str"
        )


class TestHTTPClient:
    def test_lazy_init(self, monitor):
        assert monitor._http_client is None
        client = monitor._get_http_client()
        assert client is not None

    def test_load_golden_queries(self, monitor):
        queries = monitor._load_golden_queries()
        assert len(queries) == 2


class TestClose:
    @pytest.mark.asyncio
    async def test_close_cleans_up(self, monitor):
        mock_client = AsyncMock()
        monitor._http_client = mock_client
        await monitor.close()
        mock_client.aclose.assert_called_once()


class TestXGBoostIntegration:
    def test_xgboost_overrides_optimize_to_skip(self, monitor):
        """XGBoost says don't train → override OPTIMIZE to SKIP."""
        mock_model = MagicMock(is_trained=True)
        mock_model.should_train.return_value = (False, 0.01)
        monitor._training_decision_model = mock_model
        monitor._telemetry_provider = MagicMock()

        live = LiveEvalResult(
            timestamp=datetime.utcnow(),
            tenant_id="test_tenant",
            agent_results={
                AgentType.SEARCH: AgentEvalResult(
                    agent=AgentType.SEARCH,
                    score=0.3,
                    baseline_score=0.8,
                    degradation_pct=0.6,
                    sample_count=20,
                ),
            },
        )

        verdicts = monitor.check_thresholds(None, live)
        assert verdicts[AgentType.SEARCH] == Verdict.SKIP

    def test_xgboost_upgrades_skip_to_optimize(self, monitor):
        """XGBoost says train is beneficial → upgrade SKIP to OPTIMIZE."""
        mock_model = MagicMock(is_trained=True)
        mock_model.should_train.return_value = (True, 0.08)
        monitor._training_decision_model = mock_model
        monitor._telemetry_provider = MagicMock()

        live = LiveEvalResult(
            timestamp=datetime.utcnow(),
            tenant_id="test_tenant",
            agent_results={
                AgentType.SEARCH: AgentEvalResult(
                    agent=AgentType.SEARCH,
                    score=0.75,
                    baseline_score=0.80,
                    degradation_pct=0.06,
                    sample_count=20,
                ),
            },
        )

        verdicts = monitor.check_thresholds(None, live)
        assert verdicts[AgentType.SEARCH] == Verdict.OPTIMIZE

    def test_no_telemetry_provider_skips_xgboost(self, monitor):
        """Without telemetry_provider, XGBoost is not consulted."""
        assert monitor._telemetry_provider is None

        live = LiveEvalResult(
            timestamp=datetime.utcnow(),
            tenant_id="test_tenant",
            agent_results={
                AgentType.SEARCH: AgentEvalResult(
                    agent=AgentType.SEARCH,
                    score=0.3,
                    baseline_score=0.8,
                    degradation_pct=0.6,
                    sample_count=20,
                ),
            },
        )

        verdicts = monitor.check_thresholds(None, live)
        # Without XGBoost, naive check triggers OPTIMIZE
        assert verdicts[AgentType.SEARCH] == Verdict.OPTIMIZE


class TestAgentTypeEnum:
    def test_verdict_ordering(self):
        assert Verdict.SKIP.value < Verdict.OPTIMIZE.value


class TestForceOptimizationCycle:
    """verify ``force_optimization_cycle`` runs the full
    eval+trigger+submit chain regardless of thresholds. This is the API
    used by the scheduled distillation Argo CronWorkflow."""

    @pytest.mark.asyncio
    async def test_force_cycle_builds_and_submits_with_argo(self, monitor):
        """Happy path: both evals succeed, trigger is built and submitted."""
        monitor.argo_api_url = "http://argo-server:2746"

        golden_result = GoldenEvalResult(
            timestamp=datetime.utcnow(),
            tenant_id="test_tenant",
            mean_mrr=0.8,
            mean_ndcg=0.75,
            mean_precision_at_5=0.6,
            query_count=10,
        )
        live_result = LiveEvalResult(
            timestamp=datetime.utcnow(),
            tenant_id="test_tenant",
        )

        with (
            patch.object(
                monitor, "evaluate_golden_set", new_callable=AsyncMock
            ) as mock_golden,
            patch.object(
                monitor, "evaluate_live_traffic", new_callable=AsyncMock
            ) as mock_live,
            patch.object(
                monitor, "_store_trigger_dataset", new_callable=AsyncMock
            ) as mock_store,
            patch.object(
                monitor, "submit_optimization", new_callable=AsyncMock
            ) as mock_submit,
        ):
            mock_golden.return_value = golden_result
            mock_live.return_value = live_result
            mock_submit.return_value = True

            result = await monitor.force_optimization_cycle()

        # Both evals were called.
        mock_golden.assert_awaited_once()
        mock_live.assert_awaited_once()
        # Trigger was stored AND submitted.
        mock_store.assert_awaited_once()
        mock_submit.assert_awaited_once()

        assert result["status"] == "ok"
        assert result["submitted_to_argo"] is True
        # ALL agents must be in the trigger, not just degraded ones.
        assert set(result["agents_triggered"]) == {
            "search",
            "summary",
            "report",
            "gateway",
            "routing",
            "query_enhancement",
            "entity_extraction",
            "profile_selection",
            "cited_answer",
            "answer_addition",
        }

    @pytest.mark.asyncio
    async def test_force_cycle_skips_argo_when_url_missing(self, monitor):
        """Without argo_api_url, the cycle still builds and stores the
        trigger but doesn't try to submit."""
        monitor.argo_api_url = None

        golden_result = GoldenEvalResult(
            timestamp=datetime.utcnow(),
            tenant_id="test_tenant",
            mean_mrr=0.8,
            mean_ndcg=0.75,
            mean_precision_at_5=0.6,
            query_count=10,
        )

        with (
            patch.object(
                monitor, "evaluate_golden_set", new_callable=AsyncMock
            ) as mock_golden,
            patch.object(
                monitor, "evaluate_live_traffic", new_callable=AsyncMock
            ) as mock_live,
            patch.object(monitor, "_store_trigger_dataset", new_callable=AsyncMock),
            patch.object(
                monitor, "submit_optimization", new_callable=AsyncMock
            ) as mock_submit,
        ):
            mock_golden.return_value = golden_result
            mock_live.return_value = LiveEvalResult(
                timestamp=datetime.utcnow(), tenant_id="test_tenant"
            )

            result = await monitor.force_optimization_cycle()

        mock_submit.assert_not_awaited()
        assert result["status"] == "ok"
        assert result["submitted_to_argo"] is False

    @pytest.mark.asyncio
    async def test_force_cycle_propagates_a_golden_eval_outage(self, monitor):
        """A store or Phoenix outage during golden eval is not "no data": it
        propagates so the caller can retry, and nothing is stored or submitted."""
        with (
            patch.object(
                monitor, "evaluate_golden_set", new_callable=AsyncMock
            ) as mock_golden,
            patch.object(
                monitor, "evaluate_live_traffic", new_callable=AsyncMock
            ) as mock_live,
            patch.object(
                monitor, "_store_trigger_dataset", new_callable=AsyncMock
            ) as mock_store,
            patch.object(
                monitor, "submit_optimization", new_callable=AsyncMock
            ) as mock_submit,
        ):
            mock_golden.side_effect = Exception("phoenix down")
            mock_live.side_effect = Exception("phoenix down")

            with pytest.raises(Exception, match="phoenix down"):
                await monitor.force_optimization_cycle()

        mock_live.assert_not_awaited()
        mock_store.assert_not_awaited()
        mock_submit.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_force_cycle_reports_a_missing_golden_set(self, monitor):
        """No golden set for the tenant is a named, non-retryable status, not
        an outage and not "no data"."""
        from cogniverse_agents.optimizer.golden_set_ground_truth import (
            GoldenSetGroundTruthMissingError,
        )

        with (
            patch.object(
                monitor, "evaluate_golden_set", new_callable=AsyncMock
            ) as mock_golden,
            patch.object(
                monitor, "evaluate_live_traffic", new_callable=AsyncMock
            ) as mock_live,
            patch.object(
                monitor, "_store_trigger_dataset", new_callable=AsyncMock
            ) as mock_store,
            patch.object(
                monitor, "submit_optimization", new_callable=AsyncMock
            ) as mock_submit,
        ):
            mock_golden.side_effect = GoldenSetGroundTruthMissingError(
                "golden_set_ground_truth is not configured for tenant "
                "test_tenant:test_tenant"
            )

            result = await monitor.force_optimization_cycle()

        assert result == {
            "status": "skipped",
            "reason": "golden_set_missing",
            "retryable": False,
            "error": (
                "golden_set_ground_truth is not configured for tenant "
                "test_tenant:test_tenant"
            ),
        }
        mock_live.assert_not_awaited()
        mock_store.assert_not_awaited()
        mock_submit.assert_not_awaited()
        mock_submit.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_force_cycle_reports_submit_failed_when_argo_unreachable(
        self, monitor
    ):
        """With argo-server down, the cycle must NOT report a green run.

        The submit helper returns False on a connection failure; the cycle
        must propagate that as status=submit_failed / submitted_to_argo=False
        so the CLI's status-keyed exit code goes non-zero and the cron shows
        red. Exercises the real submit path against a dead port."""
        monitor.argo_api_url = "https://127.0.0.1:29071"

        golden_result = GoldenEvalResult(
            timestamp=datetime.utcnow(),
            tenant_id="test_tenant",
            mean_mrr=0.8,
            mean_ndcg=0.75,
            mean_precision_at_5=0.6,
            query_count=10,
        )

        with (
            patch.object(
                monitor, "evaluate_golden_set", new_callable=AsyncMock
            ) as mock_golden,
            patch.object(
                monitor, "evaluate_live_traffic", new_callable=AsyncMock
            ) as mock_live,
            patch.object(monitor, "_store_trigger_dataset", new_callable=AsyncMock),
        ):
            mock_golden.return_value = golden_result
            mock_live.return_value = LiveEvalResult(
                timestamp=datetime.utcnow(), tenant_id="test_tenant"
            )

            result = await monitor.force_optimization_cycle()

        assert result["status"] == "submit_failed"
        assert result["submitted_to_argo"] is False


class TestSpanNameByAgent:
    """Pin the SPAN_NAME_BY_AGENT convention.

    the previous lookup table had values like
    ``"search_service.search"`` and ``"summarizer_agent.process"`` that did
    NOT match what agents actually emit, so live-traffic eval queried zero
    spans. After, AgentBase emits ``f"{ClassName}.process"``
    for every agent. These tests pin that contract so future renames trip
    a CI failure instead of silently breaking the monitoring loop.
    """

    def test_span_names_match_emitters(self):
        """The four answer agents are scored on their AgentBase
        ``<ClassName>.process`` spans; routing / query_enhancement /
        entity_extraction / profile_selection are scored on the richer
        ``cogniverse.*`` domain spans their agents emit."""
        from cogniverse_runtime.quality_monitor import SPAN_NAME_BY_AGENT

        process_span_types = {
            AgentType.SEARCH: "SearchAgent.process",
            AgentType.SUMMARY: "SummarizerAgent.process",
            AgentType.REPORT: "DetailedReportAgent.process",
            AgentType.GATEWAY: "GatewayAgent.process",
        }
        domain_span_types = {
            AgentType.ROUTING: "cogniverse.routing",
            AgentType.QUERY_ENHANCEMENT: "cogniverse.query_enhancement",
            AgentType.ENTITY_EXTRACTION: "cogniverse.entity_extraction",
            AgentType.PROFILE_SELECTION: "cogniverse.profile_selection",
            AgentType.CITED_ANSWER: "cogniverse.cited_answer",
            AgentType.ANSWER_ADDITION: "cogniverse.answer_addition",
        }
        assert SPAN_NAME_BY_AGENT == {**process_span_types, **domain_span_types}

    def test_span_names_cover_all_agent_types(self):
        """Every AgentType in the enum must have an entry."""
        from cogniverse_runtime.quality_monitor import SPAN_NAME_BY_AGENT

        for agent_type in AgentType:
            assert agent_type in SPAN_NAME_BY_AGENT, (
                f"AgentType.{agent_type.name} missing from SPAN_NAME_BY_AGENT — "
                "add an entry or QualityMonitor will skip live eval for it"
            )

    def test_span_names_match_actual_agent_class_names(self):
        """The class-name half of each span name must correspond to a real
        agent class. If an agent gets renamed, this test catches the drift
        between the class name and the lookup table."""
        from cogniverse_runtime.quality_monitor import SPAN_NAME_BY_AGENT

        expected = {
            AgentType.SEARCH: "SearchAgent",
            AgentType.SUMMARY: "SummarizerAgent",
            AgentType.REPORT: "DetailedReportAgent",
            AgentType.GATEWAY: "GatewayAgent",
        }
        for agent_type, expected_class in expected.items():
            span_name = SPAN_NAME_BY_AGENT[agent_type]
            assert span_name == f"{expected_class}.process", (
                f"{agent_type.value} expected '{expected_class}.process', "
                f"got '{span_name}'"
            )

    def test_span_name_format_matches_agent_base_emission(self):
        """End-to-end pin: instantiate a concrete subclass of AgentBase, call
        process() with a spy telemetry manager, and verify the span name is
        EXACTLY ``f"{ClassName}.process"``. If AgentBase.process_span()
        ever changes the format, this test fails and forces an update to
        SPAN_NAME_BY_AGENT in the same commit."""
        import asyncio
        from contextlib import contextmanager

        from cogniverse_core.agents.base import (
            AgentBase,
            AgentDeps,
            AgentInput,
            AgentOutput,
        )

        class _PinInput(AgentInput):
            query: str
            tenant_id: str = "test:unit"

        class _PinOutput(AgentOutput):
            ok: bool

        class _PinDeps(AgentDeps):
            pass

        class SearchAgent(AgentBase[_PinInput, _PinOutput, _PinDeps]):
            async def _process_impl(self, input: _PinInput) -> _PinOutput:
                return _PinOutput(ok=True)

        captured: list = []

        class _Spy:
            @contextmanager
            def span(self, name, tenant_id, project_name=None, attributes=None):
                captured.append(name)
                yield None

        agent = SearchAgent(deps=_PinDeps())
        agent.set_telemetry_manager(_Spy())
        asyncio.run(agent.process(_PinInput(query="hi", tenant_id="acme")))

        assert captured == ["SearchAgent.process"], (
            f"AgentBase emitted {captured!r}, but SPAN_NAME_BY_AGENT expects "
            f"'SearchAgent.process'. Fix one or the other."
        )


class TestNewThresholdCeilings:
    """golden_ndcg_drop_pct, error_rate_ceiling and latency_p95_ceiling_ms were
    configured but never evaluated; check_thresholds must now honor them."""

    def _golden(self, mean_ndcg, baseline_ndcg):
        return GoldenEvalResult(
            timestamp=datetime.now(),
            tenant_id="t",
            mean_mrr=0.9,
            mean_ndcg=mean_ndcg,
            mean_precision_at_5=0.9,
            query_count=10,
            baseline_mrr=0.9,  # no MRR drop, so only nDCG can trigger
            baseline_ndcg=baseline_ndcg,
        )

    def _live(self, error_rate=None, latency_p95_ms=None):
        agent = AgentEvalResult(
            agent=AgentType.SEARCH,
            score=0.9,  # above floor
            baseline_score=0.9,  # no degradation
            degradation_pct=0.0,
            sample_count=50,
            error_rate=error_rate,
            latency_p95_ms=latency_p95_ms,
        )
        return LiveEvalResult(
            timestamp=datetime.now(),
            tenant_id="t",
            agent_results={AgentType.SEARCH: agent},
        )

    def test_ndcg_drop_triggers_optimize(self, monitor):
        # 0.9 -> 0.7 is a 22% drop, past the 10% default.
        verdicts = monitor.check_thresholds(self._golden(0.7, 0.9), None)
        assert verdicts[AgentType.SEARCH] == Verdict.OPTIMIZE

    def test_ndcg_stable_skips(self, monitor):
        verdicts = monitor.check_thresholds(self._golden(0.88, 0.9), None)
        assert verdicts[AgentType.SEARCH] == Verdict.SKIP

    def test_error_rate_over_ceiling_triggers_optimize(self, monitor):
        # 0.20 > 0.05 default ceiling.
        verdicts = monitor.check_thresholds(None, self._live(error_rate=0.20))
        assert verdicts[AgentType.SEARCH] == Verdict.OPTIMIZE

    def test_error_rate_under_ceiling_skips(self, monitor):
        verdicts = monitor.check_thresholds(None, self._live(error_rate=0.01))
        assert verdicts[AgentType.SEARCH] == Verdict.SKIP

    def test_latency_p95_over_ceiling_triggers_optimize(self, monitor):
        # 5000ms > 1000ms default ceiling.
        verdicts = monitor.check_thresholds(None, self._live(latency_p95_ms=5000.0))
        assert verdicts[AgentType.SEARCH] == Verdict.OPTIMIZE

    def test_latency_p95_under_ceiling_skips(self, monitor):
        verdicts = monitor.check_thresholds(None, self._live(latency_p95_ms=200.0))
        assert verdicts[AgentType.SEARCH] == Verdict.SKIP

    def test_missing_operational_metrics_do_not_trigger(self, monitor):
        # error_rate/latency None (spans carried no status/latency) => skip.
        verdicts = monitor.check_thresholds(None, self._live())
        assert verdicts[AgentType.SEARCH] == Verdict.SKIP


class TestTheWrittenAnswerFloor:
    """Written answers are optimized when the share the citation check accepts
    falls below ``cited_answer_accept_floor``, not the judged agents' floor."""

    def _live(self, agent, score, sample_count=12):
        return LiveEvalResult(
            timestamp=datetime.now(),
            tenant_id="t",
            agent_results={
                agent: AgentEvalResult(
                    agent=agent,
                    score=score,
                    baseline_score=None,
                    degradation_pct=0.0,
                    sample_count=sample_count,
                )
            },
        )

    def test_the_floors_per_agent(self):
        thresholds = QualityThresholds()
        assert {agent: thresholds.live_floor(agent) for agent in AgentType} == {
            **{agent: 0.5 for agent in AgentType},
            AgentType.CITED_ANSWER: 0.95,
            AgentType.ANSWER_ADDITION: 0.95,
        }

    @pytest.mark.parametrize(
        "agent", [AgentType.CITED_ANSWER, AgentType.ANSWER_ADDITION]
    )
    @pytest.mark.parametrize(
        "score, verdict",
        [(0.75, Verdict.OPTIMIZE), (0.94, Verdict.OPTIMIZE), (0.95, Verdict.SKIP)],
    )
    def test_an_accepted_share_below_the_floor_optimizes(
        self, monitor, agent, score, verdict
    ):
        assert monitor.check_thresholds(None, self._live(agent, score)) == {
            agent: verdict
        }

    def test_a_judged_agent_at_the_same_score_is_left_alone(self, monitor):
        assert monitor.check_thresholds(None, self._live(AgentType.SUMMARY, 0.75)) == {
            AgentType.SUMMARY: Verdict.SKIP
        }

    def test_too_few_answers_give_no_verdict(self, monitor):
        assert (
            monitor.check_thresholds(
                None, self._live(AgentType.CITED_ANSWER, 0.0, sample_count=9)
            )
            == {}
        )

    def test_the_configured_floor_is_the_one_applied(self, monitor):
        monitor.thresholds = QualityThresholds(cited_answer_accept_floor=0.7)
        assert monitor.check_thresholds(
            None, self._live(AgentType.CITED_ANSWER, 0.75)
        ) == {AgentType.CITED_ANSWER: Verdict.SKIP}


class TestOperationalHealth:
    def test_error_rate_and_p95_from_spans(self):
        import pandas as pd

        df = pd.DataFrame(
            {
                "status_code": ["OK", "OK", "ERROR", "OK"],
                "latency_ms": [100.0, 200.0, 300.0, 1000.0],
            }
        )
        err, p95 = QualityMonitor._operational_health(df)
        assert err == 0.25  # 1 of 4 errored
        assert p95 == pytest.approx(1000.0, rel=0.01) or p95 > 700

    def test_missing_columns_return_none(self):
        import pandas as pd

        err, p95 = QualityMonitor._operational_health(pd.DataFrame({"x": [1]}))
        assert err is None and p95 is None


class TestBaselineReads:
    """Baseline reads distinguish first-run (None) from backend outage (raise),
    and only accept the canonical payload row written by QualityMonitor."""

    @pytest.mark.asyncio
    async def test_missing_dataset_reads_none(self, monitor):
        assert await monitor._read_baseline_metric("mean_mrr") is None

    @pytest.mark.asyncio
    async def test_outage_raises(self, monitor):
        monitor._dataset_store = FailingDatasetStore()
        with pytest.raises(ConnectionError, match="connection refused"):
            await monitor._read_baseline_metric("mean_mrr")

    @pytest.mark.asyncio
    async def test_skips_partial_rows_nested_shape(self, monitor):
        """A run with failed queries is stored for the record but must never
        become the comparison baseline — its mean is biased toward whatever
        queries happened to survive."""
        import pandas as pd

        monitor._dataset_store._frames[f"quality-baseline-{monitor.tenant_id}"] = (
            pd.DataFrame(
                [
                    {
                        "payload": json.dumps(
                            {
                                "timestamp": "t1",
                                "mean_mrr": 0.9,
                                "failed_query_count": 0,
                            }
                        ),
                    },
                    {
                        "payload": json.dumps(
                            {
                                "timestamp": "t2",
                                "mean_mrr": 1.0,
                                "failed_query_count": 2,
                            }
                        ),
                    },
                ]
            )
        )
        assert await monitor._read_baseline_metric("mean_mrr") == 0.9

    @pytest.mark.asyncio
    async def test_reads_latest_complete_payload_row(self, monitor):
        import pandas as pd

        monitor._dataset_store._frames[f"quality-baseline-{monitor.tenant_id}"] = (
            pd.DataFrame(
                [
                    {
                        "payload": json.dumps(
                            {
                                "timestamp": "t1",
                                "mean_mrr": 0.7,
                                "failed_query_count": 0,
                            }
                        ),
                    },
                    {
                        "payload": json.dumps(
                            {
                                "timestamp": "t2",
                                "mean_mrr": 0.9,
                                "failed_query_count": 0,
                            }
                        ),
                    },
                ]
            )
        )
        assert await monitor._read_baseline_metric("mean_mrr") == 0.9

    @pytest.mark.asyncio
    async def test_round_tripped_payload_row_drives_degradation_math(self, monitor):
        """A payload row read back from Phoenix must feed the live baseline
        arithmetic exactly — not collapse to a string before the comparison."""
        import pandas as pd

        monitor._dataset_store._frames[f"quality-baseline-{monitor.tenant_id}"] = (
            pd.DataFrame(
                [
                    {
                        "payload": json.dumps(
                            {
                                "agent": AgentType.SEARCH.value,
                                "score": 0.5,
                            }
                        ),
                    }
                ]
            )
        )

        baseline = await monitor._get_agent_baseline(AgentType.SEARCH)
        assert baseline == 0.5

        spans = pd.DataFrame(
            [
                {
                    "span_id": "s1",
                    "attributes": {"query": "q"},
                    "outputs": {"value": "answer"},
                }
            ]
        )

        from cogniverse_evaluation.evaluators.agent_evaluators import AgentEvaluator

        evaluator = AgentEvaluator(
            agent_type="search",
            span_name="SearchAgent.process",
            served_by="search_agent",
            judge_prompt=lambda query, payload: f"judge:{query}",
            extract_judge_payload=lambda attributes, outputs: outputs,
        )

        class _StubJudge:
            async def _call_llm(self, prompt, system_prompt=None, images=None):
                return "Score: 2.5/10"

            def _extract_score_from_response(self, response):
                return 0.25, "ok"

        monitor._llm_judge = _StubJudge()
        with patch(
            "cogniverse_runtime.quality_monitor.get_agent_evaluator",
            return_value=evaluator,
        ):
            result = await monitor._evaluate_agent_spans(
                AgentType.SEARCH, spans, baseline
            )

        assert result.baseline_score == 0.5
        assert result.degradation_pct == 0.5

    @pytest.mark.asyncio
    async def test_store_golden_raises_on_store_failure(self, monitor):
        """The quality-baseline dataset feeds every future drop check; a
        silently lost write would freeze the baseline without anyone knowing."""
        monitor._dataset_store = FailingDatasetStore()
        result = GoldenEvalResult(
            timestamp=datetime.utcnow(),
            tenant_id=CANON,
            mean_mrr=0.8,
            mean_ndcg=0.7,
            mean_precision_at_5=0.6,
            query_count=5,
        )
        with pytest.raises(ConnectionError, match="connection refused"):
            await monitor._store_golden_eval_result(result)


class TestGoldenPartialBatch:
    @pytest.mark.asyncio
    async def test_partial_failures_recorded_not_silently_dropped(self, monitor):
        """Failed /search queries must be counted and named on the result, not
        silently dropped into a survivors-only mean."""
        import httpx

        def handler(request):
            body = json.loads(request.content)
            if "barbell" in body.get("query", ""):
                return httpx.Response(
                    200,
                    json={"results": [_hashed_row("v_-HpCLXdtcas.mkv")]},
                )
            return httpx.Response(500, text="backend blew up")

        monitor._http_client = httpx.AsyncClient(
            transport=httpx.MockTransport(handler), base_url="http://testserver"
        )

        result = await monitor.evaluate_golden_set()

        assert result.query_count == 1
        assert result.failed_query_count == 1
        assert result.failed_queries == ["dog playing in park"]
        assert result.mean_mrr == 1.0

    @pytest.mark.asyncio
    async def test_partial_run_stored_with_failure_count(self, monitor):
        """The persisted baseline row carries failed_query_count so the
        baseline reader can refuse to use it."""
        import httpx

        def handler(request):
            body = json.loads(request.content)
            if "barbell" in body.get("query", ""):
                return httpx.Response(
                    200,
                    json={"results": [_hashed_row("v_-HpCLXdtcas.mkv")]},
                )
            return httpx.Response(500, text="backend blew up")

        monitor._http_client = httpx.AsyncClient(
            transport=httpx.MockTransport(handler), base_url="http://testserver"
        )

        result = await monitor.evaluate_golden_set()

        stored = monitor._dataset_store._frames[f"quality-baseline-{monitor.tenant_id}"]
        assert json.loads(stored["payload"].iloc[-1]) == {
            "timestamp": result.timestamp.isoformat(),
            "mean_mrr": 1.0,
            "mean_ndcg": 1.0,
            "mean_precision_at_5": 1.0,
            "query_count": 1,
            "failed_query_count": 1,
            "sets": {
                "clips": {
                    "mrr": 1.0,
                    "ndcg": 1.0,
                    "precision@5": 1.0,
                    "query_count": 1,
                }
            },
        }
        # And a subsequent baseline read refuses the partial row
        assert await monitor._read_baseline_metric("mean_mrr") is None
        assert await monitor._read_baseline_sets() == {}


class TestTriggerDatasetContract:
    """The Argo workflow must reference exactly the dataset that was stored —
    never a name that was never created."""

    def _golden(self, low=None):
        return GoldenEvalResult(
            timestamp=datetime.utcnow(),
            tenant_id=CANON,
            mean_mrr=0.8,
            mean_ndcg=0.75,
            mean_precision_at_5=0.6,
            query_count=10,
            low_scoring_queries=low or [],
        )

    @pytest.mark.asyncio
    async def test_no_examples_skips_submit(self, monitor):
        monitor.argo_api_url = "http://argo:2746"
        with (
            patch.object(
                monitor, "evaluate_golden_set", new_callable=AsyncMock
            ) as mock_golden,
            patch.object(
                monitor, "evaluate_live_traffic", new_callable=AsyncMock
            ) as mock_live,
            patch.object(
                monitor, "submit_optimization", new_callable=AsyncMock
            ) as mock_submit,
        ):
            mock_golden.return_value = self._golden()
            mock_live.return_value = LiveEvalResult(
                timestamp=datetime.utcnow(), tenant_id=CANON
            )

            result = await monitor.force_optimization_cycle()

        mock_submit.assert_not_awaited()
        assert result["status"] == "no_trigger_examples"
        assert result["submitted_to_argo"] is False

    @pytest.mark.asyncio
    async def test_store_failure_propagates_before_submit(self, monitor):
        monitor.argo_api_url = "http://argo:2746"
        monitor._dataset_store = FailingDatasetStore()
        low = [{"query": "weak", "score": 0.1, "output": {}}]
        with (
            patch.object(
                monitor, "evaluate_golden_set", new_callable=AsyncMock
            ) as mock_golden,
            patch.object(
                monitor, "evaluate_live_traffic", new_callable=AsyncMock
            ) as mock_live,
            patch.object(
                monitor, "submit_optimization", new_callable=AsyncMock
            ) as mock_submit,
        ):
            mock_golden.return_value = self._golden(low=low)
            mock_live.return_value = LiveEvalResult(
                timestamp=datetime.utcnow(), tenant_id=CANON
            )

            with pytest.raises(ConnectionError, match="connection refused"):
                await monitor.force_optimization_cycle()

        mock_submit.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_submit_references_stored_dataset_name(self, monitor):
        monitor.argo_api_url = "http://argo:2746"
        low = [{"query": "weak", "score": 0.1, "output": {}}]
        with (
            patch.object(
                monitor, "evaluate_golden_set", new_callable=AsyncMock
            ) as mock_golden,
            patch.object(
                monitor, "evaluate_live_traffic", new_callable=AsyncMock
            ) as mock_live,
            patch.object(
                monitor, "submit_optimization", new_callable=AsyncMock
            ) as mock_submit,
        ):
            mock_golden.return_value = self._golden(low=low)
            mock_live.return_value = LiveEvalResult(
                timestamp=datetime.utcnow(), tenant_id=CANON
            )
            mock_submit.return_value = True

            result = await monitor.force_optimization_cycle()

        mock_submit.assert_awaited_once()
        submitted_name = mock_submit.await_args.kwargs.get(
            "trigger_dataset", mock_submit.await_args.args[-1]
        )
        assert submitted_name in monitor._dataset_store._frames
        assert result["submitted_to_argo"] is True


class TestEvaluateLiveTrafficOutage:
    @pytest.mark.asyncio
    async def test_span_read_outage_propagates(self, monitor):
        """A telemetry outage during live eval must fail the cycle loudly —
        an empty 'no traffic' result would silently disable monitoring."""
        with patch("cogniverse_evaluation.span_evaluator.SpanEvaluator") as MockEval:
            mock_eval = MagicMock()
            mock_eval.get_recent_spans = AsyncMock(
                side_effect=ConnectionError("Phoenix down")
            )
            MockEval.return_value = mock_eval

            with pytest.raises(ConnectionError, match="Phoenix down"):
                await monitor.evaluate_live_traffic()


class TestGoldenScoringRobustness:
    @pytest.mark.asyncio
    async def test_comma_string_expected_is_split_not_substring_matched(self, monitor):
        """A golden file may carry expected_videos as a comma-joined string
        (the exported shape). It must be split into ids, not substring-matched
        — else retrieved 'video' scores 1.0 against expected 'video1,video2'."""
        import httpx

        monitor._golden_queries = [
            {"query": "q", "expected_videos": "video1,video2", **LIVE_SET},
        ]

        def handler(request):
            # Retrieve an id that is a SUBSTRING of the joined string but not a
            # real member — substring matching would score this MRR 1.0.
            return httpx.Response(200, json={"results": [_hashed_row("video.mp4")]})

        monitor._http_client = httpx.AsyncClient(
            transport=httpx.MockTransport(handler), base_url="http://testserver"
        )
        with patch.object(monitor, "_store_golden_eval_result", new_callable=AsyncMock):
            result = await monitor.evaluate_golden_set()

        assert result.mean_mrr == 0.0

    @pytest.mark.parametrize(
        "row,reason",
        [
            (
                {"expected_videos": ["v1"], **LIVE_SET},
                "profile_selection_ground_truth row 1 missing query",
            ),
            (
                {"query": "ok", "expected_videos": ["v2"], "set": "live"},
                "golden_set_ground_truth row 1 needs a non-empty 'modality' "
                "string, got None",
            ),
            (
                {"query": "ok", "expected_videos": ["v2"], "modality": "video"},
                "golden_set_ground_truth row 1 needs a non-empty 'set' string, "
                "got None",
            ),
            (
                {
                    "query": "ok",
                    "expected_videos": ["v2"],
                    "modality": "film",
                    "set": "x",
                },
                "golden_set_ground_truth row 1 modality 'film' is not one of "
                "['audio', 'code', 'document', 'image', 'video', 'wiki']",
            ),
        ],
        ids=["no-query", "no-modality", "no-set", "unknown-modality"],
    )
    @pytest.mark.asyncio
    async def test_a_malformed_golden_row_fails_the_load_before_any_search(
        self, monkeypatch, row, reason
    ):
        """Rows reach scoring only through the canonicalizing load, so a row
        without a query, modality or set stops the run with its index named and
        never sends a search."""
        from cogniverse_agents.optimizer.golden_set_ground_truth import (
            GoldenSetGroundTruthInvalidError,
        )

        monkeypatch.setattr(
            "cogniverse_agents.optimizer.artifact_manager.ArtifactManager",
            lambda *args, **kwargs: StubArtifactManager(raw=json.dumps([row])),
        )
        monitor = QualityMonitor(
            tenant_id="test_tenant",
            search_profiles={"video": "video_embeddinggemma2_sv_chunk_30s"},
            runtime_url="http://localhost:28000",
            phoenix_http_endpoint="http://localhost:6006",
            llm_base_url="http://cogniverse-vllm-llm-student:8000",
            llm_model="qwen3:4b",
            golden_dataset_path="unused-by-the-monitor",
            telemetry_provider=StubTelemetryProvider(InMemoryDatasetStore()),
        )
        searched = []

        class _RecordingClient:
            async def post(self, url, json=None):
                searched.append(json)

        monitor._http_client = _RecordingClient()

        with pytest.raises(GoldenSetGroundTruthInvalidError) as caught:
            await monitor.evaluate_golden_set()

        assert (str(caught.value), str(caught.value.__cause__)) == (
            "golden_set_ground_truth payload is not usable",
            reason,
        )
        assert searched == []


class TestLiveEvalOutageContracts:
    @pytest.mark.asyncio
    async def test_baseline_read_outage_fails_the_cycle(self, monitor):
        """A telemetry outage while reading an agent baseline must fail the
        whole live cycle loudly — not be swallowed per-agent into an empty
        'successful' result that skips optimization."""
        import pandas as pd

        spans = pd.DataFrame(
            [{"span_id": "s1", "attributes": {"query": "q"}, "outputs": {"value": "x"}}]
        )
        judge = MagicMock()
        judge._call_llm = AsyncMock(return_value="Score: 5/10")
        judge._extract_score_from_response = MagicMock(return_value=(0.5, "ok"))
        monitor._llm_judge = judge
        with patch("cogniverse_evaluation.span_evaluator.SpanEvaluator") as MockEval:
            ev = MagicMock()
            ev.get_recent_spans = AsyncMock(return_value=spans)
            MockEval.return_value = ev
            monitor._dataset_store = FailingDatasetStore()
            with pytest.raises(ConnectionError, match="connection refused"):
                await monitor.evaluate_live_traffic()

    @pytest.mark.asyncio
    async def test_store_live_eval_raises_on_store_failure(self, monitor):
        monitor._dataset_store = FailingDatasetStore()
        result = LiveEvalResult(timestamp=datetime.utcnow(), tenant_id=CANON)
        result.agent_results[AgentType.SEARCH] = AgentEvalResult(
            agent=AgentType.SEARCH,
            score=0.7,
            baseline_score=None,
            degradation_pct=0.0,
            sample_count=3,
        )
        with pytest.raises(ConnectionError, match="connection refused"):
            await monitor._store_live_eval_result(result)

    @pytest.mark.asyncio
    async def test_update_baseline_live_raises_on_store_failure(self, monitor):
        monitor._dataset_store = FailingDatasetStore()
        with pytest.raises(ConnectionError, match="connection refused"):
            await monitor.update_baseline(live_results={AgentType.SEARCH: 0.8})


class TestUntrainedTrainingDecisionModel:
    """With no trained meta-model the threshold verdicts stand: the optimizer's
    population floor, not a fixed live-sample count, decides whether there is
    enough data to train."""

    @pytest.fixture
    def untrained(self, monitor):
        from cogniverse_agents.routing.xgboost_meta_models import (
            TrainingDecisionModel,
        )

        monitor._telemetry_provider = MagicMock()
        monitor._training_decision_model = TrainingDecisionModel(
            telemetry_provider=monitor._telemetry_provider, tenant_id="test_tenant"
        )
        return monitor

    def test_golden_drop_with_no_live_search_samples_optimizes(self, untrained):
        golden = GoldenEvalResult(
            timestamp=datetime.utcnow(),
            tenant_id=CANON,
            mean_mrr=0.5,
            mean_ndcg=0.8,
            mean_precision_at_5=0.4,
            query_count=5,
            baseline_mrr=0.8,
            baseline_ndcg=0.8,
        )

        assert untrained.check_thresholds(golden, None) == {
            AgentType.SEARCH: Verdict.OPTIMIZE
        }

    def test_full_live_window_neither_vetoes_nor_upgrades(self, untrained):
        live = LiveEvalResult(
            timestamp=datetime.utcnow(),
            tenant_id=CANON,
            agent_results={
                AgentType.SEARCH: AgentEvalResult(
                    agent=AgentType.SEARCH,
                    score=0.3,
                    baseline_score=0.8,
                    degradation_pct=0.6,
                    sample_count=20,
                ),
                AgentType.SUMMARY: AgentEvalResult(
                    agent=AgentType.SUMMARY,
                    score=0.7,
                    baseline_score=0.7,
                    degradation_pct=0.0,
                    sample_count=60,
                ),
            },
        )

        assert untrained.check_thresholds(None, live) == {
            AgentType.SEARCH: Verdict.OPTIMIZE,
            AgentType.SUMMARY: Verdict.SKIP,
        }


class TestXGBoostVisibility:
    def test_meta_model_unavailable_logs_at_warning(self, monitor, caplog):
        """A failing meta-model gate (e.g. ImportError of cogniverse_agents)
        must be visible at the default log level, not hidden at DEBUG."""
        import logging

        monitor._telemetry_provider = MagicMock()
        model = MagicMock(is_trained=True)
        model.should_train.side_effect = RuntimeError("model load failed")
        monitor._training_decision_model = model

        verdicts = {AgentType.SEARCH: Verdict.OPTIMIZE}
        golden = GoldenEvalResult(
            timestamp=datetime.utcnow(),
            tenant_id=CANON,
            mean_mrr=0.5,
            mean_ndcg=0.5,
            mean_precision_at_5=0.4,
            query_count=5,
        )
        with caplog.at_level(logging.WARNING):
            result = monitor._apply_training_decision_model(verdicts, golden, None)

        # Falls back to the naive verdict, and says so at WARNING.
        assert result[AgentType.SEARCH] == Verdict.OPTIMIZE
        assert any(
            "XGBoost training decision unavailable" in r.message
            for r in caplog.records
            if r.levelno >= logging.WARNING
        )


class TestRunLoop:
    @pytest.mark.asyncio
    async def test_missing_golden_keeps_live_cadence_and_rechecks_when_due(
        self, monitor
    ):
        """An absent optional blob skips only its scheduled branch.

        Three loop turns happen at t=100, t=130, and t=160 with both
        intervals set to 60 seconds. Golden and live work therefore happen
        exactly at t=100 and t=160, while the middle turn does neither.
        """
        from cogniverse_agents.optimizer.golden_set_ground_truth import (
            GoldenSetGroundTruthMissingError,
        )

        monitor.golden_eval_interval = 60
        monitor.live_eval_interval = 60
        first_live = LiveEvalResult(
            timestamp=datetime(2024, 1, 1),
            tenant_id=CANON,
            agent_results={
                AgentType.SEARCH: AgentEvalResult(
                    agent=AgentType.SEARCH,
                    score=0.75,
                    baseline_score=0.8,
                    degradation_pct=0.0625,
                    sample_count=4,
                )
            },
        )
        second_live = LiveEvalResult(
            timestamp=datetime(2024, 1, 1, 0, 1),
            tenant_id=CANON,
            agent_results={
                AgentType.SEARCH: AgentEvalResult(
                    agent=AgentType.SEARCH,
                    score=0.8,
                    baseline_score=0.8,
                    degradation_pct=0.0,
                    sample_count=5,
                )
            },
        )
        uploaded_golden = GoldenEvalResult(
            timestamp=datetime(2024, 1, 1, 0, 1),
            tenant_id=CANON,
            mean_mrr=1.0,
            mean_ndcg=1.0,
            mean_precision_at_5=0.2,
            query_count=1,
        )
        evidence = []

        def record_thresholds(golden, live):
            evidence.append((golden, live))
            return {}

        monitor.check_thresholds = record_thresholds

        class _StopLoop(Exception):
            pass

        sleep_count = 0

        async def bounded_sleep(_delay):
            nonlocal sleep_count
            sleep_count += 1
            if sleep_count == 3:
                raise _StopLoop

        loop_clock = MagicMock()
        loop_clock.time.side_effect = [100.0, 130.0, 160.0]
        with (
            patch.object(
                monitor,
                "evaluate_golden_set",
                new_callable=AsyncMock,
                side_effect=[
                    GoldenSetGroundTruthMissingError(
                        "golden_set_ground_truth is not configured"
                    ),
                    uploaded_golden,
                ],
            ) as golden_eval,
            patch.object(
                monitor,
                "evaluate_live_traffic",
                new_callable=AsyncMock,
                side_effect=[first_live, second_live],
            ) as live_eval,
            patch(
                "cogniverse_runtime.quality_monitor.asyncio.get_event_loop",
                return_value=loop_clock,
            ),
            patch(
                "cogniverse_runtime.quality_monitor.asyncio.sleep",
                side_effect=bounded_sleep,
            ),
        ):
            caught = None
            try:
                await monitor.run()
            except Exception as exc:
                caught = exc

        assert type(caught) is _StopLoop
        assert golden_eval.await_count == 2
        assert live_eval.await_count == 2
        assert evidence == [
            (None, first_live),
            (uploaded_golden, second_live),
        ]

    @pytest.mark.asyncio
    async def test_concurrent_tenants_keep_independent_golden_state(self, monitor):
        """One tenant's missing blob cannot suppress another tenant's data."""
        from cogniverse_agents.optimizer.golden_set_ground_truth import (
            GoldenSetGroundTruthMissingError,
        )

        present = QualityMonitor(
            tenant_id="second:tenant",
            search_profiles={"video": "video_embeddinggemma2_sv_chunk_30s"},
            runtime_url=monitor.runtime_url,
            phoenix_http_endpoint=monitor.phoenix_http_endpoint,
            llm_base_url=monitor.llm_base_url,
            llm_model=monitor.llm_model,
            golden_dataset_path="",
        )
        missing_live = LiveEvalResult(datetime(2024, 1, 1), CANON)
        present_live = LiveEvalResult(datetime(2024, 1, 1), "second:tenant")
        present_golden = GoldenEvalResult(
            timestamp=datetime(2024, 1, 1),
            tenant_id="second:tenant",
            mean_mrr=0.5,
            mean_ndcg=0.6,
            mean_precision_at_5=0.1,
            query_count=2,
        )
        observed = {monitor.tenant_id: [], present.tenant_id: []}
        monitor.check_thresholds = lambda golden, live: (
            observed[monitor.tenant_id].append((golden, live)) or {}
        )
        present.check_thresholds = lambda golden, live: (
            observed[present.tenant_id].append((golden, live)) or {}
        )

        class _StopLoop(Exception):
            pass

        async def stop_after_iteration(_delay):
            raise _StopLoop

        with (
            patch.object(
                monitor,
                "evaluate_golden_set",
                new_callable=AsyncMock,
                side_effect=GoldenSetGroundTruthMissingError("missing"),
            ),
            patch.object(
                monitor,
                "evaluate_live_traffic",
                new_callable=AsyncMock,
                return_value=missing_live,
            ),
            patch.object(
                present,
                "evaluate_golden_set",
                new_callable=AsyncMock,
                return_value=present_golden,
            ),
            patch.object(
                present,
                "evaluate_live_traffic",
                new_callable=AsyncMock,
                return_value=present_live,
            ),
            patch(
                "cogniverse_runtime.quality_monitor.asyncio.sleep",
                side_effect=stop_after_iteration,
            ),
        ):
            results = await asyncio.gather(
                monitor.run(), present.run(), return_exceptions=True
            )

        assert [type(result) for result in results] == [_StopLoop, _StopLoop]
        assert observed == {
            monitor.tenant_id: [(None, missing_live)],
            present.tenant_id: [(present_golden, present_live)],
        }

    @pytest.mark.asyncio
    async def test_golden_store_outage_still_terminates_iteration(self, monitor):
        """Only the typed absence is optional; a backend outage propagates."""
        from cogniverse_agents.optimizer.golden_set_ground_truth import (
            GoldenSetGroundTruthStoreUnavailableError,
        )

        outage = GoldenSetGroundTruthStoreUnavailableError(
            "golden_set_ground_truth store unavailable"
        )
        with (
            patch.object(
                monitor,
                "evaluate_golden_set",
                new_callable=AsyncMock,
                side_effect=outage,
            ),
            patch.object(
                monitor, "evaluate_live_traffic", new_callable=AsyncMock
            ) as live_eval,
        ):
            with pytest.raises(GoldenSetGroundTruthStoreUnavailableError) as caught:
                await monitor.run()

        assert caught.value is outage
        assert live_eval.await_count == 0

    @pytest.mark.asyncio
    async def test_one_iteration_dispatches_eval_threshold_submit(self, monitor):
        """One run() iteration: both evals due, a degraded verdict is built
        into a trigger dataset and submitted, then the loop sleeps. Pins the
        loop's cadence dispatch, verdict gating and submission wiring."""
        golden = GoldenEvalResult(
            timestamp=datetime.utcnow(),
            tenant_id=CANON,
            mean_mrr=0.4,
            mean_ndcg=0.5,
            mean_precision_at_5=0.3,
            query_count=10,
            baseline_mrr=0.9,  # 55% drop -> OPTIMIZE
        )
        live = LiveEvalResult(timestamp=datetime.utcnow(), tenant_id=CANON)

        class _StopLoop(Exception):
            pass

        with (
            patch.object(
                monitor,
                "evaluate_golden_set",
                new_callable=AsyncMock,
                return_value=golden,
            ),
            patch.object(
                monitor,
                "evaluate_live_traffic",
                new_callable=AsyncMock,
                return_value=live,
            ),
            patch.object(
                monitor,
                "_store_trigger_dataset",
                new_callable=AsyncMock,
                return_value="opt-trigger-ds",
            ) as store,
            patch.object(
                monitor,
                "submit_optimization",
                new_callable=AsyncMock,
                return_value=True,
            ) as submit,
            patch(
                "cogniverse_runtime.quality_monitor.asyncio.sleep",
                new_callable=AsyncMock,
                side_effect=_StopLoop,
            ),
        ):
            with pytest.raises(_StopLoop):
                await monitor.run()

        store.assert_awaited_once()
        submit.assert_awaited_once()
        assert submit.await_args.kwargs["trigger_dataset"] == "opt-trigger-ds"

    @pytest.mark.asyncio
    async def test_first_iteration_is_due_whatever_the_loop_clock_epoch(self, monitor):
        """loop.time() counts from an arbitrary epoch, often host boot. Both
        evals must be due on the first iteration even when the clock reads
        less than an eval interval, as on a freshly booted host."""
        golden = GoldenEvalResult(
            timestamp=datetime.utcnow(),
            tenant_id=CANON,
            mean_mrr=0.4,
            mean_ndcg=0.5,
            mean_precision_at_5=0.3,
            query_count=10,
            baseline_mrr=0.9,
        )
        live = LiveEvalResult(timestamp=datetime.utcnow(), tenant_id=CANON)

        class _StopLoop(Exception):
            pass

        loop_clock = MagicMock()
        loop_clock.time.return_value = 42.0  # host up 42s < both intervals

        with (
            patch.object(
                monitor,
                "evaluate_golden_set",
                new_callable=AsyncMock,
                return_value=golden,
            ) as golden_eval,
            patch.object(
                monitor,
                "evaluate_live_traffic",
                new_callable=AsyncMock,
                return_value=live,
            ) as live_eval,
            patch.object(
                monitor,
                "_store_trigger_dataset",
                new_callable=AsyncMock,
                return_value="opt-trigger-ds",
            ) as store,
            patch.object(
                monitor,
                "submit_optimization",
                new_callable=AsyncMock,
                return_value=True,
            ) as submit,
            patch(
                "cogniverse_runtime.quality_monitor.asyncio.get_event_loop",
                return_value=loop_clock,
            ),
            patch(
                "cogniverse_runtime.quality_monitor.asyncio.sleep",
                new_callable=AsyncMock,
                side_effect=_StopLoop,
            ),
        ):
            with pytest.raises(_StopLoop):
                await monitor.run()

        golden_eval.assert_awaited_once()
        live_eval.assert_awaited_once()
        store.assert_awaited_once()
        submit.assert_awaited_once()
        assert submit.await_args.kwargs["trigger_dataset"] == "opt-trigger-ds"


class TestGatewayRequestSpansAreReadStrictly:
    """``request_degradations`` reads the gateway request span contract; a
    page that breaks it raises instead of counting as undegraded."""

    def test_each_request_reads_as_its_fallbacks(self):
        import numpy as np
        import pandas as pd

        from cogniverse_runtime.quality_monitor import request_degradations

        frame = pd.DataFrame(
            {
                "attributes.degraded": [True, False, np.bool_(True)],
                "attributes.degraded_reasons": [
                    ["entity_extraction_failed", "wiki_search_timed_out"],
                    [],
                    np.array(["router_unavailable"]),
                ],
            }
        )

        assert request_degradations(frame) == [
            ("entity_extraction_failed", "wiki_search_timed_out"),
            (),
            ("router_unavailable",),
        ]

    def test_a_page_of_undegraded_requests_needs_no_reasons_column(self):
        import pandas as pd

        from cogniverse_runtime.quality_monitor import request_degradations

        frame = pd.DataFrame({"attributes.degraded": [False, False]})

        assert request_degradations(frame) == [(), ()]

    @pytest.mark.parametrize(
        "columns, message",
        [
            (
                {"attributes.degraded_reasons": [["router_unavailable"]]},
                "1 cogniverse.gateway_request spans carry no degraded attribute",
            ),
            (
                {"attributes.degraded": ["true"]},
                "cogniverse.gateway_request span 0 of the page has "
                "degraded='true', not a boolean",
            ),
            (
                {"attributes.degraded": [True], "attributes.degraded_reasons": [[]]},
                "cogniverse.gateway_request span 0 of the page is degraded with "
                "degraded_reasons=[]",
            ),
            (
                {"attributes.degraded": [True]},
                "cogniverse.gateway_request span 0 of the page is degraded with "
                "degraded_reasons=None",
            ),
        ],
        ids=["no-flag", "flag-not-boolean", "no-reasons", "no-reasons-column"],
    )
    def test_a_span_that_breaks_the_contract_raises(self, columns, message):
        import pandas as pd

        from cogniverse_runtime.quality_monitor import request_degradations

        with pytest.raises(ValueError) as raised:
            request_degradations(pd.DataFrame(columns))

        assert str(raised.value) == message


class TestDegradedSearchWindow:
    @pytest.mark.parametrize(
        "requests, degraded, warns",
        [(20, 5, True), (20, 4, False), (19, 19, False), (0, 0, False)],
        ids=["at-threshold", "under-threshold", "under-floor", "no-requests"],
    )
    def test_it_warns_at_the_threshold_with_enough_requests(
        self, requests, degraded, warns
    ):
        from cogniverse_runtime.quality_monitor import DegradedSearchWindow

        window = DegradedSearchWindow(
            tenant_id="acme:prod",
            window_start=datetime(2026, 12, 22, 6, 0, tzinfo=timezone.utc),
            window_end=datetime(2026, 12, 22, 6, 15, tzinfo=timezone.utc),
            request_count=requests,
            degraded_count=degraded,
            reasons=(("router_unavailable", degraded),) if degraded else (),
            share_threshold=0.25,
            min_requests=20,
        )

        assert window.warns is warns


class TestWhatATriggeredRunDoesForEachAgent:
    def test_which_agents_it_compiles_and_which_it_distils_for(self):
        from cogniverse_runtime import optimization_cli

        assert {
            agent.value: (
                optimization_cli.compiled_by_triggered_run(agent.value),
                optimization_cli.distilled_for_by_triggered_run(agent.value),
            )
            for agent in AgentType
        } == {
            "search": (True, True),
            "summary": (True, True),
            "report": (True, True),
            "gateway": (False, False),
            "routing": (False, False),
            "query_enhancement": (False, True),
            "entity_extraction": (False, True),
            "profile_selection": (False, True),
            "cited_answer": (True, False),
            "answer_addition": (False, False),
        }

    def test_the_serve_targets_name_the_agents_the_registry_names(self):
        from cogniverse_runtime import optimization_cli

        assert optimization_cli._SERVE_TARGET == {
            "search": ("search_agent", "search_optimizer"),
            "summary": ("summarizer_agent", "summarizer"),
            "report": ("detailed_report_agent", "report_generator"),
            "cited_answer": ("cited_answer_agent", "writer"),
        }

    def test_an_agent_given_a_serve_target_is_compiled(self, monkeypatch):
        from cogniverse_runtime import optimization_cli

        before = optimization_cli.served_by_triggered_run("answer_addition")
        monkeypatch.setitem(
            optimization_cli._SERVE_TARGET,
            "answer_addition",
            ("answer_addition", "adder"),
        )

        assert (
            before,
            optimization_cli.compiled_by_triggered_run("answer_addition"),
            optimization_cli.served_by_triggered_run("answer_addition"),
        ) == (False, True, True)

    def test_an_agent_whose_serving_agent_reads_strategies_is_distilled_for(
        self, monkeypatch
    ):
        from cogniverse_agents.cited_answer_agent import CitedAnswerAgent
        from cogniverse_runtime import optimization_cli

        before = optimization_cli.served_by_triggered_run("answer_addition")
        monkeypatch.setattr(CitedAnswerAgent, "reads_strategies", True)

        assert (
            before,
            optimization_cli.distilled_for_by_triggered_run("answer_addition"),
            optimization_cli.served_by_triggered_run("answer_addition"),
        ) == (False, True, True)


class TestARunIsSubmittedOnlyForAnAgentItServes:
    """A due agent's trigger dataset is always stored; its run is submitted
    when a triggered run compiles it or distils strategies its serving agent
    reads."""

    @staticmethod
    def _live(agent: AgentType) -> LiveEvalResult:
        return LiveEvalResult(
            timestamp=datetime.utcnow(),
            tenant_id="test_tenant",
            agent_results={
                agent: AgentEvalResult(
                    agent=agent,
                    score=0.3,
                    baseline_score=0.7,
                    degradation_pct=0.57,
                    sample_count=20,
                    low_scoring_examples=[{"query": "a bad one", "score": 0.2}],
                    high_scoring_examples=[{"query": "a good one", "score": 0.9}],
                )
            },
        )

    @staticmethod
    def _answer_as_argo(monitor) -> list:
        requests: list = []

        def accept(request: httpx.Request) -> httpx.Response:
            requests.append(request)
            return httpx.Response(200, json={"metadata": {"name": "accepted"}})

        monitor._argo_client = httpx.AsyncClient(transport=httpx.MockTransport(accept))
        return requests

    @pytest.mark.parametrize(
        "agent, submitted",
        [
            (AgentType.SEARCH, True),
            (AgentType.SUMMARY, True),
            (AgentType.REPORT, True),
            (AgentType.GATEWAY, False),
            (AgentType.ROUTING, False),
            (AgentType.QUERY_ENHANCEMENT, True),
            (AgentType.ENTITY_EXTRACTION, True),
            (AgentType.PROFILE_SELECTION, True),
            (AgentType.CITED_ANSWER, True),
            (AgentType.ANSWER_ADDITION, False),
        ],
    )
    @pytest.mark.asyncio
    async def test_each_scored_agent_due_alone(self, monitor, caplog, agent, submitted):
        requests = self._answer_as_argo(monitor)

        with caplog.at_level(
            logging.WARNING, logger="cogniverse_runtime.quality_monitor"
        ):
            await monitor._trigger_optimization([agent], None, self._live(agent))

        (dataset,) = monitor._dataset_store._frames
        stored = monitor._dataset_store._frames[dataset]
        assert sorted(zip(stored["agent"], stored["category"], stored["query"])) == [
            (agent.value, "high_scoring", "a good one"),
            (agent.value, "low_scoring", "a bad one"),
        ]
        assert [
            [
                parameter["value"]
                for parameter in json.loads(request.content)["workflow"]["spec"][
                    "arguments"
                ]["parameters"]
                if parameter["name"] in ("agents", "trigger-dataset")
            ]
            for request in requests
        ] == ([[agent.value, dataset]] if submitted else [])
        assert [
            record.getMessage()
            for record in caplog.records
            if record.funcName == "_trigger_optimization"
        ] == (
            []
            if submitted
            else [
                f"Optimization needed for ['{agent.value}'] but a triggered run "
                "neither compiles nor distils strategies for any of them; trigger "
                f"dataset {dataset} is stored and no run is submitted"
            ]
        )

    @pytest.mark.asyncio
    async def test_an_agent_it_serves_carries_the_others_into_its_run(self, monitor):
        requests = self._answer_as_argo(monitor)
        live = self._live(AgentType.ANSWER_ADDITION)
        live.agent_results.update(self._live(AgentType.PROFILE_SELECTION).agent_results)

        await monitor._trigger_optimization(
            [AgentType.ANSWER_ADDITION, AgentType.PROFILE_SELECTION], None, live
        )

        (dataset,) = monitor._dataset_store._frames
        (request,) = requests
        assert {
            parameter["name"]: parameter["value"]
            for parameter in json.loads(request.content)["workflow"]["spec"][
                "arguments"
            ]["parameters"]
        } == {
            "mode": "triggered",
            "tenant-id": "test_tenant:test_tenant",
            "lookback-hours": "4.0",
            "agents": "answer_addition,profile_selection",
            "trigger-dataset": dataset,
        }
