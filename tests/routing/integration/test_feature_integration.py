"""
Integration tests for automation, evaluation, and versioning features.

Tests exercise the full round-trip through real telemetry infrastructure:
1. Online evaluation: write span → evaluate → read back annotation scores
2. Annotation queue: write spans → identify → enqueue → assign → complete
3. Automation rules: config-driven thresholds change annotation behavior
4. Dataset versioning: save v1 → save v2 → list → verify both in Phoenix

NO MOCKS for telemetry/Phoenix. Uses shared phoenix_container fixture.
"""

import asyncio
import logging
import time
import uuid
from datetime import datetime, timedelta, timezone

import pytest

from cogniverse_agents.routing.annotation_agent import (
    AnnotationAgent,
    AnnotationStatus,
)
from cogniverse_agents.routing.annotation_queue import AnnotationQueue
from cogniverse_agents.routing.config import AutomationRulesConfig
from cogniverse_core.common.tenant_utils import canonical_tenant_id
from cogniverse_foundation.telemetry.config import SPAN_NAME_ROUTING
from cogniverse_runtime.online_evaluator import OnlineEvaluator
from tests.utils.async_polling import (
    simulate_processing_delay,
    wait_for_phoenix_processing,
)

logger = logging.getLogger(__name__)

pytestmark = [pytest.mark.integration, pytest.mark.requires_lm, pytest.mark.local_only]


@pytest.fixture
def test_tenant_id():
    return canonical_tenant_id(f"test_feature_integ_{int(time.time())}")


@pytest.fixture
def real_provider(telemetry_manager_with_phoenix, test_tenant_id):
    return telemetry_manager_with_phoenix.get_provider(tenant_id=test_tenant_id)


@pytest.fixture
def project_name(telemetry_config_with_phoenix, test_tenant_id):
    return telemetry_config_with_phoenix.get_project_name(test_tenant_id)


def _write_routing_spans(tm, tenant_id, spans_data):
    """Write routing spans to Phoenix via real telemetry manager."""
    span_ids = []
    for query, agent, confidence in spans_data:
        with tm.span(
            name=SPAN_NAME_ROUTING,
            tenant_id=tenant_id,
            attributes={
                "routing.query": query,
                "routing.chosen_agent": agent,
                "routing.confidence": confidence,
                "routing.context": "{}",
                "routing.processing_time": 0.05,
            },
        ) as span:
            ctx = getattr(span, "context", None)
            if ctx and hasattr(ctx, "span_id"):
                span_ids.append(str(ctx.span_id))
            simulate_processing_delay(delay=0.05)
    tm.force_flush(timeout_millis=5000)
    wait_for_phoenix_processing(delay=2)
    return span_ids


class TestOnlineEvaluationIntegration:
    """2: Online evaluation scores real spans and persists annotations."""

    @pytest.mark.asyncio
    async def test_evaluate_span_and_persist_to_phoenix(
        self,
        telemetry_manager_with_phoenix,
        real_provider,
        project_name,
        test_tenant_id,
    ):
        """Write a routing span → evaluate online → read back annotation score."""
        _write_routing_spans(
            telemetry_manager_with_phoenix,
            test_tenant_id,
            [("search for video clips about cats", "search_agent", 0.85)],
        )

        end_time = datetime.now(timezone.utc)
        start_time = end_time - timedelta(minutes=5)
        spans_df = await real_provider.traces.get_spans(
            project=project_name, start_time=start_time, end_time=end_time
        )
        assert not spans_df.empty, "No spans found in Phoenix"

        routing_spans = spans_df[spans_df["name"] == SPAN_NAME_ROUTING]
        assert len(routing_spans) >= 1

        evaluator = OnlineEvaluator(
            provider=real_provider,
            project_name=project_name,
        )

        span_row = routing_spans.iloc[0]
        span_dict = span_row.to_dict()
        results = await evaluator.evaluate_span(span_dict)

        assert len(results) >= 1, "Expected at least 1 evaluation result"

        eval_names = {r.evaluator_name for r in results}
        assert "routing_outcome" in eval_names or "confidence_calibration" in eval_names

        for r in results:
            assert 0.0 <= r.score <= 1.0, f"Score {r.score} out of range"
            assert r.label, f"Empty label for {r.evaluator_name}"
            assert r.span_id, "Missing span_id in result"

        stats = evaluator.get_statistics()
        assert stats["total_evaluated"] == 1

        # Read the scores back from the real Phoenix annotation store — every
        # returned result must have been persisted (one annotation per result).
        annotation_names = [f"online_eval.{r.evaluator_name}" for r in results]
        persisted = None
        for _ in range(15):  # annotation indexing is eventually consistent
            persisted = await real_provider.annotations.get_annotations(
                spans_df=routing_spans,
                project=project_name,
                annotation_names=annotation_names,
            )
            if len(persisted) >= len(results):
                break
            await asyncio.sleep(1)
        assert len(persisted) == len(results)


class TestOnlineRoutingEvaluationWiring:
    """run_online_routing_evaluation (optimization CLI entry) wires OnlineEvaluator:
    loads automation_rules.online_evaluation, fetches every cogniverse.routing
    span in the lookback window, scores each, and persists annotations. Before
    this wiring OnlineEvaluator was never instantiated in production."""

    @pytest.mark.asyncio
    async def test_run_scores_every_routing_span_in_lookback(
        self,
        vespa_instance,
        telemetry_manager_with_phoenix,
        real_provider,
        project_name,
        test_tenant_id,
    ):
        from cogniverse_runtime.optimization_cli import run_online_routing_evaluation

        # ``vespa_instance`` provisions the real Vespa config store (and points
        # BACKEND_URL/PORT at it), so run_online_routing_evaluation's config read
        # goes through the same VespaConfigStore path production uses.

        # Two routing spans under this test's unique tenant/project.
        _write_routing_spans(
            telemetry_manager_with_phoenix,
            test_tenant_id,
            [
                ("find cat videos", "search_agent", 0.9),
                ("summarize the meeting", "summarizer_agent", 0.8),
            ],
        )

        result = await run_online_routing_evaluation(
            tenant_id=test_tenant_id,
            lookback_hours=1.0,
        )

        # Config default (automation_rules.online_evaluation) is enabled with
        # sampling_rate=1.0 and both evaluators, so every span is scored twice.
        assert result["status"] == "success"
        assert result["spans_found"] == 2
        assert result["scores_persisted"] == 4
        assert result["statistics"]["total_evaluated"] == 2
        assert result["statistics"]["total_skipped"] == 0
        assert result["statistics"]["evaluators"] == [
            "routing_outcome",
            "confidence_calibration",
        ]

        # Scores were persisted as annotations on the real spans — read them back
        # through the real Phoenix annotation store (the persistence boundary).
        end_time = datetime.now(timezone.utc)
        start_time = end_time - timedelta(minutes=5)
        spans_df = await real_provider.traces.get_spans(
            project=project_name, start_time=start_time, end_time=end_time
        )
        routing_spans = spans_df[spans_df["name"] == SPAN_NAME_ROUTING]

        annotation_names = [
            "online_eval.routing_outcome",
            "online_eval.confidence_calibration",
        ]
        annotations_df = None
        for _ in range(15):  # annotation indexing is eventually consistent
            annotations_df = await real_provider.annotations.get_annotations(
                spans_df=routing_spans,
                project=project_name,
                annotation_names=annotation_names,
            )
            if len(annotations_df) >= 4:
                break
            await asyncio.sleep(1)

        # 2 spans × 2 evaluators = 4 persisted annotations (one row per annotation).
        assert len(annotations_df) == 4


class TestAnnotationQueueIntegration:
    """3: Annotation queue with real Phoenix spans."""

    @pytest.mark.asyncio
    async def test_identify_enqueue_assign_complete(
        self,
        telemetry_manager_with_phoenix,
        real_provider,
        project_name,
        test_tenant_id,
        shared_state_redis,
    ):
        """Write low-confidence spans → identify → enqueue → assign → complete."""
        _write_routing_spans(
            telemetry_manager_with_phoenix,
            test_tenant_id,
            [
                ("ambiguous query about weather", "search_agent", 0.25),
                ("unclear question maybe video", "summarizer_agent", 0.4),
                ("clear video search request", "search_agent", 0.95),
            ],
        )

        agent = AnnotationAgent(
            tenant_id=test_tenant_id,
            confidence_threshold=0.6,
            max_annotations_per_run=10,
        )

        requests = await agent.identify_spans_needing_annotation(lookback_hours=1)
        assert len(requests) >= 2, (
            f"Expected >=2 annotation requests for low-confidence spans, got {len(requests)}"
        )

        low_conf = [r for r in requests if r.routing_confidence < 0.6]
        assert len(low_conf) >= 2, f"Expected >=2 low confidence, got {len(low_conf)}"

        reviewed_at = datetime.now(timezone.utc)
        queue = AnnotationQueue(
            shared_state_redis,
            key_prefix=f"test:annotation-queue:{uuid.uuid4().hex}",
            clock=lambda: reviewed_at,
        ).for_tenant(test_tenant_id)
        assert {request.tenant_id for request in requests} == {queue.tenant_id}
        added = (await queue.enqueue_batch(requests)).enqueued
        assert added == len(requests)
        assert (await queue.statistics())["total"] == len(requests)

        first = (await queue.snapshot()).pending[0]
        assigned = await queue.assign(first.span_id, reviewer="integration_test_user")
        assert assigned.status == AnnotationStatus.ASSIGNED
        assert assigned.assigned_to == "integration_test_user"
        assert assigned.sla_deadline == reviewed_at + timedelta(
            hours={"high": 4, "medium": 24, "low": 72}[first.priority.value]
        )

        completed = await queue.complete(first.span_id, label="correct_routing")
        assert completed.status == AnnotationStatus.COMPLETED
        assert completed.completed_at == reviewed_at

        stats = await queue.statistics()
        assert stats["by_status"]["completed"] == 1
        assert stats["by_status"].get("pending", 0) == len(requests) - 1


class TestAutomationRulesIntegration:
    """1: Config-driven thresholds change real annotation behavior."""

    @pytest.mark.asyncio
    async def test_strict_threshold_flags_more_spans(
        self,
        telemetry_manager_with_phoenix,
        test_tenant_id,
    ):
        """Same spans, different config → different annotation counts."""
        _write_routing_spans(
            telemetry_manager_with_phoenix,
            test_tenant_id,
            [
                ("video about cooking", "search_agent", 0.7),
                ("documentary search", "search_agent", 0.75),
                ("find presentations", "search_agent", 0.85),
            ],
        )

        lenient = AnnotationAgent(
            tenant_id=test_tenant_id,
            confidence_threshold=0.6,
            max_annotations_per_run=20,
        )
        lenient_requests = await lenient.identify_spans_needing_annotation(
            lookback_hours=1
        )

        strict_rules = AutomationRulesConfig(
            annotation_thresholds={
                "confidence_threshold": 0.9,
                "boundary_low": 0.85,
                "boundary_high": 0.95,
            }
        )
        strict = AnnotationAgent(
            tenant_id=test_tenant_id,
            automation_rules=strict_rules,
            max_annotations_per_run=20,
        )
        strict_requests = await strict.identify_spans_needing_annotation(
            lookback_hours=1
        )

        assert len(strict_requests) >= len(lenient_requests), (
            f"Strict threshold (0.9) should flag >= spans than lenient (0.6): "
            f"strict={len(strict_requests)}, lenient={len(lenient_requests)}"
        )


class TestDatasetVersioningIntegration:
    """5: Versioned dataset save/load round-trip with real Phoenix."""

    @pytest.mark.asyncio
    async def test_save_v1_v2_list_versions_in_phoenix(
        self,
        telemetry_manager_with_phoenix,
        real_provider,
        test_tenant_id,
    ):
        """Save v1 → save v2 → list_versions → verify both exist in Phoenix."""
        from cogniverse_agents.optimizer.artifact_manager import ArtifactManager

        am = ArtifactManager(telemetry_provider=real_provider, tenant_id=test_tenant_id)

        ds_id_1, v1 = await am.save_prompts_versioned(
            "routing", {"system": "You are a router v1"}
        )
        assert v1 == 1
        assert ds_id_1, "No dataset_id returned for v1"

        ds_id_2, v2 = await am.save_prompts_versioned(
            "routing", {"system": "You are an improved router v2"}
        )
        assert v2 == 2
        assert ds_id_2, "No dataset_id returned for v2"
        assert ds_id_1 != ds_id_2, "v1 and v2 should have different dataset IDs"

        versions = await am.list_versions("prompts", "routing")
        assert len(versions) >= 2, f"Expected >=2 versions, got {len(versions)}"
        assert versions[0]["version"] == 1, "First version should be 1"
        assert versions[1]["version"] == 2, "Second version should be 2"

        lineage = await am.get_version_lineage("prompts", "routing")
        assert len(lineage) >= 2
        for entry in lineage:
            assert entry["row_count"] > 0, (
                f"Version {entry['version']} has 0 rows — data not persisted"
            )


def _write_domain_span(tm, tenant_id, span_name, input_value, output):
    """Write a domain span the way the agents actually emit them."""
    from cogniverse_foundation.telemetry.span_contract import record_span_io

    with tm.span(name=span_name, tenant_id=tenant_id) as span:
        record_span_io(span, input_value=input_value, output=output)
    tm.force_flush(timeout_millis=5000)


class TestOnlineEvaluationAllAgentTypes:
    """run_online_evaluation scores every domain-span agent type through the
    per-agent evaluator registry and persists ``online_eval.<name>``
    annotations — routing is no longer the only agent with live scoring."""

    @pytest.mark.asyncio
    async def test_scores_each_domain_agent_type(
        self,
        vespa_instance,
        telemetry_manager_with_phoenix,
        real_provider,
        project_name,
        test_tenant_id,
    ):
        from cogniverse_runtime.optimization_cli import run_online_evaluation

        tm = telemetry_manager_with_phoenix
        _write_domain_span(
            tm,
            test_tenant_id,
            "cogniverse.query_enhancement",
            "find cats",
            {"enhanced_query": "find cats", "variant_count": 1, "confidence": 0.7},
        )
        _write_domain_span(
            tm,
            test_tenant_id,
            "cogniverse.profile_selection",
            "find cat videos",
            {
                "selected_profile": "video_embeddinggemma2_sv_chunk_30s",
                "modality": "video",
                "intent": "search",
                "confidence": 0.9,
            },
        )
        _write_routing_spans(
            tm, test_tenant_id, [("find cat videos", "search_agent", 0.9)]
        )
        wait_for_phoenix_processing(delay=2)

        result = await run_online_evaluation(
            tenant_id=test_tenant_id, lookback_hours=1.0
        )

        assert result["status"] == "success"
        agents = result["agents"]
        assert agents["query_enhancement"]["spans_found"] == 1
        assert agents["query_enhancement"]["scores_persisted"] == 1
        assert agents["profile_selection"]["spans_found"] == 1
        assert agents["profile_selection"]["scores_persisted"] == 1
        assert agents["routing"]["spans_found"] == 1
        assert agents["routing"]["scores_persisted"] == 2

        # The persisted annotations carry the registry-exact scores: an
        # identity enhancement scores 0.0/no_enhancement.
        end = datetime.now(timezone.utc)
        spans = await real_provider.traces.get_spans(
            project=project_name,
            start_time=end - timedelta(hours=1),
            end_time=end,
            filters={"name": "cogniverse.query_enhancement"},
            limit=100,
        )
        annotations = None
        for _ in range(15):  # annotation indexing is eventually consistent
            annotations = await real_provider.annotations.get_annotations(
                spans_df=spans,
                project=project_name,
                annotation_names=["online_eval.enhancement_effect"],
            )
            if annotations is not None and not annotations.empty:
                break
            await asyncio.sleep(1)
        assert annotations is not None and not annotations.empty
        row = annotations.iloc[0]
        assert row["result.label"] == "no_enhancement"
        assert float(row["result.score"]) == 0.0

    @pytest.mark.asyncio
    async def test_scores_an_answer_added_to_and_the_call_that_added(
        self,
        vespa_instance,
        telemetry_manager_with_phoenix,
        real_provider,
        project_name,
        test_tenant_id,
    ):
        """A request whose answer got a sentence added leaves its first
        answer, the call that added and the answer added to; each is scored
        from the check it records."""
        import json

        import dspy

        from cogniverse_agents.cited_answer_agent import (
            CitedAnswerAgent,
            CitedAnswerDeps,
            CitedAnswerInput,
            CitedSentence,
            FoundItem,
            record_answer_added_to,
        )
        from cogniverse_foundation.telemetry.config import (
            SPAN_NAME_ANSWER_ADDITION,
            SPAN_NAME_CITED_ANSWER,
        )
        from cogniverse_runtime.optimization_cli import run_online_evaluation
        from tests.utils.recorded_endpoints import recorded_completion_lm

        tm = telemetry_manager_with_phoenix
        request = "when does the gate open and who holds the key"
        gate = FoundItem(source="document", title="Gate", text="It opens at nine.")
        key = FoundItem(source="document", title="Key", text="The porter holds it.")
        opens = {"text": "The gate opens at nine.", "cites": [1]}
        holds = {"text": "The porter holds the key.", "cites": [1]}
        agent = CitedAnswerAgent(deps=CitedAnswerDeps())
        agent.telemetry_manager = tm
        asked = {"query": request, "tenant_id": test_tenant_id, "budget_s": 10.0}

        first = json.dumps({"sentences": [opens], "missing": "who holds the key"})
        with recorded_completion_lm(first, []) as lm, dspy.context(lm=lm):
            await agent.process(CitedAnswerInput(**asked, items=[gate]))
        addition = json.dumps({"so_far": "stands", "sentences": [holds], "missing": ""})
        with recorded_completion_lm(addition, []) as lm, dspy.context(lm=lm):
            await agent.process(
                CitedAnswerInput(
                    **asked,
                    items=[key],
                    answer_so_far=[opens["text"]],
                    lacking="who holds the key",
                )
            )
        record_answer_added_to(
            tm,
            test_tenant_id,
            request,
            [gate, key],
            [CitedSentence(**opens), CitedSentence(text=holds["text"], cites=[2])],
            "",
            1,
        )
        tm.force_flush(timeout_millis=5000)
        wait_for_phoenix_processing(delay=2)

        result = await run_online_evaluation(
            tenant_id=test_tenant_id, lookback_hours=1.0
        )

        assert {
            agent_type: (scored["spans_found"], scored["scores_persisted"])
            for agent_type, scored in result["agents"].items()
            if scored["spans_found"]
        } == {"cited_answer": (2, 2), "answer_addition": (1, 1)}

        async def checks(span_name: str) -> list:
            end = datetime.now(timezone.utc)
            spans = await real_provider.traces.get_spans(
                project=project_name,
                start_time=end - timedelta(hours=1),
                end_time=end,
                filters={"name": span_name},
                limit=100,
            )
            found: list = []
            for _ in range(15):  # annotation indexing is eventually consistent
                annotations = await real_provider.annotations.get_annotations(
                    spans_df=spans,
                    project=project_name,
                    annotation_names=["online_eval.citation_check"],
                )
                found = (
                    []
                    if annotations is None
                    else [
                        (row["result.label"], float(row["result.score"]))
                        for _, row in annotations.iterrows()
                    ]
                )
                if len(found) == len(spans):
                    break
                await asyncio.sleep(1)
            return found

        assert await checks(SPAN_NAME_CITED_ANSWER) == [("accepted", 1.0)] * 2
        assert await checks(SPAN_NAME_ANSWER_ADDITION) == [("accepted", 1.0)]


class TestAnnotationFeedbackCycleRealServices:
    """The feedback cycle against real services: real human annotations in
    Phoenix, a real trigger dataset written to Phoenix, and cooldown state
    persisted in the real Vespa config store — only Argo is a capture client
    (it is an external cluster API)."""

    # The submit path refuses a Workflow with no template
    # (quality_monitor.py:199); the cycle's caller supplies the one the
    # deployment installs.
    OPTIMIZATION_TEMPLATE = "cogniverse-optimization-runner"

    @pytest.mark.asyncio
    async def test_annotations_produce_trigger_dataset_and_cooldown(
        self,
        vespa_instance,
        telemetry_manager_with_phoenix,
        real_provider,
        project_name,
        test_tenant_id,
    ):
        from cogniverse_agents.routing.annotation_storage import AnnotationStorage
        from cogniverse_agents.routing.config import (
            AutomationRulesConfig,
            OptimizationTriggersConfig,
        )
        from cogniverse_agents.routing.llm_auto_annotator import AnnotationLabel
        from cogniverse_foundation.config.utils import create_default_config_manager
        from cogniverse_foundation.telemetry.span_contract import record_span_io
        from cogniverse_runtime.quality_monitor_cli import (
            run_annotation_feedback_cycle,
        )

        tm = telemetry_manager_with_phoenix

        # Three real search spans, human-annotated correct/wrong/correct.
        span_ids = []
        for i, query in enumerate(["find cats", "find dogs", "find birds"]):
            with tm.span(name="SearchAgent.process", tenant_id=test_tenant_id) as span:
                record_span_io(
                    span,
                    input_value=query,
                    output=[{"video_id": f"v{i}", "score": 0.9}],
                    operation="search",
                )
                span_ids.append(format(span.get_span_context().span_id, "016x"))
        tm.force_flush(timeout_millis=10000)
        wait_for_phoenix_processing(delay=2)

        storage = AnnotationStorage(tenant_id=test_tenant_id, agent_type="search")
        labels = [
            AnnotationLabel.CORRECT,
            AnnotationLabel.WRONG,
            AnnotationLabel.CORRECT,
        ]
        for span_id, label in zip(span_ids, labels):
            assert await storage.store_human_annotation(span_id, label, "reviewed")

        # Wait until all three annotations are joined back.
        rows = []
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            end = datetime.now(timezone.utc)
            rows = await storage.query_annotated_spans(
                start_time=end - timedelta(hours=1),
                end_time=end,
                only_human_reviewed=True,
            )
            if len(rows) >= 3:
                break
            await asyncio.sleep(2)
        assert len(rows) == 3

        rules = AutomationRulesConfig(
            optimization_triggers=OptimizationTriggersConfig(
                min_annotations_for_optimization=3,
                min_days_between_optimizations=1,
            )
        )

        class _ArgoCapture:
            def __init__(self):
                self.posts = []

            async def post(self, url, json=None):
                self.posts.append((url, json))

                class _Resp:
                    status_code = 201
                    text = ""

                    @staticmethod
                    def json():
                        return {"metadata": {"name": "wf-real"}}

                return _Resp()

        argo = _ArgoCapture()
        config_manager = create_default_config_manager()  # real Vespa store

        result = await run_annotation_feedback_cycle(
            tenant_id=test_tenant_id,
            argo_url="http://argo:2746",
            automation_rules=rules,
            config_manager=config_manager,
            http_client=argo,
            dataset_store=real_provider.datasets,
            workflow_template=self.OPTIMIZATION_TEMPLATE,
        )

        assert result["agents"]["search"]["action"] == "recompile", result["agents"][
            "search"
        ]
        assert result["agents"]["search"]["annotations"] == 3
        assert len(argo.posts) == 1
        params = {
            p["name"]: p["value"]
            for p in argo.posts[0][1]["workflow"]["spec"]["arguments"]["parameters"]
        }
        assert (
            argo.posts[0][1]["workflow"]["spec"]["workflowTemplateRef"]["name"]
            == self.OPTIMIZATION_TEMPLATE
        )
        assert params["agents"] == "search"
        dataset_name = params["trigger-dataset"]

        # The trigger dataset is REAL: read it back from Phoenix with the
        # exact quality_map-scored rows.
        df = await real_provider.datasets.get_dataset(name=dataset_name)
        assert len(df) == 3
        flat = df.to_dict("records")

        def _field(row, key):
            if key in row:
                return row[key]
            for container in ("input", "output"):
                value = row.get(container)
                if isinstance(value, dict) and key in value:
                    return value[key]
            raise KeyError(key)

        scores = sorted(float(_field(r, "score")) for r in flat)
        assert scores == [0.3, 0.9, 0.9]
        assert {_field(r, "agent") for r in flat} == {"search"}
        assert {_field(r, "query") for r in flat} == {
            "find cats",
            "find dogs",
            "find birds",
        }

        # Cooldown state survived in the REAL config store: an immediate
        # second run (force past the poll gate) must not resubmit.
        rerun = await run_annotation_feedback_cycle(
            tenant_id=test_tenant_id,
            argo_url="http://argo:2746",
            automation_rules=rules,
            config_manager=create_default_config_manager(),  # fresh manager, same store
            http_client=argo,
            dataset_store=real_provider.datasets,
            workflow_template=self.OPTIMIZATION_TEMPLATE,
            force=True,
        )
        assert rerun["agents"]["search"]["action"] == "cooldown"
        assert len(argo.posts) == 1
