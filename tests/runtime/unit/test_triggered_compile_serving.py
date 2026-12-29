"""Triggered-mode compiles must WIN a held-out eval before serving.

The compile used to promote every result straight to the ACTIVE artefact —
a recompile that produced worse prompts went live un-gated. Serving now goes
through ``ArtifactManager.promote_if_better``: the candidate is scored against
the currently-active baseline on held-out positives (token-F1 to the labeled
output) plus known-bad probes (reward for NOT reproducing a failing output),
and only a win by at least ``optimization_improvement_threshold`` flips
active. Rejections land in the experiments ledger, not in production.
"""

from __future__ import annotations

from types import SimpleNamespace

import pandas as pd
import pytest

from cogniverse_agents.optimizer.artifact_manager import PromotionGate
from cogniverse_runtime.optimization_cli import (
    _SERVE_TARGET,
    _optimize_agent,
    _probe_set_score,
    _serve_compiled_prompts,
    _split_train_holdout,
    _token_f1,
)

pytestmark = [pytest.mark.unit, pytest.mark.ci_fast]

GATE = PromotionGate(improvement_threshold=0.05, gap_share=0.5, skip_above_score=0.95)


class _GateRecordingManager:
    """Records the promote_if_better call the serving path must make."""

    def __init__(self, promote=True):
        self.promote = promote
        self.gate_calls = []

    async def promote_if_better(
        self,
        agent_type,
        candidate_prompts,
        candidate_demos,
        baseline_score,
        candidate_score,
        *,
        gate=None,
        max_score=None,
        serve_versioned=False,
        optimizer="unknown",
        train_examples=None,
        **kwargs,
    ):
        self.gate_calls.append(
            {
                "agent_type": agent_type,
                "candidate_prompts": candidate_prompts,
                "baseline_score": baseline_score,
                "candidate_score": candidate_score,
                "gate": gate,
                "max_score": max_score,
                "serve_versioned": serve_versioned,
                "unexpected": kwargs,
            }
        )
        extras = {"served_version": 7} if self.promote else {}
        return SimpleNamespace(promoted=self.promote, extra_metrics=extras)


def _compiled(instructions="Optimized: rank by intent.", agent_name="search"):
    """A served module whose predictor carries the given instructions."""
    from cogniverse_runtime.optimization_cli import _served_module

    module = _served_module(agent_name)
    for _, predictor in module.named_predictors():
        predictor.signature = predictor.signature.with_instructions(instructions)
    return module


_MODULE_PATH = {
    "SearchOptimizationModule": "cogniverse_agents.search_agent.SearchOptimizationModule",
    "SummarizationModule": "cogniverse_agents.summarizer_agent.SummarizationModule",
    "ReportGenerationModule": (
        "cogniverse_agents.detailed_report_agent.ReportGenerationModule"
    ),
}


def _expected_state(module):
    """The exact payload the serving path must publish for ``module``."""
    import json

    import dspy

    return json.dumps(
        {
            "dspy_version": dspy.__version__,
            "module": _MODULE_PATH[type(module).__name__],
            "state": json.loads(json.dumps(module.dump_state())),
        }
    )


def test_serve_target_maps_compile_names_to_dispatch_agents():
    assert _SERVE_TARGET == {
        "search": ("search_agent", "search_optimizer"),
        "summary": ("summarizer_agent", "summarizer"),
        "report": ("detailed_report_agent", "report_generator"),
        "cited_answer": ("cited_answer_agent", "writer"),
    }


class TestEvalPrimitives:
    def test_token_f1_exact_values(self):
        assert _token_f1("rank results by intent", "rank results by intent") == 1.0
        assert _token_f1("alpha beta", "gamma delta") == 0.0
        assert _token_f1("quick brown fox", "brown fox jumps") == pytest.approx(2 / 3)
        assert _token_f1("", "anything") == 0.0
        assert _token_f1("x", "") == 0.0

    def test_split_train_holdout_deterministic(self):
        assert _split_train_holdout(list(range(8))) == ([0, 1, 2, 3, 4, 5], [6, 7])
        assert _split_train_holdout([1, 2, 3]) == ([1, 2], [3])
        assert _split_train_holdout([1, 2]) == ([1], [2])
        assert _split_train_holdout([1]) == ([1], [])
        assert _split_train_holdout([]) == ([], [])

    def test_probe_score_is_token_f1_against_the_served_output_field(self):
        from cogniverse_runtime.optimization_cli import _probe_score

        pred = SimpleNamespace(enhanced_query="red kite footage")
        assert _probe_score(pred, "red kite footage", "search") == 1.0
        assert _probe_score(pred, "kite footage clips", "search") == pytest.approx(
            2 / 3
        )
        assert _probe_score(SimpleNamespace(enhanced_query=""), "", "search") == 0.0
        assert _probe_score(pred, "", "search") == 1.0

    def test_probe_set_scores_exact_for_summary(self):
        import dspy

        def _example(label):
            return dspy.Example(
                content="c",
                query="q",
                summary_type="comprehensive",
                keyframes=[],
                summary=label,
                key_points="[]",
                confidence_score="0.9",
            ).with_inputs("content", "query", "summary_type", "keyframes")

        class _StubModule:
            def __init__(self, outputs):
                self.outputs = list(outputs)
                self.calls = []

            def __call__(self, **kwargs):
                self.calls.append(kwargs)
                return SimpleNamespace(summary=self.outputs.pop(0))

        holdout = [_example("alpha beta"), _example("gamma delta")]
        negatives = [
            (
                {
                    "content": "{}",
                    "query": "q",
                    "summary_type": "comprehensive",
                    "keyframes": [],
                },
                "bad output text",
            )
        ]
        # baseline: exact on ex1, miss on ex2, echoes the known-bad output.
        baseline = _StubModule(["alpha beta", "wrong stuff here", "bad output text"])
        # candidate: exact on both, diverges from the known-bad output.
        candidate = _StubModule(["alpha beta", "gamma delta", "good different text"])

        b = _probe_set_score(baseline, holdout, negatives, "summary")
        c = _probe_set_score(candidate, holdout, negatives, "summary")

        assert b == pytest.approx((1.0 + 0.0 + 0.0) / 3)
        assert c == pytest.approx((1.0 + 1.0 + 2 / 3) / 3)
        # Both modules saw the same three input sets, holdout first, each one
        # exactly the served signature's input fields.
        assert baseline.calls == candidate.calls
        assert [sorted(call) for call in baseline.calls] == [
            ["content", "keyframes", "query", "summary_type"]
        ] * 3
        assert baseline.calls[2]["content"] == "{}"

    def test_probe_set_score_search_uses_the_served_enhanced_query(self):
        class _StubModule:
            def __init__(self, preds):
                self.preds = list(preds)
                self.calls = []

            def __call__(self, **kwargs):
                self.calls.append(kwargs)
                return self.preds.pop(0)

        negatives = [
            (
                {"query": "previously failing query", "modality": "video", "top_k": 10},
                "stale rewritten query",
            )
        ]
        baseline = _StubModule(
            [SimpleNamespace(enhanced_query="stale rewritten query")]
        )
        candidate = _StubModule([SimpleNamespace(enhanced_query="red kite footage")])

        b = _probe_set_score(baseline, [], negatives, "search")
        c = _probe_set_score(candidate, [], negatives, "search")

        assert b == 0.0
        assert c == 1.0
        assert baseline.calls == [
            {"query": "previously failing query", "modality": "video", "top_k": 10}
        ]

    def test_probe_set_score_refuses_an_empty_probe_set(self):
        with pytest.raises(ValueError) as raised:
            _probe_set_score(object(), [], [], "search")
        assert str(raised.value) == "no probes to score the search module on"


class TestGatedServing:
    @pytest.mark.asyncio
    async def test_winning_scores_serve_through_the_gate(self):
        am = _GateRecordingManager(promote=True)
        compiled = _compiled()

        result = await _serve_compiled_prompts(
            am,
            "search",
            compiled,
            baseline_score=0.40,
            candidate_score=0.60,
            gate=GATE,
        )

        assert len(am.gate_calls) == 1
        call = am.gate_calls[0]
        assert call["agent_type"] == "search_agent"
        assert call["candidate_prompts"] == {
            "__dspy_module__": _expected_state(compiled)
        }
        assert call["baseline_score"] == 0.40
        assert call["candidate_score"] == 0.60
        assert call["gate"] == GATE
        assert call["max_score"] == 1.0
        assert call["unexpected"] == {}
        assert call["serve_versioned"] is True
        assert result == {
            "served_agent": "search_agent",
            "version": 7,
            "active": True,
            "promoted": True,
            "baseline_score": 0.40,
            "candidate_score": 0.60,
        }

    @pytest.mark.asyncio
    async def test_losing_scores_do_not_serve(self):
        am = _GateRecordingManager(promote=False)

        result = await _serve_compiled_prompts(
            am,
            "search",
            _compiled(),
            baseline_score=0.60,
            candidate_score=0.40,
            gate=GATE,
        )

        assert len(am.gate_calls) == 1
        assert result == {
            "served_agent": "search_agent",
            "version": None,
            "active": False,
            "promoted": False,
            "baseline_score": 0.60,
            "candidate_score": 0.40,
        }

    @pytest.mark.asyncio
    async def test_no_eval_material_does_not_promote(self):
        am = _GateRecordingManager(promote=True)

        result = await _serve_compiled_prompts(am, "search", _compiled(), gate=GATE)

        assert am.gate_calls == []
        assert result == {
            "served_agent": "search_agent",
            "version": None,
            "active": False,
            "promoted": False,
            "reason": "no_eval_material",
        }

    @pytest.mark.asyncio
    async def test_summary_maps_to_summarizer_predictor(self):
        am = _GateRecordingManager(promote=True)

        compiled = _compiled("Be concise.", agent_name="summary")
        await _serve_compiled_prompts(
            am,
            "summary",
            compiled,
            baseline_score=0.3,
            candidate_score=0.9,
            gate=GATE,
        )

        assert am.gate_calls[0]["agent_type"] == "summarizer_agent"
        assert am.gate_calls[0]["candidate_prompts"] == {
            "__dspy_module__": _expected_state(compiled)
        }
        assert '"Be concise."' in _expected_state(compiled)

    @pytest.mark.asyncio
    async def test_no_module_state_serves_nothing(self):
        am = _GateRecordingManager()
        compiled = SimpleNamespace(dump_state=lambda: {})

        result = await _serve_compiled_prompts(
            am,
            "report",
            compiled,
            baseline_score=0.1,
            candidate_score=0.9,
            gate=GATE,
        )

        assert result is None
        assert am.gate_calls == []


class TestNoPositiveExamples:
    @pytest.mark.asyncio
    async def test_too_few_failures_to_reflect_reports_negative_count(
        self, monkeypatch
    ):
        """An all-failure agent must say WHY it was skipped — the operator
        needs the discarded negative count and that there was not enough signal
        to reflect, not a generic no-data shrug. With reflective recompile on by
        default, 3 failures fall below the reflect threshold."""
        from cogniverse_agents.routing.config import (
            AutomationRulesConfig,
            OptimizationTriggersConfig,
        )

        monkeypatch.setattr(
            "cogniverse_runtime.quality_monitor_cli._load_automation_rules",
            lambda tenant_id, config_manager=None: AutomationRulesConfig(
                optimization_triggers=OptimizationTriggersConfig(
                    min_reflective_failures=10
                )
            ),
        )
        low = pd.DataFrame(
            [{"query": f"q{i}", "output": "{}", "score": 0.3} for i in range(3)]
        )

        result = await _optimize_agent(
            agent_name="search",
            low_scoring_df=low,
            high_scoring_df=pd.DataFrame(),
            llm_endpoint=None,
            config_manager=None,
            telemetry_provider=None,
            tenant_id="acme:acme",
        )

        assert result == {
            "status": "skipped",
            "reason": "insufficient_failures_to_reflect",
            "negative_examples": 3,
        }


class TestPromotionGateKnobs:
    def test_reads_the_shipped_values_from_config(self):
        """The acceptance gate reads ``optimization_improvement_threshold``,
        ``optimization_gap_share`` and ``optimization_skip_above_score``
        through the real config path; the shipped config carries 0.05, 0.5
        and 0.95."""
        from cogniverse_foundation.config.manager import ConfigManager
        from cogniverse_runtime.optimization_cli import _promotion_gate_from_config
        from tests.utils.memory_store import InMemoryConfigStore

        store = InMemoryConfigStore()
        store.initialize()
        cm = ConfigManager(store=store)

        assert _promotion_gate_from_config("acme:acme", config_manager=cm) == GATE


@pytest.mark.parametrize("agent_name", ["search", "summary", "report", "cited_answer"])
def test_triggered_compile_uses_the_served_signature(agent_name):
    from cogniverse_agents.cited_answer_agent import CitedAnswerSignature
    from cogniverse_agents.detailed_report_agent import ReportGenerationSignature
    from cogniverse_agents.search_agent import SearchOptimizationSignature
    from cogniverse_agents.summarizer_agent import SummaryGenerationSignature
    from cogniverse_runtime.optimization_cli import (
        _SERVE_TARGET,
        _served_module,
        _signature_for_agent,
    )

    expected = {
        "search": SearchOptimizationSignature,
        "summary": SummaryGenerationSignature,
        "report": ReportGenerationSignature,
        "cited_answer": CitedAnswerSignature,
    }[agent_name]
    assert _signature_for_agent(agent_name) is expected
    module = _served_module(agent_name)
    _, predictor_attr = _SERVE_TARGET[agent_name]
    predictor = getattr(module, predictor_attr)
    inner = getattr(predictor, "predict", predictor)
    assert set(expected.input_fields) <= set(inner.signature.input_fields)
    assert set(expected.output_fields) <= set(inner.signature.output_fields)


@pytest.mark.asyncio
async def test_triggered_publishes_the_complete_compiled_module_state():
    import json

    import dspy
    from dspy.teleprompt import BootstrapFewShot

    from cogniverse_agents.summarizer_agent import SummarizationModule

    example = dspy.Example(
        content="Saturn has rings.",
        query="Describe Saturn",
        summary_type="brief",
        keyframes=[],
        summary="Saturn has rings.",
        key_points="rings",
        confidence_score="1.0",
    ).with_inputs("content", "query", "summary_type", "keyframes")
    compiled = BootstrapFewShot(max_bootstrapped_demos=0, max_labeled_demos=1).compile(
        SummarizationModule(), trainset=[example]
    )
    expected = json.loads(json.dumps(compiled.dump_state()))
    assert expected["summarizer.predict"]["demos"] == [dict(example)]
    manager = _GateRecordingManager()
    result = await _serve_compiled_prompts(
        manager,
        "summary",
        compiled,
        baseline_score=0.0,
        candidate_score=1.0,
        gate=GATE,
    )
    assert result["promoted"] is True
    assert manager.gate_calls[0]["candidate_prompts"] == {
        "__dspy_module__": json.dumps(
            {
                "dspy_version": dspy.__version__,
                "module": "cogniverse_agents.summarizer_agent.SummarizationModule",
                "state": expected,
            }
        )
    }


def _payload_for(
    state, module="cogniverse_agents.summarizer_agent.SummarizationModule"
):
    """A published compiled-module payload carrying ``state``."""
    import json

    import dspy

    return json.dumps(
        {"dspy_version": dspy.__version__, "module": module, "state": state},
        sort_keys=True,
    )


@pytest.mark.asyncio
async def test_compiled_module_overlay_isolated_across_concurrent_requests():
    import asyncio
    import json

    from cogniverse_agents.memory_aware_mixin import MemoryAwareMixin
    from cogniverse_agents.summarizer_agent import SummarizationModule
    from cogniverse_core.agents.base import _dispatched_prompt_overlay

    module = SummarizationModule()
    stock = json.loads(json.dumps(module.dump_state()))
    ready = asyncio.Event()
    arrivals = 0

    async def request(label):
        nonlocal arrivals
        state = json.loads(json.dumps(stock))
        state["summarizer.predict"]["signature"]["instructions"] = f"Answer {label}."
        state["summarizer.predict"]["demos"] = [{"content": label, "summary": label}]
        agent = MemoryAwareMixin()
        agent.set_dispatched_artefact(
            {"prompts": {"__dspy_module__": _payload_for(state)}}
        )
        arrivals += 1
        if arrivals == 2:
            ready.set()
        await ready.wait()
        with _dispatched_prompt_overlay(agent, module) as consumed:
            assert consumed.dump_state() == state
        return state["summarizer.predict"]["demos"]

    assert await asyncio.gather(request("Saturn"), request("Jupiter")) == [
        [{"content": "Saturn", "summary": "Saturn"}],
        [{"content": "Jupiter", "summary": "Jupiter"}],
    ]
    assert module.dump_state() == stock


def test_corrupt_compiled_module_overlay_raises():
    import json

    from cogniverse_agents.memory_aware_mixin import MemoryAwareMixin
    from cogniverse_agents.summarizer_agent import SummarizationModule
    from cogniverse_core.agents.base import _dispatched_prompt_overlay

    agent = MemoryAwareMixin()
    agent.set_dispatched_artefact({"prompts": {"__dspy_module__": "{"}})
    with pytest.raises(json.JSONDecodeError):
        with _dispatched_prompt_overlay(agent, SummarizationModule()):
            pytest.fail("Corrupt compiled state was accepted")


class _BaselineManager(_GateRecordingManager):
    """A gate manager whose active artifact is whatever ``prompts`` holds."""

    def __init__(self, prompts, promote=True):
        super().__init__(promote=promote)
        self.prompts = prompts
        self.load_calls = []

    async def load_prompts(self, agent_type):
        self.load_calls.append(agent_type)
        return self.prompts


class TestBaselineReconstruction:
    def test_stock_agent_has_no_active_payload(self):
        from cogniverse_runtime.optimization_cli import _active_compiled_payload

        assert _active_compiled_payload(None) is None
        assert _active_compiled_payload({}) is None

    def test_compiled_payload_is_returned_verbatim(self):
        from cogniverse_runtime.optimization_cli import _active_compiled_payload

        payload = _expected_state(_compiled())
        assert (
            _active_compiled_payload({"__dspy_module__": payload, "noise": ""})
            == payload
        )

    def test_predictor_keyed_active_prompts_refuse_the_baseline(self):
        from cogniverse_runtime.optimization_cli import (
            BaselineNotReconstructableError,
            _active_compiled_payload,
        )

        with pytest.raises(BaselineNotReconstructableError) as excinfo:
            _active_compiled_payload(
                {"summarizer": "Summarize tersely.", "report_generator": "Report."}
            )
        assert str(excinfo.value) == (
            "active prompts carry ['report_generator', 'summarizer'] and no "
            "__dspy_module__; the baseline cannot be rebuilt"
        )

    @pytest.mark.asyncio
    async def test_predictor_keyed_active_artifact_refuses_the_pre_score(self):
        """A tenant whose active artifact predates the compiled-state contract
        must not be scored against a silently stock baseline."""
        from cogniverse_runtime.optimization_cli import (
            BaselineNotReconstructableError,
            _score_served_or_skip,
        )

        manager = _BaselineManager({"summarizer": "Summarize tersely."})

        with pytest.raises(BaselineNotReconstructableError) as raised:
            await _score_served_or_skip(
                manager,
                "summary",
                [object()],
                [],
                None,
                GATE,
                "t1",
                4,
            )

        assert str(raised.value) == (
            "active prompts carry ['summarizer'] and no __dspy_module__; "
            "the baseline cannot be rebuilt"
        )
        assert manager.load_calls == ["summarizer_agent"]
        assert manager.gate_calls == []

    @pytest.mark.asyncio
    async def test_without_probes_nothing_is_scored_and_nothing_is_skipped(self):
        from cogniverse_runtime.optimization_cli import _score_served_or_skip

        manager = _BaselineManager(None)

        assert await _score_served_or_skip(
            manager, "summary", [], [], None, GATE, "t1", 4
        ) == (None, None)
        assert manager.load_calls == []


class TestPublishedStateCompatibility:
    def test_published_payload_loads_into_a_fresh_served_module(self):
        import json

        from cogniverse_core.agents.base import load_compiled_module_state
        from cogniverse_runtime.optimization_cli import _served_module

        compiled = _compiled("Rank by intent.", agent_name="summary")
        payload = _expected_state(compiled)
        fresh = _served_module("summary")

        load_compiled_module_state(fresh, payload)

        assert fresh.dump_state() == compiled.dump_state()
        assert json.loads(payload)["module"] == (
            "cogniverse_agents.summarizer_agent.SummarizationModule"
        )

    def test_state_for_another_module_is_refused_by_name(self):
        from cogniverse_core.agents.base import load_compiled_module_state
        from cogniverse_runtime.optimization_cli import _served_module

        payload = _expected_state(_compiled(agent_name="summary"))

        with pytest.raises(ValueError) as excinfo:
            load_compiled_module_state(_served_module("search"), payload)

        assert str(excinfo.value) == (
            "compiled module state was produced for "
            "cogniverse_agents.summarizer_agent.SummarizationModule, not "
            "cogniverse_agents.search_agent.SearchOptimizationModule"
        )

    @pytest.mark.asyncio
    async def test_unloadable_state_fails_the_promotion_not_the_request(
        self, monkeypatch
    ):
        import dspy

        from cogniverse_agents.summarizer_agent import SummarizationModule

        monkeypatch.setattr(
            SummarizationModule, "dump_state", lambda self: {"unexpected": {}}
        )
        manager = _GateRecordingManager(promote=True)

        with pytest.raises(ValueError) as excinfo:
            await _serve_compiled_prompts(
                manager,
                "summary",
                SummarizationModule(),
                baseline_score=0.0,
                candidate_score=1.0,
                gate=GATE,
            )

        assert str(excinfo.value) == (
            "compiled module state for "
            "cogniverse_agents.summarizer_agent.SummarizationModule published by "
            f"dspy {dspy.__version__} is not loadable by dspy {dspy.__version__}: "
            "KeyError: 'summarizer.predict'"
        )
        assert manager.gate_calls == []


@pytest.mark.unit
@pytest.mark.ci_fast
class TestReportTrainingLabels:
    """A recorded report teaches the lists it recorded and no others."""

    def test_a_recorded_report_labels_its_lists(self):
        from cogniverse_runtime.optimization_cli import _served_labels

        output = {
            "executive_summary": "Port 8090.",
            "key_findings": ["The notes name it."],
            "recommendations": ["Check the firewall."],
            "detailed_findings": [{"finding": "Analyzed 2 results"}],
        }
        assert _served_labels("report", "q", output, 0.9) == {
            "executive_summary": "Port 8090.",
            "key_findings": ["The notes name it."],
            "recommendations": ["Check the firewall."],
        }

    def test_a_row_without_findings_teaches_none(self):
        from cogniverse_runtime.optimization_cli import _served_example

        example = _served_example(
            "report", "q", {"executive_summary": "Port 8090.", "recommendations": []}, 1
        )
        assert example.labels().toDict() == {
            "executive_summary": "Port 8090.",
            "recommendations": [],
        }
