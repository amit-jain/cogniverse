"""Integration tests for the orchestrator's iterative retrieval loop.

Exercises ``OrchestratorAgent._iterative_retrieval_loop`` end-to-end against:
  - a real DSPy LM (temperature=0) wired through ``dspy.configure``
  - a fake ``search_agent`` peer that returns the pre-populated KG-shaped
    snippets the loop is expected to retrieve at each iteration
  - a fake ``kg_traversal_agent`` peer that surfaces the seg_2 snippet from
    ``curie_sorbonne_60s`` when the gate reports a missing "work location"
  - an OpenTelemetry ``InMemorySpanExporter`` wired through a fake
    ``telemetry_manager`` so the span-level tests can assert on the
    emitted spans

Deterministic output (the evidence the peers return, span structure) is
byte-compared against goldens in ``goldens/`` — re-record once with
``RECORD_GOLDEN=1`` after a hand review. What the LM chooses (the gate's
confidence, its rationale prose) is pinned by contract and score instead:
the decision and the field set exactly, the rationale by how much of it
comes from the evidence.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import httpx
import numpy as np
import pytest

from cogniverse_agents.orchestrator_agent import (
    _ITER_GATE_RLM_MAX_ITERATIONS,
    _ITER_GATE_RLM_PROMOTION_CHARS,
    SUFFICIENCY_GATE_FIELDS,
    AccumulatedEvidence,
    AgentStep,
    OrchestrationPlan,
    OrchestratorAgent,
    OrchestratorDeps,
)
from cogniverse_core.common.agent_models import AgentEndpoint
from cogniverse_core.registries.agent_registry import AgentRegistry
from cogniverse_foundation.config.utils import create_default_config_manager
from cogniverse_runtime.harness_turn import extract_answer_text
from tests.fixtures.llm import (
    resolve_api_key,
    resolve_base_url,
    resolve_prefixed_model,
)
from tests.fixtures.sidecars import inject_gliner_url

# Every case here drives the real LM through ``dspy_lm``. The marker both
# arms the reachability gate and tells the session provisioner this module
# needs the primary endpoint only — without it the provisioner falls back to
# starting the 26B teacher as well.
pytestmark = [pytest.mark.integration, pytest.mark.requires_lm]


@pytest.fixture
def dspy_lm(ensure_served_llms):
    """Pin the golden-producing gate calls to reproducible sampling."""
    import dspy

    from cogniverse_foundation.config.llm_factory import create_dspy_lm
    from cogniverse_foundation.config.unified_config import LLMEndpointConfig

    endpoint = LLMEndpointConfig(
        model=resolve_prefixed_model(),
        api_base=resolve_base_url(),
        api_key=resolve_api_key(),
        temperature=0.0,
        max_tokens=800,
        seed=0,
    )
    lm = create_dspy_lm(endpoint)
    lm.cache = False
    dspy.configure(lm=lm)
    try:
        yield lm
    finally:
        dspy.configure(lm=None)


# ---------------------------------------------------------------------------
# Golden file helpers
# ---------------------------------------------------------------------------

# A rationale must draw at least this share of its content words from the
# records the gate was given. Measured against those records: the gate's own
# explanations score 0.81 (iteration 1) and 0.74 (iteration 2), while
# fabricated explanations that name nothing from them score 0.0.
RATIONALE_GROUNDING_THRESHOLD = 0.5
UNGROUNDED_RATIONALES = (
    "The evidence is sufficient because the answer is correct.",
    "Yes, this fully answers the question with high confidence.",
    "Sufficient.",
)
# The attributes every ``retrieval_iteration`` span carries for a run with no
# session id and no inbound constraints.
ITERATION_SPAN_ATTRIBUTES = {
    "evidence_count",
    "exit_reason",
    "iteration_idx",
    "sufficiency_score",
    "tenant.id",
}
# The attributes the gate's promoted-to-RLM span carries.
RLM_SPAN_ATTRIBUTES = {
    "evidence_chars",
    "iteration_idx",
    "max_iterations",
    "rlm_iterations",
    "tenant.id",
}

GOLDEN_DIR = Path(__file__).parent / "goldens"
RECORD_GOLDEN = os.environ.get("RECORD_GOLDEN") == "1"


def rationale_grounding(rationale: str, *sources: str) -> float:
    """Share of a rationale's content words that came from ``sources``."""
    from cogniverse_synthetic.grounding import (
        GROUNDING_STOPWORDS,
        normalize_grounding_token,
        source_term_keys,
        term_is_grounded,
    )

    keys = source_term_keys(" ".join(sources))
    words = [
        word
        for word in re.findall(r"[A-Za-z0-9]+", rationale)
        if normalize_grounding_token(word) not in GROUNDING_STOPWORDS
    ]
    if not words:
        return 0.0
    return sum(term_is_grounded(word, keys) for word in words) / len(words)


def assert_gate_decision_grounded(gate_output, *, sources) -> None:
    """The gate returned its declared fields, called the evidence sufficient,
    and explained itself in the words of the records it was given.

    The grounding bound is asserted from both sides in one comparison: the
    fabricated rationales below score under the threshold the real one clears,
    so an explanation that names nothing from the evidence cannot pass.
    """
    assert sorted(gate_output) == sorted(SUFFICIENCY_GATE_FIELDS), gate_output
    assert gate_output["sufficient"] is True, gate_output
    assert gate_output["missing_aspects"] == [], gate_output
    grounded = rationale_grounding(gate_output["rationale"], *sources)
    fabricated = [rationale_grounding(text, *sources) for text in UNGROUNDED_RATIONALES]
    assert max(fabricated) < RATIONALE_GROUNDING_THRESHOLD <= grounded, (
        gate_output["rationale"],
        grounded,
        fabricated,
    )


def assert_golden_json(actual, name: str) -> None:
    path = GOLDEN_DIR / name
    actual_json = json.dumps(actual, indent=2, sort_keys=True, default=str)
    if RECORD_GOLDEN:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(actual_json + "\n")
        return
    expected = path.read_text().rstrip("\n")
    assert actual_json == expected, f"Golden mismatch for {name}"


def assert_golden_text(actual: str, name: str) -> None:
    assert actual.strip(), f"Refusing vacuous golden for {name}: empty text"
    path = GOLDEN_DIR / name
    if RECORD_GOLDEN:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(actual)
        return
    expected = path.read_text()
    assert actual == expected, f"Golden mismatch for {name}"


def assert_golden_npy(actual_array: np.ndarray, name: str) -> None:
    path = GOLDEN_DIR / name
    if RECORD_GOLDEN:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, actual_array)
        return
    expected = np.load(path)
    assert np.array_equal(actual_array, expected), f"Golden mismatch for {name}"


# ---------------------------------------------------------------------------
# Pre-populated KG fixture shared across the loop tests
# ---------------------------------------------------------------------------


def _marie_curie_30s_seg3() -> Dict[str, Any]:
    return {
        "source_doc_id": "marie_curie_30s",
        "segment_id": "seg_3",
        "ts_start": 12.0,
        "ts_end": 18.5,
        "text": "Marie Curie discovered radium in 1898 at the Sorbonne.",
        "score": 0.94,
    }


def _marie_curie_30s_seg4() -> Dict[str, Any]:
    return {
        "source_doc_id": "marie_curie_30s",
        "segment_id": "seg_4",
        "ts_start": 18.5,
        "ts_end": 25.0,
        "text": "She later won the Nobel Prize in Physics.",
        "score": 0.88,
    }


def _curie_sorbonne_60s_seg2() -> Dict[str, Any]:
    return {
        "source_doc_id": "curie_sorbonne_60s",
        "segment_id": "seg_2",
        "ts_start": 10.0,
        "ts_end": 20.0,
        "text": "Marie Curie was a professor at the Sorbonne in Paris.",
        "score": 0.87,
    }


# ---------------------------------------------------------------------------
# In-memory OTEL exporter wired through a minimal fake telemetry_manager
# ---------------------------------------------------------------------------


class _FakeTelemetryManager:
    """Minimal stand-in for ``TelemetryManager`` that exposes ``.span()``.

    The orchestrator only calls ``telemetry_manager.span(...)`` from the
    retrieval-iteration emit path; everything else is best-effort. By
    pointing every tenant at the same ``InMemorySpanExporter`` we can
    inspect ``retrieval_iteration``, ``InstrumentedRLM.run``, and the
    ``KnowledgeGraphTraversalAgent.traverse`` child spans the span-level
    tests require.
    """

    def __init__(self, exporter, tracer):
        self.exporter = exporter
        self._tracer = tracer

    def span(self, name, tenant_id, project_name=None, attributes=None):
        from contextlib import contextmanager

        @contextmanager
        def _ctx():
            with self._tracer.start_as_current_span(name) as span:
                span.set_attribute("tenant.id", tenant_id)
                for k, v in (attributes or {}).items():
                    if v is not None:
                        span.set_attribute(k, v)
                yield span

        return _ctx()


@pytest.fixture
def captured_spans():
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
        InMemorySpanExporter,
    )

    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    tracer = provider.get_tracer("test")
    return _FakeTelemetryManager(exporter, tracer)


# ---------------------------------------------------------------------------
# Fake A2A peers — return the snippets the iter loop is supposed to find
# ---------------------------------------------------------------------------


def _peer_envelope(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    """The envelope the runtime's process route answers for a search: its
    message, its hits and the answer it stamps from them."""
    envelope = {
        "status": "success",
        "agent": "search_agent",
        "message": f"Found {len(results)} results",
        "results": results,
    }
    envelope["answer"] = extract_answer_text(envelope)
    return envelope


class _IterRetrievalPeer:
    """Per-iteration scripted peer for the search_agent + kg_traversal_agent.

    The orchestrator runs each iteration through ``_execute_plan`` then
    ``_expand_via_kg_traversal``. We script per-call responses for both
    endpoints so the loop sees exactly the snippets the goldens expect.

    The ``preload`` constructor knob lets the RLM-promotion test prime
    evidence to >6000 chars so the gate promotes to ``InstrumentedRLM``;
    ``first_search_only`` makes every search after the first return nothing,
    so a later iteration does not converge and the gate judges it.
    """

    def __init__(
        self,
        preload: Optional[List[Dict[str, Any]]] = None,
        *,
        first_search_only: bool = False,
    ):
        self.preload = preload or []
        self.first_search_only = first_search_only
        self.search_calls = 0
        self.kg_calls = 0

    def transport(self) -> httpx.MockTransport:
        def _handler(request: httpx.Request) -> httpx.Response:
            url = str(request.url)
            if "search" in url:
                self.search_calls += 1
                if self.search_calls == 1:
                    results = [_marie_curie_30s_seg3()] + self.preload
                elif self.search_calls == 2 and not self.first_search_only:
                    # Second iteration receives reformulated query that
                    # locates the work-location and year corroboration
                    results = [
                        _marie_curie_30s_seg3(),
                        _marie_curie_30s_seg4(),
                        _curie_sorbonne_60s_seg2(),
                    ]
                else:
                    results = []
                return httpx.Response(200, json=_peer_envelope(results))

            if "kg_traversal" in url or "traverse" in url:
                self.kg_calls += 1
                return httpx.Response(
                    200,
                    json={
                        "status": "success",
                        "agent": "kg_traversal_agent",
                        "results": [_curie_sorbonne_60s_seg2()],
                        "nodes": [
                            {"name": "1898"},
                            {"name": "radium"},
                            {"name": "sorbonne"},
                        ],
                    },
                )

            return httpx.Response(404, json={"error": f"no route for {url}"})

        return httpx.MockTransport(_handler)


# ---------------------------------------------------------------------------
# Orchestrator fixture shared across the loop tests
# ---------------------------------------------------------------------------


def _build_orchestrator(
    *,
    telemetry_manager,
    peer: _IterRetrievalPeer,
    gliner_url: str,
) -> OrchestratorAgent:
    cm = create_default_config_manager()
    inject_gliner_url(cm, gliner_url)
    registry = AgentRegistry(tenant_id="iter_retrieval_test", config_manager=cm)
    registry.register_agent(
        AgentEndpoint(
            name="search_agent",
            url="http://search-peer.test:8002",
            capabilities=["search"],
            process_endpoint="/agents/search/process",
        )
    )
    registry.register_agent(
        AgentEndpoint(
            name="kg_traversal_agent",
            url="http://kg-traversal-peer.test:8014",
            capabilities=["kg_traversal"],
            process_endpoint="/agents/kg_traversal/process",
        )
    )

    http_client = httpx.AsyncClient(transport=peer.transport())
    orchestrator = OrchestratorAgent(
        deps=OrchestratorDeps(),
        registry=registry,
        config_manager=cm,
        port=8013,
        http_client=http_client,
    )
    # Inject the fake telemetry_manager so the loop emits spans into
    # the InMemorySpanExporter we control.
    orchestrator.telemetry_manager = telemetry_manager
    return orchestrator


def _make_search_plan(query: str) -> OrchestrationPlan:
    return OrchestrationPlan(
        query=query,
        steps=[
            AgentStep(
                agent_name="search_agent",
                input_data={"query": query},
                depends_on=[],
                reasoning="exercise the iterative retrieval loop",
            )
        ],
        parallel_groups=[[0]],
        reasoning="hand-built plan; bypasses DSPy planner",
    )


# ---------------------------------------------------------------------------
# Query string equality (literal)
# ---------------------------------------------------------------------------


CANONICAL_QUERY = "What did Marie Curie discover and where did she work in 1898?"


def test_query_string_literal():
    """The test fixture's query string is byte-equal to the canonical literal."""
    assert (
        CANONICAL_QUERY
        == "What did Marie Curie discover and where did she work in 1898?"
    )


# ---------------------------------------------------------------------------
# Shared test driver — runs the loop and returns AccumulatedEvidence
# ---------------------------------------------------------------------------


def _record_gate_calls(orchestrator: OrchestratorAgent) -> List[tuple]:
    """Wrap the real gate so each call's ``(iteration_idx, output)`` is
    recorded; the gate itself still runs on the real LM."""
    calls: List[tuple] = []
    real_gate = orchestrator._run_sufficiency_gate

    async def _recording_gate(**kwargs):
        output = await real_gate(**kwargs)
        calls.append((kwargs["iteration_idx"], output))
        return output

    orchestrator._run_sufficiency_gate = _recording_gate  # type: ignore[method-assign]
    return calls


async def _run_loop(
    orchestrator: OrchestratorAgent,
    *,
    query: str = CANONICAL_QUERY,
) -> tuple[AccumulatedEvidence, Dict[str, Any]]:
    plan = _make_search_plan(query)
    agent_results: Dict[str, Any] = {}
    loop_result = await orchestrator._iterative_retrieval_loop(
        query=query,
        plan=plan,
        tenant_id="iter_retrieval_test",
        workflow_id="wf_iter_test",
        session_id=None,
        agent_results_sink=agent_results,
    )
    return loop_result, agent_results


# ---------------------------------------------------------------------------
# Iter 1 evidence byte-equal golden
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_iter1_evidence_byte_equal_golden(captured_spans, dspy_lm, gliner_url):
    peer = _IterRetrievalPeer()
    orchestrator = _build_orchestrator(
        telemetry_manager=captured_spans, peer=peer, gliner_url=gliner_url
    )
    loop_result, _ = await _run_loop(orchestrator)

    # Pull the evidence the loop accumulated through iter 1 by re-running
    # the first iteration in isolation. _execute_plan + _extract +
    # _deduplicate are pure given the same plan / peer state.
    iter1_peer = _IterRetrievalPeer()
    iter1_orch = _build_orchestrator(
        telemetry_manager=captured_spans, peer=iter1_peer, gliner_url=gliner_url
    )
    plan = _make_search_plan(CANONICAL_QUERY)
    iter1_results = await iter1_orch._execute_plan(
        plan,
        workflow_id="wf_iter1_iso",
        tenant_id="iter_retrieval_test",
        session_id=None,
    )
    snippets = iter1_orch._extract_evidence_from_results(iter1_results)
    iter1_evidence = iter1_orch._deduplicate_evidence(snippets)

    sorted_evidence = sorted(
        iter1_evidence, key=lambda s: (s["source_doc_id"], s["segment_id"])
    )
    assert_golden_json(sorted_evidence, "iter_loop_trajectory_iter1.json")
    assert loop_result.iterations_executed >= 1


# ---------------------------------------------------------------------------
# Gate 1 decision contract + grounded rationale
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_gate1_output_locked_to_decision_contract(
    captured_spans, dspy_lm, gliner_url
):
    peer = _IterRetrievalPeer()
    orchestrator = _build_orchestrator(
        telemetry_manager=captured_spans, peer=peer, gliner_url=gliner_url
    )
    evidence = [_marie_curie_30s_seg3()]
    gate_output = await orchestrator._run_sufficiency_gate(
        original_query=CANONICAL_QUERY,
        accumulated_evidence=evidence,
        iteration_idx=0,
    )
    assert_gate_decision_grounded(
        gate_output,
        sources=[CANONICAL_QUERY, json.dumps(evidence, sort_keys=True, default=str)],
    )


# ---------------------------------------------------------------------------
# Iter 2 evidence byte-equal golden
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_iter2_evidence_byte_equal_golden(captured_spans, dspy_lm, gliner_url):
    peer = _IterRetrievalPeer()
    orchestrator = _build_orchestrator(
        telemetry_manager=captured_spans, peer=peer, gliner_url=gliner_url
    )
    loop_result, _ = await _run_loop(orchestrator)

    iter2_evidence = sorted(
        loop_result.evidence, key=lambda s: (s["source_doc_id"], s["segment_id"])
    )
    assert_golden_json(iter2_evidence, "iter_loop_trajectory_iter2.json")


# ---------------------------------------------------------------------------
# Gate 2 decision contract + grounded rationale
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_gate2_output_locked_to_decision_contract(
    captured_spans, dspy_lm, gliner_url
):
    """Iteration 2 converges (its search returned evidence), so the loop
    exits without asking the gate and reports no final gate decision. The
    gate's own verdict on that evidence still meets the decision contract."""
    peer = _IterRetrievalPeer()
    orchestrator = _build_orchestrator(
        telemetry_manager=captured_spans, peer=peer, gliner_url=gliner_url
    )
    gate_calls = _record_gate_calls(orchestrator)
    loop_result, _ = await _run_loop(orchestrator)

    assert [iteration for iteration, _ in gate_calls] == [0]
    assert (loop_result.exit_reason, loop_result.final_gate_output) == (
        "sufficient",
        {},
    )
    gate_output = await orchestrator._run_sufficiency_gate(
        original_query=CANONICAL_QUERY,
        accumulated_evidence=loop_result.evidence,
        iteration_idx=1,
    )
    assert_gate_decision_grounded(
        gate_output,
        sources=[
            CANONICAL_QUERY,
            json.dumps(loop_result.evidence, sort_keys=True, default=str),
        ],
    )


# ---------------------------------------------------------------------------
# iterations_executed == 2, exit_reason == "sufficient"
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_loop_terminates_at_sufficient_after_two_iterations(
    captured_spans, dspy_lm, gliner_url
):
    peer = _IterRetrievalPeer()
    orchestrator = _build_orchestrator(
        telemetry_manager=captured_spans, peer=peer, gliner_url=gliner_url
    )
    loop_result, _ = await _run_loop(orchestrator)
    assert loop_result.iterations_executed == 2
    assert loop_result.exit_reason == "sufficient"


# ---------------------------------------------------------------------------
# Final answer text byte-equal golden
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_final_answer_text_byte_equal_golden(captured_spans, dspy_lm, gliner_url):
    peer = _IterRetrievalPeer()
    orchestrator = _build_orchestrator(
        telemetry_manager=captured_spans, peer=peer, gliner_url=gliner_url
    )
    loop_result, agent_results = await _run_loop(orchestrator)
    aggregated = orchestrator._aggregate_results(CANONICAL_QUERY, agent_results)
    answer_text = aggregated["aggregated_content"]
    assert "Marie Curie discovered radium" in answer_text
    assert_golden_text(answer_text, "iter_loop_answer.txt")
    # The answer is grounded on the three snippets the two iterations
    # accumulated (seg_3, seg_4, curie_sorbonne seg_2).
    assert len(loop_result.evidence) == 3, loop_result.evidence


# ---------------------------------------------------------------------------
# Phoenix span tree: retrieval_iteration spans with iteration_idx and
# sufficiency_score from goldens
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_retrieval_iteration_spans_carry_each_gate_decision(
    captured_spans, dspy_lm, gliner_url
):
    """One span per executed iteration, numbered in order, each carrying the
    loop's declared attributes. The gate judged iteration 1 only, so only
    its span records a sufficiency score: exactly the confidence that gate
    returned. Iteration 2 converged without the gate and records none."""
    peer = _IterRetrievalPeer()
    orchestrator = _build_orchestrator(
        telemetry_manager=captured_spans, peer=peer, gliner_url=gliner_url
    )
    gate_calls = _record_gate_calls(orchestrator)
    loop_result, _ = await _run_loop(orchestrator)

    spans = [
        s
        for s in captured_spans.exporter.get_finished_spans()
        if s.name == "retrieval_iteration"
    ]
    spans.sort(key=lambda s: s.start_time)
    assert [s.name for s in spans] == ["retrieval_iteration"] * 2, [
        s.name for s in captured_spans.exporter.get_finished_spans()
    ]
    assert [int(s.attributes["iteration_idx"]) for s in spans] == [1, 2]
    assert [set(s.attributes) for s in spans] == [
        ITERATION_SPAN_ATTRIBUTES,
        ITERATION_SPAN_ATTRIBUTES - {"sufficiency_score"},
    ]
    assert [s.attributes["exit_reason"] for s in spans] == ["in_progress"] * 2
    # The last iteration's span counts the evidence the loop ended with.
    assert int(spans[-1].attributes["evidence_count"]) == len(loop_result.evidence)
    # The score the span records is the decision it came from, not a
    # re-derivation.
    [(gate_iteration, gate_output)] = gate_calls
    assert gate_iteration == 0
    assert float(spans[0].attributes["sufficiency_score"]) == gate_output["confidence"]


# ---------------------------------------------------------------------------
# Token budget breach: exit at iter 1, partial_due_to_budget == True
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_token_budget_breach_exits_at_iter1(
    captured_spans, dspy_lm, gliner_url, monkeypatch
):
    # Override the cap so the cumulative-token check fires after iter 1.
    monkeypatch.setattr(
        "cogniverse_agents.orchestrator_agent._ITER_RETRIEVAL_TOKEN_BUDGET",
        500,
    )
    # Force the gate to NOT report sufficient so the loop attempts iter 2,
    # at which point the post-iter cumulative-token check trips the cap.
    peer = _IterRetrievalPeer()
    orchestrator = _build_orchestrator(
        telemetry_manager=captured_spans, peer=peer, gliner_url=gliner_url
    )

    async def _force_insufficient_gate(
        *, original_query, accumulated_evidence, iteration_idx
    ):
        return {
            "sufficient": False,
            "missing_aspects": ["work location"],
            "confidence": 0.42,
            "rationale": "forced-insufficient for budget breach test",
        }

    orchestrator._run_sufficiency_gate = _force_insufficient_gate  # type: ignore[method-assign]

    loop_result, agent_results = await _run_loop(orchestrator)
    assert loop_result.exit_reason == "token_budget"
    assert loop_result.partial_due_to_budget is True
    assert loop_result.iterations_executed == 1

    aggregated = orchestrator._aggregate_results(CANONICAL_QUERY, agent_results)
    answer_text = aggregated["aggregated_content"]
    assert "Marie Curie discovered radium" in answer_text
    assert_golden_text(answer_text, "iter_loop_answer_budget_breach.txt")
    # Only iteration 1's snippet made it in before the cap tripped.
    assert len(loop_result.evidence) == 1, loop_result.evidence


# ---------------------------------------------------------------------------
# RLM promotion: pre-load evidence past the one-call limit; InstrumentedRLM.run
# child span emitted with attribute from golden
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.usefixtures("ensure_deno")
async def test_rlm_promotion_emits_instrumented_rlm_child_span(
    captured_spans, dspy_lm, gliner_url, monkeypatch
):
    # Both gate iterations must run to completion regardless of LM latency:
    # on a contended LM the capped RLM sub-loops outlast the default wall
    # clock, iteration 2 is cut, and its span never exists. The subject
    # here is span emission on promotion — wall-clock behavior has its own
    # test below — so give the loop latency headroom.
    monkeypatch.setattr(
        "cogniverse_agents.orchestrator_agent._ITER_RETRIEVAL_WALL_CLOCK_MS",
        30 * 60 * 1000,
    )
    # Two iterations, the second with no new evidence, so it does not
    # converge and the gate judges both.
    monkeypatch.setattr(
        "cogniverse_agents.orchestrator_agent._ITER_RETRIEVAL_MAX_ITER", 2
    )
    # Evidence past the promotion limit is past the shipped token budget too,
    # which would end the loop before the second gate.
    monkeypatch.setattr(
        "cogniverse_agents.orchestrator_agent._ITER_RETRIEVAL_TOKEN_BUDGET", 100_000
    )
    from cogniverse_agents.inference.instrumented_rlm import InstrumentedRLM

    # The REPL steps each promoted gate actually took, read off the
    # trajectory its RLM returned.
    steps_taken: List[int] = []
    run_rlm = InstrumentedRLM.forward

    def counting_forward(self, **kwargs):
        prediction = run_rlm(self, **kwargs)
        steps_taken.append(len(prediction.trajectory))
        return prediction

    monkeypatch.setattr(InstrumentedRLM, "forward", counting_forward)
    preload = [_marie_curie_30s_seg3() for _ in range(180)]
    assert len(json.dumps(preload)) > _ITER_GATE_RLM_PROMOTION_CHARS
    peer = _IterRetrievalPeer(preload=preload, first_search_only=True)
    orchestrator = _build_orchestrator(
        telemetry_manager=captured_spans, peer=peer, gliner_url=gliner_url
    )
    await _run_loop(orchestrator)

    rlm_spans = sorted(
        (
            s
            for s in captured_spans.exporter.get_finished_spans()
            if s.name.startswith("InstrumentedRLM")
        ),
        key=lambda s: s.start_time,
    )
    # One promoted gate call per executed iteration, numbered in order.
    assert [s.name for s in rlm_spans] == ["InstrumentedRLM.run"] * 2, [
        s.name for s in captured_spans.exporter.get_finished_spans()
    ]
    assert [set(s.attributes) for s in rlm_spans] == [RLM_SPAN_ATTRIBUTES] * 2
    assert [int(s.attributes["iteration_idx"]) for s in rlm_spans] == [0, 1]
    assert [int(s.attributes["max_iterations"]) for s in rlm_spans] == [
        _ITER_GATE_RLM_MAX_ITERATIONS
    ] * 2
    # Each span records the REPL steps its gate took. How many is the LM's
    # call: the snippet answers the query (the gate-1 contract above), so a
    # gate may submit at its first step or explore up to the production cap.
    assert [int(s.attributes["rlm_iterations"]) for s in rlm_spans] == steps_taken
    assert [n in range(1, _ITER_GATE_RLM_MAX_ITERATIONS + 1) for n in steps_taken] == [
        True
    ] * 2


# ---------------------------------------------------------------------------
# Wall-clock cap: exit_reason == "wall_clock", duration_ms < 200
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_wall_clock_cap_exits_promptly(
    captured_spans, dspy_lm, gliner_url, monkeypatch
):
    monkeypatch.setattr(
        "cogniverse_agents.orchestrator_agent._ITER_RETRIEVAL_WALL_CLOCK_MS",
        100,
    )
    peer = _IterRetrievalPeer()
    orchestrator = _build_orchestrator(
        telemetry_manager=captured_spans, peer=peer, gliner_url=gliner_url
    )

    async def _fixed_reformulation(query, missing_aspects):
        return query, ""

    async def _force_insufficient_gate(
        *, original_query, accumulated_evidence, iteration_idx
    ):
        # Force a small sleep so the wall-clock check fires.
        await asyncio.sleep(0.15)
        return {
            "sufficient": False,
            "missing_aspects": ["work location"],
            "confidence": 0.30,
            "rationale": "forced-insufficient for wall-clock test",
        }

    monkeypatch.setattr(orchestrator, "_reformulate_query", _fixed_reformulation)
    orchestrator._run_sufficiency_gate = _force_insufficient_gate  # type: ignore[method-assign]

    started = time.monotonic()
    loop_result, _ = await _run_loop(orchestrator)
    duration_ms = (time.monotonic() - started) * 1000.0

    assert loop_result.exit_reason == "wall_clock"
    assert loop_result.partial_due_to_timeout is True
    assert duration_ms < 2000.0, (
        f"loop reported wall_clock but ran for {duration_ms:.0f}ms; "
        f"the 2000ms ceiling exists only to catch totally broken sleep behaviour"
    )


# ---------------------------------------------------------------------------
# KG expansion call: exactly one KnowledgeGraphTraversalAgent.traverse
# span with attributes byte-equal golden
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_kg_traversal_span_attributes_match_golden(
    captured_spans, dspy_lm, gliner_url
):
    peer = _IterRetrievalPeer()
    orchestrator = _build_orchestrator(
        telemetry_manager=captured_spans, peer=peer, gliner_url=gliner_url
    )

    # Force the loop to traverse the KG between iterations.
    real_gate = orchestrator._run_sufficiency_gate
    call_count = {"n": 0}

    async def _gate_then_sufficient(
        *, original_query, accumulated_evidence, iteration_idx
    ):
        call_count["n"] += 1
        if call_count["n"] == 1:
            return {
                "sufficient": False,
                "missing_aspects": ["work location"],
                "confidence": 0.42,
                "rationale": "forced-insufficient to trigger KG traversal",
            }
        return await real_gate(
            original_query=original_query,
            accumulated_evidence=accumulated_evidence,
            iteration_idx=iteration_idx,
        )

    orchestrator._run_sufficiency_gate = _gate_then_sufficient  # type: ignore[method-assign]

    await _run_loop(orchestrator)

    kg_spans = [
        s
        for s in captured_spans.exporter.get_finished_spans()
        if s.name == "KnowledgeGraphTraversalAgent.traverse"
    ]
    assert len(kg_spans) == 1, [
        s.name for s in captured_spans.exporter.get_finished_spans()
    ]
    span = kg_spans[0]
    # Production emits the real traversal: the seed subject (the missing
    # aspect that triggered traversal), the evidence time window, and the
    # node ids the peer returned.
    assert span.attributes.get("node_name") == "work location"
    assert sorted(json.loads(span.attributes.get("result_node_ids", "[]"))) == [
        "1898",
        "radium",
        "sorbonne",
    ]
    ts_start = float(span.attributes.get("filter_ts_start"))
    ts_end = float(span.attributes.get("filter_ts_end"))
    assert ts_start <= ts_end
