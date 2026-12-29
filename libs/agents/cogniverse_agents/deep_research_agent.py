"""
Deep Research Agent — multi-step research with iterative evidence gathering.

Decomposes complex queries into sub-tasks, dispatches parallel searches,
evaluates evidence sufficiency, iterates if gaps remain, then synthesizes
a structured research report with citations.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any, Dict, List, Optional

import dspy
from pydantic import Field

from cogniverse_agents._confidence import parse_confidence
from cogniverse_agents.memory_aware_mixin import MemoryAwareMixin
from cogniverse_agents.mixins.rlm_aware_mixin import RLMAwareMixin
from cogniverse_agents.multimodal import (
    KeyframeImageResolver,
    attachments_to_images,
    fit_answer_images,
)
from cogniverse_core.agents.a2a_agent import A2AAgent, A2AAgentConfig
from cogniverse_core.agents.base import AgentDeps, AgentInput, AgentOutput, PromptLines
from cogniverse_core.agents.rlm_options import RLMOptions
from cogniverse_core.common.media import MediaConfig, MediaLocator
from cogniverse_core.common.tenant_utils import SYSTEM_TENANT_ID
from cogniverse_core.events import current_event_queue, raise_if_cancelled
from cogniverse_foundation.config.semantic_router import (
    routed_lm_context_for_async,
)

logger = logging.getLogger(__name__)

# Where a hit carries the text a citation quotes, in the order it is read: the
# description the dispatcher gives a grounding hit, a transcript, a wiki
# page's content.
_CITATION_TEXT_KEYS = ("description", "transcript", "content")


class DeepResearchInput(AgentInput):
    query: str = Field(..., description="Research question")
    attachments: List[str] = Field(
        default_factory=list, description="Image attachment URIs"
    )
    max_iterations: int = Field(3, description="Maximum research iterations")
    tenant_id: str = Field(..., description="Tenant identifier (required)")
    rlm: Optional[RLMOptions] = Field(
        None,
        description="RLM configuration. None=disabled, set RLMOptions to enable RLM synthesis over accumulated evidence",
    )


class Citation(AgentOutput):
    source: str = Field(..., description="Source identifier (span_id, doc_id, etc.)")
    text: str = Field(..., description="Cited passage or evidence")
    relevance: float = Field(0.0, description="Relevance score 0-1")


class DeepResearchOutput(AgentOutput):
    summary: str = Field(..., description="Synthesized research summary")
    attachments_degraded: bool = Field(
        False, description="An attachment could not be prepared"
    )
    attachment_failures: List[str] = Field(
        default_factory=list,
        description="Attachment preparation failures in input order",
    )
    sub_questions: List[str] = Field(
        default_factory=list, description="Decomposed sub-questions"
    )
    evidence: List[Dict[str, Any]] = Field(
        default_factory=list, description="Collected evidence per sub-question"
    )
    citations: List[Dict[str, str]] = Field(
        default_factory=list, description="Citations with source and text"
    )
    iterations_used: int = Field(0, description="Number of research iterations used")
    gaps_remaining: List[str] = Field(
        default_factory=list, description="Unanswered sub-questions"
    )
    confidence: float = Field(0.0, description="Overall research confidence")
    rlm_synthesis: Optional[str] = Field(
        None,
        description="RLM-synthesized answer from accumulated evidence (only when RLM enabled)",
    )
    rlm_telemetry: Optional[Dict[str, Any]] = Field(
        None, description="RLM telemetry metrics for A/B testing"
    )


class DeepResearchDeps(AgentDeps):
    tenant_id: str
    multimodal_generation_enabled: bool = Field(
        True,
        description=(
            "Attach retrieved keyframes to the synthesis LLM. A keyframe not "
            "yet in object storage is skipped, so this degrades to text-only "
            "when frames are unavailable."
        ),
    )
    max_keyframes_to_llm: int = Field(
        4, description="Cap on keyframes attached to the synthesis LLM"
    )


class TaskDecompositionSignature(dspy.Signature):
    """Decompose a complex research query into focused sub-questions."""

    query: str = dspy.InputField(desc="Complex research question")
    sub_questions: list[str] = dspy.OutputField(
        desc="3-5 focused sub-questions that together answer the main query"
    )


class EvidenceEvaluationSignature(dspy.Signature):
    """Evaluate whether collected evidence sufficiently answers the query."""

    query: str = dspy.InputField(desc="Original research question")
    sub_questions: str = dspy.InputField(desc="Sub-questions being researched")
    evidence_summary: str = dspy.InputField(desc="Summary of evidence collected so far")
    has_sufficient_evidence: bool = dspy.OutputField(
        desc="True if evidence is sufficient to answer the query"
    )
    gaps: list[str] = dspy.OutputField(
        desc="Sub-questions still lacking evidence (empty if sufficient)"
    )
    confidence: float = dspy.OutputField(desc="Confidence in evidence 0.0-1.0")


class SynthesisSignature(dspy.Signature):
    """Synthesize collected evidence into a research report."""

    query: str = dspy.InputField(desc="Original research question")
    evidence: str = dspy.InputField(desc="All collected evidence with sources")
    keyframes: list[dspy.Image] = dspy.InputField(
        desc=(
            "Key frames from the top video evidence. Ground the report in what "
            "these frames actually show, not only the cited text."
        )
    )
    summary: str = dspy.OutputField(
        desc="Comprehensive research summary with inline citations"
    )


class DeepResearchAgent(
    MemoryAwareMixin,
    RLMAwareMixin,
    A2AAgent[DeepResearchInput, DeepResearchOutput, DeepResearchDeps],
):
    """
    Multi-step research agent with iterative evidence gathering.

    Flow:
    1. Decompose query into sub-questions (DSPy TaskDecomposition)
    2. Dispatch parallel searches for each sub-question
    3. Evaluate evidence sufficiency (DSPy EvidenceEvaluation)
    4. If gaps remain and iterations left → refine and search again
    5. Synthesize final report (DSPy Synthesis)
    """

    def __init__(
        self,
        deps: DeepResearchDeps,
        config: A2AAgentConfig | None = None,
        search_fn: Any = None,
        config_manager=None,
    ):
        if config is None:
            config = A2AAgentConfig(
                agent_name="deep_research_agent",
                agent_description="Multi-step deep research with iterative evidence gathering",
                capabilities=["deep_research", "analysis"],
            )
        super().__init__(deps=deps, config=config)

        self._search_fn = search_fn
        # Enables the RLM path (RLMAwareMixin) to route its LM through the
        # gateway for this tenant.
        self.bind_config_manager(config_manager)
        self._decomposer = dspy.ChainOfThought(TaskDecompositionSignature)
        self._evaluator = dspy.ChainOfThought(EvidenceEvaluationSignature)
        self._synthesizer = dspy.ChainOfThought(SynthesisSignature)

        self.multimodal_generation_enabled = deps.multimodal_generation_enabled
        self.max_keyframes_to_llm = deps.max_keyframes_to_llm
        # Resolves top-K keyframes from the evidence hits into dspy.Image
        # inputs so the synthesis LLM sees the frames, not just cited text. The
        # locator targets the object store so s3:// keyframes are fetchable at
        # answer time; the endpoint comes from SystemConfig (credentials from
        # AWS_* env mirrored at the runtime entrypoint).
        minio_endpoint = config_manager.get_system_config().minio_endpoint
        self._keyframe_resolver = KeyframeImageResolver(
            MediaLocator(
                tenant_id=SYSTEM_TENANT_ID,
                config=MediaConfig.for_object_store(minio_endpoint),
            )
        )

    async def _process_impl(self, input: DeepResearchInput) -> DeepResearchOutput:
        self.validate_attachments(input)
        # Every DSPy call in the run (decompose, evaluate, synthesize) binds
        # the REQUEST tenant's LM — semantic-routed when enabled, ambient
        # otherwise. Without this wrap the whole research run silently used
        # the process-global default LM regardless of tenant configuration.
        # Decompose and evaluate rebind to their own router entry inside it.
        routed_lm = await routed_lm_context_for_async(
            self._config_manager, input.tenant_id, "deep_research_agent"
        )
        with routed_lm:
            return await self._research(input)

    async def _research(self, input: DeepResearchInput) -> DeepResearchOutput:
        # Set tenant for memory/instructions injection and enrich the query
        # with the full context stack (instructions + learned strategies +
        # tenant memories) before decomposition. Mirrors the pattern used
        # by SearchAgent and CodingAgent. No-ops gracefully when memory
        # isn't initialized.
        self.set_tenant_for_context(input.tenant_id)
        enriched_query = await self.inject_context_into_prompt_async(
            input.query, input.query
        )

        await self.report_phase("decompose", "Decomposing research query...")

        with await self._short_call_lm(
            input.tenant_id, call_site="deep_research_decomposition"
        ):
            sub_questions = await self._decompose(enriched_query)

        all_evidence: List[Dict[str, Any]] = []
        all_citations: List[Dict[str, str]] = []
        gaps = list(sub_questions)
        iteration = 0

        while gaps and iteration < input.max_iterations:
            iteration += 1
            await self.report_phase(
                "search",
                f"Iteration {iteration}: searching {len(gaps)} sub-questions...",
            )

            new_evidence = await self._search_parallel(gaps, input.tenant_id)
            all_evidence.extend(new_evidence)
            all_citations.extend(self._extract_citations(new_evidence))

            await self.report_phase(
                "evaluate", f"Evaluating evidence (iteration {iteration})..."
            )
            with await self._short_call_lm(
                input.tenant_id, call_site="deep_research_evaluation"
            ):
                sufficient, gaps, confidence = await self._evaluate_evidence(
                    input.query, sub_questions, all_evidence
                )

            if sufficient:
                break

        if iteration == 0:
            raise ValueError(
                "DeepResearchAgent._process_impl: no iterations ran — "
                "sub_questions list was empty after decomposition. "
                "The decomposer must return at least one sub-question."
            )

        await self.report_phase("synthesize", "Synthesizing research report...")
        attachment_failures: List[str] = []
        summary = await self._synthesize(
            input.query, all_evidence, input.attachments, attachment_failures
        )

        # Build flat evidence text for optional RLM synthesis over accumulated evidence
        evidence_context = "\n\n".join(
            f"## {e['question']}\n{e.get('results', 'No results')}"
            for e in all_evidence
        )

        rlm_synthesis = None
        rlm_telemetry = None

        if self.should_use_rlm_for_query(input.rlm, evidence_context):
            await self.report_phase(
                "rlm_synthesis", "Synthesizing evidence with RLM..."
            )
            logger.info(f"RLM enabled for research query: {input.query[:50]}...")
            # The RLM's iterations report on the run's own workflow task.
            event_queue = current_event_queue()
            try:
                rlm_result = await asyncio.to_thread(
                    self.process_with_rlm,
                    query=input.query,
                    context=evidence_context,
                    rlm_options=input.rlm,
                    tenant_id=(
                        event_queue.tenant_id
                        if event_queue is not None
                        else input.tenant_id
                    ),
                    event_queue=event_queue,
                    task_id=event_queue.task_id if event_queue is not None else None,
                )
                rlm_synthesis = rlm_result.answer
                rlm_telemetry = self.get_rlm_telemetry(
                    rlm_result, len(evidence_context)
                )
                logger.info(
                    f"RLM synthesis complete: depth={rlm_result.depth_reached}, "
                    f"calls={rlm_result.total_calls}, latency={rlm_result.latency_ms:.0f}ms"
                )
            except Exception as e:
                logger.error(f"RLM processing failed: {e}")
                rlm_telemetry = {
                    "rlm_enabled": False,
                    "rlm_attempted": True,
                    "rlm_error": str(e),
                }

        # A cancellation that stopped the RLM, or arrived while it ran, ends
        # the run here rather than with a report.
        raise_if_cancelled()

        return DeepResearchOutput(
            summary=summary,
            attachments_degraded=bool(attachment_failures),
            attachment_failures=attachment_failures,
            sub_questions=sub_questions,
            evidence=all_evidence,
            citations=all_citations,
            iterations_used=iteration,
            gaps_remaining=gaps,
            confidence=confidence,
            rlm_synthesis=rlm_synthesis,
            rlm_telemetry=rlm_telemetry,
        )

    async def _short_call_lm(self, tenant_id: str, *, call_site: str):
        """The request tenant's LM for one short call, on the deep-research
        endpoint but entering the router on ``call_site``'s entry."""
        return await routed_lm_context_for_async(
            self._config_manager,
            tenant_id,
            "deep_research_agent",
            call_site=call_site,
        )

    async def _decompose(self, query: str) -> List[str]:
        """Decompose query into sub-questions using DSPy."""
        result = await self.call_dspy(
            self._decomposer,
            output_field="sub_questions",
            query=query,
        )
        sub_qs = result.sub_questions
        if isinstance(sub_qs, str):
            sub_qs = [q.strip() for q in sub_qs.split("\n") if q.strip()]
        return sub_qs[:5]

    async def _search_parallel(
        self, questions: List[str], tenant_id: str
    ) -> List[Dict[str, Any]]:
        """Search for evidence for each sub-question."""
        if not self._search_fn:
            raise ValueError(
                "DeepResearchAgent._search_parallel: no search_fn provided. "
                "Pass a search_fn callable to DeepResearchAgent.__init__ "
                "before calling process()."
            )

        async def search_one(q: str) -> Dict[str, Any]:
            results = await self._search_fn(query=q, tenant_id=tenant_id)
            return {"question": q, "results": results, "source": "search"}

        # A failed search is a retrieval outage, not an empty result: the
        # synthesis reads evidence by count and would write a confident report
        # from the query alone. The failure propagates with its own identity so
        # the turn fails, and the sibling searches against the same backend are
        # cancelled rather than left running past it.
        tasks = [asyncio.create_task(search_one(q)) for q in questions]
        try:
            return list(await asyncio.gather(*tasks))
        except BaseException:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            raise

    async def _evaluate_evidence(
        self,
        query: str,
        sub_questions: List[str],
        evidence: List[Dict[str, Any]],
    ) -> tuple[bool, List[str], float]:
        """Evaluate if evidence is sufficient."""
        evidence_summary = "\n".join(
            f"Q: {e['question']} → {self._result_count(e.get('results'))} results"
            for e in evidence
        )
        result = await self.call_dspy(
            self._evaluator,
            output_field="gaps",
            query=query,
            sub_questions="\n".join(sub_questions),
            evidence_summary=evidence_summary,
        )

        sufficient = bool(result.has_sufficient_evidence)
        gaps = result.gaps
        if isinstance(gaps, str):
            gaps = [g.strip() for g in gaps.split("\n") if g.strip()]
        confidence = parse_confidence(result.confidence, default=0.5)

        return sufficient, gaps, confidence

    def validate_attachments(self, request: DeepResearchInput) -> None:
        self._validate_attachments(request.attachments)

    def _validate_attachments(self, attachments: List[str]) -> None:
        if attachments and not self.multimodal_generation_enabled:
            raise ValueError(
                "attachments_disabled: visual inputs are disabled for this request"
            )

    async def _synthesize(
        self,
        query: str,
        evidence: List[Dict[str, Any]],
        attachments: Optional[List[str]] = None,
        attachment_failures: Optional[List[str]] = None,
    ) -> str:
        """Synthesize evidence into a research report.

        Each hit is one evidence line naming its sub-question
        (``_evidence_lines``). Lines go in rank order across sub-questions —
        every question's first hit, then every question's second — so every
        sub-question is covered before any gets a second hit, and are kept
        while they fit the model's context window (``PromptLines``).
        """
        evidence_lines = self._evidence_lines(evidence)

        self._validate_attachments(attachments or [])
        keyframe_images = []
        if self.multimodal_generation_enabled:
            hits = [
                r
                for e in evidence
                for r in (e.get("results") or [])
                if isinstance(r, dict)
            ]

            def collect_images():
                prepared = attachments_to_images(attachments or [])
                retrieved = self._keyframe_resolver.collect(
                    hits, max_images=self.max_keyframes_to_llm
                )
                return (
                    fit_answer_images(
                        prepared.images,
                        retrieved,
                        max_images=self.max_keyframes_to_llm,
                    ),
                    prepared.failures,
                )

            fitted, failures = await asyncio.to_thread(collect_images)
            keyframe_images = fitted.images
            if attachment_failures is not None:
                attachment_failures.extend(failures)

        result = await self.call_dspy(
            self._synthesizer,
            output_field="summary",
            query=query,
            evidence=PromptLines(evidence_lines),
            keyframes=keyframe_images,
        )
        return str(result.summary)

    @staticmethod
    def _evidence_lines(evidence: List[Dict[str, Any]]) -> List[str]:
        """One line per hit, ``[<question>] <title> (<type>, relevance <score>):
        <text>``, in rank order across sub-questions. A sub-question whose
        results are not a list of hits gets one line with them as text, and
        one with none ``[<question>] No results``."""

        def rendered(result: Any) -> str:
            if not isinstance(result, dict):
                return str(result)
            title = result.get("title", result.get("video_id", "Unknown"))
            content_type = result.get("content_type", "unknown")
            score = float(result.get("score", result.get("relevance")) or 0.0)
            text = next(
                (result[key] for key in _CITATION_TEXT_KEYS if result.get(key)), ""
            )
            line = f"{title} ({content_type}, relevance {score:.2f})"
            return f"{line}: {text}" if text else line

        ranked: List[tuple[str, List[str]]] = []
        for item in evidence:
            results = item.get("results")
            if results in (None, "", [], {}):
                lines = ["No results"]
            elif isinstance(results, list):
                lines = [rendered(result) for result in results]
            else:
                lines = [rendered(results)]
            ranked.append((item["question"], lines))
        depth = max((len(lines) for _, lines in ranked), default=0)
        return [
            f"[{question}] {lines[rank]}"
            for rank in range(depth)
            for question, lines in ranked
            if rank < len(lines)
        ]

    @staticmethod
    def _result_count(results: Any) -> int:
        """Count results for the evidence summary regardless of shape — a list
        reports its length; any other non-empty payload counts as one."""
        if isinstance(results, list):
            return len(results)
        return 1 if results else 0

    @staticmethod
    def _extract_citations(evidence: List[Dict[str, Any]]) -> List[Dict[str, str]]:
        """Extract citations from evidence results: each of a question's first
        three hits with the text it carries, a wiki page with its content."""
        citations = []
        for e in evidence:
            results = e.get("results", [])
            if isinstance(results, list):
                for r in results[:3]:
                    if isinstance(r, dict):
                        citations.append(
                            {
                                "source": r.get(
                                    "document_id", r.get("video_id", "unknown")
                                ),
                                "text": next(
                                    (
                                        r[key]
                                        for key in _CITATION_TEXT_KEYS
                                        if r.get(key)
                                    ),
                                    "",
                                ),
                                "question": e.get("question", ""),
                            }
                        )
        return citations
