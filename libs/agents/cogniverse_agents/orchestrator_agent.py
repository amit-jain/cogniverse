"""
OrchestratorAgent - Autonomous A2A agent for coordinating multi-agent query processing.

Implements two-phase orchestration:
1. Planning Phase: Analyze query and create execution plan
2. Action Phase: Execute plan by coordinating specialized agents via A2A HTTP

Features:
- Streaming progress events per step
- Cross-modal fusion for multi-agent result aggregation
- Workflow intelligence (template matching + execution recording)
- Cancellation of in-flight workflows
"""

import asyncio
import json
import logging
import math
import threading
import time
import uuid
import weakref
from contextvars import ContextVar
from dataclasses import dataclass, field
from enum import Enum
from typing import (
    TYPE_CHECKING,
    AbstractSet,
    Any,
    Awaitable,
    Callable,
    Collection,
    Dict,
    List,
    Mapping,
    Optional,
    Sequence,
    Tuple,
    Union,
)

import dspy
import httpx
from pydantic import BaseModel, Field

from cogniverse_agents._coercion import coerce_float
from cogniverse_agents._confidence import parse_confidence
from cogniverse_agents.memory_aware_mixin import (
    LEARN_CONTEXT_KEY,
    MemoryAwareMixin,
    request_learns,
)
from cogniverse_agents.orchestrator.sufficient_context_signature import (
    SufficientContextSignature,
)
from cogniverse_core.agents.a2a_agent import A2AAgent, A2AAgentConfig
from cogniverse_core.agents.base import AgentDeps, AgentInput, AgentOutput
from cogniverse_core.common.tenant_utils import SYSTEM_TENANT_ID
from cogniverse_core.common.utils.async_bridge import run_coro_blocking
from cogniverse_core.events import (
    current_event_queue,
    publish_phase,
    raise_if_cancelled,
)
from cogniverse_core.messaging import InboundQueue
from cogniverse_core.messaging_redis import (
    RedisInboundQueue,
    resolve_inbound_queue_registry,
)
from cogniverse_foundation.config.text_embedding import text_embedder
from cogniverse_foundation.telemetry.context import trace_headers
from cogniverse_foundation.telemetry.request_degradation import (
    take_reply_degradations,
)
from cogniverse_foundation.telemetry.span_contract import (
    OP_ORCHESTRATION,
    record_span_io,
)
from cogniverse_sdk.document import HIT_TEXT_FIELDS

if TYPE_CHECKING:
    from cogniverse_agents.workflow.intelligence import WorkflowIntelligence
    from cogniverse_core.registries.agent_registry import AgentRegistry
    from cogniverse_foundation.config.manager import ConfigManager

logger = logging.getLogger(__name__)

_request_tenant_id: ContextVar[Optional[str]] = ContextVar(
    "orchestrator_request_tenant_id",
    default=None,
)


# Module-level shared HTTP client. httpx.AsyncClient holds a connection
# pool, DNS resolver state and async dispatch workers; creating a fresh
# one per sub-agent call turns each orchestration into 5+ client spin-ups
# that stack thread/socket pressure across concurrent orchestrations.
# Keyed WEAKLY by the loop OBJECT: a torn-down loop's entry is reaped, and
# a new loop at a recycled address can never alias a dead loop's client.
# Closed-loop entries are also pruned on access so the maps stay bounded
# regardless of GC timing.
_HTTP_CLIENT_TIMEOUT = httpx.Timeout(240.0, connect=10.0)
_http_clients: "weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, httpx.AsyncClient]" = weakref.WeakKeyDictionary()
_http_clients_lock = threading.Lock()


def _prune_closed_loops() -> None:
    for stale in [loop for loop in list(_http_clients.keys()) if loop.is_closed()]:
        _http_clients.pop(stale, None)
    for stale in [loop for loop in list(_orch_semaphores.keys()) if loop.is_closed()]:
        _orch_semaphores.pop(stale, None)


async def _get_http_client() -> httpx.AsyncClient:
    """Return a loop-scoped shared AsyncClient, building on first use."""
    loop = asyncio.get_running_loop()
    client = _http_clients.get(loop)
    if client is not None and not client.is_closed:
        return client
    with _http_clients_lock:
        _prune_closed_loops()
        client = _http_clients.get(loop)
        if client is not None and not client.is_closed:
            return client
        client = httpx.AsyncClient(timeout=_HTTP_CLIENT_TIMEOUT)
        _http_clients[loop] = client
        return client


async def close_orchestrator_http_client() -> None:
    """Close and forget the shared client owned by the current event loop."""
    loop = asyncio.get_running_loop()
    with _http_clients_lock:
        client = _http_clients.pop(loop, None)
        _orch_semaphores.pop(loop, None)

    if client is None or client.is_closed:
        return

    try:
        await client.aclose()
    except Exception as exc:
        raise RuntimeError("Failed to close orchestrator HTTP client") from exc


# Cap concurrent orchestrations. Each complex query fans out to 5+
# sub-agent HTTP calls; without a cap, a handful of concurrent complex
# queries saturates both the shared httpx pool and the runtime's
# FastAPI worker pool, starving /health/live past the readiness probe.
# Hard-coded here rather than env-driven because agent modules must not
# read process environment at import time (project rule: env lookups
# happen at startup boundaries only). If dynamic tuning is ever needed,
# read the value in the runtime startup hook and thread it through the
# constructor.
_ORCH_CONCURRENCY = 4
_orch_semaphores: "weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, asyncio.Semaphore]" = weakref.WeakKeyDictionary()


def _get_orchestration_semaphore() -> asyncio.Semaphore:
    """Return a loop-scoped semaphore (see httpx client comment for why)."""
    loop = asyncio.get_running_loop()
    sem = _orch_semaphores.get(loop)
    if sem is None:
        sem = asyncio.Semaphore(_ORCH_CONCURRENCY)
        _orch_semaphores[loop] = sem
    return sem


# Preprocessing agent outputs → execution agent input fields. Maps the
# source field name on the producer's result to the target field name on
# the consumer's typed input schema.
_ENRICHMENT_FIELD_MAP: Dict[str, Dict[str, str]] = {
    "entity_extraction_agent": {
        "entities": "entities",
        "relationships": "relationships",
    },
    "query_enhancement_agent": {
        "enhanced_query": "enhanced_query",
        "query_variants": "query_variants",
    },
}

_COVERAGE_CAPABILITIES_BY_MODALITY: Dict[str, frozenset[str]] = {
    "video": frozenset({"search", "video_search", "retrieval"}),
    "image": frozenset({"image_search", "visual_analysis"}),
    "audio": frozenset({"audio_analysis", "transcription"}),
    "document": frozenset({"document_analysis", "pdf_processing"}),
    "code": frozenset({"search", "retrieval"}),
    "wiki": frozenset({"search", "retrieval"}),
}

# Seconds a tenant's inventory (distinct sources per retrieval modality) is
# reused for planning before it is counted again.
INVENTORY_TTL_S = 300.0
_HELD_NOUNS: Dict[str, Tuple[str, str]] = {
    "video": ("video", "videos"),
    "image": ("image", "images"),
    "audio": ("audio recording", "audio recordings"),
    "document": ("document", "documents"),
    "code": ("code file", "code files"),
    "wiki": ("wiki page", "wiki pages"),
}


class InventoryUnavailable(RuntimeError):
    """A tenant's inventory could not be counted."""


def _normalize_query_variants(
    variants: List[Any],
) -> List[Dict[str, str]]:
    """Normalise query variants to the dict form consumers expect.

    QueryEnhancementAgent emits variants as raw strings; SearchInput
    declares them as ``List[Dict[str, str]]`` with ``name``/``query`` keys.
    """
    normalized: List[Dict[str, str]] = []
    for i, variant in enumerate(variants):
        if isinstance(variant, dict):
            normalized.append(
                {
                    "name": str(variant.get("name", f"variant_{i}")),
                    "query": str(variant.get("query", "")),
                }
            )
        elif isinstance(variant, str):
            normalized.append(
                {"name": f"variant_{i}" if i > 0 else "original", "query": variant}
            )
    return normalized


from cogniverse_agents._rlm_promotion import (
    maybe_promote_to_rlm as _maybe_promote_to_rlm,
)


def _merge_enrichment(
    agent_input: Dict[str, Any],
    dep_agent: str,
    dep_result: Dict[str, Any],
) -> None:
    """Copy named enrichment fields from a preprocessing result onto the
    next step's agent input. No-op for dependencies not in the field map.

    Agent name lookup is suffix-tolerant: the registry may expose agents
    with or without the ``_agent`` suffix, and both forms map to the same
    field rules.

    ``profile_selection`` wraps ``selected_profile`` as ``profiles=[selected]``
    because ``SearchInput.profiles`` is a list (single-element = single-profile
    override; multi-element = ensemble).
    """
    canonical = dep_agent if dep_agent.endswith("_agent") else f"{dep_agent}_agent"
    field_map = _ENRICHMENT_FIELD_MAP.get(canonical)
    if field_map:
        for src_field, dst_field in field_map.items():
            value = dep_result.get(src_field)
            if not value:
                continue
            if dst_field == "query_variants":
                value = _normalize_query_variants(value)
            agent_input[dst_field] = value
        return

    if canonical == "profile_selection_agent":
        selected = dep_result.get("selected_profile")
        if selected:
            agent_input["profiles"] = [selected]


# Steps whose output enriches the steps after them rather than answering.
_ENRICHMENT_AGENTS = frozenset(_ENRICHMENT_FIELD_MAP) | {"profile_selection_agent"}

# Enrichment steps that answer the user's question rather than the gap a
# retrieval round fills: a successful result is reused by later rounds.
_PINNED_ACROSS_ROUNDS = frozenset(
    {"entity_extraction_agent", "profile_selection_agent"}
)


def _focused_query(query: str, missing_aspects: List[str]) -> str:
    """``query`` followed by the gaps or constraints to steer toward."""
    joined = "; ".join(str(a) for a in missing_aspects if a)
    return f"{query} (focus on: {joined})" if joined else query


# The modalities fused answers are grouped by, in the order hierarchical
# fusion lists them.
_FUSION_MODALITIES = ("video", "image", "audio", "document", "text")


def _canonical_agent_name(agent_name: str) -> str:
    return agent_name if agent_name.endswith("_agent") else f"{agent_name}_agent"


def _agent_label(agent_name: str) -> str:
    """``image_search_agent`` -> ``Image search``."""
    words = _canonical_agent_name(agent_name)[: -len("_agent")].replace("_", " ")
    return words[:1].upper() + words[1:]


def _step_answer_text(result: Any) -> str:
    """A completed step's answer text: the ``answer`` the serving runtime
    stamps on every completed dispatch (its search hits included), else the
    step's ``message``; empty when it carries neither."""
    if not isinstance(result, dict):
        return ""
    for key in ("answer", "message"):
        value = result.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""


def _is_retrieval_step(result: Any) -> bool:
    """A step that answered with search hits rather than with prose."""
    return isinstance(result, dict) and isinstance(result.get("results"), list)


def _retrieval_step_text(result: Dict[str, Any], query: str) -> str:
    """A search step's answer under the question the user asked.

    The serving runtime stamps a search step's answer as its ``message`` (which
    names the query that step searched: the plan's rewrite of the question)
    followed by one line per hit; the line naming the search is replaced by
    one naming ``query``.
    """
    answer = _step_answer_text(result)
    message = result.get("message")
    if not isinstance(message, str) or not answer.startswith(message.strip()):
        return answer
    hit_lines = answer[len(message.strip()) :].strip("\n")
    count = len(result["results"])
    header = (
        f"Found {count} results for '{query}'"
        if count
        else f"No results found for '{query}'"
    )
    return f"{header}\n{hit_lines}" if hit_lines else header


# Agents whose answer grounds on retrieved search hits — a completed search
# step's results are threaded into their step context so they reuse those hits
# (and the answer-time keyframes derived from them) instead of re-searching.
_ANSWER_AGENTS_CONSUMING_SEARCH = {"detailed_report_agent", "summarizer_agent"}


def _search_results_from_completed(agent_results: Dict[str, Any]) -> Optional[list]:
    """Return the hit list of a completed search step, if any produced one.

    Matches the SearchAgent's self-identifying result envelope
    (``{"agent": "search_agent", "results": [...]}`` from
    ``_execute_search_task``), so image/audio/document search results (which
    carry no video keyframes) are not mistaken for it.
    """
    for result in agent_results.values():
        if isinstance(result, dict) and result.get("agent") == "search_agent":
            hits = result.get("results")
            if isinstance(hits, list) and hits:
                return hits
    return None


def plan_outcome(
    agent_results: Dict[str, Any], exit_reason: str, status: str
) -> Tuple[Optional[str], Optional[str]]:
    """What a finished plan is remembered as: ``("success", None)``,
    ``("failure", reason)`` or ``(None, None)`` for nothing.

    A retrieval step that came back empty is a failure naming the agents; a
    gate that never judged the results sufficient (``max_iter``) is a
    failure. A run cut short by its clock, its token budget or the user, or
    one whose steps did not all answer, says nothing about the plan.
    """
    empty = [
        name
        for name, result in agent_results.items()
        if _is_retrieval_step(result) and not result["results"]
    ]
    if empty:
        return "failure", f"no results from {', '.join(empty)}"
    if status != "success":
        return None, None
    if exit_reason == "sufficient":
        return "success", None
    if exit_reason == "max_iter":
        return "failure", "results judged insufficient after every round"
    return None, None


class OrchestratorInput(AgentInput):
    """Type-safe input for orchestration"""

    query: str = Field(..., description="Query to orchestrate")
    tenant_id: str = Field(..., description="Tenant identifier (per-request, required)")
    session_id: Optional[str] = Field(
        default=None, description="Session identifier (per-request)"
    )
    conversation_history: Optional[List[Dict[str, Any]]] = Field(
        default=None, description="Previous conversation turns for multi-turn context"
    )
    modality: Optional[str] = Field(
        default=None,
        description=(
            "Content modality hint from GatewayAgent GLiNER classification "
            "(video/image/audio/document/text). Fed to the DSPy planner "
            "as a prior."
        ),
    )
    detected_modalities: Optional[List[str]] = Field(
        default=None,
        description=(
            "Full ordered modality set preserved from the gateway. Used by "
            "the orchestrator to guarantee one retrieval per detected "
            "content type."
        ),
    )
    generation_type: Optional[str] = Field(
        default=None,
        description=(
            "Output type hint from GatewayAgent classification "
            "(raw_results/summary/detailed_report)."
        ),
    )
    router_decision: Optional[str] = Field(
        default=None,
        description=(
            "The gateway's index-router decision (bound/top2/unsure/...); a "
            "bound or top-two decision binds the plan's retrieval step "
            "(bind_retrieval)."
        ),
    )
    synthesis_depth: Optional[str] = Field(
        default=None,
        description=(
            "Opt-in deep-synthesis switch. When set to ``deep`` the "
            "orchestrator dispatches via :class:`DeepSynthesisWorkflow` "
            "(recursive multi-agent loop with hard rate + call caps) "
            "instead of the default plan-then-act path. Any other value "
            "(or omitted) keeps the default behaviour."
        ),
    )


class OrchestratorOutput(AgentOutput):
    """Type-safe output from orchestration"""

    query: str = Field(..., description="Original query")
    workflow_id: str = Field("", description="Unique workflow identifier")
    plan_steps: List[Dict[str, Any]] = Field(
        default_factory=list, description="Orchestration plan steps"
    )
    parallel_groups: List[List[int]] = Field(
        default_factory=list, description="Parallel execution groups"
    )
    plan_reasoning: str = Field("", description="Plan reasoning")
    agent_results: Dict[str, Any] = Field(
        default_factory=dict, description="Results from each agent"
    )
    final_output: Dict[str, Any] = Field(
        default_factory=dict, description="Aggregated final output"
    )
    execution_summary: str = Field("", description="Summary of execution")
    metadata: Dict[str, Any] = Field(
        default_factory=dict,
        description=(
            "Side-channel structured metadata: an ``iterative_loop`` mirror "
            "of ``final_output['iterative_loop']`` so downstream consumers "
            "(eval harnesses, the BRIGHT probe harness, evaluation "
            "dashboards) can read the loop trajectory without depending on "
            "the fusion-shaped ``final_output`` envelope, the "
            "``modality_coverage`` legs, and ``memory_recall_error``: why "
            "the past-outcomes recall failed, or None when memory was read. "
            "Set by ``_process_impl_locked`` after the iterative retrieval "
            "loop returns."
        ),
    )


class OrchestratorDeps(AgentDeps):
    """Dependencies for orchestrator agent (tenant-agnostic at startup)."""

    pass


# Set in the context of every dispatch the orchestrator makes for a run, so
# the receiver knows the dispatch is part of a run and not an interaction of
# its own.
ORCHESTRATION_STEP_CONTEXT_KEY = "orchestration_step"


def step_context(tenant_id: str, session_id: Optional[str] = None) -> Dict[str, Any]:
    """The context of a dispatch the orchestrator makes as part of a run. A
    step of a run that does not learn does not either."""
    context: Dict[str, Any] = {
        "tenant_id": tenant_id,
        ORCHESTRATION_STEP_CONTEXT_KEY: True,
    }
    if not request_learns():
        context[LEARN_CONTEXT_KEY] = False
    if session_id:
        context["session_id"] = session_id
    return context


# Terminal outcome of an orchestration and of each step inside it. A step
# reporting one of FAILED_STEP_STATUSES produced no answer; PARTIAL_STATUS
# means an answer exists but the plan did not complete.
FAILED_STATUS = "failed"
PARTIAL_STATUS = "partial"
FAILED_STEP_STATUSES = frozenset({"error", FAILED_STATUS, "blocked"})


def orchestration_status(final_output: Dict[str, Any]) -> str:
    """The orchestration's terminal status, as every producer records it."""
    status = final_output.get("status")
    if not isinstance(status, str) or not status:
        raise ValueError("Orchestration final_output carries no status")
    return status


class FusionStrategy(Enum):
    """Strategies for combining results from multiple agents across modalities"""

    SCORE_BASED = "score"
    TEMPORAL = "temporal"
    SEMANTIC = "semantic"
    HIERARCHICAL = "hierarchical"
    SIMPLE = "simple"


class AgentStep(BaseModel):
    """Single step in orchestration plan"""

    agent_name: str = Field(description="Name of the agent to invoke")
    input_data: Dict[str, Any] = Field(
        default_factory=dict, description="Input for this agent"
    )
    depends_on: List[int] = Field(
        default_factory=list, description="Indices of steps this depends on"
    )
    reasoning: str = Field(description="Why this step is needed")


class OrchestrationPlan(BaseModel):
    """Plan for query processing workflow"""

    query: str
    steps: List[AgentStep] = Field(description="Ordered sequence of agent invocations")
    parallel_groups: List[List[int]] = Field(
        default_factory=list,
        description="Groups of step indices that can run in parallel",
    )
    reasoning: str = Field(default="", description="Overall plan reasoning")
    unavailable_agents: List[str] = Field(
        default_factory=list,
        description="Agent names proposed by LLM but not available for the plan",
    )
    retrieval_bound_by: Optional[str] = Field(
        default=None,
        description="Set to 'router' when the index router bound the retrieval step",
    )


def bind_retrieval(
    plan: OrchestrationPlan,
    router_decision: Optional[str],
    routed_modalities: Sequence[str],
) -> OrchestrationPlan:
    """The plan with its retrieval steps bound by the router.

    A ``bound`` decision makes every retrieval step the routed source's
    retrieval agent; a ``top2`` decision keeps a retrieval step for either of
    the two routed sources and makes any other the first one's. A step that
    would repeat a retrieval agent already in the plan is dropped and what
    depended on it depends on the one kept. Any other decision leaves the
    planner's choice.
    """
    from cogniverse_agents.gateway_agent import RETRIEVAL_AGENT_OF_SOURCE

    count = {"bound": 1, "top2": 2}.get(router_decision or "")
    routed = [m for m in routed_modalities if m in RETRIEVAL_AGENT_OF_SOURCE][
        : count or 0
    ]
    if not count or len(routed) != count:
        return plan
    allowed = [RETRIEVAL_AGENT_OF_SOURCE[m] for m in routed]
    retrieval_agents = set(RETRIEVAL_AGENT_OF_SOURCE.values())
    steps: List[AgentStep] = []
    new_index: Dict[int, int] = {}
    kept_retrieval: Dict[str, int] = {}
    for index, step in enumerate(plan.steps):
        name = step.agent_name
        if name in retrieval_agents and name not in allowed:
            name = allowed[0]
        if name in kept_retrieval:
            new_index[index] = kept_retrieval[name]
            continue
        new_index[index] = len(steps)
        if name in retrieval_agents:
            kept_retrieval[name] = len(steps)
        steps.append(step.model_copy(update={"agent_name": name}))
    for position, step in enumerate(steps):
        step.depends_on = sorted(
            {new_index[d] for d in step.depends_on if new_index[d] != position}
        )
    groups = [sorted({new_index[i] for i in group}) for group in plan.parallel_groups]
    return plan.model_copy(
        update={
            "steps": steps,
            "parallel_groups": [group for group in groups if group],
            "retrieval_bound_by": "router",
        }
    )


class OrchestrationResult(BaseModel):
    """Result of orchestrated query processing"""

    query: str
    plan: OrchestrationPlan
    agent_results: Dict[str, Any] = Field(
        default_factory=dict, description="Results from each agent"
    )
    final_output: Dict[str, Any] = Field(description="Aggregated final output")
    execution_summary: str = Field(description="Summary of execution")


# Caps for the iterative retrieval loop. The loop is the retrieval path,
# not an optional mode, so every request runs at least one iteration and
# at most these caps allow. The numbers are tuned for reasoning-intensive
# probe sets and per-segment KG provenance flows; anything heavier should
# adjust caps via the orchestrator constructor, not by carving out a
# separate code path.
# Iterative-loop tuning knobs are now plumbed through SystemConfig
# (see ``iter_retrieval_max_iter`` / ``iter_retrieval_token_budget``
# / ``iter_retrieval_wall_clock_ms``). The runtime startup reads the
# corresponding env vars at the main entry point and stores them on
# SystemConfig; the orchestrator reads them via
# ``self._config_manager.get_system_config()`` (no env access here).
# JSON-serialized evidence above this many characters does not fit one gate
# prompt: at 2.3 characters a token, the densest measured, it leaves the
# signature and a 1,000-token verdict room in a 16,384-token context. The gate
# then reads it through the iterative RLM substrate, at 4-6 LM calls.
_ITER_GATE_RLM_PROMOTION_CHARS = 30_000
_ITER_GATE_RLM_MAX_ITERATIONS = 3
# Approximate character budget consumed by the dspy chat adapter's
# wrapping of ``SufficientContextSignature`` (input field descriptions,
# output field schemas, CoT scaffolding, role markers). Measured by
# rendering the signature through ``ChatAdapter.format`` with an empty
# evidence list. Used by ``_evidence_token_estimate`` so the cumulative
# token budget reflects the real LM prompt size, not just the evidence
# JSON. See ``test_d9_token_budget_breach_exits_at_iter1``.
_GATE_PROMPT_SCAFFOLDING_CHARS = 2400

# Test-hook overrides — when not None, take precedence over
# SystemConfig.iter_retrieval_* for the iterative-retrieval loop. Used
# by tests to override caps without constructing a per-test
# SystemConfig. Production deploys leave these at None and rely on the
# SystemConfig values supplied at runtime startup.
_ITER_RETRIEVAL_MAX_ITER: Optional[int] = None
_ITER_RETRIEVAL_TOKEN_BUDGET: Optional[int] = None
_ITER_RETRIEVAL_WALL_CLOCK_MS: Optional[int] = None


# The keys every sufficient-context gate decision carries.
SUFFICIENCY_GATE_FIELDS = (
    "confidence",
    "missing_aspects",
    "rationale",
    "sufficient",
)


@dataclass
class ModalityCoverage:
    """One retrieval per detected modality, run before the plan.

    ``evidence`` seeds the retrieval loop's gate. ``agent_results`` holds each
    retrieval agent's answer under its name (or, for a leg that failed, an
    ``error`` entry naming the modality and the cause), recorded as a step of
    the run beside the plan's own steps. ``legs`` is one
    ``{modality, agent, status}`` entry per detected modality, in order.
    """

    evidence: List[Dict[str, Any]] = field(default_factory=list)
    agent_results: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    legs: List[Dict[str, str]] = field(default_factory=list)


@dataclass
class AccumulatedEvidence:
    """Output of the orchestrator's iterative retrieval loop.

    ``evidence`` is the running list of snippets collected across all
    iterations. Each snippet is a dict with at least
    ``{source_doc_id, segment_id, ts_start, ts_end, text}`` plus optional
    ranking / modality fields. ``final_gate_output`` is the final
    iteration's sufficient-context gate decision, keyed by
    ``SUFFICIENCY_GATE_FIELDS``, so callers can surface why the loop stopped
    without re-running it; it is empty when the loop stopped on convergence,
    where the gate is not asked.

    ``trace_id`` is the OTEL trace id of the orchestration span; tests
    use it to fetch the ``retrieval_iteration`` child spans from Phoenix.

    The partial flags are mutually exclusive markers for the cap-driven
    exit reasons — they let downstream UIs warn the user that the answer
    is best-effort, not authoritative.
    """

    evidence: List[Dict[str, Any]] = field(default_factory=list)
    iterations_executed: int = 0
    exit_reason: str = ""
    final_gate_output: Dict[str, Any] = field(default_factory=dict)
    partial_due_to_budget: bool = False
    partial_due_to_timeout: bool = False
    trace_id: str = ""
    # Inbound-channel constraints the loop drained from
    # ``InboundQueue`` while running. Each entry is the literal
    # ``content`` of a message tagged ``constraint`` or ``interrupt``,
    # in submission order. Empty for sessions without an inbound queue
    # or with no constraint messages enqueued.
    inbound_constraints_applied: List[str] = field(default_factory=list)
    # Per-iteration record: list of dicts with keys
    # ``iteration_idx``, ``missing_aspects``, ``reformulated_query``,
    # ``evidence_added_count``, ``duration_ms``. Lets E2E tests
    # assert byte-equal against per-iter goldens (baseline vs
    # with-constraint) so the LM's actual consumption of the
    # constraint surfaces — not just that the channel buffered it.
    # The last iteration's ``evidence_added_count`` is the slice
    # index for cooperative-stop partial-evidence comparisons.
    loop_trajectory: List[Dict[str, Any]] = field(default_factory=list)
    # Total loop wall-clock duration in ms. Used by cooperative-stop
    # tests to assert the stop actually short-circuited rather than
    # waiting for the full loop.
    duration_ms: float = 0.0
    # Per-iteration wall-clock durations in ms. Indexed by iteration.
    per_iter_duration_ms: List[float] = field(default_factory=list)


@dataclass
class _OrchestrationTelemetryState:
    tenant_id: str
    workflow_id: str
    query: str
    started_at: float
    agent_sequence: List[str] = field(default_factory=list)
    execution_order: List[str] = field(default_factory=list)
    agent_results: Dict[str, Any] = field(default_factory=dict)
    agent_observations: List[Dict[str, Any]] = field(default_factory=list)
    pattern: str = "sequential"
    emission_attempted: bool = False


class OrchestrationSignature(dspy.Signature):
    """Plan a multi-agent workflow for a user query.

    Rules the plan MUST follow:
      1. Include preprocessing agents BEFORE the execution agent when they
         are available and useful:
           - `entity_extraction_agent` for queries naming specific entities,
             topics, or relationships.
           - `query_enhancement_agent` for vague, short, or ambiguous queries
             that benefit from expansion or rewriting.
           - `profile_selection_agent` when multiple search profiles are
             available and the query's modality/domain should pick one.
         These preprocessing agents can run in parallel with each other; the
         execution agent depends on them.
      2. End with exactly one execution agent: an agent in
         `available_agents` other than the preprocessing agents above, the one
         matching the query's modality and generation_type.
      3. Only include agents from `available_agents`. Never hallucinate.
      4. For trivial queries where preprocessing adds no value, a single
         execution agent is acceptable.
    """

    query: str = dspy.InputField(desc="User query to process")
    available_agents: str = dspy.InputField(
        desc=(
            "One available agent per line: its name, then what it does and, "
            "for a search agent, how many items the tenant holds in what it "
            "searches"
        )
    )
    conversation_context: str = dspy.InputField(
        desc="Summary of previous conversation turns. Empty string if first turn."
    )
    gateway_context: str = dspy.InputField(
        desc=(
            "Classification hints from the gateway: modality, generation_type, "
            "matched workflow template, and the tenant's past successful plans "
            "for similar queries. Use these as priors when choosing "
            "preprocessing and execution agents. Empty string if not available."
        )
    )
    past_outcomes: str = dspy.InputField(
        desc=(
            "Outcomes of earlier plans for similar queries, each naming the "
            "agents it ran and whether it answered. Prefer a plan that "
            "answered a similar query. Empty string if none."
        )
    )

    agent_sequence: str = dspy.OutputField(
        desc=(
            "Comma-separated sequence of agents to invoke. Preprocessing "
            "first, then execution, e.g. "
            "'entity_extraction_agent,query_enhancement_agent,search_agent'."
        )
    )
    parallel_steps: str = dspy.OutputField(
        desc="Indices of steps that can run in parallel (e.g., '0,1|2,3' means 0&1 parallel, then 2&3 parallel)",
        default="",
    )
    reasoning: str = dspy.OutputField(desc="Explanation of orchestration plan")


class ResultAggregatorSignature(dspy.Signature):
    """Cross-modal fusion of multi-agent results"""

    original_query: str = dspy.InputField(desc="Original user query")
    task_results: str = dspy.InputField(
        desc="JSON string of individual task results with modalities"
    )
    fusion_strategy: str = dspy.InputField(
        desc="Fusion strategy: score, temporal, semantic, hierarchical"
    )
    agent_modalities: str = dspy.InputField(
        desc="Modalities of each agent result (video, image, audio, document, text)"
    )

    aggregated_result: str = dspy.OutputField(desc="Synthesized final result")
    confidence_score: float = dspy.OutputField(desc="Confidence in aggregated result")
    fusion_quality: str = dspy.OutputField(
        desc="Fusion quality metrics: coverage, consistency, coherence"
    )


class OrchestrationModule(dspy.Module):
    """DSPy module for orchestration planning"""

    def __init__(self):
        super().__init__()
        self.planner = dspy.ChainOfThought(OrchestrationSignature)

    def forward(
        self,
        query: str,
        available_agents: str,
        conversation_context: str = "",
        gateway_context: str = "",
        past_outcomes: str = "",
    ) -> dspy.Prediction:
        """Create orchestration plan using LLM reasoning"""
        return self.planner(
            query=query,
            available_agents=available_agents,
            conversation_context=conversation_context,
            gateway_context=gateway_context,
            past_outcomes=past_outcomes,
        )


class OrchestratorAgent(
    MemoryAwareMixin, A2AAgent[OrchestratorInput, OrchestratorOutput, OrchestratorDeps]
):
    """
    Type-safe autonomous A2A agent for multi-agent orchestration.

    Implements two-phase orchestration:
    1. Planning Phase: Analyze query and create execution plan
    2. Action Phase: Execute plan by coordinating agents

    Features:
    - Dynamic agent discovery from AgentRegistry (no hardcoded enum)
    - Streaming progress events per step
    - Cross-modal fusion for multi-agent result aggregation
    - Workflow intelligence (template matching + execution recording)
    - Cancellation of in-flight workflows
    """

    def __init__(
        self,
        deps: OrchestratorDeps,
        registry: "AgentRegistry",
        config_manager: "ConfigManager" = None,
        port: int = 8013,
        workflow_intelligence: Optional["WorkflowIntelligence"] = None,
        http_client: Optional[httpx.AsyncClient] = None,
        source_counter: Optional[Callable[[str, str], int]] = None,
    ):
        """
        Initialize OrchestratorAgent with real AgentRegistry.

        Args:
            deps: Typed dependencies (tenant-agnostic)
            registry: AgentRegistry for dynamic agent discovery
            config_manager: ConfigManager instance (REQUIRED)
            port: Port for A2A server
            workflow_intelligence: Optional WorkflowIntelligence for template matching
            http_client: Optional httpx client used for A2A sub-agent calls.
                When provided (e.g. from
                ``SandboxManager.make_http_client("orchestrator_agent")``)
                the policy-enforcing transport applies; when omitted, the
                loop-scoped shared client is used.
            source_counter: ``(profile, tenant_id) -> int``, the distinct
                sources a tenant holds in a profile (blocking). The planner is
                told each search agent's count; without it, descriptions only.

        Raises:
            TypeError: If deps is not OrchestratorDeps
            ValueError: If registry or config_manager is not provided
        """
        self.bind_config_manager(config_manager)
        self.registry = registry
        self._http_client_override = http_client
        self._source_counter = source_counter
        self._inventory: Dict[str, Tuple[float, Dict[str, int]]] = {}
        self._inventory_locks: Dict[str, threading.Lock] = {}
        self._inventory_locks_guard = threading.Lock()

        # Workflow intelligence for template matching
        self.workflow_intelligence = workflow_intelligence

        # Active workflows for cancellation support
        self.active_workflows: Dict[str, OrchestrationPlan] = {}
        self._cancelled_workflows: set = set()

        # Shared across requests: the deep-synthesis workflow is rebuilt per
        # request (per-tenant RLM + dispatcher closures), so a limiter built
        # inside it would start every request with an empty window and the
        # hourly cap would never fire. The limiter buckets per tenant
        # internally; one instance enforces the cross-request cap. Built
        # lazily because the deep-synthesis module is an optional import.
        self._deep_synth_limiter = None

        orchestration_module = OrchestrationModule()

        config = A2AAgentConfig(
            agent_name="orchestrator_agent",
            agent_description="Type-safe orchestration with planning and action phases",
            capabilities=[
                "orchestration",
                "planning",
                "multi_agent_coordination",
                "parallel_execution",
                "result_aggregation",
            ],
            port=port,
            version="1.0.0",
        )

        super().__init__(deps=deps, config=config, dspy_module=orchestration_module)

        # Track which tenants have memory initialized. The lock guards the
        # first-touch init, which is offloaded to worker threads — without it
        # concurrent first requests each build a Mem0 stack and leak the losers.
        self._memory_initialized_tenants: set = set()
        self._memory_init_lock = threading.Lock()
        self._query_analysis_modules: Dict[Tuple[str, Optional[str]], Any] = {}
        self._query_analysis_lock = threading.Lock()

        logger.info(
            f"OrchestratorAgent initialized with {len(self.registry.agents)} registered agents"
        )

    def _load_artifact(self) -> None:
        """Load workflow templates and historical data from artifact store.

        Called by the dispatcher after telemetry_manager and _artifact_tenant_id
        are injected — not from __init__ (telemetry_manager is not yet available).

        Delegates to WorkflowIntelligence.load_historical_data() which loads
        templates, agent profiles, and query patterns from the artifact store.
        Records ``self.artifact_load_status`` ∈ {``disabled``, ``no_telemetry``,
        ``loaded``, ``error``} and logs load failures at WARNING so a
        workflow-store outage is distinguishable from "no templates yet".
        """
        self.artifact_load_status = "disabled"
        if not self.workflow_intelligence:
            return
        self.artifact_load_status = "no_telemetry"
        if not (hasattr(self, "telemetry_manager") and self.telemetry_manager):
            return
        try:

            async def _load():
                await self.workflow_intelligence.load_historical_data()

            run_coro_blocking(_load())

            self.artifact_load_status = "loaded"
            logger.info(
                "OrchestratorAgent loaded %d workflow templates from artifact",
                len(self.workflow_intelligence.workflow_templates),
            )
        except Exception as e:
            self.artifact_load_status = "error"
            logger.warning(
                "OrchestratorAgent workflow artifact load failed; using defaults: %s",
                e,
            )

    def _ensure_memory_for_tenant(self, tenant_id: str) -> None:
        """Lazily initialize memory for a tenant (first request only)."""
        if tenant_id in self._memory_initialized_tenants:
            return

        with self._memory_init_lock:
            # Re-check under the lock: a racing thread may have initialized
            # while we waited (this runs offloaded on worker threads).
            if tenant_id in self._memory_initialized_tenants:
                return
            self._init_memory_for_tenant_locked(tenant_id)

    def _init_memory_for_tenant_locked(self, tenant_id: str) -> None:
        """Build the tenant's Mem0 stack. Raises when it cannot be built, and
        the tenant stays uninitialized so its next request tries again."""
        from cogniverse_foundation.config.utils import get_config

        config = get_config(
            tenant_id=SYSTEM_TENANT_ID, config_manager=self._config_manager
        )

        llm_config = config.get_llm_config()
        resolved = llm_config.resolve("orchestrator_agent")

        # Read backend URL/port from BootstrapConfig (reads env vars set
        # at the startup boundary — authoritative source of truth).
        from cogniverse_foundation.config.bootstrap import BootstrapConfig

        bootstrap = BootstrapConfig.from_environment()
        backend_url = bootstrap.backend_url
        backend_port = bootstrap.backend_port

        # Strip the provider prefix: Mem0's openai provider wants the
        # bare model name; the OAI-compatible endpoint does its own
        # routing (same as agent_dispatcher._init_agent_memory).
        llm_model = resolved.model
        if "/" in llm_model:
            llm_model = llm_model.split("/", 1)[1]
        llm_base_url = resolved.api_base
        if not llm_base_url:
            raise ValueError(
                "orchestrator_agent memory needs the LLM endpoint: set "
                "llm_config.primary.api_base or "
                "llm_config.overrides.orchestrator_agent.api_base"
            )

        sys_cfg = self._config_manager.get_system_config()
        embedder = text_embedder(sys_cfg)

        from pathlib import Path

        from cogniverse_core.schemas.filesystem_loader import FilesystemSchemaLoader

        schema_loader = FilesystemSchemaLoader(Path("configs/schemas"))

        from cogniverse_vespa.config_utils import calculate_config_port

        if not self.initialize_memory(
            agent_name="orchestrator_agent",
            tenant_id=tenant_id,
            backend_host=backend_url,
            backend_port=backend_port,
            backend_config_port=calculate_config_port(backend_port),
            llm_model=llm_model,
            embedding_model=embedder.model,
            llm_base_url=llm_base_url,
            embedder_base_url=embedder.url,
            config_manager=self._config_manager,
            schema_loader=schema_loader,
        ):
            raise RuntimeError(
                f"orchestrator_agent memory for tenant '{tenant_id}' did not "
                "initialize: Mem0 could not be built"
            )
        self._memory_initialized_tenants.add(tenant_id)

    def _build_deep_synthesis_workflow(self, tenant_id: str):
        """Construct a :class:`DeepSynthesisWorkflow` for opt-in deep mode.

        Used by ``_process_impl`` when ``input.synthesis_depth == "deep"``.
        Returns ``None`` when the workflow's prerequisites are not yet
        wired (no LLM config or no in-process registry to dispatch
        through). Kept as a helper so tests can swap in a stub workflow
        without monkey-patching the full constructor.
        """
        try:
            from cogniverse_agents.deep_synthesis_workflow import (
                DeepSynthesisConfig,
                DeepSynthesisRateLimiter,
                DeepSynthesisWorkflow,
            )
            from cogniverse_agents.inference.rlm_inference import (
                RLMInference,
                route_rlm_endpoint,
            )
            from cogniverse_foundation.config.utils import get_config
        except Exception as exc:
            logger.debug("Deep synthesis prerequisites missing: %s", exc)
            return None

        if self._deep_synth_limiter is None:
            self._deep_synth_limiter = DeepSynthesisRateLimiter()

        try:
            tenant_id = tenant_id or "__system__"
            cfg = get_config(tenant_id=tenant_id, config_manager=self._config_manager)
            llm_primary = cfg.get_llm_config().primary
        except Exception as exc:
            logger.debug("Could not resolve LLM config for deep synthesis: %s", exc)
            return None

        llm_primary = route_rlm_endpoint(llm_primary, self._config_manager, tenant_id)
        rlm = RLMInference(llm_config=llm_primary, tenant_id=tenant_id)

        async def _dispatcher(query: str, sub_agent_name: str) -> str:
            """Send a sub-query to a registered sub-agent over the
            orchestrator's HTTP path.

            Uses the orchestrator's existing http_client (which carries
            the OpenShell policy-enforcing transport when configured)
            to POST the sub-query to the agent's process_endpoint. The
            response's ``answer``/``output``/``content``/``result`` field
            is returned as the snippet — DeepSynthesisWorkflow appends
            these per-round to its trajectory.

            The previous version of this dispatcher returned a STUB
            string ("stub dispatch to ...") regardless of registration —
            the deep-synthesis loop ran but synthesised against placeholder
            content, never real sub-agent output.
            """
            try:
                ep = self.registry.get_agent(sub_agent_name)
            except Exception:
                ep = None
            if ep is None:
                return f"(sub-agent {sub_agent_name} not registered)"

            try:
                client = self._http_client_override or await _get_http_client()
                process_url = ep.url.rstrip("/") + (
                    ep.process_endpoint or f"/agents/{sub_agent_name}/process"
                )
                resp = await client.post(
                    process_url,
                    json={
                        "agent_name": sub_agent_name,
                        "query": query,
                        "context": step_context(tenant_id),
                    },
                    headers=trace_headers(),
                    timeout=getattr(ep, "timeout", 30),
                )
                resp.raise_for_status()
                payload = resp.json() if resp.content else {}
            except Exception as exc:
                logger.debug(
                    "deep-synth sub-dispatch %s failed: %s", sub_agent_name, exc
                )
                return f"(sub-agent {sub_agent_name} call failed: {type(exc).__name__})"
            take_reply_degradations(payload, sub_agent_name)

            if isinstance(payload, dict):
                for key in ("answer", "output", "content", "result", "summary"):
                    val = payload.get(key)
                    if isinstance(val, str) and val:
                        return val
                # No known answer field — surface the JSON so the RLM
                # step can still extract something, rather than dropping
                # the response entirely.
                return json.dumps(payload, default=str)[:2000]
            return str(payload)[:2000]

        return DeepSynthesisWorkflow(
            rlm=rlm,
            sub_agent_dispatcher=_dispatcher,
            config=DeepSynthesisConfig(),
            rate_limiter=self._deep_synth_limiter,
        )

    async def _process_impl(
        self, input: Union[OrchestratorInput, Dict[str, Any]]
    ) -> OrchestratorOutput:
        """
        Process orchestration request with typed input/output.

        Args:
            input: Typed input with query, tenant_id, session_id (or dict)

        Returns:
            OrchestratorOutput with plan, agent results, and final output
        """
        # Coerce dict to typed input (A2A sends JSON dicts)
        if isinstance(input, dict):
            input = OrchestratorInput(**input)

        query = input.query
        # Canonicalize so every downstream span / artifact lookup in
        # this request uses the same form. Without this the orchestrator
        # emits ``cogniverse.orchestration`` under the raw project and
        # later request-handler callers query under the canonical one.
        from cogniverse_core.common.tenant_utils import canonical_tenant_id

        tenant_id = canonical_tenant_id(input.tenant_id)
        session_id = input.session_id
        # A run the runtime reports as a workflow task takes the task's id, so
        # its result names the stream its progress was reported on.
        bound = current_event_queue()
        workflow_id = (
            bound.task_id if bound is not None else f"workflow_{uuid.uuid4().hex[:8]}"
        )

        if not query:
            return OrchestratorOutput(
                query="",
                workflow_id=workflow_id,
                plan_steps=[],
                parallel_groups=[],
                plan_reasoning="Empty query, no orchestration needed",
                agent_results={},
                final_output={"status": "error", "message": "Empty query"},
                execution_summary="No execution performed",
            )

        telemetry_state = _OrchestrationTelemetryState(
            tenant_id=tenant_id,
            workflow_id=workflow_id,
            query=query,
            started_at=time.monotonic(),
        )

        if (input.synthesis_depth or "").lower() == "deep":
            workflow = self._build_deep_synthesis_workflow(tenant_id)
            if workflow is not None:
                if bound is None:
                    workflow_id = f"deep_synthesis_{uuid.uuid4().hex[:8]}"
                telemetry_state.workflow_id = workflow_id
                telemetry_state.agent_sequence = ["deep_synthesis"]
                telemetry_state.execution_order = ["deep_synthesis"]
                telemetry_state.pattern = "deep_synthesis"
                try:
                    await publish_phase("deep_synthesis", "Running deep synthesis")
                    seed_subagents = list(self.registry.list_agents())[:6]
                    result = await workflow.run(
                        query=query,
                        tenant_id=tenant_id,
                        seed_subagents=seed_subagents,
                    )
                except Exception as exc:
                    telemetry_state.agent_results = {
                        "deep_synthesis": {
                            "status": "error",
                            "message": self._bounded_error_summary(error=exc),
                        }
                    }
                    telemetry_state.agent_observations.append(
                        {
                            "agent_name": "deep_synthesis",
                            "execution_time": time.monotonic()
                            - telemetry_state.started_at,
                            "success": False,
                        }
                    )
                    await self._emit_orchestration_outcome(
                        telemetry_state,
                        error=exc,
                    )
                    raise

                submitted = bool(result.was_submitted and result.answer.strip())
                failure_summary = "Deep synthesis ended without a submitted answer"
                telemetry_state.agent_observations.append(
                    {
                        "agent_name": "deep_synthesis",
                        "execution_time": time.monotonic() - telemetry_state.started_at,
                        "success": submitted,
                    }
                )
                if submitted:
                    telemetry_state.agent_results = {
                        "deep_synthesis": {"status": "success"}
                    }
                    await self._emit_orchestration_outcome(
                        telemetry_state,
                        success_override=True,
                    )
                else:
                    telemetry_state.agent_results = {
                        "deep_synthesis": {
                            "status": "error",
                            "message": failure_summary,
                        }
                    }
                    await self._emit_orchestration_outcome(
                        telemetry_state,
                        success_override=False,
                        error_summary=failure_summary,
                    )
                return OrchestratorOutput(
                    query=query,
                    workflow_id=workflow_id,
                    plan_steps=[],
                    plan_reasoning="Deep synthesis workflow selected",
                    agent_results=(
                        {} if submitted else dict(telemetry_state.agent_results)
                    ),
                    final_output={
                        "status": "success" if submitted else FAILED_STATUS,
                        **({} if submitted else {"message": failure_summary}),
                        "answer": result.answer if submitted else "",
                        "iterations_used": result.iterations_used,
                        "subagent_calls_made": result.subagent_calls_made,
                        "llm_calls_used": result.llm_calls_used,
                        "was_capped": result.was_capped,
                        "was_submitted": result.was_submitted,
                        "was_rate_limited": result.was_rate_limited,
                    },
                    execution_summary=(
                        f"deep_synthesis: iter={result.iterations_used}, "
                        f"submitted={result.was_submitted}, "
                        f"rate_limited={result.was_rate_limited}"
                    ),
                )

        sem = _get_orchestration_semaphore()
        tenant_token = _request_tenant_id.set(tenant_id)
        try:
            async with sem:
                with await self._semantic_router_lm_context(tenant_id):
                    return await self._process_impl_locked(
                        input,
                        workflow_id,
                        query,
                        tenant_id,
                        session_id,
                        telemetry_state,
                    )
        except Exception as process_error:
            if not telemetry_state.emission_attempted:
                try:
                    await self._emit_orchestration_outcome(
                        telemetry_state,
                        success_override=False,
                        error=process_error,
                    )
                except Exception as telemetry_error:
                    raise telemetry_error from process_error
            raise
        finally:
            _request_tenant_id.reset(tenant_token)

    async def _semantic_router_lm_context(self, tenant_id: str):
        """Per-request LM routing for the orchestrator's DSPy calls.

        The orchestrator serves every tenant from one instance and relies on
        the global ``dspy.settings.lm``, so per-tenant semantic routing has to
        happen per request. When ``semantic_router`` is enabled this returns a
        ``dspy.context(lm=...)`` whose LM is built from the request tenant and
        the ``orchestrator_agent`` endpoint; the context wraps the whole
        ``_process_impl_locked`` body so the planner, the retrieval-loop gate,
        and the aggregator all inherit it (contextvars propagate through the
        ``await``/``asyncio.to_thread`` calls inside).

        Disabled (the default) or on any resolution error it returns a
        ``nullcontext`` — the global LM path, byte-for-byte unchanged.
        """
        from cogniverse_foundation.config.semantic_router import (
            routed_lm_context_for_async,
        )

        return await routed_lm_context_for_async(
            self._config_manager, tenant_id, "orchestrator_agent"
        )

    async def _process_impl_locked(
        self,
        input: "OrchestratorInput",
        workflow_id: str,
        query: str,
        tenant_id: str,
        session_id: Optional[str],
        telemetry_state: _OrchestrationTelemetryState,
    ) -> "OrchestratorOutput":
        """Orchestration body — runs under ``_orch_semaphores`` cap."""
        start_time = time.monotonic()

        # Register the inbound-messaging session before any agent work
        # starts so concurrent callers hitting ``POST
        # /agents/{name}/message`` see 202 instead of 404. Closed in
        # the ``finally`` block below; closure makes subsequent POSTs
        # 404 and raises ``QueueClosedError`` on any in-flight enqueue.
        inbound_queue: InboundQueue | RedisInboundQueue | None = None
        if session_id:
            try:
                _reg = await resolve_inbound_queue_registry(
                    self._config_manager.get_system_config().redis_url
                )
                inbound_queue = await _reg.get_or_create_queue(session_id, tenant_id)
            except ValueError as exc:
                # Cross-tenant session collision — surface as a routing
                # bug. The orchestrator can still run without the inbound
                # channel; we just won't accept inbound messages.
                logger.warning(
                    "Inbound session register failed for session_id=%s "
                    "tenant_id=%s: %s",
                    session_id,
                    tenant_id,
                    exc,
                )
                inbound_queue = None

        # Recall the tenant's past outcomes while the agents it may plan with
        # are read: the two run at once. A memory outage plans without past
        # outcomes; a failure to read the agents fails the request.
        self.set_tenant_for_context(tenant_id)
        await self.report_phase("memory_context", "Retrieving memory context...")
        recall, planning = await asyncio.gather(
            self._recall_past_plans(tenant_id, query),
            self._tenant_planning(tenant_id),
            return_exceptions=True,
        )
        for outcome in (recall, planning):
            if isinstance(outcome, BaseException):
                raise outcome
        planning_agents, withheld_agents = planning
        recalled, memory_recall_error = recall

        # Format conversation history for DSPy planner
        conversation_context = self._format_conversation_context(
            input.conversation_history
        )

        # Planning: fold gateway classification + workflow template
        # matches into a single hints string for the DSPy planner.
        await self.report_phase("planning", "Creating execution plan...")
        gateway_hints: List[str] = []
        if input.modality:
            gateway_hints.append(f"modality={input.modality}")
        if input.generation_type:
            gateway_hints.append(f"generation_type={input.generation_type}")
        if self.workflow_intelligence:
            template = self.workflow_intelligence._find_matching_template(query)
            if template:
                gateway_hints.append(
                    f"matched_template={template.name} "
                    f"suggested_sequence={json.dumps(template.task_sequence)}"
                )
                logger.info(f"Workflow intelligence matched template: {template.name}")
        gateway_context = "; ".join(gateway_hints)

        agent_notes = await self._agent_notes(tenant_id, planning_agents)
        plan = await self._create_plan(
            query,
            conversation_context,
            gateway_context,
            past_outcomes=recalled or "",
            available_agents=planning_agents,
            agent_notes=agent_notes,
            withheld_agents=withheld_agents,
            requested_modalities=[
                *(input.detected_modalities or []),
                *([input.modality] if input.modality else []),
            ],
        )
        plan = bind_retrieval(
            plan, input.router_decision, input.detected_modalities or []
        )
        agent_sequence = [step.agent_name for step in plan.steps]
        duplicate_agents = sorted(
            {
                agent_name
                for agent_name in agent_sequence
                if agent_sequence.count(agent_name) > 1
            }
        )
        if duplicate_agents:
            raise ValueError(
                "orchestration plan contains duplicate agent names: "
                + ", ".join(duplicate_agents)
            )
        telemetry_state.agent_sequence = agent_sequence
        telemetry_state.pattern = "parallel" if plan.parallel_groups else "sequential"

        # Track active workflow for cancellation
        self.active_workflows[workflow_id] = plan

        try:
            coverage = ModalityCoverage()
            if input.detected_modalities:
                coverage = await self._collect_detected_modality_evidence(
                    query=query,
                    tenant_id=tenant_id,
                    detected_modalities=input.detected_modalities,
                    top_k=10,
                )

            # Action: drive the iterative retrieval loop.
            # The loop IS the retrieval path — it calls ``_execute_plan``
            # internally, once per iteration, and feeds the
            # sufficient-context gate between iterations. There is no
            # flag and no single-shot fallback.
            await self.report_phase(
                "execution", "Executing iterative retrieval loop..."
            )
            agent_results: Dict[str, Any] = {}
            telemetry_state.agent_results = agent_results
            loop_result = await self._iterative_retrieval_loop(
                query=query,
                plan=plan,
                tenant_id=tenant_id,
                workflow_id=workflow_id,
                session_id=session_id,
                agent_results_sink=agent_results,
                inbound_queue=inbound_queue,
                execution_order_sink=telemetry_state.execution_order,
                agent_observations_sink=telemetry_state.agent_observations,
                seed_evidence=coverage.evidence,
            )

            # Record error entries for agents the LLM proposed but aren't registered
            for agent_name in plan.unavailable_agents:
                agent_results[agent_name] = {
                    "status": "error",
                    "message": f"Agent '{agent_name}' is not available for this plan",
                }

            # A planned step the loop never reached (budget, wall clock, an
            # early exit) is a step that did not answer.
            for step in plan.steps:
                agent_results.setdefault(
                    step.agent_name,
                    {
                        "status": FAILED_STATUS,
                        "message": "Required orchestration step did not execute",
                    },
                )

            # A detected modality's retrieval agent the plan did not run
            # answers through its coverage leg.
            coverage_steps = [
                agent_name
                for agent_name in coverage.agent_results
                if agent_name not in agent_results
            ]
            for agent_name in coverage_steps:
                agent_results[agent_name] = coverage.agent_results[agent_name]

            await self.report_phase("aggregating", "Merging results from all agents")
            final_output = self._aggregate_results(query, agent_results)
            # Cap the ranked evidence list at top-5 — anything beyond is
            # noise for the downstream eval harness, and a tighter cap
            # keeps the metadata payload bounded for callers that fan
            # results into telemetry. The BRIGHT probe harness only
            # asserts on the top-1 hit per query.
            ranked_hits = self._rank_evidence_for_metadata(loop_result.evidence)
            top_hits = ranked_hits[:5]
            missing_aspects = list(
                loop_result.final_gate_output.get("missing_aspects") or []
            )
            if top_hits:
                first = top_hits[0]
                final_answer_id = (
                    f"{first.get('source_doc_id', '')}::{first.get('segment_id', '')}"
                )
            else:
                final_answer_id = ""
            iterative_loop = {
                "iterations_executed": loop_result.iterations_executed,
                "exit_reason": loop_result.exit_reason,
                "evidence_count": len(loop_result.evidence),
                "final_gate": loop_result.final_gate_output,
                "partial_due_to_budget": loop_result.partial_due_to_budget,
                "partial_due_to_timeout": loop_result.partial_due_to_timeout,
                "trace_id": loop_result.trace_id,
                "top_hits": top_hits,
                "missing_aspects": missing_aspects,
                "final_answer_id": final_answer_id,
                "inbound_constraints_applied": list(
                    loop_result.inbound_constraints_applied
                ),
                "loop_trajectory": list(loop_result.loop_trajectory),
                "duration_ms": loop_result.duration_ms,
                "per_iter_duration_ms": list(loop_result.per_iter_duration_ms),
                "accumulated_evidence": list(loop_result.evidence),
            }
            final_output["iterative_loop"] = iterative_loop
            plan_results = {
                name: result
                for name, result in agent_results.items()
                if name not in coverage_steps
            }
            execution_summary = self._generate_summary(
                plan, plan_results, coverage_legs=coverage.legs
            )
            outcome, reason = plan_outcome(
                plan_results, loop_result.exit_reason, final_output["status"]
            )
            # The outcome is stored after the response.
            if outcome == "success":
                self.write_memory_in_background(
                    self.remember_success, query, execution_summary
                )
            elif outcome == "failure":
                self.write_memory_in_background(self.remember_failure, query, reason)

            execution_time = time.monotonic() - start_time

            await self._emit_orchestration_outcome(telemetry_state)

            # Record execution for workflow intelligence
            if self.workflow_intelligence and request_learns():
                try:
                    from datetime import datetime, timedelta, timezone

                    from cogniverse_agents.workflow_types import (
                        WorkflowPlan as WFPlan,
                    )
                    from cogniverse_agents.workflow_types import (
                        WorkflowStatus,
                        WorkflowTask,
                    )

                    _now = datetime.now(timezone.utc)
                    wf_plan = WFPlan(
                        workflow_id=workflow_id,
                        original_query=query,
                        tasks=[
                            WorkflowTask(
                                task_id=f"task_{i}",
                                agent_name=step.agent_name,
                                query=query,
                            )
                            for i, step in enumerate(plan.steps)
                        ],
                        status=WorkflowStatus.COMPLETED,
                        start_time=_now - timedelta(seconds=execution_time),
                        end_time=_now,
                        metadata={"agent_results": {}},
                    )
                    await self.workflow_intelligence.record_workflow_execution(wf_plan)
                except Exception as e:
                    logger.warning(f"Failed to record workflow execution: {e}")

            await self.report_phase(
                "complete", "Orchestration finished", check_cancelled=False
            )

            return OrchestratorOutput(
                query=query,
                workflow_id=workflow_id,
                plan_steps=[
                    {
                        "agent_name": step.agent_name,
                        "reasoning": step.reasoning,
                        "depends_on": step.depends_on,
                    }
                    for step in plan.steps
                ],
                parallel_groups=plan.parallel_groups,
                plan_reasoning=plan.reasoning,
                agent_results=agent_results,
                final_output=final_output,
                execution_summary=execution_summary,
                metadata={
                    "iterative_loop": iterative_loop,
                    "modality_coverage": list(coverage.legs),
                    "memory_recall_error": memory_recall_error,
                },
            )
        finally:
            self.active_workflows.pop(workflow_id, None)
            # Close the inbound-messaging session — subsequent POSTs to
            # /agents/{name}/message for this session_id return 404 and
            # any race with an in-flight enqueue surfaces
            # QueueClosedError (handled by the HTTP route as 404).
            if session_id:
                try:
                    _reg = await resolve_inbound_queue_registry(
                        self._config_manager.get_system_config().redis_url
                    )
                    await _reg.close_queue(session_id)
                except Exception as exc:  # noqa: BLE001 — log + degrade
                    logger.warning(
                        "Inbound session close failed for session_id=%s: %s",
                        session_id,
                        exc,
                    )

    async def _planning_agents(self, tenant_id: str) -> List[str]:
        """The registered agents a plan for ``tenant_id`` may use."""
        planning_agents, _ = await self._tenant_planning(tenant_id)
        return planning_agents

    async def _tenant_planning(
        self, tenant_id: str
    ) -> tuple[List[str], Dict[str, frozenset[str]]]:
        """The registered agents a plan for ``tenant_id`` may use, and the
        agents withheld from it with the modalities each retrieves.

        A retrieval agent (one whose declared modality and capabilities make
        it the retrieval agent for that modality) is withheld when the tenant
        serves none of its modalities: it can only answer that the tenant has
        no such content. ``profile_selection_agent`` is withheld, retrieving
        nothing, when the tenant serves at most one profile: there is no
        choice for it to make. Every other registered agent is kept. The
        tenant's served modalities come from its servable profiles, so a
        store or registry outage raises rather than planning against a guess.
        """
        from cogniverse_agents.gateway_agent import sources_of_profiles
        from cogniverse_foundation.config.utils import get_config
        from cogniverse_synthetic.utils.profile_servability import (
            servable_tenant_profiles,
        )

        def read() -> tuple[Dict[str, Any], frozenset[str], int]:
            agents_config = get_config(
                tenant_id=tenant_id, config_manager=self._config_manager
            ).get("agents", {})
            profiles = servable_tenant_profiles(self._config_manager, tenant_id)
            return (
                agents_config,
                frozenset(sources_of_profiles(profiles)),
                len(profiles),
            )

        try:
            agents_config, served, profile_count = await asyncio.to_thread(read)
        except Exception as exc:
            raise RuntimeError(
                f"Cannot plan for tenant {tenant_id!r}: its servable profiles "
                f"could not be read ({type(exc).__name__}: {exc})"
            ) from exc

        planning_agents = []
        withheld: Dict[str, frozenset[str]] = {}
        for agent_name in self.registry.list_agents():
            if agent_name == "profile_selection_agent" and profile_count <= 1:
                withheld[agent_name] = frozenset()
                continue
            retrieves = self._retrieved_modalities(agents_config.get(agent_name))
            if retrieves and not retrieves & served:
                logger.info(
                    "Planning for tenant %s without %s: it retrieves %s, the "
                    "tenant serves %s",
                    tenant_id,
                    agent_name,
                    sorted(retrieves),
                    sorted(served),
                )
                withheld[agent_name] = frozenset(retrieves)
                continue
            planning_agents.append(agent_name)
        return planning_agents, withheld

    def _retrieved_modalities(self, agent_config: Any) -> set[str]:
        """The modalities an agent's config makes it the retrieval agent for."""
        if not isinstance(agent_config, dict):
            return set()
        declared = {
            str(value).strip().lower() for value in agent_config.get("modalities", [])
        }
        capabilities = {
            str(value).strip().lower() for value in agent_config.get("capabilities", [])
        }
        return {
            modality
            for modality in _COVERAGE_CAPABILITIES_BY_MODALITY
            if self._agent_supports_detected_modality(modality, declared, capabilities)
        }

    async def _agent_notes(
        self, tenant_id: str, agents: Sequence[str]
    ) -> Dict[str, str]:
        """What the planner is told about each of ``agents``: its configured
        description and, for a search agent, how many items the tenant holds
        in what it searches (``"Holds 47 videos."``)."""
        from cogniverse_foundation.config.utils import get_config

        agents_config = await asyncio.to_thread(
            lambda: get_config(
                tenant_id=tenant_id, config_manager=self._config_manager
            ).get("agents", {})
        )
        inventory = await self._tenant_inventory(tenant_id)
        notes: Dict[str, str] = {}
        for name in agents:
            agent_config = agents_config.get(name)
            if not isinstance(agent_config, dict):
                continue
            note = str(agent_config.get("description") or "").strip()
            retrieves = self._retrieved_modalities(agent_config)
            held = [
                f"{count} {_HELD_NOUNS[modality][count != 1]}"
                for modality, count in (inventory or {}).items()
                if modality in retrieves
            ]
            if held:
                note = f"{note} Holds {', '.join(held)}.".strip()
            if note:
                notes[name] = note
        return notes

    async def _tenant_inventory(self, tenant_id: str) -> Optional[Dict[str, int]]:
        """Distinct sources ``tenant_id`` holds per retrieval modality, counted
        at most once per ``INVENTORY_TTL_S``; None without a source counter
        or when a count fails (the inventory span says why)."""
        if self._source_counter is None:
            return None
        try:
            counts, fresh = await asyncio.to_thread(self._read_inventory, tenant_id)
        except InventoryUnavailable as exc:
            logger.warning("Planning for tenant %s without counts: %s", tenant_id, exc)
            self._emit_inventory_span(tenant_id, inventory_unavailable=str(exc))
            return None
        if fresh:
            self._emit_inventory_span(
                tenant_id, inventory=json.dumps(counts, sort_keys=True)
            )
        return counts

    def _read_inventory(self, tenant_id: str) -> Tuple[Dict[str, int], bool]:
        """The tenant's inventory and whether it was counted now. One count
        per tenant at a time: concurrent planners wait for it and reuse it.

        Per modality the tenant's default profile is counted when it is
        servable, else every servable profile of that modality, keeping the
        largest (profiles index the same content).
        """
        from cogniverse_foundation.config.utils import (
            get_config,
            resolve_default_profile,
        )
        from cogniverse_synthetic.utils.profile_servability import (
            servable_tenant_profiles,
        )

        with self._inventory_locks_guard:
            lock = self._inventory_locks.setdefault(tenant_id, threading.Lock())
        with lock:
            cached = self._inventory.get(tenant_id)
            if cached is not None and time.monotonic() - cached[0] < INVENTORY_TTL_S:
                return cached[1], False
            profiles: Dict[str, List[str]] = {}
            for name, profile in servable_tenant_profiles(
                self._config_manager, tenant_id
            ):
                profile_type = (profile.type or "").lower()
                if profile_type in _HELD_NOUNS:
                    profiles.setdefault(profile_type, []).append(name)
            config = get_config(
                tenant_id=tenant_id, config_manager=self._config_manager
            )
            counts: Dict[str, int] = {}
            for modality in _HELD_NOUNS:
                names = profiles.get(modality)
                if not names:
                    continue
                default = resolve_default_profile(config, modality)
                counted = []
                for name in [default] if default in names else names:
                    try:
                        counted.append(self._source_counter(name, tenant_id))
                    except Exception as exc:
                        raise InventoryUnavailable(
                            f"counting {name} for tenant {tenant_id!r} failed: "
                            f"{type(exc).__name__}: {exc}"
                        ) from exc
                counts[modality] = max(counted)
            self._inventory[tenant_id] = (time.monotonic(), counts)
        return counts, True

    def _emit_inventory_span(self, tenant_id: str, **attributes: str) -> None:
        telemetry_manager = getattr(self, "telemetry_manager", None)
        if not telemetry_manager:
            return
        try:
            with telemetry_manager.span(
                name="cogniverse.orchestration.inventory",
                tenant_id=tenant_id,
                attributes=attributes,
            ):
                pass
        except Exception as exc:
            logger.warning(
                "Inventory span for tenant %s not emitted: %s", tenant_id, exc
            )

    async def _create_plan(
        self,
        query: str,
        conversation_context: str = "",
        gateway_context: str = "",
        *,
        past_outcomes: str = "",
        available_agents: List[str],
        agent_notes: Optional[Mapping[str, str]] = None,
        withheld_agents: Optional[Mapping[str, AbstractSet[str]]] = None,
        requested_modalities: Collection[str] = (),
    ) -> OrchestrationPlan:
        """
        Planning Phase: Create execution plan using LLM reasoning.

        An agent the planner names outside ``available_agents`` is reported
        in ``unavailable_agents``, with two exceptions, both dropped: a
        withheld agent that retrieves nothing, which has no choice to make
        for this tenant; and a retrieval agent withheld from this tenant,
        named for a request whose modalities are known and include none it
        retrieves. The request did not ask for what that agent finds, so
        nothing it asked for is missing.
        A plan left with no execution agent ends with the search agent.

        Args:
            query: User query to analyze
            conversation_context: Formatted previous conversation turns
            gateway_context: Classification context from gateway agent
            past_outcomes: Remembered outcomes of plans for similar queries
            available_agents: The agents the plan may use
            agent_notes: What the planner is told about an agent beside its
                name (``_agent_notes``)
            withheld_agents: The agents withheld from this tenant
                and the modalities each retrieves (``_tenant_planning``)
            requested_modalities: The modalities the request was detected to
                ask for; empty when they are not known

        Returns:
            OrchestrationPlan with agent sequence and parallelization
        """
        registered_agents = list(available_agents)
        notes = agent_notes or {}

        result = await self.call_dspy(
            self.dspy_module,
            output_field="agent_sequence",
            query=query,
            available_agents="\n".join(
                f"{name}: {notes[name]}" if name in notes else name
                for name in registered_agents
            ),
            conversation_context=conversation_context,
            gateway_context=gateway_context,
            past_outcomes=past_outcomes,
        )

        raw_sequence = result.agent_sequence or ""
        agent_sequence = [a.strip() for a in raw_sequence.split(",") if a.strip()]
        if not agent_sequence:
            # DSPy planner returned empty/None — fall back to search
            logger.warning(
                "DSPy planner returned empty agent_sequence, falling back to search_agent"
            )
            agent_sequence = ["search_agent"]

        # Parse parallel groups (LLM may return "None" or non-numeric strings)
        parallel_groups = []
        if result.parallel_steps and result.parallel_steps.strip().lower() != "none":
            for group in result.parallel_steps.split("|"):
                indices = []
                for i in group.split(","):
                    token = i.strip()
                    if token.isdigit():
                        indices.append(int(token))
                if indices:
                    parallel_groups.append(indices)

        unavailable_agents = []
        withheld_agents = withheld_agents or {}
        requested = set(self._normalize_detected_modalities(list(requested_modalities)))
        # Build lookup for agent name normalization (LLM may add/omit _agent suffix)
        _agent_lookup = {name: name for name in registered_agents}
        for name in registered_agents:
            _agent_lookup[f"{name}_agent"] = name
            if name.endswith("_agent"):
                _agent_lookup[name[: -len("_agent")]] = name

        # Pass 1: filter to registered agents and drop repeats (first
        # occurrence wins — agent results are keyed by name, so a repeated
        # step could only overwrite the earlier one), keeping the raw
        # sequence index so parallel-group / dependency indices can be
        # remapped to the surviving step positions below (identity when
        # nothing is filtered).
        surviving = []  # (raw_sequence_index, agent_name)
        seen_agents: set[str] = set()
        for i, agent_name in enumerate(agent_sequence):
            agent_name = _agent_lookup.get(agent_name, agent_name)
            if agent_name not in registered_agents:
                retrieves = withheld_agents.get(
                    agent_name, withheld_agents.get(f"{agent_name}_agent")
                )
                if retrieves is not None and not retrieves:
                    logger.info(
                        f"LLM proposed agent '{agent_name}', which has no choice "
                        f"to make for this tenant, dropping it from the plan"
                    )
                    continue
                if retrieves and requested and not requested & retrieves:
                    logger.warning(
                        f"LLM proposed agent '{agent_name}', which retrieves "
                        f"{sorted(retrieves)}: this tenant serves none of it "
                        f"and the request asks for {sorted(requested)}, "
                        f"dropping it from the plan"
                    )
                    continue
                logger.warning(
                    f"LLM proposed agent '{agent_name}', not available for "
                    f"this plan ({registered_agents}), skipping"
                )
                unavailable_agents.append(agent_name)
                continue
            if agent_name in seen_agents:
                logger.warning(
                    f"LLM proposed agent '{agent_name}' more than once "
                    f"(raw sequence {agent_sequence}), keeping the first step"
                )
                continue
            seen_agents.add(agent_name)
            surviving.append((i, agent_name))

        raw_to_step = {raw: pos for pos, (raw, _) in enumerate(surviving)}

        # parallel_steps and the dependency calculation index into the raw
        # sequence; remap them to surviving-step positions (which is what
        # _execute_plan's executed[] / depends_on space expects), dropping any
        # index pointing at a filtered agent and any group emptied by filtering.
        parallel_groups = [
            [raw_to_step[idx] for idx in group if idx in raw_to_step]
            for group in parallel_groups
        ]
        parallel_groups = [g for g in parallel_groups if g]

        # Pass 2: build steps with dependencies in the surviving-step index space.
        steps = [
            AgentStep(
                agent_name=agent_name,
                input_data={"query": query},
                depends_on=self._calculate_dependencies(step_index, parallel_groups),
                reasoning=f"Step {step_index + 1}: {agent_name} processing",
            )
            for step_index, (_, agent_name) in enumerate(surviving)
        ]

        # Terminal fallback: when no execution agent survives (the planner
        # proposed only preprocessing or unavailable agents, or nothing), the
        # run would otherwise have nothing to answer with, and with no step
        # at all the executor would stall with "No steps ready to execute but
        # execution incomplete". End the plan with a ``search`` step against
        # the registered search agent, after every surviving step. If
        # ``search`` itself isn't registered, leave ``steps`` as they are and
        # let the caller surface the condition.
        if not any(
            _canonical_agent_name(step.agent_name) not in _ENRICHMENT_AGENTS
            for step in steps
        ):
            search_name = next(
                (
                    candidate
                    for candidate in ("search", "search_agent", "video_search_agent")
                    if candidate in registered_agents
                ),
                None,
            )
            if search_name is not None:
                logger.warning(
                    f"Planner produced no execution step "
                    f"(proposed {agent_sequence}, unavailable "
                    f"{unavailable_agents}); ending the plan with a "
                    f"'{search_name}' step"
                )
                steps.append(
                    AgentStep(
                        agent_name=search_name,
                        input_data={"query": query},
                        depends_on=list(range(len(steps))),
                        reasoning="Terminal fallback after planner produced no executable steps",
                    )
                )

        return OrchestrationPlan(
            query=query,
            steps=steps,
            parallel_groups=parallel_groups,
            reasoning=result.reasoning or "",
            unavailable_agents=unavailable_agents,
        )

    def _calculate_dependencies(
        self, step_index: int, parallel_groups: List[List[int]]
    ) -> List[int]:
        """Calculate which steps this step depends on"""
        depends_on = []

        # Find which parallel group this step belongs to
        current_group = None
        for group in parallel_groups:
            if step_index in group:
                current_group = group
                break

        if current_group:
            # Parallel step - check what comes before this group
            min_index_in_group = min(current_group)
            if min_index_in_group > 0:
                prev_step = min_index_in_group - 1

                # Check if previous step is in a parallel group
                prev_in_group = None
                for group in parallel_groups:
                    if prev_step in group:
                        prev_in_group = group
                        break

                if prev_in_group:
                    # Previous parallel group - depend on entire group
                    depends_on.extend(prev_in_group)
                else:
                    # Sequential step before this group - depend on it
                    depends_on.append(prev_step)
        else:
            # Sequential step - check if previous step is in a parallel group
            if step_index > 0:
                prev_step = step_index - 1

                # Check if previous step is in a parallel group
                prev_in_group = None
                for group in parallel_groups:
                    if prev_step in group:
                        prev_in_group = group
                        break

                if prev_in_group:
                    # Previous step is in a parallel group, depend on entire group
                    depends_on.extend(prev_in_group)
                else:
                    # Previous step is sequential, just depend on it
                    depends_on.append(prev_step)

        return depends_on

    async def _execute_plan(
        self,
        plan: OrchestrationPlan,
        tenant_id: str,
        workflow_id: str = "",
        session_id: Optional[str] = None,
        execution_order_sink: Optional[List[str]] = None,
        agent_observations_sink: Optional[List[Dict[str, Any]]] = None,
        completed: Optional[Dict[str, Any]] = None,
        deferred: frozenset[str] = frozenset(),
    ) -> Dict[str, Any]:
        """
        Action Phase: Execute orchestration plan via A2A HTTP calls.

        Discovers agents from the real AgentRegistry, calls them via HTTP,
        and passes tenant_id/session_id through to each agent.
        Emits streaming progress events per step and checks for cancellation
        between steps.

        Args:
            plan: OrchestrationPlan to execute
            workflow_id: Workflow identifier for tracking
            tenant_id: Tenant identifier (per-request)
            session_id: Session identifier (per-request)
            completed: Results of steps already answered, by agent name.
                Those steps are not dispatched; their results enrich the
                steps that run and are returned with them.
            deferred: Agent names whose steps are not run and return no
                result.

        Returns:
            Dictionary of agent results
        """
        import asyncio

        completed = completed or {}
        agent_results = {
            step.agent_name: completed[step.agent_name]
            for step in plan.steps
            if step.agent_name in completed
        }
        executed = [
            step.agent_name in completed or step.agent_name in deferred
            for step in plan.steps
        ]
        step_count = 0

        # Execute steps respecting dependencies and parallelism
        while not all(executed):
            # Check for cancellation (explicit cancel via cancel_workflow)
            if workflow_id and workflow_id in self._cancelled_workflows:
                logger.info(f"Workflow {workflow_id} cancelled, stopping execution")
                self._cancelled_workflows.discard(workflow_id)
                break
            # A cancellation of the reported workflow stops it before the next
            # group of steps.
            raise_if_cancelled()

            # Find steps ready to execute (all dependencies met)
            ready_steps = []
            for i, step in enumerate(plan.steps):
                if executed[i]:
                    continue
                deps_met = all(executed[dep_idx] for dep_idx in step.depends_on)
                if deps_met:
                    ready_steps.append((i, step))

            if not ready_steps:
                logger.error("No steps ready to execute but execution incomplete")
                break

            logger.info(
                f"Executing {len(ready_steps)} steps in parallel: "
                f"{[s[1].agent_name for s in ready_steps]}"
            )

            async def execute_step(step_index: int, step: AgentStep):
                """Execute a single step via A2A HTTP."""
                execution_started = time.monotonic()
                agent_name = step.agent_name

                # Emit progress before execution
                self.emit_progress(
                    "executing",
                    f"Step {step_index}: {agent_name}",
                    {"step": step_index, "agent": agent_name},
                )
                await publish_phase(
                    "executing",
                    f"Step {step_index}: {agent_name}",
                    check_cancelled=False,
                )

                # Discover agent from registry by name
                agent_endpoint = self.registry.get_agent(agent_name)
                if not agent_endpoint:
                    candidates = self.registry.find_agents_by_capability(agent_name)
                    if candidates:
                        agent_endpoint = candidates[0]

                if not agent_endpoint:
                    logger.warning(f"Agent '{agent_name}' not found in registry")
                    if execution_order_sink is not None:
                        execution_order_sink.append(agent_name)
                    result = {
                        "status": "error",
                        "message": f"Agent '{agent_name}' not available in registry",
                    }
                    return (
                        agent_name,
                        result,
                        self._agent_observation(
                            agent_name,
                            result,
                            time.monotonic() - execution_started,
                        ),
                    )

                # Prepare input (merge query with previous results if needed)
                agent_input = step.input_data.copy()
                context = step_context(tenant_id, session_id)

                # Merge enrichment from every preprocessing agent that has
                # completed so far, not just direct dependencies. The DSPy
                # planner often wires search to depend on
                # [query_enhancement, profile_selection] only, which would
                # otherwise drop entity_extraction's entities. Walking all
                # completed results keeps enrichment additive.
                for dep_agent, dep_result in agent_results.items():
                    if dep_agent == agent_name:
                        continue
                    if dep_result:
                        _merge_enrichment(agent_input, dep_agent, dep_result)

                # Ground a report/summary step in a completed search step's hits
                # (via context, not a typed field) so the answer agent reuses
                # them — same hits, same answer-time keyframes — instead of
                # running a second search inside its own dispatch.
                canonical = (
                    agent_name
                    if agent_name.endswith("_agent")
                    else f"{agent_name}_agent"
                )
                if canonical in _ANSWER_AGENTS_CONSUMING_SEARCH:
                    threaded = _search_results_from_completed(agent_results)
                    if threaded:
                        context["search_results"] = threaded

                # Skips if caller set explicit ``rlm`` field, or if the agent
                # is the orchestrator itself (no recursive promotion).
                _maybe_promote_to_rlm(agent_name, agent_input)

                # Call agent via HTTP — payload must satisfy AgentTask schema:
                # agent_name + query required, tenant_id goes inside context.
                try:
                    query = agent_input.pop("query", "")
                    payload = {
                        "agent_name": agent_name,
                        "query": query,
                        "context": context,
                        **agent_input,
                    }
                    http_client = (
                        self._http_client_override
                        if self._http_client_override is not None
                        else await _get_http_client()
                    )
                    response = await http_client.post(
                        f"{agent_endpoint.url}{agent_endpoint.process_endpoint}",
                        json=payload,
                        headers=trace_headers(),
                        timeout=httpx.Timeout(agent_endpoint.timeout, connect=10.0),
                    )
                    response.raise_for_status()
                    result = response.json()
                    take_reply_degradations(result, agent_name)

                    # Emit completion event
                    self.emit_progress(
                        "step_complete",
                        f"Step {step_index} complete",
                        {
                            "step": step_index,
                            "result_preview": str(result)[:200],
                        },
                    )
                    if execution_order_sink is not None:
                        execution_order_sink.append(agent_name)
                    return (
                        agent_name,
                        result,
                        self._agent_observation(
                            agent_name,
                            result,
                            time.monotonic() - execution_started,
                        ),
                    )
                except Exception as e:
                    # Include the exception type — httpx.ReadTimeout and
                    # friends have empty str() and render as bare "failed: "
                    # without it, flattening every failure in the logs.
                    err_detail = f"{type(e).__name__}: {e}" if str(e) else repr(e)
                    logger.error(
                        f"Agent {agent_name} at {agent_endpoint.url} failed: "
                        f"{err_detail}"
                    )
                    if execution_order_sink is not None:
                        execution_order_sink.append(agent_name)
                    result = {
                        "status": "error",
                        "message": err_detail,
                    }
                    return (
                        agent_name,
                        result,
                        self._agent_observation(
                            agent_name,
                            result,
                            time.monotonic() - execution_started,
                        ),
                    )

            # Execute all ready steps concurrently
            results = await asyncio.gather(
                *[execute_step(idx, step) for idx, step in ready_steps]
            )

            # Store results and mark as executed
            for (step_idx, _), (agent_name, result, observation) in zip(
                ready_steps, results
            ):
                agent_results[agent_name] = result
                if agent_observations_sink is not None:
                    agent_observations_sink.append(observation)
                executed[step_idx] = True
                step_count += 1

        return agent_results

    def _format_conversation_context(
        self, conversation_history: Optional[List[Dict[str, Any]]]
    ) -> str:
        """Format conversation history as text for the DSPy planner.

        Truncates to last 5 turns, 200 chars each, to keep prompt size manageable.
        """
        if not conversation_history:
            return ""

        lines = []
        for turn in conversation_history[-5:]:
            role = turn.get("role", "user")
            content = str(turn.get("content", ""))[:200]
            lines.append(f"{role}: {content}")

        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Iterative retrieval loop
    # ------------------------------------------------------------------

    def _get_query_analysis_module(self):
        """Return the ``ComposableQueryAnalysisModule`` reused per iteration of
        the retrieval loop, built once per configured GLiNER model and
        endpoint so the GLiNER + spaCy extractors load once.

        The model is the request tenant's ``RoutingConfigUnified.gliner_model``
        (the setting the dispatcher also seeds the gateway with); the endpoint
        is ``SystemConfig.inference_service_urls["gliner"]``, so the slim
        runtime image (no in-process gliner/torch) routes extraction through
        the inference service.
        """
        from cogniverse_agents.routing.dspy_relationship_router import (
            create_composable_query_analysis_module,
        )

        tenant_id = (
            _request_tenant_id.get()
            or getattr(self.deps, "tenant_id", None)
            or SYSTEM_TENANT_ID
        )
        gliner_model = self._config_manager.get_routing_config(tenant_id).gliner_model
        gliner_inference_url = (
            self._config_manager.get_system_config().inference_service_urls or {}
        ).get("gliner")

        key = (gliner_model, gliner_inference_url)
        with self._query_analysis_lock:
            module = self._query_analysis_modules.get(key)
            if module is None:
                module = create_composable_query_analysis_module(
                    gliner_model=gliner_model,
                    gliner_inference_url=gliner_inference_url,
                )
                self._query_analysis_modules[key] = module
        return module

    @staticmethod
    def _coerce_evidence_snippet(raw: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Reshape a search/KG result dict into the gate's evidence schema.

        Returns ``None`` when the raw dict can't be coerced (no usable
        text + no doc id); the loop just skips such entries.
        """
        if not isinstance(raw, dict):
            return None

        metadata = raw.get("metadata") if isinstance(raw.get("metadata"), dict) else {}
        temporal = (
            raw.get("temporal_info")
            if isinstance(raw.get("temporal_info"), dict)
            else {}
        )

        source_doc_id = (
            raw.get("source_doc_id")
            or raw.get("document_id")
            or raw.get("documentid")
            or raw.get("image_id")
            or raw.get("audio_id")
            or metadata.get("source_doc_id")
            or metadata.get("video_id")
            or raw.get("id")
            or ""
        )
        segment_id = (
            raw.get("segment_id")
            or metadata.get("segment_id")
            or metadata.get("frame_id")
            or ""
        )
        ts_start = (
            raw.get("ts_start")
            if raw.get("ts_start") is not None
            else temporal.get("start_time", metadata.get("start_time", 0.0))
        )
        ts_end = (
            raw.get("ts_end")
            if raw.get("ts_end") is not None
            else temporal.get("end_time", metadata.get("end_time", 0.0))
        )
        text = (
            raw.get("text")
            or raw.get("transcript")
            or raw.get("content_preview")
            or raw.get("description")
            or raw.get("summary")
            or metadata.get("transcript")
            or metadata.get("description")
            or metadata.get("text")
            or next(
                (metadata[field] for field in HIT_TEXT_FIELDS if metadata.get(field)),
                None,
            )
            or raw.get("title")
            or ""
        )

        if not source_doc_id and not text:
            return None

        snippet: Dict[str, Any] = {
            "source_doc_id": str(source_doc_id),
            "segment_id": str(segment_id),
            "ts_start": coerce_float(ts_start),
            "ts_end": coerce_float(ts_end),
            "text": str(text),
        }
        if raw.get("score") is not None:
            snippet["score"] = raw["score"]
        if metadata.get("modality"):
            snippet["modality"] = metadata["modality"]
        return snippet

    def _extract_evidence_from_results(
        self, agent_results: Dict[str, Any]
    ) -> List[Dict[str, Any]]:
        """Pull evidence snippets out of agent results.

        Walks every agent result, looks for the ``results`` list shape
        produced by the search/document/coding agents and the ``nodes``
        list shape produced by ``kg_traversal_agent``, and coerces each
        hit through :meth:`_coerce_evidence_snippet`.
        """
        snippets: List[Dict[str, Any]] = []
        for result in agent_results.values():
            if not isinstance(result, dict):
                continue
            for hit in result.get("results") or []:
                snippet = self._coerce_evidence_snippet(hit)
                if snippet is not None:
                    snippets.append(snippet)
            for node in result.get("nodes") or []:
                snippet = self._coerce_evidence_snippet(node)
                if snippet is not None:
                    snippets.append(snippet)
        return snippets

    @staticmethod
    def _normalize_detected_modalities(
        detected_modalities: Optional[List[str]],
    ) -> List[str]:
        """Return a stable, de-duplicated detected-modality list."""
        if not detected_modalities:
            return []
        normalized: List[str] = []
        seen: set[str] = set()
        for modality in detected_modalities:
            normalized_modality = str(modality).strip().lower()
            if not normalized_modality or normalized_modality in seen:
                continue
            seen.add(normalized_modality)
            normalized.append(normalized_modality)
        return normalized

    @staticmethod
    def _agent_supports_detected_modality(
        modality: str,
        declared_modalities: set[str],
        capabilities: set[str],
    ) -> bool:
        """Return True when a tenant agent can retrieve the given source: it
        declares the source and has a capability of the source's retrieval
        family. That keeps the consumer aligned with the shipped config
        instead of the stale ``*_search`` convention.
        """
        if modality not in declared_modalities:
            return False

        return bool(
            capabilities & _COVERAGE_CAPABILITIES_BY_MODALITY.get(modality, set())
        )

    def _resolve_detected_modality_endpoint(
        self,
        modality: str,
        tenant_id: str,
        agents_config: Optional[Dict[str, Any]] = None,
    ):
        """Resolve the first tenant-available agent capable of the modality."""
        normalized_modality = str(modality).strip().lower()
        if not normalized_modality:
            raise ValueError("Detected modality must be a non-empty string")

        if agents_config is None:
            from cogniverse_foundation.config.utils import get_config

            agents_config = get_config(
                tenant_id=tenant_id, config_manager=self._config_manager
            ).get("agents", {})

        if not isinstance(agents_config, dict):
            raise ValueError("Configured agents section must be a mapping")

        candidates = []
        for agent_name, agent_config in agents_config.items():
            if not isinstance(agent_config, dict):
                continue
            if agent_config.get("enabled", True) is not True:
                continue

            declared_modalities = {
                str(value).strip().lower()
                for value in agent_config.get("modalities", [])
                if str(value).strip()
            }
            capabilities = {
                str(value).strip().lower()
                for value in agent_config.get("capabilities", [])
                if str(value).strip()
            }
            if not self._agent_supports_detected_modality(
                normalized_modality, declared_modalities, capabilities
            ):
                continue

            endpoint = self.registry.get_agent(agent_name)
            if endpoint is not None:
                candidates.append(endpoint)

        if not candidates:
            raise ValueError(
                f"Detected modality '{normalized_modality}' has no retrieval agent "
                f"registered for tenant '{tenant_id}'"
            )
        return candidates[0]

    async def _collect_detected_modality_evidence(
        self,
        *,
        query: str,
        tenant_id: str,
        detected_modalities: List[str],
        top_k: int = 10,
    ) -> ModalityCoverage:
        """Run one retrieval per detected modality, all at once.

        Each leg's answer is recorded under its agent's name, in the order the
        modalities were detected; a leg that fails (transport error, error
        status, unusable payload) is recorded as an ``error`` entry naming the
        modality and the cause, and leaves the other legs' answers as they
        are. When two modalities resolve to one agent, its first successful
        answer is kept. A modality with no retrieval agent, or an unreadable
        agents config, raises before any leg runs.
        """
        coverage = ModalityCoverage()
        from cogniverse_foundation.config.utils import get_config

        agents_config = (
            await asyncio.to_thread(
                get_config, tenant_id=tenant_id, config_manager=self._config_manager
            )
        ).get("agents", {})
        legs = [
            (
                modality,
                self._resolve_detected_modality_endpoint(
                    modality, tenant_id, agents_config
                ),
            )
            for modality in self._normalize_detected_modalities(detected_modalities)
        ]

        async def retrieve(modality: str, endpoint: Any) -> tuple[Any, Optional[str]]:
            """The leg's reply, and why it cannot be used when it cannot."""
            payload = {
                "agent_name": endpoint.name,
                "query": query,
                "context": step_context(tenant_id),
                "modality": modality,
                "top_k": top_k,
                "limit": top_k,
            }
            failure: Optional[str] = None
            result: Any = None
            try:
                client = (
                    self._http_client_override
                    if self._http_client_override is not None
                    else await _get_http_client()
                )
                response = await client.post(
                    f"{endpoint.url}{endpoint.process_endpoint}",
                    json=payload,
                    headers=trace_headers(),
                    timeout=httpx.Timeout(endpoint.timeout, connect=10.0),
                )
                response.raise_for_status()
                result = response.json()
            except (httpx.HTTPError, ValueError) as exc:
                failure = f"{type(exc).__name__}: {exc}" if str(exc) else repr(exc)
            return result, failure

        replies = await asyncio.gather(*(retrieve(*leg) for leg in legs))
        for (modality, endpoint), (result, failure) in zip(legs, replies):
            take_reply_degradations(result, endpoint.name)
            snippets: List[Dict[str, Any]] = []
            if failure is None and not isinstance(result, dict):
                failure = f"unexpected payload type {type(result).__name__}"
            if failure is None and result.get("status") in FAILED_STEP_STATUSES:
                failure = (
                    f"status '{result['status']}': "
                    f"{result.get('message') or result.get('error') or 'no detail'}"
                )
            if failure is None:
                snippets = self._extract_evidence_from_results({endpoint.name: result})
                if result.get("results") and not snippets:
                    failure = "returned results but none could be coerced into evidence"

            if failure is not None:
                logger.error(
                    "Coverage retrieval for modality '%s' via %s failed: %s",
                    modality,
                    endpoint.name,
                    failure,
                )
                coverage.legs.append(
                    {"modality": modality, "agent": endpoint.name, "status": "error"}
                )
                coverage.agent_results.setdefault(
                    endpoint.name,
                    {
                        "status": "error",
                        "agent": endpoint.name,
                        "modality": modality,
                        "message": (
                            f"Coverage retrieval for modality '{modality}' via "
                            f"{endpoint.name} failed: {failure}"
                        ),
                    },
                )
                continue

            for snippet in snippets:
                snippet.setdefault("modality", modality)
            coverage.evidence.extend(snippets)
            coverage.legs.append(
                {
                    "modality": modality,
                    "agent": endpoint.name,
                    "status": str(result.get("status") or "success"),
                }
            )
            recorded = coverage.agent_results.get(endpoint.name)
            if recorded is None or recorded.get("status") in FAILED_STEP_STATUSES:
                coverage.agent_results[endpoint.name] = result

        return coverage

    @staticmethod
    def _rank_evidence_for_metadata(
        evidence: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        """Rank evidence snippets for the ``iterative_loop.top_hits`` field.

        Sorts by descending ``score`` (snippets without a score sort
        after scored ones) and reshapes each entry to the
        ``{source_doc_id, segment_id, ts_start, ts_end, score}`` schema
        the BRIGHT probe harness asserts against. Keeps the input list
        immutable so callers retain the full snippet for other paths.
        """
        scored: List[Dict[str, Any]] = []
        unscored: List[Dict[str, Any]] = []
        for hit in evidence:
            if not isinstance(hit, dict):
                continue
            entry = {
                "source_doc_id": str(hit.get("source_doc_id") or ""),
                "video_id": str(hit.get("source_doc_id") or hit.get("video_id") or ""),
                "segment_id": str(hit.get("segment_id") or ""),
                "ts_start": coerce_float(hit.get("ts_start")),
                "ts_end": coerce_float(hit.get("ts_end")),
                "score": hit.get("score"),
            }
            if entry["score"] is None:
                unscored.append(entry)
            else:
                scored.append(entry)
        scored.sort(key=lambda h: coerce_float(h.get("score")), reverse=True)
        return scored + unscored

    @staticmethod
    def _deduplicate_evidence(
        snippets: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        """Drop snippets the loop has already seen (same doc+segment+text)."""
        seen: set = set()
        unique: List[Dict[str, Any]] = []
        for snippet in snippets:
            key = (
                snippet.get("source_doc_id", ""),
                snippet.get("segment_id", ""),
                snippet.get("text", "")[:200],
            )
            if key in seen:
                continue
            seen.add(key)
            unique.append(snippet)
        return unique

    async def _reformulate_query(
        self, query: str, missing_aspects: List[str]
    ) -> tuple[str, str]:
        """Run the query analysis module and return (reformulated, rationale).

        With empty ``missing_aspects`` the reformulator works from the
        original query alone; otherwise the missing aspects are appended so
        it targets the gaps the gate identified or the caller's constraints.

        A malformed LM answer comes back from the analysis module as its
        named fallback, whose enhanced query is the seeded query. An LM or
        extractor that could not answer raises: the loop does not re-run a
        search on a reformulation that never happened.
        """
        seeded_query = _focused_query(query, missing_aspects)
        analysis_module = self._get_query_analysis_module()
        prediction = await asyncio.to_thread(
            analysis_module,
            query=seeded_query,
            search_context="general",
        )

        reformulated_query = getattr(prediction, "enhanced_query", None) or seeded_query
        rationale = getattr(prediction, "reasoning", "") or ""
        return reformulated_query, rationale

    def _build_gate_module(self, evidence_chars: int):
        """Return the DSPy module that drives the sufficient-context gate.

        One ``Predict`` call reads evidence that fits its prompt; its
        ``rationale`` is the verdict's explanation. Evidence above the
        promotion threshold goes through ``InstrumentedRLM``, which reads it in
        iterative steps.
        """
        if evidence_chars > _ITER_GATE_RLM_PROMOTION_CHARS:
            from cogniverse_agents.inference.instrumented_rlm import InstrumentedRLM

            tenant_id = (
                _request_tenant_id.get()
                or getattr(self.deps, "tenant_id", None)
                or SYSTEM_TENANT_ID
            )
            # The gate's REPL iterations report on the workflow's own task.
            event_queue = current_event_queue()
            return InstrumentedRLM(
                SufficientContextSignature,
                event_queue=event_queue,
                task_id=(
                    event_queue.task_id
                    if event_queue is not None
                    else f"sufficient_context_gate_{uuid.uuid4().hex[:8]}"
                ),
                tenant_id=event_queue.tenant_id
                if event_queue is not None
                else tenant_id,
                max_iterations=_ITER_GATE_RLM_MAX_ITERATIONS,
            )
        return dspy.Predict(SufficientContextSignature)

    async def _run_sufficiency_gate(
        self,
        original_query: str,
        accumulated_evidence: List[Dict[str, Any]],
        iteration_idx: int,
    ) -> Dict[str, Any]:
        """Invoke the sufficient-context gate and return its decision dict.

        When the gate is promoted to ``InstrumentedRLM`` (evidence JSON
        above the promotion threshold), the call is wrapped in an
        ``InstrumentedRLM.run`` telemetry span carrying the number of
        REPL iterations the RLM actually used, so callers can correlate
        the heavier substrate with its iteration cost.
        """
        from cogniverse_agents.inference.instrumented_rlm import (
            InstrumentedRLM,
            rlm_run_span,
        )

        evidence_chars = len(json.dumps(accumulated_evidence, default=str))
        module = self._build_gate_module(evidence_chars)
        is_rlm = isinstance(module, InstrumentedRLM)

        async def _invoke() -> Any:
            return await asyncio.to_thread(
                module,
                original_query=original_query,
                accumulated_evidence=accumulated_evidence,
                iteration_idx=iteration_idx,
            )

        prediction: Any = None
        gate_error: Optional[Exception] = None
        if is_rlm:
            tenant_id = (
                _request_tenant_id.get()
                or getattr(self.deps, "tenant_id", None)
                or SYSTEM_TENANT_ID
            )
            with rlm_run_span(
                getattr(self, "telemetry_manager", None),
                tenant_id=tenant_id,
                max_iterations=int(getattr(module, "max_iterations", 0)),
                attributes={
                    "iteration_idx": int(iteration_idx),
                    "evidence_chars": int(evidence_chars),
                },
            ) as run_span:
                try:
                    prediction = await _invoke()
                except Exception as exc:
                    gate_error = exc
                run_span.record(prediction)
        else:
            try:
                prediction = await _invoke()
            except Exception as exc:
                gate_error = exc

        if gate_error is not None:
            logger.warning(
                "Sufficient-context gate failed at iter=%d (%s); "
                "defaulting to insufficient to keep loop honest",
                iteration_idx,
                gate_error,
            )
            return {
                "sufficient": False,
                "missing_aspects": [],
                "confidence": 0.0,
                "rationale": f"gate_error: {type(gate_error).__name__}",
            }

        missing = getattr(prediction, "missing_aspects", None) or []
        if not isinstance(missing, list):
            missing = [str(missing)]
        try:
            confidence = float(getattr(prediction, "confidence", 0.0) or 0.0)
        except (TypeError, ValueError):
            confidence = 0.0
        return {
            "sufficient": bool(getattr(prediction, "sufficient", False)),
            "missing_aspects": [str(a) for a in missing],
            "confidence": confidence,
            "rationale": str(getattr(prediction, "rationale", "") or ""),
        }

    @staticmethod
    def _evidence_token_estimate(evidence: List[Dict[str, Any]]) -> int:
        """Estimate gate-prompt tokens including dspy adapter scaffolding.

        The token budget for the iterative loop is a budget on what gets
        sent to the LM at the *next* gate call. dspy's chat adapter wraps
        ``SufficientContextSignature`` with the full input/output schema
        descriptions, field markers, and CoT instructions — roughly
        ``_GATE_PROMPT_SCAFFOLDING_CHARS`` characters before any user
        content. Counting only the evidence JSON (as a naive chars/4)
        understates the actual LM prompt by an order of magnitude and
        lets the loop keep iterating long after the per-call prompt has
        outgrown the budget. We add the scaffolding constant to the
        evidence JSON length and divide by 4 for an approximate token
        count.
        """
        evidence_chars = len(json.dumps(evidence, default=str))
        return (_GATE_PROMPT_SCAFFOLDING_CHARS + evidence_chars) // 4

    @staticmethod
    def _evidence_video_anchor(
        evidence: List[Dict[str, Any]],
    ) -> Optional[Dict[str, Any]]:
        """Find the first evidence snippet with a usable doc + timestamp
        anchor — used to scope the KG traversal expansion call."""
        for snippet in evidence:
            doc_id = snippet.get("source_doc_id")
            if not doc_id:
                continue
            ts_start = snippet.get("ts_start", 0.0) or 0.0
            ts_end = snippet.get("ts_end", 0.0) or 0.0
            return {
                "source_doc_id": doc_id,
                "ts_start": coerce_float(ts_start),
                "ts_end": coerce_float(ts_end),
            }
        return None

    async def _expand_via_kg_traversal(
        self,
        evidence: List[Dict[str, Any]],
        missing_aspects: List[str],
        tenant_id: str,
        session_id: Optional[str],
    ) -> List[Dict[str, Any]]:
        """Call ``kg_traversal_agent`` (if registered) to expand the
        evidence frontier into the knowledge graph, scoped to the video
        + time window of the strongest existing evidence snippet."""
        try:
            endpoint = self.registry.get_agent("kg_traversal_agent")
        except Exception:
            endpoint = None
        if endpoint is None:
            return []

        anchor = self._evidence_video_anchor(evidence)
        if anchor is None:
            return []

        context = step_context(tenant_id, session_id)

        seed_subject = (
            missing_aspects[0] if missing_aspects else anchor["source_doc_id"]
        )
        payload = {
            "agent_name": "kg_traversal_agent",
            "query": "; ".join(missing_aspects) if missing_aspects else "",
            "context": context,
            "start_subject_key": seed_subject,
            "max_depth": 2,
            "max_edges": 50,
        }

        client = (
            self._http_client_override
            if self._http_client_override is not None
            else await _get_http_client()
        )
        try:
            response = await client.post(
                f"{endpoint.url}{endpoint.process_endpoint}",
                json=payload,
                headers=trace_headers(),
                timeout=httpx.Timeout(endpoint.timeout, connect=10.0),
            )
            response.raise_for_status()
            result = response.json()
        except Exception as exc:
            logger.debug(
                "kg_traversal expansion failed (%s: %s); continuing without it",
                type(exc).__name__,
                exc,
            )
            return []
        take_reply_degradations(result, "kg_traversal_agent")

        self._emit_kg_traversal_span(
            tenant_id=tenant_id,
            node_name=str(seed_subject),
            anchor=anchor,
            result=result,
        )
        return self._extract_evidence_from_results({"kg_traversal_agent": result})

    def _emit_kg_traversal_span(
        self,
        *,
        tenant_id: str,
        node_name: str,
        anchor: Dict[str, Any],
        result: Dict[str, Any],
    ) -> None:
        """Emit a ``KnowledgeGraphTraversalAgent.traverse`` span carrying the
        seed subject, the evidence time window, and the traversed node ids."""
        if not (hasattr(self, "telemetry_manager") and self.telemetry_manager):
            return
        try:
            node_ids = [
                n.get("name") for n in (result.get("nodes") or []) if n.get("name")
            ]
            with self.telemetry_manager.span(
                name="KnowledgeGraphTraversalAgent.traverse",
                tenant_id=tenant_id,
                attributes={
                    "node_name": node_name,
                    "filter_ts_start": float(anchor["ts_start"]),
                    "filter_ts_end": float(anchor["ts_end"]),
                    "result_node_ids": json.dumps(node_ids),
                },
            ):
                pass
        except Exception as exc:
            logger.debug("Failed to emit kg traversal span: %s", exc)

    def _emit_retrieval_iteration_span(
        self,
        *,
        tenant_id: str,
        iteration_idx: int,
        sufficiency_score: Optional[float],
        exit_reason: str,
        evidence_count: int,
        session_id: Optional[str] = None,
        inbound_constraints_applied: Optional[List[str]] = None,
    ) -> None:
        """Emit a ``retrieval_iteration`` Phoenix span carrying
        ``iteration_idx``, ``exit_reason``, ``evidence_count`` and, for an
        iteration the sufficiency gate judged, its ``sufficiency_score``, so
        trajectory-level evaluation can grade each loop iteration
        independently.

        ``session_id`` + ``inbound_constraints_applied`` are added as
        attributes so end-to-end tests can query Phoenix spans by
        session_id (deterministic across runs) to verify the inbound
        channel reached the orchestrator's loop even when the
        OTEL-context trace_id isn't propagated to the response.
        """
        if not (hasattr(self, "telemetry_manager") and self.telemetry_manager):
            return
        try:
            attrs: Dict[str, Any] = {
                "iteration_idx": int(iteration_idx),
                "exit_reason": exit_reason,
                "evidence_count": int(evidence_count),
            }
            if sufficiency_score is not None:
                attrs["sufficiency_score"] = float(sufficiency_score)
            if session_id:
                attrs["session_id"] = session_id
            if inbound_constraints_applied:
                # Phoenix expects string-valued attributes; serialize
                # the list compactly so consumers can split if needed.
                attrs["inbound_constraints_applied"] = "|".join(
                    inbound_constraints_applied
                )
            with self.telemetry_manager.span(
                name="retrieval_iteration",
                tenant_id=tenant_id,
                attributes=attrs,
            ):
                pass
        except Exception as exc:
            logger.debug("Failed to emit retrieval_iteration span: %s", exc)

    async def _iterative_retrieval_loop(
        self,
        query: str,
        plan: OrchestrationPlan,
        *,
        tenant_id: str,
        workflow_id: str,
        session_id: Optional[str],
        agent_results_sink: Dict[str, Any],
        inbound_queue: InboundQueue | RedisInboundQueue | None = None,
        execution_order_sink: Optional[List[str]] = None,
        agent_observations_sink: Optional[List[Dict[str, Any]]] = None,
        seed_evidence: Optional[List[Dict[str, Any]]] = None,
    ) -> AccumulatedEvidence:
        """Run the retrieve → gate → reformulate loop bounded by hard caps.

        The loop IS the retrieval path — there is no fallback to a
        single-shot execution. Bounded by ``SystemConfig.iter_retrieval_max_iter``
        iterations, ``SystemConfig.iter_retrieval_token_budget`` cumulative tokens
        across all evidence, and ``SystemConfig.iter_retrieval_wall_clock_ms``
        wall-clock milliseconds. ``seed_evidence`` lets the caller preload
        coverage evidence so the gate sees the full multi-modal set from the
        outset.

        ``agent_results_sink`` receives the per-agent results from each
        iteration so the caller can keep emitting them (the orchestration
        envelope still surfaces agent_results) without re-running steps.

        A successful entity extraction or profile selection is reused by
        later rounds rather than re-run. Answer steps (summary, report) run
        once after the loop, on the last round's results, whatever the exit.
        """
        loop_started = time.monotonic()
        # ``raw_accumulated`` keeps every snippet that came back from a
        # sub-agent so the gate sees the full weight of what was retrieved
        # (e.g. multiple corroborating hits for the same fact). The dedup'd
        # ``accumulated`` is what we hand back to the caller — that's the
        # clean, presentation-ready evidence set the answer is grounded on.
        # The split matters for RLM promotion: when many corroborating hits
        # come back, the raw JSON pushes ``evidence_chars`` above the
        # promotion threshold and the gate runs through the RLM substrate
        # instead of a single CoT call.
        raw_accumulated: List[Dict[str, Any]] = list(seed_evidence or [])
        accumulated: List[Dict[str, Any]] = self._deduplicate_evidence(raw_accumulated)
        gate_output: Dict[str, Any] = {}
        exit_reason = "max_iter"
        partial_due_to_budget = False
        partial_due_to_timeout = False
        trace_id = ""

        # Capture the active trace id for the AccumulatedEvidence return.
        # OpenTelemetry exposes the current span via ``opentelemetry.trace``;
        # if that import fails or no span is active, trace_id stays empty.
        try:  # pragma: no cover - opentelemetry optional in some envs
            from opentelemetry import trace as _otel_trace

            current_span = _otel_trace.get_current_span()
            ctx = current_span.get_span_context()
            if ctx and ctx.trace_id:
                trace_id = f"{ctx.trace_id:032x}"
        except Exception:
            trace_id = ""

        # Constraint messages drained from the inbound queue across the
        # loop, prepended to ``missing_aspects`` at each iteration so
        # the reformulator sees the caller's steering. We keep them
        # across iterations (rather than re-applying on each drain)
        # so a constraint sent at iter 0 still influences iter 2's
        # reformulation. The list grows monotonically until loop exit.
        accumulated_inbound_constraints: List[str] = []
        # Per-iter trajectory: missing_aspects (input to reformulate),
        # reformulated_query (LM output), evidence_added_count (snippets
        # this iter contributed before dedup), duration_ms. Tests assert
        # byte-equal against per-iter goldens.
        loop_trajectory: List[Dict[str, Any]] = []
        iterations_executed = 0
        # Results later rounds reuse instead of re-running the step.
        pinned: Dict[str, Any] = {}
        # Answer steps run once, after the loop, on the final round's results.
        answer_agents = frozenset(
            step.agent_name
            for step in plan.steps
            if _canonical_agent_name(step.agent_name) in _ANSWER_AGENTS_CONSUMING_SEARCH
        )
        # The plan's own query enhancement step rewrites each round's query.
        plan_rewrites_query = any(
            _canonical_agent_name(step.agent_name) == "query_enhancement_agent"
            for step in plan.steps
        )
        round_results: Dict[str, Any] = {}
        final_gate: Optional[Awaitable[Dict[str, Any]]] = None
        # Read loop-tuning caps from SystemConfig (set at runtime
        # startup from ITER_RETRIEVAL_* env vars). Read once per
        # /process call so a live ConfigManager update between
        # requests takes effect.
        _sys_cfg = self._config_manager.get_system_config()
        # Module-level overrides (set by tests via monkeypatch) take
        # precedence over SystemConfig. Production leaves them None.
        _max_iter = (
            _ITER_RETRIEVAL_MAX_ITER
            if _ITER_RETRIEVAL_MAX_ITER is not None
            else _sys_cfg.iter_retrieval_max_iter
        )
        _token_budget = (
            _ITER_RETRIEVAL_TOKEN_BUDGET
            if _ITER_RETRIEVAL_TOKEN_BUDGET is not None
            else _sys_cfg.iter_retrieval_token_budget
        )
        _wall_clock_ms = (
            _ITER_RETRIEVAL_WALL_CLOCK_MS
            if _ITER_RETRIEVAL_WALL_CLOCK_MS is not None
            else _sys_cfg.iter_retrieval_wall_clock_ms
        )
        for iter_idx in range(_max_iter):
            iteration_started = time.monotonic()
            await publish_phase(
                "retrieval_iteration", f"Retrieval iteration {iter_idx + 1}"
            )

            # Drain inbound messages BEFORE building the next iteration's
            # query so user-injected constraints land in this iter's
            # reformulation, not the one after. A ``stop`` tag triggers
            # cooperative cancellation with the partial evidence
            # accumulated so far.
            if inbound_queue is not None:
                inbound_msgs = await inbound_queue.drain()
                for msg in inbound_msgs:
                    if "stop" in msg.tags:
                        exit_reason = "user_stop"
                        break
                    if (
                        "constraint" in msg.tags or "interrupt" in msg.tags
                    ) and msg.content:
                        accumulated_inbound_constraints.append(msg.content)
                if exit_reason == "user_stop":
                    break

            base_missing = gate_output.get("missing_aspects", []) if gate_output else []
            # Inbound constraints take precedence over gate-derived
            # missing_aspects — the caller's explicit steering is more
            # specific than the gate's inferred gaps.
            missing_aspects = list(accumulated_inbound_constraints) + list(base_missing)
            # The first pass, with no gap or constraint to steer toward, runs
            # the query as asked.
            if iter_idx == 0 and not missing_aspects:
                reformulated_query = query
            elif plan_rewrites_query:
                reformulated_query = _focused_query(query, missing_aspects)
            else:
                reformulated_query, _ = await self._reformulate_query(
                    query, missing_aspects
                )

            # Inject the reformulated query into every plan step so the
            # execution path re-runs against the targeted question.
            for step in plan.steps:
                step.input_data["query"] = reformulated_query

            iter_results = await self._execute_plan(
                plan,
                workflow_id=workflow_id,
                tenant_id=tenant_id,
                session_id=session_id,
                execution_order_sink=execution_order_sink,
                agent_observations_sink=agent_observations_sink,
                completed=pinned,
                deferred=answer_agents,
            )
            agent_results_sink.update(iter_results)
            round_results = iter_results
            pinned.update(
                (agent, result)
                for agent, result in iter_results.items()
                if _canonical_agent_name(agent) in _PINNED_ACROSS_ROUNDS
                and isinstance(result, dict)
                and result.get("status") not in FAILED_STEP_STATUSES | {PARTIAL_STATUS}
            )

            new_snippets = self._extract_evidence_from_results(iter_results)
            raw_accumulated = raw_accumulated + new_snippets
            accumulated = self._deduplicate_evidence(raw_accumulated)

            # Convergence heuristic — small / cautious LMs (gemma-class
            # student models) keep returning ``sufficient=False`` on the
            # gate question even when 3+ evidence snippets already span
            # the query's main aspects. The orchestrator must not run
            # unbounded retrievals chasing the gate's perfectionism. From
            # the second iteration onward, if every retrieval step in the
            # plan (every step but enrichment) contributed at least one
            # usable evidence snippet this round, the loop has converged:
            # continuing would just re-query the same agents with the same
            # reformulated query and return the same evidence. The loop
            # exits whatever the gate would say, so the gate is not asked
            # and ``final_gate_output`` is empty. A constraint is folded
            # into THIS iteration's reformulation (above) and the evidence
            # is gathered against it before this check, so it never blocks
            # convergence.
            retrieval_results = {
                agent: result
                for agent, result in iter_results.items()
                if _canonical_agent_name(agent) not in _ENRICHMENT_AGENTS
            }
            converged = (
                iter_idx >= 1
                and bool(retrieval_results)
                and all(
                    bool(self._extract_evidence_from_results({agent: result}))
                    for agent, result in retrieval_results.items()
                )
            )
            if converged:
                gate_output = {}
            elif iter_idx + 1 >= _max_iter:
                # The loop ends after this round whatever the gate says, so
                # its verdict only labels the exit and reports the gaps; it
                # runs alongside the answer step after the loop.
                final_gate = self._run_sufficiency_gate(
                    original_query=query,
                    accumulated_evidence=raw_accumulated,
                    iteration_idx=iter_idx,
                )
            else:
                gate_output = await self._run_sufficiency_gate(
                    original_query=query,
                    accumulated_evidence=raw_accumulated,
                    iteration_idx=iter_idx,
                )

            iterations_executed = iter_idx + 1

            # Record per-iter trajectory snapshot. Captured here so
            # both the early-break paths (sufficient / max_iter /
            # token_budget / wall_clock) and the loop-completes-
            # naturally path see the iteration's inputs + outputs.
            iter_duration_ms = (time.monotonic() - iteration_started) * 1000.0
            loop_trajectory.append(
                {
                    "iteration_idx": iter_idx,
                    "missing_aspects": list(missing_aspects),
                    "reformulated_query": reformulated_query,
                    "evidence_added_count": len(new_snippets),
                    "duration_ms": iter_duration_ms,
                }
            )
            if final_gate is not None:
                break

            self._emit_retrieval_iteration_span(
                tenant_id=tenant_id,
                iteration_idx=iterations_executed,
                sufficiency_score=gate_output.get("confidence"),
                exit_reason="in_progress",
                evidence_count=len(accumulated),
                session_id=session_id,
                inbound_constraints_applied=list(accumulated_inbound_constraints),
            )

            if converged:
                exit_reason = "sufficient"
                break

            # Honor a ``sufficient`` gate decision only from the second
            # iteration onwards. Real-world LMs (especially smaller
            # student models) can flip between sufficient/insufficient on
            # the same evidence run-to-run; declaring "done" on the first
            # iteration with only a single retrieval pass behind us makes
            # the loop dependent on whichever way the model leans this
            # call. Requiring iter_idx >= 1 forces at least one
            # corroborating retrieval pass before we trust the gate.
            if iter_idx >= 1 and gate_output.get("sufficient"):
                exit_reason = "sufficient"
                break

            if iterations_executed >= _max_iter:
                exit_reason = "max_iter"
                break

            # Token budget reflects what the *next* gate call would send to
            # the LM, so we measure against the raw accumulated set (the
            # same set fed to the gate). Otherwise dedup hides the real
            # prompt cost and the loop keeps iterating past the cap.
            if self._evidence_token_estimate(raw_accumulated) > _token_budget:
                exit_reason = "token_budget"
                partial_due_to_budget = True
                break

            elapsed_ms = (time.monotonic() - loop_started) * 1000.0
            if elapsed_ms > _wall_clock_ms:
                exit_reason = "wall_clock"
                partial_due_to_timeout = True
                break

            # Otherwise keep going — expand the frontier via KG traversal
            # when an anchor is available, then loop back into the next
            # reformulation pass.
            kg_snippets = await self._expand_via_kg_traversal(
                accumulated,
                gate_output.get("missing_aspects", []),
                tenant_id=tenant_id,
                session_id=session_id,
            )
            if kg_snippets:
                raw_accumulated = raw_accumulated + kg_snippets
                accumulated = self._deduplicate_evidence(raw_accumulated)

            # Defensive guard against runaway iterations from clock skew.
            del iteration_started

        answer_step: Optional[Awaitable[Dict[str, Any]]] = None
        if answer_agents and iterations_executed:
            answer_step = self._execute_plan(
                plan,
                workflow_id=workflow_id,
                tenant_id=tenant_id,
                session_id=session_id,
                execution_order_sink=execution_order_sink,
                agent_observations_sink=agent_observations_sink,
                completed=round_results,
                deferred=frozenset(
                    step.agent_name
                    for step in plan.steps
                    if step.agent_name not in answer_agents
                    and step.agent_name not in round_results
                ),
            )
        outcomes = await asyncio.gather(
            *(step for step in (final_gate, answer_step) if step is not None),
            return_exceptions=True,
        )
        for outcome in outcomes:
            if isinstance(outcome, BaseException):
                raise outcome
        if final_gate is not None:
            gate_output = outcomes[0]
            self._emit_retrieval_iteration_span(
                tenant_id=tenant_id,
                iteration_idx=iterations_executed,
                sufficiency_score=gate_output.get("confidence"),
                exit_reason="in_progress",
                evidence_count=len(accumulated),
                session_id=session_id,
                inbound_constraints_applied=list(accumulated_inbound_constraints),
            )
            exit_reason = (
                "sufficient"
                if iterations_executed >= 2 and gate_output.get("sufficient")
                else "max_iter"
            )
        if answer_step is not None:
            answers = outcomes[-1]
            agent_results_sink.update(
                (agent, answers[agent]) for agent in answer_agents if agent in answers
            )

        loop_duration_ms = (time.monotonic() - loop_started) * 1000.0
        return AccumulatedEvidence(
            evidence=accumulated,
            iterations_executed=iterations_executed,
            exit_reason=exit_reason,
            final_gate_output=gate_output,
            partial_due_to_budget=partial_due_to_budget,
            partial_due_to_timeout=partial_due_to_timeout,
            trace_id=trace_id,
            inbound_constraints_applied=list(accumulated_inbound_constraints),
            loop_trajectory=list(loop_trajectory),
            duration_ms=loop_duration_ms,
            per_iter_duration_ms=[t["duration_ms"] for t in loop_trajectory],
        )

    def _aggregate_results(
        self, query: str, agent_results: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Cross-modal fusion of the steps that produced an answer.

        ``aggregated_content`` is the reader's answer: each step's own answer
        text (``_step_answer_text``; a search step's hits under ``query``, the
        question as asked), arranged by the fusion strategy selected for the
        query and the steps' modalities. Enrichment steps (query
        enhancement, entity extraction, profile selection) feed later steps
        and are fused only when the plan produced nothing else.

        A step that failed carries no answer, so its error entry is kept in
        ``results`` for the caller but never fused into ``aggregated_content``.
        The returned ``status`` is the orchestration's outcome:
        ``failed`` when no step produced an answer, ``partial`` when any step
        failed or reported a partial answer of its own, ``success`` otherwise.
        """
        # Detect modalities and build task_results structure
        results: Dict[str, Any] = {}
        task_results = {}
        agent_modalities = {}
        failed = []
        degraded = []

        for agent_name, result in agent_results.items():
            if isinstance(result, BaseModel):
                result_data = result.model_dump()
            else:
                result_data = result
            results[agent_name] = result_data

            status = (
                result_data.get("status") if isinstance(result_data, dict) else None
            )
            if status in FAILED_STEP_STATUSES:
                failed.append(agent_name)
                continue
            if status == PARTIAL_STATUS:
                degraded.append(agent_name)

            modality = self._step_modality(agent_name, result_data)
            agent_modalities[agent_name] = modality

            reported = parse_confidence(
                result_data.get("confidence")
                if isinstance(result_data, dict)
                else None,
                default=math.nan,
            )
            reported_confidence = None if math.isnan(reported) else reported

            retrieval = _is_retrieval_step(result_data)
            task_results[agent_name] = {
                "agent": agent_name,
                "modality": modality,
                "result": result_data,
                "text": (
                    _retrieval_step_text(result_data, query)
                    if retrieval
                    else _step_answer_text(result_data)
                ),
                "retrieval": retrieval,
                "confidence": (
                    0.5 if reported_confidence is None else reported_confidence
                ),
                "reported_confidence": reported_confidence,
            }

        if not task_results:
            return {
                "query": query,
                "status": FAILED_STATUS,
                "message": "No orchestration step completed successfully",
                "results": results,
                "fusion_quality": {
                    "strategy": FusionStrategy.SIMPLE.value,
                    "modality_count": 0,
                    "modalities": [],
                    "confidence": 0.0,
                },
                "aggregated_content": "",
            }

        answering = {
            name: entry
            for name, entry in task_results.items()
            if _canonical_agent_name(name) not in _ENRICHMENT_AGENTS
        }
        fused_steps = answering or task_results
        fused_modalities = {name: agent_modalities[name] for name in fused_steps}
        # A summary or report of the searched content adds no modality of its
        # own, so the strategy is chosen on what the plan searched.
        searched_modalities = {
            name: modality
            for name, modality in fused_modalities.items()
            if fused_steps[name]["retrieval"]
        } or fused_modalities

        fusion_strategy = self._select_fusion_strategy(query, searched_modalities)

        # Dispatch to fusion method
        if fusion_strategy == FusionStrategy.SCORE_BASED:
            fused = self._fuse_by_score(fused_steps)
        elif fusion_strategy == FusionStrategy.HIERARCHICAL:
            fused = self._fuse_hierarchically(fused_steps, fused_modalities)
        else:
            fused = self._fuse_simple(fused_steps)

        modalities = list(dict.fromkeys(searched_modalities.values()))
        fusion_quality = {
            "strategy": fusion_strategy.value,
            "modality_count": len(modalities),
            "modalities": modalities,
            "confidence": fused["confidence"],
        }

        aggregated = {
            "query": query,
            "status": PARTIAL_STATUS if (failed or degraded) else "success",
            "results": results,
            "fusion_strategy": fusion_strategy.value,
            "fusion_quality": fusion_quality,
            "aggregated_content": fused["content"],
        }
        if failed or degraded:
            aggregated["message"] = (
                "Some orchestration steps did not complete successfully"
            )
        return aggregated

    def _step_modality(self, agent_name: str, result: Any) -> str:
        """The modality a step searched, as its payload reports it (a search
        step's ``modality``); a step that reports none is classified by its
        agent's name."""
        reported = result.get("modality") if isinstance(result, dict) else None
        if reported in _FUSION_MODALITIES:
            return reported
        return self._detect_agent_modality(agent_name)

    def _detect_agent_modality(self, agent_name: str) -> str:
        """Detect modality from agent name."""
        name_lower = agent_name.lower()
        if "video" in name_lower:
            return "video"
        elif "image" in name_lower:
            return "image"
        elif "audio" in name_lower:
            return "audio"
        elif "document" in name_lower:
            return "document"
        return "text"

    def _select_fusion_strategy(
        self, query: str, agent_modalities: Dict[str, str]
    ) -> FusionStrategy:
        """Select fusion strategy based on query and modalities."""
        modalities = set(agent_modalities.values())
        query_lower = query.lower()

        # Temporal fusion for time-related queries with multiple modalities
        temporal_keywords = [
            "timeline",
            "sequence",
            "chronological",
            "when",
            "duration",
        ]
        if any(kw in query_lower for kw in temporal_keywords) and len(modalities) > 1:
            return FusionStrategy.TEMPORAL

        # Hierarchical fusion for comparison queries
        hierarchical_keywords = ["compare", "contrast", "difference", "versus", "vs"]
        if any(kw in query_lower for kw in hierarchical_keywords):
            return FusionStrategy.HIERARCHICAL

        # Score-based for multi-modality queries
        if len(modalities) > 1:
            return FusionStrategy.SCORE_BASED

        return FusionStrategy.SIMPLE

    def _fuse_by_score(self, task_results: Dict[str, Dict]) -> Dict[str, Any]:
        """Score-based fusion: each step's answer under its agent and the
        modality it searched, highest confidence first, with the confidence
        the step reported when it reported one."""
        if not task_results:
            return {"content": "", "confidence": 0.0}

        total_confidence = sum(tr["confidence"] for tr in task_results.values())

        if total_confidence == 0:
            weights = {tid: 1.0 / len(task_results) for tid in task_results}
        else:
            weights = {
                tid: tr["confidence"] / total_confidence
                for tid, tr in task_results.items()
            }

        def heading(tr: Dict[str, Any]) -> str:
            own = tr["reported_confidence"]
            facts = (
                tr["modality"]
                if own is None
                else f"{tr['modality']}, confidence {own:.2f}"
            )
            return f"**{_agent_label(tr['agent'])}** ({facts})"

        content_parts = [
            f"{heading(tr)}\n\n{tr['text']}"
            for tid, tr in sorted(
                task_results.items(), key=lambda x: weights[x[0]], reverse=True
            )
            if tr["text"]
        ]

        aggregated_confidence = sum(
            tr["confidence"] * weights[tid] for tid, tr in task_results.items()
        )

        return {
            "content": "\n\n".join(content_parts),
            "confidence": aggregated_confidence,
        }

    def _fuse_hierarchically(
        self, task_results: Dict[str, Dict], agent_modalities: Dict[str, str]
    ) -> Dict[str, Any]:
        """Hierarchical fusion: the steps' answers grouped under a heading per
        modality, in a fixed modality order."""
        if not task_results:
            return {"content": "", "confidence": 0.0}

        modality_groups: Dict[str, List] = {}
        for tid, tr in task_results.items():
            modality_groups.setdefault(tr["modality"], []).append(tr)

        content_parts = []
        total_confidence = 0.0
        modality_count = 0

        for modality in _FUSION_MODALITIES:
            if modality not in modality_groups:
                continue
            modality_count += 1
            tasks = modality_groups[modality]
            content_parts.append(f"## {modality.capitalize()} results")
            content_parts.extend(
                f"**{_agent_label(tr['agent'])}**\n\n{tr['text']}"
                for tr in tasks
                if tr["text"]
            )
            total_confidence += sum(tr["confidence"] for tr in tasks) / len(tasks)

        avg_confidence = (
            total_confidence / modality_count if modality_count > 0 else 0.0
        )
        return {"content": "\n\n".join(content_parts), "confidence": avg_confidence}

    def _fuse_simple(self, task_results: Dict[str, Dict]) -> Dict[str, Any]:
        """Simple fusion: the synthesized answers (a summary, a report) lead,
        then the search steps' hits, each group in execution order."""
        if not task_results:
            return {"content": "", "confidence": 0.0}

        total_confidence = sum(tr["confidence"] for tr in task_results.values())
        ordered = sorted(
            task_results.values(), key=lambda tr: bool(tr.get("retrieval"))
        )
        return {
            "content": "\n\n".join(tr["text"] for tr in ordered if tr["text"]),
            "confidence": total_confidence / len(task_results),
        }

    # Cancellation

    def cancel_workflow(self, workflow_id: str) -> bool:
        """Cancel an active workflow.

        Args:
            workflow_id: ID of the workflow to cancel

        Returns:
            True if workflow was cancelled, False if not found
        """
        if workflow_id not in self.active_workflows:
            return False

        self._cancelled_workflows.add(workflow_id)
        self.active_workflows.pop(workflow_id)
        logger.info(f"Workflow {workflow_id} cancelled")
        return True

    # Telemetry

    async def _emit_orchestration_span(
        self,
        tenant_id: str,
        workflow_id: str,
        query: str,
        agent_sequence: List[str],
        execution_time: float,
        success: bool,
        tasks_completed: int,
        pattern: str,
        execution_order: List[str],
        error_summary: Optional[str] = None,
        agent_observations: Optional[List[Dict[str, Any]]] = None,
    ) -> None:
        """Emit cogniverse.orchestration telemetry span."""
        if not self.telemetry_manager:
            logger.warning(
                "%s has no telemetry_manager; orchestration span not emitted "
                "(tenant=%s workflow=%s)",
                type(self).__name__,
                tenant_id,
                workflow_id,
            )
            return
        if success:
            if error_summary is not None:
                raise ValueError(
                    "successful orchestration cannot include error_summary"
                )
        elif not isinstance(error_summary, str) or not error_summary:
            raise ValueError("failed orchestration requires error_summary")
        elif len(error_summary) > 512:
            raise ValueError("orchestration error_summary cannot exceed 512 characters")
        try:
            from opentelemetry.trace import Status, StatusCode

            with self.telemetry_manager.span(
                name="cogniverse.orchestration",
                tenant_id=tenant_id,
            ) as span:
                output = {
                    "workflow_id": str(workflow_id),
                    "agent_sequence": list(agent_sequence) if agent_sequence else [],
                    "execution_order": list(execution_order),
                    "pattern": pattern,
                    "execution_time": float(execution_time),
                    "success": bool(success),
                    "tasks_completed": int(tasks_completed),
                }
                if agent_observations:
                    output["agent_observations"] = self._validated_agent_observations(
                        agent_sequence,
                        agent_observations,
                    )
                if error_summary is not None:
                    output["error_summary"] = error_summary
                record_span_io(
                    span,
                    input_value=query,
                    output=output,
                    operation=OP_ORCHESTRATION,
                )
                span.set_status(
                    Status(
                        StatusCode.OK if success else StatusCode.ERROR,
                        None if success else error_summary,
                    )
                )
        except Exception as exc:
            logger.warning(
                "Failed to emit orchestration telemetry: tenant=%s workflow=%s error=%s",
                tenant_id,
                workflow_id,
                exc,
            )

    @staticmethod
    def _agent_observation(
        agent_name: str,
        result: Any,
        execution_time: float,
    ) -> Dict[str, Any]:
        observation: Dict[str, Any] = {
            "agent_name": agent_name,
            "execution_time": float(execution_time),
            "success": not (
                isinstance(result, dict) and result.get("status") == "error"
            ),
        }
        if isinstance(result, dict) and result.get("confidence") is not None:
            confidence = result["confidence"]
            if (
                type(confidence) is not float
                or not math.isfinite(confidence)
                or not 0.0 <= confidence <= 1.0
            ):
                raise ValueError(
                    f"agent {agent_name} result confidence must be a finite float "
                    "between 0 and 1"
                )
            observation["confidence"] = confidence
        return observation

    @staticmethod
    def _validated_agent_observations(
        agent_sequence: List[str],
        observations: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        validated = []
        allowed_agents = set(agent_sequence)
        for observation in observations:
            if not isinstance(observation, dict):
                raise ValueError("agent observation must be a dict")
            required = {"agent_name", "execution_time", "success"}
            allowed = required | {"confidence"}
            if set(observation) - allowed or not required <= set(observation):
                raise ValueError(
                    "agent observation must contain agent_name, execution_time, "
                    "success, and optional confidence"
                )
            agent_name = observation["agent_name"]
            if not isinstance(agent_name, str) or agent_name not in allowed_agents:
                raise ValueError(
                    "agent observation references an agent outside agent_sequence"
                )
            execution_time = observation["execution_time"]
            if (
                type(execution_time) is not float
                or not math.isfinite(execution_time)
                or execution_time < 0.0
            ):
                raise ValueError(
                    "agent observation execution_time must be a non-negative "
                    "finite float"
                )
            if type(observation["success"]) is not bool:
                raise ValueError("agent observation success must be a bool")
            if "confidence" in observation:
                confidence = observation["confidence"]
                if (
                    type(confidence) is not float
                    or not math.isfinite(confidence)
                    or not 0.0 <= confidence <= 1.0
                ):
                    raise ValueError(
                        "agent observation confidence must be a finite float "
                        "between 0 and 1"
                    )
            validated.append(dict(observation))
        return validated

    @staticmethod
    def _execution_outcome(
        *,
        agent_sequence: List[str],
        agent_results: Dict[str, Any],
    ) -> tuple[bool, int]:
        successful_agents = {
            agent_name
            for agent_name, result in agent_results.items()
            if not (
                isinstance(result, dict)
                and result.get("status") in FAILED_STEP_STATUSES | {PARTIAL_STATUS}
            )
        }
        # A coverage leg answers beside the plan but is not one of its tasks.
        tasks_completed = len(successful_agents.intersection(agent_sequence))
        success = (
            bool(agent_sequence)
            and set(agent_sequence).issubset(successful_agents)
            and len(successful_agents) == len(agent_results)
        )
        return success, tasks_completed

    async def _emit_orchestration_outcome(
        self,
        state: _OrchestrationTelemetryState,
        *,
        success_override: Optional[bool] = None,
        error: BaseException | None = None,
        error_summary: str | None = None,
    ) -> None:
        if state.emission_attempted:
            raise RuntimeError(
                f"Orchestration telemetry was already attempted for {state.workflow_id}"
            )
        state.emission_attempted = True
        success, tasks_completed = self._execution_outcome(
            agent_sequence=state.agent_sequence,
            agent_results=state.agent_results,
        )
        if success_override is not None:
            success = success_override
        if error is not None and error_summary is not None:
            raise ValueError("provide error or error_summary, not both")
        if not success:
            error_summary = self._bounded_error_summary(
                error=error,
                error_summary=error_summary,
                agent_results=state.agent_results,
            )
        await self._emit_orchestration_span(
            tenant_id=state.tenant_id,
            workflow_id=state.workflow_id,
            query=state.query,
            agent_sequence=state.agent_sequence,
            execution_time=time.monotonic() - state.started_at,
            success=success,
            tasks_completed=tasks_completed,
            pattern=state.pattern,
            execution_order=state.execution_order,
            error_summary=error_summary,
            agent_observations=state.agent_observations,
        )

    @staticmethod
    def _bounded_error_summary(
        *,
        error: BaseException | None = None,
        error_summary: str | None = None,
        agent_results: Dict[str, Any] | None = None,
    ) -> str:
        if error is not None:
            detail = str(error).strip()
            summary = f"{type(error).__name__}: {detail}" if detail else repr(error)
        elif error_summary:
            summary = error_summary.strip()
        else:
            summary = ""
            for agent_name, result in (agent_results or {}).items():
                if isinstance(result, dict) and result.get("status") == "error":
                    detail = str(result.get("message") or "failed").strip()
                    summary = f"{agent_name}: {detail}"
                    break
            if not summary:
                summary = "Orchestration did not complete every planned agent"
        return summary[:512]

    async def _recall_past_plans(
        self, tenant_id: str, query: str
    ) -> Tuple[Optional[str], Optional[str]]:
        """The tenant's remembered outcomes for queries like ``query``, and the
        recall's error when memory could not be read.

        Past outcomes only steer the planner, so a memory outage plans without
        them; the error is returned so the response records the outage instead
        of reading as "no past outcomes". The first touch builds the tenant's
        Mem0 stack; both it and the search are blocking, so they run off the
        loop.
        """
        try:
            await asyncio.to_thread(self._ensure_memory_for_tenant, tenant_id)
            return await asyncio.to_thread(self.get_relevant_context, query), None
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            logger.warning(
                "Planning for tenant %s without past outcomes; memory recall "
                "failed: %s",
                tenant_id,
                error,
            )
            return None, error

    def _generate_summary(
        self,
        plan: OrchestrationPlan,
        agent_results: Dict[str, Any],
        coverage_legs: Sequence[Mapping[str, str]] = (),
    ) -> str:
        """The plan's executed and successful step counts, its agents and its
        reasoning, then one ``modality via agent (status)`` entry per coverage
        leg."""
        executed_steps = len(agent_results)
        successful_steps = sum(
            1
            for result in agent_results.values()
            if not (isinstance(result, dict) and result.get("status") == "error")
        )
        total_steps = len(plan.steps)

        summary = (
            f"Executed {executed_steps}/{total_steps} steps "
            f"({successful_steps} successful). "
            f"Agents: {', '.join(step.agent_name for step in plan.steps)}. "
            f"Plan: {plan.reasoning}"
        )
        if coverage_legs:
            entries = ", ".join(
                f"{leg['modality']} via {leg['agent']} ({leg['status']})"
                for leg in coverage_legs
            )
            summary += f"\nCoverage: {entries}."
        return summary

    def _dspy_to_a2a_output(self, result: OrchestrationResult) -> Dict[str, Any]:
        """Convert OrchestrationResult to A2A output format."""
        return {
            "status": orchestration_status(result.final_output),
            "agent": self.agent_name,
            "query": result.query,
            "plan": {
                "steps": [
                    {
                        "agent_name": step.agent_name,
                        "reasoning": step.reasoning,
                        "depends_on": step.depends_on,
                    }
                    for step in result.plan.steps
                ],
                "parallel_groups": result.plan.parallel_groups,
                "reasoning": result.plan.reasoning,
            },
            "agent_results": result.agent_results,
            "final_output": result.final_output,
            "execution_summary": result.execution_summary,
        }

    def _get_agent_skills(self) -> List[Dict[str, Any]]:
        """Return agent-specific skills for A2A protocol."""
        return [
            {
                "name": "orchestrate",
                "description": "Orchestrate multi-agent query processing with planning and execution",
                "input_schema": {"query": "string"},
                "output_schema": {
                    "plan": "object",
                    "agent_results": "object",
                    "final_output": "object",
                    "execution_summary": "string",
                },
                "examples": [
                    {
                        "input": {"query": "Show me machine learning videos"},
                        "output": {
                            "plan": {
                                "steps": [
                                    {"agent_type": "query_enhancement"},
                                    {"agent_type": "search"},
                                ]
                            },
                            "execution_summary": "Executed 2/2 steps (2 successful)",
                        },
                    }
                ],
            }
        ]
