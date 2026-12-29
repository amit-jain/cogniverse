"""
GatewayAgent - A2A entry point for query classification and routing.

Classifies queries as "simple" (direct to execution agent) or "complex"
(searched first and planned further from what that finds) using the router and
GLiNER entity classification.
No LLM call. Target latency: <100ms.

Extracted from ComprehensiveRouter's fast path in routing/router.py.
"""

import asyncio
import logging
import re
import time
from dataclasses import dataclass, field, replace
from typing import (
    Any,
    Awaitable,
    Callable,
    Dict,
    Iterable,
    List,
    Literal,
    Mapping,
    NamedTuple,
    Optional,
    Tuple,
)

from pydantic import Field

from cogniverse_core.agents.a2a_agent import A2AAgent, A2AAgentConfig
from cogniverse_core.agents.base import AgentDeps, AgentInput, AgentOutput
from cogniverse_core.common.models.model_loaders import (
    GliclassAdapterUnavailable,
    GliclassQuestion,
)
from cogniverse_core.common.router_vocabulary import (
    FIXED_DECISION,
    FORM_CRITERIA,
    FORM_INSTRUCTION,
    ROUTER_INSTRUCTION,
    ROUTER_QUERY_PREFIX,
    ROUTER_SOURCES,
    STEP_AGENT_FLOOR,
    STEP_AGENT_INSTRUCTION,
    STEP_AGENT_NONE,
    STEP_AGENT_NONE_CRITERION,
    STEPS_CRITERIA,
    STEPS_INSTRUCTION,
    WANTS_CRITERIA,
    WANTS_INSTRUCTION,
    ReplyForm,
    RouterSource,
)
from cogniverse_core.common.tenant_utils import require_tenant_id
from cogniverse_core.common.utils.async_bridge import run_coro_blocking
from cogniverse_foundation.telemetry.request_degradation import record_degradation
from cogniverse_foundation.telemetry.span_contract import (
    OP_GATEWAY,
    OP_ROUTING,
    record_span_io,
)

logger = logging.getLogger(__name__)

# The fallbacks a gateway decision records for its request
# (``request_degradation``): GLiNER could not predict, so the source was
# chosen by keyword; the router could not be asked, or its adapter could not
# be loaded, so GLiNER chose the source and the form of the reply and the
# query was taken as one search for items.
ENTITY_EXTRACTION_FAILED = "entity_extraction_failed"
ROUTER_UNAVAILABLE = "router_unavailable"
ROUTER_ADAPTER_UNAVAILABLE = "router_adapter_unavailable"
# The router could not be asked which agent takes a step; none takes one.
STEP_DECISION_UNAVAILABLE = "step_decision_unavailable"
# The router could not be asked where to search for what an answer is missing;
# only the sources already searched are searched for it.
MISSING_SOURCE_UNAVAILABLE = "missing_source_unavailable"
# How long a round of searches waits for that answer.
MISSING_SOURCE_BUDGET_S = 2.0

# ---------------------------------------------------------------------------
# GLiNER label mappings
# ---------------------------------------------------------------------------

# Experimentally tuned: 7 labels (5 content labels + 2 generation types) produce
# significantly higher GLiNER confidence scores than the original 21 labels.
# Average top score: 0.56 (vs 0.41 with 21 labels). Zero missed queries.
# See experiment in docs/superpowers/specs/2026-04-08-a2a-architecture-restructuring-design.md
# Each content label with the source it names, in the order GLiNER sees them.
_GLINER_SOURCE_LABELS: Tuple[Tuple[str, str], ...] = (
    ("video_content", "video"),
    ("text_information", "document"),
    ("audio_content", "audio"),
    ("image_content", "image"),
    ("document_content", "document"),
)

MODALITY_LABELS: Dict[str, List[str]] = {}
for _label, _source in _GLINER_SOURCE_LABELS:
    MODALITY_LABELS.setdefault(_source, []).append(_label)

GENERATION_LABELS: Dict[str, List[str]] = {
    "summary": ["summary_request"],
    "detailed_report": ["detailed_report_request"],
}

# Flat list of all labels for GLiNER predict_entities
ALL_LABELS: List[str] = [label for label, _ in _GLINER_SOURCE_LABELS] + [
    label for labels in GENERATION_LABELS.values() for label in labels
]

# Deterministic modality keywords. GLiNER (gliner_large-v2.1) is zero-shot and
# phrasing-sensitive against the synthetic *_content labels: it tags "video
# content about AI" but misses "cooking videos" and "listen to podcasts", and
# it can time out on the shared inference pod and return nothing. These literal
# keywords give the gateway a model-independent fallback so obvious single- and
# multi-modal queries route correctly even when GLiNER yields no entity.
MODALITY_KEYWORDS: Dict[str, frozenset] = {
    "video": frozenset(
        {"video", "videos", "footage", "clip", "clips", "movie", "movies"}
    ),
    "audio": frozenset(
        {
            "audio",
            "podcast",
            "podcasts",
            "song",
            "songs",
            "music",
            "sound",
            "listen",
            "recording",
            "recordings",
        }
    ),
    "image": frozenset({"image", "images", "photo", "photos", "picture", "pictures"}),
    "document": frozenset(
        {"document", "documents", "pdf", "pdfs", "doc", "docs"}
        | {"text", "article", "articles", "note", "notes"}
    ),
    "code": frozenset(
        {"code", "codebase", "function", "functions", "repository", "repo"}
    ),
    "wiki": frozenset({"wiki"}),
}

# Confidence assigned to a modality detected only by keyword (no GLiNER entity).
# Above fast_path_confidence_threshold (0.4): a named source is searched alone.
KEYWORD_MODALITY_CONFIDENCE = 0.5


def sources_of_profiles(profiles: Iterable[Tuple[str, Any]]) -> Tuple[str, ...]:
    """The sources ``(name, profile)`` pairs can be searched in, in
    ``ROUTER_SOURCES`` order: the profiles' types."""
    served_types = {(profile.type or "").lower() for _, profile in profiles}
    return tuple(source for source in ROUTER_SOURCES if source in served_types)


def served_sources(
    config_manager: Any,
    tenant_id: str,
    deployed_names: Optional[Callable[[str], frozenset]] = None,
) -> Tuple[str, ...]:
    """The sources ``tenant_id`` can be searched in, in ``ROUTER_SOURCES``
    order: the types of its servable profiles. Blocking: it reads the config
    store. ``deployed_names(tenant_id)``, when given, answers which schemas
    the tenant has deployed in place of a registry read."""
    from cogniverse_synthetic.utils.profile_servability import (
        servable_tenant_profiles,
    )

    return sources_of_profiles(
        servable_tenant_profiles(config_manager, tenant_id, deployed_names)
    )


# ``fixed``: the request named the source itself and the router was not
# asked for it.
RouterDecisionName = Literal[
    "bound",
    "top2",
    "unsure",
    "single_source",
    "fixed",
    "router_off",
    "router_unavailable",
    "adapter_unavailable",
]


@dataclass(frozen=True)
class RouterBinding:
    """What one tenant's queries are routed with: the router service client
    (None when the router is off for the tenant), the labels (the tenant's
    sources in router order, each with its criterion), the source adapter
    ``(id, uri)`` with the thresholds calibrated with it (None when the
    router does not choose the tenant's source), and the adapters ``(id,
    uri)`` for the one-search or several-steps question and for the
    answer-or-items question (None: the router's base model answers it).
    ``step_agents`` are the agents the router may name to take a step on the
    found items, each with what the tenant's configuration says it does, and
    ``step_adapter`` the adapter ``(id, uri)`` that names one (None: the
    router's base model does)."""

    client: Any
    labels: Mapping[str, str]
    adapter: Optional[Tuple[str, str]]
    bind: Optional[float]
    top2_floor: Optional[float]
    steps_adapter: Optional[Tuple[str, str]]
    wants_adapter: Optional[Tuple[str, str]]
    step_agents: Mapping[str, str] = field(default_factory=dict)
    step_adapter: Optional[Tuple[str, str]] = None


@dataclass(frozen=True)
class RouterDecision:
    """The router's answer for one query; ``modality`` is None when the router
    is off or could not answer and GLiNER decides among the tenant's sources."""

    decision: RouterDecisionName
    modality: Optional[str]
    detected: Tuple[str, ...]
    confidence: float
    probabilities: Mapping[str, float]
    adapter_id: Optional[str]


StepsDecisionName = Literal[
    "one", "several", "router_off", "router_unavailable", "adapter_unavailable"
]


@dataclass(frozen=True)
class StepsDecision:
    """Whether one search answers a query or it needs several steps;
    ``several`` is that label's probability, None when the router did not
    answer, and ``adapter_id`` the adapter asked (None: the base model)."""

    decision: StepsDecisionName
    several: Optional[float]
    adapter_id: Optional[str] = None


WantsDecisionName = Literal[
    "answer", "items", "router_off", "router_unavailable", "adapter_unavailable"
]


@dataclass(frozen=True)
class WantsDecision:
    """Whether a query asks a question to answer or describes items to find;
    ``answer`` is that label's probability, None when the router did not
    answer, and ``adapter_id`` the adapter asked (None: the base model)."""

    decision: WantsDecisionName
    answer: Optional[float]
    adapter_id: Optional[str] = None


# ``fixed``: the request named the form of its reply itself and the router
# was not asked for it.
FormDecisionName = Literal[
    "report",
    "summary",
    "neither",
    "fixed",
    "router_off",
    "router_unavailable",
    "adapter_unavailable",
]

# A form is taken only when more likely than not.
FORM_FLOOR = 0.5


@dataclass(frozen=True)
class FormDecision:
    """Whether a query asks for a written report, a summary or neither;
    ``report`` and ``summary`` are those labels' probabilities, None when the
    router did not answer."""

    decision: FormDecisionName
    report: Optional[float]
    summary: Optional[float]


def decide_form(probabilities: Mapping[str, float]) -> FormDecisionName:
    """``report`` when its probability reaches ``FORM_FLOOR``, else
    ``summary`` when its does, else ``neither``."""
    if probabilities["report"] >= FORM_FLOOR:
        return "report"
    if probabilities["summary"] >= FORM_FLOOR:
        return "summary"
    return "neither"


# The form decision of a request that fixed the form of its reply.
FIXED_FORM = FormDecision(FIXED_DECISION, None, None)


def fixed_source_decision(source: str) -> RouterDecision:
    """The source decision of a request that fixed ``source`` itself."""
    return RouterDecision(FIXED_DECISION, source, (source,), 1.0, {}, None)


StepAgentDecisionName = Literal["agent", "none", "router_off", "router_unavailable"]


@dataclass(frozen=True)
class StepAgentDecision:
    """Which agent, if any, takes a step on what a query's searches find;
    ``agent`` is named only by an ``agent`` decision, and ``probability`` is
    the likeliest agent's, None when the router was not asked or did not
    answer; ``adapter_id`` is the adapter that answered (None: the base
    model)."""

    decision: StepAgentDecisionName
    agent: Optional[str] = None
    probability: Optional[float] = None
    adapter_id: Optional[str] = None


def decide_step_agent(
    probabilities: Mapping[str, float], floor: float = STEP_AGENT_FLOOR
) -> StepAgentDecision:
    """The step decision for the router's ``probabilities`` over a tenant's
    step agents and ``STEP_AGENT_NONE``: the likeliest agent when its
    probability is at least ``floor`` and above none's, else none."""
    agent = max(
        (label for label in probabilities if label != STEP_AGENT_NONE),
        key=probabilities.__getitem__,
    )
    probability = probabilities[agent]
    if probability >= floor and probability > probabilities[STEP_AGENT_NONE]:
        return StepAgentDecision("agent", agent, probability)
    return StepAgentDecision("none", None, probability)


def decide_source(
    probabilities: Mapping[str, float],
    bind: Optional[float],
    top2_floor: Optional[float],
) -> Tuple[str, str, Tuple[str, ...], float]:
    """``(decision, source, detected, confidence)``. The source is the top
    one: ``bound`` when its probability reaches ``bind``; otherwise ``top2``
    when the second's reaches ``top2_floor``, else ``unsure``."""
    ranked = sorted(probabilities.items(), key=lambda item: -item[1])
    (top, top_p), (second, second_p) = ranked[0], ranked[1]
    if bind is not None and top_p >= bind:
        return "bound", top, (top,), top_p
    if top2_floor is not None and second_p >= top2_floor:
        return "top2", top, (top, second), top_p
    return "unsure", top, (top,), top_p


def sources_searched_beside(
    routed: str, decision: Optional[str], probabilities: Mapping[str, float]
) -> Tuple[str, ...]:
    """The sources searched beside ``routed``: the router's next-ranked source
    when it did not bind the top one, then the documents when ``routed`` is
    the code. The wiki is never one of them; it is searched beside every
    routed source on its own."""
    beside: List[str] = []
    if decision in ("top2", "unsure"):
        ranked = sorted(probabilities.items(), key=lambda item: -item[1])
        beside = [source for source, _ in ranked[1:] if source != "wiki"][:1]
    if routed == "code" and "document" not in beside:
        beside.append("document")
    return tuple(beside)


def next_ranked_source(
    routed: str, probabilities: Mapping[str, float], sources: Iterable[str]
) -> Optional[str]:
    """The source to search beside ``routed`` when too little in a query tells
    which source it is about: the router's next-ranked one, else the next of
    ``sources`` (the tenant's, in router order). Never the wiki, which is
    searched beside every routed source on its own."""
    ranked = sorted(probabilities, key=lambda source: -probabilities[source])
    return next(
        (source for source in ranked or sources if source not in (routed, "wiki")),
        None,
    )


# ---------------------------------------------------------------------------
# Simple routes: (source, form of reply) -> the registered agent serving it
# ---------------------------------------------------------------------------

# Names the registered agent a form of reply for a source is routed to, for
# one tenant (``AgentRegistry.agent_serving``). Raises when none serves it.
RouteAgent = Callable[[str, str], Awaitable[str]]
# Names the registered agent that plans a tenant's searches, None when the
# tenant has none.
Planner = Callable[[], Awaitable[Optional[str]]]


def sources_asked_about(modality: str, detected: Iterable[str]) -> Tuple[str, ...]:
    """The sources read in a query: its one ``modality``, or each ``detected``
    one when they are several (``both``), the wiki last, since it is searched
    beside every other source and never the other way round."""
    named = detected if modality == "both" else [modality]
    searchable = [source for source in named if source in ROUTER_SOURCES]
    return tuple(sorted(searchable, key=lambda source: source == "wiki"))


def first_searched_source(modality: str, detected: Iterable[str]) -> str:
    """The source a query is searched in first: the first it is about
    (``sources_asked_about``), the wiki when it is about none."""
    return next(iter(sources_asked_about(modality, detected)), "wiki")


# ---------------------------------------------------------------------------
# Modality classification (pure: no model, no I/O)
# ---------------------------------------------------------------------------


def keyword_modalities(query: str) -> Tuple[str, ...]:
    """Sources named by literal keyword in the query (model-independent), in
    ``ROUTER_SOURCES`` order."""
    words = set(re.findall(r"[a-z]+", query.lower()))
    return tuple(
        source for source in ROUTER_SOURCES if words & MODALITY_KEYWORDS[source]
    )


def modality_scores(
    entities: List[Dict[str, Any]],
    query: str = "",
    sources: Optional[Tuple[str, ...]] = None,
) -> Dict[str, float]:
    """Score every source the entities or the query's keywords name, kept to
    ``sources`` when given (the tenant's)."""
    scores: Dict[str, float] = {}
    for entity in entities:
        for source, labels in MODALITY_LABELS.items():
            if entity["label"] in labels:
                scores[source] = max(scores.get(source, 0.0), entity["score"])

    for source in keyword_modalities(query):
        scores.setdefault(source, KEYWORD_MODALITY_CONFIDENCE)
    if sources is not None:
        scores = {
            source: score for source, score in scores.items() if source in sources
        }
    return scores


def detected_modalities(
    entities: List[Dict[str, Any]],
    query: str = "",
    sources: Optional[Tuple[str, ...]] = None,
) -> List[str]:
    """The full detected source set, in ``ROUTER_SOURCES`` order, kept to
    ``sources`` when given.

    Empty means the query names no source. Passing ``entities=[]`` runs the
    keyword branch alone — the classification a caller without GLiNER output
    (answer-agent grounding on a direct dispatch) gets from this same function.
    """
    scores = modality_scores(entities, query, sources)
    return [source for source in ROUTER_SOURCES if source in scores]


# ---------------------------------------------------------------------------
# Type definitions
# ---------------------------------------------------------------------------


class GatewayInput(AgentInput):
    """Input for the gateway classifier."""

    query: str = Field(..., description="User query to classify and route")
    tenant_id: Optional[str] = Field(
        default=None, description="Tenant identifier (per-request)"
    )
    source: Optional[RouterSource] = Field(
        default=None,
        description=(
            "The source the request fixes; None: the gateway decides the source"
        ),
    )
    form: Optional[ReplyForm] = Field(
        default=None,
        description=(
            "The form of reply the request fixes; None: the gateway decides it"
        ),
    )


class GatewayOutput(AgentOutput):
    """Output from the gateway classifier."""

    query: str = Field(..., description="Original query")
    complexity: Literal["simple", "complex"] = Field(
        ..., description="Query complexity classification"
    )
    modality: Literal["video", "image", "audio", "document", "code", "wiki", "both"] = (
        Field(..., description="The source the query is routed to")
    )
    detected_modalities: List[str] = Field(
        default_factory=list,
        description=(
            "Full ordered set of detected content modalities. 'both' remains "
            "a derived compatibility view for existing consumers."
        ),
    )
    generation_type: Literal["raw_results", "summary", "detailed_report"] = Field(
        ..., description="Requested generation type"
    )
    routed_to: str = Field(
        ...,
        description=(
            "The agent a simple query runs on; for a complex one, searched "
            "first and planned from its results, the registered agent that "
            "plans the tenant's searches, or the agent of its first search "
            "when none does"
        ),
    )
    confidence: float = Field(
        ..., ge=0.0, le=1.0, description="Classification confidence"
    )
    fast_path_confidence_threshold: float = Field(
        ...,
        description="Fast-path confidence threshold snapshot applied to the decision",
    )
    gliner_threshold: float = Field(
        ...,
        description="GLiNER entity threshold snapshot applied to the decision",
    )
    reasoning: str = Field(..., description="Brief explanation of routing decision")
    entity_extraction_failed: bool = Field(
        False,
        description=(
            "True when GLiNER entity extraction hit an outage; the query was "
            "still routed, but the "
            "modality classification was keyword-only. Distinguishes an "
            "inference service outage from a genuinely low-confidence "
            "classification."
        ),
    )
    next_source: Optional[str] = Field(
        None,
        description=(
            "The source searched beside the routed one because too little in "
            "the query told which source it is about; None when enough did or "
            "the tenant serves no other"
        ),
    )
    router_decision: Optional[RouterDecisionName] = Field(
        None,
        description=(
            "How the router decided the source; None when the tenant serves no source"
        ),
    )
    router_probabilities: Dict[str, float] = Field(
        default_factory=dict,
        description="The router's probability per index it scored",
    )
    steps_decision: Optional[StepsDecisionName] = Field(
        None,
        description=(
            "Whether the router judged one search or several steps; None when "
            "the tenant serves no source"
        ),
    )
    steps_several_probability: Optional[float] = Field(
        None,
        description="The router's probability that the query needs several steps",
    )
    wants_decision: Optional[WantsDecisionName] = Field(
        None,
        description=(
            "Whether the router judged the query a question to answer or a "
            "description of items to find; None when the tenant serves no source"
        ),
    )
    wants_answer_probability: Optional[float] = Field(
        None,
        description="The router's probability that the query asks a question",
    )
    form_decision: Optional[FormDecisionName] = Field(
        None,
        description=(
            "Whether the router judged the query to ask for a written report, "
            "a summary or neither; None when the tenant serves no source"
        ),
    )
    form_report_probability: Optional[float] = Field(
        None,
        description="The router's probability that the query asks for a report",
    )
    form_summary_probability: Optional[float] = Field(
        None,
        description="The router's probability that the query asks for a summary",
    )
    step_decision: Optional[StepAgentDecisionName] = Field(
        None,
        description=(
            "Whether the router named an agent to take a step on the found "
            "items; None when the tenant serves no source"
        ),
    )
    step_agent: Optional[str] = Field(
        None, description="The agent the router named to take a step"
    )
    step_agent_probability: Optional[float] = Field(
        None,
        description="The router's probability for the likeliest step agent",
    )


class GatewayDeps(AgentDeps):
    """Dependencies for GatewayAgent."""

    gliner_model_name: str = Field(
        "urchade/gliner_large-v2.1", description="GLiNER model identifier"
    )
    gliner_threshold: float = Field(
        0.3, description="Entity detection confidence threshold"
    )
    gliner_device: str = Field(
        "cpu", description="Torch device for a locally-loaded GLiNER model"
    )
    gliner_inference_url: Optional[str] = Field(
        None,
        description=(
            "Optional remote GLiNER inference service URL. When set, "
            "classification posts to this endpoint "
            "instead of importing gliner in-process."
        ),
    )
    fast_path_confidence_threshold: float = Field(
        0.4,
        description=(
            "Confidence below which a query is also searched in the next-ranked "
            "source, and a summary is written from a planned search"
        ),
    )


# ---------------------------------------------------------------------------
# Routing threshold snapshot
# ---------------------------------------------------------------------------


class _RoutingThresholds(NamedTuple):
    """The two routing thresholds published together as one immutable value.

    The TTL reload thread republishes this snapshot in a single attribute
    assignment; a request captures it once so its decision never sees a
    ``(new, old)`` pair torn between the two writes.
    """

    fast_path_confidence: float
    gliner: float


def _validate_threshold(value: Any) -> Optional[float]:
    """Return ``value`` as a float in [0, 1], or None if it is not a usable
    threshold (non-numeric, bool, NaN, or out of range)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    v = float(value)
    if not (0.0 <= v <= 1.0):
        return None
    return v


# ---------------------------------------------------------------------------
# Agent implementation
# ---------------------------------------------------------------------------


async def _no_router_decisions(
    fixed_source: Optional[str] = None, fixed_form: Optional[str] = None
) -> Tuple[Optional[RouterDecision], None, None, Optional[FormDecision], None]:
    """The decisions for a gateway built without a router: none, but the
    source and the form of a request that fixed them."""
    return (
        fixed_source_decision(fixed_source) if fixed_source is not None else None,
        None,
        None,
        FIXED_FORM if fixed_form is not None else None,
        None,
    )


class GatewayAgent(A2AAgent[GatewayInput, GatewayOutput, GatewayDeps]):
    """Classify and route queries without an LLM call.

    Detects modality and generation type with the router, or with GLiNER
    zero-shot NER when the router does not decide them, then routes simple
    queries directly to the appropriate execution agent
    and complex ones to a search planned further from what it finds.
    """

    def __init__(
        self,
        deps: GatewayDeps,
        *,
        port: int = 8014,
    ) -> None:
        config = A2AAgentConfig(
            agent_name="gateway_agent",
            agent_description="Query classifier and router using GLiNER entity detection",
            capabilities=["gateway", "classification"],
            port=port,
        )
        super().__init__(deps=deps, config=config)
        self._gliner_model = None
        self._thresholds = _RoutingThresholds(
            deps.fast_path_confidence_threshold, deps.gliner_threshold
        )
        self._router: Optional[RouterBinding] = None
        self._route_agent: Optional[RouteAgent] = None
        self._planner: Optional[Planner] = None

    def set_routes(self, route_agent: RouteAgent, planner: Planner) -> None:
        """Name the agent of every simple route with ``route_agent`` and the
        agent that plans a complex query's searches with ``planner``."""
        self._route_agent = route_agent
        self._planner = planner

    async def _planned_by(self, source: str) -> str:
        """The agent a complex query first searched in ``source`` is routed
        to: the registered planner, or the agent that searches ``source``
        when the tenant has none.

        Raises:
            RuntimeError: the gateway was given no routes (``set_routes``).
        """
        if self._planner is None:
            raise RuntimeError(
                "GatewayAgent cannot name the planner of a complex query: it "
                "was given no agent registry to route through (set_routes)"
            )
        return await self._planner() or await self._routed_agent(source, "raw_results")

    async def _routed_agent(self, source: str, form: str) -> str:
        """The registered agent ``form`` for ``source`` is routed to.

        Raises:
            RuntimeError: the gateway was given no routes (``set_routes``).
        """
        if self._route_agent is None:
            raise RuntimeError(
                f"GatewayAgent cannot route {form} for {source}: it was given "
                "no agent registry to route through (set_routes)"
            )
        return await self._route_agent(source, form)

    def set_router(self, binding: Optional[RouterBinding]) -> None:
        """Serve this tenant's source decisions from ``binding`` (None: GLiNER
        decides). Published in one assignment; a request reads it once."""
        self._router = binding

    def _ask_router(
        self,
        binding: RouterBinding,
        query: str,
        fixed_source: Optional[str] = None,
        fixed_form: Optional[str] = None,
    ) -> Tuple[
        RouterDecision, StepsDecision, WantsDecision, FormDecision, StepAgentDecision
    ]:
        """The router's source, steps, wants, form and step-agent decisions
        for ``query``. Blocking: one HTTP call carrying every question the
        router is asked (the source question when it chooses the tenant's
        source, the steps and wants questions whenever it is on, the form
        question unless the request fixed the form, and which of the tenant's
        step agents the query as typed asks for when the tenant has one). A
        request that fixed its source (``fixed_source``) or its form
        (``fixed_form``) has that decision ``fixed`` and the router is not
        asked for it. A call that fails leaves the rest undecided: GLiNER
        chooses the source and the form of the reply, the query is taken as
        one search for items, and no agent takes a step
        (``STEP_DECISION_UNAVAILABLE``) unless only an adapter was missing:
        the step question needs none and is then asked alone."""
        source_adapter = binding.adapter[0] if binding.adapter else None
        steps_adapter = binding.steps_adapter[0] if binding.steps_adapter else None
        wants_adapter = binding.wants_adapter[0] if binding.wants_adapter else None
        single = len(binding.labels) == 1
        fixed = FIXED_FORM if fixed_form is not None else None
        if fixed_source is not None:
            routed = fixed_source_decision(fixed_source)
        elif single:
            (only,) = binding.labels
            routed = RouterDecision(
                "single_source", only, (only,), 1.0, {only: 1.0}, source_adapter
            )
        else:
            routed = RouterDecision("router_off", None, (), 0.0, {}, None)
        if binding.client is None:
            return (
                routed,
                StepsDecision("router_off", None),
                WantsDecision("router_off", None),
                fixed or FormDecision("router_off", None, None),
                StepAgentDecision("router_off"),
            )
        ask_source = fixed_source is None and not single and binding.adapter is not None
        questions = [
            GliclassQuestion(STEPS_INSTRUCTION, STEPS_CRITERIA, binding.steps_adapter),
            GliclassQuestion(WANTS_INSTRUCTION, WANTS_CRITERIA, binding.wants_adapter),
        ]
        if fixed is None:
            questions.append(GliclassQuestion(FORM_INSTRUCTION, FORM_CRITERIA))
        if ask_source:
            questions.insert(
                0, GliclassQuestion(ROUTER_INSTRUCTION, binding.labels, binding.adapter)
            )
        if binding.step_agents:
            questions.append(self._step_agent_question(binding, query))
        try:
            answers = binding.client.classify_questions(
                [f"{ROUTER_QUERY_PREFIX}{query}"], questions
            )
        except GliclassAdapterUnavailable as exc:
            logger.error(
                "Router adapter unavailable; GLiNER decides the source and "
                "the form, query taken as one search for items: %s",
                exc,
            )
            record_degradation(
                ROUTER_ADAPTER_UNAVAILABLE, f"{type(exc).__name__}: {exc}"
            )
            failed = "adapter_unavailable"
            step = self._ask_step_agent(replace(binding, step_adapter=None), query)
        except Exception as exc:
            logger.error(
                "Router unavailable; GLiNER decides the source and the form, "
                "query taken as one search for items: %s",
                exc,
            )
            record_degradation(ROUTER_UNAVAILABLE, f"{type(exc).__name__}: {exc}")
            failed = "router_unavailable"
            if binding.step_agents:
                logger.error("Router unavailable; no agent takes a step: %s", exc)
                record_degradation(
                    STEP_DECISION_UNAVAILABLE, f"{type(exc).__name__}: {exc}"
                )
                step = StepAgentDecision("router_unavailable")
            else:
                step = StepAgentDecision("none")
        else:
            failed = None
        if failed is not None:
            if ask_source:
                routed = RouterDecision(failed, None, (), 0.0, {}, source_adapter)
            return (
                routed,
                StepsDecision(failed, None, steps_adapter),
                WantsDecision(failed, None, wants_adapter),
                fixed or FormDecision(failed, None, None),
                step,
            )
        if binding.step_agents:
            (asked_for,) = answers[-1]
            step = replace(
                decide_step_agent(asked_for),
                adapter_id=binding.step_adapter[0] if binding.step_adapter else None,
            )
            answers = answers[:-1]
        else:
            step = StepAgentDecision("none")
        if ask_source:
            (probabilities,) = answers[0]
            decision, modality, detected, confidence = decide_source(
                probabilities, binding.bind, binding.top2_floor
            )
            routed = RouterDecision(
                decision, modality, detected, confidence, probabilities, source_adapter
            )
            answers = answers[1:]
        (steps,), (wants,) = answers[:2]
        if fixed is None:
            ((form,),) = answers[2:]
            fixed = FormDecision(decide_form(form), form["report"], form["summary"])
        return (
            routed,
            StepsDecision(
                "several" if steps["several"] > steps["one"] else "one",
                steps["several"],
                steps_adapter,
            ),
            WantsDecision(
                "answer" if wants["answer"] > wants["items"] else "items",
                wants["answer"],
                wants_adapter,
            ),
            fixed,
            step,
        )

    async def sources_of(self, text: str) -> Optional[Dict[str, float]]:
        """The router's probability of each of the tenant's sources for
        ``text``, best first: asked that question alone of the router's base
        model, since the adapter that chooses a request's source is trained
        on requests. None, with no call, when the router is off or the tenant
        has one source. A call that fails, or gives no answer within
        ``MISSING_SOURCE_BUDGET_S``, gives no source and is recorded as
        degraded (``MISSING_SOURCE_UNAVAILABLE``)."""
        binding = self._router
        if binding is None or binding.client is None or len(binding.labels) == 1:
            return None
        try:
            ((probabilities,),) = await asyncio.wait_for(
                asyncio.to_thread(
                    binding.client.classify_questions,
                    [f"{ROUTER_QUERY_PREFIX}{text}"],
                    [GliclassQuestion(ROUTER_INSTRUCTION, binding.labels)],
                ),
                MISSING_SOURCE_BUDGET_S,
            )
        except Exception as exc:
            reason = (
                f"no answer within {MISSING_SOURCE_BUDGET_S:g} s"
                if isinstance(exc, asyncio.TimeoutError)
                else f"{type(exc).__name__}: {exc}"
            )
            logger.error("Router unavailable; it names no source: %s", reason)
            record_degradation(MISSING_SOURCE_UNAVAILABLE, reason)
            return {}
        return dict(sorted(probabilities.items(), key=lambda item: -item[1]))

    @staticmethod
    def _step_agent_question(binding: RouterBinding, query: str) -> GliclassQuestion:
        """Which of the tenant's step agents, if any, ``query`` asks for:
        asked of the step adapter about the text it was trained on, the
        prefixed query, or without one of the router's base model about the
        query as typed."""
        return GliclassQuestion(
            STEP_AGENT_INSTRUCTION,
            {**binding.step_agents, STEP_AGENT_NONE: STEP_AGENT_NONE_CRITERION},
            binding.step_adapter,
            [f"{ROUTER_QUERY_PREFIX}{query}" if binding.step_adapter else query],
        )

    def _ask_step_agent(self, binding: RouterBinding, query: str) -> StepAgentDecision:
        """Which of the tenant's step agents, if any, ``query`` asks for.
        Blocking: one HTTP call carrying that question alone. No call when
        the router is off or the tenant has no step agent. A call that fails
        names no agent and is recorded as degraded
        (``STEP_DECISION_UNAVAILABLE``)."""
        if binding.client is None:
            return StepAgentDecision("router_off")
        if not binding.step_agents:
            return StepAgentDecision("none")
        question = self._step_agent_question(binding, query)
        try:
            ((probabilities,),) = binding.client.classify_questions(
                question.texts, [question._replace(texts=None)]
            )
        except Exception as exc:
            logger.error("Router unavailable; no agent takes a step: %s", exc)
            record_degradation(
                STEP_DECISION_UNAVAILABLE, f"{type(exc).__name__}: {exc}"
            )
            return StepAgentDecision("router_unavailable")
        return replace(
            decide_step_agent(probabilities),
            adapter_id=binding.step_adapter[0] if binding.step_adapter else None,
        )

    def _load_artifact(self) -> None:
        """Load optimized thresholds from artifact store (if available).

        Called by the dispatcher after telemetry_manager and _artifact_tenant_id
        are injected — not from __init__ (telemetry_manager is not yet available).
        Records ``self.artifact_load_status`` ∈ {``no_telemetry``, ``no_artifact``,
        ``loaded``, ``error``} so operators can distinguish "tenant has never
        optimized" from "telemetry/load failed and we silently reverted to
        defaults". On error, surfaces a WARNING log; the prior implementation
        hid the failure at DEBUG level alongside the legitimate empty case.

        Threshold values from the artifact are validated before they reach
        ``deps`` (which has ``extra="allow"`` and no ``validate_assignment``):
        a non-numeric or out-of-[0,1] value keeps the current thresholds and
        records ``error`` instead of storing a value that would blow up at
        request time. The two thresholds are published together via one
        ``self._thresholds`` assignment so concurrent dispatches never read a
        pair torn between the reload thread's two writes.
        """
        self.artifact_load_message = ""
        try:
            self.artifact_load_status = "no_telemetry"
            if not (hasattr(self, "telemetry_manager") and self.telemetry_manager):
                return
            import json

            from cogniverse_agents.optimizer.artifact_manager import ArtifactManager

            tenant_id = getattr(self, "_artifact_tenant_id", None)
            if not tenant_id:
                raise RuntimeError(
                    f"{type(self).__name__}._load_artifact called before the "
                    f"dispatcher injected _artifact_tenant_id"
                )
            provider = self.telemetry_manager.get_provider(tenant_id=tenant_id)
            am = ArtifactManager(provider, tenant_id)

            async def _load() -> Optional[str]:
                return await am.load_blob("config", "gateway_thresholds")

            blob = run_coro_blocking(_load())

            if not blob:
                self.artifact_load_status = "no_artifact"
                logger.info(
                    "GatewayAgent: no persisted artifact for tenant %s; using defaults",
                    tenant_id,
                )
                return

            config = json.loads(blob)
            new_fast = self.deps.fast_path_confidence_threshold
            new_gliner = self.deps.gliner_threshold
            invalid: List[str] = []
            if "fast_path_confidence_threshold" in config:
                v = _validate_threshold(config["fast_path_confidence_threshold"])
                if v is None:
                    invalid.append(
                        f"fast_path_confidence_threshold="
                        f"{config['fast_path_confidence_threshold']!r}"
                    )
                else:
                    new_fast = v
            if "gliner_threshold" in config:
                v = _validate_threshold(config["gliner_threshold"])
                if v is None:
                    invalid.append(f"gliner_threshold={config['gliner_threshold']!r}")
                else:
                    new_gliner = v

            if invalid:
                # Keep the current thresholds — never store a bad value that
                # would raise mid-request.
                self.artifact_load_status = "error"
                self.artifact_load_message = (
                    "invalid threshold value(s) in artifact: " + ", ".join(invalid)
                )
                logger.warning(
                    "GatewayAgent artifact has %s; keeping current thresholds",
                    self.artifact_load_message,
                )
                return

            self.deps.fast_path_confidence_threshold = new_fast
            self.deps.gliner_threshold = new_gliner
            self.artifact_load_status = "loaded"
            logger.info(
                "GatewayAgent loaded optimized thresholds: "
                f"fast_path={new_fast}, gliner={new_gliner}"
            )
        except Exception as e:
            self.artifact_load_status = "error"
            self.artifact_load_message = str(e)
            # WARNING (not DEBUG) so a real telemetry outage isn't filed under
            # "no artifact persisted yet" in the operator's mental model.
            logger.warning("GatewayAgent artifact load failed; using defaults: %s", e)
        finally:
            # Single-assignment publish: readers capture this reference once and
            # see a consistent (fast_path, gliner) pair. _load_artifact runs
            # serialized per instance, so the two reads below never interleave
            # with another writer.
            deps = getattr(self, "deps", None)
            if deps is not None:
                self._thresholds = _RoutingThresholds(
                    deps.fast_path_confidence_threshold,
                    deps.gliner_threshold,
                )

    # ------------------------------------------------------------------
    # Model loading
    # ------------------------------------------------------------------

    def _ensure_model_loaded(self) -> None:
        """Resolve GLiNER from the module-level cache (loads once per name).

        The dispatcher creates fresh agent instances per request; without
        caching, every request reloaded the 1.4GB GLiNER weights and PyTorch
        retained them in heap, leaking through the suite.

        When ``gliner_inference_url`` is set, build a remote-HTTP client
        that exposes the same ``predict_entities`` interface — runtime
        image stays slim (no torch / gliner in-process).
        """
        if self._gliner_model is not None:
            return

        from cogniverse_core.common.models import get_or_load_gliner

        self._gliner_model = get_or_load_gliner(
            self.deps.gliner_model_name,
            logger=logger,
            inference_url=self.deps.gliner_inference_url,
            device=self.deps.gliner_device,
        )

    # ------------------------------------------------------------------
    # Entity extraction and classification
    # ------------------------------------------------------------------

    def _extract_entities(
        self, query: str, gliner_threshold: Optional[float] = None
    ) -> Tuple[List[Dict[str, Any]], bool]:
        """Run GLiNER entity prediction on the query.

        Returns ``(entities, extraction_failed)``; ``extraction_failed`` is True
        only on a prediction outage, so an inference service failure is
        distinguishable from a genuine no-entities result.

        ``gliner_threshold`` lets a request pass the value from its captured
        threshold snapshot; when omitted it falls back to the live deps value.
        """
        self._ensure_model_loaded()
        # (entities, extraction_failed). A None model is a deliberate no-GLiNER
        # config (keyword classification still applies), NOT an outage.
        if self._gliner_model is None:
            return [], False
        threshold = (
            gliner_threshold
            if gliner_threshold is not None
            else self.deps.gliner_threshold
        )
        try:
            entities = self._gliner_model.predict_entities(
                query, ALL_LABELS, threshold=threshold
            )
        except Exception as e:
            # A prediction outage: surface it so the caller can flag the routing
            # decision as service-degraded rather than genuinely low-confidence.
            logger.error("GLiNER prediction failed: %s", e)
            record_degradation(ENTITY_EXTRACTION_FAILED, f"{type(e).__name__}: {e}")
            return [], True
        return [
            {"text": e["text"], "label": e["label"], "score": e["score"]}
            for e in entities
        ], False

    def _keyword_modalities(self, query: str) -> Tuple[str, ...]:
        """Sources named by literal keyword in the query (model-independent)."""
        return keyword_modalities(query)

    def _modality_scores(
        self,
        entities: List[Dict[str, Any]],
        query: str = "",
        sources: Optional[Tuple[str, ...]] = None,
    ) -> Dict[str, float]:
        """Return source scores across every detected source."""
        return modality_scores(entities, query, sources)

    def _detected_modalities(
        self,
        entities: List[Dict[str, Any]],
        query: str = "",
        sources: Optional[Tuple[str, ...]] = None,
    ) -> List[str]:
        """Return the full ordered detected source set."""
        return detected_modalities(entities, query, sources)

    def _classify_modality(
        self,
        entities: List[Dict[str, Any]],
        query: str = "",
        sources: Optional[Tuple[str, ...]] = None,
    ) -> Tuple[str, float]:
        """Determine the dominant source from extracted entities, among
        ``sources`` (the tenant's) when given.

        Returns (source, confidence). GLiNER entity scores take precedence;
        sources named only by keyword are folded in at
        KEYWORD_MODALITY_CONFIDENCE so the gateway stays robust to GLiNER
        misses and partial multi-modal tagging. If the combined set spans
        multiple sources, returns ("both", max_score). With no signal it is
        the tenant's first source (video when unknown) at zero confidence.
        """
        modality_scores = self._modality_scores(entities, query, sources)

        if not modality_scores:
            return (sources[0] if sources else "video"), 0.0

        if len(modality_scores) > 1:
            return "both", max(modality_scores.values())

        best_modality = max(modality_scores, key=modality_scores.get)  # type: ignore[arg-type]
        return best_modality, modality_scores[best_modality]

    def _classify_generation_type(
        self, entities: List[Dict[str, Any]]
    ) -> Tuple[str, float]:
        """Determine the generation type from extracted entities.

        Returns (generation_type, confidence). Defaults to "raw_results"
        when no generation-type labels are detected.
        """
        gen_scores: Dict[str, float] = {}
        for entity in entities:
            for gen_type, labels in GENERATION_LABELS.items():
                if entity["label"] in labels:
                    gen_scores[gen_type] = max(
                        gen_scores.get(gen_type, 0.0), entity["score"]
                    )

        if not gen_scores:
            return "raw_results", 1.0  # default: raw search results

        best_type = max(gen_scores, key=gen_scores.get)  # type: ignore[arg-type]
        return best_type, gen_scores[best_type]

    def _generation_type(
        self,
        form: Optional[FormDecision],
        entities: List[Dict[str, Any]],
        fixed: Optional[str] = None,
    ) -> Tuple[str, float]:
        """``(generation_type, confidence)``: the form the request ``fixed``,
        at 1.0; else the form the router decided, a report or a summary at
        its probability and neither as raw results at 1.0; GLiNER's
        generation labels when the router did not decide."""
        if fixed is not None:
            return fixed, 1.0
        if form is not None and form.decision == "report":
            return "detailed_report", form.report
        if form is not None and form.decision == "summary":
            return "summary", form.summary
        if form is not None and form.decision == "neither":
            return "raw_results", 1.0
        return self._classify_generation_type(entities)

    def _is_planned_search(
        self,
        modality: str,
        generation_type: str,
        confidence: float,
        several_steps: bool,
        fast_path_threshold: Optional[float] = None,
        step_agent: Optional[str] = None,
    ) -> bool:
        """Whether a query is searched as typed first and its further searches
        planned from what that finds: it gives a reason to
        (``_plan_reasons``)."""
        return bool(
            self._plan_reasons(
                modality,
                generation_type,
                confidence,
                several_steps,
                fast_path_threshold,
                step_agent,
            )
        )

    def _plan_reasons(
        self,
        modality: str,
        generation_type: str,
        confidence: float,
        several_steps: bool,
        fast_path_threshold: Optional[float] = None,
        step_agent: Optional[str] = None,
    ) -> List[str]:
        """Why one search does not serve a query: several media named
        (``modality == "both"``), a detailed report asked for, a summary asked
        for with ``confidence`` below the fast-path threshold, several steps
        judged by the router, ``step_agent`` named by the router to take a
        step. A low confidence alone is no reason: the hits
        are then searched for in the next-ranked source too.

        ``fast_path_threshold`` is the value from the request's threshold
        snapshot; when omitted the live deps value applies.
        """
        threshold = (
            fast_path_threshold
            if fast_path_threshold is not None
            else self.deps.fast_path_confidence_threshold
        )
        reasons = []
        if modality == "both":
            reasons.append("several media named")
        if generation_type == "detailed_report":
            reasons.append("a detailed report was asked for")
        if generation_type == "summary" and confidence < threshold:
            reasons.append(
                "a summary was asked for with low confidence "
                f"({confidence:.2f} < {threshold})"
            )
        if several_steps:
            reasons.append("the router judged it to need several steps")
        if step_agent is not None:
            reasons.append(f"the router judged it to ask for {step_agent}'s work")
        return reasons

    # ------------------------------------------------------------------
    # Telemetry
    # ------------------------------------------------------------------

    async def _emit_gateway_span(
        self,
        *,
        tenant_id: str,
        query: str,
        complexity: str,
        modality: str,
        generation_type: str,
        routed_to: str,
        confidence: float,
        started_ns: int,
    ) -> None:
        """Emit a cogniverse.gateway telemetry span covering the decision
        from ``started_ns`` (``time.time_ns()`` when it began) to now."""
        if not self.telemetry_manager:
            logger.warning(
                "%s has no telemetry_manager; gateway span not emitted (tenant=%s)",
                type(self).__name__,
                tenant_id,
            )
            return

        try:
            with self.telemetry_manager.span(
                name="cogniverse.gateway",
                tenant_id=tenant_id,
                start_time=started_ns,
            ) as span:
                record_span_io(
                    span,
                    input_value=query,
                    output={
                        "complexity": complexity,
                        "modality": modality,
                        "generation_type": generation_type,
                        "routed_to": routed_to,
                        "confidence": confidence,
                    },
                    operation=OP_GATEWAY,
                )
        except Exception as exc:
            logger.warning(
                "Failed to emit gateway telemetry: tenant=%s error=%s",
                tenant_id,
                exc,
            )

    def _emit_routing_span(
        self,
        *,
        tenant_id: str,
        query: str,
        complexity: str,
        modality: str,
        generation_type: str,
        routed_to: str,
        confidence: float,
        reasoning: str,
        started_ns: int,
        thresholds: Optional["_RoutingThresholds"] = None,
        entity_extraction_failed: bool = False,
        routed: Optional[RouterDecision] = None,
        steps: Optional[StepsDecision] = None,
        wants: Optional[WantsDecision] = None,
        form: Optional[FormDecision] = None,
        step: Optional[StepAgentDecision] = None,
    ) -> None:
        """Emit a cogniverse.routing span with the gateway's decision.

        The span runs from ``started_ns`` (``time.time_ns()`` when the
        decision began) to now, so its duration is the decision's latency.

        Downstream telemetry consumers (RoutingEvaluator, AnnotationAgent)
        filter on the `cogniverse.routing` span name and read
        `routing.*` attributes.

        ``thresholds`` records the exact snapshot the decision ran under; when
        omitted it falls back to the live deps values.
        """
        if not (hasattr(self, "telemetry_manager") and self.telemetry_manager):
            return

        snap = thresholds or _RoutingThresholds(
            self.deps.fast_path_confidence_threshold, self.deps.gliner_threshold
        )
        try:
            with self.telemetry_manager.span(
                "cogniverse.routing",
                tenant_id=tenant_id,
                start_time=started_ns,
            ) as span:
                record_span_io(
                    span,
                    input_value=query,
                    output={
                        "chosen_agent": routed_to,
                        "recommended_agent": routed_to,
                        "confidence": confidence,
                        "reasoning": reasoning,
                        "complexity": complexity,
                        "modality": modality,
                        "generation_type": generation_type,
                        # The calibration this decision ran under, so
                        # telemetry consumers can verify which thresholds
                        # production actually served.
                        "fast_path_confidence_threshold": snap.fast_path_confidence,
                        "gliner_threshold": snap.gliner,
                        # A GLiNER outage routes with a low confidence that is
                        # otherwise indistinguishable from a genuine
                        # low-confidence classification. Record it so
                        # RoutingEvaluator / QualityMonitor don't recalibrate
                        # thresholds off entity-extraction failures.
                        "entity_extraction_failed": entity_extraction_failed,
                        "router_decision": routed.decision if routed else None,
                        "router_adapter_id": routed.adapter_id if routed else None,
                        "router_probabilities": (
                            dict(routed.probabilities) if routed else {}
                        ),
                        "steps_decision": steps.decision if steps else None,
                        "steps_adapter_id": steps.adapter_id if steps else None,
                        "steps_several_probability": (steps.several if steps else None),
                        "wants_decision": wants.decision if wants else None,
                        "wants_adapter_id": wants.adapter_id if wants else None,
                        "wants_answer_probability": (wants.answer if wants else None),
                        "form_decision": form.decision if form else None,
                        "form_report_probability": form.report if form else None,
                        "form_summary_probability": form.summary if form else None,
                        "step_decision": step.decision if step else None,
                        "step_adapter_id": step.adapter_id if step else None,
                        "step_agent": step.agent if step else None,
                        "step_agent_probability": (step.probability if step else None),
                    },
                    operation=OP_ROUTING,
                )
        except Exception as e:
            logger.debug("Failed to emit routing span: %s", e)

    # ------------------------------------------------------------------
    # Core processing
    # ------------------------------------------------------------------

    async def _process_impl(self, input: GatewayInput) -> GatewayOutput:
        """Classify and route a query."""

        started_ns = time.time_ns()
        self.emit_progress("classify", "Classifying query")

        # Capture the threshold pair once so a mid-request TTL reload can't tear
        # this decision across the reload thread's two writes.
        thresholds = self._thresholds

        # GLiNER.predict_entities is sync, CPU-heavy (~200-500ms per call),
        # and would otherwise run on the event loop thread — starving every
        # other request including /health/live (readiness failure, pod
        # marked NotReady under concurrent orchestration load). The router
        # call does not read the entities, so both are asked at once.
        router = self._router
        (
            (entities, entity_extraction_failed),
            (routed, steps, wants, form, step),
        ) = await asyncio.gather(
            asyncio.to_thread(self._extract_entities, input.query, thresholds.gliner),
            asyncio.to_thread(
                self._ask_router, router, input.query, input.source, input.form
            )
            if router is not None
            else _no_router_decisions(input.source, input.form),
        )
        several_steps = steps is not None and steps.decision == "several"
        step_agent = step.agent if step is not None else None
        if routed is not None and routed.modality is not None:
            modality, modality_confidence = routed.modality, routed.confidence
            detected_modalities = list(routed.detected)
        else:
            sources = tuple(router.labels) if router is not None else None
            modality, modality_confidence = self._classify_modality(
                entities, input.query, sources
            )
            detected_modalities = self._detected_modalities(
                entities, input.query, sources
            )
        generation_type, gen_confidence = self._generation_type(
            form, entities, input.form
        )

        # A source the router did not bind is already searched with the
        # next-ranked one beside it, so its probability does not count.
        two_sources = routed is not None and routed.decision in ("top2", "unsure")
        overall_confidence = (
            gen_confidence if two_sources else min(modality_confidence, gen_confidence)
        )
        decided_on = (modality, generation_type, overall_confidence, several_steps)
        next_source = None
        if (
            modality != "both"
            and not two_sources
            and modality_confidence < thresholds.fast_path_confidence
        ):
            next_source = next_ranked_source(
                modality,
                routed.probabilities if routed is not None else {},
                router.labels if router is not None else (),
            )

        reasons = self._plan_reasons(
            *decided_on, thresholds.fast_path_confidence, step_agent
        )
        if reasons:
            complexity = "complex"
            routed_to = await self._planned_by(
                first_searched_source(modality, detected_modalities)
            )
            searched = detected_modalities if modality == "both" else [modality]
            reasoning = (
                f"Searched in {' and '.join(searched)} first, then planned from "
                f"what it finds: {'; '.join(reasons)}"
            )
        else:
            complexity = "simple"
            routed_to = await self._routed_agent(modality, generation_type)
            reasoning = (
                f"Single {modality} {generation_type} query routed to {routed_to} "
                f"(confidence={overall_confidence:.2f})"
            )
            if next_source is not None:
                reasoning += f", searched in {next_source} beside it"

        self.emit_progress(
            "routed",
            f"Classified as {complexity} {modality}/{generation_type} → {routed_to}",
        )

        tenant_id = require_tenant_id(input.tenant_id, source="GatewayInput")
        await self._emit_gateway_span(
            tenant_id=tenant_id,
            query=input.query,
            complexity=complexity,
            modality=modality,
            generation_type=generation_type,
            routed_to=routed_to,
            confidence=overall_confidence,
            started_ns=started_ns,
        )
        self._emit_routing_span(
            tenant_id=tenant_id,
            query=input.query,
            complexity=complexity,
            modality=modality,
            generation_type=generation_type,
            routed_to=routed_to,
            confidence=overall_confidence,
            reasoning=reasoning,
            started_ns=started_ns,
            thresholds=thresholds,
            entity_extraction_failed=entity_extraction_failed,
            routed=routed,
            steps=steps,
            wants=wants,
            form=form,
            step=step,
        )

        return GatewayOutput(
            query=input.query,
            complexity=complexity,
            modality=modality,
            detected_modalities=detected_modalities,
            generation_type=generation_type,
            routed_to=routed_to,
            confidence=overall_confidence,
            fast_path_confidence_threshold=thresholds.fast_path_confidence,
            gliner_threshold=thresholds.gliner,
            reasoning=reasoning,
            entity_extraction_failed=entity_extraction_failed,
            next_source=next_source,
            router_decision=routed.decision if routed is not None else None,
            router_probabilities=dict(routed.probabilities) if routed else {},
            steps_decision=steps.decision if steps is not None else None,
            steps_several_probability=steps.several if steps is not None else None,
            wants_decision=wants.decision if wants is not None else None,
            wants_answer_probability=wants.answer if wants is not None else None,
            form_decision=form.decision if form is not None else None,
            form_report_probability=form.report if form is not None else None,
            form_summary_probability=form.summary if form is not None else None,
            step_decision=step.decision if step is not None else None,
            step_agent=step_agent,
            step_agent_probability=step.probability if step is not None else None,
        )
