"""
Generic Multi-Modal Search Agent with full A2A support.

This agent provides search capabilities across multiple modalities:
- Text queries (text-to-content search)
- Video queries (video-to-content search)
- Image queries (image-to-content search)
- Audio queries (audio-to-content search)
- Document queries (document-to-content search)

Enhanced with:
- DSPy 3.0 + A2A protocol integration
- Memory capabilities for learning from search patterns
- Relationship-aware search
- Multi-profile ensemble search with RRF fusion
"""

import asyncio
import functools
import logging
import re
import tempfile
import threading
import time
from contextlib import asynccontextmanager, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path
from typing import (
    Any,
    Callable,
    Dict,
    List,
    Literal,
    Mapping,
    Optional,
    Sequence,
    Tuple,
    Union,
)

import dspy
import numpy as np
import uvicorn
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from pydantic import BaseModel, Field

from cogniverse_agents.memory_aware_mixin import MemoryAwareMixin
from cogniverse_agents.mixins.rlm_aware_mixin import RLMAwareMixin
from cogniverse_agents.search.second_pass import (
    SECOND_PASS_TIER_FIELDS,
    second_pass_depth,
    second_pass_order,
)
from cogniverse_core.agents.a2a_agent import A2AAgent, A2AAgentConfig
from cogniverse_core.agents.base import AgentDeps, AgentInput, AgentOutput
from cogniverse_core.agents.rlm_options import RLMOptions
from cogniverse_core.common.tenant_utils import canonical_tenant_id
from cogniverse_core.query.encoders import (
    EncoderNotConfiguredError,
    EncoderUnavailableError,
    SharedQueryEncoder,
    build_query_encoder,
    query_encoder_identity,
    query_encoder_service,
)
from cogniverse_core.query.serving_pause import (
    ServingPause,
    ServingPausedError,
    current_serving_pause,
)
from cogniverse_core.registries.backend_registry import (
    get_backend_registry,
    leased_backend,
)
from cogniverse_foundation.config.body_bounded_lm import BodyBoundedLM
from cogniverse_foundation.config.inference_service import (
    InferenceServiceUnavailableError,
)
from cogniverse_foundation.config.lm_deadline import LMCallDeadline
from cogniverse_foundation.config.lm_endpoint_availability import (
    LMEndpointNotServing,
    lm_endpoint_availability,
    not_serving_cause,
)
from cogniverse_foundation.telemetry.context import (
    add_search_results_to_span,
    request_trace_context,
    search_span,
)
from cogniverse_foundation.telemetry.request_degradation import record_degradation
from cogniverse_foundation.telemetry.span_contract import (
    QUERY_ENHANCEMENT_PATH_ATTRIBUTE,
    QUERY_ENHANCEMENT_PATH_HEURISTIC_FALLBACK,
    QUERY_ENHANCEMENT_PATH_LM,
    current_span_id,
    record_search_io_on_current_span,
)
from cogniverse_sdk.document import (
    SearchResult,
    resolve_result_granularity,
    result_similarity,
)

logger = logging.getLogger(__name__)


class EncoderCapabilityError(Exception):
    """The configured query encoder lacks a capability the request needs.

    Raised by :meth:`SearchAgent._extract_video_embeddings` /
    ``_extract_image_embeddings`` when the encoder doesn't expose the
    required ``encode_video`` / ``encode_image`` / ``encode_frames``
    method. Callers catch this and return a
    capability-aware response instead of crashing.
    """


# Words through which an English follow-up leans on an earlier turn:
# pronouns and demonstratives ("those"), positions in an earlier answer
# ("the first one"), repetition ("more", "again"), comparatives ("longer
# ones") and refinements ("only from 2024").
FOLLOW_UP_REFERENCE_WORDS = frozenset(
    (
        # pronouns and demonstratives
        "it its itself this that these those them they their theirs he him "
        "his she her hers one ones such there here you your "
        # position in an earlier answer
        "first second third fourth fifth last previous prior above earlier "
        "former latter next top same other another else rest remaining "
        # repetition and addition
        "more again also too additional instead similar different related "
        # comparatives
        "less fewer longer shorter newer older later recent bigger smaller "
        "better worse higher lower faster slower cheaper "
        # refinements of the previous request
        "only just now filter sort narrow exclude except without compare"
    ).split()
)
# Openings that continue the previous request ("and in colour", "what about
# dogs").
FOLLOW_UP_OPENINGS = (
    ("and",),
    ("but",),
    ("or",),
    ("so",),
    ("then",),
    ("what", "about"),
    ("how", "about"),
)
FOLLOW_UP_MAX_ELLIPTICAL_WORDS = 3

_WORD_RE = re.compile(r"[a-z0-9]+")


def needs_history_rewrite(query: str) -> bool:
    """Whether ``query`` may lean on earlier turns, so the LM must rewrite it.

    False only for an ASCII query of more than
    ``FOLLOW_UP_MAX_ELLIPTICAL_WORDS`` words that holds no word of
    ``FOLLOW_UP_REFERENCE_WORDS`` and opens on none of ``FOLLOW_UP_OPENINGS``.
    Any other query, including every non-English one, keeps the rewrite: a
    standalone query that matches costs only the call it always had.
    """
    if not query.isascii():
        return True
    words = _WORD_RE.findall(query.lower())
    if len(words) <= FOLLOW_UP_MAX_ELLIPTICAL_WORDS:
        return True
    if any(tuple(words[: len(opening)]) == opening for opening in FOLLOW_UP_OPENINGS):
        return True
    return any(word in FOLLOW_UP_REFERENCE_WORDS for word in words)


HistoryReference = Literal["self_contained", "refers_back"]
SELF_CONTAINED: HistoryReference = "self_contained"
REFERS_BACK: HistoryReference = "refers_back"


class HistoryReferenceSignature(dspy.Signature):
    """Decide whether a search query refers back to an earlier turn of a conversation.

    The query refers back only when it contains one of these, pointing at
    something the query itself does not name:
    - a pronoun: it, its, they, them, their, he, him, she, her;
    - a demonstrative or selector: that, those, this one, these, the first one, the second one, the last one;
    - a comparison or continuation: more, another, others, similar, longer, shorter, like that, the same;
    - an ellipsis: a query that starts with "and", "what about" or "how about".

    A pronoun whose noun is in the query itself does not refer back: in "What
    is the man doing and what is he wearing?" he is the man, and in "Who is
    standing there and what are they holding?" they is who.

    A definite noun phrase does not refer back: "the man", "the people", "the
    car", "the platform", "the video" describe what to look for in any video.

    Every other query is self_contained, however short: a full question, a
    keyword phrase, a single word, or a cut-off fragment like "a yellow t".
    """

    query: str = dspy.InputField(desc="The current search query")
    refers_to_history: HistoryReference = dspy.OutputField(
        desc="refers_back only if the query contains a reference listed above that points outside the query; otherwise self_contained"
    )


class ConversationalQueryRewriteSignature(dspy.Signature):
    """Resolve the references of a search query that refers back to the conversation.

    Replace every reference with what it points at and keep the rest of the
    query word for word.
    - A reference to earlier results (those, them, these, that, more like
      that, ones, others) stands for the subject the user was searching for:
      the thing looked for, without command words such as "search for" or
      "find", and with an earlier follow-up resolved through the turns before
      it. After a search for "dog training clips", "shorter ones" becomes
      "shorter dog training clips". Never use a result's filename or
      description for it.
    - A selector of one result (the first one, the second one, the last one)
      stands for that result: replace it with the result's filename.
    """

    query: str = dspy.InputField(desc="The current search query")
    conversation_history: str = dspy.InputField(
        desc="Earlier conversation turns formatted as 'role: content' lines"
    )
    rewritten_query: str = dspy.OutputField(
        desc="The query with each reference replaced by what it points at"
    )


class ConversationalQueryRewriteModule(dspy.Module):
    """Decides from the query alone whether it refers back to the
    conversation; resolves the references against the history only when it
    does. A self-contained query comes back verbatim."""

    def __init__(self):
        super().__init__()
        self.decide = dspy.Predict(HistoryReferenceSignature)
        self.rewriter = dspy.ChainOfThought(ConversationalQueryRewriteSignature)

    def forward(self, query: str, conversation_history: str) -> dspy.Prediction:
        decision = self.decide(query=query)
        if decision.refers_to_history == SELF_CONTAINED:
            return dspy.Prediction(
                refers_to_history=SELF_CONTAINED, rewritten_query=query
            )
        rewrite = self.rewriter(query=query, conversation_history=conversation_history)
        return dspy.Prediction(
            refers_to_history=REFERS_BACK, rewritten_query=rewrite.rewritten_query
        )

    async def aforward(self, query: str, conversation_history: str) -> dspy.Prediction:
        decision = await self.decide.acall(query=query)
        if decision.refers_to_history == SELF_CONTAINED:
            return dspy.Prediction(
                refers_to_history=SELF_CONTAINED, rewritten_query=query
            )
        rewrite = await self.rewriter.acall(
            query=query, conversation_history=conversation_history
        )
        return dspy.Prediction(
            refers_to_history=REFERS_BACK, rewritten_query=rewrite.rewritten_query
        )


class SearchInput(AgentInput):
    """Type-safe input for search operations.

    The `rlm` field enables optional RLM (Recursive Language Model) inference
    for A/B testing. When set, RLM will be used to process large result sets.

    Example A/B Testing:
        # Group A: Standard search (no RLM)
        input_a = SearchInput(query="...", rlm=None)

        # Group B: RLM-enabled search
        input_b = SearchInput(query="...", rlm=RLMOptions(enabled=True))
    """

    query: str = Field(..., description="Search query")
    tenant_id: str = Field(..., description="Tenant identifier (per-request)")
    modality: str = Field(
        "video", description="Content modality (video/image/text/audio/document)"
    )
    top_k: int = Field(10, description="Number of results to return")
    profiles: Optional[List[str]] = Field(
        None,
        description=(
            "Profiles to search. None → tenant default (active_profile). "
            "Single-element list → that profile. Multi-element list → "
            "ensemble search with RRF fusion."
        ),
    )
    rrf_k: int = Field(60, description="RRF constant for fusion")
    rewrite_query: bool = Field(
        True,
        description=(
            "Rewrite the query with the search optimizer before searching; "
            "False searches the query as given"
        ),
    )
    query_rewrite_timeout_s: Optional[float] = Field(
        None,
        description=(
            "Seconds the query rewrite may take before the search proceeds "
            "with the original query. None: no per-call bound."
        ),
    )
    deadline_s: Optional[float] = Field(
        None,
        ge=0,
        description=(
            "Seconds from the start of this search within which an ensemble "
            "returns: a leg still running then is reported under "
            "degraded_profiles as 'timeout' and the finished legs are fused. "
            "None: every leg is awaited."
        ),
    )

    # Enrichment fields a caller forwards from the preprocessing agents.
    # When present, SearchAgent skips its internal DSPy rewrite and
    # uses the enhanced_query / entities / query_variants directly.
    enhanced_query: Optional[str] = Field(
        None,
        description="Rewritten query from QueryEnhancementAgent",
    )
    entities: List[Dict[str, Any]] = Field(
        default_factory=list,
        description="Entities from EntityExtractionAgent",
    )
    relationships: List[Dict[str, Any]] = Field(
        default_factory=list,
        description="Relationships from EntityExtractionAgent",
    )
    query_variants: List[Dict[str, str]] = Field(
        default_factory=list,
        description="Query variants from QueryEnhancementAgent",
    )
    video_data: Optional[bytes] = Field(
        None, description="Video data for video-based search"
    )
    video_filename: Optional[str] = Field(None, description="Video filename")
    image_data: Optional[bytes] = Field(
        None, description="Image data for image-based search"
    )
    image_filename: Optional[str] = Field(None, description="Image filename")
    start_date: Optional[str] = Field(None, description="Start date filter")
    end_date: Optional[str] = Field(None, description="End date filter")
    filters: Dict[str, str] = Field(
        default_factory=dict,
        description="Field values every result holds: a field name to its value",
    )

    # RLM configuration for A/B testing
    rlm: Optional[RLMOptions] = Field(
        None,
        description="RLM configuration. None=disabled, set RLMOptions to enable RLM inference for A/B testing",
    )


_PUBLIC_RESULT_IDENTITY_KEYS = {"id", "documentid", "score", "start_time", "end_time"}

# Ranking fields the ensemble path adds. They belong beside ``score`` rather
# than in the payload: fused results are ORDERED by ``rrf_score``, so a client
# that only sees ``score`` (one profile's raw backend relevance) cannot explain
# the order it was given.
_PUBLIC_RESULT_RANKING_KEYS = (
    "rrf_score",
    "profile_ranks",
    "profile_scores",
    "num_profiles",
    "similarity",
)


def _format_public_result(result: Dict[str, Any]) -> Dict[str, Any]:
    """Reshape a backend result into the public gateway API shape.

    Search backends return Vespa-native flat fields (``video_id``,
    ``segment_id``, ``documentid``, ``start_time``, ``end_time``, …).
    The gateway-visible contract separates identity, ranking, payload,
    and temporal info so clients don't depend on Vespa field names.

    ``score`` carries the backend relevance for the profile a document came
    from. An ensemble result additionally carries the fusion fields listed in
    ``_PUBLIC_RESULT_RANKING_KEYS``; ``rrf_score`` is the value the result set
    is sorted by.

    If the result is already public-shaped (carries the public
    ``document_id`` field alongside ``metadata``), it's passed through
    untouched. A raw backend result may also carry a ``metadata`` key (from
    flattening ``sr.document.metadata``), so presence of ``metadata`` alone is
    not enough to skip reshaping.
    """
    if "document_id" in result and "metadata" in result:
        return result

    start = result.get("start_time")
    end = result.get("end_time")
    temporal = (
        {"start_time": start, "end_time": end}
        if start is not None and end is not None
        else None
    )

    payload_excluded = _PUBLIC_RESULT_IDENTITY_KEYS.union(_PUBLIC_RESULT_RANKING_KEYS)
    metadata = {k: v for k, v in result.items() if k not in payload_excluded}

    shaped: Dict[str, Any] = {
        "id": result.get("id"),
        "document_id": result.get("documentid") or result.get("id", ""),
        "score": result.get("score"),
        "metadata": metadata,
    }
    for key in _PUBLIC_RESULT_RANKING_KEYS:
        if key in result:
            shaped[key] = result[key]
    if temporal is not None:
        shaped["temporal_info"] = temporal
    return shaped


class SearchOutput(AgentOutput):
    """Type-safe output from search operations"""

    query: str = Field(..., description="Original query")
    enhanced_query: Optional[str] = Field(None, description="DSPy-enhanced query")
    modality: str = Field("video", description="Content modality")
    search_mode: str = Field(
        "single_profile", description="Search mode: single_profile, ensemble"
    )
    profile: Optional[str] = Field(None, description="Active profile (for single mode)")
    profiles: Optional[List[str]] = Field(
        None, description="Profiles used (for ensemble mode)"
    )
    rrf_k: Optional[int] = Field(None, description="RRF constant (for ensemble mode)")
    degraded_profiles: List[Dict[str, str]] = Field(
        default_factory=list,
        description="Ensemble legs that did not run, as {profile, reason}",
    )
    degraded_query_rewrite: Optional[str] = Field(
        None,
        description="Why the query rewrite did not apply, when it did not",
    )
    results: List[Dict[str, Any]] = Field(
        default_factory=list, description="Search results"
    )
    total_results: int = Field(0, description="Total number of results")

    # RLM synthesis (when RLM is enabled via input.rlm)
    rlm_synthesis: Optional[str] = Field(
        None, description="RLM-synthesized answer from results (only when RLM enabled)"
    )
    rlm_telemetry: Optional[Dict[str, Any]] = Field(
        None, description="RLM telemetry metrics for A/B testing"
    )
    # The search span's id (16-hex), so a client can attach relevance/click
    # annotations to this exact search for triplet mining. None when no span
    # is active (telemetry disabled).
    span_id: Optional[str] = Field(
        None, description="Telemetry span id (16-hex) for this search"
    )


@dataclass(frozen=True)
class SearchLeg:
    """One ranked search of an ensemble: a profile under one rank profile.

    ``strategy`` None runs the profile's resolved default. ``key`` names the
    leg in fusion, ``searched`` and ``degraded``: the profile alone when it
    runs one leg, ``profile:strategy`` when it declares several. A leg whose
    profile returns one result per source fuses on ``source_id``, so the same
    source found by several legs adds up instead of appearing twice.
    """

    profile: str
    strategy: Optional[str]
    key: str
    fusion_field: str


def result_fusion_field(profile_config: Mapping[str, Any]) -> str:
    """The result field a profile's hits fuse on: ``source_id`` when the
    profile returns one result per source, so the same source found by
    several searches adds up, else the result ``id``."""
    return (
        "source_id" if resolve_result_granularity(profile_config) == "source" else "id"
    )


def search_legs(
    profiles: Sequence[str],
    profiles_config: Mapping[str, Mapping[str, Any]],
    ranking: Optional[str] = None,
) -> List[SearchLeg]:
    """The legs an ensemble over ``profiles`` runs: one per rank profile a
    profile lists under ``search_strategies``, one default leg otherwise. A
    ``ranking`` the caller names runs as each profile's one leg."""
    legs = []
    for profile in profiles:
        config = profiles_config[profile]
        strategies = [ranking] if ranking else config.get("search_strategies") or [None]
        fusion_field = result_fusion_field(config)
        for strategy in strategies:
            legs.append(
                SearchLeg(
                    profile=profile,
                    strategy=strategy,
                    key=profile if len(strategies) == 1 else f"{profile}:{strategy}",
                    fusion_field=fusion_field,
                )
            )
    return legs


@dataclass(frozen=True)
class EnsembleOutcome:
    """Fused ensemble hits and the fate of every leg that was planned.

    ``searched`` are the profiles whose search ran; ``degraded`` pairs each
    profile that did not with the reason, so a caller reports a partial
    grounding as partial instead of as a complete one.
    """

    results: List[Dict[str, Any]]
    searched: Tuple[str, ...]
    degraded: Tuple[Tuple[str, str], ...]


class SearchAgentDeps(AgentDeps):
    """Dependencies for search agent"""

    # schema_loader and config_manager are stored as Any because they are not pydantic models
    # They are set after initialization
    backend_url: str = Field("http://localhost", description="Backend URL")
    backend_port: int = Field(8080, description="Backend port")
    backend_config_port: Optional[int] = Field(None, description="Backend config port")
    profile: Optional[str] = Field(None, description="Active profile")
    tenant_id: Optional[str] = Field(
        None,
        description=(
            "Tenant whose backend profiles the agent resolves; the system "
            "tenant when unset"
        ),
    )
    backend_type: str = Field("vespa", description="Backend type")
    model_name: Optional[str] = Field(None, description="Model name")
    auto_create_memory_schema: bool = Field(
        True, description="Auto-create memory schema"
    )


# Named reasons a search reports when its query rewrite did not apply. The
# search still runs, on the original query. ``QUERY_REWRITE_LM_NOT_SERVING``:
# the LM endpoint answered 404 (nothing deployed), so the rewrite was refused
# without a round trip until the endpoint is rechecked.
QUERY_REWRITE_FAILED = "query_rewrite_failed"
QUERY_REWRITE_TIMED_OUT = "query_rewrite_timed_out"
QUERY_REWRITE_LM_NOT_SERVING = "query_rewrite_lm_not_serving"

# The fallback a search records for its request when RLM synthesis failed and
# the results were returned without the synthesized answer. A degraded
# ensemble leg records ``profile_<reason>`` (``_degraded_reason``) with the
# leg's profile as the detail.
RLM_SYNTHESIS_FAILED = "rlm_synthesis_failed"


# Generation ceiling for one rewrite. Measured on the served endpoint over the
# fixed evaluation queries, 120 samples: mean 23, p90 30, max 30 completion
# tokens. The ceiling clears that maximum threefold, so a runaway generation is
# bounded while an ordinary rewrite is never truncated mid-query.
_MEASURED_REWRITE_OUTPUT_TOKENS_MAX = 30
QUERY_REWRITE_MAX_OUTPUT_TOKENS = 3 * _MEASURED_REWRITE_OUTPUT_TOKENS_MAX

# Wall-clock the rewrite stage is held to against the endpoint DIRECTLY,
# measured with google/gemma-4-e4b-it as the in-cluster student, cache off, the
# fixed evaluation queries x 20, 120 samples: p50 1.106s, p90 1.464s, max
# 1.496s. The budget carries a 2.2x margin for contention on a shared cluster.
_MEASURED_REWRITE_P90_S = 1.464
QUERY_REWRITE_P90_BUDGET_S = round(2.2 * _MEASURED_REWRITE_P90_S, 1)

# Ceiling the served rewrite is held to on the deployed path: Envoy, the
# router's tier-only `cogniverse-classification` entry, the served student.
# Measured on the deployed k3d cluster from the runtime pod, through
# create_routed_lm(call_site="search_agent") and SearchOptimizationModule over
# the fixed evaluation queries, one cache-busting tenant per sample, one at a
# time. On a fresh Envoy connection to the student - every request after the
# student closes an idle connection at 300s - n=60: p50 1.198s, p90 1.265s,
# p95 1.277s, max 1.343s. On a reused connection, n=120 after warm-up: p50
# 0.462s, p90 0.514s, p95 0.557s, max 0.624s. The routing decision on that
# entry is billed inside those round trips: routing_latency_ms p95 1ms over
# the same 180 decisions. The budget carries the same 2.2x margin over the
# fresh-connection p95 as QUERY_REWRITE_P90_BUDGET_S does over its p90; a
# rewrite past it is not slow, it is not coming, and the search is better
# served un-rewritten than held.
_MEASURED_ROUTED_REWRITE_P95_S = 1.277
QUERY_REWRITE_BUDGET_S = round(2.2 * _MEASURED_ROUTED_REWRITE_P95_S, 1)

# What an ensemble keeps of its deadline after cutting off the legs, for the
# fusion and response that follow. RRF over the finished legs and the response
# measure under 5 ms on the e2e cluster.
ENSEMBLE_FUSION_RESERVE_S = 0.25

# Per-stage wall-clock stamped on the SearchAgent.process span, in the order
# the stages run. Named so this is read off a trace instead of re-measured.
SEARCH_STAGE_TIMING_KEYS = (
    "search.stage.context_injection_ms",
    "search.stage.query_rewrite_lm_ms",
    "search.stage.query_rewrite_ms",
    "search.stage.retrieval_ms",
)

_STAGE_TIMINGS: ContextVar[Optional[Dict[str, float]]] = ContextVar(
    "search_stage_timings", default=None
)


@contextmanager
def _timed_stage(key: str):
    """Record one stage's wall-clock into the current request's timing map."""
    started = time.perf_counter()
    try:
        yield
    finally:
        timings = _STAGE_TIMINGS.get()
        if timings is not None:
            timings[key] = (time.perf_counter() - started) * 1000.0


@contextmanager
def _recorded_search_span(
    *,
    tenant_id: str,
    query: str,
    top_k: int,
    strategy: Optional[str],
    profile: str,
    backend: str,
):
    """A ``search_service.search`` span for one search, under the tenant's
    canonical id (the project the evaluation reads). When telemetry cannot be
    set up the search runs unrecorded and the loss is logged."""
    from cogniverse_foundation.telemetry.manager import (
        NoOpSpan,
        get_telemetry_manager,
    )

    tenant_id = canonical_tenant_id(tenant_id)
    try:
        get_telemetry_manager()
    except Exception as exc:
        logger.warning(
            "search of %r for tenant %r not recorded: telemetry unavailable: %s",
            profile,
            tenant_id,
            exc,
        )
        yield NoOpSpan()
        return
    with search_span(
        tenant_id=tenant_id,
        query=query,
        top_k=top_k,
        ranking_strategy=strategy or "default",
        profile=profile,
        backend=backend,
    ) as span:
        yield span


def _record_search_results(span, profile: str, tenant_id: str, results) -> None:
    """Record ``results`` on a search's span; a failure to record is logged
    and never fails the search."""
    try:
        add_search_results_to_span(span, results)
    except Exception as exc:
        logger.warning(
            "search span of %r for tenant %r recorded no results: %s",
            profile,
            canonical_tenant_id(tenant_id),
            exc,
        )


def _bound_lm_name() -> str:
    """The model name the LM bound for this request sends to the router.

    Named in the rewrite's failure log so an outage is attributable to the
    router entry the call took rather than to "the LM".
    """
    lm = getattr(dspy.settings, "lm", None)
    return str(getattr(lm, "model", "") or "unbound")


def _bound_lm_refusal() -> Optional[LMEndpointNotServing]:
    """The fast failure the LM bound for this request would answer with now:
    its endpoint answered 404 and is not yet due a recheck."""
    lm = getattr(dspy.settings, "lm", None)
    if not isinstance(lm, BodyBoundedLM):
        return None
    return lm_endpoint_availability().refusal(lm.availability_endpoint())


def _rewrite_skipped(
    query: str, error: Exception
) -> Tuple[str, Optional[str], Optional[str]]:
    """Search ``query`` as sent, naming the not-serving endpoint on the span
    and in the log."""
    from opentelemetry import trace as _otel_trace

    _stamp_rewrite_path(QUERY_ENHANCEMENT_PATH_HEURISTIC_FALLBACK)
    span = _otel_trace.get_current_span()
    if span.get_span_context().is_valid:
        span.set_attributes(not_serving_cause(error).span_attributes())
    logger.warning(
        "Query rewrite on %s skipped, its endpoint is not serving: %s; searching %r",
        _bound_lm_name(),
        error,
        query,
    )
    record_degradation(QUERY_REWRITE_LM_NOT_SERVING, f"{type(error).__name__}: {error}")
    return query, None, QUERY_REWRITE_LM_NOT_SERVING


def _stamp_rewrite_path(path: str) -> None:
    """Record which path produced this search's rewrite on the current span."""
    from opentelemetry import trace as _otel_trace

    span = _otel_trace.get_current_span()
    if span.get_span_context().is_valid:
        span.set_attribute(QUERY_ENHANCEMENT_PATH_ATTRIBUTE, path)


def _stamp_stage_timings_on_span() -> None:
    timings = _STAGE_TIMINGS.get()
    if not timings:
        return
    try:
        from opentelemetry import trace as _otel_trace

        span = _otel_trace.get_current_span()
        if not (span and span.get_span_context().is_valid):
            return
        for key in SEARCH_STAGE_TIMING_KEYS:
            if key in timings:
                span.set_attribute(key, round(timings[key], 3))
    except Exception as exc:  # noqa: BLE001 - telemetry never fails a search
        logger.debug("stage timing stamp skipped: %s", exc)


class SearchOptimizationSignature(dspy.Signature):
    """Rewrite a search query into the words a matching item's description, transcript or text would contain.

    Keep every content word the query uses, in the form the query uses it.
    Remove only the question's framing: question words, requests such as "can you describe", and
    references to the medium such as "in the video". Add no word the query
    does not state: no medium or genre words such as video, clip, footage or
    tutorial, and no guessed objects, places, people or activities. The
    rewritten query is never empty: when removing the framing would leave
    nothing, return the query exactly as given.

    Emit the rewritten query only: no explanation, no reasoning, no
    alternatives, no surrounding prose. One line.
    """

    query: str = dspy.InputField(desc="Search query")
    modality: str = dspy.InputField(
        desc="Content modality to search (video/image/text/audio/document)"
    )
    top_k: int = dspy.InputField(desc="Number of results to return")

    enhanced_query: str = dspy.OutputField(
        desc="The rewritten search query, on one line, and nothing else"
    )


class SearchOptimizationModule(dspy.Module):
    """Rewrites a search query into retrieval terms.

    A transformation, not a judgement: ``dspy.Predict`` rather than
    ``dspy.ChainOfThought`` so the served call generates the query and no
    reasoning ahead of it, bounded by
    ``QUERY_REWRITE_MAX_OUTPUT_TOKENS``.
    """

    def __init__(self):
        super().__init__()
        self.search_optimizer = dspy.Predict(SearchOptimizationSignature)

    def forward(self, query: str, modality: str = "video", top_k: int = 10):
        return self.search_optimizer(
            query=query,
            modality=modality,
            top_k=top_k,
            config={"max_tokens": QUERY_REWRITE_MAX_OUTPUT_TOKENS},
        )


@dataclass
class SearchContext:
    """Context for relationship-aware search"""

    original_query: str
    enhanced_query: str
    entities: List[Dict[str, Any]]
    relationships: List[Dict[str, Any]]
    routing_metadata: Dict[str, Any]
    confidence: float = 0.0
    query_variants: List[Dict[str, str]] = None

    def __post_init__(self):
        if self.query_variants is None:
            self.query_variants = []


class RelationshipAwareSearchParams(BaseModel):
    """Enhanced search parameters with relationship context"""

    query: str = Field(..., description="Search query (may be enhanced)")
    tenant_id: str = Field(..., description="Tenant identifier (per-request)")
    modality: str = Field(
        "video", description="Content modality (video/image/text/audio/document)"
    )
    original_query: Optional[str] = Field(None, description="Original user query")
    enhanced_query: Optional[str] = Field(
        None, description="Relationship-enhanced query"
    )
    entities: List[Dict[str, Any]] = Field(
        default_factory=list, description="Extracted entities"
    )
    relationships: List[Dict[str, Any]] = Field(
        default_factory=list, description="Extracted relationships"
    )
    top_k: int = Field(10, description="Number of results to return")
    ranking_strategy: Optional[str] = Field(
        None, description="Backend ranking strategy"
    )
    start_date: Optional[str] = Field(None, description="Start date filter")
    end_date: Optional[str] = Field(None, description="End date filter")
    confidence_threshold: float = Field(0.0, description="Minimum confidence score")
    use_relationship_boost: bool = Field(
        True, description="Boost results based on relationship context"
    )


class VideoPart(BaseModel):
    """Video content part for A2A messages"""

    type: Literal["video"] = "video"
    video_data: bytes = Field(..., description="Raw video file bytes")
    filename: Optional[str] = Field(None, description="Original filename")
    content_type: Optional[str] = Field(None, description="MIME type")


class ImagePart(BaseModel):
    """Image content part for A2A messages"""

    type: Literal["image"] = "image"
    image_data: bytes = Field(..., description="Raw image file bytes")
    filename: Optional[str] = Field(None, description="Original filename")
    content_type: Optional[str] = Field(None, description="MIME type")


class ContentProcessor:
    """Handles content upload, processing, and encoding to embeddings"""

    def __init__(self, query_encoder):
        self.query_encoder = query_encoder
        self.temp_dir = Path(tempfile.gettempdir()) / "search_agent"
        self.temp_dir.mkdir(exist_ok=True)

    def process_video_file(self, video_data: bytes, filename: str) -> np.ndarray:
        """
        Process uploaded video file and extract embeddings.

        Args:
            video_data: Raw video file bytes
            filename: Original filename

        Returns:
            Video embeddings as numpy array
        """
        temp_video_path = self.temp_dir / f"temp_{filename}"

        try:
            with open(temp_video_path, "wb") as f:
                f.write(video_data)

            logger.info(f"Processing video file: {filename}")
            embeddings = self._extract_video_embeddings(temp_video_path)
            logger.info(f"Extracted embeddings shape: {embeddings.shape}")
            return embeddings

        finally:
            if temp_video_path.exists():
                temp_video_path.unlink()

    def process_image_file(self, image_data: bytes, filename: str) -> np.ndarray:
        """
        Process uploaded image file and extract embeddings.

        Args:
            image_data: Raw image file bytes
            filename: Original filename

        Returns:
            Image embeddings as numpy array
        """
        temp_image_path = self.temp_dir / f"temp_{filename}"

        try:
            with open(temp_image_path, "wb") as f:
                f.write(image_data)

            logger.info(f"Processing image file: {filename}")
            embeddings = self._extract_image_embeddings(temp_image_path)
            logger.info(f"Extracted embeddings shape: {embeddings.shape}")
            return embeddings

        finally:
            if temp_image_path.exists():
                temp_image_path.unlink()

    def _extract_video_embeddings(self, video_path: Path) -> np.ndarray:
        """Extract embeddings from video file using the query encoder.

        Raises :class:`EncoderCapabilityError` when the configured
        encoder lacks both ``encode_video`` and ``encode_frames`` —
        a typed error a caller can catch and downgrade to a
        capability-aware response instead of crashing the agent.
        """
        if hasattr(self.query_encoder, "encode_video"):
            return self.query_encoder.encode_video(str(video_path))
        elif hasattr(self.query_encoder, "encode_frames"):
            return self._extract_frames_and_encode(video_path)
        else:
            raise EncoderCapabilityError(
                f"Encoder {type(self.query_encoder).__name__} does not "
                "support video encoding (missing both encode_video and "
                "encode_frames methods)"
            )

    def _extract_image_embeddings(self, image_path: Path) -> np.ndarray:
        """Extract embeddings from image file using the query encoder.

        Raises :class:`EncoderCapabilityError` when the configured
        encoder lacks ``encode_image``.
        """
        if hasattr(self.query_encoder, "encode_image"):
            return self.query_encoder.encode_image(str(image_path))
        else:
            raise EncoderCapabilityError(
                f"Encoder {type(self.query_encoder).__name__} does not "
                "support image encoding (missing encode_image method)"
            )

    def _extract_frames_and_encode(self, video_path: Path) -> np.ndarray:
        """Extract frames from video and encode them"""
        try:
            import cv2

            cap = cv2.VideoCapture(str(video_path))
            frames = []

            frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            fps = int(cap.get(cv2.CAP_PROP_FPS))
            step = max(fps, 30)

            for i in range(0, frame_count, step):
                cap.set(cv2.CAP_PROP_POS_FRAMES, i)
                ret, frame = cap.read()
                if ret:
                    frames.append(frame)
                    if len(frames) >= 10:
                        break

            cap.release()

            if not frames:
                raise ValueError("No frames extracted from video")

            if hasattr(self.query_encoder, "encode_frames"):
                return self.query_encoder.encode_frames(frames)
            else:
                # Save frames as temporary images and encode
                frame_embeddings = []
                for i, frame in enumerate(frames):
                    temp_frame_path = self.temp_dir / f"temp_frame_{i}.jpg"
                    cv2.imwrite(str(temp_frame_path), frame)

                    try:
                        if hasattr(self.query_encoder, "encode_image"):
                            frame_emb = self.query_encoder.encode_image(
                                str(temp_frame_path)
                            )
                            frame_embeddings.append(frame_emb)
                    finally:
                        temp_frame_path.unlink()

                if not frame_embeddings:
                    raise ValueError("No frame embeddings extracted")

                return np.mean(frame_embeddings, axis=0)

        except ImportError:
            raise ImportError(
                "OpenCV is required for video frame extraction. Install with: pip install opencv-python"
            )


class EnsembleLegTimeout(TimeoutError):
    """An ensemble leg was still running when the search's deadline came."""

    def __init__(self, leg: str, waited_s: float):
        super().__init__(f"leg {leg} did not finish within {waited_s:.2f}s")
        self.leg = leg
        self.waited_s = waited_s


def _degraded_reason(result: Exception) -> str:
    if isinstance(result, ServingPausedError):
        return "paused_for_optimization"
    if isinstance(
        result,
        (
            EncoderNotConfiguredError,
            EncoderUnavailableError,
            InferenceServiceUnavailableError,
        ),
    ):
        return "encode_failed"
    if isinstance(result, EnsembleLegTimeout):
        return "timeout"
    return "search_failed"


class SearchAgent(
    RLMAwareMixin,
    MemoryAwareMixin,
    A2AAgent[SearchInput, SearchOutput, SearchAgentDeps],
):
    """
    Type-safe generic multi-modal search agent with full A2A protocol support.

    Supports search across multiple modalities:
    - Video content search
    - Image search
    - Text search
    - Audio search
    - Document search

    Enhanced with memory capabilities, relationship-aware search, and ensemble search.
    """

    def __init__(
        self,
        deps: SearchAgentDeps,
        schema_loader=None,
        config_manager=None,
        port: int = 8002,
    ):
        """
        Initialize generic search agent with typed dependencies.

        Args:
            deps: Typed dependencies with tenant_id and configuration
            schema_loader: SchemaLoader instance (REQUIRED for dependency injection)
            config_manager: ConfigManager instance (REQUIRED for dependency injection)
            port: A2A server port

        Raises:
            TypeError: If deps is not SearchAgentDeps
            ValidationError: If deps fails Pydantic validation
            ValueError: If schema_loader is None
            AgentConfigurationError: If config_manager is None
        """
        if schema_loader is None:
            raise ValueError(
                "schema_loader is required for SearchAgent. "
                "Dependency injection is mandatory - pass SchemaLoader instance explicitly."
            )
        self.bind_config_manager(config_manager)

        # Store dependencies for use in initialization
        self.schema_loader = schema_loader

        # Note: MemoryAwareMixin is initialized via cooperative inheritance
        # in super().__init__() call later. Memory will be initialized after
        # calling initialize_memory() explicitly.

        logger.info("Initializing SearchAgent (tenant-agnostic)...")

        # Use deps values — all env var resolution happens at the startup boundary
        backend_url = deps.backend_url
        backend_port = deps.backend_port

        # Get config port for schema deployment
        backend_config_port = deps.backend_config_port
        if not backend_config_port:
            from cogniverse_vespa.config_utils import calculate_config_port

            backend_config_port = calculate_config_port(backend_port)

        # Create DSPy search module
        self.search_module = SearchOptimizationModule()

        # Create A2A config
        a2a_config = A2AAgentConfig(
            agent_name="search_agent",
            agent_description="Type-safe multi-modal search with text, video, image, audio, and document support",
            capabilities=[
                "search",
                "multi_modal_search",
                "video_search",
                "image_search",
                "text_search",
                "audio_search",
                "document_search",
                "relationship_aware_search",
                "ensemble_search",
            ],
            port=port,
            version="4.0.0",
        )

        super().__init__(deps=deps, config=a2a_config, dspy_module=self.search_module)

        # Profiles, models and backend URLs as the deps' tenant sees them: a
        # tenant's own profiles merged over the system's.
        from cogniverse_core.common.tenant_utils import SYSTEM_TENANT_ID
        from cogniverse_foundation.config.utils import (
            get_config,
            resolve_default_profile,
        )

        tenant_id = deps.tenant_id or SYSTEM_TENANT_ID
        # Every search of this agent uses the service URLs it was built with.
        self.search_config = get_config(
            tenant_id=tenant_id,
            config_manager=config_manager,
            hold_system_config=True,
        )

        # Memory is initialized per-request via MemoryAwareMixin.initialize_memory()
        # when tenant_id is known. Not at startup.

        # An explicit profile, else the tenant default from the resolver upload,
        # search and the dispatcher share, so all four land on one profile.
        active_profile = deps.profile or resolve_default_profile(self.search_config)
        if not active_profile:
            raise ValueError(
                f"No profile specified on the request and tenant {tenant_id!r} "
                "has no configured default video profile."
            )

        self.active_profile = active_profile

        backend_config_data = self.search_config.get("backend", {})
        profiles_raw = backend_config_data.get("profiles", {})

        # Ensure profiles is a dict (handle list format or other edge cases)
        if isinstance(profiles_raw, dict):
            profiles = profiles_raw
        elif isinstance(profiles_raw, list):
            # Convert list of profile dicts to dict keyed by name
            profiles = {
                p.get("name", f"profile_{i}"): p
                for i, p in enumerate(profiles_raw)
                if isinstance(p, dict)
            }
        else:
            profiles = {}

        if active_profile and isinstance(profiles, dict) and active_profile in profiles:
            # The encoder factory resolves the query model from the profile:
            # a ColBERT profile carrying a second, acoustic embedding queries
            # its semantic_model, never its embedding_model.
            model_name = None
            self.embedding_type = profiles[active_profile].get(
                "embedding_type", "multi_vector"
            )
        else:
            model_name = deps.model_name or "TomoroAI/tomoro-colqwen3-embed-4b"
            self.embedding_type = "multi_vector"

        backend_type = deps.backend_type or self.search_config.get(
            "backend_type", "vespa"
        )

        # Store backend config for lazy per-tenant creation
        logger.info("Generic Search Agent configuration:")
        logger.info(f"  - Backend Type: {backend_type}")
        logger.info(f"  - Backend URL: {backend_url}")
        logger.info(f"  - Backend Port: {backend_port}")
        logger.info(f"  - Active Profile: {active_profile}")
        logger.info(f"  - Model Name: {model_name}")

        self._backend_type = backend_type
        self._backend_config = {
            "url": backend_url,
            "port": backend_port,
            "config_port": backend_config_port,
            "schema_name": active_profile,
            "profile": active_profile,
            "backend": backend_config_data,
        }

        logger.info(
            f"Search backend configured at {backend_url}:{backend_port} "
            f"with profile {active_profile} (lazy per-tenant init)"
        )

        # The query encoder is built on first use (``query_encoder``): a text
        # search hands the backend a SharedQueryEncoder, which the backend
        # calls only for a strategy that reads embeddings, so constructing the
        # agent needs no encoder service.
        self._query_encoder_model = model_name

        logger.info("SearchAgent initialized (tenant-agnostic)")

    @property
    def query_encoder(self):
        """The active profile's query encoder, built once on first use.

        Raises the typed encoder faults (``EncoderNotConfiguredError``,
        ``EncoderUnavailableError``). Media queries (an image or video file)
        always need it; text searches reach it only through the backend.
        """
        encoder = self.__dict__.get("_query_encoder")
        if encoder is not None:
            return encoder
        lock = self.__dict__.setdefault("_query_encoder_lock", threading.Lock())
        with lock:
            encoder = self.__dict__.get("_query_encoder")
            if encoder is None:
                encoder = build_query_encoder(
                    self.active_profile,
                    config=self.search_config,
                    model_name=getattr(self, "_query_encoder_model", None),
                )
                self.__dict__["_query_encoder"] = encoder
        return encoder

    @query_encoder.setter
    def query_encoder(self, encoder) -> None:
        self.__dict__["_query_encoder"] = encoder
        self.__dict__.pop("_content_processor", None)

    @property
    def content_processor(self) -> "ContentProcessor":
        """Media-query encoding over ``query_encoder``, built on first use."""
        processor = self.__dict__.get("_content_processor")
        if processor is None:
            processor = ContentProcessor(self.query_encoder)
            self.__dict__["_content_processor"] = processor
        return processor

    @content_processor.setter
    def content_processor(self, processor: "ContentProcessor") -> None:
        self.__dict__["_content_processor"] = processor

    def _shared_query_encoder(self) -> SharedQueryEncoder:
        """The active profile's encoder for one request's text searches."""
        return SharedQueryEncoder(
            self.active_profile,
            lambda: self.query_encoder,
            service=self._encoder_service(self.active_profile),
        )

    def _result_row(self, result: SearchResult, profile_name: str) -> Dict[str, Any]:
        """A hit of ``profile_name``'s search as a flat row: its id, score,
        similarity to the query when the ranking reports one, and fields."""
        row = {
            "id": result.document.id,
            "score": result.score,
            **result.document.metadata,
        }
        profiles = self.search_config.get("backend", {}).get("profiles", {})
        similarity = result_similarity(result, profiles.get(profile_name, {}))
        if similarity is not None:
            row["similarity"] = similarity
        return row

    def _encoder_service(self, profile_name: str) -> Optional[str]:
        """The inference service ``profile_name`` encodes queries with."""
        profiles = self.search_config.get("backend", {}).get("profiles", {})
        profile = profiles.get(profile_name) if isinstance(profiles, dict) else None
        return query_encoder_service(profile or {})

    def _get_backend(self):
        """Resolve the shared search backend from the registry.

        Resolved on every call: the registry owns the instance's lifetime
        and closes it on capacity eviction, an overwriting set and clear, so
        a handle held on the agent across requests goes dead and every later
        search raises ``BackendClosedError``. The registry's own LRU is the
        cache and its ``set_if_absent`` resolves concurrent cold starts to
        one instance, so a hit here is a dict lookup.

        This is the seam tests bind a backend at. Callers that run a search
        take :meth:`_search_backend`, which also holds it against eviction.
        """
        return get_backend_registry().get_search_backend(
            self._backend_type,
            self._backend_config,
            config_manager=self.config_manager,
            schema_loader=self.schema_loader,
        )

    def prepare(self, tenant_id: str) -> None:
        """Build what ``tenant_id``'s first search builds before it queries
        (the backend's ``prepare_tenant_search``), without searching.
        Blocking."""
        with leased_backend(self._get_backend) as backend:
            backend.prepare_tenant_search(tenant_id, self.active_profile)

    def _search_backend(self, query_dict: Dict[str, Any]):
        """Run one search on a backend resolved and held for the call."""
        with leased_backend(self._get_backend) as backend:
            return backend.search(query_dict)

    def _recorded_search(self, query_dict: Dict[str, Any], recorded_query: str):
        """Run ``query_dict`` as a recorded search: a ``search_service.search``
        span under the query's tenant carrying ``recorded_query`` (the user's
        query, which golden sets match on), the profile, strategy and result
        rows, and the rewritten query when one was searched instead."""
        with _recorded_search_span(
            tenant_id=query_dict["tenant_id"],
            query=recorded_query,
            top_k=query_dict["top_k"],
            strategy=query_dict.get("strategy"),
            profile=query_dict["profile"],
            backend=self._backend_type,
        ) as span:
            if query_dict["query"] != recorded_query:
                span.set_attribute("enhanced_query", query_dict["query"])
            results = self._search_backend(query_dict)
            _record_search_results(
                span, query_dict["profile"], query_dict["tenant_id"], results
            )
            return results

    def _fuse_results_rrf(
        self,
        profile_results: Dict[str, List[Dict[str, Any]]],
        k: int = 60,
        top_k: int = 10,
        fusion_fields: Optional[Dict[str, str]] = None,
    ) -> List[Dict[str, Any]]:
        """
        Fuse results from multiple profiles using Reciprocal Rank Fusion (RRF).

        Formula: score(doc) = Σ_profiles (1 / (k + rank_in_profile))

        Args:
            profile_results: Dict mapping profile names to their result lists
            k: RRF constant (default 60, typical range: 20-100)
            top_k: Number of final results to return
            fusion_fields: The result field each leg's hits are fused on;
                ``id`` for a leg it does not name

        Returns:
            Fused and re-ranked results
        """
        logger.info(
            f"Fusing results from {len(profile_results)} profiles using RRF (k={k})"
        )

        # Accumulate RRF scores by document ID
        doc_scores = {}  # doc_id -> {score, result_data}

        # Calculate RRF scores
        fusion_fields = fusion_fields or {}
        for profile_name, results in profile_results.items():
            field_name = fusion_fields.get(profile_name, "id")
            for rank, result in enumerate(results):
                doc_id = result[field_name]
                rrf_score = 1.0 / (k + rank)

                if doc_id not in doc_scores:
                    doc_scores[doc_id] = {
                        "score": 0.0,
                        "result": result,
                        "profile_ranks": {},
                        "profile_scores": {},
                    }

                doc_scores[doc_id]["score"] += rrf_score
                doc_scores[doc_id]["profile_ranks"][profile_name] = rank
                doc_scores[doc_id]["profile_scores"][profile_name] = result.get(
                    "score", 0.0
                )

        # Sort by RRF score
        fused_results = []
        for doc_id, doc_data in doc_scores.items():
            result = doc_data["result"].copy()
            result["rrf_score"] = doc_data["score"]
            result["profile_ranks"] = doc_data["profile_ranks"]
            result["profile_scores"] = doc_data["profile_scores"]
            result["num_profiles"] = len(doc_data["profile_ranks"])
            fused_results.append(result)

        # Sort by RRF score (descending)
        fused_results.sort(key=lambda x: x["rrf_score"], reverse=True)

        logger.info(
            f"RRF fusion complete: {len(fused_results)} unique documents from {len(profile_results)} profiles"
        )

        return fused_results[:top_k]

    async def _timed_rewrite_query_for_search(
        self, input: SearchInput, query: str, modality: str, top_k: int
    ) -> Tuple[str, Optional[str], Optional[str]]:
        """``_rewrite_query_for_search`` with the stage's wall-clock recorded."""
        with _timed_stage("search.stage.query_rewrite_ms"):
            return await self._rewrite_query_for_search(input, query, modality, top_k)

    async def _rewrite_query_for_search(
        self, input: SearchInput, query: str, modality: str, top_k: int
    ) -> Tuple[str, Optional[str], Optional[str]]:
        """``(query to search, rewrite to report, how the rewrite degraded)``.

        One rewrite per search, whatever the search mode: an ensemble fans the
        same rewritten query out to every leg rather than rewriting per leg. A
        rewrite the caller already made (``input.enhanced_query``) is
        used as it stands. A rewrite that fails, or overruns
        ``input.query_rewrite_timeout_s`` — which bounds the whole step, its
        context injection as well as the LM round trip — searches the original
        query and names the degradation instead of raising. While the bound
        LM's endpoint is known to answer 404 the step is skipped outright,
        context injection included (``QUERY_REWRITE_LM_NOT_SERVING``). With
        ``input.rewrite_query`` off the query is searched as given, with no
        rewrite to report.
        """
        if input.enhanced_query:
            _stamp_rewrite_path(QUERY_ENHANCEMENT_PATH_LM)
            return input.enhanced_query, input.enhanced_query, None
        if not input.rewrite_query:
            return query, None, None
        refused = _bound_lm_refusal()
        if refused is not None:
            return _rewrite_skipped(query, refused)

        self.emit_progress("query_optimization", "Optimizing query with DSPy...")
        deadline = (
            None
            if input.query_rewrite_timeout_s is None
            else LMCallDeadline.after(input.query_rewrite_timeout_s)
        )

        async def rewrite():
            with _timed_stage("search.stage.context_injection_ms"):
                enriched_query = await self.inject_context_into_prompt_async(
                    query, query
                )
            with _timed_stage("search.stage.query_rewrite_lm_ms"):
                return await self.call_dspy(
                    self.search_module,
                    output_field="enhanced_query",
                    deadline=deadline,
                    query=enriched_query,
                    modality=modality,
                    top_k=top_k,
                )

        try:
            if input.query_rewrite_timeout_s is None:
                dspy_result = await rewrite()
            else:
                dspy_result = await asyncio.wait_for(
                    rewrite(), timeout=input.query_rewrite_timeout_s
                )
        except asyncio.TimeoutError:
            _stamp_rewrite_path(QUERY_ENHANCEMENT_PATH_HEURISTIC_FALLBACK)
            logger.warning(
                "Query rewrite on %s exceeded its %.1fs budget; searching %r",
                _bound_lm_name(),
                input.query_rewrite_timeout_s,
                query,
            )
            record_degradation(
                QUERY_REWRITE_TIMED_OUT,
                f"no rewrite within {input.query_rewrite_timeout_s:g} s",
            )
            return query, None, QUERY_REWRITE_TIMED_OUT
        except Exception as e:
            if not_serving_cause(e) is not None:
                return _rewrite_skipped(query, e)
            _stamp_rewrite_path(QUERY_ENHANCEMENT_PATH_HEURISTIC_FALLBACK)
            logger.warning(
                "Query rewrite on %s failed: %r; searching %r",
                _bound_lm_name(),
                e,
                query,
            )
            record_degradation(QUERY_REWRITE_FAILED, f"{type(e).__name__}: {e}")
            return query, None, QUERY_REWRITE_FAILED

        rewritten = str(getattr(dspy_result, "enhanced_query", "") or "").strip()
        if rewritten:
            _stamp_rewrite_path(QUERY_ENHANCEMENT_PATH_LM)
            logger.info("Using DSPy-enhanced query: %s", rewritten)
            return rewritten, rewritten, None
        _stamp_rewrite_path(QUERY_ENHANCEMENT_PATH_HEURISTIC_FALLBACK)
        return query, None, None

    async def _serving_pause(self) -> Optional[ServingPause]:
        """The recorded serving pause, read off the event loop."""
        return await asyncio.to_thread(current_serving_pause, self.config_manager.store)

    @staticmethod
    def _paused_or(
        exc: EncoderUnavailableError, pause: Optional[ServingPause]
    ) -> Exception:
        """``ServingPausedError`` when ``pause`` stopped the encoder's
        service, else ``exc``."""
        if pause is None or exc.service not in pause.services:
            return exc
        paused = ServingPausedError(
            profile=exc.profile, service=exc.service, run=pause.run
        )
        paused.__cause__ = exc
        return paused

    async def _serving_paused_or(self, exc: EncoderUnavailableError) -> Exception:
        """``ServingPausedError`` when an optimization run stopped the
        encoder's service, else ``exc``."""
        return self._paused_or(exc, await self._serving_pause())

    def _leg_count(self, profiles: Sequence[str]) -> int:
        """How many legs an ensemble over ``profiles`` runs (``search_legs``);
        a profile this tenant does not configure counts as one, so the
        ensemble reports it."""
        profiles_config = self.search_config.get("backend", {}).get("profiles", {})
        return sum(
            len(profiles_config.get(profile, {}).get("search_strategies") or [None])
            for profile in profiles
        )

    async def _search_ensemble(
        self,
        query: str,
        *,
        tenant_id: str,
        profiles: List[str],
        modality: str = "video",
        top_k: int = 10,
        rrf_k: int = 60,
        recorded_query: Optional[str] = None,
        leg_deadline: Optional[float] = None,
        **kwargs,
    ) -> EnsembleOutcome:
        """
        Execute parallel search across multiple profiles and fuse with RRF.

        Args:
            query: Text search query
            profiles: List of profile names to query
            modality: Content modality to search
            top_k: Number of final results to return
            rrf_k: RRF constant for fusion
            recorded_query: The user's query each profile's recorded search
                carries; ``query`` when not given
            leg_deadline: ``time.monotonic()`` instant after which a leg still
                running is degraded as ``timeout`` and the finished legs are
                fused; None awaits every leg
            **kwargs: Additional search parameters

        Returns:
            The fused results and which profiles produced them.
        """
        logger.info(f"Ensemble search with {len(profiles)} profiles: {profiles}")

        import asyncio

        # One SharedQueryEncoder per distinct encoder: the backend encodes
        # through it only when a leg's ranking strategy needs embeddings, and
        # profiles sharing an encoder share one encode. Every leg runs in the
        # thread pool below, so encoder construction and encode stay off the
        # event loop.
        backend_config_data = self.search_config.get("backend", {})
        profiles_config = backend_config_data.get("profiles", {})
        unknown = [p for p in profiles if p not in profiles_config]
        if unknown:
            raise ValueError(
                f"Profile {unknown[0]!r} is not configured for tenant "
                f"{self.search_config.tenant_id!r}, the tenant this search "
                "agent was built for"
            )

        legs = search_legs(profiles, profiles_config, kwargs.get("ranking"))

        def _encode_unit(profile_name: str):
            """Profiles whose query encoders are the same share one encode;
            the active profile uses the agent's own encoder."""
            if profile_name == self.active_profile:
                return "__active__"
            return query_encoder_identity(profiles_config[profile_name])

        shared_by_unit: Dict[Any, SharedQueryEncoder] = {}
        encoder_by_profile: Dict[str, SharedQueryEncoder] = {}
        for profile_name in profiles:
            unit = _encode_unit(profile_name)
            if unit not in shared_by_unit:
                shared_by_unit[unit] = (
                    self._shared_query_encoder()
                    if unit == "__active__"
                    else SharedQueryEncoder(
                        profile_name,
                        functools.partial(
                            build_query_encoder,
                            profile_name,
                            config=self.search_config,
                        ),
                        service=self._encoder_service(profile_name),
                    )
                )
            encoder_by_profile[profile_name] = shared_by_unit[unit]

        # Execute searches in parallel using shared thread pool
        import concurrent.futures

        loop = asyncio.get_event_loop()

        async def search_profile(
            leg: SearchLeg, query_encoder: SharedQueryEncoder, executor
        ):
            """Execute search for one leg"""
            profile_name = leg.profile
            try:
                query_dict = {
                    "query": query,
                    "type": modality,
                    "query_encoder": query_encoder,
                    "top_k": top_k * 2,  # Fetch 2x results for better fusion
                    "filters": self._search_filters(
                        kwargs.get("start_date"),
                        kwargs.get("end_date"),
                        kwargs.get("filters"),
                    ),
                    "strategy": leg.strategy,
                    "profile": profile_name,
                    "tenant_id": tenant_id,
                }

                # Execute synchronous search in shared thread pool
                search_results = await loop.run_in_executor(
                    executor,
                    self._recorded_search,
                    query_dict,
                    recorded_query or query,
                )

                # Convert SearchResult objects to dict
                results = []
                for sr in search_results:
                    result_dict = self._result_row(sr, profile_name)
                    results.append(result_dict)

                logger.info(f"Leg {leg.key}: {len(results)} results")
                return leg.key, results

            except Exception as e:
                logger.error(f"Search failed for leg {leg.key}: {e}")
                return leg.key, e

        # One pool for the legs. It is shut down without waiting: when the
        # caller's budget cancels this coroutine, a leg still blocked on its
        # encoder or backend must not hold the event loop until it returns.
        executor = concurrent.futures.ThreadPoolExecutor(max_workers=len(legs))
        search_tasks = [
            asyncio.ensure_future(
                search_profile(leg, encoder_by_profile[leg.profile], executor)
            )
            for leg in legs
        ]
        timeout_s = (
            None if leg_deadline is None else max(leg_deadline - time.monotonic(), 0.0)
        )
        try:
            await asyncio.wait(search_tasks, timeout=timeout_s)
            profile_results_list = [
                task.result()
                if task.done()
                else (leg.key, EnsembleLegTimeout(leg.key, timeout_s or 0.0))
                for leg, task in zip(legs, search_tasks)
            ]
        finally:
            for task in search_tasks:
                task.cancel()
            executor.shutdown(wait=False, cancel_futures=True)
        for profile, result in profile_results_list:
            if isinstance(result, EnsembleLegTimeout):
                logger.warning("Search leg %s: %s", profile, result)

        if any(
            isinstance(result, EncoderUnavailableError)
            for _profile, result in profile_results_list
        ):
            pause = await self._serving_pause()
            profile_results_list = [
                (profile, self._paused_or(result, pause))
                if isinstance(result, EncoderUnavailableError)
                else (profile, result)
                for profile, result in profile_results_list
            ]

        # A leg that raised returns its exception. If EVERY leg failed, that's a
        # backend outage — re-raise like the plain-text path instead of
        # flattening to [] (which reads as a clean "no matches").
        ok = [(p, r) for p, r in profile_results_list if not isinstance(r, Exception)]
        if not ok:
            raise profile_results_list[0][1]

        searched = tuple(profile for profile, _results in ok)
        degraded = tuple(
            (profile, _degraded_reason(result))
            for profile, result in profile_results_list
            if isinstance(result, Exception)
        )

        # Convert to dict (only legs that returned actual hits)
        profile_results = {profile: results for profile, results in ok if results}

        if not profile_results:
            logger.warning("No results from any profile")
            return EnsembleOutcome(results=[], searched=searched, degraded=degraded)

        # Fuse results using RRF
        fused_results = self._fuse_results_rrf(
            profile_results,
            k=rrf_k,
            top_k=top_k,
            fusion_fields={leg.key: leg.fusion_field for leg in legs},
        )

        # Store successful ensemble search in memory. remember_success runs
        # Mem0's LLM fact-extraction add, so it runs after the response.
        if self.is_memory_enabled() and fused_results:
            self.write_memory_in_background(
                self.remember_success,
                query=query,
                result={
                    "result_count": len(fused_results),
                    "top_result": fused_results[0] if fused_results else None,
                    "profiles_used": list(profile_results.keys()),
                },
                metadata={
                    "search_type": "ensemble",
                    "modality": modality,
                    "profiles": profiles,
                    "rrf_k": rrf_k,
                    "top_k": top_k,
                },
            )
            logger.debug("💾 Queued successful ensemble search for memory")

        return EnsembleOutcome(
            results=fused_results, searched=searched, degraded=degraded
        )

    @staticmethod
    def _build_date_filter(
        start_date: Optional[str], end_date: Optional[str]
    ) -> Dict[str, Any]:
        """Build a ``creation_timestamp`` epoch-milliseconds range filter from
        ISO date strings; the Vespa backend pushes it into the YQL where-clause.

        Returns ``{}`` when neither bound is set. Raises ``ValueError`` on an
        unparseable date so a bad filter fails loudly instead of being silently
        dropped. Bounds are emitted in epoch **milliseconds** to match the unit
        ingestion writes (``ingestion_client`` stores ``int(time.time()*1000)``).
        """
        from datetime import datetime, timezone

        def _epoch_ms(v: Any) -> int:
            # bool is an int subclass — accepting it would coerce True/False to a
            # 1970 epoch bound (gte matches everything, lte nothing) instead of
            # failing loudly on a nonsensical date value.
            if isinstance(v, bool):
                raise ValueError(f"date filter value must not be a bool: {v!r}")
            if isinstance(v, (int, float)):
                v = int(v)
                # Coerce an epoch-SECONDS value to milliseconds. Stored
                # creation_timestamp is epoch-ms (~1.7e12); a seconds value
                # (~1.7e9) treated as ms lands the bound near 1970 and silently
                # empties (lte) or matches everything (gte). Anything below 1e11
                # (year ~1973 in ms) is seconds in any realistic content window.
                return v * 1000 if v < 100_000_000_000 else v
            dt = datetime.fromisoformat(str(v))
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return int(dt.timestamp() * 1000)

        rng: Dict[str, int] = {}
        if start_date:
            rng["gte"] = _epoch_ms(start_date)
        if end_date:
            rng["lte"] = _epoch_ms(end_date)
        return {"creation_timestamp": rng} if rng else {}

    @classmethod
    def _search_filters(
        cls,
        start_date: Optional[str],
        end_date: Optional[str],
        fields: Optional[Dict[str, str]],
    ) -> Optional[Dict[str, Any]]:
        """The backend filters of one search: the ``creation_timestamp``
        range of ``start_date`` and ``end_date``, and each of ``fields`` held
        to its value. None when there are none."""
        return {
            **cls._build_date_filter(start_date, end_date),
            **(fields or {}),
        } or None

    def _search_by_text(
        self,
        query: str,
        *,
        tenant_id: str,
        modality: str = "video",
        top_k: int = 10,
        recorded_query: Optional[str] = None,
        **kwargs,
    ) -> List[Dict[str, Any]]:
        """
        Internal: Search content using text query.

        Args:
            query: Text search query
            modality: Content modality to search (video/image/text/audio/document)
            top_k: Number of results to return
            recorded_query: The user's query the recorded search carries;
                ``query`` when not given
            **kwargs: Additional search parameters

        Returns:
            List of search results
        """
        logger.info(f"Text-to-{modality} search: '{query}' (top_k={top_k})")

        # Retrieve relevant search patterns from memory
        if self.is_memory_enabled():
            memory_context = self.get_relevant_context(query, top_k=3)
            if memory_context:
                logger.info(f"📚 Retrieved memory context for query: {query[:50]}...")

        try:
            # The backend encodes through the shared encoder only when the
            # ranking strategy needs query embeddings.
            query_dict = {
                "query": query,
                "type": modality,
                "query_encoder": self._shared_query_encoder(),
                "top_k": top_k,
                "filters": self._search_filters(
                    kwargs.get("start_date"),
                    kwargs.get("end_date"),
                    kwargs.get("filters"),
                ),
                "strategy": kwargs.get("ranking"),
                "profile": self.active_profile,
                "tenant_id": tenant_id,
            }

            search_results = self._recorded_search(query_dict, recorded_query or query)

            # Convert SearchResult objects to dict format
            results = []
            for sr in search_results:
                result_dict = self._result_row(sr, self.active_profile)
                results.append(result_dict)

            logger.info(f"Text search completed: {len(results)} results")

            # Store successful search in memory
            if self.is_memory_enabled() and results:
                self.write_memory_in_background(
                    self.remember_success,
                    query=query,
                    result={
                        "result_count": len(results),
                        "top_result": results[0] if results else None,
                    },
                    metadata={
                        "search_type": "text",
                        "modality": modality,
                        "top_k": top_k,
                        "ranking": kwargs.get("ranking", "hybrid_float_bm25"),
                    },
                )
                logger.debug("💾 Queued successful text search for memory")

            return results

        except Exception as e:
            logger.error(f"Text search failed: {e}")

            # Store failure in memory
            if self.is_memory_enabled():
                self.write_memory_in_background(
                    self.remember_failure,
                    query=query,
                    error=str(e),
                    metadata={
                        "search_type": "text",
                        "modality": modality,
                        "top_k": top_k,
                    },
                )
                logger.debug("💾 Queued search failure for memory")

            raise

    def search_by_text(
        self,
        query: str,
        *,
        tenant_id: str,
        modality: str = "video",
        top_k: int = 10,
        **kwargs,
    ) -> List[Dict[str, Any]]:
        """
        Search content using text query.

        Args:
            query: Text search query
            tenant_id: Tenant identifier (required)
            modality: Content modality to search (video/image/text/audio/document)
            top_k: Number of results to return
            **kwargs: Additional search parameters (ranking, etc.)

        Returns:
            List of search results
        """
        return self._search_by_text(
            query, tenant_id=tenant_id, modality=modality, top_k=top_k, **kwargs
        )

    def _search_by_video(
        self,
        video_data: bytes,
        filename: str,
        *,
        tenant_id: str,
        modality: str = "video",
        top_k: int = 10,
        **kwargs,
    ) -> List[Dict[str, Any]]:
        """
        Internal: Search content using video query.

        Args:
            video_data: Raw video file bytes
            filename: Original filename
            modality: Content modality to search (usually "video")
            top_k: Number of results to return
            **kwargs: Additional search parameters

        Returns:
            List of search results
        """
        logger.info(
            f"Video-to-{modality} search with file: '{filename}' (top_k={top_k})"
        )

        try:
            # Extract embeddings from uploaded video
            query_embeddings = self.content_processor.process_video_file(
                video_data, filename
            )

            # Execute search with backend

            query_dict = {
                "query": f"Video similarity search for {filename}",
                "type": modality,
                "query_embeddings": query_embeddings,
                "top_k": top_k,
                "filters": self._search_filters(
                    kwargs.get("start_date"),
                    kwargs.get("end_date"),
                    kwargs.get("filters"),
                ),
                "strategy": kwargs.get("ranking"),
                "profile": self.active_profile,
                "tenant_id": tenant_id,
            }

            search_results = self._search_backend(query_dict)

            # Convert SearchResult objects to dict format
            results = []
            for sr in search_results:
                result_dict = self._result_row(sr, self.active_profile)
                results.append(result_dict)

            logger.info(f"Video search completed: {len(results)} results")

            # Store successful video search in memory
            if self.is_memory_enabled() and results:
                self.write_memory_in_background(
                    self.remember_success,
                    query=f"Video: {filename}",
                    result={
                        "result_count": len(results),
                        "top_result": results[0] if results else None,
                    },
                    metadata={
                        "search_type": "video",
                        "modality": modality,
                        "filename": filename,
                        "top_k": top_k,
                        "ranking": kwargs.get("ranking", "hybrid_float_bm25"),
                    },
                )
                logger.debug("💾 Queued successful video search for memory")

            return results

        except Exception as e:
            logger.error(f"Video search failed: {e}")

            # Store failure in memory
            if self.is_memory_enabled():
                self.write_memory_in_background(
                    self.remember_failure,
                    query=f"Video: {filename}",
                    error=str(e),
                    metadata={
                        "search_type": "video",
                        "modality": modality,
                        "filename": filename,
                        "top_k": top_k,
                    },
                )
                logger.debug("💾 Queued video search failure for memory")

            raise

    def _search_by_image(
        self,
        image_data: bytes,
        filename: str,
        *,
        tenant_id: str,
        modality: str = "video",
        top_k: int = 10,
        **kwargs,
    ) -> List[Dict[str, Any]]:
        """
        Internal: Search content using image query.

        Args:
            image_data: Raw image file bytes
            filename: Original filename
            modality: Content modality to search (video/image)
            top_k: Number of results to return
            **kwargs: Additional search parameters

        Returns:
            List of search results
        """
        logger.info(
            f"Image-to-{modality} search with file: '{filename}' (top_k={top_k})"
        )

        try:
            # Extract embeddings from uploaded image
            query_embeddings = self.content_processor.process_image_file(
                image_data, filename
            )

            # Execute search with backend

            query_dict = {
                "query": f"Image similarity search for {filename}",
                "type": modality,
                "query_embeddings": query_embeddings,
                "top_k": top_k,
                "filters": self._search_filters(
                    kwargs.get("start_date"),
                    kwargs.get("end_date"),
                    kwargs.get("filters"),
                ),
                "strategy": kwargs.get("ranking"),
                "profile": self.active_profile,
                "tenant_id": tenant_id,
            }

            search_results = self._search_backend(query_dict)

            # Convert SearchResult objects to dict format
            results = []
            for sr in search_results:
                result_dict = self._result_row(sr, self.active_profile)
                results.append(result_dict)

            logger.info(f"Image search completed: {len(results)} results")

            # Store successful image search in memory
            if self.is_memory_enabled() and results:
                self.write_memory_in_background(
                    self.remember_success,
                    query=f"Image: {filename}",
                    result={
                        "result_count": len(results),
                        "top_result": results[0] if results else None,
                    },
                    metadata={
                        "search_type": "image",
                        "modality": modality,
                        "filename": filename,
                        "top_k": top_k,
                        "ranking": kwargs.get("ranking", "hybrid_float_bm25"),
                    },
                )
                logger.debug("💾 Queued successful image search for memory")

            return results

        except Exception as e:
            logger.error(f"Image search failed: {e}")

            # Store failure in memory
            if self.is_memory_enabled():
                self.write_memory_in_background(
                    self.remember_failure,
                    query=f"Image: {filename}",
                    error=str(e),
                    metadata={
                        "search_type": "image",
                        "modality": modality,
                        "filename": filename,
                        "top_k": top_k,
                    },
                )
                logger.debug("💾 Queued image search failure for memory")

            raise

    def process_enhanced_task(self, task: Dict[str, Any]) -> Dict[str, Any]:
        """
        Process enhanced search task with multimedia support.

        Args:
            task: Dict with 'messages' list, each message has 'parts' list.
                  Each part is a dict with 'kind' field: 'data', 'text', 'video', 'image'.

        Returns:
            Search results
        """
        messages = task.get("messages", [])
        if not messages:
            raise ValueError("Task contains no messages")

        tenant_id = task.get("tenant_id")
        if not tenant_id:
            raise ValueError("Task must include tenant_id for search operations")

        last_message = messages[-1]
        parts = last_message.get("parts", [])
        results = []
        search_type = "unknown"
        modality = "video"

        for part in parts:
            kind = part.get("kind", "")

            if kind == "data":
                query_data = part.get("data", {})
                query = query_data.get("query")
                modality = query_data.get("modality", "video")

                if query:
                    search_type = "text"
                    text_results = self._search_by_text(
                        query=query,
                        tenant_id=tenant_id,
                        modality=modality,
                        top_k=query_data.get("top_k", 10),
                        start_date=query_data.get("start_date"),
                        end_date=query_data.get("end_date"),
                        ranking=query_data.get("ranking"),
                    )
                    results.extend(text_results)

            elif kind == "video":
                search_type = "video"
                video_results = self._search_by_video(
                    video_data=part.get("video_data"),
                    filename=part.get("filename", "uploaded_video.mp4"),
                    tenant_id=tenant_id,
                    modality="video",
                    top_k=10,
                )
                results.extend(video_results)

            elif kind == "image":
                search_type = "image"
                image_results = self._search_by_image(
                    image_data=part.get("image_data"),
                    filename=part.get("filename", "uploaded_image.jpg"),
                    tenant_id=tenant_id,
                    modality=modality,
                    top_k=10,
                )
                results.extend(image_results)

            elif kind == "text":
                search_type = "text"
                text_results = self._search_by_text(
                    query=part.get("text", ""),
                    tenant_id=tenant_id,
                    modality="video",
                    top_k=10,
                )
                results.extend(text_results)

        if not results:
            logger.warning("No valid search parts found in task")

        return {
            "task_id": task.get("id"),
            "status": "completed",
            "search_type": search_type,
            "modality": modality,
            "results": results,
            "total_results": len(results),
        }

    def search_with_relationship_context(
        self, context: SearchContext, *, tenant_id: str, top_k: int = 10, **kwargs
    ) -> Dict[str, Any]:
        """
        Perform relationship-aware content search with enhanced context.

        Args:
            context: Enhanced search context with relationships
            top_k: Number of results to return
            **kwargs: Additional search parameters

        Returns:
            Enhanced search results
        """
        try:
            # Determine which query to use (enhanced vs original)
            search_query = (
                context.enhanced_query
                if context.enhanced_query
                else context.original_query
            )

            logger.info(
                f"Enhanced search - Original: '{context.original_query}', Enhanced: '{context.enhanced_query}'"
            )

            # Build relationship-aware search parameters
            search_params = self._build_enhanced_search_params(
                context, tenant_id=tenant_id, top_k=top_k, **kwargs
            )

            # Multi-query fusion path: search each variant in parallel, fuse with RRF
            if context.query_variants and len(context.query_variants) > 1:
                rrf_k = context.routing_metadata.get("rrf_k", 60)
                raw_results = self._search_multi_query_fusion(
                    query_variants=context.query_variants,
                    recorded_query=context.original_query,
                    tenant_id=tenant_id,
                    modality=search_params.modality,
                    top_k=top_k,
                    rrf_k=rrf_k,
                    ranking_strategy=search_params.ranking_strategy
                    or kwargs.get("ranking"),
                    filters=self._search_filters(
                        search_params.start_date, search_params.end_date, None
                    ),
                )
                variant_names = [v["name"] for v in context.query_variants]
                logger.info(
                    f"Multi-query fusion search with {len(context.query_variants)} variants: {variant_names}"
                )
            else:
                # Single query path: the backend encodes through the shared
                # encoder only when the ranking strategy needs embeddings.
                query_dict = {
                    "query": search_query,
                    "type": search_params.modality,
                    "query_encoder": self._shared_query_encoder(),
                    "top_k": top_k,
                    "filters": self._build_date_filter(
                        search_params.start_date, search_params.end_date
                    )
                    or None,
                    "strategy": search_params.ranking_strategy or kwargs.get("ranking"),
                    "profile": self.active_profile,
                    "tenant_id": tenant_id,
                }

                search_results = self._recorded_search(
                    query_dict, context.original_query
                )

                # Convert SearchResult objects to dict format
                raw_results = []
                for sr in search_results:
                    result_dict = self._result_row(sr, self.active_profile)
                    raw_results.append(result_dict)
                variant_names = None

            # Enhance results with relationship context
            enhanced_results = self._enhance_results_with_relationships(
                raw_results, context, search_params
            )

            result = {
                "status": "completed",
                "search_type": "relationship_aware",
                "modality": search_params.modality,
                "search_context": {
                    "original_query": context.original_query,
                    "enhanced_query": context.enhanced_query,
                    "entities_found": len(context.entities),
                    "relationships_found": len(context.relationships),
                    "routing_confidence": context.confidence,
                },
                "results": enhanced_results,
                "total_results": len(enhanced_results),
                "relationship_metadata": {
                    "entities": context.entities,
                    "relationships": context.relationships,
                    "enhancement_applied": bool(context.enhanced_query),
                    "confidence_threshold": search_params.confidence_threshold,
                },
            }
            if variant_names:
                result["query_variants_used"] = variant_names
            return result

        except Exception as e:
            logger.error(f"Relationship-aware search failed: {e}")
            return self._fallback_search(
                context.original_query, tenant_id=tenant_id, top_k=top_k, **kwargs
            )

    def _search_multi_query_fusion(
        self,
        query_variants: List[Dict[str, str]],
        *,
        recorded_query: str,
        tenant_id: str,
        modality: str,
        top_k: int,
        rrf_k: int,
        ranking_strategy: str,
        filters: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        """
        Search each query variant in parallel and fuse results with RRF.

        Args:
            query_variants: List of {"name": str, "query": str} variants
            recorded_query: The user's query; the fused results are recorded
                as one search of it
            modality: Content modality to search
            top_k: Number of final results to return
            rrf_k: RRF constant for fusion
            ranking_strategy: Backend ranking strategy
            filters: Backend filters every variant's search runs under

        Returns:
            Fused results ranked by RRF score
        """
        with _recorded_search_span(
            tenant_id=tenant_id,
            query=recorded_query,
            top_k=top_k,
            strategy=ranking_strategy,
            profile=self.active_profile,
            backend=self._backend_type,
        ) as span:
            fused = self._fuse_query_variants(
                query_variants,
                tenant_id=tenant_id,
                modality=modality,
                top_k=top_k,
                rrf_k=rrf_k,
                ranking_strategy=ranking_strategy,
                filters=filters,
            )
            _record_search_results(span, self.active_profile, tenant_id, fused)
            return fused

    def _fuse_query_variants(
        self,
        query_variants: List[Dict[str, str]],
        *,
        tenant_id: str,
        modality: str,
        top_k: int,
        rrf_k: int,
        ranking_strategy: str,
        filters: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        """Search each query variant in parallel under ``filters`` and fuse
        the results on the field the active profile's hits fuse on
        (``result_fusion_field``)."""
        import concurrent.futures

        profile_config = (
            self.search_config.get("backend", {})
            .get("profiles", {})
            .get(self.active_profile)
        )
        if profile_config is None:
            raise ValueError(
                f"Profile {self.active_profile!r} is not configured for tenant "
                f"{self.search_config.tenant_id!r}, the tenant this search "
                "agent was built for"
            )
        fusion_field = result_fusion_field(profile_config)

        # One encoder for every variant: built at most once, and the backend
        # encodes a variant only when the ranking strategy needs embeddings.
        query_encoder = self._shared_query_encoder()

        def search_single_variant(variant: Dict[str, str]) -> tuple:
            """Search a single query variant."""
            variant_name = variant["name"]
            variant_query = variant["query"]
            try:
                query_dict = {
                    "query": variant_query,
                    "type": modality,
                    "query_encoder": query_encoder,
                    "top_k": top_k * 2,
                    "filters": filters,
                    "strategy": ranking_strategy,
                    "profile": self.active_profile,
                    "tenant_id": tenant_id,
                }
                search_results = self._search_backend(query_dict)
                results = []
                for sr in search_results:
                    result_dict = self._result_row(sr, self.active_profile)
                    results.append(result_dict)
                logger.info(
                    f"Variant '{variant_name}': {len(results)} results for '{variant_query[:60]}'"
                )
                return variant_name, results
            except Exception as e:
                logger.error(f"Search failed for variant '{variant_name}': {e}")
                return variant_name, e

        with concurrent.futures.ThreadPoolExecutor(
            max_workers=len(query_variants)
        ) as executor:
            futures = [
                executor.submit(search_single_variant, v) for v in query_variants
            ]
            variant_results = {}
            errors = []
            ok_count = 0
            for future in concurrent.futures.as_completed(futures):
                name, results = future.result()
                if isinstance(results, Exception):
                    errors.append(results)
                    continue
                ok_count += 1
                if results:
                    variant_results[name] = results

        # Every variant leg raised — a backend outage, not "no matches".
        # Re-raise instead of flattening to [] (a clean-looking empty).
        if ok_count == 0 and errors:
            raise errors[0]

        if not variant_results:
            logger.warning("No results from any query variant")
            return []

        return self._fuse_results_rrf(
            variant_results,
            k=rrf_k,
            top_k=top_k,
            fusion_fields=dict.fromkeys(variant_results, fusion_field),
        )

    def _build_enhanced_search_params(
        self, context: SearchContext, *, tenant_id: str, top_k: int, **kwargs
    ) -> RelationshipAwareSearchParams:
        """Build enhanced search parameters from relationship context"""

        return RelationshipAwareSearchParams(
            query=context.enhanced_query or context.original_query,
            tenant_id=tenant_id,
            modality=kwargs.get("modality", "video"),
            original_query=context.original_query,
            enhanced_query=context.enhanced_query,
            entities=context.entities,
            relationships=context.relationships,
            top_k=top_k,
            ranking_strategy=kwargs.get("ranking_strategy"),
            start_date=kwargs.get("start_date"),
            end_date=kwargs.get("end_date"),
            confidence_threshold=kwargs.get("confidence_threshold", 0.0),
            use_relationship_boost=kwargs.get("use_relationship_boost", True),
        )

    def _enhance_results_with_relationships(
        self,
        raw_results: List[Dict[str, Any]],
        context: SearchContext,
        search_params: RelationshipAwareSearchParams,
    ) -> List[Dict[str, Any]]:
        """Enhance search results with relationship context and scoring"""

        enhanced_results = []

        for result in raw_results:
            enhanced_result = result.copy()

            # Add relationship relevance scoring
            relationship_score = self._calculate_relationship_relevance(
                result, context.entities, context.relationships
            )

            # Add enhanced metadata
            enhanced_result["relationship_metadata"] = {
                "relationship_relevance_score": relationship_score,
                "matched_entities": self._find_matching_entities(
                    result, context.entities
                ),
                "matched_relationships": self._find_matching_relationships(
                    result, context.relationships
                ),
                "enhancement_confidence": context.confidence,
            }

            # Apply relationship boost to score if enabled
            if search_params.use_relationship_boost and relationship_score > 0:
                original_score = result.get("score", 0.0)
                boost_factor = 1.0 + (relationship_score * 0.2)
                enhanced_result["boosted_score"] = original_score * boost_factor
                enhanced_result["boost_applied"] = boost_factor
            else:
                enhanced_result["boosted_score"] = result.get("score", 0.0)
                enhanced_result["boost_applied"] = 1.0

            # Filter by confidence threshold
            if enhanced_result["boosted_score"] >= search_params.confidence_threshold:
                enhanced_results.append(enhanced_result)

        # Sort by boosted score
        enhanced_results.sort(key=lambda x: x["boosted_score"], reverse=True)

        return enhanced_results[: search_params.top_k]

    def _calculate_relationship_relevance(
        self,
        result: Dict[str, Any],
        entities: List[Dict[str, Any]],
        relationships: List[Dict[str, Any]],
    ) -> float:
        """Calculate relevance score based on entity and relationship matches"""

        score = 0.0

        # Check result content for entity matches
        result_text = " ".join(
            [
                result.get("title", ""),
                result.get("description", ""),
                result.get("content", ""),
                str(result.get("metadata", {})),
            ]
        ).lower()

        # Score entity matches
        for entity in entities:
            entity_text = entity.get("text", "").lower()
            if entity_text and entity_text in result_text:
                score += 0.3

        # Score relationship matches (higher weight)
        for relationship in relationships:
            subject = relationship.get("subject", "").lower()
            relation = relationship.get("relation", "").lower()
            object_text = relationship.get("object", "").lower()

            matches = 0
            if subject and subject in result_text:
                matches += 1
            if relation and relation in result_text:
                matches += 1
            if object_text and object_text in result_text:
                matches += 1

            if matches >= 2:
                score += 0.5
            elif matches == 1:
                score += 0.2

        return min(score, 1.0)

    def _find_matching_entities(
        self, result: Dict[str, Any], entities: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """Find entities that match in the result"""

        result_text = " ".join(
            [
                result.get("title", ""),
                result.get("description", ""),
                result.get("content", ""),
            ]
        ).lower()

        matches = []
        for entity in entities:
            entity_text = entity.get("text", "").lower()
            if entity_text and entity_text in result_text:
                matches.append(entity)

        return matches

    def _find_matching_relationships(
        self, result: Dict[str, Any], relationships: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """Find relationships that match in the result"""

        result_text = " ".join(
            [
                result.get("title", ""),
                result.get("description", ""),
                result.get("content", ""),
            ]
        ).lower()

        matches = []
        for relationship in relationships:
            subject = relationship.get("subject", "").lower()
            relation = relationship.get("relation", "").lower()
            object_text = relationship.get("object", "").lower()

            match_count = 0
            if subject and subject in result_text:
                match_count += 1
            if relation and relation in result_text:
                match_count += 1
            if object_text and object_text in result_text:
                match_count += 1

            if match_count >= 2:
                matches.append({**relationship, "match_strength": match_count / 3.0})

        return matches

    def _fallback_search(
        self, query: str, *, tenant_id: str, top_k: int, **kwargs
    ) -> Dict[str, Any]:
        """Fallback to basic search when enhanced search fails"""

        logger.warning("Falling back to basic text search")

        try:
            results = self._search_by_text(
                query, tenant_id=tenant_id, top_k=top_k, **kwargs
            )
            return {
                "status": "completed_with_fallback",
                "search_type": "basic_text",
                "results": results,
                "total_results": len(results),
                "fallback_reason": "Enhanced search failed",
            }
        except Exception as e:
            logger.error(f"Fallback search also failed: {e}")
            return {
                "status": "failed",
                "error": str(e),
                "results": [],
                "total_results": 0,
            }

    async def _process_impl(
        self, input: Union[SearchInput, Dict[str, Any]]
    ) -> SearchOutput:
        """
        Process search request with typed input/output.

        Args:
            input: Typed input with query, modality, top_k, etc. (or dict)

        Returns:
            SearchOutput with results and metadata
        """
        started = time.monotonic()
        query = input.query
        tenant_id = input.tenant_id
        modality = input.modality
        requested = input.top_k
        top_k = second_pass_depth(self.search_config, modality, requested)

        self.set_tenant_for_context(tenant_id)

        # Capture the active search span's id here in the coroutine body — NOT
        # inside the to_thread search calls, which don't carry the span
        # contextvar. Surfaced on SearchOutput so a client can annotate this
        # exact search (result_click / result_relevance) for triplet mining.
        search_span_id = current_span_id()
        _STAGE_TIMINGS.set({})

        search_mode = "single_profile"
        # Respect an explicit single-profile override from `profiles`; fall
        # back to the tenant's active_profile when no profiles are provided.
        profile = (
            input.profiles[0]
            if input.profiles and len(input.profiles) == 1
            else self.active_profile
        )
        profiles_used = None
        degraded_profiles: List[Dict[str, str]] = []
        rrf_k_used = None
        enhanced_query = input.enhanced_query
        degraded_query_rewrite = None

        # Check for ensemble mode (multiple profiles)
        self.emit_progress("retrieval", "Preparing search...")
        if input.query_variants and len(input.query_variants) > 1:
            # Multi-query fusion: search each variant in parallel, fuse
            # with RRF. Triggered when the caller forwards multiple query
            # variants from QueryEnhancementAgent.
            self.emit_progress("retrieval", "Running multi-query fusion...")
            logger.info(f"Multi-query fusion: {len(input.query_variants)} variants")
            search_mode = "multi_query_fusion"
            try:
                results = await asyncio.to_thread(
                    self._search_multi_query_fusion,
                    query_variants=input.query_variants,
                    recorded_query=query,
                    tenant_id=tenant_id,
                    modality=modality,
                    top_k=top_k,
                    rrf_k=input.rrf_k,
                    ranking_strategy=None,
                    filters=self._search_filters(
                        input.start_date, input.end_date, input.filters
                    ),
                )
            except EncoderUnavailableError as exc:
                raise await self._serving_paused_or(exc) from exc
            rrf_k_used = input.rrf_k
            enhanced_query = input.enhanced_query or query
        elif input.profiles and self._leg_count(input.profiles) > 1:
            self.emit_progress("retrieval", "Running ensemble search...")
            logger.info(f"Ensemble mode detected: {len(input.profiles)} profiles")
            search_mode = "ensemble"
            profile = None
            rrf_k_used = input.rrf_k

            (
                search_query,
                enhanced_query,
                degraded_query_rewrite,
            ) = await self._timed_rewrite_query_for_search(
                input, query, modality, top_k
            )
            with _timed_stage("search.stage.retrieval_ms"):
                outcome = await self._search_ensemble(
                    query=search_query,
                    recorded_query=query,
                    tenant_id=tenant_id,
                    profiles=input.profiles,
                    modality=modality,
                    top_k=top_k,
                    rrf_k=input.rrf_k,
                    start_date=input.start_date,
                    end_date=input.end_date,
                    filters=input.filters,
                    leg_deadline=(
                        None
                        if input.deadline_s is None
                        else started + input.deadline_s - ENSEMBLE_FUSION_RESERVE_S
                    ),
                )
            results = outcome.results
            # The profiles reported are the ones whose search ran; a leg that
            # could not encode or failed is named under degraded_profiles
            # rather than counted as searched.
            profiles_used = list(outcome.searched)
            degraded_profiles = [
                {"profile": profile, "reason": reason}
                for profile, reason in outcome.degraded
            ]
            for leg_profile, reason in outcome.degraded:
                record_degradation(f"profile_{reason}", leg_profile)
        elif input.video_data:
            # Video-based search
            results = await asyncio.to_thread(
                self._search_by_video,
                video_data=input.video_data,
                filename=input.video_filename or "video.mp4",
                tenant_id=tenant_id,
                modality=modality,
                top_k=top_k,
                filters=input.filters,
            )
        elif input.image_data:
            # Image-based search
            results = await asyncio.to_thread(
                self._search_by_image,
                image_data=input.image_data,
                filename=input.image_filename or "image.jpg",
                tenant_id=tenant_id,
                modality=modality,
                top_k=top_k,
                filters=input.filters,
            )
        else:
            # Text-based search. The rewrite is the same one the ensemble runs,
            # so a tenant serving one profile and a tenant serving several
            # search the same query for the same question.
            (
                search_query,
                enhanced_query,
                degraded_query_rewrite,
            ) = await self._timed_rewrite_query_for_search(
                input, query, modality, top_k
            )

            self.emit_progress("retrieval", "Searching by text...")
            with _timed_stage("search.stage.retrieval_ms"):
                try:
                    results = await asyncio.to_thread(
                        self._search_by_text,
                        query=search_query,
                        recorded_query=query,
                        tenant_id=tenant_id,
                        modality=modality,
                        top_k=top_k,
                        start_date=input.start_date,
                        end_date=input.end_date,
                        filters=input.filters,
                    )
                except EncoderUnavailableError as exc:
                    raise await self._serving_paused_or(exc) from exc

        tier_field = SECOND_PASS_TIER_FIELDS.get(modality)
        order = await second_pass_order(
            self.search_config,
            modality,
            query,
            [result.get("content") for result in results],
            [result.get(tier_field) for result in results] if tier_field else None,
        )
        results = [results[i] for i in order][:requested]

        # RLM Processing: Synthesize answer from results if RLM is enabled
        rlm_synthesis = None
        rlm_telemetry = None

        # Build context from results for RLM decision
        results_context = "\n".join(
            [
                f"Result {i + 1}: {r.get('summary', r.get('title', str(r)))}"
                for i, r in enumerate(results[:20])
            ]
        )

        if self.should_use_rlm_for_query(input.rlm, results_context):
            self.emit_progress("rlm_synthesis", "Synthesizing answer with RLM...")
            logger.info(f"RLM enabled for query: {query[:50]}...")
            try:
                rlm_result = await asyncio.to_thread(
                    self.process_with_rlm,
                    query=query,
                    context=results_context,
                    rlm_options=input.rlm,
                    tenant_id=input.tenant_id,
                )
                rlm_synthesis = rlm_result.answer
                rlm_telemetry = self.get_rlm_telemetry(rlm_result, len(results_context))
                logger.info(
                    f"RLM synthesis complete: depth={rlm_result.depth_reached}, "
                    f"calls={rlm_result.total_calls}, latency={rlm_result.latency_ms:.0f}ms"
                )
            except Exception as e:
                logger.error(f"RLM processing failed: {e}")
                record_degradation(RLM_SYNTHESIS_FAILED, f"{type(e).__name__}: {e}")
                rlm_telemetry = {
                    "rlm_enabled": False,
                    "rlm_attempted": True,
                    "rlm_error": str(e),
                }

        record_search_io_on_current_span(query, results, modality)
        _stamp_stage_timings_on_span()
        return SearchOutput(
            query=query,
            enhanced_query=enhanced_query,
            modality=modality,
            search_mode=search_mode,
            profile=profile,
            profiles=profiles_used,
            rrf_k=rrf_k_used,
            degraded_profiles=degraded_profiles,
            degraded_query_rewrite=degraded_query_rewrite,
            results=[_format_public_result(r) for r in results],
            total_results=len(results),
            rlm_synthesis=rlm_synthesis,
            rlm_telemetry=rlm_telemetry,
            span_id=search_span_id,
        )

    # Skill descriptors come from A2AAgent.get_agent_skills() (-> _get_skills()).


# The system tenant's agent, built at startup; /health and the agent card
# read it.
search_agent = None
# Each request runs on its own tenant's agent, whose config carries that
# tenant's profiles; built on the tenant's first request.
_tenant_agents: Dict[str, "SearchAgent"] = {}
_tenant_agents_lock = threading.Lock()
_build_tenant_agent: Optional[Callable[[str], "SearchAgent"]] = None


def tenant_search_agent(tenant_id: str) -> "SearchAgent":
    """The agent for ``tenant_id``, built once on that tenant's first request.

    A failed build is not cached; the tenant's next request builds again.
    """
    if _build_tenant_agent is None:
        raise RuntimeError("The search agent app has not started")
    tenant_id = canonical_tenant_id(tenant_id)
    agent = _tenant_agents.get(tenant_id)
    if agent is not None:
        return agent
    with _tenant_agents_lock:
        agent = _tenant_agents.get(tenant_id)
        if agent is None:
            agent = _build_tenant_agent(tenant_id)
            _tenant_agents[tenant_id] = agent
    return agent


@asynccontextmanager
async def lifespan(application):
    """Build the system tenant's agent on startup.

    No TENANT_ID or PROFILE env vars: each request names its tenant and runs
    on that tenant's agent. Only infrastructure config (BACKEND_URL,
    BACKEND_PORT) comes from BootstrapConfig.
    """
    global search_agent, _build_tenant_agent

    from cogniverse_core.common.tenant_utils import SYSTEM_TENANT_ID
    from cogniverse_core.schemas.filesystem_loader import FilesystemSchemaLoader
    from cogniverse_foundation.config.bootstrap import BootstrapConfig
    from cogniverse_foundation.config.utils import create_default_config_manager

    bootstrap = BootstrapConfig.from_environment()
    schema_loader = FilesystemSchemaLoader(Path("configs/schemas"))
    # This process entrypoint has no manager to inject, so it builds the one
    # every agent runs on.
    config_manager = create_default_config_manager()
    profile = getattr(application.state, "profile", None)

    def build(tenant_id: str) -> SearchAgent:
        return SearchAgent(
            deps=SearchAgentDeps(
                backend_url=bootstrap.backend_url,
                backend_port=bootstrap.backend_port,
                profile=profile,
                tenant_id=None if tenant_id == SYSTEM_TENANT_ID else tenant_id,
            ),
            schema_loader=schema_loader,
            config_manager=config_manager,
        )

    _build_tenant_agent = build
    try:
        search_agent = tenant_search_agent(SYSTEM_TENANT_ID)
        logger.info("Search agent app started; tenant agents build per request")
        yield
    finally:
        search_agent = None
        _build_tenant_agent = None
        _tenant_agents.clear()


app = FastAPI(
    title="Generic Multi-Modal Search Agent",
    description="Search agent with support for text, video, image, audio, and document queries",
    version="4.0.0",
    lifespan=lifespan,
)


@app.get("/health")
async def health_check():
    """Health check endpoint"""
    if not search_agent:
        return {"status": "initializing", "agent": "search_agent"}

    return {
        "status": "healthy",
        "agent": "search_agent",
        "capabilities": [
            "text_search",
            "video_search",
            "image_search",
            "multi_modal_search",
            "relationship_aware_search",
        ],
        "embedding_type": search_agent.embedding_type,
    }


@app.get("/agent.json")
async def get_agent_card():
    """Agent card with enhanced capabilities"""
    return {
        "name": "SearchAgent",
        # Absolute base URL (like the summarizer / detailed-report cards) so a
        # remote A2A client can resolve it — a bare "/process" is unreachable.
        "description": "Type-safe multi-modal search with text, video, image, audio, and document support",
        "url": "http://localhost:8002",
        "version": "4.0.0",
        "protocol": "a2a",
        "protocol_version": "0.2.1",
        "capabilities": [
            "text_search",
            "video_search",
            "image_search",
            "audio_search",
            "document_search",
            "multi_modal_search",
            "relationship_aware_search",
        ],
        "skills": search_agent.get_agent_skills() if search_agent else [],
    }


@app.post("/process")
async def process_task(task: Dict[str, Any], request: Request):
    """Process search task"""
    if not search_agent:
        raise HTTPException(status_code=503, detail="Agent not initialized")
    if not task.get("tenant_id"):
        raise HTTPException(status_code=400, detail="Task must include tenant_id")

    try:
        with request_trace_context(request.headers):
            agent = await asyncio.to_thread(tenant_search_agent, task["tenant_id"])
            result = await asyncio.to_thread(agent.process_enhanced_task, task)
        return result
    except Exception as e:
        logger.error(f"Task processing failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/upload/video")
async def upload_video_search(
    request: Request,
    file: UploadFile = File(...),
    tenant_id: str = "",
    top_k: int = 10,
    modality: str = "video",
):
    """Upload video file and search for similar content"""
    if not search_agent:
        raise HTTPException(status_code=503, detail="Agent not initialized")
    if not tenant_id:
        raise HTTPException(
            status_code=400, detail="tenant_id query parameter is required"
        )

    try:
        with request_trace_context(request.headers):
            video_data = await file.read()
            agent = await asyncio.to_thread(tenant_search_agent, tenant_id)
            results = await asyncio.to_thread(
                agent._search_by_video,
                video_data=video_data,
                filename=file.filename or "uploaded_video.mp4",
                tenant_id=tenant_id,
                modality=modality,
                top_k=top_k,
            )

        return {
            "status": "completed",
            "search_type": "video",
            "modality": modality,
            "filename": file.filename,
            "results": results,
            "total_results": len(results),
        }

    except Exception as e:
        logger.error(f"Video upload search failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/upload/image")
async def upload_image_search(
    request: Request,
    file: UploadFile = File(...),
    tenant_id: str = "",
    top_k: int = 10,
    modality: str = "video",
):
    """Upload image file and search for similar content"""
    if not search_agent:
        raise HTTPException(status_code=503, detail="Agent not initialized")
    if not tenant_id:
        raise HTTPException(
            status_code=400, detail="tenant_id query parameter is required"
        )

    try:
        with request_trace_context(request.headers):
            image_data = await file.read()
            agent = await asyncio.to_thread(tenant_search_agent, tenant_id)
            results = await asyncio.to_thread(
                agent._search_by_image,
                image_data=image_data,
                filename=file.filename or "uploaded_image.jpg",
                tenant_id=tenant_id,
                modality=modality,
                top_k=top_k,
            )

        return {
            "status": "completed",
            "search_type": "image",
            "modality": modality,
            "filename": file.filename,
            "results": results,
            "total_results": len(results),
        }

    except Exception as e:
        logger.error(f"Image upload search failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/search/enhanced")
async def enhanced_search(params: RelationshipAwareSearchParams, request: Request):
    """Enhanced search with relationship context"""
    if not search_agent:
        raise HTTPException(status_code=503, detail="Agent not initialized")

    try:
        # Create search context from parameters
        search_context = SearchContext(
            original_query=params.original_query or params.query,
            enhanced_query=params.enhanced_query or params.query,
            entities=params.entities,
            relationships=params.relationships,
            routing_metadata={},
            confidence=1.0,
        )

        # Perform relationship-aware search
        with request_trace_context(request.headers):
            agent = await asyncio.to_thread(tenant_search_agent, params.tenant_id)
            result = await asyncio.to_thread(
                agent.search_with_relationship_context,
                search_context,
                tenant_id=params.tenant_id,
                top_k=params.top_k,
                modality=params.modality,
                ranking_strategy=params.ranking_strategy,
                start_date=params.start_date,
                end_date=params.end_date,
                confidence_threshold=params.confidence_threshold,
                use_relationship_boost=params.use_relationship_boost,
            )

        return result

    except Exception as e:
        logger.error(f"Enhanced search failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


def main(argv: Optional[List[str]] = None) -> None:
    import argparse

    parser = argparse.ArgumentParser(
        description="Generic Multi-Modal Search Agent Server"
    )
    parser.add_argument(
        "--port", type=int, default=8002, help="Port to run the server on"
    )
    parser.add_argument("--host", type=str, default="0.0.0.0", help="Host to bind to")
    parser.add_argument("--profile", type=str, help="Processing profile to use")
    parser.add_argument("--reload", action="store_true", help="Enable auto-reload")

    args = parser.parse_args(argv)

    # --profile names the profile; without it the tenant default resolves
    app.state.profile = args.profile
    logger.info(f"Starting Generic Multi-Modal Search Agent on {args.host}:{args.port}")
    uvicorn.run(app, host=args.host, port=args.port, reload=args.reload)


if __name__ == "__main__":
    main()
