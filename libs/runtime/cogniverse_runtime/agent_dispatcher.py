"""Agent dispatch logic — routes tasks to in-process agent implementations.

Extracted from routers/agents.py so both the REST endpoint and the A2A
executor can share the same dispatch logic without duplication.

Multi-turn support: The context dict may carry 'context_id' and
'conversation_history' (list of {role, content} dicts). Routing and
search consume history directly; the image, audio,
document, and deep-research branches resolve an anaphoric query against it
via _resolve_history_query before running.
"""

from __future__ import annotations

import asyncio
import dataclasses
import functools
import logging
import threading
import time
import uuid
from contextlib import asynccontextmanager, contextmanager
from typing import (
    TYPE_CHECKING,
    Any,
    AsyncIterator,
    Awaitable,
    Callable,
    Dict,
    FrozenSet,
    Iterable,
    List,
    Mapping,
    Optional,
    Sequence,
    Tuple,
    get_args,
)

import httpx

from cogniverse_agents._rlm_promotion import promoted_context
from cogniverse_agents.cited_answer_agent import (
    CITED_ANSWER_BUDGET_S,
    past_budget_reason,
)
from cogniverse_agents.optimizer.artifact_manager import (
    ARTIFACT_LOAD_ERROR,
    ARTIFACT_LOAD_LOADED,
    ARTIFACT_LOAD_STORE_UNAVAILABLE,
)
from cogniverse_agents.search_plan_agent import SEARCH_PLAN_AGENT
from cogniverse_agents.wiki.wiki_schema import WIKI_ORIGIN_SAVED
from cogniverse_core.agents.base import AgentDeps, AgentInput
from cogniverse_core.common.agent_models import AgentEndpoint
from cogniverse_core.common.router_vocabulary import (
    CAPABILITY_OF_FORM,
    CITED_ANSWER_CAPABILITY,
    FIXED_DECISION,
    PLANNED_SEARCH_CAPABILITIES,
    ROUTER_SOURCES,
    SEARCH_PLAN_CAPABILITY,
    fixed_route,
    route_key,
)
from cogniverse_core.common.tenant_utils import (
    canonical_tenant_id,
    require_tenant_id,
)
from cogniverse_core.conversation import (
    RUN_CANCELLED_ROLE,
    RUN_CANCELLED_TEXT,
    ConversationStore,
    is_transient_turn_write_error,
)
from cogniverse_core.events import (
    TaskCancelled,
    TaskState,
    bind_event_queue,
    create_complete_event,
    create_error_event,
    create_status_event,
)
from cogniverse_core.registries.agent_registry import (
    AgentRegistry,
    NoAgentServesFormError,
    serves_a_route,
)
from cogniverse_core.registries.schema_registry import DeployedSchemaNames
from cogniverse_runtime.harness_turn import NoAnswerError, extract_answer_text
from cogniverse_runtime.registered_agent_calls import (
    REGISTERED_AGENTS_POLICY,
    RegisteredAgentCallError,
    RegisteredAgentCalls,
    registered_class,
    runtime_serves,
    served_elsewhere,
)
from cogniverse_runtime.reply_progress import (
    NOTHING_SHOWN,
    ReplyProgress,
    answer_setting,
)
from cogniverse_runtime.request_steering import RequestSteering, RequestStopped
from cogniverse_runtime.session_state import (
    ConversationLedger,
    ConversationPersistFailed,
    SessionStateUnavailable,
)
from cogniverse_runtime.shared_state import SHARED_STATE_REDIS_TIMEOUT_SECONDS
from cogniverse_runtime.task_events import (
    WORKFLOW,
    RedisTaskEventQueue,
    TaskEventStore,
    TaskEventsUnavailable,
)

if TYPE_CHECKING:
    from cogniverse_runtime.sandbox_manager import SandboxManager
from cogniverse_foundation.caching import TenantLRUCache, register_tenant_cache
from cogniverse_foundation.config.manager import ConfigManager
from cogniverse_foundation.config.text_embedding import (
    TextEmbedderNotDeployedError,
    text_embedder,
)
from cogniverse_foundation.telemetry.providers.base import (
    DatasetStoreUnavailableError,
)
from cogniverse_foundation.telemetry.request_degradation import (
    Degradation,
    collecting_degradations,
    degradations_reply,
    record_degradation,
    record_degradation_once,
    record_gateway_request,
    take_reply_degradations,
)
from cogniverse_foundation.telemetry.span_contract import (
    PLANNED_SEARCH_PATTERN,
    TYPED_SEARCH_PATTERN,
)
from cogniverse_sdk.document import HIT_TEXT_FIELDS
from cogniverse_sdk.interfaces.backend import SchemaNotDeployedError
from cogniverse_sdk.interfaces.config_store import ConfigStoreUnavailableError
from cogniverse_sdk.interfaces.schema_loader import SchemaLoader

if TYPE_CHECKING:
    from collections.abc import Callable

    from dspy.utils.exceptions import AdapterParseError

    from cogniverse_agents.optimizer.artifact_manager import ArtifactManager

logger = logging.getLogger(__name__)

# Port a URL with a scheme and no explicit port connects to.
_SCHEME_PORTS = {"http": 80, "https": 443}


def _store_failure_status(exc: BaseException) -> str:
    """``store_unavailable`` for a store that could not answer, else ``error``."""
    return (
        ARTIFACT_LOAD_STORE_UNAVAILABLE
        if isinstance(exc, (DatasetStoreUnavailableError, ConfigStoreUnavailableError))
        else ARTIFACT_LOAD_ERROR
    )


# How long a cached GatewayAgent serves its loaded thresholds before a cache
# hit re-reads the artifact. Bounds post-recalibration staleness on a warm pod
# (the optimization crons run on 15-minute cadences) without putting the
# artifact read on the per-request path.
GATEWAY_ARTIFACT_TTL_S = 300.0

# Conversation history load is enrichment on the dispatch critical path: the
# agent needs the prior turns before it runs, so the read stays on the reply
# path and is bounded — a hung Mem0 degrades to no history (logged) instead of
# stalling the reply. A real Mem0 read of a context costs ~0.02s cold and warm
# (the read builds no embedding), so this is the reply-path allowance for a
# contended backend, not the expected cost.
CONVERSATION_LOAD_TIMEOUT_S = 5.0

# Conversation persistence runs OFF the reply path, so this budget bounds how
# long one save stays pending against a hung backend — it never delays a
# reply, and it bounds how long the context's next turn waits for the save. A
# tenant's first save in a fresh process costs ~7.2s against real Mem0
# (building the store, then two verbatim turn writes, the first of which warms
# the embedder); every later save costs ~0.1s. The budget carries ~2.8x the
# measured cold cost.
CONVERSATION_SAVE_TIMEOUT_S = 20.0

# Attempts one turn append gets before the turn is given up on, retries
# included. The budget must still hold the worst save with the margin it was
# sized for (>=2x, so 10s of the 20s): a cold save costs ~7.2s and the marker
# write a permanent failure adds ~0.1s, leaving ~2.7s for retries. Four
# attempts spend 0.25 + 0.5 + 1.0s of backoff plus four failed writes
# (<=0.11s each) = ~2.2s; a fifth would add 2.0s more and spend the margin.
CONVERSATION_SAVE_ATTEMPTS = 4

# First backoff, doubled per retry — about twice a measured steady-state write
# (0.03-0.11s), so a blip that clears within one write cycle is caught without
# idling the save.
CONVERSATION_SAVE_RETRY_BACKOFF_S = 0.25

# Budget held back from the retry schedule for the attempt it is about to make
# and the marker write that follows a permanent failure (~0.22s measured).
CONVERSATION_SAVE_STEP_RESERVE_S = 0.5

# Unrecovered persistence failures are kept per context in the shared ledger so
# a consumer can read which turns were lost. Contexts are unbounded (one per
# chat), so the newest failure displaces the oldest instead of growing without
# limit.
CONVERSATION_PERSIST_FAILURE_CAPACITY = 256

# How long a turn stays pending in the shared ledger: its save budget plus one
# Redis command to settle it. A turn whose process died before settling it
# stops holding the context's next turn once this lapses.
CONVERSATION_SAVE_LEASE_S = (
    CONVERSATION_SAVE_TIMEOUT_S + SHARED_STATE_REDIS_TIMEOUT_SECONDS
)

# Shutdown waits longer than one save lease, so a save accepted as shutdown
# begins still lands and settles.
CONVERSATION_SHUTDOWN_DRAIN_TIMEOUT_S = 2 * CONVERSATION_SAVE_TIMEOUT_S

# Bound on cached per-tenant GatewayAgents. Least-recently-dispatched tenants
# rebuild on their next request; tenant delete evicts eagerly via the
# registered-cache hook.
GATEWAY_AGENT_CACHE_CAPACITY = 64

# How long a cached generic A2A agent (entity_extraction, query_enhancement,
# profile_selection, …) serves its loaded artifact before a cache hit re-reads
# it. Same rationale + cadence as the gateway: keep the artifact read off the
# per-request path while bounding post-recalibration staleness on a warm pod.
GENERIC_AGENT_TTL_S = 300.0

# Bound on cached tenants for the generic-agent cache. The per-tenant value is a
# dict of {agent_name -> _GenericAgentEntry}, so this caps distinct tenants, not
# distinct agents; tenant delete evicts a tenant's whole dict via the
# registered-cache hook.
GENERIC_AGENT_CACHE_CAPACITY = 64

# Bounds on cached tenants for the thread-built search-agent and rail-chain
# caches. A tenant's search agents are a dict of {profile -> SearchAgent};
# tenant delete evicts both caches' entries via the registered-cache hook.
SEARCH_AGENT_CACHE_CAPACITY = 64
RAIL_CHAINS_CACHE_CAPACITY = 64

# When a TTL reload of a cached agent's artifact fails (transient artifact-store
# blip on exactly the request that crosses the TTL boundary), keep serving the
# still-valid cached agent and reschedule the reload this many seconds out —
# short enough to recover quickly, long enough not to hammer a down store on
# every subsequent request.
RELOAD_RETRY_COOLDOWN_S = 10.0

# How often the held gateways are checked, and how long before its reload
# interval ends a held gateway is re-read, so the reload is never left to a
# request. One check after a failed reload is the retry cooldown.
GATEWAY_REFRESH_INTERVAL_S = RELOAD_RETRY_COOLDOWN_S
GATEWAY_REFRESH_LEAD_S = 2 * GATEWAY_REFRESH_INTERVAL_S


CONVERSATION_HISTORY_LOADED = "loaded"
CONVERSATION_HISTORY_INCOMPLETE = "incomplete"
CONVERSATION_HISTORY_UNAVAILABLE = "unavailable"


# The dispatch context key a caller names its workflow's task id with, so it
# can stream (/events/workflows/{id}) or cancel the workflow while it runs.
WORKFLOW_ID_CONTEXT_KEY = "workflow_id"

# How an agent is run: by another process at its registered address
# (ELSEWHERE), or in this one by the runner of the class its name is
# registered with (``ConfigLoader.AGENT_CLASSES``). A class with no runner of
# its own is run as any Agent/Deps/Input class is (GENERIC).
ELSEWHERE = "elsewhere"
GATEWAY = "gateway"
SEARCH = "search"
IMAGE_SEARCH = "image_search"
AUDIO_SEARCH = "audio_search"
DOCUMENT_SEARCH = "document_search"
DETAILED_REPORT = "detailed_report"
SUMMARY = "summary"
TEXT_ANALYSIS = "text_analysis"
DEEP_RESEARCH = "deep_research"
CODING = "coding"
GENERIC = "generic"
RUNNER_OF_CLASS: Dict[str, str] = {
    "cogniverse_agents.gateway_agent:GatewayAgent": GATEWAY,
    "cogniverse_agents.search_agent:SearchAgent": SEARCH,
    "cogniverse_agents.image_search_agent:ImageSearchAgent": IMAGE_SEARCH,
    "cogniverse_agents.audio_analysis_agent:AudioAnalysisAgent": AUDIO_SEARCH,
    "cogniverse_agents.document_agent:DocumentAgent": DOCUMENT_SEARCH,
    "cogniverse_agents.detailed_report_agent:DetailedReportAgent": DETAILED_REPORT,
    "cogniverse_agents.summarizer_agent:SummarizerAgent": SUMMARY,
    "cogniverse_agents.text_analysis_agent:TextAnalysisAgent": TEXT_ANALYSIS,
    "cogniverse_agents.deep_research_agent:DeepResearchAgent": DEEP_RESEARCH,
    "cogniverse_agents.coding_agent:CodingAgent": CODING,
}
# The runners a request the gateway routed is not run by.
DISPATCH_ONLY_RUNNERS = frozenset({GATEWAY, DEEP_RESEARCH, GENERIC})
# The runners whose runs report progress as workflow tasks.
WORKFLOW_RUNNERS = frozenset({DEEP_RESEARCH})


def agent_runner(agent_name: str) -> Optional[str]:
    """The runner of the class this runtime runs ``agent_name`` with; None
    when it holds no class for the name."""
    class_path = registered_class(agent_name)
    if class_path is None:
        return None
    return RUNNER_OF_CLASS.get(class_path, GENERIC)


@dataclasses.dataclass
class WorkflowRun:
    """One workflow run reported on the shared task event store.

    ``result`` and ``summary`` become its completion event; ``error`` names
    the failure a streamed run reported as an event instead of raising.
    """

    queue: RedisTaskEventQueue
    result: Dict[str, Any] = dataclasses.field(default_factory=dict)
    summary: Optional[str] = None
    error: Optional[str] = None

    @property
    def workflow_id(self) -> str:
        return self.queue.task_id


def cancelled_workflow_envelope(agent_name: str, cancelled: TaskCancelled) -> Dict:
    """The dispatch result of a workflow that stopped at a cancellation."""
    return {
        "status": "cancelled",
        "agent": agent_name,
        "workflow_id": cancelled.task_id,
        "message": (
            f"Workflow {cancelled.task_id} was cancelled: "
            f"{cancelled.reason or 'no reason given'}"
        ),
    }


async def _end_workflow_quietly(queue: RedisTaskEventQueue, event) -> None:
    """Write a failed or cancelled workflow's terminal event; a store that
    cannot take it is logged, so the run's own outcome still propagates."""
    try:
        await asyncio.shield(queue.finish(event))
    except Exception as exc:
        logger.error(
            "Workflow %s ended without its terminal event: %s (cause: %r)",
            queue.task_id,
            exc,
            exc.__cause__,
        )


class ConversationMemoryUnavailable(RuntimeError):
    """No conversation memory is configured for the tenant."""


def _adapter_ref(adapter: Any) -> Tuple[str, str]:
    """A registered adapter as the router service names it: ``(id, uri)``."""
    return (
        adapter.adapter_id,
        adapter.adapter_uri or f"file://{adapter.adapter_path}",
    )


def _still_saving(unsettled: List[int]) -> str:
    return (
        f"{len(unsettled)} earlier turn(s) still saving after "
        f"{CONVERSATION_SAVE_TIMEOUT_S:.0f}s"
    )


@dataclasses.dataclass(frozen=True)
class ConversationHistory:
    """A context's prior turns and the outcome of the read that produced them.

    ``state`` separates "this context has no prior turns" from "the store did
    not answer" and from "earlier turns were still being saved", so an answer
    written without the context it should have had is never presented as one
    written with it.
    """

    turns: List[Dict[str, str]]
    state: str = CONVERSATION_HISTORY_LOADED
    reason: Optional[str] = None

    def envelope(self) -> Dict[str, Any]:
        """The ``conversation`` block a server-managed turn's envelope carries."""
        return {
            "state": self.state,
            "turn_count": len(self.turns),
            "reason": self.reason,
        }


# The runners that reach Vespa (retrieval, code context). Every runner
# reaches the LM.
_VESPA_REACHING_RUNNERS = frozenset(
    {SEARCH, IMAGE_SEARCH, AUDIO_SEARCH, DOCUMENT_SEARCH, DEEP_RESEARCH, CODING}
)

# Resolved (agent, deps, input) classes for generic A2A dispatch, keyed by the
# ``module:Class`` path. Bounded by the fixed AGENT_CLASSES set — each dispatch
# would otherwise re-scan dir(module) twice for the convention-named Deps/Input
# classes. Keyed on the class path (not the bare agent_name) so a re-registered
# mapping resolves to the new module instead of a stale entry.
_GENERIC_AGENT_CLASSES: Dict[str, tuple] = {}


def _declared_generic_classes(agent_cls: Any) -> Tuple[Any, Any]:
    """The (input, deps) classes ``agent_cls`` parameterises ``AgentBase`` with.

    ``AgentBase[InputT, OutputT, DepsT]`` records the concrete arguments on
    ``__orig_bases__``, so an agent that declares them says exactly which
    input it processes. Walks the MRO so a subclass of an already-bound agent
    inherits its parameters. ``(None, None)`` when nothing on the MRO binds
    all three to concrete ``AgentInput``/``AgentDeps`` subclasses.
    """
    if not isinstance(agent_cls, type):
        return None, None
    for klass in agent_cls.__mro__:
        for base in getattr(klass, "__orig_bases__", ()):
            args = get_args(base)
            if len(args) != 3:
                continue
            input_cls, _output_cls, deps_cls = args
            if (
                isinstance(input_cls, type)
                and issubclass(input_cls, AgentInput)
                and isinstance(deps_cls, type)
                and issubclass(deps_cls, AgentDeps)
            ):
                return input_cls, deps_cls
    return None, None


def _scan_module_for_generic_classes(module: Any, class_name: str) -> tuple:
    """Resolve the (agent, deps, input) classes for ``class_name`` in ``module``.

    The agent's own ``AgentBase`` type parameters decide, so two agents
    sharing a module each dispatch on the input they declared. An agent that
    parameterises nothing falls back to the module's naming convention: the
    class named ``<stem>Deps``/``<stem>Input`` for the agent's name stem,
    else the module attribute whose name ends with ``Deps``/``Input``
    (excluding the shared ``AgentDeps``/``AgentInput`` bases). Either may be
    None if absent.
    """
    agent_cls = getattr(module, class_name)
    declared_input, declared_deps = _declared_generic_classes(agent_cls)

    stem = class_name.removesuffix("Agent")

    def resolve(suffix: str):
        preferred = getattr(module, f"{stem}{suffix}", None)
        if isinstance(preferred, type):
            return preferred
        for attr_name in dir(module):
            attr = getattr(module, attr_name)
            if (
                isinstance(attr, type)
                and attr_name.endswith(suffix)
                and attr_name != f"Agent{suffix}"
            ):
                return attr
        return None

    deps_cls = declared_deps or resolve("Deps")
    input_cls = declared_input or resolve("Input")

    return agent_cls, deps_cls, input_cls


def _resolve_generic_agent_classes(
    class_path: str, module: Any, class_name: str
) -> tuple:
    """Return the memoized (agent, deps, input) classes for ``class_path``,
    scanning the module once on the first request for that path."""
    cached = _GENERIC_AGENT_CLASSES.get(class_path)
    if cached is not None:
        return cached
    resolved = _scan_module_for_generic_classes(module, class_name)
    _GENERIC_AGENT_CLASSES[class_path] = resolved
    return resolved


@dataclasses.dataclass
class _GatewayAgentEntry:
    """A cached per-tenant GatewayAgent with its artifact-load stamp.

    One cache slot keeps the agent and its reload stamp moving together —
    an agent can never outlive or lose its stamp.
    """

    agent: Any
    loaded_at: float


def _new_gateway_agent_cache() -> TenantLRUCache["_GatewayAgentEntry"]:
    return register_tenant_cache(TenantLRUCache(capacity=GATEWAY_AGENT_CACHE_CAPACITY))


@dataclasses.dataclass
class _GenericAgentEntry:
    """A cached generic A2A agent with its artifact-load stamp.

    ``loaded_at`` is mutated in place on a TTL reload (stamp-before-await), so
    the entry must stay mutable — the same agent instance keeps serving while
    only its artifact is refreshed.
    """

    agent: Any
    loaded_at: float


def _new_generic_agent_cache() -> "TenantLRUCache[Dict[str, _GenericAgentEntry]]":
    return register_tenant_cache(TenantLRUCache(capacity=GENERIC_AGENT_CACHE_CAPACITY))


def _new_search_agent_cache() -> "TenantLRUCache[Dict[str, Any]]":
    return register_tenant_cache(TenantLRUCache(capacity=SEARCH_AGENT_CACHE_CAPACITY))


@dataclasses.dataclass(frozen=True)
class _RailChainsEntry:
    """A tenant's compiled (input, output) rail chains; ``None`` when the
    tenant's config enables no rails."""

    chains: Optional[tuple]


def _new_rail_chains_cache() -> "TenantLRUCache[_RailChainsEntry]":
    return register_tenant_cache(TenantLRUCache(capacity=RAIL_CHAINS_CACHE_CAPACITY))


async def _shared_agent_build(inflight, key, build):
    """Own a cold build independently of the requests waiting for it."""
    task = inflight.get(key)
    if task is None:

        async def run():
            try:
                return await build()
            finally:
                inflight.pop(key, None)

        task = asyncio.create_task(run())
        task.add_done_callback(_retrieve_build_exception)
        inflight[key] = task
    return await asyncio.shield(task)


def _retrieve_build_exception(task: "asyncio.Task[Any]") -> None:
    """Retrieve failures even when every request has disconnected."""
    if not task.cancelled():
        task.exception()


def typed_input_from_context(input_cls, *, query, tenant_id, context, **overrides):
    """Build an agent's declared input model from dispatch context.

    Every context key that names a declared input field flows through (None
    values are treated as absent so model defaults apply); ``profiles`` also
    fills a declared ``available_profiles`` field. Dispatch-owned values —
    ``query``, ``tenant_id``, and explicit overrides such as resolved
    ``search_results`` — always win over context copies.
    """
    ctx = dict(context or {})
    kwargs = {
        k: v for k, v in ctx.items() if k in input_cls.model_fields and v is not None
    }
    if (
        "available_profiles" in input_cls.model_fields
        and ctx.get("profiles") is not None
    ):
        kwargs.setdefault("available_profiles", ctx["profiles"])
    if "query" in input_cls.model_fields:
        kwargs["query"] = query
    if "tenant_id" in input_cls.model_fields:
        kwargs["tenant_id"] = tenant_id
    else:
        kwargs.pop("tenant_id", None)
    kwargs.update(overrides)
    return input_cls.model_validate(kwargs)


# A hit's source identity field names its content type; the first key a
# schema's metadata carries wins. A wiki page is the only schema with a
# page_type.
_HIT_CONTENT_TYPES = (
    ("video_id", "video"),
    ("audio_id", "audio"),
    ("code_id", "code"),
    ("image_id", "image"),
    ("document_id", "document"),
    ("page_type", "wiki"),
)
# The document, audio and image agents' results hold their own fields at the
# top level. Every search result has a ``document_id`` there, so a document
# agent's is known by its ``document_type``.
_AGENT_HIT_CONTENT_TYPES = (
    ("audio_id", "audio"),
    ("image_id", "image"),
    ("document_type", "document"),
)
_HIT_TITLE_KEYS = ("video_title", "document_title", "audio_title", "image_title")
_HIT_CONTENT_KEYS = HIT_TEXT_FIELDS


def _hit_title(metadata: Dict[str, Any]) -> Optional[str]:
    for key in _HIT_TITLE_KEYS:
        if metadata.get(key):
            return metadata[key]
    file_path = metadata.get("file_path")
    if file_path:
        chunk_name = metadata.get("chunk_name")
        return f"{file_path}:{chunk_name}" if chunk_name else file_path
    return None


def _flatten_search_hit(hit: Dict[str, Any]) -> Dict[str, Any]:
    """Lift a ``SearchResult``/gateway-shaped hit's ``metadata`` to the top level
    so the answer agents' text helpers see the retrieved content.

    ``_format_public_result`` nests a hit's schema fields under ``metadata``,
    but the report/summary content builders read ``title``, ``content_type``
    and ``description`` / ``text_content`` at the top level and would
    otherwise render every source as "Unknown" with no content. The title is
    the schema's own title field (a code chunk's ``file_path:chunk_name``, a
    wiki page's ``title``), the content type comes from the source identity
    field, the schema's or the document, audio or image agent's own, and the
    content is every text field the hit carries — a video frame's description
    and its transcript, a document window's text, an audio transcript, a code
    chunk's source, a wiki page's content — joined by newlines, else the text
    its agent replied with. Keeps the nested ``metadata`` untouched (keyframe
    resolution reads it) and never lets a top-level field be shadowed by
    metadata.
    """
    metadata = hit.get("metadata")
    if not isinstance(metadata, dict):
        return hit
    flat: Dict[str, Any] = {**metadata, **hit}
    if not flat.get("title"):
        title = _hit_title(metadata)
        if title:
            flat["title"] = title
    content_type = next(
        (
            kind
            for fields, kinds in (
                (metadata, _HIT_CONTENT_TYPES),
                (hit, _AGENT_HIT_CONTENT_TYPES),
            )
            for key, kind in kinds
            if fields.get(key)
        ),
        None,
    )
    if content_type:
        flat.setdefault("content_type", content_type)
    text = "\n".join(
        str(metadata[key]) for key in _HIT_CONTENT_KEYS if metadata.get(key)
    ) or next((str(hit[key]) for key in _FOUND_TEXT_KEYS if hit.get(key)), "")
    if text:
        flat.setdefault("description", text)
        flat.setdefault("text_content", text)
    return flat


# Named states an answer agent's envelope reports under "grounding", so a
# caller can tell "this tenant serves nothing to search" from "these profiles
# were searched and matched nothing". A failed search dependency is not a
# state: it raises AnswerGroundingUnavailable and the turn fails.
GROUNDING_THREADED = "threaded_results"
GROUNDING_SEARCHED = "searched_servable_profiles"
GROUNDING_SEARCHED_DEGRADED = "searched_servable_profiles_degraded"
GROUNDING_NO_PROFILE_FOR_MODALITY = "no_servable_profile_for_modality"
GROUNDING_TENANT_DEFAULT_PROFILE = "tenant_default_profile"
GROUNDING_NO_SERVABLE_PROFILE = "no_servable_profile"
GROUNDING_NO_DEPLOYED_SCHEMA_FOR_PROFILE = "no_deployed_schema_for_profile"


class AnswerGroundingUnavailable(RuntimeError):
    """The retrieval an answer agent needs could not be performed.

    Summaries and reports are written from retrieved content; with none, the
    agent would narrate the query back. The turn fails instead of returning a
    fabricated answer as a success. Distinct from a tenant that serves nothing
    to search, which is a definite empty result and answers normally.
    """

    def __init__(self, tenant_id: str, reason: str, profiles: Tuple[str, ...] = ()):
        named = ", ".join(profiles) if profiles else "no resolved profile"
        super().__init__(
            f"Answer grounding for tenant {tenant_id} over {named} is "
            f"unavailable: {reason}"
        )
        self.tenant_id = tenant_id
        self.reason = reason
        self.profiles = profiles


# What a code definition is read back with.
CODE_DEFINITION_FIELDS = (
    "file_path",
    "chunk_name",
    "line_start",
    "chunk_index",
    "chunk_count",
    "chunk_start",
    "source_code",
)
# Rows a lookup reads: of all its names in the found files, and of one name in
# the tenant's code. Names match by word, best first; the exact ones are kept.
CODE_DEFINITION_FILE_ROWS = 200
CODE_DEFINITION_ROWS = 20


def whole_definitions(
    names: Sequence[str], rows: Sequence[Dict[str, Any]]
) -> Dict[str, List[Dict[str, Any]]]:
    """Each name's definitions from the indexed windows in ``rows``, joined; one
    with a window missing is left out."""
    windows: Dict[tuple, Dict[int, Dict[str, Any]]] = {}
    for row in rows:
        if row["chunk_name"] in names:
            key = (row["chunk_name"], row["file_path"], row["line_start"])
            windows.setdefault(key, {})[row["chunk_index"]] = row
    found: Dict[str, List[Dict[str, Any]]] = {name: [] for name in names}
    for (name, file_path, line_start), parts in windows.items():
        ordered = [parts[index] for index in sorted(parts)]
        if len(ordered) != ordered[0]["chunk_count"]:
            continue
        source = ""
        for part in ordered:
            source = source[: part["chunk_start"]] + part["source_code"]
        found[name].append(
            {
                "file_path": file_path,
                "chunk_name": name,
                "line_start": line_start,
                "source_code": source,
            }
        )
    return found


class CodeContextUnavailable(RuntimeError):
    """The coding agent's code-context search failed.

    A tenant without a deployed code schema has no indexed code and gets no
    context; any other failure fails the coding turn rather than letting it
    plan as if the tenant had no code.
    """

    def __init__(self, tenant_id: str, profile: Optional[str], cause: BaseException):
        """``profile`` is None when reading the tenant's config failed."""
        over = f" over profile {profile}" if profile else ""
        super().__init__(
            f"Code context for tenant {tenant_id}{over} is unavailable: "
            f"{type(cause).__name__}: {cause}"
        )
        self.tenant_id = tenant_id
        self.profile = profile


class NothingToSearch(Exception):
    """An answer turn that ends before its agent is built.

    Raised while a stream is being set up for a tenant with nothing to search,
    so the stream ends on ``reply``, the same envelope the non-streamed
    dispatch returns, without an LM call. Not a failure.
    """

    def __init__(self, reply: Dict[str, Any]):
        super().__init__(reply["message"])
        self.reply = reply


# Wall-clock ceiling on an answer agent's grounding search, read from the
# shipped config so a leg that never answers cannot hold the answer open.
GROUNDING_SEARCH_TIMEOUT_KEY = "answer_grounding_search_timeout_seconds"

# Seconds of that ceiling held back for the retrieval itself. The grounding
# budget covers one LM round trip (the query rewrite) plus the search it feeds;
# the rewrite gets the budget less this reserve, so a rewrite that never answers
# degrades to the original query with time left to search. Measured on one host
# against real Vespa and the served PyLate sidecar: the search alone runs
# 0.04-0.13s over one to three profiles, 0.26s cold.
GROUNDING_SEARCH_RESERVE_S = 2.0


def dispatched_query_rewrite_budget_s(search_budget_s: float) -> float:
    """The rewrite bound a dispatched search gets out of its search budget:
    the measured rewrite budget, never more than what the budget leaves after
    the retrieval reserve."""
    from cogniverse_agents.search_agent import QUERY_REWRITE_BUDGET_S

    return min(
        QUERY_REWRITE_BUDGET_S,
        max(search_budget_s - GROUNDING_SEARCH_RESERVE_S, 0.0),
    )


# Wiki hits a gateway reply routed to another source carries under "wiki".
WIKI_BESIDE_TOP_K = 3

# Hits taken from a source searched only because the router sent what an
# answer is missing to it.
MISSING_SOURCE_TOP_K = 3

# What a wiki search beside the routed one, or planned for an answer, is held
# to: the pages saved on purpose, the only wiki pages an answer may cite.
CITABLE_WIKI_FILTERS = {"origin": WIKI_ORIGIN_SAVED}

# How much of an LM response the dispatcher logs when the adapter could not
# turn it into the signature's outputs.
GENERATION_FAILURE_LOGGED_CHARS = 500
# How much of a query names a request without an id in that failure.
GENERATION_FAILURE_QUERY_CHARS = 80


# Seconds the plan of a request's further searches may take.
SEARCH_PLAN_BUDGET_S = 30.0

# Seconds from its start a planned request gives the agents the router named
# for a step. A messaging caller waits 120 s for the whole reply
# (``RuntimeClient.dispatch_timeout``) and gets nothing from a request that
# takes longer; what follows the steps took 0.1 to 0.8 s in the served
# requests of 2026-12-27, and 20 s are kept for it.
PLANNED_STEPS_BUDGET_S = 100.0

# Reciprocal rank fusion constant for the searches one reply is made of.
PLANNED_FUSION_K = 60

_HIT_ID_KEYS = ("document_id", "id", "image_id", "audio_id")


# Where a hit carries the text the planner reads, in the order it is read: a
# flattened search hit's or an image's description, a document's preview, an
# audio transcript.
_FOUND_TEXT_KEYS = ("description", "content_preview", "transcript")


# The fallbacks a gateway request records (``request_degradation``) when its
# further searches could not be planned or its answer could not be written;
# the reply stands on the hits it has.
SEARCH_PLAN_UNAVAILABLE = "search_plan_unavailable"
WRITTEN_ANSWER_UNAVAILABLE = "written_answer_unavailable"
DETAILED_REPORT_UNAVAILABLE = "detailed_report_unavailable"
PLANNED_STEP_UNAVAILABLE = "planned_step_unavailable"
# The tenant's routing configuration names, for a route, an agent that does
# not serve it; the route went to the agent the registry chose.
ROUTE_AGENT_UNAVAILABLE = "route_agent_unavailable"
# The tenant's routing configuration names, to plan or to write, an agent
# that cannot; the registry's choice did it.
CAPABILITY_AGENT_UNAVAILABLE = "capability_agent_unavailable"
# Deep synthesis asked for could not run, or ended without a submitted answer.
DEEP_SYNTHESIS_UNAVAILABLE = "deep_synthesis_unavailable"
DEEP_SYNTHESIS_NOT_SUBMITTED = "deep_synthesis_not_submitted"

# The ``synthesis_depth`` a request asks deep synthesis with, the step a
# workflow record names it by, and what its block says when it ended without
# a submitted answer.
DEEP_SYNTHESIS_DEPTH = "deep"
DEEP_SYNTHESIS_STEP = "deep_synthesis"
DEEP_SYNTHESIS_NOT_SUBMITTED_MESSAGE = "Deep synthesis ended without a submitted answer"
# The steps of a planned request that are no agent of the configuration's
# ``agents`` block.
PLANNED_SEARCH_IN_PROCESS_STEPS = frozenset({DEEP_SYNTHESIS_STEP})
# Why a planned request has no plan, and no written answer, when no agent is
# registered for it.
NO_PLANNER_REASON = (
    f"no registered agent plans searches (capability '{SEARCH_PLAN_CAPABILITY}')"
)
NO_WRITER_REASON = (
    f"no registered agent writes the answer (capability '{CITED_ANSWER_CAPABILITY}')"
)


class NoPlannerRegisteredError(LookupError):
    """No registered agent plans a request's searches."""

    def __init__(self) -> None:
        super().__init__(NO_PLANNER_REASON)


async def _nothing_remembered() -> str:
    """The past outcomes a request with no planner recalls."""
    return ""


def wants_deep_synthesis(context: Mapping[str, Any]) -> bool:
    """Whether a request asks for deep synthesis: ``synthesis_depth`` is
    ``deep`` in its ``gateway_context``, or in the context itself."""
    nested = context.get("gateway_context")
    depth = (
        nested.get("synthesis_depth") if isinstance(nested, Mapping) else None
    ) or context.get("synthesis_depth")
    return depth == DEEP_SYNTHESIS_DEPTH


# What the dispatch of a planned step carries: the request as the agent's
# query and as its task, the tenant, the session, and the found items as hits,
# as documents and as text.
PLANNED_STEP_INPUT_KEYS = frozenset(
    {
        "query",
        "task",
        "tenant_id",
        "session_id",
        "search_results",
        "documents",
        "text",
    }
)


# The inputs of a planned step that hold what the request found.
PLANNED_STEP_HIT_KEYS = frozenset({"search_results", "documents", "text"})


def _step_input_model(class_path: str) -> Optional[type]:
    """The input model beside the agent class at ``class_path``, or None."""
    import importlib

    module_path, class_name = class_path.split(":")
    _, _, input_cls = _resolve_generic_agent_classes(
        class_path, importlib.import_module(module_path), class_name
    )
    return input_cls


def step_reads_hits(agent_name: str) -> bool:
    """Whether a planned step of ``agent_name`` works on what the request
    found: its input model declares one of ``PLANNED_STEP_HIT_KEYS``, or it
    has no class or model here to tell."""
    from cogniverse_runtime.config_loader import ConfigLoader

    class_path = ConfigLoader.AGENT_CLASSES.get(agent_name)
    input_cls = _step_input_model(class_path) if class_path else None
    return input_cls is None or bool(
        PLANNED_STEP_HIT_KEYS & set(input_cls.model_fields)
    )


def step_can_fill(agent_name: str) -> bool:
    """Whether a planned step can give ``agent_name`` every input it
    requires: the agent has a class to run, and each required field of the
    input model beside that class, when it has one, is among
    ``PLANNED_STEP_INPUT_KEYS``."""
    from cogniverse_runtime.config_loader import ConfigLoader

    class_path = ConfigLoader.AGENT_CLASSES.get(agent_name)
    if not class_path:
        return False
    input_cls = _step_input_model(class_path)
    return input_cls is None or all(
        name in PLANNED_STEP_INPUT_KEYS
        for name, field in input_cls.model_fields.items()
        if field.is_required()
    )


# Set in the context of every dispatch made as a step of a request that is
# already running, so the receiver knows the dispatch is part of that request
# and not an interaction of its own.
ORCHESTRATION_STEP_CONTEXT_KEY = "orchestration_step"


def step_context(tenant_id: str, session_id: Optional[str] = None) -> Dict[str, Any]:
    """The context of a dispatch made as a step of a running request. A step
    of a request that does not learn does not either."""
    from cogniverse_agents.memory_aware_mixin import (
        LEARN_CONTEXT_KEY,
        request_learns,
    )

    context: Dict[str, Any] = {
        "tenant_id": tenant_id,
        ORCHESTRATION_STEP_CONTEXT_KEY: True,
    }
    if not request_learns():
        context[LEARN_CONTEXT_KEY] = False
    if session_id:
        context["session_id"] = session_id
    return context


def evidence_lines(hits: List[Dict[str, Any]]) -> List[str]:
    """``hits`` as text an agent reads, in order: ``[<source>] <title>:
    <text>`` for each."""
    return [f"[{item.source}] {item.title}: {item.text}" for item in found_items(hits)]


@dataclasses.dataclass(frozen=True)
class TenantRoutes:
    """Which registered agent serves each route for one tenant: the one its
    routing configuration names for the route (``route_agents``) when that
    agent serves it, else the registry's choice
    (``AgentRegistry.agent_serving``), among the agents the configuration
    does not disable."""

    tenant_id: str
    registry: AgentRegistry
    preferred: Mapping[str, str]
    disabled: FrozenSet[str]
    # The agent the tenant's routing configuration names for a capability
    # (``capability_agents``), and the addresses this runtime is served at.
    capable: Mapping[str, str] = dataclasses.field(default_factory=dict)
    runtime: FrozenSet[Tuple[str, int]] = frozenset()

    def agent(self, source: str, form: str = "raw_results") -> str:
        """The agent ``form`` for ``source`` is routed to. A preferred agent
        that does not serve the route is logged and recorded once on the
        request as degraded (``ROUTE_AGENT_UNAVAILABLE``).

        Raises:
            NoAgentServesRouteError: no agent serves the route.
        """
        choice = self.registry.agent_serving(
            source,
            form,
            preferred=self.preferred.get(route_key(source, form)),
            disabled=self.disabled,
        )
        if choice.unavailable is not None:
            detail = (
                f"{choice.unavailable} does not serve {route_key(source, form)}; "
                f"routed to {choice.agent}"
            )
            if record_degradation_once(ROUTE_AGENT_UNAVAILABLE, detail):
                logger.warning(
                    "Route preference of tenant %s not served: %s",
                    self.tenant_id,
                    detail,
                )
        return choice.agent

    def agent_of_form(self, form: str) -> str:
        """The agent ``form`` goes to when what it is made from is of no one
        source, so no route of the tenant's names it: the registry's agent
        for the form's capability (``AgentRegistry.agent_declaring``), among
        the agents the configuration does not disable.

        Raises:
            NoAgentServesFormError: no agent writes the form.
        """
        agent = self.registry.agent_declaring(
            CAPABILITY_OF_FORM[form], disabled=self.disabled
        )
        if agent is None:
            raise NoAgentServesFormError(form)
        return agent.name

    def declaring(self, capability: str, agent_cls: type) -> Optional[AgentEndpoint]:
        """The registered agent that does what ``capability`` names for the
        tenant; None when there is none.

        Of the agents that declare it, are not disabled and either run here
        with ``agent_cls`` (``runs_here``) or are served by another process:
        the one the tenant's routing configuration names
        (``capability_agents``), else the registry's choice
        (``AgentRegistry.agent_declaring``). A named agent that is not among
        them is logged and recorded once on the request as degraded
        (``CAPABILITY_AGENT_UNAVAILABLE``)."""
        named = self.capable.get(capability)
        agent = self.registry.agent_declaring(
            capability,
            preferred=named,
            disabled=self.disabled,
            eligible=lambda agent: (
                runs_here(agent, agent_cls) or served_elsewhere(agent, self.runtime)
            ),
        )
        if named and agent is not None and agent.name != named:
            detail = f"{named} does not do {capability}; {agent.name} does it"
            if record_degradation_once(CAPABILITY_AGENT_UNAVAILABLE, detail):
                logger.warning(
                    "Capability preference of tenant %s not served: %s",
                    self.tenant_id,
                    detail,
                )
        return agent


def runs_here(agent: AgentEndpoint, agent_cls: type) -> bool:
    """Whether this runtime runs ``agent`` with ``agent_cls``."""
    return (
        registered_class(agent.name) == f"{agent_cls.__module__}:{agent_cls.__name__}"
    )


@dataclasses.dataclass
class PlannedRun:
    """What one planned request ran, for its workflow record
    (``AgentDispatcher.record_planned_run``): each step's agent, seconds and
    whether it completed, in the order the steps ended, and each search with
    what it found. ``stepping`` holds the agents still taking a step for it.
    ``pattern`` is ``PLANNED_SEARCH_PATTERN`` once a planner took a step or
    what an answer was missing was searched for."""

    planned: bool
    pattern: str = TYPED_SEARCH_PATTERN
    started: float = dataclasses.field(default_factory=time.monotonic)
    started_ns: int = dataclasses.field(default_factory=time.time_ns)
    steps: List[Tuple[str, float, bool]] = dataclasses.field(default_factory=list)
    searches: List[Dict[str, Any]] = dataclasses.field(default_factory=list)
    stepping: Dict[str, "asyncio.Task[Dict[str, Any]]"] = dataclasses.field(
        default_factory=dict
    )

    async def stop_stepping(self) -> None:
        """Cancel every agent step that has not ended and wait for it."""
        for task in self.stepping.values():
            task.cancel()
        await asyncio.gather(*self.stepping.values(), return_exceptions=True)

    def searches_further(self) -> None:
        """A planner is asked, or what an answer is missing is searched for."""
        self.planned = True
        self.pattern = PLANNED_SEARCH_PATTERN

    def step(self, agent: str, since: float, completed: bool) -> None:
        """One step of ``agent`` that began at ``since`` (``time.monotonic()``)."""
        self.steps.append((agent, time.monotonic() - since, completed))

    def searched(
        self,
        source: str,
        query: str,
        reply: Mapping[str, Any],
        since: float,
        agent: str,
    ) -> None:
        """One search of ``source`` by ``agent`` and what it found; a reply
        that names why it ``degraded`` did not complete."""
        degraded = "degraded" in reply
        self.step(agent, since, not degraded)
        self.searches.append(
            {
                "query": query,
                "source": source,
                **(
                    {"degraded": reply["degraded"]}
                    if degraded
                    else {"results_count": len(reply["results"])}
                ),
            }
        )


def search_beside_degraded_reason(source: str, timed_out: bool) -> str:
    """The fallback a search of ``source`` beside the routed one records when
    it overran its budget or failed: ``<source>_search_timed_out`` or
    ``<source>_search_failed``."""
    return f"{source}_search_{'timed_out' if timed_out else 'failed'}"


def past_request_budget_reason() -> str:
    """Why a step of a planned request was not waited for any longer."""
    return f"no answer within the request's {PLANNED_STEPS_BUDGET_S:g} s"


def plan_failure_reason(exc: BaseException) -> str:
    """Why a request's further searches were not planned, as its reply names
    it: no agent is registered to plan (``NO_PLANNER_REASON``), a planner
    another process serves gave no usable plan (its name, its address and
    why), the planner answered outside its schema, it did not answer within
    ``SEARCH_PLAN_BUDGET_S``, or the failure's own type and message."""
    from dspy.utils.exceptions import AdapterParseError

    if isinstance(exc, NoPlannerRegisteredError):
        return NO_PLANNER_REASON
    if isinstance(exc, RegisteredAgentCallError):
        return str(exc)
    if isinstance(exc, AdapterParseError):
        return "the planner answered outside its schema"
    if isinstance(exc, TimeoutError):
        return f"no plan within {SEARCH_PLAN_BUDGET_S:g} s"
    return f"{type(exc).__name__}: {exc}"


def answer_failure_reason(exc: BaseException) -> str:
    """Why a request's answer was not written, as its reply names it: a
    writer another process serves gave no usable answer (its name, its
    address and why), the writer answered outside its schema, a sentence
    cited nothing or an item it was not given, it did not answer within
    ``CITED_ANSWER_BUDGET_S``, or the failure's own type and message."""
    from dspy.utils.exceptions import AdapterParseError

    from cogniverse_agents.cited_answer_agent import UncitedAnswerError

    if isinstance(exc, RegisteredAgentCallError):
        return str(exc)
    if isinstance(exc, AdapterParseError):
        return "the writer answered outside its schema"
    if isinstance(exc, UncitedAnswerError):
        return f"the answer was not cited: {exc}"
    if isinstance(exc, TimeoutError):
        return past_budget_reason(CITED_ANSWER_BUDGET_S)
    return f"{type(exc).__name__}: {exc}"


def found_items(hits: List[Dict[str, Any]]) -> List[Any]:
    """``hits`` as the planner and the answer writer read them, in order:
    each one's source, title and text."""
    from cogniverse_agents.search_plan_agent import FoundItem

    return [
        FoundItem(
            source=str(hit.get("source") or ""),
            title=str(_flatten_search_hit(hit).get("title") or ""),
            text=_found_text(hit),
            passages=list(hit.get("passages") or []),
        )
        for hit in hits
    ]


def _found_text(hit: Dict[str, Any]) -> str:
    flat = _flatten_search_hit(hit)
    return next((str(flat[key]) for key in _FOUND_TEXT_KEYS if flat.get(key)), "")


def _is_citable(hit: Dict[str, Any]) -> bool:
    flat = _flatten_search_hit(hit)
    if not flat.get("page_type"):
        return True
    return flat["page_type"] != "index" and flat.get("origin") == WIKI_ORIGIN_SAVED


def citable_hits(hits: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """``hits`` an answer may cite, in order: every hit but the wiki index
    and a wiki page holding only replies the dispatcher filed."""
    return [hit for hit in hits if _is_citable(hit)]


def hit_identity(hit: Dict[str, Any]) -> Tuple[Any, Any]:
    """What makes two hits the same item: the source and the id its search
    gives it."""
    return (
        hit.get("source"),
        next((hit[key] for key in _HIT_ID_KEYS if hit.get(key)), None),
    )


def _same_item_key(hit: Dict[str, Any]) -> Tuple[Any, ...]:
    """What tells one hit from another across two lists of hits: its identity
    (``hit_identity``), or its source, title and text when its search gave
    it no id."""
    source, item_id = hit_identity(hit)
    if item_id is not None:
        return (source, item_id)
    return (source, None, _flatten_search_hit(hit).get("title"), _found_text(hit))


def _found_texts(hit: Dict[str, Any]) -> List[str]:
    """Every different text ``hit`` was found at."""
    return list(hit.get("passages") or [_found_text(hit)])


def _sentence_texts(written: Dict[str, Any]) -> List[str]:
    """The sentences of an answer, without what each cites."""
    return [sentence["text"] for sentence in written.get("sentences", ())]


def hits_since_answer(
    read: List[Dict[str, Any]],
    sentences: List[Dict[str, Any]],
    found: List[Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """``(standing, new)`` for an answer whose ``sentences`` cite ``read`` by
    number, once further searches fused with the first ``found``.

    ``standing`` is ``found`` followed by each hit the answer cites that
    ``found`` does not hold, in the order read, so every citation still has
    its hit. ``new`` is what of ``found`` the answer's writer has not read:
    a hit that is not in ``read``, and a hit found at a text ``read`` does
    not have it at, with those texts alone as its ``passages``."""
    held = {_same_item_key(hit) for hit in found}
    cited = sorted({number for sentence in sentences for number in sentence["cites"]})
    standing = [
        *found,
        *(
            read[number - 1]
            for number in cited
            if _same_item_key(read[number - 1]) not in held
        ),
    ]
    texts_read = {_same_item_key(hit): _found_texts(hit) for hit in read}
    new = []
    for hit in found:
        key = _same_item_key(hit)
        if key not in texts_read:
            new.append(hit)
            continue
        unread = [text for text in _found_texts(hit) if text not in texts_read[key]]
        if unread:
            new.append({**hit, "passages": unread})
    return standing, new


def cited_sources(
    hits: List[Dict[str, Any]], numbers: Iterable[int]
) -> List[Dict[str, Any]]:
    """Each of ``hits`` an answer cites by one of ``numbers``, in ascending
    order once: its number, source, id and title."""
    return [
        {
            "n": number,
            "source": hits[number - 1].get("source"),
            "id": hit_identity(hits[number - 1])[1],
            "title": found_items([hits[number - 1]])[0].title,
        }
        for number in sorted(set(numbers))
    ]


def _similarity_scale(hits: List[Dict[str, Any]]) -> Optional[Tuple[str, str]]:
    """The one scale a search's hits carry their similarity to the query on:
    the embedding model and the rank feature that measured it. None when they
    carry none, or on several scales."""
    scales = {
        (hit["similarity"]["model"], hit["similarity"]["measure"])
        for hit in hits
        if hit.get("similarity")
    }
    return scales.pop() if len(scales) == 1 else None


def _placed_similarities(hits: List[Dict[str, Any]]) -> List[float]:
    """What each hit of a measured search is ranked at beside another
    search's: its similarity to the query. A hit with none (a scanned page
    has no text), and a wiki page an answer may not cite, takes that of the
    hit above it, so it never passes it; ahead of every measured hit, that of
    the first one."""
    values = [
        hit["similarity"]["value"] if hit.get("similarity") else None for hit in hits
    ]
    above = next(value for value in values if value is not None)
    placed = []
    for hit, value in zip(hits, values):
        if value is not None and (_is_citable(hit) or value < above):
            above = value
        placed.append(above)
    return placed


def fuse_hits(
    searches: List[Tuple[str, Dict[str, Any]]], top_k: int, citable_only: bool = False
) -> List[Dict[str, Any]]:
    """The hits of several ``(source, search reply)`` pairs as one list, the
    best ``top_k`` first.

    Searches whose hits carry a ``similarity`` to the query on the same scale
    (one embedding model, measured by one rank feature) are one ranking, the
    most similar hit first, equal ones as first met. Every other search is a
    ranking of its own, in the order it returned. An item scores
    ``1 / (PLANNED_FUSION_K + rank)`` in each ranking it is in, ties in the
    order of the rankings, so rankings that share nothing take turns.

    Each hit is tagged with its ``source`` and the ``span_id`` of the search
    that returned it unless it already carries them; an item returned twice,
    by one search or by several, appears once, as first met, with every
    different text it was found at under ``passages``. ``citable_only`` ranks
    only the hits an answer may cite, so the best ``top_k`` are all ones its
    writer reads."""
    hits: Dict[Tuple[Any, Any], Dict[str, Any]] = {}
    texts: Dict[Tuple[Any, Any], List[str]] = {}
    scales = [_similarity_scale(reply["results"]) for _, reply in searches]
    shared = {scale for scale in scales if scale and scales.count(scale) > 1}
    rankings: List[List[Tuple[Any, Any]]] = []
    ranking_of: Dict[Tuple[str, str], List[Tuple[Any, Any]]] = {}
    measured: Dict[Tuple[str, str], Dict[Tuple[Any, Any], float]] = {}
    for (source, reply), scale in zip(searches, scales):
        keys = []
        for hit in reply["results"]:
            tagged = {"source": source, "span_id": reply.get("span_id"), **hit}
            key = hit_identity(tagged)
            if key[1] is None:
                key = (source, id(hit))
            keys.append(key)
            hits.setdefault(key, tagged)
            text = _found_text(tagged)
            if text and text not in texts.setdefault(key, []):
                texts[key].append(text)
        if scale not in shared:
            rankings.append(list(dict.fromkeys(keys)))
            continue
        if scale not in measured:
            measured[scale] = {}
            rankings.append([])
            ranking_of[scale] = rankings[-1]
        for key, value in zip(keys, _placed_similarities(reply["results"])):
            measured[scale][key] = max(value, measured[scale].get(key, value))
    for scale, values in measured.items():
        ranking_of[scale].extend(sorted(values, key=lambda key: -values[key]))

    scores: Dict[Tuple[Any, Any], float] = {}
    for ranking in rankings:
        for rank, key in enumerate(ranking):
            scores[key] = scores.get(key, 0.0) + 1.0 / (PLANNED_FUSION_K + rank)
    ranked = sorted(scores, key=lambda key: -scores[key])
    if citable_only:
        ranked = [key for key in ranked if _is_citable(hits[key])]
    return [
        {**hits[key], "passages": texts[key]}
        if len(texts.get(key, ())) > 1
        else hits[key]
        for key in ranked[:top_k]
    ]


def fuse_hits_beside(
    searches: List[Tuple[str, Dict[str, Any]]],
    sent: List[Tuple[str, Dict[str, Any]]],
    top_k: int,
    citable_only: bool = False,
) -> List[Dict[str, Any]]:
    """The best ``top_k`` hits of ``searches`` (``fuse_hits``) and, beside
    them, every hit of ``sent``, the searches of sources the request had not
    searched: in the order all of them fuse to, so a sent hit can stand
    before a searched one and takes the place of none."""
    stand = fuse_hits(searches, top_k, citable_only)
    if not sent:
        return stand
    kept = {_same_item_key(hit) for hit in stand}
    sources = {source for source, _ in sent}
    together = [*searches, *sent]
    return [
        hit
        for hit in fuse_hits(
            together,
            sum(len(reply["results"]) for _, reply in together),
            citable_only,
        )
        if hit["source"] in sources or _same_item_key(hit) in kept
    ]


@dataclasses.dataclass(frozen=True)
class AnswerGrounding:
    """Hits an answer agent is grounded in, and how they were obtained."""

    hits: List[Dict[str, Any]]
    state: str
    modalities: Tuple[str, ...] = ()
    profiles: Tuple[str, ...] = ()
    degraded_profiles: Tuple[Tuple[str, str], ...] = ()
    degraded_query_rewrite: Optional[str] = None
    undeployed_profiles: Tuple[str, ...] = ()

    @property
    def nothing_to_search(self) -> bool:
        """True when the tenant serves no profile this request could search."""
        return self.state in (
            GROUNDING_NO_PROFILE_FOR_MODALITY,
            GROUNDING_NO_SERVABLE_PROFILE,
            GROUNDING_NO_DEPLOYED_SCHEMA_FOR_PROFILE,
        )

    def envelope(self) -> Dict[str, Any]:
        """The ``grounding`` block an answer envelope carries."""
        return {
            "state": self.state,
            "modalities": list(self.modalities),
            "profiles": list(self.profiles),
            "degraded_profiles": [
                {"profile": profile, "reason": reason}
                for profile, reason in self.degraded_profiles
            ],
            "degraded_query_rewrite": self.degraded_query_rewrite,
            "undeployed_profiles": list(self.undeployed_profiles),
            "result_count": len(self.hits),
        }

    def unanswerable_text(self, tenant_id: str) -> str:
        """The reply for a request with nothing to search."""
        if self.state == GROUNDING_NO_PROFILE_FOR_MODALITY:
            served = "/".join(self.modalities)
            return (
                f"Tenant {tenant_id} serves no {served} content, so there is "
                "nothing to search for this request."
            )
        if self.state == GROUNDING_NO_DEPLOYED_SCHEMA_FOR_PROFILE:
            named = ", ".join(self.undeployed_profiles)
            return (
                f"Tenant {tenant_id} has no deployed search schema for its "
                f"profiles ({named}), so there is nothing to search for this "
                "request."
            )
        return (
            f"Tenant {tenant_id} has no servable search profile, so there is "
            "nothing to search for this request."
        )


@dataclasses.dataclass(frozen=True)
class GroundingCandidates:
    """A tenant's grounding profiles, split by modality and by servability."""

    matching: List[str]
    servable: List[str]
    undeployed_of_modality: List[str]
    undeployed: List[str]


@dataclasses.dataclass(frozen=True)
class GroundingPlan:
    """What an answer's grounding search will read, and why."""

    modalities: Tuple[str, ...]
    profiles: Tuple[str, ...]
    state: str
    undeployed_profiles: Tuple[str, ...] = ()


def audio_search_target(
    backend_config: Dict[str, Any],
    service_urls: Dict[str, str],
    is_deployed: Callable[[str], bool],
) -> Optional[Dict[str, Any]]:
    """The audio profile an audio search runs on, with its schema and the
    service and URL that embed its acoustic field.

    The tenant's only deployed audio profile, else
    ``backend.default_profiles.audio`` among several (``select_type_profile``);
    None when the tenant has deployed no audio profile.
    """
    from cogniverse_foundation.config.utils import select_type_profile

    deployed = {
        name: config
        for name, config in (backend_config.get("profiles") or {}).items()
        if config.get("type") == "audio"
        and is_deployed(config.get("schema_name", name))
    }
    if not deployed:
        return None
    profile = select_type_profile(
        deployed, backend_config.get("default_profiles") or {}, "audio"
    )
    config = deployed[profile]
    service = (config.get("inference_services") or {}).get("acoustic_embedding")
    return {
        "audio_profile": profile,
        "audio_schema": config.get("schema_name", profile),
        "acoustic_service": service,
        "acoustic_endpoint": service_urls.get(service),
    }


def image_search_target(
    backend_config: Dict[str, Any], is_deployed: Callable[[str], bool]
) -> Optional[Dict[str, str]]:
    """The photo profile a photo search runs on, with its schema.

    The tenant's only deployed image profile, else
    ``backend.default_profiles.image`` among several (``select_type_profile``);
    None when the tenant has deployed no image profile.
    """
    from cogniverse_foundation.config.utils import select_type_profile

    deployed = {
        name: config
        for name, config in (backend_config.get("profiles") or {}).items()
        if config.get("type") == "image"
        and is_deployed(config.get("schema_name", name))
    }
    if not deployed:
        return None
    profile = select_type_profile(
        deployed, backend_config.get("default_profiles") or {}, "image"
    )
    return {
        "image_profile": profile,
        "image_schema": deployed[profile].get("schema_name", profile),
    }


def document_search_target(
    backend_config: Dict[str, Any], is_deployed: Callable[[str], bool]
) -> Dict[str, Any]:
    """The page and text profiles a document search reads, and which of their
    base schemas the tenant has deployed.

    The profiles are the tenant's default document profile and those beside
    it (``resolve_default_profiles``): the one whose segmentation renders
    pages is the page profile, the other the text profile. A tenant with no
    document default searches neither.

    Raises:
        ValueError: The defaults name a profile that is not a document profile,
            or two page or two text profiles.
    """
    from cogniverse_agents.document_agent import PAGE_SEGMENTATION
    from cogniverse_foundation.config.utils import resolve_default_profiles

    profiles = backend_config.get("profiles") or {}
    key = "backend.default_profiles.document"
    chosen: Dict[str, List[str]] = {"page": [], "text": []}
    for name in resolve_default_profiles({"backend": backend_config}, "document"):
        config = profiles.get(name)
        if not isinstance(config, dict) or config.get("type") != "document":
            raise ValueError(
                f"{key} names {name!r}, which is not a document profile in "
                "backend.profiles"
            )
        segmentation = ((config.get("strategies") or {}).get("segmentation") or {}).get(
            "class"
        )
        chosen["page" if segmentation == PAGE_SEGMENTATION else "text"].append(name)
    for kind, names in chosen.items():
        if len(names) > 1:
            raise ValueError(
                f"{key} names two {kind} profiles {tuple(names)}; a document "
                "search reads one page profile and one text profile"
            )
    selected = [*chosen["page"], *chosen["text"]]
    schemas = [profiles[name].get("schema_name", name) for name in selected]
    return {
        "visual_profile": chosen["page"][0] if chosen["page"] else None,
        "text_profile": chosen["text"][0] if chosen["text"] else None,
        "deployed_document_schemas": tuple(
            schema for schema in schemas if is_deployed(schema)
        ),
    }


class AgentDispatcher:
    """Routes agent tasks to the correct in-process agent implementation.

    Each dispatch call instantiates a fresh agent (stateless, per-request)
    and executes the task against it.
    """

    def __init__(
        self,
        agent_registry: AgentRegistry,
        config_manager: ConfigManager,
        schema_loader: SchemaLoader,
        sandbox_manager: "SandboxManager | None" = None,
        artifact_manager_factory: Optional["Callable[[str], ArtifactManager]"] = None,
        conversation_ledger: Optional[ConversationLedger] = None,
        task_events: Optional[TaskEventStore] = None,
    ) -> None:
        self._registry = agent_registry
        self._config_manager = config_manager
        self._schema_loader = schema_loader
        self._sandbox_manager = sandbox_manager
        # When None, no canary routing — every request gets active artefacts.
        self._artifact_manager_factory = artifact_manager_factory
        # Test seam: build a ConversationStore for a tenant. None → the real
        # per-tenant Mem0-backed store (built lazily in _build_conversation_store).
        self._conversation_store_factory: Optional[Callable[[str], Any]] = None
        self._query_rewriter = None
        self._gateway_agents: TenantLRUCache[_GatewayAgentEntry] = (
            _new_gateway_agent_cache()
        )
        self._gateway_artifact_ttl_s: float = GATEWAY_ARTIFACT_TTL_S
        # Test seam: the resolver the gateway's index router reads active
        # adapters through. None -> the process-wide resolver.
        self._adapter_resolver: Optional[Any] = None
        self._router_clients: Dict[Tuple[str, str], Any] = {}
        self._router_clients_lock = threading.Lock()
        # Generic A2A agents cached per (tenant, agent_name): the per-tenant
        # value is a dict keyed by agent_name, since a tenant runs several
        # generic agents (entity_extraction, query_enhancement, …).
        self._generic_agents: TenantLRUCache[Dict[str, _GenericAgentEntry]] = (
            _new_generic_agent_cache()
        )
        self._generic_agent_ttl_s: float = GENERIC_AGENT_TTL_S
        # In-flight cold-build guards: a cache miss serializes concurrent
        # first-touches for the same key through one build so N first requests
        # don't each run a full build (schema deploy, mem0 init) and discard
        # N-1. Each maps key -> the owned Task of the build currently running;
        # removed in the build's finally, so the dict only holds active builds.
        self._gateway_build_inflight: Dict[str, "asyncio.Task[Any]"] = {}
        self._generic_build_inflight: Dict[Tuple[str, str], "asyncio.Task[Any]"] = {}
        # _get_search_agent and _get_rail_chains run inside asyncio.to_thread OS
        # threads (not on the loop), so their per-key cold-builds — each a
        # heavyweight SearchAgent init or a Vespa get_config read — are guarded
        # by threading.Locks. An asyncio Future guard (as the agent caches use)
        # would not serialize concurrent thread first-touches.
        self._search_agent_cache: TenantLRUCache[Dict[str, Any]] = (
            _new_search_agent_cache()
        )
        self._search_agent_cache_lock = threading.Lock()
        self._rail_chains_cache: TenantLRUCache[_RailChainsEntry] = (
            _new_rail_chains_cache()
        )
        self._rail_chains_cache_lock = threading.Lock()
        # Which schemas each tenant has deployed, held for the request path.
        self._deployed_schema_names = DeployedSchemaNames(config_manager)
        from cogniverse_agents.deep_synthesis_workflow import DeepSynthesisRateLimiter

        # Each tenant's deep synthesis runs of the last hour, whichever
        # request asked for them.
        self._deep_synthesis_limiter = DeepSynthesisRateLimiter()
        # Strong references to fire-and-forget tasks so CPython does not GC
        # the coroutine before it runs. asyncio.create_task() with the result
        # discarded is documented to allow that — keep the handles, discard
        # them on completion via add_done_callback.
        self._background_tasks: set[asyncio.Task[Any]] = set()
        # Turn order, pending saves and lost turns of server-managed
        # conversations, shared by every process serving them.
        self._conversation_ledger = conversation_ledger
        # Workflow progress and cancellations, shared by every process.
        self._task_events = task_events
        # This process's saves still running, so shutdown can land them.
        self._conversation_saves: set["asyncio.Task[None]"] = set()
        self._registered_agents = RegisteredAgentCalls(self._registered_agent_client)

    def _registered_agent_client(self) -> httpx.AsyncClient:
        """The HTTP client for agents served at their own address: held to
        the ``registered_agents`` egress policy when a sandbox manager is
        wired. Blocking: reads the system config."""
        if self._sandbox_manager is None:
            return httpx.AsyncClient()
        from cogniverse_runtime.sandbox_http import deployed_endpoint_bindings

        return self._sandbox_manager.make_http_client(
            REGISTERED_AGENTS_POLICY,
            endpoint_bindings=deployed_endpoint_bindings(
                self._config_manager.get_system_config()
            ),
        )

    async def close_registered_agent_calls(self) -> None:
        """Close the client for agents served at their own address; a later
        dispatch to one is refused."""
        await self._registered_agents.aclose()

    def _runtime_addresses(self) -> FrozenSet[Tuple[str, int]]:
        """The addresses this runtime is served at (``runtime_addresses``).
        Blocking: config-store read."""
        from cogniverse_runtime.sandbox_http import runtime_addresses

        return runtime_addresses(self._config_manager.get_system_config())

    def _resolve_gliner_url(self) -> Optional[str]:
        """Look up the deployed GLiNER sidecar URL from system config.

        Returns the URL when ``inference.gliner`` is enabled in the
        chart, otherwise None — in which case GatewayAgent falls back
        to in-process loading (which only works when the runtime image
        has the ``torch-local`` extras installed).
        """
        try:
            sys_cfg = self._config_manager.get_system_config()
        except Exception as exc:  # pragma: no cover - defensive
            logger.debug("get_system_config failed for gliner lookup: %s", exc)
            return None
        return (sys_cfg.inference_service_urls or {}).get("gliner")

    async def _reload_entry_artifact(self, entry: Any, ttl: float) -> None:
        """Re-read a cached agent's artifact once its reload interval elapsed.

        Stamps ``loaded_at`` BEFORE the await so concurrent dispatches serve the
        current instance instead of stampeding duplicate reloads. On a transient
        artifact-store failure, keep serving the still-valid cached agent and
        reschedule the reload ``RELOAD_RETRY_COOLDOWN_S`` out (not a full TTL, not
        every request) — a blip on the boundary-crossing request must not 500 it.
        """
        if not hasattr(entry.agent, "_load_artifact"):
            return
        entry.loaded_at = time.monotonic()
        try:
            await asyncio.to_thread(entry.agent._load_artifact)
            if hasattr(entry.agent, "set_router"):
                await asyncio.to_thread(self._refresh_router, entry.agent)
        except Exception as exc:  # noqa: BLE001 — serve cached, retry soon
            entry.loaded_at = time.monotonic() - max(0.0, ttl - RELOAD_RETRY_COOLDOWN_S)
            logger.warning(
                "Artifact reload failed; serving cached agent, retry in ~%.0fs: %s",
                RELOAD_RETRY_COOLDOWN_S,
                exc,
            )

    def _router_client(self, url: str, model: str) -> Any:
        """One router client per (service URL, model), shared by every
        tenant's gateway."""
        from cogniverse_core.common.models.model_loaders import RemoteGliclassClient

        with self._router_clients_lock:
            client = self._router_clients.get((url, model))
            if client is None:
                client = RemoteGliclassClient(url, model)
                self._router_clients[(url, model)] = client
            return client

    def _router_binding(self, tenant_id: str, routing_cfg: Any) -> Optional[Any]:
        """What ``tenant_id``'s gateway routes with: its sources and, when the
        router is on, the router client, which judges whether a query needs
        several steps with ``__system__``'s ``gateway_steps`` adapter and
        whether it asks for an answer with ``__system__``'s ``gateway_wants``
        adapter (its base model for either when none is active) and, with
        the calibrated
        ``gateway_router`` adapter (the tenant's, else ``__system__``'s),
        chooses the source. ``__system__``'s ``gateway_step_agent`` adapter
        names which of the tenant's step agents (``_plan_step_agents``), if
        any, a query asks for; the base model does when none is active or
        the tenant has a step agent, or a description of one, the adapter
        was not trained on (its ``step_agents`` metric). The router
        is off when the tenant turned it off
        or the deployment runs no gliclass service. It does not choose the
        source of a tenant with one source or when neither tenant has a
        calibrated adapter; GLiNER then decides among the tenant's sources.
        None when the tenant serves no source. Blocking: config-store and
        registry reads; a registry that cannot be read raises."""
        from cogniverse_agents.adapter_loader import active_adapter_resolver
        from cogniverse_agents.gateway_agent import RouterBinding, served_sources
        from cogniverse_core.common.router_vocabulary import ROUTER_CRITERIA
        from cogniverse_core.common.tenant_utils import SYSTEM_TENANT_ID
        from cogniverse_foundation.inference_specs import get_inference_service_spec

        sources = served_sources(self._config_manager, tenant_id)
        if not sources:
            return None
        labels = {source: ROUTER_CRITERIA[source] for source in sources}
        if not routing_cfg.router_enabled:
            return RouterBinding(None, labels, None, None, None, None, None)
        url = (
            self._config_manager.get_system_config().inference_service_urls or {}
        ).get("gliclass")
        if not url:
            logger.info("No gliclass inference service; GLiNER routes %s", tenant_id)
            return RouterBinding(None, labels, None, None, None, None, None)
        client = self._router_client(
            url, get_inference_service_spec("gliclass").model_id
        )
        resolver = self._adapter_resolver or active_adapter_resolver()
        steps = resolver.resolve(SYSTEM_TENANT_ID, "gateway_steps")
        wants = resolver.resolve(SYSTEM_TENANT_ID, "gateway_wants")
        step_agents = self._plan_step_agents(tenant_id)
        step = resolver.resolve(SYSTEM_TENANT_ID, "gateway_step_agent")
        if step is not None:
            trained_on = (step.metrics or {}).get("step_agents") or {}
            if not step_agents.items() <= trained_on.items():
                logger.info(
                    "Adapter %s was not trained on every step agent of %s; the "
                    "base model names one",
                    step.adapter_id,
                    tenant_id,
                )
                step = None
        unrouted = RouterBinding(
            client,
            labels,
            None,
            None,
            None,
            _adapter_ref(steps) if steps else None,
            _adapter_ref(wants) if wants else None,
            step_agents,
            _adapter_ref(step) if step else None,
        )
        if len(labels) == 1:
            return unrouted
        adapter = resolver.resolve(tenant_id, "gateway_router") or resolver.resolve(
            SYSTEM_TENANT_ID, "gateway_router"
        )
        thresholds = (
            (adapter.metrics or {}).get("router_thresholds") if adapter else None
        )
        if thresholds is None:
            logger.info(
                "No calibrated gateway_router adapter for %s or %s; GLiNER decides",
                tenant_id,
                SYSTEM_TENANT_ID,
            )
            return unrouted
        return RouterBinding(
            client,
            labels,
            _adapter_ref(adapter),
            thresholds["bind"],
            thresholds["top2_floor"],
            unrouted.steps_adapter,
            unrouted.wants_adapter,
            unrouted.step_agents,
            unrouted.step_adapter,
        )

    def _refresh_router(self, agent: Any) -> None:
        """Re-resolve a cached gateway's router: its tenant's adapter or
        routing config may have changed. Blocking."""
        tenant_id = agent._artifact_tenant_id
        agent.set_router(
            self._router_binding(
                tenant_id, self._config_manager.get_routing_config(tenant_id)
            )
        )

    async def _build_gateway_agent(self, tenant_id: str):
        """Construct a GatewayAgent for ``tenant_id`` with its per-tenant wiring:
        routing-config GLiNER seed, telemetry, and the first artifact read. Cached
        once per tenant by :meth:`_get_or_build_gateway_agent`."""
        from cogniverse_agents.gateway_agent import GatewayAgent, GatewayDeps
        from cogniverse_foundation.telemetry.manager import get_telemetry_manager

        deps = GatewayDeps(gliner_inference_url=self._resolve_gliner_url())
        # Seed GLiNER config from the tenant's routing config (UI-editable base
        # values); the optimization artifact loaded below overrides the
        # fields it tunes, so tuned tenants keep their compiled thresholds.
        routing_cfg = await asyncio.to_thread(
            self._config_manager.get_routing_config, tenant_id
        )
        deps.gliner_model_name = routing_cfg.gliner_model
        deps.gliner_threshold = routing_cfg.gliner_threshold
        deps.gliner_device = routing_cfg.gliner_device
        deps.fast_path_confidence_threshold = routing_cfg.fast_path_confidence_threshold
        agent = GatewayAgent(deps=deps)
        agent.set_routes(
            functools.partial(self._route_agent, tenant_id),
            functools.partial(self._planner_name, tenant_id),
        )
        agent.telemetry_manager = get_telemetry_manager()
        agent._artifact_tenant_id = tenant_id
        await asyncio.to_thread(agent._load_artifact)
        agent.set_router(
            await asyncio.to_thread(self._router_binding, tenant_id, routing_cfg)
        )
        return agent

    async def _get_or_build_gateway_agent(self, tenant_id: str):
        """Return the GatewayAgent for ``tenant_id``, building it once per tenant.

        The gateway's routing thresholds (fast_path_confidence_threshold,
        gliner_threshold) are loaded per tenant from the artifact store into
        ``deps``, so the instance is tenant-specific. A single shared instance
        would bake in whichever tenant constructed it first and serve every
        other tenant that tenant's thresholds. Both the dispatch and the
        streaming path resolve their gateway through here so streaming also
        loads the tenant artifact (and telemetry) instead of running on
        defaults.

        Cache hits re-run ``_load_artifact`` once the reload interval has
        elapsed, so a warm pod starts serving recalibrated thresholds without
        a restart while keeping the artifact read off the per-request path.
        Concurrent first-touches for a cold tenant funnel through a single
        in-flight build so they don't run duplicate GLiNER seeds + reads.
        """
        cache = getattr(self, "_gateway_agents", None)
        if cache is None:
            cache = _new_gateway_agent_cache()
            self._gateway_agents = cache
        entry = cache.get(tenant_id)
        if entry is not None:
            ttl = getattr(self, "_gateway_artifact_ttl_s", GATEWAY_ARTIFACT_TTL_S)
            if time.monotonic() - entry.loaded_at >= ttl:
                await self._reload_entry_artifact(entry, ttl)
            return entry.agent

        inflight = getattr(self, "_gateway_build_inflight", None)
        if inflight is None:
            inflight = {}
            self._gateway_build_inflight = inflight

        async def build():
            agent = await self._build_gateway_agent(tenant_id)
            cache.set(
                tenant_id, _GatewayAgentEntry(agent=agent, loaded_at=time.monotonic())
            )
            return agent

        return await _shared_agent_build(inflight, tenant_id, build)

    async def refresh_due_gateways(self) -> List[str]:
        """Re-read the artifact and router binding of every held gateway
        whose reload interval ends within ``GATEWAY_REFRESH_LEAD_S``, in
        turn. Requests meanwhile are served the values held. A reload that
        fails keeps the held values and is due again after
        ``RELOAD_RETRY_COOLDOWN_S`` (``_reload_entry_artifact``). Returns the
        tenants re-read."""
        cache = getattr(self, "_gateway_agents", None)
        if cache is None:
            return []
        ttl = getattr(self, "_gateway_artifact_ttl_s", GATEWAY_ARTIFACT_TTL_S)
        reread: List[str] = []
        for entry in cache.values():
            if time.monotonic() - entry.loaded_at >= ttl - GATEWAY_REFRESH_LEAD_S:
                await self._reload_entry_artifact(entry, ttl)
                reread.append(entry.agent._artifact_tenant_id)
        return reread

    async def keep_gateways_fresh(
        self, interval_s: float = GATEWAY_REFRESH_INTERVAL_S
    ) -> None:
        """Run ``refresh_due_gateways`` every ``interval_s`` until cancelled,
        so no request waits for a held gateway's reload."""
        while True:
            await asyncio.sleep(interval_s)
            await self.refresh_due_gateways()

    async def prepare_gateways(self, tenant_ids: Sequence[str]) -> List[str]:
        """Build the gateway of each of ``tenant_ids`` in turn, so this
        worker's first request for one does not wait for the build: the
        gateway, and its entity extraction client when a service serves the
        model. A request that arrives meanwhile joins the build under way. A
        tenant whose gateway cannot be built is logged as an error and left
        to its first request, which builds it and raises if it still cannot.
        Returns the tenants prepared."""
        prepared: List[str] = []
        for tenant_id in tenant_ids:
            try:
                gateway = await self._get_or_build_gateway_agent(tenant_id)
                if gateway.deps.gliner_inference_url:
                    await asyncio.to_thread(gateway._ensure_model_loaded)
            except Exception:
                logger.exception(
                    "Gateway of tenant %s was not prepared; its first request "
                    "builds it",
                    tenant_id,
                )
                continue
            logger.info("Prepared the gateway of tenant %s", tenant_id)
            prepared.append(tenant_id)
        return prepared

    async def prepare_searches(self, tenant_ids: Sequence[str]) -> Dict[str, List[str]]:
        """Build, for each of ``tenant_ids`` in turn, what its first search on
        this worker would build (``_prepare_search``), so that request builds
        nothing. A request that arrives meanwhile joins the build under way
        or finds it done. Returns the sources prepared for each tenant."""
        return {
            tenant_id: await self._prepare_search(tenant_id) for tenant_id in tenant_ids
        }

    def _preparation_endpoints(self) -> str:
        """The backend and telemetry endpoints a preparation reaches, for the
        log line of one that failed. Blocking."""
        from cogniverse_foundation.telemetry.manager import get_telemetry_manager

        try:
            system = self._config_manager.get_system_config()
            backend = f"{system.backend_url}:{system.backend_port}"
        except Exception as exc:
            backend = f"unread, {type(exc).__name__}"
        telemetry = get_telemetry_manager().provider_endpoints()
        return (
            f"backend {backend}, telemetry {telemetry['grpc_endpoint']} "
            f"and {telemetry['http_endpoint']}"
        )

    async def _prepared(self, what: str, tenant_id: str, build: Awaitable[Any]) -> Any:
        """What ``build`` returns. When it fails: None, and an error logged
        naming the tenant, the failure and the endpoints."""
        try:
            return await build
        except Exception as exc:
            logger.exception(
                "The %s of tenant %s was not prepared: %s: %s (%s); its first "
                "request builds it",
                what,
                tenant_id,
                type(exc).__name__,
                exc,
                await asyncio.to_thread(self._preparation_endpoints),
            )
            return None

    def _prepare_telemetry(self, tenant_id: str) -> None:
        """Build ``tenant_id``'s artifact manager with its telemetry provider,
        and the tracer its request spans are recorded with. Blocking."""
        from cogniverse_foundation.telemetry.manager import get_telemetry_manager

        if self._artifact_manager_factory is not None:
            self._artifact_manager_factory(tenant_id)
        get_telemetry_manager().get_tracer(tenant_id)

    async def _prepare_search(self, tenant_id: str) -> List[str]:
        """Build what ``tenant_id``'s first search builds: its artifact
        manager and telemetry, its content rails, its served sources, and for
        each source the agent of its route with the tenant's profiles,
        deployed schemas and query encoders (``_prepare_source``). Nothing is
        searched or encoded. Each part that cannot be built is logged as an
        error (``_prepared``) and left to the tenant's first request, which
        builds it and raises if it still cannot. Returns the sources prepared.
        """
        started = time.perf_counter()
        await self._prepared(
            "telemetry",
            tenant_id,
            asyncio.to_thread(self._prepare_telemetry, tenant_id),
        )
        await self._prepared(
            "rails", tenant_id, asyncio.to_thread(self._get_rail_chains, tenant_id)
        )
        sources = await self._prepared(
            "sources", tenant_id, asyncio.to_thread(self._served_sources, tenant_id)
        )
        prepared = [
            source
            for source in sources or ()
            if await self._prepared(
                f"{source} search", tenant_id, self._prepare_source(source, tenant_id)
            )
        ]
        logger.info(
            "Prepared the search of tenant %s in %s (%.1f ms)",
            tenant_id,
            prepared,
            (time.perf_counter() - started) * 1000,
        )
        return prepared

    async def _prepare_source(self, source: str, tenant_id: str) -> bool:
        """Build what ``tenant_id``'s first search of ``source`` builds, by
        the builder its route's agent is run with; an agent another process
        serves builds nothing here. True once done."""
        name = (await self._tenant_routes(tenant_id)).agent(source)
        how = await self._how_run(self._registry.get_agent(name), name)
        if how == SEARCH:
            profile = await self._resolve_search_profile(None, tenant_id, source)
            if profile:
                searcher = await asyncio.to_thread(
                    self._get_search_agent, profile, tenant_id
                )
                await asyncio.to_thread(searcher.prepare, tenant_id)
            return True
        build = {
            IMAGE_SEARCH: self._photo_search_agent,
            AUDIO_SEARCH: self._audio_search_agent,
            DOCUMENT_SEARCH: self._document_search_agent,
        }.get(how)
        searcher = None if build is None else await build(tenant_id)
        if searcher is not None:
            await asyncio.to_thread(searcher.prepare)
        return True

    def _count_sources(self, profile: str, tenant_id: str) -> int:
        """Distinct sources ``tenant_id`` holds in ``profile``, through the
        shared search backend. Blocking."""
        if self._schema_loader is None:
            raise RuntimeError("Counting sources needs the dispatcher's schema loader")
        from cogniverse_core.registries.backend_registry import BackendRegistry

        backend = BackendRegistry.get_instance().get_search_backend(
            name=self._config_manager.get_system_config().search_backend,
            config_manager=self._config_manager,
            schema_loader=self._schema_loader,
        )
        return backend.count_sources(profile, tenant_id)

    def _bind_graph_manager(self, agent: Any, tenant_id: str) -> None:
        """Bind the tenant's Vespa knowledge-graph manager to a graph-aware
        agent (one exposing ``set_graph_manager``) so its graph methods can
        enrich the mem0 answer with the shared, provenance-rich KG. No-op
        (logged) when the agent isn't graph-bindable or the graph backend isn't
        configured — agents fall back to the mem0-only path.
        """
        setter = getattr(agent, "set_graph_manager", None)
        if not callable(setter):
            return
        try:
            from cogniverse_runtime.routers.graph import get_graph_manager

            # Read-side enrichment bind: deploy=False so consulting the graph
            # never triggers a schema redeploy that could drop just-fed rows.
            setter(get_graph_manager(tenant_id, deploy=False))
        except Exception as exc:  # graph backend not configured / unavailable
            logger.warning(
                "Graph manager bind skipped for tenant %s: %s", tenant_id, exc
            )

    def _tenant_memory(self, tenant_id: str) -> Any:
        """The tenant's memory manager with its store built
        (``memory_init.tenant_memory``): what the agents this dispatcher
        builds read a tenant's memory through."""
        from cogniverse_core.memory.schema import build_default_registry
        from cogniverse_runtime.memory_init import tenant_memory

        return tenant_memory(
            tenant_id,
            self._config_manager,
            knowledge_registry=build_default_registry(),
        )

    def _init_agent_memory(self, agent: Any, agent_name: str, tenant_id: str) -> None:
        """Auto-initialize MemoryAwareMixin for any agent that supports it.

        Checks at runtime whether the constructed agent inherits the mixin
        and, if so, runs ``initialize_memory`` with the dispatcher's own
        config_manager and schema_loader. No-ops for agents that don't
        inherit the mixin (e.g. ImageSearchAgent). Errors during init are
        logged but never raised — memory is best-effort enrichment, not a
        hard dependency.
        """
        from cogniverse_agents.memory_aware_mixin import MemoryAwareMixin

        if not isinstance(agent, MemoryAwareMixin):
            return
        agent.bind_tenant_memory(self._tenant_memory)

        # Always set tenant for instruction lookup, even if full memory init fails.
        try:
            agent.set_tenant_for_context(tenant_id)
        except Exception as exc:  # pragma: no cover - defensive
            logger.debug("set_tenant_for_context failed for %s: %s", agent_name, exc)

        sys_cfg = self._config_manager.get_system_config()
        # Prefer llm_config.primary.model over SystemConfig.llm_model — the
        # latter is a dataclass default that drifts from the chart.
        # Strip provider prefix: Mem0's openai provider wants just the model
        # name; the OAI-compat /v1 endpoint adds its own routing.
        from cogniverse_foundation.config.utils import get_config

        config = get_config(tenant_id=tenant_id, config_manager=self._config_manager)
        llm_primary = config.get_llm_config().primary
        model_name = llm_primary.model
        if "/" in model_name:
            model_name = model_name.split("/", 1)[1]

        try:
            embedder = text_embedder(sys_cfg)
        except TextEmbedderNotDeployedError as exc:
            logger.warning("Memory init for %s skipped: %s", agent_name, exc)
            return

        try:
            llm_base_url = llm_primary.api_base or sys_cfg.base_url
            if not llm_base_url:
                raise ValueError(
                    "memory needs the LLM endpoint: set "
                    "llm_config.primary.api_base or base_url"
                )
            agent.initialize_memory(
                agent_name=agent_name,
                tenant_id=tenant_id,
                backend_host=sys_cfg.backend_url,
                backend_port=sys_cfg.backend_port,
                llm_model=model_name,
                embedding_model=embedder.model,
                llm_base_url=llm_base_url,
                embedder_base_url=embedder.url,
                config_manager=self._config_manager,
                schema_loader=self._schema_loader,
                # Honor the agent's deps toggle (SearchAgentDeps sets it) — a
                # caller passing auto_create_memory_schema=False was ignored,
                # so the mixin always auto-deployed. Default True for agents
                # whose deps carry no such field.
                auto_create_schema=getattr(
                    getattr(agent, "deps", None),
                    "auto_create_memory_schema",
                    True,
                ),
            )
        except Exception as exc:
            logger.warning(
                "Failed to initialize memory for %s (tenant=%s): %s",
                agent_name,
                tenant_id,
                exc,
            )

    def consult_egress_policy(self, agent_name: str) -> Optional[Dict[str, Any]]:
        """Look up the OpenShell egress policy for an agent (P3 wire).

        Returns the parsed policy dict (the YAML in
        ``configs/agent_policies/<agent>.yaml``) or ``None`` when no sandbox
        manager is wired or no policy is registered.

        Two-layer enforcement story for the agents that don't own their
        own httpx client (search / summarizer / routing — they go through
        DSPy / pyvespa):

          * **L4 / kernel**: the unified-runtime NetworkPolicy generated
            by the egress-netpol CLI covers the union of every
            agent's egress allowlist at the cluster boundary. A call to
            an off-allowlist destination is denied by the CNI before it
            leaves the pod.
          * **Dispatch-time validation** (this method, when paired with
            ``validate_dispatch_endpoints``): for the destinations the
            dispatcher KNOWS the agent will use (Vespa, LLM endpoint,
            etc.), confirm they're in the policy's egress allow-list
            before dispatching. Catches misconfiguration at boot/test
            time, before a runtime call hits L4 enforcement.
        """
        if self._sandbox_manager is None:
            return None
        try:
            policy = self._sandbox_manager.get_policy(agent_name)
        except Exception as exc:
            logger.debug("egress policy lookup failed for %s: %s", agent_name, exc)
            return None
        if policy is not None:
            logger.info(
                "Dispatch: egress policy active for %s (rules=%d)",
                agent_name,
                len(policy.get("egress", {}).get("allow", []))
                if isinstance(policy.get("egress"), dict)
                else 0,
            )
        return policy

    def _system_endpoints(self, tenant_id: str) -> Dict[str, Dict[str, Any]]:
        """Return host/port for the runtime's standard outbound services.

        These are the destinations the dispatcher already knows the
        agents will reach (Vespa for retrieval, the LLM endpoint for
        DSPy calls, the text embedder). Used by ``_verify_egress``
        to drift-check policies. Best-effort and logged: an unreadable system
        config, a missing config key, or an address that does not parse drops
        that endpoint and the verification step skips it, so a drift check
        never fails a dispatch.
        """
        from urllib.parse import urlparse

        try:
            sys_cfg = self._config_manager.get_system_config()
        except Exception as exc:  # noqa: BLE001 — log + degrade
            logger.warning(
                "Egress pre-flight skipped for tenant %s: the system config "
                "is unreadable (%s)",
                tenant_id,
                exc,
            )
            return {}

        out: Dict[str, Dict[str, Any]] = {}

        def _add(name: str, url: Optional[str], default_port: Optional[int]) -> None:
            if not url:
                return
            try:
                if "://" in url:
                    parsed = urlparse(url)
                    fallback_port = _SCHEME_PORTS.get(parsed.scheme, default_port)
                else:
                    parsed = urlparse(f"http://{url}")
                    fallback_port = default_port
                host = parsed.hostname or "localhost"
                port = int(parsed.port or fallback_port)
            except (ValueError, TypeError) as exc:
                logger.warning(
                    "Egress pre-flight skips %s: %r does not parse as an address (%s)",
                    name,
                    url,
                    exc,
                )
                return
            out[name] = {"host": host, "port": port, "protocol": "tcp"}

        _add(
            "vespa",
            f"{sys_cfg.backend_url}:{sys_cfg.backend_port}",
            sys_cfg.backend_port or 8080,
        )
        try:
            from cogniverse_foundation.config.utils import get_config

            cfg = get_config(tenant_id=tenant_id, config_manager=self._config_manager)
            from cogniverse_foundation.config.semantic_router import (
                resolve_semantic_router_config,
            )

            # LM calls dial the semantic router when it is enabled, the
            # configured endpoint otherwise.
            router = resolve_semantic_router_config(cfg)
            routed = bool(router.enabled and router.semantic_router_url)
            llm_base = (
                router.semantic_router_url
                if routed
                else cfg.get_llm_config().primary.api_base
            )
            if llm_base:
                if (
                    "://" not in llm_base
                    and urlparse(f"http://{llm_base}").port is None
                ):
                    key = (
                        "semantic_router.semantic_router_url"
                        if routed
                        else "llm_config.primary.api_base"
                    )
                    raise ValueError(
                        f"{key} {llm_base!r} names neither a scheme nor a port"
                    )
                _add("llm", llm_base, None)
        except Exception as exc:  # noqa: BLE001 — log + degrade
            # Failure here silently drops the LLM endpoint from the
            # egress allow-list the surrounding code uses to authorize
            # outbound calls. Log so the policy hole is visible.
            logger.warning(
                "LLM endpoint resolution failed for tenant %s (egress "
                "allow-list will not include the LLM endpoint): %s",
                tenant_id,
                exc,
            )
        try:
            _add("text_embedder", text_embedder(sys_cfg).url, 8000)
        except TextEmbedderNotDeployedError as exc:
            logger.debug("No text embedder endpoint: %s", exc)
        return out

    def _egress_kinds_for(self, agent_name: str) -> frozenset:
        """System endpoint kinds ``agent_name`` may reach, derived from the
        runner of its class. A policy name this runtime holds no class for
        (the gateway path consults ``routing_agent``) still reaches the LM,
        which every runner calls through DSPy."""
        kinds = {"llm"}
        if agent_runner(agent_name) in _VESPA_REACHING_RUNNERS:
            kinds.add("vespa")
        return frozenset(kinds)

    def egress_endpoint_kinds(self) -> Dict[str, frozenset]:
        """Endpoint kinds per registered agent, for inspection and drift tests."""
        return {
            name: self._egress_kinds_for(name) for name in self._registry.list_agents()
        }

    def _verify_egress(self, agent_name: str, tenant_id: str) -> List[Dict[str, Any]]:
        """Check the endpoints ``agent_name`` reaches against its egress policy.

        Returns the violations; drift surfaces as a logged warning here and the
        CNI NetworkPolicy is the kernel deny.
        """
        from cogniverse_runtime.sandbox_http import default_service_addresses

        kinds = self._egress_kinds_for(agent_name)
        sysep = self._system_endpoints(tenant_id)
        endpoints = [v for k, v in sysep.items() if k in kinds]
        if not endpoints:
            return []
        bindings = {
            address: (sysep[kind]["host"], sysep[kind]["port"])
            for kind, address in default_service_addresses().items()
            if kind in sysep
        }
        return self.validate_dispatch_endpoints(
            agent_name, endpoints, endpoint_bindings=bindings
        )

    def validate_dispatch_endpoints(
        self,
        agent_name: str,
        endpoints: List[Dict[str, Any]],
        endpoint_bindings: Optional[Dict[Any, Any]] = None,
    ) -> List[Dict[str, Any]]:
        """Verify each (host, port) endpoint matches the agent's egress policy.

        Returns a list of violations: each entry is the original endpoint
        dict plus a ``reason`` field. Empty list means every endpoint is
        on the allowlist (or no policy is registered for the agent).

        Application-layer half of egress enforcement for shared-runtime
        agents. The CNI-level NetworkPolicy is the actual deny mechanism
        in production; this dispatch-time check catches the
        common case where an operator updated a backend port without
        updating the policy YAML, surfacing the drift as a logged
        warning before a single request runs.

        Each ``endpoint`` dict must carry ``host`` and ``port`` keys; an
        optional ``protocol`` (default ``tcp``) is matched case-insensitively.

        Policy rules name services at their default addresses, so
        ``endpoint_bindings`` (rule address → deployed address) lets a rule
        admit the address the deployment configures for that service, as the
        policy-enforcing HTTP transport does.
        """
        if self._sandbox_manager is None:
            return []
        policy = self._sandbox_manager.get_policy(agent_name)
        if not policy:
            return []
        net = policy.get("network_policies") or policy.get("egress") or {}
        if isinstance(net, dict):
            allowed = net.get("egress") or net.get("allow") or []
        else:
            allowed = net or []
        # Normalise the allowlist to a set of (host, port, protocol).
        allow_set: set = set()
        for rule in allowed:
            if not isinstance(rule, dict):
                continue
            allow_set.add(
                (
                    str(rule.get("host", "")).lower(),
                    int(rule.get("port", 0) or 0),
                    str(rule.get("protocol", "tcp")).lower(),
                )
            )
        for host, port, protocol in list(allow_set):
            bound = (endpoint_bindings or {}).get((host, port))
            if bound is not None:
                allow_set.add((str(bound[0]).lower(), int(bound[1]), protocol))

        violations: List[Dict[str, Any]] = []
        for ep in endpoints:
            key = (
                str(ep.get("host", "")).lower(),
                int(ep.get("port", 0) or 0),
                str(ep.get("protocol", "tcp")).lower(),
            )
            if key not in allow_set:
                violations.append(
                    {
                        **ep,
                        "reason": (
                            f"host={key[0]} port={key[1]} protocol={key[2]} "
                            f"not in egress allowlist for agent={agent_name}"
                        ),
                    }
                )
        if violations:
            logger.warning(
                "egress policy DRIFT for %s: %d endpoint(s) outside allowlist; "
                "first violation: %s",
                agent_name,
                len(violations),
                violations[0]["reason"],
            )
        return violations

    async def resolve_artefact_for_request(
        self,
        agent_name: str,
        tenant_id: str,
        request_seed: str,
    ) -> Optional[Dict[str, Any]]:
        """Per-request canary-aware artefact resolution.

        Returns ``{"served_from": "active|canary|default", "version": int|None,
        "prompts": {...}|None, "variant_id": str|None,
        "artifact_load_status": str, "variant_lookup_status": str}`` when an
        ``artifact_manager_factory`` was provided to the dispatcher; otherwise
        returns ``None``. The caller passes the result down to the agent
        constructor (or stashes it in the dispatch context) so the agent uses
        the chosen variant of the compiled prompts.

        The request is served on defaults when the artefact store cannot
        answer — raising would fail every request for the outage's duration —
        but the overlay then carries
        ``artifact_load_status == "store_unavailable"`` and the error text, so
        "the store is down" is never read as "this tenant selected no variant
        and promoted nothing".

        The variant lookup is reported separately in
        ``variant_lookup_status``: it reads the admin config store, which is
        wired independently of the artefact manager, and a tenant's canary
        split must keep running when only that read is unavailable. The
        selection is served from this process's memory within the admin
        router's ``SIGNATURE_VARIANT_MAX_STALENESS_S``; past that, a store
        that cannot answer serves ``default`` and the status says the
        selection is unconfirmed.
        """
        if self._artifact_manager_factory is None:
            return None
        try:
            # A tenant's first dispatch builds its manager and telemetry
            # provider, which imports and constructs the provider's client.
            am = await asyncio.to_thread(self._artifact_manager_factory, tenant_id)
        except Exception as exc:
            return self._degraded_artefact_overlay(agent_name, tenant_id, exc)

        # Consumer for PUT /admin/tenants/{t}/signature_variants/{agent};
        # default when no admin selection exists.
        from cogniverse_agents.optimizer.signature_variants import DEFAULT_VARIANT_ID
        from cogniverse_runtime.routers.admin import cached_signature_variants

        variant_lookup_status = ARTIFACT_LOAD_LOADED
        variant_id = DEFAULT_VARIANT_ID
        try:
            selections = await cached_signature_variants(tenant_id)
            variant_id = selections.get(agent_name) or DEFAULT_VARIANT_ID
        except Exception as exc:
            variant_lookup_status = _store_failure_status(exc)
            logger.warning(
                "Signature-variant lookup for agent=%s tenant=%s failed (%s) — "
                "serving the default variant: %s",
                agent_name,
                tenant_id,
                variant_lookup_status,
                exc,
            )
            record_degradation(
                f"signature_variant_{variant_lookup_status}",
                f"{agent_name}: {type(exc).__name__}: {exc}",
            )

        try:
            overlay = await am.load_for_request(
                agent_name,
                request_seed=request_seed,
                variant_id=variant_id,
            )
        except Exception as exc:
            return self._degraded_artefact_overlay(
                agent_name,
                tenant_id,
                exc,
                variant_id=variant_id,
                variant_lookup_status=variant_lookup_status,
            )
        overlay["artifact_load_status"] = ARTIFACT_LOAD_LOADED
        overlay["variant_lookup_status"] = variant_lookup_status
        return overlay

    @staticmethod
    def _degraded_artefact_overlay(
        agent_name: str,
        tenant_id: str,
        exc: BaseException,
        *,
        variant_id: Optional[str] = None,
        variant_lookup_status: str = ARTIFACT_LOAD_LOADED,
    ) -> Dict[str, Any]:
        """The overlay served when the artefact store could not answer."""
        status = _store_failure_status(exc)
        logger.warning(
            "Artefact resolution for agent=%s tenant=%s failed (%s) — serving "
            "default prompts: %s",
            agent_name,
            tenant_id,
            status,
            exc,
        )
        record_degradation(
            f"artefact_{status}", f"{agent_name}: {type(exc).__name__}: {exc}"
        )
        return {
            "prompts": None,
            "served_from": "default",
            "version": None,
            "variant_id": variant_id,
            "artifact_load_status": status,
            "variant_lookup_status": variant_lookup_status,
            "error": f"{type(exc).__name__}: {exc}",
        }

    @staticmethod
    def _apply_artefact_overlay(agent: Any, context: Optional[Dict[str, Any]]) -> None:
        """Inject the dispatcher's per-request artefact overlay onto an agent.

        The dispatcher already produces the canary/variant decision via
        :meth:`resolve_artefact_for_request` and stashes it in
        ``context["_artefact_overlay"]``. This helper hands it to the
        agent via the ``MemoryAwareMixin.set_dispatched_artefact`` hook.
        Agents that don't inherit the mixin silently no-op (no regression).

        Without this call, the overlay is unreachable from agent code and
        canary traffic-split / admin variant selection have no production
        effect.
        """
        if context is None:
            return
        overlay = context.get("_artefact_overlay")
        if overlay is None:
            return
        setter = getattr(agent, "set_dispatched_artefact", None)
        if setter is None:
            return
        try:
            setter(overlay)
        except Exception as exc:
            logger.debug("set_dispatched_artefact failed (non-fatal): %s", exc)

    @staticmethod
    @contextmanager
    def _scoped_session(agent: Any, session_id: Optional[str]):
        """Stamp ``session_id`` on a memory-aware agent for one request.

        The mixin's ``set_session_id`` hook auto-applies the id to every
        ``add_memory`` write so EPHEMERAL_SESSION-kind writes pass schema
        validation without each agent threading session_id through its own
        metadata. The hook is called with ``None`` before an id-less request
        as well as on exit, so stale state cannot reach the request body.
        Setup and cleanup failures raise with the agent and session named;
        a cleanup failure never masks an in-flight request error.

        Agents that don't inherit MemoryAwareMixin silently no-op.
        """
        setter = getattr(agent, "set_session_id", None)
        if setter is None:
            yield
            return
        agent_name = getattr(agent, "_memory_agent_name", None) or type(agent).__name__
        try:
            setter(session_id)
        except Exception as exc:
            raise RuntimeError(
                f"Agent {agent_name!r} session {session_id!r} setup failed: {exc}"
            ) from exc
        try:
            yield
        except BaseException:
            try:
                setter(None)
            except Exception:
                logger.exception(
                    "Agent %r session %r cleanup failed after request error; "
                    "the next request on this instance re-clears the scope",
                    agent_name,
                    session_id,
                )
            raise
        try:
            setter(None)
        except Exception as exc:
            raise RuntimeError(
                f"Agent {agent_name!r} session {session_id!r} cleanup failed: {exc}"
            ) from exc

    @staticmethod
    @contextmanager
    def _session_context(agent: Any, tenant_id: str, session_id: Optional[str]):
        """Propagate session metadata through telemetry without a span."""
        if not session_id:
            yield
            return

        telemetry_manager = getattr(agent, "telemetry_manager", None)
        if telemetry_manager is None:
            yield
            return

        provider = telemetry_manager.get_provider(tenant_id=tenant_id)
        with provider.session_context(session_id):
            yield

    async def dispatch(
        self,
        agent_name: str,
        query: str,
        context: Dict[str, Any] | None = None,
        top_k: int = 10,
        *,
        on_program: Optional[Callable[[Any], None]] = None,
    ) -> Dict[str, Any]:
        """Dispatch a task to the named agent and return the result.

        An LM whose response the adapter cannot turn into the signature's
        outputs ends the turn as an error envelope naming the request and,
        where the adapter knows them, the fields the LM never produced —
        rather than an answer assembled from placeholders.

        ``context["learn"]`` false answers the request and keeps nothing it
        teaches: no agent memory, no workflow record, no wiki page.

        ``context["answer"]`` decides whether a gateway request gets a written
        answer (``reply_progress.AnswerSetting``): ``auto``, the default, as
        the router decides, ``always`` or ``never``.

        ``context["route"]`` fixes the source, the form of reply, or both, of
        a gateway request (``router_vocabulary.fixed_route``); the gateway
        decides what it leaves out.

        A dispatch that is a step of another request names the
        fallbacks it ran on under ``degradations`` in its reply, for the
        request the run belongs to. ``on_program`` gets each step of the
        program a coding agent writes in this runtime (``ProgramStep``).

        Raises:
            ValueError: If agent is not found or has no supported execution
                path, ``context["learn"]`` is not a boolean,
                ``context["answer"]`` is not a setting, or
                ``context["route"]`` names a source or a form outside the
                router's vocabulary.
            AgentRegistryUnavailableError: If the shared registry cannot be read.
        """
        from cogniverse_agents.memory_aware_mixin import (
            clear_request_tenant,
            learning_from,
            request_learning,
        )

        if context is None:
            context = {}
        learn = learning_from(context)
        answer_setting(context)
        fixed_route(context)

        await self.refresh_agent_registry()
        agent = self._registry.get_agent(agent_name)
        if not agent:
            raise ValueError(f"Agent '{agent_name}' not found in registry")

        tenant_id = require_tenant_id(
            context.get("tenant_id"), source="AgentTask.context"
        )

        from dspy.utils.exceptions import AdapterParseError

        from cogniverse_foundation.config.lm_output_budget import (
            bound_output_token_budget,
            output_token_budget_from,
        )
        from cogniverse_foundation.config.routed_lm import tier_degradation_context
        from cogniverse_foundation.telemetry.tenant_context import tenant_span_context

        output_budget = output_token_budget_from(context)
        step = bool(context.get(ORCHESTRATION_STEP_CONTEXT_KEY))
        try:
            with (
                tenant_span_context(canonical_tenant_id(tenant_id)),
                tier_degradation_context() as degradation,
                collecting_degradations(apart=step) as degradations,
                bound_output_token_budget(output_budget),
                request_learning(learn),
            ):
                try:
                    result = await self._dispatch_for_tenant(
                        agent,
                        agent_name,
                        query,
                        context,
                        tenant_id,
                        top_k,
                        on_program,
                    )
                except AdapterParseError as unparsed:
                    result = self._generation_failure_envelope(
                        agent_name, query, context, unparsed
                    )
                return {
                    **result,
                    **degradation,
                    **(degradations_reply(degradations) if step else {}),
                }
        finally:
            # The request-scoped tenant bound during this dispatch must not
            # survive into a later caller on the same context.
            clear_request_tenant()

    def _generation_failure_envelope(
        self,
        agent_name: str,
        query: str,
        context: Dict[str, Any],
        unparsed: "AdapterParseError",
    ) -> Dict[str, Any]:
        """Error envelope for an LM response the adapter could not turn into
        the signature's outputs. It names the request by its id, or by the
        start of its query when it has none."""
        from cogniverse_foundation.dspy import LMOutputIncomplete, LMReplyCutOff

        request = str(
            context.get("request_id")
            or context.get("request_seed")
            or query[:GENERATION_FAILURE_QUERY_CHARS]
        )
        if isinstance(unparsed, LMReplyCutOff):
            produced = (
                f"complete {', '.join(unparsed.missing_fields)}: "
                "the reply was cut off at its output limit"
            )
        elif isinstance(unparsed, LMOutputIncomplete):
            produced = ", ".join(unparsed.missing_fields)
        else:
            produced = "parsable output"
        message = (
            f"Agent '{agent_name}' generation for request '{request}' "
            f"produced no {produced}"
        )
        logger.warning(
            "%s; the LM returned %r",
            message,
            str(unparsed.lm_response)[:GENERATION_FAILURE_LOGGED_CHARS],
        )
        return {"status": "error", "agent": agent_name, "error": message}

    async def refresh_agent_registry(self) -> None:
        """Serve every process's registrations; a request calls this before it
        reads the registry."""
        await self._registry.refresh()

    def is_registered(self, agent_name: str) -> bool:
        """Whether the registry, as last refreshed, serves ``agent_name``."""
        return self._registry.get_agent(agent_name) is not None

    def supports_token_stream(self, agent_name: str) -> bool:
        """Return the registered answer-token streaming declaration."""
        agent = self._registry.get_agent(agent_name)
        return bool(agent and agent.streams_answer_tokens)

    async def dispatch_stream(
        self,
        agent_name: str,
        query: str,
        context: Optional[Dict[str, Any]] = None,
    ):
        """Yield agent events after checking the declared outbound endpoints."""
        from contextlib import aclosing

        from cogniverse_agents.memory_aware_mixin import clear_request_tenant
        from cogniverse_runtime.a2a_executor import stream_agent_events

        context = dict(context or {})
        await self.refresh_agent_registry()
        if self._registry.get_agent(agent_name) is None:
            raise ValueError(f"Agent '{agent_name}' not found in registry")
        tenant_id = require_tenant_id(
            context.get("tenant_id"), source="AgentTask.context"
        )
        try:
            await asyncio.to_thread(self.consult_egress_policy, agent_name)
            await asyncio.to_thread(self._verify_egress, agent_name, tenant_id)
            request_seed = str(
                context.get("request_id") or context.get("request_seed") or ""
            )
            async with aclosing(
                stream_agent_events(
                    self, agent_name, query, tenant_id, context, request_seed
                )
            ) as events:
                async for event in events:
                    yield event
        finally:
            clear_request_tenant()

    async def _dispatch_for_tenant(
        self,
        agent: Any,
        agent_name: str,
        query: str,
        context: Dict[str, Any],
        tenant_id: str,
        top_k: int,
        on_program: Optional[Callable[[Any], None]] = None,
    ) -> Dict[str, Any]:
        """Route one dispatch to the agent's execution path.

        ``dispatch`` wraps this and clears the request-scoped tenant
        context when it returns.
        """
        request_seed = str(
            context.get("request_id") or context.get("request_seed") or ""
        )
        if request_seed and self._artifact_manager_factory is not None:
            artefact = await self.resolve_artefact_for_request(
                agent_name, tenant_id, request_seed
            )
            if artefact is not None:
                context["_artefact_overlay"] = artefact
        # Server-managed conversation memory: when a caller supplies a
        # context_id but no explicit history (the messaging gateway), the
        # runtime loads the context's recent turns here and saves the two
        # new turns after the agent runs — so history works without the
        # caller holding a Mem0 connection. A caller passing its own
        # conversation_history (the A2A coding path) is respected as-is and
        # never double-managed.
        context_id = context.get("context_id")
        manage_history = bool(context_id) and "conversation_history" not in context
        managed_history: Optional[ConversationHistory] = None
        if manage_history:
            managed_history = await self._load_conversation_history(
                tenant_id, str(context_id)
            )
            conversation_history = managed_history.turns
            context["conversation_history"] = conversation_history
        else:
            conversation_history = context.get("conversation_history", [])

        enrichment = {
            k: context[k]
            for k in (
                "enhanced_query",
                "entities",
                "relationships",
                "query_variants",
                "profiles",
            )
            if k in context
        }

        result = await self._run_agent(
            agent,
            agent_name,
            query,
            tenant_id,
            top_k,
            conversation_history=conversation_history,
            enrichment=enrichment or None,
            context=context,
            task_context=context,
            elsewhere_context={},
            modality=agent.modalities[0] if agent.modalities else "video",
            image_b64=context.get("media_content_b64"),
            routed=False,
            on_program=on_program,
        )

        if result.get("pending_tool_calls"):
            return result

        if isinstance(result, dict):
            self._stamp_answer(result)

        if managed_history is not None:
            if isinstance(result, dict):
                result["conversation"] = managed_history.envelope()
            await self._schedule_conversation_save(
                tenant_id, str(context_id), query, result
            )

        from cogniverse_agents.memory_aware_mixin import request_learns

        # A run is one interaction: its steps are filed with it, by the
        # dispatch that started it, never one by one while it is running.
        if request_learns() and not context.get(ORCHESTRATION_STEP_CONTEXT_KEY):
            self._spawn_background(
                self._maybe_auto_file_wiki(query, result, agent_name, tenant_id)
            )
        return result

    async def _served_elsewhere(self, agent: AgentEndpoint) -> bool:
        """Whether ``agent`` is served by another process at its registered
        address (``served_elsewhere``)."""
        if runtime_serves(agent.name):
            return False
        return served_elsewhere(agent, await asyncio.to_thread(self._runtime_addresses))

    async def _how_run(self, agent: AgentEndpoint, name: str) -> Optional[str]:
        """How the ``agent`` registered as ``name`` is run: by the runner of
        the class this runtime runs the name with, else ``ELSEWHERE`` when
        another process serves it at its registered address; None when it
        has neither."""
        runner = agent_runner(name)
        if runner is None and await self._served_elsewhere(agent):
            return ELSEWHERE
        return runner

    async def _run_agent(
        self,
        agent: AgentEndpoint,
        name: str,
        query: str,
        tenant_id: str,
        top_k: int,
        *,
        conversation_history: Optional[List[Dict[str, str]]],
        enrichment: Optional[Dict[str, Any]],
        context: Optional[Dict[str, Any]],
        task_context: Dict[str, Any],
        elsewhere_context: Dict[str, Any],
        modality: str,
        image_b64: Optional[str],
        routed: bool,
        on_report_part: Optional[Callable[[Any], None]] = None,
        on_program: Optional[Callable[[Any], None]] = None,
    ) -> Dict[str, Any]:
        """The reply to ``query`` of the ``agent`` registered as ``name``,
        from wherever its registration says it runs (``_how_run``); what it
        is registered as able to do chooses nothing here.

        ``context`` goes to the searches and the answer agents as the caller
        holds it; ``task_context`` is the whole task as an agent that takes
        one gets it, and an agent another process serves is sent it with
        ``elsewhere_context``. ``routed`` is a request the gateway routed, which
        ``DISPATCH_ONLY_RUNNERS`` do not run. ``on_report_part`` gets each
        part of a report this runtime writes, as it is written, and
        ``on_program`` each step of a program; an agent another process serves
        hands over neither.

        Raises:
            ValueError: ``agent`` has no class here and is not served
                elsewhere, or ``routed`` and its runner is dispatch-only.
            RegisteredAgentCallError: the process serving it gave no usable
                reply.
        """
        how = await self._how_run(agent, name)
        if routed and (how is None or how in DISPATCH_ONLY_RUNNERS):
            raise ValueError(
                f"Routed agent '{name}' has no supported execution path "
                + (
                    "(not in AGENT_CLASSES)"
                    if how is None
                    else f"(a routed request does not run the {how} runner)"
                )
            )
        if how == ELSEWHERE:
            reply = await self._registered_agents.call(
                agent, query, {**task_context, **elsewhere_context}
            )
            take_reply_degradations(reply, name)
            return reply
        if how == GATEWAY:
            return await self._execute_gateway_task(
                query, task_context, tenant_id, top_k
            )
        if how == SEARCH:
            return await self._execute_search_task(
                query,
                tenant_id,
                top_k,
                conversation_history=conversation_history,
                enrichment=enrichment,
                context=context,
                modality=modality,
                agent_name=name,
            )
        if how == IMAGE_SEARCH:
            return await self._execute_image_search_task(
                await self._resolve_history_query(query, conversation_history),
                tenant_id,
                top_k,
                image_b64=image_b64,
            )
        if how == AUDIO_SEARCH:
            return await self._execute_audio_search_task(
                await self._resolve_history_query(query, conversation_history),
                tenant_id,
                top_k,
            )
        if how == DOCUMENT_SEARCH:
            return await self._execute_document_search_task(
                await self._resolve_history_query(query, conversation_history),
                tenant_id,
                top_k,
            )
        if how == DETAILED_REPORT:
            return await self._execute_detailed_report_task(
                query, tenant_id, context=context, on_part=on_report_part
            )
        if how == SUMMARY:
            return await self._execute_summarization_task(
                query, tenant_id, context=context
            )
        if how == TEXT_ANALYSIS:
            return await self._execute_text_analysis_task(
                query, task_context, tenant_id
            )
        if how == DEEP_RESEARCH:
            return await self._execute_deep_research_task(
                await self._resolve_history_query(query, conversation_history),
                tenant_id,
                context=context,
            )
        if how == CODING:
            return await self._execute_coding_task(
                query, tenant_id, task_context, on_program=on_program
            )
        return await self._execute_generic_agent(name, query, task_context, tenant_id)

    @staticmethod
    def _stamp_answer(result: Dict[str, Any]) -> None:
        """Attach the human-facing answer text every dispatch consumer reads.

        An error envelope is left as it is: it has no answer, and rendering one
        would present a failure as a reply.
        """
        try:
            result["answer"] = extract_answer_text(result)
        except NoAnswerError as exc:
            logger.info(
                "No answer text for %s: %s", result.get("agent", "unknown"), exc
            )

    def _build_conversation_store(self, tenant_id: str):
        """Build a per-tenant ConversationStore, or None if Mem0 is unwired.

        Uses the test seam when set; otherwise builds a Mem0 manager and
        lazily initialises it from system config (as the tenant router does).
        A None result means memory is not configured — history degrades off.
        """
        if self._conversation_store_factory is not None:
            return self._conversation_store_factory(tenant_id)
        from cogniverse_core.memory.manager import Mem0MemoryManager

        mgr = Mem0MemoryManager(tenant_id)
        if not mgr.memory:
            from cogniverse_runtime.memory_init import lazy_init_memory

            lazy_init_memory(
                mgr, tenant_id, self._config_manager, auto_create_schema=False
            )
        if not mgr.memory:
            return None
        return ConversationStore(mgr, tenant_id)

    def set_task_event_store(self, store: Optional[TaskEventStore]) -> None:
        """Install the shared task event store workflows report to."""
        self._task_events = store

    def is_workflow_agent(self, agent_name: str) -> bool:
        """Whether ``agent_name``'s runs report progress as workflow tasks."""
        agent = self._registry.get_agent(agent_name)
        return bool(agent) and agent_runner(agent_name) in WORKFLOW_RUNNERS

    @asynccontextmanager
    async def workflow_run(
        self, agent_name: str, context: Optional[Dict[str, Any]], tenant_id: str
    ) -> AsyncIterator[Optional[WorkflowRun]]:
        """Report the block's workflow run as a task on the task event store.

        The task's id is the caller's ``context["workflow_id"]``, or a new one.
        Its queue is bound to the request for the block, so the agent's phase
        reports land on it and a cancellation stops the agent at its next
        phase boundary. The task ends on the way out: cancelled when the
        agent stopped at a cancellation (``TaskCancelled`` propagates) or the
        request ended first, failed when the block raised, otherwise complete
        with the run's ``result`` and ``summary``.

        Without a configured store the block runs unreported, unless the
        caller named a workflow id.

        Raises:
            TaskEventsUnavailable: The store did not answer, or a caller named
                a workflow id and no store is configured.
            TaskAlreadyExists: The caller's workflow id is taken.
        """
        requested = (context or {}).get(WORKFLOW_ID_CONTEXT_KEY)
        store = self._task_events
        if store is None:
            if requested:
                raise TaskEventsUnavailable(
                    "task event store unavailable: workflow events need the "
                    "shared task event store, and none is configured"
                )
            yield None
            return
        workflow_id = str(requested) if requested else f"workflow_{uuid.uuid4().hex}"
        tenant = canonical_tenant_id(tenant_id)
        queue = await store.open_task(WORKFLOW, workflow_id, tenant)
        run = WorkflowRun(queue)
        try:
            await queue.enqueue(
                create_status_event(
                    task_id=workflow_id,
                    tenant_id=tenant,
                    state=TaskState.WORKING,
                    phase="started",
                    message=f"{agent_name} started",
                )
            )
            with bind_event_queue(queue):
                yield run
        except TaskCancelled as cancelled:
            await _end_workflow_quietly(
                queue,
                create_status_event(
                    task_id=workflow_id,
                    tenant_id=tenant,
                    state=TaskState.CANCELLED,
                    phase="cancelled",
                    message=cancelled.reason,
                ),
            )
            raise
        except (asyncio.CancelledError, GeneratorExit):
            await _end_workflow_quietly(
                queue,
                create_status_event(
                    task_id=workflow_id,
                    tenant_id=tenant,
                    state=TaskState.CANCELLED,
                    phase="cancelled",
                    message="the request running the workflow ended before it finished",
                ),
            )
            raise
        except BaseException as exc:
            await _end_workflow_quietly(
                queue,
                create_error_event(
                    task_id=workflow_id,
                    tenant_id=tenant,
                    error_type=type(exc).__name__,
                    error_message=f"{agent_name} failed with {type(exc).__name__}",
                    recoverable=False,
                ),
            )
            raise
        else:
            if run.error is not None:
                await queue.finish(
                    create_error_event(
                        task_id=workflow_id,
                        tenant_id=tenant,
                        error_type=run.error,
                        error_message=f"{agent_name} failed with {run.error}",
                        recoverable=False,
                    )
                )
            else:
                await queue.finish(
                    create_complete_event(
                        task_id=workflow_id,
                        tenant_id=tenant,
                        result=run.result,
                        summary=run.summary,
                    )
                )

    def set_conversation_ledger(self, ledger: Optional[ConversationLedger]) -> None:
        """Use ``ledger`` for the turn order and pending saves of server-managed
        conversations."""
        self._conversation_ledger = ledger

    def _require_conversation_ledger(self) -> ConversationLedger:
        if self._conversation_ledger is None:
            raise SessionStateUnavailable(
                "server-managed conversation history needs the shared "
                "conversation ledger, and none is configured"
            )
        return self._conversation_ledger

    async def _load_conversation_history(
        self, tenant_id: str, context_id: str
    ) -> ConversationHistory:
        """Load a context's recent turns off the event loop, time-bounded.

        Waits first for the context's turns whose saves are still landing, on
        whichever process accepted them, so a turn reads the turns answered
        before it even though their replies did not wait for the writes. One
        save budget bounds the wait; turns still pending after it are reported
        as ``incomplete`` and read without. Other contexts' saves are never
        waited on.

        The ledger orders turns, so a Redis outage raises
        ``SessionStateUnavailable`` before the agent runs. Mem0 history is
        enrichment, not a hard dependency: a Mem0 outage, an unconfigured
        backend, or a read that exceeds CONVERSATION_LOAD_TIMEOUT_S degrades to
        no history, so the agent still answers — it just loses prior-turn
        context, never the reply. A hung backend cannot stall the reply past
        the budget (the offloaded thread may run on, but the dispatch stops
        waiting). The degrade is reported: the returned state is
        ``unavailable`` with the failing exception, which the turn's envelope
        carries under ``conversation``, so a caller can tell a context with no
        prior turns from one whose turns were not read.
        """
        unsettled = await self._wait_for_conversation_saves(tenant_id, context_id)

        async def _load() -> List[Dict[str, str]]:
            store = await asyncio.to_thread(self._build_conversation_store, tenant_id)
            if store is None:
                return []
            return await asyncio.to_thread(store.get_history, context_id)

        try:
            turns = await asyncio.wait_for(_load(), timeout=CONVERSATION_LOAD_TIMEOUT_S)
        except Exception as exc:  # noqa: BLE001 — reported through the envelope
            logger.warning(
                "Conversation history unavailable for context %s: %s: %r",
                context_id,
                type(exc).__name__,
                exc,
            )
            return ConversationHistory(
                turns=[],
                state=CONVERSATION_HISTORY_UNAVAILABLE,
                reason=repr(exc),
            )
        if unsettled:
            return ConversationHistory(
                turns=turns,
                state=CONVERSATION_HISTORY_INCOMPLETE,
                reason=_still_saving(unsettled),
            )
        return ConversationHistory(turns=turns)

    async def _wait_for_conversation_saves(
        self, tenant_id: str, context_id: str
    ) -> List[int]:
        """Wait, within one save budget, for the context's turns still being
        saved on any process; returns the positions that did not settle."""
        ledger = self._require_conversation_ledger()
        unsettled = await ledger.wait_settled(
            tenant_id,
            context_id,
            await ledger.pending(tenant_id, context_id),
            CONVERSATION_SAVE_TIMEOUT_S,
        )
        if unsettled:
            logger.warning(
                "Conversation saves for context %s did not settle within "
                "%.1fs; reading history without %d turn(s)",
                context_id,
                CONVERSATION_SAVE_TIMEOUT_S,
                len(unsettled),
            )
        return unsettled

    async def read_conversation(
        self, tenant_id: str, context_id: str
    ) -> ConversationHistory:
        """Every turn of a context a person is shown, oldest first: its user
        and assistant turns and each cancelled run's ``run_cancelled`` marker.

        Waits for the context's pending saves as a dispatch does. The state
        is ``incomplete`` when a save is still pending after the budget or a
        turn of the context was lost and not recovered.

        Raises:
            SessionStateUnavailable: the ledger is missing or unreachable.
            ConversationMemoryUnavailable: no conversation memory is
                configured for the tenant.
            Exception: the store read failed or exceeded
                CONVERSATION_LOAD_TIMEOUT_S, with the failing exception.
        """
        unsettled = await self._wait_for_conversation_saves(tenant_id, context_id)

        async def _read() -> List[Dict[str, str]]:
            store = await asyncio.to_thread(self._build_conversation_store, tenant_id)
            if store is None:
                raise ConversationMemoryUnavailable(
                    f"no conversation memory is configured for tenant {tenant_id}"
                )
            return await asyncio.to_thread(store.get_thread, context_id)

        turns = await asyncio.wait_for(_read(), timeout=CONVERSATION_LOAD_TIMEOUT_S)
        if unsettled:
            return ConversationHistory(
                turns=turns,
                state=CONVERSATION_HISTORY_INCOMPLETE,
                reason=_still_saving(unsettled),
            )
        lost = await self._require_conversation_ledger().failure(tenant_id, context_id)
        if lost is not None:
            return ConversationHistory(
                turns=turns,
                state=CONVERSATION_HISTORY_INCOMPLETE,
                reason=f"a turn was not saved ({lost.error_type})",
            )
        return ConversationHistory(turns=turns)

    async def record_conversation_turn(
        self, tenant_id: str, context_id: str, query: str, result: Dict[str, Any]
    ) -> "asyncio.Task[None]":
        """Save one turn its caller ran with its own history.

        The turn takes its position in the context before this returns and is
        written in the background, exactly as a server-managed turn is; a
        ``result`` without an answer saves the user turn alone.

        Raises:
            SessionStateUnavailable: the ledger is missing or unreachable.
        """
        return await self._schedule_conversation_save(
            tenant_id, context_id, query, result
        )

    async def record_cancelled_turn(
        self, tenant_id: str, context_id: str, query: str
    ) -> "asyncio.Task[None]":
        """Save the user message of a run cancelled before its reply, with a
        ``run_cancelled`` marker in the reply's place, as
        :meth:`record_conversation_turn` saves an answered turn.

        Raises:
            SessionStateUnavailable: the ledger is missing or unreachable.
        """
        return await self._schedule_conversation_save(
            tenant_id, context_id, query, {}, cancelled=True
        )

    async def _schedule_conversation_save(
        self,
        tenant_id: str,
        context_id: str,
        query: str,
        result: Dict[str, Any],
        *,
        cancelled: bool = False,
    ) -> "asyncio.Task[None]":
        """Give this turn its position, then persist it in the background.

        The position is taken and the turn marked pending before the reply
        returns, so the context's next turn — on any process — waits for this
        save and reads the turns in order. The write itself does not delay
        the reply: a Mem0 write measured in seconds must not be added to every
        turn's latency. A Redis outage raises ``SessionStateUnavailable``
        rather than answering a turn that would never be stored.
        """
        ledger = self._require_conversation_ledger()
        position = await ledger.accept(tenant_id, context_id)
        task = self._spawn_background(
            self._save_conversation_turns(
                ledger,
                tenant_id,
                context_id,
                query,
                result,
                position,
                cancelled=cancelled,
            )
        )
        self._conversation_saves.add(task)
        task.add_done_callback(self._conversation_saves.discard)
        return task

    async def drain_conversation_saves(
        self, timeout_s: float = CONVERSATION_SHUTDOWN_DRAIN_TIMEOUT_S
    ) -> bool:
        """Land every save this process is still running before it exits.

        Returns False when the budget elapsed with saves still in flight —
        those turns are lost, and the count is logged.
        """
        deadline = time.monotonic() + timeout_s
        while True:
            pending = [task for task in self._conversation_saves if not task.done()]
            if not pending:
                return True
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                logger.warning(
                    "Shutdown left %d conversation save(s) unfinished after "
                    "%.1fs; their turns were NOT persisted",
                    len(pending),
                    timeout_s,
                )
                return False
            await asyncio.wait(pending, timeout=remaining)

    async def conversation_persist_status(self) -> Dict[str, Any]:
        """This process's saves still running, and every unrecovered loss.

        ``{"pending": N, "failed": [(tenant_id, context_id), ...]}``, failures
        oldest first from the shared ledger. A turn whose save failed stays in
        ``failed`` until a later turn of the same context lands, so a lost
        turn is readable from any process rather than silent.
        """
        failed = await self._require_conversation_ledger().failures()
        return {
            "pending": sum(1 for task in self._conversation_saves if not task.done()),
            "failed": failed,
        }

    async def conversation_persist_failure(
        self, tenant_id: str, context_id: str
    ) -> Optional[ConversationPersistFailed]:
        """The last unrecovered persistence failure for a context, if any."""
        return await self._require_conversation_ledger().failure(
            tenant_id, str(context_id)
        )

    async def _save_conversation_turns(
        self,
        ledger: ConversationLedger,
        tenant_id: str,
        context_id: str,
        query: str,
        result: Dict[str, Any],
        position: int,
        *,
        cancelled: bool = False,
    ) -> None:
        """Append the user + assistant turns off the event loop, time-bounded.

        ``ledger`` accepted the turn at ``position`` and settles it here. The
        user turn is stored at ``position`` and the reply at the next one,
        so the context's turns read back in the order their replies were
        accepted, whichever save lands first. Each append is retried on its
        own within the budget (see :meth:`_append_conversation_turn`), so an
        append that already landed is never repeated. When the assistant
        append is given up on, the user turn stays and a durable
        ``assistant_missing`` marker takes the reply's place — the next turn
        reads an unanswered user message rather than prose no agent produced.

        A save that fails or exceeds CONVERSATION_SAVE_TIMEOUT_S is recorded
        in the shared ledger with the exception type, and the exception is
        logged — the turn is lost, and the loss is readable through
        :meth:`conversation_persist_status` from any process, never a silent
        drop. Either outcome settles the turn, which releases the context's
        next turn.

        The assistant turn is the delivered answer — ``result["answer"]``, the
        same text every dispatch consumer renders. An envelope with no answer
        (an error, or a turn :meth:`_stamp_answer` could not extract) persists
        the user turn alone, so history never carries text the assistant did
        not say. A ``cancelled`` turn stores the user turn and a
        ``run_cancelled`` marker in the reply's place.
        """
        answer = result.get("answer")
        assistant_text = answer if isinstance(answer, str) else ""

        deadline = time.monotonic() + CONVERSATION_SAVE_TIMEOUT_S

        async def _save() -> None:
            # The store build is not an append: a build that fails leaves
            # nothing half-written, so it is not retried here.
            store = await asyncio.to_thread(self._build_conversation_store, tenant_id)
            if store is None:
                return
            await self._append_conversation_turn(
                store, context_id, "user", query, position, deadline
            )
            if cancelled:
                await self._append_conversation_turn(
                    store,
                    context_id,
                    RUN_CANCELLED_ROLE,
                    RUN_CANCELLED_TEXT,
                    position + 1,
                    deadline,
                )
                return
            if not assistant_text:
                return
            try:
                await self._append_conversation_turn(
                    store,
                    context_id,
                    "assistant",
                    assistant_text,
                    position + 1,
                    deadline,
                )
            except Exception as exc:  # noqa: BLE001 — marked, then re-raised
                await self._mark_conversation_reply_missing(
                    store, context_id, exc, position + 1
                )
                raise

        try:
            await asyncio.wait_for(_save(), timeout=CONVERSATION_SAVE_TIMEOUT_S)
        except Exception as exc:  # noqa: BLE001 — recorded below, answer already sent
            logger.warning(
                "Conversation turns for context %s were NOT persisted: %s: %r",
                context_id,
                type(exc).__name__,
                exc,
            )
            settle = ledger.failed(tenant_id, context_id, position, type(exc).__name__)
        else:
            settle = ledger.landed(tenant_id, context_id, position)
        try:
            await settle
        except SessionStateUnavailable as exc:
            logger.error(
                "Conversation turn at position %d of context %s could not be "
                "settled in the shared ledger; the context's next turn waits "
                "out its lease: %r",
                position,
                context_id,
                exc,
            )

    async def _append_conversation_turn(
        self,
        store: ConversationStore,
        context_id: str,
        role: str,
        content: str,
        seq: int,
        deadline: float,
    ) -> None:
        """Append one turn at ``seq``, retrying a write that never reached a
        verdict.

        Retrying stops at CONVERSATION_SAVE_ATTEMPTS, on a failure typed as
        permanent (a document the backend refused, a programming error), and
        when the remaining budget cannot hold the next attempt — leaving the
        save time to mark the turn instead of being cancelled mid-retry.
        """
        attempt = 1
        while True:
            try:
                await asyncio.to_thread(
                    store.store_turn, context_id, role, content, seq
                )
                return
            except Exception as exc:  # noqa: BLE001 — classified, then re-raised
                backoff = CONVERSATION_SAVE_RETRY_BACKOFF_S * 2 ** (attempt - 1)
                if (
                    attempt >= CONVERSATION_SAVE_ATTEMPTS
                    or not is_transient_turn_write_error(exc)
                    or time.monotonic() + backoff + CONVERSATION_SAVE_STEP_RESERVE_S
                    > deadline
                ):
                    raise
                logger.info(
                    "Retrying the %s turn for context %s after %s (attempt %d of %d)",
                    role,
                    context_id,
                    type(exc).__name__,
                    attempt,
                    CONVERSATION_SAVE_ATTEMPTS,
                )
                await asyncio.sleep(backoff)
                attempt += 1

    async def _mark_conversation_reply_missing(
        self,
        store: ConversationStore,
        context_id: str,
        cause: BaseException,
        seq: int,
    ) -> None:
        """Persist the marker that names a turn whose reply was not stored.

        One attempt inside the same budget: the caller re-raises the append's
        own failure either way, so a marker that cannot land is logged and
        never substituted for the failure it describes.
        """
        try:
            await asyncio.to_thread(
                store.store_missing_assistant_marker, context_id, cause, seq
            )
        except Exception as exc:  # noqa: BLE001 — the caller re-raises the cause
            logger.warning(
                "Missing-assistant marker for context %s was NOT persisted: %s: %r",
                context_id,
                type(exc).__name__,
                exc,
            )

    def _spawn_background(self, coro) -> asyncio.Task:
        """Schedule a fire-and-forget coroutine while keeping a strong
        reference, so CPython does not GC the task before it runs."""
        task = asyncio.create_task(coro)
        self._background_tasks.add(task)
        task.add_done_callback(self._background_tasks.discard)
        return task

    async def _maybe_auto_file_wiki(
        self,
        query: str,
        response: Dict[str, Any],
        agent_name: str,
        tenant_id: str,
    ) -> None:
        """File a reply's written answer in the tenant's wiki, in the
        background. Never raises: a failure is logged with what failed.

        Filed: an answer written from cited items that leaves no part of the
        request unanswered and whose every sentence a source it cites
        supports (``unsupported_sentences``). The page holds the answer and
        the ids of the items it cites; a question has one page. A reply with
        no such answer files nothing.
        """
        try:
            from cogniverse_agents.answer_support import unsupported_sentences
            from cogniverse_runtime.routers import wiki as wiki_router

            if wiki_router._wiki_manager_factory is None:
                return
            written = response.get("written")
            if not isinstance(written, dict) or written.get("status") != "written":
                return
            if written.get("missing"):
                logger.info(
                    "Wiki filing skipped for %s (tenant=%s): the answer leaves "
                    "'%s' unanswered",
                    agent_name,
                    tenant_id,
                    written["missing"],
                )
                return
            client = await asyncio.to_thread(self._support_client)
            if client is None:
                logger.info(
                    "Wiki filing skipped for %s (tenant=%s): no gliclass "
                    "inference service to check the answer with",
                    agent_name,
                    tenant_id,
                )
                return
            cited = self._cited_sentences(written, response.get("results") or [])
            unsupported = await asyncio.to_thread(unsupported_sentences, client, cited)
            if unsupported:
                logger.info(
                    "Wiki filing skipped for %s (tenant=%s): %d of %d sentences "
                    "are not supported by a source they cite",
                    agent_name,
                    tenant_id,
                    len(unsupported),
                    len(cited),
                )
                return
            wm = await asyncio.to_thread(wiki_router._wiki_manager_factory, tenant_id)
            if wm is None:
                return
            await asyncio.to_thread(
                wm.file_answer,
                query=query,
                answer=written["text"],
                sources=[str(source["id"]) for source in written["sources"]],
                agent_name=agent_name,
            )
        except Exception as exc:
            # Fire-and-forget: raising here reaches no caller, so what failed
            # has to be in the record or a dead hook stays dead.
            logger.error(
                "Wiki filing failed for %s (tenant=%s): %s: %s",
                agent_name,
                tenant_id,
                type(exc).__name__,
                exc,
                exc_info=True,
            )

    def _support_client(self) -> Optional[Any]:
        """The router service client that checks a written answer against its
        sources; None when the deployment runs no gliclass service. Blocking:
        a config-store read."""
        from cogniverse_foundation.inference_specs import get_inference_service_spec

        url = (
            self._config_manager.get_system_config().inference_service_urls or {}
        ).get("gliclass")
        if not url:
            return None
        return self._router_client(url, get_inference_service_spec("gliclass").model_id)

    @staticmethod
    def _cited_sentences(
        written: Dict[str, Any], hits: List[Dict[str, Any]]
    ) -> List[Tuple[str, List[str]]]:
        """Each sentence of ``written`` with the text of the items it cites,
        as the answer writer read them from ``hits``. Raises ``ValueError``
        when a cited number is not the hit ``written`` names under it."""
        citable = citable_hits(hits)
        items = found_items(citable)
        for source in written["sources"]:
            number = source["n"]
            held = (
                hit_identity(citable[number - 1])[1]
                if 0 < number <= len(citable)
                else None
            )
            if held != source["id"]:
                raise ValueError(
                    f"written answer cites {source['id']!r} as [{number}], "
                    f"but the reply's hits hold {held!r} there"
                )
        return [
            (
                sentence["text"],
                [
                    passage
                    for number in sentence["cites"]
                    for item in (items[number - 1],)
                    for passage in item.passages or [item.text]
                ],
            )
            for sentence in written["sentences"]
        ]

    async def _build_generic_agent(
        self,
        agent_name: str,
        tenant_id: str,
        agent_cls: Any,
        deps_cls: Any,
    ) -> Any:
        """Construct a generic A2A agent with its per-tenant wiring.

        Runs the expensive one-time setup: default deps (with the GLiNER
        sidecar URL when the schema accepts it), ``_init_agent_memory`` and
        ``_bind_graph_manager`` off the event loop, telemetry + config-manager
        injection, and the first artifact read. The result is cached per
        (tenant, agent_name) by :meth:`_get_or_build_generic_agent`.
        """
        # If the deps schema accepts a gliner_inference_url field
        # (EntityExtractionAgent + any future gliner-using agent), inject the
        # deployed sidecar URL so the agent doesn't fall back to in-process
        # loading.
        deps_kwargs: Dict[str, Any] = {}
        gliner_url = self._resolve_gliner_url()
        if gliner_url and "gliner_inference_url" in deps_cls.model_fields:
            deps_kwargs["gliner_inference_url"] = gliner_url
        deps = deps_cls(**deps_kwargs)
        import inspect

        constructor = inspect.signature(agent_cls.__init__).parameters
        collaborators: Dict[str, Any] = {}
        if "config_manager" in constructor:
            collaborators["config_manager"] = self._config_manager
        if "memory_manager_factory" in constructor:
            collaborators["memory_manager_factory"] = self._tenant_memory
        agent = agent_cls(deps=deps, **collaborators)
        await asyncio.to_thread(self._init_agent_memory, agent, agent_name, tenant_id)
        # Bind the per-tenant Vespa knowledge-graph manager so KG-aware agents
        # can consult the shared graph (with cross-document Mention provenance)
        # complementary to their own mem0 memory. Fail-safe: agents fall back to
        # the mem0-only path when the graph backend isn't configured.
        await asyncio.to_thread(self._bind_graph_manager, agent, tenant_id)

        # Inject global TelemetryManager for span emission
        from cogniverse_foundation.telemetry.manager import get_telemetry_manager

        agent.telemetry_manager = get_telemetry_manager()
        agent._artifact_tenant_id = tenant_id
        # Config access for per-tenant adapter/LM resolution (e.g. the
        # profile_selection adapter context) — same injection pattern as
        # telemetry_manager. Never clobber an agent-owned manager.
        if agent._config_manager is None:
            agent.bind_config_manager(self._config_manager)
        if hasattr(agent, "_load_artifact"):
            await asyncio.to_thread(agent._load_artifact)
        return agent

    async def _get_or_build_generic_agent(
        self,
        agent_name: str,
        tenant_id: str,
        agent_cls: Any,
        deps_cls: Any,
    ) -> Any:
        """Return the cached generic agent for (tenant, agent_name), building
        it once per pair — mirroring :meth:`_get_or_build_gateway_agent`.

        The build (class wiring, memory init, graph bind, telemetry inject,
        first artifact read) ran on every dispatch before; it now runs once and
        a cache hit past the reload interval re-reads only the artifact. The
        reload stamps ``loaded_at`` before the ``to_thread`` await, so two
        concurrent dispatches never stampede duplicate reloads. Per-request
        state (artefact overlay, session id) is applied by the caller on every
        dispatch — it lives in Task-isolated ContextVars, so a shared cached
        instance is safe.
        """
        cache = getattr(self, "_generic_agents", None)
        if cache is None:
            cache = _new_generic_agent_cache()
            self._generic_agents = cache
        per_tenant = cache.get_or_set(tenant_id, dict)
        entry = per_tenant.get(agent_name)
        if entry is not None:
            ttl = getattr(self, "_generic_agent_ttl_s", GENERIC_AGENT_TTL_S)
            if time.monotonic() - entry.loaded_at >= ttl:
                await self._reload_entry_artifact(entry, ttl)
            return entry.agent

        # Cache miss: funnel concurrent first-touches for this (tenant,
        # agent_name) through a single in-flight build so they don't each run a
        # full build (class wiring, memory init, graph bind, schema-deploying
        # artifact read) and discard all but one.
        key = (tenant_id, agent_name)
        inflight = getattr(self, "_generic_build_inflight", None)
        if inflight is None:
            inflight = {}
            self._generic_build_inflight = inflight

        async def build():
            agent = await self._build_generic_agent(
                agent_name, tenant_id, agent_cls, deps_cls
            )
            # Re-fetch the per-tenant dict in case the tenant was LRU-evicted
            # during the build's awaits.
            cache.get_or_set(tenant_id, dict)[agent_name] = _GenericAgentEntry(
                agent=agent, loaded_at=time.monotonic()
            )
            return agent

        return await _shared_agent_build(inflight, key, build)

    async def _execute_generic_agent(
        self,
        agent_name: str,
        query: str,
        context: Dict[str, Any],
        tenant_id: str,
    ) -> Dict[str, Any]:
        """Generic A2A agent execution via dynamic class import.

        Handles any registered agent by importing its class from
        ConfigLoader.AGENT_CLASSES, instantiating with default deps,
        and calling process(). This is the path taken by preprocessing
        agents (entity_extraction, query_enhancement, profile_selection).
        """
        import importlib

        from cogniverse_runtime.config_loader import ConfigLoader

        # AGENT_CLASSES is keyed on the agent's name; a bare capability
        # name ("query_enhancement") resolves to its "_agent" entry.
        class_path = ConfigLoader.AGENT_CLASSES.get(agent_name) or (
            ConfigLoader.AGENT_CLASSES.get(f"{agent_name}_agent")
        )
        if not class_path:
            raise ValueError(
                f"Agent '{agent_name}' has no supported execution path "
                f"(not in AGENT_CLASSES)"
            )

        module_path, class_name = class_path.split(":")
        module = importlib.import_module(module_path)

        # Convention lookup of the (agent, Deps, Input) classes is memoized per
        # class path — two dir(module) scans per dispatch otherwise.
        agent_cls, deps_cls, input_cls = _resolve_generic_agent_classes(
            class_path, module, class_name
        )

        if deps_cls is None:
            raise ValueError(
                f"Agent '{agent_name}' has no supported execution path "
                f"(no Deps class in {module_path})"
            )
        if input_cls is None:
            raise ValueError(
                f"Agent '{agent_name}' has no supported execution path "
                f"(no Input class in {module_path})"
            )

        agent = await self._get_or_build_generic_agent(
            agent_name, tenant_id, agent_cls, deps_cls
        )
        # ``set_dispatched_artefact`` lives on MemoryAwareMixin; non-mixin
        # agents silently no-op (overlay dropped, falling back to defaults).
        # Applied on EVERY dispatch, cache hit or miss: it writes a Task-isolated
        # ContextVar, never the shared cached instance, so a warm agent never
        # bleeds one request's canary/variant overlay into another.
        self._apply_artefact_overlay(agent, context)

        typed_input = typed_input_from_context(
            input_cls, query=query, tenant_id=tenant_id, context=context
        )
        # Bind the tenant-routed LM for the whole call so a direct dispatch of
        # entity_extraction / query_enhancement / any generic agent honors the
        # tenant's SEMANTIC_ROUTER tier instead of the process-global default —
        # the same routing the answer agents apply.
        from cogniverse_foundation.config.semantic_router import (
            routed_lm_context_for_async,
        )

        routed_lm = await routed_lm_context_for_async(
            self._config_manager, tenant_id, agent_name
        )

        # EPHEMERAL_SESSION writes need metadata.session_id to pass schema
        # validation; mixin auto-stamps it from this field. Cleared on exit
        # so the next request on the same agent instance doesn't inherit it.
        with self._scoped_session(agent, context.get("session_id")):
            with routed_lm:
                result = await agent.process(typed_input)

        # Convert pydantic model to dict
        if hasattr(result, "model_dump"):
            return {"status": "success", "agent": agent_name, **result.model_dump()}
        return {"status": "success", "agent": agent_name, "result": str(result)}

    async def create_streaming_agent(
        self,
        agent_name: str,
        query: str,
        tenant_id: str,
        context: Optional[Dict[str, Any]] = None,
    ) -> tuple:
        """Create a streaming-capable agent and its typed input.

        Returns (agent, typed_input) for use with agent.process(typed_input, stream=True).
        All agents support streaming via emit_progress() and call_dspy().

        For the answer agents (summary / detailed report) the typed input is
        grounded in real search results — threaded through ``context`` by the
        caller, else a fresh search — so streaming answers see the same hits
        (and answer-time keyframes) as the non-streaming dispatch path.
        """
        agent_entry = self._registry.get_agent(agent_name)
        if not agent_entry:
            raise ValueError(f"Agent '{agent_name}' not found in registry")

        runner = agent_runner(agent_name)

        if runner == GATEWAY:
            from cogniverse_agents.gateway_agent import GatewayInput

            gateway_agent = await self._get_or_build_gateway_agent(tenant_id)
            typed_input = GatewayInput(query=query, tenant_id=tenant_id)
            return gateway_agent, typed_input

        if runner == DETAILED_REPORT:
            from cogniverse_agents.detailed_report_agent import (
                DetailedReportAgent,
                DetailedReportDeps,
                DetailedReportInput,
            )

            # Ground first: a turn whose retrieval failed has no answer to
            # stream, and building the agent runs its memory init and a
            # schema-deploying artifact read for nothing.
            grounding = await self._resolve_answer_search_results(
                query, tenant_id, context, top_k=20
            )
            reply = self._nothing_to_search_reply(
                self._nothing_to_search_report, tenant_id, grounding, context
            )
            if reply is not None:
                raise NothingToSearch(reply)
            agent = await asyncio.to_thread(
                self._build_answer_agent,
                DetailedReportAgent,
                DetailedReportDeps,
                "detailed_report_agent",
                tenant_id,
            )
            typed_input = typed_input_from_context(
                DetailedReportInput,
                query=query,
                tenant_id=tenant_id,
                context=context,
                search_results=grounding.hits,
            )
            return agent, typed_input

        if runner == SUMMARY:
            from cogniverse_agents.summarizer_agent import (
                SummarizerAgent,
                SummarizerDeps,
                SummarizerInput,
            )

            grounding = await self._resolve_answer_search_results(
                query, tenant_id, context, top_k=10
            )
            reply = self._nothing_to_search_reply(
                self._nothing_to_search_summary, tenant_id, grounding, context
            )
            if reply is not None:
                raise NothingToSearch(reply)
            agent = await asyncio.to_thread(
                self._build_answer_agent,
                SummarizerAgent,
                SummarizerDeps,
                "summarizer_agent",
                tenant_id,
            )
            typed_input = typed_input_from_context(
                SummarizerInput,
                query=query,
                tenant_id=tenant_id,
                context=context,
                search_results=grounding.hits,
            )
            return agent, typed_input

        if runner == SEARCH:
            from cogniverse_agents.search_agent import SearchInput

            profile = await self._resolve_search_profile(
                (context or {}).get("profiles"), tenant_id
            )
            agent = await asyncio.to_thread(self._get_search_agent, profile, tenant_id)
            typed_input = typed_input_from_context(
                SearchInput, query=query, tenant_id=tenant_id, context=context
            )
            return agent, typed_input

        if runner == CODING:
            from cogniverse_agents.coding_agent import (
                CodingAgent,
                CodingDeps,
                CodingInput,
            )
            from cogniverse_foundation.config.semantic_router import (
                create_routed_lm,
                pro_tier_endpoint,
                resolve_semantic_router_config,
            )
            from cogniverse_foundation.config.tenant_tiers import resolve_tenant_tier
            from cogniverse_foundation.config.utils import get_config

            # Offload the config ensure-chain (cold-config Vespa read) so the
            # streaming setup doesn't block the loop.
            config = await asyncio.to_thread(
                get_config, tenant_id=tenant_id, config_manager=self._config_manager
            )
            llm_config = config.get_llm_config()
            coding_endpoint = llm_config.resolve("coding_agent")
            coding_lm = create_routed_lm(
                coding_endpoint,
                resolve_semantic_router_config(config),
                tenant_id,
                await asyncio.to_thread(resolve_tenant_tier, config, tenant_id),
                call_site="coding_agent",
                pro_endpoint=pro_tier_endpoint(
                    llm_config, config.inference_service_urls, coding_endpoint
                ),
            )

            deps = CodingDeps(
                tenant_id=tenant_id,
                sandbox_manager=self._sandbox_manager,
            )

            agent = CodingAgent(
                deps=deps,
                search_fn=self._code_search,
                definitions_fn=self._code_definitions,
                sandbox_manager=self._sandbox_manager,
                config_manager=self._config_manager,
            )
            agent._dspy_lm = coding_lm  # type: ignore[attr-defined]
            typed_input = typed_input_from_context(
                CodingInput,
                query=query,
                tenant_id=tenant_id,
                context=context,
                task=query,
            )
            return agent, typed_input

        if runner == IMAGE_SEARCH:
            from cogniverse_agents.image_search_agent import ImageSearchInput
            from cogniverse_foundation.telemetry.manager import get_telemetry_manager

            agent = await self._photo_search_agent(tenant_id)
            if agent is None:
                raise NothingToSearch(self._no_photos_reply(tenant_id))
            agent.telemetry_manager = get_telemetry_manager()
            return agent, typed_input_from_context(
                ImageSearchInput, query=query, tenant_id=tenant_id, context=context
            )

        if runner == AUDIO_SEARCH:
            from cogniverse_agents.audio_analysis_agent import AudioSearchInput

            agent = await self._audio_search_agent(tenant_id)
            if agent is None:
                raise NothingToSearch(self._no_audio_reply(tenant_id))
            return agent, typed_input_from_context(
                AudioSearchInput, query=query, tenant_id=tenant_id, context=context
            )

        if runner == DOCUMENT_SEARCH:
            from cogniverse_agents.document_agent import DocumentSearchInput

            agent = await self._document_search_agent(tenant_id)
            return agent, typed_input_from_context(
                DocumentSearchInput, query=query, tenant_id=tenant_id, context=context
            )

        # Any other class that follows the Agent/Deps/Input convention
        # (entity extraction, query enhancement, profile selection, …) streams
        # via the base framework, constructed as the non-streaming generic
        # runner constructs it.
        agent_input = await asyncio.to_thread(
            self._build_generic_streaming_agent, agent_name, query, tenant_id, context
        )
        if agent_input is not None:
            return agent_input

        raise ValueError(
            f"Agent '{agent_name}' streaming not configured: this runtime "
            "holds no class with Deps and Input to stream it with"
        )

    def _build_generic_streaming_agent(
        self,
        agent_name: str,
        query: str,
        tenant_id: str,
        context: Optional[Dict[str, Any]] = None,
    ) -> Optional[tuple]:
        """Build (agent, typed_input) for a registered agent via the
        Agent/Deps/Input naming convention. Returns None when the agent isn't
        generically constructible (no AGENT_CLASSES entry / no Deps or Input)."""
        import importlib

        from cogniverse_runtime.config_loader import ConfigLoader

        class_path = ConfigLoader.AGENT_CLASSES.get(agent_name) or (
            ConfigLoader.AGENT_CLASSES.get(f"{agent_name}_agent")
        )
        if not class_path:
            return None

        module_path, class_name = class_path.split(":")
        module = importlib.import_module(module_path)
        agent_cls, deps_cls, input_cls = _resolve_generic_agent_classes(
            class_path, module, class_name
        )
        if deps_cls is None or input_cls is None:
            return None

        deps_kwargs: Dict[str, Any] = {}
        gliner_url = self._resolve_gliner_url()
        if gliner_url and "gliner_inference_url" in deps_cls.model_fields:
            deps_kwargs["gliner_inference_url"] = gliner_url
        # Search-backed agents (audio/document) read deps.vespa_endpoint
        # and deps.tenant_id — the latter is carried as an extra field on Deps
        # configured with ``extra="allow"``, so pass it whenever the Deps either
        # declares it or accepts extras.
        if "vespa_endpoint" in deps_cls.model_fields:
            deps_kwargs["vespa_endpoint"] = self._get_vespa_endpoint(tenant_id)
        if "config_manager" in deps_cls.model_fields:
            deps_kwargs["config_manager"] = self._config_manager
        if (
            "tenant_id" in deps_cls.model_fields
            or deps_cls.model_config.get("extra") == "allow"
        ):
            deps_kwargs["tenant_id"] = tenant_id
        behavior = self._agent_behavior_kwargs(tenant_id, agent_name)
        for name, value in behavior.items():
            if name in deps_cls.model_fields:
                deps_kwargs[name] = value
        if "multimodal_generation_enabled" in deps_cls.model_fields:
            deps_kwargs["multimodal_generation_enabled"] = behavior.get(
                "visual_analysis_enabled", True
            )

        import inspect

        constructor = inspect.signature(agent_cls.__init__).parameters
        collaborators: Dict[str, Any] = {}
        if "search_fn" in constructor:

            async def search_fn(query: str, tenant_id: str):
                grounding = await self._resolve_answer_search_results(
                    query, tenant_id, None, top_k=10
                )
                return grounding.hits

            collaborators["search_fn"] = search_fn
        if "config_manager" in constructor:
            collaborators["config_manager"] = self._config_manager
        if "memory_manager_factory" in constructor:
            collaborators["memory_manager_factory"] = self._tenant_memory
        agent = agent_cls(deps=deps_cls(**deps_kwargs), **collaborators)
        if agent._config_manager is None:
            agent.bind_config_manager(self._config_manager)
        from cogniverse_foundation.telemetry.manager import get_telemetry_manager

        agent.telemetry_manager = get_telemetry_manager()
        return agent, typed_input_from_context(
            input_cls, query=query, tenant_id=tenant_id, context=context
        )

    async def _execute_search_task(
        self,
        query: str,
        tenant_id: str,
        top_k: int,
        conversation_history: Optional[List[Dict[str, str]]] = None,
        enrichment: Optional[Dict[str, Any]] = None,
        context: Optional[Dict[str, Any]] = None,
        query_rewrite_timeout_s: Optional[float] = None,
        modality: str = "video",
        search_deadline: Optional[float] = None,
        agent_name: str = "search_agent",
        filters: Optional[Dict[str, str]] = None,
    ) -> Dict[str, Any]:
        """Search ``query`` on the tenant's default profile for ``modality``
        (the source the gateway routed it to), answering as ``agent_name``,
        the search agent the request was dispatched to. Every hit holds each
        field of ``filters`` at its value.

        ``search_deadline`` is the ``time.monotonic()`` instant the caller's
        budget ends; an ensemble returns the legs finished by then and names
        the rest as timed out."""
        # Drift surfaces as a logged warning here; CNI is the kernel deny.
        await asyncio.to_thread(self.consult_egress_policy, "search_agent")
        await asyncio.to_thread(self._verify_egress, "search_agent", tenant_id)

        from cogniverse_agents.search_agent import (
            SearchInput,
        )

        # One LM round trip stands between the caller and its results, and it
        # is held to what a rewrite through the router measurably costs. The
        # grounding remainder still caps it, so a caller with less time than
        # that gets the smaller of the two.
        if query_rewrite_timeout_s is None:
            query_rewrite_timeout_s = dispatched_query_rewrite_budget_s(
                await self._grounding_search_budget_s(tenant_id)
            )

        # Rewrite query using conversation history to resolve anaphoric references.
        # If the DSPy rewriter fails (e.g., no LM configured), propagate with
        # a clear error rather than silently searching with the unresolved query.
        resolved_query = query
        if conversation_history:
            resolved_query = await self._rewrite_query_with_history(
                query, conversation_history
            )
            if resolved_query != query:
                logger.info(f"Query rewritten: '{query}' -> '{resolved_query}'")

        enrichment = enrichment or {}
        profile = await self._resolve_search_profile(
            enrichment.get("profiles"), tenant_id, modality
        )
        if profile is None:
            return {
                "status": "success",
                "agent": agent_name,
                "message": f"No {modality} content indexed for tenant '{tenant_id}'",
                "results_count": 0,
                "results": [],
            }

        # _get_search_agent builds SearchAgent on a cache miss — a synchronous
        # get_system_config Vespa read + query-encoder init in __init__; offload
        # the whole call so the first search per profile doesn't stall the loop.
        search_agent = await asyncio.to_thread(
            self._get_search_agent, profile, tenant_id
        )
        # Apply the dispatcher's per-request artefact overlay so the
        # canary/variant prompts shape the SearchAgent's DSPy call. Without
        # this, the overlay sits in context unread.
        self._apply_artefact_overlay(search_agent, context)

        routing_cfg = await asyncio.to_thread(
            self._config_manager.get_routing_config, tenant_id
        )
        input_data = SearchInput(
            query=resolved_query,
            tenant_id=tenant_id,
            modality=modality,
            top_k=top_k,
            rewrite_query=routing_cfg.search_query_rewrite,
            enhanced_query=enrichment.get("enhanced_query"),
            entities=enrichment.get("entities") or [],
            relationships=enrichment.get("relationships") or [],
            query_variants=enrichment.get("query_variants") or [],
            profiles=enrichment.get("profiles"),
            query_rewrite_timeout_s=query_rewrite_timeout_s,
            deadline_s=(
                None
                if search_deadline is None
                else max(search_deadline - time.monotonic(), 0.0)
            ),
            rlm=(context or {}).get("rlm"),
            filters=dict(filters or {}),
        )

        # Bind the tenant-routed LM so the SearchAgent's DSPy query enhancement
        # honors the tenant's SEMANTIC_ROUTER tier on this direct-dispatch path,
        # not the process-global default.
        from cogniverse_foundation.config.semantic_router import (
            routed_lm_context_for_async,
        )

        session_id = context.get("session_id") if context else None
        routed_lm = await routed_lm_context_for_async(
            self._config_manager, tenant_id, "search_agent"
        )
        with routed_lm:
            with self._session_context(search_agent, tenant_id, session_id):
                output = await search_agent.process(input_data)

        result_list = output.results
        result_count = len(result_list)

        # The reply names the question as the caller asked it; the rewrite the
        # search ran is reported under query_rewrite.
        if result_count > 0:
            message = f"Found {result_count} results for '{query}'"
        else:
            message = f"No results found for '{query}'"

        response: Dict[str, Any] = {
            "status": "success",
            "agent": agent_name,
            "message": message,
            "results_count": result_count,
            "results": result_list,
            "profile": output.profile or profile,
            "profiles": list(output.profiles or []),
            "degraded_profiles": list(output.degraded_profiles),
            # The rewrite is search metadata, reported under its own key
            # rather than as a top-level field of the gateway's response.
            "query_rewrite": {
                "enhanced_query": output.enhanced_query,
                "degraded": output.degraded_query_rewrite,
            },
            "search_mode": output.search_mode,
            # The source the search ran over.
            "modality": output.modality,
            # The search's telemetry span, which a client annotates to rate
            # the results (None when telemetry is off).
            "span_id": output.span_id,
        }

        # Multi-turn contract: whenever conversation_history was supplied we
        # ran the rewriter, so expose both the original and the resolved query
        # in the response — even when they match. Callers can diff the two to
        # see whether the rewriter actually changed anything.
        if conversation_history:
            response["original_query"] = query
            response["rewritten_query"] = resolved_query

        return response

    def _build_answer_agent(
        self, agent_cls: Any, deps_cls: Any, agent_name: str, tenant_id: str
    ) -> Any:
        """Construct an answer agent for ``tenant_id``.

        Blocking: it reads the tenant's agent config from the config store, and
        the agent resolves its LM endpoint and builds its DSPy modules. Callers
        on the event loop run it in a worker thread.
        """
        from cogniverse_foundation.telemetry.manager import get_telemetry_manager

        deps = deps_cls(
            tenant_id=tenant_id, **self._agent_behavior_kwargs(tenant_id, agent_name)
        )
        agent = agent_cls(deps=deps, config_manager=self._config_manager)
        # Each run is traced in the agent's process span.
        agent.telemetry_manager = get_telemetry_manager()
        return agent

    def _agent_behavior_kwargs(self, tenant_id: str, agent_name: str) -> Dict[str, Any]:
        """Per-tenant thinking/visual toggles for an answer agent's Deps.

        Reads the tenant's persisted ``AgentConfig`` (set via
        ``ConfigManager.set_agent_config``) and threads ``thinking_enabled`` /
        ``visual_analysis_enabled`` into the agent's Deps. Returns an empty dict
        — so the Deps field defaults apply — when no per-tenant config is set.
        A config that cannot be read raises, so no agent is built without the
        tenant's toggles.
        """
        from cogniverse_foundation.config.agent_config import AgentConfig

        cfg = self._config_manager.get_agent_config(tenant_id, agent_name)
        # get_agent_config is typed Optional[AgentConfig]; anything else (None,
        # or a test double that doesn't honor the contract) means no per-tenant
        # override, so the Deps field defaults apply.
        if not isinstance(cfg, AgentConfig):
            return {}
        return {
            "thinking_enabled": cfg.thinking_enabled,
            "visual_analysis_enabled": cfg.visual_analysis_enabled,
        }

    @staticmethod
    def _grounding_modalities(
        query: str, context: Optional[Dict[str, Any]]
    ) -> List[str]:
        """The modalities this request grounds against.

        The router's own decision when the request came through it, otherwise
        the model-independent branch of that same classifier — so a directly
        dispatched answer never applies a second heuristic, and the answer path
        never loads GLiNER. Empty means the query names no modality, which
        grounds on every servable profile.
        """
        from cogniverse_agents.gateway_agent import detected_modalities

        routed = (context or {}).get("detected_modalities")
        if isinstance(routed, (list, tuple)) and routed:
            return [str(modality) for modality in routed]
        return detected_modalities([], query)

    def _servable_grounding_profiles(
        self, tenant_id: str, modalities: List[str]
    ) -> GroundingCandidates:
        """The tenant's servable profiles, and the ones awaiting a schema.

        The servable set ``GET /search/profiles`` advertises, so an answer is
        grounded in exactly what this tenant can serve. A profile whose
        embedding service resolves but whose tenant schema is not deployed is
        reported separately rather than searched: searching it reads an
        application that does not carry its documents. No modality signal means
        every profile qualifies. Blocking (config + schema registry reads) —
        the caller offloads it.
        """
        from cogniverse_foundation.config.unified_config import (
            PROFILE_SCHEMA_NOT_DEPLOYED,
            PROFILE_SERVABLE,
        )
        from cogniverse_synthetic.utils.profile_servability import (
            tenant_profile_servability,
        )

        rows = tenant_profile_servability(self._config_manager, tenant_id)
        servable = [row.name for row in rows if row.state == PROFILE_SERVABLE]
        undeployed = [
            row.name for row in rows if row.state == PROFILE_SCHEMA_NOT_DEPLOYED
        ]
        if not modalities:
            return GroundingCandidates(servable, servable, undeployed, undeployed)
        wanted = set(modalities)
        of_modality = [
            row for row in rows if (row.profile.type or "").lower() in wanted
        ]
        return GroundingCandidates(
            [row.name for row in of_modality if row.state == PROFILE_SERVABLE],
            servable,
            [
                row.name
                for row in of_modality
                if row.state == PROFILE_SCHEMA_NOT_DEPLOYED
            ],
            undeployed,
        )

    async def _grounding_plan(
        self,
        query: str,
        tenant_id: str,
        enrichment: Dict[str, Any],
        context: Optional[Dict[str, Any]],
    ) -> GroundingPlan:
        """What this request grounds on, and the state that explains it."""
        requested = [
            name for name in (enrichment.get("profiles") or []) if isinstance(name, str)
        ]
        if requested:
            return GroundingPlan((), tuple(requested), GROUNDING_SEARCHED)

        modalities = tuple(self._grounding_modalities(query, context))
        candidates = await asyncio.to_thread(
            self._servable_grounding_profiles, tenant_id, list(modalities)
        )
        if candidates.matching:
            return GroundingPlan(
                modalities,
                tuple(candidates.matching),
                GROUNDING_SEARCHED,
                tuple(candidates.undeployed_of_modality),
            )
        # A profile the tenant configured but never deployed is not "serves no
        # such content": it is a deployment the operator still owes, and
        # searching it would answer from an application without its documents.
        if candidates.undeployed_of_modality:
            return GroundingPlan(
                modalities,
                (),
                GROUNDING_NO_DEPLOYED_SCHEMA_FOR_PROFILE,
                tuple(candidates.undeployed_of_modality),
            )
        if candidates.servable:
            return GroundingPlan(modalities, (), GROUNDING_NO_PROFILE_FOR_MODALITY)
        if candidates.undeployed:
            return GroundingPlan(
                modalities,
                (),
                GROUNDING_NO_DEPLOYED_SCHEMA_FOR_PROFILE,
                tuple(candidates.undeployed),
            )

        default_profile = await asyncio.to_thread(
            self._tenant_default_profile, tenant_id
        )
        if default_profile:
            return GroundingPlan(
                modalities, (default_profile,), GROUNDING_TENANT_DEFAULT_PROFILE
            )
        return GroundingPlan(modalities, (), GROUNDING_NO_SERVABLE_PROFILE)

    async def _resolve_answer_search_results(
        self,
        query: str,
        tenant_id: str,
        context: Optional[Dict[str, Any]],
        top_k: int,
    ) -> AnswerGrounding:
        """Grounding for an answer agent (detailed report / summary).

        Grounding these agents in real hits is what makes the answer reflect
        the corpus (and lets keyframes reach the answer LLM). Results the
        caller already threaded through ``context["search_results"]`` win; the
        fallback searches the tenant's servable profiles that carry the routed
        modality, so a tenant serving only documents is grounded in its
        documents rather than in a video profile it never deployed.

        The returned state distinguishes the outcomes an answer must not
        conflate: profiles searched, no servable profile for this modality,
        and a search dependency that is down (degrades to no hits, logged, so
        an unrelated backend outage does not fail a plain conversational ask).
        """
        if context:
            threaded = context.get("search_results")
            if isinstance(threaded, list):
                hits = [_flatten_search_hit(h) for h in threaded if isinstance(h, dict)]
                if hits:
                    return AnswerGrounding(hits=hits, state=GROUNDING_THREADED)
        enrichment = {}
        if context:
            enrichment = {
                k: context[k]
                for k in (
                    "enhanced_query",
                    "entities",
                    "relationships",
                    "query_variants",
                    "profiles",
                )
                if context.get(k)
            }
        try:
            plan = await self._grounding_plan(query, tenant_id, enrichment, context)
        except Exception as exc:
            logger.warning(
                "Grounding profile resolution failed for tenant %s: %r",
                tenant_id,
                exc,
            )
            raise AnswerGroundingUnavailable(
                tenant_id, f"profile resolution failed: {exc!r}"
            ) from exc
        modalities, profiles, state = plan.modalities, list(plan.profiles), plan.state
        if not profiles:
            return AnswerGrounding(
                hits=[],
                state=state,
                modalities=modalities,
                undeployed_profiles=plan.undeployed_profiles,
            )
        try:
            budget_s = await self._grounding_search_budget_s(tenant_id)
        except ValueError:
            raise
        except Exception as exc:
            logger.warning(
                "Answer-agent grounding for tenant %s could not read its search "
                "budget: %r",
                tenant_id,
                exc,
            )
            raise AnswerGroundingUnavailable(
                tenant_id, f"search budget read failed: {exc!r}", tuple(profiles)
            ) from exc
        try:
            # The legs of the search stop at the budget's end, so one slow leg
            # degrades instead of failing the grounding; the timeout still
            # bounds what runs before them.
            search = await asyncio.wait_for(
                self._execute_search_task(
                    query,
                    tenant_id,
                    top_k=top_k,
                    enrichment={**enrichment, "profiles": profiles},
                    context=context,
                    query_rewrite_timeout_s=dispatched_query_rewrite_budget_s(budget_s),
                    search_deadline=time.monotonic() + budget_s,
                ),
                timeout=budget_s,
            )
        except asyncio.TimeoutError as exc:
            logger.warning(
                "Answer-agent grounding search for tenant %s exceeded its %.1fs "
                "budget over profiles %s",
                tenant_id,
                budget_s,
                profiles,
            )
            raise AnswerGroundingUnavailable(
                tenant_id,
                f"search exceeded its {budget_s:.1f}s budget",
                tuple(profiles),
            ) from exc
        except Exception as exc:
            logger.warning(
                "Answer-agent grounding search failed for tenant %s: %r",
                tenant_id,
                exc,
            )
            raise AnswerGroundingUnavailable(
                tenant_id, f"search failed: {exc!r}", tuple(profiles)
            ) from exc
        degraded = tuple(
            (str(entry["profile"]), str(entry["reason"]))
            for entry in search.get("degraded_profiles") or []
            if isinstance(entry, dict)
        )
        searched = [
            name
            for name in (search.get("profiles") or profiles)
            if isinstance(name, str)
        ]
        rewrite_degraded = (search.get("query_rewrite") or {}).get("degraded") or None
        return AnswerGrounding(
            hits=[
                _flatten_search_hit(h)
                for h in search.get("results", [])
                if isinstance(h, dict)
            ],
            state=(
                GROUNDING_SEARCHED_DEGRADED if degraded or rewrite_degraded else state
            ),
            modalities=modalities,
            profiles=tuple(searched),
            degraded_profiles=degraded,
            degraded_query_rewrite=rewrite_degraded,
            undeployed_profiles=plan.undeployed_profiles,
        )

    async def _resolve_search_profile(
        self, requested: Optional[List[Any]], tenant_id: str, modality: str = "video"
    ) -> Optional[str]:
        """The profile a search runs on: the first requested, else the tenant's
        default ``modality`` profile; refuses a video search with neither, and
        returns None for another modality the tenant has no profile for.

        The searched profile is the SearchAgent's own ``active_profile``
        (deps.profile), so it has to reach _get_search_agent: SearchInput.
        profiles alone changes only the reported name. Extra requested
        profiles fan out from there as an ensemble.
        """
        names = [name for name in (requested or []) if isinstance(name, str)]
        profile = (
            names[0]
            if names
            else await asyncio.to_thread(
                self._tenant_default_profile, tenant_id, modality
            )
        )
        if not profile and modality != "video":
            return None
        if not profile:
            raise ValueError(
                f"No profile specified on the request and tenant {tenant_id!r} "
                "has no configured default video profile."
            )
        return profile

    def _tenant_default_profile(
        self, tenant_id: str, modality: str = "video"
    ) -> Optional[str]:
        """The tenant's default profile for ``modality``, through the shared
        resolver.

        Upload, search and this dispatcher must land on the same name: a
        tenant that set ``backend.default_profiles.video.profile`` while
        ``active_video_profile`` still named another profile ingested into
        one corpus and queried another. Blocking, for the same reason
        ``_tenant_config_value`` is.
        """
        from cogniverse_foundation.config.utils import (
            get_config,
            resolve_default_profile,
        )

        return resolve_default_profile(
            get_config(tenant_id=tenant_id, config_manager=self._config_manager),
            modality,
        )

    def _tenant_config_value(self, tenant_id: str, key: str) -> Any:
        """One tenant config value. Blocking: ``get_config`` is lazy and the
        read itself runs the ensure-chain of config-store reads, so callers
        on the event loop offload this call, not just ``get_config``."""
        from cogniverse_foundation.config.utils import get_config

        return get_config(tenant_id=tenant_id, config_manager=self._config_manager).get(
            key
        )

    async def _grounding_search_budget_s(self, tenant_id: str) -> float:
        """Seconds an answer agent's grounding search may take.

        Shipped configuration owns the value; a deployment whose config omits
        it has no ceiling to enforce, which is a misconfiguration rather than a
        reason to search unbounded.
        """
        budget = await asyncio.to_thread(
            self._tenant_config_value, tenant_id, GROUNDING_SEARCH_TIMEOUT_KEY
        )
        if budget is None:
            raise ValueError(
                f"{GROUNDING_SEARCH_TIMEOUT_KEY!r} is not configured; answer "
                "grounding has no search budget to enforce."
            )
        return float(budget)

    def _get_search_agent(self, profile: str, tenant_id: str):
        """Return the SearchAgent cached for a tenant's profile. SearchAgent is
        heavyweight (query encoder, schema loader, backend) so we avoid
        re-instantiating on every dispatch. The profile is resolved from the
        tenant's config, which carries the tenant's own profiles."""
        from cogniverse_agents.search_agent import SearchAgent, SearchAgentDeps

        agents = self._search_agent_cache.get(tenant_id)
        if agents is not None and profile in agents:
            return agents[profile]
        with self._search_agent_cache_lock:
            # Double-check: a concurrent thread may have built it while we
            # waited on the lock — otherwise N first-touches each run the full
            # SearchAgent build (encoder init + Vespa get_system_config read).
            agents = self._search_agent_cache.set_if_absent(tenant_id, {})
            agent = agents.get(profile)
            if agent is None:
                # SearchAgentDeps.backend_url defaults to "http://localhost" if
                # not set — that's the pod itself, never Vespa. Read the real
                # backend URL from system config, same as the capability-based
                # dispatch path above.
                system_config = self._config_manager.get_system_config()
                agent = SearchAgent(
                    deps=SearchAgentDeps(
                        profile=profile,
                        tenant_id=tenant_id,
                        backend_url=system_config.backend_url,
                        backend_port=system_config.backend_port,
                    ),
                    schema_loader=self._schema_loader,
                    config_manager=self._config_manager,
                )
                # Each search runs in its own span, which records the query
                # and results and whose id the response carries for ratings.
                from cogniverse_foundation.telemetry.manager import (
                    get_telemetry_manager,
                )

                agent.telemetry_manager = get_telemetry_manager()
                agents[profile] = agent
            return agent

    async def _code_search(self, query: str, tenant_id: str) -> List[Dict[str, Any]]:
        """Code-context search for the coding agent on the tenant's default code
        profile.

        Returns ``[]`` for a tenant that selects no code profile or has not
        deployed its schema, which has no indexed code. Any other failure raises
        ``CodeContextUnavailable`` with the cause chained. The SearchService
        build + search (encoder inference + Vespa HTTP) run off the event loop.
        """
        from cogniverse_agents.search.service import SearchService
        from cogniverse_foundation.config.utils import (
            get_config,
            resolve_default_profile,
        )

        profile: Optional[str] = None

        def _run() -> List[Dict[str, Any]]:
            nonlocal profile
            cfg = get_config(tenant_id=tenant_id, config_manager=self._config_manager)
            profile = resolve_default_profile(cfg, "code")
            if profile is None:
                return []
            svc = SearchService(
                config=cfg,
                config_manager=self._config_manager,
                schema_loader=self._schema_loader,
            )
            return [
                r.to_dict()
                for r in svc.search(
                    query=query,
                    profile=profile,
                    tenant_id=tenant_id,
                    top_k=10,
                )
            ]

        try:
            return await asyncio.to_thread(_run)
        except SchemaNotDeployedError as exc:
            logger.info("Tenant %s has no indexed code: %s", tenant_id, exc)
            return []
        except Exception as exc:
            raise CodeContextUnavailable(tenant_id, profile, exc) from exc

    async def _code_definitions(
        self, names: Sequence[str], file_paths: Sequence[str], tenant_id: str
    ) -> Dict[str, List[Dict[str, Any]]]:
        """The definitions of each of ``names`` in the tenant's default code
        profile, whole and by exact name, those in ``file_paths`` first.

        One query covers the files and one per name the rest of the tenant's
        code, all at once; none encodes anything. A tenant without indexed code
        has no definitions; a failed query raises.
        """
        from cogniverse_core.registries.backend_registry import (
            BackendRegistry,
            leased_backend,
        )
        from cogniverse_foundation.config.utils import (
            get_config,
            resolve_default_profile,
        )
        from cogniverse_vespa._yql import yql_quote

        def schema() -> Optional[str]:
            cfg = get_config(tenant_id=tenant_id, config_manager=self._config_manager)
            profile = resolve_default_profile(cfg, "code")
            if profile is None:
                return None
            return cfg.get("backend", {})["profiles"][profile]["schema_name"]

        def backend() -> Any:
            return BackendRegistry.get_instance().get_search_backend(
                name=self._config_manager.get_system_config().search_backend,
                config_manager=self._config_manager,
                schema_loader=self._schema_loader,
            )

        def rows(where: str, hits: int) -> List[Dict[str, Any]]:
            with leased_backend(backend) as leased:
                return leased.query_metadata_documents(
                    schema=code_schema,
                    tenant_id=tenant_id,
                    yql=f"select {', '.join(CODE_DEFINITION_FIELDS)} "
                    f"from {code_schema} where {where}",
                    hits=hits,
                )

        def any_of(field: str, values: Sequence[str]) -> str:
            terms = (f"{field} contains {yql_quote(value)}" for value in values)
            return f"({' or '.join(terms)})"

        code_schema = await asyncio.to_thread(schema)
        if code_schema is None or not names:
            return {name: [] for name in names}
        in_files = (
            f"{any_of('chunk_name', names)} and {any_of('file_path', file_paths)}"
        )
        batches = await asyncio.gather(
            asyncio.to_thread(rows, in_files, CODE_DEFINITION_FILE_ROWS),
            *(
                asyncio.to_thread(
                    rows, any_of("chunk_name", [name]), CODE_DEFINITION_ROWS
                )
                for name in names
            ),
        )
        return whole_definitions(names, [row for batch in batches for row in batch])

    async def _resolve_history_query(
        self, query: str, conversation_history: Optional[List[Dict[str, str]]]
    ) -> str:
        """Rewrite an anaphoric query against conversation history, or return it
        unchanged when there is none. Lets the image / audio / document /
        deep-research branches — which don't natively consume history — still
        resolve a follow-up like "more of those" against the prior turn, the
        same way the search branch does internally."""
        if not conversation_history:
            return query
        return await self._rewrite_query_with_history(query, conversation_history)

    async def _rewrite_query_with_history(
        self, query: str, conversation_history: List[Dict[str, str]]
    ) -> str:
        """Resolve a query's references to the conversation history.

        A query ``needs_history_rewrite`` finds standalone is returned as
        asked, with no LM call. Otherwise ``ConversationalQueryRewriteModule``
        first decides whether the query refers back to the conversation: a
        self-contained query is returned verbatim; only a ``refers_back``
        decision returns the rewritten query. Raises on LM failure and on a
        ``refers_back`` decision with no rewritten query — callers must
        handle explicitly.
        """
        from cogniverse_agents.search_agent import (
            SELF_CONTAINED,
            ConversationalQueryRewriteModule,
            needs_history_rewrite,
        )

        if not needs_history_rewrite(query):
            return query

        if self._query_rewriter is None:
            self._query_rewriter = ConversationalQueryRewriteModule()

        history_lines = []
        for turn in conversation_history[-5:]:
            role = turn.get("role", "user")
            content = (turn.get("content") or "")[:200]
            history_lines.append(f"{role}: {content}")
        history_text = "\n".join(history_lines)

        result = await self._query_rewriter.acall(
            query=query, conversation_history=history_text
        )
        if result.refers_to_history == SELF_CONTAINED:
            return query
        rewritten = (result.rewritten_query or "").strip()
        if not rewritten:
            raise ValueError(
                f"Conversational rewrite decided {query!r} refers back to the "
                "conversation but returned no rewritten query"
            )
        return rewritten

    def _get_rail_chains(self, tenant_id: str):
        """Build and cache the (input, output) content-rail chains per tenant.

        Loads the ``rails`` block from config (config.json / ConfigStore) and
        compiles it into RailChains once per tenant. Returns ``None`` when
        rails are absent or disabled. A config that cannot be read or does
        not compile raises and is not cached, so the tenant's rails are never
        dropped by a failed read. Rails are enforced at the gateway — the
        request front door — so internal agent-to-agent calls aren't gated.
        """
        entry = self._rail_chains_cache.get(tenant_id)
        if entry is not None:
            return entry.chains
        with self._rail_chains_cache_lock:
            # Double-check under the lock — a concurrent to_thread first-touch
            # for the same tenant otherwise re-runs the get_config Vespa read
            # and chain compile.
            entry = self._rail_chains_cache.get(tenant_id)
            if entry is not None:
                return entry.chains
            from cogniverse_core.agents.rails import RailsConfig
            from cogniverse_foundation.config.utils import get_config

            chains: Optional[tuple] = None
            rails_cfg = get_config(tenant_id, self._config_manager).get("rails", {})
            if rails_cfg:
                rc = RailsConfig(**rails_cfg)
                if rc.enabled:
                    chains = (rc.build_input_chain(), rc.build_output_chain())
            return self._rail_chains_cache.set_if_absent(
                tenant_id, _RailChainsEntry(chains)
            ).chains

    async def _execute_gateway_task(
        self,
        query: str,
        context: Dict[str, Any],
        tenant_id: str,
        top_k: int = 10,
    ) -> Dict[str, Any]:
        """Route query through GatewayAgent for triage (``_triaged_reply``),
        then record the request with every fallback it ran on
        (``record_gateway_request``)."""
        started_ns = time.time_ns()
        with collecting_degradations() as degradations:
            final = await self._triaged_reply(query, context, tenant_id, top_k)
            self.record_gateway_request_span(
                tenant_id,
                query,
                (final.get("gateway") or {}).get("routed_to"),
                degradations,
                started_ns,
            )
        return final

    def is_gateway_agent(self, agent_name: str) -> bool:
        """Whether ``agent_name`` is run as the gateway."""
        agent = self._registry.get_agent(agent_name)
        return bool(agent) and agent_runner(agent_name) == GATEWAY

    async def streams_its_dispatch(self, agent_name: str) -> bool:
        """Whether a stream of ``agent_name`` is its dispatch as events: the
        gateway's whole request, or the reply of an agent another process
        serves, which arrives whole."""
        if self.is_gateway_agent(agent_name):
            return True
        agent = self._registry.get_agent(agent_name)
        return agent is not None and await self._how_run(agent, agent_name) == ELSEWHERE

    @staticmethod
    def record_gateway_request_span(
        tenant_id: str,
        query: str,
        routed_to: Optional[str],
        degradations: Sequence[Degradation],
        started_ns: int,
    ) -> None:
        """Record a gateway request that got its reply on a
        ``cogniverse.gateway_request`` span, with the fallbacks it ran on. A
        span that cannot be recorded is logged and the reply stands."""
        from cogniverse_foundation.telemetry.manager import get_telemetry_manager

        try:
            record_gateway_request(
                get_telemetry_manager(),
                tenant_id=tenant_id,
                query=query,
                routed_to=routed_to,
                degradations=list(degradations),
                started_ns=started_ns,
            )
        except Exception as exc:
            logger.warning(
                "Gateway request span not recorded for tenant %s: %s: %s",
                tenant_id,
                type(exc).__name__,
                exc,
            )

    async def _triaged_reply(
        self,
        query: str,
        context: Dict[str, Any],
        tenant_id: str,
        top_k: int,
    ) -> Dict[str, Any]:
        """The gateway's reply for ``query``.

        Simple queries are dispatched directly to the target execution agent.
        A query that names several media, asks for a detailed report, needs
        several steps, or asks for a summary the gateway is unsure of, is
        searched as typed and its further searches planned from what that
        found. Content rails run here (the front door): input rails on the
        incoming query, output rails on the final response.

        ``context["answer"]`` ``never`` replies with the hits of the sources
        the query is about, whatever the router decided, and calls neither the
        planner nor the writer. ``always`` has every search answered.

        ``context["route"]`` fixes the source, the form of reply, or both: the
        gateway takes each as decided (``fixed`` under ``router_decision`` and
        ``form_decision``) and asks its router for the rest. The agent is the
        one the tenant's routes name, as for any request. A fixed source is
        searched alone, with no source beside it.

        While something reads the request's progress, the hits a plan or an
        answer is still made from, and the answer's sentences, are shown as
        they are ready (``ReplyProgress``), unless output rails have to check
        the finished reply first.
        """
        answer = answer_setting(context)
        # Consult + verify routing_agent egress policy at dispatch.
        await asyncio.to_thread(self.consult_egress_policy, "routing_agent")
        await asyncio.to_thread(self._verify_egress, "routing_agent", tenant_id)

        from cogniverse_core.agents.rails import RailBlockedError

        # _get_rail_chains does a get_config Vespa read on its first call per
        # tenant (then caches) — offload so the gateway path doesn't stall.
        rail_chains = await asyncio.to_thread(self._get_rail_chains, tenant_id)
        if rail_chains is not None:
            try:
                rail_chains[0].check({"query": query})
            except RailBlockedError as exc:
                logger.info(
                    "Request blocked by input rail '%s': %s", exc.rail_name, exc.reason
                )
                return {
                    "status": "blocked",
                    "agent": "gateway_agent",
                    "rail": exc.rail_name,
                    "reason": exc.reason,
                    "message": f"Request blocked by {exc.rail_name}",
                }

        from cogniverse_agents.gateway_agent import (
            GatewayInput,
            first_searched_source,
        )

        gateway_agent = await self._get_or_build_gateway_agent(tenant_id)
        self._read_served_sources_early(tenant_id)

        source, form = fixed_route(context)
        input_data = GatewayInput(
            query=query, tenant_id=tenant_id, source=source, form=form
        )
        # Front-door rails already run in the dispatcher, so the direct
        # implementation hop stays intentional here.
        result = await gateway_agent._process_impl(input_data)

        progress = ReplyProgress(
            held=rail_chains is not None and len(rail_chains[1]) > 0
        )
        routed_to = result.routed_to
        if answer == "never":
            source, final = await self._searched_as_typed(
                result, query, context, tenant_id, top_k
            )
            routed_to = (await self._tenant_routes(tenant_id)).agent(source)
        elif wants_deep_synthesis(context):
            final = await self._execute_planned_search(
                result,
                gateway_agent.sources_of,
                query,
                context,
                tenant_id,
                top_k,
                progress,
                deep=True,
            )
            routed_to = await self._planner_name(tenant_id) or (
                await self._tenant_routes(tenant_id)
            ).agent(first_searched_source(result.modality, result.detected_modalities))
        elif result.complexity == "complex":
            final = await self._execute_planned_search(
                result,
                gateway_agent.sources_of,
                query,
                context,
                tenant_id,
                top_k,
                progress,
                always_written=answer == "always"
                or (
                    result.generation_type == "summary"
                    and result.steps_decision != "several"
                ),
            )
        elif (
            answer == "always" or result.wants_decision == "answer"
        ) and result.generation_type == "raw_results":
            final = await self._execute_planned_search(
                result,
                gateway_agent.sources_of,
                query,
                context,
                tenant_id,
                top_k,
                progress,
                answer_first=True,
            )
        else:
            routed_to, registered = await self._registered_route(
                tenant_id, result.modality, result.generation_type, result.routed_to
            )
            final = await self._routed_reply(
                result,
                routed_to,
                result.generation_type,
                query,
                context,
                tenant_id,
                top_k,
                agent=registered,
            )

        # Gateway triage is stamped under "gateway" on both paths so a caller can
        # always read how the query was classified and where it was routed.
        final["gateway"] = {
            "complexity": result.complexity,
            "modality": result.modality,
            "generation_type": result.generation_type,
            "routed_to": routed_to,
            "confidence": result.confidence,
            "fast_path_confidence_threshold": result.fast_path_confidence_threshold,
            "gliner_threshold": result.gliner_threshold,
            "router_decision": result.router_decision,
            "steps_decision": result.steps_decision,
            "wants_decision": result.wants_decision,
            "form_decision": result.form_decision,
            "step_decision": result.step_decision,
            "step_agent": result.step_agent,
        }

        # Output rails on the final user-facing response (front-door exit).
        if rail_chains is not None and isinstance(final, dict):
            try:
                rail_chains[1].check(final)
            except RailBlockedError as exc:
                logger.info(
                    "Response blocked by output rail '%s': %s",
                    exc.rail_name,
                    exc.reason,
                )
                return {
                    "status": "blocked",
                    "agent": "gateway_agent",
                    "rail": exc.rail_name,
                    "reason": exc.reason,
                    "message": f"Response blocked by {exc.rail_name}",
                }
        return final

    @staticmethod
    def _sources_asked_about(result: Any) -> Tuple[str, ...]:
        """The sources the gateway read in a query (``sources_asked_about``)."""
        from cogniverse_agents.gateway_agent import sources_asked_about

        return sources_asked_about(result.modality, result.detected_modalities)

    async def _planner_name(self, tenant_id: str) -> Optional[str]:
        """The registered agent that plans ``tenant_id``'s searches
        (``TenantRoutes.declaring``), the agent a planned request is routed
        to; None when the tenant has none."""
        from cogniverse_agents.search_plan_agent import SearchPlanAgent

        planner = (await self._tenant_routes(tenant_id)).declaring(
            SEARCH_PLAN_CAPABILITY, SearchPlanAgent
        )
        return None if planner is None else planner.name

    async def _searched_as_typed(
        self,
        result: Any,
        query: str,
        context: Dict[str, Any],
        tenant_id: str,
        top_k: int,
    ) -> Tuple[str, Dict[str, Any]]:
        """``(source, reply)`` of ``query`` searched as typed in the sources
        it is about, together: ``source`` is the one the reply is routed to,
        the others are searched beside it. When that one's search fails the
        others still reply, with the failure in ``searched_with``; the last
        one's failure raises."""
        routes = await self._tenant_routes(tenant_id)
        about = [
            source for source in self._sources_asked_about(result) if source != "wiki"
        ] or ["wiki"]
        failed: List[Dict[str, Any]] = []
        while True:
            source, *others = about
            searcher = routes.agent(source)
            try:
                reply = await self._routed_reply(
                    result.model_copy(update={"modality": source}),
                    searcher,
                    "raw_results",
                    query,
                    context,
                    tenant_id,
                    top_k,
                    also=tuple(others),
                    agent=self._registry.get_agent(searcher),
                )
            except TaskCancelled:
                raise
            except Exception as exc:
                if not others:
                    raise
                reason = f"{source} search failed: {type(exc).__name__}: {exc}"
                logger.warning(
                    "%s search degraded for tenant %s; replying from %s: %s",
                    source.capitalize(),
                    tenant_id,
                    ", ".join(others),
                    reason,
                )
                record_degradation(search_beside_degraded_reason(source, False), reason)
                failed.append({"source": source, "degraded": reason})
                about = others
                continue
            if failed:
                reply["searched_with"] = [*failed, *reply.get("searched_with", ())]
            return source, reply

    async def _routed_reply(
        self,
        result: Any,
        routed_to: str,
        generation_type: str,
        query: str,
        context: Dict[str, Any],
        tenant_id: str,
        top_k: int,
        also: Tuple[str, ...] = (),
        agent: Optional[AgentEndpoint] = None,
    ) -> Dict[str, Any]:
        """The gateway's reply for a query run on ``routed_to``, the agent of
        its routed source (``agent`` is its registration when the caller
        holds it), with the sources searched beside it: those of
        ``also``, those the router was torn between, and the next-ranked one
        when too little in the query told the gateway its source. None when
        the request fixed its source."""
        from cogniverse_agents.gateway_agent import sources_searched_beside

        conversation_history = context.get("conversation_history", [])
        enrichment = {
            k: context[k]
            for k in (
                "enhanced_query",
                "entities",
                "relationships",
                "query_variants",
                "profiles",
            )
            if k in context
        }
        beside = (
            ()
            if result.router_decision == FIXED_DECISION
            else await self._sources_beside(
                result.modality,
                tenant_id,
                tuple(
                    source
                    for source in dict.fromkeys(
                        (
                            *also,
                            *sources_searched_beside(
                                result.modality,
                                result.router_decision,
                                result.router_probabilities,
                            ),
                            result.next_source,
                        )
                    )
                    if source not in (None, result.modality)
                ),
            )
        )
        routed_modalities = getattr(result, "detected_modalities", None)
        modalities = (
            list(routed_modalities)
            if isinstance(routed_modalities, (list, tuple))
            else []
        )
        if generation_type != "raw_results":
            # An answer grounds on the sources a search would read beside
            # the routed one, after the routed source.
            added = [source for source in beside if source not in modalities]
            if added:
                modalities = [*(modalities or [result.modality]), *added]
        if modalities:
            # The routed agent's grounding search reads the router's own
            # modality decision from here instead of re-classifying.
            context["detected_modalities"] = modalities
        routed = self._execute_downstream_agent(
            agent_name=routed_to,
            query=query,
            tenant_id=tenant_id,
            top_k=top_k,
            conversation_history=conversation_history,
            enrichment=enrichment or None,
            image_b64=context.get("media_content_b64"),
            context=context,
            modality=result.modality,
            agent=agent,
        )
        found: Dict[str, Dict[str, Any]] = {}
        if beside and generation_type == "raw_results":
            downstream, found = await self._with_searches_beside(
                routed,
                {
                    source: self._search_beside(
                        source,
                        query,
                        tenant_id,
                        WIKI_BESIDE_TOP_K if source == "wiki" else top_k,
                        conversation_history,
                        context,
                    )
                    for source in beside
                },
            )
        else:
            downstream = await routed
        return self._gateway_reply(downstream, found, result.modality, query, top_k)

    async def _execute_planned_search(
        self,
        result: Any,
        sources_of: Callable[[str], Awaitable[Optional[Dict[str, float]]]],
        query: str,
        context: Dict[str, Any],
        tenant_id: str,
        top_k: int,
        progress: ReplyProgress = NOTHING_SHOWN,
        answer_first: bool = False,
        always_written: bool = False,
        deep: bool = False,
    ) -> Dict[str, Any]:
        """The reply for a query that gets more than its routed search
        (``_planned_search_reply``), recorded as one workflow when a plan was
        asked for (``record_planned_run``): with the error that failed it,
        unless the request was cancelled.

        A request in a session accepts messages for that session while it
        runs (``RequestSteering``); what they did is under the reply's
        ``steering``. ``sources_of`` is the gateway's (``GatewayAgent.sources_of``)."""
        ran = PlannedRun(planned=not answer_first)
        steering = await RequestSteering.open(
            context.get("session_id"),
            tenant_id,
            lambda: self._config_manager.get_system_config().redis_url,
        )
        try:
            reply = await self._planned_search_reply(
                result,
                sources_of,
                query,
                context,
                tenant_id,
                top_k,
                progress,
                answer_first,
                always_written,
                deep,
                ran,
                steering,
            )
        except TaskCancelled:
            raise
        except Exception as exc:
            self.record_planned_run(ran, query, tenant_id, error=exc)
            raise
        finally:
            await ran.stop_stepping()
            await steering.close()
        self.record_planned_run(ran, query, tenant_id)
        return {**reply, **steering.reply()}

    @staticmethod
    def record_planned_run(
        ran: PlannedRun,
        query: str,
        tenant_id: str,
        error: Optional[BaseException] = None,
    ) -> None:
        """Record what a planned request ran as its workflow record
        (``span_contract.record_workflow``, pattern ``PLANNED_SEARCH_PATTERN``,
        or ``TYPED_SEARCH_PATTERN`` for one that got neither a plan nor a
        further search): the agent of each source searched, the
        planner, and whichever of the writer, the report agent and deep
        synthesis ran, each step with its seconds and whether it completed,
        and every search with what it found. The sources searched as typed
        ran together and each carries that search's seconds. An answer-first
        request that searched no further is not recorded. A record that
        cannot be written is logged and the reply stands."""
        if not ran.planned:
            return
        from cogniverse_foundation.telemetry.manager import get_telemetry_manager
        from cogniverse_foundation.telemetry.span_contract import (
            WORKFLOW_ERROR_SUMMARY_MAX_CHARS,
            record_workflow,
        )

        agents = list(dict.fromkeys(agent for agent, _, _ in ran.steps))
        completed = {agent for agent, _, done in ran.steps if done}
        summary = None
        if error is not None:
            detail = str(error).strip()
            summary = (f"{type(error).__name__}: {detail}" if detail else repr(error))[
                :WORKFLOW_ERROR_SUMMARY_MAX_CHARS
            ]
        try:
            record_workflow(
                get_telemetry_manager(),
                tenant_id=tenant_id,
                query=query,
                workflow_id=f"{ran.pattern}_{uuid.uuid4().hex}",
                pattern=ran.pattern,
                agent_sequence=agents,
                execution_order=[agent for agent, _, _ in ran.steps],
                execution_time=time.monotonic() - ran.started,
                success=error is None,
                tasks_completed=sum(agent in completed for agent in agents),
                agent_observations=[
                    {"agent_name": agent, "execution_time": seconds, "success": done}
                    for agent, seconds, done in ran.steps
                ],
                error_summary=summary,
                searches=ran.searches,
                start_time=ran.started_ns,
            )
        except Exception as exc:
            logger.warning(
                "Workflow record of a planned search not written for tenant %s: %s: %s",
                tenant_id,
                type(exc).__name__,
                exc,
            )

    async def _planned_search_reply(
        self,
        result: Any,
        sources_of: Callable[[str], Awaitable[Optional[Dict[str, float]]]],
        query: str,
        context: Dict[str, Any],
        tenant_id: str,
        top_k: int,
        progress: ReplyProgress,
        answer_first: bool,
        always_written: bool,
        deep: bool,
        ran: PlannedRun,
        steering: RequestSteering,
    ) -> Dict[str, Any]:
        """The reply for a query that gets more than its routed search.

        A query one search does not serve: the reply of its search as typed
        in every source it names, then the searches planned from what that
        found, run together and fused with it under ``results``; an answer is
        written when the plan wants one, or whatever it wants when
        ``always_written``. A detailed report asked for is written from the
        fused hits instead (``_report_from``), and ``deep`` has deep synthesis
        answer from them in place of either (``_deep_synthesis_from``).
        ``plan`` reports the plan: ``planned`` with what the person wants,
        each further search and what it found, or ``unavailable`` with the
        reason, in which case the first search's reply stands (and is
        answered or reported from all the same).

        ``answer_first``, a one-search query that asks a question: the answer
        is written from its search as typed and the wiki's hits beside it,
        with no plan. What that answer reports missing is searched for in
        the sources the request has searched, those beside the routed one
        included, and where the router sends it, and ``plan`` is in the reply
        only then, ``searched_again`` with those searches.

        An answer's ``missing`` is the query of the round after it
        (``searches_for_missing``). The planner makes that round's searches
        instead when the answer names nothing to search for that the request
        has not searched, and when the session asked for something no plan
        has read. ``sources_of`` is asked where to search for what is missing
        while those searches run, unless the request fixed its source; a
        source it sends that to (``searches_where_sent``) that the request has
        not searched is searched too.

        ``progress`` is shown each round's hits before the planner or the
        writer reads them, and the answer as it is written. Every step is
        noted on ``ran``.

        ``steering`` is read before each plan, each answer, the report and
        the deep synthesis, and before each deep synthesis iteration. A
        session told to stop gets the reply as it stands before the step not
        taken: the hits fused so far, the answer written from them, the plan
        made, and the steps that ended. What the session asked for is handed
        to the next plan ahead of what its answer is missing."""
        from cogniverse_agents.cited_answer_agent import CitedAnswerAgent
        from cogniverse_agents.search_plan_agent import (
            SearchPlanAgent,
            SearchPlanDeps,
            SearchPlanInput,
            missing_text,
            record_missing_search,
            searches_for_missing,
            searches_where_sent,
        )
        from cogniverse_runtime.registered_plan_agents import RegisteredPlanner

        routes = await self._tenant_routes(tenant_id)
        planner = routes.declaring(SEARCH_PLAN_CAPABILITY, SearchPlanAgent)
        writer = routes.declaring(CITED_ANSWER_CAPABILITY, CitedAnswerAgent)
        # The tenant's outcomes and learned plans are read through the shipped
        # planner, whichever registered agent plans.
        plans_memory = (
            None
            if planner is None
            else await self._get_or_build_generic_agent(
                SEARCH_PLAN_AGENT, tenant_id, SearchPlanAgent, SearchPlanDeps
            )
        )

        def past_outcomes() -> Awaitable[str]:
            if plans_memory is None:
                return _nothing_remembered()
            return plans_memory.past_outcomes(query, tenant_id)

        remembered = None if answer_first else asyncio.create_task(past_outcomes())
        since = time.monotonic()
        try:
            routed, final = await self._searched_as_typed(
                result, query, context, tenant_id, top_k
            )
        except BaseException:
            if remembered is not None:
                remembered.cancel()
                await asyncio.gather(remembered, return_exceptions=True)
            raise
        reported = (
            not answer_first
            and not deep
            and result.generation_type == "detailed_report"
        )
        first = [(routed, {**final, "results": list(final["results"])})]
        typed = [(routed, final["downstream_result"])]
        typed.extend(
            (paired["source"], paired)
            for paired in final.get("searched_with", ())
            if "degraded" not in paired
        )
        wiki = final.get("wiki")
        wiki_beside = (
            [("wiki", wiki)]
            if isinstance(wiki, dict) and "degraded" not in wiki
            else []
        )
        asked = final.get("rewritten_query", query)
        for source, reply in (
            typed[0],
            *((paired["source"], paired) for paired in final.get("searched_with", ())),
            *([("wiki", wiki)] if isinstance(wiki, dict) else []),
        ):
            ran.searched(source, asked, reply, since, routes.agent(source))
        if result.modality == "both":
            # Each named source was searched for itself, not beside another.
            first = list(typed)
        first.extend(wiki_beside)
        searched = [(source, asked) for source, _ in (*typed, *wiki_beside)]
        session_id = context.get("session_id")
        request_seed = str(
            context.get("request_id") or context.get("request_seed") or ""
        )

        async def plan_from(found: List[Any], missing: str, outcomes: str) -> Any:
            if planner is None:
                raise NoPlannerRegisteredError()
            ran.searches_further()
            since, made = time.monotonic(), False
            asked_for = steering.constraints()
            missing = "; ".join([*asked_for, *([missing] if missing else [])])
            try:
                sources = await asyncio.to_thread(self._served_sources, tenant_id)
                task = SearchPlanInput(
                    query=asked,
                    tenant_id=tenant_id,
                    found=found,
                    sources=list(sources),
                    searched=list(searched),
                    past_outcomes=outcomes,
                    missing=missing,
                    budget_s=SEARCH_PLAN_BUDGET_S,
                )
                if runs_here(planner, SearchPlanAgent):
                    agent = (
                        plans_memory
                        if planner.name == SEARCH_PLAN_AGENT
                        else await self._get_or_build_generic_agent(
                            planner.name, tenant_id, SearchPlanAgent, SearchPlanDeps
                        )
                    )
                    agent.set_dispatched_artefact(
                        await self._request_overlay(
                            planner.name, tenant_id, request_seed
                        )
                    )
                    with self._session_context(agent, tenant_id, session_id):
                        with self._scoped_session(agent, session_id):
                            plan = await agent.process(task)
                else:
                    plan = await RegisteredPlanner(
                        planner, self._registered_agents
                    ).process(task)
                made = True
                plans.append(plan)
                steering.mark_applied(asked_for)
                return plan
            finally:
                ran.step(planner.name, since, made)

        plans: List[Any] = []
        planned: List[Tuple[Any, Dict[str, Any]]] = []
        refused: List[Any] = []

        async def searched_for(search: Any, most: int = top_k) -> Dict[str, Any]:
            since = time.monotonic()
            searcher = routes.agent(search.source)
            reply = await self._search_beside(
                search.source,
                search.query,
                tenant_id,
                most,
                None,
                context,
                enrichment={"enhanced_query": search.query},
                agent_name=searcher,
            )
            ran.searched(search.source, search.query, reply, since, searcher)
            return reply

        async def run(
            searches: List[Any],
            written: bool,
            joining: Optional[Awaitable[List[Any]]] = None,
        ) -> List[Dict[str, Any]]:
            """Run ``searches`` together, and those ``joining`` gives as soon
            as it gives them; every hit found so far, fused, with the
            ``MISSING_SOURCE_TOP_K`` best of each joining one beside them
            (``fuse_hits_beside``)."""

            async def joined() -> Tuple[List[Any], List[Dict[str, Any]]]:
                more = await joining if joining is not None else []
                return more, await asyncio.gather(
                    *(
                        searched_for(search, min(top_k, MISSING_SOURCE_TOP_K))
                        for search in more
                    )
                )

            *replies, (more, more_replies) = await asyncio.gather(
                *(searched_for(search) for search in searches), joined()
            )
            searches, replies = [*searches, *more], [*replies, *more_replies]
            planned.extend(zip(searches, replies))
            searched.extend((search.source, search.query) for search in searches)
            # The wiki's hits beside the routed search stay under ``wiki``,
            # as in a reply with no plan; an answer is also written from
            # those it may cite, so a written reply's results hold them too.
            beside = wiki_beside if written else []
            found = [
                (search.source, reply)
                for search, reply in planned
                if "degraded" not in reply
            ]
            joined_in = {search.source for search in more}
            return fuse_hits_beside(
                [
                    *typed,
                    *beside,
                    *(search for search in found if search[0] not in joined_in),
                ],
                [search for search in found if search[0] in joined_in],
                top_k + (WIKI_BESIDE_TOP_K if beside else 0),
                citable_only=written,
            )

        def step_on(hits: List[Dict[str, Any]]) -> None:
            """Start the agent the router named for a step on ``hits``,
            unless it has started."""
            name = result.step_agent
            if name is not None and name not in ran.stepping:
                ran.stepping[name] = asyncio.create_task(
                    self._planned_step(
                        name, asked, hits, tenant_id, context, ran, progress
                    )
                )

        def needs_no_hits(name: str) -> bool:
            agent = self._registry.get_agent(name)
            return not served_elsewhere(
                agent, self._runtime_addresses()
            ) and not step_reads_hits(name)

        async def with_steps(reply: Dict[str, Any]) -> Dict[str, Any]:
            """``reply`` with what the agents that took a step made under its
            ``plan``."""
            steps = [
                await step for step in ran.stepping.values() if not step.cancelled()
            ]
            if not steps:
                return reply
            return {**reply, "plan": {**reply["plan"], "steps": steps}}

        def reply_with(hits: List[Dict[str, Any]]) -> Dict[str, Any]:
            return {
                **final,
                "results": hits,
                "results_count": len(hits),
                "message": (
                    f"Found {len(hits)} results for '{query}'"
                    if hits
                    else f"No results found for '{query}'"
                ),
            }

        async def answered_from(hits: List[Dict[str, Any]]) -> Dict[str, Any]:
            """The answer written from ``hits``, both shown as they are ready."""
            await steering.check("written_answer")
            progress.results(reply_with(hits))
            since = time.monotonic()
            written = await self._cited_answer(
                asked, hits, tenant_id, session_id, request_seed, writer, progress
            )
            if writer is not None and citable_hits(hits):
                ran.step(writer.name, since, written["status"] != "unavailable")
            return written

        async def composed_from(reply: Dict[str, Any]) -> Dict[str, Any]:
            """``reply`` with deep synthesis's answer, or the report, from
            its hits."""
            await steering.check("deep_synthesis" if deep else "detailed_report")
            since = time.monotonic()
            if deep:
                progress.synthesizing()
                composed = await self._deep_synthesis_from(
                    reply, asked, tenant_id, steering
                )
                ran.step(
                    DEEP_SYNTHESIS_STEP,
                    since,
                    composed["deep_synthesis"]["status"] == "success",
                )
                return composed
            reporter = (
                routes.agent(routed, "detailed_report") if reply["results"] else None
            )
            composed = await self._report_from(
                reply, asked, tenant_id, context, reporter, progress
            )
            if reporter is not None:
                ran.step(reporter, since, "written" not in composed)
            return composed

        async def added_to(
            hits: List[Dict[str, Any]],
            written: Dict[str, Any],
            more: List[Dict[str, Any]],
        ) -> Optional[Tuple[List[Dict[str, Any]], Dict[str, Any]]]:
            """The hits and the answer of the round after ``written``, an
            answer with sentences written from ``hits``, once the further
            searches fused into ``more``: the hits that stand
            (``hits_since_answer``) and ``written`` with what the writer adds
            from the ones it has not read (``_answer_added_to``), both shown
            as they are ready. None when ``more`` holds nothing it has not
            read."""
            read = citable_hits(hits)
            standing, new = hits_since_answer(read, written["sentences"], more)
            if not new:
                return None
            await steering.check("written_answer")
            progress.results(reply_with(standing))
            since = time.monotonic()
            added = await self._answer_added_to(
                asked,
                read,
                written,
                standing,
                new,
                tenant_id,
                session_id,
                request_seed,
                writer,
                progress,
            )
            ran.step(writer.name, since, added["status"] != "unavailable")
            return standing, added

        def searches_run(since: int = 0) -> List[Dict[str, Any]]:
            """Each further search from the ``since``-th on, with how many
            items it found or why it degraded."""
            return [
                {
                    "query": search.query,
                    "source": search.source,
                    **(
                        {"degraded": reply["degraded"]}
                        if "degraded" in reply
                        else {"results_count": reply["results_count"]}
                    ),
                }
                for search, reply in planned[since:]
            ]

        async def after_searching(
            searches: List[Any],
            hits: List[Dict[str, Any]],
            written: Dict[str, Any],
            joining: Optional[Awaitable[List[Any]]] = None,
        ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
            """``hits`` and ``written`` once ``searches``, and those
            ``joining`` gives (``run``), ran: an answer that
            has sentences keeps them and gains what the newly found hits add
            (``added_to``); one that has none is written from every hit. Both
            are unchanged when the searches find nothing the writer has not
            read, or when the answer after them is no better."""
            more = await run(searches, True, joining)
            if written["status"] == "written":
                added = await added_to(hits, written, more)
                if added is None:
                    return hits, written
                more, rewritten = added
            else:
                rewritten = await answered_from(more)
            if rewritten["status"] == "written" or (
                rewritten["status"] == "unanswered"
                and written["status"] in ("unanswered", "not_found")
            ):
                return more, rewritten
            progress.restore_earlier(
                rewritten.get("reason", "the further searches gave no better answer")
            )
            return hits, written

        async def searched_for_missing(
            searches: List[Any],
            hits: List[Dict[str, Any]],
            written: Dict[str, Any],
        ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
            """``after_searching`` for searches no plan made, joined by those
            where the router sends what is missing that the request has not
            searched (``searches_where_sent``), recorded as one ``cogniverse.missing_search``
            span (``record_missing_search``), also when the session stopped
            the request before the answer was added to."""
            ran.searches_further()
            read, since = found_items(citable_hits(hits)), len(planned)
            after, ranked = written, None

            async def sent() -> List[Any]:
                nonlocal ranked
                if result.router_decision == "fixed":
                    return []
                ranked = await sources_of(missing_text(written))
                return searches_where_sent(ranked or {}, searches, searched)

            try:
                hits, after = await after_searching(searches, hits, written, sent())
                return hits, after
            finally:
                if len(planned) > since:
                    record_missing_search(
                        tenant_id=tenant_id,
                        request=asked,
                        found=read,
                        missing=written["missing"],
                        searches=searches_run(since),
                        routed=ranked,
                        answer_changed=_sentence_texts(after)
                        != _sentence_texts(written),
                    )

        async def rewritten_for_missing(
            hits: List[Dict[str, Any]],
            written: Dict[str, Any],
            outcomes: Callable[[], Awaitable[str]],
        ) -> Tuple[List[Dict[str, Any]], Dict[str, Any], bool]:
            """``hits`` and ``written`` after one more round of searches for
            what ``written`` reports missing, and whether the round was asked
            for. Its searches are ``written``'s ``missing`` in each source the
            request has searched (``searches_for_missing``) and where the router
            sends it, with no plan
            (``searched_for_missing``); the planner makes them from
            ``outcomes()`` when that names none, or when the session asked
            for something no plan has read. Both are unchanged when the round
            has no search or ``after_searching`` leaves them so."""
            missing = written.get("missing", "")
            progress.searching_again(missing or asked)
            searches = (
                []
                if steering.constraints()
                else searches_for_missing(missing, searched)
            )
            if searches:
                hits, written = await searched_for_missing(searches, hits, written)
                return hits, written, True
            try:
                again = await plan_from(
                    found_items(citable_hits(hits)),
                    missing,
                    await outcomes(),
                )
            except TaskCancelled:
                raise
            except Exception as exc:
                reason = plan_failure_reason(exc)
                logger.warning(
                    "No further search plan for tenant %s, searching again "
                    "for '%s': %s",
                    tenant_id,
                    missing or asked,
                    reason,
                )
                record_degradation(SEARCH_PLAN_UNAVAILABLE, reason)
                return hits, written, False
            refused.extend(again.refused)
            if again.searches:
                hits, written = await after_searching(again.searches, hits, written)
            return hits, written, True

        written: Optional[Dict[str, Any]] = None
        hits: Optional[List[Dict[str, Any]]] = None
        wants, was_planned = "written", False
        try:
            if answer_first:
                hits = await run([], True)
                written = await answered_from(hits)
                progress.answered(written)
                if written.get("missing") or written["status"] == "not_found":
                    await steering.check("search_plan")
                    hits, written, was_planned = await rewritten_for_missing(
                        hits, written, past_outcomes
                    )
            else:
                progress.results(final)
                await steering.check("search_plan")
                if result.step_agent is not None and await asyncio.to_thread(
                    needs_no_hits, result.step_agent
                ):
                    step_on(final["results"])
                try:
                    plan = await plan_from(
                        found_items(
                            fuse_hits(
                                [*typed, *wiki_beside],
                                top_k + WIKI_BESIDE_TOP_K,
                                citable_only=True,
                            )
                        ),
                        "",
                        await remembered,
                    )
                except TaskCancelled:
                    raise
                except Exception as exc:
                    remembered.cancel()
                    await asyncio.gather(remembered, return_exceptions=True)
                    reason = plan_failure_reason(exc)
                    logger.warning(
                        "Search plan unavailable for tenant %s; replying with the "
                        "first search: %s",
                        tenant_id,
                        reason,
                    )
                    record_degradation(SEARCH_PLAN_UNAVAILABLE, reason)
                    final["plan"] = {"status": "unavailable", "reason": reason}
                    if reported or deep:
                        hits = await run([], True)
                        progress.results(reply_with(hits))
                        return await with_steps(await composed_from(reply_with(hits)))
                    if always_written:
                        hits = await run([], True)
                        written = await answered_from(hits)
                        progress.answered(written)
                        return await with_steps(
                            {**reply_with(hits), "written": written}
                        )
                    return await with_steps(final)
                finally:
                    if not remembered.done():
                        remembered.cancel()

                wants = "written" if always_written or reported or deep else plan.wants
                was_planned = True
                refused.extend(plan.refused)
                hits = await run(plan.searches, wants == "written")
                step_on(hits)
                if reported or deep:
                    progress.results(reply_with(hits))
                elif wants == "written":
                    written = await answered_from(hits)
                    progress.answered(written)
                    if written.get("missing"):
                        await steering.check("search_plan")
                        hits, written, _ = await rewritten_for_missing(
                            hits, written, lambda: remembered
                        )
        except RequestStopped:
            was_planned = bool(plans or planned)
            if remembered is not None and not remembered.done():
                remembered.cancel()

        if hits is not None:
            final = reply_with(hits)
        if written is not None:
            final["written"] = written
        if not was_planned:
            return final
        final["plan"] = {
            "status": "planned" if plans else "searched_again",
            "wants": wants,
            "searches": searches_run(),
            "refused": [search.model_dump() for search in refused],
        }
        if steering.stopped_before is None:
            if plans_memory is not None:
                plans_memory.remember_plan(
                    query,
                    tenant_id,
                    [
                        *(
                            (source, asked, len(reply["results"]))
                            for source, reply in first
                        ),
                        *(
                            (search.source, search.query, reply["results_count"])
                            for search, reply in planned
                            if "degraded" not in reply
                        ),
                    ],
                )
            if reported or deep:
                try:
                    final = await composed_from(final)
                except RequestStopped:
                    pass
        if steering.stopped_before is not None:
            await ran.stop_stepping()
        return await with_steps(final)

    def _read_tenant_routes(self, tenant_id: str) -> TenantRoutes:
        """``tenant_id``'s routes (``TenantRoutes``): the agents its routing
        configuration names (``route_agents``, ``capability_agents``), the
        agents the configuration disables and this runtime's own addresses.
        Blocking: config-store reads; a store that cannot answer raises."""
        from cogniverse_foundation.config.utils import get_config

        routing = self._config_manager.get_routing_config(tenant_id)
        declared = get_config(
            tenant_id=tenant_id, config_manager=self._config_manager
        ).get("agents", {})
        return TenantRoutes(
            tenant_id,
            self._registry,
            dict(routing.route_agents),
            frozenset(
                name
                for name, entry in declared.items()
                if not entry.get("enabled", True)
            ),
            dict(routing.capability_agents),
            self._runtime_addresses(),
        )

    async def _tenant_routes(self, tenant_id: str) -> TenantRoutes:
        """``tenant_id``'s routes as configured now (``_read_tenant_routes``)."""
        return await asyncio.to_thread(self._read_tenant_routes, tenant_id)

    async def _registered_route(
        self, tenant_id: str, source: str, form: str, routed_to: str
    ) -> Tuple[str, AgentEndpoint]:
        """``routed_to`` with its registration; when it left the registry
        after the route was resolved, the agent ``form`` for ``source`` goes
        to now, with its registration."""
        agent = self._registry.get_agent(routed_to)
        if agent is None:
            routed_to = (await self._tenant_routes(tenant_id)).agent(source, form)
            agent = self._registry.get_agent(routed_to)
        return routed_to, agent

    async def _route_agent(self, tenant_id: str, source: str, form: str) -> str:
        """The registered agent ``tenant_id``'s ``form`` for ``source`` is
        routed to (``TenantRoutes.agent``)."""
        return (await self._tenant_routes(tenant_id)).agent(source, form)

    async def route_agent(
        self, tenant_id: str, form: str, source: Optional[str] = None
    ) -> str:
        """The registered agent ``tenant_id``'s ``form`` of reply goes to, as
        the registry holds it now: for ``source``, the agent the tenant's
        routes name (``TenantRoutes.agent``); with no source, the agent of
        the form (``TenantRoutes.agent_of_form``).

        Raises:
            NoAgentServesRouteError: no agent serves the form for ``source``.
            NoAgentServesFormError: no source, and no agent writes the form.
            AgentRegistryUnavailableError: the shared registry cannot be read.
        """
        await self.refresh_agent_registry()
        routes = await self._tenant_routes(tenant_id)
        if source is None:
            return routes.agent_of_form(form)
        return routes.agent(source, form)

    def _plan_step_agents(self, tenant_id: str) -> Dict[str, str]:
        """The agents the router may name to take a step on what a planned
        request of ``tenant_id`` finds, each with what the tenant's
        configuration says it does.

        A registered agent is one of them when the configuration, or else
        its registration, describes it, the configuration does not disable
        it, the gateway does not route to it itself (``serves_a_route``: the
        searches, the summary and the report), it does not route requests
        itself, it is no planner or answer writer of a planned request
        (``PLANNED_SEARCH_CAPABILITIES``), and either a step can give it
        every input it requires
        (``step_can_fill``) or another process serves it
        (``served_elsewhere``), which is sent the step as it is. Blocking:
        config-store reads."""
        from cogniverse_foundation.config.utils import get_config

        described = get_config(
            tenant_id=tenant_id, config_manager=self._config_manager
        ).get("agents", {})
        runtime = self._runtime_addresses()
        agents: Dict[str, str] = {}
        for name in self._registry.list_agents():
            entry = described.get(name) or {}
            endpoint = self._registry.get_agent(name)
            does = str(entry.get("description") or endpoint.description).strip()
            if (
                does
                and entry.get("enabled", True)
                and not serves_a_route(endpoint)
                and "gateway" not in endpoint.capabilities
                and not set(PLANNED_SEARCH_CAPABILITIES) & set(endpoint.capabilities)
                and (step_can_fill(name) or served_elsewhere(endpoint, runtime))
            ):
                agents[name] = does
        return agents

    async def _planned_step(
        self,
        agent_name: str,
        query: str,
        hits: List[Dict[str, Any]],
        tenant_id: str,
        context: Dict[str, Any],
        ran: PlannedRun,
        progress: ReplyProgress = NOTHING_SHOWN,
    ) -> Dict[str, Any]:
        """What ``agent_name`` made of ``hits`` as a step of a plan:
        ``{agent, status: completed, reply}`` with its own reply, or
        ``{agent, status: unavailable, reason}`` when it fails, answers with
        an error (that answer is its ``reply``) or does not answer in time,
        recorded as degraded (``PLANNED_STEP_UNAVAILABLE``). Noted on
        ``ran``. Its time is its
        registered timeout, or what is left of ``PLANNED_STEPS_BUDGET_S``
        since the request began when that is less.

        The agent is dispatched with the request as its query and the hits
        as ``search_results``, as ``documents`` (each a ``label`` and its
        ``content``) and as ``text`` (``evidence_lines``), with the request's
        ``rlm`` setting, or one set for hits large enough
        (``promoted_context``): in this process, or at its registered address
        when another process serves it (``served_elsewhere``).

        ``progress`` is shown the program a coding step writes, as it is
        written, run and checked. It stays when the step's reply holds a
        program, and is withdrawn when it holds none or the step is stopped."""
        since = time.monotonic()
        registered = self._registry.get_agent(agent_name).timeout
        left = PLANNED_STEPS_BUDGET_S - (since - ran.started)
        budget = min(registered, left)
        handed = {
            **step_context(tenant_id, context.get("session_id")),
            **({"rlm": context["rlm"]} if "rlm" in context else {}),
            "task": query,
            "search_results": hits,
            "documents": [
                {"label": item.title, "content": item.text}
                for item in found_items(hits)
            ],
            "text": "\n".join(evidence_lines(hits)),
        }
        answered: Dict[str, Any] = {}
        program = progress.program()
        try:
            reply = await asyncio.wait_for(
                self.dispatch(
                    agent_name,
                    query,
                    promoted_context(agent_name, query, handed),
                    on_program=(
                        None
                        if program is None
                        else lambda step: program.step(step.model_dump())
                    ),
                ),
                timeout=budget,
            )
            take_reply_degradations(reply, agent_name)
            if reply.get("status") == "error":
                answered = {"reply": reply}
                raise RuntimeError(str(reply.get("error") or "the agent failed"))
        except (TaskCancelled, asyncio.CancelledError):
            if program is not None:
                program.end(withdrawn="the request was stopped")
            raise
        except Exception as exc:
            if not isinstance(exc, TimeoutError):
                reason = f"{type(exc).__name__}: {exc}"
            elif registered <= left:
                reason = past_budget_reason(registered)
            else:
                reason = past_request_budget_reason()
            logger.warning(
                "Planned step %s unavailable for tenant %s: %s",
                agent_name,
                tenant_id,
                reason,
            )
            record_degradation(PLANNED_STEP_UNAVAILABLE, f"{agent_name}: {reason}")
            ran.step(agent_name, since, False)
            if program is not None:
                made = answered.get("reply", {}).get("result") or {}
                program.end(withdrawn=None if made.get("code_changes") else reason)
            return {
                "agent": agent_name,
                "status": "unavailable",
                "reason": reason,
                **answered,
            }
        ran.step(agent_name, since, True)
        if program is not None:
            program.end()
        return {"agent": agent_name, "status": "completed", "reply": reply}

    async def _report_from(
        self,
        reply: Dict[str, Any],
        query: str,
        tenant_id: str,
        context: Dict[str, Any],
        agent_name: Optional[str],
        progress: ReplyProgress = NOTHING_SHOWN,
    ) -> Dict[str, Any]:
        """``reply`` with the detailed report ``agent_name`` writes from its
        hits (the agent the tenant's reports of the routed source go to,
        ``TenantRoutes.agent``): the
        report agent's own reply under ``downstream_result``, its report under
        ``result`` and its ``message``. With no hits there is no report and
        ``written`` is ``not_found``. When the report cannot be written
        ``written`` is ``unavailable`` with the reason; the hits stand. The
        report agent reads the hits through its RLM when their text is large
        enough (``promoted_context``).

        ``progress`` is shown the summary, then each finding and each
        recommendation, as it is written; what it was shown is withdrawn when
        the report cannot be written or the request is cancelled."""
        if not reply["results"]:
            return {**reply, "written": {"status": "not_found"}}
        try:
            report = await self._execute_downstream_agent(
                agent_name=agent_name,
                query=query,
                tenant_id=tenant_id,
                context=promoted_context(
                    agent_name,
                    query,
                    {**context, "search_results": reply["results"]},
                ),
                on_report_part=(
                    (lambda part: progress.report_part(part.model_dump()))
                    if progress.shown
                    else None
                ),
            )
        except TaskCancelled as exc:
            progress.answered({"status": "unavailable", "reason": str(exc)})
            raise
        except Exception as exc:
            reason = f"{type(exc).__name__}: {exc}"
            logger.warning(
                "No detailed report for tenant %s; replying with the hits: %s",
                tenant_id,
                reason,
            )
            record_degradation(DETAILED_REPORT_UNAVAILABLE, reason)
            written = {"status": "unavailable", "reason": reason}
            progress.answered(written)
            return {**reply, "written": written}
        return {
            **reply,
            "message": report["message"],
            "grounding": report["grounding"],
            "result": report["result"],
            "downstream_result": report,
        }

    async def _deep_synthesis_from(
        self,
        reply: Dict[str, Any],
        query: str,
        tenant_id: str,
        steering: RequestSteering,
    ) -> Dict[str, Any]:
        """``reply`` with what deep synthesis made of its hits under
        ``deep_synthesis``.

        The workflow (``build_deep_synthesis_workflow``) reads each hit as
        evidence (``[<source>] <title>: <text>``) and asks further agents of
        the registry by name, each answered in this process
        (``_deep_synthesis_sub_agent``). The block is ``status`` (``success``
        when the workflow submitted an answer, else ``failed`` with
        ``message``), ``answer`` (empty unless submitted),
        ``iterations_used``, ``subagent_calls_made``, ``llm_calls_used``,
        ``was_capped``, ``was_submitted`` and ``was_rate_limited``; a run
        that was not submitted is recorded as degraded
        (``DEEP_SYNTHESIS_NOT_SUBMITTED``). When the workflow cannot be built
        or fails, the block is ``{status: unavailable, reason}``, recorded as
        degraded (``DEEP_SYNTHESIS_UNAVAILABLE``). A run the session stopped
        (``steering``, read before each iteration) is ``status: stopped``
        with no answer and is not degraded. The hits stand either way."""
        from cogniverse_agents.deep_synthesis_workflow import (
            build_deep_synthesis_workflow,
        )

        async def ask(sub_query: str, agent_name: str) -> str:
            return await self._deep_synthesis_sub_agent(
                sub_query, agent_name, tenant_id
            )

        try:
            workflow = await asyncio.to_thread(
                build_deep_synthesis_workflow,
                self._config_manager,
                tenant_id,
                ask,
                self._deep_synthesis_limiter,
            )
            outcome = await workflow.run(
                query=query,
                tenant_id=tenant_id,
                seed_subagents=[],
                evidence=evidence_lines(reply["results"]),
                should_stop=lambda: steering.stopped("deep_synthesis"),
            )
        except TaskCancelled:
            raise
        except Exception as exc:
            reason = f"{type(exc).__name__}: {exc}"
            logger.warning(
                "No deep synthesis for tenant %s; replying with the hits: %s",
                tenant_id,
                reason,
            )
            record_degradation(DEEP_SYNTHESIS_UNAVAILABLE, reason)
            return {
                **reply,
                "deep_synthesis": {"status": "unavailable", "reason": reason},
            }
        submitted = outcome.was_submitted and bool(outcome.answer.strip())
        block: Dict[str, Any] = {
            "status": (
                "success"
                if submitted
                else "stopped"
                if outcome.was_stopped
                else "failed"
            ),
            "answer": outcome.answer if submitted else "",
            "iterations_used": outcome.iterations_used,
            "subagent_calls_made": outcome.subagent_calls_made,
            "llm_calls_used": outcome.llm_calls_used,
            "was_capped": outcome.was_capped,
            "was_submitted": outcome.was_submitted,
            "was_rate_limited": outcome.was_rate_limited,
        }
        if not submitted and not outcome.was_stopped:
            block["message"] = DEEP_SYNTHESIS_NOT_SUBMITTED_MESSAGE
            record_degradation(
                DEEP_SYNTHESIS_NOT_SUBMITTED,
                f"iterations={outcome.iterations_used}, "
                f"capped={outcome.was_capped}, "
                f"rate_limited={outcome.was_rate_limited}",
            )
        return {**reply, "deep_synthesis": block}

    async def _deep_synthesis_sub_agent(
        self, query: str, agent_name: str, tenant_id: str
    ) -> str:
        """What ``agent_name`` adds to a deep synthesis run's evidence for
        ``query`` (``reply_snippet`` of its reply, dispatched as a step of
        the run), or a note that it is not registered or that its call
        failed."""
        from cogniverse_agents.deep_synthesis_workflow import reply_snippet

        if self._registry.get_agent(agent_name) is None:
            return f"(sub-agent {agent_name} not registered)"
        try:
            reply = await self.dispatch(agent_name, query, step_context(tenant_id))
        except TaskCancelled:
            raise
        except Exception as exc:
            logger.warning(
                "Deep synthesis sub-agent %s failed for tenant %s: %s: %s",
                agent_name,
                tenant_id,
                type(exc).__name__,
                exc,
            )
            return f"(sub-agent {agent_name} call failed: {type(exc).__name__})"
        return reply_snippet(reply)

    async def _request_overlay(
        self, agent_name: str, tenant_id: str, request_seed: str
    ) -> Any:
        """The trained artefact ``agent_name`` runs this request on; None when
        the request carries no seed or no artefact store is configured."""
        if not request_seed or self._artifact_manager_factory is None:
            return None
        return await self.resolve_artefact_for_request(
            agent_name, tenant_id, request_seed
        )

    async def _cited_answer(
        self,
        query: str,
        hits: List[Dict[str, Any]],
        tenant_id: str,
        session_id: Optional[str],
        request_seed: str,
        writer: Optional[AgentEndpoint],
        progress: ReplyProgress = NOTHING_SHOWN,
    ) -> Dict[str, Any]:
        """The ``written`` block of a reply whose request wants an answer
        written from ``hits`` by ``writer``, the registered answer writer
        (``TenantRoutes.declaring``): this runtime's own, or one another
        process serves, whose answer is held to the same citation check.

        ``written`` carries the answer's text, its sentences with the numbers
        they cite, each cited hit under ``sources`` by that number, and the
        part of the request left unanswered. ``unanswered`` with what is
        missing when the hits answer no part of the request. ``not_found``
        when there are no hits, without a call to the writer. ``unavailable``
        with the reason when the writer failed or none is registered
        (``NO_WRITER_REASON``), recorded as degraded
        (``WRITTEN_ANSWER_UNAVAILABLE``); the hits stand.

        The writer reads the hits an answer may cite, so its numbers count
        those; hits of which none may be cited are ``unanswered`` with the
        request as what is missing, without a call to the writer. Each
        sentence goes to ``progress`` once it is complete and passed the
        writer's citation check; a writer another process serves has
        written them all by then."""
        from cogniverse_agents.cited_answer_agent import (
            CitedAnswerAgent,
            CitedAnswerInput,
            CitedSentence,
        )

        if not hits:
            return {"status": "not_found"}
        hits = citable_hits(hits)
        if not hits:
            return {"status": "unanswered", "missing": query}

        def show(sentence: CitedSentence) -> None:
            progress.sentence(
                sentence.model_dump(), cited_sources(hits, sentence.cites)
            )

        if writer is None:
            return self._unwritten(tenant_id, NO_WRITER_REASON)
        task = CitedAnswerInput(
            query=query,
            tenant_id=tenant_id,
            items=found_items(hits),
            budget_s=CITED_ANSWER_BUDGET_S,
            on_sentence=show if progress.shown else None,
        )
        try:
            answer = await self._written_by(
                writer,
                task,
                tenant_id,
                session_id,
                await self._request_overlay(writer.name, tenant_id, request_seed)
                if runs_here(writer, CitedAnswerAgent)
                else None,
            )
        except TaskCancelled:
            raise
        except Exception as exc:
            return self._unwritten(tenant_id, answer_failure_reason(exc))
        if not answer.sentences:
            return {"status": "unanswered", "missing": answer.missing}
        return {
            "status": "written",
            "text": answer.text,
            "sentences": [sentence.model_dump() for sentence in answer.sentences],
            "sources": cited_sources(
                hits,
                (number for sentence in answer.sentences for number in sentence.cites),
            ),
            "missing": answer.missing,
        }

    def _unwritten(self, tenant_id: str, reason: str) -> Dict[str, Any]:
        """The ``written`` block of a reply whose answer was not written for
        ``reason``, recorded as degraded (``WRITTEN_ANSWER_UNAVAILABLE``)."""
        logger.warning(
            "No written answer for tenant %s; replying with the hits: %s",
            tenant_id,
            reason,
        )
        record_degradation(WRITTEN_ANSWER_UNAVAILABLE, reason)
        return {"status": "unavailable", "reason": reason}

    async def _written_by(
        self,
        writer: AgentEndpoint,
        task: Any,
        tenant_id: str,
        session_id: Optional[str],
        overlay: Any,
    ) -> Any:
        """What ``writer`` answers ``task`` with (``CitedAnswerOutput``):
        this runtime's own agent, on the trained artefact ``overlay``, or
        the writer another process serves."""
        from cogniverse_agents.cited_answer_agent import (
            CitedAnswerAgent,
            CitedAnswerDeps,
        )
        from cogniverse_runtime.registered_plan_agents import RegisteredWriter

        if not runs_here(writer, CitedAnswerAgent):
            return await RegisteredWriter(writer, self._registered_agents).process(task)
        agent = await self._get_or_build_generic_agent(
            writer.name, tenant_id, CitedAnswerAgent, CitedAnswerDeps
        )
        agent.set_dispatched_artefact(overlay)
        with self._session_context(agent, tenant_id, session_id):
            with self._scoped_session(agent, session_id):
                return await agent.process(task)

    async def _answer_added_to(
        self,
        query: str,
        read: List[Dict[str, Any]],
        written: Dict[str, Any],
        standing: List[Dict[str, Any]],
        new: List[Dict[str, Any]],
        tenant_id: str,
        session_id: Optional[str],
        request_seed: str,
        writer: AgentEndpoint,
        progress: ReplyProgress = NOTHING_SHOWN,
    ) -> Dict[str, Any]:
        """The ``written`` block of a reply after further searches for what
        ``written`` lacks: its sentences, then the ones ``writer`` adds from
        ``new``, the hits it has not read.

        ``written`` was written from ``read`` and the reply's hits are now
        ``standing`` (``hits_since_answer``). The writer is given the
        sentences so far, what they lack and ``new`` alone
        (``CitedAnswerInput.answer_so_far``), and its additions pass the
        citation check a whole answer passes. Every sentence, kept or added,
        cites ``standing`` by number, and ``missing`` is what the writer
        still finds unanswered. This runtime's own writer adds on the
        trained artefact held under ``ANSWER_ADDITION_ARTEFACT``; the
        writer's own is compiled for a whole answer.

        The answer the reply then holds is recorded as a written answer over
        ``standing`` (``record_answer_added_to``), beside the writer's own
        record of the call that added to it.

        A writer that finds ``new`` to contradict the sentences so far
        (``so_far``) adds nothing to them: the answer is written again from
        ``standing`` (``_cited_answer``). ``unavailable`` with the reason
        when the writer failed, recorded as degraded.

        ``progress`` is shown the sentences so far once the writer has said
        they stand, then each added sentence as it is written."""
        from cogniverse_agents.cited_answer_agent import (
            ANSWER_ADDITION_ARTEFACT,
            SO_FAR_CONTRADICTED,
            CitedAnswerAgent,
            CitedAnswerInput,
            CitedSentence,
            answer_text,
            record_answer_added_to,
        )
        from cogniverse_foundation.telemetry.manager import get_telemetry_manager

        place = {_same_item_key(hit): n for n, hit in enumerate(standing, start=1)}

        def placed(
            text: str, cites: Iterable[int], numbered: List[Dict[str, Any]]
        ) -> CitedSentence:
            return CitedSentence(
                text=text,
                cites=sorted(
                    place[_same_item_key(numbered[number - 1])] for number in cites
                ),
            )

        kept = [
            placed(sentence["text"], sentence["cites"], read)
            for sentence in written["sentences"]
        ]
        shown: List[CitedSentence] = []

        def show_placed(sentence: CitedSentence) -> None:
            shown.append(sentence)
            progress.sentence(
                sentence.model_dump(), cited_sources(standing, sentence.cites)
            )

        def show_kept() -> None:
            for sentence in kept:
                show_placed(sentence)

        def show(sentence: CitedSentence) -> None:
            if not shown:
                show_kept()
            show_placed(placed(sentence.text, sentence.cites, new))

        task = CitedAnswerInput(
            query=query,
            tenant_id=tenant_id,
            items=found_items(new),
            budget_s=CITED_ANSWER_BUDGET_S,
            answer_so_far=[sentence["text"] for sentence in written["sentences"]],
            lacking=written["missing"],
            on_sentence=show if progress.shown else None,
        )
        try:
            answer = await self._written_by(
                writer,
                task,
                tenant_id,
                session_id,
                await self._request_overlay(
                    ANSWER_ADDITION_ARTEFACT, tenant_id, request_seed
                )
                if runs_here(writer, CitedAnswerAgent)
                else None,
            )
        except TaskCancelled:
            raise
        except Exception as exc:
            return self._unwritten(tenant_id, answer_failure_reason(exc))
        if answer.so_far == SO_FAR_CONTRADICTED:
            return await self._cited_answer(
                query, standing, tenant_id, session_id, request_seed, writer, progress
            )
        if progress.shown and not shown:
            show_kept()
        sentences = [
            *kept,
            *(placed(added.text, added.cites, new) for added in answer.sentences),
        ]
        try:
            record_answer_added_to(
                get_telemetry_manager(),
                tenant_id,
                query,
                found_items(standing),
                sentences,
                answer.missing,
                len(kept),
            )
        except Exception as exc:
            logger.warning(
                "No record of the answer added to for tenant %s: %s", tenant_id, exc
            )
        return {
            "status": "written",
            "text": answer_text(sentences),
            "sentences": [sentence.model_dump() for sentence in sentences],
            "sources": cited_sources(
                standing,
                (number for sentence in sentences for number in sentence.cites),
            ),
            "missing": answer.missing,
        }

    def _served_sources(self, tenant_id: str) -> Tuple[str, ...]:
        """The sources ``tenant_id`` can be searched in (``served_sources``),
        its deployed schemas answered by the dispatcher's
        ``DeployedSchemaNames``: no registry read while its entry is fresh,
        and another process's deployment or deletion is seen within
        ``DEPLOYED_SCHEMAS_MAX_STALENESS_S``. Blocking: config-store reads."""
        from cogniverse_agents.gateway_agent import served_sources

        return served_sources(
            self._config_manager, tenant_id, self._deployed_schema_names.names
        )

    def _read_served_sources_early(self, tenant_id: str) -> None:
        """Start the tenant's served-sources read without waiting for it.

        The routing decision does not depend on it, so the two run together;
        the reply's own read then joins this one or is answered from what it
        read. A failure here is left for that read to raise."""
        task = asyncio.create_task(asyncio.to_thread(self._served_sources, tenant_id))
        self._background_tasks.add(task)
        task.add_done_callback(self._background_tasks.discard)
        task.add_done_callback(lambda done: done.cancelled() or done.exception())

    async def _sources_beside(
        self, modality: str, tenant_id: str, paired: Tuple[str, ...]
    ) -> Tuple[str, ...]:
        """The sources a query routed to ``modality`` is also searched in:
        each of ``paired`` the tenant serves, when it serves ``modality`` too,
        then the wiki when the tenant serves one and ``modality`` is not it.
        Empty for a modality that is not a search source, and for the wiki
        with nothing paired, which reads no tenant source."""
        if modality not in ROUTER_SOURCES or (modality == "wiki" and not paired):
            return ()
        sources = await asyncio.to_thread(self._served_sources, tenant_id)
        if modality not in sources:
            paired = ()
        return tuple(
            source
            for source in (*paired, "wiki")
            if source in sources and source != modality
        )

    async def _with_searches_beside(
        self,
        routed: Awaitable[Dict[str, Any]],
        searches: Dict[str, Awaitable[Dict[str, Any]]],
    ) -> Tuple[Dict[str, Any], Dict[str, Dict[str, Any]]]:
        """``(routed reply, each search beside it by source)``, all run
        together. The routed search's failure raises once the searches beside
        it are cancelled."""
        tasks = {
            source: asyncio.create_task(search) for source, search in searches.items()
        }
        try:
            downstream = await routed
            return downstream, {source: await task for source, task in tasks.items()}
        finally:
            pending = [task for task in tasks.values() if not task.done()]
            for task in pending:
                task.cancel()
            await asyncio.gather(*pending, return_exceptions=True)

    async def _search_beside(
        self,
        source: str,
        query: str,
        tenant_id: str,
        top_k: int,
        conversation_history: Optional[List[Dict[str, str]]],
        context: Dict[str, Any],
        enrichment: Optional[Dict[str, Any]] = None,
        agent_name: Optional[str] = None,
    ) -> Dict[str, Any]:
        """``source``'s search reply beside the routed search, by the agent
        that serves the tenant's searches of it (``TenantRoutes.agent``;
        ``agent_name`` when the caller resolved it), searched within the
        tenant's grounding search budget, or ``{"degraded": reason}`` when
        that search failed or overran. A wiki search finds only the pages an
        answer may cite. ``enrichment`` reaches the search agent's search; a
        query it carries as already rewritten is searched as it stands. An
        agent served elsewhere is sent the query with the request context,
        ``top_k`` and the source as ``modality``."""
        timeout = None
        try:
            budget_s = await self._grounding_search_budget_s(tenant_id)
            timeout = asyncio.timeout(budget_s)
            async with timeout:
                name, agent = agent_name, None
                if name is not None:
                    agent = self._registry.get_agent(name)
                if agent is None:
                    name = (await self._tenant_routes(tenant_id)).agent(source)
                    agent = self._registry.get_agent(name)
                how = await self._how_run(agent, name)
                if how == ELSEWHERE:
                    reply = await self._registered_agents.call(
                        agent,
                        query,
                        {
                            **context,
                            "tenant_id": tenant_id,
                            "top_k": top_k,
                            "modality": source,
                        },
                    )
                    take_reply_degradations(reply, name)
                    return reply
                own_search = {
                    DOCUMENT_SEARCH: self._execute_document_search_task,
                    IMAGE_SEARCH: self._execute_image_search_task,
                    AUDIO_SEARCH: self._execute_audio_search_task,
                }.get(how)
                if own_search is not None:
                    return await own_search(
                        await self._resolve_history_query(query, conversation_history),
                        tenant_id,
                        top_k,
                    )
                if how != SEARCH:
                    raise ValueError(
                        f"Agent '{name}' serves {source} searches but has no "
                        "search to run: no class here runs one and no other "
                        "process serves it"
                    )
                return await self._execute_search_task(
                    query,
                    tenant_id,
                    top_k,
                    conversation_history=conversation_history,
                    enrichment=enrichment,
                    context=context,
                    query_rewrite_timeout_s=dispatched_query_rewrite_budget_s(budget_s),
                    modality=source,
                    search_deadline=time.monotonic() + budget_s,
                    agent_name=name,
                    filters=CITABLE_WIKI_FILTERS if source == "wiki" else None,
                )
        except Exception as exc:
            timed_out = timeout is not None and timeout.expired()
            if timed_out:
                reason = f"{source} search timed out after {budget_s:g} s"
            else:
                reason = f"{source} search failed: {type(exc).__name__}: {exc}"
            logger.warning(
                "%s search beside the routed source degraded for tenant %s: %s",
                source.capitalize(),
                tenant_id,
                reason,
            )
            record_degradation(search_beside_degraded_reason(source, timed_out), reason)
            return {"degraded": reason}

    @staticmethod
    def _gateway_reply(
        downstream: Dict[str, Any],
        found: Dict[str, Dict[str, Any]],
        modality: str,
        query: str,
        top_k: int,
    ) -> Dict[str, Any]:
        """The gateway's reply for a simple route: the downstream agent's
        reply, its raw payload under ``downstream_result``. The reply of each
        search in ``found`` other than the wiki's sits under
        ``searched_with``, in the order searched, its hits merged into the
        reply's unless it degraded; the wiki's top hits sit under ``wiki``."""
        final = dict(downstream)
        final["agent"] = "gateway_agent"
        final["downstream_result"] = downstream
        paired = [
            (source, reply) for source, reply in found.items() if source != "wiki"
        ]
        if paired:
            final["searched_with"] = [
                {"source": source, **reply} for source, reply in paired
            ]
            ran = [
                (source, reply) for source, reply in paired if "degraded" not in reply
            ]
            if ran:
                hits = fuse_hits([(modality, downstream), *ran], top_k)
                final["results"] = hits
                final["results_count"] = len(hits)
                final["message"] = (
                    f"Found {len(hits)} results for '{query}'"
                    if hits
                    else f"No results found for '{query}'"
                )
        wiki = found.get("wiki")
        if wiki is not None:
            final["wiki"] = (
                wiki
                if "degraded" in wiki
                else {
                    "agent": wiki["agent"],
                    "profile": wiki.get("profile"),
                    "results": wiki["results"],
                    "results_count": wiki["results_count"],
                }
            )
        return final

    async def _execute_downstream_agent(
        self,
        agent_name: str,
        query: str,
        tenant_id: str,
        top_k: int = 10,
        conversation_history: Optional[List[Dict[str, str]]] = None,
        enrichment: Optional[Dict[str, Any]] = None,
        image_b64: Optional[str] = None,
        context: Optional[Dict[str, Any]] = None,
        modality: Optional[str] = None,
        agent: Optional[AgentEndpoint] = None,
        on_report_part: Optional[Callable[[Any], None]] = None,
    ) -> Dict[str, Any]:
        """The reply of the agent the gateway routed a request to, run as
        ``_run_agent`` runs it, ``on_report_part`` included: ``agent`` when the
        caller holds its registration, else the one registered as
        ``agent_name``.

        ``conversation_history`` is passed through for query rewrite, the
        router's ``enrichment`` to the search runner, a supplied query image
        to image search, and the request ``context`` to the runners so the
        artefact overlay and threaded search results apply on gateway-routed
        traffic exactly as on direct dispatch. An agent another process
        serves is sent the request ``context`` and the tenant, and, when the
        request names the source it is routed for (``modality``), that source
        and ``top_k``, as a search beside the routed source sends them.
        """
        agent = agent or self._registry.get_agent(agent_name)
        if not agent:
            raise ValueError(
                f"Routing recommended '{agent_name}' but it is not in the registry. "
                "Register the agent under its exact name before routing to it."
            )
        return await self._run_agent(
            agent,
            agent_name,
            query,
            tenant_id,
            top_k,
            conversation_history=conversation_history,
            enrichment=enrichment,
            context=context,
            task_context={**(context or {}), "tenant_id": tenant_id},
            elsewhere_context=(
                {"top_k": top_k, "modality": modality} if modality else {}
            ),
            modality=modality or "video",
            image_b64=image_b64,
            routed=True,
            on_report_part=on_report_part,
        )

    def _get_vespa_endpoint(self, tenant_id: str) -> str:
        system_config = self._config_manager.get_system_config()
        return f"{system_config.backend_url}:{system_config.backend_port}"

    async def _execute_summarization_task(
        self,
        query: str,
        tenant_id: str,
        context: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        # Consult + verifysummarizer_agent egress policy at dispatch.
        await asyncio.to_thread(self.consult_egress_policy, "summarizer_agent")
        await asyncio.to_thread(self._verify_egress, "summarizer_agent", tenant_id)

        from cogniverse_agents.summarizer_agent import (
            SummarizerAgent,
            SummarizerDeps,
            SummarizerInput,
            SummaryRequest,
        )

        request_kwargs = {"attachments": (context or {}).get("attachments", [])}
        summary_type = (context or {}).get("summary_type")
        if summary_type is not None:
            request_kwargs["summary_type"] = summary_type

        grounding = await self._resolve_answer_search_results(
            query, tenant_id, context, top_k=10
        )
        reply = self._nothing_to_search_reply(
            self._nothing_to_search_summary, tenant_id, grounding, context
        )
        if reply is not None:
            return reply

        agent = await asyncio.to_thread(
            self._build_answer_agent,
            SummarizerAgent,
            SummarizerDeps,
            "summarizer_agent",
            tenant_id,
        )
        await asyncio.to_thread(
            self._init_agent_memory, agent, "summarizer_agent", tenant_id
        )
        # Apply per-request artefact overlay to SummarizerAgent's
        # DSPy module(s) for canary/variant prompts.
        self._apply_artefact_overlay(agent, context)

        request = SummaryRequest(
            query=query,
            search_results=grounding.hits,
            **request_kwargs,
        )
        with agent.process_span(SummarizerInput(query=query, tenant_id=tenant_id)):
            result = await agent.summarize(request)

        return {
            "status": "success",
            "agent": "summarizer_agent",
            "message": f"Generated summary for '{query}'",
            "grounding": grounding.envelope(),
            "result": dataclasses.asdict(result),
        }

    @staticmethod
    def _nothing_to_search_reply(
        envelope: Callable[[str, AnswerGrounding], Dict[str, Any]],
        tenant_id: str,
        grounding: AnswerGrounding,
        context: Optional[Dict[str, Any]],
    ) -> Optional[Dict[str, Any]]:
        """The canned answer envelope when the tenant has nothing to search.

        None when the agent must answer: grounding found something to search,
        or the request carries attachments the agent answers from. Streamed
        and non-streamed answer turns both decide here.
        """
        if not grounding.nothing_to_search or (context or {}).get("attachments"):
            return None
        return envelope(tenant_id, grounding)

    @staticmethod
    def _nothing_to_search_summary(
        tenant_id: str, grounding: AnswerGrounding
    ) -> Dict[str, Any]:
        """Summary envelope for a request this tenant has nothing to search for.

        The answer states that instead of an LLM narrating an empty result set.
        """
        from cogniverse_agents.summarizer_agent import SummaryResult, ThinkingPhase

        text = grounding.unanswerable_text(tenant_id)
        result = SummaryResult(
            summary=text,
            key_points=[],
            visual_insights=[],
            confidence_score=0.0,
            thinking_phase=ThinkingPhase(
                key_themes=[],
                content_categories=[],
                relevance_scores={},
                visual_elements=[],
                reasoning=text,
            ),
            metadata={"grounding": grounding.envelope()},
        )
        return {
            "status": "success",
            "agent": "summarizer_agent",
            "message": text,
            "grounding": grounding.envelope(),
            "result": dataclasses.asdict(result),
        }

    async def _execute_text_analysis_task(
        self, query: str, context: Dict[str, Any], tenant_id: str
    ) -> Dict[str, Any]:
        from cogniverse_agents.text_analysis_agent import TextAnalysisAgent

        analysis_type = context.get("analysis_type", "summary")

        # Construction reads the agent config and the adapter registry, and
        # analyze_text() is a blocking LM call: both run off the event loop.
        def build_and_analyze() -> Dict[str, Any]:
            agent = TextAnalysisAgent(
                tenant_id=tenant_id, config_manager=self._config_manager
            )
            return agent.analyze_text(
                text=context.get("text") or query, analysis_type=analysis_type
            )

        result = await asyncio.to_thread(build_and_analyze)

        return {
            "status": "success",
            "agent": "text_analysis_agent",
            "message": f"Completed {analysis_type} analysis for '{query}'",
            "result": result,
        }

    async def _execute_detailed_report_task(
        self,
        query: str,
        tenant_id: str,
        context: Optional[Dict[str, Any]] = None,
        on_part: Optional[Callable[[Any], None]] = None,
    ) -> Dict[str, Any]:
        from cogniverse_agents.detailed_report_agent import (
            DetailedReportAgent,
            DetailedReportDeps,
            DetailedReportInput,
        )

        grounding = await self._resolve_answer_search_results(
            query, tenant_id, context, top_k=20
        )
        reply = self._nothing_to_search_reply(
            self._nothing_to_search_report, tenant_id, grounding, context
        )
        if reply is not None:
            return reply

        agent = await asyncio.to_thread(
            self._build_answer_agent,
            DetailedReportAgent,
            DetailedReportDeps,
            "detailed_report_agent",
            tenant_id,
        )
        await asyncio.to_thread(
            self._init_agent_memory, agent, "detailed_report_agent", tenant_id
        )

        self._apply_artefact_overlay(agent, context)

        typed_input = typed_input_from_context(
            DetailedReportInput,
            query=query,
            tenant_id=tenant_id,
            context=context,
            search_results=grounding.hits,
            on_part=on_part,
        )
        from cogniverse_foundation.config.semantic_router import (
            routed_lm_context_for_async,
        )

        routed_lm = await routed_lm_context_for_async(
            self._config_manager, tenant_id, "detailed_report_agent"
        )
        with self._scoped_session(agent, (context or {}).get("session_id")):
            with routed_lm:
                result = await agent.process(typed_input)

        return {
            "status": "success",
            "agent": "detailed_report_agent",
            "message": f"Generated detailed report for '{query}'",
            "grounding": grounding.envelope(),
            "result": result.model_dump(),
        }

    @staticmethod
    def _nothing_to_search_report(
        tenant_id: str, grounding: AnswerGrounding
    ) -> Dict[str, Any]:
        """Report envelope for a request this tenant has nothing to search for."""
        from cogniverse_agents.detailed_report_agent import DetailedReportOutput

        text = grounding.unanswerable_text(tenant_id)
        result = DetailedReportOutput(
            executive_summary=text,
            metadata={"grounding": grounding.envelope()},
        )
        return {
            "status": "success",
            "agent": "detailed_report_agent",
            "message": text,
            "grounding": grounding.envelope(),
            "result": result.model_dump(),
        }

    async def _build_encoder_config(self):
        """Merged config (backend.profiles + inference_service_urls) the media
        agents hand to QueryEncoderFactory so query encoders route through the
        deployed sidecar. System-scoped: inference URLs are infra-level, not
        per-tenant. Built off the loop — the ConfigUtils ensure-chain reads Vespa.
        """
        from cogniverse_core.common.tenant_utils import SYSTEM_TENANT_ID
        from cogniverse_foundation.config.utils import get_config

        return await asyncio.to_thread(
            get_config, SYSTEM_TENANT_ID, self._config_manager
        )

    @staticmethod
    def _no_photos_reply(tenant_id: str) -> Dict[str, Any]:
        return {
            "status": "success",
            "agent": "image_search_agent",
            "message": f"No image content indexed for tenant '{tenant_id}'",
            "results_count": 0,
            "results": [],
        }

    async def _photo_search_agent(self, tenant_id: str):
        """The ImageSearchAgent on the tenant's photo profile
        (``image_search_target``), or None when the tenant has deployed none.

        Tenant schemas deploy on first ingest, so a tenant that never ingested
        images has no image schema. That is a no-content answer; which schemas
        have a registry row comes from the dispatcher's
        ``DeployedSchemaNames``, and a registry that cannot be read raises and
        is not read as one.
        """
        from cogniverse_agents.image_search_agent import (
            ImageSearchAgent,
            ImageSearchDeps,
        )
        from cogniverse_foundation.config.utils import get_config
        from cogniverse_vespa.config_utils import calculate_config_port

        backend_config = (
            await asyncio.to_thread(
                get_config, tenant_id=tenant_id, config_manager=self._config_manager
            )
        ).get("backend", {})
        sys_cfg = await asyncio.to_thread(self._config_manager.get_system_config)
        registered = await asyncio.to_thread(
            self._deployed_schema_names.registered, tenant_id
        )
        target = image_search_target(backend_config, registered.__contains__)
        if target is None:
            return None

        vespa_endpoint = await asyncio.to_thread(self._get_vespa_endpoint, tenant_id)
        return ImageSearchAgent(
            deps=ImageSearchDeps(
                vespa_endpoint=vespa_endpoint,
                tenant_id=tenant_id,
                encoder_config=await self._build_encoder_config(),
                deployed_image_schema=True,
                schema_loader=self._schema_loader,
                config_manager=self._config_manager,
                backend_type=sys_cfg.search_backend,
                backend_config={
                    "url": sys_cfg.backend_url,
                    "port": sys_cfg.backend_port,
                    "config_port": calculate_config_port(sys_cfg.backend_port),
                    "schema_name": target["image_schema"],
                    "backend": backend_config,
                },
                **target,
            )
        )

    async def _execute_image_search_task(
        self,
        query: str,
        tenant_id: str,
        top_k: int,
        image_b64: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Search images by text, or by the CONTENT of a supplied query image,
        on the tenant's photo profile.

        When ``image_b64`` is present (a chat client sent a photo) the image
        itself is the query: it is embedded with the model that embedded the
        stored images. Any caption text is not mixed in — the image profile's
        ranking expresses one query, so a caption would silently override the
        visual match.
        """
        import base64
        import binascii

        from cogniverse_agents.image_search_agent import ImageSearchInput
        from cogniverse_foundation.telemetry.manager import get_telemetry_manager
        from cogniverse_foundation.telemetry.span_contract import (
            record_search_io_on_current_span,
        )

        agent = await self._photo_search_agent(tenant_id)
        if agent is None:
            return self._no_photos_reply(tenant_id)

        image_bytes = None
        if image_b64:
            try:
                image_bytes = base64.b64decode(image_b64, validate=True)
            except (binascii.Error, ValueError) as exc:
                raise ValueError(
                    f"media_content_b64 is not valid base64: {exc}"
                ) from exc
        # A photo query searches no text, so its span records none.
        searched_text = "" if image_bytes is not None else query
        agent.telemetry_manager = get_telemetry_manager()
        with agent.process_span(
            ImageSearchInput(query=searched_text, limit=top_k, tenant_id=tenant_id)
        ):
            if image_bytes is not None:
                results = await agent.search_by_image(image_bytes, limit=top_k)
                message = f"Found {len(results)} images matching the supplied image"
            else:
                results = await agent.search_images(query=query, limit=top_k)
                message = f"Found {len(results)} images for '{query}'"
            record_search_io_on_current_span(
                searched_text,
                [
                    {
                        "document_id": result.image_id,
                        "score": result.relevance_score,
                        "content": result.description or result.title,
                        "source_title": result.title,
                    }
                    for result in results
                ],
                "image",
            )

        result_list = [r.model_dump() for r in results]
        return {
            "status": "success",
            "agent": "image_search_agent",
            "message": message,
            "results_count": len(result_list),
            "results": result_list,
        }

    @staticmethod
    def _no_audio_reply(tenant_id: str) -> Dict[str, Any]:
        return {
            "status": "success",
            "agent": "audio_analysis_agent",
            "message": f"No audio content indexed for tenant '{tenant_id}'",
            "results_count": 0,
            "results": [],
        }

    async def _audio_search_agent(self, tenant_id: str):
        """The AudioAnalysisAgent on the tenant's audio profile
        (``audio_search_target``), or None when the tenant has deployed none.

        Tenant schemas deploy on first ingest, so a tenant that never ingested
        audio has no audio schema. That is a no-content answer; which schemas
        have a registry row comes from the dispatcher's
        ``DeployedSchemaNames``, and a registry that cannot be read raises and
        is not read as one.
        """
        from cogniverse_agents.audio_analysis_agent import (
            AudioAnalysisAgent,
            AudioAnalysisDeps,
        )
        from cogniverse_foundation.config.utils import get_config
        from cogniverse_vespa.config_utils import calculate_config_port

        backend_config = (
            await asyncio.to_thread(
                get_config, tenant_id=tenant_id, config_manager=self._config_manager
            )
        ).get("backend", {})
        sys_cfg = await asyncio.to_thread(self._config_manager.get_system_config)
        registered = await asyncio.to_thread(
            self._deployed_schema_names.registered, tenant_id
        )
        target = audio_search_target(
            backend_config,
            sys_cfg.inference_service_urls or {},
            registered.__contains__,
        )
        if target is None:
            return None

        vespa_endpoint = await asyncio.to_thread(self._get_vespa_endpoint, tenant_id)
        return AudioAnalysisAgent(
            deps=AudioAnalysisDeps(
                backend_type=sys_cfg.search_backend,
                backend_config={
                    "url": sys_cfg.backend_url,
                    "port": sys_cfg.backend_port,
                    "config_port": calculate_config_port(sys_cfg.backend_port),
                    "schema_name": target["audio_schema"],
                    "backend": backend_config,
                },
                config_manager=self._config_manager,
                schema_loader=self._schema_loader,
                vespa_endpoint=vespa_endpoint,
                tenant_id=tenant_id,
                deployed_audio_schema=True,
                **target,
            )
        )

    async def _execute_audio_search_task(
        self, query: str, tenant_id: str, top_k: int
    ) -> Dict[str, Any]:
        from cogniverse_agents.audio_analysis_agent import AudioSearchInput
        from cogniverse_foundation.telemetry.manager import get_telemetry_manager
        from cogniverse_foundation.telemetry.span_contract import (
            record_search_io_on_current_span,
        )

        agent = await self._audio_search_agent(tenant_id)
        if agent is None:
            return self._no_audio_reply(tenant_id)

        agent.telemetry_manager = get_telemetry_manager()
        with agent.process_span(
            AudioSearchInput(query=query, limit=top_k, tenant_id=tenant_id)
        ):
            results = await agent.search_audio(query=query, limit=top_k)
            record_search_io_on_current_span(
                query,
                [
                    {
                        "document_id": result.audio_id,
                        "score": result.relevance_score,
                        "content": result.transcript or result.title,
                        "source_title": result.title,
                    }
                    for result in results
                ],
                "audio",
            )

        result_list = [r.model_dump() for r in results]
        return {
            "status": "success",
            "agent": "audio_analysis_agent",
            "message": f"Found {len(result_list)} audio results for '{query}'",
            "results_count": len(result_list),
            "results": result_list,
        }

    async def _document_search_agent(self, tenant_id: str):
        """The DocumentAgent on the tenant's page and text profiles
        (``document_search_target``), with its telemetry and memory.

        Tenant schemas deploy on first ingest, so a tenant that ingested only
        text documents has no page schema. Querying it makes Vespa reject the
        whole search, so the target names the schemas whose registry row has
        landed, from the dispatcher's ``DeployedSchemaNames``; a registry
        that cannot be read raises and is not read as an undeployed schema.
        """
        from cogniverse_agents.document_agent import DocumentAgent, DocumentAgentDeps
        from cogniverse_foundation.config.utils import get_config
        from cogniverse_foundation.telemetry.manager import get_telemetry_manager
        from cogniverse_vespa.config_utils import calculate_config_port

        backend_config = (
            await asyncio.to_thread(
                get_config, tenant_id=tenant_id, config_manager=self._config_manager
            )
        ).get("backend", {})
        sys_cfg = await asyncio.to_thread(self._config_manager.get_system_config)
        registered = await asyncio.to_thread(
            self._deployed_schema_names.registered, tenant_id
        )
        target = document_search_target(backend_config, registered.__contains__)

        vespa_endpoint = await asyncio.to_thread(self._get_vespa_endpoint, tenant_id)
        agent = DocumentAgent(
            deps=DocumentAgentDeps(
                vespa_endpoint=vespa_endpoint,
                tenant_id=tenant_id,
                encoder_config=await self._build_encoder_config(),
                schema_loader=self._schema_loader,
                config_manager=self._config_manager,
                backend_type=sys_cfg.search_backend,
                backend_config={
                    "url": sys_cfg.backend_url,
                    "port": sys_cfg.backend_port,
                    "config_port": calculate_config_port(sys_cfg.backend_port),
                    "backend": backend_config,
                },
                **target,
            )
        )
        # The search runs in the agent's process span, whose id the envelope
        # carries so a client can rate the hits.
        agent.telemetry_manager = get_telemetry_manager()
        await asyncio.to_thread(
            self._init_agent_memory, agent, "document_agent", tenant_id
        )
        return agent

    async def _execute_document_search_task(
        self, query: str, tenant_id: str, top_k: int
    ) -> Dict[str, Any]:
        from cogniverse_agents.document_agent import DocumentSearchInput

        agent = await self._document_search_agent(tenant_id)

        output = await agent.process(
            DocumentSearchInput(query=query, limit=top_k, tenant_id=tenant_id)
        )

        result_list = [r.model_dump() for r in output.results]
        return {
            "status": "success",
            "agent": "document_agent",
            "message": f"Found {len(result_list)} documents for '{query}'",
            "results_count": len(result_list),
            "results": result_list,
            "degraded_profiles": list(output.degraded_profiles),
            "span_id": output.span_id,
        }

    async def _execute_deep_research_task(
        self,
        query: str,
        tenant_id: str,
        context: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        from cogniverse_agents.deep_research_agent import (
            DeepResearchAgent,
            DeepResearchDeps,
            DeepResearchInput,
        )

        async def search_fn(query: str, tenant_id: str):
            grounding = await self._resolve_answer_search_results(
                query, tenant_id, None, top_k=10
            )
            return grounding.hits

        try:
            async with self.workflow_run(
                "deep_research_agent", context, tenant_id
            ) as run:
                behavior = await asyncio.to_thread(
                    self._agent_behavior_kwargs, tenant_id, "deep_research_agent"
                )
                deps = DeepResearchDeps(
                    tenant_id=tenant_id,
                    multimodal_generation_enabled=behavior.get(
                        "visual_analysis_enabled", True
                    ),
                )
                agent = DeepResearchAgent(
                    deps=deps, search_fn=search_fn, config_manager=self._config_manager
                )
                from cogniverse_foundation.telemetry.manager import (
                    get_telemetry_manager,
                )

                agent.telemetry_manager = get_telemetry_manager()
                await asyncio.to_thread(
                    self._init_agent_memory, agent, "deep_research_agent", tenant_id
                )
                input_data = typed_input_from_context(
                    DeepResearchInput, query=query, tenant_id=tenant_id, context=context
                )
                result = await agent.process(input_data)
                envelope = {
                    "status": "success",
                    "agent": "deep_research_agent",
                    "message": f"Research complete for '{query}'",
                    "result": result.model_dump(),
                }
                if run is not None:
                    envelope["workflow_id"] = run.workflow_id
                    run.result = {"status": "success"}
                    run.summary = envelope["message"]
        except TaskCancelled as cancelled:
            return cancelled_workflow_envelope("deep_research_agent", cancelled)
        return envelope

    async def _execute_coding_task(
        self,
        query: str,
        tenant_id: str,
        context: Optional[Dict[str, Any]] = None,
        on_program: Optional[Callable[[Any], None]] = None,
    ) -> Dict[str, Any]:
        await asyncio.to_thread(self.consult_egress_policy, "coding_agent")
        await asyncio.to_thread(self._verify_egress, "coding_agent", tenant_id)

        import dspy

        from cogniverse_agents.coding_agent import (
            CodingAgent,
            CodingDeps,
            CodingInput,
        )
        from cogniverse_foundation.config.semantic_router import (
            create_routed_lm,
            pro_tier_endpoint,
            resolve_semantic_router_config,
        )
        from cogniverse_foundation.config.tenant_tiers import resolve_tenant_tier
        from cogniverse_foundation.config.utils import get_config

        # Offload the config ensure-chain (Vespa read on a cold/expired config)
        # off the API loop, as the sibling search/encoder paths do.
        config = await asyncio.to_thread(
            get_config, tenant_id=tenant_id, config_manager=self._config_manager
        )
        llm_config = config.get_llm_config()
        coding_endpoint = llm_config.resolve("coding_agent")
        coding_lm = create_routed_lm(
            coding_endpoint,
            resolve_semantic_router_config(config),
            tenant_id,
            await asyncio.to_thread(resolve_tenant_tier, config, tenant_id),
            call_site="coding_agent",
            pro_endpoint=pro_tier_endpoint(
                llm_config, config.inference_service_urls, coding_endpoint
            ),
        )

        deps = CodingDeps(
            tenant_id=tenant_id,
            sandbox_manager=self._sandbox_manager,
        )

        agent = CodingAgent(
            deps=deps,
            search_fn=self._code_search,
            definitions_fn=self._code_definitions,
            sandbox_manager=self._sandbox_manager,
            config_manager=self._config_manager,
        )
        # Auto-init memory so the coding agent receives learned strategies
        # and tenant memories in inject_context_into_prompt.
        await asyncio.to_thread(
            self._init_agent_memory, agent, "coding_agent", tenant_id
        )

        input_data = typed_input_from_context(
            CodingInput,
            query=query,
            tenant_id=tenant_id,
            context=context,
            task=query,
            on_program=on_program,
        )
        with dspy.context(lm=coding_lm):
            result = await agent.process(input_data)

        payload = result.model_dump()
        if result.pending_tool_calls:
            return {
                "status": "input_required",
                "agent": "coding_agent",
                "message": "Workspace tool execution required",
                "pending_tool_calls": result.pending_tool_calls,
                "continuation_state": result.continuation_state,
                "result": payload,
            }
        if not result.success:
            return {
                "status": "error",
                "agent": "coding_agent",
                "error": result.error,
                "result": payload,
            }

        return {
            "status": "success",
            "agent": "coding_agent",
            "message": f"Coding task complete for '{query}'",
            "result": payload,
        }
