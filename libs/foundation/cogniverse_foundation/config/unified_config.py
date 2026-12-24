"""Unified configuration schema with multi-tenant support.

Hosts ``SystemConfig`` (global deployment-level state) +
``LLMEndpointConfig`` / ``LLMConfig`` (LLM wiring) +
``RoutingConfigUnified`` (query-routing knobs) +
``AgentConfig`` / ``TelemetryConfig`` re-exports.
"""

import copy
import logging
import math
from dataclasses import dataclass, field, fields
from datetime import datetime
from typing import Annotated, Any, Dict, List, Literal, Optional, get_args

from pydantic import Field

from cogniverse_foundation.config.agent_config import (
    AgentConfig,
)
from cogniverse_foundation.config.text_embedding import DEFAULT_TEXT_EMBEDDING_MODEL

logger = logging.getLogger(__name__)

# Every optimizer metric is a mean of per-example scores in [0, 1].
OPTIMIZATION_SCORE_MAX = 1.0

PROFILE_SCORING_OPTIMIZERS = frozenset(
    {
        "cross_modal",
        "entity_extraction",
        "profile",
        "query_enhancement",
        "router_queries",
        "routing",
        "unified",
        "workflow",
    }
)
SYNTHETIC_GENERATOR_CONFIG_TYPES = PROFILE_SCORING_OPTIMIZERS | {"modality"}
SYNTHETIC_OPTIMIZER_CONFIG_FIELDS: Dict[str, frozenset] = {
    "modality": frozenset({"optimizer_type", "agent_mappings"}),
    "routing": frozenset({"optimizer_type", "dspy_modules", "profile_scoring_rules"}),
    **{
        name: frozenset({"optimizer_type", "profile_scoring_rules"})
        for name in PROFILE_SCORING_OPTIMIZERS - {"routing"}
    },
}


def _serialize_nested_entries(
    *,
    tenant_id: str,
    field_name: str,
    entries: Dict[str, Any],
) -> Dict[str, Dict[str, Any]]:
    """Keep only dict-valued optimizer entries when serializing."""
    serialized: Dict[str, Dict[str, Any]] = {}
    for optimizer_type, entry in entries.items():
        if isinstance(entry, dict):
            serialized[optimizer_type] = dict(entry)
            continue
        logger.warning(
            "Dropping malformed %s entry for tenant %r optimizer %r: %r",
            field_name,
            tenant_id,
            optimizer_type,
            entry,
        )
    return serialized


@dataclass
class LLMEndpointConfig:
    """
    Configuration for a single LLM endpoint.

    Provider prefix is always explicit in model string (e.g., "openai/gpt-4o",
    "openai/gpt-4o", "anthropic/claude-3-5-sonnet-20241022"). No auto-detection.
    Matches DSPy/LiteLLM convention.

    api_key=None means no key needed (e.g., local OAI-compat servers).
    """

    model: str
    api_base: Optional[str] = None
    api_key: Optional[str] = None
    temperature: float = 0.1
    max_tokens: int = 1000
    # Tokens this endpoint accepts per request, used only when the endpoint
    # itself publishes no ``max_model_len``. What it serves always wins.
    context_window: Optional[int] = None
    # Records which LoRA/fine-tuned artifact this endpoint corresponds to.
    # Bookkeeping only: LM construction never reads it — vLLM serves adapters
    # server-side, selected via the model name.
    adapter_path: Optional[str] = None
    extra_body: Optional[Dict[str, Any]] = None  # Provider-specific request params
    # Static HTTP headers attached to every request sent to ``api_base``.
    # Forwarded to dspy.LM/litellm as ``extra_headers``. Used to pass
    # per-endpoint routing metadata to an OpenAI-compatible semantic router sitting
    # in front of the backend (e.g. a semantic router keying on a tenant
    # tier via ``x-authz-user-groups`` or a task label via ``x-vsr-task``).
    # The dict is sent verbatim; the factory does not interpret it.
    extra_headers: Optional[Dict[str, str]] = None
    # vLLM sampling seed. When set, gets forwarded into extra_body so vLLM's
    # OpenAI-compat layer honors it on each request. With ``temperature=0``
    # + a fixed ``seed``, the LM produces bit-stable output across runs
    # against the same vLLM deployment (modulo vLLM batching state — see
    # the test docs for caveats). Default None preserves vanilla behavior.
    seed: Optional[int] = None
    # Fail fast on a down endpoint instead of litellm's ~600s x dspy retries.
    request_timeout: float = 120.0
    num_retries: int = 1

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary, omitting None values for clean serialization."""
        result: Dict[str, Any] = {"model": self.model}
        if self.api_base is not None:
            result["api_base"] = self.api_base
        if self.api_key is not None:
            result["api_key"] = "***"  # Never serialize real keys
        result["temperature"] = self.temperature
        result["max_tokens"] = self.max_tokens
        if self.context_window is not None:
            result["context_window"] = self.context_window
        if self.adapter_path is not None:
            result["adapter_path"] = self.adapter_path
        if self.extra_body is not None:
            result["extra_body"] = self.extra_body
        if self.extra_headers is not None:
            result["extra_headers"] = self.extra_headers
        if self.seed is not None:
            result["seed"] = self.seed
        result["request_timeout"] = self.request_timeout
        result["num_retries"] = self.num_retries
        return result

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "LLMEndpointConfig":
        """Create from dictionary."""
        return cls(
            model=data["model"],
            api_base=data.get("api_base"),
            api_key=data.get("api_key"),
            temperature=data.get("temperature", 0.1),
            max_tokens=data.get("max_tokens", 1000),
            context_window=data.get("context_window"),
            adapter_path=data.get("adapter_path"),
            extra_body=data.get("extra_body"),
            extra_headers=data.get("extra_headers"),
            seed=data.get("seed"),
            request_timeout=data.get("request_timeout", 120.0),
            num_retries=data.get("num_retries", 1),
        )


@dataclass
class LLMConfig:
    """
    Centralized LLM configuration with override resolution.

    - primary: Global default for ALL DSPy modules, agents, optimizers.
      Also serves as the student model during optimization.
    - teacher: Optional bootstrap-teacher endpoint for DSPy optimization.
      resolve_teacher() feeds BootstrapFewShot(teacher_settings={"lm": ...})
      and fails explicitly when no verified teacher was configured.
    - pro: Optional endpoint of the pod that serves the semantic router's
      pro model (the pro tier's free-form calls and every written answer).
    - overrides: Per-component partial dicts merged with primary.
      None = use primary unchanged. Only differing fields need to be specified.
    """

    primary: LLMEndpointConfig
    teacher: Optional[LLMEndpointConfig] = None
    pro: Optional[LLMEndpointConfig] = None
    overrides: Dict[str, Optional[Dict[str, Any]]] = field(default_factory=dict)

    def resolve(self, component: str) -> LLMEndpointConfig:
        """
        Resolve the LLM config for a specific component.

        If the component has an override, merge it onto primary defaults
        (override fields take precedence). If no override or override is None,
        return a copy of primary.

        Args:
            component: Component name (e.g., "gateway_agent", "summarizer_agent")

        Returns:
            Fully resolved LLMEndpointConfig
        """
        override = self.overrides.get(component)
        resolved = copy.deepcopy(self.primary)
        if override is None:
            return resolved

        # Merge on the dataclass, never through to_dict() — it masks api_key
        # to "***", which must never leak into a resolved endpoint.
        valid_fields = {f.name for f in fields(resolved)}
        for key, value in override.items():
            if key in valid_fields:
                setattr(resolved, key, value)
        return resolved

    def resolve_teacher(self) -> LLMEndpointConfig:
        """Resolve the teacher endpoint for DSPy optimization.

        Returns an isolated copy with the real api_key preserved. The teacher
        drives bootstrap demo generation and annotation, so callers must
        configure that role explicitly instead of silently using the primary.
        """
        if self.teacher is None:
            raise RuntimeError(
                "LLM teacher endpoint is not configured; teacher-dependent "
                "optimization requires an explicitly verified teacher endpoint"
            )
        return copy.deepcopy(self.teacher)

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        overrides_dict: Dict[str, Any] = {}
        for key, val in self.overrides.items():
            overrides_dict[key] = val if val is not None else None
        result = {
            "primary": self.primary.to_dict(),
            "overrides": overrides_dict,
        }
        if self.teacher is not None:
            result["teacher"] = self.teacher.to_dict()
        if self.pro is not None:
            result["pro"] = self.pro.to_dict()
        return result

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "LLMConfig":
        """Create from dictionary."""
        primary = LLMEndpointConfig.from_dict(data["primary"])
        teacher_data = data.get("teacher")
        teacher = (
            LLMEndpointConfig.from_dict(teacher_data)
            if teacher_data is not None
            else None
        )
        pro_data = data.get("pro")
        pro = LLMEndpointConfig.from_dict(pro_data) if pro_data is not None else None

        # Store overrides as raw dicts — they are partial and may lack "model"
        overrides: Dict[str, Optional[Dict[str, Any]]] = {}
        for key, val in data.get("overrides", {}).items():
            overrides[key] = val

        return cls(primary=primary, teacher=teacher, pro=pro, overrides=overrides)


@dataclass
class TenantConfig:
    """Tenant-specific configuration wrapper"""

    tenant_id: str
    tenant_name: str
    created_at: datetime = field(default_factory=datetime.now)
    metadata: Dict[str, Any] = field(default_factory=dict)


# The tier vocabulary the runtime may emit on the router's group header. Each
# value must name a Group the router's role bindings bind, or the request
# matches no decision and falls through to the default model:
# tests/charts/test_semantic_router_tier_vocabulary.py pins that containment
# against the shipped chart.
RouterTier = Literal["default", "free", "pro"]
ROUTER_TIERS: frozenset[str] = frozenset(get_args(RouterTier))
# The tier a tenant carries when it has none stored.
DEFAULT_ROUTER_TIER: RouterTier = "default"


@dataclass
class SemanticRouterConfig:
    """Opt-in routing of LLM calls through the vLLM Semantic Router.

    When ``enabled``, LLM endpoint configs are rewritten to target
    ``semantic_router_url`` (the Envoy front-end for the semantic router)
    instead of the model backend, and two authz headers are attached per
    request: the tenant identity (``user_id_header``, the ``tenant_id``) and
    the tenant tier (``tier_header``), which the caller resolves per request
    from the tenant's stored attribute
    (``cogniverse_foundation.config.tenant_tiers``). The router's authz signal requires the
    identity header and refuses to evaluate role bindings without it (no silent
    bypass), then picks the model + reasoning mode from the tier and the
    router entry the call names; it never reads the request content. The
    application helper lives in
    ``cogniverse_foundation.config.semantic_router``.

    Disabled by default: with ``enabled=False`` the endpoint config is
    passed through untouched, so the direct-to-backend path is unchanged.
    """

    enabled: bool = False
    semantic_router_url: str = ""
    tier_header: str = "x-authz-user-groups"
    user_id_header: str = "x-authz-user-id"
    # Model name sent on a free-form call (litellm provider prefix + the
    # router's auto alias). The router resolves models by its own catalog
    # names and rejects raw provider model ids, so the endpoint's model is
    # replaced, not forwarded. On this alias the router serves the pro tier
    # the reasoning model with thinking allowed and the other tiers the
    # basic model with reasoning off.
    routed_model: str = "openai/auto"
    # Bounds of the tenant-scoped LM response cache in shipped config.json.
    response_cache_ttl_seconds: int = 3600
    response_cache_max_entries: int = 1024
    # Model name sent on a bounded-output call. It names the router's
    # `cogniverse-classification` entrypoint, whose recipe serves the basic
    # model with reasoning off to every tier.
    classification_model: str = "openai/cogniverse-classification"
    # Model name sent on a call that carries image parts, whatever its call
    # site. It names the router's `cogniverse-vision` entrypoint, whose recipe
    # serves the multimodal student for every tier: the teacher behind
    # pro-reasoning is a text-only model.
    vision_model: str = "openai/cogniverse-vision"
    # Model name sent on a short free-form call. It names the router's
    # `cogniverse-short-reasoning` entrypoint, whose recipe serves each tier
    # the model and reasoning mode the auto alias serves it.
    short_reasoning_model: str = "openai/cogniverse-short-reasoning"
    # Model name sent on a written answer. It names the router's
    # `cogniverse-answer` entrypoint, whose recipe serves the reasoning model
    # with reasoning off to every tier.
    answer_model: str = "openai/cogniverse-answer"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "enabled": self.enabled,
            "semantic_router_url": self.semantic_router_url,
            "tier_header": self.tier_header,
            "user_id_header": self.user_id_header,
            "routed_model": self.routed_model,
            "response_cache_ttl_seconds": self.response_cache_ttl_seconds,
            "response_cache_max_entries": self.response_cache_max_entries,
            "classification_model": self.classification_model,
            "vision_model": self.vision_model,
            "short_reasoning_model": self.short_reasoning_model,
            "answer_model": self.answer_model,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SemanticRouterConfig":
        return cls(
            enabled=bool(data.get("enabled", False)),
            semantic_router_url=data.get("semantic_router_url", ""),
            tier_header=data.get("tier_header", "x-authz-user-groups"),
            user_id_header=data.get("user_id_header", "x-authz-user-id"),
            routed_model=data.get("routed_model", "openai/auto"),
            response_cache_ttl_seconds=int(
                data.get("response_cache_ttl_seconds", cls.response_cache_ttl_seconds)
            ),
            response_cache_max_entries=int(
                data.get("response_cache_max_entries", cls.response_cache_max_entries)
            ),
            classification_model=data.get(
                "classification_model", "openai/cogniverse-classification"
            ),
            vision_model=data.get("vision_model", "openai/cogniverse-vision"),
            short_reasoning_model=data.get(
                "short_reasoning_model", "openai/cogniverse-short-reasoning"
            ),
            answer_model=data.get("answer_model", "openai/cogniverse-answer"),
        )


@dataclass
class SystemConfig:
    """System-level infrastructure configuration.

    This is global — NOT per-tenant. There is one SystemConfig for the
    entire deployment. Tenants don't decide where Vespa or Phoenix run.
    """

    # Agent service URLs
    summarizer_agent_url: str = "http://localhost:8004"

    # API service URLs
    ingestion_api_url: str = "http://localhost:8000"

    # Search backend configuration
    search_backend: str = "vespa"
    backend_url: str = "http://localhost"
    backend_port: int = 8080
    application_name: str = "cogniverse"  # Vespa application package name

    # LLM configuration
    # The runtime sets ``llm_model`` from chart env LLM_MODEL with its litellm
    # provider prefix, and ``base_url`` from LLM_ENDPOINT.
    llm_model: str = "google/gemma-4-12B-it-qat-w4a16-ct"
    base_url: str = "http://localhost:8101/v1"
    llm_api_key: Optional[str] = None

    # Opt-in routing of LLM calls through an OpenAI-compatible semantic router
    # (e.g. an Envoy front-end for a semantic router). Disabled by
    # default — see SemanticRouterConfig.
    semantic_router: SemanticRouterConfig = field(default_factory=SemanticRouterConfig)

    # Phoenix/Telemetry
    telemetry_url: str = "http://localhost:6006"
    telemetry_collector_endpoint: str = "localhost:4317"

    # Video processing
    video_processing_profiles: List[str] = field(default_factory=list)

    # Agent Registry - structured config for all agents
    agents: Dict[str, Dict[str, Any]] = field(default_factory=dict)

    # Agent Registry URL for Curated Registry pattern (A2A discovery)
    agent_registry_url: str = "http://localhost:8000"

    # ColPali stays on its own URL for now — distinct HTTP contract from
    # ColBERT-family services (image processing vs text pooling).
    colpali_inference_url: str = ""

    # Map of inference-service logical name -> URL. Keys match the Helm
    # ``inference.*`` block names (e.g., "vllm_colpali", "colbert_pylate",
    # "vllm_llm_student", "vllm_asr"). Profiles pick services via the
    # per-role ``inference_services`` map (``{"embedding": "...",
    # "transcription": "..."}``); the runtime resolves each role's URL
    # from this flat map. Populated from the JSON in the
    # ``INFERENCE_SERVICE_URLS`` env var at startup.
    inference_service_urls: Dict[str, str] = field(default_factory=dict)

    # The model that embeds memories, wiki pages and job actions
    # (``config.text_embedding``). The runtime sets it at startup from
    # ``embedding_model`` in config.json.
    embedding_model: str = DEFAULT_TEXT_EMBEDDING_MODEL

    # Orchestrator iterative-retrieval-loop tuning. Bounded by these
    # three caps; the loop exits with ``exit_reason="max_iter"``,
    # ``"token_budget"``, or ``"wall_clock"`` when the corresponding
    # cap is hit. Populated from chart env (ITER_RETRIEVAL_MAX_ITER,
    # ITER_RETRIEVAL_TOKEN_BUDGET, ITER_RETRIEVAL_WALL_CLOCK_MS) so
    # ops can re-tune without a code change.
    iter_retrieval_max_iter: int = 3
    iter_retrieval_token_budget: int = 8000
    iter_retrieval_wall_clock_ms: int = 30000

    # Redis URL for cross-pod inbound-messaging routing + durability.
    # Empty string means "use the in-pod InboundQueueRegistry"; a real
    # URL ("redis://host:6379/0") activates the Redis-backed registry.
    # Populated from chart env REDIS_URL at the runtime startup
    # boundary.
    redis_url: str = ""

    # Local cache directory the finetuning adapter resolver downloads
    # to. Empty string means "no cache configured" — production code
    # paths that call ``resolve_adapter_path`` will raise rather than
    # silently fall back to ``/tmp/...``. Populated from chart env
    # COGNIVERSE_ADAPTER_CACHE at the runtime startup boundary.
    adapter_cache_dir: str = ""

    # MinIO object-store endpoint for the ingestion upload path
    # (``POST /ingestion/upload`` queues binary uploads to MinIO,
    # then the ingestion worker reads them back to feed Vespa).
    # Empty string means MinIO isn't configured and the upload route
    # responds with 503. Populated from chart env MINIO_ENDPOINT at
    # the runtime startup boundary.
    minio_endpoint: str = ""

    # Metadata
    environment: str = "development"
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self, redact: bool = True) -> Dict[str, Any]:
        """Convert to dictionary. ``redact=False`` on the persistence path so
        the real llm_api_key is stored."""
        return {
            "summarizer_agent_url": self.summarizer_agent_url,
            "ingestion_api_url": self.ingestion_api_url,
            "search_backend": self.search_backend,
            "backend_url": self.backend_url,
            "backend_port": self.backend_port,
            "application_name": self.application_name,
            "llm_model": self.llm_model,
            "base_url": self.base_url,
            "llm_api_key": ("***" if redact and self.llm_api_key else self.llm_api_key),
            "semantic_router": self.semantic_router.to_dict(),
            "telemetry_url": self.telemetry_url,
            "telemetry_collector_endpoint": self.telemetry_collector_endpoint,
            "video_processing_profiles": self.video_processing_profiles,
            "agents": self.agents,
            "agent_registry_url": self.agent_registry_url,
            "colpali_inference_url": self.colpali_inference_url,
            "inference_service_urls": dict(self.inference_service_urls),
            "embedding_model": self.embedding_model,
            "iter_retrieval_max_iter": self.iter_retrieval_max_iter,
            "iter_retrieval_token_budget": self.iter_retrieval_token_budget,
            "iter_retrieval_wall_clock_ms": self.iter_retrieval_wall_clock_ms,
            "redis_url": self.redis_url,
            "adapter_cache_dir": self.adapter_cache_dir,
            "minio_endpoint": self.minio_endpoint,
            "environment": self.environment,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SystemConfig":
        """Create from dictionary"""
        return cls(
            summarizer_agent_url=data.get(
                "summarizer_agent_url", "http://localhost:8004"
            ),
            ingestion_api_url=data.get("ingestion_api_url", "http://localhost:8000"),
            search_backend=data.get("search_backend", "vespa"),
            backend_url=data.get("backend_url", "http://localhost"),
            backend_port=data.get("backend_port", 8080),
            application_name=data.get("application_name", "cogniverse"),
            llm_model=data.get("llm_model", "google/gemma-4-12B-it-qat-w4a16-ct"),
            base_url=data.get("base_url", "http://localhost:8101/v1"),
            llm_api_key=data.get("llm_api_key"),
            semantic_router=SemanticRouterConfig.from_dict(
                data.get("semantic_router") or {}
            ),
            telemetry_url=data.get("telemetry_url", "http://localhost:6006"),
            telemetry_collector_endpoint=data.get(
                "telemetry_collector_endpoint", "localhost:4317"
            ),
            video_processing_profiles=data.get("video_processing_profiles", []),
            agents=data.get("agents", {}),
            agent_registry_url=data.get("agent_registry_url", "http://localhost:8000"),
            colpali_inference_url=data.get("colpali_inference_url", ""),
            inference_service_urls=dict(data.get("inference_service_urls") or {}),
            embedding_model=data.get("embedding_model", DEFAULT_TEXT_EMBEDDING_MODEL),
            iter_retrieval_max_iter=int(data.get("iter_retrieval_max_iter", 3)),
            iter_retrieval_token_budget=int(
                data.get("iter_retrieval_token_budget", 8000)
            ),
            iter_retrieval_wall_clock_ms=int(
                data.get("iter_retrieval_wall_clock_ms", 30000)
            ),
            redis_url=data.get("redis_url", ""),
            adapter_cache_dir=data.get("adapter_cache_dir", ""),
            minio_endpoint=data.get("minio_endpoint", ""),
            environment=data.get("environment", "development"),
            metadata=data.get("metadata", {}),
        )


@dataclass
class RoutingConfigUnified:
    """Unified routing configuration with tenant support.

    ``tenant_id`` is required — constructors/parsers that omit it will
    raise ``ValueError`` via ``__post_init__``. The default value is
    ``None`` only to satisfy the dataclass ordering rule (required
    fields after defaulted fields is a syntax error); the runtime
    check enforces the real contract.
    """

    tenant_id: Optional[str] = None

    # Routing mode. Only "tiered" is implemented; other values are accepted by
    # the schema for forward-compat but produce no dispatch-time behavior change.
    routing_mode: str = "tiered"

    # Seeded into GatewayDeps by the dispatcher; when False the gateway routes
    # every query through orchestration (skips the fast path).
    enable_fast_path: bool = True
    # Default matches GatewayDeps.fast_path_confidence_threshold so seeding an
    # untouched tenant's config into the gateway is a no-op.
    fast_path_confidence_threshold: float = 0.4

    # GLiNER configuration — seeded into GatewayDeps by the dispatcher.
    gliner_model: str = "urchade/gliner_large-v2.1"
    gliner_threshold: float = 0.3
    gliner_device: str = "cpu"
    # Route this tenant's queries with the router (the gliclass inference
    # service) when the deployment runs it; False leaves the source decision
    # to GLiNER over the tenant's sources.
    router_enabled: bool = True
    # Rewrite each search's query with the search agent's optimizer before
    # searching it. Off: the search agent searches the query as asked; a
    # rewrite an earlier step made (the planner, query enhancement) is used
    # either way.
    search_query_rewrite: bool = False

    # Optimization settings — consumed by scripts/auto_optimization_trigger.py
    enable_auto_optimization: bool = True
    optimization_interval_seconds: int = 3600
    min_samples_for_optimization: int = 100
    min_unique_queries: int = 3
    optimizer_floors: Dict[str, Dict[str, int]] = field(default_factory=dict)
    training_selection: Dict[str, Dict[str, float]] = field(default_factory=dict)
    # The tenant's own promotion-gate values; None takes the deployment's
    # automation_rules.optimization_triggers value of the same name.
    optimization_gap_share: Annotated[
        Optional[float],
        Field(
            gt=0.0,
            le=1.0,
            description=(
                "Share of the gap between the served score and the metric's "
                "maximum a candidate must close when that is less than the "
                "improvement threshold; blank takes the deployment's value"
            ),
        ),
    ] = None
    optimization_skip_above_score: Annotated[
        Optional[float],
        Field(
            gt=0.0,
            le=OPTIMIZATION_SCORE_MAX,
            description=(
                "Served score at or above which an optimization run skips its "
                "compile; blank takes the deployment's value"
            ),
        ),
    ] = None

    # Metadata
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        from cogniverse_foundation.common.tenant_utils import require_tenant_id

        require_tenant_id(self.tenant_id, source="RoutingConfigUnified")
        for name, maximum in (
            ("optimization_gap_share", 1.0),
            ("optimization_skip_above_score", OPTIMIZATION_SCORE_MAX),
        ):
            value = getattr(self, name)
            if value is not None and not 0 < value <= maximum:
                raise ValueError(f"{name} must be in (0, {maximum}]; got {value}")

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary"""
        return {
            "tenant_id": self.tenant_id,
            "routing_mode": self.routing_mode,
            "enable_fast_path": self.enable_fast_path,
            "fast_path_confidence_threshold": self.fast_path_confidence_threshold,
            "gliner_model": self.gliner_model,
            "gliner_threshold": self.gliner_threshold,
            "gliner_device": self.gliner_device,
            "router_enabled": self.router_enabled,
            "search_query_rewrite": self.search_query_rewrite,
            "enable_auto_optimization": self.enable_auto_optimization,
            "optimization_interval_seconds": self.optimization_interval_seconds,
            "min_samples_for_optimization": self.min_samples_for_optimization,
            "min_unique_queries": self.min_unique_queries,
            "optimizer_floors": _serialize_nested_entries(
                tenant_id=self.tenant_id,
                field_name="optimizer_floors",
                entries=self.optimizer_floors,
            ),
            "training_selection": _serialize_nested_entries(
                tenant_id=self.tenant_id,
                field_name="training_selection",
                entries=self.training_selection,
            ),
            "optimization_gap_share": self.optimization_gap_share,
            "optimization_skip_above_score": self.optimization_skip_above_score,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "RoutingConfigUnified":
        """Create from dictionary. Raises if tenant_id is absent."""
        from cogniverse_foundation.common.tenant_utils import require_tenant_id

        tenant_id = require_tenant_id(
            data.get("tenant_id"), source="RoutingConfigUnified.from_dict"
        )
        return cls(
            tenant_id=tenant_id,
            routing_mode=data.get("routing_mode", "tiered"),
            enable_fast_path=data.get("enable_fast_path", True),
            fast_path_confidence_threshold=data.get(
                "fast_path_confidence_threshold", 0.4
            ),
            gliner_model=data.get("gliner_model", "urchade/gliner_large-v2.1"),
            gliner_threshold=data.get("gliner_threshold", 0.3),
            gliner_device=data.get("gliner_device", "cpu"),
            router_enabled=data.get("router_enabled", True),
            search_query_rewrite=data.get("search_query_rewrite", False),
            enable_auto_optimization=data.get("enable_auto_optimization", True),
            optimization_interval_seconds=data.get(
                "optimization_interval_seconds", 3600
            ),
            min_samples_for_optimization=data.get("min_samples_for_optimization", 100),
            min_unique_queries=data.get("min_unique_queries", 3),
            optimizer_floors=data.get("optimizer_floors", {}),
            training_selection=data.get("training_selection", {}),
            optimization_gap_share=data.get("optimization_gap_share"),
            optimization_skip_above_score=data.get("optimization_skip_above_score"),
            metadata=data.get("metadata", {}),
        )


@dataclass
class DurableExecutionConfig:
    """Per-tenant durable-execution enablement for long-running workflows.

    Gates whether the optimization / auto-eval jobs checkpoint their progress
    so a killed Argo pod resumes from the last completed stage instead of
    re-running expensive compiles. Default off.
    """

    tenant_id: str = ""
    enabled: bool = False

    def to_dict(self) -> dict:
        return {"tenant_id": self.tenant_id, "enabled": self.enabled}

    @classmethod
    def from_dict(cls, data: dict) -> "DurableExecutionConfig":
        return cls(
            tenant_id=data.get("tenant_id", ""),
            enabled=bool(data.get("enabled", False)),
        )


@dataclass
class AgentConfigUnified:
    """
    Agent configuration with tenant support.
    Wraps existing AgentConfig with tenant_id.
    """

    tenant_id: str
    agent_config: AgentConfig

    def to_dict(self, redact: bool = True) -> Dict[str, Any]:
        """Convert to dictionary. ``redact=False`` on the persistence path so
        the real llm_api_key is stored (see AgentConfig.to_dict)."""
        config_dict = self.agent_config.to_dict(redact=redact)
        config_dict["tenant_id"] = self.tenant_id
        return config_dict

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "AgentConfigUnified":
        """Create from dictionary. Raises if tenant_id is absent."""
        from cogniverse_foundation.common.tenant_utils import require_tenant_id

        data = dict(data)  # don't mutate caller's dict
        tenant_id = require_tenant_id(
            data.pop("tenant_id", None), source="AgentConfigUnified.from_dict"
        )
        agent_config = AgentConfig.from_dict(data)
        return cls(tenant_id=tenant_id, agent_config=agent_config)


# Named servability states a tenant's profile is in, so a caller can tell a
# profile nothing serves the embeddings for from one whose tenant schema was
# never deployed.
PROFILE_SERVABLE = "servable"
PROFILE_EMBEDDING_SERVICE_UNCONFIGURED = "embedding_service_unconfigured"
PROFILE_SCHEMA_NOT_DEPLOYED = "schema_not_deployed"


def profile_embedding_service(profile: Dict[str, Any]) -> str:
    """The embedding inference service a profile declares, or ``""`` if none."""
    inference_services = profile.get("inference_services") or {}
    if not isinstance(inference_services, dict):
        return ""
    service = inference_services.get("embedding")
    return service.strip() if isinstance(service, str) else ""


def transcription_services_error(
    transcription_service: Optional[str], voice_detection_service: Optional[str]
) -> Optional[str]:
    """Why a profile's ``inference_services.transcription`` and
    ``inference_services.voice_detection`` do not go together, or ``None``
    when they do: remote transcription asks a voice detector what every chunk
    carries, and nothing else asks one."""
    if transcription_service and not voice_detection_service:
        return (
            f"inference_services.transcription={transcription_service!r} needs a "
            "voice detector: set inference_services.voice_detection"
        )
    if voice_detection_service and not transcription_service:
        return (
            f"inference_services.voice_detection={voice_detection_service!r} is "
            "asked by remote transcription only: set "
            "inference_services.transcription"
        )
    return None


def profile_base_schema_name(profile_name: str, profile: Dict[str, Any]) -> str:
    """The base schema a profile reads, defaulting to the profile's own name."""
    schema_name = profile.get("schema_name")
    if isinstance(schema_name, str) and schema_name.strip():
        return schema_name.strip()
    return profile_name


def profile_servability(
    profile_name: str,
    profile: Dict[str, Any],
    service_urls: Any,
    deployed_schemas: Any,
) -> str:
    """Why a profile can or cannot be served for a tenant.

    Both halves are required: an embedding service the system config resolves
    to a URL, and a deployed tenant schema to read. A profile missing the
    second half answers every query with no hits from an application that does
    not carry its document type, which reads as an empty corpus.
    """
    service = profile_embedding_service(profile)
    if service and service not in service_urls:
        return PROFILE_EMBEDDING_SERVICE_UNCONFIGURED
    if profile_base_schema_name(profile_name, profile) not in deployed_schemas:
        return PROFILE_SCHEMA_NOT_DEPLOYED
    return PROFILE_SERVABLE


def profile_is_servable(
    profile_name: str,
    profile: Dict[str, Any],
    service_urls: Any,
    deployed_schemas: Any,
) -> bool:
    """True when the profile's embedding service resolves and its schema is deployed."""
    return (
        profile_servability(profile_name, profile, service_urls, deployed_schemas)
        == PROFILE_SERVABLE
    )


# The process types ingestion's strategy resolution reads from a profile.
PROCESS_TYPES = ("direct_video", "frame_based", "video_chunks")


@dataclass
class BackendProfileConfig:
    """
    Backend profile configuration for video processing.

    Represents a single processing profile with embedding model,
    pipeline configuration, and processing strategies.
    """

    profile_name: str
    type: str = "video"
    description: str = ""
    schema_name: str = ""
    embedding_model: str = ""
    pipeline_config: Dict[str, Any] = field(default_factory=dict)
    strategies: Dict[str, Any] = field(default_factory=dict)
    embedding_type: str = ""
    schema_config: Dict[str, Any] = field(default_factory=dict)
    model_specific: Dict[str, Any] = field(default_factory=dict)
    process_type: Optional[str] = None
    model_loader: str = ""
    extra_config: Dict[str, Any] = field(default_factory=dict)

    # Keys handled by named fields (everything else goes into extra_config)
    _KNOWN_KEYS = frozenset(
        {
            "type",
            "description",
            "schema_name",
            "embedding_model",
            "pipeline_config",
            "strategies",
            "embedding_type",
            "schema_config",
            "model_specific",
            "process_type",
            "model_loader",
        }
    )

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary, preserving extra fields like semantic_model."""
        result = {
            "type": self.type,
            "description": self.description,
            "schema_name": self.schema_name,
            "embedding_model": self.embedding_model,
            "pipeline_config": self.pipeline_config,
            "strategies": self.strategies,
            "embedding_type": self.embedding_type,
            "schema_config": self.schema_config,
        }
        if self.model_specific:
            result["model_specific"] = self.model_specific
        if self.process_type:
            result["process_type"] = self.process_type
        if self.model_loader:
            result["model_loader"] = self.model_loader
        # Preserve extra fields (semantic_model, etc.) that downstream
        # consumers (EmbeddingGeneratorImpl) need from the profile config
        result.update(self.extra_config)
        return result

    @classmethod
    def from_dict(
        cls, profile_name: str, data: Dict[str, Any]
    ) -> "BackendProfileConfig":
        """Create from dictionary, capturing unknown keys in extra_config."""
        extra = {k: v for k, v in data.items() if k not in cls._KNOWN_KEYS}
        return cls(
            profile_name=profile_name,
            type=data.get("type", "video"),
            description=data.get("description", ""),
            schema_name=data.get("schema_name", ""),
            embedding_model=data.get("embedding_model", ""),
            pipeline_config=data.get("pipeline_config", {}),
            strategies=data.get("strategies", {}),
            embedding_type=data.get("embedding_type", ""),
            schema_config=data.get("schema_config", {}),
            model_specific=data.get("model_specific", {}),
            process_type=data.get("process_type"),
            model_loader=data.get("model_loader", ""),
            extra_config=extra,
        )


@dataclass
class BackendConfig:
    """Backend configuration with multi-tenant profile support.

    ``tenant_id`` is required; the ``None`` default is only a
    dataclass-ordering placeholder. ``__post_init__`` raises via
    ``require_tenant_id`` when callers omit it.
    """

    tenant_id: Optional[str] = None
    backend_type: str = "vespa"
    url: str = "http://localhost"
    port: int = 8080
    profiles: Dict[str, BackendProfileConfig] = field(default_factory=dict)
    default_profiles: Dict[str, Dict[str, str]] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        from cogniverse_foundation.common.tenant_utils import require_tenant_id

        require_tenant_id(self.tenant_id, source="BackendConfig")

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary"""
        return {
            "tenant_id": self.tenant_id,
            "type": self.backend_type,
            "url": self.url,
            "port": self.port,
            "profiles": {
                name: profile.to_dict() for name, profile in self.profiles.items()
            },
            "default_profiles": self.default_profiles,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "BackendConfig":
        """Create from dictionary. Raises if tenant_id is absent."""
        from cogniverse_foundation.common.tenant_utils import require_tenant_id

        tenant_id = require_tenant_id(
            data.get("tenant_id"), source="BackendConfig.from_dict"
        )
        profiles_data = data.get("profiles", {})
        profiles = {
            name: BackendProfileConfig.from_dict(name, profile_data)
            for name, profile_data in profiles_data.items()
        }

        return cls(
            tenant_id=tenant_id,
            backend_type=data.get("type", "vespa"),
            url=data.get("url", "http://localhost"),
            port=data.get("port", 8080),
            profiles=profiles,
            default_profiles=data.get("default_profiles", {}),
            metadata=data.get("metadata", {}),
        )

    def get_profile(self, profile_name: str) -> Optional[BackendProfileConfig]:
        """Get a specific profile by name"""
        return self.profiles.get(profile_name)

    def add_profile(self, profile: BackendProfileConfig) -> None:
        """Add or update a profile"""
        self.profiles[profile.profile_name] = profile

    def merge_profile(
        self, profile_name: str, overrides: Dict[str, Any]
    ) -> BackendProfileConfig:
        """
        Merge overrides into an existing profile.

        Supports partial updates - only specified fields are overridden.
        Useful for tenant-specific tweaks to system profiles.

        Args:
            profile_name: Name of base profile to merge with
            overrides: Dictionary of fields to override

        Returns:
            New BackendProfileConfig with merged values

        Raises:
            ValueError: If base profile doesn't exist
        """
        base_profile = self.profiles.get(profile_name)
        if not base_profile:
            raise ValueError(f"Base profile '{profile_name}' not found")

        # Deep copy base profile dict and merge overrides
        merged = base_profile.to_dict()
        self._deep_merge(merged, overrides)

        return BackendProfileConfig.from_dict(profile_name, merged)

    @staticmethod
    def _deep_merge(base: Dict[str, Any], overrides: Dict[str, Any]) -> None:
        """
        Deep merge overrides into base dict (in-place).

        Recursively merges nested dictionaries.
        """
        for key, value in overrides.items():
            if key in base and isinstance(base[key], dict) and isinstance(value, dict):
                BackendConfig._deep_merge(base[key], value)
            else:
                base[key] = value


@dataclass
class FieldMappingConfig:
    """
    Maps semantic field roles to actual backend field names.

    Allows synthetic data generator to work with any backend schema
    by defining which fields contain topics, descriptions, transcripts, etc.
    """

    topic_fields: List[str] = field(
        default_factory=lambda: [
            "video_title",
            "audio_title",
            "image_title",
            "document_title",
            "chunk_name",
            "title",
        ]
    )
    description_fields: List[str] = field(
        default_factory=lambda: [
            "segment_description",
            "image_description",
            "full_text",
            "source_code",
            "content",
            "description",
        ]
    )
    transcript_fields: List[str] = field(
        default_factory=lambda: ["audio_transcript", "transcript"]
    )
    entity_fields: List[str] = field(
        default_factory=lambda: ["video_title", "segment_description"]
    )
    temporal_fields: Dict[str, str] = field(
        default_factory=lambda: {"start": "start_time", "end": "end_time"}
    )
    metadata_fields: Dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary"""
        return {
            "topic_fields": self.topic_fields,
            "description_fields": self.description_fields,
            "transcript_fields": self.transcript_fields,
            "entity_fields": self.entity_fields,
            "temporal_fields": self.temporal_fields,
            "metadata_fields": self.metadata_fields,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "FieldMappingConfig":
        """Create from dictionary"""
        supported_fields = {
            "topic_fields",
            "description_fields",
            "transcript_fields",
            "entity_fields",
            "temporal_fields",
            "metadata_fields",
        }
        unsupported = set(data) - supported_fields
        if unsupported:
            raise ValueError(
                "FieldMappingConfig contains unsupported fields: "
                + ", ".join(sorted(unsupported))
            )
        defaults = cls()
        return cls(
            topic_fields=data.get("topic_fields", defaults.topic_fields),
            description_fields=data.get(
                "description_fields", defaults.description_fields
            ),
            transcript_fields=data.get("transcript_fields", defaults.transcript_fields),
            entity_fields=data.get("entity_fields", defaults.entity_fields),
            temporal_fields=data.get("temporal_fields", defaults.temporal_fields),
            metadata_fields=data.get("metadata_fields", defaults.metadata_fields),
        )


@dataclass
class DSPyModuleConfig:
    """
    Configuration for DSPy-based query generation.

    Instead of hardcoded templates, uses DSPy signatures that can be optimized.
    """

    signature_class: str  # Fully qualified class name
    module_type: str = "ChainOfThought"  # DSPy module type
    lm_config: Dict[str, Any] = field(default_factory=dict)  # LLM settings
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary"""
        return {
            "signature_class": self.signature_class,
            "module_type": self.module_type,
            "lm_config": self.lm_config,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "DSPyModuleConfig":
        """Create from dictionary"""
        return cls(
            signature_class=data["signature_class"],
            module_type=data.get("module_type", "ChainOfThought"),
            lm_config=data.get("lm_config", {}),
            metadata=data.get("metadata", {}),
        )


@dataclass
class AgentMappingRule:
    """
    Rule for mapping modality/query type to agent.

    Replaces hardcoded agent selection logic with configuration.
    """

    modality: str
    agent_name: str

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary"""
        return {
            "modality": self.modality,
            "agent_name": self.agent_name,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "AgentMappingRule":
        """Create from dictionary"""
        unsupported = set(data) - {"modality", "agent_name"}
        if unsupported:
            raise ValueError(
                "AgentMappingRule contains unsupported fields: "
                + ", ".join(sorted(unsupported))
            )
        return cls(
            modality=data["modality"],
            agent_name=data["agent_name"],
        )


@dataclass
class ProfileScoringRule:
    """
    Scoring rule for profile selection.

    Defines conditions and score adjustments for selecting backend profiles
    during synthetic data generation.
    """

    condition: Dict[str, Any]
    score_adjustment: float
    reason: str

    def __post_init__(self) -> None:
        if (
            isinstance(self.score_adjustment, bool)
            or not isinstance(self.score_adjustment, (int, float))
            or not math.isfinite(self.score_adjustment)
        ):
            raise ValueError("score_adjustment must be a finite number")
        if not isinstance(self.reason, str) or not self.reason.strip():
            raise ValueError("profile scoring rule reason must be a non-empty string")
        if not isinstance(self.condition, dict):
            raise ValueError("profile scoring rule condition must be a mapping")

        if set(self.condition) == {"profile_name_contains"}:
            value = self.condition["profile_name_contains"]
            if not isinstance(value, str) or not value:
                raise ValueError("profile_name_contains must be a non-empty string")
            return

        operators = set(self.condition) & {"contains", "equals", "in"}
        if set(self.condition) != {"field", *operators} or len(operators) != 1:
            raise ValueError(
                "profile scoring condition must contain field and exactly one "
                "of: contains, equals, in"
            )
        field_name = self.condition["field"]
        if not isinstance(field_name, str) or not field_name:
            raise ValueError("profile scoring condition field must be non-empty")
        if "in" in operators:
            choices = self.condition["in"]
            if not isinstance(choices, list) or not choices:
                raise ValueError(
                    "profile scoring condition in must be a non-empty list"
                )

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary"""
        return {
            "condition": self.condition,
            "score_adjustment": self.score_adjustment,
            "reason": self.reason,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ProfileScoringRule":
        """Create from dictionary"""
        return cls(
            condition=data["condition"],
            score_adjustment=data["score_adjustment"],
            reason=data["reason"],
        )


@dataclass
class OptimizerGenerationConfig:
    """
    Configuration for generating synthetic data for a specific optimizer module.

    Each configured optimizer carries only the values its production path reads.
    """

    optimizer_type: str
    dspy_modules: Dict[str, DSPyModuleConfig] = field(
        default_factory=dict
    )  # e.g., {"query_generator": DSPyModuleConfig(...)}
    profile_scoring_rules: List[ProfileScoringRule] = field(default_factory=list)
    agent_mappings: List[AgentMappingRule] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        """Convert to the canonical per-optimizer configuration shape."""
        result: Dict[str, Any] = {"optimizer_type": self.optimizer_type}
        if self.optimizer_type == "modality":
            result["agent_mappings"] = [
                mapping.to_dict() for mapping in self.agent_mappings
            ]
        elif self.optimizer_type == "routing":
            result["dspy_modules"] = {
                key: module.to_dict() for key, module in self.dspy_modules.items()
            }
            result["profile_scoring_rules"] = [
                rule.to_dict() for rule in self.profile_scoring_rules
            ]
        elif self.optimizer_type in PROFILE_SCORING_OPTIMIZERS:
            result["profile_scoring_rules"] = [
                rule.to_dict() for rule in self.profile_scoring_rules
            ]
        else:
            raise ValueError(
                f"unsupported synthetic optimizer config: {self.optimizer_type}"
            )
        return result

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "OptimizerGenerationConfig":
        """Create from a strict per-optimizer configuration dictionary."""
        optimizer_type = data["optimizer_type"]
        expected_fields = SYNTHETIC_OPTIMIZER_CONFIG_FIELDS.get(optimizer_type)
        if expected_fields is None:
            raise ValueError(
                f"unsupported synthetic optimizer config: {optimizer_type}"
            )
        if set(data) != expected_fields:
            missing = sorted(expected_fields - data.keys())
            unknown = sorted(data.keys() - expected_fields)
            raise ValueError(
                f"optimizer '{optimizer_type}' has invalid fields: "
                f"missing={missing} unknown={unknown}"
            )

        dspy_modules = {}
        for key, module_data in data.get("dspy_modules", {}).items():
            dspy_modules[key] = DSPyModuleConfig.from_dict(module_data)

        profile_scoring_rules = [
            ProfileScoringRule.from_dict(rule_data)
            for rule_data in data.get("profile_scoring_rules", [])
        ]

        agent_mappings = [
            AgentMappingRule.from_dict(mapping_data)
            for mapping_data in data.get("agent_mappings", [])
        ]

        return cls(
            optimizer_type=optimizer_type,
            dspy_modules=dspy_modules,
            profile_scoring_rules=profile_scoring_rules,
            agent_mappings=agent_mappings,
        )


@dataclass
class ApprovalConfig:
    """
    Configuration for human-in-the-loop approval system.

    Controls how AI-generated outputs are reviewed and approved before use.
    Supports confidence-based auto-approval and manual review workflows.
    """

    enabled: bool = False
    confidence_threshold: float = 0.85
    storage_backend: str = "phoenix"  # phoenix, database, file
    phoenix_project_name: str = "approval_system"
    max_regeneration_attempts: int = 2
    reviewer_email: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if (
            isinstance(self.confidence_threshold, bool)
            or not isinstance(self.confidence_threshold, (int, float))
            or not math.isfinite(self.confidence_threshold)
            or not 0 <= self.confidence_threshold <= 1
        ):
            raise ValueError(
                "approval confidence_threshold must be a finite number in [0, 1]"
            )

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary"""
        return {
            "enabled": self.enabled,
            "confidence_threshold": self.confidence_threshold,
            "storage_backend": self.storage_backend,
            "phoenix_project_name": self.phoenix_project_name,
            "max_regeneration_attempts": self.max_regeneration_attempts,
            "reviewer_email": self.reviewer_email,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ApprovalConfig":
        """Create from dictionary"""
        return cls(
            enabled=data.get("enabled", False),
            confidence_threshold=data.get("confidence_threshold", 0.85),
            storage_backend=data.get("storage_backend", "phoenix"),
            phoenix_project_name=data.get("phoenix_project_name", "approval_system"),
            max_regeneration_attempts=data.get("max_regeneration_attempts", 2),
            reviewer_email=data.get("reviewer_email"),
            metadata=data.get("metadata", {}),
        )


@dataclass
class SyntheticGeneratorConfig:
    """
    Main configuration for synthetic data generation system.

    Provides configuration-driven approach to:
    - Field mapping (which fields contain topics, descriptions, etc.)
    - Query template generation per optimizer type
    - Agent mapping rules
    - Profile selection scoring
    - Shared synthetic-generation timeout and floor for callback supervision

    ``tenant_id`` is required; the ``None`` default is only a
    dataclass-ordering placeholder. ``__post_init__`` raises via
    ``require_tenant_id`` when callers omit it.
    """

    tenant_id: Optional[str] = None
    field_mappings: FieldMappingConfig = field(default_factory=FieldMappingConfig)
    optimizer_configs: Dict[str, OptimizerGenerationConfig] = field(
        default_factory=dict
    )
    synthetic_generation_timeout_seconds: float = 300.0
    synthetic_generation_floor_count: int = 1

    def __post_init__(self) -> None:
        from cogniverse_foundation.common.tenant_utils import require_tenant_id

        require_tenant_id(self.tenant_id, source="SyntheticGeneratorConfig")
        if (
            isinstance(self.synthetic_generation_timeout_seconds, bool)
            or not isinstance(self.synthetic_generation_timeout_seconds, (int, float))
            or not math.isfinite(self.synthetic_generation_timeout_seconds)
            or self.synthetic_generation_timeout_seconds <= 0
        ):
            raise ValueError(
                "synthetic_generation_timeout_seconds must be finite and positive"
            )
        if (
            isinstance(self.synthetic_generation_floor_count, bool)
            or not isinstance(self.synthetic_generation_floor_count, int)
            or self.synthetic_generation_floor_count <= 0
        ):
            raise ValueError(
                "synthetic_generation_floor_count must be a positive integer"
            )
        configured_types = set(self.optimizer_configs)
        if configured_types != SYNTHETIC_GENERATOR_CONFIG_TYPES:
            required = ", ".join(sorted(SYNTHETIC_GENERATOR_CONFIG_TYPES))
            raise ValueError(f"optimizer_configs must contain exactly: {required}")

        for optimizer_type, config in self.optimizer_configs.items():
            if not isinstance(config, OptimizerGenerationConfig):
                raise ValueError(
                    f"optimizer '{optimizer_type}' must use OptimizerGenerationConfig"
                )
            if config.optimizer_type != optimizer_type:
                raise ValueError(
                    f"optimizer config key '{optimizer_type}' does not match "
                    f"optimizer_type '{config.optimizer_type}'"
                )
            if (
                optimizer_type in PROFILE_SCORING_OPTIMIZERS
                and not config.profile_scoring_rules
            ):
                raise ValueError(
                    f"optimizer '{optimizer_type}' requires profile_scoring_rules"
                )
            if optimizer_type == "routing" and not config.dspy_modules:
                raise ValueError("optimizer 'routing' requires dspy_modules")
            if optimizer_type == "modality" and not config.agent_mappings:
                raise ValueError("optimizer 'modality' requires agent_mappings")
            if optimizer_type == "modality" and (
                config.dspy_modules or config.profile_scoring_rules
            ):
                raise ValueError("optimizer 'modality' only accepts agent_mappings")
            if optimizer_type == "routing" and config.agent_mappings:
                raise ValueError("optimizer 'routing' does not accept agent_mappings")
            if optimizer_type in PROFILE_SCORING_OPTIMIZERS - {"routing"} and (
                config.dspy_modules or config.agent_mappings
            ):
                raise ValueError(
                    f"optimizer '{optimizer_type}' only accepts profile_scoring_rules"
                )

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary"""
        return {
            "tenant_id": self.tenant_id,
            "field_mappings": self.field_mappings.to_dict(),
            "synthetic_generation_timeout_seconds": self.synthetic_generation_timeout_seconds,
            "synthetic_generation_floor_count": self.synthetic_generation_floor_count,
            "optimizer_configs": {
                key: config.to_dict() for key, config in self.optimizer_configs.items()
            },
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SyntheticGeneratorConfig":
        """Create from dictionary. Raises if tenant_id is absent."""
        from cogniverse_foundation.common.tenant_utils import require_tenant_id

        allowed_fields = {
            "tenant_id",
            "field_mappings",
            "optimizer_configs",
            "synthetic_generation_timeout_seconds",
            "synthetic_generation_floor_count",
        }
        if set(data) != allowed_fields:
            missing = sorted(allowed_fields - data.keys())
            unknown = sorted(data.keys() - allowed_fields)
            raise ValueError(
                "SyntheticGeneratorConfig has invalid fields: "
                f"missing={missing} unknown={unknown}"
            )

        tenant_id = require_tenant_id(
            data.get("tenant_id"), source="SyntheticGeneratorConfig.from_dict"
        )
        field_mappings = FieldMappingConfig.from_dict(data.get("field_mappings", {}))

        optimizer_configs = {}
        for key, config_data in data.get("optimizer_configs", {}).items():
            optimizer_configs[key] = OptimizerGenerationConfig.from_dict(config_data)

        return cls(
            tenant_id=tenant_id,
            field_mappings=field_mappings,
            optimizer_configs=optimizer_configs,
            synthetic_generation_timeout_seconds=data.get(
                "synthetic_generation_timeout_seconds", 300.0
            ),
            synthetic_generation_floor_count=data.get(
                "synthetic_generation_floor_count", 1
            ),
        )

    def get_optimizer_config(
        self, optimizer_type: str
    ) -> Optional[OptimizerGenerationConfig]:
        """Get configuration for a specific optimizer"""
        return self.optimizer_configs.get(optimizer_type)
