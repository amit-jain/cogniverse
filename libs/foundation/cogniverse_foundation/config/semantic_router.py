"""Apply opt-in semantic routing to an LLM endpoint config.

When ``SemanticRouterConfig.enabled`` is set, an ``LLMEndpointConfig`` is
rewritten to target the semantic router (``semantic_router_url``) instead of
the model backend, and two authz headers are attached per request:

  - tenant identity -> ``user_id_header`` (default ``x-authz-user-id``) = the
    ``tenant_id``
  - tenant tier     -> ``tier_header`` (default ``x-authz-user-groups``),
    the tenant's stored tier, resolved by the caller through
    ``cogniverse_foundation.config.tenant_tiers``

The router's authz signal requires the identity header and refuses to evaluate
role bindings without it (no silent bypass); it then picks the model +
reasoning mode from the tier and the router entry the call names, and never
reads the request content. It drops both headers before the request leaves
for a model backend. The resolved headers are merged onto any
``extra_headers`` already on the endpoint (they win on key collision).
``create_dspy_lm`` then forwards them to litellm. When routing is disabled the
endpoint is returned unchanged, so the direct-to-backend path is identical.
"""

from __future__ import annotations

import copy
from typing import TYPE_CHECKING, Dict, Mapping, Optional

from cogniverse_foundation.config.llm_factory import (
    create_budgeted_dspy_lm,
    create_dspy_lm,
    dspy_lm_kwargs,
)
from cogniverse_foundation.config.unified_config import (
    LLMConfig,
    LLMEndpointConfig,
    RouterTier,
    SemanticRouterConfig,
)
from cogniverse_foundation.telemetry.span_contract import LLM_SERVED_MODEL_ATTRIBUTE

if TYPE_CHECKING:
    import dspy


# Which router entry a call site takes. A bounded call — one whose output is a
# selection from a fixed vocabulary, a short structured record, or a one-line
# transformation — enters on the classification entrypoint, which serves the
# basic model with reasoning off to every tier. A free-form call enters on the
# auto alias, which serves the pro tier the reasoning model with thinking
# allowed and the other tiers the basic model with reasoning off. A written
# answer enters on the answer entrypoint, which serves the reasoning model
# with reasoning off to every tier. Every entry decides from the tenant tier
# alone.
CLASSIFICATION_CALL_SITES: frozenset[str] = frozenset(
    {
        "code_search_agent",
        "entity_extraction_agent",
        "gateway_agent",
        "orchestrator_agent",
        "profile_selection_agent",
        "query_enhancement_agent",
        "search_agent",
        "search_plan_agent",
        "wiki_search_agent",
    }
)

# Short free-form calls made inside a free-form agent. They enter on the
# short-reasoning entrypoint, whose recipe serves each tier the model and
# reasoning mode the auto alias serves it.
SHORT_REASONING_CALL_SITES: frozenset[str] = frozenset(
    {
        "deep_research_decomposition",
        "deep_research_evaluation",
    }
)

# Answers written from found items. They enter on the answer entrypoint.
ANSWER_CALL_SITES: frozenset[str] = frozenset({"cited_answer_agent"})

FREE_FORM_CALL_SITES: frozenset[str] = frozenset(
    {
        "audio_analysis_agent",
        "audit_explanation_agent",
        "citation_tracing_agent",
        "coding_agent",
        "contradiction_reconciliation_agent",
        "cross_tenant_comparison_agent",
        "deep_research_agent",
        "detailed_report_agent",
        "document_agent",
        "dynamic_dspy_module",
        "federated_query_agent",
        "image_search_agent",
        "kg_traversal_agent",
        "knowledge_summarization_agent",
        "multi_document_synthesis_agent",
        "rlm_inference",
        "summarizer_agent",
        "temporal_reasoning_agent",
        "text_analysis_agent",
        "vlm_interface",
    }
)


def routed_model_for(config: SemanticRouterConfig, call_site: str) -> str:
    """The router model name ``call_site`` sends.

    A call site in no named set takes the auto alias, so an agent added
    without a classification takes the free-form entry rather than silently
    inheriting a bounded decision that does not fit it.
    """
    if call_site in CLASSIFICATION_CALL_SITES:
        return config.classification_model
    if call_site in SHORT_REASONING_CALL_SITES:
        return config.short_reasoning_model
    if call_site in ANSWER_CALL_SITES:
        return config.answer_model
    return config.routed_model


def resolve_semantic_router_headers(
    config: SemanticRouterConfig, tenant_id: str, tier: RouterTier
) -> Optional[Dict[str, str]]:
    """Resolve the authz routing headers for a request.

    Returns ``None`` when routing is disabled. Otherwise returns two headers:
    the tenant identity (``user_id_header`` = ``tenant_id``) and the tenant
    tier (``tier_header`` = ``tier``, the tenant's stored attribute the caller
    resolved for this request). The router's authz signal requires the identity
    header — it refuses to evaluate role bindings on the tier/group header
    alone.
    """
    if not config.enabled:
        return None
    return {
        config.user_id_header: tenant_id,
        config.tier_header: tier,
    }


def apply_semantic_routing(
    endpoint: LLMEndpointConfig,
    config: SemanticRouterConfig,
    tenant_id: str,
    tier: RouterTier,
    call_site: str,
) -> LLMEndpointConfig:
    """Return an endpoint routed through the semantic router, or the original.

    When ``config.enabled`` is False the input ``endpoint`` is returned as-is
    (same object). When enabled, a deep copy is returned with ``api_base`` set
    to ``config.semantic_router_url``, ``model`` set to the router entry
    ``call_site`` takes (the router resolves models by its own catalog names,
    aliases and entrypoints, and rejects raw provider model ids with a 400),
    and the resolved tier header merged onto ``extra_headers``.

    Raises ``ValueError`` if routing is enabled but ``semantic_router_url`` is
    empty — a misconfiguration that would otherwise silently send LLM traffic
    to the wrong place.
    """
    if not config.enabled:
        return endpoint
    if not config.semantic_router_url:
        raise ValueError(
            "SemanticRouterConfig.enabled is True but semantic_router_url is "
            "empty; set it to the semantic router's OpenAI-compatible endpoint"
        )

    headers = resolve_semantic_router_headers(config, tenant_id, tier)
    merged = dict(endpoint.extra_headers or {})
    merged.update(headers or {})

    routed = copy.deepcopy(endpoint)
    routed.api_base = config.semantic_router_url
    routed.model = routed_model_for(config, call_site)
    routed.extra_headers = merged
    return routed


def resolve_semantic_router_config(config_accessor: object) -> SemanticRouterConfig:
    """Return the ``SemanticRouterConfig`` from an object exposing
    ``get_semantic_router()`` (e.g. ``ConfigUtils``).

    A disabled default is returned only when routing is genuinely not
    configured: the accessor is absent/not callable, or (a test hazard) yields
    a non-``SemanticRouterConfig`` such as a bare ``MagicMock`` whose auto
    attributes would otherwise look enabled. Any error raised by the accessor
    propagates — a broken config store must surface, not silently disable
    routing.
    """
    accessor = getattr(config_accessor, "get_semantic_router", None)
    if not callable(accessor):
        return SemanticRouterConfig()
    router = accessor()
    return (
        router if isinstance(router, SemanticRouterConfig) else SemanticRouterConfig()
    )


def record_served_model(response: object) -> None:
    """Stamp the completion's ``model`` on the current span, when there is one.

    ``response`` is what ``dspy.LM.forward`` returns: a litellm response whose
    ``model`` attribute is the backend's served model name, or a mapping with
    the same key. Outside any span there is nowhere to record it.
    """
    from opentelemetry import trace

    model = getattr(response, "model", None)
    if model is None and isinstance(response, dict):
        model = response.get("model")
    if not model:
        return
    span = trace.get_current_span()
    if span.get_span_context().is_valid:
        span.set_attribute(LLM_SERVED_MODEL_ATTRIBUTE, str(model))


# The inference services the router serves the pro tier's free-form calls and
# every tier's written answers from: the pro pod when it is deployed, else a
# teacher that serves, else the student, the one serving model.
PRO_SERVICE = "vllm_llm_pro"
TEACHER_SERVICE = "vllm_llm_teacher"


def pro_tier_endpoint(
    llm_config: LLMConfig,
    inference_service_urls: Mapping[str, str],
    student: LLMEndpointConfig,
) -> Optional[LLMEndpointConfig]:
    """The endpoint the router serves the pro tier's free-form calls and
    every tier's written answers from.

    ``llm_config.pro`` when ``PRO_SERVICE`` is deployed. Otherwise the teacher
    when ``TEACHER_SERVICE`` is deployed, and ``student`` when neither is.
    ``None`` when the deployed service has no endpoint configured.
    """
    if PRO_SERVICE in inference_service_urls:
        return llm_config.pro
    if TEACHER_SERVICE not in inference_service_urls:
        return student
    return llm_config.teacher


def _serving_endpoint(endpoint: LLMEndpointConfig):
    from cogniverse_foundation.config.routed_lm import ServingEndpoint

    return ServingEndpoint(
        api_base=endpoint.api_base,
        model=endpoint.model,
        context_window=endpoint.context_window,
        num_retries=endpoint.num_retries,
        request_timeout=endpoint.request_timeout,
    )


def create_routed_lm(
    endpoint: LLMEndpointConfig,
    config: SemanticRouterConfig,
    tenant_id: str,
    tier: RouterTier,
    call_site: str,
    pro_endpoint: Optional[LLMEndpointConfig] = None,
) -> "dspy.LM":
    """Build the LM for ``tenant_id`` on ``tier``, routed through the router
    when ``config.enabled``.

    Composes ``apply_semantic_routing`` + the LM constructor — the single way
    an agent builds a semantic-router-aware LM. When routing is disabled the LM
    targets the endpoint's own ``api_base`` unchanged.

    On the routed path the LM is a ``RoutedLM``: a failed completion raises a
    ``RoutedLMCallFailed`` subclass naming the tenant, the tier, the routed
    model and the upstream status, so a credential refusal is distinguishable
    from a quota, an outage and a request the router would not accept.
    Successful completions record their served model on the current span.

    The LM also carries the endpoints the router may serve its calls from,
    which bound its prompts (``RoutedLM.prompt_allowance``). ``endpoint`` is
    the student: it serves the classification and vision entries on every
    tier and the free-form entries on free and base. On pro the free-form
    entries are served by ``pro_endpoint``, or by the student when that fails
    and is another endpoint; with no ``pro_endpoint`` those endpoints are not
    known. The answer entry is served by ``pro_endpoint`` alone on every tier,
    and a failure there is the call's failure. None are known when
    ``endpoint`` is the router itself.
    """
    routed = apply_semantic_routing(
        endpoint=endpoint,
        config=config,
        tenant_id=tenant_id,
        tier=tier,
        call_site=call_site,
    )
    if not config.enabled:
        return create_dspy_lm(routed, tenant_id=tenant_id)

    from cogniverse_foundation.config.routed_lm import RoutedLM

    student = (
        _serving_endpoint(endpoint)
        if endpoint.api_base and endpoint.api_base != config.semantic_router_url
        else None
    )
    if student is None:
        served_by = ()
    elif routed.model == config.answer_model:
        served_by = (_serving_endpoint(pro_endpoint),) if pro_endpoint else ()
    elif tier != "pro" or routed.model == config.classification_model:
        served_by = (student,)
    elif pro_endpoint is None:
        served_by = ()
    else:
        served_by = tuple(dict.fromkeys((_serving_endpoint(pro_endpoint), student)))
    return RoutedLM(
        routed.model,
        tenant_id=tenant_id,
        cache_tenant_id=tenant_id,
        tier=tier,
        vision_model=config.vision_model,
        served_by=served_by,
        student_endpoint=student,
        student_model=(
            config.classification_model
            if routed.model in (config.routed_model, config.short_reasoning_model)
            and pro_endpoint != endpoint
            else None
        ),
        **dspy_lm_kwargs(routed),
    )


def ingest_lm_context_for(endpoint: LLMEndpointConfig):
    """Return a direct ``dspy.context`` for ingestion-time LM calls.

    Ingestion never routes through the semantic-router: a client that gives
    up on a long generation must reach vLLM directly so the request is
    aborted on disconnect instead of running to ``max_tokens``.

    The LM is budgeted: an ingest segment long enough to overflow the served
    window raises with the window and the measured input instead of reaching
    the provider as a context-length rejection.
    """
    import dspy

    return dspy.context(lm=create_budgeted_dspy_lm(endpoint))


def routed_lm_context_for(
    config_manager: object,
    tenant_id: str,
    agent_name: str,
    endpoint: Optional[LLMEndpointConfig] = None,
    call_site: Optional[str] = None,
):
    """Return a ``dspy.context`` binding the LM for a request, routed through
    the semantic router when ``semantic_router`` is enabled.

    The single entry point every agent uses to make its per-request DSPy call
    semantic-router-aware. There is exactly one input for the LM — the agent's
    ``endpoint`` (an ``LLMEndpointConfig``):

    - Enabled: the endpoint is routed through the semantic router (api_base +
      tenant-tier header) for ``tenant_id``; the tier comes from the tenant's
      stored attribute, read through the same config manager the request
      already carries, and the model becomes the router entry ``agent_name``
      takes — the classification entrypoint for a bounded-output agent, the
      auto alias otherwise — so the router picks the concrete model itself.
    - Disabled: the LM is built directly from the same endpoint — the plain
      direct-to-backend path, not a fallback.

    When ``endpoint`` is omitted the endpoint is resolved from config for
    ``agent_name`` on the enabled path (``agent_name`` selects which endpoint,
    not any routing signal). ``call_site`` names the router entry when one
    call inside the agent takes a different entry from the agent's own; it
    defaults to ``agent_name``. On the direct path, an ambient
    ``BodyBoundedLM`` is bound to the request tenant, sharing its response
    cache.
    """
    from contextlib import nullcontext

    import dspy

    from cogniverse_foundation.config.body_bounded_lm import BodyBoundedLM
    from cogniverse_foundation.config.tenant_tiers import resolve_tenant_tier
    from cogniverse_foundation.config.utils import get_config

    def _direct():
        # Router disabled: the endpoint's own LM, or the ambient
        # dspy.settings.lm when the agent supplied no endpoint. This is the
        # feature being off, NOT an error fallback.
        if endpoint is not None:
            return dspy.context(lm=create_dspy_lm(endpoint, tenant_id=tenant_id))
        ambient = dspy.settings.lm
        if tenant_id and isinstance(ambient, BodyBoundedLM):
            return dspy.context(lm=ambient.for_tenant(tenant_id))
        return nullcontext()

    # No config manager (standalone agent process without a config store)
    # means there is nowhere to read semantic_router config from — the
    # feature cannot be enabled, so the direct path is the defined
    # behaviour, not a fallback.
    if config_manager is None:
        return _direct()

    cfg = get_config(tenant_id=tenant_id, config_manager=config_manager)
    router = resolve_semantic_router_config(cfg)
    if not router.enabled:
        return _direct()
    llm_config = cfg.get_llm_config()
    ep = endpoint if endpoint is not None else llm_config.resolve(agent_name)
    tier = resolve_tenant_tier(cfg, tenant_id)
    return dspy.context(
        lm=create_routed_lm(
            ep,
            router,
            tenant_id,
            tier,
            call_site=call_site or agent_name,
            pro_endpoint=pro_tier_endpoint(llm_config, cfg.inference_service_urls, ep),
        )
    )


async def routed_lm_context_for_async(
    config_manager: object,
    tenant_id: str,
    agent_name: str,
    endpoint: Optional[LLMEndpointConfig] = None,
    call_site: Optional[str] = None,
):
    """Build :func:`routed_lm_context_for`'s context off the event loop.

    The entry point for every coroutine: resolving the router config and the
    tenant's tier is a TTL-expiring config-store read — a backend GET with
    retries and backoff — which stalls the whole loop when it runs inline on a
    serving task.

    The returned context manager is **unentered**. ``dspy.context`` binds
    through a ContextVar at ``__enter__``, so the caller enters it on its own
    request task and the bind stays that request's.
    """
    import asyncio

    return await asyncio.to_thread(
        routed_lm_context_for,
        config_manager,
        tenant_id,
        agent_name,
        endpoint,
        call_site,
    )
