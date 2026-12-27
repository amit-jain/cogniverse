"""Unified FastAPI Runtime - Single entry point for all Cogniverse services.

This replaces 10+ scattered FastAPI apps with a single, unified runtime that:
- Dynamically loads backends/agents from configs/config.json
- Consolidates all endpoints under one service
- Enables clean deployment and scaling
"""

import os as _bootstrap_os

# OpenInference DSPy instrumentation runs once, before any other import,
# and is never undone: its uninstrument() strips DSPy's own callback
# decorators along with its wrappers. Every DSPy span is routed through
# the tenant in scope to that tenant's tracer, resolved per span.
if _bootstrap_os.environ.get("OPENINFERENCE_DSPY") == "1":
    from openinference.instrumentation.dspy import (
        DSPyInstrumentor as _DSPyInstrumentor,
    )

    from cogniverse_foundation.telemetry.tenant_routing import (
        TenantRoutingTracerProvider as _TenantRoutingTracerProvider,
    )

    _DSPyInstrumentor().instrument(
        tracer_provider=_TenantRoutingTracerProvider(
            resolve_tracer=lambda tenant_id: (
                get_telemetry_manager()._get_tracer_for_project(tenant_id, None)
            )
        )
    )

import asyncio
import gc
import json
import logging
import os
import threading
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import (
    TYPE_CHECKING,
    Any,
    AsyncIterator,
    Awaitable,
    Callable,
    Mapping,
    TypeVar,
)

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.openapi.docs import (
    get_redoc_html,
    get_swagger_ui_html,
    get_swagger_ui_oauth2_redirect_html,
)
from fastapi.responses import JSONResponse
from fastapi.routing import iter_route_contexts

from cogniverse_core.common.media.config import MediaConfig
from cogniverse_core.common.media.locator import (
    prewarm_s3_filesystem as _prewarm_s3_filesystem,
)
from cogniverse_core.common.tenant_utils import SYSTEM_TENANT_ID
from cogniverse_core.memory.manager import affirm_memory_profile
from cogniverse_core.registries.agent_registry import AgentRegistry
from cogniverse_core.registries.backend_registry import (
    BackendRegistry,
    leased_backend,
)
from cogniverse_foundation.config.entrypoint_env import (
    resolve_library_env_defaults as _resolve_library_env_defaults_from_entrypoint,
)
from cogniverse_foundation.config.inference_service import parse_inference_service_urls
from cogniverse_foundation.config.text_embedding import text_embedder
from cogniverse_foundation.config.utils import get_config
from cogniverse_foundation.telemetry.manager import (
    configure_telemetry_endpoints,
    get_telemetry_manager,
)

# Import routers
from cogniverse_runtime.admin import tenant_manager
from cogniverse_runtime.agent_dispatcher import GATEWAY_AGENT_CACHE_CAPACITY
from cogniverse_runtime.backend_startup import _bootstrap_metadata_schemas
from cogniverse_runtime.config_loader import get_config_loader
from cogniverse_runtime.entrypoint_env import (
    configure_runtime_library_defaults as _configure_runtime_library_defaults_from_entrypoint,
)
from cogniverse_runtime.harness_keys import HarnessKeyStore
from cogniverse_runtime.routers import (
    admin,
    ag_ui,
    agents,
    approvals,
    config_entries,
    debug,
    embedding_atlas,
    events,
    graph,
    health,
    ingestion,
    knowledge,
    openai_compat,
    optimization_framework,
    optimization_report,
    orchestration_annotations,
    routing_decisions,
    search,
    telemetry_metrics,
    tenant,
    training_examples,
    wiki,
)
from cogniverse_runtime.synthetic_config import parse_synthetic_runtime_config
from cogniverse_synthetic.api import router as synthetic_router

if TYPE_CHECKING:
    from cogniverse_foundation.config.unified_config import LLMConfig

logger = logging.getLogger(__name__)

_RUNTIME_LOG_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"


@dataclass
class _SharedA2AProtocol:
    app: Any
    handler: Any
    task_store: Any
    skill_ids: tuple[str, ...]

    async def close(self) -> None:
        """Drain the request handler before closing its owned Redis client."""
        try:
            await self.handler.close()
        finally:
            await self.task_store.close()


def _a2a_settings_from_env(environ: Mapping[str, str]) -> dict[str, Any]:
    """The A2A protocol settings the ``A2A_*`` variables select.

    Unset variables take the production defaults; a value that is not a
    number is refused by name.
    """
    from cogniverse_runtime.a2a_request_handler import max_concurrent_cancels_from_env

    def number(name: str, default: int | float, kind: type) -> Any:
        raw = environ.get(name)
        if raw is None:
            return default
        try:
            return kind(raw)
        except ValueError:
            expected = "an integer" if kind is int else "a number"
            raise ValueError(f"{name} must be {expected}, got {raw!r}") from None

    return {
        "max_tasks": number("A2A_MAX_TASKS", 10000, int),
        "lease_seconds": number("A2A_TASK_LEASE_SECONDS", 30.0, float),
        "cancel_timeout_seconds": number("A2A_CANCEL_TIMEOUT_SECONDS", 10.0, float),
        "drain_timeout_seconds": number("A2A_DRAIN_TIMEOUT_SECONDS", 30.0, float),
        "max_concurrent_cancels": max_concurrent_cancels_from_env(environ),
        "max_concurrent_resubscriptions": number(
            "A2A_MAX_CONCURRENT_RESUBSCRIPTIONS", 64, int
        ),
        "redis_timeout_seconds": number("A2A_REDIS_TIMEOUT_SECONDS", 5.0, float),
        "redis_max_connections": number("A2A_REDIS_MAX_CONNECTIONS", 128, int),
    }


def _check_a2a_settings(
    *,
    max_tasks: int,
    lease_seconds: float,
    cancel_timeout_seconds: float,
    drain_timeout_seconds: float,
    max_concurrent_cancels: int,
    max_concurrent_resubscriptions: int,
    redis_timeout_seconds: float,
    redis_max_connections: int,
) -> None:
    """Refuse A2A settings that cannot serve, before Redis is touched."""
    if max_tasks < 1:
        raise ValueError(f"A2A_MAX_TASKS (max_tasks) must be >= 1, got {max_tasks}")
    for name, key, value in (
        ("A2A_TASK_LEASE_SECONDS", "lease_seconds", lease_seconds),
        (
            "A2A_CANCEL_TIMEOUT_SECONDS",
            "cancel_timeout_seconds",
            cancel_timeout_seconds,
        ),
        ("A2A_DRAIN_TIMEOUT_SECONDS", "drain_timeout_seconds", drain_timeout_seconds),
    ):
        if not value > 0:
            raise ValueError(f"{name} ({key}) must be > 0, got {value}")
    # A blocking read waits up to one second server-side.
    if redis_timeout_seconds <= 1:
        raise ValueError(
            "A2A_REDIS_TIMEOUT_SECONDS (redis_timeout_seconds) must be > 1, got "
            f"{redis_timeout_seconds}"
        )
    if max_concurrent_cancels < 1:
        raise ValueError(
            "A2A_MAX_CONCURRENT_CANCELS (max_concurrent_cancels) must be >= 1, "
            f"got {max_concurrent_cancels}"
        )
    if max_concurrent_resubscriptions < 1:
        raise ValueError(
            "A2A_MAX_CONCURRENT_RESUBSCRIPTIONS (max_concurrent_resubscriptions) "
            f"must be >= 1, got {max_concurrent_resubscriptions}"
        )
    # Every resubscription holds one pooled connection and the cancel
    # listener another; the rest serve every other command.
    if redis_max_connections < max_concurrent_resubscriptions + 2:
        raise ValueError(
            "A2A_REDIS_MAX_CONNECTIONS (redis_max_connections) must be at least "
            "A2A_MAX_CONCURRENT_RESUBSCRIPTIONS + 2 "
            f"({max_concurrent_resubscriptions + 2}), got {redis_max_connections}"
        )


async def _validate_a2a_redis(redis_url: str, settings: Mapping[str, Any]) -> None:
    """Refuse unusable A2A settings or Redis before anything else starts."""
    from cogniverse_runtime.a2a_task_store import RedisTaskStore

    _check_a2a_settings(**settings)
    store = await RedisTaskStore.from_url(
        redis_url, timeout_seconds=settings["redis_timeout_seconds"], max_connections=1
    )
    await store.close()


# Seconds between background attempts at a metadata deploy that found the
# deployment lease held at startup.
METADATA_DEPLOY_RETRY_SECONDS = 30.0


async def _deploy_metadata_schemas_at_startup(
    schema_manager: Any, application_name: str
) -> asyncio.Task | None:
    """Deploy the metadata schemas unless the live ones and the live
    services.xml tuning already match.

    A deploy that waits out another deployer's lease does not fail startup:
    it is retried in the background, and the returned task is that retry.
    """
    from cogniverse_runtime.backend_startup import deployed_application_current

    if await asyncio.to_thread(deployed_application_current, schema_manager):
        logger.info(
            "Metadata schemas and services tuning are live and current; "
            "startup deploy skipped"
        )
        return None
    try:
        await asyncio.to_thread(
            schema_manager.upload_metadata_schemas,
            app_name=application_name,
            allow_schema_removal=False,
        )
    except TimeoutError as exc:
        logger.warning(
            "Metadata schema deploy did not get the deployment lease (%s); "
            "retrying every %.0fs in the background",
            exc,
            METADATA_DEPLOY_RETRY_SECONDS,
        )
        return asyncio.create_task(
            _retry_metadata_deploy(schema_manager, application_name),
            name="metadata-schema-deploy-retry",
        )
    logger.info("Metadata schemas deployed via system backend")
    return None


async def _retry_metadata_deploy(schema_manager: Any, application_name: str) -> None:
    """Retry the startup metadata deploy until it gets the deployment lease,
    unless a peer has deployed the same metadata schemas meanwhile."""
    from cogniverse_runtime.backend_startup import deployed_application_current

    while True:
        await asyncio.sleep(METADATA_DEPLOY_RETRY_SECONDS)
        if await asyncio.to_thread(deployed_application_current, schema_manager):
            logger.info(
                "Metadata schemas and services tuning are live and current; "
                "background deploy skipped"
            )
            return
        try:
            await asyncio.to_thread(
                schema_manager.upload_metadata_schemas,
                app_name=application_name,
                allow_schema_removal=False,
            )
        except TimeoutError as exc:
            logger.warning("Metadata schema deploy still waiting: %s", exc)
            continue
        except Exception:
            logger.exception("Background metadata schema deploy failed; not retried")
            return
        logger.info("Metadata schemas deployed via system backend in the background")
        return


# Seconds between attempts at a startup schema migration that did not complete.
SCHEMA_MIGRATION_RETRY_SECONDS = 30.0


async def _migrate_drifted_schemas(
    resolve_registry: Callable[[], Any],
    stop: threading.Event | None = None,
) -> None:
    """Redeploy every tenant schema registered with a definition other than
    the shipped one.

    Runs in the background once startup completes, resolving the schema
    registry off the loop. A run that does not complete — the deployment
    lease held by a peer for the whole wait, the config server or the config
    store unreachable, a peer's registration racing a redeploy — is logged
    and run again every ``SCHEMA_MIGRATION_RETRY_SECONDS`` until one does.
    A completed run logs the schemas it redeployed, those of tenants marked
    deleted that it left undeployed and, at ERROR, each tenant schema whose
    redeploy the backend refused. Once ``stop`` is set no further run or
    tenant redeploy starts.
    """
    while stop is None or not stop.is_set():
        try:
            schema_registry = await asyncio.to_thread(resolve_registry)
            result = await asyncio.to_thread(
                schema_registry.redeploy_drifted_schemas,
                should_stop=stop.is_set if stop is not None else None,
            )
        except TimeoutError as exc:
            logger.warning(
                "Migration of drifted schemas did not get the deployment lease "
                "(%s); retrying in %.0fs",
                exc,
                SCHEMA_MIGRATION_RETRY_SECONDS,
            )
        except Exception as exc:
            logger.warning(
                "Migration of drifted schemas did not complete (%s: %s); "
                "retrying in %.0fs",
                type(exc).__name__,
                exc,
                SCHEMA_MIGRATION_RETRY_SECONDS,
                exc_info=True,
            )
        else:
            logger.info("Migration of drifted schemas redeployed %s", result.redeployed)
            if result.skipped:
                logger.info(
                    "Migration of drifted schemas stopped before redeploying %s; "
                    "the next runtime start redeploys them",
                    result.skipped,
                )
            if result.deleted:
                logger.info(
                    "Migration of drifted schemas left %s undeployed: their "
                    "tenant is marked deleted",
                    result.deleted,
                )
            for refusal in result.refused:
                logger.error(
                    "Migration of drifted schemas could not redeploy %s for tenant "
                    "%s: %s",
                    refusal.schema_name,
                    refusal.tenant_id,
                    refusal.error,
                )
            return
        await asyncio.sleep(SCHEMA_MIGRATION_RETRY_SECONDS)


async def _build_shared_a2a_protocol(
    *,
    agent_registry: Any,
    dispatcher: Any,
    redis_url: str,
    replica_id: str,
    max_tasks: int,
    lease_seconds: float,
    cancel_timeout_seconds: float,
    drain_timeout_seconds: float,
    max_concurrent_cancels: int,
    max_concurrent_resubscriptions: int,
    redis_timeout_seconds: float,
    redis_max_connections: int,
) -> _SharedA2AProtocol:
    """Validate Redis and construct the replica-safe A2A protocol app."""
    _check_a2a_settings(
        max_tasks=max_tasks,
        lease_seconds=lease_seconds,
        cancel_timeout_seconds=cancel_timeout_seconds,
        drain_timeout_seconds=drain_timeout_seconds,
        max_concurrent_cancels=max_concurrent_cancels,
        max_concurrent_resubscriptions=max_concurrent_resubscriptions,
        redis_timeout_seconds=redis_timeout_seconds,
        redis_max_connections=redis_max_connections,
    )
    from a2a.server.apps.jsonrpc.starlette_app import A2AStarletteApplication
    from a2a.types import AgentCapabilities, AgentCard, AgentSkill

    from cogniverse_runtime.a2a_executor import CogniverseAgentExecutor
    from cogniverse_runtime.a2a_request_handler import RedisRequestHandler
    from cogniverse_runtime.a2a_task_store import RedisTaskStore

    task_store = await RedisTaskStore.from_url(
        redis_url,
        max_tasks=max_tasks,
        enforce_leases=True,
        timeout_seconds=redis_timeout_seconds,
        max_connections=redis_max_connections,
    )
    handler: RedisRequestHandler | None = None
    try:
        skill_ids = tuple(
            name
            for name in agent_registry.list_agents()
            if agent_registry.get_agent(name) is not None
        )
        skills = [
            AgentSkill(
                id=name,
                name=name,
                description=(
                    f"Agent: {name} "
                    f"({', '.join(agent_registry.get_agent(name).capabilities)})"
                ),
                tags=list(agent_registry.get_agent(name).capabilities),
            )
            for name in skill_ids
        ]
        card = AgentCard(
            name="Cogniverse Runtime",
            description="Multi-agent AI platform for content intelligence",
            url="http://localhost:8000/a2a",
            version="1.0.0",
            default_input_modes=["text"],
            default_output_modes=["text"],
            capabilities=AgentCapabilities(streaming=True),
            skills=skills
            or [
                AgentSkill(
                    id="default",
                    name="default",
                    description="Default agent skill",
                    tags=["general"],
                )
            ],
        )
        handler = RedisRequestHandler(
            agent_executor=CogniverseAgentExecutor(dispatcher=dispatcher),
            task_store=task_store,
            replica_id=replica_id,
            lease_seconds=lease_seconds,
            cancel_timeout_seconds=cancel_timeout_seconds,
            drain_timeout_seconds=drain_timeout_seconds,
            max_concurrent_cancels=max_concurrent_cancels,
            max_concurrent_resubscriptions=max_concurrent_resubscriptions,
        )
        await handler.start()
        protocol_app = A2AStarletteApplication(
            agent_card=card,
            http_handler=handler,
        ).build()
        return _SharedA2AProtocol(
            app=protocol_app,
            handler=handler,
            task_store=task_store,
            skill_ids=skill_ids,
        )
    except BaseException:
        if handler is not None:
            await handler.close()
        await task_store.close()
        raise


def _configure_runtime_logging() -> None:
    """Attach a stream handler to the root logger under ``LOG_LEVEL``.

    Uvicorn configures only its own loggers; a pre-existing root handler
    (pytest, an embedding host) is left in charge. The Vespa HTTP client's
    per-response INFO record is emitted only under ``LOG_LEVEL=DEBUG``.
    """
    root = logging.getLogger()
    if root.handlers:
        return
    level_name = os.environ.get("LOG_LEVEL", "INFO").upper()
    level = logging.getLevelNamesMapping().get(level_name)
    if level is None:
        raise ValueError(f"LOG_LEVEL={level_name!r} is not a logging level name")
    logging.basicConfig(level=level, format=_RUNTIME_LOG_FORMAT)
    logging.getLogger("httpr").setLevel(
        logging.DEBUG if level <= logging.DEBUG else logging.WARNING
    )


_configure_runtime_logging()

# Bound on cached per-tenant GraphManagers. Least-recently-used tenants
# rebuild on their next graph access; tenant delete evicts eagerly via the
# registered-cache hook.
GRAPH_MANAGER_CACHE_CAPACITY = 64


def _build_graph_manager_factory(resolve_graph_backend, config_manager):
    """Build the per-tenant GraphManager factory used by the graph router.

    Extracted from the lifespan so the caching/eviction behavior is
    unit-testable without booting the runtime.
    """
    from cogniverse_agents.graph.graph_manager import GraphManager
    from cogniverse_foundation.caching import TenantLRUCache, register_tenant_cache

    _graph_managers: TenantLRUCache[GraphManager] = register_tenant_cache(
        TenantLRUCache(capacity=GRAPH_MANAGER_CACHE_CAPACITY)
    )

    def _graph_manager_factory(tenant_id: str, deploy: bool = True) -> GraphManager:
        """Return a GraphManager for the given tenant, building on demand.

        Each tenant gets a dedicated knowledge_graph_<tenant> schema.
        The first access for a new tenant deploys the schema; subsequent
        accesses reuse the cached manager. Errors during schema deploy
        are non-fatal — the manager still constructs and the first
        feed/query attempt surfaces the real error.

        ``deploy`` MUST be False on read-only paths. deploy_schema
        triggers a Vespa global app-redeploy that reconfigures the
        content cluster and can drop rows another process just fed but
        Vespa hasn't flushed — a read then loses the documents it was
        meant to return. Read-built managers are not cached so the
        first writer still deploys.

        Canonicalizes the tenant_id so the schema name matches what
        POST /admin/tenants stored it under. Without this, /graph/upsert
        with a simple-form tenant_id ("acme") deploys
        ``knowledge_graph_acme`` while the rest of the stack expects
        ``knowledge_graph_acme_acme`` — and the simple-form schema
        becomes an orphan the canonical-form DELETE cannot reap.
        """
        from cogniverse_core.common.tenant_utils import canonical_tenant_id

        tenant_id = canonical_tenant_id(tenant_id)

        def _build() -> GraphManager:
            if deploy:
                try:
                    with leased_backend(resolve_graph_backend) as graph_backend:
                        graph_backend.schema_registry.deploy_schema(
                            tenant_id=tenant_id, base_schema_name="knowledge_graph"
                        )
                except Exception as schema_err:
                    logger.warning(
                        f"Knowledge graph schema deploy for tenant {tenant_id} "
                        f"skipped: {schema_err}"
                    )

            sys_cfg = config_manager.get_system_config()
            embedder = text_embedder(sys_cfg)
            gliner_url = sys_cfg.inference_service_urls.get("gliner")
            if not gliner_url:
                raise RuntimeError(
                    "knowledge_graph requires gliner in INFERENCE_SERVICE_URLS. "
                    f"Available: {sorted(sys_cfg.inference_service_urls)}"
                )
            with leased_backend(resolve_graph_backend) as graph_backend:
                schema_name = graph_backend.get_tenant_schema_name(
                    tenant_id, "knowledge_graph"
                )
            return GraphManager(
                backend_resolver=resolve_graph_backend,
                tenant_id=tenant_id,
                schema_name=schema_name,
                embedder=embedder,
                gliner_inference_url=gliner_url,
            )

        if deploy:
            # get_or_set holds the cache lock across the build, so N
            # concurrent first-touches for a fresh tenant run deploy_schema
            # + the manager construction exactly once.
            return _graph_managers.get_or_set(tenant_id, _build)
        cached = _graph_managers.get(tenant_id)
        if cached is not None:
            return cached
        return _build()

    return _graph_manager_factory


def _semantic_router_config_from_env():
    """Build a ``SemanticRouterConfig`` from deployment env vars, or ``None``.

    The chart sets ``SEMANTIC_ROUTER_ENABLED`` + ``SEMANTIC_ROUTER_URL`` so a
    deployed runtime boots routing every agent's LLM call through the
    in-cluster semantic router. Returns ``None`` when routing is off (flag
    unset/false) or no URL is set — leaving the direct-to-backend path
    untouched. Extracted so it can be unit-tested without the FastAPI
    lifespan.

    A tenant's tier is its own stored attribute, read per request from the
    configuration store; no tier is configured here.
    """
    enabled = os.environ.get("SEMANTIC_ROUTER_ENABLED", "").lower() in (
        "1",
        "true",
        "yes",
    )
    url = os.environ.get("SEMANTIC_ROUTER_URL", "").strip()
    if not (enabled and url):
        return None

    from cogniverse_foundation.config.unified_config import SemanticRouterConfig

    return SemanticRouterConfig(enabled=True, semantic_router_url=url)


def _probe_phoenix_reachability() -> None:
    """Verify the TelemetryManager can actually emit a span at startup.

    TelemetryManager falls back to ``NoOpSpan`` when Phoenix is unreachable,
    which would leave observability dashboards empty with no signal in the
    runtime logs. This probe emits a real span via the global manager once
    at startup and surfaces the result.

    Behaviour:
    - If the probe succeeds: log INFO with the configured endpoint.
    - If it fails AND ``TELEMETRY_REQUIRED=true`` is set: raise
      ``RuntimeError`` to fail-fast at startup. Operators set this in
      production deployments where missing telemetry is a deploy-blocker.
    - If it fails and the env var is unset: log WARNING with the error
      and continue. Local development should not require Phoenix.

    Extracted into a helper so it can be unit-tested without spinning up
    the full FastAPI lifespan.
    """
    required = os.environ.get("TELEMETRY_REQUIRED", "").lower() in (
        "true",
        "1",
        "yes",
    )
    try:
        import socket
        from urllib.parse import urlparse

        from cogniverse_foundation.telemetry.manager import get_telemetry_manager

        tm = get_telemetry_manager()
        if not tm.config.enabled:
            logger.info(
                "Telemetry disabled in config — skipping Phoenix reachability probe"
            )
            return

        # Emitting a span proves nothing: TelemetryManager.span() swallows
        # tracer/export errors and yields a NoOpSpan, so the block never raises
        # even with Phoenix down — the probe always logged "OK". Actually check
        # the OTLP collector is listening with a TCP connect.
        endpoint = tm.config.otlp_endpoint
        parsed = urlparse(endpoint if "://" in endpoint else f"//{endpoint}")
        host = parsed.hostname or "localhost"
        port = parsed.port or 4317
        with socket.create_connection((host, port), timeout=5.0):
            pass

        logger.info(f"Phoenix reachability probe OK (otlp={endpoint})")
    except Exception as exc:
        msg = (
            f"Phoenix reachability probe FAILED: {exc}. "
            "Telemetry spans will fall back to NoOpSpan and dashboards "
            "will be empty until this is fixed."
        )
        if required:
            raise RuntimeError(
                f"{msg} (TELEMETRY_REQUIRED=true is set, refusing to start)"
            )
        logger.warning(msg)


def reaffirm_system_profiles(config_manager, config: dict) -> None:
    """Affirm the system profiles no ingestion profile deploy registers.

    Wiki pages are fed by WikiManager and agent memories by Mem0, so nothing
    else adds theirs. Affirming them once here — not on the request that first
    needs one — is what keeps a serving request from rewriting the system
    tenant's backend config, which every new tenant then rewrote again.

    Every tenant's search resolves them from the system tenant per request.
    ``wiki_semantic`` is READ from the loaded config dict (the same source the
    search backend resolves profiles from) — a hardcoded copy here
    drifted from config.json silently — and raises when missing, because wiki
    search cannot resolve without it. The memory profile is not a shipped
    ingestion profile: ``build_memory_profile`` owns its shape, the same
    definition the memory manager reads back.
    """
    from cogniverse_foundation.config.unified_config import BackendProfileConfig

    profiles = (config.get("backend") or {}).get("profiles") or {}
    raw = profiles.get("wiki_semantic")
    if raw is None:
        raise RuntimeError(
            "wiki_semantic profile missing from config — wiki search "
            "cannot resolve a profile of type 'wiki'"
        )
    config_manager.add_backend_profile(
        BackendProfileConfig.from_dict("wiki_semantic", raw),
        tenant_id=SYSTEM_TENANT_ID,
        service="backend",
    )
    affirm_memory_profile(config_manager)


def resolve_harness_api_keys(
    raw_keys: Mapping[str, str] | None, env: Mapping[str, str]
) -> dict[str, str]:
    """Resolve ``config["harness"]["api_keys"]`` into literal key -> tenant.

    A ``"$VAR"`` key resolves from ``env`` at the entrypoint so no bearer key
    ships in config.json; unset or empty variables and empty keys are dropped.
    The static map is one of two key sources — runtime-minted HarnessKeyStore
    keys are the other — and the /v1 surface rejects every request only when
    both are empty.
    """
    resolved: dict[str, str] = {}
    for key, key_tenant in (raw_keys or {}).items():
        if isinstance(key, str) and key.startswith("$"):
            literal = env.get(key[1:], "")
            if literal:
                resolved[literal] = key_tenant
        elif key:
            resolved[key] = key_tenant
    return resolved


def _log_workflow_submission_status() -> None:
    """Log whether workflow-engine submission is enabled, at startup."""
    from cogniverse_runtime.config_loader import get_workflow_settings

    settings = get_workflow_settings()
    if settings.api_url:
        logger.info(
            "Workflow submission enabled (url=%s, namespace=%s)",
            settings.api_url,
            settings.namespace,
        )
    else:
        logger.warning(
            "WORKFLOW_API_URL not set — scheduled jobs will be persisted but "
            "never trigger. Set WORKFLOW_API_URL in deployment to enable."
        )


CONFIG_STORE_REPROBE_ATTEMPTS = 12
CONFIG_STORE_REPROBE_INTERVAL_S = 10.0

# How long a worker's startup config writes wait out a config store that does
# not answer: each read already retries for about 4 s (the store's own
# attempts), and a Vespa that stopped answering between the startup backend
# wait and these writes gets the rest.
STARTUP_CONFIG_WRITE_BUDGET_S = 60.0
STARTUP_CONFIG_WRITE_RETRY_INTERVAL_S = 1.0

_Written = TypeVar("_Written")


def write_startup_config(
    write: Callable[[], _Written],
    what: str,
    *,
    budget_s: float = STARTUP_CONFIG_WRITE_BUDGET_S,
    retry_interval_s: float = STARTUP_CONFIG_WRITE_RETRY_INTERVAL_S,
) -> _Written:
    """Run one startup config write, waiting out a briefly unavailable store.

    A store still unavailable after ``budget_s`` raises ``RuntimeError`` naming
    ``what`` and the last failure, which fails this worker's startup. Any other
    failure propagates at once. Blocking: the lifespan runs it in a thread.
    """
    from cogniverse_runtime.startup_wait import wait_for_startup_dependency

    return wait_for_startup_dependency(
        write,
        dependency=f"Config store for the startup {what} write",
        process="runtime worker",
        timeout_seconds=budget_s,
        poll_interval_seconds=retry_interval_s,
        retry_forever=False,
        log=logger,
    )


def _resolve_library_env_defaults() -> dict[str, str | int | float | bool | None]:
    """Read the library-module defaults from foundation's entrypoint resolver."""
    return _resolve_library_env_defaults_from_entrypoint()


def _configure_library_module_defaults(
    config_manager,
    *,
    minio_endpoint: str | None,
    minio_access_key: str | None,
    minio_secret_key: str | None,
    telemetry_otlp_endpoint: str | None,
    telemetry_http_endpoint: str | None = None,
    semantic_embed_url: str | None,
    semantic_embed_model: str | None,
    tenant_cache_capacity: int,
    rlm_promotion_enabled: bool,
    rlm_promotion_fraction: float,
    rlm_skip_deno_check: bool,
) -> None:
    """Inject the runtime defaults into the library modules that use them."""
    from cogniverse_agents.text_analysis_agent import (
        configure_tenant_cache_capacity as configure_text_analysis_agent_tenant_cache_capacity,
    )
    from cogniverse_core.memory.manager import (
        configure_tenant_cache_capacity as configure_memory_manager_tenant_cache_capacity,
    )
    from cogniverse_core.registries.backend_registry import (
        configure_tenant_cache_capacity as configure_backend_registry_tenant_cache_capacity,
    )
    from cogniverse_foundation.registry.entry_point_registry import (
        configure_tenant_cache_capacity as configure_entry_point_registry_tenant_cache_capacity,
    )

    _configure_runtime_library_defaults_from_entrypoint(
        {
            "minio_endpoint": minio_endpoint,
            "minio_access_key": minio_access_key,
            "minio_secret_key": minio_secret_key,
            "rlm_promotion_enabled": rlm_promotion_enabled,
            "rlm_promotion_fraction": rlm_promotion_fraction,
            "rlm_skip_deno_check": rlm_skip_deno_check,
            "semantic_embed_url": semantic_embed_url,
            "semantic_embed_model": semantic_embed_model,
        }
    )
    if minio_endpoint:
        _prewarm_s3_filesystem(MediaConfig.for_object_store(minio_endpoint))
    configure_text_analysis_agent_tenant_cache_capacity(tenant_cache_capacity)
    configure_memory_manager_tenant_cache_capacity(tenant_cache_capacity)
    configure_backend_registry_tenant_cache_capacity(tenant_cache_capacity)
    configure_entry_point_registry_tenant_cache_capacity(tenant_cache_capacity)
    configure_telemetry_endpoints(
        otlp_endpoint=telemetry_otlp_endpoint, http_endpoint=telemetry_http_endpoint
    )
    get_telemetry_manager(config_manager)


WIKI_MANAGER_CACHE_CAPACITY = 64


def build_wiki_manager_factory(resolve_wiki_backend, config, config_manager):
    """Build the per-tenant ``WikiManager`` factory the runtime installs.

    Each tenant gets a dedicated ``wiki_pages_<tenant>`` schema, deployed on
    that tenant's first access; subsequent accesses reuse the cached manager.

    The factory canonicalizes ``tenant_id`` so the schema name matches what
    ``POST /admin/tenants`` stored it under. Without this, a simple-form
    tenant_id ("acme") deploys ``wiki_pages_acme`` while the rest of the
    stack expects ``wiki_pages_acme_acme`` — writes and reads split across
    two schemas and the simple-form one becomes an orphan the canonical-form
    DELETE cannot reap. Extracted to module scope so this behaviour is
    unit-testable against a fake backend without booting the app (and so the
    test exercises the real factory rather than a drifting copy).

    Callers run the factory in worker threads, so a tenant's first access is
    single-flighted: the deploy is a full Vespa application redeploy, and
    concurrent first touches would otherwise each run one. Waiters share the
    owner's outcome, failure included, and a failed build caches nothing — a
    manager bound to a schema that was never deployed answers every later read
    with a backend error no retry can clear. The cache is released for a
    tenant on its delete, so the tenant created again deploys its schema anew.
    """
    import threading
    from concurrent.futures import Future

    from cogniverse_agents.wiki.wiki_manager import WikiManager
    from cogniverse_core.common.tenant_utils import canonical_tenant_id
    from cogniverse_foundation.caching import TenantLRUCache, register_tenant_cache

    managers: TenantLRUCache[WikiManager] = register_tenant_cache(
        TenantLRUCache(capacity=WIKI_MANAGER_CACHE_CAPACITY)
    )
    inflight: dict = {}
    lock = threading.Lock()

    def _build(tenant_id: str) -> "WikiManager":
        with leased_backend(resolve_wiki_backend) as wiki_backend:
            wiki_backend.schema_registry.deploy_schema(
                tenant_id=tenant_id, base_schema_name="wiki_pages"
            )
            schema_name = wiki_backend.get_tenant_schema_name(tenant_id, "wiki_pages")
        return WikiManager(
            backend_resolver=resolve_wiki_backend,
            tenant_id=tenant_id,
            schema_name=schema_name,
            llm_endpoint_config=config.get_llm_config().primary,
            config_manager=config_manager,
        )

    def _wiki_manager_factory(tenant_id: str) -> "WikiManager":
        tenant_id = canonical_tenant_id(tenant_id)
        with lock:
            cached = managers.get(tenant_id)
            if cached is not None:
                return cached
            pending = inflight.get(tenant_id)
            if pending is None:
                pending = inflight[tenant_id] = Future()
                owner = True
            else:
                owner = False

        if not owner:
            return pending.result()

        # Retiring the entry and settling it are one step under the lock: a
        # caller that reads ``inflight`` between them would otherwise join a
        # build that is already over and be handed its outcome instead of
        # starting a fresh one.
        try:
            mgr = _build(tenant_id)
        except BaseException as exc:
            with lock:
                inflight.pop(tenant_id, None)
                pending.set_exception(exc)
            raise
        else:
            with lock:
                managers.set(tenant_id, mgr)
                inflight.pop(tenant_id, None)
                pending.set_result(mgr)
            return mgr

    return _wiki_manager_factory


_PIN_QUOTA_LOAD_TIMEOUT_S = 10.0


def build_pin_lookup(
    knowledge_registry,
    quota_loader: Callable[[str], Mapping[str, int]],
):
    """Pin-lookup callable for the lifecycle scheduler.

    Returns the pinned-id set for one tenant's Mem0 manager. A lookup failure
    (e.g. a backend outage) RAISES instead of returning an empty set — an
    empty set would read as "no pins" and let the scheduler prune genuinely
    pinned memories; the raise makes tick_once skip that tenant's cleanup for
    the tick (fail-safe: never prune when pins can't be confirmed).
    """

    def _pin_lookup(mm: object) -> set:
        tenant_id = getattr(mm, "tenant_id", None)
        if not tenant_id:
            return set()
        try:
            from cogniverse_core.memory.pinning import PinQuotas, PinService

            admin_overrides = quota_loader(tenant_id)
            pin_svc = PinService(
                mm,
                knowledge_registry,
                quotas=PinQuotas.for_tenant(tenant_id, admin_overrides=admin_overrides),
            )
            return pin_svc.pinned_target_ids(tenant_id)
        except Exception as exc:
            logger.warning(
                "Pin lookup failed for tenant %s during lifecycle tick; "
                "skipping cleanup this tick: %r",
                tenant_id,
                exc,
            )
            raise

    return _pin_lookup


def _dispatcher_entity_extractor(dispatcher):
    """Label source text through the runtime's production agent dispatcher."""

    async def extract_entities(source_text: str, tenant_id: str):
        try:
            return await dispatcher.dispatch(
                agent_name="entity_extraction_agent",
                query=source_text,
                context={"tenant_id": tenant_id},
            )
        except Exception as exc:
            raise RuntimeError(
                "Entity extraction dispatch failed for "
                f"tenant={tenant_id!r} source_text={source_text!r}: {exc}"
            ) from exc

    return extract_entities


def _dispatcher_routing_decider(dispatcher):
    """Label generated queries through the runtime's production gateway."""

    async def route_query(query: str, tenant_id: str):
        from cogniverse_agents.gateway_agent import GatewayInput

        try:
            gateway_agent = await dispatcher._get_or_build_gateway_agent(tenant_id)
            return await gateway_agent.process(
                GatewayInput(query=query, tenant_id=tenant_id)
            )
        except Exception as exc:
            raise RuntimeError(
                "Gateway routing decision failed for "
                f"tenant={tenant_id!r} query={query!r}: {exc}"
            ) from exc

    return route_query


def _dispatcher_query_enhancer(dispatcher):
    """Label generated queries through the production enhancement agent."""

    async def enhance_query(query: str, tenant_id: str, source_text: str):
        try:
            return await dispatcher.dispatch(
                agent_name="query_enhancement_agent",
                query=query,
                context={"tenant_id": tenant_id, "source_text": source_text},
            )
        except Exception as exc:
            raise RuntimeError(
                "Query enhancement dispatch failed for "
                f"tenant={tenant_id!r} query={query!r}: {exc}"
            ) from exc

    return enhance_query


def _dispatcher_profile_labeler(dispatcher):
    """Label source-grounded queries through the production profile selector."""

    async def label_profile(query: str, available_profiles: list[str], tenant_id: str):
        try:
            return await dispatcher.dispatch(
                agent_name="profile_selection_agent",
                query=query,
                context={
                    "tenant_id": tenant_id,
                    "profiles": available_profiles,
                },
            )
        except Exception as exc:
            raise RuntimeError(
                "Profile selection dispatch failed for "
                f"tenant={tenant_id!r} query={query!r}: {exc}"
            ) from exc

    return label_profile


def build_included_routes(app: FastAPI) -> int:
    """Build every included router's routes now and return the route count.

    fastapi builds an included router's routes on the first request that
    matches against it; resolving the route contexts builds and caches them.
    """
    return sum(1 for _ in iter_route_contexts(app.routes))


# dspy.configure grants ambient-binding ownership to the first async task
# that calls it; the ambient LM is process-wide, so it is bound exactly once
# per process (tests boot several lifespans in one process). Per-tenant and
# per-request paths override via dspy.context(lm=...).
_DSPY_AMBIENT_CONFIGURED = False


def configure_ambient_dspy(primary_lm: Any) -> None:
    """Bind the process-wide DSPy LM and adapter every served agent inherits.

    LenientJSONAdapter normalizes LM field-name variants (e.g. gemma4 emits
    ``reason`` instead of ``reasoning``) before DSPy's strict output
    validation; without it ChainOfThought calls fail with AdapterParseError
    on small local models.
    """
    import dspy

    from cogniverse_foundation.dspy import LenientJSONAdapter

    dspy.configure(lm=primary_lm, adapter=LenientJSONAdapter())


def preload_lm_client_modules() -> None:
    """Import, before the worker serves, the modules its first LM call would
    otherwise import on the LM thread mid-request: LiteLLM, which DSPy loads
    lazily, and the OpenAI client's resource modules, which the client loads
    on first use. Both build hundreds of pydantic models; while they do, the
    serving loop waits for the interpreter at every socket read and write, so
    liveness and every other request on the worker stall for that time."""
    import importlib

    # Reading an attribute executes LiteLLM if DSPy registered it lazily.
    _ = importlib.import_module("litellm").completion
    importlib.import_module("openai.resources")


def preload_served_context_windows(
    llm_config: "LLMConfig", inference_service_urls: Mapping[str, str]
) -> None:
    """Read the context window of each endpoint the chat LM is served from.

    A window is read once per process, by the first call that budgets a prompt
    against it, and that call pays the round trip inside its own deadline: a
    worker's first query rewrite would spend about a second of its budget on
    it. An endpoint that cannot answer here is left to that first call, which
    reads it again and raises if it still cannot.
    """
    from cogniverse_foundation.config.semantic_router import pro_tier_endpoint
    from cogniverse_foundation.config.token_budget import resolve_context_window

    student = llm_config.primary
    teacher = pro_tier_endpoint(llm_config, inference_service_urls, student)
    endpoints = {}
    for endpoint in (student, teacher):
        if endpoint is not None and endpoint.api_base:
            endpoints.setdefault((endpoint.api_base, endpoint.model), endpoint)
    for endpoint in endpoints.values():
        try:
            resolve_context_window(
                endpoint.api_base,
                declared=endpoint.context_window,
                model=endpoint.model,
                timeout_seconds=endpoint.request_timeout,
            )
        except Exception as exc:
            logger.warning(
                "Context window of %s at %s was not read at startup; the first "
                "call that needs it reads it: %s",
                endpoint.model,
                endpoint.api_base,
                exc,
            )


async def prepare_tenants(
    dispatcher: Any,
    list_tenant_ids: Callable[[], Awaitable[list[str]]],
    *,
    limit: int = GATEWAY_AGENT_CACHE_CAPACITY,
) -> None:
    """Build the gateway and the search side of the first ``limit`` tenants
    listed (as many gateways as the dispatcher holds), so this worker's first
    request for one of them builds nothing.

    Runs in the background once startup completes. A tenant listing that
    fails is logged as an error and nothing is prepared: each tenant's first
    request builds its own, as it does for a tenant past ``limit``.
    """
    try:
        tenant_ids = await list_tenant_ids()
    except Exception:
        logger.exception(
            "Tenants could not be listed; each tenant's first request builds "
            "its gateway and its search"
        )
        return
    started = time.perf_counter()
    prepared = await dispatcher.prepare_gateways(tenant_ids[:limit])
    logger.info(
        "Prepared the gateways of %d of %d tenants in %.1f ms",
        len(prepared),
        len(tenant_ids),
        (time.perf_counter() - started) * 1000,
    )
    started = time.perf_counter()
    searches = await dispatcher.prepare_searches(tenant_ids[:limit])
    logger.info(
        "Prepared %d searches of %d tenants in %.1f ms",
        sum(len(sources) for sources in searches.values()),
        len(searches),
        (time.perf_counter() - started) * 1000,
    )


def preload_search_backend(
    resolve: Callable[[], Any],
    *,
    budget_s: float = STARTUP_CONFIG_WRITE_BUDGET_S,
    retry_interval_s: float = STARTUP_CONFIG_WRITE_RETRY_INTERVAL_S,
) -> None:
    """Build what every search in this process shares before the first one.

    An unavailable store is waited out for ``budget_s``. A worker whose search
    backend still cannot be prepared serves its other routes: the failure is
    logged as an error, and the first search builds the backend and raises if
    it still cannot. Blocking: the lifespan runs it in a thread.
    """
    from cogniverse_core.registries.backend_registry import leased_backend
    from cogniverse_runtime.startup_wait import wait_for_startup_dependency

    def prepare() -> None:
        with leased_backend(resolve) as backend:
            backend.prepare_search()

    started = time.perf_counter()
    try:
        wait_for_startup_dependency(
            prepare,
            dependency="Search backend",
            process="runtime worker",
            timeout_seconds=budget_s,
            poll_interval_seconds=retry_interval_s,
            retry_forever=False,
            log=logger,
        )
    except Exception:
        logger.exception(
            "Search backend was not prepared at startup; the first search builds it"
        )
        return
    logger.info(
        "Prepared the search backend in %.1f ms",
        (time.perf_counter() - started) * 1000,
    )


def freeze_startup_heap() -> None:
    """Exclude the objects startup created from every later collection.

    A worker holds about half a million objects once its agents, models'
    clients and routes are loaded. A full (generation 2) collection scans all
    of them and holds the interpreter for 0.3 to 0.5 s; whichever thread's
    allocation triggers it, the serving loop answers nothing meanwhile. These
    objects live as long as the process, so collecting them once and freezing
    them leaves later full collections only the objects made since.
    """
    gc.collect()
    gc.freeze()


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Lifecycle manager for FastAPI app - handles startup and shutdown."""

    inference_service_urls = parse_inference_service_urls(
        os.environ.get("INFERENCE_SERVICE_URLS")
    )

    # Startup
    # Bound the default asyncio executor — every ``asyncio.to_thread`` /
    # ``run_in_executor(None, ...)`` in the codebase shares this pool.
    # Without a cap, bursts of sync work (agent instantiation, Mem0 HTTP,
    # wiki auto-file, GLiNER predict) spawn up to 32 workers and
    # third-party libraries pile on more, landing the runtime north of
    # 200 Python threads under e2e load. GIL contention then starves the
    # event loop past the readiness probe timeout.
    from concurrent.futures import ThreadPoolExecutor

    _event_loop = asyncio.get_running_loop()
    _event_loop.set_default_executor(
        ThreadPoolExecutor(max_workers=16, thread_name_prefix="cv-worker")
    )
    logger.info("Default asyncio executor capped at 16 workers")

    logger.info("Starting Cogniverse Runtime...")

    from cogniverse_foundation.config.bootstrap import BootstrapConfig

    bootstrap = BootstrapConfig.from_environment()
    app.state.backend_base_url = f"{bootstrap.backend_url}:{bootstrap.backend_port}"

    # 2. Load configuration
    from pathlib import Path

    from cogniverse_core.schemas.filesystem_loader import FilesystemSchemaLoader
    from cogniverse_foundation.config.utils import create_default_config_manager

    config_manager = create_default_config_manager()

    # 2a. Re-probe the store after feed readiness. A read failure here is not
    # proof of a fresh install: the startup state already handled that case.
    # The guarded bootstrap refuses to touch a deployed application, while a
    # rare fresh-install race may still safely complete metadata deployment.
    try:
        await asyncio.to_thread(config_manager.get_system_config)
    except Exception as probe_exc:
        logger.warning(
            "Config store not queryable (%s) — deploying metadata schemas "
            "in case this is a fresh backend with no application package",
            probe_exc,
        )
        from cogniverse_foundation.config.unified_config import SystemConfig

        await asyncio.to_thread(
            _bootstrap_metadata_schemas,
            bootstrap,
            SystemConfig().application_name,
        )
        for attempt in range(CONFIG_STORE_REPROBE_ATTEMPTS):
            try:
                await asyncio.to_thread(config_manager.get_system_config)
                logger.info("Config store queryable after metadata bootstrap")
                break
            except Exception:
                if attempt == CONFIG_STORE_REPROBE_ATTEMPTS - 1:
                    raise
                await asyncio.sleep(CONFIG_STORE_REPROBE_INTERVAL_S)

    # SystemConfig is cluster-wide, not user-tenant-specific; scope it under
    # the reserved SYSTEM_TENANT_ID so it can't collide with a user tenant.
    config = get_config(tenant_id=SYSTEM_TENANT_ID, config_manager=config_manager)
    logger.info(f"Loaded configuration for tenant: {config.tenant_id}")
    library_env = _resolve_library_env_defaults()
    _configure_library_module_defaults(config_manager, **library_env)

    # 3. Initialize SchemaLoader
    schema_loader = FilesystemSchemaLoader(Path("configs/schemas"))
    logger.info("SchemaLoader initialized")

    # 3. Set dependencies on routers
    admin.set_config_manager(config_manager)
    admin.set_schema_loader(schema_loader)
    tenant.set_config_manager(config_manager)
    approvals.set_config_manager(config_manager)
    training_examples.set_config_manager(config_manager)
    _log_workflow_submission_status()

    # Wire ingestion and search routers via FastAPI dependency overrides
    app.dependency_overrides[ingestion.get_config_manager_dependency] = lambda: (
        config_manager
    )
    app.dependency_overrides[ingestion.get_schema_loader_dependency] = lambda: (
        schema_loader
    )
    app.dependency_overrides[search.get_config_manager_dependency] = lambda: (
        config_manager
    )
    app.dependency_overrides[search.get_schema_loader_dependency] = lambda: (
        schema_loader
    )
    app.dependency_overrides[knowledge._get_config_manager] = lambda: config_manager
    logger.info("Router dependencies configured")

    # 4. Initialize registries
    backend_registry = BackendRegistry.get_instance()
    # Startup registry lookup is cluster-scope (no request tenant yet);
    # per-request code creates tenant-scoped registries via the
    # dispatcher.
    agent_registry = AgentRegistry(
        tenant_id=SYSTEM_TENANT_ID, config_manager=config_manager
    )
    logger.info("Registries initialized")

    # 5. Initialize SandboxManager.
    # Policy resolution order (first non-empty wins):
    #   1. COGNIVERSE_SANDBOX_POLICY env var (required|optional|disabled)
    #   2. config["sandbox"]["policy"]
    #   3. COGNIVERSE_SANDBOX_ENABLED + OPENSHELL_GATEWAY_ENDPOINT
    #      → optional: degrades with a warning if the gateway is missing
    #      (disabled when neither is set).
    from cogniverse_runtime.sandbox_manager import SandboxManager, SandboxPolicy

    sandbox_policy: SandboxPolicy
    env_policy = os.environ.get("COGNIVERSE_SANDBOX_POLICY", "").lower().strip()
    cfg_policy = config.get("sandbox", {}).get("policy")
    if env_policy:
        sandbox_policy = SandboxPolicy(env_policy)
    elif cfg_policy:
        sandbox_policy = SandboxPolicy(str(cfg_policy).lower())
    else:
        legacy_enabled = (
            config.get("sandbox", {}).get("enabled", False)
            or os.environ.get("COGNIVERSE_SANDBOX_ENABLED", "").lower()
            in ("true", "1", "yes")
            or bool(os.environ.get("OPENSHELL_GATEWAY_ENDPOINT"))
        )
        sandbox_policy = (
            SandboxPolicy.OPTIONAL if legacy_enabled else SandboxPolicy.DISABLED
        )
    logger.info("SandboxManager booting with policy=%s", sandbox_policy.value)
    sandbox_manager = SandboxManager(policy=sandbox_policy)

    # 5a. Wire agent registry and dependencies to agents router + A2A
    agents.set_agent_registry(agent_registry)
    agents.set_agent_dependencies(config_manager, schema_loader)
    agents.set_sandbox_manager(sandbox_manager)
    logger.info("AgentRegistry and dependencies wired to agents router")

    # 5a-bis. Wire the OpenAI-compatible harness surface (/v1). Bearer keys
    # come from the static env-resolved map and from the runtime key store;
    # model names map to agent names.
    harness_config = config.get("harness", {}) or {}
    static_keys = resolve_harness_api_keys(
        harness_config.get("api_keys", {}), os.environ
    )
    harness_models = harness_config.get("models", {}) or {}
    openai_compat.set_api_keys(static_keys)
    openai_compat.set_model_map(harness_models)
    openai_compat.set_dispatcher_provider(agents.get_dispatcher)
    openai_compat.set_key_resolver(HarnessKeyStore(config_manager.store).resolve)
    logger.info(
        "Harness /v1 surface wired with %d static api key(s) and %d model(s)",
        len(static_keys),
        len(harness_models),
    )

    # 6. Use config loader to dynamically load backends and agents
    config_loader = get_config_loader()
    config_loader.load_backends()
    config_loader.load_agents(agent_registry=agent_registry)
    dispatcher = agents.get_dispatcher()

    logger.info(
        f"Loaded {len(backend_registry.list_backends())} backends, "
        f"{len(agent_registry.list_agents())} agents"
    )

    # 7. Resolve SystemConfig with the deployment's env-var overrides, refuse
    # an unusable A2A Redis, then deploy metadata schemas via a system backend.
    # Redis is checked before anything with a side effect, so a pod
    # crashlooping on it repeats no schema deploy, probe or loop start.
    from cogniverse_foundation.config.bootstrap import BootstrapConfig

    bootstrap = BootstrapConfig.from_environment()
    system_config = config_manager.get_system_config()

    # Store SystemConfig with env var overrides so all components
    # (search backend, agents) read the correct service URLs.
    # Env vars are set by the deployment layer (Helm template).
    updated = False
    if os.environ.get("BACKEND_URL"):
        system_config.backend_url = os.environ["BACKEND_URL"]
        updated = True
    if os.environ.get("BACKEND_PORT"):
        system_config.backend_port = int(os.environ["BACKEND_PORT"])
        updated = True
    if os.environ.get("LLM_ENDPOINT"):
        system_config.base_url = os.environ["LLM_ENDPOINT"]
        updated = True
    # The chart passes LLM_MODEL as the BARE model id. Agents that build a
    # per-tenant DSPy LM off system_config.llm_model (e.g. TextAnalysisAgent
    # via DynamicDSPyMixin) hand it straight to litellm, which rejects a bare
    # id with "LLM Provider NOT provided" — so attach the provider prefix
    # here, matching the worker and the chart's config.json model helper.
    if os.environ.get("LLM_MODEL"):
        from cogniverse_foundation.dspy.model_format import ensure_provider_prefix

        system_config.llm_model = ensure_provider_prefix(os.environ["LLM_MODEL"])
        updated = True
    if os.environ.get("TELEMETRY_HTTP_ENDPOINT"):
        system_config.telemetry_url = os.environ["TELEMETRY_HTTP_ENDPOINT"]
        updated = True
    if library_env["telemetry_otlp_endpoint"]:
        system_config.telemetry_collector_endpoint = library_env[
            "telemetry_otlp_endpoint"
        ]
        updated = True
    if os.environ.get("RUNTIME_URL"):
        system_config.agent_registry_url = os.environ["RUNTIME_URL"]
        updated = True
    # Inference URLs explicitly supplied by the deployment replace persisted
    # service discovery. An absent variable leaves persisted discovery intact.
    # COLPALI keeps its dedicated variable.
    new_colpali = os.environ.get("COLPALI_INFERENCE_URL", "")
    if new_colpali != system_config.colpali_inference_url:
        system_config.colpali_inference_url = new_colpali
        updated = True
    if (
        inference_service_urls is not None
        and inference_service_urls != system_config.inference_service_urls
    ):
        system_config.inference_service_urls = inference_service_urls
        updated = True
    if library_env["semantic_embed_model"] != system_config.embedding_model:
        system_config.embedding_model = library_env["semantic_embed_model"]
        updated = True
    # REDIS_URL: the store of cross-pod session messages, read from
    # SystemConfig by the message route and by request steering.
    if os.environ.get("REDIS_URL"):
        system_config.redis_url = os.environ["REDIS_URL"]
        updated = True
    # MINIO_ENDPOINT: object-store target for the ingestion-upload
    # route. The route reads from SystemConfig (no env access).
    if library_env["minio_endpoint"]:
        system_config.minio_endpoint = library_env["minio_endpoint"]
        updated = True
    # COGNIVERSE_ADAPTER_CACHE: where this pod downloads adapters published
    # to object storage (resolve_adapter_path reads it from SystemConfig).
    if os.environ.get("COGNIVERSE_ADAPTER_CACHE"):
        system_config.adapter_cache_dir = os.environ["COGNIVERSE_ADAPTER_CACHE"]
        updated = True
    # Semantic router: the chart turns routing on by default and points the
    # runtime at the in-cluster router Service. Absent env (local/dev), routing
    # stays disabled and agents call the backend directly.
    sr_config = _semantic_router_config_from_env()
    if sr_config is not None and sr_config != system_config.semantic_router:
        system_config.semantic_router = sr_config
        updated = True
    redis_url = system_config.redis_url.strip()
    if not redis_url:
        raise RuntimeError("SystemConfig.redis_url is required for A2A task storage")
    a2a_settings = _a2a_settings_from_env(os.environ)
    await _validate_a2a_redis(redis_url, a2a_settings)
    replica_id = (
        f"{os.environ.get('HOSTNAME', 'runtime')}:{os.getpid()}:{uuid.uuid4().hex[:8]}"
    )
    # Agent registrations, annotation requests, /ingestion/start job status,
    # conversation turn order and suspended /v1 turns are shared by every
    # worker process and replica through Redis, on one client and connection
    # pool per process.
    from cogniverse_agents.routing.annotation_queue import AnnotationQueue
    from cogniverse_runtime.agent_dispatcher import (
        CONVERSATION_PERSIST_FAILURE_CAPACITY,
        CONVERSATION_SAVE_LEASE_S,
    )
    from cogniverse_runtime.agent_registry_store import RedisAgentRegistryStore
    from cogniverse_runtime.ingestion_jobs import IngestionJobStore
    from cogniverse_runtime.session_state import ContinuationStore, ConversationLedger
    from cogniverse_runtime.shared_state import (
        SHARED_STATE_REDIS_CLIENT_NAME,
        connect_shared_state_redis,
    )

    shared_state_redis = await connect_shared_state_redis(
        redis_url, client_name=f"{SHARED_STATE_REDIS_CLIENT_NAME}:{replica_id}"
    )
    agent_registry.set_store(RedisAgentRegistryStore(shared_state_redis))
    annotation_queue = AnnotationQueue(shared_state_redis)
    agents.set_annotation_queue(annotation_queue)
    ingestion.set_job_store(IngestionJobStore(shared_state_redis, owner=replica_id))
    agents.set_conversation_ledger(
        ConversationLedger(
            shared_state_redis,
            save_lease_s=CONVERSATION_SAVE_LEASE_S,
            failure_capacity=CONVERSATION_PERSIST_FAILURE_CAPACITY,
        )
    )
    openai_compat.set_continuation_store(ContinuationStore(shared_state_redis))
    from cogniverse_runtime.atlas_projection import (
        ProjectionCache,
        set_projection_cache,
    )

    set_projection_cache(ProjectionCache(shared_state_redis))
    # Workflow and ingestion progress, cancellations and the active-task index
    # (/events) live in the same Redis; this process's poller renews the leases
    # of the tasks it runs and delivers their cancellations.
    from cogniverse_runtime.task_events import TaskEventStore

    task_events = TaskEventStore(shared_state_redis)
    task_events.start()
    events.set_task_event_store(task_events)
    agents.set_task_event_store(task_events)
    ingestion.set_task_event_store(task_events)

    def system_backend():
        return BackendRegistry.get_instance().get_ingestion_backend(
            name=bootstrap.backend_type,
            tenant_id="system",
            config={
                "backend": {
                    "url": bootstrap.backend_url,
                    "port": bootstrap.backend_port,
                }
            },
            config_manager=config_manager,
            schema_loader=schema_loader,
        )

    # Deploy metadata schemas once at startup (not in every VespaBackend.__init__).
    # The package carries every schema live at build time, so this deploy never
    # needs to remove one; without the override a package that nonetheless
    # missed a peer's schema is refused instead of destroying its documents.
    # Dropping schemas left behind by deleted tenants belongs to
    # POST /admin/reconcile-orphans, which enumerates both orphan classes and
    # removes them in one redeploy.
    metadata_retry = await _deploy_metadata_schemas_at_startup(
        system_backend().schema_manager, system_config.application_name
    )

    if updated:
        await asyncio.to_thread(
            write_startup_config,
            lambda: config_manager.set_system_config(system_config),
            "system config",
        )
        BackendRegistry.get_instance().clear_instances()
        logger.info("SystemConfig stored with deployment env var overrides")

    # Wire Phoenix endpoints after config resolution so the admin router
    # follows the same single source of truth as the rest of telemetry config.
    admin.set_phoenix_endpoints(
        system_config.telemetry_url,
        system_config.telemetry_collector_endpoint,
    )

    # 7c. Probe Phoenix reachability so a silent NoOpSpan fallback surfaces
    # at startup. If TELEMETRY_REQUIRED is set, missing telemetry fails
    # startup; otherwise it logs a warning so operators can decide.
    _probe_phoenix_reachability()

    # 7d. Validate each inference service actually serves the model the
    # profiles expect. Closes the silent-wrong-embedding failure mode.
    # Disabled with SKIP_INFERENCE_VALIDATION=1; deadline overridable via
    # INFERENCE_HEALTH_BOOT_DEADLINE_SECONDS for slow-loading vLLM models.
    if os.environ.get("SKIP_INFERENCE_VALIDATION") != "1":
        from cogniverse_foundation.config.utils import ConfigUtils
        from cogniverse_runtime.inference_health_check import (
            DEFAULT_BOOT_DEADLINE_SECONDS,
            collect_profile_bindings,
            validate_inference_services,
        )

        config_path = ConfigUtils._discover_config_file()
        if config_path and config_path.exists():
            with open(config_path) as f:
                raw_config = json.load(f)
            profiles = raw_config.get("backend", {}).get("profiles", {})
            bindings = collect_profile_bindings(profiles)
            boot_deadline = float(
                os.environ.get(
                    "INFERENCE_HEALTH_BOOT_DEADLINE_SECONDS",
                    DEFAULT_BOOT_DEADLINE_SECONDS,
                )
            )
            validate_inference_services(
                bindings,
                system_config.inference_service_urls,
                boot_deadline_seconds=boot_deadline,
            )
        else:
            logger.warning(
                "Skipping inference-service validation: no config.json found"
            )

    # 8. Wire tenant manager dependencies. The backend itself is NOT handed
    # over: the registry owns its lifetime and closes it on eviction or
    # clear, so tenant_manager resolves one per call.
    tenant_manager.set_config_manager(config_manager)
    tenant_manager.set_schema_loader(schema_loader)
    logger.info("Tenant manager wired to Runtime")

    # 8b. Install per-tenant WikiManager factory.
    # Wiki pages are genuinely per-tenant — each tenant gets its own
    # wiki_pages_<tenant> Vespa schema for hard isolation. The factory
    # below deploys that schema lazily on first access per tenant; no
    # startup pre-deploy is needed.
    try:
        from cogniverse_runtime.routers import wiki as wiki_router

        # The backend handle itself is cluster-wide: one Vespa client used
        # by every tenant's WikiManager. Scope it under SYSTEM_TENANT_ID so
        # the registry key is semantically correct.
        def resolve_wiki_backend():
            return BackendRegistry.get_instance().get_ingestion_backend(
                name=bootstrap.backend_type,
                tenant_id=SYSTEM_TENANT_ID,
                config={
                    "backend": {
                        "url": bootstrap.backend_url,
                        "port": bootstrap.backend_port,
                    }
                },
                config_manager=config_manager,
                schema_loader=schema_loader,
            )

        # Register the "wiki" backend profile (type="wiki") so
        # WikiManager.search can resolve via the shared profile registry.
        # Schema deploy and profile registration are separate concerns in
        # VespaSearchBackend — Mem0 does the same thing in
        # memory/manager.py for "agent_memories". The registration itself is
        # cluster-wide (all tenants see the same profile shape), so it lives
        # under SYSTEM_TENANT_ID, which every tenant's search merges per
        # request.
        try:
            await asyncio.to_thread(
                write_startup_config,
                lambda: reaffirm_system_profiles(config_manager, config),
                "system profiles",
            )
            logger.info("Wiki backend profile registered")
        except Exception as exc:
            logger.warning("Wiki profile register failed: %s", exc)

        wiki_router.set_wiki_manager_factory(
            build_wiki_manager_factory(resolve_wiki_backend, config, config_manager)
        )
        logger.info("WikiManager factory initialized (per-tenant)")
    except Exception as e:
        logger.warning(f"WikiManager init failed (non-fatal): {e}")

    # 8c. Install per-tenant GraphManager factory.
    # Knowledge-graph is now per-tenant: each tenant gets its own
    # knowledge_graph_<tenant> Vespa schema, mirroring the wiki pattern.
    # Hard Vespa-schema isolation is the right level — a field-only
    # filter inside a shared schema is fragile (any new query path has
    # to remember the tenant_id filter, admin tooling sees every
    # tenant's data, and a noisy tenant can dominate shared storage).
    # The factory below deploys the per-tenant schema lazily on first
    # access; no startup pre-deploy.
    try:
        from cogniverse_runtime.routers import graph as graph_router

        # Cluster-wide backend handle (one Vespa client shared by every
        # tenant's GraphManager). Registry key lives under SYSTEM_TENANT_ID.
        def resolve_graph_backend():
            return BackendRegistry.get_instance().get_ingestion_backend(
                name=bootstrap.backend_type,
                tenant_id=SYSTEM_TENANT_ID,
                config={
                    "backend": {
                        "url": bootstrap.backend_url,
                        "port": bootstrap.backend_port,
                    }
                },
                config_manager=config_manager,
                schema_loader=schema_loader,
            )

        graph_router.set_graph_manager_factory(
            _build_graph_manager_factory(resolve_graph_backend, config_manager)
        )
        logger.info("GraphManager factory initialized (per-tenant)")
    except Exception as e:
        logger.warning(f"GraphManager init failed (non-fatal): {e}")

    # 9. Configure DSPy LM and synthetic data service
    from cogniverse_foundation.config.llm_factory import create_dspy_lm
    from cogniverse_synthetic.api import configure_service as configure_synthetic

    llm_config = config.get_llm_config()
    primary_lm = create_dspy_lm(llm_config.primary)

    global _DSPY_AMBIENT_CONFIGURED
    if not _DSPY_AMBIENT_CONFIGURED:
        try:
            configure_ambient_dspy(primary_lm)
            _DSPY_AMBIENT_CONFIGURED = True
            logger.info(f"DSPy configured with LM: {llm_config.primary.model}")
        except RuntimeError as exc:
            # Another component in this process (a worker job, an earlier
            # test) already owns the ambient binding's async-task slot.
            # First writer wins by design; boot continues on dspy.context
            # overrides.
            logger.warning(f"DSPy ambient configure skipped: {exc}")
    else:
        logger.info("DSPy ambient LM already configured for this process")
    await asyncio.to_thread(preload_lm_client_modules)
    # Not awaited: a scaled-to-zero endpoint takes minutes to list its window
    # and the worker serves meanwhile. A request needing a window before the
    # read finishes waits on that same read.
    app.state.context_window_preload = asyncio.get_running_loop().create_task(
        asyncio.to_thread(
            preload_served_context_windows,
            llm_config,
            system_config.inference_service_urls,
        )
    )
    await asyncio.to_thread(get_telemetry_manager().preload_span_export)
    synthetic_runtime_config = parse_synthetic_runtime_config(
        config,
        tenant_id=SYSTEM_TENANT_ID,
        loaded_agent_names=set(agent_registry.list_agents()),
    )

    # Wire the search backend and complete configured profile map required by
    # SyntheticDataService so /synthetic/generate samples tenant schemas.
    # Mirrors the optimization CLI's wiring (optimization_cli.py).
    def resolve_synthetic_backend():
        return BackendRegistry.get_instance().get_search_backend(
            name=synthetic_runtime_config.backend_config.backend_type,
            config_manager=config_manager,
            schema_loader=schema_loader,
        )

    try:
        resolve_synthetic_backend()
    except Exception as exc:
        raise RuntimeError(
            "Synthetic backend access failed for "
            f"tenant={SYSTEM_TENANT_ID!r} "
            f"backend={synthetic_runtime_config.backend_config.backend_type!r}: {exc}"
        ) from exc
    configure_synthetic(
        backend_resolver=resolve_synthetic_backend,
        config_manager=config_manager,
        backend_config=synthetic_runtime_config.backend_config,
        generator_config=synthetic_runtime_config.generator_config,
        agents_config=synthetic_runtime_config.agents_config,
        entity_extractor=_dispatcher_entity_extractor(dispatcher),
        routing_decider=_dispatcher_routing_decider(dispatcher),
        query_enhancer=_dispatcher_query_enhancer(dispatcher),
        profile_labeler=_dispatcher_profile_labeler(dispatcher),
    )
    logger.info(
        "Synthetic data service configured with %s backend",
        synthetic_runtime_config.backend_config.backend_type,
    )

    # 10. Optimization runs via Argo CronWorkflows (not as background task).
    # See: charts/cogniverse/templates/optimization-workflows.yaml
    # CLI: python -m cogniverse_runtime.optimization_cli --mode once

    # 12. Start the OpenShell gateway health probe (only when sandbox is not
    # disabled). Each probe records availability + latency as a Phoenix span
    # (openshell.gateway_health) so gateway state is visible in Phoenix.
    gateway_probe = None
    if sandbox_policy is not SandboxPolicy.DISABLED:
        from cogniverse_runtime.openshell_health import GatewayHealthProbe

        probe_interval = float(
            os.environ.get("COGNIVERSE_SANDBOX_PROBE_INTERVAL", "30")
        )
        gateway_probe = GatewayHealthProbe(
            sandbox_manager=sandbox_manager,
            interval_seconds=probe_interval,
        )
        gateway_probe.start()
        app.state.gateway_probe = gateway_probe

    # 12b. Start the OpenShell mTLS cert rotator. Watches the gateway
    # cert directory; on detected change, calls SandboxManager.reconnect()
    # so the next exec uses the rotated client. Disabled when the sandbox
    # itself is disabled, or when COGNIVERSE_SANDBOX_CERT_ROTATION_DISABLED
    # is set (operators who use a different cert-management story).
    cert_rotator = None
    if sandbox_policy is not SandboxPolicy.DISABLED and os.environ.get(
        "COGNIVERSE_SANDBOX_CERT_ROTATION_DISABLED", ""
    ).lower() not in ("1", "true", "yes"):
        from cogniverse_runtime.openshell_cert_rotator import CertRotator

        cert_rotation_interval = float(
            os.environ.get("COGNIVERSE_SANDBOX_CERT_ROTATION_INTERVAL", "300")
        )
        cert_rotator = CertRotator(
            sandbox_manager=sandbox_manager,
            interval_seconds=cert_rotation_interval,
        )
        sandbox_manager.attach_cert_rotator(cert_rotator)
        cert_rotator.start()
        app.state.cert_rotator = cert_rotator
        logger.info(
            "OpenShell cert rotator started (interval=%.0fs)",
            cert_rotation_interval,
        )

    # 13. Start the memory lifecycle scheduler. Periodically iterates
    # warm-tenant Mem0 managers and runs schema-driven cleanup on each.
    # Disabled with COGNIVERSE_MEMORY_LIFECYCLE_DISABLED=1 for tests that
    # don't want the loop running concurrently.
    lifecycle_scheduler = None
    if os.environ.get("COGNIVERSE_MEMORY_LIFECYCLE_DISABLED", "").lower() not in (
        "1",
        "true",
        "yes",
    ):
        from cogniverse_core.memory.lifecycle_scheduler import LifecycleScheduler
        from cogniverse_core.memory.manager import Mem0MemoryManager
        from cogniverse_core.memory.schema import build_default_registry
        from cogniverse_runtime.routers.admin import _load_pin_quotas

        lifecycle_interval = float(
            os.environ.get("COGNIVERSE_MEMORY_LIFECYCLE_INTERVAL", "3600")
        )
        knowledge_registry = build_default_registry()

        loop = asyncio.get_running_loop()

        def _quota_loader(tenant_id: str) -> dict[str, int]:
            return asyncio.run_coroutine_threadsafe(
                _load_pin_quotas(tenant_id), loop
            ).result(timeout=_PIN_QUOTA_LOAD_TIMEOUT_S)

        _pin_lookup = build_pin_lookup(knowledge_registry, _quota_loader)

        lifecycle_scheduler = LifecycleScheduler(
            get_warm_managers=Mem0MemoryManager._instances.values,
            registry=knowledge_registry,
            interval_seconds=lifecycle_interval,
            pin_lookup=_pin_lookup,
        )
        lifecycle_scheduler.start()
        app.state.lifecycle_scheduler = lifecycle_scheduler
        logger.info(
            "Lifecycle scheduler started (interval=%.0fs)",
            lifecycle_interval,
        )

    # SIGUSR1 hot-reload handler. Operators send `kill -USR1 <pid>`
    # to trigger a non-disruptive config + sandbox-policy reload (loaded
    # backends/agents are re-read from configs/config.json; OpenShell
    # policies are re-read from configs/agent_policies/). The handler is
    # registered on the running event loop so the reload runs
    # cooperatively without blocking ongoing requests.
    import signal as _signal

    _reload_count = {"n": 0}
    _reload_tasks: set = set()

    def _do_hot_reload():
        try:
            config_loader.reload_config()
        except Exception as exc:
            logger.warning("Config hot-reload failed: %s", exc)
        if sandbox_manager is not None:
            try:
                sandbox_manager.reload_policies()
            except Exception as exc:
                logger.warning("Sandbox policy hot-reload failed: %s", exc)
        logger.info("Hot-reload complete")

    def _on_sigusr1():
        # The signal callback runs ON the loop and must return immediately —
        # the reload does blocking Vespa round-trips, so run it in a worker
        # thread. The task ref is held until done so it can't be GC'd.
        _reload_count["n"] += 1
        logger.info(
            "SIGUSR1 received — hot-reloading configuration (count=%d)",
            _reload_count["n"],
        )
        task = asyncio.get_running_loop().create_task(asyncio.to_thread(_do_hot_reload))
        _reload_tasks.add(task)
        task.add_done_callback(_reload_tasks.discard)

    try:
        asyncio.get_running_loop().add_signal_handler(_signal.SIGUSR1, _on_sigusr1)
        app.state.sigusr1_registered = True
        app.state.hot_reload_count = _reload_count
        logger.info(
            "SIGUSR1 hot-reload handler registered "
            "(send `kill -USR1 <pid>` to reload config + sandbox policies)"
        )
    except (NotImplementedError, ValueError) as exc:
        # add_signal_handler is unavailable on Windows and inside some
        # nested event-loop contexts (test runners). Fall back gracefully.
        logger.info("SIGUSR1 hot-reload not available in this loop: %s", exc)
        app.state.sigusr1_registered = False

    # Tenant deletes, tier sets and session closes reach every worker process
    # and replica through Redis, and each waits for every worker to act on it.
    from cogniverse_runtime.cluster_events import ClusterEvents

    cluster_events = ClusterEvents(
        redis_url,
        replica_id,
        {
            "tenant_deleted": tenant_manager.release_deleted_tenant,
            "tenant_tier_set": tenant_manager.release_tenant_tier,
            "session_closed": admin.sweep_closed_session,
        },
    )
    await cluster_events.start()
    tenant_manager.set_cluster_events(cluster_events)
    tenant_manager.set_task_event_store(task_events)
    tenant_manager.set_annotation_queue(annotation_queue)
    tenant_manager.set_ingestion_redis(shared_state_redis)
    admin.set_cluster_events(cluster_events)
    app.state.cluster_events = cluster_events
    logger.info("Cluster events subscribed as %s", replica_id)
    # Config saves, restores and imports, and profile creates, updates and
    # deletes, reach every runtime worker and every ingestion worker on the
    # config events channel.
    from cogniverse_runtime.cluster_events import (
        CONFIG_EVENT_CHANNEL,
        CONFIG_EVENT_HANDLERS,
    )

    config_events = ClusterEvents(
        redis_url,
        replica_id,
        CONFIG_EVENT_HANDLERS,
        channel=CONFIG_EVENT_CHANNEL,
    )
    await config_events.start()
    config_entries.set_config_events(config_events)
    admin.set_config_events(config_events)
    logger.info("Config events subscribed as %s", replica_id)
    a2a_protocol = await _build_shared_a2a_protocol(
        agent_registry=agent_registry,
        dispatcher=dispatcher,
        redis_url=redis_url,
        replica_id=replica_id,
        **a2a_settings,
    )
    app.mount("/a2a", a2a_protocol.app)
    app.state.a2a_protocol = a2a_protocol
    logger.info(
        "A2A server mounted at /a2a with %d skills on replica %s",
        len(a2a_protocol.skill_ids),
        replica_id,
    )

    route_build_started = time.perf_counter()
    route_count = build_included_routes(app)
    logger.info(
        "Built %d routes in %.1f ms",
        route_count,
        (time.perf_counter() - route_build_started) * 1000,
    )

    await asyncio.to_thread(preload_search_backend, resolve_synthetic_backend)

    freeze_startup_heap()
    logger.info("Cogniverse Runtime started successfully")

    # Tenant schemas registered with a definition other than the shipped one
    # are redeployed off the startup path: one package per drifted tenant.
    migration_stop = threading.Event()
    schema_migration = asyncio.create_task(
        _migrate_drifted_schemas(
            lambda: system_backend().schema_registry, migration_stop
        ),
        name="schema-migration",
    )

    tenant_gateways = asyncio.create_task(
        prepare_tenants(dispatcher, tenant_manager.list_active_tenant_ids),
        name="tenant-preparation",
    )
    gateway_refresh = asyncio.create_task(
        dispatcher.keep_gateways_fresh(), name="gateway-refresh"
    )

    yield

    # Shutdown
    logger.info("Shutting down Cogniverse Runtime...")
    for gateways in (tenant_gateways, gateway_refresh):
        gateways.cancel()
    await asyncio.gather(tenant_gateways, gateway_refresh, return_exceptions=True)
    # No background deploy starts once shutdown has: the migration is told to
    # stop before its next tenant, and a deploy already running in a worker
    # thread runs to its end, bounded by its own lease and requests.
    migration_stop.set()
    for startup_deploy in (metadata_retry, schema_migration):
        if startup_deploy is not None:
            startup_deploy.cancel()
            await asyncio.gather(startup_deploy, return_exceptions=True)
    from cogniverse_runtime.routers.agents import (
        close_registered_agent_calls,
        drain_conversation_saves,
    )

    # Conversation turns persist off the reply path; land the in-flight ones
    # so the last answered turn is still in history after a restart.
    await drain_conversation_saves()
    await a2a_protocol.close()
    await close_registered_agent_calls()
    tenant_manager.set_cluster_events(None)
    tenant_manager.set_task_event_store(None)
    tenant_manager.set_annotation_queue(None)
    tenant_manager.set_ingestion_redis(None)
    admin.set_cluster_events(None)
    await cluster_events.close()
    config_entries.set_config_events(None)
    admin.set_config_events(None)
    await config_events.close()
    agents.set_conversation_ledger(None)
    agents.set_annotation_queue(None)
    openai_compat.set_continuation_store(None)
    events.set_task_event_store(None)
    agents.set_task_event_store(None)
    ingestion.set_task_event_store(None)
    await task_events.close()
    # After the A2A drain: executions it let finish queue memory writes too.
    from cogniverse_agents import background_memory_writes

    await background_memory_writes.drain_background_memory_writes(
        background_memory_writes.MEMORY_WRITE_DRAIN_TIMEOUT_S
    )
    try:
        asyncio.get_running_loop().remove_signal_handler(_signal.SIGUSR1)
    except (NotImplementedError, ValueError, RuntimeError):
        pass
    if _reload_tasks:
        # A SIGUSR1 reload still running would otherwise be torn down at
        # loop close mid-re-read; it is quick and idempotent, so drain it.
        await asyncio.gather(*_reload_tasks, return_exceptions=True)
    if gateway_probe is not None:
        await gateway_probe.stop()
    if cert_rotator is not None:
        await cert_rotator.stop()
    if lifecycle_scheduler is not None:
        await lifecycle_scheduler.stop()
    # Tear down pooled OpenShell sessions so a restart doesn't orphan one live
    # gateway container per agent_type. close() does gateway RPCs — off the loop.
    try:
        await asyncio.to_thread(sandbox_manager.close)
    except Exception as exc:
        logger.warning("SandboxManager close failed during shutdown: %s", exc)
    set_projection_cache(None)
    await shared_state_redis.aclose()
    logger.info("Cogniverse Runtime shut down successfully")


# Public URL prefix the ingress publishes this runtime under (the chart
# derives it from the ingress rules).
ROOT_PATH = os.environ.get("COGNIVERSE_ROOT_PATH", "").rstrip("/")


class PublicPrefix:
    """Resolve the ASGI root path from the prefix each request carries.

    The ingress publishes the runtime under a public prefix and forwards the
    path unchanged; in-cluster callers reach the Service on the bare path.
    Routers and mounted sub-apps alike resolve their routes against
    ``root_path``, so it names the prefix present on this request and nothing
    else, and the generated docs and OpenAPI URLs follow the same entry point.
    """

    def __init__(self, app, prefix: str) -> None:
        self.app = app
        self.prefix = prefix

    async def __call__(self, scope, receive, send):
        if self.prefix and scope["type"] in ("http", "websocket"):
            path = scope["path"]
            carried = path == self.prefix or path.startswith(self.prefix + "/")
            scope = {**scope, "root_path": self.prefix if carried else ""}
        await self.app(scope, receive, send)


# Exact versions of the API pages' assets: swagger-ui-dist 5.33.0 onward
# renders only the first two tags of this runtime's document.
SWAGGER_UI_VERSION = "5.32.15"
REDOC_VERSION = "2.5.4"

_CDN = "https://cdn.jsdelivr.net/npm"
_DOCS_OAUTH2_REDIRECT = "/docs/oauth2-redirect"

# Create FastAPI app
app = FastAPI(
    title="Cogniverse Runtime",
    description="Multi-agent AI platform for content intelligence",
    version="1.0.0",
    lifespan=lifespan,
    docs_url=None,
    redoc_url=None,
)


@app.get("/docs", include_in_schema=False)
async def swagger_ui_page(request: Request):
    root_path = request.scope.get("root_path", "").rstrip("/")
    return get_swagger_ui_html(
        openapi_url=root_path + app.openapi_url,
        title=f"{app.title} - Swagger UI",
        oauth2_redirect_url=root_path + _DOCS_OAUTH2_REDIRECT,
        swagger_js_url=f"{_CDN}/swagger-ui-dist@{SWAGGER_UI_VERSION}/swagger-ui-bundle.js",
        swagger_css_url=f"{_CDN}/swagger-ui-dist@{SWAGGER_UI_VERSION}/swagger-ui.css",
    )


@app.get(_DOCS_OAUTH2_REDIRECT, include_in_schema=False)
async def swagger_ui_oauth2_redirect():
    return get_swagger_ui_oauth2_redirect_html()


@app.get("/redoc", include_in_schema=False)
async def redoc_page(request: Request):
    root_path = request.scope.get("root_path", "").rstrip("/")
    return get_redoc_html(
        openapi_url=root_path + app.openapi_url,
        title=f"{app.title} - ReDoc",
        redoc_js_url=f"{_CDN}/redoc@{REDOC_VERSION}/bundles/redoc.standalone.js",
    )


# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure properly in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.add_middleware(PublicPrefix, prefix=ROOT_PATH)


def register_search_failure_handlers(app: FastAPI) -> None:
    """Map VespaSearchDegraded from any route to a typed 503 and
    SearchTimedOut to a typed 504.

    Search consumers (media agents, graph and wiki managers) raise them;
    without these handlers those raises surface as opaque 500s. Their text
    carries Vespa's error list, which names internal hosts, so the body is
    built from typed fields and the text goes to the log.
    """
    from cogniverse_agents.search.vespa_query import VespaSearchDegraded
    from cogniverse_runtime.http_errors import (
        failure_body,
        record_failure,
        search_timed_out_failure,
    )
    from cogniverse_vespa.search_timeout import SearchTimedOut

    @app.exception_handler(SearchTimedOut)
    async def _timed_out_search_to_504(request, exc: SearchTimedOut):
        return JSONResponse(
            status_code=504, content={"detail": search_timed_out_failure(exc)}
        )

    @app.exception_handler(VespaSearchDegraded)
    async def _degraded_search_to_503(request, exc: VespaSearchDegraded):
        record_failure(exc, "search_degraded")
        return JSONResponse(
            status_code=503,
            content={
                "detail": failure_body(
                    "search_degraded",
                    "The search backend answered with degraded coverage; retry.",
                    exc,
                )
            },
        )


def register_tenant_deleted_handler(app: FastAPI) -> None:
    """Map TenantDeletedError from any route to the typed 410 the admin
    routes answer: a request that reaches a deleted tenant's first schema
    deploy (wiki, graph, memory) names the tenant instead of an opaque 500."""
    from cogniverse_core.common.tenant_utils import TenantDeletedError
    from cogniverse_runtime.http_errors import failure_body, record_failure

    @app.exception_handler(TenantDeletedError)
    async def _tenant_deleted_to_410(request, exc: TenantDeletedError):
        record_failure(exc, "tenant_deleted", level=logging.WARNING)
        return JSONResponse(
            status_code=410,
            content={
                "detail": failure_body(
                    "tenant_deleted",
                    f"Tenant '{exc.tenant_id}' has been deleted; its schemas "
                    "and memories are not written until the tenant is created "
                    "again.",
                    exc,
                    tenant_id=exc.tenant_id,
                )
            },
        )


register_search_failure_handlers(app)
register_tenant_deleted_handler(app)

# Include routers
app.include_router(health.router, tags=["health"])
app.include_router(agents.router, prefix="/agents", tags=["agents"])
app.include_router(search.router, prefix="/search", tags=["search"])
app.include_router(ingestion.router, prefix="/ingestion", tags=["ingestion"])
app.include_router(admin.router, prefix="/admin", tags=["admin"])
app.include_router(config_entries.router, prefix="/admin", tags=["config"])
app.include_router(knowledge.router, prefix="/admin", tags=["knowledge-agents"])
app.include_router(tenant_manager.router, prefix="/admin", tags=["tenant-management"])
app.include_router(events.router, prefix="/events", tags=["events"])
app.include_router(synthetic_router, tags=["synthetic-data"])
app.include_router(wiki.router, prefix="/wiki", tags=["wiki"])
app.include_router(graph.router, prefix="/graph", tags=["graph"])
app.include_router(tenant.router, prefix="/admin/tenant", tags=["tenant-extensibility"])
app.include_router(approvals.router, prefix="/admin/tenant", tags=["approvals"])
app.include_router(
    training_examples.router, prefix="/admin/tenant", tags=["training-examples"]
)
app.include_router(
    optimization_report.router, prefix="/admin/tenant", tags=["optimization-report"]
)
app.include_router(
    orchestration_annotations.router,
    prefix="/admin/tenant",
    tags=["orchestration-annotations"],
)
app.include_router(
    telemetry_metrics.router, prefix="/admin/tenant", tags=["telemetry-metrics"]
)
app.include_router(
    routing_decisions.router, prefix="/admin/tenant", tags=["routing-decisions"]
)
app.include_router(
    embedding_atlas.router, prefix="/admin/tenant", tags=["embedding-atlas"]
)
app.include_router(
    optimization_framework.router,
    prefix="/admin/tenant",
    tags=["optimization-framework"],
)
app.include_router(debug.router, prefix="/admin/debug", tags=["debug"])
app.include_router(openai_compat.router, prefix="/v1", tags=["openai-compat"])
app.include_router(ag_ui.router, prefix="/ag-ui", tags=["ag-ui"])

# Queue-driven ingestion. When REDIS_URL is set, /ingestion/upload
# streams uploaded bytes to MinIO and submits to the redis queue, and
# the /ingestion/{id}/events SSE + /ingestion/{id}/status snapshot
# routes are mounted under the same prefix. Without REDIS_URL (and a
# MinIO endpoint) /ingestion/upload responds 503 — it has no
# in-process fallback — and the status routes are simply absent.
if os.environ.get("REDIS_URL"):
    from cogniverse_runtime.ingestion_worker import status_api as ingest_v2_status

    app.include_router(ingest_v2_status.router, prefix="/ingestion", tags=["ingestion"])


@app.get("/")
async def root(request: Request):
    """Root endpoint with API information"""
    prefix = request.scope.get("root_path", "")
    return {
        "service": "Cogniverse Runtime",
        "version": "1.0.0",
        "description": "Multi-agent AI platform for content intelligence",
        "docs": f"{prefix}/docs",
        "health": f"{prefix}/health",
    }


if __name__ == "__main__":
    from cogniverse_runtime.runtime_cli import main

    raise SystemExit(main())
