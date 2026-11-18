"""
Multi-tenant telemetry manager.

Handles:
- Lazy initialization of tenant-specific tracer providers
- LRU caching of tenant providers
- Batch export with proper queue management
- Graceful degradation when telemetry unavailable
"""

import asyncio
import logging
import threading
import time
from contextlib import ExitStack, asynccontextmanager, contextmanager
from typing import Any, Dict, Optional, Set

from opentelemetry.sdk.trace import SpanProcessor, TracerProvider
from opentelemetry.trace import Status, StatusCode, Tracer, use_span

from cogniverse_foundation.telemetry.tenant_context import _current_tenant_id

from .config import TelemetryConfig

logger = logging.getLogger(__name__)

# The attributes every span carries regardless of what emitted it.
TENANT_ID_ATTRIBUTE = "tenant.id"
SERVICE_NAME_ATTRIBUTE = "service.name"
ENVIRONMENT_ATTRIBUTE = "environment"
SPAN_ENVELOPE_ATTRIBUTES = frozenset(
    {TENANT_ID_ATTRIBUTE, SERVICE_NAME_ATTRIBUTE, ENVIRONMENT_ATTRIBUTE}
)

# The longest shutdown() waits for recording spans before it shuts every
# provider down, whatever their retirement leases have left.
SHUTDOWN_DRAIN_TIMEOUT_S = 30.0


class _ProviderSpanLease(SpanProcessor):
    """Keep an evicted provider alive until its recording spans have ended.

    A tracer is resolved under the manager lock but the span it starts can be
    started after that lock is released — ``TelemetryManager.get_tracer`` hands
    the tracer to the caller, and the tenant-routing provider resolves one per
    span. The provider behind that tracer can be retired and drained in
    between, so a lease is taken only while the provider still holds one and is
    not already draining; the span ids that took a lease are the only ones that
    release one.
    """

    def __init__(self, manager, provider):
        self._manager = manager
        self._provider = provider
        self._leased_spans: set[int] = set()

    def on_start(self, span, parent_context=None):
        with self._manager._lock:
            leases = self._manager._provider_leases
            if (
                self._provider not in leases
                or self._provider in self._manager._draining_providers
            ):
                return
            leases[self._provider] += 1
            self._leased_spans.add(span.context.span_id)

    def on_end(self, span):
        with self._manager._retirement_condition:
            if span.context.span_id not in self._leased_spans:
                return
            self._leased_spans.discard(span.context.span_id)
            leases = self._manager._provider_leases
            if self._provider not in leases:
                return
            leases[self._provider] -= 1
            self._manager._retirement_condition.notify_all()

    def force_flush(self, timeout_millis=30000):
        return True


class TelemetryManager:
    """
    Multi-tenant telemetry manager with lazy initialization and caching.

    Usage:
        # Initialize once (singleton pattern)
        telemetry = TelemetryManager()

        # Use per-request with tenant-id
        with telemetry.span("search_service.search", tenant_id="tenant-123") as span:
            span.set_attribute("query", "test")
            # ... search logic ...
    """

    _instance = None
    _lock = threading.Lock()

    def __new__(cls, config: Optional[TelemetryConfig] = None):
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
                    cls._instance._initialized = False
        return cls._instance

    def __init__(self, config: Optional[TelemetryConfig] = None):
        if self._initialized:
            return
        # Guard the init body with the CLASS lock (self._lock is created inside
        # this method): two threads that both pass __new__ would otherwise both
        # run the body and the second's fresh {} caches would clobber the
        # providers the first already populated. Class lock, not self._lock.
        with TelemetryManager._lock:
            if self._initialized:
                return

            if config is None:
                raise ValueError(
                    "TelemetryConfig is required. Use get_telemetry_manager() "
                    "which loads config from ConfigManager automatically."
                )
            self.config = config
            self.config.validate()

            # Thread-safe caches
            self._tenant_providers: Dict[str, TracerProvider] = {}
            self._tenant_tracers: Dict[str, Tracer] = {}
            # cache_key -> the _tenant_providers key that tracer was built from.
            # Lets eviction drop providers no live tracer still references,
            # without parsing the (colon-bearing) tenant id out of cache_key.
            self._tracer_provider_keys: Dict[str, str] = {}
            # cache_key -> time.monotonic() at insert; entries older than
            # config.tenant_cache_ttl_seconds are rebuilt on access.
            self._tracer_created_at: Dict[str, float] = {}
            self._lock = threading.RLock()
            self._retirement_condition = threading.Condition(self._lock)
            self._provider_leases: Dict[TracerProvider, int] = {}
            self._retired_providers: Dict[TracerProvider, str] = {}
            # provider -> time.monotonic() after which it is shut down even
            # while leased, so one span that never ends cannot hold a
            # retirement slot for the life of the process.
            self._retirement_deadlines: Dict[TracerProvider, float] = {}
            self._draining_providers: Set[TracerProvider] = set()
            self._retirement_thread: Optional[threading.Thread] = None
            self._shutdown = False

            # Per-project configs (single source of truth for project settings)
            self._project_configs: Dict[str, Dict[str, Any]] = {}

            # Metrics
            self._cache_hits = 0
            self._cache_misses = 0
            self._failed_initializations = 0

            self._initialized = True
            logger.info(f"TelemetryManager initialized with config: {self.config}")

    def get_tracer(
        self, tenant_id: str, project_name: Optional[str] = None
    ) -> Optional[Tracer]:
        """
        Get tracer for a specific tenant project (prefer ``span()``).

        Args:
            tenant_id: Tenant identifier for project isolation
            project_name: Optional service name for management operations
                         (e.g., "experiments", "synthetic_data", "system")
                         If None, uses tenant-only project (user operations)

        Returns:
            Tracer instance or None if telemetry disabled/failed
        """
        # Enforce mandatory tenant_id - no non-tenant tracers allowed
        if not tenant_id:
            raise ValueError(
                "tenant_id is required for all tracers. "
                "Non-tenant-specific tracers are not allowed."
            )

        if not self.config.enabled:
            return None

        full_project_name = self.config.get_project_name(tenant_id, project_name)
        cache_key = f"{tenant_id}:{full_project_name}"

        # Check cache first
        with self._lock:
            cached = self._cached_tracer(cache_key)
            if cached is not None:
                self._cache_hits += 1
                return cached

            self._cache_misses += 1
            if not self._can_create_provider():
                return None

            # Create tracer provider for tenant if needed
            try:
                if tenant_id not in self._tenant_providers:
                    self._tenant_providers[tenant_id] = self._create_tenant_provider(
                        tenant_id
                    )

                tracer_provider = self._tenant_providers[tenant_id]
                tracer = tracer_provider.get_tracer(full_project_name)

                # Cache with LRU eviction
                self._tenant_tracers[cache_key] = tracer
                self._tracer_provider_keys[cache_key] = tenant_id
                self._tracer_created_at[cache_key] = time.monotonic()
                self._evict_old_tracers()

                return tracer

            except Exception as e:
                self._failed_initializations += 1
                logger.warning(f"Failed to create tracer for tenant {tenant_id}: {e}")
                return None

    def register_project(self, tenant_id: str, project_name: str, **kwargs) -> None:
        """
        Register a project with optional config overrides.

        Allows per-project configuration (e.g., different telemetry endpoints for tests).
        Single source of truth for project settings.

        Args:
            tenant_id: Tenant identifier
            project_name: Project name (e.g., "search", "synthetic_data", "routing")
            **kwargs: Optional overrides:
                - otlp_endpoint: Override OTLP gRPC endpoint for span export
                - http_endpoint: Override HTTP endpoint for span queries
                - use_sync_export: Override batch/sync export mode

        Examples:
            # Use defaults from config
            manager.register_project(tenant_id="customer-123", project_name="search")

            # Override endpoints for tests
            manager.register_project(
                tenant_id="test-tenant1",
                project_name="synthetic_data",
                otlp_endpoint="http://localhost:24317",
                http_endpoint="http://localhost:26006",
                use_sync_export=True
            )

        Project naming: cogniverse-{tenant_id}-{project_name}
        """
        project_key = f"{tenant_id}:{project_name}"

        # Build config with optional overrides
        project_config = {
            "tenant_id": tenant_id,
            "project_name": project_name,
            "otlp_endpoint": kwargs.get("otlp_endpoint", self.config.otlp_endpoint),
            "http_endpoint": kwargs.get("http_endpoint", None),
            "grpc_endpoint": kwargs.get("grpc_endpoint", None),
            "use_sync_export": kwargs.get(
                "use_sync_export", self.config.batch_config.use_sync_export
            ),
        }

        with self._lock:
            self._project_configs[project_key] = project_config

        logger.info(
            f"Registered project {project_key} "
            f"(otlp_endpoint={project_config['otlp_endpoint']}, "
            f"http_endpoint={project_config.get('http_endpoint')}, "
            f"grpc_endpoint={project_config.get('grpc_endpoint')}, "
            f"sync_export={project_config['use_sync_export']})"
        )

    @contextmanager
    def span(
        self,
        name: str,
        tenant_id: str,
        project_name: Optional[str] = None,
        attributes: Optional[Dict[str, Any]] = None,
        component: str = "agents",
        require_export: bool = False,
        start_time: Optional[int] = None,
    ):
        """
        Context manager for creating tenant-specific spans.

        Args:
            name: Span name
            tenant_id: Tenant identifier
            project_name: Optional service name for management operations
                         (e.g., "experiments", "synthetic_data", "system")
                         If None, uses tenant-only project for user operations
            attributes: Optional span attributes
            component: Telemetry-level component tag — one of
                ``search_service`` / ``agents`` / ``backend`` /
                ``pipeline`` / ``encoder``. ``TelemetryConfig.level``
                controls which components emit (see
                ``should_instrument_component``). Default ``agents`` —
                emits at DETAILED and VERBOSE (the default and
                higher). Callers emitting per-inference model details
                should pass ``encoder``; ingestion-stage spans should
                pass ``pipeline``; the top-level search HTTP entry
                should pass ``search_service`` (admitted at BASIC).
            require_export: Export synchronously and raise when the configured
                telemetry backend does not accept the span. Use this only for
                records that the caller cannot safely lose.
            start_time: When the recorded work began, in nanoseconds since the
                epoch (``time.time_ns()``); the span starts then and ends when
                the context exits. ``None`` starts it on entry.

        Usage:
            # User operation (search, routing, etc.) - unified tenant project.
            # The request handler must have resolved an explicit tenant_id
            # before this call; there is no silent default.
            tenant_id = require_tenant_id(context.get("tenant_id"),
                                          source="telemetry.span")
            with telemetry.span("search", tenant_id=tenant_id) as span:
                span.set_attribute("query", "test")

            # Management operation - separate project
            with telemetry.span("evaluate", tenant_id=tenant_id, project_name="experiments") as span:
                span.set_attribute("experiment.name", "test_experiment")
        """
        # Enforce mandatory tenant_id - no non-tenant tracers allowed
        if not tenant_id:
            raise ValueError(
                "tenant_id is required for all spans. "
                "Non-tenant-specific spans are not allowed."
            )

        tenant_token = _current_tenant_id.set(tenant_id)
        try:
            if require_export:
                try:
                    asyncio.get_running_loop()
                except RuntimeError:
                    pass
                else:
                    raise RuntimeError(
                        "Use TelemetryManager.required_span from async code"
                    )

            # Telemetry-level filter: if the component is below the
            # configured level, yield a NoOpSpan so callers' set_attribute /
            # set_status calls become no-ops. Lets ops dial down telemetry
            # cost in production without code changes.
            if not require_export and not self.config.should_instrument_component(
                component
            ):
                yield NoOpSpan()
                return

            checked_provider = None
            span_scope = ExitStack()
            full_project_name = self.config.get_project_name(tenant_id, project_name)
            project_key = f"{tenant_id}:{project_name}"
            endpoint = self._project_configs.get(project_key, {}).get(
                "otlp_endpoint", self.config.otlp_endpoint
            )
            try:
                if require_export:
                    checked_provider, tracer = self._create_checked_tracer_for_project(
                        tenant_id, project_name
                    )
                    if tracer is not None:
                        span = span_scope.enter_context(
                            tracer.start_as_current_span(name, start_time=start_time)
                        )
                else:
                    with self._lock:
                        tracer = self._get_tracer_for_project(tenant_id, project_name)
                        if tracer is not None:
                            span = span_scope.enter_context(
                                tracer.start_as_current_span(
                                    name, start_time=start_time
                                )
                            )

                if tracer is None:
                    if require_export:
                        raise RuntimeError(
                            "Required telemetry exporter returned no tracer: "
                            f"tenant={tenant_id} project={full_project_name} "
                            f"endpoint={endpoint}"
                        )
                    if self.config.enabled:
                        logger.warning(
                            "No tracer for span %s: tenant=%s project=%s endpoint=%s; "
                            "span not recorded",
                            name,
                            tenant_id,
                            full_project_name,
                            endpoint,
                        )
                    yield NoOpSpan()
                    return

                with span_scope:
                    if require_export:
                        span_context = span.get_span_context()
                        if (
                            not span.is_recording()
                            or not span_context.trace_flags.sampled
                        ):
                            raise RuntimeError(
                                "Required telemetry span was not sampled: "
                                f"tenant={tenant_id} project={full_project_name} "
                                f"endpoint={endpoint}"
                            )

                    span.set_attribute(TENANT_ID_ATTRIBUTE, tenant_id)
                    span.set_attribute(SERVICE_NAME_ATTRIBUTE, self.config.service_name)
                    span.set_attribute(ENVIRONMENT_ATTRIBUTE, self.config.environment)

                    if attributes:
                        for key, value in attributes.items():
                            if value is not None:
                                span.set_attribute(key, value)
                            else:
                                logger.debug(f"Skipping None attribute: {key}")

                    try:
                        yield span
                    except Exception as e:
                        logger.warning(
                            f"Error in span {name} for tenant {tenant_id}: {e}"
                        )
                        span.record_exception(e)
                        span.set_status(Status(StatusCode.ERROR, str(e)))
                        raise
            finally:
                if checked_provider is not None:
                    try:
                        checked_provider.shutdown()
                    except Exception as exc:
                        raise RuntimeError(
                            "Required telemetry exporter shutdown failed: "
                            f"tenant={tenant_id} project={full_project_name} "
                            f"endpoint={endpoint}"
                        ) from exc
        finally:
            _current_tenant_id.reset(tenant_token)

    @asynccontextmanager
    async def required_span(
        self,
        name: str,
        tenant_id: str,
        project_name: Optional[str] = None,
        attributes: Optional[Dict[str, Any]] = None,
    ):
        """Emit a required span without blocking the caller's event loop."""
        if not tenant_id:
            raise ValueError("tenant_id is required for required_span")

        full_project_name = self.config.get_project_name(tenant_id, project_name)
        project_key = f"{tenant_id}:{project_name}"
        endpoint = self._project_configs.get(project_key, {}).get(
            "otlp_endpoint", self.config.otlp_endpoint
        )
        timeout_seconds = self.config.batch_config.export_timeout_millis / 1000
        if timeout_seconds <= 0:
            raise ValueError("export_timeout_millis must be positive")

        provider, tracer = self._create_checked_tracer_for_project(
            tenant_id,
            project_name,
        )

        provider_closed = False

        async def shutdown_provider() -> None:
            nonlocal provider_closed
            if provider_closed:
                return
            provider_closed = True
            shutdown_task = asyncio.create_task(asyncio.to_thread(provider.shutdown))
            try:
                await asyncio.wait_for(
                    asyncio.shield(shutdown_task),
                    timeout=timeout_seconds,
                )
            except asyncio.CancelledError:
                try:
                    await asyncio.wait_for(
                        asyncio.shield(shutdown_task),
                        timeout=timeout_seconds,
                    )
                except TimeoutError as exc:
                    raise RuntimeError(
                        "Required telemetry exporter shutdown timed out: "
                        f"tenant={tenant_id} project={full_project_name} "
                        f"endpoint={endpoint} timeout_seconds={timeout_seconds}"
                    ) from exc
                raise
            except TimeoutError as exc:
                raise RuntimeError(
                    "Required telemetry exporter shutdown timed out: "
                    f"tenant={tenant_id} project={full_project_name} "
                    f"endpoint={endpoint} timeout_seconds={timeout_seconds}"
                ) from exc
            except Exception as exc:
                raise RuntimeError(
                    "Required telemetry exporter shutdown failed: "
                    f"tenant={tenant_id} project={full_project_name} "
                    f"endpoint={endpoint}"
                ) from exc

        async def shutdown_and_join(end_task: asyncio.Task) -> None:
            await shutdown_provider()
            try:
                await asyncio.wait_for(
                    asyncio.shield(end_task),
                    timeout=timeout_seconds,
                )
            except TimeoutError as exc:
                raise RuntimeError(
                    "Required telemetry exporter remained active after shutdown: "
                    f"tenant={tenant_id} project={full_project_name} "
                    f"endpoint={endpoint} timeout_seconds={timeout_seconds}"
                ) from exc

        try:
            if tracer is None:
                raise RuntimeError(
                    "Required telemetry exporter returned no tracer: "
                    f"tenant={tenant_id} project={full_project_name} "
                    f"endpoint={endpoint}"
                )
            span = tracer.start_span(name)
            span_context = span.get_span_context()
            if not span.is_recording() or not span_context.trace_flags.sampled:
                await asyncio.to_thread(span.end)
                raise RuntimeError(
                    "Required telemetry span was not sampled: "
                    f"tenant={tenant_id} project={full_project_name} "
                    f"endpoint={endpoint}"
                )

            span.set_attribute("tenant.id", tenant_id)
            span.set_attribute("service.name", self.config.service_name)
            span.set_attribute("environment", self.config.environment)
            if attributes:
                for key, value in attributes.items():
                    if value is not None:
                        span.set_attribute(key, value)

            try:
                with use_span(span, end_on_exit=False):
                    try:
                        yield span
                    except Exception as exc:
                        span.record_exception(exc)
                        span.set_status(Status(StatusCode.ERROR, str(exc)))
                        raise
            finally:
                end_task = asyncio.create_task(asyncio.to_thread(span.end))
                try:
                    await asyncio.wait_for(
                        asyncio.shield(end_task),
                        timeout=timeout_seconds,
                    )
                except asyncio.CancelledError:
                    await shutdown_and_join(end_task)
                    raise
                except TimeoutError as exc:
                    await shutdown_and_join(end_task)
                    raise TimeoutError(
                        "Required telemetry export timed out: "
                        f"tenant={tenant_id} project={full_project_name} "
                        f"endpoint={endpoint} timeout_seconds={timeout_seconds}"
                    ) from exc
                except Exception as exc:
                    raise RuntimeError(
                        "Required telemetry export failed: "
                        f"tenant={tenant_id} project={full_project_name} "
                        f"endpoint={endpoint}"
                    ) from exc
        finally:
            await shutdown_provider()

    @contextmanager
    def session_span(
        self,
        name: str,
        tenant_id: str,
        session_id: str,
        project_name: Optional[str] = None,
        attributes: Optional[Dict[str, Any]] = None,
        component: str = "search_service",
    ):
        """
        Context manager for creating a span within a session context.

        This combines session tracking with span creation:
        1. Establishes session context (via provider)
        2. Creates a span within that context
        3. All nested spans inherit the session_id

        Args:
            name: Span name
            tenant_id: Tenant identifier
            session_id: Session identifier for cross-request correlation
            project_name: Optional project name suffix
            attributes: Optional span attributes

        Usage:
            # At API entry point - establishes session context
            with telemetry.session_span(
                "api.search.request",
                tenant_id=request.tenant_id,
                session_id=request.session_id,
                attributes={"query": request.query}
            ) as span:
                # All child spans automatically inherit session_id
                result = await search_service.search(query=request.query)
        """
        if not tenant_id:
            raise ValueError("tenant_id is required for session_span")

        if not session_id:
            raise ValueError("session_id is required for session_span")

        try:
            provider = self.get_provider(tenant_id=tenant_id, project_name=project_name)
        except Exception as e:
            logger.warning(f"Failed to get provider for session tracking: {e}")
            provider = None

        if provider is None:
            # Graceful degradation - no session tracking, just create span
            with self.span(
                name, tenant_id, project_name, attributes, component=component
            ) as span:
                yield span
            return

        # Wrap span creation in session context
        with provider.session_context(session_id):
            with self.span(
                name, tenant_id, project_name, attributes, component=component
            ) as span:
                # Session ID is now propagated via the session context
                yield span

    def _get_tracer_for_project(
        self, tenant_id: str, project_name: Optional[str]
    ) -> Optional[Tracer]:
        """Get tracer for specific project."""
        if not self.config.enabled:
            return None

        full_project_name = self.config.get_project_name(tenant_id, project_name)
        cache_key = f"{tenant_id}:{full_project_name}"

        # Check cache first
        with self._lock:
            cached = self._cached_tracer(cache_key)
            if cached is not None:
                self._cache_hits += 1
                return cached

            self._cache_misses += 1
            if not self._can_create_provider():
                return None

            # Create tracer provider for project if needed
            try:
                provider_key = f"{tenant_id}:{full_project_name}"
                if provider_key not in self._tenant_providers:
                    self._tenant_providers[provider_key] = (
                        self._create_tenant_provider_for_project(
                            tenant_id, project_name
                        )
                    )

                tracer_provider = self._tenant_providers[provider_key]
                tracer = tracer_provider.get_tracer(full_project_name)

                # Cache with LRU eviction
                self._tenant_tracers[cache_key] = tracer
                self._tracer_provider_keys[cache_key] = provider_key
                self._tracer_created_at[cache_key] = time.monotonic()
                self._evict_old_tracers()

                return tracer

            except Exception as e:
                self._failed_initializations += 1
                logger.warning(f"Failed to create tracer for {cache_key}: {e}")
                return None

    def _create_checked_tracer_for_project(
        self, tenant_id: str, project_name: Optional[str]
    ) -> tuple[TracerProvider, Tracer]:
        """Create an isolated exporter lease for one required span."""
        if not self.config.enabled:
            raise RuntimeError(
                "Required telemetry export is disabled: "
                f"tenant={tenant_id} "
                f"project={self.config.get_project_name(tenant_id, project_name)}"
            )

        full_project_name = self.config.get_project_name(tenant_id, project_name)
        project_key = f"{tenant_id}:{project_name}"
        endpoint = self._project_configs.get(project_key, {}).get(
            "otlp_endpoint", self.config.otlp_endpoint
        )

        tracer_provider = None
        try:
            tracer_provider = self._create_tenant_provider_for_project(
                tenant_id,
                project_name,
                force_sync_export=True,
            )
            return tracer_provider, tracer_provider.get_tracer(full_project_name)
        except Exception as exc:
            if tracer_provider is not None:
                try:
                    tracer_provider.shutdown()
                except Exception:
                    logger.exception(
                        "Failed to shut down incomplete required telemetry exporter"
                    )
            self._failed_initializations += 1
            raise RuntimeError(
                "Failed to create required telemetry exporter: "
                f"tenant={tenant_id} project={full_project_name} "
                f"endpoint={endpoint}"
            ) from exc

    def provider_endpoints(self) -> Dict[str, str]:
        """The ``grpc_endpoint`` and ``http_endpoint`` providers are built with.

        Explicit ``provider_config`` entries win; otherwise both derive from
        ``otlp_endpoint`` (the ``:4317`` gRPC port swapped for Phoenix's
        ``:6006`` HTTP port).
        """
        otlp_ep = self.config.otlp_endpoint
        scheme = "https" if self.config.otlp_use_tls else "http"
        grpc_default = f"{scheme}://{otlp_ep}" if "://" not in otlp_ep else otlp_ep
        return {
            "grpc_endpoint": self.config.provider_config.get(
                "grpc_endpoint", grpc_default
            ),
            "http_endpoint": self.config.provider_config.get(
                "http_endpoint", grpc_default.replace(":4317", ":6006")
            ),
        }

    def preload_span_export(self) -> None:
        """Discover the telemetry provider and import what its span export
        loads, so a tenant's first span builds its exporter from loaded
        modules. Run it before serving and off the event loop; it is a no-op
        when telemetry is disabled."""
        if not self.config.enabled:
            return
        from cogniverse_foundation.common.tenant_utils import SYSTEM_TENANT_ID

        self.get_provider(tenant_id=SYSTEM_TENANT_ID).preload_span_export()

    def get_provider(self, tenant_id: str, project_name: Optional[str] = None):
        """
        Get telemetry provider for querying spans/annotations/datasets.

        This is separate from span export (which uses OpenTelemetry OTLP).
        Providers are used for reading data from the telemetry backend.

        Args:
            tenant_id: Tenant identifier
            project_name: Optional project name to get project-specific config

        Returns:
            TelemetryProvider instance

        Raises:
            ValueError: If no providers available or provider initialization fails

        Usage:
            # Get provider for querying
            provider = telemetry_manager.get_provider(tenant_id="customer-123")

            # Query spans
            spans_df = await provider.traces.get_spans(
                project="cogniverse-customer-123-search",
                start_time=datetime(2025, 1, 1),
                limit=1000
            )

            # Add annotations
            await provider.annotations.add_annotation(
                span_id="abc123",
                name="human_approval",
                label="approved",
                score=1.0,
                metadata={"reviewer": "alice"},
                project="cogniverse-customer-123-synthetic_data"
            )
        """
        # Enforce mandatory tenant_id - no non-tenant providers allowed
        if not tenant_id:
            raise ValueError(
                "tenant_id is required for all providers. "
                "Non-tenant-specific providers are not allowed."
            )

        from cogniverse_foundation.telemetry.registry import get_telemetry_registry

        registry = get_telemetry_registry()

        # Build generic config for provider (provider interprets keys)
        provider_config = {
            "tenant_id": tenant_id,
            **self.config.provider_config,
            **self.provider_endpoints(),
        }
        # Carry the project so the registry caches one provider PER project —
        # otherwise the project-specific endpoint overlay below is computed but
        # a second project for the same tenant reuses the first's cached
        # provider (and its endpoints).
        if project_name:
            provider_config["project_name"] = project_name

        # Check for project-specific endpoints in registered project configs
        if project_name:
            project_key = f"{tenant_id}:{project_name}"
            if project_key in self._project_configs:
                cfg = self._project_configs[project_key]
                if cfg.get("http_endpoint"):
                    provider_config["http_endpoint"] = cfg["http_endpoint"]
                if cfg.get("grpc_endpoint"):
                    provider_config["grpc_endpoint"] = cfg["grpc_endpoint"]

        # Get provider from registry (auto-discovers via entry points)
        # If config.provider is None, registry auto-selects first available
        return registry.get(
            name=self.config.provider,  # None = auto-detect
            tenant_id=tenant_id,
            config=provider_config,  # Generic dict - provider interprets
        )

    def _create_tenant_provider(self, tenant_id: str) -> TracerProvider:
        """Create and configure TracerProvider for a tenant."""
        return self._create_tenant_provider_for_project(
            tenant_id, self.config.service_name
        )

    def _create_tenant_provider_for_project(
        self,
        tenant_id: str,
        project_suffix: Optional[str],
        *,
        force_sync_export: bool = False,
    ) -> TracerProvider:
        """Create and configure TracerProvider for a specific tenant project."""
        if not self.config.otlp_enabled:
            raise RuntimeError("OTLP span export not enabled")

        project_key = f"{tenant_id}:{project_suffix}"

        # Check for registered project config (single source of truth)
        if project_key in self._project_configs:
            cfg = self._project_configs[project_key]
            endpoint = cfg["otlp_endpoint"]
            use_sync_export = cfg["use_sync_export"]
            logger.debug(f"Using registered config for {project_key}")
        else:
            # Fall back to default config
            endpoint = self.config.otlp_endpoint
            use_sync_export = self.config.batch_config.use_sync_export
            logger.debug(f"Using default config for {project_key}")

        if force_sync_export:
            use_sync_export = True

        try:
            # Determine full project name: cogniverse-{tenant_id}-{project_suffix}
            project_name = self.config.get_project_name(tenant_id, project_suffix)

            # Get telemetry provider (auto-discovered via registry)
            # Pass project_suffix to get project-specific endpoint overrides
            provider = self.get_provider(
                tenant_id=tenant_id, project_name=project_suffix
            )

            # Use provider to configure span export (backend-agnostic)
            use_batch_export = not use_sync_export
            resource_attributes = {
                "service.name": self.config.service_name,
                "service.version": self.config.service_version,
                **self.config.extra_resource_attributes,
            }
            tracer_provider = provider.configure_span_export(
                endpoint=endpoint,
                project_name=project_name,
                use_batch_export=use_batch_export,
                batch_config=self.config.batch_config,
                resource_attributes=resource_attributes,
                raise_on_export_failure=force_sync_export,
            )

            if not force_sync_export:
                self._provider_leases[tracer_provider] = 0
                # Append through the SDK: backend convenience providers can
                # replace their existing exporter when add_span_processor runs.
                TracerProvider.add_span_processor(
                    tracer_provider, _ProviderSpanLease(self, tracer_provider)
                )

            mode = "BATCH" if use_batch_export else "SYNC"
            logger.info(
                f"Created {mode} tracer provider: {project_name} (endpoint={endpoint})"
            )
            return tracer_provider

        except Exception as e:
            logger.error(f"Failed to create tracer provider for {project_key}: {e}")
            raise

    def _cached_tracer(self, cache_key: str) -> Optional[Tracer]:
        """Return the cached tracer, or None when absent or expired.

        An entry older than ``config.tenant_cache_ttl_seconds`` is dropped
        (together with its provider, once no other tracer references it) so
        the caller rebuilds both. A TTL of 0 or less disables expiry.
        Caller must hold ``self._lock``.
        """
        tracer = self._tenant_tracers.get(cache_key)
        if tracer is None:
            return None
        ttl = self.config.tenant_cache_ttl_seconds
        created = self._tracer_created_at.get(cache_key)
        if ttl > 0 and created is not None and time.monotonic() - created > ttl:
            del self._tenant_tracers[cache_key]
            self._tracer_created_at.pop(cache_key, None)
            self._tracer_provider_keys.pop(cache_key, None)
            self._evict_orphaned_providers()
            logger.debug(f"Expired tracer from cache (TTL): {cache_key}")
            return None
        self._tenant_tracers.pop(cache_key)
        self._tenant_tracers[cache_key] = tracer
        return tracer

    def _evict_old_tracers(self):
        """Evict old tracers (LRU) and any providers no tracer still references.

        Providers are evicted only once no remaining tracer maps to them, so a
        provider shared across one tenant's projects survives until its last
        tracer is gone. Orphaned providers drain in a background worker after
        their in-flight spans end.
        """
        if len(self._tenant_tracers) > self.config.max_cached_tenants:
            items_to_remove = len(self._tenant_tracers) - self.config.max_cached_tenants
            oldest_keys = list(self._tenant_tracers.keys())[:items_to_remove]
            for key in oldest_keys:
                del self._tenant_tracers[key]
                self._tracer_provider_keys.pop(key, None)
                self._tracer_created_at.pop(key, None)
                logger.debug(f"Evicted tracer from cache: {key}")

        self._evict_orphaned_providers()

    def _can_create_provider(self) -> bool:
        """Bound queued drains and their SDK exporter threads during outages."""
        if self._shutdown:
            return False
        if len(self._retired_providers) >= max(1, self.config.max_cached_tenants):
            logger.warning(
                "Telemetry provider retirement capacity reached; "
                "new optional spans are not recorded until exporters drain"
            )
            return False
        return True

    def _evict_orphaned_providers(self):
        """Detach orphaned providers; draining never runs on the caller's thread."""
        still_referenced = set(self._tracer_provider_keys.values())
        with self._retirement_condition:
            for provider_key in list(self._tenant_providers):
                if provider_key in still_referenced:
                    continue
                provider = self._tenant_providers.pop(provider_key)
                self._retired_providers[provider] = provider_key
                self._retirement_deadlines[provider] = (
                    time.monotonic() + self.config.retirement_lease_timeout_seconds
                )
            self._start_retirement_worker()

    def _start_retirement_worker(self):
        if self._retired_providers and self._retirement_thread is None:
            self._retirement_thread = threading.Thread(
                target=self._drain_retired_providers,
                name="cogniverse-telemetry-retirement",
                daemon=True,
            )
            self._retirement_thread.start()
        self._retirement_condition.notify_all()

    def _drain_retired_providers(self):
        """Shut retired providers down once unleased, or once their deadline passes.

        A span that never ends would otherwise hold its provider's retirement
        slot for the life of the process and, at capacity, stop tracer creation
        for every tenant.
        """
        while True:
            with self._retirement_condition:
                if not self._retired_providers:
                    self._retirement_thread = None
                    self._retirement_condition.notify_all()
                    return
                ready = next(
                    (
                        provider
                        for provider in self._retired_providers
                        if not self._provider_leases.get(provider, 0)
                    ),
                    None,
                )
                if ready is None:
                    now = time.monotonic()
                    deadlines = {
                        provider: self._retirement_deadlines.get(provider, now)
                        for provider in self._retired_providers
                    }
                    expired = [
                        provider for provider, due in deadlines.items() if due <= now
                    ]
                    if not expired:
                        self._retirement_condition.wait(min(deadlines.values()) - now)
                        continue
                    ready = expired[0]
                    logger.warning(
                        "Telemetry provider retirement deadline passed with %d "
                        "span(s) still recording; shutting down provider=%s",
                        self._provider_leases.get(ready, 0),
                        self._retired_providers[ready],
                    )
                provider_key = self._retired_providers[ready]
                self._draining_providers.add(ready)
            try:
                ready.shutdown()
            except Exception:
                logger.warning(
                    "Telemetry provider retirement failed: provider=%s",
                    provider_key,
                    exc_info=True,
                )
            finally:
                with self._retirement_condition:
                    self._retired_providers.pop(ready)
                    self._provider_leases.pop(ready, None)
                    self._retirement_deadlines.pop(ready, None)
                    self._draining_providers.discard(ready)
                    self._retirement_condition.notify_all()

    def get_stats(self) -> Dict[str, Any]:
        """Get telemetry manager statistics."""
        with self._lock:
            return {
                "cache_hits": self._cache_hits,
                "cache_misses": self._cache_misses,
                "failed_initializations": self._failed_initializations,
                "cached_tenants": len(self._tenant_providers),
                "cached_tracers": len(self._tenant_tracers),
                "retired_providers": len(self._retired_providers),
                "retirement_workers": int(self._retirement_thread is not None),
                "config": {
                    "enabled": self.config.enabled,
                    "level": self.config.level.value,
                    "environment": self.config.environment,
                },
            }

    def force_flush(self, timeout_millis: int = 10000) -> bool:
        """
        Force flush all spans for all tenants.

        Args:
            timeout_millis: Timeout in milliseconds for flush operation

        Returns:
            True if all flushes succeeded, False otherwise
        """
        all_success = True
        with self._lock:
            for tenant_id, provider in self._tenant_providers.items():
                try:
                    if hasattr(provider, "force_flush"):
                        success = provider.force_flush(timeout_millis=timeout_millis)
                        if not success:
                            logger.warning(f"Force flush failed for tenant {tenant_id}")
                            all_success = False
                        else:
                            logger.info(
                                f"Successfully flushed spans for tenant {tenant_id}"
                            )
                except Exception as e:
                    logger.error(f"Error flushing spans for tenant {tenant_id}: {e}")
                    all_success = False
        return all_success

    def shutdown(self):
        """Stop new spans and wait at most ``SHUTDOWN_DRAIN_TIMEOUT_S`` for
        leased providers; providers still leased then are shut down."""
        with self._retirement_condition:
            self._shutdown = True
            deadline = time.monotonic() + min(
                self.config.retirement_lease_timeout_seconds, SHUTDOWN_DRAIN_TIMEOUT_S
            )
            for key, provider in self._tenant_providers.items():
                self._retired_providers[provider] = key
            for provider in self._retired_providers:
                self._retirement_deadlines[provider] = min(
                    self._retirement_deadlines.get(provider, deadline), deadline
                )
            self._tenant_providers.clear()
            self._tenant_tracers.clear()
            self._tracer_provider_keys.clear()
            self._tracer_created_at.clear()
            self._start_retirement_worker()
            worker = self._retirement_thread
        if worker is not None:
            worker.join(timeout=SHUTDOWN_DRAIN_TIMEOUT_S)
            if worker.is_alive():
                logger.warning(
                    "Telemetry shutdown timed out; %s providers continue draining",
                    len(self._retired_providers),
                )

    @classmethod
    def reset(cls) -> None:
        """
        Reset singleton instance - FOR TESTS ONLY.

        Shuts down all tracer providers, clears the class singleton, and clears
        the module-global that ``get_telemetry_manager`` short-circuits on, so a
        subsequent ``get_telemetry_manager()`` rebuilds a fresh, live instance
        instead of handing back the shut-down one.
        """
        if cls._instance is not None:
            try:
                cls._instance.shutdown()
                cls._instance._project_configs.clear()
            except Exception as e:
                logger.warning(f"Error during reset: {e}")
            finally:
                cls._instance = None
                logger.info("TelemetryManager singleton reset")

        global _telemetry_manager
        with _telemetry_manager_lock:
            _telemetry_manager = None


class NoOpSpan:
    """No-op span for graceful degradation."""

    def set_attribute(self, key: str, value: Any):
        pass

    def add_event(self, name: str, attributes: Optional[Dict[str, Any]] = None):
        pass

    def set_status(self, status):
        pass

    def record_exception(self, exception: Exception):
        pass

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        pass


# Global singleton instance
_telemetry_manager: Optional[TelemetryManager] = None
# A module lock for the process-global first-touch, distinct from the class
# lock (which __new__/__init__ acquire) so building the singleton under this
# lock cannot deadlock against it.
_telemetry_manager_lock = threading.Lock()
_endpoint_overrides: Dict[str, Optional[str]] = {
    "otlp_endpoint": None,
    "http_endpoint": None,
}


def _apply_otlp_endpoint_override(
    mgr: TelemetryManager, otlp_endpoint: Optional[str]
) -> None:
    if otlp_endpoint is None or otlp_endpoint == mgr.config.otlp_endpoint:
        return
    mgr.config.otlp_endpoint = otlp_endpoint
    mgr._tenant_providers.clear()
    mgr._tenant_tracers.clear()
    mgr._tracer_provider_keys.clear()


def _apply_http_endpoint_override(
    mgr: TelemetryManager, http_endpoint: Optional[str]
) -> None:
    if http_endpoint is not None:
        mgr.config.provider_config["http_endpoint"] = http_endpoint


def configure_telemetry_endpoints(
    *, otlp_endpoint: Optional[str], http_endpoint: Optional[str]
) -> None:
    """Record the endpoints a deployment names for this process.

    For entrypoints that must not build the manager eagerly: the endpoints are
    applied to the singleton when it is built, and to one already built. An
    endpoint given as ``None`` leaves the stored telemetry config's value.
    """
    with _telemetry_manager_lock:
        _endpoint_overrides["otlp_endpoint"] = otlp_endpoint
        _endpoint_overrides["http_endpoint"] = http_endpoint
        if _telemetry_manager is not None:
            _apply_otlp_endpoint_override(_telemetry_manager, otlp_endpoint)
            _apply_http_endpoint_override(_telemetry_manager, http_endpoint)


def get_telemetry_manager(
    config_manager=None, *, otlp_endpoint: Optional[str] = None
) -> TelemetryManager:
    """
    Get the global telemetry manager singleton.

    On first call, loads telemetry config from ConfigManager under
    ``SYSTEM_TENANT_ID`` — telemetry config is cluster-wide (OTLP
    endpoint, batch/export settings). Per-request tenant scoping
    happens inside ``TelemetryManager.span(tenant_id=...)``, not here.

    Args:
        config_manager: Optional ConfigManager to load config from.
            If None on first call, creates one via create_default_config_manager().
        otlp_endpoint: Optional runtime override injected by the entrypoint.
    """
    from cogniverse_foundation.common.tenant_utils import SYSTEM_TENANT_ID

    global _telemetry_manager
    if _telemetry_manager is None:
        with _telemetry_manager_lock:
            if _telemetry_manager is None:
                if config_manager is None:
                    from cogniverse_foundation.config.utils import (
                        create_default_config_manager,
                    )

                    config_manager = create_default_config_manager()
                config = config_manager.get_telemetry_config(SYSTEM_TENANT_ID)
                mgr = TelemetryManager(config)
                _apply_otlp_endpoint_override(mgr, _endpoint_overrides["otlp_endpoint"])
                _apply_http_endpoint_override(mgr, _endpoint_overrides["http_endpoint"])
                _apply_otlp_endpoint_override(mgr, otlp_endpoint)
                # Publish only after fully built + configured so a concurrent
                # reader never sees a half-initialized singleton.
                _telemetry_manager = mgr
    elif otlp_endpoint is not None:
        with _telemetry_manager_lock:
            if _telemetry_manager is not None:
                _apply_otlp_endpoint_override(_telemetry_manager, otlp_endpoint)
    return _telemetry_manager
