"""
Adapter Loader for Agents

Resolves a tenant's active fine-tuned adapter from the adapter registry and
applies it to an agent's LM.
"""

import asyncio
import concurrent.futures
import logging
import threading
import time
from contextlib import nullcontext
from typing import Any, Callable, ContextManager, Dict, Optional, Tuple

logger = logging.getLogger(__name__)

ACTIVE_ADAPTER_TTL_S = 60.0


class AdapterLookupError(RuntimeError):
    """The adapter registry could not say which adapter is active."""


def _default_registry() -> Any:
    from cogniverse_core.adapters import AdapterRegistry

    return AdapterRegistry()


class _Flight:
    """One registry read in progress; ``future`` settles with its outcome."""

    def __init__(self) -> None:
        self.future: concurrent.futures.Future = concurrent.futures.Future()


class ActiveAdapterResolver:
    """The active adapter per ``(tenant, agent_type)``.

    An answer, including "no active adapter" (``None``), is kept for
    ``ttl_s``. Concurrent lookups of a key with no fresh answer share one
    registry read, which runs on a worker thread; async callers sharing it
    wait on the event loop, so only the read holds a thread. A failed read
    raises ``AdapterLookupError`` for every caller sharing it and is not
    kept. The registry is built once, on first lookup.
    """

    def __init__(
        self,
        registry_factory: Callable[[], Any] = _default_registry,
        ttl_s: float = ACTIVE_ADAPTER_TTL_S,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._registry_factory = registry_factory
        self._ttl_s = ttl_s
        self._clock = clock
        self._registry: Any = None
        self._registry_lock = threading.Lock()
        self._lock = threading.Lock()
        self._answers: Dict[Tuple[str, str], Tuple[float, Any]] = {}
        self._flights: Dict[Tuple[str, str], _Flight] = {}

    def _registry_instance(self) -> Any:
        with self._registry_lock:
            if self._registry is None:
                self._registry = self._registry_factory()
            return self._registry

    def _claim(self, key: Tuple[str, str]) -> Tuple[Any, Optional[_Flight], bool]:
        """``(answer, None, False)`` for a fresh key; otherwise the key's read
        in flight and whether this caller started it and must run it."""
        with self._lock:
            answer = self._answers.get(key)
            if answer is not None and answer[0] > self._clock():
                return answer[1], None, False
            flight = self._flights.get(key)
            if flight is not None:
                return None, flight, False
            flight = self._flights[key] = _Flight()
            return None, flight, True

    def _read(self, key: Tuple[str, str], flight: _Flight) -> Any:
        """Read the registry for ``key`` and settle ``flight`` with the outcome."""
        tenant_id, agent_type = key
        try:
            adapter = self._registry_instance().get_active_adapter(
                tenant_id, agent_type
            )
        except BaseException as exc:
            error = AdapterLookupError(
                f"adapter registry lookup failed for tenant {tenant_id!r}, "
                f"agent type {agent_type!r}: {exc!r}"
            )
            error.__cause__ = exc
            with self._lock:
                del self._flights[key]
            flight.future.set_exception(error)
            if isinstance(exc, Exception):
                raise error from exc
            raise
        now = self._clock()
        with self._lock:
            for stale in [k for k, (exp, _) in self._answers.items() if exp <= now]:
                del self._answers[stale]
            self._answers[key] = (now + self._ttl_s, adapter)
            del self._flights[key]
        flight.future.set_result(adapter)
        return adapter

    def resolve(self, tenant_id: str, agent_type: str) -> Any:
        """Blocking lookup; for worker threads only."""
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            pass
        else:
            raise RuntimeError(
                f"active-adapter lookup for tenant {tenant_id!r}, agent type "
                f"{agent_type!r} called on an event loop thread; await "
                "resolve_async instead"
            )
        key = (tenant_id, agent_type)
        adapter, flight, leads = self._claim(key)
        if flight is None:
            return adapter
        if leads:
            return self._read(key, flight)
        return flight.future.result()

    async def resolve_async(self, tenant_id: str, agent_type: str) -> Any:
        """A fresh answer without leaving the loop; otherwise the key's one
        read on a worker thread, awaited on the loop by every other caller."""
        key = (tenant_id, agent_type)
        adapter, flight, leads = self._claim(key)
        if flight is None:
            return adapter
        if leads:
            return await asyncio.to_thread(self._read, key, flight)
        return await asyncio.wrap_future(flight.future)


_RESOLVER = ActiveAdapterResolver()


def active_adapter_resolver() -> ActiveAdapterResolver:
    """The process's active-adapter resolver."""
    return _RESOLVER


def get_active_adapter_path(
    tenant_id: str,
    agent_type: str,
    adapter_cache_dir: str,
) -> Optional[str]:
    """
    Get the active adapter's local path for a tenant and agent type.

    Resolves the adapter's effective URI through ``resolve_adapter_path``: a
    local ``file://`` adapter yields its path directly, while a cloud-backed
    adapter (``s3://`` / ``modal://``) is downloaded under ``adapter_cache_dir``.
    Returning ``adapter.adapter_path`` verbatim only ever worked for locally
    trained adapters — cloud URIs need this resolution step.

    Args:
        tenant_id: Tenant identifier
        agent_type: Agent type (routing, profile_selection, entity_extraction)
        adapter_cache_dir: Directory cloud-backed adapters download into —
            source it from ``SystemConfig.adapter_cache_dir``. Required even for
            local adapters so the call signature is uniform.

    Returns:
        Local filesystem path to the active adapter, or None if none is active

    Raises:
        AdapterLookupError: The registry could not be read.

    Example:
        >>> cache_dir = config_manager.get_system_config().adapter_cache_dir
        >>> adapter_path = get_active_adapter_path("tenant1", "routing", cache_dir)
        >>> if adapter_path:
        ...     model.load_adapter(adapter_path)
    """
    adapter = active_adapter_resolver().resolve(tenant_id, agent_type)
    if not adapter:
        logger.debug(f"No active adapter for {tenant_id}/{agent_type}")
        return None

    try:
        from cogniverse_core.adapters import resolve_adapter_path

        logger.info(
            f"Found active adapter for {tenant_id}/{agent_type}: "
            f"{adapter.name} v{adapter.version}"
        )
        return resolve_adapter_path(adapter.get_effective_uri(), adapter_cache_dir)
    except Exception as e:  # noqa: BLE001 — download/resolution failed, degrade
        logger.warning(f"Failed to resolve adapter path for {adapter.name}: {e}")
        return None


async def adapter_lm_context(
    tenant_id: str, agent_type: str, config_manager=None
) -> ContextManager[Any]:
    """A ``dspy.context`` binding the tenant's active adapter LM for
    ``agent_type``, or a ``nullcontext`` when no adapter is active.

    For agents whose DSPy call runs on the shared global LM (not a per-agent
    one), this is the seam that applies a tenant's fine-tuning: the active
    adapter's registry ``name`` becomes the LM model (vLLM serves the LoRA by
    name), built from the tenant's own LM endpoint. The lookup and the LM
    build run off the event loop. An endpoint-resolution failure degrades to
    the base model.

    Args:
        tenant_id: Tenant whose active adapter applies.
        agent_type: Adapter agent type (e.g. ``profile_selection``).
        config_manager: ConfigManager for resolving the tenant LM endpoint —
            pass the dispatcher-injected manager when available. When None,
            the process-default manager is resolved so the standalone-agent
            path still binds the adapter instead of silently degrading.

    Raises:
        AdapterLookupError: The registry could not be read.
    """
    adapter = await active_adapter_resolver().resolve_async(tenant_id, agent_type)
    if not adapter:
        return nullcontext()
    return await asyncio.to_thread(
        _adapter_lm, tenant_id, agent_type, adapter, config_manager
    )


def _adapter_lm(
    tenant_id: str, agent_type: str, adapter: Any, config_manager
) -> ContextManager[Any]:
    try:
        import dataclasses

        import dspy

        from cogniverse_foundation.config.llm_factory import create_dspy_lm
        from cogniverse_foundation.config.utils import (
            create_default_config_manager,
            get_config,
        )
        from cogniverse_foundation.dspy.model_format import ensure_provider_prefix

        if config_manager is None:
            config_manager = create_default_config_manager()
        system_config = get_config(tenant_id=tenant_id, config_manager=config_manager)
        primary = system_config.get_llm_config().primary
        endpoint = dataclasses.replace(
            primary, model=ensure_provider_prefix(adapter.name)
        )
        return dspy.context(lm=create_dspy_lm(endpoint))
    except Exception as exc:  # noqa: BLE001 — degrade to the base model
        logger.warning(
            "failed to build adapter LM for %s/%s (%s): %r — base model",
            tenant_id,
            agent_type,
            adapter.name,
            exc,
        )
        return nullcontext()


def get_adapter_metadata(
    tenant_id: str,
    agent_type: str,
) -> Optional[dict]:
    """
    Get full metadata for the active adapter.

    Args:
        tenant_id: Tenant identifier
        agent_type: Agent type

    Returns:
        Dict with adapter metadata, or None if no active adapter

    Raises:
        AdapterLookupError: The registry could not be read.

    Example:
        >>> metadata = get_adapter_metadata("tenant1", "routing")
        >>> if metadata:
        ...     print(f"Using adapter: {metadata['name']} v{metadata['version']}")
        ...     print(f"Trained with: {metadata['training_method']}")
    """
    adapter = active_adapter_resolver().resolve(tenant_id, agent_type)
    if not adapter:
        return None

    return {
        "adapter_id": adapter.adapter_id,
        "name": adapter.name,
        "version": adapter.version,
        "base_model": adapter.base_model,
        "training_method": adapter.training_method,
        "adapter_path": adapter.adapter_path,
        "metrics": adapter.metrics,
    }


class AdapterAwareMixin:
    """
    Mixin for agents that can use fine-tuned adapters.

    Provides adapter loading capability that integrates with the registry.

    Example:
        >>> class MyAgent(A2AAgent, AdapterAwareMixin):
        ...     def __init__(self, deps):
        ...         super().__init__(...)
        ...         self.tenant_id = deps.tenant_id
        ...         # Try to load adapter during initialization
        ...         adapter_path = self.load_adapter_if_available("my_agent_type")
        ...         if adapter_path:
        ...             self._apply_adapter(adapter_path)
    """

    def load_adapter_if_available(
        self, agent_type: str, adapter_cache_dir: str
    ) -> Optional[str]:
        """
        Load active adapter from registry if available.

        Args:
            agent_type: Agent type to look up
            adapter_cache_dir: Directory cloud-backed adapters download into
                (``SystemConfig.adapter_cache_dir``)

        Returns:
            Adapter path if found, None otherwise
        """
        tenant_id = getattr(self, "tenant_id", None)
        if not tenant_id:
            logger.debug("No tenant_id available, skipping adapter lookup")
            return None

        return get_active_adapter_path(tenant_id, agent_type, adapter_cache_dir)

    def get_adapter_info(self, agent_type: str) -> Optional[dict]:
        """
        Get metadata for the active adapter.

        Args:
            agent_type: Agent type to look up

        Returns:
            Adapter metadata dict if found, None otherwise
        """
        tenant_id = getattr(self, "tenant_id", None)
        if not tenant_id:
            return None

        return get_adapter_metadata(tenant_id, agent_type)
