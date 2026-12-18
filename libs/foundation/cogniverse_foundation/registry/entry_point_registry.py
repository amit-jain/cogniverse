"""Generic plugin registry over ``importlib.metadata`` entry points.

Subclasses declare:

- ``_entry_point_group`` — the entry-point group string under which
  installed packages register implementations (e.g.
  ``"cogniverse.telemetry.providers"``).
- ``_label`` — singular human-readable noun used in log / error
  messages (e.g. ``"telemetry provider"``).

Subclasses may also set ``_tenant_scoped = True`` to opt into the
``initialize()``-style lifecycle: instances are constructed with
``klass()`` then handed the merged ``{**config, tenant_id}`` dict via
``instance.initialize(...)``, and the per-instance cache is keyed by
``(name, tenant_id)``.  The default (``_tenant_scoped = False``) uses
direct ``klass(**config)`` construction and a cache key derived from
``config['backend_url']`` + ``config['backend_port']`` — the shape the
existing workflow- and adapter-store plugins already used.

Conflict detection is always on: if two installed packages register the
same entry-point name, :meth:`EntryPointRegistry.discover` raises
``ValueError`` rather than silently picking one. This matches the
behavior the evaluation and telemetry registries already had — the
workflow- and adapter-store registries silently ignored conflicts,
which would hide a genuine misconfiguration.
"""

from __future__ import annotations

import importlib.metadata
import logging
import threading
import time
from typing import Any, ClassVar, Dict, Generic, List, Optional, Tuple, Type, TypeVar

from cogniverse_foundation.caching import TenantLRUCache

logger = logging.getLogger(__name__)

T = TypeVar("T")

_DEFAULT_TENANT_CACHE_CAPACITY = 16
_CONFIGURED_TENANT_CACHE_CAPACITY: Optional[int] = None

# LRU capacity eviction can drop an instance that a concurrent request still
# holds (``get()`` returned it and the caller is mid-await). Closing its
# sockets/sessions then is a use-after-close. So a capacity-evicted instance is
# queued, and one daemon closer thread closes it once this grace window has
# passed — by which time any realistic request has released it. (A finalizer
# cannot trigger the close on last-reference-drop: calling the instance's own
# close() requires holding the instance, which would keep it alive.)
_EVICTED_CLOSE_GRACE_S = 60.0
_pending_close: "List[Tuple[float, str, Any]]" = []
_pending_close_lock = threading.Lock()
_pending_close_changed = threading.Condition(_pending_close_lock)
_CLOSER_THREAD_NAME = "entry-point-evicted-closer"
_closer_thread: Optional[threading.Thread] = None
# Reentrant: loading one registry's plugin can import a module that runs
# another registry's discovery on the same thread.
_discover_lock = threading.RLock()


def _close_instance_now(key: str, instance: Any) -> None:
    """Call ``close()`` or ``shutdown()`` on a plugin instance immediately.

    Used for instances with no other holder (a cold-start loser) and for
    teardown flushes — where an in-flight hold is impossible.
    """
    for method in ("close", "shutdown"):
        closer = getattr(instance, method, None)
        if callable(closer):
            try:
                closer()
            except Exception as exc:
                logger.debug("Plugin %s.%s() failed: %s", key, method, exc)
            return


def _flush_pending_close() -> None:
    """Close every queued instance now (teardown: clear_cache / reset)."""
    with _pending_close_lock:
        pending = list(_pending_close)
        _pending_close.clear()
    for _evicted_at, key, instance in pending:
        _close_instance_now(key, instance)


def _tenant_cache_capacity() -> int:
    try:
        configured_capacity = _CONFIGURED_TENANT_CACHE_CAPACITY
        if configured_capacity is not None:
            return max(1, int(configured_capacity))
        return _DEFAULT_TENANT_CACHE_CAPACITY
    except (TypeError, ValueError):
        return _DEFAULT_TENANT_CACHE_CAPACITY


def _reconfigure_entry_point_cache(cls, capacity: int) -> None:
    cls._instances = TenantLRUCache(  # type: ignore[attr-defined]
        capacity=capacity,
        on_evict=_on_instance_evicted,
    )
    for subclass in cls.__subclasses__():
        _reconfigure_entry_point_cache(subclass, capacity)


def configure_tenant_cache_capacity(capacity: int) -> None:
    """Set the tenant cache capacity used for entry-point registries."""
    global _CONFIGURED_TENANT_CACHE_CAPACITY
    _CONFIGURED_TENANT_CACHE_CAPACITY = capacity
    _reconfigure_entry_point_cache(EntryPointRegistry, _tenant_cache_capacity())


def _close_evicted_after_grace() -> None:
    """Closer thread body: close each queued instance, oldest first, once it
    has been queued for the grace window."""
    while True:
        with _pending_close_changed:
            while not _pending_close:
                _pending_close_changed.wait()
            remaining = _EVICTED_CLOSE_GRACE_S - (
                time.monotonic() - _pending_close[0][0]
            )
            if remaining > 0:
                _pending_close_changed.wait(remaining)
                continue
            _evicted_at, key, instance = _pending_close.pop(0)
        _close_instance_now(key, instance)


def _on_instance_evicted(key: str, instance: Any) -> None:
    """Queue an LRU-capacity-evicted plugin instance for a deferred close.

    Phoenix / OTLP / Vespa-store plugins hold sockets, HTTP clients, and
    pyvespa app handles; closing them on eviction keeps the transport pool
    from leaking one socket per tenant. A capacity-evicted instance may still
    be held by an in-flight request, so the closer thread (started on the
    first eviction, one per process) closes it after the grace window.
    """
    global _closer_thread
    with _pending_close_changed:
        _pending_close.append((time.monotonic(), key, instance))
        if _closer_thread is None or not _closer_thread.is_alive():
            _closer_thread = threading.Thread(
                target=_close_evicted_after_grace,
                name=_CLOSER_THREAD_NAME,
                daemon=True,
            )
            _closer_thread.start()
        _pending_close_changed.notify()


class EntryPointRegistry(Generic[T]):
    """Base class for entry-point plugin registries.

    See module docstring for the contract subclasses must satisfy.
    """

    _entry_point_group: ClassVar[str]
    _label: ClassVar[str]
    _tenant_scoped: ClassVar[bool] = False

    _instance: ClassVar[Optional["EntryPointRegistry"]] = None
    _registry_classes: ClassVar[Dict[str, Type[Any]]] = {}
    _instances: ClassVar[TenantLRUCache[Any]] = TenantLRUCache(
        capacity=_tenant_cache_capacity(),
        on_evict=_on_instance_evicted,
    )
    _entry_points_loaded: ClassVar[bool] = False

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        if not getattr(cls, "_entry_point_group", None):
            raise TypeError(
                f"{cls.__name__} must declare class var "
                "``_entry_point_group`` (e.g. "
                '``_entry_point_group = "cogniverse.<group>.<sub>"``).'
            )
        if not getattr(cls, "_label", None):
            raise TypeError(
                f"{cls.__name__} must declare class var ``_label`` "
                '(singular noun used in diagnostics, e.g. "telemetry provider").'
            )
        cls._registry_classes = {}
        cls._instances = TenantLRUCache(
            capacity=_tenant_cache_capacity(),
            on_evict=_on_instance_evicted,
        )
        cls._entry_points_loaded = False
        cls._instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    @classmethod
    def discover(cls) -> None:
        """Scan installed packages for entry-point registrations.

        Raises ``ValueError`` if two installed packages register a
        plugin under the same name — that's a genuine misconfiguration
        the operator needs to resolve by uninstalling one package.
        """
        if cls._entry_points_loaded:
            return
        # Single flight: a second pass over the entry points would meet the
        # names the first pass registered and report them as conflicts.
        with _discover_lock:
            if cls._entry_points_loaded:
                return
            cls._discover_locked()

    @classmethod
    def _discover_locked(cls) -> None:
        logger.info("Discovering %ss via entry points...", cls._label)

        try:
            entry_points = importlib.metadata.entry_points(group=cls._entry_point_group)
        except TypeError:
            entry_points = importlib.metadata.entry_points().get(
                cls._entry_point_group, []
            )

        for entry_point in entry_points:
            name = entry_point.name
            if name in cls._registry_classes:
                existing_module = cls._registry_classes[name].__module__
                new_module = entry_point.value.split(":")[0]
                if existing_module != new_module:
                    raise ValueError(
                        f"Conflict: {cls._label} '{name}' registered by "
                        f"multiple packages:\n"
                        f"  - {existing_module}\n"
                        f"  - {new_module}\n"
                        "Only one can be installed. Uninstall one package."
                    )
                logger.debug(
                    "%s '%s' already registered; skipping duplicate entry point",
                    cls._label.title(),
                    name,
                )
                continue

            try:
                klass = entry_point.load()
                cls._registry_classes[name] = klass
                logger.info(
                    "Discovered %s: %s (%s)",
                    cls._label,
                    name,
                    entry_point.value,
                )
            except Exception as exc:
                logger.error("Failed to load %s '%s': %s", cls._label, name, exc)

        cls._entry_points_loaded = True

        if not cls._registry_classes:
            logger.warning("No %ss discovered.", cls._label)
        else:
            logger.info(
                "%ss available: %s",
                cls._label.title(),
                list(cls._registry_classes.keys()),
            )

    @classmethod
    def register(cls, name: str, klass: Type[T]) -> None:
        """Manually register a plugin class (bypasses entry-point discovery)."""
        cls._registry_classes[name] = klass
        logger.info("Registered %s: %s", cls._label, name)

    @classmethod
    def list_available(cls) -> List[str]:
        """Names of all discovered + manually-registered plugins."""
        if not cls._entry_points_loaded:
            cls.discover()
        return list(cls._registry_classes.keys())

    @classmethod
    def plugin_class(cls, name: str) -> Type[T]:
        """The class registered under ``name``.

        Raises:
            ValueError: no plugin is registered under ``name``; the message
                names the available ones.
        """
        if not cls._entry_points_loaded:
            cls.discover()
        if name not in cls._registry_classes:
            available = list(cls._registry_classes.keys())
            raise ValueError(
                f"{cls._label.title()} '{name}' not found. "
                f"Available: {available or 'none'}"
            )
        return cls._registry_classes[name]

    @classmethod
    def is_available(cls, name: str) -> bool:
        """Whether a plugin with this name is registered."""
        if not cls._entry_points_loaded:
            cls.discover()
        return name in cls._registry_classes

    @classmethod
    def clear_cache(cls) -> None:
        """Evict all cached plugin instances (triggers close/shutdown).

        Teardown closes immediately — nothing is mid-request — so the deferred
        queue the eviction enqueues is flushed right away.
        """
        cls._instances.clear()
        _flush_pending_close()
        logger.info("Cleared %s cache", cls._label)

    @classmethod
    def reset(cls) -> None:
        """Restore the registry to its pristine state — for tests only."""
        cls._registry_classes.clear()
        cls._instances.clear()
        _flush_pending_close()
        cls._entry_points_loaded = False
        cls._instance = None

    @classmethod
    def get(
        cls,
        name: Optional[str] = None,
        config: Optional[Dict[str, Any]] = None,
        tenant_id: Optional[str] = None,
    ) -> T:
        """Return a (possibly cached) plugin instance.

        ``name=None`` selects the first discovered plugin — the
        "fallback" mode used when only one provider is installed.
        ``tenant_id`` is required when ``_tenant_scoped`` is True.
        """
        if cls._tenant_scoped:
            from cogniverse_foundation.common.tenant_utils import require_tenant_id

            source = f"get_{cls._label}".replace(" ", "_")
            tenant_id = require_tenant_id(tenant_id, source=source)

        if not cls._entry_points_loaded:
            cls.discover()

        if name is None:
            if not cls._registry_classes:
                raise ValueError(
                    f"No {cls._label}s installed. Install a provider package."
                )
            name = next(iter(cls._registry_classes))
            logger.info("No %s specified, using first available: %s", cls._label, name)

        klass = cls.plugin_class(name)

        cache_key = cls._cache_key(name, config or {}, tenant_id)
        cached = cls._instances.get(cache_key)
        if cached is not None:
            logger.debug("Returning cached %s: %s", cls._label, cache_key)
            return cached

        instance = cls._create_instance(klass, config or {}, tenant_id)
        # Atomically resolve concurrent cold-starts to one shared instance. A
        # plain set() would displace-and-close an instance another thread is
        # already holding (use-after-close on the store's HTTP/Vespa session);
        # set_if_absent keeps the winner and hands us the loser to release.
        winner = cls._instances.set_if_absent(cache_key, instance)
        if winner is not instance:
            # We built the loser; nobody else holds it, so close it now.
            _close_instance_now(cache_key, instance)
            return winner
        logger.info("Created %s: %s", cls._label, cache_key)
        return instance

    @classmethod
    def _cache_key(
        cls,
        name: str,
        config: Dict[str, Any],
        tenant_id: Optional[str],
    ) -> str:
        """Cache key for one plugin instance.

        Tenant-scoped registries key by ``(name, tenant_id)`` — one
        instance per tenant for isolation. Config-scoped registries key
        by ``(name, backend_url, backend_port)`` so two callers asking
        for the same backend connection reuse one underlying client.
        """
        if cls._tenant_scoped:
            return f"{name}_{tenant_id}"
        return (
            f"{name}_{config.get('backend_url', '')}_{config.get('backend_port', '')}"
        )

    @classmethod
    def _create_instance(
        cls,
        klass: Type[T],
        config: Dict[str, Any],
        tenant_id: Optional[str],
    ) -> T:
        """Construct one plugin instance from its registered class.

        Tenant-scoped plugins follow the lifecycle pattern: ``klass()``
        then ``.initialize(merged_config)``. Config-scoped plugins are
        constructed directly with ``klass(**config)`` so config keys
        flow through as constructor kwargs.
        """
        if cls._tenant_scoped:
            instance = klass()
            full_config = dict(config)
            full_config["tenant_id"] = tenant_id
            instance.initialize(full_config)
            return instance
        return klass(**config) if config else klass()
