"""
Configuration utilities for accessing ConfigManager with dict-like interface.
Provides get_config() helper that wraps ConfigManager for convenient access.
"""

import copy
import json
import logging
import os
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional

from cogniverse_foundation.config.manager import ConfigManager
from cogniverse_foundation.config.unified_config import (
    BackendConfig,
    BackendProfileConfig,
    LLMConfig,
    SemanticRouterConfig,
)

logger = logging.getLogger(__name__)

# Parsed config.json shared across ConfigUtils instances, keyed (path, mtime).
_JSON_CONFIG_CACHE: dict = {}
_JSON_CONFIG_CACHE_LOCK = threading.Lock()

# Profile keys that are cluster infrastructure (service endpoints), not tenant
# data. These always resolve from the system config so a change in config.json
# reaches every tenant instead of being pinned to whatever endpoint was seeded
# into each tenant's stored profile at deploy time.
_SYSTEM_AUTHORITATIVE_KEYS = frozenset({"vlm_endpoint"})


def merge_tenant_profile(system: dict, tenant: dict) -> dict:
    """Deep-merge a tenant profile over the system base. Non-empty tenant
    values win and nested dicts merge recursively, EXCEPT system-authoritative
    infra keys, which always take the system value so config.json stays the
    single source of truth for service endpoints."""
    result = dict(system)
    for key, value in tenant.items():
        if key in _SYSTEM_AUTHORITATIVE_KEYS:
            continue
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = merge_tenant_profile(result[key], value)
        elif value or key not in result:
            result[key] = value
    return result


class ConfigUtils:
    """
    Config utility wrapper that provides dict-like access to ConfigManager.

    Provides convenient .get() interface while using ConfigManager backend.
    """

    def __init__(self, tenant_id: str, config_manager: ConfigManager):
        """
        Initialize ConfigUtils.

        Args:
            tenant_id: Tenant identifier
            config_manager: ConfigManager instance (REQUIRED)
        """
        if config_manager is None:
            raise ValueError(
                "config_manager is required for ConfigUtils initialization"
            )
        self.tenant_id = tenant_id
        self._config_manager = config_manager
        self._system_config = None
        self._routing_config = None
        self._telemetry_config = None
        self._backend_config = None  # Merged backend config (system + tenant)
        self._json_config = None  # Cache for JSON config (auto-discovered)

    @property
    def config_manager(self) -> ConfigManager:
        """The manager this config reads through, for callers that need the
        store itself (the router tier is a stored tenant attribute)."""
        return self._config_manager

    def _ensure_system_config(self):
        """Lazy load system config (global, not per-tenant)"""
        if self._system_config is None:
            self._system_config = self._config_manager.get_system_config()

    def _ensure_routing_config(self):
        """Lazy load routing config"""
        if self._routing_config is None:
            self._routing_config = self._config_manager.get_routing_config(
                self.tenant_id
            )

    def _ensure_telemetry_config(self):
        """Lazy load telemetry config"""
        if self._telemetry_config is None:
            self._telemetry_config = self._config_manager.get_telemetry_config(
                self.tenant_id
            )

    @staticmethod
    def _discover_config_file() -> Optional[Path]:
        """
        Auto-discover config.json from standard locations.

        Search order:
        1. COGNIVERSE_CONFIG env var (if set)
        2. configs/config.json (from current directory)
        3. ../configs/config.json (one level up)
        4. ../../configs/config.json (two levels up)

        Returns:
            Path to config.json if found, None otherwise
        """
        # Check the COGNIVERSE_CONFIG env var first
        env_path = os.environ.get("COGNIVERSE_CONFIG")
        if env_path:
            path = Path(env_path)
            if path.exists():
                logger.debug(f"Found config via COGNIVERSE_CONFIG: {path}")
                return path

        # Check standard locations
        search_paths = [
            Path("configs/config.json"),
            Path("../configs/config.json"),
            Path("../../configs/config.json"),
        ]

        for path in search_paths:
            if path.exists():
                logger.debug(f"Found config at: {path.resolve()}")
                return path.resolve()

        return None

    def _load_json_config(self):
        """Load config from auto-discovered JSON file.

        Parsed content is shared across ConfigUtils instances via a
        module-level cache keyed by (path, mtime) — ``get_config`` builds a
        fresh ConfigUtils per call, so without this every request re-read
        and re-parsed the same file; the mtime key keeps edits visible. File
        access and JSON errors propagate so callers cannot mistake invalid
        deployment configuration for an empty configuration.
        """
        if self._json_config is not None:
            return  # Already loaded

        config_path = self._discover_config_file()
        if not config_path:
            logger.warning("No config.json found in standard locations")
            self._json_config = {}
            return

        cache_key = (str(config_path), os.path.getmtime(config_path))
        with _JSON_CONFIG_CACHE_LOCK:
            cached = _JSON_CONFIG_CACHE.get(cache_key)
            if cached is None:
                with open(config_path, "r") as f:
                    try:
                        cached = json.load(f)
                    except json.JSONDecodeError as exc:
                        raise json.JSONDecodeError(
                            f"{config_path}: {exc.msg}",
                            exc.doc,
                            exc.pos,
                        ) from exc
                _JSON_CONFIG_CACHE.clear()  # one live file; drop stale mtimes
                _JSON_CONFIG_CACHE[cache_key] = cached
                logger.debug(f"Loaded system config from {config_path}")
        self._json_config = copy.deepcopy(cached)

    def _system_tenant_backend(self) -> BackendConfig:
        """Backend configuration stored under the system tenant.

        Empty for the system tenant itself, whose own config is already the tenant
        side of the merge.
        """
        from cogniverse_foundation.common.tenant_utils import SYSTEM_TENANT_ID

        if self.tenant_id == SYSTEM_TENANT_ID:
            return BackendConfig(tenant_id=SYSTEM_TENANT_ID)
        return self._config_manager.get_backend_config(SYSTEM_TENANT_ID)

    def _ensure_backend_config(self):
        """
        Lazy load and merge backend config.

        Merges:
        1. System base config from config.json (backend section)
        2. Profiles stored under the system tenant (affirmed at startup)
        3. Tenant-specific overrides from ConfigManager

        Result is a merged BackendConfig with system profiles + tenant overrides.
        """
        if self._backend_config is not None:
            return  # Already loaded

        # Load system config from JSON
        self._load_json_config()
        system_backend_data = self._json_config.get("backend", {})

        # Get tenant-specific overrides from ConfigManager
        tenant_backend_config = self._config_manager.get_backend_config(self.tenant_id)

        # Tenant views inherit startup profiles and selections absent from the
        # shipped catalog.
        stored_system_backend = self._system_tenant_backend()
        stored_system_profiles = dict(stored_system_backend.profiles)

        # Merge system base with tenant overrides
        if system_backend_data:
            # Create BackendConfig from system JSON. The record represents
            # the cluster-wide backend base (before tenant overrides merge
            # in), so it's tagged with SYSTEM_TENANT_ID.
            from cogniverse_foundation.common.tenant_utils import SYSTEM_TENANT_ID

            system_backend_data["tenant_id"] = SYSTEM_TENANT_ID
            system_backend_config = BackendConfig.from_dict(system_backend_data)

            # Deep merge tenant overrides into system base
            merged_profiles = dict(
                system_backend_config.profiles
            )  # Start with system profiles
            for profile_name, stored_profile in stored_system_profiles.items():
                merged_profiles.setdefault(profile_name, stored_profile)

            # Merge tenant-specific overrides into system profiles (not replace)
            for profile_name, tenant_profile in tenant_backend_config.profiles.items():
                if profile_name in merged_profiles:
                    # Deep-merge tenant overrides into the system base: non-empty
                    # tenant values win, but infra endpoints stay system-owned so
                    # a config.json change reaches every tenant.
                    merged = merge_tenant_profile(
                        merged_profiles[profile_name].to_dict(),
                        tenant_profile.to_dict(),
                    )
                    merged_profiles[profile_name] = BackendProfileConfig.from_dict(
                        profile_name, merged
                    )
                else:
                    merged_profiles[profile_name] = tenant_profile

            # Create merged config
            self._backend_config = BackendConfig(
                tenant_id=self.tenant_id,
                backend_type=(
                    tenant_backend_config.backend_type
                    or system_backend_config.backend_type
                ),
                url=(
                    tenant_backend_config.url
                    if tenant_backend_config.url != "http://localhost"
                    else system_backend_config.url
                ),
                port=(
                    tenant_backend_config.port
                    if tenant_backend_config.port != 8080
                    else system_backend_config.port
                ),
                profiles=merged_profiles,
                default_profiles={
                    **system_backend_config.default_profiles,
                    **stored_system_backend.default_profiles,
                    **tenant_backend_config.default_profiles,
                },
                metadata={
                    **system_backend_config.metadata,
                    **tenant_backend_config.metadata,
                },
            )
        else:
            # No config.json backend section: the system tenant's stored
            # profiles are the only cluster base there is.
            for profile_name, stored_profile in stored_system_profiles.items():
                tenant_profile = tenant_backend_config.profiles.get(profile_name)
                tenant_backend_config.profiles[profile_name] = (
                    stored_profile
                    if tenant_profile is None
                    else BackendProfileConfig.from_dict(
                        profile_name,
                        merge_tenant_profile(
                            stored_profile.to_dict(), tenant_profile.to_dict()
                        ),
                    )
                )
            tenant_backend_config.default_profiles = {
                **stored_system_backend.default_profiles,
                **tenant_backend_config.default_profiles,
            }
            self._backend_config = tenant_backend_config

        logger.debug(
            f"Merged backend config for tenant '{self.tenant_id}': "
            f"{len(self._backend_config.profiles)} profiles available"
        )

    def backend_profiles(self) -> Dict[str, BackendProfileConfig]:
        """The tenant's profile catalog: the shipped profiles and the system
        tenant's stored ones, with the tenant's stored profiles merged on top.

        Reads only the backend configs, not the routing or telemetry ones
        ``get`` loads with them.
        """
        self._ensure_backend_config()
        return dict(self._backend_config.profiles)

    @property
    def inference_service_urls(self) -> dict[str, str]:
        """Pass-through to ``SystemConfig.inference_service_urls``.

        Search-side encoders (ColPali / ColQwen / EmbeddingGemma 2) need to
        resolve the deployed sidecar URL for the profile's
        ``inference_services.embedding`` setting; without this passthrough
        they fall back to in-process model loading (which then fails when
        the heavy ``colpali_engine`` extras aren't installed in the
        runtime container).
        """
        self._ensure_system_config()
        # Return a copy: this dict is handed to encoders/search; a caller
        # mutating it would otherwise poison the shared cached SystemConfig.
        return dict(getattr(self._system_config, "inference_service_urls", {}) or {})

    def get_llm_config(self) -> LLMConfig:
        """
        Load the centralized LLM configuration from config.json.

        Reads the 'llm_config' section which contains:
        - primary: Global default LLM for all DSPy modules/agents/optimizers
        - teacher: Bootstrap-teacher LLM for DSPy optimization
        - overrides: Per-component partial overrides merged with primary

        Returns:
            LLMConfig instance

        Raises:
            ValueError: If llm_config section is missing from config.json
        """
        self._load_json_config()
        llm_config_data = self._json_config.get("llm_config")
        if llm_config_data is None:
            raise ValueError(
                "Missing 'llm_config' section in config.json. "
                "This section is required for centralized LLM configuration."
            )
        return LLMConfig.from_dict(llm_config_data)

    def get_semantic_router(self) -> SemanticRouterConfig:
        """Return the opt-in LLM router-routing config (global SystemConfig).

        Falls back to a disabled default when the field is absent, so callers
        can apply it unconditionally.
        """
        self._ensure_system_config()
        router = getattr(self._system_config, "semantic_router", None)
        return router if router is not None else SemanticRouterConfig()

    def _primary_llm_field(self, field: str, fallback: Any) -> Any:
        """Resolve an LM field from config.json's ``llm_config.primary`` — the
        complete, chart-rendered config the global runtime LM uses — falling
        back to the per-field system config.

        Agents build their DSPy LM from ``llm_model`` / ``llm_base_url`` /
        ``llm_api_key``. Sourcing these from the system config leaves
        ``base_url`` empty (litellm then silently targets the public OpenAI
        host and 401s); ``llm_config.primary`` carries the model id, in-cluster
        api_base, and no-auth key together.
        """
        try:
            value = getattr(self.get_llm_config().primary, field, None)
        except (ValueError, AttributeError, KeyError):
            value = None
        return value if value else fallback

    def get(self, key: str, default: Any = None) -> Any:
        """
        Get config value by key with dict-like interface.

        Maps config keys to ConfigManager structure.
        """
        self._ensure_system_config()
        self._ensure_routing_config()
        self._ensure_telemetry_config()
        self._ensure_backend_config()

        # Backend config - return merged system + tenant config
        if key == "backend":
            return self._backend_config.to_dict()

        # System config mappings
        system_keys = {
            "summarizer_agent_url": lambda: self._system_config.summarizer_agent_url,
            "detailed_report_agent_url": lambda: (
                self._system_config.summarizer_agent_url
            ),  # Alias
            "orchestrator_agent_port": lambda: 8013,  # OrchestratorAgent default
            "text_analysis_port": lambda: 8005,  # Hardcoded default
            "search_backend": lambda: self._system_config.search_backend,
            "backend_url": lambda: self._system_config.backend_url,
            "backend_port": lambda: self._system_config.backend_port,
            "url": lambda: (
                self._system_config.backend_url
            ),  # Alias for backend dict access
            "port": lambda: (
                self._system_config.backend_port
            ),  # Alias for backend dict access
            # Agent DSPy LM fields resolve from config.json's complete
            # llm_config.primary (model + in-cluster api_base + no-auth key),
            # falling back to the piecemeal system config. The system config's
            # base_url is often empty, which makes litellm target the public
            # OpenAI host and 401.
            "llm_model": lambda: self._primary_llm_field(
                "model", self._system_config.llm_model
            ),
            "local_llm_model": lambda: self._primary_llm_field(
                "model", self._system_config.llm_model
            ),  # Alias
            "base_url": lambda: self._system_config.base_url,
            "llm_base_url": lambda: self._primary_llm_field(
                "api_base", self._system_config.base_url
            ),
            "llm_api_key": lambda: self._primary_llm_field(
                "api_key", self._system_config.llm_api_key
            ),
            "telemetry_url": lambda: self._system_config.telemetry_url,
            "telemetry_collector_endpoint": lambda: (
                self._system_config.telemetry_collector_endpoint
            ),
            "environment": lambda: self._system_config.environment,
        }

        # Routing config mappings
        routing_keys = {
            "routing_mode": lambda: self._routing_config.routing_mode,
        }

        # Telemetry config mappings
        telemetry_keys = {
            "telemetry_enabled": lambda: self._telemetry_config.enabled,
            "telemetry_level": lambda: self._telemetry_config.level,
        }

        # Try system keys first
        if key in system_keys:
            return system_keys[key]()

        # Try routing keys
        if key in routing_keys:
            return routing_keys[key]()

        # Try telemetry keys
        if key in telemetry_keys:
            return telemetry_keys[key]()

        # Check JSON config for other keys
        self._load_json_config()
        if key in self._json_config:
            return self._json_config[key]

        # Return default if not found
        logger.warning(
            f"Config key '{key}' not found in ConfigManager, returning default"
        )
        return default

    def keys(self):
        """Return all available config keys (dict-like interface)"""
        self._ensure_system_config()
        self._ensure_routing_config()
        self._ensure_telemetry_config()
        self._ensure_backend_config()
        self._load_json_config()

        # Collect all available keys
        all_keys = set()

        # Add system keys
        all_keys.update(
            [
                "backend",
                "summarizer_agent_url",
                "detailed_report_agent_url",
                "orchestrator_agent_port",
                "text_analysis_port",
                "search_backend",
                "backend_url",
                "backend_port",
                "url",
                "port",
                "llm_model",
                "local_llm_model",
                "base_url",
                "llm_api_key",
                "telemetry_url",
                "telemetry_collector_endpoint",
                "environment",
            ]
        )

        # Add routing keys
        all_keys.update(["routing_mode"])

        # Add telemetry keys
        all_keys.update(["telemetry_enabled", "telemetry_level"])

        # Add JSON config keys
        all_keys.update(self._json_config.keys())

        return list(all_keys)

    def __contains__(self, key):
        """Support 'in' operator (dict-like interface)"""
        return key in self.keys()

    def __getitem__(self, key):
        """Support [] subscript operator (dict-like interface)"""
        value = self.get(key)
        if value is None and key not in self.keys():
            raise KeyError(key)
        return value

    def get_all(self) -> dict[str, Any]:
        """
        Return all configuration as a dictionary.

        Returns:
            Dict containing all config key-value pairs
        """
        return {key: self.get(key) for key in self.keys()}


def get_config(tenant_id: str, config_manager: ConfigManager) -> ConfigUtils:
    """
    Get config utility wrapper for dict-like access.

    Args:
        tenant_id: Tenant identifier
        config_manager: Optional ConfigManager instance

    Returns:
        ConfigUtils instance that delegates to ConfigManager
    """
    return ConfigUtils(tenant_id, config_manager=config_manager)


def resolve_default_profile(config: Any, modality: str = "video") -> Optional[str]:
    """The tenant's default profile for one modality, in one key order.

    Every surface that picks a profile for a tenant that named none must pick
    the same one. Upload resolved ``backend.default_profiles.<modality>.
    profile`` and then ``active_<modality>_profile``; search and the
    dispatcher resolved only the second. A tenant that set the first while
    the second still named another profile ingested into one corpus and
    queried another — and an empty result from an un-ingested profile is
    indistinguishable from a corpus with no match.

    ``default_profiles`` wins because it is the newer, richer mechanism (it
    also carries the strategy) and is what the synthetic-backend validation
    and the Vespa backend already read.

    Args:
        config: anything with dict-like ``get`` — a ``ConfigUtils`` or a
            plain tenant config mapping.
        modality: ``video``, ``image``, ... — selects both the
            ``default_profiles`` entry and the ``active_<modality>_profile``
            key.

    Returns:
        The profile name, or ``None`` when the tenant configured neither.
    """
    backend = config.get("backend", {})
    if isinstance(backend, dict):
        defaults = backend.get("default_profiles") or {}
        if isinstance(defaults, dict):
            selection = defaults.get(modality) or {}
            if isinstance(selection, dict):
                name = selection.get("profile")
                if isinstance(name, str) and name.strip():
                    return name
    active = config.get(f"active_{modality}_profile")
    if isinstance(active, str) and active.strip():
        return active
    return None


def resolve_default_profiles(config: Any, modality: str) -> List[str]:
    """The tenant's default profile for ``modality`` followed by the profiles
    ``backend.default_profiles.<modality>.beside`` names: content of that type
    is indexed under each, and a search of the type reads each.

    Returns ``[]`` when the tenant has no default for the modality.

    Raises:
        ValueError: ``beside`` is not a list of distinct profile names, or it
            is set with no default profile.
    """
    primary = resolve_default_profile(config, modality)
    backend = config.get("backend", {})
    defaults = (
        backend.get("default_profiles") if isinstance(backend, dict) else {}
    ) or {}
    selection = defaults.get(modality) if isinstance(defaults, dict) else None
    beside = selection.get("beside", []) if isinstance(selection, dict) else []
    key = f"backend.default_profiles.{modality}.beside"
    if not isinstance(beside, list) or not all(
        isinstance(name, str) and name.strip() for name in beside
    ):
        raise ValueError(f"{key} must be a list of profile names, got {beside!r}")
    if beside and primary is None:
        raise ValueError(
            f"{key} names {beside!r} but no default profile is set for them to "
            "sit beside"
        )
    profiles = ([primary] if primary is not None else []) + beside
    if len(set(profiles)) != len(profiles):
        raise ValueError(f"{key} repeats a profile: {profiles!r}")
    return profiles


class RankingUnavailableError(ValueError):
    """A search named, or a profile defaults to, a ranking its schema lacks."""


def rank_profile_for(
    profile_name: str,
    profile_config: Any,
    available: Any,
    requested: Optional[str] = None,
) -> str:
    """The rank profile a search of ``profile_name`` ranks with.

    The ``requested`` ranking, else the profile's ``default_ranking``, else
    the only ranking there is. ``available`` are the rankings the searcher
    can run for the profile, in schema order.

    Raises:
        RankingUnavailableError: the chosen ranking is not in ``available``,
            or nothing was requested and the profile, with several rankings
            to choose from, declares no ``default_ranking``.
    """
    names = list(available)
    if requested:
        if requested not in names:
            raise RankingUnavailableError(
                f"Requested strategy '{requested}' not found in profile "
                f"'{profile_name}'. Available strategies: {names}"
            )
        return requested
    default = profile_config.get("default_ranking")
    if default:
        if default not in names:
            raise RankingUnavailableError(
                f"default_ranking '{default}' of profile '{profile_name}' is "
                f"not one of its strategies. Available strategies: {names}"
            )
        return default
    if len(names) == 1:
        return names[0]
    raise RankingUnavailableError(
        f"Profile '{profile_name}' declares no default_ranking; name a "
        f"strategy. Available strategies: {names}"
    )


def select_type_profile(
    profiles: Dict[str, Any], default_profiles: Dict[str, Any], content_type: str
) -> str:
    """The profile a request of ``content_type`` that names none searches.

    The type's only profile, else ``default_profiles.<type>.profile``.

    Raises:
        ValueError: no profile has the type, several do and no default picks
            one, or the default is not a profile of the type.
    """
    type_profiles = sorted(
        name for name, config in profiles.items() if config.get("type") == content_type
    )
    if len(type_profiles) == 1:
        return type_profiles[0]
    if not type_profiles:
        available = sorted({config.get("type") for config in profiles.values()})
        raise ValueError(
            f"No profiles found for type '{content_type}'. Available types: {available}"
        )
    profile_name = (default_profiles.get(content_type) or {}).get("profile")
    if not profile_name:
        raise ValueError(
            f"Multiple profiles available for type '{content_type}' but no default "
            f"configured. Available profiles: {type_profiles}. Either specify "
            f"'profile' in query_dict or configure "
            f"backend.default_profiles.{content_type}.profile"
        )
    if profile_name not in type_profiles:
        raise ValueError(
            f"Default profile '{profile_name}' for type '{content_type}' not found "
            f"in available profiles: {type_profiles}"
        )
    return profile_name


def get_config_value(
    key: str,
    default: Any = None,
    tenant_id: str = None,
    config_manager: "ConfigManager" = None,
) -> Any:
    """
    Get single config value by key.

    Args:
        key: Configuration key
        default: Default value if not found
        tenant_id: Tenant identifier (required)
        config_manager: ConfigManager instance (REQUIRED - no fallback)

    Returns:
        Configuration value

    Raises:
        ValueError: If config_manager or tenant_id is not provided
    """
    from cogniverse_foundation.common.tenant_utils import require_tenant_id

    if config_manager is None:
        raise ValueError(
            "config_manager is required for get_config_value(). "
            "Dependency injection is mandatory - pass ConfigManager() explicitly."
        )
    tenant_id = require_tenant_id(tenant_id, source="get_config_value")
    config = ConfigUtils(tenant_id, config_manager)
    return config.get(key, default)


def create_default_config_manager() -> ConfigManager:
    """
    Factory function to create ConfigManager with backend store.

    The store is the class registered under ``backend.type`` in the
    ``cogniverse.config.stores`` entry-point group, built with the
    bootstrap's backend URL and port. Every call builds a new store.

    Requires:
        Environment variables: BACKEND_URL, BACKEND_PORT (optional)
        Config file: configs/config.json with backend.type

    Returns:
        ConfigManager instance with appropriate backend store

    Raises:
        ValueError: If BACKEND_URL is not set, or no config store is
            registered under ``backend.type`` (the message names the
            available ones)

    Example:
        # Set environment variables first
        # export BACKEND_URL=http://localhost
        # export BACKEND_PORT=8080

        config_manager = create_default_config_manager()

        # Custom store: Create ConfigManager directly
        mock_store = MockConfigStore()
        config_manager = ConfigManager(store=mock_store)
    """
    from cogniverse_foundation.config.bootstrap import BootstrapConfig
    from cogniverse_foundation.config.store_registry import ConfigStoreRegistry

    bootstrap = BootstrapConfig.from_environment()
    store_class = ConfigStoreRegistry.plugin_class(bootstrap.backend_type)
    store = store_class(
        backend_url=bootstrap.backend_url,
        backend_port=bootstrap.backend_port,
    )
    return ConfigManager(store=store)


# Singleton instance for convenience (optional, can use factory directly)
_config_manager_singleton: Optional[ConfigManager] = None
_config_manager_singleton_lock = threading.Lock()


def get_config_manager_singleton() -> ConfigManager:
    """
    Get or create singleton ConfigManager instance.

    This is a convenience function for applications that want a global
    ConfigManager instance. For better testability, use create_default_config_manager()
    or explicit dependency injection instead.

    Requires BACKEND_URL environment variable to be set.

    Returns:
        Singleton ConfigManager instance

    Warning:
        Using a singleton can make testing harder. Prefer explicit dependency
        injection where possible.
    """
    global _config_manager_singleton
    if _config_manager_singleton is None:
        with _config_manager_singleton_lock:
            if _config_manager_singleton is None:
                _config_manager_singleton = create_default_config_manager()
    return _config_manager_singleton
