"""
Mem0 Memory Manager

Mem0-based memory system using Vespa backend.
Provides simple, persistent agent memory with multi-tenant support.
Each tenant gets dedicated Vespa schema for memory isolation.
"""

import json
import logging
import os
import threading
import time
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any, Dict, Iterator, List, Optional

if TYPE_CHECKING:
    from cogniverse_core.memory.provenance import Provenance
    from cogniverse_core.memory.schema import KnowledgeRegistry

# Disable Mem0's telemetry BEFORE importing mem0
os.environ["MEM0_TELEMETRY"] = "False"

from mem0 import Memory

from cogniverse_core.common.tenant_utils import (
    SYSTEM_TENANT_ID,
    canonical_tenant_id,
    raise_if_tenant_deleted,
)
from cogniverse_core.memory._timestamps import to_epoch_seconds
from cogniverse_core.registries.backend_registry import leased_backend
from cogniverse_foundation.caching import TenantLRUCache
from cogniverse_foundation.config.llm_factory import resolve_inference_api_key
from cogniverse_foundation.config.text_embedding import (
    DEFAULT_TEXT_EMBEDDING_MODEL,
)

logger = logging.getLogger(__name__)


MEMORY_BASE_SCHEMA = "agent_memories"
PROVENANCE_BASE_SCHEMA = "provenance"
MEMORY_EMBEDDING_DIMS = 768

# ConfigStore service, under the system tenant, of each tenant's provenance
# write lease, keyed by the canonical tenant id.
PROVENANCE_WRITE_LEASE_SERVICE = "provenance_write_lease"
# Hold time for the provenance write lease. A memory write is not a Vespa
# application-package activation, so this is not sized like the deploy lease:
# it covers one primary write, its read-back and the indexed provenance feed,
# with enough margin for a mem0 extraction pass on a slow model.
PROVENANCE_LEASE_SECONDS = 60.0
# How long a writer waits for a peer. Deliberately longer than the hold: a
# holder on another node leaves no liveness proof this node can read, so the
# wait itself is the only way to outlast a record it stopped renewing. A wait
# shorter than the hold makes a leaked record permanently unrecoverable.
PROVENANCE_WAIT_SECONDS = 75.0

# Bound on each Mem0 LLM call, without retries. An inferred write makes two,
# so a stalled model frees a background writer within a minute instead of the
# client's 600 s per attempt with two retries.
MEM0_LLM_CALL_TIMEOUT_S = 30.0
"""The schemas a memory-aware agent needs for a tenant. Tenant registration
deploys them (``tenant_base_schemas``) so no serving request ever has to."""


class MemoryProfileMissingError(RuntimeError):
    """The deployment ships no backend profile for the agent-memory schema.

    A configuration fault, raised rather than repaired: writing the profile
    from a request rewrites the system tenant's backend config on the serving
    path, and leaves the deployment's own config still missing it.
    """


def build_memory_profile(
    base_schema_name: str,
    embedding_dims: int,
    embedding_model: str = DEFAULT_TEXT_EMBEDDING_MODEL,
) -> Dict[str, Any]:
    """Backend profile registered for the agent-memory schema.

    Shape matches ``BackendProfileConfig.to_dict()`` so it survives the
    round-trip through ConfigStore unchanged.
    """
    return {
        "type": "memory",
        "model": embedding_model,
        "embedding_model": embedding_model,
        "embedding_dims": embedding_dims,
        "encoder": "semantic",
        "strategy": "semantic_search",
        "schema_name": base_schema_name,
        "embedding_type": "dense",
        "schema_config": {"embedding_dims": embedding_dims},
    }


def affirm_memory_profile(
    config_manager,
    *,
    base_schema_name: str = MEMORY_BASE_SCHEMA,
    embedding_dims: int = MEMORY_EMBEDDING_DIMS,
) -> None:
    """Register the agent-memory backend profile under the system tenant.

    Startup's job — the runtime calls this once, and anything that drives
    memory init against its own config store calls it in place of a start.
    A request never does: that is what rewrote the system tenant's backend
    config on the serving path.
    """
    from cogniverse_foundation.config.unified_config import BackendProfileConfig

    config_manager.add_backend_profile(
        BackendProfileConfig.from_dict(
            base_schema_name,
            build_memory_profile(
                base_schema_name,
                embedding_dims,
                config_manager.get_system_config().embedding_model,
            ),
        ),
        tenant_id=SYSTEM_TENANT_ID,
        service="backend",
    )


# Max number of distinct tenants whose Mem0 instances are kept warm in
# this process. Each instance carries a Vespa client and an LLM config,
# so an unbounded dict leaks ~50-200MB per tenant across long-running
# suites. Startup can reconfigure the working set for multi-tenant servers.
_DEFAULT_TENANT_CACHE_CAPACITY = 16
_CONFIGURED_TENANT_CACHE_CAPACITY: Optional[int] = None


def _tenant_cache_capacity() -> int:
    try:
        configured_capacity = _CONFIGURED_TENANT_CACHE_CAPACITY
        if configured_capacity is not None:
            return max(1, int(configured_capacity))
        return max(
            1,
            int(_DEFAULT_TENANT_CACHE_CAPACITY),
        )
    except (TypeError, ValueError):
        return _DEFAULT_TENANT_CACHE_CAPACITY


def configure_tenant_cache_capacity(capacity: int) -> None:
    """Set the tenant cache capacity used for new Mem0 manager instances."""
    global _CONFIGURED_TENANT_CACHE_CAPACITY
    _CONFIGURED_TENANT_CACHE_CAPACITY = capacity
    Mem0MemoryManager._instances = TenantLRUCache(  # type: ignore[attr-defined]
        capacity=_tenant_cache_capacity(),
        on_evict=_on_tenant_evicted,
    )


def _on_tenant_evicted(tenant_id: str, instance: "Mem0MemoryManager") -> None:
    """Drop references the evicted instance held to Mem0/backend state.

    Mem0.Memory keeps a reference to the vector store + LLM config. We
    null those refs so the GC can reclaim them; actual network clients
    release on the next cycle (pyvespa uses httpx.Client which closes
    on deref).
    """
    try:
        instance._dropped = True
        instance.memory = None
        instance.config = None
        instance._initialized = False
        logger.info("Evicted Mem0MemoryManager for tenant %s", tenant_id)
    except Exception as exc:
        logger.debug("Mem0 eviction cleanup for %s: %s", tenant_id, exc)


# Vespa standard ports — single source of truth for config port derivation.
# Duplicated from cogniverse_vespa.config_utils to avoid cross-layer import
# (core cannot depend on vespa).
_VESPA_DEFAULT_DATA_PORT = 8080
_VESPA_DEFAULT_CONFIG_PORT = 19071
_VESPA_CONFIG_PORT_OFFSET = (
    _VESPA_DEFAULT_CONFIG_PORT - _VESPA_DEFAULT_DATA_PORT
)  # 10991


def _calculate_config_port(data_port: int) -> int:
    """Derive Vespa config port from data port using standard offset."""
    if data_port == _VESPA_DEFAULT_DATA_PORT:
        return _VESPA_DEFAULT_CONFIG_PORT
    return data_port + _VESPA_CONFIG_PORT_OFFSET


# Register backend as a supported vector store provider in Mem0
def _register_backend_provider():
    """Register backend-agnostic vector store provider in Mem0"""
    import sys

    from mem0.configs.base import VectorStoreConfig
    from mem0.utils.factory import VectorStoreFactory

    # Make BackendConfig available for mem0 import
    from cogniverse_core.memory import backend_config

    sys.modules["mem0.configs.vector_stores.backend"] = backend_config
    logger.debug("Registered backend config module for mem0 import")

    # Register in VectorStoreConfig._provider_configs (access via private attrs)
    provider_configs_attr = VectorStoreConfig.__private_attributes__[
        "_provider_configs"
    ]
    if "backend" not in provider_configs_attr.default:
        provider_configs_attr.default["backend"] = "BackendConfig"
        logger.info("Registered backend in VectorStoreConfig._provider_configs")

    # Register BackendVectorStore in factory
    if "backend" not in VectorStoreFactory.provider_to_class:
        VectorStoreFactory.provider_to_class["backend"] = (
            "cogniverse_core.memory.backend_vector_store.BackendVectorStore"
        )
        logger.info("Registered BackendVectorStore in Mem0 factory")


# Register on module import
_register_backend_provider()


class MemoryPartitionMissingError(RuntimeError):
    """The tenant's memory partition schema is not deployed.

    Reads answer "no memories" for such a tenant, so retention cannot tell a
    pinned memory from an absent one and refuses to delete.
    """


class MemoryManagerDroppedError(RuntimeError):
    """A call through a manager its registry dropped.

    The drop released the store the manager held, so it can neither read nor
    write the tenant's memories; ``Mem0MemoryManager(tenant_id)`` is the
    tenant's manager.
    """


class Mem0MemoryManager:
    """
    Memory manager using Mem0 with Vespa vector store backend.

    Provides:
    - Multi-tenant memory isolation via schema-per-tenant
    - Per-agent memory namespacing within tenant
    - Persistent storage in Vespa
    - Semantic search via embeddings
    - Simple API without Letta's complexity

    Each tenant gets dedicated Vespa schema: agent_memories_{tenant_id}
    """

    # Per-tenant LRU cache. Bounded so a test suite that creates a fresh
    # tenant per test (or a multi-tenant server with churn) can't push the
    # working set past capacity without evicting the oldest tenant.
    _instances: TenantLRUCache["Mem0MemoryManager"] = TenantLRUCache(
        capacity=_tenant_cache_capacity(),
        on_evict=_on_tenant_evicted,
    )

    def __new__(cls, tenant_id: str):
        """Per-tenant singleton pattern (LRU-bounded)."""

        def _build() -> "Mem0MemoryManager":
            instance = super(Mem0MemoryManager, cls).__new__(cls)
            instance._initialized = False
            instance._dropped = False
            # Created inside the atomic get_or_set builder so exactly one lock
            # exists per tenant instance; initialize() serializes cold init on
            # it (the manager is shared across every agent for the tenant and
            # initialize runs per dispatch on worker threads).
            instance._init_lock = threading.Lock()
            # Primary memory mutations and provenance repair share one
            # linearization point. Repair holds this through primary snapshot,
            # indexed upsert, and verification, so a manager write cannot make
            # the verified snapshot obsolete before repair returns.
            instance._provenance_write_lock = threading.RLock()
            # Per thread: the lease held by the provenance ownership scope
            # the thread is inside, if any. Mutations and successful returns
            # are fenced against it, so a holder that lost ownership stops;
            # a thread outside every scope has none to fence on.
            instance._provenance_lease_local = threading.local()
            # Built lazily by the provenance_store property once the manager
            # has a backend resolver; delete paths read it before that.
            instance._provenance_store = None
            logger.info(
                "Created new Mem0MemoryManager instance for tenant: %s",
                tenant_id,
            )
            return instance

        return cls._instances.get_or_set(tenant_id, _build)

    def __init__(self, tenant_id: str):
        """Initialize memory manager for specific tenant (only once per tenant)"""
        if self._initialized:
            return

        if not tenant_id:
            raise ValueError("tenant_id is required - no default tenant")

        self.tenant_id = tenant_id
        self._storage_tenant_id = canonical_tenant_id(tenant_id)
        self.memory: Optional[Memory] = None
        self.config: Optional[Dict[str, Any]] = None
        # knowledge schema registry. When set (via initialize),
        # add_memory enforces schema.provenance_required and auto-attaches
        # an initial trust score derived from the provenance + schema's
        # default_trust. Unset = no enforcement, no trust.
        self._knowledge_registry: Optional[object] = None

        self._initialized = True
        logger.info(f"Mem0MemoryManager initialized for tenant: {tenant_id}")

    def initialize(
        self,
        backend_host: str,
        backend_port: int,
        llm_model: str,
        embedding_model: str,
        llm_base_url: str,
        embedder_base_url: str,
        config_manager,
        schema_loader,
        llm_api_key: Optional[str] = None,
        backend_config_port: Optional[int] = None,
        base_schema_name: str = MEMORY_BASE_SCHEMA,
        auto_create_schema: bool = True,
        embedding_dims: int = MEMORY_EMBEDDING_DIMS,
        knowledge_registry: Optional[object] = None,
    ) -> None:
        """
        Initialize Mem0 with backend using tenant-specific schema.

        Args:
            backend_host: Backend endpoint URL (e.g. "http://localhost")
            backend_port: Backend data endpoint port
            llm_model: LLM model name for memory extraction
            embedding_model: Embedding model name for memory search
            llm_base_url: LLM endpoint URL. Any OpenAI-compatible server
                (OAI-compat local servers, OpenAI, hosted) works. ``/v1`` suffix is
                added automatically when missing.
            embedder_base_url: OpenAI-compatible /v1/embeddings endpoint —
                the service that serves ``embedding_model``.
            config_manager: ConfigManager instance
            schema_loader: SchemaLoader instance
            llm_api_key: Explicit key for ``llm_base_url``. None resolves
                the shared inference bearer exactly as ``create_dspy_lm``
                does (``resolve_inference_api_key``).
            backend_config_port: Backend config endpoint port (default: 19071)
            base_schema_name: Base schema name (default: agent_memories)
            auto_create_schema: Auto-deploy tenant schema if not exists
            embedding_dims: Embedder output dimension the vector store is
                configured with (default 768)

        Raises:
            ValueError: If tenant_id not set
        """
        if not self.tenant_id:
            raise ValueError("tenant_id must be set before initialize()")

        if not isinstance(embedding_dims, int) or embedding_dims <= 0:
            raise ValueError(
                f"embedding_dims must be a positive int, got {embedding_dims!r}"
            )
        storage_tenant_id = self._storage_tenant_id
        # Resolved before any side effect so a missing Modal bearer raises
        # here, not after the tenant schema has been deployed.
        llm_api_key = resolve_inference_api_key(llm_base_url, llm_api_key)

        # Idempotency: the dispatcher runs initialize_memory per dispatched
        # request (via MemoryAwareMixin), and this manager is a per-tenant
        # singleton — rebuilding Memory.from_config each time reconstructed
        # the embedder/LLM/vector-store stack for identical wiring.
        fingerprint = (
            backend_host,
            backend_port,
            llm_model,
            embedding_model,
            llm_base_url,
            embedder_base_url,
            llm_api_key,
            backend_config_port,
            base_schema_name,
        )
        with self._init_lock:
            # Double-checked under the lock: another thread may have finished
            # the build while this one waited. Without the lock two concurrent
            # first requests (shared per-tenant manager, initialize per dispatch
            # on worker threads) both see memory is None and both run
            # Memory.from_config + redeploy the tenant schema.
            if (
                self.memory is not None
                and getattr(self, "_init_fingerprint", None) == fingerprint
            ):
                if knowledge_registry is not None:
                    self._knowledge_registry = knowledge_registry
                return
            self._build_and_store_memory(
                backend_host=backend_host,
                backend_port=backend_port,
                llm_model=llm_model,
                embedding_model=embedding_model,
                llm_base_url=llm_base_url,
                embedder_base_url=embedder_base_url,
                config_manager=config_manager,
                schema_loader=schema_loader,
                llm_api_key=llm_api_key,
                backend_config_port=backend_config_port,
                base_schema_name=base_schema_name,
                auto_create_schema=auto_create_schema,
                embedding_dims=embedding_dims,
                knowledge_registry=knowledge_registry,
                fingerprint=fingerprint,
                storage_tenant_id=storage_tenant_id,
            )

    def _build_and_store_memory(
        self,
        *,
        backend_host: str,
        backend_port: int,
        llm_model: str,
        embedding_model: str,
        llm_base_url: str,
        embedder_base_url: str,
        config_manager,
        schema_loader,
        llm_api_key: str,
        backend_config_port: Optional[int],
        base_schema_name: str,
        auto_create_schema: bool,
        embedding_dims: int,
        knowledge_registry: Optional[object],
        fingerprint: tuple,
        storage_tenant_id: str,
    ) -> None:
        """Build the Mem0 stack and store it. Callers must hold ``_init_lock``."""
        # Get backend instance for memory operations
        from cogniverse_core.registries.backend_registry import get_backend_registry
        from cogniverse_foundation.config.utils import get_config

        config = get_config(tenant_id=SYSTEM_TENANT_ID, config_manager=config_manager)
        backend_type = config.get("backend_type", "vespa")
        registry = get_backend_registry()

        # The memory profile the backend resolves. Profiles live under
        # ``backend.profiles``; the shipped config carries this one and the
        # runtime affirms it at startup, so a request only reads it. A request
        # that registered it instead rewrote the system tenant's backend
        # config, and every new tenant rewrote it again.
        profiles = dict((config.get("backend") or {}).get("profiles") or {})
        if base_schema_name not in profiles:
            raise MemoryProfileMissingError(
                f"backend profile {base_schema_name!r} is not registered; the "
                f"runtime affirms it at startup and a request must not write "
                f"it into the system tenant's config"
            )

        config_backend = config.get("backend", {})
        # Strip url/port from config.json's backend section — the explicit
        # backend_host/backend_port parameters are authoritative. Letting
        # config.json values leak through causes port mismatches in tests
        # and multi-instance deployments.
        config_backend_clean = {
            k: v for k, v in config_backend.items() if k not in ("url", "port")
        }
        backend_section = {
            "profiles": profiles,
            **config_backend_clean,
        }

        backend_config_dict = {
            "url": backend_host,  # VespaBackend expects "url", not "backend_url"
            "port": backend_port,  # VespaBackend expects "port", not "backend_port"
            "config_port": backend_config_port or _calculate_config_port(backend_port),
            "schema_name": base_schema_name,  # Base schema name for operations (backend handles tenant transformation)
            "backend": backend_section,  # Backend section for search operations
            "profiles": profiles,  # Also keep at top level for config merging
            "default_profiles": config.get("default_profiles", {}),
        }

        # Resolve the tenant's backend through the registry on every use.
        # The registry owns the instance's lifetime and closes it on capacity
        # eviction, an overwriting set and clear; a MemoryManager lives in its
        # own per-tenant LRU and outlives any single instance, so a handle
        # kept here goes dead and every later memory call raises
        # BackendClosedError until the process restarts.
        def _resolve_backend():
            return registry.get_ingestion_backend(
                backend_type,
                tenant_id=storage_tenant_id,
                config=backend_config_dict,
                config_manager=config_manager,
                schema_loader=schema_loader,
            )

        self._resolve_backend = _resolve_backend
        self._provenance_lease_store = config_manager.store
        backend = _resolve_backend()

        # Get tenant-specific schema name
        tenant_schema_name = backend.get_tenant_schema_name(
            storage_tenant_id, base_schema_name
        )

        # Deploy tenant schema if needed
        if auto_create_schema:
            backend.schema_registry.deploy_schema(
                tenant_id=storage_tenant_id, base_schema_name=base_schema_name
            )
            logger.info(f"Ensured tenant schema exists: {tenant_schema_name}")
            # Deploy the per-tenant provenance schema alongside the
            # memory schema. The walker reads from this schema only;
            # a deploy failure here breaks every audit / citation
            # path so it must surface, not be swallowed.
            backend.schema_registry.deploy_schema(
                tenant_id=storage_tenant_id, base_schema_name=PROVENANCE_BASE_SCHEMA
            )
            logger.info(
                "Ensured tenant provenance schema exists: provenance_%s",
                storage_tenant_id,
            )

        # Strip any litellm-style "provider/" prefix from model names — the
        # OpenAI-compatible endpoint expects the bare
        # model name. Leaving the litellm-prefixed model id would make the OAI-compat endpoint reply with
        # "model not found". Use the foundation helper so
        # HuggingFace ``Org/Name`` ids (e.g. Qwen/Qwen2.5-7B-Instruct) keep
        # their org segment — only known DSPy provider prefixes are stripped.
        from cogniverse_foundation.dspy import bare_model_name

        llm_provider_config = {
            "model": bare_model_name(llm_model),
            "temperature": 0.1,
        }

        # Mem0's stock openai embedder applies neither the model's prompts nor
        # normalization, so memories go through the shared text embedder.
        from cogniverse_core.memory.mem0_embedder import (
            TEXT_EMBEDDER_PROVIDER,
            register_text_embedder_provider,
        )

        register_text_embedder_provider()
        embedder_url = embedder_base_url.rstrip("/")
        if not embedder_url.endswith("/v1"):
            embedder_url = f"{embedder_url}/v1"
        embedder_provider_config = {
            "model": bare_model_name(embedding_model),
            "openai_base_url": embedder_url,
            "api_key": "text-embedder",
        }

        # All supported LLM backends (OAI-compat local servers, OpenAI, hosted) speak
        # OpenAI-compatible /v1 chat completions, so we always use Mem0's
        # "openai" provider. Normalise the URL with a /v1 suffix when the
        # caller hasn't included one — matches the chart's primaryLLM
        # endpoint convention which omits /v1.
        base_url = llm_base_url.rstrip("/")
        if not base_url.endswith("/v1"):
            base_url = f"{base_url}/v1"
        llm_provider_config["openai_base_url"] = base_url
        llm_provider_config["api_key"] = llm_api_key

        self.config = {
            "llm": {
                "provider": "openai",
                "config": llm_provider_config,
            },
            "embedder": {
                "provider": TEXT_EMBEDDER_PROVIDER,
                "config": embedder_provider_config,
            },
            "vector_store": {
                "provider": "backend",  # Backend-agnostic (not vespa-specific)
                "config": {
                    "collection_name": tenant_schema_name,  # Tenant-specific schema
                    "backend_resolver": self._resolve_backend,
                    "embedding_model_dims": embedding_dims,  # embedder output dim
                    "tenant_id": storage_tenant_id,  # storage tenant id
                    "profile": base_schema_name,  # Pass base schema/profile name
                },
            },
        }

        # Initialize Memory
        memory = Memory.from_config(self.config)
        memory.llm.client = memory.llm.client.with_options(
            timeout=MEM0_LLM_CALL_TIMEOUT_S, max_retries=0
        )
        self.memory = memory
        self._init_fingerprint = fingerprint

        # stash the optional knowledge registry. When set, add_memory
        # enforces schema.provenance_required and computes initial trust.
        self._knowledge_registry = knowledge_registry

        # Indexed provenance store (built lazily on first use). Per-tenant
        # provenance documents land in their own Vespa schema so chain
        # walks can batch each BFS level into one query.
        self._provenance_store: Optional[object] = None

        logger.info(
            f"Mem0MemoryManager initialized for tenant {self.tenant_id} "
            f"with schema {tenant_schema_name} at {backend_host}:{backend_port}"
        )

    def _refuse_dropped(self) -> None:
        """Raise ``MemoryManagerDroppedError`` for a manager its registry
        dropped."""
        if self._dropped and self.memory is None:
            raise MemoryManagerDroppedError(
                f"The memory manager of tenant {self.tenant_id} was dropped "
                "from its registry and holds no store"
            )

    def _held_store(self) -> Optional[Memory]:
        """The store, read once so a drop during a call cannot take it from
        under the caller; None for a manager not initialized. Raises
        ``MemoryManagerDroppedError`` for a manager its registry dropped."""
        memory = self.memory
        if memory is None:
            self._refuse_dropped()
        return memory

    def holds_store(self) -> bool:
        """Whether the manager is initialized. Raises
        ``MemoryManagerDroppedError`` for a manager its registry dropped."""
        return self._held_store() is not None

    @property
    def provenance_store(self):
        """Lazy per-tenant ProvenanceStore wrapping the Vespa backend."""
        if (
            self._provenance_store is None
            and getattr(self, "_resolve_backend", None) is not None
        ):
            from cogniverse_core.memory.provenance_store import ProvenanceStore

            self._provenance_store = ProvenanceStore(
                backend_resolver=self._resolve_backend,
                tenant_id=self._storage_tenant_id,
            )
        return self._provenance_store

    def _enforce_schema_on_write(self, metadata: Dict[str, Any]) -> Dict[str, Any]:
        """Validate provenance + auto-attach initial trust per schema.

        Returns the (possibly-augmented) metadata dict. Pure function over
        ``metadata``; the caller passes the result on to ``Memory.add``.

        Behaviour matrix:
          * No knowledge_registry wired → return metadata unchanged.
          * No ``metadata.kind`` set → cannot resolve schema, return
            unchanged. (The registry's safe default would fire here in
            ``registry.get(kind)``, but without an explicit kind we don't
            know what was meant — better to surface than to guess.)
          * Schema requires provenance and metadata lacks it → raise
            :class:`SchemaViolationError`. The write never reaches Mem0.
          * Schema has ``default_trust`` and metadata already has a
            ``trust`` block → leave it alone (caller is overriding).
          * Schema has ``default_trust`` and no trust block yet → compute
            initial trust from the provenance + schema and attach it.
        """
        if self._knowledge_registry is None:
            return metadata
        kind = metadata.get("kind")
        if not kind:
            return metadata

        from cogniverse_core.memory.provenance import extract_from_memory
        from cogniverse_core.memory.schema import SchemaViolationError
        from cogniverse_core.memory.trust import (
            attach_trust_to_metadata,
            compute_initial_trust,
        )

        try:
            schema = self._knowledge_registry.get(kind)
        except Exception as exc:
            logger.debug("Schema lookup failed for kind=%r: %s", kind, exc)
            return metadata

        # Provenance is read off a synthetic memory-shaped dict because
        # extract_from_memory expects {"metadata": …} shape.
        provenance = extract_from_memory({"metadata": metadata})
        if schema.provenance_required and provenance is None:
            raise SchemaViolationError(
                f"kind={kind!r} requires provenance but metadata is missing "
                "the provenance block — refusing the write"
            )

        # EPHEMERAL_SESSION writes need session_id so drop_session can
        # find them at session-end. Schema raises SchemaViolationError.
        schema.validate_session_membership(metadata)

        if "trust" not in metadata:
            trust = compute_initial_trust(schema, provenance)
            metadata = attach_trust_to_metadata(metadata, trust)
        return metadata

    def add_memory(
        self,
        content: str,
        tenant_id: str,
        agent_name: str,
        metadata: Optional[Dict[str, Any]] = None,
        infer: bool = True,
    ) -> Optional[str]:
        """Add a memory while serializing its primary and provenance writes.

        Raises ``TenantDeletedError`` for a tenant marked deleted, before
        anything is written or deployed.
        """
        if self._held_store() is None:
            raise RuntimeError("Mem0MemoryManager not initialized")
        self._refuse_deleted_tenant()

        # schema enforcement. When a registry is wired, every write
        # is checked against the schema for the metadata.kind:
        #   * provenance_required=True → reject if no provenance attached
        #   * default_trust set → compute initial trust from provenance and
        #     attach to metadata so retrieval-time ranking has it.
        # When no registry is wired, the write proceeds without
        # enforcement.
        metadata = self._enforce_schema_on_write(metadata or {})

        # A pure function of the caller's metadata, so whether this write has
        # a primary/index pair to keep consistent is known before the
        # cluster-wide lease is taken. Conversation turns and agent remembers
        # carry no provenance; for them the lease is pure cost, and taking it
        # would serialize every replica's writes for the tenant behind one
        # mutex held across mem0's extraction pass.
        indexed_provenance = self._provenance_for_index(metadata)
        if indexed_provenance is not None:
            self._prepare_indexed_writes()
        with self._provenance_write_ownership(
            store_lease=indexed_provenance is not None
        ):
            return self._add_memory(
                content=content,
                tenant_id=tenant_id,
                agent_name=agent_name,
                metadata=metadata,
                infer=infer,
                indexed_provenance=indexed_provenance,
            )

    def _add_memory(
        self,
        content: str,
        tenant_id: str,
        agent_name: str,
        metadata: Optional[Dict[str, Any]] = None,
        infer: bool = True,
        indexed_provenance: Optional["Provenance"] = None,
    ) -> Optional[str]:
        """
        Add content to agent's memory.

        Args:
            content: Memory content to store
            tenant_id: Tenant identifier
            agent_name: Agent name
            metadata: Optional metadata
            infer: If True, Mem0 runs an LLM extraction pass before storing.
                If False, the content is stored verbatim. Set False for
                user-provided memories where the text is already curated.

        Returns:
            Memory ID of the stored memory, or None when Mem0 deliberately
            stored nothing (LLM found no extractable facts, or content
            was deduplicated against an existing memory). Callers that
            require storage to succeed should check for ``None`` and
            either retry with ``infer=False`` or treat as a no-op.

        """
        # Partition by the canonicalized per-call tenant - the same
        # derivation the read paths use, so a write is visible to the read
        # that names the same tenant.
        storage_tenant_id = canonical_tenant_id(tenant_id)

        self._check_provenance_ownership()
        result = self.memory.add(
            content,
            user_id=storage_tenant_id,
            agent_id=agent_name,
            metadata=metadata,
            infer=infer,
        )
        logger.info(f"Mem0.add() returned: {result}")

        entries = self._memory_write_entries(result)
        memory_id = str(entries[0]["id"]) if entries else None

        if not memory_id:
            # Empty results from Mem0 are legitimate — either the LLM
            # extraction found no facts (common with small local models)
            # or the content was deduplicated against an existing memory.
            # Surface as a warning, not an exception; callers that care
            # about actual storage should use ``infer=False``.
            logger.warning(
                "Mem0 stored no memory for %s/%s (infer=%s); raw response: %r",
                tenant_id,
                agent_name,
                infer,
                result,
            )
            return None

        logger.info(f"Added memory for {tenant_id}/{agent_name}: {memory_id}")

        # Persist provenance to the indexed Vespa store. The walker
        # reads from this store exclusively — a failure here means
        # this memory is unreachable from any chain walk, so raise
        # rather than silently dropping a citation edge.
        if indexed_provenance is not None:
            event = entries[0].get("event")
            if len(entries) != 1 or event not in {"ADD", "UPDATE"}:
                from cogniverse_core.memory.provenance_store import (
                    ProvenanceWriteError,
                )

                raise ProvenanceWriteError(
                    memory_id=memory_id,
                    row_id=None,
                    result={"mem0_results": entries},
                )
            try:
                primary = self.memory.get(memory_id)
                if not isinstance(primary, dict):
                    raise RuntimeError(
                        f"primary memory {memory_id!r} is unreadable after write"
                    )
                from cogniverse_core.memory.provenance import (
                    primary_provenance_digest,
                )

                self._check_provenance_ownership()
                self.provenance_store.attach(
                    memory_id,
                    indexed_provenance,
                    primary_digest=primary_provenance_digest(
                        primary, indexed_provenance
                    ),
                )
            except Exception as exc:
                from cogniverse_core.memory.provenance_store import (
                    ProvenanceWriteError,
                )

                error = (
                    exc
                    if isinstance(exc, ProvenanceWriteError)
                    else ProvenanceWriteError(
                        memory_id=memory_id,
                        row_id=None,
                        cause=exc,
                    )
                )
                if event == "ADD":
                    try:
                        self._check_provenance_ownership()
                        self.memory.delete(memory_id)
                        if self.memory.get(memory_id) is not None:
                            raise RuntimeError(
                                f"memory {memory_id!r} remained after delete"
                            )
                        self._check_provenance_ownership()
                        self.provenance_store.delete(memory_id)
                    except Exception as compensation_error:
                        error.record_compensation_error(compensation_error)
                raise error

        # detect contradictions on the write. The detector runs on every
        # knowledge write, persisting a ``conflict_set`` memory when the
        # new write disagrees with an existing same-subject memory. This
        # is what ContradictionReconciliationAgent consumes in production.
        # Best-effort: detection failure must not block the write that
        # already succeeded.
        try:
            self._detect_and_persist_contradictions(
                memory_id=memory_id,
                tenant_id=storage_tenant_id,
                agent_name=agent_name,
                metadata=metadata,
                content=content,
            )
        except Exception as exc:
            logger.warning(
                "Contradiction detection failed for %s/%s/%s: %s",
                tenant_id,
                agent_name,
                memory_id,
                exc,
            )

        return memory_id

    @staticmethod
    def _memory_write_entries(result: Any) -> List[Dict[str, Any]]:
        """Return Mem0 write events that name an affected memory."""
        if isinstance(result, dict):
            if result.get("id"):
                return [result]
            raw_entries = result.get("results") or []
        elif isinstance(result, list):
            raw_entries = result
        else:
            return []
        return [
            entry
            for entry in raw_entries
            if isinstance(entry, dict) and entry.get("id")
        ]

    def _provenance_for_index(
        self, metadata: Optional[Dict[str, Any]]
    ) -> Optional["Provenance"]:
        """Validate requested indexed provenance before the primary write."""
        if not isinstance(metadata, dict) or "provenance" not in metadata:
            return None
        prov_payload = metadata.get("provenance")
        if not isinstance(prov_payload, dict):
            from cogniverse_core.memory.provenance_store import ProvenanceWriteError

            raise ProvenanceWriteError(
                memory_id=None,
                row_id=None,
                result={"invalid_provenance": prov_payload},
            )
        store = self.provenance_store
        if store is None:
            from cogniverse_core.memory.provenance_store import ProvenanceWriteError

            raise ProvenanceWriteError(
                memory_id=None,
                row_id=None,
                result={"provenance_store": "unavailable"},
            )
        from cogniverse_core.memory.provenance import Provenance

        try:
            return Provenance.from_metadata_payload(prov_payload)
        except (KeyError, TypeError, ValueError) as exc:
            from cogniverse_core.memory.provenance_store import ProvenanceWriteError

            raise ProvenanceWriteError(
                memory_id=None,
                row_id=None,
                result={"invalid_provenance": prov_payload},
                cause=exc,
            ) from exc

    def repair_provenance(self, memory_id: str, max_attempts: int = 3) -> str:
        """Reattach a primary memory's canonical provenance idempotently."""
        self._refuse_dropped()
        self._prepare_indexed_writes()
        with self._provenance_write_ownership():
            return self._repair_provenance(memory_id, max_attempts=max_attempts)

    def _repair_provenance(self, memory_id: str, max_attempts: int = 3) -> str:
        """Repair while excluding supported primary mutations for the tenant."""
        if self._held_store() is None:
            raise RuntimeError("Mem0MemoryManager not initialized")
        if max_attempts < 1:
            raise ValueError("max_attempts must be >= 1")

        from cogniverse_core.memory.provenance import (
            ProvenanceConsistencyError,
            ProvenanceReadError,
            ProvenanceRepairConflictError,
            primary_provenance_digest,
        )
        from cogniverse_core.memory.provenance_store import (
            ProvenanceRecord,
            ProvenanceWriteError,
        )

        for _attempt in range(max_attempts):
            try:
                before = self.memory.get(memory_id)
            except Exception as exc:
                raise ProvenanceReadError(memory_id, exc) from exc
            if not isinstance(before, dict):
                raise ProvenanceConsistencyError(memory_id, "primary memory is missing")
            metadata = self._read_metadata(before)
            try:
                provenance = self._provenance_for_index(metadata)
            except ProvenanceWriteError as exc:
                if not isinstance(exc.result, dict) or (
                    "invalid_provenance" not in exc.result
                ):
                    raise
                raise ProvenanceConsistencyError(
                    memory_id, "primary provenance payload is malformed"
                ) from exc
            if provenance is None:
                raise ProvenanceConsistencyError(
                    memory_id, "primary provenance is missing"
                )
            snapshot = self._repair_snapshot(before)
            primary_digest = primary_provenance_digest(before, provenance)
            self._check_provenance_ownership()
            row_id = self.provenance_store.attach(
                memory_id,
                provenance,
                primary_digest=primary_digest,
            )

            try:
                after = self.memory.get(memory_id)
            except Exception as exc:
                raise ProvenanceReadError(memory_id, exc) from exc
            if not isinstance(after, dict):
                raise ProvenanceConsistencyError(
                    memory_id, "primary memory disappeared during repair"
                )
            if self._repair_snapshot(after) != snapshot:
                continue

            indexed = self.provenance_store.get(memory_id)
            expected = ProvenanceRecord.from_provenance(
                memory_id,
                self._storage_tenant_id,
                provenance,
                primary_digest=primary_digest,
            )
            if indexed != expected:
                raise ProvenanceConsistencyError(
                    memory_id, "indexed provenance did not verify after repair"
                )
            return row_id

        raise ProvenanceRepairConflictError(
            memory_id,
            f"primary changed during {max_attempts} repair attempts",
        )

    @staticmethod
    def _repair_snapshot(memory: Dict[str, Any]) -> str:
        """Canonical primary revision/content snapshot for repair checks."""
        return json.dumps(memory, sort_keys=True, separators=(",", ":"), default=str)

    @contextmanager
    def _provenance_write_ownership(self, *, store_lease: bool = True):
        """Hold local and store-backed ownership for primary/index writes.

        The lease has a finite hold time, so acquiring it once and releasing
        it at the end is not exclusivity: a boundary call that stalls past
        expiry lets a peer take over while this holder is still inside the
        body. Ownership is therefore re-checked (and renewed once ageing)
        before every primary/index mutation and again before the body's
        result is returned; a holder that lost the lease raises
        ``DeploymentLeaseLost`` instead of mutating or reporting success.

        ``store_lease=False`` takes nothing. The lease and the in-process
        lock in front of it are what keep a primary and its indexed
        provenance row consistent, so an operation with no index row to
        coordinate must not pay for them — nor queue behind every other
        write of the tenant while mem0's extraction pass runs.
        """
        if not store_lease:
            yield
            return
        with self._provenance_write_lock:
            store = getattr(self, "_provenance_lease_store", None)
            if store is None:
                yield
                return
            from cogniverse_core.registries.schema_deploy_lease import (
                SchemaDeployLease,
            )

            lease = SchemaDeployLease(
                store,
                lease_seconds=PROVENANCE_LEASE_SECONDS,
                wait_seconds=PROVENANCE_WAIT_SECONDS,
                service=PROVENANCE_WRITE_LEASE_SERVICE,
                config_key=self._storage_tenant_id,
                purpose=f"provenance writes for {self._storage_tenant_id}",
            )
            lease.acquire()
            local = self._provenance_lease_local
            previous_lease = getattr(local, "lease", None)
            local.lease = lease
            try:
                yield
                lease.ensure_owned()
            finally:
                local.lease = previous_lease
                lease.release()

    def _check_provenance_ownership(self) -> None:
        """Fence the caller against a lease it no longer owns."""
        lease = getattr(self._provenance_lease_local, "lease", None)
        if lease is not None:
            lease.ensure_owned()

    def _refuse_deleted_tenant(self) -> None:
        """Raise ``TenantDeletedError`` when this manager's tenant was deleted.

        Read from the config store on every write: a manager another process's
        delete left warm here, and a write queued before that delete, are
        refused rather than feeding (and so redeploying) the dropped schemas.
        A store outage raises.
        """
        store = getattr(self, "_provenance_lease_store", None)
        if store is not None:
            raise_if_tenant_deleted(store, self._storage_tenant_id)

    def _prepare_indexed_writes(self) -> None:
        """Ensure the memory and provenance schemas can be fed, before the lease.

        A write's first feed to a schema in this process builds its ingestion
        client, which deploys the schema when it is missing or drifted. Inside
        the write lease that deploy would outlast a hold sized for a memory
        write and expire the lease after the write had landed.
        """
        resolve = getattr(self, "_resolve_backend", None)
        if resolve is None:
            return
        memory_schema = self.config["vector_store"]["config"]["profile"]
        with leased_backend(resolve) as backend:
            backend.prepare_ingestion(memory_schema)
            backend.prepare_ingestion(PROVENANCE_BASE_SCHEMA)

    def _detect_and_persist_contradictions(
        self,
        *,
        memory_id: str,
        tenant_id: str,
        agent_name: str,
        metadata: Optional[Dict[str, Any]],
        content: str,
    ) -> None:
        """Run ContradictionDetector against the new write + same-subject peers.

        Persists a ``conflict_set`` sentinel memory under
        ``_conflict_store`` for every distinct conflict surfaced. Skips
        the recursion case (the new write itself IS a conflict_set
        record) and the no-context cases (no registry, no subject_key).
        """
        if self._knowledge_registry is None:
            return  # detector is opt-in; skipped until a registry is wired
        if not isinstance(metadata, dict):
            return
        storage_tenant_id = canonical_tenant_id(tenant_id)
        kind = metadata.get("kind")
        if kind == "conflict_set":
            return  # writing a conflict_set itself — don't recurse
        subject_key = metadata.get("subject_key")
        if not subject_key:
            return

        from cogniverse_core.memory.contradiction import (
            CONFLICT_AGENT_NAME,
            CONFLICT_RECORD_KIND,
            ContradictionDetector,
        )

        # Fetch only same-subject peers. subject_key is promoted to a
        # top-level Vespa field, so the backend filters server-side rather than
        # pulling the tenant's memories (capped at Mem0's limit, which could
        # also miss same-subject peers past the cap) and filtering in Python.
        try:
            raw = self.memory.get_all(
                user_id=storage_tenant_id, filters={"subject_key": subject_key}
            )
        except Exception as exc:
            logger.warning("get_all for contradiction scan failed: %s", exc)
            return
        peers = raw.get("results", []) if isinstance(raw, dict) else (raw or [])

        candidates: List[Dict[str, Any]] = []
        for row in peers:
            if not isinstance(row, dict):
                continue
            row_meta = row.get("metadata") or {}
            if not isinstance(row_meta, dict):
                continue
            if row_meta.get("subject_key") != subject_key:
                continue
            if row_meta.get("kind") == CONFLICT_RECORD_KIND:
                continue  # never include conflict_set records as peers
            candidates.append(row)

        # Add the just-written memory to the candidate list — Mem0's
        # get_all may not be read-after-write consistent across all
        # backends, so include it explicitly.
        if not any(str(r.get("id")) == memory_id for r in candidates):
            candidates.append(
                {
                    "id": memory_id,
                    "memory": content,
                    "metadata": dict(metadata),
                }
            )

        detector = ContradictionDetector()
        new_conflicts = detector.detect(candidates)
        if not new_conflicts:
            return

        # Walk existing conflict_set memories for this subject so we don't
        # write a duplicate every time the same conflict re-surfaces.
        try:
            # subject_key is a promoted Vespa field — filter server-side
            # instead of pulling every conflict record per memory write.
            existing_blob = self.memory.get_all(
                user_id=storage_tenant_id,
                agent_id=CONFLICT_AGENT_NAME,
                filters={"subject_key": subject_key},
            )
        except Exception as exc:
            # Can't know the subject's current conflict state — persisting
            # blind would duplicate the sentinel every time the same
            # conflict re-surfaces. Skip persistence for this write.
            logger.warning(
                "conflict-state read failed for subject_key=%s: %r — "
                "skipping contradiction persistence for this write",
                subject_key,
                exc,
            )
            return
        existing_rows = (
            existing_blob.get("results", [])
            if isinstance(existing_blob, dict)
            else (existing_blob or [])
        )
        # One conflict_set per subject_key: the existing record already
        # says "this subject is disputed". Subsequent writes that grow the
        # member list shouldn't spam the audit log — operators fetch
        # current members on demand from the live memories.
        subject_already_flagged = any(
            isinstance(row, dict)
            and isinstance(row.get("metadata"), dict)
            and row["metadata"].get("subject_key") == subject_key
            for row in existing_rows
        )
        if subject_already_flagged:
            return

        for conflict in new_conflicts:
            try:
                self._check_provenance_ownership()
                self.memory.add(
                    conflict.to_memory_content(),
                    user_id=storage_tenant_id,
                    agent_id=CONFLICT_AGENT_NAME,
                    metadata=conflict.to_metadata_payload(),
                    infer=False,
                )
                logger.info(
                    "Persisted conflict_set for tenant=%s subject=%s members=%s",
                    storage_tenant_id,
                    subject_key,
                    list(conflict.conflicting_memory_ids),
                )
            except Exception as exc:
                logger.warning("Failed to persist conflict_set: %s", exc)

    def search_memory(
        self,
        query: str,
        tenant_id: str,
        agent_name: str,
        top_k: int = 5,
        filters: Optional[Dict[str, Any]] = None,
        include_archived: bool = False,
        min_score: Optional[float] = None,
    ) -> List[Dict[str, Any]]:
        """
        Search agent's memory for relevant content.

        Args:
            query: Search query
            tenant_id: Tenant identifier
            agent_name: Agent name
            top_k: Number of results to return
            filters: Optional Mem0 metadata filters (e.g. {"agent": "search_agent"}).
                Passed directly to memory.search() — supports Mem0's full filter
                syntax including exact-match, in-list, and logical operators.
            include_archived: when False (default), soft-deleted memories
                (``metadata.archived=true``) are filtered out post-fetch. Set
                True for admin / restore tooling that needs to surface them.
            min_score: the least score a memory is returned with (the store's
                closeness to the query); None returns the nearest ``top_k``
                whatever their score.

        Returns:
            List of matching memories with scores
        """
        memory = self._held_store()
        if memory is None:
            logger.warning("Mem0MemoryManager not initialized, returning empty results")
            return []

        try:
            storage_tenant_id = canonical_tenant_id(tenant_id)
            results = memory.search(
                query,
                user_id=storage_tenant_id,
                agent_id=agent_name,
                limit=top_k,
                filters=filters,
                threshold=min_score,
            )

            # Mem0 search might return dict with "results" key
            if isinstance(results, dict):
                actual_results = results.get("results", [])
                logger.info(
                    f"Found {len(actual_results)} memories for {storage_tenant_id}/{agent_name} (from dict)"
                )
            else:
                logger.info(
                    f"Found {len(results)} memories for {storage_tenant_id}/{agent_name}"
                )
                actual_results = results

            if not include_archived:
                actual_results = [
                    r
                    for r in actual_results
                    if not self._read_metadata(r).get("archived")
                ]

            # bump last_accessed on each hit so the lifecycle
            # scheduler doesn't prune actively-used memories. Best-effort:
            # logged-not-raised on backend failure (the search itself
            # succeeded, returning a stale recency signal is better than
            # erroring the whole call).
            self._bump_last_accessed_for_hits(actual_results)
            return actual_results

        except Exception as e:
            # A backend outage is not "no relevant memories" — raise so
            # callers can't mistake an outage for an empty result, matching
            # get_all_memories. Callers that treat memory as best-effort
            # catch at their own layer.
            logger.error(f"Memory search failed: {e}")
            raise

    def tenant_partition_schema_exists(self, tenant_id: str) -> bool:
        """Whether the tenant's memory partition schema is deployed.

        Raises when the backend / registry lookup itself fails.
        """
        config = self.config
        if config is None:
            self._refuse_dropped()
        base_schema_name = config["vector_store"]["config"]["profile"]
        with leased_backend(self._resolve_backend) as backend:
            return backend.schema_exists(base_schema_name, tenant_id=tenant_id)

    # Re-stamps within this window are skipped — the lifecycle scheduler
    # reads recency at day scale, so per-request writes buy nothing.
    _LAST_ACCESSED_BUMP_INTERVAL_S = 900

    def _bump_last_accessed_for_hits(self, hits: List[Dict[str, Any]]) -> None:
        """Update each hit's ``last_accessed`` ISO timestamp.

        Best-effort: any failure (store doesn't expose update, backend
        rejects the partial-update, network blip) is logged at DEBUG and
        the search result is still returned. The lifecycle scheduler reads
        ``last_accessed`` from the metadata; missing or stale values cause
        it to fall back to ``created_at`` on the next tick.

        Routes through the vector store's partial update (``vector=None``)
        rather than Mem0's ``Memory.update`` — the latter re-embeds the
        memory text over HTTP on every call, which made each search pay
        ``top_k`` embedder round-trips just to stamp a timestamp. The
        vector store still owns schema-name routing and ``metadata_``
        serialization, and ``vector=None`` leaves the stored embedding
        untouched. All eligible hits go out in ONE ``update_many`` feed
        (falling back to per-hit ``update`` for stores without it). Hits
        stamped within the last ``_LAST_ACCESSED_BUMP_INTERVAL_S`` seconds
        are skipped entirely.
        """
        if not hits:
            return
        from datetime import datetime, timezone

        now = datetime.now(timezone.utc)
        now_iso = now.isoformat()
        memory = self.memory
        store = getattr(memory, "vector_store", None) if memory is not None else None
        if store is None:
            return
        has_batch = hasattr(store, "update_many")
        if not has_batch and not hasattr(store, "update"):
            return

        pending: List[tuple] = []
        for hit in hits:
            mid = hit.get("id")
            if not mid:
                continue
            try:
                metadata = hit.get("metadata") or {}
                metadata = dict(metadata) if isinstance(metadata, dict) else {}
                # A provenance-bearing primary is rewritten only under the
                # write lease; restamping it from this snapshot could revert
                # a leased update and leave its indexed digest disagreeing.
                if "provenance" in metadata:
                    continue
                previous = metadata.get("last_accessed")
                if isinstance(previous, str):
                    try:
                        previous_dt = datetime.fromisoformat(
                            previous.replace("Z", "+00:00")
                        )
                        if previous_dt.tzinfo is None:
                            previous_dt = previous_dt.replace(tzinfo=timezone.utc)
                        age = (now - previous_dt).total_seconds()
                        if age < self._LAST_ACCESSED_BUMP_INTERVAL_S:
                            continue
                    except ValueError:
                        pass
                metadata["last_accessed"] = now_iso
                # Metadata only: the hit's text is the search's snapshot, and
                # re-sending it would revert an update that landed since.
                payload = {"metadata": metadata}
                if has_batch:
                    pending.append((mid, None, payload))
                else:
                    store.update(vector_id=mid, vector=None, payload=payload)
            except Exception as exc:
                logger.debug(
                    "last_accessed bump failed for memory_id=%s: %s",
                    mid,
                    exc,
                )
        if pending:
            try:
                # One feed for all hits — per-hit updates cost top_k
                # sequential round-trips per search.
                store.update_many(pending)
            except Exception as exc:
                logger.debug(
                    "last_accessed batch bump failed for %d memories: %s",
                    len(pending),
                    exc,
                )

    def get_all_memories(
        self,
        tenant_id: str,
        agent_name: str,
        include_archived: bool = False,
        filters: Optional[Dict[str, Any]] = None,
        limit: Optional[int] = 100,
    ) -> List[Dict[str, Any]]:
        """
        Get all memories for an agent.

        Args:
            tenant_id: Tenant identifier
            agent_name: Agent name
            include_archived: when False (default), soft-deleted memories
                are excluded. Set True for admin restore tooling that
                needs to surface them.
            filters: Optional server-side filters (e.g. ``{"subject_key":
                ...}``) merged into the store query — prefer these over
                fetching everything and filtering in Python.
            limit: Maximum rows to return, newest first. Defaults to 100
                (the store's page size). Pass ``None`` to walk every page
                and return the whole partition — required by callers that
                enumerate and filter in Python, so a partition past 100
                rows cannot silently truncate.

        Returns:
            List of all memories
        """
        memory = self._held_store()
        if memory is None:
            return []

        try:
            storage_tenant_id = canonical_tenant_id(tenant_id)
            # The storage schema belongs to this manager's own binding; the
            # per-call tenant_id only scopes the user_id partition (the
            # org-strategy read pattern passes a different one).
            schema_tenant_id = canonical_tenant_id(self.tenant_id)
            if not self.tenant_partition_schema_exists(schema_tenant_id):
                logger.info(
                    "No deployed schema for tenant %s; returning no memories",
                    schema_tenant_id,
                )
                return []

            result = memory.get_all(
                user_id=storage_tenant_id,
                agent_id=agent_name,
                filters=filters,
                limit=limit,
            )

            # Mem0 get_all returns {"results": [...]}
            memories = result.get("results", []) if isinstance(result, dict) else result

            if not include_archived:
                memories = [
                    m for m in memories if not self._read_metadata(m).get("archived")
                ]

            logger.info(
                f"Retrieved {len(memories)} total memories for {storage_tenant_id}/{agent_name}"
            )
            return memories

        except Exception as e:
            # A backend outage is not "no memories" — raise so callers can't
            # mistake an outage for an empty store. The pin lookup that feeds
            # the lifecycle cleanup depends on this: flattening to [] here read
            # a genuinely-pinned memory as unpinned during an outage and let
            # the scheduler prune it. Best-effort callers already try/except.
            logger.error(f"Failed to get all memories: {e!r}")
            raise

    def delete_memory(
        self,
        memory_id: str,
        tenant_id: str,
        agent_name: str,
    ) -> bool:
        """Delete primary and indexed provenance under tenant ownership."""
        with self._provenance_write_ownership():
            return self._delete_memory(memory_id, tenant_id, agent_name)

    def _delete_memory(
        self,
        memory_id: str,
        tenant_id: str,
        agent_name: str,
    ) -> bool:
        """
        Delete a specific memory and its indexed provenance row.

        The indexed row is removed for a missing primary too: a row whose
        primary is gone is an orphan, and every citation read that reaches
        it raises rather than rendering a graph.

        Args:
            memory_id: Memory ID to delete
            tenant_id: Tenant identifier (not used, for API compatibility)
            agent_name: Agent name (not used, for API compatibility)

        Returns:
            True when deleted, False when the id does not exist. Backend
            failures propagate so an outage is never read as not-found.
        """
        memory = self._held_store()
        if memory is None:
            return False

        self._check_provenance_ownership()
        try:
            memory.delete(memory_id)
            deleted = True
        except ValueError:
            # mem0 raises ValueError for a genuinely missing id.
            deleted = False

        store = self.provenance_store
        if store is not None:
            self._check_provenance_ownership()
            store.delete(memory_id)

        if deleted:
            logger.info(f"Deleted memory {memory_id}")
        return deleted

    def clear_agent_memory(
        self,
        tenant_id: str,
        agent_name: str,
    ) -> bool:
        """Clear an agent namespace, taking ownership per row it deletes."""
        return self._clear_agent_memory(tenant_id, agent_name)

    def _clear_agent_memory(
        self,
        tenant_id: str,
        agent_name: str,
    ) -> bool:
        """
        Clear all memory for an agent.

        Args:
            tenant_id: Tenant identifier
            agent_name: Agent name

        Returns:
            True when every listed memory is gone (an id already deleted by
            a concurrent writer counts as gone). Backend failures propagate.
        """
        if self._held_store() is None:
            return False

        # The whole partition, archived rows included: a bounded page would
        # leave the older rows feeding retrieval while the caller reported the
        # namespace cleared.
        memories = self.get_all_memories(
            tenant_id, agent_name, include_archived=True, limit=None
        )

        for memory in memories:
            # Memory can be a dict or a string ID
            if isinstance(memory, dict):
                memory_id = memory.get("id")
            else:
                memory_id = str(memory)

            if memory_id:
                # Per row: one lease for the whole sweep excludes every other
                # writer for the tenant until the last row is gone, and a 205-
                # row clear is not an operation any peer should wait out.
                self.delete_memory(memory_id, tenant_id, agent_name)

        logger.info(f"Cleared all memory for {tenant_id}/{agent_name}")
        return True

    def cleanup_with_schema(
        self,
        registry: "KnowledgeRegistry",
        pinned_memory_ids: Optional[set] = None,
    ) -> Dict[str, int]:
        """Apply retention, taking ownership per row it archives or deletes."""
        return self._cleanup_with_schema(registry, pinned_memory_ids)

    def _cleanup_with_schema(
        self,
        registry: "KnowledgeRegistry",
        pinned_memory_ids: Optional[set] = None,
    ) -> Dict[str, int]:
        """schema-driven cleanup that respects per-kind retention.

        Iterates every memory for this tenant; for each one, looks up its
        ``kind`` in the registry and applies the retention policy:

          * ``PERMANENT`` → never deleted.
          * ``EPHEMERAL_SESSION`` → not handled here (session lifecycle is
            owned by the caller's session manager).
          * ``EPHEMERAL_DAYS(N)`` → delete when ``created_at`` is older
            than ``N`` days.
          * ``SCHEMA_DRIVEN`` → delegate to ``schema.cleanup_hook`` when
            present; skip when no hook is registered.

        Pinned memory ids are skipped entirely (lifecycle never overrides
        an explicit pin). Memories with no ``kind`` metadata fall back to
        the registry's safe default, which is permanent — they are skipped.

        Args:
            registry: ``KnowledgeRegistry`` used to look up per-kind policy.
            pinned_memory_ids: ids that must NOT be deleted regardless of
                policy. Typically built from
                ``PinService.list_pins(tenant_id)`` upstream.

        Returns:
            Mapping of kind → deleted_count for the run. Useful for the
            scheduler's audit logs.
        """
        from cogniverse_core.memory.schema import (
            KnowledgeRegistry,  # noqa: F401 — runtime ref for type-checker fallback
            Retention,
        )

        if self._held_store() is None:
            raise RuntimeError("Mem0MemoryManager not initialized")

        # ``get_all_memories`` answers "no memories" for a tenant whose
        # partition schema is not deployed, which is how the pin enumeration
        # reads. Deleting against that answer treats every pin as absent, so
        # the sweep refuses the tenant instead.
        schema_tenant_id = canonical_tenant_id(self.tenant_id)
        if not self.tenant_partition_schema_exists(schema_tenant_id):
            raise MemoryPartitionMissingError(
                f"memory partition schema for tenant {schema_tenant_id} is not "
                "deployed; retention cannot tell a pinned memory from an absent one"
            )

        pinned_ids = pinned_memory_ids or set()
        now_epoch = int(time.time())
        deleted_by_kind: Dict[str, int] = {}

        # Walk the whole partition: a bounded page leaves expired rows behind
        # every run, and the rows it does reach depend on write order.
        result = self.memory.get_all(user_id=self._storage_tenant_id, limit=None)
        memories = result.get("results", []) if isinstance(result, dict) else result

        for memory in memories:
            if not isinstance(memory, dict):
                continue
            memory_id = memory.get("id")
            if not memory_id or memory_id in pinned_ids:
                continue

            kind = self._extract_kind(memory)
            schema = registry.get(kind)

            should_delete = False
            if schema.retention is Retention.PERMANENT:
                continue
            elif schema.retention is Retention.EPHEMERAL_SESSION:
                # Session lifecycle is event-driven (drop_session at session
                # end) not time-driven; the periodic scheduler does not
                # touch EPHEMERAL_SESSION memories.
                continue
            elif schema.retention is Retention.EPHEMERAL_DAYS:
                age_seconds = self._compute_age_seconds(memory, now_epoch)
                if age_seconds is None:
                    continue
                # soft-delete window: at TTL flip archived=true,
                # at 2× TTL hard-delete. Operators can restore in
                # between via the admin endpoint. retention_days is
                # validated > 0 in KnowledgeSchema.__post_init__.
                cutoff = (schema.retention_days or 0) * 86400
                hard_cutoff = cutoff * 2
                meta = self._read_metadata(memory)
                if age_seconds > hard_cutoff:
                    should_delete = True
                elif age_seconds > cutoff and not meta.get("archived"):
                    # Soft-delete: flip archived flag, do not remove.
                    self._prepare_indexed_writes()
                    with self._provenance_write_ownership():
                        archived = self._archive_memory(memory_id)
                    if archived:
                        deleted_by_kind[f"{kind}:archived"] = (
                            deleted_by_kind.get(f"{kind}:archived", 0) + 1
                        )
                    continue
            elif schema.retention is Retention.SCHEMA_DRIVEN:
                hook = schema.cleanup_hook
                if hook is None:
                    continue
                try:
                    should_delete = bool(hook(memory, schema))
                except Exception as exc:
                    logger.warning(
                        "cleanup_hook for kind=%s raised %s; skipping memory %s",
                        kind,
                        type(exc).__name__,
                        memory_id,
                    )
                    continue

            if should_delete:
                if self.delete_memory(memory_id, self.tenant_id, "_retention"):
                    deleted_by_kind[kind] = deleted_by_kind.get(kind, 0) + 1
                    logger.debug(
                        "Schema-driven delete: kind=%s memory_id=%s policy=%s",
                        kind,
                        memory_id,
                        schema.retention.value,
                    )

        if deleted_by_kind:
            logger.info(
                "Schema-driven cleanup for tenant %s: %s",
                self._storage_tenant_id,
                deleted_by_kind,
            )
        return deleted_by_kind

    def drop_session(
        self,
        session_id: str,
        registry: "KnowledgeRegistry",
    ) -> Dict[str, int]:
        """Drop session rows, taking ownership per row it deletes."""
        return self._drop_session(session_id, registry)

    def _drop_session(
        self,
        session_id: str,
        registry: "KnowledgeRegistry",
    ) -> Dict[str, int]:
        """Hard-delete every EPHEMERAL_SESSION memory tagged with this session.

        Walks the tenant's memories, matches on
        ``metadata.session_id == session_id`` AND
        ``schema.retention is EPHEMERAL_SESSION``, hard-deletes each match.

        Pinned memories ARE deleted by this call (a session-end cleanup is
        the user's explicit signal to drop their session state). Operators
        who want pinning to outlive a session should not pin
        EPHEMERAL_SESSION kinds in the first place — the schema's
        ``pinnable_by`` field is the right gate for that.

        Args:
            session_id: identifier passed in at write time. Required;
                empty string raises ValueError.
            registry: KnowledgeRegistry resolving each memory's kind to
                its schema. Required — no fallback "delete anything with
                this session_id" behaviour.

        Returns:
            ``{kind: deleted_count}`` for the run.
        """
        from cogniverse_core.memory.schema import Retention

        if not isinstance(session_id, str) or not session_id.strip():
            raise ValueError("drop_session requires a non-empty session_id")
        if self._held_store() is None:
            raise RuntimeError("Mem0MemoryManager not initialized")

        # session_id is a promoted Vespa field written at insert time, so
        # the store returns only this session's rows — walking the tenant's
        # whole corpus cost O(memory count) per session end. When the
        # filtered query returns nothing, verify with the full scan: a
        # tenant schema deployed before the field existed makes the filter
        # yield an empty result (the store layer flattens the unknown-field
        # error), and converting those tenants' session cleanup into a
        # silent no-op is not acceptable. On current schemas the fallback
        # only runs for genuinely empty sessions, which cost the full scan
        # before this optimization too.
        deleted_by_kind: Dict[str, int] = {}
        result = self.memory.get_all(
            user_id=self._storage_tenant_id,
            filters={"session_id": session_id},
            limit=None,
        )
        memories = result.get("results", []) if isinstance(result, dict) else result
        if not memories:
            result = self.memory.get_all(user_id=self._storage_tenant_id, limit=None)
            memories = result.get("results", []) if isinstance(result, dict) else result
            if any(
                self._read_metadata(m).get("session_id") == session_id
                for m in memories
                if isinstance(m, dict)
            ):
                logger.warning(
                    "drop_session(%s): server-side session_id filter returned "
                    "nothing but a scan found matching rows — the tenant "
                    "schema for %s likely predates the session_id field; "
                    "redeploy it to restore filtered cleanup.",
                    session_id,
                    self._storage_tenant_id,
                )

        for memory in memories:
            if not isinstance(memory, dict):
                continue
            memory_id = memory.get("id")
            if not memory_id:
                continue

            meta = self._read_metadata(memory)
            if meta.get("session_id") != session_id:
                continue

            kind = self._extract_kind(memory)
            schema = registry.get(kind)
            if schema.retention is not Retention.EPHEMERAL_SESSION:
                continue

            if self.delete_memory(memory_id, self.tenant_id, "_session"):
                deleted_by_kind[kind] = deleted_by_kind.get(kind, 0) + 1

        if deleted_by_kind:
            logger.info(
                "drop_session(%s) for tenant %s: %s",
                session_id,
                self._storage_tenant_id,
                deleted_by_kind,
            )
        return deleted_by_kind

    @staticmethod
    def _extract_kind(memory: Dict[str, Any]) -> str:
        """Read ``metadata.kind`` from a Mem0 memory dict, tolerating shapes."""
        meta = memory.get("metadata") or {}
        if isinstance(meta, str):
            try:
                meta = json.loads(meta)
            except (ValueError, TypeError):
                return "_unknown"
        if isinstance(meta, dict):
            return str(meta.get("kind") or "_unknown")
        return "_unknown"

    @staticmethod
    def _read_metadata(memory: Dict[str, Any]) -> Dict[str, Any]:
        """Defensive metadata reader — handles dict / JSON-string / None shapes."""
        meta = memory.get("metadata") or {}
        if isinstance(meta, str):
            try:
                meta = json.loads(meta)
            except (ValueError, TypeError):
                return {}
        return meta if isinstance(meta, dict) else {}

    def _flip_metadata_no_reembed(
        self,
        memory_id: str,
        data: str,
        metadata: Dict[str, Any],
        *,
        metadata_only: bool = False,
    ) -> bool:
        """Rewrite a memory's metadata WITHOUT re-embedding its text.

        Archive and restore only toggle the ``archived`` flag; the text is
        unchanged, so re-embedding it is pure waste. Routes through the vector
        store's partial update (``vector=None`` leaves the stored tensor
        untouched) — the same path ``_bump_last_accessed_for_hits`` uses —
        instead of Mem0's ``Memory.update``, which re-embeds over HTTP on every
        call. Falls back to ``Memory.update`` only when no partial-update store
        is available; that path embeds and writes ``data``, so the caller
        passes the text it read. ``metadata_only`` leaves the stored text
        untouched on the partial-update path. Exceptions propagate to the
        caller.
        """
        store = getattr(self.memory, "vector_store", None) if self.memory else None
        if store is not None and hasattr(store, "update"):
            payload = (
                {"metadata": metadata}
                if metadata_only
                else {"data": data, "metadata": metadata}
            )
            store.update(vector_id=memory_id, vector=None, payload=payload)
            return True
        if self.memory:
            self.memory.update(memory_id=memory_id, data=data, metadata=metadata)
            return True
        return False

    def _archive_memory(self, memory_id: str) -> bool:
        """soft-delete: flip metadata.archived=true with a timestamp.

        The lifecycle scheduler calls this when a memory hits its TTL but
        not yet 2*TTL. The memory remains queryable via opt-in
        ``include_archived=True`` paths and via the admin restore
        endpoint; default reads filter it out. Runs inside the write lease:
        the metadata is re-read here and only the metadata is written, so
        an update that landed after the sweep's read is neither reverted
        nor has its text rewritten. Returns True only when the flag was
        written.
        """
        from datetime import datetime, timezone

        current = self.memory.get(memory_id)
        if not isinstance(current, dict):
            return False
        meta = self._read_metadata(current)
        if meta.get("archived"):
            return False
        new_meta = dict(meta)
        new_meta["archived"] = True
        new_meta["archived_at"] = datetime.now(timezone.utc).isoformat()
        current_text = current.get("memory") or current.get("text") or ""
        self._check_provenance_ownership()
        try:
            self._flip_metadata_no_reembed(
                memory_id, current_text, new_meta, metadata_only=True
            )
        except Exception as exc:
            logger.warning(
                "Failed to archive memory %s: %s — falling through to hard-delete on next tick",
                memory_id,
                exc,
            )
            return False
        logger.info(
            "Soft-deleted (archived) memory %s for tenant %s",
            memory_id,
            self.tenant_id,
        )
        return True

    def restore_archived_memory(self, memory_id: str) -> bool:
        """admin restore: clear the archived flag on a soft-deleted memory.

        Returns True when the flag was cleared; False when the memory
        wasn't found or wasn't archived. Raises RuntimeError when the store
        cannot be read or written. Reads and rewrites the primary inside the
        write lease, so it cannot revert a leased update or archive with a
        stale copy.
        """
        if self._held_store() is None:
            return False
        self._refuse_deleted_tenant()
        self._prepare_indexed_writes()
        with self._provenance_write_ownership():
            return self._restore_archived_memory(memory_id)

    def _restore_archived_memory(self, memory_id: str) -> bool:
        try:
            blob = self.memory.get_all(user_id=self._storage_tenant_id, limit=None)
        except Exception as exc:
            raise RuntimeError(
                f"Failed to restore memory {memory_id} for tenant "
                f"{self._storage_tenant_id}: the read failed: {exc}"
            ) from exc
        rows = blob.get("results", []) if isinstance(blob, dict) else (blob or [])
        target = next((r for r in rows if str(r.get("id")) == memory_id), None)
        if target is None:
            return False
        meta = self._read_metadata(target)
        if not meta.get("archived"):
            return False
        meta = dict(meta)
        meta.pop("archived", None)
        meta.pop("archived_at", None)
        existing_data = target.get("memory") or target.get("text") or ""
        self._check_provenance_ownership()
        try:
            self._flip_metadata_no_reembed(memory_id, existing_data, meta)
        except Exception as exc:
            raise RuntimeError(
                f"Failed to restore memory {memory_id} for tenant "
                f"{self._storage_tenant_id}: the write failed: {exc}"
            ) from exc
        logger.info(
            "Restored archived memory %s for tenant %s",
            memory_id,
            self._storage_tenant_id,
        )
        return True

    @staticmethod
    def _compute_age_seconds(memory: Dict[str, Any], now_epoch: int) -> Optional[int]:
        created_epoch = to_epoch_seconds(memory.get("created_at"))
        if created_epoch is None:
            return None
        return max(0, now_epoch - created_epoch)

    def update_memory(
        self,
        memory_id: str,
        content: str,
        tenant_id: str,
        agent_name: str,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> bool:
        """Update a primary while excluding provenance verification."""
        # Always leased: whether the stored primary declares provenance can
        # change between any unleased read of it and this write, so no
        # update can prove it has no indexed row to keep consistent. Updates
        # are off the hot path; provenance-free adds keep their lease-free
        # path.
        self._refuse_dropped()
        self._refuse_deleted_tenant()
        self._prepare_indexed_writes()
        with self._provenance_write_ownership():
            return self._update_memory(
                memory_id=memory_id,
                content=content,
                tenant_id=tenant_id,
                agent_name=agent_name,
                metadata=metadata,
            )

    def _update_memory(
        self,
        memory_id: str,
        content: str,
        tenant_id: str,
        agent_name: str,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> bool:
        """
        Update an existing memory.

        Args:
            memory_id: Memory ID to update
            content: New content
            tenant_id: Tenant identifier (not used by Mem0 update API)
            agent_name: Agent name (not used by Mem0 update API)
            metadata: Optional metadata

        Returns:
            Success status
        """
        if self._held_store() is None:
            return False

        from cogniverse_core.memory.provenance_store import ProvenanceWriteError
        from cogniverse_core.registries.schema_deploy_lease import DeploymentLeaseLost

        primary_written = False
        try:
            before = self.memory.get(memory_id)
            if not isinstance(before, dict):
                return False
            effective_metadata = (
                metadata if metadata is not None else self._read_metadata(before)
            )
            # Validated before the primary write: a payload the index cannot
            # accept must leave the primary as it was.
            provenance = self._provenance_for_index(effective_metadata)
            # Mem0's update() only accepts memory_id and data (content)
            # It does NOT accept user_id or agent_id
            self._check_provenance_ownership()
            self.memory.update(
                memory_id,
                data=content,
                metadata=effective_metadata,
            )
            primary_written = True

            if provenance is not None:
                primary = self.memory.get(memory_id)
                if not isinstance(primary, dict):
                    raise RuntimeError(
                        f"primary memory {memory_id!r} is unreadable after update"
                    )
                from cogniverse_core.memory.provenance import (
                    primary_provenance_digest,
                )

                self._check_provenance_ownership()
                self.provenance_store.attach(
                    memory_id,
                    provenance,
                    primary_digest=primary_provenance_digest(primary, provenance),
                )
            elif self.provenance_store is not None:
                # A primary that no longer declares provenance keeps no indexed
                # row: a row left behind makes every citation read and every
                # repair of this memory raise "primary provenance is missing".
                self._check_provenance_ownership()
                self.provenance_store.delete(memory_id)

            logger.info(f"Updated memory {memory_id} for {tenant_id}/{agent_name}")
            return True

        except (ProvenanceWriteError, DeploymentLeaseLost):
            # The primary has already been rewritten by the time attach can
            # fail. Reporting ``False`` says nothing happened while the index
            # disagrees with the stored content — a torn state reported as a
            # clean no-op, with no memory id to retry or repair from.
            logger.error(
                "Provenance write failed for memory %s of %s/%s",
                memory_id,
                tenant_id,
                agent_name,
            )
            raise
        except Exception as e:
            logger.error(f"Failed to update memory: {e}")
            if primary_written:
                raise ProvenanceWriteError(
                    memory_id=memory_id, row_id=None, cause=e
                ) from e
            return False

    def health_check(self) -> bool:
        """
        Check if memory manager is healthy.

        Returns:
            Health status
        """
        if not self.memory:
            return False

        try:
            # Memory is initialized - considered healthy
            return True
        except Exception as e:
            logger.error(f"Health check failed: {e}")
            return False

    def get_memory_stats(
        self,
        tenant_id: str,
        agent_name: str,
    ) -> Dict[str, Any]:
        """Count an agent's memories across its whole partition.

        ``total_memories`` counts live rows and ``archived_memories`` the
        soft-deleted ones. A backend failure propagates rather than reading
        as an empty store.
        """
        if self._held_store() is None:
            return {"total_memories": 0, "enabled": False}

        rows = self.get_all_memories(
            tenant_id, agent_name, include_archived=True, limit=None
        )
        archived = sum(1 for row in rows if self._read_metadata(row).get("archived"))
        return {
            "total_memories": len(rows) - archived,
            "archived_memories": archived,
            "enabled": True,
            "tenant_id": tenant_id,
            "agent_name": agent_name,
        }


@contextmanager
def held_against_eviction(manager: Mem0MemoryManager) -> Iterator[bool]:
    """Hold ``manager`` in its registry for the block.

    The registry drops a manager on capacity eviction and on clear, and a
    dropped manager holds no store. An operation of several store calls
    that must all land runs inside this block: a drop decided meanwhile
    takes effect when the last such block on the manager ends. Yields
    False for a manager the registry does not hold, which nothing here
    keeps from being dropped.
    """
    with Mem0MemoryManager._instances.lease_value(manager) as held:
        yield held
