"""
Memory-Aware Mixin for Agents

Provides standard memory interface for all agents using Mem0.
Handles context retrieval, memory updates, and lifecycle management.
"""

import asyncio
import logging
from contextlib import contextmanager
from contextvars import ContextVar
from typing import (
    Any,
    Callable,
    Dict,
    Iterator,
    List,
    Mapping,
    NamedTuple,
    Optional,
    Tuple,
)

from opentelemetry import trace as _otel_trace

from cogniverse_agents.background_memory_writes import get_background_memory_writer
from cogniverse_core.agents.base import ConfigManagerAware
from cogniverse_core.memory.manager import (
    Mem0MemoryManager,
    MemoryManagerDroppedError,
)
from cogniverse_foundation.common.tenant_utils import canonical_tenant_id
from cogniverse_foundation.config.text_embedding import (
    DEFAULT_TEXT_EMBEDDING_MODEL,
)

logger = logging.getLogger(__name__)

TENANT_INSTRUCTIONS_LOADED = "loaded"
TENANT_INSTRUCTIONS_NONE = "none"
TENANT_INSTRUCTIONS_UNAVAILABLE = "unavailable"
TENANT_INSTRUCTIONS_SPAN_ATTRIBUTE = "enrichment.tenant_instructions"

# Per-request state lives in ContextVars, NOT instance attributes: the dispatcher
# caches and SHARES one agent instance across requests (e.g. _get_search_agent
# shares one SearchAgent per tenant profile across that tenant's requests), so
# storing the per-request tenant / artefact overlay / session id on the instance
# let concurrent requests overwrite each other (request bleed — one tenant's
# query-rewrite prompt enriched with another tenant's private instructions).
# ContextVars are isolated per asyncio task (and copied into asyncio.to_thread),
# so each in-flight request sees only its own value on the shared agent.
_DISPATCHED_ARTEFACT: ContextVar[Optional[Dict[str, Any]]] = ContextVar(
    "cogniverse_dispatched_artefact", default=None
)
_MEMORY_SESSION_ID: ContextVar[Optional[str]] = ContextVar(
    "cogniverse_memory_session_id", default=None
)
_MEMORY_TENANT_ID: ContextVar[Optional[str]] = ContextVar(
    "cogniverse_memory_tenant_id", default=None
)
_REQUEST_LEARNS: ContextVar[bool] = ContextVar(
    "cogniverse_request_learns", default=True
)

# False in a request's context: answer it, and keep nothing it teaches.
LEARN_CONTEXT_KEY = "learn"


def request_learns() -> bool:
    """Whether what the current request finds out may be kept: its outcome in
    agent memory, its workflow, its answer in the wiki."""
    return _REQUEST_LEARNS.get()


@contextmanager
def request_learning(learn: bool) -> Iterator[None]:
    """Bind ``request_learns`` for the block."""
    before = _REQUEST_LEARNS.get()
    _REQUEST_LEARNS.set(learn)
    try:
        yield
    finally:
        _REQUEST_LEARNS.set(before)


def learning_from(context: Mapping[str, Any]) -> bool:
    """Whether a request with ``context`` learns: its own ``learn``, else that
    of the request it is made in. A request made in one that does not learn
    does not either.

    Raises:
        ValueError: ``context["learn"]`` is not a boolean.
    """
    learn = context.get(LEARN_CONTEXT_KEY, True)
    if not isinstance(learn, bool):
        raise ValueError(
            f"context['{LEARN_CONTEXT_KEY}'] must be true or false, got {learn!r}"
        )
    return learn and request_learns()


class MemoryBinding(NamedTuple):
    """The memory an agent reads and writes for one tenant."""

    memory_manager: Optional[Mem0MemoryManager]
    agent_name: Optional[str]
    tenant_id: Optional[str]


# A background write carries the binding its request resolved: (agent, binding).
_PINNED_BINDING: ContextVar[Optional[Tuple["MemoryAwareMixin", MemoryBinding]]] = (
    ContextVar("cogniverse_pinned_memory_binding", default=None)
)


def _tenant_key(tenant_id: str) -> str:
    try:
        return canonical_tenant_id(tenant_id)
    except ValueError:
        return tenant_id


def clear_request_tenant() -> None:
    """Clear the request-scoped tenant bound by ``set_tenant_for_context``.

    The dispatcher calls this when a dispatch completes, so a later caller on
    the same context (a worker draining jobs sequentially, a sync caller on
    the main thread) never inherits the previous request's tenant. Instance
    attributes are left alone — they are the deliberate fallback for callers
    that bind a tenant directly.
    """
    _MEMORY_TENANT_ID.set(None)


class MemoryAwareMixin(ConfigManagerAware):
    """
    Mixin class that adds memory capabilities to agents.

    Usage:
        class MyAgent(MemoryAwareMixin, BaseAgent):
            def __init__(self):
                super().__init__()
                self.initialize_memory("my_agent")

            def process_query(self, query):
                # Get relevant context from memory
                context = self.get_relevant_context(query)

                # Process with context
                result = self._process_with_context(query, context)

                # Update memory
                self.update_memory(f"Processed query: {query}")

                return result
    """

    # Status of the last completed enrichment on this instance. Diagnostic
    # only: agent instances are shared across concurrent requests, so the
    # per-request truth is the span attribute set by inject_context_into_prompt.
    last_tenant_instructions_status: Optional[str] = None

    # Whether ``get_strategies`` reads the strategies learned for this agent.
    # An agent whose prompt takes none sets it False.
    reads_strategies: bool = True

    def __init__(self, **kwargs):
        """Initialize memory-aware mixin.

        Accepts **kwargs to work with cooperative multiple inheritance (MRO).
        """
        super().__init__(**kwargs)

        # One binding per tenant this instance has initialized; a shared agent
        # serves several, so reads resolve the request's tenant through
        # _request_memory_binding rather than whichever tenant bound last.
        self._memory_bindings: Dict[str, MemoryBinding] = {}
        self._memory_default_binding = MemoryBinding(None, None, None)
        self._memory_initialized: bool = False
        # opt-in federated read. When set, get_relevant_context
        # pulls from both tenant and the org trunk and dedups by
        # subject_key. Off by default (tenant-only reads).
        self._memory_federation_enabled: bool = False
        self._tenant_memory: Optional[Callable[[str], Mem0MemoryManager]] = None
        # Per-request session id + dispatched artefact overlay live in
        # module-level ContextVars (see top of file), not instance attrs, so a
        # dispatcher-shared agent instance doesn't bleed one request's state
        # into another. The dispatcher sets them per request via
        # ``set_session_id`` / ``set_dispatched_artefact``.

    def set_tenant_for_context(self, tenant_id: str) -> None:
        """Set the per-request tenant for instruction injection + memory reads.

        Writes a request-scoped ContextVar (isolated per asyncio task and copied
        into ``asyncio.to_thread`` workers) so a dispatcher-shared agent instance
        — one SearchAgent per profile serves every tenant — never bleeds one
        request's tenant into a concurrent request's offloaded reads. The
        instance attribute is kept in lock-step for non-request callers that read
        it directly (the knowledge router, ``initialize_memory``, tests).
        """
        _MEMORY_TENANT_ID.set(tenant_id)
        default = self.__dict__.get(
            "_memory_default_binding", MemoryBinding(None, None, None)
        )
        if default.tenant_id is None:
            # A manager assigned without a tenant takes this one.
            self._memory_default_binding = default._replace(tenant_id=tenant_id)
        elif _tenant_key(default.tenant_id) != _tenant_key(tenant_id):
            self._memory_default_binding = self.__dict__.get(
                "_memory_bindings", {}
            ).get(
                _tenant_key(tenant_id),
                MemoryBinding(None, default.agent_name, tenant_id),
            )

    def bind_tenant_memory(
        self, tenant_memory: Callable[[str], Mem0MemoryManager]
    ) -> None:
        """Take the runtime's way to a tenant's manager with its store built.
        The agent reads the org trunk through it, and takes its own tenant's
        manager again once the registry has dropped the one it was bound to."""
        self._tenant_memory = tenant_memory

    def _request_memory_binding(self) -> MemoryBinding:
        """The binding of one memory operation (``_resolved_memory_binding``),
        with the tenant's current manager when the registry dropped the one
        bound and ``bind_tenant_memory`` gave the way to it."""
        binding = self._resolved_memory_binding()
        manager = binding.memory_manager
        tenant_memory = self.__dict__.get("_tenant_memory")
        if manager is None or tenant_memory is None or binding.tenant_id is None:
            return binding
        try:
            manager.holds_store()
            return binding
        except MemoryManagerDroppedError:
            current = binding._replace(memory_manager=tenant_memory(binding.tenant_id))
        self.__dict__.setdefault("_memory_bindings", {})[
            _tenant_key(binding.tenant_id)
        ] = current
        default = self.__dict__.get("_memory_default_binding")
        if default is not None and default.memory_manager is manager:
            self._memory_default_binding = default._replace(
                memory_manager=current.memory_manager
            )
        return current

    def _resolved_memory_binding(self) -> MemoryBinding:
        """Manager, agent name and tenant for one memory operation, together.

        A background write's pinned binding first. With a request tenant, the
        binding made for that tenant (by ``initialize_memory`` or assignment),
        carrying the request's tenant id, and no memory rather than another
        tenant's. Without one, the instance's only binding; an instance bound
        to several tenants cannot tell whose memory is meant and gets none.
        """
        pinned = _PINNED_BINDING.get()
        if pinned is not None and pinned[0] is self:
            return pinned[1]
        default = self.__dict__.get(
            "_memory_default_binding", MemoryBinding(None, None, None)
        )
        tenant_id = _MEMORY_TENANT_ID.get()
        if tenant_id is None:
            if len(self.__dict__.get("_memory_bindings", {})) > 1:
                self._warn_no_request_tenant(default.agent_name)
                return MemoryBinding(None, default.agent_name, None)
            return default
        key = _tenant_key(tenant_id)
        bound = self.__dict__.get("_memory_bindings", {}).get(key)
        if bound is not None:
            return bound._replace(tenant_id=tenant_id)
        if default.tenant_id is None or _tenant_key(default.tenant_id) == key:
            return default._replace(tenant_id=tenant_id)
        return MemoryBinding(None, default.agent_name, tenant_id)

    def _warn_no_request_tenant(self, agent_name: Optional[str]) -> None:
        if self.__dict__.get("_memory_ambiguity_warned"):
            return
        self._memory_ambiguity_warned = True
        logger.warning(
            "Memory for agent %s skipped: it is bound to tenants %s and the "
            "call carries no request tenant",
            agent_name or type(self).__name__,
            sorted(self.__dict__.get("_memory_bindings", {})),
        )

    def _rebind_default(self, **fields: Any) -> None:
        current = self.__dict__.get(
            "_memory_default_binding", MemoryBinding(None, None, None)
        )
        self._memory_default_binding = current._replace(**fields)

    @property
    def memory_manager(self) -> Optional[Mem0MemoryManager]:
        return self._request_memory_binding().memory_manager

    @memory_manager.setter
    def memory_manager(self, manager: Optional[Mem0MemoryManager]) -> None:
        self._rebind_default(memory_manager=manager)

    @property
    def _memory_agent_name(self) -> Optional[str]:
        return self._request_memory_binding().agent_name

    @_memory_agent_name.setter
    def _memory_agent_name(self, agent_name: Optional[str]) -> None:
        self._rebind_default(agent_name=agent_name)

    @property
    def _memory_tenant_id(self) -> Optional[str]:
        return self._request_memory_binding().tenant_id

    @_memory_tenant_id.setter
    def _memory_tenant_id(self, tenant_id: Optional[str]) -> None:
        self._rebind_default(tenant_id=tenant_id)

    def _current_memory_tenant_id(self) -> Optional[str]:
        """The tenant of the binding ``_request_memory_binding`` resolves."""
        return self._request_memory_binding().tenant_id

    def set_session_id(self, session_id: Optional[str]) -> None:
        """Set or clear the per-request session id.

        When set, ``update_memory`` auto-stamps ``metadata["session_id"]``
        on writes that don't already carry one. Pass ``None`` to clear
        (the dispatcher does this after each request).
        """
        if session_id is not None and (
            not isinstance(session_id, str) or not session_id.strip()
        ):
            raise ValueError("session_id must be a non-empty string or None")
        _MEMORY_SESSION_ID.set(session_id)

    def get_session_id(self) -> Optional[str]:
        """Return the current request's session id (or None)."""
        return _MEMORY_SESSION_ID.get()

    def enable_org_trunk_federation(self, enabled: bool = True) -> None:
        """Toggle the federated read path on this agent.

        When enabled, ``get_relevant_context`` queries both the tenant
        and the org trunk and dedups by ``subject_key`` (tenant wins).
        Agents that should always see org-trunk knowledge in their
        retrieval (read-shaped agents like SearchAgent, audit, etc.)
        can flip this on at construction; write-heavy agents that
        should stay tenant-isolated leave it off.
        """
        self._memory_federation_enabled = bool(enabled)

    def initialize_memory(
        self,
        agent_name: str,
        tenant_id: str,
        embedder_base_url: str,
        *,
        llm_model: str,
        llm_base_url: str,
        backend_host: str = "localhost",
        backend_port: int = 8080,
        embedding_model: str = DEFAULT_TEXT_EMBEDDING_MODEL,
        llm_api_key: Optional[str] = None,
        config_manager=None,
        schema_loader=None,
        backend_config_port: Optional[int] = None,
        auto_create_schema: bool = True,
    ) -> bool:
        """
        Initialize memory for this agent.

        Args:
            agent_name: Name of the agent
            tenant_id: Tenant identifier (REQUIRED - no default)
            embedder_base_url: OpenAI-compatible /v1/embeddings endpoint of
                the service that serves ``embedding_model``.
            llm_model: LLM model name for memory extraction (REQUIRED - must
                come from llm_config.primary, no fallback default).
            llm_base_url: OpenAI-compatible LLM endpoint (REQUIRED). ``/v1``
                suffix added automatically when missing.
            backend_host: Backend endpoint host
            backend_port: Backend endpoint port
            embedding_model: Embedding model name for memory search
            llm_api_key: Explicit key for ``llm_base_url``; None resolves
                the shared inference bearer exactly as ``create_dspy_lm`` does.
            config_manager: ConfigManager instance (REQUIRED for dependency injection)
            schema_loader: SchemaLoader instance (REQUIRED for dependency injection)
            backend_config_port: Backend config endpoint port (default: 19071)
            auto_create_schema: Auto-deploy tenant schema if not exists

        Returns:
            Success status

        Raises:
            ValueError: If tenant_id is empty or None
        """
        if not tenant_id:
            raise ValueError("tenant_id is required - no default tenant")

        try:
            memory_manager = Mem0MemoryManager(tenant_id=tenant_id)

            if memory_manager.memory is None:
                # wire the knowledge_registry so add_memory enforces
                # provenance_required + auto-attaches initial trust, AND
                # get_relevant_context applies trust ranking + per-schema
                # contradiction reconciliation. Without this kwarg the
                # schema enforcement code is gated off in production
                # (the registry stays None and every check short-circuits).
                from cogniverse_core.memory.schema import build_default_registry

                memory_manager.initialize(
                    backend_host=backend_host,
                    backend_port=backend_port,
                    llm_model=llm_model,
                    embedding_model=embedding_model,
                    llm_base_url=llm_base_url,
                    llm_api_key=llm_api_key,
                    embedder_base_url=embedder_base_url,
                    base_schema_name="agent_memories",
                    auto_create_schema=auto_create_schema,
                    config_manager=config_manager,
                    schema_loader=schema_loader,
                    backend_config_port=backend_config_port,
                    knowledge_registry=build_default_registry(),
                )

            binding = MemoryBinding(memory_manager, agent_name, tenant_id)
            self.__dict__.setdefault("_memory_bindings", {})[_tenant_key(tenant_id)] = (
                binding
            )
            self._memory_default_binding = binding
            self._memory_initialized = True
            logger.info(f"Memory initialized for {agent_name} (tenant: {tenant_id})")

            return True

        except Exception as e:
            logger.error(f"Failed to initialize memory for {agent_name}: {e}")
            return False

    def is_memory_enabled(self) -> bool:
        """Check if memory is enabled and initialized.

        Uses getattr with defaults so subclasses with broken cooperative
        __init__ chains (where MemoryAwareMixin.__init__ never ran) still
        report False instead of raising AttributeError.
        """
        return bool(
            getattr(self, "_memory_initialized", False)
            and getattr(self, "memory_manager", None) is not None
        )

    def set_dispatched_artefact(self, overlay: Optional[Dict[str, Any]]) -> None:
        """Receive the per-request artefact overlay from the dispatcher.

        The dispatcher's :meth:`AgentDispatcher.resolve_artefact_for_request`
        produces a dict like
        ``{"prompts": {...}, "served_from": "canary"|"active"|"default",
        "version": int|None, "variant_id": str}`` reflecting the canary +
        variant decision for THIS request. Without this method, that
        decision was stashed in the dispatch context but no agent ever
        read it — the canary state machine and the variant-selection
        admin endpoint were both write-only black holes.

        Stored in a per-request ContextVar (not an instance attr) so a
        dispatcher-shared agent doesn't leak one request's overlay to another;
        ``get_dispatched_artefact`` / ``get_dispatched_prompts`` read it back.
        """
        _DISPATCHED_ARTEFACT.set(overlay)

    def get_dispatched_artefact(self) -> Optional[Dict[str, Any]]:
        """Return this request's full dispatched artefact overlay, if any."""
        return _DISPATCHED_ARTEFACT.get()

    def get_dispatched_prompts(self) -> Optional[Dict[str, str]]:
        """Return the dispatcher-supplied prompts for this request, if any.

        Returns None when no overlay was supplied. Agents
        that want to honor canary / variant selection call this before
        their own ``_load_artifact()`` and prefer the overlay when set.
        """
        overlay = _DISPATCHED_ARTEFACT.get()
        if isinstance(overlay, dict):
            prompts = overlay.get("prompts")
            if isinstance(prompts, dict):
                return prompts
        return None

    def get_relevant_context(
        self,
        query: str,
        top_k: Optional[int] = 5,
        min_score: Optional[float] = None,
    ) -> Optional[str]:
        """
        Get relevant context from memory for a query: ``relevant_memories``
        as one numbered text.

        Returns:
            Formatted context string or None
        """
        memories = self.relevant_memories(query, top_k, min_score)
        if not memories:
            return None
        return "\n\n".join(f"{i}. {text}" for i, text in enumerate(memories, 1))

    def relevant_memories(
        self,
        query: str,
        top_k: Optional[int] = 5,
        min_score: Optional[float] = None,
        memory_name: Optional[str] = None,
    ) -> List[str]:
        """
        The memories nearest a query, nearest first; none when memory is not
        initialized or nothing matches. A failed search raises.

        When ``self._memory_federation_enabled`` is True (and a
        knowledge_registry is wired on the underlying manager), the
        retrieval queries BOTH the tenant's own memories AND the org
        trunk, dedups by ``subject_key`` (tenant overlay wins), and
        applies trust + reconciliation across the union: an agent
        reading "what do we know about X" sees both tenant-private
        knowledge and any org-shared trunk knowledge in one pass.

        When the flag is unset (default), behaviour is the
        tenant-only path.

        Args:
            query: Query to search memory for
            top_k: Number of results to retrieve
            min_score: The least score a memory is read with
                (``Mem0MemoryManager.search_memory``)
            memory_name: The memory of the tenant to read when it is not the
                agent's own
        """
        if not self.is_memory_enabled():
            return []

        binding = self._request_memory_binding()
        if not binding.agent_name or not binding.memory_manager:
            return []
        if memory_name is not None:
            binding = binding._replace(agent_name=memory_name)

        try:
            results = binding.memory_manager.search_memory(
                query=query,
                tenant_id=binding.tenant_id,
                agent_name=binding.agent_name,
                top_k=top_k,
                min_score=min_score,
            )

            # federate across tenant + org trunk when enabled. Both sides
            # use semantic search — the trunk via its own per-tenant
            # manager, so the query's relevance ranks trunk hits too and
            # only top_k rows cross the wire instead of the whole trunk
            # corpus. Then dedup by subject_key with tenant winning, and
            # let _apply_trust_and_reconcile do its thing on the union.
            if getattr(self, "_memory_federation_enabled", False):
                results = self._federate_with_org_trunk(
                    query, results, top_k or 5, binding, min_score
                )

            if not results:
                return []

            # apply trust ranking and per-schema reconciliation when
            # a knowledge registry is wired into the manager. Code
            # paths that don't set ``_knowledge_registry`` see no behaviour
            # change (the helpers no-op on missing trust/contradiction).
            results = self._apply_trust_and_reconcile(results, binding)

            logger.info(f"Retrieved {len(results)} memories for {binding.agent_name}")

            return [
                result.get("memory", result.get("text", str(result)))
                for result in results
            ]

        except Exception as e:
            logger.error(f"Failed to get relevant context: {e}")
            raise

    def _federate_with_org_trunk(
        self,
        query: str,
        tenant_results: List[Dict[str, Any]],
        top_k: int,
        binding: Optional[MemoryBinding] = None,
        min_score: Optional[float] = None,
    ) -> List[Dict[str, Any]]:
        """Merge tenant search hits with org-trunk memories, tenant wins on subject.

        The org trunk is searched through its own manager, built by
        ``bind_tenant_memory``'s way when the agent has one; an org without a
        trunk partition leaves the tenant's hits as they are.
        """
        binding = binding or self._request_memory_binding()
        registry = getattr(binding.memory_manager, "_knowledge_registry", None)
        if registry is None:
            # Federation requires the schema layer (sensitivity gating,
            # reconciliation policies); without it we can't honor
            # federation semantics. Return tenant results unchanged.
            return tenant_results

        from cogniverse_core.memory.federation import (
            _subject_key as _fed_subject_key,
        )
        from cogniverse_core.memory.federation import (
            org_trunk_tenant_id,
        )
        from cogniverse_core.memory.manager import Mem0MemoryManager

        trunk_tenant = org_trunk_tenant_id(binding.tenant_id)
        tenant_memory = self.__dict__.get("_tenant_memory")
        if tenant_memory is not None:
            trunk_mm = tenant_memory(trunk_tenant)
            if not trunk_mm.tenant_partition_schema_exists(
                canonical_tenant_id(trunk_tenant)
            ):
                return tenant_results
        else:
            trunk_mm = Mem0MemoryManager(trunk_tenant)
            if not getattr(trunk_mm, "memory", None):
                # An agent no runtime built reads the trunk only when
                # something else initialised its manager.
                return tenant_results

        trunk_rows = trunk_mm.search_memory(
            query=query,
            tenant_id=trunk_tenant,
            agent_name=binding.agent_name,
            top_k=top_k,
            min_score=min_score,
        )

        # Tag origin so downstream consumers can
        # see which side a hit came from.
        for r in tenant_results:
            r.setdefault("_federation_origin", "tenant")
        for r in trunk_rows:
            r.setdefault("_federation_origin", "org_trunk")

        # Dedup: tenant hits come first, so they win on subject collision.
        chosen: Dict[str, Dict[str, Any]] = {}
        unsubjected: List[Dict[str, Any]] = []
        for row in tenant_results + trunk_rows:
            subject = _fed_subject_key(row)
            if not subject:
                unsubjected.append(row)
                continue
            if subject in chosen:
                continue
            chosen[subject] = row

        merged = list(chosen.values()) + unsubjected
        # Cap the union to top_k so downstream prompt budgets stay
        # predictable; trust ranking happens after this in
        # _apply_trust_and_reconcile.
        return merged[: max(top_k, len(tenant_results))]

    def _apply_trust_and_reconcile(
        self,
        results: List[Dict[str, Any]],
        binding: Optional[MemoryBinding] = None,
    ) -> List[Dict[str, Any]]:
        """Re-rank by trust × confidence and reconcile per-schema.

        Composes:
          * :func:`rank_with_trust` — moves high-trust hits to the
            top so the agent's prompt sees them first;
          * :class:`ContradictionDetector` + :func:`reconcile` — when
            two hits on the same ``subject_key`` disagree, the schema's
            ``contradiction_policy`` decides which survive.

        Behaviour matrix:
          * No knowledge_registry on the underlying manager → return
            ``results`` unchanged.
          * Hits without trust → still ranked, but their trust defaults
            to 0.5 inside ``rank_with_trust`` so they sort fairly.
          * Hits with the same subject_key but distinct content → grouped
            into a ConflictSet and reconciled per the schema's policy.
        """
        binding = binding or self._request_memory_binding()
        registry = getattr(binding.memory_manager, "_knowledge_registry", None)
        if registry is None:
            return results

        from cogniverse_core.memory.contradiction import (
            ContradictionDetector,
            reconcile,
        )
        from cogniverse_core.memory.schema import ContradictionPolicy
        from cogniverse_core.memory.trust import rank_with_trust

        ranked = rank_with_trust(results)

        # Group hits by metadata.kind so each kind's reconciliation policy
        # applies independently. Hits without a kind fall through.
        by_kind: Dict[str, List[Dict[str, Any]]] = {}
        unkinded: List[Dict[str, Any]] = []
        for r in ranked:
            meta = r.get("metadata") or {}
            kind = meta.get("kind") if isinstance(meta, dict) else None
            if kind:
                by_kind.setdefault(kind, []).append(r)
            else:
                unkinded.append(r)

        out: List[Dict[str, Any]] = list(unkinded)
        detector = ContradictionDetector()
        for kind, group in by_kind.items():
            try:
                schema = registry.get(kind)
                policy = schema.contradiction_policy
            except Exception:
                policy = ContradictionPolicy.LATEST_WINS
            conflicts = detector.detect(group)
            if not conflicts:
                out.extend(group)
                continue
            out.extend(reconcile(group, policy))
        return out

    def update_memory(
        self,
        content: str,
        metadata: Optional[Dict[str, Any]] = None,
        infer: bool = True,
    ) -> bool:
        """
        Add content to agent's memory

        Args:
            content: Content to store
            metadata: Optional metadata
            infer: If True (default), Mem0 runs an LLM extraction pass
                before storing. Pass ``infer=False`` to store verbatim
                when content is already a curated factual statement —
                this avoids empty results from small local LLMs that
                can't reliably extract facts from short sentences.

        Returns:
            Success status
        """
        if not self.is_memory_enabled():
            return False

        binding = self._request_memory_binding()
        if not binding.agent_name or not binding.memory_manager:
            return False

        # Auto-stamp the per-request session id onto metadata when set,
        # so EPHEMERAL_SESSION-kind writes don't have to pass session_id
        # explicitly and the schema's session-membership check passes.
        session_id = _MEMORY_SESSION_ID.get()
        if session_id is not None:
            metadata = dict(metadata or {})
            metadata.setdefault("session_id", session_id)

        try:
            memory_id = binding.memory_manager.add_memory(
                content=content,
                tenant_id=binding.tenant_id,
                agent_name=binding.agent_name,
                metadata=metadata,
                infer=infer,
            )

            if memory_id:
                logger.debug(f"Updated memory for {binding.agent_name}: {memory_id}")
                return True

            return False

        except Exception as e:
            logger.error(
                "Failed to update memory for tenant %s agent %s: %s",
                binding.tenant_id,
                binding.agent_name,
                e,
            )
            return False

    def get_memory_state(self) -> Optional[Dict[str, Any]]:
        """
        Get current memory state

        Returns:
            Memory state dictionary with stats or None
        """
        if not self.is_memory_enabled():
            return None

        binding = self._request_memory_binding()
        if not binding.agent_name or not binding.memory_manager:
            return None

        try:
            return binding.memory_manager.get_memory_stats(
                tenant_id=binding.tenant_id,
                agent_name=binding.agent_name,
            )

        except Exception as e:
            logger.error(f"Failed to get memory state: {e}")
            return None

    def get_memory_stats(self) -> Optional[Dict[str, Any]]:
        """Return memory stats — delegates to get_memory_state()."""
        return self.get_memory_state()

    def clear_memory(self) -> bool:
        """
        Clear all memory for this agent

        Returns:
            Success status
        """
        if not self.is_memory_enabled():
            return False

        binding = self._request_memory_binding()
        if not binding.agent_name or not binding.memory_manager:
            return False

        try:
            success = binding.memory_manager.clear_agent_memory(
                tenant_id=binding.tenant_id,
                agent_name=binding.agent_name,
            )

            if success:
                logger.info(f"Cleared memory for {binding.agent_name}")

            return success

        except Exception as e:
            logger.error(f"Failed to clear memory: {e}")
            return False

    def get_strategies(self, query: str, top_k: int = 5) -> Optional[str]:
        """Retrieve learned strategies relevant to a query.

        Performs two-level retrieval (org + user) via StrategyLearner
        and returns formatted strategies for agent context injection.

        Args:
            query: Query to find relevant strategies for
            top_k: Number of strategies to retrieve

        Returns:
            Formatted strategy text or None
        """
        if not self.reads_strategies or not self.is_memory_enabled():
            return None

        from cogniverse_agents.optimizer.strategy_learner import StrategyLearner

        binding = self._request_memory_binding()
        learner = StrategyLearner(
            memory_manager=binding.memory_manager,
            tenant_id=binding.tenant_id,
        )
        strategies = learner.get_strategies_for_agent(
            query=query,
            agent_name=binding.agent_name,
            top_k=top_k,
        )
        if strategies:
            return StrategyLearner.format_strategies_for_context(strategies)
        return None

    def _get_tenant_instructions(self) -> tuple[Optional[str], str]:
        """Load tenant instructions from ConfigStore.

        Returns ``(text, status)`` with status one of
        ``TENANT_INSTRUCTIONS_LOADED`` / ``_NONE`` / ``_UNAVAILABLE`` so a
        ConfigStore outage is distinguishable from a tenant that has no
        instructions.
        """
        tenant_id = self._current_memory_tenant_id()
        if not tenant_id:
            return None, TENANT_INSTRUCTIONS_NONE
        # Outside the try: an unbound manager is a construction bug and must
        # surface as one, not as a degraded read.
        cm = self.config_manager
        try:
            import json

            value = cm.get_tenant_instructions_config(tenant_id)
            text: Optional[str] = None
            if isinstance(value, dict):
                text = value.get("text", "") or None
            elif isinstance(value, str) and value:
                try:
                    text = json.loads(value).get("text", "") or None
                except (json.JSONDecodeError, AttributeError):
                    text = value or None
            if text:
                return text, TENANT_INSTRUCTIONS_LOADED
            return None, TENANT_INSTRUCTIONS_NONE
        except Exception as exc:  # noqa: BLE001 — mark degraded, don't fail dispatch
            # Tenant instructions feed the LLM prompt; the UNAVAILABLE status
            # marks the degraded call on the agent and the active span so an
            # outage is distinguishable from a tenant with no instructions.
            logger.warning(
                "Tenant-instruction fetch failed for tenant %s: %s",
                getattr(self, "tenant_id", "?"),
                exc,
            )
            return None, TENANT_INSTRUCTIONS_UNAVAILABLE

    def inject_context_into_prompt(self, prompt: str, query: str) -> str:
        """
        Inject tenant instructions, learned strategies, and memory context
        into a prompt.

        Instructions are always loaded (from ConfigStore, no memory needed).
        Strategies and memory context require memory to be initialized. The
        instruction fetch status (loaded / none / unavailable) is recorded on
        ``last_tenant_instructions_status`` and as the span attribute
        ``enrichment.tenant_instructions`` on the active span.
        """
        instructions, instructions_status = self._get_tenant_instructions()
        self.last_tenant_instructions_status = instructions_status
        _otel_trace.get_current_span().set_attribute(
            TENANT_INSTRUCTIONS_SPAN_ATTRIBUTE, instructions_status
        )

        context = None
        strategies = None
        if self.is_memory_enabled():
            context = self.get_relevant_context(query)
            strategies = self.get_strategies(query)

        if not context and not strategies and not instructions:
            return prompt

        parts = [prompt]

        if instructions:
            parts.append(f"## Tenant Instructions\n{instructions}")

        if strategies:
            parts.append(strategies)

        if context:
            parts.append(f"## Relevant Context from Memory:\n{context}")

        parts.append(f"## Current Query:\n{query}")

        return "\n\n".join(parts)

    async def inject_context_into_prompt_async(self, prompt: str, query: str) -> str:
        """Async wrapper: offload the sync ConfigStore + mem0 reads off the loop.

        inject_context_into_prompt does 3-6 blocking Vespa/mem0 round-trips
        (tenant instructions, relevant context, strategies). Called inline from
        an async _process_impl it stalls the whole event loop — and every other
        in-flight request — for the duration. ContextVars set on the current
        task are copied into the to_thread worker, so per-request tenant/session
        state still resolves correctly inside the offloaded call.
        """
        return await asyncio.to_thread(self.inject_context_into_prompt, prompt, query)

    def write_memory_in_background(
        self, write: Callable[..., Any], /, *args: Any, **kwargs: Any
    ) -> bool:
        """Queue ``write(*args, **kwargs)`` on the shared background writer.

        For memory writes the response does not need, such as
        ``remember_success``. Returns False when the request does not learn
        (``request_learns``), and when the writer's queue is full and the
        write was dropped (logged).
        """
        if not request_learns():
            return False
        binding = self._request_memory_binding()

        def pinned_write() -> Any:
            # A shared agent may be rebound to another tenant by the time
            # this runs; the write keeps the binding its request resolved.
            _MEMORY_TENANT_ID.set(binding.tenant_id)
            _PINNED_BINDING.set((self, binding))
            return write(*args, **kwargs)

        return get_background_memory_writer().submit(
            pinned_write,
            tenant_id=binding.tenant_id,
            agent_name=binding.agent_name or type(self).__name__,
        )

    def remember_success(
        self,
        query: str,
        result: Any,
        metadata: Optional[Dict[str, Any]] = None,
        infer: bool = False,
    ) -> bool:
        """
        Remember a successful interaction

        Args:
            query: The query that was successful
            result: The result that was produced
            metadata: Optional metadata about the success
            infer: Passed through to ``update_memory``. The outcome statement
                is stored as written by default.

        Returns:
            Success status
        """
        if not self.is_memory_enabled():
            return False

        success_content = (
            f"SUCCESS - Successfully answered: {query}. The answer was: {result}"
        )

        return self.update_memory(success_content, metadata, infer=infer)

    def remember_failure(
        self,
        query: str,
        error: str,
        metadata: Optional[Dict[str, Any]] = None,
        infer: bool = False,
    ) -> bool:
        """
        Remember a failed interaction to avoid repeating mistakes

        Args:
            query: The query that failed
            error: Error message or description
            metadata: Optional metadata about the failure
            infer: Passed through to ``update_memory``. The outcome statement
                is stored as written by default.

        Returns:
            Success status
        """
        if not self.is_memory_enabled():
            return False

        failure_content = (
            f"FAILURE - Failed attempt: {query}. Error encountered: {error}"
        )

        return self.update_memory(failure_content, metadata, infer=infer)

    def get_memory_summary(self) -> Dict[str, Any]:
        """
        Get summary of memory status

        Returns:
            Summary dictionary
        """
        binding = self._request_memory_binding()
        summary = {
            "enabled": self.is_memory_enabled(),
            "agent_name": binding.agent_name,
            "tenant_id": binding.tenant_id,
            "initialized": self._memory_initialized,
        }

        if self.is_memory_enabled():
            memory_state = self.get_memory_state()
            if memory_state:
                summary["total_memories"] = memory_state.get("total_memories", 0)

        return summary
