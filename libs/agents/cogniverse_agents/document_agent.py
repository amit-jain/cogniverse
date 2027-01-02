"""
Document Analysis Agent with Dual Strategy

Implements two parallel approaches for document search:
1. Visual Strategy (ColPali): Treats document pages as images
2. Text Strategy: Traditional text extraction + semantic embeddings

Enables comparison and auto-strategy selection based on query type.
"""

import asyncio
import logging
from typing import Any, Callable, Dict, List, Optional, Tuple

import dspy
from pydantic import Field

from cogniverse_agents.memory_aware_mixin import MemoryAwareMixin
from cogniverse_agents.search.second_pass import (
    second_pass_depth,
    second_pass_order,
)
from cogniverse_agents.search.vespa_query import (
    VespaSearchError,
    maxsim_profile_ranking,
    maxsim_query_inputs,
    ranking_timeout_s,
    vespa_error_detail,
    vespa_hit_fields,
    vespa_search_children,
    vespa_search_post,
)
from cogniverse_agents.search_agent import _degraded_reason
from cogniverse_core.agents.a2a_agent import A2AAgent, A2AAgentConfig
from cogniverse_core.agents.base import AgentDeps, AgentInput, AgentOutput
from cogniverse_core.query.encoders import (
    EncoderUnavailableError,
    QueryEncoderFactory,
    encoder_fault,
    encoder_outage_errors,
    query_encoder_service,
)
from cogniverse_core.query.serving_pause import (
    ServingPausedError,
    current_serving_pause,
)
from cogniverse_core.registries.backend_registry import (
    get_backend_registry,
    leased_backend,
)
from cogniverse_foundation.telemetry.request_degradation import record_degradation
from cogniverse_foundation.telemetry.span_contract import (
    current_span_id,
    record_search_io_on_current_span,
)
from cogniverse_sdk.document import result_similarity
from cogniverse_vespa._yql import yql_quote

logger = logging.getLogger(__name__)

# Segmentation of a document profile that renders pages to images.
PAGE_SEGMENTATION = "DocumentVisualSegmentationStrategy"
# The document schemas' document_mapping.id: text windows and PDF pages of one
# source share it.
DOCUMENT_ID_FIELD = "document_id"
# Text windows read per query when a page's text is looked up, latest first: a
# page's own windows and the one before them fit in one read.
PAGE_TEXT_READ_ROWS = 8


class DocumentResult(AgentOutput):
    """Result from document search"""

    document_id: str = Field(..., description="Document identifier")
    document_url: str = Field(..., description="Document URL")
    title: str = Field(..., description="Document title")
    page_number: Optional[int] = Field(None, description="Page number")
    page_count: Optional[int] = Field(None, description="Total page count")
    document_type: str = Field("pdf", description="Document type")
    content_preview: str = Field("", description="Content preview")
    relevance_score: float = Field(0.0, description="Relevance score")
    strategy_used: str = Field("unknown", description="Strategy: visual, text, hybrid")
    similarity: Optional[Dict[str, Any]] = Field(
        None,
        description=(
            "How close the document's text window is to the query: the "
            "embedding model, the rank feature that measured it and its "
            "value; None for a document found by its pages only or by a "
            "ranking that reports none"
        ),
    )
    metadata: Dict[str, Any] = Field(
        default_factory=dict, description="Additional metadata"
    )


class DocumentSearchInput(AgentInput):
    """Type-safe input for document search"""

    query: str = Field(..., description="Search query")
    tenant_id: Optional[str] = Field(None, description="Tenant identifier")
    strategy: str = Field("auto", description="Strategy: visual, text, hybrid, auto")
    limit: int = Field(20, description="Number of results")


class DocumentSearchOutput(AgentOutput):
    """Type-safe output from document search"""

    results: List[DocumentResult] = Field(
        default_factory=list, description="Search results"
    )
    count: int = Field(0, description="Number of results")
    degraded_profiles: List[Dict[str, str]] = Field(
        default_factory=list,
        description="Document profiles whose search failed while the other "
        "one answered, as {profile, reason}",
    )
    span_id: Optional[str] = Field(
        None,
        description="Telemetry span id (16-hex) of this search, which a client "
        "annotates to rate its results; None when telemetry is off",
    )


class DocumentAgentDeps(AgentDeps):
    """Dependencies for document agent"""

    vespa_endpoint: str = Field("http://localhost:8080", description="Vespa endpoint")
    encoder_config: Any = Field(
        None,
        description="Merged config (ConfigUtils) supplying backend.profiles and "
        "inference_service_urls so query encoders route through the deployed "
        "sidecar. Required for search; without it encoder resolution fails loud.",
    )
    text_profile: Optional[str] = Field(
        None,
        description="The tenant's document text profile (ColBERT windows), or "
        "None when it searches no text profile.",
    )
    visual_profile: Optional[str] = Field(
        None,
        description="The tenant's document page profile (pages as images), or "
        "None when it searches no page profile.",
    )
    deployed_document_schemas: tuple[str, ...] = Field(
        (),
        description="Base schema names of text_profile and visual_profile "
        "deployed for this tenant. Strategy selection is restricted to these, "
        "so a search never queries a schema the tenant lacks.",
    )
    backend_type: str = Field("vespa", description="Backend type")
    backend_config: Dict[str, Any] = Field(
        default_factory=dict,
        repr=False,
        description="Merged backend config, including backend.profiles, that "
        "builds the shared search backend a single-vector page profile "
        "searches through.",
    )
    config_manager: Any = Field(
        None, repr=False, description="ConfigManager for the shared search backend"
    )
    schema_loader: Any = Field(
        None,
        repr=False,
        description="FilesystemSchemaLoader whose folder declares the time "
        "budget of each ranking. Required for search.",
    )
    enable_memory: bool = Field(False, description="Enable memory (requires Mem0)")
    memory_backend_host: Optional[str] = Field(
        None, description="Backend host for memory storage"
    )
    memory_backend_port: Optional[int] = Field(
        None, description="Backend port for memory storage"
    )
    memory_llm_model: Optional[str] = Field(
        None, description="LLM model for memory extraction"
    )
    memory_embedding_model: Optional[str] = Field(
        None, description="Embedding model for memory search"
    )
    memory_llm_base_url: Optional[str] = Field(
        None, description="LLM API base URL for memory"
    )
    memory_embedder_base_url: Optional[str] = Field(
        None, description="OAI /v1/embeddings URL of the text embedder"
    )
    memory_config_manager: Any = Field(None, description="ConfigManager for memory")
    memory_schema_loader: Any = Field(None, description="SchemaLoader for memory")


class DocumentAgent(
    MemoryAwareMixin,
    A2AAgent[DocumentSearchInput, DocumentSearchOutput, DocumentAgentDeps],
):
    """
    Type-safe document analysis and search with dual strategy support.
    Enhanced with memory capabilities for learning from search patterns.

    Implements both:
    - ColPali visual document understanding (page-as-image)
    - Traditional text extraction + semantic search

    Enables comparison and auto-strategy selection based on query type.
    """

    def __init__(self, deps: DocumentAgentDeps, port: int = 8007):
        """
        Initialize Document Agent with typed dependencies.

        Args:
            deps: Typed dependencies with tenant_id, vespa_endpoint, encoder_config
            port: A2A server port

        Raises:
            TypeError: If deps is not DocumentAgentDeps
            ValidationError: If deps fails Pydantic validation
        """
        # Note: MemoryAwareMixin is initialized via cooperative inheritance
        # in super().__init__() call later. Memory will be initialized after
        # calling initialize_memory() explicitly.

        # Create DSPy module
        class DocumentSearchSignature(dspy.Signature):
            query: str = dspy.InputField(desc="Document search query")
            strategy: str = dspy.InputField(
                desc="Search strategy: visual, text, hybrid, auto"
            )
            result: str = dspy.OutputField(desc="Search results")

        class DocumentSearchModule(dspy.Module):
            def __init__(self):
                super().__init__()

            def forward(self, query: str, strategy: str = "auto"):
                return dspy.Prediction(
                    result=f"Searching documents: {query} (strategy: {strategy})"
                )

        # Create A2A config
        config = A2AAgentConfig(
            agent_name="DocumentAgent",
            agent_description="Type-safe document search with visual and text strategies",
            capabilities=[
                "document_search",
                "visual_search",
                "text_search",
                "hybrid_search",
            ],
            port=port,
            version="1.0.0",
        )

        # Initialize A2A base
        super().__init__(deps=deps, config=config, dspy_module=DocumentSearchModule())

        if deps.enable_memory:
            for field in (
                "memory_backend_host",
                "memory_backend_port",
                "memory_llm_model",
                "memory_embedding_model",
                "memory_llm_base_url",
                "memory_embedder_base_url",
                "memory_config_manager",
                "memory_schema_loader",
            ):
                if getattr(deps, field) is None:
                    raise ValueError(
                        f"enable_memory=True but {field} is None — "
                        "all memory_* fields are required when memory is enabled"
                    )
            memory_initialized = self.initialize_memory(
                agent_name="document_agent",
                tenant_id=deps.tenant_id,
                backend_host=deps.memory_backend_host,
                backend_port=deps.memory_backend_port,
                llm_model=deps.memory_llm_model,
                embedding_model=deps.memory_embedding_model,
                llm_base_url=deps.memory_llm_base_url,
                embedder_base_url=deps.memory_embedder_base_url,
                config_manager=deps.memory_config_manager,
                schema_loader=deps.memory_schema_loader,
            )
            if memory_initialized:
                logger.info(
                    f"Memory initialized for document_agent (tenant: {deps.tenant_id})"
                )

        self._vespa_endpoint = deps.vespa_endpoint
        self._tenant_id = deps.tenant_id
        self._encoder_config = deps.encoder_config
        self._text_profile = deps.text_profile
        self._visual_profile = deps.visual_profile
        self._deployed_document_schemas = frozenset(deps.deployed_document_schemas)
        self._backend_type = deps.backend_type
        self._backend_config = dict(deps.backend_config or {})
        if deps.config_manager is not None:
            self.bind_config_manager(deps.config_manager)
        self.schema_loader = deps.schema_loader

        # Encoders resolve lazily through QueryEncoderFactory
        self._query_encoder = None
        self._text_query_encoder = None

        logger.info(
            f"Initialized DocumentAgent for tenant: {deps.tenant_id}, "
            f"visual profile: {deps.visual_profile}"
        )

    @property
    def query_encoder(self):
        """ColPali visual-search encoder, resolved through QueryEncoderFactory so
        the visual_profile's declared sidecar (inference_service_urls) is used.

        Building a bare local ColPaliQueryEncoder here ignored the deployed
        sidecar and raised "remote-only" for the ColQwen model in every
        deployment; the factory picks the right encoder type and wires the URL.
        """
        if self._query_encoder is None:
            self._query_encoder = QueryEncoderFactory.create_encoder(
                self._visual_profile, config=self._encoder_config
            )
        return self._query_encoder

    @property
    def text_query_encoder(self):
        """Encoder of a token-vector text profile, resolved through
        QueryEncoderFactory so the query is embedded by the service the profile
        declares. A profile with one vector per window is encoded by the shared
        backend instead (``_search_single_vector``)."""
        if self._text_query_encoder is None:
            self._text_query_encoder = QueryEncoderFactory.create_encoder(
                self._text_profile, config=self._encoder_config
            )
        return self._text_query_encoder

    async def search_documents(
        self,
        query: str,
        strategy: str = "auto",
        limit: int = 20,
        degraded: Optional[List[Dict[str, str]]] = None,
    ) -> List[DocumentResult]:
        """
        Search documents using specified or auto-selected strategy

        Args:
            query: User query
            strategy: "visual", "text", "hybrid", or "auto"
            limit: Number of results
            degraded: Takes ``{profile, reason}`` of the profile whose search
                failed while the other one answered

        An automatic strategy that picked one of two deployed profiles
        searches the other one when that search fails; a strategy the caller
        named raises.

        Returns:
            List of DocumentResult with relevance scores
        """
        logger.info(f"🔍 Searching documents: query='{query}', strategy={strategy}")

        # Retrieve relevant search patterns from memory
        if self.is_memory_enabled():
            memory_context = await asyncio.to_thread(
                self.get_relevant_context, query, top_k=3
            )
            if memory_context:
                logger.info(f"📚 Retrieved memory context for query: {query[:50]}...")

        # Auto-select strategy if needed
        automatic = strategy == "auto"
        if automatic:
            strategy = self._select_strategy(query)
            selected = self._strategy_schemas().get(strategy)
            if selected not in self._deployed_document_schemas:
                strategy = "hybrid"
            logger.info(f"📊 Auto-selected strategy: {strategy}")

        strategy = self._deployed_strategy(strategy)
        try:
            depth = second_pass_depth(self._encoder_config, "document", limit)
            if strategy == "hybrid":
                results = await self._search_hybrid(query, depth, degraded)
            elif automatic and self._both_deployed():
                strategy, results = await self._search_either(
                    strategy, query, depth, degraded
                )
            else:
                results = await self._search_half(strategy, query, depth)

            order = await second_pass_order(
                self._encoder_config,
                "document",
                query,
                [result.metadata.get("full_text") for result in results],
            )
            results = [results[i] for i in order][:limit]
            await self._add_page_text(results)

            logger.info(f"✅ Found {len(results)} document results")

            # Store successful search in memory
            if self.is_memory_enabled() and results:
                self.write_memory_in_background(
                    self.remember_success,
                    query=query,
                    result={
                        "result_count": len(results),
                        "strategy": strategy,
                        "top_result": results[0].title if results else None,
                    },
                    metadata={
                        "search_strategy": strategy,
                        "limit": limit,
                    },
                )
                logger.debug("💾 Queued successful document search for memory")

            return results

        except Exception as e:
            logger.error(f"❌ Document search failed: {e}")

            # Store failure in memory
            if self.is_memory_enabled():
                self.write_memory_in_background(
                    self.remember_failure,
                    query=query,
                    error=str(e),
                    metadata={"search_strategy": strategy, "limit": limit},
                )
                logger.debug("💾 Queued document search failure for memory")

            # Surface the failure (degraded Vespa, outage, encoder error) —
            # returning [] here made every backend failure read as "no results".
            raise

    def _profile_config(self, profile: str) -> Dict[str, Any]:
        """``profile`` as the agent's encoder config declares it."""
        profiles = {}
        if self._encoder_config is not None:
            profiles = (self._encoder_config.get("backend") or {}).get("profiles") or {}
        if profile not in profiles:
            raise ValueError(
                f"Document profile {profile!r} is not in the agent's encoder "
                f"config: {sorted(profiles)}"
            )
        return profiles[profile]

    def _strategy_schemas(self) -> Dict[str, str]:
        """The base schema each strategy the agent has a profile for reads."""
        return {
            strategy: self._profile_config(profile).get("schema_name", profile)
            for strategy, profile in (
                ("visual", self._visual_profile),
                ("text", self._text_profile),
            )
            if profile
        }

    def _both_deployed(self) -> bool:
        """Whether the tenant has a page and a text index to search."""
        schemas = self._strategy_schemas()
        return len(schemas) == 2 and (
            set(schemas.values()) <= self._deployed_document_schemas
        )

    def _deployed_strategy(self, strategy: str) -> str:
        """Narrow ``strategy`` to the document schemas this tenant has.

        Querying a schema the tenant never deployed makes Vespa reject the
        whole search, so a hybrid request degrades to the deployed half
        instead of failing a search the other half could answer.
        """
        schemas = self._strategy_schemas()
        available = {
            name
            for name, base in schemas.items()
            if base in self._deployed_document_schemas
        }
        if not available:
            raise ValueError(
                f"No document schema deployed for tenant '{self._tenant_id}': "
                f"expected one of {sorted(schemas.values())}"
            )
        if strategy not in ("visual", "text", "hybrid"):
            strategy = "hybrid"
        if strategy == "hybrid":
            if available == {"visual", "text"}:
                return "hybrid"
            return sorted(available)[0]
        if strategy not in available:
            needed = schemas.get(strategy)
            raise ValueError(
                f"Document strategy '{strategy}' needs "
                + (f"schema '{needed}'" if needed else f"a {strategy} profile")
                + f", which is not deployed for tenant '{self._tenant_id}'"
            )
        return strategy

    def _select_strategy(self, query: str) -> str:
        """
        Auto-select strategy based on query characteristics

        Visual strategy preferred for:
        - Queries about charts, diagrams, tables, layouts
        - Visual questions
        - Queries mentioning visual elements

        Text strategy preferred for:
        - Keyword searches
        - Named entity queries
        - Exact phrase matching
        - Long-form semantic queries

        Hybrid for complex or uncertain queries
        """
        visual_keywords = [
            "chart",
            "diagram",
            "table",
            "figure",
            "graph",
            "layout",
            "screenshot",
            "visual",
            "image",
            "picture",
            "illustration",
            "drawing",
            "map",
            "plot",
        ]
        text_keywords = [
            "definition",
            "explain",
            "list",
            "summary",
            "mention",
            "quote",
            "section",
            "paragraph",
            "author",
            "reference",
            "citation",
            "abstract",
        ]

        query_lower = query.lower()

        visual_score = sum(1 for kw in visual_keywords if kw in query_lower)
        text_score = sum(1 for kw in text_keywords if kw in query_lower)

        if visual_score > text_score:
            return "visual"
        elif text_score > visual_score:
            return "text"
        else:
            return "hybrid"

    async def _best_hit_per_document(
        self, base_schema: str, params: Dict[str, Any], limit: int
    ) -> List[Dict[str, Any]]:
        """Run ``params`` grouped by document: the best window or page of each
        of the top ``limit`` documents, ordered by its score then document id.
        The query runs on the time budget ``base_schema`` declares for its
        rank profile.

        Raises:
            AgentConfigurationError: The agent has no schema folder to read
                the budget from.
            RankProfileNotDeclaredError: The schema folder declares no such
                schema or rank profile.
            VespaSearchError: Vespa answered with a non-200 status.
            SearchTimedOut: The query ran out of its time budget.
            VespaSearchDegraded: The query carried ``root.errors`` or a hit
                came back without its document id.
            VespaError: The grouping is missing or inconsistent.
        """
        from cogniverse_agents.search.vespa_query import (
            vespa_hit_fields,
            vespa_search_post,
        )
        from cogniverse_vespa.search_backend import (
            source_group_hits,
            source_grouping,
            source_grouping_rows,
        )

        grouped = dict(params)
        grouped["yql"] = (
            f"{params['yql']} | {source_grouping(DOCUMENT_ID_FIELD, limit, 1)}"
        )
        grouped["hits"] = 0
        grouped["grouping.globalMaxGroups"] = source_grouping_rows(limit, 1)

        timeout_s = await asyncio.to_thread(
            ranking_timeout_s,
            self.schema_loader,
            base_schema,
            params["ranking.profile"],
        )
        correlation_id = f"document_agent:{self._tenant_id}"
        response = await asyncio.to_thread(
            vespa_search_post,
            self._vespa_endpoint,
            grouped,
            timeout_s=timeout_s,
            correlation_id=correlation_id,
        )
        if response.status_code != 200:
            raise VespaSearchError(
                f"Vespa search returned {response.status_code}: "
                f"{vespa_error_detail(response)}"
            )

        data = response.json()
        vespa_search_children(data, correlation_id=correlation_id)
        _, groups = source_group_hits(
            data.get("root") or {}, DOCUMENT_ID_FIELD, correlation_id
        )
        best = [hits[0] for hits, _ in groups]
        for hit in best:
            vespa_hit_fields(hit, (DOCUMENT_ID_FIELD,))
        best.sort(key=lambda hit: (-hit["relevance"], hit["fields"][DOCUMENT_ID_FIELD]))
        return best

    async def _search_visual(self, query: str, limit: int) -> List[DocumentResult]:
        """
        ColPali visual search - treats pages as images

        Advantages:
        - Preserves layout, tables, charts, diagrams
        - No text extraction needed
        - Handles complex layouts better
        - Visual question answering capability
        """

        from cogniverse_core.common.tenant_utils import canonical_tenant_id

        profile = self._profile_config(self._visual_profile)
        if profile.get("embedding_type") == "single_vector":
            return await self._search_single_vector("visual", query, limit)

        logger.info("🖼️  Using visual strategy (ColPali page-as-image)")

        # ColPali per-token (patch) query embedding (matches the page
        # ingestion). The encode is a blocking HTTP/model call — run it off the
        # loop like the Vespa post below (the lambda keeps the lazy encoder
        # build off it too).
        query_embedding = await self._encode(
            self._visual_profile, lambda: self.query_encoder.encode(query)
        )
        ranking = maxsim_profile_ranking(self._visual_profile, self._encoder_config)

        base_schema = profile.get("schema_name", self._visual_profile)
        safe_tenant = canonical_tenant_id(self._tenant_id).replace(":", "_")
        schema = f"{base_schema}_{safe_tenant}"
        yql = f"select * from {schema} where true"

        params = {
            "yql": yql,
            # Scope to this schema so query(qt)/query(qtb) resolve from its rank
            # profile; sibling tenant schemas share the profile name with a
            # different query-tensor dim, which Vespa otherwise can't resolve.
            "model.restrict": schema,
            "ranking.profile": ranking,
            **maxsim_query_inputs(ranking, query_embedding),
        }

        results = []
        for hit in await self._best_hit_per_document(base_schema, params, limit):
            fields = hit["fields"]
            results.append(
                DocumentResult(
                    document_id=fields[DOCUMENT_ID_FIELD],
                    document_url=fields.get("document_path", ""),
                    title=fields.get("document_title", ""),
                    page_number=fields.get("page_number"),
                    page_count=fields.get("page_count"),
                    document_type=fields.get("document_type", "pdf"),
                    relevance_score=hit["relevance"],
                    strategy_used="visual",
                )
            )

        return results

    async def _add_page_text(self, results: List[DocumentResult]) -> None:
        """Give each of ``results`` found by its page alone the text of that
        page, read from the tenant's text index.

        The page index stores no text, so such a result reaches an answer as
        its title only. Its text is the windows beginning on its page, in
        reading order; a page no window begins on lies inside the last window
        beginning before it and takes that one. A document the text index
        does not hold keeps no text, and so does every result of a tenant
        without a deployed text schema.

        The read runs on the time budget the text schema declares for the
        text profile's default ranking. Raises what :meth:`_page_windows`
        raises: a page whose text could not be read is not returned as a page
        without text.
        """
        bare = [
            result
            for result in results
            if result.page_number is not None and not result.metadata.get("full_text")
        ]
        if not bare:
            return
        text_schema = self._strategy_schemas().get("text")
        if text_schema not in self._deployed_document_schemas:
            return
        ranking = self._profile_config(self._text_profile).get("default_ranking")
        if not ranking:
            raise ValueError(
                f"Document profile {self._text_profile!r} declares no "
                "default_ranking, whose time budget the page text is read on"
            )
        timeout_s = await asyncio.to_thread(
            ranking_timeout_s, self.schema_loader, text_schema, ranking
        )
        pages = await asyncio.gather(
            *(
                asyncio.to_thread(
                    self._page_windows,
                    text_schema,
                    result.document_id,
                    result.page_number,
                    timeout_s,
                )
                for result in bare
            )
        )
        for result, windows in zip(bare, pages):
            if not windows:
                continue
            text = "".join(window["full_text"] for window in windows)
            result.content_preview = text[:200]
            result.metadata = {
                **result.metadata,
                "full_text": text,
                "section_headings": windows[0].get("section_headings", ""),
            }

    def _page_windows(
        self, base_schema: str, document_id: str, page_number: int, timeout_s: float
    ) -> List[Dict[str, Any]]:
        """The text windows of ``document_id`` that cover page ``page_number``,
        in reading order: those beginning on it, else the last one beginning
        before it. Empty when the text index holds none. Each query runs on
        ``timeout_s``. Blocking.

        Raises:
            VespaSearchError: Vespa answered with a non-200 status.
            SearchTimedOut: A query ran out of its time budget.
            VespaSearchDegraded: A query carried ``root.errors``, searched
                only part of the documents, or returned a window without
                its fields.
        """
        from cogniverse_core.common.tenant_utils import canonical_tenant_id

        safe_tenant = canonical_tenant_id(self._tenant_id).replace(":", "_")
        schema = f"{base_schema}_{safe_tenant}"
        correlation_id = f"document_agent:{self._tenant_id}"
        yql = (
            f"select {DOCUMENT_ID_FIELD}, page_number, chunk_index, full_text, "
            f"section_headings from {schema} "
            f"where {DOCUMENT_ID_FIELD} contains {yql_quote(document_id)} "
            f"and page_number <= {int(page_number)} order by chunk_index desc"
        )
        on_page: List[Dict[str, Any]] = []
        offset = 0
        while True:
            response = vespa_search_post(
                self._vespa_endpoint,
                {
                    "yql": yql,
                    "model.restrict": schema,
                    "ranking": "unranked",
                    "hits": PAGE_TEXT_READ_ROWS,
                    "offset": offset,
                },
                timeout_s=timeout_s,
                correlation_id=correlation_id,
            )
            if response.status_code != 200:
                raise VespaSearchError(
                    f"Reading the text of page {page_number} of document "
                    f"{document_id!r} returned {response.status_code}: "
                    f"{vespa_error_detail(response)}"
                )
            hits = vespa_search_children(
                response.json(), correlation_id=correlation_id, whole=True
            )
            for hit in hits:
                window = vespa_hit_fields(
                    hit, (DOCUMENT_ID_FIELD, "page_number", "chunk_index", "full_text")
                )
                # A string attribute matches without regard to case.
                if window[DOCUMENT_ID_FIELD] != document_id:
                    continue
                if window["page_number"] != page_number:
                    return on_page[::-1] or [window]
                on_page.append(window)
            if len(hits) < PAGE_TEXT_READ_ROWS:
                return on_page[::-1]
            offset += len(hits)

    def _get_backend(self):
        """Resolve the shared search backend from the registry on every call:
        the registry owns its lifetime."""
        return get_backend_registry().get_search_backend(
            self._backend_type,
            self._backend_config,
            config_manager=self.config_manager,
            schema_loader=self.schema_loader,
        )

    def prepare(self) -> None:
        """Build what the tenant's first search builds before it queries
        (the backend's ``prepare_tenant_search``), without searching.
        Blocking."""
        with leased_backend(self._get_backend) as backend:
            schemas = self._strategy_schemas()
            for strategy, profile in (
                ("visual", self._visual_profile),
                ("text", self._text_profile),
            ):
                if schemas.get(strategy) in self._deployed_document_schemas:
                    backend.prepare_tenant_search(self._tenant_id, profile)

    def _search_backend(self, query_dict: Dict[str, Any]):
        """Run one search on the shared backend, resolved and held for the
        call."""
        with leased_backend(self._get_backend) as leased:
            return leased.search(query_dict)

    async def _search_single_vector(
        self, strategy: str, query: str, limit: int
    ) -> List[DocumentResult]:
        """The best page (``visual``) or text window (``text``) of each document
        on a profile with one vector for each, ranked by the profile's default
        ranking through the shared backend."""
        logger.info("Using %s strategy (one vector per page or window)", strategy)
        hits = await asyncio.to_thread(
            self._search_backend,
            {
                "query": query,
                "type": "document",
                "profile": (
                    self._visual_profile if strategy == "visual" else self._text_profile
                ),
                "tenant_id": self._tenant_id,
                "top_k": limit,
            },
        )
        results = []
        for hit in hits:
            fields = hit.document.metadata
            results.append(
                DocumentResult(
                    document_id=fields[DOCUMENT_ID_FIELD],
                    document_url=fields.get("document_path", ""),
                    title=fields.get("document_title", ""),
                    page_number=fields.get("page_number"),
                    page_count=fields.get("page_count"),
                    document_type=fields.get("document_type", "pdf"),
                    content_preview=(fields.get("full_text") or "")[:200],
                    relevance_score=hit.score,
                    strategy_used=strategy,
                    similarity=(
                        result_similarity(hit, self._profile_config(self._text_profile))
                        if strategy == "text"
                        else None
                    ),
                    metadata=(
                        {
                            "full_text": fields.get("full_text", ""),
                            "section_headings": fields.get("section_headings", ""),
                        }
                        if strategy == "text"
                        else {}
                    ),
                )
            )
        return results

    async def _search_text(self, query: str, limit: int) -> List[DocumentResult]:
        """
        Traditional text-based search

        Advantages:
        - Better for keyword/phrase matching
        - Named entity queries
        - Exact text searches
        - Lower latency
        """

        from cogniverse_core.common.tenant_utils import canonical_tenant_id

        profile = self._profile_config(self._text_profile)
        if profile.get("embedding_type") == "single_vector":
            return await self._search_single_vector("text", query, limit)

        logger.info("📝 Using text strategy (ColBERT tokens + bm25)")

        # ColBERT per-token query embedding (matches document_text ingestion).
        # Blocking HTTP/model call — off the loop, lazy build included.
        query_embedding = await self._encode(
            self._text_profile, lambda: self.text_query_encoder.encode(query)
        )
        ranking = maxsim_profile_ranking(self._text_profile, self._encoder_config)

        base_schema = profile.get("schema_name", self._text_profile)
        safe_tenant = canonical_tenant_id(self._tenant_id).replace(":", "_")
        schema = f"{base_schema}_{safe_tenant}"
        yql = f"select * from {schema} where userQuery()"

        params = {
            "yql": yql,
            # Scope to this schema so query(qt) resolves from its rank profile;
            # other tenant schemas share the profile name with a different
            # query-tensor dim, which Vespa otherwise can't disambiguate.
            "model.restrict": schema,
            "query": query,
            "ranking.profile": ranking,
            **maxsim_query_inputs(ranking, query_embedding),
        }

        results = []
        for hit in await self._best_hit_per_document(base_schema, params, limit):
            fields = hit["fields"]
            results.append(
                DocumentResult(
                    document_id=fields[DOCUMENT_ID_FIELD],
                    document_url=fields.get("document_path", ""),
                    title=fields.get("document_title", ""),
                    page_number=fields.get("page_number"),
                    page_count=fields.get("page_count"),
                    document_type=fields.get("document_type", "pdf"),
                    content_preview=fields.get("full_text", "")[:200],
                    relevance_score=hit["relevance"],
                    strategy_used="text",
                    metadata={
                        "full_text": fields.get("full_text", ""),
                        "section_headings": fields.get("section_headings", ""),
                    },
                )
            )

        return results

    async def _encode(self, profile: str, encode: Callable[[], Any]) -> Any:
        """``encode()`` off the event loop. An outage of ``profile``'s query
        encoder, its open breaker included, raises the typed encoder fault."""
        try:
            return await asyncio.to_thread(encode)
        except encoder_outage_errors() as exc:
            raise encoder_fault(
                exc,
                profile=profile,
                service=query_encoder_service(self._profile_config(profile)),
            ) from exc

    async def _search_half(
        self, strategy: str, query: str, limit: int
    ) -> List[DocumentResult]:
        """The documents of the ``visual`` or the ``text`` search. Raises
        ``ServingPausedError`` when an optimization run stopped the query
        encoder it needs."""
        search = self._search_visual if strategy == "visual" else self._search_text
        try:
            return await search(query, limit)
        except EncoderUnavailableError as exc:
            if self._config_manager is None:
                raise
            pause = await asyncio.to_thread(
                current_serving_pause, self._config_manager.store
            )
            if pause is None or exc.service not in pause.services:
                raise
            raise ServingPausedError(
                profile=exc.profile, service=exc.service, run=pause.run
            ) from exc

    async def _search_either(
        self,
        strategy: str,
        query: str,
        limit: int,
        degraded: Optional[List[Dict[str, str]]],
    ) -> Tuple[str, List[DocumentResult]]:
        """``(strategy that answered, its documents)``: ``strategy``'s, or the
        other one's when it fails, reported as a hybrid search reports its
        failed half. When both fail the first failure raises."""
        try:
            return strategy, await self._search_half(strategy, query, limit)
        except Exception as failure:
            other = "text" if strategy == "visual" else "visual"
            try:
                results = await self._search_half(other, query, limit)
            except Exception:
                raise failure
            profile = (
                self._visual_profile if strategy == "visual" else self._text_profile
            )
            self._report_failed_half(profile, failure, degraded)
            return other, results

    def _report_failed_half(
        self,
        profile: str,
        failure: Exception,
        degraded: Optional[List[Dict[str, str]]],
    ) -> None:
        """Log and record that ``profile`` did not answer and the other one's
        documents are the reply."""
        reason = _degraded_reason(failure)
        logger.warning(
            "Document profile %s did not answer for tenant %s (%s); "
            "replying from the other one: %s: %s",
            profile,
            self._tenant_id,
            reason,
            type(failure).__name__,
            failure,
        )
        record_degradation(f"profile_{reason}", profile)
        if degraded is not None:
            degraded.append({"profile": profile, "reason": reason})

    async def _search_hybrid(
        self,
        query: str,
        limit: int,
        degraded: Optional[List[Dict[str, str]]] = None,
    ) -> List[DocumentResult]:
        """The documents of the visual and the text search, each on the better
        of its two ranks.

        When one of the two fails the other one's documents are the answer:
        the failure is recorded as ``profile_<reason>`` and added to
        ``degraded``. When both fail the visual search's failure raises.
        """
        logger.info("🔀 Using hybrid strategy (visual + text)")

        # Execute both searches concurrently (each offloads its blocking HTTP
        # call), so hybrid latency is max(visual, text), not their sum.
        found = await asyncio.gather(
            self._search_half("visual", query, limit),
            self._search_half("text", query, limit),
            return_exceptions=True,
        )
        failures = [half for half in found if isinstance(half, BaseException)]
        for failure in failures:
            if len(failures) == len(found) or not isinstance(failure, Exception):
                raise failure
        for profile, half in zip((self._visual_profile, self._text_profile), found):
            if isinstance(half, Exception):
                self._report_failed_half(profile, half, degraded)
        visual_results, text_results = (
            [] if isinstance(half, Exception) else half for half in found
        )

        fused_results = self._fuse_results(visual_results, text_results, limit)

        for result in fused_results:
            result.strategy_used = "hybrid"

        return fused_results

    def _fuse_results(
        self,
        visual_results: List[DocumentResult],
        text_results: List[DocumentResult],
        limit: int,
        k: int = 60,
    ) -> List[DocumentResult]:
        """The first ``limit`` documents of the two searches by the better of
        each document's ranks, scored ``1 / (k + rank)``.

        The visual search holds only the documents that have pages, so a
        document is not credited for being in both. On the same rank the text
        search's document comes first. A document both found keeps its page
        and takes the text search's window.
        """
        placed: Dict[str, tuple] = {}
        found: Dict[str, DocumentResult] = {}
        for rank, result in enumerate(text_results, 1):
            placed[result.document_id] = (rank, 0)
            found[result.document_id] = result
        for rank, result in enumerate(visual_results, 1):
            doc_id = result.document_id
            placed[doc_id] = min(placed.get(doc_id, (rank, 1)), (rank, 1))
            text_result = found.get(doc_id)
            if text_result is not None:
                result.content_preview = text_result.content_preview
                result.similarity = text_result.similarity
                result.metadata = {**result.metadata, **text_result.metadata}
            found[doc_id] = result

        results = []
        for doc_id in sorted(placed, key=placed.__getitem__)[:limit]:
            doc = found[doc_id]
            doc.relevance_score = 1 / (k + placed[doc_id][0])
            results.append(doc)

        return results

    async def _process_impl(self, input: DocumentSearchInput) -> DocumentSearchOutput:
        """
        Process document search request with typed input/output.

        Args:
            input: Typed input with query, strategy, limit

        Returns:
            DocumentSearchOutput with results and count
        """
        # Read on this coroutine, which holds the process span; the search
        # itself runs blocking work on worker threads that do not carry it.
        span_id = current_span_id()
        self.emit_progress("strategy_selection", "Selecting search strategy...")
        degraded: List[Dict[str, str]] = []
        results = await self.search_documents(
            query=input.query,
            strategy=input.strategy,
            limit=input.limit,
            degraded=degraded,
        )
        record_search_io_on_current_span(
            input.query,
            [
                {
                    "document_id": result.document_id,
                    "score": result.relevance_score,
                    "content": result.content_preview or result.title,
                    "source_title": result.title,
                }
                for result in results
            ],
            "document",
        )

        self.emit_progress("complete", "Document search complete.")
        return DocumentSearchOutput(
            results=results,
            count=len(results),
            degraded_profiles=degraded,
            span_id=span_id,
        )

    def _dspy_to_a2a_output(self, result: Dict[str, Any]) -> Dict[str, Any]:
        """Convert DSPy result to A2A output format."""
        results = result.get("results", [])
        return {
            "status": "success",
            "agent": self.agent_name,
            "result_type": "document_search_results",
            "count": result.get("count", len(results)),
            "results": [
                r.model_dump() if hasattr(r, "model_dump") else r for r in results
            ],
        }

    def _get_agent_skills(self) -> List[Dict[str, Any]]:
        """Return agent-specific skills for A2A protocol."""
        return [
            {
                "name": "search_documents",
                "description": "Search documents using visual, text, or hybrid strategy",
                "input_schema": {
                    "query": "string",
                    "strategy": "string",
                    "limit": "integer",
                },
                "output_schema": {"results": "list", "count": "integer"},
            },
            {
                "name": "search_visual",
                "description": "Search documents using ColPali visual understanding (page-as-image)",
                "input_schema": {"query": "string", "limit": "integer"},
                "output_schema": {"results": "list"},
            },
            {
                "name": "search_text",
                "description": "Search documents using text extraction and semantic embeddings",
                "input_schema": {"query": "string", "limit": "integer"},
                "output_schema": {"results": "list"},
            },
            {
                "name": "search_hybrid",
                "description": "Search documents using combined visual and text strategies with RRF",
                "input_schema": {"query": "string", "limit": "integer"},
                "output_schema": {"results": "list"},
            },
        ]


async def _demo() -> List[DocumentResult]:
    """Run the document-search demo and return the hits.

    Kept as a function (not inline under ``__main__``) so a smoke test can drive
    the demo body with the live Vespa search stubbed.
    """
    from pathlib import Path

    from cogniverse_core.common.tenant_utils import TEST_TENANT_ID
    from cogniverse_core.schemas.filesystem_loader import FilesystemSchemaLoader

    deps = DocumentAgentDeps(
        tenant_id=TEST_TENANT_ID,
        text_profile="document_text_embeddinggemma2_sv",
        deployed_document_schemas=("document_text_embeddinggemma2_sv",),
        schema_loader=FilesystemSchemaLoader(Path("configs/schemas")),
    )
    agent = DocumentAgent(deps=deps)
    results = await agent.search_documents(
        "machine learning algorithms", strategy="auto"
    )
    print(f"Found {len(results)} results")
    for r in results[:3]:
        print(
            f"  - {r.title} (strategy: {r.strategy_used}, "
            f"score: {r.relevance_score:.3f})"
        )
    return results


if __name__ == "__main__":
    asyncio.run(_demo())
