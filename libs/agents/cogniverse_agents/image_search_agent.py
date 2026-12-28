"""
Image search on the tenant's photo profile.

A multi-vector (ColPali) profile is ranked here by MaxSim over the stored
patches; a single-vector profile (EmbeddingGemma 2) is searched through the
shared search backend, which builds its nearest-neighbour query.
"""

import asyncio
import logging
from typing import Any, Dict, List, Optional

import dspy
import numpy as np
from PIL import Image
from pydantic import Field

from cogniverse_agents.search.vespa_query import (
    VespaSearchError,
    maxsim_profile_ranking,
    maxsim_query_inputs,
    ranking_scores_text,
    ranking_timeout_s,
    vespa_error_detail,
    vespa_search_children,
)
from cogniverse_core.agents.a2a_agent import A2AAgent, A2AAgentConfig
from cogniverse_core.agents.base import AgentDeps, AgentInput, AgentOutput
from cogniverse_core.query.encoders import QueryEncoderFactory
from cogniverse_core.registries.backend_registry import (
    get_backend_registry,
    leased_backend,
)
from cogniverse_sdk.document import result_similarity

logger = logging.getLogger(__name__)

# The rank profile each search mode ranks with; None is the image profile's
# default_ranking.
SEARCH_MODE_RANKINGS: Dict[str, Optional[str]] = {
    "semantic": None,
    "hybrid": "hybrid_float_bm25",
}


class ImageResult(AgentOutput):
    """Result from image search"""

    image_id: str = Field(..., description="Image identifier")
    image_url: str = Field(..., description="Image URL")
    title: str = Field("", description="Image title")
    description: str = Field("", description="Image description")
    relevance_score: float = Field(0.0, description="Relevance score")
    similarity: Optional[Dict[str, Any]] = Field(
        None,
        description=(
            "How close the photo's vector is to the query's, with the "
            "embedding model and the rank feature that measured it; None "
            "when the ranking reports none"
        ),
    )
    detected_objects: List[str] = Field(
        default_factory=list, description="Detected objects"
    )
    detected_scenes: List[str] = Field(
        default_factory=list, description="Detected scenes"
    )
    metadata: Dict[str, Any] = Field(
        default_factory=dict, description="Additional metadata"
    )


def _image_result(
    fields: Dict[str, Any],
    score: float,
    similarity: Optional[Dict[str, Any]] = None,
) -> ImageResult:
    """One hit of an image schema as an ImageResult."""
    return ImageResult(
        image_id=fields.get("image_id", ""),
        image_url=fields.get("source_url", ""),
        title=fields.get("image_title", ""),
        description=fields.get("image_description", ""),
        relevance_score=score,
        similarity=similarity,
        detected_objects=fields.get("detected_objects", []),
        detected_scenes=fields.get("detected_scenes", []),
    )


class ImageSearchInput(AgentInput):
    """Type-safe input for image search"""

    query: str = Field(..., description="Search query")
    search_mode: Optional[str] = Field(
        None,
        description=(
            "Search mode: semantic, hybrid; omitted ranks with the image "
            "profile's default_ranking"
        ),
    )
    limit: int = Field(20, description="Number of results")
    visual_filters: Optional[Dict[str, Any]] = Field(None, description="Visual filters")


class ImageSearchOutput(AgentOutput):
    """Type-safe output from image search"""

    results: List[ImageResult] = Field(
        default_factory=list, description="Search results"
    )
    count: int = Field(0, description="Number of results")


class ImageSearchDeps(AgentDeps):
    """Dependencies for image search agent"""

    vespa_endpoint: str = Field("http://localhost:8080", description="Vespa endpoint")
    encoder_config: Any = Field(
        None,
        description="Merged config (ConfigUtils) supplying backend.profiles and "
        "inference_service_urls so the query encoder routes through the deployed "
        "sidecar. Required for search; without it encoder resolution fails loud.",
    )
    image_profile: str = Field(
        ..., description="The tenant's photo profile, which every search names."
    )
    image_schema: str = Field(
        ..., description="Base schema of image_profile, deployed per tenant."
    )
    backend_type: str = Field("vespa", description="Backend type")
    backend_config: Dict[str, Any] = Field(
        default_factory=dict,
        repr=False,
        description=(
            "Merged backend config, including backend.profiles, that builds "
            "the shared search backend a single-vector profile searches through."
        ),
    )
    deployed_image_schema: bool | None = Field(
        None,
        description="Dispatcher-verified image schema state for this tenant",
    )
    config_manager: Any = Field(
        None,
        repr=False,
        description=(
            "ConfigManager for the metadata backend that checks the image "
            "schema when deployed_image_schema is unset"
        ),
    )
    schema_loader: Any = Field(
        None,
        repr=False,
        description=(
            "FilesystemSchemaLoader whose folder declares the time budget of "
            "each ranking; required for search. Also given to the metadata "
            "backend that checks the image schema when deployed_image_schema "
            "is unset"
        ),
    )


class ImageSearchAgent(A2AAgent[ImageSearchInput, ImageSearchOutput, ImageSearchDeps]):
    """
    Type-safe image search on the tenant's photo profile.

    Capabilities:
    - Text-to-image search
    - Hybrid search (BM25 text + visual similarity)
    - Image-to-image similarity search
    """

    def __init__(self, deps: ImageSearchDeps, port: int = 8005):
        """
        Initialize Image Search Agent with typed dependencies.

        Args:
            deps: Typed dependencies with tenant_id, vespa_endpoint, encoder_config
            port: A2A server port

        Raises:
            TypeError: If deps is not ImageSearchDeps
            ValidationError: If deps fails Pydantic validation
        """

        # Create DSPy module. The wrapper Module just shells out to a
        # placeholder string for now; the actual model + Vespa
        # roundtrip happens via the agent's _search_images_* methods.
        # No dspy.Signature is defined because the Module never
        # delegates to dspy.Predict/CoT — defining one would just be
        # dead infrastructure.
        class ImageSearchModule(dspy.Module):
            def __init__(self):
                super().__init__()

            def forward(self, query: str, mode: str = "semantic"):
                return dspy.Prediction(
                    result=f"Searching images: {query} (mode: {mode})"
                )

        # Create A2A config
        config = A2AAgentConfig(
            agent_name="ImageSearchAgent",
            agent_description="Type-safe image search on the tenant's photo profile",
            capabilities=["image_search", "image_similarity", "hybrid_search"],
            port=port,
            version="1.0.0",
        )

        # Initialize A2A base
        super().__init__(deps=deps, config=config, dspy_module=ImageSearchModule())

        self._vespa_endpoint = deps.vespa_endpoint
        self._tenant_id = deps.tenant_id
        self._encoder_config = deps.encoder_config
        self._image_profile = deps.image_profile
        self._image_schema = deps.image_schema
        self._backend_type = deps.backend_type
        self._backend_config = dict(deps.backend_config or {})
        self._deployed_image_schema = deps.deployed_image_schema
        if deps.config_manager is not None:
            self.bind_config_manager(deps.config_manager)
        self.schema_loader = deps.schema_loader

        # The encoder resolves lazily through QueryEncoderFactory
        self._query_encoder = None

        logger.info(f"Initialized ImageSearchAgent for tenant: {deps.tenant_id}")

    def _image_schema_exists(self) -> bool:
        """Return True when the tenant has deployed the image schema."""
        if self._deployed_image_schema is not None:
            return self._deployed_image_schema
        backend = get_backend_registry().get_metadata_backend(
            self.config_manager, self.schema_loader
        )
        return backend.schema_exists(self._image_schema, tenant_id=self._tenant_id)

    @property
    def query_encoder(self):
        """The image profile's query encoder, resolved through
        QueryEncoderFactory so the profile's deployed sidecar
        (inference_service_urls) is used."""
        if self._query_encoder is None:
            self._query_encoder = QueryEncoderFactory.create_encoder(
                self._image_profile, config=self._encoder_config
            )
        return self._query_encoder

    async def search_images(
        self,
        query: str,
        search_mode: Optional[str] = None,
        limit: int = 20,
        visual_filters: Optional[Dict[str, Any]] = None,
    ) -> List[ImageResult]:
        """
        Search images by text on the image profile

        Args:
            query: Text query
            search_mode: "hybrid" (BM25 + visual similarity); "semantic" or
                None ranks with the image profile's ``default_ranking``
            limit: Number of results
            visual_filters: Optional filters (objects, scenes); multi-vector
                profiles only

        Returns:
            List of ImageResult with relevance scores
        """
        logger.info(f"🔍 Searching images: query='{query}', mode={search_mode}")

        try:
            if self._single_vector():
                return await self._search_single_vector(
                    query, search_mode, limit, visual_filters
                )
            ranking = self._ranking(search_mode)
            if not await asyncio.to_thread(self._image_schema_exists):
                return []

            # Blocking HTTP/model call, off the loop (the lambda keeps the
            # lazy encoder build off it too).
            query_embedding = await asyncio.to_thread(
                lambda: self.query_encoder.encode(query)
            )

            results = await self._search_vespa(
                query_embedding=query_embedding,
                query_text=query,
                ranking=ranking,
                limit=limit,
                filters=visual_filters,
            )

            logger.info(f"✅ Found {len(results)} image results")
            return results

        except Exception as e:
            logger.error(f"❌ Image search failed: {e}")
            raise

    async def find_similar_images(
        self,
        reference_image: Image.Image,
        limit: int = 20,
    ) -> List[ImageResult]:
        """
        Find visually similar images, ranked with the image profile's
        ``default_ranking``

        Args:
            reference_image: PIL Image object
            limit: Number of results

        Returns:
            List of similar images
        """
        logger.info("🔍 Finding similar images")

        try:
            single_vector = self._single_vector()
            ranking = None if single_vector else self._ranking(None)
            if not await asyncio.to_thread(self._image_schema_exists):
                return []

            # Blocking model call, off the loop
            image_embedding = await asyncio.to_thread(
                self._encode_image, reference_image
            )

            if single_vector:
                results = await self._search_backend_mode(
                    "", None, limit, query_embeddings=image_embedding
                )
            else:
                results = await self._search_vespa(
                    query_embedding=image_embedding,
                    query_text="",
                    ranking=ranking,
                    limit=limit,
                )

            logger.info(f"✅ Found {len(results)} similar images")
            return results

        except Exception as e:
            logger.error(f"❌ Similar image search failed: {e}")
            raise

    async def search_by_image(
        self, image_bytes: bytes, limit: int = 20
    ) -> List[ImageResult]:
        """Search by the CONTENT of a query image supplied as raw bytes.

        Decodes the bytes to a PIL image and runs image-to-image search.
        Raises ValueError on empty or undecodable bytes so the caller replies
        with an honest error rather than a silent empty result.
        """
        import io

        if not image_bytes:
            raise ValueError("search_by_image received empty image bytes")
        try:
            image = Image.open(io.BytesIO(image_bytes))
            image.load()
        except Exception as e:
            raise ValueError(
                f"Could not decode query image ({len(image_bytes)} bytes): {e}"
            )
        return await self.find_similar_images(image, limit=limit)

    def _encode_image(self, image: Image.Image) -> np.ndarray:
        """Encode a query image with ``query_encoder``, the model that embeds
        the stored images, so the two are comparable. A ColPali profile's
        query patches are not padded: MaxSim ranks over the real patch count,
        the same as the text query side."""
        return self.query_encoder.encode_image(image)

    def _single_vector(self) -> bool:
        """Whether the image profile stores one vector per photo, searched
        through the shared search backend, rather than ColPali patches."""
        profiles = (self._encoder_config.get("backend") or {}).get("profiles") or {}
        if self._image_profile not in profiles:
            raise ValueError(
                f"Image profile {self._image_profile!r} is not in the agent's "
                f"encoder config: {sorted(profiles)}"
            )
        return profiles[self._image_profile].get("embedding_type") == "single_vector"

    async def _search_single_vector(
        self,
        query: str,
        search_mode: Optional[str],
        limit: int,
        visual_filters: Optional[Dict[str, Any]],
    ) -> List[ImageResult]:
        if visual_filters:
            raise ValueError(
                f"Image profile {self._image_profile!r} takes no visual filters; "
                f"got {sorted(visual_filters)}"
            )
        strategy = await asyncio.to_thread(self._single_vector_strategy, search_mode)
        if not await asyncio.to_thread(self._image_schema_exists):
            return []
        results = await self._search_backend_mode(query, strategy, limit)
        logger.info(f"✅ Found {len(results)} image results")
        return results

    def _single_vector_strategy(self, search_mode: Optional[str]) -> Optional[str]:
        """The rank profile ``search_mode`` names on a single-vector profile:
        the schema's one hybrid ranking for "hybrid", None (the profile's
        ``default_ranking``) for "semantic" and for no mode."""
        if search_mode is not None and search_mode not in SEARCH_MODE_RANKINGS:
            raise ValueError(
                f"Unknown image search mode {search_mode!r}; expected one of "
                f"{sorted(SEARCH_MODE_RANKINGS)}"
            )
        if search_mode != "hybrid":
            return None
        hybrids = [
            profile["name"]
            for profile in self.schema_loader.load_schema(self._image_schema)[
                "rank_profiles"
            ]
            if profile["name"].startswith("hybrid_")
        ]
        if len(hybrids) != 1:
            raise ValueError(
                f"Image schema {self._image_schema!r} declares hybrid rankings "
                f"{hybrids}; hybrid search needs exactly one"
            )
        return hybrids[0]

    def _get_backend(self):
        """Resolve the shared search backend from the registry on every call:
        the registry owns its lifetime and may close a handle held across
        requests. This is the seam tests bind a backend at."""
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
            backend.prepare_tenant_search(self._tenant_id, self._image_profile)

    def _search_backend(self, query_dict: Dict[str, Any]):
        """Run one search on a backend resolved and held for the call."""
        with leased_backend(self._get_backend) as backend:
            return backend.search(query_dict)

    async def _search_backend_mode(
        self,
        query: str,
        strategy: Optional[str],
        limit: int,
        query_embeddings: Optional[np.ndarray] = None,
    ) -> List[ImageResult]:
        query_dict: Dict[str, Any] = {
            "query": query,
            "type": "image",
            "profile": self._image_profile,
            "tenant_id": self._tenant_id,
            "top_k": limit,
        }
        if strategy is not None:
            query_dict["strategy"] = strategy
        if query_embeddings is not None:
            query_dict["query_embeddings"] = query_embeddings
        # backend.search is synchronous; keep the async API responsive.
        hits = await asyncio.to_thread(self._search_backend, query_dict)
        profile = self._encoder_config.get("backend")["profiles"][self._image_profile]
        return [
            _image_result(
                hit.document.metadata, hit.score, result_similarity(hit, profile)
            )
            for hit in hits
        ]

    def _ranking(self, search_mode: Optional[str]) -> str:
        """The rank profile ``search_mode`` names, or the image profile's
        ``default_ranking`` for "semantic" and for no mode."""
        if search_mode is not None and search_mode not in SEARCH_MODE_RANKINGS:
            raise ValueError(
                f"Unknown image search mode {search_mode!r}; expected one of "
                f"{sorted(SEARCH_MODE_RANKINGS)}"
            )
        named = SEARCH_MODE_RANKINGS.get(search_mode)
        if named is None:
            return maxsim_profile_ranking(self._image_profile, self._encoder_config)
        return named

    async def _search_vespa(
        self,
        query_embedding: np.ndarray,
        query_text: str,
        ranking: str,
        limit: int,
        filters: Optional[Dict] = None,
    ) -> List[ImageResult]:
        """
        Search Vespa with ColPali multi-vector embeddings

        Args:
            query_embedding: Tomoro ColQwen3 query embedding [patches, 320]
            query_text: Original text query
            ranking: Rank profile of the image schema
            limit: Number of results
            filters: Optional filters

        Returns:
            List of ImageResult
        """

        if not await asyncio.to_thread(self._image_schema_exists):
            return []

        # Build YQL query
        from cogniverse_vespa._yql import yql_quote

        where_clause = "true"
        if filters:
            filter_parts = []
            if "detected_objects" in filters:
                filter_parts.append(
                    f"contains(detected_objects, {yql_quote(filters['detected_objects'])})"
                )
            if "detected_scenes" in filters:
                filter_parts.append(
                    f"contains(detected_scenes, {yql_quote(filters['detected_scenes'])})"
                )
            if filter_parts:
                where_clause = " AND ".join(filter_parts)

        from cogniverse_core.common.tenant_utils import canonical_tenant_id

        safe_tenant = canonical_tenant_id(self._tenant_id).replace(":", "_")
        schema = f"{self._image_schema}_{safe_tenant}"
        scores_text = ranking_scores_text(ranking) and bool(query_text)
        if scores_text:
            yql = (
                f"select * from {schema} where ({where_clause}) "
                "and (userQuery() or true)"
            )
        else:
            yql = f"select * from {schema} where {where_clause}"

        params = {
            "yql": yql,
            # Scope to this schema so query(qt) resolves from its rank profile;
            # sibling tenant schemas share the profile name with a different
            # query-tensor dim, which Vespa otherwise can't disambiguate.
            "model.restrict": schema,
            "hits": limit,
            "ranking.profile": ranking,
            **maxsim_query_inputs(ranking, query_embedding),
        }

        if scores_text:
            params["query"] = query_text

        # Execute search off the event loop — the POST is blocking. Retries
        # transient failures and raises on a persistent outage rather than
        # returning empty results.
        from cogniverse_agents.search.vespa_query import vespa_search_post

        timeout_s = await asyncio.to_thread(
            ranking_timeout_s, self.schema_loader, self._image_schema, ranking
        )
        correlation_id = f"image_search_agent:{self._tenant_id}"
        response = await asyncio.to_thread(
            vespa_search_post,
            self._vespa_endpoint,
            params,
            timeout_s=timeout_s,
            correlation_id=correlation_id,
        )

        if response.status_code != 200:
            raise VespaSearchError(
                f"Vespa search returned {response.status_code}: "
                f"{vespa_error_detail(response)}"
            )

        # Parse results
        results = []
        data = response.json()

        for hit in vespa_search_children(data, correlation_id=correlation_id):
            fields = hit.get("fields", {})
            results.append(_image_result(fields, hit.get("relevance", 0.0)))

        return results

    async def _process_impl(self, input: ImageSearchInput) -> ImageSearchOutput:
        """
        Process image search request with typed input/output.

        Args:
            input: Typed input with query, search_mode, limit, visual_filters

        Returns:
            ImageSearchOutput with results and count
        """
        self.emit_progress("encoding", "Encoding query...")
        self.emit_progress("retrieval", "Searching images...")
        results = await self.search_images(
            query=input.query,
            search_mode=input.search_mode,
            limit=input.limit,
            visual_filters=input.visual_filters,
        )

        self.emit_progress("complete", "Image search complete.")
        return ImageSearchOutput(results=results, count=len(results))

    def _dspy_to_a2a_output(self, result: Dict[str, Any]) -> Dict[str, Any]:
        """Convert DSPy result to A2A output format."""
        results = result.get("results", [])
        return {
            "status": "success",
            "agent": self.agent_name,
            "result_type": "image_search_results",
            "count": result.get("count", len(results)),
            "results": [
                r.model_dump() if hasattr(r, "model_dump") else r for r in results
            ],
        }

    def _get_agent_skills(self) -> List[Dict[str, Any]]:
        """Return agent-specific skills for A2A protocol."""
        return [
            {
                "name": "search_images",
                "description": "Search images by text on the tenant's photo profile",
                "input_schema": {
                    "query": "string",
                    "search_mode": "string",
                    "limit": "integer",
                },
                "output_schema": {"results": "list", "count": "integer"},
            },
            {
                "name": "find_similar_images",
                "description": "Find visually similar images",
                "input_schema": {"reference_image_url": "string", "limit": "integer"},
                "output_schema": {"results": "list", "count": "integer"},
            },
            {
                "name": "encode_image",
                "description": "Generate the photo profile's embedding for an image",
                "input_schema": {"image_url": "string"},
                "output_schema": {"embedding": "list"},
            },
        ]
