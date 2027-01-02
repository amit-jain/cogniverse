"""Query encoders for different video processing profiles."""

import logging
import threading
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Callable, Optional, Union

import numpy as np

from cogniverse_core.common.models import get_or_load_model
from cogniverse_foundation.config.text_embedding import embedding_service_spec

if TYPE_CHECKING:
    from cogniverse_foundation.config.system_config import SystemConfig

logger = logging.getLogger(__name__)


class QueryEncoder(ABC):
    """Abstract base class for query encoders"""

    @abstractmethod
    def encode(self, query: str) -> np.ndarray:
        """Encode a text query into embeddings"""
        pass

    @abstractmethod
    def get_embedding_dim(self) -> int:
        """Return the embedding dimension"""
        pass


class ColBERTQueryEncoder(QueryEncoder):
    """Query encoder for ColBERT models (text-only, per-token embeddings).

    ``embedding_dim`` must match the deployed Vespa schema's per-token tensor
    size. The factory reads it from the profile's ``schema_config.embedding_dim``.
    ``inference_service_url``, when set, switches to the remote HTTP loader
    pointing at the deployed service.
    """

    def __init__(
        self,
        model_name: str = "lightonai/LateOn",
        *,
        embedding_dim: int,
        inference_service_url: Optional[str] = None,
    ):
        config = {
            "embedding_model": model_name,
            "embedding_type": "multi_vector",
            "model_loader": "colbert",
        }
        if inference_service_url:
            config["remote_inference_url"] = inference_service_url

        self.model, _ = get_or_load_model(model_name, config, logger)
        self.embedding_dim = embedding_dim
        logger.info(
            f"Loaded ColBERT query encoder: {model_name} (dim={embedding_dim}, "
            f"remote={'yes' if inference_service_url else 'no'})"
        )

    def encode(self, query: str, trace: str = "") -> np.ndarray:
        """Encode query to per-token embeddings.

        ``trace`` is the reasoning produced alongside
        a reformulated query (the joint-trace AgentIR pattern). When
        non-empty, the encoder embeds ``f"{query} {trace}"`` so the
        per-token vectors reflect the reasoning context, not just the
        surface query. Empty trace is a no-op: ``f"{query} "`` would
        diverge from ``query`` byte-for-byte at the tokenizer, so the
        empty branch falls through to encoding ``query`` alone.
        """
        encoded_text = f"{query} {trace}" if trace else query
        result = self.model.encode([encoded_text], is_query=True)
        return np.array(result[0], dtype=np.float32)

    def get_embedding_dim(self) -> int:
        return self.embedding_dim


class ColPaliFamilyQueryEncoder(QueryEncoder):
    """Query encoder for the ColPali model family (ColPali, ColQwen,
    ColSmol, etc.).

    All members return one vector per patch and share the vLLM ``/pooling``
    HTTP API when run via the deployed sidecar — only the model name and the
    ``model_loader`` string differ.

    When ``inference_service_url`` is set the encoder POSTs to the
    deployed sidecar and never imports ``colpali_engine``. Local
    mode (no URL) is reserved for offline dev hosts that have the
    ``cogniverse-agents[torch-local]`` extras installed.
    """

    embedding_dim = 320

    def __init__(
        self,
        model_name: str,
        *,
        model_loader: str = "colpali",
        inference_service_url: Optional[str] = None,
    ):
        self.model_name = model_name
        self._remote_client = None

        if inference_service_url:
            from cogniverse_core.common.models.model_loaders import (
                RemoteInferenceClient,
            )

            self._remote_client = RemoteInferenceClient(
                inference_service_url, None, logger
            )
            logger.info(
                "Loaded %s remote query encoder: %s via %s",
                model_loader,
                model_name,
                inference_service_url,
            )
            return

        config = {
            "colpali_model": model_name,
            "embedding_type": "multi_vector",
            "model_loader": model_loader,
        }
        self.model, self.processor = get_or_load_model(model_name, config, logger)
        self.device = next(self.model.parameters()).device
        logger.info(
            "Loaded %s local query encoder: %s on %s",
            model_loader,
            model_name,
            self.device,
        )

    def encode(self, query: str) -> np.ndarray:
        """Encode query to multi-vector embeddings."""
        if self._remote_client is not None:
            result = self._remote_client.process_queries_vllm(
                [query], model_name=self.model_name
            )
            return np.asarray(result["embeddings"], dtype=np.float32)

        import torch

        batch_queries = self.processor.process_queries([query]).to(self.device)
        with torch.no_grad():
            query_embeddings = self.model(**batch_queries)
        return query_embeddings.cpu().numpy().squeeze(0)

    def encode_image(self, image) -> np.ndarray:
        """Encode a query IMAGE to multi-vector patch embeddings.

        The query side of image-to-image (MaxSim) search: the same ColPali
        model that embeds images at ingest embeds the query image, so the two
        are directly comparable. ``image`` is a PIL Image (or a path the loader
        opens). Uses the deployed sidecar when a URL is configured, else the
        local processor — mirroring ``encode`` for the text side.
        """
        if self._remote_client is not None:
            result = self._remote_client.process_images_vllm(
                [image], model_name=self.model_name
            )
            return np.asarray(result["embeddings"], dtype=np.float32)

        import torch

        batch_images = self.processor.process_images([image]).to(self.device)
        with torch.no_grad():
            image_embeddings = self.model(**batch_images)
        return image_embeddings.cpu().numpy().squeeze(0)

    def get_embedding_dim(self) -> int:
        return self.embedding_dim


def ColPaliQueryEncoder(  # noqa: N802 — factory exposed under a class-style name
    model_name: str = "TomoroAI/tomoro-colqwen3-embed-4b",
    *,
    inference_service_url: Optional[str] = None,
) -> ColPaliFamilyQueryEncoder:
    """Factory: ColPali model loaded via the colpali model_loader."""
    return ColPaliFamilyQueryEncoder(
        model_name=model_name,
        model_loader="colpali",
        inference_service_url=inference_service_url,
    )


def ColQwenQueryEncoder(  # noqa: N802 — factory exposed under a class-style name
    model_name: str = "vidore/colqwen-omni-v0.1",
    *,
    inference_service_url: Optional[str] = None,
) -> ColPaliFamilyQueryEncoder:
    """Factory: ColQwen model loaded via the colqwen model_loader."""
    return ColPaliFamilyQueryEncoder(
        model_name=model_name,
        model_loader="colqwen",
        inference_service_url=inference_service_url,
    )


class EmbeddingGemma2QueryEncoder(QueryEncoder):
    """Encode a query into EmbeddingGemma 2's text-image-video-audio space.

    The ``vllm_omni_embed`` service that embeds the indexed chunks and audio
    windows answers the query with the retrieval query prompt, so the vector
    is directly comparable to the stored ones. Remote only.
    """

    multi_vector = False

    def __init__(
        self,
        inference_service_url: str,
        model_name: str = "google/embeddinggemma-2",
        embedding_dim: int = 768,
    ):
        from cogniverse_core.common.models.model_loaders import (
            OMNI_EMBED_SERVICE,
            get_or_load_model,
        )
        from cogniverse_foundation.inference_specs import get_inference_service_spec

        served = get_inference_service_spec(OMNI_EMBED_SERVICE).output_dimension
        if embedding_dim != served:
            raise ValueError(
                f"{OMNI_EMBED_SERVICE} serves {served}-dim vectors but the "
                f"profile indexes {embedding_dim}"
            )
        self.model_name = model_name
        self.embedding_dim = embedding_dim
        self.inference_service_url = inference_service_url
        self._loader, _ = get_or_load_model(
            model_name,
            {
                "model_name": model_name,
                "embedding_type": "single_vector",
                "model_loader": "embeddinggemma2",
                "modalities": ["video", "audio", "image"],
                "remote_inference_url": inference_service_url,
            },
            logger,
        )

    def encode(self, query: str) -> np.ndarray:
        return self._loader.embed_text(query)

    def encode_image(self, image) -> np.ndarray:
        """A query photo's vector, embedded as the stored photos are. ``image``
        is a PIL image, sent as PNG."""
        import io

        buffer = io.BytesIO()
        image.save(buffer, format="PNG")
        return self._loader.embed_image_bytes(buffer.getvalue(), "image/png")

    def get_embedding_dim(self) -> int:
        return self.embedding_dim


class PplxEmbedQueryEncoder(QueryEncoder):
    """Encode a query into pplx-embed's 8-bit vector, the form its documents
    are stored in. Remote only, on the ``pplx_embed`` service."""

    multi_vector = False

    def __init__(
        self,
        inference_service_url: str,
        model_name: str = "perplexity-ai/pplx-embed-v1-0.6b",
        embedding_dim: int = 1024,
    ):
        from cogniverse_core.common.models.model_loaders import (
            PPLX_EMBED_LOADER,
            PPLX_EMBED_SERVICE,
            get_or_load_model,
        )
        from cogniverse_foundation.inference_specs import get_inference_service_spec

        served = get_inference_service_spec(PPLX_EMBED_SERVICE).output_dimension
        if embedding_dim != served:
            raise ValueError(
                f"{PPLX_EMBED_SERVICE} serves {served}-dim vectors but the "
                f"profile indexes {embedding_dim}"
            )
        self.model_name = model_name
        self.embedding_dim = embedding_dim
        self.inference_service_url = inference_service_url
        self._model, _ = get_or_load_model(
            model_name,
            {
                "model_name": model_name,
                "model_loader": PPLX_EMBED_LOADER,
                "remote_inference_url": inference_service_url,
            },
            logger,
        )

    def encode(self, query: str) -> np.ndarray:
        return self._model.encode([query], is_query=True)[0]

    def get_embedding_dim(self) -> int:
        return self.embedding_dim


class PplxPageQueryEncoder(QueryEncoder):
    """Encode a query into the page model's 8-bit vector, returned as a
    one-row matrix: a page stores one vector per band, and the page's score
    is the best band's, which is MaxSim with a single query vector. Remote
    only, on the ``pplx_page_embed`` service."""

    multi_vector = True

    def __init__(
        self,
        inference_service_url: str,
        model_name: str,
        embedding_dim: int,
        bands: int,
    ):
        from cogniverse_core.common.models.model_loaders import (
            PPLX_PAGE_LOADER,
            PPLX_PAGE_SERVICE,
            get_or_load_model,
        )
        from cogniverse_foundation.inference_specs import get_inference_service_spec

        served = get_inference_service_spec(PPLX_PAGE_SERVICE).output_dimension
        if embedding_dim != served:
            raise ValueError(
                f"{PPLX_PAGE_SERVICE} serves {served}-dim vectors but the "
                f"profile indexes {embedding_dim}"
            )
        self.model_name = model_name
        self.embedding_dim = embedding_dim
        self.inference_service_url = inference_service_url
        self._model, _ = get_or_load_model(
            model_name,
            {
                "model_name": model_name,
                "model_loader": PPLX_PAGE_LOADER,
                "model_config": {"bands": bands},
                "remote_inference_url": inference_service_url,
            },
            logger,
        )

    def encode(self, query: str) -> np.ndarray:
        return self._model.encode_query(query)

    def get_embedding_dim(self) -> int:
        return self.embedding_dim


class ClapTextQueryEncoder(QueryEncoder):
    """Encode a query into CLAP's joint audio-text space.

    The ``clap_embed`` sidecar that embeds the indexed audio answers
    ``POST /embed/text`` with one vector in the same space, so the query is
    directly comparable to the stored acoustic embedding. Remote only: a
    local fallback would answer from whatever checkpoint the process
    happened to load.
    """

    multi_vector = False

    def __init__(self, inference_service_url: str):
        from cogniverse_core.common.models.model_loaders import RemoteClapClient

        self._client = RemoteClapClient(inference_service_url)
        self.inference_service_url = inference_service_url

    def encode(self, query: str) -> np.ndarray:
        import requests

        from cogniverse_foundation.config.inference_service import (
            InferenceServiceUnavailableError,
        )

        try:
            return self._client.generate_acoustic_text_embedding(query)
        except RuntimeError as exc:
            if isinstance(exc.__cause__, requests.RequestException):
                raise InferenceServiceUnavailableError(
                    "clap_embed",
                    f"clap_embed sidecar at {self.inference_service_url} did not "
                    f"serve the query: {exc}",
                ) from exc
            raise

    def get_embedding_dim(self) -> int:
        from cogniverse_foundation.inference_specs import get_inference_service_spec

        return get_inference_service_spec("clap_embed").output_dimension


class DenseQueryEncoder:
    """Adapts a SemanticEmbedder to the ``.encode(text) -> ndarray`` shape the
    search path calls for on-demand query encoding of dense profiles."""

    def __init__(self, embedder):
        self._embedder = embedder

    def encode(self, query_text: str):
        return self._embedder.encode(query_text, is_query=True)


def is_dense_profile(profile_config: dict) -> bool:
    """Whether the profile's queries are encoded by the semantic embedder."""
    embedding_type = str(profile_config.get("embedding_type") or "").lower()
    encoder_name = str(profile_config.get("encoder") or "").lower()
    return embedding_type == "dense" or encoder_name == "semantic"


def query_encoder_service(profile_config: dict) -> Optional[str]:
    """The inference service that encodes the profile's queries: the one it
    declares, else the text embedder's for a dense profile. ``None`` when the
    profile's model loads in process."""
    declared = (profile_config.get("inference_services") or {}).get("embedding")
    if declared or not is_dense_profile(profile_config):
        return declared or None
    return embedding_service_spec(profile_query_model(profile_config)).name


def profile_query_model(profile_config: dict) -> Optional[str]:
    """The model that encodes a profile's text queries.

    A profile that carries a second, acoustic embedding names its transcript
    model in ``semantic_model`` (the key ingestion embeds the transcript with)
    and its acoustic model in ``embedding_model``; queries use the transcript
    model, since that is the embedding the rank profiles score.
    """
    return profile_config.get("semantic_model") or profile_config.get("embedding_model")


def query_encoder_identity(profile_config: dict) -> tuple:
    """What tells one profile's query encoder from another's within a config.

    Profiles with equal identities encode a query to the same embeddings.
    """
    return (
        is_dense_profile(profile_config),
        profile_query_model(profile_config),
        (profile_config.get("inference_services") or {}).get("embedding"),
        (profile_config.get("schema_config") or {}).get("embedding_dim"),
    )


# The text encoder of each inference service that embeds a document field
# other than the profile's own embedding. A profile names the service under
# the field's name in ``inference_services``.
SERVICE_TEXT_ENCODERS: dict = {
    "clap_embed": ClapTextQueryEncoder,
    "vllm_omni_embed": EmbeddingGemma2QueryEncoder,
}


class EncoderNotConfiguredError(ValueError):
    """A profile declares no usable query encoder, or an incomplete one.

    A deployment/config gap: the profile names no model, names an inference
    service with no URL, or omits a dimension the encoder needs. Distinct
    from :class:`EncoderUnavailableError`, which means the encoder is
    configured but its service cannot be reached. ``profile`` names the
    profile when the raiser knows it.
    """

    def __init__(self, message: str, *, profile: Optional[str] = None):
        super().__init__(message)
        self.profile = profile


class EncoderUnavailableError(RuntimeError):
    """A configured query encoder could not reach its inference service."""

    def __init__(self, *, profile: str, service, endpoint, detail: str = ""):
        self.profile = profile
        self.service = service
        self.endpoint = endpoint
        where = f"inference service {service!r}" if service else "local encoder"
        at = f" at {endpoint}" if endpoint else ""
        suffix = f": {detail}" if detail else ""
        super().__init__(
            f"Query encoder for profile {profile!r} is unavailable — "
            f"{where}{at} did not serve the request{suffix}"
        )


def encoder_outage_errors() -> tuple:
    """The failures that mean a configured encoder's service did not serve.

    A tripped per-endpoint breaker (``CircuitOpenError``) counts: the service
    has been failing, which is an outage, not a missing setting.
    """
    import requests

    from cogniverse_core.common.utils.circuit_breaker import CircuitOpenError
    from cogniverse_foundation.config.inference_service import (
        InferenceServiceUnavailableError,
    )

    return (
        InferenceServiceUnavailableError,
        CircuitOpenError,
        requests.RequestException,
        ConnectionError,
        TimeoutError,
    )


def encoder_fault(
    exc: Exception, *, profile: str, service: Optional[str] = None
) -> Union[EncoderNotConfiguredError, EncoderUnavailableError]:
    """The typed fault of ``profile`` for one of ``encoder_outage_errors``.

    A service with no URL and no in-process backend in this image is
    ``EncoderNotConfiguredError``, any other outage
    ``EncoderUnavailableError``. ``service`` names the service when ``exc``
    does not.
    """
    service = getattr(exc, "service", None) or service
    if getattr(exc, "module", None):
        return EncoderNotConfiguredError(
            f"Profile {profile!r} resolves to the {service!r} inference "
            "service, which has no configured URL and no in-process backend "
            f"in this image: {exc}",
            profile=profile,
        )
    return EncoderUnavailableError(
        profile=profile,
        service=service,
        endpoint=None,
        detail=type(exc).__name__,
    )


def build_query_encoder(
    profile: str, *, config: "SystemConfig", model_name: Optional[str] = None
) -> QueryEncoder:
    """Build ``profile``'s query encoder, raising the typed encoder faults.

    A missing or incomplete setting — including a service with no URL and no
    in-process backend in this image — is ``EncoderNotConfiguredError``; a
    configured service that did not answer is ``EncoderUnavailableError``.
    """
    try:
        return QueryEncoderFactory.create_encoder(profile, model_name, config=config)
    except (EncoderNotConfiguredError, EncoderUnavailableError):
        raise
    except encoder_outage_errors() as exc:
        raise encoder_fault(exc, profile=profile) from exc
    except Exception as exc:
        raise EncoderNotConfiguredError(
            f"Profile {profile!r} declares a query encoder that could not be "
            f"built: {type(exc).__name__}: {exc}",
            profile=profile,
        ) from exc


class SharedQueryEncoder:
    """An encoder a text search hands the backend instead of embeddings.

    The backend calls ``encode`` only when the resolved ranking strategy needs
    query embeddings, so a text-only strategy never builds or calls the
    encoder. ``build`` runs on first use; each query text is encoded once and
    the embeddings, or the failure, are shared by every search holding this
    object. Failures surface as the typed encoder faults: a build failure as
    ``build_query_encoder`` raises it, an outage as
    ``EncoderUnavailableError``, a rejected query (``ValueError``) as
    ``EncoderNotConfiguredError``.
    """

    def __init__(
        self,
        profile: str,
        build: Callable[[], QueryEncoder],
        *,
        service: Optional[str] = None,
    ):
        self.profile = profile
        self.service = service
        self._build = build
        self._lock = threading.Lock()
        self._built = None
        self._outcomes: dict = {}

    def encode(self, query: str) -> np.ndarray:
        with self._lock:
            if query not in self._outcomes:
                self._outcomes[query] = self._encode(query)
            outcome = self._outcomes[query]
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome

    def _encoder(self) -> QueryEncoder:
        """The built encoder; the build, or its failure, happens once."""
        if self._built is None:
            try:
                self._built = self._build()
            except Exception as exc:
                self._built = exc
        if isinstance(self._built, BaseException):
            raise self._built
        return self._built

    def _encode(self, query: str):
        try:
            return self._encoder().encode(query)
        except (EncoderNotConfiguredError, EncoderUnavailableError) as exc:
            return exc
        except encoder_outage_errors() as exc:
            return _caused_by(
                EncoderUnavailableError(
                    profile=self.profile,
                    service=self.service or getattr(exc, "service", None),
                    endpoint=None,
                    detail=type(exc).__name__,
                ),
                exc,
            )
        except ValueError as exc:
            return _caused_by(
                EncoderNotConfiguredError(
                    f"Profile {self.profile!r} query encoder rejected the query: "
                    f"{type(exc).__name__}: {exc}",
                    profile=self.profile,
                ),
                exc,
            )
        except Exception as exc:
            return _caused_by(
                EncoderUnavailableError(
                    profile=self.profile,
                    service=self.service,
                    endpoint=None,
                    detail=type(exc).__name__,
                ),
                exc,
            )


def _caused_by(fault: Exception, cause: BaseException) -> Exception:
    fault.__cause__ = cause
    return fault


def _resolve_inference_url(
    profile: str,
    profile_config: dict,
    system_config: "SystemConfig",
) -> Optional[str]:
    """The sidecar URL a profile's ``inference_services.embedding`` names.

    ``None`` when the profile names no service (local loading). A named
    service with no configured URL is a deployment error, not a fallback.
    """
    service_name = (profile_config.get("inference_services") or {}).get("embedding")
    if not service_name:
        return None
    service_urls = getattr(system_config, "inference_service_urls", {}) or {}
    inference_url = service_urls.get(service_name)
    if not inference_url:
        raise ValueError(
            f"Profile {profile!r} specifies inference_services.embedding="
            f"{service_name!r} but no URL is configured. Deployed services: "
            f"{sorted(service_urls)}. Enable inference.{service_name} in the "
            f"Helm values or remove the inference_services.embedding field "
            f"to fall back to local loading."
        )
    return inference_url


def _build_colbert_encoder(
    model_name: str,
    profile: str,
    profile_config: dict,
    system_config: "SystemConfig",
) -> "ColBERTQueryEncoder":
    """Construct a ColBERTQueryEncoder, wiring dim + remote URL from config."""
    schema_config = profile_config.get("schema_config", {})
    embedding_dim = schema_config.get("embedding_dim")
    if embedding_dim is None:
        raise ValueError(
            f"Profile {profile!r} routes to ColBERTQueryEncoder but is missing "
            f"schema_config.embedding_dim. Add it to configs/config.json."
        )

    return ColBERTQueryEncoder(
        model_name,
        embedding_dim=embedding_dim,
        inference_service_url=_resolve_inference_url(
            profile, profile_config, system_config
        ),
    )


class QueryEncoderFactory:
    """Factory to create appropriate query encoder based on profile.

    Caches encoders by model_name so each model is loaded exactly once.
    """

    # (model_name, inference_service, service_url, embedding_dim) -> QueryEncoder
    _encoder_cache: dict = {}
    # Short-held guard for the two dicts; per-key locks so concurrent cold
    # starts of the SAME key don't each build a duplicate (multi-GB) encoder,
    # while different keys still build in parallel. Mirrors get_or_load_gliner.
    _encoder_cache_lock = threading.Lock()
    _encoder_key_locks: dict = {}

    @classmethod
    def create_encoder(
        cls,
        profile: str,
        model_name: Optional[str] = None,
        config: Optional["SystemConfig"] = None,
    ) -> QueryEncoder:
        """Create or retrieve cached query encoder for the given profile.

        Dynamically determines the encoder based on config.json backend.profiles.
        Returns cached encoder if model_name was already loaded.

        Args:
            profile: Profile name to use
            model_name: Optional model name override
            config: SystemConfig instance (required for dependency injection)
        """
        if config is None:
            raise ValueError(
                "config is required for QueryEncoderFactory.create_encoder(). "
                "Pass SystemConfig instance explicitly."
            )

        backend_config = config.get("backend", {})
        video_profiles = backend_config.get("profiles", {})

        # Check if profile exists in config
        if profile not in video_profiles:
            raise ValueError(
                f"Unknown profile: {profile}. Available profiles: {list(video_profiles.keys())}"
            )

        return cls.create_for_profile(
            profile, video_profiles[profile], config, model_name=model_name
        )

    @classmethod
    def create_for_profile(
        cls,
        profile: str,
        profile_config: dict,
        config: Optional["SystemConfig"],
        *,
        model_name: Optional[str] = None,
    ) -> QueryEncoder:
        """The query encoder ``profile_config`` declares.

        The one place a profile is turned into a query encoder: a dense
        profile resolves to the shared semantic embedder, every other profile
        to the cached encoder of its query model (``profile_query_model``)
        unless ``model_name`` overrides it. ``config`` supplies the inference
        service URLs; only a dense profile can be resolved without one.
        """
        if is_dense_profile(profile_config):
            from cogniverse_core.common.models.semantic_embedder import (
                get_semantic_embedder,
            )

            remote_url = (
                _resolve_inference_url(profile, profile_config, config)
                if config is not None
                else None
            )
            return DenseQueryEncoder(
                get_semantic_embedder(
                    model_name=profile_query_model(profile_config),
                    remote_url=remote_url,
                )
            )

        if not model_name:
            model_name = profile_query_model(profile_config)
            if not model_name:
                raise ValueError(f"No embedding_model specified for profile: {profile}")

        # Cache key includes per-profile routing knobs so profiles sharing a
        # model but declaring different inference services, endpoints or
        # embedding dims do not collapse onto the first-constructed encoder.
        # The resolved URL is part of the key: one service name can point at
        # different endpoints across configs, and the first caller's endpoint
        # would otherwise be handed to every later one.
        schema_config = profile_config.get("schema_config", {}) or {}
        cache_key = (
            model_name,
            (profile_config.get("inference_services") or {}).get("embedding"),
            _resolve_inference_url(profile, profile_config, config),
            schema_config.get("embedding_dim"),
        )

        cached = cls._encoder_cache.get(cache_key)
        if cached is not None:
            logger.debug(f"Reusing cached encoder for key: {cache_key}")
            return cached

        with cls._encoder_cache_lock:
            key_lock = cls._encoder_key_locks.setdefault(cache_key, threading.Lock())

        with key_lock:
            # Re-check inside the per-key lock: another thread may have built it
            # while we waited.
            cached = cls._encoder_cache.get(cache_key)
            if cached is not None:
                return cached
            encoder = cls._create_encoder_instance(
                model_name, profile, profile_config, config
            )
            cls._encoder_cache[cache_key] = encoder
            logger.info(
                f"Cached encoder for key {cache_key} ({type(encoder).__name__})"
            )
            return encoder

    @staticmethod
    def _create_encoder_instance(
        model_name: str,
        profile: str,
        profile_config: dict,
        system_config: "SystemConfig",
    ) -> QueryEncoder:
        """Create a new encoder instance based on model loader / name.

        Preference order:
          1. ``profile_config["model_loader"]`` (authoritative when set).
          2. Model-name substring match.
          3. Profile-name substring match.
        """
        model_loader = profile_config.get("model_loader")
        # Route through the deployed sidecar rather than importing the heavy
        # local engine in-process.
        inference_url = _resolve_inference_url(profile, profile_config, system_config)

        if model_loader == "colbert":
            return _build_colbert_encoder(
                model_name, profile, profile_config, system_config
            )
        if model_loader == "colpali":
            return ColPaliQueryEncoder(model_name, inference_service_url=inference_url)
        if model_loader == "colqwen":
            return ColQwenQueryEncoder(model_name, inference_service_url=inference_url)
        if model_loader == "embeddinggemma2":
            if not inference_url:
                raise EncoderNotConfiguredError(
                    f"Profile {profile!r} uses EmbeddingGemma 2, which is served "
                    "only remotely; set inference_services.embedding to "
                    "vllm_omni_embed.",
                    profile=profile,
                )
            return EmbeddingGemma2QueryEncoder(
                inference_url,
                model_name=model_name,
                embedding_dim=(profile_config.get("schema_config") or {}).get(
                    "embedding_dim", 768
                ),
            )

        if model_loader == "pplx_embed":
            if not inference_url:
                raise EncoderNotConfiguredError(
                    f"Profile {profile!r} uses pplx-embed, which is served only "
                    "remotely; set inference_services.embedding to pplx_embed.",
                    profile=profile,
                )
            return PplxEmbedQueryEncoder(
                inference_url,
                model_name=model_name,
                embedding_dim=(profile_config.get("schema_config") or {}).get(
                    "embedding_dim", 1024
                ),
            )

        if model_loader == "pplx_page":
            if not inference_url:
                raise EncoderNotConfiguredError(
                    f"Profile {profile!r} uses the pplx page model, which is "
                    "served only remotely; set inference_services.embedding to "
                    "pplx_page_embed.",
                    profile=profile,
                )
            return PplxPageQueryEncoder(
                inference_url,
                model_name=model_name,
                embedding_dim=(profile_config.get("schema_config") or {}).get(
                    "embedding_dim"
                ),
                bands=(profile_config.get("model_config") or {}).get("bands"),
            )

        name = model_name.lower()
        if "colpali" in name or "colsmol" in name:
            return ColPaliQueryEncoder(model_name, inference_service_url=inference_url)
        if "colqwen" in name:
            return ColQwenQueryEncoder(model_name, inference_service_url=inference_url)
        if "colbert" in name or "lateon" in name:
            return _build_colbert_encoder(
                model_name, profile, profile_config, system_config
            )

        profile_lower = profile.lower()
        if "colpali" in profile_lower:
            return ColPaliQueryEncoder(model_name)
        if "colqwen" in profile_lower:
            return ColQwenQueryEncoder(model_name)
        if "colbert" in profile_lower or "document" in profile_lower:
            return _build_colbert_encoder(
                model_name, profile, profile_config, system_config
            )

        raise ValueError(
            f"Cannot determine encoder type for model: {model_name} in profile: {profile}"
        )

    @classmethod
    def create_service_encoder(
        cls, profile: str, service: str, config: "SystemConfig"
    ) -> QueryEncoder:
        """The cached text encoder of inference service ``service``.

        Raises:
            EncoderNotConfiguredError: no text encoder exists for the service,
                or the service has no configured URL.
        """
        encoder_class = SERVICE_TEXT_ENCODERS.get(service)
        if encoder_class is None:
            raise EncoderNotConfiguredError(
                f"Profile {profile!r} scores a field embedded by the {service!r} "
                f"inference service, which has no query text encoder. Known: "
                f"{sorted(SERVICE_TEXT_ENCODERS)}.",
                profile=profile,
            )
        service_urls = getattr(config, "inference_service_urls", {}) or {}
        url = service_urls.get(service)
        if not url:
            raise EncoderNotConfiguredError(
                f"Profile {profile!r} scores a field embedded by the {service!r} "
                f"inference service, but no URL is configured for it. Deployed "
                f"services: {sorted(service_urls)}.",
                profile=profile,
            )
        cache_key = (service, url)
        cached = cls._encoder_cache.get(cache_key)
        if cached is not None:
            return cached
        with cls._encoder_cache_lock:
            key_lock = cls._encoder_key_locks.setdefault(cache_key, threading.Lock())
        with key_lock:
            cached = cls._encoder_cache.get(cache_key)
            if cached is None:
                cached = encoder_class(url)
                cls._encoder_cache[cache_key] = cached
            return cached

    @staticmethod
    def get_supported_profiles(config: Optional["SystemConfig"] = None) -> list:
        """Return list of supported profiles from config.json

        Args:
            config: SystemConfig instance (required for dependency injection)
        """
        if config is None:
            raise ValueError(
                "config is required for QueryEncoderFactory.get_supported_profiles(). "
                "Pass SystemConfig instance explicitly."
            )

        backend_config = config.get("backend", {})
        video_profiles = backend_config.get("profiles", {})
        return list(video_profiles.keys())
