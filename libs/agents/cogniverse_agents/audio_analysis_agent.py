"""
Audio Analysis Agent using Whisper

Uses existing AudioTranscriber for transcription and connects to Vespa
for real audio search. Supports transcript, semantic, and acoustic search.
"""

import asyncio
import logging
import math
from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from types import MappingProxyType
from typing import Any, Dict, List, Mapping, Optional

import dspy
from pydantic import Field as PydanticField
from pydantic import PrivateAttr, field_validator, model_validator

from cogniverse_agents.search.vespa_query import (
    VespaSearchError,
    ranking_timeout_s,
    vespa_error_detail,
    vespa_search_children,
)
from cogniverse_core.agents.a2a_agent import A2AAgent, A2AAgentConfig
from cogniverse_core.agents.base import AgentDeps, AgentInput, AgentOutput
from cogniverse_core.common.models.audio_embedding_generator import (
    AudioEmbeddingGenerator,
)
from cogniverse_core.common.models.audio_transcriber import AudioTranscriber
from cogniverse_core.common.models.voice_detection import remote_voice_detector
from cogniverse_core.common.models.whisper_transcription import (
    AudioChunk,
    ChunkTranscript,
    clamp_to_duration,
    decode_audio,
    response_format,
    sampling_fields,
    segments_avg_logprob,
    transcribe_in_chunks,
)
from cogniverse_core.registries.backend_registry import (
    get_backend_registry,
    leased_backend,
)
from cogniverse_foundation.config.inference_auth import inference_headers
from cogniverse_vespa._yql import nearest_neighbor

logger = logging.getLogger(__name__)

# =============================================================================
# Type-Safe Models
# =============================================================================


class AudioResult(AgentOutput):
    """Result from audio search"""

    audio_id: str = PydanticField(..., description="Audio identifier")
    audio_url: str = PydanticField(..., description="Audio URL")
    title: str = PydanticField("", description="Audio title")
    transcript: str = PydanticField("", description="Audio transcript")
    duration: float = PydanticField(0.0, description="Duration in seconds")
    relevance_score: float = PydanticField(0.0, description="Relevance score")
    speaker_labels: List[str] = PydanticField(
        default_factory=list, description="Speaker labels"
    )
    detected_events: List[str] = PydanticField(
        default_factory=list, description="Detected events"
    )
    language: str = PydanticField("unknown", description="Detected language")
    metadata: Dict[str, Any] = PydanticField(
        default_factory=dict, description="Additional metadata"
    )


class AudioSearchInput(AgentInput):
    """Type-safe input for audio search"""

    query: str = PydanticField(..., description="Search query")
    search_mode: Optional[str] = PydanticField(
        None,
        description=(
            "Search mode: transcript, semantic, acoustic, hybrid; unset takes "
            "the profile's default"
        ),
    )
    limit: int = PydanticField(20, description="Number of results")


class AudioSearchOutput(AgentOutput):
    """Type-safe output from audio search"""

    results: List[AudioResult] = PydanticField(
        default_factory=list, description="Search results"
    )
    count: int = PydanticField(0, description="Number of results")


# Services that embed an audio profile's acoustic_embedding field.
ACOUSTIC_SERVICES = frozenset({"clap_embed", "vllm_omni_embed"})

# The rank profiles each search mode ranks with, the first one the profile's
# schema declares: token vectors are ranked in two phases, one vector in one.
SEARCH_MODE_STRATEGIES = {
    "semantic": ("phased_semantic", "semantic_float"),
    "transcript": ("transcript_search",),
    "hybrid": ("hybrid_semantic_bm25",),
    "acoustic": ("acoustic_similarity",),
}


class AudioAnalysisDeps(AgentDeps):
    """Dependencies for audio analysis agent"""

    _resolved_whisper_headers: Mapping[str, str] = PrivateAttr(
        default_factory=lambda: MappingProxyType({})
    )
    _whisper_auth_resolved: bool = PrivateAttr(default=False)
    _resolved_acoustic_headers: Mapping[str, str] = PrivateAttr(
        default_factory=lambda: MappingProxyType({})
    )
    _acoustic_auth_resolved: bool = PrivateAttr(default=False)
    _resolved_voice_headers: Mapping[str, str] = PrivateAttr(
        default_factory=lambda: MappingProxyType({})
    )
    _voice_auth_resolved: bool = PrivateAttr(default=False)

    vespa_endpoint: str = PydanticField(
        "http://localhost:8080", description="Vespa endpoint"
    )
    whisper_model_size: str = PydanticField(
        "base",
        description=(
            "Whisper model size for the in-process AudioTranscriber fallback. "
            "Ignored when whisper_endpoint is set."
        ),
    )
    whisper_endpoint: Optional[str] = PydanticField(
        None,
        description=(
            "Base URL of the vllm-asr inference pod (e.g. "
            "http://vllm-asr:8000). When set, transcribe_audio POSTs to "
            "{endpoint}/v1/audio/transcriptions instead of loading "
            "Whisper in-process — mirrors the AudioProcessor remote "
            "pattern from the ingestion pipeline. Read by the runtime "
            "from system_config.inference_service_urls['vllm_asr']."
        ),
    )
    voice_endpoint: Optional[str] = PydanticField(
        None,
        description=(
            "Root URL of the voice detector (the sound-embedding service, "
            "e.g. http://clap-embed:8000) that transcription through "
            "whisper_endpoint asks what every chunk carries. Required with "
            "whisper_endpoint and refused without it."
        ),
    )
    whisper_headers: Dict[str, str] = PydanticField(
        default_factory=dict,
        repr=False,
        description=(
            "Validated request headers from the resolved Whisper endpoint. "
            "Authenticated endpoints accept only an Authorization bearer value."
        ),
    )
    whisper_model: str = PydanticField(
        "openai/whisper-large-v3-turbo",
        description=(
            "Model id sent in the /v1/audio/transcriptions request. Must "
            "match the model the vLLM ASR pod is serving — the chart's "
            "default is openai/whisper-large-v3-turbo."
        ),
    )
    audio_profile: str = PydanticField(
        ...,
        description="The tenant's audio profile, which every search names.",
    )
    audio_schema: str = PydanticField(
        ...,
        description="Base schema of audio_profile, deployed per tenant.",
    )
    acoustic_service: str = PydanticField(
        ...,
        description=(
            "Inference service that embeds audio_profile's acoustic_embedding "
            "field: clap_embed or vllm_omni_embed."
        ),
    )
    acoustic_endpoint: Optional[str] = PydanticField(
        None,
        description=(
            "URL of acoustic_service for acoustic-mode encoding. When unset, "
            "CLAP loads in-process (requires torch — unavailable in the "
            "deployed runtime image)."
        ),
    )
    acoustic_headers: Dict[str, str] = PydanticField(
        default_factory=dict,
        repr=False,
        description=(
            "Validated request headers for acoustic_endpoint. "
            "Authenticated endpoints accept only an Authorization bearer value."
        ),
    )
    deployed_audio_schema: bool | None = PydanticField(
        None,
        description="Dispatcher-verified audio schema state for this tenant",
    )
    backend_type: str = PydanticField("vespa", description="Backend type")
    backend_config: Dict[str, Any] = PydanticField(
        default_factory=dict,
        repr=False,
        description=(
            "Merged backend config, including backend.profiles, used to build "
            "the shared search backend."
        ),
    )
    config_manager: Any = PydanticField(
        None,
        repr=False,
        description="ConfigManager for search backend resolution",
    )
    schema_loader: Any = PydanticField(
        None,
        repr=False,
        description=(
            "FilesystemSchemaLoader for search backend resolution; its folder "
            "declares the time budget of the acoustic ranking"
        ),
    )

    @field_validator("whisper_headers")
    @classmethod
    def validate_whisper_headers(cls, value: Dict[str, str]) -> Dict[str, str]:
        if not value:
            return {}
        if set(value) != {"Authorization"}:
            raise ValueError("whisper_headers must contain only Authorization")
        authorization = value["Authorization"]
        scheme, separator, token = authorization.partition(" ")
        if scheme != "Bearer" or not separator or not token or token != token.strip():
            raise ValueError(
                "whisper_headers Authorization must be a canonical bearer value"
            )
        return dict(value)

    @field_validator("acoustic_service")
    @classmethod
    def validate_acoustic_service(cls, value: str) -> str:
        if value not in ACOUSTIC_SERVICES:
            raise ValueError(
                f"acoustic_service must be one of {sorted(ACOUSTIC_SERVICES)}, "
                f"got {value!r}"
            )
        return value

    @field_validator("acoustic_headers")
    @classmethod
    def validate_acoustic_headers(cls, value: Dict[str, str]) -> Dict[str, str]:
        if not value:
            return {}
        if set(value) != {"Authorization"}:
            raise ValueError("acoustic_headers must contain only Authorization")
        authorization = value["Authorization"]
        scheme, separator, token = authorization.partition(" ")
        if scheme != "Bearer" or not separator or not token or token != token.strip():
            raise ValueError(
                "acoustic_headers Authorization must be a canonical bearer value"
            )
        return dict(value)

    @model_validator(mode="after")
    def validate_endpoint_auth(self) -> "AudioAnalysisDeps":
        if not self._whisper_auth_resolved:
            if self.whisper_headers and not self.whisper_endpoint:
                raise ValueError("whisper_headers requires whisper_endpoint")
            configured_headers = (
                inference_headers(self.whisper_endpoint)
                if self.whisper_endpoint
                else {}
            )
            if configured_headers and "whisper_headers" in self.model_fields_set:
                raise ValueError(
                    "whisper_headers must not be supplied for a Modal endpoint"
                )
            self._resolved_whisper_headers = MappingProxyType(
                dict(configured_headers or self.whisper_headers)
            )
            self._whisper_auth_resolved = True
        if not self._voice_auth_resolved:
            if self.whisper_endpoint and not self.voice_endpoint:
                raise ValueError("whisper_endpoint requires voice_endpoint")
            if self.voice_endpoint and not self.whisper_endpoint:
                raise ValueError("voice_endpoint requires whisper_endpoint")
            if self.voice_endpoint:
                self._resolved_voice_headers = MappingProxyType(
                    dict(inference_headers(self.voice_endpoint))
                )
            self._voice_auth_resolved = True
        if not self._acoustic_auth_resolved:
            if self.acoustic_headers and not self.acoustic_endpoint:
                raise ValueError("acoustic_headers requires acoustic_endpoint")
            configured_headers = (
                inference_headers(self.acoustic_endpoint)
                if self.acoustic_endpoint
                else {}
            )
            if configured_headers and "acoustic_headers" in self.model_fields_set:
                raise ValueError(
                    "acoustic_headers must not be supplied for a Modal endpoint"
                )
            self._resolved_acoustic_headers = MappingProxyType(
                dict(configured_headers or self.acoustic_headers)
            )
            self._acoustic_auth_resolved = True
        return self


@dataclass
class TranscriptionResult:
    """Result from audio transcription"""

    text: str
    segments: List[Dict[str, Any]]
    language: str
    confidence: float


class RemoteTranscriptionContractError(ValueError):
    """The remote ASR endpoint returned a malformed success response."""


def _remote_contract_error(
    url: str, path: str, detail: str
) -> RemoteTranscriptionContractError:
    return RemoteTranscriptionContractError(
        f"Remote transcription response from {url} has invalid {path}: {detail}"
    )


def _required_remote_field(
    value: Mapping[str, Any], key: str, url: str, path: str
) -> Any:
    if key not in value:
        raise _remote_contract_error(url, f"{path}.{key}", "field is required")
    return value[key]


def _remote_non_negative_number(value: Any, url: str, path: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value < 0
    ):
        raise _remote_contract_error(url, path, "expected a finite non-negative number")
    return float(value)


def _remote_duration_seconds(value: Any, url: str) -> float:
    return _remote_non_negative_number(value, url, "$.duration")


def _parse_remote_transcription(body: Any, url: str) -> Dict[str, Any]:
    if not isinstance(body, Mapping):
        raise _remote_contract_error(url, "$", "expected an object")

    text = _required_remote_field(body, "text", url, "$")
    if not isinstance(text, str):
        raise _remote_contract_error(url, "$.text", "expected a string")

    language = _required_remote_field(body, "language", url, "$")
    if not isinstance(language, str) or not language.strip():
        raise _remote_contract_error(url, "$.language", "expected a non-empty string")

    duration = _remote_duration_seconds(
        _required_remote_field(body, "duration", url, "$"), url
    )
    raw_segments = _required_remote_field(body, "segments", url, "$")
    if not isinstance(raw_segments, list):
        raise _remote_contract_error(url, "$.segments", "expected a list")

    segments: List[Dict[str, Any]] = []
    for index, raw_segment in enumerate(raw_segments):
        segment_path = f"$.segments[{index}]"
        if not isinstance(raw_segment, Mapping):
            raise _remote_contract_error(url, segment_path, "expected an object")
        start = _remote_non_negative_number(
            _required_remote_field(raw_segment, "start", url, segment_path),
            url,
            f"{segment_path}.start",
        )
        end = _remote_non_negative_number(
            _required_remote_field(raw_segment, "end", url, segment_path),
            url,
            f"{segment_path}.end",
        )
        if end < start:
            raise _remote_contract_error(
                url,
                f"{segment_path}.end",
                "must be greater than or equal to start",
            )
        start = clamp_to_duration(start, duration)
        end = clamp_to_duration(end, duration)
        segment_text = _required_remote_field(raw_segment, "text", url, segment_path)
        if not isinstance(segment_text, str):
            raise _remote_contract_error(
                url, f"{segment_path}.text", "expected a string"
            )
        segments.append({"start": start, "end": end, "text": segment_text.strip()})

    return {
        "full_text": text.strip(),
        "language": language.strip(),
        "segments": segments,
        "duration": duration,
    }


def _parse_untimed_transcription(
    body: Any, url: str, chunk: AudioChunk
) -> ChunkTranscript:
    """A ``json`` answer: its text, as one segment spanning the chunk."""
    if not isinstance(body, Mapping):
        raise _remote_contract_error(url, "$", "expected an object")
    text = _required_remote_field(body, "text", url, "$")
    if not isinstance(text, str):
        raise _remote_contract_error(url, "$.text", "expected a string")
    segments = (
        [{"start": 0.0, "end": chunk.end_s - chunk.start_s, "text": text.strip()}]
        if text.strip()
        else []
    )
    return ChunkTranscript(text=text, language=None, segments=segments)


class AudioAnalysisAgent(
    A2AAgent[AudioSearchInput, AudioSearchOutput, AudioAnalysisDeps]
):
    """
    Type-safe audio content analysis using Whisper and Vespa.

    Capabilities:
    - Speech transcription using existing AudioTranscriber
    - Transcript, semantic, and hybrid text search
    - Acoustic similarity search
    - Hybrid semantic + BM25 search
    - Real Vespa backend integration
    """

    def __init__(self, deps: AudioAnalysisDeps, port: int = 8006):
        """
        Initialize Audio Analysis Agent with typed dependencies.

        Args:
            deps: Typed dependencies with tenant_id, vespa_endpoint, whisper_model_size
            port: A2A server port

        Raises:
            TypeError: If deps is not AudioAnalysisDeps
            ValidationError: If deps fails Pydantic validation
        """

        # Create DSPy module
        class AudioSearchSignature(dspy.Signature):
            query: str = dspy.InputField(desc="Audio search query")
            mode: str = dspy.InputField(
                desc="Search mode: transcript, semantic, acoustic, hybrid"
            )
            result: str = dspy.OutputField(desc="Search results")

        class AudioSearchModule(dspy.Module):
            def __init__(self):
                super().__init__()

            def forward(self, query: str, mode: str = "semantic"):
                return dspy.Prediction(
                    result=f"Searching audio: {query} (mode: {mode})"
                )

        # Create A2A config
        config = A2AAgentConfig(
            agent_name="AudioAnalysisAgent",
            agent_description="Type-safe audio analysis using Whisper and acoustic models",
            capabilities=["audio_search", "transcription", "hybrid_search"],
            port=port,
            version="1.0.0",
        )

        # Initialize A2A base
        super().__init__(deps=deps, config=config, dspy_module=AudioSearchModule())

        self._tenant_id = deps.tenant_id
        self._vespa_endpoint = deps.vespa_endpoint
        self._whisper_model_size = deps.whisper_model_size
        self._whisper_endpoint = deps.whisper_endpoint
        self._whisper_headers = deps._resolved_whisper_headers
        self._whisper_model = deps.whisper_model
        self._voice_endpoint = deps.voice_endpoint
        self._voice_headers = deps._resolved_voice_headers
        self._acoustic_headers = deps._resolved_acoustic_headers
        self._audio_profile = deps.audio_profile
        self._audio_schema = deps.audio_schema
        self._acoustic_service = deps.acoustic_service
        self._acoustic_endpoint = deps.acoustic_endpoint
        self._omni_embedder = None
        self._omni_embedder_lock = Lock()
        self._deployed_audio_schema = deps.deployed_audio_schema
        self._backend_type = deps.backend_type
        self._backend_config = dict(deps.backend_config or {})
        self.bind_config_manager(deps.config_manager)
        self.schema_loader = deps.schema_loader

        # Initialize components (lazy loading)
        self._audio_transcriber = None
        self._embedding_generator = None
        self._audio_transcriber_lock = Lock()
        self._embedding_generator_lock = Lock()

        from cogniverse_core.common.media import MediaConfig, MediaLocator

        self._locator = MediaLocator(tenant_id=deps.tenant_id, config=MediaConfig())

        logger.info(
            f"Initialized AudioAnalysisAgent for tenant: {deps.tenant_id}, "
            f"whisper: {deps.whisper_model_size}"
        )

    @property
    def _schema_name(self) -> str:
        """Tenant-scoped Vespa schema the audio ingestion pipeline feeds into."""
        from cogniverse_core.common.tenant_utils import canonical_tenant_id

        safe_tenant = canonical_tenant_id(self._tenant_id).replace(":", "_")
        return f"{self._audio_schema}_{safe_tenant}"

    @property
    def audio_transcriber(self):
        """Lazy load AudioTranscriber"""
        if self._audio_transcriber is None:
            with self._audio_transcriber_lock:
                if self._audio_transcriber is None:
                    logger.info(f"Loading Whisper model: {self._whisper_model_size}")
                    self._audio_transcriber = AudioTranscriber(
                        model_size=self._whisper_model_size
                    )
                    logger.info("✅ AudioTranscriber loaded")
        return self._audio_transcriber

    @property
    def embedding_generator(self):
        """Lazy load AudioEmbeddingGenerator"""
        if self._embedding_generator is None:
            with self._embedding_generator_lock:
                if self._embedding_generator is None:
                    logger.info("Loading audio embedding models...")
                    if self._acoustic_endpoint is None:
                        self._embedding_generator = AudioEmbeddingGenerator()
                    else:
                        self._embedding_generator = AudioEmbeddingGenerator(
                            clap_endpoint_url=self._acoustic_endpoint,
                            _resolved_headers=self._acoustic_headers,
                        )
                    logger.info("✅ AudioEmbeddingGenerator loaded")
        return self._embedding_generator

    @property
    def omni_embedder(self):
        """The EmbeddingGemma 2 client for a vllm_omni_embed audio profile."""
        if self._omni_embedder is None:
            with self._omni_embedder_lock:
                if self._omni_embedder is None:
                    from cogniverse_core.common.models.model_loaders import (
                        RemoteEmbeddingGemma2Loader,
                    )

                    if self._acoustic_endpoint is None:
                        raise ValueError(
                            f"audio profile {self._audio_profile!r} embeds with "
                            "vllm_omni_embed, which has no configured endpoint"
                        )
                    loader = RemoteEmbeddingGemma2Loader(
                        "google/embeddinggemma-2",
                        {
                            "remote_inference_url": self._acoustic_endpoint,
                            "modalities": ["audio"],
                        },
                        logger,
                        _resolved_headers=self._acoustic_headers or None,
                    )
                    self._omni_embedder, _ = loader.load_model()
        return self._omni_embedder

    def _acoustic_text_embedding(self, query: str):
        if self._acoustic_service == "vllm_omni_embed":
            return self.omni_embedder.embed_text(query)
        return self.embedding_generator.generate_acoustic_text_embedding(query)

    def _acoustic_audio_embedding(self, audio_path):
        if self._acoustic_service == "vllm_omni_embed":
            return self.omni_embedder.embed_audio_clip(audio_path)
        return self.embedding_generator.generate_acoustic_embedding(audio_path)

    async def search_audio(
        self,
        query: str,
        search_mode: Optional[str] = None,
        limit: int = 20,
    ) -> List[AudioResult]:
        """
        Search audio content

        Args:
            query: Text query
            search_mode: "acoustic", "transcript", "semantic", or "hybrid";
                None ranks with the profile's ``default_ranking``
            limit: Number of results

        Returns:
            List of AudioResult with relevance scores
        """
        try:
            logger.info(f"🔍 Searching audio: query='{query}', mode={search_mode}")
            if search_mode is None:
                ranking = await asyncio.to_thread(self._default_ranking)
                if ranking in SEARCH_MODE_STRATEGIES["acoustic"]:
                    results = await self._search_acoustic(query, limit)
                else:
                    results = await self._search_backend_mode(query, ranking, limit)
            elif search_mode not in SEARCH_MODE_STRATEGIES:
                raise ValueError(
                    f"Unknown audio search mode {search_mode!r}; expected one of "
                    "acoustic, transcript, semantic, hybrid"
                )
            else:
                await asyncio.to_thread(self._mode_ranking, search_mode)
                if search_mode == "acoustic":
                    results = await self._search_acoustic(query, limit)
                elif search_mode == "transcript":
                    results = await self._search_transcript(query, limit)
                elif search_mode == "semantic":
                    results = await self._search_semantic(query, limit)
                else:
                    results = await self._search_hybrid(query, limit)

            logger.info(f"✅ Found {len(results)} audio results")
            return results

        except Exception as e:
            # Surface the failure (degraded Vespa, outage, sidecar error) —
            # returning [] here made every backend failure read as "no results".
            logger.error(f"❌ Audio search failed: {e}")
            raise

    async def transcribe_audio(
        self,
        audio_url: str,
        language: Optional[str] = None,
    ) -> TranscriptionResult:
        """
        Transcribe audio using Whisper.

        When ``whisper_endpoint`` is set on the agent's deps, the audio is
        POSTed multipart to ``{endpoint}/v1/audio/transcriptions`` (the
        OpenAI-compatible vLLM Whisper contract). Otherwise the in-process
        AudioTranscriber runs Whisper locally — fine for dev/test on hosts
        where the cluster ASR pod is unavailable.
        """
        logger.info(f"🎤 Transcribing audio: {audio_url}")

        audio_path = self._get_audio_path(audio_url)

        if self._whisper_endpoint:
            # _transcribe_via_sidecar is sync (blocking file read + POST) —
            # offload the whole helper off the event loop.
            result = await asyncio.to_thread(
                self._transcribe_via_sidecar, Path(audio_path), language
            )
            transcription = TranscriptionResult(
                text=result["full_text"],
                segments=result["segments"],
                language=result["language"],
                confidence=1.0,
            )
        else:
            # Local Whisper is a heavy blocking model forward — same
            # offload contract as the sidecar branch above.
            result = await asyncio.to_thread(
                self.audio_transcriber.transcribe_audio,
                video_path=Path(audio_path),
                output_dir=None,
            )
            transcription = TranscriptionResult(
                text=result.get("full_text", ""),
                segments=result.get("segments", []),
                language=result.get("language", "unknown"),
                confidence=1.0,
            )

        logger.info(f"✅ Transcription complete: language={transcription.language}")
        return transcription

    def _transcribe_via_sidecar(
        self, audio_path: Path, language: Optional[str]
    ) -> Dict[str, Any]:
        """POST audio multipart to vLLM ``/v1/audio/transcriptions``.

        The audio is decoded to 16 kHz mono and the voice detector at
        ``voice_endpoint`` is asked about each chunk of at most 30 s. A chunk
        it hears a voice in is sent with timestamps, then, unless the timed
        segments reach its end, without. A timestamped response must
        include typed text, language, duration, and timestamped segments;
        empty ``segments`` remain valid for a silent chunk. An untimed
        response must include typed text. A clear-speech chunk whose untimed
        text keeps coming back empty or as a repetition loop raises
        ``EmptyTranscriptError`` or ``GarbledTranscriptError``; a detector
        that gives no answer raises ``VoiceDetectionError``.
        """
        import requests

        url = f"{self._whisper_endpoint.rstrip('/')}/v1/audio/transcriptions"
        samples = decode_audio(audio_path)

        def transcribe_chunk(
            chunk: AudioChunk,
            chunk_language: Optional[str],
            timestamps: bool,
            temperature: float,
        ) -> ChunkTranscript:
            audio_bytes = chunk.wav()
            data: Dict[str, Any] = {
                "model": self._whisper_model,
                "response_format": response_format(timestamps),
                **sampling_fields(temperature),
            }
            if chunk_language:
                data["language"] = chunk_language
            logger.info(
                f"🛰️  POST {url}  (chunk {chunk.index}, "
                f"{len(audio_bytes) / 1024:.1f} KiB audio)"
            )
            resp = requests.post(
                url,
                files={"file": (audio_path.name, audio_bytes, "audio/wav")},
                data=data,
                headers=self._whisper_headers,
                timeout=600.0,
            )
            resp.raise_for_status()
            try:
                body = resp.json()
            except ValueError as exc:
                raise _remote_contract_error(
                    url, "$", "response body is not valid JSON"
                ) from exc
            if not timestamps:
                return _parse_untimed_transcription(body, url, chunk)
            parsed = _parse_remote_transcription(body, url)
            return ChunkTranscript(
                text=body["text"],
                language=parsed["language"],
                segments=parsed["segments"],
                avg_logprob=segments_avg_logprob(body["segments"]),
            )

        return transcribe_in_chunks(
            samples,
            transcribe_chunk,
            remote_voice_detector(self._voice_endpoint, self._voice_headers),
            language=None if language in (None, "", "auto") else language,
            source=str(audio_path),
            logger=logger,
        )

    def _get_backend(self):
        """Resolve the shared audio search backend from the registry.

        Resolved on every call: the registry owns the instance's lifetime
        and closes it on capacity eviction, an overwriting set and clear, so
        a handle held on the agent across requests goes dead and every later
        search raises ``BackendClosedError``. The registry's own LRU is the
        cache and its ``set_if_absent`` resolves concurrent cold starts to
        one instance.

        This is the seam tests bind a backend at. Callers that run a search
        take :meth:`_search_backend`, which also holds it against eviction.
        """
        return get_backend_registry().get_search_backend(
            self._backend_type,
            self._backend_config,
            config_manager=self.config_manager,
            schema_loader=self.schema_loader,
        )

    def prepare(self) -> None:
        """Build what the tenant's first search naming no mode builds before
        it queries (the backend's ``prepare_tenant_search``), without
        searching: the backend's query encoder only when that search is not
        an acoustic one, whose query the agent embeds itself. Blocking."""
        acoustic = self._default_ranking() in SEARCH_MODE_STRATEGIES["acoustic"]
        with leased_backend(self._get_backend) as backend:
            backend.prepare_tenant_search(
                self._tenant_id, self._audio_profile, encoder=not acoustic
            )

    def _search_backend(self, query_dict: Dict[str, Any]):
        """Run one search on a backend resolved and held for the call."""
        with leased_backend(self._get_backend) as backend:
            return backend.search(query_dict)

    def _audio_schema_exists(self) -> bool:
        """Return True when the tenant has deployed the audio schema."""
        if self._deployed_audio_schema is not None:
            return self._deployed_audio_schema
        backend = get_backend_registry().get_metadata_backend(
            self.config_manager, self.schema_loader
        )
        return backend.schema_exists(self._audio_schema, tenant_id=self._tenant_id)

    def _mode_ranking(self, search_mode: str) -> str:
        """The rank profile ``search_mode`` ranks with on this profile's schema.
        A mode the schema declares none for is refused. A schema folder is what
        says so; an agent without one leaves the check to the search itself."""
        rankings = SEARCH_MODE_STRATEGIES[search_mode]
        if self.schema_loader is None:
            return rankings[0]
        declared = {
            profile["name"]
            for profile in self.schema_loader.load_schema(self._audio_schema)[
                "rank_profiles"
            ]
        }
        for ranking in rankings:
            if ranking in declared:
                return ranking
        modes = sorted(
            mode
            for mode, names in SEARCH_MODE_STRATEGIES.items()
            if declared.intersection(names)
        )
        raise ValueError(
            f"Audio search mode {search_mode!r} ranks with "
            f"{' or '.join(map(repr, rankings))}, which "
            f"profile {self._audio_profile!r} (schema {self._audio_schema!r}) "
            f"does not declare; its modes: {modes}"
        )

    def _default_ranking(self) -> str:
        """The rank profile a search naming no mode ranks with."""
        from cogniverse_foundation.config.utils import rank_profile_for

        if self.schema_loader is None:
            raise ValueError(
                f"Audio search on profile {self._audio_profile!r} names no mode "
                "and the agent has no schema loader to resolve its default ranking"
            )
        profiles = (self._backend_config.get("backend") or {}).get("profiles") or {}
        if self._audio_profile not in profiles:
            raise ValueError(
                f"Audio profile {self._audio_profile!r} is not in the agent's "
                f"backend config: {sorted(profiles)}"
            )
        schema = self.schema_loader.load_schema(self._audio_schema)
        return rank_profile_for(
            self._audio_profile,
            profiles[self._audio_profile],
            [profile["name"] for profile in schema["rank_profiles"]],
        )

    def _build_backend_query(
        self, query: str, strategy: str, limit: int
    ) -> Dict[str, Any]:
        return {
            "query": query,
            "type": "audio",
            "profile": self._audio_profile,
            "strategy": strategy,
            "tenant_id": self._tenant_id,
            "top_k": limit,
        }

    def _search_result_to_audio_result(self, search_result: Any) -> AudioResult:
        document = search_result.document
        metadata = dict(document.metadata)
        transcript = document.text_content or metadata.get("audio_transcript", "")
        return AudioResult(
            audio_id=metadata.get("audio_id", document.id),
            audio_url=metadata.get("source_url", ""),
            title=metadata.get("audio_title", ""),
            transcript=transcript,
            duration=metadata.get("audio_duration", 0.0),
            relevance_score=search_result.score,
            speaker_labels=metadata.get("speaker_labels", []),
            detected_events=metadata.get("detected_events", []),
            language=metadata.get("audio_language", "unknown"),
            metadata=metadata,
        )

    async def _search_backend_mode(
        self, query: str, strategy: str, limit: int
    ) -> List[AudioResult]:
        query_dict = self._build_backend_query(query, strategy, limit)
        # backend.search is synchronous; keep the async audio API responsive.
        search_results = await asyncio.to_thread(self._search_backend, query_dict)
        return [self._search_result_to_audio_result(hit) for hit in search_results]

    async def _search_transcript(self, query: str, limit: int) -> List[AudioResult]:
        """Search by transcript text using backend BM25."""
        try:
            ranking = await asyncio.to_thread(self._mode_ranking, "transcript")
            return await self._search_backend_mode(query, ranking, limit)
        except Exception as e:
            logger.error(f"❌ Transcript search failed: {e}")
            raise

    async def _search_semantic(self, query: str, limit: int) -> List[AudioResult]:
        """Search by ColBERT semantic similarity through the backend."""
        try:
            ranking = await asyncio.to_thread(self._mode_ranking, "semantic")
            return await self._search_backend_mode(query, ranking, limit)
        except Exception as e:
            logger.error(f"❌ Semantic search failed: {e}")
            raise

    async def _search_acoustic(self, query: str, limit: int) -> List[AudioResult]:
        """Search by acoustic similarity from a TEXT query.

        The acoustic service embeds text into the same space as the stored
        acoustic_embedding, so a text query is directly comparable to it.
        """
        if not await asyncio.to_thread(self._audio_schema_exists):
            return []

        logger.info("Generating query embedding for acoustic search...")
        # Blocking CLAP HTTP call — off the loop, lazy generator build included.
        query_embedding = await asyncio.to_thread(self._acoustic_text_embedding, query)
        return await self._search_by_acoustic_embedding(query_embedding, limit)

    async def _search_by_acoustic_embedding(
        self, query_embedding, limit: int
    ) -> List[AudioResult]:
        """Run an acoustic nearestNeighbor search from an acoustic embedding.

        Shared by text-query acoustic search and reference-audio similarity —
        both compare a vector from the profile's acoustic service against the
        stored ``acoustic_embedding`` field.
        """
        if not await asyncio.to_thread(self._audio_schema_exists):
            return []

        # acoustic_similarity ranks via closeness(field, acoustic_embedding),
        # which binds to a nearestNeighbor operator over the HNSW field; the
        # query tensor is the profile input query(acoustic_query).
        yql = f"select * from {self._schema_name} where " + nearest_neighbor(
            "acoustic_embedding", "acoustic_query", limit
        )

        [ranking] = SEARCH_MODE_STRATEGIES["acoustic"]
        params = {
            "yql": yql,
            "hits": limit,
            "ranking.profile": ranking,
            "input.query(acoustic_query)": query_embedding.tolist(),
            # Another audio schema may declare acoustic_query at another width.
            "model.restrict": self._schema_name,
        }

        try:
            from cogniverse_agents.search.vespa_query import vespa_search_post

            timeout_s = await asyncio.to_thread(
                ranking_timeout_s, self.schema_loader, self._audio_schema, ranking
            )
            correlation_id = f"audio_analysis_agent:{self._tenant_id}"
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
                results.append(
                    AudioResult(
                        audio_id=fields.get("audio_id", ""),
                        audio_url=fields.get("source_url", ""),
                        title=fields.get("audio_title", ""),
                        transcript=fields.get("audio_transcript", ""),
                        duration=fields.get("audio_duration", 0.0),
                        relevance_score=hit.get("relevance", 0.0),
                        speaker_labels=fields.get("speaker_labels", []),
                        detected_events=fields.get("detected_events", []),
                        language=fields.get("audio_language", "unknown"),
                    )
                )

            return results

        except Exception as e:
            logger.error(f"❌ Acoustic search failed: {e}")
            raise

    async def _search_hybrid(self, query: str, limit: int) -> List[AudioResult]:
        """Search by semantic+BM25 hybrid text retrieval through the backend."""
        try:
            ranking = await asyncio.to_thread(self._mode_ranking, "hybrid")
            return await self._search_backend_mode(query, ranking, limit)
        except Exception as e:
            logger.error(f"❌ Hybrid search failed: {e}")
            raise

    async def find_similar_audio(
        self,
        reference_audio_url: str,
        similarity_type: str = "semantic",
        limit: int = 20,
    ) -> List[AudioResult]:
        """
        Find acoustically or semantically similar audio

        Args:
            reference_audio_url: Reference audio URL or path
            similarity_type: "acoustic" or "semantic"
            limit: Number of results

        Returns:
            List of similar audio results
        """
        logger.info(f"🔍 Finding similar audio to: {reference_audio_url}")

        try:
            if similarity_type == "semantic":
                # Transcribe and search semantically
                transcription = await self.transcribe_audio(reference_audio_url)
                results = await self._search_transcript(transcription.text, limit)
            else:
                if not await asyncio.to_thread(self._audio_schema_exists):
                    return []
                # Acoustic similarity: embed the reference audio with the
                # profile's acoustic service and search the same space.
                from pathlib import Path as _Path

                audio_path = self._get_audio_path(reference_audio_url)
                reference_embedding = await asyncio.to_thread(
                    self._acoustic_audio_embedding, _Path(audio_path)
                )
                results = await self._search_by_acoustic_embedding(
                    reference_embedding, limit
                )

            logger.info(f"✅ Found {len(results)} similar audio files")
            return results

        except Exception as e:
            logger.error(f"❌ Similar audio search failed: {e}")
            raise

    def _get_audio_path(self, audio_url: str) -> str:
        """Resolve an audio URL or path to a local file via the MediaLocator.

        ``file://``, bare paths, and ``pvc://`` short-circuit to identity;
        ``http(s)://``, ``s3://``, etc. are fetched and cached locally.
        """
        return str(self._locator.localize(self._locator.to_canonical_uri(audio_url)))

    # ==========================================================================
    # Type-safe process method (required by AgentBase)
    # ==========================================================================

    async def _process_impl(self, input: AudioSearchInput) -> AudioSearchOutput:
        """
        Process audio search request with typed input/output.

        Args:
            input: Typed input with query, search_mode, limit

        Returns:
            AudioSearchOutput with results and count
        """
        self.emit_progress("encoding", "Encoding audio query...")
        self.emit_progress("retrieval", "Searching audio content...")
        results = await self.search_audio(
            query=input.query,
            search_mode=input.search_mode,
            limit=input.limit,
        )

        self.emit_progress("complete", "Audio search complete.")
        return AudioSearchOutput(results=results, count=len(results))

    def _dspy_to_a2a_output(self, result: Dict[str, Any]) -> Dict[str, Any]:
        """Convert DSPy result to A2A output format."""
        results = result.get("results", [])
        return {
            "status": "success",
            "agent": self.agent_name,
            "result_type": "audio_search_results",
            "count": result.get("count", len(results)),
            "results": [
                r.model_dump() if hasattr(r, "model_dump") else r for r in results
            ],
        }

    def _get_agent_skills(self) -> List[Dict[str, Any]]:
        """Return agent-specific skills for A2A protocol."""
        return [
            {
                "name": "search_audio",
                "description": "Search audio content by transcript, semantic, or acoustic features",
                "input_schema": {
                    "query": "string",
                    "search_mode": "string",
                    "limit": "integer",
                },
                "output_schema": {"results": "list", "count": "integer"},
            },
            {
                "name": "transcribe_audio",
                "description": "Transcribe audio to text using Whisper",
                "input_schema": {"audio_url": "string"},
                "output_schema": {
                    "text": "string",
                    "language": "string",
                    "segments": "list",
                },
            },
            {
                "name": "find_similar_audio",
                "description": "Find acoustically or semantically similar audio",
                "input_schema": {
                    "reference_audio_url": "string",
                    "similarity_type": "string",
                    "limit": "integer",
                },
                "output_schema": {"results": "list", "count": "integer"},
            },
        ]
