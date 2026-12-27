#!/usr/bin/env python3
"""
Model Loaders - Handles loading of different embedding models.

Supports both local model loading and remote inference providers:
- Local: Load models using HuggingFace transformers
- Remote: Use inference endpoints (Infinity, Modal, custom APIs)

Remote providers allow offloading model inference to dedicated services,
reducing memory usage and enabling better scaling.
"""

from __future__ import annotations

import base64
import hashlib
import logging
import mimetypes
import subprocess
import threading
import time
import weakref
from abc import ABC, abstractmethod
from collections import OrderedDict
from pathlib import Path
from types import MappingProxyType
from typing import (
    Any,
    Dict,
    List,
    Mapping,
    NamedTuple,
    Optional,
    Protocol,
    Sequence,
    Tuple,
    runtime_checkable,
)

import numpy as np
import requests
from requests.adapters import HTTPAdapter
from urllib3.exceptions import ProtocolError

from cogniverse_core.common.models.voice_detection import remote_voice_detector
from cogniverse_core.common.models.whisper_transcription import (
    decode_audio,
    lenient_chunk_answer,
    response_format,
    sampling_fields,
    transcribe_in_chunks,
)
from cogniverse_core.common.utils.retry import RetryConfig, retry_with_backoff
from cogniverse_foundation.config.inference_auth import inference_headers
from cogniverse_foundation.config.inference_service import (
    InferenceServiceUnavailableError,
)
from cogniverse_foundation.config.text_embedding import TEXT_PROMPTS

# Per-query text-encode budget on the search hot path. One text forward pass
# is tens of milliseconds, so this ceiling fails a hung sidecar fast instead
# of holding a search request open for an ingest-sized budget. Every query
# encoder derives its POST timeout from this rather than restating one.
QUERY_ENCODE_TIMEOUT_S = 30.0

# Document-side budgets: a batch of texts, and one video segment.
DOCUMENT_ENCODE_TIMEOUT_S = 120.0
SEGMENT_EMBED_TIMEOUT_S = 600.0

# How long a tripped inference-endpoint breaker rejects calls before one trial.
INFERENCE_BREAKER_RESET_TIMEOUT_S = 15.0


@runtime_checkable
class _CacheResource(Protocol):
    def _close(self) -> None: ...


def _close_cached_value(value: Any) -> None:
    resources = value if isinstance(value, tuple) else (value,)
    closed: set[int] = set()
    for resource in resources:
        identity = id(resource)
        if identity in closed:
            continue
        closed.add(identity)
        if isinstance(resource, _CacheResource):
            resource._close()


def _store_bounded_cache(
    cache: OrderedDict,
    key: Any,
    value: Any,
    *,
    capacity: int,
    label: str,
) -> None:
    displaced = None
    displaced_key = key
    restore_as_lru = False
    if key in cache:
        displaced = cache.pop(key)
    elif len(cache) >= capacity:
        displaced_key, displaced = cache.popitem(last=False)
        restore_as_lru = True

    if displaced is not None:
        try:
            _close_cached_value(displaced)
        except Exception as exc:
            cache[displaced_key] = displaced
            if restore_as_lru:
                cache.move_to_end(displaced_key, last=False)
            replacement_error = None
            try:
                _close_cached_value(value)
            except Exception as cleanup_exc:
                replacement_error = cleanup_exc
            detail = f"{label} eviction failed to close {displaced_key!r}: {exc}"
            if replacement_error is not None:
                detail += f"; replacement cleanup failed: {replacement_error}"
            raise RuntimeError(detail) from exc

    cache[key] = value
    cache.move_to_end(key)


def _resolved_inference_headers(
    endpoint_url: str,
    api_key: Optional[str],
) -> Mapping[str, str]:
    configured_headers = inference_headers(endpoint_url)
    if configured_headers:
        if api_key is not None:
            raise ValueError("api_key must not be supplied for a Modal endpoint")
        return configured_headers
    if api_key is None:
        return {}
    if not api_key or api_key != api_key.strip():
        raise ValueError("api_key must be a non-empty canonical value")
    return MappingProxyType({"Authorization": f"Bearer {api_key}"})


def _closed_without_reply(exc: requests.ConnectionError) -> bool:
    """Whether the server ended the connection before any byte of a reply."""
    error = exc.args[0] if exc.args else None
    return (
        isinstance(error, ProtocolError)
        and len(error.args) > 1
        and isinstance(error.args[1], (ConnectionResetError, BrokenPipeError))
    )


class ResendOnClosedConnection(HTTPAdapter):
    """Sends a request once more when the server ended its connection before
    any byte of a reply, as it does to a kept-alive connection it closes while
    idle just as the next request goes out on it.

    The closed connection is discarded, so the second send opens a new one. A
    timeout, a refused connection and a reply that began are raised as they
    are; so is a request whose body is a stream, which cannot be sent twice.
    A second close raises ``requests.ConnectionError`` naming the endpoint.
    """

    def send(self, request, *args, **kwargs):
        try:
            return super().send(request, *args, **kwargs)
        except requests.ConnectionError as exc:
            if not _closed_without_reply(exc) or not isinstance(
                request.body, (bytes, str, type(None))
            ):
                raise
        try:
            return super().send(request, *args, **kwargs)
        except requests.ConnectionError as exc:
            if not _closed_without_reply(exc):
                raise
            raise requests.ConnectionError(
                f"{request.url} closed the connection without a reply to both "
                f"sends of one request: {exc}",
                request=request,
            ) from exc


def inference_session() -> requests.Session:
    """A pooled session to a model endpoint, sending through
    :class:`ResendOnClosedConnection`."""
    session = requests.Session()
    for scheme in ("http://", "https://"):
        session.mount(scheme, ResendOnClosedConnection())
    return session


class ModelLoader(ABC):
    """Abstract base class for model loaders"""

    def __init__(
        self,
        model_name: str,
        config: Dict[str, Any],
        logger: Optional[logging.Logger] = None,
    ):
        self.model_name = model_name
        self.config = config
        self.logger = logger or logging.getLogger(self.__class__.__name__)
        self.model = None
        self.processor = None

    @abstractmethod
    def load_model(self) -> Tuple[Any, Any]:
        """Load model and processor"""
        pass

    def get_device(self) -> str:
        """Get the appropriate device for the model"""
        # Check config override first
        if "device" in self.config:
            return self.config["device"]

        import torch

        if torch.cuda.is_available():
            return "cuda"
        elif torch.backends.mps.is_available():
            return "mps"
        else:
            return "cpu"

    def get_dtype(self) -> "torch.dtype":  # noqa: F821
        """Get appropriate dtype for the device"""
        import torch

        device = self.get_device()
        if device == "cuda":
            return torch.bfloat16
        else:
            return torch.float32


# The embedder samples a video at this rate and reads at most this many
# frames of it; it drops the rest without an error.
OMNI_VIDEO_FPS = 1
OMNI_MAX_VIDEO_FRAMES = 32

# Decoder and encoder threads per ffmpeg run. Left to ffmpeg, both size their
# thread pools from the host's cores rather than the container's CPU limit;
# on a 32-core node re-encoding one 720p chunk then peaks at 253 MiB
# resident, against 110 MiB with 4 threads in the same wall time.
FFMPEG_THREADS = 4

# The single-vector segmenter's chunk length, its overlap, and the shortest
# remainder it keeps as a chunk of its own, in seconds.
SEGMENT_SECONDS = 6.0
SEGMENT_OVERLAP_SECONDS = 1.0
MIN_SEGMENT_SECONDS = 2.0


def longest_segment_seconds(
    segment_duration: float,
    segment_overlap: float,
    min_segment_duration: float = MIN_SEGMENT_SECONDS,
) -> float:
    """The length no chunk of the single-vector segmenter reaches past: a
    remainder shorter than ``min_segment_duration`` joins the chunk before it,
    which then runs up to that much past its step."""
    return max(
        segment_duration, segment_duration - segment_overlap + min_segment_duration
    )


def _extract_segment_b64(video_path: Path, start_time: float, end_time: float) -> str:
    """``[start_time, end_time)`` of a video as a base64 MP4 holding one frame
    per second from its start and no audio: the frames the embedder samples.

    Re-encodes rather than stream-copying: a copy cuts on the nearest keyframe,
    which shifts the segment boundary and silently embeds the wrong span.
    """
    import base64
    import os
    import tempfile

    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp_file:
        tmp_path = tmp_file.name

    try:
        subprocess.run(
            [
                "ffmpeg",
                "-threads",
                str(FFMPEG_THREADS),
                "-ss",
                str(start_time),
                "-t",
                str(end_time - start_time),
                "-i",
                str(video_path),
                "-an",
                "-vf",
                # The first frame of each sampling period, restamped one
                # period apart.
                "select='isnan(prev_selected_t)"
                f"+gt(floor(t*{OMNI_VIDEO_FPS}),"
                f"floor(prev_selected_t*{OMNI_VIDEO_FPS}))',"
                f"setpts=N/({OMNI_VIDEO_FPS}*TB),fps={OMNI_VIDEO_FPS}",
                "-c:v",
                "libx264",
                "-threads",
                str(FFMPEG_THREADS),
                "-y",
                tmp_path,
            ],
            capture_output=True,
            check=True,
        )
        with open(tmp_path, "rb") as handle:
            return base64.b64encode(handle.read()).decode("utf-8")
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass


PPLX_EMBED_SERVICE = "pplx_embed"
PPLX_EMBED_LOADER = "pplx_embed"
# Characters per pplx-embed document window. Text runs below one token per
# character, so a window stays inside the served 8,192-token context; a text
# that does not is refused by the server and fails its document.
PPLX_WINDOW_CHARS = 6000
# Texts per pplx-embed request.
PPLX_BATCH = 16
# The model_loader values whose encoders return the model's 8-bit values,
# one per dimension, instead of floats.
INT8_VECTOR_LOADERS = frozenset({PPLX_EMBED_LOADER})


PPLX_PAGE_SERVICE = "pplx_page_embed"
PPLX_PAGE_LOADER = "pplx_page"
# How many horizontal bands the page model splits one page image into.
PPLX_PAGE_BAND_COUNTS = (1, 2, 4, 8, 16, 32)


def served_int8(vectors: np.ndarray, where: str) -> np.ndarray:
    """Vectors a server returns in its model's 8-bit form, as int8. Raises
    ValueError for a value that is not a whole number in [-128, 127]."""
    whole = np.rint(vectors)
    if not np.array_equal(vectors, whole) or whole.min() < -128 or whole.max() > 127:
        raise ValueError(f"{where} returned values outside the 8-bit form")
    return whole.astype(np.int8)


def pplx_int8(vectors: np.ndarray) -> np.ndarray:
    """pplx-embed's own 8-bit form of its float vectors: round(tanh(x) * 127),
    compared by cosine."""
    return np.round(np.tanh(np.asarray(vectors, dtype=np.float32)) * 127).astype(
        np.int8
    )


def char_windows(text: str, size: int) -> List[Tuple[int, int]]:
    """Character spans that tile ``text`` in windows of at most ``size``.

    A window ends after the last whitespace in its final fifth when there is
    one, so words stay whole; otherwise it is cut at ``size``.
    """
    if size <= 0:
        raise ValueError(f"window size must be positive, got {size}")
    spans: List[Tuple[int, int]] = []
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            floor = start + size - size // 5
            cut = max(text.rfind(ch, floor, end) for ch in (" ", "\n", "\t"))
            if cut >= floor:
                end = cut + 1
        spans.append((start, end))
        start = end
    return spans


OMNI_EMBED_SERVICE = "vllm_omni_embed"
OMNI_EMBED_LOADER = "embeddinggemma2"
# EmbeddingGemma 2's retrieval query prefix. Video and audio documents are
# embedded bare: the model takes task prefixes on text only.
OMNI_QUERY_PROMPT = TEXT_PROMPTS["google/embeddinggemma-2"].query
OMNI_MODALITIES = frozenset({"video", "audio", "image", "text"})
# Characters per EmbeddingGemma 2 window of stored text, the size of the windows
# its document search was measured on; far inside the served 8,192 tokens, so
# one vector stands for one passage rather than a whole file.
OMNI_TEXT_WINDOW_CHARS = 1300
# A code chunk is one function or class and is embedded whole; a longer one is
# cut where it could pass the served 8,192 tokens.
OMNI_CODE_WINDOW_CHARS = 6000
OMNI_TEXT_BATCH = 16
OMNI_AUDIO_SAMPLE_RATE = 16000
# Both acoustic embedders see audio in windows of at most this length: CLAP
# crops anything longer at random, EmbeddingGemma 2 truncates past ~11.2 s.
AUDIO_WINDOW_SECONDS = 10.0


def audio_windows(
    duration_s: float, window_s: float = AUDIO_WINDOW_SECONDS
) -> list[tuple[float, float]]:
    """Consecutive ``[start, end)`` windows from 0 s, the last one shorter."""
    if duration_s <= 0:
        raise ValueError(f"audio duration must be positive, got {duration_s}")
    windows = []
    start = 0.0
    while start < duration_s:
        end = min(start + window_s, duration_s)
        windows.append((start, end))
        start = end
    return windows


def media_duration_seconds(media_path: Path) -> float:
    """A media file's duration as ffprobe reports it."""
    result = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "csv=p=0",
            str(media_path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    return float(result.stdout.strip())


def _has_audio_stream(media_path: Path) -> bool:
    result = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "a",
            "-show_entries",
            "stream=index",
            "-of",
            "csv=p=0",
            str(media_path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    return bool(result.stdout.strip())


class NoAudioStreamError(ValueError):
    """The media holds no audio stream."""


def _extract_audio_wav_b64(
    media_path: Path,
    start_time: float,
    end_time: float,
    sample_rate: int = OMNI_AUDIO_SAMPLE_RATE,
) -> str:
    """``[start_time, end_time)`` of a file's audio as base64 mono 16-bit WAV."""
    import base64
    import tempfile

    if not _has_audio_stream(media_path):
        raise NoAudioStreamError(f"{media_path} has no audio stream to embed")
    # A file, not a pipe: ffmpeg can only write the WAV header's data length
    # once it can seek back to it.
    with tempfile.TemporaryDirectory() as tmp_dir:
        wav_path = Path(tmp_dir) / "window.wav"
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-ss",
                str(start_time),
                "-t",
                str(end_time - start_time),
                "-i",
                str(media_path),
                "-vn",
                "-ac",
                "1",
                "-ar",
                str(sample_rate),
                "-c:a",
                "pcm_s16le",
                str(wav_path),
            ],
            capture_output=True,
            check=True,
        )
        return base64.b64encode(wav_path.read_bytes()).decode("utf-8")


class RemoteInferenceClient:
    """
    Client for remote model inference providers.

    Supports various inference endpoints:
    - Infinity: For ColPali and similar models
    - Modal: For custom deployed models
    - Custom REST APIs: Any HTTP endpoint following the standard format

    The client handles request/response formatting and error handling.
    """

    def __init__(
        self,
        endpoint_url: str,
        api_key: Optional[str] = None,
        logger: Optional[logging.Logger] = None,
        *,
        _resolved_headers: Optional[Mapping[str, str]] = None,
    ):
        self.endpoint_url = endpoint_url.rstrip("/")
        self.api_key = api_key
        self.logger = logger or logging.getLogger(self.__class__.__name__)
        self.session = inference_session()
        self.query_encode_timeout_s: float = QUERY_ENCODE_TIMEOUT_S

        if _resolved_headers is not None:
            if api_key is not None:
                raise ValueError("api_key and _resolved_headers are mutually exclusive")
            resolved_headers = _resolved_headers
        else:
            resolved_headers = _resolved_inference_headers(
                self.endpoint_url, self.api_key
            )
        self.session.headers.update(resolved_headers)

        # Per-endpoint breaker: a down inference pod trips it so calls fail fast
        # (CircuitOpenError) instead of burning their retry budget each time.
        from cogniverse_core.common.utils.circuit_breaker import (
            BreakerConfig,
            CircuitBreaker,
        )

        self._breaker = CircuitBreaker.get(
            BreakerConfig(
                name=f"inference:{self.endpoint_url}",
                failure_threshold=5,
                reset_timeout_s=INFERENCE_BREAKER_RESET_TIMEOUT_S,
                counted_exceptions=(
                    requests.RequestException,
                    ConnectionError,
                    TimeoutError,
                ),
            )
        )

    def _close(self) -> None:
        self.session.close()

    def process_images(
        self, images: list, *, retried: bool = True, **kwargs
    ) -> Dict[str, Any]:
        """Send images to the inference endpoint, guarded by the breaker.

        The breaker wraps the call, so a down endpoint fails fast with
        CircuitOpenError once tripped. A transport failure or 5xx is retried
        twice more when ``retried``; ``retried=False`` makes one attempt (the
        ingestion pipeline retries a failed segment itself).
        """
        send = self._process_images_retried if retried else self._process_images_once
        return self._breaker.call(send, images, **kwargs)

    def _process_images_once(self, images: list, **kwargs) -> Dict[str, Any]:
        """
        Send images to the remote inference endpoint in one attempt.

        Args:
            images: List of image paths or PIL images
            **kwargs: Additional parameters for the model

        Returns:
            Dict with inference results (embeddings, etc.)
        """
        try:
            # Prepare request data
            import base64
            import io

            from PIL import Image

            # Convert images to base64
            image_data = []
            for img in images:
                if isinstance(img, str) or isinstance(img, Path):
                    # Load from file
                    with Image.open(img) as pil_img:
                        buffer = io.BytesIO()
                        pil_img.save(buffer, format="PNG")
                        img_base64 = base64.b64encode(buffer.getvalue()).decode("utf-8")
                        image_data.append(img_base64)
                elif hasattr(img, "save"):  # PIL Image
                    buffer = io.BytesIO()
                    img.save(buffer, format="PNG")
                    img_base64 = base64.b64encode(buffer.getvalue()).decode("utf-8")
                    image_data.append(img_base64)
                else:
                    raise ValueError(f"Unsupported image type: {type(img)}")

            # Prepare request payload
            payload = {
                "images": image_data,
                "model": kwargs.get("model_name", "colpali"),
                **kwargs,
            }

            # Send request. CPU-only ColPali on a single keyframe sequence
            # routinely runs 5-15 min on a laptop (no GPU); 300s wasn't
            # enough to clear even a small image batch and the retry loop
            # would burn 15 min before giving up. 1800s (30 min) covers
            # batched video keyframes; tighter budgets manifest as silent
            # data loss (0 documents fed) under load.
            response = self.session.post(
                f"{self.endpoint_url}/v1/embeddings",
                json=payload,
                timeout=1800,
            )
            response.raise_for_status()

            # Parse response
            result = response.json()

            # Convert embeddings to numpy array
            embeddings = np.array(result.get("embeddings", []))

            return {
                "embeddings": embeddings,
                "processing_time": result.get("processing_time", 0.0),
                "model": result.get("model"),
                "usage": result.get("usage", {}),
            }

        except Exception as e:
            self.logger.error(f"Remote inference failed: {e}")
            raise

    _process_images_retried = retry_with_backoff(
        config=RetryConfig(
            max_attempts=3,
            initial_delay=0.5,
            exceptions=(requests.RequestException, ConnectionError, TimeoutError),
        )
    )(_process_images_once)

    def process_images_vllm(
        self, images: list, *, retried: bool = True, **kwargs
    ) -> Dict[str, Any]:
        """``_process_images_vllm_once``, with two more attempts after a
        transport failure or 5xx when ``retried``; ``retried=False`` makes one
        attempt (the ingestion pipeline retries a failed segment itself)."""
        send = (
            self._process_images_vllm_retried
            if retried
            else self._process_images_vllm_once
        )
        return send(images, **kwargs)

    def _process_images_vllm_once(self, images: list, **kwargs) -> Dict[str, Any]:
        """POST images to vLLM's ``/pooling`` endpoint (one request per image,
        issued concurrently) and return per-token multi-vector embeddings.

        vLLM 0.20+ doesn't register ``/v1/embeddings`` for ColPali's
        architecture — it stays on ``/pooling`` regardless of runner
        flags — and only the chat-style ``messages`` shape accepts
        image_url content (the ``input`` shape fails validation). The
        endpoint takes one image per request, so concurrent requests are
        the batching mechanism: vLLM's continuous batching coalesces them
        into shared forward passes server-side.

        ``embeddings`` is one float32 ``[T, D]`` array for one image, a
        float32 ``[N, T, D]`` array when every image yields the same token
        count, and otherwise an object array of ``N`` float32 ``[T, D]``
        arrays.
        """
        import base64
        import io
        from concurrent.futures import ThreadPoolExecutor

        from PIL import Image

        from cogniverse_foundation.inference_specs import get_inference_service_spec

        dim = get_inference_service_spec("vllm_colpali").output_dimension

        def encode_and_post(img) -> tuple[np.ndarray, Dict[str, Any]]:
            if isinstance(img, (str, Path)):
                with Image.open(img) as pil_img:
                    buf = io.BytesIO()
                    pil_img.save(buf, format="PNG")
                    b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
            elif hasattr(img, "save"):
                buf = io.BytesIO()
                img.save(buf, format="PNG")
                b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
            else:
                raise ValueError(f"Unsupported image type: {type(img)}")

            payload = {
                "model": kwargs.get("model_name", kwargs.get("model", "")),
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "image_url",
                                "image_url": {"url": f"data:image/png;base64,{b64}"},
                            }
                        ],
                    }
                ],
                # Raw float32 bytes: a JSON float list is parsed into one
                # Python float per value (~280k per image), several responses
                # at a time.
                "encoding_format": "base64",
            }
            response = self.session.post(
                f"{self.endpoint_url}/pooling",
                json=payload,
                timeout=1800,
            )
            response.raise_for_status()
            body = response.json()
            values = np.frombuffer(
                base64.b64decode(body.get("data", [{}])[0].get("data", "")),
                dtype=np.float32,
            )
            body.pop("data", None)
            if values.size % dim:
                raise ValueError(
                    f"vllm_colpali at {self.endpoint_url} returned {values.size} "
                    f"values, not a whole number of {dim}-dim token vectors"
                )
            return values.reshape(-1, dim), body

        if len(images) <= 1:
            results = [encode_and_post(img) for img in images]
        else:
            with ThreadPoolExecutor(max_workers=min(8, len(images))) as pool:
                results = list(pool.map(encode_and_post, images))

        per_image = [vectors for vectors, _ in results]
        result = results[-1][1] if results else {}

        if len(per_image) == 1:
            embeddings = per_image[0]
        elif len({v.shape for v in per_image}) == 1:
            embeddings = np.stack(per_image)
        else:
            embeddings = np.empty(len(per_image), dtype=object)
            for i, vectors in enumerate(per_image):
                embeddings[i] = vectors

        return {
            "embeddings": embeddings,
            "processing_time": result.get("processing_time", 0.0),
            "model": result.get("model"),
            "usage": result.get("usage", {}),
        }

    _process_images_vllm_retried = retry_with_backoff(
        config=RetryConfig(
            max_attempts=3,
            initial_delay=0.5,
            exceptions=(requests.RequestException, ConnectionError, TimeoutError),
        )
    )(_process_images_vllm_once)

    def process_queries_vllm(self, queries: list, **kwargs) -> Dict[str, Any]:
        """Encode text queries via vLLM, guarded by the endpoint breaker."""
        return self._breaker.call(self._process_queries_vllm_impl, queries, **kwargs)

    def _process_queries_vllm_impl(self, queries: list, **kwargs) -> Dict[str, Any]:
        """POST one text query at a time to vLLM's ``/pooling`` endpoint
        and return per-token multi-vector embeddings.

        Mirrors ``process_images_vllm`` but with ``type=text`` content
        for ColPali / ColQwen text-side query encoding.
        """
        per_query: list[np.ndarray] = []
        result: Dict[str, Any] = {}
        for query in queries:
            payload = {
                "model": kwargs.get("model_name", kwargs.get("model", "")),
                "messages": [
                    {
                        "role": "user",
                        "content": [{"type": "text", "text": str(query)}],
                    }
                ],
            }
            response = self.session.post(
                f"{self.endpoint_url}/pooling",
                json=payload,
                timeout=self.query_encode_timeout_s,
            )
            response.raise_for_status()
            result = response.json()
            tokens = result.get("data", [{}])[0].get("data", [])
            per_query.append(np.array(tokens))

        embeddings = (
            per_query[0] if len(per_query) == 1 else np.array(per_query, dtype=object)
        )

        return {
            "embeddings": embeddings,
            "processing_time": result.get("processing_time", 0.0),
            "model": result.get("model"),
            "usage": result.get("usage", {}),
        }

    def embed_messages(
        self,
        content: List[Dict[str, Any]],
        *,
        timeout: float,
        retried: bool = True,
    ):
        """One ``vllm_omni_embed`` vector for a chat message's content parts.

        Returns the L2-normalized float32 vector. A 4xx is the request's
        fault and raises ValueError at once; an unreachable, hung or failing
        server raises InferenceServiceUnavailableError, after two more
        attempts when ``retried`` and at once otherwise (the ingestion
        pipeline retries a failed segment itself).
        """
        from cogniverse_foundation.inference_specs import (
            get_inference_service_spec,
        )

        spec = get_inference_service_spec(OMNI_EMBED_SERVICE)
        # The chat path skips the tokenizer's BOS/EOS unless asked; without
        # them the vector drifts from the model's own (Sentence-Transformers)
        # encoding to a cosine as low as 0.62.
        payload = {
            "model": spec.model_id,
            "messages": [{"role": "user", "content": content}],
            "add_special_tokens": True,
        }
        post = self._post_embeddings_retried if retried else self._post_embeddings
        try:
            data = self._breaker.call(
                post, payload, timeout=timeout, service=OMNI_EMBED_SERVICE
            )
        except requests.HTTPError as exc:
            raise InferenceServiceUnavailableError(
                OMNI_EMBED_SERVICE,
                f"{OMNI_EMBED_SERVICE} at {self.endpoint_url} failed "
                f"({exc.response.status_code}): {exc.response.text}",
            ) from exc
        except (requests.RequestException, ConnectionError, TimeoutError) as exc:
            raise InferenceServiceUnavailableError(
                OMNI_EMBED_SERVICE,
                f"{OMNI_EMBED_SERVICE} at {self.endpoint_url} did not answer: "
                f"{type(exc).__name__}: {exc}",
            ) from exc

        items = data.get("data") if isinstance(data, dict) else None
        if not items or not isinstance(items[0], dict) or not items[0].get("embedding"):
            raise ValueError(
                f"{OMNI_EMBED_SERVICE} at {self.endpoint_url} returned no vector"
            )
        vector = np.asarray(items[0]["embedding"], dtype=np.float32)
        if vector.shape != (spec.output_dimension,):
            raise ValueError(
                f"{OMNI_EMBED_SERVICE} at {self.endpoint_url} returned a "
                f"{vector.size}-dim vector; the service contract is "
                f"{spec.output_dimension}"
            )
        norm = float(np.linalg.norm(vector))
        if not np.isfinite(norm) or norm == 0.0:
            raise ValueError(
                f"{OMNI_EMBED_SERVICE} at {self.endpoint_url} returned a vector "
                f"with norm {norm}"
            )
        return vector / norm

    def embed_texts(
        self,
        texts: List[str],
        *,
        service: str,
        timeout: float,
        retried: bool = True,
    ) -> np.ndarray:
        """``service``'s vectors for ``texts``, one float32 row per text in
        input order, as the server returns them (not normalized).

        A 4xx is the request's fault and raises ValueError at once; an
        unreachable, hung or failing server raises
        InferenceServiceUnavailableError, after two more attempts when
        ``retried`` and at once otherwise.
        """
        from cogniverse_foundation.inference_specs import (
            get_inference_service_spec,
        )

        spec = get_inference_service_spec(service)
        payload = {"model": spec.model_id, "input": list(texts)}
        post = self._post_embeddings_retried if retried else self._post_embeddings
        try:
            data = self._breaker.call(post, payload, timeout=timeout, service=service)
        except requests.HTTPError as exc:
            raise InferenceServiceUnavailableError(
                service,
                f"{service} at {self.endpoint_url} failed "
                f"({exc.response.status_code}): {exc.response.text}",
            ) from exc
        except (requests.RequestException, ConnectionError, TimeoutError) as exc:
            raise InferenceServiceUnavailableError(
                service,
                f"{service} at {self.endpoint_url} did not answer: "
                f"{type(exc).__name__}: {exc}",
            ) from exc

        where = f"{service} at {self.endpoint_url}"
        rows = data.get("data") if isinstance(data, dict) else None
        if not isinstance(rows, list) or len(rows) != len(texts):
            got = len(rows) if isinstance(rows, list) else "no"
            raise ValueError(f"{where} returned {got} vectors for {len(texts)} texts")
        by_index = {}
        for row in rows:
            index = row.get("index") if isinstance(row, dict) else None
            if not isinstance(index, int) or isinstance(index, bool):
                raise ValueError(f"{where} returned a row without an integer index")
            by_index[index] = row.get("embedding")
        if sorted(by_index) != list(range(len(texts))):
            raise ValueError(
                f"{where} returned indices {sorted(by_index)} for {len(texts)} texts"
            )
        try:
            vectors = np.asarray(
                [by_index[i] for i in range(len(texts))], dtype=np.float32
            )
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{where} returned non-numeric vectors") from exc
        if vectors.shape != (len(texts), spec.output_dimension):
            raise ValueError(
                f"{where} returned vectors of shape {vectors.shape}; the service "
                f"contract is {spec.output_dimension} dimensions"
            )
        if not np.isfinite(vectors).all():
            raise ValueError(f"{where} returned non-finite values")
        return vectors

    def embed_page_bands(
        self, data: bytes, mime: str, bands: int, *, timeout: float
    ) -> np.ndarray:
        """``pplx_page_embed``'s 8-bit vectors for one page image: one int8
        row per horizontal band, top to bottom. The server returns fewer than
        ``bands`` rows for a page too small to hold that many.

        A single attempt (ingestion retries a failed page itself). A 4xx is
        the request's fault and raises ValueError; an unreachable, hung or
        failing server raises InferenceServiceUnavailableError.
        """
        from cogniverse_foundation.inference_specs import (
            get_inference_service_spec,
        )

        service = PPLX_PAGE_SERVICE
        spec = get_inference_service_spec(service)
        encoded = base64.b64encode(data).decode("ascii")
        payload = {
            "model": spec.model_id,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:{mime};base64,{encoded}"},
                        }
                    ],
                }
            ],
            "bands": bands,
        }
        where = f"{service} at {self.endpoint_url}"
        try:
            body = self._breaker.call(
                self._post_embeddings, payload, timeout=timeout, service=service
            )
        except requests.HTTPError as exc:
            raise InferenceServiceUnavailableError(
                service,
                f"{where} failed ({exc.response.status_code}): {exc.response.text}",
            ) from exc
        except (requests.RequestException, ConnectionError, TimeoutError) as exc:
            raise InferenceServiceUnavailableError(
                service, f"{where} did not answer: {type(exc).__name__}: {exc}"
            ) from exc

        rows = body.get("data") if isinstance(body, dict) else None
        if not isinstance(rows, list) or not 1 <= len(rows) <= bands:
            got = len(rows) if isinstance(rows, list) else "no"
            raise ValueError(f"{where} returned {got} band vectors for {bands} bands")
        indices = [row.get("index") if isinstance(row, dict) else None for row in rows]
        if indices != list(range(len(rows))):
            raise ValueError(f"{where} returned band indices {indices}")
        try:
            vectors = np.asarray([row.get("embedding") for row in rows], np.float32)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{where} returned non-numeric vectors") from exc
        if vectors.shape != (len(rows), spec.output_dimension):
            raise ValueError(
                f"{where} returned vectors of shape {vectors.shape}; the service "
                f"contract is {spec.output_dimension} dimensions"
            )
        if not np.isfinite(vectors).all():
            raise ValueError(f"{where} returned non-finite values")
        return served_int8(vectors, where)

    def _post_embeddings(
        self, payload: Dict[str, Any], *, timeout: float, service: str
    ) -> Any:
        response = self.session.post(
            f"{self.endpoint_url}/v1/embeddings", json=payload, timeout=timeout
        )
        if 400 <= response.status_code < 500:
            raise ValueError(
                f"{service} at {self.endpoint_url} rejected the request "
                f"({response.status_code}): {response.text}"
            )
        response.raise_for_status()
        return response.json()

    _post_embeddings_retried = retry_with_backoff(
        config=RetryConfig(
            max_attempts=3,
            initial_delay=0.5,
            exceptions=(requests.RequestException, ConnectionError, TimeoutError),
        )
    )(_post_embeddings)


class RemoteColPaliLoader(ModelLoader):
    """
    Remote ColPali multi-vector loader.

    Talks to a vLLM ``ColPaliForRetrieval`` instance serving
    ``TomoroAI/tomoro-colqwen3-embed-4b`` (or any colpali-engine HF
    variant vLLM accepts) over the OpenAI-compatible /v1/embeddings
    endpoint with the ``token_embed`` pooling task. Returns per-token
    embeddings (shape ``[num_patches, 320]`` for tomoro-colqwen3-embed-4b).

    ``RemoteInferenceClient.process_images_vllm`` constructs the
    OpenAI-compat payload.
    """

    def __init__(
        self,
        model_name: str,
        config: Dict[str, Any],
        logger: Optional[logging.Logger] = None,
        *,
        _resolved_headers: Optional[Mapping[str, str]] = None,
    ):
        super().__init__(model_name, config, logger)

        # Remote inference config (fields defined in configs/config.json)
        self.remote_url = config.get("remote_inference_url")
        self.api_key = config.get("remote_inference_api_key")

        if not self.remote_url:
            raise ValueError("remote_inference_url required for remote model loader")

        resolved_headers = _resolved_headers or _resolved_inference_headers(
            self.remote_url, self.api_key
        )
        self.client = RemoteInferenceClient(
            self.remote_url,
            logger=self.logger,
            _resolved_headers=resolved_headers,
        )
        # Bind the OpenAI-compat path so callers that only see the
        # client surface (model, processor) hit the vLLM contract.
        self.client.process_images = self.client.process_images_vllm  # type: ignore[method-assign]
        self.client.process_queries = self.client.process_queries_vllm  # type: ignore[method-assign]

    def load_model(self) -> Tuple[Any, Any]:
        """
        For remote inference, return the client as both model and processor.

        The client handles both preprocessing (processor) and inference (model).
        """
        self.logger.info(
            f"Initialized vLLM ColPali inference at {self.remote_url} "
            f"(model={self.model_name})"
        )
        return self.client, self.client


class RemoteEmbeddingGemma2Loader(ModelLoader):
    """Remote loader for EmbeddingGemma 2 on the ``vllm_omni_embed`` service.

    One model embeds the query text and the indexed media into the same
    space. The profile's ``modalities`` choose what a video chunk sends: its
    frames, its audio track, or both in one input; ``image`` has each image
    embedded as it is stored; ``text`` embeds windows of document text.
    """

    def __init__(
        self,
        model_name: str,
        config: Dict[str, Any],
        logger: Optional[logging.Logger] = None,
        *,
        _resolved_headers: Optional[Mapping[str, str]] = None,
    ):
        super().__init__(model_name, config, logger)

        self.remote_url = config.get("remote_inference_url")
        if not self.remote_url:
            raise ValueError(
                "remote_inference_url required for remote EmbeddingGemma 2 loader"
            )
        modalities = list(config.get("modalities") or [])
        if not modalities or not set(modalities) <= OMNI_MODALITIES:
            raise ValueError(
                "embeddinggemma2 modalities must be a non-empty subset of "
                f"{sorted(OMNI_MODALITIES)}, got {modalities}"
            )
        self.modalities = tuple(modalities)
        resolved_headers = _resolved_headers or _resolved_inference_headers(
            self.remote_url, config.get("remote_inference_api_key")
        )
        self.client = RemoteInferenceClient(
            self.remote_url,
            logger=self.logger,
            _resolved_headers=resolved_headers,
        )

    def load_model(self) -> Tuple[Any, Any]:
        """Return the remote EmbeddingGemma 2 wrapper."""
        self.logger.info(
            f"Initialized remote EmbeddingGemma 2 inference at {self.remote_url}"
        )
        return _EmbeddingGemma2Remote(self.client, self.modalities), None


class _EmbeddingGemma2Remote:
    def __init__(self, client: RemoteInferenceClient, modalities: Tuple[str, ...]):
        self.client = client
        self.modalities = modalities

    def process_video_segment(
        self, video_path: Path, start_time: float, end_time: float
    ) -> Dict[str, Any]:
        """One chunk's vector, its frames and audio sent as one input. A video
        without an audio stream is embedded from its frames alone; a profile
        that embeds only audio raises ``NoAudioStreamError`` on it."""
        started = time.monotonic()
        content: List[Dict[str, Any]] = []
        if "video" in self.modalities:
            video_b64 = _extract_segment_b64(video_path, start_time, end_time)
            content.append(
                {
                    "type": "video_url",
                    "video_url": {"url": f"data:video/mp4;base64,{video_b64}"},
                }
            )
        if "audio" in self.modalities:
            try:
                content.append(self._audio_part(video_path, start_time, end_time))
            except NoAudioStreamError:
                if not content:
                    raise
        vector = self.client.embed_messages(
            content, timeout=SEGMENT_EMBED_TIMEOUT_S, retried=False
        )
        return {
            "embeddings_np": vector,
            "processing_time": time.monotonic() - started,
        }

    def embed_audio_window(
        self,
        audio_path: Path,
        start_time: float,
        end_time: float,
        *,
        retried: bool = False,
    ) -> np.ndarray:
        """One audio window's vector. A single attempt unless ``retried``:
        ingestion retries a failed window itself."""
        return self.client.embed_messages(
            [self._audio_part(audio_path, start_time, end_time)],
            timeout=SEGMENT_EMBED_TIMEOUT_S,
            retried=retried,
        )

    def embed_audio_clip(self, audio_path: Path) -> np.ndarray:
        """A whole clip as the normalized mean of its window vectors."""
        vectors = [
            self.embed_audio_window(audio_path, start, end, retried=True)
            for start, end in audio_windows(media_duration_seconds(audio_path))
        ]
        mean = np.mean(vectors, axis=0)
        return (mean / np.linalg.norm(mean)).astype(np.float32)

    def embed_image(self, image_path: Path) -> np.ndarray:
        """One image's vector, from the file's bytes as stored. A single
        attempt: ingestion retries a failed image itself."""
        return self.embed_image_bytes(
            image_path.read_bytes(),
            mimetypes.guess_type(image_path.name)[0] or "image/jpeg",
        )

    def embed_image_bytes(self, data: bytes, mime: str) -> np.ndarray:
        """One image's vector from its encoded bytes. A single attempt."""
        if "image" not in self.modalities:
            raise ValueError(
                "embeddinggemma2 embeds an image only for a profile whose "
                f"modalities include 'image', got {list(self.modalities)}"
            )
        encoded = base64.b64encode(data).decode("ascii")
        return self.client.embed_messages(
            [
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:{mime};base64,{encoded}"},
                }
            ],
            timeout=SEGMENT_EMBED_TIMEOUT_S,
            retried=False,
        )

    def embed_text(self, text: str) -> np.ndarray:
        """A query's vector. A single attempt: the search degrades the leg
        rather than wait out retries on the query path."""
        return self.client.embed_messages(
            [{"type": "text", "text": f"{OMNI_QUERY_PROMPT}{text}"}],
            timeout=self.client.query_encode_timeout_s,
            retried=False,
        )

    def encode(
        self,
        texts: Sequence[str],
        is_query: bool = False,
        titles: Optional[Sequence[Optional[str]]] = None,
    ) -> np.ndarray:
        """One normalized row per text, sent ``OMNI_TEXT_BATCH`` per request.

        A document is embedded behind its entry of ``titles``. A query is one
        attempt; document text is retried.
        """
        texts = list(texts)
        if not texts:
            raise ValueError("EmbeddingGemma 2 encode needs at least one text")
        prompts = TEXT_PROMPTS["google/embeddinggemma-2"]
        if is_query:
            prompted = [f"{prompts.query}{text}" for text in texts]
        else:
            prompted = [
                f"{prompts.document_prompt(title)}{text}"
                for title, text in zip(
                    titles if titles is not None else [None] * len(texts),
                    texts,
                    strict=True,
                )
            ]
        rows = np.concatenate(
            [
                self.client.embed_texts(
                    prompted[start : start + OMNI_TEXT_BATCH],
                    service=OMNI_EMBED_SERVICE,
                    timeout=(
                        self.client.query_encode_timeout_s
                        if is_query
                        else DOCUMENT_ENCODE_TIMEOUT_S
                    ),
                    retried=not is_query,
                )
                for start in range(0, len(prompted), OMNI_TEXT_BATCH)
            ]
        )
        return rows / np.linalg.norm(rows, axis=1, keepdims=True)

    @staticmethod
    def text_windows(texts: Sequence[str]) -> List[List[Tuple[int, int]]]:
        """Character spans tiling each text into ``OMNI_TEXT_WINDOW_CHARS``
        windows."""
        return [char_windows(text, OMNI_TEXT_WINDOW_CHARS) for text in texts]

    @staticmethod
    def _audio_part(media_path: Path, start_time: float, end_time: float) -> dict:
        return {
            "type": "input_audio",
            "input_audio": {
                "data": _extract_audio_wav_b64(media_path, start_time, end_time),
                "format": "wav",
            },
        }

    def _close(self) -> None:
        self.client._close()


class RemotePplxEmbedLoader(ModelLoader):
    """Remote loader for pplx-embed on the ``pplx_embed`` service."""

    def __init__(
        self,
        model_name: str,
        config: Dict[str, Any],
        logger: Optional[logging.Logger] = None,
        *,
        _resolved_headers: Optional[Mapping[str, str]] = None,
    ):
        super().__init__(model_name, config, logger)
        self.remote_url = config.get("remote_inference_url")
        if not self.remote_url:
            raise ValueError(
                "remote_inference_url required for remote pplx-embed loader"
            )
        resolved_headers = _resolved_headers or _resolved_inference_headers(
            self.remote_url, config.get("remote_inference_api_key")
        )
        self.client = RemoteInferenceClient(
            self.remote_url,
            logger=self.logger,
            _resolved_headers=resolved_headers,
        )

    def load_model(self) -> Tuple[Any, Any]:
        """Return the remote pplx-embed wrapper."""
        self.logger.info(
            f"Initialized remote pplx-embed inference at {self.remote_url}"
        )
        return _PplxEmbedRemote(self.client), None


class _PplxEmbedRemote:
    """pplx-embed's 8-bit vectors (``pplx_int8``) for queries and document
    text alike; the model takes no prompt on either."""

    def __init__(self, client: RemoteInferenceClient):
        self.client = client
        self.endpoint_url = client.endpoint_url

    def encode(self, texts: Sequence[str], is_query: bool = False) -> np.ndarray:
        """One int8 row per text, sent ``PPLX_BATCH`` texts per request. A
        query is one attempt; document text is retried."""
        texts = list(texts)
        if not texts:
            raise ValueError("pplx-embed encode needs at least one text")
        timeout = (
            self.client.query_encode_timeout_s
            if is_query
            else DOCUMENT_ENCODE_TIMEOUT_S
        )
        vectors = [
            self.client.embed_texts(
                texts[start : start + PPLX_BATCH],
                service=PPLX_EMBED_SERVICE,
                timeout=timeout,
                retried=not is_query,
            )
            for start in range(0, len(texts), PPLX_BATCH)
        ]
        return pplx_int8(np.concatenate(vectors))

    @staticmethod
    def text_windows(texts: Sequence[str]) -> List[List[Tuple[int, int]]]:
        """Character spans tiling each text into ``PPLX_WINDOW_CHARS`` windows."""
        return [char_windows(text, PPLX_WINDOW_CHARS) for text in texts]

    def _close(self) -> None:
        self.client._close()


class RemoteColBERTLoader(ModelLoader):
    """Remote ColBERT model loader against a PyLate inference service.

    Returns a wrapper with an .encode() method matching pylate.models.ColBERT,
    so EmbeddingGeneratorImpl can use it interchangeably with local ColBERT.
    The service (``cogniverse_cli/modal_inference/servers/pylate.py``) runs
    the canonical PyLate tokenization and forward pass — query expansion with
    masked attention and the document punctuation skiplist — so the client
    sends raw text plus ``is_query`` and returns one float32 per-token matrix
    per text.
    """

    def __init__(
        self,
        model_name: str,
        config: Dict[str, Any],
        logger: Optional[logging.Logger] = None,
        *,
        _resolved_headers: Optional[Mapping[str, str]] = None,
    ):
        super().__init__(model_name, config, logger)
        self.remote_url = config.get("remote_inference_url")
        self.api_key = config.get("remote_inference_api_key")
        if not self.remote_url:
            raise ValueError("remote_inference_url required for remote ColBERT loader")
        self._resolved_headers = _resolved_headers or _resolved_inference_headers(
            self.remote_url, self.api_key
        )

    def load_model(self) -> Tuple[Any, Any]:
        """Return a ColBERT-compatible wrapper that calls the remote endpoint."""
        self.logger.info(f"Initialized remote ColBERT inference at {self.remote_url}")

        class ColBERTRemoteWrapper:
            def __init__(self, endpoint_url, headers, model_name):
                self.endpoint_url = endpoint_url.rstrip("/")
                self.model_name = model_name
                self.session = inference_session()
                self.session.headers.update(headers)

            def _close(self) -> None:
                self.session.close()

            def encode(
                self,
                texts: list,
                is_query: bool = False,
                batch_size: int = 32,
                **kwargs,
            ) -> list:
                """Encode texts via the PyLate service's ``/pooling`` route.

                Matches ``pylate.models.ColBERT.encode()``. The service owns
                the canonical PyLate behavior for both directions — query
                expansion with masked attention and the document punctuation
                skiplist — so raw text plus ``is_query`` goes over the wire
                and each text's per-token matrix comes back as float32.
                """
                all_embeddings = []
                for i in range(0, len(texts), batch_size):
                    chunk = texts[i : i + batch_size]
                    payload = {
                        "input": chunk,
                        "model": self.model_name,
                        "is_query": is_query,
                    }
                    try:
                        resp = self.session.post(
                            f"{self.endpoint_url}/pooling",
                            json=payload,
                            timeout=(
                                QUERY_ENCODE_TIMEOUT_S
                                if is_query
                                else DOCUMENT_ENCODE_TIMEOUT_S
                            ),
                        )
                        resp.raise_for_status()
                    except requests.HTTPError as exc:
                        raise RuntimeError(
                            "remote ColBERT pooling failed for model "
                            f"{self.model_name!r} at {self.endpoint_url}"
                        ) from exc
                    except requests.RequestException as exc:
                        raise InferenceServiceUnavailableError(
                            "colbert_pooling",
                            "remote ColBERT pooling sidecar unreachable for "
                            f"model {self.model_name!r} at {self.endpoint_url}",
                        ) from exc
                    try:
                        response_payload = resp.json()
                    except ValueError as exc:
                        raise RuntimeError(
                            "remote ColBERT pooling returned invalid JSON for model "
                            f"{self.model_name!r} at {self.endpoint_url}"
                        ) from exc
                    if not isinstance(response_payload, dict):
                        raise RuntimeError(
                            "remote ColBERT pooling returned a non-object payload for "
                            f"model {self.model_name!r} at {self.endpoint_url}"
                        )
                    items = response_payload.get("data")
                    if not isinstance(items, list) or len(items) != len(chunk):
                        item_count = (
                            len(items) if isinstance(items, list) else "non-list"
                        )
                        raise RuntimeError(
                            "remote ColBERT pooling returned "
                            f"{item_count} embeddings for {len(chunk)} inputs from "
                            f"model {self.model_name!r} at {self.endpoint_url}"
                        )
                    for item in items:
                        if not isinstance(item, dict):
                            raise RuntimeError(
                                "remote ColBERT pooling returned a non-object embedding "
                                f"for model {self.model_name!r} at {self.endpoint_url}"
                            )
                        matrix = item.get("data")
                        if not isinstance(matrix, list):
                            raise RuntimeError(
                                "remote ColBERT pooling returned a non-list embedding for "
                                f"model {self.model_name!r} at {self.endpoint_url}"
                            )
                        # A long document's vectors as Python floats take
                        # 8 times the memory of the array.
                        all_embeddings.append(np.asarray(matrix, dtype=np.float32))

                return all_embeddings

            def text_windows(self, texts: list) -> list:
                """Character spans tiling each text into encodable windows.

                The model's tokenizer and document window live in the
                service, so the split comes from there: the caller indexes
                one document per span instead of sending text the encoder
                would silently drop past its window.
                """
                payload = {"input": texts, "model": self.model_name}
                try:
                    resp = self.session.post(
                        f"{self.endpoint_url}/windows",
                        json=payload,
                        timeout=DOCUMENT_ENCODE_TIMEOUT_S,
                    )
                    resp.raise_for_status()
                except requests.HTTPError as exc:
                    raise RuntimeError(
                        "remote ColBERT windowing failed for model "
                        f"{self.model_name!r} at {self.endpoint_url}"
                    ) from exc
                except requests.RequestException as exc:
                    raise InferenceServiceUnavailableError(
                        "colbert_windows",
                        "remote ColBERT pooling sidecar unreachable for "
                        f"model {self.model_name!r} at {self.endpoint_url}",
                    ) from exc
                try:
                    response_payload = resp.json()
                except ValueError as exc:
                    raise RuntimeError(
                        "remote ColBERT windowing returned invalid JSON for model "
                        f"{self.model_name!r} at {self.endpoint_url}"
                    ) from exc
                items = (
                    response_payload.get("data")
                    if isinstance(response_payload, dict)
                    else None
                )
                if not isinstance(items, list) or len(items) != len(texts):
                    item_count = len(items) if isinstance(items, list) else "non-list"
                    raise RuntimeError(
                        "remote ColBERT windowing returned "
                        f"{item_count} results for {len(texts)} inputs from "
                        f"model {self.model_name!r} at {self.endpoint_url}"
                    )
                spans = []
                for item, text in zip(items, texts):
                    item_spans = item.get("spans") if isinstance(item, dict) else None
                    if not isinstance(item_spans, list) or not item_spans:
                        raise RuntimeError(
                            "remote ColBERT windowing returned no spans for model "
                            f"{self.model_name!r} at {self.endpoint_url}"
                        )
                    parsed = [(int(span[0]), int(span[1])) for span in item_spans]
                    if parsed[0][0] != 0 or parsed[-1][1] != len(text):
                        raise RuntimeError(
                            "remote ColBERT windowing returned spans covering "
                            f"{parsed[0][0]}..{parsed[-1][1]} of {len(text)} characters "
                            f"from model {self.model_name!r} at {self.endpoint_url}"
                        )
                    for index, (start, end) in enumerate(parsed):
                        if end <= start:
                            raise RuntimeError(
                                "remote ColBERT windowing returned the empty span "
                                f"{start}..{end} at index {index} from model "
                                f"{self.model_name!r} at {self.endpoint_url}"
                            )
                        if index and parsed[index - 1][1] != start:
                            raise RuntimeError(
                                "remote ColBERT windowing returned spans that break "
                                f"at {parsed[index - 1][1]}..{start} between index "
                                f"{index - 1} and {index} from model "
                                f"{self.model_name!r} at {self.endpoint_url}"
                            )
                    spans.append(parsed)
                return spans

        wrapper = ColBERTRemoteWrapper(
            self.remote_url,
            self._resolved_headers,
            self.model_name,
        )
        return wrapper, None


class RemoteWhisperLoader(ModelLoader):
    """Remote Whisper ASR loader against a vLLM /v1/audio/transcriptions
    endpoint.

    The wrapper exposes ``.transcribe(audio_path, language=...)`` so it
    drops into AudioTranscriptionStrategy in place of an in-process
    faster-whisper model. ``config["voice_detection_url"]`` is the voice
    detector it asks about every chunk.
    """

    def __init__(
        self,
        model_name: str,
        config: Dict[str, Any],
        logger: Optional[logging.Logger] = None,
        *,
        _resolved_headers: Optional[Mapping[str, str]] = None,
    ):
        super().__init__(model_name, config, logger)
        self.remote_url = config.get("remote_inference_url")
        self.api_key = config.get("remote_inference_api_key")
        if not self.remote_url:
            raise ValueError("remote_inference_url required for remote Whisper loader")
        self.voice_detection_url = config.get("voice_detection_url")
        if not self.voice_detection_url:
            raise ValueError("voice_detection_url required for remote Whisper loader")
        self._resolved_headers = _resolved_headers or _resolved_inference_headers(
            self.remote_url, self.api_key
        )
        self._voice_headers = _resolved_inference_headers(
            self.voice_detection_url, None
        )

    def load_model(self) -> Tuple[Any, Any]:
        """Return a Whisper-compatible wrapper that calls the remote endpoint."""
        self.logger.info(
            f"Initialized vLLM ASR inference at {self.remote_url} "
            f"(model={self.model_name})"
        )

        class WhisperRemoteWrapper:
            def __init__(self, endpoint_url, headers, model_name, logger, detect_voice):
                self.endpoint_url = endpoint_url.rstrip("/")
                self.model_name = model_name
                self.logger = logger
                self.detect_voice = detect_voice
                self.session = inference_session()
                self.session.headers.update(headers)

            def _close(self) -> None:
                self.session.close()

            def transcribe(
                self, audio_path: str, language: Optional[str] = None, **kwargs
            ) -> Dict[str, Any]:
                """Transcribe an audio file via vLLM /v1/audio/transcriptions.

                Mirrors the OpenAI Whisper API contract: multipart upload
                with ``file``, ``model``, optional ``language``, a
                ``verbose_json`` request per chunk of at most 30 s the voice
                detector hears a voice in, and a ``json`` one unless the
                timed segments reach its end. Returns ``text``, ``language``,
                ``duration``, ``segments``, ``voice_chunks`` and ``dropped_chunks``;
                a clear-speech chunk whose text keeps coming back empty or as
                a repetition loop raises ``EmptyTranscriptError`` or
                ``GarbledTranscriptError``.
                """
                name = Path(audio_path).name

                def transcribe_chunk(chunk, chunk_language, timestamps, temperature):
                    data: Dict[str, Any] = {
                        "model": self.model_name,
                        "response_format": response_format(timestamps),
                        **sampling_fields(temperature),
                    }
                    if chunk_language:
                        data["language"] = chunk_language
                    resp = self.session.post(
                        f"{self.endpoint_url}/v1/audio/transcriptions",
                        files={"file": (name, chunk.wav(), "audio/wav")},
                        data=data,
                        timeout=600,
                    )
                    resp.raise_for_status()
                    return lenient_chunk_answer(resp.json(), chunk)

                transcript = transcribe_in_chunks(
                    decode_audio(Path(audio_path)),
                    transcribe_chunk,
                    self.detect_voice,
                    language=None if language in (None, "", "auto") else language,
                    source=str(audio_path),
                    logger=self.logger,
                )
                return {
                    "text": transcript["full_text"],
                    "language": transcript["language"],
                    "duration": transcript["duration"],
                    "segments": transcript["segments"],
                    "voice_chunks": transcript["voice_chunks"],
                    "dropped_chunks": transcript["dropped_chunks"],
                }

        wrapper = WhisperRemoteWrapper(
            self.remote_url,
            self._resolved_headers,
            self.model_name,
            self.logger,
            remote_voice_detector(self.voice_detection_url, self._voice_headers),
        )
        return wrapper, None


class RemoteClapClient:
    """HTTP client for the CLAP inference service.

    The runtime search path uses this for CLAP acoustic-text embeddings, and
    the audio embedding generator reuses the same client for its remote audio
    and text calls. The client keeps the request/response contract local to
    core so application code does not reimplement the transport details.
    """

    _VECTOR_DIM = 512

    def __init__(
        self,
        endpoint_url: str,
        api_key: Optional[str] = None,
        logger: Optional[logging.Logger] = None,
        *,
        _resolved_headers: Optional[Mapping[str, str]] = None,
    ) -> None:
        self._url = endpoint_url.rstrip("/")
        self._logger = logger or logging.getLogger(__name__)
        self._session = inference_session()
        if _resolved_headers is not None:
            if api_key is not None:
                raise ValueError("api_key and _resolved_headers are mutually exclusive")
            resolved_headers = _resolved_headers
        else:
            resolved_headers = _resolved_inference_headers(self._url, api_key)
        self._session.headers.update(resolved_headers)

    def _close(self) -> None:
        self._session.close()

    def _request_vector(self, path: str, payload: Dict[str, Any]) -> np.ndarray:
        url = f"{self._url}{path}"
        try:
            response = self._session.post(url, json=payload, timeout=600)
            response.raise_for_status()
        except requests.RequestException as exc:
            self._logger.error("Remote CLAP request failed (url=%s): %s", url, exc)
            raise RuntimeError(
                f"CLAP request to {url} failed: {type(exc).__name__}: {exc}"
            ) from exc

        try:
            data = response.json()
        except ValueError as exc:
            raise ValueError(
                f"Remote CLAP response from {url} must be a JSON object"
            ) from exc

        prefix = f"Remote CLAP response from {url}"
        if not isinstance(data, dict):
            raise ValueError(f"{prefix} must be a JSON object")
        if "vec" not in data:
            raise ValueError(f"{prefix} must contain 'vec'")

        vec = data["vec"]
        if not isinstance(vec, list):
            raise ValueError(f"{prefix} 'vec' must be a list")
        if len(vec) != self._VECTOR_DIM:
            raise ValueError(
                f"{prefix} 'vec' must contain exactly {self._VECTOR_DIM} floats, "
                f"got {len(vec)}"
            )
        for index, value in enumerate(vec):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(
                    f"{prefix} 'vec' item at index {index} must be a number"
                )

        return np.asarray(vec, dtype=np.float32)

    def generate_acoustic_embedding(
        self,
        audio_path: Optional[Path] = None,
        audio_array: Optional[np.ndarray] = None,
        sample_rate: int = 48000,
    ) -> np.ndarray:
        if audio_path is None and audio_array is None:
            raise ValueError("Must provide either audio_path or audio_array")

        import base64
        import io

        if audio_path is not None:
            raw = Path(audio_path).read_bytes()
        else:
            import soundfile as sf

            buf = io.BytesIO()
            sf.write(buf, audio_array, sample_rate, format="WAV")
            raw = buf.getvalue()

        return self._request_vector(
            "/embed/audio",
            {"audio_b64": base64.b64encode(raw).decode()},
        )

    def generate_acoustic_text_embedding(self, text: str) -> np.ndarray:
        return self._request_vector("/embed/text", {"text": text})


_REMOTE_ONLY_MESSAGE = (
    "ColQwen3/Tomoro models are remote-only — serve via vLLM and set "
    "inference_service_url (profile inference_services.embedding). They have "
    "no in-process loader."
)


def _is_colqwen3(model_name: str) -> bool:
    """True for ColQwen3/Tomoro models, which have no local loader path.

    Matches by model name (``colqwen3``/``tomoro``). These models are served
    by vLLM only.
    """
    name = model_name.lower()
    return "colqwen3" in name or "tomoro" in name


def is_remote_only_model(model_name: str) -> bool:
    """True when the model can only be served remotely (vLLM sidecar) —
    in-process loading raises. Public capability probe so callers can gate
    on the contract instead of matching the error message."""
    return _is_colqwen3(model_name)


def _raise_if_qwen3_vl(model_name: str, error: Exception) -> None:
    """Re-raise a local-load failure as the clear remote-only error when it is
    the ``qwen3_vl`` unsupported-architecture signature."""
    text = str(error).lower()
    if "qwen3_vl" in text or "qwen3_vl_text" in text:
        raise RuntimeError(_REMOTE_ONLY_MESSAGE) from error


# Processor revision pinned per Hub repository, so a later upload cannot change
# the tokenizer or image preprocessing the encoder uses.
COLPALI_PROCESSOR_REVISIONS = {
    "vidore/colsmol-500m": "1aa9325cba7ed2b3b9b97ede4d55026322504902",
}


class ColPaliModelLoader(ModelLoader):
    """Loader for ColPali models"""

    @retry_with_backoff(
        config=RetryConfig(
            max_attempts=3,
            initial_delay=2.0,
            exceptions=(Exception,),  # Retry on any exception during model loading
        )
    )
    def load_model(self) -> Tuple[Any, Any]:
        """Load ColPali model and processor with retry logic"""
        if _is_colqwen3(self.model_name):
            raise RuntimeError(_REMOTE_ONLY_MESSAGE)
        try:
            self.logger.info(f"Loading ColPali model: {self.model_name}")
            from colpali_engine.models import ColIdefics3, ColIdefics3Processor

            device = self.get_device()
            dtype = self.get_dtype()

            self.logger.info(f"Using device: {device}, dtype: {dtype}")

            # Load model — avoid device_map parameter which uses accelerate's
            # meta tensor dispatch and causes NotImplementedError on repeated
            # loads in the same process.
            model = ColIdefics3.from_pretrained(self.model_name, dtype=dtype)
            model.eval()  # PyTorch evaluation mode (no dropout/batchnorm)
            if device != "cpu":
                model = model.to(device)

            # Load processor
            processor = ColIdefics3Processor.from_pretrained(
                self.model_name,
                revision=COLPALI_PROCESSOR_REVISIONS.get(self.model_name),
            )

            self.model = model
            self.processor = processor

            self.logger.info("ColPali model loaded successfully")
            return model, processor

        except Exception as e:
            _raise_if_qwen3_vl(self.model_name, e)
            self.logger.error(f"Failed to load ColPali model: {e}")
            raise  # Re-raise for retry


class ColQwenModelLoader(ModelLoader):
    """Loader for ColQwen models"""

    @retry_with_backoff(
        config=RetryConfig(
            max_attempts=3,
            initial_delay=2.0,
            exceptions=(Exception,),  # Retry on any exception during model loading
        )
    )
    def load_model(self) -> Tuple[Any, Any]:
        """Load ColQwen model and processor with retry logic"""
        if _is_colqwen3(self.model_name):
            raise RuntimeError(_REMOTE_ONLY_MESSAGE)
        try:
            self.logger.info(f"Loading ColQwen model: {self.model_name}")

            # Determine model variant
            if "omni" in self.model_name.lower():
                from colpali_engine.models import (
                    ColQwen2_5Omni,
                    ColQwen2_5OmniProcessor,
                )

                model_class = ColQwen2_5Omni
                processor_class = ColQwen2_5OmniProcessor
            else:
                from colpali_engine.models import ColQwen2, ColQwen2Processor

                model_class = ColQwen2
                processor_class = ColQwen2Processor

            device = self.get_device()
            dtype = self.get_dtype()

            # Force CPU for ColQwen on Mac due to MPS memory limitations
            import platform

            if platform.system() == "Darwin" and "colqwen" in self.model_name.lower():
                device = "cpu"
                self.logger.info(
                    "Forcing CPU for ColQwen on Mac due to MPS memory limitations"
                )

            # Check for flash attention
            attn_implementation = None
            if device != "mps" and device != "cpu":
                try:
                    from transformers.utils import is_flash_attn_2_available

                    if is_flash_attn_2_available():
                        attn_implementation = "flash_attention_2"
                except (ImportError, AttributeError):
                    pass

            self.logger.info(
                f"Using device: {device}, dtype: {dtype}, attention: {attn_implementation}"
            )

            # Load model
            model = model_class.from_pretrained(
                self.model_name,
                dtype=dtype,
                device_map=device,
                attn_implementation=attn_implementation,
            ).eval()

            # Load processor
            # The Omni processor already handles audio, no need for custom processor
            processor = processor_class.from_pretrained(self.model_name)

            if "omni" in self.model_name.lower():
                self.logger.info("Using ColQwen2.5-Omni processor with audio support")

            self.model = model
            self.processor = processor

            self.logger.info("ColQwen model loaded successfully")
            return model, processor

        except Exception as e:
            _raise_if_qwen3_vl(self.model_name, e)
            self.logger.error(f"Failed to load ColQwen model: {e}")
            raise  # Re-raise for retry


class ColBERTModelLoader(ModelLoader):
    """Loader for ColBERT multi-vector models (e.g., lightonai/Reason-ModernColBERT).

    Uses PyLate internally for per-token embedding extraction with the model's
    built-in linear projection (768 → 128 dims).
    """

    @retry_with_backoff(
        config=RetryConfig(
            max_attempts=3,
            initial_delay=2.0,
            exceptions=(Exception,),
        )
    )
    def load_model(self) -> Tuple[Any, Any]:
        """Load ColBERT model via PyLate and return (model, None)."""
        try:
            self.logger.info(f"Loading ColBERT model: {self.model_name}")
            try:
                from pylate import models as pylate_models
            except ImportError as e:
                raise ImportError(
                    "Local ColBERT loading requires the optional 'pylate' "
                    "dependency (install the project's [test] extra). For "
                    "production, serve ColBERT via the PyLate service by setting "
                    "inference_services.embedding on the profile (routes to "
                    "RemoteColBERTLoader)."
                ) from e

            device = self.get_device()
            self.logger.info(f"Using device: {device}")

            model = pylate_models.ColBERT(self.model_name, device=device)

            self.model = model
            self.logger.info("ColBERT model loaded successfully")
            return model, None

        except Exception as e:
            self.logger.error(f"Failed to load ColBERT model: {e}")
            raise


class RemotePplxPageLoader(ModelLoader):
    """Remote loader for pplx-embed-v2-context on the ``pplx_page_embed``
    service. The profile's ``model_config.bands`` is how many horizontal
    bands each page image is embedded as."""

    def __init__(
        self,
        model_name: str,
        config: Dict[str, Any],
        logger: Optional[logging.Logger] = None,
        *,
        _resolved_headers: Optional[Mapping[str, str]] = None,
    ):
        super().__init__(model_name, config, logger)
        self.remote_url = config.get("remote_inference_url")
        if not self.remote_url:
            raise ValueError(
                "remote_inference_url required for remote pplx page loader"
            )
        bands = (config.get("model_config") or {}).get("bands")
        if isinstance(bands, bool) or bands not in PPLX_PAGE_BAND_COUNTS:
            raise ValueError(
                f"pplx_page model_config.bands must be one of "
                f"{PPLX_PAGE_BAND_COUNTS}, got {bands!r}"
            )
        self.bands = bands
        resolved_headers = _resolved_headers or _resolved_inference_headers(
            self.remote_url, config.get("remote_inference_api_key")
        )
        self.client = RemoteInferenceClient(
            self.remote_url,
            logger=self.logger,
            _resolved_headers=resolved_headers,
        )

    def load_model(self) -> Tuple[Any, Any]:
        """Return the remote page embedder."""
        self.logger.info(
            f"Initialized remote pplx page inference at {self.remote_url} "
            f"({self.bands} bands a page)"
        )
        return _PplxPageRemote(self.client, self.bands), None


class _PplxPageRemote:
    """A page image as one 8-bit vector per horizontal band, and a query as
    one 8-bit vector in the same space."""

    def __init__(self, client: RemoteInferenceClient, bands: int):
        self.client = client
        self.bands = bands
        self.endpoint_url = client.endpoint_url

    def embed_image(self, image_path: Path) -> np.ndarray:
        """The page's band vectors, top to bottom: int8, one row per band."""
        return self.client.embed_page_bands(
            image_path.read_bytes(),
            mimetypes.guess_type(image_path.name)[0] or "image/png",
            self.bands,
            timeout=SEGMENT_EMBED_TIMEOUT_S,
        )

    def encode_query(self, query: str) -> np.ndarray:
        """The query's vector as one int8 row. A single attempt."""
        vectors = self.client.embed_texts(
            [query],
            service=PPLX_PAGE_SERVICE,
            timeout=self.client.query_encode_timeout_s,
            retried=False,
        )
        return served_int8(vectors, f"{PPLX_PAGE_SERVICE} at {self.endpoint_url}")

    def _close(self) -> None:
        self.client._close()


class ModelLoaderFactory:
    """Factory for creating model loaders based on model_loader key from config."""

    LOADERS: Dict[str, type] = {
        "colpali": ColPaliModelLoader,
        "colqwen": ColQwenModelLoader,
        "colbert": ColBERTModelLoader,
    }

    REMOTE_LOADERS: Dict[str, type] = {
        "colpali": RemoteColPaliLoader,
        "colqwen": RemoteColPaliLoader,
        "embeddinggemma2": RemoteEmbeddingGemma2Loader,
        PPLX_EMBED_LOADER: RemotePplxEmbedLoader,
        PPLX_PAGE_LOADER: RemotePplxPageLoader,
        "colbert": RemoteColBERTLoader,
        "whisper": RemoteWhisperLoader,
    }

    @staticmethod
    def create_loader(
        model_name: str,
        config: Dict[str, Any],
        logger: Optional[logging.Logger] = None,
        *,
        _resolved_headers: Optional[Mapping[str, str]] = None,
    ) -> ModelLoader:
        """
        Create model loader based on config["model_loader"].

        Raises ValueError if model_loader is missing or unrecognized.
        If remote_inference_url is present, creates a remote loader.
        """
        loader_key = config.get("model_loader")
        if not loader_key:
            raise ValueError(
                f"Config must contain 'model_loader' to select model loader. "
                f"Got config keys: {sorted(config.keys())}. "
                f"Valid model_loaders: {sorted(ModelLoaderFactory.LOADERS.keys())}"
            )

        if config.get("remote_inference_url"):
            if logger:
                logger.info(
                    f"Using remote inference for {model_name} at {config['remote_inference_url']}"
                )
            remote_cls = ModelLoaderFactory.REMOTE_LOADERS.get(loader_key)
            if not remote_cls:
                raise ValueError(
                    f"No remote loader for model_loader={loader_key!r}. "
                    f"Available: {sorted(ModelLoaderFactory.REMOTE_LOADERS.keys())}"
                )
            resolved_headers = _resolved_headers or _resolved_inference_headers(
                config["remote_inference_url"],
                config.get("remote_inference_api_key"),
            )
            return remote_cls(
                model_name,
                config,
                logger,
                _resolved_headers=resolved_headers,
            )

        loader_cls = ModelLoaderFactory.LOADERS.get(loader_key)
        if not loader_cls:
            raise ValueError(
                f"Unknown model_loader={loader_key!r}. "
                f"Valid loaders: {sorted(ModelLoaderFactory.LOADERS.keys())}"
            )
        return loader_cls(model_name, config, logger)


# The model_loader values ingestion embeds with: the loaders
# EmbeddingGeneratorImpl dispatches to, each with a remote loader.
EMBEDDING_MODEL_LOADERS = frozenset(
    {
        "colbert",
        "colpali",
        "colqwen",
        "embeddinggemma2",
        PPLX_EMBED_LOADER,
        PPLX_PAGE_LOADER,
    }
)


# Global bounded LRU model cache to avoid reloading.
# Thread lock prevents concurrent from_pretrained calls which cause
# meta tensor corruption in accelerate's dispatch hooks.
_MODEL_CACHE_CAPACITY = 16
_GLINER_CACHE_CAPACITY = 16
_model_cache: OrderedDict[str, Tuple[Any, Any]] = OrderedDict()
_model_lock = threading.Lock()
# Weak entries live only while a load holds the lock, so distinct historical
# endpoint/credential keys cannot accumulate lock objects indefinitely.
_model_key_locks: weakref.WeakValueDictionary[str, threading.Lock] = (
    weakref.WeakValueDictionary()
)


def get_or_load_model(
    model_name: str,
    config: Dict[str, Any],
    logger: Optional[logging.Logger] = None,
    force_reload: bool = False,
) -> Tuple[Any, Any]:
    """
    Get model from cache or load it.

    Thread-safe: concurrent from_pretrained calls can corrupt PyTorch/accelerate
    global state (meta tensor dispatch hooks). The lock serializes model loads.
    """
    cache_key = model_name
    resolved_headers: Optional[Mapping[str, str]] = None
    if config.get("remote_inference_url"):
        resolved_headers = _resolved_inference_headers(
            config["remote_inference_url"],
            config.get("remote_inference_api_key"),
        )
        authorization = resolved_headers.get("Authorization", "")
        credential_fingerprint = hashlib.sha256(authorization.encode()).hexdigest()
        cache_key = (
            f"{model_name}@{config['remote_inference_url']}|{credential_fingerprint}"
        )
    # Profiles sharing a model and service still differ in what they send.
    if config.get("modalities"):
        cache_key += f"|{','.join(sorted(config['modalities']))}"
    if config.get("model_loader") == PPLX_PAGE_LOADER:
        cache_key += f"|bands={(config.get('model_config') or {}).get('bands')}"

    def _cached_entry():
        """Return the valid cached pair, evicting invalid entries. Caller
        must hold ``_model_lock``."""
        if force_reload or cache_key not in _model_cache:
            return None
        cached_model, cached_processor = _model_cache[cache_key]
        try:
            if hasattr(cached_model, "parameters"):
                param = next(cached_model.parameters(), None)
                if param is not None and param.device.type == "meta":
                    if logger:
                        logger.warning(
                            f"Cached model {cache_key} has meta tensors, reloading"
                        )
                    del _model_cache[cache_key]
                    return None
            if logger:
                logger.info(f"Using cached model: {cache_key}")
            _model_cache.move_to_end(cache_key)
            return cached_model, cached_processor
        except (StopIteration, RuntimeError):
            if logger:
                logger.warning(f"Cached model {cache_key} invalid, reloading")
            del _model_cache[cache_key]
            return None

    # Two-level locking: the global lock only guards the cache dict and the
    # per-key lock registry; the (minutes-long) load itself runs under a
    # per-key lock so a cold load of one model does not block cache hits
    # and loads of every other model.
    with _model_lock:
        cached = _cached_entry()
        if cached is not None:
            return cached
        key_lock = _model_key_locks.setdefault(cache_key, threading.Lock())

    with key_lock:
        with _model_lock:
            cached = _cached_entry()
            if cached is not None:
                return cached

        # Load outside the global lock — only same-key callers wait here.
        loader = ModelLoaderFactory.create_loader(
            model_name,
            config,
            logger,
            _resolved_headers=resolved_headers,
        )
        model, processor = loader.load_model()

        with _model_lock:
            _store_bounded_cache(
                _model_cache,
                cache_key,
                (model, processor),
                capacity=_MODEL_CACHE_CAPACITY,
                label="model cache",
            )
        return model, processor


# Module-level GLiNER cache. Local models share by model/device; remote clients
# additionally include endpoint and a one-way credential fingerprint.
_gliner_cache: OrderedDict[Tuple[str, str, str, str], Any] = OrderedDict()


GLINER_REQUEST_TIMEOUT_S = 240.0

# The minimum score an extracted entity needs. Every entity-extraction caller
# that sets no threshold of its own uses this one value, whether it reaches
# GLiNER in-process or through the inference service; the service's own
# request default (cogniverse_cli/modal_inference/servers/gliner.py) is the
# same 0.4.
GLINER_ENTITY_THRESHOLD = 0.4
"""Per-request budget for the GLiNER inference service.

The first request per (service, model) cold-loads HF weights: measured
~30-60s for medium and ~90s for large on CPU, so the budget covers a cold
start rather than a warm call.
"""


class RemoteGlinerClient:
    """HTTP client for the GLiNER inference service.

    Exposes the same ``predict_entities(text, labels, threshold=...)``
    surface the in-process ``GLiNER`` class does so GatewayAgent can
    treat local + remote loaders interchangeably.
    """

    _ENTITY_FIELDS = ("text", "label", "score", "start", "end")

    def __init__(
        self,
        url: str,
        model_name: str,
        api_key: Optional[str] = None,
        logger: Optional[logging.Logger] = None,
        *,
        timeout: float = GLINER_REQUEST_TIMEOUT_S,
        _resolved_headers: Optional[Mapping[str, str]] = None,
    ) -> None:
        self._url = url.rstrip("/")
        self._model_name = model_name
        self._timeout = timeout
        self._logger = logger or logging.getLogger(__name__)
        self._session = inference_session()
        if _resolved_headers is not None:
            if api_key is not None:
                raise ValueError("api_key and _resolved_headers are mutually exclusive")
            resolved_headers = _resolved_headers
        else:
            resolved_headers = _resolved_inference_headers(self._url, api_key)
        self._session.headers.update(resolved_headers)

    def _close(self) -> None:
        self._session.close()

    def _validated_entities(self, data: Any) -> List[Dict[str, Any]]:
        endpoint = f"{self._url}/predict_entities"
        prefix = f"Remote GLiNER response from {endpoint}"
        if not isinstance(data, dict):
            raise ValueError(f"{prefix} must be a JSON object")
        if "entities" not in data:
            raise ValueError(f"{prefix} must contain 'entities'")

        entities = data["entities"]
        if not isinstance(entities, list):
            raise ValueError(f"{prefix} 'entities' must be a list")

        expected_fields = set(self._ENTITY_FIELDS)
        for index, entity in enumerate(entities):
            item_prefix = f"{prefix} entity at index {index}"
            if not isinstance(entity, dict):
                raise ValueError(f"{item_prefix} must be an object")
            if set(entity) != expected_fields:
                raise ValueError(
                    f"{item_prefix} must have exactly fields "
                    f"{list(self._ENTITY_FIELDS)}"
                )
            for field in ("text", "label"):
                if not isinstance(entity[field], str):
                    raise ValueError(f"{item_prefix} field '{field}' must be a string")
            if isinstance(entity["score"], bool) or not isinstance(
                entity["score"], (int, float)
            ):
                raise ValueError(f"{item_prefix} field 'score' must be a number")
            for field in ("start", "end"):
                value = entity[field]
                if value is not None and (
                    isinstance(value, bool) or not isinstance(value, int)
                ):
                    raise ValueError(
                        f"{item_prefix} field '{field}' must be an integer or null"
                    )

        return entities

    def predict_entities(
        self, text: str, labels: List[str], threshold: float = GLINER_ENTITY_THRESHOLD
    ) -> List[Dict[str, Any]]:
        payload = {
            "text": text,
            "labels": labels,
            "threshold": threshold,
            "model": self._model_name,
        }
        try:
            resp = self._session.post(
                f"{self._url}/predict_entities",
                json=payload,
                timeout=self._timeout,
            )
            resp.raise_for_status()
            data = resp.json()
        except Exception as exc:
            # An inference service outage (down / 5xx / timeout / connection
            # reset) is NOT a genuine "no entities" result. Swallowing it to []
            # made the gateway's entity_extraction_failed branch unreachable on
            # the remote path, so an outage read as a low-confidence route. Raise
            # so the caller can flag the routing decision as service-degraded; a
            # real HTTP-200 with an empty entity list still returns [].
            self._logger.error(
                "Remote GLiNER prediction failed (url=%s): %s", self._url, exc
            )
            raise
        return self._validated_entities(data)


GLICLASS_REQUEST_TIMEOUT_S = 30.0
# The sidecar's CLASSIFY_MAX_QUERIES: it refuses a longer request.
GLICLASS_MAX_QUERIES_PER_REQUEST = 16
# The sidecar's CLASSIFY_MAX_CHARS: it refuses a request whose texts hold more.
GLICLASS_MAX_CHARS_PER_REQUEST = 4000
"""Per-request budget for the GLiClass router service. A warm request scores
in about 0.4 s on 8 CPU threads (measured on the host for one query); the
first request naming an adapter also fetches the adapter and loads it."""


class GliclassAdapterUnavailable(RuntimeError):
    """The router service could not fetch or load the adapter a request named."""

    def __init__(self, adapter_id: str, adapter_uri: str, reason: str) -> None:
        super().__init__(f"router adapter {adapter_id} ({adapter_uri}): {reason}")
        self.adapter_id = adapter_id
        self.adapter_uri = adapter_uri
        self.reason = reason


class GliclassQuestion(NamedTuple):
    """One question the router service answers about a request's texts:
    the instruction, each label's criterion and the adapter ``(adapter_id,
    adapter_uri)`` that scores it; None scores with the base model.
    ``texts``, when given, are what this question is asked about in place of
    the request's texts, one for each of them."""

    instruction: str
    labels: Mapping[str, str]
    adapter: Optional[Tuple[str, str]] = None
    texts: Optional[Sequence[str]] = None


def _gliclass_requests(columns: Sequence[Sequence[str]]) -> List[range]:
    """The positions of equally long ``columns`` of texts (the request's and
    each question's own) in order, split into the requests the router service
    takes: at most ``GLICLASS_MAX_QUERIES_PER_REQUEST`` positions, holding at
    most ``GLICLASS_MAX_CHARS_PER_REQUEST`` characters in every column."""
    starts: List[int] = []
    held = [0] * len(columns)
    for position in range(len(columns[0])):
        sizes = [len(column[position]) for column in columns]
        if (
            not starts
            or position - starts[-1] == GLICLASS_MAX_QUERIES_PER_REQUEST
            or any(
                have + size > GLICLASS_MAX_CHARS_PER_REQUEST
                for have, size in zip(held, sizes)
            )
        ):
            starts.append(position)
            held = [0] * len(columns)
        held = [have + size for have, size in zip(held, sizes)]
    return [
        range(start, end) for start, end in zip(starts, [*starts[1:], len(columns[0])])
    ]


class RemoteGliclassClient:
    """HTTP client for the GLiClass router service.

    Texts are sent exactly as given (the router prefixes its own queries);
    an answer holds, per text, each label's probability in label order.
    """

    def __init__(
        self,
        url: str,
        model_name: str,
        api_key: Optional[str] = None,
        logger: Optional[logging.Logger] = None,
        *,
        timeout: float = GLICLASS_REQUEST_TIMEOUT_S,
    ) -> None:
        self._url = url.rstrip("/")
        self._model_name = model_name
        self._timeout = timeout
        self._logger = logger or logging.getLogger(__name__)
        self._session = inference_session()
        self._session.headers.update(_resolved_inference_headers(self._url, api_key))

    def _close(self) -> None:
        self._session.close()

    def classify(
        self,
        texts: Sequence[str],
        instruction: str,
        labels: Mapping[str, str],
        adapter: Optional[Tuple[str, str]] = None,
    ) -> List[Dict[str, float]]:
        """The answer to one question; see ``classify_questions``."""
        (answer,) = self.classify_questions(
            texts, [GliclassQuestion(instruction, labels, adapter)]
        )
        return answer

    def classify_questions(
        self, texts: Sequence[str], questions: Sequence[GliclassQuestion]
    ) -> List[List[Dict[str, float]]]:
        """Each question's answer about ``texts`` (about its own ``texts``
        when it carries them), in question order; a request carries every
        question. Texts go in order, in requests of at most
        ``GLICLASS_MAX_QUERIES_PER_REQUEST`` texts holding at most
        ``GLICLASS_MAX_CHARS_PER_REQUEST`` characters, of the request's and
        of each question's own; a longer text goes alone and the service
        refuses it. Raises ``ValueError`` for a question whose own texts are
        not one for each of ``texts``, ``GliclassAdapterUnavailable`` when
        the service cannot load an adapter, and the transport error on an
        outage or a refusal."""
        texts = list(texts)
        questions = list(questions)
        for position, question in enumerate(questions):
            if question.texts is not None and len(question.texts) != len(texts):
                raise ValueError(
                    f"Question {position} holds {len(question.texts)} texts, "
                    f"not the request's {len(texts)}"
                )
        answers: List[List[Dict[str, float]]] = [[] for _ in questions]
        if not texts:
            return answers
        own = [question.texts for question in questions if question.texts is not None]
        for positions in _gliclass_requests([texts, *own]):
            chunk = self._classify_chunk(
                [texts[position] for position in positions],
                [
                    question
                    if question.texts is None
                    else question._replace(
                        texts=[question.texts[position] for position in positions]
                    )
                    for question in questions
                ],
            )
            for answer, predictions in zip(answers, chunk):
                answer.extend(predictions)
        return answers

    def _classify_chunk(
        self, texts: List[str], questions: List[GliclassQuestion]
    ) -> List[List[Dict[str, float]]]:
        endpoint = f"{self._url}/classify"
        payload = {
            "queries": texts,
            "questions": [
                {
                    "instruction": question.instruction,
                    "labels": dict(question.labels),
                    "adapter": (
                        {"id": question.adapter[0], "uri": question.adapter[1]}
                        if question.adapter
                        else None
                    ),
                    **(
                        {}
                        if question.texts is None
                        else {"queries": list(question.texts)}
                    ),
                }
                for question in questions
            ],
            "model": self._model_name,
        }
        try:
            resp = self._session.post(endpoint, json=payload, timeout=self._timeout)
            if resp.status_code == 424:
                body = resp.json()
                raise GliclassAdapterUnavailable(
                    body["adapter_id"], body["adapter_uri"], body["reason"]
                )
            resp.raise_for_status()
            data = resp.json()
        except GliclassAdapterUnavailable:
            raise
        except Exception as exc:
            self._logger.error(
                "Remote GLiClass classify failed (url=%s): %s", self._url, exc
            )
            raise
        return self._validated(data, len(texts), questions)

    def _validated(
        self, data: Any, count: int, questions: List[GliclassQuestion]
    ) -> List[List[Dict[str, float]]]:
        prefix = f"Remote GLiClass response from {self._url}/classify"
        if not isinstance(data, dict):
            raise ValueError(f"{prefix} must be a JSON object")
        if data.get("model") != self._model_name:
            raise ValueError(
                f"{prefix} names model {data.get('model')!r}, not {self._model_name!r}"
            )
        answers = data.get("answers")
        if not isinstance(answers, list) or len(answers) != len(questions):
            raise ValueError(
                f"{prefix} must hold one answer per question ({len(questions)})"
            )
        validated = []
        for position, (answer, question) in enumerate(zip(answers, questions)):
            where = f"{prefix} answer {position}"
            if not isinstance(answer, dict):
                raise ValueError(f"{where} must be a JSON object")
            expected_adapter = question.adapter[0] if question.adapter else None
            if answer.get("adapter_id") != expected_adapter:
                raise ValueError(
                    f"{where} names adapter {answer.get('adapter_id')!r}, "
                    f"not {expected_adapter!r}"
                )
            predictions = answer.get("predictions")
            if not isinstance(predictions, list) or len(predictions) != count:
                raise ValueError(f"{where} must hold one prediction per text ({count})")
            labels = list(question.labels)
            for index, prediction in enumerate(predictions):
                if not isinstance(prediction, dict) or list(prediction) != labels:
                    raise ValueError(
                        f"{where} prediction {index} must have exactly the "
                        f"labels {labels}"
                    )
                for label, value in prediction.items():
                    if isinstance(value, bool) or not isinstance(value, (int, float)):
                        raise ValueError(
                            f"{where} prediction {index} label {label!r} must "
                            "be a number"
                        )
            validated.append(predictions)
        return validated


def get_or_load_gliner(
    model_name: str,
    logger: Optional[logging.Logger] = None,
    inference_url: Optional[str] = None,
    device: Optional[str] = None,
    api_key: Optional[str] = None,
) -> Any:
    """Return a cached GLiNER instance, loading once per model name.

    When ``inference_url`` is provided, return a ``RemoteGlinerClient``
    that POSTs to the GLiNER inference service implemented by
    ``cogniverse_cli.modal_inference.servers.gliner``. Modal URLs obtain their
    bearer credential from ``COGNIVERSE_INFERENCE_API_KEY``; ``api_key``
    authenticates non-Modal endpoints. The credential participates in cache
    isolation only through a one-way fingerprint. Local mode loads via
    ``gliner.GLiNER.from_pretrained`` and requires the heavy torch stack the
    runtime image normally omits.

    ``device`` moves a locally-loaded model onto the given torch device
    (e.g. ``"cuda"``); ``"cpu"`` / None leaves it where from_pretrained put
    it. Ignored for the remote client (the inference service owns its device).

    Local load and device-placement failures raise ``RuntimeError`` with the
    exact model and requested device rather than returning an unusable model.
    """
    if api_key is not None and not inference_url:
        raise ValueError("api_key requires inference_url")
    authorization = ""
    resolved_headers: Optional[Mapping[str, str]] = None
    if inference_url:
        resolved_headers = _resolved_inference_headers(inference_url, api_key)
        authorization = resolved_headers.get("Authorization", "")
    credential_fingerprint = hashlib.sha256(authorization.encode()).hexdigest()
    cache_key = (
        model_name,
        inference_url or "_local_",
        device or "default",
        credential_fingerprint,
    )
    with _model_lock:
        cached = _gliner_cache.get(cache_key)
        if cached is not None:
            _gliner_cache.move_to_end(cache_key)
            if logger:
                logger.info(
                    f"Using cached GLiNER model: {model_name} "
                    f"({'remote' if inference_url else 'local'})"
                )
            return cached
        if inference_url:
            instance = RemoteGlinerClient(
                inference_url,
                model_name,
                logger=logger,
                _resolved_headers=resolved_headers,
            )
            _store_bounded_cache(
                _gliner_cache,
                cache_key,
                instance,
                capacity=_GLINER_CACHE_CAPACITY,
                label="GLiNER cache",
            )
            if logger:
                logger.info(
                    f"Initialised remote GLiNER client: {model_name} "
                    f"via {inference_url}"
                )
            return instance
        try:
            from gliner import GLiNER

            if logger:
                logger.info(f"Loading GLiNER model: {model_name}")
            instance = GLiNER.from_pretrained(model_name)
            if instance is None:
                raise RuntimeError("GLiNER.from_pretrained returned no model")
        except Exception as exc:
            raise RuntimeError(
                f"Failed to load local GLiNER model '{model_name}': {exc}"
            ) from exc

        if device and device.lower() != "cpu":
            try:
                moved_instance = instance.to(device)
                if moved_instance is None:
                    raise RuntimeError("model.to returned no model")
                instance = moved_instance
            except Exception as exc:
                raise RuntimeError(
                    f"Failed to move local GLiNER model '{model_name}' to device "
                    f"'{device}': {exc}"
                ) from exc
        _store_bounded_cache(
            _gliner_cache,
            cache_key,
            instance,
            capacity=_GLINER_CACHE_CAPACITY,
            label="GLiNER cache",
        )
        if logger:
            logger.info(f"GLiNER loaded: {model_name}")
        return instance
