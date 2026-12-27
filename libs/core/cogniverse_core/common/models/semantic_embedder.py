"""Semantic text embedder backed by a remote OpenAI-compatible embedder.

`get_semantic_embedder()` delegates to an OpenAI-compatible `/v1/embeddings`
endpoint: the caller's URL, else the default the entrypoint configured from
``COGNIVERSE_SEMANTIC_EMBED_URL`` or the ``INFERENCE_SERVICE_URLS`` entry of the
service that serves ``embedding_model``.
Inference runs out of process; the caller only holds a lightweight HTTP
wrapper. With no URL it raises ``SemanticEmbedderNotConfiguredError``; no
model is loaded in-process.

Instances are cached module-level so concurrent agents share one
embedder per (backend, model) pair, mirroring `get_or_load_model`
and `get_or_load_gliner` elsewhere in this package.
"""

from __future__ import annotations

import hashlib
import logging
import threading
from collections import OrderedDict
from typing import List, Mapping, Optional, Sequence, Union

import numpy as np

from cogniverse_core.common.models.model_loaders import (
    QUERY_ENCODE_TIMEOUT_S,
    inference_session,
)
from cogniverse_foundation.config.inference_auth import inference_headers
from cogniverse_foundation.config.text_embedding import (
    DEFAULT_TEXT_EMBEDDING_MODEL,
    NO_PROMPTS,
    TEXT_PROMPTS,
)

logger = logging.getLogger(__name__)

TextsT = Union[str, List[str]]


_CONFIGURED_REMOTE_URL: Optional[str] = None
_CONFIGURED_MODEL_NAME: Optional[str] = None

_DENSEON_MODEL_NAME = "lightonai/DenseOn"

# Taken off each proportional cut of a text past the served window, so the cut
# converges even where the kept part is denser in tokens than the whole.
_WINDOW_CUT_SHARE = 0.98

_DENSEON_TOKENIZER = None
_DENSEON_TOKENIZER_LOCK = threading.Lock()


def _load_denseon_tokenizer():
    """Resolve the cached DenseOn tokenizer without any network access."""
    global _DENSEON_TOKENIZER

    if _DENSEON_TOKENIZER is not None:
        return _DENSEON_TOKENIZER

    with _DENSEON_TOKENIZER_LOCK:
        if _DENSEON_TOKENIZER is not None:
            return _DENSEON_TOKENIZER

        from huggingface_hub import snapshot_download
        from transformers import AutoTokenizer

        from cogniverse_foundation.inference_specs import get_inference_service_spec

        spec = get_inference_service_spec("denseon")
        snapshot_path = snapshot_download(
            spec.model_id,
            revision=spec.model_revision,
            local_files_only=True,
        )
        tokenizer = AutoTokenizer.from_pretrained(snapshot_path, local_files_only=True)
        model_max_length = getattr(tokenizer, "model_max_length", None)
        if not isinstance(model_max_length, int) or model_max_length <= 0:
            raise RuntimeError(
                "DenseOn tokenizer must expose a positive model_max_length"
            )
        _DENSEON_TOKENIZER = tokenizer
        return tokenizer


def _denseon_token_count(tokenizer, text: str) -> int:
    return len(tokenizer(text, add_special_tokens=True, truncation=False).input_ids)


def _truncate_denseon_input(
    text: str,
) -> tuple[str, tuple[int, int, int, int, int] | None]:
    tokenizer = _load_denseon_tokenizer()
    limit = tokenizer.model_max_length
    original_tokens = _denseon_token_count(tokenizer, text)
    if original_tokens <= limit:
        return text, None

    lo = 0
    hi = len(text)
    best = 0
    while lo <= hi:
        mid = (lo + hi) // 2
        candidate = text[:mid]
        candidate_tokens = _denseon_token_count(tokenizer, candidate)
        if candidate_tokens <= limit:
            best = mid
            lo = mid + 1
        else:
            hi = mid - 1

    truncated = text[:best]
    truncated_tokens = _denseon_token_count(tokenizer, truncated)
    return truncated, (
        len(text),
        original_tokens,
        len(truncated),
        truncated_tokens,
        limit,
    )


def _is_input_overflow_response(response) -> bool:
    if response.status_code != 400:
        return False
    try:
        payload = response.json()
    except ValueError:
        return False
    if not isinstance(payload, dict):
        return False
    error = payload.get("error")
    if not isinstance(error, dict):
        return False
    return error.get("param") == "input_tokens" and error.get("code") == 400


def _canonical_bearer_headers(
    headers: Optional[Mapping[str, str]],
) -> dict[str, str]:
    if not headers:
        return {}
    if set(headers) != {"Authorization"}:
        raise ValueError("headers must contain only Authorization")
    authorization = headers["Authorization"]
    scheme, separator, token = authorization.partition(" ")
    if scheme != "Bearer" or not separator or not token or token != token.strip():
        raise ValueError("headers Authorization must be a canonical bearer value")
    return {"Authorization": authorization}


def _resolved_inference_headers(
    base_url: str,
    headers: Optional[Mapping[str, str]],
) -> Mapping[str, str]:
    configured_headers = inference_headers(base_url)
    explicit_headers = _canonical_bearer_headers(headers)
    if configured_headers and explicit_headers:
        raise ValueError("headers must not be supplied for a Modal endpoint")
    return configured_headers or explicit_headers


def configure_semantic_embedder_defaults(
    *, remote_url: Optional[str], model_name: Optional[str]
) -> None:
    """Set the runtime defaults the factory uses when args are omitted."""
    global _CONFIGURED_REMOTE_URL, _CONFIGURED_MODEL_NAME
    _CONFIGURED_REMOTE_URL = remote_url
    _CONFIGURED_MODEL_NAME = model_name


class SemanticEmbedder:
    """Common interface mirroring SentenceTransformer's ``encode``.

    - Input may be a single ``str`` or a ``list[str]``.
    - Returns shape ``(D,)`` for a single string, ``(N, D)`` for a list.
    - ``normalize_embeddings`` and ``convert_to_numpy`` are accepted for
      call-site compatibility; backends always return ``np.ndarray``.
    """

    def encode(
        self, texts: TextsT, is_query: bool = False, **kwargs
    ) -> np.ndarray:  # pragma: no cover
        raise NotImplementedError

    def _close(self) -> None:
        """Release resources owned by the embedder."""


def _to_list(texts: TextsT) -> tuple[List[str], bool]:
    """Normalize to list + remember whether caller passed a single string."""
    if isinstance(texts, str):
        return [texts], True
    return list(texts), False


def _l2_normalize(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=-1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return (vectors / norms).astype(np.float32, copy=False)


class RemoteOpenAIEmbedder(SemanticEmbedder):
    """HTTP client targeting an OpenAI-compatible ``/v1/embeddings`` endpoint.

    Works against any server that speaks the OpenAI embeddings API shape:
    vLLM (continuous batching, parallel requests), OAI-compat embedding servers,
    text-embeddings-inference, Infinity. Those servers apply neither the
    model's prompts nor normalization, so both happen here (``TEXT_PROMPTS``).
    """

    def __init__(
        self,
        base_url: str,
        model: str,
        timeout: float = 60.0,
        headers: Optional[Mapping[str, str]] = None,
        *,
        _resolved_headers: Optional[Mapping[str, str]] = None,
    ):

        self._base_url = base_url.rstrip("/")
        self._model = model
        self._timeout = timeout
        self._prompts = TEXT_PROMPTS.get(model, NO_PROMPTS)
        if _resolved_headers is not None:
            if headers is not None:
                raise ValueError("headers and _resolved_headers are mutually exclusive")
            self._headers = _resolved_headers
        else:
            self._headers = _resolved_inference_headers(self._base_url, headers)
        self._session = inference_session()
        logger.info(
            "Remote semantic embedder: %s via %s (model=%s)",
            self.__class__.__name__,
            self._base_url,
            self._model,
        )

    def _close(self) -> None:
        self._session.close()

    def _post(self, path: str, body: dict, *, timeout: float):
        import requests

        url = f"{self._base_url}{path}"
        try:
            return self._session.post(
                url,
                json={"model": self._model, **body},
                headers=self._headers or None,
                timeout=timeout,
            )
        except requests.Timeout as exc:
            raise type(exc)(
                f"{self._model} request to {url} timed out after "
                f"{timeout} seconds: {exc}"
            ) from exc
        except requests.ConnectionError as exc:
            raise requests.ConnectionError(
                f"{self._model} request to {url} failed: {exc}"
            ) from exc

    def _post_embeddings(self, inputs: list[str], *, timeout: float):
        return self._post("/v1/embeddings", {"input": inputs}, timeout=timeout)

    def _served_tokens(self, text: str, *, timeout: float) -> tuple[int, int]:
        """The tokens the server counts in ``text``, and its window."""
        response = self._post("/tokenize", {"prompt": text}, timeout=timeout)
        response.raise_for_status()
        payload = response.json()
        return int(payload["count"]), int(payload["max_model_len"])

    def _cut_to_window(self, text: str, *, timeout: float) -> str:
        """``text`` cut at its end until the server's window holds it."""
        tokens, window = self._served_tokens(text, timeout=timeout)
        if tokens <= window:
            return text
        kept, kept_tokens = text, tokens
        while kept_tokens > window:
            kept = kept[: int(len(kept) * window / kept_tokens * _WINDOW_CUT_SHARE)]
            kept_tokens, _ = self._served_tokens(kept, timeout=timeout)
        logger.warning(
            "%s input cut from %d chars (%d tokens) to %d chars (%d tokens) for its "
            "%d-token window",
            self._model,
            len(text),
            tokens,
            len(kept),
            kept_tokens,
            window,
        )
        return kept

    def encode(
        self,
        texts: TextsT,
        is_query: bool = False,
        convert_to_numpy: bool = True,
        normalize_embeddings: bool = True,
        titles: Union[str, None, Sequence[Optional[str]]] = None,
        **kwargs,
    ) -> np.ndarray:
        # convert_to_numpy / normalize_embeddings are accepted for
        # SentenceTransformer call-site compatibility; this backend always
        # returns a normalized np.ndarray, so they are no-ops. Anything else
        # would be silently dropped here, so reject it loudly.
        if kwargs:
            raise TypeError(
                "RemoteOpenAIEmbedder.encode() got unexpected keyword "
                f"arguments: {sorted(kwargs)}"
            )
        items, single = _to_list(texts)
        if not items:
            return np.zeros((0, 0), dtype=np.float32)

        if is_query:
            prefixed = [f"{self._prompts.query}{text}" for text in items]
        else:
            named = [titles] * len(items) if single or titles is None else titles
            prefixed = [
                f"{self._prompts.document_prompt(title)}{text}"
                for title, text in zip(named, items, strict=True)
            ]
        url = f"{self._base_url}/v1/embeddings"

        # A query is one short string on the search hot path and shares the
        # ceiling every other query encoder uses; a document batch keeps the
        # instance budget.
        timeout = QUERY_ENCODE_TIMEOUT_S if is_query else self._timeout
        resp = self._post_embeddings(prefixed, timeout=timeout)
        if _is_input_overflow_response(resp) and self._model != _DENSEON_MODEL_NAME:
            resp = self._post_embeddings(
                [self._cut_to_window(text, timeout=timeout) for text in prefixed],
                timeout=timeout,
            )
        elif _is_input_overflow_response(resp):
            truncated_inputs: list[str] = []
            truncation_logs: list[tuple[int, int, int, int, int]] = []
            for text in prefixed:
                truncated_text, log_data = _truncate_denseon_input(text)
                truncated_inputs.append(truncated_text)
                if log_data is not None:
                    truncation_logs.append(log_data)
            for (
                original_chars,
                original_tokens,
                truncated_chars,
                truncated_tokens,
                limit,
            ) in truncation_logs:
                logger.warning(
                    "DenseOn input truncated from %d chars (%d tokens) to %d chars (%d tokens) for %d-token window",
                    original_chars,
                    original_tokens,
                    truncated_chars,
                    truncated_tokens,
                    limit,
                )
            resp = self._post_embeddings(truncated_inputs, timeout=timeout)
        resp.raise_for_status()
        payload = resp.json()

        response_context = f"{self._model} response from {url}"
        if not isinstance(payload, dict):
            raise RuntimeError(f"{response_context}: expected a JSON object")
        rows = payload.get("data")
        if rows is None or rows == []:
            raise RuntimeError(
                f"{response_context}: /v1/embeddings returned no embeddings; "
                f"response={payload!r}"
            )
        if not isinstance(rows, list):
            raise RuntimeError(f"{response_context}: data must be a list")
        if len(rows) != len(items):
            raise RuntimeError(
                f"{response_context}: expected {len(items)} rows, got {len(rows)}"
            )

        indexed_vectors: list[tuple[int, list[float]]] = []
        for position, row in enumerate(rows):
            if not isinstance(row, dict):
                raise RuntimeError(
                    f"{response_context}: row {position} must be a JSON object"
                )
            index = row.get("index")
            if not isinstance(index, int) or isinstance(index, bool):
                raise RuntimeError(
                    f"{response_context}: row {position} index must be an integer"
                )
            embedding = row.get("embedding")
            if not isinstance(embedding, list) or not embedding:
                raise RuntimeError(
                    f"{response_context}: every embedding must have the same "
                    "non-zero dimension"
                )
            indexed_vectors.append((index, embedding))

        expected_indices = list(range(len(items)))
        actual_indices = sorted(index for index, _ in indexed_vectors)
        if actual_indices != expected_indices:
            raise RuntimeError(
                f"{response_context}: indices must be exactly {expected_indices}; "
                f"got {actual_indices}"
            )
        dimensions = {len(vector) for _, vector in indexed_vectors}
        if len(dimensions) != 1:
            raise RuntimeError(
                f"{response_context}: every embedding must have the same "
                "non-zero dimension"
            )
        indexed_vectors.sort(key=lambda item: item[0])
        try:
            arr = np.asarray(
                [vector for _, vector in indexed_vectors],
                dtype=np.float32,
            )
        except (TypeError, ValueError) as exc:
            raise RuntimeError(
                f"{response_context}: embeddings must contain numeric values"
            ) from exc
        if not np.isfinite(arr).all():
            raise RuntimeError(f"{response_context}: embeddings must be finite")
        if np.any(np.linalg.norm(arr, axis=1) == 0):
            raise RuntimeError(
                f"{response_context}: embeddings must have non-zero norm"
            )

        # Idempotent on the unit vectors a normalizing server returns.
        arr = _l2_normalize(arr)

        if single:
            return arr[0]
        return arr


_CACHE_CAPACITY = 16
_cache: OrderedDict[str, SemanticEmbedder] = OrderedDict()
_lock = threading.Lock()


def _close_embedder(embedder: SemanticEmbedder) -> None:
    embedder._close()


def _store_cached_embedder(key: str, embedder: SemanticEmbedder) -> None:
    displaced_key: Optional[str] = None
    displaced: Optional[SemanticEmbedder] = None
    restore_as_lru = False
    if key in _cache:
        displaced_key = key
        displaced = _cache.pop(key)
    elif len(_cache) >= _CACHE_CAPACITY:
        displaced_key, displaced = _cache.popitem(last=False)
        restore_as_lru = True

    if displaced is not None:
        try:
            _close_embedder(displaced)
        except Exception as exc:
            _cache[displaced_key] = displaced
            if restore_as_lru:
                _cache.move_to_end(displaced_key, last=False)
            replacement_error = None
            try:
                _close_embedder(embedder)
            except Exception as cleanup_exc:
                replacement_error = cleanup_exc
            detail = (
                "semantic embedder cache eviction failed to close "
                f"{displaced_key!r}: {exc}"
            )
            if replacement_error is not None:
                detail += f"; replacement cleanup failed: {replacement_error}"
            raise RuntimeError(detail) from exc

    _cache[key] = embedder
    _cache.move_to_end(key)


class SemanticEmbedderNotConfiguredError(RuntimeError):
    """No semantic embedder URL was given or configured for this process."""


def get_semantic_embedder(
    model_name: Optional[str] = None,
    remote_url: Optional[str] = None,
    headers: Optional[Mapping[str, str]] = None,
) -> SemanticEmbedder:
    """Return a cached remote semantic embedder.

    The endpoint is ``remote_url``, else the default the entrypoint
    configured; the model is ``model_name``, else the configured default,
    else ``DEFAULT_TEXT_EMBEDDING_MODEL``. Raises ``SemanticEmbedderNotConfiguredError`` when there is
    no endpoint.
    """
    remote_url = remote_url or _CONFIGURED_REMOTE_URL
    if not remote_url:
        if headers:
            raise ValueError("headers require a remote_url")
        raise SemanticEmbedderNotConfiguredError(
            "No semantic embedder endpoint is configured: set "
            "COGNIVERSE_SEMANTIC_EMBED_URL or the INFERENCE_SERVICE_URLS entry of "
            "the service that serves embedding_model"
        )
    canonical_headers = _resolved_inference_headers(remote_url, headers)
    model_name = model_name or _CONFIGURED_MODEL_NAME or DEFAULT_TEXT_EMBEDDING_MODEL
    authorization = canonical_headers.get("Authorization", "")
    credential_fingerprint = hashlib.sha256(authorization.encode()).hexdigest()
    key = f"remote|{remote_url}|{model_name}|{credential_fingerprint}"

    with _lock:
        cached = _cache.get(key)
        if cached is not None:
            _cache.move_to_end(key)
            return cached
        embedder = RemoteOpenAIEmbedder(
            remote_url,
            model_name,
            _resolved_headers=canonical_headers,
        )
        _store_cached_embedder(key, embedder)
        return embedder


def reset_semantic_embedder_cache() -> None:
    """Clear the module-level cache (test helper)."""
    with _lock:
        failures: list[tuple[str, Exception]] = []
        retained: OrderedDict[str, SemanticEmbedder] = OrderedDict()
        for key, embedder in _cache.items():
            try:
                _close_embedder(embedder)
            except Exception as exc:
                retained[key] = embedder
                failures.append((key, exc))
        _cache.clear()
        _cache.update(retained)
        if failures:
            details = "; ".join(f"{key!r}: {exc}" for key, exc in failures)
            raise RuntimeError(
                f"semantic embedder cache reset failed to close: {details}"
            ) from failures[0][1]
