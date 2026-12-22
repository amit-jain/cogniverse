"""Library defaults every process entrypoint resolves from its environment."""

from __future__ import annotations

import json
import os

from cogniverse_foundation.config.config_file import discover_config_file
from cogniverse_foundation.config.inference_service import (
    parse_inference_service_urls,
)
from cogniverse_foundation.config.text_embedding import (
    DEFAULT_TEXT_EMBEDDING_MODEL,
    embedding_service_spec,
)

_RLM_PROMOTION_DEFAULT_FRACTION = 0.75


def _resolve_rlm_promotion_fraction() -> float:
    try:
        return float(
            os.environ.get(
                "COGNIVERSE_ORCH_RLM_PROMOTION_FRACTION",
                _RLM_PROMOTION_DEFAULT_FRACTION,
            )
        )
    except (TypeError, ValueError):
        return _RLM_PROMOTION_DEFAULT_FRACTION


def _resolve_tenant_cache_capacity() -> int:
    try:
        return max(
            1,
            int(os.environ.get("COGNIVERSE_TENANT_CACHE_CAPACITY", 16)),
        )
    except (TypeError, ValueError):
        return 16


def _resolve_semantic_embed_model() -> str:
    """``COGNIVERSE_SEMANTIC_EMBED_MODEL``, else ``embedding_model`` in
    config.json, else the default text model."""
    explicit = os.environ.get("COGNIVERSE_SEMANTIC_EMBED_MODEL")
    if explicit:
        return explicit
    path = discover_config_file()
    configured = (
        json.loads(path.read_text()).get("embedding_model")
        if path is not None
        else None
    )
    return configured or DEFAULT_TEXT_EMBEDDING_MODEL


def _resolve_semantic_embed_url(model: str) -> str | None:
    """``COGNIVERSE_SEMANTIC_EMBED_URL``, else the ``INFERENCE_SERVICE_URLS``
    entry of the service that serves ``model``: the chart renders the service
    map into every process that runs cogniverse code."""
    explicit = os.environ.get("COGNIVERSE_SEMANTIC_EMBED_URL")
    if explicit:
        return explicit
    services = parse_inference_service_urls(os.environ.get("INFERENCE_SERVICE_URLS"))
    return (services or {}).get(embedding_service_spec(model).name)


def resolve_library_env_defaults() -> dict[str, str | int | float | bool | None]:
    """Read the process env values every entrypoint applies, once, at startup."""
    semantic_embed_model = _resolve_semantic_embed_model()
    return {
        "minio_endpoint": os.environ.get("MINIO_ENDPOINT"),
        "minio_access_key": os.environ.get("MINIO_ACCESS_KEY"),
        "minio_secret_key": os.environ.get("MINIO_SECRET_KEY"),
        "telemetry_otlp_endpoint": os.environ.get("TELEMETRY_OTLP_ENDPOINT"),
        "telemetry_http_endpoint": os.environ.get("TELEMETRY_HTTP_ENDPOINT"),
        "semantic_embed_url": _resolve_semantic_embed_url(semantic_embed_model),
        "semantic_embed_model": semantic_embed_model,
        "tenant_cache_capacity": _resolve_tenant_cache_capacity(),
        "rlm_promotion_enabled": (
            os.environ.get("COGNIVERSE_ORCH_RLM_PROMOTION", "").lower() != "disabled"
        ),
        "rlm_promotion_fraction": _resolve_rlm_promotion_fraction(),
        "rlm_skip_deno_check": (
            os.environ.get("COGNIVERSE_RLM_SKIP_DENO_CHECK", "").lower()
            in {"1", "true", "yes"}
        ),
    }
