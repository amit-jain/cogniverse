"""Library defaults every process entrypoint resolves from its environment."""

from __future__ import annotations

import os

from cogniverse_foundation.config.inference_service import (
    parse_inference_service_urls,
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


def _resolve_semantic_embed_url() -> str | None:
    """``COGNIVERSE_SEMANTIC_EMBED_URL``, else the ``denseon`` entry of
    ``INFERENCE_SERVICE_URLS``: the chart renders the service map into every
    process that runs cogniverse code, the explicit URL only into the
    runtime."""
    explicit = os.environ.get("COGNIVERSE_SEMANTIC_EMBED_URL")
    if explicit:
        return explicit
    services = parse_inference_service_urls(os.environ.get("INFERENCE_SERVICE_URLS"))
    return (services or {}).get("denseon")


def resolve_library_env_defaults() -> dict[str, str | int | float | bool | None]:
    """Read the process env values every entrypoint applies, once, at startup."""
    return {
        "minio_endpoint": os.environ.get("MINIO_ENDPOINT"),
        "minio_access_key": os.environ.get("MINIO_ACCESS_KEY"),
        "minio_secret_key": os.environ.get("MINIO_SECRET_KEY"),
        "telemetry_otlp_endpoint": os.environ.get("TELEMETRY_OTLP_ENDPOINT"),
        "telemetry_http_endpoint": os.environ.get("TELEMETRY_HTTP_ENDPOINT"),
        "semantic_embed_url": _resolve_semantic_embed_url(),
        "semantic_embed_model": os.environ.get("COGNIVERSE_SEMANTIC_EMBED_MODEL"),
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
