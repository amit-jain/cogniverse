"""Applies the resolved library env defaults to library module state."""

from __future__ import annotations

import os

from cogniverse_agents._rlm_promotion import configure_rlm_promotion
from cogniverse_agents.inference.deno_check import configure_deno_check
from cogniverse_core.adapters.storage import (
    S3StorageConfig,
    configure_adapter_storage_defaults,
)
from cogniverse_core.common.cache.backends.s3 import configure_s3_backend_defaults
from cogniverse_core.common.models.semantic_embedder import (
    configure_semantic_embedder_defaults,
)


def configure_runtime_library_defaults(
    runtime_defaults: dict[str, str | int | float | bool | None],
) -> None:
    """Apply the resolved env defaults to library module state."""
    minio_access_key = runtime_defaults["minio_access_key"]
    minio_secret_key = runtime_defaults["minio_secret_key"]
    if minio_access_key:
        os.environ.setdefault("AWS_ACCESS_KEY_ID", minio_access_key)
    if minio_secret_key:
        os.environ.setdefault("AWS_SECRET_ACCESS_KEY", minio_secret_key)
    configure_s3_backend_defaults(
        endpoint=runtime_defaults["minio_endpoint"],
        access_key=minio_access_key,
        secret_key=minio_secret_key,
    )
    configure_adapter_storage_defaults(
        S3StorageConfig(
            endpoint_url=runtime_defaults["minio_endpoint"],
            access_key=minio_access_key,
            secret_key=minio_secret_key,
        )
    )
    configure_rlm_promotion(
        enabled=runtime_defaults["rlm_promotion_enabled"],
        fraction=runtime_defaults["rlm_promotion_fraction"],
    )
    configure_deno_check(skip=runtime_defaults["rlm_skip_deno_check"])
    configure_semantic_embedder_defaults(
        remote_url=runtime_defaults["semantic_embed_url"],
        model_name=runtime_defaults["semantic_embed_model"],
    )
