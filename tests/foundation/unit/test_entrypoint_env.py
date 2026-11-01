"""Foundation resolves the library env defaults every entrypoint applies."""

import subprocess
import sys

import pytest

from cogniverse_foundation.config.entrypoint_env import resolve_library_env_defaults
from cogniverse_foundation.config.inference_service import (
    parse_inference_service_urls,
)

pytestmark = [pytest.mark.unit, pytest.mark.ci_fast]

_ENV = {
    "MINIO_ENDPOINT": "http://minio.internal:9000",
    "MINIO_ACCESS_KEY": "minio-access",
    "MINIO_SECRET_KEY": "minio-secret",
    "TELEMETRY_OTLP_ENDPOINT": "otel.internal:4317",
    "TELEMETRY_HTTP_ENDPOINT": "http://otel.internal:4318",
    "INFERENCE_SERVICE_URLS": '{"gliner": "http://gliner:8000", "denseon": "http://denseon:8000"}',
    "COGNIVERSE_SEMANTIC_EMBED_MODEL": "lightonai/DenseOn",
    "COGNIVERSE_TENANT_CACHE_CAPACITY": "0",
    "COGNIVERSE_ORCH_RLM_PROMOTION": "Disabled",
    "COGNIVERSE_ORCH_RLM_PROMOTION_FRACTION": "0.4",
    "COGNIVERSE_RLM_SKIP_DENO_CHECK": "yes",
}


def test_every_default_resolves_from_the_environment(monkeypatch):
    monkeypatch.delenv("COGNIVERSE_SEMANTIC_EMBED_URL", raising=False)
    for name, value in _ENV.items():
        monkeypatch.setenv(name, value)

    assert resolve_library_env_defaults() == {
        "minio_endpoint": "http://minio.internal:9000",
        "minio_access_key": "minio-access",
        "minio_secret_key": "minio-secret",
        "telemetry_otlp_endpoint": "otel.internal:4317",
        "telemetry_http_endpoint": "http://otel.internal:4318",
        "semantic_embed_url": "http://denseon:8000",
        "semantic_embed_model": "lightonai/DenseOn",
        "tenant_cache_capacity": 1,
        "rlm_promotion_enabled": False,
        "rlm_promotion_fraction": 0.4,
        "rlm_skip_deno_check": True,
    }


def test_malformed_service_map_raises_naming_the_variable(monkeypatch):
    monkeypatch.delenv("COGNIVERSE_SEMANTIC_EMBED_URL", raising=False)
    monkeypatch.setenv("INFERENCE_SERVICE_URLS", '["denseon"]')

    with pytest.raises(
        ValueError, match="^INFERENCE_SERVICE_URLS must be a JSON object$"
    ):
        resolve_library_env_defaults()


def test_the_parser_is_foundations():
    assert parse_inference_service_urls('{"denseon": "http://denseon:8000"}') == {
        "denseon": "http://denseon:8000"
    }


def test_resolving_imports_no_package_above_foundation():
    probe = (
        "import sys\n"
        "from cogniverse_foundation.config.entrypoint_env import "
        "resolve_library_env_defaults\n"
        "resolve_library_env_defaults()\n"
        "print(sorted({m.split('.')[0] for m in sys.modules "
        "if m.startswith('cogniverse_')}))\n"
    )
    out = subprocess.run(
        [sys.executable, "-c", probe],
        capture_output=True,
        text=True,
        check=True,
        env={"PATH": "/usr/bin:/bin"},
    )

    assert out.stdout.strip() == "['cogniverse_foundation']"
