"""Entrypoints resolve runtime env before their first telemetry use."""

from __future__ import annotations

import asyncio
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from redis.asyncio import Redis

from cogniverse_agents.optimizer import dspy_agent_optimizer as dspy_optimizer
from cogniverse_core.adapters import storage as adapter_storage
from cogniverse_core.common.cache.backends import s3 as s3_backend
from cogniverse_runtime import main as runtime_main
from cogniverse_runtime import optimization_cli, quality_monitor_cli
from cogniverse_runtime.ingestion_worker import worker

TELEMETRY_OTLP_ENDPOINT = "phoenix-test:4317"

pytestmark = [pytest.mark.unit, pytest.mark.ci_fast]


@pytest.fixture(autouse=True)
def _restore_rlm_library_defaults(monkeypatch):
    """Every entrypoint applies ``rlm_skip_deno_check`` and the promotion
    knobs from the stub env; later tests in the process see the defaults."""
    from cogniverse_agents import _rlm_promotion
    from cogniverse_agents.inference import deno_check

    monkeypatch.setattr(deno_check, "_skip_deno_check", deno_check._skip_deno_check)
    monkeypatch.setattr(
        _rlm_promotion, "_promotion_enabled", _rlm_promotion._promotion_enabled
    )
    monkeypatch.setattr(
        _rlm_promotion, "_promotion_fraction", _rlm_promotion._promotion_fraction
    )


@pytest.fixture(autouse=True)
def _reset_semantic_embedder_defaults():
    from cogniverse_core.common.models.semantic_embedder import (
        configure_semantic_embedder_defaults,
        reset_semantic_embedder_cache,
    )

    configure_semantic_embedder_defaults(remote_url=None, model_name=None)
    yield
    reset_semantic_embedder_cache()
    configure_semantic_embedder_defaults(remote_url=None, model_name=None)


@pytest.fixture(autouse=True)
def _reset_s3_backend_defaults():
    s3_backend.configure_s3_backend_defaults(
        endpoint=None, access_key=None, secret_key=None
    )
    yield
    s3_backend.configure_s3_backend_defaults(
        endpoint=None, access_key=None, secret_key=None
    )


def _resolver_spy(events: list[str]):
    def _resolve():
        events.append("resolve")
        return {
            "minio_endpoint": "http://minio.internal:9000",
            "minio_access_key": "minio-access",
            "minio_secret_key": "minio-secret",
            "telemetry_otlp_endpoint": TELEMETRY_OTLP_ENDPOINT,
            "telemetry_http_endpoint": None,
            "semantic_embed_url": "http://embed.internal:8000",
            "semantic_embed_model": "embed-model",
            "tenant_cache_capacity": 23,
            "rlm_promotion_enabled": True,
            "rlm_promotion_fraction": 0.75,
            "rlm_skip_deno_check": True,
        }

    return _resolve


def _telemetry_manager_spy(events: list[str]):
    class _TelemetryManager:
        def __init__(self):
            self.config = SimpleNamespace(
                provider_config={}, otlp_endpoint=TELEMETRY_OTLP_ENDPOINT
            )

        def get_provider(self, tenant_id: str):
            events.append(f"provider:{tenant_id}")
            return SimpleNamespace(tenant_id=tenant_id)

    def _get_telemetry_manager(*args, **kwargs):
        events.append(f"telemetry:{kwargs}")
        assert kwargs == {"otlp_endpoint": TELEMETRY_OTLP_ENDPOINT}
        return _TelemetryManager()

    return _get_telemetry_manager


def _patch_shared_resolver(monkeypatch, events: list[str]):
    monkeypatch.setattr(
        "cogniverse_foundation.config.entrypoint_env.resolve_library_env_defaults",
        _resolver_spy(events),
    )


def test_optimization_cli_resolves_before_telemetry(monkeypatch):
    from cogniverse_agents import _rlm_promotion
    from cogniverse_agents.inference import deno_check

    monkeypatch.setattr(_rlm_promotion, "_promotion_fraction", 0.33)
    monkeypatch.setattr(deno_check, "_skip_deno_check", False)
    events: list[str] = []

    async def _fake_simba_optimization(**kwargs):
        from cogniverse_foundation.telemetry.manager import get_telemetry_manager

        events.append("mode")
        get_telemetry_manager(otlp_endpoint=TELEMETRY_OTLP_ENDPOINT)
        return {"status": "ok"}

    _patch_shared_resolver(monkeypatch, events)
    monkeypatch.setattr(
        "cogniverse_foundation.telemetry.manager.get_telemetry_manager",
        _telemetry_manager_spy(events),
    )
    monkeypatch.setattr(
        optimization_cli, "run_simba_optimization", _fake_simba_optimization
    )
    monkeypatch.setattr(
        sys, "argv", ["optimization_cli.py", "--mode", "simba", "--tenant-id", "acme"]
    )

    with pytest.raises(SystemExit) as exc_info:
        optimization_cli.main()

    assert exc_info.value.code == 0
    assert events == [
        "resolve",
        "mode",
        f"telemetry:{{'otlp_endpoint': '{TELEMETRY_OTLP_ENDPOINT}'}}",
    ]
    from cogniverse_agents import _rlm_promotion
    from cogniverse_agents.inference import deno_check

    assert _rlm_promotion._promotion_fraction == 0.75
    assert deno_check._skip_deno_check is True


def test_optimization_cli_monthly_reports_resolves_before_telemetry(
    monkeypatch, tmp_path
):
    events: list[str] = []

    async def _fake_monthly_reports(**kwargs):
        from cogniverse_foundation.telemetry.manager import get_telemetry_manager

        events.append("mode")
        assert kwargs["output_dir"] == str(tmp_path)
        get_telemetry_manager(otlp_endpoint=TELEMETRY_OTLP_ENDPOINT)
        return {"status": "ok"}

    _patch_shared_resolver(monkeypatch, events)
    monkeypatch.setattr(
        "cogniverse_foundation.telemetry.manager.get_telemetry_manager",
        _telemetry_manager_spy(events),
    )
    monkeypatch.setattr(optimization_cli, "run_monthly_reports", _fake_monthly_reports)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "optimization_cli.py",
            "--mode",
            "monthly-reports",
            "--reports-output-dir",
            str(tmp_path),
        ],
    )

    with pytest.raises(SystemExit) as exc_info:
        optimization_cli.main()

    assert exc_info.value.code == 0
    assert events == [
        "resolve",
        "mode",
        f"telemetry:{{'otlp_endpoint': '{TELEMETRY_OTLP_ENDPOINT}'}}",
    ]


def test_optimization_cli_eval_stage_reads_the_deployment_phoenix(monkeypatch):
    """A triggered run's eval stage reads the golden set through the shared
    telemetry manager, built with no endpoint of its own; it must name the
    deployment's Phoenix, not the stored config's."""
    from cogniverse_foundation.telemetry import manager as telemetry_manager_module
    from cogniverse_foundation.telemetry.manager import TelemetryManager

    seen: dict = {}

    async def _fake_triggered_evaluation(**kwargs):
        seen["kwargs"] = kwargs
        seen["endpoints"] = (
            telemetry_manager_module.get_telemetry_manager().provider_endpoints()
        )
        return {"status": "success"}

    monkeypatch.setattr(
        "cogniverse_foundation.config.entrypoint_env.resolve_library_env_defaults",
        lambda: {
            "minio_endpoint": None,
            "minio_access_key": None,
            "minio_secret_key": None,
            "telemetry_otlp_endpoint": "phoenix-otlp:14317",
            "telemetry_http_endpoint": "http://phoenix-http:16006",
            "semantic_embed_url": None,
            "semantic_embed_model": None,
            "tenant_cache_capacity": 23,
            "rlm_promotion_enabled": True,
            "rlm_promotion_fraction": 0.75,
            "rlm_skip_deno_check": True,
        },
    )
    monkeypatch.setattr(
        "cogniverse_foundation.config.utils.create_default_config_manager",
        _StoredTelemetryConfig,
    )
    monkeypatch.setattr(
        optimization_cli, "run_triggered_evaluation", _fake_triggered_evaluation
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "optimization_cli.py",
            "--mode",
            "triggered",
            "--stage",
            "eval",
            "--tenant-id",
            "acme",
            "--agents",
            "search_agent",
            "--trigger-dataset",
            "trig_ds",
        ],
    )
    TelemetryManager.reset()
    telemetry_manager_module._telemetry_manager = None
    try:
        with pytest.raises(SystemExit) as exc_info:
            optimization_cli.main()
    finally:
        TelemetryManager.reset()
        telemetry_manager_module._telemetry_manager = None

    assert exc_info.value.code == 0
    assert seen == {
        "kwargs": {"tenant_id": "acme:acme", "trigger_dataset": "trig_ds"},
        "endpoints": {
            "grpc_endpoint": "http://phoenix-otlp:14317",
            "http_endpoint": "http://phoenix-http:16006",
        },
    }


def test_quality_monitor_cli_resolves_before_telemetry(monkeypatch):
    from cogniverse_agents.inference import deno_check

    monkeypatch.setattr(deno_check, "_skip_deno_check", False)
    events: list[str] = []

    class _StubMonitor:
        def __init__(self, **kwargs):
            events.append("monitor")

    async def _fake_annotation_cycle(**kwargs):
        events.append("annotation-cycle")
        return {"identified": 0, "already_annotated": 0, "enqueued": 0}

    _patch_shared_resolver(monkeypatch, events)
    monkeypatch.setattr(
        "cogniverse_foundation.telemetry.manager.get_telemetry_manager",
        _telemetry_manager_spy(events),
    )
    monkeypatch.setattr(
        quality_monitor_cli, "_build_phoenix_provider", lambda **k: None
    )
    monkeypatch.setattr(
        "cogniverse_runtime.quality_monitor.QualityMonitor", _StubMonitor
    )
    monkeypatch.setattr(
        quality_monitor_cli, "run_annotation_cycle", _fake_annotation_cycle
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "quality_monitor_cli.py",
            "--tenant-id",
            "acme",
            "--llm-model",
            "gemma",
            "--llm-base-url",
            "http://cogniverse-vllm-llm-student:8000/v1",
            "--phoenix-url",
            "http://phoenix-test:6006",
            "--annotation-cycle",
        ],
    )

    with pytest.raises(SystemExit) as exc_info:
        quality_monitor_cli.main()

    assert exc_info.value.code == 0
    assert events == [
        "resolve",
        f"telemetry:{{'otlp_endpoint': '{TELEMETRY_OTLP_ENDPOINT}'}}",
        "monitor",
        "annotation-cycle",
    ]
    from cogniverse_agents.inference import deno_check

    assert deno_check._skip_deno_check is True


def _recording_config_events(events: list[str]):
    """The worker's config events subscription, recorded instead of
    connected."""

    class _ConfigEvents:
        def __init__(self, redis_url, worker_id, handlers, *, channel):
            self.redis_url = redis_url

        async def start(self):
            events.append(f"config-events:start:{self.redis_url}")

        async def close(self):
            events.append("config-events:close")

    return _ConfigEvents


@pytest.mark.asyncio
async def test_ingestion_worker_resolves_before_telemetry(monkeypatch):
    events: list[str] = []

    class _StubConfig:
        redis_url = "redis://stub"
        inference_service_urls = {}
        consumer_group = "ingestors"
        consumer_id = "worker-1"
        idempotency_ttl = 604800
        claim_block_ms = 5000
        heartbeat_interval_s = 60
        reaper_enabled = False
        reaper_interval_s = 60
        reaper_min_idle_ms = 300000
        reaper_max_deliveries = 5
        job_deadline_s = 7200
        startup_grace_s = 300.0
        graph_deadline_s = 1800.0

    async def _fake_get_redis(url):
        events.append(f"redis:{url}")
        # A real client that never connects: run() builds the worker's task
        # event store on it.
        return Redis.from_url("redis://stub")

    async def _fake_close_redis():
        events.append("close")

    async def _fake_claim_loop(
        redis,
        config,
        stop,
        *,
        processor,
        telemetry_otlp_endpoint=None,
    ):
        from cogniverse_foundation.telemetry.manager import get_telemetry_manager

        events.append("claim-loop")
        assert telemetry_otlp_endpoint == TELEMETRY_OTLP_ENDPOINT
        get_telemetry_manager(otlp_endpoint=TELEMETRY_OTLP_ENDPOINT)

    _patch_shared_resolver(monkeypatch, events)
    monkeypatch.setattr(
        "cogniverse_foundation.telemetry.manager.get_telemetry_manager",
        _telemetry_manager_spy(events),
    )
    monkeypatch.setattr(worker, "_validate_pipeline_cache_defaults", lambda: None)
    monkeypatch.setattr(worker, "WorkerConfig", lambda: _StubConfig())
    monkeypatch.setattr(worker, "get_redis", _fake_get_redis)
    monkeypatch.setattr(worker, "close_redis", _fake_close_redis)
    monkeypatch.setattr(worker, "_claim_loop", _fake_claim_loop)
    monkeypatch.setattr(worker, "ClusterEvents", _recording_config_events(events))

    await worker.run(stop=asyncio.Event(), processor=lambda job: {"status": "ok"})

    assert events == [
        "resolve",
        "config-events:start:redis://stub",
        "redis:redis://stub",
        "claim-loop",
        f"telemetry:{{'otlp_endpoint': '{TELEMETRY_OTLP_ENDPOINT}'}}",
        "close",
        "config-events:close",
    ]


@pytest.mark.asyncio
async def test_dspy_optimizer_resolves_before_telemetry(monkeypatch):
    events: list[str] = []

    class _StubLLMConfig:
        primary = SimpleNamespace(model="stub", api_base="http://llm")

        @staticmethod
        def resolve_teacher():
            return None

    class _StubConfig:
        def get_llm_config(self):
            return _StubLLMConfig()

    class _StubPipeline:
        def __init__(self, optimizer):
            self.optimizer = optimizer

        async def optimize_all_modules(self):
            events.append("optimize")
            return []

        async def save_optimized_prompts(self, *, tenant_id, telemetry_provider):
            events.append(f"save:{telemetry_provider}")

    class _StubTelemetryManager:
        def get_provider(self, tenant_id):
            events.append(f"provider:{tenant_id}")
            return "provider"

    _patch_shared_resolver(monkeypatch, events)
    monkeypatch.setattr(
        "cogniverse_foundation.telemetry.manager.get_telemetry_manager",
        _telemetry_manager_spy(events),
    )
    monkeypatch.setattr(
        "cogniverse_foundation.config.utils.create_default_config_manager",
        lambda: object(),
    )
    monkeypatch.setattr(
        "cogniverse_foundation.config.utils.get_config",
        lambda **kwargs: _StubConfig(),
    )
    monkeypatch.setattr(
        dspy_optimizer.DSPyAgentPromptOptimizer,
        "initialize_language_model",
        lambda self, endpoint_config, teacher_endpoint_config=None: True,
    )
    monkeypatch.setattr(dspy_optimizer, "DSPyAgentOptimizerPipeline", _StubPipeline)

    await dspy_optimizer.main()

    assert events == [
        "resolve",
        f"telemetry:{{'otlp_endpoint': '{TELEMETRY_OTLP_ENDPOINT}'}}",
        "provider:__system__",
        "optimize",
        "save:namespace(tenant_id='__system__')",
    ]


def test_text_analysis_agent_main_uses_public_resolver_import():
    text = Path("libs/agents/cogniverse_agents/text_analysis_agent.py").read_text(
        encoding="utf-8"
    )
    assert (
        "from cogniverse_foundation.config.entrypoint_env import resolve_library_env_defaults"
        in text
    )
    assert (
        "from cogniverse_runtime.main import _resolve_library_env_defaults" not in text
    )


@pytest.mark.asyncio
async def test_worker_bootstrap_sets_exact_s3_defaults(monkeypatch):
    monkeypatch.setattr(
        adapter_storage, "_CONFIGURED_S3", adapter_storage.S3StorageConfig()
    )
    monkeypatch.setattr(
        "cogniverse_foundation.config.entrypoint_env.resolve_library_env_defaults",
        lambda: {
            "minio_endpoint": "http://minio.internal:9000",
            "minio_access_key": "minio-access",
            "minio_secret_key": "minio-secret",
            "telemetry_otlp_endpoint": TELEMETRY_OTLP_ENDPOINT,
            "telemetry_http_endpoint": None,
            "semantic_embed_url": "http://embed.internal:8000",
            "semantic_embed_model": "embed-model",
            "tenant_cache_capacity": 23,
            "rlm_promotion_enabled": True,
            "rlm_promotion_fraction": 0.75,
            "rlm_skip_deno_check": True,
        },
    )
    monkeypatch.setattr(worker, "_validate_pipeline_cache_defaults", lambda: None)
    monkeypatch.setattr(
        worker,
        "WorkerConfig",
        lambda: SimpleNamespace(
            redis_url="redis://stub", startup_grace_s=300.0, consumer_id="worker-1"
        ),
    )

    async def _fake_get_redis(url):
        assert url == "redis://stub"
        assert (
            s3_backend.configured_s3_backend_defaults()
            == s3_backend.S3BackendDefaults(
                endpoint="http://minio.internal:9000",
                access_key="minio-access",
                secret_key="minio-secret",
            )
        )
        assert os.environ["AWS_ACCESS_KEY_ID"] == "minio-access"
        assert os.environ["AWS_SECRET_ACCESS_KEY"] == "minio-secret"
        raise RuntimeError("stop after bootstrap")

    monkeypatch.delenv("AWS_ACCESS_KEY_ID", raising=False)
    monkeypatch.delenv("AWS_SECRET_ACCESS_KEY", raising=False)
    monkeypatch.setattr(worker, "get_redis", _fake_get_redis)
    monkeypatch.setattr(worker, "ClusterEvents", _recording_config_events([]))

    with pytest.raises(RuntimeError, match="stop after bootstrap"):
        await worker.run(stop=asyncio.Event())

    assert s3_backend.configured_s3_backend_defaults() == s3_backend.S3BackendDefaults(
        endpoint="http://minio.internal:9000",
        access_key="minio-access",
        secret_key="minio-secret",
    )
    assert adapter_storage.configured_adapter_storage_defaults() == (
        adapter_storage.S3StorageConfig(
            endpoint_url="http://minio.internal:9000",
            access_key="minio-access",
            secret_key="minio-secret",
        )
    )
    from cogniverse_core.common.models.semantic_embedder import (
        get_semantic_embedder,
    )

    embedder = get_semantic_embedder()
    assert (embedder._base_url, embedder._model) == (
        "http://embed.internal:8000",
        "embed-model",
    )


def test_main_bootstrap_sets_exact_s3_defaults(monkeypatch):
    monkeypatch.setattr(
        adapter_storage, "_CONFIGURED_S3", adapter_storage.S3StorageConfig()
    )
    monkeypatch.delenv("AWS_ACCESS_KEY_ID", raising=False)
    monkeypatch.delenv("AWS_SECRET_ACCESS_KEY", raising=False)
    monkeypatch.setattr(runtime_main, "get_telemetry_manager", lambda *a, **k: None)
    monkeypatch.setattr(
        "cogniverse_runtime.entrypoint_env.configure_semantic_embedder_defaults",
        lambda **k: None,
    )
    monkeypatch.setattr(
        "cogniverse_agents.text_analysis_agent.configure_tenant_cache_capacity",
        lambda *_: None,
    )
    monkeypatch.setattr(
        "cogniverse_core.memory.manager.configure_tenant_cache_capacity",
        lambda *_: None,
    )
    monkeypatch.setattr(
        "cogniverse_core.registries.backend_registry.configure_tenant_cache_capacity",
        lambda *_: None,
    )
    monkeypatch.setattr(
        "cogniverse_foundation.registry.entry_point_registry.configure_tenant_cache_capacity",
        lambda *_: None,
    )
    prewarm_calls = []
    prewarm = getattr(runtime_main, "_prewarm_s3_filesystem", None)
    assert callable(prewarm), "runtime startup must prewarm the shared S3 client"
    monkeypatch.setattr(
        runtime_main,
        "_prewarm_s3_filesystem",
        lambda config: prewarm_calls.append(config.s3.endpoint_url),
    )

    runtime_main._configure_library_module_defaults(
        config_manager=object(),
        minio_endpoint="http://minio.internal:9000",
        minio_access_key="minio-access",
        minio_secret_key="minio-secret",
        telemetry_otlp_endpoint=TELEMETRY_OTLP_ENDPOINT,
        telemetry_http_endpoint=None,
        semantic_embed_url="http://embed.internal:8000",
        semantic_embed_model="embed-model",
        tenant_cache_capacity=23,
        rlm_promotion_enabled=True,
        rlm_promotion_fraction=0.75,
        rlm_skip_deno_check=True,
    )

    assert s3_backend.configured_s3_backend_defaults() == s3_backend.S3BackendDefaults(
        endpoint="http://minio.internal:9000",
        access_key="minio-access",
        secret_key="minio-secret",
    )
    assert os.environ["AWS_ACCESS_KEY_ID"] == "minio-access"
    assert os.environ["AWS_SECRET_ACCESS_KEY"] == "minio-secret"
    assert prewarm_calls == ["http://minio.internal:9000"]
    storage = adapter_storage.get_storage_backend("s3://adapters/acme/run")
    assert storage.config == adapter_storage.S3StorageConfig(
        endpoint_url="http://minio.internal:9000",
        access_key="minio-access",
        secret_key="minio-secret",
    )


class _StoredTelemetryConfig:
    """A config store holding a telemetry config with no endpoints of its own
    beyond the stored OTLP default."""

    def get_telemetry_config(self, tenant_id):
        from cogniverse_foundation.telemetry.config import TelemetryConfig

        return TelemetryConfig(
            enabled=True, otlp_enabled=False, otlp_endpoint="stored-phoenix:4317"
        )


@pytest.mark.parametrize(
    ("otlp_endpoint", "http_endpoint", "expected"),
    [
        (
            "phoenix-otlp:14317",
            "http://phoenix-http:16006",
            {
                "grpc_endpoint": "http://phoenix-otlp:14317",
                "http_endpoint": "http://phoenix-http:16006",
            },
        ),
        (
            "phoenix-otlp:4317",
            None,
            {
                "grpc_endpoint": "http://phoenix-otlp:4317",
                "http_endpoint": "http://phoenix-otlp:6006",
            },
        ),
    ],
)
def test_main_bootstrap_reads_telemetry_from_the_deployment_http_endpoint(
    monkeypatch, otlp_endpoint, http_endpoint, expected
):
    """The runtime's telemetry provider reads (projects, spans) from
    ``TELEMETRY_HTTP_ENDPOINT``; without it, from the OTLP endpoint's host on
    Phoenix's HTTP port."""
    from cogniverse_foundation.telemetry import manager as telemetry_manager_module
    from cogniverse_foundation.telemetry.manager import TelemetryManager

    for target in (
        "cogniverse_agents.text_analysis_agent.configure_tenant_cache_capacity",
        "cogniverse_core.memory.manager.configure_tenant_cache_capacity",
        "cogniverse_core.registries.backend_registry.configure_tenant_cache_capacity",
        "cogniverse_foundation.registry.entry_point_registry.configure_tenant_cache_capacity",
    ):
        monkeypatch.setattr(target, lambda *_: None)
    monkeypatch.setattr(
        "cogniverse_runtime.entrypoint_env.configure_semantic_embedder_defaults",
        lambda **k: None,
    )
    TelemetryManager.reset()
    telemetry_manager_module._telemetry_manager = None
    try:
        runtime_main._configure_library_module_defaults(
            config_manager=_StoredTelemetryConfig(),
            minio_endpoint=None,
            minio_access_key=None,
            minio_secret_key=None,
            telemetry_otlp_endpoint=otlp_endpoint,
            telemetry_http_endpoint=http_endpoint,
            semantic_embed_url=None,
            semantic_embed_model=None,
            tenant_cache_capacity=23,
            rlm_promotion_enabled=True,
            rlm_promotion_fraction=0.75,
            rlm_skip_deno_check=True,
        )

        manager = runtime_main.get_telemetry_manager()
        assert manager.provider_endpoints() == expected
        assert manager.config.otlp_endpoint == otlp_endpoint
    finally:
        TelemetryManager.reset()
        telemetry_manager_module._telemetry_manager = None


@pytest.mark.asyncio
async def test_worker_bootstrap_fails_without_minio_when_s3_cache_enabled(monkeypatch):
    monkeypatch.setattr(
        "cogniverse_foundation.config.entrypoint_env.resolve_library_env_defaults",
        lambda: {
            "minio_endpoint": None,
            "minio_access_key": None,
            "minio_secret_key": None,
            "telemetry_otlp_endpoint": TELEMETRY_OTLP_ENDPOINT,
            "telemetry_http_endpoint": None,
            "semantic_embed_url": None,
            "semantic_embed_model": None,
            "tenant_cache_capacity": 23,
            "rlm_promotion_enabled": True,
            "rlm_promotion_fraction": 0.75,
            "rlm_skip_deno_check": True,
        },
    )
    monkeypatch.setenv("REDIS_URL", "redis://stub")
    monkeypatch.setattr(
        "cogniverse_foundation.config.utils.create_default_config_manager",
        lambda: object(),
    )
    monkeypatch.setattr(
        "cogniverse_foundation.config.utils.get_config",
        lambda **kwargs: {
            "pipeline_cache": {
                "enabled": True,
                "backends": [
                    {
                        "backend_type": "s3",
                        "enabled": True,
                    }
                ],
            }
        },
    )

    with pytest.raises(
        RuntimeError,
        match=(
            "S3 cache backend needs MinIO settings at startup: "
            "MINIO_ACCESS_KEY, MINIO_ENDPOINT, MINIO_SECRET_KEY"
        ),
    ):
        await worker.run(stop=asyncio.Event())


class TestRlmKnobResolution:
    """RLM promotion/deno knobs are parsed once at the entrypoint."""

    def test_resolves_rlm_knob_defaults_with_empty_env(self, monkeypatch):
        for var in (
            "COGNIVERSE_ORCH_RLM_PROMOTION",
            "COGNIVERSE_ORCH_RLM_PROMOTION_FRACTION",
            "COGNIVERSE_RLM_SKIP_DENO_CHECK",
        ):
            monkeypatch.delenv(var, raising=False)
        resolved = runtime_main._resolve_library_env_defaults()
        assert resolved["rlm_promotion_enabled"] is True
        assert resolved["rlm_promotion_fraction"] == 0.75
        assert resolved["rlm_skip_deno_check"] is False

    def test_resolves_rlm_knobs_from_env(self, monkeypatch):
        monkeypatch.setenv("COGNIVERSE_ORCH_RLM_PROMOTION", "disabled")
        monkeypatch.setenv("COGNIVERSE_ORCH_RLM_PROMOTION_FRACTION", "0.1")
        monkeypatch.setenv("COGNIVERSE_RLM_SKIP_DENO_CHECK", "TRUE")
        resolved = runtime_main._resolve_library_env_defaults()
        assert resolved["rlm_promotion_enabled"] is False
        assert resolved["rlm_promotion_fraction"] == 0.1
        assert resolved["rlm_skip_deno_check"] is True

    def test_invalid_fraction_resolves_to_default(self, monkeypatch):
        monkeypatch.setenv("COGNIVERSE_ORCH_RLM_PROMOTION_FRACTION", "not-a-float")
        resolved = runtime_main._resolve_library_env_defaults()
        assert resolved["rlm_promotion_fraction"] == 0.75

    @pytest.mark.parametrize(
        ("value", "expected"),
        [
            ("1", True),
            ("true", True),
            ("yes", True),
            ("TRUE", True),
            ("Yes", True),
            ("0", False),
            ("", False),
            ("no", False),
            ("false", False),
        ],
    )
    def test_skip_deno_spellings(self, monkeypatch, value, expected):
        monkeypatch.setenv("COGNIVERSE_RLM_SKIP_DENO_CHECK", value)
        resolved = runtime_main._resolve_library_env_defaults()
        assert resolved["rlm_skip_deno_check"] is expected

    def test_configure_applies_rlm_state_to_library_modules(self, monkeypatch):
        from cogniverse_agents import _rlm_promotion
        from cogniverse_agents.inference import deno_check
        from cogniverse_runtime.entrypoint_env import (
            configure_runtime_library_defaults,
        )

        monkeypatch.setattr(_rlm_promotion, "_promotion_enabled", True)
        monkeypatch.setattr(_rlm_promotion, "_promotion_fraction", 0.75)
        monkeypatch.setattr(deno_check, "_skip_deno_check", False)

        configure_runtime_library_defaults(
            {
                "minio_endpoint": None,
                "minio_access_key": None,
                "minio_secret_key": None,
                "rlm_promotion_enabled": False,
                "rlm_promotion_fraction": 0.1,
                "rlm_skip_deno_check": True,
                "semantic_embed_url": None,
                "semantic_embed_model": None,
            }
        )

        assert _rlm_promotion._promotion_enabled is False
        assert _rlm_promotion._promotion_fraction == 0.1
        assert deno_check._skip_deno_check is True


class TestSemanticEmbedderResolution:
    """Every entrypoint configures the remote semantic embedder; none falls
    back to loading a model in-process."""

    def test_the_explicit_url_wins(self, monkeypatch):
        monkeypatch.setenv("COGNIVERSE_SEMANTIC_EMBED_URL", "http://explicit:8000")
        monkeypatch.setenv(
            "INFERENCE_SERVICE_URLS", '{"vllm_omni_embed": "http://omni-service:8000"}'
        )

        resolved = runtime_main._resolve_library_env_defaults()

        assert resolved["semantic_embed_url"] == "http://explicit:8000"

    def test_the_service_map_entry_of_the_text_model_is_the_fallback(self, monkeypatch):
        monkeypatch.delenv("COGNIVERSE_SEMANTIC_EMBED_URL", raising=False)
        monkeypatch.setenv(
            "INFERENCE_SERVICE_URLS",
            '{"denseon": "http://denseon:8000", "vllm_omni_embed": "http://omni:8000"}',
        )

        resolved = runtime_main._resolve_library_env_defaults()

        assert resolved["semantic_embed_url"] == "http://omni:8000"

    def test_neither_setting_resolves_no_url(self, monkeypatch):
        monkeypatch.delenv("COGNIVERSE_SEMANTIC_EMBED_URL", raising=False)
        monkeypatch.setenv("INFERENCE_SERVICE_URLS", '{"gliner": "http://gliner:8000"}')

        resolved = runtime_main._resolve_library_env_defaults()

        assert resolved["semantic_embed_url"] is None

    def test_configure_sets_the_remote_embedder_every_entrypoint_uses(
        self, monkeypatch
    ):
        from cogniverse_core.common.models.semantic_embedder import (
            RemoteOpenAIEmbedder,
            get_semantic_embedder,
        )
        from cogniverse_runtime.entrypoint_env import (
            configure_runtime_library_defaults,
        )

        monkeypatch.delenv("COGNIVERSE_SEMANTIC_EMBED_URL", raising=False)
        monkeypatch.setenv(
            "INFERENCE_SERVICE_URLS", '{"vllm_omni_embed": "http://omni:8000"}'
        )
        monkeypatch.setattr(
            "cogniverse_core.common.cache.backends.s3.configure_s3_backend_defaults",
            lambda **kwargs: None,
        )

        configure_runtime_library_defaults(runtime_main._resolve_library_env_defaults())
        embedder = get_semantic_embedder()

        assert isinstance(embedder, RemoteOpenAIEmbedder)
        assert (embedder._base_url, embedder._model) == (
            "http://omni:8000",
            "google/embeddinggemma-2",
        )


_DSPY_BOOTSTRAP_PROBE = r"""
import json
import threading

import dspy
from dspy.utils.callback import BaseCallback
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
    InMemorySpanExporter,
)

import cogniverse_runtime.main as runtime_main
from cogniverse_foundation.telemetry.tenant_context import tenant_span_context

exporters = {}
resolved = []


class _TenantTracers:
    def _get_tracer_for_project(self, tenant_id, project_name):
        resolved.append((tenant_id, project_name))
        provider = TracerProvider()
        exporter = exporters.setdefault(tenant_id, InMemorySpanExporter())
        provider.add_span_processor(SimpleSpanProcessor(exporter))
        return provider.get_tracer("probe")


runtime_main.get_telemetry_manager = lambda: _TenantTracers()


class _ModuleStarts(BaseCallback):
    def __init__(self):
        self.inputs = []

    def on_module_start(self, call_id, instance, inputs):
        self.inputs.append(inputs)


class _Echo(dspy.Module):
    def forward(self, text):
        return text


starts = _ModuleStarts()
echo = _Echo()
echo.callbacks = [starts]
barrier = threading.Barrier(2)
answers = {}


def run(tenant_id):
    barrier.wait()
    with tenant_span_context(tenant_id):
        answers[tenant_id] = echo(text=tenant_id)


threads = [threading.Thread(target=run, args=(t,)) for t in ("acme:prod", "globex:dev")]
for thread in threads:
    thread.start()
for thread in threads:
    thread.join()
answers["no tenant"] = echo(text="no tenant")

print(json.dumps({
    "answers": answers,
    "callback_inputs": sorted(i["kwargs"]["text"] for i in starts.inputs),
    "resolved": sorted(resolved),
    "spans": {
        tenant_id: [span.name for span in exporter.get_finished_spans()]
        for tenant_id, exporter in sorted(exporters.items())
    },
}))
"""


def test_runtime_bootstrap_routes_dspy_spans_per_tenant_and_keeps_callbacks():
    """With OPENINFERENCE_DSPY=1 the runtime instruments DSPy once at import.

    Each DSPy span goes to the tracer resolved for the tenant in scope, two
    tenants calling concurrently each get only their own span, a call with no
    tenant files nothing, and DSPy's callback dispatch still runs.
    """
    import json
    import subprocess

    env = {**os.environ, "OPENINFERENCE_DSPY": "1"}
    completed = subprocess.run(
        [sys.executable, "-c", _DSPY_BOOTSTRAP_PROBE],
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    probe = json.loads(completed.stdout.strip().splitlines()[-1])

    assert probe == {
        "answers": {
            "acme:prod": "acme:prod",
            "globex:dev": "globex:dev",
            "no tenant": "no tenant",
        },
        "callback_inputs": ["acme:prod", "globex:dev", "no tenant"],
        "resolved": [["acme:prod", None], ["globex:dev", None]],
        "spans": {
            "acme:prod": ["_Echo.forward"],
            "globex:dev": ["_Echo.forward"],
        },
    }
