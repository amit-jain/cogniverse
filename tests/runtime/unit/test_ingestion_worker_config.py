from __future__ import annotations

from pathlib import Path

import pytest

from cogniverse_foundation.config.manager import ConfigManager
from cogniverse_foundation.config.unified_config import SystemConfig
from cogniverse_runtime.ingestion_worker import worker
from tests.utils.memory_store import InMemoryConfigStore

SCHEMAS_DIR = Path(__file__).resolve().parents[3] / "configs" / "schemas"


def _install_context_dependencies(monkeypatch, urls: dict[str, str]):
    """A real ConfigManager whose store persists ``urls`` as discovery."""
    from cogniverse_core.schemas import filesystem_loader
    from cogniverse_foundation.config import utils

    store = InMemoryConfigStore()
    ConfigManager(store=store).set_system_config(
        SystemConfig(inference_service_urls=dict(urls))
    )
    manager = ConfigManager(store=store)
    schema_loader = object()
    graph_factory_calls = []
    loader_paths = []

    def _loader(path):
        loader_paths.append(path)
        return schema_loader

    monkeypatch.setattr(utils, "create_default_config_manager", lambda: manager)
    monkeypatch.setattr(filesystem_loader, "FilesystemSchemaLoader", _loader)
    monkeypatch.setattr(
        worker,
        "_ensure_graph_manager_factory",
        lambda config_manager, loader: graph_factory_calls.append(
            (config_manager, loader)
        ),
    )
    return manager, schema_loader, graph_factory_calls, loader_paths


@pytest.mark.unit
@pytest.mark.ci_fast
def test_worker_installs_exact_inference_urls_before_building_graph_context(
    monkeypatch,
):
    parse_calls = []

    def _parse(raw):
        parse_calls.append(raw)
        return {
            "denseon": "http://denseon:8000",
            "vllm_asr": "https://asr.modal.run",
        }

    monkeypatch.setattr(worker, "parse_inference_service_urls", _parse)
    monkeypatch.setenv("REDIS_URL", "redis://worker:6379/0")
    monkeypatch.setenv(
        "INFERENCE_SERVICE_URLS",
        '{"denseon":"http://denseon:8000","vllm_asr":"https://asr.modal.run/"}',
    )
    config = worker.WorkerConfig()
    monkeypatch.setenv(
        "INFERENCE_SERVICE_URLS",
        '{"denseon":"http://changed-after-startup:9000"}',
    )
    manager, schema_loader, graph_factory_calls, loader_paths = (
        _install_context_dependencies(
            monkeypatch,
            {"stale": "http://stale:8000"},
        )
    )

    actual_manager, actual_loader = worker._prepare_job_context(
        config.inference_service_urls, schemas_dir=SCHEMAS_DIR
    )

    assert actual_manager is manager
    assert actual_loader is schema_loader
    assert parse_calls == [
        '{"denseon":"http://denseon:8000","vllm_asr":"https://asr.modal.run/"}'
    ]
    assert config.inference_service_urls == {
        "denseon": "http://denseon:8000",
        "vllm_asr": "https://asr.modal.run",
    }
    assert manager.get_system_config().inference_service_urls == {
        "denseon": "http://denseon:8000",
        "vllm_asr": "https://asr.modal.run",
    }
    assert (
        manager.get_system_config().inference_service_urls
        is not config.inference_service_urls
    )
    # The explicit endpoints are this process's; the persisted discovery
    # other readers of the store see is unchanged.
    assert ConfigManager(
        store=manager.store
    ).get_system_config().inference_service_urls == {"stale": "http://stale:8000"}
    assert graph_factory_calls == [(manager, schema_loader)]
    assert loader_paths == [SCHEMAS_DIR]


@pytest.mark.unit
@pytest.mark.ci_fast
def test_worker_preserves_persisted_inference_urls_when_environment_is_absent(
    monkeypatch,
):
    monkeypatch.setenv("REDIS_URL", "redis://worker:6379/0")
    monkeypatch.delenv("INFERENCE_SERVICE_URLS", raising=False)
    config = worker.WorkerConfig()
    monkeypatch.setenv(
        "INFERENCE_SERVICE_URLS",
        '{"lateon":"http://late-change:8000"}',
    )
    manager, schema_loader, graph_factory_calls, loader_paths = (
        _install_context_dependencies(
            monkeypatch,
            {"persisted": "http://persisted:8000"},
        )
    )

    actual_manager, actual_loader = worker._prepare_job_context(
        config.inference_service_urls, schemas_dir=SCHEMAS_DIR
    )

    assert actual_manager is manager
    assert actual_loader is schema_loader
    assert config.inference_service_urls is None
    assert manager.get_system_config().inference_service_urls == {
        "persisted": "http://persisted:8000"
    }
    assert graph_factory_calls == [(manager, schema_loader)]
    assert loader_paths == [SCHEMAS_DIR]


@pytest.mark.unit
@pytest.mark.ci_fast
def test_worker_accepts_pathed_endpoint_urls_exactly(monkeypatch):
    monkeypatch.setenv("REDIS_URL", "redis://worker:6379/0")
    monkeypatch.setenv(
        "INFERENCE_SERVICE_URLS",
        '{"denseon":"http://denseon:8000/v1"}',
    )

    config = worker.WorkerConfig()

    assert config.inference_service_urls == {"denseon": "http://denseon:8000/v1"}


@pytest.mark.unit
@pytest.mark.ci_fast
@pytest.mark.parametrize(
    ("raw", "message"),
    [
        ("not-json", r"^INFERENCE_SERVICE_URLS must be a valid JSON object$"),
        ("[]", r"^INFERENCE_SERVICE_URLS must be a JSON object$"),
        (
            '{"denseon":7}',
            r"^INFERENCE_SERVICE_URLS\['denseon'\] URL must be a string$",
        ),
        (
            '{"denseon":" http://denseon:8000"}',
            r"^INFERENCE_SERVICE_URLS\['denseon'\] URL must not contain whitespace$",
        ),
        (
            '{"denseon":"http://first:8000","denseon":"http://second:8000"}',
            r"^duplicate service name 'denseon'$",
        ),
    ],
)
def test_worker_rejects_malformed_inference_urls_before_graph_setup(
    monkeypatch,
    raw,
    message,
):
    context_calls = []
    monkeypatch.setenv("REDIS_URL", "redis://worker:6379/0")
    monkeypatch.setenv("INFERENCE_SERVICE_URLS", raw)
    monkeypatch.setattr(
        worker,
        "_prepare_job_context",
        lambda config: context_calls.append(config),
    )

    with pytest.raises(ValueError, match=message):
        worker.WorkerConfig()

    assert context_calls == []


def test_module_entrypoint_runs_the_imported_worker_module(monkeypatch):
    """``python -m cogniverse_runtime.ingestion_worker.worker`` executes the
    file a second time as ``__main__`` while the reaper imports the same file
    under its package name. The entrypoint must drive the imported module's
    ``run`` so the processor it builds raises the same ``GraphStageIncomplete``
    class the reaper's ``_process_job`` catches; a ``__main__`` copy turns a
    graph-stage retry into a terminal failure on every reaper re-drive."""
    import asyncio
    import runpy

    handed_over: list[tuple] = []

    def _capture(coro):
        handed_over.append((coro.cr_code, coro.cr_frame.f_globals))
        coro.close()

    monkeypatch.setattr(asyncio, "run", _capture)

    main_globals = runpy.run_module(
        "cogniverse_runtime.ingestion_worker.worker",
        run_name="__main__",
        alter_sys=False,
    )

    assert main_globals["__name__"] == "__main__"
    assert main_globals["GraphStageIncomplete"] is not worker.GraphStageIncomplete
    assert len(handed_over) == 1
    code, run_globals = handed_over[0]
    assert code is worker.run.__code__
    assert run_globals is vars(worker)
    assert run_globals["GraphStageIncomplete"] is worker.GraphStageIncomplete
