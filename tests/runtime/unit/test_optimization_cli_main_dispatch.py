"""optimization_cli.main() branch dispatch + exit-code contract.

Argo CronWorkflow steps key success/failure off main()'s process exit code, so
each --mode must (1) canonicalize the tenant id once before dispatch, (2) call
the one worker its branch selects with the parsed args, and (3) exit 1 when the
worker result reports failure else 0. Only rollback / ab-compare / egress-netpol
were driven through the real main() (via subprocess); these pin the other modes'
dispatch wiring with the workers stubbed so no Argo/Phoenix/Vespa/LM is touched.
"""

from __future__ import annotations

import inspect
import json
import sys
from pathlib import Path

import pytest

from cogniverse_runtime import optimization_cli as oc
from cogniverse_runtime.optimization_options import (
    ModuleRunOptions,
    RouterAdapterRunOptions,
    SyntheticRunOptions,
)

pytestmark = [pytest.mark.unit, pytest.mark.ci_fast]


@pytest.fixture(autouse=True)
def _no_ambient_schemas_dir(monkeypatch):
    monkeypatch.delenv("COGNIVERSE_SCHEMAS_DIR", raising=False)


class _Recorder:
    """Stub worker that records its call args and returns a controlled result.

    main() invokes each worker as ``asyncio.run(worker(...))``, so ``__call__``
    records synchronously and hands back a coroutine for asyncio.run to await.
    """

    def __init__(self, result):
        self._result = result
        self.calls = 0
        self.args: tuple = ()
        self.kwargs: dict = {}

    def __call__(self, *args, **kwargs):
        self.calls += 1
        self.args = args
        self.kwargs = kwargs
        return self._coro()

    async def _coro(self):
        return self._result


class _NoisyRecorder(_Recorder):
    """Worker stub that prints to stdout before returning a result."""

    def __init__(self, result, noise: str = "setup noise"):
        super().__init__(result)
        self.noise = noise

    async def _coro(self):
        print(self.noise)
        return self._result


class _NoisySyncRecorder:
    """Sync worker stub that prints to stdout before returning a result."""

    def __init__(self, result, noise: str = "setup noise"):
        self._result = result
        self.noise = noise
        self.calls = 0

    def __call__(self, *args, **kwargs):
        self.calls += 1
        print(self.noise)
        return self._result


_OK = {"status": "success"}
_FAIL = {"status": "error", "reason": "worker failed"}


def _run_main(monkeypatch, argv):
    monkeypatch.setattr(sys, "argv", ["optimization_cli.py", *argv])
    with pytest.raises(SystemExit) as exc:
        oc.main()
    return exc.value.code


# Modes whose branch calls run_*(tenant_id=..., lookback_hours=...) identically.
_LOOKBACK_MODES = [
    ("simba", "run_simba_optimization"),
    ("workflow", "run_workflow_learning"),
    ("gateway-thresholds", "run_gateway_thresholds_optimization"),
    ("online-routing-eval", "run_online_routing_evaluation"),
    ("llm-annotate", "run_llm_annotation"),
    ("online-eval", "run_online_evaluation"),
    ("profile", "run_profile_optimization"),
    ("entity-extraction", "run_entity_extraction_optimization"),
]


# Resolved at import, before any test monkeypatches a worker, so the
# expectation follows each worker's real signature instead of a transcribed
# list that drifts when a worker gains or loses the parameter.
_EMBEDDER_URL_WORKERS = frozenset(
    attr
    for _, attr in _LOOKBACK_MODES
    if "embedder_url" in inspect.signature(getattr(oc, attr)).parameters
)


_RUN = "run-7"


def _run_args(mode: str) -> list[str]:
    """The ``--run`` a mode whose training reads its run's saved labels needs."""
    return ["--run", _RUN] if mode in oc.LABELED_MODES else []


def _expected_lookback_kwargs(worker_attr: str, embedder_url: str | None):
    expected = {
        "tenant_id": "acme:acme",
        "lookback_hours": 2.5,
        "telemetry_otlp_endpoint": None,
    }
    if worker_attr in _EMBEDDER_URL_WORKERS:
        expected["embedder_url"] = embedder_url
    if worker_attr == "run_profile_optimization":
        expected["run"] = _RUN
    if worker_attr == "run_workflow_learning":
        expected["max_batches"] = None
        expected["schemas_dir"] = Path("configs/schemas")
    return expected


@pytest.mark.parametrize("mode,worker_attr", _LOOKBACK_MODES)
def test_lookback_mode_success_dispatch(monkeypatch, mode, worker_attr):
    rec = _Recorder(_OK)
    monkeypatch.setattr(oc, worker_attr, rec)
    code = _run_main(
        monkeypatch,
        [
            "--mode",
            mode,
            "--tenant-id",
            "acme",
            "--lookback-hours",
            "2.5",
            *_run_args(mode),
        ],
    )
    assert code == 0
    assert rec.calls == 1
    assert rec.args == ()
    assert rec.kwargs == _expected_lookback_kwargs(worker_attr, None)


@pytest.mark.parametrize("mode,worker_attr", _LOOKBACK_MODES)
def test_lookback_mode_forwards_embedder_url(monkeypatch, mode, worker_attr):
    """--embedder-url must reach the worker: it gates trainset capping and the
    embed_fn used for training selection (optimization_cli.py:1294,1313)."""
    rec = _Recorder(_OK)
    monkeypatch.setattr(oc, worker_attr, rec)
    code = _run_main(
        monkeypatch,
        [
            "--mode",
            mode,
            "--tenant-id",
            "acme",
            "--lookback-hours",
            "2.5",
            "--embedder-url",
            "http://embedder.test:8000",
            *_run_args(mode),
        ],
    )
    assert code == 0
    assert rec.calls == 1
    assert rec.args == ()
    assert rec.kwargs == _expected_lookback_kwargs(
        worker_attr, "http://embedder.test:8000"
    )


@pytest.mark.parametrize("mode,worker_attr", _LOOKBACK_MODES)
def test_lookback_mode_failure_result_exits_1(monkeypatch, mode, worker_attr):
    rec = _Recorder(_FAIL)
    monkeypatch.setattr(oc, worker_attr, rec)
    code = _run_main(
        monkeypatch,
        [
            "--mode",
            mode,
            "--tenant-id",
            "acme",
            "--lookback-hours",
            "1.0",
            *_run_args(mode),
        ],
    )
    assert code == 1
    assert rec.calls == 1
    assert rec.kwargs["tenant_id"] == "acme:acme"


def test_cleanup_success_dispatch(monkeypatch, tmp_path):
    monkeypatch.setenv("LOG_DIR", str(tmp_path / "logs"))
    monkeypatch.setenv("TEMP_DIR", str(tmp_path / "temp"))
    monkeypatch.setenv("LOG_RETENTION_DAYS", "12")
    monkeypatch.setenv("MEMORY_RETENTION_DAYS", "45")
    monkeypatch.setenv("TEMP_RETENTION_DAYS", "2")
    monkeypatch.setenv("CONFIG_KEEP_VERSIONS", "8")
    monkeypatch.setenv("DELETED_TENANT_RETENTION_DAYS", "3")
    monkeypatch.setenv("COGNIVERSE_SCHEMAS_DIR", "configs/schemas")
    rec = _Recorder(_OK)
    monkeypatch.setattr(oc, "run_cleanup", rec)
    code = _run_main(
        monkeypatch,
        [
            "--mode",
            "cleanup",
            "--tenant-id",
            "acme",
            "--log-retention-days",
            "5",
            "--memory-retention-days",
            "15",
        ],
    )
    assert code == 0
    assert rec.calls == 1
    assert rec.args == ("acme:acme", 5, 15)
    assert rec.kwargs == {
        "log_dir": str(tmp_path / "logs"),
        "temp_dir": str(tmp_path / "temp"),
        "temp_retention_days": 2,
        "schemas_dir": Path("configs/schemas"),
        "config_keep_versions": 8,
        "deleted_tenant_retention_days": 3,
    }


def test_cleanup_failure_result_exits_1(monkeypatch):
    rec = _Recorder(_FAIL)
    monkeypatch.setattr(oc, "run_cleanup", rec)
    code = _run_main(monkeypatch, ["--mode", "cleanup", "--tenant-id", "acme"])
    assert code == 1
    assert rec.args[0] == "acme:acme"


def test_cleanup_without_tenant_runs_global(monkeypatch):
    rec = _Recorder(_OK)
    monkeypatch.setattr(oc, "run_cleanup", rec)
    code = _run_main(monkeypatch, ["--mode", "cleanup"])
    assert code == 0
    assert rec.calls == 1
    # cleanup is tenant-optional: omitted --tenant-id runs globally with None.
    assert rec.args == (None, 7, 30)


def test_monthly_reports_success_dispatch(monkeypatch):
    rec = _Recorder(_OK)
    monkeypatch.setattr(oc, "run_monthly_reports", rec)
    code = _run_main(
        monkeypatch,
        [
            "--mode",
            "monthly-reports",
            "--reports-output-dir",
            "/tmp/reports_x",
            "--lookback-hours",
            "3.0",
        ],
    )
    assert code == 0
    assert rec.calls == 1
    # monthly-reports is global: no tenant_id forwarded.
    assert rec.args == ()
    assert rec.kwargs == {
        "output_dir": "/tmp/reports_x",
        "lookback_hours": 3.0,
        "telemetry_otlp_endpoint": None,
        "schemas_dir": Path("configs/schemas"),
    }


def test_monthly_reports_failure_result_exits_1(monkeypatch):
    rec = _Recorder(_FAIL)
    monkeypatch.setattr(oc, "run_monthly_reports", rec)
    code = _run_main(monkeypatch, ["--mode", "monthly-reports"])
    assert code == 1
    assert rec.calls == 1


def test_triggered_success_dispatch(monkeypatch):
    rec = _Recorder(_OK)
    monkeypatch.setattr(oc, "run_triggered_optimization", rec)
    code = _run_main(
        monkeypatch,
        [
            "--mode",
            "triggered",
            "--tenant-id",
            "acme",
            "--agents",
            "search_agent, routing_agent",
            "--trigger-dataset",
            "trig_ds",
        ],
    )
    assert code == 0
    assert rec.calls == 1
    assert rec.kwargs == {
        "tenant_id": "acme:acme",
        "agents": ["search_agent", "routing_agent"],
        "trigger_dataset": "trig_ds",
        "telemetry_otlp_endpoint": None,
        "schemas_dir": Path("configs/schemas"),
    }


def test_triggered_failure_result_exits_1(monkeypatch):
    rec = _Recorder(_FAIL)
    monkeypatch.setattr(oc, "run_triggered_optimization", rec)
    code = _run_main(
        monkeypatch,
        [
            "--mode",
            "triggered",
            "--tenant-id",
            "acme",
            "--agents",
            "search_agent",
            "--trigger-dataset",
            "trig_ds",
        ],
    )
    assert code == 1
    assert rec.kwargs["tenant_id"] == "acme:acme"


def test_triggered_missing_args_exits_2(monkeypatch):
    rec = _Recorder(_OK)
    monkeypatch.setattr(oc, "run_triggered_optimization", rec)
    # No --agents / --trigger-dataset: argparse.error exits 2 before dispatch.
    code = _run_main(monkeypatch, ["--mode", "triggered", "--tenant-id", "acme"])
    assert code == 2
    assert rec.calls == 0


def test_synthetic_default_optimizers_dispatch(monkeypatch):
    rec = _Recorder(_OK)
    monkeypatch.setattr(oc, "run_synthetic_generation", rec)
    code = _run_main(monkeypatch, ["--mode", "synthetic", "--tenant-id", "acme"])
    assert code == 0
    assert rec.calls == 1
    assert rec.kwargs == {
        "tenant_id": "acme:acme",
        "optimizer_types": [
            "query_enhancement",
            "profile",
            "routing",
            "entity_extraction",
            "router_queries",
        ],
        "options": SyntheticRunOptions(),
        "telemetry_otlp_endpoint": None,
        "schemas_dir": Path("configs/schemas"),
    }


def test_synthetic_agents_override_optimizers(monkeypatch):
    rec = _Recorder(_OK)
    monkeypatch.setattr(oc, "run_synthetic_generation", rec)
    code = _run_main(
        monkeypatch,
        [
            "--mode",
            "synthetic",
            "--tenant-id",
            "acme",
            "--agents",
            "profile, routing",
        ],
    )
    assert code == 0
    assert rec.kwargs == {
        "tenant_id": "acme:acme",
        "optimizer_types": ["profile", "routing"],
        "options": SyntheticRunOptions(),
        "telemetry_otlp_endpoint": None,
        "schemas_dir": Path("configs/schemas"),
    }


def test_synthetic_options_reach_the_generator(monkeypatch):
    rec = _Recorder(_OK)
    monkeypatch.setattr(oc, "run_synthetic_generation", rec)
    code = _run_main(
        monkeypatch,
        [
            "--mode",
            "synthetic",
            "--tenant-id",
            "acme",
            "--agents",
            "profile",
            "--options",
            json.dumps(
                {
                    "count": 7,
                    "vespa_sample_size": 30,
                    "strategy": "entity_rich",
                    "max_profiles": 2,
                    "human_review": False,
                }
            ),
        ],
    )
    assert code == 0
    assert rec.kwargs == {
        "tenant_id": "acme:acme",
        "optimizer_types": ["profile"],
        "options": SyntheticRunOptions(
            count=7,
            vespa_sample_size=30,
            strategy="entity_rich",
            max_profiles=2,
            human_review=False,
        ),
        "telemetry_otlp_endpoint": None,
        "schemas_dir": Path("configs/schemas"),
    }


def test_workflow_iterations_cap_the_evaluation_batches(monkeypatch):
    rec = _Recorder(_OK)
    monkeypatch.setattr(oc, "run_workflow_learning", rec)
    code = _run_main(
        monkeypatch,
        [
            "--mode",
            "workflow",
            "--tenant-id",
            "acme",
            "--options",
            '{"max_iterations": 7}',
        ],
    )
    assert code == 0
    assert rec.kwargs == {
        "tenant_id": "acme:acme",
        "lookback_hours": 24.0,
        "telemetry_otlp_endpoint": None,
        "max_batches": 7,
        "schemas_dir": Path("configs/schemas"),
    }


@pytest.mark.parametrize("mode", ["routing", "unified"])
def test_module_modes_dispatch_with_their_options(monkeypatch, mode):
    rec = _Recorder(_OK)
    monkeypatch.setattr(oc, "run_module_optimization", rec)
    code = _run_main(
        monkeypatch,
        [
            "--mode",
            mode,
            "--tenant-id",
            "acme",
            "--lookback-hours",
            "3",
            "--embedder-url",
            "http://embedder.test",
            *_run_args(mode),
            "--options",
            json.dumps(
                {
                    "max_iterations": 12,
                    "use_synthetic_data": False,
                    "dataset_name": "golden-acme:acme",
                }
            ),
        ],
    )
    assert code == 0
    assert rec.kwargs == {
        "module": mode,
        "tenant_id": "acme:acme",
        "run": _RUN,
        "lookback_hours": 3.0,
        "options": ModuleRunOptions(
            max_iterations=12,
            use_synthetic_data=False,
            dataset_name="golden-acme:acme",
        ),
        "telemetry_otlp_endpoint": None,
        "embedder_url": "http://embedder.test",
        "schemas_dir": Path("configs/schemas"),
    }


@pytest.mark.parametrize(
    ("mode", "options", "message"),
    [
        ("synthetic", '{"count": 0}', "count"),
        ("synthetic", '{"strategy": "random"}', "strategy"),
        ("routing", '{"dataset_name": "golden-acme:acme"}', "use_synthetic_data"),
        ("simba", '{"count": 3}', "Mode 'simba' takes no options"),
        ("workflow", "not json", "Expecting value"),
        ("router-adapter", '{"epochs": 0}', "epochs"),
        ("router-adapter", '{"lora_rank": 8}', "lora_rank"),
        ("router-adapter", '{"question": "both"}', "question"),
    ],
)
def test_invalid_options_exit_2_before_dispatch(
    monkeypatch, capsys, mode, options, message
):
    rec = _Recorder(_OK)
    for attr in (
        "run_synthetic_generation",
        "run_module_optimization",
        "run_simba_optimization",
        "run_workflow_learning",
        "run_router_adapter_training",
    ):
        monkeypatch.setattr(oc, attr, rec)
    code = _run_main(
        monkeypatch,
        ["--mode", mode, "--tenant-id", "acme", *_run_args(mode), "--options", options],
    )
    assert code == 2
    assert rec.calls == 0
    error = capsys.readouterr().err
    assert "error: --options: " in error
    assert message in error


@pytest.mark.parametrize(
    ("result", "expected_code"),
    [
        (
            {
                "status": "success",
                "results": {
                    "profile": {"status": "success"},
                    "workflow": {"status": "success"},
                },
            },
            0,
        ),
        (
            {
                "status": "success",
                "results": {
                    "profile": {"status": "success"},
                    "workflow": {"status": "no_data"},
                },
            },
            0,
        ),
        (
            {
                "status": "no_data",
                "results": {
                    "profile": {"status": "no_data"},
                    "workflow": {"status": "no_data"},
                },
            },
            0,
        ),
        (
            {
                "status": "success",
                "results": {
                    "profile": {"status": "success"},
                    "workflow": {"status": "failed", "error": "backend down"},
                },
            },
            1,
        ),
        (
            {
                "status": "success",
                "results": {
                    "profile": {"status": "success"},
                    "workflow": {"status": "error", "error": "invalid result"},
                },
            },
            1,
        ),
    ],
    ids=[
        "all-success",
        "success-and-no-data",
        "all-no-data",
        "nested-failed",
        "nested-error",
    ],
)
def test_synthetic_result_controls_process_exit(monkeypatch, result, expected_code):
    rec = _Recorder(result)
    monkeypatch.setattr(oc, "run_synthetic_generation", rec)
    code = _run_main(monkeypatch, ["--mode", "synthetic", "--tenant-id", "acme"])
    assert code == expected_code
    assert rec.kwargs["tenant_id"] == "acme:acme"


def test_missing_tenant_for_lookback_mode_exits_2(monkeypatch):
    rec = _Recorder(_OK)
    monkeypatch.setattr(oc, "run_simba_optimization", rec)
    # simba requires --tenant-id: main() calls parser.error -> exit 2.
    code = _run_main(monkeypatch, ["--mode", "simba"])
    assert code == 2
    assert rec.calls == 0


def test_batch_shaped_failure_result_exits_1(monkeypatch):
    # Result with no top-level status but a failed per-agent entry -> exit 1
    # (the _run_failed batch branch, distinct from the status branch above).
    rec = _Recorder({"search_agent": {"status": "failed"}, "routing_agent": {"ok": 1}})
    monkeypatch.setattr(oc, "run_profile_optimization", rec)
    code = _run_main(
        monkeypatch,
        [
            "--mode",
            "profile",
            "--tenant-id",
            "acme",
            "--lookback-hours",
            "1",
            "--run",
            _RUN,
        ],
    )
    assert code == 1
    assert rec.kwargs["run"] == _RUN


def test_non_dict_result_exits_0(monkeypatch):
    # A non-dict worker result is not a failure signal -> exit 0.
    rec = _Recorder(["report-1", "report-2"])
    monkeypatch.setattr(oc, "run_online_evaluation", rec)
    code = _run_main(
        monkeypatch,
        ["--mode", "online-eval", "--tenant-id", "acme", "--lookback-hours", "1"],
    )
    assert code == 0


@pytest.mark.parametrize(
    ("mode", "worker_attr", "argv", "recorder_cls"),
    [
        (
            "synthetic",
            "run_synthetic_generation",
            ["--mode", "synthetic", "--tenant-id", "acme"],
            _NoisyRecorder,
        ),
        (
            "profile",
            "run_profile_optimization",
            ["--mode", "profile", "--tenant-id", "acme", "--run", _RUN],
            _NoisyRecorder,
        ),
        (
            "cleanup",
            "run_cleanup",
            ["--mode", "cleanup"],
            _NoisyRecorder,
        ),
        (
            "monthly-reports",
            "run_monthly_reports",
            ["--mode", "monthly-reports"],
            _NoisyRecorder,
        ),
        (
            "egress-netpol",
            "run_egress_netpol",
            [
                "--mode",
                "egress-netpol",
                "--output-dir",
                "/tmp/cogniverse-egress-test",
                "--service-map",
                "vespa=cogniverse/vespa-service:8080",
            ],
            _NoisySyncRecorder,
        ),
    ],
    ids=[
        "synthetic",
        "profile",
        "cleanup",
        "monthly-reports",
        "egress-netpol",
    ],
)
def test_main_keeps_setup_stdout_off_stdout(
    monkeypatch, capfd, mode, worker_attr, argv, recorder_cls
):
    """Noisy setup output stays on stderr and stdout remains one JSON document."""
    rec = recorder_cls(_OK, noise=f"{mode} setup banner")
    monkeypatch.setattr(oc, worker_attr, rec)
    code = _run_main(monkeypatch, argv)
    assert code == 0

    captured = capfd.readouterr()
    assert json.loads(captured.out) == _OK
    assert captured.out.strip() == json.dumps(_OK, indent=2, default=str)
    assert f"{mode} setup banner" in captured.err


class TestConfigErrorExitsCleanly:
    """A configuration error (BACKEND_URL unset) exits 1 with a one-line
    ``Error:`` message — never a raw traceback."""

    def test_missing_backend_url_exits_with_clean_error(self, tmp_path):
        import os
        import subprocess
        import sys as _sys

        outcome = tmp_path / "outcome.json"

        env = {
            k: v
            for k, v in os.environ.items()
            if k not in ("BACKEND_URL", "BACKEND_PORT")
        }
        result = subprocess.run(
            [
                _sys.executable,
                "-m",
                "cogniverse_runtime.optimization_cli",
                "--mode",
                "cleanup",
                "--tenant-id",
                "acme:acme",
                "--outcome-file",
                str(outcome),
            ],
            capture_output=True,
            text=True,
            env=env,
            timeout=180,
        )
        assert result.returncode == 1
        assert "Error:" in result.stderr
        assert "Traceback" not in result.stderr
        # The outcome names the same configuration error, with its type.
        message = result.stderr.strip().splitlines()[-1].removeprefix("Error: ")
        assert json.loads(outcome.read_text()) == {
            "status": "failed",
            "error": f"CleanupRootError: {message}",
        }
        assert message == "log_dir: an explicit directory is required"


_EMBEDDER_URL = "http://cogniverse-vllm-omni-embed:8000"


@pytest.mark.parametrize("mode,worker_attr", _LOOKBACK_MODES)
def test_lookback_mode_derives_embedder_url_from_inference_service_urls(
    monkeypatch, mode, worker_attr
):
    """The scheduled (Argo) path passes no --embedder-url; main() must hand the
    text model's INFERENCE_SERVICE_URLS entry to the worker, or any pool above
    trainset_cap fails with 'training selection requires --embedder-url'."""
    monkeypatch.setenv(
        "INFERENCE_SERVICE_URLS",
        json.dumps(
            {
                "vllm_omni_embed": _EMBEDDER_URL,
                "gliner": "http://cogniverse-gliner:8080",
            }
        ),
    )
    rec = _Recorder(_OK)
    monkeypatch.setattr(oc, worker_attr, rec)
    code = _run_main(
        monkeypatch,
        [
            "--mode",
            mode,
            "--tenant-id",
            "acme",
            "--lookback-hours",
            "2.5",
            *_run_args(mode),
        ],
    )
    assert code == 0
    assert rec.calls == 1
    assert rec.kwargs == _expected_lookback_kwargs(worker_attr, _EMBEDDER_URL)


@pytest.mark.parametrize("mode,worker_attr", _LOOKBACK_MODES)
def test_explicit_embedder_url_overrides_inference_service_urls(
    monkeypatch, mode, worker_attr
):
    monkeypatch.setenv(
        "INFERENCE_SERVICE_URLS", json.dumps({"vllm_omni_embed": _EMBEDDER_URL})
    )
    rec = _Recorder(_OK)
    monkeypatch.setattr(oc, worker_attr, rec)
    code = _run_main(
        monkeypatch,
        [
            "--mode",
            mode,
            "--tenant-id",
            "acme",
            "--lookback-hours",
            "2.5",
            "--embedder-url",
            "http://embedder.test:8000",
            *_run_args(mode),
        ],
    )
    assert code == 0
    assert rec.calls == 1
    assert rec.kwargs == _expected_lookback_kwargs(
        worker_attr, "http://embedder.test:8000"
    )


@pytest.mark.parametrize("mode,worker_attr", _LOOKBACK_MODES)
def test_inference_service_urls_without_the_text_model_leaves_embedder_url_unset(
    monkeypatch, mode, worker_attr
):
    monkeypatch.setenv(
        "INFERENCE_SERVICE_URLS",
        json.dumps({"gliner": "http://cogniverse-gliner:8080"}),
    )
    rec = _Recorder(_OK)
    monkeypatch.setattr(oc, worker_attr, rec)
    code = _run_main(
        monkeypatch,
        [
            "--mode",
            mode,
            "--tenant-id",
            "acme",
            "--lookback-hours",
            "2.5",
            *_run_args(mode),
        ],
    )
    assert code == 0
    assert rec.calls == 1
    assert rec.kwargs == _expected_lookback_kwargs(worker_attr, None)


def test_cleanup_resolves_environment_once(monkeypatch, tmp_path):
    import os
    from collections import Counter

    values = {
        "LOG_DIR": str(tmp_path / "logs"),
        "TEMP_DIR": str(tmp_path / "temp"),
        "LOG_RETENTION_DAYS": "9",
        "MEMORY_RETENTION_DAYS": "42",
        "TEMP_RETENTION_DAYS": "3",
        "COGNIVERSE_SCHEMAS_DIR": "configs/schemas",
        "CONFIG_KEEP_VERSIONS": "6",
        "DELETED_TENANT_RETENTION_DAYS": "11",
    }
    for key, value in values.items():
        monkeypatch.setenv(key, value)
    reads = Counter()
    original_get = os.environ.get

    def counted_get(key, *args):
        if key in values:
            reads[key] += 1
        return original_get(key, *args)

    rec = _Recorder(_OK)
    monkeypatch.setattr(os.environ, "get", counted_get)
    monkeypatch.setattr(oc, "run_cleanup", rec)
    assert _run_main(monkeypatch, ["--mode", "cleanup"]) == 0
    assert rec.args == (None, 9, 42)
    assert rec.kwargs == {
        "log_dir": values["LOG_DIR"],
        "temp_dir": values["TEMP_DIR"],
        "temp_retention_days": 3,
        "schemas_dir": Path("configs/schemas"),
        "config_keep_versions": 6,
        "deleted_tenant_retention_days": 11,
    }
    assert reads == dict.fromkeys(values, 1)


_MIXED = {
    "status": "success",
    "results": {
        "profile": {"status": "success", "examples_generated": 2},
        "routing": {"status": "failed", "error": "backend down"},
    },
}


@pytest.mark.parametrize(
    ("result", "expected_code"), [(_OK, 0), (_MIXED, 1)], ids=["success", "mixed"]
)
def test_outcome_file_holds_the_printed_document(
    monkeypatch, capfd, tmp_path, result, expected_code
):
    """Argo keeps the outcome file as the step's output parameter, failed
    steps included, so a mixed run's per-optimizer results survive its exit 1."""
    outcome = tmp_path / "outcome.json"
    monkeypatch.setattr(oc, "run_synthetic_generation", _Recorder(result))
    code = _run_main(
        monkeypatch,
        ["--mode", "synthetic", "--tenant-id", "acme", "--outcome-file", str(outcome)],
    )

    printed = capfd.readouterr().out
    assert (code, outcome.read_text(), json.loads(printed)) == (
        expected_code,
        json.dumps(result, indent=2, default=str),
        result,
    )


class _Raising(_Recorder):
    async def _coro(self):
        raise RuntimeError("Vespa answered 503 for the backend sample")


def test_a_run_that_raises_records_why_in_the_outcome_file(monkeypatch, tmp_path):
    outcome = tmp_path / "outcome.json"
    monkeypatch.setattr(oc, "run_synthetic_generation", _Raising(None))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "optimization_cli.py",
            "--mode",
            "synthetic",
            "--tenant-id",
            "acme",
            "--outcome-file",
            str(outcome),
        ],
    )
    with pytest.raises(RuntimeError, match="Vespa answered 503"):
        oc.main()

    assert json.loads(outcome.read_text()) == {
        "status": "failed",
        "error": "RuntimeError: Vespa answered 503 for the backend sample",
    }


_ROUTER_STORAGE = "s3://cogniverse-adapters"
_ROUTER_CACHE = "/data/adapter-cache"
_OPEN_CORPUS = "s3://cogniverse-adapters/open-router-corpus"
_ROUTER_BASE = "/models/gliclass-v4-edge"


@pytest.fixture
def router_env(monkeypatch):
    """The adapter storage a router-adapter pod is given, and its base model
    resolved without touching a model cache."""
    monkeypatch.setenv("COGNIVERSE_ADAPTER_STORAGE_URI", _ROUTER_STORAGE)
    monkeypatch.setenv("COGNIVERSE_ADAPTER_CACHE", _ROUTER_CACHE)
    monkeypatch.setenv("COGNIVERSE_OPEN_CORPUS_URI", _OPEN_CORPUS)
    monkeypatch.setenv("COGNIVERSE_TRAINER_DEVICE", "cuda")
    resolved = []

    def pinned():
        resolved.append(_ROUTER_BASE)
        return _ROUTER_BASE

    monkeypatch.setattr(oc, "_pinned_router_base_model", pinned)
    return resolved


def test_router_adapter_dispatches_with_its_storage_base_and_options(
    monkeypatch, router_env
):
    rec = _Recorder({"status": "promote"})
    monkeypatch.setattr(oc, "run_router_adapter_training", rec)

    code = _run_main(
        monkeypatch,
        [
            "--mode",
            "router-adapter",
            "--tenant-id",
            "acme",
            "--options",
            json.dumps({"epochs": 3, "min_router_examples": 80}),
        ],
    )

    assert (code, rec.calls, router_env) == (0, 1, [_ROUTER_BASE])
    assert rec.kwargs == {
        "tenant_id": "acme:acme",
        "adapter_storage_uri": _ROUTER_STORAGE,
        "adapter_cache_dir": _ROUTER_CACHE,
        "open_corpus_uri": _OPEN_CORPUS,
        "device": "cuda",
        "base_model": _ROUTER_BASE,
        "schemas_dir": Path("configs/schemas"),
        "options": RouterAdapterRunOptions(epochs=3, min_router_examples=80),
        "telemetry_otlp_endpoint": None,
    }


def test_a_steps_run_reaches_the_trainer_with_its_question(monkeypatch, router_env):
    rec = _Recorder({"status": "keep"})
    monkeypatch.setattr(oc, "run_router_adapter_training", rec)

    code = _run_main(
        monkeypatch,
        [
            "--mode",
            "router-adapter",
            "--tenant-id",
            "__system__",
            "--options",
            json.dumps({"question": "steps"}),
        ],
    )

    assert (code, rec.calls) == (0, 1)
    assert (rec.kwargs["tenant_id"], rec.kwargs["options"]) == (
        "__system__",
        RouterAdapterRunOptions(question="steps"),
    )


def test_a_router_run_that_names_no_rate_trains_at_the_measured_one():
    from cogniverse_runtime.optimization_options import ROUTER_ADAPTER_LEARNING_RATE

    assert ROUTER_ADAPTER_LEARNING_RATE == 5e-5
    assert RouterAdapterRunOptions().model_dump(exclude_none=True) == {
        "question": "source",
        "learning_rate": 5e-5,
    }
    assert RouterAdapterRunOptions(
        question="steps", learning_rate=2e-4, epochs=2
    ).model_dump(exclude_none=True, exclude={"question"}) == {
        "learning_rate": 2e-4,
        "epochs": 2,
    }


@pytest.mark.parametrize("status", ["promote", "keep", "reject", "pending_approval"])
def test_every_router_adapter_decision_exits_0(monkeypatch, router_env, status):
    monkeypatch.setattr(
        oc, "run_router_adapter_training", _Recorder({"status": status})
    )

    code = _run_main(monkeypatch, ["--mode", "router-adapter", "--tenant-id", "acme"])

    assert code == 0


@pytest.mark.parametrize(
    "missing",
    [
        "COGNIVERSE_ADAPTER_STORAGE_URI",
        "COGNIVERSE_ADAPTER_CACHE",
        "COGNIVERSE_OPEN_CORPUS_URI",
        "COGNIVERSE_TRAINER_DEVICE",
    ],
)
def test_router_adapter_without_its_storage_records_why_before_any_work(
    monkeypatch, router_env, tmp_path, missing
):
    outcome = tmp_path / "outcome.json"
    rec = _Recorder({"status": "promote"})
    monkeypatch.setattr(oc, "run_router_adapter_training", rec)
    monkeypatch.delenv(missing)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "optimization_cli.py",
            "--mode",
            "router-adapter",
            "--tenant-id",
            "acme",
            "--outcome-file",
            str(outcome),
        ],
    )

    with pytest.raises(ValueError) as raised:
        oc.main()

    assert str(raised.value) == f"--mode router-adapter requires {missing}"
    assert json.loads(outcome.read_text()) == {
        "status": "failed",
        "error": f"ValueError: --mode router-adapter requires {missing}",
    }
    assert (rec.calls, router_env) == (0, [])


def test_a_run_refused_by_its_arguments_writes_no_outcome(monkeypatch, tmp_path):
    """An argument error exits 2 before any run; the step's outcome reads
    empty and the runtime names the step's exit instead."""
    outcome = tmp_path / "outcome.json"
    code = _run_main(monkeypatch, ["--mode", "simba", "--outcome-file", str(outcome)])
    assert (code, outcome.exists()) == (2, False)


def _argparse_error(capsys) -> str:
    return capsys.readouterr().err.splitlines()[-1]


def test_a_label_stage_for_a_mode_without_labels_exits_2(monkeypatch, capsys):
    rec = _Recorder(_OK)
    monkeypatch.setattr(oc, "run_simba_optimization", rec)
    monkeypatch.setattr(oc, "run_profile_labels", rec)
    code = _run_main(
        monkeypatch,
        ["--mode", "simba", "--tenant-id", "acme", "--stage", "labels", "--run", _RUN],
    )
    assert (code, rec.calls) == (2, 0)
    assert _argparse_error(capsys) == (
        "optimization_cli.py: error: --stage labels runs for modes "
        "['profile', 'routing', 'unified'], not 'simba'"
    )


def test_profile_training_without_a_run_exits_2(monkeypatch, capsys):
    rec = _Recorder(_OK)
    monkeypatch.setattr(oc, "run_profile_optimization", rec)
    code = _run_main(monkeypatch, ["--mode", "profile", "--tenant-id", "acme"])
    assert (code, rec.calls) == (2, 0)
    assert _argparse_error(capsys) == (
        "optimization_cli.py: error: --run is required for mode='profile'"
    )


def test_triggered_eval_stage_runs_the_golden_evaluation_only(monkeypatch):
    evaluation = _Recorder(_OK)
    training = _Recorder(_OK)
    monkeypatch.setattr(oc, "run_triggered_evaluation", evaluation)
    monkeypatch.setattr(oc, "run_triggered_optimization", training)
    code = _run_main(
        monkeypatch,
        [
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
    assert (code, evaluation.calls, training.calls) == (0, 1, 0)
    assert evaluation.args == ()
    assert evaluation.kwargs == {"tenant_id": "acme:acme", "trigger_dataset": "trig_ds"}


def test_profile_label_stage_labels_the_named_run(monkeypatch):
    labels = _Recorder({"status": "labeled", "run": _RUN})
    training = _Recorder(_OK)
    monkeypatch.setattr(oc, "run_profile_labels", labels)
    monkeypatch.setattr(oc, "run_profile_optimization", training)
    code = _run_main(
        monkeypatch,
        [
            "--mode",
            "profile",
            "--stage",
            "labels",
            "--tenant-id",
            "acme",
            "--run",
            _RUN,
        ],
    )
    assert (code, labels.calls, training.calls) == (0, 1, 0)
    assert labels.args == ()
    assert labels.kwargs == {
        "tenant_id": "acme:acme",
        "run": _RUN,
        "telemetry_otlp_endpoint": None,
        "schemas_dir": Path("configs/schemas"),
    }


@pytest.mark.parametrize(
    ("mode", "options", "ground_truth_dataset"),
    [
        (
            "routing",
            '{"dataset_name": "golden-acme:acme", "use_synthetic_data": false}',
            "golden-acme:acme",
        ),
        ("unified", "", None),
    ],
)
def test_module_label_stage_labels_from_the_named_dataset(
    monkeypatch, mode, options, ground_truth_dataset
):
    labels = _Recorder({"status": "labeled", "run": _RUN})
    training = _Recorder(_OK)
    monkeypatch.setattr(oc, "run_profile_labels", labels)
    monkeypatch.setattr(oc, "run_module_optimization", training)
    code = _run_main(
        monkeypatch,
        [
            "--mode",
            mode,
            "--stage",
            "labels",
            "--tenant-id",
            "acme",
            "--run",
            _RUN,
            "--options",
            options,
        ],
    )
    assert (code, labels.calls, training.calls) == (0, 1, 0)
    assert labels.kwargs == {
        "tenant_id": "acme:acme",
        "run": _RUN,
        "telemetry_otlp_endpoint": None,
        "ground_truth_dataset": ground_truth_dataset,
        "schemas_dir": Path("configs/schemas"),
    }


def test_a_failed_label_stage_exits_1(monkeypatch):
    failed = {
        "status": "failed",
        "reason": "retrieval_exclusion_rate_exceeded",
        "retryable": True,
    }
    monkeypatch.setattr(oc, "run_profile_labels", _Recorder(failed))
    code = _run_main(
        monkeypatch,
        [
            "--mode",
            "profile",
            "--stage",
            "labels",
            "--tenant-id",
            "acme",
            "--run",
            _RUN,
        ],
    )
    assert code == 1


_SCHEMAS_DIR_DISPATCH = [
    (
        "run_triggered_optimization",
        [
            "--mode",
            "triggered",
            "--tenant-id",
            "acme",
            "--agents",
            "search_agent",
            "--trigger-dataset",
            "trig_ds",
        ],
    ),
    ("run_monthly_reports", ["--mode", "monthly-reports"]),
    (
        "run_profile_labels",
        [
            "--mode",
            "profile",
            "--stage",
            "labels",
            "--tenant-id",
            "acme",
            "--run",
            _RUN,
        ],
    ),
    (
        "run_profile_labels",
        [
            "--mode",
            "routing",
            "--stage",
            "labels",
            "--tenant-id",
            "acme",
            "--run",
            _RUN,
        ],
    ),
    ("run_synthetic_generation", ["--mode", "synthetic", "--tenant-id", "acme"]),
    ("run_cleanup", ["--mode", "cleanup"]),
    ("run_workflow_learning", ["--mode", "workflow", "--tenant-id", "acme"]),
    (
        "run_module_optimization",
        ["--mode", "unified", "--tenant-id", "acme", "--run", _RUN],
    ),
]
_SCHEMAS_DIR_DISPATCH_IDS = [
    "triggered",
    "monthly-reports",
    "profile-labels",
    "routing-labels",
    "synthetic",
    "cleanup",
    "workflow",
    "unified",
]


@pytest.mark.parametrize(
    ("worker_attr", "argv"), _SCHEMAS_DIR_DISPATCH, ids=_SCHEMAS_DIR_DISPATCH_IDS
)
def test_schemas_dir_from_environment_reaches_the_run(monkeypatch, worker_attr, argv):
    monkeypatch.setenv("COGNIVERSE_SCHEMAS_DIR", "/srv/cogniverse/schemas")
    rec = _Recorder(_OK)
    monkeypatch.setattr(oc, worker_attr, rec)
    assert _run_main(monkeypatch, argv) == 0
    assert (rec.calls, rec.kwargs["schemas_dir"]) == (
        1,
        Path("/srv/cogniverse/schemas"),
    )


@pytest.mark.parametrize(
    ("worker_attr", "argv"), _SCHEMAS_DIR_DISPATCH, ids=_SCHEMAS_DIR_DISPATCH_IDS
)
def test_schemas_dir_defaults_to_the_repository_schemas(monkeypatch, worker_attr, argv):
    rec = _Recorder(_OK)
    monkeypatch.setattr(oc, worker_attr, rec)
    assert _run_main(monkeypatch, argv) == 0
    assert (rec.calls, rec.kwargs["schemas_dir"]) == (1, Path("configs/schemas"))


def test_router_adapter_training_names_the_extra_it_needs(monkeypatch, tmp_path):
    import asyncio

    monkeypatch.setitem(sys.modules, "cogniverse_finetuning.orchestrator", None)

    with pytest.raises(RuntimeError) as raised:
        asyncio.run(
            oc.run_router_adapter_training(
                "acme:acme",
                base_model="knowledgator/gliclass-edge-v4.0",
                adapter_storage_uri="s3://adapters",
                adapter_cache_dir=str(tmp_path),
                schemas_dir=tmp_path,
            )
        )

    assert str(raised.value) == (
        "router adapter training needs cogniverse-runtime[finetuning]"
    )
    assert isinstance(raised.value.__cause__, ImportError)
