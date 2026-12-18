"""Dataset ground truth with Phoenix down raises, never reads as "no match".

Drives a real ``PhoenixEvaluationProvider`` whose endpoint refuses
connections, so the failure comes from the real client, not a stand-in.
"""

from __future__ import annotations

import socket

import pytest

from cogniverse_evaluation.core.ground_truth import (
    DatasetGroundTruthStrategy,
    GroundTruthExtractionError,
)

pytestmark = [pytest.mark.integration, pytest.mark.ci_fast]


def _closed_port() -> int:
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    return port


class TestDatasetStrategyWithPhoenixDown:
    @pytest.fixture
    def dead_phoenix_provider(self):
        import cogniverse_foundation.telemetry.manager as telemetry_manager_module
        from cogniverse_evaluation.providers.registry import (
            get_evaluation_registry,
            set_evaluation_provider,
        )
        from cogniverse_foundation.telemetry.config import (
            BatchExportConfig,
            TelemetryConfig,
        )
        from cogniverse_foundation.telemetry.manager import TelemetryManager
        from cogniverse_foundation.telemetry.registry import get_telemetry_registry
        from cogniverse_telemetry_phoenix.evaluation.evaluation_provider import (
            PhoenixEvaluationProvider,
        )

        http = f"http://127.0.0.1:{_closed_port()}"
        grpc = f"http://127.0.0.1:{_closed_port()}"
        TelemetryManager.reset()
        get_telemetry_registry().clear_cache()
        get_evaluation_registry().clear_cache()
        telemetry_manager_module._telemetry_manager = TelemetryManager(
            config=TelemetryConfig(
                otlp_endpoint=grpc,
                provider_config={"http_endpoint": http, "grpc_endpoint": grpc},
                batch_config=BatchExportConfig(use_sync_export=True),
            )
        )
        provider = PhoenixEvaluationProvider()
        provider.initialize(
            {"tenant_id": "gt:fault", "http_endpoint": http, "grpc_endpoint": grpc}
        )
        set_evaluation_provider(provider)
        yield http
        TelemetryManager.reset()
        get_telemetry_registry().clear_cache()
        get_evaluation_registry().clear_cache()

    @pytest.mark.asyncio
    async def test_phoenix_down_raises_naming_the_dataset(self, dead_phoenix_provider):
        trace = {"query": "q", "metadata": {"dataset": "gt-fault-probe-dataset"}}

        with pytest.raises(GroundTruthExtractionError) as info:
            await DatasetGroundTruthStrategy().extract_ground_truth(trace)

        err = info.value
        assert err.strategy == "DatasetGroundTruthStrategy"
        assert type(err.__cause__).__name__ == "DatasetStoreUnavailableError"
        assert str(err) == (
            "DatasetGroundTruthStrategy ground truth extraction for query 'q' "
            "failed: DatasetStoreUnavailableError: dataset store at "
            f"{dead_phoenix_provider} could not answer for dataset "
            "'gt-fault-probe-dataset': ConnectError: [Errno 111] Connection refused"
        )
