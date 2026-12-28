"""An optimization run's stages: the profile label stage that searches the
ground truth while the query encoders serve, the training stage that reads the
labels it saved, the triggered run's golden evaluation once serving is
restored, and the strategy distillation entry of a triggered run's result."""

import asyncio
import json
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from cogniverse_agents.optimizer.artifact_manager import ArtifactManager
from cogniverse_agents.optimizer.profile_selection_ground_truth import (
    PROFILE_SELECTION_GROUND_TRUTH_BLOB_KEY,
    PROFILE_SELECTION_GROUND_TRUTH_BLOB_KIND,
    canonicalize_profile_selection_ground_truth_rows,
)
from cogniverse_core.schemas.filesystem_loader import FilesystemSchemaLoader
from cogniverse_runtime import optimization_cli as oc
from tests.evaluation.fakes import InMemoryDatasetStore, StubTelemetryProvider

pytestmark = [pytest.mark.unit, pytest.mark.ci_fast]

TENANT = "acme:stages"
PROFILES = ["video_embeddinggemma2_sv_chunk_30s", "video_embeddinggemma2_sv_chunk_6s"]
UPLOADED_ROWS = [
    {"query": "robot welding a seam", "expected_videos": ["v_weld_01"]},
    {"query": "kite surfer jumping", "expected_videos": ["v_kite_02"]},
    {"query": "drone landing on a roof", "expected_videos": ["v_drone_03"]},
]
DATASET_ROWS = [
    {"query": "chef plating a dessert", "expected_videos": ["v_chef_04"]},
    {"query": "skater on a half pipe", "expected_videos": ["v_skate_05"]},
]
GROUND_TRUTH_DATASET = f"golden-{TENANT}"
SHIPPED_CONFIG = Path(__file__).resolve().parents[3] / "configs" / "config.json"
SCHEMAS_DIR = Path(__file__).resolve().parents[3] / "configs" / "schemas"


def _labels_for(rows, *, first_profile: int = 0, exclude_last: bool = False):
    """Labels a search over ``rows`` would derive: row i recovers on
    ``PROFILES[(first_profile + i) % 2]``; the last row is excluded when
    ``exclude_last``."""
    labeled = rows[:-1] if exclude_last else rows
    records = [
        {
            "query": row["query"],
            "expected_videos": list(row["expected_videos"]),
            "available_profiles": list(PROFILES),
            "selected_profile": PROFILES[(first_profile + index) % 2],
            "confidence": 1.0,
            "reasoning": (
                f"{PROFILES[(first_profile + index) % 2]} recovered "
                f"{row['expected_videos'][0]}"
            ),
            "example_id": f"span:profile-label:{index}",
        }
        for index, row in enumerate(labeled)
    ]
    exclusions = (
        [
            {
                "query": rows[-1]["query"],
                "reason": "no_profile_recovered_expected_videos",
                "position": len(rows) - 1,
            }
        ]
        if exclude_last
        else []
    )
    return oc.ProfileLabelDerivationResult(
        {record["query"]: record["selected_profile"] for record in records},
        records,
        exclusions,
    )


@pytest.fixture
def provider(monkeypatch):
    """A tenant whose telemetry datasets live in memory, behind the CLI's
    telemetry and config entry points."""
    from cogniverse_foundation.config.manager import ConfigManager
    from tests.utils.memory_store import InMemoryConfigStore

    provider = StubTelemetryProvider(InMemoryDatasetStore())
    telemetry_manager = SimpleNamespace(get_provider=lambda tenant_id: provider)
    monkeypatch.delenv("INFERENCE_SERVICE_URLS", raising=False)
    monkeypatch.setattr(
        "cogniverse_foundation.telemetry.manager.get_telemetry_manager",
        lambda *args, **kwargs: telemetry_manager,
    )
    monkeypatch.setattr(
        "cogniverse_foundation.config.utils.create_default_config_manager",
        lambda: ConfigManager(store=InMemoryConfigStore()),
    )
    monkeypatch.setattr(
        "cogniverse_synthetic.utils.profile_servability.tenant_usable_profile_names",
        lambda config_manager, tenant_id: list(PROFILES),
    )
    return provider


async def _upload_ground_truth(provider, rows=UPLOADED_ROWS) -> None:
    await ArtifactManager(provider, TENANT).save_blob(
        PROFILE_SELECTION_GROUND_TRUTH_BLOB_KIND,
        PROFILE_SELECTION_GROUND_TRUTH_BLOB_KEY,
        json.dumps(rows),
    )


async def _saved_labels(provider, run: str) -> str | None:
    return await ArtifactManager(provider, TENANT).load_blob(
        oc.PROFILE_LABELS_BLOB_KIND, run
    )


class _LabelSource:
    """The search boundary of the label stage: records what each call was
    handed and answers with the labels ``answer`` derives from its rows."""

    def __init__(self, answer):
        self.answer = answer
        self.calls: list[dict] = []

    def __call__(
        self,
        *,
        config,
        config_manager,
        tenant_id,
        candidate_profiles,
        schema_loader,
        ground_truth_rows,
    ):
        self.calls.append(
            {
                "tenant_id": tenant_id,
                "candidate_profiles": list(candidate_profiles),
                "schema_loader": (
                    type(schema_loader).__name__,
                    schema_loader.base_path,
                ),
                "ground_truth_rows": list(ground_truth_rows),
            }
        )
        return self.answer(ground_truth_rows)


class _TrainingRecorder:
    """Stands in for the DSPy compile of the training stage, which its own
    tests cover; records the labels each training was handed."""

    def __init__(self, *results):
        self.results = list(results)
        self.calls: list[dict] = []

    async def __call__(self, **kwargs):
        self.calls.append(kwargs)
        if self.results:
            return self.results.pop(0)
        return {"status": "success", "labels": dict(kwargs["label_source"])}


class TestProfileLabelStages:
    @pytest.mark.asyncio
    async def test_saved_labels_reach_training_unchanged(self, provider, monkeypatch):
        derived = _labels_for(UPLOADED_ROWS, exclude_last=True)
        label_source = _LabelSource(lambda rows: derived)
        training = _TrainingRecorder({"status": "success", "decision": "promote"})
        monkeypatch.setattr(oc, "_profile_selection_label_source", label_source)
        monkeypatch.setattr(oc, "_train_profile_selection", training)
        await _upload_ground_truth(provider)

        labeled = await oc.run_profile_labels(
            TENANT, "run-roundtrip", schemas_dir=SCHEMAS_DIR
        )
        saved = await _saved_labels(provider, "run-roundtrip")
        trained = await oc.run_profile_optimization(
            TENANT,
            "run-roundtrip",
            lookback_hours=6.0,
            embedder_url="http://embedder.test:8000",
            use_synthetic_data=False,
            max_rounds=4,
        )

        assert label_source.calls == [
            {
                "tenant_id": TENANT,
                "candidate_profiles": PROFILES,
                "schema_loader": ("FilesystemSchemaLoader", SCHEMAS_DIR),
                "ground_truth_rows": canonicalize_profile_selection_ground_truth_rows(
                    UPLOADED_ROWS
                ),
            }
        ]
        assert labeled == {
            "status": "labeled",
            "run": "run-roundtrip",
            "labeled_rows": 2,
            "labels_by_profile": {PROFILES[0]: 1, PROFILES[1]: 1},
            "label_exclusions": {
                "count": 1,
                "queries": ["drone landing on a roof"],
                "incomplete_comparison_rate": 0.0,
            },
        }
        assert json.loads(saved) == {
            "labels": {
                "robot welding a seam": PROFILES[0],
                "kite surfer jumping": PROFILES[1],
            },
            "records": list(derived.records),
            "exclusions": list(derived.exclusions),
        }
        assert trained == {"status": "success", "decision": "promote"}
        [call] = training.calls
        received = call.pop("label_source")
        assert type(received) is oc.ProfileLabelDerivationResult
        assert dict(received) == dict(derived)
        assert received.records == derived.records
        assert received.exclusions == derived.exclusions
        assert received.exclusions_by_reason == {
            "no_profile_recovered_expected_videos": 1
        }
        assert {
            key: value
            for key, value in call.items()
            if key
            not in ("artifact_manager", "telemetry_manager", "telemetry_provider")
        } == {
            "tenant_id": TENANT,
            "lookback_hours": 6.0,
            "embedder_url": "http://embedder.test:8000",
            "use_synthetic_data": False,
            "max_rounds": 4,
        }
        assert call["telemetry_provider"] is provider
        assert await _saved_labels(provider, "run-roundtrip") is None

    @pytest.mark.asyncio
    async def test_training_a_run_that_was_never_labeled_raises(self, provider):
        with pytest.raises(oc.ProfileLabelsMissingError) as raised:
            await oc.run_profile_optimization(TENANT, "never-labeled")

        assert str(raised.value) == (
            "No profile labels are saved for run 'never-labeled' of tenant "
            "'acme:stages'; its label stage (--stage labels --run never-labeled) "
            "runs before training."
        )

    @pytest.mark.asyncio
    async def test_a_refusal_is_saved_replayed_by_training_and_cleared(
        self, provider, monkeypatch
    ):
        label_source = _LabelSource(lambda rows: _labels_for(rows))
        training = _TrainingRecorder()
        monkeypatch.setattr(oc, "_profile_selection_label_source", label_source)
        monkeypatch.setattr(oc, "_train_profile_selection", training)
        skipped = {
            "status": "skipped",
            "reason": "profile_selection_ground_truth_missing",
            "retryable": False,
            "error": (
                "profile_selection_ground_truth is not configured for tenant "
                "acme:stages"
            ),
        }

        labeled = await oc.run_profile_labels(
            TENANT, "run-refused", schemas_dir=SCHEMAS_DIR
        )
        saved = await _saved_labels(provider, "run-refused")
        trained = await oc.run_profile_optimization(TENANT, "run-refused")

        assert labeled == skipped
        assert json.loads(saved) == {"refused": skipped}
        assert trained == skipped
        assert (label_source.calls, training.calls) == ([], [])
        assert await _saved_labels(provider, "run-refused") is None

    @pytest.mark.asyncio
    async def test_labels_survive_a_failed_training_until_one_succeeds(
        self, provider, monkeypatch
    ):
        derived = _labels_for(UPLOADED_ROWS)
        failed = {"status": "failed", "error": "teacher endpoint unreachable"}
        succeeded = {"status": "success", "decision": "keep"}
        training = _TrainingRecorder(failed, succeeded)
        monkeypatch.setattr(
            oc, "_profile_selection_label_source", _LabelSource(lambda rows: derived)
        )
        monkeypatch.setattr(oc, "_train_profile_selection", training)
        await _upload_ground_truth(provider)

        await oc.run_profile_labels(TENANT, "run-retried", schemas_dir=SCHEMAS_DIR)
        saved = await _saved_labels(provider, "run-retried")
        first = await oc.run_profile_optimization(TENANT, "run-retried")
        after_failure = await _saved_labels(provider, "run-retried")
        second = await oc.run_profile_optimization(TENANT, "run-retried")
        after_success = await _saved_labels(provider, "run-retried")

        assert (first, second) == (failed, succeeded)
        assert json.loads(saved)["labels"] == dict(derived)
        assert after_failure == saved
        assert after_success is None
        assert [dict(call["label_source"]) for call in training.calls] == [
            dict(derived),
            dict(derived),
        ]

    @pytest.mark.asyncio
    async def test_concurrent_label_stages_of_one_tenant_keep_their_own_labels(
        self, provider, monkeypatch
    ):
        await _upload_ground_truth(provider)
        await provider.datasets.create_dataset(
            name=GROUND_TRUTH_DATASET,
            data=pd.DataFrame(
                [
                    {
                        "input": {"query": row["query"]},
                        "output": {"expected_videos": row["expected_videos"]},
                    }
                    for row in DATASET_ROWS
                ]
            ),
        )
        barrier = threading.Barrier(2, timeout=10)
        lock = threading.Lock()
        inside = {"now": 0, "peak": 0}

        def derive_after_both_arrive(rows):
            with lock:
                inside["now"] += 1
                inside["peak"] = max(inside["peak"], inside["now"])
            barrier.wait()
            with lock:
                inside["now"] -= 1
            first_profile = 1 if rows[0]["query"] == DATASET_ROWS[0]["query"] else 0
            return _labels_for(rows, first_profile=first_profile)

        label_source = _LabelSource(derive_after_both_arrive)
        training = _TrainingRecorder()
        monkeypatch.setattr(oc, "_profile_selection_label_source", label_source)
        monkeypatch.setattr(oc, "_train_profile_selection", training)

        uploaded, from_dataset = await asyncio.gather(
            oc.run_profile_labels(TENANT, "run-uploaded", schemas_dir=SCHEMAS_DIR),
            oc.run_profile_labels(
                TENANT,
                "run-dataset",
                ground_truth_dataset=GROUND_TRUTH_DATASET,
                schemas_dir=SCHEMAS_DIR,
            ),
        )
        trained_uploaded, trained_dataset = await asyncio.gather(
            oc.run_profile_optimization(TENANT, "run-uploaded"),
            oc.run_profile_optimization(TENANT, "run-dataset"),
        )

        assert (inside, barrier.broken) == ({"now": 0, "peak": 2}, False)
        assert (uploaded["run"], uploaded["labels_by_profile"]) == (
            "run-uploaded",
            {PROFILES[0]: 2, PROFILES[1]: 1},
        )
        assert (from_dataset["run"], from_dataset["labels_by_profile"]) == (
            "run-dataset",
            {PROFILES[1]: 1, PROFILES[0]: 1},
        )
        assert trained_uploaded == {
            "status": "success",
            "labels": {
                "robot welding a seam": PROFILES[0],
                "kite surfer jumping": PROFILES[1],
                "drone landing on a roof": PROFILES[0],
            },
        }
        assert trained_dataset == {
            "status": "success",
            "labels": {
                "chef plating a dessert": PROFILES[1],
                "skater on a half pipe": PROFILES[0],
            },
        }
        assert await _saved_labels(provider, "run-uploaded") is None
        assert await _saved_labels(provider, "run-dataset") is None

    @pytest.mark.asyncio
    async def test_a_store_that_fails_the_save_fails_the_label_stage(
        self, provider, monkeypatch
    ):
        monkeypatch.setattr(
            oc,
            "_profile_selection_label_source",
            _LabelSource(lambda rows: _labels_for(rows)),
        )
        await _upload_ground_truth(provider)

        async def refuse(name, data, metadata=None):
            raise ConnectionError(f"telemetry backend down writing {name}")

        monkeypatch.setattr(provider.datasets, "create_dataset", refuse)

        with pytest.raises(
            ConnectionError,
            match=r"telemetry backend down writing .*profile_labels.*run-unsaved",
        ):
            await oc.run_profile_labels(TENANT, "run-unsaved", schemas_dir=SCHEMAS_DIR)

        assert await _saved_labels(provider, "run-unsaved") is None
        with pytest.raises(oc.ProfileLabelsMissingError, match="'run-unsaved'"):
            await oc.run_profile_optimization(TENANT, "run-unsaved")


def _golden(mean_mrr: float, baseline_mrr: float | None):
    from cogniverse_runtime.quality_monitor import GoldenEvalResult

    return GoldenEvalResult(
        timestamp=datetime(2026, 11, 9, tzinfo=timezone.utc),
        tenant_id=TENANT,
        mean_mrr=mean_mrr,
        mean_ndcg=0.6,
        mean_precision_at_5=0.4,
        query_count=5,
        baseline_mrr=baseline_mrr,
    )


_TRIGGER_FRAME = pd.DataFrame(
    [
        {
            "agent": "search",
            "category": "high_scoring",
            "query": "red car",
            "score": 0.95,
        },
        {
            "agent": "search",
            "category": "high_scoring",
            "query": "blue van",
            "score": 0.5,
        },
        {
            "agent": "search",
            "category": "high_scoring",
            "query": "junk",
            "score": "n/a",
        },
        {
            "agent": "search",
            "category": "low_scoring",
            "query": "dark alley",
            "score": 0.9,
        },
    ]
)
_GROWTH = [
    {
        "query": "red car",
        "expected_videos": [],
        "ground_truth": "",
        "query_type": "live_traffic",
        "source": "quality_monitor",
    }
]
_PHOENIX = "http://phoenix.test:6006"


class TestTriggeredEvaluation:
    @pytest.fixture
    def config_manager(self, monkeypatch):
        from cogniverse_foundation.config.manager import ConfigManager
        from tests.utils.memory_store import InMemoryConfigStore

        monkeypatch.delenv("COGNIVERSE_CONFIG", raising=False)
        return ConfigManager(store=InMemoryConfigStore())

    @pytest.fixture
    def trigger_reads(self, monkeypatch):
        """The Phoenix read of the trigger dataset, answered in memory."""
        reads = []

        def trigger_frame(sync_client, trigger_dataset):
            reads.append(trigger_dataset)
            return _TRIGGER_FRAME.copy()

        monkeypatch.setattr(oc, "_trigger_frame", trigger_frame)
        return reads

    @pytest.fixture
    def monitor_calls(self, monkeypatch):
        from cogniverse_runtime.quality_monitor import QualityMonitor

        calls: list = []
        real_close = QualityMonitor.close

        async def update_baseline(self, golden_result):
            calls.append(("update_baseline", golden_result))

        async def grow_golden_set(self, new_queries):
            calls.append(("grow_golden_set", new_queries))

        async def close(self):
            calls.append(("close",))
            await real_close(self)

        monkeypatch.setattr(QualityMonitor, "update_baseline", update_baseline)
        monkeypatch.setattr(QualityMonitor, "grow_golden_set", grow_golden_set)
        monkeypatch.setattr(QualityMonitor, "close", close)
        return calls

    @pytest.mark.asyncio
    async def test_a_tenant_without_a_profile_for_a_golden_modality_is_skipped(
        self,
        provider,
        config_manager,
        trigger_reads,
        monitor_calls,
        monkeypatch,
        tmp_path,
    ):
        """The golden set holds a video row; the tenant selected no video
        profile, so nothing is searched on another modality's profile."""
        shipped = json.loads(SHIPPED_CONFIG.read_text())
        del shipped["backend"]["default_profiles"]["video"]
        del shipped["active_video_profile"]
        config_path = tmp_path / "config.json"
        config_path.write_text(json.dumps(shipped))
        monkeypatch.setenv("COGNIVERSE_CONFIG", str(config_path))
        await ArtifactManager(provider, TENANT).save_blob(
            "config",
            "golden_set_ground_truth",
            json.dumps(
                [
                    {
                        "query": "man lifting a barbell",
                        "expected_videos": ["v_lift"],
                        "modality": "video",
                        "set": "clips",
                    }
                ]
            ),
        )

        result = await oc.run_triggered_evaluation(
            TENANT,
            "trigger-ds",
            config_manager=config_manager,
            phoenix_endpoint=_PHOENIX,
        )

        assert result == {
            "status": "skipped",
            "reason": "search_profile_missing",
            "retryable": False,
            "error": (
                "tenant 'acme:stages' has no default profile selected for "
                "golden-set modalities ['video']"
            ),
        }
        assert monitor_calls == [("close",)]
        assert trigger_reads == ["trigger-ds"]

    @pytest.mark.asyncio
    async def test_a_tenant_without_a_golden_set_is_skipped(
        self, provider, config_manager, trigger_reads, monitor_calls
    ):
        """A tenant that never uploaded a golden set has nothing to score: the
        eval stage reports it skipped, so the run that trained and activated
        does not end failed."""
        result = await oc.run_triggered_evaluation(
            TENANT,
            "trigger-ds",
            config_manager=config_manager,
            phoenix_endpoint=_PHOENIX,
        )

        assert result == {
            "status": "skipped",
            "reason": "golden_set_missing",
            "retryable": False,
            "error": f"golden_set_ground_truth is not configured for tenant {TENANT}",
        }
        assert monitor_calls == [("close",)]
        assert trigger_reads == ["trigger-ds"]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("mean_mrr", "baseline_mrr", "baseline_updated"),
        [(0.7, 0.5, True), (0.4, 0.5, False), (0.5, 0.5, False), (0.3, None, True)],
        ids=["beats-baseline", "below-baseline", "ties-baseline", "first-baseline"],
    )
    async def test_the_baseline_moves_only_when_the_golden_mrr_beats_it(
        self,
        config_manager,
        trigger_reads,
        monitor_calls,
        monkeypatch,
        mean_mrr,
        baseline_mrr,
        baseline_updated,
    ):
        from cogniverse_foundation.config.utils import get_config
        from cogniverse_runtime.quality_monitor import QualityMonitor

        golden = _golden(mean_mrr, baseline_mrr)
        monitors = []

        async def evaluate_golden_set(self):
            monitors.append(
                {
                    "tenant_id": self.tenant_id,
                    "runtime_url": self.runtime_url,
                    "phoenix_http_endpoint": self.phoenix_http_endpoint,
                    "llm_base_url": self.llm_base_url,
                    "llm_model": self.llm_model,
                    "search_profiles": self.search_profiles,
                }
            )
            return golden

        monkeypatch.setattr(QualityMonitor, "evaluate_golden_set", evaluate_golden_set)

        result = await oc.run_triggered_evaluation(
            TENANT,
            "trigger-ds",
            config_manager=config_manager,
            phoenix_endpoint=_PHOENIX,
        )

        endpoint = (
            get_config(tenant_id=TENANT, config_manager=config_manager)
            .get_llm_config()
            .resolve("optimization")
        )
        shipped = json.loads(SHIPPED_CONFIG.read_text())
        assert monitors == [
            {
                "tenant_id": TENANT,
                "runtime_url": config_manager.get_system_config().agent_registry_url,
                "phoenix_http_endpoint": _PHOENIX,
                "llm_base_url": endpoint.api_base,
                "llm_model": endpoint.model,
                "search_profiles": {
                    modality: selection["profile"]
                    for modality, selection in shipped["backend"][
                        "default_profiles"
                    ].items()
                },
            }
        ]
        assert result == {
            "status": "success",
            "mrr": mean_mrr,
            "ndcg": 0.6,
            "precision_at_5": 0.4,
            "baseline_mrr": baseline_mrr,
            "baseline_updated": baseline_updated,
            "golden_set_growth": 1,
        }
        assert monitor_calls == (
            [("update_baseline", golden)] if baseline_updated else []
        ) + [("grow_golden_set", _GROWTH), ("close",)]
        assert trigger_reads == ["trigger-ds"]

    @pytest.mark.asyncio
    async def test_a_failing_golden_search_raises_after_closing_the_monitor(
        self, config_manager, trigger_reads, monitor_calls, monkeypatch
    ):
        from cogniverse_runtime.quality_monitor import QualityMonitor

        async def evaluate_golden_set(self):
            raise RuntimeError("runtime /search answered 503")

        monkeypatch.setattr(QualityMonitor, "evaluate_golden_set", evaluate_golden_set)

        with pytest.raises(RuntimeError, match=r"^runtime /search answered 503$"):
            await oc.run_triggered_evaluation(
                TENANT,
                "trigger-ds",
                config_manager=config_manager,
                phoenix_endpoint=_PHOENIX,
            )

        assert monitor_calls == [("close",)]


class TestStrategyDistillationEntry:
    """Mem0 over Vespa and the text embedder cannot run in a unit test; the
    memory manager's initialize, read and write are replaced at that boundary,
    and tests/runtime/integration/test_strategy_filter_roundtrip.py drives
    them for real."""

    _TRIGGER = pd.DataFrame(
        [
            {
                "agent": "search",
                "category": "high_scoring",
                "query": f"find the red car {i}",
                "score": 0.9,
                "output": json.dumps({"results": [1, 2, 3]}),
            }
            for i in range(5)
        ]
    )

    @pytest.mark.asyncio
    async def test_a_distillation_reports_how_many_strategies_it_stored(
        self, monkeypatch
    ):
        from cogniverse_core.memory.manager import Mem0MemoryManager
        from cogniverse_foundation.config.unified_config import (
            LLMEndpointConfig,
            SystemConfig,
        )

        tenant = f"distill:{uuid.uuid4().hex}"
        initialized: list[dict] = []
        stored: list[dict] = []

        def initialize(self, **kwargs):
            initialized.append(kwargs)
            self.memory = object()

        def get_all_memories(self, tenant_id, agent_name, **kwargs):
            return []

        def add_memory(self, content, tenant_id, agent_name, metadata=None, infer=True):
            stored.append(
                {"content": content, "agent_name": agent_name, "infer": infer}
            )
            return f"memory-{len(stored)}"

        monkeypatch.setattr(Mem0MemoryManager, "initialize", initialize)
        monkeypatch.setattr(Mem0MemoryManager, "get_all_memories", get_all_memories)
        monkeypatch.setattr(Mem0MemoryManager, "add_memory", add_memory)
        config_manager = object()

        result = await oc._distill_strategies(
            tenant_id=tenant,
            trigger_df=self._TRIGGER,
            system_config=SystemConfig(
                backend_url="http://vespa.test",
                backend_port=8080,
                inference_service_urls={"vllm_omni_embed": "http://embedder.test:8000"},
            ),
            llm_endpoint=LLMEndpointConfig(
                model="openai/distiller", api_base="http://lm.test:8000/v1"
            ),
            config_manager=config_manager,
            schemas_dir=SCHEMAS_DIR,
        )

        assert result == {
            "strategy_distillation": {"status": "success", "strategies_distilled": 2}
        }
        assert {(row["agent_name"], row["content"]) for row in stored} == {
            (
                "_strategy_store_search_agent",
                "I prefer the following approach for search_agent: Object queries "
                "(what, show, find) perform well with current search configuration "
                "(100% score above threshold). I use this when Query contains "
                "object keywords.",
            ),
            (
                "_strategy_store_search_agent",
                "I prefer the following approach for search_agent: High-scoring "
                "searches return an average of 3 results. Adjust top_k "
                "accordingly. I use this when Configuring search result count.",
            ),
        }
        [kwargs] = initialized
        schema_loader = kwargs.pop("schema_loader")
        assert type(schema_loader) is FilesystemSchemaLoader
        assert schema_loader.base_path == SCHEMAS_DIR
        assert kwargs == {
            "backend_host": "http://vespa.test",
            "backend_port": 8080,
            "llm_model": "openai/distiller",
            "embedding_model": "google/embeddinggemma-2",
            "llm_base_url": "http://lm.test:8000/v1",
            "embedder_base_url": "http://embedder.test:8000",
            "config_manager": config_manager,
        }
        assert oc._run_failed({"search": {"status": "success"}, **result}) is False

    @pytest.mark.asyncio
    async def test_a_failed_distillation_fails_the_triggered_run(self):
        from cogniverse_foundation.config.unified_config import (
            LLMEndpointConfig,
            SystemConfig,
        )

        result = await oc._distill_strategies(
            tenant_id="acme:alice",
            trigger_df=self._TRIGGER,
            system_config=SystemConfig(
                backend_url="http://vespa.test",
                backend_port=8080,
                inference_service_urls={},
            ),
            llm_endpoint=LLMEndpointConfig(
                model="openai/distiller", api_base="http://lm.test:8000/v1"
            ),
            config_manager=None,
            schemas_dir=SCHEMAS_DIR,
        )

        assert result == {
            "strategy_distillation": {
                "status": "failed",
                "error": (
                    "TextEmbedderNotDeployedError: google/embeddinggemma-2 embeds "
                    "text and is served by the 'vllm_omni_embed' inference "
                    "service, which is not deployed. Available: []"
                ),
            }
        }
        assert oc._run_failed({"search": {"status": "success"}, **result}) is True
