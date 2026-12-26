"""
End-to-end fine-tuning orchestration.

Combines all components into a high-level API:
- Auto-selection (SFT vs DPO vs embedding)
- Dataset extraction from telemetry
- Synthetic generation with mandatory approval
- Training with LoRA (local or remote backend)
- Adapter registration
"""

import asyncio
import logging
import threading
from collections import Counter
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from functools import partial
from pathlib import Path
from typing import Any, Dict, List, Literal, Mapping, Optional, Sequence

import pandas as pd
from opentelemetry.trace import Status, StatusCode

from cogniverse_agents.approval.approval_storage import (
    validate_approved_dataset_record,
)
from cogniverse_core.adapters.inference import resolve_adapter_path
from cogniverse_core.approval.interfaces import approved_synthetic_dataset_name
from cogniverse_core.approval.training_schema import (
    APPROVED_SYNTHETIC_AGENT_TYPES,
    APPROVED_SYNTHETIC_OUTPUT_FIELDS,
    validate_approved_training_values,
)
from cogniverse_core.common.router_vocabulary import (
    ROUTER_CRITERIA,
    ROUTER_INSTRUCTION,
    STEPS_CRITERIA,
    STEPS_INSTRUCTION,
    WANTS_CRITERIA,
    WANTS_INSTRUCTION,
)
from cogniverse_finetuning.dataset.embedding_extractor import TripletExtractor
from cogniverse_finetuning.dataset.formatters import InstructionFormatter
from cogniverse_finetuning.dataset.method_selector import TrainingMethodSelector
from cogniverse_finetuning.dataset.open_router_corpus import (
    load_open_router_corpus,
    mirror_fetch,
    published_fetch,
)
from cogniverse_finetuning.dataset.preference_extractor import PreferencePairExtractor
from cogniverse_finetuning.dataset.router_dataset import (
    GateQuestion,
    RouterExample,
    group_split,
    read_router_gate,
    read_steps_gate,
    read_wants_gate,
    routed_examples,
    router_training_split,
    style_mix,
)
from cogniverse_finetuning.dataset.router_steps import (
    STEPS_WRITTEN_KINDS,
    load_written_steps,
    steps_examples,
)
from cogniverse_finetuning.dataset.router_wants import (
    WANTS_WRITTEN_KINDS,
    load_written_wants,
    wants_examples,
)
from cogniverse_finetuning.dataset.synthetic_reader import (
    load_approved_synthetic_examples,
    synthetic_examples_to_instruction,
)
from cogniverse_finetuning.dataset.trace_converter import (
    TraceToInstructionConverter,
    TraceToTrajectoryConverter,
)
from cogniverse_finetuning.evaluation.adapter_evaluator import (
    AdapterEvaluator,
    training_example_identity,
)
from cogniverse_finetuning.evaluation.promotion import (
    STEPS_GATE_MIN_RIGHT,
    WANTS_GATE_MIN_RIGHT,
    PromotionDecision,
    check_label_gate,
    check_router_gate,
    decide_promotion,
    router_thresholds,
)
from cogniverse_finetuning.training.backend import (
    LocalTrainingBackend,
    RemoteTrainingBackend,
    TrainingBackend,
    TrainingJobConfig,
)
from cogniverse_finetuning.training.classifier_trainer import (
    ClassifierFinetuner,
    RouterLabels,
    holdout_label_sets,
)
from cogniverse_foundation.common.tenant_utils import SYSTEM_TENANT_ID
from cogniverse_foundation.telemetry.manager import TelemetryManager
from cogniverse_foundation.telemetry.providers.base import (
    DatasetNotFoundError,
    TelemetryProvider,
)

logger = logging.getLogger(__name__)

_APPROVED_AGENT_OUTPUT_FIELDS = APPROVED_SYNTHETIC_OUTPUT_FIELDS
_APPROVED_AGENT_TYPES = APPROVED_SYNTHETIC_AGENT_TYPES
_FINALIZATION_TIMEOUT_S = 300.0


def _run_directory_name(config: "OrchestrationConfig", result) -> str:
    """The directory a training run created under ``config.output_dir``
    (``<method>_<agent or modality>_<timestamp>``); the adapter is that
    directory or inside it."""
    root = Path(config.output_dir).resolve()
    adapter = Path(result.adapter_path).resolve()
    if adapter == root or not adapter.is_relative_to(root):
        raise ValueError(
            f"adapter {result.adapter_path} is not inside a run directory under "
            f"output_dir {config.output_dir}"
        )
    return adapter.relative_to(root).parts[0]


async def _run_required_blocking(operation, *, context: str):
    try:
        return await asyncio.wait_for(
            asyncio.to_thread(operation), timeout=_FINALIZATION_TIMEOUT_S
        )
    except TimeoutError as error:
        raise TimeoutError(
            f"{context} timed out after {_FINALIZATION_TIMEOUT_S:g} seconds"
        ) from error
    except Exception as error:
        raise RuntimeError(f"{context} failed") from error


def _validated_list(
    record: Dict[str, Any],
    *,
    field: str,
    position: int,
) -> List[Any]:
    value = record.get(field)
    if not isinstance(value, list):
        raise ValueError(
            f"approved entity_extraction record at position {position} {field} "
            "must be a list"
        )
    return value


def _validate_entity_record(record: Dict[str, Any], position: int) -> None:
    query = record.get("query")
    if not isinstance(query, str) or not query.strip():
        raise ValueError(
            f"approved entity_extraction record at position {position} requires "
            "a non-empty query string"
        )

    entities = _validated_list(
        record,
        field="entities",
        position=position,
    )
    for entity_position, entity in enumerate(entities):
        if (
            not isinstance(entity, dict)
            or set(entity) != {"text", "type"}
            or not all(
                isinstance(entity[key], str) and entity[key].strip()
                for key in ("text", "type")
            )
        ):
            raise ValueError(
                f"approved entity_extraction record at position {position} entity "
                f"at position {entity_position} requires exactly non-empty text "
                "and type strings"
            )

    relationships = _validated_list(
        record,
        field="relationships",
        position=position,
    )
    for relationship_position, relationship in enumerate(relationships):
        if (
            not isinstance(relationship, dict)
            or set(relationship) != {"source", "target", "type"}
            or not all(
                isinstance(relationship[key], str) and relationship[key].strip()
                for key in ("source", "target", "type")
            )
        ):
            raise ValueError(
                f"approved entity_extraction record at position {position} "
                f"relationship at position {relationship_position} requires exactly "
                "non-empty source, target, and type strings"
            )


def _validate_approved_record(record: Dict[str, Any], position: int) -> str:
    if record.get("status") != "approved":
        raise ValueError(
            f"approved dataset record at position {position} requires status 'approved'"
        )

    agent_type = record.get("metadata.agent_type")
    if not isinstance(agent_type, str) or not agent_type.strip():
        raise ValueError(
            f"approved record at position {position} requires a non-empty "
            "metadata.agent_type string"
        )
    if agent_type not in _APPROVED_AGENT_TYPES:
        raise ValueError(
            f"approved dataset record at position {position} has unsupported "
            f"agent_type {agent_type!r}"
        )

    validate_approved_training_values(
        record,
        agent_type,
        context=f"approved {agent_type} record at position {position}",
    )

    if agent_type == "entity_extraction":
        _validate_entity_record(record, position)
        return agent_type

    query = record.get("query")
    if not isinstance(query, str) or not query.strip():
        raise ValueError(
            f"approved {agent_type} record at position {position} requires a "
            "non-empty query string"
        )
    output_field = _APPROVED_AGENT_OUTPUT_FIELDS[agent_type]
    output = record.get(output_field)
    if not isinstance(output, str) or not output.strip():
        raise ValueError(
            f"approved {agent_type} record at position {position} requires a "
            f"non-empty {output_field} string"
        )
    return agent_type


async def _load_approved_synthetic_examples(
    telemetry_provider: TelemetryProvider,
    *,
    tenant_id: str,
    agent_type: Optional[str],
) -> List[Dict[str, Any]]:
    if agent_type is None:
        return []
    dataset_name = approved_synthetic_dataset_name(tenant_id)
    context = f"tenant={tenant_id} agent_type={agent_type} dataset={dataset_name}"
    try:
        df = await telemetry_provider.datasets.get_dataset(name=dataset_name)
    except DatasetNotFoundError:
        return []
    except Exception as error:
        raise RuntimeError(
            f"Failed to load approved synthetic dataset for {context}"
        ) from error

    if df is None:
        error = TypeError(
            "approved synthetic dataset provider returned None; expected "
            "pandas DataFrame"
        )
        raise RuntimeError(
            f"Approved synthetic dataset provider returned no frame for {context}"
        ) from error
    if not isinstance(df, pd.DataFrame):
        error = TypeError(
            "approved synthetic dataset provider must return a pandas "
            f"DataFrame, got {type(df).__name__}"
        )
        raise RuntimeError(
            f"Malformed approved synthetic dataset for {context}"
        ) from error
    if df.empty:
        return []

    try:
        if "input" not in df.columns:
            raise ValueError(
                "non-empty approved synthetic dataset must contain an input column"
            )
        records = df["input"].tolist()
        invalid_positions = [
            position
            for position, record in enumerate(records)
            if not isinstance(record, dict)
        ]
        if invalid_positions:
            raise ValueError(
                "approved synthetic dataset input records must be "
                f"dictionaries: positions={invalid_positions}"
            )

        matching_records = []
        for position, record in enumerate(records):
            canonical_record = validate_approved_dataset_record(
                record,
                tenant_id=tenant_id,
                dataset_name=dataset_name,
                position=position,
            )
            record_agent_type = _validate_approved_record(
                canonical_record,
                position,
            )
            if record_agent_type == agent_type:
                matching_records.append(canonical_record)

        if not matching_records:
            return []
        return load_approved_synthetic_examples(
            pd.DataFrame({"input": matching_records}), agent_type
        )
    except Exception as error:
        raise RuntimeError(
            f"Malformed approved synthetic dataset for {context}"
        ) from error


def _generated_router_examples(rows: List[Dict[str, Any]]) -> List[RouterExample]:
    """Approved generated router queries as examples, grouped by source item."""
    from cogniverse_core.common.router_vocabulary import query_style

    return [
        RouterExample(
            query=row["query"],
            label=row["label"],
            source="generated",
            group=f"item:{row['source_item_id']}",
            style=query_style(row["query"]),
            origin=row["source_item_id"],
        )
        for row in rows
    ]


def router_gate_predictions(
    base_model: str,
    adapter_dir: Optional[str],
    questions: Sequence[GateQuestion],
    labels: RouterLabels,
    device: str,
) -> List[Dict[str, float]]:
    """Per gate question, the probability the router (the base model when
    ``adapter_dir`` is None) gives every router label. Blocks; call it off
    the event loop."""
    return ClassifierFinetuner.predict_sets(
        base_model,
        adapter_dir,
        [q.query for q in questions],
        [tuple(labels.criteria)] * len(questions),
        labels,
        device,
    )


def router_gate_right(
    predictions: Sequence[Mapping[str, float]], questions: Sequence[GateQuestion]
) -> List[bool]:
    """Per gate question, whether its source is one of the two labels the
    router ranks highest: the two sources a query it does not bind is
    searched in."""
    return [
        q.source in sorted(p, key=p.get, reverse=True)[:2]
        for p, q in zip(predictions, questions)
    ]


def validate_sft_dataset(dataset: List[Dict]) -> None:
    """
    Validate SFT dataset has required fields.

    Args:
        dataset: List of formatted SFT examples

    Raises:
        ValueError: If dataset is empty or missing required fields
    """
    if len(dataset) == 0:
        raise ValueError(
            "Cannot train with empty dataset. No training examples available after formatting."
        )

    required_fields = ["text"]
    for idx, item in enumerate(dataset):
        missing = [f for f in required_fields if f not in item]
        if missing:
            raise ValueError(
                f"Invalid SFT dataset at index {idx}: missing required fields {missing}. "
                f"Expected fields: {required_fields}, got: {list(item.keys())}"
            )


def validate_dpo_dataset(dataset: List[Dict]) -> None:
    """
    Validate DPO dataset has required fields.

    Args:
        dataset: List of formatted DPO preference pairs

    Raises:
        ValueError: If dataset is empty or missing required fields
    """
    if len(dataset) == 0:
        raise ValueError(
            "Cannot train with empty dataset. No preference pairs available after formatting."
        )

    required_fields = ["prompt", "chosen", "rejected"]
    for idx, item in enumerate(dataset):
        missing = [f for f in required_fields if f not in item]
        if missing:
            raise ValueError(
                f"Invalid DPO dataset at index {idx}: missing required fields {missing}. "
                f"Expected fields: {required_fields}, got: {list(item.keys())}"
            )


def validate_embedding_dataset(dataset: List[Dict]) -> None:
    """
    Validate embedding dataset has required fields.

    Args:
        dataset: List of formatted triplets

    Raises:
        ValueError: If dataset is empty or missing required fields
    """
    if len(dataset) == 0:
        raise ValueError(
            "Cannot train with empty dataset. No triplets available after formatting."
        )

    required_fields = ["anchor", "positive", "negative"]
    for idx, item in enumerate(dataset):
        missing = [f for f in required_fields if f not in item]
        if missing:
            raise ValueError(
                f"Invalid embedding dataset at index {idx}: missing required fields {missing}. "
                f"Expected fields: {required_fields}, got: {list(item.keys())}"
            )


@dataclass
class OrchestrationConfig:
    """Configuration for fine-tuning orchestration."""

    # Tenant and project
    tenant_id: str
    project: str

    # Model type
    model_type: Literal["llm", "embedding", "classifier"]

    # Agent type (for LLM; for the classifier router "gateway_router", its
    # source adapter, "gateway_steps", its steps adapter, or "gateway_wants",
    # its wants adapter)
    agent_type: Optional[
        Literal[
            "routing",
            "profile_selection",
            "entity_extraction",
            "gateway_router",
            "gateway_steps",
            "gateway_wants",
        ]
    ] = None

    # Modality (for embedding)
    modality: Optional[Literal["video", "image", "text"]] = None

    # Base model
    base_model: str = "HuggingFaceTB/SmolLM-135M"

    # Auto-selection thresholds
    min_sft_examples: int = 50
    min_dpo_pairs: int = 20
    min_triplets: int = 100  # For embeddings

    # Multi-turn conversation fine-tuning
    multi_turn: bool = False
    min_turns_per_session: int = 2
    system_prompt: str = "You are a helpful assistant."

    # Training config
    epochs: int = 3
    batch_size: int = 4
    learning_rate: float = 2e-4
    use_lora: bool = True
    backend: Literal["local", "remote"] = "local"
    backend_provider: str = (
        "modal"  # Used when backend="remote" (modal, sagemaker, azure_ml, etc.)
    )

    # Remote backend config (GPU, timeouts, etc.)
    gpu: str = "A10"
    gpu_count: int = 1
    cpu: int = 4
    memory: int = 16384
    timeout: int = 3600

    # Synthetic generation
    generate_synthetic: bool = True

    # Evaluation
    evaluate_after_training: bool = True  # Auto-evaluate adapter
    test_set_size: int = 50  # Number of test examples

    # Registry
    enable_registry: bool = True  # Register adapters in the registry
    adapter_version: str = "1.0.0"  # Version for registered adapter

    # Storage: a run publishes its adapter to
    # <adapter_storage_uri>/<tenant_id>/<run directory name>.
    adapter_storage_uri: Optional[str] = None  # hf://org/repo, s3://bucket, file://
    hf_token: Optional[str] = None  # HuggingFace token for hf:// storage
    # Where adapters another process published are downloaded to.
    adapter_cache_dir: str = "outputs/adapter_cache"

    # Classifier router (model_type="classifier")
    min_router_examples: int = 50
    router_holdout_fraction: float = 0.2
    router_validation_fraction: float = 0.15
    head_learning_rate: float = 1e-5
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    seed: int = 13
    device: Optional[str] = None
    shared_adapter_id: Optional[str] = None  # __system__ adapter to start from
    # A tenant run's sources (served_sources): the labels its router scores.
    router_sources: Optional[List[str]] = None
    # A tenant run: the source each searching agent serves
    # (retrieval_agent_sources), which labels its reviewed routing decisions.
    router_agent_sources: Dict[str, str] = field(default_factory=dict)
    open_corpus_manifest: Optional[str] = None  # __system__ runs; None = shipped
    open_corpus_cache_dir: str = "outputs/open_router_corpus"
    open_corpus_uri: Optional[str] = None  # __system__ runs: corpus mirror; None = Hub
    router_gate_questions: Optional[str] = None  # __system__ runs; None = shipped
    # gateway_steps and gateway_wants runs; None = shipped
    steps_written: Optional[str] = None
    steps_gate_questions: Optional[str] = None  # gateway_steps runs; None = shipped
    wants_written: Optional[str] = None  # gateway_wants runs; None = shipped
    wants_gate_questions: Optional[str] = None  # gateway_wants runs; None = shipped
    # gateway_wants runs: several-steps requests and open-corpus questions
    # trained as requests for an answer beside the recorded wants requests.
    wants_several_steps: int = 400
    wants_open_questions: int = 400

    # Output
    output_dir: str = "outputs/adapters"


@dataclass
class OrchestrationResult:
    """Result from orchestration."""

    model_type: Literal["llm", "embedding", "classifier"]
    training_method: Literal[
        "sft", "dpo", "embedding", "sft_multi_turn", "classifier_lora"
    ]
    adapter_path: str
    metrics: Dict
    base_model: str
    lora_config: Dict
    used_synthetic: bool
    synthetic_approval_count: Optional[int] = None
    evaluation_result: Optional[Any] = None  # ComparisonResult from evaluation
    adapter_id: Optional[str] = None  # Registry adapter ID (if registered)
    adapter_uri: Optional[str] = None  # Storage URI where adapter was uploaded
    promotion: Optional[PromotionDecision] = None  # Classifier promotion decision


class SyntheticApprovalPending(Exception):
    """Raised when synthetic data was generated to cover insufficient real data
    but is still awaiting human approval, so training cannot proceed yet.

    This is a terminal-but-recoverable state, not a failure: approve the pending
    items (web client) and re-run the orchestrator, which picks up the approved
    synthetic data. Distinguished from a plain ValueError so callers can surface
    "pending approval" instead of "failed".
    """

    def __init__(
        self,
        *,
        batch_id: str,
        approved_count: int,
        pending_count: int,
        agent_type: str,
    ):
        self.batch_id = batch_id
        self.approved_count = approved_count
        self.pending_count = pending_count
        self.agent_type = agent_type
        super().__init__(
            f"{approved_count + pending_count} synthetic {agent_type} examples "
            f"generated ({approved_count} approved, {pending_count} pending human "
            f"review, batch {batch_id}). Approve the pending items and re-run to train."
        )


class FinetuningOrchestrator:
    """
    End-to-end fine-tuning orchestration.

    Workflow:
    1. Analyze available data from telemetry
    2. Auto-select training method (SFT/DPO/embedding)
    3. Generate synthetic if needed (with mandatory approval)
    4. Extract and format dataset
    5. Train with LoRA
    6. Register adapter in registry (optional)
    7. Return adapter and metrics
    """

    def __init__(
        self,
        telemetry_provider: TelemetryProvider,
        telemetry_manager: TelemetryManager,
        synthetic_service: Optional[any] = None,
        approval_agent: Optional[any] = None,
        registry: Optional[any] = None,
    ):
        """
        Initialize orchestrator.

        Args:
            telemetry_provider: TelemetryProvider for querying spans/annotations
            telemetry_manager: Manager that exports durable experiment records
            synthetic_service: Optional SyntheticDataService for data generation
            approval_agent: Optional HumanApprovalAgent for human approval
            registry: Optional AdapterRegistry for adapter registration
        """
        self.provider = telemetry_provider
        self.telemetry_manager = telemetry_manager
        self.synthetic_service = synthetic_service
        self.approval_agent = approval_agent
        self.registry = registry
        self._registry_init_lock = threading.Lock()

    def _get_registry(self, config: "OrchestrationConfig"):
        if self.registry is not None:
            return self.registry

        with self._registry_init_lock:
            if self.registry is not None:
                return self.registry
            try:
                from cogniverse_core.adapters import AdapterRegistry

                self.registry = AdapterRegistry()
            except Exception as error:
                raise RuntimeError(
                    f"Failed to initialize adapter registry for tenant "
                    f"{config.tenant_id}"
                ) from error
            return self.registry

    def _upload_adapter_to_storage(
        self,
        config: "OrchestrationConfig",
        result: "OrchestrationResult",
    ) -> Optional[str]:
        """
        Upload adapter to storage if configured.

        Args:
            config: Orchestration configuration
            result: Training result with adapter_path

        Returns:
            Final storage URI or None if upload is not configured
        """
        if not config.adapter_storage_uri:
            return None

        base_uri = config.adapter_storage_uri.rstrip("/")
        destination_uri = (
            f"{base_uri}/{config.tenant_id}/{_run_directory_name(config, result)}"
        )

        try:
            from cogniverse_core.adapters import upload_adapter

            logger.info(f"Uploading adapter to storage: {destination_uri}")
            final_uri = upload_adapter(
                result.adapter_path, destination_uri, token=config.hf_token
            )

        except Exception as e:
            raise RuntimeError(
                f"Failed to upload adapter for tenant {config.tenant_id} "
                f"to {destination_uri}"
            ) from e

        if not isinstance(final_uri, str) or not final_uri.strip():
            raise RuntimeError(
                f"Adapter upload returned an empty URI for tenant "
                f"{config.tenant_id} at {destination_uri}"
            )

        logger.info(f"Adapter uploaded successfully: {final_uri}")
        return final_uri

    def _register_adapter(
        self,
        config: "OrchestrationConfig",
        result: "OrchestrationResult",
        run_id: str,
    ) -> Optional[str]:
        """
        Register adapter in the registry.

        Uploads to storage first if configured, then registers with storage URI.

        Args:
            config: Orchestration configuration
            result: Training result
            run_id: Experiment run ID

        Returns:
            adapter_id if registered, None if registry disabled
        """
        if not config.enable_registry:
            return None

        registry = self._get_registry(config)

        try:
            # Upload to storage if configured
            adapter_uri = self._upload_adapter_to_storage(config, result)
            if adapter_uri:
                result.adapter_uri = adapter_uri

            # Generate adapter name from config
            name_parts = [result.training_method]
            if config.agent_type:
                name_parts.append(config.agent_type)
            elif config.modality:
                name_parts.append(config.modality)
            adapter_name = "_".join(name_parts)

            adapter_id = registry.register_adapter(
                tenant_id=config.tenant_id,
                name=adapter_name,
                version=config.adapter_version,
                base_model=config.base_model,
                model_type=config.model_type,
                training_method=result.training_method,
                adapter_path=result.adapter_path,
                adapter_uri=adapter_uri,  # Include storage URI
                agent_type=config.agent_type,
                metrics=result.metrics,
                training_config={
                    "epochs": config.epochs,
                    "batch_size": config.batch_size,
                    "learning_rate": config.learning_rate,
                    "use_lora": config.use_lora,
                    "backend": config.backend,
                },
                experiment_run_id=run_id,
            )

            if not isinstance(adapter_id, str) or not adapter_id.strip():
                raise RuntimeError(
                    f"Adapter registry returned an empty adapter ID for tenant "
                    f"{config.tenant_id}"
                )

            logger.info(f"Registered adapter in registry: {adapter_id}")
            return adapter_id

        except Exception as e:
            raise RuntimeError(
                f"Failed to register adapter for tenant {config.tenant_id}"
            ) from e

    def _log_experiment_to_phoenix(
        self,
        config: OrchestrationConfig,
        result: "OrchestrationResult",
        analysis: any,
        approved_batch: any,
        formatted_dataset: List[Dict],
        run_id: str,
    ) -> None:
        """
        Log experiment to Phoenix as EXPERIMENT span.

        Args:
            config: Orchestration configuration
            result: Training result with metrics and adapter path
            analysis: DataAnalysis from method selector
            approved_batch: Approval batch (if synthetic was used)
            formatted_dataset: Formatted training dataset
            run_id: Shared experiment run id — the SAME id passed to
                ``_register_adapter`` so the Phoenix experiment span joins
                to the registered adapter (was self-generated here, which
                produced a different timestamp than the registry's).
        """

        experiment_span_attributes = {
            "openinference.span.kind": "EXPERIMENT",
            "operation.name": "fine_tuning",
            "experiment.run_id": run_id,
            "experiment.agent_type": config.agent_type or config.modality,
            # Hyperparameters
            "params.base_model": config.base_model,
            "params.method": result.training_method,
            "params.backend": config.backend,
            "params.backend_provider": config.backend_provider,
            "params.epochs": config.epochs,
            "params.batch_size": config.batch_size,
            "params.learning_rate": config.learning_rate,
            "params.use_lora": config.use_lora,
            "params.lora_r": result.lora_config.get("r", 8),
            "params.lora_alpha": result.lora_config.get("alpha", 16),
            # Dataset info
            "data.total_spans": analysis.total_spans if analysis else 0,
            "data.approved_count": analysis.approved_count if analysis else 0,
            "data.rejected_count": analysis.rejected_count if analysis else 0,
            "data.preference_pairs": analysis.preference_pairs if analysis else 0,
            "data.dataset_size": len(formatted_dataset),
            "data.used_synthetic": result.used_synthetic,
            "data.synthetic_approved_count": result.synthetic_approval_count or 0,
            # Results - Training Metrics
            "metrics.train_loss": result.metrics.get("train_loss"),
            "metrics.train_samples": result.metrics.get("train_samples"),
            "metrics.train_examples": result.metrics.get("train_examples"),
            "metrics.epochs_completed": result.metrics.get("epoch", config.epochs),
            # Validation Metrics (if validation split was used)
            "metrics.used_validation_split": result.metrics.get(
                "used_validation_split", False
            ),
            "metrics.val_examples": result.metrics.get("val_examples"),
            "metrics.eval_loss": result.metrics.get("eval_loss"),
            "metrics.eval_samples": result.metrics.get("eval_samples"),
            # DPO-specific validation metrics
            "metrics.eval_reward_accuracy": result.metrics.get("eval_reward_accuracy"),
            "metrics.eval_reward_margin": result.metrics.get("eval_reward_margin"),
            # Output
            "output.adapter_path": result.adapter_path,
        }
        if result.promotion is not None:
            experiment_span_attributes.update(
                {
                    f"promotion.{key}": value
                    for key, value in asdict(result.promotion).items()
                    if value is not None
                }
            )

        with self.telemetry_manager.span(
            f"experiment.{config.agent_type or config.modality}.{result.training_method}",
            tenant_id=config.tenant_id,
            project_name="experiments",
            attributes=experiment_span_attributes,
            require_export=True,
        ) as span:
            span.set_status(Status(StatusCode.OK))

        logger.info(f"Experiment logged to Phoenix: {run_id}")

    def _log_evaluation_to_phoenix(
        self,
        config: OrchestrationConfig,
        adapter_path: str,
        evaluation_result: Any,  # ComparisonResult
        run_id: str,
    ) -> None:
        """
        Log adapter evaluation to Phoenix as EVALUATION span.

        Args:
            config: Orchestration configuration
            adapter_path: Path to evaluated adapter
            evaluation_result: ComparisonResult with evaluation metrics
        """
        eval_span_attributes = {
            "openinference.span.kind": "EVALUATION",
            "operation.name": "adapter_evaluation",
            "experiment.run_id": run_id,
            "evaluation.adapter_path": adapter_path,
            "evaluation.agent_type": config.agent_type or config.modality,
            "evaluation.test_size": config.test_set_size,
            # Base metrics
            "metrics.base.accuracy": evaluation_result.base_metrics.accuracy,
            "metrics.base.confidence": evaluation_result.base_metrics.avg_confidence,
            "metrics.base.error_rate": evaluation_result.base_metrics.error_rate,
            "metrics.base.hallucination_rate": evaluation_result.base_metrics.hallucination_rate,
            "metrics.base.latency_ms": evaluation_result.base_metrics.avg_latency_ms,
            # Adapter metrics
            "metrics.adapter.accuracy": evaluation_result.adapter_metrics.accuracy,
            "metrics.adapter.confidence": evaluation_result.adapter_metrics.avg_confidence,
            "metrics.adapter.error_rate": evaluation_result.adapter_metrics.error_rate,
            "metrics.adapter.hallucination_rate": evaluation_result.adapter_metrics.hallucination_rate,
            "metrics.adapter.latency_ms": evaluation_result.adapter_metrics.avg_latency_ms,
            # Improvements
            "improvement.accuracy": evaluation_result.accuracy_improvement,
            "improvement.confidence": evaluation_result.confidence_improvement,
            "improvement.error_reduction": evaluation_result.error_reduction,
            "improvement.latency_overhead": evaluation_result.latency_overhead,
            "improvement.significant": evaluation_result.improvement_significant,
            "improvement.p_value": evaluation_result.p_value,
        }

        with self.telemetry_manager.span(
            f"evaluation.{config.agent_type or config.modality}",
            tenant_id=config.tenant_id,
            project_name="experiments",
            attributes=eval_span_attributes,
            require_export=True,
        ) as span:
            span.set_status(Status(StatusCode.OK))

        logger.info("Evaluation logged to Phoenix")

    async def _finalize_training_result(
        self,
        *,
        config: OrchestrationConfig,
        result: "OrchestrationResult",
        analysis: Any,
        approved_batch: Any,
        formatted_dataset: List[Dict],
        evaluation_result: Optional[Any] = None,
    ) -> "OrchestrationResult":
        run_id = f"run_{datetime.now(timezone.utc).isoformat()}"
        run_context = f"tenant={config.tenant_id} run={run_id}"

        if evaluation_result is not None:
            await _run_required_blocking(
                partial(
                    self._log_evaluation_to_phoenix,
                    config=config,
                    adapter_path=result.adapter_path,
                    evaluation_result=evaluation_result,
                    run_id=run_id,
                ),
                context=f"Required evaluation export for {run_context}",
            )
            result.evaluation_result = evaluation_result

        await _run_required_blocking(
            partial(
                self._log_experiment_to_phoenix,
                config=config,
                result=result,
                analysis=analysis,
                approved_batch=approved_batch,
                formatted_dataset=formatted_dataset,
                run_id=run_id,
            ),
            context=f"Required experiment export for {run_context}",
        )

        adapter_id = await _run_required_blocking(
            partial(self._register_adapter, config, result, run_id),
            context=f"Adapter publication for {run_context}",
        )
        result.adapter_id = adapter_id
        return result

    def _create_backend(self, config: OrchestrationConfig) -> TrainingBackend:
        """Create training backend based on config."""
        training_config = TrainingJobConfig(
            gpu=config.gpu,
            gpu_count=config.gpu_count,
            cpu=config.cpu,
            memory=config.memory,
            timeout=config.timeout,
        )

        if config.backend == "local":
            return LocalTrainingBackend(training_config)
        elif config.backend == "remote":
            return RemoteTrainingBackend(
                training_config, provider=config.backend_provider
            )
        else:
            raise ValueError(f"Unknown backend: {config.backend}")

    async def _load_approved_synthetic(
        self, config: OrchestrationConfig
    ) -> List[Dict[str, Any]]:
        """Load this tenant's approved synthetic examples."""
        return await _load_approved_synthetic_examples(
            self.provider,
            tenant_id=config.tenant_id,
            agent_type=config.agent_type,
        )

    async def run(self, config: OrchestrationConfig) -> OrchestrationResult:
        """
        Run end-to-end fine-tuning pipeline.

        Args:
            config: OrchestrationConfig

        Returns:
            OrchestrationResult with adapter path and metrics

        Example:
            >>> config = OrchestrationConfig(
            ...     tenant_id="tenant1",
            ...     project="cogniverse-tenant1",
            ...     model_type="llm",
            ...     agent_type="routing",
            ...     base_model="HuggingFaceTB/SmolLM-135M",
            ...     generate_synthetic=True
            ... )
            >>> result = await orchestrator.run(config)
            >>> print(f"Adapter saved to: {result.adapter_path}")
        """
        logger.info(
            f"Starting fine-tuning orchestration: type={config.model_type}, "
            f"agent={config.agent_type}, modality={config.modality}"
        )

        if config.model_type == "llm":
            return await self._run_llm_finetuning(config)
        elif config.model_type == "embedding":
            return await self._run_embedding_finetuning(config)
        elif config.model_type == "classifier":
            return await self._run_classifier_finetuning(config)
        else:
            raise ValueError(f"Unknown model_type: {config.model_type}")

    async def _run_classifier_finetuning(
        self, config: OrchestrationConfig
    ) -> OrchestrationResult:
        """Train, evaluate and publish a GLiClass router adapter.

        Reviewed routing decisions are the real examples; below
        ``min_router_examples`` the shortfall is requested as generated router
        queries through the approval workflow. The holdout and the validation
        set that picks the best epoch are group splits of the reviewed examples
        (of the generated ones when a tenant has none), and base, active
        adapter and candidate are scored on the holdout. The adapter carries
        every router label; a tenant run trains and scores over the tenant's
        sources (``router_sources``, two or more), a ``__system__`` run over
        random label sets. A ``__system__`` run also scores the candidate and
        what serves today (the active adapter, else the base) on the gate
        questions over every router label, and promotes only a candidate
        that passes ``check_router_gate``. The adapter is always registered
        and is activated only when ``decide_promotion`` says ``promote``.
        """
        if config.backend != "local":
            raise ValueError(
                f"classifier training runs on the local backend only, not "
                f"{config.backend!r}"
            )
        if config.agent_type in ("gateway_steps", "gateway_wants"):
            return await self._run_question_finetuning(config)
        if config.agent_type != "gateway_router":
            raise ValueError(
                "classifier training trains gateway_router, gateway_steps or "
                f"gateway_wants, not {config.agent_type!r}"
            )
        labels = RouterLabels(
            instruction=ROUTER_INSTRUCTION, criteria=dict(ROUTER_CRITERIA)
        )
        serving: Optional[List[str]] = None
        if config.tenant_id != SYSTEM_TENANT_ID:
            serving = list(labels.subset(config.router_sources or []).criteria)
            if len(serving) < 2:
                raise ValueError(
                    f"gateway_router training for {config.tenant_id} needs two or "
                    f"more sources to route between, it serves {serving}"
                )
        shared = await self._shared_router_adapter(config)
        gate_questions: Optional[List[GateQuestion]] = None
        if config.tenant_id == SYSTEM_TENANT_ID:
            gate_questions = await asyncio.to_thread(
                read_router_gate,
                Path(config.router_gate_questions)
                if config.router_gate_questions
                else None,
            )
            reviewed, generated = [], []
            opened = await asyncio.to_thread(
                load_open_router_corpus,
                Path(config.open_corpus_manifest)
                if config.open_corpus_manifest
                else None,
                config.open_corpus_cache_dir,
                mirror_fetch(config.open_corpus_uri)
                if config.open_corpus_uri
                else published_fetch,
            )
        else:
            opened = []
            reviewed = await routed_examples(
                self.provider, config.project, serving, config.router_agent_sources
            )
            generated = _generated_router_examples(
                await self._load_approved_synthetic(config)
            )
        requested = 0
        approved_batch = None
        shortfall = config.min_router_examples - len(reviewed) - len(generated)
        # __system__ owns no items to generate router queries from.
        if (
            shortfall > 0
            and config.generate_synthetic
            and config.tenant_id != SYSTEM_TENANT_ID
        ):
            selector = TrainingMethodSelector(
                synthetic_service=self.synthetic_service,
                approval_agent=self.approval_agent,
            )
            requested = shortfall
            approved_batch = await selector._generate_and_approve_synthetic(
                config.agent_type, shortfall, config.tenant_id
            )
            if approved_batch.pending_review:
                raise SyntheticApprovalPending(
                    batch_id=approved_batch.batch_id,
                    approved_count=approved_batch.approved_count,
                    pending_count=len(approved_batch.pending_review),
                    agent_type=config.agent_type,
                )
            generated = _generated_router_examples(
                await self._load_approved_synthetic(config)
            )
        if len(reviewed) + len(generated) + len(opened) < config.min_router_examples:
            raise ValueError(
                f"gateway_router training for {config.tenant_id} has "
                f"{len(reviewed)} reviewed, {len(generated)} generated and "
                f"{len(opened)} open examples, below "
                f"min_router_examples={config.min_router_examples}"
            )

        train, validation, holdout = router_training_split(
            reviewed,
            generated,
            opened,
            config.router_holdout_fraction,
            config.router_validation_fraction,
            config.seed,
        )
        if not holdout:
            raise ValueError(
                f"gateway_router training for {config.tenant_id} has no holdout: "
                "every label of its examples has a single group"
            )
        if not validation:
            raise ValueError(
                f"gateway_router training for {config.tenant_id} has no "
                "validation examples: every label left after the holdout has a "
                "single group"
            )

        timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
        output_dir = f"{config.output_dir}/classifier_gateway_router_{timestamp}"
        training_config = {
            "epochs": config.epochs,
            "batch_size": config.batch_size,
            "learning_rate": config.learning_rate,
            "head_learning_rate": config.head_learning_rate,
            "lora_r": config.lora_r,
            "lora_alpha": config.lora_alpha,
            "lora_dropout": config.lora_dropout,
            "seed": config.seed,
            "device": config.device,
            "serving_labels": serving,
        }
        shared_dir = (
            await self._local_adapter_dir(config, shared)
            if shared is not None
            else None
        )
        if shared_dir is not None:
            training_config["init_adapter_dir"] = shared_dir
        trained = await self._create_backend(config).train_classifier(
            train, validation, labels, config.base_model, output_dir, training_config
        )

        active = await asyncio.to_thread(
            self._get_registry(config).get_active_adapter,
            config.tenant_id,
            config.agent_type,
        )
        queries = [e.query for e in holdout]
        label_sets = holdout_label_sets(holdout, labels, serving, config.seed + 2)

        async def scored(adapter_dir):
            return await asyncio.to_thread(
                ClassifierFinetuner.predict_sets,
                config.base_model,
                adapter_dir,
                queries,
                label_sets,
                labels,
                config.device or "cpu",
            )

        def correct(predictions):
            return [max(p, key=p.get) == e.label for p, e in zip(predictions, holdout)]

        trained_predictions = await scored(trained.adapter_path)
        trained_correct = correct(trained_predictions)
        accuracy_by_source = {
            source: round(
                sum(r for r, e in zip(trained_correct, holdout) if e.label == source)
                / count,
                6,
            )
            for source in labels.criteria
            if (count := sum(1 for e in holdout if e.label == source))
        }
        active_dir = (
            await self._local_adapter_dir(config, active)
            if active is not None
            else None
        )
        gate = None
        gate_predictions = None
        if gate_questions is not None:

            async def gate_scored(adapter_dir):
                return await asyncio.to_thread(
                    router_gate_predictions,
                    config.base_model,
                    adapter_dir,
                    gate_questions,
                    labels,
                    config.device or "cpu",
                )

            gate_predictions = await gate_scored(trained.adapter_path)
            gate = check_router_gate(
                [q.source for q in gate_questions],
                router_gate_right(gate_predictions, gate_questions),
                router_gate_right(
                    await gate_scored(
                        active_dir if active_dir is not None else shared_dir
                    ),
                    gate_questions,
                ),
                "active" if active_dir is not None else "base",
            )
        decision = decide_promotion(
            trained_correct,
            correct(await scored(shared_dir)),
            correct(await scored(active_dir)) if active_dir is not None else None,
            gate_passed=gate.passed if gate is not None else None,
        )
        # The gate questions are worded the way users ask; the holdout is
        # worded like the training corpus, where the router is right far more
        # often than it is in serving.
        thresholds = (
            router_thresholds(gate_predictions, [q.source for q in gate_questions])
            if gate_predictions is not None
            else router_thresholds(trained_predictions, [e.label for e in holdout])
        )
        counts = {source: 0 for source in ("real", "annotated", "generated", "open")}
        for example in reviewed + generated + opened:
            counts[example.source] += 1
        result = OrchestrationResult(
            model_type="classifier",
            training_method="classifier_lora",
            adapter_path=trained.adapter_path,
            metrics={
                **trained.metrics,
                "counts": counts,
                "generated_requested": requested,
                "train_examples": len(train),
                "validation_examples": len(validation),
                "holdout_examples": len(holdout),
                "style_mix": style_mix(train),
                "promotion": asdict(decision),
                "router_thresholds": asdict(thresholds),
                "router_gate": asdict(gate) if gate is not None else None,
                "holdout_accuracy_by_source": accuracy_by_source,
                "router_sources": serving,
                "shared_adapter_id": config.shared_adapter_id,
            },
            base_model=config.base_model,
            lora_config={
                "r": config.lora_r,
                "alpha": config.lora_alpha,
                "dropout": config.lora_dropout,
            },
            used_synthetic=bool(generated),
            synthetic_approval_count=(
                approved_batch.approved_count if approved_batch else None
            ),
            promotion=decision,
        )
        return await self._publish_router_adapter(config, result, train, approved_batch)

    async def _publish_router_adapter(
        self,
        config: OrchestrationConfig,
        result: OrchestrationResult,
        train: Sequence[RouterExample],
        approved_batch: Any,
    ) -> OrchestrationResult:
        """Register a trained router adapter and activate it when its
        promotion decision is ``promote``."""
        result = await self._finalize_training_result(
            config=config,
            result=result,
            analysis=None,
            approved_batch=approved_batch,
            formatted_dataset=[asdict(e) for e in train],
        )
        if result.promotion.decision == "promote":
            try:
                await asyncio.to_thread(
                    self._get_registry(config).activate_adapter, result.adapter_id
                )
            except Exception as error:
                raise RuntimeError(
                    f"Failed to activate {config.agent_type} adapter "
                    f"{result.adapter_id} for tenant {config.tenant_id}"
                ) from error
        return result

    async def _run_question_finetuning(
        self, config: OrchestrationConfig
    ) -> OrchestrationResult:
        """Train, evaluate and publish the router's steps adapter, which
        judges whether one search answers a query or it needs several steps,
        or its wants adapter, which judges whether a query asks for an answer
        or describes items to find.

        A steps run's examples are the recorded steps requests balanced with
        one-search queries of the open router corpus (``steps_examples``); a
        wants run's are the recorded wants requests, recorded steps requests
        and open-corpus queries ``wants_examples`` puts together. The holdout
        and the validation set that picks the best epoch are group splits of
        them. Base, active adapter and candidate are scored on the holdout
        and the candidate on the question's gate questions; it is promoted
        only when ``decide_promotion`` says so and it passes
        ``check_label_gate``. The adapter is always registered. Every tenant
        is served by the ``__system__`` adapter, so only ``__system__``
        trains one.
        """
        question = config.agent_type.removeprefix("gateway_")
        if config.tenant_id != SYSTEM_TENANT_ID:
            raise ValueError(
                f"the {question} adapter is trained for {SYSTEM_TENANT_ID}, which "
                f"every tenant is served by, not for {config.tenant_id}"
            )
        if config.shared_adapter_id is not None:
            raise ValueError(
                f"the {question} adapter trains from the base model; "
                "shared_adapter_id is for tenant source-adapter runs"
            )

        def path(value: Optional[str]) -> Optional[Path]:
            return Path(value) if value else None

        if question == "steps":
            labels = RouterLabels(
                instruction=STEPS_INSTRUCTION, criteria=dict(STEPS_CRITERIA)
            )
            gate_questions = [
                (q.query, q.steps)
                for q in await asyncio.to_thread(
                    read_steps_gate, path(config.steps_gate_questions)
                )
            ]
            min_right, kinds = STEPS_GATE_MIN_RIGHT, tuple(STEPS_WRITTEN_KINDS)
        else:
            labels = RouterLabels(
                instruction=WANTS_INSTRUCTION, criteria=dict(WANTS_CRITERIA)
            )
            gate_questions = [
                (q.query, q.wants)
                for q in await asyncio.to_thread(
                    read_wants_gate, path(config.wants_gate_questions)
                )
            ]
            min_right = WANTS_GATE_MIN_RIGHT
            kinds = (*STEPS_WRITTEN_KINDS, *WANTS_WRITTEN_KINDS)
        manifest = path(config.open_corpus_manifest)
        opened = await asyncio.to_thread(
            load_open_router_corpus,
            manifest,
            config.open_corpus_cache_dir,
            mirror_fetch(config.open_corpus_uri)
            if config.open_corpus_uri
            else published_fetch,
        )
        steps_written = await asyncio.to_thread(
            load_written_steps, path(config.steps_written), manifest
        )
        if question == "steps":
            examples = steps_examples(steps_written, opened, config.seed)
        else:
            examples = wants_examples(
                await asyncio.to_thread(
                    load_written_wants, path(config.wants_written), manifest
                ),
                steps_written,
                opened,
                config.wants_several_steps,
                config.wants_open_questions,
                config.seed,
            )
        rest, holdout = group_split(
            examples, config.router_holdout_fraction, config.seed
        )
        train, validation = group_split(
            rest, config.router_validation_fraction, config.seed
        )
        for name, rows in (("holdout", holdout), ("validation", validation)):
            missing = sorted(set(labels.criteria) - {e.label for e in rows})
            if missing:
                raise ValueError(
                    f"{config.agent_type} training has no {name} examples of {missing}"
                )

        timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
        trained = await self._create_backend(config).train_classifier(
            train,
            validation,
            labels,
            config.base_model,
            f"{config.output_dir}/classifier_{config.agent_type}_{timestamp}",
            {
                "epochs": config.epochs,
                "batch_size": config.batch_size,
                "learning_rate": config.learning_rate,
                "head_learning_rate": config.head_learning_rate,
                "lora_r": config.lora_r,
                "lora_alpha": config.lora_alpha,
                "lora_dropout": config.lora_dropout,
                "seed": config.seed,
                "device": config.device,
                "serving_labels": None,
            },
        )
        active = await asyncio.to_thread(
            self._get_registry(config).get_active_adapter,
            config.tenant_id,
            config.agent_type,
        )
        active_dir = (
            await self._local_adapter_dir(config, active)
            if active is not None
            else None
        )

        async def right(adapter_dir, queries, wanted):
            predictions = await asyncio.to_thread(
                ClassifierFinetuner.predict,
                config.base_model,
                adapter_dir,
                queries,
                labels,
                config.device or "cpu",
            )
            return [max(p, key=p.get) == want for p, want in zip(predictions, wanted)]

        holdout_queries = [e.query for e in holdout]
        holdout_labels = [e.label for e in holdout]
        gate_labels = [label for _, label in gate_questions]
        gate = check_label_gate(
            gate_labels,
            await right(
                trained.adapter_path,
                [query for query, _ in gate_questions],
                gate_labels,
            ),
            min_right,
        )
        decision = decide_promotion(
            await right(trained.adapter_path, holdout_queries, holdout_labels),
            await right(None, holdout_queries, holdout_labels),
            await right(active_dir, holdout_queries, holdout_labels)
            if active_dir is not None
            else None,
            gate_passed=gate.passed,
        )
        written = Counter(e.origin.split(":", 1)[0] for e in examples)
        counts = {kind: written[kind] for kind in sorted(kinds) if written[kind]}
        counts["open"] = len(examples) - sum(counts.values())
        result = OrchestrationResult(
            model_type="classifier",
            training_method="classifier_lora",
            adapter_path=trained.adapter_path,
            metrics={
                **trained.metrics,
                "counts": counts,
                "train_examples": len(train),
                "validation_examples": len(validation),
                "holdout_examples": len(holdout),
                "promotion": asdict(decision),
                f"{question}_gate": asdict(gate),
            },
            base_model=config.base_model,
            lora_config={
                "r": config.lora_r,
                "alpha": config.lora_alpha,
                "dropout": config.lora_dropout,
            },
            used_synthetic=False,
            promotion=decision,
        )
        return await self._publish_router_adapter(config, result, train, None)

    async def _local_adapter_dir(self, config: OrchestrationConfig, adapter) -> str:
        """The directory holding a registered adapter's files on this host,
        downloaded from its URI when another process trained it."""
        uri = adapter.get_effective_uri()

        def resolve() -> str:
            path = resolve_adapter_path(uri, config.adapter_cache_dir)
            if not Path(path).is_dir():
                raise FileNotFoundError(f"no adapter directory at {path}")
            return path

        try:
            return await asyncio.to_thread(resolve)
        except Exception as error:
            raise RuntimeError(
                f"{adapter.agent_type} adapter {adapter.adapter_id} for tenant "
                f"{config.tenant_id} could not be read from {uri}"
            ) from error

    async def _shared_router_adapter(self, config: OrchestrationConfig):
        """The ``__system__`` router adapter a tenant run starts from, or
        None. Another tenant's adapter is refused: training on it would carry
        that tenant's routing into this one."""
        if config.shared_adapter_id is None:
            return None
        if config.tenant_id == SYSTEM_TENANT_ID:
            raise ValueError(
                f"the {SYSTEM_TENANT_ID} router adapter trains from the base model; "
                "shared_adapter_id is for tenant runs"
            )
        shared = await asyncio.to_thread(
            self._get_registry(config).get_adapter, config.shared_adapter_id
        )
        if shared is None:
            raise ValueError(
                f"shared adapter {config.shared_adapter_id} is not in the registry"
            )
        if (shared.tenant_id, shared.agent_type) != (
            SYSTEM_TENANT_ID,
            "gateway_router",
        ):
            raise ValueError(
                f"shared adapter {config.shared_adapter_id} belongs to "
                f"{shared.tenant_id}/{shared.agent_type}, not "
                f"{SYSTEM_TENANT_ID}/gateway_router"
            )
        return shared

    async def _run_llm_finetuning(
        self, config: OrchestrationConfig
    ) -> OrchestrationResult:
        """Run LLM fine-tuning (SFT, DPO, or multi-turn SFT)."""
        if not config.agent_type:
            raise ValueError("agent_type required for LLM fine-tuning")

        # Multi-turn bypasses method selection entirely — always SFT
        if config.multi_turn:
            return await self._run_multi_turn_sft(config)

        # 1. Analyze data and select method
        logger.info("Step 1: Analyzing available data...")
        selector = TrainingMethodSelector(
            synthetic_service=self.synthetic_service,
            approval_agent=self.approval_agent,
        )

        # Approved synthetic from a prior run: counts toward the threshold and
        # folds into the SFT set below, so a resumed run trains on it.
        approved_synthetic = await self._load_approved_synthetic(config)

        analysis, approved_batch = await selector.analyze_and_prepare(
            provider=self.provider,
            project=config.project,
            agent_type=config.agent_type,
            tenant_id=config.tenant_id,
            min_sft_examples=config.min_sft_examples,
            min_dpo_pairs=config.min_dpo_pairs,
            generate_synthetic=config.generate_synthetic,
            approved_synthetic=approved_synthetic,
        )

        if approved_batch is not None and not approved_batch.pending_review:
            approved_synthetic = await self._load_approved_synthetic(config)
            analysis, _ = await selector.analyze_and_prepare(
                provider=self.provider,
                project=config.project,
                agent_type=config.agent_type,
                tenant_id=config.tenant_id,
                min_sft_examples=config.min_sft_examples,
                min_dpo_pairs=config.min_dpo_pairs,
                generate_synthetic=False,
                approved_synthetic=approved_synthetic,
            )

        logger.info(
            f"Data analysis: method={analysis.recommended_method}, "
            f"approved={analysis.approved_count}, "
            f"pairs={analysis.preference_pairs}, "
            f"synthetic={analysis.needs_synthetic}"
        )

        # 2. Extract and format dataset based on method
        logger.info("Step 2: Extracting and formatting dataset...")
        backend = self._create_backend(config)

        if analysis.recommended_method == "dpo":
            # DPO: Extract preference pairs
            extractor = PreferencePairExtractor(self.provider)
            dataset_obj = await extractor.extract(
                config.project,
                config.agent_type,
                min_pairs=config.min_dpo_pairs,
            )
            pairs = dataset_obj.pairs

            logger.info(f"Extracted {len(pairs)} preference pairs for DPO")

            # Format for training
            formatted_dataset = InstructionFormatter.format_dpo(pairs)

            # Validate dataset
            validate_dpo_dataset(formatted_dataset)
            logger.info(f"Dataset validation passed: {len(formatted_dataset)} pairs")

            # Train with backend (add timestamp to avoid conflicts)
            timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
            output_dir = f"{config.output_dir}/dpo_{config.agent_type}_{timestamp}"
            training_config = {
                "use_lora": config.use_lora,
                "epochs": config.epochs,
                "batch_size": config.batch_size,
                "learning_rate": config.learning_rate,
            }

            result = await backend.train_dpo(
                dataset=formatted_dataset,
                base_model=config.base_model,
                output_dir=output_dir,
                config=training_config,
            )

            orchestration_result = OrchestrationResult(
                model_type="llm",
                training_method="dpo",
                adapter_path=result.adapter_path,
                metrics=result.metrics,
                base_model=config.base_model,
                lora_config={"use_lora": config.use_lora},
                used_synthetic=analysis.needs_synthetic,
                synthetic_approval_count=(
                    approved_batch.approved_count if approved_batch else None
                ),
            )

            evaluation_result = None
            if config.evaluate_after_training:
                logger.info("Running post-training evaluation...")
                evaluator = AdapterEvaluator(
                    telemetry_provider=self.provider,
                    agent_type=config.agent_type,
                )

                try:
                    evaluation_result = await evaluator.evaluate(
                        base_model=config.base_model,
                        adapter_path=result.adapter_path,
                        project=config.project,
                        test_size=config.test_set_size,
                        exclude_identities={
                            training_example_identity(
                                config.agent_type,
                                pair.prompt,
                                response,
                            )
                            for pair in pairs
                            for response in (pair.chosen, pair.rejected)
                        },
                    )

                except Exception as e:
                    logger.error(f"Evaluation failed: {e}", exc_info=True)
                    raise

            return await self._finalize_training_result(
                config=config,
                result=orchestration_result,
                analysis=analysis,
                approved_batch=approved_batch,
                formatted_dataset=formatted_dataset,
                evaluation_result=evaluation_result,
            )

        elif analysis.recommended_method == "sft":
            # SFT: Extract instruction examples. When approved synthetic covers
            # the threshold, tolerate zero real annotations (they get folded in).
            if analysis.total_spans == 0:
                examples = []
            else:
                converter = TraceToInstructionConverter(self.provider)
                dataset_obj = await converter.convert(
                    config.project,
                    config.agent_type,
                    min_annotations=(
                        0 if approved_synthetic else config.min_sft_examples
                    ),
                )
                examples = dataset_obj.examples

            logger.info(f"Extracted {len(examples)} examples for SFT")

            # Format for training (Alpaca format with "text" field for TRL)
            formatted_dataset = InstructionFormatter.format_alpaca_text(examples)

            # Fold in approved synthetic examples as identically-shaped SFT records.
            synthetic_examples = synthetic_examples_to_instruction(
                approved_synthetic, config.agent_type
            )
            synthetic_records = InstructionFormatter.format_alpaca_text(
                synthetic_examples
            )
            formatted_dataset = formatted_dataset + synthetic_records
            logger.info(
                f"Folded {len(synthetic_records)} approved synthetic examples "
                f"into the SFT set"
            )

            # Validate dataset
            validate_sft_dataset(formatted_dataset)
            logger.info(f"Dataset validation passed: {len(formatted_dataset)} examples")

            # Train with backend (add timestamp to avoid conflicts)
            timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
            output_dir = f"{config.output_dir}/sft_{config.agent_type}_{timestamp}"
            training_config = {
                "use_lora": config.use_lora,
                "epochs": config.epochs,
                "batch_size": config.batch_size,
                "learning_rate": config.learning_rate,
                "dataset_text_field": "text",  # Required for TRL SFTTrainer
            }

            result = await backend.train_sft(
                dataset=formatted_dataset,
                base_model=config.base_model,
                output_dir=output_dir,
                config=training_config,
            )

            orchestration_result = OrchestrationResult(
                model_type="llm",
                training_method="sft",
                adapter_path=result.adapter_path,
                metrics=result.metrics,
                base_model=config.base_model,
                lora_config={"use_lora": config.use_lora},
                used_synthetic=bool(synthetic_records),
                synthetic_approval_count=len(synthetic_records),
            )

            evaluation_result = None
            if config.evaluate_after_training:
                logger.info("Running post-training evaluation...")
                evaluator = AdapterEvaluator(
                    telemetry_provider=self.provider,
                    agent_type=config.agent_type,
                )

                try:
                    evaluation_result = await evaluator.evaluate(
                        base_model=config.base_model,
                        adapter_path=result.adapter_path,
                        project=config.project,
                        test_size=config.test_set_size,
                        exclude_identities={
                            training_example_identity(
                                config.agent_type,
                                ex.input,
                                ex.output,
                            )
                            for ex in [*examples, *synthetic_examples]
                        },
                    )

                except Exception as e:
                    logger.error(f"Evaluation failed: {e}", exc_info=True)
                    raise

            return await self._finalize_training_result(
                config=config,
                result=orchestration_result,
                analysis=analysis,
                approved_batch=approved_batch,
                formatted_dataset=formatted_dataset,
                evaluation_result=evaluation_result,
            )

        else:
            # Synthetic was generated but is awaiting approval — a recoverable
            # pending state, not a failure. Only a genuine lack of any data
            # (no synthetic generated) is a hard error.
            if approved_batch is not None and approved_batch.pending_review:
                raise SyntheticApprovalPending(
                    batch_id=approved_batch.batch_id,
                    approved_count=approved_batch.approved_count,
                    pending_count=len(approved_batch.pending_review),
                    agent_type=config.agent_type,
                )
            if approved_batch is not None:
                raise ValueError(
                    f"Synthetic batch {approved_batch.batch_id} supplied "
                    f"{approved_batch.approved_count} approved examples and no "
                    "pending review, but the training thresholds remain unmet. "
                    f"Analysis: {analysis}"
                )
            raise ValueError(
                f"Insufficient data and no synthetic data was generated. "
                f"Analysis: {analysis}"
            )

    async def _run_multi_turn_sft(
        self, config: OrchestrationConfig
    ) -> OrchestrationResult:
        """
        Run multi-turn conversation SFT.

        Extracts conversation trajectories from telemetry, formats them as
        ChatML text, and trains using the standard SFT backend.

        Args:
            config: OrchestrationConfig with multi_turn=True

        Returns:
            OrchestrationResult with training_method="sft_multi_turn"
        """
        # 1. Extract conversation trajectories
        logger.info("Step 1: Extracting conversation trajectories...")
        converter = TraceToTrajectoryConverter(self.provider)
        trajectory_dataset = await converter.convert(
            project=config.project,
            agent_type=config.agent_type,
            min_turns_per_session=config.min_turns_per_session,
        )

        trajectories = trajectory_dataset.trajectories
        total_turns = sum(len(t.turns) for t in trajectories)
        logger.info(
            f"Extracted {len(trajectories)} trajectories ({total_turns} total turns)"
        )

        if not trajectories:
            raise ValueError(
                f"No multi-turn trajectories found with at least "
                f"{config.min_turns_per_session} turns per session."
            )

        # 2. Format as ChatML text for SFT
        logger.info("Step 2: Formatting trajectories as ChatML...")
        formatted_dataset = InstructionFormatter.format_trajectory_chatml(
            trajectories, config.system_prompt
        )

        # 3. Validate dataset
        validate_sft_dataset(formatted_dataset)
        logger.info(f"Dataset validation passed: {len(formatted_dataset)} examples")

        # 4. Train with backend
        logger.info("Step 3: Training with SFT backend...")
        backend = self._create_backend(config)

        timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        output_dir = (
            f"{config.output_dir}/sft_multi_turn_{config.agent_type}_{timestamp}"
        )
        training_config = {
            "use_lora": config.use_lora,
            "epochs": config.epochs,
            "batch_size": config.batch_size,
            "learning_rate": config.learning_rate,
            "dataset_text_field": "text",
        }

        result = await backend.train_sft(
            dataset=formatted_dataset,
            base_model=config.base_model,
            output_dir=output_dir,
            config=training_config,
        )

        orchestration_result = OrchestrationResult(
            model_type="llm",
            training_method="sft_multi_turn",
            adapter_path=result.adapter_path,
            metrics=result.metrics,
            base_model=config.base_model,
            lora_config={"use_lora": config.use_lora},
            used_synthetic=False,
        )

        evaluation_result = None
        if config.evaluate_after_training:
            logger.info("Running post-training evaluation...")
            evaluator = AdapterEvaluator(
                telemetry_provider=self.provider,
                agent_type=config.agent_type,
            )

            try:
                evaluation_result = await evaluator.evaluate(
                    base_model=config.base_model,
                    adapter_path=result.adapter_path,
                    project=config.project,
                    test_size=config.test_set_size,
                    exclude_identities={
                        training_example_identity(
                            config.agent_type,
                            turn.query,
                            turn.response,
                        )
                        for trajectory in trajectories
                        for turn in trajectory.turns
                    },
                )

            except Exception as e:
                logger.error(f"Evaluation failed: {e}", exc_info=True)
                raise

        return await self._finalize_training_result(
            config=config,
            result=orchestration_result,
            analysis=None,
            approved_batch=None,
            formatted_dataset=formatted_dataset,
            evaluation_result=evaluation_result,
        )

    async def _run_embedding_finetuning(
        self, config: OrchestrationConfig
    ) -> OrchestrationResult:
        """Run embedding fine-tuning (contrastive learning)."""
        if not config.modality:
            raise ValueError("modality required for embedding fine-tuning")

        # 1. Extract triplets from search logs
        logger.info("Step 1: Extracting triplets from search logs...")
        extractor = TripletExtractor(self.provider)
        triplets = await extractor.extract(
            project=config.project,
            modality=config.modality,
            strategy="top_k",
            min_triplets=config.min_triplets,
        )

        logger.info(f"Extracted {len(triplets)} triplets")

        if len(triplets) < config.min_triplets:
            raise ValueError(
                f"Insufficient embedding triplets: required "
                f"{config.min_triplets}, received {len(triplets)}"
            )

        # 2. Format triplets for training (convert to dicts with anchor/positive/negative)
        formatted_dataset = [
            {
                "anchor": t.anchor,
                "positive": t.positive,
                "negative": t.negative,
            }
            for t in triplets
        ]

        # Validate dataset
        validate_embedding_dataset(formatted_dataset)
        logger.info(f"Dataset validation passed: {len(formatted_dataset)} triplets")

        # 3. Train with backend
        logger.info("Step 3: Training embedding model...")
        backend = self._create_backend(config)

        # Add timestamp to avoid conflicts
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        output_dir = f"{config.output_dir}/embedding_{config.modality}_{timestamp}"
        training_config = {
            "use_lora": config.use_lora,
            "epochs": config.epochs,
            "batch_size": config.batch_size,
            "learning_rate": config.learning_rate,
        }

        result = await backend.train_embedding(
            dataset=formatted_dataset,
            base_model=config.base_model,
            output_dir=output_dir,
            config=training_config,
        )

        orchestration_result = OrchestrationResult(
            model_type="embedding",
            training_method="embedding",
            adapter_path=result.adapter_path,
            metrics=result.metrics,
            base_model=config.base_model,
            lora_config={"use_lora": config.use_lora},
            used_synthetic=False,  # Embedding doesn't use synthetic yet
        )

        return await self._finalize_training_result(
            config=config,
            result=orchestration_result,
            analysis=None,
            approved_batch=None,
            formatted_dataset=formatted_dataset,
        )


# High-level convenience function
async def finetune(
    telemetry_provider: TelemetryProvider,
    telemetry_manager: TelemetryManager,
    tenant_id: str,
    project: str,
    model_type: Literal["llm", "embedding"],
    agent_type: Optional[str] = None,
    modality: Optional[str] = None,
    base_model: str = "HuggingFaceTB/SmolLM-135M",
    backend: Literal["local", "remote"] = "local",
    backend_provider: str = "modal",  # Used when backend="remote"
    # Training hyperparameters
    epochs: int = 3,
    batch_size: int = 4,
    learning_rate: float = 2e-4,
    # Remote backend configuration (GPU, timeouts, etc.)
    gpu: str = "A10",  # T4, A10, A100-40GB, A100-80GB, H100
    gpu_count: int = 1,
    cpu: int = 4,
    memory: int = 16384,
    timeout: int = 3600,  # seconds
    # Multi-turn conversation fine-tuning
    multi_turn: bool = False,
    min_turns_per_session: int = 2,
    system_prompt: str = "You are a helpful assistant.",
    # Synthetic and approval
    synthetic_service: Optional[any] = None,
    approval_agent: Optional[any] = None,
    # Held-out evaluation
    evaluate_after_training: bool = True,
    test_set_size: int = 50,
    # Output
    output_dir: str = "outputs/adapters",
) -> OrchestrationResult:
    """
    High-level fine-tuning function.

    Extracts dataset from telemetry and trains using specified backend (local or remote).

    Flow:
    1. Extract dataset locally from TelemetryProvider
    2. Auto-select training method (SFT vs DPO vs embedding)
    3. Generate synthetic data if needed (with approval)
    4. Train using backend (local or remote GPU)
    5. Return adapter and metrics

    Args:
        telemetry_provider: TelemetryProvider instance
        telemetry_manager: Manager used for durable experiment exports
        tenant_id: Tenant ID
        project: Project name
        model_type: "llm" or "embedding"
        agent_type: Agent type for LLM (routing, profile_selection, entity_extraction)
        modality: Modality for embedding (video, image, text)
        base_model: Base model name
        backend: "local" (local GPU/CPU) or "remote" (cloud GPU)
        backend_provider: Remote provider when backend="remote" (modal, sagemaker, azure_ml, etc.)
        gpu: GPU type for remote backend (T4, A10, A100-40GB, etc.)
        multi_turn: Enable multi-turn conversation fine-tuning (bypasses method selection)
        min_turns_per_session: Minimum conversation turns to include a trajectory
        system_prompt: System prompt prepended to each ChatML conversation
        synthetic_service: Optional SyntheticDataService
        approval_agent: Optional HumanApprovalAgent
        evaluate_after_training: Evaluate on held-out telemetry after training
        test_set_size: Maximum held-out examples to evaluate

    Returns:
        OrchestrationResult

    Example (Local Training):
        >>> provider = manager.get_provider("tenant1", "cogniverse-tenant1")
        >>> result = await finetune(
        ...     telemetry_provider=provider,
        ...     telemetry_manager=manager,
        ...     tenant_id="tenant1",
        ...     project="cogniverse-tenant1",
        ...     model_type="llm",
        ...     agent_type="routing",
        ...     backend="local"
        ... )

    Example (Multi-Turn Conversation Fine-Tuning):
        >>> result = await finetune(
        ...     telemetry_provider=provider,
        ...     telemetry_manager=manager,
        ...     tenant_id="tenant1",
        ...     project="cogniverse-tenant1",
        ...     model_type="llm",
        ...     agent_type="routing",
        ...     multi_turn=True,
        ...     min_turns_per_session=3,
        ...     system_prompt="You are a video search assistant."
        ... )
    """
    # Create orchestration config with all parameters
    config = OrchestrationConfig(
        tenant_id=tenant_id,
        project=project,
        model_type=model_type,
        agent_type=agent_type,
        modality=modality,
        base_model=base_model,
        backend=backend,
        backend_provider=backend_provider,
        epochs=epochs,
        batch_size=batch_size,
        learning_rate=learning_rate,
        gpu=gpu,
        gpu_count=gpu_count,
        cpu=cpu,
        memory=memory,
        timeout=timeout,
        multi_turn=multi_turn,
        min_turns_per_session=min_turns_per_session,
        system_prompt=system_prompt,
        evaluate_after_training=evaluate_after_training,
        test_set_size=test_set_size,
        output_dir=output_dir,
    )

    # Create orchestrator
    orchestrator = FinetuningOrchestrator(
        telemetry_provider=telemetry_provider,
        telemetry_manager=telemetry_manager,
        synthetic_service=synthetic_service,
        approval_agent=approval_agent,
    )

    return await orchestrator.run(config)


# Dataset Analysis Helpers


async def analyze_dataset_status(
    telemetry_provider: TelemetryProvider,
    project: str,
    tenant_id: str,
    agent_type: Optional[str] = None,
    modality: Optional[str] = None,
    min_sft_examples: int = 50,
    min_dpo_pairs: int = 20,
) -> Dict[str, Any]:
    """
    Analyze dataset status for fine-tuning readiness.

    Returns dataset metrics, recommended method, and confidence level.

    Args:
        telemetry_provider: Phoenix provider
        project: Project name
        tenant_id: Canonical tenant ID used for the approved dataset
        agent_type: Agent type (for LLM fine-tuning)
        modality: Modality (for embedding fine-tuning)
        min_sft_examples: Minimum examples for SFT
        min_dpo_pairs: Minimum pairs for DPO

    Returns:
        Dict with dataset status metrics

    Example:
        >>> status = await analyze_dataset_status(
        ...     provider, "cogniverse-tenant1", "tenant1", agent_type="routing"
        ... )
        >>> print(f"Approved: {status['approved_count']}/{status['sft_target']}")
        >>> print(f"Method: {status['recommended_method']}")
    """
    from cogniverse_finetuning.dataset.method_selector import TrainingMethodSelector

    # Create selector
    selector = TrainingMethodSelector(
        synthetic_service=None,  # No synthetic for status check
        approval_agent=None,
    )

    approved_synthetic = await _load_approved_synthetic_examples(
        telemetry_provider,
        tenant_id=tenant_id,
        agent_type=agent_type,
    )

    # Analyze data
    analysis, _ = await selector.analyze_and_prepare(
        provider=telemetry_provider,
        project=project,
        agent_type=agent_type,
        tenant_id=tenant_id,
        min_sft_examples=min_sft_examples,
        min_dpo_pairs=min_dpo_pairs,
        generate_synthetic=False,  # Just analyze, don't generate
        approved_synthetic=approved_synthetic,
    )

    # Calculate progress percentages
    sft_progress = (
        (analysis.approved_count / min_sft_examples) * 100
        if min_sft_examples > 0
        else 0
    )
    dpo_progress = (
        (analysis.preference_pairs / min_dpo_pairs) * 100 if min_dpo_pairs > 0 else 0
    )

    # Determine status
    sft_ready = analysis.approved_count >= min_sft_examples
    dpo_ready = analysis.preference_pairs >= min_dpo_pairs

    # Calculate confidence in recommendation
    if analysis.recommended_method == "dpo":
        confidence = min(dpo_progress / 100, 1.0)
    elif analysis.recommended_method == "sft":
        confidence = min(sft_progress / 100, 1.0)
    else:
        confidence = 0.0

    return {
        # Raw counts
        "total_spans": analysis.total_spans,
        "approved_count": analysis.approved_count,
        "rejected_count": analysis.rejected_count,
        "preference_pairs": analysis.preference_pairs,
        # Targets
        "sft_target": min_sft_examples,
        "dpo_target": min_dpo_pairs,
        # Progress
        "sft_progress": sft_progress,
        "dpo_progress": dpo_progress,
        # Readiness
        "sft_ready": sft_ready,
        "dpo_ready": dpo_ready,
        # Recommendation
        "recommended_method": analysis.recommended_method,
        "confidence": confidence,
        "needs_synthetic": analysis.needs_synthetic,
        # Analysis object (for advanced use)
        "analysis": analysis,
    }


# Experiment Query Helpers


async def list_experiments(
    telemetry_provider: TelemetryProvider,
    project: str,
    agent_type: Optional[str] = None,
    method: Optional[Literal["sft", "dpo", "embedding", "sft_multi_turn"]] = None,
    limit: int = 50,
) -> pd.DataFrame:
    """
    List fine-tuning experiments from Phoenix.

    Args:
        telemetry_provider: Phoenix provider
        project: Project name
        agent_type: Filter by agent type (routing, etc.) or modality (video, image, text)
        method: Filter by method (sft, dpo, embedding)
        limit: Max number of experiments to return

    Returns:
        DataFrame with experiment details

    Example:
        >>> experiments = await list_experiments(
        ...     provider, "cogniverse-tenant1", agent_type="routing"
        ... )
        >>> print(experiments[["run_id", "method", "train_loss"]])
    """
    # Query spans with EXPERIMENT kind
    spans_df = await telemetry_provider.traces.get_all_spans(project=project)

    if spans_df.empty:
        return pd.DataFrame()

    # Filter for EXPERIMENT spans
    mask = spans_df["attributes.openinference.span.kind"] == "EXPERIMENT"
    mask &= spans_df["attributes.operation.name"] == "fine_tuning"

    if agent_type:
        mask &= spans_df["attributes.experiment.agent_type"] == agent_type

    if method:
        mask &= spans_df["attributes.params.method"] == method

    experiments_df = spans_df[mask].copy()

    if experiments_df.empty:
        return experiments_df

    # Extract relevant columns
    result_columns = [
        "attributes.experiment.run_id",
        "attributes.experiment.agent_type",
        "attributes.params.method",
        "attributes.params.base_model",
        "attributes.params.backend",
        "attributes.params.batch_size",
        "attributes.params.learning_rate",
        "attributes.data.dataset_size",
        "attributes.data.used_synthetic",
        "attributes.metrics.train_loss",
        "attributes.output.adapter_path",
        "start_time",
    ]

    # Only select columns that exist
    available_columns = [col for col in result_columns if col in experiments_df.columns]
    result_df = experiments_df[available_columns].copy()

    # Rename columns for clarity
    column_mapping = {
        "attributes.experiment.run_id": "run_id",
        "attributes.experiment.agent_type": "agent_type",
        "attributes.params.method": "method",
        "attributes.params.base_model": "base_model",
        "attributes.params.backend": "backend",
        "attributes.params.batch_size": "batch_size",
        "attributes.params.learning_rate": "learning_rate",
        "attributes.data.dataset_size": "dataset_size",
        "attributes.data.used_synthetic": "used_synthetic",
        "attributes.metrics.train_loss": "train_loss",
        "attributes.output.adapter_path": "adapter_path",
        "start_time": "timestamp",
    }

    result_df.rename(
        columns={k: v for k, v in column_mapping.items() if k in result_df.columns},
        inplace=True,
    )

    # Sort by timestamp (newest first)
    if "timestamp" in result_df.columns:
        result_df = result_df.sort_values("timestamp", ascending=False)

    # Limit results
    if len(result_df) > limit:
        result_df = result_df.head(limit)

    return result_df


async def get_experiment_details(
    telemetry_provider: TelemetryProvider,
    project: str,
    run_id: str,
) -> Dict[str, Any]:
    """
    Get detailed information about a specific experiment.

    Args:
        telemetry_provider: Phoenix provider
        project: Project name
        run_id: Experiment run ID

    Returns:
        Dict with all experiment metadata

    Example:
        >>> details = await get_experiment_details(
        ...     provider, "cogniverse-tenant1", "run_2025-11-24T10:00:00"
        ... )
        >>> print(f"Train loss: {details['metrics.train_loss']}")
    """
    # Query all spans
    spans_df = await telemetry_provider.traces.get_all_spans(project=project)

    if spans_df.empty:
        raise ValueError(f"Experiment not found: {run_id}")

    # Filter for this specific experiment
    mask = spans_df["attributes.openinference.span.kind"] == "EXPERIMENT"
    mask &= spans_df["attributes.experiment.run_id"] == run_id

    experiments_df = spans_df[mask]

    if experiments_df.empty:
        raise ValueError(f"Experiment not found: {run_id}")

    experiment = experiments_df.iloc[0]

    # Extract all attributes
    details = {}
    for col in experiment.index:
        if col.startswith("attributes."):
            key = col.replace("attributes.", "")
            details[key] = experiment[col]

    return details


async def compare_experiments(
    telemetry_provider: TelemetryProvider,
    project: str,
    run_ids: List[str],
) -> pd.DataFrame:
    """
    Compare multiple experiments side-by-side.

    Args:
        telemetry_provider: Phoenix provider
        project: Project name
        run_ids: List of experiment run IDs to compare

    Returns:
        DataFrame with side-by-side comparison

    Example:
        >>> comparison = await compare_experiments(
        ...     provider, "cogniverse-tenant1", ["run_001", "run_002"]
        ... )
        >>> print(comparison.T)  # Transpose for side-by-side view
    """
    experiments = []

    for run_id in run_ids:
        try:
            details = await get_experiment_details(telemetry_provider, project, run_id)
            experiments.append(details)
        except ValueError:
            # Skip experiments that don't exist
            continue

    if not experiments:
        return pd.DataFrame()

    comparison_df = pd.DataFrame(experiments)

    # Transpose for side-by-side view
    comparison_df = comparison_df.T
    comparison_df.columns = [f"Run {i + 1}" for i in range(len(comparison_df.columns))]

    return comparison_df
