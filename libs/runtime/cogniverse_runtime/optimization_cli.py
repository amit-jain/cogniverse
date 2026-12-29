"""CLI entry point for optimization — called by Argo CronWorkflows.

Per-agent batch optimization modes. Each mode reads production spans from
Phoenix, builds DSPy training examples, compiles optimized modules, and
saves artifacts via ArtifactManager. Agents load artifacts at startup.

Usage:
    python -m cogniverse_runtime.optimization_cli --mode simba --tenant-id acme:production
    python -m cogniverse_runtime.optimization_cli --mode workflow --tenant-id acme:production
    python -m cogniverse_runtime.optimization_cli --mode gateway-thresholds --tenant-id acme:production
    python -m cogniverse_runtime.optimization_cli --mode online-routing-eval --tenant-id acme:production
    python -m cogniverse_runtime.optimization_cli --mode profile --tenant-id acme:production
    python -m cogniverse_runtime.optimization_cli --mode entity-extraction --tenant-id acme:production
    LOG_DIR=/logs TEMP_DIR=/tmp/cogniverse-cleanup python -m cogniverse_runtime.optimization_cli --mode cleanup --log-retention-days 7
    python -m cogniverse_runtime.optimization_cli --mode triggered \
        --tenant-id acme:production --agents search,summary \
        --trigger-dataset optimization-trigger-acme-production-20260403_040000
"""

import argparse
import asyncio
import contextlib
import heapq
import io
import json
import logging
import os
import sys
import tempfile
import time
import uuid
from collections import Counter
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence

from cogniverse_agents.optimizer.artifact_manager import PromotionGate
from cogniverse_agents.optimizer.example_selection import (
    TRAINING_SELECTION_DEFAULTS as _TRAINING_SELECTION_DEFAULTS,
)
from cogniverse_agents.optimizer.example_selection import (
    SelectionReport,
    TrainingSelectionKnobs,
    confirmation_stats,
    decay_weight,
    embed_texts,
    select_training_records,
)
from cogniverse_core.agents.base import (
    COMPILED_MODULE_PROMPT_KEY,
    load_compiled_module_state,
    require_config_manager,
    serialize_compiled_module,
)
from cogniverse_core.durable import (
    PipelineCheckpoint,
    PipelineCheckpointStatus,
    PipelineCheckpointStorage,
)
from cogniverse_evaluation.evaluators.agent_evaluators import serving_agent
from cogniverse_foundation.config.text_embedding import text_embedder
from cogniverse_foundation.telemetry.config import (
    SPAN_NAME_ENTITY_EXTRACTION,
    SPAN_NAME_PROFILE_SELECTION,
    SPAN_NAME_QUERY_ENHANCEMENT,
)
from cogniverse_foundation.telemetry.span_contract import (
    QUERY_ENHANCEMENT_PATH_ATTRIBUTE,
    QUERY_ENHANCEMENT_PATH_HEURISTIC_FALLBACK,
    read_span_attributes,
    read_span_id,
    read_span_io,
)
from cogniverse_foundation.telemetry.span_metrics import span_succeeded
from cogniverse_sdk.document import source_title_key
from cogniverse_sdk.interfaces.schema_loader import SchemaLoader

logger = logging.getLogger(__name__)
SHIPPED_CONFIG_PATH = Path(__file__).resolve().parents[3] / "configs" / "config.json"
_TRAINING_SELECTION_FIELDS = (
    ("trainset_cap", int),
    ("mmr_lambda", float),
    ("low_confirmation_threshold", int),
    ("downweight_age_days", int),
    ("downweight_factor", float),
    ("confirmation_score_threshold", float),
)
_MONTHLY_REPORT_SPAN_COLUMNS = ("start_time", "end_time", "status_code")
# Projected span rows carry only start_time/end_time/span id (~80 bytes each),
# so 500_000 rows bound one frame at ~40 MB inside the 2Gi container. Measured:
# SpanQuery returned 866,604 projected rows in one 17.22s call; at 512 the same
# window cost 888 REST pages and ~1341s of the 1343s workflow runtime.
_MONTHLY_REPORT_SPAN_PAGE_SIZE = 500_000
_MONTHLY_REPORT_MERGE_FAN_IN = 32
_MONTHLY_REPORT_SPAN_QUERY_TIMEOUT = 120


def _cli_config_manager():
    """A ConfigManager whose inference endpoints are the deployment's.

    ``INFERENCE_SERVICE_URLS``, when set, is served as the system config's
    inference endpoints in this process, as the runtime API and ingestion
    worker serve it; absent, the persisted discovery answers.
    """
    from cogniverse_foundation.config.inference_service import (
        parse_inference_service_urls,
    )
    from cogniverse_foundation.config.utils import create_default_config_manager

    manager = create_default_config_manager()
    service_urls = parse_inference_service_urls(
        os.environ.get("INFERENCE_SERVICE_URLS")
    )
    if service_urls is not None:
        manager.pin_inference_service_urls(service_urls)
    return manager


def _teacher_boot_deadline_seconds() -> float:
    from cogniverse_foundation.inference_specs import get_inference_service_spec

    return get_inference_service_spec("vllm_llm_teacher").boot_deadline_seconds


def _teacher_service_root(api_base: str) -> str:
    return api_base[: -len("/v1")] if api_base.endswith("/v1") else api_base


def resolve_teacher_endpoint(llm_config):
    """Resolve the teacher endpoint and attach Modal bearer auth when needed."""

    from cogniverse_foundation.config.inference_auth import (
        inference_headers,
        is_modal_inference_url,
    )

    endpoint = llm_config.resolve_teacher()
    api_base = (getattr(endpoint, "api_base", None) or "").rstrip("/")
    if not api_base:
        raise RuntimeError(
            "LLM teacher endpoint declares no api_base; DSPy bootstrap "
            "requires a reachable teacher service"
        )

    service_root = _teacher_service_root(api_base)
    if is_modal_inference_url(service_root):
        headers = inference_headers(service_root)
        endpoint.api_key = headers["Authorization"].removeprefix("Bearer ")
    return endpoint


def probe_teacher_endpoint(
    endpoint,
    *,
    probe=None,
    session=None,
    now=time.monotonic,
    sleep=time.sleep,
):
    """Return the model served by the teacher endpoint, raising on failure."""

    from cogniverse_foundation.config.inference_auth import (
        inference_headers,
        is_modal_inference_url,
    )
    from cogniverse_runtime.inference_health_check import (
        DEFAULT_RETRY_INTERVAL_SECONDS,
        InferenceServiceMismatch,
        _probe_until_reachable,
        probe_service_model,
    )

    api_base = (getattr(endpoint, "api_base", None) or "").rstrip("/")
    if not api_base:
        raise RuntimeError(
            "LLM teacher endpoint declares no api_base; DSPy bootstrap "
            "requires a reachable teacher service"
        )
    service_root = _teacher_service_root(api_base)

    if is_modal_inference_url(service_root):
        boot_deadline_seconds = _teacher_boot_deadline_seconds()
        probe_fn = probe or probe_service_model
        headers = inference_headers(service_root)
        owns_session = False
        if session is None:
            import requests

            session = requests.Session()
            owns_session = True
        session.headers.update(headers)

        if probe is None:

            def probe_with_auth(url: str):
                return probe_service_model(url, session=session)

            probe_fn = probe_with_auth
        try:
            try:
                served = _probe_until_reachable(
                    probe_fn,
                    "LLM teacher endpoint",
                    service_root,
                    now() + boot_deadline_seconds,
                    DEFAULT_RETRY_INTERVAL_SECONDS,
                    sleep,
                    now,
                )
            except InferenceServiceMismatch:
                raise RuntimeError(
                    f"LLM teacher endpoint {api_base} did not respond with a "
                    f"model identifier within {boot_deadline_seconds:g}s; DSPy "
                    "bootstrap requires it to generate demonstrations. Enable "
                    "inference.vllm_llm_teacher and wait for the pod to "
                    "report ready."
                ) from None
        finally:
            if owns_session and session is not None:
                session.close()
    else:
        served = (probe or probe_service_model)(service_root)
    if served is None:
        raise RuntimeError(
            f"LLM teacher endpoint {api_base} is unreachable; DSPy bootstrap "
            f"requires it to generate demonstrations. Enable "
            f"inference.vllm_llm_teacher and wait for the pod to report ready."
        )

    configured = getattr(endpoint, "model", "") or ""
    if served not in configured:
        raise RuntimeError(
            f"LLM teacher endpoint {api_base} serves {served!r} but the "
            f"configured teacher model is {configured!r}; requests for an "
            f"unserved model id are rejected"
        )
    return served


@contextlib.contextmanager
def _redirect_stdout_to_stderr():
    """Keep stdout reserved for the final JSON document.

    Library setup code can still emit human diagnostics, but they must land on
    stderr so callers can json.loads(stdout) reliably.
    """
    try:
        stdout_fd = sys.stdout.fileno()
        stderr_fd = sys.stderr.fileno()
    except (AttributeError, io.UnsupportedOperation):
        with contextlib.redirect_stdout(sys.stderr):
            yield
        return

    saved_stdout_fd = os.dup(stdout_fd)
    try:
        sys.stdout.flush()
        os.dup2(stderr_fd, stdout_fd)
        yield
    finally:
        try:
            sys.stdout.flush()
        finally:
            os.dup2(saved_stdout_fd, stdout_fd)
            os.close(saved_stdout_fd)


def _write_outcome(path: Optional[str], document: str) -> None:
    """Write the run's outcome document where the workflow step collects it
    as an output parameter; no-op when the run names no outcome file."""
    if not path:
        return
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(document)


@contextlib.contextmanager
def _outcome_on_failure(path: Optional[str]):
    """Record a run that raises as a failed outcome naming the exception, so
    the run's reader sees why it failed after its pod log is gone."""
    try:
        yield
    except Exception as exc:
        _write_outcome(
            path,
            json.dumps(
                {"status": "failed", "error": f"{type(exc).__name__}: {exc}"},
                indent=2,
            ),
        )
        raise


class _TriggeredOptCheckpointer:
    """Per-agent checkpoint + resume for ``run_triggered_optimization``.

    A killed Argo pod re-runs the whole ``--mode triggered`` invocation from
    scratch. When durable execution is enabled for the tenant, each successful
    agent compile is checkpointed (as a telemetry span keyed by a workflow id
    derived from tenant + trigger dataset), so a re-run skips the agents that
    already compiled instead of redoing their expensive DSPy ``compile()``.
    """

    def __init__(self, storage, workflow_id, tenant_id, agents, trigger_dataset):
        self._storage = storage
        self._workflow_id = workflow_id
        self._tenant_id = tenant_id
        self._agents = list(agents)
        self._trigger_dataset = trigger_dataset
        self._units: Dict[str, Dict[str, Any]] = {}
        self._resume_count = 0

    @classmethod
    async def maybe_resume(
        cls,
        *,
        config_manager,
        telemetry_manager,
        tenant_id: str,
        agents: List[str],
        trigger_dataset: str,
        phoenix_endpoint: str,
    ) -> Optional["_TriggeredOptCheckpointer"]:
        """Build a checkpointer (loading prior progress) if enabled, else None."""
        if not config_manager.get_durable_execution_config(tenant_id).enabled:
            return None

        provider_config = (
            getattr(telemetry_manager.config, "provider_config", None) or {}
        )
        grpc_endpoint = provider_config.get("grpc_endpoint") or getattr(
            telemetry_manager.config, "otlp_endpoint", None
        )
        http_endpoint = provider_config.get("http_endpoint") or phoenix_endpoint
        storage = PipelineCheckpointStorage(
            grpc_endpoint=grpc_endpoint,
            http_endpoint=http_endpoint,
            tenant_id=tenant_id,
            telemetry_manager=telemetry_manager,
        )
        workflow_id = f"opt_triggered:{tenant_id}:{trigger_dataset}"
        inst = cls(storage, workflow_id, tenant_id, agents, trigger_dataset)

        latest = await storage.get_latest_checkpoint(workflow_id)
        if (
            latest is not None
            and latest.status != PipelineCheckpointStatus.COMPLETED.value
        ):
            inst._units = dict(latest.completed_units)
            inst._resume_count = latest.resume_count + 1
            logger.info(
                "Resuming optimization %s from checkpoint (%d agents already done)",
                workflow_id,
                len(inst.done_agents()),
            )
        return inst

    def done_agents(self) -> set:
        return {
            agent
            for agent, unit in self._units.items()
            if isinstance(unit, dict) and unit.get("status") == "completed"
        }

    def stored_result(self, agent_name: str) -> Dict[str, Any]:
        return self._units[agent_name]["result"]

    async def record(self, agent_name: str, result: Dict[str, Any]) -> None:
        """Persist a checkpoint recording ``agent_name`` as completed."""
        self._units[agent_name] = {"status": "completed", "result": result}
        await self._save(PipelineCheckpointStatus.ACTIVE)

    async def finalize(self, had_failure: bool) -> None:
        """Mark the workflow completed when the run finished cleanly.

        On a failure the last ACTIVE checkpoint is left in place so the next
        run resumes and retries the un-compiled agents.
        """
        if not had_failure:
            await self._save(PipelineCheckpointStatus.COMPLETED)

    async def _save(self, status: PipelineCheckpointStatus) -> None:
        checkpoint = PipelineCheckpoint(
            checkpoint_id=f"ckpt_{uuid.uuid4().hex[:12]}",
            workflow_id=self._workflow_id,
            tenant_id=self._tenant_id,
            status=status.value,
            phases=self._agents,
            phase_index=len(self.done_agents()),
            completed_units=self._units,
            metadata={
                "trigger_dataset": self._trigger_dataset,
                "agents": self._agents,
            },
            created_at=datetime.now(timezone.utc),
            resume_count=self._resume_count,
        )
        await self._storage.save_checkpoint(checkpoint)


def _span_example_id(row: Any, *, span_name: str, position: int) -> str:
    """The ledger id of a served call: ``span:<context.span_id>``.

    A record without a span id cannot be attributed by the ledger, so a row
    that yields a training example must carry one; that is an error, never
    a ``span:None`` id.
    """
    span_id = read_span_id(row)
    if not span_id:
        raise ValueError(
            f"{span_name} span row {position} has no context.span_id; "
            "the optimizer cannot record which example it consumed"
        )
    return f"span:{span_id}"


def _query_enhancement_pairs(spans_df) -> List[Dict[str, Any]]:
    """One record per query_enhancement span: the served call's inputs and outputs.

    ``input.value`` / ``input.source_text`` / ``input.grounding_context`` are the
    prompt inputs; ``output.value`` carries every produced field. Rows without a
    query or an enhanced query are skipped. ``trainable`` marks a record worth
    serving as a demo — a non-identity enhancement with at least one expansion
    term, excluding heuristic-fallback output (marked via ``enhancement.path``,
    or recognised by the fallback's append-first-expansion shape on rows
    recorded before the marker existed) — a fallback demo teaches the
    optimizer to append a constant word from a fixed vocabulary. Every record
    is still an evaluation probe (its inputs are real).
    """
    pairs: List[Dict[str, Any]] = []
    for position, (_, row) in enumerate(spans_df.iterrows()):
        span_io = read_span_io(row)
        original = span_io["input"] or ""
        output = span_io["output"] if isinstance(span_io["output"], dict) else {}
        enhanced = output.get("enhanced_query", "") or ""
        if not original or not enhanced:
            continue
        example_id = _span_example_id(
            row, span_name=SPAN_NAME_QUERY_ENHANCEMENT, position=position
        )
        attrs = read_span_attributes(row)
        expansion_terms = [str(t) for t in output.get("expansion_terms", []) or []]
        marked_fallback = (
            str(attrs.get(QUERY_ENHANCEMENT_PATH_ATTRIBUTE) or "")
            == QUERY_ENHANCEMENT_PATH_HEURISTIC_FALLBACK
        )
        fallback_shaped = (
            bool(expansion_terms)
            and enhanced.strip() == f"{original.strip()} {expansion_terms[0]}"
        )
        pairs.append(
            {
                "query": original,
                "source_text": str(attrs.get("input.source_text") or ""),
                "grounding_context": str(attrs.get("input.grounding_context") or ""),
                "enhanced_query": enhanced,
                "expansion_terms": expansion_terms,
                "synonyms": [str(s) for s in output.get("synonyms", []) or []],
                "context": [str(c) for c in output.get("context_additions", []) or []],
                "confidence": float(output.get("confidence", 0.0) or 0.0),
                "example_id": example_id,
                "trainable": (
                    enhanced.strip().lower() != original.strip().lower()
                    and bool(expansion_terms)
                    and not marked_fallback
                    and not fallback_shaped
                ),
            }
        )
    return pairs


QUERY_ENHANCEMENT_METRIC_ID = "query_enhancement.grounded_usable.v1"


def _query_enhancement_quality(prediction, example) -> float | None:
    """1.0 for a usable enhancement of ``example``'s inputs, else 0.0 or None.

    Usable: a non-empty enhanced query that differs from the query, at least
    one expansion term, and when a scoreable source context is present at
    least one grounded expansion term. If the example has neither source text
    nor grounding context, it is unscoreable and returns ``None``. When a
    grounding context was supplied, at least one of its entity names must still
    be present in the enhanced query or the expansion terms. Labels are not
    consulted: the score is a property of the module's own output for real
    inputs.
    """
    from cogniverse_agents.query_enhancement_agent import grounding_entity_names
    from cogniverse_synthetic.grounding import source_term_keys, term_is_grounded

    query = str(getattr(example, "query", "") or "").strip().lower()
    enhanced = str(getattr(prediction, "enhanced_query", "") or "").strip()
    source_text = str(getattr(example, "source_text", "") or "").strip()
    grounding_context = str(getattr(example, "grounding_context", "") or "").strip()
    raw_terms = getattr(prediction, "expansion_terms", "") or ""
    if isinstance(raw_terms, str):
        terms = [t.strip() for t in raw_terms.split(",") if t.strip()]
    elif isinstance(raw_terms, (list, tuple, set)):
        terms = [str(t).strip() for t in raw_terms if str(t).strip()]
    else:
        terms = [t.strip() for t in str(raw_terms).split(",") if t.strip()]

    if not source_text and not grounding_context:
        return None
    if not enhanced or enhanced.lower() == query or not terms:
        return 0.0

    if source_text:
        source_keys = source_term_keys(source_text)
        if not any(term_is_grounded(term, source_keys) for term in terms):
            return 0.0

    names = grounding_entity_names(grounding_context)
    if names:
        haystack = " ".join([enhanced, *terms]).lower()
        if not any(name.lower() in haystack for name in names):
            return 0.0
    return 1.0


def teacher_lm_or_raise(
    llm_config, *, probe=None, session=None, now=time.monotonic, sleep=time.sleep
):
    """Build the DSPy teacher LM, refusing when nothing serves the endpoint.

    BootstrapFewShot asks the teacher for every demonstration, so a declared
    but unserved teacher turns each request into a failure the caller degrades
    to a fallback: the job walks the whole trainset, collects no demos and
    hits its timeout with no indication of why. Probe first and refuse,
    naming the endpoint and the model mismatch when there is one.

    Bootstrapping grows the prompt demonstration by demonstration, so the LM
    is budgeted against the window the teacher actually serves: the endpoint's
    ``max_tokens`` is the reserved completion and the remainder bounds the
    prompt.
    """
    from cogniverse_foundation.config.llm_factory import create_budgeted_dspy_lm

    endpoint = resolve_teacher_endpoint(llm_config)
    probe_teacher_endpoint(
        endpoint,
        probe=probe,
        session=session,
        now=now,
        sleep=sleep,
    )
    return create_budgeted_dspy_lm(endpoint)


def _student_demo_budget(endpoint):
    """The student's input allowance and token counter: its served (else
    declared) context window less the completion it reserves, counted with
    the tokenizer and chat template the endpoint serves."""
    from cogniverse_foundation.config.token_budget import (
        TokenBudget,
        resolve_context_window,
        served_message_counter,
    )

    if not endpoint.api_base:
        raise ValueError(
            f"{endpoint.model} declares no api_base, so its context window is "
            "unknown and no candidate can be sized to it"
        )
    window = resolve_context_window(
        endpoint.api_base,
        declared=endpoint.context_window,
        model=endpoint.model,
    )
    budget = TokenBudget(
        model=endpoint.model,
        context_window=window.tokens,
        reserved_output=endpoint.max_tokens,
    )
    return budget, served_message_counter(
        endpoint.api_base, endpoint.model, retries=endpoint.num_retries
    )


def _bound_candidate_demos(
    program,
    *,
    budget,
    count_tokens,
    inputs: List[Dict[str, Any]],
    adapters: Optional[list] = None,
) -> Dict[str, tuple[int, int]]:
    """Cut each predictor's demonstrations to the longest prefix whose
    request fits ``budget`` with every one of ``inputs``, under each of
    ``adapters``: by default the adapter the optimizer scores with and the
    one the runtime serves with.

    BootstrapFewShot fills up to ``max_labeled_demos`` demonstrations
    whatever they cost, and served inputs carry whole source texts, so an
    unbounded candidate can exceed the student's window on every call and
    be scored on its fallback. Returns ``{predictor: (kept, compiled)}``.
    """
    import dspy

    from cogniverse_foundation.config.token_budget import fitting_demonstrations
    from cogniverse_foundation.dspy import LenientJSONAdapter

    if adapters is None:
        adapters = [dspy.settings.adapter or dspy.ChatAdapter(), LenientJSONAdapter()]
    bounded: Dict[str, tuple[int, int]] = {}
    for name, predictor in program.named_predictors():
        compiled = list(predictor.demos)

        def render(demos, call, signature=predictor.signature):
            adapter, values = call
            return adapter.format(signature, list(demos), values)

        kept = fitting_demonstrations(
            compiled,
            budget=budget,
            render=render,
            count_tokens=count_tokens,
            calls=[(adapter, values) for adapter in adapters for values in inputs],
        )
        predictor.demos = compiled[:kept]
        bounded[name] = (kept, len(compiled))
        if kept < len(compiled):
            logger.warning(
                "Kept %d of %d demonstrations of %s to fit %s's "
                "context_window=%d reserved_output=%d",
                kept,
                len(compiled),
                name,
                budget.model,
                budget.context_window,
                budget.reserved_output,
            )
    return bounded


def _query_enhancement_metric(example, prediction, trace=None) -> bool:
    """BootstrapFewShot metric: keep a teacher trace only when it is usable."""
    del trace
    return _query_enhancement_quality(prediction, example) == 1.0


def _profile_selection_value(record, key: str):
    if isinstance(record, dict):
        return record.get(key)
    return getattr(record, key, None)


class ProfileLabelDerivationResult(dict):
    """Derived profile labels plus the exclusions the producer surfaced."""

    def __init__(
        self,
        labels: Dict[str, str],
        records: list[Dict[str, Any]],
        exclusions: list[Dict[str, Any]],
    ):
        super().__init__(labels)
        self.records = tuple(records)
        self.exclusions = tuple(exclusions)
        self.excluded_count = len(exclusions)
        self.excluded_queries = tuple(
            str(exclusion.get("query", "")).strip() for exclusion in exclusions
        )

    @property
    def labels_by_profile(self) -> dict[str, int]:
        return dict(Counter(self.values()))

    @property
    def dominant_label_share(self) -> float:
        labels_by_profile = self.labels_by_profile
        total_labels = sum(labels_by_profile.values())
        if not total_labels:
            return 0.0
        return max(labels_by_profile.values()) / total_labels

    @property
    def exclusions_by_reason(self) -> dict[str, int]:
        return dict(
            Counter(exclusion.get("reason", "") for exclusion in self.exclusions)
        )

    @property
    def considered_rows(self) -> int:
        """Ground-truth rows the derivation decided on: labeled plus excluded."""
        return len(self.records) + self.excluded_count

    @property
    def incomplete_comparison_rate(self) -> float:
        """Share of considered rows a retrieval failure could not compare.

        A partial backend outage shrinks the training population without
        biasing the surviving labels, so it is invisible in the labels
        themselves; this is the signal that says how much was lost.
        """
        considered = self.considered_rows
        if not considered:
            return 0.0
        return self.exclusions_by_reason.get("incomplete_comparison", 0) / considered


def _profile_selection_result_titles(
    rows: Any, profile: str, title_field: str
) -> tuple[list[str], list[str]]:
    """Content keys of the titled ``SearchResult.to_dict()`` rows, plus the
    document ids of the rows that carry no title."""
    if isinstance(rows, (str, bytes, Mapping)):
        raise TypeError(
            f"Profile selection retrieval for profile {profile!r} must return "
            f"a sequence of mappings, got {type(rows).__name__}"
        )
    keys: list[str] = []
    untitled: list[str] = []
    for index, row in enumerate(rows):
        if not isinstance(row, Mapping):
            raise TypeError(
                f"Profile selection retrieval row {index} for profile {profile!r} "
                f"must be a mapping, got {type(row).__name__}"
            )
        metadata = row.get("metadata")
        title = metadata.get(title_field) if isinstance(metadata, Mapping) else None
        key = source_title_key(title) if isinstance(title, str) else ""
        if key:
            keys.append(key)
        else:
            untitled.append(str(row.get("document_id", "")) or f"row:{index}")
    return keys, untitled


def _profile_selection_profiles(
    config_manager: Any, tenant_id: str, candidate_profiles: Iterable[str]
) -> dict[str, Any]:
    """Each candidate profile as search resolves it for the tenant: the
    tenant's profile catalog (shipped and system profiles, the tenant's
    stored profiles merged on top), which also names the candidates."""
    from cogniverse_foundation.config.utils import ConfigUtils

    catalog = ConfigUtils(tenant_id, config_manager).backend_profiles()
    profiles: dict[str, Any] = {}
    for profile in candidate_profiles:
        if profile not in catalog:
            raise ValueError(
                f"Profile selection derivation: profile {profile!r} is not "
                f"configured for tenant {tenant_id!r}"
            )
        profiles[profile] = catalog[profile]
    return profiles


def _profile_selection_title_fields(
    config_manager: Any,
    tenant_id: str,
    candidate_profiles: Iterable[str],
    schema_loader: SchemaLoader,
) -> dict[str, str]:
    """Title field of each candidate profile, read from its schema's
    ``document_mapping``."""
    from cogniverse_sdk.document import DocumentFieldMapping

    title_fields: dict[str, str] = {}
    for profile, profile_config in _profile_selection_profiles(
        config_manager, tenant_id, candidate_profiles
    ).items():
        schema_name = profile_config.schema_name
        if not schema_name:
            raise ValueError(
                f"Profile selection derivation: profile {profile!r} declares no "
                "schema_name"
            )
        schema = schema_loader.load_schema(schema_name)
        mapping_config = schema.get("document_mapping")
        if mapping_config is None:
            raise ValueError(
                f"Profile selection derivation: schema {schema_name!r} for profile "
                f"{profile!r} declares no document_mapping"
            )
        title_field = DocumentFieldMapping.from_dict(mapping_config).title
        if not title_field:
            raise ValueError(
                f"Profile selection derivation: schema {schema_name!r} for profile "
                f"{profile!r} declares no document_mapping.title"
            )
        title_fields[profile] = title_field
    return title_fields


def _profile_selection_profile_types(
    config_manager: Any,
    tenant_id: str,
    candidate_profiles: Iterable[str],
) -> dict[str, str]:
    """Media type of each candidate profile."""
    profile_types: dict[str, str] = {}
    for profile, profile_config in _profile_selection_profiles(
        config_manager, tenant_id, candidate_profiles
    ).items():
        profile_type = str(getattr(profile_config, "type", "") or "").strip().lower()
        if not profile_type:
            raise ValueError(
                f"Profile selection derivation: profile {profile!r} declares no type"
            )
        profile_types[profile] = profile_type
    return profile_types


def _profile_selection_query_key(
    query: str, position: int, query_counts: Counter[str]
) -> str:
    if query and query_counts[query] == 1:
        return query
    if query:
        return f"{query}#{position}"
    return f"row:{position}"


def _profile_selection_expected_videos(record: dict[str, Any]) -> list[str]:
    for key in ("expected_items", "expected_videos", "ground_truth"):
        value = record.get(key)
        if not value:
            continue
        if isinstance(value, str):
            return [item.strip() for item in value.split(",") if item.strip()]
        if isinstance(value, list):
            return [str(item).strip() for item in value if str(item).strip()]
        item = str(value).strip()
        return [item] if item else []
    return []


def _profile_selection_expected_media_type(record: dict[str, Any]) -> str:
    return "video" if _profile_selection_expected_videos(record) else ""


def _profile_selection_recovery_score(
    expected_videos: Sequence[str], retrieved_ids: Sequence[str]
) -> float:
    """Mean reciprocal rank of the expected videos in the retrieved order.

    For each unique expected video id, find its first 1-based rank in the
    ordered retrieval output returned by ``retrieve(query, profile)`` and
    average ``1 / rank`` across the expected ids. Missing ids contribute 0.0.
    The helper uses the production order already returned by retrieval; it
    does not re-sort or re-rank the rows.
    """
    expected = list(
        dict.fromkeys(
            str(item).strip() for item in expected_videos if str(item).strip()
        )
    )
    if not expected:
        return 0.0
    rank_by_id: dict[str, int] = {}
    for rank, item in enumerate(retrieved_ids, start=1):
        key = str(item).strip()
        if key and key not in rank_by_id:
            rank_by_id[key] = rank
    if not rank_by_id:
        return 0.0
    reciprocal_ranks = [
        1.0 / rank_by_id[item] for item in expected if item in rank_by_id
    ]
    return sum(reciprocal_ranks) / len(expected)


PROFILE_SELECTION_RETRIEVAL_ATTEMPTS = 3
# Seconds before the second attempt; each further attempt waits twice as long,
# so three attempts span ~1.5 s rather than burning out inside one blip.
PROFILE_SELECTION_RETRIEVAL_BACKOFF_SECONDS = 0.5
# Share of ground-truth rows that may be lost to retrieval failures before the
# run refuses to train on what is left.
PROFILE_SELECTION_MAX_INCOMPLETE_SHARE = 0.2


def derive_profile_labels(
    queries: Iterable[dict[str, Any]],
    candidate_profiles: Iterable[str],
    retrieve: Callable[[str, str], Sequence[Mapping[str, Any]]],
    *,
    title_fields: Mapping[str, str],
    profile_types: Mapping[str, str] | None = None,
    sleep: Callable[[float], None] = time.sleep,
) -> ProfileLabelDerivationResult:
    query_rows = list(queries)
    if not query_rows:
        raise ValueError("Profile selection label source is empty")

    profiles = [
        str(profile).strip() for profile in candidate_profiles if str(profile).strip()
    ]
    if not profiles:
        raise ValueError("Profile selection derivation requires candidate profiles")
    for profile in profiles:
        title_field = title_fields.get(profile)
        if not isinstance(title_field, str) or not title_field.strip():
            raise ValueError(
                f"Profile selection derivation has no title field for profile "
                f"{profile!r}"
            )

    profile_type_lookup: dict[str, str] | None = None
    if profile_types is not None:
        profile_type_lookup = {}
        for profile in profiles:
            profile_type = str(profile_types.get(profile, "") or "").strip().lower()
            if not profile_type:
                raise ValueError(
                    f"Profile selection derivation has no media type for profile "
                    f"{profile!r}"
                )
            profile_type_lookup[profile] = profile_type

    query_counts = Counter(
        str(row.get("query", "")).strip() for row in query_rows if isinstance(row, dict)
    )

    labels: Dict[str, str] = {}
    records: list[Dict[str, Any]] = []
    exclusions: list[Dict[str, Any]] = []

    for position, query_record in enumerate(query_rows):
        if not isinstance(query_record, dict):
            raise TypeError(
                f"Profile selection label source row {position} must be a dict"
            )

        query = str(query_record.get("query", "") or "").strip()
        query_key = _profile_selection_query_key(query, position, query_counts)
        expected_videos = _profile_selection_expected_videos(query_record)

        if not query:
            exclusions.append(
                {
                    "query": query_key,
                    "reason": "missing_query",
                    "position": position,
                    "expected_videos": expected_videos,
                }
            )
            continue

        if not expected_videos:
            exclusions.append(
                {
                    "query": query,
                    "reason": "missing_expected_videos",
                    "position": position,
                }
            )
            continue

        required_media_type = _profile_selection_expected_media_type(query_record)
        row_profiles = profiles
        if profile_type_lookup is not None:
            row_profiles = [
                profile
                for profile in profiles
                if profile_type_lookup[profile] == required_media_type
            ]
        if not row_profiles:
            exclusions.append(
                {
                    "query": query,
                    "reason": "no_profile_serves_media_type",
                    "expected_videos": expected_videos,
                    "position": position,
                    "required_media_type": required_media_type,
                    "candidate_profiles": [],
                }
            )
            continue

        expected_keys = [source_title_key(video) for video in expected_videos]
        scored_profiles: list[dict[str, Any]] = []
        untitled_results: list[dict[str, Any]] = []
        failed_profiles: list[dict[str, Any]] = []
        for profile in row_profiles:
            rows = None
            for attempt in range(1, PROFILE_SELECTION_RETRIEVAL_ATTEMPTS + 1):
                try:
                    rows = retrieve(query, profile)
                    break
                except Exception as exc:
                    if attempt == PROFILE_SELECTION_RETRIEVAL_ATTEMPTS:
                        failed_profiles.append(
                            {
                                "profile": profile,
                                "attempts": attempt,
                                "cause": {
                                    "type": type(exc).__name__,
                                    "message": str(exc),
                                },
                            }
                        )
                        break
                    sleep(
                        PROFILE_SELECTION_RETRIEVAL_BACKOFF_SECONDS * 2 ** (attempt - 1)
                    )
            if rows is None:
                continue

            retrieved, untitled = _profile_selection_result_titles(
                rows, profile, title_fields[profile]
            )
            if untitled:
                untitled_results.append(
                    {
                        "profile": profile,
                        "title_field": title_fields[profile],
                        "document_ids": untitled,
                    }
                )
            scored_profiles.append(
                {
                    "profile": profile,
                    "retrieved": retrieved,
                    "score": _profile_selection_recovery_score(
                        expected_keys, retrieved
                    ),
                }
            )

        if failed_profiles:
            exclusions.append(
                {
                    "query": query,
                    "reason": "incomplete_comparison",
                    "position": position,
                    "expected_videos": expected_videos,
                    "candidate_profiles": list(row_profiles),
                    "failed_profiles": failed_profiles,
                }
            )
            continue

        if untitled_results:
            exclusions.append(
                {
                    "query": query,
                    "reason": "result_missing_title",
                    "expected_videos": expected_videos,
                    "position": position,
                    "untitled_results": untitled_results,
                }
            )
            continue

        best_score = max(profile_result["score"] for profile_result in scored_profiles)
        best_profiles = [
            profile_result["profile"]
            for profile_result in scored_profiles
            if profile_result["score"] == best_score
        ]

        if best_score <= 0.0:
            exclusion: dict[str, Any] = {
                "query": query,
                "reason": "no_profile_recovered_expected_videos",
                "expected_videos": expected_videos,
                "position": position,
                "best_score": best_score,
                "candidate_profiles": [result["profile"] for result in scored_profiles],
            }
            exclusions.append(exclusion)
            continue

        if len(best_profiles) > 1:
            exclusions.append(
                {
                    "query": query,
                    "reason": "ambiguous_profile_tie",
                    "expected_videos": expected_videos,
                    "tied_profiles": best_profiles,
                    "best_score": best_score,
                    "position": position,
                }
            )
            continue

        selected_profile = best_profiles[0]
        labels[query_key] = selected_profile
        record = {
            "query": query,
            "expected_videos": expected_videos,
            "available_profiles": list(profiles),
            "selected_profile": selected_profile,
            "confidence": best_score,
            "reasoning": f"{selected_profile} recovered {', '.join(expected_videos)}",
            "example_id": f"span:profile-label:{position}",
        }
        for key in ("ground_truth", "query_type", "source"):
            if key in query_record and query_record[key] not in (None, ""):
                record[key] = query_record[key]
        records.append(record)

    return ProfileLabelDerivationResult(labels, records, exclusions)


def _profile_selection_label_source(
    *,
    config: Any,
    config_manager: Any,
    tenant_id: str,
    candidate_profiles: Sequence[str],
    schema_loader: SchemaLoader,
    ground_truth_rows: Sequence[Mapping[str, Any]],
) -> ProfileLabelDerivationResult:
    """Derive the tenant's profile labels by running its ground-truth rows
    through its SearchService per candidate profile."""
    title_fields = _profile_selection_title_fields(
        config_manager, tenant_id, candidate_profiles, schema_loader
    )
    search_service: Any | None = None

    def retrieve(query: str, profile: str) -> list[dict[str, Any]]:
        nonlocal search_service
        if search_service is None:
            from cogniverse_agents.search.service import SearchService

            search_service = SearchService(
                config=config,
                config_manager=config_manager,
                schema_loader=schema_loader,
            )

        results = search_service.search(
            query=query,
            profile=profile,
            tenant_id=tenant_id,
            top_k=10,
        )
        return [result.to_dict() for result in results]

    return derive_profile_labels(
        ground_truth_rows,
        candidate_profiles,
        retrieve,
        title_fields=title_fields,
        profile_types=_profile_selection_profile_types(
            config_manager, tenant_id, candidate_profiles
        ),
    )


def _profile_selection_pool(available_profiles) -> list[str]:
    if isinstance(available_profiles, str):
        return [
            profile.strip()
            for profile in available_profiles.split(",")
            if profile.strip()
        ]
    if isinstance(available_profiles, (list, tuple, set)):
        return [
            str(profile).strip()
            for profile in available_profiles
            if str(profile).strip()
        ]
    raw = str(available_profiles or "").strip()
    return [raw] if raw else []


PROFILE_SELECTION_METRIC_ID = "profile_selection.recorded_label_exact_match.v1"


def _profile_selection_quality(prediction, example) -> float:
    """1.0 only for the exact recorded profile inside the recorded pool."""
    selected = str(
        _profile_selection_value(prediction, "selected_profile") or ""
    ).strip()
    recorded = str(_profile_selection_value(example, "selected_profile") or "").strip()
    available = _profile_selection_pool(
        _profile_selection_value(example, "available_profiles")
    )
    if not selected or not recorded or not available:
        return 0.0
    return 1.0 if selected == recorded and recorded in available else 0.0


def _profile_selection_metric(example, prediction, trace=None) -> bool:
    """BootstrapFewShot metric: keep only exact profile matches."""
    del trace
    return _profile_selection_quality(prediction, example) == 1.0


def _profile_selection_scores(module, holdout) -> float:
    """Mean ``_profile_selection_quality`` over the held-out profile spans."""
    scores = []
    for example in holdout:
        prediction = module(
            **{k: getattr(example, k) for k in _PROFILE_SELECTION_INPUTS}
        )
        scores.append(_profile_selection_quality(prediction, example))
    return sum(scores) / len(scores) if scores else 0.0


def _served_score(baseline_score: float, current_score: Optional[float]) -> float:
    """The score a candidate has to beat: the persisted artifact's when it
    beats the base module, else the base module's."""
    return (
        baseline_score if current_score is None else max(baseline_score, current_score)
    )


def _select_simba_artifact(
    baseline_score: float,
    current_score: Optional[float],
    candidate_score: Optional[float],
    gate: PromotionGate,
    max_score: float,
) -> str:
    """Which module the tenant should serve after this run.

    ``promote``: persist the compiled candidate — ``gate`` finds it enough
    above whatever is served today (the base module, or the persisted
    artifact when that beats base). ``keep``: the persisted artifact stays.
    ``rollback``: the persisted artifact scores below the base module, so the
    base state is persisted in its place. ``reject``: nothing is served and
    the candidate did not earn it.
    """
    served = _served_score(baseline_score, current_score)
    if candidate_score is not None and gate.promotes(
        candidate_score, served, max_score
    ):
        return "promote"
    if current_score is None:
        return "reject"
    if current_score < baseline_score:
        return "rollback"
    return "keep"


async def _load_current_artifact_for_scoring(
    *,
    optimizer: str,
    blob_key: str,
    artifact_manager,
    current_blob: Optional[str],
    module_factory: Callable[[], Any],
) -> Optional[Any]:
    """Return the current module only when its saved signature still matches."""
    if not current_blob:
        return None

    current_module = module_factory()
    artifact_state = json.loads(current_blob)
    from cogniverse_agents.optimizer.artifact_manager import (
        signature_contract_mismatch,
    )

    mismatch = signature_contract_mismatch(
        current_module.dump_state(),
        artifact_state,
    )
    if mismatch:
        predictor_name, reason = mismatch
        try:
            artifact_version = await artifact_manager.active_blob_version(
                "model", blob_key
            )
        except Exception:
            artifact_version = None
        if artifact_version is None:
            version_text = "vunknown"
        else:
            version_text = f"v{artifact_version}"
        logger.warning(
            "%s optimizer %s current artifact %s signature mismatch for predictor %s (%s); treating it as missing for scoring",
            optimizer,
            blob_key,
            version_text,
            predictor_name,
            reason,
        )
        return None

    current_module.load_state(artifact_state)
    return current_module


def _current_score(
    current_module: Optional[Any],
    module_factory: Callable[[], Any],
    baseline_score: float,
    score: Callable[[Any], float],
) -> Optional[float]:
    """The served artifact's score, or None when nothing is served.

    An artifact whose state is the base module's (a fresh tenant's reset, a
    rollback) is the module ``baseline_score`` already scored. Scoring it a
    second time measures only the LM's run-to-run noise, and a draw below the
    baseline would read as "the served artifact is worse than base" and roll
    back to the very same state, discarding the run's candidate.
    """
    if current_module is None:
        return None
    if json.dumps(current_module.dump_state(), sort_keys=True, default=str) == (
        json.dumps(module_factory().dump_state(), sort_keys=True, default=str)
    ):
        return baseline_score
    return score(current_module)


SKIP_REASON_SERVED_SCORE_AT_CEILING = "served_score_at_ceiling"


def _skipped_at_ceiling(served_score: float, gate: PromotionGate) -> Dict[str, Any]:
    """The outcome of a run that did not compile because what is served
    already scores at the tenant's ceiling."""
    return {
        "status": "skipped",
        "reason": SKIP_REASON_SERVED_SCORE_AT_CEILING,
        "served_score": served_score,
        "skip_above_score": gate.skip_above_score,
    }


async def _skip_compile_at_ceiling(
    *,
    optimizer: str,
    tenant_id: str,
    gate: PromotionGate,
    metric_id: str,
    baseline_score: float,
    current_score: Optional[float],
    artifact_manager,
    blob_key: str,
    module_factory: Callable[[], Any],
    consumed_example_ids: List[str],
    extra_ledger_fields: Optional[Mapping[str, Any]] = None,
) -> Optional[Dict[str, Any]]:
    """The skipped outcome when the served score is at the tenant's ceiling,
    or None when the run should compile.

    A persisted artifact that scores below the base module is rolled back to
    the base state even though nothing is compiled; ``rollback_version`` is
    the version that rollback activated.
    """
    served = _served_score(baseline_score, current_score)
    if not gate.skips_compile(served, OPTIMIZER_METRIC_MAX_SCORES[metric_id]):
        return None
    rollback_version = None
    if current_score is not None and current_score < baseline_score:
        _, rollback_version = await artifact_manager.save_blob_versioned(
            "model",
            blob_key,
            json.dumps(module_factory().dump_state(), default=str),
            consumed_example_ids=consumed_example_ids,
            decision="rollback",
            scored=False,
            score=None,
            base_score=baseline_score,
            candidate_score=None,
            metric_id=metric_id,
            extra_ledger_fields=extra_ledger_fields,
        )
        await artifact_manager.activate_version("model", blob_key, rollback_version)
    logger.info(
        "%s optimization skipped for %s: served score %.3f is at or above the "
        "ceiling %.3f (baseline=%.3f current=%s)%s",
        optimizer,
        tenant_id,
        served,
        gate.skip_above_score,
        baseline_score,
        current_score,
        ""
        if rollback_version is None
        else f"; rolled back to the base state as v{rollback_version}",
    )
    return {
        **_skipped_at_ceiling(served, gate),
        "baseline_score": baseline_score,
        "current_score": current_score,
        "rollback_version": rollback_version,
    }


def _entity_extraction_pairs(spans_df) -> List[Dict[str, Any]]:
    """(query -> entities) training pairs from entity_extraction spans.

    Reads the canonical span slots: input.value holds the query, output.value
    holds ``{"entities": [...], ...}``.
    """
    pairs: List[Dict[str, Any]] = []
    for position, (_, row) in enumerate(spans_df.iterrows()):
        span_io = read_span_io(row)
        query = span_io["input"] or ""
        output = span_io["output"] if isinstance(span_io["output"], dict) else {}
        entities = output.get("entities", [])
        if not query or not entities:
            continue
        pairs.append(
            {
                "query": query,
                "entities": entities,
                "example_id": _span_example_id(
                    row, span_name=SPAN_NAME_ENTITY_EXTRACTION, position=position
                ),
            }
        )
    return pairs


def _entity_extraction_is_scoreable(record: dict) -> bool:
    """True when the served entity span recorded at least one entity."""
    return bool(record.get("entities"))


def _entity_extraction_pair_set(entities) -> set[tuple[str, str]]:
    """``(casefold text, type)`` pairs of typed entity mentions."""
    return {
        (mention.text.strip().casefold(), mention.type)
        for mention in entities
        if mention.text.strip()
    }


ENTITY_EXTRACTION_METRIC_ID = "entity_extraction.pair_set_f1.v1"


def _entity_extraction_quality(prediction, example) -> float:
    """Pair-set F1 over ``(casefold text, type)`` entity labels."""
    predicted_pairs = _entity_extraction_pair_set(prediction.entities)
    recorded_pairs = _entity_extraction_pair_set(example.entities)
    query = str(getattr(example, "query", "") or "").strip()
    if not recorded_pairs:
        raise ValueError(
            f"entity extraction example for query {query!r} carries no recorded "
            "entities"
        )
    if not predicted_pairs:
        return 0.0

    overlap = predicted_pairs & recorded_pairs
    if not overlap:
        return 0.0

    precision = len(overlap) / len(predicted_pairs)
    recall = len(overlap) / len(recorded_pairs)
    return 2.0 * precision * recall / (precision + recall)


OPTIMIZER_METRIC_IDS = {
    "simba_query_enhancement": QUERY_ENHANCEMENT_METRIC_ID,
    "profile_selection": PROFILE_SELECTION_METRIC_ID,
    "entity_extraction": ENTITY_EXTRACTION_METRIC_ID,
}

# The highest holdout score each metric can report: the two exact-match
# metrics and the pair-set F1 are means of per-example scores in [0, 1].
OPTIMIZER_METRIC_MAX_SCORES = {
    QUERY_ENHANCEMENT_METRIC_ID: 1.0,
    PROFILE_SELECTION_METRIC_ID: 1.0,
    ENTITY_EXTRACTION_METRIC_ID: 1.0,
}

# The current bootstrap bar is fixed at 1.0.
ENTITY_BOOTSTRAP_METRIC_THRESHOLD = 1.0


def _entity_bootstrap_threshold(
    baseline_score: float,
    current_score: Optional[float],
    *,
    bar: float = ENTITY_BOOTSTRAP_METRIC_THRESHOLD,
) -> float:
    """Token-set F1 a teacher trace must reach to become a bootstrapped demo:
    ``bar``, never below what the served module already scores on the holdout.
    """
    return max(bar, _served_score(baseline_score, current_score))


def _entity_extraction_example(record: Dict[str, Any]):
    """A ground-truth or approved entity record as the module's training example.

    Raises ``ValueError`` naming the record when an entity carries a type the
    signature's schema cannot hold.
    """
    import dspy
    from pydantic import ValidationError

    from cogniverse_agents.entity_extraction_agent import EntityMention

    try:
        entities = [
            EntityMention(text=entity["text"], type=entity["type"])
            for entity in record["entities"]
        ]
    except ValidationError as exc:
        raise ValueError(
            f"entity extraction record {record.get('example_id')!r} for query "
            f"{record['query']!r} carries an entity the signature cannot hold: "
            f"{exc.errors(include_url=False)}"
        ) from exc
    return dspy.Example(query=record["query"], entities=entities).with_inputs("query")


class BootstrapMetricRecorder:
    """BootstrapFewShot metric returning the quality score of every teacher
    trace and recording it, so one compile yields the acceptance histogram.
    BootstrapFewShot compares the score against its ``metric_threshold``.
    """

    def __init__(
        self,
        quality,
        *,
        tenant: str,
        threshold: float,
        optimizer: str = "entity_extraction",
    ):
        self._quality = quality
        self.optimizer = optimizer
        self.tenant = tenant
        self.threshold = threshold
        self.attempts: list[tuple[str, float]] = []

    def __call__(self, example, prediction, trace=None) -> float:
        del trace
        score = float(self._quality(prediction, example))
        query = str(getattr(example, "query", "") or "")
        record = {
            "optimizer": self.optimizer,
            "tenant": self.tenant,
            "query": query,
            "metric": score,
            "threshold": self.threshold,
            "accepted": score >= self.threshold,
            "ts": datetime.now(timezone.utc).isoformat(),
        }
        attempts_path = _bootstrap_attempts_path()
        try:
            attempts_path.parent.mkdir(parents=True, exist_ok=True)
            with attempts_path.open("a", encoding="utf-8") as handle:
                handle.write(
                    json.dumps(record, separators=(",", ":"), ensure_ascii=False) + "\n"
                )
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "Failed to persist bootstrap attempt to %s: %s", attempts_path, exc
            )
        self.attempts.append((query, score))
        logger.info(
            "bootstrap attempt %d query=%r metric=%.3f accepted=%s",
            len(self.attempts),
            query,
            score,
            score >= self.threshold,
        )
        return score


def _bootstrap_attempts_path() -> Path:
    """Path for bootstrap attempt telemetry under the user cache root."""
    xdg_cache_home = os.environ.get("XDG_CACHE_HOME")
    cache_root = Path(xdg_cache_home) if xdg_cache_home else Path.home() / ".cache"
    return cache_root / "cogniverse" / "bootstrap_attempts.jsonl"


class BootstrapErrorLog(logging.Handler):
    """Keep the cause of every example the bootstrap walk drops.

    ``BootstrapFewShot`` counts failures and logs their cause; the count alone
    cannot say whether a run lost examples to a context overflow, a schema
    rejection or a dead endpoint.
    """

    LOGGER_NAME = "dspy.teleprompt.bootstrap"

    def __init__(self) -> None:
        super().__init__(level=logging.ERROR)
        self.causes: List[str] = []
        self.recorded_errors = 0

    def emit(self, record: logging.LogRecord) -> None:
        self.causes.append(record.getMessage())

    def record_cause(self, message: str) -> None:
        """Keep a cause raised outside dspy's own walk, and count it."""
        self.causes.append(message)
        self.recorded_errors += 1


@contextlib.contextmanager
def bootstrap_error_log():
    """Collect the bootstrap's error records for the duration of a compile."""
    handler = BootstrapErrorLog()
    dspy_logger = logging.getLogger(BootstrapErrorLog.LOGGER_NAME)
    dspy_logger.addHandler(handler)
    try:
        yield handler
    finally:
        dspy_logger.removeHandler(handler)


def _bootstrap_report(
    recorder: BootstrapMetricRecorder,
    teleprompter,
    compiled,
    trainset_size: int,
    error_causes: Optional[List[str]] = None,
    extra_errors: int = 0,
) -> Dict[str, Any]:
    """What the bootstrap walk cost and what the compiled module carries."""
    scores = [score for _, score in recorder.attempts]
    demos = [
        demo for _, predictor in compiled.named_predictors() for demo in predictor.demos
    ]
    bootstrapped = sum(1 for demo in demos if demo.get("augmented", False))
    return {
        "trainset": trainset_size,
        "max_bootstrapped_demos": teleprompter.max_bootstrapped_demos,
        "max_labeled_demos": teleprompter.max_labeled_demos,
        "max_rounds": teleprompter.max_rounds,
        "metric_threshold": teleprompter.metric_threshold,
        "attempts": len(scores),
        "errors": teleprompter.error_count + extra_errors,
        # The causes dspy logged for those errors, so a count is never the
        # only record of what a run lost.
        "error_causes": list(error_causes or []),
        "examples_walked": len({query for query, _ in recorder.attempts}),
        "accepted": sum(1 for score in scores if score >= recorder.threshold),
        "bootstrapped_demos": bootstrapped,
        "labeled_demos": len(demos) - bootstrapped,
        "metric_values": sorted(scores),
    }


def _entity_extraction_scores(module, holdout) -> float:
    """Mean ``_entity_extraction_quality`` over the held-out entity spans."""
    scores = []
    for example in holdout:
        prediction = module(query=getattr(example, "query", ""))
        scores.append(_entity_extraction_quality(prediction, example))
    return sum(scores) / len(scores) if scores else 0.0


def _span_available_profiles(row: Any) -> Optional[str]:
    """Read the candidate pool recorded on a profile_selection span."""
    getter = getattr(row, "get", None)
    if getter is None:
        attrs = row if isinstance(row, dict) else dict(row)
        raw = attrs.get("attributes.available_profiles")
        if raw is None:
            raw = attrs.get("available_profiles")
    else:
        raw = getter("attributes.available_profiles")
        if raw is None:
            raw = getter("available_profiles")

    if isinstance(raw, str):
        return raw if raw.strip() else None
    if isinstance(raw, list):
        profiles = [str(profile).strip() for profile in raw if str(profile).strip()]
        return ", ".join(profiles) if profiles else None
    return None


def _profile_selection_pairs(
    spans_df, *, config_manager, tenant_id
) -> List[Dict[str, Any]]:
    """(query -> selected_profile) training pairs from profile_selection spans.

    Reads the canonical span slots: input.value holds the query, output.value
    holds ``{"selected_profile", "modality", "complexity", "intent",
    "confidence"}``. Only high-confidence (>= 0.5) selections are kept.
    ``available_profiles`` comes from the span attribute when present; legacy
    spans derive it from the tenant's live usable profile set.
    """
    from cogniverse_synthetic.utils.profile_servability import (
        tenant_usable_profile_names,
    )

    pairs: List[Dict[str, Any]] = []
    for position, (_, row) in enumerate(spans_df.iterrows()):
        span_io = read_span_io(row)
        query = span_io["input"] or ""
        output = span_io["output"] if isinstance(span_io["output"], dict) else {}
        selected = output.get("selected_profile", "")
        confidence = float(output.get("confidence", 0.0) or 0.0)
        if not query or not selected or confidence < 0.5:
            continue
        example_id = _span_example_id(
            row, span_name=SPAN_NAME_PROFILE_SELECTION, position=position
        )
        available_profiles = _span_available_profiles(row)
        if available_profiles is None:
            available_profiles = ", ".join(
                tenant_usable_profile_names(config_manager, tenant_id)
            )
        pairs.append(
            {
                "query": query,
                "available_profiles": available_profiles,
                "selected_profile": selected,
                "modality": output.get("modality", "video"),
                "complexity": output.get("complexity", "simple"),
                "intent": output.get("intent", ""),
                "confidence": confidence,
                "example_id": example_id,
            }
        )
    return pairs


def _tenant_memory(
    *,
    tenant_id: str,
    system_config,
    llm_endpoint,
    config_manager,
    schemas_dir: Path,
    purpose: str,
):
    """The tenant's memory on the deployment's backend, model and text
    embedder, initialized when this process has not used it yet. Raises a
    ``ValueError`` naming ``purpose`` when the deployment configures no
    backend or no model endpoint."""
    from cogniverse_core.memory.manager import Mem0MemoryManager
    from cogniverse_core.schemas.filesystem_loader import FilesystemSchemaLoader

    if not system_config.backend_url:
        raise ValueError(f"SystemConfig.backend_url is required for {purpose}")
    if not system_config.backend_port:
        raise ValueError(f"SystemConfig.backend_port is required for {purpose}")
    if not llm_endpoint.api_base:
        raise ValueError(f"LLMEndpointConfig.api_base is required for {purpose}")
    embedder = text_embedder(system_config)

    mem_manager = Mem0MemoryManager(tenant_id=tenant_id)
    if mem_manager.memory is None:
        mem_manager.initialize(
            backend_host=system_config.backend_url,
            backend_port=system_config.backend_port,
            llm_model=llm_endpoint.model,
            embedding_model=embedder.model,
            llm_base_url=llm_endpoint.api_base,
            embedder_base_url=embedder.url,
            config_manager=config_manager,
            schema_loader=FilesystemSchemaLoader(schemas_dir),
        )
    return mem_manager


async def _distill_strategies(
    *,
    tenant_id: str,
    trigger_df,
    system_config,
    llm_endpoint,
    config_manager,
    schemas_dir: Path,
) -> Dict[str, Any]:
    """Distill and store strategies from the trigger dataset.

    Returns the run-result entry ``{"strategy_distillation": {...}}``: status
    success with ``strategies_distilled``, or status failed with the error,
    which fails the run once its agents have compiled.
    """
    try:
        from cogniverse_agents.optimizer.strategy_learner import StrategyLearner

        mem_manager = _tenant_memory(
            tenant_id=tenant_id,
            system_config=system_config,
            llm_endpoint=llm_endpoint,
            config_manager=config_manager,
            schemas_dir=schemas_dir,
            purpose="strategy distillation",
        )

        learner = StrategyLearner(
            memory_manager=mem_manager,
            tenant_id=tenant_id,
            llm_config=llm_endpoint,
            config_manager=config_manager,
        )
        strategies = await learner.learn_from_trigger_dataset(trigger_df)
        logger.info(f"Distilled {len(strategies)} strategies from trigger dataset")
        distillation = {"status": "success", "strategies_distilled": len(strategies)}
    except Exception as e:
        logger.error("Strategy distillation failed: %r", e)
        distillation = {"status": "failed", "error": f"{type(e).__name__}: {e}"}
    return {"strategy_distillation": distillation}


def _trigger_frame(sync_client, trigger_dataset: str):
    """The trigger dataset's rows, flattened out of Phoenix's input/output
    columns."""
    import pandas as pd

    trigger_df = sync_client.datasets.get_dataset(
        dataset=trigger_dataset
    ).to_dataframe()
    if "input" in trigger_df.columns and "agent" not in trigger_df.columns:
        trigger_df = pd.DataFrame(
            [
                {**(row.get("input", {}) or {}), **(row.get("output", {}) or {})}
                for _, row in trigger_df.iterrows()
            ]
        )
    return trigger_df


async def run_triggered_optimization(
    tenant_id: str,
    agents: list[str],
    trigger_dataset: str,
    config_manager=None,
    phoenix_endpoint: str = None,
    telemetry_otlp_endpoint: str | None = None,
    *,
    schemas_dir: Path,
) -> dict:
    """Run optimization triggered by quality monitor.

    Loads scored examples from Phoenix trigger dataset, then compiles
    DSPy modules for each flagged agent using those examples as training data.

    Args:
        tenant_id: Tenant to optimize for.
        agents: List of agent names to optimize.
        trigger_dataset: Phoenix dataset name with scored trace examples.
        config_manager: Optional ConfigManager (for testing). If None,
            creates default from config.json.
        phoenix_endpoint: Optional Phoenix HTTP URL (for testing). If None,
            reads from SystemConfig.telemetry_url.
        schemas_dir: Schema directory for the strategy memory's backend.
    """
    from cogniverse_foundation.telemetry.manager import get_telemetry_manager

    if config_manager is None:
        config_manager = _cli_config_manager()

    telemetry_manager = get_telemetry_manager(otlp_endpoint=telemetry_otlp_endpoint)
    telemetry_provider = telemetry_manager.get_provider(tenant_id=tenant_id)

    # Load trigger dataset from Phoenix
    from phoenix.client import Client as PhoenixSyncClient

    system_config = config_manager.get_system_config()
    if phoenix_endpoint is None:
        phoenix_endpoint = system_config.telemetry_url
    sync_client = PhoenixSyncClient(base_url=phoenix_endpoint)

    try:
        trigger_df = _trigger_frame(sync_client, trigger_dataset)
    except Exception as e:
        logger.error(f"Failed to load trigger dataset '{trigger_dataset}': {e}")
        return {"status": "failed", "error": str(e)}

    results = {}
    from cogniverse_foundation.config.utils import get_config

    config_utils = get_config(tenant_id=tenant_id, config_manager=config_manager)
    llm_config = config_utils.get_llm_config()
    llm_endpoint = llm_config.resolve("optimization")

    checkpointer = await _TriggeredOptCheckpointer.maybe_resume(
        config_manager=config_manager,
        telemetry_manager=telemetry_manager,
        tenant_id=tenant_id,
        agents=agents,
        trigger_dataset=trigger_dataset,
        phoenix_endpoint=phoenix_endpoint,
    )

    for agent_name in agents:
        if checkpointer is not None and agent_name in checkpointer.done_agents():
            results[agent_name] = checkpointer.stored_result(agent_name)
            logger.info(
                "Resuming: agent '%s' already optimized, skipping recompile",
                agent_name,
            )
            continue

        agent_df = trigger_df[trigger_df["agent"] == agent_name]
        if agent_df.empty:
            logger.info(f"No training data for agent '{agent_name}', skipping")
            results[agent_name] = {"status": "skipped", "reason": "no_data"}
            continue

        low_scoring = agent_df[agent_df["category"] == "low_scoring"]
        high_scoring = agent_df[agent_df["category"] == "high_scoring"]

        logger.info(
            f"Optimizing {agent_name}: "
            f"{len(low_scoring)} negative, {len(high_scoring)} positive examples"
        )

        try:
            if agent_name == CITED_ANSWER:
                # The writer is scored and rewritten on the LM that serves
                # it; no bootstrap teacher takes part.
                result = await _optimize_cited_answer(
                    low_scoring_df=low_scoring,
                    high_scoring_df=high_scoring,
                    config_manager=config_manager,
                    telemetry_provider=telemetry_provider,
                    tenant_id=tenant_id,
                )
            else:
                teacher_endpoint = resolve_teacher_endpoint(llm_config)
                probe_teacher_endpoint(teacher_endpoint)
                result = await _optimize_agent(
                    agent_name=agent_name,
                    low_scoring_df=low_scoring,
                    high_scoring_df=high_scoring,
                    llm_endpoint=llm_endpoint,
                    config_manager=config_manager,
                    telemetry_provider=telemetry_provider,
                    tenant_id=tenant_id,
                    teacher_endpoint=teacher_endpoint,
                )
            results[agent_name] = result
            if checkpointer is not None:
                await checkpointer.record(agent_name, result)
        except Exception as e:
            logger.error(f"Optimization failed for {agent_name}: {e}")
            results[agent_name] = {"status": "failed", "error": str(e)}

    results |= await _distill_strategies(
        tenant_id=tenant_id,
        trigger_df=trigger_df,
        system_config=system_config,
        llm_endpoint=llm_endpoint,
        config_manager=config_manager,
        schemas_dir=schemas_dir,
    )

    if checkpointer is not None:
        had_failure = any(
            isinstance(results.get(a), dict) and results[a].get("status") == "failed"
            for a in agents
        )
        await checkpointer.finalize(had_failure)

    return results


async def run_triggered_evaluation(
    tenant_id: str,
    trigger_dataset: str,
    config_manager=None,
    phoenix_endpoint: str | None = None,
) -> dict:
    """Score the tenant's golden set after a triggered run's training.

    Runs once serving is restored, since each golden row is searched through
    the runtime on the tenant's default profile for its modality; a tenant
    missing one of those profiles, or that never uploaded a golden set, is
    skipped. Moves the baseline when the golden MRR beat it, and grows the
    golden set with the trigger dataset's high-scoring live queries.
    """
    from phoenix.client import Client as PhoenixSyncClient

    from cogniverse_agents.optimizer.golden_set_ground_truth import (
        GoldenSetGroundTruthMissingError,
    )
    from cogniverse_foundation.config.utils import get_config
    from cogniverse_runtime.quality_monitor import (
        QualityMonitor,
        SearchProfileNotSelectedError,
        golden_search_profiles,
    )

    if config_manager is None:
        config_manager = _cli_config_manager()
    system_config = config_manager.get_system_config()
    if phoenix_endpoint is None:
        phoenix_endpoint = system_config.telemetry_url
    trigger_df = _trigger_frame(
        PhoenixSyncClient(base_url=phoenix_endpoint), trigger_dataset
    )
    tenant_config = get_config(tenant_id=tenant_id, config_manager=config_manager)
    llm_endpoint = tenant_config.get_llm_config().resolve("optimization")
    if not llm_endpoint.api_base:
        raise ValueError("LLMEndpointConfig.api_base required for the golden eval")

    monitor = QualityMonitor(
        tenant_id=tenant_id,
        runtime_url=system_config.agent_registry_url,
        phoenix_http_endpoint=phoenix_endpoint,
        llm_base_url=llm_endpoint.api_base,
        llm_model=llm_endpoint.model,
        golden_dataset_path="data/testset/evaluation/sample_videos_retrieval_queries.json",
        search_profiles=golden_search_profiles(tenant_config),
    )
    try:
        try:
            golden = await monitor.evaluate_golden_set()
        except (GoldenSetGroundTruthMissingError, SearchProfileNotSelectedError) as exc:
            return exc.to_result()
        # baseline_mrr is the prior baseline snapshotted BEFORE this result
        # was stored — reading the store here would compare the run to itself.
        baseline_updated = golden.mean_mrr > (golden.baseline_mrr or 0)
        if baseline_updated:
            await monitor.update_baseline(golden_result=golden)
        candidates = _golden_set_candidates(trigger_df)
        if candidates:
            await monitor.grow_golden_set(candidates)
    finally:
        await monitor.close()
    return {
        "status": "success",
        "mrr": golden.mean_mrr,
        "ndcg": golden.mean_ndcg,
        "precision_at_5": golden.mean_precision_at_5,
        "baseline_mrr": golden.baseline_mrr,
        "baseline_updated": baseline_updated,
        "golden_set_growth": len(candidates),
    }


def _golden_set_candidates(trigger_df) -> list:
    """High-scoring live queries eligible for golden-set growth."""
    candidates = []
    high_scoring = trigger_df[trigger_df["category"] == "high_scoring"]
    for _, row in high_scoring.iterrows():
        try:
            score = float(row.get("score", 0))
        except (TypeError, ValueError):
            logger.warning(
                "Skipping golden-set candidate with non-numeric score %r",
                row.get("score"),
            )
            continue
        if score >= 0.8:
            candidates.append(
                {
                    "query": row.get("query", ""),
                    "expected_videos": [],
                    "ground_truth": "",
                    "query_type": "live_traffic",
                    "source": "quality_monitor",
                }
            )
    return candidates


async def _optimize_agent(
    agent_name: str,
    low_scoring_df,
    high_scoring_df,
    llm_endpoint,
    config_manager,
    telemetry_provider,
    tenant_id: str,
    teacher_endpoint=None,
) -> dict:
    """Run DSPy optimization for a specific agent using scored examples.

    A held-out slice of the high-scoring rows plus the low-scoring rows (as
    known-bad probes) score the currently-active baseline first; at or above
    the tenant's ``optimization_skip_above_score`` nothing is compiled.
    Otherwise the compile trains on the remaining high-scoring rows and the
    candidate is promoted to serving only when the tenant's promotion gate
    finds it enough above that same baseline score.
    """
    import json as _json

    if agent_name not in _SERVE_TARGET:
        return {"status": "skipped", "reason": f"no_signature_for_{agent_name}"}

    # Build labeled examples from the positives FIRST — an all-failure agent
    # has nothing to bootstrap from and must say so, including how many
    # negatives were on the table, before any LM setup.
    import dspy

    trainset = []
    for _, row in high_scoring_df.iterrows():
        query = row.get("query", "")
        output = row.get("output", "{}")
        if isinstance(output, str):
            try:
                output = _json.loads(output)
            except Exception:
                output = {}
        if not isinstance(output, dict):
            output = {}

        trainset.append(
            _served_example(agent_name, query, output, row.get("score", 0.8))
        )

    if not trainset:
        return await _reflect_or_skip(
            agent_name=agent_name,
            low_scoring_df=low_scoring_df,
            llm_endpoint=llm_endpoint,
            config_manager=config_manager,
            telemetry_provider=telemetry_provider,
            tenant_id=tenant_id,
            teacher_endpoint=teacher_endpoint,
        )

    from cogniverse_agents.optimizer.dspy_agent_optimizer import (
        DSPyAgentPromptOptimizer,
    )

    optimizer = DSPyAgentPromptOptimizer()
    optimizer.initialize_language_model(
        llm_endpoint, teacher_endpoint_config=teacher_endpoint
    )

    train, holdout = _split_train_holdout(trainset)
    negatives = _negative_probes(agent_name, low_scoring_df)

    from dspy.teleprompt import BootstrapFewShot

    from cogniverse_agents.optimizer.artifact_manager import ArtifactManager

    teleprompter = BootstrapFewShot(
        max_bootstrapped_demos=optimizer.optimization_settings[
            "max_bootstrapped_demos"
        ],
        max_labeled_demos=optimizer.optimization_settings["max_labeled_demos"],
        max_rounds=optimizer.optimization_settings["max_rounds"],
        max_errors=optimizer.optimization_settings["max_errors"],
        teacher_settings=optimizer.optimization_settings["teacher_settings"],
    )

    module = _served_module(agent_name)
    gate = _promotion_gate_from_config(tenant_id, config_manager)

    try:
        artifact_manager = ArtifactManager(telemetry_provider, tenant_id)
        baseline_score, skipped = await _score_served_or_skip(
            artifact_manager,
            agent_name,
            holdout,
            negatives,
            optimizer.lm,
            gate,
            tenant_id,
            len(train),
        )
        if skipped is not None:
            return skipped

        # initialize_language_model only sets optimizer.lm, so the compile gets
        # it task-locally — the same binding every other mode uses.
        with dspy.context(lm=optimizer.lm):
            compiled = teleprompter.compile(module, trainset=train)

        return await _score_and_serve(
            artifact_manager,
            agent_name,
            compiled,
            holdout,
            negatives,
            optimizer.lm,
            gate,
            baseline_score,
            len(train),
        )

    except BaselineNotReconstructableError as exc:
        return {
            "status": "failed",
            "reason": "baseline_not_reconstructable",
            "error": str(exc),
        }
    except Exception as e:
        logger.error(f"DSPy compilation failed for {agent_name}: {e}")
        return {"status": "failed", "error": str(e)}


# What the teacher's reply to the request of an answer the citation check
# rejected must score (``_written_answer_score``) to become an example: at most
# half the words of any of its sentences shared with a sentence that answer
# left uncited.
TEACHER_EXAMPLE_MIN_SCORE = 0.5
WORKED_EXAMPLES_OPTIMIZER = "WorkedExamples"


@dataclass(frozen=True)
class AnswerProbe:
    """A recorded answer a writer is scored on. ``judge(reply, teacher)``
    gives the request's parts as the teacher judges ``reply`` beside the
    teacher's reply recorded with the answer."""

    recorded: Any
    judge: Callable[[Any, Any], tuple]


def _written_answer_score(reply, recorded, judge=None) -> float:
    """What a writer's ``reply`` to a recorded request earns, 0.0 or more.

    A reply the citation check rejects earns nothing. Against an accepted
    answer recorded with the teacher's reply, ``judge`` reads the reply
    beside the teacher's and it earns 1.0 only when it states every part the
    items hold and no other. Against an accepted answer recorded alone it
    earns 1.0 unless it has no sentence where the recorded answer had one.
    Against a rejected answer it earns one less the closest token overlap
    between one of its sentences and a sentence the recorded answer left
    uncited, so repeating the rejected sentence with a citation attached
    earns nothing.

    Raises:
        ValueError: the answer was recorded with the teacher's reply and no
            ``judge`` was given.
    """
    from cogniverse_agents.optimizer.cited_answer_examples import (
        answers_what_items_hold,
    )

    if not reply.accepted:
        return 0.0
    if recorded.accepted:
        if recorded.teacher is None:
            return 1.0 if reply.sentences or not recorded.sentences else 0.0
        if judge is None:
            raise ValueError(
                f"the reply to {recorded.request!r} can only be scored by the "
                "teacher's judge: the answer was recorded with the teacher's reply"
            )
        parts = judge(reply, recorded.teacher)
        return 1.0 if answers_what_items_hold(parts) else 0.0
    repeated = max(
        (
            _token_f1(sentence.text, uncited)
            for sentence in reply.sentences
            for uncited in recorded.uncited
        ),
        default=0.0,
    )
    return 1.0 - repeated


def _recorded_answers(scored_df) -> list:
    """The written answers a trigger dataset's rows hold, in row order."""
    from cogniverse_agents.optimizer.cited_answer_examples import recorded_answer

    return [
        recorded_answer(str(row.get("query", "")), json.loads(row.get("output")))
        for _, row in scored_df.iterrows()
    ]


def _cited_answer_lm(config_manager, tenant_id: str):
    """The LM the tenant's answer writer is served by."""
    import dspy

    from cogniverse_agents.cited_answer_agent import CITED_ANSWER_AGENT
    from cogniverse_foundation.config.semantic_router import routed_lm_context_for
    from cogniverse_foundation.config.utils import get_config

    llm_config = get_config(
        tenant_id=tenant_id, config_manager=config_manager
    ).get_llm_config()
    with routed_lm_context_for(
        config_manager,
        tenant_id,
        CITED_ANSWER_AGENT,
        endpoint=llm_config.resolve(CITED_ANSWER_AGENT),
    ):
        return dspy.settings.lm


def _writer_with_examples(accepted: list, rejected: list, teacher_lm):
    """A writer carrying worked examples, and the examples it carries.

    Examples are picked from ``accepted``. While a shape is short of
    examples the teacher's reply to each of the ``rejected`` requests in turn
    is offered. The reply recorded with an answer is offered when the judged
    parts say it states every part the items hold and no other. An answer
    recorded alone has the stock writer answer on the LM ``teacher_lm()``
    builds, which is called at most once, and that reply is offered when it
    scores ``TEACHER_EXAMPLE_MIN_SCORE`` or more against the rejected answer.
    """
    import dspy

    from cogniverse_agents.optimizer.cited_answer_examples import (
        pick_examples,
        teacher_answers_what_items_hold,
        written_reply,
    )

    picked = pick_examples(accepted)
    lm = None
    for recorded in rejected:
        if not picked.has_room():
            break
        reply = recorded.teacher
        if reply is not None:
            usable = teacher_answers_what_items_hold(recorded.parts)
        else:
            if lm is None:
                lm = teacher_lm()
            with dspy.context(lm=lm):
                reply = written_reply(
                    _served_module(CITED_ANSWER), recorded.request, recorded.items
                )
            usable = _written_answer_score(reply, recorded) >= TEACHER_EXAMPLE_MIN_SCORE
        if usable:
            picked.offer(reply)
    module = _served_module(CITED_ANSWER)
    module.writer.demos = picked.in_order()
    return module, picked


def _fit_writer_examples(module, writer_lm, answers: list) -> tuple[int, int]:
    """Cut ``module``'s examples to the leading ones with which every one of
    the recorded requests in ``answers`` still fits the window serving
    ``writer_lm``. Returns ``(kept, picked)``.

    Raises:
        ContextWindowUnavailableError: ``writer_lm`` does not know the window
            of the endpoint serving it.
    """
    from cogniverse_foundation.config.body_bounded_lm import BodyBoundedLM
    from cogniverse_foundation.config.token_budget import (
        ContextWindowUnavailableError,
        TokenBudget,
    )

    allowance = (
        writer_lm.prompt_allowance() if isinstance(writer_lm, BodyBoundedLM) else None
    )
    if allowance is None:
        raise ContextWindowUnavailableError(
            f"{getattr(writer_lm, 'model', writer_lm)!r} does not know the "
            "context window of the endpoint serving the answer writer, so its "
            "examples cannot be sized"
        )
    bounded = _bound_candidate_demos(
        module,
        budget=TokenBudget(
            model=allowance.budget.model,
            context_window=allowance.budget.context_window,
            reserved_output=allowance.budget.reserved_output + allowance.margin,
        ),
        count_tokens=allowance.count_tokens,
        inputs=[
            {"request": answer.request, "items": "\n".join(answer.items)}
            for answer in answers
        ],
        adapters=[module.dspy_adapter],
    )
    return bounded["writer"]


async def _optimize_cited_answer(
    *,
    low_scoring_df,
    high_scoring_df,
    config_manager,
    telemetry_provider,
    tenant_id: str,
) -> dict:
    """Give the answer writer worked examples: its own accepted answers and
    the teacher's replies to the requests it answered badly.

    The high-scoring rows are answers the citation check accepted, the
    low-scoring rows answers it rejected or answers the teacher judged to
    leave out a part the items hold or to state one they do not. Examples
    are picked from the older three quarters of the high rows and the
    teacher's replies to the earlier half of the low ones
    (``_writer_with_examples``). Every high row whose request is not one of
    those picked answers, and the later half of the low rows, are probes;
    what is served is scored on them first and nothing more is done when it
    is at the tenant's ceiling. Otherwise the examples are cut to what fits
    the served window,
    and the writer carrying them is promoted only when the tenant's gate
    finds it enough above the served score on the same probes. Replies are
    written on the LM that serves the writer; the tenant's teacher endpoint
    writes the examples it is asked for and judges every reply to a probe
    recorded with the teacher's reply.
    """

    from cogniverse_agents.optimizer.artifact_manager import ArtifactManager

    accepted = _recorded_answers(high_scoring_df)
    rejected = _recorded_answers(low_scoring_df)
    if not accepted:
        return {
            "status": "skipped",
            "reason": "no_positive_examples",
            "negative_examples": len(rejected),
        }
    from cogniverse_agents.optimizer.cited_answer_examples import pick_examples

    train, _ = _split_train_holdout(accepted)
    picked_requests = {
        example["request"] for example in pick_examples(train).in_order()
    }
    holdout = [
        recorded for recorded in accepted if recorded.request not in picked_requests
    ]
    to_rewrite, rejected_probes = (
        rejected[: len(rejected) // 2],
        rejected[len(rejected) // 2 :],
    )
    gate = _promotion_gate_from_config(tenant_id, config_manager)
    writer_lm = _cited_answer_lm(config_manager, tenant_id)
    built_teacher: list = []

    def teacher_lm():
        from cogniverse_foundation.config.utils import get_config

        if not built_teacher:
            built_teacher.append(
                teacher_lm_or_raise(
                    get_config(
                        tenant_id=tenant_id, config_manager=config_manager
                    ).get_llm_config()
                )
            )
        return built_teacher[0]

    def judge(reply, teacher_reply) -> tuple:
        import dspy

        from cogniverse_agents.optimizer.cited_answer_examples import (
            AnswerPartsModule,
            judged_parts,
        )

        with dspy.context(lm=teacher_lm()):
            return judged_parts(AnswerPartsModule(), reply, teacher_reply)

    holdout = [AnswerProbe(recorded, judge) for recorded in holdout]
    rejected_probes = [AnswerProbe(recorded, judge) for recorded in rejected_probes]

    try:
        artifact_manager = ArtifactManager(telemetry_provider, tenant_id)
        baseline_score, skipped = await _score_served_or_skip(
            artifact_manager,
            CITED_ANSWER,
            holdout,
            rejected_probes,
            writer_lm,
            gate,
            tenant_id,
            len(train),
        )
        if skipped is not None:
            return skipped

        candidate, picked = _writer_with_examples(train, to_rewrite, teacher_lm)
        kept, offered = _fit_writer_examples(
            candidate, writer_lm, [*accepted, *rejected]
        )
        examples = {"picked": picked.counts(), "kept": kept}
        if not kept:
            return {
                "status": "skipped",
                "reason": "no_example_fits",
                "examples": examples,
                "training_examples": len(train),
                "holdout_examples": len(holdout),
                "negative_probes": len(rejected_probes),
            }
        if kept < offered:
            logger.warning(
                "Kept %d of %d examples for the answer writer of %s to fit its "
                "served window",
                kept,
                offered,
                tenant_id,
            )
        return await _score_and_serve(
            artifact_manager,
            CITED_ANSWER,
            candidate,
            holdout,
            rejected_probes,
            writer_lm,
            gate,
            baseline_score,
            len(train),
            extra_result={"examples": examples},
            optimizer=WORKED_EXAMPLES_OPTIMIZER,
        )
    except BaselineNotReconstructableError as exc:
        return {
            "status": "failed",
            "reason": "baseline_not_reconstructable",
            "error": str(exc),
        }
    except Exception as e:
        logger.error(f"Worked examples for the answer writer failed: {e}")
        return {"status": "failed", "error": f"{type(e).__name__}: {e}"}


class BaselineNotReconstructableError(RuntimeError):
    """The active artifact is not a compiled module state the baseline can load."""


def _active_compiled_payload(prompts) -> Optional[str]:
    """The active compiled-module payload, or None when the agent is stock.

    Raises:
        BaselineNotReconstructableError: The agent has an active artifact that
            is not a compiled module state, so the scored baseline cannot be
            rebuilt and a candidate must not be promoted against the stock
            module.
    """
    if not prompts:
        return None
    payload = prompts.get(COMPILED_MODULE_PROMPT_KEY)
    if payload:
        return payload
    raise BaselineNotReconstructableError(
        f"active prompts carry {sorted(prompts)} and no "
        f"{COMPILED_MODULE_PROMPT_KEY}; the baseline cannot be rebuilt"
    )


def _served_module(agent_name: str):
    """A fresh instance of the DSPy module the runtime serves for this agent.

    The compile, the held-out scoring and the published artifact all use this
    one module, so what is scored is exactly what serving loads.
    """
    if agent_name == "search":
        from cogniverse_agents.search_agent import SearchOptimizationModule

        return SearchOptimizationModule()
    if agent_name == "summary":
        from cogniverse_agents.summarizer_agent import SummarizationModule

        return SummarizationModule()
    if agent_name == "report":
        from cogniverse_agents.detailed_report_agent import ReportGenerationModule

        return ReportGenerationModule()
    if agent_name == CITED_ANSWER:
        from cogniverse_agents.cited_answer_agent import CitedAnswerModule

        return CitedAnswerModule()
    raise KeyError(f"no served module for agent {agent_name!r}")


def _signature_for_agent(agent_name: str):
    """The signature the served predictor carries."""
    if agent_name == "search":
        from cogniverse_agents.search_agent import SearchOptimizationSignature

        return SearchOptimizationSignature
    if agent_name == "summary":
        from cogniverse_agents.summarizer_agent import SummaryGenerationSignature

        return SummaryGenerationSignature
    if agent_name == "report":
        from cogniverse_agents.detailed_report_agent import ReportGenerationSignature

        return ReportGenerationSignature
    if agent_name == CITED_ANSWER:
        from cogniverse_agents.cited_answer_agent import CitedAnswerSignature

        return CitedAnswerSignature
    raise KeyError(f"no served signature for agent {agent_name!r}")


def _served_inputs(agent_name: str, query: str, output: dict) -> dict:
    """The served signature's input fields for one recorded row."""
    if agent_name == "search":
        return {"query": query, "modality": "video", "top_k": 10}
    if agent_name == "summary":
        return {
            "content": json.dumps(output, default=str),
            "query": query,
            "summary_type": "comprehensive",
            "keyframes": [],
        }
    if agent_name == "report":
        return {
            "content": json.dumps(output, default=str),
            "query": query,
            "report_type": "comprehensive",
            "keyframes": [],
        }
    raise KeyError(f"no served inputs for agent {agent_name!r}")


def _served_labels(agent_name: str, query: str, output: dict, score) -> dict:
    """The served signature's output fields for one recorded row. A report's
    lists are labels only when its row recorded them: an empty one would teach
    reports without findings."""
    if agent_name == "search":
        return {"enhanced_query": str(output.get("enhanced_query") or query)}
    if agent_name == "summary":
        return {
            "summary": str(output.get("summary", "")),
            "key_points": str(output.get("key_points", [])),
            "confidence_score": str(score),
        }
    if agent_name == "report":
        return {
            "executive_summary": str(output.get("executive_summary", "")),
            **{
                name: [str(entry) for entry in output[name]]
                for name in ("key_findings", "recommendations")
                if isinstance(output.get(name), list)
            },
        }
    raise KeyError(f"no served labels for agent {agent_name!r}")


def _served_example(agent_name: str, query: str, output: dict, score):
    """One labeled training example in the served signature's own fields."""
    import dspy

    inputs = _served_inputs(agent_name, query, output)
    labels = _served_labels(agent_name, query, output, score)
    return dspy.Example(**inputs, **labels).with_inputs(*inputs)


# The highest score ``_probe_set_score`` can report: every probe scores a
# token-set F1, its complement, or 0/1 non-emptiness.
PROBE_SET_MAX_SCORE = 1.0


async def _score_served_or_skip(
    artifact_manager,
    agent_name: str,
    holdout: list,
    negatives: list,
    optimizer_lm,
    gate: PromotionGate,
    tenant_id: str,
    train_examples: int,
) -> tuple[Optional[float], Optional[dict]]:
    """Score what the agent serves today, before anything is compiled.

    Loads the currently-active compiled module (or the stock served module
    when the agent was never optimized) and scores it on the held-out
    positives + known-bad probes. Returns ``(baseline_score, skipped)``:
    ``skipped`` is the run's outcome when that score is at the tenant's
    ceiling, and ``baseline_score`` is None when there are no probes to score
    on — such a run is never skipped.

    Raises:
        BaselineNotReconstructableError: The active artifact is not a
            compiled module state.
    """
    import dspy

    if not (holdout or negatives):
        return None, None
    served_agent, _ = _SERVE_TARGET[agent_name]
    baseline_module = _served_module(agent_name)
    active_payload = _active_compiled_payload(
        await artifact_manager.load_prompts(served_agent)
    )
    if active_payload is not None:
        load_compiled_module_state(baseline_module, active_payload)
    with dspy.context(lm=optimizer_lm):
        baseline_score = _probe_set_score(
            baseline_module, holdout, negatives, agent_name
        )
    if not gate.skips_compile(baseline_score, PROBE_SET_MAX_SCORE):
        return baseline_score, None
    logger.info(
        "Optimization of %s skipped for %s: served score %.4f is at or above "
        "the ceiling %.4f",
        agent_name,
        tenant_id,
        baseline_score,
        gate.skip_above_score,
    )
    return baseline_score, {
        **_skipped_at_ceiling(baseline_score, gate),
        "training_examples": train_examples,
        "holdout_examples": len(holdout),
        "negative_probes": len(negatives),
    }


async def _score_and_serve(
    artifact_manager,
    agent_name: str,
    compiled,
    holdout: list,
    negatives: list,
    optimizer_lm,
    gate: PromotionGate,
    baseline_score: Optional[float],
    train_examples: int,
    extra_result: Optional[dict] = None,
    optimizer: str = "BootstrapFewShot",
) -> dict:
    """Score a compiled candidate and serve it when it beats the baseline.

    ``baseline_score`` is what ``_score_served_or_skip`` measured before the
    compile; the candidate is scored on the same ``(holdout, negatives)``
    probe set and routed through ``_serve_compiled_prompts`` — promoted only
    when ``gate`` finds it enough above that baseline. Shared by the
    positives-trained path and the reflective all-failure path;
    ``extra_result`` is merged into the returned dict (e.g. ``reflective``).
    """
    import dspy

    candidate_score = None
    if baseline_score is not None:
        with dspy.context(lm=optimizer_lm):
            candidate_score = _probe_set_score(compiled, holdout, negatives, agent_name)

    served = await _serve_compiled_prompts(
        artifact_manager,
        agent_name,
        compiled,
        baseline_score=baseline_score,
        candidate_score=candidate_score,
        gate=gate,
        train_examples=train_examples,
        optimizer=optimizer,
    )

    result = {
        "status": "success",
        "training_examples": train_examples,
        "holdout_examples": len(holdout),
        "negative_probes": len(negatives),
    }
    if extra_result:
        result.update(extra_result)
    if served:
        result["served"] = served
    return result


def _promotion_gate_from_config(tenant_id: str, config_manager=None) -> PromotionGate:
    """The tenant's promotion gate.

    ``optimization_improvement_threshold``, ``optimization_gap_share`` and
    ``optimization_skip_above_score`` come from the deployment's
    ``automation_rules.optimization_triggers``; the tenant's routing config
    replaces the share and the ceiling when it sets them.

    A config store that cannot answer and a value outside its range both
    raise: a run gated on defaults the operator did not set would promote or
    skip against the wrong bar.
    """
    from cogniverse_agents.routing.config import OptimizationTriggersConfig
    from cogniverse_foundation.config.utils import (
        create_default_config_manager,
        get_config,
    )

    manager = config_manager or create_default_config_manager()
    cfg = get_config(tenant_id=tenant_id, config_manager=manager)
    automation_rules = cfg.get("automation_rules") or {}
    triggers = OptimizationTriggersConfig(
        **(automation_rules.get("optimization_triggers") or {})
    ).model_dump()
    routing = manager.get_routing_config(tenant_id=tenant_id)
    gap_share = routing.optimization_gap_share
    skip_above_score = routing.optimization_skip_above_score
    return PromotionGate(
        improvement_threshold=float(triggers["optimization_improvement_threshold"]),
        gap_share=float(
            triggers["optimization_gap_share"] if gap_share is None else gap_share
        ),
        skip_above_score=float(
            triggers["optimization_skip_above_score"]
            if skip_above_score is None
            else skip_above_score
        ),
    )


def _population_floor_from_config(
    tenant_id: str,
    config_manager=None,
    optimizer_type: str = "query_enhancement",
) -> tuple[int, int]:
    """The tenant's promotion floor: (min_samples, min_unique_queries)."""

    manager = config_manager or _cli_config_manager()
    routing = manager.get_routing_config(tenant_id=tenant_id)
    optimizer_floor = routing.optimizer_floors.get(optimizer_type)
    if optimizer_floor is not None:
        tenant_floor = None
        if isinstance(optimizer_floor, dict):
            tenant_floor = _population_floor_from_floor_config(
                optimizer_floor,
                routing.min_samples_for_optimization,
                routing.min_unique_queries,
            )
        if tenant_floor is not None:
            return tenant_floor
        logger.warning(
            "Ignoring malformed optimizer floor for tenant %r optimizer %r: %r",
            tenant_id,
            optimizer_type,
            optimizer_floor,
        )

    shipped_optimizer_floor = _shipped_population_floor_from_config(optimizer_type)
    if shipped_optimizer_floor is not None:
        return shipped_optimizer_floor

    return (
        int(routing.min_samples_for_optimization),
        int(routing.min_unique_queries),
    )


def _population_floor_from_floor_config(
    floor_config: dict,
    fallback_min_samples: int,
    fallback_min_unique: int,
) -> tuple[int, int] | None:
    """Normalize a population-floor mapping into the promoted threshold pair."""
    try:
        return (
            int(floor_config.get("min_samples_for_optimization", fallback_min_samples)),
            int(floor_config.get("min_unique_queries", fallback_min_unique)),
        )
    except (TypeError, ValueError):
        return None


def _shipped_population_floor_from_config(
    optimizer_type: str,
) -> tuple[int, int] | None:
    """Load the shipped optimizer floor for ``optimizer_type`` if present."""
    try:
        raw_config = json.loads(SHIPPED_CONFIG_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        logger.warning(
            "Unable to read shipped optimization floors from %s: %s",
            SHIPPED_CONFIG_PATH,
            exc,
        )
        return None

    routing_config = raw_config.get("routing")
    if not isinstance(routing_config, dict):
        logger.warning(
            "Shipped optimization floors at %s are missing routing.optimization_config",
            SHIPPED_CONFIG_PATH,
        )
        return None

    optimization_config = routing_config.get("optimization_config")
    if not isinstance(optimization_config, dict):
        logger.warning(
            "Shipped optimization floors at %s are missing routing.optimization_config",
            SHIPPED_CONFIG_PATH,
        )
        return None

    optimizer_floors = optimization_config.get("optimizer_floors")
    if not isinstance(optimizer_floors, dict):
        logger.warning(
            "Shipped optimization floors at %s are missing routing.optimization_config.optimizer_floors",
            SHIPPED_CONFIG_PATH,
        )
        return None

    shipped_floor = optimizer_floors.get(optimizer_type)
    if shipped_floor is None:
        return None
    if not isinstance(shipped_floor, dict):
        logger.warning(
            "Shipped optimization floor for %s at %s is malformed",
            optimizer_type,
            SHIPPED_CONFIG_PATH,
        )
        return None

    return _population_floor_from_floor_config(
        shipped_floor,
        optimization_config.get(
            "min_samples_for_optimization",
            100,
        ),
        optimization_config.get("min_unique_queries", 3),
    )


def _training_selection_from_config(
    config_manager,
    tenant_id: str,
    optimizer_type: str,
) -> TrainingSelectionKnobs:
    """The tenant's training-selection knobs for a given optimizer."""

    manager = config_manager or _cli_config_manager()
    routing = manager.get_routing_config(tenant_id=tenant_id)
    resolved: Dict[str, Any] = {}

    tenant_training_selection = routing.training_selection.get(optimizer_type)
    if tenant_training_selection is not None:
        if isinstance(tenant_training_selection, dict):
            tenant_values, tenant_malformed = _training_selection_values_from_config(
                tenant_training_selection
            )
            resolved.update(tenant_values)
            if tenant_malformed:
                logger.warning(
                    "tenant=%r optimizer=%r has malformed training_selection entry: %r",
                    tenant_id,
                    optimizer_type,
                    tenant_training_selection,
                )
        else:
            logger.warning(
                "tenant=%r optimizer=%r has malformed training_selection entry: %r",
                tenant_id,
                optimizer_type,
                tenant_training_selection,
            )

    shipped_training_selection = _shipped_training_selection_from_config(optimizer_type)
    if shipped_training_selection is not None:
        shipped_values, _ = _training_selection_values_from_config(
            shipped_training_selection
        )
        for field_name, value in shipped_values.items():
            resolved.setdefault(field_name, value)

    defaults = _TRAINING_SELECTION_DEFAULTS
    return TrainingSelectionKnobs(
        int(resolved.get("trainset_cap", defaults.trainset_cap)),
        float(resolved.get("mmr_lambda", defaults.mmr_lambda)),
        int(
            resolved.get(
                "low_confirmation_threshold", defaults.low_confirmation_threshold
            )
        ),
        int(resolved.get("downweight_age_days", defaults.downweight_age_days)),
        float(resolved.get("downweight_factor", defaults.downweight_factor)),
        resolved.get(
            "confirmation_score_threshold",
            defaults.confirmation_score_threshold,
        ),
    )


def _training_selection_values_from_config(
    training_selection_config: dict,
) -> tuple[Dict[str, Any], bool]:
    """Normalize a training-selection mapping into typed knob values."""
    resolved: Dict[str, Any] = {}
    malformed = False
    for field_name, converter in _TRAINING_SELECTION_FIELDS:
        if field_name not in training_selection_config:
            continue
        try:
            resolved[field_name] = converter(training_selection_config[field_name])
        except (TypeError, ValueError):
            malformed = True
    return resolved, malformed


def _shipped_training_selection_from_config(
    optimizer_type: str,
) -> dict | None:
    """Load the shipped training-selection mapping for ``optimizer_type``."""
    try:
        raw_config = json.loads(SHIPPED_CONFIG_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        logger.warning(
            "Unable to read shipped training selection from %s: %s",
            SHIPPED_CONFIG_PATH,
            exc,
        )
        return None

    routing_config = raw_config.get("routing")
    if not isinstance(routing_config, dict):
        logger.warning(
            "Shipped training selection at %s are missing routing.optimization_config",
            SHIPPED_CONFIG_PATH,
        )
        return None

    optimization_config = routing_config.get("optimization_config")
    if not isinstance(optimization_config, dict):
        logger.warning(
            "Shipped training selection at %s are missing routing.optimization_config",
            SHIPPED_CONFIG_PATH,
        )
        return None

    training_selection = optimization_config.get("training_selection")
    if not isinstance(training_selection, dict):
        logger.warning(
            "Shipped training selection at %s are missing routing.optimization_config.training_selection",
            SHIPPED_CONFIG_PATH,
        )
        return None

    shipped_training_selection = training_selection.get(optimizer_type)
    if shipped_training_selection is None:
        return None
    if not isinstance(shipped_training_selection, dict):
        logger.warning(
            "Shipped training selection for %s at %s is malformed",
            optimizer_type,
            SHIPPED_CONFIG_PATH,
        )
        return None

    return shipped_training_selection


def _selection_summary(selection_report: SelectionReport) -> Dict[str, Any]:
    return {
        "selection": {
            "pool": selection_report.pool,
            "deduped": selection_report.deduped,
            "cap": selection_report.cap,
            "mmr_applied": selection_report.mmr_applied,
            "decayed_count": selection_report.decayed_count,
            "decayed_example_ids": selection_report.decayed_example_ids,
        }
    }


async def _apply_training_selection(
    *,
    artifact_manager,
    config_manager,
    tenant_id: str,
    optimizer_type: str,
    artifact_key: str,
    train_records: List[Dict[str, Any]],
    embedder_url: Optional[str],
) -> tuple[List[Dict[str, Any]], SelectionReport]:
    lineage = await artifact_manager.get_version_lineage("model", artifact_key)
    knobs = _training_selection_from_config(config_manager, tenant_id, optimizer_type)
    stats = confirmation_stats(
        lineage,
        score_threshold=knobs.confirmation_score_threshold,
        metric_id=OPTIMIZER_METRIC_IDS[optimizer_type],
    )
    pool = len(train_records)
    if embedder_url is None and pool > knobs.trainset_cap:
        raise RuntimeError(
            "training selection requires --embedder-url when the pool exceeds "
            f"trainset_cap (pool={pool} cap={knobs.trainset_cap})"
        )

    weights = {
        record["example_id"]: decay_weight(
            stats,
            record["example_id"],
            now=datetime.now(timezone.utc),
            knobs=knobs,
        )
        for record in train_records
    }
    selected_records, selection_report = select_training_records(
        train_records,
        weights=weights,
        knobs=knobs,
        embed_fn=lambda texts: embed_texts(embedder_url, texts),
    )
    return selected_records, selection_report


def _reflective_settings_from_config(tenant_id: str, config_manager=None):
    """The tenant's reflective-recompile toggles: (enable, min_failures, budget)."""
    from cogniverse_runtime.quality_monitor_cli import _load_automation_rules

    triggers = _load_automation_rules(
        tenant_id, config_manager=config_manager
    ).optimization_triggers
    return (
        bool(triggers.enable_reflective_recompile),
        int(triggers.min_reflective_failures),
        int(triggers.reflective_max_metric_calls),
    )


async def _reflect_or_skip(
    *,
    agent_name: str,
    low_scoring_df,
    llm_endpoint,
    config_manager,
    telemetry_provider,
    tenant_id: str,
    teacher_endpoint=None,
) -> dict:
    """All-failure fallback: reflective GEPA recompile, or the skip dict.

    Reached when the positives trainset is empty. With reflective recompile
    enabled and enough failing rows, the failing rows are split into a GEPA
    trainset and a held-out negatives slice, GEPA proposes improved
    instructions from the feedback metric, and the candidate goes through the
    SAME ``_score_and_serve`` promotion gate (scored on the held-out negatives,
    no positives). The served module is scored on those negatives first, and
    nothing is compiled when it is already at the tenant's
    ``optimization_skip_above_score``. Otherwise the original skip dict is
    returned unchanged.
    """
    enable, min_failures, max_metric_calls = _reflective_settings_from_config(
        tenant_id, config_manager
    )
    if not enable or agent_name not in _SERVE_TARGET:
        return {
            "status": "skipped",
            "reason": "no_positive_examples",
            "negative_examples": int(len(low_scoring_df)),
        }

    reflect_train_rows, reflect_eval_rows = _split_train_holdout(
        list(low_scoring_df.to_dict("records"))
    )
    if len(reflect_train_rows) < min_failures:
        return {
            "status": "skipped",
            "reason": "insufficient_failures_to_reflect",
            "negative_examples": int(len(low_scoring_df)),
        }

    import pandas as _pd

    from cogniverse_agents.optimizer.artifact_manager import ArtifactManager
    from cogniverse_agents.optimizer.dspy_agent_optimizer import (
        DSPyAgentPromptOptimizer,
    )

    optimizer = DSPyAgentPromptOptimizer()
    optimizer.initialize_language_model(
        llm_endpoint, teacher_endpoint_config=teacher_endpoint
    )
    # Eval negatives are HELD OUT — GEPA compiles on reflect_train_rows only and
    # never sees reflect_eval_rows, so the promotion gate scores against unseen
    # failures.
    eval_negatives = _negative_probes(agent_name, _pd.DataFrame(reflect_eval_rows))
    gate = _promotion_gate_from_config(tenant_id, config_manager)

    try:
        artifact_manager = ArtifactManager(telemetry_provider, tenant_id)
        baseline_score, skipped = await _score_served_or_skip(
            artifact_manager,
            agent_name,
            [],
            eval_negatives,
            optimizer.lm,
            gate,
            tenant_id,
            len(reflect_train_rows),
        )
        if skipped is not None:
            return skipped
        compiled = _reflective_compile(
            agent_name,
            reflect_train_rows,
            optimizer.lm,
            max_metric_calls,
        )
        return await _score_and_serve(
            artifact_manager,
            agent_name,
            compiled,
            [],
            eval_negatives,
            optimizer.lm,
            gate,
            baseline_score,
            len(reflect_train_rows),
            extra_result={"reflective": True},
        )
    except BaselineNotReconstructableError as exc:
        return {
            "status": "failed",
            "reason": "baseline_not_reconstructable",
            "error": str(exc),
        }
    except Exception as e:
        logger.error(f"Reflective compilation failed for {agent_name}: {e}")
        return {"status": "failed", "error": str(e)}


def _build_gepa(metric, reflection_lm, max_metric_calls: int):
    """Construct the GEPA reflective compiler (isolated seam for testing)."""
    from dspy.teleprompt import GEPA

    return GEPA(
        metric=metric,
        reflection_lm=reflection_lm,
        max_metric_calls=max_metric_calls,
        reflection_minibatch_size=3,
        candidate_selection_strategy="pareto",
    )


def _reflective_metric(agent_name: str):
    """The canonical DSPy feedback metric rewarding a candidate for NOT
    reproducing the recorded failing output.

    DSPy calls a metric with two arguments from ``Evaluate``, three from
    bootstrapped tracing and five from GEPA's feedback path, so the trace and
    predictor context are optional.
    """
    from dspy.teleprompt.gepa.gepa import ScoreWithFeedback

    field = _EVAL_FIELD[agent_name]

    def metric(gold, pred, trace=None, pred_name=None, pred_trace=None):
        bad = str(getattr(gold, "_bad_output", "") or "")
        produced = str(getattr(pred, field, "") or "")
        return ScoreWithFeedback(
            score=float(1.0 - _token_f1(produced, bad)),
            feedback=(
                f"The recorded failing {field} was {bad!r}. Produce a distinct, "
                f"accurate {field} that does not reproduce it."
            ),
        )

    return metric


def _reflective_compile(
    agent_name: str,
    reflect_train_rows: list,
    reflection_lm,
    max_metric_calls: int,
):
    """Recompile an all-failure agent's prompt with dspy.GEPA.

    No positive demonstrations exist; GEPA's reflection LM reads the failing
    rollouts plus ``_reflective_metric``'s feedback and proposes improved
    instructions. Each failing row becomes a GEPA training example carrying the
    signature's input fields plus a ``_bad_output`` attribute holding the
    recorded failing output the candidate must avoid.
    """
    import dspy

    field = _EVAL_FIELD[agent_name]

    trainset = []
    for row in reflect_train_rows:
        query = row.get("query", "")
        output = row.get("output", "{}")
        if isinstance(output, str):
            try:
                output = json.loads(output)
            except Exception:
                output = {}
        if not isinstance(output, dict):
            output = {}

        inputs = _served_inputs(agent_name, query, output)
        example = dspy.Example(
            **inputs, _bad_output=str(output.get(field, ""))
        ).with_inputs(*inputs)
        trainset.append(example)

    metric = _reflective_metric(agent_name)
    gepa = _build_gepa(metric, reflection_lm, max_metric_calls)
    with dspy.context(lm=reflection_lm):
        return gepa.compile(_served_module(agent_name), trainset=trainset)


# Where a triggered-mode compile is served from: the DISPATCH agent name the
# overlay resolves artefacts under, and the predictor attribute on that
# agent's DSPy module whose instructions the overlay swaps.
CITED_ANSWER = "cited_answer"
_SERVE_PREDICTOR = {
    "search": "search_optimizer",
    "summary": "summarizer",
    "report": "report_generator",
    CITED_ANSWER: "writer",
}
_SERVE_TARGET = {
    agent_name: (serving_agent(agent_name), predictor)
    for agent_name, predictor in _SERVE_PREDICTOR.items()
}


def compiled_by_triggered_run(agent_name: str) -> bool:
    """Whether a triggered run compiles ``agent_name``: it has a serve
    target. For any other agent the run reports ``no_signature_for_<name>``."""
    return agent_name in _SERVE_TARGET


def distilled_for_by_triggered_run(agent_name: str) -> bool:
    """Whether the strategies a triggered run distils from ``agent_name``'s
    trigger rows are read: the agent that serves it holds memory and reads
    the strategies learned for it (``MemoryAwareMixin.reads_strategies``)."""
    import importlib

    from cogniverse_agents.memory_aware_mixin import MemoryAwareMixin
    from cogniverse_runtime.config_loader import ConfigLoader

    module_path, class_name = ConfigLoader.AGENT_CLASSES[
        serving_agent(agent_name)
    ].split(":")
    agent_cls = getattr(importlib.import_module(module_path), class_name)
    return issubclass(agent_cls, MemoryAwareMixin) and agent_cls.reads_strategies


def served_by_triggered_run(agent_name: str) -> bool:
    """Whether a triggered run does anything for ``agent_name``: compiles it,
    or distils strategies its serving agent reads."""
    return compiled_by_triggered_run(agent_name) or distilled_for_by_triggered_run(
        agent_name
    )


# Held-out eval wiring per agent, matching the signatures the runtime SERVES:
# the input kwargs taken from each example and the primary output field scored
# against the example's label.
_EVAL_FIELD = {
    "search": "enhanced_query",
    "summary": "summary",
    "report": "executive_summary",
}
_EVAL_INPUTS = {
    "search": ("query", "modality", "top_k"),
    "summary": ("content", "query", "summary_type", "keyframes"),
    "report": ("content", "query", "report_type", "keyframes"),
}


def _probe_score(pred, label: str, agent_name: str) -> float:
    """Token-F1 of the served output field against the label (or plain
    non-emptiness when the label is empty)."""
    text = str(getattr(pred, _EVAL_FIELD[agent_name], "") or "")
    if str(label or "").strip():
        return _token_f1(text, label)
    return 1.0 if text.strip() else 0.0


def _token_f1(predicted: str, label: str) -> float:
    """Whitespace-token set F1 between casefolded predicted and label tokens."""
    pred = set(str(predicted or "").casefold().split())
    lab = set(str(label or "").casefold().split())
    if not pred or not lab:
        return 0.0
    overlap = len(pred & lab)
    if overlap == 0:
        return 0.0
    precision = overlap / len(pred)
    recall = overlap / len(lab)
    return 2 * precision * recall / (precision + recall)


def _split_train_holdout(examples: list) -> tuple[list, list]:
    """Deterministic tail holdout: ~25% (min 1) once there are 2+ examples."""
    n = len(examples)
    if n <= 1:
        return list(examples), []
    k = max(1, n // 4)
    return list(examples[:-k]), list(examples[-k:])


def is_scoreable(record: dict) -> bool:
    """True when the served record has any scoreable context."""
    return bool(
        str(record.get("source_text") or "").strip()
        or str(record.get("grounding_context") or "").strip()
    )


def _profile_selection_is_scoreable(record: dict) -> bool:
    """Profile selection records are labeled by ``selected_profile`` itself."""
    return bool(str(record.get("selected_profile") or "").strip())


def _holdout_example_id_family(record: dict) -> str:
    """Return the known holdout family encoded by ``example_id``."""
    example_id = str(record.get("example_id") or "").strip()
    if example_id.startswith("span:"):
        return "span"
    if example_id.startswith("approved:"):
        return "approved"
    if example_id.startswith("truth:"):
        return "truth"
    raise ValueError(f"Unknown example_id family for holdout split: {example_id!r}")


def _served_span_is_holdout_eligible(record: dict) -> bool:
    """True for served ``span:`` rows, false for approved rows."""
    family = _holdout_example_id_family(record)
    if family == "span":
        return True
    if family == "approved":
        return False
    example_id = str(record.get("example_id") or "").strip()
    raise ValueError(
        "served-span holdout accepts only span: or approved: example_id; "
        f"got {example_id!r}"
    )


def _ground_truth_is_holdout_eligible(record: dict) -> bool:
    """True for tenant truth rows, false for approved rows."""
    family = _holdout_example_id_family(record)
    if family == "truth":
        return True
    if family == "approved":
        return False
    example_id = str(record.get("example_id") or "").strip()
    raise ValueError(
        "ground-truth holdout accepts only truth: or approved: example_id; "
        f"got {example_id!r}"
    )


def _default_holdout_is_eligible(record: dict) -> bool:
    """Fallback holdout family gate used by direct splitter tests."""
    family = _holdout_example_id_family(record)
    return family in {"span", "truth"}


def _served_scoreable_indices(
    records: list[dict], scoreable_predicate=is_scoreable
) -> list[int]:
    """Indices of served span records that can safely contribute to holdout."""
    return [
        index
        for index, record in enumerate(records)
        if _served_span_is_holdout_eligible(record) and scoreable_predicate(record)
    ]


def _scoreable_first(records: list[dict]) -> tuple[list[dict], int]:
    """Scoreable records first, unscoreable after, each in original order.

    BootstrapFewShot walks the trainset in order and stops once it has its
    demos. A record ``_query_enhancement_quality`` cannot score is a
    guaranteed rejection, so it is walked last and only when the scoreable
    records did not fill the demos. Returns the ordering and the unscoreable
    count.
    """
    scoreable = [record for record in records if is_scoreable(record)]
    unscoreable = [record for record in records if not is_scoreable(record)]
    return scoreable + unscoreable, len(unscoreable)


@dataclass(frozen=True)
class HoldoutSplit:
    train: list[dict]
    holdout: list[dict]
    distinct_queries: int
    holdout_queries: int

    def __iter__(self):
        yield self.train
        yield self.holdout


def _split_served_holdout(
    records: list[dict],
    min_holdout: int,
    *,
    scoreable_predicate=is_scoreable,
    holdout_eligible_predicate=_served_span_is_holdout_eligible,
) -> HoldoutSplit:
    """Serve the tail of distinct scoreable served-span query keys."""
    return _split_holdout(
        records,
        min_holdout,
        scoreable_predicate=scoreable_predicate,
        holdout_eligible_predicate=holdout_eligible_predicate,
    )


def _split_holdout(
    records: list[dict],
    min_holdout: int,
    *,
    scoreable_predicate=is_scoreable,
    holdout_eligible_predicate=_default_holdout_is_eligible,
) -> HoldoutSplit:
    """Serve the tail of distinct scoreable query keys for eligible rows."""
    eligible_flags = []
    scoreable_indices = []
    for index, record in enumerate(records):
        eligible = holdout_eligible_predicate(record)
        eligible_flags.append(eligible)
        if eligible and scoreable_predicate(record):
            scoreable_indices.append(index)
    if len(scoreable_indices) < min_holdout:
        return HoldoutSplit(list(records), [], 0, 0)

    query_positions: dict[str, list[int]] = {}
    for index in scoreable_indices:
        query = str(records[index].get("query", "") or "").strip().casefold()
        query_positions.setdefault(query, []).append(index)

    distinct_query_keys = list(query_positions)
    distinct_queries = len(distinct_query_keys)
    holdout_queries = max(1, distinct_queries // 4) if distinct_queries else 0
    holdout_query_keys = {key for key in distinct_query_keys[-holdout_queries:]}
    query_keys = [
        str(record.get("query", "") or "").strip().casefold() for record in records
    ]
    train = [
        record
        for index, record in enumerate(records)
        if not (eligible_flags[index] and query_keys[index] in holdout_query_keys)
    ]
    holdout = [
        record
        for index, record in enumerate(records)
        if eligible_flags[index] and query_keys[index] in holdout_query_keys
    ]
    return HoldoutSplit(train, holdout, distinct_queries, holdout_queries)


def _negative_probes(agent_name: str, low_scoring_df, limit: int = 20) -> list:
    """Known-bad probes from the human-flagged failures that triggered the
    recompile: ``(inputs, failing_output)`` pairs. For summary/report a
    candidate is rewarded for NOT reproducing the failing output on the same
    inputs; for search (label-free) the candidate is scored on producing a
    VALID analysis where the recorded one failed."""
    import json as _json

    field = _EVAL_FIELD.get(agent_name)
    probes = []
    for _, row in low_scoring_df.iterrows():
        query = row.get("query", "")
        output = row.get("output", "{}")
        if isinstance(output, str):
            try:
                output = _json.loads(output)
            except Exception:
                output = {}
        if not isinstance(output, dict):
            output = {}
        bad = str(output.get(field, ""))
        if agent_name == "search":
            if not str(query).strip():
                continue
            probes.append((_served_inputs(agent_name, query, output), bad))
        else:
            if not bad:
                continue
            probes.append(
                (
                    {
                        "search_results": _json.dumps(output, default=str),
                        "query_context": query,
                        "analysis_depth": "detailed",
                    },
                    bad,
                )
            )
        if len(probes) >= limit:
            break
    return probes


def _probe_set_score(module, holdout, negatives, agent_name: str) -> float:
    """Mean score of ``module`` over the probe set.

    Held-out positives contribute ``_probe_score`` against the labeled output;
    negatives contribute ``1 - F1`` against the recorded failing output, so a
    module is rewarded for not reproducing it. The answer writer's probes are
    ``AnswerProbe`` recorded answers, each scored by ``_written_answer_score``
    on a reply written within the budget serving gives an answer.
    The baseline and the candidate are each scored by one call over the same
    probes.
    """
    if agent_name == CITED_ANSWER:
        from cogniverse_agents.cited_answer_agent import CITED_ANSWER_BUDGET_S
        from cogniverse_agents.optimizer.cited_answer_examples import written_reply

        scores = [
            _written_answer_score(
                written_reply(
                    module,
                    probe.recorded.request,
                    probe.recorded.items,
                    CITED_ANSWER_BUDGET_S,
                ),
                probe.recorded,
                probe.judge,
            )
            for probe in (*holdout, *negatives)
        ]
        if not scores:
            raise ValueError(f"no probes to score the {agent_name} module on")
        return sum(scores) / len(scores)

    input_keys = _EVAL_INPUTS[agent_name]
    label_field = _EVAL_FIELD[agent_name]

    scores = []
    for ex in holdout:
        pred = module(**{k: getattr(ex, k) for k in input_keys})
        scores.append(_probe_score(pred, getattr(ex, label_field), agent_name))
    for inputs, bad_output in negatives:
        pred = module(**inputs)
        produced = str(getattr(pred, label_field, "") or "")
        scores.append(1.0 - _token_f1(produced, bad_output))
    if not scores:
        raise ValueError(f"no probes to score the {agent_name} module on")
    return sum(scores) / len(scores)


async def _serve_compiled_prompts(
    artifact_manager,
    agent_name: str,
    compiled,
    *,
    baseline_score: Optional[float] = None,
    candidate_score: Optional[float] = None,
    gate: PromotionGate,
    train_examples: Optional[int] = None,
    optimizer: str = "BootstrapFewShot",
):
    """Publish a compiled module's whole state IF it beats the active baseline.

    Serving goes through ``ArtifactManager.promote_if_better``: only a
    candidate ``gate`` finds enough above the baseline on the
    held-out eval flips active (versioned save → canary → active, so the
    per-request overlay serves it on the next dispatch). A losing candidate
    is recorded in the experiments ledger and never touches live traffic;
    ``--mode rollback`` still restores prior versions.

    Without eval scores nothing is promoted — an ungated promote can regress
    live traffic, which is exactly what the gate exists to prevent.

    What is published is the compiled module's own ``dump_state()`` — the
    instructions AND the learned demonstrations that produced the winning
    score — so serving loads the exact object that was scored.

    Returns ``None`` when the compile produced no module state, otherwise a
    dict with ``served_agent``/``version``/``active``/``promoted`` plus the
    scores (or a ``reason`` when no eval material was available).
    """
    target = _SERVE_TARGET.get(agent_name)
    if target is None:
        return None
    served_agent, _ = target

    dump_state = getattr(compiled, "dump_state", None)
    state = dump_state() if callable(dump_state) else None
    if not state:
        logger.warning("Compiled %s module has no state — nothing to serve", agent_name)
        return None
    serialized = serialize_compiled_module(compiled)
    # Serving loads the payload into a fresh served module on every request, so
    # a payload that module cannot load must not reach the active artifact.
    load_compiled_module_state(_served_module(agent_name), serialized)

    if baseline_score is None or candidate_score is None:
        logger.warning(
            "No held-out eval material for %s — compiled prompts NOT promoted",
            agent_name,
        )
        return {
            "served_agent": served_agent,
            "version": None,
            "active": False,
            "promoted": False,
            "reason": "no_eval_material",
        }

    record = await artifact_manager.promote_if_better(
        agent_type=served_agent,
        candidate_prompts={COMPILED_MODULE_PROMPT_KEY: serialized},
        candidate_demos=None,
        baseline_score=baseline_score,
        candidate_score=candidate_score,
        gate=gate,
        max_score=PROBE_SET_MAX_SCORE,
        serve_versioned=True,
        optimizer=optimizer,
        train_examples=train_examples,
    )
    promoted = bool(record.promoted)
    version = record.extra_metrics.get("served_version") if promoted else None
    logger.info(
        "Compiled %s prompts %s (candidate=%.4f baseline=%.4f required_gain=%.4f)%s",
        agent_name,
        "PROMOTED" if promoted else "rejected",
        candidate_score,
        baseline_score,
        gate.required_gain(baseline_score, PROBE_SET_MAX_SCORE),
        f" — serving as {served_agent} v{version} (active)" if promoted else "",
    )
    return {
        "served_agent": served_agent,
        "version": version,
        "active": promoted,
        "promoted": promoted,
        "baseline_score": baseline_score,
        "candidate_score": candidate_score,
    }


def _prune_aged_files(root: str, *, older_than_days: float) -> dict:
    """Delete files under ``root`` whose mtime is older than the cutoff.

    Returns a dict ``{"scanned": N, "deleted": M, "errors": [..]}`` so
    the workflow log captures exact numbers — the assertion contract
    for the daily-cleanup e2e test depends on tight outcome reporting,
    not opaque ``cleanup completed`` markers.

    Silent no-op when ``root`` does not exist or is not a directory —
    the cron container may run on a pod that doesn't mount that path
    (e.g. ``/logs`` only exists when the runtime container mounts a
    log PVC). Logged at INFO so the workflow run records "skipped: no
    such path".
    """
    import time as _t
    from pathlib import Path as _Path

    summary: dict = {"path": root, "scanned": 0, "deleted": 0, "errors": []}
    p = _Path(root)
    if not p.is_dir():
        summary["skipped"] = f"path {root!r} is not a directory"
        return summary

    cutoff = _t.time() - older_than_days * 86400
    for entry in p.rglob("*"):
        if not entry.is_file():
            continue
        summary["scanned"] += 1
        try:
            if entry.stat().st_mtime < cutoff:
                entry.unlink()
                summary["deleted"] += 1
        except OSError as exc:
            summary["errors"].append(f"{entry}: {exc}")
    return summary


def _vacuum_config_metadata(*, keep_versions: int) -> dict:
    """Drain config_metadata version bloat across every config_id.

    Per-write pruning in ``VespaConfigStore.set_config`` keeps fresh
    writes bounded, but a backlog can accumulate when ``keep_versions``
    is bumped or when a backend write path skipped the prune (e.g. an
    older runtime image). One-off sweep here brings stale rows down
    to ``keep_versions`` per config_id and returns the count dropped
    so the workflow log proves the work happened.
    """
    from cogniverse_vespa.config.config_store import VespaConfigStore

    cm = _cli_config_manager()
    store = cm.store
    if not isinstance(store, VespaConfigStore):
        return {
            "skipped": f"store is {type(store).__name__}, expected VespaConfigStore"
        }

    dropped = store.prune_all_configs(keep=keep_versions)
    return {"dropped": dropped, "keep_versions": keep_versions}


async def _forget_deleted_tenants(config_manager, *, retention_days: float) -> dict:
    """Remove the marks and leases of tenants deleted ``retention_days`` ago,
    through the Redis the runtime's system config names."""
    from cogniverse_agents.routing.annotation_queue import AnnotationQueue
    from cogniverse_runtime.admin import tenant_manager
    from cogniverse_runtime.shared_state import connect_shared_state_redis

    redis = await connect_shared_state_redis(
        config_manager.get_system_config().redis_url,
        client_name="cogniverse-daily-cleanup",
    )
    try:
        tenant_manager.set_annotation_queue(AnnotationQueue(redis))
        tenant_manager.set_ingestion_redis(redis)
        return await tenant_manager.forget_deleted_tenants(
            config_manager, older_than=timedelta(days=retention_days)
        )
    finally:
        tenant_manager.set_annotation_queue(None)
        tenant_manager.set_ingestion_redis(None)
        await redis.aclose()


class CleanupRootError(ValueError):
    """A cleanup root is missing or unsafe to sweep."""

    def __init__(self, parameter: str, reason: str):
        self.parameter = parameter
        super().__init__(f"{parameter}: {reason}")


def _validate_cleanup_root(parameter: str, value: str | Path | None) -> str:
    if value is None or not str(value).strip():
        raise CleanupRootError(parameter, "an explicit directory is required")
    root = Path(value).resolve()
    if root in {Path("/"), Path("/tmp"), Path("/var/tmp"), Path.home().resolve()}:
        raise CleanupRootError(parameter, f"forbidden cleanup root: {root}")
    if not root.is_dir():
        raise CleanupRootError(parameter, f"not an existing directory: {root}")
    executable = Path(sys.executable).absolute()
    if (
        executable.is_relative_to(root)
        or executable.parent.resolve().is_relative_to(root)
        or executable.resolve().is_relative_to(root)
    ):
        raise CleanupRootError(parameter, f"contains the running interpreter: {root}")
    for origin in (Path(__file__).resolve(), Path.cwd().resolve()):
        for candidate in (origin, *origin.parents):
            if (candidate / ".git").exists():
                if candidate.is_relative_to(root):
                    raise CleanupRootError(
                        parameter, f"contains the repository checkout: {root}"
                    )
                break
    return str(root)


async def run_cleanup(
    tenant_id: Optional[str],
    log_retention_days: int,
    memory_retention_days: int,
    *,
    log_dir: str | Path | None,
    temp_dir: str | Path | None,
    temp_retention_days: float,
    schemas_dir: str | Path,
    config_keep_versions: int,
    deleted_tenant_retention_days: float,
) -> dict:
    """Daily-cleanup workflow body: memory + logs + temp + config vacuum +
    deleted tenants.

    Per-tenant Mem0 cleanup is schema-driven (per-kind TTLs in the
    KnowledgeRegistry), skips every pinned target, and touches only tenants
    whose memory schema is already deployed: a tenant without one is reported
    as skipped and nothing is ever deployed on its behalf. Every per-tenant entry is
    ``{"status": "completed", "deleted_by_kind": {...}}``,
    ``{"status": "skipped", "reason": ...}`` or
    ``{"status": "failed", "error": ...}``; ``memory_cleanup_summary``
    carries the three counts and a non-zero ``failed`` fails the run.
    The other four steps:

      * Log rotation under the explicit ``log_dir`` removes files older
        than ``log_retention_days``.
      * Temp cleanup under the explicit ``temp_dir`` removes files older
        than ``temp_retention_days``.
      * Config metadata retains the latest ``config_keep_versions`` versions.
      * A global sweep (no ``tenant_id``) removes the deletion marks and
        operation leases of tenants deleted ``deleted_tenant_retention_days``
        ago or earlier.

    Both roots must be existing dedicated directories. ``CleanupRootError``
    names an invalid parameter before any backend or filesystem cleanup.

    Each section reports exact counts in the result dict so the
    workflow run log proves the work landed — bare "Succeeded" is too
    weak a signal for a maintenance cron.
    """
    log_dir = _validate_cleanup_root("log_dir", log_dir)
    temp_dir = _validate_cleanup_root("temp_dir", temp_dir)

    from cogniverse_core.memory.manager import Mem0MemoryManager
    from cogniverse_core.memory.pinning import PinService
    from cogniverse_core.memory.schema import build_default_registry
    from cogniverse_core.schemas.filesystem_loader import FilesystemSchemaLoader
    from cogniverse_runtime.admin import tenant_manager
    from cogniverse_runtime.memory_init import MEMORY_BASE_SCHEMA, lazy_init_memory

    # tenant_manager.get_backend() refuses to initialise without a
    # SchemaLoader injected up-front. The daily-cleanup CronWorkflow
    # runs as a standalone process (not via the runtime FastAPI app),
    # so it has no app-startup lifespan to call set_schema_loader for
    # it. Wire it here using the same FilesystemSchemaLoader pattern
    # the synthetic mode uses.
    tenant_manager.set_schema_loader(FilesystemSchemaLoader(Path(schemas_dir)))

    # cleanup_with_schema requires a fully-initialised Mem0 instance
    # (it touches mgr.memory.get_all). The Mem0MemoryManager singleton
    # cache returns a bare object on first construction — without
    # lazy_init_memory every tenant returns "Mem0MemoryManager not
    # initialized" and the workflow appears to Succeed while silently
    # processing nothing. Build a config_manager once and reuse for
    # every tenant in the sweep.
    config_manager = _cli_config_manager()
    registry = build_default_registry()
    backend = tenant_manager.get_backend()

    results: Dict[str, Any] = {
        "log_retention_days": log_retention_days,
        "memory_retention_days": memory_retention_days,
    }

    def _cleanup_one(tid: str) -> Dict[str, Any]:
        try:
            if not backend.schema_exists(MEMORY_BASE_SCHEMA, tenant_id=tid):
                return {"status": "skipped", "reason": "no memory schema deployed"}
            mm = Mem0MemoryManager(tenant_id=tid)
            lazy_init_memory(mm, tid, config_manager, auto_create_schema=False)
            # Pins exempt their targets from retention. Reading them raises on
            # an outage, so this tenant is reported failed and nothing is
            # deleted — an unreadable pin must never read as "not pinned".
            pinned_ids = PinService(mm, registry).pinned_target_ids(tid)
            deleted_by_kind = mm.cleanup_with_schema(registry, pinned_ids)
            return {"status": "completed", "deleted_by_kind": dict(deleted_by_kind)}
        except Exception as e:
            return {"status": "failed", "error": f"{type(e).__name__}: {e}"}

    per_tenant: Dict[str, Dict[str, Any]] = {}
    if tenant_id is not None:
        per_tenant[tenant_id] = _cleanup_one(tenant_id)
    else:
        org_ids = await tenant_manager.list_organizations_internal()
        for org_id in org_ids:
            for tenant in await tenant_manager.list_tenants_for_org_internal(org_id):
                tid = tenant.tenant_full_id
                if not tid:
                    continue
                per_tenant[tid] = _cleanup_one(tid)
    results["memory_cleanup"] = per_tenant
    results["memory_cleanup_summary"] = {
        status: sum(1 for entry in per_tenant.values() if entry["status"] == status)
        for status in ("completed", "skipped", "failed")
    }
    results["tenants_processed"] = len(per_tenant)

    results["log_cleanup"] = _prune_aged_files(
        log_dir, older_than_days=float(log_retention_days)
    )

    results["temp_cleanup"] = _prune_aged_files(
        temp_dir, older_than_days=temp_retention_days
    )

    try:
        results["config_vacuum"] = _vacuum_config_metadata(
            keep_versions=config_keep_versions
        )
    except Exception as exc:  # noqa: BLE001 — best-effort vacuum
        results["config_vacuum"] = {"failed": str(exc)}

    if tenant_id is None:
        try:
            results["deleted_tenants"] = await _forget_deleted_tenants(
                config_manager, retention_days=deleted_tenant_retention_days
            )
        except Exception as exc:
            logger.exception("Deleted tenants were not forgotten")
            results["deleted_tenants"] = {"failed": f"{type(exc).__name__}: {exc}"}

    return results


# Phoenix span-query retry budget. This helper runs in a per-agent loop, so
# the worst case compounds: 2 attempts x 60s per-attempt timeout + one 5s
# backoff = ~125s per call site on a down/hung Phoenix (3 x 120s + sleeps was
# 370s per agent).
_SPAN_QUERY_ATTEMPTS = 2
_SPAN_QUERY_TIMEOUT_S = 60

# Concurrency for the online-eval per-span scoring. Each span runs synchronous
# structural evaluators then one Phoenix annotation write; the writes dominate
# and are independent, so they overlap through a bounded pool instead of one
# serial round-trip at a time.
_ONLINE_EVAL_CONCURRENCY = 8


async def _query_spans_by_name(
    telemetry_manager,
    telemetry_provider,
    tenant_id: str,
    span_name: str,
    lookback_hours: float,
):
    """Query spans from Phoenix filtered by span name.

    Returns a DataFrame of matching spans, or an empty DataFrame if none found.
    """

    project_name = telemetry_manager.config.get_project_name(tenant_id)

    end_time = datetime.now(timezone.utc)
    start_time = end_time - timedelta(hours=lookback_hours)

    last_exc: Exception | None = None
    for attempt in range(_SPAN_QUERY_ATTEMPTS):
        try:
            spans_df = await asyncio.wait_for(
                telemetry_provider.traces.get_all_spans(
                    project=project_name,
                    start_time=start_time,
                    end_time=end_time,
                    # Server-side name predicate — pulling the whole project
                    # window and filtering client-side costs a full scan of a
                    # project that accumulates thousands of spans a day.
                    filters={"name": span_name},
                ),
                timeout=_SPAN_QUERY_TIMEOUT_S,
            )
            break
        except Exception as e:
            last_exc = e
            logger.warning(
                "Span query for %s failed (attempt %d/%d): %s",
                span_name,
                attempt + 1,
                _SPAN_QUERY_ATTEMPTS,
                e,
            )
            if attempt + 1 < _SPAN_QUERY_ATTEMPTS:
                await asyncio.sleep(5)
    else:
        # A failed query is not "no spans" — reporting no_data here made a
        # Phoenix timeout look like an empty optimization window.
        raise RuntimeError(
            f"Failed to query {span_name} spans from Phoenix after "
            f"{_SPAN_QUERY_ATTEMPTS} attempts"
        ) from last_exc

    if spans_df.empty:
        return spans_df

    return spans_df[spans_df["name"] == span_name]


def _approved_example_exact_metric(example, prediction, trace=None) -> bool:
    """Accept a bootstrapped demonstration only when every reviewed label matches."""
    del trace
    expected = example.labels().toDict()
    return all(
        key in prediction and prediction[key] == value
        for key, value in expected.items()
    )


def _create_teleprompter(
    trainset_size: int,
    teacher_settings: dict | None = None,
    metric=_approved_example_exact_metric,
    metric_threshold: float | None = None,
    max_rounds: int | None = None,
):
    """Select DSPy optimizer config based on training set size.

    Scales BootstrapFewShot parameters for larger training sets:
    - < 50 examples: 4 bootstrapped demos, 8 labeled, 1 round
    - >= 50 examples: 8 bootstrapped demos, 16 labeled, 2 rounds

    teacher_settings (e.g. ``{"lm": teacher_lm}``) makes DSPy run the
    bootstrap teacher on the configured teacher endpoint instead of the
    student model teaching itself. ``metric`` decides which teacher traces
    become bootstrapped demos; with ``metric_threshold`` a trace is kept when
    the metric's score reaches it. ``max_rounds`` replaces the size-scaled
    bootstrap round count.
    """
    from dspy.teleprompt import BootstrapFewShot

    if trainset_size >= 50:
        logger.info(
            "Using scaled BootstrapFewShot for %d examples (>= 50 threshold)",
            trainset_size,
        )
        return BootstrapFewShot(
            metric=metric,
            metric_threshold=metric_threshold,
            max_bootstrapped_demos=8,
            max_labeled_demos=16,
            max_rounds=max_rounds or 2,
            max_errors=10,
            teacher_settings=teacher_settings,
        )

    logger.info("Using BootstrapFewShot for %d examples", trainset_size)
    return BootstrapFewShot(
        metric=metric,
        metric_threshold=metric_threshold,
        max_bootstrapped_demos=4,
        max_labeled_demos=8,
        max_rounds=max_rounds or 1,
        max_errors=5,
        teacher_settings=teacher_settings,
    )


def _project_approved_optimizer_example(
    optimizer_type: str, example: dict[str, Any]
) -> dict[str, Any]:
    """Project a validated approved record onto its production DSPy signature."""
    if optimizer_type == "query_enhancement":
        return {
            "query": example["query"],
            "enhanced_query": example["enhanced_query"],
            "expansion_terms": ", ".join(example["expansion_terms"]),
            "synonyms": ", ".join(example["synonyms"]),
            "context": example["context"],
            "confidence": "0.0",
            "reasoning": example["reasoning"],
        }
    if optimizer_type == "profile":
        return {
            "query": example["query"],
            "available_profiles": example["available_profiles"],
            "selected_profile": example["selected_profile"],
            "confidence": "0.0",
            "reasoning": example["reasoning"],
            "query_intent": example["query_intent"],
            "modality": example["modality"],
            "complexity": example["complexity"],
        }
    if optimizer_type == "entity_extraction":
        return {
            "query": example["query"],
            "entities": [
                {"text": entity["text"], "type": entity["type"]}
                for entity in example["entities"]
            ],
        }
    raise ValueError(
        f"optimizer {optimizer_type!r} has no approved DSPy example projection"
    )


def _approval_storage(config_manager, telemetry_manager, tenant_id: str):
    """The store every review batch a run produces is persisted through."""
    from cogniverse_agents.approval.approval_storage import ApprovalStorageImpl

    return ApprovalStorageImpl.from_system_config(
        config_manager, telemetry_manager, tenant_id
    )


async def _queue_entity_self_consistency_review(
    rows,
    *,
    storage_factory,
    tenant_id: str,
) -> Dict[str, Any]:
    """Queue every sampled example the teacher was not unanimous on.

    A row whose mentions were all unanimous holds no question for a reviewer
    and is not queued. A row the teacher agreed on nothing in carries no
    training example; it is queued with every mention flagged and its query
    is reported under ``NO_UNANIMOUS_KEY``. The review store is built only
    when there is something to persist, so a run that produced no question
    does not depend on it.
    """
    from cogniverse_agents.optimizer.entity_self_consistency import (
        ENTITIES_KEY,
        NO_UNANIMOUS_KEY,
        QUERY_KEY,
        SELF_CONSISTENCY_METADATA_KEY,
        row_confidence,
        row_needs_review,
    )
    from cogniverse_core.approval.interfaces import (
        ApprovalBatch,
        ApprovalStatus,
        ReviewItem,
    )
    from cogniverse_synthetic.registry import APPROVED_TRAINING_AGENT_BY_OPTIMIZER

    optimizer_type = "entity_extraction"
    agent_type = APPROVED_TRAINING_AGENT_BY_OPTIMIZER[optimizer_type]
    flagged = []
    no_unanimous = []
    for row in rows:
        if not row_needs_review(row):
            continue
        if not row["data"][ENTITIES_KEY]:
            no_unanimous.append(row["data"][QUERY_KEY])
        flagged.append(row)
    if not flagged:
        return {"batch_id": None, "rows_queued": 0, NO_UNANIMOUS_KEY: no_unanimous}

    batch_id = f"self_consistency_{optimizer_type}_{uuid.uuid4().hex}"
    batch = ApprovalBatch(
        batch_id=batch_id,
        items=[
            ReviewItem(
                item_id=f"{batch_id}_{index}",
                data=row["data"],
                confidence=row_confidence(row),
                status=ApprovalStatus.PENDING_REVIEW,
                metadata={
                    "agent_type": agent_type,
                    "optimizer_type": optimizer_type,
                    SELF_CONSISTENCY_METADATA_KEY: row["metadata"],
                },
            )
            for index, row in enumerate(flagged)
        ],
        context={
            "tenant_id": tenant_id,
            "agent_type": agent_type,
            "optimizer": optimizer_type,
            "purpose": "optimizer_training",
        },
    )
    persisted_batch_id = await storage_factory().save_batch(batch)
    return {
        "batch_id": persisted_batch_id,
        "rows_queued": len(flagged),
        NO_UNANIMOUS_KEY: no_unanimous,
    }


async def _sample_entity_self_consistency(
    train_records,
    *,
    tenant_id: str,
    llm_config,
    config_manager,
    telemetry_manager,
    record_cause,
) -> Dict[str, Any]:
    """Draw the teacher repeatedly per example and queue what it disagreed on."""
    from cogniverse_agents.entity_extraction_agent import EntityExtractionModule
    from cogniverse_agents.optimizer.entity_self_consistency import (
        NON_VOTES_KEY,
        RETRIES_KEY,
        SELF_CONSISTENCY_MAX_TOKENS,
        SELF_CONSISTENCY_SAMPLES,
        SELF_CONSISTENCY_TEMPERATURE,
        collect_self_consistency_rows,
        row_needs_review,
    )
    from cogniverse_foundation.config.llm_factory import create_sampling_dspy_lm

    sampling_lm = create_sampling_dspy_lm(
        resolve_teacher_endpoint(llm_config),
        temperature=SELF_CONSISTENCY_TEMPERATURE,
        max_tokens=SELF_CONSISTENCY_MAX_TOKENS,
    )
    outcome = await collect_self_consistency_rows(
        train_records,
        EntityExtractionModule,
        lm=sampling_lm,
        samples=SELF_CONSISTENCY_SAMPLES,
        record_cause=record_cause,
    )
    rows = outcome.rows
    queued = await _queue_entity_self_consistency_review(
        rows,
        storage_factory=lambda: _approval_storage(
            config_manager, telemetry_manager, tenant_id
        ),
        tenant_id=tenant_id,
    )
    return {
        "samples": SELF_CONSISTENCY_SAMPLES,
        "temperature": SELF_CONSISTENCY_TEMPERATURE,
        "max_tokens": SELF_CONSISTENCY_MAX_TOKENS,
        "examples_sampled": len(rows),
        "examples_requested": len(train_records),
        RETRIES_KEY: outcome.retries,
        NON_VOTES_KEY: outcome.non_votes,
        "rows_needing_review": sum(1 for row in rows if row_needs_review(row)),
        **queued,
    }


async def _load_approved_synthetic_data(
    telemetry_provider,
    tenant_id: str,
    optimizer_type: str,
) -> list[dict[str, Any]]:
    """Load optimizer inputs from the dataset written by human approval."""
    from cogniverse_agents.approval.approval_storage import (
        validate_approved_dataset_record,
    )
    from cogniverse_core.approval.interfaces import (
        ApprovalStatus,
        approved_synthetic_dataset_name,
    )
    from cogniverse_core.approval.training_schema import (
        validate_approved_training_values,
    )
    from cogniverse_foundation.telemetry.providers.base import DatasetNotFoundError
    from cogniverse_synthetic.registry import (
        APPROVED_TRAINING_AGENT_BY_OPTIMIZER,
    )

    expected_agent_type = APPROVED_TRAINING_AGENT_BY_OPTIMIZER.get(optimizer_type)
    if expected_agent_type is None:
        raise ValueError(
            f"optimizer {optimizer_type!r} has no approved training-data consumer"
        )

    dataset_name = approved_synthetic_dataset_name(tenant_id)
    try:
        dataset_df = await telemetry_provider.datasets.get_dataset(name=dataset_name)
    except DatasetNotFoundError:
        return []
    except Exception as exc:
        raise RuntimeError(
            "Failed to load approved synthetic data for "
            f"tenant={tenant_id} optimizer={optimizer_type} "
            f"dataset={dataset_name}"
        ) from exc

    if dataset_df is None:
        raise RuntimeError(
            "Approved synthetic dataset provider returned no frame for "
            f"tenant={tenant_id} optimizer={optimizer_type} "
            f"dataset={dataset_name}"
        )
    if dataset_df.empty:
        return []

    bookkeeping_fields = {
        "item_id",
        "confidence",
        "status",
        "created_at",
        "reviewed_at",
    }
    approved = []
    for position, (_, row) in enumerate(dataset_df.iterrows()):
        record = row.get("input")
        if not isinstance(record, dict):
            raise ValueError(
                f"Approved synthetic dataset row {position} has no input record"
            )
        record = validate_approved_dataset_record(
            record,
            tenant_id=dataset_name.removeprefix("approved_synthetic_data-"),
            dataset_name=dataset_name,
            position=position,
        )
        if record.get("status") != ApprovalStatus.APPROVED.value:
            continue
        if record.get("context.optimizer") != optimizer_type:
            continue

        agent_type = record.get("metadata.agent_type")
        if agent_type != expected_agent_type:
            raise ValueError(
                f"Approved synthetic dataset row {position} for "
                f"optimizer={optimizer_type} requires "
                f"metadata.agent_type={expected_agent_type!r}, got {agent_type!r}"
            )

        example = {}
        for key, value in record.items():
            if (
                key in bookkeeping_fields
                or key.startswith("metadata.")
                or key.startswith("context.")
            ):
                continue
            example[key] = value
        validate_approved_training_values(
            example,
            expected_agent_type,
            context=(
                f"Approved synthetic dataset row {position} for "
                f"optimizer={optimizer_type}"
            ),
        )
        example["example_id"] = f"approved:{record['item_id']}"
        approved.append(example)

    logger.info(
        "Loaded %d/%d approved synthetic examples from %s for %s",
        len(approved),
        len(dataset_df),
        dataset_name,
        optimizer_type,
    )
    return approved


def _format_exception_chain(exc: BaseException) -> str:
    """Render ``exc`` and its causal chain as a single readable string."""
    parts: list[str] = []
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        parts.append(f"{type(current).__name__}: {current}")
        current = current.__cause__ or current.__context__
    return " -> ".join(parts)


def _monthly_report_percentile_index(latency_count: int, q: float) -> int:
    if latency_count <= 0:
        raise ValueError("latency_count must be positive")
    return max(0, min(latency_count - 1, int(q * (latency_count - 1))))


def _iter_monthly_report_sorted_latencies(path: Path):
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            text = line.strip()
            if text:
                yield float(text)


def _monthly_report_merge_pass(
    chunk_paths: Sequence[Path],
    *,
    merge_dir: Path,
    pass_index: int,
    fan_in: int = _MONTHLY_REPORT_MERGE_FAN_IN,
) -> list[Path]:
    if fan_in <= 0:
        raise ValueError("fan_in must be positive")

    merged_paths: list[Path] = []
    for batch_index in range(0, len(chunk_paths), fan_in):
        batch = list(chunk_paths[batch_index : batch_index + fan_in])
        if len(batch) == 1:
            merged_paths.append(batch[0])
            continue

        merged_path = merge_dir / (
            f"latencies-merge-{pass_index:02d}-{batch_index:05d}.txt"
        )
        with merged_path.open("w", encoding="utf-8") as output_handle:
            merged = heapq.merge(
                *(_iter_monthly_report_sorted_latencies(path) for path in batch)
            )
            for value in merged:
                output_handle.write(f"{value:.17g}\n")
        merged_paths.append(merged_path)

    return merged_paths


def _monthly_report_percentiles(
    chunk_paths: Sequence[Path],
    latency_count: int,
) -> tuple[float | None, float | None]:
    if latency_count <= 0:
        return None, None

    p50_index = _monthly_report_percentile_index(latency_count, 0.50)
    p95_index = _monthly_report_percentile_index(latency_count, 0.95)
    p50 = None
    p95 = None
    with tempfile.TemporaryDirectory() as merge_dir_name:
        merge_dir = Path(merge_dir_name)
        merged_paths = list(chunk_paths)
        pass_index = 0
        while len(merged_paths) > _MONTHLY_REPORT_MERGE_FAN_IN:
            merged_paths = _monthly_report_merge_pass(
                merged_paths,
                merge_dir=merge_dir,
                pass_index=pass_index,
                fan_in=_MONTHLY_REPORT_MERGE_FAN_IN,
            )
            pass_index += 1

        merged = heapq.merge(
            *(_iter_monthly_report_sorted_latencies(path) for path in merged_paths)
        )
        for index, value in enumerate(merged):
            if index == p50_index:
                p50 = round(float(value), 3)
            if index == p95_index:
                p95 = round(float(value), 3)
            if p50 is not None and p95 is not None:
                break
    return p50, p95


def _monthly_report_span_metrics(frame) -> tuple[int, int, list[float]]:
    span_count = 0
    error_count = 0
    latencies: list[float] = []

    for row in frame.itertuples(index=False):
        span_count += 1
        if not span_succeeded(getattr(row, "status_code", None)):
            error_count += 1

        start_time = getattr(row, "start_time", None)
        end_time = getattr(row, "end_time", None)
        if start_time is None or end_time is None:
            continue
        try:
            latency_ms = (end_time - start_time).total_seconds() * 1000.0
        except Exception:
            continue
        if latency_ms >= 0:
            latencies.append(float(latency_ms))

    return span_count, error_count, latencies


async def _collect_monthly_report_performance(
    trace_store,
    *,
    project: str,
    start_time: datetime,
    end_time: datetime,
    page_size: int = _MONTHLY_REPORT_SPAN_PAGE_SIZE,
) -> dict:
    span_count = 0
    error_count = 0
    latency_count = 0
    latency_sum = 0.0
    chunk_paths: list[Path] = []

    with tempfile.TemporaryDirectory() as chunk_dir:
        async for frame in trace_store.iter_spans(
            project=project,
            start_time=start_time,
            end_time=end_time,
            page_size=page_size,
            columns=_MONTHLY_REPORT_SPAN_COLUMNS,
        ):
            frame_span_count, frame_error_count, latencies = (
                _monthly_report_span_metrics(frame)
            )
            span_count += frame_span_count
            error_count += frame_error_count
            if latencies:
                latencies.sort()
                latency_count += len(latencies)
                latency_sum += sum(latencies)
                chunk_path = Path(chunk_dir) / (f"latencies-{len(chunk_paths):05d}.txt")
                chunk_path.write_text(
                    "\n".join(f"{latency:.17g}" for latency in latencies)
                )
                chunk_paths.append(chunk_path)
            del latencies
            del frame

        latency_ms_mean = (
            round(latency_sum / latency_count, 3) if latency_count else None
        )
        latency_ms_p50, latency_ms_p95 = _monthly_report_percentiles(
            chunk_paths, latency_count
        )

    error_rate = round(error_count / span_count, 4) if span_count else 0.0
    return {
        "span_count": int(span_count),
        "latency_ms_mean": latency_ms_mean,
        "latency_ms_p50": latency_ms_p50,
        "latency_ms_p95": latency_ms_p95,
        "error_rate": error_rate,
    }


async def run_monthly_reports(
    output_dir: str,
    lookback_hours: float = 24.0 * 30,
    telemetry_otlp_endpoint: str | None = None,
    *,
    schemas_dir: Path,
) -> dict:
    """Generate the monthly usage + performance report.

    Replaces the standalone ``monthly-reports`` CronWorkflow that was
    a kubectl-applied stub (echoed empty JSON). This version collects
    real data:

      * **usage**: total orgs, total tenants per org, total schemas
        deployed per tenant (from organization_metadata + tenant_metadata).
      * **performance**: per-tenant span count, mean / p50 / p95 latency
        across every span the project emitted in the lookback window,
        plus error rate (the share of spans that ended with an ERROR
        status).

    Writes ``usage-YYYYMM.json`` and ``performance-YYYYMM.json`` to
    ``output_dir`` so a follow-up workflow step can upload to MinIO via
    ``mc cp``. Returns a summary the workflow log captures verbatim.
    """
    import json
    from pathlib import Path

    from cogniverse_foundation.telemetry.manager import get_telemetry_manager
    from cogniverse_runtime.admin import tenant_manager

    _cli_config_manager()  # warm config singletons
    from cogniverse_core.schemas.filesystem_loader import FilesystemSchemaLoader

    tenant_manager.set_schema_loader(FilesystemSchemaLoader(schemas_dir))

    period = datetime.now(timezone.utc).strftime("%Y%m")
    generated_at = datetime.now(timezone.utc).isoformat()
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    # --- usage ---
    org_ids = await tenant_manager.list_organizations_internal()
    usage_per_org: Dict[str, Any] = {}
    total_tenants = 0
    total_schemas = 0
    for oid in org_ids:
        tenants = await tenant_manager.list_tenants_for_org_internal(oid)
        per_org_tenants = []
        for t in tenants:
            schemas = list(t.schemas_deployed or [])
            per_org_tenants.append(
                {
                    "tenant_full_id": t.tenant_full_id,
                    "tenant_name": t.tenant_name,
                    "status": t.status,
                    "schema_count": len(schemas),
                    "schemas_deployed": schemas,
                }
            )
            total_schemas += len(schemas)
        total_tenants += len(per_org_tenants)
        usage_per_org[oid] = {
            "tenant_count": len(per_org_tenants),
            "tenants": per_org_tenants,
        }
    usage_report = {
        "period": period,
        "generated_at": generated_at,
        "summary": {
            "org_count": len(org_ids),
            "tenant_count": total_tenants,
            "schema_count": total_schemas,
        },
        "organizations": usage_per_org,
    }
    usage_path = out / f"usage-{period}.json"
    usage_path.write_text(json.dumps(usage_report, indent=2, default=str))

    # --- performance ---
    telemetry_manager = get_telemetry_manager(otlp_endpoint=telemetry_otlp_endpoint)
    end = datetime.now(timezone.utc)
    start = end - timedelta(hours=lookback_hours)
    perf_per_tenant: Dict[str, Any] = {}
    tenant_ids = [
        t.tenant_full_id
        for oid in org_ids
        for t in await tenant_manager.list_tenants_for_org_internal(oid)
        if t.tenant_full_id
    ]
    for tid in tenant_ids:
        provider = telemetry_manager.get_provider(tenant_id=tid)
        project = telemetry_manager.config.get_project_name(tid)
        try:
            perf_per_tenant[tid] = await _collect_monthly_report_performance(
                provider.traces,
                project=project,
                start_time=start,
                end_time=end,
            )
        except Exception as exc:
            perf_per_tenant[tid] = {
                "error": (f"phoenix query failed: {_format_exception_chain(exc)}")
            }
            continue
    perf_report = {
        "period": period,
        "generated_at": generated_at,
        "lookback_hours": lookback_hours,
        "tenants": perf_per_tenant,
    }
    perf_path = out / f"performance-{period}.json"
    perf_path.write_text(json.dumps(perf_report, indent=2, default=str))

    result = {
        "period": period,
        "generated_at": generated_at,
        "output_dir": str(out),
        "files_written": [str(usage_path), str(perf_path)],
        "summary": {
            "org_count": len(org_ids),
            "tenant_count": total_tenants,
            "perf_tenants_with_data": sum(
                1
                for v in perf_per_tenant.values()
                if isinstance(v, dict) and v.get("span_count", 0) > 0
            ),
        },
    }
    # Surface per-tenant Phoenix outages at the TOP level so the cron's
    # _run_failed gate sees them and exits non-zero. Without this a total
    # Phoenix outage wrote an all-errors report yet the cron reported
    # Succeeded (the per-tenant "phoenix query failed" strings lived only in
    # the file and didn't match _run_failed's failed:/error: prefix), so the
    # dropped monthly reports were never regenerated. The usage/Vespa side
    # already exits non-zero by propagating — this aligns the perf side and
    # makes the chained cause visible in the workflow JSON.
    perf_errors = sorted(
        tid
        for tid, v in perf_per_tenant.items()
        if isinstance(v, dict) and v.get("error")
    )
    if perf_errors:
        result["failed"] = perf_errors
        result["failed_details"] = {
            tid: perf_per_tenant[tid]["error"] for tid in perf_errors
        }
    return result


SIMBA_ARTIFACT_KEY = "simba_query_enhancement"
_QUERY_ENHANCEMENT_INPUTS = ("query", "source_text", "grounding_context")


def _query_enhancement_example(record: Dict[str, Any]):
    """A DSPy example carrying a served call's real inputs and outputs."""
    import dspy

    fields = {
        "query": record["query"],
        "source_text": record["source_text"],
        "grounding_context": record["grounding_context"],
        "enhanced_query": record["enhanced_query"],
        "expansion_terms": ", ".join(record["expansion_terms"]),
        "synonyms": ", ".join(record["synonyms"]),
        "context": ", ".join(record["context"]),
        "confidence": str(record["confidence"]),
    }
    if record.get("reasoning"):
        fields["reasoning"] = record["reasoning"]
    return dspy.Example(**fields).with_inputs(*_QUERY_ENHANCEMENT_INPUTS)


_PROFILE_SELECTION_INPUTS = ("query", "available_profiles")


def _profile_selection_example(record: Dict[str, Any]):
    """A DSPy example carrying a profile-selection span or approved record."""
    import dspy

    available_profiles = record.get("available_profiles", "")
    if isinstance(available_profiles, (list, tuple, set)):
        available_profiles = ", ".join(
            str(profile).strip()
            for profile in available_profiles
            if str(profile).strip()
        )
    fields = {
        "query": record["query"],
        "available_profiles": available_profiles,
        "selected_profile": record["selected_profile"],
    }
    for key in ("confidence", "reasoning", "query_intent", "modality", "complexity"):
        if key in record and record[key] not in (None, ""):
            fields[key] = str(record[key]) if key == "confidence" else record[key]
    return dspy.Example(**fields).with_inputs(*_PROFILE_SELECTION_INPUTS)


def _distinct_inputs(examples, keys) -> List[Dict[str, Any]]:
    """Each distinct ``keys`` input among ``examples``, in first-seen order."""
    seen: Dict[tuple, Dict[str, Any]] = {}
    for example in examples:
        values = {key: getattr(example, key) for key in keys}
        seen.setdefault(tuple(str(values[key]) for key in keys), values)
    return list(seen.values())


def _query_enhancement_scores(module, holdout) -> tuple[float, int]:
    """Mean ``_query_enhancement_quality`` over scoreable holdout rows.

    Served traffic repeats the same call, so a holdout can carry one input
    hundreds of times. The quality reads only the inputs and the module's
    output, so each distinct input is run once and its score counts once per
    row that carries it: the mean and the count are per row, the module calls
    are per distinct input.
    """
    rows_by_input: dict[tuple[str, ...], list] = {}
    for example in holdout:
        key = tuple(
            str(getattr(example, k, "") or "") for k in _QUERY_ENHANCEMENT_INPUTS
        )
        rows_by_input.setdefault(key, [example, 0])[1] += 1
    total = 0.0
    scored_count = 0
    for example, rows in rows_by_input.values():
        score = _query_enhancement_quality(
            module(**{k: getattr(example, k) for k in _QUERY_ENHANCEMENT_INPUTS}),
            example,
        )
        if score is None:
            continue
        total += score * rows
        scored_count += rows
    return (total / scored_count if scored_count else 0.0, scored_count)


async def run_simba_optimization(
    tenant_id: str,
    lookback_hours: float = 24.0,
    telemetry_otlp_endpoint: str | None = None,
    embedder_url: Optional[str] = None,
) -> dict:
    """SIMBA query enhancement optimization.

    Reads cogniverse.query_enhancement spans into served-call records,
    splits them with a served-scoreable holdout, compiles the
    QueryEnhancementAgent's DSPy module via BootstrapFewShot on the trainable
    records, then scores the base module, the persisted artifact and the
    compiled candidate on the holdout with ``_query_enhancement_quality``.
    Below ``min_samples_for_optimization`` or ``min_unique_queries``, the run
    persists an ``insufficient_population`` version and leaves the served
    artifact unchanged.
    """
    from cogniverse_agents.optimizer.artifact_manager import ArtifactManager
    from cogniverse_foundation.telemetry.config import SPAN_NAME_QUERY_ENHANCEMENT
    from cogniverse_foundation.telemetry.manager import get_telemetry_manager

    logger.info(
        "Starting SIMBA optimization for tenant=%s lookback=%dh",
        tenant_id,
        lookback_hours,
    )

    config_manager = _cli_config_manager()
    telemetry_manager = get_telemetry_manager(otlp_endpoint=telemetry_otlp_endpoint)
    telemetry_provider = telemetry_manager.get_provider(tenant_id=tenant_id)

    spans_df = await _query_spans_by_name(
        telemetry_manager,
        telemetry_provider,
        tenant_id,
        SPAN_NAME_QUERY_ENHANCEMENT,
        lookback_hours,
    )

    logger.info("Found %d query_enhancement spans", len(spans_df))

    records = _query_enhancement_pairs(spans_df)
    production_count = len(records)
    synthetic_demos = await _load_approved_synthetic_data(
        telemetry_provider, tenant_id, "query_enhancement"
    )
    for demo in synthetic_demos:
        projected = _project_approved_optimizer_example("query_enhancement", demo)
        records.append(
            {
                "query": projected["query"],
                "source_text": "",
                "grounding_context": "",
                "enhanced_query": projected["enhanced_query"],
                "expansion_terms": [
                    t.strip()
                    for t in projected["expansion_terms"].split(",")
                    if t.strip()
                ],
                "synonyms": [
                    s.strip() for s in projected["synonyms"].split(",") if s.strip()
                ],
                "context": [
                    c.strip() for c in projected["context"].split(",") if c.strip()
                ],
                "confidence": 0.0,
                "reasoning": projected["reasoning"],
                "example_id": demo["example_id"],
                "trainable": True,
            }
        )
    if not records:
        logger.info("No valid production or approved synthetic examples")
        return {"status": "no_data", "spans_found": len(spans_df), "examples": 0}

    artifact_manager = ArtifactManager(telemetry_provider, tenant_id)
    current_blob = await artifact_manager.load_blob("model", SIMBA_ARTIFACT_KEY)
    min_samples, min_unique_queries = _population_floor_from_config(
        tenant_id, config_manager, "simba_query_enhancement"
    )
    min_holdout = max(1, min_samples // 10)
    population = len(records)
    distinct_queries = len({record["query"] for record in records})
    if population < min_samples or distinct_queries < min_unique_queries:
        logger.warning(
            "SIMBA below population floor for %s: population=%d (min %d) "
            "distinct_queries=%d (min %d)",
            tenant_id,
            population,
            min_samples,
            distinct_queries,
            min_unique_queries,
        )
        consumed_example_ids = [record["example_id"] for record in records]
        _, version = await artifact_manager.save_blob_versioned(
            "model",
            SIMBA_ARTIFACT_KEY,
            current_blob or "{}",
            consumed_example_ids=consumed_example_ids,
            decision="insufficient_population",
            scored=False,
            score=None,
            base_score=None,
            candidate_score=None,
            metric_id=QUERY_ENHANCEMENT_METRIC_ID,
        )
        return {
            "status": "insufficient_population",
            "spans_found": len(spans_df),
            "examples": population,
            "distinct_queries": distinct_queries,
            "min_samples": min_samples,
            "min_unique_queries": min_unique_queries,
            "version": version,
        }

    served_scoreable_examples = len(_served_scoreable_indices(records))
    served_examples = production_count
    approved_examples = len(synthetic_demos)
    split = _split_served_holdout(
        records,
        min_holdout,
        holdout_eligible_predicate=_served_span_is_holdout_eligible,
    )
    train_records = split.train
    holdout_records = split.holdout
    distinct_queries = split.distinct_queries
    holdout_queries = split.holdout_queries
    trainable_records = [r for r in train_records if r["trainable"]]
    non_trainable_examples = len(train_records) - len(trainable_records)
    train_records, selection_report = await _apply_training_selection(
        artifact_manager=artifact_manager,
        config_manager=config_manager,
        tenant_id=tenant_id,
        optimizer_type="simba_query_enhancement",
        artifact_key=SIMBA_ARTIFACT_KEY,
        train_records=trainable_records,
        embedder_url=embedder_url,
    )
    train_records, unscoreable_examples = _scoreable_first(train_records)
    selection_summary = _selection_summary(selection_report)
    trainset = [_query_enhancement_example(r) for r in train_records]
    holdout = [_query_enhancement_example(r) for r in holdout_records]
    logger.info(
        "Merged %d synthetic + %d production = %d records: %d trainable, %d holdout",
        len(synthetic_demos),
        production_count,
        len(records),
        len(trainset),
        len(holdout),
    )
    if not holdout:
        logger.warning(
            "No served-scoreable holdout material for %s query enhancement — "
            "nothing persisted",
            tenant_id,
        )
        return {
            "status": "no_eval_material",
            "spans_found": len(spans_df),
            "examples": len(records),
            "served_scoreable_examples": served_scoreable_examples,
            "distinct_queries": distinct_queries,
            "holdout_queries": holdout_queries,
            "non_trainable_examples": non_trainable_examples,
            "unscoreable_examples": unscoreable_examples,
            "training_examples": len(trainset),
            "holdout_examples": 0,
            "holdout_source": "served",
            **selection_summary,
        }

    import dspy

    from cogniverse_agents.query_enhancement_agent import QueryEnhancementModule
    from cogniverse_foundation.config.llm_factory import create_dspy_lm
    from cogniverse_foundation.config.utils import get_config

    config = get_config(tenant_id=tenant_id, config_manager=config_manager)
    llm_config = config.get_llm_config()
    student_endpoint = llm_config.resolve("optimization")
    dspy.configure(lm=create_dspy_lm(student_endpoint))
    gate = _promotion_gate_from_config(tenant_id, config_manager)
    consumed_example_ids = [record["example_id"] for record in records]

    try:
        baseline_score, scored_count = _query_enhancement_scores(
            QueryEnhancementModule(), holdout
        )
        if scored_count == 0:
            logger.warning(
                "No served-scoreable holdout material for %s query enhancement — "
                "nothing persisted",
                tenant_id,
            )
            return {
                "status": "no_eval_material",
                "spans_found": len(spans_df),
                "examples": len(records),
                "served_scoreable_examples": served_scoreable_examples,
                "distinct_queries": distinct_queries,
                "holdout_queries": holdout_queries,
                "non_trainable_examples": non_trainable_examples,
                "unscoreable_examples": unscoreable_examples,
                "training_examples": len(trainset),
                "holdout_examples": 0,
                "holdout_source": "served",
                **selection_summary,
            }

        current_module = await _load_current_artifact_for_scoring(
            optimizer="simba",
            blob_key=SIMBA_ARTIFACT_KEY,
            artifact_manager=artifact_manager,
            current_blob=current_blob,
            module_factory=QueryEnhancementModule,
        )
        current_score = _current_score(
            current_module,
            QueryEnhancementModule,
            baseline_score,
            lambda module: _query_enhancement_scores(module, holdout)[0],
        )
        skipped = await _skip_compile_at_ceiling(
            optimizer="SIMBA",
            tenant_id=tenant_id,
            gate=gate,
            metric_id=QUERY_ENHANCEMENT_METRIC_ID,
            baseline_score=baseline_score,
            current_score=current_score,
            artifact_manager=artifact_manager,
            blob_key=SIMBA_ARTIFACT_KEY,
            module_factory=QueryEnhancementModule,
            consumed_example_ids=consumed_example_ids,
        )
        if skipped is not None:
            return {
                **skipped,
                "spans_found": len(spans_df),
                "examples": len(records),
                "served_examples": served_examples,
                "approved_examples": approved_examples,
                "served_scoreable_examples": served_scoreable_examples,
                "distinct_queries": distinct_queries,
                "holdout_queries": holdout_queries,
                "non_trainable_examples": non_trainable_examples,
                "unscoreable_examples": unscoreable_examples,
                "training_examples": len(trainset),
                "holdout_examples": len(holdout),
                "holdout_source": "served",
                **selection_summary,
            }

        compiled = None
        if trainset:
            teleprompter = _create_teleprompter(
                len(trainset),
                teacher_settings={"lm": teacher_lm_or_raise(llm_config)},
                metric=_query_enhancement_metric,
            )
            compiled = teleprompter.compile(QueryEnhancementModule(), trainset=trainset)
            budget, count_tokens = _student_demo_budget(student_endpoint)
            _bound_candidate_demos(
                compiled,
                budget=budget,
                count_tokens=count_tokens,
                inputs=_distinct_inputs(
                    [*trainset, *holdout], _QUERY_ENHANCEMENT_INPUTS
                ),
            )

        candidate_score = (
            _query_enhancement_scores(compiled, holdout)[0]
            if compiled is not None
            else None
        )
    except Exception as e:
        logger.exception("SIMBA compilation failed")
        return {"status": "failed", "error": str(e), **selection_summary}

    decision = _select_simba_artifact(
        baseline_score,
        current_score,
        candidate_score,
        gate,
        OPTIMIZER_METRIC_MAX_SCORES[QUERY_ENHANCEMENT_METRIC_ID],
    )
    # Every run this reached persists a version whose ledger names the examples
    # it consumed; only promote / rollback move the active pointer. The version
    # content is what the run would serve: the candidate for promote / keep, the
    # base state for rollback, the candidate (or base if none compiled) for
    # reject.
    run_module = {
        "promote": compiled,
        "rollback": QueryEnhancementModule(),
    }.get(decision, compiled or QueryEnhancementModule())
    _, version = await artifact_manager.save_blob_versioned(
        "model",
        SIMBA_ARTIFACT_KEY,
        json.dumps(run_module.dump_state(), default=str),
        consumed_example_ids=consumed_example_ids,
        decision=decision,
        scored=candidate_score is not None,
        score=candidate_score,
        base_score=baseline_score,
        candidate_score=candidate_score,
        metric_id=QUERY_ENHANCEMENT_METRIC_ID,
    )
    if decision in ("promote", "rollback"):
        await artifact_manager.activate_version("model", SIMBA_ARTIFACT_KEY, version)
    logger.info(
        "SIMBA optimization %s v%d (baseline=%.3f current=%s candidate=%s, "
        "%d examples)",
        decision,
        version,
        baseline_score,
        current_score,
        candidate_score,
        len(consumed_example_ids),
    )
    return {
        "status": "success",
        "spans_found": len(spans_df),
        "examples": len(records),
        "served_examples": served_examples,
        "approved_examples": approved_examples,
        "served_scoreable_examples": served_scoreable_examples,
        "distinct_queries": distinct_queries,
        "holdout_queries": holdout_queries,
        "non_trainable_examples": non_trainable_examples,
        "unscoreable_examples": unscoreable_examples,
        "training_examples": len(trainset),
        "holdout_examples": len(holdout),
        "holdout_source": "served",
        **selection_summary,
        "baseline_score": baseline_score,
        "current_score": current_score,
        "candidate_score": candidate_score,
        "decision": decision,
        "version": version,
        "consumed_example_ids": consumed_example_ids,
    }


async def _save_workflow_learning_state(
    store,
    *,
    tenant_id: str,
    executions: list,
    profiles: list,
    patterns: dict,
    templates: list,
) -> None:
    """Replace one tenant's workflow learning artifacts through its store."""
    await store.replace_learning_state(
        tenant_id,
        executions,
        profiles,
        patterns,
        templates,
    )


async def run_workflow_optimization(
    tenant_id: str,
    lookback_hours: float = 24.0,
    telemetry_otlp_endpoint: str | None = None,
    max_batches: int | None = None,
) -> dict:
    """Workflow orchestration optimization.

    Reads cogniverse.orchestration spans, feeds them through
    OrchestrationEvaluator to extract WorkflowExecution records,
    then generates workflow templates and agent performance profiles
    and saves them as artifacts. ``max_batches`` caps how many 50-span
    evaluation batches it reads; every span in the window otherwise.
    """

    logger.info(
        "Starting workflow optimization for tenant=%s lookback=%dh",
        tenant_id,
        lookback_hours,
    )

    _cli_config_manager()

    from cogniverse_agents.workflow.intelligence import WorkflowIntelligence

    intelligence = WorkflowIntelligence(tenant_id=tenant_id)

    from cogniverse_agents.routing.orchestration_evaluator import (
        OrchestrationEvaluator,
    )
    from cogniverse_foundation.telemetry.manager import get_telemetry_manager

    get_telemetry_manager(otlp_endpoint=telemetry_otlp_endpoint)

    evaluator = OrchestrationEvaluator(
        workflow_intelligence=intelligence,
        tenant_id=tenant_id,
    )

    evaluation_end_time = datetime.now(timezone.utc)
    spans_found = 0
    workflows_extracted = 0
    batches = 0
    while True:
        eval_result = await evaluator.evaluate_orchestration_spans(
            lookback_hours=lookback_hours,
            batch_size=50,
            evaluation_end_time=evaluation_end_time,
        )
        batches += 1
        spans_found += eval_result["spans_processed"]
        workflows_extracted += eval_result["workflows_extracted"]
        if not eval_result["has_more"]:
            break
        if max_batches is not None and batches >= max_batches:
            logger.info("Workflow optimization stopped at %d batches", batches)
            break

    logger.info("Extracted %d workflow executions from spans", workflows_extracted)

    if workflows_extracted == 0:
        logger.info("No orchestration spans found — nothing to optimize")
        return {
            "status": "no_data",
            "spans_found": spans_found,
            "workflows_extracted": 0,
        }

    # Drop executions whose agent_sequence references an agent that no
    # longer exists in the current configuration. Phoenix retains
    # historical spans across schema changes (e.g. an old agent that was
    # renamed or split into multiple agents), and the workflow optimizer
    # would otherwise persist demos that point at deleted agents —
    # those demos can't be replayed and trip downstream consumers
    # asserting ``agent in known_agents``.
    #
    # Read the live set from ``configs/config.json``'s ``agents`` block.
    # That file is the canonical source of which agents the runtime
    # routes to today. AgentRegistry would be the obvious alternative,
    # but it's populated by HTTP self-registration and starts empty in
    # this process (the optimization CLI runs in its own pod with no
    # agents registered against it), so an AgentRegistry-backed filter
    # would drop *every* demo, not just the stale ones.
    from cogniverse_core.common.tenant_utils import SYSTEM_TENANT_ID
    from cogniverse_foundation.config.utils import (
        get_config,
    )

    _cfg = get_config(
        tenant_id=SYSTEM_TENANT_ID,
        config_manager=_cli_config_manager(),
    )
    _agents_section = (_cfg or {}).get("agents", {})
    from cogniverse_runtime.agent_dispatcher import PLANNED_SEARCH_IN_PROCESS_STEPS

    _configured_agents = {
        name
        for name, body in _agents_section.items()
        if isinstance(body, dict) and body.get("enabled", True)
    }
    # A planned search's deep synthesis is in no ``agents`` block.
    _live_agents = _configured_agents | PLANNED_SEARCH_IN_PROCESS_STEPS
    if not _configured_agents:
        raise RuntimeError(
            "configs/config.json 'agents' block is empty or unreachable; "
            "cannot filter stale workflow demos. Refusing to save "
            "execution_demos because every demo would be flagged stale "
            "(or every demo would slip through unchecked, depending on "
            "the filter's defensive default) — both are wrong."
        )

    def _agents_live(seq) -> bool:
        if isinstance(seq, str):
            seq = [a.strip() for a in seq.split(",") if a.strip()]
        return bool(seq) and all(a in _live_agents for a in seq)

    # Persist through the workflow store — the same registry-resolved store
    # WorkflowIntelligence and the search planner read back. Stale demos
    # (agents absent from the live config) are dropped first; the store owns
    # serialization and the demonstration/blob layout.
    from cogniverse_core.registries import WorkflowStoreRegistry

    store = WorkflowStoreRegistry.get(name="telemetry")

    live_executions = [
        execution
        for execution in intelligence.workflow_history
        if _agents_live(execution.agent_sequence)
    ]
    profiles, templates = intelligence.derive_learning_artifacts(live_executions)
    patterns = (
        dict(intelligence.query_type_patterns)
        if intelligence.query_type_patterns
        else {}
    )

    await _save_workflow_learning_state(
        store,
        tenant_id=tenant_id,
        executions=live_executions,
        profiles=profiles,
        patterns=patterns,
        templates=templates,
    )

    logger.info("Workflow optimization complete")
    return {
        "status": "success",
        "spans_found": spans_found,
        "workflows_extracted": workflows_extracted,
        "execution_demos_saved": len(live_executions),
        "agent_profiles_saved": len(profiles),
        "workflow_templates_saved": len(templates),
    }


async def remember_workflow_plans(
    tenant_id: str, *, schemas_dir: Path, config_manager=None
) -> int:
    """Write what the tenant's stored workflow templates say of planned
    searches into the tenant's memory under ``LEARNED_PLANS_MEMORY``
    (``search_plan_agent.remember_learned_plans``), where the planner reads
    it beside the outcomes of its own requests. Returns how many learned
    plans the memory holds. Raises when the store or the memory cannot be
    reached."""
    from cogniverse_agents.search_plan_agent import remember_learned_plans
    from cogniverse_core.registries import WorkflowStoreRegistry
    from cogniverse_core.registries.agent_registry import (
        planning_agents,
        retrieval_agent_sources,
    )
    from cogniverse_foundation.config.utils import get_config

    if config_manager is None:
        config_manager = _cli_config_manager()
    templates = await WorkflowStoreRegistry.get(name="telemetry").load_templates(
        tenant_id
    )
    declared = get_config(tenant_id=tenant_id, config_manager=config_manager).get(
        "agents", {}
    )
    memory = _tenant_memory(
        tenant_id=tenant_id,
        system_config=config_manager.get_system_config(),
        llm_endpoint=get_config(tenant_id=tenant_id, config_manager=config_manager)
        .get_llm_config()
        .resolve("optimization"),
        config_manager=config_manager,
        schemas_dir=schemas_dir,
        purpose="the search planner's learned plans",
    )
    return await asyncio.to_thread(
        remember_learned_plans,
        memory,
        tenant_id,
        templates,
        retrieval_agent_sources(declared),
        planning_agents(
            declared, config_manager.get_routing_config(tenant_id).capability_agents
        ),
    )


async def run_workflow_learning(
    tenant_id: str,
    lookback_hours: float = 24.0,
    telemetry_otlp_endpoint: str | None = None,
    max_batches: int | None = None,
    *,
    schemas_dir: Path,
    config_manager=None,
) -> dict:
    """The ``workflow`` mode: workflow optimization
    (``run_workflow_optimization``), then the templates it stored written to
    the search planner's memory (``remember_workflow_plans``), counted under
    ``learned_plans_remembered``. A window with no workflow leaves the
    memory as it is."""
    result = await run_workflow_optimization(
        tenant_id=tenant_id,
        lookback_hours=lookback_hours,
        telemetry_otlp_endpoint=telemetry_otlp_endpoint,
        max_batches=max_batches,
    )
    if result["status"] != "success":
        return result
    return {
        **result,
        "learned_plans_remembered": await remember_workflow_plans(
            tenant_id, schemas_dir=schemas_dir, config_manager=config_manager
        ),
    }


GATEWAY_DEFAULT_THRESHOLD = 0.4


def _compute_gateway_thresholds(spans_df) -> dict:
    """Pure function: calibrate gateway thresholds from a spans DataFrame.

    Extracted from :func:`run_gateway_thresholds_optimization` so the
    calibration algorithm can be unit-tested against deterministic inputs.
    The async wrapper handles Phoenix I/O and artifact persistence.

    Returns one of:
    - ``{"status": "no_data", "spans_found": N, "reason": ...}`` when the
      input lacks the required attributes or has no confidence values.
    - ``{"status": "ready", "spans_found": N, "thresholds": {...}}`` with
      the calibrated ``fast_path_confidence_threshold``, ``gliner_threshold``
      and an ``analysis`` subdict.

    The ``ready`` status is not yet ``success`` because the artifact hasn't
    been persisted — the wrapper writes the dataset and converts.
    """
    import pandas as _pd

    if spans_df.empty:
        return {"status": "no_data", "spans_found": 0}

    # The gateway decision is on the canonical output.value slot.
    df = spans_df.copy()

    def _gateway_output(row) -> Dict[str, Any]:
        out = read_span_io(row)["output"]
        return out if isinstance(out, dict) else {}

    gw_outputs = df.apply(_gateway_output, axis=1)
    if gw_outputs.map(bool).sum() == 0:
        return {
            "status": "no_data",
            "spans_found": len(spans_df),
            "reason": "no_gateway_attributes",
        }

    df["_complexity"] = gw_outputs.apply(lambda d: d.get("complexity", ""))
    df["_confidence"] = gw_outputs.apply(lambda d: d.get("confidence", None))

    simple_spans = df[df["_complexity"] == "simple"]
    complex_spans = df[df["_complexity"] == "complex"]

    # Coerce, don't cast: one non-numeric confidence (e.g. an LM emitting
    # "high") must drop that row, not abort the whole tenant recompute.
    confidences = _pd.to_numeric(df["_confidence"], errors="coerce").dropna()
    if confidences.empty:
        return {
            "status": "no_data",
            "spans_found": len(df),
            "reason": "no_confidence_data",
        }

    simple_total = len(simple_spans)
    complex_total = len(complex_spans)
    status_col = "status_code"
    simple_errors = 0
    complex_errors = 0
    if status_col in df.columns:
        if simple_total > 0:
            simple_errors = len(simple_spans[simple_spans[status_col] == "ERROR"])
        if complex_total > 0:
            complex_errors = len(complex_spans[complex_spans[status_col] == "ERROR"])

    simple_error_rate = simple_errors / max(simple_total, 1)
    complex_error_rate = complex_errors / max(complex_total, 1)
    mean_confidence = float(confidences.mean())
    p25_confidence = float(confidences.quantile(0.25))

    # Threshold calibration — if simple routing is failing often, raise the
    # threshold so more queries are searched in a second source and more
    # summaries are planned; if complex routing rarely fails AND mean
    # confidence is high, lower the threshold to keep more queries on one
    # search.
    current = GATEWAY_DEFAULT_THRESHOLD
    if simple_error_rate > 0.2:
        optimized_threshold = min(current + 0.1, 0.95)
    elif complex_error_rate < 0.05 and mean_confidence > 0.8:
        # The floor must sit below the default (0.4), or lowering the
        # threshold would raise it.
        optimized_threshold = max(current - 0.05, 0.3)
    else:
        optimized_threshold = current

    optimized_gliner_threshold = max(0.15, min(p25_confidence * 0.8, 0.5))

    return {
        "status": "ready",
        "spans_found": len(df),
        "thresholds": {
            "fast_path_confidence_threshold": round(optimized_threshold, 3),
            "gliner_threshold": round(optimized_gliner_threshold, 3),
            "analysis": {
                "total_spans": len(df),
                "simple_count": simple_total,
                "complex_count": complex_total,
                "simple_error_rate": round(simple_error_rate, 4),
                "complex_error_rate": round(complex_error_rate, 4),
                "mean_confidence": round(mean_confidence, 4),
                "p25_confidence": round(p25_confidence, 4),
            },
        },
    }


def _required_env(name: str, mode: str) -> str:
    value = os.environ.get(name, "").strip()
    if not value:
        raise ValueError(f"--mode {mode} requires {name}")
    return value


def _pinned_router_base_model() -> str:
    """The local directory of the GLiClass revision the router sidecar
    serves, from the process's Hugging Face cache."""
    from huggingface_hub import snapshot_download

    from cogniverse_foundation.inference_specs import get_inference_service_spec

    spec = get_inference_service_spec("gliclass")
    return snapshot_download(spec.model_id, revision=spec.model_revision)


async def run_router_adapter_training(
    tenant_id: str,
    *,
    base_model: str,
    adapter_storage_uri: str,
    adapter_cache_dir: str,
    schemas_dir: Path,
    open_corpus_uri: str | None = None,
    device: str | None = None,
    options=None,
    telemetry_otlp_endpoint: str | None = None,
    config_manager=None,
    telemetry_manager=None,
    registry=None,
) -> dict:
    """Train a GLiClass router adapter, publish it under
    ``adapter_storage_uri`` and activate it when it is promoted.

    With ``options.question == "source"`` it is the tenant's source adapter,
    trained from its reviewed routing decisions and promoted when it beats
    the base, the shared adapter and the active one on the holdout.
    Generated router queries make up a shortfall below
    ``min_router_examples``, through approval. A tenant run starts from the
    active ``__system__`` adapter when one is registered. With ``"steps"`` or
    ``"wants"`` it is the steps or wants adapter, trained for ``__system__``
    from the recorded requests and promoted when it also passes that
    question's gate. The outcome's
    ``status`` is the promotion decision (``promote``, ``keep``, ``reject``),
    or ``pending_approval`` when generated examples await review.
    """
    import dspy

    from cogniverse_agents.approval import HumanApprovalAgent
    from cogniverse_agents.gateway_agent import served_sources
    from cogniverse_core.adapters import AdapterRegistry

    try:
        from cogniverse_finetuning.orchestrator import (
            FinetuningOrchestrator,
            OrchestrationConfig,
            SyntheticApprovalPending,
        )
    except ImportError as exc:
        raise RuntimeError(
            "router adapter training needs cogniverse-runtime[finetuning]"
        ) from exc
    from cogniverse_core.registries.agent_registry import retrieval_agent_sources
    from cogniverse_foundation.common.tenant_utils import SYSTEM_TENANT_ID
    from cogniverse_foundation.config.llm_factory import create_dspy_lm
    from cogniverse_foundation.config.unified_config import ApprovalConfig
    from cogniverse_foundation.config.utils import get_config
    from cogniverse_foundation.telemetry.manager import get_telemetry_manager
    from cogniverse_runtime.optimization_options import RouterAdapterRunOptions
    from cogniverse_runtime.synthetic_config import parse_synthetic_runtime_config
    from cogniverse_synthetic.approval.confidence_extractor import (
        SyntheticDataConfidenceExtractor,
    )

    options = options or RouterAdapterRunOptions()
    config_manager = config_manager or _cli_config_manager()
    telemetry_manager = telemetry_manager or get_telemetry_manager(
        otlp_endpoint=telemetry_otlp_endpoint
    )
    registry = registry or AdapterRegistry()
    config = get_config(tenant_id=tenant_id, config_manager=config_manager)
    confidence_extractor = SyntheticDataConfidenceExtractor()
    orchestrator = FinetuningOrchestrator(
        telemetry_provider=telemetry_manager.get_provider(tenant_id=tenant_id),
        telemetry_manager=telemetry_manager,
        synthetic_service=_synthetic_service(
            config_manager,
            parse_synthetic_runtime_config(config, tenant_id=tenant_id),
            tenant_id=tenant_id,
            schemas_dir=schemas_dir,
        ),
        approval_agent=HumanApprovalAgent(
            confidence_extractor=confidence_extractor,
            confidence_threshold=ApprovalConfig().confidence_threshold,
            storage=_approval_storage(config_manager, telemetry_manager, tenant_id),
        ),
        registry=registry,
    )
    question = options.question
    if question != "source" and tenant_id != SYSTEM_TENANT_ID:
        raise ValueError(
            f"the {question} adapter is trained for {SYSTEM_TENANT_ID}, which "
            f"every tenant is served by, not for {tenant_id}"
        )
    shared = (
        None
        if tenant_id == SYSTEM_TENANT_ID
        else await asyncio.to_thread(
            registry.get_active_adapter, SYSTEM_TENANT_ID, "gateway_router"
        )
    )
    router_sources = (
        None
        if tenant_id == SYSTEM_TENANT_ID
        else list(await asyncio.to_thread(served_sources, config_manager, tenant_id))
    )
    run_config = OrchestrationConfig(
        tenant_id=tenant_id,
        project=telemetry_manager.config.get_project_name(tenant_id),
        model_type="classifier",
        agent_type="gateway_router" if question == "source" else f"gateway_{question}",
        base_model=base_model,
        adapter_storage_uri=adapter_storage_uri,
        adapter_cache_dir=adapter_cache_dir,
        open_corpus_uri=open_corpus_uri,
        device=device,
        shared_adapter_id=shared.adapter_id if shared is not None else None,
        router_sources=router_sources,
        router_agent_sources=retrieval_agent_sources(config.get("agents", {})),
        **options.model_dump(exclude_none=True, exclude={"question"}),
    )
    try:
        with dspy.context(lm=create_dspy_lm(config.get_llm_config().primary)):
            result = await orchestrator.run(run_config)
    except SyntheticApprovalPending as pending:
        return {
            "status": "pending_approval",
            "tenant_id": tenant_id,
            "batch_id": pending.batch_id,
            "approved_count": pending.approved_count,
            "pending_count": pending.pending_count,
        }
    outcome = {
        "status": result.promotion.decision,
        "tenant_id": tenant_id,
        "adapter_id": result.adapter_id,
        "adapter_uri": result.adapter_uri,
        "promotion": asdict(result.promotion),
        "counts": result.metrics["counts"],
    }
    if question != "source":
        gate = f"{question}_gate"
        return {**outcome, gate: result.metrics[gate]}
    return {
        **outcome,
        "shared_adapter_id": run_config.shared_adapter_id,
        "router_gate": result.metrics["router_gate"],
        "router_thresholds": result.metrics["router_thresholds"],
    }


async def run_gateway_thresholds_optimization(
    tenant_id: str,
    lookback_hours: float = 24.0,
    telemetry_otlp_endpoint: str | None = None,
) -> dict:
    """Gateway confidence threshold tuning.

    Reads cogniverse.gateway spans, analyzes classification accuracy (did
    "simple" routing or a planned search fail?), and updates GLiNER
    confidence thresholds.
    Saves the threshold config as an artifact.
    """
    import json as _json

    from cogniverse_foundation.telemetry.config import SPAN_NAME_GATEWAY
    from cogniverse_foundation.telemetry.manager import get_telemetry_manager

    logger.info(
        "Starting gateway threshold optimization for tenant=%s lookback=%dh",
        tenant_id,
        lookback_hours,
    )

    _cli_config_manager()
    telemetry_manager = get_telemetry_manager(otlp_endpoint=telemetry_otlp_endpoint)
    telemetry_provider = telemetry_manager.get_provider(tenant_id=tenant_id)

    spans_df = await _query_spans_by_name(
        telemetry_manager,
        telemetry_provider,
        tenant_id,
        SPAN_NAME_GATEWAY,
        lookback_hours,
    )

    if spans_df.empty:
        logger.info("No gateway spans found — nothing to optimize")
        return {"status": "no_data", "spans_found": 0}

    logger.info("Found %d gateway spans", len(spans_df))

    result = _compute_gateway_thresholds(spans_df)
    if result["status"] != "ready":
        logger.info("Gateway threshold calibration skipped: %s", result.get("reason"))
        return result

    threshold_config = result["thresholds"]

    from cogniverse_agents.optimizer.artifact_manager import ArtifactManager

    artifact_manager = ArtifactManager(telemetry_provider, tenant_id)
    dataset_id = await artifact_manager.save_blob(
        kind="config",
        key="gateway_thresholds",
        content=_json.dumps(threshold_config),
    )

    logger.info(
        "Gateway threshold optimization complete — threshold %.2f -> %.2f, artifact %s",
        GATEWAY_DEFAULT_THRESHOLD,
        threshold_config["fast_path_confidence_threshold"],
        dataset_id,
    )

    return {
        "status": "success",
        "spans_found": result["spans_found"],
        "artifact_id": dataset_id,
        "thresholds": threshold_config,
    }


async def run_online_routing_evaluation(
    tenant_id: str,
    lookback_hours: float = 24.0,
    telemetry_otlp_endpoint: str | None = None,
) -> dict:
    """Online routing-span scoring.

    Reads cogniverse.routing spans and scores each one (routing_outcome +
    confidence_calibration) via OnlineEvaluator, persisting the scores as
    telemetry annotations for drift detection. Sampling rate, evaluator set,
    and persistence are driven by automation_rules.online_evaluation in config.
    """
    from cogniverse_agents.routing.config import OnlineEvaluationConfig
    from cogniverse_foundation.config.utils import (
        get_config,
    )
    from cogniverse_foundation.telemetry.config import SPAN_NAME_ROUTING
    from cogniverse_foundation.telemetry.manager import get_telemetry_manager
    from cogniverse_runtime.online_evaluator import OnlineEvaluator

    config_manager = _cli_config_manager()
    cfg = get_config(tenant_id=tenant_id, config_manager=config_manager)
    online_dict = (cfg.get_all().get("automation_rules") or {}).get(
        "online_evaluation"
    ) or {}
    online_cfg = OnlineEvaluationConfig(**online_dict)

    if not online_cfg.enabled:
        logger.info("Online routing evaluation disabled in config")
        return {"status": "disabled"}

    telemetry_manager = get_telemetry_manager(otlp_endpoint=telemetry_otlp_endpoint)
    telemetry_provider = telemetry_manager.get_provider(tenant_id=tenant_id)
    project_name = telemetry_manager.config.get_project_name(tenant_id)

    spans_df = await _query_spans_by_name(
        telemetry_manager,
        telemetry_provider,
        tenant_id,
        SPAN_NAME_ROUTING,
        lookback_hours,
    )
    if spans_df.empty:
        logger.info("No routing spans found — nothing to evaluate")
        return {"status": "no_data", "spans_found": 0}

    logger.info("Found %d routing spans", len(spans_df))

    evaluator = OnlineEvaluator(
        provider=telemetry_provider,
        project_name=project_name,
        config=online_cfg,
    )

    scores_persisted = 0
    for _, row in spans_df.iterrows():
        results = await evaluator.evaluate_span(row.to_dict())
        scores_persisted += len(results)

    stats = evaluator.get_statistics()
    logger.info(
        "Online routing evaluation complete — evaluated %d spans, persisted %d scores",
        stats["total_evaluated"],
        scores_persisted,
    )
    return {
        "status": "success",
        "spans_found": len(spans_df),
        "scores_persisted": scores_persisted,
        "statistics": stats,
    }


async def run_llm_annotation(
    tenant_id: str,
    lookback_hours: float = 24.0,
    telemetry_otlp_endpoint: str | None = None,
) -> dict:
    """Label the tenant's unlabelled routing decisions that need review.

    ``AnnotationAgent`` picks the decisions the tenant's
    ``automation_rules.annotation_thresholds`` flag (low confidence, failed or
    ambiguous outcome); those that already carry a ``routing_annotation`` are
    left as they are. Up to ``max_annotations_per_batch`` of the rest go to
    ``LLMAutoAnnotator`` on the ``llm_auto_annotator`` endpoint, and each
    label is stored for a reviewer to approve or correct. The rest wait for
    the next run. An LM or store failure propagates; labels stored before it
    stay stored, and a re-run skips them.
    """
    from cogniverse_agents.routing.annotation_agent import AnnotationAgent
    from cogniverse_agents.routing.annotation_storage import AnnotationStorage
    from cogniverse_agents.routing.config import AutomationRulesConfig
    from cogniverse_agents.routing.llm_auto_annotator import LLMAutoAnnotator
    from cogniverse_foundation.config.utils import get_config
    from cogniverse_foundation.telemetry.manager import get_telemetry_manager

    cfg = get_config(tenant_id=tenant_id, config_manager=_cli_config_manager())
    rules = AutomationRulesConfig.from_dict(cfg.get_all().get("automation_rules") or {})
    get_telemetry_manager(otlp_endpoint=telemetry_otlp_endpoint)

    agent = AnnotationAgent(tenant_id=tenant_id, automation_rules=rules)
    requests = await agent.identify_spans_needing_annotation(
        lookback_hours=lookback_hours, agent_type="routing"
    )
    storage = AnnotationStorage(tenant_id=tenant_id)
    end = datetime.now(timezone.utc)
    labelled = {
        span["span_id"]
        for span in await storage.query_annotated_spans(
            start_time=end - timedelta(hours=lookback_hours),
            end_time=end,
            only_human_reviewed=False,
        )
    }
    pending = [request for request in requests if request.span_id not in labelled]
    batch = pending[: rules.annotation_thresholds.max_annotations_per_batch]

    annotator = LLMAutoAnnotator(
        llm_config=cfg.get_llm_config().resolve("llm_auto_annotator")
    )
    annotations = await asyncio.to_thread(annotator.batch_annotate, batch)
    labels: dict[str, int] = {}
    for annotation in annotations:
        await storage.store_llm_annotation(annotation.span_id, annotation)
        labels[annotation.label.value] = labels.get(annotation.label.value, 0) + 1

    logger.info(
        "LLM annotation of %s: %d need review, %d already labelled, %d labelled",
        tenant_id,
        len(requests),
        len(requests) - len(pending),
        len(annotations),
    )
    return {
        "status": "success" if requests else "no_data",
        "needing_review": len(requests),
        "already_labelled": len(requests) - len(pending),
        "labelled": len(annotations),
        "deferred": len(pending) - len(batch),
        "labels": dict(sorted(labels.items())),
    }


def _online_eval_agent_types() -> list[str]:
    """Agent types the online span-eval cycle scores: registry entries with
    structural evaluators over their own ``cogniverse.*`` domain spans. The
    ``<ClassName>.process`` base spans carry no canonical payload, so
    structural scoring of them would only produce defaults."""
    from cogniverse_evaluation.evaluators.agent_evaluators import AGENT_EVALUATORS

    return [
        agent_type
        for agent_type, entry in AGENT_EVALUATORS.items()
        if entry.structural and entry.span_name.startswith("cogniverse.")
    ]


async def _score_spans_bounded(evaluator, rows: list[dict]) -> int:
    """Score ``rows`` through ``evaluator.evaluate_span`` concurrently, bounded
    to ``_ONLINE_EVAL_CONCURRENCY`` in-flight, and return the total number of
    scores persisted. Each span's structural evaluation is synchronous; the
    per-span Phoenix annotation write is the awaited part, so overlapping them
    cuts the wall-clock from N serial round-trips to ceil(N/bound). The
    evaluator's counters are incremented in statements with no await between
    read and write, so concurrent tasks cannot lose an increment.
    """
    sem = asyncio.Semaphore(_ONLINE_EVAL_CONCURRENCY)

    async def _score(row_dict: dict) -> int:
        async with sem:
            return len(await evaluator.evaluate_span(row_dict))

    if not rows:
        return 0
    return sum(await asyncio.gather(*(_score(r) for r in rows)))


async def run_online_evaluation(
    tenant_id: str,
    lookback_hours: float | None = None,
    agent_types: list[str] | None = None,
    telemetry_otlp_endpoint: str | None = None,
) -> dict:
    """Online span scoring for every domain-span agent type.

    Generalizes the routing-only cycle: each agent type's spans are scored by
    its registry entry's structural evaluators and persisted as
    ``online_eval.<evaluator>`` annotations. Lookback and per-type batch size
    default from ``automation_rules.optimization_triggers``
    (``span_eval_lookback_hours`` / ``span_eval_batch_size``).
    """
    from cogniverse_agents.routing.config import (
        OnlineEvaluationConfig,
        OptimizationTriggersConfig,
    )
    from cogniverse_evaluation.evaluators.agent_evaluators import get_agent_evaluator
    from cogniverse_foundation.config.utils import (
        get_config,
    )
    from cogniverse_foundation.telemetry.manager import get_telemetry_manager
    from cogniverse_runtime.online_evaluator import OnlineEvaluator

    config_manager = _cli_config_manager()
    cfg = get_config(tenant_id=tenant_id, config_manager=config_manager)
    automation_rules = cfg.get_all().get("automation_rules") or {}
    online_cfg = OnlineEvaluationConfig(
        **(automation_rules.get("online_evaluation") or {})
    )
    triggers_cfg = OptimizationTriggersConfig(
        **(automation_rules.get("optimization_triggers") or {})
    )

    if not online_cfg.enabled:
        logger.info("Online evaluation disabled in config")
        return {"status": "disabled"}

    if lookback_hours is None:
        lookback_hours = float(triggers_cfg.span_eval_lookback_hours)
    if agent_types is None:
        agent_types = _online_eval_agent_types()

    telemetry_manager = get_telemetry_manager(otlp_endpoint=telemetry_otlp_endpoint)
    telemetry_provider = telemetry_manager.get_provider(tenant_id=tenant_id)
    project_name = telemetry_manager.config.get_project_name(tenant_id)

    per_agent: dict = {}
    total_spans = 0
    total_persisted = 0
    for agent_type in agent_types:
        entry = get_agent_evaluator(agent_type)
        if entry is None or not entry.structural:
            logger.warning("No structural evaluators for %s — skipping", agent_type)
            continue

        spans_df = await _query_spans_by_name(
            telemetry_manager,
            telemetry_provider,
            tenant_id,
            entry.span_name,
            lookback_hours,
        )
        if spans_df.empty:
            per_agent[agent_type] = {"spans_found": 0, "scores_persisted": 0}
            continue
        if len(spans_df) > triggers_cfg.span_eval_batch_size:
            logger.info(
                "%s: capping %d spans to span_eval_batch_size=%d",
                agent_type,
                len(spans_df),
                triggers_cfg.span_eval_batch_size,
            )
            spans_df = spans_df.head(triggers_cfg.span_eval_batch_size)

        evaluator = OnlineEvaluator(
            provider=telemetry_provider,
            project_name=project_name,
            config=online_cfg,
            agent_type=agent_type,
        )
        if agent_type != "routing":
            # config.evaluators names the routing evaluators; every other
            # agent type runs its own registry-defined structural set.
            evaluator.evaluator_names = list(entry.structural.keys())

        rows = [row.to_dict() for _, row in spans_df.iterrows()]
        scores_persisted = await _score_spans_bounded(evaluator, rows)

        per_agent[agent_type] = {
            "spans_found": len(spans_df),
            "scores_persisted": scores_persisted,
            "statistics": evaluator.get_statistics(),
        }
        total_spans += len(spans_df)
        total_persisted += scores_persisted
        logger.info(
            "%s: evaluated %d spans, persisted %d scores",
            agent_type,
            len(spans_df),
            scores_persisted,
        )

    return {
        "status": "success",
        "spans_found": total_spans,
        "scores_persisted": total_persisted,
        "agents": per_agent,
    }


PROFILE_GROUND_TRUTH_PRESENT = "present"
PROFILE_GROUND_TRUTH_ABSENT = "absent"


async def check_profile_selection_ground_truth(
    tenant_id: str,
    telemetry_otlp_endpoint: Optional[str] = None,
) -> str:
    """Whether ``tenant_id`` has a usable profile-selection ground truth.

    Returns ``"present"`` or ``"absent"``. A store that cannot answer, or a
    payload that will not canonicalize, raises, so the workflow fails that step
    instead of skipping the optimization on a fault.
    """
    from cogniverse_agents.optimizer.artifact_manager import ArtifactManager
    from cogniverse_agents.optimizer.profile_selection_ground_truth import (
        ProfileSelectionGroundTruthMissingError,
        load_profile_selection_ground_truth_rows,
    )
    from cogniverse_foundation.telemetry.manager import get_telemetry_manager

    telemetry_manager = get_telemetry_manager(otlp_endpoint=telemetry_otlp_endpoint)
    telemetry_provider = telemetry_manager.get_provider(tenant_id=tenant_id)
    artifact_manager = ArtifactManager(telemetry_provider, tenant_id)
    try:
        rows = await load_profile_selection_ground_truth_rows(artifact_manager)
    except ProfileSelectionGroundTruthMissingError:
        return PROFILE_GROUND_TRUTH_ABSENT
    return PROFILE_GROUND_TRUTH_PRESENT if rows else PROFILE_GROUND_TRUTH_ABSENT


async def _dataset_profile_ground_truth_rows(
    telemetry_provider, tenant_id: str, dataset_name: str
) -> list[dict[str, Any]]:
    """Profile-selection ground truth from the tenant's telemetry dataset
    ``dataset_name``: one row per ``query`` with its ``expected_videos``.

    Raises:
        ProfileSelectionGroundTruthError: The dataset is not the tenant's,
            does not exist, cannot be read, or holds no usable rows.
    """
    from cogniverse_agents.optimizer.profile_selection_ground_truth import (
        ProfileSelectionGroundTruthInvalidError,
        ProfileSelectionGroundTruthStoreUnavailableError,
        canonicalize_profile_selection_ground_truth_rows,
    )
    from cogniverse_core.common.tenant_utils import canonical_tenant_id
    from cogniverse_foundation.telemetry.providers.base import DatasetNotFoundError

    if not dataset_name.endswith(f"-{canonical_tenant_id(tenant_id)}"):
        raise ProfileSelectionGroundTruthInvalidError(
            f"dataset {dataset_name} is not a dataset of tenant {tenant_id}"
        )
    try:
        frame = await telemetry_provider.datasets.get_dataset(name=dataset_name)
    except DatasetNotFoundError as exc:
        raise ProfileSelectionGroundTruthInvalidError(
            f"dataset {dataset_name} does not exist"
        ) from exc
    except Exception as exc:
        raise ProfileSelectionGroundTruthStoreUnavailableError(
            f"dataset {dataset_name} could not be read"
        ) from exc
    rows = []
    for record in frame.to_dict("records"):
        row: dict[str, Any] = {}
        for column in ("input", "output"):
            if isinstance(record.get(column), dict):
                row.update(record[column])
        rows.append(row)
    try:
        return canonicalize_profile_selection_ground_truth_rows(rows)
    except ValueError as exc:
        raise ProfileSelectionGroundTruthInvalidError(
            f"dataset {dataset_name} is not profile-selection ground truth: {exc}"
        ) from exc


async def run_module_optimization(
    module: str,
    tenant_id: str,
    run: str,
    lookback_hours: float = 24.0,
    options=None,
    telemetry_otlp_endpoint: str | None = None,
    embedder_url: Optional[str] = None,
    *,
    schemas_dir: Path,
) -> dict:
    """Optimize the routing module, the workflow module, or both (unified).

    Runs the module's steps in order (``optimization_options.MODULE_STEPS``)
    with ``options`` (a ``ModuleRunOptions``) and returns each step's result
    under its mode name; the run failed when any step did. The profile step
    trains on the labels the run's label stage saved under ``run``.
    """
    from cogniverse_runtime.optimization_options import (
        MODULE_STEPS,
        ModuleRunOptions,
    )

    if module not in MODULE_STEPS:
        raise ValueError(f"Unknown module {module!r}; known: {sorted(MODULE_STEPS)}")
    options = options or ModuleRunOptions()
    common = {
        "tenant_id": tenant_id,
        "lookback_hours": lookback_hours,
        "telemetry_otlp_endpoint": telemetry_otlp_endpoint,
    }
    results: dict[str, Any] = {}
    for step in MODULE_STEPS[module]:
        if step == "gateway-thresholds":
            results[step] = await run_gateway_thresholds_optimization(**common)
        elif step == "entity-extraction":
            results[step] = await run_entity_extraction_optimization(
                **common,
                embedder_url=embedder_url,
                use_synthetic_data=options.use_synthetic_data,
                max_rounds=options.max_iterations,
            )
        elif step == "profile":
            results[step] = await run_profile_optimization(
                **common,
                run=run,
                embedder_url=embedder_url,
                use_synthetic_data=options.use_synthetic_data,
                max_rounds=options.max_iterations,
            )
        else:
            results[step] = await run_workflow_learning(
                **common, max_batches=options.max_iterations, schemas_dir=schemas_dir
            )
    failed = sorted(step for step, result in results.items() if _run_failed(result))
    return {
        "status": "failed" if failed else "success",
        "module": module,
        "failed_steps": failed,
        "results": results,
    }


PROFILE_LABELS_BLOB_KIND = "profile_labels"


class ProfileLabelsMissingError(RuntimeError):
    """A profile training stage found no labels saved under its run."""


def _profile_labels_document(label_source: ProfileLabelDerivationResult) -> str:
    return json.dumps(
        {
            "labels": dict(label_source),
            "records": list(label_source.records),
            "exclusions": list(label_source.exclusions),
        },
        default=str,
    )


def _profile_labels_from_document(document: str) -> ProfileLabelDerivationResult | dict:
    """The saved labels, or the refusal the label stage saved in their place."""
    saved = json.loads(document)
    if "refused" in saved:
        return saved["refused"]
    return ProfileLabelDerivationResult(
        saved["labels"], saved["records"], saved["exclusions"]
    )


def _label_exclusions(label_source: ProfileLabelDerivationResult) -> dict:
    return {
        "count": label_source.excluded_count,
        "queries": list(label_source.excluded_queries),
        "incomplete_comparison_rate": label_source.incomplete_comparison_rate,
    }


async def run_profile_labels(
    tenant_id: str,
    run: str,
    telemetry_otlp_endpoint: str | None = None,
    ground_truth_dataset: str | None = None,
    *,
    schemas_dir: Path,
) -> dict:
    """Derive run ``run``'s profile labels and save them for its training stage.

    Each ground-truth row is searched on every candidate profile through the
    tenant's SearchService, so this stage runs while the query encoders serve,
    before the run stops them to make room for the teacher.
    ``ground_truth_dataset`` names a telemetry dataset of the tenant whose
    query/expected_videos rows are the ground truth in place of the uploaded
    one. A tenant with no ground truth saves that refusal, which the training
    stage reports as its own result.
    """
    from cogniverse_agents.optimizer.artifact_manager import ArtifactManager
    from cogniverse_agents.optimizer.profile_selection_ground_truth import (
        ProfileSelectionGroundTruthError,
        load_profile_selection_ground_truth_rows,
    )
    from cogniverse_core.schemas.filesystem_loader import FilesystemSchemaLoader
    from cogniverse_foundation.config.utils import get_config
    from cogniverse_foundation.telemetry.manager import get_telemetry_manager
    from cogniverse_synthetic.utils.profile_servability import (
        tenant_usable_profile_names,
    )

    if not run:
        raise ValueError("the profile label stage names the run it labels for")
    config_manager = _cli_config_manager()
    telemetry_manager = get_telemetry_manager(otlp_endpoint=telemetry_otlp_endpoint)
    telemetry_provider = telemetry_manager.get_provider(tenant_id=tenant_id)
    artifact_manager = ArtifactManager(telemetry_provider, tenant_id)
    try:
        if ground_truth_dataset is None:
            ground_truth_rows = await load_profile_selection_ground_truth_rows(
                artifact_manager
            )
        else:
            ground_truth_rows = await _dataset_profile_ground_truth_rows(
                telemetry_provider, tenant_id, ground_truth_dataset
            )
    except ProfileSelectionGroundTruthError as exc:
        refused = exc.to_result()
        if not _run_failed(refused):
            await artifact_manager.save_blob(
                PROFILE_LABELS_BLOB_KIND, run, json.dumps({"refused": refused})
            )
        return refused

    logger.info(
        "Loaded %d profile_selection ground-truth rows for tenant=%s",
        len(ground_truth_rows),
        tenant_id,
    )
    config = get_config(tenant_id=tenant_id, config_manager=config_manager)
    candidate_profiles = tenant_usable_profile_names(config_manager, tenant_id)
    label_source = await asyncio.to_thread(
        _profile_selection_label_source,
        config=config,
        config_manager=config_manager,
        tenant_id=tenant_id,
        candidate_profiles=candidate_profiles,
        schema_loader=FilesystemSchemaLoader(schemas_dir),
        ground_truth_rows=ground_truth_rows,
    )
    label_exclusions = _label_exclusions(label_source)
    if label_source.incomplete_comparison_rate > PROFILE_SELECTION_MAX_INCOMPLETE_SHARE:
        logger.warning(
            "Profile label derivation lost %.1f%% of %d ground-truth rows to "
            "retrieval failures for %s; refusing to train on the remainder",
            label_source.incomplete_comparison_rate * 100,
            label_source.considered_rows,
            tenant_id,
        )
        return {
            "status": "failed",
            "reason": "retrieval_exclusion_rate_exceeded",
            "retryable": True,
            "error": (
                f"{label_source.exclusions_by_reason.get('incomplete_comparison', 0)} "
                f"of {label_source.considered_rows} ground-truth rows could not be "
                "compared across their candidate profiles"
            ),
            "label_exclusions": label_exclusions,
            "max_incomplete_share": PROFILE_SELECTION_MAX_INCOMPLETE_SHARE,
        }
    await artifact_manager.save_blob(
        PROFILE_LABELS_BLOB_KIND, run, _profile_labels_document(label_source)
    )
    return {
        "status": "labeled",
        "run": run,
        "labeled_rows": len(label_source.records),
        "labels_by_profile": label_source.labels_by_profile,
        "label_exclusions": label_exclusions,
    }


async def run_profile_optimization(
    tenant_id: str,
    run: str,
    lookback_hours: float = 24.0,
    telemetry_otlp_endpoint: str | None = None,
    embedder_url: Optional[str] = None,
    use_synthetic_data: bool = True,
    max_rounds: int | None = None,
) -> dict:
    """Profile selection optimization.

    Trains the ProfileSelectionAgent's DSPy module on the labels
    ``run_profile_labels`` saved under ``run`` plus the tenant's approved
    synthetic examples (unless ``use_synthetic_data`` is false), and saves the
    optimized module as an artifact; ``max_rounds`` sets the compile's
    bootstrap rounds. The saved labels are deleted once training reports a
    result that is not a failure, so a retried run still finds them.
    """
    from cogniverse_agents.optimizer.artifact_manager import ArtifactManager
    from cogniverse_foundation.telemetry.manager import get_telemetry_manager

    telemetry_manager = get_telemetry_manager(otlp_endpoint=telemetry_otlp_endpoint)
    telemetry_provider = telemetry_manager.get_provider(tenant_id=tenant_id)
    artifact_manager = ArtifactManager(telemetry_provider, tenant_id)
    document = await artifact_manager.load_blob(PROFILE_LABELS_BLOB_KIND, run)
    if document is None:
        raise ProfileLabelsMissingError(
            f"No profile labels are saved for run {run!r} of tenant {tenant_id!r}; "
            "its label stage (--stage labels --run "
            f"{run}) runs before training."
        )
    saved = _profile_labels_from_document(document)
    if not isinstance(saved, ProfileLabelDerivationResult):
        result = saved
    else:
        result = await _train_profile_selection(
            tenant_id=tenant_id,
            label_source=saved,
            artifact_manager=artifact_manager,
            telemetry_manager=telemetry_manager,
            telemetry_provider=telemetry_provider,
            lookback_hours=lookback_hours,
            embedder_url=embedder_url,
            use_synthetic_data=use_synthetic_data,
            max_rounds=max_rounds,
        )
    if not _run_failed(result):
        await artifact_manager.delete_blob(PROFILE_LABELS_BLOB_KIND, run)
    return result


async def _train_profile_selection(
    *,
    tenant_id: str,
    label_source: ProfileLabelDerivationResult,
    artifact_manager,
    telemetry_manager,
    telemetry_provider,
    lookback_hours: float,
    embedder_url: Optional[str],
    use_synthetic_data: bool,
    max_rounds: int | None,
) -> dict:
    from cogniverse_foundation.config.utils import get_config
    from cogniverse_foundation.telemetry.config import SPAN_NAME_PROFILE_SELECTION

    logger.info(
        "Starting profile selection optimization for tenant=%s lookback=%dh",
        tenant_id,
        lookback_hours,
    )
    config_manager = _cli_config_manager()
    config = get_config(tenant_id=tenant_id, config_manager=config_manager)
    spans_df = await _query_spans_by_name(
        telemetry_manager,
        telemetry_provider,
        tenant_id,
        SPAN_NAME_PROFILE_SELECTION,
        lookback_hours,
    )
    logger.info("Found %d profile_selection spans", len(spans_df))

    profile_pairs = list(label_source.records)
    synthetic_demos = (
        await _load_approved_synthetic_data(telemetry_provider, tenant_id, "profile")
        if use_synthetic_data
        else []
    )
    consumed_example_ids = [pair["example_id"] for pair in profile_pairs]
    records = list(profile_pairs)
    label_exclusions = _label_exclusions(label_source)
    for demo in synthetic_demos:
        projected = _project_approved_optimizer_example("profile", demo)
        consumed_example_ids.append(demo["example_id"])
        records.append(
            {
                "query": projected["query"],
                "available_profiles": projected["available_profiles"],
                "selected_profile": projected["selected_profile"],
                "confidence": 0.0,
                "reasoning": projected["reasoning"],
                "query_intent": projected["query_intent"],
                "modality": projected["modality"],
                "complexity": projected["complexity"],
                "example_id": demo["example_id"],
            }
        )
    labels_by_profile = label_source.labels_by_profile
    exclusions_by_reason = label_source.exclusions_by_reason
    dominant_label_share = label_source.dominant_label_share
    result_distribution = {
        "labels_by_profile": labels_by_profile,
        "dominant_label_share": dominant_label_share,
        "exclusions_by_reason": exclusions_by_reason,
    }
    if not records:
        logger.info("No valid production or approved synthetic examples")
        return {
            "status": "no_data",
            "spans_found": len(spans_df),
            "examples": 0,
            "label_exclusions": label_exclusions,
            **result_distribution,
        }

    served_records = [dict(record) for record in records]

    served_scoreable_examples = len(
        _served_scoreable_indices(
            served_records,
            scoreable_predicate=_profile_selection_is_scoreable,
        )
    )
    served_examples = len(profile_pairs)
    approved_examples = len(synthetic_demos)
    if len(labels_by_profile) < 2:
        logger.warning(
            "Profile labels degenerate for %s: distribution=%s dominant_label_share=%.3f",
            tenant_id,
            labels_by_profile,
            dominant_label_share,
        )
        return {
            "status": "profile_labels_degenerate",
            "spans_found": len(spans_df),
            "served_examples": served_examples,
            "approved_examples": approved_examples,
            "served_scoreable_examples": served_scoreable_examples,
            "label_exclusions": label_exclusions,
            **result_distribution,
        }

    current_blob = await artifact_manager.load_blob("model", "profile_selection")
    min_samples, min_unique_queries = _population_floor_from_config(
        tenant_id, config_manager, "profile_selection"
    )
    population = len(records)
    distinct_queries = len({record["query"] for record in records})
    if population < min_samples or distinct_queries < min_unique_queries:
        logger.warning(
            "Profile selection below population floor for %s: population=%d "
            "(min %d) distinct_queries=%d (min %d)",
            tenant_id,
            population,
            min_samples,
            distinct_queries,
            min_unique_queries,
        )
        _, version = await artifact_manager.save_blob_versioned(
            "model",
            "profile_selection",
            current_blob or "{}",
            consumed_example_ids=consumed_example_ids,
            decision="insufficient_population",
            scored=False,
            score=None,
            base_score=None,
            candidate_score=None,
            metric_id=PROFILE_SELECTION_METRIC_ID,
            extra_ledger_fields=result_distribution,
        )
        return {
            "status": "insufficient_population",
            "spans_found": len(spans_df),
            "examples": population,
            "distinct_queries": distinct_queries,
            "min_samples": min_samples,
            "min_unique_queries": min_unique_queries,
            "version": version,
            "label_exclusions": label_exclusions,
            **result_distribution,
        }

    min_holdout = max(1, min_samples // 10)
    split = _split_served_holdout(
        served_records,
        min_holdout,
        scoreable_predicate=_profile_selection_is_scoreable,
        holdout_eligible_predicate=_served_span_is_holdout_eligible,
    )
    result_distribution = {
        **result_distribution,
        "distinct_queries": split.distinct_queries,
        "holdout_queries": split.holdout_queries,
    }
    train_records = split.train
    holdout_records = split.holdout
    train_records, selection_report = await _apply_training_selection(
        artifact_manager=artifact_manager,
        config_manager=config_manager,
        tenant_id=tenant_id,
        optimizer_type="profile_selection",
        artifact_key="profile_selection",
        train_records=train_records,
        embedder_url=embedder_url,
    )
    selection_summary = _selection_summary(selection_report)
    trainset = [_profile_selection_example(record) for record in train_records]
    holdout = [_profile_selection_example(record) for record in holdout_records]
    logger.info(
        "Merged %d synthetic + %d production = %d total training examples",
        len(synthetic_demos),
        len(profile_pairs),
        len(records),
    )
    if not holdout:
        logger.warning(
            "No served-scoreable holdout material for %s profile selection — "
            "nothing persisted",
            tenant_id,
        )
        return {
            "status": "no_eval_material",
            "spans_found": len(spans_df),
            "served_scoreable_examples": served_scoreable_examples,
            "distinct_queries": split.distinct_queries,
            "holdout_queries": split.holdout_queries,
            "training_examples": len(trainset),
            "holdout_examples": 0,
            "holdout_source": "derived_labels",
            "label_exclusions": label_exclusions,
            **result_distribution,
            **selection_summary,
        }

    import dspy

    from cogniverse_agents.profile_selection_agent import ProfileSelectionModule
    from cogniverse_foundation.config.llm_factory import create_dspy_lm

    llm_config = config.get_llm_config()
    llm_endpoint = llm_config.resolve("optimization")

    dspy.configure(lm=create_dspy_lm(llm_endpoint))
    gate = _promotion_gate_from_config(tenant_id, config_manager)

    try:
        baseline_score = _profile_selection_scores(ProfileSelectionModule(), holdout)

        current_module = await _load_current_artifact_for_scoring(
            optimizer="profile",
            blob_key="profile_selection",
            artifact_manager=artifact_manager,
            current_blob=current_blob,
            module_factory=ProfileSelectionModule,
        )
        current_score = _current_score(
            current_module,
            ProfileSelectionModule,
            baseline_score,
            lambda module: _profile_selection_scores(module, holdout),
        )
        skipped = await _skip_compile_at_ceiling(
            optimizer="Profile",
            tenant_id=tenant_id,
            gate=gate,
            metric_id=PROFILE_SELECTION_METRIC_ID,
            baseline_score=baseline_score,
            current_score=current_score,
            artifact_manager=artifact_manager,
            blob_key="profile_selection",
            module_factory=ProfileSelectionModule,
            consumed_example_ids=consumed_example_ids,
            extra_ledger_fields=result_distribution,
        )
        if skipped is not None:
            return {
                **skipped,
                "spans_found": len(spans_df),
                "served_examples": served_examples,
                "approved_examples": approved_examples,
                "served_scoreable_examples": served_scoreable_examples,
                "distinct_queries": split.distinct_queries,
                "holdout_queries": split.holdout_queries,
                "training_examples": len(trainset),
                "holdout_examples": len(holdout),
                "holdout_source": "derived_labels",
                "label_exclusions": label_exclusions,
                **selection_summary,
                **result_distribution,
            }

        compiled = None
        if trainset:
            teleprompter = _create_teleprompter(
                len(trainset),
                teacher_settings={"lm": teacher_lm_or_raise(llm_config)},
                metric=_profile_selection_metric,
                max_rounds=max_rounds,
            )
            compiled = teleprompter.compile(ProfileSelectionModule(), trainset=trainset)

        candidate_score = (
            _profile_selection_scores(compiled, holdout)
            if compiled is not None
            else None
        )
    except Exception as e:
        logger.exception("Profile DSPy compilation failed")
        return {
            "status": "failed",
            "error": str(e),
            "label_exclusions": label_exclusions,
            **result_distribution,
            **selection_summary,
        }

    decision = _select_simba_artifact(
        baseline_score,
        current_score,
        candidate_score,
        gate,
        OPTIMIZER_METRIC_MAX_SCORES[PROFILE_SELECTION_METRIC_ID],
    )
    run_module = {
        "promote": compiled,
        "rollback": ProfileSelectionModule(),
    }.get(decision, compiled or ProfileSelectionModule())
    _, version = await artifact_manager.save_blob_versioned(
        "model",
        "profile_selection",
        json.dumps(run_module.dump_state(), default=str),
        consumed_example_ids=consumed_example_ids,
        decision=decision,
        scored=candidate_score is not None,
        score=candidate_score,
        base_score=baseline_score,
        candidate_score=candidate_score,
        metric_id=PROFILE_SELECTION_METRIC_ID,
        extra_ledger_fields=result_distribution,
    )
    if decision in ("promote", "rollback"):
        await artifact_manager.activate_version("model", "profile_selection", version)

    logger.info(
        "Profile optimization %s v%d (baseline=%.3f current=%s candidate=%s, "
        "%d examples)",
        decision,
        version,
        baseline_score,
        current_score,
        candidate_score,
        len(consumed_example_ids),
    )
    return {
        "status": "success",
        "spans_found": len(spans_df),
        "served_examples": served_examples,
        "approved_examples": approved_examples,
        "served_scoreable_examples": served_scoreable_examples,
        "distinct_queries": split.distinct_queries,
        "holdout_queries": split.holdout_queries,
        "training_examples": len(trainset),
        "holdout_examples": len(holdout),
        "holdout_source": "derived_labels",
        "label_exclusions": label_exclusions,
        **selection_summary,
        "baseline_score": baseline_score,
        "current_score": current_score,
        "candidate_score": candidate_score,
        "decision": decision,
        "version": version,
        "consumed_example_ids": consumed_example_ids,
        **result_distribution,
    }


async def run_entity_extraction_optimization(
    tenant_id: str,
    lookback_hours: float = 24.0,
    telemetry_otlp_endpoint: str | None = None,
    embedder_url: Optional[str] = None,
    use_synthetic_data: bool = True,
    max_rounds: int | None = None,
) -> dict:
    """Entity extraction optimization.

    Reads cogniverse.entity_extraction spans, builds training examples
    from (query) -> (entities) pairs, compiles the EntityExtractionModule's
    DSPy module, and saves the optimized module as an artifact. Approved
    synthetic examples train it too unless ``use_synthetic_data`` is false;
    ``max_rounds`` sets the compile's bootstrap rounds.
    """
    from cogniverse_foundation.telemetry.config import SPAN_NAME_ENTITY_EXTRACTION
    from cogniverse_foundation.telemetry.manager import get_telemetry_manager

    logger.info(
        "Starting entity extraction optimization for tenant=%s lookback=%dh",
        tenant_id,
        lookback_hours,
    )

    config_manager = _cli_config_manager()
    telemetry_manager = get_telemetry_manager(otlp_endpoint=telemetry_otlp_endpoint)
    telemetry_provider = telemetry_manager.get_provider(tenant_id=tenant_id)

    from cogniverse_agents.optimizer.artifact_manager import ArtifactManager
    from cogniverse_agents.optimizer.entity_extraction_ground_truth import (
        EntityExtractionGroundTruthError,
        load_entity_extraction_ground_truth_rows,
    )

    artifact_manager = ArtifactManager(telemetry_provider, tenant_id)
    try:
        ground_truth_rows = await load_entity_extraction_ground_truth_rows(
            artifact_manager
        )
    except EntityExtractionGroundTruthError as exc:
        return exc.to_result()

    spans_df = await _query_spans_by_name(
        telemetry_manager,
        telemetry_provider,
        tenant_id,
        SPAN_NAME_ENTITY_EXTRACTION,
        lookback_hours,
    )

    logger.info("Found %d entity_extraction spans", len(spans_df))

    import json as _json

    served_pairs = _entity_extraction_pairs(spans_df)
    served_examples = len(spans_df)
    served_scoreable_examples = len(served_pairs)
    synthetic_demos = (
        await _load_approved_synthetic_data(
            telemetry_provider, tenant_id, "entity_extraction"
        )
        if use_synthetic_data
        else []
    )

    truth_records = [
        {
            "query": row["query"],
            "entities": row["entities"],
            "example_id": f"truth:{index}",
        }
        for index, row in enumerate(ground_truth_rows)
    ]
    consumed_example_ids = [record["example_id"] for record in truth_records]
    approved_records = []
    for demo in synthetic_demos:
        projected = _project_approved_optimizer_example("entity_extraction", demo)
        consumed_example_ids.append(demo["example_id"])
        approved_records.append(
            {
                "query": projected["query"],
                "entities": projected["entities"],
                "example_id": demo["example_id"],
            }
        )
    records = [*truth_records, *approved_records]
    truth_rows = len(truth_records)
    approved_rows = len(synthetic_demos)
    label_rows = len(records)
    if not records:
        logger.info("No valid production or approved synthetic examples")
        return {
            "status": "no_data",
            "spans_found": len(spans_df),
            "served_examples": served_examples,
            "served_scoreable_examples": served_scoreable_examples,
            "label_rows": label_rows,
            "truth_rows": truth_rows,
            "approved_rows": approved_rows,
            "examples": 0,
        }

    current_blob = await artifact_manager.load_blob("model", "entity_extraction")
    min_samples, min_unique_queries = _population_floor_from_config(
        tenant_id, config_manager, "entity_extraction"
    )
    population = label_rows
    distinct_queries = len({record["query"] for record in records})
    if population < min_samples or distinct_queries < min_unique_queries:
        logger.warning(
            "Entity extraction below population floor for %s: population=%d "
            "(min %d) distinct_queries=%d (min %d)",
            tenant_id,
            population,
            min_samples,
            distinct_queries,
            min_unique_queries,
        )
        _, version = await artifact_manager.save_blob_versioned(
            "model",
            "entity_extraction",
            current_blob or "{}",
            consumed_example_ids=consumed_example_ids,
            decision="insufficient_population",
            scored=False,
            score=None,
            base_score=None,
            candidate_score=None,
            metric_id=ENTITY_EXTRACTION_METRIC_ID,
        )
        return {
            "status": "insufficient_population",
            "spans_found": len(spans_df),
            "served_examples": served_examples,
            "served_scoreable_examples": served_scoreable_examples,
            "label_rows": label_rows,
            "truth_rows": truth_rows,
            "approved_rows": approved_rows,
            "examples": population,
            "distinct_queries": distinct_queries,
            "min_samples": min_samples,
            "min_unique_queries": min_unique_queries,
            "version": version,
        }

    min_holdout = max(1, min_samples // 10)
    split = _split_holdout(
        truth_records,
        min_holdout,
        scoreable_predicate=_entity_extraction_is_scoreable,
        holdout_eligible_predicate=_ground_truth_is_holdout_eligible,
    )
    train_records = [*split.train, *approved_records]
    holdout_records = split.holdout
    train_records, selection_report = await _apply_training_selection(
        artifact_manager=artifact_manager,
        config_manager=config_manager,
        tenant_id=tenant_id,
        optimizer_type="entity_extraction",
        artifact_key="entity_extraction",
        train_records=train_records,
        embedder_url=embedder_url,
    )
    selection_summary = _selection_summary(selection_report)

    import dspy

    trainset = [_entity_extraction_example(record) for record in train_records]
    holdout = [_entity_extraction_example(record) for record in holdout_records]
    logger.info(
        "Merged %d synthetic + %d truth = %d total training examples",
        approved_rows,
        truth_rows,
        len(records),
    )
    if not holdout:
        logger.warning(
            "No ground-truth holdout material for %s entity extraction — "
            "nothing persisted",
            tenant_id,
        )
        return {
            "status": "no_eval_material",
            "spans_found": len(spans_df),
            "served_examples": served_examples,
            "served_scoreable_examples": served_scoreable_examples,
            "distinct_queries": split.distinct_queries,
            "holdout_queries": split.holdout_queries,
            "label_rows": label_rows,
            "truth_rows": truth_rows,
            "approved_rows": approved_rows,
            "training_examples": len(trainset),
            "holdout_examples": 0,
            "holdout_source": "ground_truth",
            **selection_summary,
        }
    from cogniverse_agents.entity_extraction_agent import EntityExtractionModule
    from cogniverse_foundation.config.llm_factory import create_budgeted_dspy_lm
    from cogniverse_foundation.config.utils import get_config

    config = get_config(tenant_id=tenant_id, config_manager=config_manager)
    llm_config = config.get_llm_config()
    llm_endpoint = llm_config.resolve("optimization")

    dspy.configure(lm=create_budgeted_dspy_lm(llm_endpoint))
    gate = _promotion_gate_from_config(tenant_id, config_manager)

    try:
        baseline_score = _entity_extraction_scores(EntityExtractionModule(), holdout)

        current_module = await _load_current_artifact_for_scoring(
            optimizer="entity_extraction",
            blob_key="entity_extraction",
            artifact_manager=artifact_manager,
            current_blob=current_blob,
            module_factory=EntityExtractionModule,
        )
        current_score = _current_score(
            current_module,
            EntityExtractionModule,
            baseline_score,
            lambda module: _entity_extraction_scores(module, holdout),
        )
        skipped = await _skip_compile_at_ceiling(
            optimizer="Entity extraction",
            tenant_id=tenant_id,
            gate=gate,
            metric_id=ENTITY_EXTRACTION_METRIC_ID,
            baseline_score=baseline_score,
            current_score=current_score,
            artifact_manager=artifact_manager,
            blob_key="entity_extraction",
            module_factory=EntityExtractionModule,
            consumed_example_ids=consumed_example_ids,
        )
        if skipped is not None:
            return {
                **skipped,
                "spans_found": len(spans_df),
                "served_examples": served_examples,
                "served_scoreable_examples": served_scoreable_examples,
                "distinct_queries": split.distinct_queries,
                "holdout_queries": split.holdout_queries,
                "label_rows": label_rows,
                "truth_rows": truth_rows,
                "approved_rows": approved_rows,
                "training_examples": len(trainset),
                "holdout_examples": len(holdout),
                "holdout_source": "ground_truth",
                **selection_summary,
            }

        compiled = None
        bootstrap = None
        self_consistency: Dict[str, Any] = {}
        if trainset:
            recorder = BootstrapMetricRecorder(
                _entity_extraction_quality,
                tenant=tenant_id,
                threshold=_entity_bootstrap_threshold(baseline_score, current_score),
            )
            teleprompter = _create_teleprompter(
                len(trainset),
                teacher_settings={"lm": teacher_lm_or_raise(llm_config)},
                metric=recorder,
                metric_threshold=recorder.threshold,
                max_rounds=max_rounds,
            )
            with bootstrap_error_log() as error_log:
                self_consistency = await _sample_entity_self_consistency(
                    train_records,
                    tenant_id=tenant_id,
                    llm_config=llm_config,
                    config_manager=config_manager,
                    telemetry_manager=telemetry_manager,
                    record_cause=error_log.record_cause,
                )
                compiled = teleprompter.compile(
                    EntityExtractionModule(), trainset=trainset
                )
            bootstrap = _bootstrap_report(
                recorder,
                teleprompter,
                compiled,
                len(trainset),
                error_causes=error_log.causes,
                extra_errors=error_log.recorded_errors,
            )
            logger.info("Entity extraction bootstrap for %s: %s", tenant_id, bootstrap)

        candidate_score = (
            _entity_extraction_scores(compiled, holdout)
            if compiled is not None
            else None
        )
    except Exception as e:
        logger.exception("Entity extraction DSPy compilation failed")
        return {"status": "failed", "error": str(e), **selection_summary}

    decision = _select_simba_artifact(
        baseline_score,
        current_score,
        candidate_score,
        gate,
        OPTIMIZER_METRIC_MAX_SCORES[ENTITY_EXTRACTION_METRIC_ID],
    )
    run_module = {
        "promote": compiled,
        "rollback": EntityExtractionModule(),
    }.get(decision, compiled or EntityExtractionModule())
    _, version = await artifact_manager.save_blob_versioned(
        "model",
        "entity_extraction",
        _json.dumps(run_module.dump_state(), default=str),
        consumed_example_ids=consumed_example_ids,
        decision=decision,
        scored=candidate_score is not None,
        score=candidate_score,
        base_score=baseline_score,
        candidate_score=candidate_score,
        metric_id=ENTITY_EXTRACTION_METRIC_ID,
    )
    if decision in ("promote", "rollback"):
        await artifact_manager.activate_version("model", "entity_extraction", version)

    logger.info(
        "Entity extraction optimization %s v%d (baseline=%.3f current=%s "
        "candidate=%s, %d examples)",
        decision,
        version,
        baseline_score,
        current_score,
        candidate_score,
        len(consumed_example_ids),
    )
    return {
        "status": "success",
        "spans_found": len(spans_df),
        "served_examples": served_examples,
        "served_scoreable_examples": served_scoreable_examples,
        "distinct_queries": split.distinct_queries,
        "holdout_queries": split.holdout_queries,
        "label_rows": label_rows,
        "truth_rows": truth_rows,
        "approved_rows": approved_rows,
        "training_examples": len(trainset),
        "holdout_examples": len(holdout),
        "holdout_source": "ground_truth",
        **selection_summary,
        "bootstrap": bootstrap,
        "self_consistency": self_consistency,
        "baseline_score": baseline_score,
        "current_score": current_score,
        "candidate_score": candidate_score,
        "decision": decision,
        "version": version,
        "consumed_example_ids": consumed_example_ids,
    }


def _synthetic_aggregate_status(results: dict[str, dict[str, Any]]) -> str:
    statuses = {
        optimizer_type: result.get("status")
        for optimizer_type, result in results.items()
    }
    unsupported = {
        optimizer_type: status
        for optimizer_type, status in statuses.items()
        if status not in {"success", "no_data", "failed", "error"}
    }
    if unsupported:
        raise ValueError(f"Unsupported synthetic result statuses: {unsupported}")
    if not statuses:
        raise ValueError("Synthetic generation requires at least one optimizer result")
    if any(status in {"failed", "error"} for status in statuses.values()):
        return "failed"
    if any(status == "success" for status in statuses.values()):
        return "success"
    return "no_data"


def _prepare_cli_agent(agent, *, config_manager, telemetry_manager, tenant_id: str):
    """Wire a CLI-built agent the way the dispatcher wires a served one."""
    agent.telemetry_manager = telemetry_manager
    agent.bind_config_manager(config_manager)
    agent._artifact_tenant_id = tenant_id
    agent._load_artifact()
    return agent


async def _build_cli_entity_extractor(
    *,
    config_manager,
    telemetry_manager,
    tenant_id: str,
):
    """Build the production entity agent used to label synthetic examples."""
    from cogniverse_agents.entity_extraction_agent import (
        EntityExtractionAgent,
        EntityExtractionDeps,
        EntityExtractionInput,
    )

    require_config_manager(config_manager, owner="EntityExtractionAgent")
    system_config = config_manager.get_system_config()
    service_urls = system_config.inference_service_urls
    gliner_url = service_urls.get("gliner") if isinstance(service_urls, dict) else None
    if not isinstance(gliner_url, str) or not gliner_url.strip():
        raise ValueError(
            "GLiNER inference endpoint is required for synthetic entity extraction "
            f"for tenant={tenant_id!r}"
        )

    def build_agent():
        return _prepare_cli_agent(
            EntityExtractionAgent(
                deps=EntityExtractionDeps(gliner_inference_url=gliner_url)
            ),
            config_manager=config_manager,
            telemetry_manager=telemetry_manager,
            tenant_id=tenant_id,
        )

    try:
        agent = await asyncio.to_thread(build_agent)
    except Exception as exc:
        raise RuntimeError(
            "Entity extraction agent initialization failed for "
            f"tenant={tenant_id!r} endpoint={gliner_url!r}: {exc}"
        ) from exc

    async def extract_entities(source_text: str, request_tenant_id: str):
        if request_tenant_id != tenant_id:
            raise ValueError(
                "Entity extraction agent tenant mismatch: "
                f"configured={tenant_id!r} requested={request_tenant_id!r}"
            )
        typed_input = EntityExtractionInput(
            query=source_text,
            tenant_id=request_tenant_id,
        )
        try:
            return await agent.process(typed_input)
        except Exception as exc:
            raise RuntimeError(
                "Entity extraction agent failed for "
                f"tenant={request_tenant_id!r} source_text={source_text!r}: {exc}"
            ) from exc

    return extract_entities


async def _build_cli_routing_decider(
    *, config_manager: Any, telemetry_manager: Any, tenant_id: str
):
    """Build a tenant-bound production GatewayAgent routing callback."""
    from cogniverse_agents.gateway_agent import GatewayAgent, GatewayDeps, GatewayInput

    require_config_manager(config_manager, owner="GatewayAgent")
    system_config = config_manager.get_system_config()
    service_urls = system_config.inference_service_urls
    gliner_url = service_urls.get("gliner") if isinstance(service_urls, dict) else None
    if not isinstance(gliner_url, str) or not gliner_url.strip():
        raise ValueError(
            "GLiNER inference endpoint is required for synthetic routing "
            f"for tenant={tenant_id!r}"
        )

    def build_agent():
        from cogniverse_core.registries.agent_registry import configured_routes
        from cogniverse_foundation.config.utils import get_config

        agent = GatewayAgent(deps=GatewayDeps(gliner_inference_url=gliner_url))
        routing = config_manager.get_routing_config(tenant_id)
        agent.set_routes(
            *configured_routes(
                tenant_id,
                config_manager,
                get_config(tenant_id=tenant_id, config_manager=config_manager).get(
                    "agents", {}
                ),
                routing.route_agents,
                routing.capability_agents,
            )
        )
        return _prepare_cli_agent(
            agent,
            config_manager=config_manager,
            telemetry_manager=telemetry_manager,
            tenant_id=tenant_id,
        )

    try:
        agent = await asyncio.to_thread(build_agent)
    except Exception as exc:
        raise RuntimeError(
            "Gateway agent initialization failed for "
            f"tenant={tenant_id!r} endpoint={gliner_url!r}: {exc}"
        ) from exc

    async def route_query(query: str, request_tenant_id: str):
        if request_tenant_id != tenant_id:
            raise ValueError(
                "Gateway agent tenant mismatch: "
                f"configured={tenant_id!r} requested={request_tenant_id!r}"
            )
        try:
            return await agent.process(
                GatewayInput(query=query, tenant_id=request_tenant_id)
            )
        except Exception as exc:
            raise RuntimeError(
                "Gateway agent failed for "
                f"tenant={request_tenant_id!r} query={query!r}: {exc}"
            ) from exc

    return route_query


async def _build_cli_query_enhancer(
    *, config_manager: Any, telemetry_manager: Any, tenant_id: str
):
    """Build a tenant-bound production QueryEnhancementAgent callback."""
    from cogniverse_agents.query_enhancement_agent import (
        QueryEnhancementAgent,
        QueryEnhancementDeps,
        QueryEnhancementInput,
    )

    require_config_manager(config_manager, owner="QueryEnhancementAgent")
    agent = _prepare_cli_agent(
        QueryEnhancementAgent(deps=QueryEnhancementDeps()),
        config_manager=config_manager,
        telemetry_manager=telemetry_manager,
        tenant_id=tenant_id,
    )

    async def enhance_query(query: str, request_tenant_id: str, source_text: str):
        if request_tenant_id != tenant_id:
            raise ValueError(
                "Query enhancement agent tenant mismatch: "
                f"configured={tenant_id!r} requested={request_tenant_id!r}"
            )
        try:
            return await agent.process(
                QueryEnhancementInput(
                    query=query,
                    source_text=source_text,
                    tenant_id=request_tenant_id,
                )
            )
        except Exception as exc:
            raise RuntimeError(
                "Query enhancement agent failed for "
                f"tenant={request_tenant_id!r} query={query!r}: {exc}"
            ) from exc

    return enhance_query


async def _build_cli_profile_labeler(
    *, config_manager: Any, telemetry_manager: Any, tenant_id: str
):
    """Build a tenant-bound production ProfileSelectionAgent callback."""
    from cogniverse_agents.profile_selection_agent import (
        ProfileSelectionAgent,
        ProfileSelectionDeps,
        ProfileSelectionInput,
    )

    require_config_manager(config_manager, owner="ProfileSelectionAgent")

    def build_agent():
        return _prepare_cli_agent(
            ProfileSelectionAgent(deps=ProfileSelectionDeps(available_profiles=[])),
            config_manager=config_manager,
            telemetry_manager=telemetry_manager,
            tenant_id=tenant_id,
        )

    try:
        agent = await asyncio.to_thread(build_agent)
    except Exception as exc:
        raise RuntimeError(
            "Profile selection agent initialization failed for "
            f"tenant={tenant_id!r}: {exc}"
        ) from exc

    async def label_profile(
        query: str, available_profiles: list[str], request_tenant_id: str
    ):
        if request_tenant_id != tenant_id:
            raise ValueError(
                "Profile selection agent tenant mismatch: "
                f"configured={tenant_id!r} requested={request_tenant_id!r}"
            )
        try:
            return await agent.process(
                ProfileSelectionInput(
                    query=query,
                    available_profiles=list(available_profiles),
                    tenant_id=request_tenant_id,
                )
            )
        except Exception as exc:
            raise RuntimeError(
                "Profile selection agent failed for "
                f"tenant={request_tenant_id!r} query={query!r}: {exc}"
            ) from exc

    return label_profile


async def submit_synthetic_outcome(
    storage,
    *,
    tenant_id: str,
    optimizer_type: str,
    response,
    human_review: bool,
) -> dict:
    """Submit one optimizer's generated examples for review and describe the
    outcome as the synthetic run reports it.

    Each example becomes a pending review item scored by the synthetic
    confidence extractor; ``HumanApprovalAgent.submit_for_review`` persists
    the batch to ``storage`` and approves every item at or above the
    auto-approval threshold (every item without human review). The outcome
    carries the batch, its approval counts and how the service chose the
    profiles it sampled; ``no_data`` when ``response`` holds no examples.
    """
    from cogniverse_agents.approval import HumanApprovalAgent
    from cogniverse_core.approval.interfaces import (
        ApprovalBatch,
        ApprovalStatus,
        ReviewItem,
    )
    from cogniverse_foundation.config.unified_config import ApprovalConfig
    from cogniverse_synthetic.approval.confidence_extractor import (
        SyntheticDataConfidenceExtractor,
    )
    from cogniverse_synthetic.registry import APPROVED_TRAINING_AGENT_BY_OPTIMIZER

    generation = {
        "schema_name": response.schema_name,
        "selected_profiles": list(response.selected_profiles),
        "profile_selection_reasoning": response.profile_selection_reasoning,
        "generation_time_ms": response.metadata.get("generation_time_ms"),
    }
    if not response.data:
        return {"status": "no_data", "examples_generated": 0, **generation}

    batch_id = f"synthetic_{optimizer_type}_{uuid.uuid4().hex}"
    agent_type = APPROVED_TRAINING_AGENT_BY_OPTIMIZER[optimizer_type]
    confidence_extractor = SyntheticDataConfidenceExtractor()
    review_items = [
        ReviewItem(
            item_id=f"{batch_id}_{index}",
            data=dict(item),
            confidence=confidence_extractor.extract(item),
            status=ApprovalStatus.PENDING_REVIEW,
            metadata={
                "agent_type": agent_type,
                "optimizer_type": optimizer_type,
                "synthetic": True,
            },
        )
        for index, item in enumerate(response.data)
    ]
    batch = ApprovalBatch(
        batch_id=batch_id,
        items=review_items,
        context={
            "tenant_id": tenant_id,
            "agent_type": agent_type,
            "optimizer": optimizer_type,
            "purpose": "optimizer_training",
        },
    )
    approval_agent = HumanApprovalAgent(
        confidence_extractor=confidence_extractor,
        confidence_threshold=(
            ApprovalConfig().confidence_threshold if human_review else 0.0
        ),
        storage=storage,
    )
    batch = await approval_agent.submit_for_review(batch)
    stats = approval_agent.get_approval_stats(batch)
    return {
        "status": "success",
        "examples_generated": len(review_items),
        "batch_id": batch.batch_id,
        "auto_approved": stats["auto_approved"],
        "pending_review": stats["pending_review"],
        "avg_confidence": stats["avg_confidence"],
        **generation,
    }


def _synthetic_service(
    config_manager,
    synthetic_runtime_config,
    *,
    tenant_id: str,
    schemas_dir: Path,
    entity_extractor=None,
    routing_decider=None,
    query_enhancer=None,
    profile_labeler=None,
):
    """A ``SyntheticDataService`` over the tenant's search backend, after
    checking the backend can be reached, labeling with the production calls
    given (entity extractor, routing decider, query enhancer, profile
    labeler)."""
    from cogniverse_core.registries.backend_registry import BackendRegistry
    from cogniverse_core.schemas.filesystem_loader import FilesystemSchemaLoader
    from cogniverse_synthetic.service import SyntheticDataService

    # Tenant isolation is per query (tenant_id in the query), so the backend
    # is resolved without one; the schema loader is required for its init.
    def resolve_synthetic_backend():
        return BackendRegistry().get_search_backend(
            name=synthetic_runtime_config.backend_config.backend_type,
            config_manager=config_manager,
            schema_loader=FilesystemSchemaLoader(schemas_dir),
        )

    try:
        resolve_synthetic_backend()
    except Exception as exc:
        raise RuntimeError(
            "Synthetic backend access failed for "
            f"tenant={tenant_id!r} "
            "backend="
            f"{synthetic_runtime_config.backend_config.backend_type!r}: {exc}"
        ) from exc

    return SyntheticDataService(
        backend_resolver=resolve_synthetic_backend,
        config_manager=config_manager,
        backend_config=synthetic_runtime_config.backend_config,
        generator_config=synthetic_runtime_config.generator_config,
        agents_config=synthetic_runtime_config.agents_config,
        entity_extractor=entity_extractor,
        routing_decider=routing_decider,
        query_enhancer=query_enhancer,
        profile_labeler=profile_labeler,
    )


async def run_synthetic_generation(
    tenant_id: str,
    optimizer_types: list[str] | None = None,
    options=None,
    telemetry_otlp_endpoint: str | None = None,
    *,
    schemas_dir: Path,
) -> dict:
    """Generate synthetic training data for optimizer types.

    Uses SyntheticDataService to create ``options.count`` examples per
    optimizer type (a ``SyntheticRunOptions``) and submits each type's batch
    for review: an example at or above the approval threshold is approved
    for training at once, the rest wait for a reviewer. Without human review
    every example is approved. Each type's result carries the batch, its
    approval counts and how the service chose the profiles it sampled.
    """
    from cogniverse_runtime.optimization_options import SyntheticRunOptions

    options = options or SyntheticRunOptions()
    from cogniverse_core.common.tenant_utils import require_tenant_id
    from cogniverse_foundation.config.utils import (
        get_config,
    )
    from cogniverse_foundation.telemetry.manager import get_telemetry_manager
    from cogniverse_synthetic.registry import (
        APPROVED_TRAINING_AGENT_BY_OPTIMIZER,
    )

    tenant_id = require_tenant_id(tenant_id, source="run_synthetic_generation")

    if optimizer_types is None:
        optimizer_types = list(APPROVED_TRAINING_AGENT_BY_OPTIMIZER)
    unsupported_types = [
        optimizer_type
        for optimizer_type in optimizer_types
        if optimizer_type not in APPROVED_TRAINING_AGENT_BY_OPTIMIZER
    ]
    if unsupported_types:
        raise ValueError(
            "synthetic optimizer types have no approved training-data consumer: "
            f"{unsupported_types}"
        )

    logger.info(
        "Starting synthetic generation for tenant=%s types=%s options=%s",
        tenant_id,
        optimizer_types,
        options.model_dump(),
    )

    config_manager = _cli_config_manager()
    config = get_config(tenant_id=tenant_id, config_manager=config_manager)

    from cogniverse_runtime.synthetic_config import parse_synthetic_runtime_config

    try:
        synthetic_runtime_config = parse_synthetic_runtime_config(
            config,
            tenant_id=tenant_id,
        )
    except ValueError as exc:
        error = str(exc)
        logger.error("Synthetic configuration rejected: %s", error)
        results = {
            optimizer_type: {"status": "failed", "error": error}
            for optimizer_type in optimizer_types
        }
        return {"status": "failed", "results": results}

    telemetry_manager = get_telemetry_manager(otlp_endpoint=telemetry_otlp_endpoint)
    entity_extractor = None
    routing_decider = None
    query_enhancer = None
    profile_labeler = None
    entity_dependent_types = {"routing", "entity_extraction"}
    results = {}
    if set(optimizer_types) & entity_dependent_types:
        try:
            entity_extractor = await _build_cli_entity_extractor(
                config_manager=config_manager,
                telemetry_manager=telemetry_manager,
                tenant_id=tenant_id,
            )
        except (RuntimeError, ValueError) as exc:
            error = str(exc)
            logger.error("Synthetic entity extraction unavailable: %s", error)
            results.update(
                {
                    optimizer_type: {"status": "failed", "error": error}
                    for optimizer_type in optimizer_types
                    if optimizer_type in entity_dependent_types
                }
            )

    if "routing" in optimizer_types and "routing" not in results:
        try:
            routing_decider = await _build_cli_routing_decider(
                config_manager=config_manager,
                telemetry_manager=telemetry_manager,
                tenant_id=tenant_id,
            )
        except (RuntimeError, ValueError) as exc:
            error = str(exc)
            logger.error("Synthetic routing unavailable: %s", error)
            results["routing"] = {"status": "failed", "error": error}

    if "query_enhancement" in optimizer_types:
        try:
            query_enhancer = await _build_cli_query_enhancer(
                config_manager=config_manager,
                telemetry_manager=telemetry_manager,
                tenant_id=tenant_id,
            )
        except (RuntimeError, ValueError) as exc:
            error = str(exc)
            logger.error("Synthetic query enhancement unavailable: %s", error)
            results["query_enhancement"] = {"status": "failed", "error": error}

    if "profile" in optimizer_types:
        try:
            profile_labeler = await _build_cli_profile_labeler(
                config_manager=config_manager,
                telemetry_manager=telemetry_manager,
                tenant_id=tenant_id,
            )
        except (RuntimeError, ValueError) as exc:
            error = str(exc)
            logger.error("Synthetic profile selection unavailable: %s", error)
            results["profile"] = {"status": "failed", "error": error}

    # Synthetic generators that wrap DSPy modules need an LM scoped to this
    # async task. A global DSPy configuration can only be changed by its owner
    # task and would also leak the tenant's binding into concurrent runs.
    import dspy

    from cogniverse_foundation.config.llm_factory import create_dspy_lm

    llm_endpoint = config.get_llm_config().primary
    synthetic_lm = create_dspy_lm(llm_endpoint)

    for opt_type in optimizer_types:
        if opt_type in results:
            continue
        try:
            from cogniverse_synthetic.schemas import SyntheticDataRequest

            service = _synthetic_service(
                config_manager,
                synthetic_runtime_config,
                tenant_id=tenant_id,
                schemas_dir=schemas_dir,
                entity_extractor=entity_extractor,
                routing_decider=routing_decider,
                query_enhancer=query_enhancer,
                profile_labeler=profile_labeler,
            )

            request = SyntheticDataRequest(
                optimizer=opt_type,
                count=options.count,
                vespa_sample_size=options.vespa_sample_size,
                max_profiles=options.max_profiles,
                tenant_id=tenant_id,
                **({"strategy": options.strategy} if options.strategy else {}),
            )
            with dspy.context(lm=synthetic_lm):
                response = await service.generate(request)

            storage = (
                _approval_storage(config_manager, telemetry_manager, tenant_id)
                if response.data
                else None
            )
            results[opt_type] = await submit_synthetic_outcome(
                storage,
                tenant_id=tenant_id,
                optimizer_type=opt_type,
                response=response,
                human_review=options.human_review,
            )

            logger.info(
                "Generated %d synthetic examples for %s",
                len(response.data),
                opt_type,
            )

        except Exception as e:
            logger.error("Synthetic generation failed for %s: %s", opt_type, e)
            results[opt_type] = {"status": "failed", "error": str(e)}

    return {
        "status": _synthetic_aggregate_status(results),
        "results": results,
    }


def emit_ab_compare_span(
    tracer: Any, result: Any, tenant_id: str, queries_dataset: str
) -> None:
    """Record one compared row as an ``rlm.ab_compare`` span carrying
    ``result.to_telemetry_dict()`` as ``openinference.*`` attributes."""
    from cogniverse_foundation.telemetry.span_metrics import AB_COMPARE_SPAN_NAME

    with tracer.start_as_current_span(AB_COMPARE_SPAN_NAME) as span:
        for key, value in result.to_telemetry_dict().items():
            if value is None:
                continue
            span.set_attribute(f"openinference.{key}", value)
        span.set_attribute("openinference.tenant_id", tenant_id)
        span.set_attribute("openinference.queries_dataset", queries_dataset)


async def run_ab_compare(
    *,
    tenant_id: str,
    queries_dataset: str,
    judge_substring: Optional[str] = None,
    rlm_max_iterations: int = 10,
    rlm_max_llm_calls: int = 30,
    telemetry_otlp_endpoint: Optional[str] = None,
) -> Dict[str, Any]:
    """run RLMABRunner over a Phoenix queries dataset.

    The dataset must contain rows with at least ``query`` and ``context``
    columns (Phoenix wraps these under ``input``/``output`` dicts when
    saved with input_keys; we flatten on load). For each row we run both
    arms and emit a Phoenix span (``rlm.ab_compare``) with the harness's
    ``to_telemetry_dict()`` as attributes — that's what the runtime's A/B
    comparison metrics read.

    Optional ``judge_substring`` enables a deterministic substring-match
    judge (1.0 if the substring appears in the answer, 0.0 otherwise).
    Real eval-time judges should be wired by the caller; this is the
    minimum viable judge for getting a `judge_delta` populated in CI.

    Returns aggregated stats so the operator can see per-dataset trends
    without tailing Phoenix.
    """
    from opentelemetry import trace
    from phoenix.client import Client as PhoenixSyncClient

    from cogniverse_agents.inference.ab_harness import RLMABRunner
    from cogniverse_foundation.config.utils import (
        get_config,
    )

    config_manager = _cli_config_manager()
    cfg = get_config(tenant_id=tenant_id, config_manager=config_manager)
    llm_primary = cfg.get_llm_config().primary

    sync_client = PhoenixSyncClient(
        base_url=_cli_telemetry_endpoints()["http_endpoint"]
    )

    try:
        dataset = sync_client.datasets.get_dataset(dataset=queries_dataset)
        df = dataset.to_dataframe()
    except Exception as exc:
        logger.error("ab-compare: dataset %r not loadable: %s", queries_dataset, exc)
        return {"status": "failed", "error": str(exc)}

    # Flatten input/output dicts the way run_triggered_optimization does.
    if "input" in df.columns and "query" not in df.columns:
        import pandas as _pd

        flat = []
        for _, row in df.iterrows():
            inp = row.get("input", {}) or {}
            out = row.get("output", {}) or {}
            flat.append({**inp, **out})
        df = _pd.DataFrame(flat)

    if "query" not in df.columns or "context" not in df.columns:
        return {
            "status": "failed",
            "error": (
                f"dataset {queries_dataset!r} must expose 'query' and 'context' "
                f"columns; got {list(df.columns)}"
            ),
        }

    judge = None
    if judge_substring:
        token = judge_substring

        def _substring_judge(_q: str, _ctx: str, ans: str) -> float:
            return 1.0 if token.lower() in (ans or "").lower() else 0.0

        judge = _substring_judge

    runner = RLMABRunner(
        llm_config=llm_primary,
        judge=judge,
        rlm_max_iterations=rlm_max_iterations,
        rlm_max_llm_calls=rlm_max_llm_calls,
        tenant_id=tenant_id,
        config_manager=config_manager,
    )

    # Emit the comparison span through the tenant's own provider so it lands
    # in that tenant's project -- not the global no-op provider, which
    # discards it. Falls back to the global tracer only when telemetry is
    # disabled and no tenant tracer exists.
    from cogniverse_foundation.telemetry.manager import get_telemetry_manager

    telemetry_manager = get_telemetry_manager(otlp_endpoint=telemetry_otlp_endpoint)
    tracer = telemetry_manager._get_tracer_for_project(
        tenant_id, None
    ) or trace.get_tracer("cogniverse.ab_compare")

    rows: list = []
    for _, r in df.iterrows():
        query = str(r["query"])
        context = str(r["context"])
        try:
            result = runner.run(query=query, context=context)
        except Exception as exc:
            logger.warning("ab-compare: arm failure on query=%r: %s", query[:60], exc)
            continue

        emit_ab_compare_span(tracer, result, tenant_id, queries_dataset)
        rows.append(result)

    # This is a short-lived job: flush batched spans before returning so the
    # emitted rlm.ab_compare spans reach Phoenix rather than being dropped on
    # process exit.
    telemetry_manager.force_flush()

    if not rows:
        return {
            "status": "failed",
            "error": "no rows produced both arms successfully",
            "queries_dataset": queries_dataset,
        }

    n = len(rows)
    avg_latency_delta = sum(r.comparison.latency_delta_ms for r in rows) / n
    avg_tokens_delta = sum(r.comparison.tokens_delta for r in rows) / n
    judge_deltas = [
        r.comparison.judge_delta for r in rows if r.comparison.judge_delta is not None
    ]
    avg_judge_delta = sum(judge_deltas) / len(judge_deltas) if judge_deltas else None
    fallback_count = sum(1 for r in rows if r.with_rlm.was_fallback)

    summary = {
        "status": "ok",
        "queries_dataset": queries_dataset,
        "tenant_id": tenant_id,
        "rows_compared": n,
        "avg_latency_delta_ms": avg_latency_delta,
        "avg_tokens_delta": avg_tokens_delta,
        "avg_judge_delta": avg_judge_delta,
        "rlm_fallback_rate": fallback_count / n,
        "ab_ids": [r.ab_id for r in rows],
    }
    logger.info("A/B compare complete: %s", summary)
    return summary


def run_egress_netpol(
    *,
    policy_dir: str,
    output_dir: str,
    service_map: Dict[str, str],
    namespace: str = "cogniverse",
    pod_app_label: str = "cogniverse",
    helm_conditional: Optional[str] = None,
    unified_pod_selector: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    """emit k8s NetworkPolicy CRDs from agent policy YAMLs.

    Reads every YAML in ``policy_dir`` whose
    ``network_policies.deny_all_other`` is true, translates the egress
    list into NetworkPolicy egress rules.

    Two emit modes:
      * **per-agent (default)**: writes one NetworkPolicy per agent under
        ``output_dir/<agent>-egress-netpol.yaml`` selecting on
        ``app=<pod_app_label>, cogniverse-agent=<agent>``. Use this when
        each agent runs in its own Deployment so the labels match.
      * **unified-runtime** (``unified_pod_selector`` set): emits ONE
        NetworkPolicy named ``runtime-egress-netpol.yaml`` whose
        ``spec.egress`` is the de-duplicated UNION of every agent's
        allowed destinations and whose ``spec.podSelector.matchLabels``
        come from ``unified_pod_selector``. Use this when every agent
        runs inside a single shared runtime pod (the default helm chart
        topology) — per-agent L4 enforcement is impossible there, but
        cluster-wide deny-all-other-egress with a union allowlist is
        still real defense-in-depth on top of the application-layer
        OpenShell sandbox enforcement.

    Why this exists: the agent policy YAMLs declare per-agent egress
    constraints (Vespa for SearchAgent, the configured LM for SummarizerAgent,
    etc.) but in-process Python enforcement is fundamentally weak — a
    compromised process can ``socket.connect`` past any httpx wrapper.
    NetworkPolicy is enforced in the kernel by the cluster's CNI
    plugin (Cilium / Calico / etc.), so it's process-bypass-proof and
    independent of which HTTP library the agent uses.

    Args:
        policy_dir: Where the agent policy YAMLs live (default
            ``configs/agent_policies/``).
        output_dir: Where to write the generated NetworkPolicy YAMLs.
            Operators check these into the helm chart's
            ``templates/agent-egress/`` so helm applies them at
            deploy time.
        service_map: Logical service name → ``namespace/service-name:port``
            mapping (e.g. ``vespa=cogniverse/vespa-service:8080``). A policy
            rule whose host:port is a mapped service's name and port reaches
            that service; a ``localhost:N`` rule reaches the mapped services
            on port N that no rule names. The resulting NetworkPolicy uses
            podSelectors that target those services.
        namespace: k8s namespace the NetworkPolicy lives in.
        pod_app_label: ``app=`` label that selects cogniverse pods in
            per-agent mode. Ignored when ``unified_pod_selector`` is
            set.
        helm_conditional: Wrap each emitted YAML in a helm ``{{- if X }}``
            … ``{{- end }}`` so a values flag toggles application.
        unified_pod_selector: When provided, emit a single union policy
            selecting on these labels (e.g.
            ``{"app.kubernetes.io/component": "runtime"}``).

    Returns a summary dict suitable for the CLI's stdout JSON.
    """
    from pathlib import Path as _Path

    import yaml as _yaml

    out = _Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    services: List[Dict[str, Any]] = []
    for logical, target in service_map.items():
        # Format: "namespace/service-name:port"
        try:
            ns_part, port_str = target.rsplit(":", 1)
            svc_namespace, svc_name = ns_part.split("/", 1)
            port = int(port_str)
        except (ValueError, IndexError) as exc:
            raise ValueError(
                f"--service-map {logical}={target!r} is malformed; expected "
                "'namespace/service:port'"
            ) from exc
        services.append(
            {
                "logical": logical,
                "namespace": svc_namespace,
                "service": svc_name,
                "port": port,
            }
        )

    written: List[str] = []
    skipped: List[Dict[str, str]] = []

    eligible: List[tuple] = []  # (agent_name, [policy egress rules])
    for yaml_path in sorted(_Path(policy_dir).glob("*.yaml")):
        agent_name = yaml_path.stem
        with open(yaml_path) as f:
            policy_blob = _yaml.safe_load(f) or {}

        netpols = policy_blob.get("network_policies") or {}
        if not netpols.get("deny_all_other"):
            skipped.append({"agent": agent_name, "reason": "deny_all_other not set"})
            continue
        eligible.append((agent_name, netpols.get("egress") or []))

    def _address(rule: Dict[str, Any]) -> tuple:
        return rule.get("host"), int(rule.get("port", 0))

    # A service some rule names by its own address is reached only by that name.
    named = {
        _address(rule)
        for _agent, rules in eligible
        for rule in rules
        if any(_address(rule) == (s["service"], s["port"]) for s in services)
    }

    def _targets(rule: Dict[str, Any]) -> List[Dict[str, Any]]:
        host, port = _address(rule)
        if (host, port) in named:
            return [s for s in services if (s["service"], s["port"]) == (host, port)]
        if host != "localhost":
            return []
        return [
            s
            for s in services
            if s["port"] == port and (s["service"], s["port"]) not in named
        ]

    per_agent_rules: List[tuple] = []  # (agent_name, [egress_rules])
    for agent_name, policy_rules in eligible:
        egress_rules: List[Dict[str, Any]] = []
        unmapped: List[str] = []
        for rule in policy_rules:
            targets = _targets(rule)
            if not targets:
                host, port = _address(rule)
                unmapped.append(f"{host}:{port}")
                continue
            egress_rules.extend(
                {
                    "to": [
                        {
                            "namespaceSelector": {
                                "matchLabels": {
                                    "kubernetes.io/metadata.name": svc["namespace"]
                                }
                            },
                            "podSelector": {"matchLabels": {"app": svc["service"]}},
                        }
                    ],
                    "ports": [
                        {
                            "port": svc["port"],
                            "protocol": str(rule.get("protocol", "tcp")).upper(),
                        }
                    ],
                }
                for svc in targets
            )

        if unmapped:
            skipped.append(
                {
                    "agent": agent_name,
                    "reason": (
                        f"egress rules {sorted(set(unmapped))} not in --service-map"
                    ),
                }
            )
            continue

        # DNS is mandatory for any egress to resolve service names.
        egress_rules.append(
            {
                "to": [
                    {
                        "namespaceSelector": {
                            "matchLabels": {
                                "kubernetes.io/metadata.name": "kube-system"
                            }
                        },
                        "podSelector": {"matchLabels": {"k8s-app": "kube-dns"}},
                    }
                ],
                "ports": [
                    {"port": 53, "protocol": "UDP"},
                    {"port": 53, "protocol": "TCP"},
                ],
            }
        )

        per_agent_rules.append((agent_name, egress_rules))

    # Second pass: emit either one union policy (unified mode) or one
    # policy per agent (per-agent mode).
    if unified_pod_selector:
        # De-duplicate egress rules across agents — two agents that both
        # need DNS or both need vespa shouldn't produce duplicate yaml
        # entries.
        union: List[Dict[str, Any]] = []
        seen_keys = set()
        for _agent, rules in per_agent_rules:
            for rule in rules:
                key = _yaml.safe_dump(rule, sort_keys=True)
                if key in seen_keys:
                    continue
                seen_keys.add(key)
                union.append(rule)

        netpol_doc = {
            "apiVersion": "networking.k8s.io/v1",
            "kind": "NetworkPolicy",
            "metadata": {
                "name": "cogniverse-runtime-egress",
                "namespace": namespace,
                "labels": {"cogniverse-component": "runtime"},
            },
            "spec": {
                "podSelector": {"matchLabels": dict(unified_pod_selector)},
                "policyTypes": ["Egress"],
                "egress": union,
            },
        }
        out_path = out / "runtime-egress-netpol.yaml"
        with open(out_path, "w") as f:
            if helm_conditional:
                f.write("{{- if " + helm_conditional + " }}\n")
            _yaml.safe_dump(netpol_doc, f, sort_keys=False, default_flow_style=False)
            if helm_conditional:
                f.write("{{- end }}\n")
        written.append(str(out_path))
        logger.info(
            "Wrote unified NetworkPolicy → %s (%d egress rules from %d agents)",
            out_path,
            len(union),
            len(per_agent_rules),
        )
    else:
        for agent_name, egress_rules in per_agent_rules:
            netpol_doc = {
                "apiVersion": "networking.k8s.io/v1",
                "kind": "NetworkPolicy",
                "metadata": {
                    "name": f"cogniverse-{agent_name.replace('_', '-')}-egress",
                    "namespace": namespace,
                    "labels": {"cogniverse-agent": agent_name},
                },
                "spec": {
                    "podSelector": {
                        "matchLabels": {
                            "app": pod_app_label,
                            "cogniverse-agent": agent_name,
                        }
                    },
                    "policyTypes": ["Egress"],
                    "egress": egress_rules,
                },
            }

            out_path = out / f"{agent_name}-egress-netpol.yaml"
            with open(out_path, "w") as f:
                if helm_conditional:
                    f.write("{{- if " + helm_conditional + " }}\n")
                _yaml.safe_dump(
                    netpol_doc, f, sort_keys=False, default_flow_style=False
                )
                if helm_conditional:
                    f.write("{{- end }}\n")
            written.append(str(out_path))
            logger.info(
                "Wrote NetworkPolicy for %s → %s (%d egress rules)",
                agent_name,
                out_path,
                len(egress_rules),
            )

    return {
        "status": "ok",
        "policy_dir": str(policy_dir),
        "output_dir": str(output_dir),
        "written": written,
        "skipped": skipped,
        "service_map": service_map,
        "mode": "unified" if unified_pod_selector else "per-agent",
    }


def _cli_telemetry_endpoints() -> Dict[str, str]:
    """The Phoenix endpoints the deployment names for this CLI process.

    Read from ``TELEMETRY_HTTP_ENDPOINT`` and ``TELEMETRY_OTLP_ENDPOINT``, the
    variables the chart sets on every pod that runs this CLI. Either one unset
    raises: a CLI that reaches for a default Phoenix reads and writes a store
    the deployment never uses.
    """
    missing = [
        name
        for name in ("TELEMETRY_HTTP_ENDPOINT", "TELEMETRY_OTLP_ENDPOINT")
        if not os.environ.get(name)
    ]
    if missing:
        raise ValueError(
            f"{' and '.join(missing)} must name the deployment's Phoenix "
            "for this optimization CLI mode"
        )
    return {
        "http_endpoint": os.environ["TELEMETRY_HTTP_ENDPOINT"],
        "grpc_endpoint": os.environ["TELEMETRY_OTLP_ENDPOINT"],
    }


def _build_phoenix_provider_for_cli(tenant_id: str):
    """Construct a PhoenixProvider on the deployment's Phoenix endpoints."""
    from cogniverse_telemetry_phoenix.provider import PhoenixProvider

    provider = PhoenixProvider()
    provider.initialize({"tenant_id": tenant_id, **_cli_telemetry_endpoints()})
    return provider


async def run_rollback(
    *,
    tenant_id: str,
    agent_type: str,
    prompts_version: Optional[int] = None,
    demos_version: Optional[int] = None,
) -> Dict[str, Any]:
    """restore active artefacts to a previously-snapshotted version.

    Wraps :meth:`ArtifactManager.rollback_to_version` so an operator can
    run e.g. ``cogniverse-optim --mode rollback --tenant-id acme
    --agent search_agent --prompts-version 3``.

    The current active artefacts are themselves snapshotted before the
    rollback (the manager method does this) so the rollback is itself
    reversible — the returned ``backup_versions`` dict contains the
    versions you'd pass to ``rollback`` again to undo this operation.
    """
    from cogniverse_agents.optimizer.artifact_manager import ArtifactManager

    telemetry_provider = _build_phoenix_provider_for_cli(tenant_id)
    am = ArtifactManager(telemetry_provider, tenant_id)
    logger.info(
        "Rollback: tenant=%s agent=%s prompts_v=%s demos_v=%s",
        tenant_id,
        agent_type,
        prompts_version,
        demos_version,
    )
    summary = await am.rollback_to_version(
        agent_type=agent_type,
        prompts_version=prompts_version,
        demos_version=demos_version,
    )
    logger.info("Rollback complete: %s", summary)
    return summary


def build_parser() -> argparse.ArgumentParser:
    """Build the optimization CLI argument parser.

    Exposed separately from ``main`` so tests assert against the REAL parser
    (its modes, defaults, required flags) instead of a hand-built copy that
    can silently drift from production.
    """
    parser = argparse.ArgumentParser(description="Cogniverse Optimization CLI")
    parser.add_argument(
        "--mode",
        choices=[
            "cleanup",
            "triggered",
            "simba",
            "workflow",
            "gateway-thresholds",
            "online-routing-eval",
            "llm-annotate",
            "online-eval",
            "profile",
            "profile-ground-truth-check",
            "entity-extraction",
            "synthetic",
            "routing",
            "unified",
            "rollback",
            "ab-compare",
            "egress-netpol",
            "monthly-reports",
            "pause-serving",
            "resume-serving",
            "serving-pause-check",
            "hold-quality-triggers",
            "release-quality-triggers",
            "router-adapter",
        ],
        required=True,
    )
    # monthly-reports writes its JSON output here for a follow-up
    # workflow step to upload via mc. Inside the cron pod this is a
    # mounted emptyDir / PVC; local CLI runs default to ./reports.
    parser.add_argument(
        "--reports-output-dir",
        default="./reports",
        help="Output directory for monthly-reports mode (default: ./reports)",
    )
    # --tenant-id is required for most modes; cleanup + monthly-reports
    # are the exceptions and run globally when omitted, so the
    # daily-cleanup / monthly-reports CronWorkflows (no tenant) don't
    # exit 2 on argparse.
    parser.add_argument(
        "--tenant-id",
        default=None,
        help=(
            "Tenant ID (required for all modes except --mode cleanup / "
            "--mode monthly-reports)"
        ),
    )
    parser.add_argument(
        "--agents",
        help="Comma-separated agent names for triggered mode",
    )
    parser.add_argument(
        "--trigger-dataset",
        help="Phoenix dataset name containing trigger payload",
    )
    parser.add_argument(
        "--options",
        help=(
            "Run options of the synthetic, routing, workflow and unified modes "
            "as JSON (cogniverse_runtime.optimization_options)"
        ),
    )
    parser.add_argument(
        "--outcome-file",
        help=(
            "Also write the final JSON document here, or a failed document "
            "naming the exception when the run raises"
        ),
    )
    parser.add_argument("--log-retention-days", type=int)
    parser.add_argument("--memory-retention-days", type=int)
    # rollback mode args. Operators run e.g.
    #   cogniverse-optim --mode rollback --tenant-id acme \
    #       --agent search_agent --prompts-version 3
    # to restore search_agent's active prompts to v3. Demos rollback is
    # independent so a caller can roll back just one or both.
    parser.add_argument(
        "--agent",
        help="Single agent name (rollback mode)",
    )
    parser.add_argument(
        "--prompts-version",
        type=int,
        help="Prompts version to restore (rollback mode)",
    )
    parser.add_argument(
        "--demos-version",
        type=int,
        help="Demonstrations version to restore (rollback mode)",
    )
    # ab-compare mode args. Operators run e.g.
    #   cogniverse-optim --mode ab-compare --tenant-id acme \
    #       --queries-dataset golden_eval_v1 [--judge-substring 'Paris']
    parser.add_argument(
        "--queries-dataset",
        help="Phoenix dataset of (query, context) rows (ab-compare mode)",
    )
    parser.add_argument(
        "--judge-substring",
        help="Optional substring judge for ab-compare mode (1.0 if present)",
    )
    parser.add_argument(
        "--rlm-max-iterations",
        type=int,
        default=10,
        help="Per-arm RLM iteration cap (ab-compare mode)",
    )
    parser.add_argument(
        "--rlm-max-llm-calls",
        type=int,
        default=30,
        help="Per-arm RLM total LLM call cap (ab-compare mode)",
    )
    # egress-netpol mode args. Generates k8s NetworkPolicy CRDs from
    # the agent policy YAMLs in configs/agent_policies/. Operators run e.g.
    #   cogniverse-optim --mode egress-netpol \
    #       --policy-dir configs/agent_policies/ \
    #       --output-dir charts/cogniverse/templates/networkpolicies/ \
    #       --service-map vespa=cogniverse/vespa-service:8080 \
    #       --service-map llm=cogniverse/cogniverse-vllm-llm-student:8000
    parser.add_argument(
        "--policy-dir",
        default="configs/agent_policies",
        help="Source directory of agent policy YAMLs (egress-netpol mode)",
    )
    parser.add_argument(
        "--output-dir",
        help="Where to write generated NetworkPolicy YAMLs (egress-netpol mode)",
    )
    parser.add_argument(
        "--service-map",
        action="append",
        default=[],
        help=(
            "Logical service mapping `name=namespace/service:port` "
            "(repeatable; egress-netpol mode)"
        ),
    )
    parser.add_argument(
        "--netpol-namespace",
        default="cogniverse",
        help="k8s namespace for the generated NetworkPolicies",
    )
    parser.add_argument(
        "--netpol-app-label",
        default="cogniverse",
        help="Pod `app=` label that scopes the policies to cogniverse pods",
    )
    parser.add_argument(
        "--helm-conditional",
        default=None,
        help=(
            "When set, wrap each emitted YAML in `{{- if <expr> }}` ... "
            "`{{- end }}` so the helm chart's values.yaml flag toggles "
            "whether the NetworkPolicy applies. Example: "
            "`.Values.networkPolicy.agentEgress.enabled`."
        ),
    )
    parser.add_argument(
        "--unified-pod-selector",
        action="append",
        default=[],
        help=(
            "key=value (repeatable). When set, emit ONE NetworkPolicy "
            "selecting on these labels with the de-duplicated UNION of "
            "every agent's egress destinations. Use this for the "
            "default unified-runtime topology where all agents run in "
            "the same pod. Example: "
            "`--unified-pod-selector app.kubernetes.io/component=runtime`. "
            "When omitted, emits one NetworkPolicy per agent "
            "(per-agent-pod topology)."
        ),
    )
    parser.add_argument(
        "--lookback-hours",
        type=float,
        default=24.0,
        help="Hours of span history to analyze. Accepts fractions (e.g. 0.1 "
        "= 6 minutes) so e2e tests can scope to the current fixture "
        "window without picking up spans from earlier runs.",
    )
    parser.add_argument(
        "--embedder-url",
        default=None,
        help="Text embeddings endpoint for training selection.",
    )
    # pause-serving records that --run stops --services (comma-separated
    # inference service keys); resume-serving clears the record. The label
    # and training stages of a profile, routing or unified run key the saved
    # profile labels by --run.
    parser.add_argument("--run", default="")
    parser.add_argument("--services", default="")
    # hold-quality-triggers holds the quality monitor's triggers for --holder
    # over the next --hold-seconds; release-quality-triggers releases it.
    parser.add_argument("--holder", default="")
    parser.add_argument("--hold-seconds", type=int, default=0)
    parser.add_argument(
        "--stage",
        choices=["labels", "train", "eval"],
        default="train",
        help=(
            "labels: search the ground truth and save the profile labels "
            "(profile, routing, unified), before the teacher starts; train: "
            "the mode's training; eval: the golden-set score after a "
            "triggered run, once serving is restored"
        ),
    )
    return parser


# Modes that run each stage other than ``train``.
STAGE_MODES = {
    "labels": frozenset({"profile", "routing", "unified"}),
    "eval": frozenset({"triggered"}),
}
# Modes whose training stage reads the profile labels saved under --run.
LABELED_MODES = STAGE_MODES["labels"]


def run_pause_serving(run: str, services: list[str]) -> dict:
    """Record that optimization run ``run`` stops ``services``."""
    from cogniverse_core.query.serving_pause import record_serving_pause

    paused = sorted({service for service in services if service})
    record_serving_pause(_cli_config_manager().store, run, paused)
    return {"status": "success", "run": run, "paused": paused}


def run_serving_pause_check() -> str:
    """``paused`` while a pause is recorded, else ``clear``; a store that
    cannot answer raises."""
    from cogniverse_core.query.serving_pause import current_serving_pause

    if current_serving_pause(_cli_config_manager().store) is None:
        return "clear"
    return "paused"


def run_resume_serving() -> dict:
    """Record that no optimization run stops any service."""
    from cogniverse_core.query.serving_pause import clear_serving_pause

    clear_serving_pause(_cli_config_manager().store)
    return {"status": "success", "paused": []}


def _trigger_hold_documents(holds) -> list[dict]:
    return [{"holder": h.holder, "until": h.until.isoformat()} for h in holds]


def run_hold_quality_triggers(holder: str, hold_seconds: int) -> dict:
    """Hold the quality monitor's triggers for ``holder`` over the next
    ``hold_seconds``; the holds standing once it is written."""
    from cogniverse_runtime.quality_trigger_hold import (
        active_trigger_holds,
        hold_triggers,
    )

    if hold_seconds <= 0:
        raise ValueError(f"--hold-seconds must be positive, not {hold_seconds}")
    store = _cli_config_manager().store
    now = datetime.now(timezone.utc)
    hold = hold_triggers(store, holder, now + timedelta(seconds=hold_seconds))
    holds = active_trigger_holds(store, now)
    if hold not in holds:
        raise RuntimeError(
            f"trigger hold of {holder} until {hold.until.isoformat()} was "
            f"written but the store reads back {_trigger_hold_documents(holds)}"
        )
    return {
        "status": "success",
        "holder": holder,
        "until": hold.until.isoformat(),
        "holds": _trigger_hold_documents(holds),
    }


def run_release_quality_triggers(holder: str) -> dict:
    """Release ``holder``'s hold on the quality monitor's triggers; the holds
    still standing."""
    from cogniverse_runtime.quality_trigger_hold import (
        active_trigger_holds,
        release_triggers,
    )

    store = _cli_config_manager().store
    released = release_triggers(store, holder)
    holds = active_trigger_holds(store, datetime.now(timezone.utc))
    if any(hold.holder == holder for hold in holds):
        raise RuntimeError(
            f"trigger hold of {holder} was released but the store reads back "
            f"{_trigger_hold_documents(holds)}"
        )
    return {
        "status": "success",
        "holder": holder,
        "released": released,
        "holds": _trigger_hold_documents(holds),
    }


def _run_failed(result: Any) -> bool:
    """Whether a mode result reports failure — drives the exit code, which
    is the only success signal Argo sees for a workflow step.

    A top-level status never masks a failed requested result. Batch and cleanup
    modes also encode per-entry failure as a nested ``{"status": ...}`` dict,
    a ``{"failed": ...}`` dict, or a free-form ``"failed: ..."`` /
    ``"error: ..."`` string. Recurse so any failure shape at any depth fails
    the run.
    """
    if isinstance(result, str):
        marker = result.strip().lower()
        return marker.startswith("failed:") or marker.startswith("error:")
    if isinstance(result, (list, tuple)):
        return any(_run_failed(item) for item in result)
    if not isinstance(result, dict):
        return False
    if result.get("status") in ("failed", "error"):
        return True
    if result.get("failed"):
        return True
    return any(_run_failed(value) for value in result.values())


def main():
    parser = build_parser()
    args = parser.parse_args()
    with _outcome_on_failure(args.outcome_file):
        _run_mode(parser, args)


def _run_mode(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )

    from cogniverse_foundation.config.entrypoint_env import (
        resolve_library_env_defaults,
    )
    from cogniverse_foundation.telemetry.manager import configure_telemetry_endpoints
    from cogniverse_runtime.entrypoint_env import (
        configure_runtime_library_defaults,
    )

    runtime_env = resolve_library_env_defaults()
    schemas_dir = Path(os.environ.get("COGNIVERSE_SCHEMAS_DIR", "configs/schemas"))
    configure_runtime_library_defaults(runtime_env)
    telemetry_otlp_endpoint = runtime_env["telemetry_otlp_endpoint"]
    configure_telemetry_endpoints(
        otlp_endpoint=telemetry_otlp_endpoint,
        http_endpoint=runtime_env["telemetry_http_endpoint"],
    )
    embedder_url = args.embedder_url or runtime_env["semantic_embed_url"]

    if (
        args.mode
        not in (
            "cleanup",
            "egress-netpol",
            "monthly-reports",
            "pause-serving",
            "resume-serving",
            "serving-pause-check",
            "hold-quality-triggers",
            "release-quality-triggers",
        )
        and not args.tenant_id
    ):
        parser.error(f"--tenant-id is required for mode={args.mode!r}")
    if args.tenant_id:
        # One canonical tenant everywhere — span projects and artifacts are
        # keyed by the canonical form, so the compile must read the same
        # project the runtime writes.
        from cogniverse_core.common.tenant_utils import canonical_tenant_id

        args.tenant_id = canonical_tenant_id(args.tenant_id)

    if args.stage != "train" and args.mode not in STAGE_MODES[args.stage]:
        parser.error(
            f"--stage {args.stage} runs for modes {sorted(STAGE_MODES[args.stage])}, "
            f"not {args.mode!r}"
        )
    if args.mode in LABELED_MODES and args.stage != "eval" and not args.run:
        parser.error(f"--run is required for mode={args.mode!r}")

    from cogniverse_runtime.optimization_options import parse_run_options

    try:
        run_options = parse_run_options(args.mode, args.options)
    except ValueError as exc:
        parser.error(f"--options: {exc}")

    presence = None
    # Keep stdout reserved for the final document.
    with _redirect_stdout_to_stderr():
        if args.mode == "cleanup":
            log_dir = os.environ.get("LOG_DIR")
            temp_dir = os.environ.get("TEMP_DIR")
            log_retention_days = int(os.environ.get("LOG_RETENTION_DAYS", "7"))
            memory_retention_days = int(os.environ.get("MEMORY_RETENTION_DAYS", "30"))
            temp_retention_days = float(os.environ.get("TEMP_RETENTION_DAYS", "1"))
            config_keep_versions = int(os.environ.get("CONFIG_KEEP_VERSIONS", "10"))
            deleted_tenant_retention_days = float(
                os.environ.get("DELETED_TENANT_RETENTION_DAYS", "7")
            )
            result = asyncio.run(
                run_cleanup(
                    args.tenant_id,
                    args.log_retention_days
                    if args.log_retention_days is not None
                    else log_retention_days,
                    args.memory_retention_days
                    if args.memory_retention_days is not None
                    else memory_retention_days,
                    log_dir=log_dir,
                    temp_dir=temp_dir,
                    temp_retention_days=temp_retention_days,
                    schemas_dir=schemas_dir,
                    config_keep_versions=config_keep_versions,
                    deleted_tenant_retention_days=deleted_tenant_retention_days,
                )
            )
        elif args.mode == "monthly-reports":
            result = asyncio.run(
                run_monthly_reports(
                    output_dir=args.reports_output_dir,
                    lookback_hours=args.lookback_hours,
                    telemetry_otlp_endpoint=telemetry_otlp_endpoint,
                    schemas_dir=schemas_dir,
                )
            )
        elif args.mode == "triggered":
            if not args.agents or not args.trigger_dataset:
                parser.error(
                    "--agents and --trigger-dataset are required for triggered mode"
                )
            agents = [a.strip() for a in args.agents.split(",")]
            if args.stage == "eval":
                result = asyncio.run(
                    run_triggered_evaluation(
                        tenant_id=args.tenant_id,
                        trigger_dataset=args.trigger_dataset,
                    )
                )
            else:
                result = asyncio.run(
                    run_triggered_optimization(
                        tenant_id=args.tenant_id,
                        agents=agents,
                        trigger_dataset=args.trigger_dataset,
                        telemetry_otlp_endpoint=telemetry_otlp_endpoint,
                        schemas_dir=schemas_dir,
                    )
                )
        elif args.mode == "simba":
            result = asyncio.run(
                run_simba_optimization(
                    tenant_id=args.tenant_id,
                    lookback_hours=args.lookback_hours,
                    telemetry_otlp_endpoint=telemetry_otlp_endpoint,
                    embedder_url=embedder_url,
                )
            )
        elif args.mode == "workflow":
            result = asyncio.run(
                run_workflow_learning(
                    tenant_id=args.tenant_id,
                    lookback_hours=args.lookback_hours,
                    telemetry_otlp_endpoint=telemetry_otlp_endpoint,
                    max_batches=run_options.max_iterations,
                    schemas_dir=schemas_dir,
                )
            )
        elif args.mode in ("routing", "unified") and args.stage == "labels":
            result = asyncio.run(
                run_profile_labels(
                    tenant_id=args.tenant_id,
                    run=args.run,
                    telemetry_otlp_endpoint=telemetry_otlp_endpoint,
                    ground_truth_dataset=(
                        run_options.dataset_name if run_options is not None else None
                    ),
                    schemas_dir=schemas_dir,
                )
            )
        elif args.mode in ("routing", "unified"):
            result = asyncio.run(
                run_module_optimization(
                    module=args.mode,
                    tenant_id=args.tenant_id,
                    run=args.run,
                    lookback_hours=args.lookback_hours,
                    options=run_options,
                    telemetry_otlp_endpoint=telemetry_otlp_endpoint,
                    embedder_url=embedder_url,
                    schemas_dir=schemas_dir,
                )
            )
        elif args.mode == "router-adapter":
            result = asyncio.run(
                run_router_adapter_training(
                    tenant_id=args.tenant_id,
                    adapter_storage_uri=_required_env(
                        "COGNIVERSE_ADAPTER_STORAGE_URI", args.mode
                    ),
                    adapter_cache_dir=_required_env(
                        "COGNIVERSE_ADAPTER_CACHE", args.mode
                    ),
                    open_corpus_uri=_required_env(
                        "COGNIVERSE_OPEN_CORPUS_URI", args.mode
                    ),
                    device=_required_env("COGNIVERSE_TRAINER_DEVICE", args.mode),
                    base_model=_pinned_router_base_model(),
                    schemas_dir=schemas_dir,
                    options=run_options,
                    telemetry_otlp_endpoint=telemetry_otlp_endpoint,
                )
            )
        elif args.mode == "gateway-thresholds":
            result = asyncio.run(
                run_gateway_thresholds_optimization(
                    tenant_id=args.tenant_id,
                    lookback_hours=args.lookback_hours,
                    telemetry_otlp_endpoint=telemetry_otlp_endpoint,
                )
            )
        elif args.mode == "online-routing-eval":
            result = asyncio.run(
                run_online_routing_evaluation(
                    tenant_id=args.tenant_id,
                    lookback_hours=args.lookback_hours,
                    telemetry_otlp_endpoint=telemetry_otlp_endpoint,
                )
            )
        elif args.mode == "llm-annotate":
            result = asyncio.run(
                run_llm_annotation(
                    tenant_id=args.tenant_id,
                    lookback_hours=args.lookback_hours,
                    telemetry_otlp_endpoint=telemetry_otlp_endpoint,
                )
            )
        elif args.mode == "online-eval":
            result = asyncio.run(
                run_online_evaluation(
                    tenant_id=args.tenant_id,
                    lookback_hours=args.lookback_hours,
                    telemetry_otlp_endpoint=telemetry_otlp_endpoint,
                )
            )
        elif args.mode == "profile-ground-truth-check":
            from cogniverse_agents.optimizer.profile_selection_ground_truth import (
                ProfileSelectionGroundTruthError,
            )

            try:
                presence = asyncio.run(
                    check_profile_selection_ground_truth(
                        tenant_id=args.tenant_id,
                        telemetry_otlp_endpoint=telemetry_otlp_endpoint,
                    )
                )
            except ProfileSelectionGroundTruthError as exc:
                print(
                    json.dumps(exc.to_result(), indent=2, default=str),
                    file=sys.stderr,
                )
                sys.exit(1)
            result = None
        elif args.mode == "profile" and args.stage == "labels":
            result = asyncio.run(
                run_profile_labels(
                    tenant_id=args.tenant_id,
                    run=args.run,
                    telemetry_otlp_endpoint=telemetry_otlp_endpoint,
                    schemas_dir=schemas_dir,
                )
            )
        elif args.mode == "profile":
            result = asyncio.run(
                run_profile_optimization(
                    tenant_id=args.tenant_id,
                    run=args.run,
                    lookback_hours=args.lookback_hours,
                    telemetry_otlp_endpoint=telemetry_otlp_endpoint,
                    embedder_url=embedder_url,
                )
            )
        elif args.mode == "entity-extraction":
            result = asyncio.run(
                run_entity_extraction_optimization(
                    tenant_id=args.tenant_id,
                    lookback_hours=args.lookback_hours,
                    telemetry_otlp_endpoint=telemetry_otlp_endpoint,
                    embedder_url=embedder_url,
                )
            )
        elif args.mode == "rollback":
            if not args.agent or (
                args.prompts_version is None and args.demos_version is None
            ):
                parser.error(
                    "--agent is required for rollback mode, plus at least one of "
                    "--prompts-version or --demos-version"
                )
            result = asyncio.run(
                run_rollback(
                    tenant_id=args.tenant_id,
                    agent_type=args.agent,
                    prompts_version=args.prompts_version,
                    demos_version=args.demos_version,
                )
            )
        elif args.mode == "egress-netpol":
            if not args.output_dir:
                parser.error("--output-dir is required for egress-netpol mode")
            if not args.service_map:
                parser.error(
                    "at least one --service-map is required for egress-netpol mode"
                )
            # Parse `name=ns/svc:port` pairs into a dict.
            sm: Dict[str, str] = {}
            for pair in args.service_map:
                if "=" not in pair:
                    parser.error(f"--service-map {pair!r} missing '=' separator")
                k, v = pair.split("=", 1)
                sm[k.strip()] = v.strip()
            unified_selectors: Optional[Dict[str, str]] = None
            if args.unified_pod_selector:
                unified_selectors = {}
                for pair in args.unified_pod_selector:
                    if "=" not in pair:
                        parser.error(
                            f"--unified-pod-selector {pair!r} missing '=' separator"
                        )
                    k, v = pair.split("=", 1)
                    unified_selectors[k.strip()] = v.strip()
            result = run_egress_netpol(
                policy_dir=args.policy_dir,
                output_dir=args.output_dir,
                service_map=sm,
                namespace=args.netpol_namespace,
                pod_app_label=args.netpol_app_label,
                helm_conditional=args.helm_conditional,
                unified_pod_selector=unified_selectors,
            )
        elif args.mode == "ab-compare":
            if not args.queries_dataset:
                parser.error("--queries-dataset is required for ab-compare mode")
            result = asyncio.run(
                run_ab_compare(
                    tenant_id=args.tenant_id,
                    queries_dataset=args.queries_dataset,
                    judge_substring=args.judge_substring,
                    rlm_max_iterations=args.rlm_max_iterations,
                    rlm_max_llm_calls=args.rlm_max_llm_calls,
                    telemetry_otlp_endpoint=telemetry_otlp_endpoint,
                )
            )
        elif args.mode == "synthetic":
            from cogniverse_synthetic.registry import (
                APPROVED_TRAINING_AGENT_BY_OPTIMIZER,
            )

            optimizer_types = list(APPROVED_TRAINING_AGENT_BY_OPTIMIZER)
            if args.agents:
                optimizer_types = [a.strip() for a in args.agents.split(",")]
            result = asyncio.run(
                run_synthetic_generation(
                    tenant_id=args.tenant_id,
                    optimizer_types=optimizer_types,
                    options=run_options,
                    telemetry_otlp_endpoint=telemetry_otlp_endpoint,
                    schemas_dir=schemas_dir,
                )
            )
        elif args.mode == "pause-serving":
            result = run_pause_serving(args.run, args.services.split(","))
        elif args.mode == "resume-serving":
            result = run_resume_serving()
        elif args.mode == "serving-pause-check":
            presence = run_serving_pause_check()
        elif args.mode == "hold-quality-triggers":
            result = run_hold_quality_triggers(args.holder, args.hold_seconds)
        elif args.mode == "release-quality-triggers":
            result = run_release_quality_triggers(args.holder)
        else:
            raise ValueError(f"Unknown mode: {args.mode}")

    if args.mode in ("profile-ground-truth-check", "serving-pause-check"):
        # Argo captures a step's stdout as ``outputs.result``, which a
        # workflow's ``when`` compares; the token is the whole document.
        print(presence)
        sys.exit(0)

    document = json.dumps(result, indent=2, default=str)
    _write_outcome(args.outcome_file, document)
    print(document)
    sys.exit(1 if _run_failed(result) else 0)


if __name__ == "__main__":
    try:
        main()
    except ValueError as exc:
        # Configuration errors (e.g. BACKEND_URL unset) exit with a clean
        # one-line message instead of a traceback.
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)
