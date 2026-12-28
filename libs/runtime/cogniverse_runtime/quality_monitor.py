"""
Continuous quality monitor for all agents.

Runs dual evaluation strategy:
1. Golden set evaluation — fixed queries scored with MRR/nDCG/P@5
2. Live traffic evaluation — sampled spans scored with LLM judge

Results stored as Phoenix datasets per tenant. When quality degrades,
packages a trigger dataset and submits an Argo optimization workflow.

Alongside both, it counts the tenant's gateway requests that ran on a
fallback and warns when their share reaches the configured threshold
(``check_degraded_searches``).
"""

import asyncio
import json
import logging
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from enum import Enum
from numbers import Real
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple

import httpx
import numpy as np
import pandas as pd

from cogniverse_agents.routing.config import DegradedSearchConfig
from cogniverse_evaluation.evaluators.agent_evaluators import (
    AGENT_EVALUATORS,
    get_agent_evaluator,
)
from cogniverse_evaluation.metrics.custom import calculate_metrics_suite
from cogniverse_foundation.common.argo_client import build_argo_async_client
from cogniverse_foundation.common.tenant_utils import (
    canonical_tenant_id,
    sanitize_k8s_label_value,
)
from cogniverse_foundation.config.bootstrap import (
    OPTIMIZATION_WORKFLOW_TEMPLATE_ENV,
)
from cogniverse_foundation.telemetry.providers.base import DatasetNotFoundError
from cogniverse_foundation.telemetry.span_contract import (
    DEGRADED_ATTRIBUTE,
    DEGRADED_REASONS_ATTRIBUTE,
    GATEWAY_REQUEST_SPAN_NAME,
)
from cogniverse_runtime.quality_trigger_hold import active_trigger_holds
from cogniverse_sdk.document import result_source_title_key
from cogniverse_sdk.interfaces.config_store import ConfigStore

logger = logging.getLogger(__name__)

# Golden searches in flight at once. Each search ranks within the profile's
# own time budget; with every row in flight the ranking queues past it and
# the search answers 504, so the run fails its rows.
GOLDEN_SEARCHES_IN_FLIGHT = 4


def _normalize_expected(value: Any) -> List[str]:
    """Normalize a golden query's ``expected_videos`` to a list of ids.

    Golden files carry it as a list, but the exported/round-tripped shape is a
    comma-joined string; scoring that as a raw string turns IR membership into
    substring matching. Always return a clean list of non-empty ids.
    """
    if isinstance(value, str):
        return [v.strip() for v in value.split(",") if v.strip()]
    if isinstance(value, (list, tuple, set)):
        return [str(v).strip() for v in value if str(v).strip()]
    return []


class AgentType(str, Enum):
    SEARCH = "search"
    SUMMARY = "summary"
    REPORT = "report"
    GATEWAY = "gateway"
    ROUTING = "routing"
    QUERY_ENHANCEMENT = "query_enhancement"
    ENTITY_EXTRACTION = "entity_extraction"
    PROFILE_SELECTION = "profile_selection"
    CITED_ANSWER = "cited_answer"
    ANSWER_ADDITION = "answer_addition"


class Verdict(int, Enum):
    SKIP = 0
    OPTIMIZE = 1
    FULL = 2


# The first four use the AgentBase.process_span() convention
# (f"{ClassName}.process"); the rest score the richer cogniverse.* domain
# spans their agents emit. The registry is the single source of truth.
SPAN_NAME_BY_AGENT = {
    agent_type: AGENT_EVALUATORS[agent_type.value].span_name for agent_type in AgentType
}


@dataclass
class AgentEvalResult:
    """Evaluation result for a single agent."""

    agent: AgentType
    score: float
    baseline_score: Optional[float]
    degradation_pct: float
    sample_count: int
    low_scoring_examples: List[Dict[str, Any]] = field(default_factory=list)
    high_scoring_examples: List[Dict[str, Any]] = field(default_factory=list)
    metrics: Dict[str, float] = field(default_factory=dict)
    # Operational health over the sampled window; None when the spans carry no
    # latency/status (so the ceiling checks are skipped rather than firing on 0).
    error_rate: Optional[float] = None
    latency_p95_ms: Optional[float] = None
    # One entry per sampled span whose judge call failed:
    # ``{"span_id", "error_type", "error"}``. A failed span carries no score.
    judge_failures: List[Dict[str, str]] = field(default_factory=list)


@dataclass
class GoldenEvalResult:
    """Result of golden set evaluation."""

    timestamp: datetime
    tenant_id: str
    mean_mrr: float
    mean_ndcg: float
    mean_precision_at_5: float
    query_count: int
    per_query_scores: List[Dict[str, Any]] = field(default_factory=list)
    low_scoring_queries: List[Dict[str, Any]] = field(default_factory=list)
    high_scoring_queries: List[Dict[str, Any]] = field(default_factory=list)
    # Prior baseline MRR captured before this result is stored, so a drop is
    # measured current-vs-previous, not against the value this run just wrote.
    baseline_mrr: Optional[float] = None
    baseline_ndcg: Optional[float] = None
    # Queries whose /search call failed this run. A partial run is persisted
    # for the record but never used as a comparison baseline — its means are
    # biased toward whichever queries happened to survive.
    failed_query_count: int = 0
    failed_queries: List[str] = field(default_factory=list)
    # Set name -> {"mrr", "ndcg", "precision@5", "query_count"} over that
    # set's scored rows; baseline_per_set is the prior complete run's.
    per_set: Dict[str, Dict[str, float]] = field(default_factory=dict)
    baseline_per_set: Dict[str, Dict[str, float]] = field(default_factory=dict)


@dataclass
class LiveEvalResult:
    """Result of live traffic evaluation across all agents. ``failed`` names
    each agent whose spans could not be scored, with the error; such an
    agent has no entry in ``agent_results``."""

    timestamp: datetime
    tenant_id: str
    agent_results: Dict[AgentType, AgentEvalResult] = field(default_factory=dict)
    failed: Dict[AgentType, str] = field(default_factory=dict)


@dataclass
class OptimizationTrigger:
    """Payload for the optimization workflow."""

    timestamp: datetime
    tenant_id: str
    agents_to_optimize: List[AgentType]
    golden_eval: Optional[GoldenEvalResult]
    live_eval: Optional[LiveEvalResult]
    low_scoring_examples: Dict[AgentType, List[Dict[str, Any]]]
    high_scoring_examples: Dict[AgentType, List[Dict[str, Any]]]
    misrouted_queries: List[Dict[str, Any]]


@dataclass
class QualityThresholds:
    """Thresholds for triggering optimization per agent."""

    golden_mrr_drop_pct: float = 0.10
    golden_ndcg_drop_pct: float = 0.10
    live_score_floor: float = 0.5
    error_rate_ceiling: float = 0.05
    latency_p95_ceiling_ms: float = 1000.0
    min_samples_for_verdict: int = 10
    # Share of written answers, and of additions to one, the citation check
    # must accept.
    cited_answer_accept_floor: float = 0.95

    def live_floor(self, agent: AgentType) -> float:
        """The live score below which ``agent`` is optimized."""
        if agent in (AgentType.CITED_ANSWER, AgentType.ANSWER_ADDITION):
            return self.cited_answer_accept_floor
        return self.live_score_floor


# The parameter set the chart's optimization WorkflowTemplate declares. Its
# entrypoint binds every one of them, so a submitted Workflow supplies all
# five or Argo rejects it at admission.
OPTIMIZATION_WORKFLOW_PARAMETER_NAMES = (
    "mode",
    "tenant-id",
    "lookback-hours",
    "agents",
    "trigger-dataset",
)


async def submit_argo_optimization_workflow(
    http_client,
    argo_api_url: str,
    argo_namespace: str,
    tenant_id: str,
    name_prefix: str,
    trigger_label: str,
    workflow_template: str,
    mode: str,
    lookback_hours: str,
    agents: str = "",
    trigger_dataset: str = "",
) -> bool:
    """Submit one optimization workflow to Argo.

    Shared by the quality-drop trigger and the annotation-feedback trigger.
    The Workflow carries a ``workflowTemplateRef`` and its arguments and
    nothing else: the container spec, the Vespa/Phoenix/inference/LLM env, the
    cpu+memory requests and limits, the config mount and the per-tenant
    ``optimize-<tenant>`` mutex all come from ``workflow_template``, the same
    WorkflowTemplate ``POST /admin/tenant/{id}/optimize`` references.

    Returns True when Argo accepted it.

    When ``http_client`` is None a dedicated client is created with TLS
    verification disabled: argo-server runs secure mode with a self-signed
    in-cluster certificate by default, so a default-verifying client (and a
    plain-HTTP request — the server disconnects it) can never submit.
    """
    if not workflow_template:
        raise ValueError(
            "No optimization WorkflowTemplate configured "
            f"({OPTIMIZATION_WORKFLOW_TEMPLATE_ENV} is unset). A Workflow "
            "submitted without one spawns a pod with no per-tenant mutex, no "
            "cpu/memory requests or limits and none of the backend, inference "
            "or LLM endpoints, and Argo would report it as accepted."
        )
    owns_client = http_client is None
    if owns_client:
        http_client = build_argo_async_client(30.0)
    values = (mode, tenant_id, lookback_hours, agents, trigger_dataset)
    workflow_manifest = {
        "apiVersion": "argoproj.io/v1alpha1",
        "kind": "Workflow",
        "metadata": {
            "generateName": f"{name_prefix}-",
            "namespace": argo_namespace,
            "labels": {
                "app": "cogniverse",
                "trigger": trigger_label,
                # Label values reject ':' — the canonical tenant form must
                # be sanitized here; parameters keep the exact value.
                "tenant": sanitize_k8s_label_value(tenant_id),
            },
        },
        "spec": {
            "workflowTemplateRef": {"name": workflow_template},
            "arguments": {
                "parameters": [
                    {"name": name, "value": value}
                    for name, value in zip(
                        OPTIMIZATION_WORKFLOW_PARAMETER_NAMES, values, strict=True
                    )
                ]
            },
        },
    }

    try:
        response = await http_client.post(
            f"{argo_api_url}/api/v1/workflows/{argo_namespace}",
            json={"workflow": workflow_manifest},
        )
        if response.status_code in (200, 201):
            workflow_name = response.json().get("metadata", {}).get("name", "")
            logger.info(f"Submitted optimization workflow: {workflow_name}")
            return True
        logger.error(
            f"Argo submit failed ({response.status_code}): {response.text[:500]}"
        )
        return False
    except Exception as e:
        logger.error(f"Failed to submit Argo workflow: {e}")
        return False
    finally:
        if owns_client:
            await http_client.aclose()


class GatewayRequestsUnreadable(RuntimeError):
    """The tenant's gateway requests of a window could not be read, so
    whether its searches ran degraded is not known."""

    def __init__(
        self,
        tenant_id: str,
        window_start: datetime,
        window_end: datetime,
        cause: BaseException,
    ):
        super().__init__(
            f"Could not read the gateway requests of tenant {tenant_id} between "
            f"{window_start.isoformat()} and {window_end.isoformat()}: "
            f"{type(cause).__name__}: {cause}"
        )
        self.tenant_id = tenant_id
        self.window_start = window_start
        self.window_end = window_end


class DegradedSearchWarningNotStored(RuntimeError):
    """A degraded-search warning was logged but could not be appended to the
    tenant's warning dataset."""

    def __init__(self, tenant_id: str, dataset: str, cause: BaseException):
        super().__init__(
            f"Could not append the degraded-search warning of tenant {tenant_id} "
            f"to dataset {dataset}: {type(cause).__name__}: {cause}"
        )
        self.tenant_id = tenant_id
        self.dataset = dataset


@dataclass(frozen=True)
class DegradedSearchWindow:
    """One tenant's gateway requests in one window and how many of them ran
    on a fallback. ``reasons`` pairs each fallback with the number of requests
    that ran on it, most first, then by name. ``warns`` when the window held
    at least ``min_requests`` and the degraded share reached
    ``share_threshold``."""

    tenant_id: str
    window_start: datetime
    window_end: datetime
    request_count: int
    degraded_count: int
    reasons: Tuple[Tuple[str, int], ...]
    share_threshold: float
    min_requests: int

    @property
    def degraded_share(self) -> float:
        if not self.request_count:
            return 0.0
        return self.degraded_count / self.request_count

    @property
    def warns(self) -> bool:
        return (
            self.request_count >= self.min_requests
            and self.degraded_share >= self.share_threshold
        )

    def payload(self) -> Dict[str, Any]:
        """The warning row the monitor stores for this window."""
        return {
            "tenant_id": self.tenant_id,
            "window_start": self.window_start.isoformat(),
            "window_end": self.window_end.isoformat(),
            "request_count": self.request_count,
            "degraded_count": self.degraded_count,
            "degraded_share": self.degraded_share,
            "share_threshold": self.share_threshold,
            "min_requests": self.min_requests,
            "reasons": [[reason, count] for reason, count in self.reasons],
        }


def degraded_search_dataset_name(tenant_id: str) -> str:
    """The dataset a tenant's degraded-search warnings are appended to."""
    return f"quality-degraded-search-{tenant_id}"


def request_degradations(frame: "pd.DataFrame") -> List[Tuple[str, ...]]:
    """The fallbacks of each gateway request span in ``frame``, empty for a
    request that ran on none. A span without a boolean ``degraded``, or
    flagged degraded without naming a reason, breaks the span contract and
    raises ``ValueError``."""
    flag_column = f"attributes.{DEGRADED_ATTRIBUTE}"
    reasons_column = f"attributes.{DEGRADED_REASONS_ATTRIBUTE}"
    if flag_column not in frame.columns:
        raise ValueError(
            f"{len(frame)} {GATEWAY_REQUEST_SPAN_NAME} spans carry no "
            f"{DEGRADED_ATTRIBUTE} attribute"
        )
    named = (
        list(frame[reasons_column])
        if reasons_column in frame.columns
        else [None] * len(frame)
    )
    degradations: List[Tuple[str, ...]] = []
    for position, (flag, reasons) in enumerate(zip(frame[flag_column], named)):
        if not isinstance(flag, (bool, np.bool_)):
            raise ValueError(
                f"{GATEWAY_REQUEST_SPAN_NAME} span {position} of the page has "
                f"{DEGRADED_ATTRIBUTE}={flag!r}, not a boolean"
            )
        if not flag:
            degradations.append(())
            continue
        if not isinstance(reasons, (list, tuple, np.ndarray)) or not len(reasons):
            raise ValueError(
                f"{GATEWAY_REQUEST_SPAN_NAME} span {position} of the page is "
                f"degraded with {DEGRADED_REASONS_ATTRIBUTE}={reasons!r}"
            )
        degradations.append(tuple(str(reason) for reason in reasons))
    return degradations


def golden_search_profiles(tenant_config: Any) -> Dict[str, str]:
    """Modality -> the tenant's selected default profile (the resolver
    upload, search and the dispatcher share), for every golden-set modality
    the tenant selected one for."""
    from cogniverse_agents.optimizer.golden_set_ground_truth import (
        GOLDEN_SET_MODALITIES,
    )
    from cogniverse_foundation.config.utils import resolve_default_profile

    profiles = {
        modality: resolve_default_profile(tenant_config, modality)
        for modality in sorted(GOLDEN_SET_MODALITIES)
    }
    return {modality: name for modality, name in profiles.items() if name}


class SearchProfileNotSelectedError(RuntimeError):
    """The tenant selected no default profile for a modality its golden set
    is searched on."""

    def to_result(self) -> Dict[str, Any]:
        return {
            "status": "skipped",
            "reason": "search_profile_missing",
            "retryable": False,
            "error": str(self),
        }


class QualityMonitor:
    """
    Continuous quality monitor for all agents.

    ``search_profiles`` maps each modality to the tenant's selected default
    profile for it; a golden row is searched on its modality's profile, and a
    golden set naming a modality with no profile is skipped.
    ``trigger_hold_store`` is the config store the scheduled loop reads
    trigger holds from before it submits (``quality_trigger_hold``).
    ``answer_teacher`` builds the tenant's teacher LM; with it, a sample of
    the written answers is also compared with the teacher's reply to the
    same request (``_compare_with_teacher``).
    ``degraded_search`` sets the window, share threshold and request floor of
    the degraded-search warning (``check_degraded_searches``).

    Composes existing evaluation infrastructure:
    - SpanEvaluator for pulling/evaluating search spans
    - GoldenDatasetEvaluator for scoring against golden set
    - LLMJudgeCore for live traffic relevance scoring
    - the telemetry provider's datasets store for baseline and trigger storage

    Derives operational health (error rate, p95 latency) directly from the
    sampled span frame via ``_operational_health``.

    Does NOT reimplement any of these — orchestrates them on schedule.
    """

    def __init__(
        self,
        tenant_id: str,
        runtime_url: str,
        phoenix_http_endpoint: str,
        llm_base_url: str,
        llm_model: str,
        golden_dataset_path: str,
        argo_api_url: Optional[str] = None,
        argo_namespace: str = "cogniverse",
        golden_eval_interval_seconds: int = 7200,
        live_eval_interval_seconds: int = 14400,
        live_sample_count: int = 20,
        thresholds: Optional[QualityThresholds] = None,
        telemetry_provider=None,
        search_profiles: Optional[Mapping[str, str]] = None,
        workflow_template: Optional[str] = None,
        trigger_hold_store: Optional[ConfigStore] = None,
        answer_teacher: Optional[Callable[[], Any]] = None,
        degraded_search: Optional[DegradedSearchConfig] = None,
    ):
        # Canonical org:tenant form — span writers canonicalize at the request
        # boundary, so every project/dataset name derived here must match.
        self.tenant_id = canonical_tenant_id(tenant_id)
        self.trigger_hold_store = trigger_hold_store
        self.runtime_url = runtime_url.rstrip("/")
        self.phoenix_http_endpoint = phoenix_http_endpoint.rstrip("/")
        self.llm_base_url = llm_base_url
        self.llm_model = llm_model
        self.golden_dataset_path = golden_dataset_path
        self.argo_api_url = argo_api_url
        self.argo_namespace = argo_namespace
        self.golden_eval_interval = golden_eval_interval_seconds
        self.live_eval_interval = live_eval_interval_seconds
        self.live_sample_count = live_sample_count
        self.thresholds = thresholds or QualityThresholds()
        self.search_profiles = dict(search_profiles or {})
        self.workflow_template = workflow_template
        self.answer_teacher = answer_teacher
        self.degraded_search = degraded_search or DegradedSearchConfig()
        self._telemetry_provider = telemetry_provider
        self._training_decision_model = None
        self._artifact_manager = None

        self._golden_queries: List[Dict[str, Any]] = []
        self._dataset_store = None
        self._llm_judge = None
        self._http_client = None
        self._argo_client = None

    def _get_telemetry_provider(self):
        """Return the telemetry provider used for datasets and span access."""
        if self._telemetry_provider is None:
            from cogniverse_foundation.telemetry.manager import get_telemetry_manager

            self._telemetry_provider = get_telemetry_manager().get_provider(
                tenant_id=self.tenant_id
            )
        return self._telemetry_provider

    def _get_artifact_manager(self):
        """Lazy-load the tenant-scoped artifact manager."""
        if self._artifact_manager is None:
            from cogniverse_agents.optimizer.artifact_manager import ArtifactManager

            self._artifact_manager = ArtifactManager(
                telemetry_provider=self._get_telemetry_provider(),
                tenant_id=self.tenant_id,
            )
        return self._artifact_manager

    def _get_dataset_store(self):
        """Return the telemetry provider's dataset store."""
        if self._dataset_store is None:
            self._dataset_store = self._get_telemetry_provider().datasets
        return self._dataset_store

    def _get_llm_judge(self):
        """Lazy-load LLM judge."""
        if self._llm_judge is None:
            from cogniverse_evaluation.evaluators.llm_judge import LLMJudgeCore

            self._llm_judge = LLMJudgeCore(
                model_name=self.llm_model,
                base_url=self.llm_base_url,
            )
        return self._llm_judge

    def _get_http_client(self) -> httpx.AsyncClient:
        """Lazy-load async HTTP client."""
        if self._http_client is None:
            self._http_client = httpx.AsyncClient(timeout=30.0)
        return self._http_client

    async def _load_golden_queries_async(self) -> List[Dict[str, Any]]:
        """Load golden evaluation queries from the tenant's artifact blob."""
        if self._golden_queries:
            return self._golden_queries

        from cogniverse_agents.optimizer.golden_set_ground_truth import (
            load_golden_set_ground_truth_rows,
        )

        self._golden_queries = await load_golden_set_ground_truth_rows(
            self._get_artifact_manager()
        )
        logger.info(f"Loaded {len(self._golden_queries)} golden queries")
        return self._golden_queries

    def _load_golden_queries(self) -> List[Dict[str, Any]]:
        """Sync wrapper for callers outside the event loop."""
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(self._load_golden_queries_async())
        raise RuntimeError(
            "_load_golden_queries() is async on a running event loop; "
            "await _load_golden_queries_async() instead"
        )

    async def force_optimization_cycle(self) -> Dict[str, Any]:
        """Run one full eval + trigger + submit cycle, regardless of thresholds.

        Scheduled distillation path independent of the quality-drop threshold
        check. Argo CronWorkflows call this via ``quality_monitor_cli --once``
        so the system keeps learning from live traces during stable periods,
        when the continuous ``run()`` loop (which only triggers on
        degradation) would never fire.

        Returns a dict with the cycle outcome so cron jobs can log/alert.
        """
        golden_result: Optional[GoldenEvalResult] = None
        live_result: Optional[LiveEvalResult] = None

        from cogniverse_agents.optimizer.golden_set_ground_truth import (
            GoldenSetGroundTruthMissingError,
        )

        try:
            golden_result = await self.evaluate_golden_set()
            logger.info(
                f"Forced golden eval: MRR={golden_result.mean_mrr:.3f}, "
                f"nDCG={golden_result.mean_ndcg:.3f}"
            )
        except (GoldenSetGroundTruthMissingError, SearchProfileNotSelectedError) as exc:
            logger.warning(f"Forced golden eval missing: {exc}")
            return exc.to_result()

        try:
            live_result = await self.evaluate_live_traffic()
        except Exception as e:
            logger.warning(f"Forced live eval failed: {e}")

        if not golden_result and not live_result:
            logger.warning(
                "Force cycle: no eval data available — skipping trigger build"
            )
            return {"status": "no_data", "submitted_to_argo": False}

        # Build a trigger covering ALL agents, not just those with verdicts.
        all_agents = list(AgentType)
        trigger = self._build_trigger(all_agents, golden_result, live_result)
        dataset_name = await self._store_trigger_dataset(trigger)

        if dataset_name is None:
            return {
                "status": "no_trigger_examples",
                "agents_triggered": [a.value for a in all_agents],
                "submitted_to_argo": False,
            }

        submitted = False
        if self.argo_api_url:
            try:
                submitted = bool(
                    await self.submit_optimization(
                        trigger, trigger_dataset=dataset_name
                    )
                )
            except Exception as e:
                logger.error(f"Force cycle: Argo submission failed: {e}")

        return {
            "status": "ok" if (submitted or not self.argo_api_url) else "submit_failed",
            "agents_triggered": [a.value for a in all_agents],
            "submitted_to_argo": submitted,
        }

    async def run(self):
        """Main monitoring loop. Runs golden and live evals on different
        cadences, and checks for degraded searches once per window beside
        them (``_watch_degraded_searches``)."""
        logger.info(
            f"Quality monitor starting for tenant={self.tenant_id} "
            f"(golden every {self.golden_eval_interval}s, "
            f"live every {self.live_eval_interval}s, degraded searches every "
            f"{self.degraded_search.window_minutes}m)"
        )

        # loop.time() has an arbitrary epoch (often host boot); -inf marks
        # both evals due on the first iteration regardless of the clock value.
        last_golden = float("-inf")
        last_live = float("-inf")

        watch = asyncio.create_task(self._watch_degraded_searches())
        try:
            while True:
                now = asyncio.get_event_loop().time()
                last_golden, last_live = await self._run_scheduled_iteration(
                    now=now,
                    last_golden=last_golden,
                    last_live=last_live,
                )
                await asyncio.sleep(60)
        finally:
            watch.cancel()
            await asyncio.gather(watch, return_exceptions=True)

    async def _watch_degraded_searches(self) -> None:
        """Check the tenant's degraded searches once per window for as long
        as the monitor runs. A check that fails is logged at ERROR, never read
        as a window without degraded searches, and the next runs a window
        later."""
        interval_s = self.degraded_search.window_minutes * 60
        while True:
            try:
                await self.check_degraded_searches()
            except Exception as exc:
                logger.error(
                    "Degraded-search check failed for tenant %s; next check in "
                    "%ds: %s: %s",
                    self.tenant_id,
                    interval_s,
                    type(exc).__name__,
                    exc,
                )
            await asyncio.sleep(interval_s)

    async def check_degraded_searches(
        self, now: Optional[datetime] = None
    ) -> DegradedSearchWindow:
        """Count the tenant's gateway requests in the window ending at ``now``
        (the current time when omitted) and those that ran on a fallback.

        When the window warns (``DegradedSearchWindow.warns``) the warning is
        logged at ERROR with the counts and the top reasons, then appended to
        the tenant's ``quality-degraded-search-<tenant>`` dataset. Raises
        ``GatewayRequestsUnreadable`` when the spans cannot be read and
        ``DegradedSearchWarningNotStored`` when the warning cannot be stored.
        """
        window_end = now or datetime.now(timezone.utc)
        window_start = window_end - timedelta(
            minutes=self.degraded_search.window_minutes
        )
        degradations = await self._gateway_request_degradations(
            window_start, window_end
        )
        flagged = [reasons for reasons in degradations if reasons]
        counts = Counter(reason for reasons in flagged for reason in reasons)
        window = DegradedSearchWindow(
            tenant_id=self.tenant_id,
            window_start=window_start,
            window_end=window_end,
            request_count=len(degradations),
            degraded_count=len(flagged),
            reasons=tuple(sorted(counts.items(), key=lambda item: (-item[1], item[0]))),
            share_threshold=self.degraded_search.share_threshold,
            min_requests=self.degraded_search.min_requests,
        )
        if window.warns:
            await self._warn_degraded_searches(window)
        return window

    async def _gateway_request_degradations(
        self, window_start: datetime, window_end: datetime
    ) -> List[Tuple[str, ...]]:
        """The fallbacks of each of the tenant's gateway requests that
        started in the window, read from its tenant project."""
        from cogniverse_foundation.telemetry.manager import get_telemetry_manager

        project = get_telemetry_manager().config.get_project_name(self.tenant_id)
        degradations: List[Tuple[str, ...]] = []
        try:
            pages = self._get_telemetry_provider().traces.iter_spans(
                project=project,
                start_time=window_start,
                end_time=window_end,
                filters={"name": GATEWAY_REQUEST_SPAN_NAME},
            )
            frames = [frame async for frame in pages]
        except Exception as exc:
            raise GatewayRequestsUnreadable(
                self.tenant_id, window_start, window_end, exc
            ) from exc
        for frame in frames:
            degradations.extend(request_degradations(frame))
        return degradations

    async def _warn_degraded_searches(self, window: DegradedSearchWindow) -> None:
        """Log the warning at ERROR, then append it to the tenant's
        degraded-search dataset; a store failure raises
        ``DegradedSearchWarningNotStored``."""
        logger.error(
            "Degraded searches for tenant %s: %d of %d gateway requests (%.1f%%) "
            "between %s and %s ran on a fallback, at or above the %.1f%% "
            "threshold; top reasons: %s",
            window.tenant_id,
            window.degraded_count,
            window.request_count,
            100 * window.degraded_share,
            window.window_start.isoformat(),
            window.window_end.isoformat(),
            100 * window.share_threshold,
            ", ".join(f"{reason} ({count})" for reason, count in window.reasons[:3]),
        )
        dataset = degraded_search_dataset_name(window.tenant_id)
        try:
            await self._get_dataset_store().create_dataset(
                name=dataset,
                data=pd.DataFrame([{"payload": json.dumps(window.payload())}]),
                metadata={
                    "description": (
                        f"Degraded-search warnings for tenant {window.tenant_id}"
                    ),
                    "input_keys": ["payload"],
                    "output_keys": [],
                },
            )
        except Exception as exc:
            raise DegradedSearchWarningNotStored(
                window.tenant_id, dataset, exc
            ) from exc

    async def _run_scheduled_iteration(
        self, *, now: float, last_golden: float, last_live: float
    ) -> tuple[float, float]:
        """Run work due at ``now`` and return the updated attempt times."""
        from cogniverse_agents.optimizer.golden_set_ground_truth import (
            GoldenSetGroundTruthMissingError,
        )

        golden_result = None
        live_result = None

        if now - last_golden >= self.golden_eval_interval:
            try:
                golden_result = await self.evaluate_golden_set()
                logger.info(
                    f"Golden eval: MRR={golden_result.mean_mrr:.3f}, "
                    f"nDCG={golden_result.mean_ndcg:.3f}, "
                    f"P@5={golden_result.mean_precision_at_5:.3f}"
                )
            except (
                GoldenSetGroundTruthMissingError,
                SearchProfileNotSelectedError,
            ) as exc:
                logger.info("Golden eval skipped: %s", exc)
            last_golden = now

        if now - last_live >= self.live_eval_interval:
            try:
                live_result = await self.evaluate_live_traffic()
                last_live = now
                for agent, result in live_result.agent_results.items():
                    logger.info(
                        f"Live eval {agent.value}: score={result.score:.3f}, "
                        f"samples={result.sample_count}, "
                        f"judge_failures={len(result.judge_failures)}"
                    )
            except Exception as e:
                logger.error(f"Live eval failed: {e}")

        if golden_result or live_result:
            verdicts = self.check_thresholds(golden_result, live_result)
            agents_to_optimize = [
                agent for agent, verdict in verdicts.items() if verdict != Verdict.SKIP
            ]

            if agents_to_optimize:
                try:
                    await self._trigger_optimization(
                        agents_to_optimize, golden_result, live_result
                    )
                except Exception as e:
                    logger.error(
                        f"Optimization trigger cycle failed: {e}; retrying next cycle"
                    )

        return last_golden, last_live

    def _active_trigger_holds(self):
        if self.trigger_hold_store is None:
            raise RuntimeError(
                f"the quality monitor for {self.tenant_id} has no config store "
                "to read trigger holds from"
            )
        return active_trigger_holds(self.trigger_hold_store, datetime.now(timezone.utc))

    async def _trigger_optimization(
        self,
        agents_to_optimize: List[AgentType],
        golden_result: Optional[GoldenEvalResult],
        live_result: Optional[LiveEvalResult],
    ) -> None:
        """Store the trigger dataset and submit its run, unless a trigger hold
        stands (``quality_trigger_hold``). The run is submitted only when it
        compiles one of ``agents_to_optimize`` or distils strategies its
        serving agent reads (``served_by_triggered_run``); the dataset is
        stored either way."""
        from cogniverse_runtime.optimization_cli import served_by_triggered_run

        holds = await asyncio.to_thread(self._active_trigger_holds)
        if holds:
            logger.warning(
                "Optimization needed for %s but triggers are held by %s; "
                "not submitting this cycle",
                [agent.value for agent in agents_to_optimize],
                ", ".join(f"{h.holder} until {h.until.isoformat()}" for h in holds),
            )
            return
        trigger = self._build_trigger(agents_to_optimize, golden_result, live_result)
        dataset_name = await self._store_trigger_dataset(trigger)

        if dataset_name is None:
            logger.error(
                f"Optimization needed for {agents_to_optimize} "
                f"but no trigger examples were collected; "
                f"skipping submission this cycle"
            )
        elif not await asyncio.to_thread(
            lambda: any(
                served_by_triggered_run(agent.value) for agent in agents_to_optimize
            )
        ):
            logger.warning(
                "Optimization needed for %s but a triggered run neither compiles "
                "nor distils strategies for any of them; trigger dataset %s is "
                "stored and no run is submitted",
                [agent.value for agent in agents_to_optimize],
                dataset_name,
            )
        elif not self.argo_api_url:
            logger.warning(
                f"Optimization needed for {agents_to_optimize} "
                f"but no Argo API URL configured"
            )
        elif not await self.submit_optimization(trigger, trigger_dataset=dataset_name):
            logger.error(
                f"Optimization needed for {agents_to_optimize} "
                f"but Argo submission failed; retrying next cycle"
            )

    async def evaluate_golden_set(self) -> GoldenEvalResult:
        """Run golden queries against /search, score with IR metrics.

        Each row is searched on the tenant's profile for its ``modality`` and
        scored in its ``set``. A result matches an expected id when its
        ``source_title`` key (``result_source_title_key``) equals it. A query
        whose search fails or returns an untitled result counts as failed, and
        a run with failed queries never becomes a baseline.
        """
        queries = await self._load_golden_queries_async()
        unprofiled = sorted(
            {row["modality"] for row in queries} - set(self.search_profiles)
        )
        if unprofiled:
            raise SearchProfileNotSelectedError(
                f"tenant {self.tenant_id!r} has no default profile selected for "
                f"golden-set modalities {unprofiled}"
            )
        client = self._get_http_client()
        in_flight = asyncio.Semaphore(GOLDEN_SEARCHES_IN_FLIGHT)

        async def _score_query(query_data: Dict[str, Any]) -> Dict[str, Any]:
            query = query_data["query"]
            golden_set = query_data["set"]
            profile = self.search_profiles[query_data["modality"]]
            # expected_videos may be persisted comma-joined (the export shape);
            # split into ids so IR scoring does list membership, not substring
            # matching ("video" in "video1,video2").
            expected_videos = _normalize_expected(query_data.get("expected_videos", []))
            try:
                async with in_flight:
                    response = await client.post(
                        f"{self.runtime_url}/search/",
                        json={
                            "query": query,
                            "profile": profile,
                            "top_k": 10,
                            "tenant_id": self.tenant_id,
                        },
                    )

                if response.status_code != 200:
                    logger.warning(
                        f"Search failed for '{query}': {response.status_code}"
                    )
                    return {"query": query, "failed": True}

                results = response.json().get("results", [])
                # Golden sets name a source by its original filename stem; a
                # content-hash source_id never equals one, so match on the
                # stored source title. An untitled result fails the query.
                retrieved_ids = [result_source_title_key(r) for r in results]

                metrics = calculate_metrics_suite(
                    retrieved_ids, expected_videos, k_values=[1, 5, 10]
                )

                return {
                    "query": query,
                    "set": golden_set,
                    "profile": profile,
                    "expected_videos": expected_videos,
                    "retrieved_videos": retrieved_ids[:10],
                    **metrics,
                }
            except Exception as e:
                logger.warning(f"Error evaluating golden query '{query}': {e}")
                return {"query": query, "failed": True}

        # Queries are independent /search calls, run GOLDEN_SEARCHES_IN_FLIGHT
        # at a time. Classification below stays serial and in query order so
        # output is order-stable.
        entries = await asyncio.gather(*(_score_query(q) for q in queries))

        per_query_scores = []
        low_scoring = []
        high_scoring = []
        failed_queries = []
        for entry in entries:
            if entry.get("failed"):
                failed_queries.append(entry["query"])
                continue
            per_query_scores.append(entry)
            if entry["mrr"] < 0.3:
                low_scoring.append(entry)
            elif entry["mrr"] >= 0.8:
                high_scoring.append(entry)

        if failed_queries:
            logger.error(
                f"Golden eval: {len(failed_queries)}/{len(queries)} queries "
                f"failed: {failed_queries}; this run will not become a baseline"
            )

        if not per_query_scores:
            raise RuntimeError("No golden queries evaluated successfully")

        mean_mrr = sum(s["mrr"] for s in per_query_scores) / len(per_query_scores)
        mean_ndcg = sum(s["ndcg"] for s in per_query_scores) / len(per_query_scores)
        mean_p5 = sum(s["precision@5"] for s in per_query_scores) / len(
            per_query_scores
        )
        per_set: Dict[str, Dict[str, float]] = {}
        for name in dict.fromkeys(s["set"] for s in per_query_scores):
            rows = [s for s in per_query_scores if s["set"] == name]
            per_set[name] = {
                "mrr": sum(s["mrr"] for s in rows) / len(rows),
                "ndcg": sum(s["ndcg"] for s in rows) / len(rows),
                "precision@5": sum(s["precision@5"] for s in rows) / len(rows),
                "query_count": len(rows),
            }

        # Read the prior baseline BEFORE storing this run, so the drop check
        # compares against the previous baseline, not the value stored below.
        prior_baseline = await self._read_baseline_metric("mean_mrr")
        prior_baseline_ndcg = await self._read_baseline_metric("mean_ndcg")
        prior_baseline_sets = await self._read_baseline_sets()

        result = GoldenEvalResult(
            timestamp=datetime.now(timezone.utc),
            tenant_id=self.tenant_id,
            mean_mrr=mean_mrr,
            mean_ndcg=mean_ndcg,
            mean_precision_at_5=mean_p5,
            query_count=len(per_query_scores),
            per_query_scores=per_query_scores,
            low_scoring_queries=low_scoring,
            high_scoring_queries=high_scoring,
            baseline_mrr=prior_baseline,
            baseline_ndcg=prior_baseline_ndcg,
            failed_query_count=len(failed_queries),
            failed_queries=failed_queries,
            per_set=per_set,
            baseline_per_set=prior_baseline_sets,
        )

        await self._store_golden_eval_result(result)
        return result

    def _make_span_evaluator(self):
        """SpanEvaluator wired to THIS monitor's Phoenix endpoint — the
        default provider resolves to localhost, which is wrong everywhere
        but a dev laptop (silent context drop inside Argo workflow pods).

        The project is the tenant-only user-ops project: that is where every
        production agent emits request spans (telemetry_manager.span with no
        project_name). Reading any suffixed project scores zero live samples.
        """
        from cogniverse_evaluation.providers import get_evaluation_provider
        from cogniverse_evaluation.span_evaluator import SpanEvaluator
        from cogniverse_foundation.telemetry.manager import get_telemetry_manager

        project_name = get_telemetry_manager().config.get_project_name(self.tenant_id)
        return SpanEvaluator(
            tenant_id=self.tenant_id,
            project_name=project_name,
            provider=get_evaluation_provider(
                tenant_id=self.tenant_id,
                config={
                    "project_name": project_name,
                    "http_endpoint": self.phoenix_http_endpoint,
                },
            ),
        )

    async def evaluate_live_traffic(self) -> LiveEvalResult:
        """Sample recent spans per agent, score with LLM judge."""
        span_evaluator = self._make_span_evaluator()

        result = LiveEvalResult(
            timestamp=datetime.now(timezone.utc),
            tenant_id=self.tenant_id,
        )

        for agent_type in AgentType:
            span_name = SPAN_NAME_BY_AGENT[agent_type]
            # Outside the per-agent guard: a telemetry outage must fail the
            # whole cycle loudly, not read as "no traffic" for every agent.
            spans_df = await span_evaluator.get_recent_spans(
                hours=int(self.live_eval_interval / 3600) or 4,
                operation_name=span_name,
                limit=200,
                # Summary/report/gateway outputs are strings / routing
                # dicts, not search-result lists; keep them rather than
                # dropping every non-search span (which scored 0 samples
                # for 3 of the 4 agent types).
                require_search_shape=False,
            )

            if spans_df.empty:
                logger.debug(f"No spans found for {agent_type.value}")
                continue

            # Read the baseline OUTSIDE the per-agent guard: a telemetry
            # outage here affects every agent identically, so swallowing it
            # per-agent yields an empty "successful" cycle that skips
            # optimization. A genuine missing baseline maps to None.
            baseline_score = await self._get_agent_baseline(agent_type)

            # A score read from the recorded output costs no judge call, so
            # every span in the window is scored, unless each also costs a
            # teacher call.
            recorded = get_agent_evaluator(agent_type.value).recorded_score
            if recorded is not None and not self._compares_with_teacher(agent_type):
                sampled = spans_df
            else:
                sampled = spans_df.sample(n=min(self.live_sample_count, len(spans_df)))

            try:
                agent_result = await self._evaluate_agent_spans(
                    agent_type, sampled, baseline_score
                )
                result.agent_results[agent_type] = agent_result
            except Exception as e:
                result.failed[agent_type] = f"{type(e).__name__}: {e}"
                logger.error(f"Live eval failed for {agent_type.value}: {e}")

        await self._store_live_eval_result(result)
        return result

    async def _evaluate_agent_spans(
        self,
        agent_type: AgentType,
        spans_df: pd.DataFrame,
        baseline_score: Optional[float],
    ) -> AgentEvalResult:
        """Score sampled spans for a specific agent: with the LLM judge, or
        from each recorded output when the agent's registry entry names a
        ``recorded_score``.

        ``baseline_score`` is read by the caller (outside the per-agent guard)
        so a telemetry outage fails the whole cycle rather than being
        swallowed per agent.
        """
        from cogniverse_evaluation.evaluators.llm_judge import JudgeCallError

        scores = []
        low_scoring = []
        high_scoring = []
        judge_failures: List[Dict[str, str]] = []

        evaluator = get_agent_evaluator(agent_type.value)
        recorded = evaluator is not None and evaluator.recorded_score is not None
        judge = None if recorded else self._get_llm_judge()

        def _score_recorded(span) -> Optional[tuple]:
            outputs = span.get("outputs", {})
            try:
                result = evaluator.score_recorded_output(outputs.get("value"))
            except ValueError as e:
                logger.warning(
                    "Skipping %s span %s: %s",
                    agent_type.value,
                    span.get("span_id", ""),
                    e,
                )
                return None
            example = {
                "query": span.get("attributes", {}).get("query", ""),
                "agent": agent_type.value,
                "score": result.score,
                "explanation": result.explanation,
                "span_id": span.get("span_id", ""),
            }
            return result.score, example, outputs

        async def _score_span(span) -> Optional[tuple | Dict[str, str]]:
            attributes = span.get("attributes", {})
            outputs = span.get("outputs", {})
            query = attributes.get("query", "")

            # get_recent_spans(require_search_shape=False) exposes the raw span
            # output under "value": a results list (search), a string
            # (summary/report), or a domain dict (gateway/routing/enhancement/
            # extraction/profile). The registry entry knows its agent's shape.
            if evaluator is None:
                return None
            payload = evaluator.extract_judge_payload(attributes, outputs)
            prompt = evaluator.judge_prompt(query, payload)

            try:
                response = await judge._call_llm(
                    prompt=prompt,
                    system_prompt=(
                        "You are an evaluation judge. Score the quality of AI agent "
                        "outputs on a scale of 0-10. Always include 'Score: X/10' in "
                        "your response."
                    ),
                )
            except JudgeCallError as e:
                logger.warning(
                    "Judge call failed for %s span %s: %s",
                    agent_type.value,
                    span.get("span_id", ""),
                    e,
                )
                return {
                    "span_id": span.get("span_id", ""),
                    "error_type": type(e).__name__,
                    "error": str(e),
                }
            score, explanation = judge._extract_score_from_response(response)
            if score is None:
                # A reply with no parseable score — skip rather than fold a
                # fabricated neutral 0.5 into the persisted live quality
                # average.
                logger.warning(
                    "Skipping %s span with no parseable judge score",
                    agent_type.value,
                )
                return None

            example = {
                "query": query,
                "agent": agent_type.value,
                "score": score,
                "explanation": explanation,
                "span_id": span.get("span_id", ""),
            }
            return score, example, outputs

        # Each span is an independent judge call — score them concurrently.
        # Aggregation below stays serial and in span order for stable output.
        if recorded:
            scored = [_score_recorded(span) for _, span in spans_df.iterrows()]
            if self._compares_with_teacher(agent_type):
                scored = await self._compare_with_teacher(scored)
        else:
            scored = await asyncio.gather(
                *(_score_span(span) for _, span in spans_df.iterrows())
            )
        for item in scored:
            if item is None:
                continue
            if isinstance(item, dict):
                judge_failures.append(item)
                continue
            score, example, outputs = item
            scores.append(score)
            if score < 0.5:
                example["output"] = outputs
                low_scoring.append(example)
            elif score >= 0.8:
                example["output"] = outputs
                high_scoring.append(example)

        mean_score = sum(scores) / len(scores) if scores else 0.0

        degradation = 0.0
        if baseline_score and baseline_score > 0:
            degradation = (baseline_score - mean_score) / baseline_score

        error_rate, latency_p95 = self._operational_health(spans_df)

        metrics = {"mean_score": mean_score, "sample_count": len(scores)}
        if error_rate is not None:
            metrics["error_rate"] = error_rate
        if latency_p95 is not None:
            metrics["latency_p95_ms"] = latency_p95

        return AgentEvalResult(
            agent=agent_type,
            score=mean_score,
            baseline_score=baseline_score,
            degradation_pct=degradation,
            sample_count=len(scores),
            low_scoring_examples=low_scoring,
            high_scoring_examples=high_scoring,
            metrics=metrics,
            error_rate=error_rate,
            latency_p95_ms=latency_p95,
            judge_failures=judge_failures,
        )

    def _compares_with_teacher(self, agent_type: AgentType) -> bool:
        return agent_type is AgentType.CITED_ANSWER and self.answer_teacher is not None

    async def _compare_with_teacher(self, scored: List[Optional[tuple]]) -> list:
        """Rescore written answers on what the teacher judges them to state.

        The teacher answers each accepted answer's request from the same
        items, through the stock writer and the citation check, then judges
        the request part by part (``judged_parts``). Its reply and the judged
        parts are stored beside the answer under ``teacher`` and ``parts``.
        An answer that leaves out a part the items hold, or states one they
        do not, scores 0.0 with ``judgment`` as its explanation. A rejected
        answer keeps its score and is not sent.

        Raises whatever building or calling the teacher raises: a teacher
        that is not serving leaves the writer unscored for the cycle and
        named in the result's ``failed``.
        """
        import dspy

        from cogniverse_agents.cited_answer_agent import CitedAnswerModule
        from cogniverse_agents.optimizer.cited_answer_examples import (
            AnswerPartsModule,
            answers_what_items_hold,
            judged_parts,
            judgment,
            parts_value,
            recorded_answer,
            reply_value,
            written_reply,
        )

        teacher_lm = await asyncio.to_thread(self.answer_teacher)

        def compare(item: Optional[tuple]) -> Optional[tuple]:
            if item is None:
                return None
            score, example, outputs = item
            answer = recorded_answer(example["query"], outputs)
            if not answer.accepted:
                return item
            with dspy.context(lm=teacher_lm):
                reply = written_reply(CitedAnswerModule(), answer.request, answer.items)
                parts = judged_parts(AnswerPartsModule(), answer, reply)
            outputs = {
                **outputs,
                "value": {
                    **outputs["value"],
                    "teacher": reply_value(reply),
                    "parts": parts_value(parts),
                },
            }
            if answers_what_items_hold(parts):
                return score, example, outputs
            example = {**example, "score": 0.0, "explanation": judgment(parts)}
            return 0.0, example, outputs

        return list(
            await asyncio.gather(*(asyncio.to_thread(compare, item) for item in scored))
        )

    @staticmethod
    def _operational_health(
        spans_df: "pd.DataFrame",
    ) -> tuple[Optional[float], Optional[float]]:
        """Error rate and p95 latency (ms) over the sampled spans. Returns
        ``(None, None)`` for the metric whose column is absent, so a missing
        column skips the ceiling check rather than reading as zero."""
        error_rate: Optional[float] = None
        latency_p95: Optional[float] = None

        if "status_code" in spans_df.columns and len(spans_df):
            statuses = spans_df["status_code"].astype(str).str.upper()
            ok = statuses.isin(["OK", "UNSET", "NONE", ""])
            error_rate = float((~ok).sum()) / float(len(spans_df))

        if "latency_ms" in spans_df.columns:
            latencies = spans_df["latency_ms"].dropna()
            if len(latencies):
                latency_p95 = float(latencies.quantile(0.95))

        return error_rate, latency_p95

    # The judge prompts live in the per-agent evaluator registry
    # (evaluators/agent_evaluators.py); these delegates keep the old call
    # surface for existing callers.

    def _build_search_judge_prompt(
        self, query: str, results: List[Dict[str, Any]]
    ) -> str:
        from cogniverse_evaluation.evaluators.agent_evaluators import (
            build_search_judge_prompt,
        )

        return build_search_judge_prompt(query, results)

    def _build_summary_judge_prompt(self, query: str, summary: str) -> str:
        from cogniverse_evaluation.evaluators.agent_evaluators import (
            build_summary_judge_prompt,
        )

        return build_summary_judge_prompt(query, summary)

    def _build_report_judge_prompt(self, query: str, report: str) -> str:
        from cogniverse_evaluation.evaluators.agent_evaluators import (
            build_report_judge_prompt,
        )

        return build_report_judge_prompt(query, report)

    def _build_routing_judge_prompt(self, query: str, routing: Dict[str, Any]) -> str:
        from cogniverse_evaluation.evaluators.agent_evaluators import (
            build_routing_judge_prompt,
        )

        return build_routing_judge_prompt(query, routing)

    def check_thresholds(
        self,
        golden: Optional[GoldenEvalResult],
        live: Optional[LiveEvalResult],
    ) -> Dict[AgentType, Verdict]:
        """Compare eval results against baselines, then consult XGBoost
        meta-model for smarter optimization timing decisions."""
        verdicts: Dict[AgentType, Verdict] = {}

        # Golden set only covers search agent
        if golden:
            search_verdict = Verdict.SKIP
            # The baseline captured before this result was stored — comparing
            # against a fresh read would compare the run against itself.
            baseline_mrr = golden.baseline_mrr
            if baseline_mrr and baseline_mrr > 0:
                drop = (baseline_mrr - golden.mean_mrr) / baseline_mrr
                if drop >= self.thresholds.golden_mrr_drop_pct:
                    search_verdict = Verdict.OPTIMIZE
                    logger.warning(
                        f"Golden MRR dropped {drop:.1%} "
                        f"({baseline_mrr:.3f} → {golden.mean_mrr:.3f})"
                    )

            baseline_ndcg = golden.baseline_ndcg
            if baseline_ndcg and baseline_ndcg > 0:
                ndcg_drop = (baseline_ndcg - golden.mean_ndcg) / baseline_ndcg
                if ndcg_drop >= self.thresholds.golden_ndcg_drop_pct:
                    search_verdict = Verdict.OPTIMIZE
                    logger.warning(
                        f"Golden nDCG dropped {ndcg_drop:.1%} "
                        f"({baseline_ndcg:.3f} → {golden.mean_ndcg:.3f})"
                    )

            # A drop confined to one set is diluted in the overall mean.
            for name, scores in golden.per_set.items():
                prior = golden.baseline_per_set.get(name) or {}
                for metric, threshold in (
                    ("mrr", self.thresholds.golden_mrr_drop_pct),
                    ("ndcg", self.thresholds.golden_ndcg_drop_pct),
                ):
                    before = prior.get(metric)
                    if not before or before <= 0:
                        continue
                    set_drop = (before - scores[metric]) / before
                    if set_drop >= threshold:
                        search_verdict = Verdict.OPTIMIZE
                        logger.warning(
                            f"Golden set {name!r} {metric} dropped {set_drop:.1%} "
                            f"({before:.3f} → {scores[metric]:.3f})"
                        )
            verdicts[AgentType.SEARCH] = search_verdict

        # Live traffic covers all agents
        if live:
            for agent_type, agent_result in live.agent_results.items():
                if agent_result.sample_count < self.thresholds.min_samples_for_verdict:
                    continue

                verdict = Verdict.SKIP

                floor = self.thresholds.live_floor(agent_type)
                if agent_result.score < floor:
                    verdict = Verdict.OPTIMIZE
                    logger.warning(
                        f"{agent_type.value} live score {agent_result.score:.3f} "
                        f"< floor {floor}"
                    )
                elif agent_result.degradation_pct > self.thresholds.golden_mrr_drop_pct:
                    verdict = Verdict.OPTIMIZE
                    logger.warning(
                        f"{agent_type.value} degraded {agent_result.degradation_pct:.1%} "
                        f"from baseline"
                    )
                elif (
                    agent_result.error_rate is not None
                    and agent_result.error_rate > self.thresholds.error_rate_ceiling
                ):
                    verdict = Verdict.OPTIMIZE
                    logger.warning(
                        f"{agent_type.value} error rate {agent_result.error_rate:.1%} "
                        f"> ceiling {self.thresholds.error_rate_ceiling:.1%}"
                    )
                elif (
                    agent_result.latency_p95_ms is not None
                    and agent_result.latency_p95_ms
                    > self.thresholds.latency_p95_ceiling_ms
                ):
                    verdict = Verdict.OPTIMIZE
                    logger.warning(
                        f"{agent_type.value} p95 latency "
                        f"{agent_result.latency_p95_ms:.0f}ms > ceiling "
                        f"{self.thresholds.latency_p95_ceiling_ms:.0f}ms"
                    )

                existing = verdicts.get(agent_type, Verdict.SKIP)
                verdicts[agent_type] = max(existing, verdict)

        # Consult XGBoost meta-model for smarter timing
        verdicts = self._apply_training_decision_model(verdicts, golden, live)

        return verdicts

    def _apply_training_decision_model(
        self,
        verdicts: Dict[AgentType, Verdict],
        golden: Optional[GoldenEvalResult],
        live: Optional[LiveEvalResult],
    ) -> Dict[AgentType, Verdict]:
        """Use XGBoost TrainingDecisionModel to confirm or override verdicts.

        The naive threshold check says "quality dropped." A trained
        meta-model adds: "is optimization likely to help given current data
        volume, model staleness, and recent performance?" An untrained one
        leaves the verdicts as they are: its heuristic needs 50 live samples,
        more than the live window holds, and whether there is enough data to
        train is each optimizer's population floor to decide.
        """
        if self._telemetry_provider is None:
            return verdicts

        try:
            model = self._get_training_decision_model()
            if not model.is_trained:
                logger.info(
                    "TrainingDecisionModel is untrained; the threshold verdicts "
                    "stand and each optimizer's population floor decides whether "
                    "there is enough data to train"
                )
                return verdicts

            for agent_type, verdict in list(verdicts.items()):
                context = self._build_modeling_context(agent_type, golden, live)
                if context is None:
                    continue

                should_train, expected_improvement = model.should_train(context)

                if verdict == Verdict.OPTIMIZE and not should_train:
                    logger.info(
                        f"XGBoost overrides {agent_type.value} OPTIMIZE → SKIP "
                        f"(expected improvement {expected_improvement:.3f} too low)"
                    )
                    verdicts[agent_type] = Verdict.SKIP
                elif verdict == Verdict.SKIP and should_train:
                    logger.info(
                        f"XGBoost upgrades {agent_type.value} SKIP → OPTIMIZE "
                        f"(expected improvement {expected_improvement:.3f})"
                    )
                    verdicts[agent_type] = Verdict.OPTIMIZE

        except Exception as e:
            # WARNING, not DEBUG: this fallback silently disables the
            # meta-model gate (e.g. an ImportError of cogniverse_agents leaves
            # it dead on arrival), and it is invisible at the default level.
            logger.warning(
                f"XGBoost training decision unavailable, using naive verdicts: {e}"
            )

        return verdicts

    def _get_training_decision_model(self):
        """Lazy-load XGBoost TrainingDecisionModel."""
        if self._training_decision_model is None:
            from cogniverse_agents.routing.xgboost_meta_models import (
                TrainingDecisionModel,
            )

            self._training_decision_model = TrainingDecisionModel(
                telemetry_provider=self._telemetry_provider,
                tenant_id=self.tenant_id,
            )
        return self._training_decision_model

    def _build_modeling_context(self, agent_type: AgentType, golden, live):
        """Build ModelingContext from eval results for XGBoost."""
        try:
            from cogniverse_agents.routing.xgboost_meta_models import ModelingContext
            from cogniverse_agents.search.types import QueryModality

            modality_map = {
                AgentType.SEARCH: QueryModality.VIDEO,
                AgentType.SUMMARY: QueryModality.TEXT,
                AgentType.REPORT: QueryModality.TEXT,
                AgentType.GATEWAY: QueryModality.MIXED,
            }

            score = 0.0
            sample_count = 0
            if live and agent_type in live.agent_results:
                result = live.agent_results[agent_type]
                score = result.score
                sample_count = result.sample_count

            return ModelingContext(
                modality=modality_map.get(agent_type, QueryModality.MIXED),
                real_sample_count=sample_count,
                # No synthetic corpus or per-agent training-recency signal is
                # tracked here yet, so these two inputs are placeholders — the
                # meta-model's staleness feature is not yet driven by real data.
                synthetic_sample_count=0,
                success_rate=score,
                avg_confidence=score,
                days_since_last_training=7,
                current_performance_score=score,
            )
        except Exception as e:
            logger.warning(f"Failed to build ModelingContext: {e}")
            return None

    @staticmethod
    def _baseline_payload(row, columns) -> Dict[str, Any]:
        """Return the canonical JSON payload from a baseline dataset row."""
        if "payload" in columns:
            raw = row["payload"]
        else:
            raw = None
            for slot in ("input", "output"):
                if slot in columns:
                    nested = row[slot]
                    if isinstance(nested, dict) and "payload" in nested:
                        raw = nested["payload"]
                        break

        if raw is None:
            raise KeyError(
                "QualityMonitor baseline rows must store a canonical 'payload' column"
            )
        if isinstance(raw, dict):
            payload = raw
        elif isinstance(raw, str):
            payload = json.loads(raw)
        else:
            raise TypeError(
                "QualityMonitor baseline payload must be a JSON string or dict, "
                f"got {type(raw).__name__}"
            )

        if not isinstance(payload, dict):
            raise TypeError(
                "QualityMonitor baseline payload must decode to a dict, "
                f"got {type(payload).__name__}"
            )
        return payload

    @staticmethod
    def _is_number(value: Any) -> bool:
        return isinstance(value, Real) and not isinstance(value, bool)

    async def _complete_baseline_payloads(self) -> List[Dict[str, Any]]:
        """The tenant's baseline payloads, newest first, without golden runs
        that had failed queries. A backend outage raises — silently reading
        "no baseline" would skip the regression check for the whole outage."""
        dataset_name = f"quality-baseline-{self.tenant_id}"
        try:
            df = await self._get_dataset_store().get_dataset(dataset_name)
        except DatasetNotFoundError:
            return []

        columns = list(df.columns)
        payloads = []
        for i in range(len(df) - 1, -1, -1):
            payload = self._baseline_payload(df.iloc[i], columns)
            failed = payload.get("failed_query_count")
            if failed is not None:
                if not self._is_number(failed):
                    raise TypeError(
                        "QualityMonitor baseline payload field "
                        f"'failed_query_count' must be numeric, got "
                        f"{type(failed).__name__}"
                    )
                if pd.isna(failed) or failed > 0:
                    continue
            payloads.append(payload)
        return payloads

    async def _read_baseline_sets(self) -> Dict[str, Dict[str, float]]:
        """Per-set metrics of the last COMPLETE golden run that recorded
        them; empty when there is none."""
        for payload in await self._complete_baseline_payloads():
            sets = payload.get("sets")
            if sets is None:
                continue
            if not isinstance(sets, dict):
                raise TypeError(
                    "QualityMonitor baseline payload field 'sets' must be an "
                    f"object, got {type(sets).__name__}"
                )
            return sets
        return {}

    async def _read_baseline_metric(self, metric: str) -> Optional[float]:
        """Load the last COMPLETE golden baseline value for ``metric`` from
        the tenant's baseline dataset.

        None means genuinely no baseline (first run, or only partial runs).
        """
        for payload in await self._complete_baseline_payloads():
            if metric not in payload:
                continue
            value = payload[metric]
            if value is None:
                continue
            if not self._is_number(value):
                raise TypeError(
                    "QualityMonitor baseline payload field "
                    f"{metric!r} must be numeric, got {type(value).__name__}"
                )
            if pd.isna(value):
                continue
            return value
        return None

    def _build_trigger(
        self,
        agents_to_optimize: List[AgentType],
        golden: Optional[GoldenEvalResult],
        live: Optional[LiveEvalResult],
    ) -> OptimizationTrigger:
        """Package evaluation results into an optimization trigger."""
        low_scoring: Dict[AgentType, List[Dict[str, Any]]] = {}
        high_scoring: Dict[AgentType, List[Dict[str, Any]]] = {}
        misrouted: List[Dict[str, Any]] = []

        if golden:
            low_scoring[AgentType.SEARCH] = golden.low_scoring_queries
            high_scoring[AgentType.SEARCH] = golden.high_scoring_queries

        if live:
            for agent_type, result in live.agent_results.items():
                existing_low = low_scoring.get(agent_type, [])
                existing_high = high_scoring.get(agent_type, [])
                low_scoring[agent_type] = existing_low + result.low_scoring_examples
                high_scoring[agent_type] = existing_high + result.high_scoring_examples

        return OptimizationTrigger(
            timestamp=datetime.now(timezone.utc),
            tenant_id=self.tenant_id,
            agents_to_optimize=agents_to_optimize,
            golden_eval=golden,
            live_eval=live,
            low_scoring_examples=low_scoring,
            high_scoring_examples=high_scoring,
            misrouted_queries=misrouted,
        )

    async def _store_golden_eval_result(self, result: GoldenEvalResult):
        """Store golden eval as Phoenix dataset for baseline comparison.

        Raises on a store failure: this dataset feeds every future drop
        check, and a silently lost write freezes the baseline unnoticed.
        """
        store = self._get_dataset_store()
        dataset_name = f"quality-baseline-{self.tenant_id}"
        payload = {
            "timestamp": result.timestamp.isoformat(),
            "mean_mrr": result.mean_mrr,
            "mean_ndcg": result.mean_ndcg,
            "mean_precision_at_5": result.mean_precision_at_5,
            "query_count": result.query_count,
            "failed_query_count": result.failed_query_count,
            "sets": result.per_set,
        }
        df = pd.DataFrame([{"payload": json.dumps(payload, default=str)}])

        await store.create_dataset(
            name=dataset_name,
            data=df,
            metadata={
                "description": f"Golden eval baseline for tenant {self.tenant_id}",
                "input_keys": ["payload"],
                "output_keys": [],
            },
        )
        logger.info(f"Stored golden eval baseline: {dataset_name}")

    async def _store_live_eval_result(self, result: LiveEvalResult):
        """Store live eval results as Phoenix dataset."""
        store = self._get_dataset_store()
        timestamp = result.timestamp.strftime("%Y%m%d_%H%M%S")
        dataset_name = f"quality-live-{self.tenant_id}-{timestamp}"

        records = []
        for agent_type, agent_result in result.agent_results.items():
            records.append(
                {
                    "agent": agent_type.value,
                    "score": agent_result.score,
                    "baseline_score": agent_result.baseline_score,
                    "degradation_pct": agent_result.degradation_pct,
                    "sample_count": agent_result.sample_count,
                }
            )

        if not records:
            return

        df = pd.DataFrame(records)
        # Raise on failure: a silently lost write freezes the live baselines
        # that degradation checks compare against (same contract as the
        # golden store).
        await store.create_dataset(
            name=dataset_name,
            data=df,
            metadata={
                "description": f"Live traffic eval for tenant {self.tenant_id}",
                "input_keys": ["agent"],
                "output_keys": [
                    "score",
                    "baseline_score",
                    "degradation_pct",
                    "sample_count",
                ],
            },
        )
        logger.info(f"Stored live eval results: {dataset_name}")

    async def _store_trigger_dataset(
        self, trigger: OptimizationTrigger
    ) -> Optional[str]:
        """Store optimization trigger payload as Phoenix dataset.

        Returns the stored dataset name, or None when there are no example
        records (nothing was created — the caller must not submit a workflow
        referencing a dataset that does not exist). A store failure raises.
        """
        store = self._get_dataset_store()
        timestamp = trigger.timestamp.strftime("%Y%m%d_%H%M%S")
        dataset_name = f"optimization-trigger-{self.tenant_id}-{timestamp}"

        records = []
        for agent_type in trigger.agents_to_optimize:
            low = trigger.low_scoring_examples.get(agent_type, [])
            high = trigger.high_scoring_examples.get(agent_type, [])
            for example in low:
                records.append(
                    {
                        "agent": agent_type.value,
                        "category": "low_scoring",
                        "query": example.get("query", ""),
                        "score": example.get("score", 0.0),
                        "output": json.dumps(example.get("output", {}), default=str),
                    }
                )
            for example in high:
                records.append(
                    {
                        "agent": agent_type.value,
                        "category": "high_scoring",
                        "query": example.get("query", ""),
                        "score": example.get("score", 0.0),
                        "output": json.dumps(example.get("output", {}), default=str),
                    }
                )

        if not records:
            logger.warning(
                "No trigger examples collected for "
                f"{[a.value for a in trigger.agents_to_optimize]}; "
                "no trigger dataset stored"
            )
            return None

        df = pd.DataFrame(records)
        await store.create_dataset(
            name=dataset_name,
            data=df,
            metadata={
                "description": (
                    f"Optimization trigger for {self.tenant_id}: "
                    f"{[a.value for a in trigger.agents_to_optimize]}"
                ),
                "input_keys": ["agent", "category", "query"],
                "output_keys": ["score", "output"],
            },
        )
        logger.info(
            f"Stored trigger dataset: {dataset_name} "
            f"({len(records)} examples for "
            f"{[a.value for a in trigger.agents_to_optimize]})"
        )
        return dataset_name

    async def _get_agent_baseline(self, agent_type: AgentType) -> Optional[float]:
        """Load the last live eval baseline for an agent.

        None means no baseline recorded for this agent; a backend outage
        raises (same contract as ``_read_baseline_metric``).
        """
        dataset_name = f"quality-baseline-{self.tenant_id}"
        try:
            df = await self._get_dataset_store().get_dataset(dataset_name)
        except DatasetNotFoundError:
            return None
        if df.empty:
            return None

        columns = list(df.columns)
        for i in range(len(df) - 1, -1, -1):
            row = df.iloc[i]
            payload = self._baseline_payload(row, columns)
            agent = payload.get("agent")
            if agent is None:
                continue
            if not isinstance(agent, str):
                raise TypeError(
                    "QualityMonitor baseline payload field 'agent' must be a "
                    f"string, got {type(agent).__name__}"
                )
            if agent != agent_type.value:
                continue
            score = payload.get("score")
            if score is None:
                continue
            if not self._is_number(score):
                raise TypeError(
                    "QualityMonitor baseline payload field 'score' must be "
                    f"numeric, got {type(score).__name__}"
                )
            if pd.isna(score):
                continue
            return score
        return None

    async def submit_optimization(
        self, trigger: OptimizationTrigger, trigger_dataset: str
    ) -> bool:
        """Submit Argo optimization workflow via k8s API.

        ``trigger_dataset`` is the name ``_store_trigger_dataset`` returned —
        the workflow references exactly the dataset that was stored, never an
        independently re-derived name that may not exist.

        Returns True when Argo accepted the workflow; the helper swallows
        connection failures into False, so callers must check the result
        rather than treat a clean return as success.
        """
        # Argo submissions use their own client (self-signed TLS tolerated by
        # the helper when this is None) — NOT the verifying client the golden
        # eval uses for /search. Tests inject a capture client here.
        client = getattr(self, "_argo_client", None)
        agents_csv = ",".join(a.value for a in trigger.agents_to_optimize)
        timestamp = trigger.timestamp.strftime("%Y%m%d-%H%M%S")

        return await submit_argo_optimization_workflow(
            http_client=client,
            argo_api_url=self.argo_api_url,
            argo_namespace=self.argo_namespace,
            tenant_id=self.tenant_id,
            name_prefix=f"quality-triggered-optimization-{timestamp}",
            trigger_label="quality-monitor",
            workflow_template=self.workflow_template,
            mode="triggered",
            # The window this trigger was scored over. ``triggered`` compiles
            # from the stored dataset and ignores it, but the template binds
            # the parameter for every mode.
            lookback_hours=str(self.live_eval_interval / 3600.0),
            agents=agents_csv,
            trigger_dataset=trigger_dataset,
        )

    async def update_baseline(
        self,
        golden_result: Optional[GoldenEvalResult] = None,
        live_results: Optional[Dict[AgentType, float]] = None,
    ):
        """Update baselines after successful optimization."""
        if golden_result:
            await self._store_golden_eval_result(golden_result)
            logger.info(f"Updated golden baseline: MRR={golden_result.mean_mrr:.3f}")

        if live_results:
            store = self._get_dataset_store()
            dataset_name = f"quality-baseline-{self.tenant_id}"
            records = [
                {
                    "payload": json.dumps(
                        {"agent": agent.value, "score": score}, default=str
                    )
                }
                for agent, score in live_results.items()
            ]
            df = pd.DataFrame(records)
            # Raise on failure — a lost baseline write freezes degradation
            # detection with no signal to the operator.
            await store.create_dataset(
                name=dataset_name,
                data=df,
                metadata={
                    "description": "Live eval baselines per agent",
                    "input_keys": ["payload"],
                    "output_keys": [],
                },
            )

    async def grow_golden_set(self, new_queries: List[Dict[str, Any]]):
        """Add high-scoring live queries to the golden dataset.

        Queries with no ground truth (empty ``expected_videos``) are skipped:
        they can only ever score MRR 0, which would poison the golden mean,
        spawn spurious optimization triggers, and permanently sit as
        "low scoring" examples in every future trigger dataset.
        """
        if not new_queries:
            return

        from cogniverse_agents.optimizer.golden_set_ground_truth import (
            canonicalize_golden_set_ground_truth_rows,
            serialize_golden_set_ground_truth_rows,
        )

        # Work on a copy — a failed write must not mutate the in-memory cache.
        existing = list(await self._load_golden_queries_async())

        existing_query_set = {q["query"] for q in existing}
        added = 0
        for q in new_queries:
            query = q.get("query")
            if not query or query in existing_query_set:
                continue
            if not q.get("expected_videos"):
                logger.debug(
                    "Skipping golden-set candidate without ground truth: %r", query
                )
                continue
            existing.append(q)
            existing_query_set.add(query)
            added += 1

        if added > 0:
            canonical_rows = canonicalize_golden_set_ground_truth_rows(existing)
            content = serialize_golden_set_ground_truth_rows(canonical_rows)
            artifact_manager = self._get_artifact_manager()
            _, version = await artifact_manager.save_blob_versioned(
                "config",
                "golden_set_ground_truth",
                content,
                consumed_example_ids=["quality_monitor:golden_set_ground_truth"],
                decision="promote",
                scored=False,
                score=None,
                base_score=None,
                candidate_score=None,
            )
            await artifact_manager.activate_version(
                "config", "golden_set_ground_truth", version
            )
            self._golden_queries = canonical_rows
            logger.info(
                "Added %d queries to golden set blob v%d (total: %d)",
                added,
                version,
                len(canonical_rows),
            )

    async def close(self):
        """Clean up resources."""
        if self._http_client:
            await self._http_client.aclose()
