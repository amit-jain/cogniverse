"""CLI entry point for quality monitor sidecar.

Runs the continuous quality evaluation loop that scores all agents
and triggers Argo optimization workflows when quality degrades.

Usage:
    python -m cogniverse_runtime.quality_monitor_cli \
        --runtime-url http://cogniverse-runtime:28000 \
        --phoenix-url http://cogniverse-phoenix:6006 \
        --argo-url http://argo-server:2746 \
        --argo-namespace cogniverse
"""

import argparse
import asyncio
import json
import logging
import os
import sys
import time
from contextlib import suppress
from datetime import datetime, timedelta, timezone
from typing import Optional

from cogniverse_foundation.config.bootstrap import OPTIMIZATION_WORKFLOW_TEMPLATE_ENV

logger = logging.getLogger(__name__)


def _wait_for_telemetry_manager(
    *,
    get_manager=None,
    telemetry_otlp_endpoint: str | None = None,
    timeout_seconds: float = 300.0,
    poll_interval_seconds: float = 2.0,
    retry_forever: bool = True,
):
    """Wait for the config store used by the telemetry manager to be ready.

    For the long-running sidecar the startup timeout is a grace window for
    noisy logging only: once it elapses, keep retrying, because a restart
    loop is worse than waiting. One-shot CronWorkflow runs pass
    ``retry_forever=False`` so the grace window is a real deadline and the
    job reports failure instead of holding its reservation forever.
    """
    from cogniverse_runtime.startup_wait import wait_for_startup_dependency

    if get_manager is None:
        from cogniverse_foundation.telemetry.manager import get_telemetry_manager

        def get_manager():
            return get_telemetry_manager(otlp_endpoint=telemetry_otlp_endpoint)

    return wait_for_startup_dependency(
        get_manager,
        dependency="Telemetry configuration dependency",
        process="sidecar",
        timeout_seconds=timeout_seconds,
        poll_interval_seconds=poll_interval_seconds,
        retry_forever=retry_forever,
        log=logger,
    )


def _deployment_config_manager():
    """The deployment's config manager: tenant profiles and trigger holds."""
    from cogniverse_foundation.config.utils import create_default_config_manager

    return create_default_config_manager()


def _quality_thresholds(rules):
    """The monitor's thresholds, with the tenant's floor on written answers
    the citation check accepts (``cited_answer_accept_floor``) from its
    ``automation_rules``."""
    from cogniverse_runtime.quality_monitor import QualityThresholds

    return QualityThresholds(
        cited_answer_accept_floor=rules.optimization_triggers.cited_answer_accept_floor
    )


def _tenant_search_profiles(tenant_id: str, config_manager=None) -> dict[str, str]:
    """The tenant's golden-set search profiles by modality
    (``golden_search_profiles``)."""
    from cogniverse_foundation.config.utils import (
        create_default_config_manager,
        get_config,
    )
    from cogniverse_runtime.quality_monitor import golden_search_profiles

    return golden_search_profiles(
        get_config(
            tenant_id=tenant_id,
            config_manager=config_manager or create_default_config_manager(),
        )
    )


def _wait_for_runtime_ready(
    *,
    runtime_url: str,
    timeout_seconds: float = 300.0,
    poll_interval_seconds: float = 2.0,
    probe_timeout_seconds: float = 10.0,
) -> dict:
    """Wait until the runtime's readiness route answers 200; returns its reply.

    The startup timeout is a grace window for noisy logging only. Once it
    elapses, keep retrying. One probe waits ``probe_timeout_seconds`` at most.
    """
    import requests

    from cogniverse_runtime.startup_wait import (
        RUNTIME_READY_ROUTE,
        wait_for_startup_dependency,
    )

    def ready() -> dict:
        response = requests.get(
            f"{runtime_url.rstrip('/')}{RUNTIME_READY_ROUTE}",
            timeout=probe_timeout_seconds,
        )
        response.raise_for_status()
        return response.json()

    return wait_for_startup_dependency(
        ready,
        dependency="Runtime readiness dependency",
        process="sidecar",
        timeout_seconds=timeout_seconds,
        poll_interval_seconds=poll_interval_seconds,
        retry_forever=True,
        log=logger,
    )


def _wait_for_runtime_search(
    *,
    runtime_url: str,
    tenant_id: str,
    search_profiles: dict[str, str],
    golden_dataset_path: str | None = None,
    golden_queries: list[dict] | None = None,
    timeout_seconds: float = 300.0,
    poll_interval_seconds: float = 2.0,
    post=None,
) -> dict:
    """Wait until the production search route accepts a real golden query:
    the first golden row, on the tenant's profile for its modality.

    The startup timeout is a grace window for noisy logging only. Once it
    elapses, keep retrying until the tenant exists and search succeeds.
    """
    import requests

    from cogniverse_agents.optimizer.golden_set_ground_truth import (
        canonicalize_golden_set_ground_truth_rows,
    )

    if golden_queries is None:
        if golden_dataset_path is None:
            raise ValueError("golden_dataset_path or golden_queries is required")
        with open(golden_dataset_path, encoding="utf-8") as golden_file:
            golden_queries = json.load(golden_file)
    row = canonicalize_golden_set_ground_truth_rows(golden_queries)[0]

    post = post or requests.post
    payload = {
        "query": row["query"],
        "profile": search_profiles[row["modality"]],
        "top_k": 1,
        "tenant_id": tenant_id,
    }
    deadline = time.monotonic() + timeout_seconds
    timed_out = False
    attempts = 0
    last_error: Exception | None = None
    while True:
        attempts += 1
        try:
            response = post(
                f"{runtime_url.rstrip('/')}/search/",
                json=payload,
                timeout=30,
            )
            if response.status_code != 200:
                raise RuntimeError(
                    f"HTTP {response.status_code}: {getattr(response, 'text', '')[:300]}"
                )
            result = response.json()
            if not isinstance(result, dict) or not isinstance(
                result.get("results"), list
            ):
                raise RuntimeError("HTTP 200 response does not contain a results list")
            return result
        except (ConnectionError, requests.RequestException, RuntimeError) as error:
            last_error = error

        remaining = deadline - time.monotonic()
        if remaining <= 0:
            if not timed_out:
                attempt_word = "attempt" if attempts == 1 else "attempts"
                logger.error(
                    "Runtime search dependency was not ready after "
                    f"{attempts} {attempt_word} within {timeout_seconds:.1f}s: "
                    f"{type(last_error).__name__}: {last_error}; "
                    "keeping the sidecar alive and retrying"
                )
                timed_out = True
            else:
                logger.warning(
                    "Runtime search dependency is still not ready "
                    "(attempt %d, retrying in %.1fs): %s: %s",
                    attempts,
                    poll_interval_seconds,
                    type(last_error).__name__,
                    last_error,
                )
            sleep_for = poll_interval_seconds
        else:
            sleep_for = min(poll_interval_seconds, remaining)
            logger.warning(
                "Runtime search dependency is not ready "
                "(attempt %d, retrying in %.1fs): %s: %s",
                attempts,
                sleep_for,
                type(last_error).__name__,
                last_error,
            )
        time.sleep(max(sleep_for, 0))


GOLDEN_SET_UPLOAD_ROUTE = "PUT /admin/tenants/{tenant_id}/golden_set_ground_truth"


async def _golden_rows_for_readiness(
    *,
    telemetry_manager,
    tenant_id: str,
) -> list[dict] | None:
    """The tenant's golden rows for the search readiness probe, or ``None``
    when the tenant has no golden set. A store outage propagates."""
    from cogniverse_agents.optimizer.artifact_manager import ArtifactManager
    from cogniverse_agents.optimizer.golden_set_ground_truth import (
        GoldenSetGroundTruthMissingError,
        load_golden_set_ground_truth_rows,
    )

    telemetry_provider = telemetry_manager.get_provider(tenant_id=tenant_id)
    artifact_manager = ArtifactManager(
        telemetry_provider=telemetry_provider,
        tenant_id=tenant_id,
    )
    try:
        return await load_golden_set_ground_truth_rows(artifact_manager)
    except GoldenSetGroundTruthMissingError:
        return None


async def _seed_golden_set_blob(
    *,
    telemetry_manager,
    tenant_id: str,
    golden_queries: list[dict],
) -> bool:
    """Promote the one-shot golden dataset file into the tenant blob."""
    from cogniverse_agents.optimizer.artifact_manager import ArtifactManager
    from cogniverse_agents.optimizer.golden_set_ground_truth import (
        GOLDEN_SET_GROUND_TRUTH_BLOB_KEY,
        GOLDEN_SET_GROUND_TRUTH_BLOB_KIND,
        canonicalize_golden_set_ground_truth_rows,
        serialize_golden_set_ground_truth_rows,
    )

    telemetry_provider = telemetry_manager.get_provider(tenant_id=tenant_id)
    artifact_manager = ArtifactManager(
        telemetry_provider=telemetry_provider,
        tenant_id=tenant_id,
    )
    existing = await artifact_manager.load_blob(
        GOLDEN_SET_GROUND_TRUTH_BLOB_KIND,
        GOLDEN_SET_GROUND_TRUTH_BLOB_KEY,
    )
    if existing is not None:
        logger.info(
            "Golden set blob already present for tenant=%s; leaving it unchanged",
            tenant_id,
        )
        return False

    canonical_rows = canonicalize_golden_set_ground_truth_rows(golden_queries)
    content = serialize_golden_set_ground_truth_rows(canonical_rows)
    _, version = await artifact_manager.save_blob_versioned(
        GOLDEN_SET_GROUND_TRUTH_BLOB_KIND,
        GOLDEN_SET_GROUND_TRUTH_BLOB_KEY,
        content,
        consumed_example_ids=["quality_monitor_cli:golden_dataset_path"],
        decision="promote",
        scored=False,
        score=None,
        base_score=None,
        candidate_score=None,
    )
    await artifact_manager.activate_version(
        GOLDEN_SET_GROUND_TRUTH_BLOB_KIND,
        GOLDEN_SET_GROUND_TRUTH_BLOB_KEY,
        version,
    )
    logger.info(
        "Seeded golden set blob v%d for tenant=%s from CLI dataset path",
        version,
        tenant_id,
    )
    return True


def _load_automation_rules(tenant_id: str, config_manager=None):
    """automation_rules from the tenant config, defaults on any failure.

    The sidecar must keep monitoring even when the config store is
    unreachable, so a read failure degrades to the declared defaults
    (with a warning) instead of killing the loop.
    """
    from cogniverse_agents.routing.config import AutomationRulesConfig

    try:
        from cogniverse_foundation.config.utils import (
            create_default_config_manager,
            get_config,
        )

        cfg = get_config(
            tenant_id=tenant_id,
            config_manager=config_manager or create_default_config_manager(),
        )
        section = cfg.get_all().get("automation_rules") or {}
        return AutomationRulesConfig.from_dict(section)
    except Exception as e:
        logger.warning("automation_rules config read failed (%r); using defaults", e)
        return AutomationRulesConfig()


async def run_annotation_cycle(
    tenant_id: str,
    runtime_url: str,
    lookback_hours: Optional[int] = None,
    agent_types: Optional[list] = None,
    http_client=None,
    automation_rules=None,
) -> dict:
    """Identify spans needing human review and enqueue them on the runtime.

    One stateless pass: for each agent type, ``AnnotationAgent`` flags spans
    per the annotation thresholds, spans already carrying an annotation are
    dropped, the batch is capped at
    ``optimization_triggers.max_annotations_per_cycle``, and the remainder is
    POSTed to the tenant's ``/agents/annotations/queue/enqueue`` worklist,
    which every runtime process shares and which skips spans already queued.
    """
    import httpx

    import cogniverse_agents.routing.annotation_agent as annotation_agent_mod
    import cogniverse_agents.routing.annotation_storage as annotation_storage_mod
    from cogniverse_core.common.tenant_utils import canonical_tenant_id

    tenant_id = canonical_tenant_id(tenant_id)
    rules = automation_rules or _load_automation_rules(tenant_id)
    triggers = rules.optimization_triggers
    if lookback_hours is None:
        lookback_hours = triggers.annotation_lookback_hours
    if agent_types is None:
        from cogniverse_evaluation.evaluators.agent_evaluators import AGENT_EVALUATORS

        agent_types = list(AGENT_EVALUATORS)

    identified = 0
    already_annotated = 0
    to_enqueue: list = []
    end_time = datetime.now(timezone.utc)
    start_time = end_time - timedelta(hours=lookback_hours)
    # Every agent type queries the same window, so one whole-project span
    # pull feeds all the per-agent annotation joins.
    project_spans = None

    for agent_type in agent_types:
        agent = annotation_agent_mod.AnnotationAgent(
            tenant_id=tenant_id, automation_rules=rules
        )
        requests = await agent.identify_spans_needing_annotation(
            lookback_hours=lookback_hours, agent_type=agent_type
        )
        identified += len(requests)
        if not requests:
            continue

        storage = annotation_storage_mod.AnnotationStorage(
            tenant_id=tenant_id, agent_type=agent_type
        )
        if project_spans is None:
            project_spans = await storage.fetch_project_spans(start_time, end_time)
        annotated_rows = await storage.query_annotated_spans(
            start_time=start_time,
            end_time=end_time,
            only_human_reviewed=False,
            spans_df=project_spans,
        )
        annotated_ids = {row.get("span_id") for row in annotated_rows}

        for request in requests:
            if request.span_id in annotated_ids:
                already_annotated += 1
                continue
            to_enqueue.append(request)

    if len(to_enqueue) > triggers.max_annotations_per_cycle:
        logger.info(
            "Capping %d annotation requests to max_annotations_per_cycle=%d",
            len(to_enqueue),
            triggers.max_annotations_per_cycle,
        )
        to_enqueue = to_enqueue[: triggers.max_annotations_per_cycle]

    enqueued = 0
    if to_enqueue:
        payload = {"requests": [r.to_dict() for r in to_enqueue]}
        owns_client = http_client is None
        client = http_client or httpx.AsyncClient(timeout=30.0)
        try:
            response = await client.post(
                f"{runtime_url.rstrip('/')}/agents/annotations/queue/enqueue",
                params={"tenant_id": tenant_id},
                json=payload,
            )
            response.raise_for_status()
            enqueued = response.json().get("enqueued", 0)
        finally:
            if owns_client:
                await client.aclose()

    result = {
        "identified": identified,
        "already_annotated": already_annotated,
        "enqueued": enqueued,
    }
    logger.info("Annotation cycle complete: %s", result)
    return result


async def _annotation_loop(tenant_id: str, runtime_url: str) -> None:
    """Sidecar loop: run the annotation cycle on the configured interval."""
    while True:
        rules = _load_automation_rules(tenant_id)
        try:
            await run_annotation_cycle(
                tenant_id=tenant_id, runtime_url=runtime_url, automation_rules=rules
            )
        except Exception as e:
            logger.error("Annotation cycle failed: %r", e)
        await asyncio.sleep(rules.intervals.annotation_interval_minutes * 60)


# Which optimization_cli mode recompiles each agent type. search/summary/
# report consume the scored trigger dataset; the rest have dedicated modes
# whose trainsets come from their own spans, so human-annotation volume is
# the WHEN signal for them. The gateway is heuristic by design (no LLM to
# compile) — routing feedback refreshes its threshold calibration instead.
AGENT_COMPILE_MODE = {
    "search": "triggered",
    "summary": "triggered",
    "report": "triggered",
    "query_enhancement": "simba",
    "entity_extraction": "entity-extraction",
    "profile_selection": "profile",
    "gateway": "gateway-thresholds",
    "routing": "gateway-thresholds",
}

_LOOP_STATE_SERVICE = "optimization_loop"
_LOOP_STATE_KEY = "state"


def _load_loop_state(config_manager, tenant_id: str) -> dict:
    """Loop state gating re-submission; a store outage must RAISE.

    ``get_config`` returns ``None`` only when the state was never written and
    raises on a backend outage. Flattening the outage to ``{}`` would read as
    first-run — bypassing the poll-interval guard and every per-agent
    cooldown, mass-resubmitting Argo workflows, and (via the finally-save)
    overwriting the cooldown history with just this cycle's agents.
    """
    from cogniverse_sdk.interfaces.config_store import ConfigScope

    entry = config_manager.store.get_config(
        tenant_id=tenant_id,
        scope=ConfigScope.AGENT,
        service=_LOOP_STATE_SERVICE,
        config_key=_LOOP_STATE_KEY,
    )
    return dict(entry.config_value) if entry is not None else {}


def _save_loop_state(config_manager, tenant_id: str, state: dict) -> None:
    from cogniverse_sdk.interfaces.config_store import ConfigScope

    config_manager.store.set_config(
        tenant_id=tenant_id,
        scope=ConfigScope.AGENT,
        service=_LOOP_STATE_SERVICE,
        config_key=_LOOP_STATE_KEY,
        config_value=state,
    )


def _workflow_template_from_env() -> Optional[str]:
    """Name of the shared optimization WorkflowTemplate this pod submits at.

    The chart sets it on every workflow-submitting pod. Read once at the
    entrypoint; the name is passed down explicitly. None when unset, which
    ``main`` refuses rather than submitting Workflows that carry no pod spec.
    """
    return os.environ.get(OPTIMIZATION_WORKFLOW_TEMPLATE_ENV) or None


async def run_annotation_feedback_cycle(
    tenant_id: str,
    argo_url: str,
    argo_namespace: str = "cogniverse",
    automation_rules=None,
    config_manager=None,
    http_client=None,
    dataset_store=None,
    now=None,
    force: bool = False,
    workflow_template: str | None = None,
    telemetry_otlp_endpoint: str | None = None,
) -> dict:
    """Turn accumulated human annotations into optimization submissions.

    Per agent type over ``annotation_lookback_hours``: count human-reviewed
    annotations; at ``min_annotations_for_optimization`` submit the agent's
    compile mode (search/summary/report additionally get a trigger dataset
    scored via ``quality_map``); gateway/routing get a cheaper
    ``gateway-thresholds`` refresh at ``min_annotations_for_update``. A
    per-agent ``min_days_between_optimizations`` cooldown and a
    ``poll_interval_minutes`` self-gate (both persisted in the config store)
    make the stateless cron safe to schedule densely.
    """
    import pandas as pd

    import cogniverse_agents.routing.annotation_storage as annotation_storage_mod
    from cogniverse_core.common.tenant_utils import canonical_tenant_id
    from cogniverse_runtime.quality_monitor import (
        submit_argo_optimization_workflow,
    )

    # The runtime keys everything (span projects, artifacts) by the
    # canonical tenant form — a bare id here would read/write a parallel
    # world the runtime never touches.
    tenant_id = canonical_tenant_id(tenant_id)
    rules = automation_rules or _load_automation_rules(tenant_id)
    triggers = rules.optimization_triggers
    feedback = rules.feedback
    quality_map = feedback.quality_map
    now = now or datetime.now(timezone.utc)

    if config_manager is None:
        from cogniverse_foundation.config.utils import create_default_config_manager

        config_manager = create_default_config_manager()

    state = _load_loop_state(config_manager, tenant_id)

    last_poll = state.get("last_feedback_run_at")
    if last_poll and not force:
        elapsed = now - datetime.fromisoformat(last_poll)
        if elapsed < timedelta(minutes=feedback.poll_interval_minutes):
            logger.info(
                "Feedback cycle polled %.0fs ago (< poll_interval_minutes=%d) "
                "— skipping",
                elapsed.total_seconds(),
                feedback.poll_interval_minutes,
            )
            return {"status": "skipped_recent_poll"}

    # Argo submissions: pass the injected client through (tests capture it);
    # None lets the submit helper build its own self-signed-TLS-tolerant
    # client per call — argo-server runs secure mode with an in-cluster cert,
    # so a plain-HTTP or default-verifying client can never submit.
    client = http_client
    if dataset_store is None:
        from cogniverse_foundation.telemetry.manager import get_telemetry_manager

        telemetry_manager = get_telemetry_manager(otlp_endpoint=telemetry_otlp_endpoint)
        dataset_store = telemetry_manager.get_provider(tenant_id=tenant_id).datasets

    end_time = now
    start_time = now - timedelta(hours=triggers.annotation_lookback_hours)
    last_optimization = dict(state.get("last_optimization_at") or {})
    per_agent: dict = {}
    thresholds_refresh_submitted = False
    # Every agent type queries the same window, so one whole-project span
    # pull feeds all the per-agent annotation joins. Fetched lazily inside
    # the per-agent try: a Phoenix fault marks that agent errored and the
    # next agent retries the fetch, preserving per-agent isolation.
    project_spans = None

    # Per-agent isolation: one agent's fault (Phoenix blip, dataset write)
    # must not abort the agents after it. The finally persists the poll stamp
    # and any cooldowns recorded before a fault — without it, the next cron
    # tick re-submits workflows agents already got this cycle.
    try:
        for agent_type, mode in AGENT_COMPILE_MODE.items():
            try:
                storage = annotation_storage_mod.AnnotationStorage(
                    tenant_id=tenant_id, agent_type=agent_type
                )
                if project_spans is None:
                    project_spans = await storage.fetch_project_spans(
                        start_time, end_time
                    )
                rows = await storage.query_annotated_spans(
                    start_time=start_time,
                    end_time=end_time,
                    only_human_reviewed=True,
                    spans_df=project_spans,
                )
                count = len(rows)
                outcome = {"annotations": count, "action": "none"}
                per_agent[agent_type] = outcome
                if count == 0:
                    continue

                recompile = count >= triggers.min_annotations_for_optimization
                refresh = (
                    mode == "gateway-thresholds"
                    and count >= feedback.min_annotations_for_update
                )
                if not recompile and not refresh:
                    continue

                last = last_optimization.get(agent_type)
                if last is not None:
                    since = now - datetime.fromisoformat(last)
                    if since < timedelta(days=triggers.min_days_between_optimizations):
                        outcome["action"] = "cooldown"
                        continue

                if mode == "gateway-thresholds" and thresholds_refresh_submitted:
                    # gateway + routing share one threshold recalibration.
                    outcome["action"] = "thresholds_refresh"
                    last_optimization[agent_type] = now.isoformat()
                    continue

                lookback_hours = str(float(triggers.annotation_lookback_hours))
                agents = ""
                trigger_dataset = ""

                if mode == "triggered":
                    records = []
                    for row in rows:
                        label = row.get("annotation_label")
                        score = quality_map.get(label)
                        if score is None:
                            logger.warning(
                                "Unmapped annotation label %r on span %s — skipped",
                                label,
                                row.get("span_id"),
                            )
                            continue
                        records.append(
                            {
                                "agent": agent_type,
                                "category": (
                                    "high_scoring" if score >= 0.8 else "low_scoring"
                                ),
                                "query": row.get("query") or "",
                                "score": score,
                                "output": json.dumps(
                                    row.get("output") or {}, default=str
                                ),
                            }
                        )
                    if not records:
                        outcome["action"] = "no_mapped_labels"
                        continue
                    dataset_name = (
                        f"optimization-trigger-{tenant_id}-"
                        f"{now.strftime('%Y%m%d_%H%M%S')}"
                    )
                    await dataset_store.create_dataset(
                        name=dataset_name,
                        data=pd.DataFrame(records),
                        metadata={
                            "description": (
                                f"Annotation-feedback trigger for {tenant_id}: "
                                f"{agent_type}"
                            ),
                            "input_keys": ["agent", "category", "query"],
                            "output_keys": ["score", "output"],
                        },
                    )
                    agents = agent_type
                    trigger_dataset = dataset_name

                submitted = await submit_argo_optimization_workflow(
                    http_client=client,
                    argo_api_url=argo_url,
                    argo_namespace=argo_namespace,
                    tenant_id=tenant_id,
                    name_prefix=(
                        f"annotation-feedback-{agent_type.replace('_', '-')}-"
                        f"{now.strftime('%Y%m%d-%H%M%S')}"
                    ),
                    trigger_label="annotation-feedback",
                    workflow_template=workflow_template,
                    mode=mode,
                    lookback_hours=lookback_hours,
                    agents=agents,
                    trigger_dataset=trigger_dataset,
                )
                if submitted:
                    outcome["action"] = (
                        "recompile" if recompile else "thresholds_refresh"
                    )
                    last_optimization[agent_type] = now.isoformat()
                    # The Argo submit already spawned an optimization pod, so
                    # persist this agent's cooldown NOW — not only in the
                    # finally. If a later agent or the finally-save fails against
                    # the config store, an already-submitted agent must not be
                    # re-submitted (a duplicate pod) on the next tick.
                    state["last_optimization_at"] = last_optimization
                    _save_loop_state(config_manager, tenant_id, state)
                    if mode == "gateway-thresholds":
                        thresholds_refresh_submitted = True
                else:
                    outcome["action"] = "submit_failed"
            except Exception as e:
                logger.error(
                    "Annotation feedback step failed for %s: %r", agent_type, e
                )
                outcome = per_agent.setdefault(agent_type, {"annotations": 0})
                outcome["action"] = "error"
                outcome["error"] = repr(e)
    finally:
        state["last_feedback_run_at"] = now.isoformat()
        state["last_optimization_at"] = last_optimization
        _save_loop_state(config_manager, tenant_id, state)

    # A submit that FAILED (Argo/HTTP outage — submit_argo_optimization_workflow
    # returns falsy rather than raising) is as much a cycle failure as the
    # exception path: the optimization was never launched and the trigger
    # dataset is orphaned. Both must drive a non-zero exit so the cron surfaces
    # it, matching the --once forced path which exits 1 on the same outage.
    errored = sorted(
        agent
        for agent, v in per_agent.items()
        if v.get("action") in ("error", "submit_failed")
    )
    result = {
        "status": "completed_with_errors" if errored else "success",
        "agents": per_agent,
    }
    if errored:
        result["errored_agents"] = errored
    logger.info("Annotation feedback cycle complete: %s", result)
    return result


def _cycle_failed(result: dict) -> bool:
    """Exit-code contract for the cron: any errored agent → non-zero."""
    return bool(result.get("errored_agents"))


def _build_phoenix_provider(tenant_id: str, http_endpoint: str, grpc_endpoint: str):
    """Construct the PhoenixProvider the QualityMonitor's XGBoost gate reads.

    ``QualityMonitor._apply_training_decision_model`` runs only when the
    monitor holds a telemetry provider; this builds it on the deployment's
    Phoenix endpoints.
    """
    from cogniverse_telemetry_phoenix.provider import PhoenixProvider

    provider = PhoenixProvider()
    provider.initialize(
        {
            "tenant_id": tenant_id,
            "http_endpoint": http_endpoint,
            "grpc_endpoint": grpc_endpoint,
        }
    )
    logger.info(
        f"PhoenixProvider initialized for QualityMonitor "
        f"(tenant={tenant_id}, http={http_endpoint}, grpc={grpc_endpoint})"
    )
    return provider


async def _run_quality_monitor_iteration(
    monitor, tenant_id: str, runtime_url: str
) -> None:
    # The annotation-identification loop rides next to the quality monitor so
    # the runtime's in-memory worklist stays fed while the serving path runs.
    annotation_task = asyncio.create_task(_annotation_loop(tenant_id, runtime_url))
    try:
        await monitor.run()
    finally:
        annotation_task.cancel()
        with suppress(asyncio.CancelledError):
            await annotation_task
        await monitor.close()


def _answer_teacher(tenant_id: str, config_manager):
    """Builds the tenant's teacher LM, refusing when its endpoint is not
    serving; called once per live evaluation."""

    def build():
        from cogniverse_foundation.config.utils import get_config
        from cogniverse_runtime.optimization_cli import teacher_lm_or_raise

        return teacher_lm_or_raise(
            get_config(
                tenant_id=tenant_id, config_manager=config_manager
            ).get_llm_config()
        )

    return build


def main():
    parser = argparse.ArgumentParser(description="Cogniverse Quality Monitor")
    parser.add_argument("--tenant-id", required=True, help="Tenant ID to monitor")
    parser.add_argument(
        "--runtime-url",
        default="http://localhost:28000",
        help="Runtime API URL for running golden queries",
    )
    parser.add_argument(
        "--phoenix-url",
        default=None,
        help=(
            "Phoenix HTTP endpoint for span queries and dataset storage, used "
            "when TELEMETRY_HTTP_ENDPOINT is unset"
        ),
    )
    parser.add_argument(
        "--llm-base-url",
        required=True,
        help="OpenAI-compatible base URL of the LLM judge endpoint",
    )
    parser.add_argument(
        "--llm-model",
        required=True,
        help=(
            "LLM model name for LLM judge evaluations. Must match "
            "evaluators.llm_judge.model in config — pass the bare model id."
        ),
    )
    parser.add_argument(
        "--golden-dataset-path",
        default=None,
        help=(
            "One-shot seed for the tenant's golden set: read once at startup "
            "and uploaded as the golden_set_ground_truth blob when the tenant "
            "has none. Omit to seed nothing; the monitor then reports "
            "golden_set_missing until a golden set is uploaded."
        ),
    )
    parser.add_argument(
        "--argo-url",
        default=None,
        help="Argo server API URL (omit to disable auto-submission)",
    )
    parser.add_argument(
        "--argo-namespace",
        default="cogniverse",
        help="Kubernetes namespace for Argo workflows",
    )
    parser.add_argument(
        "--golden-interval",
        type=int,
        default=7200,
        help="Seconds between golden set evaluations (default: 2h)",
    )
    parser.add_argument(
        "--live-interval",
        type=int,
        default=14400,
        help="Seconds between live traffic evaluations (default: 4h)",
    )
    parser.add_argument(
        "--live-sample-count",
        type=int,
        default=20,
        help="Number of spans to sample per agent for live eval",
    )
    parser.add_argument(
        "--compare-answers-with-teacher",
        action="store_true",
        help=(
            "Also compare a sample of --live-sample-count written answers per "
            "live evaluation with the teacher's reply to the same request and "
            "have the teacher judge each part by part, two teacher calls per "
            "accepted answer. Needs a teacher endpoint "
            "that serves between optimization runs."
        ),
    )
    parser.add_argument(
        "--startup-timeout",
        type=float,
        default=300.0,
        help="Seconds to wait for the telemetry configuration store (default: 300)",
    )
    parser.add_argument(
        "--startup-poll-interval",
        type=float,
        default=2.0,
        help="Seconds between telemetry configuration readiness checks (default: 2)",
    )
    parser.add_argument(
        "--once",
        action="store_true",
        help=(
            "Run a single forced optimization cycle and exit. Used by Argo "
            "CronWorkflows for scheduled distillation. Bypasses the threshold "
            "check so distillation runs even when quality is stable."
        ),
    )
    parser.add_argument(
        "--annotation-cycle",
        action="store_true",
        help=(
            "Run a single annotation-identification cycle (flag spans needing "
            "human review and enqueue them on the runtime worklist) and exit."
        ),
    )
    parser.add_argument(
        "--annotation-feedback",
        action="store_true",
        help=(
            "Run a single annotation-feedback cycle (count accumulated human "
            "annotations per agent and submit compile workflows when the "
            "volume gates and cooldowns allow) and exit."
        ),
    )
    args = parser.parse_args()
    # One canonical tenant everywhere — the runtime keys span projects and
    # artifacts by the canonical form, so a bare chart value like "default"
    # must not fork a parallel tenant world.
    from cogniverse_core.common.tenant_utils import canonical_tenant_id
    from cogniverse_foundation.config.entrypoint_env import (
        resolve_library_env_defaults,
    )
    from cogniverse_runtime.entrypoint_env import (
        configure_runtime_library_defaults,
    )

    runtime_env = resolve_library_env_defaults()
    configure_runtime_library_defaults(runtime_env)
    telemetry_otlp_endpoint = runtime_env["telemetry_otlp_endpoint"]
    telemetry_http_endpoint = runtime_env["telemetry_http_endpoint"] or args.phoenix_url

    args.tenant_id = canonical_tenant_id(args.tenant_id)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )

    # Readers built via the telemetry manager (AnnotationStorage,
    # AnnotationAgent, dataset store) derive Phoenix's HTTP endpoint from
    # TELEMETRY_OTLP_ENDPOINT's host on the fixed :6006 port; point them at
    # --phoenix-url before any provider is constructed and cached.
    one_shot = bool(args.annotation_cycle or args.annotation_feedback)
    telemetry_manager = _wait_for_telemetry_manager(
        telemetry_otlp_endpoint=telemetry_otlp_endpoint,
        timeout_seconds=args.startup_timeout,
        poll_interval_seconds=args.startup_poll_interval,
        retry_forever=not one_shot,
    )
    missing_endpoints = [
        name
        for name, value in (
            ("TELEMETRY_OTLP_ENDPOINT", telemetry_otlp_endpoint),
            ("TELEMETRY_HTTP_ENDPOINT or --phoenix-url", telemetry_http_endpoint),
        )
        if not value
    ]
    if missing_endpoints:
        logger.error(
            "%s must name the deployment's Phoenix for the quality monitor",
            " and ".join(missing_endpoints),
        )
        sys.exit(2)
    telemetry_manager.config.provider_config["http_endpoint"] = telemetry_http_endpoint
    golden_queries = None
    if not one_shot and args.golden_dataset_path:
        with open(args.golden_dataset_path, encoding="utf-8") as golden_file:
            golden_queries = json.load(golden_file)

    from cogniverse_agents.optimizer.golden_set_ground_truth import (
        canonicalize_golden_set_ground_truth_rows,
    )
    from cogniverse_runtime.quality_monitor import QualityMonitor

    telemetry_provider = _build_phoenix_provider(
        tenant_id=args.tenant_id,
        http_endpoint=telemetry_http_endpoint,
        grpc_endpoint=telemetry_otlp_endpoint,
    )
    search_profiles: dict[str, str] = {}
    trigger_hold_store = None
    thresholds = None
    degraded_search = None
    answer_teacher = None
    if not one_shot:
        config_manager = _deployment_config_manager()
        trigger_hold_store = config_manager.store
        if args.compare_answers_with_teacher:
            answer_teacher = _answer_teacher(args.tenant_id, config_manager)
        rules = _load_automation_rules(args.tenant_id, config_manager)
        thresholds = _quality_thresholds(rules)
        degraded_search = rules.degraded_search
        search_profiles = _tenant_search_profiles(args.tenant_id, config_manager)
        if golden_queries is not None:
            asyncio.run(
                _seed_golden_set_blob(
                    telemetry_manager=telemetry_manager,
                    tenant_id=args.tenant_id,
                    golden_queries=golden_queries,
                )
            )
        else:
            golden_queries = asyncio.run(
                _golden_rows_for_readiness(
                    telemetry_manager=telemetry_manager,
                    tenant_id=args.tenant_id,
                )
            )
        _wait_for_runtime_ready(
            runtime_url=args.runtime_url,
            timeout_seconds=args.startup_timeout,
            poll_interval_seconds=args.startup_poll_interval,
        )
        if golden_queries:
            golden_queries = canonicalize_golden_set_ground_truth_rows(golden_queries)
        unprofiled = sorted(
            {row["modality"] for row in golden_queries or []} - set(search_profiles)
        )
        if golden_queries and unprofiled:
            logger.warning(
                "Tenant %s has no default profile selected for golden-set "
                "modalities %s; skipping the search readiness probe and "
                "golden-set evaluation.",
                args.tenant_id,
                unprofiled,
            )
        elif golden_queries:
            _wait_for_runtime_search(
                runtime_url=args.runtime_url,
                tenant_id=args.tenant_id,
                search_profiles=search_profiles,
                golden_queries=golden_queries,
                timeout_seconds=args.startup_timeout,
                poll_interval_seconds=args.startup_poll_interval,
            )
        else:
            logger.warning(
                "No golden set for tenant %s; skipping the search readiness probe. "
                "Upload one via %s.",
                args.tenant_id,
                GOLDEN_SET_UPLOAD_ROUTE,
            )

    workflow_template = _workflow_template_from_env()
    if args.argo_url and not workflow_template:
        logger.error(
            "%s is unset: an optimization Workflow submitted without it "
            "spawns a pod with no per-tenant mutex, no cpu/memory requests or "
            "limits and none of the backend, inference or LLM endpoints. Set "
            "it to the release's optimization-runner WorkflowTemplate.",
            OPTIMIZATION_WORKFLOW_TEMPLATE_ENV,
        )
        sys.exit(2)
    monitor_kwargs = dict(
        tenant_id=args.tenant_id,
        runtime_url=args.runtime_url,
        phoenix_http_endpoint=telemetry_http_endpoint,
        llm_base_url=args.llm_base_url,
        llm_model=args.llm_model,
        golden_dataset_path=args.golden_dataset_path,
        argo_api_url=args.argo_url,
        argo_namespace=args.argo_namespace,
        golden_eval_interval_seconds=args.golden_interval,
        live_eval_interval_seconds=args.live_interval,
        live_sample_count=args.live_sample_count,
        telemetry_provider=telemetry_provider,
        search_profiles=search_profiles,
        workflow_template=workflow_template,
        trigger_hold_store=trigger_hold_store,
        thresholds=thresholds,
        answer_teacher=answer_teacher,
        degraded_search=degraded_search,
    )
    monitor = QualityMonitor(**monitor_kwargs)

    if args.annotation_cycle:
        # One-shot annotation-identification pass for Argo CronWorkflows:
        # flag spans needing human review and feed the runtime worklist.
        logger.info(f"Running annotation cycle for tenant={args.tenant_id}")
        result = asyncio.run(
            run_annotation_cycle(tenant_id=args.tenant_id, runtime_url=args.runtime_url)
        )
        logger.info(f"Annotation cycle result: {result}")
        sys.exit(0)

    if args.annotation_feedback:
        # One-shot feedback pass for Argo CronWorkflows: accumulated human
        # annotations become compile submissions when gates + cooldowns allow.
        if not args.argo_url:
            logger.error("--annotation-feedback requires --argo-url")
            sys.exit(2)
        logger.info(f"Running annotation feedback cycle for tenant={args.tenant_id}")
        result = asyncio.run(
            run_annotation_feedback_cycle(
                tenant_id=args.tenant_id,
                argo_url=args.argo_url,
                argo_namespace=args.argo_namespace,
                workflow_template=workflow_template,
                telemetry_otlp_endpoint=telemetry_otlp_endpoint,
            )
        )
        logger.info(f"Annotation feedback result: {result}")
        sys.exit(1 if _cycle_failed(result) else 0)

    if args.once:
        # One-shot scheduled distillation for Argo CronWorkflows: force-build
        # a trigger from the current eval and submit it regardless of
        # thresholds, then exit cleanly so the CronWorkflow run completes.
        # close() must run in the SAME loop as the cycle — the monitor's
        # async clients are bound to it, and a second asyncio.run() raises
        # "Event loop is closed" after a fully successful cycle.
        logger.info(f"Running forced optimization cycle for tenant={args.tenant_id}")

        async def _cycle_and_close():
            try:
                return await monitor.force_optimization_cycle()
            finally:
                await monitor.close()

        result = asyncio.run(_cycle_and_close())
        logger.info(f"Forced cycle result: {result}")
        sys.exit(0 if result.get("status") == "ok" else 1)

    logger.info(
        f"Starting quality monitor for tenant={args.tenant_id} "
        f"(golden every {args.golden_interval}s, live every {args.live_interval}s)"
    )

    try:
        retry_delay_seconds = 1.0
        while True:
            try:
                asyncio.run(
                    _run_quality_monitor_iteration(
                        monitor, args.tenant_id, args.runtime_url
                    )
                )
            except Exception:
                logger.exception(
                    "Quality monitor loop crashed; retrying in %.1fs",
                    retry_delay_seconds,
                )
            else:
                logger.error(
                    "Quality monitor loop returned unexpectedly; retrying in %.1fs",
                    retry_delay_seconds,
                )
            time.sleep(retry_delay_seconds)
            retry_delay_seconds = min(retry_delay_seconds * 2, 60.0)
            monitor = QualityMonitor(**monitor_kwargs)
    except KeyboardInterrupt:
        logger.info("Quality monitor stopped by user")
        sys.exit(0)


if __name__ == "__main__":
    try:
        main()
    except ValueError as exc:
        # Configuration errors (e.g. BACKEND_URL unset) exit with a clean
        # one-line message instead of a traceback.
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)
