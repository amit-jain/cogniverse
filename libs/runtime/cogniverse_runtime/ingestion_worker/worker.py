"""Ingestion worker — claim jobs from Redis, run the pipeline, ack.

Runs as a long-lived process in the ingestor pod (``python -m
cogniverse_runtime.ingestion_worker.worker``). Each worker joins the
configured consumer group; Redis Streams + consumer groups guarantee
exclusive delivery so adding replicas just scales horizontally.

For each claimed job:
  1. Resolve the source URL via ``MediaLocator`` (s3://, http://, file://).
  2. Construct ``VideoIngestionPipeline`` against the right schema.
  3. Run ``pipeline.process_video_async``, publishing progress events
     to ``ingest:status:<ingest_id>`` as they arrive.
  4. On terminal: mark done in idempotency, decrement active counter,
     XACK the queue message.

Errors before durable content exists land as a terminal ``failed`` event and
are ACKed, except a failure on a service another attempt can reach (5xx,
refused connection, timeout): that lands as nonterminal ``retrying`` and
remains in the PEL until the reaper re-drives it or dead-letters it past
``reaper_max_deliveries``. Once content has been fed, a graph-stage error
lands as nonterminal ``retrying`` and remains in the PEL; ``reaper.py``
XAUTOCLAIMs it back to a live consumer and re-drives the stable document ids
until the graph completes.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import math
import os
import re
import signal
import socket
import threading
import uuid
from collections.abc import Awaitable, Callable
from functools import partial
from pathlib import Path
from typing import Optional

import redis.asyncio as aioredis

from cogniverse_core.common.tenant_utils import canonical_tenant_id
from cogniverse_core.ingestion.exceptions import describe_segment_failures
from cogniverse_core.redis_client import close_redis, get_redis
from cogniverse_core.registries.schema_deploy_lease import LeaseWaitTimeout
from cogniverse_foundation.config.inference_service import parse_inference_service_urls
from cogniverse_runtime.cluster_events import (
    CONFIG_EVENT_CHANNEL,
    CONFIG_EVENT_HANDLERS,
    ClusterEvents,
)
from cogniverse_runtime.ingestion_worker import idempotency, queue
from cogniverse_runtime.ingestion_worker.queue import IngestJob
from cogniverse_runtime.startup_wait import DependencyWaitAborted
from cogniverse_runtime.task_events import (
    INGESTION,
    RedisTaskEventQueue,
    TaskAlreadyExists,
    TaskEventStore,
    TaskEventsUnavailable,
)

logger = logging.getLogger(__name__)

GRAPH_PENDING_KEY_PREFIX = "ingest:graph-pending:"
GRAPH_REDRIVE_KEY_PREFIX = "ingest:graph-redrive:"


class JobDeadlineExceeded(Exception):
    """Pipeline exceeded the per-job wall-clock deadline.

    The claim heartbeat makes a hung job indistinguishable from a live one
    to the reaper, so this deadline is the only bound on "alive but stuck".
    """


class IngestPipelineError(RuntimeError):
    """A pipeline envelope reported ``status='failed'`` / ``'cancelled'``.

    ``process_video_async`` returns a failed-status dict rather than raising;
    raising routes it through the worker's failure path (``state='failed'``,
    no ``mark_done``).
    """


class TransientIngestFailure(IngestPipelineError):
    """The pipeline failed on a service another attempt can reach: it
    answered 5xx, refused the connection or timed out (a model service
    stopped for a teacher run, a pod restarting).

    Nonterminal: the job stays in the PEL and keeps its tenant slot and
    in-flight marker, and the reaper re-drives it until it completes or
    reaches ``reaper_max_deliveries``.
    """


class GraphStageIncomplete(RuntimeError):
    """Content is durable but its graph transaction has not completed.

    This state is retryable and nonterminal: clearing the submit marker or
    acknowledging the stream entry would strand content without its graph.
    """


async def _mark_graph_pending(redis: aioredis.Redis, job: IngestJob) -> None:
    """Persist the graph-stage marker before entering its system boundary."""
    await redis.set(f"{GRAPH_PENDING_KEY_PREFIX}{job.message_id}", job.ingest_id)


async def _clear_graph_pending(redis: aioredis.Redis, message_id: str) -> None:
    await redis.delete(
        f"{GRAPH_PENDING_KEY_PREFIX}{message_id}",
        f"{GRAPH_REDRIVE_KEY_PREFIX}{message_id}",
    )


async def _is_graph_pending(redis: aioredis.Redis, message_id: str) -> bool:
    return bool(await redis.exists(f"{GRAPH_PENDING_KEY_PREFIX}{message_id}"))


async def _server_time_ms(redis: aioredis.Redis) -> int:
    seconds, micros = await redis.time()
    return int(seconds) * 1000 + int(micros) // 1000


async def _note_graph_failure(
    redis: aioredis.Redis, job: IngestJob, cause: str
) -> None:
    """Record when and why the graph stage failed; the reaper schedules the
    next re-drive from this and clears it with the pending marker."""
    await redis.hset(
        f"{GRAPH_REDRIVE_KEY_PREFIX}{job.message_id}",
        mapping={"at_ms": await _server_time_ms(redis), "cause": cause},
    )


# An absolute filesystem path with at least one directory, not part of a URL.
_LOCAL_PATH = re.compile(r"(?<![\w.:/-])/(?:[^\s'\"(),;/]+/)+([^\s'\"(),;/]*)")


def _without_local_paths(text: str) -> str:
    """``text`` with every absolute path reduced to its file name.

    A status event's error reaches clients; where the worker localised the
    upload or kept its scratch is not theirs to see.
    """
    return _LOCAL_PATH.sub(r"\1", text)


def _raise_if_pipeline_failed(result: object) -> None:
    """Raise on a ``failed``/``cancelled`` status envelope. Statusless dicts
    (injectable test processors) are treated as success."""
    if isinstance(result, dict):
        status = result.get("status")
        if status in ("failed", "cancelled"):
            error = result.get("error") or f"pipeline reported status={status!r}"
            reasons = result.get("errors") or []
            if reasons:
                error = f"{error} [{describe_segment_failures(reasons)}]"
            if status == "failed" and result.get("transient") is True:
                raise TransientIngestFailure(str(error))
            raise IngestPipelineError(str(error))


class WorkerConfig:
    """All env-driven knobs in one place. Read once at startup."""

    def __init__(self) -> None:
        self.redis_url = os.environ.get("REDIS_URL")
        if not self.redis_url:
            raise RuntimeError("REDIS_URL must be set for the ingestion worker")
        self.inference_service_urls = parse_inference_service_urls(
            os.environ.get("INFERENCE_SERVICE_URLS")
        )
        self.consumer_group = os.environ.get("INGEST_CONSUMER_GROUP", "ingestors")
        self.consumer_id = os.environ.get(
            "INGEST_CONSUMER_ID", f"{socket.gethostname()}-{os.getpid()}"
        )
        self.idempotency_ttl = int(
            os.environ.get("INGEST_IDEMPOTENCY_TTL_SECONDS", "604800")
        )
        self.claim_block_ms = int(os.environ.get("INGEST_CLAIM_BLOCK_MS", "5000"))
        # Must be well below reaper_min_idle_ms: the heartbeat is what keeps
        # a live long-running job's PEL entry from looking abandoned.
        self.heartbeat_interval_s = int(
            os.environ.get("INGEST_HEARTBEAT_INTERVAL_SECONDS", "60")
        )
        self.reaper_enabled = os.environ.get(
            "INGEST_REAPER_ENABLED", "true"
        ).lower() in ("1", "true", "yes")
        self.reaper_interval_s = int(
            os.environ.get("INGEST_REAPER_INTERVAL_SECONDS", "60")
        )
        self.reaper_min_idle_ms = int(
            os.environ.get("INGEST_REAPER_MIN_IDLE_MS", "300000")
        )
        self.reaper_max_deliveries = int(
            os.environ.get("INGEST_REAPER_MAX_DELIVERIES", "5")
        )
        # Hard wall-clock cap per job. The claim heartbeat keeps a HUNG
        # pipeline's PEL entry fresh forever, so without this deadline a
        # processor stuck on a timeoutless await leaves the job "running"
        # and its tenant slot held until pod restart. Must exceed the
        # longest legitimate pipeline (long-video KG extraction runs ~40min
        # here); 0 disables.
        self.job_deadline_s = int(os.environ.get("INGEST_JOB_DEADLINE_SECONDS", "7200"))
        # Grace window for the first config-store read; after it the worker
        # logs one ERROR and keeps waiting rather than crash-looping.
        self.startup_grace_s = float(
            os.environ.get("INGEST_STARTUP_GRACE_SECONDS", "300")
        )
        self.graph_deadline_s = float(
            os.environ.get("INGEST_GRAPH_DEADLINE_SECONDS", "1800")
        )
        if not math.isfinite(self.graph_deadline_s) or self.graph_deadline_s <= 0:
            raise RuntimeError(
                "INGEST_GRAPH_DEADLINE_SECONDS must be positive and finite"
            )


def _media_config_from_defaults(
    runtime_defaults: dict[str, str | int | None],
) -> "object":
    """Build a MediaConfig from the resolved entrypoint defaults."""
    from cogniverse_core.common.media import MediaConfig

    minio_endpoint = runtime_defaults["minio_endpoint"]
    if not minio_endpoint:
        return MediaConfig()

    return MediaConfig.for_object_store(minio_endpoint)


def _validate_pipeline_cache_defaults() -> None:
    """Fail fast when the configured pipeline cache lacks MinIO settings."""
    from cogniverse_core.common.cache import require_s3_cache_backend_defaults
    from cogniverse_core.common.tenant_utils import SYSTEM_TENANT_ID
    from cogniverse_foundation.config.utils import (
        create_default_config_manager,
        get_config,
    )

    config_manager = create_default_config_manager()
    config = get_config(tenant_id=SYSTEM_TENANT_ID, config_manager=config_manager)
    cache_config_dict = config.get("pipeline_cache", {})
    if not cache_config_dict.get("enabled", False):
        return
    require_s3_cache_backend_defaults(cache_config_dict.get("backends", []))


_STARTUP_POLL_INTERVAL_S = 2.0


def _wait_for_startup_config(
    *,
    grace_s: float,
    retry_forever: bool = True,
    abort: Callable[[], bool] | None,
) -> None:
    """The worker's first config read, held open through a store outage.

    Same contract as the quality monitor's startup wait: WARNING per failed
    attempt inside ``grace_s``, one ERROR at the boundary, then keep
    retrying. ``abort`` is the shutdown flag, so SIGTERM ends the wait.
    """
    from cogniverse_runtime.startup_wait import wait_for_startup_dependency

    wait_for_startup_dependency(
        _validate_pipeline_cache_defaults,
        dependency="Ingestion worker configuration dependency",
        process="worker",
        timeout_seconds=grace_s,
        poll_interval_seconds=_STARTUP_POLL_INTERVAL_S,
        retry_forever=retry_forever,
        abort=abort,
        log=logger,
    )


_GRAPH_FACTORY_INSTALLED = False


def _build_worker_graph_factory(resolve_graph_backend, config_manager):
    from cogniverse_core.registries.backend_registry import leased_backend

    """Build the worker's per-tenant GraphManager factory.

    Same single-cold-build contract as ``main._build_graph_manager_factory``:
    ``get_or_set`` holds the cache lock across the build, so concurrent
    first-touches for a fresh tenant deploy + construct exactly once.

    The worker does not receive tenant deletes, so a writer reuses a cached
    manager only while the tenant's stored registry row says its
    ``knowledge_graph`` schema is deployed; once a delete dropped it, the
    next writer rebuilds the manager, deploying the schema again.
    """
    from cogniverse_agents.graph.graph_manager import GraphManager
    from cogniverse_core.common.tenant_utils import canonical_tenant_id
    from cogniverse_foundation.caching import TenantLRUCache

    _graph_managers: TenantLRUCache[GraphManager] = TenantLRUCache(capacity=64)
    # Serializes the deployed check and the rebuild of a dropped tenant's
    # manager, so concurrent writers rebuild it once.
    _refresh_lock = threading.Lock()

    def _schema_deployed(tenant_id: str) -> bool:
        with leased_backend(resolve_graph_backend) as graph_backend:
            return graph_backend.schema_registry.schema_exists(
                tenant_id, "knowledge_graph"
            )

    def _factory(tenant_id: str, deploy: bool = True) -> GraphManager:
        # ``deploy`` MUST be False on read-only paths: deploy_schema
        # triggers a Vespa redeploy that can drop another process's
        # just-fed rows mid-read. Read-built managers are not cached so
        # the first writer still deploys.
        tenant_id = canonical_tenant_id(tenant_id)

        def _build() -> GraphManager:
            if deploy:
                try:
                    with leased_backend(resolve_graph_backend) as graph_backend:
                        graph_backend.schema_registry.deploy_schema(
                            tenant_id=tenant_id, base_schema_name="knowledge_graph"
                        )
                except Exception as exc:  # noqa: BLE001 — log + degrade
                    # The common case is "schema already deployed"; the deploy
                    # call is idempotent at the Vespa convergence layer but the
                    # client wrapper can raise on transient transport errors
                    # or genuine schema validation failures. Log so a real
                    # failure is visible — first feed/query attempt will then
                    # surface the actual blocking error to the caller.
                    logger.warning(
                        "Knowledge-graph schema deploy for tenant %s raised "
                        "(treating as already-deployed; real error surfaces on "
                        "first feed/query): %s",
                        tenant_id,
                        exc,
                    )
            sys_cfg = config_manager.get_system_config()
            colbert_url = sys_cfg.inference_service_urls.get("colbert_pylate")
            gliner_url = sys_cfg.inference_service_urls.get("gliner")
            if not colbert_url:
                raise RuntimeError(
                    "knowledge_graph requires colbert_pylate in "
                    "INFERENCE_SERVICE_URLS. Available: "
                    f"{sorted(sys_cfg.inference_service_urls)}"
                )
            if not gliner_url:
                raise RuntimeError(
                    "knowledge_graph requires gliner in INFERENCE_SERVICE_URLS. "
                    f"Available: {sorted(sys_cfg.inference_service_urls)}"
                )
            with leased_backend(resolve_graph_backend) as graph_backend:
                schema_name = graph_backend.get_tenant_schema_name(
                    tenant_id, "knowledge_graph"
                )
            return GraphManager(
                backend_resolver=resolve_graph_backend,
                tenant_id=tenant_id,
                schema_name=schema_name,
                colbert_endpoint_url=colbert_url,
                gliner_inference_url=gliner_url,
            )

        if deploy:
            # get_or_set holds the cache lock across the build, so N
            # concurrent first-touches for a fresh tenant run deploy_schema
            # + the manager construction exactly once.
            with _refresh_lock:
                cached = _graph_managers.get(tenant_id)
                if cached is not None:
                    if _schema_deployed(tenant_id):
                        return cached
                    _graph_managers.pop(tenant_id)
                return _graph_managers.get_or_set(tenant_id, _build)
        cached = _graph_managers.get(tenant_id)
        if cached is not None:
            return cached
        return _build()

    return _factory


def _ensure_graph_manager_factory(config_manager, schema_loader) -> None:
    """Install the per-tenant GraphManager factory on the graph router
    so ``_extract_graph_per_segment`` can reach it during ingest.

    Idempotent — first call sets the factory, subsequent calls return
    immediately. Mirrors the per-tenant lazy-deploy pattern in
    ``main.py``: each tenant gets its own ``knowledge_graph_<tenant>``
    Vespa schema deployed on first access.
    """
    global _GRAPH_FACTORY_INSTALLED
    if _GRAPH_FACTORY_INSTALLED:
        return

    from cogniverse_core.common.tenant_utils import SYSTEM_TENANT_ID
    from cogniverse_core.registries.backend_registry import BackendRegistry
    from cogniverse_foundation.config.bootstrap import BootstrapConfig
    from cogniverse_runtime.routers import graph as graph_router

    bootstrap = BootstrapConfig.from_environment()

    def resolve_graph_backend():
        return BackendRegistry.get_instance().get_ingestion_backend(
            name=bootstrap.backend_type,
            tenant_id=SYSTEM_TENANT_ID,
            config={
                "backend": {
                    "url": bootstrap.backend_url,
                    "port": bootstrap.backend_port,
                }
            },
            config_manager=config_manager,
            schema_loader=schema_loader,
        )

    graph_router.set_graph_manager_factory(
        _build_worker_graph_factory(resolve_graph_backend, config_manager)
    )
    _GRAPH_FACTORY_INSTALLED = True


def _resolve_worker_llm_config(config_manager):
    """Resolve the worker-wide default ``llm_config.primary`` endpoint.

    Consults the system tenant's config (the worker default LM is
    process-wide, not per-tenant — per-tenant LMs are resolved at
    dispatch via ``routers.ingestion._resolve_tenant_llm_config``).
    Returns ``None`` when the config store has no primary endpoint or
    is unreachable, so the caller can fall back to env.
    """
    from cogniverse_core.common.tenant_utils import SYSTEM_TENANT_ID
    from cogniverse_foundation.config.unified_config import LLMEndpointConfig
    from cogniverse_foundation.config.utils import get_config

    try:
        cfg = get_config(tenant_id=SYSTEM_TENANT_ID, config_manager=config_manager)
        endpoint = cfg.get("llm_config", {}).get("primary")
    except Exception as exc:  # noqa: BLE001 — config store down ≠ worker down
        logger.warning(
            "Could not resolve llm_config.primary from the config store "
            "(falling back to LLM_ENDPOINT/LLM_MODEL env): %s",
            exc,
        )
        return None
    if not endpoint:
        return None
    return LLMEndpointConfig(**endpoint)


def _build_worker_lm(llm_config):
    """Build the worker-wide default LM (env fallback when None).

    Falls back to ``LLM_ENDPOINT`` + ``LLM_MODEL`` env (the same env vars
    the runtime pod uses) when the store has no primary endpoint. Either
    way the LM is built via ``create_budgeted_dspy_lm`` — the mandatory
    chokepoint for every dspy.LM construction, so every request is fitted to
    the window the endpoint serves. Returns ``None`` when neither source
    names an endpoint, so the caller binds nothing at all rather than
    binding a null LM over whatever DSPy already has.
    """
    from cogniverse_foundation.config.llm_factory import create_budgeted_dspy_lm
    from cogniverse_foundation.config.unified_config import LLMEndpointConfig
    from cogniverse_foundation.dspy.model_format import ensure_provider_prefix

    if llm_config is None:
        endpoint = os.environ.get("LLM_ENDPOINT")
        model = os.environ.get("LLM_MODEL")
        if not endpoint or not model:
            logger.warning(
                "No llm_config.primary in the config store and "
                "LLM_ENDPOINT / LLM_MODEL env not set — DSPy will be "
                "unconfigured and ClaimExtractor calls will raise "
                "'No LM is loaded'."
            )
            return None
        llm_config = LLMEndpointConfig(
            model=ensure_provider_prefix(model),
            api_base=endpoint.rstrip("/"),
            temperature=0.0,
        )
    lm = create_budgeted_dspy_lm(llm_config)
    logger.info(
        "DSPy LM built for worker: model=%s api_base=%s",
        llm_config.model,
        llm_config.api_base,
    )
    return lm


_WORKER_LM = None
_WORKER_LM_RESOLVED = False
_WORKER_LM_LOCK = threading.Lock()


def _worker_dspy_lm(config_manager):
    """The worker-wide default LM, resolved from the config store once per
    process.

    Blocking (config-store read), so callers offload it; the lock keeps
    concurrent first-touch jobs to a single resolve + build instead of one
    per job.
    """
    global _WORKER_LM, _WORKER_LM_RESOLVED

    with _WORKER_LM_LOCK:
        if not _WORKER_LM_RESOLVED:
            _WORKER_LM = _build_worker_lm(_resolve_worker_llm_config(config_manager))
            _WORKER_LM_RESOLVED = True
        return _WORKER_LM


async def _ensure_worker_dspy_lm(config_manager):
    """The worker default LM for the caller to bind around its job."""
    return await asyncio.to_thread(_worker_dspy_lm, config_manager)


def _prepare_job_context(service_urls: dict[str, str] | None, *, schemas_dir: Path):
    """Build the config manager + schema loader and install the per-tenant
    GraphManager factory (mirroring the one main.py installs for the API
    runtime, so the worker behaves identically).

    All of this is cold-start heavy — Vespa-backed config reads plus a
    schema deploy with convergence waits — so ``_default_processor`` runs it
    via ``asyncio.to_thread``. Inline on the worker loop it would block the
    ``add_signal_handler`` SIGTERM callback, turning graceful shutdown into
    a SIGKILL.
    """
    from cogniverse_core.schemas.filesystem_loader import FilesystemSchemaLoader
    from cogniverse_foundation.config.utils import create_default_config_manager

    config_manager = create_default_config_manager()

    # main.py bridges INFERENCE_SERVICE_URLS env → SystemConfig at API-
    # startup and persists to Vespa. The worker is a separate pod whose
    # SystemConfig read can race ahead of that write (or hit a Vespa
    # instance where main.py hasn't run since the deployment was
    # changed). Use the same validated explicit override in memory;
    # absence leaves persisted discovery unchanged. Local-only; no
    # Vespa persist (main.py remains authoritative).
    if service_urls is not None:
        config_manager.pin_inference_service_urls(service_urls)
    schema_loader = FilesystemSchemaLoader(schemas_dir)

    _ensure_graph_manager_factory(config_manager, schema_loader)
    return config_manager, schema_loader


async def _default_processor(
    job: IngestJob,
    *,
    service_urls: dict[str, str] | None,
    mark_graph_pending: Callable[[IngestJob], Awaitable[None]],
    graph_deadline_s: float,
    schemas_dir: Path,
    media_config: "object" | None = None,
) -> dict:
    """Production processor: localise the source, bind the worker's default
    LM for the job, and run the pipeline + per-segment KG extraction under
    that binding.

    The LM is bound with ``dspy.context``, not ``dspy.configure``: the
    ambient binding belongs to whichever async task configured it first and
    raises for every other task, so a per-job binding is the only shape that
    works in a process where anything else has configured DSPy. The binding
    lives in a ContextVar, so it reaches the ``to_thread`` offloads and
    gathered subtasks the KG pass runs its ClaimExtractor calls in. With no
    endpoint resolvable, nothing is bound and DSPy keeps whatever it had.
    """
    import dspy

    from cogniverse_core.common.media import MediaConfig, MediaLocator

    if media_config is None:
        media_config = MediaConfig()
    locator = MediaLocator(tenant_id=job.tenant_id, config=media_config)
    local_path = await asyncio.to_thread(locator.localize, job.source_url)

    config_manager, schema_loader = await asyncio.to_thread(
        _prepare_job_context, service_urls, schemas_dir=schemas_dir
    )
    worker_lm = await _ensure_worker_dspy_lm(config_manager)
    binding = (
        dspy.context(lm=worker_lm)
        if worker_lm is not None
        else contextlib.nullcontext()
    )

    with binding:
        return await _ingest_and_extract_graph(
            job,
            local_path=local_path,
            config_manager=config_manager,
            schema_loader=schema_loader,
            mark_graph_pending=mark_graph_pending,
            graph_deadline_s=graph_deadline_s,
        )


async def _ingest_and_extract_graph(
    job: IngestJob,
    *,
    local_path,
    config_manager,
    schema_loader,
    mark_graph_pending: Callable[[IngestJob], Awaitable[None]],
    graph_deadline_s: float,
) -> dict:
    """Run the VideoIngestionPipeline over the localised file, then the
    per-segment KG extraction + back-ref PATCH so the graph state lands
    alongside the content documents. Returns the pipeline's result dict
    augmented with the graph counts; the worker passes it to ``_summarise``
    for the status event payload.

    Runs under the caller's DSPy LM binding — every LM-backed step below
    reads it, directly or from a thread the binding's ContextVar reaches.
    """
    from cogniverse_runtime.ingestion.pipeline import VideoIngestionPipeline
    from cogniverse_runtime.ingestion_worker import minio_client

    original_filename = await asyncio.to_thread(
        minio_client.get_original_filename, job.source_url
    )
    # The graph stage's face pipeline reads the keyframe images the pipeline
    # wrote, so the run's scratch is kept until the graph stage ends.
    pipeline = VideoIngestionPipeline(
        tenant_id=job.tenant_id,
        config_manager=config_manager,
        schema_loader=schema_loader,
        schema_name=job.profile,
        retain_job_scratch=True,
    )
    pipeline.original_filename = original_filename
    try:
        return await _run_pipeline_and_graph(
            job,
            pipeline=pipeline,
            local_path=local_path,
            config_manager=config_manager,
            mark_graph_pending=mark_graph_pending,
            graph_deadline_s=graph_deadline_s,
        )
    finally:
        await asyncio.to_thread(pipeline.release_retained_scratch)


async def _run_pipeline_and_graph(
    job: IngestJob,
    *,
    pipeline,
    local_path,
    config_manager,
    mark_graph_pending: Callable[[IngestJob], Awaitable[None]],
    graph_deadline_s: float,
) -> dict:
    from cogniverse_runtime.routers.ingestion import _extract_graph_per_segment

    # Process the already-localized file, but record job.source_url (s3://…) as
    # the canonical source_url on every indexed document — answer-time keyframe
    # resolution derives the object-store bucket from it. Passing source_uri
    # keeps the caller's object-store-configured localize as the single
    # download, without depending on the pipeline's locator config.
    pipeline_envelope = await pipeline.process_video_async(
        Path(local_path), source_uri=job.source_url
    )
    # The pipeline may already have fed content. Commit the marker before any
    # transformation or graph work so every later crash is resumable.
    try:
        await mark_graph_pending(job)
    except asyncio.CancelledError as exc:
        raise GraphStageIncomplete(
            f"graph marker write was interrupted after content feed for ingest "
            f"{job.ingest_id}"
        ) from exc
    except Exception as exc:
        raise GraphStageIncomplete(
            f"graph marker write failed after content feed for ingest {job.ingest_id}"
        ) from exc

    # process_video_async wraps the strategy outputs under
    # envelope["results"] (alongside top-level status/error/timing
    # fields). Unwrap that nested dict before passing to the graph
    # extractor — _iter_segments_for_graph reads keyframes/transcript/
    # descriptions from the top level of whatever dict it receives.
    if isinstance(pipeline_envelope, dict) and "results" in pipeline_envelope:
        processing_results = dict(pipeline_envelope.get("results") or {})
        processing_results.setdefault("video_id", pipeline_envelope.get("video_id"))
    else:
        processing_results = pipeline_envelope or {}

    # Tag schema_name + video_id so _write_backrefs_to_content can
    # derive (schema, doc_id) per segment without needing a top-level
    # fed_documents list. The schema name follows the convention
    # <profile>_<tenant_sanitised> applied by the pipeline's Vespa
    # client.
    safe_tenant = job.tenant_id.replace(":", "_")
    processing_results.setdefault("__schema_name__", f"{job.profile}_{safe_tenant}")
    processing_results.setdefault("__video_id__", processing_results.get("video_id"))

    # Stable document ids make graph and back-reference writes safe to retry.
    source_doc_id = processing_results.get("video_id") or job.ingest_id
    loop = asyncio.get_running_loop()
    try:
        # The limit restarts with every finished piece of text: it stops a hung
        # extraction, not a long document that keeps advancing.
        async with asyncio.timeout(graph_deadline_s) as limit:
            graph_counts = await _extract_graph_per_segment(
                processing_results=processing_results,
                source_doc_id=source_doc_id,
                tenant_id=job.tenant_id,
                config_manager=config_manager,
                on_progress=lambda: limit.reschedule(loop.time() + graph_deadline_s),
            )
    except asyncio.CancelledError as exc:
        raise GraphStageIncomplete(
            f"graph extraction was interrupted for ingest {job.ingest_id}"
        ) from exc
    except Exception as exc:
        # A timeout raised inside the stage, such as a schema deploy waiting
        # out a peer's lease, is a failed attempt, not this limit.
        if isinstance(exc, TimeoutError) and limit.expired():
            raise GraphStageIncomplete(
                f"graph extraction made no progress for {graph_deadline_s:g}s "
                f"for ingest {job.ingest_id}"
            ) from None
        raise GraphStageIncomplete(
            f"graph extraction failed for ingest {job.ingest_id}: "
            f"{type(exc).__name__}: {exc}"
        ) from exc

    processing_results["graph_nodes"] = graph_counts.get("nodes_upserted", 0)
    processing_results["graph_edges"] = graph_counts.get("edges_upserted", 0)
    processing_results["graph_failed"] = graph_counts.get("graph_failed", 0)
    processing_results["claim_segments_failed"] = graph_counts.get(
        "claim_segments_failed", 0
    )
    if processing_results["graph_failed"]:
        raise GraphStageIncomplete(
            f"graph extraction left {processing_results['graph_failed']} failed "
            f"writes for ingest {job.ingest_id}"
        )

    # Re-attach graph counts onto the original envelope the caller's
    # _summarise reads from (so /ingestion/{id}/status surfaces them).
    if isinstance(pipeline_envelope, dict):
        pipeline_envelope["graph_nodes"] = processing_results.get("graph_nodes", 0)
        pipeline_envelope["graph_edges"] = processing_results.get("graph_edges", 0)
        pipeline_envelope["graph_failed"] = processing_results.get("graph_failed", 0)
        pipeline_envelope["claim_segments_failed"] = processing_results.get(
            "claim_segments_failed", 0
        )
        return pipeline_envelope
    return processing_results


async def _claim_heartbeat(
    redis: aioredis.Redis,
    job: IngestJob,
    config: WorkerConfig,
    stop: asyncio.Event,
) -> None:
    """Keep the claimed entry's PEL idle clock fresh while the pipeline runs.

    Without this, any job whose pipeline outlives ``reaper_min_idle_ms``
    is XAUTOCLAIMed away mid-processing and re-driven concurrently: the
    pipeline runs twice, the tenant counter double-decrements, and after
    enough reclaims a legitimately long video is dead-lettered as poison.
    Best-effort: a failed refresh retries next interval; if Redis is down
    the pipeline's own Redis calls fail first.
    """
    while True:
        with contextlib.suppress(asyncio.TimeoutError):
            await asyncio.wait_for(stop.wait(), timeout=config.heartbeat_interval_s)
        if stop.is_set():
            return
        try:
            await queue.refresh_claim(
                redis, config.consumer_group, config.consumer_id, job.message_id
            )
        except Exception:
            logger.warning(
                "Claim heartbeat failed for %s; retrying next interval",
                job.ingest_id,
                exc_info=True,
            )


# The task event store this worker process holds its jobs' task leases on
# and takes their cancellations from; ``run`` installs it.
_task_events: Optional[TaskEventStore] = None


async def _attach_task(job: IngestJob) -> Optional[RedisTaskEventQueue]:
    """Lease the job's ingestion task to this process while it runs.

    The queue, not the task, owns the job: a task the store cannot record is
    logged and the job runs without a lease, listed again once the store
    answers.
    """
    if _task_events is None:
        return None
    try:
        return await _task_events.attach(
            INGESTION, job.ingest_id, canonical_tenant_id(job.tenant_id)
        )
    except (TaskEventsUnavailable, TaskAlreadyExists) as exc:
        logger.warning(
            "Ingest job %s runs without its task lease: %s (cause: %r)",
            job.ingest_id,
            exc,
            exc.__cause__,
        )
        return None


async def _settle(
    redis: aioredis.Redis, job: IngestJob, config: WorkerConfig, event: dict
) -> None:
    """End a claimed job with its terminal ``event``.

    The event is stored as the job's settlement before any cleanup runs, so a
    worker that dies or loses Redis anywhere after this point leaves an entry
    the reaper settles from that event without re-running the job.
    """
    await queue.record_settlement(redis, job, event, ttl_seconds=config.idempotency_ttl)
    await _finish_settlement(redis, job, config, event)


async def _finish_settlement(
    redis: aioredis.Redis, job: IngestJob, config: WorkerConfig, event: dict
) -> bool:
    """Run the job's idempotent cleanup, then publish ``event`` with its
    record, release the tenant slot and ack in one step
    (``queue.settle_terminal_status``).

    Cleanup steps are each best-effort and safe to repeat; a failed one is
    named on the event's ``cleanup_error``. Returns False when another
    consumer settled the job first.
    """
    steps = []
    if event["state"] == "complete":
        steps.append(
            (
                "mark_done",
                lambda: idempotency.mark_done(
                    redis,
                    job.sha,
                    job.ingest_id,
                    ttl_seconds=config.idempotency_ttl,
                    tenant_id=job.tenant_id,
                ),
            )
        )
    steps.append(("clear_inflight", lambda: idempotency.clear_inflight(redis, job.sha)))
    steps.append(
        ("clear_graph_pending", lambda: _clear_graph_pending(redis, job.message_id))
    )
    cleanup_errors: list = []
    for name, step in steps:
        try:
            await step()
        except Exception as exc:
            logger.exception(
                "Cleanup step %s failed for %s; continuing with remaining steps",
                name,
                job.ingest_id,
            )
            cleanup_errors.append(f"{name}: {exc}")
    if cleanup_errors:
        event = {
            **event,
            "cleanup_error": _without_local_paths("; ".join(cleanup_errors)),
        }
    settled = await queue.settle_terminal_status(
        redis,
        config.consumer_group,
        job,
        event,
        record_ttl_seconds=config.idempotency_ttl,
    )
    if not settled:
        logger.info("Ingest job %s was already settled", job.ingest_id)
    return settled


async def _settle_cancelled(
    redis: aioredis.Redis, job: IngestJob, config: WorkerConfig, reason: str | None
) -> None:
    """End a job cancelled before it started with its ``cancelled`` terminal
    event, releasing what its submit held."""
    await _settle(
        redis,
        job,
        config,
        {"state": "cancelled", "ingest_id": job.ingest_id, "reason": reason},
    )
    logger.info("Ingest job %s cancelled before it started", job.ingest_id)


async def _process_job(
    redis: aioredis.Redis,
    job: IngestJob,
    config: WorkerConfig,
    *,
    processor,
    telemetry_otlp_endpoint: str | None = None,
) -> None:
    """Run one job, its ingestion task leased to this process while it runs.

    A job whose task was cancelled before it started settles as
    ``cancelled`` without running; a cancellation that arrives once it runs
    lets its one video finish.
    """
    lease = await _attach_task(job)
    try:
        if lease is not None and lease.cancellation_token.is_cancelled:
            await _settle_cancelled(redis, job, config, lease.cancellation_token.reason)
            return
        await _run_job(
            redis,
            job,
            config,
            processor=processor,
            telemetry_otlp_endpoint=telemetry_otlp_endpoint,
        )
    finally:
        if lease is not None:
            lease.release()


async def _run_job(
    redis: aioredis.Redis,
    job: IngestJob,
    config: WorkerConfig,
    *,
    processor,
    telemetry_otlp_endpoint: str | None = None,
) -> None:
    """Run one job end-to-end and publish events for every state
    change. A terminal outcome settles through ``_settle``; a graph-stage
    failure is nonterminal and retains the PEL entry for an idempotent
    re-drive.

    ``processor`` is injectable for tests that don't need the full
    Vespa+ColPali stack — production uses ``_default_processor``.

    The terminal event publishes in the same step that releases the tenant
    slot and acks, after mark_done and clear_inflight, so when an SSE watcher
    observes ``state=complete|partial|failed`` the active counter, the
    idempotency record and the queue PEL are already settled.
    """
    from cogniverse_foundation.telemetry.manager import get_telemetry_manager

    retrying = False
    transient = False
    terminal_event: dict
    # The heartbeat starts before ANY other work: telemetry cold init and
    # the running publish can stall, and the claim must never look
    # abandoned while this coroutine owns the job.
    stop_heartbeat = asyncio.Event()
    heartbeat = asyncio.create_task(
        _claim_heartbeat(redis, job, config, stop_heartbeat)
    )
    # Outer span wraps the full job lifecycle (processor + cleanup +
    # status publish). component=pipeline so the TelemetryLevel filter
    # admits at DETAILED+. Errors propagate into the span via the
    # contextmanager's try/yield/except path.
    try:
        tm = get_telemetry_manager(otlp_endpoint=telemetry_otlp_endpoint)
        await queue.publish_status(
            redis,
            job.ingest_id,
            {
                "state": "running",
                "ingest_id": job.ingest_id,
                "consumer_id": config.consumer_id,
            },
            tenant_id=job.tenant_id,
        )
        with tm.span(
            "pipeline.worker.process_job",
            tenant_id=job.tenant_id,
            component="pipeline",
            attributes={
                "job.id": job.ingest_id,
                "job.source_url": getattr(job, "source_url", "") or "",
                "job.profile": getattr(job, "profile", "") or "",
                "job.consumer_id": config.consumer_id,
            },
        ) as job_span:
            try:
                if config.job_deadline_s > 0:
                    try:
                        result = await asyncio.wait_for(
                            processor(job), timeout=config.job_deadline_s
                        )
                    except LeaseWaitTimeout:
                        # A schema deploy inside the job waited out a peer's
                        # deploy lease; the job failed, it did not hit its
                        # wall-clock deadline.
                        raise
                    except TimeoutError:
                        raise JobDeadlineExceeded(
                            f"job exceeded the {config.job_deadline_s}s "
                            "wall-clock deadline"
                        ) from None
                else:
                    result = await processor(job)
                _raise_if_pipeline_failed(result)
                if isinstance(result, dict) and result.get("status") == "partial":
                    # Some segments are indexed; the rest are named. Not
                    # recorded as done, so the same bytes can ingest again.
                    terminal_event = {
                        "state": "partial",
                        "ingest_id": job.ingest_id,
                        "error": _without_local_paths(str(result.get("error"))),
                        "error_type": "PartialIngestion",
                        "result": _summarise(result),
                    }
                    job_span.set_attribute("job.outcome", "partial")
                else:
                    terminal_event = {
                        "state": "complete",
                        "ingest_id": job.ingest_id,
                        "result": _summarise(result),
                    }
                    job_span.set_attribute("job.outcome", "success")
            except GraphStageIncomplete as exc:
                logger.warning(
                    "Ingest job %s left its graph stage incomplete; it stays "
                    "pending for retry",
                    job.ingest_id,
                    exc_info=True,
                )
                retrying = True
                terminal_event = {
                    "state": "retrying",
                    "ingest_id": job.ingest_id,
                    "error": _without_local_paths(str(exc)),
                    "error_type": type(exc).__name__,
                }
                job_span.set_attribute("job.outcome", "retrying")
                job_span.set_attribute("job.error_type", type(exc).__name__)
            except TransientIngestFailure as exc:
                logger.warning(
                    "Ingest job %s failed on a service another attempt can "
                    "reach; it stays pending for the reaper: %s",
                    job.ingest_id,
                    exc,
                )
                transient = True
                terminal_event = {
                    "state": "retrying",
                    "ingest_id": job.ingest_id,
                    "error": _without_local_paths(str(exc)),
                    "error_type": type(exc).__name__,
                }
                job_span.set_attribute("job.outcome", "retrying")
                job_span.set_attribute("job.error_type", type(exc).__name__)
            except Exception as exc:
                logger.exception("Ingest job %s failed", job.ingest_id)
                # Guard str(exc): an exception whose __str__ itself raises would
                # otherwise propagate here before terminal_event is built, so no
                # failed terminal is published and the cleanup below never runs —
                # the client sees "running" until the reaper dead-letters it and
                # the tenant slot leaks for the active-counter TTL.
                try:
                    error_text = str(exc)
                except Exception:
                    error_text = f"<unprintable {type(exc).__name__}>"
                terminal_event = {
                    "state": "failed",
                    "ingest_id": job.ingest_id,
                    "error": _without_local_paths(error_text),
                    "error_type": type(exc).__name__,
                }
                job_span.set_attribute("job.outcome", "failed")
                job_span.set_attribute("job.error_type", type(exc).__name__)
    finally:
        stop_heartbeat.set()
        await heartbeat

    if transient:
        await queue.publish_status(
            redis, job.ingest_id, terminal_event, tenant_id=job.tenant_id
        )
        return

    if retrying:
        # _default_processor writes this before entering the graph boundary.
        # Repeating it here makes injected processors obey the same state
        # machine and closes the exception-to-status-publish crash window.
        await _mark_graph_pending(redis, job)
        await _note_graph_failure(redis, job, terminal_event["error"])
        await queue.publish_status(
            redis, job.ingest_id, terminal_event, tenant_id=job.tenant_id
        )
        return

    await _settle(redis, job, config, terminal_event)


def _summarise(pipeline_result: dict) -> dict:
    """Trim the pipeline result to a small JSON-serialisable payload
    suitable for the status stream. The full result lives in Vespa /
    Phoenix; the event stream is for progress UX, not data transfer."""
    if not isinstance(pipeline_result, dict):
        return {"raw_type": type(pipeline_result).__name__}
    # ``schema_name``/``tenant_id`` are not in the pipeline envelope (callers
    # merge them from the job context); ``duration`` is the actual key
    # (the previous ``duration_seconds`` read was always missing).
    out = {
        k: pipeline_result.get(k)
        for k in ("video_id", "duration", "source_url")
        if k in pipeline_result
    }
    results = pipeline_result.get("results", {})
    if isinstance(results, dict):
        keyframe_list = results.get("keyframes")
        if isinstance(keyframe_list, list):
            out["keyframes"] = len(keyframe_list)
        elif isinstance(keyframe_list, dict):
            out["keyframes"] = len(keyframe_list.get("keyframes", []))
        else:
            out["keyframes"] = 0

        embeddings = results.get("embeddings")
        if isinstance(embeddings, dict):
            out["documents_fed"] = embeddings.get("documents_fed", 0)
        else:
            out["documents_fed"] = 0

        chunks = out["documents_fed"] or out["keyframes"]
        if not chunks:
            chunks = sum(
                len(v.get("chunks", []))
                for v in results.values()
                if isinstance(v, dict)
            )
        out["chunks"] = chunks
        transcript = results.get("transcript")
        if isinstance(transcript, dict) and "dropped_chunks" in transcript:
            out["transcript_dropped_chunks"] = transcript["dropped_chunks"]
    # Carry the worker's per-segment KG counts to the terminal event so the
    # wait=true route surfaces the real graph size instead of re-extracting.
    for k in ("graph_nodes", "graph_edges"):
        if k in pipeline_result:
            out[k] = pipeline_result.get(k, 0)
    if "claim_segments_failed" in pipeline_result:
        out["claim_segments_failed"] = pipeline_result.get("claim_segments_failed", 0)
    if pipeline_result.get("status") == "partial":
        out["segment_errors"] = [
            {**failure, "error": _without_local_paths(failure["error"])}
            for failure in pipeline_result.get("errors") or []
        ]
    return out


async def _claim_loop(
    redis: aioredis.Redis,
    config: WorkerConfig,
    stop: asyncio.Event,
    *,
    processor,
    telemetry_otlp_endpoint: str | None = None,
) -> None:
    await queue.ensure_consumer_group(redis, config.consumer_group)
    while not stop.is_set():
        try:
            jobs = await queue.claim(
                redis,
                config.consumer_group,
                config.consumer_id,
                terminal_ttl_seconds=config.idempotency_ttl,
                block_ms=config.claim_block_ms,
                count=1,
            )
        except Exception as exc:
            logger.exception("claim failed; backing off: %s", exc)
            await asyncio.sleep(2.0)
            continue

        for job in jobs:
            if stop.is_set():
                break
            try:
                await _process_job(
                    redis,
                    job,
                    config,
                    processor=processor,
                    telemetry_otlp_endpoint=telemetry_otlp_endpoint,
                )
            except Exception:
                # Status-publish/telemetry blips escape the per-job guard;
                # they must not kill the consumer. Leave the entry in the
                # PEL for the reaper and keep serving, mirroring the claim
                # guard above.
                logger.exception(
                    "processing %s crashed; leaving it to the reaper",
                    getattr(job, "ingest_id", "?"),
                )
                await asyncio.sleep(2.0)


def config_event_subscriber(redis_url: str, consumer_id: str) -> ClusterEvents:
    """This worker process's subscription to the config events channel: a
    config or backend profile written through the runtime is dropped from
    what the process holds before the write answers."""
    return ClusterEvents(
        redis_url,
        f"ingestion:{consumer_id}:{os.getpid()}:{uuid.uuid4().hex[:8]}",
        CONFIG_EVENT_HANDLERS,
        channel=CONFIG_EVENT_CHANNEL,
    )


async def run(
    stop: Optional[asyncio.Event] = None,
    processor=None,
) -> None:
    """Worker entry. Pass an ``asyncio.Event`` to drive shutdown from
    a test; production uses signal handlers below."""
    logging.basicConfig(
        level=os.environ.get("LOG_LEVEL", "INFO"),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    from cogniverse_foundation.config.entrypoint_env import (
        resolve_library_env_defaults,
    )
    from cogniverse_runtime.entrypoint_env import (
        configure_runtime_library_defaults,
    )

    runtime_defaults = resolve_library_env_defaults()
    configure_runtime_library_defaults(runtime_defaults)
    telemetry_otlp_endpoint = runtime_defaults["telemetry_otlp_endpoint"]
    # Every path that builds the telemetry manager exports to the deployment's
    # Phoenix, the reaper's re-drive of an orphaned job included: after a
    # restart it is the first job this process runs.
    from cogniverse_foundation.telemetry.manager import configure_telemetry_endpoints

    configure_telemetry_endpoints(
        otlp_endpoint=telemetry_otlp_endpoint,
        http_endpoint=runtime_defaults["telemetry_http_endpoint"],
    )
    media_config = _media_config_from_defaults(runtime_defaults)
    schemas_dir = Path(os.environ.get("COGNIVERSE_SCHEMAS_DIR", "configs/schemas"))
    config = WorkerConfig()
    if stop is None:
        stop = asyncio.Event()
        _install_signal_handlers(stop)
    try:
        await asyncio.to_thread(
            _wait_for_startup_config,
            grace_s=config.startup_grace_s,
            abort=stop.is_set,
        )
    except DependencyWaitAborted as aborted:
        logger.info(
            "Worker %s stopping before startup: %s", config.consumer_id, aborted
        )
        return

    config_events = config_event_subscriber(config.redis_url, config.consumer_id)
    await config_events.start()
    try:
        redis = await get_redis(config.redis_url)
        global _task_events
        _task_events = TaskEventStore(redis)
        _task_events.start()
        if processor is None:
            processor = partial(
                _default_processor,
                service_urls=config.inference_service_urls,
                mark_graph_pending=partial(_mark_graph_pending, redis),
                graph_deadline_s=config.graph_deadline_s,
                schemas_dir=schemas_dir,
                media_config=media_config,
            )
        logger.info(
            "Worker %s started: group=%s redis=%s reaper=%s",
            config.consumer_id,
            config.consumer_group,
            config.redis_url,
            "on" if config.reaper_enabled else "off",
        )
        reaper_task = None
        try:
            if config.reaper_enabled:
                from cogniverse_runtime.ingestion_worker.reaper import reaper_loop

                reaper_task = asyncio.create_task(
                    reaper_loop(redis, config, stop, processor=processor)
                )
            await _claim_loop(
                redis,
                config,
                stop,
                processor=processor,
                telemetry_otlp_endpoint=telemetry_otlp_endpoint,
            )
        finally:
            logger.info("Worker %s stopping", config.consumer_id)
            if reaper_task is not None:
                reaper_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await reaper_task
            await _task_events.close()
            _task_events = None
            await close_redis()
    finally:
        await config_events.close()


def _install_signal_handlers(stop: asyncio.Event) -> None:
    loop = asyncio.get_event_loop()
    for sig in (signal.SIGTERM, signal.SIGINT):
        try:
            loop.add_signal_handler(sig, stop.set)
        except NotImplementedError:
            # Windows / some embedded loops don't support signal handlers.
            pass


if __name__ == "__main__":
    # ``-m`` runs this file a second time as ``__main__``; drive the imported
    # module so the reaper and the processor share one ``GraphStageIncomplete``.
    from cogniverse_runtime.ingestion_worker.worker import run as _run

    asyncio.run(_run())
