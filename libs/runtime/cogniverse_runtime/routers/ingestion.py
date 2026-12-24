"""Ingestion endpoints - unified interface for content ingestion."""

import asyncio
import logging
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional

from fastapi import (
    APIRouter,
    BackgroundTasks,
    Depends,
    File,
    Form,
    HTTPException,
    Query,
    UploadFile,
)
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from cogniverse_agents.graph.doc_extractor import split_text
from cogniverse_agents.graph.graph_schema import (
    CLAIM_SEGMENT_MODALITIES,
    DOCUMENT_MODALITY,
    OCR_MODALITY,
    TRANSCRIPT_MODALITY,
    VLM_MODALITY,
    Mention,
    Node,
    normalize_name,
)
from cogniverse_core.common.tenant_utils import (
    canonical_tenant_id,
    require_tenant_id,
)
from cogniverse_core.ingestion.exceptions import describe_segment_failures
from cogniverse_core.registries.backend_registry import BackendRegistry, leased_backend
from cogniverse_foundation.config.manager import ConfigManager
from cogniverse_foundation.config.utils import (
    get_config,
    resolve_default_profiles,
)
from cogniverse_runtime.admin.tenant_manager import assert_tenant_exists
from cogniverse_runtime.http_errors import failure_response
from cogniverse_runtime.ingestion_jobs import (
    IngestionJobStore,
    IngestionJobStoreUnavailableError,
)
from cogniverse_runtime.task_events import (
    INGESTION,
    RedisTaskEventQueue,
    TaskEventStore,
    TaskEventsUnavailable,
)
from cogniverse_sdk.interfaces.schema_loader import SchemaLoader

logger = logging.getLogger(__name__)

router = APIRouter()

# Cap an upload so a single request can't exhaust the pod's memory. Generous
# enough for long videos; oversized uploads are rejected with 413 before the
# whole body is buffered.
MAX_UPLOAD_BYTES = 5 * 1024**3  # 5 GiB
_UPLOAD_CHUNK = 8 * 1024 * 1024  # 8 MiB

# A waited upload sends nothing until its reply, and a proxy closes a silent
# connection: k3d's load balancer and the chart's ingress after 600 s. The
# reply goes out a minute earlier.
MAX_UPLOAD_WAIT_S = 540

# How many text pieces each KG pass has in flight. The claim model batches, so
# eight pieces finish six times as many a minute as one (37 against 6). The
# name service runs one model on CPU and finishes fewer the more it is sent at
# once (57 a minute one by one, 35 at eight).
_KG_NAMES_CONCURRENCY = 1
_KG_CLAIMS_CONCURRENCY = 8

# Wraps the whole per-segment KG pass. Every span the claim extractor emits
# below it — including the promoted recursive-LM run — hangs off this one.
KG_EXTRACT_SPAN_NAME = "pipeline.kg.extract_per_segment"


async def _read_capped(file: UploadFile, max_bytes: int) -> bytes:
    """Read an upload into memory, aborting with 413 once it exceeds
    ``max_bytes`` so an unbounded body cannot OOM the pod."""
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = await file.read(_UPLOAD_CHUNK)
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            raise HTTPException(
                status_code=413,
                detail=f"Upload exceeds the {max_bytes} byte limit.",
            )
        chunks.append(chunk)
    return b"".join(chunks)


class _InvalidUploadProfile(ValueError):
    pass


class _UploadProfileConfigurationError(RuntimeError):
    pass


class _NoDefaultUploadProfile(ValueError):
    """No profile was named and the tenant selected no default profile for
    the upload's content type."""


class _UnreadableUpload(ValueError):
    """The upload is not a file the profile's pipeline reads."""


def _files_read_by(profile_name: str, profile_config: dict) -> tuple:
    """The kind of file a profile's segmentation reads and its suffixes.

    Raises:
        ValueError: the profile's segmentation reads no uploaded file.
    """
    from cogniverse_runtime.ingestion.strategies import ingested_files
    from cogniverse_runtime.ingestion.strategy_factory import StrategyFactory

    segmentation_config = profile_config["strategies"].get("segmentation")
    if not isinstance(segmentation_config, dict):
        raise ValueError(
            f"profile '{profile_name}' has no segmentation strategy, so it "
            "ingests no uploaded file"
        )
    try:
        segmentation = StrategyFactory.create_from_profile_config(
            {"strategies": {"segmentation": segmentation_config}}
        ).segmentation
    except TypeError as exc:
        raise ValueError(
            f"profile '{profile_name}' segmentation is misconfigured ({exc})"
        ) from exc
    if segmentation is None:
        raise ValueError(
            f"profile '{profile_name}' segmentation class "
            f"{segmentation_config.get('class')!r} does not exist"
        )
    return ingested_files(segmentation)


def _refuse_unreadable_upload(
    filename: Optional[str], profile_name: str, kind: str, suffixes: frozenset
) -> None:
    """Raise ``_UnreadableUpload`` unless the name's suffix is one the
    profile reads."""
    name = filename or "The upload"
    suffix = Path(filename or "").suffix.lower()
    if suffix in suffixes:
        return
    what = f"is a {suffix} file" if suffix else "has no file extension"
    raise _UnreadableUpload(
        f"{name} {what}; profile '{profile_name}' ingests {kind} files "
        f"({', '.join(sorted(suffixes))})."
    )


def _resolve_upload_profiles(
    tenant_id: str,
    requested_profile: Optional[str],
    filename: Optional[str],
    config_manager: ConfigManager,
) -> List[str]:
    """The profiles one upload is indexed under, from the tenant config view:
    the profile the request names, or the default profile of the file's type
    and the profiles beside it, each of them that reads the file. A file none
    of them reads is refused."""
    config = get_config(tenant_id=tenant_id, config_manager=config_manager)
    backend = config.get("backend", {})
    if not isinstance(backend, dict):
        raise _UploadProfileConfigurationError(
            f"tenant {tenant_id!r} has no usable backend configuration"
        )
    profiles = backend.get("profiles", {})
    if not isinstance(profiles, dict):
        raise _UploadProfileConfigurationError(
            f"tenant {tenant_id!r} has no usable backend profile catalog"
        )

    def usable(name: Any) -> bool:
        profile_config = profiles.get(name) if isinstance(name, str) else None
        return (
            isinstance(name, str)
            and bool(name.strip())
            and isinstance(profile_config, dict)
            and isinstance(profile_config.get("strategies"), dict)
            and bool(profile_config["strategies"])
        )

    if requested_profile is not None:
        # The caller named this profile, so the modality is their choice: a
        # document, audio or image profile is as valid a target as a video one.
        if not usable(requested_profile):
            raise _InvalidUploadProfile(
                "profile must name a configured profile with usable strategies"
            )
        try:
            kind, suffixes = _files_read_by(
                requested_profile, profiles[requested_profile]
            )
        except ValueError as exc:
            raise _InvalidUploadProfile(str(exc)) from exc
        _refuse_unreadable_upload(filename, requested_profile, kind, suffixes)
        return [requested_profile]

    from cogniverse_runtime.ingestion.strategies import upload_content_type

    content_type = upload_content_type(filename)
    if content_type is None:
        suffix = Path(filename or "").suffix.lower()
        what = f"is a {suffix} file" if suffix else "has no file extension"
        raise _UnreadableUpload(
            f"{filename or 'The upload'} {what}, which no content type "
            "reads; name a profile that ingests it."
        )
    # The resolver search and the dispatcher also read, so a tenant that
    # named no profile ingests into the corpora it queries.
    try:
        names = resolve_default_profiles(config, content_type)
    except ValueError as exc:
        raise _UploadProfileConfigurationError(f"tenant {tenant_id!r} {exc}") from exc
    if not names:
        raise _NoDefaultUploadProfile(
            f"No profile specified on the request and tenant {tenant_id!r} "
            f"has no configured default {content_type} profile."
        )
    reads = []
    for name in names:
        if not (usable(name) and profiles[name].get("type") == content_type):
            raise _UploadProfileConfigurationError(
                f"tenant {tenant_id!r} default {content_type} profile "
                f"{name!r} is missing or has no usable strategies"
            )
        try:
            reads.append((name, *_files_read_by(name, profiles[name])))
        except ValueError as exc:
            raise _UploadProfileConfigurationError(
                f"tenant {tenant_id!r} {exc}"
            ) from exc
    suffix = Path(filename or "").suffix.lower()
    selected = [name for name, _, suffixes in reads if suffix in suffixes]
    if not selected:
        _refuse_unreadable_upload(filename, *reads[0])
    return selected


class IngestionRequest(BaseModel):
    """Ingestion request model."""

    video_dir: str
    profile: str
    backend: str = "vespa"
    tenant_id: Optional[str] = None
    org_id: Optional[str] = None
    # Media type to discover in video_dir: video|document|audio|image. When
    # omitted it is derived from the profile name.
    content_type: Optional[str] = None
    max_videos: Optional[int] = None
    batch_size: int = 10


class IngestionStatus(BaseModel):
    """Ingestion status response."""

    job_id: str
    status: str
    videos_processed: int
    videos_total: int
    errors: List[str] = []


# Job status every runtime process reads (injected from main.py).
_job_store: Optional[IngestionJobStore] = None


def set_job_store(store: IngestionJobStore) -> None:
    """Inject the shared store of ``/ingestion/start`` job status."""
    global _job_store
    _job_store = store


def get_job_store() -> IngestionJobStore:
    """The injected job store; 503 until startup has wired it."""
    if _job_store is None:
        raise HTTPException(
            status_code=503,
            detail="Ingestion job store not configured; service initialising",
        )
    return _job_store


# Job progress and cancellations every runtime process serves (injected from
# main.py).
_task_event_store: Optional[TaskEventStore] = None


def set_task_event_store(store: Optional[TaskEventStore]) -> None:
    """Inject the shared task event store ``/ingestion/start`` jobs report to."""
    global _task_event_store
    _task_event_store = store


def get_task_event_store() -> TaskEventStore:
    """The injected task event store; 503 until startup has wired it."""
    if _task_event_store is None:
        raise HTTPException(
            status_code=503,
            detail="Task event store not configured; service initialising",
        )
    return _task_event_store


def _should_extract_claims_for_modality(modality: str) -> bool:
    """Return True when a segment modality should reach claim extraction."""
    return modality in CLAIM_SEGMENT_MODALITIES


# FastAPI dependencies - will be overridden in main.py via app.dependency_overrides
def get_config_manager_dependency():
    """FastAPI dependency for ConfigManager.

    Overridden in main.py via ``app.dependency_overrides``. A missing
    override means the runtime is mid-startup or partially wired; surface
    a 503 so clients can retry rather than the default 500.
    """
    raise HTTPException(
        status_code=503,
        detail="ConfigManager dependency not configured; service initialising",
    )


def get_schema_loader_dependency() -> SchemaLoader:
    """FastAPI dependency for SchemaLoader. Same semantics as above."""
    raise HTTPException(
        status_code=503,
        detail="SchemaLoader dependency not configured; service initialising",
    )


def _job_store_unavailable(
    exc: IngestionJobStoreUnavailableError, job_id: str, message: str
):
    return failure_response(
        503, "ingestion_job_store_unavailable", message, exc, job_id=job_id
    )


def _upload_profile_unavailable(exc: Exception, tenant_id: str):
    return failure_response(
        503,
        "upload_profile_unavailable",
        f"Upload profile configuration is unavailable for tenant '{tenant_id}'; retry.",
        exc,
        tenant_id=tenant_id,
    )


def _uploadable_profiles(tenant_id: str, config_manager: ConfigManager) -> dict:
    """The tenant's profiles that ingest an uploaded file, each with the
    kind of file it reads and the suffixes it accepts, and per content type
    the profiles an upload naming none goes to."""
    from cogniverse_runtime.ingestion.strategies import UPLOAD_TYPE_EXTENSIONS

    config = get_config(tenant_id=tenant_id, config_manager=config_manager)
    backend = config.get("backend", {})
    profiles = backend.get("profiles", {}) if isinstance(backend, dict) else {}
    if not isinstance(profiles, dict):
        raise _UploadProfileConfigurationError(
            f"tenant {tenant_id!r} has no usable backend profile catalog"
        )
    listed = []
    for name in sorted(profiles):
        profile_config = profiles[name]
        if not (
            isinstance(profile_config, dict)
            and isinstance(profile_config.get("strategies"), dict)
            and profile_config["strategies"]
        ):
            continue
        try:
            kind, suffixes = _files_read_by(name, profile_config)
        except ValueError:
            continue
        listed.append(
            {
                "name": name,
                "type": profile_config.get("type"),
                "kind": kind,
                "extensions": sorted(suffixes),
            }
        )
    listed_types = {entry["name"]: entry["type"] for entry in listed}
    defaults = {}
    for content_type in UPLOAD_TYPE_EXTENSIONS:
        try:
            names = resolve_default_profiles(config, content_type)
        except ValueError as exc:
            raise _UploadProfileConfigurationError(
                f"tenant {tenant_id!r} {exc}"
            ) from exc
        names = [name for name in names if listed_types.get(name) == content_type]
        if names:
            defaults[content_type] = names
    return {"profiles": listed, "default_profiles": defaults}


@router.get("/profiles")
async def list_upload_profiles(
    tenant_id: str = Query(..., description="Tenant whose profiles to list."),
    config_manager: ConfigManager = Depends(get_config_manager_dependency),
) -> Dict[str, Any]:
    """What ``/ingestion/upload`` accepts for ``tenant_id``: the backend it
    ingests to, the profiles that ingest an uploaded file (name, type, the
    kind of file and its suffixes) and, per content type, the default profile
    and the profiles beside it that an upload naming none goes to (a profile
    that cannot take uploads is left out, and a type left with none)."""
    try:
        resolved = require_tenant_id(tenant_id, source="/ingestion/profiles")
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    await assert_tenant_exists(resolved)
    try:
        sys_cfg = await asyncio.to_thread(config_manager.get_system_config)
        listing = await asyncio.to_thread(
            _uploadable_profiles, resolved, config_manager
        )
    except _UploadProfileConfigurationError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise _upload_profile_unavailable(exc, resolved) from exc
    return {
        "tenant_id": resolved,
        "backend": sys_cfg.search_backend or "vespa",
        **listing,
    }


@router.post("/start")
async def start_ingestion(
    request: IngestionRequest,
    background_tasks: BackgroundTasks,
    config_manager: ConfigManager = Depends(get_config_manager_dependency),
    schema_loader: SchemaLoader = Depends(get_schema_loader_dependency),
) -> Dict[str, Any]:
    """Start video ingestion process."""
    try:
        # Tenant identity first — auth-class checks (existence, ownership)
        # belong before any filesystem or request-content inspection so we
        # don't leak server-side state (e.g. dir existence) to unauth'd
        # callers.
        # A client may send org_id separately with a simple tenant_id; combine
        # them into the canonical org:tenant form (matching /upload and the
        # search route). Dropping org_id landed content in tenant:tenant while
        # the combining search path read org:tenant and never saw it.
        combined_tenant = request.tenant_id
        if request.org_id and request.tenant_id and ":" not in request.tenant_id:
            combined_tenant = f"{request.org_id}:{request.tenant_id}"
        try:
            tenant_id = require_tenant_id(combined_tenant, source="IngestionRequest")
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        await assert_tenant_exists(tenant_id)

        video_dir = Path(request.video_dir)
        if not video_dir.exists():
            raise HTTPException(
                status_code=400,
                detail=f"Video directory not found: {request.video_dir}",
            )

        backend_registry = BackendRegistry.get_instance()
        _backend = backend_registry.get_ingestion_backend(
            name=request.backend,
            tenant_id=tenant_id,
            config_manager=config_manager,
            schema_loader=schema_loader,
        )

        # Create job ID
        import uuid

        job_id = str(uuid.uuid4())

        # The job's task and record exist before it runs, so a status, stream
        # or cancel request on any process finds it from the moment this
        # returns.
        try:
            events = await get_task_event_store().open_task(
                INGESTION, job_id, canonical_tenant_id(tenant_id)
            )
        except TaskEventsUnavailable as exc:
            raise failure_response(
                503,
                "task_events_unavailable",
                "The task event store did not answer, so the job was not "
                "started; retry.",
                exc,
                job_id=job_id,
            ) from exc
        job_store = get_job_store()
        try:
            await job_store.create(job_id)
        except IngestionJobStoreUnavailableError as exc:
            await _end_task(
                events,
                {"status": "failed", "videos_processed": 0, "errors": []},
                type(exc).__name__,
            )
            raise _job_store_unavailable(
                exc,
                job_id,
                "The ingestion job store did not answer, so the job was not "
                "started; retry.",
            ) from exc

        # Run ingestion in background
        background_tasks.add_task(
            run_ingestion,
            job_id=job_id,
            request=request,
            config_manager=config_manager,
            schema_loader=schema_loader,
            job_store=job_store,
            events=events,
        )

        return {
            "job_id": job_id,
            "status": "started",
            "message": "Ingestion job started successfully",
        }

    except HTTPException:
        raise
    except Exception as e:
        raise failure_response(
            500,
            "ingestion_start_failed",
            "Starting the ingestion job failed; the runtime log names the cause.",
            e,
        )


@router.get("/status/{job_id}")
async def get_ingestion_status(job_id: str) -> IngestionStatus:
    """Get status of ingestion job, whichever runtime process runs it."""
    try:
        record = await get_job_store().get(job_id)
    except IngestionJobStoreUnavailableError as exc:
        raise _job_store_unavailable(
            exc, job_id, "The ingestion job store did not answer; retry."
        ) from exc
    if record is None:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found")
    return IngestionStatus(**record)


@router.post("/upload")
async def upload_video(
    file: UploadFile = File(...),
    profile: Optional[str] = Form(None),
    backend: str = Form("vespa"),
    tenant_id: Optional[str] = Form(None),
    org_id: Optional[str] = Form(None),
    wait: bool = Query(
        default=False,
        description=(
            "Block until ingestion reaches a terminal state. Default is "
            "async (returns 202 + ingest_id immediately)."
        ),
    ),
    wait_timeout: int = Query(
        default=300,
        ge=10,
        le=MAX_UPLOAD_WAIT_S,
        description=(
            "Max seconds to block when wait=true. An ingest still running or "
            "retrying then is answered with its state (202)."
        ),
    ),
    force: bool = Query(
        default=False,
        description=(
            "Bypass idempotency: re-enqueue even on a cache hit and store the "
            "file under the name of this upload."
        ),
    ),
    config_manager: ConfigManager = Depends(get_config_manager_dependency),
) -> Dict[str, Any]:
    """Upload a file to MinIO and enqueue ingestion via Redis.

    Returns 200 + ingest_id with ``status: queued`` by default. ``wait=true``
    long-polls the status stream: a terminal event returns the synchronous
    result (200); a wait that lapses first returns 202 with
    ``status: wait_timeout`` and the state the stream last showed.
    ``force=true`` bypasses idempotency: the file is indexed again, under the
    name of this upload.
    """
    # A client may send org_id separately with a simple tenant_id; combine them
    # into the canonical org:tenant form (matching the admin tenant route).
    # Without this org_id was silently dropped and the upload landed in the
    # wrong namespace (or a 400).
    combined_tenant = tenant_id
    if org_id and tenant_id and ":" not in tenant_id:
        combined_tenant = f"{org_id}:{tenant_id}"
    try:
        upload_tenant_id = require_tenant_id(
            combined_tenant, source="/ingestion/upload"
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    # Reject ingestion for tenants that haven't been registered. Without
    # this guard the worker auto-deploys per-tenant schemas on first
    # upload, which produces "schema-only tenants" — schema in Vespa,
    # registry entry present, but no tenant_metadata document. In a
    # production deployment with auth, the auth layer enforces this
    # already; this check is the consistent answer for unauthenticated
    # local dev clusters and for any pre-auth code path.
    await assert_tenant_exists(upload_tenant_id)

    try:
        sys_cfg = await asyncio.to_thread(config_manager.get_system_config)
    except Exception as exc:
        raise _upload_profile_unavailable(exc, upload_tenant_id) from exc

    # The queue worker ingests to the deployment's single configured backend
    # (bootstrap.backend_type). Honor the request's ``backend`` by rejecting one
    # this deployment doesn't serve, instead of silently ignoring it and letting
    # the client believe it ingested somewhere it didn't.
    configured_backend = sys_cfg.search_backend or "vespa"
    if backend != configured_backend:
        raise HTTPException(
            status_code=400,
            detail=(
                f"/ingestion/upload ingests to the '{configured_backend}' backend; "
                f"requested backend '{backend}' is not served by this deployment."
            ),
        )

    redis_url = sys_cfg.redis_url
    minio_endpoint = sys_cfg.minio_endpoint
    if not redis_url or not minio_endpoint:
        missing = [
            name
            for name, value in (
                ("redis_url", redis_url),
                ("minio_endpoint", minio_endpoint),
            )
            if not value
        ]
        raise HTTPException(
            status_code=503,
            detail={
                "message": (
                    "/ingestion/upload requires the redis queue and MinIO "
                    "object store to be deployed."
                ),
                "missing_env": missing,
            },
        )

    try:
        resolved_profiles = await asyncio.to_thread(
            _resolve_upload_profiles,
            upload_tenant_id,
            profile,
            file.filename,
            config_manager,
        )
    except _InvalidUploadProfile as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except _UnreadableUpload as exc:
        # Built only from the file and profile names and the suffixes the
        # profile's segmentation reads.
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except _NoDefaultUploadProfile as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except _UploadProfileConfigurationError as exc:
        # Its text is built only from the tenant and profile names
        # (_resolve_upload_profiles), so it is the message itself.
        raise failure_response(
            503,
            "upload_profile_unusable",
            str(exc),
            exc,
            tenant_id=upload_tenant_id,
        ) from exc
    except Exception as exc:
        raise _upload_profile_unavailable(exc, upload_tenant_id) from exc

    from botocore.exceptions import BotoCoreError, ClientError
    from redis.exceptions import RedisError

    from cogniverse_core.redis_client import get_redis
    from cogniverse_runtime.ingestion_worker import minio_client
    from cogniverse_runtime.ingestion_worker.queue import IngestTenantDeletedError
    from cogniverse_runtime.ingestion_worker.submit_api import (
        BackpressureError,
        StatusStreamUnavailable,
        enqueue_ingestion,
    )

    content = await _read_capped(file, MAX_UPLOAD_BYTES)
    if not content:
        raise HTTPException(
            status_code=400,
            detail=f"Upload {file.filename} is empty; there is nothing to index.",
        )
    try:
        # Sync boto3 put_object (up to 5 GiB) — run off the event loop so the
        # whole MinIO transfer doesn't freeze the runtime.
        source_url = await asyncio.to_thread(
            minio_client.upload_bytes,
            content,
            tenant_id=upload_tenant_id,
            filename=file.filename,
            content_type=file.content_type,
            replace=force,
        )
    except RuntimeError as exc:
        # SystemConfig advertises MinIO but the process env lacks its bucket
        # or credentials (config/env drift) — retryable deployment problem,
        # not a client error or a 500.
        raise failure_response(
            503,
            "object_store_unconfigured",
            "The object store is advertised but this runtime is missing one of "
            "MINIO_DEFAULT_BUCKET, MINIO_ENDPOINT, MINIO_ACCESS_KEY and "
            "MINIO_SECRET_KEY; enable minio in the chart values or set them.",
            exc,
            tenant_id=upload_tenant_id,
        )
    except (BotoCoreError, ClientError) as exc:
        # MinIO/S3 down, throttling, or 5xx mid-transfer — a transient backend
        # outage, retryable. Surface 503, not an opaque 500. put_object is a
        # single PUT so there is no partial object to clean up.
        raise failure_response(
            503,
            "object_store_unavailable",
            "The object store did not accept the upload; retry.",
            exc,
            tenant_id=upload_tenant_id,
        )

    redis = await get_redis(redis_url)
    try:
        results = await asyncio.gather(
            *(
                enqueue_ingestion(
                    redis,
                    task_events=get_task_event_store(),
                    source_url=source_url,
                    filename=file.filename,
                    profile=resolved_profile,
                    tenant_id=upload_tenant_id,
                    force=force,
                    wait=wait,
                    wait_timeout=wait_timeout,
                )
                for resolved_profile in resolved_profiles
            )
        )
    except BackpressureError as exc:
        raise HTTPException(
            status_code=429,
            detail={
                "axis": exc.rejection.axis,
                "current": exc.rejection.current,
                "limit": exc.rejection.limit,
                "message": exc.rejection.message,
            },
        )
    except IngestTenantDeletedError as exc:
        raise failure_response(
            410,
            "tenant_deleted",
            f"Tenant {upload_tenant_id} has been deleted; its uploads are not "
            "ingested until it is created again.",
            exc,
            tenant_id=upload_tenant_id,
        ) from exc
    except RedisError as exc:
        # Redis unreachable while enqueueing — the object is already uploaded;
        # a retry re-enqueues idempotently (content-addressed key). 503, not 500.
        raise failure_response(
            503,
            "ingest_queue_unavailable",
            "The ingest queue did not answer; the upload is stored, retry to "
            "enqueue it.",
            exc,
            tenant_id=upload_tenant_id,
        )
    except StatusStreamUnavailable as exc:
        # The job may be running, but its status stream is gone: the state is
        # unknown and must not be rendered as one.
        raise failure_response(
            503,
            "ingest_status_unknown",
            "The ingest's status stream is gone; its state is unknown.",
            exc,
            tenant_id=upload_tenant_id,
        )

    responses = [
        _ingest_response(result, profile, file.filename, source_url)
        for profile, result in zip(resolved_profiles, results)
    ]
    response = {**responses[0], "beside": responses[1:]}
    if any(result.wait_timed_out for result in results):
        return JSONResponse(status_code=202, content=response)
    return response


def _ingest_response(
    result: Any, profile: str, filename: Optional[str], source_url: str
) -> Dict[str, Any]:
    """One profile's ingest of an upload, as the upload route answers it."""
    response: Dict[str, Any] = {
        "ingest_id": result.ingest_id,
        "sha": result.sha,
        "state": result.state,
        "existing": result.existing,
        "filename": filename,
        "source_url": source_url,
        "profile": profile,
    }
    if result.wait_timed_out:
        # No terminal event inside wait_timeout. ``state`` is what the stream
        # last showed (running, retrying, ...); a retrying job carries the
        # error the worker will retry on.
        response["status"] = "wait_timeout"
        response["wait_timed_out"] = True
        for key in ("error", "error_type"):
            if key in result.last_event:
                response[key] = result.last_event[key]
        return response
    if result.final_event is not None:
        pipeline_result = result.final_event.get("result", {}) or {}
        response["video_id"] = pipeline_result.get("video_id")
        response["chunks_created"] = pipeline_result.get(
            "chunks", pipeline_result.get("keyframes", 0)
        )
        response["documents_fed"] = pipeline_result.get("documents_fed", 0)
        response["status"] = "success" if result.state == "complete" else result.state
        response["wait_timed_out"] = False

        # The worker already ran per-segment KG extraction on the full results
        # and stamped the counts on the terminal payload — surface those. The
        # route must NOT re-extract: the summarized payload has no 'results', so
        # a second pass always found 0 and redundantly redeployed the graph.
        response["graph_nodes"] = pipeline_result.get("graph_nodes", 0)
        response["graph_edges"] = pipeline_result.get("graph_edges", 0)
        response["transcript_dropped_chunks"] = pipeline_result.get(
            "transcript_dropped_chunks", []
        )
        if result.final_event.get("state") in ("failed", "partial"):
            response["error"] = result.final_event["error"]
            response["error_type"] = result.final_event["error_type"]
        if result.final_event.get("state") == "partial":
            response["segment_errors"] = pipeline_result.get("segment_errors", [])
    else:
        response["status"] = "queued"
        response["wait_timed_out"] = False
    return response


class ReindexRequest(BaseModel):
    """Which stored uploads to index again."""

    tenant_id: str
    content_type: str
    profile: Optional[str] = None


@router.post("/reindex")
async def reindex_uploads(
    request: ReindexRequest,
    config_manager: ConfigManager = Depends(get_config_manager_dependency),
) -> Dict[str, Any]:
    """Queue every stored upload of one content type under the tenant's
    default profiles for it, or under ``profile`` alone when the request names
    one.

    Each upload goes to the type's default profile and the profiles beside it
    that read the file, as a fresh upload naming no profile would. An ingest
    already run or in flight for an upload and profile is answered with
    ``existing: true`` and not queued again, so a repeat of the call, or one
    after a queue outage, queues only what is missing. Uploads none of the
    profiles reads are listed under ``unreadable``.
    """
    from botocore.exceptions import BotoCoreError, ClientError
    from redis.exceptions import RedisError

    from cogniverse_core.redis_client import get_redis
    from cogniverse_runtime.ingestion.strategies import (
        UPLOAD_TYPE_EXTENSIONS,
        upload_content_type,
    )
    from cogniverse_runtime.ingestion_worker import minio_client
    from cogniverse_runtime.ingestion_worker.queue import IngestTenantDeletedError
    from cogniverse_runtime.ingestion_worker.submit_api import (
        BackpressureError,
        enqueue_ingestion,
    )

    try:
        tenant_id = require_tenant_id(request.tenant_id, source="/ingestion/reindex")
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    if request.content_type not in UPLOAD_TYPE_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=(
                f"content_type {request.content_type!r} is not one an upload "
                f"has: {sorted(UPLOAD_TYPE_EXTENSIONS)}"
            ),
        )
    await assert_tenant_exists(tenant_id)

    try:
        sys_cfg = await asyncio.to_thread(config_manager.get_system_config)
    except Exception as exc:
        raise _upload_profile_unavailable(exc, tenant_id) from exc
    if not (sys_cfg.redis_url and sys_cfg.minio_endpoint):
        raise HTTPException(
            status_code=503,
            detail={
                "message": (
                    "/ingestion/reindex requires the redis queue and MinIO "
                    "object store to be deployed."
                ),
                "missing_env": [
                    name
                    for name, value in (
                        ("redis_url", sys_cfg.redis_url),
                        ("minio_endpoint", sys_cfg.minio_endpoint),
                    )
                    if not value
                ],
            },
        )

    try:
        uploads = await asyncio.to_thread(minio_client.tenant_uploads, tenant_id)
    except RuntimeError as exc:
        raise failure_response(
            503,
            "object_store_unconfigured",
            "The object store is advertised but this runtime is missing one of "
            "MINIO_DEFAULT_BUCKET, MINIO_ENDPOINT, MINIO_ACCESS_KEY and "
            "MINIO_SECRET_KEY; enable minio in the chart values or set them.",
            exc,
            tenant_id=tenant_id,
        )
    except (BotoCoreError, ClientError) as exc:
        raise failure_response(
            503,
            "object_store_unavailable",
            "The object store did not list the tenant's uploads; retry.",
            exc,
            tenant_id=tenant_id,
        )

    selected = []
    unreadable = []
    for source_url, filename in uploads:
        if upload_content_type(filename) != request.content_type:
            continue
        try:
            profiles = await asyncio.to_thread(
                _resolve_upload_profiles,
                tenant_id,
                request.profile,
                filename,
                config_manager,
            )
        except _InvalidUploadProfile as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except _UnreadableUpload as exc:
            unreadable.append(
                {"source_url": source_url, "filename": filename, "reason": str(exc)}
            )
            continue
        except _NoDefaultUploadProfile as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except _UploadProfileConfigurationError as exc:
            raise failure_response(
                503, "upload_profile_unusable", str(exc), exc, tenant_id=tenant_id
            ) from exc
        except Exception as exc:
            raise _upload_profile_unavailable(exc, tenant_id) from exc
        selected.append((source_url, filename, profiles))

    redis = await get_redis(sys_cfg.redis_url)
    items = []
    try:
        for source_url, filename, profiles in selected:
            results = await asyncio.gather(
                *(
                    enqueue_ingestion(
                        redis,
                        task_events=get_task_event_store(),
                        source_url=source_url,
                        filename=filename,
                        profile=profile,
                        tenant_id=tenant_id,
                    )
                    for profile in profiles
                )
            )
            items.append(
                {
                    "source_url": source_url,
                    "filename": filename,
                    "ingests": [
                        {
                            "profile": profile,
                            "ingest_id": result.ingest_id,
                            "sha": result.sha,
                            "state": result.state,
                            "existing": result.existing,
                        }
                        for profile, result in zip(profiles, results)
                    ],
                }
            )
    except BackpressureError as exc:
        raise HTTPException(
            status_code=429,
            detail={
                "axis": exc.rejection.axis,
                "current": exc.rejection.current,
                "limit": exc.rejection.limit,
                "message": exc.rejection.message,
                "uploads_queued": len(items),
                "uploads_selected": len(selected),
            },
        )
    except IngestTenantDeletedError as exc:
        raise failure_response(
            410,
            "tenant_deleted",
            f"Tenant {tenant_id} has been deleted; its uploads are not "
            "ingested until it is created again.",
            exc,
            tenant_id=tenant_id,
        ) from exc
    except RedisError as exc:
        raise failure_response(
            503,
            "ingest_queue_unavailable",
            f"The ingest queue did not answer after {len(items)} of "
            f"{len(selected)} uploads; repeat the call to queue the rest.",
            exc,
            tenant_id=tenant_id,
        )

    return {
        "tenant_id": tenant_id,
        "content_type": request.content_type,
        "items": items,
        "unreadable": unreadable,
    }


_ITEM_ID = re.compile(r"[0-9a-f]{64}")


def _tenant_content_schemas(tenant_id: str, config_manager: ConfigManager) -> tuple:
    """The tenant's profile names and the base schemas they store into."""
    config = get_config(tenant_id=tenant_id, config_manager=config_manager)
    backend = config.get("backend", {})
    profiles = backend.get("profiles", {}) if isinstance(backend, dict) else {}
    if not isinstance(profiles, dict):
        raise _UploadProfileConfigurationError(
            f"tenant {tenant_id!r} has no usable backend profile catalog"
        )
    schemas = sorted(
        {
            profile["schema_name"]
            for profile in profiles.values()
            if isinstance(profile, dict) and profile.get("schema_name")
        }
    )
    return sorted(profiles), schemas


def _delete_item_documents(
    tenant_id: str,
    item_id: str,
    backend_name: str,
    schemas: list,
    config_manager: ConfigManager,
    schema_loader: SchemaLoader,
) -> Dict[str, int]:
    """Delete the item's documents from each deployed schema of the tenant;
    the count per schema that held any."""
    backend = BackendRegistry.get_instance().get_ingestion_backend(
        backend_name,
        tenant_id=tenant_id,
        config_manager=config_manager,
        schema_loader=schema_loader,
    )
    removed: Dict[str, int] = {}
    for schema in schemas:
        if not backend.schema_exists(schema_name=schema, tenant_id=tenant_id):
            continue
        count = backend.delete_item_documents(schema, item_id)
        if count:
            removed[schema] = count
    return removed


@router.delete("/items/{item_id}")
async def delete_item(
    item_id: str,
    tenant_id: str = Query(..., description="Tenant that stores the item."),
    config_manager: ConfigManager = Depends(get_config_manager_dependency),
    schema_loader: SchemaLoader = Depends(get_schema_loader_dependency),
) -> Dict[str, Any]:
    """Delete one uploaded item of ``tenant_id``: its documents in every
    profile's schema, the graph edges extracted from it, its mentions on the
    graph's nodes, its idempotency markers and its stored file and keyframes.
    ``item_id`` is the sha256 of the uploaded bytes, the source id its search
    results carry.

    409 while an ingest of the item is in flight. 404 when the tenant stores
    nothing under the id. A store that fails mid-way answers 503 naming the
    step and what was already removed; a repeat of the call removes the rest.
    Afterwards the same file uploads as new. A graph node another item also
    names is kept without this item's mentions; one only this item named is
    deleted.
    """
    try:
        tenant = require_tenant_id(tenant_id, source="/ingestion/items")
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    if not _ITEM_ID.fullmatch(item_id):
        raise HTTPException(
            status_code=422,
            detail=f"Item id {item_id!r} is not the sha256 of an upload "
            "(64 lowercase hex characters).",
        )
    await assert_tenant_exists(tenant)

    from botocore.exceptions import BotoCoreError, ClientError
    from redis.exceptions import RedisError

    from cogniverse_core.redis_client import get_redis
    from cogniverse_runtime.ingestion_worker import idempotency, minio_client
    from cogniverse_runtime.routers.graph import get_graph_manager

    removed: Dict[str, Any] = {
        "documents": {},
        "graph_edges": 0,
        "graph_mentions": 0,
        "graph_nodes": 0,
        "markers": 0,
        "objects": 0,
    }

    def incomplete(step: str, exc: BaseException) -> HTTPException:
        return failure_response(
            503,
            "item_delete_incomplete",
            f"Deleting item {item_id} of tenant {tenant} stopped at step "
            f"'{step}'; repeat the call to remove the rest.",
            exc,
            tenant_id=tenant,
            item_id=item_id,
            step=step,
            removed=removed,
        )

    try:
        sys_cfg = await asyncio.to_thread(config_manager.get_system_config)
        profiles, schemas = await asyncio.to_thread(
            _tenant_content_schemas, tenant, config_manager
        )
    except Exception as exc:
        raise _upload_profile_unavailable(exc, tenant) from exc
    if not sys_cfg.redis_url or not sys_cfg.minio_endpoint:
        raise HTTPException(
            status_code=503,
            detail="/ingestion/items requires the redis queue and MinIO "
            "object store to be deployed.",
        )

    try:
        upload_urls = await asyncio.to_thread(
            minio_client.item_upload_urls, tenant, item_id
        )
    except (BotoCoreError, ClientError, RuntimeError) as exc:
        raise incomplete("list_objects", exc) from exc
    marker_keys = [
        idempotency.compute_sha(url, profile, tenant)
        for url in upload_urls
        for profile in profiles
    ]
    try:
        redis = await get_redis(sys_cfg.redis_url)
        in_flight = await idempotency.inflight_ingest_ids(redis, marker_keys)
    except RedisError as exc:
        raise incomplete("check_in_flight", exc) from exc
    if in_flight:
        raise HTTPException(
            status_code=409,
            detail={
                "error": "item_ingest_in_flight",
                "message": f"Item {item_id} of tenant {tenant} is being "
                "ingested; delete it once the ingest has finished.",
                "ingest_ids": in_flight,
            },
        )

    try:
        removed["documents"] = await asyncio.to_thread(
            _delete_item_documents,
            tenant,
            item_id,
            sys_cfg.search_backend or "vespa",
            schemas,
            config_manager,
            schema_loader,
        )
    except Exception as exc:
        raise incomplete("documents", exc) from exc

    try:
        graph = await asyncio.to_thread(get_graph_manager, tenant, deploy=False)
        removed["graph_edges"] = await asyncio.to_thread(
            graph.delete_edges_from, item_id
        )
    except Exception as exc:
        raise incomplete("graph_edges", exc) from exc

    try:
        unlinked = await asyncio.to_thread(graph.delete_mentions_of, item_id)
    except Exception as exc:
        raise incomplete("graph_mentions", exc) from exc
    removed["graph_mentions"] = unlinked["mentions_removed"]
    removed["graph_nodes"] = unlinked["nodes_deleted"]

    try:
        removed["markers"] = await idempotency.clear_markers(redis, marker_keys)
    except RedisError as exc:
        raise incomplete("markers", exc) from exc

    try:
        removed["objects"], refused = await asyncio.to_thread(
            minio_client.delete_item_objects, tenant, item_id
        )
    except (BotoCoreError, ClientError, RuntimeError) as exc:
        raise incomplete("objects", exc) from exc
    if refused:
        raise incomplete(
            "objects",
            RuntimeError(f"object store refused {len(refused)} deletes: {refused}"),
        )

    if not (
        removed["documents"]
        or removed["graph_edges"]
        or removed["graph_mentions"]
        or removed["markers"]
        or removed["objects"]
    ):
        raise HTTPException(
            status_code=404,
            detail=f"Tenant {tenant} stores no item {item_id}.",
        )
    logger.info("Deleted item %s of tenant %s: %s", item_id, tenant, removed)
    return {"tenant_id": tenant, "item_id": item_id, **removed}


# Hard cap on the verbatim evidence_span captured per SegmentRecord.
_MAX_EVIDENCE_CHARS = 200


@dataclass
class SegmentRecord:
    """Per-segment text + temporal/positional anchor for graph extraction."""

    text: str
    segment_anchor: Mention


def _video_keyframes(processing_results: Dict[str, Any]) -> List[Any]:
    """The keyframes of a frame profile, in the order they are indexed."""
    section = processing_results.get("keyframes")
    items = section.get("keyframes") if isinstance(section, dict) else None
    return items if isinstance(items, list) else []


def _video_chunks(processing_results: Dict[str, Any]) -> List[Any]:
    """The chunks of a chunk profile, in the order they are indexed, read
    where the pipeline's embedding stage reads them."""
    if "chunks" in processing_results:
        chunks = processing_results["chunks"]
    elif "video_chunks" in processing_results:
        chunks = processing_results["video_chunks"]
        if isinstance(chunks, dict):
            chunks = chunks.get("chunks")
    else:
        section = processing_results.get("single_vector_processing")
        chunks = section.get("segments") if isinstance(section, dict) else None
    return chunks if isinstance(chunks, list) else []


def _keyframe_id(keyframe: Dict[str, Any]) -> Any:
    fid = keyframe.get("frame_id")
    return keyframe.get("frame_number") if fid is None else fid


def _content_windows(
    processing_results: Dict[str, Any],
) -> List[tuple[int, float, float]]:
    """``(index, start, end)`` of every video segment the embedding stage
    indexes as the content document ``<video_id>_seg_<index>``: a chunk spans
    its own time range, a keyframe the second from its timestamp."""
    chunks = _video_chunks(processing_results)
    if chunks:
        return [
            (index, float(chunk["start_time"]), float(chunk["end_time"]))
            for index, chunk in enumerate(chunks)
            if isinstance(chunk, dict) and "start_time" in chunk and "end_time" in chunk
        ]
    windows = []
    for index, keyframe in enumerate(_video_keyframes(processing_results)):
        if isinstance(keyframe, dict) and _keyframe_id(keyframe) is not None:
            ts = float(keyframe.get("timestamp", 0.0) or 0.0)
            windows.append((index, ts, ts + 1.0))
    return windows


def _content_document_indexes(processing_results: Dict[str, Any]) -> Dict[str, int]:
    """The index of the content document ``<video_id>_seg_<index>`` each graph
    segment id lies in: a chunk's or keyframe's own index, and a keyframe's
    ``frame_<frame id>`` its description and OCR are anchored at."""
    chunks = _video_chunks(processing_results)
    if chunks:
        return {
            str(index): index
            for index, chunk in enumerate(chunks)
            if isinstance(chunk, dict)
        }
    indexes: Dict[str, int] = {}
    for index, keyframe in enumerate(_video_keyframes(processing_results)):
        if not isinstance(keyframe, dict):
            continue
        indexes[str(index)] = index
        fid = _keyframe_id(keyframe)
        if fid is not None:
            indexes[f"frame_{fid}"] = index
    return indexes


def _fed_windows(processing_results: Dict[str, Any]) -> tuple[Any, List[Any]]:
    """The documents the embedding stage built for windows of a text or a
    recording (``{id, source, start, end}``) and the unit of their spans."""
    embeddings = processing_results.get("embeddings")
    metadata = embeddings.get("metadata") if isinstance(embeddings, dict) else None
    if not isinstance(metadata, dict):
        return None, []
    windows = metadata.get("windows")
    return metadata.get("window_unit"), windows if isinstance(windows, list) else []


def _time_window_targets(
    processing_results: Dict[str, Any], windows: List[Any], schema: str
) -> Dict[str, List[tuple[str, str]]]:
    """Each transcript segment ``seg_<i>`` mapped to the documents of the
    recording windows its speech overlaps, the rule a window's
    ``audio_transcript`` is cut by."""
    transcript = processing_results.get("transcript")
    segments = transcript.get("segments") if isinstance(transcript, dict) else None
    targets: Dict[str, List[tuple[str, str]]] = {}
    for index, segment in enumerate(segments if isinstance(segments, list) else []):
        if not isinstance(segment, dict):
            continue
        start = float(segment.get("start", 0.0) or 0.0)
        end = float(segment.get("end", start) or start)
        held = [
            (schema, str(window["id"]))
            for window in windows
            if float(window["start"]) < end and float(window["end"]) > start
        ]
        if held:
            targets[f"seg_{index}"] = held
    return targets


def _window_texts(
    processing_results: Dict[str, Any], windows: List[Any]
) -> Dict[str, tuple[str, List[Any]]]:
    """The text each graph segment of a windowed text was read from, with the
    windows the embedding stage cut from that text: a document file's
    ``file_<i>`` reads its extracted text, an audio file's transcript segment
    ``seg_<i>`` the transcript the audio windows tile."""
    by_source: Dict[str, List[Any]] = {}
    for window in windows:
        by_source.setdefault(str(window["source"]), []).append(window)
    texts: Dict[str, tuple[str, List[Any]]] = {}
    for index, document in enumerate(processing_results.get("document_files") or []):
        if isinstance(document, dict):
            texts[f"file_{index}"] = (
                str(document.get("extracted_text") or ""),
                by_source.get(str(document.get("document_id", index)), []),
            )
    audio_files = processing_results.get("audio_files") or []
    transcript = processing_results.get("transcript")
    if audio_files and isinstance(transcript, dict):
        audio_windows = [
            window
            for index, audio in enumerate(audio_files)
            if isinstance(audio, dict)
            for window in by_source.get(str(audio.get("audio_id", index)), [])
        ]
        full_text = str(transcript.get("full_text") or "")
        for index, _ in enumerate(transcript.get("segments") or []):
            texts[f"seg_{index}"] = (full_text, audio_windows)
    return texts


def _folded(text: str) -> tuple[str, List[int]]:
    """``text`` reduced to lowercase ASCII the way ``normalize_name`` reduces a
    name, with the offset in ``text`` of every character of the result."""
    chars: List[str] = []
    origin: List[int] = []
    for index, char in enumerate(text):
        ascii_char = (
            unicodedata.normalize("NFD", char)
            .encode("ascii", "ignore")
            .decode("ascii")
            .lower()
        )
        chars.append(ascii_char)
        origin.extend([index] * len(ascii_char))
    return "".join(chars), origin


def _name_spans(node_id: str, folded: tuple[str, List[int]]) -> List[tuple[int, int]]:
    """Where ``text`` names the node ``node_id``: every run of words that
    ``normalize_name`` maps to it."""
    text, origin = folded
    words = [word for word in node_id.split("_") if word]
    if not words:
        return []
    pattern = (
        r"(?<![a-z0-9])"
        + r"[^a-z0-9]+".join(re.escape(word) for word in words)
        + r"(?![a-z0-9])"
    )
    return [
        (origin[match.start()], origin[match.end() - 1] + 1)
        for match in re.finditer(pattern, text)
    ]


def _evidence_spans(evidence: str, text: str) -> List[tuple[int, int]]:
    """Where ``text`` holds ``evidence``, whatever whitespace separates its
    words."""
    words = evidence.split()
    if not words:
        return []
    pattern = r"\s+".join(re.escape(word) for word in words)
    return [match.span() for match in re.finditer(pattern, text)]


def _iter_segments_for_graph(
    processing_results: Dict[str, Any],
    source_doc_id: str,
) -> Iterator[SegmentRecord]:
    """Yield one SegmentRecord per transcript span, VLM description,
    OCR/caption block, or document file present in the pipeline output.

    A video's transcript is cut along the segments its content documents are
    indexed as (``_content_windows``): each record holds the Whisper text
    spoken in one chunk or keyframe second, anchored at that document's index
    and spanning the Whisper timestamps. Without such segments every Whisper
    segment is its own record, ``seg_<i>``. A chunk's description is anchored
    at the chunk's index and time range; a keyframe's description and OCR at
    ``frame_<frame id>`` and the keyframe ``timestamp``. Document files use
    ``ts_start == ts_end == 0.0`` and ``segment_id == f"file_{i}"``.
    """
    if not isinstance(processing_results, dict):
        return

    keyframes_list = _video_keyframes(processing_results)
    keyframe_ts_by_id: Dict[str, float] = {
        str(_keyframe_id(kf)): float(kf.get("timestamp", 0.0) or 0.0)
        for kf in keyframes_list
        if isinstance(kf, dict) and _keyframe_id(kf) is not None
    }
    windows = _content_windows(processing_results)
    window_by_index = {index: (start, end) for index, start, end in windows}
    chunk_index_by_id = {
        str(chunk["segment_id"]): index
        for index, chunk in enumerate(_video_chunks(processing_results))
        if isinstance(chunk, dict)
        and chunk.get("segment_id") is not None
        and index in window_by_index
    }

    transcript = processing_results.get("transcript", {})
    if isinstance(transcript, dict):
        segments = transcript.get("segments", [])
        if isinstance(segments, list) and segments:
            if windows:
                for idx, win_start, win_end in windows:
                    overlap_text_parts: List[str] = []
                    span_start = win_end
                    span_end = win_start
                    for seg in segments:
                        if not isinstance(seg, dict):
                            continue
                        seg_start = float(seg.get("start", 0.0) or 0.0)
                        seg_end = float(seg.get("end", seg_start) or seg_start)
                        if seg_end <= win_start or seg_start >= win_end:
                            continue
                        text = str(seg.get("text") or "").strip()
                        if text:
                            overlap_text_parts.append(text)
                            span_start = min(span_start, seg_start)
                            span_end = max(span_end, seg_end)
                    if not overlap_text_parts:
                        continue
                    combined = " ".join(overlap_text_parts)
                    yield SegmentRecord(
                        text=combined,
                        segment_anchor=Mention(
                            source_doc_id=source_doc_id,
                            segment_id=str(idx),
                            ts_start=float(span_start),
                            ts_end=float(span_end),
                            modality=TRANSCRIPT_MODALITY,
                            evidence_span=combined[:_MAX_EVIDENCE_CHARS],
                        ),
                    )
            else:
                for idx, seg in enumerate(segments):
                    if not isinstance(seg, dict):
                        continue
                    text = seg.get("text") or ""
                    if not text:
                        continue
                    text = str(text)
                    yield SegmentRecord(
                        text=text,
                        segment_anchor=Mention(
                            source_doc_id=source_doc_id,
                            segment_id=f"seg_{idx}",
                            ts_start=float(seg.get("start", 0.0) or 0.0),
                            ts_end=float(seg.get("end", 0.0) or 0.0),
                            modality=TRANSCRIPT_MODALITY,
                            evidence_span=text[:_MAX_EVIDENCE_CHARS],
                        ),
                    )

    descriptions = processing_results.get("descriptions", {})
    if isinstance(descriptions, dict):
        inner = descriptions.get("descriptions", descriptions)
        if isinstance(inner, dict):
            for frame_id, desc in inner.items():
                if isinstance(desc, str):
                    text = desc
                elif isinstance(desc, dict):
                    text = desc.get("description") or desc.get("text") or ""
                else:
                    text = ""
                if not text:
                    continue
                text = str(text)
                chunk_index = chunk_index_by_id.get(str(frame_id))
                if chunk_index is not None:
                    segment_id = str(chunk_index)
                    ts_start, ts_end = window_by_index[chunk_index]
                else:
                    segment_id = f"frame_{frame_id}"
                    ts_start = ts_end = keyframe_ts_by_id.get(str(frame_id), 0.0)
                yield SegmentRecord(
                    text=text,
                    segment_anchor=Mention(
                        source_doc_id=source_doc_id,
                        segment_id=segment_id,
                        ts_start=ts_start,
                        ts_end=ts_end,
                        modality=VLM_MODALITY,
                        evidence_span=text[:_MAX_EVIDENCE_CHARS],
                    ),
                )

    # OCR / caption blocks attached to keyframes.
    for kf in keyframes_list:
        if not isinstance(kf, dict):
            continue
        text = kf.get("ocr_text") or kf.get("caption") or ""
        if not text:
            continue
        text = str(text)
        # ``frame_id`` can legitimately be 0 — use explicit None checks
        # rather than ``or`` so 0 doesn't fall through to ``frame_number``
        # and end up as empty-string in the segment_id.
        fid = kf.get("frame_id")
        if fid is None:
            fid = kf.get("frame_number", "")
        ts = float(kf.get("timestamp", 0.0) or 0.0)
        yield SegmentRecord(
            text=text,
            segment_anchor=Mention(
                source_doc_id=source_doc_id,
                segment_id=f"frame_{fid}",
                ts_start=ts,
                ts_end=ts,
                modality=OCR_MODALITY,
                evidence_span=text[:_MAX_EVIDENCE_CHARS],
            ),
        )

    doc_files = processing_results.get("document_files", [])
    if isinstance(doc_files, list):
        for idx, doc in enumerate(doc_files):
            if not isinstance(doc, dict):
                continue
            text = doc.get("extracted_text") or ""
            if not text:
                continue
            text = str(text)
            yield SegmentRecord(
                text=text,
                segment_anchor=Mention(
                    source_doc_id=source_doc_id,
                    segment_id=f"file_{idx}",
                    ts_start=0.0,
                    ts_end=0.0,
                    modality=DOCUMENT_MODALITY,
                    evidence_span=text[:_MAX_EVIDENCE_CHARS],
                ),
            )


def _prune_failed_backrefs(
    backrefs_by_segment: Dict[str, Any],
    linked,
    failed_doc_ids: set,
) -> set:
    """Drop back-refs for node/edge ids the upsert failed to persist.

    ``failed_doc_ids`` are node.doc_id / edge.doc_id (the upsert failure list),
    while the back-ref buckets key on bare node_id / edge_id — map through the
    linked extraction. Prunes in place; returns the pruned bare ids. Without
    this, content docs carry provenance pointers to KG nodes that never landed.
    """
    if not failed_doc_ids:
        return set()
    failed_bare = {n.node_id for n in linked.nodes if n.doc_id in failed_doc_ids} | {
        e.edge_id for e in linked.edges if e.doc_id in failed_doc_ids
    }
    if not failed_bare:
        return set()
    for bucket in backrefs_by_segment.values():
        for key in ("entity_ids", "relation_ids", "claim_ids"):
            bucket[key] = [i for i in bucket[key] if i not in failed_bare]
    return failed_bare


def _add_claimed_entities(extraction) -> List[Any]:
    """Add a node for every end of a claim the name pass did not find, anchored
    where the claim is, and return the nodes added. The claim model may name an
    entity of its own, and an edge whose ends the graph does not hold leads a
    traversal nowhere."""
    known = {node.node_id for node in extraction.nodes}
    found = len(extraction.nodes)
    for edge in extraction.edges:
        for name in (edge.source, edge.target):
            node_id = normalize_name(name)
            if node_id in known:
                continue
            known.add(node_id)
            extraction.nodes.append(
                Node(
                    tenant_id=edge.tenant_id,
                    name=name,
                    description=f"Concept mentioned in {edge.source_doc_id}",
                    mentions=[
                        Mention(
                            source_doc_id=edge.source_doc_id,
                            segment_id=edge.segment_id,
                            ts_start=edge.ts_start,
                            ts_end=edge.ts_end,
                            modality=edge.modality,
                            evidence_span=edge.evidence_span,
                        )
                    ],
                )
            )
    return extraction.nodes[found:]


def _link_claimed_entities(
    extraction, backrefs_by_segment: Dict[str, Dict[str, List[str]]]
) -> None:
    """Add the entities only claims name (``_add_claimed_entities``) and
    back-reference each on every segment holding a claim about it."""
    added = {node.node_id for node in _add_claimed_entities(extraction)}
    for edge in extraction.edges:
        for node_id in (edge.source_node_id, edge.target_node_id):
            if node_id not in added:
                continue
            entity_ids = backrefs_by_segment.setdefault(
                edge.segment_id,
                {"entity_ids": [], "relation_ids": [], "claim_ids": []},
            )["entity_ids"]
            if node_id not in entity_ids:
                entity_ids.append(node_id)


async def _extract_pieces(
    extract: Callable[..., Any],
    pieces: List[Dict[str, Any]],
    *,
    concurrency: int,
    on_progress: Callable[[], None],
) -> List[Any]:
    """``extract(**piece)`` for every piece off the loop, results in order.

    ``on_progress`` is called after each finished piece. The first failure is
    raised once the pieces already running have ended; a failure or a
    cancellation starts no further piece.
    """
    sem = asyncio.Semaphore(concurrency)
    failures: List[Exception] = []

    async def _one(piece: Dict[str, Any]) -> Any:
        async with sem:
            if failures:
                return None
            try:
                result = await asyncio.to_thread(extract, **piece)
            except Exception as exc:
                failures.append(exc)
                return None
        on_progress()
        return result

    results = await asyncio.gather(*(_one(piece) for piece in pieces))
    if failures:
        raise failures[0]
    return results


async def _extract_graph_per_segment(
    processing_results: Dict[str, Any],
    source_doc_id: str,
    tenant_id: str,
    config_manager: ConfigManager,
    on_progress: Callable[[], None] = lambda: None,
) -> Dict[str, Any]:
    """Run per-segment KG extraction, cross-modal linking, and upsert.

    Every ``SegmentRecord`` yielded by ``_iter_segments_for_graph`` is split
    into text pieces, names are extracted from every piece and then claims,
    and the nodes and edges accumulate in text order into a single
    ``ExtractionResult``. ``CrossModalLinker.link`` then adds ``same_as``
    edges across modalities. Finally, ``GraphManager.upsert`` persists the
    full result and per-segment back-refs are PATCHed onto the
    corresponding content documents in Vespa.

    ``on_progress`` is called each time a pass finishes a piece.
    """
    import time as _time

    from cogniverse_agents.graph.claim_extractor import ClaimExtractor
    from cogniverse_agents.graph.cross_modal_linker import CrossModalLinker
    from cogniverse_agents.graph.doc_extractor import DocExtractor
    from cogniverse_agents.graph.graph_schema import ExtractionResult
    from cogniverse_foundation.telemetry.manager import get_telemetry_manager
    from cogniverse_runtime.routers import graph as graph_router

    empty: Dict[str, Any] = {
        "nodes_upserted": 0,
        "edges_upserted": 0,
        "graph_failed": 0,
        "claim_segments_failed": 0,
        "backrefs_by_segment": {},
        "claim_segments_skipped_by_modality": 0,
    }

    if graph_router._graph_manager_factory is None:
        return empty

    # Span wraps the entire per-segment KG extraction pass — sibling
    # of pipeline.run (not nested, since this runs AFTER the
    # ingestion pipeline completes). component=pipeline so the
    # TelemetryLevel filter admits at DETAILED+.
    tm = get_telemetry_manager()
    kg_started = _time.time()
    with tm.span(
        KG_EXTRACT_SPAN_NAME,
        tenant_id=tenant_id,
        component="pipeline",
        attributes={
            "kg.source_doc_id": source_doc_id,
        },
    ) as kg_span:
        result: Dict[str, Any] = empty
        try:
            result = await _extract_graph_per_segment_inner(
                processing_results=processing_results,
                source_doc_id=source_doc_id,
                tenant_id=tenant_id,
                config_manager=config_manager,
                DocExtractor=DocExtractor,
                ClaimExtractor=ClaimExtractor,
                CrossModalLinker=CrossModalLinker,
                ExtractionResult=ExtractionResult,
                graph_router=graph_router,
                on_progress=on_progress,
            )
            return result
        finally:
            # Counts land on the span on the failure path too — a span
            # without them is indistinguishable from a broken emitter.
            kg_span.set_attribute("kg.nodes_count", result.get("nodes_upserted", 0))
            kg_span.set_attribute("kg.edges_count", result.get("edges_upserted", 0))
            kg_span.set_attribute("kg.failed_count", result.get("graph_failed", 0))
            kg_span.set_attribute(
                "kg.claim_segments_failed",
                result["claim_segments_failed"],
            )
            kg_span.set_attribute(
                "kg.segments_count", len(result.get("backrefs_by_segment", {}))
            )
            kg_span.set_attribute(
                "duration_ms", int((_time.time() - kg_started) * 1000)
            )


async def _extract_graph_per_segment_inner(
    processing_results: Dict[str, Any],
    source_doc_id: str,
    tenant_id: str,
    config_manager: ConfigManager,
    DocExtractor,
    ClaimExtractor,
    CrossModalLinker,
    ExtractionResult,
    graph_router,
    on_progress: Callable[[], None] = lambda: None,
) -> Dict[str, Any]:
    """Inner implementation — wrapped by ``_extract_graph_per_segment``
    in a Phoenix span. Split out so the outer function's span lifetime
    cleanly covers all the work below.
    """
    empty: Dict[str, Any] = {
        "nodes_upserted": 0,
        "edges_upserted": 0,
        "graph_failed": 0,
        "claim_segments_failed": 0,
        "backrefs_by_segment": {},
        "claim_segments_skipped_by_modality": 0,
    }

    if graph_router._graph_manager_factory is None:
        return empty

    mgr = graph_router._graph_manager_factory(tenant_id)

    claim_extractor = ClaimExtractor(
        artifact_manager=_lookup_artifact_manager(tenant_id, config_manager),
        llm_config=_resolve_tenant_llm_config(tenant_id, config_manager),
        config_manager=config_manager,
    )
    doc_ext = DocExtractor(
        claim_extractor=claim_extractor,
        gliner_inference_url=_lookup_gliner_endpoint(config_manager),
    )

    accumulated_nodes = []
    accumulated_edges = []
    backrefs_by_segment: Dict[str, Dict[str, List[str]]] = {}
    # Entity names seen so far across this source_doc_id. Passed forward
    # as ``prior_entities`` so the ClaimExtractor can resolve pronoun
    # coreferences in later segments (``She later won the Nobel Prize``
    # binds ``She`` → ``Marie Curie`` when Marie Curie was already
    # extracted from an earlier segment).
    entity_pool: List[str] = []
    entity_pool_seen: set[str] = set()

    segments_list = list(_iter_segments_for_graph(processing_results, source_doc_id))
    claim_segments_skipped_by_modality = sum(
        1
        for record in segments_list
        if not _should_extract_claims_for_modality(record.segment_anchor.modality)
    )
    claim_segments = len(segments_list) - claim_segments_skipped_by_modality
    logger.info(
        "KG extraction: %d segments yielded (%d claim segments, %d skipped by modality) "
        "for source_doc_id=%s "
        "(transcript_keys=%s, descriptions_keys=%s, keyframes_keys=%s)",
        len(segments_list),
        claim_segments,
        claim_segments_skipped_by_modality,
        source_doc_id,
        list((processing_results.get("transcript") or {}).keys())
        if isinstance(processing_results.get("transcript"), dict)
        else type(processing_results.get("transcript")).__name__,
        list((processing_results.get("descriptions") or {}).keys())
        if isinstance(processing_results.get("descriptions"), dict)
        else type(processing_results.get("descriptions")).__name__,
        list((processing_results.get("keyframes") or {}).keys())
        if isinstance(processing_results.get("keyframes"), dict)
        else type(processing_results.get("keyframes")).__name__,
    )
    # Two passes over the text pieces of every segment. Pass 1 (names) has no
    # dependency between pieces; pass 2 (claims) needs the coreference prior
    # pool, reconstructed from pass 1 in segment order — so the claim hints, and
    # the extracted graph, are identical to extracting one segment at a time.
    pieces = [
        (index, piece)
        for index, record in enumerate(segments_list)
        for piece in split_text(record.text)
    ]

    def _call(index: int, piece: str) -> Dict[str, Any]:
        return {
            "text": piece,
            "tenant_id": tenant_id,
            "source_doc_id": source_doc_id,
            "segment_anchor": segments_list[index].segment_anchor,
        }

    piece_entities = await _extract_pieces(
        doc_ext.extract_entities_from_text,
        [_call(index, piece) for index, piece in pieces],
        concurrency=_KG_NAMES_CONCURRENCY,
        on_progress=on_progress,
    )

    # A name found in several pieces of a segment is one node, the first one's.
    segment_nodes: List[List[Any]] = [[] for _ in segments_list]
    segment_names: List[set[str]] = [set() for _ in segments_list]
    for (index, _), ents in zip(pieces, piece_entities):
        for node in ents.nodes:
            if node.name.lower() not in segment_names[index]:
                segment_names[index].add(node.name.lower())
                segment_nodes[index].append(node)

    # Reconstruct each segment's prior-entity pool IN ORDER: segment N sees the
    # deduped union of entity names from segments 0..N-1, exactly the serial
    # entity_pool state when that segment was processed — so coreference (``She``
    # → ``Marie Curie`` from an earlier segment) resolves identically.
    priors: List[List[str]] = []
    for nodes in segment_nodes:
        priors.append(list(entity_pool))
        for n in nodes:
            if n.name.lower() not in entity_pool_seen:
                entity_pool.append(n.name)
                entity_pool_seen.add(n.name.lower())

    claim_pieces = [
        (index, piece, ents)
        for (index, piece), ents in zip(pieces, piece_entities)
        if _should_extract_claims_for_modality(
            segments_list[index].segment_anchor.modality
        )
    ]
    piece_claims = await _extract_pieces(
        doc_ext.extract_claims_from_text,
        [
            {
                **_call(index, piece),
                "segment_entities": ents,
                "prior_entities": priors[index],
            }
            for index, piece, ents in claim_pieces
        ],
        concurrency=_KG_CLAIMS_CONCURRENCY,
        on_progress=on_progress,
    )
    segment_edges: List[List[Any]] = [[] for _ in segments_list]
    failed_pieces = [0] * len(segments_list)
    for (index, _, _), claims in zip(claim_pieces, piece_claims):
        segment_edges[index].extend(claims.edges)
        failed_pieces[index] += claims.claim_segments_failed
    if any(failed_pieces):
        logger.warning(
            "Claims missing from %d of %d text pieces of source %r",
            sum(failed_pieces),
            len(claim_pieces),
            source_doc_id,
        )

    # Accumulate in segment order — identical ordering to the serial path.
    claim_segments_failed = sum(1 for failed in failed_pieces if failed)
    for record, nodes, claim_edges in zip(segments_list, segment_nodes, segment_edges):
        accumulated_nodes.extend(nodes)
        accumulated_edges.extend(claim_edges)

        bucket = backrefs_by_segment.setdefault(
            record.segment_anchor.segment_id,
            {"entity_ids": [], "relation_ids": [], "claim_ids": []},
        )
        for node in nodes:
            if node.node_id not in bucket["entity_ids"]:
                bucket["entity_ids"].append(node.node_id)
        for edge in claim_edges:
            if edge.edge_id not in bucket["relation_ids"]:
                bucket["relation_ids"].append(edge.edge_id)
            if edge.edge_id not in bucket["claim_ids"]:
                bucket["claim_ids"].append(edge.edge_id)

    if segments_list and claim_segments_failed == len(segments_list):
        raise RuntimeError(
            f"claim extraction failed for source {source_doc_id!r} across "
            f"{claim_segments_failed} segments"
        )

    combined = ExtractionResult(
        source_doc_id=source_doc_id,
        nodes=accumulated_nodes,
        edges=accumulated_edges,
        claim_segments_failed=claim_segments_failed,
    )

    # CrossModalLinker works purely off the existing Node.label tags and
    # transcript Person-mention frequencies — no sidecar dependency. Always
    # runs; cheap.
    linker = CrossModalLinker()
    linked = linker.link(combined)
    _link_claimed_entities(linked, backrefs_by_segment)

    # Face pipeline — opt-in via INFERENCE_SERVICE_URLS['face_embed'].
    # Two outputs:
    #   * face_edges: same_as edges from clusters that temporally
    #     overlap a transcript Person.
    #   * face_nodes: anonymous-face Nodes for clusters that didn't
    #     align with any Person (orphans). Persisted so face data
    #     isn't lost; a manual operator can attach a same_as edge
    #     to label them later.
    face_embed_url = _lookup_face_embed_endpoint(config_manager)
    face_edges, face_nodes = [], []
    if face_embed_url:
        # Face enrichment is additive — an unreachable face-embed sidecar
        # must not discard the entity/claim extraction already computed.
        # Blocking per-keyframe HTTP + CPU clustering run off the loop.
        try:
            face_edges, face_nodes = await asyncio.to_thread(
                _run_face_pipeline,
                processing_results=processing_results,
                linked_extraction=linked,
                source_doc_id=source_doc_id,
                tenant_id=tenant_id,
                face_embed_url=face_embed_url,
            )
        except Exception as exc:
            logger.warning(
                f"Face pipeline failed for {source_doc_id}: {exc} — "
                f"continuing with entity/claim extraction only"
            )
    if face_edges or face_nodes:
        linked = ExtractionResult(
            source_doc_id=linked.source_doc_id,
            nodes=list(linked.nodes) + list(face_nodes),
            edges=list(linked.edges) + list(face_edges),
            file_sha256=linked.file_sha256,
            claim_segments_failed=linked.claim_segments_failed,
        )

    # Account for the same_as edges the linker (and the face pipeline)
    # added against the original segment that anchored each new edge.
    original_edge_ids = {edge.edge_id for edge in combined.edges}
    for edge in linked.edges:
        if edge.edge_id in original_edge_ids:
            continue
        bucket = backrefs_by_segment.setdefault(
            edge.segment_id,
            {"entity_ids": [], "relation_ids": [], "claim_ids": []},
        )
        if edge.edge_id not in bucket["relation_ids"]:
            bucket["relation_ids"].append(edge.edge_id)
        if edge.edge_id not in bucket["claim_ids"]:
            bucket["claim_ids"].append(edge.edge_id)

    # Sync graph upsert (per-node/edge Vespa feeds + convergence sleeps) must
    # not block the worker's asyncio loop — that freezes shutdown + Redis claim.
    counts = await asyncio.to_thread(mgr.upsert, linked)

    # Drop back-refs for ids the upsert failed to persist before PATCHing them
    # onto content docs — otherwise a partial KG loss leaves content pointing at
    # nodes/edges that never landed, and the loss reads as "no entities".
    failed_doc_ids = set(counts.get("failed_ids", []))
    _prune_failed_backrefs(backrefs_by_segment, linked, failed_doc_ids)

    await _write_backrefs_to_content(
        backrefs_by_segment=backrefs_by_segment,
        processing_results=processing_results,
        source_doc_id=source_doc_id,
        tenant_id=tenant_id,
        config_manager=config_manager,
        backend_resolver=mgr.backend_resolver,
        evidence_spans={edge.edge_id: edge.evidence_span for edge in linked.edges},
    )

    return {
        "nodes_upserted": counts.get("nodes_upserted", 0),
        "edges_upserted": counts.get("edges_upserted", 0),
        "graph_failed": len(failed_doc_ids),
        "claim_segments_failed": claim_segments_failed,
        "backrefs_by_segment": backrefs_by_segment,
        "claim_segments_skipped_by_modality": claim_segments_skipped_by_modality,
    }


def _resolve_tenant_llm_config(tenant_id: str, config_manager: ConfigManager):
    """Resolve the per-tenant LLM endpoint config for DSPy module dispatch.

    ``ClaimExtractor`` runs ``dspy.context(lm=create_dspy_lm(llm_config))``
    when a config is supplied; otherwise it falls through to the
    worker-startup ``dspy.settings.lm``. Resolution mirrors the pattern
    used by ``knowledge.py::_runtime_primary_llm_config`` but consults
    the tenant's own ``llm_config.primary`` first, then falls back to
    the system primary, then to ``None``.
    """
    from cogniverse_foundation.config.unified_config import LLMEndpointConfig
    from cogniverse_foundation.config.utils import get_config

    for tid in (tenant_id, "__system__"):
        cfg = get_config(tenant_id=tid, config_manager=config_manager)
        endpoint = cfg.get("llm_config", {}).get("primary")
        if endpoint:
            return LLMEndpointConfig(**endpoint)
    return None


def _lookup_artifact_manager(tenant_id: str, config_manager: ConfigManager):
    """Look up an ArtifactManager for the tenant.

    Returns ``None`` when Phoenix telemetry isn't wired up; ``ClaimExtractor``
    handles ``None`` gracefully (skips compiled-artifact loading).
    """
    try:
        from cogniverse_agents.optimizer.artifact_manager import ArtifactManager
        from cogniverse_telemetry_phoenix.provider import PhoenixProvider
    except ImportError:
        return None

    # Read Phoenix endpoints from SystemConfig — main.py reads
    # TELEMETRY_HTTP_ENDPOINT / TELEMETRY_OTLP_ENDPOINT env vars at
    # startup and stores them on SystemConfig.telemetry_url +
    # .telemetry_collector_endpoint. No env reads in this router.
    sys_cfg = config_manager.get_system_config()
    http_endpoint = sys_cfg.telemetry_url
    grpc_endpoint = sys_cfg.telemetry_collector_endpoint
    if not http_endpoint and not grpc_endpoint:
        return None
    if not http_endpoint or not grpc_endpoint:
        raise ValueError(
            f"artifact store for tenant {tenant_id!r} needs both Phoenix "
            f"endpoints; SystemConfig has telemetry_url={http_endpoint!r}, "
            f"telemetry_collector_endpoint={grpc_endpoint!r}"
        )

    provider = PhoenixProvider()
    provider.initialize(
        {
            "tenant_id": tenant_id,
            "http_endpoint": http_endpoint,
            "grpc_endpoint": grpc_endpoint,
        }
    )
    return ArtifactManager(telemetry_provider=provider, tenant_id=tenant_id)


def _lookup_gliner_endpoint(config_manager: ConfigManager) -> str:
    """Return the ``gliner`` service URL from the job's SystemConfig.

    Entity extraction is part of the knowledge-graph stage, so a missing
    endpoint fails the stage instead of loading a local model.
    """
    sys_cfg = config_manager.get_system_config()
    url = (sys_cfg.inference_service_urls or {}).get("gliner")
    if not url:
        raise RuntimeError(
            "knowledge_graph requires gliner in INFERENCE_SERVICE_URLS. "
            f"Available: {sorted(sys_cfg.inference_service_urls or {})}"
        )
    return url


def _lookup_face_embed_endpoint(config_manager: ConfigManager) -> Optional[str]:
    """Return the ``face_embed`` sidecar URL from SystemConfig.

    main.py reads ``INFERENCE_SERVICE_URLS`` env at startup and parses
    it into ``SystemConfig.inference_service_urls`` — this lookup
    just indexes into that dict. When the key is missing the face
    pipeline is skipped gracefully (per-segment KG extraction +
    structural cross-modal linker still ship without face-cluster
    ``same_as`` edges).
    """
    sys_cfg = config_manager.get_system_config()
    return (sys_cfg.inference_service_urls or {}).get("face_embed")


def _run_face_pipeline(
    processing_results: Dict[str, Any],
    linked_extraction,
    source_doc_id: str,
    tenant_id: str,
    face_embed_url: str,
) -> list:
    """Run face extract → cluster → temporal-attribute → KG-overlap.

    Returns ``(new_edges, anonymous_nodes)`` to append to
    ``linked_extraction.edges`` and ``.nodes`` before GraphManager.upsert.
    Both lists are empty on any internal failure — face-path errors
    are logged but never propagated, so a face-sidecar outage doesn't
    break ingestion. Every run logs its keyframe, face, cluster and edge
    counts. The keyframe images must still be on disk: the ingestion worker
    keeps the pipeline's scratch until the graph stage ends.

    Two passes run after face extraction + clustering:
      1. ``attribute_clusters_to_persons`` — emits face_cluster_temporal
         edges for every cluster that temporally overlaps a transcript
         Person.
      2. ``emit_anonymous_face_nodes`` — for the orphan subset (no
         temporal Person overlap), creates first-class ``Node`` records
         with ``kind="anonymous_face"`` so the face data persists in
         the KG even when we can't name the person. Downstream agents
         (KG traversal, temporal reasoning, citation tracing) treat
         anonymous faces like any Person-labelled Node; a manual
         operator can attach a same_as edge later.
    """
    from cogniverse_agents.graph.anonymous_face_node_builder import (
        emit_anonymous_face_nodes,
    )
    from cogniverse_agents.graph.face_cluster_attributor import (
        attribute_clusters_to_persons,
    )
    from cogniverse_agents.graph.face_clusterer import cluster_faces
    from cogniverse_agents.graph.face_extractor import (
        extract_faces_per_keyframe,
        keyframes_of,
    )

    empty: tuple = ([], [])
    keyframe_count = len(keyframes_of(processing_results))
    if not keyframe_count:
        logger.info(
            "Face pipeline for source_doc_id=%s: no keyframes in the result",
            source_doc_id,
        )
        return empty
    try:
        extraction = extract_faces_per_keyframe(
            processing_results=processing_results,
            source_doc_id=source_doc_id,
            face_embed_url=face_embed_url,
        )
    except Exception as exc:  # noqa: BLE001 — log + degrade, never fail ingest
        logger.warning(
            "Face extraction failed for source_doc_id=%s; skipping face pipeline: %s",
            source_doc_id,
            exc,
        )
        return empty
    face_mentions = extraction.mentions
    for failure in extraction.failed:
        logger.warning(
            "Face extraction for source_doc_id=%s skipped keyframe segment_id=%s: %s",
            source_doc_id,
            failure.segment_id,
            failure.cause,
        )

    if not face_mentions:
        logger.info(
            "Face pipeline for source_doc_id=%s: no faces in %d keyframes, "
            "%d failed keyframes",
            source_doc_id,
            keyframe_count,
            len(extraction.failed),
        )
        return empty

    clusters = cluster_faces(face_mentions)
    temporal_edges = attribute_clusters_to_persons(
        clusters,
        linked_extraction,
        source_doc_id=source_doc_id,
    )
    attributed_cluster_ids = {edge.source for edge in temporal_edges}
    orphan_clusters = [
        c for c in clusters if c.cluster_id not in attributed_cluster_ids
    ]

    anonymous_nodes = emit_anonymous_face_nodes(
        orphan_clusters,
        source_doc_id=source_doc_id,
        tenant_id=tenant_id,
    )
    logger.info(
        "Face pipeline for source_doc_id=%s: %d faces in %d keyframes, "
        "%d failed keyframes, %d clusters, %d same_as edges, "
        "%d anonymous face nodes",
        source_doc_id,
        len(face_mentions),
        keyframe_count,
        len(extraction.failed),
        len(clusters),
        len(temporal_edges),
        len(anonymous_nodes),
    )

    return temporal_edges, anonymous_nodes


async def _write_backrefs_to_content(
    backrefs_by_segment: Dict[str, Dict[str, List[str]]],
    processing_results: Dict[str, Any],
    source_doc_id: str,
    tenant_id: str,
    config_manager: ConfigManager,
    backend_resolver: Callable[[], Any],
    evidence_spans: Dict[str, str],
) -> None:
    """PATCH ``entity_ids`` / ``relation_ids`` / ``claim_ids`` onto content docs.

    Each graph segment id is mapped to the content documents it lies in, in
    the schema the worker stamps as ``__schema_name__``: a video's chunk or
    keyframe document ``<video_id>_seg_<index>``
    (``_content_document_indexes``), or the recording windows its speech
    overlaps. A segment of a text the embedding
    stage cut into windows (a document file, an audio transcript) is placed id
    by id: an entity on each window whose text names it, a relation or claim
    on each window its ``evidence_spans`` text lies in. The ids of one
    document are merged into a single Vespa Document v1 partial update through
    the backend document API (namespace ``content``); the updates run off the
    event loop via ``asyncio.to_thread`` and fire concurrently.
    """
    if not backrefs_by_segment:
        return

    # Resolve Vespa base URL from SystemConfig — no env reads in
    # production code paths. The runtime startup at main.py reads
    # BACKEND_URL + BACKEND_PORT env vars (also the historical
    # VESPA_URL / VESPA_ENDPOINT aliases) and stores the canonical
    # values on SystemConfig.backend_url + .backend_port.
    sys_cfg = await asyncio.to_thread(config_manager.get_system_config)
    bu = sys_cfg.backend_url
    bp = sys_cfg.backend_port
    if not (bu and bp):
        logger.debug(
            "Skipping content back-ref PATCH: SystemConfig.backend_url "
            "or .backend_port not configured"
        )
        return
    schema = processing_results.get("__schema_name__") or processing_results.get(
        "schema_name"
    )
    video_id = (
        processing_results.get("video_id")
        or processing_results.get("__video_id__")
        or source_doc_id
    )

    from cogniverse_runtime.ingestion.processors.embedding_generator import (
        WINDOW_CHARACTERS,
        WINDOW_SECONDS,
    )

    unit, windows = _fed_windows(processing_results)
    targets: Dict[str, List[tuple[str, str]]] = {}
    texts: Dict[str, tuple[str, List[Any]]] = {}
    if schema and video_id:
        for segment_id, index in _content_document_indexes(processing_results).items():
            targets[segment_id] = [(schema, f"{video_id}_seg_{index}")]
    if not targets and schema and unit == WINDOW_SECONDS:
        targets = _time_window_targets(processing_results, windows, schema)
    if not targets and schema and unit == WINDOW_CHARACTERS:
        texts = _window_texts(processing_results, windows)

    unplaced = sorted(set(backrefs_by_segment) - set(targets) - set(texts))
    if unplaced:
        logger.warning(
            "No content document holds graph segments %s of %s: their "
            "entity/relation/claim ids are not written back",
            unplaced,
            source_doc_id,
        )

    documents: Dict[tuple[str, str], Dict[str, List[str]]] = {}

    def place(target: tuple[str, str], key: str, value: str) -> None:
        ids = documents.setdefault(
            target, {"entity_ids": [], "relation_ids": [], "claim_ids": []}
        )[key]
        if value not in ids:
            ids.append(value)

    folded_texts: Dict[str, tuple[str, List[int]]] = {}
    for segment_id, backrefs in backrefs_by_segment.items():
        for target in targets.get(segment_id, []):
            for key in ("entity_ids", "relation_ids", "claim_ids"):
                for value in backrefs.get(key, []):
                    place(target, key, value)
        if segment_id not in texts:
            continue
        text, text_windows = texts[segment_id]
        if text not in folded_texts:
            folded_texts[text] = _folded(text)
        unlocated: List[str] = []
        for key in ("entity_ids", "relation_ids", "claim_ids"):
            for value in backrefs.get(key, []):
                spans = (
                    _name_spans(value, folded_texts[text])
                    if key == "entity_ids"
                    else _evidence_spans(evidence_spans.get(value, ""), text)
                )
                held = [
                    (schema, str(window["id"]))
                    for window in text_windows
                    if any(
                        float(window["start"]) < end and float(window["end"]) > start
                        for start, end in spans
                    )
                ]
                for target in held:
                    place(target, key, value)
                if not held and value not in unlocated:
                    unlocated.append(value)
        if unlocated:
            logger.warning(
                "No content document's text of %s holds graph ids %s of "
                "segment %s: they are not written back",
                source_doc_id,
                unlocated,
                segment_id,
            )

    if not documents:
        return

    # Prime the backend's persistent session once (single-threaded) so the
    # concurrent to_thread updates below reuse it without racing its lazy init.
    with leased_backend(backend_resolver) as backend:
        backend._metadata_vespa_app()
        semaphore = asyncio.Semaphore(8)

        async def _patch(
            schema: str, doc_id: str, fields: Dict[str, List[str]]
        ) -> bool:
            """Patch one content doc's back-refs. Returns True on a BACKEND failure
            (so the caller can detect a total outage), False otherwise (patched, or
            a legitimately-missing target). Content schemas live under the
            ``content`` namespace (the embedding feed writes
            ``id:content:<schema>::<id>``); pyvespa's update auto-wraps these plain
            field values as assigns."""
            async with semaphore:
                try:
                    # Vespa answers an update with create=false on an ABSENT doc
                    # with a plain 200 no-op — a drifted video_id/segment
                    # derivation would silently drop every back-ref. Check the
                    # target exists so drift surfaces in the logs.
                    exists = await asyncio.to_thread(
                        backend.get_document_fields,
                        doc_id,
                        schema_name=schema,
                        namespace="content",
                    )
                    if exists is None:
                        logger.warning(
                            "Content back-ref target missing: %s/%s — "
                            "entity/relation/claim ids dropped",
                            schema,
                            doc_id,
                        )
                        return False
                    await asyncio.to_thread(
                        backend.update_document_fields,
                        doc_id,
                        fields,
                        schema_name=schema,
                        namespace="content",
                        create=False,
                    )
                    return False
                except Exception as exc:  # noqa: BLE001 — one doc's failure must
                    # not abort the rest of the ingest's back-refs.
                    logger.warning(
                        "Content back-ref update failed for %s/%s: %s",
                        schema,
                        doc_id,
                        exc,
                    )
                    return True

        results = await asyncio.gather(
            *(
                _patch(schema, doc_id, fields)
                for (schema, doc_id), fields in documents.items()
            )
        )
        # A single doc's failure is tolerated (partial back-refs), but a total
        # outage — every patch failing — must surface: otherwise the KG nodes/edges
        # persist while NO content doc receives its entity/relation/claim ids, and
        # the ingest is recorded successful, indistinguishable from a clean run.
        if results and all(results):
            raise RuntimeError(
                f"all {len(results)} content back-ref updates failed — the KG "
                "nodes/edges were persisted but no segment received its "
                "entity/relation/claim ids (backend outage during back-ref phase)"
            )


async def run_ingestion(
    job_id: str,
    request: IngestionRequest,
    config_manager: ConfigManager,
    schema_loader: SchemaLoader,
    job_store: IngestionJobStore,
    events: RedisTaskEventQueue,
) -> None:
    """Run ingestion process (background task).

    The job's events report its progress; a cancellation stops it before its
    next video. Its task ends once the outcome is recorded.
    """
    failure_type: Optional[str] = None
    async with job_store.lease(job_id):
        try:
            outcome = await _ingest(
                job_id, request, config_manager, schema_loader, job_store, events
            )
        except Exception as e:
            logger.error(f"Ingestion job {job_id} failed: {e}")
            outcome = {"status": "failed", "errors": [str(e)]}
            failure_type = type(e).__name__
        await _record_outcome(job_store, job_id, outcome)
    await _end_task(events, outcome, failure_type)


async def _end_task(
    events: RedisTaskEventQueue, outcome: Dict[str, Any], failure_type: Optional[str]
) -> None:
    """End the job's task with its terminal status: ``cancelled``, ``failed``,
    ``partial`` or ``complete``, carrying the outcome. A store that cannot take
    it is logged: the outcome is recorded, and the task reads as stopped
    reporting once its lease lapses."""
    status = outcome["status"]
    fields: Dict[str, Any] = {"result": outcome}
    if status == "cancelled":
        state = "cancelled"
        fields["reason"] = events.cancellation_token.reason
    elif status == "failed":
        state = "failed"
        fields["error_type"] = failure_type or "IngestionFailed"
        fields["error"] = "; ".join(outcome.get("errors") or []) or (
            f"ingestion failed with {failure_type}"
        )
    elif status == "partial":
        state = "partial"
        fields["error_type"] = "PartialIngestion"
        fields["error"] = "; ".join(outcome["errors"])
    else:
        state = "complete"
    try:
        await events.finish_ingestion(state, **fields)
    except Exception as exc:
        logger.error(
            "Ingestion job %s ended %s without its terminal event: %s (cause: %r)",
            events.task_id,
            state,
            exc,
            exc.__cause__,
        )


# Attempts at recording a finished job's outcome, the waits between them
# summing to less than the job's lease.
_OUTCOME_WRITE_BACKOFF_S = (1.0, 2.0, 4.0, 8.0)


async def _record_outcome(
    job_store: IngestionJobStore, job_id: str, outcome: Dict[str, Any]
) -> None:
    for delay in (*_OUTCOME_WRITE_BACKOFF_S, None):
        try:
            await job_store.finish(job_id, **outcome)
            return
        except IngestionJobStoreUnavailableError as exc:
            if delay is None:
                logger.error(
                    "Ingestion job %s finished as %s but its outcome could not "
                    "be recorded (%s); it reads as failed once its lease lapses",
                    job_id,
                    outcome["status"],
                    exc,
                )
                return
            await asyncio.sleep(delay)


async def _ingest(
    job_id: str,
    request: IngestionRequest,
    config_manager: ConfigManager,
    schema_loader: SchemaLoader,
    job_store: IngestionJobStore,
    events: RedisTaskEventQueue,
) -> Dict[str, Any]:
    """Run the pipeline over the request's directory; return the outcome."""
    from cogniverse_runtime.ingestion.pipeline import VideoIngestionPipeline

    # Combine a separately-supplied org_id with a simple tenant_id so the
    # background pipeline writes to the same canonical org:tenant namespace
    # start_ingestion resolved the backend under.
    combined_tenant = request.tenant_id
    if request.org_id and request.tenant_id and ":" not in request.tenant_id:
        combined_tenant = f"{request.org_id}:{request.tenant_id}"
    tenant_id = require_tenant_id(
        combined_tenant, source="run_ingestion background task"
    )

    pipeline = VideoIngestionPipeline(
        tenant_id=tenant_id,
        config_manager=config_manager,
        schema_loader=schema_loader,
        schema_name=request.profile,
        event_queue=events,
    )

    # Discover ingestible files by the profile's content type instead of
    # hard-globbing **/*.mp4 (which found zero files for document/audio/image
    # profiles and then crashed the pipeline on an empty batch).
    from cogniverse_runtime.ingestion.strategies import (
        content_type_for_profile,
        discover_ingestible_files,
    )

    video_dir = Path(request.video_dir)
    content_type = request.content_type or content_type_for_profile(request.profile)
    video_files = discover_ingestible_files(video_dir, content_type)

    if request.max_videos:
        video_files = video_files[: request.max_videos]

    try:
        await job_store.update(
            job_id, videos_total=len(video_files), status="processing"
        )
    except IngestionJobStoreUnavailableError as exc:
        logger.warning("Ingestion job %s progress not recorded: %s", job_id, exc)

    # Process videos using the async concurrent method
    result = await pipeline.process_videos_concurrent(
        video_files=video_files,
        max_concurrent=request.batch_size,
    )

    # The job's outcome from the pipeline's per-video results — the
    # pipeline reports a video it did not fully index as a {"video_path",
    # "error", "status": "failed" | "partial"} row, and the batch as
    # completed/partial/failed/cancelled, not a top-level "errors" list.
    errors: List[str] = []
    for video_result in result.get("results", []):
        if not isinstance(video_result, dict):
            continue
        if video_result.get("status") in ("failed", "partial") or video_result.get(
            "error"
        ):
            detail = video_result.get("error", "unknown error")
            reasons = video_result.get("errors") or []
            message = f"{video_result.get('video_path', '<unknown>')}: {detail}"
            if reasons:
                message += f" [{describe_segment_failures(reasons)}]"
            errors.append(message)
    return {
        "status": result.get("status", "completed"),
        "videos_processed": result.get("successful", 0),
        "errors": errors,
    }
