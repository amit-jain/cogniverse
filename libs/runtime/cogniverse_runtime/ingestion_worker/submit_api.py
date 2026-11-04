"""Submission helper for the ingestion queue.

Single entry point ``enqueue_ingestion`` used by both
``POST /ingestion/upload`` (after writing the multipart bytes to
MinIO) and ``POST /ingestion/start`` (which iterates a source list
and submits one job per item). No router defined here — the public
URLs live in ``routers/ingestion.py``.

Idempotency: same ``(source_url, profile, tenant_id)`` returns the
existing ``ingest_id`` (whether in-flight or completed within the
TTL window) without re-enqueuing. ``force=True`` clears the
idempotency record and forces a re-enqueue.
"""

from __future__ import annotations

import asyncio
import logging
import os
import uuid
from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional

import redis.asyncio as aioredis

from cogniverse_runtime.ingestion_worker import backpressure, idempotency, queue

if TYPE_CHECKING:
    from cogniverse_runtime.task_events import TaskEventStore

logger = logging.getLogger(__name__)


class BackpressureError(Exception):
    """Raised when a submission is rejected by either backpressure axis.

    Carries the rejection reason so the HTTP layer can shape a 429
    response with structured ``{axis, current, limit}`` detail.
    """

    def __init__(self, rejection: backpressure.BackpressureRejection):
        super().__init__(rejection.message)
        self.rejection = rejection


class StatusStreamUnavailable(Exception):
    """A wait observed no status event at all for the ingest.

    The submit path writes the first event before it starts waiting, so an
    empty read means the stream was lost (expired or flushed), not that the
    job is queued. The state is unknown and must not be rendered as one.
    """


@dataclass(frozen=True)
class EnqueueResult:
    ingest_id: str
    sha: str
    # The state the status stream last showed: "queued" | "in_flight" |
    # "running" | "retrying" | "complete" | "partial" | "failed" | "cancelled".
    state: str
    existing: bool  # True iff this is an idempotency hit
    final_event: Optional[dict] = None  # the terminal event, when wait observed one
    # wait=True only: the wait lapsed before a terminal event; ``state`` and
    # ``last_event`` are the newest non-terminal event the stream held.
    wait_timed_out: bool = False
    last_event: Optional[dict] = None


@dataclass(frozen=True)
class WaitOutcome:
    terminal: Optional[dict]
    last_event: dict

    @property
    def timed_out(self) -> bool:
        return self.terminal is None


def _backpressure_limits() -> tuple[int, int]:
    """Read the two thresholds from env (set by the chart).

    Defaults are conservative for laptop-scale dev; production sets
    them via the chart's ``ingestor.{queueDepthLimit,perTenantConcurrency}``.
    """
    return (
        int(os.environ.get("INGEST_QUEUE_DEPTH_LIMIT", "1000")),
        int(os.environ.get("INGEST_PER_TENANT_CONCURRENCY", "4")),
    )


def _inflight_ttl_seconds() -> int:
    """Crash-recovery TTL for the in-flight idempotency key (default 6h).

    The worker clears the key on terminal state; this bound only fires
    when a worker dies mid-job. It must exceed the longest realistic
    ingestion so a live run is never expired out from under a re-submit.
    """
    return int(os.environ.get("INGEST_INFLIGHT_TTL_SECONDS", "21600"))


# A submit goes claim_inflight -> increment -> publish_status -> submit, where
# submit writes the committed marker in the SAME transaction as the XADD — a
# handful of local Redis round-trips (tens of ms). An inflight marker without a
# committed marker that is older than this grace did not merely lose a race with
# a concurrent winner mid-submit — it is a phantom from a crash before the
# submit transaction. Far shorter than the 6h inflight TTL so a phantom
# self-heals in seconds, far longer than the real claim->submit window so a live
# winner is never re-enqueued.
_COMMIT_GRACE_SECONDS = 30.0


async def _existing_run_is_real(redis: aioredis.Redis, sha: str) -> bool:
    """Whether an existing idempotency record names a run that actually exists.

    True for a completed run (done marker) or an in-flight run that reached the
    work stream (submitted marker). A bare inflight marker with no submitted
    marker is a phantom from a crash between claim and submit — unless it was
    claimed within the commit grace, in which case a concurrent winner may still
    be mid-submit and we must not re-enqueue.
    """
    if await idempotency.get_done_ingest_id(redis, sha):
        return True
    if await idempotency.is_submitted(redis, sha):
        return True
    age = await idempotency.inflight_claim_age_seconds(
        redis, sha, _inflight_ttl_seconds()
    )
    if age is None:
        # Cannot age the marker (no TTL) — stay conservative, treat as real.
        return True
    return age < _COMMIT_GRACE_SECONDS


async def _submit_committed(redis: aioredis.Redis, sha: str) -> bool:
    """Whether the submit script actually committed, read fresh.

    A connection dropped after the server runs the submit script but before
    the client reads the reply raises from ``queue.submit`` even though the
    XADD and committed marker landed. The committed marker, read on a healthy
    pooled connection, distinguishes that from a genuine submit failure. Returns
    False when the probe itself errors so a genuinely failed submit still
    compensates.
    """
    try:
        return await idempotency.is_submitted(redis, sha)
    except Exception:
        logger.exception(
            "Enqueue commit-probe failed for sha=%s; treating submit as not "
            "committed so compensation runs",
            sha,
        )
        return False


async def _wait_for_terminal(
    redis: aioredis.Redis, ingest_id: str, deadline_seconds: float
) -> WaitOutcome:
    """Long-poll the status stream until a terminal event is observed or
    ``deadline_seconds`` elapses. Terminal = ``state in
    queue.TERMINAL_STATUS_STATES``.

    On timeout the outcome carries the newest event the stream held, so the
    caller reports what the worker was actually doing. Raises
    ``StatusStreamUnavailable`` when the stream yielded nothing at all: the
    caller wrote the first event before waiting, so an empty stream is a
    lost stream, not a queued job.
    """
    last_id = "0-0"
    last_event: Optional[dict] = None
    deadline = asyncio.get_event_loop().time() + deadline_seconds
    while asyncio.get_event_loop().time() < deadline:
        remaining_ms = max(
            100, int((deadline - asyncio.get_event_loop().time()) * 1000)
        )
        events = await queue.read_status_since(
            redis, ingest_id, last_id=last_id, block_ms=min(remaining_ms, 5000)
        )
        for message_id, event in events:
            last_id = message_id
            last_event = event
            if event.get("state") in queue.TERMINAL_STATUS_STATES:
                return WaitOutcome(terminal=event, last_event=event)
    if last_event is None:
        raise StatusStreamUnavailable(
            f"No status events for ingest {ingest_id} within "
            f"{deadline_seconds:g}s: the status stream is missing or expired, "
            "so its state cannot be reported"
        )
    return WaitOutcome(terminal=None, last_event=last_event)


async def _restore_status_trail(
    redis: aioredis.Redis,
    ingest_id: str,
    *,
    state: str,
    source_url: str,
    filename: str,
    profile: str,
    tenant_id: str,
) -> None:
    """Keep a deduped ingest_id pollable.

    The done marker outlives the status stream by days, so a resubmit inside
    that window resolves to an ingest_id whose stream Redis already reclaimed.
    Seed one snapshot when the stream is gone: the run's terminal record (its
    outcome and counts) when one is kept, else the run's ``state``. A
    surviving stream keeps its real history.
    """
    if await queue.status_stream_exists(redis, ingest_id):
        return
    record = await queue.read_terminal_record(redis, ingest_id)
    await queue.publish_status_if_absent(
        redis,
        ingest_id,
        {
            **(record or {"state": state, "ingest_id": ingest_id}),
            "source_url": source_url,
            "filename": filename,
            "profile": profile,
            "tenant_id": tenant_id,
            "existing": True,
        },
        tenant_id=tenant_id,
    )


async def _register_queued_task(
    task_events: "TaskEventStore", ingest_id: str, tenant_id: str
) -> None:
    """List the queued job as an active ingestion task, so it is cancellable
    before a worker claims it.

    The job is already queued: a worker that claims it records the task
    itself, so a registration the store refuses is logged, not raised.
    """
    from cogniverse_core.common.tenant_utils import canonical_tenant_id
    from cogniverse_runtime.task_events import (
        TaskAlreadyExists,
        TaskEventsUnavailable,
    )

    try:
        await task_events.register_queued(ingest_id, canonical_tenant_id(tenant_id))
    except TaskAlreadyExists:
        # A worker claimed the job first and recorded its task.
        pass
    except TaskEventsUnavailable as exc:
        logger.warning(
            "Queued ingest %s not listed as an active task until a worker "
            "claims it: %s (cause: %r)",
            ingest_id,
            exc,
            exc.__cause__,
        )


async def enqueue_ingestion(
    redis: aioredis.Redis,
    *,
    task_events: "TaskEventStore",
    source_url: str,
    filename: str,
    profile: str,
    tenant_id: str,
    force: bool = False,
    wait: bool = False,
    wait_timeout: int = 300,
) -> EnqueueResult:
    """Enqueue an ingestion or return the existing run.

    A new job is listed as a queued ingestion task in ``task_events``, the
    calling process's task event store. ``filename`` is the name the content
    was uploaded under; the job's first status event carries it, so a client
    following the ingest by id shows that name rather than the object key.

    Raises ``BackpressureError`` when either backpressure axis is
    exceeded. Caller (the HTTP route) maps it to 429. Raises
    ``queue.IngestTenantDeletedError`` when the tenant's delete has begun,
    with nothing of the submission left behind.
    """
    sha = idempotency.compute_sha(source_url, profile, tenant_id)

    if force:
        await idempotency.clear_done(redis, sha)
    else:
        existing_id = await idempotency.get_existing_ingest_id(redis, sha)
        if existing_id and await _existing_run_is_real(redis, sha):
            done_id = await idempotency.get_done_ingest_id(redis, sha)
            state = "complete" if done_id == existing_id else "in_flight"
            await _restore_status_trail(
                redis,
                existing_id,
                state=state,
                source_url=source_url,
                filename=filename,
                profile=profile,
                tenant_id=tenant_id,
            )
            # wait=True must surface the run's terminal event exactly like a
            # fresh enqueue: a completed run resolves immediately from the
            # status stream (or the snapshot _restore_status_trail seeded),
            # an in-flight run long-polls to terminal within wait_timeout.
            if not wait:
                return EnqueueResult(
                    ingest_id=existing_id, sha=sha, state=state, existing=True
                )
            outcome = await _wait_for_terminal(redis, existing_id, wait_timeout)
            return EnqueueResult(
                ingest_id=existing_id,
                sha=sha,
                state=outcome.last_event["state"],
                existing=True,
                final_event=outcome.terminal,
                wait_timed_out=outcome.timed_out,
                last_event=outcome.last_event,
            )
        if existing_id:
            # The inflight marker exists but the run never reached the work
            # stream — a hard crash between claim_inflight and submit orphaned
            # it. Clear it and fall through to re-enqueue instead of handing
            # back a phantom id that never completes. claim_inflight (SET NX)
            # below still dedupes concurrent resubmits.
            logger.warning(
                "Clearing phantom inflight marker for sha=%s (id=%s): the run "
                "never reached the work stream",
                sha,
                existing_id,
            )
            await idempotency.clear_inflight(redis, sha)

    queue_limit, tenant_limit = _backpressure_limits()
    rejection = await backpressure.check(
        redis,
        tenant_id,
        queue_depth_limit=queue_limit,
        per_tenant_concurrency=tenant_limit,
    )
    if rejection:
        raise BackpressureError(rejection)

    ingest_id = f"ingest_{uuid.uuid4().hex}"
    await queue.ensure_consumer_group(
        redis, os.environ.get("INGEST_CONSUMER_GROUP", "ingestors")
    )
    holder = await idempotency.claim_inflight(
        redis,
        sha,
        ingest_id,
        ttl_seconds=_inflight_ttl_seconds(),
        tenant_id=tenant_id,
    )
    if holder is not None:
        # A concurrent identical submission won the claim between the
        # early existing-id check and here — return its run, enqueue
        # nothing, touch no counters.
        return EnqueueResult(
            ingest_id=holder,
            sha=sha,
            state="in_flight",
            existing=True,
        )
    # Increment the active counter BEFORE the job reaches the work stream, so
    # the increment always precedes claimability. If it ran after submit(), a
    # fast worker could claim + process + decrement (floored at 0) in the
    # window before the increment, sticking the per-tenant counter at 1 for the
    # whole ACTIVE_TTL. The inflight key is written before all of this; any
    # failure between it and a successful submit must compensate every step
    # that committed, or the orphaned key (6h TTL) makes every non-force retry
    # return "in_flight" for a job that was never queued. Compensation steps
    # are each best-effort and only for steps that actually ran: a failing
    # decrement must not skip clearing the inflight marker (the counter
    # self-heals via ACTIVE_TTL; the marker poisons resubmits for its whole
    # TTL), and the original submit error must surface, not the
    # compensation's.
    incremented = False
    try:
        await queue.increment_active(redis, tenant_id)
        incremented = True
        await queue.publish_status(
            redis,
            ingest_id,
            {
                "state": "queued",
                "ingest_id": ingest_id,
                "source_url": source_url,
                "filename": filename,
                "profile": profile,
                "tenant_id": tenant_id,
            },
            tenant_id=tenant_id,
        )
        # XADD and the committed marker commit in one transaction, so a crash
        # cannot leave the job on the work stream without the marker a resubmit
        # reads to tell a genuine in-flight run from a phantom.
        await queue.submit(
            redis,
            ingest_id=ingest_id,
            source_url=source_url,
            profile=profile,
            tenant_id=tenant_id,
            sha=sha,
            committed_key=f"{idempotency.SUBMITTED_KEY_PREFIX}{sha}",
            committed_ttl_seconds=_inflight_ttl_seconds(),
        )
    except Exception:
        # The XADD + committed marker commit in one script. A connection
        # dropped AFTER the server runs the script but before the client reads the
        # reply raises here even though the job is durably enqueued with its
        # markers set. A fresh read of the committed marker tells that apart from
        # a genuine failure: if it landed the submit succeeded, and clearing the
        # markers / decrementing would strand the queued job — a resubmit would
        # duplicate it and the worker's terminal decrement would undercount — so
        # fall through to the success path. Otherwise compensate every committed
        # step and re-raise the original error.
        if not await _submit_committed(redis, sha):
            if incremented:
                try:
                    await queue.decrement_active(redis, tenant_id)
                except Exception:
                    logger.exception(
                        "Enqueue compensation: decrement_active failed for "
                        "tenant=%s; counter self-heals via ACTIVE_TTL",
                        tenant_id,
                    )
            try:
                await idempotency.clear_inflight(redis, sha)
            except Exception:
                logger.exception(
                    "Enqueue compensation: clear_inflight failed for sha=%s; "
                    "resubmits return the dead id until the inflight TTL lapses",
                    sha,
                )
            raise
        logger.warning(
            "Ingest submit reply lost after commit: id=%s sha=%s; the job is "
            "durably enqueued, treating submit as successful",
            ingest_id,
            sha,
        )

    logger.info(
        "Ingest enqueued: id=%s tenant=%s profile=%s source=%s",
        ingest_id,
        tenant_id,
        profile,
        source_url,
    )
    await _register_queued_task(task_events, ingest_id, tenant_id)

    if not wait:
        return EnqueueResult(
            ingest_id=ingest_id, sha=sha, state="queued", existing=False
        )

    outcome = await _wait_for_terminal(redis, ingest_id, wait_timeout)
    return EnqueueResult(
        ingest_id=ingest_id,
        sha=sha,
        state=outcome.last_event["state"],
        existing=False,
        final_event=outcome.terminal,
        wait_timed_out=outcome.timed_out,
        last_event=outcome.last_event,
    )
