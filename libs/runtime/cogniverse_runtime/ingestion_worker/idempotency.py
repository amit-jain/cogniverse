"""Idempotency keys for ingestion submissions.

Same ``(source_url, profile, tenant_id)`` produces the same key,
``<org:tenant>:<16 hex>``, which keys three records:
  - ``ingest:done:<key>`` — the ``ingest_id`` of the completed run.
    Set by the worker on successful completion. TTL is configurable
    (default 7 days from chart values).
  - ``ingest:by_sha:<key>`` — the ``ingest_id`` of the in-flight run
    (set by the submitter, deleted by the worker on terminal state).
    Lets a re-submission while a job is in flight return the same id
    rather than enqueue a duplicate.
  - ``ingest:submitted:<key>`` — set with the job's XADD, so a resubmit
    tells a run that reached the work stream from a phantom.

The tenant leads the key, so :func:`delete_tenant_state` finds every record
of a tenant. A claim and a done marker are refused once the tenant's delete
has begun (see ``queue.tenant_deleted_key``).
"""

from __future__ import annotations

import hashlib
from typing import Optional

import redis.asyncio as aioredis

from cogniverse_core.common.tenant_utils import (
    canonical_tenant_id,
    validate_tenant_id,
)
from cogniverse_runtime.ingestion_worker.queue import (
    STATUS_STREAM_KEY_PREFIX,
    TERMINAL_RECORD_KEY_PREFIX,
    IngestTenantDeletedError,
    active_key,
    tenant_deleted_key,
    tenant_ingests_key,
)

DONE_KEY_PREFIX = "ingest:done:"
INFLIGHT_KEY_PREFIX = "ingest:by_sha:"
SUBMITTED_KEY_PREFIX = "ingest:submitted:"
# Keys one delete step removes at most.
_PURGE_BATCH = 500


def compute_sha(source_url: str, profile: str, tenant_id: str) -> str:
    """The idempotency key of ``(source_url, profile, tenant_id)``: the
    canonical tenant, then the 16-hex-char SHA256 prefix of
    ``source_url|profile|tenant_id``.

    Truncating to 16 hex chars (64 bits) keeps Redis keys short while
    keeping collision probability negligible at the volumes in scope
    (≤ 10⁹ submissions = 1 in 5×10⁹ collision rate).
    """
    if not source_url or not profile or not tenant_id:
        raise ValueError(
            f"compute_sha requires non-empty source_url, profile, tenant_id; "
            f"got {source_url!r}, {profile!r}, {tenant_id!r}"
        )
    h = hashlib.sha256(f"{source_url}|{profile}|{tenant_id}".encode())
    return f"{canonical_tenant_id(tenant_id)}:{h.hexdigest()[:16]}"


async def get_existing_ingest_id(redis: aioredis.Redis, sha: str) -> Optional[str]:
    """Return the existing ingest_id for ``sha``, or None if not found.

    Checks the in-flight key first (job currently being processed),
    then the done key (job completed within the TTL window). Either is
    a valid reason to return the existing id rather than re-enqueue.
    """
    inflight = await redis.get(f"{INFLIGHT_KEY_PREFIX}{sha}")
    if inflight:
        return inflight
    done = await redis.get(f"{DONE_KEY_PREFIX}{sha}")
    return done


async def get_done_ingest_id(redis: aioredis.Redis, sha: str) -> Optional[str]:
    """Return the ingest_id of a COMPLETED run for ``sha``, or None.

    Unlike ``get_existing_ingest_id`` this ignores the in-flight key — the
    reaper uses it to distinguish "worker died before acking a finished job"
    (just settle the leftovers) from "worker died mid-processing" (re-drive
    the job), where the stale in-flight marker is present in both cases.
    """
    return await redis.get(f"{DONE_KEY_PREFIX}{sha}")


async def mark_inflight(
    redis: aioredis.Redis, sha: str, ingest_id: str, ttl_seconds: int
) -> None:
    """Record that ``ingest_id`` is in flight for ``sha``.

    The worker clears this on terminal state (the normal path). The TTL
    is a crash-recovery bound: if the worker is SIGKILLed / OOM-evicted
    between claiming the job and ``clear_inflight``, the key would
    otherwise persist forever and every future re-submission of the same
    ``(source_url, profile, tenant_id)`` would return the dead job's id
    and never re-enqueue. The TTL must exceed the longest realistic job
    duration so it never expires a live run; ``ttl_seconds=0`` disables
    it (persist forever — restores the old poisoning behaviour, for
    tests only).
    """
    if ttl_seconds > 0:
        await redis.set(f"{INFLIGHT_KEY_PREFIX}{sha}", ingest_id, ex=ttl_seconds)
    else:
        await redis.set(f"{INFLIGHT_KEY_PREFIX}{sha}", ingest_id)


# KEYS: in-flight marker, deletion mark, tenant ingest index.
# ARGV: ingest id, ttl seconds (0 keeps it).
_CLAIM_INFLIGHT_LUA = """
if redis.call('EXISTS', KEYS[2]) == 1 then
  return {'deleted'}
end
local holder = redis.call('GET', KEYS[1])
if holder then
  return {'held', holder}
end
if tonumber(ARGV[2]) > 0 then
  redis.call('SET', KEYS[1], ARGV[1], 'EX', ARGV[2])
else
  redis.call('SET', KEYS[1], ARGV[1])
end
redis.call('SADD', KEYS[3], ARGV[1])
return {'won'}
"""


async def claim_inflight(
    redis: aioredis.Redis,
    sha: str,
    ingest_id: str,
    ttl_seconds: int,
    *,
    tenant_id: str,
) -> Optional[str]:
    """Atomically claim the in-flight slot for ``sha``.

    Returns None when this call WON the claim (``ingest_id`` recorded and
    listed in the tenant's ingest index), or the ingest_id already holding
    the slot when a concurrent or earlier submission owns it — the caller
    returns that id instead of enqueuing a duplicate. The check and the
    claim run in one script, so two identical submissions racing each other
    enqueue once.

    Raises:
        IngestTenantDeletedError: The tenant's delete has begun; nothing is
            written.
    """
    reply = await redis.eval(
        _CLAIM_INFLIGHT_LUA,
        3,
        f"{INFLIGHT_KEY_PREFIX}{sha}",
        tenant_deleted_key(tenant_id),
        tenant_ingests_key(tenant_id),
        ingest_id,
        max(ttl_seconds, 0),
    )
    if reply[0] == "deleted":
        raise IngestTenantDeletedError(canonical_tenant_id(tenant_id))
    return reply[1] if reply[0] == "held" else None


async def clear_inflight(redis: aioredis.Redis, sha: str) -> None:
    """Worker calls this on terminal state (success or failure)."""
    await redis.delete(f"{INFLIGHT_KEY_PREFIX}{sha}", f"{SUBMITTED_KEY_PREFIX}{sha}")


async def is_submitted(redis: aioredis.Redis, sha: str) -> bool:
    """True if the job for ``sha`` reached the work stream.

    The committed marker is written atomically with the XADD by ``queue.submit``
    (its ``committed_key``), so a crash cannot leave the job queued without it. A
    resubmit reads this to tell a genuine in-flight run from a phantom left by a
    crash before the submit transaction. Cleared with the inflight marker on
    terminal state.
    """
    return bool(await redis.get(f"{SUBMITTED_KEY_PREFIX}{sha}"))


async def inflight_claim_age_seconds(
    redis: aioredis.Redis, sha: str, ttl_seconds: int
) -> Optional[float]:
    """Seconds since the inflight marker was claimed, derived from its
    remaining TTL. None when the marker is absent, has no TTL, or the TTL is
    disabled — the caller then cannot age-out a phantom and stays conservative.
    """
    if ttl_seconds <= 0:
        return None
    pttl = await redis.pttl(f"{INFLIGHT_KEY_PREFIX}{sha}")
    if pttl is None or pttl < 0:
        return None
    return ttl_seconds - (pttl / 1000.0)


# KEYS: done marker, deletion mark. ARGV: ingest id, ttl seconds (0 keeps it).
_MARK_DONE_LUA = """
if redis.call('EXISTS', KEYS[2]) == 1 then
  return 0
end
if tonumber(ARGV[2]) > 0 then
  redis.call('SET', KEYS[1], ARGV[1], 'EX', ARGV[2])
else
  redis.call('SET', KEYS[1], ARGV[1])
end
return 1
"""


async def mark_done(
    redis: aioredis.Redis,
    sha: str,
    ingest_id: str,
    ttl_seconds: int,
    *,
    tenant_id: str,
) -> bool:
    """Record successful completion. ``ttl_seconds=0`` keeps forever.

    Returns False, writing nothing, when the tenant's delete has begun: a
    run finishing as its tenant is deleted leaves no done marker behind.
    """
    return bool(
        await redis.eval(
            _MARK_DONE_LUA,
            2,
            f"{DONE_KEY_PREFIX}{sha}",
            tenant_deleted_key(tenant_id),
            ingest_id,
            max(ttl_seconds, 0),
        )
    )


async def clear_done(redis: aioredis.Redis, sha: str) -> None:
    """Force re-ingest for ``sha`` — drops both the done and inflight
    records so the next submission re-enqueues."""
    await redis.delete(f"{DONE_KEY_PREFIX}{sha}", f"{INFLIGHT_KEY_PREFIX}{sha}")


async def inflight_ingest_ids(redis: aioredis.Redis, shas: list[str]) -> list[str]:
    """The ingest ids in flight for any of ``shas``, in the order given."""
    if not shas:
        return []
    held = await redis.mget([f"{INFLIGHT_KEY_PREFIX}{sha}" for sha in shas])
    return [ingest_id for ingest_id in held if ingest_id]


async def clear_markers(redis: aioredis.Redis, shas: list[str]) -> int:
    """Remove the done, in-flight and submitted markers of ``shas`` so each
    submission they key ingests afresh. Returns how many keys were removed."""
    if not shas:
        return 0
    return await redis.delete(
        *[
            f"{prefix}{sha}"
            for sha in shas
            for prefix in (DONE_KEY_PREFIX, INFLIGHT_KEY_PREFIX, SUBMITTED_KEY_PREFIX)
        ]
    )


async def delete_tenant_state(redis: aioredis.Redis, tenant_id: str) -> int:
    """Mark ``tenant_id`` deleted, then remove its ingest state: the status
    stream and terminal record of every ingest in its index, the index, its
    done, in-flight and submitted markers and its active counter. Returns
    how many keys were removed.

    From the mark on, the tenant's claims, submits, done markers, terminal
    records and active-counter writes are refused, so nothing removed here is
    written again. Safe to repeat; a Redis failure raises and a repeat
    finishes the removal.
    """
    tenant = canonical_tenant_id(tenant_id)
    validate_tenant_id(tenant)
    await redis.set(tenant_deleted_key(tenant), "1")
    index = tenant_ingests_key(tenant)
    # The index goes with its last member.
    removed = await redis.exists(index)
    while True:
        ingest_ids = await redis.srandmember(index, _PURGE_BATCH)
        if not ingest_ids:
            break
        removed += await redis.delete(
            *[f"{STATUS_STREAM_KEY_PREFIX}{i}" for i in ingest_ids],
            *[f"{TERMINAL_RECORD_KEY_PREFIX}{i}" for i in ingest_ids],
        )
        await redis.srem(index, *ingest_ids)
    for prefix in (DONE_KEY_PREFIX, INFLIGHT_KEY_PREFIX, SUBMITTED_KEY_PREFIX):
        batch: list = []
        async for key in redis.scan_iter(match=f"{prefix}{tenant}:*", count=500):
            batch.append(key)
            if len(batch) == _PURGE_BATCH:
                removed += await redis.delete(*batch)
                batch = []
        if batch:
            removed += await redis.delete(*batch)
    removed += await redis.delete(active_key(tenant))
    return removed


async def clear_tenant_deleted(redis: aioredis.Redis, tenant_id: str) -> bool:
    """Remove the deletion mark of ``tenant_id`` so it ingests again; False
    when it was not marked."""
    return bool(await redis.delete(tenant_deleted_key(tenant_id)))
