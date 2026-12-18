"""Redis Streams-backed ingestion queue.

Producer-consumer split:
  submit() — runtime POST /ingest, XADDs to ``ingest:queue``.
  claim()  — ingestor worker XREADGROUP with BLOCK, exclusive ownership
             until ack() or until the pending entry is reclaimed by
             another consumer (handled outside this module).
  ack()    — worker on terminal state, XACKs then XDELs the message id
             so completed jobs leave the stream (XLEN = live backlog).

A tenant's delete marks it deleted (``ingest:deleted-tenant:<tenant>``) before
it removes the tenant's ingest state. Every write that creates tenant state —
a submit, the active counter, a status event, a terminal record, a done
marker — checks the mark in the script that writes, and a marked tenant's
write is refused, so no state of the tenant lands after its delete began.
Each ingest id is listed in its tenant's index
(``ingest:tenant-ingests:<tenant>``) in the script that claims it and in every
script that writes its status stream, so the delete finds the tenant's status
streams and terminal records.
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass
from typing import List, Optional

import redis.asyncio as aioredis
from redis.exceptions import RedisError, ResponseError

from cogniverse_core.common.tenant_utils import canonical_tenant_id

logger = logging.getLogger(__name__)


class TerminalStatusUnpublished(Exception):
    """Redis refused or dropped the write of an ingest's terminal status
    event and its terminal record."""


class StatusUnpublished(Exception):
    """Redis refused or dropped the write of an ingest's status event."""


class IngestTenantDeletedError(RuntimeError):
    """A submit of a tenant whose delete has begun; nothing of it is
    written."""

    def __init__(self, tenant_id: str):
        super().__init__(
            f"Tenant '{tenant_id}' has been deleted; its ingests are not queued "
            "until the tenant is created again"
        )
        self.tenant_id = tenant_id


def _int_env(name: str, default: int) -> int:
    """Parse an int env var, falling back to ``default`` on a malformed value.

    A bad value (e.g. a typo'd number) would otherwise raise at import and
    crash-loop the worker instead of degrading to the default with a warning.
    """
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    try:
        return int(raw)
    except ValueError:
        logger.warning("Invalid %s=%r; using default %d", name, raw, default)
        return default


QUEUE_STREAM = "ingest:queue"
ACTIVE_KEY_PREFIX = "ingest:active:"
TENANT_DELETED_KEY_PREFIX = "ingest:deleted-tenant:"
TENANT_INGESTS_KEY_PREFIX = "ingest:tenant-ingests:"


def tenant_deleted_key(tenant_id: str) -> str:
    """The mark a delete of ``tenant_id`` sets before removing its state."""
    return f"{TENANT_DELETED_KEY_PREFIX}{canonical_tenant_id(tenant_id)}"


def tenant_ingests_key(tenant_id: str) -> str:
    """The set of ``tenant_id``'s ingest ids."""
    return f"{TENANT_INGESTS_KEY_PREFIX}{canonical_tenant_id(tenant_id)}"


def active_key(tenant_id: str) -> str:
    return f"{ACTIVE_KEY_PREFIX}{canonical_tenant_id(tenant_id)}"


# Self-healing TTL on the per-tenant active counter. The counter is decremented
# in the worker's terminal cleanup; a job that's incremented but never reaches
# cleanup (e.g. a poison message redelivered forever) would leak it and wedge
# backpressure. Each increment refreshes the TTL, so a continuously-ingesting
# tenant keeps the key alive while a stale leaked counter expires on its own.
# Must exceed the longest expected ingestion job.
ACTIVE_TTL_SECONDS = _int_env("INGEST_ACTIVE_TTL_SECONDS", 3600)

# Per-job status stream bounds. Without them each ingest left an immortal
# ``ingest:status:<id>`` stream in Redis: no length cap (a chatty job grew it
# unbounded) and no TTL (it lived forever after the job finished). The cap
# keeps the most recent events; the sliding TTL reclaims a finished job's
# stream while a still-active job keeps refreshing it.
STATUS_STREAM_MAXLEN = _int_env("INGEST_STATUS_STREAM_MAXLEN", 1000)
STATUS_STREAM_TTL_SECONDS = _int_env("INGEST_STATUS_STREAM_TTL_SECONDS", 6 * 60 * 60)


@dataclass(frozen=True)
class IngestJob:
    """One queue entry. ``message_id`` is the Redis Stream id; the
    worker passes it back to ack()."""

    message_id: str
    ingest_id: str
    source_url: str
    profile: str
    tenant_id: str
    sha: str


async def ensure_consumer_group(redis: aioredis.Redis, group: str) -> None:
    """Create the consumer group if it doesn't exist.

    ``MKSTREAM`` creates an empty stream if needed so the first call on
    a fresh deployment succeeds. ``BUSYGROUP`` is the
    already-exists error and is silently ignored.
    """
    try:
        await redis.xgroup_create(QUEUE_STREAM, group, id="0", mkstream=True)
    except ResponseError as exc:
        if "BUSYGROUP" not in str(exc):
            raise


# KEYS: deletion mark, queue stream, tenant ingest index, committed marker
# (or a key never set). ARGV: committed ttl, ingest id, then the entry's
# fields and values.
_SUBMIT_LUA = """
if redis.call('EXISTS', KEYS[1]) == 1 then
  return false
end
local fields = {}
for i = 3, #ARGV do fields[#fields + 1] = ARGV[i] end
local id = redis.call('XADD', KEYS[2], '*', unpack(fields))
redis.call('SADD', KEYS[3], ARGV[2])
if KEYS[4] ~= '' then
  if tonumber(ARGV[1]) > 0 then
    redis.call('SET', KEYS[4], '1', 'EX', ARGV[1])
  else
    redis.call('SET', KEYS[4], '1')
  end
end
return id
"""


async def submit(
    redis: aioredis.Redis,
    ingest_id: str,
    source_url: str,
    profile: str,
    tenant_id: str,
    sha: str,
    committed_key: str | None = None,
    committed_ttl_seconds: int = 0,
) -> str:
    """XADD a new ingestion request. Returns the Redis message id.

    The XADD, the ingest's entry in its tenant's index and, when
    ``committed_key`` is given, a SET of that marker run in one script, so a
    crash can never leave the job on the work stream without its committed
    marker. A resubmit reads that marker to tell a genuine in-flight run from
    a phantom.

    Raises:
        IngestTenantDeletedError: The tenant's delete has begun; nothing is
            written.
    """
    fields = {
        "ingest_id": ingest_id,
        "source_url": source_url,
        "profile": profile,
        "tenant_id": tenant_id,
        "sha": sha,
    }
    message_id = await redis.eval(
        _SUBMIT_LUA,
        4,
        tenant_deleted_key(tenant_id),
        QUEUE_STREAM,
        tenant_ingests_key(tenant_id),
        committed_key or "",
        committed_ttl_seconds,
        ingest_id,
        *[item for pair in fields.items() for item in pair],
    )
    if message_id is None:
        raise IngestTenantDeletedError(canonical_tenant_id(tenant_id))
    return message_id


async def claim(
    redis: aioredis.Redis,
    group: str,
    consumer_id: str,
    *,
    terminal_ttl_seconds: int,
    block_ms: int = 5000,
    count: int = 1,
) -> List[IngestJob]:
    """Block-pull the next ``count`` entries assigned to this consumer.

    Returns ``[]`` after ``block_ms`` if no work appears. Each returned
    entry is now exclusively owned by ``consumer_id`` until it's ACKed
    (or the pending entry is reclaimed by another consumer via XCLAIM,
    handled outside this module by a separate reaper). A malformed entry
    is settled with a failed terminal record kept ``terminal_ttl_seconds``.
    """
    response = await redis.xreadgroup(
        groupname=group,
        consumername=consumer_id,
        streams={QUEUE_STREAM: ">"},
        count=count,
        block=block_ms,
    )
    if not response:
        return []
    jobs: List[IngestJob] = []
    for _stream, entries in response:
        for message_id, fields in entries:
            job = _parse_entry(message_id, fields)
            if job is None:
                await settle_malformed_entry(
                    redis, fields, terminal_ttl_seconds=terminal_ttl_seconds
                )
                await ack(redis, group, message_id)
                continue
            jobs.append(job)
    return jobs


async def settle_malformed_entry(
    redis: aioredis.Redis, fields: dict, *, terminal_ttl_seconds: int
) -> None:
    """Best-effort resolve a client whose submission produced a malformed entry.

    A version-skew entry can still carry ``ingest_id`` / ``sha`` even when a
    newer required field is missing. Publish a failed terminal (kept as the
    ingest's terminal record for ``terminal_ttl_seconds``) so a client polling
    status stops waiting for a job that will never run, and release the
    inflight idempotency marker so a resubmit is not blocked for the 6h TTL.
    The active counter is intentionally left alone (it self-heals via its TTL,
    and decrementing here could free a slot a different running job holds).
    Every step is best-effort; missing fields are skipped.
    """
    ingest_id = fields.get("ingest_id")
    if ingest_id:
        try:
            await publish_terminal_status(
                redis,
                ingest_id,
                {
                    "state": "failed",
                    "ingest_id": ingest_id,
                    "error": "malformed queue entry (producer/consumer version skew)",
                    "error_type": "MalformedQueueEntry",
                },
                tenant_id=fields.get("tenant_id"),
                record_ttl_seconds=terminal_ttl_seconds,
            )
        except Exception:
            logger.exception(
                "settle malformed: terminal status publish failed for %s", ingest_id
            )
    sha = fields.get("sha")
    if sha:
        try:
            from cogniverse_runtime.ingestion_worker import idempotency

            await idempotency.clear_inflight(redis, sha)
        except Exception:
            logger.exception("settle malformed: clear_inflight failed for %s", sha)


def _parse_entry(message_id: str, fields: dict) -> Optional[IngestJob]:
    """Decode one stream entry, or None for a malformed one.

    An entry missing a required field (external XADD, producer/consumer
    version skew) can never be processed. Returning None instead of raising
    keeps one bad entry from aborting the whole claim/reclaim batch and
    stalling the reaper's orphan recovery behind it; callers settle the
    client (see settle_malformed_entry) and ack the malformed entry away.
    """
    try:
        return IngestJob(
            message_id=message_id,
            ingest_id=fields["ingest_id"],
            source_url=fields["source_url"],
            profile=fields["profile"],
            tenant_id=fields["tenant_id"],
            sha=fields["sha"],
        )
    except KeyError as exc:
        logger.error(
            "dropping malformed queue entry %s (missing %s): %r",
            message_id,
            exc,
            fields,
        )
        return None


async def autoclaim(
    redis: aioredis.Redis,
    group: str,
    consumer_id: str,
    *,
    min_idle_ms: int,
    terminal_ttl_seconds: int,
    start_id: str = "0-0",
    count: int = 10,
) -> tuple:
    """XAUTOCLAIM entries pending longer than ``min_idle_ms`` over to
    ``consumer_id``. Returns ``(next_cursor, jobs)``; a next_cursor of
    ``"0-0"`` means the scan wrapped and the PEL holds nothing further to
    examine. Entries that were XDEL'd from the stream while still pending
    are dropped from the PEL by Redis itself and never surface as jobs. A
    malformed entry is settled as in ``claim``.
    """
    response = await redis.xautoclaim(
        QUEUE_STREAM,
        group,
        consumer_id,
        min_idle_time=min_idle_ms,
        start_id=start_id,
        count=count,
    )
    # Redis 7+ replies (cursor, entries, deleted); Redis 6 omits the third.
    next_cursor, entries = response[0], response[1]
    jobs: List[IngestJob] = []
    for message_id, fields in entries:
        if not fields:
            continue
        job = _parse_entry(message_id, fields)
        if job is None:
            await settle_malformed_entry(
                redis, fields, terminal_ttl_seconds=terminal_ttl_seconds
            )
            await ack(redis, group, message_id)
            continue
        jobs.append(job)
    return next_cursor, jobs


async def refresh_claim(
    redis: aioredis.Redis, group: str, consumer_id: str, message_id: str
) -> bool:
    """Reset the PEL idle clock on a claimed entry (XCLAIM to self).

    XAUTOCLAIM reclaims on idle time alone — it cannot tell a crashed
    owner from a live one mid-pipeline. The worker heartbeats this while
    processing, so the reaper's min-idle threshold only ever fires on
    entries whose owner stopped heartbeating. ``justid`` leaves the
    delivery counter untouched: heartbeats must not advance the
    poison-message cap. Returns True if the entry was still pending.
    """
    claimed = await redis.xclaim(
        QUEUE_STREAM,
        group,
        consumer_id,
        min_idle_time=0,
        message_ids=[message_id],
        justid=True,
    )
    return bool(claimed)


async def times_delivered(redis: aioredis.Redis, group: str, message_id: str) -> int:
    """How many times ``message_id`` has been delivered to any consumer.

    Every XREADGROUP claim, XCLAIM and XAUTOCLAIM bumps the PEL delivery
    counter — the reaper reads it to abandon poison messages instead of
    re-driving them forever. Returns 0 for an entry no longer pending.
    """
    detail = await redis.xpending_range(
        QUEUE_STREAM, group, min=message_id, max=message_id, count=1
    )
    if not detail:
        return 0
    return int(detail[0]["times_delivered"])


# Consumer names are one per pod incarnation and Redis remembers every one
# forever; the reaper drops the dead ones. The snapshot, the idle and pending
# checks and the delete run in one script: deleting a consumer discards its
# pending entries, so a name that claimed an entry between a snapshot and the
# delete would otherwise lose that entry from the PEL for good, and two
# concurrent sweeps must each report only the names they dropped themselves.
# KEYS: stream. ARGV: group, own consumer name, min idle ms.
_PRUNE_CONSUMERS_LUA = """
local removed = {}
for _, entry in ipairs(redis.call('XINFO', 'CONSUMERS', KEYS[1], ARGV[1])) do
  local name, pending, idle
  for i = 1, #entry, 2 do
    if entry[i] == 'name' then name = entry[i + 1]
    elseif entry[i] == 'pending' then pending = entry[i + 1]
    elseif entry[i] == 'idle' then idle = entry[i + 1]
    end
  end
  if name ~= ARGV[2] and pending == 0 and idle > tonumber(ARGV[3]) then
    redis.call('XGROUP', 'DELCONSUMER', KEYS[1], ARGV[1], name)
    removed[#removed + 1] = name
  end
end
return removed
"""


async def prune_consumers(
    redis: aioredis.Redis, group: str, *, keep: str, min_idle_ms: int
) -> List[str]:
    """Drop consumers idle longer than ``min_idle_ms`` that own no pending
    entry. ``keep`` (the caller's own name) is never dropped. A live worker
    re-issues XREADGROUP every claim block and heartbeats every claimed
    entry, so a name idle past the reaper threshold with nothing pending is
    a pod that is gone; if one is somehow alive its next XREADGROUP simply
    re-creates it. Returns the names dropped, in group order.
    """
    removed = await redis.eval(
        _PRUNE_CONSUMERS_LUA, 1, QUEUE_STREAM, group, keep, min_idle_ms
    )
    return [name.decode() if isinstance(name, bytes) else name for name in removed]


async def ack(redis: aioredis.Redis, group: str, message_id: str) -> int:
    """XACK then XDEL the message so a terminal job leaves the stream.

    XACK alone only clears the PEL; the entry lingers in the stream and
    XLEN (queue_depth, the cluster backpressure axis) keeps counting
    completed jobs, so after queue_depth_limit lifetime submissions every
    new submit 429s and Redis memory grows unbounded. XDEL removes the
    entry, bounding both XLEN and memory to the live (unacked) backlog.

    Returns 1 if the message was pending, 0 otherwise (already acked or
    never delivered to this group).
    """
    acked = await redis.xack(QUEUE_STREAM, group, message_id)
    await redis.xdel(QUEUE_STREAM, message_id)
    return acked


async def queue_depth(redis: aioredis.Redis) -> int:
    """XLEN the queue stream — used by backpressure to decide 429."""
    return await redis.xlen(QUEUE_STREAM)


# INCR and EXPIRE in one atomic script: with two round-trips, a connection
# drop after the INCR leaked a +1 with NO TTL, and the submit-side
# compensation (which never saw the increment succeed) couldn't decrement
# it — wedging the tenant's backpressure until a later increment happened
# to re-arm the TTL. A deleted tenant's counter is not created again.
# KEYS: counter, deletion mark.
_INCR_WITH_TTL_LUA = """
if redis.call('EXISTS', KEYS[2]) == 1 then
  return -1
end
local v = redis.call('INCR', KEYS[1])
redis.call('EXPIRE', KEYS[1], ARGV[1])
return v
"""


async def increment_active(redis: aioredis.Redis, tenant_id: str) -> int:
    """Atomically INCR the per-tenant active counter with a fresh TTL.

    The TTL self-heals a leaked counter (incremented but never
    decremented) instead of wedging backpressure forever.

    Raises:
        IngestTenantDeletedError: The tenant's delete has begun; the counter
            is not written.
    """
    new_val = int(
        await redis.eval(
            _INCR_WITH_TTL_LUA,
            2,
            active_key(tenant_id),
            tenant_deleted_key(tenant_id),
            ACTIVE_TTL_SECONDS,
        )
    )
    if new_val < 0:
        raise IngestTenantDeletedError(canonical_tenant_id(tenant_id))
    return new_val


# DECR and clamp-at-zero in one atomic script: with two round-trips, a
# concurrent increment landing between the DECR (which saw <= 0) and the
# trailing SET 0 was clobbered — the counter undercounted an in-flight job,
# weakening per-tenant backpressure until the next increment. A deleted
# tenant's counter is left absent. KEYS: counter, deletion mark.
_DECR_FLOOR_LUA = """
if redis.call('EXISTS', KEYS[2]) == 1 then
  return 0
end
local v = redis.call('DECR', KEYS[1])
if v < 0 then
    redis.call('SET', KEYS[1], 0)
    return 0
end
return v
"""


async def decrement_active(redis: aioredis.Redis, tenant_id: str) -> int:
    """Atomically DECR the per-tenant active counter, clamped at 0.

    Worker calls this on terminal state. The atomic floor keeps a stray
    double-decrement (e.g. duplicate terminal-event flush) from leaving the
    counter negative and underflowing the backpressure check, without a
    two-round-trip window a concurrent increment could be lost in. A deleted
    tenant's counter is not written.
    """
    new_val = await redis.eval(
        _DECR_FLOOR_LUA, 2, active_key(tenant_id), tenant_deleted_key(tenant_id)
    )
    return int(new_val)


async def get_active(redis: aioredis.Redis, tenant_id: str) -> int:
    """Read the current per-tenant active counter."""
    raw = await redis.get(active_key(tenant_id))
    return int(raw) if raw else 0


# ---------------------------------------------------------------------------
# Status streams (per-job event log)
# ---------------------------------------------------------------------------


STATUS_STREAM_KEY_PREFIX = "ingest:status:"
# An ingest's terminal status event, kept as long as its done marker so its
# outcome stays readable after the status stream expires.
TERMINAL_RECORD_KEY_PREFIX = "ingest:terminal:"

# Status states after which a job's stream receives no further events.
# ``partial``: some segments were indexed and the rest are named as failed.
TERMINAL_STATUS_STATES = frozenset({"complete", "partial", "failed", "cancelled"})


def _status_stream_key(ingest_id: str) -> str:
    return f"{STATUS_STREAM_KEY_PREFIX}{ingest_id}"


def _terminal_record_key(ingest_id: str) -> str:
    return f"{TERMINAL_RECORD_KEY_PREFIX}{ingest_id}"


# KEYS: deletion mark, status stream, tenant ingest index. ARGV: event json,
# stream maxlen, stream ttl, ingest id. Returns the stream entry id, or false
# for a deleted tenant, whose stream is not written.
_PUBLISH_STATUS_LUA = """
if redis.call('EXISTS', KEYS[1]) == 1 then
  return false
end
local id = redis.call('XADD', KEYS[2], 'MAXLEN', ARGV[2], '*', 'data', ARGV[1])
redis.call('EXPIRE', KEYS[2], ARGV[3])
redis.call('SADD', KEYS[3], ARGV[4])
return id
"""


async def publish_status(
    redis: aioredis.Redis, ingest_id: str, event: dict, *, tenant_id: str
) -> Optional[str]:
    """Append one status event to the job's stream; returns its entry id.

    Events are JSON-serialised into a single ``data`` field so any
    nested structure (progress dicts, artifact lists) round-trips
    without being flattened into stream fields.

    The stream is capped (``MAXLEN``) and given a sliding TTL so it can't grow
    unbounded and is reclaimed after the job goes quiet, instead of leaking one
    immortal stream per ingest. The append, the TTL and the ingest's entry in
    its tenant's index commit in one script, which writes nothing and returns
    None once the tenant's delete has begun.

    Raises:
        StatusUnpublished: Redis refused or dropped the write; names the
            state, the ingest and its tenant.
    """
    try:
        return await redis.eval(
            _PUBLISH_STATUS_LUA,
            3,
            tenant_deleted_key(tenant_id),
            _status_stream_key(ingest_id),
            tenant_ingests_key(tenant_id),
            json.dumps(event),
            STATUS_STREAM_MAXLEN,
            STATUS_STREAM_TTL_SECONDS,
            ingest_id,
        )
    except RedisError as exc:
        raise StatusUnpublished(
            f"status {event.get('state')!r} for ingest {ingest_id} of tenant "
            f"{canonical_tenant_id(tenant_id)} was not stored"
        ) from exc


# KEYS: deletion mark (or a key never set), status stream, terminal record,
# tenant ingest index (or a key never set). ARGV: event json, stream maxlen,
# record ttl, stream ttl, ingest id. Returns the stream entry id, or false for
# a deleted tenant, whose stream and record are not written.
_PUBLISH_TERMINAL_LUA = """
if KEYS[1] ~= '' and redis.call('EXISTS', KEYS[1]) == 1 then
  return false
end
local id = redis.call('XADD', KEYS[2], 'MAXLEN', ARGV[2], '*', 'data', ARGV[1])
redis.call('EXPIRE', KEYS[2], ARGV[4])
if tonumber(ARGV[3]) > 0 then
  redis.call('SET', KEYS[3], ARGV[1], 'EX', ARGV[3])
else
  redis.call('SET', KEYS[3], ARGV[1])
end
if KEYS[4] ~= '' then
  redis.call('SADD', KEYS[4], ARGV[5])
end
return id
"""


async def publish_terminal_status(
    redis: aioredis.Redis,
    ingest_id: str,
    event: dict,
    *,
    tenant_id: Optional[str],
    record_ttl_seconds: int,
) -> Optional[str]:
    """Publish an ingest's terminal status event and keep it as its terminal
    record for ``record_ttl_seconds`` (0 keeps it forever).

    The XADD and the record SET commit in one script, so a reader never finds
    one without the other. ``tenant_id`` is the ingest's tenant, or None for
    an entry that names none. A deleted tenant's event is not written, and
    None is returned. Raises ``TerminalStatusUnpublished`` naming the ingest
    when Redis refuses or drops the write.
    """
    state = _check_terminal(event)
    try:
        return await redis.eval(
            _PUBLISH_TERMINAL_LUA,
            4,
            tenant_deleted_key(tenant_id) if tenant_id else "",
            _status_stream_key(ingest_id),
            _terminal_record_key(ingest_id),
            tenant_ingests_key(tenant_id) if tenant_id else "",
            json.dumps(event),
            STATUS_STREAM_MAXLEN,
            record_ttl_seconds,
            STATUS_STREAM_TTL_SECONDS,
            ingest_id,
        )
    except RedisError as exc:
        raise TerminalStatusUnpublished(
            f"terminal status {state!r} for ingest {ingest_id} was not stored"
        ) from exc


def _check_terminal(event: dict) -> str:
    state = event.get("state")
    if state not in TERMINAL_STATUS_STATES:
        raise ValueError(f"not a terminal status state: {state!r}")
    return state


# A claimed job's terminal event, stored before its cleanup runs: while it
# exists the job has finished but is not yet settled, and any consumer that
# holds the entry finishes the settle from it instead of re-running the job.
SETTLEMENT_KEY_PREFIX = "ingest:settle:"


def _settlement_key(message_id: str) -> str:
    return f"{SETTLEMENT_KEY_PREFIX}{message_id}"


async def record_settlement(
    redis: aioredis.Redis, job: IngestJob, event: dict, *, ttl_seconds: int
) -> None:
    """Store ``event`` as the job's pending settlement for ``ttl_seconds``
    (0 keeps it until settled). Raises ``TerminalStatusUnpublished`` naming
    the ingest when Redis refuses or drops the write."""
    state = _check_terminal(event)
    try:
        await redis.set(
            _settlement_key(job.message_id),
            json.dumps(event),
            ex=ttl_seconds if ttl_seconds > 0 else None,
        )
    except RedisError as exc:
        raise TerminalStatusUnpublished(
            f"terminal status {state!r} for ingest {job.ingest_id} was not stored"
        ) from exc


async def read_settlement(redis: aioredis.Redis, message_id: str) -> Optional[dict]:
    """The terminal event a claimed job finished with but has not settled,
    or None."""
    raw = await redis.get(_settlement_key(message_id))
    return json.loads(raw) if raw is not None else None


# Settles a finished job in one step, at most once: the record, the terminal
# event, the tenant slot release (floored at 0), the ack and the settlement's
# removal commit together, and only while the settlement exists, so a worker
# and any number of reapers settling the same entry publish one terminal and
# release one slot between them. A deleted tenant's job is acked with nothing
# of the tenant written.
# KEYS: settlement, status stream, terminal record, active counter, queue,
# deletion mark, tenant ingest index.
# ARGV: event json, stream maxlen, record ttl, stream ttl, group, message id,
# ingest id.
_SETTLE_TERMINAL_LUA = """
if redis.call('EXISTS', KEYS[1]) == 0 then
  return 0
end
if redis.call('EXISTS', KEYS[6]) == 0 then
  if tonumber(ARGV[3]) > 0 then
    redis.call('SET', KEYS[3], ARGV[1], 'EX', ARGV[3])
  else
    redis.call('SET', KEYS[3], ARGV[1])
  end
  redis.call('XADD', KEYS[2], 'MAXLEN', ARGV[2], '*', 'data', ARGV[1])
  redis.call('EXPIRE', KEYS[2], ARGV[4])
  redis.call('SADD', KEYS[7], ARGV[7])
  local v = redis.call('DECR', KEYS[4])
  if v < 0 then
    redis.call('SET', KEYS[4], 0)
  end
end
redis.call('XACK', KEYS[5], ARGV[5], ARGV[6])
redis.call('XDEL', KEYS[5], ARGV[6])
redis.call('DEL', KEYS[1])
return 1
"""


async def settle_terminal_status(
    redis: aioredis.Redis,
    group: str,
    job: IngestJob,
    event: dict,
    *,
    record_ttl_seconds: int,
) -> bool:
    """Publish ``event`` as the job's terminal status, keep it as its terminal
    record, release its tenant slot and ack it, in one step. Returns False
    when the job's settlement was already finished by another consumer.
    Raises ``TerminalStatusUnpublished`` naming the ingest when Redis refuses
    or drops the step; the entry then stays pending with its settlement."""
    state = _check_terminal(event)
    try:
        settled = await redis.eval(
            _SETTLE_TERMINAL_LUA,
            7,
            _settlement_key(job.message_id),
            _status_stream_key(job.ingest_id),
            _terminal_record_key(job.ingest_id),
            active_key(job.tenant_id),
            QUEUE_STREAM,
            tenant_deleted_key(job.tenant_id),
            tenant_ingests_key(job.tenant_id),
            json.dumps(event),
            STATUS_STREAM_MAXLEN,
            record_ttl_seconds,
            STATUS_STREAM_TTL_SECONDS,
            group,
            job.message_id,
            job.ingest_id,
        )
    except RedisError as exc:
        raise TerminalStatusUnpublished(
            f"terminal status {state!r} for ingest {job.ingest_id} was not stored"
        ) from exc
    return bool(settled)


async def read_terminal_record(redis: aioredis.Redis, ingest_id: str) -> Optional[dict]:
    """The ingest's terminal status event, or None when none is kept."""
    raw = await redis.get(_terminal_record_key(ingest_id))
    return json.loads(raw) if raw is not None else None


async def status_stream_exists(redis: aioredis.Redis, ingest_id: str) -> bool:
    return bool(await redis.exists(_status_stream_key(ingest_id)))


# EXISTS and XADD run in one script so N concurrent restores of the same
# reclaimed stream append exactly one event; a check-then-publish pair would
# let every racing caller past the empty check and stack duplicate snapshots.
# KEYS: status stream, deletion mark, tenant ingest index.
# ARGV: event json, stream maxlen, stream ttl, ingest id.
_PUBLISH_IF_ABSENT_LUA = """
if redis.call('EXISTS', KEYS[1]) == 1 or redis.call('EXISTS', KEYS[2]) == 1 then
  return 0
end
redis.call('XADD', KEYS[1], 'MAXLEN', ARGV[2], '*', 'data', ARGV[1])
redis.call('EXPIRE', KEYS[1], ARGV[3])
redis.call('SADD', KEYS[3], ARGV[4])
return 1
"""


async def publish_status_if_absent(
    redis: aioredis.Redis, ingest_id: str, event: dict, *, tenant_id: str
) -> bool:
    """Seed a status stream that no longer exists; leave a live one untouched.

    Returns True when the event was written, False when the stream exists or
    the tenant's delete has begun. Callers use this to make an ingest_id
    pollable again without writing over surviving real history.
    """
    written = await redis.eval(
        _PUBLISH_IF_ABSENT_LUA,
        3,
        _status_stream_key(ingest_id),
        tenant_deleted_key(tenant_id),
        tenant_ingests_key(tenant_id),
        json.dumps(event),
        STATUS_STREAM_MAXLEN,
        STATUS_STREAM_TTL_SECONDS,
        ingest_id,
    )
    return bool(written)


async def read_status_since(
    redis: aioredis.Redis,
    ingest_id: str,
    *,
    last_id: str = "0-0",
    block_ms: Optional[int] = None,
    count: int = 100,
) -> List[tuple]:
    """SSE call: read events newer than ``last_id``.

    Returns ``[(message_id, parsed_event), ...]`` ordered oldest first.
    Pass ``block_ms=None`` for non-blocking; pass an int to long-poll
    for new events. Caller advances ``last_id`` to the last seen
    message_id between calls.
    """
    if block_ms is not None:
        response = await redis.xread(
            streams={_status_stream_key(ingest_id): last_id},
            count=count,
            block=block_ms,
        )
    else:
        response = await redis.xrange(
            _status_stream_key(ingest_id),
            min=f"({last_id}" if last_id != "0-0" else "-",
            max="+",
            count=count,
        )
        return [(mid, json.loads(fields["data"])) for mid, fields in response]

    if not response:
        return []
    out: List[tuple] = []
    for _stream, entries in response:
        for message_id, fields in entries:
            out.append((message_id, json.loads(fields["data"])))
    return out
