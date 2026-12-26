"""What a request's session is told while the request runs.

``POST /agents/{agent}/message`` puts messages on the inbound queue of a
session (``cogniverse_core.messaging``). A request that runs in steps opens
that queue with ``RequestSteering.open`` and reads it between its steps: a
message tagged ``stop`` ends the request before its next step, and the
content of one tagged ``constraint`` or ``interrupt`` is handed to the
request's next planning step.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any, Awaitable, Callable, Dict, List, Optional, TypeVar

from cogniverse_core.messaging_redis import resolve_inbound_queue_registry
from cogniverse_foundation.telemetry.request_degradation import record_degradation

logger = logging.getLogger(__name__)

STEERING_UNAVAILABLE = "steering_unavailable"
USER_STOP = "user_stop"
STOP_TAG = "stop"
CONSTRAINT_TAGS = frozenset({"constraint", "interrupt"})

# One call to the queue's store: a store that does not answer within it is
# treated as down, and the request goes on unsteered.
STEERING_CALL_BUDGET_S = 2.0

_T = TypeVar("_T")


class RequestStopped(Exception):
    """The request's session was told to stop before the named step."""

    def __init__(self, step: str) -> None:
        super().__init__(f"stopped before {step}")
        self.step = step


async def _within_budget(call: Awaitable[_T]) -> _T:
    return await asyncio.wait_for(call, STEERING_CALL_BUDGET_S)


class RequestSteering:
    """The inbound queue of one request's session, read between its steps.

    A queue that cannot be opened, read or closed leaves the request running
    unsteered and is recorded as degraded (``STEERING_UNAVAILABLE``)."""

    def __init__(
        self, session_id: Optional[str], registry: Any = None, queue: Any = None
    ) -> None:
        self._session_id = session_id
        self._registry = registry
        self._queue = queue
        self._pending: List[str] = []
        self.applied: List[str] = []
        self.stopped_before: Optional[str] = None

    @classmethod
    async def open(
        cls, session_id: Optional[str], tenant_id: str, redis_url: Callable[[], str]
    ) -> "RequestSteering":
        """The steering of a request of ``tenant_id`` in ``session_id``,
        its queue registered so the session accepts messages, in the store
        ``redis_url`` names when called (a blocking read; the process's own
        memory for an empty one). A request with no session is not steered.
        A session another tenant holds is left to that tenant: this request
        runs unsteered."""
        if not session_id:
            return cls(None)
        try:
            registry = await _within_budget(
                resolve_inbound_queue_registry(await asyncio.to_thread(redis_url))
            )
            queue = await _within_budget(
                registry.get_or_create_queue(session_id, tenant_id)
            )
        except Exception as exc:
            cls._unavailable(session_id, "open", exc)
            return cls(session_id)
        return cls(session_id, registry, queue)

    @staticmethod
    def _unavailable(session_id: str, during: str, exc: BaseException) -> None:
        detail = f"{during} session {session_id}: {type(exc).__name__}: {exc}"
        logger.warning("Request steering unavailable (%s)", detail)
        record_degradation(STEERING_UNAVAILABLE, detail)

    async def check(self, step: str) -> None:
        """Read what the session was sent since the last step.

        Raises:
            RequestStopped: a message told the request to stop; ``step`` is
                the step it did not take.
        """
        if self.stopped_before is not None:
            raise RequestStopped(self.stopped_before)
        if self._queue is None:
            return
        try:
            messages = await _within_budget(self._queue.drain())
        except Exception as exc:
            self._unavailable(self._session_id, "read", exc)
            self._queue = None
            return
        for message in messages:
            if STOP_TAG in message.tags:
                self.stopped_before = step
                raise RequestStopped(step)
            if CONSTRAINT_TAGS & set(message.tags) and message.content:
                self._pending.append(message.content)

    async def stopped(self, step: str) -> bool:
        """Whether the session was told to stop, read before ``step``."""
        try:
            await self.check(step)
        except RequestStopped:
            return True
        return False

    def constraints(self) -> List[str]:
        """What the session asked for that no planning step has read yet."""
        return list(self._pending)

    def mark_applied(self, constraints: List[str]) -> None:
        """Note that a planning step read ``constraints``."""
        for constraint in constraints:
            self._pending.remove(constraint)
            self.applied.append(constraint)

    def reply(self) -> Dict[str, Any]:
        """The reply fields naming what steering did: none when the session
        was sent nothing that changed the request, else ``steering`` with
        the constraints ``applied`` and, for a stopped request, its
        ``exit_reason`` (``USER_STOP``) and the step it ``stopped_before``."""
        if self.stopped_before is None and not self.applied:
            return {}
        block: Dict[str, Any] = {"applied": list(self.applied)}
        if self.stopped_before is not None:
            block = {
                "exit_reason": USER_STOP,
                "stopped_before": self.stopped_before,
                **block,
            }
        return {"steering": block}

    async def close(self) -> None:
        """End the session: it accepts no further message."""
        if self._registry is None:
            return
        try:
            await _within_budget(self._registry.close_queue(self._session_id))
        except Exception as exc:
            self._unavailable(self._session_id, "close", exc)
