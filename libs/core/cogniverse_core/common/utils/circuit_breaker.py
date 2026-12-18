"""Per-dependency circuit breaker.

When a downstream dependency (Vespa, an LM endpoint, Phoenix, the OpenShell
sandbox gateway) is down, dialing it on every request and eating the full
timeout serially stalls the worker pool. A breaker trips ``OPEN`` after enough
failures in a rolling window and then fails fast — raising
:class:`CircuitOpenError` immediately instead of dialing — until a reset window
elapses, when a single ``HALF_OPEN`` trial probes recovery. Only a trial that
returns closes the breaker; a trial that raises or is cancelled sends it back
to ``OPEN`` for another reset window.

Composes with :mod:`.retry`: wrap the outermost boundary call in the breaker and
let ``retry_with_backoff`` sit inside it, so transient blips are retried but a
sustained outage stops being retried once the breaker opens.

State is shared per dependency name via :meth:`CircuitBreaker.get`, so every
caller of the same dependency sees the same breaker.
"""

from __future__ import annotations

import logging
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Awaitable, Callable, Deque, Dict, Tuple, Type, TypeVar

logger = logging.getLogger(__name__)

T = TypeVar("T")


class CircuitState(Enum):
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


class CircuitOpenError(RuntimeError):
    """Raised while a breaker is OPEN — the call was not attempted.

    ``retry_after_s`` is how long until the breaker admits a trial call; 0
    while a trial is already in flight.
    """

    def __init__(self, name: str, retry_after_s: float):
        super().__init__(
            f"Circuit '{name}' is open; call rejected, retry after {retry_after_s:.1f}s"
        )
        self.name = name
        self.retry_after_s = retry_after_s


@dataclass
class BreakerConfig:
    """Per-dependency breaker settings.

    ``failure_threshold`` failures within ``window_s`` trip the breaker OPEN for
    ``reset_timeout_s``; then one HALF_OPEN trial decides CLOSED vs OPEN.
    A ``failure_threshold`` of 0 disables the breaker (calls always pass through).
    """

    name: str
    failure_threshold: int = 5
    window_s: float = 60.0
    reset_timeout_s: float = 30.0
    half_open_max_calls: int = 1
    counted_exceptions: Tuple[Type[BaseException], ...] = (Exception,)
    # Injectable monotonic clock for deterministic tests.
    clock: Callable[[], float] = field(default=time.monotonic)


class CircuitBreaker:
    _registry: Dict[str, "CircuitBreaker"] = {}
    _registry_lock = threading.Lock()

    @classmethod
    def get(cls, config: BreakerConfig) -> "CircuitBreaker":
        """Return the shared breaker for ``config.name`` (created once)."""
        with cls._registry_lock:
            existing = cls._registry.get(config.name)
            if existing is None:
                existing = cls(config)
                cls._registry[config.name] = existing
            return existing

    @classmethod
    def reset_registry(cls) -> None:
        """Drop all breakers — for test isolation."""
        with cls._registry_lock:
            cls._registry.clear()

    def __init__(self, config: BreakerConfig):
        self.config = config
        self._lock = threading.Lock()
        self._state = CircuitState.CLOSED
        self._failures: Deque[float] = deque()
        self._opened_at: float = 0.0
        self._half_open_calls: int = 0
        self._generation = 0

    @property
    def state(self) -> CircuitState:
        with self._lock:
            self._maybe_half_open()
            return self._state

    def _now(self) -> float:
        return self.config.clock()

    def _maybe_half_open(self) -> None:
        """OPEN → HALF_OPEN once the reset window has elapsed. Caller holds lock."""
        if (
            self._state is CircuitState.OPEN
            and self._now() - self._opened_at >= self.config.reset_timeout_s
        ):
            self._state = CircuitState.HALF_OPEN
            self._half_open_calls = 0
            logger.warning(
                "Circuit '%s' HALF_OPEN — probing recovery", self.config.name
            )

    def _before_call(self) -> tuple[int, bool] | None:
        """Admit the call and return what it holds: the state generation it
        entered in, and whether it took the HALF_OPEN recovery slot. ``None``
        for a disabled breaker. Raises CircuitOpenError if the call must not
        proceed."""
        if self.config.failure_threshold <= 0:
            return None
        with self._lock:
            self._maybe_half_open()
            if self._state is CircuitState.OPEN:
                raise CircuitOpenError(
                    self.config.name,
                    self.config.reset_timeout_s - (self._now() - self._opened_at),
                )
            if self._state is CircuitState.HALF_OPEN:
                if self._half_open_calls >= self.config.half_open_max_calls:
                    raise CircuitOpenError(self.config.name, 0.0)
                self._half_open_calls += 1
            return self._generation, self._state is CircuitState.HALF_OPEN

    def _release_slot(self, admission: tuple[int, bool] | None) -> None:
        if admission is None or not admission[1]:
            return
        with self._lock:
            if admission[0] == self._generation:
                self._half_open_calls -= 1

    def _on_success(self, admission: tuple[int, bool] | None) -> None:
        if admission is None:
            return
        with self._lock:
            if admission[0] != self._generation:
                return
            if self._state is CircuitState.HALF_OPEN:
                logger.warning("Circuit '%s' CLOSED — recovered", self.config.name)
                self._generation += 1
            self._state = CircuitState.CLOSED
            self._failures.clear()
            self._half_open_calls = 0

    def _on_failure(self, admission: tuple[int, bool] | None, counted: bool) -> None:
        """Record how an admitted call ended without succeeding.

        The recovery trial concludes its own generation: it closes the breaker
        only by returning, so any other exit — a counted failure, an uncounted
        one, a cancellation — puts the breaker back to OPEN for another reset
        window. A counted failure from any other call enters the rolling
        window whatever generation admitted it: the dependency did fail, and a
        recovery that raced ahead of the answer does not unmake that.
        """
        if admission is None:
            return
        with self._lock:
            now = self._now()
            if admission[1] and admission[0] == self._generation:
                self._trip(now)
                return
            if not counted:
                return
            self._failures.append(now)
            cutoff = now - self.config.window_s
            while self._failures and self._failures[0] < cutoff:
                self._failures.popleft()
            if (
                self._state is not CircuitState.OPEN
                and len(self._failures) >= self.config.failure_threshold
            ):
                self._trip(now)

    def _trip(self, now: float) -> None:
        """Move to OPEN. Caller holds lock."""
        was = self._state
        self._generation += 1
        self._state = CircuitState.OPEN
        self._opened_at = now
        self._failures.clear()
        self._half_open_calls = 0
        if was is not CircuitState.OPEN:
            logger.warning(
                "Circuit '%s' OPEN — failing fast for %.0fs",
                self.config.name,
                self.config.reset_timeout_s,
            )

    def _counts(self, exc: BaseException) -> bool:
        return isinstance(exc, self.config.counted_exceptions)

    def call(self, fn: Callable[..., T], *args, **kwargs) -> T:
        """Run ``fn`` through the breaker (sync)."""
        admission = self._before_call()
        try:
            result = fn(*args, **kwargs)
        except BaseException as exc:
            self._on_failure(admission, self._counts(exc))
            raise
        else:
            self._on_success(admission)
            return result
        finally:
            self._release_slot(admission)

    async def acall(self, fn: Callable[..., Awaitable[T]], *args, **kwargs) -> T:
        """Run an awaitable ``fn`` through the breaker (async)."""
        admission = self._before_call()
        try:
            result = await fn(*args, **kwargs)
        except BaseException as exc:
            self._on_failure(admission, self._counts(exc))
            raise
        else:
            self._on_success(admission)
            return result
        finally:
            self._release_slot(admission)


def circuit_breaker(config: BreakerConfig):
    """Decorator form: wrap a function in the shared breaker for ``config.name``."""

    def decorator(fn: Callable[..., T]) -> Callable[..., T]:
        breaker = CircuitBreaker.get(config)

        def wrapper(*args, **kwargs) -> T:
            return breaker.call(fn, *args, **kwargs)

        wrapper.__wrapped__ = fn  # type: ignore[attr-defined]
        return wrapper

    return decorator


__all__ = [
    "BreakerConfig",
    "CircuitBreaker",
    "CircuitOpenError",
    "CircuitState",
    "circuit_breaker",
]
