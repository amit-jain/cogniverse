"""A Vespa query that ran out of its time budget.

Vespa answers such a query in one of two ways: HTTP 504 with ``root.errors``
holding only code-12 ("Timed out") entries, or, when ranking ran out of time
and Vespa kept the hits it had ranked, HTTP 200 with no errors and coverage
degraded by timeout alone. Either way the endpoint answered, so the query's
own cost is the cause: callers neither retry it nor count it against the
endpoint.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Optional

VESPA_TIMEOUT_CODE = 12

_TIMEOUT_DEGRADATIONS = frozenset({"timeout", "adaptive-timeout"})


class SearchTimedOut(RuntimeError):
    """Vespa answered that the query ran out of its time budget.

    ``timeout_s`` is the budget the query carried; ``None`` when it set none
    and ran on Vespa's default.
    """

    def __init__(
        self,
        *,
        schema: str,
        ranking: str,
        timeout_s: Optional[float],
        correlation_id: str,
    ):
        self.schema = schema
        self.ranking = ranking
        self.timeout_s = timeout_s
        self.correlation_id = correlation_id
        budget = (
            "Vespa's default time budget"
            if timeout_s is None
            else f"its {timeout_s:g} s budget"
        )
        super().__init__(
            f"[{correlation_id}] Query on {schema} ranked by '{ranking}' ran out "
            f"of {budget}"
        )


def vespa_timed_out(errors: Any, coverage: Any = None) -> bool:
    """Whether a Vespa answer's only fault is that the query ran out of time:
    every entry of ``errors`` (absent or a list) is code 12, ``coverage``,
    when degraded, is degraded by timeout alone, and at least one of the two
    reports the timeout."""
    if errors is None:
        errors = []
    if not isinstance(errors, list) or not all(
        isinstance(error, Mapping) and error.get("code") == VESPA_TIMEOUT_CODE
        for error in errors
    ):
        return False
    degraded = coverage.get("degraded") if isinstance(coverage, Mapping) else None
    if degraded is None:
        degraded = {}
    if not isinstance(degraded, Mapping):
        return False
    flags = {name for name, on in degraded.items() if on}
    return flags <= _TIMEOUT_DEGRADATIONS and bool(errors or flags)


def query_timeout_s(value: Any) -> Optional[float]:
    """The budget a Vespa query body carries in ``timeout`` ("2.0s", "500ms",
    or a number of seconds), or ``None`` when it sets none."""
    if value is None:
        return None
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    if isinstance(value, str):
        text = value.strip()
        scale = 1.0
        if text.endswith("ms"):
            text, scale = text[:-2], 0.001
        elif text.endswith("s"):
            text = text[:-1]
        try:
            return float(text) * scale
        except ValueError as exc:
            raise ValueError(
                f"Vespa query timeout {value!r} is not a duration"
            ) from exc
    raise ValueError(f"Vespa query timeout {value!r} is not a duration")
