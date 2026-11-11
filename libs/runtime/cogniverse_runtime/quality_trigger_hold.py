"""Holds on the quality monitor's threshold-triggered optimization runs.

While any hold is unexpired the monitor keeps evaluating but submits no
optimization run. Each holder owns one record, so a holder releases only its
own hold, and a hold that is never released lapses at its expiry.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, timezone

from cogniverse_foundation.common.tenant_utils import SYSTEM_TENANT_ID
from cogniverse_sdk.interfaces.config_store import ConfigScope, ConfigStore

HOLD_SERVICE = "quality_trigger_hold"
_HOLDER = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}")


@dataclass(frozen=True, order=True)
class TriggerHold:
    until: datetime
    holder: str


def _checked_holder(holder: str) -> str:
    if not _HOLDER.fullmatch(holder):
        raise ValueError(
            f"a trigger holder is 1-128 letters, digits, '_', '.' or '-' "
            f"starting with a letter or digit, not {holder!r}"
        )
    return holder


def hold_triggers(store: ConfigStore, holder: str, until: datetime) -> TriggerHold:
    """Hold the monitor's triggers for ``holder`` until ``until``, replacing
    any earlier hold of the same holder."""
    if until.tzinfo is None:
        raise ValueError("a trigger hold expires at a timezone-aware time")
    hold = TriggerHold(until=until.astimezone(timezone.utc), holder=holder)
    store.set_config(
        SYSTEM_TENANT_ID,
        ConfigScope.SYSTEM,
        HOLD_SERVICE,
        _checked_holder(holder),
        {"holder": holder, "until": hold.until.isoformat()},
    )
    return hold


def release_triggers(store: ConfigStore, holder: str) -> bool:
    """Release ``holder``'s hold; False when it held none."""
    return store.delete_config(
        SYSTEM_TENANT_ID, ConfigScope.SYSTEM, HOLD_SERVICE, _checked_holder(holder)
    )


def active_trigger_holds(store: ConfigStore, now: datetime) -> tuple[TriggerHold, ...]:
    """The holds unexpired at ``now``, soonest to expire first. A store that
    cannot be read raises."""
    holds = (
        TriggerHold(
            until=datetime.fromisoformat(entry.config_value["until"]),
            holder=entry.config_value["holder"],
        )
        for entry in store.list_configs(
            SYSTEM_TENANT_ID, ConfigScope.SYSTEM, HOLD_SERVICE
        )
    )
    return tuple(sorted(hold for hold in holds if hold.until > now))
