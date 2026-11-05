"""Which inference services an optimization run has stopped, and which run.

A run that brings the on-demand teacher up stops a few services for room and
records them here before it stops them; its restore clears the record once
they are started again. A query whose encoder cannot be reached reads the
record to tell a paused service from an outage.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

from cogniverse_foundation.common.tenant_utils import SYSTEM_TENANT_ID
from cogniverse_sdk.interfaces.config_store import ConfigScope, ConfigStore

PAUSE_SERVICE = "serving_pause"
PAUSE_KEY = "optimization"


@dataclass(frozen=True)
class ServingPause:
    run: str
    services: tuple[str, ...]


def record_serving_pause(store: ConfigStore, run: str, services: Sequence[str]) -> None:
    """Record that ``run`` stops ``services``."""
    if not run:
        raise ValueError("a serving pause names the run that stops the services")
    store.set_config(
        SYSTEM_TENANT_ID,
        ConfigScope.SYSTEM,
        PAUSE_SERVICE,
        PAUSE_KEY,
        {"run": run, "services": sorted(set(services))},
    )


def clear_serving_pause(store: ConfigStore) -> None:
    """Record that no run stops any service."""
    store.set_config(
        SYSTEM_TENANT_ID,
        ConfigScope.SYSTEM,
        PAUSE_SERVICE,
        PAUSE_KEY,
        {"run": "", "services": []},
    )


def current_serving_pause(store: ConfigStore) -> Optional[ServingPause]:
    """The recorded pause, or None when no run stops a service. A store that
    cannot be read raises."""
    entry = store.get_config(
        SYSTEM_TENANT_ID, ConfigScope.SYSTEM, PAUSE_SERVICE, PAUSE_KEY
    )
    if entry is None or not entry.config_value.get("run"):
        return None
    value = entry.config_value
    return ServingPause(run=value["run"], services=tuple(value["services"]))


class ServingPausedError(RuntimeError):
    """A profile's query encoder is stopped for an optimization run."""

    def __init__(self, *, profile: str, service: str, run: str):
        self.profile = profile
        self.service = service
        self.run = run
        super().__init__(paused_message(profile, service, run))


def paused_message(profile: str, service: str, run: str) -> str:
    return (
        f"Search on profile {profile!r} is paused: optimization run {run} has "
        f"stopped its encoder ({service}) to make room for the teacher. It "
        "resumes when the run ends."
    )
