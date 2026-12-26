"""Shared agent data models"""

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import List, Optional

from cogniverse_core.common.router_vocabulary import ROUTER_SOURCES

# Default per-agent call timeout (seconds), long enough for slow agent calls
# (deep synthesis, long LM chains) when a config omits ``timeout``.
DEFAULT_AGENT_CALL_TIMEOUT_SECONDS = 240


@dataclass
class AgentEndpoint:
    """Agent endpoint configuration with health monitoring"""

    name: str
    url: str
    capabilities: List[str]
    # True when the agent emits its answer as real per-token output, so a
    # streaming consumer can forward tokens instead of falling back to
    # whole-chunk delivery. Declared in the agent's config entry.
    streams_answer_tokens: bool = False
    health_endpoint: str = "/health"
    process_endpoint: str = "/process"
    timeout: int = DEFAULT_AGENT_CALL_TIMEOUT_SECONDS
    # What the agent does, as the router reads it when it names an agent to
    # take a step of a planned request.
    description: str = ""
    # The sources the agent serves, among ``ROUTER_SOURCES``. With the
    # capability of a reply form (``CAPABILITY_OF_FORM``) it makes the agent
    # one the gateway can route that form of reply for those sources to.
    modalities: List[str] = field(default_factory=list)
    last_health_check: Optional[datetime] = None
    health_status: str = "unknown"  # unknown, healthy, unhealthy, unreachable
    health_check_interval: int = 60  # seconds

    def __post_init__(self) -> None:
        unknown = [m for m in self.modalities if m not in ROUTER_SOURCES]
        if unknown:
            raise ValueError(
                f"Agent '{self.name}' declares modalities {unknown}; a modality "
                f"is one of {list(ROUTER_SOURCES)}"
            )

    def is_healthy(self) -> bool:
        """Check if agent is considered healthy"""
        return self.health_status == "healthy"

    def needs_health_check(self) -> bool:
        """Check if agent needs a health check"""
        if not self.last_health_check:
            return True
        # Normalise stored stamp to aware UTC so a registry written before
        # the tz-aware switch doesn't crash the subtraction.
        stored = self.last_health_check
        if stored.tzinfo is None:
            stored = stored.replace(tzinfo=timezone.utc)
        elapsed = (datetime.now(timezone.utc) - stored).total_seconds()
        return elapsed >= self.health_check_interval
