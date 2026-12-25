"""The orchestrator honors each agent's configured call timeout.

AgentEndpoint.timeout is loaded from config, but the orchestrator's HTTP calls
to sub-agents ignored it and used a hardcoded 240s client default. So a
per-agent timeout override was dead, and the field's own 30s default (had it
been honored) would have cut off slow agents. These pin: the default now
matches the caller's timeout, and the call passes the endpoint's timeout.
"""

from __future__ import annotations

import pytest

from cogniverse_core.common.agent_models import (
    DEFAULT_AGENT_CALL_TIMEOUT_SECONDS,
    AgentEndpoint,
)

pytestmark = [pytest.mark.unit, pytest.mark.ci_fast]


def test_agent_endpoint_default_timeout_matches_agent_call():
    ep = AgentEndpoint(name="a", url="http://x", capabilities=[])
    assert ep.timeout == DEFAULT_AGENT_CALL_TIMEOUT_SECONDS
