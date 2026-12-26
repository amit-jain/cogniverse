"""A graph-backend outage that drops KG enrichment is logged at WARNING."""

from __future__ import annotations

import logging
from types import SimpleNamespace

import pytest

pytestmark = pytest.mark.integration


def _build_dispatcher(monkeypatch):
    import cogniverse_foundation.telemetry.manager as tm_mod
    from cogniverse_runtime.agent_dispatcher import AgentDispatcher

    monkeypatch.setattr(
        tm_mod,
        "get_telemetry_manager",
        lambda *a, **k: SimpleNamespace(name="tm"),
        raising=True,
    )
    return AgentDispatcher(
        agent_registry=SimpleNamespace(),
        config_manager=SimpleNamespace(),
        schema_loader=SimpleNamespace(),
    )


def test_graph_bind_failure_logs_at_warning(monkeypatch, caplog):
    import cogniverse_runtime.routers.graph as graph_mod

    d = _build_dispatcher(monkeypatch)

    def _boom(tenant_id, deploy=False):
        raise RuntimeError("graph backend unavailable")

    monkeypatch.setattr(graph_mod, "get_graph_manager", _boom)

    agent = SimpleNamespace(set_graph_manager=lambda gm: None)

    with caplog.at_level(logging.WARNING, logger="cogniverse_runtime.agent_dispatcher"):
        d._bind_graph_manager(agent, "graphwarn:a")

    recs = [r for r in caplog.records if "Graph manager bind skipped" in r.getMessage()]
    assert len(recs) == 1
    assert recs[0].levelname == "WARNING"
    assert "graphwarn:a" in recs[0].getMessage()
    assert "graph backend unavailable" in recs[0].getMessage()
