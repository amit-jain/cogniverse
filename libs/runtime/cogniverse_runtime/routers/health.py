"""Health check endpoints for runtime monitoring."""

import logging
import os
import time
from functools import lru_cache
from typing import Any, Dict, Optional

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from cogniverse_core.common.tenant_utils import SYSTEM_TENANT_ID
from cogniverse_core.registries.agent_registry import AgentRegistry
from cogniverse_core.registries.backend_registry import BackendRegistry
from cogniverse_foundation.config.lm_endpoint_availability import (
    FAILING,
    IDLE,
    NOT_SERVING,
    SERVING,
    lm_endpoint_availability,
)
from cogniverse_foundation.config.utils import create_default_config_manager
from cogniverse_runtime.http_errors import record_failure
from cogniverse_runtime.startup_wait import RUNTIME_READY_ROUTE

logger = logging.getLogger(__name__)

router = APIRouter()

# One backend probe per TTL window serves every /health + /health/ready hit —
# kubelet probes each pod every few seconds, and a fresh httpx client + Vespa
# GET per probe adds steady background load exactly when Vespa is busiest.
_PROBE_TTL_S = 5.0

# /health/ready keeps reporting ready for this long after the LAST successful
# backend probe. A tail-latency blip (Vespa p99 above the probe timeout under
# load) would otherwise fail readiness on EVERY replica at once — the Service
# loses all endpoints and a slow backend becomes a total self-inflicted
# outage. A genuine outage outlasts the grace and still flips the pod
# not-ready; /health (monitoring) stays strict and goes red immediately.
_READY_GRACE_S = 30.0

_probe_state: Dict[str, Any] = {
    "at": 0.0,
    "url": None,
    "ok": False,
    "reason": "",
    "last_ok_at": None,
}


def _reset_probe_state() -> None:
    _probe_state.update(at=0.0, url=None, ok=False, reason="", last_ok_at=None)


async def _backend_reachable_cached(base_url: Optional[str]) -> tuple[bool, str]:
    now = time.monotonic()
    if _probe_state["url"] == base_url and now - _probe_state["at"] < _PROBE_TTL_S:
        return _probe_state["ok"], _probe_state["reason"]
    ok, reason = await _backend_reachable(base_url)
    if _probe_state["url"] != base_url:
        _probe_state["last_ok_at"] = None
    _probe_state.update(at=time.monotonic(), url=base_url, ok=ok, reason=reason)
    if ok:
        _probe_state["last_ok_at"] = _probe_state["at"]
    return ok, reason


def _within_ready_grace() -> bool:
    last_ok = _probe_state["last_ok_at"]
    return last_ok is not None and time.monotonic() - last_ok <= _READY_GRACE_S


async def _backend_reachable(
    base_url: str | None, timeout: float = 3.0
) -> tuple[bool, str]:
    """Probe the configured backend's container node so health reflects real
    connectivity.

    ``BackendRegistry.list_backends()`` only counts backend *class*
    registrations, and the Vespa backend self-registers at import time — so it
    is never empty and cannot indicate whether Vespa is actually reachable.
    Without this probe /health and /health/ready report healthy/ready through a
    total backend outage and k8s routes traffic to a runtime whose every query
    fails. ``base_url`` is the backend base the lifespan resolved from config
    (``app.state.backend_base_url``); None means startup has not wired it yet.
    """
    if not base_url:
        return False, "backend base URL not configured (startup incomplete)"
    import httpx

    try:
        async with httpx.AsyncClient() as client:
            resp = await client.get(f"{base_url}/ApplicationStatus", timeout=timeout)
    except (httpx.HTTPError, OSError) as exc:
        # The reason is served on unauthenticated probes, so it names the
        # failure type only; the URL and error text go to the log.
        logger.warning("Backend probe of %s failed: %s", base_url, exc)
        return False, f"backend unreachable ({type(exc).__name__})"
    if resp.status_code != 200:
        logger.warning(
            "Backend probe of %s returned HTTP %s", base_url, resp.status_code
        )
        return False, f"backend returned HTTP {resp.status_code}"
    return True, ""


@lru_cache(maxsize=1)
def _get_agent_registry() -> AgentRegistry:
    """Build the system AgentRegistry once and reuse it across probes.

    A k8s probe loop hits /health every few seconds; rebuilding the config
    stack (re-parsing config.json) and a fresh AgentRegistry (which opens an
    httpx.AsyncClient) per probe wastes work and leaks a client each time.
    lru_cache does not cache exceptions, so a failed build still retries (and
    surfaces as 503) on the next probe.
    """
    config_manager = create_default_config_manager()
    return AgentRegistry(tenant_id=SYSTEM_TENANT_ID, config_manager=config_manager)


def _resolve_agent_registry() -> AgentRegistry:
    """Prefer the registry main.py injected into the agents router — the one
    /agents/ serves — so /health reports the runtime's live agents instead of
    a parallel system-tenant build. Falls back to the cached build only when
    startup hasn't wired the injection yet."""
    from cogniverse_runtime.routers import agents as agents_router

    try:
        return agents_router.get_registry()
    except RuntimeError:
        return _get_agent_registry()


# The chat LLM's status as /health reports it: ``not_called`` before this
# process made any LM call; otherwise ``not_serving`` or ``failing`` when any
# endpoint's last call ended that way, ``serving`` when one answered inside
# the freshness window, and ``idle`` when every answer is older than that.
LLM_NOT_CALLED = "not_called"


def llm_dependency_status() -> Dict[str, Any]:
    """What this process last observed of each chat-LLM endpoint it called.

    Observed from the calls requests made, never probed: a probe would boot a
    scaled-to-zero GPU endpoint. Each uvicorn worker is its own process and
    reports its own observations, so the block names the worker that answered
    and how old its newest answer is.
    """
    availability = lm_endpoint_availability()
    endpoints = availability.snapshot()
    answered = [e for e in endpoints if e["last_answered_at"] is not None]
    newest = min(answered, key=lambda e: e["last_answered_age_s"], default=None)
    states = {endpoint["state"] for endpoint in endpoints}
    if not endpoints:
        status = LLM_NOT_CALLED
    elif NOT_SERVING in states:
        status = NOT_SERVING
    elif FAILING in states:
        status = FAILING
    elif SERVING in states:
        status = SERVING
    else:
        status = IDLE
    return {
        "status": status,
        "observed_by": {"scope": "worker", "pid": os.getpid()},
        "freshness_window_s": availability.serving_freshness_s,
        "last_answered_at": newest["last_answered_at"] if newest else None,
        "last_answered_age_s": newest["last_answered_age_s"] if newest else None,
        "endpoints": endpoints,
    }


@router.get("/health")
async def health_check(request: Request) -> Any:
    """Health check endpoint with system status.

    Returns 503 (not 500) when the service cannot assemble its health view —
    e.g. a missing BACKEND_URL makes create_default_config_manager raise. A
    monitoring probe should read this as unhealthy, not as a server crash.
    Also 503 when the backend is registered but unreachable, so monitoring
    goes red during a backend outage instead of showing green, and when the
    shared agent registry cannot be read.

    A chat LLM that is not serving or failing leaves it 200 with status
    ``degraded``: search serves without the LLM. ``dependencies.llm`` names
    each endpoint's state, reason and age either way; an LLM that last
    answered before the freshness window is ``idle``, not ``serving``.
    """
    try:
        # Reused across probes; backends/agents are still queried live below.
        agent_registry = _resolve_agent_registry()
        await agent_registry.refresh()
        backend_registry = BackendRegistry.get_instance()
        backends = backend_registry.list_backends()
        agents = agent_registry.list_agents()
    except Exception as exc:
        record_failure(exc, "system_status_unavailable", level=logging.WARNING)
        return JSONResponse(
            status_code=503,
            content={
                "status": "unhealthy",
                "service": "cogniverse-runtime",
                "reason": "system status could not be assembled",
                "failure": type(exc).__name__,
            },
        )

    base_url = getattr(request.app.state, "backend_base_url", None)
    reachable, reason = await _backend_reachable_cached(base_url)
    llm = llm_dependency_status()
    if not reachable:
        return JSONResponse(
            status_code=503,
            content={
                "status": "unhealthy",
                "service": "cogniverse-runtime",
                "reason": reason,
                "dependencies": {"llm": llm},
            },
        )

    return {
        "status": (
            "degraded" if llm["status"] in (NOT_SERVING, FAILING) else "healthy"
        ),
        "service": "cogniverse-runtime",
        "backends": {
            "registered": len(backends),
            "backends": backends,
        },
        "agents": {
            "registered": len(agents),
            "agents": agents,
        },
        "dependencies": {"llm": llm},
    }


@router.get("/health/live")
async def liveness_probe() -> Dict[str, str]:
    """Kubernetes liveness probe - checks if service is running."""
    return {"status": "alive"}


@router.get(RUNTIME_READY_ROUTE)
async def readiness_probe(request: Request) -> Any:
    """Kubernetes readiness probe - checks if service is ready to accept traffic.

    Returns HTTP 503 when not ready so a k8s readinessProbe (which gates on
    the status code, not the body) actually keeps the pod out of the Service
    until the backend is registered AND reachable. Registration alone is not
    enough: the Vespa backend class self-registers at import, so a
    registration-only check reports ready with Vespa completely down.

    The chat LLM is not consulted: search serves without it, so an LLM that
    is down must not take the pod out of the Service.
    """
    backend_registry = BackendRegistry.get_instance()
    backends = backend_registry.list_backends()

    if not backends:
        return JSONResponse(
            status_code=503,
            content={"status": "not_ready", "reason": "No backends registered"},
        )

    base_url = getattr(request.app.state, "backend_base_url", None)
    reachable, reason = await _backend_reachable_cached(base_url)
    if not reachable:
        if _within_ready_grace():
            # Recent success + failing probe = likely a load/tail-latency
            # blip. Ejecting every replica at once turns it into a full
            # outage; stay in the Service and let /health carry the red.
            logger.warning("backend probe failing within readiness grace: %s", reason)
            return {
                "status": "ready",
                "backends": len(backends),
                "backend_degraded": True,
            }
        return JSONResponse(
            status_code=503,
            content={"status": "not_ready", "reason": reason},
        )

    return {
        "status": "ready",
        "backends": len(backends),
    }
