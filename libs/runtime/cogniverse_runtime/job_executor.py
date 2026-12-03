"""Scheduled job executor for tenant agent jobs.

This module is the entrypoint that Argo CronWorkflows invoke. It:
1. Reads job config from ConfigStore (query, post_actions)
2. Calls orchestrator_agent with the query to get a result
3. For each post_action, routes through orchestrator_agent to process the
   action, then delivers the result to any detected destination (wiki,
   Telegram)

Post_action examples:
  - "save to wiki" → save main result to wiki
  - "send me a summary on Telegram" → orchestrator summarizes → send to Telegram
  - "create a detailed report" → orchestrator creates report (no delivery)
  - "summarize and save to wiki" → orchestrator summarizes → save to wiki

CLI usage:
    python -m cogniverse_runtime.job_executor \
        --job-id <id> \
        --tenant-id <tenant_id> \
        --runtime-url http://localhost:28000
"""

import argparse
import asyncio
import logging
import math
import sys
import threading

import httpx

from cogniverse_core.common.models.model_loaders import (
    DOCUMENT_ENCODE_TIMEOUT_S,
    QUERY_ENCODE_TIMEOUT_S,
)
from cogniverse_foundation.config.inference_auth import endpoint_root, inference_headers
from cogniverse_foundation.telemetry.context import trace_headers
from cogniverse_vespa.backend import SCHEMA_CONVERGENCE_TIMEOUT_S
from cogniverse_vespa.vespa_schema_manager import DEPLOY_REQUEST_TIMEOUT_S

logger = logging.getLogger(__name__)

# One orchestrator request measures 155 s p95 and 232 s max on the e2e
# cluster, and overshoots 240 s under load.
ORCHESTRATOR_CALL_TIMEOUT_S = 480.0

# A tenant's first wiki save deploys its wiki schema before it writes: one
# deploy request and one convergence wait.
WIKI_SAVE_TIMEOUT_S = float(DEPLOY_REQUEST_TIMEOUT_S[1] + SCHEMA_CONVERGENCE_TIMEOUT_S)

_DELIVERY_DESCRIPTIONS = {
    "wiki": "save store add persist write to wiki knowledge base",
    "telegram": "send notify message telegram chat alert me",
}

# Calibrated on DenseOn query/document-prompted embeddings: matching
# action/destination pairs score ~0.4-0.55, non-matching ~0.0-0.15.
_DELIVERY_THRESHOLD = 0.3
_delivery_embeddings: dict = {}


def _embed_text(text: str, denseon_url: str, *, is_query: bool) -> list:
    """Get a 768-dim DenseOn embedding via the OAI-compatible /v1/embeddings.

    Applies the same sentence-transformers prompt prefixes as
    RemoteOpenAIEmbedder — stock vLLM /v1/embeddings applies none, and
    unprompted similarities sit on a different scale than the threshold
    is calibrated for.
    """
    prompt = "query: " if is_query else "document: "
    resp = httpx.post(
        f"{denseon_url.rstrip('/')}/v1/embeddings",
        json={"model": "lightonai/DenseOn", "input": f"{prompt}{text}"},
        headers=dict(inference_headers(endpoint_root(denseon_url))),
        timeout=QUERY_ENCODE_TIMEOUT_S if is_query else DOCUMENT_ENCODE_TIMEOUT_S,
    )
    resp.raise_for_status()
    return resp.json()["data"][0]["embedding"]


def _cosine_sim(a: list, b: list) -> float:
    if len(a) != len(b):
        raise ValueError(
            f"cosine similarity requires equal-length vectors: got {len(a)} and {len(b)}"
        )
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(x * x for x in b))
    return dot / (na * nb) if na and nb else 0.0


_delivery_embeddings_lock = threading.Lock()


def _ensure_delivery_embeddings(denseon_url: str) -> None:
    """Lazily compute embeddings for known delivery destinations.

    Builds into a local dict and publishes atomically under a lock — a
    key-by-key fill of the module global lets a concurrent caller see a
    truthy-but-partial map and silently miss a delivery destination.
    """
    global _delivery_embeddings
    if _delivery_embeddings:
        return
    with _delivery_embeddings_lock:
        if _delivery_embeddings:
            return
        built = {
            dest: _embed_text(desc, denseon_url, is_query=False)
            for dest, desc in _DELIVERY_DESCRIPTIONS.items()
        }
        # Rebind (atomic) rather than fill in place — readers see either the
        # empty map or the complete one, never a partial fill.
        _delivery_embeddings = built
    logger.info(
        "Computed delivery embeddings for %d destinations", len(_delivery_embeddings)
    )


def _detect_deliveries(action: str, denseon_url: str) -> list:
    """Detect delivery destinations in a post_action via semantic similarity.

    Returns a list of matched destinations (e.g. ["wiki"], ["telegram"],
    ["wiki", "telegram"], or [] for agent-only actions).
    """
    _ensure_delivery_embeddings(denseon_url)
    action_emb = _embed_text(action, denseon_url, is_query=True)

    matched = []
    for dest, ref_emb in _delivery_embeddings.items():
        sim = _cosine_sim(action_emb, ref_emb)
        if sim > _DELIVERY_THRESHOLD:
            matched.append((dest, sim))
            logger.info(
                "Detected delivery %r in action %r (sim=%.3f)", dest, action, sim
            )

    return [dest for dest, _ in sorted(matched, key=lambda x: -x[1])]


def _is_pure_delivery(action: str) -> bool:
    """Check if the action is purely a delivery instruction with no processing.

    "save to wiki" → pure delivery (just save the existing result)
    "summarize and save to wiki" → NOT pure (needs summarization first)
    """
    words = set(action.lower().split())
    processing_words = {
        "summarize",
        "summary",
        "analyze",
        "analysis",
        "report",
        "search",
        "find",
        "research",
        "compare",
        "comparison",
        "explain",
        "list",
        "describe",
        "description",
        "create",
        "generate",
        "write",
        "draft",
        "compile",
    }
    return not words.intersection(processing_words)


async def _call_agent(
    client: httpx.AsyncClient,
    runtime_url: str,
    tenant_id: str,
    query: str,
    context: str = "",
) -> str:
    """POST to orchestrator_agent/process and return the response text.

    ``tenant_id`` must travel INSIDE ``context`` — the ``/agents/{name}/process``
    route reads ``task.context["tenant_id"]`` and the dispatcher rejects a
    missing one (HTTP 400). A top-level ``tenant_id`` is silently dropped by the
    ``AgentTask`` model. The prior-step ``context`` text (post-actions) is folded
    into the query, since the dispatch contract carries no free-text context
    field and ``AgentTask.context`` must be a dict.
    """
    full_query = (
        f"{query}\n\nContext from the previous step:\n{context}" if context else query
    )
    payload: dict = {
        "agent_name": "orchestrator_agent",
        "query": full_query,
        "context": {"tenant_id": tenant_id},
    }

    url = f"{runtime_url}/agents/orchestrator_agent/process"
    try:
        response = await client.post(
            url,
            json=payload,
            headers=trace_headers(),
            timeout=ORCHESTRATOR_CALL_TIMEOUT_S,
        )
        response.raise_for_status()
        data = response.json()
        # AgentDispatcher returns one of:
        #   {"orchestration_result": {...}, "message": "...", ...}  (orchestrator route)
        #   {"result": "...", "message": "..."}                      (specialized agent route)
        #   {"result": {"response": "..."}, ...}                     (agents that wrap the text)
        # Pick the canonical human-readable field; some agents nest it
        # one level deep — unwrap so delivery never persists str(dict).
        value = data.get("message") or data.get("result")
        if isinstance(value, dict):
            value = value.get("response") or value.get("answer") or value.get("message")
        if isinstance(value, str) and value:
            return value
        return str(data)
    except httpx.HTTPStatusError as exc:
        logger.error(
            "Agent call failed (%s): %s",
            exc.response.status_code,
            exc.response.text[:500],
        )
        raise
    except Exception as exc:
        logger.error("Agent call to %s failed: %r", url, exc)
        raise


async def _deliver_to_wiki(
    client: httpx.AsyncClient,
    runtime_url: str,
    tenant_id: str,
    query: str,
    content: str,
) -> None:
    """Save content to wiki via POST /wiki/save."""
    payload = {
        "query": query,
        "response": {"answer": content},
        "entities": [],
        "agent_name": "job_executor",
        "tenant_id": tenant_id,
    }
    response = await client.post(
        f"{runtime_url}/wiki/save", json=payload, timeout=WIKI_SAVE_TIMEOUT_S
    )
    # A lost delivery must fail the job so Argo retries — not be swallowed so
    # run_job reports "completed" for a save that never landed.
    response.raise_for_status()
    data = response.json()
    logger.info("Delivered to wiki: slug=%s", data.get("slug"))


async def _deliver_to_telegram(
    client: httpx.AsyncClient,
    runtime_url: str,
    tenant_id: str,
    content: str,
) -> None:
    """Send content via the messaging gateway."""
    payload = {"tenant_id": tenant_id, "message": content}
    response = await client.post(
        f"{runtime_url}/admin/messaging/send", json=payload, timeout=30.0
    )
    if response.status_code == 404:
        # The messaging gateway isn't deployed — an intentional no-op skip,
        # not a delivery failure.
        logger.warning("Messaging endpoint not available — skipping Telegram")
        return
    # Any other non-2xx is a real delivery failure — raise so the job fails and
    # Argo retries, rather than reporting success for a lost message.
    response.raise_for_status()
    logger.info("Delivered to Telegram")


async def _execute_action(
    client: httpx.AsyncClient,
    runtime_url: str,
    tenant_id: str,
    action: str,
    query: str,
    context: str,
    denseon_url: str,
) -> str:
    """Execute a post_action: process through agent if needed, then deliver.

    Pure delivery actions (e.g. "save to wiki") skip the agent call and
    deliver the existing context directly. Actions with processing intent
    (e.g. "summarize and send on Telegram") go through orchestrator_agent
    first.
    """
    deliveries = _detect_deliveries(action, denseon_url)

    if _is_pure_delivery(action) and deliveries:
        result = context
    else:
        result = await _call_agent(
            client, runtime_url, tenant_id, query=action, context=context
        )

    for dest in deliveries:
        if dest == "wiki":
            await _deliver_to_wiki(client, runtime_url, tenant_id, query, result)
        elif dest == "telegram":
            await _deliver_to_telegram(client, runtime_url, tenant_id, result)

    return result


async def run_job(job_id: str, tenant_id: str, runtime_url: str) -> None:
    """Execute the job: run query then process each post_action."""
    from cogniverse_foundation.config.utils import create_default_config_manager
    from cogniverse_sdk.interfaces.config_store import ConfigScope

    cm = create_default_config_manager()
    # Manager read for the same canonicalized key create_job wrote — the
    # CronWorkflow carries the raw tenant id, and a raw store read misses
    # the canonical key on every scheduled run.
    job = cm.get_config_value(
        tenant_id=tenant_id,
        scope=ConfigScope.SYSTEM,
        service="tenant_jobs",
        config_key=f"job_{job_id}",
    )
    if not job:
        raise RuntimeError(
            f"Job {job_id} not found in ConfigStore for tenant {tenant_id}"
        )

    query: str = job["query"]
    post_actions: list = job.get("post_actions", [])

    sys_cfg = cm.get_system_config()
    denseon_url = sys_cfg.inference_service_urls.get("denseon")
    if not denseon_url:
        raise RuntimeError(
            "Job executor delivery routing requires the denseon inference "
            "service. Available: "
            f"{sorted(sys_cfg.inference_service_urls)}"
        )

    logger.info("Starting job %s for tenant %s — query=%r", job_id, tenant_id, query)

    async with httpx.AsyncClient() as client:
        result = await _call_agent(client, runtime_url, tenant_id, query)
        logger.info("Job %s main query result: %s", job_id, result[:200])

        for action in post_actions:
            logger.info("Job %s executing post_action: %r", job_id, action)
            result = await _execute_action(
                client,
                runtime_url,
                tenant_id,
                action,
                query,
                result,
                denseon_url,
            )
            logger.info(
                "Job %s post_action %r result: %s", job_id, action, result[:200]
            )

    logger.info("Job %s completed", job_id)


def main() -> None:
    parser = argparse.ArgumentParser(description="Cogniverse job executor")
    parser.add_argument("--job-id", required=True, help="Job ID to execute")
    parser.add_argument("--tenant-id", required=True, help="Tenant ID")
    parser.add_argument(
        "--runtime-url",
        default="http://localhost:28000",
        help="Cogniverse runtime base URL",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )

    try:
        asyncio.run(run_job(args.job_id, args.tenant_id, args.runtime_url))
    except Exception as exc:
        logger.error("Job execution failed: %r", exc)
        sys.exit(1)


if __name__ == "__main__":
    main()
