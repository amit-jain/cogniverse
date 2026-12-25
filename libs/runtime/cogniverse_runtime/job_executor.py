"""Scheduled job executor for tenant agent jobs.

This module is the entrypoint that Argo CronWorkflows invoke. It:
1. Reads job config from ConfigStore (query, post_actions)
2. Calls gateway_agent with the query to get a result
3. For each post_action, routes through orchestrator_agent to process the
   result as the action says, then delivers it to any detected destination
   (wiki, Telegram)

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

from cogniverse_core.common.models.semantic_embedder import get_semantic_embedder
from cogniverse_foundation.config.text_embedding import TextEmbedder, text_embedder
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

# The similarity above which an action names a destination. Each model scores on
# its own scale, so each has its own: over 22 post-actions EmbeddingGemma 2
# puts every named destination at 0.734 or more and every other at 0.680 or
# less; DenseOn puts them at 0.305 or more (one at 0.153) and 0.129 or less.
_DELIVERY_THRESHOLDS = {
    "google/embeddinggemma-2": 0.71,
    "lightonai/DenseOn": 0.3,
}
_delivery_embeddings: dict = {}


def _delivery_threshold(model: str) -> float:
    try:
        return _DELIVERY_THRESHOLDS[model]
    except KeyError:
        raise RuntimeError(
            f"Job delivery routing has no similarity threshold measured for {model}. "
            f"Measured: {sorted(_DELIVERY_THRESHOLDS)}"
        ) from None


def _embed_text(text: str, embedder: TextEmbedder, *, is_query: bool) -> list:
    """``text``'s vector from the deployment's text embedder."""
    client = get_semantic_embedder(model_name=embedder.model, remote_url=embedder.url)
    return client.encode(text, is_query=is_query).tolist()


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


def _ensure_delivery_embeddings(embedder: TextEmbedder) -> None:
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
            dest: _embed_text(desc, embedder, is_query=False)
            for dest, desc in _DELIVERY_DESCRIPTIONS.items()
        }
        # Rebind (atomic) rather than fill in place — readers see either the
        # empty map or the complete one, never a partial fill.
        _delivery_embeddings = built
    logger.info(
        "Computed delivery embeddings for %d destinations", len(_delivery_embeddings)
    )


def _detect_deliveries(action: str, embedder: TextEmbedder) -> list:
    """Detect delivery destinations in a post_action via semantic similarity.

    Returns a list of matched destinations (e.g. ["wiki"], ["telegram"],
    ["wiki", "telegram"], or [] for agent-only actions).
    """
    threshold = _delivery_threshold(embedder.model)
    _ensure_delivery_embeddings(embedder)
    action_emb = _embed_text(action, embedder, is_query=True)

    matched = []
    for dest, ref_emb in _delivery_embeddings.items():
        sim = _cosine_sim(action_emb, ref_emb)
        if sim > threshold:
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
    """POST ``query`` to the agent that answers it and return its answer.

    A job's query goes to gateway_agent, as a person's would. A post-action
    works on ``context``, the previous step's text: the gateway would search
    with that text instead of working on it, so orchestrator_agent plans it.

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
    agent_name = "orchestrator_agent" if context else "gateway_agent"
    payload: dict = {
        "agent_name": agent_name,
        "query": full_query,
        "context": {"tenant_id": tenant_id},
    }

    url = f"{runtime_url}/agents/{agent_name}/process"
    try:
        response = await client.post(
            url,
            json=payload,
            headers=trace_headers(),
            timeout=ORCHESTRATOR_CALL_TIMEOUT_S,
        )
        response.raise_for_status()
        data = response.json()
        # ``answer`` is the reply's human-facing text; ``message`` only says
        # what was done. A reply with no answer (a blocked request) says why
        # in its message; some agents nest the text one level deep — unwrap
        # so delivery never persists str(dict).
        value = data.get("answer") or data.get("message") or data.get("result")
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
    embedder: TextEmbedder,
) -> str:
    """Execute a post_action: process through agent if needed, then deliver.

    Pure delivery actions (e.g. "save to wiki") skip the agent call and
    deliver the existing context directly. Actions with processing intent
    (e.g. "summarize and send on Telegram") go through orchestrator_agent
    first.
    """
    deliveries = _detect_deliveries(action, embedder)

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

    embedder = text_embedder(cm.get_system_config())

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
                embedder,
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
