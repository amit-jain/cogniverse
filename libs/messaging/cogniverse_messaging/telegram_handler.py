"""Telegram message handling — parse updates, format responses, chunk messages."""

import logging
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

MAX_MESSAGE_LENGTH = 4096
MAX_RESULTS_PER_MESSAGE = 5


def format_agent_response(response: Dict[str, Any]) -> List[str]:
    """Format an agent response into Telegram-friendly message chunks.

    A reply holding a written answer, a deep synthesis, an agent's own
    result or the steps agents took is the text the runtime stamped under
    ``answer``; any other is
    its message, its hits and the sections that follow them.

    Returns a list of strings, each within MAX_MESSAGE_LENGTH. Field types
    are guarded individually — one off-type field from an agent must
    degrade that field, never crash the handler, which would leave the user
    with no reply at all.
    """
    if not isinstance(response, dict):
        logger.error("Agent response is not a dict: %r", type(response))
        return ["Error: agent returned an unexpected response."]

    if response.get("status") == "warming":
        return ["Runtime is warming up, try again shortly."]

    if response.get("status") == "unavailable":
        # A dead/hung runtime — a user-facing degrade, not a raw error string.
        return ["Service temporarily unavailable — please try again shortly."]

    if response.get("status") == "error":
        error_msg = response.get("message", "An error occurred")
        return [f"Error: {error_msg}"]

    stamped = _stamped_text(response)
    if stamped is not None:
        return chunk_message(stamped)

    parts = []

    message = response.get("message", "")
    if message:
        parts.append(message if isinstance(message, str) else str(message))

    results = response.get("results", [])
    if not isinstance(results, list):
        logger.error("Agent results field has unexpected shape: %r", type(results))
        results = []
    if results:
        results_text = _format_results(results[:MAX_RESULTS_PER_MESSAGE])
        if results_text:
            parts.append(results_text)

        total = response.get("results_count")
        if not isinstance(total, int) or isinstance(total, bool):
            total = len(results)
        if total > MAX_RESULTS_PER_MESSAGE:
            parts.append(f"Showing {MAX_RESULTS_PER_MESSAGE} of {total} results.")

    for unmade in (
        _format_unwritten(response.get("written")),
        _format_unsynthesized(response.get("deep_synthesis")),
    ):
        if unmade:
            parts.append(unmade)

    searched_with_text = _format_searched_with(response.get("searched_with"))
    if searched_with_text:
        parts.append(searched_with_text)

    wiki_text = _format_wiki(response.get("wiki"))
    if wiki_text:
        parts.append(wiki_text)

    if not parts:
        return ["No results found."]

    full_text = "\n\n".join(parts)
    return chunk_message(full_text)


def _stamped_text(response: Dict[str, Any]) -> Optional[str]:
    """The text the runtime stamped under ``answer``, when the reply is more
    than a list of hits: it holds a written answer, a deep synthesis that
    answered, an agent's own ``result``, or a plan whose agents took a step.
    None for a reply of hits alone, and when no text was stamped."""
    answer = response.get("answer")
    if not isinstance(answer, str) or not answer.strip():
        return None
    written = response.get("written")
    deep = response.get("deep_synthesis")
    plan = response.get("plan")
    if (
        (isinstance(written, dict) and written.get("status") == "written")
        or (isinstance(deep, dict) and deep.get("status") == "success")
        or (isinstance(plan, dict) and plan.get("steps"))
        or response.get("result")
    ):
        return answer.strip()
    return None


def _format_unwritten(written: Any) -> Optional[str]:
    """The section a reply adds after its hits when the answer it was asked
    to write from them was not written."""
    if not isinstance(written, dict):
        return None
    if written.get("status") == "unavailable":
        return f"Written answer: unavailable ({written.get('reason')})"
    if written.get("status") == "unanswered":
        return f"Not answered: {written.get('missing')}"
    return None


def _format_unsynthesized(deep: Any) -> Optional[str]:
    """The section a reply adds after its hits when the deep synthesis it was
    asked for gave no answer."""
    if not isinstance(deep, dict) or deep.get("status") == "success":
        return None
    if deep.get("status") == "unavailable":
        return f"Deep synthesis: unavailable ({deep.get('reason')})"
    return f"Deep synthesis: {deep.get('message')}"


def _format_wiki(wiki: Any) -> Optional[str]:
    """The section a reply's ``wiki`` block adds after its results: the pages
    the tenant's wiki search found, or why that search did not run."""
    if wiki is None:
        return None
    if not isinstance(wiki, dict):
        logger.error("Agent wiki field has unexpected shape: %r", type(wiki))
        return None
    pages = wiki.get("results")
    if isinstance(pages, list) and pages:
        pages_text = _format_results(pages[:MAX_RESULTS_PER_MESSAGE])
        if pages_text:
            return f"From the wiki:\n{pages_text}"
    degraded = wiki.get("degraded")
    if isinstance(degraded, str) and degraded.strip():
        return f"From the wiki: unavailable ({degraded.strip()})"
    return None


def _format_searched_with(searched_with: Any) -> Optional[str]:
    """What the results are missing: the reason of each search beside the
    routed one that did not run, which names its source."""
    if searched_with is None:
        return None
    if not isinstance(searched_with, list):
        logger.error(
            "Agent searched_with field has unexpected shape: %r", type(searched_with)
        )
        return None
    reasons = [
        paired["degraded"].strip()
        for paired in searched_with
        if isinstance(paired, dict) and isinstance(paired.get("degraded"), str)
    ]
    reasons = [reason for reason in reasons if reason]
    return f"Partial results: {'; '.join(reasons)}." if reasons else None


def _hit_field(result: Dict[str, Any], keys: Tuple[str, ...]) -> Any:
    """A hit's first set field among ``keys``, each read on the hit and then
    on its ``metadata``, where the runtime's public hit shape keeps a
    source's own fields."""
    metadata = result.get("metadata")
    if not isinstance(metadata, dict):
        metadata = {}
    for key in keys:
        for source in (result, metadata):
            value = source.get(key)
            if value:
                return value
    return None


def _format_results(results: List[Dict[str, Any]]) -> str:
    """Format search results as a numbered list: each hit's title, after its
    source when a merged list tags it, its backend score and the start of its
    description."""
    lines = []
    for i, result in enumerate(results, 1):
        if not isinstance(result, dict):
            logger.error("Skipping malformed result entry: %r", result)
            continue
        title = _hit_field(result, ("video_title", "title", "source_id")) or "Unknown"
        score = result.get("score", result.get("relevance_score"))
        description = _hit_field(result, ("segment_description", "description")) or ""
        if not isinstance(description, str):
            description = str(description)

        source = result.get("source")
        line = f"{i}. {title}"
        if isinstance(source, str) and source.strip():
            line = f"{i}. [{source.strip()}] {title}"
        if score is not None:
            try:
                line += f" ({float(score):.2f})"
            except (TypeError, ValueError):
                # A malformed score must not drop the whole result list.
                pass
        if description:
            desc_short = (
                description[:100] + "..." if len(description) > 100 else description
            )
            line += f"\n   {desc_short}"

        lines.append(line)

    return "\n".join(lines)


def chunk_message(text: str, max_length: int = MAX_MESSAGE_LENGTH) -> List[str]:
    """Split text into chunks respecting Telegram's message length limit.

    Splits at newline boundaries when possible to avoid breaking mid-sentence.
    """
    if len(text) <= max_length:
        return [text]

    chunks = []
    remaining = text

    while remaining:
        if len(remaining) <= max_length:
            chunks.append(remaining)
            break

        split_at = remaining.rfind("\n", 0, max_length)
        if split_at == -1 or split_at < max_length // 2:
            split_at = max_length

        chunks.append(remaining[:split_at])
        remaining = remaining[split_at:].lstrip("\n")

    return chunks


def format_help() -> str:
    """Return help text."""
    from cogniverse_messaging.command_router import HELP_TEXT

    return HELP_TEXT


def format_registration_success(tenant_id: str) -> str:
    """Format successful registration message."""
    return (
        f"Registered as {tenant_id}.\n\n"
        f"Send /help to see available commands, or just type a question."
    )


def format_registration_required() -> str:
    """Format message for unregistered users."""
    return (
        "You need to register first.\n\n"
        "Get an invite token from your admin, then send:\n"
        "/start <token>"
    )


def format_invalid_token() -> str:
    """Format message for invalid/expired tokens."""
    return (
        "Invalid or expired invite token.\n\n"
        "Please request a new token from your admin."
    )
