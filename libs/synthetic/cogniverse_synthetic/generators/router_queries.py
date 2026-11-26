"""Router training queries written from the tenant's own indexed items.

Each sampled item is described to a query writer (the student LM in
production), which answers one search query per kind. A query's label is the
source (profile type) that holds its item, so labels are true by
construction. Queries that leak the item's identity are dropped, and so are
wiki pages, which the system writes from earlier searches and answers over
the other sources.
"""

from __future__ import annotations

import asyncio
import logging
import re
from collections.abc import Awaitable, Callable, Mapping
from typing import Any, Dict, List, Optional

from cogniverse_core.common.router_vocabulary import (
    QUERY_KINDS,
    ROUTER_SOURCES,
    query_style,
)
from cogniverse_synthetic.generators.base import (
    DEFAULT_SYNTHETIC_GENERATION_FLOOR_COUNT,
    BaseGenerator,
    ContentRejection,
    GenerationTracker,
    is_identifier_topic,
    is_non_speech_annotation,
    normalize_text,
)
from cogniverse_synthetic.schemas import RouterQuerySchema

logger = logging.getLogger(__name__)

QueryWriter = Callable[[str, str], Awaitable[Mapping[str, str]]]
MEDIUM = {
    "video": "video",
    "image": "photo",
    "audio": "sound recording",
    "document": "document",
    "code": "code file",
}
DERIVED_PROFILE_TYPES = frozenset({"wiki"})
WRITER_CONCURRENCY = 4
SHORT_PHRASE_WORDS = (2, 6)
MAX_CONTENT_CHARS = 2000


class RouterQueryGenerator(BaseGenerator):
    """Generate ``RouterQuerySchema`` rows from sampled items."""

    def __init__(self, query_writer: QueryWriter, writer_timeout_seconds: float):
        super().__init__()
        self.query_writer = query_writer
        self.writer_timeout_seconds = writer_timeout_seconds

    async def generate(
        self,
        sampled_content: List[Dict[str, Any]],
        target_count: int,
        **kwargs,
    ) -> List[RouterQuerySchema]:
        """One row per item and kind, items interleaved across indexes in the
        order each index first appears, until ``target_count`` rows."""
        self.validate_inputs(sampled_content, target_count)
        tracker: Optional[GenerationTracker] = kwargs.get("generation_tracker")
        floor_count = self._generation_floor_count(
            kwargs.get(
                "generation_floor_count", DEFAULT_SYNTHETIC_GENERATION_FLOOR_COUNT
            )
        )

        usable = []
        seen_items: set[str] = set()
        for item in sampled_content:
            try:
                if item.get("source_id") in seen_items:
                    raise ContentRejection(
                        "duplicate_label",
                        f"item {item.get('source_id')} was sampled from another "
                        "profile of its index",
                    )
                usable.append((item, self._label(item), self._content(item)))
                seen_items.add(item["source_id"])
            except ContentRejection as rejection:
                if tracker is not None:
                    tracker.record_drop(
                        str(item.get("source_id")),
                        rejection,
                        category=rejection.category,
                    )
        ordered = _interleaved(usable)

        gate = asyncio.Semaphore(WRITER_CONCURRENCY)

        async def write(entry):
            item, label, content = entry
            async with gate:
                try:
                    return await asyncio.wait_for(
                        self.query_writer(MEDIUM[label], content),
                        self.writer_timeout_seconds,
                    )
                except Exception as exc:
                    raise RuntimeError(
                        f"router query writer failed for item {item['source_id']} "
                        f"({item['profile_name']})"
                    ) from exc

        written = await asyncio.gather(*(write(entry) for entry in ordered))

        rows: List[RouterQuerySchema] = []
        seen: set[str] = set()
        for (item, label, content), queries in zip(ordered, written):
            for kind in QUERY_KINDS:
                if len(rows) == target_count:
                    break
                query = normalize_text(str(queries.get(kind, "")))
                try:
                    self._check(kind, query, item)
                    key = query.lower()
                    if key in seen:
                        raise ContentRejection(
                            "duplicate_label", f"{kind} query {query!r} repeats another"
                        )
                except ContentRejection as rejection:
                    if tracker is not None:
                        tracker.record_drop(
                            query, rejection, category=rejection.category
                        )
                    continue
                seen.add(key)
                rows.append(
                    RouterQuerySchema(
                        query=query,
                        label=label,
                        kind=kind,
                        style=query_style(query),
                        source_item_id=item["source_id"],
                        source_profile=item["profile_name"],
                    )
                )

        self.require_exact_target_count(
            rows,
            target_count,
            source_context=f"{len(ordered)} usable of {len(sampled_content)} sampled items",
            floor_count=floor_count,
            generation_tracker=tracker,
        )
        return rows

    @staticmethod
    def _label(item: Dict[str, Any]) -> str:
        profile_type = item.get("profile_type")
        if profile_type in DERIVED_PROFILE_TYPES:
            raise ContentRejection(
                "ungrounded_source",
                f"{item['profile_name']} items are pages written from other "
                "indexes' results",
            )
        if profile_type not in ROUTER_SOURCES:
            raise ContentRejection(
                "invalid_label",
                f"profile type {profile_type!r} is not one of {list(ROUTER_SOURCES)}",
            )
        return profile_type

    @staticmethod
    def _content(item: Dict[str, Any]) -> str:
        parts = []
        description = normalize_text(str(item.get("description") or ""))
        if description and not is_identifier_topic(description):
            parts.append(str(item["description"]).strip())
        transcript = normalize_text(str(item.get("transcript") or ""))
        if transcript and not is_non_speech_annotation(transcript):
            parts.append(f"Speech: {str(item['transcript']).strip()}")
        if not parts:
            raise ContentRejection(
                "ungrounded_source",
                f"item {item.get('source_id')} has no description or speech",
            )
        return "\n".join(parts)[:MAX_CONTENT_CHARS]

    @staticmethod
    def _check(kind: str, query: str, item: Dict[str, Any]) -> None:
        def reject(reason: str) -> ContentRejection:
            return ContentRejection("invalid_label", f"{kind} query {query!r} {reason}")

        words = re.findall(r"[\w'-]+", query.lower())
        if not words:
            raise reject("is empty")
        if kind == "short_phrase" and not (
            SHORT_PHRASE_WORDS[0] <= len(words) <= SHORT_PHRASE_WORDS[1]
        ):
            raise reject(
                f"short_phrase must be {SHORT_PHRASE_WORDS[0]} to "
                f"{SHORT_PHRASE_WORDS[1]} words"
            )
        lowered = query.lower()
        if re.search(r"\bthe user\b", lowered):
            raise reject("narrates the user instead of searching")
        stem = str(item.get("topic") or "").rsplit(".", 1)[0].lower()
        if str(item["source_id"]).lower() in lowered or (stem and stem in lowered):
            raise reject("names its item's file")


def _interleaved(entries):
    by_label: dict[str, list] = {}
    for entry in entries:
        by_label.setdefault(entry[1], []).append(entry)
    queues = list(by_label.values())
    out = []
    while any(queues):
        for queue in queues:
            if queue:
                out.append(queue.pop(0))
    return out
