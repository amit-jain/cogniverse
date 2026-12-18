"""
Wiki page dataclasses and index for the Cogniverse wiki knowledge layer.
"""

import hashlib
import json
import re
import unicodedata
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Iterable, List, Optional


class InvalidWikiTitleError(TypeError):
    """A value used as a wiki title was not a string."""


def _shape(value: Any) -> str:
    if isinstance(value, dict):
        return f"dict with keys {sorted(value)!r}"
    return type(value).__name__


def require_wiki_title(value: Any, what: str) -> str:
    """Return ``value`` as a wiki title, or raise naming the offending shape."""
    if not isinstance(value, str):
        raise InvalidWikiTitleError(f"{what} must be a str, got {_shape(value)}")
    return value


def entity_titles(entities: Iterable[Any]) -> List[str]:
    """Project entity references to wiki titles.

    ``EntityExtractionAgent`` emits ``Entity.model_dump()`` records keyed on
    ``text``; other producers pass the title directly. Any other shape raises
    so the mismatch surfaces at the seam instead of inside slug generation.
    """
    titles: List[str] = []
    for index, entity in enumerate(entities or []):
        if isinstance(entity, str):
            titles.append(entity)
        elif isinstance(entity, dict) and isinstance(entity.get("text"), str):
            titles.append(entity["text"])
        else:
            raise InvalidWikiTitleError(
                f"entities[{index}] must be a wiki title str or an entity "
                f"record with a 'text' str, got {_shape(entity)}"
            )
    return titles


def generate_slug(title: str) -> str:
    """Convert a title to a URL/doc-id safe slug.

    Normalizes unicode to ASCII, lowercases, replaces non-alphanumeric chars
    with underscores, and strips leading/trailing underscores.

    Examples:
        "Machine Learning" → "machine_learning"
        "What's New?"      → "whats_new"
        "Café au lait"     → "cafe_au_lait"
    """
    # Decompose unicode (e.g. é → e + combining accent) then encode to ASCII,
    # dropping any code-points that cannot be represented.
    normalized = unicodedata.normalize("NFD", require_wiki_title(title, "wiki title"))
    ascii_bytes = normalized.encode("ascii", errors="ignore")
    ascii_str = ascii_bytes.decode("ascii")

    lowered = ascii_str.lower()
    # Drop possessive/contraction apostrophes (and similar) before splitting on
    # word boundaries, so "what's" → "whats" rather than "what_s".
    stripped = re.sub(r"'", "", lowered)
    # Replace any run of non-alphanumeric characters with a single underscore
    slugged = re.sub(r"[^a-z0-9]+", "_", stripped)
    return slugged.strip("_")


def _utcnow_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _timestamp_digits() -> str:
    """Return a compact UTC timestamp string containing only digits."""
    now = datetime.now(timezone.utc)
    return now.strftime("%Y%m%d%H%M%S%f")


def question_key(query: str) -> str:
    """What makes two questions the same one: their words, whatever their
    case and spacing."""
    words = " ".join(query.casefold().split())
    return hashlib.sha256(words.encode()).hexdigest()[:20]


def _safe_tenant(tenant_id: str) -> str:
    """Replace colons with underscores so tenant_id is safe for doc_id use."""
    return tenant_id.replace(":", "_")


# How a page's content reached the wiki: saved on purpose through the wiki's
# save route, or filed by the dispatcher from a reply it sent.
WIKI_ORIGIN_SAVED = "saved"
WIKI_ORIGIN_FILED = "filed"
WIKI_ORIGINS = (WIKI_ORIGIN_SAVED, WIKI_ORIGIN_FILED)


@dataclass
class WikiPage:
    """A single wiki page — either a topic or a session."""

    tenant_id: str
    page_type: str  # "topic" | "session"
    origin: str  # one of WIKI_ORIGINS
    title: str
    content: str
    entities: list
    sources: list
    cross_references: list
    query: Optional[str] = None
    agent_used: Optional[str] = None
    update_count: int = 1
    created_at: str = field(default_factory=_utcnow_iso)
    updated_at: str = field(default_factory=_utcnow_iso)
    # Internal: store timestamp once at creation so doc_id stays stable
    _session_ts: str = field(default_factory=_timestamp_digits, repr=False)

    def __post_init__(self) -> None:
        if self.origin not in WIKI_ORIGINS:
            raise ValueError(
                f"wiki page origin must be one of {WIKI_ORIGINS}, got {self.origin!r}"
            )
        if (
            self.page_type == "session"
            and self.origin == WIKI_ORIGIN_FILED
            and not (self.query or "").strip()
        ):
            raise ValueError("a filed wiki session page needs the question it answers")

    @property
    def slug(self) -> str:
        return generate_slug(self.title)

    @property
    def doc_id(self) -> str:
        safe = _safe_tenant(self.tenant_id)
        if self.page_type == "topic":
            return f"wiki_topic_{safe}_{self.slug}"
        if self.origin == WIKI_ORIGIN_FILED:
            return f"wiki_session_{safe}_q{question_key(self.query)}"
        return f"wiki_session_{safe}_{self._session_ts}"

    def to_document(self):
        """Represent this page as a generic SDK Document for feeding through
        the schema's declared document mapping.

        List fields are JSON-encoded strings (the Vespa schema stores
        entities/sources/cross_references as plain string fields); the ISO
        timestamps ride the Document's epoch fields and serialize back to
        ISO via the mapping. Optional fields that are None are omitted.
        """
        from datetime import datetime

        from cogniverse_sdk.document import ContentType, Document

        metadata = {
            "tenant_id": self.tenant_id,
            "page_type": self.page_type,
            "origin": self.origin,
            "slug": self.slug,
            "entities": json.dumps(self.entities),
            "sources": json.dumps(self.sources),
            "cross_references": json.dumps(self.cross_references),
            "update_count": self.update_count,
        }
        if self.query is not None:
            metadata["query"] = self.query
        if self.agent_used is not None:
            metadata["agent_used"] = self.agent_used

        return Document(
            id=self.doc_id,
            content_type=ContentType.TEXT,
            title=self.title,
            text_content=self.content,
            created_at=int(datetime.fromisoformat(self.created_at).timestamp()),
            updated_at=int(datetime.fromisoformat(self.updated_at).timestamp()),
            metadata=metadata,
        )


@dataclass
class WikiIndex:
    """Lightweight index of all wiki pages for a tenant."""

    tenant_id: str
    page_count: int = 0
    topic_count: int = 0
    session_count: int = 0
    _topics: list = field(default_factory=list)
    _sessions: list = field(default_factory=list)

    @property
    def doc_id(self) -> str:
        return f"wiki_index_{_safe_tenant(self.tenant_id)}"

    def add_page(self, page_type: str, title: str, slug: str, summary: str) -> None:
        """Register a page in the index and update counts."""
        entry = {"title": title, "slug": slug, "summary": summary}
        if page_type == "topic":
            self._topics.append(entry)
            self.topic_count += 1
        else:
            self._sessions.append(entry)
            self.session_count += 1
        self.page_count += 1

    def render_markdown(self) -> str:
        """Render the index as a human-readable markdown document."""
        lines = [f"# Wiki Index — {self.tenant_id}", ""]
        lines.append(
            f"_{self.page_count} pages: {self.topic_count} topics, "
            f"{self.session_count} sessions._"
        )
        lines.append("")

        lines.append("## Topics")
        if self._topics:
            for entry in self._topics:
                lines.append(f"- **{entry['title']}**: {entry['summary']}")
        else:
            lines.append("_No topics yet._")

        lines.append("")
        lines.append("## Sessions")
        if self._sessions:
            for entry in self._sessions:
                lines.append(f"- **{entry['title']}**: {entry['summary']}")
        else:
            lines.append("_No sessions yet._")

        return "\n".join(lines)
