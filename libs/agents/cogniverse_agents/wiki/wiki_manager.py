"""
WikiManager — persists wiki pages to Vespa and maintains a per-tenant index.
"""

import json
import logging
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional, Tuple

from cogniverse_agents.inference.rlm_inference import RLMInference, route_rlm_endpoint
from cogniverse_agents.wiki.wiki_schema import (
    WIKI_ORIGIN_FILED,
    WIKI_ORIGIN_SAVED,
    WikiIndex,
    WikiPage,
    generate_slug,
    require_wiki_title,
)
from cogniverse_core.registries.backend_registry import leased_backend
from cogniverse_foundation.config.unified_config import LLMEndpointConfig
from cogniverse_vespa._yql import yql_quote

if TYPE_CHECKING:
    from cogniverse_sdk.document import Document

logger = logging.getLogger(__name__)

# Vespa document namespace the wiki schema feeds under (distinct from the
# doctype/schema name — namespaces partition the document space).
_WIKI_NAMESPACE = "wiki_content"
_WIKI_BASE_SCHEMA = "wiki_pages"

_CONTENT_SEPARATOR = "\n\n---\n\n"
_MAX_CAS_ATTEMPTS = 6
# Seconds Vespa gets to enumerate a tenant's pages, a query with no rank
# profile to declare a budget.
_LIST_PAGES_TIMEOUT_S = 10.0
_LIST_PAGE_SIZE = 500

# Serialize a topic's read-merge-write per (tenant, doc_id). Two concurrent
# save_session calls for the same tenant+entity would otherwise both read the
# same base page, each append their own content, and the second feed would
# overwrite the first — silently losing one interaction's text. The lock makes
# the merge atomic within this process; cross-replica correctness would need a
# conditional put (a single runtime process per tenant is the guarantee here).
# Striped: a fixed pool indexed by key hash bounds memory at the stripe count
# (a per-key map grew one retained Lock per topic forever); a hash collision
# only serializes two unrelated topics, which is harmless.
_TOPIC_LOCK_STRIPES = 256
_TOPIC_LOCKS: Tuple[threading.Lock, ...] = tuple(
    threading.Lock() for _ in range(_TOPIC_LOCK_STRIPES)
)


def _topic_lock(tenant_id: str, doc_id: str) -> threading.Lock:
    return _TOPIC_LOCKS[hash((tenant_id, doc_id)) % _TOPIC_LOCK_STRIPES]


class WikiManager:
    """Manages wiki knowledge pages for a single tenant, backed by Vespa."""

    def __init__(
        self,
        backend_resolver: Callable[[], Any],
        tenant_id: str,
        schema_name: str,
        llm_endpoint_config: Optional[LLMEndpointConfig] = None,
        config_manager=None,
    ) -> None:
        """
        Args:
            backend_resolver: Zero-arg callable resolving the tenant's
                backend through BackendRegistry. Resolved and leased per
                operation, never held: the registry closes what it evicts,
                overwrites and clears, and a WikiManager built into a
                process-lived factory closure outlives any one instance.
            tenant_id: Tenant identifier (e.g. "acme:production").
            schema_name: Vespa schema name for this tenant's wiki pages
                         (e.g. "wiki_pages_acme_production"). Must NOT contain
                         colons — Vespa's /document/v1 URL uses ':' as a path
                         delimiter, so colons in the schema segment produce
                         "Illegal key-value pair" 400s on every feed. Use
                         ``backend.get_tenant_schema_name(tenant_id, base)``
                         to get the sanitized form.
            llm_endpoint_config: Endpoint config for the RLM merge call in
                ``_merge_with_rlm``. Sourced from runtime ``llm_config.primary``
                — required when the topic-page merge path is exercised. Tests
                that don't trigger that path can omit it.
            config_manager: When supplied, the RLM merge endpoint is routed
                through the gateway for ``tenant_id`` (task ``rlm_inference``).
                Omitting it keeps the direct-to-backend path.
        """
        if ":" in schema_name:
            raise ValueError(
                f"schema_name '{schema_name}' contains a colon — Vespa's "
                "/document/v1 URL cannot parse it. Pass a sanitized schema "
                "name (tenant_id's colon already replaced with underscore)."
            )
        self._resolve_backend = backend_resolver
        self._tenant_id = tenant_id
        self._schema_name = schema_name
        self._llm_endpoint_config = llm_endpoint_config
        self._config_manager = config_manager

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def save_session(
        self,
        query: str,
        response: str,
        entities: List[str],
        agent_name: str,
        sources: Optional[List[str]] = None,
    ) -> WikiPage:
        """Persist an interaction saved on purpose as a session wiki page.

        For each entity, a topic page is upserted and its doc_id collected as a
        cross-reference on the session page.

        Returns the saved session WikiPage.
        """
        sources = sources or []

        # Validate every title before the first feed: a bad shape found
        # mid-list would leave the earlier topic pages persisted.
        for index, entity in enumerate(entities):
            require_wiki_title(entity, f"save_session entities[{index}]")

        # Upsert a topic page for every entity, concurrently — each entity's
        # GET/merge/feed is an independent round-trip, so latency does not
        # scale linearly in entity count. Dedup by slug first: same-slug
        # entities map to one topic doc, and concurrent upserts of that doc
        # would race the read-modify-write merge.
        seen_slugs: set = set()
        unique_entities: List[str] = []
        for entity in entities:
            slug = generate_slug(entity)
            if slug not in seen_slugs:
                seen_slugs.add(slug)
                unique_entities.append(entity)

        cross_refs: List[str] = []
        if unique_entities:
            with ThreadPoolExecutor(
                max_workers=min(8, len(unique_entities))
            ) as executor:
                topics = list(
                    executor.map(
                        lambda entity: self._get_or_create_topic(
                            entity=entity,
                            new_content=response,
                            sources=sources,
                        ),
                        unique_entities,
                    )
                )
            cross_refs = [topic.doc_id for topic in topics]

        # Build the session page.
        session = WikiPage(
            tenant_id=self._tenant_id,
            page_type="session",
            origin=WIKI_ORIGIN_SAVED,
            title=f"Session — {query[:60]}",
            content=response,
            entities=entities,
            sources=sources,
            cross_references=cross_refs,
            query=query,
            agent_used=agent_name,
        )
        self._feed_page(session, self._page_embedding(session))

        try:
            self._rebuild_index()
        except Exception as exc:
            # The session page IS persisted at this point; only the index
            # rebuild failed (it self-heals on the next save, which re-lists
            # all pages). Name the saved page so callers can tell what landed.
            raise RuntimeError(
                f"Wiki session page {session.doc_id} was saved but the index "
                f"rebuild failed (index will self-heal on the next save): {exc}"
            ) from exc
        return session

    def file_answer(
        self, query: str, answer: str, sources: List[str], agent_name: str
    ) -> WikiPage:
        """File the answer a reply gave to ``query`` as the one session page
        that question has, with the items the answer cites as its sources.
        Filing the same question again replaces that page. No topic page is
        written.

        Returns the filed session WikiPage.
        """
        session = WikiPage(
            tenant_id=self._tenant_id,
            page_type="session",
            origin=WIKI_ORIGIN_FILED,
            title=f"Session — {query[:60]}",
            content=answer,
            entities=[],
            sources=sources,
            cross_references=[],
            query=query,
            agent_used=agent_name,
        )
        self._feed_page(session, self._page_embedding(session))
        try:
            self._rebuild_index()
        except Exception as exc:
            raise RuntimeError(
                f"Wiki session page {session.doc_id} was filed but the index "
                f"rebuild failed (index will self-heal on the next save): {exc}"
            ) from exc
        return session

    def search(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """Full-text search over wiki pages.

        Returns a list of dicts with doc_id, title, content, page_type, score.
        """
        import numpy as np

        query_vec = np.asarray(
            self._generate_embedding(query, is_query=True), dtype=np.float32
        )
        # Ranked by the wiki profile's default_ranking. A backend failure
        # raises — flattening it to [] made an outage indistinguishable from a
        # wiki with no matching pages.
        with leased_backend(self._resolve_backend) as backend:
            results = backend.search(
                {
                    "query": query,
                    "type": "wiki",
                    "top_k": top_k,
                    "tenant_id": self._tenant_id,
                    "query_embeddings": query_vec,
                }
            )

        out = []
        for r in results:
            doc = r.document
            out.append(
                {
                    "doc_id": doc.metadata.get("doc_id", doc.id),
                    "title": doc.metadata.get("title", ""),
                    "content": doc.text_content or "",
                    "page_type": doc.metadata.get("page_type", ""),
                    "origin": doc.metadata.get("origin", ""),
                    "score": r.score,
                }
            )
        return out

    def get_topic(self, slug: str) -> Optional[Dict[str, Any]]:
        """Direct lookup of a topic page by slug.

        Returns a dict of the page fields, or None if not found.
        """
        safe = self._tenant_id.replace(":", "_")
        doc_id = f"wiki_topic_{safe}_{slug}"
        doc = self._get_document_http(doc_id)
        if doc is None:
            return None
        return {
            "doc_id": doc.metadata.get("doc_id", doc_id),
            "title": doc.metadata.get("title", ""),
            "content": doc.text_content or "",
            "page_type": doc.metadata.get("page_type", "topic"),
            "entities": doc.metadata.get("entities", "[]"),
            "sources": doc.metadata.get("sources", "[]"),
            "update_count": doc.metadata.get("update_count", 1),
        }

    def get_index(self) -> Optional[str]:
        """Return the rendered markdown of the wiki index document, or None."""
        safe = self._tenant_id.replace(":", "_")
        doc_id = f"wiki_index_{safe}"
        doc = self._get_document_http(doc_id)
        if doc is None:
            return None
        return doc.text_content or doc.metadata.get("content", "")

    def lint(self) -> Dict[str, Any]:
        """Analyse all wiki pages and report quality issues.

        Returns a dict with:
            orphan_pages  — topic pages with zero cross-references from any session
            stale_pages   — pages not updated in 30+ days
            empty_pages   — pages with content shorter than 50 chars
            malformed_pages — pages whose stored timestamps violate the contract
            total_pages   — total page count examined
            issues_found  — sum of all issues
        """
        import json as _json
        from datetime import timedelta

        all_pages = self._list_pages()

        # Collect all doc_ids referenced as cross_references in session pages.
        referenced_ids: set = set()
        for fields in all_pages:
            if fields.get("page_type", "") == "session":
                raw = fields.get("cross_references", "[]")
                try:
                    refs = _json.loads(raw) if isinstance(raw, str) else raw
                except Exception:
                    refs = []
                referenced_ids.update(refs)

        now = datetime.now(timezone.utc)
        stale_threshold = timedelta(days=30)

        orphan_pages = []
        stale_pages = []
        empty_pages = []
        malformed_pages = []

        for fields in all_pages:
            page_type = fields.get("page_type", "")
            doc_id = fields.get("doc_id", "")
            title = fields.get("title", "")
            content = fields.get("content", "")

            # Skip index and session pages for orphan/empty checks.
            if page_type in ("index", "session"):
                continue

            # Orphan: topic page not referenced by any session.
            if page_type == "topic" and doc_id not in referenced_ids:
                orphan_pages.append({"doc_id": doc_id, "title": title})

            # Empty: content shorter than 50 chars.
            if len(content) < 50:
                empty_pages.append(
                    {"doc_id": doc_id, "title": title, "content_length": len(content)}
                )

            # Stale: updated_at older than 30 days. Track parse failures
            # explicitly so a page with a malformed updated_at is counted,
            # not silently dropped from the lint and under-counted as stale.
            updated_at_raw = fields.get("updated_at", "")
            try:
                updated_at = datetime.fromisoformat(updated_at_raw)
                if updated_at.tzinfo is None or updated_at.utcoffset() is None:
                    raise ValueError("updated_at must include a timezone offset")
                delta = now - updated_at
                if delta > stale_threshold:
                    stale_pages.append(
                        {
                            "doc_id": doc_id,
                            "title": title,
                            "days_since_update": delta.days,
                        }
                    )
            except (ValueError, TypeError) as exc:
                malformed_pages.append(
                    {
                        "doc_id": doc_id,
                        "title": title,
                        "field": "updated_at",
                        "value": updated_at_raw,
                    }
                )
                logger.warning(
                    "Wiki page %s has malformed updated_at %r: %s",
                    doc_id,
                    updated_at_raw,
                    exc,
                )

        issues_found = (
            len(orphan_pages)
            + len(stale_pages)
            + len(empty_pages)
            + len(malformed_pages)
        )
        return {
            "orphan_pages": orphan_pages,
            "stale_pages": stale_pages,
            "empty_pages": empty_pages,
            "malformed_pages": malformed_pages,
            "total_pages": len(all_pages),
            "issues_found": issues_found,
        }

    def delete_page(self, doc_id: str) -> None:
        """Delete a wiki document from Vespa by doc_id and rebuild the index.

        Raises RuntimeError if the Vespa DELETE request fails, or if Vespa
        lists the remaining pages from part of its documents: the index is
        then left as it was and a repeat rebuilds it.
        """
        try:
            with leased_backend(self._resolve_backend) as backend:
                backend.delete_document_fields(
                    doc_id, schema_name=self._schema_name, namespace=_WIKI_NAMESPACE
                )
        except RuntimeError:
            raise
        except Exception as exc:
            raise RuntimeError(f"Failed to delete wiki page {doc_id}: {exc}") from exc

        self._rebuild_index(whole=True)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _get_or_create_topic(
        self, entity: str, new_content: str, sources: List[str]
    ) -> WikiPage:
        """Upsert a topic page for *entity*.

        Read the current page, merge *new_content* into it, and write it back
        under a Vespa test-and-set on ``update_count`` so two overlapping
        filings of the same entity never lose each other's content. A rejected
        condition means a concurrent writer advanced the document, so the
        read/merge/write is retried against the fresh state.
        """
        slug = generate_slug(entity)
        safe = self._tenant_id.replace(":", "_")
        doc_id = f"wiki_topic_{safe}_{slug}"

        # The conditional feed keeps the merge correct across processes; the
        # per-topic lock keeps same-process filings from burning CAS retries
        # against each other.
        with _topic_lock(self._tenant_id, doc_id):
            return self._upsert_topic(entity, new_content, sources, doc_id)

    def _upsert_topic(
        self,
        entity: str,
        new_content: str,
        sources: List[str],
        doc_id: str,
    ) -> WikiPage:
        """Read-merge-write body of ``_get_or_create_topic``, retried until the
        test-and-set applies against the state the merge was built from."""
        for _ in range(_MAX_CAS_ATTEMPTS):
            existing = self._get_document_http(doc_id)
            page, expected_update_count = self._build_topic_page(
                entity, new_content, sources, existing
            )
            embedding = self._page_embedding(page)
            if self._conditional_feed_topic(page, embedding, expected_update_count):
                return page

        raise RuntimeError(
            f"Wiki topic {doc_id!r}: could not merge content after "
            f"{_MAX_CAS_ATTEMPTS} attempts due to concurrent updates"
        )

    def _build_topic_page(
        self,
        entity: str,
        new_content: str,
        sources: List[str],
        existing: Optional["Document"],
    ) -> "tuple[WikiPage, int]":
        """Build the topic page to write and the ``update_count`` its write is
        conditioned on. ``expected`` is the currently stored count — 0 when the
        topic does not exist yet — and the built page carries the next count.
        """
        if existing is None:
            page = WikiPage(
                tenant_id=self._tenant_id,
                page_type="topic",
                origin=WIKI_ORIGIN_SAVED,
                title=entity,
                content=new_content,
                entities=[entity],
                sources=sources,
                cross_references=[],
            )
            return page, 0

        # Merge: use RLM for large content, otherwise simple append.
        old_content = existing.text_content or existing.metadata.get("content", "")
        # Idempotency: save_session runs the whole topic merge again on a
        # client retry (natural after a partial-save 500), which appended the
        # SAME response a second time — the topic body duplicated and
        # update_count double-incremented. If this content is already merged,
        # re-feed the existing doc unchanged instead of re-appending.
        already_merged = bool(new_content) and new_content in old_content
        if already_merged:
            merged_content = old_content
        elif self._should_use_rlm_for_merge(old_content, new_content):
            merged_content = self._merge_with_rlm(old_content, new_content, entity)
        else:
            merged_content = old_content + _CONTENT_SEPARATOR + new_content
        old_sources = existing.metadata.get("sources", "[]")
        try:
            existing_sources = (
                json.loads(old_sources) if isinstance(old_sources, str) else old_sources
            )
        except Exception:
            existing_sources = []
        merged_sources = list(dict.fromkeys(existing_sources + sources))
        base_count = int(existing.metadata.get("update_count", 1))
        update_count = base_count if already_merged else base_count + 1

        page = WikiPage(
            tenant_id=self._tenant_id,
            page_type="topic",
            origin=WIKI_ORIGIN_SAVED,
            title=entity,
            content=merged_content,
            entities=[entity],
            sources=merged_sources,
            cross_references=[],
            update_count=update_count,
        )
        # Preserve original timestamps from the existing doc.
        page.created_at = existing.metadata.get("created_at", page.created_at)
        return page, base_count

    def _conditional_feed_topic(
        self, page: WikiPage, embedding: List[float], expected_update_count: int
    ) -> bool:
        """Feed *page* under a Vespa test-and-set on ``update_count``.

        Delegates to the backend's conditional put: the write applies only
        while the stored ``update_count`` still equals *expected_update_count*
        (0 for a not-yet-created topic). Returns True when applied and False
        when Vespa rejects the condition (a concurrent writer advanced the
        document); a transport failure raises so a lost write never reads as a
        successful save.
        """
        doc = self._page_to_fed_document(page, embedding)
        with leased_backend(self._resolve_backend) as backend:
            return backend.conditional_put_document(
                doc,
                condition=f"{self._schema_name}.update_count=={expected_update_count}",
                schema_name=self._schema_name,
                base_schema_name="wiki_pages",
                namespace=_WIKI_NAMESPACE,
                create=True,
            )

    def _should_use_rlm_for_merge(self, old_content: str, new_content: str) -> bool:
        """Return True when combined content length exceeds 50,000 characters."""
        return len(old_content) + len(new_content) >= 50_000

    def _merge_with_rlm(self, old_content: str, new_content: str, entity: str) -> str:
        """Synthesize merged topic content using RLM.

        Falls back to simple append on any error so feed operations are never blocked.
        """
        combined_context = (
            f"## Existing knowledge about {entity}\n\n{old_content}"
            f"\n\n---\n\n## New information about {entity}\n\n{new_content}"
        )
        query = f"Synthesize a comprehensive, non-redundant summary about {entity} from the existing and new information."
        if self._llm_endpoint_config is None:
            raise RuntimeError(
                "WikiManager._merge_with_rlm requires llm_endpoint_config — "
                "construct WikiManager with llm_endpoint_config sourced from "
                "config.get_llm_config().primary."
            )
        try:
            routed = route_rlm_endpoint(
                self._llm_endpoint_config, self._config_manager, self._tenant_id
            )
            rlm = RLMInference(llm_config=routed, tenant_id=self._tenant_id)
            result = rlm.process(query=query, context=combined_context)
            return result.answer
        except Exception:
            logger.warning(
                "RLM merge failed for entity '%s'; falling back to append", entity
            )
            return old_content + _CONTENT_SEPARATOR + new_content

    def _list_pages(self, *, whole: bool = False) -> List[Dict[str, Any]]:
        """All wiki pages for this tenant, as field dicts in ``doc_id`` order,
        read ``_LIST_PAGE_SIZE`` at a time. With ``whole``, an answer from
        part of the documents raises.

        Unranked filtered query — enumeration must not depend on a query
        encoder or ranking profile (the previous ranked semantic search
        without embeddings failed encoder resolution on every call, so the
        index and lint saw zero pages).
        """
        from cogniverse_agents.search.vespa_query import (
            vespa_search_children,
            vespa_search_post,
        )

        with leased_backend(self._resolve_backend) as backend:
            if not backend.schema_exists(_WIKI_BASE_SCHEMA, tenant_id=self._tenant_id):
                return []
            endpoint = f"{backend._url}:{backend._port}"
        pages: List[Dict[str, Any]] = []
        while True:
            offset = len(pages)
            body = {
                "yql": (
                    f"select * from {self._schema_name} "
                    f"where tenant_id contains {yql_quote(self._tenant_id)} "
                    "order by doc_id"
                ),
                "hits": _LIST_PAGE_SIZE,
                "offset": offset,
                # The default query profile caps hits at 400 and offsets at
                # 1000; raise both per request so a large wiki lists fully.
                "maxHits": _LIST_PAGE_SIZE,
                "maxOffset": offset + _LIST_PAGE_SIZE,
                "ranking": "unranked",
                "model.restrict": self._schema_name,
            }
            resp = vespa_search_post(
                endpoint,
                body,
                timeout_s=_LIST_PAGES_TIMEOUT_S,
                correlation_id=f"wiki_manager:{self._tenant_id}",
            )
            if resp.status_code != 200:
                raise RuntimeError(
                    f"Wiki page enumeration failed ({resp.status_code}): "
                    f"{resp.text[:200]}"
                )
            hits = vespa_search_children(resp.json(), whole=whole)
            pages += [hit.get("fields", {}) for hit in hits]
            if len(hits) < _LIST_PAGE_SIZE:
                return pages

    def _rebuild_index(self, *, whole: bool = False) -> None:
        """Query all wiki pages for this tenant and rebuild the index document.
        ``whole`` is :meth:`_list_pages`'s."""
        safe = self._tenant_id.replace(":", "_")

        index = WikiIndex(tenant_id=self._tenant_id)
        for fields in self._list_pages(whole=whole):
            page_type = fields.get("page_type", "topic")
            if page_type == "index":
                # The index document must not list itself.
                continue
            title = fields.get("title", "")
            slug = fields.get("slug", generate_slug(title))
            summary = (fields.get("content", "") or "")[:120]
            index.add_page(page_type, title, slug, summary)

        index_content = index.render_markdown()
        index_doc_id = f"wiki_index_{safe}"
        from cogniverse_sdk.document import ContentType, Document

        index_doc = Document(
            id=index_doc_id,
            content_type=ContentType.TEXT,
            title=f"Wiki Index — {self._tenant_id}",
            text_content=index_content,
            metadata={
                "tenant_id": self._tenant_id,
                "page_type": "index",
                "slug": "wiki_index",
                "entities": "[]",
                "sources": "[]",
                "cross_references": "[]",
                "update_count": 1,
            },
        )
        with leased_backend(self._resolve_backend) as backend:
            backend.put_document(
                index_doc,
                schema_name=self._schema_name,
                base_schema_name="wiki_pages",
                namespace=_WIKI_NAMESPACE,
            )

    def _get_document_http(self, doc_id: str) -> Optional["Document"]:
        """Fetch a wiki document from Vespa via HTTP GET.

        Returns a ``cogniverse_sdk.document.Document`` (with
        ``text_content`` and ``metadata`` populated from the Vespa
        ``fields`` blob) or ``None`` if not found. Reads through the
        backend's namespace-aware document API.
        """
        from cogniverse_sdk.document import ContentType, Document

        # A backend failure raises — masking it as None turned an outage into
        # "topic missing", which duplicated topics on the next merge.
        with leased_backend(self._resolve_backend) as backend:
            fields = backend.get_document_fields(
                doc_id, schema_name=self._schema_name, namespace=_WIKI_NAMESPACE
            )
        if not fields:
            # get returns {} for a doc that exists with no readable fields —
            # treat that as absent, not a phantom empty topic to merge into.
            return None

        return Document(
            id=doc_id,
            content_type=ContentType.TEXT,
            text_content=fields.get("content", ""),
            metadata=fields,
        )

    def _page_to_fed_document(self, page: WikiPage, embedding: List[float]):
        """Build the feed Document for *page* with its embedding attached.

        ``Document.add_embedding`` stamps ``updated_at`` with the wall clock;
        the stored value must stay the page's own timestamp.
        """
        doc = page.to_document()
        doc.add_embedding("embedding", embedding)
        doc.updated_at = int(datetime.fromisoformat(page.updated_at).timestamp())
        return doc

    def _feed_page(self, page: WikiPage, embedding: List[float]) -> None:
        """Feed *page* through the schema's declared document mapping.

        A feed failure raises — swallowing it let ``save_session`` return a
        fully-formed page that was never persisted.
        """
        doc = self._page_to_fed_document(page, embedding)
        with leased_backend(self._resolve_backend) as backend:
            backend.put_document(
                doc,
                schema_name=self._schema_name,
                base_schema_name="wiki_pages",
                namespace=_WIKI_NAMESPACE,
            )

    def _page_embedding(self, page: WikiPage) -> List[float]:
        """The vector a page is searched by: its title, question and content."""
        return self._generate_embedding(
            "\n".join(part for part in (page.title, page.query, page.content) if part),
            title=page.title,
        )

    def _generate_embedding(
        self, text: str, is_query: bool = False, title: Optional[str] = None
    ) -> List[float]:
        """Return a 768-dim text embedding via the shared SemanticEmbedder.

        ``is_query`` selects the model's query prompt; otherwise ``text`` is a
        document named ``title``.
        """
        from cogniverse_core.common.models.semantic_embedder import (
            get_semantic_embedder,
        )

        try:
            embedder = get_semantic_embedder()
            # A text past the model's token window is cut to it there.
            vec = embedder.encode(text, is_query=is_query, titles=title)
            return vec.tolist() if hasattr(vec, "tolist") else list(vec)
        except Exception as exc:
            # Do NOT persist a zero vector: it poisons the stored page's hybrid
            # ranking permanently (never heals after the embedder recovers) and
            # silently degrades a search to lexical-only. Raise so the save/search
            # surfaces the embedder outage instead of masking it.
            raise RuntimeError(f"Wiki embedding generation failed: {exc}") from exc
