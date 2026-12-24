"""GraphManager — persists nodes/edges to Vespa and supports queries.

Follows the same pattern as WikiManager: takes a VespaBackend,
feeds documents via the Document v1 HTTP API, queries via YQL.

A node is embedded by the deployment's text embedder, its name as the title of
its description, into ``text_embedding``. Search ranks the nodes that share a
word with the query by vector closeness plus ``nativeRank``
(``hybrid_text_bm25``).

Upserts are idempotent per node_id / edge_id (deterministic from name
and relation), so re-indexing the same file is safe. A node is shared by every
source naming its entity: an upsert replaces the mentions of its own sources
and keeps those of the others, and deleting a source removes its mentions and
the nodes no other source names.
"""

import json
import logging
import random
import re
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import requests

from cogniverse_agents.graph.code_extractor import CodeExtractor
from cogniverse_agents.graph.code_extractor import (
    supported_extensions as code_extensions,
)
from cogniverse_agents.graph.doc_extractor import DocExtractor
from cogniverse_agents.graph.doc_extractor import (
    supported_extensions as doc_extensions,
)
from cogniverse_agents.graph.graph_schema import (
    Edge,
    ExtractionResult,
    Node,
    _safe_tenant,
    _utcnow_iso,
    merge_mentions,
    normalize_name,
)
from cogniverse_agents.search.vespa_query import vespa_search_children
from cogniverse_core.common.models.semantic_embedder import get_semantic_embedder
from cogniverse_core.registries.backend_registry import leased_backend
from cogniverse_foundation.config.text_embedding import TextEmbedder
from cogniverse_vespa._yql import yql_quote

logger = logging.getLogger(__name__)

# Vespa document namespace the knowledge-graph schema feeds under.
_GRAPH_NAMESPACE = "graph_content"
_GRAPH_BASE_SCHEMA = "knowledge_graph"
_EDGE_DELETE_PAGE = 400
_EDGE_DELETE_ROUNDS = 1000
ENCODE_BATCH = 32
# Rereads of a node another writer changes between the read and the write.
_NODE_MERGE_ATTEMPTS = 20


class GraphManager:
    """Manages the knowledge graph for a single tenant, backed by Vespa."""

    def __init__(
        self,
        backend_resolver: Callable[[], Any],
        tenant_id: str,
        schema_name: str,
        embedder: TextEmbedder,
        gliner_inference_url: Optional[str] = None,
    ) -> None:
        """
        Args:
            backend_resolver: Zero-arg callable resolving the tenant's
                backend through BackendRegistry. Resolved and leased per
                operation, never held: the registry closes what it evicts,
                overwrites and clears, and a GraphManager built into a
                process-lived factory closure outlives any one instance.
            tenant_id: Tenant identifier.
            schema_name: Tenant-specific schema name
                         (e.g. "knowledge_graph_acme_production").
            embedder: The deployment's text model and its endpoint, which
                embed nodes and queries.
            gliner_inference_url: Explicit remote GLiNER endpoint. ``None``
                defers to system-configuration discovery, which selects the
                in-process model only when no endpoint is configured.
        """
        self._resolve_backend = backend_resolver
        self._tenant_id = tenant_id
        self._schema_name = schema_name
        # One keep-alive session for all graph HTTP — the module-level
        # requests helpers paid TCP setup per node/edge feed and per query.
        self._http = requests.Session()
        self._code_extractor = CodeExtractor()
        self._doc_extractor = DocExtractor(
            gliner_inference_url=gliner_inference_url,
        )

        self._encoder = get_semantic_embedder(
            model_name=embedder.model, remote_url=embedder.url
        )

    # ------------------------------------------------------------------ #
    # Public API                                                         #
    # ------------------------------------------------------------------ #

    @property
    def backend_resolver(self) -> Callable[[], Any]:
        """The zero-arg resolver this manager leases its backend from.

        Callers that write alongside the graph (content back-refs) lease
        through the same resolver rather than holding a backend."""
        return self._resolve_backend

    def extract_file(
        self, file_path: Path, source_doc_id: str
    ) -> Optional[ExtractionResult]:
        """Run the appropriate extractor for a file's extension."""
        ext = file_path.suffix.lower()
        if ext in code_extensions():
            return self._code_extractor.extract(
                file_path, self._tenant_id, source_doc_id
            )
        if ext in doc_extensions():
            return self._doc_extractor.extract(
                file_path, self._tenant_id, source_doc_id
            )
        return None

    def upsert(self, result: ExtractionResult) -> Dict[str, Any]:
        """Upsert extracted nodes and edges into Vespa.

        Returns a dict with counts (nodes_upserted, edges_upserted) and the
        ids that failed to persist (failed_ids), so the caller can surface a
        partial/total feed failure instead of reporting a silent success.

        The first failed feed flips off the per-item retry budget for the rest
        of the batch: a persistent schema-missing/backend-down failure otherwise
        spends the full ~40s convergence retry on every single document.
        """
        nodes_upserted = 0
        edges_upserted = 0
        failed_ids: list[str] = []
        retry = True

        merged_nodes = self._merge_duplicate_nodes(result.nodes)
        if merged_nodes:
            tensor_fields_per_node = self._encode_documents(merged_nodes)
            for node, tensor_fields in zip(merged_nodes, tensor_fields_per_node):
                if self._feed_node(node, tensor_fields, retry=retry):
                    nodes_upserted += 1
                else:
                    failed_ids.append(node.doc_id)
                    retry = False

        for edge in result.edges:
            if self._feed_edge(edge, retry=retry):
                edges_upserted += 1
            else:
                failed_ids.append(edge.doc_id)
                retry = False

        return {
            "nodes_upserted": nodes_upserted,
            "edges_upserted": edges_upserted,
            "failed_ids": failed_ids,
        }

    def search_nodes(
        self, query: str, top_k: int = 10, trace: str = ""
    ) -> List[Dict[str, Any]]:
        """Search over nodes by vector closeness and the words they share.

        When ``trace`` is non-empty, the encoder receives ``query + " " + trace``
        as joint input — the agentic CoT-rationale embedding pattern from
        Chen+Ma (AgentIR, arXiv 2410.09713) that exposes signal humans never
        give the retriever. ``trace=""`` falls back to the single-query path.
        """
        with leased_backend(self._resolve_backend) as backend:
            if not backend.schema_exists(_GRAPH_BASE_SCHEMA, tenant_id=self._tenant_id):
                return []
            search_endpoint = f"{backend._url}:{backend._port}/search/"

        effective_query = f"{query} {trace}".strip() if trace else query
        try:
            query_vector = self._encoder.encode(effective_query, is_query=True)
        except Exception as exc:
            logger.warning("Query encode failed, falling back to YQL visit: %s", exc)
            return self._visit(doc_type="node", name_contains=query, top_k=top_k)

        yql = (
            f"select * from sources {self._schema_name} "
            f"where tenant_id contains {yql_quote(self._tenant_id)} "
            f'and doc_type contains "node" '
            f"and userQuery() limit {top_k}"
        )
        body = {
            "yql": yql,
            "query": effective_query,
            "hits": top_k,
            "ranking.profile": "hybrid_text_bm25",
            "input.query(q)": query_vector.tolist(),
            # Rank-profile inputs are validated against every schema the query
            # may reach, and other schemas declare query(q) with other widths.
            "model.restrict": self._schema_name,
        }
        url = search_endpoint
        # A Vespa-side failure (non-2xx, outage, soft-timeout) surfaces — the
        # YQL-visit fallback is reserved for encoder failures above; cascading
        # a failing Vespa into a second query only masked the degradation.
        resp = self._http.post(url, json=body, timeout=10)
        if not resp.ok:
            raise RuntimeError(f"search returned {resp.status_code}: {resp.text}")
        return [h.get("fields", h) for h in vespa_search_children(resp.json())]

    def get_neighbors(self, node_name: str, depth: int = 1) -> Dict[str, Any]:
        """Get direct neighbors of a node (edges out and in)."""
        node_id = normalize_name(node_name)
        out_edges = self._visit_edges(source_node_id=node_id)
        in_edges = self._visit_edges(target_node_id=node_id)
        return {
            "node_id": node_id,
            "name": node_name,
            "out_edges": out_edges,
            "in_edges": in_edges,
            "depth": depth,
        }

    def get_path(
        self, source: str, target: str, max_depth: int = 4
    ) -> Optional[List[str]]:
        """BFS shortest path between two node names."""
        source_id = normalize_name(source)
        target_id = normalize_name(target)
        if source_id == target_id:
            return [source_id]

        visited: set = {source_id}
        frontier: List[Tuple[str, List[str]]] = [(source_id, [source_id])]

        for _ in range(max_depth):
            # Visit every frontier node's edges concurrently — the GETs are
            # independent, so BFS latency scales with depth rather than total
            # frontier width. The bookkeeping below stays serial and in frontier
            # order, so the returned path is identical to fetching one at a time.
            with ThreadPoolExecutor(max_workers=min(8, len(frontier))) as executor:
                edge_lists = list(
                    executor.map(
                        lambda current: self._visit_edges(source_node_id=current),
                        (current for current, _ in frontier),
                    )
                )

            next_frontier: List[Tuple[str, List[str]]] = []
            for (current, path), out_edges in zip(frontier, edge_lists):
                for edge in out_edges:
                    neighbor = edge.get("target_node_id", "")
                    if not neighbor or neighbor in visited:
                        continue
                    new_path = path + [neighbor]
                    if neighbor == target_id:
                        return new_path
                    visited.add(neighbor)
                    next_frontier.append((neighbor, new_path))
            frontier = next_frontier
            if not frontier:
                break

        return None

    def get_stats(self) -> Dict[str, Any]:
        """Graph statistics: node count, edge count, top-degree nodes."""
        all_nodes = self._visit(doc_type="node", top_k=500)
        all_edges = self._visit(doc_type="edge", top_k=2000)

        degree: Dict[str, int] = defaultdict(int)
        for edge in all_edges:
            src = edge.get("source_node_id", "")
            tgt = edge.get("target_node_id", "")
            if src:
                degree[src] += 1
            if tgt:
                degree[tgt] += 1

        top_nodes = sorted(degree.items(), key=lambda kv: -kv[1])[:10]
        return {
            "node_count": len(all_nodes),
            "edge_count": len(all_edges),
            "top_nodes": [
                {"node_id": node_id, "degree": deg} for node_id, deg in top_nodes
            ],
        }

    # ------------------------------------------------------------------ #
    # Internal helpers                                                   #
    # ------------------------------------------------------------------ #

    def _merge_duplicate_nodes(self, nodes: List[Node]) -> List[Node]:
        """Merge nodes with the same normalized name — union Mentions by
        (source_doc_id, segment_id, ts_start, ts_end, modality)."""
        merged: Dict[str, Node] = {}
        for node in nodes:
            key = normalize_name(node.name)
            if key in merged:
                merge_mentions(merged[key].mentions, node.mentions)
            else:
                merged[key] = node
        return list(merged.values())

    def _encode_documents(self, nodes: List[Node]) -> List[Dict[str, Any]]:
        """Each node's ``{text_embedding}`` field, ``ENCODE_BATCH`` nodes a
        request."""
        vectors: List[Any] = []
        try:
            for start in range(0, len(nodes), ENCODE_BATCH):
                batch = nodes[start : start + ENCODE_BATCH]
                vectors.extend(
                    self._encoder.encode(
                        [f"{node.name}\n{node.description}" for node in batch],
                        titles=[node.name for node in batch],
                    )
                )
        except Exception as exc:
            logger.warning(
                "Text embedding failed for %d nodes; nodes will ship without "
                "embeddings (semantic recall will degrade until it recovers): %s",
                len(nodes),
                exc,
            )
            return [{} for _ in nodes]
        return [{"text_embedding": vector.tolist()} for vector in vectors]

    def _put_fields(self, backend: Any, doc_id: str, fields: Dict[str, Any]) -> None:
        backend.put_document_fields(
            doc_id,
            fields,
            schema_name=self._schema_name,
            namespace=_GRAPH_NAMESPACE,
        )

    def _merge_node_fields(
        self, backend: Any, doc_id: str, fields: Dict[str, Any]
    ) -> None:
        """Write a node, keeping the stored mentions of every source ``fields``
        has none of. The write applies only to the node as read, so concurrent
        upserts of one entity each keep the other's mentions."""
        incoming = json.loads(fields["mentions"])
        sources = {mention["source_doc_id"] for mention in incoming}
        for attempt in range(_NODE_MERGE_ATTEMPTS):
            if attempt:
                time.sleep(random.uniform(0, 0.05))
            stored = backend.get_document_fields(
                doc_id, schema_name=self._schema_name, namespace=_GRAPH_NAMESPACE
            )
            kept = [
                mention
                for mention in json.loads((stored or {}).get("mentions") or "[]")
                if mention["source_doc_id"] not in sources
            ]
            # A node read as stored is only updated: created anew, it would
            # carry the mentions of a node deleted since the read.
            if backend.conditional_update_document_fields(
                doc_id,
                {
                    **fields,
                    "mentions": json.dumps(kept + incoming),
                    "updated_at": _utcnow_iso(),
                },
                condition=self._as_read(stored),
                schema_name=self._schema_name,
                namespace=_GRAPH_NAMESPACE,
                create=stored is None,
            ):
                return
        raise RuntimeError(
            f"node {doc_id} was changed by another writer on each of "
            f"{_NODE_MERGE_ATTEMPTS} attempts"
        )

    def _as_read(self, stored: Optional[Dict[str, Any]]) -> str:
        """The condition under which a node is still the one read as
        ``stored``."""
        updated_at = f"{self._schema_name}.updated_at"
        read_at = (stored or {}).get("updated_at")
        return (
            f"{updated_at} == {yql_quote(read_at)}" if read_at else f"not {updated_at}"
        )

    def _feed_with_retry(
        self,
        doc_id: str,
        fields: dict,
        kind: str,
        retry: bool = True,
        write: Optional[Callable[[Any, str, Dict[str, Any]], None]] = None,
    ) -> bool:
        """Write a graph node/edge through the backend document API (``write``,
        by default a full put), retrying on schema-convergence races.

        Vespa's content-distributor convergence trails the config server by a
        few seconds after a fresh schema deploy. A feed during that window
        surfaces in two shapes depending on which layer rejects it:

        * 400 ``Document type ... does not exist`` — config layer hasn't
          accepted the schema yet.
        * 500 ``APP_FATAL_ERROR ... No handler for document type`` — config
          accepted it, but the content distributor at port 19115 hasn't
          loaded the new bucket handler yet.

        Both are transient post-deploy. Retry up to ~30s so the first
        request after a fresh tenant schema deploy doesn't fail the caller.
        """
        write = write or self._put_fields
        # retry=False (set once the batch has already seen a failure) collapses
        # to a single attempt so a persistent failure doesn't spend the full
        # ~40s convergence budget on every remaining document.
        max_attempts = 8 if retry else 1
        backoff = 2.0
        for attempt in range(max_attempts):
            try:
                with leased_backend(self._resolve_backend) as backend:
                    write(backend, doc_id, fields)
                return True
            except Exception as exc:
                body = str(exc)
                transient = (
                    "does not exist" in body or "No handler for document type" in body
                )
                if not transient or attempt == max_attempts - 1:
                    logger.warning(
                        "Feed for %s %s failed: %s", kind, doc_id, body[:2000]
                    )
                    return False
                time.sleep(backoff)
                backoff = min(backoff * 1.5, 8.0)
        return False

    def _feed_node(
        self, node: Node, tensor_fields: Dict[str, Any], retry: bool = True
    ) -> bool:
        payload = node.to_vespa_document()
        # tensor_fields is empty when encoding failed — ship the node
        # without embeddings rather than blocking the upsert.
        for k, v in tensor_fields.items():
            payload["fields"][k] = v
        return self._feed_with_retry(
            node.doc_id,
            payload["fields"],
            "node",
            retry=retry,
            write=self._merge_node_fields,
        )

    def _feed_edge(self, edge: Edge, retry: bool = True) -> bool:
        """Feed an edge document. Edges don't carry embeddings — semantic
        retrieval is over nodes only."""
        payload = edge.to_vespa_document()
        return self._feed_with_retry(
            edge.doc_id, payload["fields"], "edge", retry=retry
        )

    def _search_filtered(
        self, conditions: List[str], top_k: int, whole_for: str = ""
    ) -> List[Dict[str, Any]]:
        """Run an unranked indexed query and return hit fields.

        ``whole_for`` names what the caller needs every match of: an answer
        from part of the documents then raises instead of returning the part.

        All filtered fields are fast-search attributes, so this is a
        dictionary lookup — the Document-v1 visit-with-selection this
        replaces scanned the tenant's whole graph corpus per call.
        """
        with leased_backend(self._resolve_backend) as backend:
            if not backend.schema_exists(_GRAPH_BASE_SCHEMA, tenant_id=self._tenant_id):
                return []
            url = f"{backend._url}:{backend._port}"
        body = {
            "yql": (
                f"select * from {self._schema_name} where {' and '.join(conditions)}"
            ),
            "hits": top_k,
            # The default query profile caps hits at 400; graph fetches ask
            # for up to 2000, so raise the native limits per request.
            "maxHits": top_k,
            "maxOffset": top_k,
            "ranking": "unranked",
        }
        resp = self._http.post(f"{url}/search/", json=body, timeout=15)
        if not resp.ok:
            raise RuntimeError(
                f"Graph query failed ({resp.status_code}): {resp.text[:200]}"
            )
        hits = vespa_search_children(resp.json(), whole_for, whole=bool(whole_for))
        return [hit.get("fields", {}) for hit in hits]

    def _visit(
        self,
        doc_type: str,
        top_k: int = 100,
        name_contains: Optional[str] = None,
        source_doc_id: Optional[str] = None,
        whole_for: str = "",
    ) -> List[Dict[str, Any]]:
        """Fetch documents of a given doc_type for this tenant, optionally
        scoped server-side to a name filter or one ``source_doc_id``.
        ``whole_for`` is :meth:`_search_filtered`'s."""
        conditions = [
            f"doc_type contains {yql_quote(doc_type)}",
            f"tenant_id contains {yql_quote(self._tenant_id)}",
        ]
        if name_contains:
            conditions.append(f"name contains {yql_quote(name_contains)}")
        if source_doc_id:
            conditions.append(f"source_doc_id contains {yql_quote(source_doc_id)}")
        return self._search_filtered(conditions, top_k, whole_for)

    def _visit_edges(
        self,
        source_node_id: Optional[str] = None,
        target_node_id: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Fetch edges filtered by source or target node id."""
        conditions = [
            'doc_type contains "edge"',
            f"tenant_id contains {yql_quote(self._tenant_id)}",
        ]
        if source_node_id:
            conditions.append(f"source_node_id contains {yql_quote(source_node_id)}")
        if target_node_id:
            conditions.append(f"target_node_id contains {yql_quote(target_node_id)}")
        return self._search_filtered(conditions, top_k=100)

    def delete_edges_from(self, source_doc_id: str) -> int:
        """Delete every edge extracted from ``source_doc_id``. Returns how
        many were deleted.

        Nodes are left to ``delete_mentions_of``. A query or delete that
        fails raises, as does a query Vespa answers from part of the
        documents; edges deleted before it stay deleted and a repeat deletes
        the rest.
        """
        if not source_doc_id:
            raise ValueError("delete_edges_from requires a source_doc_id")
        deleted: set = set()
        for _ in range(_EDGE_DELETE_ROUNDS):
            pending = {
                hit["doc_id"]
                for hit in self._visit(
                    "edge",
                    top_k=_EDGE_DELETE_PAGE,
                    source_doc_id=source_doc_id,
                    whole_for=f"edges of {source_doc_id}",
                )
            } - deleted
            if not pending:
                return len(deleted)
            with leased_backend(self._resolve_backend) as backend:
                for doc_id in sorted(pending):
                    backend.delete_document_fields(
                        doc_id,
                        schema_name=self._schema_name,
                        namespace=_GRAPH_NAMESPACE,
                    )
            deleted |= pending
        raise RuntimeError(
            f"Edges of source {source_doc_id!r} were still listed after "
            f"{len(deleted)} deletes in {_EDGE_DELETE_ROUNDS} rounds"
        )

    def delete_mentions_of(self, source_doc_id: str) -> Dict[str, int]:
        """Remove every mention of ``source_doc_id`` from this tenant's nodes
        and delete each node left with none. Returns ``mentions_removed`` and
        ``nodes_deleted``.

        Each node is a conditional write on the version read, repeated when
        another writer got in between, so sources deleted or indexed together
        keep each other's changes. A read or write that fails raises naming
        the node it stopped at; the nodes before it stay written and a repeat
        does the rest.
        """
        if not source_doc_id:
            raise ValueError("delete_mentions_of requires a source_doc_id")
        totals = {"mentions_removed": 0, "nodes_deleted": 0}
        # Narrows the visit to nodes whose mentions hold the id at all; which
        # mentions are the source's own is decided on the parsed node.
        quoted = re.escape(json.dumps(source_doc_id)[1:-1])
        with leased_backend(self._resolve_backend) as backend:
            if not backend.schema_exists(_GRAPH_BASE_SCHEMA, tenant_id=self._tenant_id):
                return totals
            holders = sorted(
                document["id"].rsplit("::", 1)[-1]
                for document in backend.iter_documents_matching(
                    self._schema_name,
                    "mentions",
                    quoted,
                    ["doc_id"],
                    namespace=_GRAPH_NAMESPACE,
                )
            )
            for doc_id in holders:
                try:
                    removed, deleted = self._drop_mentions(
                        backend, doc_id, source_doc_id
                    )
                except Exception as exc:
                    raise RuntimeError(
                        f"Removing the mentions of source {source_doc_id!r} "
                        f"stopped at node {doc_id} with "
                        f"{totals['mentions_removed']} mentions removed and "
                        f"{totals['nodes_deleted']} nodes deleted: {exc}"
                    ) from exc
                totals["mentions_removed"] += removed
                totals["nodes_deleted"] += deleted
        return totals

    def _drop_mentions(
        self, backend: Any, doc_id: str, source_doc_id: str
    ) -> Tuple[int, int]:
        """Take the mentions of ``source_doc_id`` off one node, deleting the
        node when they were its last. Returns how many mentions were removed
        and how many nodes (0 or 1) deleted."""
        for attempt in range(_NODE_MERGE_ATTEMPTS):
            if attempt:
                time.sleep(random.uniform(0, 0.05))
            stored = backend.get_document_fields(
                doc_id, schema_name=self._schema_name, namespace=_GRAPH_NAMESPACE
            )
            mentions = json.loads((stored or {}).get("mentions") or "[]")
            kept = [
                mention
                for mention in mentions
                if mention["source_doc_id"] != source_doc_id
            ]
            removed = len(mentions) - len(kept)
            if not removed:
                return 0, 0
            if kept:
                applied = backend.conditional_update_document_fields(
                    doc_id,
                    {"mentions": json.dumps(kept), "updated_at": _utcnow_iso()},
                    condition=self._as_read(stored),
                    schema_name=self._schema_name,
                    namespace=_GRAPH_NAMESPACE,
                )
            else:
                applied = backend.conditional_delete_document_fields(
                    doc_id,
                    condition=self._as_read(stored),
                    schema_name=self._schema_name,
                    namespace=_GRAPH_NAMESPACE,
                )
            if applied:
                return removed, 0 if kept else 1
        raise RuntimeError(
            f"node {doc_id} was changed by another writer on each of "
            f"{_NODE_MERGE_ATTEMPTS} attempts"
        )

    def get_edge_by_id(self, edge_id: str) -> Optional[Dict[str, Any]]:
        """Fetch a single edge's fields by its deterministic ``edge_id``.

        The edge doc_id is ``kg_edge_{safe_tenant}_{edge_id}`` (see
        ``Edge.doc_id``), so a direct by-id document GET resolves it without
        visiting and filtering the whole edge set. Returns ``None`` only when
        the edge does not exist; a backend failure raises so an outage is
        never mistaken for a missing edge.
        """
        doc_id = f"kg_edge_{_safe_tenant(self._tenant_id)}_{edge_id}"
        with leased_backend(self._resolve_backend) as backend:
            return backend.get_document_fields(
                doc_id, schema_name=self._schema_name, namespace=_GRAPH_NAMESPACE
            )
