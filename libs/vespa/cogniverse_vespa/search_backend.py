"""
Production-ready Vespa search backend with advanced features.

Features:
- Connection pooling with health checks
- Retry logic with exponential backoff
- Circuit breaker pattern
- Comprehensive metrics collection
- Request correlation and tracing
- Strategy-based search with no hardcoded logic
"""

import logging
import math
import re
import threading
import time
import uuid
from collections import defaultdict, deque
from collections.abc import Callable, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Deque, Dict, Iterator, List, Optional, Sequence, Union

import httpr
import ijson
import numpy as np
import requests
from vespa.exceptions import VespaError

from cogniverse_core.common.utils.retry import RetryConfig, retry_with_backoff
from cogniverse_core.query.encoders import encoder_outage_errors, query_encoder_service
from cogniverse_sdk.document import (
    ALLOWED_RESULT_GRANULARITIES,
    ContentType,
    Document,
    DocumentFieldMapping,
    ProcessingStatus,
    SearchResult,
    SearchResultBatch,
    resolve_result_granularity,
)
from cogniverse_sdk.interfaces.backend import (
    BackendClosedError,
    SchemaNotDeployedError,
    SearchBackend,
)
from cogniverse_vespa._vespa_factory import apply_failfast_timeouts, make_vespa_app
from cogniverse_vespa._yql import nearest_neighbor as yql_nearest_neighbor
from cogniverse_vespa._yql import yql_quote
from cogniverse_vespa.search_timeout import SearchTimedOut, vespa_timed_out

logger = logging.getLogger(__name__)

# Transient search failures: retried and counted by the circuit breaker.
# pyvespa's sync client raises httpr transport errors for a refused, reset or
# hung connection, and VespaError (a bare Exception) for 4xx/5xx error bodies;
# _healthy_response_root raises VespaError for degraded answers. A query that
# ran out of its time budget is raised as SearchTimedOut instead, which is
# neither.
_TRANSIENT_SEARCH_ERRORS = (
    httpr.TransportError,
    requests.RequestException,
    ConnectionError,
    TimeoutError,
    VespaError,
)


def _answer_root(response: Any) -> Mapping:
    """The ``root`` of a Vespa answer, or ``{}`` when the answer has none;
    ``_healthy_response_root`` names a malformed answer."""
    try:
        body = response.get_json()
    except AttributeError:
        return {}
    root = body.get("root") if isinstance(body, Mapping) else None
    return root if isinstance(root, Mapping) else {}


_SEARCH_CONTENT_TYPES = {
    "audio": ContentType.AUDIO,
    "code": ContentType.DOCUMENT,
    "document": ContentType.DOCUMENT,
    "image": ContentType.IMAGE,
    "memory": ContentType.DOCUMENT,
    "text": ContentType.TEXT,
    "video": ContentType.VIDEO,
    "wiki": ContentType.DOCUMENT,
}

_SOURCE_COLLAPSE_OVERSAMPLE_KEY = "source_collapse_oversample"
_SOURCE_COLLAPSE_OVERSAMPLE_DEFAULT = 4
_SOURCE_COLLAPSE_FETCH_LIMIT_CEILING = 256
_SOURCE_COLLAPSE_OVERSAMPLE_MAX = 64
# Vespa's default grouping.globalMaxGroups: groups plus summaries per query.
_SOURCE_GROUPING_MAX_ROWS = 10000
# Documents asked of each document/v1 visit response.
VISIT_PAGE_DOCUMENTS = 16
# Buckets a visit that only lists matching documents reads at a time.
_LISTING_VISIT_CONCURRENCY = 4
# Bytes of a visit response read off the stream at a time.
_VISIT_READ_BYTES = 64 * 1024
_FIELD_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def _schema_source_identity_field(
    schema_json: Optional[Mapping[str, Any]],
    *,
    schema_name: str,
    required: bool = False,
) -> Optional[str]:
    """Return the schema's source identity field from document_mapping.id."""
    mapping = DocumentFieldMapping.from_schema_json(
        dict(schema_json or {}), schema_name=schema_name, required=False
    )
    if mapping is None or not mapping.id:
        if required:
            raise ValueError(
                f"Schema {schema_name!r} declares no document_mapping.id — "
                "source granularity requires a source identity field"
            )
        return None
    return mapping.id


def _schema_source_title_field(
    schema_json: Optional[Mapping[str, Any]], *, schema_name: str
) -> Optional[str]:
    """Return the schema's source title field from document_mapping.title.

    Ingestion stores the source's original file basename there, which stays
    stable when the source identity is a content hash.
    """
    mapping = DocumentFieldMapping.from_schema_json(
        dict(schema_json or {}), schema_name=schema_name, required=False
    )
    if mapping is None or not mapping.title:
        return None
    return mapping.title


def _source_identity_attribute(
    schema_json: Optional[Mapping[str, Any]], *, schema_name: str
) -> str:
    """Return the source identity field, which grouping needs as an attribute."""
    field_name = _schema_source_identity_field(
        schema_json, schema_name=schema_name, required=True
    )
    document = (schema_json or {}).get("document") or {}
    for schema_field in document.get("fields") or ():
        if isinstance(schema_field, Mapping) and schema_field.get("name") == field_name:
            if "attribute" in (schema_field.get("indexing") or ()):
                return field_name
            break
    raise ValueError(
        f"Schema {schema_name!r} source identity field {field_name!r} is not an "
        "attribute; source granularity groups by it"
    )


def _schema_temporal_field_names(
    schema_json: Optional[Mapping[str, Any]],
) -> tuple[str, ...]:
    """Return the schema-declared per-segment temporal field names.

    The search path uses this to avoid hardcoding a fixed key list. Any schema
    that declares ``*_time`` document fields can surface them in
    ``matched_segments``; schemas without such fields get none.
    """
    if not isinstance(schema_json, Mapping):
        return ()
    document = schema_json.get("document")
    if not isinstance(document, Mapping):
        return ()
    fields = document.get("fields")
    if not isinstance(fields, list):
        return ()

    temporal_fields: List[str] = []
    for schema_field in fields:
        if not isinstance(schema_field, Mapping):
            continue
        name = schema_field.get("name")
        if isinstance(name, str) and name.endswith("_time"):
            temporal_fields.append(name)
    return tuple(temporal_fields)


def _source_collapse_oversample(profile_config: Mapping[str, Any]) -> int:
    """The profile's source oversample: candidates and window rows per source."""
    oversample = profile_config.get(
        _SOURCE_COLLAPSE_OVERSAMPLE_KEY, _SOURCE_COLLAPSE_OVERSAMPLE_DEFAULT
    )
    if type(oversample) is not int:
        raise ValueError(f"{_SOURCE_COLLAPSE_OVERSAMPLE_KEY} must be an integer")
    if oversample < 1:
        raise ValueError(f"{_SOURCE_COLLAPSE_OVERSAMPLE_KEY} must be >= 1")
    if oversample > _SOURCE_COLLAPSE_OVERSAMPLE_MAX:
        raise ValueError(
            f"{_SOURCE_COLLAPSE_OVERSAMPLE_KEY} must be <= "
            f"{_SOURCE_COLLAPSE_OVERSAMPLE_MAX}"
        )
    return oversample


def source_grouping_rows(top_k: int, window: int) -> int:
    """Groups plus summaries a source grouping may return, within the limit."""
    rows = top_k * (1 + window)
    if rows > _SOURCE_GROUPING_MAX_ROWS:
        raise ValueError(
            f"Source search for top_k={top_k} with {window} segments per source "
            f"needs {rows} grouping rows, above the limit of "
            f"{_SOURCE_GROUPING_MAX_ROWS}"
        )
    return rows


def nearest_neighbor_candidates(limit: int, rank_config: Mapping[str, Any]) -> int:
    """Nearest neighbours a query retrieves: ``limit``, or the rank profile's
    second-phase rerank count when that is larger, so the rerank orders the
    candidates it is declared over and not only as many as were asked for."""
    return max(limit, rank_config.get("rerank_count") or 0)


def _source_collapse_fetch_limit(top_k: int, oversample: int) -> int:
    """Derive the fetch window for source-level collapse."""
    # The ceiling bounds the OVERSAMPLING, never the request itself: collapsing
    # to top_k distinct sources is impossible from fewer than top_k documents,
    # so a ceiling below top_k would silently truncate a legal request.
    return max(
        top_k,
        min(top_k * oversample, _SOURCE_COLLAPSE_FETCH_LIMIT_CEILING),
    )


def source_grouping(field_name: str, top_k: int, window: int) -> str:
    """Grouping clause keeping the best ``top_k`` sources by best segment.

    Equal best scores order by source id, so the ``top_k`` cut-off is
    deterministic. Each source reports its matched-segment count and keeps
    its ``window`` best segments.
    """
    return (
        f"all(group({field_name}) max({top_k}) "
        f"order(-max(relevance()), max({field_name})) "
        f"each(output(count()) max({window}) each(output(summary()))))"
    )


def grouped_value_count(
    root: Mapping[str, Any], field_name: str, schema_name: str
) -> int:
    """The number of ``field_name`` groups in an
    ``all(group(field) output(count()))`` response root: the grouping root's
    ``count()``."""
    total_count = (root.get("fields") or {}).get("totalCount")
    if type(total_count) is not int:
        raise VespaError(f"Vespa count of {schema_name} has no totalCount")
    group_roots = [
        child
        for child in root.get("children") or ()
        if isinstance(child, Mapping)
        and str(child.get("id", "")).startswith("group:root")
    ]
    if not group_roots and not total_count:
        return 0
    if len(group_roots) != 1:
        raise VespaError(f"Vespa count of {schema_name} has no grouping root")
    count = (group_roots[0].get("fields") or {}).get("count()")
    if type(count) is not int or count < 0:
        raise VespaError(
            f"Vespa count of {schema_name} reports {count!r} {field_name} groups"
        )
    if total_count and not count:
        raise VespaError(
            f"Vespa counted {total_count} segments of {schema_name} into no "
            f"{field_name} groups"
        )
    return count


def source_group_hits(
    root: Mapping[str, Any], field_name: str, correlation_id: str
) -> tuple[int, List[tuple[List[Mapping[str, Any]], int]]]:
    """Walk a ``source_grouping`` response root into its source groups.

    Returns the matched-segment ``totalCount`` and, per source in Vespa's
    group order, its raw segment hits and matched-segment count. The caller
    has already rejected ``root.errors``.

    Raises:
        VespaError: If the grouping is missing or inconsistent with the
            matched segment count.
    """
    total_count = (root.get("fields") or {}).get("totalCount")
    if type(total_count) is not int:
        raise VespaError(f"[{correlation_id}] Vespa grouped response has no totalCount")
    group_roots = [
        child
        for child in root.get("children") or ()
        if isinstance(child, Mapping)
        and str(child.get("id", "")).startswith("group:root")
    ]
    if len(group_roots) != 1:
        raise VespaError(f"[{correlation_id}] Vespa response has no grouping root")
    groups: List[Any] = []
    for group_list in group_roots[0].get("children") or ():
        if isinstance(group_list, Mapping) and group_list.get("label") == field_name:
            groups = group_list.get("children") or []
    if total_count and not groups:
        raise VespaError(
            f"[{correlation_id}] Vespa grouped {total_count} matched segments "
            "into no source groups"
        )

    sources: List[tuple[List[Mapping[str, Any]], int]] = []
    for group in groups:
        if not isinstance(group, Mapping):
            raise VespaError(f"[{correlation_id}] Vespa source group is malformed")
        hits: List[Mapping[str, Any]] = []
        for hit_list in group.get("children") or ():
            if isinstance(hit_list, Mapping) and hit_list.get("label") == "hits":
                hits = list(hit_list.get("children") or ())
        if not hits:
            raise VespaError(
                f"[{correlation_id}] Vespa source group {group.get('id')!r} has no hits"
            )
        count = (group.get("fields") or {}).get("count()")
        if type(count) is not int or count < len(hits):
            raise VespaError(
                f"[{correlation_id}] Vespa source group {group.get('id')!r} "
                f"reports segment count {count!r} for {len(hits)} hits"
            )
        sources.append((hits, count))
    return total_count, sources


# The features a rank profile reports a hit's similarity to the query vector
# under, as Vespa names them in a response: the closeness of the hit's float
# embedding, and the query's float vector against the hit's sign bits. Each
# is a scale of its own. A hit of a grouped search carries only the profile's
# summary features, any other hit its match features too.
EMBEDDING_CLOSENESS_FEATURE = "closeness(field,embedding)"
FLOAT_BINARY_SIMILARITY_FEATURE = "float_binary_similarity"
SIMILARITY_FEATURES = (EMBEDDING_CLOSENESS_FEATURE, FLOAT_BINARY_SIMILARITY_FEATURE)
_RANK_FEATURE_FIELDS = ("matchfeatures", "summaryfeatures")


def _result_source_key(result: SearchResult) -> str:
    """Return the source identity key for one search hit."""
    source_id = result.document.metadata.get("source_id") or result.document.id
    return str(source_id)


def _source_segment_row(
    result: SearchResult, temporal_field_names: tuple[str, ...] = ()
) -> Dict[str, Any]:
    """Return one source-window segment row for API output."""
    row = {"document_id": result.document.id, "score": result.score}
    for field_name in temporal_field_names:
        value = result.document.metadata.get(field_name)
        if value is not None:
            row[field_name] = value
    return row


def _collapse_results_by_source(
    results: List[SearchResult],
    *,
    top_k: int,
    fetch_limit: int,
    total_count: Optional[int],
    temporal_field_names: tuple[str, ...] = (),
    source_search_incomplete: bool = False,
    segment_counts: Mapping[str, int],
) -> SearchResultBatch:
    """Keep the best hit per source identity in relevance order.

    ``segment_counts`` maps each source to its matched-segment count, which
    becomes its ``segments_in_window``.
    """
    grouped_results: Dict[str, List[SearchResult]] = {}
    ordered_source_keys: List[str] = []

    for result in results:
        source_key = _result_source_key(result)
        if source_key not in grouped_results:
            grouped_results[source_key] = []
            ordered_source_keys.append(source_key)
        grouped_results[source_key].append(result)

    collapsed: List[SearchResult] = []
    for source_key in ordered_source_keys[:top_k]:
        source_results = grouped_results[source_key]
        best_result = source_results[0]
        collapsed.append(
            SearchResult(
                document=best_result.document,
                score=best_result.score,
                highlights=dict(best_result.highlights),
                matched_segments=[
                    _source_segment_row(result, temporal_field_names)
                    for result in source_results
                ],
                segments_in_window=segment_counts[source_key],
                similarity=best_result.similarity,
                similarity_measure=best_result.similarity_measure,
            )
        )

    if total_count is not None:
        num_collapsed_documents = max(total_count - len(collapsed), 0)
    else:
        num_collapsed_documents = max(len(results) - len(collapsed), 0)

    return SearchResultBatch(
        collapsed,
        result_granularity="source",
        num_collapsed_documents=num_collapsed_documents,
        total_count=total_count,
        source_search_incomplete=source_search_incomplete,
    )


def _query_health_error(response: Any) -> Optional[str]:
    """Return the reason a Vespa query response is not fully healthy."""
    if response is None:
        return "health probe returned no response"
    try:
        status_code = response.status_code
    except AttributeError:
        return "health probe response is missing status_code"
    if status_code != 200:
        return f"health probe returned HTTP {status_code}"
    try:
        body = response.get_json() or {}
    except AttributeError:
        return "health probe response is missing get_json"
    if not isinstance(body, Mapping):
        return "health probe returned a malformed response"
    root = body.get("root")
    if not isinstance(root, Mapping):
        return "health probe returned a malformed root"
    errors = root.get("errors")
    if errors:
        return f"health probe returned errors: {errors!r}"
    coverage = root.get("coverage") or {}
    if isinstance(coverage, Mapping) and coverage.get("degraded"):
        return f"health probe coverage degraded: {coverage!r}"
    return None


def _format_query_vector_param(arr: np.ndarray, input_type: str):
    """Format a query embedding for a Vespa query-tensor input.

    Classifies by the input's declared tensor TYPE, not the schema name: a
    mapped dimension (``querytoken{}``) means a multi-vector ``{token: vector}``
    input; otherwise it is a dense ``tensor(v[dim])`` single vector. The type is
    authoritative per input, so a mixed schema (dense ``acoustic_query`` + mapped
    ``qt``) and a dense schema whose name lacks an ``_sv_``/``_lvt_`` token both
    encode correctly, where a schema-name heuristic misclassified one of them. A
    ``(1, dim)`` array is a single vector either way, so flatten it for the dense
    case and only dict-ify a genuine multi-row input.
    """
    if "{" not in input_type:  # dense tensor(v[dim]) — no mapped dimension
        if arr.ndim == 2:
            if arr.shape[0] == 0:
                raise ValueError(
                    f"Dense single-vector input '{input_type}' received an empty "
                    "query embedding (no vectors)."
                )
            if arr.shape[0] > 1:
                raise ValueError(
                    f"Dense single-vector input '{input_type}' received "
                    f"{arr.shape[0]} query vectors but binds exactly one. "
                    "Refusing to silently drop rows."
                )
            arr = arr[0]
        return arr.tolist()
    if arr.ndim == 2:
        return {str(i): v.tolist() for i, v in enumerate(arr)}
    return arr.tolist()


def _coerce_numpy_scalar(value: object) -> object:
    """Convert a numpy scalar to its native Python equivalent.

    ``np.float64`` is a ``float`` subclass, so ``repr`` on it emits
    ``np.float64(0.5)`` — malformed YQL. ``np.int64``/``np.bool_`` are not
    ``int``/``bool`` subclasses, so they miss the numeric branch entirely and
    fall through to ``contains "5"``. ``.item()`` yields a plain Python scalar
    that serializes correctly. Non-numpy values pass through unchanged.
    """
    return value.item() if isinstance(value, np.generic) else value


_SAFE_FILTER_FIELD = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*(\.[A-Za-z_][A-Za-z0-9_]*)*$")


def _validate_filter_field_name(field_name: object) -> str:
    """Reject filter keys that aren't plain Vespa field identifiers.

    Filter values are escaped via yql_quote/_yql_scalar, but the field NAME is
    interpolated raw into the YQL where-clause. A caller-supplied key carrying
    YQL syntax (spaces, parens, quotes, operators) breaks out of the
    AND-grouped filter and injects arbitrary predicates.
    """
    if not isinstance(field_name, str) or not _SAFE_FILTER_FIELD.match(field_name):
        raise ValueError(
            f"Invalid filter field name {field_name!r}: filter keys must be "
            "Vespa field identifiers ([A-Za-z_][A-Za-z0-9_]*)"
        )
    return field_name


def _with_profile_filters(
    profile_name: str,
    profile_config: Mapping[str, Any],
    filters: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    """``filters`` under the profile's ``search_filters``: a field the profile
    restricts is restricted on every search through it, whatever the request
    asks of that field."""
    fixed = profile_config.get("search_filters")
    if fixed is None:
        return dict(filters or {})
    if not isinstance(fixed, Mapping):
        raise ValueError(
            f"Profile '{profile_name}' search_filters must map a field to the "
            f"value it holds, got {type(fixed).__name__}"
        )
    return {**(filters or {}), **fixed}


def _visit_page(
    visit_url: str, params: Dict[str, Any], continuation: List[str]
) -> Iterator[Dict[str, Any]]:
    """Yield each document of one document/v1 visit response as it is
    parsed off the stream, as its ``id`` and fields; the page's continuation
    token, when it has one, is appended to ``continuation``. Raises
    RuntimeError naming the page when it cannot be read in full."""
    documents: List[Dict[str, Any]] = ijson.sendable_list()
    tokens: List[str] = ijson.sendable_list()
    parse_documents = ijson.items_coro(documents, "documents.item", use_float=True)
    parse_continuation = ijson.items_coro(tokens, "continuation", use_float=True)
    try:
        with requests.get(
            visit_url, params=params, timeout=30, stream=True
        ) as response:
            if response.status_code != 200:
                raise RuntimeError(
                    "Vespa embedding export returned "
                    f"HTTP {response.status_code} from {visit_url}"
                )
            for chunk in response.iter_content(_VISIT_READ_BYTES):
                parse_documents.send(chunk)
                parse_continuation.send(chunk)
                while documents:
                    yield _visited(documents.pop(0))
            parse_documents.close()
            parse_continuation.close()
    except (requests.RequestException, ijson.JSONError) as exc:
        raise RuntimeError(
            f"Vespa embedding export could not read the page of {visit_url} "
            f"after continuation {params.get('continuation')!r}: {exc}"
        ) from exc
    while documents:
        yield _visited(documents.pop(0))
    continuation.extend(tokens)


def _visited(document: Dict[str, Any]) -> Dict[str, Any]:
    return {"id": document.get("id", ""), **document.get("fields", {})}


def _is_tensor(value: Any) -> bool:
    """Whether a document/v1 field value is a tensor, which Vespa renders
    as an object naming its tensor type."""
    return isinstance(value, dict) and str(value.get("type", "")).startswith("tensor")


def _yql_scalar(value: object, field: str) -> str:
    """Serialize a scalar filter value into a YQL-safe literal.

    Used for both equality and range bounds. Numerics must be finite — NaN
    and Inf produce malformed YQL (``field >= nan``) that Vespa rejects.
    Strings are quoted via ``yql_quote`` so an ISO timestamp like
    ``"2024-01-01"`` (a string that looks numeric) survives the parser.
    """
    value = _coerce_numpy_scalar(value)
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, (int, float)):
        v = float(value)
        if math.isnan(v) or math.isinf(v):
            raise ValueError(
                f"Non-finite numeric filter value {value!r} for field {field!r}"
            )
        return repr(value) if isinstance(value, float) else str(value)
    if isinstance(value, str):
        return yql_quote(value)
    return yql_quote(str(value))


# Module-level cache for ranking strategies extracted from schemas
# This is populated once and shared across all VespaSearchBackend instances
_RANKING_STRATEGIES_CACHE: Optional[Dict[str, Dict[str, Any]]] = None
_CACHE_LOCK = threading.Lock()


@dataclass
class ConnectionPoolConfig:
    """Configuration for connection pool"""

    max_connections: int = 10
    min_connections: int = 2
    connection_timeout: float = 30.0
    idle_timeout: float = 300.0
    health_check_interval: float = 60.0


# Sliding window size for the p95 latency percentile (bounds memory on a
# process-lifetime-cached backend).
_LATENCY_WINDOW = 1000


@dataclass
class SearchMetrics:
    """Comprehensive search metrics.

    Thread-safe: searches record from pool worker threads concurrently, so
    every mutation runs under a lock (an unguarded ``+=`` loses counts) and
    the percentile sorts a locked snapshot (sorting the live deque while
    another thread appends raises).
    """

    total_searches: int = 0
    successful_searches: int = 0
    failed_searches: int = 0
    total_latency_ms: float = 0
    # Bounded window for the p95 percentile. VespaSearchBackend instances are
    # cached for the process lifetime, so an unbounded list leaked one float
    # per query forever. The lifetime average uses total_latency_ms /
    # total_searches (below), not this window.
    search_latencies: Deque[float] = field(
        default_factory=lambda: deque(maxlen=_LATENCY_WINDOW)
    )
    strategy_usage: Dict[str, int] = field(default_factory=lambda: defaultdict(int))
    error_types: Dict[str, int] = field(default_factory=lambda: defaultdict(int))
    _lock: threading.Lock = field(
        default_factory=threading.Lock, repr=False, compare=False
    )

    def record_search(
        self,
        success: bool,
        latency_ms: float,
        strategy: str,
        error: Optional[Exception] = None,
    ):
        """Record search metrics"""
        with self._lock:
            self.total_searches += 1
            self.total_latency_ms += latency_ms
            self.search_latencies.append(latency_ms)

            if success:
                self.successful_searches += 1
            else:
                self.failed_searches += 1
                if error:
                    self.error_types[type(error).__name__] += 1

            self.strategy_usage[strategy] += 1

    @property
    def success_rate(self) -> float:
        """Calculate success rate"""
        if self.total_searches == 0:
            return 100.0
        return (self.successful_searches / self.total_searches) * 100

    @property
    def avg_latency_ms(self) -> float:
        """Lifetime average latency (from running totals, not the p95 window)."""
        if self.total_searches == 0:
            return 0.0
        return self.total_latency_ms / self.total_searches

    @property
    def p95_latency_ms(self) -> float:
        """Calculate 95th percentile latency"""
        with self._lock:
            if not self.search_latencies:
                return 0.0
            sorted_latencies = sorted(self.search_latencies)
        idx = int(len(sorted_latencies) * 0.95)
        return sorted_latencies[min(idx, len(sorted_latencies) - 1)]


class VespaConnection:
    """Managed Vespa connection with health checking.

    Queries run over a persistent ``VespaSync`` HTTP client so TCP
    connections are reused across searches — ``Vespa.query()`` itself
    builds and tears down a fresh client per call, which made the pool
    reuse app objects but never sockets. The pool hands a connection to
    one searcher at a time, so the client sees no concurrent use;
    ``health_check`` (which runs from the pool's background thread,
    possibly while the connection is checked out) probes through that same
    persistent fail-fast ``VespaSync`` session, so a hung Vespa cannot stall
    the reaper's health sweep on pyvespa's minutes-long default timeout.
    """

    def __init__(self, url: str, connection_id: str):
        self.connection_id = connection_id
        self.vespa = make_vespa_app(url=url)
        self._sync = self.vespa.syncio(connections=4)
        self._sync._open_http_client()
        # Same fail-fast clamp as the document/config sessions — without it
        # the user-facing search path kept pyvespa's 120s x 11-attempt
        # defaults, so a hung Vespa blocked each query for minutes.
        apply_failfast_timeouts(self._sync)
        self.last_used = time.time()
        self.is_healthy = True
        self._lock = threading.Lock()

    def query(self, *args, **kwargs):
        """Execute query and update last used time"""
        with self._lock:
            self.last_used = time.time()
        return self._sync.query(*args, **kwargs)

    def close(self) -> None:
        """Release the persistent HTTP client."""
        try:
            self._sync._close_http_client()
        except Exception as exc:
            logger.debug(f"Closing {self.connection_id} client failed: {exc}")

    def health_check(self) -> bool:
        """Check connection health"""
        try:
            # Probe through the fail-fast-clamped session, not the raw
            # ``self.vespa`` (pyvespa's 120s x 11-attempt default) — a hung
            # Vespa would otherwise block the reaper's health sweep for minutes,
            # delaying detection and healing of the very connection it checks.
            result = self._sync.query(yql="select * from sources * where true limit 1")
            self.is_healthy = _query_health_error(result) is None
            return self.is_healthy
        except Exception as e:
            logger.warning(f"Health check failed for {self.connection_id}: {e}")
            self.is_healthy = False
            return False

    @property
    def idle_time(self) -> float:
        """Time since last use in seconds"""
        return time.time() - self.last_used


class ConnectionPool:
    """Thread-safe connection pool with health monitoring"""

    def __init__(self, url: str, config: ConnectionPoolConfig):
        self.url = url
        self.config = config
        self._connections: List[VespaConnection] = []
        self._available: List[VespaConnection] = []
        # Connections the health reaper wants gone but that are checked out —
        # closing them mid-query would break the holder's request and re-add a
        # closed connection when the holder returns it. Marked here instead and
        # closed on return by get_connection's finally.
        self._removing: set = set()
        self._lock = threading.Lock()
        # Signalled whenever a connection returns to the pool, so waiters
        # wake immediately instead of polling on a sleep loop.
        self._returned = threading.Condition(self._lock)
        self._stop_health_check = threading.Event()
        self._closed = False

        self._initialize_connections()

        self._health_check_thread = threading.Thread(
            target=self._health_check_loop, daemon=True
        )
        self._health_check_thread.start()

    def _initialize_connections(self):
        """Create initial connections"""
        for i in range(self.config.min_connections):
            conn = VespaConnection(self.url, f"conn-{uuid.uuid4().hex[:8]}")
            self._connections.append(conn)
            self._available.append(conn)
            logger.info(f"Created connection {conn.connection_id}")

    @contextmanager
    def get_connection(self):
        """Get a connection from the pool"""
        conn = None
        deadline = time.monotonic() + self.config.connection_timeout

        try:
            with self._returned:
                while conn is None:
                    if self._closed:
                        raise RuntimeError("Vespa connection pool is closed")
                    if self._available:
                        conn = self._available.pop()
                    elif len(self._connections) < self.config.max_connections:
                        # Create new connection if under limit
                        conn = VespaConnection(self.url, f"conn-{uuid.uuid4().hex[:8]}")
                        self._connections.append(conn)
                        logger.info(f"Created new connection {conn.connection_id}")
                    else:
                        # Block until a connection returns — the previous
                        # 100ms sleep-poll added up to a tick of latency per
                        # starved query and burned CPU while waiting.
                        remaining = deadline - time.monotonic()
                        if remaining <= 0 or not self._returned.wait(remaining):
                            if not self._available:
                                raise TimeoutError("No connections available")

            yield conn

        finally:
            close_on_return = False
            if conn is not None:
                with self._returned:
                    if self._closed:
                        self._removing.discard(conn)
                        if conn in self._connections:
                            self._connections.remove(conn)
                    elif conn in self._removing:
                        # The reaper marked it unhealthy while we held it —
                        # drop and close it now instead of handing a bad
                        # connection to the next searcher.
                        self._removing.discard(conn)
                        if conn in self._connections:
                            self._connections.remove(conn)
                        close_on_return = True
                    else:
                        self._available.append(conn)
                        self._returned.notify()
            if close_on_return:
                conn.close()

    def _health_check_loop(self):
        """Periodic health check for all connections"""
        while not self._stop_health_check.is_set():
            try:
                unhealthy = []

                # Snapshot under the lock, probe outside it — health checks
                # are network calls, and holding the pool lock through the
                # sweep blocked every get_connection for its duration.
                with self._lock:
                    snapshot = list(self._connections)

                for conn in snapshot:
                    if not conn.health_check():
                        unhealthy.append(conn)
                    elif conn.idle_time > self.config.idle_timeout:
                        # Remove idle connections above minimum
                        with self._lock:
                            above_min = (
                                len(self._connections) > self.config.min_connections
                            )
                        if above_min:
                            unhealthy.append(conn)

                # Remove unhealthy connections
                for conn in unhealthy:
                    self._remove_connection(conn)

            except Exception as e:
                logger.error(f"Health check error: {e}")

            self._stop_health_check.wait(self.config.health_check_interval)

    def _remove_connection(self, conn: VespaConnection):
        """Remove a connection from the pool.

        Only closes a connection that is NOT checked out. A checked-out
        connection (in ``_connections`` but not ``_available``) is marked for
        removal and closed by ``get_connection``'s finally when its holder
        returns it — closing it here would break the in-flight query and re-add
        a closed connection to the available list.
        """
        close_now = False
        with self._lock:
            if conn in self._available:
                self._available.remove(conn)
                if conn in self._connections:
                    self._connections.remove(conn)
                self._removing.discard(conn)
                close_now = True
            elif conn in self._connections:
                # Checked out — defer the close to the holder's return.
                self._removing.add(conn)
        if close_now:
            conn.close()
            logger.info(f"Removed connection {conn.connection_id}")

    def close(self):
        """Close all connections and stop health checks"""
        with self._returned:
            if self._closed:
                return
            self._closed = True
            self._returned.notify_all()

        self._stop_health_check.set()
        if self._health_check_thread.is_alive():
            self._health_check_thread.join(timeout=5)

        with self._lock:
            for conn in self._connections:
                conn.close()
            self._connections.clear()
            self._available.clear()


class VespaSearchBackend(SearchBackend):
    """Production-ready Vespa search backend"""

    # Set at class level so every construction path has it, including
    # callers that build an instance without running __init__.
    _closed = False

    def __init__(
        self,
        backend_url: str = None,
        backend_port: int = None,
        schema_name: str = None,
        query_encoder: Optional[Any] = None,
        enable_metrics: bool = True,
        enable_connection_pool: bool = True,
        pool_config: Optional[ConnectionPoolConfig] = None,
        retry_config: Optional[RetryConfig] = None,
        config: Optional[Dict[str, Any]] = None,
        config_manager=None,
        schema_loader=None,
        *,
        is_schema_deployed: Callable[[str, str], bool],
    ):
        """
        Initialize Vespa search backend.

        When config is provided, backend_url/backend_port/schema_name are ignored.
        The profile is resolved at query time from search() parameters.

        Args:
            backend_url: Backend URL (used when config is None)
            backend_port: Backend port (used when config is None)
            schema_name: Schema name (used when config is None; set per-query otherwise)
            query_encoder: Optional query encoder instance
            enable_metrics: Whether to collect metrics
            enable_connection_pool: Whether to use connection pooling
            pool_config: Connection pool configuration
            retry_config: Retry configuration
            config: Backend configuration dict (preferred; takes precedence)
            config_manager: ConfigManager for dependency injection
            schema_loader: SchemaLoader for dependency injection
            is_schema_deployed: ``(tenant_id, base_schema_name)`` to whether
                the tenant has that base schema deployed. Every search asks it
                before querying and raises ``SchemaNotDeployedError`` on False;
                production passes a ``DeployedSchemaNames`` over the config
                manager. A read failure propagates.
        """
        self._schema_loader = schema_loader
        self._config_manager = config_manager
        self._is_schema_deployed = is_schema_deployed

        # initialize() replaces self.profiles and self.default_profiles
        # together; searches read both under the same lock.
        self._profiles_lock = threading.RLock()

        if config is not None:
            self.backend_url = config.get("url", "http://localhost")
            self.backend_port = config.get("port", 8080)
            self.profiles = dict(config.get("profiles", {}))
            self.default_profiles = dict(config.get("default_profiles", {}))
            self.schema_name = None
            self.query_encoder = query_encoder or config.get("query_encoder")
        else:
            self.backend_url = backend_url
            self.backend_port = backend_port
            self.schema_name = schema_name
            self.query_encoder = query_encoder
            self.profiles = {}
            self.default_profiles = {}

        full_url = f"{self.backend_url}:{self.backend_port}"

        if enable_connection_pool:
            self.pool = ConnectionPool(full_url, pool_config or ConnectionPoolConfig())
        else:
            self.pool = None
            self.vespa = make_vespa_app(url=self.backend_url, port=self.backend_port)

        self.retry_config = retry_config or RetryConfig(
            max_attempts=3,
            initial_delay=0.5,
            exceptions=_TRANSIENT_SEARCH_ERRORS,
        )

        # Breaker around the (retried) search path, keyed per endpoint so a
        # down Vespa trips fast instead of every query burning its retries.
        # Load-bearing: an open breaker propagates CircuitOpenError.
        from cogniverse_core.common.utils.circuit_breaker import (
            BreakerConfig,
            CircuitBreaker,
        )

        self._search_breaker = CircuitBreaker.get(
            BreakerConfig(
                name=f"vespa_search:{full_url}",
                failure_threshold=5,
                reset_timeout_s=15.0,
                counted_exceptions=_TRANSIENT_SEARCH_ERRORS,
            )
        )

        self._enable_metrics = enable_metrics
        self.metrics = SearchMetrics() if enable_metrics else None

        logger.info(
            f"VespaSearchBackend.__init__: schema_name='{schema_name}' (query-time mode), "
            f"pool={enable_connection_pool}, metrics={enable_metrics}"
        )

    def _tenant_schema_exists(self, base_schema_name: str, tenant_id: str) -> bool:
        """Return True when the tenant has deployed the requested base schema."""
        return self._is_schema_deployed(tenant_id, base_schema_name)

    def initialize(self, config: Dict[str, Any]) -> None:
        """
        Initialize search backend from config.
        Called by backend registry after instantiation.

        Args:
            config: Configuration with keys url, port, schema_name, profile,
                profiles, default_profiles, tenant_id, config_manager
        """
        self.backend_url = config.get("url", "http://localhost")
        self.backend_port = config.get("port", 8080)
        self.schema_name = config.get("schema_name")
        self.query_encoder = None

        # Populate profiles/default_profiles from config. Earlier versions
        # of initialize() dropped these on the floor, so any caller that
        # constructed a backend with no-args and then called initialize()
        # ended up with an empty profiles dict at query time.
        backend_section = config.get("backend", {}) or {}
        with self._profiles_lock:
            self.profiles = dict(
                config.get("profiles") or backend_section.get("profiles") or {}
            )
            self.default_profiles = dict(
                config.get("default_profiles")
                or backend_section.get("default_profiles")
                or {}
            )

        # Combine URL and port
        full_url = f"{self.backend_url}:{self.backend_port}"

        # Initialize output manager

        old_pool = self.pool
        if old_pool is not None:
            old_pool.close()
        self.pool = ConnectionPool(full_url, ConnectionPoolConfig())

        # Honor the enable_metrics choice from __init__ — initialize() used to
        # overwrite it with an unconditional SearchMetrics(), silently ignoring
        # enable_metrics=False on the registry construct-then-initialize path.
        self.metrics = SearchMetrics() if self._enable_metrics else None

        logger.info(
            f"VespaSearchBackend initialized for schema '{self.schema_name}' "
            f"with pool=True, metrics={self._enable_metrics}, {len(self.profiles)} profiles "
            f"(query-time mode)"
        )

    def batch_get_documents(
        self,
        document_ids: List[str],
        *,
        schema_name: str,
        namespace: str,
    ) -> List[Optional[Document]]:
        """
        Retrieve multiple documents by ID using batch search query (primary batch method).

        Args:
            document_ids: List of document IDs to retrieve
            schema_name: Vespa schema to read from. This backend is shared across
                all tenants and ``self.schema_name`` is rewritten by every search
                request, so a caller MUST pass the schema it means to read —
                relying on the shared attribute races concurrent requests and can
                read another tenant's schema.
            namespace: Document v1 namespace used when the document was written.

        Returns:
            List of Document objects (None for not found), in the same order as document_ids
        """
        if not document_ids:
            return []

        # Document v1 point GETs — an O(1) dictionary lookup per id. The
        # previous `id contains "<docid>"` YQL substring-matched the internal
        # document URI, which no index serves, so cost grew with corpus size.
        def _fetch(handle) -> Dict[str, Document]:
            results: Dict[str, Document] = {}
            for doc_id in document_ids:
                response = handle.get_data(
                    schema=schema_name,
                    data_id=doc_id,
                    namespace=namespace,
                    raise_on_not_found=False,
                )
                if response.status_code == 404:
                    continue
                if response.status_code != 200:
                    raise RuntimeError(
                        "Vespa point read returned "
                        f"HTTP {response.status_code} for "
                        f"{namespace}/{schema_name}/{doc_id}"
                    )
                fields = response.json.get("fields", {})
                doc = Document(
                    id=doc_id,
                    content_type=ContentType.VIDEO,
                    text_content=fields.get("content", ""),
                    status=ProcessingStatus.COMPLETED,
                )
                for key, value in fields.items():
                    if value is not None:
                        doc.add_metadata(key, value)
                results[doc_id] = doc
            return results

        try:
            if self.pool:
                with self.pool.get_connection() as conn:
                    results_dict = _fetch(conn._sync)
            else:
                with self.vespa.syncio() as sync_app:
                    results_dict = _fetch(sync_app)

            return [results_dict.get(doc_id) for doc_id in document_ids]

        except Exception as e:
            logger.error(f"Batch document retrieval failed: {e}")
            raise

    def _send_query(self, body: Dict[str, Any]) -> Any:
        if self.pool:
            with self.pool.get_connection() as conn:
                return conn.query(body=body)
        return self.vespa.query(body=body)

    def count_sources(self, profile: str, tenant_id: str) -> int:
        """Distinct sources ``tenant_id`` holds in ``profile``'s schema: the
        distinct values of the schema's source identity attribute.

        Raises:
            ValueError: The profile is unknown, or its schema declares no
                source identity attribute.
            SchemaNotDeployedError: The tenant has not deployed the schema.
            VespaError: The count failed or came back degraded (after the
                backend's retries).
        """
        from cogniverse_core.common.tenant_utils import canonical_tenant_id

        with self._profiles_lock:
            profiles = dict(self.profiles)
        tenant_profiles, _, _ = self._load_tenant_profiles(tenant_id)
        profiles.update(tenant_profiles)
        if profile not in profiles:
            raise ValueError(
                f"Profile {profile!r} not found for tenant {tenant_id!r}. "
                f"Available profiles: {sorted(profiles)}"
            )
        if self._schema_loader is None:
            raise ValueError("Counting sources requires a schema_loader")
        base_schema_name = profiles[profile].get("schema_name", profile)
        field_name = _source_identity_attribute(
            self._schema_loader.load_schema(base_schema_name),
            schema_name=base_schema_name,
        )
        schema_name = (
            f"{base_schema_name}_{canonical_tenant_id(tenant_id).replace(':', '_')}"
        )
        if not self._tenant_schema_exists(base_schema_name, tenant_id):
            raise SchemaNotDeployedError(
                f"Tenant {tenant_id!r} has no deployed schema '{schema_name}' "
                f"(base schema '{base_schema_name}', profile '{profile}'); "
                "deploy it before counting its sources"
            )
        body = {
            "yql": (
                f"select * from {schema_name} where true limit 0 | "
                f"all(group({field_name}) output(count()))"
            ),
            "hits": 0,
            "model.restrict": schema_name,
        }

        def count_once() -> int:
            root = self._healthy_response_root(
                self._send_query(body), f"count:{schema_name}"
            )
            return grouped_value_count(root, field_name, schema_name)

        return retry_with_backoff(config=self.retry_config)(count_once)()

    def get_statistics(self) -> Dict[str, Any]:
        """
        Get search backend statistics.

        Returns:
            Statistics including document count, metrics, etc.
        """
        return self.get_metrics()

    def _generate_binary_embeddings(self, embeddings: np.ndarray) -> np.ndarray:
        """Generate binary embeddings from float embeddings."""
        # Binarize embeddings (>0 becomes 1, <=0 becomes 0)
        binary = np.where(embeddings > 0, 1, 0).astype(np.uint8)

        # Pack bits into bytes
        if len(binary.shape) == 1:
            # 1D embeddings (global)
            # Pad to multiple of 8 bits
            padding = (8 - len(binary) % 8) % 8
            if padding:
                binary = np.pad(binary, (0, padding), mode="constant")
            # Pack bits
            packed = np.packbits(binary).astype(np.int8)
        else:
            # 2D embeddings (patch-based)
            # Pack each patch separately
            packed = np.packbits(binary, axis=1).astype(np.int8)

        return packed

    # Retry only for transient failures (network blips, Vespa hiccups).
    # ValueErrors are permanent config problems — wrong content_type,
    # missing profile, malformed inputs — and retrying them just multiplies
    # the wasted latency (e.g. "No profiles found for type 'wiki'" from an
    # empty wiki cache would burn 3×~5s backoffs).
    def search(self, query_dict: Dict[str, Any]) -> List[SearchResult]:
        """Search, guarding the retried path with the per-endpoint breaker.

        Vespa is load-bearing, so an open breaker propagates ``CircuitOpenError``
        (the caller surfaces it) rather than degrading to empty results. A
        query that ran out of its time budget raises ``SearchTimedOut`` after
        one attempt and does not count against the breaker.
        """
        if self._closed:
            raise BackendClosedError(
                f"VespaSearchBackend for {self.backend_url}:{self.backend_port} "
                f"is closed; its connection pool was released. Obtain a fresh "
                f"instance from BackendRegistry.get_search_backend()."
            )
        return self._search_breaker.call(self._search_retried, query_dict)

    def prepare_tenant_search(
        self, tenant_id: str, profile: str, *, encoder: bool = True
    ) -> None:
        """Read and build what ``tenant_id``'s first search on ``profile``
        does before it queries: the tenant's profiles, whether the profile's
        schema is deployed for the tenant, the ranking strategies and, for a
        profile that declares one, its query encoder (``encoder`` False for a
        caller that embeds its own queries). Sends no query and encodes
        nothing.

        Raises:
            ValueError: neither the tenant nor the deployment has ``profile``.
            SchemaNotDeployedError: the tenant has not deployed its schema.
            EncoderNotConfiguredError, EncoderUnavailableError: as a search's
                own encoder resolution.
        """
        from cogniverse_core.query.encoders import (
            is_dense_profile,
            profile_query_model,
        )

        with self._profiles_lock:
            profiles = dict(self.profiles)
        profiles.update(self._load_tenant_profiles(tenant_id)[0])
        if profile not in profiles:
            raise ValueError(
                f"Profile '{profile}' not found. Available profiles: {list(profiles)}"
            )
        profile_config = profiles[profile]
        self._deployed_schema(
            profile_config.get("schema_name", profile), profile, tenant_id
        )
        self.ranking_strategies()
        if encoder and (
            is_dense_profile(profile_config) or profile_query_model(profile_config)
        ):
            self._resolve_encoder_for_profile(profile, profile_config, tenant_id)

    def _deployed_schema(self, base_schema_name, profile_name, tenant_id) -> str:
        """The name of ``tenant_id``'s deployed ``base_schema_name``.

        Raises:
            SchemaNotDeployedError: the tenant has not deployed it.
        """
        from cogniverse_core.common.tenant_utils import canonical_tenant_id

        safe_tenant_id = canonical_tenant_id(tenant_id).replace(":", "_")
        schema_name = f"{base_schema_name}_{safe_tenant_id}"
        if not self._tenant_schema_exists(base_schema_name, tenant_id):
            raise SchemaNotDeployedError(
                f"Tenant '{tenant_id}' has no deployed schema '{schema_name}' "
                f"(base schema '{base_schema_name}', profile '{profile_name}'); "
                "deploy it before searching this profile"
            )
        return schema_name

    def _load_tenant_profiles(self, tenant_id):
        """Return a tenant's (profiles, default_profiles, config) for
        per-request resolution. Empty dicts and no config when the tenant or
        config manager is absent."""
        if not tenant_id or self._config_manager is None:
            return {}, {}, None
        from cogniverse_foundation.config.utils import get_config

        cfg = get_config(tenant_id=tenant_id, config_manager=self._config_manager)
        backend_section = cfg.get("backend", {}) or {}
        return (
            dict(backend_section.get("profiles", {}) or {}),
            dict(backend_section.get("default_profiles", {}) or {}),
            cfg,
        )

    @staticmethod
    def _selected_default_profile(tenant_config, default_profiles, modality):
        """The tenant's selected default profile for ``modality``, or None.

        Resolved by ``resolve_default_profile`` over this request's merged
        ``default_profiles`` and the ``active_<modality>_profile`` of the
        tenant config the request already read.
        """
        from cogniverse_foundation.config.utils import resolve_default_profile

        view: Dict[str, Any] = {"backend": {"default_profiles": default_profiles}}
        if tenant_config is not None:
            key = f"active_{modality}_profile"
            view[key] = tenant_config.get(key)
        return resolve_default_profile(view, modality)

    def _profile_inference_url(self, profile_name, profile_config, tenant_id):
        """The sidecar URL the profile's ``inference_services.embedding`` names.

        ``None`` when the profile names no service, or when no config manager
        is available to resolve one. A named service with no configured URL
        raises rather than falling back to whatever the process was last
        configured with: that fallback answers from a different embedding
        space than the one that indexed the profile's documents.
        """
        if self._config_manager is None:
            return None
        from cogniverse_core.query.encoders import _resolve_inference_url
        from cogniverse_foundation.config.utils import get_config

        cfg = get_config(tenant_id=tenant_id, config_manager=self._config_manager)
        return _resolve_inference_url(profile_name, profile_config, cfg)

    def _encoder_endpoint(self, profile_name, profile_config, tenant_id):
        """The endpoint to name in an encoder fault, or None.

        Best-effort: a profile whose named service has no configured URL is
        reported by the configuration error, so a failure to resolve the
        endpoint here must not mask the fault being described.
        """
        try:
            return self._profile_inference_url(profile_name, profile_config, tenant_id)
        except Exception:
            return None

    def _encoder_fault(self, profile_name, profile_config, tenant_id, exc):
        """Classify an encoder failure as a config gap or a service outage.

        ``InferenceServiceUnavailableError`` covers both. It carries ``module``
        only when the service has no configured URL and no in-process backend,
        which is a setting no retry fixes; an unreachable sidecar leaves it
        unset.
        """
        from cogniverse_core.query.encoders import (
            EncoderNotConfiguredError,
            EncoderUnavailableError,
        )

        module = getattr(exc, "module", None)
        if module:
            return EncoderNotConfiguredError(
                f"Profile {profile_name!r} resolves to the "
                f"{getattr(exc, 'service', 'embedding')!r} inference service, "
                f"which has no configured URL and no in-process {module!r} "
                f"backend in this image: {exc}",
                profile=profile_name,
            )
        return EncoderUnavailableError(
            profile=profile_name,
            service=(
                query_encoder_service(profile_config) or getattr(exc, "service", None)
            ),
            endpoint=self._encoder_endpoint(profile_name, profile_config, tenant_id),
            detail=f"{type(exc).__name__}: {exc}",
        )

    def _service_encoder(self, profile_name, service, tenant_id):
        """The text encoder of ``service``, the inference service that embeds
        a field the profile scores besides its own embedding."""
        from cogniverse_core.query.encoders import QueryEncoderFactory
        from cogniverse_foundation.config.utils import get_config

        if self._config_manager is None:
            from cogniverse_core.query.encoders import EncoderNotConfiguredError

            raise EncoderNotConfiguredError(
                f"Profile {profile_name!r} needs a config_manager to resolve "
                f"the {service!r} query encoder, but this backend was built "
                f"without one.",
                profile=profile_name,
            )
        cfg = get_config(tenant_id=tenant_id, config_manager=self._config_manager)
        return QueryEncoderFactory.create_service_encoder(profile_name, service, cfg)

    def _encode_query(
        self,
        encoder,
        query_text,
        service,
        profile_name,
        profile_config,
        tenant_id,
        correlation_id,
    ):
        """Encode the query text with ``encoder`` inside an encode span.

        ``service`` names the inference service of a field encoder, None for
        the profile's query encoder; an outage is reported against it.
        """
        from cogniverse_core.query.encoders import EncoderUnavailableError
        from cogniverse_foundation.telemetry.context import (
            add_embedding_details_to_span,
            encode_span,
        )

        encoder_type = type(encoder).__name__.lower().replace("queryencoder", "")
        with encode_span(
            tenant_id=tenant_id,
            encoder_type=encoder_type,
            query_length=len(query_text),
            query=query_text,
        ) as encode_span_ctx:
            try:
                embeddings = encoder.encode(query_text)
            except encoder_outage_errors() as exc:
                if service is None:
                    raise self._encoder_fault(
                        profile_name, profile_config, tenant_id, exc
                    ) from exc
                raise EncoderUnavailableError(
                    profile=profile_name,
                    service=service,
                    endpoint=getattr(encoder, "inference_service_url", None),
                    detail=f"{type(exc).__name__}: {exc}",
                ) from exc
            add_embedding_details_to_span(encode_span_ctx, embeddings)
        if logger.isEnabledFor(logging.DEBUG):
            logger.debug(
                f"[{correlation_id}] {encoder_type} embeddings shape="
                f"{embeddings.shape} dtype={embeddings.dtype}"
            )
        return embeddings

    def _resolve_encoder_for_profile(self, profile_name, profile_config, tenant_id):
        """Build the query encoder a profile declares so callers that delegate
        encoding to the backend need not thread one. Resolution is
        ``QueryEncoderFactory.create_for_profile``, the path every caller
        that supplies its own encoder also takes.

        Raises:
            EncoderNotConfiguredError: the profile declares no usable encoder
                or an incomplete one.
            EncoderUnavailableError: the encoder is configured but its
                inference service could not be reached.
        """
        from cogniverse_core.query.encoders import (
            EncoderNotConfiguredError,
            EncoderUnavailableError,
            QueryEncoderFactory,
            is_dense_profile,
            profile_query_model,
        )

        try:
            if not is_dense_profile(profile_config):
                if not profile_query_model(profile_config):
                    raise EncoderNotConfiguredError(
                        f"Profile {profile_name!r} declares neither "
                        f"'semantic_model' nor 'embedding_model', so no query "
                        f"encoder can be built. Add one to the profile or pass "
                        f"'query_embeddings'.",
                        profile=profile_name,
                    )
                if self._config_manager is None:
                    raise EncoderNotConfiguredError(
                        f"Profile {profile_name!r} needs a config_manager to "
                        f"resolve its query encoder, but this backend was built "
                        f"without one.",
                        profile=profile_name,
                    )
            cfg = None
            if self._config_manager is not None:
                from cogniverse_foundation.config.utils import get_config

                cfg = get_config(
                    tenant_id=tenant_id, config_manager=self._config_manager
                )
            return QueryEncoderFactory.create_for_profile(
                profile_name, profile_config, cfg
            )
        except (EncoderNotConfiguredError, EncoderUnavailableError):
            raise
        except encoder_outage_errors() as exc:
            raise self._encoder_fault(
                profile_name, profile_config, tenant_id, exc
            ) from exc
        except Exception as exc:
            raise EncoderNotConfiguredError(
                f"Profile {profile_name!r} declares a query encoder that could "
                f"not be built: {type(exc).__name__}: {exc}",
                profile=profile_name,
            ) from exc

    def _search_retried(self, query_dict: Dict[str, Any]) -> List[SearchResult]:
        retry = retry_with_backoff(config=self.retry_config)(self._search_once)
        return retry(query_dict)

    def _search_once(self, query_dict: Dict[str, Any]) -> List[SearchResult]:
        """
        Search for documents using query dict format.

        Args:
            query_dict: Dictionary with keys:
                - query: Text query string (required)
                - type: Content type (e.g., "video") (required)
                - profile: Profile name (optional)
                - strategy: Strategy name (optional)
                - top_k: Number of results (optional, defaults to 10)
                - filters: Optional filters dict
                - query_embeddings: Pre-computed embeddings (optional)
                - nearest_neighbor_approximate: Whether nearest-neighbor
                  retrieval uses the approximate HNSW index (optional,
                  defaults to True)

        Returns:
            List of SearchResult objects

        Profile Resolution Logic:
            1. If profile in query_dict → use it
            2. Else for type 'video' → the tenant's selected default video
               profile (``resolve_default_profile``); none selected → ValueError
            3. Else if only 1 profile for type → auto-select
            4. Else if default_profiles[type] exists → use it
            5. Else → raise ValueError

        Strategy Resolution: Same logic as profile
        """
        correlation_id = str(uuid.uuid4())

        # Extract parameters from query_dict
        query_text = query_dict.get("query")
        query_embeddings = query_dict.get("query_embeddings")
        # The backend is shared across profiles and created once (encoder-less
        # at startup), so callers that delegate encoding pass the per-profile
        # encoder per request rather than relying on a baked-in one.
        request_encoder = query_dict.get("query_encoder") or self.query_encoder
        # Either text or pre-computed embeddings is sufficient. Mem0 in
        # particular hands us a 768-dim embedding with an empty query string
        # during its internal duplicate/context scans; forcing text here
        # triggered a ValueError that Mem0 retried 3× per call, hanging the
        # detailed_report path past the client timeout.
        if not query_text and query_embeddings is None:
            raise ValueError(
                "query_dict must contain 'query' text or 'query_embeddings'"
            )

        content_type = query_dict.get("type")
        if not content_type:
            raise ValueError("query_dict must contain 'type' key (e.g., 'video')")

        top_k = query_dict.get("top_k", 10)
        filters = query_dict.get("filters", {})  # Get filters from query_dict

        # Profile resolution
        with self._profiles_lock:
            profiles_snapshot = dict(self.profiles)
            default_profiles_snapshot = dict(self.default_profiles)
        requested_profile = query_dict.get("profile")

        # The shared backend freezes whichever tenant's profiles created it, so
        # a per-tenant profile (or a backend built config-less at startup) may
        # be absent. Merge the query tenant's profiles per-request — locally,
        # so tenants can't leak profiles into each other's snapshots.
        tenant_config = None
        if self._config_manager is not None:
            tenant_profiles, tenant_defaults, tenant_config = (
                self._load_tenant_profiles(query_dict.get("tenant_id"))
            )
            profiles_snapshot = {**profiles_snapshot, **tenant_profiles}
            default_profiles_snapshot = {
                **default_profiles_snapshot,
                **tenant_defaults,
            }

        if requested_profile:
            # 1. Use explicitly requested profile
            if requested_profile not in profiles_snapshot:
                raise ValueError(
                    f"Requested profile '{requested_profile}' not found. "
                    f"Available profiles: {list(profiles_snapshot.keys())}"
                )
            profile_name = requested_profile
            logger.debug(f"[{correlation_id}] Using requested profile: {profile_name}")
        elif content_type == "video":
            tenant_for_default = query_dict.get("tenant_id")
            profile_name = self._selected_default_profile(
                tenant_config, default_profiles_snapshot, "video"
            )
            if not profile_name:
                raise ValueError(
                    "No profile specified on the request and tenant "
                    f"{tenant_for_default!r} has no configured default video "
                    "profile."
                )
            video_profiles = [
                name
                for name, config in profiles_snapshot.items()
                if config.get("type") == "video"
            ]
            if profile_name not in video_profiles:
                raise ValueError(
                    f"Default profile '{profile_name}' for type 'video' not found "
                    f"in available profiles: {video_profiles}"
                )
            logger.debug(
                f"[{correlation_id}] Using selected default video profile: "
                f"{profile_name}"
            )
        else:
            from cogniverse_foundation.config.utils import select_type_profile

            profile_name = select_type_profile(
                profiles_snapshot, default_profiles_snapshot, content_type
            )
            logger.debug(
                f"[{correlation_id}] Selected profile for type '{content_type}': "
                f"{profile_name}"
            )

        # Get profile config from the same snapshot used above
        profile_config = profiles_snapshot[profile_name]

        # The profile owns the schema, so its declared type — not the caller's
        # routing hint in query_dict["type"] — types every hit.
        declared_type = profile_config.get("type")
        if not declared_type:
            raise ValueError(
                f"Profile '{profile_name}' declares no 'type'; cannot type its hits"
            )
        content_type = declared_type
        filters = _with_profile_filters(profile_name, profile_config, filters)
        requested_result_granularity = query_dict.get("result_granularity")
        result_granularity = resolve_result_granularity(
            profile_config, requested_result_granularity
        )
        fetch_limit = top_k
        if result_granularity == "source":
            source_window = _source_collapse_oversample(profile_config)
            fetch_limit = _source_collapse_fetch_limit(top_k, source_window)
            grouping_rows = source_grouping_rows(top_k, source_window)
        if result_granularity == "source" and self._schema_loader is None:
            raise ValueError(
                f"Profile '{profile_name}' (schema "
                f"{profile_config.get('schema_name', profile_name)!r}) "
                "source granularity requires schema_loader"
            )

        # Determine schema_name from profile (base name)
        base_schema_name = profile_config.get("schema_name", profile_name)
        source_identity_field = None
        source_title_field = None
        source_temporal_field_names: tuple[str, ...] = ()
        if self._schema_loader is not None:
            schema_json = self._schema_loader.load_schema(base_schema_name)
            source_identity_field = _schema_source_identity_field(
                schema_json,
                schema_name=base_schema_name,
                required=False,
            )
            source_title_field = _schema_source_title_field(
                schema_json, schema_name=base_schema_name
            )
            source_temporal_field_names = _schema_temporal_field_names(schema_json)
            if result_granularity == "source":
                source_identity_field = _source_identity_attribute(
                    schema_json, schema_name=base_schema_name
                )

        # Apply tenant scoping - tenant_id is REQUIRED in query_dict
        tenant_id = query_dict.get("tenant_id")
        if not tenant_id:
            raise ValueError(
                "tenant_id is required in query_dict for search operations. "
                f"Profile '{profile_name}' cannot be used without tenant isolation."
            )

        # Canonicalize tenant_id (e.g. "test_tenant" → "test_tenant:test_tenant") so the
        # schema name matches the double-suffix form written by the ingestion/deploy path.
        # Without this, "test_tenant" maps to "..._test_tenant" but the deployed schema
        # is "..._test_tenant_test_tenant".
        schema_name = self._deployed_schema(base_schema_name, profile_name, tenant_id)
        logger.debug(
            f"[{correlation_id}] Applied tenant scoping: {base_schema_name} → {schema_name}"
        )

        cache = self.ranking_strategies()
        available_strategies = cache.get(base_schema_name, {})
        if not available_strategies:
            raise ValueError(
                f"No ranking strategies found for schema '{base_schema_name}'. "
                f"Available schemas: {list(cache.keys())}"
            )

        from cogniverse_foundation.config.utils import rank_profile_for

        strategy_name = rank_profile_for(
            profile_name,
            profile_config,
            available_strategies,
            query_dict.get("strategy"),
        )

        self.schema_name = schema_name

        logger.debug(
            f"[{correlation_id}] Query resolved: type={content_type}, profile={profile_name}, "
            f"schema={schema_name}, strategy={strategy_name}"
        )

        start_time = time.time()
        encode_started = execute_started = None

        try:
            logger.debug(
                f"[{correlation_id}] Search request: query='{query_text}', "
                f"limit={top_k}, fetch_limit={fetch_limit}, profile={profile_name}, "
                f"strategy={strategy_name}"
            )

            # Get ranking strategy config from available_strategies
            rank_config = available_strategies[strategy_name]

            # Check if strategy requires embeddings
            requires_embeddings = rank_config.get(
                "needs_float_embeddings", False
            ) or rank_config.get("needs_binary_embeddings", False)

            # Generate embeddings on-demand if needed and not provided. Each
            # query input takes the encoder of the field it is scored against
            # (query_input_encodings): the profile's query encoder, or the
            # text encoder of the service that embeds that field. Each
            # encoder encodes the query once.
            if requires_embeddings and query_embeddings is None:
                from cogniverse_vespa.query_inputs import query_input_encodings

                encodings = query_input_encodings(profile_config, rank_config)
                input_encoders = {}
                for input_name, encoding in encodings.items():
                    if encoding.service is not None:
                        input_encoders[input_name] = self._service_encoder(
                            profile_name, encoding.service, tenant_id
                        )
                        continue
                    # No caller-supplied encoder: build the one the profile
                    # declares so a search that needs embeddings never runs
                    # without them (dense -> SemanticEmbedder, video -> factory).
                    if request_encoder is None:
                        request_encoder = self._resolve_encoder_for_profile(
                            profile_name, profile_config, tenant_id
                        )
                    if not request_encoder:
                        raise ValueError(
                            f"Strategy '{strategy_name}' needs query embeddings but "
                            f"none were provided and no encoder is available. Pass "
                            f"'query_embeddings' or a 'query_encoder' in query_dict."
                        )
                    input_encoders[input_name] = request_encoder

                logger.debug(
                    f"[{correlation_id}] Generating embeddings on-demand "
                    f"for strategy '{strategy_name}'"
                )
                encode_started = time.perf_counter()
                encoded = {}
                query_embeddings = {}
                for input_name, encoder in input_encoders.items():
                    if id(encoder) not in encoded:
                        encoded[id(encoder)] = self._encode_query(
                            encoder,
                            query_text,
                            encodings[input_name].service,
                            profile_name,
                            profile_config,
                            tenant_id,
                            correlation_id,
                        )
                    query_embeddings[input_name] = encoded[id(encoder)]

            # Build query based on strategy
            # Use tenant-scoped schema_name for Vespa query (schemas are actually deployed per-tenant)
            query_params = self._build_query(
                query_text,
                query_embeddings,
                rank_config,
                strategy_name,
                schema_name,
                fetch_limit,
                filters,
                correlation_id,
                result_granularity=result_granularity,
                source_identity_field=source_identity_field,
                nearest_neighbor_approximate=query_dict.get(
                    "nearest_neighbor_approximate", True
                ),
            )

            def _execute_query(body: Dict[str, Any]):
                nonlocal execute_started
                if execute_started is None:
                    execute_started = time.perf_counter()
                logger.debug(
                    f"[{correlation_id}] Executing query: yql='{body.get('yql')}', "
                    f"ranking={body.get('ranking')}"
                )
                logger.debug(
                    f"[{correlation_id}] Query has embeddings: {'input.query(q)' in body or 'input.query(qt)' in body}"
                )

                def out_of_time() -> SearchTimedOut:
                    return SearchTimedOut(
                        schema=schema_name,
                        ranking=strategy_name,
                        timeout_s=rank_config.get("timeout"),
                        correlation_id=correlation_id,
                    )

                try:
                    response = self._send_query(body)
                except VespaError as exc:
                    if exc.args and vespa_timed_out(exc.args[0]):
                        raise out_of_time() from exc
                    raise
                root = _answer_root(response)
                if vespa_timed_out(root.get("errors"), root.get("coverage")):
                    raise out_of_time()
                return response

            if result_granularity == "source":
                # Vespa groups every match by source; nearestNeighbor still
                # caps the matches at nearest_neighbor_candidates.
                grouped_query_params = dict(query_params, hits=0)
                grouped_query_params["yql"] = (
                    f"{query_params['yql']} | "
                    f"{source_grouping(source_identity_field, top_k, source_window)}"
                )
                grouped_query_params["grouping.globalMaxGroups"] = grouping_rows
                response = _execute_query(grouped_query_params)
                window_results, total_count, segment_counts = (
                    self._process_grouped_results(
                        response,
                        correlation_id,
                        content_type,
                        source_identity_field=source_identity_field,
                        source_title_field=source_title_field,
                    )
                )
                results = _collapse_results_by_source(
                    window_results,
                    top_k=top_k,
                    fetch_limit=fetch_limit,
                    total_count=total_count,
                    temporal_field_names=source_temporal_field_names,
                    source_search_incomplete=bool(
                        rank_config.get("use_nearestneighbor")
                        and len(segment_counts) < top_k
                        and total_count
                        >= nearest_neighbor_candidates(fetch_limit, rank_config)
                    ),
                    segment_counts=segment_counts,
                )
            else:
                response = _execute_query(query_params)

                # Process results
                results = self._process_results(
                    response,
                    correlation_id,
                    content_type,
                    source_identity_field=source_identity_field,
                    source_title_field=source_title_field,
                )

            # Record metrics
            if self.metrics:
                latency_ms = (time.time() - start_time) * 1000
                self.metrics.record_search(True, latency_ms, strategy_name)

            completed = time.perf_counter()
            encode_ms = (
                (execute_started - encode_started) * 1000 if encode_started else 0.0
            )
            logger.info(
                f"[{correlation_id}] Search completed: {len(results)} results "
                f"in {(time.time() - start_time) * 1000:.2f}ms "
                f"profile={profile_name} schema={schema_name} "
                f"strategy={strategy_name} encode_ms={encode_ms:.2f} "
                f"vespa_ms={(completed - execute_started) * 1000:.2f} "
                f"query={query_text!r}"
            )

            results.ranking_strategy = strategy_name
            return results

        except Exception as e:
            # Record failure metrics
            if self.metrics:
                latency_ms = (time.time() - start_time) * 1000
                self.metrics.record_search(
                    False, latency_ms, strategy_name or "default", e
                )

            logger.error(f"[{correlation_id}] Search failed: {e}")
            raise

    def _build_filter_conditions(self, filters: Dict[str, Any]) -> str:
        """Build Vespa YQL filter conditions from filters dict.

        Args:
            filters: Dict of field_name -> value pairs

        Returns:
            Filter string like 'user_id contains "test" AND agent_id contains "agent1"'
            Empty string if no filters
        """
        if not filters:
            return ""

        conditions = []
        for field_name, value in filters.items():
            if value is None:
                # None means "no filter on this field", not a match on the
                # literal string "None".
                continue
            _validate_filter_field_name(field_name)
            value = _coerce_numpy_scalar(value)
            if isinstance(value, dict):
                # Range filter, e.g. {"gte": 100, "lte": 200} ->
                # 'field >= 100 AND field <= 200'. Numeric range values must
                # be finite numbers; reject NaN/Inf to avoid malformed YQL
                # (Vespa rejects ``field >= nan``). String range values are
                # quoted so they survive the parser.
                for key, sql_op in (
                    ("gte", ">="),
                    ("gt", ">"),
                    ("lte", "<="),
                    ("lt", "<"),
                ):
                    if key not in value:
                        continue
                    bound = value[key]
                    conditions.append(
                        f"{field_name} {sql_op} {_yql_scalar(bound, field_name)}"
                    )
            elif isinstance(value, bool):
                # Boolean values (checked before int — bool is an int subclass)
                conditions.append(f"{field_name} = {str(value).lower()}")
            elif isinstance(value, str):
                # String attributes use 'contains' for matching
                # This works for string attributes in Vespa
                conditions.append(f"{field_name} contains {yql_quote(value)}")
            elif isinstance(value, (int, float)):
                # Numeric values use equality
                conditions.append(f"{field_name} = {_yql_scalar(value, field_name)}")
            else:
                # For other types, convert to string and use contains
                conditions.append(f"{field_name} contains {yql_quote(str(value))}")

        return " AND ".join(conditions)

    def _build_query(
        self,
        query_text: str,
        query_embeddings: Optional[Union[np.ndarray, Dict[str, np.ndarray]]],
        rank_config: Dict[str, Any],
        ranking_profile: str,
        schema_name: str,
        limit: int,
        filters: Dict[str, Any],
        correlation_id: str,
        result_granularity: str = "segment",
        source_identity_field: Optional[str] = None,
        nearest_neighbor_approximate: bool = True,
    ) -> Dict[str, Any]:
        """Build Vespa query based on ranking strategy - NO HARDCODING!"""
        if not isinstance(nearest_neighbor_approximate, bool):
            raise ValueError("nearest_neighbor_approximate must be a bool")
        if result_granularity not in ALLOWED_RESULT_GRANULARITIES:
            raise ValueError(
                "result_granularity must be one of "
                f"{ALLOWED_RESULT_GRANULARITIES}, got {result_granularity!r}"
            )
        if result_granularity == "source" and not source_identity_field:
            raise ValueError(
                f"Schema {schema_name!r} declares no document_mapping.id — "
                "source granularity requires a source identity field"
            )

        # Log schema name being used
        logger.debug(
            f"[{correlation_id}] Building query with schema_name='{schema_name}'"
        )
        logger.debug(f"[{correlation_id}] Ranking profile: '{ranking_profile}'")

        # Initialize query params. The default query profile caps hits at
        # 400, so raise the native limits per request to honor any top_k.
        query_params = {
            "hits": limit,
            "maxHits": limit,
            "maxOffset": limit,
            "ranking": ranking_profile,
        }

        # Per-strategy request timeout (seconds). Without it a hung Vespa query
        # runs unbounded and the connection pool (bounded) drains, stalling
        # every concurrent search. Loaded from the strategy config but was
        # never forwarded before.
        strategy_timeout = rank_config.get("timeout")
        if strategy_timeout:
            query_params["timeout"] = f"{float(strategy_timeout)}s"

        # Build filter conditions
        filter_conditions = self._build_filter_conditions(filters)
        if filter_conditions:
            logger.debug(f"[{correlation_id}] Applying filters: {filter_conditions}")

        # Build YQL based on strategy configuration
        embedding_first = bool(
            rank_config.get("first_phase_embedding_field")
        ) and not rank_config.get("text_candidates_only")
        if rank_config.get("use_nearestneighbor"):
            # Use nearestNeighbor for visual search
            nn_field = rank_config.get("nearestneighbor_field", "embedding")
            nn_tensor = rank_config.get("nearestneighbor_tensor", "qt")
            nearest_neighbor = yql_nearest_neighbor(
                nn_field,
                nn_tensor,
                nearest_neighbor_candidates(limit, rank_config),
                approximate=nearest_neighbor_approximate,
            )

            if rank_config.get("needs_text_query") and query_text:
                # Hybrid search with nearestNeighbor: the nearest neighbours
                # and every text match are candidates. The query terms are
                # OR'ed: weakAnd would skip documents below its running
                # threshold and leave their text features unset, even for the
                # documents nearestNeighbor retrieves.
                base_where = (
                    f'({{grammar: "any"}}userInput(@userQuery)) OR ({nearest_neighbor})'
                )
                if filter_conditions:
                    query_params["yql"] = (
                        f"select * from {schema_name} where ({base_where}) AND {filter_conditions}"
                    )
                else:
                    query_params["yql"] = (
                        f"select * from {schema_name} where {base_where}"
                    )
                query_params["userQuery"] = query_text
            else:
                # Pure semantic/visual search with nearestNeighbor
                base_where = nearest_neighbor
                if filter_conditions:
                    query_params["yql"] = (
                        f"select * from {schema_name} where {base_where} AND {filter_conditions}"
                    )
                else:
                    query_params["yql"] = (
                        f"select * from {schema_name} where {base_where}"
                    )
        elif rank_config.get("needs_text_query") and (
            query_text or not embedding_first
        ):
            # Text search, or hybrid search without nearestNeighbor. A hybrid
            # whose first phase scores every document by its embedding matches
            # every document and uses the text only to rank; without text it
            # takes the embedding-only branch below. The ranking terms are
            # OR'ed: weakAnd would skip documents below its running threshold
            # and leave their text features unset. A hybrid that ranks text
            # matches only matches the text, whatever its first phase scores.
            base_where = (
                'rank(true, {grammar: "any"}userInput(@userQuery))'
                if embedding_first
                else "userInput(@userQuery)"
            )
            if filter_conditions:
                query_params["yql"] = (
                    f"select * from {schema_name} where {base_where} AND {filter_conditions}"
                )
            else:
                query_params["yql"] = f"select * from {schema_name} where {base_where}"
            query_params["userQuery"] = query_text
        else:
            # Regular ranking without nearestNeighbor (patch-based models)
            if filter_conditions:
                query_params["yql"] = (
                    f"select * from {schema_name} where {filter_conditions}"
                )
            else:
                query_params["yql"] = f"select * from {schema_name} where true"

        if query_embeddings is not None:
            inputs_needed = rank_config.get("inputs", {})

            logger.debug(
                f"[{correlation_id}] Strategy '{ranking_profile}' needs inputs: {list(inputs_needed.keys())}"
            )

            for input_name, input_type in inputs_needed.items():
                # The input names are like 'qt', 'qtb', etc. We need to construct the full Vespa query parameter name
                vespa_param_name = f"input.query({input_name})"
                # Embeddings encoded per input bind to their own input; a
                # caller's single array binds to every input.
                input_embeddings = (
                    query_embeddings[input_name]
                    if isinstance(query_embeddings, dict)
                    else query_embeddings
                )

                if input_name in ("qt", "acoustic_query") and "float" in input_type:
                    logger.debug(
                        f"[{correlation_id}] Adding float embeddings for {vespa_param_name}"
                    )
                    query_params[vespa_param_name] = _format_query_vector_param(
                        input_embeddings, input_type
                    )

                elif input_name == "qtb" and "int8" in input_type:
                    logger.debug(
                        f"[{correlation_id}] Adding binary embeddings for {vespa_param_name}"
                    )
                    binary_embeddings = self._generate_binary_embeddings(
                        input_embeddings
                    )
                    logger.debug(
                        f"[{correlation_id}] Binary embeddings shape: {binary_embeddings.shape}, dtype: {binary_embeddings.dtype}"
                    )
                    query_params[vespa_param_name] = _format_query_vector_param(
                        binary_embeddings, input_type
                    )

                elif input_name == "q":
                    logger.debug(
                        f"[{correlation_id}] Adding generic embeddings for {vespa_param_name}"
                    )
                    emb = input_embeddings
                    if emb.ndim == 2 and emb.shape[0] == 1:
                        emb = emb[0]
                    query_params[vespa_param_name] = emb.tolist()

                else:
                    # Unknown input name - this shouldn't happen with proper configuration
                    logger.warning(
                        f"[{correlation_id}] Unknown input name '{input_name}' with type '{input_type}' "
                        f"in ranking strategy '{ranking_profile}'. This input will be skipped. "
                        f"Known input names: 'qt'/'acoustic_query' (float), "
                        f"'qtb' (binary), 'q' (generic)."
                    )

        query_params["model.restrict"] = schema_name
        logger.debug(
            f"[{correlation_id}] Set model.restrict='{query_params['model.restrict']}'"
        )

        logger.debug(
            f"[{correlation_id}] Query params keys: {list(query_params.keys())}"
        )
        if "input.query(qt)" in query_params:
            qt_value = query_params["input.query(qt)"]
            logger.debug(
                f"[{correlation_id}] input.query(qt) type: {type(qt_value)}, is list: {isinstance(qt_value, list)}"
            )
            if isinstance(qt_value, list):
                logger.debug(
                    f"[{correlation_id}] input.query(qt) length: {len(qt_value)}, first 5 values: {qt_value[:5] if qt_value else 'empty'}..."
                )
        if "input.query(qtb)" in query_params:
            qtb_value = query_params["input.query(qtb)"]
            logger.debug(
                f"[{correlation_id}] input.query(qtb) type: {type(qtb_value)}, is list: {isinstance(qtb_value, list)}"
            )
            if isinstance(qtb_value, list):
                logger.debug(
                    f"[{correlation_id}] input.query(qtb) length: {len(qtb_value)}, first 5 values: {qtb_value[:5] if qtb_value else 'empty'}..."
                )

        return query_params

    def _result_to_document(
        self,
        result: Dict[str, Any],
        content_type: str,
        source_identity_field: Optional[str] = None,
        source_title_field: Optional[str] = None,
    ) -> Document:
        """Convert Vespa result to Document object.

        Stamps ``source_id`` from the schema's identity field and, when the
        hit carries one, ``source_title`` from its title field.
        """
        if not isinstance(result, Mapping):
            raise ValueError("Vespa hit must be a mapping")
        raw_id = result.get("id")
        if not isinstance(raw_id, str) or not raw_id:
            raise ValueError("Vespa hit is missing a non-empty id")
        fields = result.get("fields", {})
        if not isinstance(fields, Mapping):
            raise ValueError("Vespa hit fields must be a mapping")

        doc_id = raw_id.split("::")[-1]

        try:
            document_content_type = _SEARCH_CONTENT_TYPES[content_type]
        except KeyError as exc:
            raise ValueError(
                f"Unsupported search content type: {content_type!r}"
            ) from exc

        document = Document(
            id=doc_id,
            content_type=document_content_type,
            status=ProcessingStatus.COMPLETED,
        )

        for text_field_name in ["text", "transcription", "text_content", "content"]:
            if text_field_name in fields and fields[text_field_name]:
                document.text_content = fields[text_field_name]
                break

        for key, value in fields.items():
            if value is not None and key not in _RANK_FEATURE_FIELDS:
                document.add_metadata(key, value)

        source_id = None
        if source_identity_field:
            source_id = fields.get(source_identity_field)
        if source_id is None:
            source_id = doc_id
        document.add_metadata("source_id", source_id)
        if source_title_field:
            source_title = fields.get(source_title_field)
            if isinstance(source_title, str) and source_title.strip():
                document.add_metadata("source_title", source_title)

        return document

    def _process_results(
        self,
        response: Any,
        correlation_id: str,
        content_type: str,
        source_identity_field: Optional[str] = None,
        source_title_field: Optional[str] = None,
    ) -> SearchResultBatch:
        """Process a segment-granularity Vespa response into SearchResults.

        Raises:
            VespaError: If the response is missing, carries ``root.errors``, or
                reports degraded coverage. Vespa
                reports soft timeouts and container errors as HTTP 200 with
                an errors list and partial/empty children — consuming hits
                without this check turns a degraded backend into "no
                results" recorded as success.
        """
        if response is None:
            raise VespaError(
                f"[{correlation_id}] Vespa response is missing a hits collection"
            )

        try:
            leaf_hits = response.hits
        except AttributeError as exc:
            raise VespaError(
                f"[{correlation_id}] Vespa response is missing a hits collection"
            ) from exc
        root = self._healthy_response_root(response, correlation_id)

        results = []
        logger.debug(f"[{correlation_id}] Processing {len(leaf_hits)} hits from Vespa")
        for hit in leaf_hits:
            results.append(
                self._hit_to_result(
                    hit, content_type, source_identity_field, source_title_field
                )
            )

        total_count = None
        root_fields = root.get("fields", {})
        if isinstance(root_fields, Mapping):
            raw_total_count = root_fields.get("totalCount")
            if isinstance(raw_total_count, (int, float)) and not isinstance(
                raw_total_count, bool
            ):
                total_count = int(raw_total_count)

        collapsed_documents = 0
        if total_count is not None:
            collapsed_documents = max(total_count - len(results), 0)

        return SearchResultBatch(
            results,
            result_granularity="segment",
            num_collapsed_documents=collapsed_documents,
            total_count=total_count,
        )

    def _process_grouped_results(
        self,
        response: Any,
        correlation_id: str,
        content_type: str,
        *,
        source_identity_field: str,
        source_title_field: Optional[str] = None,
    ) -> tuple[List[SearchResult], int, Dict[str, int]]:
        """Flatten a source-grouped response into segments, its totalCount and
        each source's matched-segment count.

        Sources come in best-segment order and each source's segments in score
        order; equal scores order by source id and document id.

        Raises:
            VespaError: If the response is unhealthy or its grouping is
                missing or inconsistent with the matched segment count.
        """
        if response is None:
            raise VespaError(f"[{correlation_id}] Vespa response is missing")
        root = self._healthy_response_root(response, correlation_id)
        total_count, groups = source_group_hits(
            root, source_identity_field, correlation_id
        )

        sources: List[List[SearchResult]] = []
        segment_counts: Dict[str, int] = {}
        for hits, count in groups:
            segments = [
                self._hit_to_result(
                    hit, content_type, source_identity_field, source_title_field
                )
                for hit in hits
            ]
            segments.sort(key=lambda result: (-result.score, result.document.id))
            segment_counts[_result_source_key(segments[0])] = count
            sources.append(segments)
        sources.sort(
            key=lambda segments: (-segments[0].score, _result_source_key(segments[0]))
        )
        return (
            [segment for segments in sources for segment in segments],
            total_count,
            segment_counts,
        )

    def _hit_to_result(
        self,
        hit: Any,
        content_type: str,
        source_identity_field: Optional[str],
        source_title_field: Optional[str] = None,
    ) -> SearchResult:
        doc = self._result_to_document(
            hit,
            content_type,
            source_identity_field=source_identity_field,
            source_title_field=source_title_field,
        )
        try:
            score = hit["relevance"]
        except KeyError as exc:
            raise ValueError("Vespa hit is missing relevance") from exc
        highlights = hit.get("summaryfeatures", {})
        fields = hit.get("fields") or {}
        features = {
            name: value
            for source in _RANK_FEATURE_FIELDS
            for name, value in (fields.get(source) or {}).items()
        }
        reported = [name for name in SIMILARITY_FEATURES if name in features]
        if len(reported) > 1:
            raise ValueError(f"Vespa hit reports several similarities: {reported}")
        measure = reported[0] if reported else None
        return SearchResult(
            doc,
            score,
            highlights,
            similarity=features[measure] if measure else None,
            similarity_measure=measure,
        )

    @staticmethod
    def _healthy_response_root(response: Any, correlation_id: str) -> Mapping:
        """Return the response root, raising when Vespa reports it unhealthy."""
        try:
            body = response.get_json()
        except AttributeError as exc:
            raise VespaError(
                f"[{correlation_id}] Vespa response is missing get_json"
            ) from exc
        if not isinstance(body, Mapping):
            raise VespaError(f"[{correlation_id}] Vespa response body is malformed")
        root = body.get("root")
        if not isinstance(root, Mapping):
            raise VespaError(f"[{correlation_id}] Vespa response root is malformed")
        errors = root.get("errors", [])
        if errors:
            raise VespaError(
                f"[{correlation_id}] Vespa query returned errors: {errors}"
            )
        coverage = root.get("coverage", {})
        if not isinstance(coverage, Mapping):
            raise VespaError(f"[{correlation_id}] Vespa query coverage is malformed")
        if coverage.get("degraded"):
            raise VespaError(
                f"[{correlation_id}] Vespa query coverage degraded: {coverage!r}"
            )
        return root

    def _extract_metadata(
        self, fields: Dict[str, Any], source_identity_field: Optional[str] = None
    ) -> Dict[str, Any]:
        """Extract metadata from document fields"""
        metadata = {}

        # Standard metadata fields
        source_identity = None
        if source_identity_field:
            source_identity = fields.get(source_identity_field)
        if source_identity is None:
            source_identity = fields.get("source_id")
        if source_identity is not None:
            metadata["source_id"] = source_identity
        for key in [
            "video_id",
            "start_time",
            "end_time",
            "frame_number",
            "description",
            "transcription",
        ]:
            if key in fields:
                metadata[key] = fields[key]

        # Handle temporal info
        if "start_time" in fields and "end_time" in fields:
            metadata["duration"] = fields["end_time"] - fields["start_time"]

        return metadata

    def get_metrics(self) -> Dict[str, Any]:
        """Get comprehensive metrics"""
        metrics = {"search_metrics": {}, "encoder_metrics": {}, "pool_metrics": {}}

        # Search metrics
        if self.metrics:
            metrics["search_metrics"] = {
                "total_searches": self.metrics.total_searches,
                "failed_searches": self.metrics.failed_searches,
                "success_rate": self.metrics.success_rate,
                "avg_latency_ms": self.metrics.avg_latency_ms,
                "p95_latency_ms": self.metrics.p95_latency_ms,
                "strategy_usage": dict(self.metrics.strategy_usage),
                "error_types": dict(self.metrics.error_types),
            }

        # Connection pool metrics
        if self.pool:
            with self.pool._lock:
                metrics["pool_metrics"] = {
                    "total_connections": len(self.pool._connections),
                    "available_connections": len(self.pool._available),
                    "healthy_connections": sum(
                        1 for c in self.pool._connections if c.is_healthy
                    ),
                }

        return metrics

    def health_check(self) -> Dict[str, Any]:
        """Perform comprehensive health check"""
        health = {
            "status": "healthy",
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "schema": self.schema_name,
            "components": {},
        }

        # Check Vespa connectivity
        try:
            if self.pool:
                with self.pool.get_connection() as conn:
                    healthy = conn.health_check()
            else:
                response = self.vespa.query(
                    yql="select * from sources * where true limit 1"
                )
                healthy = _query_health_error(response) is None
            if not healthy:
                raise RuntimeError("health probe returned false")
            health["components"]["vespa"] = "healthy"
        except Exception as e:
            health["status"] = "degraded"
            health["components"]["vespa"] = f"unhealthy: {e}"

        # Add metrics
        health["metrics"] = self.get_metrics()

        return health

    def get_document(
        self,
        document_id: str,
        *,
        schema_name: str,
        namespace: str,
    ) -> Optional[Document]:
        """
        Retrieve a specific document by ID (uses batch method).

        Args:
            document_id: Document ID to retrieve
            schema_name: Vespa schema to read from — pass it explicitly; this
                backend is shared across tenants (see batch_get_documents).
            namespace: Document v1 namespace used when the document was written.

        Returns:
            Document if found, None otherwise
        """
        # Use batch method for consistency and optimization
        results = self.batch_get_documents(
            [document_id], schema_name=schema_name, namespace=namespace
        )
        return results[0] if results else None

    def iter_documents(
        self,
        schema: Optional[str] = None,
        fields: Optional[Sequence[str]] = None,
        filters: Optional[Dict[str, Any]] = None,
        max_documents: Optional[int] = None,
    ) -> Iterator[Dict[str, Any]]:
        """
        Yield the documents of a schema one at a time, in visit order.

        The schema is visited in pages of ``VISIT_PAGE_DOCUMENTS`` documents
        and each page is parsed as it streams in, so the reader holds the
        document being parsed and the one last yielded, however many
        documents Vespa puts in a page.

        Args:
            schema: Schema to read; defaults to the backend schema
            fields: The only fields to read; every field when None
            filters: Field equality filters, e.g. {'video_id': 'xyz'}
            max_documents: Most documents to yield

        Yields:
            One dict per document: its ``id`` and its fields

        Raises:
            RuntimeError: A page could not be read in full
        """
        target_schema = schema or self.schema_name
        # Each filter value is escaped via _yql_scalar (yql_quote for strings,
        # a finite-checked literal for numbers), so a value with an embedded
        # quote can't break the selection expression or inject into it.
        params = {
            "selection": " and ".join(
                f"{target_schema}.{key} == {_yql_scalar(value, key)}"
                for key, value in filters.items()
            )
            if filters
            else "true"
        }
        if fields:
            params["fieldSet"] = f"{target_schema}:{','.join(fields)}"
        yield from self._visit_documents(target_schema, params, max_documents)

    def iter_document_ids(self, schema: str, id_prefix: str) -> Iterator[str]:
        """Yield the id of every document of ``schema`` whose id is
        ``id_prefix`` or starts with ``id_prefix`` and an underscore: the
        documents one ingested item is stored as.

        Raises:
            RuntimeError: A page could not be read in full
        """
        if not id_prefix:
            raise ValueError("iter_document_ids requires a non-empty id_prefix")
        pattern = f"^{re.escape(id_prefix)}(_|$)"
        params = {
            "selection": f"id.specific =~ {yql_quote(pattern)}",
            "fieldSet": "[id]",
            "concurrency": _LISTING_VISIT_CONCURRENCY,
        }
        for document in self._visit_documents(schema, params, None):
            yield document["id"].rsplit("::", 1)[-1]

    def iter_documents_matching(
        self,
        schema: str,
        field_name: str,
        pattern: str,
        fields: Sequence[str],
        namespace: str,
    ) -> Iterator[Dict[str, Any]]:
        """Yield the id and ``fields`` of every document of ``schema`` in
        ``namespace`` whose string field ``field_name`` holds a match of the
        regular expression ``pattern``.

        Raises:
            RuntimeError: A page could not be read in full
        """
        if not _FIELD_NAME.fullmatch(field_name):
            raise ValueError(f"{field_name!r} is not a document field name")
        params = {
            "selection": f"{schema}.{field_name} =~ {yql_quote(pattern)}",
            "fieldSet": f"{schema}:{','.join(fields)}",
            "concurrency": _LISTING_VISIT_CONCURRENCY,
        }
        yield from self._visit_documents(schema, params, None, namespace=namespace)

    def _visit_documents(
        self,
        target_schema: str,
        params: Dict[str, Any],
        max_documents: Optional[int],
        namespace: str = "content",
    ) -> Iterator[Dict[str, Any]]:
        """Page through a Document v1 visit of ``target_schema`` in
        ``namespace``."""
        visit_url = (
            f"{self.backend_url}:{self.backend_port}"
            f"/document/v1/{namespace}/{target_schema}/docid"
        )
        remaining = max_documents
        continuation = None
        while remaining is None or remaining > 0:
            page = {
                **params,
                "wantedDocumentCount": min(
                    VISIT_PAGE_DOCUMENTS, remaining or VISIT_PAGE_DOCUMENTS
                ),
            }
            if continuation:
                page["continuation"] = continuation
            tokens: List[str] = []
            for document in _visit_page(visit_url, page, tokens):
                yield document
                if remaining is not None:
                    remaining -= 1
                    if remaining == 0:
                        return
            if not tokens:
                return
            continuation = tokens[0]

    def export_embeddings(
        self,
        schema: Optional[str] = None,
        max_documents: Optional[int] = None,
        filters: Optional[Dict[str, Any]] = None,
        include_embeddings: bool = True,
    ) -> List[Dict[str, Any]]:
        """
        Read the documents of a schema with their stored fields.

        Args:
            schema: Schema to export from; defaults to the backend schema
            max_documents: Maximum number of documents to export
            filters: Optional filters (e.g., {'source_id': 'xyz'})
            include_embeddings: Whether tensor fields are returned

        Returns:
            One dict per document: its ``id`` and its fields
        """
        documents = self.iter_documents(
            schema=schema, filters=filters, max_documents=max_documents
        )
        if include_embeddings:
            return list(documents)
        return [
            {name: value for name, value in document.items() if not _is_tensor(value)}
            for document in documents
        ]

    def close(self):
        """Release the connection pool and refuse further searches."""
        self._closed = True
        if self.pool:
            self.pool.close()

        logger.info("VespaSearchBackend closed")

    def get_embedding_requirements(self, schema_name: str) -> Dict[str, Any]:
        """
        Get embedding requirements for a specific schema.

        This method allows the backend to specify what types of embeddings
        it needs for ingestion, based on its internal schema configuration
        (e.g., rank-profiles in Vespa).

        Args:
            schema_name: Name of schema to get requirements for (base name, not tenant-scoped)

        Returns:
            Dict containing:
                - needs_float: bool - whether float embeddings are needed
                - needs_binary: bool - whether binary embeddings are needed
                - float_field: str - name of float embedding field
                - binary_field: str - name of binary embedding field

        Note:
            This is backend-specific metadata that should NOT be exposed
            to application code. Only used internally by ingestion pipeline.
        """
        cache = self.ranking_strategies()
        schema_strategies = cache.get(schema_name, {})

        if not schema_strategies:
            raise ValueError(
                f"No ranking strategies found for schema '{schema_name}'. "
                f"Available schemas: {list(cache.keys())}"
            )

        # Analyze what embeddings are needed across all strategies
        needs_float = False
        needs_binary = False
        float_fields = set()
        binary_fields = set()

        for strategy_name, strategy_info in schema_strategies.items():
            if strategy_info.get("needs_float_embeddings", False):
                needs_float = True
                field = strategy_info.get("embedding_field", "")
                if field and "binary" not in field:
                    float_fields.add(field)

            if strategy_info.get("needs_binary_embeddings", False):
                needs_binary = True
                field = strategy_info.get("embedding_field", "")
                if field and "binary" in field:
                    binary_fields.add(field)

        return {
            "needs_float": needs_float,
            "needs_binary": needs_binary,
            "float_field": next(iter(float_fields), "embedding"),
            "binary_field": next(iter(binary_fields), "embedding_binary"),
        }

    def ranking_strategies(self) -> Dict[str, Dict[str, Any]]:
        """Every schema's ranking strategies, extracted once per process.

        An empty extraction, which a schema loader without a schemas folder
        gives, is not held: another backend's loader may have one.
        """
        global _RANKING_STRATEGIES_CACHE
        with _CACHE_LOCK:
            if _RANKING_STRATEGIES_CACHE is None:
                _RANKING_STRATEGIES_CACHE = self._load_ranking_strategies() or None
            return _RANKING_STRATEGIES_CACHE or {}

    def _load_ranking_strategies(self) -> Dict[str, Dict[str, Any]]:
        """
        Load ranking strategies from Vespa schema files using injected schema_loader.

        This is an internal method that extracts ranking profile configurations
        from schema JSON files in the schemas directory.

        Returns:
            Dict mapping schema names to their ranking strategies (serialized to dicts)
        """
        from cogniverse_vespa.ranking_strategy_extractor import (
            extract_all_ranking_strategies,
        )

        # Use schema_loader to get schemas directory
        if self._schema_loader is None:
            raise ValueError("schema_loader is required for loading ranking strategies")

        # Get schemas directory from schema_loader
        from cogniverse_core.schemas.filesystem_loader import FilesystemSchemaLoader

        if not isinstance(self._schema_loader, FilesystemSchemaLoader):
            logger.error(f"Unsupported schema_loader type: {type(self._schema_loader)}")
            return {}

        schemas_dir = self._schema_loader.base_path

        if not schemas_dir.exists():
            logger.error(f"Schemas directory not found: {schemas_dir}")
            return {}

        logger.info(f"Loading ranking strategies from schemas directory: {schemas_dir}")

        try:
            # Extract strategies (returns Dict[str, Dict[str, RankingStrategyInfo]])
            strategies_raw = extract_all_ranking_strategies(schemas_dir)

            # Convert RankingStrategyInfo dataclasses to dicts for easier access
            strategies = {}
            for schema_name, schema_strategies in strategies_raw.items():
                strategies[schema_name] = {}
                for strategy_name, strategy_info in schema_strategies.items():
                    # Convert dataclass to dict
                    strategies[schema_name][strategy_name] = {
                        "name": strategy_info.name,
                        "strategy_type": strategy_info.strategy_type.value,
                        "needs_float_embeddings": strategy_info.needs_float_embeddings,
                        "needs_binary_embeddings": strategy_info.needs_binary_embeddings,
                        "needs_text_query": strategy_info.needs_text_query,
                        "use_nearestneighbor": strategy_info.use_nearestneighbor,
                        "nearestneighbor_field": strategy_info.nearestneighbor_field,
                        "nearestneighbor_tensor": strategy_info.nearestneighbor_tensor,
                        "first_phase_embedding_field": (
                            strategy_info.first_phase_embedding_field
                        ),
                        "text_candidates_only": strategy_info.text_candidates_only,
                        "rerank_count": strategy_info.rerank_count,
                        "embedding_field": strategy_info.embedding_field,
                        "query_tensor_name": strategy_info.query_tensor_name,
                        "timeout": strategy_info.timeout,
                        "description": strategy_info.description,
                        "inputs": strategy_info.inputs,
                        "input_fields": strategy_info.input_fields,
                        "query_tensors_needed": strategy_info.query_tensors_needed,
                        "schema_name": strategy_info.schema_name,
                    }

            logger.info(f"Loaded ranking strategies for {len(strategies)} schemas")
            return strategies
        except Exception as e:
            logger.error(f"Failed to load ranking strategies: {e}")
            raise


# Factory function for creating search backend
def create_vespa_search_backend(
    schema_name: str,
    backend_url: str = "http://localhost:8080",
    *,
    is_schema_deployed: Callable[[str, str], bool],
    **kwargs,
) -> VespaSearchBackend:
    """
    Create a production-ready Vespa search backend

    Args:
        schema_name: Vespa schema name
        backend_url: Backend URL
        is_schema_deployed: (tenant id, base schema name) to deployed
        **kwargs: Additional configuration

    Returns:
        VespaSearchBackend instance
    """
    return VespaSearchBackend(
        backend_url=backend_url,
        schema_name=schema_name,
        is_schema_deployed=is_schema_deployed,
        **kwargs,
    )
