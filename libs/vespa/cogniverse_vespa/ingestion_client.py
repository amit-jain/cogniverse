#!/usr/bin/env python3
"""
Vespa Client using official pyvespa library with format conversion.

This module implements the Vespa backend client using the official pyvespa
library. It handles Vespa-specific requirements:

1. Hex encoding for bfloat16 tensors
2. Binary encoding for int8 tensors
3. Multi-vector document structure
4. Namespace and schema management

The client uses VespaEmbeddingProcessor internally to handle format
conversions, keeping the backend-specific logic encapsulated.
"""

import logging
import math
import re
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from cogniverse_core.common.utils.retry import RetryConfig, retry_with_backoff
from cogniverse_sdk.document import Document, DocumentFieldMapping
from cogniverse_vespa._vespa_factory import make_vespa_app

from .embedding_processor import VespaEmbeddingProcessor, schema_is_single_vector
from .strategy_aware_processor import StrategyAwareProcessor

# A dense 1-d int8 tensor field: sign bits (one eighth of the vector's width)
# or a model's own 8-bit values (the vector's full width).
_INT8_VECTOR_TYPE = re.compile(r"tensor<int8>\(\w+\[(\d+)\]\)")

_NAMESPACE_BY_BASE_SCHEMA = {
    "agent_memories": "memory_content",
    "knowledge_graph": "graph_content",
    "config_metadata": "metadata",
    "tenant_metadata": "metadata",
    "organization_metadata": "metadata",
}


def document_namespace(schema_name: str) -> str:
    """Resolve the Document v1 namespace a Vespa schema's documents live in.

    Tenant-scoped physical schemas append ``_<org>_<tenant>`` to the base
    schema name, so a base matches only as the whole name or as a
    ``<base>_``-anchored prefix, never as a bare substring.
    """
    for base, namespace in _NAMESPACE_BY_BASE_SCHEMA.items():
        if schema_name == base or schema_name.startswith(base + "_"):
            return namespace
    return "content"


def _http_status_of(exc: BaseException) -> Optional[int]:
    """Extract an HTTP status from pyvespa's wrapped client exceptions."""
    node: Optional[BaseException] = exc
    for _ in range(5):
        if node is None:
            return None
        status = getattr(getattr(node, "response", None), "status_code", None)
        if isinstance(status, int):
            return status
        status = getattr(node, "status_code", None)
        if isinstance(status, int):
            return status
        match = re.match(r"HTTP (\d{3})\b", str(node))
        if match:
            return int(match.group(1))
        node = node.__cause__ or node.__context__
    return None


def _native_epoch(value):
    """Coerce a numpy or numeric-string epoch to a native number.

    np.int64 is not an int subclass, so the isinstance timestamp gates missed
    numpy values and stamped now() instead of the supplied epoch; a stringified
    epoch (a common JSON / mem0 shape) missed them the same way. A non-numeric
    string is returned unchanged so it falls through to the now() default, and
    the s/ms magnitude validators still reject an out-of-band parsed value.
    """
    import numpy as np

    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, str):
        s = value.strip()
        try:
            return int(s)
        except ValueError:
            try:
                return float(s)
            except ValueError:
                return value
    return value


# Unix-epoch ms / s magnitude bands for sanity-checking caller stamps.
# Anything outside [1970-01-01, 2100-01-01] is almost certainly a unit
# confusion (seconds passed as ms, or vice versa) — reject loudly rather
# than write a 1970 document to the index.
_MIN_MS_EPOCH = 0
_MAX_MS_EPOCH = 4_102_444_800_000  # 2100-01-01 UTC in ms
# Below this a value cannot be a real ms epoch (1973-03) — but it IS exactly
# where a modern seconds epoch lands, so treat it as unit confusion.
_MIN_PLAUSIBLE_MS_EPOCH = 100_000_000_000
_MIN_S_EPOCH = 0
_MAX_S_EPOCH = 4_102_444_800  # 2100-01-01 UTC in s


def _validate_ms_timestamp(ts: float, field: str) -> None:
    if math.isnan(ts) or math.isinf(ts):
        raise ValueError(f"{field}={ts!r} is not a finite timestamp.")
    if ts < _MIN_MS_EPOCH or ts > _MAX_MS_EPOCH:
        raise ValueError(
            f"{field}={ts!r} is outside [0, year-2100] in milliseconds. "
            "Did you pass microseconds or nanoseconds? Vespa stores this "
            "field in ms."
        )
    if 0 < ts < _MIN_PLAUSIBLE_MS_EPOCH:
        raise ValueError(
            f"{field}={ts!r} is in the seconds range for any modern date "
            "(it would land in 1970-1973 as ms). Vespa stores this field in "
            "MILLISECONDS — multiply a seconds epoch by 1000."
        )


def _validate_s_timestamp(ts: float, field: str) -> None:
    if math.isnan(ts) or math.isinf(ts):
        raise ValueError(f"{field}={ts!r} is not a finite timestamp.")
    if ts < _MIN_S_EPOCH or ts > _MAX_S_EPOCH:
        raise ValueError(
            f"{field}={ts!r} is outside [0, year-2100] in seconds. "
            "Did you pass milliseconds by mistake? Vespa stores this field in s."
        )


def _feed_reason(status: Any, error_msg: Any) -> str:
    """A one-line cause for a document the backend refused."""
    body = error_msg if error_msg is not None else "no response body"
    return f"HTTP {status if status is not None else 'unknown'}: {body}"


# httpr wraps every client-side transport failure (connect refused, connection
# reset, read/write timeout) as an error whose message begins "error sending
# request for url (...)"; the socket-level phrases cover a bare OS error that
# reaches the feeder unwrapped. A Vespa document-validation refusal ("No field
# ...", "Document type ... does not exist") contains none of these.
_TRANSPORT_599_MARKERS = (
    "error sending request",
    "connection reset",
    "connection refused",
    "connection aborted",
)


def _is_transport_599(status: Any, error_msg: Any) -> bool:
    """True when a pyvespa 599 is a transport death, not a backend refusal.

    pyvespa collapses BOTH a schema-level rejection and a mid-feed connection
    loss into a synthetic HTTP 599 whose body is ``{"Exception": <str>, "id":
    ..., "message": "Exception during feed_data_point"}``. The status code
    alone cannot tell them apart; the wrapped exception string can -- a
    transport failure carries an httpr/socket connection marker, a refusal
    carries the backend's validation message.
    """
    if status != 599 or not isinstance(error_msg, dict):
        return False
    exception = str(error_msg.get("Exception", "")).lower()
    return any(marker in exception for marker in _TRANSPORT_599_MARKERS)


def _transport_feed_reason(error_msg: Any) -> str:
    """A one-line cause for a document the backend stopped answering."""
    if isinstance(error_msg, dict):
        exception = error_msg.get("Exception", "the connection was lost")
    else:
        exception = error_msg if error_msg is not None else "the connection was lost"
    return f"the backend stopped answering during this batch: {exception}"


class VespaPyClient:
    """
    Vespa client implementation using official pyvespa library.

    This client handles all Vespa-specific requirements including:
    - Connection management with health checks
    - Document format conversion (numpy → hex)
    - Batch feeding with proper error handling
    - Schema and namespace configuration

    The client internally uses VespaEmbeddingProcessor for format
    conversion, keeping embedding format details hidden from the
    generator.

    Attributes:
        backend_url: URL of backend instance
        backend_port: Port for backend HTTP API
        schema_name: Name of the Vespa schema to use
        app: Vespa application instance from pyvespa
    """

    def __init__(self, config: Dict[str, Any], logger: Optional[logging.Logger] = None):
        """
        Initialize VespaPyClient from config.

        Args:
            config: Config dict with schema_name, url, port, and optionally model info
            logger: Optional logger
        """
        # Extract from config
        self.schema_name = config.get("schema_name")
        if not self.schema_name:
            raise ValueError("schema_name is required in config")
        # For tenant-scoped schemas, use base_schema_name for loading schema file
        self.base_schema_name = config.get("base_schema_name", self.schema_name)
        self.backend_url = config.get("url")
        if not self.backend_url:
            raise ValueError("url is required in config")
        self.backend_port = config.get("port", 8080)
        # Route feeds through pyvespa's HTTP/2 async feeder when enabled.
        self._use_async_feed = config.get("use_async_ingestion", False)

        self.logger = logger or logging.getLogger(self.__class__.__name__)

        # CRITICAL: Log backend initialization to track schema assignment
        self.logger.warning("🚀 VESPA CLIENT INITIALIZED:")
        self.logger.warning(f"   Schema name: {self.schema_name}")
        self.logger.warning(f"   Base schema name: {self.base_schema_name}")
        self.logger.warning(f"   Instance ID: {id(self)}")
        self.logger.warning(f"   Vespa URL: {self.backend_url}:{self.backend_port}")

        self.app = None
        self._connected = False

        # Get model name from profile config
        profile_config = config.get("profile_config", {})
        model_name = profile_config.get("model", "")

        schema_loader = config.get("schema_loader")
        if schema_loader is None:
            raise ValueError(
                "schema_loader is required in config for StrategyAwareProcessor"
            )

        # Resolve single-vector vs multi-vector authoritatively from the
        # schema's embedding tensor type (tenant schemas reuse the base
        # schema's field structure). On any lookup failure leave it None so the
        # processor falls back to its schema-name heuristic.
        single_vector = None
        try:
            single_vector = schema_is_single_vector(
                schema_loader.load_schema(self.base_schema_name)
            )
        except Exception as exc:
            self.logger.warning(
                "Could not resolve embedding shape for '%s': %s",
                self.base_schema_name,
                exc,
            )

        # Create embedding processor with this client's schema
        self._embedding_processor = VespaEmbeddingProcessor(
            self.logger, model_name, self.schema_name, single_vector=single_vector
        )

        self._strategy_processor = StrategyAwareProcessor(schema_loader)

        # Load schema fields for this specific schema
        self._load_schema_fields()

        # Feed configuration from config dict (set at startup boundary)
        self.feed_config = {
            "max_queue_size": int(config.get("feed_max_queue_size", 500)),
            "max_workers": int(config.get("feed_max_workers", 4)),
            "max_connections": int(config.get("feed_max_connections", 8)),
            "compress": config.get("feed_compress", "auto"),
        }

        self.logger.info(f"Feed configuration: {self.feed_config}")

        # Namespace for Vespa document API paths (GET/PUT/visit).
        # YQL search queries by schema type, not namespace.
        self.namespace = document_namespace(self.schema_name)

    def _load_schema_fields(self):
        """Load the fields defined in the schema using base schema name"""
        import json
        from pathlib import Path

        current = Path(__file__).resolve()
        while current.parent != current:
            if (current / "configs" / "schemas").exists():
                # Use base_schema_name for loading schema file (tenant schemas use base schema structure)
                schema_path = (
                    current
                    / "configs"
                    / "schemas"
                    / f"{self.base_schema_name}_schema.json"
                )
                break
            current = current.parent
        else:
            raise RuntimeError(
                "Cannot find project root with configs/schemas directory"
            )

        if not schema_path.exists():
            raise ValueError(f"Schema file not found: {schema_path}")

        try:
            with open(schema_path, "r") as f:
                schema_def = json.load(f)

            # Extract field names from schema
            self.schema_fields = set()
            self._int8_vector_fields: Dict[str, int] = {}
            for field in schema_def.get("document", {}).get("fields", []):
                self.schema_fields.add(field["name"])
                int8_vector = _INT8_VECTOR_TYPE.fullmatch(
                    str(field.get("type", "")).replace(" ", "")
                )
                if int8_vector:
                    self._int8_vector_fields[field["name"]] = int(int8_vector.group(1))

            if not self.schema_fields:
                raise ValueError(f"No fields found in schema {self.base_schema_name}")

            self.logger.debug(
                f"Loaded {len(self.schema_fields)} fields from base schema {self.base_schema_name}"
            )

            # Declared metadata-key -> field renames for this schema's write
            # path (e.g. segment_index -> segment_id). None when the schema
            # declares no document_mapping — process() then relies on the
            # schema-gated metadata passthrough alone.
            self._doc_mapping = DocumentFieldMapping.from_schema_json(
                schema_def, schema_name=self.base_schema_name, required=False
            )
        except Exception as e:
            self.logger.error(f"Failed to load schema fields from {schema_path}: {e}")
            raise

    @retry_with_backoff(config=RetryConfig(max_attempts=3, initial_delay=1.0))
    def connect(self) -> bool:
        """Connect to Vespa using pyvespa with retry logic"""
        try:
            self.app = make_vespa_app(url=self.backend_url, port=self.backend_port)

            # Test connection
            health = self.app.get_application_status()
            if health:
                self._connected = True
                self.logger.info(
                    f"Connected to Vespa at {self.backend_url}:{self.backend_port}"
                )
                return True
            else:
                self.logger.error("Failed to connect to Vespa - health check failed")
                return False

        except Exception as e:
            self.logger.error(f"Failed to connect to Vespa: {e}")
            raise  # Re-raise for retry logic

    def process(self, doc: Document, operation_type: str = "feed") -> Dict[str, Any]:
        """
        Convert universal Document to Vespa format.

        This method handles all Vespa-specific conversions:
        1. Process embeddings using VespaEmbeddingProcessor
        2. Map Document fields to Vespa schema fields
        3. Create Vespa document structure with proper ID format

        The embedding processor handles:
        - Float embeddings → hex-encoded bfloat16
        - Binary embeddings → hex-encoded int8
        - Multi-vector formats with patch indices

        Args:
            doc: Universal Document with raw numpy embeddings
            operation_type: ``"feed"`` (full PUT — new document) or ``"update"``
                (partial assign). On ``"update"`` an absent timestamp field is
                omitted rather than stamped with now(), so a metadata-only
                update does not overwrite the original creation time.

        Returns:
            Dict with Vespa document structure INCLUDING schema:
            {
                "schema": "video_colpali_smol500_mv_frame",  # Explicit schema
                "put": "id:video:schema_name::document_id",
                "fields": {
                    "embedding": {0: "hex", 1: "hex", ...},
                    "embedding_binary": {0: "hex", ...},
                    "video_id": "...",
                    ...
                }
            }
        """
        # Use this client's schema (each client is dedicated to one schema)
        # Get required embeddings and field names from strategy processor
        # Use base_schema_name for strategy lookup (tenant schemas use same strategies as base)
        required_embeddings = self._strategy_processor.get_required_embeddings(
            self.base_schema_name
        )
        field_names = self._strategy_processor.get_embedding_field_names(
            self.base_schema_name
        )

        # A rank profile can take a float query against stored sign bits
        # alone, so a format is stored when a profile takes it and the
        # schema declares its field.
        float_field = field_names.get("float_field", "embedding")
        binary_field = field_names.get("binary_field", "embedding_binary")
        store_float = (
            required_embeddings["needs_float"] and float_field in self.schema_fields
        )
        store_binary = (
            required_embeddings["needs_binary"] and binary_field in self.schema_fields
        )

        raw_embeddings = None
        if "embedding" in doc.embeddings:
            raw_embeddings = doc.embeddings["embedding"]["data"]

        processed_embeddings = {}
        if isinstance(raw_embeddings, np.ndarray) and raw_embeddings.dtype == np.int8:
            processed_embeddings[self._int8_vector_field(raw_embeddings)] = (
                raw_embeddings.tobytes().hex()
            )
        else:
            all_processed_embeddings = self._embedding_processor.process_embeddings(
                raw_embeddings,
                needs_float=store_float,
                needs_binary=store_binary,
            )
            if store_float and "embedding" in all_processed_embeddings:
                processed_embeddings[float_field] = all_processed_embeddings[
                    "embedding"
                ]
            if store_binary and "embedding_binary" in all_processed_embeddings:
                processed_embeddings[binary_field] = all_processed_embeddings[
                    "embedding_binary"
                ]

        # Build base fields for all schemas (all use per-document structure now)
        fields = {**processed_embeddings}

        # Add document ID to id field if schema has it
        if "id" in self.schema_fields:
            fields["id"] = doc.id

        # Add text content if schema has text field
        if "text" in self.schema_fields and doc.text_content:
            fields["text"] = doc.text_content

        # Add timestamp field (different schemas use different names and units)
        # Video schemas use milliseconds, memory schemas use seconds.
        # Honour a caller-supplied timestamp on doc.metadata before
        # stamping now() — lifecycle tests need to back-date
        # ``created_at`` to age memories synthetically, and any other
        # caller that wants a specific timestamp (re-ingest, migration,
        # backfill) shouldn't have it silently overwritten with now().
        # On a partial update, an ABSENT timestamp must be omitted, not stamped:
        # the partial-assign would otherwise overwrite the original creation
        # time on every metadata-only update (e.g. mem0 memory updates).
        if "creation_timestamp" in self.schema_fields:
            ts = _native_epoch(doc.metadata.get("creation_timestamp"))
            if isinstance(ts, (int, float)) and not isinstance(ts, bool):
                _validate_ms_timestamp(ts, "creation_timestamp")
                fields["creation_timestamp"] = int(ts)
            elif operation_type == "feed":
                fields["creation_timestamp"] = int(time.time() * 1000)
        elif "created_at" in self.schema_fields:
            ts = _native_epoch(doc.metadata.get("created_at"))
            if isinstance(ts, (int, float)) and not isinstance(ts, bool):
                _validate_s_timestamp(ts, "created_at")
                fields["created_at"] = int(ts)
            elif operation_type == "feed":
                fields["created_at"] = int(time.time())

        # Only add fields that exist in the schema definition
        # This makes the code completely schema-driven

        # Add temporal info from metadata (new Document structure)
        if "start_time" in doc.metadata and "start_time" in self.schema_fields:
            fields["start_time"] = float(doc.metadata["start_time"])
        if "end_time" in doc.metadata and "end_time" in self.schema_fields:
            fields["end_time"] = float(doc.metadata["end_time"])

        if "total_segments" in doc.metadata and "total_segments" in self.schema_fields:
            fields["total_segments"] = doc.metadata["total_segments"]

        # Add transcription from metadata (new Document structure)
        if (
            "audio_transcript" in doc.metadata
            and "audio_transcript" in self.schema_fields
        ):
            fields["audio_transcript"] = doc.metadata["audio_transcript"]

        # Apply the schema's declared metadata-key -> field renames (the values
        # a segment Document carries under a name that differs from the schema
        # field, e.g. segment_index -> segment_id, description ->
        # segment_description). Schema-gated: a rename whose target this schema
        # lacks is dropped, exactly like the generic passthrough below. Editing
        # a schema's document_mapping.metadata_fields changes this output — the
        # rename is not hardcoded here.
        if self._doc_mapping is not None:
            for src_key, schema_field in self._doc_mapping.metadata_fields.items():
                if src_key in doc.metadata and schema_field in self.schema_fields:
                    fields[schema_field] = doc.metadata[src_key]

        # Add other metadata fields that directly match schema fields
        for key, value in doc.metadata.items():
            if key in self.schema_fields and key not in fields:
                fields[key] = value

        # Create Vespa document with this client's schema
        doc_id_string = f"id:{self.namespace}:{self.schema_name}::{doc.id}"

        # CRITICAL: Log schema being used for each document (first doc only to avoid spam)
        if doc.id.endswith("_0_0") or doc.id.endswith(
            "_0"
        ):  # Log first doc of each video
            self.logger.info("📝 FEEDING DOCUMENT TO SCHEMA:")
            self.logger.info(f"   Doc ID: {doc_id_string}")
            self.logger.info(f"   Schema: {self.schema_name}")
            # Log embedding field type to verify dimensions
            if "embedding" in fields:
                if (
                    isinstance(fields["embedding"], dict)
                    and "values" in fields["embedding"]
                ):
                    emb_len = len(fields["embedding"]["values"])
                    self.logger.info(f"   Embedding dimensions: {emb_len}")
                else:
                    self.logger.info(f"   Embedding type: {type(fields['embedding'])}")

        return {"put": doc_id_string, "fields": fields}

    def _int8_vector_field(self, vector: np.ndarray) -> str:
        """The schema's int8 field as wide as ``vector``, which holds a model's
        own 8-bit values. A sign-bit field is one eighth as wide."""
        if vector.ndim != 1:
            raise ValueError(
                f"An 8-bit vector for schema {self.base_schema_name!r} must be "
                f"one row, got shape {vector.shape}"
            )
        fields = [
            name
            for name, width in self._int8_vector_fields.items()
            if width == vector.size
        ]
        if len(fields) != 1:
            raise ValueError(
                f"Schema {self.base_schema_name!r} has {len(fields)} int8 fields "
                f"{vector.size} wide for an 8-bit vector; its int8 fields are "
                f"{self._int8_vector_fields}"
            )
        return fields[0]

    def _convert_embeddings_for_vespa(self, fields: Dict[str, Any]) -> Dict[str, Any]:
        """Embeddings are already converted by VespaEmbeddingProcessor in
        process(); this is a pass-through."""
        return fields

    def _feed_prepared_batch(
        self,
        documents: List[Dict[str, Any]],
        batch_size: int = 100,
        operation_type: str = "feed",
    ) -> Tuple[int, List[Dict[str, Any]]]:
        """Feed prepared documents in batches using pyvespa's batch feeding

        Production-ready configuration with proper retry and timeout handling.

        Args:
            documents: List of prepared documents from process()
            batch_size: Number of documents per batch
            operation_type: ``"feed"`` (PUT, full replace) or ``"update"``
                (partial assign — only the fields present are updated, leaving
                others such as embedding tensors intact). Use ``"update"`` for
                metadata-only updates so embeddings are not wiped.

        Returns:
            ``(success_count, failures)``. Each failure carries ``id``,
            ``schema``, ``error`` and a ``state`` of ``"rejected"`` (the
            backend answered and refused the document, with its ``status_code``)
            or ``"unresolved"`` (the backend never gave this document a verdict:
            the feed ended before it answered, or it stopped answering mid-feed
            and the transport failed). A transport death surfaces through
            pyvespa as a synthetic HTTP 599 that a schema rejection shares, so
            the two are told apart by the wrapped exception, not the code.

        Raises:
            ConnectionError: the backend is unreachable, or no document reached
                a verdict because the backend stopped answering for the whole
                batch.
        """
        if not self._connected:
            if not self.connect():
                raise ConnectionError(
                    f"Cannot feed {len(documents)} documents to "
                    f"{self.namespace}/{self.schema_name}: Vespa at "
                    f"{self.backend_url}:{self.backend_port} is unavailable"
                )

        # A feeder may invoke callbacks in any completion order and may raise
        # after only a subset completed.  Keep terminal state by document id;
        # a positional ``documents[success_count:]`` tail cannot identify the
        # unresolved documents under concurrent feeding.
        document_status = {doc["put"].split("::")[-1]: None for doc in documents}
        document_failures: Dict[str, Dict[str, Any]] = {}
        batch_error: Optional[str] = None
        status_lock = threading.Lock()

        try:
            # Convert documents to pyvespa format with embedding conversion
            feed_data = []
            for doc in documents:
                doc_id = doc["put"].split("::")[-1]
                fields = self._convert_embeddings_for_vespa(doc["fields"].copy())

                # Debug: log field names being sent
                if self.logger.isEnabledFor(logging.DEBUG):
                    self.logger.debug(
                        f"Document {doc_id} fields: {list(fields.keys())}"
                    )

                feed_data.append({"id": doc_id, "fields": fields})

            # Process in batches
            for i in range(0, len(feed_data), batch_size):
                batch = feed_data[i : i + batch_size]
                batch_num = i // batch_size + 1
                total_batches = (len(feed_data) + batch_size - 1) // batch_size

                self.logger.info(
                    f"Processing batch {batch_num}/{total_batches} for schema '{self.schema_name}' "
                    f"({len(batch)} documents)"
                )

                # Feed batch using feed_iterable for better reliability
                def feed_batch_iter():
                    for doc in batch:
                        yield doc

                # Track results with callback. pyvespa invokes the callback
                # from its feeder worker threads, so every counter mutation
                # sits under a lock — an unguarded ``+= 1`` loses increments
                # under concurrent callbacks and under-reports successes.
                batch_retries = {}  # Track retries per document

                def callback(response, doc_id):
                    if response.is_successful():
                        with status_lock:
                            document_status[doc_id] = True
                            retries = batch_retries.get(doc_id, 0)
                        if retries:
                            self.logger.info(
                                f"Document {doc_id} succeeded after {retries} retries"
                            )
                    else:
                        # Track retry attempts
                        with status_lock:
                            batch_retries[doc_id] = batch_retries.get(doc_id, 0) + 1
                            document_status[doc_id] = False
                            attempt = batch_retries[doc_id]

                        try:
                            error_msg = response.get_json()
                            status = response.get_status_code()
                        except Exception:
                            error_msg = None
                            status = getattr(response, "status_code", None)
                        self.logger.error(
                            f"Failed to feed {doc_id} to schema '{self.schema_name}' "
                            f"(attempt {attempt}): HTTP {status} - {error_msg}"
                        )
                        # A 599 whose wrapped exception is a transport failure
                        # is the backend going away mid-feed, NOT a document the
                        # backend inspected and refused. Reporting it as
                        # "rejected" sends an operator hunting for bad data;
                        # record it as "unresolved" naming the transport cause.
                        if _is_transport_599(status, error_msg):
                            failure = {
                                "id": doc_id,
                                "state": "unresolved",
                                "schema": self.schema_name,
                                "status_code": None,
                                "attempts": attempt,
                                "error": _transport_feed_reason(error_msg),
                            }
                        else:
                            failure = {
                                "id": doc_id,
                                "state": "rejected",
                                "schema": self.schema_name,
                                "status_code": status,
                                "attempts": attempt,
                                "error": _feed_reason(status, error_msg),
                            }
                        with status_lock:
                            document_failures[doc_id] = failure

                # Feed with production-ready configuration. feed_async_iterable
                # is pyvespa's HTTP/2 async feeder (I/O-bound throughput) and
                # takes the same interface as feed_iterable, minus compress.
                if self._use_async_feed:
                    self.app.feed_async_iterable(
                        iter=feed_batch_iter(),
                        schema=self.schema_name,  # Use this client's schema
                        namespace=self.namespace,
                        operation_type=operation_type,
                        callback=callback,
                        max_queue_size=self.feed_config["max_queue_size"],
                        max_workers=self.feed_config["max_workers"],
                        max_connections=self.feed_config["max_connections"],
                    )
                else:
                    self.app.feed_iterable(
                        iter=feed_batch_iter(),
                        schema=self.schema_name,  # Use this client's schema
                        namespace=self.namespace,
                        operation_type=operation_type,
                        callback=callback,
                        # Production configuration parameters from self.feed_config
                        max_queue_size=self.feed_config["max_queue_size"],
                        max_workers=self.feed_config["max_workers"],
                        max_connections=self.feed_config["max_connections"],
                        compress=self.feed_config["compress"],
                    )

                # Log batch results with retry info
                with status_lock:
                    batch_success = sum(
                        document_status[doc["id"]] is True for doc in batch
                    )
                    unique_failed = [
                        doc["id"]
                        for doc in batch
                        if document_status[doc["id"]] is False
                    ]
                self.logger.info(
                    f"Batch {batch_num} to schema '{self.schema_name}': "
                    f"{batch_success}/{len(batch)} documents fed successfully"
                )
                if unique_failed:
                    self.logger.warning(
                        f"Batch {batch_num} had {len(unique_failed)} failed documents "
                        f"(some may have been retried)"
                    )

        except Exception as e:
            batch_error = f"{type(e).__name__}: {e}"
            self.logger.error(f"Batch feeding failed: {e}")

        with status_lock:
            success_count = sum(
                document_status[doc["put"].split("::")[-1]] is True for doc in documents
            )
            failed_docs: List[Dict[str, Any]] = []
            rejected = 0
            unresolved = 0
            transport = 0
            for doc in documents:
                doc_id = doc["put"].split("::")[-1]
                state = document_status[doc_id]
                if state is True:
                    continue
                if state is False:
                    failure = document_failures.get(doc_id) or {
                        "id": doc_id,
                        "state": "rejected",
                        "schema": self.schema_name,
                        "status_code": None,
                        "attempts": 1,
                        "error": "rejected by the backend without a response body",
                    }
                    failed_docs.append(failure)
                    if failure["state"] == "unresolved":
                        unresolved += 1
                        transport += 1
                    else:
                        rejected += 1
                    continue
                unresolved += 1
                failed_docs.append(
                    {
                        "id": doc_id,
                        "state": "unresolved",
                        "schema": self.schema_name,
                        "status_code": None,
                        "attempts": 0,
                        "error": batch_error
                        or "the feeder returned no response for this document",
                    }
                )

        # No document reached a backend verdict, none was refused, and the whole
        # batch failed on the transport: the backend was unreachable for the
        # entire feed. Raise rather than return a (0, [...]) that reads as a
        # completed feed with failures. The transport signal is either the
        # feeder raising (batch_error) or every document coming back a transport
        # 599; a feeder that silently resolves nothing still returns explicit
        # unresolved failures, not a raise.
        if (
            success_count == 0
            and rejected == 0
            and unresolved == len(documents)
            and (batch_error or transport)
        ):
            cause = batch_error or (
                f"the backend at {self.backend_url}:{self.backend_port} "
                "stopped answering during the feed"
            )
            raise ConnectionError(
                f"Feed to {self.namespace}/{self.schema_name} did not complete for any "
                f"of {len(documents)} documents: {cause}"
            )
        return success_count, failed_docs

    def check_document_exists(self, doc_id: str) -> bool:
        """Check if document exists using pyvespa"""
        if not self._connected:
            if not self.connect():
                raise ConnectionError(
                    f"Cannot check {self.namespace}/{self.schema_name}/{doc_id}: "
                    f"Vespa at {self.backend_url}:{self.backend_port} is unavailable"
                )

        try:
            response = self.app.get_data(
                schema=self.schema_name, data_id=doc_id, namespace=self.namespace
            )
        except Exception as e:
            self.logger.error(f"Error checking document existence: {e}")
            raise
        status = getattr(response, "status_code", None)
        if status == 200:
            return True
        if status == 404:
            return False
        raise RuntimeError(
            f"Vespa existence check returned HTTP {status} for "
            f"{self.namespace}/{self.schema_name}/{doc_id}"
        )

    def get_document_data(self, doc_id: str) -> Optional[Dict[str, Any]]:
        """Get document data using pyvespa.

        Returns the raw fields dict, or ``None`` only for a genuine
        not-found (404). pyvespa raises on every other 4xx/5xx — that is an
        outage and propagates; flattening it to ``None`` collapsed outage
        and absence into the same value for existence-checking callers.
        """
        if not self._connected:
            if not self.connect():
                raise ConnectionError(
                    f"Cannot get document {doc_id}: Vespa connection at "
                    f"{self.backend_url}:{self.backend_port} is unavailable"
                )

        try:
            response = self.app.get_data(
                schema=self.schema_name, data_id=doc_id, namespace=self.namespace
            )
        except Exception as e:
            self.logger.error(f"Error getting document: {e}")
            raise
        status = getattr(response, "status_code", None)
        if status == 200:
            return response.json.get("fields", {})
        if status == 404:
            return None
        raise RuntimeError(
            f"Vespa document read returned HTTP {status} for "
            f"{self.namespace}/{self.schema_name}/{doc_id}"
        )

    def delete_document(self, doc_id: str) -> bool:
        """Delete a document, treating only a genuine 404 as idempotent."""
        if not self._connected:
            if not self.connect():
                raise ConnectionError(
                    f"Cannot delete {self.namespace}/{self.schema_name}/{doc_id}: "
                    f"Vespa at {self.backend_url}:{self.backend_port} is unavailable"
                )

        try:
            response = self.app.delete_data(
                schema=self.schema_name, data_id=doc_id, namespace=self.namespace
            )
        except Exception as e:
            if _http_status_of(e) == 404:
                return True
            route = f"{self.namespace}/{self.schema_name}/{doc_id}"
            self.logger.error(f"Error deleting document {route}: {e}")
            raise RuntimeError(f"Failed to delete {route}: {e}") from e
        if response is not None and response.status_code in (200, 404):
            return True
        status = getattr(response, "status_code", None)
        raise RuntimeError(
            f"Failed to delete {self.namespace}/{self.schema_name}/{doc_id}: "
            f"Vespa returned HTTP {status}"
        )

    def close(self):
        """Close connection"""
        self._connected = False
        self.app = None
