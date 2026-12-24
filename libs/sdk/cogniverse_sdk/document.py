#!/usr/bin/env python3
"""
Generic Document - Universal document structure for all content types.

A single Document class that can represent any piece of content (video, image, text)
with flexible metadata and embedding storage. ``DocumentFieldMapping`` +
``Document.to_schema_fields`` translate the generic fields into one concrete
schema's field names for feeding — schemas declare their mapping, the
serializer stays pure.
"""

import math
import time
import uuid
from collections.abc import Mapping
from dataclasses import dataclass, field, fields
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Union


def _as_epoch_seconds(
    value: Any, field_name: str, boundary: str = "Document.from_dict"
) -> int:
    """Require the canonical integer-seconds representation."""
    if type(value) is not int:
        raise TypeError(
            f"{boundary}: {field_name} must be an integer timestamp, "
            f"got {type(value).__name__}"
        )
    if abs(value) >= 1_000_000_000_000:
        raise TypeError(
            f"{boundary}: {field_name} must use epoch seconds, got {value!r}"
        )
    return value


@dataclass
class DocumentFieldMapping:
    """Write-side translation of generic Document fields to one schema's
    field names.

    Declared per schema (a ``document_mapping`` block in the schema JSON).
    A generic field left unmapped (None) is OMITTED from the feed — schemas
    only receive fields they declare, which is what makes a generic
    Document feedable at all.
    """

    id: Optional[str] = None
    title: Optional[str] = None
    text_content: Optional[str] = None
    description: Optional[str] = None
    content_type: Optional[str] = None
    content_id: Optional[str] = None
    content_path: Optional[str] = None
    created_at: Optional[str] = None
    updated_at: Optional[str] = None
    # "epoch" (int seconds), "epoch_ms" (int milliseconds), or "iso" (UTC string)
    created_at_format: str = "epoch"
    embeddings: Dict[str, str] = field(default_factory=dict)
    # Rename specific metadata keys to schema field names on the way out
    # (e.g. {"segment_index": "segment_id"}) — for values a Document carries in
    # metadata rather than a core field. The renamed value wins over a raw
    # metadata passthrough of the same source key.
    metadata_fields: Dict[str, str] = field(default_factory=dict)
    include_metadata: bool = True

    _FORMATS = ("epoch", "epoch_ms", "iso")

    def __post_init__(self):
        self._validate_canonical_state()

    def _validate_canonical_state(self) -> None:
        string_fields = (
            "id",
            "title",
            "text_content",
            "description",
            "content_type",
            "content_id",
            "content_path",
            "created_at",
            "updated_at",
        )
        for field_name in string_fields:
            value = getattr(self, field_name)
            if value is not None and not isinstance(value, str):
                raise TypeError(
                    f"DocumentFieldMapping.{field_name} must be a str or None, "
                    f"got {type(value).__name__}"
                )
        if self.created_at_format not in self._FORMATS:
            raise ValueError(
                f"DocumentFieldMapping: created_at_format must be one of "
                f"{self._FORMATS}, got {self.created_at_format!r}"
            )
        if not isinstance(self.include_metadata, bool):
            raise TypeError(
                "DocumentFieldMapping.include_metadata must be a bool, "
                f"got {type(self.include_metadata).__name__}"
            )
        for field_name in ("metadata_fields", "embeddings"):
            mapping = getattr(self, field_name)
            if not isinstance(mapping, dict):
                raise TypeError(
                    f"DocumentFieldMapping.{field_name} must be a dict, "
                    f"got {type(mapping).__name__}"
                )
            for source, target in mapping.items():
                if not isinstance(source, str) or not isinstance(target, str):
                    raise ValueError(
                        f"DocumentFieldMapping.{field_name} must map str to str, "
                        f"got {source!r} -> {target!r}"
                    )

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "DocumentFieldMapping":
        if not isinstance(data, dict):
            raise TypeError(
                f"document_mapping must be a dict, got {type(data).__name__}"
            )
        known = {
            "id",
            "title",
            "text_content",
            "description",
            "content_type",
            "content_id",
            "content_path",
            "created_at",
            "updated_at",
            "created_at_format",
            "embeddings",
            "metadata_fields",
            "include_metadata",
        }
        unknown = set(data) - known
        if unknown:
            raise ValueError(f"document_mapping has unknown keys: {sorted(unknown)}")
        string_fields = known - {
            "embeddings",
            "metadata_fields",
            "include_metadata",
        }
        for field_name in string_fields:
            value = data.get(field_name)
            if value is not None and not isinstance(value, str):
                raise TypeError(
                    f"document_mapping.{field_name} must be a str or None, "
                    f"got {type(value).__name__}"
                )
        if "include_metadata" in data and not isinstance(
            data["include_metadata"], bool
        ):
            raise TypeError(
                "document_mapping.include_metadata must be a bool, "
                f"got {type(data['include_metadata']).__name__}"
            )
        metadata_fields = data.get("metadata_fields")
        if metadata_fields is not None:
            if not isinstance(metadata_fields, dict):
                raise ValueError(
                    "document_mapping.metadata_fields must be a dict of "
                    f"{{metadata_key: schema_field}}, got "
                    f"{type(metadata_fields).__name__}"
                )
            for src, target in metadata_fields.items():
                if not isinstance(src, str) or not isinstance(target, str):
                    raise ValueError(
                        "document_mapping.metadata_fields must map str to str, "
                        f"got {src!r} -> {target!r}"
                    )
        # embeddings must be a dict of {embedding_name: schema_field}; a
        # list-typed block would otherwise pass load and crash later at
        # ``mapping.embeddings.items()`` during the feed.
        embeddings = data.get("embeddings")
        if embeddings is not None:
            if not isinstance(embeddings, dict):
                raise ValueError(
                    "document_mapping.embeddings must be a dict of "
                    f"{{embedding_name: schema_field}}, got "
                    f"{type(embeddings).__name__}"
                )
            for name, target in embeddings.items():
                if not isinstance(name, str) or not isinstance(target, str):
                    raise ValueError(
                        "document_mapping.embeddings must map str to str, got "
                        f"{name!r} -> {target!r}"
                    )
        return cls(**data)

    @classmethod
    def from_schema_json(
        cls,
        schema_json: Optional[Dict[str, Any]],
        *,
        schema_name: Optional[str] = None,
        required: bool = False,
    ) -> Optional["DocumentFieldMapping"]:
        """Load the ``document_mapping`` block from a schema definition dict.

        One loader for both write paths — the ingestion serializer
        (``VespaPyClient.process``) and ``VespaBackend.put_document`` — so the
        two cannot read the mapping differently and drift. Returns None when the
        schema declares no mapping and ``required`` is False; raises ValueError
        naming the schema when ``required`` and the block is absent.
        """
        if schema_json is not None and not isinstance(schema_json, dict):
            raise TypeError(
                f"schema_json must be a dict or None, got {type(schema_json).__name__}"
            )
        mapping_cfg = (schema_json or {}).get("document_mapping")
        if not mapping_cfg:
            if required:
                raise ValueError(
                    f"Schema {schema_name!r} declares no document_mapping — "
                    f"add one to its schema JSON or feed schema-specific "
                    f"fields via put_document_fields"
                )
            return None
        return cls.from_dict(mapping_cfg)


class ContentType(Enum):
    """Types of content the pipeline can process."""

    VIDEO = "video"
    AUDIO = "audio"
    IMAGE = "image"
    TEXT = "text"
    DATAFRAME = "dataframe"
    DOCUMENT = "document"


class ProcessingStatus(Enum):
    """Processing status of a document."""

    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"
    SKIPPED = "skipped"


@dataclass
class Document:
    """Generic document that can represent any type of content.

    Completely generic design - no content-specific fields, just flexible structure.
    """

    # Core identification
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    content_type: ContentType = ContentType.DOCUMENT

    # Content information
    content_path: Optional[Path] = None
    content_id: Optional[str] = None
    title: Optional[str] = None

    # Generic content data
    text_content: Optional[str] = None
    description: Optional[str] = None

    # Embeddings - flexible storage for any embedding type
    embeddings: Dict[str, Any] = field(default_factory=dict)

    # Processing metadata
    status: ProcessingStatus = ProcessingStatus.PENDING
    processing_time: Optional[float] = None
    error_message: Optional[str] = None

    # Flexible metadata for any additional fields
    metadata: Dict[str, Any] = field(default_factory=dict)

    # System metadata
    created_at: int = field(default_factory=lambda: int(time.time()))
    updated_at: int = field(default_factory=lambda: int(time.time()))

    def __post_init__(self):
        """Post-initialization processing."""
        if self.content_path:
            self.content_path = Path(self.content_path)
        self._validate_canonical_state()

        # Auto-detect content type from content_path if not specified
        if self.content_type == ContentType.DOCUMENT and self.content_path:
            self._auto_detect_type()

    def _validate_canonical_state(self) -> None:
        if not isinstance(self.content_type, ContentType):
            raise TypeError(
                "Document.content_type must be a ContentType, "
                f"got {type(self.content_type).__name__}"
            )
        if not isinstance(self.status, ProcessingStatus):
            raise TypeError(
                "Document.status must be a ProcessingStatus, "
                f"got {type(self.status).__name__}"
            )
        if not isinstance(self.embeddings, dict):
            raise TypeError(
                f"Document.embeddings must be a dict, "
                f"got {type(self.embeddings).__name__}"
            )
        wrapper_fields = {"data", "metadata", "created_at"}
        for name, stored in self.embeddings.items():
            if not isinstance(name, str):
                raise TypeError(
                    f"Document embedding name must be a str, got {type(name).__name__}"
                )
            if not isinstance(stored, dict):
                raise TypeError(
                    f"Document.embeddings[{name!r}] must be an embedding wrapper dict"
                )
            unknown = set(stored) - wrapper_fields
            if unknown:
                raise ValueError(
                    f"Document.embeddings[{name!r}] has unknown fields: "
                    f"{sorted(unknown)}"
                )
            missing = wrapper_fields - set(stored)
            if missing:
                raise ValueError(
                    f"Document.embeddings[{name!r}] has missing fields: "
                    f"{sorted(missing)}"
                )
            if not isinstance(stored["metadata"], dict):
                raise TypeError(
                    f"Document.embeddings[{name!r}].metadata must be a dict, "
                    f"got {type(stored['metadata']).__name__}"
                )
            _as_epoch_seconds(
                stored["created_at"],
                "created_at",
                f"Document.embeddings[{name!r}]",
            )
        if not isinstance(self.metadata, dict):
            raise TypeError(
                f"Document.metadata must be a dict, got {type(self.metadata).__name__}"
            )
        self.created_at = _as_epoch_seconds(self.created_at, "created_at", "Document")
        self.updated_at = _as_epoch_seconds(self.updated_at, "updated_at", "Document")

    def _auto_detect_type(self):
        """Auto-detect content type from file extension."""
        if not self.content_path:
            return

        suffix = self.content_path.suffix.lower()
        if suffix in [".mp4", ".avi", ".mov", ".mkv"]:
            self.content_type = ContentType.VIDEO
        elif suffix in [".jpg", ".jpeg", ".png", ".bmp"]:
            self.content_type = ContentType.IMAGE
        elif suffix in [".wav", ".mp3", ".m4a"]:
            self.content_type = ContentType.AUDIO
        elif suffix in [".txt", ".md"]:
            self.content_type = ContentType.TEXT
        elif suffix in [".csv", ".parquet", ".json"]:
            self.content_type = ContentType.DATAFRAME

    def add_embedding(
        self,
        name: str,
        embedding: Union[List, Dict, Any],
        metadata: Optional[Dict] = None,
    ):
        """Add an embedding with optional metadata."""
        if not isinstance(name, str):
            raise TypeError(f"name must be a str, got {type(name).__name__}")
        if metadata is not None and not isinstance(metadata, dict):
            raise TypeError(
                f"metadata must be a dict or None, got {type(metadata).__name__}"
            )
        self.embeddings[name] = {
            "data": embedding,
            "metadata": metadata if metadata is not None else {},
            "created_at": int(time.time()),
        }
        self.updated_at = int(time.time())

    def get_embedding(self, name: str) -> Optional[Any]:
        """Get embedding data by name."""
        self._validate_canonical_state()
        value = self.embeddings.get(name)
        return value["data"] if value is not None else None

    def get_embedding_metadata(self, name: str) -> Optional[Dict]:
        """Get embedding metadata by name."""
        self._validate_canonical_state()
        value = self.embeddings.get(name)
        return value["metadata"] if value is not None else None

    def set_processing_status(
        self, status: ProcessingStatus, error_message: Optional[str] = None
    ):
        """Update processing status."""
        if not isinstance(status, ProcessingStatus):
            raise TypeError(
                f"status must be a ProcessingStatus, got {type(status).__name__}"
            )
        self.status = status
        self.error_message = error_message
        self.updated_at = int(time.time())

    def mark_completed(self, processing_time: Optional[float] = None):
        """Mark document as completed."""
        self.status = ProcessingStatus.COMPLETED
        self.processing_time = processing_time
        self.updated_at = int(time.time())

    def mark_failed(self, error_message: str):
        """Mark document as failed."""
        self.status = ProcessingStatus.FAILED
        self.error_message = error_message
        self.updated_at = int(time.time())

    def add_metadata(self, key: str, value: Any):
        """Add metadata field."""
        self.metadata[key] = value
        self.updated_at = int(time.time())

    def get_metadata(self, key: str, default: Any = None) -> Any:
        """Get metadata value."""
        return self.metadata.get(key, default)

    def to_schema_fields(self, mapping: DocumentFieldMapping) -> Dict[str, Any]:
        """Serialize into one schema's field names per *mapping*.

        Metadata keys pass through verbatim (they are schema-specific by
        contract); mapped core fields overwrite a colliding metadata key so
        the Document's own values win deterministically. Embedding values use
        the canonical wrapper created by ``add_embedding``.
        Fields whose generic value is None are omitted, as are generic
        fields the mapping does not name.
        """
        if not isinstance(mapping, DocumentFieldMapping):
            raise TypeError(
                f"mapping must be a DocumentFieldMapping, got {type(mapping).__name__}"
            )
        mapping._validate_canonical_state()
        self._validate_canonical_state()
        fields_out: Dict[str, Any] = {}
        if mapping.include_metadata:
            renamed_sources = {
                source
                for source, target in mapping.metadata_fields.items()
                if source != target
            }
            fields_out.update(
                {
                    key: value
                    for key, value in self.metadata.items()
                    if key not in renamed_sources
                }
            )

        # Explicit metadata-key -> schema-field renames (e.g. segment_index ->
        # segment_id). These win over a raw passthrough of the same source key
        # and let a schema whose values live in metadata be fed without a blanket
        # passthrough (set include_metadata false to feed ONLY the declared set).
        for src_key, schema_field in mapping.metadata_fields.items():
            if src_key in self.metadata:
                fields_out[schema_field] = self.metadata[src_key]

        core: Dict[str, Any] = {}
        if mapping.id:
            core[mapping.id] = self.id
        if mapping.title and self.title is not None:
            core[mapping.title] = self.title
        if mapping.text_content and self.text_content is not None:
            core[mapping.text_content] = self.text_content
        if mapping.description and self.description is not None:
            core[mapping.description] = self.description
        if mapping.content_type:
            core[mapping.content_type] = self.content_type.value
        if mapping.content_id and self.content_id is not None:
            core[mapping.content_id] = self.content_id
        if mapping.content_path and self.content_path is not None:
            core[mapping.content_path] = str(self.content_path)

        def _stamp(value: int) -> Any:
            # created_at is epoch seconds; land it in the schema's declared unit.
            if mapping.created_at_format == "iso":
                return datetime.fromtimestamp(value, tz=timezone.utc).isoformat()
            if mapping.created_at_format == "epoch_ms":
                return value * 1000
            return value

        if mapping.created_at:
            core[mapping.created_at] = _stamp(self.created_at)
        if mapping.updated_at:
            core[mapping.updated_at] = _stamp(self.updated_at)
        fields_out.update(core)

        for emb_name, schema_field in mapping.embeddings.items():
            if emb_name not in self.embeddings:
                continue
            fields_out[schema_field] = self.embeddings[emb_name]["data"]

        return fields_out

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary representation."""
        self._validate_canonical_state()
        return {
            "id": self.id,
            "content_type": self.content_type.value,
            "content_path": str(self.content_path) if self.content_path else None,
            "content_id": self.content_id,
            "title": self.title,
            "text_content": self.text_content,
            "description": self.description,
            "embeddings": self.embeddings,
            "status": self.status.value,
            "processing_time": self.processing_time,
            "error_message": self.error_message,
            "metadata": self.metadata,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Document":
        """Create Document from dictionary.

        A corrupt payload raises with the offending field named — a
        silently mistyped document (string timestamp, scalar embeddings
        map) detonates far from here otherwise, inside whatever backend
        consumes it.
        """
        if not isinstance(data, dict):
            raise TypeError(
                f"Document.from_dict: payload must be a dict, got {type(data).__name__}"
            )
        expected = {item.name for item in fields(cls)}
        unknown = set(data) - expected
        if unknown:
            raise ValueError(f"Document.from_dict: unknown fields: {sorted(unknown)}")
        missing = expected - set(data)
        if missing:
            raise ValueError(f"Document.from_dict: missing fields: {sorted(missing)}")

        embeddings = data["embeddings"]
        if not isinstance(embeddings, dict):
            raise TypeError(
                f"Document.from_dict: embeddings must be a dict, "
                f"got {type(embeddings).__name__}"
            )
        metadata = data["metadata"]
        if not isinstance(metadata, dict):
            raise TypeError(
                f"Document.from_dict: metadata must be a dict, "
                f"got {type(metadata).__name__}"
            )
        try:
            content_type = ContentType(data["content_type"])
        except ValueError:
            raise ValueError(
                f"Document.from_dict: unknown content_type {data['content_type']!r}"
            ) from None
        try:
            status = ProcessingStatus(data["status"])
        except ValueError:
            raise ValueError(
                f"Document.from_dict: unknown status {data['status']!r}"
            ) from None

        doc = cls(
            id=data["id"],
            content_type=content_type,
            content_path=(Path(data["content_path"]) if data["content_path"] else None),
            content_id=data["content_id"],
            title=data["title"],
            text_content=data["text_content"],
            description=data["description"],
            embeddings=embeddings,
            status=status,
            processing_time=data["processing_time"],
            error_message=data["error_message"],
            metadata=metadata,
            created_at=_as_epoch_seconds(data["created_at"], "created_at"),
            updated_at=_as_epoch_seconds(data["updated_at"], "updated_at"),
        )
        return doc

    def __str__(self) -> str:
        """String representation."""
        return (
            f"Document(id={self.id[:8]}, type={self.content_type.value}, "
            f"content_id={self.content_id})"
        )

    def __repr__(self) -> str:
        """Detailed representation."""
        return (
            f"Document(id='{self.id}', type={self.content_type.value}, "
            f"status={self.status.value})"
        )


class SearchResult:
    """Represents a search result with document and score."""

    def __init__(
        self,
        document: Document,
        score: float,
        highlights: Optional[Dict[str, Any]] = None,
        *,
        matched_segments: Optional[List[Dict[str, Any]]] = None,
        segments_in_window: Optional[int] = None,
        similarity: Optional[float] = None,
        similarity_measure: Optional[str] = None,
    ):
        """``similarity`` is how close the document's vector is to the
        query's, whatever else ``score`` adds to it, and ``similarity_measure``
        the rank feature that measured it; both None when the ranking reports
        none."""
        if not isinstance(document, Document):
            raise TypeError(
                f"document must be a Document, got {type(document).__name__}"
            )
        if type(score) is not float or not math.isfinite(score):
            raise TypeError(f"score must be a finite float, got {score!r}")
        if highlights is not None and not isinstance(highlights, dict):
            raise TypeError(
                f"highlights must be a dict or None, got {type(highlights).__name__}"
            )
        if matched_segments is not None:
            if not isinstance(matched_segments, list):
                raise TypeError(
                    "matched_segments must be a list or None, got "
                    f"{type(matched_segments).__name__}"
                )
            for segment in matched_segments:
                if not isinstance(segment, dict):
                    raise TypeError(
                        "matched_segments must contain dict rows, got "
                        f"{type(segment).__name__}"
                    )
        if segments_in_window is not None and (
            type(segments_in_window) is not int or segments_in_window < 0
        ):
            raise TypeError(
                "segments_in_window must be a non-negative int or None, got "
                f"{segments_in_window!r}"
            )
        if similarity is not None and (
            type(similarity) is not float or not math.isfinite(similarity)
        ):
            raise TypeError(
                f"similarity must be a finite float or None, got {similarity!r}"
            )
        if similarity_measure is not None and (
            type(similarity_measure) is not str or not similarity_measure
        ):
            raise TypeError(
                "similarity_measure must be a non-empty str or None, got "
                f"{similarity_measure!r}"
            )
        if (similarity is None) != (similarity_measure is None):
            raise ValueError(
                "similarity and similarity_measure are given together, got "
                f"{similarity!r} and {similarity_measure!r}"
            )
        self.document = document
        self.score = score
        self.highlights = {} if highlights is None else highlights
        self.matched_segments = (
            None
            if matched_segments is None
            else [dict(segment) for segment in matched_segments]
        )
        self.segments_in_window = segments_in_window
        self.similarity = similarity
        self.similarity_measure = similarity_measure

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for API responses."""
        result = {
            "document_id": self.document.id,
            "score": self.score,
            "metadata": self.document.metadata,
            "highlights": self.highlights,
        }

        # Add source_id if present in metadata
        if "source_id" in self.document.metadata:
            result["source_id"] = self.document.metadata["source_id"]
        if "source_title" in self.document.metadata:
            result["source_title"] = self.document.metadata["source_title"]

        if self.matched_segments is not None:
            result["matched_segments"] = self.matched_segments
        if self.segments_in_window is not None:
            result["segments_in_window"] = self.segments_in_window
        if self.similarity is not None:
            result["similarity"] = self.similarity
            result["similarity_measure"] = self.similarity_measure

        # Add temporal info if present in metadata; duration only when both
        # bounds are numeric — string timecodes previously crashed the
        # whole serialization on the subtraction.
        start = self.document.metadata.get("start_time")
        end = self.document.metadata.get("end_time")
        if start is not None and end is not None:
            temporal: Dict[str, Any] = {"start_time": start, "end_time": end}
            if (
                isinstance(start, (int, float))
                and not isinstance(start, bool)
                and isinstance(end, (int, float))
                and not isinstance(end, bool)
            ):
                temporal["duration"] = end - start
            result["temporal_info"] = temporal

        return result


def result_similarity(
    result: SearchResult, profile_config: Mapping[str, Any]
) -> Optional[Dict[str, Any]]:
    """``result``'s similarity to the query with the embedding model of the
    profile it was found on and the rank feature that measured it; two of
    them are comparable when both are the same. None when its ranking reports
    none."""
    if result.similarity is None:
        return None
    return {
        "model": profile_config["embedding_model"],
        "measure": result.similarity_measure,
        "value": result.similarity,
    }


ALLOWED_RESULT_GRANULARITIES = ("source", "segment")


# Every text field a shipped schema returns on a hit, in the order an answer
# reads them: a video frame's description before its transcript; a wiki
# page's content.
HIT_TEXT_FIELDS = (
    "segment_description",
    "audio_transcript",
    "full_text",
    "image_description",
    "source_code",
    "content",
)


def source_title_key(title: str) -> str:
    """The key golden evaluation sets name a source by.

    It is the basename of the source's stored title (the original upload
    filename) without its file extension, so ``v_-uJnucdW6DY.mp4`` keys as
    ``v_-uJnucdW6DY`` whether the tenant's source id is that filename stem or
    a content hash. A suffix that is not an alphanumeric extension with a
    letter (``clip.2024``) is kept.
    """
    name = Path(str(title).strip()).name
    suffix = Path(name).suffix
    extension = suffix[1:]
    if extension.isalnum() and any(ch.isalpha() for ch in extension):
        return name[: -len(suffix)]
    return name


def result_source_title_key(row: Mapping[str, Any]) -> str:
    """``source_title_key`` of a search result row's ``source_title``.

    Reads the top-level ``source_title`` that ``SearchResult.to_dict()`` and
    the search span's result rows carry. Raises ``ValueError`` naming the
    row's document id when it carries none: such a row cannot be matched to a
    golden source, and scoring it as a miss would read as a ranking failure.
    """
    title = row.get("source_title")
    key = source_title_key(title) if isinstance(title, str) else ""
    if not key:
        document_id = row.get("document_id") or row.get("id")
        raise ValueError(
            f"search result {document_id!r} carries no source_title; its "
            "schema declares no document_mapping.title or the document was "
            "stored without one"
        )
    return key


def resolve_result_granularity(
    profile_config: Mapping[str, Any], requested: Optional[str] = None
) -> str:
    """Resolve the effective search result granularity for one profile.

    An explicit request wins; otherwise the profile's own
    ``result_granularity`` applies; otherwise video profiles collapse to one
    result per source and every other type stays at segment level.
    """
    candidate = requested
    if candidate is None:
        candidate = profile_config.get("result_granularity")
    if candidate is None:
        candidate = (
            "source"
            if str(profile_config.get("type") or "").lower() == "video"
            else "segment"
        )
    if not isinstance(candidate, str) or candidate not in ALLOWED_RESULT_GRANULARITIES:
        raise ValueError(
            "result_granularity must be one of "
            f"{ALLOWED_RESULT_GRANULARITIES}, got {candidate!r}"
        )
    return candidate


class SearchResultBatch(list):
    """List-like search result set carrying backend result metadata."""

    def __init__(
        self,
        results=None,
        *,
        result_granularity: str = "segment",
        num_collapsed_documents: int = 0,
        total_count: Optional[int] = None,
        source_search_incomplete: bool = False,
        ranking_strategy: Optional[str] = None,
    ):
        super().__init__(results or [])
        self.result_granularity = result_granularity
        self.num_collapsed_documents = num_collapsed_documents
        self.total_count = total_count
        self.source_search_incomplete = source_search_incomplete
        # The rank profile the backend searched with, named or resolved.
        self.ranking_strategy = ranking_strategy
