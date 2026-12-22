"""Vespa edge-input rejections — caller mistakes must surface up-front."""

from __future__ import annotations

import numpy as np
import pytest

from cogniverse_vespa._yql import yql_quote
from cogniverse_vespa.embedding_processor import VespaEmbeddingProcessor
from cogniverse_vespa.ingestion_client import (
    _validate_ms_timestamp,
    _validate_s_timestamp,
)


def test_unsupported_payload_type_raises_type_error() -> None:
    """Pre-fix: ``process_embeddings(42)`` returned ``42`` and broke
    downstream ``"embedding" in 42`` with a confusing TypeError."""
    p = VespaEmbeddingProcessor()
    with pytest.raises(TypeError, match="Unsupported embedding payload type: int"):
        p.process_embeddings(42)


def test_unsupported_string_payload_raises_type_error() -> None:
    p = VespaEmbeddingProcessor()
    with pytest.raises(TypeError, match="Unsupported embedding payload type: str"):
        p.process_embeddings("oops")


def test_none_payload_still_returns_empty_dict() -> None:
    """Mem0 metadata-only updates path — None is the documented marker for
    "no embedding fields to add"."""
    p = VespaEmbeddingProcessor()
    assert p.process_embeddings(None) == {}


def test_nan_in_embeddings_rejected_by_binarizer() -> None:
    """Pre-fix: ``np.where(NaN > 0, 1, 0) == 0`` silently turned NaN
    rows into zero bitmaps."""
    p = VespaEmbeddingProcessor(schema_name="agent_memories_sv_x")
    arr = np.array([[float("nan"), 0.5, -0.5, 0.2]], dtype=np.float32)
    with pytest.raises(ValueError, match="non-finite values"):
        p._convert_to_binary_dict(arr)


def test_inf_in_embeddings_rejected_by_binarizer() -> None:
    p = VespaEmbeddingProcessor(schema_name="agent_memories_sv_x")
    arr = np.array([[float("inf"), 0.5, -0.5, 0.2]], dtype=np.float32)
    with pytest.raises(ValueError, match="non-finite values"):
        p._convert_to_binary_dict(arr)


def test_finite_embeddings_still_binarize() -> None:
    """Happy path: finite values produce a hex bitmap."""
    p = VespaEmbeddingProcessor(schema_name="agent_memories_sv_x")
    arr = np.ones((1, 16), dtype=np.float32)
    out = p._convert_to_binary_dict(arr)
    assert isinstance(out, str)
    assert len(out) > 0


def test_ms_timestamp_seconds_value_rejected() -> None:
    """A seconds-shaped value (e.g. 1_700_000_000) passed to a ms field is a
    common bug — reject it so the document doesn't land at 1970-01-20."""
    # 1_700_000_000 = November 2023 in seconds; as ms it would land in 1970.
    with pytest.raises(ValueError, match="MILLISECONDS"):
        _validate_ms_timestamp(1_700_000_000, "creation_timestamp")
    # An out-of-band large value (us/ns magnitude) is also rejected.
    with pytest.raises(ValueError, match="microseconds or nanoseconds"):
        _validate_ms_timestamp(10**14, "creation_timestamp")
    # A genuine modern ms epoch passes; zero (epoch-start sentinel) stays OK.
    _validate_ms_timestamp(1_700_000_000_000, "creation_timestamp")
    _validate_ms_timestamp(0, "creation_timestamp")


def test_s_timestamp_milliseconds_value_rejected() -> None:
    """A ms-shaped value passed to a seconds field is rejected once it
    exceeds the year-2100 ceiling in seconds (4.1e9)."""
    _validate_s_timestamp(1_700_000_000, "created_at")  # OK (2023)
    with pytest.raises(ValueError, match="milliseconds by mistake"):
        _validate_s_timestamp(1_700_000_000_000, "created_at")


def test_negative_timestamp_rejected() -> None:
    with pytest.raises(ValueError):
        _validate_ms_timestamp(-1, "creation_timestamp")
    with pytest.raises(ValueError):
        _validate_s_timestamp(-1, "created_at")


def test_yql_quote_escapes_embedded_newline() -> None:
    assert yql_quote("a\nb") == '"a\\nb"'


def test_yql_quote_escapes_carriage_return() -> None:
    assert yql_quote("a\rb") == '"a\\rb"'


def test_yql_quote_escapes_nul_byte() -> None:
    assert yql_quote("a\x00b") == '"a\\0b"'


def test_yql_quote_escapes_combinations() -> None:
    assert yql_quote('a"\nb\\c\x00d') == '"a\\"\\nb\\\\c\\0d"'


def test_multirow_array_to_single_vector_schema_raises() -> None:
    """A single-vector schema given (3, dim) used to keep only row 0 and
    silently discard rows 1-2. It must raise instead."""
    p = VespaEmbeddingProcessor(schema_name="agent_memories_sv_768")
    with pytest.raises(ValueError, match="silently drop rows"):
        p.process_embeddings(np.ones((3, 8), dtype=np.float32))


def test_single_row_array_to_single_vector_schema_ok() -> None:
    """(1, dim) is exactly one vector — accepted, returned as a flat list."""
    p = VespaEmbeddingProcessor(schema_name="agent_memories_sv_768")
    out = p.process_embeddings(np.ones((1, 8), dtype=np.float32))
    assert out["embedding"] == [1.0] * 8


def test_nan_rejected_by_float_encoder_on_float_only_schema() -> None:
    """On a float-only schema (needs_binary=False) the float form is the only
    one produced — without its own guard a NaN row hex-encoded straight into
    the index while only the unused binary path would have rejected it."""
    p = VespaEmbeddingProcessor(schema_name="video_x_mv_frame")
    arr = np.array([[float("nan"), 0.5, -0.5, 0.2]], dtype=np.float32)
    with pytest.raises(ValueError, match="non-finite values"):
        p.process_embeddings(arr, needs_float=True, needs_binary=False)


def test_zero_width_multirow_embedding_rejected() -> None:
    """(N, 0) used to emit empty-string binary / empty-list float embeddings
    that land malformed in Vespa — reject up-front."""
    p = VespaEmbeddingProcessor(schema_name="video_x_mv_frame")
    with pytest.raises(ValueError, match="zero-width embedding"):
        p.process_embeddings(np.zeros((3, 0), dtype=np.float32))


def test_zero_width_single_row_embedding_rejected() -> None:
    p = VespaEmbeddingProcessor(schema_name="agent_memories_sv_768")
    with pytest.raises(ValueError, match="zero-width embedding"):
        p.process_embeddings(np.zeros((1, 0), dtype=np.float32))


def test_zero_width_1d_embedding_rejected() -> None:
    p = VespaEmbeddingProcessor(schema_name="agent_memories_sv_768")
    with pytest.raises(ValueError, match="zero-width embedding"):
        p.process_embeddings(np.zeros((0,), dtype=np.float32))


def test_zero_width_batched_embedding_rejected() -> None:
    """(1, N, 0) squeezes to (N, 0) and must hit the same rejection."""
    p = VespaEmbeddingProcessor(schema_name="video_x_mv_frame")
    with pytest.raises(ValueError, match="zero-width embedding"):
        p.process_embeddings(np.zeros((1, 3, 0), dtype=np.float32))


def test_inf_rejected_by_float_encoder_single_vector() -> None:
    p = VespaEmbeddingProcessor(schema_name="agent_memories_sv_x")
    arr = np.array([float("inf"), 0.5, -0.5, 0.2], dtype=np.float32)
    with pytest.raises(ValueError, match="non-finite values"):
        p._convert_to_float_dict(arr)


def test_dict_payload_rejects_zero_width_embedding() -> None:
    """The dict branch of process_embeddings enforces the same zero-width
    guard as the ndarray branch — an empty last dimension would encode to
    empty hex strings and land malformed in Vespa."""
    import numpy as np

    from cogniverse_vespa.embedding_processor import VespaEmbeddingProcessor

    processor = VespaEmbeddingProcessor(schema_name="video_test_mv_frame")
    with pytest.raises(ValueError, match="zero-width"):
        processor.process_embeddings({"embedding": np.zeros((3, 0), dtype=np.float32)})


def test_get_document_data_raises_on_outage_and_none_on_404() -> None:
    """Outage and absence must not collapse into the same None — pyvespa
    raises on every 4xx/5xx except 404, so an exception is an outage."""
    from pathlib import Path
    from unittest.mock import MagicMock

    from cogniverse_core.schemas.filesystem_loader import FilesystemSchemaLoader
    from cogniverse_vespa.ingestion_client import VespaPyClient

    client = VespaPyClient(
        {
            "schema_name": "video_embeddinggemma2_sv_chunk_30s",
            "url": "http://localhost",
            "port": 8080,
            "schema_loader": FilesystemSchemaLoader(Path("configs/schemas")),
        }
    )
    client._connected = True

    app = MagicMock()
    app.get_data.side_effect = ConnectionError("vespa down")
    client.app = app
    with pytest.raises(ConnectionError):
        client.get_document_data("doc-1")

    not_found = MagicMock()
    not_found.status_code = 404
    app404 = MagicMock()
    app404.get_data.return_value = not_found
    client.app = app404
    assert client.get_document_data("doc-1") is None


def test_document_existence_raises_on_outage_and_false_only_on_404() -> None:
    from pathlib import Path
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    from cogniverse_core.schemas.filesystem_loader import FilesystemSchemaLoader
    from cogniverse_vespa.ingestion_client import VespaPyClient

    client = VespaPyClient(
        {
            "schema_name": "video_embeddinggemma2_sv_chunk_30s",
            "url": "http://localhost",
            "port": 8080,
            "schema_loader": FilesystemSchemaLoader(Path("configs/schemas")),
        }
    )
    client._connected = True
    client.app = MagicMock()
    client.app.get_data.side_effect = ConnectionError("vespa down")

    with pytest.raises(ConnectionError, match="vespa down"):
        client.check_document_exists("doc-1")

    client.app.get_data.side_effect = None
    client.app.get_data.return_value = SimpleNamespace(status_code=404)
    assert client.check_document_exists("doc-1") is False

    client.app.get_data.return_value = SimpleNamespace(status_code=200)
    assert client.check_document_exists("doc-1") is True


def test_get_document_data_rejects_returned_non_success_status() -> None:
    from pathlib import Path
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    from cogniverse_core.schemas.filesystem_loader import FilesystemSchemaLoader
    from cogniverse_vespa.ingestion_client import VespaPyClient

    client = VespaPyClient(
        {
            "schema_name": "video_embeddinggemma2_sv_chunk_30s",
            "url": "http://localhost",
            "port": 8080,
            "schema_loader": FilesystemSchemaLoader(Path("configs/schemas")),
        }
    )
    client._connected = True
    client.app = MagicMock()
    client.app.get_data.return_value = SimpleNamespace(status_code=500)

    with pytest.raises(RuntimeError, match="HTTP 500.*doc-1"):
        client.get_document_data("doc-1")


def test_get_document_data_connection_failure_names_configured_endpoint() -> None:
    from unittest.mock import MagicMock

    from cogniverse_vespa.ingestion_client import VespaPyClient

    client = object.__new__(VespaPyClient)
    client._connected = False
    client.connect = MagicMock(return_value=False)
    client.backend_url = "http://vespa.internal"
    client.backend_port = 18080

    with pytest.raises(
        ConnectionError,
        match=r"doc-1.*http://vespa\.internal:18080",
    ):
        client.get_document_data("doc-1")


def test_document_namespace_matches_anchored_base_schema_tokens() -> None:
    from cogniverse_vespa.ingestion_client import document_namespace

    assert document_namespace("agent_memories") == "memory_content"
    assert document_namespace("agent_memories_acme_acme") == "memory_content"
    assert document_namespace("knowledge_graph_acme_acme") == "graph_content"
    assert document_namespace("config_metadata") == "metadata"
    assert document_namespace("tenant_metadata_acme_acme") == "metadata"
    assert document_namespace("organization_metadata") == "metadata"
    assert (
        document_namespace("video_embeddinggemma2_sv_chunk_30s_acme_acme") == "content"
    )


def test_document_namespace_rejects_embedded_base_schema_names() -> None:
    """A base schema name embedded mid-name is a different schema; it must
    resolve to the default content namespace, not the embedded base's."""
    from cogniverse_vespa.ingestion_client import document_namespace

    assert document_namespace("wiki_agent_memories_index") == "content"
    assert document_namespace("legacy_knowledge_graph_acme_acme") == "content"
    assert document_namespace("archived_config_metadata") == "content"
