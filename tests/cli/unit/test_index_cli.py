"""`cogniverse index` pipeline against the HTTP boundary via MockTransport.

Covers the upload → poll-status → graph-upsert flow and the graph-error
surfacing: a broken extractor previously read as "no graph in any file"
(zero nodes, no error anywhere), because every extraction exception was
swallowed per-file.
"""

from __future__ import annotations

import io
from pathlib import Path

import cogniverse_cli.index as index_cli
import httpx
import pytest
from rich.console import Console


@pytest.fixture(autouse=True)
def capture_console(monkeypatch: pytest.MonkeyPatch):
    buf = io.StringIO()
    test_console = Console(file=buf, width=200, force_terminal=False, color_system=None)
    monkeypatch.setattr(index_cli, "console", test_console)
    return buf


def _mount_httpx(monkeypatch: pytest.MonkeyPatch, handler) -> None:
    transport = httpx.MockTransport(handler)
    real_client = httpx.Client

    def _factory(*args, **kwargs):
        kwargs["transport"] = transport
        return real_client(*args, **kwargs)

    monkeypatch.setattr(httpx, "Client", _factory)


def _runtime_handler(graph_response: httpx.Response):
    """A stub runtime: upload accepts, status completes, upsert configurable."""

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/ingestion/upload":
            return httpx.Response(202, json={"ingest_id": "i1", "state": "queued"})
        if request.url.path == "/ingestion/i1/status":
            return httpx.Response(
                200,
                json={
                    "state": "complete",
                    "latest": {"result": {"chunks": 1, "documents_fed": 1}},
                },
            )
        if request.url.path == "/graph/upsert":
            return graph_response
        return httpx.Response(404, text=f"unexpected path {request.url.path}")

    return handler


def _invalid_document_count_handler(documents_fed):
    """Runtime reports terminal success with an invalid feed count."""

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/ingestion/upload":
            return httpx.Response(202, json={"ingest_id": "i-empty", "state": "queued"})
        if request.url.path == "/ingestion/i-empty/status":
            return httpx.Response(
                200,
                json={
                    "state": "complete",
                    "latest": {"result": {"chunks": 0, "documents_fed": documents_fed}},
                },
            )
        if request.url.path == "/graph/upsert":
            return httpx.Response(200, json={"nodes_upserted": 0, "edges_upserted": 0})
        return httpx.Response(404, text=f"unexpected path {request.url.path}")

    return handler


class _BoomExtractor:
    def extract(self, *args, **kwargs):
        raise RuntimeError("tree-sitter exploded")


def test_extractor_failure_is_surfaced_in_summary(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capture_console: io.StringIO,
) -> None:
    (tmp_path / "a.py").write_text("def f():\n    return 1\n")

    import cogniverse_agents.graph.code_extractor as code_extractor_mod

    monkeypatch.setattr(code_extractor_mod, "CodeExtractor", _BoomExtractor)
    _mount_httpx(
        monkeypatch,
        _runtime_handler(httpx.Response(200, json={"nodes_upserted": 0})),
    )

    summary = index_cli.index_files(
        root=tmp_path,
        content_type="code",
        tenant_id="acme:acme",
        runtime_url="http://runtime.test",
    )

    assert summary["files_indexed"] == 1
    assert summary["graph_errors"] == 1
    assert summary["graph_nodes"] == 0
    out = capture_console.getvalue()
    assert "Graph errors: 1" in out
    assert "tree-sitter exploded" in out


def test_upload_and_graph_counts_in_summary(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capture_console: io.StringIO,
) -> None:
    (tmp_path / "a.py").write_text("def f():\n    return 1\n")

    _mount_httpx(
        monkeypatch,
        _runtime_handler(
            httpx.Response(200, json={"nodes_upserted": 3, "edges_upserted": 2})
        ),
    )

    summary = index_cli.index_files(
        root=tmp_path,
        content_type="code",
        tenant_id="acme:acme",
        runtime_url="http://runtime.test",
    )

    assert summary["files_found"] == 1
    assert summary["files_indexed"] == 1
    assert summary["chunks_created"] == 1
    assert summary["graph_errors"] == 0
    out = capture_console.getvalue()
    assert "Indexed 1/1 files" in out


@pytest.mark.parametrize(
    ("documents_fed", "error_fragment"),
    [
        (0, "completed without feeding any documents"),
        (-1, "completed without feeding any documents"),
        ("zero", "invalid documents_fed='zero'"),
        (True, "invalid documents_fed=True"),
    ],
)
def test_terminal_ingest_with_invalid_document_count_is_not_reported_as_indexed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capture_console: io.StringIO,
    documents_fed,
    error_fragment: str,
) -> None:
    (tmp_path / "empty.py").write_text("x = 1\n")
    _mount_httpx(monkeypatch, _invalid_document_count_handler(documents_fed))

    summary = index_cli.index_files(
        root=tmp_path,
        content_type="code",
        tenant_id="acme:acme",
        runtime_url="http://runtime.test",
    )

    assert summary["files_indexed"] == 0
    assert summary["documents_fed"] == 0
    assert summary["errors"] == 1
    out = capture_console.getvalue()
    assert "Indexed 0/1 files" in out
    assert error_fragment in out


def test_upload_failure_lands_in_errors_not_silence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capture_console: io.StringIO,
) -> None:
    (tmp_path / "a.py").write_text("x = 1\n")

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/ingestion/upload":
            return httpx.Response(503, text="ingestion unavailable")
        if request.url.path == "/graph/upsert":
            return httpx.Response(200, json={"nodes_upserted": 0})
        return httpx.Response(404)

    _mount_httpx(monkeypatch, handler)

    summary = index_cli.index_files(
        root=tmp_path,
        content_type="code",
        tenant_id="acme:acme",
        runtime_url="http://runtime.test",
    )

    assert summary["files_indexed"] == 0
    assert summary["errors"] == 1
    assert "503" in capture_console.getvalue()


def test_gliner_url_reaches_the_doc_extractor(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``index_files(gliner_url=...)`` is the GLiNER endpoint DocExtractor uses."""
    import cogniverse_agents.graph.doc_extractor as doc_extractor_mod

    (tmp_path / "guide.md").write_text("# Guide\n\nColPali powers retrieval.\n")
    constructed: list[dict] = []
    extracted: list[tuple[Path, str, str]] = []

    class _RecordingDocExtractor:
        def __init__(self, gliner_inference_url=None):
            constructed.append({"gliner_inference_url": gliner_inference_url})

        def extract(self, file_path, tenant_id, source_doc_id):
            extracted.append((file_path, tenant_id, source_doc_id))
            return None

    monkeypatch.setattr(doc_extractor_mod, "DocExtractor", _RecordingDocExtractor)
    _mount_httpx(
        monkeypatch,
        _runtime_handler(
            httpx.Response(200, json={"nodes_upserted": 0, "edges_upserted": 0})
        ),
    )

    summary = index_cli.index_files(
        root=tmp_path,
        content_type="docs",
        tenant_id="acme:acme",
        runtime_url="http://runtime.test",
        gliner_url="http://gliner.test:8080",
    )

    assert constructed == [{"gliner_inference_url": "http://gliner.test:8080"}]
    assert [(p.name, t) for p, t, _ in extracted] == [("guide.md", "acme:acme")]
    assert summary["files_found"] == 1
    assert summary["graph_errors"] == 0
    assert summary["graph_nodes"] == 0


def test_a_cancelled_ingest_ends_the_poll_as_an_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capture_console: io.StringIO,
) -> None:
    """``cancelled`` is terminal: the poll stops at the first one instead of
    waiting out its budget, and the file is an error, not indexed."""
    (tmp_path / "a.py").write_text("x = 1\n")
    polls = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/ingestion/upload":
            return httpx.Response(202, json={"ingest_id": "i-c", "state": "queued"})
        if request.url.path == "/ingestion/i-c/status":
            polls.append(request.url.path)
            return httpx.Response(
                200,
                json={"state": "cancelled", "latest": {"reason": "operator stop"}},
            )
        if request.url.path == "/graph/upsert":
            return httpx.Response(200, json={"nodes_upserted": 0, "edges_upserted": 0})
        return httpx.Response(404, text=f"unexpected path {request.url.path}")

    _mount_httpx(monkeypatch, handler)

    summary = index_cli.index_files(
        root=tmp_path,
        content_type="code",
        tenant_id="acme:acme",
        runtime_url="http://runtime.test",
    )

    assert polls == ["/ingestion/i-c/status"]
    assert summary["files_indexed"] == 0
    assert summary["errors"] == 1
    assert "did not complete: state='cancelled'" in capture_console.getvalue()


def test_a_partial_ingest_ends_the_poll_as_an_error_naming_its_segments(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capture_console: io.StringIO,
) -> None:
    """``partial`` is terminal: the poll stops at it, and the file is an
    error naming the segments that were not indexed, not indexed."""
    (tmp_path / "a.py").write_text("x = 1\n")
    polls = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/ingestion/upload":
            return httpx.Response(202, json={"ingest_id": "i-p", "state": "queued"})
        if request.url.path == "/ingestion/i-p/status":
            polls.append(request.url.path)
            return httpx.Response(
                200,
                json={
                    "state": "partial",
                    "latest": {
                        "error": "embedding stage fed 2 of 3 documents; "
                        "1 segment failed",
                        "result": {
                            "documents_fed": 2,
                            "segment_errors": [
                                {
                                    "segment_id": "a_w0001",
                                    "error_type": "HTTPError",
                                    "error": "503",
                                }
                            ],
                        },
                    },
                },
            )
        if request.url.path == "/graph/upsert":
            return httpx.Response(200, json={"nodes_upserted": 0, "edges_upserted": 0})
        return httpx.Response(404, text=f"unexpected path {request.url.path}")

    _mount_httpx(monkeypatch, handler)

    summary = index_cli.index_files(
        root=tmp_path,
        content_type="code",
        tenant_id="acme:acme",
        runtime_url="http://runtime.test",
    )

    assert polls == ["/ingestion/i-p/status"]
    assert summary["files_indexed"] == 0
    assert summary["errors"] == 1
    message = (
        "ingest i-p was partial, failed segments: a_w0001 (HTTPError); "
        "embedding stage fed 2 of 3 documents; 1 segment failed"
    )
    # The run summary prints each error's first 100 characters.
    assert f"    a.py: 202 {message[:100]}\n" in capture_console.getvalue()


def _fan_out_runtime(statuses: dict, uploads: list):
    """A runtime that starts one ingest per default profile of a document:
    the reply leads with the page ingest and lists the text ingest beside it."""

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/ingestion/upload":
            uploads.append(request.content)
            return httpx.Response(
                200,
                json={
                    "ingest_id": "i-pages",
                    "state": "queued",
                    "profile": "document_embeddinggemma2_sv",
                    "beside": [
                        {
                            "ingest_id": "i-text",
                            "state": "queued",
                            "profile": "document_text_semantic",
                        }
                    ],
                },
            )
        for ingest_id, status in statuses.items():
            if request.url.path == f"/ingestion/{ingest_id}/status":
                return httpx.Response(200, json=status)
        if request.url.path == "/graph/upsert":
            return httpx.Response(200, json={"nodes_upserted": 0, "edges_upserted": 0})
        return httpx.Response(404, text=f"unexpected path {request.url.path}")

    return handler


def _complete(documents_fed: int, chunks: int) -> dict:
    return {
        "state": "complete",
        "latest": {"result": {"chunks": chunks, "documents_fed": documents_fed}},
    }


def test_a_document_names_no_profile_and_every_ingest_it_starts_is_awaited(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The runtime picks the tenant's document profiles; the file counts as
    indexed once each ingest it started has completed."""
    (tmp_path / "guide.pdf").write_bytes(b"%PDF-1.4 stub")
    uploads: list[bytes] = []
    _mount_httpx(
        monkeypatch,
        _fan_out_runtime(
            {"i-pages": _complete(3, 3), "i-text": _complete(7, 7)}, uploads
        ),
    )

    summary = index_cli.index_files(
        root=tmp_path,
        content_type="docs",
        tenant_id="acme:acme",
        runtime_url="http://runtime.test",
    )

    assert (
        summary["files_indexed"],
        summary["chunks_created"],
        summary["documents_fed"],
        summary["errors"],
    ) == (1, 10, 10, 0)
    [upload] = uploads
    assert b'name="tenant_id"' in upload
    assert b'name="profile"' not in upload


def test_a_code_file_names_no_profile(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The runtime indexes code under the tenant's default code profile."""
    (tmp_path / "store.py").write_text("def save():\n    return 1\n")
    uploads: list[bytes] = []
    _mount_httpx(
        monkeypatch,
        _fan_out_runtime(
            {"i-pages": _complete(1, 1), "i-text": _complete(1, 1)}, uploads
        ),
    )

    summary = index_cli.index_files(
        root=tmp_path,
        content_type="code",
        tenant_id="acme:acme",
        runtime_url="http://runtime.test",
    )

    assert (summary["files_indexed"], summary["errors"]) == (1, 0)
    [upload] = uploads
    assert b'filename="store.py"' in upload
    assert b'name="profile"' not in upload


def test_an_explicit_profile_is_sent_with_a_document(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "guide.pdf").write_bytes(b"%PDF-1.4 stub")
    uploads: list[bytes] = []
    _mount_httpx(
        monkeypatch,
        _fan_out_runtime(
            {"i-pages": _complete(3, 3), "i-text": _complete(7, 7)}, uploads
        ),
    )

    index_cli.index_files(
        root=tmp_path,
        content_type="docs",
        tenant_id="acme:acme",
        profile="document_text_pplx",
        runtime_url="http://runtime.test",
    )

    [upload] = uploads
    assert b'name="profile"\r\n\r\ndocument_text_pplx\r\n' in upload


def test_an_ingest_beside_the_first_that_fails_fails_the_file_naming_its_profile(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capture_console: io.StringIO,
) -> None:
    (tmp_path / "guide.pdf").write_bytes(b"%PDF-1.4 stub")
    _mount_httpx(
        monkeypatch,
        _fan_out_runtime(
            {
                "i-pages": _complete(3, 3),
                "i-text": {"state": "failed", "latest": {"error": "colbert down"}},
            },
            [],
        ),
    )

    summary = index_cli.index_files(
        root=tmp_path,
        content_type="docs",
        tenant_id="acme:acme",
        runtime_url="http://runtime.test",
    )

    assert (summary["files_indexed"], summary["errors"]) == (0, 1)
    assert (
        "ingest i-text (document_text_semantic) did not complete: state='failed'"
        in capture_console.getvalue()
    )
