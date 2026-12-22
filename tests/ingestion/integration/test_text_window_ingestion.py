"""Token-window ingestion and source retrieval against owned PyLate and Vespa."""

import asyncio
import json
import logging
import os
import subprocess
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
import requests
from vespa.application import Vespa

from cogniverse_agents.document_agent import DocumentAgent, DocumentAgentDeps
from cogniverse_core.common.models.model_loaders import RemoteColBERTLoader
from cogniverse_core.registries.backend_registry import BackendRegistry
from cogniverse_core.schemas.filesystem_loader import FilesystemSchemaLoader
from cogniverse_foundation.config.manager import ConfigManager
from cogniverse_foundation.config.unified_config import SystemConfig
from cogniverse_foundation.config.utils import get_config
from cogniverse_runtime.ingestion.document_text import extract_document_text
from cogniverse_runtime.ingestion.pipeline import PipelineConfig, VideoIngestionPipeline
from cogniverse_runtime.ingestion.processors.embedding_generator.embedding_generator_impl import (
    EmbeddingGeneratorImpl,
)
from cogniverse_vespa.config.config_store import VespaConfigStore
from tests.ingestion.integration.conftest import telemetry_without_export
from tests.ingestion.integration.test_upload_via_queue import (
    _deploy_metadata_schemas,
    _install_test_vespa_disk_limit,
    _wait_for_config_port,
    _wait_for_data_port,
    _wait_for_schema_ready,
)
from tests.utils.docker_utils import start_docker_container_with_port_retry
from tests.utils.pdf_fixture import write_text_pdf
from tests.utils.vllm_sidecar import OWNER_LABEL

pytestmark = [
    pytest.mark.integration,
    pytest.mark.requires_inference("colbert_pylate"),
]
MODEL = "lightonai/LateOn"
REVISION = "c01907b70557ee5c7753680d4819a5cce1674b83"


@pytest.fixture(scope="module")
def window_encoder(remote_inference):
    endpoint = remote_inference.resolve("colbert_pylate")
    model, _ = RemoteColBERTLoader(
        MODEL,
        {"remote_inference_url": endpoint.base_url},
        _resolved_headers=dict(endpoint.headers),
    ).load_model()
    try:
        yield model
    finally:
        model._close()


@pytest.fixture(scope="module")
def window_backend():
    name, http_port, config_port = start_docker_container_with_port_retry(
        __name__,
        name_prefix="ingestion-windows-vespa",
        image="vespaengine/vespa:8.668.5",
        container_ports=(8080, 19071),
        extra_run_args=["--label", f"{OWNER_LABEL}={os.getpid()}", "--memory", "6g"],
    )
    try:
        assert _wait_for_config_port(config_port) is True
        _deploy_metadata_schemas(config_port)
        assert _wait_for_data_port(http_port) is True
        assert _wait_for_schema_ready(http_port, "tenant_metadata") is True
        with pytest.MonkeyPatch.context() as patch:
            _install_test_vespa_disk_limit(patch)
            cm = ConfigManager(
                store=VespaConfigStore(
                    backend_url="http://localhost",
                    backend_port=http_port,
                )
            )
            cm.set_system_config(
                SystemConfig(backend_url="http://localhost", backend_port=http_port)
            )
            tenant = f"window{uuid.uuid4().hex[:8]}"
            config = json.loads(Path("configs/config.json").read_text())["backend"]
            config.update(
                url="http://localhost", port=http_port, config_port=config_port
            )
            backend = BackendRegistry.get_instance().get_ingestion_backend(
                name="vespa",
                tenant_id=tenant,
                config={"backend": config},
                config_manager=cm,
                schema_loader=FilesystemSchemaLoader(Path("configs/schemas")),
            )
            backend.schema_registry.deploy_schema(
                tenant_id=tenant, base_schema_name="document_text"
            )
            schema = backend.get_tenant_schema_name(tenant, "document_text")
            assert _wait_for_schema_ready(http_port, schema) is True
            yield (
                backend,
                schema,
                Vespa(url=f"http://127.0.0.1:{http_port}"),
                config["profiles"]["document_text_semantic"],
                tenant,
                http_port,
                cm,
                config_port,
            )
    finally:
        subprocess.run(["docker", "rm", "-f", name], check=True, capture_output=True)


def generator(backend, profile, model):
    config = dict(profile, remote_inference_url=model.endpoint_url)
    result = EmbeddingGeneratorImpl(config, logging.getLogger(__name__), backend)
    result.colbert_model = model
    return result


def ingest(gen, source, text):
    return gen._process_document_segments(
        {"video_id": source, "source_url": f"s3://corpus/{source}.txt"},
        [
            {
                "document_id": source,
                "filename": f"{source}.txt",
                "path": f"/{source}.txt",
                "document_type": "txt",
                "extracted_text": text,
            }
        ],
    )


def rows(app, schema, source, identity_field="document_id"):
    response = app.query(
        body={
            "yql": (
                f'select * from {schema} where {identity_field} contains "{source}"'
            ),
            "hits": 400,
        }
    )
    assert response.is_successful() is True
    return sorted(
        [hit["fields"] for hit in response.hits], key=lambda row: row["chunk_start"]
    )


def bind_served_encoder(config_manager, encoder):
    """Point the profiles' ``colbert_pylate`` service at the served model."""
    system = config_manager.get_system_config()
    system.inference_service_urls = {
        **system.inference_service_urls,
        "colbert_pylate": encoder.endpoint_url,
    }
    config_manager.set_system_config(system)


def search_service(config_manager, tenant, encoder):
    """The SearchService the search route builds for ``tenant``, with the
    profiles' query encoder bound to the served model."""
    from cogniverse_agents.search.service import SearchService

    bind_served_encoder(config_manager, encoder)
    return SearchService(
        config=get_config(tenant_id=tenant, config_manager=config_manager),
        config_manager=config_manager,
        schema_loader=FilesystemSchemaLoader(Path("configs/schemas")),
    )


def model_windows(encoder, text):
    """The served model's own split of ``text``, and its document window."""
    response = requests.post(
        f"{encoder.endpoint_url}/windows",
        json={"input": [text], "model": encoder.model_name},
        timeout=120,
    )
    assert response.status_code == 200, response.text
    payload = response.json()
    return (
        [(int(start), int(end)) for start, end in payload["data"][0]["spans"]],
        payload["document_length"],
    )


def fitted_spans(encoder, text, context_at):
    """Each piece as the served model's first window of its context line
    followed by all the text that remains."""
    spans, start = [], 0
    while start < len(text):
        context = context_at(start)
        first_end = model_windows(encoder, context + text[start:])[0][0][1]
        spans.append((start, start + first_end - len(context)))
        start = spans[-1][1]
    return spans


class RecordingEncoder:
    """The served encoder, keeping the document texts it is sent to embed."""

    def __init__(self, encoder):
        self._encoder = encoder
        self.embedded = []

    def __getattr__(self, name):
        return getattr(self._encoder, name)

    def encode(self, texts, is_query=False):
        if not is_query:
            self.embedded.extend(texts)
        return self._encoder.encode(texts, is_query=is_query)


def test_document_windows_cover_the_source_and_suffix_search_ranks_it(
    window_backend, window_encoder
):
    backend, schema, app, profile, tenant, _, config_manager, _ = window_backend
    gen = generator(backend, profile, window_encoder)
    prefix = "background " * 650
    sources = {
        "orchard": prefix
        + "Orchard tractors harvest ripe apples from the fruit trees.",
        "orbit": prefix
        + "Orbital rockets launch astronauts aboard spacecraft to the moon.",
    }
    for source, text in sources.items():
        _, document_length = model_windows(window_encoder, text)
        spans = fitted_spans(window_encoder, text, lambda start: f"{source}.txt\n")
        # The corpus has to exceed one window or the defect cannot appear:
        # encoding the whole text returns exactly the model's capped sequence.
        assert len(window_encoder.encode([text], is_query=False)[0]) == document_length
        assert len(spans) == 3
        assert spans[0][0] == 0
        assert spans[-1][1] == len(text)
        assert [end for _, end in spans[:-1]] == [start for start, _ in spans[1:]]

        result = ingest(gen, source, text)
        assert (
            result.total_documents,
            result.documents_processed,
            result.documents_fed,
            result.errors,
        ) == (len(spans), len(spans), len(spans), [])

        stored = rows(app, schema, source)
        assert [(row["chunk_start"], row["chunk_end"]) for row in stored] == spans
        assert [row["chunk_index"] for row in stored] == list(range(len(spans)))
        assert [row["chunk_count"] for row in stored] == [len(spans)] * len(spans)
        assert [row["document_id"] for row in stored] == [source] * len(spans)
        assert [row["full_text"] for row in stored] == [
            text[start:end] for start, end in spans
        ]
        assert "".join(row["full_text"] for row in stored) == text
        assert [
            (row["page_number"], row["page_count"], row.get("section_headings", ""))
            for row in stored
        ] == [(1, 1, "")] * len(spans)

    service = search_service(config_manager, tenant, window_encoder)
    for query, expected in [
        ("harvesting apples with a tractor", "orchard"),
        ("astronauts flying a rocket to the moon", "orbit"),
    ]:
        results = service.search(
            query=query, profile="document_text_semantic", tenant_id=tenant, top_k=2
        )
        assert [hit.document.metadata["source_id"] for hit in results] == [
            expected,
            "orbit" if expected == "orchard" else "orchard",
        ]
        assert results.result_granularity == "source"


def test_concurrent_long_sources_keep_their_own_windows(window_backend, window_encoder):
    backend, schema, app, profile, tenant, _, _, _ = window_backend
    encoder = RecordingEncoder(window_encoder)
    gen = generator(backend, profile, encoder)
    sources = {
        "parallelone": "background " * 650 + "orchard tractors harvest apples",
        "paralleltwo": "background " * 650 + "orbital rockets carry astronauts",
    }
    expected = {
        source: fitted_spans(
            window_encoder, text, lambda start, source=source: f"{source}.txt\n"
        )
        for source, text in sources.items()
    }
    barrier = threading.Barrier(2, timeout=60)

    def run(item):
        barrier.wait()
        return ingest(gen, *item)

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(run, sources.items()))
    assert [(r.documents_fed, r.errors) for r in results] == [
        (len(expected[source]), []) for source in sources
    ]
    for source, text in sources.items():
        stored = rows(app, schema, source)
        assert [(row["chunk_start"], row["chunk_end"]) for row in stored] == expected[
            source
        ]
        assert "".join(row["full_text"] for row in stored) == text
    # Each source's pieces are embedded behind that source's own line.
    assert sorted(encoder.embedded) == sorted(
        f"{source}.txt\n{text[start:end]}"
        for source, text in sources.items()
        for start, end in expected[source]
    )


@contextmanager
def stub_windows_service(handler_cls):
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(5)


def stub_generator(endpoint):
    gen = EmbeddingGeneratorImpl(
        {
            "embedding_model": MODEL,
            "embedding_type": "multi_vector",
            "model_loader": "colbert",
            "schema_name": "document_text",
            "inference_services": {"embedding": "colbert_pylate"},
            "remote_inference_url": endpoint,
        },
        logging.getLogger(__name__),
        None,
    )
    return gen


def _json_handler(status, body):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(body).encode())

    return Handler


def test_window_service_failure_fails_the_document_instead_of_truncating():
    with stub_windows_service(
        _json_handler(500, {"detail": "pylate: windowing failed"})
    ) as endpoint:
        gen = stub_generator(endpoint)
        result = gen._process_document_segments(
            {"video_id": "faulted"},
            [{"document_id": "faulted", "extracted_text": "background " * 650}],
        )
        assert (
            result.total_documents,
            result.documents_processed,
            result.documents_fed,
        ) == (1, 0, 0)
        assert result.errors == [
            {
                "segment_id": "faulted_faulted",
                "error_type": "HTTPError",
                "error": (
                    f"remote ColBERT windowing failed for model {MODEL!r} at {endpoint}"
                ),
            }
        ]


def test_window_service_failing_partway_through_a_document_feeds_none_of_it():
    """Each piece is cut by its own request; the second one failing leaves
    the document unindexed instead of indexed up to the first piece."""
    text = "background " * 650
    sent = "midway\n" + text
    requests_seen = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests_seen.append((self.path, body["input"]))
            if len(requests_seen) == 1:
                status, reply = (
                    200,
                    {
                        "object": "list",
                        "data": [
                            {
                                "index": 0,
                                "spans": [[0, 1107], [1107, 2207], [2207, len(sent)]],
                            }
                        ],
                        "model": MODEL,
                        "document_length": 300,
                        "window_tokens": 293,
                    },
                )
            else:
                status, reply = 500, {"detail": "pylate: windowing failed"}
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(reply).encode())

    with stub_windows_service(Handler) as endpoint:
        gen = stub_generator(endpoint)
        result = gen._process_document_segments(
            {"video_id": "midway"},
            [{"document_id": "midway", "extracted_text": text}],
        )

    assert requests_seen == [
        ("/windows", [sent]),
        ("/windows", ["midway\n" + text[1100:]]),
    ]
    assert (
        result.total_documents,
        result.documents_processed,
        result.documents_fed,
    ) == (1, 0, 0)
    assert result.errors == [
        {
            "segment_id": "midway_midway",
            "error_type": "HTTPError",
            "error": (
                f"remote ColBERT windowing failed for model {MODEL!r} at {endpoint}"
            ),
        }
    ]


def test_partial_window_coverage_fails_the_document():
    text = "background " * 650
    # The windowing request carries the piece's context line.
    sent = "clipped\n" + text
    with stub_windows_service(
        _json_handler(
            200,
            {
                "object": "list",
                "data": [{"index": 0, "spans": [[0, 100]]}],
                "model": MODEL,
                "document_length": 300,
                "window_tokens": 293,
            },
        )
    ) as endpoint:
        gen = stub_generator(endpoint)
        result = gen._process_document_segments(
            {"video_id": "clipped"},
            [{"document_id": "clipped", "extracted_text": text}],
        )
        assert (
            result.total_documents,
            result.documents_processed,
            result.documents_fed,
        ) == (1, 0, 0)
        assert result.errors == [
            {
                "segment_id": "clipped_clipped",
                "error_type": "RuntimeError",
                "error": (
                    "remote ColBERT windowing returned spans covering "
                    f"0..100 of {len(sent)} characters from model {MODEL!r} "
                    f"at {endpoint}"
                ),
            }
        ]


def test_gapped_window_coverage_fails_the_document():
    text = "background " * 650
    sent = "gapped\n" + text
    with stub_windows_service(
        _json_handler(
            200,
            {
                "object": "list",
                "data": [{"index": 0, "spans": [[0, 100], [200, len(sent)]]}],
                "model": MODEL,
                "document_length": 300,
                "window_tokens": 293,
            },
        )
    ) as endpoint:
        gen = stub_generator(endpoint)
        result = gen._process_document_segments(
            {"video_id": "gapped"},
            [{"document_id": "gapped", "extracted_text": text}],
        )
        assert (
            result.total_documents,
            result.documents_processed,
            result.documents_fed,
        ) == (1, 0, 0)
        assert result.errors == [
            {
                "segment_id": "gapped_gapped",
                "error_type": "RuntimeError",
                "error": (
                    "remote ColBERT windowing returned spans that break at "
                    f"100..200 between index 0 and 1 from model {MODEL!r} "
                    f"at {endpoint}"
                ),
            }
        ]


def test_overlapping_window_coverage_fails_the_document():
    text = "background " * 650
    sent = "overlapped\n" + text
    with stub_windows_service(
        _json_handler(
            200,
            {
                "object": "list",
                "data": [{"index": 0, "spans": [[0, 200], [100, len(sent)]]}],
                "model": MODEL,
                "document_length": 300,
                "window_tokens": 293,
            },
        )
    ) as endpoint:
        gen = stub_generator(endpoint)
        result = gen._process_document_segments(
            {"video_id": "overlapped"},
            [{"document_id": "overlapped", "extracted_text": text}],
        )
        assert (
            result.total_documents,
            result.documents_processed,
            result.documents_fed,
        ) == (1, 0, 0)
        assert result.errors == [
            {
                "segment_id": "overlapped_overlapped",
                "error_type": "RuntimeError",
                "error": (
                    "remote ColBERT windowing returned spans that break at "
                    f"200..100 between index 0 and 1 from model {MODEL!r} "
                    f"at {endpoint}"
                ),
            }
        ]


CJK_TEXT = "深度学习模型在检索任务中的表现取决于文档窗口的大小和分词器的行为。" * 40


def served_tokenizer():
    """The pinned model's own tokenizer, loaded from the shared test cache."""
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(
        MODEL,
        revision=REVISION,
        cache_dir=str(Path.home() / ".cache/cogniverse-tests/huggingface/hub"),
    )


def test_cjk_windows_fit_the_models_token_cap(window_encoder):
    """Each span is measured as the encoder tokenizes it, not as it was cut.

    Grouping offsets from one tokenization of the whole text puts more
    tokens into a window than the slice costs on its own for scripts that
    tokenize per character, and the encoder drops the overflow.
    """
    spans, document_length = model_windows(window_encoder, CJK_TEXT)
    tokenizer = served_tokenizer()
    assert document_length == tokenizer.model_max_length + 1

    counts = [len(tokenizer(CJK_TEXT[start:end])["input_ids"]) for start, end in spans]
    assert [count for count in counts if count > tokenizer.model_max_length] == []
    # The corpus reaches the cap, so the pin fails on a window one token over.
    assert max(counts) == tokenizer.model_max_length
    assert len(spans) == 6
    assert spans[0][0] == 0
    assert spans[-1][1] == len(CJK_TEXT)
    assert [end for _, end in spans[:-1]] == [start for start, _ in spans[1:]]
    assert "".join(CJK_TEXT[start:end] for start, end in spans) == CJK_TEXT


def test_lateon_windows_carry_their_chunk_fields_and_rank_by_source(
    window_backend, window_encoder
):
    backend, _, app, _, tenant, http_port, config_manager, _ = window_backend
    profile = json.loads(Path("configs/config.json").read_text())["backend"][
        "profiles"
    ]["lateon_mv"]
    backend.schema_registry.deploy_schema(
        tenant_id=tenant, base_schema_name="lateon_mv"
    )
    schema = backend.get_tenant_schema_name(tenant, "lateon_mv")
    assert _wait_for_schema_ready(http_port, schema) is True
    gen = generator(backend, profile, window_encoder)
    prefix = "background " * 650
    sources = {
        "mvorchard": prefix
        + "Orchard tractors harvest ripe apples from the fruit trees.",
        "mvorbit": prefix
        + "Orbital rockets launch astronauts aboard spacecraft to the moon.",
    }
    expected = {}
    for source, text in sources.items():
        spans = fitted_spans(
            window_encoder, text, lambda start, source=source: f"{source}.txt\n"
        )
        expected[source] = spans
        result = ingest(gen, source, text)
        assert (
            result.total_documents,
            result.documents_processed,
            result.documents_fed,
            result.errors,
        ) == (len(spans), len(spans), len(spans), [])

        stored = rows(app, schema, source, identity_field="text_id")
        assert [(row["chunk_start"], row["chunk_end"]) for row in stored] == spans
        assert [row["chunk_index"] for row in stored] == list(range(len(spans)))
        assert [row["chunk_count"] for row in stored] == [len(spans)] * len(spans)
        assert [row["text_id"] for row in stored] == [source] * len(spans)
        assert "".join(row["full_text"] for row in stored) == text
        assert [row["page_number"] for row in stored] == [1] * len(spans)

    service = search_service(config_manager, tenant, window_encoder)
    for query, expected_source in [
        ("harvesting apples with a tractor", "mvorchard"),
        ("astronauts flying a rocket to the moon", "mvorbit"),
    ]:
        results = service.search(
            query=query, profile="lateon_mv", tenant_id=tenant, top_k=2
        )
        other = "mvorbit" if expected_source == "mvorchard" else "mvorchard"
        assert [hit.document.metadata["source_id"] for hit in results] == [
            expected_source,
            other,
        ]
        assert results.result_granularity == "source"
        assert [hit.segments_in_window for hit in results] == [
            len(expected[expected_source]),
            len(expected[other]),
        ]


def _manual() -> str:
    """A markdown manual several windows long, with a heading chain that
    changes every section."""
    parts = ["Opening note before the first heading.\n"]
    for chapter in range(1, 4):
        parts.append(f"# Chapter {chapter}: Harbour operations manual\n")
        for section in range(1, 4):
            parts.append(
                f"## Section {chapter}.{section}: Crane and berth procedures\n"
            )
            parts.append(
                " ".join(
                    f"Step {chapter}.{section}.{step} secures the mooring line "
                    f"before the crane lifts container {step}."
                    for step in range(40)
                )
                + "\n"
            )
    return "\n".join(parts)


def test_each_piece_and_its_context_line_fit_the_models_window(
    window_backend, window_encoder, tmp_path
):
    """Pieces tile the text without gap or overlap, and no piece is pushed
    past the model's window by the context line embedded ahead of it."""
    backend, schema, app, profile, _, _, _, _ = window_backend
    source = tmp_path / "manual.md"
    source.write_text(_manual(), encoding="utf-8")
    document = extract_document_text(source)
    text = document["extracted_text"]
    encoder = RecordingEncoder(window_encoder)
    gen = generator(backend, profile, encoder)

    result = gen._process_document_segments(
        {"video_id": "manual"},
        [
            {
                "document_id": "manual",
                "filename": "manual.md",
                "path": str(source),
                "document_type": "md",
                **document,
            }
        ],
    )

    stored = rows(app, schema, "manual")
    spans = [(row["chunk_start"], row["chunk_end"]) for row in stored]
    assert (result.documents_fed, result.errors) == (len(stored), [])
    assert spans[0][0] == 0
    assert spans[-1][1] == len(text)
    assert [end for _, end in spans[:-1]] == [start for start, _ in spans[1:]]
    assert [row["full_text"] for row in stored] == [
        text[start:end] for start, end in spans
    ]
    assert "".join(row["full_text"] for row in stored) == text

    def context_of(row):
        headings = row.get("section_headings", "")
        return "manual.md" + (f" > {headings}" if headings else "") + "\n"

    assert encoder.embedded == [context_of(row) + row["full_text"] for row in stored]

    def headings_at(start):
        """The manual's chapter and section headings begun at or before
        ``start``, read from the text itself."""
        chapter = text.rfind("# Chapter", 0, start + len("# Chapter"))
        section = text.rfind("## Section", 0, start + len("## Section"))
        if chapter == -1:
            return ""
        chain = [text[chapter + 2 : text.index("\n", chapter)]]
        if section > chapter:
            chain.append(text[section + 3 : text.index("\n", section)])
        return " > ".join(chain)

    assert [row.get("section_headings", "") for row in stored] == [
        headings_at(row["chunk_start"]) for row in stored
    ]
    assert {row.get("section_headings", "") for row in stored} == {""} | {
        f"Chapter {chapter}: Harbour operations manual"
        f" > Section {chapter}.{section}: Crane and berth procedures"
        for chapter in range(1, 4)
        for section in range(1, 4)
    }

    def context_at(start):
        return context_of(
            next(row for row in reversed(stored) if row["chunk_start"] <= start)
        )

    assert spans == fitted_spans(window_encoder, text, context_at)

    tokenizer = served_tokenizer()
    limit = tokenizer.model_max_length
    unfitted, document_length = model_windows(window_encoder, text)
    assert document_length == limit + 1
    counts = [len(tokenizer(sent)["input_ids"]) for sent in encoder.embedded]
    assert [count for count in counts if count > limit] == []
    assert (len(counts), max(counts)) == (29, 298)
    # The model's own split of the text leaves no room for a context line:
    # behind one, every full window would lose its end.
    assert [
        len(tokenizer(context_at(start) + text[start:end])["input_ids"]) > limit
        for start, end in unfitted
    ] == [True] * 26 + [False]


def ingest_through_pipeline(window_backend, encoder, source: Path) -> dict:
    """Run ``source`` through the production pipeline of the shipped document
    profile, its embedding service bound to the served model."""
    _, _, _, profile, tenant, http_port, config_manager, config_port = window_backend
    bind_served_encoder(config_manager, encoder)
    pipeline = VideoIngestionPipeline(
        tenant_id=tenant,
        schema_name="document_text_semantic",
        config=PipelineConfig(
            extract_keyframes=False,
            transcribe_audio=False,
            generate_descriptions=False,
            generate_embeddings=True,
        ),
        app_config={
            "backend": {
                "url": "http://localhost",
                "port": http_port,
                "config_port": config_port,
                "profiles": {"document_text_semantic": profile},
            }
        },
        config_manager=config_manager,
        schema_loader=FilesystemSchemaLoader(Path("configs/schemas")),
    )
    with telemetry_without_export():
        return asyncio.run(pipeline.process_video_async_with_strategies(source))


SURVEY_PAGES = [
    ["Tidal Survey"]
    + [
        f"Station {n} logged a spring tide of {300 + 7 * n} centimetres at the wall."
        for n in range(40)
    ],
    ["Methods"]
    + [
        f"Transect {n} was walked northward for {40 + n} minutes at low water."
        for n in range(40)
    ]
    + ["Observers counted the walrus colony from the eastern bluff."],
    ["Appendix"]
    + [
        f"Table {n} lists the sediment cores taken beside marker post {n}."
        for n in range(40)
    ],
]
SURVEY_OUTLINE = [
    (1, "Summary", 1),
    (1, "Methods", 2),
    (2, "Transects", 2),
    (1, "Appendix", 3),
]


def test_pdf_pieces_store_their_page_and_headings_and_the_agent_cites_the_page(
    window_backend, window_encoder, tmp_path
):
    _, schema, app, _, tenant, http_port, config_manager, _ = window_backend
    survey = write_text_pdf(tmp_path / "survey.pdf", SURVEY_PAGES, SURVEY_OUTLINE)
    document = extract_document_text(survey)
    text = document["extracted_text"]
    assert text.count("walrus") == 1
    assert (
        document["page_starts"][1] < text.index("walrus") < document["page_starts"][2]
    )
    schemas = FilesystemSchemaLoader(Path("configs/schemas"))

    result = ingest_through_pipeline(window_backend, window_encoder, survey)

    assert result["status"] == "completed", result
    stored = rows(app, schema, "survey")
    assert [
        (
            row["chunk_index"],
            row["page_number"],
            row.get("section_headings", ""),
            row["page_count"],
        )
        for row in stored
    ] == [
        (0, 1, "Summary", 3),
        (1, 1, "Summary", 3),
        (2, 1, "Summary", 3),
        (3, 2, "Methods > Transects", 3),
        (4, 2, "Methods > Transects", 3),
        (5, 3, "Appendix", 3),
        (6, 3, "Appendix", 3),
    ]
    spans = [(row["chunk_start"], row["chunk_end"]) for row in stored]
    assert [row["full_text"] for row in stored] == [
        text[start:end] for start, end in spans
    ]
    assert "".join(row["full_text"] for row in stored) == text
    assert [row["document_title"] for row in stored] == ["survey.pdf"] * len(stored)
    assert [row["chunk_count"] for row in stored] == [len(stored)] * len(stored)

    def context_of(row):
        return f"survey.pdf > {row['section_headings']} > p.{row['page_number']}\n"

    assert spans == fitted_spans(
        window_encoder,
        text,
        lambda start: context_of(
            next(row for row in reversed(stored) if row["chunk_start"] <= start)
        ),
    )
    tokenizer = served_tokenizer()
    assert [
        len(tokenizer(context_of(row) + row["full_text"])["input_ids"])
        > tokenizer.model_max_length
        for row in stored
    ] == [False] * len(stored)

    agent = DocumentAgent(
        deps=DocumentAgentDeps(
            tenant_id=tenant,
            vespa_endpoint=f"http://localhost:{http_port}",
            encoder_config=get_config(tenant_id=tenant, config_manager=config_manager),
            text_profile="document_text_semantic",
            deployed_document_schemas=("document_text",),
            schema_loader=schemas,
        )
    )
    walrus = next(row for row in stored if "walrus" in row["full_text"])

    hits = asyncio.run(agent._search_text("walrus colony eastern bluff", limit=5))

    assert [
        (
            hit.document_id,
            hit.title,
            hit.page_number,
            hit.page_count,
            hit.document_type,
            hit.document_url,
            hit.content_preview,
            hit.strategy_used,
            hit.metadata,
        )
        for hit in hits
    ] == [
        (
            "survey",
            "survey.pdf",
            2,
            3,
            "pdf",
            str(survey),
            walrus["full_text"][:200],
            "text",
            {
                "full_text": walrus["full_text"],
                "section_headings": "Methods > Transects",
            },
        )
    ]


def test_a_query_naming_a_heading_returns_the_piece_under_that_heading(
    window_backend, window_encoder, tmp_path
):
    """The tracked dataset summary, ingested as uploaded: each piece stores
    the heading chain it begins under, and a query that is one of those
    headings returns the piece under it."""
    _, schema, app, _, tenant, _, config_manager, _ = window_backend
    source = tmp_path / "dataset_summary.md"
    source.write_text(
        Path("data/testset/dataset_summary.md").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    text = extract_document_text(source)["extracted_text"]

    result = ingest_through_pipeline(window_backend, window_encoder, source)

    assert result["status"] == "completed", result
    stored = rows(app, schema, "dataset_summary")
    assert [
        (row["chunk_index"], row["page_number"], row["section_headings"])
        for row in stored
    ] == [
        (0, 1, "Evaluation Dataset"),
        (1, 1, "Evaluation Dataset > Sources > Video-ChatGPT Benchmark (MBZUAI-Oryx)"),
        (2, 1, "Evaluation Dataset > Sources > Blender Foundation (Creative Commons)"),
        (3, 1, "Evaluation Dataset > Directory Structure"),
        (4, 1, "Evaluation Dataset > Test Video IDs"),
        (5, 1, "Evaluation Dataset > What's Committed vs Downloaded"),
    ]
    assert "".join(row["full_text"] for row in stored) == text
    # The heading line itself closes the piece before the one it heads.
    query = "Blender Foundation (Creative Commons)"
    assert [query in row["full_text"] for row in stored] == [
        False,
        True,
        False,
        False,
        False,
        False,
    ]

    service = search_service(config_manager, tenant, window_encoder)
    hits = service.search(
        query=query,
        profile="document_text_semantic",
        tenant_id=tenant,
        top_k=1,
        filters={"document_id": "dataset_summary"},
    )

    assert [(hit.document.id, hit.document.metadata["full_text"]) for hit in hits] == [
        ("dataset_summary_dataset_summary_w0002", stored[2]["full_text"])
    ]
    assert stored[2]["full_text"].startswith(
        "- **Elephants Dream**: https://orange.blender.org/"
    )
